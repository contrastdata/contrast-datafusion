// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! String columns that the scan's filters compare as bytes.
//!
//! The parquet reader checks that every value of a `UTF8` column is valid
//! UTF-8 as it decodes it. A column that the filters only match against
//! literals (`LIKE` with `%` wildcards, `=`, `<>`, null tests) gives the same
//! answers on its bytes, so the scan decodes it as `BinaryView`, unchecked,
//! evaluates the filters on the bytes, and checks only the values of the rows
//! they keep, as it turns them into strings for the output. Every string the
//! scan returns is still valid UTF-8. A column the scan returns is read so only
//! where a comparison selects its rows: checking most rows one by one costs
//! more than the reader checking whole pages.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BinaryViewArray, RecordBatch, Scalar};
use arrow::compute::kernels::boolean::not;
use arrow::compute::kernels::cmp::eq;
use arrow::compute::kernels::comparison::{contains, ends_with, starts_with};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Result, ScalarValue, exec_err};
use datafusion_expr::{ColumnarValue, Operator};
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, IsNotNullExpr, IsNullExpr, LikeExpr,
    Literal,
};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::basic::{ConvertedType, Type as PhysicalType};
use parquet::file::metadata::{FileMetaData, ParquetMetaData, ParquetMetaDataBuilder};
use parquet::schema::types::{SchemaDescriptor, Type, TypePtr};

/// The string columns of a file that the scan reads as bytes.
#[derive(Debug)]
pub(crate) struct ByteStrings {
    /// The columns' names in the file schema.
    names: HashSet<String>,
    /// The file schema with the columns as `BinaryView`, as the decoder
    /// produces them.
    decode_schema: SchemaRef,
}

impl ByteStrings {
    /// The `Utf8View` columns of `file_schema` that are top-level `UTF8`
    /// columns of `parquet_schema` and that `predicate` only compares as
    /// bytes; of those the scan outputs (`projected`), only the ones a
    /// comparison selects, as the kept rows are checked and a negated
    /// comparison keeps most rows. `None` if there are none.
    pub(crate) fn try_new(
        predicate: &Arc<dyn PhysicalExpr>,
        file_schema: &SchemaRef,
        parquet_schema: &SchemaDescriptor,
        projected: &[usize],
    ) -> Option<Self> {
        let mut uses = HashMap::<String, Uses>::new();
        collect_uses(predicate, None, &mut uses);
        let utf8_leaves: HashSet<&str> = parquet_schema
            .root_schema()
            .get_fields()
            .iter()
            .filter(|field| is_utf8_leaf(field))
            .map(|field| field.name())
            .collect();
        let names: HashSet<String> = uses
            .into_iter()
            .filter(|(name, uses)| {
                let Ok(index) = file_schema.index_of(name) else {
                    return false;
                };
                uses.as_bytes
                    && (uses.selects || !projected.contains(&index))
                    && utf8_leaves.contains(name.as_str())
                    && file_schema.field(index).data_type() == &DataType::Utf8View
            })
            .map(|(name, _)| name)
            .collect();
        if names.is_empty() {
            return None;
        }
        let fields: Vec<FieldRef> = file_schema
            .fields()
            .iter()
            .map(|field| {
                if names.contains(field.name()) {
                    Arc::new(
                        Field::new(
                            field.name(),
                            DataType::BinaryView,
                            field.is_nullable(),
                        )
                        .with_metadata(field.metadata().clone()),
                    )
                } else {
                    Arc::clone(field)
                }
            })
            .collect();
        let decode_schema = Arc::new(Schema::new_with_metadata(
            fields,
            file_schema.metadata().clone(),
        ));
        Some(Self {
            names,
            decode_schema,
        })
    }

    /// The file schema as the decoder produces it.
    pub(crate) fn decode_schema(&self) -> &SchemaRef {
        &self.decode_schema
    }

    /// Whether the scan reads the column `name` as bytes.
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// `filter` evaluating its comparisons of these columns on their bytes.
    pub(crate) fn rewrite(
        &self,
        filter: Arc<dyn PhysicalExpr>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        filter
            .transform_up(|expr| {
                Ok(match self.byte_match(&expr) {
                    Some(matched) => Transformed::yes(Arc::new(matched) as _),
                    None => Transformed::no(expr),
                })
            })
            .data()
    }

    /// The reader metadata that decodes these columns of the file with
    /// `metadata` as bytes, without checking them: their `UTF8` annotation
    /// removed, and `options` asking for them as `BinaryView`.
    pub(crate) fn reader_metadata(
        &self,
        metadata: &ParquetMetaData,
        options: &ArrowReaderOptions,
    ) -> Result<ArrowReaderMetadata> {
        let file = metadata.file_metadata();
        let root = file.schema_descr().root_schema();
        let fields = root
            .get_fields()
            .iter()
            .map(|field| {
                if self.names.contains(field.name()) {
                    unannotated(field)
                } else {
                    Ok(Arc::clone(field))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let root = Type::group_type_builder(root.name())
            .with_fields(fields)
            .build()?;
        let file = FileMetaData::new(
            file.version(),
            file.num_rows(),
            file.created_by().map(str::to_string),
            file.key_value_metadata().cloned(),
            Arc::new(SchemaDescriptor::new(Arc::new(root))),
            file.column_orders().cloned(),
        );
        // The decoder needs the offset index to skip pages, not the column
        // index, which only prunes.
        let metadata = ParquetMetaDataBuilder::new(file)
            .set_row_groups(metadata.row_groups().to_vec())
            .set_offset_index(metadata.offset_index().cloned())
            .build();
        ArrowReaderMetadata::try_new(
            Arc::new(metadata),
            options.clone().with_schema(Arc::clone(&self.decode_schema)),
        )
        .map_err(Into::into)
    }

    /// `expr` as a match of the bytes of one of these columns, if it is one
    /// that [`collect_uses`] takes as a byte comparison.
    fn byte_match(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<ByteMatch> {
        let (column, kind, negated, needle) = byte_comparison(expr)?;
        let name = column.downcast_ref::<Column>()?.name();
        self.names.contains(name).then(|| ByteMatch {
            column: Arc::clone(column),
            kind,
            negated,
            needle: needle.into_bytes(),
        })
    }
}

/// The `BinaryView` array that the decoder produces for a byte string column
/// as the strings it holds, each checked as the reader checks them.
pub(crate) fn validated_strings(array: &ArrayRef) -> Result<ArrayRef> {
    let bytes = array.as_binary_view();
    // Every view, null or not, as a string array requires.
    if (0..bytes.len())
        .any(|index| simdutf8::basic::from_utf8(bytes.value(index)).is_err())
    {
        return exec_err!("encountered non UTF-8 data");
    }
    // SAFETY: every value is valid UTF-8, as checked above.
    Ok(Arc::new(unsafe {
        bytes.clone().to_string_view_unchecked()
    }))
}

/// How a filter uses a column.
#[derive(Debug, Clone, Copy)]
struct Uses {
    /// Every use compares it as bytes.
    as_bytes: bool,
    /// A comparison that is not negated selects its rows.
    selects: bool,
}

/// How a byte comparison or a null test uses its column.
#[derive(Debug, Clone, Copy)]
enum Comparison {
    Selecting,
    Rejecting,
}

/// Records, by column name, how `expr` uses each column; `comparison` tells
/// that `expr` is the column side of a byte comparison or a null test.
fn collect_uses(
    expr: &Arc<dyn PhysicalExpr>,
    comparison: Option<Comparison>,
    uses: &mut HashMap<String, Uses>,
) {
    if let Some(column) = expr.downcast_ref::<Column>() {
        let entry = uses.entry(column.name().to_string()).or_insert(Uses {
            as_bytes: true,
            selects: false,
        });
        entry.as_bytes &= comparison.is_some();
        entry.selects |= matches!(comparison, Some(Comparison::Selecting));
        return;
    }
    // A dynamic filter changes while the scan runs: its columns stay strings.
    if expr.downcast_ref::<DynamicFilterPhysicalExpr>().is_some() {
        for child in expr.children() {
            collect_uses(child, None, uses);
        }
        return;
    }
    if let Some((column, _, negated, _)) = byte_comparison(expr) {
        let comparison = if negated {
            Comparison::Rejecting
        } else {
            Comparison::Selecting
        };
        collect_uses(column, Some(comparison), uses);
        return;
    }
    let null_test = expr.downcast_ref::<IsNullExpr>().is_some()
        || expr.downcast_ref::<IsNotNullExpr>().is_some();
    for child in expr.children() {
        collect_uses(child, null_test.then_some(Comparison::Rejecting), uses);
    }
}

/// The column, match, negation and needle of `expr` if it compares a column
/// with a string literal in a way that its bytes decide: `LIKE` with no
/// wildcard but `%` around one run of text, `=` and `<>`.
fn byte_comparison(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(&Arc<dyn PhysicalExpr>, MatchKind, bool, String)> {
    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        if like.case_insensitive() || like.expr().downcast_ref::<Column>().is_none() {
            return None;
        }
        let (kind, needle) = like_match(string_literal(like.pattern())?)?;
        return Some((like.expr(), kind, like.negated(), needle));
    }
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let negated = match binary.op() {
        Operator::Eq => false,
        Operator::NotEq => true,
        _ => return None,
    };
    let (column, literal) = match (
        binary.left().downcast_ref::<Column>(),
        binary.right().downcast_ref::<Column>(),
    ) {
        (Some(_), None) => (binary.left(), binary.right()),
        (None, Some(_)) => (binary.right(), binary.left()),
        _ => return None,
    };
    let needle = string_literal(literal)?;
    Some((column, MatchKind::Equals, negated, needle.to_string()))
}

/// The value of `expr` if it is a non-null string literal.
fn string_literal(expr: &Arc<dyn PhysicalExpr>) -> Option<&str> {
    match expr.downcast_ref::<Literal>()?.value() {
        ScalarValue::Utf8(Some(value))
        | ScalarValue::Utf8View(Some(value))
        | ScalarValue::LargeUtf8(Some(value)) => Some(value),
        _ => None,
    }
}

/// The byte match a `LIKE` `pattern` is: one run of text without `_` or the
/// escape character, with `%` before it, after it, both or neither.
fn like_match(pattern: &str) -> Option<(MatchKind, String)> {
    let leading = pattern.starts_with('%');
    let trailing = pattern.len() > usize::from(leading) && pattern.ends_with('%');
    let text = &pattern[usize::from(leading)..pattern.len() - usize::from(trailing)];
    if text.is_empty() || text.contains(['%', '_', '\\']) {
        return None;
    }
    let kind = match (leading, trailing) {
        (true, true) => MatchKind::Contains,
        (false, true) => MatchKind::StartsWith,
        (true, false) => MatchKind::EndsWith,
        (false, false) => MatchKind::Equals,
    };
    Some((kind, text.to_string()))
}

/// Whether `field` is a top-level `BYTE_ARRAY` leaf annotated `UTF8`, which
/// the reader checks as it decodes it.
fn is_utf8_leaf(field: &TypePtr) -> bool {
    field.is_primitive()
        && field.get_physical_type() == PhysicalType::BYTE_ARRAY
        && field.get_basic_info().converted_type() == ConvertedType::UTF8
}

/// The leaf `field` without its logical annotation.
fn unannotated(field: &TypePtr) -> Result<TypePtr> {
    let info = field.get_basic_info();
    let mut builder =
        Type::primitive_type_builder(info.name(), field.get_physical_type());
    if info.has_repetition() {
        builder = builder.with_repetition(info.repetition());
    }
    if info.has_id() {
        builder = builder.with_id(Some(info.id()));
    }
    Ok(Arc::new(builder.build()?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MatchKind {
    Contains,
    StartsWith,
    EndsWith,
    Equals,
}

/// A comparison of the bytes of a `BinaryView` column with a needle.
#[derive(Debug)]
struct ByteMatch {
    column: Arc<dyn PhysicalExpr>,
    kind: MatchKind,
    negated: bool,
    needle: Vec<u8>,
}

impl PartialEq for ByteMatch {
    fn eq(&self, other: &Self) -> bool {
        self.column.eq(&other.column)
            && self.kind == other.kind
            && self.negated == other.negated
            && self.needle == other.needle
    }
}

impl Eq for ByteMatch {}

impl Hash for ByteMatch {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.column.hash(state);
        self.kind.hash(state);
        self.negated.hash(state);
        self.needle.hash(state);
    }
}

impl fmt::Display for ByteMatch {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let not = if self.negated { "NOT " } else { "" };
        write!(
            f,
            "{not}{:?}({}, {:?})",
            self.kind,
            self.column,
            String::from_utf8_lossy(&self.needle)
        )
    }
}

impl PhysicalExpr for ByteMatch {
    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.column.nullable(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let values = self.column.evaluate(batch)?.into_array(batch.num_rows())?;
        let needle = Scalar::new(BinaryViewArray::from_iter_values([&self.needle]));
        let matched = match self.kind {
            MatchKind::Contains => contains(&values, &needle)?,
            MatchKind::StartsWith => starts_with(&values, &needle)?,
            MatchKind::EndsWith => ends_with(&values, &needle)?,
            MatchKind::Equals => eq(&values, &needle)?,
        };
        let matched = if self.negated {
            not(&matched)?
        } else {
            matched
        };
        Ok(ColumnarValue::Array(Arc::new(matched)))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.column]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(ByteMatch {
            column: Arc::clone(&children[0]),
            kind: self.kind,
            negated: self.negated,
            needle: self.needle.clone(),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_patterns_of_one_run_of_text_match_bytes() {
        let matched = like_match;
        assert_eq!(
            matched("%google%"),
            Some((MatchKind::Contains, "google".to_string()))
        );
        assert_eq!(
            matched("http%"),
            Some((MatchKind::StartsWith, "http".to_string()))
        );
        assert_eq!(
            matched("%.com"),
            Some((MatchKind::EndsWith, ".com".to_string()))
        );
        assert_eq!(matched("é"), Some((MatchKind::Equals, "é".to_string())));
        for pattern in ["%", "%%", "", "a%b", "%a_b%", "a\\%", "%a%b%"] {
            assert_eq!(matched(pattern), None, "{pattern}");
        }
    }
}
