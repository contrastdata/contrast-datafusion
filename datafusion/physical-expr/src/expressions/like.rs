// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::PhysicalExpr;
use crate::expressions::Literal;
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, ByteView, MAX_INLINE_VIEW_LEN,
    StringArrayType,
};
use arrow::buffer::{BooleanBuffer, Buffer};
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, assert_or_internal_err};
use datafusion_expr::{ColumnarValue, Operator};
use datafusion_physical_expr_common::datum::apply_cmp;
use datafusion_physical_expr_common::distinct_views::evaluate_distinct;
use datafusion_physical_expr_common::fingerprint::{Fingerprinter, NoFingerprint};
use memchr::memmem::Finder;
use std::hash::Hash;
use std::sync::Arc;

// Like expression
#[derive(Debug, Eq)]
pub struct LikeExpr {
    negated: bool,
    case_insensitive: bool,
    expr: Arc<dyn PhysicalExpr>,
    pattern: Arc<dyn PhysicalExpr>,
    /// The segments of a literal pattern that match by substring search.
    segments: Option<LikeSegments>,
    /// The string that a literal pattern looks for anywhere in a value.
    contains: Option<Contains>,
}

/// A case-sensitive `LIKE` pattern of one literal segment between two `%`.
#[derive(Debug)]
struct Contains(Finder<'static>);

impl PartialEq for Contains {
    fn eq(&self, _other: &Self) -> bool {
        // The pattern it is derived from is compared.
        true
    }
}

impl Eq for Contains {}

impl Contains {
    fn try_new(pattern: &str) -> Option<Self> {
        let segment = pattern.strip_prefix('%')?.strip_suffix('%')?;
        (!segment.is_empty() && !segment.contains(['%', '_', '\\']))
            .then(|| Self(Finder::new(segment).into_owned()))
    }

    /// Whether each of `views` contains the segment, found by one search of all the bytes of
    /// `buffers`: strings that share their bytes are searched once, and where the segment is
    /// rare, as it is in most batches, hardly any string is looked at. `None` where that may
    /// cost more than a search of each string: if the buffers hold much besides the strings,
    /// as after a filter, or if many strings match.
    fn evaluate(&self, views: &[u128], buffers: &[Buffer]) -> Option<BooleanBuffer> {
        const INLINE: usize = MAX_INLINE_VIEW_LEN as usize;
        let length = |view: u128| view as u32 as usize;
        let needle = self.0.needle().len();
        let used = views
            .iter()
            .map(|view| length(*view))
            .filter(|length| *length > INLINE)
            .sum::<usize>();
        if buffers.iter().map(Buffer::len).sum::<usize>() > used + used / 8 {
            return None;
        }
        // Where the segment starts in each buffer.
        let mut most = views.len() / 8;
        let mut hits = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            let mut starts: Vec<usize> = vec![];
            let mut from = 0;
            while let Some(position) = self.0.find(&buffer[from..]) {
                most = most.checked_sub(1)?;
                starts.push(from + position);
                // One hit can hide another that overlaps it and lies in the next string.
                from += position + 1;
            }
            hits.push(starts);
        }
        if needle > INLINE && hits.iter().all(Vec::is_empty) {
            return Some(BooleanBuffer::new_unset(views.len()));
        }
        Some(BooleanBuffer::collect_bool(views.len(), |row| {
            let view = views[row];
            let length = length(view);
            if length < needle {
                false
            } else if length <= INLINE {
                self.0.find(&view.to_le_bytes()[4..4 + length]).is_some()
            } else {
                let view = ByteView::from(view);
                let start = view.offset as usize;
                let hits = &hits[view.buffer_index as usize];
                // The hit has to end in the string, too.
                !hits.is_empty()
                    && hits
                        .get(hits.partition_point(|hit| *hit < start))
                        .is_some_and(|hit| hit + needle <= start + length)
            }
        }))
    }
}

/// A case-sensitive `LIKE` pattern of at least two literal segments between
/// `%` wildcards, without `_` or escapes, which a value matches if it starts
/// with the first segment unless the pattern starts with `%`, ends with the
/// last unless the pattern ends with `%`, and holds the others in order
/// between them.
#[derive(Debug)]
struct LikeSegments {
    prefix: Option<String>,
    inner: Vec<Finder<'static>>,
    suffix: Option<String>,
}

impl PartialEq for LikeSegments {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for LikeSegments {}

impl LikeSegments {
    /// The segments of `pattern` when it has the form they match.
    fn try_new(pattern: &str) -> Option<Self> {
        if pattern.contains(['_', '\\']) {
            return None;
        }
        let parts = pattern.split('%').collect::<Vec<_>>();
        let (first, rest) = parts.split_first()?;
        let (last, middle) = rest.split_last()?;
        let inner = middle
            .iter()
            .filter(|part| !part.is_empty())
            .map(|part| Finder::new(part.as_bytes()).into_owned())
            .collect::<Vec<_>>();
        let prefix = (!first.is_empty()).then(|| first.to_string());
        let suffix = (!last.is_empty()).then(|| last.to_string());
        let literals =
            inner.len() + usize::from(prefix.is_some()) + usize::from(suffix.is_some());
        (literals >= 2).then_some(Self {
            prefix,
            inner,
            suffix,
        })
    }

    fn matches(&self, value: &[u8]) -> bool {
        let mut end = value.len();
        if let Some(suffix) = &self.suffix {
            if !value.ends_with(suffix.as_bytes()) {
                return false;
            }
            end -= suffix.len();
        }
        let mut start = 0;
        if let Some(prefix) = &self.prefix {
            if !value[..end].starts_with(prefix.as_bytes()) {
                return false;
            }
            start = prefix.len();
        }
        for finder in &self.inner {
            match finder.find(&value[start..end]) {
                Some(at) => start += at + finder.needle().len(),
                None => return false,
            }
        }
        true
    }

    /// Whether each string of `array` matches, or does not if `negated`;
    /// `None` if `array` holds no strings.
    fn evaluate(&self, array: &ArrayRef, negated: bool) -> Option<BooleanArray> {
        let matches = match array.data_type() {
            DataType::Utf8 => self.matches_all(&array.as_string::<i32>()),
            DataType::LargeUtf8 => self.matches_all(&array.as_string::<i64>()),
            DataType::Utf8View => self.matches_all(&array.as_string_view()),
            _ => return None,
        };
        let values = if negated { !&matches } else { matches };
        Some(BooleanArray::new(values, array.nulls().cloned()))
    }

    fn matches_all<'a>(&self, array: &impl StringArrayType<'a>) -> BooleanBuffer {
        BooleanBuffer::collect_bool(array.len(), |row| {
            self.matches(array.value(row).as_bytes())
        })
    }
}

// Manually derive PartialEq and Hash to work around https://github.com/rust-lang/rust/issues/78808
impl PartialEq for LikeExpr {
    fn eq(&self, other: &Self) -> bool {
        self.negated == other.negated
            && self.case_insensitive == other.case_insensitive
            && self.expr.eq(&other.expr)
            && self.pattern.eq(&other.pattern)
    }
}

impl Hash for LikeExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.negated.hash(state);
        self.case_insensitive.hash(state);
        self.expr.hash(state);
        self.pattern.hash(state);
    }
}

impl LikeExpr {
    pub fn new(
        negated: bool,
        case_insensitive: bool,
        expr: Arc<dyn PhysicalExpr>,
        pattern: Arc<dyn PhysicalExpr>,
    ) -> Self {
        let literal = pattern
            .downcast_ref::<Literal>()
            .filter(|_| !case_insensitive)
            .and_then(|literal| literal.value().try_as_str().flatten());
        let segments = literal.and_then(LikeSegments::try_new);
        let contains = literal.and_then(Contains::try_new);
        Self {
            negated,
            case_insensitive,
            expr,
            pattern,
            segments,
            contains,
        }
    }

    /// Is negated
    pub fn negated(&self) -> bool {
        self.negated
    }

    /// Is case insensitive
    pub fn case_insensitive(&self) -> bool {
        self.case_insensitive
    }

    /// Input expression
    pub fn expr(&self) -> &Arc<dyn PhysicalExpr> {
        &self.expr
    }

    /// Pattern expression
    pub fn pattern(&self) -> &Arc<dyn PhysicalExpr> {
        &self.pattern
    }

    /// Whether each value of `lhs` matches the pattern `rhs`, or does not if negated.
    fn matches(&self, lhs: &ColumnarValue, rhs: &ColumnarValue) -> Result<ColumnarValue> {
        if let (Some(segments), ColumnarValue::Array(array)) = (&self.segments, lhs)
            && let Some(result) = segments.evaluate(array, self.negated)
        {
            return Ok(ColumnarValue::Array(Arc::new(result)));
        }
        let op = match (self.negated, self.case_insensitive) {
            (false, false) => Operator::LikeMatch,
            (false, true) => Operator::ILikeMatch,
            (true, false) => Operator::NotLikeMatch,
            (true, true) => Operator::NotILikeMatch,
        };
        apply_cmp(op, lhs, rhs)
    }

    /// Operator name
    fn op_name(&self) -> &str {
        match (self.negated, self.case_insensitive) {
            (false, false) => "LIKE",
            (true, false) => "NOT LIKE",
            (false, true) => "ILIKE",
            (true, true) => "NOT ILIKE",
        }
    }
}

impl std::fmt::Display for LikeExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} {} {}", self.expr, self.op_name(), self.pattern)
    }
}

impl PhysicalExpr for LikeExpr {
    fn fingerprint(&self, state: &mut Fingerprinter) -> Result<(), NoFingerprint> {
        let Self {
            negated,
            case_insensitive,
            expr: _,
            pattern: _,
            // What a literal pattern compiles to.
            segments: _,
            contains: _,
        } = self;
        state.write_bool(*negated);
        state.write_bool(*case_insensitive);
        Ok(())
    }

    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        Ok(self.expr.nullable(input_schema)? || self.pattern.nullable(input_schema)?)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let lhs = self.expr.evaluate(batch)?;
        if let (Some(contains), ColumnarValue::Array(array)) = (&self.contains, &lhs)
            && let Some(array) = array.as_string_view_opt()
            && let Some(found) = contains.evaluate(array.views(), array.data_buffers())
        {
            let found = if self.negated { !&found } else { found };
            let result = BooleanArray::new(found, array.nulls().cloned());
            return Ok(ColumnarValue::Array(Arc::new(result)));
        }
        let rhs = self.pattern.evaluate(batch)?;
        if let (ColumnarValue::Array(array), ColumnarValue::Scalar(_)) = (&lhs, &rhs) {
            let repeated = evaluate_distinct(array, |distinct| {
                let rows = distinct.len();
                self.matches(&ColumnarValue::Array(distinct), &rhs)?
                    .into_array(rows)
            })?;
            if let Some(repeated) = repeated {
                return Ok(ColumnarValue::Array(repeated));
            }
        }
        self.matches(&lhs, &rhs)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.expr, &self.pattern]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(LikeExpr::new(
            self.negated,
            self.case_insensitive,
            Arc::clone(&children[0]),
            Arc::clone(&children[1]),
        )))
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.expr.fmt_sql(f)?;
        write!(f, " {} ", self.op_name())?;
        self.pattern.fmt_sql(f)
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalExprNode>> {
        use datafusion_proto_models::protobuf;

        let Self {
            negated,
            case_insensitive,
            expr,
            pattern,
            segments: _, // Derived from the pattern.
            contains: _, // Likewise.
        } = self;

        Ok(Some(protobuf::PhysicalExprNode {
            expr_id: None,
            expr_type: Some(protobuf::physical_expr_node::ExprType::LikeExpr(Box::new(
                protobuf::PhysicalLikeExprNode {
                    negated: *negated,
                    case_insensitive: *case_insensitive,
                    expr: Some(Box::new(ctx.encode_child(expr)?)),
                    pattern: Some(Box::new(ctx.encode_child(pattern)?)),
                },
            ))),
        }))
    }
}

#[cfg(feature = "proto")]
impl LikeExpr {
    /// Reconstruct a [`LikeExpr`] from its protobuf representation.
    ///
    /// Takes the whole [`PhysicalExprNode`] so the decode signature matches
    /// other migrated expressions and can inspect outer-node metadata if
    /// needed in the future.
    ///
    /// [`PhysicalExprNode`]: datafusion_proto_models::protobuf::PhysicalExprNode
    pub fn try_from_proto(
        node: &datafusion_proto_models::protobuf::PhysicalExprNode,
        ctx: &datafusion_physical_expr_common::physical_expr::proto_decode::PhysicalExprDecodeCtx<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        use datafusion_physical_expr_common::expect_expr_variant;
        use datafusion_proto_models::protobuf;

        let like_expr = expect_expr_variant!(
            node,
            protobuf::physical_expr_node::ExprType::LikeExpr,
            "LikeExpr",
        );

        let protobuf::PhysicalLikeExprNode {
            negated,
            case_insensitive,
            expr,
            pattern,
        } = like_expr.as_ref();

        Ok(Arc::new(LikeExpr::new(
            *negated,
            *case_insensitive,
            ctx.decode_required_expression(expr.as_deref(), "LikeExpr", "expr")?,
            ctx.decode_required_expression(pattern.as_deref(), "LikeExpr", "pattern")?,
        )))
    }
}

/// used for optimize Dictionary like
fn can_like_type(from_type: &DataType) -> bool {
    match from_type {
        DataType::Dictionary(_, inner_type_from) => **inner_type_from == DataType::Utf8,
        _ => false,
    }
}

/// Create a like expression, erroring if the argument types are not compatible.
pub fn like(
    negated: bool,
    case_insensitive: bool,
    expr: Arc<dyn PhysicalExpr>,
    pattern: Arc<dyn PhysicalExpr>,
    input_schema: &Schema,
) -> Result<Arc<dyn PhysicalExpr>> {
    let expr_type = &expr.data_type(input_schema)?;
    let pattern_type = &pattern.data_type(input_schema)?;
    assert_or_internal_err!(
        expr_type.eq(pattern_type) || can_like_type(expr_type),
        "The type of {expr_type} AND {pattern_type} of like physical should be same"
    );
    Ok(Arc::new(LikeExpr::new(
        negated,
        case_insensitive,
        expr,
        pattern,
    )))
}

#[cfg(test)]
mod test {
    use super::*;

    use crate::expressions::{col, lit};
    use arrow::array::*;
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;
    use datafusion_common::cast::as_boolean_array;
    use datafusion_physical_expr_common::physical_expr::fmt_sql;

    #[test]
    fn segment_patterns_match_as_the_like_kernel_does() -> Result<()> {
        let values: Vec<Option<&str>> = vec![
            Some(""),
            Some("ab"),
            Some("aab"),
            Some("abab"),
            Some("a special b requests c"),
            Some("requests special"),
            Some("specialrequests"),
            Some("special requests"),
            Some("x special y"),
            Some("ünï special cödé requests"),
            None,
        ];
        let patterns = [
            "%special%requests%",
            "special%requests",
            "%special%requests",
            "special%requests%",
            "a%b",
            "ab%b",
            "a%a%b",
            "%a%%b%",
            "ünï%requests",
        ];
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(values.clone())),
            Arc::new(LargeStringArray::from(values.clone())),
            Arc::new(StringViewArray::from(values.clone())),
        ];
        for pattern in patterns {
            for array in &arrays {
                let schema =
                    Schema::new(vec![Field::new("a", array.data_type().clone(), true)]);
                let batch = RecordBatch::try_new(
                    Arc::new(schema.clone()),
                    vec![Arc::clone(array)],
                )?;
                for negated in [false, true] {
                    let literal = lit(ScalarValue::try_from_string(
                        pattern.to_string(),
                        array.data_type(),
                    )?);
                    let expr = LikeExpr::new(negated, false, col("a", &schema)?, literal);
                    assert!(expr.segments.is_some(), "{pattern}");
                    let found = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
                    let op = if negated {
                        Operator::NotLikeMatch
                    } else {
                        Operator::LikeMatch
                    };
                    let expected = apply_cmp(
                        op,
                        &ColumnarValue::Array(Arc::clone(array)),
                        &ColumnarValue::Scalar(ScalarValue::try_from_string(
                            pattern.to_string(),
                            array.data_type(),
                        )?),
                    )?
                    .into_array(batch.num_rows())?;
                    assert_eq!(found.as_ref(), expected.as_ref(), "{pattern} {negated}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_search_of_the_buffers_finds_what_one_of_each_string_does() -> Result<()> {
        // Letters so few that segments overlap, and cross from one string to the next.
        let mut state = 1u64;
        let mut text = |length: usize| {
            let letters = (0..length).map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ['a', 'a', 'b'][(state >> 40) as usize % 3]
            });
            letters.collect::<String>()
        };
        let strings = (0..500).map(|i| text(i * 7 % 31)).collect::<Vec<_>>();
        let rows = (0..3000).map(|row| (row * 11 + row / 9) % strings.len());
        let of = |row: usize| (!row.is_multiple_of(13)).then(|| strings[row].as_str());
        let plain = StringArray::from_iter(rows.clone().map(of));
        // Strings back to back in two buffers, each once, though rows share them.
        let mut buffers = [vec![], vec![]];
        let views = strings.iter().enumerate().map(|(i, string)| {
            let buffer = &mut buffers[i / 300];
            let offset = buffer.len() as u32;
            if string.len() > 12 {
                buffer.extend_from_slice(string.as_bytes());
            }
            make_view(string.as_bytes(), (i / 300) as u32, offset)
        });
        let views = views.collect::<Vec<_>>();
        let shared = StringViewArray::try_new(
            rows.clone().map(|row| views[row]).collect(),
            buffers.map(Buffer::from).to_vec(),
            Some(rows.clone().map(|row| !row.is_multiple_of(13)).collect()),
        )?;
        let mut searched = 0;
        for segment in ["aaaaaaaa", "abaabaab", "aaaaaaaaaaaab", "absent", "a"] {
            let pattern = format!("%{segment}%");
            let contains = Contains::try_new(&pattern).expect("one segment");
            let found = contains.evaluate(shared.views(), shared.data_buffers());
            searched += usize::from(found.is_some());
            for negated in [false, true] {
                let evaluate = |array: ArrayRef, literal: ScalarValue| {
                    let field = Field::new("a", array.data_type().clone(), true);
                    let schema = Arc::new(Schema::new(vec![field]));
                    let expr =
                        LikeExpr::new(negated, false, col("a", &schema)?, lit(literal));
                    let rows = array.len();
                    let batch = RecordBatch::try_new(schema, vec![array])?;
                    expr.evaluate(&batch)?.into_array(rows)
                };
                assert_eq!(
                    evaluate(
                        Arc::new(shared.clone()),
                        ScalarValue::Utf8View(Some(pattern.clone()))
                    )?
                    .as_ref(),
                    evaluate(
                        Arc::new(plain.clone()),
                        ScalarValue::Utf8(Some(pattern.clone()))
                    )?
                    .as_ref(),
                    "{pattern} {negated}"
                );
            }
        }
        // All but the segment that nearly every string has.
        assert_eq!(searched, 4);
        // Not where the buffers hold much that no row reads.
        let few = shared.slice(0, 100);
        let contains = Contains::try_new("%absent%").expect("one segment");
        assert!(contains.evaluate(few.views(), few.data_buffers()).is_none());
        for pattern in ["%", "%%", "a%", "%a", "%a_b%", "%a%b%", "%a\\%b%"] {
            assert!(Contains::try_new(pattern).is_none(), "{pattern}");
        }
        Ok(())
    }

    #[test]
    fn repeated_views_match_as_plain_strings_do() -> Result<()> {
        let values = [
            Some("https://example.com/a/special/page?requests=1"),
            Some("https://example.com/an/ordinary/page"),
            Some(""),
            None,
            Some("special"),
        ];
        let rows =
            UInt32Array::from_iter_values((0..4096).map(|row| (row * 3 + row / 7) % 5));
        let views =
            arrow::compute::take(&StringViewArray::from(values.to_vec()), &rows, None)?;
        let plain =
            arrow::compute::take(&StringArray::from(values.to_vec()), &rows, None)?;
        let matches = |array: &ArrayRef, pattern: &str, negated, case_insensitive| {
            let schema =
                Schema::new(vec![Field::new("a", array.data_type().clone(), true)]);
            let expr = LikeExpr::new(
                negated,
                case_insensitive,
                col("a", &schema)?,
                lit(ScalarValue::try_from_string(
                    pattern.to_string(),
                    array.data_type(),
                )?),
            );
            let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::clone(array)])?;
            expr.evaluate(&batch)?.into_array(batch.num_rows())
        };
        for pattern in [
            "%special%",
            "%SPECIAL%",
            "%special%requests%",
            "s_ecial",
            "",
        ] {
            for negated in [false, true] {
                for case_insensitive in [false, true] {
                    assert_eq!(
                        matches(&views, pattern, negated, case_insensitive)?.as_ref(),
                        matches(&plain, pattern, negated, case_insensitive)?.as_ref(),
                        "{pattern} {negated} {case_insensitive}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn patterns_of_one_segment_or_with_wildcards_for_a_character_have_no_segments()
    -> Result<()> {
        for pattern in ["%special%", "special%", "%special", "special", "a_b%c", "%"] {
            assert!(LikeSegments::try_new(pattern).is_none(), "{pattern}");
        }
        Ok(())
    }

    macro_rules! test_like {
        ($A_VEC:expr, $B_VEC:expr, $VEC:expr, $NULLABLE: expr, $NEGATED:expr, $CASE_INSENSITIVE:expr,) => {{
            let schema = Schema::new(vec![
                Field::new("a", DataType::Utf8, $NULLABLE),
                Field::new("b", DataType::Utf8, $NULLABLE),
            ]);
            let a = StringArray::from($A_VEC);
            let b = StringArray::from($B_VEC);

            let expression = like(
                $NEGATED,
                $CASE_INSENSITIVE,
                col("a", &schema)?,
                col("b", &schema)?,
                &schema,
            )?;
            let batch = RecordBatch::try_new(
                Arc::new(schema.clone()),
                vec![Arc::new(a), Arc::new(b)],
            )?;

            // compute
            let result = expression
                .evaluate(&batch)?
                .into_array(batch.num_rows())
                .expect("Failed to convert to array");
            let result =
                as_boolean_array(&result).expect("failed to downcast to BooleanArray");
            let expected = &BooleanArray::from($VEC);
            assert_eq!(expected, result);
        }};
    }

    #[test]
    fn like_op() -> Result<()> {
        test_like!(
            vec!["hello world", "world"],
            vec!["%hello%", "%hello%"],
            vec![true, false],
            false,
            false,
            false,
        ); // like
        test_like!(
            vec![Some("hello world"), None, Some("world")],
            vec![Some("%hello%"), None, Some("%hello%")],
            vec![Some(false), None, Some(true)],
            true,
            true,
            false,
        ); // not like
        test_like!(
            vec!["hello world", "world"],
            vec!["%helLo%", "%helLo%"],
            vec![true, false],
            false,
            false,
            true,
        ); // ilike
        test_like!(
            vec![Some("hello world"), None, Some("world")],
            vec![Some("%helLo%"), None, Some("%helLo%")],
            vec![Some(false), None, Some(true)],
            true,
            true,
            true,
        ); // not ilike

        Ok(())
    }

    #[test]
    fn test_fmt_sql() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Utf8, false),
            Field::new("b", DataType::Utf8, false),
        ]);

        let expr = like(
            false,
            false,
            col("a", &schema)?,
            col("b", &schema)?,
            &schema,
        )?;

        // Display format
        let display_string = expr.to_string();
        assert_eq!(display_string, "a@0 LIKE b@1");

        // fmt_sql format
        let sql_string = fmt_sql(expr.as_ref()).to_string();
        assert_eq!(sql_string, "a LIKE b");

        Ok(())
    }
}

/// Tests for the `try_to_proto` / `try_from_proto` hooks.
#[cfg(all(test, feature = "proto"))]
mod proto_tests {
    use super::*;
    use crate::expressions::{Column, col};
    use crate::proto_test_util::{
        StubDecoder, StubEncoder, UnreachableDecoder, column_node,
    };
    use arrow::datatypes::Field;
    use datafusion_common::DataFusionError;
    use datafusion_physical_expr_common::physical_expr::proto_decode::PhysicalExprDecodeCtx;
    use datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx;
    use datafusion_proto_models::protobuf::{
        PhysicalExprNode, PhysicalLikeExprNode, physical_expr_node,
    };

    /// Build a `LikeExpr` proto node with the given children.
    fn like_node(
        negated: bool,
        case_insensitive: bool,
        expr: Option<Box<PhysicalExprNode>>,
        pattern: Option<Box<PhysicalExprNode>>,
    ) -> PhysicalExprNode {
        PhysicalExprNode {
            expr_id: None,
            expr_type: Some(physical_expr_node::ExprType::LikeExpr(Box::new(
                PhysicalLikeExprNode {
                    negated,
                    case_insensitive,
                    expr,
                    pattern,
                },
            ))),
        }
    }

    /// A `LikeExpr` over two `Utf8` columns with both flags set, so the
    /// `negated` / `case_insensitive` wiring is actually exercised.
    fn like_fixture() -> LikeExpr {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Utf8, false),
            Field::new("b", DataType::Utf8, false),
        ]);
        LikeExpr::new(
            true,
            true,
            col("a", &schema).unwrap(),
            col("b", &schema).unwrap(),
        )
    }

    #[test]
    fn try_to_proto_encodes_like_expr() {
        let like = like_fixture();
        let encoder = StubEncoder::ok();
        let ctx = PhysicalExprEncodeCtx::new(&encoder);

        let node = like
            .try_to_proto(&ctx)
            .unwrap()
            .expect("LikeExpr should encode to Some(node)");

        // Built-in exprs never set expr_id; only dynamic filters do.
        assert!(node.expr_id.is_none());
        let like_node = match node.expr_type {
            Some(physical_expr_node::ExprType::LikeExpr(boxed)) => *boxed,
            other => panic!("expected a LikeExpr node, got {other:?}"),
        };
        assert!(like_node.negated);
        assert!(like_node.case_insensitive);
        assert!(like_node.expr.is_some());
        assert!(like_node.pattern.is_some());
    }

    #[test]
    fn try_to_proto_propagates_expr_encode_error() {
        let like = like_fixture();
        let encoder = StubEncoder::failing_on(1);
        let ctx = PhysicalExprEncodeCtx::new(&encoder);
        let err = like.try_to_proto(&ctx).unwrap_err();
        assert!(matches!(err, DataFusionError::Internal(msg) if msg.contains("call 1")));
    }

    #[test]
    fn try_to_proto_propagates_pattern_encode_error() {
        let like = like_fixture();
        let encoder = StubEncoder::failing_on(2);
        let ctx = PhysicalExprEncodeCtx::new(&encoder);
        let err = like.try_to_proto(&ctx).unwrap_err();
        assert!(matches!(err, DataFusionError::Internal(msg) if msg.contains("call 2")));
    }

    #[test]
    fn try_from_proto_decodes_like_expr() {
        let node = like_node(
            true,
            true,
            Some(Box::new(column_node("a"))),
            Some(Box::new(column_node("b"))),
        );
        let schema = Schema::empty();
        let decoder = StubDecoder::ok();
        let ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);

        let decoded = LikeExpr::try_from_proto(&node, &ctx).unwrap();
        let like = decoded
            .downcast_ref::<LikeExpr>()
            .expect("decoded expr should be a LikeExpr");
        assert!(like.negated());
        assert!(like.case_insensitive());
        assert!(like.expr().downcast_ref::<Column>().is_some());
        assert!(like.pattern().downcast_ref::<Column>().is_some());
    }

    #[test]
    fn try_from_proto_rejects_non_like_node() {
        let node = column_node("a");
        let schema = Schema::empty();
        let decoder = UnreachableDecoder;
        let ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);
        let err = LikeExpr::try_from_proto(&node, &ctx).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::Internal(msg) if msg.contains("PhysicalExprNode is not a LikeExpr")
        ));
    }

    #[test]
    fn try_from_proto_rejects_missing_expr() {
        let node = like_node(false, false, None, Some(Box::new(column_node("b"))));
        let schema = Schema::empty();
        let decoder = UnreachableDecoder;
        let ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);
        let err = LikeExpr::try_from_proto(&node, &ctx).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::Internal(msg) if msg.contains("LikeExpr is missing required field 'expr'")
        ));
    }

    #[test]
    fn try_from_proto_rejects_missing_pattern() {
        let node = like_node(false, false, Some(Box::new(column_node("a"))), None);
        let schema = Schema::empty();
        // `expr` is present, so it is decoded before the missing-`pattern`
        // check fires; use a decoder that succeeds for that first child.
        let decoder = StubDecoder::ok();
        let ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);
        let err = LikeExpr::try_from_proto(&node, &ctx).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::Internal(msg) if msg.contains("LikeExpr is missing required field 'pattern'")
        ));
    }

    #[test]
    fn try_from_proto_propagates_expr_decode_error() {
        let node = like_node(
            false,
            false,
            Some(Box::new(column_node("a"))),
            Some(Box::new(column_node("b"))),
        );
        let schema = Schema::empty();
        let decoder = StubDecoder::failing_on(1);
        let ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);
        let err = LikeExpr::try_from_proto(&node, &ctx).unwrap_err();
        assert!(matches!(err, DataFusionError::Internal(msg) if msg.contains("call 1")));
    }

    #[test]
    fn try_from_proto_propagates_pattern_decode_error() {
        let node = like_node(
            false,
            false,
            Some(Box::new(column_node("a"))),
            Some(Box::new(column_node("b"))),
        );
        let schema = Schema::empty();
        let decoder = StubDecoder::failing_on(2);
        let ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);
        let err = LikeExpr::try_from_proto(&node, &ctx).unwrap_err();
        assert!(matches!(err, DataFusionError::Internal(msg) if msg.contains("call 2")));
    }
}
