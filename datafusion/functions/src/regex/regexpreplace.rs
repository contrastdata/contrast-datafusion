// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Regex expressions
use memchr::memchr;

use crate::strings::sub_view;
use crate::utils::transform_leaf_type_preserving_encoding;
use arrow::array::ArrayDataBuilder;
use arrow::array::BufferBuilder;
use arrow::array::GenericStringArray;
use arrow::array::make_view;
use arrow::array::{Array, ArrayRef, OffsetSizeTrait};
use arrow::array::{ArrayAccessor, StringViewArray};
use arrow::array::{ArrayIter, AsArray, new_null_array};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, FieldRef};
use arrow_select::dictionary::garbage_collect_any_dictionary;
use datafusion_common::ScalarValue;
use datafusion_common::cast::{
    as_large_string_array, as_string_array, as_string_view_array,
};
use datafusion_common::exec_err;
use datafusion_common::plan_err;
use datafusion_common::utils::offset_span_len;
use datafusion_common::{
    Result, cast::as_generic_string_array, exec_datafusion_err, internal_err,
};
use datafusion_expr::ColumnarValue;
use datafusion_expr::function::Hint;
use datafusion_expr::{
    Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;
use regex::{CaptureLocations, Regex};

use super::compile_regex;
use regex_automata::meta;
use regex_automata::{Anchored, Input};
use regex_syntax::hir::{Class, Hir, HirKind, Look, Repetition};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

#[user_doc(
    doc_section(label = "Regular Expression Functions"),
    description = "Replaces substrings in a string that match a [regular expression](https://docs.rs/regex/latest/regex/#syntax).",
    syntax_example = "regexp_replace(str, regexp, replacement[, flags])",
    sql_example = r#"```sql
> select regexp_replace('foobarbaz', 'b(..)', 'X\\1Y', 'g');
+------------------------------------------------------------------------+
| regexp_replace(Utf8("foobarbaz"),Utf8("b(..)"),Utf8("X\1Y"),Utf8("g")) |
+------------------------------------------------------------------------+
| fooXarYXazY                                                            |
+------------------------------------------------------------------------+
SELECT regexp_replace('aBc', '(b|d)', 'Ab\\1a', 'i');
+-------------------------------------------------------------------+
| regexp_replace(Utf8("aBc"),Utf8("(b|d)"),Utf8("Ab\1a"),Utf8("i")) |
+-------------------------------------------------------------------+
| aAbBac                                                            |
+-------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/regexp.rs)
"#,
    standard_argument(name = "str", prefix = "String"),
    argument(
        name = "regexp",
        description = "Regular expression to match against.
  Can be a constant, column, or function."
    ),
    argument(
        name = "replacement",
        description = "Replacement string expression to operate on. Can be a constant, column, or function, and any combination of operators."
    ),
    argument(
        name = "flags",
        description = r#"Optional regular expression flags that control the behavior of the regular expression. Refer to the flags reference above for supported flags."#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpReplaceFunc {
    signature: Signature,
}
impl Default for RegexpReplaceFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpReplaceFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for RegexpReplaceFunc {
    fn name(&self) -> &str {
        "regexp_replace"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        transform_leaf_type_preserving_encoding(&arg_types[0], &regexp_replace_leaf_type)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let input = &args.arg_fields[0];
        let others_scalar = args.scalar_arguments.iter().skip(1).all(Option::is_some);
        let output_type = match input.data_type() {
            DataType::Dictionary(_, value_type) if !others_scalar => {
                regexp_replace_leaf_type(value_type.as_ref())?
            }
            other => self.return_type(std::slice::from_ref(other))?,
        };
        Ok(Arc::new(Field::new(self.name(), output_type, true)))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if !(3..=4).contains(&arg_types.len()) {
            return plan_err!(
                "regexp_replace expects 3 or 4 arguments, got {}",
                arg_types.len()
            );
        }
        let leaf = match &arg_types[0] {
            DataType::Dictionary(_, v) => v.as_ref(),
            other => other,
        };
        let is_string_leaf = matches!(
            leaf,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
        );
        let target = if is_string_leaf {
            regexp_replace_leaf_type(leaf)?
        } else {
            DataType::Utf8View
        };
        let first = match &arg_types[0] {
            DataType::Dictionary(k, _) if is_string_leaf => {
                DataType::Dictionary(k.clone(), Box::new(target.clone()))
            }
            _ => target.clone(),
        };
        let mut out = Vec::with_capacity(arg_types.len());
        out.push(first);
        for _ in 1..arg_types.len() {
            out.push(target.clone());
        }
        Ok(out)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let preserve_dictionary =
            matches!(args.return_field.data_type(), DataType::Dictionary(_, _));
        let mut args = args.args;

        let scalar_dict_key = if let Some(ColumnarValue::Scalar(
            ScalarValue::Dictionary(key_type, value),
        )) = args.first()
        {
            let key = key_type.clone();
            args[0] = ColumnarValue::Scalar(value.as_ref().clone());
            preserve_dictionary.then_some(key)
        } else {
            None
        };

        if let ColumnarValue::Array(array) = &args[0]
            && let DataType::Dictionary(_, value_type) = array.data_type().clone()
        {
            if preserve_dictionary {
                let compacted;
                let mut dict = array.as_any_dictionary();
                if dict.values().len() > dict.keys().len() {
                    // Filtered batches and shared Parquet dictionaries can have more
                    // values than rows, so drop unreferenced values first.
                    compacted = garbage_collect_any_dictionary(dict)?;
                    dict = compacted.as_any_dictionary();
                }
                let mut inner: Vec<ColumnarValue> = Vec::with_capacity(args.len());
                inner.push(ColumnarValue::Array(Arc::clone(dict.values())));
                inner.extend_from_slice(&args[1..]);
                let values_out = regexp_replace_func(&inner)?;
                return Ok(ColumnarValue::Array(dict.with_values(values_out)));
            }
            args[0] = ColumnarValue::Array(arrow::compute::cast(array, &value_type)?);
        }

        let len = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            });

        let is_scalar = len.is_none();
        let result = regexp_replace_func(&args)?;
        let out = if is_scalar {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&result, 0)?)
        } else {
            ColumnarValue::Array(result)
        };

        if let (Some(key_type), ColumnarValue::Scalar(scalar)) = (scalar_dict_key, &out) {
            return Ok(ColumnarValue::Scalar(ScalarValue::Dictionary(
                key_type,
                Box::new(scalar.clone()),
            )));
        }
        Ok(out)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn regexp_replace_leaf_type(dt: &DataType) -> Result<DataType> {
    use DataType::*;
    Ok(match dt {
        LargeUtf8 | LargeBinary => LargeUtf8,
        Utf8 | Binary => Utf8,
        Utf8View | BinaryView => Utf8View,
        Null => Null,
        other => {
            return plan_err!(
                "the regexp_replace can only accept strings but got {other:?}"
            );
        }
    })
}

fn regexp_replace_func(args: &[ColumnarValue]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => specialize_regexp_replace::<i32>(args),
        DataType::LargeUtf8 => specialize_regexp_replace::<i64>(args),
        DataType::Utf8View => specialize_regexp_replace::<i32>(args),
        other => {
            internal_err!("Unsupported data type {other:?} for function regexp_replace")
        }
    }
}

/// replace POSIX capture groups (like \1 or \\1) with Rust Regex group (like ${1})
/// used by regexp_replace
/// Handles both single backslash (\1) and double backslash (\\1) which can occur
/// when SQL strings with escaped backslashes are passed through
///
/// Note: \0 is converted to ${0}, which in Rust's regex replacement syntax
/// substitutes the entire match. This is consistent with POSIX behavior where
/// \0 (or &) refers to the entire matched string.
fn regex_replace_posix_groups(replacement: &str) -> String {
    static CAPTURE_GROUPS_RE_LOCK: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\{1,2}(\d+)").unwrap());
    CAPTURE_GROUPS_RE_LOCK
        .replace_all(replacement, "$${$1}")
        .into_owned()
}

/// How the fast path finds capture group 1 of the shortened pattern.
/// See [`short_extract_pattern`] for details.
enum ShortExtract {
    /// Without the capture engines of a regex.
    Split(SplitCapture),
    /// With the shortened regex, reusing capture locations to avoid per-row
    /// allocation.
    Captures {
        short_re: Regex,
        locs: CaptureLocations,
    },
}

impl ShortExtract {
    fn try_new(short_pattern: &str) -> Option<Self> {
        if let Some(split) = SplitCapture::try_new(short_pattern) {
            return Some(Self::Split(split));
        }
        let short_re = Regex::new(short_pattern).ok()?;
        if short_re.captures_len() != 2 {
            return None;
        }
        Some(Self::Captures {
            locs: short_re.capture_locations(),
            short_re,
        })
    }
}

/// A pattern `^P(C)S` split at its only capture group into `P` and `CS`, to
/// find the group without tracking captures.
///
/// A leftmost-first match takes the first way `P` matches that `CS` matches
/// right after, so the group starts where that match of `P` ends. Every match
/// of `S` has the same length, so the group ends that many bytes before the
/// end of `CS`.
struct SplitCapture {
    prefix: PrefixMatcher,
    rest: RestMatcher,
}

/// Matches `P` at the start of a value.
enum PrefixMatcher {
    /// The sequences of literals and classes that `P` matches, from the most
    /// preferred.
    Sequences(Vec<Vec<Atom>>),
    Regex(meta::Regex, Box<meta::Cache>),
}

/// A literal, or one character of a class of bytes.
#[derive(Clone)]
enum Atom {
    Literal(Literal),
    Class(Box<[bool; 256]>),
}

/// The bytes of a literal, and of one of 16 bytes or fewer, those bytes as the low ones of a
/// little-endian word with the mask of them, to compare with the next 16 bytes of a value at once.
#[derive(Clone)]
struct Literal {
    bytes: Box<[u8]>,
    word: Option<(u128, u128)>,
}

impl Literal {
    fn new(bytes: Box<[u8]>) -> Self {
        let word = (bytes.len() <= 16).then(|| {
            let mut word = [0; 16];
            let mut mask = [0; 16];
            word[..bytes.len()].copy_from_slice(&bytes);
            mask[..bytes.len()].fill(u8::MAX);
            (u128::from_le_bytes(word), u128::from_le_bytes(mask))
        });
        Self { bytes, word }
    }

    /// Whether `bytes` start with the literal.
    fn starts(&self, bytes: &[u8]) -> bool {
        match (self.word, bytes.first_chunk::<16>()) {
            (Some((word, mask)), Some(next)) => u128::from_le_bytes(*next) & mask == word,
            _ => bytes.starts_with(&self.bytes),
        }
    }

    /// The `atoms` with literals next to each other joined.
    fn joined(atoms: Vec<Atom>) -> Vec<Atom> {
        let mut joined: Vec<Atom> = Vec::with_capacity(atoms.len());
        for atom in atoms {
            match (joined.last_mut(), atom) {
                (Some(Atom::Literal(last)), Atom::Literal(next)) => {
                    *last = Self::new([&last.bytes[..], &next.bytes[..]].concat().into());
                }
                (_, atom) => joined.push(atom),
            }
        }
        joined
    }
}

/// Matches `CS` at an offset of a value.
enum RestMatcher {
    /// `C` repeats a class of bytes as often as it can and `S` is a literal
    /// that starts with none of them, so `C` takes the whole run of the class.
    Run {
        class: Box<[bool; 256]>,
        min: usize,
        suffix: Box<[u8]>,
    },
    Regex {
        re: meta::Regex,
        cache: Box<meta::Cache>,
        /// The length in bytes of every match of `S`.
        suffix_len: usize,
    },
}

/// What [`SplitCapture::search`] finds in a value.
enum SplitMatch {
    /// The pattern does not match.
    NoMatch,
    /// The pattern matches up to `end`, with its group at `group`.
    Match { group: (usize, usize), end: usize },
    /// `CS` does not match after the first way `P` matches: the pattern may
    /// still match with another.
    Unknown,
}

impl SplitCapture {
    /// Splits `pattern` if it is a concatenation that starts with `^`, has
    /// one capture group among its parts and none inside them, and ends in
    /// parts of a fixed length.
    fn try_new(pattern: &str) -> Option<Self> {
        let hir = regex_syntax::Parser::new().parse(pattern).ok()?;
        if hir.properties().explicit_captures_len() != 1 {
            return None;
        }
        let HirKind::Concat(mut parts) = hir.into_kind() else {
            return None;
        };
        if !matches!(parts.first()?.kind(), HirKind::Look(Look::Start)) {
            return None;
        }
        let group = parts
            .iter()
            .position(|part| matches!(part.kind(), HirKind::Capture(_)))?;
        let suffix = Hir::concat(parts.split_off(group + 1));
        let HirKind::Capture(capture) = parts.pop()?.into_kind() else {
            return None;
        };
        Some(Self {
            prefix: PrefixMatcher::try_new(parts)?,
            rest: RestMatcher::try_new(*capture.sub, suffix)?,
        })
    }

    fn search(&mut self, val: &str) -> SplitMatch {
        let matched = |start, (group_end, end)| SplitMatch::Match {
            group: (start, group_end),
            end,
        };
        match &mut self.prefix {
            PrefixMatcher::Sequences(sequences) => sequences
                .iter()
                .filter_map(|atoms| {
                    atoms.iter().try_fold(0, |at, atom| atom.find(val, at))
                })
                .find_map(|start| Some(matched(start, self.rest.find(val, start)?)))
                .unwrap_or(SplitMatch::NoMatch),
            PrefixMatcher::Regex(re, cache) => {
                let input = Input::new(val).anchored(Anchored::Yes);
                let Some(prefix) = re.search_half_with(cache, &input) else {
                    return SplitMatch::NoMatch;
                };
                let start = prefix.offset();
                match self.rest.find(val, start) {
                    Some(ends) => matched(start, ends),
                    None => SplitMatch::Unknown,
                }
            }
        }
    }
}

impl PrefixMatcher {
    /// Comparing more sequences than this costs more than walking an automaton.
    const MAX_SEQUENCES: usize = 8;

    /// A matcher of the concatenation of `parts`, the first of which is `^`.
    fn try_new(parts: Vec<Hir>) -> Option<Self> {
        if let Some(sequences) = Self::sequences(&Hir::concat(parts[1..].to_vec())) {
            return Some(Self::Sequences(
                sequences.into_iter().map(Literal::joined).collect(),
            ));
        }
        let re = meta::Regex::builder()
            .build_from_hir(&Hir::concat(parts))
            .ok()?;
        let cache = Box::new(re.create_cache());
        Some(Self::Regex(re, cache))
    }

    /// The sequences `hir` matches from the most preferred, when they are few.
    fn sequences(hir: &Hir) -> Option<Vec<Vec<Atom>>> {
        let sequences = match hir.kind() {
            HirKind::Empty => vec![vec![]],
            HirKind::Literal(literal) => {
                vec![vec![Atom::Literal(Literal::new(literal.0.clone()))]]
            }
            HirKind::Class(class) => {
                vec![vec![Atom::Class(Box::new(byte_class(class)?))]]
            }
            HirKind::Concat(parts) => {
                parts.iter().try_fold(vec![vec![]], |heads, part| {
                    let tails = Self::sequences(part)?;
                    (heads.len() * tails.len() <= Self::MAX_SEQUENCES).then(|| {
                        heads
                            .iter()
                            .flat_map(|head| {
                                tails.iter().map(|tail| [&head[..], tail].concat())
                            })
                            .collect()
                    })
                })?
            }
            HirKind::Alternation(alternatives) => alternatives
                .iter()
                .map(Self::sequences)
                .collect::<Option<Vec<_>>>()?
                .concat(),
            HirKind::Repetition(Repetition {
                min: 0,
                max: Some(1),
                greedy,
                sub,
            }) => {
                let mut sequences = Self::sequences(sub)?;
                sequences.insert(if *greedy { sequences.len() } else { 0 }, vec![]);
                sequences
            }
            _ => return None,
        };
        (sequences.len() <= Self::MAX_SEQUENCES).then_some(sequences)
    }
}

impl Atom {
    /// The end of this atom matched at `start` of `val`.
    fn find(&self, val: &str, start: usize) -> Option<usize> {
        match self {
            Self::Literal(literal) => literal
                .starts(&val.as_bytes()[start..])
                .then_some(start + literal.bytes.len()),
            Self::Class(class) => {
                let char = val[start..].chars().next()?;
                class[val.as_bytes()[start] as usize].then_some(start + char.len_utf8())
            }
        }
    }
}

impl RestMatcher {
    fn try_new(group: Hir, suffix: Hir) -> Option<Self> {
        let suffix_len = suffix.properties().minimum_len()?;
        if suffix.properties().maximum_len() != Some(suffix_len) {
            return None;
        }
        if let Some(run) = Self::try_new_run(&group, &suffix) {
            return Some(run);
        }
        let re = meta::Regex::builder()
            .build_from_hir(&Hir::concat(vec![group, suffix]))
            .ok()?;
        Some(Self::Regex {
            cache: Box::new(re.create_cache()),
            re,
            suffix_len,
        })
    }

    fn try_new_run(group: &Hir, suffix: &Hir) -> Option<Self> {
        // The length of a run tells that it holds a character, not how many.
        let HirKind::Repetition(Repetition {
            min: min @ 0..=1,
            max: None,
            greedy: true,
            sub,
        }) = group.kind()
        else {
            return None;
        };
        let HirKind::Class(class) = sub.kind() else {
            return None;
        };
        let class = byte_class(class)?;
        let suffix = match suffix.kind() {
            HirKind::Empty => &[][..],
            HirKind::Literal(literal) => &literal.0,
            _ => return None,
        };
        if suffix.first().is_some_and(|byte| class[*byte as usize]) {
            return None;
        }
        Some(Self::Run {
            class: Box::new(class),
            min: *min as usize,
            suffix: suffix.into(),
        })
    }

    /// The ends of the group and of `CS` matched at `start` of `val`.
    fn find(&mut self, val: &str, start: usize) -> Option<(usize, usize)> {
        match self {
            Self::Run { class, min, suffix } => {
                let bytes = &val.as_bytes()[start..];
                let run = bytes
                    .iter()
                    .position(|byte| !class[*byte as usize])
                    .unwrap_or(bytes.len());
                (run >= *min && bytes[run..].starts_with(suffix))
                    .then_some((start + run, start + run + suffix.len()))
            }
            Self::Regex {
                re,
                cache,
                suffix_len,
            } => {
                let input = Input::new(val).anchored(Anchored::Yes).range(start..);
                let end = re.search_half_with(cache, &input)?.offset();
                Some((end - *suffix_len, end))
            }
        }
    }
}

/// The bytes of the characters of `class`, when a byte of valid UTF-8 tells
/// whether its character is in `class`: `class` holds ASCII characters only,
/// or every character outside ASCII.
fn byte_class(class: &Class) -> Option<[bool; 256]> {
    let mut bytes = [false; 256];
    match class {
        Class::Unicode(class) => {
            for range in class.ranges() {
                let (start, end) = (range.start() as usize, range.end() as usize);
                if range.end().is_ascii() {
                    bytes[start..=end].fill(true);
                } else if start <= 0x80 && range.end() == char::MAX {
                    bytes[start..].fill(true);
                } else {
                    return None;
                }
            }
        }
        Class::Bytes(class) => {
            for range in class.ranges() {
                if !range.end().is_ascii() {
                    return None;
                }
                bytes[range.start() as usize..=range.end() as usize].fill(true);
            }
        }
    }
    Some(bytes)
}

/// Holds the normal compiled regex together with the optional fast path used
/// for `regexp_replace(str, '^...(capture)...*$', '\1')`.
struct OptimizedRegex {
    pattern: Box<str>,
    /// Full regex used for the normal replacement path and as a correctness
    /// fallback, compiled when a value first needs it.
    re: Option<Regex>,
    /// Precomputed state for the direct-extraction fast path, when applicable.
    short: Option<ShortExtract>,
}

impl OptimizedRegex {
    /// Builds any reusable state needed by the extraction fast path.
    ///
    /// The fast path is only enabled for single replacements where the pattern
    /// and replacement satisfy [`short_extract_pattern`].
    fn try_new(pattern: &str, limit: usize, replacement: &str) -> Result<Self> {
        let short = if limit == 1 {
            short_extract_pattern(pattern, replacement).and_then(ShortExtract::try_new)
        } else {
            None
        };

        let mut optimized = Self {
            pattern: pattern.into(),
            re: None,
            short,
        };
        if optimized.short.is_none() {
            optimized.re()?;
        }
        Ok(optimized)
    }

    fn re(&mut self) -> Result<&Regex> {
        match &mut self.re {
            Some(re) => Ok(re),
            re => Ok(re.insert(compile_regex("regexp_replace", &self.pattern, None)?)),
        }
    }

    /// Applies the direct-extraction fast path when it preserves the result of
    /// `Regex::replacen`; otherwise falls back to the full regex replacement.
    fn replacen<'v>(
        &mut self,
        val: &'v str,
        limit: usize,
        replacement: &str,
    ) -> Result<Cow<'v, str>> {
        let found = match self.short.as_mut() {
            // If this pattern is not eligible for direct extraction, use the full regex.
            None => return Ok(self.re()?.replacen(val, limit, replacement)),
            Some(ShortExtract::Split(split)) => match split.search(val) {
                SplitMatch::Match { group, end } => Some((Some(group), end)),
                SplitMatch::NoMatch => None,
                SplitMatch::Unknown => {
                    return Ok(self.re()?.replacen(val, limit, replacement));
                }
            },
            Some(ShortExtract::Captures { short_re, locs }) => short_re
                .captures_read(locs, val)
                .map(|matched| (locs.get(1), matched.end())),
        };
        // If the shortened regex does not match, the original anchored regex would
        // also leave the input unchanged.
        let Some((group, match_end)) = found else {
            return Ok(Cow::Borrowed(val));
        };

        if memchr(b'\n', &val.as_bytes()[match_end..]).is_some() {
            // If there is a newline after the match, we can't use the short
            // regex since it won't match across lines. Fall back to the full
            // regex replacement.
            return Ok(self.re()?.replacen(val, limit, replacement));
        }
        // The fast path only applies to `${1}` replacements, so the result is
        // either capture group 1 or the empty string if that group did not match.
        if let Some((start, end)) = group {
            Ok(Cow::Borrowed(&val[start..end]))
        } else {
            Ok(Cow::Borrowed(""))
        }
    }
}

/// For anchored patterns like `^...(capture)....*$` where the replacement
/// is `\1`, the pattern without its trailing `.*$`: finding capture group 1
/// of this shorter pattern extracts the result directly — no `expand()`, no
/// `String` allocation.
/// This pattern appears in ClickBench Q28: which uses a regexp like
/// `^https?://(?:www\.)?([^/]+)/.*$`
fn short_extract_pattern<'a>(pattern: &'a str, replacement: &str) -> Option<&'a str> {
    if replacement != "${1}" || !pattern.starts_with('^') {
        return None;
    }
    pattern.strip_suffix(".*$")
}

/// Replaces substring(s) matching a PCRE-like regular expression.
///
/// The full list of supported features and syntax can be found at
/// <https://docs.rs/regex/latest/regex/#syntax>
///
/// Supported flags with the addition of 'g' can be found at
/// <https://docs.rs/regex/latest/regex/#grouping-and-flags>
///
/// # Examples
///
/// ```ignore
/// # use datafusion::prelude::*;
/// # use datafusion::error::Result;
/// # #[tokio::main]
/// # async fn main() -> Result<()> {
/// let ctx = SessionContext::new();
/// let df = ctx.read_csv("tests/data/regex.csv", CsvReadOptions::new()).await?;
///
/// // use the regexp_replace function to replace substring(s) without flags
/// let df = df.with_column(
///     "a",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement")])
/// )?;
/// // use the regexp_replace function to replace substring(s) with flags
/// let df = df.with_column(
///     "b",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement"), col("flags")]),
/// )?;
///
/// // literals can be used as well
/// let df = df.with_column(
///     "c",
///     regexp_replace(vec![lit("foobarbequebaz"), lit("(bar)(beque)"), lit(r"\2")]),
/// )?;
///
/// df.show().await?;
///
/// # Ok(())
/// # }
/// ```
pub fn regexp_replace<'a, T: OffsetSizeTrait, U>(
    string_array: U,
    pattern_array: U,
    replacement_array: U,
    flags_array: Option<U>,
) -> Result<ArrayRef>
where
    U: ArrayAccessor<Item = &'a str>,
{
    // Default implementation for regexp_replace, assumes all args are arrays
    // and args is a sequence of 3 or 4 elements.

    // creating Regex is expensive so create hashmap for memoization
    let mut patterns: HashMap<String, Regex> = HashMap::new();

    let datatype = string_array.data_type().to_owned();

    let string_array_iter = ArrayIter::new(string_array);
    let pattern_array_iter = ArrayIter::new(pattern_array);
    let replacement_array_iter = ArrayIter::new(replacement_array);

    match flags_array {
        None => {
            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .map(|((string, pattern), replacement)| {
                    match (string, pattern, replacement) {
                        (Some(string), Some(pattern), Some(replacement)) => {
                            let replacement = regex_replace_posix_groups(replacement);
                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(pattern) {
                                Some(re) => Ok(re),
                                None => {
                                    match compile_regex("regexp_replace", pattern, None) {
                                        Ok(re) => {
                                            patterns.insert(pattern.to_string(), re);
                                            Ok(patterns.get(pattern).unwrap())
                                        }
                                        Err(err) => Err(err),
                                    }
                                }
                            };

                            Some(re.map(|re| re.replace(string, replacement.as_str())))
                                .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
        Some(flags_array) => {
            let flags_array_iter = ArrayIter::new(flags_array);
            // Reused across rows to build the pattern cache key
            let mut pattern_buf = String::new();

            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .zip(flags_array_iter)
                .map(|(((string, pattern), replacement), flags)| {
                    match (string, pattern, replacement, flags) {
                        (Some(string), Some(pattern), Some(replacement), Some(flags)) => {
                            let replacement = regex_replace_posix_groups(replacement);

                            // format flags into rust pattern
                            let replace_all = flags.contains('g');
                            let flags = flags.replace('g', "");
                            pattern_buf.clear();
                            if !flags.is_empty() {
                                pattern_buf.push_str("(?");
                                pattern_buf.push_str(&flags);
                                pattern_buf.push(')');
                            }
                            pattern_buf.push_str(pattern);
                            let pattern = pattern_buf.as_str();

                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(pattern) {
                                Some(re) => Ok(re),
                                None => {
                                    match compile_regex("regexp_replace", pattern, None) {
                                        Ok(re) => {
                                            patterns.insert(pattern.to_string(), re);
                                            Ok(patterns.get(pattern).unwrap())
                                        }
                                        Err(err) => Err(err),
                                    }
                                }
                            };

                            Some(re.map(|re| {
                                if replace_all {
                                    re.replace_all(string, replacement.as_str())
                                } else {
                                    re.replace(string, replacement.as_str())
                                }
                            }))
                            .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}

/// Get the first argument from the given string array.
///
/// Note: If the array is empty or the first argument is null,
/// then aborts early.
macro_rules! fetch_string_arg {
    ($ARG:expr, $NAME:expr, $ARRAY_SIZE:expr) => {{
        let string_array_type = ($ARG).data_type();
        match string_array_type {
            dt if $ARG.len() == 0 || $ARG.is_null(0) => {
                // Mimicking the existing behavior of regexp_replace, if any of the scalar arguments
                // are actually null, then the result will be an array of the same size as the first argument with all nulls.
                //
                // Also acts like an early abort mechanism when the input array is empty.
                return Ok(new_null_array(dt, $ARRAY_SIZE));
            }
            DataType::Utf8 => {
                let array = as_string_array($ARG)?;
                array.value(0)
            }
            DataType::LargeUtf8 => {
                let array = as_large_string_array($ARG)?;
                array.value(0)
            }
            DataType::Utf8View => {
                let array = as_string_view_array($ARG)?;
                array.value(0)
            }
            _ => unreachable!(
                "Invalid data type for regexp_replace: {}",
                string_array_type
            ),
        }
    }};
}
/// The most patterns [`RecentRegex`] keeps compiled on each thread.
const RECENT_PATTERNS: usize = 8;

thread_local! {
    /// The compiled replacements a thread used last, by limit and replacement.
    static RECENT: RefCell<Vec<(usize, String, OptimizedRegex)>> =
        const { RefCell::new(Vec::new()) };
}

/// A compiled replacement taken from the thread's recent ones, or compiled,
/// and kept among them when dropped. A query evaluates the same constant
/// pattern for each of its batches, which then compiles once per thread.
struct RecentRegex(Option<(usize, String, OptimizedRegex)>);

impl RecentRegex {
    fn take(pattern: &str, limit: usize, replacement: &str) -> Result<Self> {
        let recent = RECENT.with_borrow_mut(|recent| {
            let found = recent.iter().position(|(l, r, re)| {
                *l == limit && r == replacement && &*re.pattern == pattern
            })?;
            Some(recent.remove(found))
        });
        Ok(Self(Some(match recent {
            Some(recent) => recent,
            None => (
                limit,
                replacement.to_owned(),
                OptimizedRegex::try_new(pattern, limit, replacement)?,
            ),
        })))
    }
}

impl std::ops::Deref for RecentRegex {
    type Target = OptimizedRegex;

    fn deref(&self) -> &OptimizedRegex {
        &self.0.as_ref().expect("taken until dropped").2
    }
}

impl std::ops::DerefMut for RecentRegex {
    fn deref_mut(&mut self) -> &mut OptimizedRegex {
        &mut self.0.as_mut().expect("taken until dropped").2
    }
}

impl Drop for RecentRegex {
    fn drop(&mut self) {
        let Some(regex) = self.0.take() else {
            return;
        };
        // A thread that is exiting has no recent replacements to keep.
        let _ = RECENT.try_with(|recent| {
            let mut recent = recent.borrow_mut();
            if recent.len() == RECENT_PATTERNS {
                recent.remove(0);
            }
            recent.push(regex);
        });
    }
}

/// Special cased regex_replace implementation for the scenario where
/// the pattern, replacement and flags are static (arrays that are derived
/// from scalars). This means we can skip regex caching system and basically
/// hold a single Regex object for the replace operation. This also speeds
/// up the pre-processing time of the replacement string, since it only
/// needs to processed once.
fn regexp_replace_static_pattern_replace<T: OffsetSizeTrait>(
    args: &[ArrayRef],
) -> Result<ArrayRef> {
    let array_size = args[0].len();
    let pattern = fetch_string_arg!(&args[1], "pattern", array_size);
    let replacement = fetch_string_arg!(&args[2], "replacement", array_size);
    let flags = match args.len() {
        3 => None,
        4 => Some(fetch_string_arg!(&args[3], "flags", array_size)),
        other => {
            return exec_err!(
                "regexp_replace was called with {other} arguments. It requires at least 3 and at most 4."
            );
        }
    };

    // Embed the flag (if it exists) into the pattern. Limit will determine
    // whether this is a global match (as in replace all) or just a single
    // replace operation.
    let (pattern, limit) = match flags {
        Some(flags) => {
            let limit = !flags.contains('g') as usize;
            let flags = flags.replace('g', "");
            let pattern = if flags.is_empty() {
                pattern.to_string()
            } else {
                format!("(?{flags}){pattern}")
            };
            (pattern, limit)
        }
        None => (pattern.to_string(), 1),
    };

    // Replaces the posix groups in the replacement string
    // with rust ones.
    let replacement = regex_replace_posix_groups(replacement);

    let mut opt_re = RecentRegex::take(&pattern, limit, &replacement)?;

    let string_array_type = args[0].data_type();
    match string_array_type {
        DataType::Utf8 | DataType::LargeUtf8 => {
            let string_array = as_generic_string_array::<T>(&args[0])?;

            // We are going to create the underlying string buffer from its parts
            // to be able to re-use the existing null buffer for sparse arrays.
            let mut vals =
                BufferBuilder::<u8>::new(offset_span_len(string_array.offsets()));
            let mut new_offsets = BufferBuilder::<T>::new(string_array.len() + 1);
            new_offsets.append(T::zero());

            for val in string_array.iter() {
                if let Some(val) = val {
                    let result = opt_re.replacen(val, limit, replacement.as_str())?;
                    vals.append_slice(result.as_bytes());
                }
                new_offsets.append(T::from_usize(vals.len()).unwrap());
            }

            let data = ArrayDataBuilder::new(GenericStringArray::<T>::DATA_TYPE)
                .len(string_array.len())
                .nulls(string_array.nulls().cloned())
                .buffers(vec![new_offsets.finish(), vals.finish()])
                .build()?;
            let result_array = GenericStringArray::<T>::from(data);
            Ok(Arc::new(result_array) as ArrayRef)
        }
        DataType::Utf8View => {
            let string_view_array = as_string_view_array(&args[0])?;

            // A result longer than an inline view that is a part of its value is a view of the
            // value's bytes in the input's buffers; the bytes of other results go to a buffer
            // after those.
            let input_buffers = string_view_array.data_buffers();
            let replaced_buffer = u32::try_from(input_buffers.len())
                .map_err(|_| exec_datafusion_err!("too many string view buffers"))?;
            let mut views = Vec::with_capacity(string_view_array.len());
            let mut replaced: Vec<u8> = vec![];
            for (view, val) in string_view_array.views().iter().zip(string_view_array) {
                let Some(val) = val else {
                    views.push(0);
                    continue;
                };
                let result = opt_re.replacen(val, limit, replacement.as_str())?;
                if result.len() <= 12 {
                    views.push(make_view(result.as_bytes(), 0, 0));
                    continue;
                }
                if let Cow::Borrowed(result) = &result
                    && let Some(start) = start_in(result, val)
                {
                    views.push(sub_view(
                        *view,
                        val.as_bytes(),
                        start..start + result.len(),
                    ));
                    continue;
                }
                let offset = u32::try_from(replaced.len())
                    .map_err(|_| exec_datafusion_err!("replaced strings too long"))?;
                replaced.extend_from_slice(result.as_bytes());
                views.push(make_view(result.as_bytes(), replaced_buffer, offset));
            }
            let buffers: Arc<[Buffer]> = if replaced.is_empty() {
                Arc::clone(input_buffers)
            } else {
                input_buffers
                    .iter()
                    .cloned()
                    .chain([Buffer::from_vec(replaced)])
                    .collect()
            };
            // SAFETY: each view is inline, of a range of a value of the input in the input's
            // buffer, or of the bytes of another result in the buffer after the input's.
            let result = unsafe {
                StringViewArray::new_unchecked(
                    ScalarBuffer::from(views),
                    buffers,
                    string_view_array.nulls().cloned(),
                )
            };
            Ok(Arc::new(result) as ArrayRef)
        }
        _ => unreachable!(
            "Invalid data type for regexp_replace: {}",
            string_array_type
        ),
    }
}

/// Where `part` starts in `value`, if it is a part of it.
fn start_in(part: &str, value: &str) -> Option<usize> {
    let start = (part.as_ptr() as usize).checked_sub(value.as_ptr() as usize)?;
    (start + part.len() <= value.len()).then_some(start)
}

/// Determine which implementation of the regexp_replace to use based
/// on the given set of arguments.
fn specialize_regexp_replace<T: OffsetSizeTrait>(
    args: &[ColumnarValue],
) -> Result<ArrayRef> {
    // This will serve as a dispatch table where we can
    // leverage it in order to determine whether the scalarity
    // of the given set of arguments fits a better specialized
    // function.
    let (is_source_scalar, is_pattern_scalar, is_replacement_scalar, is_flags_scalar) = (
        matches!(args[0], ColumnarValue::Scalar(_)),
        matches!(args[1], ColumnarValue::Scalar(_)),
        matches!(args[2], ColumnarValue::Scalar(_)),
        // The forth argument (flags) is optional; so in the event that
        // it is not available, we'll claim that it is scalar.
        matches!(args.get(3), Some(ColumnarValue::Scalar(_)) | None),
    );
    let len = args
        .iter()
        .fold(Option::<usize>::None, |acc, arg| match arg {
            ColumnarValue::Scalar(_) => acc,
            ColumnarValue::Array(a) => Some(a.len()),
        });
    let inferred_length = len.unwrap_or(1);
    match (
        is_source_scalar,
        is_pattern_scalar,
        is_replacement_scalar,
        is_flags_scalar,
    ) {
        // This represents a very hot path for the case where the there is
        // a single pattern that is being matched against and a single replacement.
        // This is extremely important to specialize on since it removes the overhead
        // of DF's in-house regex pattern cache (since there will be at most a single
        // pattern) and the pre-processing of the same replacement pattern at each
        // query.
        //
        // The flags needs to be a scalar as well since each pattern is actually
        // constructed with the flags embedded into the pattern itself. This means
        // even if the pattern itself is scalar, if the flags are an array then
        // we will create many regexes and it is best to use the implementation
        // that caches it. If there are no flags, we can simply ignore it here,
        // and let the specialized function handle it.
        (_, true, true, true) => {
            let hints = [
                Hint::Pad,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
            ];
            let args = args
                .iter()
                .zip(hints.iter().chain(std::iter::repeat(&Hint::Pad)))
                .map(|(arg, hint)| {
                    // Decide on the length to expand this scalar to depending
                    // on the given hints.
                    let expansion_len = match hint {
                        Hint::AcceptsSingular => 1,
                        Hint::Pad => inferred_length,
                    };
                    arg.to_array(expansion_len)
                })
                .collect::<Result<Vec<_>>>()?;
            regexp_replace_static_pattern_replace::<T>(&args)
        }

        // If there are no specialized implementations, we'll fall back to the
        // generic implementation.
        (_, _, _, _) => {
            let args = args
                .iter()
                .map(|arg| arg.to_array(inferred_length))
                .collect::<Result<Vec<_>>>()?;

            match (
                args[0].data_type(),
                args[1].data_type(),
                args[2].data_type(),
                args.get(3).map(|a| a.data_type()),
            ) {
                (
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    Some(DataType::Utf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i32>();
                    let pattern_array = args[1].as_string::<i32>();
                    let replacement_array = args[2].as_string::<i32>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i32>());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::Utf8View,
                    DataType::Utf8View,
                    DataType::Utf8View,
                    Some(DataType::Utf8View) | None,
                ) => {
                    let string_array = args[0].as_string_view();
                    let pattern_array = args[1].as_string_view();
                    let replacement_array = args[2].as_string_view();
                    let flags_array = args.get(3).map(|a| a.as_string_view());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    Some(DataType::LargeUtf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i64>();
                    let pattern_array = args[1].as_string::<i64>();
                    let replacement_array = args[2].as_string::<i64>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i64>());
                    regexp_replace::<i64, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use arrow::array::*;

    use super::*;

    #[test]
    fn test_regex_replace_posix_groups() {
        // Test that \1, \2, etc. are replaced with ${1}, ${2}, etc.
        assert_eq!(regex_replace_posix_groups(r"\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"\12"), "${12}");
        assert_eq!(regex_replace_posix_groups(r"X\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\1\2"), "${1}${2}");

        // Test double backslash (from SQL escaped strings like '\\1')
        assert_eq!(regex_replace_posix_groups(r"\\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"X\\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\\1\\2"), "${1}${2}");

        // Test 3 or 4 backslashes before digits to document expected behavior
        assert_eq!(regex_replace_posix_groups(r"\\\1"), r"\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\\1"), r"\\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\1\\\\2"), r"\${1}\\${2}");

        // Test that a lone backslash is NOT replaced (requires at least one digit)
        assert_eq!(regex_replace_posix_groups(r"\"), r"\");
        assert_eq!(regex_replace_posix_groups(r"foo\bar"), r"foo\bar");

        // Test that backslash followed by non-digit is preserved
        assert_eq!(regex_replace_posix_groups(r"\n"), r"\n");
        assert_eq!(regex_replace_posix_groups(r"\t"), r"\t");

        // Test \0 behavior: \0 is converted to ${0}, which in Rust's regex
        // replacement syntax substitutes the entire match. This is consistent
        // with POSIX behavior where \0 (or &) refers to the entire matched string.
        assert_eq!(regex_replace_posix_groups(r"\0"), "${0}");
        assert_eq!(
            regex_replace_posix_groups(r"prefix\0suffix"),
            "prefix${0}suffix"
        );
    }

    macro_rules! static_pattern_regexp_replace {
        ($name:ident, $T:ty, $O:ty) => {
            #[test]
            fn $name() {
                let values = vec!["abc", "acd", "abcd1234567890123", "123456789012abc"];
                let patterns = vec!["b"; 4];
                let replacement = vec!["foo"; 4];
                let expected =
                    vec!["afooc", "acd", "afoocd1234567890123", "123456789012afooc"];

                let values = <$T>::from(values);
                let patterns = <$T>::from(patterns);
                let replacements = <$T>::from(replacement);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    #[test]
    fn a_thread_reuses_its_recent_patterns() {
        let replace = |values: Vec<&str>, pattern: &str, replacement: &str| {
            let rows = values.len();
            regexp_replace_static_pattern_replace::<i32>(&[
                Arc::new(StringArray::from(values)),
                Arc::new(StringArray::from(vec![pattern; rows])),
                Arc::new(StringArray::from(vec![replacement; rows])),
            ])
            .unwrap()
        };
        let pattern = "^https?://(?:www\\.)?([^/]+)/.*$";
        let first = replace(vec!["https://www.a.com/x"], pattern, "\\1");
        assert_eq!(first.as_ref(), &StringArray::from(vec!["a.com"]));
        let recent = || RECENT.with_borrow(|recent| recent.len());
        assert_eq!(recent(), 1);
        let second = replace(vec!["http://b.org/y", "c"], pattern, "\\1");
        assert_eq!(second.as_ref(), &StringArray::from(vec!["b.org", "c"]));
        assert_eq!(recent(), 1);
        let other = replace(vec!["b.org"], "o", "0");
        assert_eq!(other.as_ref(), &StringArray::from(vec!["b.0rg"]));
        assert_eq!(recent(), 2);
        for i in 0..2 * RECENT_PATTERNS {
            replace(vec!["x"], &format!("x{i}"), "y");
        }
        assert_eq!(recent(), RECENT_PATTERNS);
    }

    static_pattern_regexp_replace!(string_array, StringArray, i32);
    static_pattern_regexp_replace!(string_view_array, StringViewArray, i32);
    static_pattern_regexp_replace!(large_string_array, LargeStringArray, i64);

    macro_rules! static_pattern_regexp_replace_with_flags {
        ($name:ident, $T:ty, $O: ty) => {
            #[test]
            fn $name() {
                let values = vec![
                    "abc",
                    "aBc",
                    "acd",
                    "abcd1234567890123",
                    "aBcd1234567890123",
                    "123456789012abc",
                    "123456789012aBc",
                ];
                let expected = vec![
                    "afooc",
                    "afooc",
                    "acd",
                    "afoocd1234567890123",
                    "afoocd1234567890123",
                    "123456789012afooc",
                    "123456789012afooc",
                ];

                let values = <$T>::from(values);
                let patterns = StringArray::from(vec!["b"; 7]);
                let replacements = StringArray::from(vec!["foo"; 7]);
                let flags = StringArray::from(vec!["i"; 5]);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                    Arc::new(flags),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace_with_flags!(string_array_with_flags, StringArray, i32);
    static_pattern_regexp_replace_with_flags!(
        string_view_array_with_flags,
        StringViewArray,
        i32
    );
    static_pattern_regexp_replace_with_flags!(
        large_string_array_with_flags,
        LargeStringArray,
        i64
    );

    #[test]
    fn test_extraction_from_string_views_reuses_their_buffers() {
        let pattern = r"^https?://(?:www\.)?([^/]+)/.*$";
        let values = [
            Some("https://www.a-rather-long-domain.example.com/path/to/page"),
            Some("http://short.io/x"),
            None,
            Some("not a url but a value longer than twelve bytes"),
            Some("short"),
            // A newline after the match: the full regex replaces the value.
            Some("https://another-long-domain.example.org/a\nb"),
            Some("http://x.io/a\nb"),
            Some("https://www.yet-another-domain.example.net/"),
        ];
        // Values over several buffers.
        let mut builder = StringViewBuilder::new().with_fixed_block_size(64);
        for value in values {
            builder.append_option(value);
        }
        let views = builder.finish();
        assert!(views.data_buffers().len() > 1);
        let expected = |values: &[Option<&str>]| {
            let strings = StringArray::from(values.to_vec());
            let result = regexp_replace_static_pattern_replace::<i32>(&[
                Arc::new(strings),
                Arc::new(StringArray::from(vec![pattern])),
                Arc::new(StringArray::from(vec!["${1}"])),
            ])
            .unwrap();
            result
                .as_string::<i32>()
                .iter()
                .map(|v| v.map(str::to_string))
                .collect::<Vec<_>>()
        };
        for (offset, len) in [(0, values.len()), (1, 5), (3, 4)] {
            let input = views.slice(offset, len);
            let result = regexp_replace_static_pattern_replace::<i32>(&[
                Arc::new(input.clone()),
                Arc::new(StringArray::from(vec![pattern])),
                Arc::new(StringArray::from(vec!["${1}"])),
            ])
            .unwrap();
            let result = result.as_string_view();
            result.to_data().validate_full().unwrap();
            let actual: Vec<_> = result.iter().map(|v| v.map(str::to_string)).collect();
            assert_eq!(actual, expected(&values[offset..offset + len]));
            for (buffer, own) in input
                .data_buffers()
                .iter()
                .zip(result.data_buffers().iter())
            {
                assert_eq!(buffer.as_ptr(), own.as_ptr());
            }
        }
    }

    /// The replacement of the first match of `pattern` in `value` by its
    /// first group, through the fast path and through the regex alone.
    fn extract_both_ways(pattern: &str, value: &str) -> (String, String) {
        let re = Regex::new(pattern).unwrap();
        let expected = re.replacen(value, 1, "${1}").into_owned();
        let mut optimized = OptimizedRegex::try_new(pattern, 1, "${1}").unwrap();
        let actual = optimized.replacen(value, 1, "${1}").unwrap();
        (actual.into_owned(), expected)
    }

    #[test]
    fn test_split_capture_shapes() {
        for pattern in [
            r"^https?://(?:www\.)?([^/]+)/",
            r"^(\d+)",
            r"^a*?(a+)b",
            r"^(?:a|ab)(?<name>c|bcd)x",
        ] {
            assert!(SplitCapture::try_new(pattern).is_some(), "{pattern}");
        }
        for pattern in [
            // the part after the group has no fixed length
            r"^x(\d+)y+",
            r"^x(\d+).",
            // the group is not one of the concatenated parts
            r"^(?:(a)|b)c",
            r"^a|(b)",
            // not anchored at the start of the value
            r"(?m)^a(b)",
            r"a(b)",
            // not exactly one group
            r"^ab",
            r"^(a)(b)",
            r"^((a)b)",
        ] {
            assert!(SplitCapture::try_new(pattern).is_none(), "{pattern}");
        }
    }

    #[test]
    fn test_split_capture_literals() {
        // Literals of up to 16 bytes compare as words with the next 16 bytes of a value, if it
        // has them, and longer ones byte by byte.
        let text = b"0123456789abcdefghij";
        for len in [0, 1, 7, 15, 16, 17, 20] {
            let literal = Literal::new(text[..len].into());
            for value_len in [len, len + 1, 16, 17, 20] {
                let value = &text[..value_len.min(text.len())];
                assert_eq!(
                    literal.starts(value),
                    value.starts_with(&text[..len]),
                    "{len} {value_len}"
                );
            }
            if len > 0 {
                let mut differs = text.to_vec();
                differs[len - 1] = b'_';
                assert!(!literal.starts(&differs), "{len}");
                assert!(!literal.starts(&text[..len - 1]), "{len}");
            }
        }
        // The literals of a sequence are one.
        let SplitCapture { prefix, .. } =
            SplitCapture::try_new(r"^https?://(?:www\.)?([^/]+)/").unwrap();
        let PrefixMatcher::Sequences(sequences) = prefix else {
            panic!("not sequences");
        };
        let sequences: Vec<Vec<&[u8]>> = sequences
            .iter()
            .map(|atoms| {
                atoms
                    .iter()
                    .map(|atom| match atom {
                        Atom::Literal(literal) => &literal.bytes[..],
                        Atom::Class(_) => b"[class]",
                    })
                    .collect()
            })
            .collect();
        assert_eq!(
            sequences,
            [
                vec![&b"https://www."[..]],
                vec![b"https://"],
                vec![b"http://www."],
                vec![b"http://"],
            ]
        );
    }

    #[test]
    fn test_split_capture_matchers() {
        let split = |pattern| SplitCapture::try_new(pattern).unwrap();
        for pattern in [
            r"^https?://(?:www\.)?([^/]+)/",
            r"^(?i:http)s??://(?:www.|)([^/]+)/",
            r"^([a-z.]*)",
            r"^(?:a|ab)((?-u:[a-w])+)x",
        ] {
            let SplitCapture { prefix, rest } = split(pattern);
            assert!(matches!(prefix, PrefixMatcher::Sequences(_)), "{pattern}");
            assert!(matches!(rest, RestMatcher::Run { .. }), "{pattern}");
        }
        for pattern in [
            // not a finite set of sequences
            r"^a*(b+)",
            r"^a{2}(b+)",
            // more sequences than are worth comparing
            r"^(?:aa|b)?(?:cc|d)?(?:ee|f)?(b+)",
            // a byte does not tell whether its character is in the class
            r"^\d(b+)",
            // an assertion is not part of a sequence
            r"^a\b(b+)",
        ] {
            assert!(
                matches!(split(pattern).prefix, PrefixMatcher::Regex(..)),
                "{pattern}"
            );
        }
        for pattern in [
            // a byte does not tell whether its character is in the class
            r"^a(\d+)",
            r"^a([^é]+)",
            // the group does not take the whole run of its class
            r"^a([^/]+?)/",
            r"^a([^/]{2,})/",
            r"^a([^/]{1,3})/",
            r"^a([^/]+)b",
            // the group is not a repeated class
            r"^a(b+)",
        ] {
            assert!(
                matches!(split(pattern).rest, RestMatcher::Regex { .. }),
                "{pattern}"
            );
        }
    }

    #[test]
    fn test_split_capture_search() {
        let mut split = SplitCapture::try_new(r"^(?:a|ab)(c|bcd)x").unwrap();
        assert!(matches!(
            split.search("abcdxy"),
            SplitMatch::Match {
                group: (1, 4),
                end: 5
            }
        ));
        assert!(matches!(split.search("xabcdx"), SplitMatch::NoMatch));
        // `c` matches only after `ab`, the second sequence of the prefix
        assert!(matches!(
            split.search("abcx"),
            SplitMatch::Match {
                group: (2, 3),
                end: 4
            }
        ));

        let mut split = SplitCapture::try_new(r"^a*?(ab)x").unwrap();
        assert!(matches!(
            split.search("abxy"),
            SplitMatch::Match {
                group: (0, 2),
                end: 3
            }
        ));
        // `ab` matches only after `a`, and the prefix first matches nothing
        assert!(matches!(split.search("aabx"), SplitMatch::Unknown));
    }

    #[test]
    fn test_split_capture_matches_regex() {
        let cases = [
            (
                r"^https?://(?:www\.)?([^/]+)/.*$",
                vec![
                    "http://www.example.com/a/b",
                    "https://example.com/",
                    "http://www./x",
                    "http://wwwx.example.com/x",
                    "http://пример.рф/путь?q=1",
                    "http://example.com",
                    "ftp://example.com/x",
                    "http://example.com/a\nb",
                    "http:///x",
                    "",
                ],
            ),
            // the rest matches only after another way the prefix matches
            (
                r"^(?:a|ab)(c|bcd)x.*$",
                vec!["abcx", "abcdx", "acx", "abx", "ab"],
            ),
            (r"^a*?(a+)b.*$", vec!["aaab", "b", "ab", "aaa"]),
            (r"^a*?(ab)x.*$", vec!["aabx", "abx", "aaabx", "ax"]),
            // a run of a class after literals
            (
                r"^(?:a|ab)([^x]+)x.*$",
                vec!["abcx", "abx", "ax", "abéx", "ab", "abc\nx", "abcx\n"],
            ),
            (
                r"^(?:www\.)??([^/]*)/.*$",
                vec!["www.a/b", "/b", "www./b", "a"],
            ),
            (r"^k=([a-z.]*).*$", vec!["k=a.b&c", "k=", "k=é", "j=a"]),
            // classes among the literals of the prefix
            (
                r"^https?://(?:www.)?([^/]+)/.*$",
                vec![
                    "http://www.example.com/a",
                    "http://wwwé.example.com/a",
                    "http://www/a",
                    "https://www./a",
                    "http://ww\n.a/b",
                ],
            ),
            (
                r"^(?i:ab)??[^a]([b-z]+).*$",
                vec!["ABxbc", "abbc", "bbc", "éb", "aBb"],
            ),
            (r"^((?-u:[a-w])*)x.*$", vec!["abx", "x", "aéx", "ax\nx"]),
            (r"^\w+\b(.*?)é.*$", vec!["ab cdé", "abé", "éé", "ab"]),
            (r"^(\d*)\b.*$", vec!["123 abc", "abc", "", "1é"]),
        ];
        for (pattern, values) in cases {
            for value in values {
                let (actual, expected) = extract_both_ways(pattern, value);
                assert_eq!(actual, expected, "{pattern} on {value:?}");
            }
        }
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec![None::<&str>; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_when_empty() {
        let values = StringArray::from(Vec::<Option<&str>>::new());
        let patterns = StringArray::from(Vec::<Option<&str>>::new());
        let replacements = StringArray::from(Vec::<Option<&str>>::new());
        let expected = StringArray::from(Vec::<Option<&str>>::new());

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_flags() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec!["a"; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let flags = StringArray::from(vec![None::<&str>; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
            Arc::new(flags),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_empty_flags() {
        // An empty flags string must behave like no flags at all, matching
        // `compile_regex` in this module, which is used by the other regexp
        // functions.
        let values = StringArray::from(vec!["abc"; 3]);
        let patterns = StringArray::from(vec!["b"; 3]);
        let replacements = StringArray::from(vec!["X"; 3]);
        // `gg` collapses to an empty flags string once `g` is stripped.
        let flags = StringArray::from(vec![Some(""), Some("g"), Some("gg")]);
        let expected = StringArray::from(vec!["aXc"; 3]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
            Arc::new(flags),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_regexp_replace_empty_flags() {
        let values = StringArray::from(vec!["abc"; 3]);
        let patterns = StringArray::from(vec!["b"; 3]);
        let replacements = StringArray::from(vec!["X"; 3]);
        let flags = StringArray::from(vec![Some(""), Some("g"), Some("gg")]);
        let expected = StringArray::from(vec!["aXc"; 3]);

        let re =
            regexp_replace::<i32, _>(&values, &patterns, &replacements, Some(&flags))
                .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_pattern_error() {
        let values = StringArray::from(vec!["abc"; 5]);
        // Deliberately using an invalid pattern to see how the single pattern
        // error is propagated on regexp_replace.
        let patterns = StringArray::from(vec!["["; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ]);
        let pattern_err = re.expect_err("broken pattern should have failed");
        assert_eq!(
            pattern_err.strip_backtrace(),
            "Execution error: Regular expression did not compile: regex parse error:\n    [\n    ^\nerror: unclosed character class"
        );
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_null_buffers() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![
            Some("foo"),
            None,
            Some("b"),
            None,
            Some("foo"),
            None,
            None,
            Some("c"),
        ]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 4);
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_sliced_null_buffer() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let values = values.slice(2, 5);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![Some("b"), None, Some("foo"), None, None]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();
        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 3);
    }
}
