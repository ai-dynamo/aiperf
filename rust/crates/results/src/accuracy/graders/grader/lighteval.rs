// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded model of the pinned oracle's Lighteval extractive match
//! (`lighteval==0.13.0`, `MultilingualExtractiveMatchMetric` with
//! `fallback_mode="first_match"`, `extraction_mode="any_match"`, precision 5).
//!
//! Extraction is reproduced exactly: the same regexes (kept in their Python
//! spelling and executed with CPython semantics), the same priority groups,
//! the same rightmost-end-first ordering inside a group, and the same
//! `normalize_latex` strings. Each extracted candidate yields the oracle's
//! string fallback exactly and a parse that is either a bounded native value,
//! a certain parser failure, or *unknown* (a SymPy/latex2sympy result the
//! bounded evaluator cannot represent).
//!
//! The oracle scores a prediction correct when any (gold, prediction) pair
//! compares equal, where each side is `[parsed value, first string fallback]`.
//! This model returns true only when a pair is *certainly* equal: two known
//! string fallbacks that are identical after `str.strip()`, or two known
//! values that are mathematically equal (exact rational or exact integer
//! equality, or the oracle's precision-5 rounding of an atomic float).
//! Whenever an unknown parse decides which candidate the oracle would have
//! used, the parsed pair abstains and only the exact string fallback can
//! score.
//!
//! Where the oracle's own parse is mathematically wrong, values follow the
//! mathematics instead and the divergence is an adjudicated, pinned parity
//! exception: leading-zero literals keep their value, a trailing
//! decimal point is part of the number, `n!!` is the double factorial,
//! degenerate brackets follow interval semantics (`[a,a]` is `{a}`, a
//! half-open degenerate or reversed interval is empty), a value is never
//! equal to a different kind of value (a set is not an interval or a tuple),
//! and a word answer in a text-style wrapper is that word. A ratio chain
//! (`1:2:3`) or a clock time (`2:30`) is not read as a quotient.
//! This engine is a native approximation and makes no oracle-comparability
//! claim.

use std::sync::LazyLock;

use super::bigint::{self, BigInt};
use super::latex_norm::{self, Boxed};
use super::math::{Cmp, latex_to_expression, ratio_as_division};
use super::pyre::{Exhausted, PyMatch, PyRegex};
use super::pystr;
use super::scalar::{self, Rational};

/// Which gold extraction target the metric uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GoldTarget {
    /// `expr_gold_metric` (AIME): `ExprExtractionConfig()`.
    Expression,
    /// `latex_gold_metric` (MATH-500): `LatexExtractionConfig()`.
    Latex,
}

/// The extractive match decision: true only when the extracted prediction is
/// provably equal to the extracted gold under the adjudicated value model.
/// Regex budget exhaustion abstains.
#[cfg(test)]
pub(super) fn certainly_correct(response: &str, gold: &str, target: GoldTarget) -> bool {
    certainly_verdict(response, gold, target) == Some(Cmp::Equal)
}

/// The comparison as a tri-state verdict; `None` stays the oracle's
/// caught-exception (unparsed) outcome.
pub(super) fn certainly_verdict(response: &str, gold: &str, target: GoldTarget) -> Option<Cmp> {
    decide(response, gold, target).ok()
}

fn decide(response: &str, gold: &str, target: GoldTarget) -> Result<Cmp, Exhausted> {
    let mut prediction = extract(response, &PREDICTION_GROUPS)?;
    if prediction.is_empty() {
        // Lighteval extracts nothing from a lone parenthesized number
        // (`Answer: (012)`), and its per-prediction extraction list then
        // holds one empty entry, which scores the response wrong. A
        // parenthesized number is that number: read it unwrapped
        // (an adjudicated exception; the oracle scores every such case false).
        let unwrapped = PARENTHESIZED_NUMBER.sub(response, |matched| {
            format!(" {} ", matched.index(1).unwrap_or_default())
        })?;
        if unwrapped != response {
            prediction = extract(&unwrapped, &PREDICTION_GROUPS)?;
        }
    }
    // Nothing was extracted, so the oracle's per-prediction extraction list
    // holds one empty entry: `compare_gold_target` forms no (gold, target)
    // pair and the metric aggregates `max([0.0])`, scoring the response
    // wrong. It does not raise, so this is a parsed, incorrect outcome
    // (`unparsed=false`), not the grader's caught-exception shape.
    if prediction.is_empty() {
        return Ok(Cmp::NotEqual);
    }
    let gold_groups = match target {
        GoldTarget::Expression => &*EXPRESSION_GOLD_GROUPS,
        GoldTarget::Latex => &*LATEX_GOLD_GROUPS,
    };
    // The expression gold target reads one number out of a ratio gold
    // (`7:49` as 7). A ratio gold is read whole instead (an adjudicated
    // exception): the same ratio text matches, and a two-term ratio is the
    // quotient it denotes (`34:1` equals `170:5`; `8:64` equals `\frac{1}{8}`,
    // not `64:8`). A ratio chain or a clock-time-shaped ratio (`7:49`) has no
    // single value and matches only as written.
    if target == GoldTarget::Expression
        && let Some(ratio) = ratio_text(gold)
    {
        if matches!(&prediction.fallback, Slot::Known(text)
            if text.chars().filter(|c| !c.is_whitespace()).collect::<String>() == ratio)
        {
            return Ok(Cmp::Equal);
        }
        return Ok(match (&prediction.value, latex_parse_value(&ratio)) {
            (Slot::Known(prediction), Parse::Value(quotient))
                if ratio.matches(':').count() == 1 =>
            {
                value_verdict(&quotient, prediction)
            }
            _ => Cmp::Unsupported,
        });
    }
    let mut gold_extraction = extract(gold, gold_groups)?;
    if gold_extraction.is_empty() {
        // "We did not manage to extract a gold": the raw gold string.
        gold_extraction.fallback = Slot::Known(gold.to_string());
    }
    if let (Slot::Known(left), Slot::Known(right)) =
        (&prediction.fallback, &gold_extraction.fallback)
    {
        let (left, right) = (pystr::strip(left), pystr::strip(right));
        if !left.is_empty() && left == right {
            return Ok(Cmp::Equal);
        }
        // A word answer is that word in any text-style wrapper
        // (`\text{ Evelyn }`, `\mathbf{odd}`, `(C)`): an adjudicated exception
        // where latex2sympy reads the letters as a product of symbols.
        if let (Some(left), Some(right)) = (answer_word(left), answer_word(right))
            && left == right
        {
            return Ok(Cmp::Equal);
        }
    }
    if let (Slot::Known(prediction), Slot::Known(gold)) =
        (&prediction.value, &gold_extraction.value)
    {
        return Ok(value_verdict(gold, prediction));
    }
    // A missing parsed slot cannot participate in value comparison. In
    // particular, unextracted raw gold is only a string fallback: parsing it
    // here would bypass the configured extraction target (+204 in expression
    // mode, or an undelimited 1 in LaTeX mode).
    if matches!(prediction.value, Slot::Absent) || matches!(gold_extraction.value, Slot::Absent) {
        return Ok(Cmp::NotEqual);
    }
    // Only unknown parses remain. Classify a fallback mismatch without
    // awarding credit: fallback strings compare as written, never by scalar
    // equality or rounding. A well-formed symbolic mismatch the oracle's CAS
    // would decide is unprovable here and marked.
    if let (Slot::Known(left), Slot::Known(right)) =
        (&prediction.fallback, &gold_extraction.fallback)
    {
        let left = pystr::strip(left);
        let right = pystr::strip(right);
        if !balanced(left) || !balanced(right) {
            return Ok(Cmp::NotEqual);
        }
        return Ok(match (scalar_parse(left), scalar_parse(right)) {
            (Parse::Value(_), Parse::Value(_)) => Cmp::NotEqual,
            _ => Cmp::Unsupported,
        });
    }
    Ok(Cmp::NotEqual)
}

/// An ASCII word of two or more letters, or a parenthesized choice letter
/// (`(C)`), optionally wrapped whole in one text-style command, with the
/// wrapper's inner whitespace ignored.
fn answer_word(text: &str) -> Option<&str> {
    let text = pystr::strip(text);
    let word = [
        "\\text{",
        "\\textbf{",
        "\\textit{",
        "\\textrm{",
        "\\textnormal{",
        "\\mathrm{",
        "\\mathbf{",
        "\\mathit{",
        "\\operatorname{",
    ]
    .iter()
    .find_map(|command| text.strip_prefix(command)?.strip_suffix('}'))
    .map_or(text, pystr::strip);
    let letters = |text: &str| text.bytes().all(|b| b.is_ascii_alphabetic());
    let choice =
        word.len() == 3 && word.starts_with('(') && word.ends_with(')') && letters(&word[1..2]);
    ((word.len() > 1 && letters(word)) || choice).then_some(word)
}

/// A slot the oracle fills: absent, known exactly, or unknowable here.
#[derive(Clone, Debug)]
enum Slot<T> {
    Absent,
    Known(T),
    Unknown,
}

/// The oracle's extraction result: first successful parse plus the first
/// non-empty string fallback.
#[derive(Debug)]
struct Extraction {
    value: Slot<Value>,
    fallback: Slot<String>,
}

impl Extraction {
    fn is_empty(&self) -> bool {
        matches!(self.value, Slot::Absent) && matches!(self.fallback, Slot::Absent)
    }
}

/// A parse outcome for one candidate.
#[derive(Clone, Debug)]
enum Parse {
    /// Parsed to a value the bounded model represents.
    Value(Value),
    /// The oracle's parser certainly fails; extraction moves on.
    Failed,
    /// The oracle may parse to something outside the bounded model.
    Unknown,
}

/// A bounded SymPy value.
#[derive(Clone, Debug)]
enum Value {
    Scalar(Scalar),
    /// `FiniteSet` of exact scalars, sorted and deduplicated. Empty for
    /// `EmptySet` (a degenerate half-open or reversed interval).
    Set(Vec<Rational>),
    /// An exact integer outside `i128` (`2^{127}`, `34!`).
    Integer(BigInt),
    /// `Interval(start, end)` with exact endpoints and `start < end`.
    Interval {
        left_open: bool,
        right_open: bool,
        start: Rational,
        end: Rational,
    },
    /// `Tuple` of exact scalars (latex2sympy's same-bracket non-interval
    /// pairs and longer lists). The bracket kind is part of the value: a
    /// square-bracket list (`[3,2]`) is not the parenthesized tuple `(3,2)`.
    Tuple {
        square: bool,
        values: Vec<Rational>,
    },
    /// `Eq(lhs, rhs)`: whether the left side is made only of symbols (the
    /// assignment test), when known, its text, and the parsed right side.
    Equation {
        assignment: Option<bool>,
        lhs: String,
        rhs: Box<Parse>,
    },
}

/// A numeric SymPy value.
#[derive(Clone, Copy, Debug)]
struct Scalar {
    value: Rational,
    /// The expression contains a SymPy `Float`.
    float: bool,
    /// `is_atomic_or_pct_atomic(expr, Number)`: a number, or a number times
    /// the percent factor.
    atomic: bool,
    /// Every float literal carries at most 15 significant digits, so its
    /// binary value preserves decimal comparisons and precision-5 rounding.
    precise: bool,
    /// Already scaled by the percent factor (a `Mul`, not a `Number`).
    percent: bool,
}

/// One extraction candidate: its string fallback and its parse.
struct Candidate {
    fallback: Slot<String>,
    parse: Parse,
}

/// How a pattern's match is turned into a candidate.
#[derive(Clone, Copy)]
enum Kind {
    Expression,
    Latex,
}

/// Patterns grouped by priority, each group in the oracle's pattern order.
type Groups = Vec<Vec<(PyRegex, Kind)>>;

/// Walk priority groups exactly as `extract_target_from_pred` does.
fn extract(text: &str, groups: &Groups) -> Result<Extraction, Exhausted> {
    let mut fallback = Slot::Absent;
    for group in groups {
        let mut matches: Vec<(PyMatch<'_, '_>, Kind)> = Vec::new();
        for (pattern, kind) in group {
            for matched in pattern.finditer(text)? {
                matches.push((matched, *kind));
            }
        }
        // Rightmost end first, then leftmost start; stable for exact ties.
        matches.sort_by(|left, right| {
            right
                .0
                .end
                .cmp(&left.0.end)
                .then(left.0.start.cmp(&right.0.start))
        });
        for (matched, kind) in &matches {
            let candidate = match kind {
                Kind::Expression
                    if expression_offset(text, matched)
                        .is_some_and(|start| in_statement(text, start)) =>
                {
                    Candidate {
                        fallback: Slot::Unknown,
                        parse: Parse::Unknown,
                    }
                }
                Kind::Expression => expression_candidate(matched),
                Kind::Latex => latex_candidate(matched)?,
            };
            if matches!(fallback, Slot::Absent) {
                match &candidate.fallback {
                    Slot::Known(text) if text.is_empty() => {}
                    known => fallback = known.clone(),
                }
            }
            match candidate.parse {
                Parse::Value(value) => {
                    return Ok(Extraction {
                        value: Slot::Known(value),
                        fallback,
                    });
                }
                Parse::Failed => {}
                Parse::Unknown => {
                    // The oracle either stops here with a value outside the
                    // model or moves on; neither the value nor a later first
                    // fallback is knowable.
                    if matches!(fallback, Slot::Absent) {
                        fallback = Slot::Unknown;
                    }
                    return Ok(Extraction {
                        value: Slot::Unknown,
                        fallback,
                    });
                }
            }
        }
    }
    Ok(Extraction {
        value: Slot::Absent,
        fallback,
    })
}

/// Whether an expression match lies inside a numeric statement
/// (`Answer: 10-1=10`, `\boxed{\sum_{k=1}^{4}k=11}`): its segment of text
/// (between `:`, `$`, and line breaks, narrowed to the innermost brace group
/// holding the match) has a top-level `=` whose left side is closed
/// (`closed_lhs`). Neither side of a statement is the stated answer, so the
/// candidate abstains (an adjudicated exception; the oracle reads a number
/// from it).
fn in_statement(text: &str, start: usize) -> bool {
    let is_delimiter = |c: char| matches!(c, ':' | '\n' | '$');
    let (Some(before), Some(after)) = (text.get(..start), text.get(start..)) else {
        return false;
    };
    let mut head = before.rfind(is_delimiter).map_or(0, |index| index + 1);
    let mut tail = after
        .find(is_delimiter)
        .map_or(text.len(), |index| start + index);
    // The innermost brace group around the match (`\boxed{...}`), so the
    // `=` found is the one at the match's own depth, not one inside a
    // `\sum_{k=1}` bound.
    let mut depth = 0usize;
    for (index, c) in text[head..start].char_indices().rev() {
        match c {
            '}' => depth += 1,
            '{' if depth == 0 => {
                let opened = head + index + 1;
                let mut inner = 0usize;
                for (offset, c) in text[start..tail].char_indices() {
                    match c {
                        '{' => inner += 1,
                        '}' if inner == 0 => {
                            tail = start + offset;
                            break;
                        }
                        '}' => inner -= 1,
                        _ => {}
                    }
                }
                head = opened;
                break;
            }
            '{' => depth -= 1,
            _ => {}
        }
    }
    let sides = split_top_level(&text[head..tail], &['=']);
    sides.len() >= 2 && closed_lhs(&sides[0])
}

/// Commands that name a quantity: the ASCII command names the pinned
/// latex2sympy lexer tokenizes as `GREEK_CMD` or `OTHER_SYMBOL_CMD`, less
/// the constants the pinned lexer maps to a number (`\pi`) and less
/// `NON_SYMBOL_COMMANDS`. The lexer's full list is captured into
/// `tests/gold/oracle_symbol_commands.json`; a unit test pins this table and
/// `NON_SYMBOL_COMMANDS` together to it, so a change in the oracle's tables
/// fails loudly. These are the letters and letter-like names (the Greek
/// letters, `\ell`, `\hbar`, `\eth`, `\Bbbk`, ...), `\char` (which typesets a
/// character: `\char 65` is `A`), and the angle marks, which name an angle
/// by its label (`\angle 1=30`).
const SYMBOL_COMMANDS: [&str; 55] = [
    "Bbbk",
    "Delta",
    "Finv",
    "Game",
    "Gamma",
    "Lambda",
    "Omega",
    "Phi",
    "Pi",
    "Psi",
    "Sigma",
    "Theta",
    "Upsilon",
    "Xi",
    "alpha",
    "angle",
    "beta",
    "char",
    "chi",
    "circledS",
    "delta",
    "ell",
    "epsilon",
    "eta",
    "eth",
    "gamma",
    "hbar",
    "hslash",
    "imath",
    "iota",
    "jmath",
    "kappa",
    "lambda",
    "measuredangle",
    "mho",
    "mu",
    "nu",
    "omega",
    "omicron",
    "phi",
    "psi",
    "rho",
    "sigma",
    "sphericalangle",
    "tau",
    "theta",
    "upsilon",
    "varepsilon",
    "varphi",
    "varpi",
    "varrho",
    "varsigma",
    "vartheta",
    "xi",
    "zeta",
];

/// Commands the pinned latex2sympy lexer also reads as a symbol but which
/// denote an operator, a function, a constant or a glyph, not a quantity:
/// `\surd 9` is the square root of 9, `\Re` and `\Im` take the real and
/// imaginary part, `\nabla` is the gradient, `\complement` and `\nexists` are
/// set and logic operators, `\wp` is the Weierstrass function, `\varnothing`
/// is the empty set, `\prime` and `\backprime` are marks, and the rest are
/// shapes, card suits, musical signs and diagonals. The oracle reads
/// `\surd 9=4` as an assignment to a symbol and credits it; a numeric left
/// side holding one of these stays closed, so the equation is a statement.
/// One that is applied to nothing (`\surd=5`) or indexed (`\surd_{2}=5`)
/// has no operand and names a quantity, as a symbol command does.
const NON_SYMBOL_COMMANDS: [&str; 29] = [
    "Diamond",
    "Im",
    "Re",
    "backprime",
    "bigstar",
    "blacklozenge",
    "blacksquare",
    "blacktriangle",
    "clubsuit",
    "complement",
    "diagdown",
    "diagup",
    "diamondsuit",
    "flat",
    "heartsuit",
    "lozenge",
    "nabla",
    "natural",
    "nexists",
    "prime",
    "sharp",
    "spadesuit",
    "square",
    "surd",
    "triangle",
    "triangledown",
    "varnothing",
    "vartriangle",
    "wp",
];

/// LaTeX Greek letters the pinned lexer has no token for. They name a
/// symbol in LaTeX, and the oracle credits an assignment to them like any
/// other equation, so a left side holding one keeps the assignment reading.
const LATEX_GREEK_VARIANTS: [&str; 13] = [
    "varkappa",
    "digamma",
    "varGamma",
    "varDelta",
    "varTheta",
    "varLambda",
    "varXi",
    "varPi",
    "varSigma",
    "varUpsilon",
    "varPhi",
    "varPsi",
    "varOmega",
];

/// Text-style commands whose braced argument is a label when it holds a
/// letter (`\text{rate}`) and a number when it holds only digits
/// (`\mathrm{8}`).
const LABEL_COMMANDS: [&str; 13] = [
    "text",
    "textrm",
    "textit",
    "textbf",
    "textsf",
    "texttt",
    "textnormal",
    "mathrm",
    "mathit",
    "mathbf",
    "mathsf",
    "mathtt",
    "mbox",
];

/// Whether an equation's left side is closed: it names no symbol and holds a
/// digit or a constant, so the equation is a statement (`35=27`, `8+1=10`,
/// `\dbinom{8}{3}=48`, `\gcd(12,18)=3`, `e^{0}=7`, `\pi=7`).
///
/// The exact predicate: a left side made only of ASCII letters (`x`, `ab`,
/// `e`) is never closed. Otherwise it is closed when it names no symbol and
/// holds a digit, `e`, `I`, `\pi` or `\infty`. A symbol is:
/// - a symbol-naming command: one the pinned latex2sympy reads as a symbol
///   and that names a quantity (`SYMBOL_COMMANDS`: the Greek letters,
///   `\ell`, `\angle`, ...) or a LaTeX Greek letter its lexer lacks
///   (`LATEX_GREEK_VARIANTS`: `\varkappa`);
/// - an operator or glyph the lexer reads as a symbol
///   (`NON_SYMBOL_COMMANDS`: `\surd`, `\nabla`, `\square`, ...) when it is
///   indexed (`\surd_{2}`);
/// - a text-style command (`LABEL_COMMANDS`) whose argument holds a letter
///   (`\text{rate}`);
/// - any other letter (those in a text-style or `\operatorname` argument
///   are read as above) except `e` (Euler's number), `I` (the imaginary
///   unit), and an index bound by `\sum_{k=...}` or `\prod_{k=...}`.
///
/// Every other command (operators, functions, delimiters, spacing and
/// formatting: `\dbinom`, `\cdots`, `\lfloor`, `\gcd`, `\displaystyle`,
/// `\operatorname{lcm}`) names no symbol.
fn closed_lhs(lhs: &str) -> bool {
    let lhs = pystr::strip(lhs);
    if lhs.chars().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    let bound = bound_indices(lhs);
    let mut operand = false;
    let mut position = 0;
    while let Some(c) = lhs[position..].chars().next() {
        position += c.len_utf8();
        if c == '\\' {
            let rest = &lhs[position..];
            let name = &rest[..rest
                .find(|c: char| !c.is_ascii_alphabetic())
                .unwrap_or(rest.len())];
            position += name.len();
            if SYMBOL_COMMANDS.contains(&name) || LATEX_GREEK_VARIANTS.contains(&name) {
                return false;
            }
            // An indexed operator or glyph (`\surd_{2}`) is a name, not an
            // operator applied to an operand.
            if NON_SYMBOL_COMMANDS.contains(&name) && lhs[position..].trim_start().starts_with('_')
            {
                return false;
            }
            let labelled = LABEL_COMMANDS.contains(&name);
            if labelled || name == "operatorname" {
                let Some(argument) = braced_argument(&lhs[position..]) else {
                    return false;
                };
                position += argument.len() + 2;
                if labelled && argument.chars().any(char::is_alphabetic) {
                    return false;
                }
                operand |= labelled && argument.chars().any(|c| c.is_ascii_digit());
            }
            operand |= matches!(name, "pi" | "infty");
        } else if c.is_alphabetic() {
            if matches!(c, 'e' | 'I') {
                operand = true;
            } else if !bound.contains(&c) {
                return false;
            }
        } else if c.is_ascii_digit() {
            operand = true;
        }
    }
    operand
}

/// The braced argument at the start of `text` (`{lcm}(4,6)` gives `lcm`),
/// or `None` when `text` does not open a balanced group.
fn braced_argument(text: &str) -> Option<&str> {
    let inner = text.strip_prefix('{')?;
    let mut depth = 1usize;
    for (index, c) in inner.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&inner[..index]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Index letters bound by a `\sum` or `\prod` subscript (`\sum_{k=1}^{4}k`
/// binds `k`).
fn bound_indices(text: &str) -> Vec<char> {
    let mut bound = Vec::new();
    for operator in ["\\sum_", "\\prod_"] {
        for (index, _) in text.match_indices(operator) {
            let rest = text[index + operator.len()..].trim_start_matches(['{', ' ']);
            let mut chars = rest.chars();
            if let Some(letter) = chars.next().filter(|c| c.is_alphabetic())
                && chars.as_str().trim_start().starts_with('=')
            {
                bound.push(letter);
            }
        }
    }
    bound
}

/// The byte offset in `text` of the number or expression an expression match
/// extracts (its first non-empty `integer`, `decimal`, or `expr` group).
fn expression_offset(text: &str, matched: &PyMatch<'_, '_>) -> Option<usize> {
    let (_, group) = matched.groups.iter().find(|(name, group)| {
        !group.is_empty()
            && (name.starts_with("integer") || name.starts_with("decimal") || *name == "expr")
    })?;
    (group.as_ptr() as usize).checked_sub(text.as_ptr() as usize)
}

/// A ratio gold (`7:49`, `24:129:7`, `2:50`) as written, spaces removed.
fn ratio_text(gold: &str) -> Option<String> {
    let compact: String = pystr::strip(gold)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let terms: Vec<&str> = compact.split(':').collect();
    (terms.len() >= 2
        && terms.iter().all(|term| {
            let digits = term.strip_prefix('-').unwrap_or(term);
            !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
        }))
    .then_some(compact)
}

/// `extract_expr`: the number branch when an integer or decimal group
/// matched, otherwise `parse_expr` on the expression group.
fn expression_candidate(matched: &PyMatch<'_, '_>) -> Candidate {
    let first = |prefix: &str| {
        matched
            .groups
            .iter()
            .find(|(name, text)| name.starts_with(prefix) && !text.is_empty())
            .map(|(_, text)| *text)
    };
    let integer = first("integer");
    let decimal = first("decimal");
    if integer.is_some() || decimal.is_some() {
        let mut integer: String = integer
            .unwrap_or_default()
            .chars()
            .filter(|c| !matches!(c, ',' | ' '))
            .collect::<String>()
            .trim_start_matches('0')
            .to_string();
        if integer.is_empty() {
            integer = "0".to_string();
        }
        let decimal = decimal.unwrap_or_default().replace(',', ".");
        let number = format!("{integer}{decimal}");
        let percent = matched
            .group("percent")
            .is_some_and(|text| !text.is_empty());
        return Candidate {
            parse: number_parse(&number, percent),
            fallback: Slot::Known(number),
        };
    }
    let expression = matched.group("expr").unwrap_or_default();
    Candidate {
        parse: expression_parse(expression),
        fallback: Slot::Known(expression.to_string()),
    }
}

/// SymPy `Number(text)` on the oracle's normalized digit string.
fn number_parse(number: &str, percent: bool) -> Parse {
    if !number.is_ascii() {
        return Parse::Unknown;
    }
    let float = number.contains('.');
    match scalar::evaluate(number, scalar::Mode::ExprParse) {
        Some(value) => percent_of(
            Scalar {
                value,
                float,
                atomic: true,
                precise: significant_digits_ok(number),
                percent: false,
            },
            percent,
        )
        .map_or(Parse::Unknown, |scalar| Parse::Value(Value::Scalar(scalar))),
        None if !percent => big_integer(number, scalar::Mode::ExprParse),
        None => Parse::Unknown,
    }
}

/// `parse_expr(expr.replace("\n", " ").replace("^", "**"), evaluate=False)`.
fn expression_parse(expression: &str) -> Parse {
    let text = expression.replace('\n', " ");
    if certain_parse_expr_failure(&text) {
        return Parse::Failed;
    }
    if !text.is_ascii() {
        return Parse::Unknown;
    }
    match scalar::evaluate(&text, scalar::Mode::ExprParse) {
        Some(value) => Parse::Value(Value::Scalar(Scalar {
            value,
            float: text.contains('.'),
            atomic: is_plain_literal(&text),
            precise: significant_digits_ok(&text),
            percent: false,
        })),
        None => big_integer(&text, scalar::Mode::ExprParse),
    }
}

/// A closed integer expression whose value overflows `i128`, evaluated
/// exactly; anything else outside the rational evaluator stays unknown.
fn big_integer(text: &str, mode: scalar::Mode) -> Parse {
    match bigint::evaluate(text, mode) {
        Some(value) => match value.to_i128().and_then(|small| Rational::new(small, 1)) {
            Some(small) => Parse::Value(Value::Scalar(Scalar {
                value: small,
                float: false,
                atomic: false,
                precise: true,
                percent: false,
            })),
            None => Parse::Value(Value::Integer(value)),
        },
        None => Parse::Unknown,
    }
}

/// Expression shapes `parse_expr` certainly rejects (verified against the
/// pinned SymPy): `×`/`÷` are invalid Python characters, unbalanced
/// parentheses do not tokenize, a number or closing parenthesis followed by
/// `(` is a call on a SymPy number (`TypeError`), and two numbers separated
/// only by whitespace or a dangling operator (even before a final period)
/// are syntax errors.
fn certain_parse_expr_failure(text: &str) -> bool {
    if text.contains(['×', '÷']) {
        return true;
    }
    let mut depth = 0i32;
    for c in text.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth < 0 {
            return true;
        }
    }
    if depth != 0 {
        return true;
    }
    let tokens: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    for pair in tokens.windows(2) {
        if (pair[0].is_ascii_digit() || matches!(pair[0], '.' | ')')) && pair[1] == '(' {
            return true;
        }
    }
    let mut previous_digit = false;
    let mut gap = false;
    for c in text.chars() {
        if c.is_ascii_digit() {
            if previous_digit && gap {
                return true;
            }
            previous_digit = true;
            gap = false;
        } else if c.is_whitespace() {
            gap = previous_digit;
        } else {
            previous_digit = c == '.' && previous_digit;
            gap = false;
        }
    }
    // A dangling operator, possibly followed only by a sentence period
    // (`**468**.` extracts as `468**.`), is a syntax error.
    let trimmed: Vec<char> = tokens
        .iter()
        .rev()
        .skip_while(|c| **c == '.')
        .copied()
        .collect();
    trimmed
        .first()
        .is_some_and(|last| matches!(last, '+' | '-' | '*' | '/' | '^'))
}

/// A parenthesized or bare signed decimal literal: SymPy keeps it an atomic
/// `Number` even with `evaluate=False` (`5`, `-0.5`, `(5)`, `-(5)`, `(-5)`).
fn is_plain_literal(text: &str) -> bool {
    let mut rest: String = text.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut signed = false;
    loop {
        if !signed && let Some(stripped) = rest.strip_prefix('-') {
            rest = stripped.to_string();
            signed = true;
        } else if rest.starts_with('(') && rest.ends_with(')') && rest.len() >= 2 {
            rest = rest[1..rest.len() - 1].to_string();
        } else {
            break;
        }
    }
    !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_digit() || c == '.')
        && rest.chars().filter(|&c| c == '.').count() <= 1
        && rest.chars().any(|c| c.is_ascii_digit())
}

/// Every run of digits containing a decimal point has at most 15 significant
/// digits (leading zeros excluded).
fn significant_digits_ok(text: &str) -> bool {
    let mut run = String::new();
    let mut ok = true;
    let mut flush = |run: &mut String| {
        if run.contains('.') {
            let digits: String = run.chars().filter(char::is_ascii_digit).collect();
            let significant = digits.trim_start_matches('0').len();
            ok &= significant <= 15;
        }
        run.clear();
    };
    for c in text.chars() {
        if c.is_ascii_digit() || c == '.' {
            run.push(c);
        } else {
            flush(&mut run);
        }
    }
    flush(&mut run);
    ok
}

/// `convert_to_pct`: `Mul(value, 1/100)`, atomic only around a plain number.
/// An unrepresentable scaled value is unknown; its unscaled value must not
/// survive into value comparison.
fn percent_of(scalar: Scalar, percent: bool) -> Option<Scalar> {
    if !percent {
        return Some(scalar);
    }
    let value = Rational::new(1, 100).and_then(|hundredth| scalar.value.multiply(hundredth))?;
    Some(Scalar {
        value,
        atomic: scalar.atomic && !scalar.percent,
        percent: true,
        ..scalar
    })
}

/// `extract_latex`: every `first_latex*` / `nextN_latex*` group, normalized
/// and parsed; several parsed groups form one `FiniteSet`.
fn latex_candidate(matched: &PyMatch<'_, '_>) -> Result<Candidate, Exhausted> {
    let mut groups: Vec<(&str, &str)> = Vec::new();
    for prefix in ["first", "next1", "next2", "next3", "next4", "next5"] {
        let latex_prefix = format!("{prefix}_latex");
        if let Some((name, text)) = matched
            .groups
            .iter()
            .find(|(name, text)| name.starts_with(&latex_prefix) && !text.is_empty())
        {
            groups.push((name, text));
        }
    }
    let mut strings = Vec::new();
    let mut parses = Vec::new();
    for (name, latex) in &groups {
        let (prefix, group) = name.split_once('_').unwrap_or((name, ""));
        let percent = matched
            .group(&format!("{prefix}_percent"))
            .is_some_and(|text| !text.is_empty());
        let mode = if group == "latexBoxed" {
            Boxed::Last
        } else {
            Boxed::All
        };
        // `equations` keeps only the text after the last `=`, so an `=`
        // inside a bound (`\sum_{k=1}^{4}k=11`) would hide a statement: a
        // single top-level `=` with a closed left side stays a statement.
        // The body is the first two normalization steps, computed once and
        // reused instead of re-running them inside `normalize`.
        let body = latex_norm::equation_body(latex, mode)?;
        let normalized = latex_norm::normalize_body(&body)?;
        let sides = split_top_level(&body, &['=']);
        // Its fallback string is the whole statement, not the cut right side.
        if sides.len() == 2 && body.matches('=').count() > 1 && closed_lhs(&sides[0]) {
            parses.push(Parse::Value(Value::Equation {
                assignment: Some(false),
                lhs: pystr::strip(&sides[0]).to_string(),
                rhs: Box::new(latex_parse(&normalized, percent)),
            }));
            strings.push(pystr::strip(&body).to_string());
        } else {
            parses.push(latex_parse(&normalized, percent));
            strings.push(normalized);
        }
    }
    let Some(first_string) = strings.first().cloned() else {
        return Ok(Candidate {
            fallback: Slot::Known(String::new()),
            parse: Parse::Failed,
        });
    };
    if parses.len() == 1 {
        return Ok(Candidate {
            fallback: Slot::Known(first_string),
            parse: parses.remove(0),
        });
    }
    let all_known = parses.iter().all(|parse| matches!(parse, Parse::Value(_)));
    let any_unknown = parses.iter().any(|parse| matches!(parse, Parse::Unknown));
    if all_known {
        let mut elements = Vec::new();
        let mut representable = true;
        for parse in &parses {
            match parse {
                Parse::Value(Value::Scalar(scalar)) => elements.push(scalar.value),
                Parse::Value(Value::Set(values)) => elements.extend(values.iter().copied()),
                _ => representable = false,
            }
        }
        return Ok(Candidate {
            fallback: Slot::Known(strings.join(" and ")),
            parse: if representable {
                Parse::Value(Value::Set(finite_set(elements)))
            } else {
                Parse::Unknown
            },
        });
    }
    if matches!(parses[0], Parse::Failed) {
        // At least one failure: the oracle keeps the first, which failed.
        return Ok(Candidate {
            fallback: Slot::Known(first_string),
            parse: Parse::Failed,
        });
    }
    if !any_unknown {
        return Ok(Candidate {
            fallback: Slot::Known(first_string),
            parse: parses.remove(0),
        });
    }
    // Whether every group parses decides between the joined set and the first
    // group alone; both the value and the fallback are unknowable.
    Ok(Candidate {
        fallback: Slot::Unknown,
        parse: Parse::Unknown,
    })
}

fn finite_set(mut values: Vec<Rational>) -> Vec<Rational> {
    values.sort_by(Rational::compare);
    values.dedup();
    values
}

/// Top-level split on a separator outside brackets and braces.
fn split_top_level(text: &str, separators: &[char]) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for c in text.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth == 0 && separators.contains(&c) {
            parts.push(std::mem::take(&mut current));
        } else {
            current.push(c);
        }
    }
    parts.push(current);
    parts
}

static PARENTHESIZED_NUMBER: LazyLock<PyRegex> =
    LazyLock::new(|| PyRegex::new(r"\((\s*-?\d+(?:\.\d+)?\s*)\)", false));

static COMMA_NUMBER: LazyLock<PyRegex> =
    LazyLock::new(|| PyRegex::new(r"^\s*-?\d{1,3}(,\d{3})+(\.\d+)?\s*$", false));

/// `latex2sympy(normalized)` within the bounded model.
fn latex_parse(normalized: &str, percent: bool) -> Parse {
    if pystr::strip(normalized).is_empty() {
        return Parse::Failed;
    }
    let parse = latex_parse_value(normalized);
    match parse {
        Parse::Value(Value::Scalar(scalar)) => percent_of(scalar, percent)
            .map_or(Parse::Unknown, |scalar| Parse::Value(Value::Scalar(scalar))),
        Parse::Value(_) if percent => Parse::Unknown,
        other => other,
    }
}

fn latex_parse_value(normalized: &str) -> Parse {
    let text = pystr::strip(normalized);
    // latex2sympy reads `×`, `⋅`, `÷`, and `−` as the ASCII operators; any
    // other non-ASCII character is outside the bounded model.
    if !text
        .chars()
        .all(|c| c.is_ascii() || matches!(c, '×' | '÷' | '⋅' | '−'))
    {
        return Parse::Unknown;
    }
    if COMMA_NUMBER.is_match(text).unwrap_or(false) {
        return scalar_parse(&text.replace(',', ""));
    }
    // Braced sets: `\{1,2\}` is a `FiniteSet`.
    if let Some(inner) = text
        .strip_prefix("\\{")
        .and_then(|rest| rest.strip_suffix("\\}"))
        && balanced(inner)
        && !inner.contains("\\{")
    {
        let parts = split_top_level(inner, &[',', ';']);
        let Some(values) = exact_elements(&parts) else {
            return Parse::Unknown;
        };
        return Parse::Value(Value::Set(finite_set(values)));
    }
    // Bracketed pairs and tuples.
    if let (Some(open), Some(close)) = (text.chars().next(), text.chars().last())
        && matches!(open, '(' | '[')
        && matches!(close, ')' | ']')
    {
        let inner = &text[1..text.len() - 1];
        let parts = split_top_level(inner, &[',']);
        if parts.len() >= 2 && balanced(inner) {
            let Some(values) = exact_elements(&parts) else {
                return Parse::Unknown;
            };
            let same_brackets = open == '(' && close == ')' || open == '[' && close == ']';
            if values.len() == 2 {
                return bracketed_pair(open, close, values[0], values[1]);
            }
            if same_brackets {
                return Parse::Value(Value::Tuple {
                    square: open == '[',
                    values,
                });
            }
            return Parse::Unknown;
        }
    }
    let parts = split_top_level(text, &[',', ';']);
    if parts.len() >= 2 {
        let Some(values) = exact_elements(&parts) else {
            return Parse::Unknown;
        };
        return Parse::Value(Value::Set(finite_set(values)));
    }
    let equation = split_top_level(text, &['=']);
    if equation.len() == 2 {
        let (lhs, rhs) = (pystr::strip(&equation[0]), pystr::strip(&equation[1]));
        if lhs.is_empty()
            || rhs.is_empty()
            || text.contains(['<', '>', '!'])
            || text.contains("\\=")
        {
            return Parse::Unknown;
        }
        return Parse::Value(Value::Equation {
            assignment: assignment_lhs(lhs),
            lhs: lhs.to_string(),
            rhs: Box::new(latex_parse_value(rhs)),
        });
    }
    if equation.len() > 2 || text.contains(['<', '>']) {
        return Parse::Unknown;
    }
    scalar_parse(text)
}

fn balanced(text: &str) -> bool {
    let mut depth = 0i32;
    for c in text.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

/// A bracketed pair under interval semantics, which latex2sympy shares:
///
/// - `start < end`: the interval, open or closed per bracket;
/// - `[a,a]`: the closed degenerate interval, the set `{a}`;
/// - a half-open degenerate interval or a reversed interval with mixed
///   brackets (`[a,a)`, `(2,1]`): the empty set;
/// - `(a,a)` and a reversed same-bracket pair (`(2,1)`, `[2,1]`): the
///   ordered pair latex2sympy reads.
///
/// A pair is never the tuple of its other bracket shape: `[a,a]` and
/// `(a,a)` differ, and so do `[3,2]` and `(3,2)`.
fn bracketed_pair(open: char, close: char, start: Rational, end: Rational) -> Parse {
    let (left_open, right_open) = (open == '(', close == ')');
    match start.compare(&end) {
        std::cmp::Ordering::Less => Parse::Value(Value::Interval {
            left_open,
            right_open,
            start,
            end,
        }),
        std::cmp::Ordering::Equal if !left_open && !right_open => {
            Parse::Value(Value::Set(vec![start]))
        }
        _ if left_open != right_open => Parse::Value(Value::Set(Vec::new())),
        _ => Parse::Value(Value::Tuple {
            square: !left_open,
            values: vec![start, end],
        }),
    }
}

/// Every element an exact scalar (decimal elements keep their exact value).
fn exact_elements(parts: &[String]) -> Option<Vec<Rational>> {
    parts
        .iter()
        .map(|part| match scalar_parse(pystr::strip(part)) {
            Parse::Value(Value::Scalar(scalar)) if !scalar.percent => Some(scalar.value),
            _ => None,
        })
        .collect()
}

/// `is_expr_of_only_symbols(lhs)` for the left side text: letters parse to
/// symbols except `e` (Euler's number) and `I` (the imaginary unit). A closed
/// left side (`closed_lhs`) is `Some(false)`: the equation is a statement (an
/// adjudicated exception; the oracle compares its right side). Anything else
/// is unknown.
fn assignment_lhs(lhs: &str) -> Option<bool> {
    if !lhs.is_empty() && lhs.chars().all(|c| c.is_ascii_alphabetic()) {
        return if lhs.contains(['e', 'I']) {
            None
        } else {
            Some(true)
        };
    }
    // A closed left side (`35`, `8+1`, `2\cdot 3`, `\frac{1}{2}`, `e^{0}`)
    // makes the equation a statement, never an assignment of its right side.
    closed_lhs(lhs).then_some(false)
}

/// A closed scalar through the bounded LaTeX evaluator. A trailing `%` or
/// `\%` is latex2sympy's `Mul(1/100, value)`: a compound, never
/// percent-atomic.
fn scalar_parse(text: &str) -> Parse {
    let text = pystr::strip(text);
    let (body, percent) = match text.strip_suffix('%') {
        Some(body) => {
            let body = body.strip_suffix('\\').unwrap_or(body);
            // A percent scales the whole remaining body only when it is one
            // term: in `2-1\%` the percent belongs to the `1` alone.
            if body.ends_with('\\') || body.contains('%') || has_binary_additive(body) {
                return Parse::Unknown;
            }
            (body, true)
        }
        None => (text, false),
    };
    // latex2sympy reads a ratio colon as division (`16:4` is 4); a ratio chain
    // (`1:2:3`) or a clock time (`2:30`) is not one number.
    let Some(expression) = ratio_as_division(&latex_to_expression(body)) else {
        return Parse::Unknown;
    };
    let Some(value) = scalar::evaluate(&expression, scalar::Mode::LatexParse) else {
        return if percent {
            Parse::Unknown
        } else {
            big_integer(&expression, scalar::Mode::LatexParse)
        };
    };
    let scalar = Scalar {
        value,
        float: body.contains('.'),
        atomic: is_plain_literal(body),
        precise: significant_digits_ok(body),
        percent: false,
    };
    if !percent {
        return Parse::Value(Value::Scalar(scalar));
    }
    percent_of(scalar, true).map_or(Parse::Unknown, |scaled| {
        Parse::Value(Value::Scalar(Scalar {
            atomic: false,
            ..scaled
        }))
    })
}

/// Whether `text` has a top-level binary `+` or `-` (outside any group and
/// not a leading sign or a sign right after another operator).
fn has_binary_additive(text: &str) -> bool {
    let mut depth = 0i32;
    let mut operand = false;
    for c in text.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            '+' | '-' | '−' if depth == 0 && operand => return true,
            _ => {}
        }
        if !c.is_whitespace() {
            operand =
                depth > 0 || !matches!(c, '+' | '-' | '−' | '*' | '/' | '^' | '×' | '÷' | '⋅');
        }
    }
    false
}

/// `sympy_expr_eq(gold, pred, precision=5)` restricted to provable truths.
/// The value comparison as a tri-state — an unparseable
/// (`Parse::Unknown`) equation side is UNPROVED, not proved unequal.
fn value_verdict(gold: &Value, prediction: &Value) -> Cmp {
    let is_equation = |value: &Value| matches!(value, Value::Equation { .. });
    let mut gold = gold.clone();
    let mut prediction = prediction.clone();
    // An assignment gold (`x = 5`) compares its right side to a non-equation.
    if let Value::Equation {
        assignment, rhs, ..
    } = &gold
        && !is_equation(&prediction)
    {
        match (assignment, rhs.as_ref()) {
            (Some(true), Parse::Value(rhs)) => gold = rhs.clone(),
            (Some(false), _) => {}
            _ => return Cmp::Unsupported,
        }
    }
    // A predicted equation compares its right side to a non-equation gold;
    // a numeric left side (`35=27`) is a statement, not an answer.
    if let Value::Equation {
        assignment,
        lhs,
        rhs,
    } = &prediction
        && !is_equation(&gold)
    {
        match (assignment, rhs.as_ref()) {
            (Some(false), _) => return Cmp::NotEqual,
            (Some(true), Parse::Value(rhs)) => prediction = rhs.clone(),
            // An unclassified symbol expression (`\alpha_{2}`, `x_{2}`, a bare
            // `\surd_{2}`) keeps the assignment reading. Only a letters-only
            // left side naming Euler's `e` or the imaginary `I` (`e`, `Ie`)
            // may be a constant rather than a variable, so it stays unproved.
            (None, Parse::Value(rhs)) if !lhs.chars().all(|c| c.is_ascii_alphabetic()) => {
                prediction = rhs.clone();
            }
            _ => return Cmp::Unsupported,
        }
    }
    match (&gold, &prediction) {
        (
            Value::Equation {
                assignment: gold_assignment,
                lhs: gold_lhs,
                rhs: gold_rhs,
            },
            Value::Equation {
                assignment: prediction_assignment,
                lhs: prediction_lhs,
                rhs: prediction_rhs,
            },
        ) => {
            if *gold_assignment == Some(true) && *prediction_assignment == Some(true) {
                // `Eq(x, 5)` against `Eq(x, 5)`: the same symbol on the left
                // and equal float-free right sides are structurally identical
                // relations.
                if gold_lhs != prediction_lhs {
                    Cmp::NotEqual
                } else {
                    match (gold_rhs.as_ref(), prediction_rhs.as_ref()) {
                        (Parse::Value(left), Parse::Value(right)) => value_verdict(left, right),
                        // An unparseable right side is unproved, not unequal.
                        _ => Cmp::Unsupported,
                    }
                }
            } else {
                // Non-assignment equations are statements, not relations to
                // match — but an unparseable right side is unproved, not
                // proved unequal.
                match (gold_rhs.as_ref(), prediction_rhs.as_ref()) {
                    (Parse::Value(_), Parse::Value(_)) => Cmp::NotEqual,
                    _ => Cmp::Unsupported,
                }
            }
        }
        (Value::Scalar(gold), Value::Scalar(prediction)) => {
            if scalars_equal(gold, prediction) {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        }
        (Value::Integer(gold), Value::Integer(prediction)) => {
            if gold == prediction {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        }
        (Value::Set(gold), Value::Set(prediction)) => {
            if gold == prediction {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        }
        (Value::Scalar(scalar), Value::Set(set)) | (Value::Set(set), Value::Scalar(scalar)) => {
            if !scalar.percent && set.as_slice() == [scalar.value] {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        }
        (
            Value::Interval {
                left_open,
                right_open,
                start,
                end,
            },
            Value::Interval {
                left_open: other_left,
                right_open: other_right,
                start: other_start,
                end: other_end,
            },
        ) => {
            if left_open == other_left
                && right_open == other_right
                && start == other_start
                && end == other_end
            {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        }
        (
            Value::Tuple {
                square: gold_square,
                values: gold,
            },
            Value::Tuple {
                square: prediction_square,
                values: prediction,
            },
        ) => {
            if gold_square == prediction_square && gold == prediction {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        }
        // Distinct value kinds never compare equal within the model.
        _ => Cmp::NotEqual,
    }
}

/// SymPy scalar equality at precision 5 (`sympy_numeric_eq` and its
/// neighbours), restricted to provable truths:
///
/// - float-free values compare exactly (`doit()` structural equality), and
///   equal values whose float arithmetic is exact match through
///   `simplify(a - b) == 0`;
/// - otherwise a side must be an atomic `Float` (or a percentage of one), so
///   both sides are rounded to five decimals and compared. An `Integer`
///   never equals a rounded `Float`; it matches only through `simplify(a - b)`
///   being zero, which is certain only for a plain float literal of equal
///   value. Rounding claims require every float literal to be exactly
///   representable for the comparison (at most 15 significant digits) and the
///   exact value to sit clear of a rounding tie, so binary arithmetic cannot
///   flip the result.
fn scalars_equal(gold: &Scalar, prediction: &Scalar) -> bool {
    // Exactly equal values are mathematically equal, whatever their SymPy
    // types (`32.5\%` is 13/40, `x = 6.0` is `x = 6`). The oracle sometimes
    // keeps such pairs apart by type; that is an adjudicated exception.
    if gold.value == prediction.value {
        return true;
    }
    if !gold.float && !prediction.float {
        return false;
    }
    let atomic_float = |scalar: &Scalar| scalar.atomic && scalar.float;
    if !(atomic_float(gold) || atomic_float(prediction)) || !(gold.precise && prediction.precise) {
        return false;
    }
    let integer_typed = |scalar: &Scalar| !scalar.float && scalar.value.denominator == 1;
    for (integer, other) in [(gold, prediction), (prediction, gold)] {
        if integer_typed(integer) {
            return atomic_float(other) && !other.percent && other.value == integer.value;
        }
    }
    match (
        gold.value.rounded_five_clear(),
        prediction.value.rounded_five_clear(),
    ) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Pattern construction, spelled exactly as lighteval builds its regexes.

const EXPR_OPERATORS: [&str; 9] = [
    r"\+", r"\-", r"\*", r"\×", r"\/", r"\^", r"\(", r"\)", r"\÷",
];
const CURRENCY: &str = r"\$€£¥₹₽₪₩₫฿₡₢₣₤₥₦₧₨₩₪₫₭₮₯₰₱₲₳₴₵₶₷₸₹₺₻₼₽₾₿";

/// `lazy_expr_regex(ExprExtractionConfig(), Language.ENGLISH)`.
pub(super) fn expression_patterns() -> Vec<(String, u32)> {
    let number = concat!(
        r"(?:",
        r"(?P<integer1>-?\d{1,3}(?:[ ,]\d{3})+)(?P<decimal1>\.\d+)?|",
        r"(?P<integer2>-?\d+)(?P<decimal2>[.,]\d+)|",
        r"(?P<decimal3>\.\d+)|",
        r"(?P<integer3>-?\d+)",
        r")(?P<percent>\s*(?:%|[Pp]ercent|\s*[Pp]ercentage|\s*[Pp]ct))?"
    );
    let operators = EXPR_OPERATORS.concat();
    let all_chars = format!(r"[\d\.\s{operators}]");
    let expression = format!(r"(?P<expr>-?\(?-?\d{all_chars}*[{operators}]{all_chars}+\)?)");
    let full_stop = r"[\.\.]";
    let comma = r"[,\,]";
    let colon = r"[:\:]";
    let space = r"(?:\s|\ )";
    let prefix = format!(r"(?:^|{space}|\=)(?:\*\*)?");
    let suffix = format!(r"(?:\*\*)?(?:{full_stop}|{comma}|\s?{colon}|{space}|\)|\$|$)");
    let with_anchors = format!("(?:{prefix}{expression}{suffix})");
    let number_with_anchors = format!("(?:{prefix}[{CURRENCY}]?{number})");
    let either = format!("(?:{with_anchors}|{number_with_anchors})");
    let answer = "(?i:answer)";
    vec![
        (
            format!(r"(?i:final answer is)\:?\s*{either}\.?\s?I hope"),
            0,
        ),
        (format!(r"(?i:final answer.{{0,100}}?)\s+is\:?{either}"), 50),
        (
            format!(r"{answer}\s?{colon}(?:.{{0,100}}=\s*|.{{0,50}}?){either}(?!\s*=)"),
            100,
        ),
        (
            format!(r"{answer}(?:.{{0,100}}=\s*|.{{0,50}}?){either}(?!\s*=)"),
            200,
        ),
        (with_anchors, 300),
        (number_with_anchors, 300),
    ]
}

/// `make_latex_env_pattern(prefix, context)`.
fn latex_env(prefix: &str, boxed: bool) -> String {
    let percent = format!(r"(?P<{prefix}percent>(?:\\?%|[Pp]ercent|[Pp]ercentage|[Pp]ct))");
    let mut display_dollar = r"(?:[^$]|\$(?!\$))".to_string();
    let mut display_bracket = r"(?:[^\\]|\\(?!\]))".to_string();
    let mut inline_dollar = r"(?:\\[$]|[^\n$])".to_string();
    let mut inline_parenthesis = r"(?:[^\\\n]|\\(?!\)))".to_string();
    let mut inline_bracket = r"[^\n\]\[]".to_string();
    for content in [
        &mut display_dollar,
        &mut display_bracket,
        &mut inline_dollar,
        &mut inline_parenthesis,
        &mut inline_bracket,
    ] {
        *content = if boxed {
            format!(r"{content}*?\\boxed{{{content}+?}}{content}*?")
        } else {
            format!("{content}+?")
        };
    }
    let mut patterns = vec![
        format!(r"(?<!\\)\$\$(?P<{prefix}latexDisplayDollar>{display_dollar})(?<!\\)\$\$"),
        format!(r"(?<!\\)\\\[(?P<{prefix}latexDisplayBracket>{display_bracket})(?<!\\)\\\]"),
        format!(r"(?<!\\|\d)\$(?P<{prefix}latexInlineDollar>{inline_dollar})(?<!\\)\$"),
        format!(r"(?<!\\)\\\((?P<{prefix}latexInlineParenthesis>{inline_parenthesis})(?<!\\)\\\)"),
        format!(r"\s\[(?P<{prefix}latexInlineBracket>{inline_bracket})\]\s"),
    ];
    if !boxed {
        let simple = r"-?\d+(?:[.,]\d+)?";
        patterns.push(format!(
            r"(?P<{prefix}latexFraction>-?\\frac{{{simple}}}{{{simple}}})"
        ));
    }
    format!(r"(?:(?:{})\s*{percent}?)", patterns.join("|"))
}

fn next_groups(boxed: bool) -> String {
    (1..=5)
        .map(|index| {
            format!(
                r"(?:\s*(?:and|or|,)\s*{})?",
                latex_env(&format!("next{index}_"), boxed)
            )
        })
        .collect()
}

/// `lazy_latex_regex(LatexExtractionConfig(boxed_match_priority=...))`.
pub(super) fn latex_patterns(boxed_priority: u32) -> Vec<(String, u32)> {
    let envs = format!("(?:{}{})", latex_env("first_", false), next_groups(false));
    let colon = r"[:\:]";
    let answer = "(?i:answer)";
    vec![
        (format!(r"(?i:final answer is)\:?\s*{envs}\.?\s?I hope"), 0),
        (
            format!(r"(?i:final answer.{{0,100}}?)\s+is\:?\s*{envs}"),
            50,
        ),
        (format!(r"{answer}\s?{colon}.{{0,50}}?{envs}"), 100),
        (format!(r"{answer}.{{0,50}}?{envs}"), 200),
        (envs, 300),
        (
            format!("{}{}", latex_env("first_", true), next_groups(true)),
            boxed_priority,
        ),
        (
            r"(?P<first_latexBoxed>\\boxed{.+})".to_string(),
            boxed_priority,
        ),
    ]
}

/// `get_extraction_regexes` + priority grouping: LaTeX targets sort before
/// expression targets, then patterns group by priority (stable).
fn groups(targets: &[(Kind, Vec<(String, u32)>)]) -> Groups {
    let mut all: Vec<(u32, String, Kind)> = Vec::new();
    for (kind, patterns) in targets {
        for (pattern, priority) in patterns {
            all.push((*priority, pattern.clone(), *kind));
        }
    }
    all.sort_by_key(|entry| entry.0);
    let mut grouped: Groups = Vec::new();
    let mut current: Option<u32> = None;
    for (priority, pattern, kind) in all {
        let dotall = matches!(kind, Kind::Latex);
        let compiled = (PyRegex::new(&pattern, dotall), kind);
        if current == Some(priority)
            && let Some(group) = grouped.last_mut()
        {
            group.push(compiled);
        } else {
            grouped.push(vec![compiled]);
            current = Some(priority);
        }
    }
    grouped
}

static PREDICTION_GROUPS: LazyLock<Groups> = LazyLock::new(|| {
    groups(&[
        (Kind::Latex, latex_patterns(0)),
        (Kind::Expression, expression_patterns()),
    ])
});
static EXPRESSION_GOLD_GROUPS: LazyLock<Groups> =
    LazyLock::new(|| groups(&[(Kind::Expression, expression_patterns())]));
static LATEX_GOLD_GROUPS: LazyLock<Groups> =
    LazyLock::new(|| groups(&[(Kind::Latex, latex_patterns(55))]));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_extraction_is_a_parsed_incorrect_outcome() {
        // Nothing extracted: lighteval's per-prediction list holds one empty
        // entry, `compare_gold_target` forms no (gold, target) pair, and the
        // metric aggregates `max([0.0]) == 0.0`. That is a parsed, incorrect
        // verdict, NOT the caught-exception (unparsed) shape, so the verdict
        // must be `Some(NotEqual)` rather than `None`.
        for target in [GoldTarget::Expression, GoldTarget::Latex] {
            for response in ["", "   ", "\n\t ", "I cannot answer this."] {
                assert_eq!(
                    certainly_verdict(response, "42", target),
                    Some(Cmp::NotEqual),
                    "{response:?} / {target:?}"
                );
            }
        }
    }

    #[test]
    fn percent_overflow_never_compares_the_unscaled_value() {
        let max = i128::MAX;
        let percent = format!("1/({max})%");
        let unscaled = format!("1/({max})");
        assert!(matches!(scalar_parse(&percent), Parse::Unknown));
        assert!(matches!(
            scalar_parse(&unscaled),
            Parse::Value(Value::Scalar(_))
        ));

        // Exercise extraction as well as the scalar parser: before the checked
        // conversion, this pair returned Equal from the retained raw Rational.
        assert_eq!(
            certainly_verdict(
                &format!(r"\boxed{{1/({max})\%}}"),
                &format!("$1/({max})$"),
                GoldTarget::Latex,
            ),
            Some(Cmp::Unsupported)
        );
    }

    #[test]
    fn percent_scaling_preserves_valid_and_boundary_values() {
        let parse = |text: &str| match scalar_parse(text) {
            Parse::Value(value) => value,
            other => panic!("expected a bounded value for {text:?}, got {other:?}"),
        };
        let max = i128::MAX;
        let largest_simple_denominator = max / 100;
        for (percent, plain) in [
            ("32.5%".to_string(), "13/40".to_string()),
            (format!("{max}%"), format!("{max}/100")),
            (
                format!("1/({largest_simple_denominator})%"),
                format!("1/({})", largest_simple_denominator * 100),
            ),
            (format!("100/({max})%"), format!("1/({max})")),
            (format!("-100/({max})%"), format!("-1/({max})")),
        ] {
            assert_eq!(
                value_verdict(&parse(&percent), &parse(&plain)),
                Cmp::Equal,
                "{percent} vs {plain}"
            );
        }

        let overflowing_denominator = largest_simple_denominator + 1;
        assert!(matches!(
            scalar_parse(&format!("1/({overflowing_denominator})%")),
            Parse::Unknown
        ));
    }

    #[test]
    fn rejects_operator_statements_the_oracle_credits() {
        let expression =
            |response: &str, gold: &str| certainly_correct(response, gold, GoldTarget::Expression);
        let latex =
            |response: &str, gold: &str| certainly_correct(response, gold, GoldTarget::Latex);
        // An operator applied to a number is a statement.
        for (response, gold) in [
            ("\\boxed{\\surd 9=4}", "4"),
            ("\\boxed{\\surd{16}=5}", "5"),
            ("\\boxed{\\Re 9=4}", "4"),
            ("\\boxed{\\Im 9=4}", "4"),
            ("\\boxed{\\nabla 9=4}", "4"),
            ("\\boxed{\\complement 9=4}", "4"),
            ("\\boxed{\\varnothing 9=4}", "4"),
            ("\\boxed{\\square 9=4}", "4"),
            ("\\boxed{\\prime 9=4}", "4"),
            ("Answer: \\surd 9 = 4", "4"),
        ] {
            assert!(!expression(response, gold), "{response}");
            assert!(!latex(response, &format!("${gold}$")), "{response}");
        }
        assert!(!latex("The answer is $\\nabla 9=4$.", "$4$"));
        // Not applied to an operand, the command names a quantity.
        assert!(expression("\\boxed{\\surd_{2}=5}", "5"));
        assert!(latex("\\boxed{\\surd=5}", "$5$"));
        assert!(!expression("\\boxed{\\surd_{2}=5}", "6"));
        // A symbol command with a number names the quantity: an angle label.
        assert!(expression("\\boxed{\\angle 1=30}", "30"));
        assert!(latex("\\boxed{\\angle 1=30}", "$30$"));
    }

    #[test]
    fn unknown_equation_lhs_stays_unsupported_with_assignment_and_statement_controls() {
        assert_eq!(
            certainly_verdict("\\boxed{e=7}", "7", GoldTarget::Expression),
            Some(Cmp::Unsupported)
        );
        assert_eq!(
            certainly_verdict("\\boxed{x=7}", "7", GoldTarget::Expression),
            Some(Cmp::Equal)
        );
        assert_eq!(
            certainly_verdict("\\boxed{7=7}", "7", GoldTarget::Expression),
            Some(Cmp::NotEqual)
        );
    }

    #[test]
    fn decides_reviewer_witness_shapes() {
        let expression =
            |response: &str, gold: &str| certainly_correct(response, gold, GoldTarget::Expression);
        let latex =
            |response: &str, gold: &str| certainly_correct(response, gold, GoldTarget::Latex);
        // A numeric statement is not an answer: neither side is extracted.
        assert!(!expression("Answer: 204 = 205", "204"));
        assert!(!expression("Answer: 205 = 204", "204"));
        assert!(!expression("Answer: 10-1=10", "10"));
        assert!(!expression("Answer: \\frac{1}{2}=7", "7"));
        assert!(!expression("\\boxed{8+1=10}", "10"));
        assert!(!latex("\\boxed{2\\cdot 3=7}", "$7$"));
        assert!(!latex("\\boxed{(2+2)=5}", "$5$"));
        // Constants close a left side; a named symbol, even subscripted with a
        // digit, keeps the assignment reading.
        for (statement, gold) in [("e^{0}=7", "7"), ("I^{2}=7", "7"), ("\\pi=7", "7")] {
            let boxed = format!("\\boxed{{{statement}}}");
            assert!(!expression(&boxed, gold), "{statement}");
            assert!(!latex(&boxed, &format!("${gold}$")), "{statement}");
        }
        for symbol in [
            "\\alpha_{2}",
            "\\alpha",
            "x_{2}",
            "\\varpi_{2}",
            "\\varkappa_{2}",
            "\\varkappa",
        ] {
            let boxed = format!("\\boxed{{{symbol}=5}}");
            assert!(expression(&boxed, "5"), "{symbol}");
            assert!(latex(&boxed, "$5$"), "{symbol}");
        }
        assert!(expression("Answer: \\alpha_{2} = 5", "5"));
        // Only symbol-naming commands and text labels name a variable; every
        // other command (operators, functions, delimiters, formatting) is
        // closed, as are sum and product indices.
        for statement in [
            "\\dbinom{8}{3}=48",
            "\\tbinom{8}{3}=48",
            "1+2+\\cdots+100=5000",
            "1+2+\\dots+100=5000",
            "\\left\\lfloor\\frac{7}{2}\\right\\rfloor=4",
            "\\lceil\\frac{7}{2}\\rceil=3",
            "\\gcd(12,18)=3",
            "\\max(3,7)=3",
            "\\arctan(0)=1",
            "\\sinh(0)=1",
            "\\lvert -3\\rvert=4",
            "\\vert -3\\vert=4",
            "\\displaystyle 2+2=5",
            "\\overline{12}=13",
            "\\quad 2+2=5",
            "\\mathrm{8}=9",
            "\\textstyle 2+2=5",
            "\\sum_{k=1}^{4}k=11",
            "\\prod_{k=1}^{4}k=25",
            "\\operatorname{lcm}(4,6)=13",
        ] {
            let (_, right) = statement.rsplit_once('=').unwrap();
            let boxed = format!("\\boxed{{{statement}}}");
            assert!(!expression(&boxed, right), "{statement}");
            assert!(!latex(&boxed, &format!("${right}$")), "{statement}");
        }
        for label in ["\\text{rate}", "\\text{x}", "\\mathrm{x}", "\\textbf{n}"] {
            let boxed = format!("\\boxed{{{label}=5}}");
            assert!(expression(&boxed, "5"), "{label}");
            assert!(latex(&boxed, "$5$"), "{label}");
        }
        // An expression ratio gold is read whole: as written, or as the
        // quotient of two terms; a clock-time-shaped gold (`7:49`) and a chain
        // match only as written.
        assert!(!expression("\\boxed{49:7}", "7:49"));
        assert!(!expression("\\boxed{7}", "7:49"));
        assert!(expression("\\boxed{24:129}", "24:129"));
        assert!(expression("\\boxed{2:50}", "2:50"));
        assert!(expression("\\boxed{170:5}", "34:1"));
        assert!(!expression("\\boxed{\\frac{1}{7}}", "7:49"));
        assert!(expression("\\boxed{\\frac{1}{8}}", "8:64"));
        assert!(!expression("\\boxed{1:7}", "7:1"));
        assert!(!expression("\\boxed{2:4:6}", "1:2:3"));
        assert!(expression("\\boxed{1:2:3}", "1:2:3"));
        // A wrapped operator-name word is that word.
        assert!(latex(
            "The answer is $\\boxed{\\operatorname{Navin}}$.",
            "$\\text{Navin}$"
        ));
        // Anchored LaTeX: the environment, not a number inside it.
        assert!(!expression("So the answer is $3\\sqrt{2}$.", "3"));
        // Percent after an environment is a percentage; the string fallback
        // still matches an identical spelling, never a normalized number.
        assert!(expression("The answer is $113$%.", "113"));
        assert!(!expression("The answer is $073$%.", "073"));
        // Several environments form one set.
        assert!(!latex("The candidates are $1$ and $2$.", "$2$"));
        // An equation gold is not an assignment unless its left side is symbols.
        assert!(!latex("\\boxed{5}", "$\\boxed{2x=5}$"));
        assert!(latex("\\boxed{5}", "$x=5$"));
        assert!(expression("\\boxed{2x=5}", "5"));
        // Matching assignments compare as relations.
        assert!(latex("The final answer is $\\boxed{x = 5}$", "$x=5$"));
        assert!(!latex("The final answer is $\\boxed{x = 5}$", "$y=5$"));
        // Certain parse failures move on; exact float arithmetic still matches.
        assert!(expression("The answer is 2(3)", "2"));
        assert!(expression("The answer is 2+3.", "5"));
        assert!(expression("\\boxed{42%}", "0.42"));
        // A bold final answer extracts `468**.`, which parse_expr rejects;
        // the plain number after it is the answer.
        assert!(expression("Thus the answer is **468**.", "468"));
        assert!(expression("Thus the answer is **033**.", "033"));
        // latex2sympy reads `e` as Euler's number, not an exponent.
        assert!(!expression("\\boxed{1e3}", "1000"));
        // latex2sympy reads `\div`, `\times`, `×`, and `÷` at the `*`/`/`
        // level, left to right; parse_expr reads none of them.
        assert!(expression("\\boxed{27\\div100}", "0.27"));
        assert!(expression("\\boxed{12÷\\sqrt[3]{8}}", "6.0"));
        assert!(expression("\\boxed{6 \\div 2 \\times 3}", "9"));
        assert!(!expression("\\boxed{6 \\div 2 \\times 3}", "1"));
        assert!(expression("\\boxed{2×3}", "6"));
        assert!(expression("$8÷4$", "2"));
        assert!(!expression("The answer is 8÷4", "2"));
        assert!(!expression("The answer is 2×3", "6"));
        assert!(latex("\\boxed{27\\div100}", "$\\frac{27}{100}$"));
        assert!(latex("\\boxed{2\\times 3}", "$6$"));
        assert!(!latex("\\boxed{\\divideontimes}", "$6$"));
    }

    /// The mathematically adjudicated classes.
    #[test]
    fn decides_adjudicated_classes_mathematically() {
        let expression =
            |response: &str, gold: &str| certainly_correct(response, gold, GoldTarget::Expression);
        let latex =
            |response: &str, gold: &str| certainly_correct(response, gold, GoldTarget::Latex);
        // Degenerate brackets: `[a,a]` is the set {a}, never the pair (a,a);
        // a half-open degenerate or reversed interval is empty.
        for (response, gold) in [
            ("\\boxed{[16,16]}", "$(16,16)$"),
            ("\\boxed{(12,12)}", "$[12,12]$"),
            ("So the value is \\([1,1]\\)", "$(1,1)$"),
            ("\\boxed{[16,16]}", "$\\{16,17\\}$"),
        ] {
            assert!(!latex(response, gold), "{response} vs {gold}");
        }
        for (response, gold) in [
            ("\\boxed{[16,16]}", "$16$"),
            ("\\boxed{[16,16]}", "$\\{16\\}$"),
            ("\\boxed{(16,16)}", "$(16,16)$"),
            ("\\boxed{[1,1)}", "$(1,1]$"),
            ("\\boxed{(2,1]}", "$[2,1)$"),
            ("\\boxed{[1,2]}", "$[1,2]$"),
        ] {
            assert!(latex(response, gold), "{response} vs {gold}");
        }
        // A set is not an interval or a tuple, whatever the oracle says.
        assert!(!latex("\\boxed{(1,2)}", "$\\{1,2\\}$"));
        assert!(!latex("\\boxed{\\{1,2\\}}", "$(1,2)$"));
        assert!(latex("\\boxed{\\{3,1,2\\}}", "$1,2,3$"));
        // Exactly equal values are equal: percent of a decimal, digit
        // grouping with decimals, decimal assignments, decimal fractions.
        assert!(latex("\\boxed{32.5\\%}", "$\\frac{13}{40}$"));
        assert!(latex("\\boxed{50.0\\%}", "$50\\%$"));
        assert!(latex("\\boxed{677,613.55}", "$677613.55$"));
        assert!(latex("\\boxed{x=6.0}", "$\\boxed{x=6}$"));
        assert!(latex("\\boxed{x=5.}", "$\\boxed{x=5}$"));
        assert!(latex("\\boxed{\\frac{1.5}{3}}", "$\\frac{1}{2}$"));
        assert!(latex("\\boxed{\\frac {1} {2}}", "$\\frac{1}{2}$"));
        assert!(latex("\\(16:4\\)", "$4$"));
        assert!(latex("\\boxed{−5}", "$-5$"));
        assert!(latex("\\boxed{2⋅3}", "$6$"));
        // A percent over a sum belongs to its last term only.
        assert!(!latex("\\boxed{2-1\\%}", "$\\frac{1}{100}$"));
        // Exact integers beyond i128.
        assert!(latex(
            "\\boxed{2^{127}}",
            "$170141183460469231731687303715884105728$"
        ));
        assert!(!latex(
            "\\boxed{2^{127}}",
            "$170141183460469231731687303715884105729$"
        ));
        assert!(latex(
            "\\boxed{34!}",
            "$295232799039604140847618609643520000000$"
        ));
        // Multifactorials: `3!!` = 3, `3!!^2` = 9, `n!!!` the triple factorial;
        // a baseline factorial after a superscript applies to the power.
        assert!(latex("\\boxed{3!!}", "$3$"));
        assert!(!latex("\\boxed{3!!}", "$720$"));
        assert!(latex("\\boxed{3!!^2}", "$9$"));
        assert!(latex("\\boxed{2!!!}", "$2$"));
        assert!(latex("\\boxed{7!!!}", "$28$"));
        assert!(latex("\\boxed{2^1!}", "$2$"));
        assert!(expression("\\boxed{3!!}", "3"));
        // Leading zeros keep their value; a lone parenthesized number is that
        // number.
        assert!(expression("Answer: 024 + 5", "29"));
        assert!(!expression("Answer: 024 + 5", "5"));
        assert!(expression("Answer: (012)", "12"));
        assert!(expression("Answer: (012) + 1", "13"));
        // A trailing decimal point is part of the number.
        assert!(latex("\\boxed{222.}", "$222$"));
        assert!(expression("\\boxed{204.}", "204"));
        // A square-bracket pair is not the parenthesized tuple.
        assert!(!latex("\\boxed{[3,2]}", "$(3,2)$"));
        assert!(latex("\\boxed{[3,2]}", "$[3,2]$"));
        // A ratio colon is division for two terms only, never a chain or a
        // clock time.
        for (response, gold) in [
            ("\\boxed{1:2:3}", "$\\frac{1}{6}$"),
            ("\\boxed{1:2:3}", "$2:3:4$"),
            ("\\boxed{6:3:2}", "$1$"),
            ("\\boxed{4:60}", "$2:30$"),
            ("\\boxed{8:7:3}", "$\\frac{8}{21}$"),
        ] {
            assert!(!latex(response, gold), "{response} vs {gold}");
        }
        assert!(!expression("\\boxed{6:3:2}", "1"));
        // Exact big-integer division and bounded powers of 1.
        assert!(latex(
            "\\boxed{2^{128}/2}",
            "$170141183460469231731687303715884105728$"
        ));
        assert!(latex(
            "\\boxed{\\frac{2^{200}}{2^{100}}}",
            "$1267650600228229401496703205376$"
        ));
        assert!(latex("\\boxed{1^{10^{30}}}", "$1$"));
        // A word answer in a text-style wrapper is that word.
        for (response, gold) in [
            ("\\boxed{\\text{yes}}", "$yes$"),
            ("\\boxed{\\mathrm{never}}", "$never$"),
            ("\\boxed{\\text{ odd }}", "$\\text{odd}$"),
            ("\\boxed{\\mathbf{odd}}", "$odd$"),
            ("\\boxed{false}", "$\\text{false}$"),
            ("The answer is $\\boxed{Evelyn}$.", "$\\text{Evelyn}$"),
            ("The answer is $\\boxed{\\text{ (C) }}$.", "$\\text{(C)}$"),
        ] {
            assert!(latex(response, gold), "{response} vs {gold}");
        }
        assert!(!latex("\\boxed{\\text{yes}}", "$no$"));
        assert!(!latex("\\boxed{\\text{(C)}}", "$\\text{(D)}$"));
    }
}
