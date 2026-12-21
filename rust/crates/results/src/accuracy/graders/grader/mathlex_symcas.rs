// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone symbolic-equivalence prototype: mathlex LaTeX parsing plus symcas
//! exact symbolic algebra.
//!
//! This module is an experimental prototype behind the non-default
//! `prototype-mathlex-symcas` feature. It is not wired into any production
//! grader, evaluator, or dispatch path: the only caller is the
//! `mathlex_symcas_probe` example, which replays the pinned Python
//! math-grader oracle corpora (oracle revision
//! `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) and reports supported,
//! unsupported, and disagreement classes.
//!
//! The seam under test is the equivalence step only: inputs are normalized
//! with the same [`super::math::strip_math_string`] the native math grader
//! applies, decimal literals are rewritten to exact rationals in the text
//! (mathlex stores floats as f64, which collides distinct decimals), and the
//! result is parsed by mathlex (LaTeX first, plain text as fallback) under a
//! lexical length/nesting bound (the parser is recursive descent and a
//! hostile nest aborts the process before `catch_unwind` can fire), then
//! converted onto a fresh symcas [`Context`]. Equivalence is decided by exact
//! canonical channels; the 1e-4 decimal tolerance is measured on exact
//! rational values, and a separately labeled inexact float channel exists
//! only for input with no decimal literals.

use mathlex::ast::{BinaryOp, ExprKind, Expression, MathConstant, UnaryOp};
use symcas::{Context, Expr};

/// mathlex crate revision under evaluation (crates.io release).
pub const MATHLEX_VERSION: &str = "0.4.2";
/// symcas crate revision under evaluation (crates.io release).
pub const SYMCAS_VERSION: &str = "0.1.1";

/// Conversion recursion bound: model-authored text is hostile input, so the
/// AST walk is depth-capped rather than trusted to be shallow.
const MAX_CONVERT_DEPTH: usize = 128;
/// Arena growth bound per comparison; symcas canonicalization of an adversarial
/// expression must not expand without limit.
const MAX_ARENA_NODES: usize = 200_000;
/// Factorials are computed exactly by repeated multiplication; above this
/// operand the cost is not bounded tightly enough for a grading path.
const MAX_FACTORIAL_OPERAND: u64 = 1000;
/// Pre-parser input bound: mathlex's recursive-descent parser is not
/// depth-safe (a deeply nested input aborts the process with a stack
/// overflow, which `catch_unwind` cannot contain), so length and lexical
/// bracket nesting are bounded before any parse call.
const MAX_INPUT_BYTES: usize = 4096;
const MAX_INPUT_NESTING: usize = 64;

/// The prototype's per-case outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrototypeVerdict {
    /// Both sides parse, convert, and are proven equal; the string names the
    /// exact channel that proved it.
    Equivalent(&'static str),
    /// Both sides parse and convert, but no exact channel proves equality.
    NotEquivalent,
    /// The prototype cannot handle the input; the string names the failure
    /// class (parse error, unsupported AST variant, bound exceeded).
    Unsupported(String),
    /// Either crate panicked on the input (caught; recorded, never propagated).
    Panic,
}

impl PrototypeVerdict {
    /// Whether the prototype proved the two sides equal.
    #[cfg(any(test, feature = "test-util"))]
    pub fn is_equivalent(&self) -> bool {
        matches!(self, Self::Equivalent(_))
    }
}

/// Compares two already-extracted answer strings under the prototype engine.
///
/// Normalization mirrors the native math grader (`strip_math_string` on both
/// sides); an empty normalization is reported as unsupported rather than
/// scored, matching the recorded stdlib decision that empty never proves
/// equality here. All panics from either dependency are caught and classified.
pub fn symbolic_equivalent(prediction: &str, reference: &str) -> PrototypeVerdict {
    let prediction = super::math::strip_math_string(prediction);
    let reference = super::math::strip_math_string(reference);
    if prediction.is_empty() || reference.is_empty() {
        return PrototypeVerdict::Unsupported("empty-after-strip".to_string());
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        symbolic_equivalent_inner(&prediction, &reference)
    }))
    .unwrap_or(PrototypeVerdict::Panic)
}

fn symbolic_equivalent_inner(prediction: &str, reference: &str) -> PrototypeVerdict {
    // Decimal literals are rewritten to exact rationals in the text BEFORE
    // parsing: mathlex stores floats as f64, which already collides distinct
    // decimals (9007199254740992.1 vs .2 round to the same f64). The flag
    // gates the tolerance channel so f64 is never consulted for
    // decimal-bearing input.
    let (prediction_text, prediction_decimals) = match rewrite_decimal_literals(prediction) {
        Ok(pair) => pair,
        Err(reason) => return PrototypeVerdict::Unsupported(format!("prediction-{reason}")),
    };
    let (reference_text, reference_decimals) = match rewrite_decimal_literals(reference) {
        Ok(pair) => pair,
        Err(reason) => return PrototypeVerdict::Unsupported(format!("reference-{reason}")),
    };
    let has_decimal = prediction_decimals || reference_decimals;
    let prediction_ast = match parse_either(&prediction_text) {
        Ok(ast) => ast,
        Err(reason) => return PrototypeVerdict::Unsupported(format!("prediction-{reason}")),
    };
    let reference_ast = match parse_either(&reference_text) {
        Ok(ast) => ast,
        Err(reason) => return PrototypeVerdict::Unsupported(format!("reference-{reason}")),
    };
    let ctx = Context::new();
    let left = match convert(&ctx, &prediction_ast, 0) {
        Ok(expr) => expr,
        Err(reason) => return PrototypeVerdict::Unsupported(format!("prediction-{reason}")),
    };
    let right = match convert(&ctx, &reference_ast, 0) {
        Ok(expr) => expr,
        Err(reason) => return PrototypeVerdict::Unsupported(format!("reference-{reason}")),
    };
    prove_equal(&ctx, &left, &right, has_decimal)
}

/// mathlex exposes separate LaTeX and plain-text grammars; corpus answers mix
/// both, so try LaTeX first and fall back to the plain grammar.
fn parse_either(text: &str) -> Result<Expression, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err("input-bounds:bytes".to_string());
    }
    let mut depth = 0usize;
    for c in text.chars() {
        match c {
            '(' | '{' | '[' => {
                depth += 1;
                if depth > MAX_INPUT_NESTING {
                    return Err("input-bounds:nesting".to_string());
                }
            }
            ')' | '}' | ']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    if let Ok(ast) = mathlex::parse_latex(text) {
        return Ok(ast);
    }
    mathlex::parse(text).map_err(|error| format!("parse: {error}"))
}

/// Rewrites every decimal literal to an exact rational in parentheses
/// (`0.5` -> `(1/2)`), preserving the value mathlex would otherwise round to
/// f64. Returns the rewritten text and whether any literal was rewritten.
/// Scientific notation and ambiguous multi-dot runs abstain instead of
/// guessing.
fn rewrite_decimal_literals(text: &str) -> Result<(String, bool), String> {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    let mut any = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let digit_run_start =
            c.is_ascii_digit() && (i == 0 || !chars[i - 1].is_ascii_digit() && chars[i - 1] != '.');
        let dot_start = c == '.'
            && i + 1 < chars.len()
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_digit() && chars[i - 1] != '.');
        if digit_run_start || dot_start {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            let int_digits: String = chars[i..j].iter().collect();
            if j < chars.len()
                && chars[j] == '.'
                && j + 1 < chars.len()
                && chars[j + 1].is_ascii_digit()
            {
                let mut k = j + 1;
                while k < chars.len() && chars[k].is_ascii_digit() {
                    k += 1;
                }
                if k < chars.len() && chars[k] == '.' {
                    return Err("ambiguous-decimal".to_string());
                }
                let frac_digits: String = chars[j + 1..k].iter().collect();
                let scientific = k < chars.len()
                    && matches!(chars[k], 'e' | 'E')
                    && k + 1 < chars.len()
                    && (chars[k + 1].is_ascii_digit()
                        || (matches!(chars[k + 1], '+' | '-')
                            && k + 2 < chars.len()
                            && chars[k + 2].is_ascii_digit()));
                if scientific {
                    return Err("scientific-literal".to_string());
                }
                let numerator = format!("{int_digits}{frac_digits}");
                let denominator = format!("1{}", "0".repeat(frac_digits.len()));
                output.push_str(&format!("({numerator}/{denominator})"));
                any = true;
                i = k;
                continue;
            }
            // Plain digit run (or a dot-prefixed fraction with empty integer
            // part handled above); copy verbatim.
            output.push_str(&int_digits);
            i = j;
            continue;
        }
        output.push(c);
        i += 1;
    }
    Ok((output, any))
}

/// Exact equality channels, cheapest first. Each stage re-checks the arena
/// bound so a blow-up in `expand`/`simplify` is classified, not absorbed.
/// `has_decimal` records that a decimal literal was present in the input:
/// those inputs get the math grader's 1e-4 tolerance measured on EXACT
/// rational values (never f64), and the inexact float channel is closed to
/// them entirely.
fn prove_equal(ctx: &Context, left: &Expr, right: &Expr, has_decimal: bool) -> PrototypeVerdict {
    let zero = || ctx.int(0);
    if ctx.eq_expr(left, right) {
        return PrototypeVerdict::Equivalent("canonical-eq");
    }
    if arena_exceeded(ctx) {
        return PrototypeVerdict::Unsupported("arena-cap".to_string());
    }
    let difference = left - right;
    if ctx.eq_expr(&ctx.simplify(&difference), &zero()) {
        return PrototypeVerdict::Equivalent("simplify-difference");
    }
    if arena_exceeded(ctx) {
        return PrototypeVerdict::Unsupported("arena-cap".to_string());
    }
    if ctx.eq_expr(&ctx.expand(left), &ctx.expand(right)) {
        return PrototypeVerdict::Equivalent("expand-eq");
    }
    if arena_exceeded(ctx) {
        return PrototypeVerdict::Unsupported("arena-cap".to_string());
    }
    if ctx.eq_expr(&ctx.cancel(&difference), &zero()) {
        return PrototypeVerdict::Equivalent("cancel-difference");
    }
    if arena_exceeded(ctx) {
        return PrototypeVerdict::Unsupported("arena-cap".to_string());
    }
    // Closed rational expressions compare exactly; symcas returns `None` when
    // a float literal or unbound symbol is involved. With a decimal literal
    // present, the 1e-4 absolute tolerance is measured on the exact values.
    if let (Some(left), Some(right)) = (ctx.eval_rational(left, &[]), ctx.eval_rational(right, &[]))
    {
        if left == right {
            return PrototypeVerdict::Equivalent("rational-eval");
        }
        if has_decimal {
            let tolerance = symcas::Rational::from_ints(
                &symcas::Integer::from_i64(1),
                &symcas::Integer::from_i64(10_000),
            );
            if let Some(tolerance) = tolerance {
                let distance = left.sub(&right).abs();
                if distance <= tolerance {
                    return PrototypeVerdict::Equivalent("decimal-tolerance-exact");
                }
            }
        }
    }
    // Inexact channel: both sides closed under f64 and within the math
    // grader's 1e-4 absolute tolerance. Reported under its own label; it is
    // not exact symbolic proof. Never consulted for decimal-bearing input,
    // where f64 rounding can collide distinct decimals.
    if !has_decimal
        && let (Some(left), Some(right)) = (ctx.eval_float(left, &[]), ctx.eval_float(right, &[]))
        && left.is_finite()
        && right.is_finite()
        && (left - right).abs() <= 1e-4
    {
        return PrototypeVerdict::Equivalent("float-eval-inexact");
    }
    PrototypeVerdict::NotEquivalent
}

fn arena_exceeded(ctx: &Context) -> bool {
    ctx.node_count() > MAX_ARENA_NODES
}

/// A symbol or function-head name acceptable to symcas (`validate_name`
/// panics on anything else; reject instead of panicking on model text).
fn valid_symcas_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Converts a mathlex AST onto the symcas context. Every unsupported variant
/// is a named class, never a silent wrong value.
fn convert(ctx: &Context, expression: &Expression, depth: usize) -> Result<Expr, String> {
    if depth > MAX_CONVERT_DEPTH {
        return Err("depth-cap".to_string());
    }
    let recur = |expr: &Expression| convert(ctx, expr, depth + 1);
    match &expression.kind {
        ExprKind::Integer(value) => Ok(ctx.int(*value)),
        ExprKind::Float(_) => {
            // mathlex stores float literals as f64, so the exact decimal text
            // is already lost at this point. Decimal-bearing input is
            // rewritten to exact rationals before parsing; a Float node that
            // survives here is an unrepresentable literal (e.g. scientific
            // notation or overflow) and abstains rather than comparing
            // rounded values.
            Err("float-literal".to_string())
        }
        ExprKind::Rational {
            numerator,
            denominator,
        } => Ok(recur(numerator)? / recur(denominator)?),
        ExprKind::Variable(name) => {
            if valid_symcas_name(name) {
                Ok(ctx.sym(name))
            } else {
                Err(format!("variable-name:{name:?}"))
            }
        }
        ExprKind::Constant(constant) => match constant {
            // Opaque symbols: exact structural equality still works, and
            // treating them as free symbols never proves two distinct values
            // equal. Numeric knowledge about pi/e is out of prototype scope.
            MathConstant::Pi => Ok(ctx.sym("pi")),
            MathConstant::E => Ok(ctx.sym("e")),
            MathConstant::I => Ok(ctx.sym("i")),
            other => Err(format!("constant:{other:?}")),
        },
        ExprKind::Binary { op, left, right } => {
            let left = recur(left)?;
            let right = recur(right)?;
            match op {
                BinaryOp::Add => Ok(left + right),
                BinaryOp::Sub => Ok(left - right),
                BinaryOp::Mul => Ok(left * right),
                BinaryOp::Div => Ok(left / right),
                BinaryOp::Pow => Ok(left.pow(right)),
                other => Err(format!("binary-op:{other:?}")),
            }
        }
        ExprKind::Unary { op, operand } => match op {
            UnaryOp::Neg => Ok(-recur(operand)?),
            UnaryOp::Pos => recur(operand),
            UnaryOp::Factorial => {
                // `n!!` parses as a nested factorial; the oracle reads it as
                // the double factorial, which repeated single factorials do
                // not equal. Refuse rather than miscredit.
                if matches!(
                    operand.kind,
                    ExprKind::Unary {
                        op: UnaryOp::Factorial,
                        ..
                    }
                ) {
                    return Err("multifactorial".to_string());
                }
                factorial(ctx, &recur(operand)?)
            }
            other => Err(format!("unary-op:{other:?}")),
        },
        ExprKind::Function { name, args } => convert_function(ctx, name, args, depth),
        // An equation compares as `lhs - rhs`, mirroring the native grader's
        // two-equation branch in `math_equal`.
        ExprKind::Equation { left, right } => Ok(recur(left)? - recur(right)?),
        other => Err(format!("ast-variant:{}", variant_name(other))),
    }
}

fn convert_function(
    ctx: &Context,
    name: &str,
    args: &[Expression],
    depth: usize,
) -> Result<Expr, String> {
    if name == "sqrt" && args.len() == 1 {
        let operand = convert(ctx, &args[0], depth + 1)?;
        let half = ctx
            .rational(1, 2)
            .ok_or_else(|| "rational-constructor".to_string())?;
        return Ok(operand.pow(half));
    }
    if !valid_symcas_name(name) {
        return Err(format!("function-name:{name:?}"));
    }
    let mut converted = Vec::with_capacity(args.len());
    for arg in args {
        converted.push(convert(ctx, arg, depth + 1)?);
    }
    Ok(ctx.call(name, &converted))
}

/// Exact factorial by repeated context multiplication, bounded to non-negative
/// integral operands up to [`MAX_FACTORIAL_OPERAND`]. Integrality and bounds
/// are decided on the exact rational value, never through f64: a nonintegral
/// operand such as 1.0000000000000001 rounds to 1.0 in f64 but is not an
/// integer, and must abstain rather than be credited.
fn factorial(ctx: &Context, operand: &Expr) -> Result<Expr, String> {
    let Some(value) = ctx.eval_rational(operand, &[]) else {
        return Err("factorial-operand".to_string());
    };
    if !value.den().is_one() || value.is_negative() {
        return Err("factorial-operand".to_string());
    }
    let Some(n) = value.num().to_u64() else {
        return Err("factorial-operand".to_string());
    };
    if n > MAX_FACTORIAL_OPERAND {
        return Err("factorial-operand".to_string());
    }
    let mut product = ctx.int(1);
    let mut factor = 2u64;
    while factor <= n {
        product = ctx.mul(&[product, ctx.int(factor as i64)]);
        if arena_exceeded(ctx) {
            return Err("arena-cap".to_string());
        }
        factor += 1;
    }
    Ok(product)
}

/// Stable label for an unsupported-variant class, without leaking input text.
fn variant_name(kind: &ExprKind) -> &'static str {
    match kind {
        ExprKind::Complex { .. } => "complex",
        ExprKind::Quaternion { .. } => "quaternion",
        ExprKind::Derivative { .. } => "derivative",
        ExprKind::PartialDerivative { .. } => "partial-derivative",
        ExprKind::Integral { .. } => "integral",
        ExprKind::MultipleIntegral { .. } => "multiple-integral",
        ExprKind::ClosedIntegral { .. } => "closed-integral",
        ExprKind::Limit { .. } => "limit",
        ExprKind::Sum { .. } => "sum",
        ExprKind::Product { .. } => "product",
        ExprKind::Vector(_) => "vector",
        ExprKind::Matrix(_) => "matrix",
        ExprKind::Inequality { .. } => "inequality",
        ExprKind::ForAll { .. } => "forall",
        ExprKind::Exists { .. } => "exists",
        ExprKind::Logical { .. } => "logical",
        ExprKind::MarkedVector { .. } => "marked-vector",
        ExprKind::DotProduct { .. } => "dot-product",
        ExprKind::CrossProduct { .. } => "cross-product",
        ExprKind::OuterProduct { .. } => "outer-product",
        ExprKind::Gradient { .. } => "gradient",
        ExprKind::Divergence { .. } => "divergence",
        ExprKind::Curl { .. } => "curl",
        ExprKind::Laplacian { .. } => "laplacian",
        ExprKind::Nabla => "nabla",
        ExprKind::Determinant { .. } => "determinant",
        ExprKind::Trace { .. } => "trace",
        ExprKind::Rank { .. } => "rank",
        ExprKind::ConjugateTranspose { .. } => "conjugate-transpose",
        ExprKind::MatrixInverse { .. } => "matrix-inverse",
        ExprKind::NumberSetExpr(_) => "number-set",
        ExprKind::SetOperation { .. } => "set-operation",
        ExprKind::SetRelationExpr { .. } => "set-relation",
        ExprKind::SetBuilder { .. } => "set-builder",
        ExprKind::EmptySet => "empty-set",
        ExprKind::PowerSet { .. } => "power-set",
        ExprKind::Tensor { .. } => "tensor",
        ExprKind::KroneckerDelta { .. } => "kronecker-delta",
        ExprKind::LeviCivita { .. } => "levi-civita",
        ExprKind::FunctionSignature { .. } => "function-signature",
        ExprKind::Composition { .. } => "composition",
        ExprKind::Differential { .. } => "differential",
        ExprKind::WedgeProduct { .. } => "wedge-product",
        ExprKind::Relation { .. } => "relation",
        // `convert` handles every other variant before it labels an
        // unsupported one; a label is still truthful if that ever changes.
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn equivalent(prediction: &str, reference: &str) -> bool {
        symbolic_equivalent(prediction, reference).is_equivalent()
    }

    #[test]
    fn proves_the_native_abstention_classes() {
        // These are the documented CAS residuals of the bounded native model
        // (`math.rs` tests); the prototype exists to measure exactly these.
        assert_eq!(
            symbolic_equivalent("(x+1)^2", "x^2+2x+1"),
            PrototypeVerdict::Equivalent("expand-eq")
        );
        assert_eq!(
            symbolic_equivalent("x+x", "2x"),
            PrototypeVerdict::Equivalent("canonical-eq")
        );
        assert!(equivalent("2(x+1)", "2x+2"));
        assert!(equivalent("\\frac{1}{2}", "0.5"));
        assert!(equivalent("\\sqrt{4}", "2"));
    }

    #[test]
    fn does_not_prove_distinct_values_equal() {
        assert_eq!(
            symbolic_equivalent("24", "25"),
            PrototypeVerdict::NotEquivalent
        );
        assert_eq!(
            symbolic_equivalent("x^2", "x^3"),
            PrototypeVerdict::NotEquivalent
        );
        assert!(!equivalent("x=1", "2x=3"));
    }

    #[test]
    fn classifies_unsupported_and_multifactorial() {
        // Double factorial must not be read as a nested single factorial.
        assert_eq!(
            symbolic_equivalent("3!!", "720"),
            PrototypeVerdict::Unsupported("prediction-multifactorial".to_string())
        );
        // Integrals are outside the converter's exact vocabulary.
        assert!(matches!(
            symbolic_equivalent("\\int_0^1 x dx", "\\frac{1}{2}"),
            PrototypeVerdict::Unsupported(_)
        ));
        // Empty normalization is classified, never scored.
        assert!(matches!(
            symbolic_equivalent("", "42"),
            PrototypeVerdict::Unsupported(_)
        ));
    }

    #[test]
    fn decimals_compare_exactly_never_through_f64() {
        // Distinct decimals that collide in f64 must NOT prove equal
        // (2^53 + 0.1 and 2^53 + 0.2 round to the same f64).
        assert_eq!(
            symbolic_equivalent("9007199254740992.1", "9007199254740992.2"),
            PrototypeVerdict::NotEquivalent
        );
        // The 1e-4 tolerance applies to decimal spellings, measured on exact
        // rational values (difference 1e-5 here), never after f64 rounding.
        assert_eq!(
            symbolic_equivalent("1.00001", "1"),
            PrototypeVerdict::Equivalent("decimal-tolerance-exact")
        );
        // A decimal whose scaled integer exceeds mathlex's i64 literal range
        // abstains rather than rounding through f64 (91346404156164541.00001
        // scales to 9134640415616454100001 > i64::MAX).
        assert!(matches!(
            symbolic_equivalent("91346404156164541.00001", "91346404156164541"),
            PrototypeVerdict::Unsupported(_)
        ));
        assert_eq!(
            symbolic_equivalent("0.3333", "\\frac{1}{3}"),
            PrototypeVerdict::Equivalent("decimal-tolerance-exact")
        );
        assert_eq!(
            symbolic_equivalent("0.333", "\\frac{1}{3}"),
            PrototypeVerdict::NotEquivalent
        );
        // An exact decimal value equals its exact fraction spelling.
        assert!(equivalent("\\frac{1}{2}", "0.5"));
        // Factorial of a genuinely nonintegral exact operand abstains; f64
        // rounding of the operand must not smuggle it to an integer.
        assert!(matches!(
            symbolic_equivalent("1.0000000000000001!", "1"),
            PrototypeVerdict::Unsupported(_)
        ));
        assert!(matches!(
            symbolic_equivalent("(10000000000000001/10000000000000000)!", "1"),
            PrototypeVerdict::Unsupported(_)
        ));
        assert_eq!(
            symbolic_equivalent("4!", "24"),
            PrototypeVerdict::Equivalent("canonical-eq")
        );
    }

    #[test]
    fn pre_parser_bounds_reject_hostile_nesting_without_crashing() {
        // mathlex's recursive-descent parser overflows the stack on deeply
        // nested input; the lexical bound must reject before any parse call.
        let deep = format!("{}1{}", "(".repeat(100), ")".repeat(100));
        assert_eq!(
            symbolic_equivalent(&deep, "1"),
            PrototypeVerdict::Unsupported("prediction-input-bounds:nesting".to_string())
        );
        let long = format!("{}1{}", "(".repeat(5000), ")".repeat(5000));
        assert_eq!(
            symbolic_equivalent(&long, "1"),
            PrototypeVerdict::Unsupported("prediction-input-bounds:bytes".to_string())
        );
    }
}
