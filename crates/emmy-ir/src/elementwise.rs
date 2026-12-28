//! What a statement knows of an elementwise operation: its name, whether its operands commute, its neutral element,
//! its value on literal operands, and, for a composite one, its definition
//! in primitive operations. The callable behind a name lives in Python (`ElementwiseImpl`); these properties are the
//! one source, which that module reads back through the extension's tables.

use std::collections::HashMap;
use std::fmt;

use crate::expr::Expression;
use crate::{Name, Result, closed_set};

/// How the affine form (`normalize::canonical::affine_terms`) reads an operation: as a term of a sum.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AffineRole {
    /// `a + b`: both operands with the scale.
    Sum,
    /// `a - b`: the second operand with the negated scale.
    Difference,
    /// `-a`: the operand with the negated scale.
    Negation,
    /// `a * b` with one literal operand: the other operand scaled by it.
    Scale,
    /// `a / b` with a literal divisor: the dividend scaled by its reciprocal.
    Quotient,
}

/// How an operation computes on host floats, for constant folding; `None` where it has no host form here (it stays
/// as written).
#[derive(Clone, Copy)]
pub enum Eval {
    None,
    Unary(fn(f32) -> f32),
    Binary(fn(f32, f32) -> f32),
    Ternary(fn(f32, f32, f32) -> f32),
}

/// Everything the compiler knows of a known operation, in one row of the table `OPS` indexes by `Operation`.
#[derive(Clone, Copy)]
pub struct OperationInfo {
    /// A binary combine where `op(a, b) == op(b, a)`.
    pub commutative: bool,
    /// A binary combine where `op(op(a, b), c) == op(a, op(b, c))`: the reassociable reduce combines.
    pub associative: bool,
    /// The reducer's neutral element; `seed` is what a kernel initializes with.
    pub neutral: Option<f64>,
    /// The operation has an integer meaning: over whole operands alone it computes at their integer type (the dtype
    /// promotion rule). A true division and the float functions have none.
    pub integer: bool,
    /// The copy alias: the one operation the alias reads of normalization (placement, the ties, the constant fold)
    /// read through. `positive` and `pad` also return their operand and are not aliases: marking them would move
    /// identities.
    pub copies: bool,
    /// The operation rounds its operand to a whole number, so over one it is its operand, at that type.
    pub rounds: bool,
    /// The operation chooses one of its operands (the max/min family) rather than accumulate a magnitude, so an
    /// accumulation over it may stay in the input dtype.
    pub selecting: bool,
    /// How the affine form reads it, when it is a term of a sum.
    pub affine: Option<AffineRole>,
    /// Its value on `f32` operands, as NumPy computes it for `np.float32` scalars (a NaN operand gives NaN, which
    /// no fold takes).
    pub eval: Eval,
    /// The infix spelling an expression gives it, and how tightly that binds (higher binds tighter).
    pub infix: Option<(&'static str, u8)>,
    /// A composite operation's definition over its operand `x`, in primitive operations: what one machine
    /// instruction or one math-library call computes. `None` for a primitive. Every code generator computes a
    /// composite as its definition says, in this order, so two generators give the same bits.
    pub definition: Option<&'static str>,
}

impl OperationInfo {
    const DEFAULT: OperationInfo = OperationInfo {
        commutative: false,
        associative: false,
        neutral: None,
        integer: false,
        copies: false,
        rounds: false,
        selecting: false,
        affine: None,
        eval: Eval::None,
        infix: None,
        definition: None,
    };
}

/// The finite stand-in a kernel initializes an unbounded neutral element with: kernels spell `-1e+30`, as two
/// recipe goldens' bodies do (the hardware goldens and the corpus seed no maximum). A bounded
/// neutral element is itself.
const SEED_BOUND: f64 = 1e30;

/// The known operations: one list declares each variant, its spelling and its properties, and generates the enum,
/// its `Display`/`FromStr` pair and the table. A property left out takes `OperationInfo::DEFAULT`'s value.
macro_rules! operations {
    ($( $Variant:ident = $text:literal { $( $field:ident : $value:expr ),* $(,)? }, )*) => {
        closed_set! {
            /// The operations the compiler knows a property of, by spelling; a spelling outside the set is an
            /// [`ElementwiseOp::Other`].
            pub enum Operation ("elementwise operation") { $( $Variant = $text, )* }
        }

        /// The properties of every known operation, in `Operation` order.
        pub static OPS: [OperationInfo; Operation::ALL.len()] = [
            $( OperationInfo { $( $field: $value, )* ..OperationInfo::DEFAULT }, )*
        ];
    };
}

// A `_fast` operation is the approximate form of the operation it is named after: the same function by a faster
// instruction with a documented error (`div.approx`, `rcp.approx`, `sqrt.approx`, `ex2.approx`, …). A kernel pass
// picks one under a precision knob, so the kernel body names every approximate instruction it runs. A host computes
// it as the exact operation, which is what `eval` says. There is no fast `rsqrt`: its only instruction is the
// approximate one.
operations! {
    Add = "add" { commutative: true, associative: true, neutral: Some(0.0), integer: true, affine: Some(AffineRole::Sum), eval: Eval::Binary(|a, b| a + b), infix: Some(("+", 5)) },
    Sum = "sum" { commutative: true, associative: true, neutral: Some(0.0) },
    Subtract = "subtract" { integer: true, affine: Some(AffineRole::Difference), eval: Eval::Binary(|a, b| a - b), infix: Some(("-", 5)) },
    Sub = "sub" {},
    Negative = "negative" { integer: true, affine: Some(AffineRole::Negation), eval: Eval::Unary(|x| -x) },
    Multiply = "multiply" { commutative: true, associative: true, neutral: Some(1.0), integer: true, affine: Some(AffineRole::Scale), eval: Eval::Binary(|a, b| a * b), infix: Some(("*", 6)) },
    Prod = "prod" { commutative: true, associative: true, neutral: Some(1.0) },
    Fma = "fma" {},
    Square = "square" { integer: true, eval: Eval::Unary(|x| x * x), definition: Some("x * x") },
    Abs = "abs" { integer: true, eval: Eval::Unary(f32::abs) },
    Absolute = "absolute" { integer: true, eval: Eval::Unary(f32::abs) },
    Fabs = "fabs" { eval: Eval::Unary(f32::abs) },
    Maximum = "maximum" { integer: true, commutative: true, associative: true, neutral: Some(f64::NEG_INFINITY), selecting: true, eval: Eval::Binary(|a, b| if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) }) },
    Minimum = "minimum" { integer: true, commutative: true, associative: true, neutral: Some(f64::INFINITY), selecting: true, eval: Eval::Binary(|a, b| if a.is_nan() || b.is_nan() { f32::NAN } else { a.min(b) }) },
    Amax = "amax" { commutative: true, associative: true, neutral: Some(f64::NEG_INFINITY), selecting: true },
    Fmax = "fmax" { eval: Eval::Binary(f32::max) },
    Fmin = "fmin" { eval: Eval::Binary(f32::min) },
    Sign = "sign" { eval: Eval::Unary(|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }) },
    Divide = "divide" { affine: Some(AffineRole::Quotient), eval: Eval::Binary(|a, b| a / b), infix: Some(("/", 6)) },
    DivideRnF32 = "divide_rn_f32" { eval: Eval::Binary(|a, b| a / b) },
    DivideFast = "divide_fast" { eval: Eval::Binary(|a, b| a / b) },
    TrueDivide = "true_divide" { eval: Eval::Binary(|a, b| a / b) },
    FloorDivide = "floor_divide" { integer: true, eval: Eval::Binary(|a, b| (a / b).floor()), infix: Some(("//", 6)) },
    TruncDivide = "trunc_divide" { integer: true, eval: Eval::Binary(|a, b| (a / b).trunc()) },
    Remainder = "remainder" { integer: true, eval: Eval::Binary(|a, b| a - (a / b).floor() * b), infix: Some(("%", 6)) },
    Fmod = "fmod" { integer: true, eval: Eval::Binary(|a, b| a % b) },
    Mod = "mod" { integer: true, eval: Eval::Binary(|a, b| a - (a / b).floor() * b) },
    Reciprocal = "reciprocal" { eval: Eval::Unary(|x| 1.0 / x), definition: Some("1.0 / x") },
    ReciprocalFast = "reciprocal_fast" { eval: Eval::Unary(|x| 1.0 / x) },
    Sqrt = "sqrt" { eval: Eval::Unary(f32::sqrt) },
    SqrtFast = "sqrt_fast" { eval: Eval::Unary(f32::sqrt) },
    Rsqrt = "rsqrt" { eval: Eval::Unary(|x| 1.0 / x.sqrt()) },
    Exp = "exp" { eval: Eval::Unary(f32::exp) },
    ExpFast = "exp_fast" { eval: Eval::Unary(f32::exp) },
    Exp2 = "exp2" { eval: Eval::Unary(f32::exp2) },
    Expm1 = "expm1" { eval: Eval::Unary(f32::exp_m1) },
    Log = "log" { eval: Eval::Unary(f32::ln) },
    LogFast = "log_fast" { eval: Eval::Unary(f32::ln) },
    Log2 = "log2" { eval: Eval::Unary(f32::log2) },
    Log10 = "log10" { eval: Eval::Unary(f32::log10) },
    Log1p = "log1p" { eval: Eval::Unary(f32::ln_1p) },
    Sin = "sin" { eval: Eval::Unary(f32::sin) },
    SinFast = "sin_fast" { eval: Eval::Unary(f32::sin) },
    Cos = "cos" { eval: Eval::Unary(f32::cos) },
    CosFast = "cos_fast" { eval: Eval::Unary(f32::cos) },
    Tan = "tan" { eval: Eval::Unary(f32::tan) },
    Tanh = "tanh" { eval: Eval::Unary(f32::tanh) },
    TanhFast = "tanh_fast" { eval: Eval::Unary(f32::tanh) },
    Sinh = "sinh" { eval: Eval::Unary(f32::sinh) },
    Cosh = "cosh" { eval: Eval::Unary(f32::cosh) },
    Arctan = "arctan" { eval: Eval::Unary(f32::atan) },
    Arcsin = "arcsin" { eval: Eval::Unary(f32::asin) },
    Arccos = "arccos" { eval: Eval::Unary(f32::acos) },
    Floor = "floor" { integer: true, rounds: true, eval: Eval::Unary(f32::floor) },
    Ceil = "ceil" { integer: true, rounds: true, eval: Eval::Unary(f32::ceil) },
    Trunc = "trunc" { integer: true, rounds: true, eval: Eval::Unary(f32::trunc) },
    Rint = "rint" { integer: true, rounds: true, eval: Eval::Unary(libm::rintf) },
    Round = "round" { integer: true, rounds: true, eval: Eval::Unary(libm::rintf) },
    Sigmoid = "sigmoid" { eval: Eval::Unary(|x| 1.0 / (1.0 + (-x).exp())), definition: Some("1.0 / (1.0 + exp(-x))") },
    SigmoidFast = "sigmoid_fast" { eval: Eval::Unary(|x| 1.0 / (1.0 + (-x).exp())), definition: Some("reciprocal_fast(1.0 + exp_fast(-x))") },
    Silu = "silu" { eval: Eval::Unary(|x| x / (1.0 + (-x).exp())) },
    // np.logaddexp(0, x) = max(0, x) + log1p(exp(-|x|))
    Softplus = "softplus" { eval: Eval::Unary(|x| x.max(0.0) + (-x.abs()).exp().ln_1p()) },
    Erf = "erf" { eval: Eval::Unary(libm::erff) },
    Gelu = "gelu" { eval: Eval::Unary(|x| 0.5 * x * (1.0 + libm::erff(x / 2f32.sqrt()))) },
    GeluTanh = "gelu_tanh" { eval: Eval::Unary(|x| 0.5 * x * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())) },
    Pow = "pow" { eval: Eval::Binary(f32::powf) },
    PowFast = "pow_fast" { eval: Eval::Binary(f32::powf) },
    Power = "power" { eval: Eval::Binary(f32::powf) },
    Relu = "relu" { integer: true, eval: Eval::Unary(|x| x.max(0.0)), definition: Some("maximum(0, x)") },
    Where = "where" { integer: true, eval: Eval::Ternary(|c, a, b| if c != 0.0 { a } else { b }) },
    Copy = "copy" { integer: true, copies: true, eval: Eval::Unary(|x| x) },
    Pad = "pad" { eval: Eval::Unary(|x| x) },
    Positive = "positive" { integer: true, eval: Eval::Unary(|x| x) },
    Bitcast = "bitcast" { eval: Eval::Unary(|x| x) },
    LeftShift = "left_shift" { integer: true, infix: Some(("<<", 4)) },
    RightShift = "right_shift" { integer: true, infix: Some((">>", 4)) },
    BitwiseAnd = "bitwise_and" { integer: true, infix: Some(("&", 4)) },
    BitwiseOr = "bitwise_or" { integer: true, infix: Some(("|", 4)) },
    BitwiseXor = "bitwise_xor" { integer: true, infix: Some(("^", 4)) },
    BitwiseNot = "bitwise_not" { integer: true },
    Less = "less" { infix: Some(("<", 4)) },
    Greater = "greater" { infix: Some((">", 4)) },
    LessEqual = "less_equal" { infix: Some(("<=", 4)) },
    GreaterEqual = "greater_equal" { infix: Some((">=", 4)) },
    Equal = "equal" { commutative: true, infix: Some(("==", 3)) },
    NotEqual = "not_equal" { commutative: true, infix: Some(("!=", 3)) },
    LogicalAnd = "logical_and" { commutative: true, associative: true, infix: Some(("&&", 2)) },
    LogicalOr = "logical_or" { commutative: true, associative: true, infix: Some(("||", 1)) },
    BitwiseCount = "bitwise_count" { integer: true },
}

/// Spellings that mean an operation the renderers know under another name, normalized at construction.
pub const ALIASES: [(&str, Operation); 4] = [
    ("__rshift__", Operation::RightShift),
    ("bitwise_right_shift", Operation::RightShift),
    ("max", Operation::Maximum),
    ("min", Operation::Minimum),
];

impl Operation {
    /// The infix spelling an expression gives this operation, when it has one (`+`, `<`, `&&`, …).
    pub fn infix(self) -> Option<&'static str> {
        self.info().infix.map(|(text, _)| text)
    }

    /// How tightly the infix binds: higher binds tighter; an operation with no infix binds like a call.
    pub fn precedence(self) -> u8 {
        self.info().infix.map_or(7, |(_, precedence)| precedence)
    }

    /// The one spelling a node gives this operation: its infix where it has one, else its name. A `Binary` node holds
    /// an operation with an infix and a `Call` never names one (the class check holds both), so a node's operation
    /// has one spelling.
    pub fn spelling(self) -> &'static str {
        self.infix().unwrap_or(self.text())
    }

    /// The comparison with its sides swapped (`a < b` is `b > a`), for an ordering comparison.
    pub fn mirror(self) -> Option<Operation> {
        Some(match self {
            Operation::Less => Operation::Greater,
            Operation::Greater => Operation::Less,
            Operation::LessEqual => Operation::GreaterEqual,
            Operation::GreaterEqual => Operation::LessEqual,
            _ => return None,
        })
    }

    /// The operation an infix spelling names.
    pub fn from_infix(text: &str) -> Option<Operation> {
        Operation::ALL
            .iter()
            .copied()
            .find(|op| op.infix() == Some(text))
    }

    /// Whether the operation compares its two operands: it yields a truth value, whatever they compute at.
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            Operation::Less
                | Operation::LessEqual
                | Operation::Greater
                | Operation::GreaterEqual
                | Operation::Equal
                | Operation::NotEqual
        )
    }

    pub fn is_division(self) -> bool {
        matches!(self, Operation::Divide | Operation::FloorDivide)
    }

    /// The floor operation that a quotient rounded toward zero, or its remainder, is where neither operand is negative.
    /// It is no floor operation otherwise, so no rule of one reads it ([`Operation::is_division`]).
    pub fn floored(self) -> Option<Operation> {
        match self {
            Operation::TruncDivide => Some(Operation::FloorDivide),
            Operation::Fmod => Some(Operation::Remainder),
            _ => None,
        }
    }

    /// The row of the table: every property in one place.
    pub fn info(self) -> &'static OperationInfo {
        &OPS[self as usize]
    }

    /// The neutral element as a kernel initializes it: the bounded stand-in of an unbounded one.
    pub fn seed(self) -> Option<f64> {
        self.info()
            .neutral
            .map(|neutral| neutral.clamp(-SEED_BOUND, SEED_BOUND))
    }

    /// A composite operation over `operand` as its definition in primitive operations; `None` for a primitive.
    pub fn definition(self, operand: &Expression) -> Result<Option<Expression>> {
        let Some(text) = self.info().definition else {
            return Ok(None);
        };
        let operand = HashMap::from([(Name::from("x"), operand.clone())]);
        Ok(Some(crate::expr::parse(text)?.substitute(&operand)))
    }

    /// The operation on whole numbers, as an index computes it: the one evaluator every reader folds whole literals
    /// by. A comparison gives 1 where it holds. `None` where it is no operation of whole numbers at these
    /// operands, and an error where the value passes 64 bits or a divisor is nought.
    pub fn on_whole(self, operands: &[i64]) -> Result<Option<i64>> {
        use Operation as O;
        let past = || crate::Error::Value("integer overflow".into());
        let folded = |of: fn(i64, i64) -> Option<i64>| {
            let (first, rest) = operands.split_first().expect("an operand");
            rest.iter()
                .try_fold(*first, |held, next| of(held, *next))
                .ok_or_else(past)
                .map(Some)
        };
        match (self, operands) {
            (O::Negative, [x]) => x.checked_neg().ok_or_else(past).map(Some),
            (O::Abs | O::Absolute, [x]) => x.checked_abs().ok_or_else(past).map(Some),
            (O::Square, [x]) => x.checked_mul(*x).ok_or_else(past).map(Some),
            (O::Maximum, [_, ..]) => folded(|a, b| Some(a.max(b))),
            (O::Minimum, [_, ..]) => folded(|a, b| Some(a.min(b))),
            (O::Add | O::Sum, [_, ..]) => folded(i64::checked_add),
            (O::Multiply | O::Prod, [_, ..]) => folded(i64::checked_mul),
            (O::TruncDivide | O::Fmod, [_, 0]) => Err(crate::Error::ZeroDivision),
            (O::TruncDivide, [x, y]) => x.checked_div(*y).ok_or_else(past).map(Some),
            (O::Fmod, [x, y]) => x.checked_rem(*y).ok_or_else(past).map(Some),
            (_, [x, y]) if self.infix().is_some() => {
                use crate::expr::{Num, apply_binop};
                Ok(match apply_binop(self, Num::Int(*x), Num::Int(*y))? {
                    Num::Int(value) => Some(value),
                    Num::Bool(holds) => Some(holds.into()),
                    Num::Float(_) => None,
                })
            }
            _ => Ok(None),
        }
    }

    /// The op's value on `f32` operands, as NumPy computes it for `np.float32` scalars; `None` for an op with no host
    /// form here (it stays as written), an arity that does not fit, or a result that is not finite.
    pub fn evaluate_f32(self, args: &[f32]) -> Option<f32> {
        let value = match (self.info().eval, args) {
            (Eval::Unary(f), [x]) => f(*x),
            (Eval::Binary(f), [a, b]) => f(*a, *b),
            (Eval::Ternary(f), [a, b, c]) => f(*a, *b, *c),
            _ => return None,
        };
        value.is_finite().then_some(value)
    }
}

/// An elementwise operation as a statement holds it: one the compiler knows by property, or any other spelling a
/// renderer knows. Built through [`ElementwiseOp::new`] or from an [`Operation`]: `Other` is for a spelling the enum lacks,
/// and an `Other` built by hand with a known spelling would never equal its `Known` twin.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ElementwiseOp {
    Known(Operation),
    Other(Name),
}

impl ElementwiseOp {
    pub fn new(name: &str) -> ElementwiseOp {
        let name = ALIASES
            .iter()
            .find(|(alias, _)| *alias == name)
            .map_or(name, |(_, canonical)| canonical.text());
        name.parse()
            .map_or_else(|_| ElementwiseOp::Other(name.into()), ElementwiseOp::Known)
    }

    pub fn name(&self) -> &str {
        match self {
            ElementwiseOp::Known(op) => op.text(),
            ElementwiseOp::Other(name) => name,
        }
    }

    pub fn known(&self) -> Option<Operation> {
        match self {
            ElementwiseOp::Known(op) => Some(*op),
            ElementwiseOp::Other(_) => None,
        }
    }

    /// The known operation's properties; `Other` has none.
    pub fn info(&self) -> Option<&'static OperationInfo> {
        self.known().map(Operation::info)
    }

    pub fn commutative(&self) -> bool {
        self.info().is_some_and(|info| info.commutative)
    }

    pub fn associative(&self) -> bool {
        self.info().is_some_and(|info| info.associative)
    }

    /// The reducer's neutral element.
    pub fn neutral(&self) -> Option<f64> {
        self.info().and_then(|info| info.neutral)
    }

    /// The neutral element as a kernel initializes it.
    pub fn seed(&self) -> Option<f64> {
        self.known().and_then(Operation::seed)
    }

    /// The operation returns its one operand unchanged.
    pub fn copies(&self) -> bool {
        self.info().is_some_and(|info| info.copies)
    }

    /// How the affine form reads the operation, when it is a term of a sum.
    pub fn affine(&self) -> Option<AffineRole> {
        self.info().and_then(|info| info.affine)
    }
}

impl From<Operation> for ElementwiseOp {
    fn from(op: Operation) -> ElementwiseOp {
        ElementwiseOp::Known(op)
    }
}

impl From<&str> for ElementwiseOp {
    fn from(name: &str) -> ElementwiseOp {
        ElementwiseOp::new(name)
    }
}

impl fmt::Display for ElementwiseOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_in_enum_order_and_spells_every_operation() {
        for op in Operation::ALL {
            assert_eq!(op.text().parse::<Operation>().unwrap(), *op);
        }
        assert!(Operation::Copy.info().copies && !Operation::Positive.info().copies);
        assert!(Operation::Maximum.info().selecting && !Operation::Add.info().selecting);
        assert_eq!(Operation::Maximum.evaluate_f32(&[1.0, f32::NAN]), None);
        let texts: Vec<&str> = Operation::ALL.iter().map(|op| op.text()).collect();
        assert_eq!(
            texts,
            [
                "add",
                "sum",
                "subtract",
                "sub",
                "negative",
                "multiply",
                "prod",
                "fma",
                "square",
                "abs",
                "absolute",
                "fabs",
                "maximum",
                "minimum",
                "amax",
                "fmax",
                "fmin",
                "sign",
                "divide",
                "divide_rn_f32",
                "divide_fast",
                "true_divide",
                "floor_divide",
                "trunc_divide",
                "remainder",
                "fmod",
                "mod",
                "reciprocal",
                "reciprocal_fast",
                "sqrt",
                "sqrt_fast",
                "rsqrt",
                "exp",
                "exp_fast",
                "exp2",
                "expm1",
                "log",
                "log_fast",
                "log2",
                "log10",
                "log1p",
                "sin",
                "sin_fast",
                "cos",
                "cos_fast",
                "tan",
                "tanh",
                "tanh_fast",
                "sinh",
                "cosh",
                "arctan",
                "arcsin",
                "arccos",
                "floor",
                "ceil",
                "trunc",
                "rint",
                "round",
                "sigmoid",
                "sigmoid_fast",
                "silu",
                "softplus",
                "erf",
                "gelu",
                "gelu_tanh",
                "pow",
                "pow_fast",
                "power",
                "relu",
                "where",
                "copy",
                "pad",
                "positive",
                "bitcast",
                "left_shift",
                "right_shift",
                "bitwise_and",
                "bitwise_or",
                "bitwise_xor",
                "bitwise_not",
                "less",
                "greater",
                "less_equal",
                "greater_equal",
                "equal",
                "not_equal",
                "logical_and",
                "logical_or",
                "bitwise_count",
            ]
        );
        assert_eq!(Operation::Maximum.info().neutral, Some(f64::NEG_INFINITY));
        assert_eq!(Operation::Maximum.seed(), Some(-1e30));
        assert_eq!(Operation::Minimum.seed(), Some(1e30));
        assert_eq!(Operation::Add.seed(), Some(0.0));
        assert_eq!(Operation::Add.evaluate_f32(&[1.5, 2.0]), Some(3.5));
        assert_eq!(Operation::Add.evaluate_f32(&[1.5]), None);
        assert_eq!(Operation::Where.evaluate_f32(&[0.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(
            ElementwiseOp::new("__rshift__"),
            ElementwiseOp::Known(Operation::RightShift)
        );
        assert!(ElementwiseOp::new("unknown_op").info().is_none());
    }

    /// A definition holds primitive operations only, and computes what the operation's host form computes.
    #[test]
    fn a_composite_is_defined_by_primitives_and_computes_the_same() {
        /// `expression` over float literals, each operation on `f32`.
        fn value(expression: &Expression) -> f32 {
            match expression.operation() {
                Some((op, operands)) => {
                    let operands: Vec<f32> = operands.iter().map(value).collect();
                    op.evaluate_f32(&operands).unwrap()
                }
                None => expression.literal_value().unwrap().as_f64() as f32,
            }
        }
        let composites: Vec<Operation> = Operation::ALL
            .iter()
            .copied()
            .filter(|op| op.info().definition.is_some())
            .collect();
        assert_eq!(
            composites,
            [
                Operation::Square,
                Operation::Reciprocal,
                Operation::Sigmoid,
                Operation::SigmoidFast,
                Operation::Relu
            ]
        );
        for op in composites {
            for sample in [-3.5f32, -0.25, 0.5, 7.0] {
                let operand = Expression::float(f64::from(sample));
                let definition = op.definition(&operand).unwrap().unwrap();
                for node in definition.subterms() {
                    if let Some((inner, _)) = node.operation() {
                        assert!(inner.info().definition.is_none(), "{op}: {inner}");
                    }
                }
                assert_eq!(
                    value(&definition),
                    op.evaluate_f32(&[sample]).unwrap(),
                    "{op}({sample})"
                );
            }
        }
        assert_eq!(
            Operation::Exp.definition(&Expression::var("v")).unwrap(),
            None
        );
        assert_eq!(
            Operation::Sigmoid
                .definition(&Expression::var("v"))
                .unwrap()
                .unwrap()
                .text(),
            "1.0 / (1.0 + exp(-v))"
        );
    }
}
