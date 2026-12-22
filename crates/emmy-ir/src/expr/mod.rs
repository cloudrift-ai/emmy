//! Expressions: the coordinate and predicate sublanguage every IR layer indexes and guards with.
//!
//! An expression is a shared, immutable tree ([`Expression`] is an `Arc`). Its text is its one form: on the wire,
//! in every listing and as its structural identity ([`Expression::text`] and [`parse`] are exact inverses). The
//! simplifier ([`Expression::simplify`]) folds literals, drops algebraic identities and decides static comparisons
//! under the ranges a [`SimplifyCtx`] carries; the affine form ([`affine_form`]) reads an index as anchor plus
//! integer coefficients.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use crate::closed_set;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::{Error, Name, Result};

// --- numbers --------------------------------------------------------------------------------------

/// The value a literal holds, as Python holds it: an int, a float or a bool. Two numbers are equal when their values
/// are (`2 == 2.0 == True + True`), as in Python.
#[derive(Clone, Copy, Debug)]
pub enum Num {
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Num {
    pub fn as_f64(self) -> f64 {
        match self {
            Num::Int(v) => v as f64,
            Num::Float(v) => v,
            Num::Bool(v) => v as i64 as f64,
        }
    }

    /// Python's `int(value)`: a float truncates toward zero.
    pub fn as_int(self) -> Result<i64> {
        match self {
            Num::Int(v) => Ok(v),
            Num::Bool(v) => Ok(v as i64),
            Num::Float(v) if v.is_finite() => Ok(v.trunc() as i64),
            Num::Float(v) => Err(Error::Value(format!("cannot convert float {v} to integer"))),
        }
    }

    /// Python's `isinstance(value, int)`: an int or a bool.
    pub fn is_integral(self) -> bool {
        !matches!(self, Num::Float(_))
    }

    /// An int that is no bool: what gives a literal a range.
    pub fn int(self) -> Option<i64> {
        match self {
            Num::Int(v) => Some(v),
            _ => None,
        }
    }

    pub fn truthy(self) -> bool {
        self.as_f64() != 0.0
    }
}

impl PartialEq for Num {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Num::Int(a), Num::Int(b)) => a == b,
            (Num::Float(a), Num::Float(b)) => same_f64(*a, *b),
            (Num::Bool(a), Num::Bool(b)) => a == b,
            _ => same_f64(self.as_f64(), other.as_f64()),
        }
    }
}

/// Float equality that is an equivalence, as `Hash` needs: `0.0 == -0.0` as Python has it, and every NaN alike.
pub fn same_f64(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

impl Eq for Num {}

impl Hash for Num {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_f64(self.as_f64(), state);
    }
}

/// Hash a float the way its equality compares: `0.0` and `-0.0` alike, every NaN alike.
pub fn hash_f64<H: Hasher>(value: f64, state: &mut H) {
    let value = if value == 0.0 { 0.0 } else { value };
    if value.is_nan() {
        u64::MAX.hash(state)
    } else {
        value.to_bits().hash(state)
    }
}

/// Python's `repr(float)`: the shortest digits that read back, positional for exponents in `-4..16`, else `d.de±XX`.
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value < 0.0 {
            "-inf".into()
        } else {
            "inf".into()
        };
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let sci = format!("{value:e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let point = exponent as usize + 1;
            if digits.len() <= point {
                out.push_str(&digits);
                out.extend(std::iter::repeat_n('0', point - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..point]);
                out.push('.');
                out.push_str(&digits[point..]);
            }
        } else {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', (-exponent - 1) as usize));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(
            out,
            "e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    out
}

// --- operators ------------------------------------------------------------------------------------

/// Python's `apply_binop` over two evaluated numbers: integer floor division for `/` and `//`, logical `&&` / `||`
/// on truth values, a bool for every comparison.
pub fn apply_binop(op: Operation, left: Num, right: Num) -> Result<Num> {
    fn arith(
        left: Num,
        right: Num,
        int: impl Fn(i64, i64) -> Option<i64>,
        float: impl Fn(f64, f64) -> f64,
    ) -> Result<Num> {
        if left.is_integral() && right.is_integral() {
            let (a, b) = (left.as_int()?, right.as_int()?);
            return int(a, b)
                .map(Num::Int)
                .ok_or_else(|| Error::Value("integer overflow".into()));
        }
        Ok(Num::Float(float(left.as_f64(), right.as_f64())))
    }
    fn ints(left: Num, right: Num) -> Result<(i64, i64)> {
        if !(left.is_integral() && right.is_integral()) {
            return Err(Error::Type(
                "unsupported operand type(s) for a bit operation: float".into(),
            ));
        }
        Ok((left.as_int()?, right.as_int()?))
    }
    fn bits(
        left: Num,
        right: Num,
        bools: impl Fn(bool, bool) -> bool,
        ints_fn: impl Fn(i64, i64) -> Option<i64>,
    ) -> Result<Num> {
        if let (Num::Bool(a), Num::Bool(b)) = (left, right) {
            return Ok(Num::Bool(bools(a, b)));
        }
        let (a, b) = ints(left, right)?;
        ints_fn(a, b)
            .map(Num::Int)
            .ok_or_else(|| Error::Value("integer overflow".into()))
    }
    let floor_div = |a: i64, b: i64| -> Result<i64> {
        if b == 0 {
            return Err(Error::ZeroDivision);
        }
        let (q, r) = (a.checked_div(b), a.checked_rem(b));
        let (Some(q), Some(r)) = (q, r) else {
            return Err(Error::Value("integer overflow".into()));
        };
        Ok(if r != 0 && ((a < 0) != (b < 0)) {
            q - 1
        } else {
            q
        })
    };
    let py_mod = |a: i64, b: i64| -> Result<i64> {
        if b == 0 {
            return Err(Error::ZeroDivision);
        }
        let Some(r) = a.checked_rem(b) else {
            return Err(Error::Value("integer overflow".into()));
        };
        Ok(if r != 0 && ((r < 0) != (b < 0)) {
            r + b
        } else {
            r
        })
    };
    match op {
        Operation::Add => arith(left, right, |a, b| a.checked_add(b), |a, b| a + b),
        Operation::Subtract => arith(left, right, |a, b| a.checked_sub(b), |a, b| a - b),
        Operation::Multiply => arith(left, right, |a, b| a.checked_mul(b), |a, b| a * b),
        // Division over integers is the index quotient, which floors; over anything else it is the true quotient.
        Operation::Divide if !(left.is_integral() && right.is_integral()) => {
            Ok(Num::Float(left.as_f64() / right.as_f64()))
        }
        Operation::Divide | Operation::FloorDivide => {
            Ok(Num::Int(floor_div(left.as_int()?, right.as_int()?)?))
        }
        Operation::Remainder => Ok(Num::Int(py_mod(left.as_int()?, right.as_int()?)?)),
        Operation::Less => Ok(Num::Bool(left.as_f64() < right.as_f64())),
        Operation::LessEqual => Ok(Num::Bool(left.as_f64() <= right.as_f64())),
        Operation::Greater => Ok(Num::Bool(left.as_f64() > right.as_f64())),
        Operation::GreaterEqual => Ok(Num::Bool(left.as_f64() >= right.as_f64())),
        Operation::Equal => Ok(Num::Bool(left.as_f64() == right.as_f64())),
        Operation::NotEqual => Ok(Num::Bool(left.as_f64() != right.as_f64())),
        Operation::LogicalAnd => Ok(Num::Bool(left.truthy() && right.truthy())),
        Operation::LogicalOr => Ok(Num::Bool(left.truthy() || right.truthy())),
        Operation::BitwiseAnd => bits(left, right, |a, b| a & b, |a, b| Some(a & b)),
        Operation::BitwiseOr => bits(left, right, |a, b| a | b, |a, b| Some(a | b)),
        Operation::BitwiseXor => bits(left, right, |a, b| a ^ b, |a, b| Some(a ^ b)),
        Operation::LeftShift => {
            let (a, b) = ints(left, right)?;
            if !(0..64).contains(&b) {
                return Err(Error::Value("shift out of range".into()));
            }
            a.checked_shl(b as u32)
                .filter(|shifted| shifted >> b == a)
                .map(Num::Int)
                .ok_or_else(|| Error::Value("integer overflow".into()))
        }
        Operation::RightShift => {
            let (a, b) = ints(left, right)?;
            if b < 0 {
                return Err(Error::Value("negative shift count".into()));
            }
            Ok(Num::Int(if b >= 64 {
                if a < 0 { -1 } else { 0 }
            } else {
                a >> b
            }))
        }
        _ => Err(Error::Value(format!("{op} has no infix form to evaluate"))),
    }
}

// --- the tree -------------------------------------------------------------------------------------

/// A numeric constant: its value and the dtype it is spelled by (`int`, `float` or `bool`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Lit {
    pub value: Num,
    pub dtype: LitType,
}

closed_set! {
    /// The two kinds of scalar arithmetic the IR has, as predicates over the operation table that every node of an
    /// expression must satisfy, one inside the other. `Value` admits every operation (the table's, and a spelling only
    /// a renderer knows) over any operand: SSA names, axes, GPU built-ins, literals of any type, select, cast and a
    /// buffer's flat index. `Index` is its restriction to integer arithmetic over integer operands: the affine
    /// operations, division and remainder, minimum and maximum, the comparisons and logical operators, the bitwise
    /// operators and shifts, over axes, built-ins, names and integer literals. The class is also the coefficient domain
    /// of the affine form its sums take: integers for an `Index`, floats for a `Value`. Every expression field declares
    /// the class it admits beside its roles.
    pub enum ExprClass ("expression class") { Index = "Index", Value = "Value", }
}

impl ExprClass {
    /// `expression` as a member of this class, or why it is not.
    pub fn check(self, expression: &Expression) -> Result<()> {
        self.admits(expression).map_err(|why| {
            Error::Value(format!(
                "{} is not an expression of class {self}: {why}",
                expression
                    .try_text()
                    .unwrap_or_else(|_| format!("{expression:?}"))
            ))
        })
    }

    fn admits(self, expression: &Expression) -> std::result::Result<(), String> {
        match self {
            ExprClass::Value => Ok(()),
            ExprClass::Index => {
                let children =
                    |children: &[Expression]| children.iter().try_for_each(|e| self.admits(e));
                match &**expression {
                    Expr::Var(_) | Expr::Builtin(_) => Ok(()),
                    Expr::Literal(lit) if lit.dtype != LitType::Float => Ok(()),
                    Expr::Literal(lit) => Err(format!("a {} literal", lit.dtype)),
                    Expr::FlatIndex(_, indices) => children(indices),
                    Expr::Apply(ElementwiseOp::Known(op), args) if self.admits_operation(*op) => {
                        children(args)
                    }
                    Expr::Apply(op, _) => Err(format!("the operation {op}")),
                    Expr::Ternary(cond, if_true, if_false) => {
                        self.admits(cond)?;
                        self.admits(if_true)?;
                        self.admits(if_false)
                    }
                    Expr::Cast(_, inner) => self.admits(inner),
                }
            }
        }
    }

    /// The integer arithmetic: every operator (the affine operations, division and remainder, the comparisons, the
    /// logical and bitwise operators and the shifts), negation, and minimum and maximum.
    fn admits_operation(self, op: Operation) -> bool {
        match self {
            ExprClass::Value => true,
            ExprClass::Index => {
                op.infix().is_some()
                    || op.info().integer
                    || op.info().affine.is_some()
                    || matches!(op, Operation::Minimum | Operation::Maximum)
            }
        }
    }
}

/// Every whole number below it, of either sign, an `f32` holds exactly.
const PAST_F32: u64 = 1 << 24;

closed_set! {
    /// The type a literal is spelled in.
    pub enum LitType ("literal type") { Int = "int", Float = "float", Bool = "bool", }
}

/// A cast's target: a literal type the simplifier knows (a cast to `int` of a literal folds), or any other C type
/// the renderer spells.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CastTarget {
    Known(LitType),
    Other(Name),
}

impl CastTarget {
    pub fn is(&self, lit: LitType) -> bool {
        *self == CastTarget::Known(lit)
    }
}

impl std::fmt::Display for CastTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CastTarget::Known(lit) => f.write_str(lit.text()),
            CastTarget::Other(name) => f.write_str(name),
        }
    }
}

impl std::str::FromStr for CastTarget {
    type Err = Error;

    fn from_str(text: &str) -> Result<CastTarget> {
        Ok(text
            .parse()
            .map_or_else(|_| CastTarget::Other(text.into()), CastTarget::Known))
    }
}

/// Every expression type, declared once: the variant, the Python class it is (its struct and its name) and its
/// fields in order. `$callback` receives the list and generates from it: the enum and its walks here, the classes in
/// the extension. The digest spells a node by the variant's name, so this list is also the digest's.
#[macro_export]
macro_rules! with_exprs {
    ($callback:ident) => {
        $callback! {
            /// A variable: an SSA value, an axis or a free name.
            Var as PyVar "Var" { name: Name },
            /// A number with the type it is spelled in.
            Literal as PyLiteral "Literal" { lit: Lit },
            /// A GPU built-in with no host form.
            Builtin as PyBuiltin "Builtin" { name: Builtin },
            /// An operation applied to its operands: one of the table, or a name only a renderer knows. Whether it is
            /// spelled as an operator or a call is the printer's concern; Python sees the infix two-operand nodes as
            /// `BinaryExpression` and the rest as `FunctionCallExpression`, views over this one node.
            Apply as PyFunctionCallExpression "FunctionCallExpression" { op: ElementwiseOp, args: Arc<[Expression]> },
            Ternary as PyTernaryExpression "TernaryExpression" { cond: Expression, if_true: Expression, if_false: Expression },
            Cast as PyCastExpression "CastExpression" { dtype: CastTarget, expression: Expression },
            /// A buffer read at a flat index: one coordinate per dimension.
            FlatIndex as PyFlatIndex "FlatIndex" { buffer: Name, index: Arc<[Expression]> },
        }
    };
}

/// What a field of an expression node is to the walks: a child expression, several, or a leaf datum.
pub trait ExprField: Clone {
    fn each_child(&self, _f: &mut dyn FnMut(&Expression)) {}
    fn each_child_mut(&mut self, _f: &mut dyn FnMut(&mut Expression)) {}
    fn height(&self) -> u32 {
        0
    }
    /// This field with `f` on each child; `None` when every child came back the same object.
    fn mapped(&self, _f: &mut dyn FnMut(&Expression) -> Expression) -> Option<Self> {
        None
    }
    /// This field over the next children of `items`; `None` when they are the ones it holds.
    fn taken(&self, _items: &mut dyn Iterator<Item = Expression>) -> Option<Self> {
        None
    }
}

impl ExprField for Name {}
impl ExprField for Lit {}
impl ExprField for ElementwiseOp {}
impl ExprField for Builtin {}
impl ExprField for CastTarget {}

impl ExprField for Expression {
    fn each_child(&self, f: &mut dyn FnMut(&Expression)) {
        f(self);
    }
    fn each_child_mut(&mut self, f: &mut dyn FnMut(&mut Expression)) {
        f(self);
    }
    fn height(&self) -> u32 {
        Expression::height(self)
    }
    fn mapped(&self, f: &mut dyn FnMut(&Expression) -> Expression) -> Option<Self> {
        let new = f(self);
        (!Arc::ptr_eq(&new.0, &self.0)).then_some(new)
    }
    fn taken(&self, items: &mut dyn Iterator<Item = Expression>) -> Option<Self> {
        items.next().filter(|new| !Arc::ptr_eq(&new.0, &self.0))
    }
}

impl ExprField for Arc<[Expression]> {
    fn each_child(&self, f: &mut dyn FnMut(&Expression)) {
        self.iter().for_each(f);
    }
    fn each_child_mut(&mut self, f: &mut dyn FnMut(&mut Expression)) {
        if let Some(items) = Arc::get_mut(self) {
            items.iter_mut().for_each(f);
        }
    }
    fn height(&self) -> u32 {
        self.iter().map(Expression::height).max().unwrap_or(0)
    }
    fn mapped(&self, f: &mut dyn FnMut(&Expression) -> Expression) -> Option<Self> {
        let new: Vec<Expression> = self.iter().map(&mut *f).collect();
        let same = new
            .iter()
            .zip(self.iter())
            .all(|(n, o)| Arc::ptr_eq(&n.0, &o.0));
        (!same).then(|| new.into())
    }
    fn taken(&self, items: &mut dyn Iterator<Item = Expression>) -> Option<Self> {
        let new: Vec<Expression> = items.take(self.len()).collect();
        let same = new.len() == self.len()
            && new
                .iter()
                .zip(self.iter())
                .all(|(n, o)| Arc::ptr_eq(&n.0, &o.0));
        (!same).then(|| new.into())
    }
}

/// The core's callback: the `Expr` enum and the walks every expression type answers through its fields.
macro_rules! define_exprs {
    ($( $(#[doc = $doc:literal])* $Variant:ident as $Py:ident $name:literal { $( $field:ident : $ty:ty ),* } ,)*) => {
        /// One node of an expression tree.
        #[derive(Clone, PartialEq, Eq, Hash, Debug)]
        pub enum Expr {
            $( $(#[doc = $doc])* $Variant( $($ty),* ), )*
        }

        /// Every expression type by name: the tag the digest spells a node by (`ty().text()`).
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum ExprType { $( $Variant, )* }

        impl ExprType {
            pub const fn text(self) -> &'static str {
                match self { $( ExprType::$Variant => stringify!($Variant), )* }
            }
        }

        #[allow(unused_variables, unused_mut, unused_assignments)]
        impl Expr {
            pub fn ty(&self) -> ExprType {
                match self { $( Expr::$Variant(..) => ExprType::$Variant, )* }
            }

            /// `f` on each child, in field order.
            pub fn each_child(&self, f: &mut dyn FnMut(&Expression)) {
                match self { $( Expr::$Variant($($field),*) => { $( ExprField::each_child($field, f); )* } )* }
            }

            fn each_child_mut(&mut self, f: &mut dyn FnMut(&mut Expression)) {
                match self { $( Expr::$Variant($($field),*) => { $( ExprField::each_child_mut($field, f); )* } )* }
            }

            /// The height of the tree under this node: the tallest child's, zero for a leaf.
            fn below(&self) -> u32 {
                match self { $( Expr::$Variant($($field),*) => 0 $(.max(ExprField::height($field)))*, )* }
            }
        }

        #[allow(unused_variables, unused_mut, unused_assignments)]
        impl Expression {
            /// This node with `f` applied to each child; itself when every child comes back as it was.
            pub fn map_children(&self, f: &mut dyn FnMut(&Expression) -> Expression) -> Expression {
                match &**self { $( Expr::$Variant($($field),*) => {
                    let mut changed = false;
                    $( let $field = match ExprField::mapped($field, f) { Some(new) => { changed = true; new } None => $field.clone() }; )*
                    if changed { Expression::new(Expr::$Variant($($field),*)) } else { self.clone() }
                } )* }
            }

            /// This node over `children` (as many as `children` returned), itself when none changed.
            pub fn with_children(&self, children: Vec<Expression>) -> Result<Expression> {
                let count = self.children().len();
                if children.len() != count {
                    return Err(Error::Value(format!(
                        "an expression with {count} children cannot take {}",
                        children.len()
                    )));
                }
                let mut items = children.into_iter();
                Ok(match &**self { $( Expr::$Variant($($field),*) => {
                    let mut changed = false;
                    $( let $field = match ExprField::taken($field, &mut items) { Some(new) => { changed = true; new } None => $field.clone() }; )*
                    if changed { Expression::new(Expr::$Variant($($field),*)) } else { self.clone() }
                } )* })
            }
        }
    };
}

with_exprs!(define_exprs);

/// A shared, immutable expression.
#[derive(Clone, Debug)]
pub struct Expression(pub Arc<Node>);

/// An expression's node: its tree and the tree's height, so what refuses a deep expression reads one number.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Node {
    pub expr: Expr,
    pub height: u32,
}

thread_local! {
    static DROPPING: Cell<usize> = const { Cell::new(0) };
    static DEFERRED: RefCell<Vec<Expression>> = const { RefCell::new(Vec::new()) };
}

/// How many levels a drop unwinds before the rest of a chain is set aside for the outermost drop: the nesting the
/// reader and the constructors admit, so an expression they built drops in one descent.
const DROP_DEPTH: usize = MAX_NESTING;

/// The leaf a taken child leaves behind: one shared literal.
fn leaf() -> Expression {
    static LEAF: OnceLock<Expression> = OnceLock::new();
    LEAF.get_or_init(|| Expression::int(0)).clone()
}

impl Drop for Expression {
    /// A chain of nested expressions drops level by level: a node dropped `DROP_DEPTH` levels down sets its
    /// children aside, and the outermost drop takes them up once it has unwound, so no chain overflows the stack.
    fn drop(&mut self) {
        if Arc::strong_count(&self.0) != 1 {
            return;
        }
        let Some(node) = Arc::get_mut(&mut self.0) else {
            return;
        };
        let node = &mut node.expr;
        if matches!(node, Expr::Var(_) | Expr::Literal(_) | Expr::Builtin(_)) {
            return;
        }
        let depth = DROPPING.with(Cell::get);
        if depth >= DROP_DEPTH {
            DEFERRED.with(|deferred| {
                let mut deferred = deferred.borrow_mut();
                node.each_child_mut(&mut |child| deferred.push(std::mem::replace(child, leaf())));
            });
            return;
        }
        DROPPING.with(|d| d.set(depth + 1));
        node.each_child_mut(&mut |child| drop(std::mem::replace(child, leaf())));
        DROPPING.with(|d| d.set(depth));
        if depth == 0 {
            while let Some(expression) = DEFERRED.with(|deferred| deferred.borrow_mut().pop()) {
                drop(expression);
            }
        }
    }
}

impl PartialEq for Expression {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.expr == other.0.expr
    }
}

impl Eq for Expression {}

impl Hash for Expression {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.expr.hash(state);
    }
}

impl std::ops::Deref for Expression {
    type Target = Expr;

    fn deref(&self) -> &Expr {
        &self.0.expr
    }
}

impl std::fmt::Display for Expression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text())
    }
}

closed_set! {
    /// Every GPU built-in. The reader tells a built-in from a variable by this set, so no variable takes one of its
    /// names.
    pub enum Builtin ("GPU built-in") {
        ThreadIdxX = "thread_idx.x", ThreadIdxY = "thread_idx.y", ThreadIdxZ = "thread_idx.z",
        BlockIdxX = "block_idx.x", BlockIdxY = "block_idx.y", BlockIdxZ = "block_idx.z",
        BlockDimX = "block_dim.x", BlockDimY = "block_dim.y", BlockDimZ = "block_dim.z",
        GridDimX = "grid_dim.x", GridDimY = "grid_dim.y", GridDimZ = "grid_dim.z",
        WarpSize = "warp_size",
    }
}

pub fn is_builtin(name: &str) -> bool {
    name.parse::<Builtin>().is_ok()
}

impl Builtin {
    /// Every value the hardware allows this built-in, whatever the launch: at most 1024 threads in a block (64 along
    /// z), 2^31 - 1 blocks along x and 65535 along y and z. A launch narrows it through the simplifier's context.
    pub fn hardware_range(self) -> Interval {
        let (lo, hi) = match self {
            Builtin::ThreadIdxX | Builtin::ThreadIdxY => (0, 1023),
            Builtin::ThreadIdxZ => (0, 63),
            Builtin::BlockIdxX => (0, (1 << 31) - 2),
            Builtin::BlockIdxY | Builtin::BlockIdxZ => (0, 65534),
            Builtin::BlockDimX | Builtin::BlockDimY => (1, 1024),
            Builtin::BlockDimZ => (1, 64),
            Builtin::GridDimX => (1, (1 << 31) - 1),
            Builtin::GridDimY | Builtin::GridDimZ => (1, 65535),
            Builtin::WarpSize => (32, 32),
        };
        Interval::new(lo, hi)
    }
}

/// Names the reader gives a meaning of their own, so a variable of that name is written quoted.
/// Words the text reader gives a meaning, in an expression or on a statement line, so a name spelled like one is
/// written between backticks wherever it stands.
const RESERVED: [&str; 29] = [
    "true", "false", "inf", "nan", "none", "for", "in", "of", "if", "else", "let", "init", "zero",
    "load", "pre", "select", "when", "over", "seed", "step", "until", "window", "carried",
    "swizzle", "words", "unroll", "unrolled", "sub", "call",
];

pub const PLACEHOLDER_PREFIX: &str = "out_coord_";

impl Expression {
    pub fn new(expr: Expr) -> Expression {
        let height = expr.below() + 1;
        Expression(Arc::new(Node { expr, height }))
    }

    /// How many levels this tree nests: one for a leaf.
    pub fn height(&self) -> u32 {
        self.0.height
    }

    /// This expression when it nests no deeper than the compiler walks, else the error the reader and the
    /// constructors refuse it with.
    pub fn bounded(self) -> Result<Expression> {
        if self.height() as usize > MAX_NESTING {
            return Err(Error::Recursion(format!(
                "the expression nests {} levels deep; the limit is {MAX_NESTING}",
                self.height()
            )));
        }
        Ok(self)
    }

    pub fn var(name: &str) -> Expression {
        Expression::new(Expr::Var(name.into()))
    }

    pub fn int(value: i64) -> Expression {
        Expression::new(Expr::Literal(Lit {
            value: Num::Int(value),
            dtype: LitType::Int,
        }))
    }

    pub fn float(value: f64) -> Expression {
        Expression::new(Expr::Literal(Lit {
            value: Num::Float(value),
            dtype: LitType::Float,
        }))
    }

    pub fn literal(value: Num, dtype: LitType) -> Expression {
        Expression::new(Expr::Literal(Lit { value, dtype }))
    }

    pub fn binary(op: Operation, left: Expression, right: Expression) -> Expression {
        Expression::new(Expr::Apply(
            ElementwiseOp::Known(op),
            Arc::from([left, right]),
        ))
    }

    /// A call of `name` over `args`: an operation of the table by its name, else a spelling only a renderer knows.
    pub fn call(name: &str, args: Vec<Expression>) -> Expression {
        match ElementwiseOp::new(name) {
            ElementwiseOp::Known(op) => Expression::apply(op, args),
            other => Expression::new(Expr::Apply(other, args.into())),
        }
    }

    /// An operator node: an operation of the table with an infix spelling over its two operands.
    pub fn as_binary(&self) -> Option<(Operation, &Expression, &Expression)> {
        match &**self {
            Expr::Apply(ElementwiseOp::Known(op), args) if op.infix().is_some() => {
                match &args[..] {
                    [left, right] => Some((*op, left, right)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The placeholder variable for output coordinate axis `d`.
    pub fn placeholder(d: usize) -> Expression {
        Expression::var(&format!("{PLACEHOLDER_PREFIX}{d}"))
    }

    pub fn as_literal(&self) -> Option<&Lit> {
        match &**self {
            Expr::Literal(lit) => Some(lit),
            _ => None,
        }
    }

    /// The operation of the table this node applies, with its operands; `None` for any other node, a call of a name
    /// only a renderer knows included.
    pub fn operation(&self) -> Option<(Operation, &[Expression])> {
        match &**self {
            Expr::Apply(ElementwiseOp::Known(op), args) => Some((*op, args)),
            _ => None,
        }
    }

    /// The sum of integers this is, as its terms: how often each part that is no sum is taken, by the part's text, and
    /// the constant. Two expressions with one answer are one sum, whatever order they state it in.
    pub fn sum_terms(&self) -> (std::collections::BTreeMap<String, i64>, i64) {
        fn gather(
            held: &Expression,
            times: i64,
            terms: &mut std::collections::BTreeMap<String, i64>,
            constant: &mut i64,
        ) {
            if let Some(value) = held.int_literal() {
                *constant = constant.wrapping_add(times.wrapping_mul(value));
                return;
            }
            match held.operation() {
                Some((Operation::Add, [left, right])) => {
                    gather(left, times, terms, constant);
                    gather(right, times, terms, constant);
                }
                Some((Operation::Subtract, [left, right])) => {
                    gather(left, times, terms, constant);
                    gather(right, times.wrapping_neg(), terms, constant);
                }
                Some((Operation::Negative, [inner])) => {
                    gather(inner, times.wrapping_neg(), terms, constant)
                }
                Some((Operation::Multiply, [left, right]))
                    if left.int_literal().is_some() || right.int_literal().is_some() =>
                {
                    let (by, part) = match left.int_literal() {
                        Some(by) => (by, right),
                        None => (right.int_literal().unwrap_or(1), left),
                    };
                    gather(part, times.wrapping_mul(by), terms, constant);
                }
                _ => {
                    let at = terms.entry(held.text()).or_insert(0);
                    *at = at.wrapping_add(times);
                }
            }
        }
        let (mut terms, mut constant) = (std::collections::BTreeMap::new(), 0);
        gather(self, 1, &mut terms, &mut constant);
        terms.retain(|_, times| *times != 0);
        (terms, constant)
    }

    /// The test and the two values of a choice, a `?:` or a `where`; `None` for any other node. A choice gives back
    /// one of its values unchanged: what types it, and what reads it, reads its test as a truth value of any type.
    pub fn choice(&self) -> Option<(&Expression, [&Expression; 2])> {
        match (&**self, self.operation()) {
            (Expr::Ternary(test, one, other), _) => Some((test, [one, other])),
            (_, Some((Operation::Where, [test, one, other]))) => Some((test, [one, other])),
            _ => None,
        }
    }

    /// The operands of the chain of `op` this node heads, in order: `a`, `b` and `c` of `max(max(a, b), c)`, and the
    /// node itself where it applies another operation or none. A range spells its start as such a chain of
    /// `maximum` and its end as one of `minimum`.
    pub fn chain(&self, op: Operation) -> Vec<Expression> {
        match self.operation() {
            Some((found, [left, right])) if found == op => {
                let mut out = left.chain(op);
                out.extend(right.chain(op));
                out
            }
            _ => vec![self.clone()],
        }
    }

    /// `op` applied to `args`: one node, except that an associative operator over more than two operands is its
    /// left-nested chain, the shape the reader gives `a + b + c`. One operation, one node: the reader builds the same.
    pub fn apply(op: Operation, args: Vec<Expression>) -> Expression {
        if op.infix().is_some() && args.len() > 2 && op.info().associative {
            let mut operands = args.into_iter();
            let first = operands.next().unwrap_or_else(|| Expression::int(0));
            return operands.fold(first, |sum, term| Expression::binary(op, sum, term));
        }
        Expression::new(Expr::Apply(ElementwiseOp::Known(op), args.into()))
    }

    pub fn as_var(&self) -> Option<&Name> {
        match &**self {
            Expr::Var(name) => Some(name),
            _ => None,
        }
    }

    /// The literal's value when the expression is one.
    pub fn literal_value(&self) -> Option<Num> {
        self.as_literal().map(|lit| lit.value)
    }

    /// A positive int literal of dtype `int` (what the simplifier takes a divisor or a factor from).
    pub fn int_literal(&self) -> Option<i64> {
        match &**self {
            Expr::Literal(Lit { value, dtype })
                if *dtype == LitType::Int && value.is_integral() =>
            {
                value.as_int().ok()
            }
            _ => None,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.literal_value().is_some_and(|v| v.as_f64() == 0.0)
    }

    pub fn is_one(&self) -> bool {
        self.literal_value().is_some_and(|v| v.as_f64() == 1.0)
    }

    pub fn is_truthy(&self) -> bool {
        self.literal_value().is_some_and(|v| v.truthy())
    }

    pub fn is_falsy(&self) -> bool {
        self.literal_value().is_some_and(|v| !v.truthy())
    }

    // --- the text ---------------------------------------------------------------------------------

    /// The expression's text: `parse`'s inverse, what it is on the wire and in every listing. An expression with no
    /// text (an operator with no spelling, a name holding a backtick) renders as its debug form.
    pub fn text(&self) -> String {
        self.try_text().unwrap_or_else(|_| format!("{:?}", self.0))
    }

    /// The text, or the reason the expression has none (an operator with no spelling, a name with a backtick).
    pub fn try_text(&self) -> Result<String> {
        let mut out = String::new();
        self.spell(0, &mut out)?;
        Ok(out)
    }

    fn spell(&self, parent: u8, out: &mut String) -> Result<()> {
        match &**self {
            Expr::Var(name) => out.push_str(&spell_name(name)?),
            Expr::Builtin(builtin) => out.push_str(builtin.text()),
            Expr::Literal(lit) => {
                let text = literal_text(lit)?;
                if text.starts_with('-') && parent == ATOM {
                    let _ = write!(out, "({text})");
                } else {
                    out.push_str(&text);
                }
            }
            // An operator with two operands is spelled infix; a negation as its prefix, except over a literal, which
            // the reader would take as a signed number; every other application as a call.
            Expr::Apply(ElementwiseOp::Known(op), args)
                if op.infix().is_some() && args.len() == 2 =>
            {
                let prec = op.precedence();
                let paren = prec < parent;
                if paren {
                    out.push('(');
                }
                args[0].spell(prec, out)?;
                let _ = write!(out, " {} ", op.spelling());
                args[1].spell(prec + 1, out)?;
                if paren {
                    out.push(')');
                }
            }
            Expr::Apply(ElementwiseOp::Known(Operation::Negative), args)
                if args.len() == 1 && !matches!(*args[0], Expr::Literal(_)) =>
            {
                out.push('-');
                args[0].spell(ATOM, out)?;
            }
            Expr::Apply(op, args) => {
                let _ = write!(out, "{}(", op.name());
                for (index, arg) in args.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    arg.spell(0, out)?;
                }
                out.push(')');
            }
            Expr::Ternary(cond, if_true, if_false) => {
                if parent > 0 {
                    out.push('(');
                }
                cond.spell(1, out)?;
                out.push_str(" ? ");
                if_true.spell(0, out)?;
                out.push_str(" : ");
                if_false.spell(0, out)?;
                if parent > 0 {
                    out.push(')');
                }
            }
            Expr::Cast(dtype, inner) => {
                let _ = write!(out, "({dtype})");
                inner.spell(ATOM, out)?;
            }
            Expr::FlatIndex(buffer, index) => {
                out.push_str(&spell_name(buffer)?);
                out.push('[');
                for (position, e) in index.iter().enumerate() {
                    if position > 0 {
                        out.push_str(", ");
                    }
                    e.spell(0, out)?;
                }
                out.push(']');
            }
        }
        Ok(())
    }

    // --- walks ------------------------------------------------------------------------------------

    /// The expression's children, in field order.
    pub fn children(&self) -> Vec<Expression> {
        let mut out = Vec::new();
        (**self).each_child(&mut |child| out.push(child.clone()));
        out
    }

    /// Pre-order walk over the tree, itself first.
    pub fn subterms(&self) -> Vec<Expression> {
        let mut out = Vec::new();
        fn walk(e: &Expression, out: &mut Vec<Expression>) {
            out.push(e.clone());
            (**e).each_child(&mut |child| walk(child, out));
        }
        walk(self, &mut out);
        out
    }

    /// Every variable name the expression reads, each once, in first appearance.
    pub fn free_vars(&self) -> Vec<Name> {
        let mut out = Vec::new();
        self.collect_free_vars(&mut out);
        out
    }

    pub fn collect_free_vars(&self, out: &mut Vec<Name>) {
        if let Expr::Var(name) = &**self {
            if !out.iter().any(|n| n == name) {
                out.push(*name);
            }
            return;
        }
        (**self).each_child(&mut |child| child.collect_free_vars(out));
    }

    pub fn reads(&self, name: Name) -> bool {
        if let Expr::Var(n) = &**self {
            return *n == name;
        }
        let mut found = false;
        (**self).each_child(&mut |child| found |= child.reads(name));
        found
    }

    /// `Var(name)` subterms replaced by `mapping[name]`; names the mapping lacks pass through.
    pub fn substitute(&self, mapping: &HashMap<Name, Expression>) -> Expression {
        if mapping.is_empty() {
            return self.clone();
        }
        match &**self {
            Expr::Var(name) => mapping.get(name).cloned().unwrap_or_else(|| self.clone()),
            Expr::Literal(_) | Expr::Builtin(_) => self.clone(),
            _ => self.map_children(&mut |c| c.substitute(mapping)),
        }
    }

    /// Every subterm that is `held` replaced by `value`.
    pub fn replacing(&self, held: &Expression, value: &Expression) -> Expression {
        if self == held {
            return value.clone();
        }
        match &**self {
            Expr::Var(_) | Expr::Literal(_) | Expr::Builtin(_) => self.clone(),
            _ => self.map_children(&mut |c| c.replacing(held, value)),
        }
    }

    /// Every free variable's name mapped through `rename`; a name the function keeps passes through.
    pub fn rename(&self, rename: &mut dyn FnMut(Name) -> Option<Name>) -> Expression {
        match &**self {
            Expr::Var(name) => match rename(*name) {
                Some(new) if new != *name => Expression::new(Expr::Var(new)),
                _ => self.clone(),
            },
            Expr::Literal(_) | Expr::Builtin(_) => self.clone(),
            _ => self.map_children(&mut |c| c.rename(rename)),
        }
    }

    /// `rename` by a mapping: a name absent from it stays.
    pub fn rename_by(&self, mapping: &HashMap<Name, Name>) -> Expression {
        if mapping.is_empty() {
            return self.clone();
        }
        self.rename(&mut |name| mapping.get(&name).copied())
    }

    /// Bottom-up map: `f` applied to every subterm once its children are rebuilt.
    pub fn rebuild(&self, f: &mut dyn FnMut(Expression) -> Expression) -> Expression {
        let rebuilt = self.map_children(&mut |c| c.rebuild(f));
        f(rebuilt)
    }

    /// The buffers the flat indices inside this expression name, each once.
    pub fn flat_buffers(&self) -> Vec<Name> {
        let mut out = Vec::new();
        for term in self.subterms() {
            if let Expr::FlatIndex(buffer, _) = &*term
                && !out.contains(buffer)
            {
                out.push(*buffer);
            }
        }
        out
    }

    /// Evaluate a closed expression (no variables, no built-ins).
    pub fn eval(&self, env: &HashMap<Name, Num>) -> Result<Num> {
        match &**self {
            Expr::Var(name) => env
                .get(name)
                .copied()
                .ok_or_else(|| Error::Key(name.to_string())),
            Expr::Literal(lit) => Ok(lit.value),
            Expr::Builtin(builtin) => Err(Error::NotImplemented(format!(
                "Builtin {builtin} is GPU-only; cannot eval"
            ))),
            Expr::Apply(ElementwiseOp::Known(op), args)
                if op.infix().is_some() && args.len() == 2 =>
            {
                apply_binop(*op, args[0].eval(env)?, args[1].eval(env)?)
            }
            Expr::Apply(op, _) => Err(Error::NotImplemented(format!(
                "no host evaluation of {}",
                op.name()
            ))),
            Expr::Ternary(c, t, f) => {
                if c.eval(env)?.truthy() {
                    t.eval(env)
                } else {
                    f.eval(env)
                }
            }
            Expr::Cast(dtype, inner) => {
                let value = inner.eval(env)?;
                Ok(if dtype.is(LitType::Int) {
                    Num::Int(value.as_int()?)
                } else {
                    value
                })
            }
            Expr::FlatIndex(..) => Err(Error::Type("FlatIndex has no host evaluation".into())),
        }
    }

    // --- simplification ---------------------------------------------------------------------------

    /// Conservative integer range, `None` when unknown. The range of a select is its exact one where its cases
    /// tell it ([`Expression::exact_range`]): a subroutine's parameter that stands for the select ranges over just
    /// that, and what the ranges decide of one they decide of the other.
    pub fn range(&self, ctx: &SimplifyCtx) -> Option<Interval> {
        let hull = self.spanned(ctx, false)?;
        Some(match self.selects() {
            true => self.exact_range(ctx).unwrap_or(hull),
            false => hull,
        })
    }

    /// Whether [`Expression::range`] tells a range, which it does of an integer alone: asked without the case
    /// analysis an exact range takes.
    pub fn has_range(&self, ctx: &SimplifyCtx) -> bool {
        self.spanned(ctx, false).is_some()
    }

    /// Whether the expression holds a select at any depth.
    fn selects(&self) -> bool {
        let mut found = matches!(**self, Expr::Ternary(..));
        (**self).each_child(&mut |child| found = found || child.selects());
        found
    }

    /// [`Expression::range`] where its two ends are values the expression takes, and `None` where the analysis
    /// cannot tell. `ctx` holds each name's range, which it takes whatever the other names the expression reads
    /// are: a name of a symbolic size has no such range, and neither have two names where one bounds the other, so
    /// nothing that reads either is exact.
    ///
    /// A select is read case by case. A comparison its test makes splits the range of one name it reads, in halves,
    /// until the ranges decide the comparison on each part or the part is one value, which then stands for the
    /// name. Every part is a box of the ranges, so the hull of the parts is exact where each part is. With no
    /// comparison left, the arithmetic is exact for a name, for a quotient by an integer, for a remainder that
    /// stays in one block of its divisor or whose operand takes every value of a block, for a product of parts
    /// that read no name in common, and for a sum or a difference whose parts reach their ends together: they read
    /// no name in common, or move one way with each name they share (a row's quotient beside its remainder in one
    /// block). Where that fails beside a remainder that crosses blocks of its divisor, the blocks are the cases.
    ///
    /// No count bounds the cases: a test of one name's rising expression costs the halvings that find where it
    /// turns, and a test of two names a case for each value of one where the other decides nothing.
    pub fn exact_range(&self, ctx: &SimplifyCtx) -> Option<Interval> {
        if !ctx.independent(&self.free_vars()) {
            return None;
        }
        let simplified = self.simplify(ctx).ok()?;
        if let Some((comparison, name)) = simplified.undecided_comparison(ctx) {
            let decided = |part: &SimplifyCtx| {
                comparison
                    .simplify(part)
                    .is_ok_and(|told| told.as_literal().is_some())
            };
            return simplified.hull_of_cases(ctx, &decided, name);
        }
        if let Some(range) = simplified.spanned(ctx, true) {
            return Some(range);
        }
        let (operand, by, name) = simplified.remainder_across_blocks(ctx)?;
        let within_a_block = |part: &SimplifyCtx| {
            operand
                .range(part)
                .is_some_and(|held| divisor_blocks(held, by) == 1)
        };
        simplified.hull_of_cases(ctx, &within_a_block, name)
    }

    /// The hull of the exact ranges over the parts of the range of `name`: the range in halves until the ranges
    /// are `settled` on a part or the part is one value, which then stands for the name. `None` where a part has
    /// no exact range.
    fn hull_of_cases(
        &self,
        ctx: &SimplifyCtx,
        settled: &dyn Fn(&SimplifyCtx) -> bool,
        name: Name,
    ) -> Option<Interval> {
        let within = ctx.ranges.get(&name).copied()?;
        if within.lo == within.hi {
            let value = Expression::int(i64::try_from(within.lo).ok()?);
            return self
                .substitute(&HashMap::from([(name, value)]))
                .exact_range(ctx);
        }
        if settled(ctx) {
            return self.exact_range(ctx);
        }
        let middle = within.lo + (within.hi - within.lo) / 2;
        let half = |lo: i128, hi: i128| {
            let mut part = ctx.clone();
            part.ranges.insert(name, Interval::new(lo, hi));
            self.hull_of_cases(&part, settled, name)
        };
        Some(half(within.lo, middle)?.hull(half(middle + 1, within.hi)?))
    }

    /// The name of fewest values the expression reads, among those that take every value of a range of more than
    /// one: what a case analysis splits.
    fn name_to_split(&self, ctx: &SimplifyCtx) -> Option<Name> {
        self.free_vars()
            .into_iter()
            .filter(|name| ctx.takes_its_range(name))
            .filter_map(|name| {
                let held = ctx.ranges.get(&name)?;
                (held.lo < held.hi).then_some((held.hi - held.lo, name))
            })
            .min_by_key(|(span, _)| *span)
            .map(|(_, name)| name)
    }

    /// The first comparison a select of the expression tests that reads a name to split, with that name.
    fn undecided_comparison(&self, ctx: &SimplifyCtx) -> Option<(Expression, Name)> {
        self.subterms()
            .iter()
            .filter_map(|term| match &**term {
                Expr::Ternary(test, ..) => Some(test.subterms()),
                _ => None,
            })
            .flatten()
            .filter(|part| part.operation().is_some_and(|(op, _)| op.is_comparison()))
            .find_map(|comparison| Some((comparison.clone(), comparison.name_to_split(ctx)?)))
    }

    /// The first remainder by an integer whose operand reaches more than one block of it: the operand, the
    /// integer, and a name of the operand to split.
    fn remainder_across_blocks(&self, ctx: &SimplifyCtx) -> Option<(Expression, i128, Name)> {
        self.subterms().iter().find_map(|term| {
            let (Operation::Remainder, [operand, by]) = term.operation()? else {
                return None;
            };
            let by = by.int_literal().filter(|by| *by > 0)? as i128;
            (divisor_blocks(operand.range(ctx)?, by) > 1)
                .then(|| Some((operand.clone(), by, operand.name_to_split(ctx)?)))?
        })
    }

    /// Whether the expression never falls as `name` grows (`up`), or never rises, whatever the other names are. One
    /// that does not read the name does both.
    fn monotone(&self, name: Name, up: bool, ctx: &SimplifyCtx) -> bool {
        if !self.reads(name) {
            return true;
        }
        let Some((op, [left, right])) = self.operation() else {
            return up && matches!(**self, Expr::Var(_));
        };
        match op {
            Operation::Add => left.monotone(name, up, ctx) && right.monotone(name, up, ctx),
            Operation::Subtract => left.monotone(name, up, ctx) && right.monotone(name, !up, ctx),
            Operation::Multiply => match (left.int_literal(), right.int_literal()) {
                (Some(scale), _) => right.monotone(name, up == (scale >= 0), ctx),
                (_, Some(scale)) => left.monotone(name, up == (scale >= 0), ctx),
                _ => false,
            },
            Operation::Divide | Operation::FloorDivide => {
                right.int_literal().is_some_and(|by| by > 0) && left.monotone(name, up, ctx)
            }
            Operation::Remainder => {
                let within_a_block = right.int_literal().filter(|by| *by > 0).is_some_and(|by| {
                    left.range(ctx)
                        .is_some_and(|held| divisor_blocks(held, by as i128) == 1)
                });
                within_a_block && left.monotone(name, up, ctx)
            }
            _ => false,
        }
    }

    /// Whether two parts reach their ends together, `other` its far end where `opposed` (a difference): they move
    /// so with every name both read.
    fn together(&self, other: &Expression, opposed: bool, ctx: &SimplifyCtx) -> bool {
        let read = other.free_vars();
        self.free_vars()
            .into_iter()
            .filter(|name| read.contains(name))
            .all(|name| {
                [true, false].iter().any(|up| {
                    self.monotone(name, *up, ctx) && other.monotone(name, *up != opposed, ctx)
                })
            })
    }

    /// Whether the expression takes every integer of its exact range: a name, a sum or a difference of such parts
    /// that read no name in common, a quotient of one by an integer, and a flat index, a multiple of one part plus
    /// another that takes as many values as the multiple.
    fn takes_every_value(&self, ctx: &SimplifyCtx) -> bool {
        let Some((op, [left, right])) = self.operation() else {
            return matches!(**self, Expr::Var(_)) || self.int_literal().is_some();
        };
        let read = left.free_vars();
        let apart = !right.free_vars().iter().any(|name| read.contains(name));
        let filled = |digit: &Expression, by: &Expression| {
            // `by * rows + digit`: the digit fills each step of the multiple.
            let Some((Operation::Multiply, [a, b])) = by.operation() else {
                return false;
            };
            [(a, b), (b, a)].iter().any(|(scale, rows)| {
                rows.takes_every_value(ctx)
                    && digit.takes_every_value(ctx)
                    && match (scale.int_literal(), digit.spanned(ctx, true)) {
                        (Some(scale), Some(span)) => {
                            scale > 0 && span.hi - span.lo + 1 >= scale as i128
                        }
                        _ => false,
                    }
            })
        };
        match op {
            Operation::Add if apart => {
                (left.takes_every_value(ctx) && right.takes_every_value(ctx))
                    || filled(left, right)
                    || filled(right, left)
            }
            Operation::Subtract if apart => {
                left.takes_every_value(ctx) && right.takes_every_value(ctx)
            }
            Operation::Divide | Operation::FloorDivide => {
                left.takes_every_value(ctx) && right.int_literal().is_some_and(|by| by > 0)
            }
            _ => false,
        }
    }

    /// The range of the expression: a conservative one, or with `exact` only one whose ends are values it takes,
    /// which no select has here ([`Expression::exact_range`] reads a select case by case).
    fn spanned(&self, ctx: &SimplifyCtx, exact: bool) -> Option<Interval> {
        match &**self {
            Expr::Var(name) => ctx
                .ranges
                .get(name)
                .copied()
                .filter(|_| !exact || ctx.takes_its_range(name)),
            // A built-in's range is the launch's where the context names it, else what the hardware allows.
            Expr::Builtin(builtin) => (!exact).then(|| {
                ctx.ranges
                    .get(&Name::from(builtin.text()))
                    .copied()
                    .unwrap_or_else(|| builtin.hardware_range())
            }),
            Expr::Literal(lit) => lit.value.int().map(|v| Interval::new(v as i128, v as i128)),
            Expr::Apply(ElementwiseOp::Known(Operation::Negative), args) => {
                let of = args[0].spanned(ctx, exact)?;
                Some(Interval::new(of.hi.checked_neg()?, of.lo.checked_neg()?))
            }
            Expr::Apply(ElementwiseOp::Known(op), args) if args.len() == 2 => {
                let (la, lb) = (args[0].spanned(ctx, exact), args[1].spanned(ctx, exact));
                let logical = matches!(
                    op,
                    Operation::Less
                        | Operation::LessEqual
                        | Operation::Greater
                        | Operation::GreaterEqual
                        | Operation::Equal
                        | Operation::NotEqual
                        | Operation::LogicalAnd
                        | Operation::LogicalOr
                );
                if logical {
                    return (!exact).then_some(Interval::new(0, 1));
                }
                let (la, lb) = (la?, lb?);
                // Two parts that read one name reach their ends together only where they move so with it:
                // `a - a / 2` never reaches `-a / 2`.
                let apart = || {
                    let read = args[0].free_vars();
                    !args[1].free_vars().iter().any(|name| read.contains(name))
                };
                match op {
                    Operation::Add if exact && !args[0].together(&args[1], false, ctx) => None,
                    Operation::Subtract if exact && !args[0].together(&args[1], true, ctx) => None,
                    Operation::Multiply if exact && !apart() => None,
                    Operation::Add => Some(Interval::new(
                        la.lo.checked_add(lb.lo)?,
                        la.hi.checked_add(lb.hi)?,
                    )),
                    Operation::Subtract => Some(Interval::new(
                        la.lo.checked_sub(lb.hi)?,
                        la.hi.checked_sub(lb.lo)?,
                    )),
                    Operation::Multiply => {
                        let prods = [
                            la.lo.checked_mul(lb.lo)?,
                            la.lo.checked_mul(lb.hi)?,
                            la.hi.checked_mul(lb.lo)?,
                            la.hi.checked_mul(lb.hi)?,
                        ];
                        Some(Interval::new(
                            prods.iter().copied().fold(i128::MAX, i128::min),
                            prods.iter().copied().fold(i128::MIN, i128::max),
                        ))
                    }
                    Operation::Divide | Operation::FloorDivide => (lb.lo == lb.hi && lb.lo > 0)
                        .then(|| Interval::new(la.lo.div_euclid(lb.lo), la.hi.div_euclid(lb.lo))),
                    Operation::Remainder if lb.lo != lb.hi || lb.lo <= 0 => None,
                    // One block of the divisor keeps the order of what is divided.
                    Operation::Remainder if divisor_blocks(la, lb.lo) == 1 => Some(Interval::new(
                        la.lo.rem_euclid(lb.lo),
                        la.hi.rem_euclid(lb.lo),
                    )),
                    Operation::Remainder if !exact => Some(Interval::new(0, lb.lo - 1)),
                    Operation::Remainder => (la.hi - la.lo + 1 >= lb.lo
                        && args[0].takes_every_value(ctx))
                    .then(|| Interval::new(0, lb.lo - 1)),
                    _ => None,
                }
            }
            Expr::Ternary(..) if exact => None,
            // A select's range is the hull of its branches, each under the side of the test it is read on:
            // `a >= 3 ? a - 3 : 0` never reaches -3, and `a < 4 ? a : 0` stays under 4. A branch no value reaches
            // adds nothing.
            Expr::Ternary(cond, if_true, if_false) => {
                let reached = [(if_true, true), (if_false, false)].map(|(branch, holds)| {
                    ctx.assuming(cond, holds).map(|under| branch.range(&under))
                });
                match reached {
                    [Some(yes), Some(no)] => {
                        let (yes, no) = (yes?, no?);
                        Some(Interval::new(yes.lo.min(no.lo), yes.hi.max(no.hi)))
                    }
                    [Some(only), None] | [None, Some(only)] => only,
                    [None, None] => None,
                }
            }
            _ => None,
        }
    }

    /// Bottom-up rewrite of an index: constant-fold literals, drop algebraic identities, collapse static
    /// comparisons, and the integer rules of [`Expression::simplify_as`]. Pure and idempotent.
    pub fn simplify(&self, ctx: &SimplifyCtx) -> Result<Expression> {
        self.simplify_as(ctx, ExprClass::Index)
    }

    /// Bottom-up rewrite of an expression of `class`. Both classes fold literals, drop algebraic identities and
    /// decide comparisons the ranges decide. The integer rules — quotient chains, the digits of a quotient and a
    /// remainder, factor cancellation, a remainder below its divisor — hold over integers: an index's operands, and a
    /// value's only where the ranges prove them integer (a predicate over coordinates), since a value's operands may
    /// be floats, which those rules would round differently. A buffer index inside a value is an index. Pure and
    /// idempotent.
    pub fn simplify_as(&self, ctx: &SimplifyCtx, class: ExprClass) -> Result<Expression> {
        match &**self {
            // A built-in the launch pins to one value is that value: the CTA index of a one-CTA grid is 0.
            Expr::Builtin(_) => Ok(match self.range(ctx) {
                Some(span) if span.lo == span.hi => Expression::int(span.lo as i64),
                _ => self.clone(),
            }),
            Expr::Var(_) | Expr::Literal(_) => Ok(self.clone()),
            Expr::Apply(ElementwiseOp::Known(op), args)
                if op.infix().is_some() && args.len() == 2 =>
            {
                simplify_binary(self, *op, &args[0], &args[1], ctx, class)
            }
            Expr::Apply(name, args) => {
                let new: Result<Vec<Expression>> =
                    args.iter().map(|a| a.simplify_as(ctx, class)).collect();
                let new = new?;
                // A copy of a value is the value: the cast a copy stood for is the definition's dtype.
                if let ElementwiseOp::Known(op) = name
                    && op.info().copies
                    && let [operand] = &new[..]
                {
                    return Ok(operand.clone());
                }
                if let ElementwiseOp::Known(op) = name
                    && let Some(floor) = op.floored()
                    && let [x, y] = &new[..]
                    && [x, y].iter().all(|e| simplify::non_negative(e, ctx))
                {
                    return Expression::binary(floor, x.clone(), y.clone()).simplify_as(ctx, class);
                }
                // A minimum or maximum that the ranges decide is the operand they pick: the ranges prove both integer.
                if let ElementwiseOp::Known(op @ (Operation::Minimum | Operation::Maximum)) = name
                    && let [a, b] = &new[..]
                    && let (Some(ra), Some(rb)) = (a.range(ctx), b.range(ctx))
                {
                    let (a_wins, b_wins) = match op {
                        Operation::Minimum => (ra.hi <= rb.lo, rb.hi <= ra.lo),
                        _ => (ra.lo >= rb.hi, rb.lo >= ra.hi),
                    };
                    if a_wins {
                        return Ok(a.clone());
                    }
                    if b_wins {
                        return Ok(b.clone());
                    }
                }
                // An operation an index may hold (`maximum(1, 2)`, integer arithmetic) over integer literals is the
                // integer the host computes — an index admits no float — except a quotient, whose inexact case is the
                // field's class's to fold (`simplify_binary`), and one of a number an `f32` may not hold.
                if let ElementwiseOp::Known(op) = name
                    && *op != Operation::Divide
                    && ExprClass::Index.admits_operation(*op)
                    && !new.is_empty()
                    && let Some(values) = new
                        .iter()
                        .map(|a| match &**a {
                            Expr::Literal(lit) if lit.dtype == LitType::Int => lit.value.int(),
                            _ => None,
                        })
                        .collect::<Option<Vec<i64>>>()
                    && let Some(value) =
                        op.evaluate_f32(&values.iter().map(|v| *v as f32).collect::<Vec<f32>>())
                    && value.fract() == 0.0
                    && values.iter().map(|v| v.unsigned_abs()).max() < Some(PAST_F32)
                    && value.abs() < PAST_F32 as f32
                {
                    return Ok(Expression::int(value as i64));
                }
                // An operation over float literals is the literal the host computes on `f32`, as the stored kernels
                // were folded, and so is a float operation (`exp(0)`) over integer ones; an operation an index may
                // hold stays over integer literals otherwise, since it is the index rules' business and an index
                // admits no float.
                if let ElementwiseOp::Known(op) = name
                    && !new.is_empty()
                    && let Some(values) = new
                        .iter()
                        .map(|a| match &**a {
                            Expr::Literal(lit)
                                if lit.dtype == LitType::Float
                                    || (lit.dtype == LitType::Int
                                        && !ExprClass::Index.admits_operation(*op)) =>
                            {
                                Some(lit.value.as_f64() as f32)
                            }
                            _ => None,
                        })
                        .collect::<Option<Vec<f32>>>()
                    && let Some(value) = op.evaluate_f32(&values)
                {
                    return Ok(Expression::float(f64::from(value)));
                }
                if new
                    .iter()
                    .zip(args.iter())
                    .all(|(a, b)| Arc::ptr_eq(&a.0, &b.0))
                {
                    Ok(self.clone())
                } else {
                    Ok(Expression::new(Expr::Apply(name.clone(), new.into())))
                }
            }
            Expr::Ternary(cond, if_true, if_false) => {
                let cond = cond.simplify_as(ctx, class)?;
                if cond.is_truthy() {
                    return if_true.simplify_as(ctx, class);
                }
                if cond.is_falsy() {
                    return if_false.simplify_as(ctx, class);
                }
                if let Some(opposite) = cond.opposite_of_a_guard(ctx) {
                    let (one, other) = (if_false.clone(), if_true.clone());
                    return Expression::new(Expr::Ternary(opposite, one, other))
                        .simplify_as(ctx, class);
                }
                // Each side is read where its test holds or fails: what that pins to a number is that number there,
                // and the ranges it leaves decide the tests and the remainders of the side.
                let mut held = if_true.clone();
                // What the test pins is read as the sum it is: `a + b` and `b + a` are one value.
                let one = |a: &Expression, b: &Expression| {
                    ExprClass::Index.check(a).is_ok() && a.sum_terms() == b.sum_terms()
                };
                for conjunct in cond.chain(Operation::LogicalAnd) {
                    if let Some((Operation::Equal, [left, right])) = conjunct.operation() {
                        let (pinned, at) = match (left.int_literal(), right.int_literal()) {
                            (Some(_), None) => (right, left),
                            (None, Some(_)) => (left, right),
                            _ => continue,
                        };
                        held = held.replacing(pinned, at);
                        if one(&held, pinned) {
                            held = at.clone();
                        }
                    }
                }
                let reached = (ctx.assuming(&cond, true), ctx.assuming(&cond, false));
                let (here, there) = match reached {
                    (Some(here), Some(there)) => (here, there),
                    (None, _) => return if_false.simplify_as(ctx, class),
                    (_, None) => return held.simplify_as(ctx, class),
                };
                let (pins, left) = (ctx.pinned_in(&here), ctx.pinned_in(&there));
                let a = held.substitute(&pins).simplify_as(&here, class)?;
                let b = if_false.substitute(&left).simplify_as(&there, class)?;
                if a == b {
                    return Ok(a);
                }
                // At the one value that takes a side, the other side may be what that one is.
                for (one, at, other) in [(&a, &left, &b), (&b, &pins, &a)] {
                    if !at.is_empty() && one.substitute(at).simplify_as(ctx, class)? == *other {
                        return Ok(one.clone());
                    }
                }
                if [(&cond, if_true), (&a, if_true), (&b, if_false)]
                    .iter()
                    .all(|(new, old)| Arc::ptr_eq(&new.0, &old.0))
                {
                    return Ok(self.clone());
                }
                Ok(Expression::new(Expr::Ternary(cond, a, b)))
            }
            Expr::Cast(dtype, inner) => {
                let new = inner.simplify_as(ctx, class)?;
                if let Some(lit) = new.as_literal()
                    && dtype.is(LitType::Int)
                {
                    return Ok(Expression::int(lit.value.as_int()?));
                }
                if Arc::ptr_eq(&new.0, &inner.0) {
                    return Ok(self.clone());
                }
                Ok(Expression::new(Expr::Cast(dtype.clone(), new)))
            }
            Expr::FlatIndex(buffer, index) => {
                let new: Result<Vec<Expression>> = index.iter().map(|e| e.simplify(ctx)).collect();
                let new = new?;
                if new
                    .iter()
                    .zip(index.iter())
                    .all(|(new, old)| Arc::ptr_eq(&new.0, &old.0))
                {
                    return Ok(self.clone());
                }
                Ok(Expression::new(Expr::FlatIndex(*buffer, new.into())))
            }
        }
    }
}

/// How tightly an atom binds: a cast's operand is written at this level.
const ATOM: u8 = 100;

fn is_identifier(name: &str) -> bool {
    let mut parts = name.split('.');
    let first = parts.next().unwrap_or("");
    let word = |part: &str| {
        let mut chars = part.chars();
        matches!(chars.next(), Some(c) if c.is_alphabetic() || c == '_')
            && chars.all(|c| c.is_alphanumeric() || c == '_')
    };
    match (word(first), parts.next(), parts.next()) {
        (true, None, _) => true,
        (true, Some(second), None) => word(second),
        _ => false,
    }
}

/// `name` as the reader reads a name back: bare when it is an identifier with no other meaning, else between
/// backticks (a `$0` port, a name that is also a built-in or a keyword).
pub fn spell_name(name: &str) -> Result<String> {
    if is_identifier(name) && !is_builtin(name) && !RESERVED.contains(&name) {
        return Ok(name.to_string());
    }
    if name.contains('`') || name.contains('\n') {
        return Err(Error::Value(format!(
            "the name {} has no spelling",
            python_repr(name)
        )));
    }
    Ok(format!("`{name}`"))
}

/// A literal written by its dtype: `3`, `0.5` / `2.0` / `inf`, `true`.
pub fn literal_text(lit: &Lit) -> Result<String> {
    match lit.dtype {
        LitType::Bool => Ok(if lit.value.truthy() { "true" } else { "false" }.into()),
        LitType::Int if lit.value.as_f64().fract() == 0.0 && lit.value.as_f64().is_finite() => {
            Ok(lit.value.as_int()?.to_string())
        }
        LitType::Float => Ok(float_repr(lit.value.as_f64())),
        LitType::Int => Err(Error::Value(format!(
            "the literal {} of dtype int has no spelling",
            num_repr(lit.value)
        ))),
    }
}

/// Python's `repr` of a number.
pub fn num_repr(value: Num) -> String {
    match value {
        Num::Int(v) => v.to_string(),
        Num::Float(v) => float_repr(v),
        Num::Bool(v) => if v { "True" } else { "False" }.into(),
    }
}

/// Python's `repr` of a string.
pub fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

pub mod parse;
pub mod polyhedron;
pub mod simplify;

pub use parse::*;
pub use polyhedron::{Affine, Constraint, IntegerPolyhedron};
pub use simplify::*;

/// How many blocks of `by` values the range `held` reaches into: one where every value of it has one quotient by
/// `by`.
fn divisor_blocks(held: Interval, by: i128) -> i128 {
    held.hi.div_euclid(by) - held.lo.div_euclid(by) + 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::eval_int;

    #[test]
    fn the_built_ins_and_operators_spell_as_they_always_did() {
        let builtins: Vec<&str> = Builtin::ALL.iter().map(|b| b.text()).collect();
        assert_eq!(
            builtins,
            [
                "thread_idx.x",
                "thread_idx.y",
                "thread_idx.z",
                "block_idx.x",
                "block_idx.y",
                "block_idx.z",
                "block_dim.x",
                "block_dim.y",
                "block_dim.z",
                "grid_dim.x",
                "grid_dim.y",
                "grid_dim.z",
                "warp_size",
            ]
        );
        let operators: Vec<&str> = Operation::ALL.iter().filter_map(|op| op.infix()).collect();
        assert_eq!(
            operators,
            [
                "+", "-", "*", "/", "//", "%", "<<", ">>", "&", "|", "^", "<", ">", "<=", ">=",
                "==", "!=", "&&", "||"
            ]
        );
        let literal_types: Vec<&str> = LitType::ALL.iter().map(|t| t.text()).collect();
        assert_eq!(literal_types, ["int", "float", "bool"]);
        let types: Vec<&str> = [
            Expression::var("x"),
            Expression::int(1),
            Expression::new(Expr::Builtin(Builtin::WarpSize)),
            Expression::binary(Operation::Add, Expression::var("x"), Expression::int(1)),
            Expression::call("f", Vec::new()),
            Expression::new(Expr::Ternary(
                Expression::var("c"),
                Expression::int(1),
                Expression::int(2),
            )),
            Expression::new(Expr::Cast(
                CastTarget::Known(LitType::Int),
                Expression::var("x"),
            )),
            Expression::new(Expr::FlatIndex("b".into(), Arc::from([]))),
        ]
        .iter()
        .map(|e| e.ty().text())
        .collect();
        assert_eq!(
            types,
            [
                "Var",
                "Literal",
                "Builtin",
                "Apply",
                "Apply",
                "Ternary",
                "Cast",
                "FlatIndex"
            ]
        );
    }

    fn chain(depth: usize) -> Expression {
        let mut chain = Expression::var("a");
        for _ in 0..depth {
            chain = Expression::binary(Operation::Add, chain, Expression::int(1));
        }
        chain
    }

    #[test]
    fn a_chain_too_deep_is_refused_by_its_height() {
        assert!(matches!(chain(200_000).bounded(), Err(Error::Recursion(_))));
        assert!(chain(MAX_NESTING - 1).bounded().is_ok());
        assert_eq!(chain(3).height(), 4);
    }

    #[test]
    fn a_deep_chain_drops_without_recursion() {
        drop(chain(200_000));
    }

    #[test]
    fn a_text_nesting_too_deep_is_refused() {
        let nested = format!("{}a{}", "(".repeat(5000), ")".repeat(5000));
        assert!(parse(&nested).is_err());
        assert!(parse(&format!("{}a{}", "(".repeat(50), ")".repeat(50))).is_ok());
    }

    fn int(text: &str) -> Expression {
        parse(text).unwrap()
    }

    /// `n*K + k` over the packed-weight ranges: the unpacked element offset the packed address is built from.
    const K: i64 = 4096;
    const N: i64 = 12288;
    const BLOCK: i64 = 16;

    fn packed_ctx(k_hi: i64) -> SimplifyCtx {
        SimplifyCtx::empty()
            .extend("n", Interval::new(0, i128::from(N) - 1), None)
            .extend("k", Interval::new(0, i128::from(k_hi)), None)
    }

    fn same_value(a: &Expression, b: &Expression, what: &str) {
        for nv in [0, 1, 7, 1023, N - 1] {
            for kv in [0, 1, 2, 15, 16, 4095] {
                let env = [("n", nv), ("k", kv)];
                assert_eq!(
                    eval_int(a, &env),
                    eval_int(b, &env),
                    "{what}: mismatch at n={nv} k={kv}"
                );
            }
        }
    }

    #[test]
    fn constant_quotient_chains_have_one_normal_form() {
        let ctx = SimplifyCtx::empty().extend("k", Interval::new(0, 16383), None);
        let direct = int("k / 256").simplify(&ctx).unwrap();
        for (outer, inner) in [("/", "/"), ("//", "/"), ("/", "//"), ("//", "//")] {
            let nested = int(&format!("(k {inner} 128) {outer} 2"));
            assert_eq!(nested.simplify(&ctx).unwrap(), direct);
            for k in [0, 127, 128, 255, 256, 257, 16383] {
                assert_eq!(
                    eval_int(&nested, &[("k", k)]),
                    eval_int(&direct, &[("k", k)])
                );
            }
        }
    }

    #[test]
    fn a_quotient_chain_does_not_assume_unknown_operands_are_integer_indices() {
        let nested = int("(value / 128) / 2");
        assert_eq!(nested.simplify(&SimplifyCtx::empty()).unwrap(), nested);
    }

    /// An operation over integer literals is the integer it gives, and is left as written where an `f32`, which the fold
    /// computes on, would round one of them.
    #[test]
    fn an_operation_over_integer_literals_folds_to_an_exact_integer() {
        let simple = |text: &str| int(text).simplify(&SimplifyCtx::empty()).unwrap();
        assert_eq!(simple("square(4095)"), int("16769025"));
        assert_eq!(simple("maximum(16777217, 5)"), int("16777217"));
        for kept in ["square(4097)", "abs(16777217)"] {
            assert_eq!(simple(kept), int(kept));
        }
    }

    /// A quotient rounded toward zero is the floor quotient where the ranges prove neither side negative, and takes no
    /// rule of one anywhere else.
    #[test]
    fn a_quotient_rounded_toward_zero_is_the_floor_one_of_values_from_zero_up() {
        let ctx = SimplifyCtx::empty()
            .extend("k", Interval::new(0, 255), None)
            .extend("n", Interval::new(-8, 255), None);
        let simple = |text: &str| int(text).simplify(&ctx).unwrap();
        assert_eq!(simple("trunc_divide(k, 8)"), simple("k // 8"));
        assert_eq!(simple("trunc_divide(8 * k, 8)"), int("k"));
        assert_eq!(simple("fmod(k + 512, 7)"), simple("(k + 512) % 7"));
        for kept in [
            "trunc_divide(n, 8)",
            "trunc_divide(k, n)",
            "trunc_divide(x, 1)",
            "fmod(n, 8)",
        ] {
            assert_eq!(simple(kept), int(kept));
        }
        assert_eq!(simple("trunc_divide(-7, 2)"), int("-3"));
        assert_eq!(simple("fmod(-7, 2)"), int("-1"));
    }

    #[test]
    fn the_packed_modulo_drops_the_row_axis() {
        // `((n*K + k) / 2) % (K/2)` is `k/2`: the row axis leaves the expression entirely.
        let e = int(&format!("((n * {K} + k) / 2) % {}", K / 2));
        let s = e.simplify(&packed_ctx(K - 1)).unwrap();
        assert!(
            !s.free_vars().iter().any(|v| &**v == "n"),
            "row axis survived: {}",
            s.text()
        );
        same_value(&e, &s, "packed modulo");
    }

    #[test]
    fn the_packed_quotient_is_the_row_axis() {
        let e = int(&format!("((n * {K} + k) / 2) / {}", K / 2));
        assert_eq!(
            e.simplify(&packed_ctx(K - 1)).unwrap(),
            Expression::var("n")
        );
    }

    #[test]
    fn the_scale_block_index_drops_the_row_axis() {
        let e = int(&format!("((n * {K} + k) / {BLOCK}) % {}", K / BLOCK));
        let s = e.simplify(&packed_ctx(K - 1)).unwrap();
        assert!(
            !s.free_vars().iter().any(|v| &**v == "n"),
            "row axis survived: {}",
            s.text()
        );
        same_value(&e, &s, "block-scale index");
    }

    #[test]
    fn a_row_major_flatten_of_the_packed_load_loses_its_residue() {
        // `n*(K/2) + ((n*K + k)/2) % (K/2)`: no division holds the row axis afterwards.
        let flat = int(&format!("n * {} + ((n * {K} + k) / 2) % {}", K / 2, K / 2));
        let s = flat.simplify(&packed_ctx(K - 1)).unwrap();
        assert!(!s.text().contains('%'), "residue survived: {}", s.text());
        same_value(&flat, &s, "row-major flatten");
    }

    #[test]
    fn no_range_does_not_fold_the_packed_address() {
        // Without a range the operands are not provably non-negative: the fold declines rather than commit to a
        // rounding direction it cannot justify.
        let e = int(&format!("((n * {K} + k) / 2) % {}", K / 2));
        assert_eq!(e.simplify(&SimplifyCtx::empty()).unwrap(), e);
    }

    #[test]
    fn a_signed_row_axis_does_not_fold() {
        let e = int(&format!("((n * {K} + k) / 2) % {}", K / 2));
        let signed = SimplifyCtx::empty()
            .extend("n", Interval::new(-1, i128::from(N) - 1), None)
            .extend("k", Interval::new(0, i128::from(K) - 1), None);
        assert_eq!(e.simplify(&signed).unwrap(), e);
    }

    #[test]
    fn a_wider_reduce_range_stays_value_exact() {
        let e = int(&format!("((n * {K} + k) / 2) % {}", K / 2));
        for k_hi in [K - 1, K, K + 7, 3 * K] {
            let s = e.simplify(&packed_ctx(k_hi)).unwrap();
            for nv in [0, 1, 2, 37] {
                for kv in [0, 1, (K - 1).min(k_hi), k_hi] {
                    let env = [("n", nv), ("k", kv)];
                    assert_eq!(
                        eval_int(&e, &env),
                        eval_int(&s, &env),
                        "k_hi={k_hi}: n={nv} k={kv}: {}",
                        s.text()
                    );
                }
            }
        }
    }

    #[test]
    fn a_bare_divmod_pair_recomposes() {
        let e = int("(f // 512) * 512 + f % 512");
        assert_eq!(
            e.simplify(&SimplifyCtx::empty()).unwrap(),
            Expression::var("f")
        );
    }

    #[test]
    fn a_scaled_divmod_pair_preserves_its_value() {
        // `(f/c)*(c*k) + (f%c)*k` folds to `f*k`.
        for (c, k) in [(512, 1), (64, 2), (24, 512), (8, 8)] {
            let rem = if k == 1 {
                format!("f % {c}")
            } else {
                format!("(f % {c}) * {k}")
            };
            let e = int(&format!("(f // {c}) * {} + {rem}", c * k));
            let s = e.simplify(&SimplifyCtx::empty()).unwrap();
            let spelled = s.text();
            assert!(
                !spelled.contains('%') && !spelled.contains('/'),
                "{spelled}"
            );
            for v in 0..(4 * c + 3) {
                assert_eq!(
                    eval_int(&e, &[("f", v)]),
                    eval_int(&s, &[("f", v)]),
                    "mismatch at f={v}: {spelled}"
                );
            }
        }
    }

    #[test]
    fn a_divmod_pair_inside_a_longer_chain_recomposes() {
        let e = int("row * 12288 + (f // 512) * 512 + f % 512");
        let s = e.simplify(&SimplifyCtx::empty()).unwrap();
        assert!(!s.text().contains('%'));
        for (fv, rv) in [(0, 0), (511, 1), (513, 3), (12287, 7)] {
            let env = [("f", fv), ("row", rv)];
            assert_eq!(eval_int(&e, &env), eval_int(&s, &env));
        }
    }

    #[test]
    fn mismatched_divmod_pairs_do_not_recompose() {
        for (text, values) in [
            ("(f // 512) * 512 + f % 256", vec![0, 255, 256, 511, 513]),
            ("(f // 512) * 500 + f % 512", vec![0, 511, 512, 1025]),
        ] {
            let e = int(text);
            let s = e.simplify(&SimplifyCtx::empty()).unwrap();
            for v in values {
                assert_eq!(eval_int(&e, &[("f", v)]), eval_int(&s, &[("f", v)]));
            }
            assert!(
                s.text().contains('%'),
                "{text} must not recompose: {}",
                s.text()
            );
        }
        let s = int("(f // 64) * 64 + g % 64")
            .simplify(&SimplifyCtx::empty())
            .unwrap();
        assert!(s.text().contains('%'));
    }

    #[test]
    fn the_constant_fold_refuses_what_overflows_an_integer() {
        let least = Num::Int(i64::MIN);
        assert!(apply_binop(Operation::Divide, least, Num::Int(-1)).is_err());
        assert!(apply_binop(Operation::Remainder, least, Num::Int(-1)).is_err());
        assert!(apply_binop(Operation::LeftShift, Num::Int(3), Num::Int(62)).is_err());
        assert_eq!(
            apply_binop(Operation::LeftShift, Num::Int(3), Num::Int(2)).ok(),
            Some(Num::Int(12))
        );
        assert_eq!(
            apply_binop(Operation::Remainder, Num::Int(-7), Num::Int(3)).ok(),
            Some(Num::Int(2))
        );
    }

    #[test]
    fn integer_rewrites_decline_rather_than_overflow() {
        // 2^62 * 4 leaves i64: the product is not folded, the affine form is refused, and evaluation reports it.
        let huge = parse("(a * 4611686018427387904) * 4").unwrap();
        let simplified = huge.simplify(&SimplifyCtx::empty()).unwrap();
        assert!(simplified.as_literal().is_none(), "{}", simplified.text());
        assert!(
            simplified.text().contains("4611686018427387904"),
            "{}",
            simplified.text()
        );
        assert!(affine_form(&huge, &|name| name == "a").is_none());
        let env = HashMap::from([(Name::from("a"), Num::Int(1))]);
        assert!(simplified.eval(&env).is_err());
    }

    #[test]
    fn floats_print_as_python_does() {
        for (value, text) in [
            (0.125, "0.125"),
            (2.0, "2.0"),
            (1e-6, "1e-06"),
            (1e30, "1e+30"),
            (1.5e16, "1.5e+16"),
            (123456789012345.0, "123456789012345.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (-0.5, "-0.5"),
            (1e16, "1e+16"),
            (f64::INFINITY, "inf"),
            (-1e30, "-1e+30"),
            (100.0, "100.0"),
            (1.0 / 3.0, "0.3333333333333333"),
        ] {
            assert_eq!(float_repr(value), text, "{value}");
        }
    }

    #[test]
    fn text_reads_back() {
        for text in [
            "a5 / 128 * 128 + a6",
            "(a0 + 1) * 4",
            "x < 2 ? y : z",
            "(int)in0",
            "(int)(a + 1)",
            "`model.layers.0.weight`[a0, a1]",
            "exp(a0 - 1) + -1",
            "-inf",
            "true",
            "thread_idx.x * 2",
            "(float)(-1)",
        ] {
            let e = parse(text).unwrap_or_else(|err| panic!("{text}: {err}"));
            assert_eq!(e.text(), text);
        }
    }

    #[test]
    fn literals_fold() {
        let ctx = SimplifyCtx::empty();
        let e = parse("(3 + 4) * 2 - 1").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "13");
        // An inexact quotient of integers is the field's class's to fold (an index floors it, a value makes it a
        // float), so the simplifier, which knows no class, leaves it; an exact one is the integer.
        let e = parse("7 / 2").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "7 / 2");
        let e = parse("8 / 2").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "4");
        let e = parse("1.5 + 1").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "2.5");
        let e = parse("3 < 4").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "1");
    }

    #[test]
    fn ranges_decide_comparisons_and_divisions() {
        let ctx = SimplifyCtx::empty()
            .extend("i", Interval::new(0, 7), None)
            .extend("k", Interval::new(0, 1), None);
        let e = parse("i < 8").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "1");
        let e = parse("(i * 2 + k) / 2").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "i");
        let e = parse("(i * 2 + k) % 2").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "k");
        let e = parse("i / 2 * 2 + i % 2").unwrap().simplify(&ctx).unwrap();
        assert_eq!(e.text(), "i");
    }

    /// The whole divisors that every value of a dividend has to spare stand outside it: `(5 - k) / 2` is
    /// `(3 - k) / 2 + 1`.
    #[test]
    fn the_constant_of_a_dividend_keeps_no_divisor_to_spare() {
        let ctx = SimplifyCtx::empty().extend("k", Interval::new(0, 3), None);
        let digit = |op, from: i64| {
            let rest = Expression::binary(
                Operation::Subtract,
                Expression::int(from),
                Expression::var("k"),
            );
            Expression::binary(op, rest, Expression::int(2))
        };
        let form = |e: Expression| e.simplify(&ctx).unwrap();
        assert_eq!(
            form(digit(Operation::Remainder, 5)),
            form(digit(Operation::Remainder, 3))
        );
        let one_on = Expression::binary(
            Operation::Add,
            digit(Operation::Divide, 3),
            Expression::int(1),
        );
        assert_eq!(form(digit(Operation::Divide, 5)), form(one_on));
    }

    #[test]
    fn the_range_of_a_select_follows_its_test() {
        let ctx = SimplifyCtx::empty()
            .extend("a", Interval::new(0, 7), None)
            .extend("b", Interval::new(0, 15), None);
        let range = |text: &str| parse(text).unwrap().range(&ctx);
        // A guarded coordinate starts at zero on the branch under `a >= 3`, and a padded one takes its pad.
        assert_eq!(range("a >= 3 ? a - 3 + b : 0"), Some(Interval::new(0, 19)));
        assert_eq!(
            range("(a < 4 ? b : 0) * 3 + a % 2"),
            Some(Interval::new(0, 46))
        );
        // A clamp stays under its bound, and a clamp of a clamp is decided by the first one's range.
        assert_eq!(range("a < 4 ? a : 0"), Some(Interval::new(0, 3)));
        assert_eq!(range("4 > a ? a + 2 : 0"), Some(Interval::new(0, 5)));
        assert_eq!(
            parse("(a < 4 ? a : 0) + 4 < 10 && 2 <= (a < 4 ? a : 0) + 4 ? (a < 4 ? a : 0) + 2 : 0")
                .unwrap()
                .simplify(&ctx)
                .unwrap(),
            parse("(a < 4 ? a : 0) + 2")
                .unwrap()
                .simplify(&ctx)
                .unwrap()
        );
        // Both sides of a conjunction hold on the branch it guards; a test that fails says nothing of them.
        assert_eq!(
            range("2 <= a && a < 6 ? a - 2 : 9"),
            Some(Interval::new(0, 9))
        );
        assert_eq!(range("2 <= a || b < 3 ? 1 : a"), Some(Interval::new(0, 1)));
        // A branch no value reaches adds nothing, and a branch of no known range leaves none.
        assert_eq!(range("a < 9 ? a : 100"), Some(Interval::new(0, 7)));
        assert_eq!(range("a < 4 ? c : 0"), None);
        // A row read from its end.
        assert_eq!(range("-(a + 2) + 9"), Some(Interval::new(0, 7)));
    }

    #[test]
    fn a_range_is_exact_where_its_ends_are_values_the_expression_takes() {
        let ctx = SimplifyCtx::empty()
            .extend("a", Interval::new(0, 7), None)
            .extend("b", Interval::new(0, 15), None);
        let exact = |text: &str| parse(text).unwrap().exact_range(&ctx);
        // The least and the largest value over every cell, taken one by one.
        let taken = |text: &str| {
            let expression = parse(text).unwrap();
            let values: Vec<i128> = (0..8)
                .flat_map(|a| (0..16).map(move |b| (a, b)))
                .map(|(a, b)| {
                    let at = HashMap::from([
                        (Name::from("a"), Num::Int(a)),
                        (Name::from("b"), Num::Int(b)),
                    ]);
                    expression.eval(&at).unwrap().as_int().unwrap() as i128
                })
                .collect();
            Interval::new(*values.iter().min().unwrap(), *values.iter().max().unwrap())
        };
        // A clamp, a pad on both sides, a guarded offset, a clamp inside a flat index, a test of a clamp, of a
        // quotient, of a flat index and of two names, a quotient or a remainder of them, and the digits of one
        // name.
        for text in [
            "a < 4 ? a : 0",
            "a < 4 ? 0 : a - 4",
            "a >= 3 ? a - 3 + b : 0",
            "2 <= a && a < 6 ? a - 2 : 0",
            "2 <= a && a < 6 ? 0 : a",
            "16 * (a / 2) + (b < 8 ? b : 0) + 8",
            "(a < 4 ? a : 0) + 4 < 6 ? (a < 4 ? a : 0) + 2 : 0",
            "(3 == a ? b : 0) < 9 ? 3 == a ? b : 0 : 0",
            "2 == b / 4 ? a : 0",
            "3 <= 16 * a + b ? 16 * a + b - 3 : 0",
            "a < b ? a : 0",
            "3 == a ? 0 : a",
            "(16 * a + b) / 3",
            "b % 4 + 4 * a",
            "(a + 16) % 32",
            "(a + 6) % 8",
            "(3 == a ? b : 0) % 4",
            "32 * (b / 4) + b % 4 + 4",
            "4 * (b / 8) + b / 4 % 2",
            "(3 * b) % 4",
        ] {
            assert_eq!(exact(text), Some(taken(text)), "{text}");
        }
        // The analysis cannot tell: parts that move apart with a name both read.
        for text in ["b / 2 - b / 4", "a * (7 - a)"] {
            assert_eq!(exact(text), None, "{text}");
            assert!(parse(text).unwrap().range(&ctx).is_some(), "{text}");
        }
        // A loop that runs as far as an outer one has come takes its range where the outer one is not read with it.
        let inner = ctx.extend("c", Interval::new(0, 8), Some(parse("a + 2").unwrap()));
        let exact = |text: &str| parse(text).unwrap().exact_range(&inner);
        assert_eq!(exact("c < 4 ? c : 0"), Some(Interval::new(0, 3)));
        assert_eq!(exact("c + b"), Some(Interval::new(0, 23)));
        assert_eq!(exact("c + a"), None);
        // A symbolic size bounds a name that takes no range.
        let symbolic = ctx.extend("s", Interval::new(0, 1 << 30), Some(parse("n").unwrap()));
        assert_eq!(parse("s < 4 ? s : 0").unwrap().exact_range(&symbolic), None);
    }

    #[test]
    fn a_name_holding_a_backtick_has_no_text() {
        let err = Expression::var("a`b").try_text().unwrap_err();
        assert!(
            matches!(&err, Error::Value(message) if message.contains("no spelling")),
            "{err}"
        );
    }

    fn var_name(e: &Expression) -> Option<&str> {
        e.as_var().map(|name| &**name)
    }

    /// The mapping that sends the placeholder of axis `d` to the variable `to`.
    fn placeholder_to(d: usize, to: &str) -> HashMap<Name, Expression> {
        HashMap::from([(
            Name::from(format!("{PLACEHOLDER_PREFIX}{d}")),
            Expression::var(to),
        )])
    }

    #[test]
    fn a_placeholder_is_named_by_the_prefix() {
        assert_eq!(
            var_name(&Expression::placeholder(0)),
            Some(format!("{PLACEHOLDER_PREFIX}0").as_str())
        );
        assert_eq!(
            var_name(&Expression::placeholder(3)),
            Some(format!("{PLACEHOLDER_PREFIX}3").as_str())
        );
    }

    #[test]
    fn substitute_replaces_a_variable() {
        let result = Expression::placeholder(0).substitute(&placeholder_to(0, "row"));
        assert_eq!(var_name(&result), Some("row"));
    }

    #[test]
    fn substitute_passes_an_unmapped_variable() {
        let result = Expression::placeholder(1).substitute(&placeholder_to(0, "row"));
        assert_eq!(
            var_name(&result),
            Some(format!("{PLACEHOLDER_PREFIX}1").as_str())
        );
    }

    #[test]
    fn substitute_leaves_a_literal_alone() {
        let e = Expression::int(5);
        assert_eq!(e.substitute(&HashMap::new()), e);
    }

    #[test]
    fn substitute_rewrites_a_binary_expression() {
        let e = Expression::binary(
            Operation::Add,
            Expression::placeholder(0),
            Expression::int(7),
        );
        let result = e.substitute(&placeholder_to(0, "row"));
        let Some((op, left, right)) = result.as_binary() else {
            panic!("not a binary expression: {result}");
        };
        assert_eq!(op, Operation::Add);
        assert_eq!(var_name(left), Some("row"));
        assert_eq!(right.literal_value(), Some(Num::Int(7)));
    }

    #[test]
    fn substitute_rewrites_a_ternary() {
        let p0 = Expression::placeholder(0);
        let cond = Expression::binary(Operation::Less, p0.clone(), Expression::int(64));
        let wrapped = Expression::binary(Operation::Subtract, p0.clone(), Expression::int(64));
        let e = Expression::new(Expr::Ternary(cond, p0, wrapped));
        let result = e.substitute(&placeholder_to(0, "col"));
        let Expr::Ternary(_, if_true, if_false) = &*result else {
            panic!("not a ternary: {result}");
        };
        assert_eq!(var_name(if_true), Some("col"));
        assert!(
            matches!(if_false.as_binary(), Some((Operation::Subtract, ..))),
            "{if_false}"
        );
    }
}
