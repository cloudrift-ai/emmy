//! The folds: a select whose branches bind one value, a condition its test decides and conditions side by side that
//! test the same thing, a literal into the expressions that read it, an operation on its neutral value, and a value
//! nothing reads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::selects::{choice, spliced};
use super::simplify::literal_as;
use super::{
    AffineTerms, affine_node, affine_sum, affine_terms, assign, calls, with_bodies, without_accum,
};
use crate::Name;
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression, LitType, SimplifyCtx};
use crate::numbering::Key;
use crate::statement::*;
use crate::types::{given_types, literal_binding, type_under, value_types};

// --- folds ----------------------------------------------------------------------------------------------

/// The infinities a body spells, and the names that may hold one: what decides where a sum is an infinity.
///
/// A value a kernel loads or computes is taken to be finite, so an infinity added to it is that infinity, and nothing
/// over it is nothing. An infinity the body spells is no such value: it keeps its exact arithmetic, so a name it may
/// reach is never taken to be finite.
pub(crate) struct Infinities(HashMap<Name, [bool; 2]>);

impl Infinities {
    pub(crate) fn of(body: &Body) -> Infinities {
        let mut held = Infinities(HashMap::new());
        let stmts = body.iter_stmts();
        // A state may be read ahead of its update, so what a name may hold is read until nothing is added.
        loop {
            let mut grown = false;
            for stmt in &stmts {
                let (name, signs) = match &**stmt {
                    Statement::Let(a) => (a.name, held.signs(&a.value)),
                    Statement::Assign(a) => (a.name, held.signs(&a.value)),
                    Statement::Select(a) => {
                        let picked = a.branches.iter().map(|branch| held.held(branch.value));
                        (a.name, picked.fold([false; 2], either))
                    }
                    // The larger of two values is minus infinity only where a seed of its own is, which none is.
                    Statement::Accum(a) => {
                        let [minus, plus] = held.signs(&a.value);
                        let signs = match a.op.known() {
                            Some(Operation::Maximum) => [false, plus],
                            Some(Operation::Minimum) => [minus, false],
                            _ => [minus || plus; 2],
                        };
                        (a.name, signs)
                    }
                    // What a subroutine spells is not read here.
                    Statement::Call(_) | Statement::Recur(_) => {
                        for name in stmt.defines() {
                            held.0.insert(name, [true; 2]);
                        }
                        continue;
                    }
                    _ => continue,
                };
                let before = held.held(name);
                let signs = either(before, signs);
                grown |= signs != before;
                held.0.insert(name, signs);
            }
            if !grown {
                return held;
            }
        }
    }

    fn held(&self, name: Name) -> [bool; 2] {
        self.0.get(&name).copied().unwrap_or_default()
    }

    /// Whether `value` may be minus infinity, and whether it may be infinity, by what the body spells.
    fn signs(&self, value: &Expression) -> [bool; 2] {
        match &**value {
            Expr::Var(name) => self.held(*name),
            Expr::Literal(lit) => {
                let value = lit.value.as_f64();
                [value == f64::NEG_INFINITY, value == f64::INFINITY]
            }
            _ => {
                let mut signs = value.children().into_iter().map(|child| self.signs(&child));
                match value.operation() {
                    Some((op, _)) if op.info().copies => signs.fold([false; 2], either),
                    Some((Operation::Where, _)) => signs.skip(1).fold([false; 2], either),
                    _ => [signs.any(|[minus, plus]| minus || plus); 2],
                }
            }
        }
    }

    /// The literal `value` is whatever it reads: a sum that adds an infinity is that infinity where no term may hold the
    /// other, and no times a value, or nothing over it, is nothing.
    pub(crate) fn literal(&self, value: &Expression) -> Option<Expression> {
        let (op, args) = value.operation()?;
        if !affine_node(op, args, ExprClass::Value) {
            return nothing_over(value);
        }
        let sum = affine_terms(value, ExprClass::Value);
        let against = |(by, term): &(f64, Expression)| {
            let [minus, plus] = self.signs(term);
            let same = (sum.offset > 0.0) == (*by > 0.0);
            by.is_infinite() || if same { minus } else { plus }
        };
        if sum.offset.is_nan() || (sum.offset.is_infinite() && !sum.terms.iter().any(against)) {
            return Some(Expression::float(sum.offset));
        }
        constant(sum)
    }
}

/// Nothing, where `value` is nothing over a value.
fn nothing_over(value: &Expression) -> Option<Expression> {
    let (Operation::Divide, [over, by]) = value.operation()? else {
        return None;
    };
    let nothing = over.as_literal()?.value.as_f64() == 0.0 && by.as_literal().is_none();
    nothing.then(|| over.clone())
}

/// The literal `sum` spells, where every term of it cancels or is taken no times.
fn constant(sum: AffineTerms) -> Option<Expression> {
    Some(affine_sum(sum, &|_| Key::None)).filter(|sum| sum.as_literal().is_some())
}

fn either(one: [bool; 2], other: [bool; 2]) -> [bool; 2] {
    [one[0] || other[0], one[1] || other[1]]
}

/// An operation on its neutral value is its other operand, the larger of a value and itself is the value, and a whole
/// number rounded is itself: `0.0 + x`, `1.0 * x`, `max(-inf, x)`, `max(x, x)`, the floor of an integer. The type must
/// stay what it is. A float literal makes an operation over integers a float one, and a typed constant gives it its
/// width, so an operation another type comes of stays as written. So does one over a value whose type nothing says (a
/// load ahead of the join). A value that is a literal whatever it reads ([`Infinities::literal`]) is that literal, at the
/// type it computes at.
pub fn fold_neutral_operands(body: &Body) -> Body {
    // The names bound to a constant: one with a type of its own is not spelled into its readers.
    let mut constants: HashMap<Name, f64> = HashMap::new();
    for stmt in body.iter_stmts() {
        if let Statement::Let(let_) = &*stmt
            && let Expr::Literal(lit) = &*let_.value
        {
            constants.insert(let_.name, lit.value.as_f64());
        }
    }
    let literal = |e: &Expression| match &**e {
        Expr::Literal(lit) => Some(lit.value.as_f64()),
        Expr::Var(name) => constants.get(name).copied(),
        _ => None,
    };
    let kept = |e: &Expression| other_operand(e, &literal);
    fn any(e: &Expression, kept: &dyn Fn(&Expression) -> Option<Expression>) -> bool {
        kept(e).is_some() || e.children().iter().any(|child| any(child, kept))
    }
    let infinities = Infinities::of(body);
    let folds = |stmt: &Arc<Statement>| {
        matches!(&**stmt, Statement::Assign(a)
            if any(&a.value, &kept)
                || infinities.literal(&a.value).is_some())
    };
    if !body.iter_stmts().iter().any(folds) {
        return body.clone();
    }
    let types = value_types(body);
    fn fold(
        e: &Expression,
        kept: &dyn Fn(&Expression) -> Option<Expression>,
        types: &HashMap<Name, DType>,
    ) -> Expression {
        let e = e.map_children(&mut |child| fold(child, kept, types));
        let value = kept(&e).filter(|value| one_type(value, &e, types));
        value.unwrap_or(e)
    }
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Assign(a)
                if let Some(value) = infinities.literal(&a.value)
                    && let Some(dtype) = a.dtype.or_else(|| type_under(&a.value, &types)) =>
            {
                literal_as(a.name, &value, Some(dtype))
            }
            Statement::Assign(a) if folds(stmt) => {
                assign(&a.name, fold(&a.value, &kept, &types), a.dtype)
            }
            _ => stmt.clone(),
        })
    })
}

/// `body` with every value and every total saying its type, where its operands give it one, and every whole-number
/// branch of a choice at the choice's type. The first step of the operations: a rule that gives a statement other operands then
/// leaves its type what it was, and one that writes a statement says the type. A copy says a type only where it
/// converts, so placement reads through any other. A value of integer literals alone says none: a literal is a number
/// its reader gives a type, whatever 32 bits hold.
pub(crate) fn state_types(body: &Body) -> Body {
    let types = value_types(body);
    let mut bare: HashSet<Name> = HashSet::new();
    body.walk(&mut |here| {
        if let Statement::Assign(Assign {
            name,
            value,
            dtype: None,
        })
        | Statement::Let(Let {
            name,
            value,
            dtype: None,
        }) = &**here.stmt()
            && value.free_vars().iter().all(|read| bare.contains(read))
            && types.get(name) == Some(&DType::I32)
        {
            bare.insert(*name);
        }
    });
    let mut taken = calls::names(body);
    spliced(body, &mut |stmt| match &**stmt {
        // A sum of f16 values said to be wider computes at f32, and an operation inside it at its own type. Its f16
        // operands are converted ahead of it and an f16 operation inside it is a value of its own, so no spelling of the
        // sum computes a part of it at another type.
        Statement::Assign(a)
            if a.dtype.is_some_and(|dtype| dtype != DType::F16)
                && type_under(&a.value, &types) == Some(DType::F16)
                && let Some((op, args)) = a.value.operation()
                && affine_node(op, args, ExprClass::Value) =>
        {
            let mut out = Vec::new();
            let mut wide = |operand: &Expression| {
                if type_under(operand, &types) != Some(DType::F16) || operand.as_literal().is_some()
                {
                    return operand.clone();
                }
                let read = match operand.as_var() {
                    Some(read) => *read,
                    None => {
                        let part = super::definitions::fresh(&a.name, &mut taken);
                        out.push(assign(&part, operand.clone(), None));
                        part
                    }
                };
                let to = super::definitions::fresh(&read, &mut taken);
                out.push(assign(&to, Expression::var(&read), Some(DType::F32)));
                Expression::var(&to)
            };
            let operands = args.iter().map(&mut wide).collect();
            out.push(assign(&a.name, Expression::apply(op, operands), a.dtype));
            Some(Body::new(out))
        }
        Statement::Assign(a) => {
            let known = || types.get(&a.name).filter(|_| !bare.contains(&a.name));
            let own = a.dtype.or_else(|| known().copied());
            let copied = |name: Name| types.get(&name).copied() == own;
            let dtype = own.filter(|_| !a.value.as_var().is_some_and(|read| copied(*read)));
            (dtype != a.dtype).then(|| Body::new(vec![assign(&a.name, a.value.clone(), dtype)]))
        }
        // What a total of values of no known type is follows from them, where its loop has one trip.
        Statement::Accum(a) if a.dtype.is_none() && type_under(&a.value, &types).is_some() => {
            let dtype = Some(*types.get(&a.name)?);
            let said = Statement::Accum(Accum { dtype, ..a.clone() });
            Some(Body::new(vec![Arc::new(said)]))
        }
        Statement::Select(select) => {
            let dtype = *types.get(&select.name)?;
            let other = |name: Name| {
                types
                    .get(&name)
                    .is_some_and(|held| held.is_whole() && *held != dtype)
            };
            let mixed = select.branches.iter().any(|b| other(b.value));
            mixed.then(|| {
                let branches = select.branches.iter();
                let arms = branches.map(|b| (b.select.clone(), Expression::var(&b.value)));
                choice(select.name, arms, dtype, &types, &mut taken)
            })
        }
        _ => None,
    })
}

/// `body` with no value and no total saying the type its operands give it anyway, the last step of the operations: what
/// a source says of a type that follows is no other form.
pub(crate) fn drop_computed_types(body: &Body) -> Body {
    let given = given_types(body);
    body.map_stmts(&mut |stmt| {
        let given = given.get(&Arc::as_ptr(stmt));
        Some(match &**stmt {
            _ if given.is_none() || stmt.dtype() != given => stmt.clone(),
            Statement::Assign(a) => assign(&a.name, a.value.clone(), None),
            Statement::Accum(a) => Arc::new(Statement::Accum(Accum {
                dtype: None,
                ..a.clone()
            })),
            _ => stmt.clone(),
        })
    })
}

/// The operand an operation is: the other one where one is its neutral value, either of two equal ones of an operation
/// that picks one, and the one of an operation that rounds it. `literal` gives the number an operand is, and
/// [`one_type`] says whether the types let the operation be it.
fn other_operand(
    e: &Expression,
    literal: &dyn Fn(&Expression) -> Option<f64>,
) -> Option<Expression> {
    let (op, args) = e.operation()?;
    let [one, other] = args else {
        return args.first().filter(|_| op.info().rounds).cloned();
    };
    let neutral = |e: &Expression| literal(e).is_some_and(|value| op.info().neutral == Some(value));
    match () {
        _ if op.info().selecting && one == other => Some(one.clone()),
        _ if neutral(one) => Some(other.clone()),
        _ if neutral(other) => Some(one.clone()),
        _ => None,
    }
}

/// Whether `value`, an operand `e` is, computes at the type `e` does, where both are known, and holds whole numbers
/// where `e` rounds it.
fn one_type(value: &Expression, e: &Expression, types: &HashMap<Name, DType>) -> bool {
    let rounds = e.operation().is_some_and(|(op, _)| op.info().rounds);
    type_under(value, types)
        .is_some_and(|dtype| type_under(e, types) == Some(dtype) && (dtype.is_whole() || !rounds))
}

/// `e`, an operation on literals and names, as the literal or the name it is whatever the names hold.
pub(crate) fn settled(
    e: &Expression,
    infinities: &Infinities,
    types: &HashMap<Name, DType>,
) -> Option<Expression> {
    let number = |e: &Expression| e.as_literal().map(|lit| lit.value.as_f64());
    let other = || other_operand(e, &number).filter(|value| one_type(value, e, types));
    infinities.literal(e).or_else(other)
}

/// A `Select` whose branches all bind one value is a copy of it, at the type of the select.
pub fn fold_trivial_selects(body: &Body) -> Body {
    let mut types: Option<HashMap<Name, DType>> = None;
    body.map_stmts(&mut |stmt| {
        if let Statement::Select(s) = &**stmt
            && let value = s.branches[0].value
            && s.branches.iter().all(|b| b.value == value)
        {
            let types = types.get_or_insert_with(|| value_types(body));
            let own = types
                .get(&s.name)
                .filter(|own| types.get(&value) != Some(own));
            return Some(assign(&s.name, Expression::var(&value), own.copied()));
        }
        Some(stmt.clone())
    })
}

/// Every condition whose test is a literal replaced by the side it takes, and every run of conditions side by side
/// that test the same thing one condition holding their bodies in order, where none has another side and none ahead
/// defines a name the test reads. The statements stand in a scope other than their own: a body the optimized form
/// takes has a name of its own for every binding, so none collides. A register tile's epilogue guards each element
/// of a row by the same test, and one condition makes the test once and computes once what the stores share.
pub fn fold_conditions(body: &Body) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    for stmt in body.stmts() {
        let nested = stmt.nested();
        let stmt = if nested.is_empty() {
            stmt.clone()
        } else {
            with_bodies(stmt, nested.iter().map(fold_conditions).collect())
        };
        let Statement::Cond(cond) = &*stmt else {
            out.push(stmt);
            continue;
        };
        if let Expr::Literal(decided) = &*cond.cond {
            let side = if decided.value.truthy() {
                &cond.body
            } else {
                &cond.else_body
            };
            out.extend(side.stmts().iter().cloned());
            continue;
        }
        if let Some(Statement::Cond(last)) = out.last().map(|last| &**last)
            && last.cond == cond.cond
            && last.else_body.is_empty()
            && cond.else_body.is_empty()
            && !cond
                .cond
                .free_vars()
                .iter()
                .any(|name| last.body.definitions().contains_key(name))
        {
            let joined = [last.body.stmts(), cond.body.stmts()].concat();
            let joined = Statement::Cond(Cond {
                body: Body::new(joined),
                ..last.clone()
            });
            *out.last_mut().expect("a condition stands last") = Arc::new(joined);
            continue;
        }
        out.push(stmt);
    }
    body.rebuilt(out)
}

/// The literal `value` is: the sum it is, or, where its operands `read` a literal now, what the operation gives of it.
fn literal_of(value: &Expression, read: bool) -> Option<Expression> {
    let sum = constant(affine_terms(value, ExprClass::Value));
    if sum.is_some() || !read {
        return sum;
    }
    let inner = value.map_children(&mut |child| match child.operation() {
        Some(_) => literal_of(child, true).unwrap_or_else(|| child.clone()),
        None => child.clone(),
    });
    nothing_over(&inner).or_else(|| {
        let given = inner.simplify_as(&SimplifyCtx::empty(), ExprClass::Value);
        given.ok().filter(|value| value.as_literal().is_some())
    })
}

/// The totals of the loop `stmt` that fold nothing but the neutral element of their operation, from that element, each
/// bound to the element: a sum of zeros is zero, however many of them the loop walks. An operation a kernel seeds with a
/// stand-in for its neutral element (a maximum, from `-1e30`) folds to the stand-in there, and is left as it is.
fn neutral_totals(stmt: &Arc<Statement>) -> Vec<(Name, Arc<Statement>)> {
    let Statement::Loop(l) = &**stmt else {
        return Vec::new();
    };
    let total = |inner: &Arc<Statement>| {
        let Statement::Accum(a) = &**inner else {
            return None;
        };
        let op = a.op.known().filter(|_| l.seed && a.base.is_none())?;
        let neutral = op.info().neutral.filter(|by| op.seed() == Some(*by))?;
        let folded = a.value.as_literal()?.value.as_f64();
        if folded != neutral || without_accum(stmt, a.name).is_none() {
            return None;
        }
        let total = Let {
            name: a.name,
            value: Expression::float(neutral),
            dtype: a.dtype,
        };
        Some((a.name, Arc::new(Statement::Let(total))))
    };
    l.body.stmts().iter().filter_map(total).collect()
}

/// Every `Let` of a float literal at the default precision, or of an integer literal with no declared width, spelled
/// into the expressions that read it, in its scope and the scopes under it: a constant is a literal, not a binding.
/// The `Let` stays until nothing reads it. A whole number or a boolean of another type is one to a conversion to a float
/// alone. What the literals make a literal is one to the readers behind it, so a chain
/// of any length settles at once.
pub fn inline_literals(body: &Body) -> Body {
    type Held = HashMap<Name, Expression>;
    fn scope(body: &Body, env: &Held, whole: &Held) -> Body {
        let (mut env, mut whole) = (env.clone(), whole.clone());
        let mut out = Vec::new();
        for stmt in body.stmts() {
            let given = stmt;
            let mut stmt = if env.is_empty() {
                stmt.clone()
            } else {
                Statement::substitute(stmt, &env)
            };
            let nested = stmt.nested();
            if !nested.is_empty() {
                stmt = with_bodies(
                    &stmt,
                    (nested.iter().map(|child| scope(child, &env, &whole))).collect(),
                );
            }
            for name in stmt.defines() {
                env.remove(&name);
                whole.remove(&name);
            }
            for (name, total) in neutral_totals(&stmt) {
                if let Some((name, value)) = literal_binding(&total) {
                    env.insert(*name, value.clone());
                }
                out.push(total);
                let left = without_accum(&stmt, name);
                stmt = left.expect("a neutral total is read behind its loop alone");
            }
            if !stmt.nested().is_empty() && stmt.nested().iter().all(Body::is_empty) {
                continue;
            }
            if let Statement::Assign(made) = &*stmt
                && made.value.operation().is_some()
                && let Some(value) = literal_of(&made.value, !Arc::ptr_eq(given, &stmt))
            {
                stmt = literal_as(made.name, &value, made.dtype);
            }
            if let Statement::Assign(made) = &*stmt
                && made.dtype.is_some_and(|dtype| dtype.is_float())
                && let Some(value) = made.value.as_var().and_then(|read| whole.get(read))
            {
                stmt = literal_as(made.name, value, made.dtype);
            }
            // A float literal is an f32 whether its binding says so or not: it says so.
            if let Statement::Let(held) = &*stmt
                && held.dtype.is_none()
                && (held.value.as_literal()).is_some_and(|lit| lit.dtype == LitType::Float)
            {
                stmt = Arc::new(Statement::Let(Let {
                    dtype: Some(DType::F32),
                    ..held.clone()
                }));
            }
            if let Some((name, value)) = literal_binding(&stmt) {
                env.insert(*name, value.clone());
            } else if let Statement::Let(held) = &*stmt
                && (held.value.as_literal()).is_some_and(|lit| lit.dtype != LitType::Float)
            {
                whole.insert(held.name, held.value.clone());
            }
            out.push(stmt);
        }
        body.rebuilt(out)
    }
    scope(body, &Held::new(), &Held::new())
}

/// A `where` whose test is a literal is the operand it takes, as a ternary of a literal test is its branch and a
/// select keeps the one branch a point reaches: `where(false, -inf, x)` is `x`. The test is a literal in place, or a
/// name a `Let` binds to one, which is what a mask leaves where a test above it decides every cell.
pub fn fold_literal_wheres(body: &Body) -> Body {
    fn scope(body: &Body, env: &HashMap<Name, bool>) -> Body {
        let mut env = env.clone();
        let mut out = Vec::new();
        for stmt in body.stmts() {
            let mut stmt = stmt.clone();
            let nested = stmt.nested();
            if !nested.is_empty() {
                stmt = with_bodies(
                    &stmt,
                    nested.iter().map(|child| scope(child, &env)).collect(),
                );
            }
            if let Statement::Assign(held) = &*stmt
                && let Some((crate::elementwise::Operation::Where, [test, yes, no])) =
                    held.value.operation()
            {
                let told = match test.as_var() {
                    Some(name) => env.get(name).copied(),
                    None => test.literal_value().map(|value| value.truthy()),
                };
                if let Some(told) = told {
                    let taken = if told { yes } else { no };
                    stmt = assign(&held.name, taken.clone(), held.dtype);
                }
            }
            for name in stmt.defines() {
                env.remove(&name);
            }
            if let Statement::Let(let_) = &*stmt
                && let Some(value) = let_.value.literal_value()
            {
                env.insert(let_.name, value.truthy());
            }
            out.push(stmt);
        }
        body.rebuilt(out)
    }
    scope(body, &HashMap::new())
}

/// Every name read anywhere in `body`, counted: SSA reads and expression variables, less a statement's own definitions.
pub(crate) fn read_counts(body: &Body, exposed: &HashSet<Name>) -> HashMap<Name, usize> {
    let mut counts: HashMap<Name, usize> = exposed.iter().map(|name| (*name, 1)).collect();
    body.walk(&mut |here| {
        let stmt = here.stmt();
        // Every occurrence counts: a value an expression reads twice is read twice. A name a statement reads through
        // no expression (a store's value, a reduction's own state) counts once.
        let own: HashSet<Name> = stmt.defines().into_iter().collect();
        let mut here: HashMap<Name, usize> = HashMap::new();
        fn occurrences(e: &Expression, out: &mut HashMap<Name, usize>) {
            match &**e {
                Expr::Var(name) => *out.entry(*name).or_default() += 1,
                _ => (**e).each_child(&mut |child| occurrences(child, out)),
            }
        }
        for expression in stmt.expressions() {
            occurrences(&expression, &mut here);
        }
        for name in stmt.deps() {
            here.entry(name).or_insert(1);
        }
        for (name, count) in here {
            if !own.contains(&name) {
                *counts.entry(name).or_default() += count;
            }
        }
        // A statement that stays whatever reads it and updates a name in place (a cross-thread combine merging its
        // states) reads that name's value; the definition filter above would drop the value it merges.
        if !is_droppable_pure(stmt) {
            for name in stmt.updates() {
                *counts.entry(name).or_default() += 1;
            }
        }
    });
    counts
}

pub(crate) fn is_droppable_pure(stmt: &Statement) -> bool {
    match stmt {
        Statement::Load(_) => stmt.is_pure(),
        // A call reads its subroutine's value and a `Recur` the recurrence's: neither does anything else.
        Statement::Accum(_)
        | Statement::Assign(_)
        | Statement::Call(_)
        | Statement::Init(_)
        | Statement::Let(_)
        | Statement::Recur(_)
        | Statement::Select(_) => true,
        _ => false,
    }
}

/// Drop every pure statement whose values nothing reads, and a loop or branch left with no statement. A body that
/// stores nothing is a fragment whose values are all its reader's, so nothing is dropped from it.
pub fn drop_unread_values(body: &Body) -> Body {
    if body.writes().is_empty() {
        return body.clone();
    }
    let mut stmts = body.clone();
    loop {
        let reads = read_counts(&stmts, &HashSet::new());
        let mut dropped = false;
        stmts = stmts.map_stmts(&mut |stmt| {
            let unread = is_droppable_pure(stmt)
                && !stmt
                    .defines()
                    .iter()
                    .any(|name| reads.get(name).is_some_and(|c| *c > 0));
            let nested = stmt.nested();
            if unread || (!nested.is_empty() && nested.iter().all(|b| b.is_empty())) {
                dropped = true;
                return None;
            }
            Some(stmt.clone())
        });
        if !dropped {
            return stmts;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{drop_unread_values, fold_literal_wheres, inline_literals};
    use crate::identity::canonicalize_identity;
    use crate::normalize::testing::*;
    use crate::normalize::{normalize_body, optimize_body};

    /// An assignment states a type only where the value computes at another, so a copy at the type of what it copies is
    /// that value.
    #[test]
    fn a_type_a_value_computes_at_is_not_stated() {
        let normal = |product: &str, copy: &str| {
            let given = format!(
                "for j in 0..5:
  f32 y = load Y[j]
  {product} w = y * y
  {copy} z = copy(w)
  f32 q = exp(z)
  O[j] = q"
            );
            text(&normalize_body(&body(&given)).unwrap())
        };
        let plain = "for a0 in 0..5:
  f32 in0 = load Y[a0]
  v0 = in0 * in0
  v1 = exp(v0)
  O[a0] = v1";
        assert_eq!(normal("f32", "f32"), plain);
        let narrowed = normal("f32", "f16");
        assert!(narrowed.contains("f16 v1 = v0"), "{narrowed}");
        assert!(narrowed.contains("f32 v2 = exp(v1)"), "{narrowed}");
    }

    /// An infinity added to a value is that infinity, so a mask added to the scores is the scores filled by it. An
    /// infinity the body spells keeps its exact arithmetic: a value it may reach is not taken to be finite.
    #[test]
    fn a_sum_with_an_infinity_is_that_infinity_over_finite_values_alone() {
        let normal = |lines: &str| {
            let given = format!(
                "for i in 0..8:
  for j in 0..8:
    f32 x = load X[i, j]
    let f32 low = -inf
    let f32 none = 0.0
{lines}
    O[i, j] = y"
            );
            text(&normalize_body(&body(&given)).unwrap())
        };
        let filled = normal("    y = select:\n      low when i < j\n      x when true");
        let mask = "    k = select:\n      low when i < j\n      none when true\n";
        assert_eq!(normal(&format!("{mask}    y = x + k")), filled);
        // Two masks of one sign are one infinity, and a sum takes the choice in whatever else it adds.
        let twice =
            "    h = select:\n      low when j < 2\n      none when true\n    y = x + k + h";
        let twice = normal(&format!("{mask}{twice}"));
        assert!(
            twice.contains("in0 when a0 - a1 + 1 > 0 && a1 - 1 > 0"),
            "{twice}"
        );
        let shifted = normal(&format!("{mask}    y = 2.0 * x + k - 3.0"));
        assert_eq!(shifted.matches("select:").count(), 1, "{shifted}");
        assert!(shifted.contains("v1 when a0 - a1 + 1 > 0"), "{shifted}");
        assert!(!normal("    y = x + low").contains("load"));
        // Where the mask is minus infinity the sum is no number.
        let met = normal(&format!("{mask}    y = x + k + inf"));
        assert!(met.contains("= nan"), "{met}");
        // Multiplied out, an infinity times a sum could be a sum of two of opposite signs.
        let spread = normal("    f32 z = load Z[i]\n    y = -inf * (x + z)");
        assert_eq!(spread.matches("inf").count(), 1, "{spread}");
    }

    /// A chain of products from zero is zero however long it is, read in one pass; from a load it is none.
    #[test]
    fn a_chain_of_products_from_zero_is_zero_at_any_length() {
        let chain = |start: &str| {
            let mut given = format!("for j in 0..5:\n  {start}\n");
            for k in 0..300 {
                let next = k + 1;
                given += &format!("  f32 x{k} = load X[{k}, j]\n  f32 s{next} = s{k} * x{k}\n");
            }
            let given = format!("{given}  f32 y = load Y[j]\n  f32 z = y + s300\n  O[j] = z");
            text(&normalize_body(&body(&given)).unwrap())
        };
        let copied = "for a0 in 0..5:\n  f32 in0 = load Y[a0]\n  O[a0] = in0";
        assert_eq!(chain("let f32 s0 = 0.0"), copied);
        assert!(chain("f32 s0 = load Z[j]").contains("load X"));
    }

    /// A combine that stays because one of its states is read still merges every state it holds, so each state's
    /// accumulator stays though nothing reads that state after the combine.
    #[test]
    fn a_where_of_a_literal_test_is_the_operand_it_takes() {
        let folded = text(&fold_literal_wheres(&body(
            "
for i in 0..4:
  x = load X[i]
  let bool no = false
  let bool yes = true
  a = where(no, -inf, x)
  b = where(yes, x, -inf)
  c = where(x, 1.0, 2.0)
  out[i] = a
  other[i] = b
  third[i] = c
",
        )));
        assert!(folded.contains("  a = x\n"), "{folded}");
        assert!(folded.contains("  b = x\n"), "{folded}");
        // A test that is data keeps its `where`.
        assert!(folded.contains("c = where(x, 1.0, 2.0)"), "{folded}");
    }

    #[test]
    fn a_state_a_combine_merges_keeps_its_accumulator() {
        let given = body(
            "Tile(axes=(m in 0..4, _lane in 0..32)):\n  for k in 0..16:\n    x = load X[m, k]\n    a <- add(a, x) over k\n\
             \x20   y = load Y[m, k]\n    b <- add(b, y) over k\n\
             \x20 WarpShuffle(state=(a, b), state_b=(a__o, b__o), length=32):\n    combine_states:\n\
             \x20     a = a + a__o\n      b = b + b__o\n  O[m] = b",
        );
        let out = text(&optimize_body(&given).unwrap());
        assert!(out.contains("a <- add(a, x)"), "{out}");
    }

    #[test]
    fn a_typed_zero_added_to_a_value_of_its_type_is_that_value() {
        let sum = |load: &str, zero: &str| {
            let given = format!(
                "for a0 in 0..4:\n  let i64 v0 = {zero}\n  {load}in0 = load position[0]\n  v1 = in0 + v0\n  out[a0] = v1"
            );
            text(&normalize_body(&body(&given)).unwrap())
        };
        // The load says it is as wide as the zero: the sum is the load.
        assert!(!sum("i64 ", "0").contains(" + "), "{}", sum("i64 ", "0"));
        // A load that says no type, or another one, is widened by the zero's: the sum stays.
        assert!(sum("", "0").contains("in0 + v0"), "{}", sum("", "0"));
        assert!(
            sum("i32 ", "0").contains("in0 + v0"),
            "{}",
            sum("i32 ", "0")
        );
        // A typed constant that is no zero is no fold.
        assert!(
            sum("i64 ", "3").contains("in0 + v0"),
            "{}",
            sum("i64 ", "3")
        );
    }

    #[test]
    fn an_operation_on_its_neutral_value_is_its_other_operand() {
        let seen = |dtype: &str, value: &str| {
            text(&normalize_body(&body(&format!(
                "for j in 0..8:\n  {dtype}x = load X[j]\n  m = {value}\n  v = exp(m)\n  out[j] = v"
            )))
            .unwrap())
        };
        let plain = seen("f32 ", "x");
        for value in [
            "0.0 + x",
            "1.0 * x",
            "maximum(x, x)",
            "minimum(x, x)",
            "maximum(-inf, x)",
        ] {
            assert_eq!(seen("f32 ", value), plain, "{value}");
        }
        assert!(seen("f32 ", "maximum(0.0, x)").contains("maximum("));
        // A float literal makes an operation over integers a float one, and one over a value of no type says nothing.
        for dtype in ["i32 ", ""] {
            assert!(seen(dtype, "1.0 * x").contains("1.0 * "), "{dtype}");
        }
    }

    #[test]
    fn a_run_of_one_test_is_one_condition_with_the_bodies_in_order() {
        // Two stores under one test are one condition; a test that reads a name the first body defines, another
        // side, or a statement between keeps the conditions apart.
        let given = body(
            "if i < n:\n  x = load a[i]\n  o[i] = x\nif i < n:\n  y = load a[i + 1]\n  o[i + 1] = y\n\
             if i + 1 < n:\n  z = load a[i + 2]\n  o[i + 2] = z",
        );
        assert_eq!(
            text(&optimize_body(&given).unwrap()),
            "if i < n:\n  x = load a[i]\n  o[i] = x\n  y = load a[i + 1]\n  o[i + 1] = y\n\
             if i + 1 < n:\n  z = load a[i + 2]\n  o[i + 2] = z"
        );
        let apart = body(
            "x = load a[i]\nif i < n:\n  o[i] = x\nelse:\n  o[i + 1] = x\nif i < n:\n  o[i + 2] = x",
        );
        assert_eq!(text(&optimize_body(&apart).unwrap()), text(&apart));
    }

    #[test]
    fn a_decided_condition_is_its_one_side() {
        let given = body("x = load a[0]\nif 1:\n  o[0] = x\nif 0:\n  o[1] = x\nelse:\n  o[2] = x");
        assert_eq!(
            text(&optimize_body(&given).unwrap()),
            "x = load a[0]\no[0] = x\no[2] = x"
        );
    }

    #[test]
    fn unread_values_leave_with_everything_only_they_read() {
        // A dropped value leaves its operands unread in turn: one call drops the whole chain.
        let chain = ["y = load Y[i]", "a = exp(y)", "b = exp(a)", "c = exp(b)"];
        let kept = ["x = load X[i]", "O[i] = x"];
        let looped =
            |parts: &[&str]| body(&format!("for i in 0..8:\n{}", indented(&parts.join("\n"))));
        assert_eq!(
            drop_unread_values(&looped(&[chain.as_slice(), kept.as_slice()].concat())),
            looped(&kept)
        );
    }

    /// The normal form of a loop that reads `v` from `x` and `s` from `y`, then runs `lines`.
    fn normal_of(lines: &[&str]) -> String {
        let mut spelled = vec![
            "for i in 0..8:".to_string(),
            "  v = load x[i]".to_string(),
            "  s = load y[i]".to_string(),
        ];
        spelled.extend(lines.iter().map(|line| format!("  {line}")));
        text(&normalize_body(&body(&spelled.join("\n"))).unwrap())
    }

    #[test]
    fn one_key_softmax_weight_folds_to_a_float_one() {
        // `v * (exp(s - s) / exp(s - s))`: the difference is zero, its exponential one, the quotient one — a float one,
        // kept as `1.0 * v`, since it is what makes the product a float operation over an integer `v`.
        assert_eq!(
            normal_of(&[
                "z = subtract(s, s)",
                "u = exp(z)",
                "w = divide(u, u)",
                "o = multiply(v, w)",
                "O[i] = o"
            ]),
            "for a0 in 0..8:\n  in0 = load x[a0]\n  v0 = 1.0 * in0\n  O[a0] = v0"
        );
    }

    #[test]
    fn a_constant_read_by_a_write_keeps_its_statement() {
        assert_eq!(
            normal_of(&["z = subtract(s, s)", "u = exp(z)", "O[i] = u"]),
            "let f32 v0 = 1.0\nfor a0 in 0..8:\n  O[a0] = v0"
        );
    }

    #[test]
    fn a_typed_constant_is_not_read_through() {
        // A stamped dtype is a rounding the program performed: the literal keeps it, and nothing computes past it.
        assert_eq!(
            normal_of(&[
                "z = subtract(s, s)",
                "u = exp(z)",
                "f16 h = copy(u)",
                "o = multiply(v, h)",
                "O[i] = o"
            ]),
            "let f16 v0 = 1.0\nfor a0 in 0..8:\n  in0 = load x[a0]\n  v1 = in0 * v0\n  O[a0] = v1"
        );
    }

    #[test]
    fn a_score_nothing_reads_takes_its_dot_product_with_it() {
        // A one-key softmax weight is `1` whatever the score, so the scaled score, the dot product that fed it and
        // the loop that summed it reach no output: normalization drops them all, and keeps the stores.
        let normal = normalize_body(&body(
            "
      for i in 0..8:
        for k in 0..4:
          q = load Q[i, k]
          kk = load K[i, k]
          qk = multiply(q, kk)
          acc <- add(acc, qk) over k
        let f32 scale = 0.125
        s = multiply(acc, scale)
        z = subtract(s, s)
        w = exp(z)
        v = load V[i]
        o = multiply(v, w)
        O[i] = o
            ",
        ))
        .unwrap();
        assert_eq!(
            text(&normal),
            "for a0 in 0..8:\n  in0 = load V[a0]\n  f32 v0 = 1.0 * in0\n  O[a0] = v0"
        );
    }

    /// A loop that reads `x` from `X`, runs `lines` and stores `o`.
    fn affine_body(lines: &[&str]) -> crate::body::Body {
        let mut spelled = vec!["for i in 0..8:".to_string(), "  x = load X[i]".to_string()];
        spelled.extend(lines.iter().map(|line| format!("  {line}")));
        spelled.push("  O[i] = o".to_string());
        body(&spelled.join("\n"))
    }

    fn affine_normal(lines: &[&str]) -> String {
        text(&normalize_body(&affine_body(lines)).unwrap())
    }

    /// The normal form of `O[i] = coefficient * X[i]`.
    fn scaled(coefficient: &str) -> String {
        format!("for a0 in 0..8:\n  in0 = load X[a0]\n  v0 = {coefficient} * in0\n  O[a0] = v0")
    }

    const COPY: &str = "for a0 in 0..8:\n  in0 = load X[a0]\n  O[a0] = in0";

    /// Every spelling of a scale by a float literal is one body, and the literal the fold took is dropped; `x + x`
    /// is the integer scale, another body, since an integer coefficient keeps an integer operand integer.
    #[test]
    fn every_spelling_of_a_scale_is_one_body_in_its_literal_domain() {
        let twice = affine_body(&["o = add(x, x)"]);
        let scaled_by_two = affine_body(&["let f32 c = 2.0", "o = multiply(x, c)"]);
        let halved = affine_body(&["let f32 c = 0.5", "o = divide(x, c)"]);
        assert_eq!(text(&normalize_body(&twice).unwrap()), scaled("2"));
        for spelling in [&scaled_by_two, &halved] {
            assert_eq!(text(&normalize_body(spelling).unwrap()), scaled("2.0"));
        }
        let key = |body: &crate::body::Body| canonicalize_identity(body, false, None).unwrap().key;
        assert_eq!(key(&scaled_by_two), key(&halved));
        assert_ne!(key(&twice), key(&scaled_by_two));
        assert_ne!(
            key(&twice),
            key(&affine_body(&["let f32 c = 3.0", "o = multiply(x, c)"]))
        );
    }

    #[test]
    fn a_division_by_a_literal_is_the_product_by_its_reciprocal() {
        assert_eq!(
            affine_normal(&["let f32 c = 4.0", "o = divide(x, c)"]),
            scaled("0.25")
        );
        assert_eq!(
            affine_normal(&["let f32 c = 0.25", "o = multiply(x, c)"]),
            scaled("0.25")
        );
        assert_eq!(
            affine_normal(&["let f32 c = 1.0", "o = divide(x, c)"]),
            scaled("1.0"),
            "a division by a float one keeps the float literal"
        );
    }

    #[test]
    fn a_division_by_a_literal_with_an_inexact_reciprocal_stays_a_division() {
        let three = affine_normal(&["let f32 c = 3.0", "o = divide(x, c)"]);
        assert!(three.contains("in0 / 3.0"), "{three}");
        assert_ne!(
            three,
            affine_normal(&["let f32 c = 0.3333333333333333", "o = multiply(x, c)"])
        );
    }

    #[test]
    fn a_select_whose_branches_bind_one_value_is_that_value() {
        assert_eq!(
            affine_normal(&["o = select:", "  x when i < i", "  x when i < i"]),
            COPY
        );
    }

    #[test]
    fn a_sum_of_zeros_is_zero_and_a_sum_of_anything_else_stays() {
        let reader = "for i in 0..4:\n  x = load a[i]\n  y = x + s\n  out[i] = y";
        let zeros = body(&format!(
            "for k in 0..8:\n  s <- add(s, 0.0) over k\n{reader}"
        ));
        let seen = text(&inline_literals(&zeros));
        assert!(
            seen.starts_with("let s = 0.0\n") && !seen.contains("<- add"),
            "{seen}"
        );
        // The normal form reads the zero where it was summed.
        let normal = text(&normalize_body(&zeros).unwrap());
        assert!(
            !normal.contains("<- add") && !normal.contains("for a1"),
            "{normal}"
        );
        for kept in [
            "s <- add(s, 1.0) over k",
            "s <- maximum(s, 0.0) over k",
            "s <- multiply(s, 0.0) over k",
        ] {
            let other = body(&format!("for k in 0..8:\n  {kept}\n{reader}"));
            assert_eq!(inline_literals(&other), other, "{kept}");
        }
    }

    /// An operation over literals folds to what the operation gives at the type it computes at: integers wrap and keep
    /// every digit, an integer a float operation reads is the `f32` it is there, and a value holds what its type holds.
    #[test]
    fn an_operation_over_literals_folds_at_the_type_it_computes_at() {
        let normal = |given: &str| text(&normalize_body(&body(given)).unwrap());
        for (given, value) in [
            ("i64 v = 9007199254740993 - 1", "9007199254740992"),
            ("i64 v = 1099511627779 * 16777217", "1099561959427"),
            ("i64 v = 9223372036854775807 + 1", "-9223372036854775808"),
            ("f32 v = 50331651 / 3", "16777218.0"),
            ("f32 v = 7 / 2", "3.5"),
            ("bool v = 16777217 == 16777216.0", "1"),
            ("bool v = 16777217 > 16777216.0", "0"),
            ("i32 a = 2147483652 + 1\nbool v = a < 100", "1"),
            (
                "i32 a = 2147483647\ni32 b = a + 1\ni64 v = b + 1",
                "-2147483647",
            ),
        ] {
            let seen = normal(&format!("{given}\nO[] = v"));
            assert!(seen.contains(&format!("v0 = {value}\n")), "{given}: {seen}");
        }
        for (given, value) in [
            // A constant is what its type holds of it.
            (
                "f32 x = load A[]\nu8 a = 255 + 1\nv = where(a, x, 2.0)",
                "f32 v0 = 2.0",
            ),
            (
                "i64 x = load A[]\nu8 a = 299 + 1\ni64 v = x + a",
                "u8 v0 = 44",
            ),
            // A literal nobody gave a type is a number, whatever 32 bits hold.
            (
                "i64 x = load A[]\ni64 v = x + 3000000000 * 3",
                "in0 + 9000000000",
            ),
            (
                "i64 x = load A[]\na = 3000000000 + 1\nv = maximum(x, a)",
                "maximum(3000000001, in0)",
            ),
            // A sum of whole numbers no coefficient holds is left as it is written.
            (
                "i64 x = load A[]\ni64 v = x + 9007199254740993 + 2",
                "in0 + 9007199254740993 + 2",
            ),
            (
                "i64 x = load A[]\ni64 v = x * 9007199254740993 * 3",
                "in0 * 9007199254740993 * 3",
            ),
        ] {
            let seen = normal(&format!("{given}\nO[] = v"));
            assert!(seen.contains(value), "{given}: {seen}");
        }
    }
}
