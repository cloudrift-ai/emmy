//! The order of a pure fragment's statements, the one spelling of a value under names as they stand, and the affine
//! form of a sum. What ordered and named a whole kernel, so that its form could be hashed, is gone.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::{AffineRole, Operation};
use crate::expr::{Expr, ExprClass, Expression, LitType, true_quotient};
use crate::field::Rewriter;
use crate::numbering::{Key, spelled_key, value_numbers};
use crate::order::{ordering_constraints_within, topological_sort};
use crate::statement::*;
use crate::types::{computes, type_under, value_types};
use crate::{Name, Result};

// --- the canonical order --------------------------------------------------------------------------------

/// A fragment's statements in the canonical order, its names as they stand: dependency-valid, then by what each gives.
/// Nothing is renamed or dropped, so a pure fragment with named results (a lambda's body) keeps them. Statements that are
/// alike but for their buffers stand in the order of what is computed from them, and what the buffers are called decides
/// only where that is alike too. What its values are called decides nothing. `outer` are the names the fragment's reader binds (a lambda's parameters), in its order: a read of one
/// ahead of its first binding in the fragment reads the outer one. A body whose statements wait on each other has no
/// order, and is an error.
pub fn fragment_order(body: &Body, outer: &[Name]) -> Result<Body> {
    if body.len() < 2 {
        return Ok(body.clone());
    }
    // What each statement gives where the names it reads from outside are what `named` says of each, and a buffer is
    // what `buffer` says.
    let given = |named: &HashMap<Name, Name>, buffer: &dyn Fn(&Name) -> Key| {
        let body = body.map_each(&mut |stmt| Statement::rename(stmt, named));
        let numbers = value_numbers(&body, buffer);
        let given = (0..body.len()).map(|index| Key::Num(numbers.statement(&body.at(index))));
        given.collect::<Vec<Key>>()
    };
    // A name the reader binds is told by its place. One it does not bind is told by none at first, and then by where
    // the fragment reads it.
    let bound = places(outer.iter());
    let all = places(outer.iter().chain(body.free()));
    let mut unbound = bound.clone();
    for name in body.free() {
        unbound.entry(*name).or_insert_with(|| Name::new("_"));
    }
    // Each decides in full, its integers too, before the next one is read. One key ranks every shape ahead of every
    // integer, so there the names of the buffers would order `x[i]` and `y[i + 1]` ahead of their indices.
    let incoming = ordering_constraints_within(body, true, &outer.iter().copied().collect());
    let alike = given(&unbound, &|_| Key::None);
    let mut priorities = vec![alike.clone()];
    if alike.iter().collect::<HashSet<_>>().len() < alike.len() {
        priorities.push(computed_from(&alike, &incoming));
    }
    priorities.push(given(&unbound, &spelled_key));
    if all.len() > bound.len() + 1 {
        priorities.push(given(&all, &|_| Key::None));
    }
    let rank = |index: usize| -> Vec<Key> {
        priorities
            .iter()
            .map(|given| given[index].clone())
            .collect()
    };
    let order = body.topological_permutation(&incoming, Some(&rank))?;
    Ok(body.rebuilt(
        order
            .into_iter()
            .map(|index| body.stmts()[index].clone())
            .collect(),
    ))
}

/// What is computed from each statement, by what each gives: the statements that wait on it, near and far, in one order.
fn computed_from(given: &[Key], incoming: &[HashSet<usize>]) -> Vec<Key> {
    let mut after: Vec<HashSet<usize>> = vec![HashSet::new(); given.len()];
    let mut ahead = incoming.to_vec();
    // Each statement that waits on nothing left hands its own readers to what it waited on.
    let mut left: Vec<usize> = (0..given.len()).collect();
    while !left.is_empty() {
        let read: HashSet<usize> = left
            .iter()
            .flat_map(|at| ahead[*at].iter().copied())
            .collect();
        let (last, rest): (Vec<usize>, Vec<usize>) = left.iter().partition(|at| !read.contains(at));
        if last.is_empty() {
            break;
        }
        for at in last {
            let mut behind = after[at].clone();
            behind.insert(at);
            for source in std::mem::take(&mut ahead[at]) {
                after[source].extend(&behind);
            }
        }
        left = rest;
    }
    let sorted = |behind: &HashSet<usize>| {
        let mut keys: Vec<Key> = behind.iter().map(|at| given[*at].clone()).collect();
        keys.sort();
        Key::Tuple(keys)
    };
    after.iter().map(sorted).collect()
}

/// Each of `names` with the place it is first met at, spelled so that two places sort as their numbers do.
fn places<'a>(names: impl Iterator<Item = &'a Name>) -> HashMap<Name, Name> {
    let mut places = HashMap::new();
    for name in names {
        let next = places.len();
        (places.entry(*name)).or_insert_with(|| Name::new(&format!("{next:06}")));
    }
    places
}

/// Every expression of `stmt` in canonical form, each in the coefficient domain its field's class declares
/// (`Index`: integer coefficients, exact over coordinates; `Value`: float), its operands ranked by their `places`.
fn canonical_fields(
    stmt: &Arc<Statement>,
    types: &HashMap<Name, DType>,
    places: &HashMap<Name, Name>,
) -> Arc<Statement> {
    struct Canonical<'a> {
        types: &'a HashMap<Name, DType>,
        places: &'a HashMap<Name, Name>,
        said: Option<DType>,
    }
    impl Rewriter for Canonical<'_> {
        fn expression(&mut self, roles: Roles, expression: &Expression) -> Expression {
            let class = class_of(roles).unwrap_or(ExprClass::Value);
            let said = self.said.filter(|_| class == ExprClass::Value);
            value_canonical(expression, class, self.types, self.places, said)
        }
    }
    // An assignment that says its type may compute its outermost operation at it ([`computes`]).
    let said = match &**stmt {
        Statement::Assign(assign) => computes(assign, types),
        _ => None,
    };
    let new = stmt.rewrite_fields(&mut Canonical {
        types,
        places,
        said,
    });
    if new.same(stmt) {
        stmt.clone()
    } else {
        Arc::new(new)
    }
}

/// The test that holds where `test` fails, where `test` is the start of a range of an integer: a choice of two reads
/// the end of a range, never the start of the rest, so `3 <= i ? b : a` is `i < 3 ? a : b`. A test of two floats has no
/// such complement, so only an index is read so.
fn turned(test: &Expression, class: ExprClass) -> Option<Expression> {
    let (Operation::LessEqual, [start, i]) = test.operation()? else {
        return None;
    };
    (class == ExprClass::Index)
        .then(|| Expression::apply(Operation::Less, vec![i.clone(), start.clone()]))
}

/// A value's canonical form: comparisons as `<` and `<=`, a commutative node's operands by rank, every sum in
/// affine form — its terms `coefficient * operand` collected through additions, subtractions, negations and literal
/// factors or divisors, like terms merged, zero terms dropped, the terms by the rank of their operands and the
/// literal offset last. The reassociation of a sum is the exactness every reduce schedule already takes; a
/// literal divisor becomes its reciprocal only where that is exact, since a division's rounding is the division
/// knob's.
fn value_canonical(
    e: &Expression,
    class: ExprClass,
    types: &HashMap<Name, DType>,
    places: &HashMap<Name, Name>,
    said: Option<DType>,
) -> Expression {
    let rank = &|name: &Name| Key::Str(*places.get(name).unwrap_or(name));
    let e = e.map_children(&mut |child| value_canonical(child, class, types, places, None));
    if let Expr::Ternary(test, if_true, if_false) = &*e
        && let Some(end) = turned(test, class)
    {
        return Expression::new(Expr::Ternary(end, if_false.clone(), if_true.clone()));
    }
    let Some((op, args)) = e.operation() else {
        return e;
    };
    // A quotient of two integer literals that does not divide exactly is the class's to fold, ahead of the affine
    // form that would carry it as a term: an index floors it, a value computes it as the float the promotion makes
    // it (`(x - x + 3) / 2` over f32 is `1.5`).
    if op == Operation::Divide
        && let [left, right] = args
        && let (Some(l), Some(r)) = (left.int_literal(), right.int_literal())
        && r != 0
    {
        return match class {
            ExprClass::Index => Expression::int((l as f64 / r as f64).floor() as i64),
            ExprClass::Value => Expression::float(true_quotient(l, r)),
        };
    }
    if affine_node(op, args, class) {
        let form = affine_terms(&e, class);
        // A sum of a type the body does not say is spelled as one whose types are not known.
        let typed = (class == ExprClass::Value).then_some(types);
        return match typed.and_then(|types| Some((types, said.or_else(|| type_under(&e, types))?)))
        {
            Some((types, sum)) => {
                let narrow = |term: &Expression| {
                    type_under(term, types).is_some_and(|own| own.is_whole() && own != sum)
                };
                spelled_sum(
                    form,
                    rank,
                    Some(SumType {
                        dtype: sum,
                        narrow: &narrow,
                    }),
                )
            }
            None => affine_sum(form, rank),
        };
    }
    if let [left, right] = args {
        // A remainder by one is zero and a floor division by one is its dividend for integers — an index is one; a
        // value's operand may be a float, whose `x % 1` is its fraction and `x // 1` its floor, so a value keeps both
        // (the simplifier folds them for a dividend under loop ranges; this is the index read through a bare name).
        if class == ExprClass::Index && right.int_literal() == Some(1) {
            match op {
                Operation::Remainder => return Expression::int(0),
                Operation::FloorDivide => return left.clone(),
                _ => {}
            }
        }
        let (mut op, mut left, mut right) = (op, left.clone(), right.clone());
        if matches!(op, Operation::Greater | Operation::GreaterEqual)
            && let Some(mirrored) = op.mirror()
        {
            op = mirrored;
            std::mem::swap(&mut left, &mut right);
        }
        if op.info().commutative && ranked(&right, rank) < ranked(&left, rank) {
            std::mem::swap(&mut left, &mut right);
        }
        return Expression::apply(op, vec![left, right]);
    }
    e
}

/// The key of a name no statement of the body defines: after every defined one.
pub fn unranked() -> Key {
    Key::tuple([Key::Int(3), Key::str("")])
}

/// The rank a value sub-expression sorts by: a name's operand rank, then literals, built-ins and nodes by their text.
fn ranked(e: &Expression, rank: &dyn Fn(&Name) -> Key) -> Key {
    match &**e {
        // Two operands of one rank (two loads of buffers the numbering keys alike) order by the names the order gave
        // them; a name the order did not rank (an axis) keeps its place, which the binding order decided.
        Expr::Var(name) => {
            let key = rank(name);
            if key == unranked() {
                Key::tuple([key, Key::None])
            } else {
                Key::tuple([key, Key::Str(*name)])
            }
        }
        Expr::Literal(lit) => Key::tuple([Key::Int(4), Key::Literal(lit.value)]),
        Expr::Builtin(builtin) => Key::tuple([Key::Int(5), Key::str(builtin.text())]),
        _ => {
            let head = e.operation().map_or_else(
                || e.ty().text().to_string(),
                |(op, _)| op.text().to_string(),
            );
            Key::tuple([
                Key::Int(6),
                Key::str(&head),
                Key::Tuple(
                    e.children()
                        .iter()
                        .map(|child| ranked(child, rank))
                        .collect(),
                ),
            ])
        }
    }
}

/// The terms of an affine tree, `coefficient * operand` each, and its literal offset. A quotient folds into a
/// reciprocal scale only by a float literal whose reciprocal is exact (`affine_node`); any other stays a term.
#[derive(Clone)]
pub struct AffineTerms {
    pub terms: Vec<(f64, Expression)>,
    pub offset: f64,
    /// Whether a float literal fed a coefficient or the offset: then every whole-number coefficient and offset the
    /// sum spells stays a float literal, and the operation keeps the float dtype the literal gave it.
    pub float: bool,
}

/// Whether an operation node is a node of the affine form in `class`'s coefficient domain: a sum, a difference, a
/// negation, a product with a literal factor, and for a value a quotient by a float literal whose reciprocal is exact
/// (a power of two). An `Index` folds integer literals alone and no quotient, since integer division floors; any
/// other quotient by a literal keeps its own rounding, which the division knob decides, and a product of two values
/// or a quotient by a value is an operation like any other.
pub fn affine_node(op: Operation, args: &[Expression], class: ExprClass) -> bool {
    let literal = |index: usize| {
        matches!(args.get(index).map(|a| &**a), Some(Expr::Literal(lit))
            if lit.dtype != LitType::Bool && (class == ExprClass::Value || lit.dtype == LitType::Int))
    };
    match op.info().affine {
        Some(AffineRole::Sum | AffineRole::Difference | AffineRole::Negation) => true,
        Some(AffineRole::Scale) => literal(0) || literal(1),
        Some(AffineRole::Quotient) => {
            class == ExprClass::Value && args.get(1).is_some_and(exact_reciprocal)
        }
        None => false,
    }
}

/// Whether `divisor` is a float literal whose reciprocal is exact and normal in `f32`: `±2^k` for `|k| <= 126`.
fn exact_reciprocal(divisor: &Expression) -> bool {
    let Expr::Literal(lit) = &**divisor else {
        return false;
    };
    let value = lit.value.as_f64();
    lit.dtype == LitType::Float
        && value != 0.0
        && value.is_finite()
        && value.abs().log2().fract() == 0.0
        && value.abs().log2().abs() <= 126.0
}

/// Whether `form` adds anything up: it has more than one term, or one beside an offset.
fn adds(form: &AffineTerms) -> bool {
    form.terms.len() + usize::from(form.offset != 0.0) > 1
}

/// Every whole number below it, of either sign, a coefficient and an offset hold exactly.
const PAST_F64: f64 = 9007199254740992.0;

/// The affine form's terms: collected through additions, subtractions, negations and literal factors or divisors. A sum
/// of whole numbers whose coefficients and constants may pass what a coefficient holds is one term, itself.
pub fn affine_terms(e: &Expression, class: ExprClass) -> AffineTerms {
    fn collect(
        e: &Expression,
        scale: f64,
        class: ExprClass,
        out: &mut AffineTerms,
        reach: &mut f64,
    ) {
        if let Expr::Literal(lit) = &**e
            && lit.dtype != LitType::Bool
            && (class == ExprClass::Value || lit.dtype == LitType::Int)
        {
            let value = scale * lit.value.as_f64();
            out.offset += value;
            *reach += value.abs();
            out.float |= lit.dtype == LitType::Float;
            return;
        }
        if let Some((op, args)) = e.operation()
            && affine_node(op, args, class)
        {
            match (op.info().affine, args) {
                (Some(AffineRole::Sum), [a, b]) => {
                    collect(a, scale, class, out, reach);
                    collect(b, scale, class, out, reach);
                    return;
                }
                (Some(AffineRole::Difference), [a, b]) => {
                    collect(a, scale, class, out, reach);
                    collect(b, -scale, class, out, reach);
                    return;
                }
                (Some(AffineRole::Negation), [a]) => {
                    collect(a, -scale, class, out, reach);
                    return;
                }
                (Some(AffineRole::Scale), [a, b]) => {
                    let factor =
                        [(a, b), (b, a)].into_iter().find_map(
                            |(operand, literal)| match &**literal {
                                Expr::Literal(lit) if lit.dtype != LitType::Bool => {
                                    Some((operand, lit))
                                }
                                _ => None,
                            },
                        );
                    if let Some((operand, lit)) = factor {
                        let factor = lit.value.as_f64();
                        out.float |= lit.dtype == LitType::Float;
                        // An infinity times a sum is not the sum of its products: two of those can be infinities of
                        // opposite signs.
                        if factor.is_infinite() && adds(&affine_terms(operand, class)) {
                            let whole = vec![Expression::float(f64::INFINITY), operand.clone()];
                            let whole = Expression::apply(Operation::Multiply, whole);
                            out.terms.push((scale * factor.signum(), whole));
                            return;
                        }
                        collect(operand, scale * factor, class, out, reach);
                        return;
                    }
                }
                (Some(AffineRole::Quotient), [a, b]) => {
                    if let Expr::Literal(lit) = &**b {
                        out.float = true;
                        collect(a, scale / lit.value.as_f64(), class, out, reach);
                        return;
                    }
                }
                _ => {}
            }
        }
        out.terms.push((scale, e.clone()));
        *reach += scale.abs();
    }
    let mut out = AffineTerms {
        terms: Vec::new(),
        offset: 0.0,
        float: false,
    };
    // What the magnitudes of the coefficients and the constants add up to: no partial sum of them is larger.
    let mut reach = 0.0;
    collect(e, 1.0, class, &mut out, &mut reach);
    if !out.float && reach >= PAST_F64 {
        out.terms = vec![(1.0, e.clone())];
        out.offset = 0.0;
        return out;
    }
    out.terms = like_terms(out.terms);
    out
}

/// `terms`, each once: like terms merge, and a coefficient that cancels drops its term.
fn like_terms(terms: Vec<(f64, Expression)>) -> Vec<(f64, Expression)> {
    let mut merged: Vec<(f64, Expression)> = Vec::with_capacity(terms.len());
    for (coefficient, term) in terms {
        match merged.iter_mut().find(|(_, t)| *t == term) {
            Some(entry) => entry.0 += coefficient,
            None => merged.push((coefficient, term)),
        }
    }
    merged.retain(|(c, _)| *c != 0.0);
    merged
}

/// The sum an affine form spells, its terms the added ahead of the subtracted and by `rank` among each: the one
/// spelling every reader that takes a sum apart and puts it back uses.
pub fn affine_sum(form: AffineTerms, rank: &dyn Fn(&Name) -> Key) -> Expression {
    spelled_sum(form, rank, None)
}

/// The type a sum computes at, as the body says it, and which of its terms compute at a type of their own: whole
/// numbers of another type than the sum.
#[derive(Clone, Copy)]
struct SumType<'a> {
    dtype: DType,
    narrow: &'a dyn Fn(&Expression) -> bool,
}

/// [`affine_sum`] of a sum computed at the type `typed` says. With no such word, every term of a sum a float literal
/// feeds may compute at a type of its own.
fn spelled_sum(
    form: AffineTerms,
    rank: &dyn Fn(&Name) -> Key,
    typed: Option<SumType>,
) -> Expression {
    let narrow = typed.map(|sum| sum.narrow);
    let AffineTerms {
        terms,
        offset,
        float,
    } = form;
    // A whole-number coefficient or offset is spelled as the integer when no float literal fed the sum: `x + x` is
    // `2 * x`, and integer arithmetic over coordinates stays integer. Once a float literal fed it, every literal the
    // sum spells is a float (`2.0 * x`, `x - 8.0`, `2.0 * x + 2.0 * y` for `x + x + 2.0 * y`): the literal is what
    // makes an operation over integer operands a float one, and an integer in its place would compute `code - 8` at
    // the code's width. A sum that would spell no literal at all (`1.0 * x`, `x + 0.0`, `x - 8.0 + 8.0`) keeps one on
    // its first term, `1.0 * x`, for the same reason.
    let literal = |value: f64| {
        if !float && value.fract() == 0.0 && value.abs() < PAST_F64 {
            Expression::int(value as i64)
        } else {
            Expression::float(value)
        }
    };
    let mut merged = like_terms(terms);
    // What the sum adds ahead of what it subtracts, so it opens with a negation only when it adds nothing. The terms
    // of each by rank: two of them are two operands, so no coefficient is left to order by.
    merged.sort_by_cached_key(|(c, term)| (*c < 0.0, ranked(term, rank)));
    let spells_none = offset == 0.0 && merged.iter().all(|(c, _)| c.abs() == 1.0);
    // An operation reads its operands at their own types: a byte negated alone, or two added, wrap at the byte's
    // width before they meet the type of the sum. So a sum whose first term is such a term negated alone, or whose
    // first two are, opens with what gives it its type: a float offset (`0.5 - x`, `0.5 + x - y`), or else its first
    // term that computes at the sum's type, a float-scaled one among them (`2.0 * z + x + y`, `z + x + y`). Every
    // operation of the sum as spelled then computes at the sum's type. An integer offset gives a sum no type, and an
    // index stays `-a0 + 7`.
    // In an integer sum, a whole number of another type, added more than once beside other terms, is added that many
    // times: an integer literal gives a product no type, so `2 * x` of a byte inside a sum of a wider type would wrap
    // at the byte's width. A product that is the whole sum is its outermost operation, which computes at the sum's.
    if let Some(SumType { dtype, narrow }) = typed
        && dtype.is_whole()
        && (merged.len() > 1 || offset != 0.0)
        && merged.iter().any(|(c, term)| c.abs() > 1.0 && narrow(term))
    {
        merged = merged
            .into_iter()
            .flat_map(|(c, term)| match c.abs() > 1.0 && narrow(&term) {
                true => vec![(c.signum(), term); c.abs() as usize],
                false => vec![(c, term)],
            })
            .collect();
    }
    let bare = |(c, term): &(f64, Expression)| {
        c.abs() == 1.0 && narrow.map_or(float, |narrow| narrow(term))
    };
    let leads_bare = !(float && spells_none)
        && merged
            .first()
            .is_some_and(|first| bare(first) && (first.0 < 0.0 || merged.get(1).is_some_and(bare)));
    let typed = merged.iter().position(|term| !bare(term));
    let mut out: Option<Expression> = None;
    let mut offset = offset;
    if leads_bare && float && offset != 0.0 {
        out = Some(literal(offset));
        offset = 0.0;
    } else if leads_bare && let Some(at) = typed {
        let scaled = merged.remove(at);
        merged.insert(0, scaled);
    }
    for (index, (coefficient, term)) in merged.into_iter().enumerate() {
        let magnitude = if coefficient.abs() == 1.0 && !(float && spells_none && index == 0) {
            term
        } else {
            Expression::apply(Operation::Multiply, vec![literal(coefficient.abs()), term])
        };
        out = Some(match out {
            None if coefficient < 0.0 => Expression::apply(Operation::Negative, vec![magnitude]),
            None => magnitude,
            Some(sum) if coefficient < 0.0 => {
                Expression::apply(Operation::Subtract, vec![sum, magnitude])
            }
            Some(sum) => Expression::apply(Operation::Add, vec![sum, magnitude]),
        });
    }
    match out {
        None => literal(offset),
        Some(sum) if offset == 0.0 => sum,
        Some(sum) if offset < 0.0 => {
            Expression::apply(Operation::Subtract, vec![sum, literal(-offset)])
        }
        Some(sum) => Expression::apply(Operation::Add, vec![sum, literal(offset)]),
    }
}

/// Every value expression of `body`'s statements in its canonical spelling, its names as they stand (see
/// [`value_canonical`]). The operands of an operation that commutes stand in the order of what they are: the names of
/// `outer`, which the fragment's reader binds, then what else the body reads, then what it defines, each in its order.
/// So two fragments that differ in their names alone are spelled alike.
pub fn canonical_values(body: &Body, outer: &[Name]) -> Body {
    // A value the body reads from outside has a type the body does not know.
    let mut types = value_types(body);
    for name in body.free() {
        types.remove(name);
    }
    let places = places(outer.iter().chain(body.free()).chain(body.defined()));
    Body::new(
        body.stmts()
            .iter()
            // A fragment binds no axis: its names are values, and it holds no condition over coordinates.
            .map(|stmt| canonical_fields(stmt, &types, &places))
            .collect(),
    )
}

/// `body` with each name read as the one value it means: a value stands ahead of what reads it, and a binding that hides
/// another one takes a name of its own ([`super::once::fresh_names`]). A read takes the binding before it, or the first one
/// where none is before it. A body whose names say this already is returned as it is.
pub fn distinct_names(body: &Body) -> Result<Body> {
    Ok(super::once::fresh_names(&topological_sort(body)?, true).0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::canonicalize_identity;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// The names of `given`'s statements in the fragment order, `outer` bound by its reader.
    fn fragment_names(given: &str, outer: &[&str]) -> Result<Vec<String>> {
        let outer: Vec<Name> = outer.iter().map(|name| Name::from(*name)).collect();
        Ok(fragment_order(&body(given), &outer)?
            .stmts()
            .iter()
            .map(|stmt| stmt.defines()[0].to_string())
            .collect())
    }

    /// Two loads whose indices differ only in an integer stand in the order of their indices, not of their buffers'
    /// names: a kernel and the same kernel over renamed buffers are one identity, and compile to one source.
    #[test]
    fn loads_that_differ_in_an_integer_stand_in_the_order_of_their_indices() {
        let alone = "for i in 0..8:
  f32 a = load X[i]
  f32 b = load Y[i + 1]
  c = a * b
  O[i] = c";
        let read_twice = "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    f32 b = load Y[i, k + 1]
    c = a * b
    d = a - b
    s <- add(s, c) over k
    O[i, k] = d
  P[i] = s";
        for kernel in [alone, read_twice] {
            let renamed = kernel
                .replace("X[", "T[")
                .replace("Y[", "X[")
                .replace("T[", "Y[");
            // The form of the renamed kernel is read with the two names back in their places, wherever a buffer is
            // named: in a load, and in the buffers a call lists.
            let back: HashMap<Name, Name> = [("X", "Y"), ("Y", "X")]
                .map(|(from, to)| (Name::from(from), Name::from(to)))
                .into();
            let one = text(&normalize_body(&body(kernel)).unwrap());
            let other = normalize_body(&body(&renamed)).unwrap();
            assert_eq!(one, text(&other.rename_buffers(&back)));
        }
    }

    #[test]
    fn a_fragment_orders_alike_whatever_order_it_was_written_in() {
        let loads = "a = load x[k]\nb = load w[k]\nc = load y[k]";
        let one = fragment_names(
            &format!("{loads}\nab = multiply(a, b)\nbc = multiply(b, c)"),
            &[],
        )
        .unwrap();
        let two = fragment_names(
            &format!("{loads}\nbc = multiply(b, c)\nab = multiply(a, b)"),
            &[],
        )
        .unwrap();
        assert_eq!(one, two);
    }

    /// Two loads of one place stand in the order of what is computed from them, whatever their buffers are called.
    #[test]
    fn loads_of_one_place_stand_in_the_order_of_what_reads_them() {
        let order = |first: &str, second: &str| {
            let given = format!(
                "a = load {first}[k]\nt = tanh(a)\nb = load {second}[k]\nc = multiply(t, b)"
            );
            fragment_names(&given, &["k"]).unwrap()
        };
        assert_eq!(order("x", "y"), order("y", "x"));
        // Nothing but the name tells two loads apart that one sum reads alike.
        let sum = |first: &str, second: &str| {
            let given = format!("a = load {first}[k]\nb = load {second}[k]\nc = add(a, b)");
            fragment_names(&given, &["k"]).unwrap()
        };
        assert_eq!(
            (sum("x", "y"), sum("y", "x")),
            (
                vec!["a".into(), "b".into(), "c".into()],
                vec!["b".into(), "a".into(), "c".into()]
            )
        );
    }

    #[test]
    fn a_fragment_reads_an_outer_name_it_rebinds_ahead_of_the_rebinding() {
        let given = "e = subtract(d, m)\nm = add(m, e)";
        assert_eq!(fragment_names(given, &["m", "d"]).unwrap(), ["e", "m"]);
        assert!(
            fragment_names(given, &[]).is_err(),
            "inside an order-free scope the read is the rebinding's"
        );
    }

    /// A state's cell loop under a condition stores the step's own update: the body has a reading.
    #[test]
    fn a_states_cell_loop_under_a_condition_orders_nothing_within_its_step() {
        let normal = normalize_body(&body(
            "for c in 0..3:
  if c < 2:
    for i in 0..4:
      u = load U[c, i]
      own = load S[c - 1, i]
      next = add(own, u)
      S[c, i] = next
for r in 0..4:
  last = load S[2, r]
  out[r] = last",
        ));
        assert!(normal.is_ok(), "{normal:?}");
    }

    /// A tree combine reads the coordinates that index its slab: they follow the axes they name, so another spelling of the
    /// axes is the same kernel, and a combine that names another axis is another. The writer leaves each as it is named.
    #[test]
    fn a_tree_combine_follows_the_axes_that_index_its_slab() {
        let given = |[b, k_co, n_ln]: [&str; 3], [tid_var, inner]: [&str; 2]| {
            body(&format!(
                "
        Tile(axes=({b} in 0..2, {k_co} in 0..4, {n_ln} in 0..32), block_threads=128):
          for k in {k_co}..256 step 4:
            f32 x = load X[32 * {b} + {n_ln}, k]
            f32 s <- add(s, x) over k
          Smem(name=s_smem, extents=(128))
          f32 s_smem[{k_co} * 32 + {n_ln}] = s
          Sync
          TreeHalve(bufs=(s_smem), state=(s), state_b=(s__o), length=4, tid_var={tid_var}, inner=({inner}, 32)):
            combine_states:
              s = s + s__o
          if {k_co} == 0:
            f32 O[32 * {b} + {n_ln}] = s
                "
            ))
        };
        let identity = |body: &Body| canonicalize_identity(body, None).unwrap().key;
        let kernel = given(["b", "k_co", "n_ln"], ["k_co", "n_ln"]);
        let renamed = given(["a", "c", "e"], ["c", "e"]);
        assert_eq!(identity(&kernel), identity(&renamed));
        for (tid_var, inner) in [("n_ln", "n_ln"), ("k_co", "b"), ("b", "n_ln")] {
            let other = given(["b", "k_co", "n_ln"], [tid_var, inner]);
            assert_ne!(identity(&kernel), identity(&other), "{tid_var} {inner}");
        }
        for (kernel, read) in [
            (&kernel, "tid_var=k_co, inner=(n_ln, 32)"),
            (&renamed, "tid_var=c, inner=(e, 32)"),
        ] {
            let normal = text(&normalize_body(kernel).unwrap());
            assert!(normal.contains(read), "{normal}");
        }
    }
}
