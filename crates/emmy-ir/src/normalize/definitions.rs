//! One operation per definition: the granularity every definition of the normal form has, a sum one region of terms
//! and a sign on the product and not on a factor of it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::fold::read_counts;
use super::{assign, folded, ties, with_bodies, without_accum};
use crate::Name;
use crate::body::{Body, exposed_defines};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression};
use crate::normalize::canonical::{affine_node, affine_sum, affine_terms};
use crate::order::ordering_constraints;
use crate::statement::*;
use crate::types::{computed_at, computes, type_under, value_types};

/// Every definition one operation over names and literals: a nested operation node of an `Assign`'s value is a
/// definition of its own ahead of its reader, and an `Accum` sums a name or a literal. An affine region (a sum with its
/// differences, negations and literal scales — the affine form) is one node, as a sum is one operation, and an affine
/// definition read exactly once, inside an affine reader, joins the reader's region. `exposed` names are read from
/// outside the body and keep their statements. The step is a canonical form: it decides nothing, and a chain of named
/// temps and one tree are one body up to the single-reader guard — a value two statements read stays a definition,
/// whatever its readers are.
pub fn one_operation_per_definition(body: &Body, exposed: &HashSet<Name>) -> Body {
    definitions(body, exposed, false)
}

/// [`one_operation_per_definition`] of a Loop IR body, where a sum is one region wherever its terms stand: an affine
/// definition joins its one reader in a scope under its own too. Which scope holds a term follows from the loops
/// around the value, so the same sum under other loops would be spelled as another value, and what is a subroutine
/// is read off the values as they are spelled. A kernel's scopes are its schedule: a sum its passes wrote in an outer
/// scope stays there.
pub(crate) fn one_region_per_sum(body: &Body) -> Body {
    definitions(body, &HashSet::new(), true)
}

fn definitions(body: &Body, exposed: &HashSet<Name>, across: bool) -> Body {
    let mut taken = calls::names(body);
    let split = scope(body, Split::All, &mut taken);
    let counts = read_counts(&split, exposed);
    let types = match across {
        true => value_types(&split),
        false => HashMap::new(),
    };
    merge_affine(&split, &counts, across.then_some(&types))
}

/// `body` with the sign of a factor the sign of the product, and the sign of what a sum folds the sign of the sum.
/// Rounding is symmetric, so both are exact but for the sign of a zero, which a reduction takes from its seed already.
/// A sign moves outwards until a sum of terms takes it in, whoever else reads what it is taken off.
pub(crate) fn signs_outwards(body: &Body) -> Body {
    let mut taken = calls::names(body);
    // A state read while it runs has another value at each read, and is spelled into no other place.
    let mut running: HashSet<Name> = HashSet::new();
    body.walk(&mut |here| {
        if let Statement::Loop(l) = &**here.stmt() {
            let runs = |name: &&Name| {
                folded(l, **name).is_some_and(|accum| accum.axes.contains(&l.axis.name))
                    && without_accum(here.stmt(), **name).is_none()
            };
            running.extend(l.body.defined_states().iter().filter(runs));
        }
    });
    let mut types: Option<HashMap<Name, DType>> = None;
    let mut signed: HashMap<Name, Expression> = HashMap::new();
    for stmt in body.iter_stmts() {
        if let Statement::Assign(a) = &*stmt
            && let Some(value) = negated(&a.value)
            && value.free_vars().iter().all(|name| !running.contains(name))
            // The negation of an unsigned integer is no negation where another type reads it, and one that is
            // converted is converted ahead of its readers.
            && let types = types.get_or_insert_with(|| value_types(body))
            && let Some(dtype) = computed_at(a, types)
            && dtype.is_none_or(|dtype| !dtype.is_whole())
        {
            signed.insert(a.name, value);
        }
    }
    match signed.is_empty() {
        true => body.clone(),
        false => signs_in(body, &signed, &running, &[], &mut taken),
    }
}

/// What `value` is the negation of, where it is one: a sum whose every term is taken away.
fn negated(value: &Expression) -> Option<Expression> {
    let (op, args) = value.operation()?;
    if !affine_node(op, args, ExprClass::Value) {
        return None;
    }
    let mut form = affine_terms(value, ExprClass::Value);
    let away = form.terms.iter().all(|(by, _)| *by < 0.0) && form.offset <= 0.0;
    if form.terms.is_empty() || !away {
        return None;
    }
    form.terms.iter_mut().for_each(|(by, _)| *by = -*by);
    form.offset = if form.offset == 0.0 {
        0.0
    } else {
        -form.offset
    };
    Some(affine_sum(form, &|_| ties::unranked()))
}

/// [`signs_outwards`] of one scope under loops over `around`: `signed` is what each negated value is the negation of,
/// and `running` the states read while they run.
fn signs_in(
    body: &Body,
    signed: &HashMap<Name, Expression>,
    running: &HashSet<Name>,
    around: &[Name],
    taken: &mut HashSet<Name>,
) -> Body {
    let minus = |value: Expression| Expression::apply(Operation::Negative, vec![value]);
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        if let Statement::Assign(a) = &**stmt
            && let Some((op @ (Operation::Multiply | Operation::Divide), args)) =
                a.value.operation()
            && let held = args.iter().map(|arg| signed.get(arg.as_var()?))
            && let held = held.collect::<Vec<_>>()
            && held.iter().any(Option::is_some)
        {
            let plain = args.iter().zip(&held);
            let plain = plain.map(|(arg, held)| held.unwrap_or(arg).clone());
            let value = Expression::apply(op, plain.collect());
            let odd = held.iter().flatten().count() % 2 == 1;
            let product = if odd { fresh(&a.name, taken) } else { a.name };
            out.push(assign(&product, value, a.dtype));
            if odd {
                out.push(assign(&a.name, minus(Expression::var(&product)), a.dtype));
            }
            continue;
        }
        let given = stmt;
        let mut stmt = given.clone();
        let mut behind: Vec<Arc<Statement>> = Vec::new();
        let mut within = around.to_vec();
        if let Statement::Loop(l) = &**given {
            within.push(l.axis.name);
            // The reductions this loop is the outermost of.
            for name in l.body.defined_states() {
                let Some(accum) = folded(l, *name) else {
                    continue;
                };
                let Some(value) = accum.value.as_var().and_then(|name| signed.get(name)) else {
                    continue;
                };
                if accum.op.known() != Some(Operation::Add)
                    || accum.base.is_some()
                    || !l.seed
                    || running.contains(name)
                    || accum.axes.iter().any(|axis| around.contains(axis))
                {
                    continue;
                }
                let sum = fresh(name, taken);
                let renamed = stmt.nested()[0].map_stmts(&mut |inner| match &**inner {
                    Statement::Accum(held) if held.name == *name => {
                        Some(Arc::new(Statement::Accum(Accum {
                            name: sum,
                            value: value.clone(),
                            ..held.clone()
                        })))
                    }
                    _ => Some(inner.clone()),
                });
                stmt = with_bodies(&stmt, vec![renamed]);
                behind.push(assign(name, minus(Expression::var(&sum)), accum.dtype));
            }
        }
        let nested = stmt.nested();
        if !nested.is_empty() {
            let bodies = nested
                .iter()
                .map(|child| signs_in(child, signed, running, &within, taken));
            let bodies = bodies.collect();
            stmt = with_bodies(&stmt, bodies);
        }
        out.push(stmt);
        out.extend(behind);
    }
    body.rebuilt(out)
}

/// Every affine definition read exactly once, by an expression of a later `Assign` at a place every node above which
/// is affine, joined into that reader's region. The reader stands in the definition's scope, or with `across` in a
/// scope under it. Where a name the definition reads is redefined ahead of the reader, the statement that holds the
/// reader moves up to the definition with every statement between that it depends on, and none of those may redefine
/// it (a read of an accumulator between two updates observes the first): what the reader reads says which value it
/// sees, not where the text wrote it. Both compute in one float type: a definition that is converted ahead of its
/// reader keeps the rounding it has, and an integer one its wrap.
/// What they read may have another type where [`sums_at`] says so.
/// `across` gives the types; a kernel states its own, and there one that says a type stays.
fn merge_affine(
    body: &Body,
    counts: &HashMap<Name, usize>,
    across: Option<&HashMap<Name, DType>>,
) -> Body {
    let mut stmts: Vec<Arc<Statement>> = body
        .stmts()
        .iter()
        .map(|stmt| {
            let nested = stmt.nested();
            if nested.is_empty() {
                stmt.clone()
            } else {
                with_bodies(
                    stmt,
                    nested
                        .iter()
                        .map(|child| merge_affine(child, counts, across))
                        .collect(),
                )
            }
        })
        .collect();
    let mut index = 0;
    while index < stmts.len() {
        let Statement::Assign(definition) = &*stmts[index] else {
            index += 1;
            continue;
        };
        let joins =
            counts.get(&definition.name).copied() == Some(1) && affine_node_of(&definition.value);
        let reader = stmts
            .iter()
            .enumerate()
            .skip(index + 1)
            .find_map(|(at, stmt)| Some((at, reader_of(stmt, definition.name, across.is_some())?)));
        let Some((at, reader)) = reader.filter(|_| joins) else {
            index += 1;
            continue;
        };
        let Statement::Assign(target) = &*reader else {
            index += 1;
            continue;
        };
        let held = HashMap::from([(definition.name, definition.value.clone())]);
        let joined = target.value.substitute(&held);
        let one_type = match across {
            Some(types) => computed_at(definition, types).is_some_and(|own| match own {
                Some(own) => {
                    let target = Assign {
                        value: joined.clone(),
                        ..target.clone()
                    };
                    computes(&target, types) == Some(own) && sums_at(&joined, types)
                }
                None => sums_at(&joined, types),
            }),
            None => definition.dtype.is_none(),
        };
        let redefines = |j: &usize| {
            exposed_defines(&stmts[*j])
                .iter()
                .any(|name| definition.value.reads(*name))
        };
        let moves = (index + 1..=at).any(|j| redefines(&j));
        let mut moved = vec![at];
        if moves {
            let incoming = ordering_constraints(&body.rebuilt(stmts.clone()), true);
            for j in (index + 1..at).rev() {
                if moved.iter().any(|m| incoming[*m].contains(&j)) {
                    moved.push(j);
                }
            }
        }
        if moved.iter().any(redefines) || !one_type || !affine_path(&target.value, definition.name)
        {
            index += 1;
            continue;
        }
        stmts[at] = Statement::substitute(&stmts[at], &held);
        if moves {
            let (up, down): (Vec<usize>, Vec<usize>) =
                (index + 1..=at).partition(|j| moved.contains(j));
            let span: Vec<_> = up.iter().chain(&down).map(|j| stmts[*j].clone()).collect();
            stmts.splice(index + 1..=at, span);
        }
        stmts.remove(index);
    }
    body.rebuilt(stmts)
}

/// Whether the sum `value` computes what it does in whatever order its terms are added. Two whole-number terms of
/// another type than the sum would meet at their own type, and one is negated and scaled by an integer as one: a byte
/// wraps. So one may be added as it is, or subtracted behind a term that is added, and any may be scaled by a float.
fn sums_at(value: &Expression, types: &HashMap<Name, DType>) -> bool {
    let form = affine_terms(value, ExprClass::Value);
    let sum = type_under(value, types);
    let other: Vec<f64> = form
        .terms
        .iter()
        .filter(|(_, term)| {
            type_under(term, types).is_some_and(|held| held.is_whole() && Some(held) != sum)
        })
        .map(|(times, _)| *times)
        .filter(|times| times.abs() == 1.0 || !form.float && times.fract() == 0.0)
        .collect();
    let adds = form.terms.iter().any(|(times, _)| *times > 0.0);
    matches!(other[..], [] | [1.0]) || other == [-1.0] && adds
}

/// The statement an expression of whose reads `name`: `stmt`, or with `under` the first one under it.
fn reader_of(stmt: &Arc<Statement>, name: Name, under: bool) -> Option<Arc<Statement>> {
    if stmt.expressions().iter().any(|e| e.reads(name)) {
        return Some(stmt.clone());
    }
    if !under {
        return None;
    }
    stmt.nested().iter().find_map(|body| {
        body.stmts()
            .iter()
            .find_map(|inner| reader_of(inner, name, under))
    })
}

/// Whether every node of `value` above an occurrence of `name` is an affine node, the root included: the occurrence
/// sits inside the value's affine region.
fn affine_path(value: &Expression, name: Name) -> bool {
    if matches!(&**value, Expr::Var(n) if *n == name) {
        return true;
    }
    if !value.reads(name) {
        return false;
    }
    affine_node_of(value)
        && value
            .children()
            .iter()
            .filter(|child| child.reads(name))
            .all(|child| affine_path(child, name))
}

/// Every sum of a Loop IR body computed at one type: a sum of whole numbers inside a sum of another type is a value of
/// its own, ahead of its reader. Read before any step takes a sum apart, a value as it is written is what it computes,
/// and the steps that take a sum apart then put back only terms of one type.
pub(crate) fn sums_at_one_type(body: &Body) -> Body {
    let types = value_types(body);
    let split = scope(body, Split::Narrow(&types), &mut calls::names(body));
    match split == *body {
        true => body.clone(),
        false => split,
    }
}

/// `body` with what `how` splits off each value defined ahead of it.
fn scope(body: &Body, how: Split, taken: &mut HashSet<Name>) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    for stmt in body.stmts() {
        let nested = stmt.nested();
        let stmt = if nested.is_empty() {
            stmt.clone()
        } else {
            with_bodies(
                stmt,
                nested
                    .iter()
                    .map(|child| scope(child, how, taken))
                    .collect(),
            )
        };
        match &*stmt {
            Statement::Assign(a) => {
                let said = match how {
                    Split::Narrow(types) => computes(a, types),
                    Split::All => None,
                };
                let region = how.region(&a.value, said);
                let value = split(&a.value, &a.name, how, region, &mut out, taken);
                out.push(if value == a.value {
                    stmt.clone()
                } else {
                    assign(&a.name, value, a.dtype)
                });
            }
            Statement::Accum(acc) => {
                // An accumulation sums a name or a literal: its value's operation is a definition ahead of it.
                let value = part(&acc.value, &acc.name, how, None, &mut out, taken);
                out.push(if value == acc.value {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Accum(Accum {
                        value,
                        ..acc.clone()
                    }))
                });
            }
            _ => out.push(stmt.clone()),
        }
    }
    body.rebuilt(out)
}

/// What [`scope`] defines ahead of a value: every node below its root but those of the root's affine region (`All`),
/// or only each sum of whole numbers inside a sum of another type, by the body's types (`Narrow`).
#[derive(Clone, Copy)]
enum Split<'a> {
    All,
    Narrow(&'a HashMap<Name, DType>),
}

impl Split<'_> {
    /// The type of the affine region `value` opens, where it opens one: `said`, what its statement computes at, where
    /// `value` is a statement's ([`computes`]), else the type its operands give it. `Some(None)` where no type is told.
    fn region(self, value: &Expression, said: Option<DType>) -> Option<Option<DType>> {
        affine_node_of(value).then(|| match self {
            Split::All => None,
            Split::Narrow(types) => said.or_else(|| type_under(value, types)),
        })
    }

    /// Whether the affine `node` joins the region of a sum computed at `sum`: a sum computes at one type, so a sum of
    /// whole numbers of another type is a definition of its own, as it would be read from one (a byte wraps). A sum
    /// of a type the body does not say takes every node in.
    fn joins(self, node: &Expression, sum: Option<DType>) -> bool {
        match (self, sum) {
            (Split::Narrow(types), Some(sum)) => {
                type_under(node, types).is_none_or(|own| !own.is_whole() || own == sum)
            }
            _ => true,
        }
    }
}

/// `value` with every node below its root defined ahead of it, except the nodes of the root's own affine region when
/// the root opens one (`region`, its type).
fn split(
    value: &Expression,
    base: &Name,
    how: Split,
    region: Option<Option<DType>>,
    out: &mut Vec<Arc<Statement>>,
    taken: &mut HashSet<Name>,
) -> Expression {
    value.map_children(&mut |child| part(child, base, how, region, out, taken))
}

/// `node` with the nodes below it defined, itself defined too unless it is a name, a literal or a node of the
/// enclosing affine region; where the split is `Narrow`, only a sum that leaves the region it stands in is.
fn part(
    node: &Expression,
    base: &Name,
    how: Split,
    region: Option<Option<DType>>,
    out: &mut Vec<Arc<Statement>>,
    taken: &mut HashSet<Name>,
) -> Expression {
    let joins = region.is_some_and(|sum| affine_node_of(node) && how.joins(node, sum));
    let own = match joins {
        true => region,
        false => how.region(node, None),
    };
    let rebuilt = split(node, base, how, own, out, taken);
    let leaves = region.is_some() && affine_node_of(node) && !joins;
    let defined = matches!(how, Split::All) || leaves;
    if matches!(&*rebuilt, Expr::Var(_) | Expr::Literal(_)) || joins || !defined {
        return rebuilt;
    }
    let name = fresh(base, taken);
    out.push(assign(&name, rebuilt, None));
    Expression::var(&name)
}

fn affine_node_of(value: &Expression) -> bool {
    value
        .operation()
        .is_some_and(|(op, args)| affine_node(op, args, ExprClass::Value))
}

/// A name no statement holds yet, spelled after `base`: it joins `taken`.
pub(crate) fn fresh(base: &Name, taken: &mut HashSet<Name>) -> Name {
    let mut index = 0;
    loop {
        let name = Name::new(&format!("{base}__e{index}"));
        if taken.insert(name) {
            return name;
        }
        index += 1;
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    #[test]
    fn a_sign_is_the_products_and_the_sums() {
        let seen = |source: &str| text(&normalize_body(&body(source)).unwrap());
        let of = |value: &str| {
            format!(
                "for i in 0..8:
  for j in 0..8:
    for k in 0..4:
      x = load X[i, k]
      y = load Y[j, k]
{value}
      s <- add(s, p) over k
    e = exp(s)
    out[i, j] = e"
            )
        };
        let sum = seen(&of("      p = x * y").replace("exp(s)", "exp(-s)"));
        assert_eq!(seen(&of("      n = -x\n      p = n * y")), sum);
        assert_eq!(seen(&of("      q = x * y\n      p = -q")), sum);
        let two = seen(&of("      p = x * y"));
        assert_eq!(
            seen(&of("      n = -x\n      m = -y\n      p = n * m")),
            two
        );
        // The largest of the negated is not the negation of the largest.
        let most = seen(&of("      n = -x\n      p = n * y").replace("add(s", "maximum(s"));
        assert!(!most.contains(" = -acc"), "{most}");
    }

    /// A chain of named temps and one tree are one normal form: every operation a definition, an affine region one.
    #[test]
    fn a_tree_and_its_chain_spelling_are_one_body() {
        let chain = body(
            "for i in 0..8:
  x = load X[i]
  s = load S[i]
  e = exp(x)
  t = add(e, s)
  u = multiply(t, 2.0)
  v = subtract(u, x)
  w = rsqrt(v)
  O[i] = w",
        );
        let tree = body(
            "for i in 0..8:
  x = load X[i]
  s = load S[i]
  w = rsqrt(2.0 * (exp(x) + s) - x)
  O[i] = w",
        );
        let normal = text(&normalize_body(&tree).unwrap());
        assert_eq!(normal, text(&normalize_body(&chain).unwrap()));
        assert_eq!(
            normal,
            "for a0 in 0..8:
  in0 = load X[a0]
  v0 = exp(in0)
  in1 = load S[a0]
  v1 = 2.0 * in1 + 2.0 * v0 - in0
  v2 = rsqrt(v1)
  O[a0] = v2"
        );
    }

    /// A sum written in two scopes is the sum written in one: a Loop IR sum is one region wherever its terms stand.
    /// A kernel's scopes are its schedule, and its sum stays where it was written.
    #[test]
    fn a_sum_written_in_two_scopes_is_one_region() {
        let apart = "for i in 0..8:
  a = load A[i]
  b = load B[i]
  t = a + b
  for j in 0..4:
    c = load C[i, j]
    s = t + c
    O[i, j] = s";
        let whole = "for i in 0..8:
  a = load A[i]
  b = load B[i]
  for j in 0..4:
    c = load C[i, j]
    s = a + b + c
    O[i, j] = s";
        let normal = text(&normalize_body(&body(apart)).unwrap());
        assert_eq!(normal, text(&normalize_body(&body(whole)).unwrap()));
        assert!(normal.contains("    v0 = in0 + in1 + in2\n"), "{normal}");
        let kernel = text(&crate::normalize::optimize_body(&body(apart)).unwrap());
        assert!(kernel.contains("  t = a + b\n"), "{kernel}");
    }

    /// An integer difference converted on its own line is the difference said at the type it is converted to: either
    /// computes the difference as integers and converts it. A float reader keeps the difference apart.
    #[test]
    fn an_integer_value_and_its_conversion_are_one_statement() {
        let of = |value: &str| {
            let source = format!(
                "for i in 0..4:
  for j in 0..8:
    i32 q = load Q[i, j]
    i32 z = load Z[i]
{value}
    O[i, j] = w"
            );
            text(&normalize_body(&body(&source)).unwrap())
        };
        let one = of("    bf16 w = q - z");
        assert_eq!(of("    d = q - z\n    bf16 w = d"), one);
        assert!(one.contains("bf16 v0 = in1 - in0"), "{one}");
        let scaled = of("    d = q - z\n    w = d * 0.5");
        assert!(!scaled.contains("w = 0.5"), "{scaled}");
    }

    /// An accumulation sums a name; what it sums is defined ahead of it, one operation at a time.
    #[test]
    fn an_accumulation_sums_one_operation() {
        let normal = text(
            &normalize_body(&body(
                "for i in 0..8:
  for k in 0..4:
    x = load X[i, k]
    s = load S[k]
    acc <- add(acc, exp(x) * s) over k
  O[i] = acc",
            ))
            .unwrap(),
        );
        assert!(
            normal.contains("v0 = exp(in0)\n") && normal.contains("acc0 <- add(acc0, v1) over a1"),
            "{normal}"
        );
        assert!(
            normal.contains("v1 = in1 * v0\n") || normal.contains("v1 = v0 * in1\n"),
            "{normal}"
        );
    }

    /// A nested select or cast is a definition of its own, like any node that is no name, literal or affine node;
    /// so is the comparison a select reads.
    #[test]
    fn a_nested_select_or_cast_is_a_definition_of_its_own() {
        let loads = "for i in 0..8:\n  x = load X[i]\n  s = load S[i]\n";
        let selected = text(
            &normalize_body(&body(&format!(
                "{loads}  y = exp(x < s ? x * s : s)\n  O[i] = y"
            )))
            .unwrap(),
        );
        let chain = text(
            &normalize_body(&body(&format!(
                "{loads}  p = x * s\n  t = x < s ? p : s\n  y = exp(t)\n  O[i] = y"
            )))
            .unwrap(),
        );
        assert_eq!(selected, chain);
        assert!(
            selected.contains("v0 = in1 < in0\n")
                && selected.contains("v1 = in0 * in1\n")
                && selected.contains("v2 = v0 ? v1 : in0\n")
                && selected.contains("v3 = exp(v2)\n"),
            "{selected}"
        );
        let cast = text(
            &normalize_body(&body(&format!(
                "{loads}  y = exp((f16)(x * s))\n  O[i] = y"
            )))
            .unwrap(),
        );
        assert_eq!(
            cast,
            text(
                &normalize_body(&body(&format!(
                    "{loads}  p = x * s\n  c = (f16)(p)\n  y = exp(c)\n  O[i] = y"
                )))
                .unwrap()
            )
        );
        assert!(
            cast.contains("v1 = (f16)v0\n") && cast.contains("v2 = exp(v1)\n"),
            "{cast}"
        );
    }

    /// An accumulation sums a name: a select it summed is a definition ahead of it.
    #[test]
    fn an_accumulation_sums_a_select_by_name() {
        let loads = "for i in 0..8:\n  for k in 0..4:\n    x = load X[i, k]\n";
        let selected = text(
            &normalize_body(&body(&format!(
                "{loads}    acc <- add(acc, k < i ? x : 0.0) over k\n  O[i] = acc"
            )))
            .unwrap(),
        );
        let chain = text(
            &normalize_body(&body(&format!(
                "{loads}    m = k < i ? x : 0.0\n    acc <- add(acc, m) over k\n  O[i] = acc"
            )))
            .unwrap(),
        );
        assert_eq!(selected, chain);
        assert!(
            selected.contains("v1 = v0 ? in0 : 0.0\n")
                && selected.contains("acc0 <- add(acc0, v1) over a1"),
            "{selected}"
        );
    }

    /// The single-reader guard: an affine value two statements read stays a definition, and so does one a
    /// non-affine node reads, however its reader spells the same sum again.
    #[test]
    fn a_shared_affine_value_stays_a_definition() {
        let loads =
            "for i in 0..8:\n  x = load X[i]\n  s = load S[i]\n  y = load Y[i]\n  z = load Z[i]\n";
        let shared = text(
            &crate::normalize::written_out(&body(&format!(
                "{loads}  t = add(x, s)\n  u = add(t, y)\n  v = subtract(t, z)\n  O[i] = u\n  P[i] = v"
            )))
            .unwrap(),
        );
        assert!(
            shared.contains("v0 = in0 + in1\n")
                && shared.contains("v1 = v0 - in2\n")
                && shared.contains("v2 = in3 + v0\n"),
            "{shared}"
        );
        let twice = text(
            &normalize_body(&body(
                "for i in 0..8:
  x = load X[i]
  s = load S[i]
  w = (x + s) + exp(x + s)
  O[i] = w",
            ))
            .unwrap(),
        );
        assert_eq!(
            twice,
            "for a0 in 0..8:
  in0 = load S[a0]
  in1 = load X[a0]
  v0 = in0 + in1
  v1 = exp(v0)
  v2 = in0 + in1 + v1
  O[a0] = v2"
        );
    }

    /// An alias names nothing of its own and a literal is a literal: placement and the literal inlining read both
    /// through, so the split meets neither.
    #[test]
    fn an_alias_or_a_literal_definition_is_read_through() {
        let normal = text(
            &normalize_body(&body(
                "for i in 0..8:
  x = load X[i]
  y = copy(x)
  c = 2.0
  z = multiply(y, c)
  O[i] = z
  P[i] = c",
            ))
            .unwrap(),
        );
        assert_eq!(
            normal,
            "let f32 v0 = 2.0\nfor a0 in 0..8:\n  in0 = load X[a0]\n  v1 = 2.0 * in0\n  O[a0] = v1\n  P[a0] = v0"
        );
    }

    /// Like terms sum and cancel inside one affine region, whichever statements spelled them.
    #[test]
    fn like_terms_sum_and_cancel() {
        let affine = |lines: &[&str]| {
            let mut given = String::from("for i in 0..8:\n  x = load X[i]\n");
            for line in lines {
                given.push_str(&format!("  {line}\n"));
            }
            given.push_str("  O[i] = o");
            text(&normalize_body(&body(&given)).unwrap())
        };
        assert_eq!(
            affine(&[
                "let f32 c = 3.0",
                "t = multiply(x, c)",
                "s = add(t, x)",
                "o = subtract(s, x)"
            ]),
            "for a0 in 0..8:\n  in0 = load X[a0]\n  v0 = 3.0 * in0\n  O[a0] = v0"
        );
        // Every term cancels: the value is the integer zero (no literal fed it, and `x` is untyped), which the store
        // reads, and nothing loads `X`.
        assert_eq!(
            affine(&["o = subtract(x, x)"]),
            "let v0 = 0\nfor a0 in 0..8:\n  O[a0] = v0"
        );
    }

    /// A reader of a sum is joined to it where what it reads holds its values, wherever the text wrote it: one written
    /// behind a later update of a total the sum read, and reading none of that update, joins the sum as one written
    /// ahead of the update does, and so does a loop that holds the reader, with what it depends on.
    #[test]
    fn a_reader_joins_a_sum_wherever_the_text_wrote_it() {
        let head = "for i in 0..8:\n  for k in 0..4:\n    x = load X[i, k]\n    y = load Y[i, k]\n    \
                    acc <- add(acc, x) over k\n    t = acc + y\n";
        let update = "    acc <- add(acc, y) over k\n";
        let form = |reader: &str, stored: &str, behind: bool| {
            let (first, second) = if behind {
                (update, reader)
            } else {
                (reader, update)
            };
            let given = format!("{head}{first}{second}  O[i] = acc{stored}");
            let normal = text(&normalize_body(&body(&given)).unwrap());
            crate::memo::clear_all();
            assert_eq!(
                text(&normalize_body(&body(&normal)).unwrap()),
                normal,
                "not final"
            );
            normal
        };
        for (reader, stored) in [
            ("    w = t - y\n    W[i, k] = w\n", ""),
            (
                "    for j in 0..3:\n      z = load Z[i, k, j]\n      w = t - z\n      W[i, k, j] = w\n",
                "",
            ),
            (
                "    b <- add(b, y) over k\n    for j in 0..3:\n      z = load Z[i, k, j]\n      w = t - z\n      \
                 b <- add(b, w) over k\n",
                "\n  B[i] = b",
            ),
        ] {
            let ahead = form(reader, stored, false);
            assert_eq!(form(reader, stored, true), ahead);
        }
        let folded = form("    w = t - y\n    W[i, k] = w\n", "", true);
        assert!(
            folded.contains("v0 = acc0\n") && !folded.contains(" - "),
            "{folded}"
        );
    }
}
