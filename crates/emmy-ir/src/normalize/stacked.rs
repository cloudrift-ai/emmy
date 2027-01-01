//! A choice between copies made one value: where a test on a loop's trip takes one of several values that are one value
//! read at that trip, the value is read there and the choice goes.
//!
//! Stacking the outputs of a chain's steps gives such a choice: `y0 when c == 0, y1 when c == 1, …`, each `y` the same
//! computation on its chunk and on the state its step starts from. Rolled ([`super::roll`]), the chain is one recurrence
//! and the copies call it at steps in a row, so they are one body with a whole number that moves by one stride from copy
//! to copy, and the trip stands in its place. The first copy reads what the chain starts from, which is the recurrence a
//! step ahead of its first.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::roll::{Shape, Taken, fresh, shape, strides, value_key};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression};
use crate::field::{Exprs, SubroutineRef};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with each choice between copies that are one value at the trip of a loop around it that value.
pub(super) fn copies_read_as_one(body: &Body) -> Result<Body> {
    let folded = scope(body, &[], None)?;
    folded.map_reached(&mut |sub| {
        let own = scope(&sub.body, &sub.axes, Some(sub.result))?;
        sub.with_parts(sub.axes.clone(), own, sub.seed.clone())
    })
}

/// `body` under the loops `around`, each choice between copies one value, and what computed the copies alone gone. A value `body`
/// gives as its `result` is read.
fn scope(body: &Body, around: &[Arc<Axis>], result: Option<Name>) -> Result<Body> {
    let mut out = Vec::with_capacity(body.len());
    let mut any = false;
    // What the copies are computed by.
    let mut fed: HashSet<Name> = HashSet::new();
    for (at, stmt) in body.stmts().iter().enumerate() {
        let made = match &**stmt {
            Statement::Select(select) => {
                let ahead = &body.stmts()[..=at];
                let made = one_value(select, ahead, around)
                    .map(|made| vec![made])
                    .or_else(|| of_a_digit(select, ahead, around));
                if let Some(mut made) = made {
                    let own = cone(ahead, select.name).expect("the one value was read off it");
                    fed.extend(own.stmts().iter().flat_map(|stmt| gives(stmt)));
                    any = true;
                    let last = made.pop();
                    out.extend(made);
                    last
                } else {
                    None
                }
            }
            Statement::Loop(l) if l.range.is_none() && l.step.is_none() => {
                let around = [around, std::slice::from_ref(&l.axis)].concat();
                let inner = scope(&l.body, &around, result)?;
                (!inner.ptr_eq(&l.body)).then(|| super::with_bodies(stmt, vec![inner]))
            }
            _ => None,
        };
        any |= made.is_some();
        out.push(made.unwrap_or_else(|| stmt.clone()));
    }
    if !any {
        return Ok(body.clone());
    }
    loop {
        let read: HashSet<Name> = (out.iter())
            .flat_map(|stmt| crate::body::free_names(stmt))
            .chain(result)
            .collect();
        let before = out.len();
        out.retain(|stmt| {
            let given = gives(stmt);
            given.is_empty()
                || given
                    .iter()
                    .any(|name| !fed.contains(name) || read.contains(name))
        });
        if out.len() == before {
            return Ok(Body::new(out));
        }
    }
}

/// The names `stmt` gives its scope.
fn gives(stmt: &Statement) -> Vec<Name> {
    crate::body::exposed_defines(stmt)
}

/// The statements of `stmts` that `result` is computed by, in their order; `None` where one of them does more than give a
/// value.
fn cone(stmts: &[Arc<Statement>], result: Name) -> Option<Body> {
    let mut wanted = HashSet::from([result]);
    let mut taken = Vec::new();
    for stmt in stmts.iter().rev() {
        if !gives(stmt).iter().any(|name| wanted.contains(name)) {
            continue;
        }
        if stmt.has_side_effects() || matches!(&**stmt, Statement::Accum(_) | Statement::Init(_)) {
            return None;
        }
        wanted.extend(crate::body::free_names(stmt));
        taken.push(stmt.clone());
    }
    taken.reverse();
    Some(Body::new(taken))
}

/// The choices among the statements of `body`, by the names they give.
fn choices(body: &Body) -> HashMap<Name, &Select> {
    (body.stmts().iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Select(select) => Some((select.name, select)),
            _ => None,
        })
        .collect()
}

/// The one loop of `around`, of a number of trips, whose trip the tests of `select` ask for.
fn asked(select: &Select, around: &[Arc<Axis>]) -> Option<(Arc<Axis>, i64)> {
    let mut read = (select.branches.iter()).flat_map(|branch| branch.select.free_vars());
    let name = read.next()?;
    let axis = around.iter().rev().find(|axis| axis.name == name)?;
    let count = axis.extent.as_static()?;
    (read.all(|other| other == name) && count > 1).then(|| (axis.clone(), count))
}

/// PROTOTYPE. [`one_value`] where the tests ask for the high digit of a coordinate, `p / w == k`; and where the first copy alone is
/// another value, a choice between it and the one value of the others.
fn of_a_digit(
    select: &Select,
    stmts: &[Arc<Statement>],
    around: &[Arc<Axis>],
) -> Option<Vec<Arc<Statement>>> {
    let asked = select.branches.iter().find_map(|branch| {
        let (Operation::Equal, at, _) = branch.select.as_binary()? else {
            return None;
        };
        let (op, of, by) = at.as_binary()?;
        Some((
            op.is_division().then(|| of.as_var().copied())??,
            by.int_literal()?,
        ))
    });
    let (name, width) = asked?;
    let axis = around.iter().rev().find(|axis| axis.name == name)?;
    let extent = axis.extent.as_static()?;
    if width <= 1 || extent % width != 0 {
        return None;
    }
    let digit = |tail: &str, extent: i64| {
        let name = format!("{}{tail}", axis.name.as_str());
        Axis::new(&name, Dim::static_(extent), None)
    };
    let (high, low) = (digit("__high", extent / width), digit("__low", width));
    let var = |axis: &Arc<Axis>| Expression::var(axis.name.as_str());
    let whole = Expression::binary(
        Operation::Add,
        Expression::binary(Operation::Multiply, Expression::int(width), var(&high)),
        var(&low),
    );
    let own = cone(stmts, select.name)?.substitute(&HashMap::from([(name, whole)]));
    // Under the ranges of the digits the tests are on the high one alone.
    let nest = [&low, &high].iter().fold(own, |body, axis| {
        Body::new(vec![Loop::over((*axis).clone(), body)])
    });
    let mut own = super::simplify::simplify_body(&nest).ok()?;
    for _ in 0..2 {
        let Statement::Loop(l) = &*own.stmts().first()?.clone() else {
            return None;
        };
        own = l.body.clone();
    }
    let around: Vec<Arc<Axis>> = (around.iter())
        .filter(|held| held.name != name)
        .cloned()
        .chain([high.clone(), low.clone()])
        .collect();
    let select = own.stmts().iter().find_map(|stmt| match &**stmt {
        Statement::Select(held) if held.name == select.name => Some(held.clone()),
        _ => None,
    })?;
    let made = match one_value(&select, own.stmts(), &around) {
        Some(made) => vec![made],
        None => first_and_rest(&select, own.stmts(), &around, &high)?,
    };
    let at = Expression::var(name.as_str());
    let digits = HashMap::from([
        (
            high.name,
            Expression::binary(Operation::Divide, at.clone(), Expression::int(width)),
        ),
        (
            low.name,
            Expression::binary(Operation::Remainder, at, Expression::int(width)),
        ),
    ]);
    Some(
        made.iter()
            .map(|stmt| Statement::substitute(stmt, &digits))
            .collect(),
    )
}

/// The choice between the first copy and the one value the others are.
fn first_and_rest(
    select: &Select,
    stmts: &[Arc<Statement>],
    around: &[Arc<Axis>],
    axis: &Arc<Axis>,
) -> Option<Vec<Arc<Statement>>> {
    let (held, count) = asked(select, around)?;
    if held.name != axis.name || count < 4 {
        return None;
    }
    let own = cone(stmts, select.name)?;
    let read = own.free();
    let cell: Vec<Arc<Axis>> = (around.iter())
        .filter(|held| held.name != axis.name && read.contains(&held.name))
        .cloned()
        .collect();
    let one = |out: bool| {
        let written = match out {
            true => super::plain::expand_calls(&own),
            false => super::plain::expand_calls_but(&own, HashSet::new()),
        };
        let copies = copies(&written.ok()?, select.name, axis, count, &cell)?;
        let rest = &copies[1..];
        let read: Vec<(Body, Shape)> = (rest.iter())
            .map(|copy| Some((copy.body.clone(), shape(copy, &copy.body, true, &|_| None)?)))
            .collect::<Option<_>>()?;
        Some((copies[0].clone(), one_body(rest, &read)?))
    };
    let (first, rest) = one(false).or_else(|| one(true))?;
    let args: Vec<Expression> = cell
        .iter()
        .map(|axis| Expression::var(axis.name.as_str()))
        .collect();
    let high = Expression::var(axis.name.as_str());
    let back = Expression::apply(
        Operation::Maximum,
        vec![
            Expression::binary(Operation::Subtract, high.clone(), Expression::int(1)),
            Expression::int(0),
        ],
    );
    let named = |tail: &str| Name::new(&format!("{}__{tail}", select.name.as_str()));
    let (one, others) = (named("first"), named("rest"));
    let behind = [vec![back], args.clone()].concat();
    Some(vec![
        Call::of(one, &first, args.into()),
        Call::of(others, &rest, behind.into()),
        Arc::new(Statement::Select(Select {
            branches: vec![
                SelectBranch {
                    value: one,
                    select: Expression::binary(Operation::Equal, high, Expression::int(0)),
                },
                SelectBranch {
                    value: others,
                    select: Expression::int(1),
                },
            ]
            .into(),
            ..select.clone()
        })),
    ])
}

/// A call of the one value `select` chooses copies of, at the trip it asks for; `None` where they are no one value. `stmts` are
/// the statements of its scope up to it.
fn one_value(
    select: &Select,
    stmts: &[Arc<Statement>],
    around: &[Arc<Axis>],
) -> Option<Arc<Statement>> {
    let (axis, count) = asked(select, around)?;
    let own = cone(stmts, select.name)?;
    let read = own.free();
    let cell: Vec<Arc<Axis>> = (around.iter())
        .filter(|held| held.name != axis.name && read.contains(&held.name))
        .cloned()
        .collect();
    // What it reads beside loops around it is a value or a trip of a range, which a copy does not carry.
    if read
        .iter()
        .any(|name| *name != axis.name && !cell.iter().any(|held| held.name == *name))
    {
        return None;
    }
    // The values of the steps stay where every copy calls them, and are written out where one does not.
    let one = |out: bool| {
        let written = match out {
            true => super::plain::expand_calls(&own),
            false => super::plain::expand_calls_but(&own, HashSet::new()),
        };
        let copies = copies(&written.ok()?, select.name, &axis, count, &cell)?;
        let read: Vec<(Body, Shape)> = (copies.iter())
            .map(|copy| Some((copy.body.clone(), shape(copy, &copy.body, true, &|_| None)?)))
            .collect::<Option<_>>()?;
        one_body(&copies, &read)
    };
    let value = one(false).or_else(|| one(true))?;
    let args: Exprs = std::iter::once(&axis)
        .chain(&cell)
        .map(|axis| Expression::var(axis.name.as_str()))
        .collect();
    Some(Call::of(select.name, &value, args))
}

/// What `body` computes for `result` at each of the `count` trips of `axis`, each over `cell`: the value the choices take there.
/// `None` where they do not tell the trips apart one by one, or take values of more than one type.
fn copies(
    body: &Body,
    result: Name,
    axis: &Arc<Axis>,
    count: i64,
    cell: &[Arc<Axis>],
) -> Option<Vec<Arc<Subroutine>>> {
    let held = choices(body);
    let alone: HashSet<i64> = (held.values())
        .flat_map(|select| select.branches.iter())
        .filter_map(|branch| match branch.select.as_binary() {
            Some((Operation::Equal, at, number)) if at.as_var() == Some(&axis.name) => {
                number.int_literal()
            }
            _ => None,
        })
        .filter(|trip| (0..count).contains(trip))
        .collect();
    if (alone.len() as i64) < count - 1 {
        return None;
    }
    let types = crate::types::value_types(body);
    let ctx = crate::expr::SimplifyCtx::empty();
    let mut held_at = HashSet::new();
    let mut out = Vec::new();
    for trip in 0..count {
        let at = HashMap::from([(axis.name, Expression::int(trip))]);
        let mut name = result;
        while let Some(select) = held.get(&name) {
            let taken = select.branches.iter().find_map(|branch| {
                let test = branch.select.substitute(&at);
                let test = test.simplify_as(&ctx, ExprClass::Index).unwrap_or(test);
                match test.as_literal().map(|test| test.value.truthy()) {
                    Some(false) => None,
                    Some(true) => Some(Some(branch.value)),
                    None => Some(None),
                }
            });
            name = taken??;
        }
        held_at.insert(types.get(&name));
        let own = cone(body.stmts(), name)?;
        let own = super::simplify::simplify_body(&own.substitute(&at)).ok()?;
        let own = cone(own.stmts(), name)?;
        out.push(Subroutine::new(name, cell.to_vec().into(), own, name, None).ok()?);
    }
    // The choice holds what its values hold, whatever type they promote to together.
    (held_at.len() == 1).then_some(out)
}

/// `copies`, each with what it computes in `read`, as one value over their place.
fn one_body(copies: &[Arc<Subroutine>], read: &[(Body, Shape)]) -> Option<Arc<Subroutine>> {
    let shapes: Vec<Shape> = read.iter().map(|(_, shape)| shape.clone()).collect();
    let from = |base: usize| {
        Some(Taken {
            strides: strides(&shapes[base..])?,
            written: read[base].0.clone(),
            base: base as i64,
        })
    };
    let one = from(0)
        .or_else(|| from(1).filter(|one| is_the_first(&copies[1], one, &copies[0], &read[0].0)))?;
    let sub = &copies[one.base as usize];
    let place = fresh("c", &[&one.written], sub);
    let count = copies.len();
    let own = one.over(place, count, &|_, _| None)?;
    let at = Axis::new(place.as_str(), Dim::static_(count as i64), None);
    let axes: Vec<_> = std::iter::once(at)
        .chain(sub.axes.iter().cloned())
        .collect();
    Subroutine::new(sub.name, axes.into(), own, sub.result, None).ok()
}

/// Whether `one`, the copies behind the first, is `first` at the place nought with each read of a recurrence a step ahead of its
/// first what that starts from. One text is one value, and two texts are compared by their
/// keys.
fn is_the_first(sub: &Arc<Subroutine>, one: &Taken, first: &Arc<Subroutine>, own: &Body) -> bool {
    let started = |call: &Call, args: &[Expression]| {
        let ahead = args.first()?.int_literal()? == -1;
        let Some(Seed::Value(seed)) = call.target.0.seed.as_ref().filter(|_| ahead) else {
            return None;
        };
        Some(Statement::Call(Call {
            name: call.name,
            target: SubroutineRef(seed.clone()),
            args: args[1..].to_vec().into(),
            recur: None,
        }))
    };
    let text = |sub: &Arc<Subroutine>, body: &Body| {
        let written = super::plain::expand_calls_but(body, HashSet::new()).ok()?;
        shape(sub, &written, true, &|_| None)
    };
    one.at(0, &started).is_some_and(|at_nought| {
        text(sub, &at_nought).is_some_and(|asked| text(first, own) == Some(asked))
            || value_key(sub, at_nought)
                .is_some_and(|asked| value_key(first, own.clone()) == Some(asked))
    })
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::{body, text};

    /// Three rows of a product stacked, each written out under a test on its place: `rows` gives each its first row.
    fn stacked(rows: [&str; 3], last: &str) -> String {
        let copy = |at: usize| {
            let row = rows[at];
            format!(
                "      for k{at} in 0..8:\n        x{at} = load X[{row} + r, k{at}]\n        y{at} = load Y[{at}, k{at}]\n        \
                 p{at} = x{at} * y{at}\n        s{at} <- add(s{at}, p{at}) over k{at}\n"
            )
        };
        let copies = [0, 1, 2].map(copy).concat();
        let given = format!(
            "for c in 0..3:\n  for r in 0..4:\n    for j in 0..2:\n{copies}      v = select:\n        s0 when c == 0\n        \
             s1 when c == 1\n        s2 when {last}\n      O[c, r, j] = v\n"
        );
        text(&normalize_body(&body(&given)).unwrap())
    }

    /// Copies whose numbers move by one stride are one value at the place, however the last test says what is left.
    #[test]
    fn copies_at_one_stride_are_one_value() {
        let one = stacked(["0", "4", "8"], "true");
        assert!(
            !one.contains("select") && one.contains("X[r + 4 * c"),
            "{one}"
        );
        assert_eq!(one, stacked(["0", "4", "8"], "c == 2"));
    }

    /// The choice has the type its values have, a half-width one too, which a sum of them would not.
    #[test]
    fn copies_of_a_half_width_type_are_one_value() {
        for dtype in ["f16", "bf16"] {
            let arm = |at: usize| {
                format!(
                    "      {dtype} x{at} = load X[4 * {at} + r, j]\n      {dtype} y{at} = x{at} * x{at}\n"
                )
            };
            let given = format!(
                "for c in 0..3:\n  for r in 0..4:\n    for j in 0..2:\n{}      v = select:\n        y0 when c == 0\n        \
                 y1 when c == 1\n        y2 when true\n      O[c, r, j] = v\n",
                [0, 1, 2].map(arm).concat()
            );
            let one = text(&normalize_body(&body(&given)).unwrap());
            assert!(!one.contains("select") && one.contains("X["), "{one}");
        }
    }

    /// Where one copy reads rows at another stride no one value is all of them, and the choice stays.
    #[test]
    fn copies_at_no_one_stride_stay_a_choice() {
        for rows in [["0", "4", "4"], ["0", "8", "4"], ["8", "4", "4"]] {
            let kept = stacked(rows, "true");
            assert!(kept.contains("select"), "{rows:?} {kept}");
        }
    }
}
