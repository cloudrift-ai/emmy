//! The roll: a chain of values that are one step taken again and again is one recurrence.
//!
//! A Python loop leaves the tracer unrolled: the value step `j` computes reads the value step `j - 1` computed.
//! Joined, each such value is a subroutine that calls the one before it, and written out the chain doubles at every
//! link a step reads at more than one cell. So the roll runs ahead of the writing out, on the body as it is given,
//! and again once the rule for what is a subroutine has named the values of a body given without them
//! ([`normalize_uncached`](super::normalize_uncached)).
//!
//! The roll itself is the roll by skeleton ([`super::skeleton`]): it reads the subroutines a body reaches. What stands
//! here is what offers it values to read. A chain no cell reads twice is left as it is until the kernel is written
//! out, where a chain of additions is the terms of one sum. What still stands as a chain then, its steps statements
//! among the others, has the values that can be its states made subroutines and is rolled too ([`roll_statements`]),
//! so a walk is one recurrence at any number of steps, whichever of its states are read. Values that are one value
//! moved on again and again are one sequence ([`windows_of_one`]).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::copies::{Content, content, sites};
use super::demand::truth;
use super::outline::outline_value;
use super::selects::{lies_in, taken};
use super::skeleton::roll_skeletons;
use super::subroutines::{RETURN, is_store, nest, unnest};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, Interval, SimplifyCtx, affine_form};
use crate::statement::{Call, Select, SelectBranch, Statement, Write};
use crate::{Error, Name, Result};

/// `body` with every chain of values that is a recurrence rolled into one ([`roll_skeletons`]). The roll by skeleton
/// says of no chain why it left it, so the reasons are none.
pub(crate) fn roll_chains(body: &Body) -> Result<(Body, Vec<String>)> {
    Ok((roll_skeletons(body, false)?, Vec::new()))
}

/// `body`, a kernel written out, with a chain of its statements that is a recurrence rolled into one; `body` itself where
/// none is. A walk of which only the last state is read derives none again, so the roll left it as it was joined, and
/// written out its steps are statements among the others. The values that can be its states are made subroutines here
/// for the roll to read: those of one operation over the same kinds of values, some of them computed from others.
pub(super) fn roll_statements(body: &Body) -> Result<Body> {
    let stmts = body.iter_stmts();
    let mut places: HashMap<Name, usize> = HashMap::new();
    let mut reads: Vec<Vec<usize>> = Vec::with_capacity(stmts.len());
    let mut kinds: Vec<String> = Vec::with_capacity(stmts.len());
    let mut classes: HashMap<String, Vec<usize>> = HashMap::new();
    for (at, stmt) in stmts.iter().enumerate() {
        let read = stmt.deps();
        let read: Vec<usize> = (read.iter())
            .filter_map(|name| places.get(name).copied())
            .collect();
        let kind = match &**stmt {
            Statement::Assign(assign) => {
                format!("{:?}", assign.value.operation().map(|(op, _)| op))
            }
            Statement::Select(select) => format!("select {}", select.branches.len()),
            Statement::Load(load) => format!("load {}", load.input),
            other => format!("{:?}", other.ty()),
        };
        if matches!(&**stmt, Statement::Assign(_) | Statement::Select(_)) {
            let mut of: Vec<&str> = read.iter().map(|at| &kinds[*at][..]).collect();
            of.sort_unstable();
            let class = format!("{kind} of {of:?}");
            classes.entry(class).or_default().push(at);
        }
        kinds.push(kind);
        reads.push(read);
        places.extend(stmt.defines().into_iter().map(|name| (name, at)));
    }
    // What the value `at` is computed from, itself among them.
    let reach = |at: usize| -> HashSet<usize> {
        let mut found = HashSet::from([at]);
        let mut open = vec![at];
        while let Some(at) = open.pop() {
            open.extend(reads[at].iter().filter(|read| found.insert(**read)));
        }
        found
    };
    let mut found: Vec<Vec<usize>> = Vec::new();
    for class in classes.into_values().filter(|class| class.len() > 1) {
        // Two steps alike are the least of a chain: the one ahead holds what the later one does, and the first of a walk
        // what it starts from as well. A class without them is left out, which spares most of the work: no value of it
        // is read as a call.
        let reached: HashMap<usize, HashSet<usize>> =
            class.iter().map(|at| (*at, reach(*at))).collect();
        let before = |at: usize| {
            let ahead = class.iter().rev().filter(|held| **held < at);
            ahead.copied().find(|held| reached[&at].contains(held))
        };
        let holds = |at: usize| -> Vec<&str> {
            let before = before(at).map(|before| &reached[&before]);
            let own = |held: &&usize| before.is_none_or(|before| !before.contains(held));
            let held = reached[&at].iter().filter(own);
            let mut held: Vec<&str> = held.map(|held| &kinds[*held][..]).collect();
            held.sort_unstable();
            held
        };
        let steps = |at: &usize| {
            before(*at).is_some_and(|before| {
                let ahead = holds(before);
                let mut left = ahead.iter();
                (holds(*at).iter()).all(|kind| left.any(|other| other == kind))
            })
        };
        if class.iter().any(steps) {
            found.push(class);
        }
    }
    // A walk that starts from a step of another is read after it, as one from that step. Of two chains through the same
    // statements (`x = a * x + b` has its products and its sums) the states of the one are what the last of the other is
    // computed into.
    let reached: Vec<HashSet<usize>> = (found.iter())
        .map(|class| class.iter().flat_map(|at| reach(*at)).collect())
        .collect();
    let from = |one: usize, other: usize| found[other].iter().any(|at| reached[one].contains(at));
    let mut order: Vec<usize> = (0..found.len()).collect();
    order.sort_by_cached_key(|one| {
        let ahead = (0..found.len()).filter(|other| from(*one, *other) && !from(*other, *one));
        (
            ahead.count(),
            std::cmp::Reverse(found[*one].last().copied()),
        )
    });
    let found = order.into_iter().map(|one| found[one].clone());
    for class in found {
        // The first of a walk reads what it starts from where the others read the state before: it is of another kind
        // than they, and is offered with them, as what they read is.
        let mut offered: Vec<usize> = Vec::new();
        let mut open = class.clone();
        while let Some(at) = open.pop() {
            if offered.contains(&at) {
                continue;
            }
            offered.push(at);
            if kinds[at] == kinds[class[0]] {
                let computed = |at: &&usize| matches!(&*stmts[**at], Statement::Assign(_));
                open.extend(reads[at].iter().filter(computed));
            }
        }
        offered.sort_unstable();
        let mut called = body.clone();
        for name in offered.iter().flat_map(|at| stmts[*at].defines()) {
            if let Some((next, _)) = outline_value(&called, name, &[], &[])? {
                called = next;
            }
        }
        let rolled = roll_skeletons(&called, true)?;
        if !rolled.ptr_eq(&called) {
            return Ok(rolled);
        }
    }
    Ok(body.clone())
}

/// A value that is another one moved on: in one range of the parameter `cell` it is `before`, `by` further on, and
/// in the others, as long together as it moves, it holds `rows` of its own.
struct Moved {
    before: Arc<Subroutine>,
    rows: Vec<Rows>,
    cell: usize,
    by: i64,
}

/// What a value holds from one place of a parameter to another: a value over the same cells, read at those alone.
struct Rows {
    value: Arc<Subroutine>,
    from: i128,
    to: i128,
}

/// What `sub` chooses its value with: the select, what is known where it stands and the range of one coordinate each
/// branch takes.
type Choice = (Select, SimplifyCtx, Vec<Option<(Name, i128, i128)>>);

fn choice(sub: &Subroutine) -> Option<Choice> {
    let result =
        |stmt: &Statement| matches!(stmt, Statement::Select(held) if held.name == sub.result);
    let site = sites(&nest(sub, RETURN), &result).pop()?;
    let Statement::Select(chosen) = &*site.stmt else {
        return None;
    };
    Some((chosen.clone(), site.ctx.clone(), taken(chosen, &site.ctx)))
}

/// What the branches of `choice` but `without` hold, each in its range of the parameter `cell` of `sub`, where every
/// one takes one range of it.
fn rows_of(
    sub: &Subroutine,
    (chosen, _, spans): &Choice,
    cell: usize,
    without: Option<usize>,
) -> Result<Option<Vec<Rows>>> {
    let mut rows = Vec::with_capacity(spans.len());
    for (at, (branch, span)) in chosen.branches.iter().zip(spans).enumerate() {
        if Some(at) == without {
            continue;
        }
        let Some((_, from, to)) = span.filter(|(name, ..)| *name == sub.axes[cell].name) else {
            return Ok(None);
        };
        let name = Name::new(&format!("{}__{at}", sub.name));
        let body = sub.body.pruned(&[branch.value])?;
        let value = Subroutine::new(name, sub.axes.clone(), body, branch.value, None)?;
        rows.push(Rows { value, from, to });
    }
    Ok(Some(rows))
}

/// `sub` as another value moved on, where it is one.
fn moved_on(sub: &Arc<Subroutine>) -> Result<Option<Moved>> {
    if sub.is_recurrence() || sub.is_open() {
        return Ok(None);
    }
    let Some(choice) = choice(sub) else {
        return Ok(None);
    };
    let (chosen, ctx, spans) = &choice;
    let extents = |sub: &Subroutine| -> Vec<Dim> {
        sub.axes.iter().map(|axis| axis.extent.clone()).collect()
    };
    for (at, span) in spans.iter().enumerate() {
        let value = chosen.branches[at].value;
        let defined = sub
            .body
            .definitions()
            .get(&value)
            .map(|at| at.stmt().clone());
        let (Some((name, lo, hi)), Some(Statement::Call(call))) = (span, defined.as_deref()) else {
            continue;
        };
        let before = &call.target.0;
        let Some(cell) = sub.axes.iter().position(|axis| axis.name == *name) else {
            continue;
        };
        let Some(extent) = sub.axes[cell].extent.as_static() else {
            continue;
        };
        if before.is_recurrence() || before.is_open() || extents(before) != extents(sub) {
            continue;
        }
        // Where the branch is read the cell moves by one amount, and every other parameter is its own.
        let mut ctx = ctx.clone();
        ctx.ranges.insert(*name, Interval::new(*lo, *hi));
        let mut moves = Vec::with_capacity(call.args.len());
        for (arg, axis) in call.args.iter().zip(sub.axes.iter()) {
            let arg = arg.simplify(&ctx)?;
            moves.push(match affine_form(&arg, &|name| name == axis.name) {
                Some((by, of)) if of.get(&axis.name) == Some(&1) => {
                    by.simplify(&ctx)?.int_literal()
                }
                _ => None,
            });
        }
        let Some(by) = moves[cell] else { continue };
        let stay = (moves.iter().enumerate()).all(|(at, by)| at == cell || *by == Some(0));
        // What is left of the window before lies at its far end, and the rows of its own fill the rest.
        let held = match by > 0 {
            true => (0, i128::from(extent - by) - 1),
            false => (i128::from(-by), i128::from(extent) - 1),
        };
        if by == 0 || !stay || (*lo, *hi) != held {
            continue;
        }
        if let Some(rows) = rows_of(sub, &choice, cell, Some(at))? {
            let before = before.clone();
            return Ok(Some(Moved {
                before,
                rows,
                cell,
                by,
            }));
        }
    }
    Ok(None)
}

/// `body` with the values that are one value moved on again and again one sequence, each read at its place in it: a
/// window that takes in a row and lets one go, step by step, is a window of the rows one after another. Written out,
/// each window is a choice of its own among the rows it holds, and no two of a short walk show what they share.
pub(super) fn windows_of_one(body: &Body) -> Result<Body> {
    let mut current = body.clone();
    // Each round takes the choices of one walk out of the body.
    while let Some(next) = one_sequence(&current)? {
        current = next;
    }
    Ok(current)
}

fn one_sequence(body: &Body) -> Result<Option<Body>> {
    let mut subs: Vec<Arc<Subroutine>> = Vec::new();
    body.map_reached(&mut |sub: Arc<Subroutine>| {
        subs.push(sub.clone());
        Ok::<_, Error>(sub)
    })?;
    // Each value that is moved on, by what it is moved on from: where two go on from one, they are two walks.
    let mut next: HashMap<Content, Vec<(Content, Moved)>> = HashMap::new();
    for sub in &subs {
        if let Some(moved) = moved_on(sub)? {
            let held = next.entry(content(&moved.before)).or_default();
            if !held.iter().any(|(known, _)| *known == content(sub)) {
                held.push((content(sub), moved));
            }
        }
    }
    let led: HashSet<Content> = next.values().flatten().map(|(to, _)| to.clone()).collect();
    for first in &subs {
        let start = content(first);
        if led.contains(&start) {
            continue;
        }
        let mut of = vec![start];
        let mut walk: Vec<&Moved> = Vec::new();
        while let Some([(to, moved)]) = next.get(&of[walk.len()]).map(|held| &held[..])
            && walk
                .first()
                .is_none_or(|one| one.cell == moved.cell && one.by.signum() == moved.by.signum())
        {
            of.push(to.clone());
            walk.push(moved);
        }
        // The definitions are told apart by name, so no other value may go by the name of one of these.
        let clash = (subs.iter().filter(|sub| of.contains(&content(sub)))).any(|sub| {
            (subs.iter()).any(|other| other.name == sub.name && !of.contains(&content(other)))
        });
        if walk.is_empty() || clash {
            continue;
        }
        let cell = walk[0].cell;
        let (whole, places) = sequence(first, &walk)?;
        let place: HashMap<Name, i64> = (subs.iter())
            .filter_map(|sub| {
                let at = of.iter().position(|held| *held == content(sub))?;
                Some((sub.name, places[at]))
            })
            .collect();
        // A row that reads a window of the walk is no row of one sequence.
        let mut reads = false;
        whole.map_reached(&mut |sub: Arc<Subroutine>| {
            reads |= of.contains(&content(&sub)) && place.contains_key(&sub.name);
            Ok::<_, Error>(sub)
        })?;
        if reads {
            continue;
        }
        return body
            .map_reached(&mut |sub: Arc<Subroutine>| {
                let Some(place) = place.get(&sub.name) else {
                    return Ok(sub);
                };
                let mut args = sub.its_cell().to_vec();
                args[cell] = moved_by(&args[cell], *place);
                let read = Call::of(sub.result, &whole, args.into());
                sub.with_parts(sub.axes.clone(), Body::new(vec![read]), None)
            })
            .map(Some);
    }
    Ok(None)
}

fn moved_by(at: &Expression, by: i64) -> Expression {
    Expression::binary(Operation::Add, at.clone(), Expression::int(by))
}

/// The sequence the values of `walk` are windows of, and where in it each of them starts, from `first` on: the rows
/// of the first, and past them, or ahead of them where the windows move down, the ones each next value brings.
fn sequence(first: &Arc<Subroutine>, walk: &[&Moved]) -> Result<(Arc<Subroutine>, Vec<i64>)> {
    let cell = walk[0].cell;
    let window = &first.axes[cell];
    let extent = window.extent.as_static().unwrap_or_default();
    let all: i64 = walk.iter().map(|moved| moved.by.abs()).sum();
    let mut places = vec![if walk[0].by > 0 { 0 } else { all }];
    for moved in walk {
        places.push(places[places.len() - 1] + moved.by);
    }
    // A first window that is no choice over its rows brings them as one value.
    let own = match choice(first) {
        Some(choice) => rows_of(first, &choice, cell, None)?,
        None => None,
    };
    let own = match own {
        Some(rows) => rows,
        None => vec![Rows {
            value: Subroutine::new(
                Name::new(&format!("{}__0", first.name)),
                first.axes.clone(),
                first.body.clone(),
                first.result,
                None,
            )?,
            from: 0,
            to: i128::from(extent) - 1,
        }],
    };
    let windows = std::iter::once(&own).chain(walk.iter().map(|moved| &moved.rows));
    let mut rows: Vec<(&Rows, i64)> = (windows.zip(&places))
        .flat_map(|(rows, place)| rows.iter().map(|rows| (rows, *place)))
        .collect();
    rows.sort_by_key(|(rows, place)| rows.from + i128::from(*place));
    let at = Expression::var(&window.name);
    let mut stmts = Vec::with_capacity(rows.len() + 1);
    let mut branches = Vec::with_capacity(rows.len());
    for (position, (held, place)) in rows.iter().enumerate() {
        let moved = i128::from(*place);
        let test = lies_in(&at, held.from + moved, held.to + moved);
        let mut args = first.its_cell().to_vec();
        // A row another value brings reads this one at the first cell it has.
        args[cell] = Expression::new(Expr::Ternary(
            test.clone(),
            moved_by(&at, -place),
            Expression::int(held.from as i64),
        ));
        let value = Name::new(&format!("_row{position}"));
        stmts.push(Call::of(value, &held.value, args.into()));
        let last = position + 1 == rows.len();
        branches.push(SelectBranch {
            value,
            select: match last {
                true => truth(true),
                false => test,
            },
        });
    }
    let result = Name::from("_rows");
    stmts.push(Arc::new(Statement::Select(Select {
        name: result,
        branches: branches.into(),
    })));
    let mut axes = first.axes.to_vec();
    axes[cell] = Axis::new(&window.name, Dim::static_(extent + all), None);
    let name = Name::new(&format!("{}__rows", first.name));
    let whole = Subroutine::new(name, axes.into(), Body::new(stmts), result, None)?;
    Ok((whole, places))
}

/// What a step's kernel stores to one buffer ([`stored`]): the statements, the axis of each index entry, the value.
pub(super) type Stored = (Body, Vec<Option<Arc<Axis>>>, Name);

/// What `walked`, the kernel of a step, stores to `output`: the statements it is computed with, the loops around
/// its store taken off, the axis of each entry of the store's index and the name of the value. An entry of one
/// position has no loop left, and so no axis.
pub(super) fn stored(walked: &Body, output: Name) -> Result<Stored> {
    // The kernel with that store alone, as the kernel that stores a subroutine is.
    let alone = walked
        .map_stmts(&mut |stmt| match &**stmt {
            Statement::Write(write) if write.output == output => {
                Some(Arc::new(Statement::Write(Write {
                    output: Name::from(RETURN),
                    ..write.clone()
                })))
            }
            Statement::Write(_) => None,
            _ => Some(stmt.clone()),
        })
        .pruned(&[])?;
    let (flat, around, store) = unnest(&alone, &is_store)?;
    let mut axes = Vec::with_capacity(store.index.len());
    for cell in store.index.iter() {
        axes.push(match cell.as_var() {
            Some(bound) => Some(
                around
                    .iter()
                    .find(|axis| axis.name == *bound)
                    .cloned()
                    .ok_or_else(|| Error::Value("a step stores at a name no loop binds".into()))?,
            ),
            None => None,
        });
    }
    Ok((Body::new(flat), axes, store.values[0]))
}

#[cfg(test)]
mod tests {
    use super::roll_chains;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// The states of a chain are its values whether the body names them or not.
    #[test]
    fn a_chain_is_one_recurrence_whether_or_not_its_values_are_named() {
        let named = "sub y0(p in 0..5) -> v:
  x = load X[0, p]
  v = exp(x)
sub s1(p in 0..5) -> v:
  a = call y0[X](p)
  x = load X[1, p]
  b = exp(x)
  v = a * b
for t in 0..3:
  for j in 0..5:
    y0 = call y0[X](j)
    s1 = call s1[X](j)
    x2 = load X[2, j]
    y2 = exp(x2)
    s2 = s1 * y2
    v = select:
      y0 when 0 == t
      s1 when 1 == t
      s2 when true
    out[t, j] = v";
        let plain = "for t in 0..3:
  for j in 0..5:
    x0 = load X[0, j]
    y0 = exp(x0)
    x1 = load X[1, j]
    y1 = exp(x1)
    s1 = y0 * y1
    x2 = load X[2, j]
    y2 = exp(x2)
    s2 = s1 * y2
    v = select:
      y0 when 0 == t
      s1 when 1 == t
      s2 when true
    out[t, j] = v";
        let once = normalize_body(&body(plain)).unwrap();
        let seen = text(&once);
        assert_eq!(seen.matches(" seed ").count(), 1, "{seen}");
        assert_eq!(text(&afresh(&seen)), seen);
        assert_eq!(text(&normalize_body(&body(named)).unwrap()), seen);
    }

    /// A state held in a buffer makes `b`, `b + u` and `b + 2 * u` a chain. The kernel written out is what the lift
    /// made of it, so only its normal form rolls one.
    #[test]
    fn a_body_written_out_gains_no_recurrence() {
        let held = body(
            "for t in 1..3:
  for i in 0..4:
    back = load state[t - 1, i]
    x = load a[t, i]
    u = x * back
    b = load b[t, i]
    s = u + b
    o = s + u
    state[t, i] = s
    out[t, i] = o",
        );
        let seen = text(&crate::normalize::written_out(&held).unwrap());
        assert!(!seen.contains("call "), "{seen}");
    }

    /// A state over four by four cells, each step a product of the state before with a matrix of the step: the
    /// state is read at other cells than the one a step stores, so written out every step derives the one before.
    fn products(steps: usize, seed: &str) -> String {
        let mut text = format!("sub start(i in 0..4, j in 0..4) -> z:\n  {seed}\n");
        let mut before = "start".to_string();
        let mut buffers = if seed.contains("load") { "S" } else { "" }.to_string();
        for step in 0..steps {
            text.push_str(&format!(
                "sub s{step}(i in 0..4, j in 0..4) -> v:
  for k in 0..4:
    x = call {before}[{buffers}](i, k)
    w = load W[{step}, k, j]
    y = x * w
    acc <- add(acc, y) over k
  u = load U[{step}, i, j]
  v = acc + u
"
            ));
            before = format!("s{step}");
            buffers = if seed.contains("load") {
                "S, W, U"
            } else {
                "W, U"
            }
            .to_string();
        }
        text.push_str(&format!(
            "for a in 0..4:
  for b in 0..4:
    p = call {before}[{buffers}](a, b)
    out[a, b] = p"
        ));
        text
    }

    #[test]
    fn a_chain_of_steps_that_read_the_state_at_other_cells_is_one_recurrence() {
        for (seed, steps) in [
            ("let f32 z = 0.0", 3),
            ("z = load S[i, j]", 3),
            ("let f32 z = 0.0", 2),
        ] {
            let given = body(&products(steps, seed));
            let (rolled, refused) = roll_chains(&given).unwrap();
            let spelled = text(&rolled);
            assert!(refused.is_empty(), "{refused:?}");
            assert_eq!(spelled.matches(" seed ").count(), 1, "{spelled}");
            assert!(
                spelled.contains(&format!("_step in 0..{steps}")),
                "{spelled}"
            );
            assert!(spelled.contains("recur(_step - 1, "), "{spelled}");
            // The body reads the recurrence at its last step, and the form is final.
            assert!(
                spelled.contains(&format!("({}, a, b)", steps - 1)),
                "{spelled}"
            );
            let normal = normalize_body(&given).unwrap();
            assert_eq!(
                text(&normal).matches(" seed ").count(),
                1,
                "{}",
                text(&normal)
            );
            let again = written_out_afresh(&text(&normal));
            assert!(again == normal, "{}\n{}", text(&normal), text(&again));
        }
    }

    /// A window of three values that takes one more at each step and drops its first. Each state is a choice among
    /// values that are there already, so the chain is none.
    #[test]
    fn a_chain_whose_steps_only_move_the_state_is_no_recurrence() {
        let mut text = "sub s0(p in 0..3) -> z:\n  z = load A[p]\n".to_string();
        for step in 1..5 {
            let before = step - 1;
            let given = if step == 1 { "A" } else { "A, X" };
            text.push_str(&format!(
                "sub s{step}(p in 0..3) -> v:
  a = call s{before}[{given}](p < 2 ? p + 1 : 0)
  b = load X[{before}]
  v = select:
    a when p < 2
    b when true
"
            ));
        }
        text.push_str("for i in 0..3:\n  v = call s4[A, X](i)\n  out[i] = v");
        let given = body(&text);
        let (_, refused) = roll_chains(&given).unwrap();
        assert!(
            refused
                .iter()
                .any(|why| why.contains("only moves its state")),
            "{refused:?}"
        );
        let normal = crate::normalize::testing::text(&normalize_body(&given).unwrap());
        assert!(!normal.contains("recur("), "{normal}");
        assert!(
            normal.contains("load X[i + 1]") || normal.contains("load X[a0 + 1]"),
            "{normal}"
        );
    }

    /// A forward substitution over the rows of a five by five matrix, a row a step: row `r` takes the rows before
    /// it. The step of the first row sums over one row, so it holds no loop where the others hold one.
    fn rows() -> String {
        let mut text =
            "sub start(i in 0..5, j in 0..5) -> z:\n  f32 z = load A[i, j]\n".to_string();
        let mut before = "start".to_string();
        for row in 1..5 {
            text.push_str(&format!(
                "sub s{row}(i in 0..5, j in 0..5) -> v:
  for m in 0..{row}:
    coef = call {before}[A]({row}, m)
    x = call {before}[A](m, j)
    p = coef * x
    acc <- add(acc, p) over m
  own = call {before}[A]({row}, j)
  new = acc + own
  old = call {before}[A](i, j)
  v = select:
    new when {row} == i && j < {row}
    old when true
"
            ));
            before = format!("s{row}");
        }
        text.push_str(&format!(
            "for a in 0..5:
  for b in 0..5:
    p = call {before}[A](a, b)
    out[a, b] = p"
        ));
        text
    }

    #[test]
    fn a_step_at_the_edge_of_a_walk_is_the_others_body_at_its_place() {
        let given = body(&rows());
        let (rolled, refused) = roll_chains(&given).unwrap();
        let spelled = text(&rolled);
        assert!(refused.is_empty(), "{refused:?}");
        // Every row is a step, the first among them, and the walk starts from the matrix.
        assert_eq!(spelled.matches(" seed ").count(), 1, "{spelled}");
        assert!(spelled.contains("_step in 0..4"), "{spelled}");
        assert!(spelled.contains("(3, a, b)"), "{spelled}");
        let normal = normalize_body(&given).unwrap();
        let again = written_out_afresh(&text(&normal));
        assert!(again == normal, "{}\n{}", text(&normal), text(&again));
    }

    /// A guard of the row a step writes is the end of a range at the last row, and no other row's.
    #[test]
    fn a_step_whose_guard_folds_at_the_last_row_is_a_step() {
        let mut guarded = rows()
            .replace("[A]", "[A, B]")
            .replace("start[A, B]", "start[A]");
        for row in 1..5 {
            let own = format!("({row}, j)\n");
            guarded = guarded.replace(&own, &format!("{own}  b = load B[{row} == i ? j : 0]\n"));
        }
        let guarded = guarded.replace("new = acc + own", "far = own * b\n  new = acc + far");
        let (rolled, refused) = roll_chains(&body(&guarded)).unwrap();
        assert!(refused.is_empty(), "{refused:?}");
        assert!(text(&rolled).contains("_step in 0..4"), "{}", text(&rolled));
    }

    /// A select of the values `r0`, `r1` and so on by the coordinate `t`.
    fn stacked(count: usize) -> String {
        let last = count - 1;
        let row = |t| format!("      r{t} when {t} == t\n");
        let rows: String = (0..last).map(row).collect();
        format!("    v = select:\n{rows}      r{last} when true\n")
    }

    #[test]
    fn a_cell_of_one_value_is_no_cell_of_a_walks_state() {
        // `s = a[t] * s + u[t]` from a row of `S`: states that are rows, as a stack takes them, and tables of one row, as
        // a concatenation does.
        let walk = |axis: &str, at: &str, start: &str| {
            let mut text = String::new();
            let mut before = format!("load S[{start}]");
            for t in 0..4 {
                text.push_str(&format!(
                    "sub s{t}({axis}j in 0..8) -> v:
  x = {before}
  a = load A[{t}, j]
  u = load U[{t}, j]
  y = a * x
  v = u + y
"
                ));
                before = format!("call s{t}[S, A, U]({at}j)");
            }
            let read = |t| format!("    r{t} = call s{t}[S, A, U]({at}j)\n");
            let reads: String = (0..4).map(read).collect();
            let given = format!(
                "{text}for t in 0..4:\n  for j in 0..8:\n{reads}{}    out[t, j] = v",
                stacked(4)
            );
            crate::normalize::testing::text(&normalize_body(&body(&given)).unwrap())
        };
        let stack = walk("", "", "j");
        assert_eq!(stack.matches(" = load A[").count(), 1, "{stack}");
        assert_eq!(walk("i in 0..1, ", "0, ", "j"), stack);
        // From the row turned around it is another walk: the first step reads no cell of the state.
        let turned = walk("i in 0..1, ", "0, ", "7 - j");
        assert_eq!(turned.matches(" = load A[").count(), 2, "{turned}");
    }

    #[test]
    fn the_later_steps_say_which_of_two_values_a_walk_starts_from() {
        // A running sum of rows of a product. Its first state is the sum of two of them: either could be the start.
        let sums = |rows: [usize; 5]| {
            let mut text = String::new();
            for row in rows {
                text.push_str(&format!(
                    "sub y{row}(j in 0..8) -> s:
  for k in 0..4:
    a = load A[{row}, k]
    b = load B[k, j]
    p = a * b
    s <- add(s, p) over k
"
                ));
            }
            let mut before = format!("y{}", rows[0]);
            for (t, row) in rows[1..].iter().enumerate() {
                text.push_str(&format!(
                    "sub t{t}(j in 0..8) -> v:
  x = call {before}[A, B](j)
  y = call y{row}[A, B](j)
  v = x + y
"
                ));
                before = format!("t{t}");
            }
            let read = |t| format!("    r{t} = call t{t}[A, B](j)\n");
            let reads: String = (0..4).map(read).collect();
            let given = format!(
                "{text}for t in 0..4:\n  for j in 0..8:\n{reads}{}    out[t, j] = v",
                stacked(4)
            );
            crate::normalize::testing::text(&roll_chains(&body(&given)).unwrap().0)
        };
        for (rows, start) in [([1, 0, 2, 4, 6], "y1"), ([5, 1, 2, 3, 4], "y5")] {
            let seen = sums(rows);
            assert!(seen.contains("_step in 0..4"), "{seen}");
            assert!(seen.contains(&format!(" seed {start}[")), "{seen}");
        }
        // The row ahead of the others is a step too: the walk starts from zero.
        assert!(sums([0, 1, 2, 3, 4]).contains("_step in 0..5"));
        // Rows at no stride are no steps of one walk, whichever of the two it would start from.
        let seen = sums([0, 1, 2, 4, 7]);
        assert!(!seen.contains("_step in 0..4"), "{seen}");
    }

    /// `steps` of `x = A[t] * x + B[t]` from `S`, of which the last `kept` states are stored, as statements.
    fn statements(steps: usize, kept: usize) -> String {
        let mut text = "for j in 0..8:\n  q = load S[j]\n".to_string();
        let mut before = "q".to_string();
        for t in 0..steps {
            text.push_str(&format!(
                "  a{t} = load A[{t}, j]\n  b{t} = load B[{t}, j]\n  p{t} = a{t} * {before}\n  q{t} = p{t} + b{t}\n"
            ));
            before = format!("q{t}");
        }
        for at in 0..kept {
            text.push_str(&format!("  out[{at}, j] = q{}\n", steps - 1 - at));
        }
        text
    }

    fn normal(given: &str) -> String {
        let once = normalize_body(&body(given)).unwrap();
        assert_eq!(afresh(&text(&once)), once, "{}", text(&once));
        text(&once)
    }

    #[test]
    fn a_walk_is_one_recurrence_at_any_number_of_steps_and_states_read() {
        let joined = |steps: usize, kept: usize| {
            let mut text = String::new();
            let mut before = "load S[j]".to_string();
            for t in 0..steps {
                text.push_str(&format!(
                    "sub q{t}(j in 0..8) -> q:\n  a = load A[{t}, j]\n  x = {before}\n  p = a * x\n  b = load B[{t}, j]\n  q = p + b\n"
                ));
                before = format!("call q{t}[A, S, B](j)");
            }
            text.push_str("for j in 0..8:\n");
            for at in 0..kept {
                let t = steps - 1 - at;
                text.push_str(&format!(
                    "  v{at} = call q{t}[A, S, B](j)\n  out[{at}, j] = v{at}\n"
                ));
            }
            text
        };
        for steps in [2, 3, 4, 6] {
            for kept in [1, 2] {
                let seen = normal(&statements(steps, kept));
                assert_eq!(seen, normal(&joined(steps, kept)), "{steps} steps, {kept}");
                assert_eq!(seen.matches(" = load A[").count(), 1, "{seen}");
            }
        }
        // Steps that each read a buffer of their own are no steps of one walk.
        let other = statements(3, 1).replace("load A[1", "load C[1");
        let seen = normal(&other.replace("load A[2", "load D[2"));
        assert!(!seen.contains("recur("), "{seen}");
    }

    #[test]
    fn every_walk_of_a_kernel_rolls_whichever_stands_first() {
        let one = statements(4, 1);
        let lines = |text: &str| text.split_once('\n').unwrap().1.to_string();
        let mut other = lines(&statements(6, 1));
        for (from, to) in [
            ("out[", "far["),
            ("load A", "load C"),
            (" b", " e"),
            (" a", " c"),
            (" p", " r"),
            (" q", " t"),
        ] {
            other = other.replace(from, to);
        }
        let both = normal(&(one.clone() + &other));
        assert_eq!(both.matches("recur(").count(), 2, "{both}");
        let turned = "for j in 0..8:\n".to_string() + &other + &lines(&one);
        assert_eq!(normal(&turned), both);
    }

    /// A walk that starts from one of the states of another starts from that state, whichever it is, and no step of the
    /// other is spelled again.
    #[test]
    fn a_walk_that_starts_from_a_step_of_another_is_read_after_it() {
        fn walk(
            text: &mut String,
            (name, buffer): (&str, &str),
            rows: usize,
            from: &str,
            step: &str,
        ) {
            let mut state = from.to_string();
            for row in 0..rows {
                let read = format!("{name}x{row}");
                let next = step.replace('s', &state).replace('y', &read);
                state = format!("{name}{row}");
                text.push_str(&format!(
                    "  {read} = load {buffer}[{row}, j]\n  {state} = {next}\n  {buffer}_out[{row}, j] = {state}\n"
                ));
            }
        }
        for at in 0..5 {
            let mut text = "for j in 0..5:\n  z = load Z[j]\n".to_string();
            walk(&mut text, ("a", "X"), 5, "z", "y + y * s");
            walk(&mut text, ("b", "Y"), 4, &format!("a{at}"), "maximum(s, y)");
            let seen = normal(&text);
            let counted = |what: &str| seen.matches(what).count();
            assert_eq!((counted(" seed "), counted(" = load X[")), (2, 1), "{seen}");
            assert!(seen.contains(&format!("({at}, p0)")), "{seen}");
        }
    }

    #[test]
    fn a_walk_whose_first_state_is_its_step_from_the_neutral_value_starts_there() {
        // Each row taken into the one state, every state stored: from the first row, and from a value before it.
        let walk = |op: &str, start: Option<&str>| {
            let taken =
                |before: &str, row: usize| op.replace('s', before).replace('y', &format!("y{row}"));
            let mut text = "for j in 0..8:\n".to_string();
            for row in 0..5 {
                text.push_str(&format!(
                    "  f32 x{row} = load X[{row}, j]\n  y{row} = exp(x{row})\n"
                ));
            }
            match start {
                None => text.push_str("  s0 = y0\n"),
                Some(start) => {
                    let first = taken("z", 0);
                    text.push_str(&format!("  let f32 z = {start}\n  s0 = {first}\n"));
                }
            }
            for row in 1..5 {
                let next = taken(&format!("s{}", row - 1), row);
                text.push_str(&format!("  s{row} = {next}\n"));
            }
            for row in 0..5 {
                text.push_str(&format!("  out[{row}, j] = s{row}\n"));
            }
            normal(&text)
        };
        for (op, neutral) in [
            ("s + y", "0.0"),
            ("y * s", "1.0"),
            ("maximum(s, y)", "-inf"),
        ] {
            let seen = walk(op, None);
            assert_eq!(seen, walk(op, Some(neutral)), "{op}");
            assert!(seen.contains("(p0 in 0..5, p1 in 0..8)"), "{seen}");
        }
        // Less each row, the first state is no step from zero: that is the first row with its sign turned.
        let seen = walk("s - y", None);
        assert!(seen.contains("(p0 in 0..4, p1 in 0..8)"), "{seen}");
        assert_ne!(seen, walk("s - y", Some("0.0")));
    }

    /// A triangular solve in place over `rows` rows: row `r` gains its product with the rows ahead of it, of which row 1
    /// has one, taken as `first` says.
    fn solve(rows: usize, first: &str) -> String {
        let mut text = "sub m0(r in 0..N, c in 0..N) -> v:\n  f32 v = load X[r, c]\n".to_string();
        for row in 1..rows {
            let before = row - 1;
            let sum = match row {
                1 => format!("  a = call m0[X](0, c)\n  b = call m0[X](1, 0)\n  s = {first}\n"),
                _ => format!(
                    "  for k in 0..{row}:
    a = call m{before}[X](k, c)
    b = call m{before}[X]({row}, k)
    p = a * b
    s <- add(s, p) over k
"
                ),
            };
            text.push_str(&format!(
                "sub t{row}(c in 0..{row}) -> v:
{sum}  x = call m{before}[X]({row}, c)
  v = x + s
sub m{row}(r in 0..N, c in 0..N) -> v:
  x = call m{before}[X](r, c)
  y = call t{row}[X](r == {row} && c < {row} ? c : 0)
  v = select:
    y when r == {row} && c < {row}
    x when true
"
            ));
        }
        text.push_str(&format!(
            "for r in 0..N:\n  for c in 0..N:\n    v = call m{}[X](r, c)\n    out[r, c] = v\n",
            rows - 1
        ));
        text.replace('N', &rows.to_string())
    }

    #[test]
    fn a_walk_of_two_steps_is_the_walk_of_more() {
        // The form with its integers and the names that follow from them left out.
        let bare = |text: &str| -> Vec<String> {
            text.split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|word| !word.starts_with("s_") && word.parse::<i64>().is_err())
                .map(str::to_owned)
                .collect()
        };
        let held = normal(&solve(5, "a * b"));
        for rows in [3, 4, 6] {
            let seen = normal(&solve(rows, "a * b"));
            assert_eq!(bare(&seen), bare(&held), "{rows} rows: {seen}");
        }
        // One whose first row is another computation is no walk of two steps.
        let seen = normal(&solve(3, "a + b"));
        assert!(!seen.contains("recur("), "{seen}");
    }

    #[test]
    fn a_step_that_would_read_one_row_twice_is_no_step_ahead() {
        // `s3` is `x7 - x5 + s1`, and `s1` is the start. `x0 - x0` added to the start is the start too, of a row the
        // kernel does not read.
        let mut source = "for j in 0..5:\n  s = load S[j]\n".to_string();
        for (at, row) in [3, 3, 5, 7].iter().enumerate() {
            let before = match at {
                0 => "s".to_string(),
                _ => format!("s{}", at - 1),
            };
            source.push_str(&format!(
                "  x{at} = load X[{row}, j]\n  s{at} = x{at} - {before}\n  out[{at}, j] = s{at}\n"
            ));
        }
        let seen = normal(&source);
        assert!(!seen.contains("* p0, p1]"), "{seen}");
    }

    /// Two walks, one after the other: `columns` steps that each divide a column by its sum, then `rows` steps that
    /// each divide a row by its sum, from where the first walk stood.
    fn walks(columns: usize, rows: usize, batch: bool) -> String {
        // The values a join stores stand over every cell of their buffer, a batch of one among them.
        let (cell, zero) = if batch {
            ("b in 0..1, ", "0, ")
        } else {
            ("", "")
        };
        let mut text =
            format!("sub start({cell}i in 0..4, j in 0..4) -> z:\n  z = load X[{zero}i, j]\n");
        let mut before = "start".to_string();
        for step in 0..columns + rows {
            let (at, name) = match step < columns {
                true => ("m, j", format!("c{step}")),
                false => ("i, m", format!("r{}", step - columns)),
            };
            text.push_str(&format!(
                "sub {name}({cell}i in 0..4, j in 0..4) -> v:
  for m in 0..4:
    x = call {before}[X]({zero}{at})
    acc <- add(acc, x) over m
  own = call {before}[X]({zero}i, j)
  v = own / acc
"
            ));
            before = name;
        }
        text.push_str(&format!(
            "for a in 0..4:
  for b in 0..4:
    p = call {before}[X]({zero}a, b)
    out[{zero}a, b] = p"
        ));
        text
    }

    #[test]
    fn a_walk_that_starts_from_another_walks_state_is_a_recurrence_whichever_rolls_first() {
        // The longer walk takes more of the body and rolls first: the columns, then the rows, and the rows first.
        // A state the join stores stands over a batch of one, which is no cell of the recurrence the first walk
        // rolls into: the second walk starts from that recurrence all the same.
        for (columns, rows, batch) in [
            (3, 2, false),
            (2, 3, false),
            (2, 2, false),
            (3, 2, true),
            (2, 3, true),
            (2, 2, true),
        ] {
            let given = body(&walks(columns, rows, batch));
            let (rolled, refused) = roll_chains(&given).unwrap();
            let spelled = text(&rolled);
            assert!(refused.is_empty(), "{columns} {rows}: {refused:?}");
            assert_eq!(
                spelled.matches(" seed ").count(),
                2,
                "{columns} {rows}: {spelled}"
            );
            for steps in [columns, rows] {
                assert!(
                    spelled.contains(&format!("_step in 0..{steps}")),
                    "{spelled}"
                );
            }
            // The rows start from the state the columns end in, and the body reads the rows' last state.
            let read = format!("({}, i, j)", columns - 1);
            assert_eq!(
                spelled.matches(&read).count(),
                1,
                "{columns} {rows}: {spelled}"
            );
            assert!(
                spelled.contains(&format!("({}, a, b)", rows - 1)),
                "{spelled}"
            );
            let normal = normalize_body(&given).unwrap();
            let again = written_out_afresh(&text(&normal));
            assert!(again == normal, "{}\n{}", text(&normal), text(&again));
        }
    }

    #[test]
    fn steps_that_read_every_place_where_the_one_before_does_are_no_recurrence() {
        // Four values, each `step` of the one before, given as statements and as subroutines, with every state stored.
        let given = |step: &dyn Fn(usize) -> String, joined: bool| {
            let mut text = String::new();
            let mut body = "for i in 0..4:\n  x0 = load S[i]\n".to_string();
            for at in 0..4 {
                if joined {
                    let before = match at {
                        0 => "load S[i]".to_string(),
                        _ => format!("call s{}[S, A](i)", at - 1),
                    };
                    let step = step(at).replace(&format!("x{at}"), "x");
                    text.push_str(&format!(
                        "sub s{at}(i in 0..4) -> v:\n  x = {before}\n  a = load A[{at}, i]\n  v = {step}\n"
                    ));
                    body.push_str(&format!("  x{} = call s{at}[S, A](i)\n", at + 1));
                } else {
                    let step = step(at).replace(" a ", &format!(" a{at} "));
                    body.push_str(&format!(
                        "  a{at} = load A[{at}, i]\n  x{} = {step}\n",
                        at + 1
                    ));
                }
                body.push_str(&format!("  out[{at}, i] = x{}\n", at + 1));
            }
            normal(&(text + body.trim_end()))
        };
        // One function applied again and again is the operations it is, whoever reads a state.
        for step in ["tanh(x{})", "x{} - 1.0"] {
            let step = |at: usize| step.replace("{}", &at.to_string());
            let seen = given(&step, false);
            assert!(!seen.contains("recur("), "{seen}");
            assert_eq!(seen, given(&step, true));
        }
        let power = given(&|at| format!("x{at} * x0"), false);
        assert!(!power.contains("recur("), "{power}");
        // With a row of its own each, they walk the rows.
        let rows = |at: usize| format!("x{at} * a + a ");
        let seen = given(&rows, false);
        assert_eq!(seen.matches("recur(").count(), 1, "{seen}");
        assert_eq!(seen, given(&rows, true));
    }

    #[test]
    fn a_step_whose_reads_are_alike_moves_each_to_the_one_it_was_checked_against() {
        // The second step reads rows 2 and 4 where the first read 2 and 1: one read stays and one moves by 3.
        let seen = text(
            &normalize_body(&body(
                "for j in 0..5:
  for k in 0..3:
    f32 x0 = load X[2, k + j]
    f32 x1 = load X[0, k + j]
    y1 = exp(x1)
    z1 = -y1
    s1 = x0 * z1
    f32 x2 = load X[1, k + j]
    s2 = s1 * x2
    f32 x3 = load X[2, k + j]
    s3 = s2 * x3
    f32 x4 = load X[4, k + j]
    s4 = s3 * x4
    acc <- maximum(acc, s4) over k
  out[j] = acc",
            ))
            .unwrap(),
        );
        assert!(seen.contains("load X[3 * p0 + 1, p1]"), "{seen}");
        assert!(seen.contains("load X[2, p1]"), "{seen}");
    }
}
