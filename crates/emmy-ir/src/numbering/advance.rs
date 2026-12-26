//! Blocks that are one computation at several places, and what tells the places apart.
//!
//! A block is read with its integers apart ([`Apart`]): what is left is its skeleton, and two blocks of one skeleton
//! are one computation at two places. What each integer is at each of the blocks is one table ([`Holes`]), and the
//! two finders of repeated work read it:
//!
//! - *The roll* reads it along a chain of steps ([`prove`]): the steps are one step taken again and again where every
//!   integer moves by one amount from each to the next, and the step at any place in the walk is the first with each
//!   integer at its place ([`Proved::at`]).
//! - *The rule for what is a subroutine* reads it over the values of a body ([`Holes::apart`]): an integer that is
//!   not the same at every value is a parameter, and each value passes its own.
//!
//! The first block with an expression at each such integer is written by one function ([`at_its_nodes`]).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::{Apart, Site, spelled_key};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx};
use crate::solver::Placed;
use crate::statement::{Loop, Statement};

/// The integers of blocks of one skeleton: where each is written in the first block, and what it is at each block.
#[derive(Debug, Clone)]
pub struct Holes {
    places: Vec<usize>,
    values: Vec<Vec<i64>>,
}

impl Holes {
    /// The integers of `first`, a block read with its integers apart.
    pub fn of(first: &Apart) -> Holes {
        Holes {
            places: first.integers.iter().map(|site| site.place).collect(),
            values: (first.integers.iter())
                .map(|site| vec![site.value])
                .collect(),
        }
    }

    /// `other`, a block of the first one's skeleton, as one more place; `false` where it holds another count of
    /// integers, and is taken for none.
    pub fn take(&mut self, other: &Apart) -> bool {
        if other.integers.len() != self.values.len() {
            return false;
        }
        for (held, site) in self.values.iter_mut().zip(&other.integers) {
            held.push(site.value);
        }
        true
    }

    /// The rule's reading: each integer that is not the same at every block, or that `marked` says is one whatever it
    /// is, told by which of the integers it is; with it what it is at each block.
    pub fn apart(&self, marked: &dyn Fn(usize) -> bool) -> Vec<(usize, &[i64])> {
        let differs = |held: &Vec<i64>| held.iter().any(|value| *value != held[0]);
        (self.values.iter().enumerate())
            .filter(|(at, held)| differs(held) || marked(*at))
            .map(|(at, held)| (at, &held[..]))
            .collect()
    }

    /// How far each integer moves from each block to the next over the first `steps` blocks, where those are one
    /// walk. The blocks are the places of one computation in a row, each a row of its integers, and the solver says
    /// what every integer is at any place ([`Placed`]): `None` where it is no one amount a step for some integer.
    fn stride(&self, steps: usize) -> Option<Vec<i64>> {
        // Two blocks are a walk whichever way each integer moves. The solver reads one that rises and one that falls
        // between two places as two parameters, since the two places hold nothing in common.
        if steps == 2 {
            let by = |held: &Vec<i64>| held[1].checked_sub(held[0]);
            return self.values.iter().map(by).collect();
        }
        // The integers that move at all, each column of them once.
        let mut columns: Vec<&[i64]> = Vec::new();
        let mut known: HashMap<&[i64], usize> = HashMap::new();
        let of: Vec<Option<usize>> = (self.values.iter())
            .map(|held| {
                let held = &held[..steps];
                let moves = held.iter().any(|value| *value != held[0]);
                moves.then(|| {
                    *known.entry(held).or_insert_with(|| {
                        columns.push(held);
                        columns.len() - 1
                    })
                })
            })
            .collect();
        if columns.is_empty() {
            return Some(vec![0; self.values.len()]);
        }
        let rows: Vec<Vec<Expression>> = (0..steps)
            .map(|step| {
                columns
                    .iter()
                    .map(|held| Expression::int(held[step]))
                    .collect()
            })
            .collect();
        let rows: Vec<(&[Expression], i64)> = (rows.iter().enumerate())
            .map(|(step, row)| (&row[..], step as i64))
            .collect();
        let placed = Placed::of(&rows, &SimplifyCtx::empty())?;
        Some(
            of.iter()
                .map(|at| at.map_or(0, |at| placed.by[at]))
                .collect(),
        )
    }

    /// How many of the blocks, from the first, are one walk, and how far each integer moves a step over those: any
    /// two blocks of one skeleton are a walk of two steps, and a walk holds for every stretch of it from the first.
    fn walked(&self) -> (usize, Vec<i64>) {
        let all = self.values.first().map_or(1, Vec::len);
        if let Some(by) = self.stride(all) {
            return (all, by);
        }
        let Some(mut by) = self.stride(2.min(all)) else {
            return (1, vec![0; self.values.len()]);
        };
        let (mut holds, mut fails) = (2.min(all), all);
        while fails - holds > 1 {
            let half = (holds + fails) / 2;
            match self.stride(half) {
                Some(found) => (holds, by) = (half, found),
                None => fails = half,
            }
        }
        (holds, by)
    }

    /// Why the block `index` is no next step of the walk before it, each of whose integers moves `by` a step.
    fn off_stride(&self, index: usize, by: &[i64]) -> Option<String> {
        self.values.iter().zip(by).find_map(|(held, delta)| {
            let (value, expected) = (held[index], held[0] + delta * index as i64);
            (value != expected).then(|| {
                format!(
                    "an integer of step {index} is {value}, where {} moving {delta} a step gives {expected}",
                    held[0]
                )
            })
        })
    }

    /// The roll's reading of the blocks: each integer that moves, where it is written, its value at the first block
    /// and its move per step, `by`.
    fn strides(&self, by: &[i64]) -> Vec<(usize, i64, i64)> {
        let moves = (self.places.iter().zip(&self.values).zip(by))
            .map(|((place, held), delta)| (*place, held[0], *delta));
        moves.filter(|(.., delta)| *delta != 0).collect()
    }
}

/// What each integer of `body` is read for, by its place: an entry of an index, a test, or the extent of a loop, by
/// what the loop walks. A loop that stores is left out: it runs over the cells, as many at every step.
fn uses(body: &Body) -> HashMap<usize, String> {
    fn within(e: &Expression, of: &str, out: &mut HashMap<usize, String>) {
        out.insert(Arc::as_ptr(&e.0) as usize, of.to_string());
        let mut each = |children: &[Expression], of: &str| {
            children.iter().for_each(|child| within(child, of, out));
        };
        match e.operation() {
            // What a coordinate is divided or multiplied by is no place along it.
            Some((
                Operation::Divide | Operation::Remainder | Operation::Multiply,
                [along, by @ ..],
            )) => {
                each(std::slice::from_ref(along), of);
                each(by, &format!("{of} by"));
            }
            // A test is one wherever it stands: in a select, or in a coordinate it chooses.
            Some((op, sides)) if op.is_comparison() => each(sides, "test"),
            _ => each(&e.children(), of),
        }
    }
    fn read(stmt: &Statement) -> Vec<(String, Expression)> {
        let (of, at) = match stmt {
            Statement::Load(load) => (load.input.to_string(), &load.index),
            Statement::Call(call) if call.target.is_recurrence() => {
                (format!("{STEPS}{}", call.target.name), &call.args)
            }
            Statement::Call(call) => (call.target.name.to_string(), &call.args),
            Statement::Recur(recur) => (STEPS.to_string(), &recur.args),
            _ => {
                let own = stmt.own_expressions().into_iter();
                return own.map(|e| (format!("{:?}", stmt.ty()), e)).collect();
            }
        };
        let entry = |(place, e): (usize, &Expression)| (format!("{of} {place}"), e.clone());
        at.iter().enumerate().map(entry).collect()
    }
    let mut out = HashMap::new();
    for stmt in body.iter_stmts() {
        for (of, e) in read(&stmt) {
            within(&e, &of, &mut out);
        }
        if let Statement::Loop(l) = &*stmt
            && l.body.writes().is_empty()
        {
            let walked = l.body.iter_stmts();
            let walks: BTreeSet<String> = (walked.iter().flat_map(|stmt| read(stmt)))
                .filter(|(_, e)| e.free_vars().contains(&l.axis.name))
                .map(|(of, _)| of)
                .collect();
            out.insert(Arc::as_ptr(&l.axis) as usize, format!("{walks:?}"));
        }
    }
    out
}

/// What a read of a recurrence is told by, ahead of its name: its first entry is the step.
const STEPS: &str = "step ";

/// What [`prove`] found: the first body, how far each of its integers moves per step, and how many of the bodies
/// it holds for.
#[derive(Debug, Clone)]
pub struct Proved {
    /// The first body, every expression node and loop axis its own, so one integer is one place.
    step: Body,
    /// The integers of `step` that move, in the order its numbering met them: where each is written, its value, its
    /// move per step.
    moves: Vec<(usize, i64, i64)>,
    /// How many of the bodies, from the first, are that step: at least two.
    pub steps: usize,
    /// Why the body after those is no such step, where there is one.
    pub stopped: Option<String>,
}

/// Where the first body stands in the walk [`Proved::at`] spells: a step number, or a coordinate expression that
/// reads the step number wherever the body stands (the axis of the loop that walks, or the quotient of a coordinate
/// less the step the walk starts from).
pub enum By {
    Step(i64),
    Walk(Expression),
}

/// `body` with every expression node and every loop axis an object of its own: two places that held one shared
/// node are then two nodes, and a place is told by its node.
pub fn unshared(body: &Body) -> Body {
    fn fresh(e: &Expression) -> Expression {
        let over = e.map_children(&mut |child| fresh(child));
        Expression::new(over.0.expr.clone())
    }
    body.map(&mut |stmt| {
        let stmt = Statement::copy_expressions(stmt, &mut |e| fresh(e));
        Some(vec![match &*stmt {
            Statement::Loop(l) => Arc::new(Statement::Loop(Loop {
                axis: Arc::new((*l.axis).clone()),
                ..l.clone()
            })),
            _ => stmt,
        }])
    })
}

/// Where an integer of `body` can be written: each of its expression nodes and each of its loop axes. An integer
/// of a subroutine it calls is told apart with its own ([`Apart`]) and is none of these.
pub fn places(body: &Body) -> HashSet<usize> {
    fn nodes(e: &Expression, out: &mut HashSet<usize>) {
        out.insert(Arc::as_ptr(&e.0) as usize);
        for child in e.children() {
            nodes(&child, out);
        }
    }
    let mut out = HashSet::new();
    body.walk(&mut |here| {
        let stmt = here.stmt();
        Statement::map_expressions(stmt, &mut |e| {
            nodes(e, &mut out);
            e.clone()
        });
        if let Statement::Loop(l) = &**stmt {
            out.insert(Arc::as_ptr(&l.axis) as usize);
        }
    });
    out
}

/// `body`, whose expression nodes are each its own ([`unshared`]), with each node `stands` names what it gives in its
/// place, and each node `add` names more by what it gives: the block at another place of the integer that node adds. A
/// sum that moves holds its own integers, as a choice between coordinates it reads does, and each moves too.
pub fn at_its_nodes(
    body: &Body,
    stands: &dyn Fn(usize) -> Option<Expression>,
    add: &dyn Fn(usize) -> Option<Expression>,
) -> Body {
    type At<'a> = &'a dyn Fn(usize) -> Option<Expression>;
    fn within(e: &Expression, stands: At, add: At) -> Expression {
        let node = Arc::as_ptr(&e.0) as usize;
        if let Some(held) = stands(node) {
            return held;
        }
        let inner = e.map_children(&mut |child| within(child, stands, add));
        match add(node) {
            Some(more) => Expression::binary(Operation::Add, inner, more),
            None => inner,
        }
    }
    body.map(&mut |stmt| {
        Some(vec![Statement::map_expressions(stmt, &mut |e| {
            within(e, stands, add)
        })])
    })
}

/// Whether an expression of `body` takes a coordinate as often as one of `walk` says, or by a number one says:
/// `f / (t + 2)`, the walk of `f / 2` and `f / 3`. Those are two computations and no places of one, and no index is
/// spelled so.
fn scales_by(body: &Body, walk: &HashSet<Name>) -> bool {
    fn within(e: &Expression, walk: &HashSet<Name>) -> bool {
        let reads = |e: &Expression| e.free_vars().iter().any(|name| walk.contains(name));
        let scales = match e.operation() {
            Some((Operation::Multiply, [one, other])) => {
                (reads(one) && !other.free_vars().is_empty())
                    || (reads(other) && !one.free_vars().is_empty())
            }
            Some((Operation::Divide | Operation::Remainder, [_, by])) => reads(by),
            _ => false,
        };
        scales || e.children().iter().any(|child| within(child, walk))
    }
    let stmts = body.iter_stmts();
    let mut held = stmts.iter().flat_map(|stmt| stmt.own_expressions());
    held.any(|e| within(&e, walk))
}

/// What the proof says of a body whose tree is not the first one's.
fn another(index: usize) -> String {
    format!("step {index} is another body once the integers are left out")
}

/// Why `body` is no later step of `first`, where the two say so as they stand, ahead of any numbering. Steps that
/// read other buffers are other computations: the layers of a model, each with its weights. A body that holds
/// another number of statements has another tree, which the numbering would find at the cost of numbering both.
fn unlike(index: usize, first: &Body, body: &Body) -> Option<String> {
    let (reads, others) = (&first.buffers().0, &body.buffers().0);
    let only = |held: &[Name], than: &[Name]| {
        let mut names: Vec<&str> = held
            .iter()
            .filter(|name| !than.contains(name))
            .map(|name| name.as_ref())
            .collect();
        names.sort_unstable();
        names.join(", ")
    };
    let (new, gone) = (only(others, reads), only(reads, others));
    if !new.is_empty() || !gone.is_empty() {
        return Some(format!(
            "step {index} reads [{new}] where step 0 reads [{gone}]"
        ));
    }
    (body.statement_count() != first.statement_count()).then(|| another(index))
}

/// The proof that `bodies` are one step taken again and again, as far as they are: the first two must be, and the
/// proof stops at the first body after them that is not, saying why.
pub fn prove(bodies: &[Body]) -> std::result::Result<Proved, String> {
    if bodies.len() < 2 {
        return Err("one body is no step taken again".to_string());
    }
    // Most bodies that are no step say so as they stand: the proof stops ahead of the first one that does, and
    // nothing is numbered where that leaves one body.
    let early = (1..bodies.len())
        .find_map(|index| Some((index, unlike(index, &bodies[0], &bodies[index])?)));
    let (bodies, mut stopped) = match early {
        Some((index, why)) => (&bodies[..index], Some(why)),
        None => (bodies, None),
    };
    if bodies.len() < 2 {
        return Err(stopped.unwrap_or_default());
    }
    let step = unshared(&bodies[0]);
    let first = Apart::of(&step, &spelled_key);
    let mut holes = Holes::of(&first);
    let mut steps = 1;
    // The bodies of the first one's skeleton are one computation at places in a row.
    for (index, body) in bodies.iter().enumerate().skip(1) {
        let other = body.apart();
        if other.number != first.number || !holes.take(other) {
            stopped = Some(another(index));
            break;
        }
        steps += 1;
    }
    if steps < 2 {
        return Err(stopped.unwrap_or_default());
    }
    // How far they are one walk is the solver's to say.
    let (walked, by) = holes.walked();
    if walked < steps {
        stopped = holes
            .off_stride(walked, &by)
            .or_else(|| Some(another(walked)));
        steps = walked;
    }
    if steps < 2 {
        return Err(stopped.unwrap_or_default());
    }
    Ok(Proved {
        step,
        moves: holes.strides(&by),
        steps,
        stopped,
    })
}

impl Proved {
    /// `body` as one step taken alone, where `beside`, the step `by` from it (`1` or `-1`), is another body as it
    /// stands: the first of a walk that sums over one row holds no loop, and what a test says of the last row folds, so
    /// no integer of the two is paired. An integer is told by what it is read for ([`uses`]), and moves to the nearest
    /// on that side of it that `beside` holds for the same. One that `beside` holds as it is stays, or moves too in the
    /// second reading. Whether either reading is the step is for the caller to ask of it at the place of `beside`.
    pub fn alone(body: &Body, beside: &Body, by: i64) -> Vec<Proved> {
        let step = unshared(body);
        let read = |body: &Body| -> Vec<(Site, String)> {
            let mut uses = uses(body);
            let integers = Apart::of(body, &spelled_key).integers.into_iter();
            integers
                .filter_map(|site| Some((site, uses.remove(&site.place)?)))
                .collect()
        };
        let (own, mut there) = (read(&step), HashMap::<String, BTreeSet<i64>>::new());
        for (site, of) in read(&unshared(beside)) {
            there.entry(of).or_default().insert(site.value);
        }
        let any: BTreeSet<i64> = there.values().flatten().copied().collect();
        // A recurrence `beside` does not read stood ahead of its first step there, at what it starts from.
        for (_, of) in &own {
            if of.starts_with(STEPS) && of.ends_with(" 0") {
                there
                    .entry(of.clone())
                    .or_insert_with(|| BTreeSet::from([-1]));
            }
        }
        let reading = |stays: bool| -> Option<Vec<(usize, i64, i64)>> {
            let holds = |of: &String, value: i64| {
                (own.iter()).any(|(site, other)| other == of && site.value == value)
            };
            let from = |value: i64, of: &String| -> i64 {
                // What `beside` reads for nothing the same is told by the integers it holds at all.
                let (held, met) = match there.get(of) {
                    Some(held) => (held, true),
                    None => (&any, false),
                };
                if (stays || !met) && held.contains(&value) {
                    return value;
                }
                let open = |other: &&i64| !(stays && met && holds(of, **other));
                let next = match by < 0 {
                    true => held.range(..value).rev().find(open),
                    false => held.range(value + 1..).find(open),
                };
                next.copied().unwrap_or(value)
            };
            let mut moves = Vec::new();
            // Two integers read for one thing move to two: `x[7] - x[5]` read at one row twice would be nothing.
            let mut taken: HashMap<(&String, i64), i64> = HashMap::new();
            for (site, of) in &own {
                let next = from(site.value, of);
                if next == site.value {
                    continue;
                }
                // What a value is divided by is no zero at any step, as it is none at this one.
                if next == 0 && of.ends_with(" by") {
                    return None;
                }
                if *taken.entry((of, next)).or_insert(site.value) != site.value {
                    return None;
                }
                moves.push((site.place, site.value, (next - site.value) * by));
            }
            Some(moves)
        };
        let mut readings: Vec<_> = [true, false].into_iter().filter_map(reading).collect();
        readings.dedup();
        readings.retain(|moves| !moves.is_empty());
        let alone = |moves| Proved {
            step: step.clone(),
            moves,
            steps: 1,
            stopped: None,
        };
        readings.into_iter().map(alone).collect()
    }

    /// Every integer that moves: its value in the first body and its move per step.
    pub fn moving(&self) -> Vec<(i64, i64)> {
        self.moves
            .iter()
            .map(|(_, base, delta)| (*base, *delta))
            .collect()
    }

    /// The step at `by`: the first body with every integer moved to that step, or to the step the expression `by`
    /// reads. A reduction whose extent grows with the step takes, under an expression, its widest extent over the
    /// steps `steps` (a walk may start ahead of the first proved step) and walks the range of the step it is in; a
    /// loop that stores cannot grow so.
    pub fn at(&self, by: &By, steps: std::ops::Range<i64>) -> std::result::Result<Body, String> {
        // An integer inside a subroutine the step calls is told apart, and is written nowhere in the step itself.
        let written = places(&self.step);
        if (self.moves.iter()).any(|(place, ..)| !written.contains(place)) {
            return Err(
                "an integer that moves stands inside a subroutine the step calls".to_string(),
            );
        }
        let add = |delta: i64| match by {
            By::Step(step) => Expression::int(delta * step),
            By::Walk(step) => {
                Expression::binary(Operation::Multiply, step.clone(), Expression::int(delta))
            }
        };
        let places: HashMap<usize, (i64, i64)> = self
            .moves
            .iter()
            .map(|(place, base, delta)| (*place, (*base, *delta)))
            .collect();
        let at_its_place = at_its_nodes(&self.step, &|_| None, &|place| {
            places.get(&place).map(|(_, delta)| add(*delta))
        });
        if let By::Walk(step) = by
            && scales_by(&at_its_place, &step.free_vars().into_iter().collect())
        {
            return Err("a number a coordinate is taken by moves with the step".to_string());
        }
        let mut refused = None;
        // The loops stand as they stood: `at_its_nodes` writes expressions alone, so an axis is still told by its
        // place.
        let body = at_its_place.map(&mut |stmt| {
            let Statement::Loop(l) = &**stmt else {
                return Some(vec![stmt.clone()]);
            };
            let Some((extent, delta)) = places.get(&(Arc::as_ptr(&l.axis) as usize)) else {
                return Some(vec![stmt.clone()]);
            };
            let sized = |extent: i64| {
                Arc::new(Axis {
                    name: l.axis.name,
                    extent: Dim::static_(extent),
                    window: l.axis.window.clone(),
                })
            };
            let grown = match by {
                By::Step(step) => Loop {
                    axis: sized(extent + delta * step),
                    ..l.clone()
                },
                By::Walk(_) => {
                    if !l.body.writes().is_empty() {
                        refused =
                            Some("a loop whose extent grows with the step stores".to_string());
                    }
                    let (first, last) = (
                        extent + delta * steps.start,
                        extent + delta * (steps.end - 1),
                    );
                    let end =
                        Expression::binary(Operation::Add, Expression::int(*extent), add(*delta));
                    Loop {
                        axis: sized(first.max(last)),
                        range: Some((Expression::int(0), end)),
                        ..l.clone()
                    }
                }
            };
            Some(vec![Arc::new(Statement::Loop(grown))])
        });
        match refused {
            Some(why) => Err(why),
            None => Ok(body),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Expr;
    use crate::normalize::normalize_body;
    use crate::text::{body_text, parse_body};

    fn step(text: &str) -> Body {
        parse_body(text).unwrap()
    }

    fn read_at(offset: i64, bound: i64) -> Body {
        // The first copy reads at no offset at all, as the normal form spells it.
        let offset = if offset == 0 {
            String::new()
        } else {
            format!(" + {offset}")
        };
        step(&format!(
            "for a0 in 0..4:\n  for a1 in 0..8:\n    in0 = load x[a0, a1{offset}]\n    acc0 <- add(acc0, in0) over a1\n  \
             in1 = load s[a0]\n  v0 = select:\n    acc0 when a0 <= {bound}\n    in1 when true\n  out[a0] = v0"
        ))
    }

    fn grows(extent: i64) -> Body {
        step(&format!(
            "for a0 in 0..4:\n  for a1 in 0..{extent}:\n    in0 = load x[a0, a1]\n    acc0 <- add(acc0, in0) over a1\n  out[a0] = acc0"
        ))
    }

    fn normal(body: &Body) -> String {
        body_text(&normalize_body(body).unwrap()).unwrap()
    }

    /// `body` with every integer literal of one value one shared node, as the bodies Python builds hold them.
    fn sharing(body: &Body) -> Body {
        let mut held: HashMap<i64, Expression> = HashMap::new();
        fn shared(e: &Expression, held: &mut HashMap<i64, Expression>) -> Expression {
            if let Expr::Literal(lit) = &**e
                && let Some(value) = lit.value.int()
            {
                return held.entry(value).or_insert_with(|| e.clone()).clone();
            }
            e.map_children(&mut |child| shared(child, held))
        }
        body.map(&mut |stmt| {
            Some(vec![Statement::copy_expressions(stmt, &mut |e| {
                shared(e, &mut held)
            })])
        })
    }

    #[test]
    fn a_choice_moves_inside_a_sum_that_moves() {
        // Row `k` on of a solve by columns: the clamp and what is added to it read the step each.
        let column = |k: i64| {
            step(&format!(
                "for a0 in 0..6:
  in0 = load x[(a0 < {k} ? 0 : a0 - {k}) + {k}]
  in1 = load s[a0]
  v0 = select:
    in1 when a0 < {k}
    in0 when true
  out[a0] = v0"
            ))
        };
        let copies = [column(2), column(3), column(4)];
        let proved = prove(&copies).unwrap();
        assert_eq!(proved.steps, 3);
        for (index, copy) in copies.iter().enumerate() {
            let there = proved.at(&By::Step(index as i64), 0..3).unwrap();
            assert_eq!(normal(&there), normal(copy));
        }
    }

    #[test]
    fn an_integer_that_stays_shares_no_place_with_one_that_moves() {
        let row = |at: i64| {
            step(&format!(
                "for a0 in 0..4:\n  in0 = load x[{at}, a0]\n  in1 = load s[a0]\n  v0 = select:\n    in0 when a0 < 1\n    \
                 in1 when true\n  out[a0] = v0"
            ))
        };
        let copies = [sharing(&row(1)), sharing(&row(9))];
        let proved = prove(&copies).unwrap();
        assert_eq!(proved.moving(), [(1, 8)]);
        assert_eq!(
            normal(&proved.at(&By::Step(1), 0..2).unwrap()),
            normal(&copies[1])
        );
    }

    #[test]
    fn an_integer_added_to_a_choice_between_coordinates_moves_as_any_other() {
        // The first copy reads at no offset, so its choice stands alone; the later ones add their integer to it.
        let chosen = |offset: i64| {
            let added = if offset == 0 {
                String::new()
            } else {
                format!(" + {offset}")
            };
            step(&format!(
                "for a0 in 0..4:\n  for a1 in 0..4:\n    in0 = load x[(1 == a0 ? a1 : 0){added}]\n    out[a0, a1] = in0"
            ))
        };
        let copies = [chosen(0), chosen(8), chosen(16)];
        let proved = prove(&copies).unwrap();
        assert_eq!((proved.steps, proved.moving()), (3, vec![(0, 8)]));
        for (index, copy) in copies.iter().enumerate() {
            assert_eq!(
                normal(&proved.at(&By::Step(index as i64), 0..3).unwrap()),
                normal(copy)
            );
        }
    }

    #[test]
    fn two_factors_that_differ_in_the_loop_they_read_are_laid_alike_however_they_are_written() {
        // Both reads lead with a literal coordinate, so the first thing that tells them apart is an integer taken
        // apart; the loop each reads is what orders them, in every copy.
        let product = |offset: i64, flipped: bool| {
            let (first, second) = if flipped { ("a1", "a0") } else { ("a0", "a1") };
            step(&format!(
                "for a0 in 0..4:\n  for a1 in 0..4:\n    for a2 in 0..4:\n      in0 = load x[0, {first} + {offset}, a2]\n      \
                 in1 = load x[0, {second} + {offset}, a2]\n      v0 = in0 * in1\n      acc0 <- add(acc0, v0) over a2\n    \
                 out[a0, a1] = acc0"
            ))
        };
        let proved = prove(&[product(8, false), product(16, true), product(24, false)]).unwrap();
        assert_eq!((proved.steps, &proved.stopped), (3, &None));
    }

    #[test]
    fn copies_that_read_at_successive_offsets_inside_a_reduction_are_one_step() {
        let copies = [read_at(0, 1), read_at(8, 2), read_at(16, 3)];
        let proved = prove(&copies).unwrap();
        assert_eq!((proved.steps, &proved.stopped), (3, &None));
        let mut moving = proved.moving();
        moving.sort_unstable();
        assert_eq!(moving, [(0, 8), (1, 1)]);
        // The step at a number is that copy, and under an axis the offsets read the step.
        for (index, copy) in copies.iter().enumerate() {
            assert_eq!(
                normal(&proved.at(&By::Step(index as i64), 0..3).unwrap()),
                normal(copy)
            );
        }
        let walked = normal(&proved.at(&By::Walk(Expression::var("step")), 0..3).unwrap());
        assert!(
            walked.contains("8 * `step`") && walked.contains("`step` + 1"),
            "{walked}"
        );
    }

    #[test]
    fn a_reduction_that_grows_by_one_element_a_step_walks_a_range_of_the_step() {
        let proved = prove(&[grows(2), grows(3), grows(4)]).unwrap();
        assert_eq!(proved.moving(), [(2, 1)]);
        assert_eq!(
            normal(&proved.at(&By::Step(2), 0..3).unwrap()),
            normal(&grows(4))
        );
        let walked =
            body_text(&proved.at(&By::Walk(Expression::var("step")), 0..3).unwrap()).unwrap();
        assert!(walked.contains("of 4"), "{walked}");
    }

    #[test]
    fn the_proof_stops_at_the_first_body_that_is_no_such_step_and_names_why() {
        let proved = prove(&[read_at(0, 1), read_at(8, 2), read_at(17, 3)]).unwrap();
        assert_eq!(proved.steps, 2);
        let why = proved.stopped.unwrap();
        assert!(
            why.contains("is 17, where 0 moving 8 a step gives 16"),
            "{why}"
        );
        let other = step(
            "for a0 in 0..4:\n  in0 = load x[a0, 0]\n  in1 = load s[a0]\n  v0 = in0 * in1\n  out[a0] = v0",
        );
        assert!(
            prove(&[read_at(0, 1), other])
                .unwrap_err()
                .contains("another body")
        );
        // A body that reads other buffers is told apart before anything is numbered, and the buffers are named.
        let elsewhere =
            step("for a0 in 0..4:\n  in0 = load x[a0, 0]\n  in1 = load t[a0]\n  out[a0] = in0");
        assert_eq!(
            prove(&[read_at(0, 1), elsewhere]).unwrap_err(),
            "step 1 reads [t] where step 0 reads [s]"
        );
    }

    #[test]
    fn an_integer_is_paired_by_where_its_statement_nests() {
        // Two loops and two stores. The extents trade places between the copies: each goes with the loop that holds
        // the same store, whichever loop is written first.
        let nest = |first: i64, second: i64, flipped: bool| {
            let p = format!("for a0 in 0..{first}:\n  in0 = load x[a0]\n  p[a0] = in0");
            let q = format!("for a1 in 0..{second}:\n  in1 = load y[a1]\n  q[a1] = in1");
            step(&if flipped {
                format!("{q}\n{p}")
            } else {
                format!("{p}\n{q}")
            })
        };
        let copies = [nest(4, 8, false), nest(5, 7, true), nest(6, 6, false)];
        let proved = prove(&copies).unwrap();
        assert_eq!((proved.steps, &proved.stopped), (3, &None));
        let mut moving = proved.moving();
        moving.sort_unstable();
        assert_eq!(moving, [(4, 1), (8, -1)]);
        // A store that computes another function under the same loops is another body.
        let other = step(
            "for a0 in 0..4:\n  in0 = load y[a0]\n  p[a0] = in0\nfor a1 in 0..8:\n  in1 = load x[a1]\n  q[a1] = in1",
        );
        assert!(prove(&[copies[0].clone(), other]).is_err());
    }

    #[test]
    fn two_reads_that_key_alike_are_paired_however_they_are_written() {
        // One read stays and one moves; the copies list them in the order of their offsets, which flips.
        let pair = |a: i64, b: i64| {
            step(&format!(
                "for a0 in 0..4:\n  in0 = load x[a0 + {a}]\n  in1 = load x[a0 + {b}]\n  v0 = in0 * in1\n  out[a0] = v0"
            ))
        };
        let proved = prove(&[pair(1, 4), pair(4, 7), pair(4, 10)]);
        // Either the proof holds with every copy rebuilt exactly, or it stops: it never pairs wrongly.
        if let Ok(proved) = proved {
            for (index, copy) in [pair(1, 4), pair(4, 7), pair(4, 10)]
                .iter()
                .enumerate()
                .take(proved.steps)
            {
                assert_eq!(
                    normal(&proved.at(&By::Step(index as i64), 0..3).unwrap()),
                    normal(copy)
                );
            }
        }
    }

    #[test]
    fn the_default_numbering_takes_no_integer_apart() {
        let body = read_at(8, 2);
        let plain =
            super::super::value_numbers(&body, &spelled_key, crate::numbering::Chains::Flat);
        assert!(plain.sites.is_empty());
        let none = plain
            .numbers
            .iter()
            .flatten()
            .all(|(_, params)| params.iter().all(|p| super::super::offset_of(p).is_none()));
        assert!(none);
    }
}
