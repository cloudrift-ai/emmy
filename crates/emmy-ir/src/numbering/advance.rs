//! The proof that bodies are one step taken again and again, and that step at any place in the walk.
//!
//! The bodies are numbered with the integer of every affine coordinate expression apart ([`value_numbers_apart`]).
//! They are one step where their scope trees are one tree once those integers are left out, and where every integer
//! moves by one amount from each body to the next. A statement is paired with the statement of the next body by
//! what it computes and where it nests, never by where it stands in the text.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use super::{
    Chains, Effects, Key, Number, Numbering, Site, scope_tree_apart, spelled_key,
    value_numbers_apart,
};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::Expression;
use crate::statement::{Loop, Statement};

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
fn unshared(body: &Body) -> Body {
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

/// A body as the proof reads it: its apart numbering, its tree with the integers left out, and its integers in
/// the order of that tree.
struct Read<'a> {
    body: &'a Body,
    numbering: Numbering,
    shape: Number,
    sites: Vec<i64>,
}

impl Read<'_> {
    fn of(body: &Body) -> Read<'_> {
        let numbering = value_numbers_apart(body, &spelled_key, Chains::Flat);
        let mut sites = Vec::new();
        let shape = scope_tree_apart(
            &numbering,
            body,
            &|_, _| Key::None,
            &mut Effects::new(),
            &mut sites,
        );
        Read {
            body,
            numbering,
            shape,
            sites,
        }
    }

    /// The tree with every integer keyed by the value `value` gives its site.
    fn valued(&self, value: &dyn Fn(i64) -> i64) -> Number {
        scope_tree_apart(
            &self.numbering,
            self.body,
            &|site, _| Key::Int(value(site)),
            &mut Effects::new(),
            &mut Vec::new(),
        )
    }
}

/// What tells `body` from another once the integers are left out, and its integers in the order its tree holds them:
/// two bodies the proof may pair agree in the first, and the second says which stands ahead.
pub fn told(body: &Body) -> (Number, Vec<i64>) {
    let read = Read::of(body);
    let integers = read.sites.iter();
    let value = |site: &i64| read.numbering.sites[*site as usize].value;
    (read.shape, integers.map(value).collect())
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
    let first = Read::of(&step);
    // Each integer of the first body, by where the tree holds it: its value at every step so far.
    let mut values: Vec<Vec<i64>> = first
        .sites
        .iter()
        .map(|site| vec![first.numbering.sites[*site as usize].value])
        .collect();
    let mut steps = 1;
    for (index, body) in bodies.iter().enumerate().skip(1) {
        let other = Read::of(body);
        let why = if other.shape != first.shape || other.sites.len() != first.sites.len() {
            Some(another(index))
        } else {
            let its: Vec<i64> = other
                .sites
                .iter()
                .map(|site| other.numbering.sites[*site as usize].value)
                .collect();
            let off = values.iter().zip(&its).find_map(|(held, value)| {
                let delta = if index == 1 {
                    value - held[0]
                } else {
                    held[1] - held[0]
                };
                let expected = held[0] + delta * index as i64;
                (*value != expected).then(|| {
                    format!(
                        "an integer of step {index} is {value}, where {} moving {delta} a step gives {expected}",
                        held[0]
                    )
                })
            });
            match off {
                Some(why) => Some(why),
                None => {
                    // The pairing above is the trees' order, which two members that key alike share by the order
                    // they are written in. The first body with its integers moved to this step is this body exactly
                    // when their trees agree with every integer keyed by its value.
                    let moved: HashMap<i64, i64> = first
                        .sites
                        .iter()
                        .zip(&its)
                        .map(|(site, value)| (*site, *value))
                        .collect();
                    let own = |site: i64| other.numbering.sites[site as usize].value;
                    (first.valued(&|site| moved[&site]) != other.valued(&own)).then(|| {
                        format!("step {index} pairs its integers with the first step's another way")
                    })
                }
            }
        };
        if let Some(why) = why {
            stopped = Some(why);
            break;
        }
        for (held, site) in values.iter_mut().zip(&other.sites) {
            held.push(other.numbering.sites[*site as usize].value);
        }
        steps += 1;
    }
    if steps < 2 {
        return Err(stopped.unwrap_or_default());
    }
    // The tree may meet an integer more than once. The pairing that was checked is the last one, as above.
    let mut moves: BTreeMap<i64, (usize, i64, i64)> = BTreeMap::new();
    for (site, held) in first.sites.iter().zip(&values) {
        let place = first.numbering.sites[*site as usize].place;
        moves.insert(*site, (place, held[0], held[1] - held[0]));
    }
    let moves = moves.into_values().filter(|(.., delta)| *delta != 0);
    let moves = moves.collect();
    Ok(Proved {
        step,
        moves,
        steps,
        stopped,
    })
}

/// What each integer of `body` is read for, by its place: an entry of an index, a test, or the extent of a loop, by what
/// the loop walks. A loop that stores is left out: it runs over the cells, as many at every step.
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

impl Proved {
    /// `body` as one step taken alone, where `beside`, the step `by` from it (`1` or `-1`), is another body as it stands:
    /// the first of a walk that sums over one row holds no loop, and what a test says of the last row folds, so no
    /// integer of the two is paired. An integer is told by what it is read for ([`uses`]), and moves to the nearest on
    /// that side of it that `beside` holds for the same. One that `beside` holds as it is stays, or moves too in the
    /// second reading. Whether either reading is the step is for the caller to ask of it at the place of `beside`.
    pub fn alone(body: &Body, beside: &Body, by: i64) -> Vec<Proved> {
        let step = unshared(body);
        let read = |body: &Body| -> Vec<(i64, Site, String)> {
            let (read, mut uses) = (Read::of(body), uses(body));
            let each = read.sites.iter().filter_map(|site| {
                let held = read.numbering.sites[*site as usize];
                Some((*site, held, uses.remove(&held.place)?))
            });
            each.collect()
        };
        let (mut own, mut there) = (read(&step), HashMap::<String, BTreeSet<i64>>::new());
        own.sort_by_key(|(at, ..)| *at);
        for (_, site, of) in read(&unshared(beside)) {
            there.entry(of).or_default().insert(site.value);
        }
        let any: BTreeSet<i64> = there.values().flatten().copied().collect();
        // A recurrence `beside` does not read stood ahead of its first step there, at what it starts from.
        for (_, _, of) in &own {
            if of.starts_with(STEPS) && of.ends_with(" 0") {
                there
                    .entry(of.clone())
                    .or_insert_with(|| BTreeSet::from([-1]));
            }
        }
        let reading = |stays: bool| -> Option<Vec<(usize, i64, i64)>> {
            let holds = |of: &String, value: i64| {
                (own.iter()).any(|(_, site, other)| other == of && site.value == value)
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
            for (_, site, of) in &own {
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
        fn moved(
            e: &Expression,
            places: &HashMap<usize, (i64, i64)>,
            add: &dyn Fn(i64) -> Expression,
        ) -> Expression {
            // A sum that moves holds its own integers, as a choice between coordinates it reads does: each moves too.
            let within = e.map_children(&mut |child| moved(child, places, add));
            match places.get(&(Arc::as_ptr(&e.0) as usize)) {
                Some((_, delta)) => Expression::binary(Operation::Add, within, add(*delta)),
                None => within,
            }
        }
        let mut refused = None;
        let body = self.step.map(&mut |stmt| {
            let stmt = Statement::map_expressions(stmt, &mut |e| moved(e, &places, &add));
            let Statement::Loop(l) = &*stmt else {
                return Some(vec![stmt]);
            };
            let Some((extent, delta)) = places.get(&(Arc::as_ptr(&l.axis) as usize)) else {
                return Some(vec![stmt]);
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
    fn a_choice_that_moves_inside_a_sum_that_moves_moves_with_it() {
        // Row `k` on of a solve by columns: the clamp and what is added to it each read the step.
        let column = |k: i64| {
            step(&format!(
                "for a0 in 0..6:\n  in0 = load x[(a0 < {k} ? 0 : a0 - {k}) + {k}]\n  in1 = load s[a0]\n  v0 = select:\n    \
                 in1 when a0 < {k}\n    in0 when true\n  out[a0] = v0"
            ))
        };
        let copies = [column(2), column(3), column(4)];
        let proved = prove(&copies).unwrap();
        assert_eq!(proved.steps, 3);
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
        let plain = super::super::value_numbers(&body, &spelled_key, Chains::Flat);
        assert!(plain.sites.is_empty());
        let none = plain
            .numbers
            .iter()
            .flatten()
            .all(|(_, params)| params.iter().all(|p| super::super::offset_of(p).is_none()));
        assert!(none);
    }
}
