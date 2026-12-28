//! Copies rolled into one loop: a chain of subroutines that are one step taken again is one recurrence.
//!
//! Fusion joins a region as subroutines that call each other. Where each of a run of them calls the one before it
//! and nothing else, and they are one computation but for where they load, the run is a recurrence: its step is the
//! first of them, its seed the subroutine ahead of the run, and a call of the k-th is a call of the recurrence at
//! step k. Written out instead, a chain that reads the one before at two cells doubles at every link.
//!
//! Two links are one computation where their bodies are the same text once every name is replaced by the order it
//! is first met in, the call of the link before by a read of the recurrence, and every whole number in the index
//! of a load by a hole. That is the plainest case of an exact comparison, the same structure under a renaming of
//! values, and it is no guess: no hash is asked. The numbers of each hole move by one stride from link to link.
//!
//! What is not rolled here stays written out: a chain whose links differ in more than that, a link that calls two
//! subroutines, a step that reads cells its state does not have, statements of the kernel itself, and operands of
//! one sum.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::extend_simplify_ctx;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::expr::{Expression, SimplifyCtx, parse};
use crate::field::{Exprs, SubroutineRef};
use crate::statement::*;
use crate::{Name, Result};

/// The coordinate a rolled chain counts its steps by.
const STEP: &str = "t";

fn key(sub: &Arc<Subroutine>) -> usize {
    Arc::as_ptr(sub) as usize
}

/// Whether `sub` is a plain value of its parameters: no recurrence, and no value of a step of one.
fn plain(sub: &Subroutine) -> bool {
    sub.seed.is_none() && sub.open.is_none()
}

/// The subroutines `body` reaches through calls, each once, and for each the plain subroutines its own statements
/// call. `None` for one whose statements read a recurrence.
type Called = HashMap<usize, (Arc<Subroutine>, Option<Vec<Arc<Subroutine>>>, usize)>;

fn reached(body: &Body, found: &mut Called) {
    fn met(sub: &Arc<Subroutine>, found: &mut Called) {
        if found.contains_key(&key(sub)) {
            return;
        }
        // Each with its place in the order they are met in, which is the order of the input.
        let place = found.len();
        found.insert(key(sub), (sub.clone(), calls_of(&sub.body), place));
        reached(&sub.body, found);
        if let Some(seed) = sub.seed.as_ref().and_then(Seed::value) {
            met(seed, found);
        }
    }
    for stmt in body.iter_stmts() {
        if let Statement::Call(call) = &*stmt {
            met(&call.target.0, found);
        }
    }
}

fn calls_of(body: &Body) -> Option<Vec<Arc<Subroutine>>> {
    let mut called: Vec<Arc<Subroutine>> = Vec::new();
    for stmt in body.iter_stmts() {
        match &*stmt {
            Statement::Recur(_) => return None,
            Statement::Call(call) => {
                if call.recur.is_some() || !plain(&call.target.0) {
                    return None;
                }
                if !called.iter().any(|held| Arc::ptr_eq(held, &call.target.0)) {
                    called.push(call.target.0.clone());
                }
            }
            _ => {}
        }
    }
    Some(called)
}

/// `text`, an index, with each whole number in it a hole: the text with `#` for each, and the numbers.
fn holes(text: &str) -> (String, Vec<i64>) {
    let chars: Vec<char> = text.chars().collect();
    let (mut out, mut found, mut at) = (String::new(), Vec::new(), 0);
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    while at < chars.len() {
        let start = at;
        if chars[at].is_ascii_digit() && (at == 0 || !word(chars[at - 1])) {
            while at < chars.len() && chars[at].is_ascii_digit() {
                at += 1;
            }
            let number: String = chars[start..at].iter().collect();
            match (at < chars.len() && word(chars[at]), number.parse::<i64>()) {
                (false, Ok(number)) => {
                    found.push(number);
                    out.push('#');
                }
                _ => out.push_str(&number),
            }
            continue;
        }
        out.push(chars[at]);
        at += 1;
    }
    (out, found)
}

/// A link read as a step: its statements with the call of `before` a read of the recurrence one step back and
/// each whole number in the index of a load what `number` gives for that hole, in the order the holes are met.
fn as_step(
    body: &Body,
    before: &Arc<Subroutine>,
    back: &Expression,
    number: &mut dyn FnMut(i64) -> String,
) -> Result<Body> {
    body.try_map_stmts(&mut |stmt| {
        Ok(Some(match &**stmt {
            Statement::Call(call) if Arc::ptr_eq(&call.target.0, before) => {
                let args: Exprs = std::iter::once(back.clone())
                    .chain(call.args.iter().cloned())
                    .collect();
                Arc::new(Statement::Recur(Recur {
                    name: call.name,
                    args,
                }))
            }
            Statement::Load(load) => {
                let mut index = Vec::with_capacity(load.index.len());
                for entry in load.index.iter() {
                    let (text, found) = holes(&entry.text());
                    let mut found = found.into_iter();
                    let filled: String = (text.chars())
                        .map(|c| match c {
                            '#' => number(found.next().expect("a hole has its number")),
                            other => other.to_string(),
                        })
                        .collect();
                    index.push(parse(&filled)?);
                }
                Arc::new(Statement::Load(Load {
                    index: index.into(),
                    ..load.clone()
                }))
            }
            _ => stmt.clone(),
        }))
    })
}

/// What tells two links apart but for where they load: the parameters and the statements of the link read as a
/// step with every hole empty, its names by the order they are first met in; and the numbers of its holes.
fn shape(link: &Arc<Subroutine>, before: &Arc<Subroutine>) -> Option<(String, Vec<i64>)> {
    let mut numbers = Vec::new();
    let read = as_step(&link.body, before, &Expression::int(0), &mut |number| {
        numbers.push(number);
        "0".to_string()
    });
    let read = read.ok()?;
    let mut names = HashSet::new();
    crate::identity::named(&read, &mut names, &mut HashSet::new());
    names.extend(link.params());
    let params: Vec<String> = (link.axes.iter())
        .map(|axis| format!("{} in {}", axis.name, axis.extent.expression.text()))
        .collect();
    let text = crate::text::body_text(&read).ok()?;
    let text = format!("({}) -> {}\n{text}", params.join(", "), link.result);
    Some((crate::identity::renamed(&text, &names).0, numbers))
}

/// Whether every read of the link before by `link` is at a cell that link has.
fn reads_its_cells(link: &Arc<Subroutine>, before: &Arc<Subroutine>) -> bool {
    let ctx = (link.axes.iter()).fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    link.body.iter_stmts().iter().all(|stmt| match &**stmt {
        Statement::Call(call) if Arc::ptr_eq(&call.target.0, before) => {
            call.args.len() == before.axes.len()
                && call.args.iter().zip(before.axes.iter()).all(|(arg, axis)| {
                    match (arg.range(&ctx), axis.extent.as_static()) {
                        (Some(range), Some(extent)) => {
                            range.lo >= 0 && range.hi < i128::from(extent)
                        }
                        _ => false,
                    }
                })
        }
        _ => true,
    })
}

/// A run of links that are one step: the subroutine ahead of it, the links, and the first number and the stride
/// of each hole.
struct Run {
    seed: Arc<Subroutine>,
    links: Vec<Arc<Subroutine>>,
    strides: Vec<(i64, i64)>,
}

/// The first run of two links or more in `body`, in the order its subroutines are met in. A run starts on a
/// subroutine that is no link itself, so it is as long as its chain; which of two chains is rolled first is no
/// property of either, and the first found is taken.
fn first_run(body: &Body) -> Option<Run> {
    let mut found = Called::new();
    reached(body, &mut found);
    // The one subroutine a link calls, where it calls one of the same parameters.
    let before = |sub: &Arc<Subroutine>| -> Option<Arc<Subroutine>> {
        let (_, called, _) = found.get(&key(sub))?;
        let [one] = &called.as_ref()?[..] else {
            return None;
        };
        let alike = one.axes.len() == sub.axes.len()
            && one
                .axes
                .iter()
                .zip(sub.axes.iter())
                .all(|(ours, theirs)| ours.extent == theirs.extent);
        (plain(sub) && alike && reads_its_cells(sub, one)).then(|| one.clone())
    };
    // The link that calls each subroutine, where one link alone does.
    let mut after: HashMap<usize, Vec<Arc<Subroutine>>> = HashMap::new();
    let mut subs: Vec<(usize, &Arc<Subroutine>)> =
        (found.values()).map(|(sub, _, met)| (*met, sub)).collect();
    subs.sort_by_key(|(met, _)| *met);
    let subs: Vec<&Arc<Subroutine>> = subs.into_iter().map(|(_, sub)| sub).collect();
    for sub in &subs {
        if let Some(one) = before(sub) {
            after.entry(key(&one)).or_default().push((*sub).clone());
        }
    }
    for start in &subs {
        if before(start).is_some() {
            continue;
        }
        // The links from `start` on, each the one link that calls the one before it.
        let mut links: Vec<Arc<Subroutine>> = Vec::new();
        let mut shapes: Vec<(String, Vec<i64>)> = Vec::new();
        let mut held = (*start).clone();
        while let Some([next]) = after.get(&key(&held)).map(|next| &next[..]) {
            let Some(read) = shape(next, &held) else {
                break;
            };
            if links.len() > found.len() {
                return None;
            }
            links.push(next.clone());
            shapes.push(read);
            held = next.clone();
        }
        // The longest stretch of the chain whose links are one step with one stride a hole.
        let mut from = 0;
        while from + 1 < links.len() {
            let (text, first) = &shapes[from];
            let strides: Vec<(i64, i64)> = (first.iter().zip(&shapes[from + 1].1))
                .map(|(first, second)| (*first, second - first))
                .collect();
            let mut upto = from + 1;
            while upto < links.len() {
                let (other, numbers) = &shapes[upto];
                let step = (upto - from) as i64;
                let moved = numbers.len() == strides.len()
                    && (numbers.iter().zip(&strides))
                        .all(|(number, (first, stride))| *number == first + step * stride);
                if other != text || !moved || shapes[from + 1].1.len() != first.len() {
                    break;
                }
                upto += 1;
            }
            let count = upto - from;
            if count >= 2 {
                let seed = match from {
                    0 => (*start).clone(),
                    _ => links[from - 1].clone(),
                };
                return Some(Run {
                    seed,
                    links: links[from..upto].to_vec(),
                    strides,
                });
            }
            from = upto.max(from + 1);
        }
    }
    None
}

/// `body` with the calls its own statements make of a link of `run` calls of `walk` at that link's step.
fn calling(body: &Body, run: &Run, walk: &Arc<Subroutine>) -> Body {
    body.map_stmts(&mut |stmt| match &**stmt {
        Statement::Call(call) => {
            let at = run
                .links
                .iter()
                .position(|link| Arc::ptr_eq(link, &call.target.0));
            Some(match at {
                Some(at) => {
                    let step = Expression::int(at as i64);
                    Arc::new(Statement::Call(Call {
                        name: call.name,
                        target: SubroutineRef(walk.clone()),
                        args: std::iter::once(step)
                            .chain(call.args.iter().cloned())
                            .collect(),
                        recur: None,
                    }))
                }
                None => stmt.clone(),
            })
        }
        _ => Some(stmt.clone()),
    })
}

/// `body` with each chain of subroutines that are one step taken again one recurrence.
pub(super) fn chains_rolled(body: &Body) -> Result<Body> {
    let mut held = body.clone();
    // Each turn takes one chain away, and a kernel reaches only so many subroutines.
    for turn in 0..64 {
        let Some(run) = first_run(&held) else {
            break;
        };
        let first = &run.links[0];
        let mut taken: HashSet<Name> = first.body.defined().iter().copied().collect();
        taken.extend(first.params());
        let step = (0..).map(|at| match at {
            0 => Name::new(STEP),
            at => Name::new(&format!("{STEP}_{at}")),
        });
        let step = step
            .into_iter()
            .find(|name| !taken.contains(name))
            .expect("a free name");
        let back = parse(&format!("{step} - 1"))?;
        let mut strides = run.strides.iter();
        let stepped = as_step(&first.body, &run.seed, &back, &mut |_| {
            let (start, stride) = strides.next().expect("a hole has its stride");
            match stride {
                0 => start.to_string(),
                stride => format!("({start} + {stride} * {step})"),
            }
        })?;
        let count = Dim::static_(run.links.len() as i64);
        let axes: Vec<Arc<Axis>> = std::iter::once(Axis::new(step.as_str(), count, None))
            .chain(first.axes.iter().cloned())
            .collect();
        let walk = Subroutine::new(
            Name::new(&format!("_walk_{turn}")),
            axes.into(),
            stepped,
            first.result,
            Some(Seed::Value(run.seed.clone())),
        )?;
        // The subroutines that call a link call the recurrence, and so do the kernel's own statements.
        let subs = held.map_reached(&mut |sub| {
            if run.links.iter().any(|link| Arc::ptr_eq(link, &sub)) {
                return Ok::<_, crate::Error>(sub);
            }
            sub.with_parts(
                sub.axes.clone(),
                calling(&sub.body, &run, &walk),
                sub.seed.clone(),
            )
        })?;
        held = calling(&subs, &run, &walk);
    }
    Ok(held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::body;
    use crate::text::body_text;

    /// A chain of `links` links over the seed `s0`, each written by `link` from its number and the call of the one
    /// before it; `loads` says whether a link loads `X` beside the seed's `B`.
    fn chain(links: usize, loads: bool, link: &dyn Fn(usize, &str) -> String) -> String {
        let bound = |at: usize| match loads && at > 0 {
            true => format!("s{at}[B, X]"),
            false => format!("s{at}[B]"),
        };
        let mut text = String::from("sub s0(i in 0..8) -> v:\n  v = load B[i]\n");
        for at in 1..=links {
            text += &format!("sub s{at}(i in 0..8) -> v:\n{}", link(at, &bound(at - 1)));
        }
        text + &format!("for i in 0..8:\n  y = call {}(i)\n  O[i] = y", bound(links))
    }

    /// Links that are one step are one recurrence however many, its numbers moving by their stride; and a chain
    /// whose links differ, or that reads cells its state does not have, stays as it is.
    #[test]
    fn a_chain_of_one_step_is_one_recurrence() {
        let step = |at: usize, before: &str| {
            let row = 2 * at + 1;
            format!(
                "  a = call {before}(i)\n  b = call {before}(7 - i)\n  x = load X[{row}, i]\n  u = a + b\n  v = u * x\n"
            )
        };
        let rolled = body_text(&chains_rolled(&body(&chain(5, true, &step))).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..5, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(
            rolled.contains("a = recur(t - 1, i)") && rolled.contains("b = recur(t - 1, 7 - i)"),
            "{rolled}"
        );
        assert!(rolled.contains("x = load X[3 + 2 * t, i]"), "{rolled}");
        assert!(rolled.contains("[X, B](4, i)"), "{rolled}");
        assert!(!rolled.contains("sub s3"), "{rolled}");
        // A link that differs parts the chain: the two ahead of it roll, and it calls the recurrence.
        let sine = |at: usize, before: &str| match at {
            3 => format!("  a = call {before}(i)\n  v = sin(a)\n"),
            _ => format!("  a = call {before}(i)\n  v = exp(a)\n"),
        };
        let parted = body_text(&chains_rolled(&body(&chain(5, false, &sine))).unwrap()).unwrap();
        assert_eq!(parted.matches(" seed ").count(), 2, "{parted}");
        assert!(
            parted.contains("sub s3(i in 0..8) -> v:\n  a = call"),
            "{parted}"
        );
        // A link that reads past the cells of the one before is no step of a state.
        let past =
            |_: usize, before: &str| format!("  a = call {before}(2 * i + 1)\n  v = exp(a)\n");
        let given = body(&chain(4, false, &past));
        assert!(chains_rolled(&given).unwrap().ptr_eq(&given));
        // Two strides in one hole end the roll.
        let uneven = |at: usize, before: &str| {
            format!(
                "  a = call {before}(i)\n  x = load X[{}, i]\n  v = a * x\n",
                at * at
            )
        };
        let left = body_text(&chains_rolled(&body(&chain(4, true, &uneven))).unwrap()).unwrap();
        assert!(left.contains("(t in 0..2, i in 0..8)"), "{left}");
    }
}
