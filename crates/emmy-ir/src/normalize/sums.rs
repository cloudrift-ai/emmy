//! The sum step: the terms of a sum that are one body at a stride are one reduction over their place.
//!
//! A convolution over a short window leaves the tracer as a chain of additions, one term a tap, and a window summed in
//! the source as one reduction. After this step both are the reduction, and a kernel that reads the convolution at
//! several places says it once.
//!
//! - Terms that each stand alone are taken in the order of their offsets, and those the step proof holds for are one
//!   reduction. A term twice is twice that term, and no loop.
//! - A term another statement reads too stays a term: it is computed whatever the sum does.
//! - A term that is the body of a reduction beside it, at the place past either end of its range, is one more trip of
//!   it, though the proof did not pair the two: what a term tests folds at the ends of a window. So is a reduction
//!   of that body from there on.
//!
//! A reduction adds 32-bit floats, so the terms of a sum of integers or of 64-bit floats stay terms: it would not
//! hold them. Loads say their types once loops are joined; a loop read before that adds no two cells of one buffer,
//! so no integers pass for floats there. A 16-bit sum still rounds once, to the type it rounded to. A term that reads
//! the recurrence whose step holds the sum stays a term: a step is taken after the one before it, and the terms of a
//! reduction in no order. Adding in another order is the one thing the step changes of a value, as every schedule of
//! a reduction does.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::copies::{Apart, PLACE, Site, is_copy, merged_at_each, slice, stands_alone, taken_off};
use super::{AffineTerms, affine_sum, affine_terms, folded, read_counts};
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::{AffineRole, ElementwiseOp, Operation};
use crate::expr::{ExprClass, Expression};
use crate::numbering::{By, Key, Number, prove, told};
use crate::statement::*;
use crate::types::{promoted, value_types};
use crate::{Name, Result};

/// The terms `assign` adds up, where it is a sum of two values or more.
pub(super) fn terms(assign: &Assign) -> Option<AffineTerms> {
    let (op, _) = assign.value.operation()?;
    let sums = matches!(
        op.info().affine,
        Some(AffineRole::Sum | AffineRole::Difference)
    );
    let form = sums.then(|| affine_terms(&assign.value, ExprClass::Value))?;
    let values = form
        .terms
        .iter()
        .filter(|(_, term)| term.as_var().is_some());
    (values.count() > 1).then_some(form)
}

/// `body` with the terms of each sum that are one body at a stride one reduction. The values `elsewhere` have a reader
/// outside `body` too. A sum that reads another sum of its scope or is read by one can be a state of a walk, and each of
/// those would be a reduction over all the terms ahead of it: it waits until the walks are rolled, and `chained` says
/// they are.
pub(super) fn merge_terms(body: &Body, elsewhere: &HashSet<Name>, chained: bool) -> Result<Body> {
    let waits = match chained {
        true => HashSet::new(),
        false => linked(body),
    };
    let sum = |stmt: &Statement| matches!(stmt, Statement::Assign(sum) if !waits.contains(&sum.name) && terms(sum).is_some());
    merged_at_each(body, &sum, &|root, site, read| {
        merged_at(root, site, elsewhere, read)
    })
}

/// The sums of `body` that read another of their scope, and those such a one reads.
fn linked(body: &Body) -> HashSet<Name> {
    let mut found = HashSet::new();
    let mut sums: HashSet<Name> = HashSet::new();
    for stmt in body.stmts() {
        if let Statement::Assign(sum) = &**stmt
            && let Some(form) = terms(sum)
        {
            let read = form.terms.iter().filter_map(|(_, term)| term.as_var());
            let read: Vec<Name> = read.filter(|name| sums.contains(name)).copied().collect();
            if !read.is_empty() {
                found.insert(sum.name);
                found.extend(read);
            }
            sums.insert(sum.name);
        }
        for child in stmt.nested() {
            found.extend(linked(&child));
        }
    }
    found
}

/// What the rule asks of the values of a body ahead of cutting any out.
struct Read {
    /// The type of each value that has one.
    types: HashMap<Name, DType>,
    /// How often each value is read.
    counts: HashMap<Name, usize>,
    /// The buffers each value is computed from.
    buffers: HashMap<Name, BTreeSet<Name>>,
    /// The values that may be a reduction: the ones a loop folds, and those a call or a copy passes on.
    folds: HashSet<Name>,
}

impl Read {
    fn of(body: &Body, elsewhere: &HashSet<Name>) -> Read {
        let mut buffers: HashMap<Name, BTreeSet<Name>> = HashMap::new();
        let mut folds = HashSet::new();
        body.walk(&mut |here| {
            let stmt = here.stmt();
            let mut read = BTreeSet::new();
            match &**stmt {
                Statement::Load(load) => {
                    read.insert(load.input);
                }
                Statement::Call(call) => {
                    read.extend(call.target.buffers.iter().copied());
                }
                _ => {}
            }
            for name in stmt.deps() {
                read.extend(buffers.get(&name).into_iter().flatten().copied());
            }
            let fold = match &**stmt {
                Statement::Accum(_) | Statement::Call(_) => true,
                Statement::Assign(copy) => copy.value.as_var().is_some(),
                _ => false,
            };
            folds.extend(stmt.defines().into_iter().filter(|_| fold));
            for name in stmt.defines() {
                buffers.entry(name).or_default().extend(read.iter());
            }
        });
        Read {
            types: value_types(body),
            counts: read_counts(body, elsewhere),
            buffers,
            folds,
        }
    }
}

/// One term of a sum cut out of its body: what the order of the terms reads of it ([`told`]), its name, and the kernel
/// that stores it.
struct Term {
    told: (Number, Vec<i64>),
    name: Name,
    kernel: Body,
}

/// `root` with two or more terms of the sum at `site` one reduction, or `None` where no two are.
fn merged_at(
    root: &Body,
    site: &Site,
    elsewhere: &HashSet<Name>,
    read: &mut Option<Read>,
) -> Result<Option<Body>> {
    let read = read.get_or_insert_with(|| Read::of(root, elsewhere));
    let Statement::Assign(sum) = &*site.stmt else {
        return Ok(None);
    };
    let dtype = match sum.dtype {
        Some(dtype) => dtype,
        None => promoted(&sum.value, &mut |name| Ok(read.types.get(name).copied()))?,
    };
    if dtype.is_integer() || dtype == DType::F64 {
        return Ok(None);
    }
    let form = terms(sum).expect("a site of the rule is a sum");
    // Terms are one body only where they read the same buffers, or one is a reduction and the other a trip of it, which
    // reads some of them where a test has folded: no other pair is cut out. A term that reads no buffer is arithmetic
    // on coordinates, and holds no data to add up. One another statement reads is computed whatever the sum does.
    let reads = |name: &Name| read.buffers.get(name).filter(|held| !held.is_empty());
    let named: Vec<(f64, Name)> = (form.terms.iter())
        .filter_map(|(by, term)| Some((*by, *term.as_var()?)))
        .filter(|(_, name)| reads(name).is_some() && read.counts.get(name) == Some(&1))
        .collect();
    let holds = |(by, fold): &(f64, Name), other: &Name| {
        *by == 1.0
            && read.folds.contains(fold)
            && reads(other).unwrap().is_subset(reads(fold).unwrap())
    };
    let beside = |one: &&(f64, Name)| {
        (named.iter().filter(|other| other.1 != one.1)).any(|other| {
            reads(&one.1) == reads(&other.1) || holds(one, &other.1) || holds(other, &one.1)
        })
    };
    let named: Vec<(f64, Name)> = named.iter().filter(beside).copied().collect();
    if named.len() < 2 {
        return Ok(None);
    }
    let mut cut = Vec::with_capacity(named.len());
    let mut names = Vec::with_capacity(named.len());
    for (by, name) in &named {
        let scaled = affine_sum(
            AffineTerms {
                terms: vec![(*by, Expression::var(name))],
                offset: 0.0,
                float: form.float && by.abs() != 1.0,
            },
            &|name| Key::Str(*name),
        );
        let kernel = slice(root, site, &scaled, &HashMap::new())?;
        if reads_no_step(&kernel) && stands_alone(&kernel)? {
            cut.push(kernel);
            names.push(*name);
        }
    }
    let apart = Apart::of(cut)?;
    let mut found: Vec<Term> = (names.iter().zip(&apart.copies))
        .map(|(name, kernel)| Term {
            told: told(kernel),
            name: *name,
            kernel: kernel.clone(),
        })
        .collect();
    found.sort_by(|one, other| one.told.cmp(&other.told));
    let Some((members, total)) = one_more(&found)?.map_or_else(|| run(&found), |m| Ok(Some(m)))?
    else {
        return Ok(None);
    };
    Ok(Some(with_total(
        root,
        site,
        &Assign {
            // The reduction adds at f32, and the sum rounds once to its own type: the one it says, or its terms'.
            dtype: sum.dtype.or((dtype != DType::F32).then_some(dtype)),
            ..sum.clone()
        },
        form,
        &members,
        &apart.called(&total),
    )?))
}

/// Whether `kernel`, a term cut out of its body, reads no step of a recurrence.
fn reads_no_step(kernel: &Body) -> bool {
    kernel.iter_stmts().iter().all(|stmt| match &**stmt {
        Statement::Recur(_) => false,
        Statement::Call(call) => !call.target.is_open(),
        _ => true,
    })
}

/// The terms of a sum that are one reduction, and the kernel that stores it.
type Merged = (Vec<Name>, Body);

/// The first run among `terms`, in their order, that the step proof holds for.
fn run(terms: &[Term]) -> Result<Option<Merged>> {
    for group in terms.chunk_by(|one, other| one.told.0 == other.told.0) {
        for start in 0..group.len().saturating_sub(1) {
            let kernels: Vec<Body> = (group[start..].iter())
                .map(|term| term.kernel.clone())
                .collect();
            let Ok(proved) = prove(&kernels) else {
                continue;
            };
            let Ok(moved) = proved.at(&By::Walk(Expression::var(PLACE)), proved.steps) else {
                continue;
            };
            // Terms that do not move are one value twice, and a term that folds over more than the last is no
            // body of one reduction: its range would follow the place.
            let ranged = |body: &Body| {
                let walks = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Loop(l) if l.range.is_some());
                body.iter_stmts().iter().filter(|stmt| walks(stmt)).count()
            };
            if proved.moving().is_empty() || ranged(&moved) != ranged(&kernels[0]) {
                continue;
            }
            let names = (group[start..start + proved.steps].iter())
                .map(|term| term.name)
                .collect();
            return Ok(Some((names, reduced(&moved, proved.steps as i64)?)));
        }
    }
    Ok(None)
}

/// `kernel` with the reduction of its value over the place it reads in the value's stead.
fn reduced(kernel: &Body, trips: i64) -> Result<Body> {
    let (flat, around, store) = taken_off(kernel)?;
    // The place is an axis now, and a family around this one has a place of its own.
    let walk = Name::from("_tap");
    let here = HashMap::from([(Name::from(PLACE), Expression::var(&walk))]);
    let mut flat: Vec<Arc<Statement>> = flat
        .iter()
        .map(|stmt| Statement::substitute(stmt, &here))
        .collect();
    let total = Name::from("_total");
    flat.push(Arc::new(Statement::Accum(Accum {
        name: total,
        value: Expression::var(&store.values[0]),
        op: ElementwiseOp::Known(Operation::Add),
        dtype: None,
        axes: Arc::from([walk]),
        base: None,
    })));
    let fold = Loop::over(Axis::new(&walk, Dim::static_(trips), None), Body::new(flat));
    let stored = Arc::new(Statement::Write(Write {
        values: Arc::from([total]),
        ..store
    }));
    Ok(around
        .iter()
        .rev()
        .fold(Body::new(vec![fold, stored]), |inner, axis| {
            Body::new(vec![Loop::over(axis.clone(), inner)])
        }))
}

/// The first two of `terms`, in their order, of which one is a reduction and the other what it would fold past its
/// end, or ahead of its start.
fn one_more(terms: &[Term]) -> Result<Option<Merged>> {
    for fold in terms {
        let Some(trips) = trips(&fold.kernel) else {
            continue;
        };
        for other in terms {
            if other.name == fold.name {
                continue;
            }
            let names = || vec![fold.name, other.name];
            let more = self::trips(&other.kernel).unwrap_or(1);
            if is_copy(
                &walked_on(&fold.kernel, trips, more),
                &other.kernel,
                &[&fold.kernel],
            )? {
                return Ok(Some((names(), walked_on(&fold.kernel, 0, trips + more))));
            }
            if more == 1
                && is_copy(
                    &walked_on(&fold.kernel, -1, 1),
                    &other.kernel,
                    &[&fold.kernel],
                )?
            {
                return Ok(Some((names(), walked_on(&fold.kernel, -1, trips + 1))));
            }
        }
    }
    Ok(None)
}

/// The loop of `kernel`, the kernel of a term, that folds the value it stores, where that is a sum over a range.
fn fold_of(kernel: &Body) -> Option<Arc<Statement>> {
    let (flat, _, store) = taken_off(kernel).ok()?;
    let total = |accum: &Accum, axis: Name| {
        let sums = accum.op.known() == Some(Operation::Add) && accum.base.is_none();
        sums && accum.axes[..] == [axis]
    };
    flat.into_iter().find(|stmt| match &**stmt {
        Statement::Loop(l) if l.range.is_none() => {
            folded(l, store.values[0]).is_some_and(|accum| total(accum, l.axis.name))
        }
        _ => false,
    })
}

/// How many trips the reduction `kernel` stores takes, where it stores one.
fn trips(kernel: &Body) -> Option<i64> {
    match &*fold_of(kernel)? {
        Statement::Loop(l) => l.axis.extent.as_static(),
        _ => None,
    }
}

/// `kernel`, the kernel of a term that is a reduction, its range `trips` long and from `from` on.
fn walked_on(kernel: &Body, from: i64, trips: i64) -> Body {
    let fold = fold_of(kernel).expect("the term is a reduction");
    kernel.map_stmts(&mut |stmt| match &**stmt {
        Statement::Loop(l) if fold.same(stmt) => {
            let walk = l.axis.name;
            let on = Expression::binary(
                Operation::Add,
                Expression::var(&walk),
                Expression::int(from),
            );
            let sigma = HashMap::from([(walk, on)]);
            let body = l.body.map_each(&mut |inner| match &**inner {
                Statement::Accum(_) => inner.clone(),
                _ => Statement::substitute(inner, &sigma),
            });
            Some(Loop::over(
                Axis::new(&walk, Dim::static_(trips), None),
                body,
            ))
        }
        _ => Some(stmt.clone()),
    })
}

/// `root` with the terms `members` of `sum`, the sum at `site`, the one value the kernel `total` stores.
fn with_total(
    root: &Body,
    site: &Site,
    sum: &Assign,
    mut form: AffineTerms,
    members: &[Name],
    total: &Body,
) -> Result<Body> {
    form.terms
        .retain(|(_, term)| !term.as_var().is_some_and(|name| members.contains(name)));
    form.float &= form.offset != 0.0 || form.terms.iter().any(|(by, _)| by.abs() != 1.0);
    let added = |value: Name| {
        let mut form = form.clone();
        form.terms.push((1.0, Expression::var(&value)));
        Arc::new(Statement::Assign(Assign {
            value: affine_sum(form, &|name| Key::Str(*name)),
            ..sum.clone()
        }))
    };
    site.with(root, total, &Expression::int(0), &added)
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    fn normal(source: &str) -> String {
        text(&normalize_body(&body(source)).unwrap())
    }

    /// `given` in one reading is final: its normal form reads back as itself.
    fn final_form(given: &str) -> String {
        let once = normal(given);
        assert_eq!(normal(&once), once, "{given}");
        once
    }

    /// Rows of `exp(X)` combined one by one with `op`, the last `kept` results stored.
    fn combined(op: char, rows: &[usize], kept: usize) -> String {
        let mut lines = vec!["for j in 0..5:".to_owned()];
        let mut results: Vec<String> = Vec::new();
        for (at, row) in rows.iter().enumerate() {
            lines.push(format!("  x{at} = load X[{row}, j]\n  y{at} = exp(x{at})"));
            results.push(match results.last() {
                None => format!("y{at}"),
                Some(last) => {
                    lines.push(format!("  s{at} = {last} {op} y{at}"));
                    format!("s{at}")
                }
            });
        }
        for (at, result) in results[rows.len() - kept..].iter().enumerate() {
            lines.push(format!("  out{at}[j] = {result}"));
        }
        lines.join("\n")
    }

    /// Who reads a row decides whether it is a subroutine, a term of a reduction or a step of a recurrence. Each is
    /// asked where every reader of it is in sight, so one reading answers it.
    #[test]
    fn a_body_that_reads_a_row_twice_is_final_after_one_reading() {
        let rows = |count: usize| {
            (0..3usize.pow(count as u32))
                .map(move |n| (0..count).map(|at| n / 3usize.pow(at as u32) % 3).collect())
        };
        for op in ['+', '-', '*'] {
            for given in rows(2).chain(rows(3)).collect::<Vec<Vec<usize>>>() {
                for kept in 1..=given.len() {
                    final_form(&combined(op, &given, kept));
                }
            }
        }
        // A sum whose second reading found a reduction, and whose third found a recurrence.
        for given in [[0, 1, 0, 0], [0, 1, 2, 1], [0, 0, 0, 0]] {
            for kept in 1..=4 {
                final_form(&combined('+', &given, kept));
            }
        }
    }

    #[test]
    fn a_term_another_statement_reads_stays_a_term() {
        // Row 1 stands between rows 0 and 5, and is stored too: the other two are the reduction.
        let given = combined('+', &[0, 1, 5], 1) + "\n  own[j] = y1";
        let seen = final_form(&given);
        assert_eq!(seen.matches("load X[5 * ").count(), 1, "{seen}");
        assert_eq!(seen.matches("load X[1, ").count(), 1, "{seen}");
    }

    #[test]
    fn a_row_read_twice_by_one_sum_counts_twice_whoever_names_it() {
        let called = "sub row(r in 0..4, p in 0..5) -> y:
  x = load X[r, p]
  y = exp(x)
for j in 0..5:
  y0 = call row[X](0, j)
  s0 = y0 + y0
  y1 = call row[X](1, j)
  s1 = s0 + y1
  y2 = call row[X](2, j)
  s2 = s1 + y2
  out0[j] = s2";
        let seen = final_form(called);
        assert_eq!(seen, normal(&combined('+', &[0, 0, 1, 2], 1)));
        assert!(seen.contains("2 * "), "{seen}");
    }

    /// A row of nine places convolved with four taps, `padded` of them past its end at either side, the terms added
    /// in the order of `taps`.
    fn convolved(taps: &[usize], padded: i64) -> String {
        let mut lines = vec![format!(
            "for c in 0..16:\n  for t in 0..{}:",
            6 + 2 * padded
        )];
        for k in taps {
            let at = *k as i64 - padded;
            lines.push(format!("    w{k} = load W[c, {k}]"));
            lines.push(format!(
                "    r{k} = load X[0 <= t + {at} && t + {at} < 9 ? t + {at} : 0, c]"
            ));
            lines.push("    none = 0.0".to_owned());
            let tests: Vec<String> = [
                (at < 0).then(|| format!("{} <= t", -at)),
                (6 + 2 * padded + at > 9).then(|| format!("t < {}", 9 - at)),
            ]
            .into_iter()
            .flatten()
            .collect();
            match tests.is_empty() {
                true => lines.push(format!("    x{k} = r{k}")),
                false => lines.push(format!(
                    "    x{k} = select:\n      r{k} when {}\n      none when true",
                    tests.join(" && ")
                )),
            }
            lines.push(format!("    p{k} = w{k} * x{k}"));
        }
        let terms: Vec<String> = taps.iter().map(|k| format!("p{k}")).collect();
        lines.push(format!("    v = {}", terms.join(" + ")));
        lines.push("    out[c, t] = v".to_owned());
        lines.join("\n")
    }

    #[test]
    fn a_short_convolution_is_one_reduction_over_its_taps() {
        for padded in [0, 3] {
            let seen = normal(&convolved(&[0, 1, 2, 3], padded));
            assert_eq!(seen.matches("load W").count(), 1, "{seen}");
            assert_eq!(seen.matches("in 0..4:").count(), 1, "{seen}");
            assert_eq!(seen.matches("<- add(").count(), 1, "{seen}");
        }
    }

    #[test]
    fn the_order_the_terms_are_added_in_decides_nothing() {
        let first = normal(&convolved(&[0, 1, 2, 3], 3));
        for taps in permutations(&[0, 1, 2, 3]) {
            assert_eq!(normal(&convolved(&taps, 3)), first, "{taps:?}");
        }
    }

    #[test]
    fn a_window_written_out_is_the_window_the_source_folds() {
        let folded = "for c in 0..16:
  for t in 0..6:
    for k in 0..4:
      w = load W[c, k]
      x = load X[t + k, c]
      p = w * x
      s <- add(s, p) over k
    out[c, t] = s";
        assert_eq!(normal(&convolved(&[0, 1, 2, 3], 0)), normal(folded));
    }

    #[test]
    fn a_value_added_to_itself_is_twice_the_value() {
        let seen = normal(
            "for i in 0..8:
  a = load X[i]
  b = exp(a)
  c = load X[i]
  d = exp(c)
  v = b + d
  out[i] = v",
        );
        assert!(!seen.contains("<-"), "{seen}");
        assert!(seen.contains("2 * "), "{seen}");
    }

    /// A step is taken after the one before it, so a sum of the state of two steps is no reduction.
    #[test]
    fn a_term_that_reads_the_step_stays_in_the_step() {
        let seen = normal(
            "sub start(i in 0..8) -> z:
  z = load S[i]
sub walk(t in 0..4, i in 0..8) -> v seed start[S]:
  for k in 0..8:
    old = recur(t - 1, k)
    w = load W[i, k]
    p = old * w
    s <- add(s, p) over k
  back = recur(t - 1, i)
  x = load X[t, i]
  v = s + back + x
for i in 0..8:
  v = call walk[S, W, X](3, i)
  out[i] = v",
        );
        assert_eq!(seen.matches("<- add(").count(), 1, "{seen}");
    }

    /// A reduction adds 32-bit floats, which hold no 32-bit integer in full.
    #[test]
    fn the_terms_of_an_integer_sum_stay_terms() {
        let seen = normal(
            "for i in 0..8:
  i32 a = load X[i]
  i32 b = load X[i + 1]
  i32 c = load X[i + 2]
  v = a + b + c
  out[i] = v",
        );
        assert!(!seen.contains("<- add("), "{seen}");
    }

    /// A window of three taps written out, its loads of type `load` and its sum of type `sum`, from `first` on.
    fn window(load: &str, sum: &str, at: &str, first: usize) -> String {
        let of = |tap: usize| match first + tap {
            0 => at.to_owned(),
            offset => format!("{at} + {offset}"),
        };
        normal(&format!(
            "for i in 0..8:
  i32 k = load I[i]
  {load} a = load X[{}]
  {load} b = load X[{}]
  {load} c = load X[{}]
  {sum}v = a + b + c
  r = exp(v)
  out[i, k] = r",
            of(0),
            of(1),
            of(2)
        ))
    }

    /// The reduction adds at f32 and the sum rounds once to its own type. Two f16 values add at f16 where nothing is
    /// said, and two bf16 values at f32.
    #[test]
    fn a_sum_of_a_narrower_type_rounds_once() {
        for (load, sum, rounded) in [
            ("f16", "", Some("f16")),
            ("f16", "f16 ", Some("f16")),
            ("bf16", "bf16 ", Some("bf16")),
            ("bf16", "", None),
        ] {
            let seen = window(load, sum, "i", 0);
            assert_eq!(seen.matches("in 0..3:").count(), 1, "{seen}");
            let rounding = |ty: &str| seen.contains(&format!("{ty} v0 = acc0"));
            for ty in ["f16", "bf16"] {
                assert_eq!(rounding(&format!("  {ty}")), rounded == Some(ty), "{seen}");
            }
        }
    }

    /// The place a loaded value gives is a place as a coordinate's is: the tap at it is one of the window's.
    #[test]
    fn a_window_at_a_loaded_place_is_one_reduction_at_every_offset() {
        for at in ["i", "k", "i + k"] {
            for first in [0, 1] {
                let seen = window("f32", "f32 ", at, first);
                assert_eq!(seen.matches("load X").count(), 1, "{seen}");
                assert_eq!(seen.matches("in 0..3:").count(), 1, "{seen}");
            }
        }
    }

    #[test]
    fn a_term_that_is_zero_is_no_further_trip_of_a_masked_reduction() {
        // Past its end the mask leaves nothing of the reduction but a zero, which is what the other term is. The
        // reduction goes on reading its row there all the same, and the buffer ends with the last trip.
        let seen = normal(
            "
sub masked(i in 0..4) -> s:
  for j in 0..4:
    for k in 0..4:
      x = load X[j, k]
      a <- add(a, x) over k
    d = load D[i, j]
    let bool no = false
    let bool yes = true
    above = select:
      yes when i + 1 <= j
      no when true
    w = where(above, -inf, d)
    m = exp(w)
    p = a * m
    s <- add(s, p) over j
sub empty(i in 0..4) -> r:
  for k in 0..4:
    d = load D[i, k]
    none = 0.0
    z = d * none
    r <- add(r, z) over k
for i in 0..4:
  s = call masked[X, D](i)
  r = call empty[D](i)
  v = s + r
  out[i] = v
",
        );
        assert!(!seen.contains("in 0..5"), "{seen}");
    }
}
