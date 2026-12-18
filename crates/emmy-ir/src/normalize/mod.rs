//! Body normalization: the canonical form every Loop IR body takes at construction. Pure `Body → Body` steps and the
//! entry points over them, each memoized by the body's exact form. Normalization answers to no knob, pin or evidence;
//! a transform something decides is a pipeline pass.
//!
//! The normal form is two layers. The first is the body written out ([`written_out`]): every call of a subroutine
//! expanded and the operations in normal form (`operations`, which takes a body's calls as they are and is what an
//! identity digests). The second is the rule for what is a subroutine ([`repeated`]), which reads the first and makes
//! the subroutines: [`normalize_body`]. A chain among the values it names is a recurrence too, and copies among them
//! are one body, and the rule then reads the body again. So the form follows from the computation alone, whatever
//! calls the body was given. A reader that needs every operation takes the first layer.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::axis::{Axis, SYMBOLIC_AXIS_HI};
use crate::body::Body;
use crate::dtype::DType;
use crate::expr::{Expression, Interval, SimplifyCtx};
use crate::memo::Forms;
use crate::numbering::{Chains, congruent_states, spelled_key, value_numbers};
use crate::order::topological_sort;
use crate::statement::*;
use crate::{Error, Name, Result};

/// Push an iteration axis `[0, extent)` into a simplification context so index expressions over it fold.
pub fn extend_simplify_ctx(ctx: &SimplifyCtx, axis: &Axis) -> SimplifyCtx {
    match axis.extent.as_static() {
        Some(n) => ctx.extend(
            &axis.name,
            Interval::new(0, n as i128 - 1),
            Some(Expression::int(n)),
        ),
        None => ctx.extend(
            &axis.name,
            Interval::new(0, SYMBOLIC_AXIS_HI),
            Some(axis.extent.expression.clone()),
        ),
    }
}

/// `ctx` under the ranges `stmt` states for the built-ins, which hold in its own expressions and in its child bodies
/// (a `Grid`'s launch); `None` where it states none.
pub fn launch_ctx(ctx: &SimplifyCtx, stmt: &Statement) -> Option<SimplifyCtx> {
    let ranges = stmt.launch_ranges();
    (!ranges.is_empty()).then(|| {
        ranges
            .into_iter()
            .fold(ctx.clone(), |ctx, (builtin, range)| {
                ctx.extend(builtin.text(), range, None)
            })
    })
}

/// Whether a name is an integer coordinate under `ctx`: an axis in scope, which is what it holds a range of. A
/// condition's integer polyhedron is read over these.
pub(crate) fn coordinates(ctx: &SimplifyCtx) -> impl Fn(Name) -> bool + '_ {
    |name| ctx.ranges.contains_key(&name)
}

/// `ctx` inside `stmt`'s child bodies: under the ranges of the axes it binds for them. A loop that walks a range
/// binds its axis to that range, with the comparisons it states.
pub fn inner_ctx(ctx: &SimplifyCtx, stmt: &Statement) -> SimplifyCtx {
    // A loop that steps is a kernel's, whose builder wrote its body under the axis's extent: it is analysed so.
    if let Statement::Loop(l) = stmt
        && l.range.is_some()
        && l.step.is_none()
    {
        return l.walk().extend(ctx, l.axis.name, &l.axis.extent);
    }
    stmt.bound_axes()
        .iter()
        .fold(ctx.clone(), |inner, axis| extend_simplify_ctx(&inner, axis))
}

// --- the memo -------------------------------------------------------------------------------------------

/// The forms of the bodies met in this process: the normal forms, the forms of their operations, the written-out forms
/// and the optimized forms. A normal form and a form of the operations is its own: a body built again equal to one
/// reads it back instead of taking it again.
pub static NORMAL_FORMS: Forms = Forms::new(true);
pub(crate) static OPERATION_FORMS: Forms = Forms::new(true);
pub(crate) static WRITTEN_FORMS: Forms = Forms::new(false);
pub static OPTIMIZED_FORMS: Forms = Forms::new(false);

/// The executable normal form of `body`: what the body already knows, else the memo's, else computed and kept.
pub fn normalize_body(body: &Body) -> Result<Body> {
    if let Some(normal) = body.normal_form() {
        return Ok(normal);
    }
    let normal = NORMAL_FORMS.of(body, normalize_uncached)?;
    body.remember_normal_form(&normal);
    Ok(normal)
}

/// The normal form of `body`'s operations, its calls as they are: every exact simplification, every value once at
/// the shallowest scope that can hold it, the canonical order and names, and each subroutine it calls canonical. The
/// first layer of the normal form, which decides nothing about what is a subroutine: an identity digests it, and
/// the kernel that stores a subroutine, built to name it, takes it.
pub(crate) fn operations(body: &Body) -> Result<Body> {
    OPERATION_FORMS.of(body, operations_uncached)
}

/// `body` with every subroutine computed where it is read: a chain of subroutines that are one step taken again and
/// again rolled into one recurrence ([`roll_chains`]), then each call expanded ([`expand_calls`]), the normal form of
/// the operations taken and the copies of one computation merged ([`merge_copies`]), with no subroutine made. It is
/// what makes the expanded bodies one kernel: one of every equal value is kept, and sibling reductions that walk one
/// range become one loop. A recurrence's call stays, since its steps are a loop. Forming a recurrence can leave a call
/// of its seed where no earlier step defined the cell, which is expanded like any other.
pub fn written_out(body: &Body) -> Result<Body> {
    WRITTEN_FORMS.of(body, |body| {
        let (rolled, refused) = roll_chains(&windows_of_one(body)?)?;
        let rolled = drop_single_cells(&merge_given_copies(&rolled)?)?;
        // A chain that is no recurrence and cannot be written out is an error, and it says why the roll left it.
        let written = expanded(&rolled).map_err(|err| match (err, refused.is_empty()) {
            (Error::Value(message), false) => {
                Error::Value(format!("{message}\n{}", refused.join("\n")))
            }
            (err, _) => err,
        })?;
        // The order of a recurrence's cells is read off its step written out, so it is settled here and nowhere
        // else: the body read again holds each recurrence over the cells in the order of their content.
        let ordered = order_cells(&written)?;
        match ordered.ptr_eq(&written) {
            true => Ok(written),
            false => operations_over_shared_loops(&ordered),
        }
    })
}

/// `body` with each call expanded, the normal form of the operations taken and the copies of one computation merged
/// ([`merge_copies`]), as far as there are any: the writing out without the roll, which the roll reads a step with.
pub(crate) fn expanded(body: &Body) -> Result<Body> {
    // The calls are expanded ahead of the normal form: a subroutine that is written out is never named.
    let first = operations_over_shared_loops(&expand_calls(body)?)?;
    until_final(first, "the writing out of a body's calls", |out| {
        // Copies are merged once every call is expanded and equal values are one: who reads a copy is then all there.
        let next = expand_calls(out)?;
        let next = if next.ptr_eq(out) {
            merge_copies(out)?
        } else {
            next
        };
        match next.ptr_eq(out) {
            true => Ok(None),
            false => operations_over_shared_loops(&next).map(Some),
        }
    })
}

/// `body`, a kernel in normal form, with the values of its steps computed where they are read
/// ([`expand_step_values`]): its other subroutines stay, and its recurrences read themselves and one another by
/// `Recur` and by calls alone. The cut reads a kernel so: a value of a step is no seam of it.
pub fn steps_written_out(body: &Body) -> Result<Body> {
    let expanded = expand_step_values(body)?;
    if expanded.ptr_eq(body) {
        return Ok(body.clone());
    }
    operations(&expanded)
}

/// The optimizing half of the normal form: every exact simplification and every value computed once at the
/// shallowest scope that can hold it, with the statement order and the names as they stand wherever nothing moved.
/// It is what a body no identity reads takes (a Kernel IR body): [`normalize_body`] is this and then the canonical
/// order and names.
pub fn optimize_body(body: &Body) -> Result<Body> {
    OPTIMIZED_FORMS.of(body, optimize_uncached)
}

/// The optimized form, computed afresh.
pub fn optimize_uncached(body: &Body) -> Result<Body> {
    let first = distinct_names(&topological_sort(body)?);
    until_final(first, "the optimized form", |stmts| {
        let folded = fold_conditions(&fold_trivial_selects(&prepared(stmts, false)?));
        let next = one_operation_per_definition(&folded, &HashSet::new());
        Ok((next != *stmts).then_some(next))
    })
}

/// The normal form, computed afresh: the body written out, the rule for what is a subroutine read off it, and the
/// operations of the body the rule leaves in normal form.
///
/// The roll and the merge of copies read the values a body names, and a body may be given with its repeated work named
/// nowhere. So a chain among the values the rule names is rolled too, the copies among them are merged, and the rule
/// reads the kernel with that recurrence or that reduction. A chain among the statements is one the rule names nothing
/// of, and is rolled after those. Each round takes the states of a chain out of the body, and a chain that starts from
/// a state of another is there once that one is rolled.
///
/// This is no part of [`written_out`]: a reader that has put the states of a kernel in buffers takes that form of what
/// it built, and is given no recurrence the kernel does not have.
pub fn normalize_uncached(body: &Body) -> Result<Body> {
    let mut ruled = body.clone();
    let written = until_final(written_out(body)?, "the roll of repeated work", |written| {
        ruled = repeated_work(written)?;
        let (rolled, _) = roll_chains(&ruled)?;
        if !rolled.ptr_eq(&ruled) {
            return written_out(&rolled).map(Some);
        }
        let merged = merge_given_copies(&ruled)?;
        if !merged.ptr_eq(&ruled) {
            let merged = written_out(&merged)?;
            if merged != *written {
                return Ok(Some(merged));
            }
        }
        let rolled = in_each(written, &roll_statements)?;
        match rolled.ptr_eq(written) {
            true => Ok(None),
            false => written_out(&rolled).map(Some),
        }
    })?;
    if ruled.ptr_eq(&written) {
        return Ok(written);
    }
    operations(&ruled)
}

/// Prototype measurement: how often the operations are formed and ordered, and the time each takes.
pub(crate) mod spent {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub const RELAXED: Ordering = Ordering::Relaxed;
    pub static FORMS: AtomicU64 = AtomicU64::new(0);
    pub static ROUNDS: AtomicU64 = AtomicU64::new(0);
    pub static ORDERS: AtomicU64 = AtomicU64::new(0);
    pub static ORDER_NANOS: AtomicU64 = AtomicU64::new(0);
    pub static FORM_NANOS: AtomicU64 = AtomicU64::new(0);
}

/// [`operations`], computed afresh.
fn operations_uncached(body: &Body) -> Result<Body> {
    // A call is one value of the body, and what it calls is canonical before the body is ordered: the order and the
    // digests read a subroutine by what its canonical body computes.
    let body = &canonical_calls(body)?;
    // Motion can put two lexical bindings of one name in one scope; the order keeps their lexical reading and the
    // sequential names tell them apart.
    let first = rename_ssa_sequential(&topological_sort(body)?);
    // The split feeds the steps ahead of it, so the steps run again after a split that changed the body. The order
    // permutes and names, and the operand order inside a value reads the ranks the order gives, which the order in
    // turn spells by: the form is final when one whole round leaves the body alone.
    spent::FORMS.fetch_add(1, spent::RELAXED);
    let begun = std::time::Instant::now();
    let settled = until_final(first, "the normal form of the operations", |stmts| {
        spent::ROUNDS.fetch_add(1, spent::RELAXED);
        let prepared = prepare_body(stmts)?;
        let split = one_region_per_sum(&signs_outwards(&fold_trivial_selects(&prepared)));
        if split != prepared {
            return Ok(Some(split));
        }
        Ok((prepared != *stmts).then_some(prepared))
    })?;
    let ordering = std::time::Instant::now();
    let settled = drop_unread_values(&canonical_order(&settled)?);
    spent::ORDERS.fetch_add(1, spent::RELAXED);
    spent::ORDER_NANOS.fetch_add(ordering.elapsed().as_nanos() as u64, spent::RELAXED);
    spent::FORM_NANOS.fetch_add(begun.elapsed().as_nanos() as u64, spent::RELAXED);
    Ok(drop_computed_types(&settled))
}

/// The exact simplifications, then every value placed once; the three run until the first two leave a placed body
/// alone.
pub fn prepare_body(body: &Body) -> Result<Body> {
    prepared(body, true)
}

/// [`prepare_body`] with its canonical loop steps (size-one loops dropped, free axes ordered, sibling reduce loops
/// over one axis merged into one loop) or without them. They are Loop IR's: the merge makes the four loops of four
/// rows one body. A kernel's loops are its schedule, and stay as their builder wrote them.
fn prepared(body: &Body, canonical_loops: bool) -> Result<Body> {
    let mut stmts = topological_sort(body)?;
    if canonical_loops {
        stmts = drop_size_one_free_axes(&state_types(&stmts));
        stmts = drop_size_one_reduce_axes(&stmts);
    }
    stmts = fold_trivial_selects(&stmts);
    stmts = inline_literals(&stmts);
    stmts = drop_unread_values(&stmts);
    let placed = |stmts: &Body, settled: bool| -> Result<Option<Body>> {
        let merged = if canonical_loops {
            let stated = state_types(stmts);
            merge_sibling_reduce_loops(&canonical_directions(&guards_as_ranges(
                &canonical_ranges(&stated)?,
            )?)?)?
        } else {
            stmts.clone()
        };
        let read = fold_neutral_operands(&fold_literal_wheres(&inline_literals(&merged)));
        let simplified = simplify_body(&read)?;
        let simplified =
            canonicalize_expressions(&drop_unread_values(&simplified), &[], canonical_loops)?;
        if settled && simplified == *stmts {
            return Ok(None);
        }
        let numbering = value_numbers(&simplified, &spelled_key, Chains::Flat);
        let groups = congruent_states(&simplified, &numbering);
        let placed_values = place_values_numbered(&simplified, &numbering)?;
        let mut next = merge_congruent_states(&placed_values, &groups);
        if canonical_loops {
            // What a Loop IR body says of its selects, each once: a value under the tests it is read under, and a
            // select of a select as one. Each reads a test off its integer polyhedron, so neither waits on its
            // spelling. They read a body whose equal values are one: what a value is read under is what every reader of
            // it says, and a value written once per reader, as a subroutine expanded at two calls writes it, would take
            // each reader's spelling and stay two values.
            let chosen = flatten_selects(&masks_as_selects(&simplify_under_demand(&next)?))?;
            next = plain_selects_as_wheres(&operations_into_choices(&chosen)?);
        }
        Ok(Some(next))
    };
    // A body is final once its values were placed, so the first round always places them.
    let first = placed(&stmts, false)?.unwrap_or(stmts);
    until_final(first, "the merge, simplification and placement", |stmts| {
        placed(stmts, true)
    })
}

/// How many rounds a fixed point may take before it is taken for one that goes round for ever. It is no budget: the
/// depth of what a body holds is what the rounds follow.
const ROUNDS: usize = 256;

/// `value` with `round` taken until it finds nothing more to do (`None`). An error where it never does, so no step
/// stops on a value it would still change.
pub(crate) fn until_final<T>(
    mut value: T,
    steps: &str,
    mut round: impl FnMut(&T) -> Result<Option<T>>,
) -> Result<T> {
    for _ in 0..ROUNDS {
        match round(&value)? {
            None => return Ok(value),
            Some(next) => value = next,
        }
    }
    Err(Error::Value(format!(
        "{steps} did not settle in {ROUNDS} rounds"
    )))
}

pub(crate) fn with_bodies(stmt: &Arc<Statement>, bodies: Vec<Body>) -> Arc<Statement> {
    Statement::rebuild_bodies(stmt, bodies)
}

/// `shell`, a rewrite of `stmt` with its bodies emptied, holding `bodies`: `stmt` itself when that is what it already
/// holds, so a block rebuilt through an empty shell keeps its pointer where nothing changed.
pub(crate) fn refilled(
    stmt: &Arc<Statement>,
    shell: &Arc<Statement>,
    bodies: Vec<Body>,
) -> Arc<Statement> {
    let built = with_bodies(shell, bodies);
    if built.same(stmt) {
        stmt.clone()
    } else {
        built
    }
}

/// The accumulation of `name` that `l` folds: it stands in the loop's body, or in a loop of that body which folds
/// it over this loop's axis too.
pub(crate) fn folded(l: &Loop, name: Name) -> Option<&Accum> {
    l.body.stmts().iter().find_map(|stmt| match &**stmt {
        Statement::Accum(a) if a.name == name => Some(a),
        Statement::Loop(inner) => folded(inner, name).filter(|a| a.axes.contains(&l.axis.name)),
        _ => None,
    })
}

/// `stmt`, a loop that folds `name`, without that accumulation; `None` where another statement of the loop reads
/// the accumulator while it runs, which no value read after the loop stands for. A second statement that folds it
/// reads what the first left.
pub(crate) fn without_accum(stmt: &Arc<Statement>, name: Name) -> Option<Arc<Statement>> {
    let (mut running, mut updates) = (false, 0);
    let bodies = stmt
        .nested()
        .iter()
        .map(|child| {
            child.map_stmts(&mut |inner| match &**inner {
                Statement::Accum(a) if a.name == name => {
                    updates += 1;
                    None
                }
                _ => {
                    running |= inner.nested().is_empty() && inner.deps().contains(&name);
                    Some(inner.clone())
                }
            })
        })
        .collect();
    (!running && updates < 2).then(|| with_bodies(stmt, bodies))
}

fn substituted(stmt: &Arc<Statement>, name: &Name, value: Expression) -> Arc<Statement> {
    Statement::substitute(stmt, &HashMap::from([(*name, value)]))
}

fn assign(name: &Name, value: Expression, dtype: Option<DType>) -> Arc<Statement> {
    Arc::new(Statement::Assign(Assign {
        name: *name,
        value,
        dtype,
    }))
}

mod arguments;
pub mod axes;
pub mod calls;
pub mod canonical;
mod cells;
pub mod congruent;
mod copies;
pub mod definitions;
pub mod demand;
pub mod fold;
mod in_place;
pub mod nests;
pub mod outline;
pub mod place;
#[cfg(test)]
mod random;
pub mod ranges;
pub mod repeated;
pub mod roll;
pub mod seeds;
pub mod selects;
pub mod siblings;
pub mod simplify;
pub mod subroutines;
mod sums;
pub mod ties;

pub use axes::*;
pub use calls::{expand_calls, expand_step_values};
pub use canonical::*;
use cells::{drop_single_cells, order_cells};
pub use congruent::*;
use copies::{in_each, merge_copies, merge_given_copies};
pub use definitions::*;
pub use demand::*;
pub use fold::*;
use nests::operations_over_shared_loops;
pub(crate) use outline::summed;
pub use outline::{stored_subroutine, value_subroutine};
pub use place::*;
pub use ranges::*;
pub use repeated::reductions_outlined;
use repeated::repeated_work;
use roll::{roll_chains, roll_statements, windows_of_one};
pub use selects::*;
pub use siblings::*;
pub use simplify::*;
pub(crate) use subroutines::canonical_calls;
pub use subroutines::{canonical_contents, canonical_subroutine, with_content, with_contents};

#[cfg(test)]
mod tests {
    use super::testing::eval_int;
    use super::*;
    use crate::axis::Dim;
    use crate::expr::parse as parse_expression;
    use crate::text::{body_text, parse_body};

    /// One computation: a value two readers share. One reader stands under a test in the value's own scope. The
    /// other stands in a loop whose select is inside the loop, and whose sum is read everywhere.
    const SHARED: &str = "
for i in 0..8:
  x = load X[i]
  y = load Y[i]
  t = 4 <= i ? x : y
  u = t * x
  for j in 0..4:
    z = load Z[i, j]
    p = t * z
    s = select:
      p when 4 <= i
      z when true
    acc <- add(acc, s) over j
  w = select:
    u when 4 <= i
    y when true
  r = w * acc
  out[i] = r
";

    #[test]
    fn a_chain_deeper_than_any_number_of_rounds_settles() {
        // Two values of a link are one only once the two they read are, so each link takes a round.
        let mut lines = vec!["a0 = load X[i]".to_owned(), "b0 = load X[i]".to_owned()];
        for link in 1..24 {
            let before = link - 1;
            lines.push(format!("a{link} = a{before} + b{before}"));
            lines.push(format!("c{link} = exp(a{link})"));
            lines.push(format!("b{link} = b{before} + a{before}"));
        }
        lines.push("out[i] = c23".to_owned());
        let body = parse_body(&format!("for i in 0..8:\n  {}", lines.join("\n  "))).unwrap();
        let seen = body_text(&normalize_body(&body).unwrap()).unwrap();
        assert_eq!(seen.matches("load").count(), 1, "{seen}");
        assert_eq!(seen.matches('+').count(), 0, "{seen}");
    }

    /// A chain of links each of which is a literal, or the link before it, once the link before is one: the whole chain
    /// is read at once, however long it is.
    #[test]
    fn a_chain_of_literals_settles_at_any_length() {
        let zero = "let f32 s0 = 0.0";
        let loaded = "s0 = load Y[j]";
        let row = "for c{k} in 0..3:\n    f32 w{k} = load W[{k}, c{k}]\n    f32 m{k} = w{k} * {s}\n    f32 a{k} <- add(a{k}, m{k}) over c{k}\n  f32 {o} = a{k} + 0.0";
        for (start, link) in [
            (zero, "f32 {o} = {s} * {x}"),
            ("let s0 = 0.0", "{o} = {s} * {x}"),
            (zero, "f32 {o} = {s} + 0.0"),
            ("let f32 s0 = 1.0", "f32 {o} = {s} * 1.0"),
            (zero, "f32 {o} = {s} * {x} + 0.0"),
            (zero, "f32 {o} = maximum({s}, 0.0)"),
            (zero, "f32 {o} = maximum({s}, {s} * {x})"),
            (zero, row),
            (zero, "f32 {o} = {s} / {x}"),
            (loaded, "f32 {o} = maximum({s}, {s})"),
        ] {
            let links: Vec<String> = (0..400)
                .map(|k| {
                    let link = link.replace("{o}", &format!("s{}", k + 1));
                    let link = link.replace("{s}", &format!("s{k}"));
                    let link = link
                        .replace("{x}", &format!("x{k}"))
                        .replace("{k}", &k.to_string());
                    format!("  f32 x{k} = load X[{k}, j]\n  {link}")
                })
                .collect();
            let given = format!(
                "for j in 0..5:\n  {start}\n{}\n  O[j] = s400",
                links.join("\n")
            );
            let normal = normalize_body(&parse_body(&given).unwrap()).unwrap();
            let seen = body_text(&normal).unwrap();
            assert!(seen.lines().count() <= 4, "{link}: {seen}");
            assert!(!seen.contains('X'), "{link}: {seen}");
        }
    }

    /// A sum of zeros beside another sum is zero, and no subroutine is made of it.
    #[test]
    fn a_sum_of_zeros_beside_another_is_zero() {
        let given = "
for i in 0..4:
  for k in 0..3:
    x = load X[i, k]
    y = exp(x)
    s <- add(s, y) over k
    z = x * 0.0
    t <- add(t, z) over k
    d = x - x
    u <- add(u, d) over k
  O[i] = s
  P[i] = t
  Q[i] = u
";
        let normal = normalize_body(&parse_body(given).unwrap()).unwrap();
        let seen = body_text(&normal).unwrap();
        assert_eq!(seen.matches("<- add").count(), 1, "{seen}");
        assert!(!seen.contains("sub "), "{seen}");
        assert!(normalize_uncached(&normal).unwrap() == normal, "{seen}");
    }

    #[test]
    fn a_value_two_readers_share_is_one_form_written_once_or_once_per_reader() {
        // The expansion of a subroutine at two calls writes its value once per reader. Read under what each
        // reader says, the copy under the test would drop its guard and stay another value than the other copy.
        let twice = SHARED.replace("  u = t * x\n", "  t1 = 4 <= i ? x : y\n  u = t1 * x\n");
        let shared = prepare_body(&parse_body(SHARED.trim()).unwrap()).unwrap();
        let twice = prepare_body(&parse_body(twice.trim()).unwrap()).unwrap();
        assert_eq!(body_text(&twice).unwrap(), body_text(&shared).unwrap());
        assert_eq!(
            body_text(&normalize_body(&twice).unwrap()).unwrap(),
            body_text(&normalize_body(&shared).unwrap()).unwrap()
        );
    }

    #[test]
    fn copies_that_are_calls_of_one_value_are_merged_once_the_value_is_named() {
        use crate::normalize::testing::{body, indented, text};
        // Two taps of a window over a history and new rows. Written out, the second reads the history at two rows in
        // three and is no copy of the first; both are the value at a slot of the window.
        let window = |v: &str, at: &str, tap: &str| {
            format!(
                "  a{v} = load h[{at} < 3 ? {at} : 0]
  b{v} = load x[{at} < 3 ? 0 : {at} - 3]
  c{v} = select:
    a{v} when {at} < 3
    b{v} when true
  d{v} = load w[{tap}]
  p{v} = c{v} * d{v}
"
            )
        };
        let apart = format!(
            "for i in 0..4:\n{}{}  v = p0 + p1\n  u = exp(v)\n  o[i] = u",
            window("0", "i", "0"),
            window("1", "i + 1", "1")
        );
        let summed = format!(
            "for i in 0..4:\n  for t in 0..2:\n{}\n    s <- add(s, p0) over t\n  u = exp(s)\n  o[i] = u",
            indented(&window("0", "i + t", "t"))
        );
        let seen = text(&normalize_body(&body(&apart)).unwrap());
        assert_eq!(text(&normalize_body(&body(&summed)).unwrap()), seen);
        assert_eq!(text(&normalize_body(&body(&seen)).unwrap()), seen);
    }

    #[test]
    fn a_normal_form_holds_its_calls_and_names_each_subroutine_by_content() {
        let text = |name: &str, row: &str| {
            format!(
                "sub {name}({row} in 0..3, col in 0..8) -> sum:
  for k in 0..16:
    xv = load x[{row}, k]
    wv = load weight[col, k]
    product = multiply(xv, wv)
    sum <- add(sum, product) over k
for k in 0..3:
  for c in 0..8:
    left = call {name}[x, weight](k, c)
    right = call {name}[x, weight](k, (c + 4) % 8)
    value = add(left, right)
    out[k, c] = value"
            )
        };
        let normal = normalize_body(&parse_body(&text("project", "row")).unwrap()).unwrap();
        let spelled = body_text(&normal).unwrap();
        assert!(spelled.starts_with("sub s_"), "{spelled}");
        // One subroutine for the two columns, over the weight's rows and the rows of `x`, called at each.
        assert!(spelled.contains("(p0 in 0..8, p1 in 0..3)"), "{spelled}");
        assert_eq!(spelled.matches(" = call s_").count(), 2, "{spelled}");
        assert!(
            spelled.contains("]((a1 + 4) % 8, a0)") && spelled.contains("](a1, a0)"),
            "{spelled}"
        );
        // The spelling of the subroutine and of its parameters decides nothing, and the form reads back as itself.
        let other = normalize_body(&parse_body(&text("dot", "r")).unwrap()).unwrap();
        assert_eq!(spelled, body_text(&other).unwrap());
        let again = normalize_body(&parse_body(&spelled).unwrap()).unwrap();
        assert_eq!(spelled, body_text(&again).unwrap());
        // One object per content: the calls of two bodies agree by object.
        assert_eq!(normal, other);
        assert_eq!(normal, again);
    }

    /// A delta-rule-like recurrence: each step reads the whole state a step back, from a seed buffer before the first.
    fn recurrence(name: &str, seed: &str, op: &str) -> String {
        format!(
            "sub {seed}(q in 0..8, r in 0..8) -> c:
  c = load start[q, r]
sub {name}(t in 0..4, i in 0..8, j in 0..8) -> v seed {seed}[start]:
  for k in 0..8:
    x = recur(t - 1, i, k)
    w = load W[t, k, j]
    y = x * w
    acc <- {op}(acc, y) over k
  u = load U[t, i, j]
  v = acc + u
for a0 in 0..4:
  for a1 in 0..8:
    for a2 in 0..8:
      v0 = call {name}[W, U, start](a0, a1, a2)
      out[a1, a2] = v0"
        )
    }

    #[test]
    fn a_recurrence_is_named_by_its_content_and_its_seed() {
        let spelled = |name: &str, seed: &str, op: &str| {
            body_text(&normalize_body(&parse_body(&recurrence(name, seed, op)).unwrap()).unwrap())
                .unwrap()
        };
        let normal = spelled("walk", "zero", "add");
        assert!(normal.contains("-> v2 seed s_"), "{normal}");
        // Its cells stand in the order of their content: the one each step folds over is the first.
        assert!(normal.contains("= recur(p0 - 1, a0, p2)"), "{normal}");
        // The spellings of the recurrence and its seed decide nothing, and the form reads back as itself.
        assert_eq!(normal, spelled("other", "first", "add"));
        let again = body_text(&normalize_body(&parse_body(&normal).unwrap()).unwrap()).unwrap();
        assert_eq!(normal, again);
        // Another step is another recurrence.
        let name = |text: &str| {
            text.lines()
                .find(|line| line.contains(" seed "))
                .unwrap()
                .to_string()
        };
        assert_ne!(name(&normal), name(&spelled("walk", "zero", "max")));
        // Another seed is another recurrence.
        let seeded = recurrence("walk", "zero", "add")
            .replace("c = load start[q, r]", "c = 0.5")
            .replace("seed zero[start]", "seed zero[]");
        let seeded = body_text(
            &normalize_body(&parse_body(&seeded.replace("[W, U, start]", "[W, U]")).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert_ne!(name(&normal), name(&seeded));
    }

    /// Two recurrences of one step over `[W, U]`, one seeded from `W` and one from `U`: the seed's buffers are part
    /// of the name, so they stay two, each with its own seed.
    #[test]
    fn a_recurrence_seeded_from_another_buffer_is_another_recurrence() {
        let text = "sub sw(q in 0..8) -> c:
  c = load W[0, q, 0]
sub su(q in 0..8) -> c:
  c = load U[0, q, 0]
sub walk_w(t in 0..4, i in 0..8) -> v seed sw[W]:
  x = recur(t - 1, i)
  w = load W[t, i, 0]
  u = load U[t, i, 0]
  y = x * w
  v = y + u
sub walk_u(t in 0..4, i in 0..8) -> v seed su[U]:
  x = recur(t - 1, i)
  w = load W[t, i, 0]
  u = load U[t, i, 0]
  y = x * w
  v = y + u
for a0 in 0..4:
  for a1 in 0..8:
    p = call walk_w[W, U](a0, a1)
    q = call walk_u[W, U](a0, a1)
    d = p - q
    out[a0, a1] = d";
        let normal = normalize_body(&parse_body(text).unwrap()).unwrap();
        let mut seeds = Vec::new();
        normal.walk(&mut |here| {
            if let Statement::Call(call) = &**here.stmt() {
                seeds.push(call.target.seed.as_ref().unwrap().buffers.to_vec());
            }
        });
        seeds.sort();
        assert_eq!(
            seeds,
            [vec![Name::from("U")], vec![Name::from("W")]],
            "{}",
            body_text(&normal).unwrap()
        );
        let spelled = body_text(&normal).unwrap();
        assert_eq!(
            spelled,
            body_text(&normalize_body(&parse_body(&spelled).unwrap()).unwrap()).unwrap()
        );
    }

    /// Two recurrences that differ only in their names, called at the same arguments, are one recurrence and one
    /// call: a recurrence is named by its content.
    #[test]
    fn twin_recurrences_are_one_call() {
        let text = "sub sw(q in 0..8) -> c:
  c = load W[0, q, 0]
sub first(t in 0..4, i in 0..8) -> v seed sw[W]:
  x = recur(t - 1, i)
  w = load W[t, i, 0]
  v = x * w
sub second(s in 0..4, r in 0..8) -> h seed sw[W]:
  g = recur(s - 1, r)
  f = load W[s, r, 0]
  h = g * f
for a0 in 0..4:
  for a1 in 0..8:
    p = call first[W](a0, a1)
    q = call second[W](a0, a1)
    d = p + q
    out[a0, a1] = d";
        let normal = body_text(&normalize_body(&parse_body(text).unwrap()).unwrap()).unwrap();
        assert_eq!(normal.matches(" = call ").count(), 1, "{normal}");
        assert_eq!(
            normal.matches("\nsub ").count() + usize::from(normal.starts_with("sub ")),
            2,
            "{normal}"
        );
    }

    /// A recurrence stays in a stored kernel: the identity of a body calling it does not move with the names of the
    /// buffers it reads, even where the order its body's statements sort into would.
    #[test]
    fn a_recurrence_keeps_its_identity_under_any_spelling_of_its_buffers() {
        let text = "sub z(q in 0..4, r in 0..4) -> c:
  let f32 c = 0.0
sub walk(t in 0..2, i in 0..4, j in 0..4) -> v seed z[]:
  for k in 0..2:
    x = load A[0, 2 * t + k, i]
    y = load B[0, 2 * t + k, j]
    m = x * y
    acc <- add(acc, m) over k
  old = recur(t - 1, i, j)
  v = acc + old
for a0 in 0..2:
  for a1 in 0..4:
    for a2 in 0..4:
      v0 = call walk[A, B](a0, a1, a2)
      out[a0, a1, a2] = v0";
        let key = |a: &str, b: &str| {
            let spelled = text
                .replace("A[", &format!("{a}["))
                .replace("B[", &format!("{b}["))
                .replace("[A, B]", &format!("[{a}, {b}]"));
            crate::identity::canonicalize_identity(&parse_body(&spelled).unwrap(), false, None)
                .unwrap()
                .key
        };
        assert_eq!(key("k", "v"), key("v", "k"));
    }

    #[test]
    fn a_recurrence_reads_its_seed_where_no_earlier_step_defined_the_cell() {
        // Row `t + 2` is defined at step `t` from the rows above it: a read of that row a step back is the seed.
        let text = "sub z(q in 0..8, r in 0..8) -> c:
  c = load start[q, r]
sub walk(t in 0..5, i in 0..8, j in 0..8) -> v seed z[start]:
  for k in 0..t + 2 of 8:
    c = recur(t - 1, t + 2, k)
    x = recur(t - 1, k, j)
    p = c * x
    acc <- add(acc, p) over k
  own = recur(t - 1, t + 2, j)
  new = acc + own
  old = recur(t - 1, i, j)
  v = select:
    new when t + 2 == i && j < t + 2
    old when true
for a0 in 0..5:
  for a1 in 0..8:
    for a2 in 0..8:
      v0 = call walk[start](a0, a1, a2)
      out[a1, a2] = v0";
        // The seed's value is written out where the step reads it, like every call: here a load of its buffer.
        let seen = body_text(&normalize_body(&parse_body(text).unwrap()).unwrap()).unwrap();
        assert_eq!(seen.matches("load start[p0 + 2, ").count(), 2, "{seen}");
        // The rows above may have been defined, and the cell a step keeps is any cell: both stay reads a step back.
        assert_eq!(seen.matches("recur(").count(), 2, "{seen}");
    }

    #[test]
    fn stores_of_different_rank_order_the_free_loops_they_agree_on() {
        // Both stores carry `i` ahead of `j`, at different depths from the right: the loop over `i` is outermost
        // however the body was spelled, and whatever it computes.
        let spelled = |outer: &str, inner: &str, extents: (i64, i64)| {
            format!(
                "for {outer} in 0..{}:
  for {inner} in 0..{}:
    x = load a[i, j]
    y = exp(x)
    row[i, j] = y
    for k in 0..3:
      z = load b[i, j, k]
      cube[i, j, k] = z",
                extents.0, extents.1
            )
        };
        let rows_first = normalize_body(&parse_body(&spelled("i", "j", (4, 32))).unwrap()).unwrap();
        let columns_first =
            normalize_body(&parse_body(&spelled("j", "i", (32, 4))).unwrap()).unwrap();
        let text = body_text(&rows_first).unwrap();
        assert!(
            text.starts_with("for a0 in 0..4:\n  for a1 in 0..32:"),
            "{text}"
        );
        assert_eq!(text, body_text(&columns_first).unwrap());
    }

    #[test]
    fn a_normal_form_is_freed_with_its_body() {
        let body = parse_body("x = load X[a]\nO[a] = x").unwrap();
        let normal = normalize_body(&body).unwrap();
        assert!(
            normalize_body(&normal).unwrap().ptr_eq(&normal),
            "the normal form is final"
        );
        let weak = Arc::downgrade(&normal.0);
        drop(normal);
        drop(body);
        crate::memo::clear_all();
        assert!(weak.upgrade().is_none(), "a body holds no Arc to itself");
    }

    fn normal(text: &str) -> String {
        let body = parse_body(text).unwrap();
        let normal = normalize_body(&body).unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(
            normalize_uncached(&normal).unwrap(),
            normal,
            "the normal form is final"
        );
        body_text(&normal).unwrap()
    }

    #[test]
    fn a_body_normalizes_and_settles() {
        let text = normal(
            "for i in 0..4:\n  for k in 0..8:\n    x = load a[i, k]\n    y = exp(x)\n    s <- add(s, y) over k\n  out[i] = s",
        );
        assert!(
            text.contains("v0 = exp(in0)\n") && text.contains("acc0 <- add(acc0, v0) over a1"),
            "{text}"
        );
        let folded = normal(
            "for i in 0..4:\n  x = load a[i]\n  let c = 2.0\n  y = multiply(x, c)\n  z = add(y, x)\n  out[i] = z",
        );
        assert!(folded.contains("v0 = 3.0 * in0"), "{folded}");
    }

    #[test]
    fn renamed_bodies_share_an_identity() {
        let a = parse_body("for i in 0..4:\n  x = load p[i]\n  y = exp(x)\n  out[i] = y").unwrap();
        let b = parse_body("for j in 0..4:\n  q = load r[j]\n  w = exp(q)\n  res[j] = w").unwrap();
        let ia = crate::identity::canonicalize_identity(&a, false, None).unwrap();
        let ib = crate::identity::canonicalize_identity(&b, false, None).unwrap();
        assert_eq!(ia.key, ib.key);
        assert_eq!(ia.arguments, vec![Name::from("p"), Name::from("out")]);
        let c = parse_body("for j in 0..4:\n  q = load r[j]\n  w = log(q)\n  res[j] = w").unwrap();
        assert_ne!(
            crate::identity::canonicalize_identity(&c, false, None)
                .unwrap()
                .key,
            ia.key
        );
    }

    #[test]
    fn atomic_partition_axis_order_converges_independently_of_affine_spelling() {
        // An axis absent from an atomic output must not trade places with a scaled output axis every round.
        let mut forms: HashSet<String> = HashSet::new();
        for (row, part) in [("row", "part"), ("z", "a")] {
            for reverse_loops in [false, true] {
                for reverse_sum in [false, true] {
                    let terms = [format!("{row} * 256"), format!("{part} * 64")];
                    let index = if reverse_sum {
                        format!("{} + {}", terms[1], terms[0])
                    } else {
                        format!("{} + {}", terms[0], terms[1])
                    };
                    let mut spelled = format!("x = load X[{index}]\nO[{row} * 2] += x");
                    let wrapping = if reverse_loops {
                        [row, part]
                    } else {
                        [part, row]
                    };
                    for name in wrapping {
                        spelled = format!("for {name} in 0..2:\n{}", testing::indented(&spelled));
                    }
                    let given = parse_body(&spelled).unwrap();
                    let mut prepared = rename_ssa_sequential(&given);
                    // A bounded number of rounds before the fixed-point driver: the regression used to cycle.
                    for _ in 0..4 {
                        prepared = prepare_body(&prepared).unwrap();
                    }
                    assert_eq!(prepare_body(&prepared).unwrap(), prepared);
                    let normalized = normalize_body(&given).unwrap();
                    let reread = parse_body(&body_text(&normalized).unwrap()).unwrap();
                    assert_eq!(normalize_body(&reread).unwrap(), normalized);
                    forms.insert(body_text(&normalized).unwrap());
                }
            }
        }
        assert_eq!(forms.len(), 1);
    }

    #[test]
    fn normal_form_is_a_fixed_point_when_the_order_breaks_a_tie_by_spelling() {
        // Two loop-invariant values of one shape tie in the canonical order, which breaks the tie by their
        // spelling: the spelling reads nothing the order decides, so normalizing the normal form changes nothing.
        let once = normalize_uncached(&testing::body(
            "
      for a0 in 0..48:
        for a2 in 0..512:
          v36 = multiply(v35, v3)
          v37 = pad(v36)
          reshape_9[0, a0, a2 / 64, a2 % 64] = v37
          for a7 in 0..128:
            v146 = pad(v145)
            reshape_5[0, a0, a2 / 64, a2 % 64, a7] = v146
            ",
        ))
        .unwrap();
        let again = normalize_uncached(&once).unwrap();
        assert_eq!(body_text(&again).unwrap(), body_text(&once).unwrap());
        assert_eq!(again, once);
    }

    /// `v * (exp(s - s) / exp(s - s))`, which is `v`.
    fn one_key_softmax() -> Body {
        testing::body(
            "
      for i in 0..8:
        v = load x[i]
        s = load y[i]
        z = subtract(s, s)
        u = exp(z)
        w = divide(u, u)
        o = multiply(v, w)
        O[i] = o
            ",
        )
    }

    /// Two reads of one index make a predicate constant, the select it decided a copy, and its reader invariant.
    fn equal_gather_index() -> Body {
        testing::body(
            "
      x = load x[0]
      for i in 0..4:
        a = load indices[i]
        b = load indices[i]
        s = select:
          x when a - b < 1
          a when 1
        v = exp(s)
        out[i] = v
            ",
        )
    }

    #[test]
    fn the_operand_order_of_a_normal_form_is_final() {
        // A gate/up pair: the order ranks a product's operands through the numbering of the body it permuted, and a
        // rank lost there flipped the operands on every second normalization.
        let normal = normalize_uncached(&testing::body(
            "
      let f32 v0 = 1.0
      for a0 in 0..128:
        for a1 in 0..512:
          for a2 in 0..512:
            in0 = load wg[a1, a2]
            in1 = load wu[a1, a2]
            in2 = load x[a0, a2]
            f32 v1 = multiply(in0, in2)
            acc0 <- add(acc0, v1) over a2
            f32 v2 = multiply(in1, in2)
            acc1 <- add(acc1, v2) over a2
          f16 v3 = copy(acc1)
          f16 v4 = copy(acc0)
          f32 v5 = copy(v4)
          v6 = negative(v5)
          v7 = exp(v6)
          v8 = add(v7, v0)
          f16 v9 = divide(v5, v8)
          v10 = multiply(v3, v9)
          o[a0, a1] = v10
            ",
        ))
        .unwrap();
        let again = normalize_uncached(&normal).unwrap();
        assert_eq!(body_text(&again).unwrap(), body_text(&normal).unwrap());
    }

    #[test]
    fn a_difference_of_two_reads_of_one_buffer_settles() {
        // The order spells this difference `a - b` or `-b + a` by the ranks of its two loads. A numbering that told
        // the two spellings apart gave the buffers other roles each round, and the loads swapped places for ever.
        normal(
            "in0 = load cumsum[0, _s0, 0, _s1]
in1 = load cumsum[0, _s0, 0, _s2]
v0 = in0 - in1
in2 = load masked_fill_c2[0]
in3 = load ones_scalar[0]
in4 = load triu_zero[0]
v1 = select:
  in3 when _s1 + 1 <= _s2
  in4 when true
v2 = where(v1, in2, v0)
v3 = exp(v2)",
        );
    }

    fn symbolic_axis(name: &str, extent: &str) -> std::sync::Arc<Axis> {
        Axis::new(
            name,
            Dim::new(parse_expression(extent).unwrap(), None),
            None,
        )
    }

    /// `((a0 * stride + a2) // stride) % seq_len`: the delinearized sequence coordinate a collapsed reshape composed
    /// with a matmul read carries.
    fn flat_seq_coord(stride: i64) -> Expression {
        parse_expression(&format!("((a0 * {stride} + a2) // {stride}) % seq_len")).unwrap()
    }

    /// The context the loop simplifier builds: `a0` over the symbolic `seq_len`, `a2` over the static `stride`.
    fn loop_ctx(stride: i64) -> SimplifyCtx {
        let ctx = extend_simplify_ctx(&SimplifyCtx::empty(), &symbolic_axis("a0", "seq_len"));
        extend_simplify_ctx(&ctx, &Axis::new("a2", Dim::static_(stride), None))
    }

    #[test]
    fn a_bare_var_modulo_its_symbolic_extent_folds() {
        let ctx = extend_simplify_ctx(&SimplifyCtx::empty(), &symbolic_axis("a0", "seq_len"));
        assert_eq!(
            parse_expression("a0 % seq_len")
                .unwrap()
                .simplify(&ctx)
                .unwrap(),
            Expression::var("a0")
        );
    }

    #[test]
    fn a_collapsed_seq_coordinate_folds_to_its_row() {
        for stride in [1024, 2048] {
            let folded = flat_seq_coord(stride).simplify(&loop_ctx(stride)).unwrap();
            assert_eq!(
                folded,
                Expression::var("a0"),
                "stride={stride}: got {}",
                folded.text()
            );
        }
        // The fold is a strength reduction, not a change of value.
        let original = flat_seq_coord(2048);
        let folded = original.simplify(&loop_ctx(2048)).unwrap();
        for seq_len in [7, 64, 512] {
            for a0 in 0..seq_len {
                for a2 in [0, 1, 1024, 2047] {
                    let env = [("a0", a0), ("a2", a2), ("seq_len", seq_len)];
                    assert_eq!(eval_int(&original, &env), a0);
                    assert_eq!(eval_int(&folded, &env), a0);
                }
            }
        }
    }

    #[test]
    fn a_modulo_without_a_bound_or_with_another_divisor_stays() {
        let e = parse_expression("b % seq_len").unwrap();
        let ranged = SimplifyCtx::empty().extend("b", Interval::new(0, 1 << 30), None);
        assert_eq!(e.simplify(&ranged).unwrap(), e);
        let ctx = extend_simplify_ctx(&SimplifyCtx::empty(), &symbolic_axis("a0", "seq_len"));
        let other = parse_expression("a0 % other").unwrap();
        assert_eq!(other.simplify(&ctx).unwrap(), other);
    }

    #[test]
    fn a_symbolic_axis_registers_its_sign_and_its_bound() {
        let ctx = extend_simplify_ctx(&SimplifyCtx::empty(), &symbolic_axis("a0", "seq_len"));
        assert_eq!(ctx.ranges[&Name::from("a0")].lo, 0);
        assert_eq!(ctx.bounds[&Name::from("a0")], Expression::var("seq_len"));
        let static_ctx = extend_simplify_ctx(
            &SimplifyCtx::empty(),
            &Axis::new("a", Dim::static_(32), None),
        );
        assert_eq!(static_ctx.ranges[&Name::from("a")], Interval::new(0, 31));
        assert_eq!(
            parse_expression("a % 32")
                .unwrap()
                .simplify(&static_ctx)
                .unwrap(),
            Expression::var("a")
        );
    }

    /// Two loads of one cell spelled with different digits of one index are one load in the normal form.
    #[test]
    fn two_digit_spellings_of_one_index_load_once() {
        for (a, b) in [
            ("2 * (i / 4) + (i / 2) % 2", "i / 2"),
            ("(i % 8) / 2", "(i / 2) % 4"),
            ("(i % 16) % 8", "i % 8"),
            ("2 * ((i / 2) % 4) + i % 2", "i % 8"),
            ("i - i % 8", "8 * (i / 8)"),
            ("i + j - i % 8", "8 * (i / 8) + j"),
            ("minimum(i, 63)", "i"),
        ] {
            let normal = normalize_uncached(&parse_body(&format!(
                "for i in 0..64:\n  for j in 0..8:\n    a = load X[{a}]\n    b = load X[{b}]\n    \
                 c = add(a, b)\n    O[i, j] = c"
            ))
            .unwrap())
            .unwrap();
            let listing = body_text(&normal).unwrap();
            assert_eq!(
                listing.matches("load X").count(),
                1,
                "{a} and {b}:\n{listing}"
            );
        }
    }

    #[test]
    fn a_scaled_term_quotient_folds_through_a_larger_divisor() {
        // `(h*128 + c) / 1024` with `c < 128` is `h / 8`: the collapsed GQA-group index of a decode sweep.
        let ctx = extend_simplify_ctx(
            &extend_simplify_ctx(
                &SimplifyCtx::empty(),
                &Axis::new("h", Dim::static_(64), None),
            ),
            &Axis::new("c", Dim::static_(128), None),
        );
        let quotient = parse_expression("(h * 128 + c) / 1024")
            .unwrap()
            .simplify(&ctx)
            .unwrap();
        assert_eq!(quotient, parse_expression("h / 8").unwrap());
        let remainder = parse_expression("(h * 128 + c) % 1024")
            .unwrap()
            .simplify(&ctx)
            .unwrap();
        assert_eq!(remainder, parse_expression("h % 8 * 128 + c").unwrap());
    }

    #[test]
    fn no_step_changes_a_prepared_body_the_split_leaves_alone() {
        // The driver runs the steps again only after the split changed the body, so a prepared body the split leaves
        // alone has to be one every step leaves alone.
        for given in [one_key_softmax(), equal_gather_index()] {
            let mut prepared = rename_ssa_sequential(&given);
            let mut settled = false;
            for _ in 0..8 {
                prepared = prepare_body(&prepared).unwrap();
                let split = one_region_per_sum(&fold_trivial_selects(&prepared));
                if split == prepared {
                    settled = true;
                    break;
                }
                prepared = split;
            }
            assert!(settled, "the split did not settle");
            assert_eq!(prepare_body(&prepared).unwrap(), prepared);
        }
    }

    #[test]
    fn a_reduction_only_another_bindings_readers_kept_alive_is_dropped() {
        // A cut can splice one cone twice under the same names: a statistic, then a contraction that reads it,
        // twice. Placement keeps the first statistic for both readers and the merge folds the second into a
        // contraction, where nothing reads it. It shares the first one's name, and the unread-value drop reads by
        // name, so only the names the order gives tell the two apart: the normal form holds one statistic, and
        // normalization leaves it alone.
        let cone = |weights: &str, out: &str| {
            format!(
                "
      for k in 0..4:
        x = load X[i, k]
        sq = multiply(x, x)
        s <- add(s, sq)
      r = rsqrt(s)
      for m in 0..4:
        y = load X[i, m]
        scaled = multiply(y, r)
        w_{out} = load {weights}[m, j]
        p_{out} = multiply(w_{out}, scaled)
        {out} <- add({out}, p_{out})"
            )
        };
        let writes = "
      O1[i, j] = o1
      O2[i, j] = o2";
        let given = testing::body(&format!(
            "for i in 0..8:\n  for j in 0..3:{}{}{writes}",
            cone("W1", "o1"),
            cone("W2", "o2")
        ));
        let written = written_out(&given).unwrap();
        assert_eq!(
            written.accums().len(),
            3,
            "{}",
            body_text(&written).unwrap()
        );
        assert_eq!(operations_uncached(&written).unwrap(), written);
    }
}

/// What the tests of the steps share: a body from its text, texts back, and the fields they assert on.
#[cfg(test)]
mod order_once {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use super::testing::{body, text};
    use super::{normalize_body, normalize_uncached, spent};
    use crate::identity::canonicalize_identity;

    /// Prototype measurement: the stored kernels of `EMMY_KERNEL_TEXTS` in normal form, written to `EMMY_FORMS_OUT`
    /// with their identities, and how often and how long the operations were formed and ordered.
    #[test]
    #[ignore]
    fn the_stored_kernels_formed() {
        let folder = std::env::var("EMMY_KERNEL_TEXTS").unwrap();
        let out = std::env::var("EMMY_FORMS_OUT").unwrap();
        std::fs::create_dir_all(&out).unwrap();
        let mut files: Vec<_> = (std::fs::read_dir(folder).unwrap())
            .map(|entry| entry.unwrap().path())
            .collect();
        files.sort();
        let (next, forms) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
        let begun = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some(file) = files.get(at) else { break };
                        let given = body(&std::fs::read_to_string(file).unwrap());
                        let started = Instant::now();
                        let normal = normalize_body(&given).unwrap();
                        let seconds = started.elapsed().as_secs_f64();
                        let identity = canonicalize_identity(&normal, false, None).unwrap().key;
                        let name = file.file_name().unwrap().to_str().unwrap().to_string();
                        forms.lock().unwrap().push((name, normal, identity, seconds));
                    }
                });
            }
        });
        let read = |held: &std::sync::atomic::AtomicU64| held.load(spent::RELAXED);
        let seconds = |held: &std::sync::atomic::AtomicU64| read(held) as f64 / 1e9;
        let forms = forms.into_inner().unwrap();
        println!(
            "FORMED {} kernels: wall {:.0} s, cpu {:.0} s | operations formed {} times in {} rounds, {:.0} s | ordered {} times, {:.0} s",
            forms.len(),
            begun.elapsed().as_secs_f64(),
            forms.iter().map(|form| form.3).sum::<f64>(),
            read(&spent::FORMS),
            read(&spent::ROUNDS),
            seconds(&spent::FORM_NANOS),
            read(&spent::ORDERS),
            seconds(&spent::ORDER_NANOS),
        );
        let mut ids = String::new();
        for (name, normal, identity, _) in &forms {
            std::fs::write(format!("{out}/{name}"), text(normal)).unwrap();
            ids += &format!("{name} {identity}\n");
        }
        std::fs::write(format!("{out}.ids"), ids).unwrap();
        let (next, moved) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some((name, normal, identity, _)) = forms.get(at) else { break };
                        let again = normalize_uncached(&body(&text(normal))).unwrap();
                        if again != *normal {
                            let other = canonicalize_identity(&again, false, None).unwrap().key;
                            moved.lock().unwrap().push((name.clone(), other == *identity));
                        }
                    }
                });
            }
        });
        let moved = moved.into_inner().unwrap();
        let alike = moved.iter().filter(|(_, alike)| *alike).count();
        println!("NOT FINAL {}: one identity {alike}, two identities {}", moved.len(), moved.len() - alike);
        println!("{moved:?}");
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::sync::Arc;

    use crate::Name;
    use crate::body::Body;
    use crate::statement::Statement;
    use crate::text::{body_text, parse_body, statement_text};

    pub(crate) fn body(text: &str) -> Body {
        parse_body(text).unwrap_or_else(|err| panic!("{err}\n{text}"))
    }

    pub(crate) fn text(body: &Body) -> String {
        body_text(body).unwrap()
    }

    pub(crate) fn stmt_text(stmt: &Arc<Statement>) -> String {
        statement_text(stmt).unwrap()
    }

    pub(crate) fn statement_types(body: &Body) -> Vec<&'static str> {
        body.stmts().iter().map(|stmt| stmt.ty().name()).collect()
    }

    /// Every order of `items`.
    pub(crate) fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
        if items.is_empty() {
            return vec![Vec::new()];
        }
        (0..items.len())
            .flat_map(|index| {
                let mut rest = items.to_vec();
                let first = rest.remove(index);
                permutations(&rest).into_iter().map(move |mut tail| {
                    tail.insert(0, first.clone());
                    tail
                })
            })
            .collect()
    }

    /// `e` evaluated over integer bindings.
    pub(crate) fn eval_int(e: &crate::expr::Expression, env: &[(&str, i64)]) -> i64 {
        let env: std::collections::HashMap<Name, crate::expr::Num> = env
            .iter()
            .map(|(name, value)| (Name::from(*name), crate::expr::Num::Int(*value)))
            .collect();
        e.eval(&env).unwrap().as_int().unwrap()
    }

    /// The body a loop holds, or a branch's taken arm.
    pub(crate) fn inner(stmt: &Statement) -> Body {
        match stmt.nested().as_slice() {
            [first, ..] => first.clone(),
            [] => panic!("not a statement over a body: {}", stmt.ty()),
        }
    }

    pub(crate) fn axis(stmt: &Statement) -> &str {
        match stmt {
            Statement::Loop(l) => &l.axis.name,
            _ => panic!("not a loop: {}", stmt.ty()),
        }
    }

    /// The axes of the top-level loops, in order.
    pub(crate) fn loop_axes(body: &Body) -> Vec<String> {
        body.stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Loop(_)))
            .map(|stmt| axis(stmt).to_string())
            .collect()
    }

    /// The names the top-level accumulations update, in order.
    pub(crate) fn accum_names(body: &Body) -> Vec<String> {
        body.stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Accum(a) => Some(a.name.to_string()),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn strs(names: &[Name]) -> Vec<&str> {
        names.iter().map(|name| &**name).collect()
    }

    /// `text` one level further in.
    pub(crate) fn indented(text: &str) -> String {
        text.lines()
            .map(|line| format!("{}{line}", crate::text::INDENT))
            .collect::<Vec<_>>()
            .join("\n")
    }
}
