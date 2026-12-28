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

use std::collections::HashSet;
use std::hash::Hash;
use std::sync::Arc;

use crate::axis::{Axis, SYMBOLIC_AXIS_HI};
use crate::body::Body;
use crate::dtype::DType;
use crate::expr::{Expression, Interval, SimplifyCtx};
use crate::memo::Forms;
use crate::numbering::{Chains, congruent_states, spelled_key, value_numbers};
use crate::order::{stores_ahead_of_loads, topological_sort};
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
pub(crate) static RENAMED_FORMS: Forms = Forms::new(false);
pub(crate) static WRITTEN_FORMS: Forms = Forms::new(false);
pub static OPTIMIZED_FORMS: Forms = Forms::new(false);

/// Forget every value read for the rule for what is a subroutine ([`outline::readings`]).
pub(crate) fn clear_readings() {
    outline::readings().clear();
    siblings::nest_keys().clear();
}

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
/// the kernel that stores a subroutine, built to name it, takes it. It writes no loop in its digits: that is the
/// last step of the second layer ([`normalize_uncached`]), so a kernel's identity is read off its normal form,
/// written out again.
pub(crate) fn operations(body: &Body) -> Result<Body> {
    OPERATION_FORMS.of(body, operations_uncached)
}

/// `body` with every subroutine computed where it is read: a chain of subroutines that are one step taken again and
/// again rolled into one recurrence ([`roll_chains`]), then each call expanded ([`expand_calls`]) and the normal form
/// of the operations taken, with no subroutine made. It is what makes the expanded bodies one kernel: one of every
/// equal value is kept, and sibling reductions that walk one range become one loop. A recurrence's call stays, since
/// its steps are a loop. Forming a recurrence can leave a call of its seed where no earlier step defined the cell,
/// which is expanded like any other.
pub fn written_out(body: &Body) -> Result<Body> {
    WRITTEN_FORMS.of(body, |body| expanded(&roll_chains(body)?))
}

/// `body` with each call expanded and the normal form of the operations taken, as long as there is a call to expand:
/// [`written_out`] after its roll.
fn expanded(body: &Body) -> Result<Body> {
    // The calls are expanded ahead of the normal form: a subroutine that is written out is never named.
    let first = operations(&expand_calls(body)?)?;
    until_final(first, "the writing out of a body's calls", |out| {
        let next = expand_calls(out)?;
        match next.ptr_eq(out) {
            true => Ok(None),
            false => operations(&next).map(Some),
        }
    })
}

/// `body`, a kernel in normal form, with the values of its steps computed where they are read
/// ([`expand_step_values`]) and what its stores write computed where it is stored ([`stored_values_in_place`]): its other
/// subroutines stay, and its recurrences read themselves and one another by `Recur` and by calls alone. The cut
/// reads a kernel so: a value of a step is no seam of it, and neither is the value a store writes, which stands
/// under the loops of the kernel with the work it calls.
pub fn steps_written_out(body: &Body) -> Result<Body> {
    let expanded = expand_stored_values(&expand_step_values(body)?)?;
    if expanded.ptr_eq(body) {
        return Ok(body.clone());
    }
    operations(&expanded)
}

/// `body`, a kernel in normal form, with what each store writes computed where it is stored
/// ([`expand_stored_values`]). The subroutine of a stored value is the last thing the normal form makes, around
/// calls of the kernel's own repeated work. A reader that works on the statements of a kernel, as the join of a
/// region does, takes the kernel a layer earlier, without it.
pub fn stored_values_in_place(body: &Body) -> Result<Body> {
    let expanded = expand_stored_values(body)?;
    if expanded.ptr_eq(body) {
        return Ok(body.clone());
    }
    operations(&expanded)
}

/// The optimizing half of the normal form: every exact simplification and every value computed once at the
/// shallowest scope that can hold it, with the statement order and the names as they stand wherever nothing moved, and
/// the loops a thread walks alike that neither waits on joined ([`join_loops_of_one_walk`]).
/// It is what a body no identity reads takes (a Kernel IR body): [`normalize_body`] is this and then the canonical
/// order and names.
pub fn optimize_body(body: &Body) -> Result<Body> {
    OPTIMIZED_FORMS.of(body, optimize_uncached)
}

/// The optimized form, computed afresh.
fn optimize_uncached(body: &Body) -> Result<Body> {
    let first = distinct_names(&topological_sort(body)?);
    until_final(first, "the optimized form", |stmts| {
        let folded = fold_conditions(&prepared(stmts, false)?);
        let joined = siblings::join_loops_of_one_walk(&folded)?;
        let next = one_operation_per_definition(&joined, &HashSet::new());
        Ok((next != *stmts).then_some(next))
    })
}

/// The normal form, computed afresh: the body written out, the rule for what is a subroutine read off it, and the
/// operations of the body the rule leaves in normal form.
///
/// The roll reads the values a body names, and a body may be given with its repeated work named nowhere. A chain among
/// the statements is one no subroutine names, and is rolled first, ahead of the rule. Then a chain among the values
/// the rule names is rolled, and the copies among them are folded: copies one sum reads are one reduction, and a choice
/// among copies by a coordinate is the copy at that coordinate. The rule reads the kernel again after each. A round takes
/// the states of a chain out of the body, and a chain that starts from a state of another is there once that one is
/// rolled.
///
/// This is no part of [`written_out`]: a reader that has put the states of a kernel in buffers takes that form of what
/// it built, and is given no recurrence the kernel does not have.
fn normalize_uncached(body: &Body) -> Result<Body> {
    let mut ruled = body.clone();
    let written = until_final(written_out(body)?, "the roll of repeated work", |written| {
        // The parts of a sum that are one reduction are it ahead of the rule, which would put a sum a loop repeats in a
        // subroutine, where no term is read.
        let whole = sums::sums_in_parts(written)?;
        if !whole.ptr_eq(written) {
            return written_out(&whole).map(Some);
        }
        // The kernel's own loops are written out, each nest as one loop, ahead of the rule: it reads a quotient of
        // a coordinate as its digit wherever it stands, so it finds the same subroutines in the nests and in the one
        // loop, and reads the kernel once, as it will stand.
        let one = digits::nests_as_one_loop(written, &SimplifyCtx::empty())?;
        if one != *written {
            return written_out(&one).map(Some);
        }
        // A chain among the statements is rolled ahead of the rule. The rule makes each state of it a subroutine,
        // and the roll of those takes the run where two steps stand alike, which leaves out a first step from the
        // neutral value.
        if let Some(rolled) = repeated::chain_among_the_statements(written)? {
            return written_out(&rolled).map(Some);
        }
        ruled = repeated_work(written)?;
        let rolled = roll_chains(&ruled)?;
        if !rolled.ptr_eq(&ruled) {
            return written_out(&rolled).map(Some);
        }
        let folded = copies::copies_folded(&ruled);
        if !folded.ptr_eq(&ruled) {
            return written_out(&folded).map(Some);
        }
        // A reduction the rule named can leave the loops it shared a free nest, which is one loop like any other. A
        // loop that is one already was written so ahead of the rule, and is not read again here: two stores that walk
        // its digits in two orders would turn it round each time.
        if digits::holds_a_free_nest(&ruled) {
            let one = digits::nests_as_one_loop(&ruled, &SimplifyCtx::empty())?;
            if one != ruled {
                return written_out(&one).map(Some);
            }
        }
        // PROTOTYPE: and last, a loop is cut where a choice in an index of its body turns. What its values hold has
        // been rolled by now, so a walk or the copies of a sum are cut by the loop they leave.
        let parted = regions::by_region(written)?;
        match parted.ptr_eq(written) {
            true => Ok(None),
            false => written_out(&parted).map(Some),
        }
    })?;
    if ruled.ptr_eq(&written) {
        return Ok(written);
    }
    let normal = operations(&ruled)?;
    // Parts of a loop can be alike only once what they compute is named, and are one loop then. The kernel is read
    // again as it is with them joined: each time it holds fewer stores.
    match normal.writes().len() < ruled.writes().len() {
        true => normalize_uncached(&normal),
        false => Ok(normal),
    }
}

/// [`operations`], computed afresh.
fn operations_uncached(body: &Body) -> Result<Body> {
    // A call is one value of the body, and what it calls is canonical before the body is ordered: the order and the
    // digests read a subroutine by what its canonical body computes.
    // A recurrence stands over the cells its reads leave, ahead of the canonical form of what the body calls.
    let body = &cells::cells_by_their_reads(&sums_at_one_type(body))?;
    let body = &cells::cells_read_together(body)?;
    let body = &canonical_calls(body)?;
    // Motion can put two lexical bindings of one name in one scope; the order keeps their lexical reading and the
    // sequential names tell them apart.
    let first = rename_ssa_sequential(&stores_ahead_of_loads(&topological_sort(body)?)?);
    // Every step from here on reads the names the body has now, so the copies of one kernel that differ in the names
    // they were given are formed once.
    RENAMED_FORMS.of(&first, operations_of_renamed)
}

/// The normal form of the operations of `first`, which holds its statements in dependency order under sequential
/// names, its calls canonical.
fn operations_of_renamed(first: &Body) -> Result<Body> {
    // The split feeds the steps ahead of it, so the steps run again after a split that changed the body, until one
    // whole round leaves it alone. The order permutes and names, and ranks the operands inside a value by the places
    // it gave. It reads what each statement computes and no step ahead of it reads the order, so it is taken once, of
    // the body the rounds leave.
    let settled = until_final(
        first.clone(),
        "the normal form of the operations",
        |stmts| {
            let prepared = prepare_body(stmts)?;
            let split = one_region_per_sum(&signs_outwards(&prepared));
            if split != prepared {
                return Ok(Some(split));
            }
            Ok((prepared != *stmts).then_some(prepared))
        },
    )?;
    // The common parts of the sums are values, prepared and ordered like any other. The step is the inverse of the
    // writing through, so inside the rounds the two would undo each other; and it reads a body whose equal values
    // are one, in its one order.
    let mut ordered = canonical_order(&settled)?;
    let shared = definitions::common_parts(&ordered);
    if shared != ordered {
        ordered = canonical_order(&prepare_body(&shared)?)?;
    }
    Ok(drop_computed_types(&ordered))
}

/// The exact simplifications, then every value placed once; the three run until the first two leave a placed body
/// alone.
pub fn prepare_body(body: &Body) -> Result<Body> {
    prepared(body, true)
}

/// [`prepare_body`] with its canonical loop steps (size-one loops dropped, each fold naming its loop, free axes ordered,
/// sibling nests over the loops they share, a loop of reductions one of them) or without them. They are Loop IR's:
/// the four loops of four rows are one body. A kernel's loops are its schedule, and stay as their builder wrote them.
fn prepared(body: &Body, canonical_loops: bool) -> Result<Body> {
    let mut stmts = topological_sort(body)?;
    if canonical_loops {
        stmts = sums::one_value_over_a_loop(&state_types(&stmts))?;
        stmts = drop_size_one_free_axes(&stmts);
        stmts = drop_size_one_reduce_axes(&stmts);
        stmts = folds_that_name_their_loop(&stmts);
        stmts = axes::loops_walked_forwards(&stmts)?;
        stmts = axes::loops_from_their_first_trip(&stmts)?;
        stmts = free_loops_in_storage_order(&stmts)?;
        // The join asks what two nests read, and an index written the long way is another index to it: it reads
        // expressions the simplifier has read.
        stmts = siblings::nests_that_go_on(&simplify_body(&stmts)?)?;
    }
    let placed = |stmts: &Body, settled: bool| -> Result<Option<Body>> {
        let merged = if canonical_loops {
            siblings::nests_over_shared_loops(stmts)?
        } else {
            stmts.clone()
        };
        let read = fold_neutral_operands(&fold_literal_wheres(&inline_literals(&merged)));
        // A select is read as one list of branches and written back from it; a list of one branch is its value.
        let simplified =
            fold_trivial_selects(&simplify_body(&selects::selects_read_through(&read))?);
        // An index drops a test its readers imply, and then a reduction that folds nothing where a bound on its axis
        // fails runs over what the bound leaves.
        let simplified = match canonical_loops {
            // PROTOTYPE: after the guards, every loop's range is read.
            true => {
                let read = guards::implied_guards_dropped(&simplified)?;
                regions::ranges_read(&ranges::guards_as_ranges(&read)?)?
            }
            false => simplified,
        };
        let simplified =
            canonicalize_expressions(&drop_unread_values(&simplified), &[], canonical_loops)?;
        let simplified = match canonical_loops {
            true => {
                chains::chains_in_one_order(&canonical::whole_numbers_with_a_point(&simplified))?
            }
            false => simplified,
        };
        if settled && simplified == *stmts {
            return Ok(None);
        }
        let numbering = value_numbers(&simplified, &spelled_key, Chains::Flat);
        // Accumulators that fold one value are one: of each group one stays, and what read the others reads it.
        let groups = congruent_states(&simplified, &numbering);
        let placed_values = place_values_numbered(&simplified, &numbering)?;
        let next = merge_congruent_states(&placed_values, &groups);
        // A round that gives back what it was given has settled too, though a step of it took the body apart and
        // placement put it back (the reductions of one loop, each in a loop of its own until the merge).
        Ok((!settled || next != *stmts).then_some(next))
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

/// Everything reached from `from` through what `next` gives of each: `from` itself only where it is reached again.
fn reached_from<K: Copy + Eq + Hash, I: IntoIterator<Item = K>>(
    from: K,
    next: impl Fn(K) -> I,
) -> HashSet<K> {
    let (mut found, mut open) = (HashSet::new(), vec![from]);
    while let Some(at) = open.pop() {
        for held in next(at) {
            if found.insert(held) {
                open.push(held);
            }
        }
    }
    found
}

fn assign(name: &Name, value: Expression, dtype: Option<DType>) -> Arc<Statement> {
    Arc::new(Statement::Assign(Assign {
        name: *name,
        value,
        dtype,
    }))
}

mod arguments;
mod axes;
mod calls;
pub mod canonical;
#[cfg(test)]
mod cases;
mod cells;
mod chains;
mod congruent;
mod copies;
mod cover;
mod definitions;
mod digits;
mod fold;
mod guards;
mod levels;
mod names;
mod outline;
mod place;
mod ranges;
mod regions;
mod repeated;
mod roll;
mod seeds;
mod selects;
mod siblings;
mod simplify;
mod skeleton;
mod stores;
pub(crate) mod subroutines;
mod sums;

pub use axes::*;
pub use calls::{expand_calls, expand_step_values, expand_stored_values};
pub use canonical::*;
pub use congruent::*;
pub use definitions::*;
pub use digits::loops_in_their_digits;
pub use fold::*;
pub use levels::{loops_of_form, loops_of_stores};
pub use names::{names_of_values, subroutines_of_form};
pub(crate) use outline::summed;
pub use outline::{stored_subroutine, value_subroutine};
pub use place::*;
pub use repeated::reductions_outlined;
use repeated::repeated_work;
use roll::roll_chains;
pub use simplify::*;
pub use stores::{StoreNest, Stores, nests_of_stores};
pub(crate) use subroutines::canonical_calls;
pub use subroutines::{canonical_contents, canonical_subroutine, with_content, with_contents};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axis::Dim;
    use crate::expr::parse as parse_expression;
    use crate::text::{body_text, parse_body};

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
    /// is read at once, however long it is. A chain of products from a load is none.
    #[test]
    fn a_chain_of_literals_settles_at_any_length() {
        let zero = "let f32 s0 = 0.0";
        let loaded = "s0 = load Y[j]";
        let product = "f32 {o} = {s} * {x}";
        let row = "for c{k} in 0..3:\n    f32 w{k} = load W[{k}, c{k}]\n    f32 m{k} = w{k} * {s}\n    f32 a{k} <- add(a{k}, m{k}) over c{k}\n  f32 {o} = a{k} + 0.0";
        let formed = |start: &str, link: &str| {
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
            body_text(&normalize_body(&parse_body(&given).unwrap()).unwrap()).unwrap()
        };
        for (start, link) in [
            (zero, product),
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
            let seen = formed(start, link);
            // What is left is a number stored, or one link over the load: in a loop, or, where the value a store
            // writes reads a buffer, in the subroutine of that value and its call.
            assert!(seen.lines().count() <= 6, "{link}: {seen}");
            assert!(seen.matches("maximum(").count() <= 1, "{link}: {seen}");
            assert!(!seen.contains('X'), "{link}: {seen}");
        }
        assert!(formed(loaded, product).contains('X'));
    }

    /// A body no order of its statements serves is an error, and not a body in the order it was given.
    #[test]
    fn a_body_whose_statements_wait_on_each_other_is_refused() {
        // A scope whose bindings and reads wait on each other.
        let given = "w = add(y, z)\ny = load A[]\ny = negative(y)\nz = exp(y)\nO[] = w";
        assert!(operations(&parse_body(given).unwrap()).is_err());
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
            testing::afresh(&body_text(&normal).unwrap()),
            normal,
            "the normal form is final"
        );
        body_text(&normal).unwrap()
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
}

/// What the tests of the steps share: a body from its text, texts back, and the fields they assert on.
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

    /// The normal form of the body `given` spells, taken as a process that has normalized nothing takes it: from the
    /// text, every memo emptied first. A memo keeps each normal form under itself, so a form normalized again in the
    /// process that made it is answered by the memo, and a check that it is final passes with nothing normalized.
    /// Every check that a form is final reads it again through here.
    pub(crate) fn afresh(given: &str) -> Body {
        crate::memo::clear_all();
        super::normalize_body(&body(given)).unwrap_or_else(|err| panic!("{err}\n{given}"))
    }

    pub(crate) fn stmt_text(stmt: &Arc<Statement>) -> String {
        statement_text(stmt).unwrap()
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

    /// The body a loop holds, or a branch's taken arm.
    pub(crate) fn inner(stmt: &Statement) -> Body {
        match stmt.nested().as_slice() {
            [first, ..] => first.clone(),
            [] => panic!("not a statement over a body: {}", stmt.ty()),
        }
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
