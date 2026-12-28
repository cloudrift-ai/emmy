//! Dependency order for statement bodies: the constraints every sibling order must respect (a definition ahead of
//! its reads, a buffer's write ahead of the reads and writes that follow it, an accumulator's updates in sequence
//! where they do not commute, a barrier pinned relative to every sibling), and the stable dependency sort that runs
//! ahead of normalization.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::Name;
use crate::Result;
use crate::body::{Body, free_ssa, ordered_sibling_defs};
use crate::dtype::DType;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{Expression, Interval, SimplifyCtx, presburger};
use crate::statement::Statement;
use crate::types::type_under;

/// The buffers a statement reads and writes and the accumulators it updates, over its whole subtree.
fn resources(stmt: &Statement) -> (HashSet<Name>, HashSet<Name>, HashSet<Name>) {
    let nested = stmt.nested();
    let members: Vec<Arc<Statement>> = if nested.is_empty() {
        vec![Arc::new(stmt.clone())]
    } else {
        nested.iter().flat_map(|body| body.iter_stmts()).collect()
    };
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();
    let mut state = HashSet::new();
    for member in &members {
        reads.extend(member.external_reads());
        writes.extend(member.external_writes());
        if let Statement::Accum(a) = &**member {
            state.insert(a.name);
        }
    }
    if let Statement::Init(init) = stmt {
        state.insert(init.name);
    }
    (reads, writes, state)
}

/// The combine of `stmt`'s updates of the accumulator `name`, where they are all it does with it: every `Accum` of
/// `name` it holds combines by one operation that is commutative and associative, its term is of the accumulator's
/// type under `types` (so no conversion rounds it on the way in), and nothing in it reads `name` or updates it in place.
/// Two such updates by one combine give one value in either order, up to the reassociation of a sum.
fn commuting_update(
    stmt: &Statement,
    name: Name,
    types: &HashMap<Name, DType>,
) -> Option<ElementwiseOp> {
    let mut combine = None;
    let mut alone = true;
    let mut visit = |member: &Statement| {
        alone &= !member.deps().contains(&name) && !member.updates().contains(&name);
        if let Statement::Accum(a) = member
            && a.name == name
        {
            alone &= *combine.get_or_insert_with(|| a.op.clone()) == a.op
                && type_under(&a.value, types) == types.get(&name).copied();
        }
    };
    visit(stmt);
    for body in stmt.nested() {
        body.walk(&mut |here| visit(here.stmt()));
    }
    combine.filter(|op| alone && op.commutative() && op.associative())
}

/// What each statement of `body` defines and reads, the statements that define each name, and how those sites define
/// it: every site an accumulator's update, or bindings (a producer among them: the loop that folds the name).
#[allow(clippy::type_complexity)]
fn scope_sites(
    body: &Body,
) -> (
    Vec<(Vec<Name>, HashSet<Name>)>,
    HashMap<Name, Vec<usize>>,
    HashSet<Name>,
) {
    let stmts = body.stmts();
    let defs_uses: Vec<(Vec<Name>, HashSet<Name>)> = stmts
        .iter()
        .map(|stmt| (ordered_sibling_defs(stmt), free_ssa(stmt)))
        .collect();
    let mut definitions: HashMap<Name, Vec<usize>> = HashMap::new();
    for (index, (defines, _)) in defs_uses.iter().enumerate() {
        for name in defines {
            definitions.entry(*name).or_default().push(index);
        }
    }
    let ahead: Vec<HashSet<Name>> = stmts.iter().map(|stmt| updates_ahead(stmt)).collect();
    let accumulators = (definitions.iter())
        .filter(|(name, sites)| sites.iter().all(|site| ahead[*site].contains(*name)))
        .map(|(name, _)| *name)
        .collect();
    (defs_uses, definitions, accumulators)
}

/// The runs of each accumulator's updates in `body` that commute under the kernel's value types `types`: sites one
/// after another that update it by one commutative and associative combine and do nothing else with it
/// ([`commuting_update`]), with no read of it between them. Each run by its sites, in source order.
fn runs(
    body: &Body,
    defs_uses: &[(Vec<Name>, HashSet<Name>)],
    definitions: &HashMap<Name, Vec<usize>>,
    accumulators: &HashSet<Name>,
    types: &HashMap<Name, DType>,
) -> Vec<(Name, Vec<usize>)> {
    let stmts = body.stmts();
    let mut out: Vec<(Name, Vec<usize>)> = Vec::new();
    for (name, sites) in definitions {
        if !accumulators.contains(name) {
            continue;
        }
        let mut touches: Vec<usize> = (0..stmts.len())
            .filter(|index| defs_uses[*index].1.contains(name))
            .chain(sites.iter().copied())
            .collect();
        touches.sort_unstable();
        touches.dedup();
        let mut open: Option<ElementwiseOp> = None;
        for touch in touches {
            let combine = Some(touch)
                .filter(|touch| sites.contains(touch))
                .and_then(|touch| commuting_update(&stmts[touch], *name, types));
            match (open.take(), combine) {
                (Some(open_op), Some(combine)) if open_op == combine => {
                    out.last_mut().expect("an open run").1.push(touch);
                    open = Some(open_op);
                }
                (_, Some(combine)) => {
                    out.push((*name, vec![touch]));
                    open = Some(combine);
                }
                (_, None) => {}
            }
        }
    }
    out
}

/// The runs of two or more commuting updates of one accumulator in `body` (see [`ordering_constraints_within`]):
/// to the numbering they are a set, each update read on the value ahead of the run.
pub(crate) fn commuting_runs(body: &Body, types: &HashMap<Name, DType>) -> Vec<(Name, Vec<usize>)> {
    let (defs_uses, definitions, accumulators) = scope_sites(body);
    let mut runs = runs(body, &defs_uses, &definitions, &accumulators, types);
    runs.retain(|(_, run)| run.len() > 1);
    runs
}

/// A no-dataflow, non-pure leaf: an ordered execution protocol (a barrier, an async commit), pinned relative to
/// every sibling.
pub fn is_protocol(stmt: &Statement) -> bool {
    !stmt.is_pure()
        && stmt.nested().is_empty()
        && stmt.defines().is_empty()
        && stmt.deps().is_empty()
}

/// Dependency and, when requested, effect predecessors for one lexical scope. A name bound more than once in the
/// scope reads lexically: its bindings keep their source order, a read binds the definition before it, or the first one
/// when none precedes it (a scope is order-free), and precedes every later binding of the name. An accumulator is read
/// where it stands: ahead of its update the step before, behind it the updated value. An accumulator's updates keep
/// their order.
pub fn ordering_constraints(body: &Body, effects: bool) -> Vec<HashSet<usize>> {
    ordering_constraints_within(body, effects, &HashSet::new(), None)
}

/// [`ordering_constraints`] of a scope inside one that binds `outer`: a read of an outer name ahead of every binding
/// of it in the scope reads the outer one, and stays ahead of those bindings (a lambda's body rebinding a parameter).
/// Under the kernel's value types `types`, updates of one accumulator that commute ([`commuting_update`]), with
/// nothing between them that reads it, do not wait on each other: the order of their combines changes no value but by
/// the reassociation every reduction takes. Nor do two stores of one buffer then: such a kernel stores each cell once.
pub fn ordering_constraints_within(
    body: &Body,
    effects: bool,
    outer: &HashSet<Name>,
    types: Option<&HashMap<Name, DType>>,
) -> Vec<HashSet<usize>> {
    let stmts = body.stmts();
    let (defs_uses, definitions, accumulators) = scope_sites(body);
    let sites_of = |name: &Name| definitions.get(name).map_or(&[][..], |v| &v[..]);
    // A run is one site to the rules below: no update of it waits on another, and what follows the run waits on all
    // of it.
    let mut first_of: HashMap<(Name, usize), usize> = HashMap::new();
    for (name, run) in types.map_or_else(Vec::new, |types| {
        runs(body, &defs_uses, &definitions, &accumulators, types)
    }) {
        for site in &run {
            first_of.insert((name, *site), run[0]);
        }
    }
    let one_run = |name: &Name, a: usize, b: usize| {
        let first = |site: usize| first_of.get(&(*name, site));
        first(a).is_some_and(|run| first(b) == Some(run))
    };
    let run_of = |name: &Name, site: usize| -> Vec<usize> {
        match first_of.contains_key(&(*name, site)) {
            true => sites_of(name)
                .iter()
                .copied()
                .filter(|other| one_run(name, site, *other))
                .collect(),
            false => vec![site],
        }
    };
    // A read binds the update or binding before it. Ahead of every one: an accumulator reads the step before, a binding
    // that reads its own name reads the name outside the scope, and any other read binds the first binding (a scope
    // is order-free).
    let defining_stmt = |name: &Name, consumer: usize| -> Option<usize> {
        let sites = sites_of(name);
        if let Some(preceding) = sites.iter().rev().find(|site| **site < consumer) {
            return Some(*preceding);
        }
        if accumulators.contains(name) || sites.contains(&consumer) || outer.contains(name) {
            return None;
        }
        sites.first().copied()
    };
    let mut incoming: Vec<HashSet<usize>> = Vec::with_capacity(stmts.len());
    for (index, (_, uses)) in defs_uses.iter().enumerate() {
        incoming.push(
            uses.iter()
                .filter_map(|name| defining_stmt(name, index).map(|site| run_of(name, site)))
                .flatten()
                .collect(),
        );
    }
    // The bindings of one name keep their source order: a binding that reads forward still sits where it was written.
    for name in definitions.keys() {
        for pair in sites_of(name).windows(2) {
            if one_run(name, pair[0], pair[1]) {
                continue;
            }
            for later in run_of(name, pair[1]) {
                incoming[later].extend(run_of(name, pair[0]));
            }
        }
    }
    // A read precedes every update or binding of its name after the one it binds: a value read between two stays
    // between them, a read ahead of every binding sits between the first and the second, and a read of an accumulator
    // ahead of its update stays ahead of it.
    for (reader, (_, uses)) in defs_uses.iter().enumerate() {
        for name in uses {
            let from = defining_stmt(name, reader).unwrap_or(reader);
            for &later in sites_of(name) {
                if later > from && later != reader {
                    incoming[later].insert(reader);
                }
            }
        }
    }
    if effects {
        let accesses: Vec<_> = stmts.iter().map(|stmt| resources(stmt)).collect();
        // A kernel whose value types are given is a Loop IR kernel, which stores each cell once: two stores of one
        // buffer write other cells, and neither waits on the other, but where they may store one cell
        // ([`may_store_one_cell`]). What loads the buffer waits on every store ahead of it.
        let once = types.is_some();
        let mut last_write: HashMap<Name, usize> = HashMap::new();
        let mut writers: HashMap<Name, Vec<usize>> = HashMap::new();
        let mut readers: HashMap<Name, HashSet<usize>> = HashMap::new();
        // Each touch of an accumulator's state waits on the touch before it, or on what that run waited on.
        let mut last_state: HashMap<Name, (usize, Vec<usize>)> = HashMap::new();
        for (index, (reads, writes, state)) in accesses.iter().enumerate() {
            for name in reads {
                match (once, writers.get(name), last_write.get(name)) {
                    (true, Some(ahead), _) => incoming[index].extend(ahead.iter().copied()),
                    (false, _, Some(&writer)) => {
                        incoming[index].insert(writer);
                    }
                    _ => {}
                }
                if !writes.contains(name) {
                    readers.entry(*name).or_default().insert(index);
                }
            }
            for name in writes {
                if let Some(&writer) = last_write.get(name)
                    && (!once || reads.contains(name))
                {
                    incoming[index].insert(writer);
                }
                // Stores of other cells do not wait on each other. A store that may store a cell one ahead of it
                // stores stands behind that one: the one given last stores that cell last.
                if once {
                    let ahead = writers.get(name).into_iter().flatten().copied();
                    let behind = ahead
                        .filter(|ahead| may_store_one_cell(&stmts[*ahead], &stmts[index], *name));
                    incoming[index].extend(behind.collect::<Vec<_>>());
                }
                if let Some(earlier) = readers.remove(name) {
                    incoming[index].extend(earlier);
                }
                last_write.insert(*name, index);
                writers.entry(*name).or_default().push(index);
            }
            for name in state {
                let before = match last_state.get(name) {
                    Some((previous, before)) if one_run(name, *previous, index) => before.clone(),
                    Some((previous, _)) => run_of(name, *previous),
                    None => Vec::new(),
                };
                incoming[index].extend(before.iter().copied());
                last_state.insert(*name, (index, before));
            }
        }
        let protocol: HashSet<usize> = (0..stmts.len())
            .filter(|&index| is_protocol(&stmts[index]))
            .collect();
        let mut preceding: Vec<usize> = Vec::new();
        let mut previous_protocol: Option<usize> = None;
        for (index, sources) in incoming.iter_mut().enumerate() {
            if protocol.contains(&index) {
                sources.extend(preceding.iter().copied());
                if let Some(previous) = previous_protocol {
                    sources.insert(previous);
                }
                preceding.clear();
                previous_protocol = Some(index);
            } else {
                if let Some(previous) = previous_protocol {
                    sources.insert(previous);
                }
                preceding.push(index);
            }
        }
    }
    incoming
}

/// A loop around a store: its coordinate, how many values its axis has where that is a number, and the range it
/// runs over where it states one.
type Around = (Name, Option<i64>, Option<(Expression, Expression)>);

/// One store of a buffer under a statement: the cell it stores, and the loops of the statement around it.
type Stored = (Vec<Expression>, Vec<Around>);

/// The stores of `buffer` under `stmt` ([`Stored`]).
fn stores_of(
    stmt: &Arc<Statement>,
    buffer: Name,
    around: &mut Vec<Around>,
    found: &mut Vec<Stored>,
) {
    match &**stmt {
        Statement::Write(write) if write.output == buffer => {
            found.push((write.index.to_vec(), around.clone()));
        }
        Statement::Loop(l) => {
            around.push((l.axis.name, l.axis.extent.as_static(), l.range.clone()));
            for inner in l.body.stmts() {
                stores_of(inner, buffer, around, found);
            }
            around.pop();
        }
        _ => {
            for nested in stmt.nested() {
                for inner in nested.stmts() {
                    stores_of(inner, buffer, around, found);
                }
            }
        }
    }
}

/// Whether a store of `buffer` under `one` and a store of it under `other`, two statements of one scope, may store one
/// cell at one trip of the loops around the scope: some trips of the loops of each give one cell. It is one test of
/// whole-number sums over the two sets of trips, and they may wherever the test is not told to fail everywhere
/// ([`presburger::somewhere`]): a loop of no known count takes any trip, and a guard is not read. A name both read
/// that neither binds is one coordinate of the scope, the same at both.
fn may_store_one_cell(one: &Arc<Statement>, other: &Arc<Statement>, buffer: Name) -> bool {
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    stores_of(one, buffer, &mut Vec::new(), &mut ours);
    stores_of(other, buffer, &mut Vec::new(), &mut theirs);
    let far = Interval::new(-(1 << 40), 1 << 40);
    let meet = |(cell, loops): &Stored, (at, around): &Stored| -> bool {
        if cell.len() != at.len() {
            return true;
        }
        // The loops of the other store are named apart: two nests may call their loops alike.
        let renamed = |name: &Name| Name::new(&format!("_other_{name}"));
        let apart: HashMap<Name, Expression> = (around.iter())
            .map(|(name, ..)| (*name, Expression::var(&renamed(name))))
            .collect();
        let at: Vec<Expression> = at.iter().map(|entry| entry.substitute(&apart)).collect();
        let mut ctx = SimplifyCtx::empty();
        // A loop runs over its range where it states one: its coordinate is from the start on and below the end.
        let mut held: Vec<Expression> = Vec::new();
        let ours = loops
            .iter()
            .map(|(name, trips, range)| (*name, *trips, range.clone()));
        let theirs = around.iter().map(|(name, trips, range)| {
            let range = range.as_ref();
            let range = range.map(|(from, to)| (from.substitute(&apart), to.substitute(&apart)));
            (renamed(name), *trips, range)
        });
        for (name, trips, range) in ours.chain(theirs) {
            let values = match trips {
                Some(trips) => Interval::new(0, i128::from(trips) - 1),
                None => Interval::new(0, far.hi),
            };
            ctx = ctx.extend(&name, values, None);
            if let Some((from, to)) = range {
                let own = Expression::var(&name);
                held.push(Expression::binary(Operation::LessEqual, from, own.clone()));
                held.push(Expression::binary(Operation::Less, own, to));
            }
        }
        for name in (cell.iter().chain(&at).chain(&held)).flat_map(Expression::free_vars) {
            if !ctx.ranges.contains_key(&name) {
                ctx = ctx.extend(&name, far, None);
            }
        }
        // Two entries that take no value in common settle it with no test of sums.
        let never = cell.iter().zip(&at).any(|(ours, theirs)| {
            match (ours.range(&ctx), theirs.range(&ctx)) {
                (Some(ours), Some(theirs)) => ours.hi < theirs.lo || theirs.hi < ours.lo,
                _ => false,
            }
        });
        if never {
            return false;
        }
        let alike = |(ours, theirs): (&Expression, &Expression)| {
            Expression::binary(Operation::Equal, ours.clone(), theirs.clone())
        };
        let both = |held, next| Expression::binary(Operation::LogicalAnd, held, next);
        let same = cell.iter().zip(&at).map(alike).chain(held).reduce(both);
        same.is_none_or(|same| presburger::somewhere(&same, &[], &ctx) != Some(false))
    };
    ours.iter()
        .any(|ours| theirs.iter().any(|theirs| meet(ours, theirs)))
}

/// The states `stmt` updates that start ahead of it: the accumulators it folds into, and the storage it updates in
/// place. Such an update is an effect on the scope around `stmt`: it is read where it stands, and it runs as often as
/// it did. Any other state is a value `stmt` produces, which its readers follow.
///
/// A state starts in `stmt` where a loop of `stmt` that seeds folds it: such a loop starts every state that escapes its
/// body ([`Body::escaping_states`]). It starts there too where another statement defines the name beside its updates (an
/// `Init`, a fragment's declaration). So a branch folds into a state ahead of it, and so does a loop that does not seed.
pub(crate) fn updates_ahead(stmt: &Statement) -> HashSet<Name> {
    if let Statement::Accum(a) = stmt {
        return HashSet::from([a.name]);
    }
    let nested = stmt.nested();
    if nested.is_empty() {
        return stmt.updates().into_iter().collect();
    }
    let mut ahead = HashSet::new();
    for body in nested
        .iter()
        .filter(|body| !body.defined_states().is_empty())
    {
        let mut inside: HashSet<Name> = body
            .stmts()
            .iter()
            .flat_map(|child| updates_ahead(child))
            .collect();
        if matches!(stmt, Statement::Loop(l) if l.seed) {
            let started = body.escaping_states();
            inside.retain(|name| !started.contains(name));
        }
        for child in body.stmts() {
            if child.nested().is_empty()
                && !matches!(**child, Statement::Accum(_))
                && !inside.is_empty()
            {
                let updates = child.updates();
                for name in child
                    .defines()
                    .iter()
                    .filter(|name| !updates.contains(name))
                {
                    inside.remove(name);
                }
            }
        }
        ahead.extend(inside);
    }
    ahead
}

/// Stable recursive dependency sort used before structural normalization. A name bound twice in one scope, which
/// motion can produce, keeps its lexical reading: the reads between the two bindings stay between them. A scope whose
/// bindings and reads wait on each other is an error.
pub fn topological_sort(body: &Body) -> Result<Body> {
    if body.is_sorted() {
        return Ok(body.clone());
    }
    let sorted = body.try_map_each(&mut |stmt| {
        let nested = stmt.nested();
        if nested.is_empty() {
            return Ok(stmt.clone());
        }
        let bodies: Result<Vec<Body>> = nested.iter().map(topological_sort).collect();
        Ok(Statement::rebuild_bodies(stmt, bodies?))
    })?;
    let sorted = sorted.topological_order(&ordering_constraints(&sorted, false))?;
    sorted.mark_sorted();
    Ok(sorted)
}

/// `body` with each statement behind the ones of its scope that store what it loads, in every scope. A kernel stores
/// each cell once, and a load of a buffer the kernel stores reads what the kernel stores there: which of the two the
/// body was given first says nothing. The statements stand as they were given wherever that asks nothing, and a
/// scope where two wait on each other stays as it is.
pub fn stores_ahead_of_loads(body: &Body) -> Result<Body> {
    let body = body.try_map_each(&mut |stmt| {
        let nested = stmt.nested();
        if nested.is_empty() {
            return Ok(stmt.clone());
        }
        let bodies: Result<Vec<Body>> = nested.iter().map(stores_ahead_of_loads).collect();
        Ok(Statement::rebuild_bodies(stmt, bodies?))
    })?;
    Ok(scope_in_store_order(&body).unwrap_or(body))
}

/// The statements of one scope, each behind the ones that define what it reads and behind the ones that store what it
/// loads ([`stores_ahead_of_loads`]), as given wherever that asks nothing. `None` where two wait on each other.
pub fn scope_in_store_order(body: &Body) -> Option<Body> {
    body.topological_order(&store_order(body)).ok()
}

/// The statements each statement of a scope stands behind: the ones that define what it reads and the ones that store
/// what it loads.
fn store_order(body: &Body) -> Vec<HashSet<usize>> {
    let touched: Vec<Body> = (body.stmts().iter())
        .map(|stmt| Body::new(vec![stmt.clone()]))
        .collect();
    let mut incoming = ordering_constraints(body, false);
    for (reader, waits) in incoming.iter_mut().enumerate() {
        let loads = &touched[reader].buffers().0;
        let stores = |held: &Body| held.buffers().1.iter().any(|name| loads.contains(name));
        let ahead = (0..touched.len()).filter(|at| *at != reader && stores(&touched[*at]));
        waits.extend(ahead);
    }
    incoming
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::ordering_constraints;
    use crate::normalize::testing::*;

    #[test]
    fn the_executable_order_ignores_the_iteration_order_of_a_statements_buffers() {
        // Two projections of one normalized input, symmetric but for their weight buffer: which one comes first must
        // not follow the order a set of buffer names iterates in, which every set's own hash keys decide. A fused
        // two-projection serving kernel re-spelled on every boot. Each normal form is taken afresh, so every one
        // runs over sets with keys of their own.
        let projection = |weight: &str| {
            let k = format!("k_{weight}");
            format!(
                "
    for {k} in 0..8:
      x_{weight} = load X[i, {k}]
      n_{weight} = load N[{k}]
      w_{weight} = load {weight}[{k}, j]
      s_{weight} = multiply(scale, x_{weight})
      t_{weight} = multiply(n_{weight}, s_{weight})
      p_{weight} = multiply(t_{weight}, w_{weight})
      acc_{weight} <- add(acc_{weight}, p_{weight}) over {k}"
            )
        };
        let weights = ["W_up", "W_gate"];
        let spelled = format!(
            "for i in 0..4:\n  for j in 0..4:{}{}",
            weights.map(projection).concat(),
            weights
                .map(|w| format!("\n    O_{w}[i, j] = acc_{w}"))
                .concat()
        );
        let forms: HashSet<String> = (0..8).map(|_| text(&afresh(&spelled))).collect();
        assert_eq!(forms.len(), 1);
    }

    #[test]
    fn effect_constraints_keep_only_intervening_resource_hazards() {
        let writes = body(
            &(0..100)
                .map(|i| format!("X[] = value_{i}"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
        let incoming = ordering_constraints(&writes, true);
        assert_eq!(incoming[0], HashSet::new());
        for (index, sources) in incoming.iter().enumerate().skip(1) {
            assert_eq!(*sources, HashSet::from([index - 1]));
        }
        let incoming = ordering_constraints(
            &body(
                "
        X[] = first
        left = load X[]
        right = load X[]
        X[] = second
        tail = load X[]
                ",
            ),
            true,
        );
        let expected: Vec<HashSet<usize>> = [vec![], vec![0], vec![0], vec![0, 1, 2], vec![3]]
            .into_iter()
            .map(HashSet::from_iter)
            .collect();
        assert_eq!(incoming, expected);
    }
}
