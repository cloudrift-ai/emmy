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
use crate::elementwise::ElementwiseOp;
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
/// the reassociation every reduction takes.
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
        let mut last_write: HashMap<Name, usize> = HashMap::new();
        let mut readers: HashMap<Name, HashSet<usize>> = HashMap::new();
        // Each touch of an accumulator's state waits on the touch before it, or on what that run waited on.
        let mut last_state: HashMap<Name, (usize, Vec<usize>)> = HashMap::new();
        for (index, (reads, writes, state)) in accesses.iter().enumerate() {
            for name in reads {
                if let Some(&writer) = last_write.get(name) {
                    incoming[index].insert(writer);
                }
                if !writes.contains(name) {
                    readers.entry(*name).or_default().insert(index);
                }
            }
            for name in writes {
                if let Some(&writer) = last_write.get(name) {
                    incoming[index].insert(writer);
                }
                if let Some(earlier) = readers.remove(name) {
                    incoming[index].extend(earlier);
                }
                last_write.insert(*name, index);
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

/// The statements of one scope that wait on one another in a ring, or stand between two rings, by their places: none
/// where [`scope_in_store_order`] orders the scope.
pub fn ring_of(body: &Body) -> HashSet<usize> {
    let incoming = store_order(body);
    let mut ring: HashSet<usize> = (0..body.len()).collect();
    loop {
        let inside = |at: &usize| {
            let waits = incoming[*at].iter().any(|on| ring.contains(on));
            waits && ring.iter().any(|by| incoming[*by].contains(at))
        };
        let kept: HashSet<usize> = ring.iter().copied().filter(inside).collect();
        if kept.len() == ring.len() {
            return ring;
        }
        ring = kept;
    }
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
    use crate::body::Body;
    use crate::identity::canonicalize_identity;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// Every order of `items`.
    #[test]
    fn every_order_of_a_small_body_normalizes_to_one_form() {
        let statements = body(
            "
      x = load X[]
      absolute = abs(x)
      y = load Y[]
      result = add(absolute, y)
      O[] = result
            ",
        );
        let forms: Vec<Body> = permutations(statements.stmts())
            .into_iter()
            .map(|order| normalize_body(&Body::new(order)).unwrap())
            .collect();
        assert_eq!(forms.len(), 120);
        assert!(forms.iter().all(|form| *form == forms[0]));
    }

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

    #[test]
    fn the_order_of_protocol_statements_is_identity() {
        let protocols = [
            "CpAsyncCommit\nCpAsyncWait\nSync",
            "CpAsyncWait\nCpAsyncCommit\nSync",
            "WgmmaFence\nWgmmaCommit\nWgmmaWait",
            "WgmmaCommit\nWgmmaFence\nWgmmaWait",
        ];
        let keys: HashSet<String> = protocols
            .iter()
            .map(|text| {
                canonicalize_identity(&body(text), false, None)
                    .unwrap()
                    .key
                    .hex()
            })
            .collect();
        assert_eq!(keys.len(), protocols.len());
    }

    #[test]
    fn the_identity_combines_a_buffer_rename_with_a_nested_reordering() {
        let make = |reverse: bool, renamed: bool| {
            let axis = if renamed { "renamed_axis" } else { "axis" };
            let names = if renamed {
                ["renamed_left", "renamed_right"]
            } else {
                ["left", "right"]
            };
            let buffers = if renamed {
                ["renamed_X", "renamed_Y"]
            } else {
                ["X", "Y"]
            };
            let mut chains: Vec<String> = names
                .iter()
                .zip(buffers)
                .map(|(name, buffer)| {
                    format!(
                        "\n  if {axis} < 4:\n    {name} = load {buffer}[{axis}]\n    {name}_value = abs({name})\n    {buffer}_output[{axis}] = {name}_value"
                    )
                })
                .collect();
            if reverse {
                chains.reverse();
            }
            body(&format!("for {axis} in 0..4:{}", chains.concat()))
        };
        let keys: HashSet<String> = [false, true]
            .into_iter()
            .flat_map(|reverse| {
                [false, true]
                    .into_iter()
                    .map(move |renamed| (reverse, renamed))
            })
            .map(|(reverse, renamed)| {
                canonicalize_identity(
                    &normalize_body(&make(reverse, renamed)).unwrap(),
                    false,
                    None,
                )
                .unwrap()
                .key
                .hex()
            })
            .collect();
        assert_eq!(keys.len(), 1);
    }

    fn structural_key(given: &Body) -> String {
        canonicalize_identity(given, true, None).unwrap().key.hex()
    }

    fn exact_key(given: &Body) -> String {
        canonicalize_identity(given, false, None).unwrap().key.hex()
    }

    #[test]
    fn a_repeated_definition_is_captured_from_its_nearest_predecessor() {
        let make = |name: &str, inner: &str, result: &str, late_before_capture: bool| {
            let capture = format!("if true:\n  {inner} = abs({name})\n  P[] = {inner}\n");
            let second = format!("{name} = load B[]\n");
            let middle = if late_before_capture {
                format!("{second}{capture}")
            } else {
                format!("{capture}{second}")
            };
            body(&format!(
                "{name} = load A[]\n{middle}{result} = exp({name})\nO[] = {result}"
            ))
        };
        let before = normalize_body(&make("value", "inside", "result", false)).unwrap();
        let renamed =
            normalize_body(&make("renamed", "renamed_inside", "renamed_result", false)).unwrap();
        let after = normalize_body(&make("value", "inside", "result", true)).unwrap();
        assert_eq!(text(&before), text(&renamed));
        assert_ne!(text(&before), text(&after));
    }

    #[test]
    fn a_shadowing_after_the_read_keeps_the_outer_dependency() {
        // A deeper scope's rebind of a name binds nothing read above it: the block still depends on the enclosing
        // definition, so it cannot sort above it.
        let given = body(
            "if true:\n  y = abs(x)\n  if true:\n    let x = 2.0\n    P[] = x\n  O[] = y\nx = load X[]",
        );
        let normal = text(&normalize_body(&given).unwrap());
        let mut lines = normal.lines();
        let (first, second) = (lines.next().unwrap(), lines.next().unwrap());
        assert!(first.ends_with(" = load X[]"), "{normal}");
        assert!(second.starts_with("if "), "{normal}");
    }

    /// A small deterministic generator, so the property runs the same every time.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % bound as u64) as usize
        }
    }

    #[test]
    fn the_structural_key_is_invariant_under_random_renaming_and_reordering() {
        // Seeded property check: independent load/compute/write chains keyed under every interleaving and spelling.
        // The relation graph never reads a spelling or a source position.
        let chains = |seed: u64, shuffle: bool| -> Body {
            let mut rng = Lcg(seed);
            let mut loops: Vec<String> = (0..4)
                .map(|chain| {
                    let prefix = if shuffle {
                        format!("c{chain}_")
                    } else {
                        format!("r{}_", rng.next(1000))
                    };
                    let op = ["abs", "exp", "negative"][chain % 3];
                    format!(
                        "for {prefix}i in 0..4:\n  {prefix}x = load {prefix}X[{prefix}i]\n  {prefix}y = {op}({prefix}x)\n  {prefix}O[{prefix}i] = {prefix}y"
                    )
                })
                .collect();
            if shuffle {
                for index in (1..loops.len()).rev() {
                    loops.swap(index, rng.next(index + 1));
                }
            }
            body(&loops.join("\n"))
        };
        let keys: HashSet<String> = (0..12u64)
            .flat_map(|seed| [false, true].map(|shuffle| structural_key(&chains(seed, shuffle))))
            .collect();
        assert_eq!(keys.len(), 1);
    }

    #[test]
    fn the_identity_ignores_a_buffer_spelling_that_reorders_the_executable_body() {
        // The executable order breaks symmetric ties by buffer spelling; identity labels the same graph without it,
        // so a rename that flips the executable order keys the same.
        let make = |left: &str, right: &str| {
            body(&format!(
                "x = load {left}[]\ny = load {right}[]\nz = add(x, y)\nO[] = z"
            ))
        };
        let left_leads = |given: &Body, left: &str| {
            text(given)
                .lines()
                .next()
                .unwrap()
                .ends_with(&format!(" = load {left}[]"))
        };
        let first = normalize_body(&make("X", "Y")).unwrap();
        let second = normalize_body(&make("z_input", "a_input")).unwrap();
        assert_ne!(left_leads(&first, "X"), left_leads(&second, "z_input"));
        assert_eq!(structural_key(&first), structural_key(&second));
        assert_eq!(exact_key(&first), exact_key(&second));
    }

    /// Two updates of one sum, one beside the loop that holds the other: one form, whichever was written first, as for
    /// the maximum of the forms case `answers/two_updates`. A sum commutes by reassociation.
    #[test]
    fn two_updates_of_one_sum_take_one_order() {
        let kernel = "
for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
{part}
    m <- add(m, x) over k
{part}
    for j in 0..2 seed=false:
      f32 y = load Y[i, k, j]
      m <- add(m, y) over k, j
{part}
  O[i] = m";
        let [written, other] = both_orders(kernel).map(|given| text(&afresh(&given)));
        assert_eq!(written, other);
        assert_eq!(text(&afresh(&written)), written);
    }

    /// Two updates at one depth that only their buffers tell apart, and two tests that each hold one: one form,
    /// whichever was written first. The numbering reads the updates of a run as a set.
    #[test]
    fn two_updates_at_one_depth_take_one_order() {
        let kernels = [
            "
for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- maximum(m, x) over k
{part}
    m <- maximum(m, y) over k
{part}
  O[i] = m",
            "
for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    if k < 2:
      m <- add(m, x) over k
{part}
    if k < 3:
      m <- add(m, y) over k
{part}
  O[i] = m",
        ];
        for kernel in kernels {
            let [written, other] = both_orders(kernel).map(|given| text(&afresh(&given)));
            assert_eq!(written, other);
            assert_eq!(text(&afresh(&written)), written);
        }
    }
}
