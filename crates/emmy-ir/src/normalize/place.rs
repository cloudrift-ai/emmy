//! Placement: every pure value once, at the shallowest scope on its consumers' path, and the free-name aliasing it
//! rests on.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::siblings::reductions_apart;
use super::{inner_ctx, refilled, with_bodies};
use crate::axis::Range;
use crate::body::{Body, free_names};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, SimplifyCtx};
use crate::numbering::{Chains, Number, Numbering, Param, spelled_key, value_numbers};
use crate::order::{is_protocol, updates_ahead};
use crate::statement::*;
use crate::{Error, Name, Result};

// --- placement -----------------------------------------------------------------------------------------------

/// `rewrite` under an alias map, made hygienic: the rename stops at a nested scope that re-binds an aliased name.
pub fn rename_free(stmt: &Arc<Statement>, alias: &HashMap<Name, Name>) -> Arc<Statement> {
    if alias.is_empty() {
        return stmt.clone();
    }
    let bodies = stmt.nested();
    let shell = if bodies.is_empty() {
        stmt.clone()
    } else {
        with_bodies(stmt, bodies.iter().map(|_| Body::empty()).collect())
    };
    let rename = |_: Roles, name: Name| alias.get(&name).copied();
    let empty = HashMap::new();
    let renamed = Statement::rewrite(
        &shell,
        &crate::protocol::Rewrite {
            rename: &rename,
            sigma: &empty,
            axis_fn: None,
        },
    );
    if bodies.is_empty() {
        return renamed;
    }
    let binds: HashSet<Name> = stmt.binds_axes().into_iter().collect();
    let mut inner = Vec::new();
    for b in bodies {
        let bound = b.local_defs();
        let pruned: HashMap<Name, Name> = alias
            .iter()
            .filter(|(k, _)| !bound.contains(*k) && !binds.contains(*k))
            .map(|(k, v)| (*k, *v))
            .collect();
        // The surviving value may itself be shadowed here: rename the local binding before substituting.
        let mut captured: Vec<Name> = bound
            .iter()
            .filter(|name| pruned.values().any(|v| v == *name))
            .cloned()
            .collect();
        let mut b = b.clone();
        if !captured.is_empty() {
            captured.sort();
            let mut used: HashSet<Name> = b.definitions().keys().cloned().collect();
            used.extend(b.ssa_uses().iter().cloned());
            used.extend(b.axis_names().iter().cloned());
            used.extend(alias.keys().cloned());
            used.extend(alias.values().cloned());
            let mut renames: HashMap<Name, Name> = HashMap::new();
            for name in captured {
                let mut fresh = format!("{name}_local");
                while used.contains(&Name::new(&fresh)) {
                    fresh.push_str("_local");
                }
                let fresh: Name = fresh.into();
                used.insert(fresh);
                renames.insert(name, fresh);
            }
            b = b.map_each(&mut |member| Statement::rename(member, &renames));
        }
        inner.push(b.map_each(&mut |c| rename_free(c, &pruned)));
    }
    refilled(stmt, &renamed, inner)
}

pub(crate) type Marks = BTreeSet<(Name, u64)>;
/// What tells two values apart for placement: the number applied to its coordinates, under the versions it read.
pub(crate) type PlaceKey = (Option<Number>, Vec<Param>, Marks);

/// The state of one placement walk.
struct Placer<'a> {
    numbering: &'a Numbering,
    written: HashSet<Name>,
    /// The names some statement updates in place: a read of one reads the version it stands behind.
    updated: HashSet<Name>,
    alias: HashMap<Name, Name>,
    defined: HashMap<Name, usize>,
    taint: HashMap<Name, Marks>,
    version: HashMap<Name, u64>,
    version_depth: HashMap<(Name, u64), usize>,
    binders: Vec<HashSet<Name>>,
    available: Vec<HashMap<PlaceKey, Vec<Name>>>,
    /// The shallowest scope a value of each scope may move to: a branch's values stay in it.
    floor: Vec<usize>,
    /// The shallowest scope a value of each scope that reads memory may move to: one of a loop not proved to take a
    /// trip stays in it too, since a load there may read where no value is when it takes none.
    held: Vec<usize>,
    /// The ranges of the coordinates in each scope.
    ctx: Vec<SimplifyCtx>,
    /// The accumulators one statement of the body updates: each is one reduction, folded at one place.
    folded_once: HashSet<Name>,
    /// Every name the body spells, and the ones made here ([`Placer::reductions_out`]).
    spelled: HashSet<Name>,
}
/// The statements a scope keeps, each pure value with the key it is available under.
type Kept = Vec<(Arc<Statement>, Option<PlaceKey>)>;
type Walked = (Kept, Vec<(usize, Arc<Statement>)>, Marks);
/// A block placed: the statement where it stays (or `None` when it moved up), what moved up, its marks.
type Placed = (Option<Arc<Statement>>, Vec<(usize, Arc<Statement>)>, Marks);
impl Placer<'_> {
    fn bump(&mut self, name: &Name, depth: usize) {
        let v = self.version.entry(*name).or_insert(0);
        *v += 1;
        self.version_depth.insert((*name, *v), depth);
    }
    /// The marks a read of `name` carries: none for storage nothing in the body writes, which holds one value
    /// throughout; else the version it reads and the barrier it stands behind, since another thread's write of the
    /// storage lands at a barrier.
    fn read_of(&self, name: &Name) -> Marks {
        if !self.written.contains(name) {
            return BTreeSet::new();
        }
        let mut out = BTreeSet::from([(*name, self.version.get(name).copied().unwrap_or(0))]);
        if let Some(v) = self.version.get(&Name::new("")) {
            out.insert((Name::from(""), *v));
        }
        out
    }
    fn depth_of(&self, name: &Name) -> usize {
        let name = self.alias.get(name).unwrap_or(name);
        if let Some(depth) = self.defined.get(name) {
            return *depth;
        }
        (0..self.binders.len())
            .rev()
            .find(|depth| self.binders[*depth].contains(name))
            .unwrap_or(0)
    }
    fn pure(stmt: &Statement) -> bool {
        (stmt.is_pure() || matches!(stmt, Statement::Call(_))) && stmt.nested().is_empty()
    }
    /// Whether the block `stmt` has an effect, which runs where it stands and as often: it writes a buffer, reaches an
    /// ordered protocol (a barrier), or updates a state that starts ahead of it, which would leave the seed and the
    /// other updates behind.
    fn stays(stmt: &Statement) -> bool {
        let mut members = stmt.nested().into_iter().flat_map(|body| body.iter_stmts());
        stmt.has_side_effects()
            || !updates_ahead(stmt).is_empty()
            || members.any(|member| is_protocol(&member))
    }
    fn reads(stmt: &Statement) -> HashSet<Name> {
        let mut out: HashSet<Name> = stmt.deps().into_iter().collect();
        for e in stmt.expressions() {
            out.extend(e.free_vars());
        }
        out
    }
    fn own_taint(&self, stmt: &Statement) -> Marks {
        let mut out: Marks = BTreeSet::new();
        for name in stmt.deps() {
            let name = self.alias.get(&name).unwrap_or(&name);
            if let Some(marks) = self.taint.get(name) {
                out.extend(marks.iter().cloned());
            }
            if self.updated.contains(name) {
                out.extend(self.read_of(name));
            }
        }
        for name in stmt.external_reads() {
            out.extend(self.read_of(&name));
        }
        out
    }
    fn settle(&mut self, names: &[Name], depth: usize, marks: &Marks) {
        for name in names {
            self.defined.insert(*name, depth);
            self.taint.insert(*name, marks.clone());
        }
    }
    /// The shallowest scope at or above `depth` that holds `names` and every version `marks` read. A version bumped in
    /// a deeper scope (a barrier inside a loop or a branch, whose scope has closed) bounds nothing below `depth`.
    fn target(
        &self,
        depth: usize,
        stmt: &Statement,
        names: &HashSet<Name>,
        marks: &Marks,
    ) -> usize {
        let memory = !Body::new(vec![Arc::new(stmt.clone())])
            .buffers()
            .0
            .is_empty();
        let mut out = match memory {
            true => self.held[depth],
            false => self.floor[depth],
        };
        for name in names {
            out = out.max(self.depth_of(name));
        }
        for mark in marks {
            out = out.max(self.version_depth.get(mark).copied().unwrap_or(0));
        }
        out.min(depth)
    }
    fn lookup(&self, key: &PlaceKey, depth: usize) -> Option<Vec<Name>> {
        self.available[..=depth]
            .iter()
            .find_map(|scope| scope.get(key).cloned())
    }
    fn walk(&mut self, body: &Body, depth: usize) -> Result<Walked> {
        let mut kept: Kept = Vec::new();
        let mut escaped: Vec<(usize, Arc<Statement>)> = Vec::new();
        let mut marks_here: Marks = BTreeSet::new();
        let mut counts: HashMap<Name, usize> = HashMap::new();
        for stmt in body.stmts() {
            for name in stmt.defines() {
                *counts.entry(name).or_default() += 1;
            }
        }
        // A carried state read ahead of its update in this scope is the previous step's: it lives here. The order's
        // reading of an update site is the one reading: a leaf, or a block holding the update under a condition or
        // inside a map loop of the step.
        for stmt in body.stmts() {
            for name in updates_ahead(stmt) {
                self.defined.entry(name).or_insert(depth);
            }
        }
        for index in 0..body.len() {
            let here = body.at(index);
            let stmt = here.stmt();
            for name in stmt.defines() {
                self.alias.remove(&name);
            }
            if let Statement::Assign(a) = &**stmt
                && a.dtype.is_none()
                && let Some(read) = alias_read(&a.value)
                && let source = self.alias.get(&read).copied().unwrap_or(read)
                && !body.stmts()[index + 1..]
                    .iter()
                    .any(|after| updates(after, source))
            {
                self.alias.insert(a.name, source);
                let (depth_of, marks) = (
                    self.depth_of(&source),
                    self.taint.get(&source).cloned().unwrap_or_default(),
                );
                self.settle(std::slice::from_ref(&a.name), depth_of, &marks);
                continue;
            }
            if !stmt.nested().is_empty() {
                let (built, up, marks) = self.block(stmt, depth)?;
                for (where_, member) in up {
                    if where_ == depth {
                        kept.push((member, None));
                    } else {
                        escaped.push((where_, member));
                    }
                }
                marks_here.extend(marks);
                if let Some(built) = built {
                    kept.push((built, None));
                }
                continue;
            }
            let marks = self.own_taint(stmt);
            marks_here.extend(marks.iter().cloned());
            let (number, params) = self.numbering.numbers[self.numbering.ordinal(&here)]
                .as_ref()
                .map_or((None, Vec::new()), |v| (Some(v.0.clone()), v.1.clone()));
            let key: PlaceKey = (number, params, marks.clone());
            let defines = stmt.defines();
            if Placer::pure(stmt) {
                if let Some(names) = self.lookup(&key, depth) {
                    // A repeated copy of one binding changes nothing; another binding of the value reads the first,
                    // unless that one is rebound later.
                    if names == defines
                        || names
                            .iter()
                            .all(|name| counts.get(name).copied().unwrap_or(0) <= 1)
                    {
                        if names != defines {
                            for (own, other) in defines.iter().zip(&names) {
                                self.alias.insert(*own, *other);
                            }
                        }
                        let Some(&where_) = self.defined.get(&names[0]) else {
                            return Err(Error::Value(
                                "a value available for reuse was never placed".into(),
                            ));
                        };
                        self.settle(&defines, where_, &marks);
                        continue;
                    }
                }
                let where_ = self.target(depth, stmt, &Placer::reads(stmt), &marks);
                self.settle(&defines, where_, &marks);
                self.available[where_]
                    .entry(key.clone())
                    .or_insert_with(|| defines.clone());
                let emitted = rename_free(stmt, &self.alias);
                if where_ == depth {
                    kept.push((emitted, Some(key)));
                } else {
                    escaped.push((where_, emitted));
                }
                continue;
            }
            for name in stmt.external_writes() {
                self.bump(&name, depth);
            }
            if is_protocol(stmt) {
                self.bump(&Name::from(""), depth);
            }
            let settled: Vec<Name> = defines.into_iter().chain(stmt.local_decls()).collect();
            self.settle(&settled, depth, &marks);
            kept.push((rename_free(stmt, &self.alias), None));
        }
        Ok((kept, escaped, marks_here))
    }
    fn block(&mut self, stmt: &Arc<Statement>, depth: usize) -> Result<Placed> {
        let nested = stmt.nested();
        let members: Vec<Arc<Statement>> =
            nested.iter().flat_map(|child| child.iter_stmts()).collect();
        let mut writes: HashSet<Name> = members.iter().flat_map(|m| m.external_writes()).collect();
        for member in &members {
            // Storage a member updates in place is written on the back edge, as a buffer is.
            writes.extend(member.updates());
            if is_protocol(member) {
                writes.insert(Name::from(""));
            }
        }
        let is_cond = matches!(**stmt, Statement::Cond(_));
        if !is_cond {
            // A loop's write may precede a read on a back edge; a branch has no back edge.
            let mut sorted: Vec<&Name> = writes.iter().collect();
            sorted.sort();
            for name in sorted {
                self.bump(name, depth + 1);
            }
            // A state the block updates is read on the back edge too: a read ahead of its update reads the pass
            // before, so the state lives in the block, whichever scope around it updates the state as well (a
            // cooperative fold's combine after its loop).
            for child in &nested {
                for member in child.stmts() {
                    for name in updates_ahead(member) {
                        self.defined.insert(name, depth + 1);
                    }
                }
            }
        }
        let ctx = &self.ctx[depth];
        let trips = match &**stmt {
            Statement::Loop(l) => takes_a_trip(l, ctx),
            _ => false,
        };
        let scope = matches!(&**stmt, Statement::Loop(_));
        self.binders.push(stmt.binds_axes().into_iter().collect());
        self.floor
            .push(if scope { self.floor[depth] } else { depth + 1 });
        self.held
            .push(if trips { self.held[depth] } else { depth + 1 });
        self.ctx.push(inner_ctx(ctx, stmt));
        let entered = self.version.clone();
        let mut children: Vec<Walked> = Vec::new();
        for child in &nested {
            // Each child is its own scope, and each branch of a condition starts from the versions ahead of it.
            self.version = entered.clone();
            self.available.push(HashMap::new());
            let walked = self.walk(child, depth + 1)?;
            children.push(walked);
            self.available.pop();
        }
        self.version = entered;
        let mut up: Vec<(usize, Arc<Statement>)> = children
            .iter()
            .flat_map(|(_, escaped, _)| escaped.iter().cloned())
            .collect();
        if is_cond && children.iter().all(|(kept, _, _)| !kept.is_empty()) {
            up.extend(self.common(&mut children, depth));
        }
        self.binders.pop();
        self.floor.pop();
        self.held.pop();
        self.ctx.pop();
        let mut sorted: Vec<&Name> = writes.iter().collect();
        sorted.sort();
        for name in sorted {
            self.bump(name, depth);
        }
        let mut marks: Marks = BTreeSet::new();
        for (_, _, child_marks) in &children {
            marks.extend(child_marks.iter().cloned());
        }
        let shell = rename_free(
            &with_bodies(stmt, nested.iter().map(|_| Body::empty()).collect()),
            &self.alias,
        );
        let built = refilled(
            stmt,
            &shell,
            children
                .iter()
                .zip(&nested)
                .map(|((kept, _, _), child)| {
                    child.rebuilt(kept.iter().map(|(stmt, _)| stmt.clone()).collect())
                })
                .collect(),
        );
        // The states the block still holds: a nested block that escaped settled its own at the scope it moved to.
        let exported: Vec<Name> = built
            .nested()
            .iter()
            .flat_map(|child| child.defined_states().to_vec())
            .collect();
        let mut where_ = depth;
        if !Placer::stays(&built) {
            where_ = self.target(
                depth,
                &built,
                &free_names(&built).into_iter().collect(),
                &marks,
            );
        }
        self.settle(&exported, where_, &marks);
        let built = self.reductions_out(built, depth, where_, &mut up)?;
        if where_ < depth {
            up.push((where_, built));
            return Ok((None, up, marks));
        }
        Ok((Some(built), up, marks))
    }
    /// `built`, a loop placed at `where_`, less each reduction it folds that can stand further out: a reduction is
    /// placed as a value is, at the shallowest scope that binds what it reads. A loop that folds several holds
    /// them side by side (sibling reduce loops over one range are one loop) and moves no further than the one that
    /// reads most, so each of the others leaves it for `up`, in a loop of its own, the ones that read one another
    /// while they run as one. The loop keeps the one that reads most, and one a second loop folds too: that is one
    /// value computed twice (congruent states are one name), which leaves the body where nothing reads it.
    fn reductions_out(
        &mut self,
        built: Arc<Statement>,
        depth: usize,
        where_: usize,
        up: &mut Vec<(usize, Arc<Statement>)>,
    ) -> Result<Arc<Statement>> {
        let Statement::Loop(l) = &*built else {
            return Ok(built);
        };
        if !l.seed || built.has_side_effects() {
            return Ok(built);
        }
        let mut kept: Vec<Name> = Vec::new();
        let mut moved = false;
        for alone in reductions_apart(&built)? {
            let names: Vec<Name> = (alone.nested().iter())
                .flat_map(|body| body.escaping_states())
                .collect();
            let of = Body::new(vec![alone.clone()]);
            let members = of.iter_stmts();
            // What the reduction itself reads, not what the others of the loop do.
            let marks: Marks = (members.iter())
                .filter(|member| !matches!(***member, Statement::Accum(_)))
                .flat_map(|member| member.defines())
                .filter_map(|held| self.taint.get(&held))
                .flatten()
                .copied()
                .collect();
            let target = self.target(
                depth,
                &alone,
                &free_names(&alone).into_iter().collect(),
                &marks,
            );
            if target >= where_
                || !names.iter().all(|name| self.folded_once.contains(name))
                || Placer::stays(&alone)
            {
                kept.extend(names);
                continue;
            }
            // The loop it leaves keeps the statements both read, and may come to stand in a loop beside this
            // one: this one binds names of its own, so no later step takes one loop's names for the other's.
            let mut bound: Vec<Name> = of
                .definitions()
                .keys()
                .chain(of.axis_names())
                .filter(|held| !names.contains(held))
                .copied()
                .collect();
            bound.sort_unstable();
            let own: HashMap<Name, Name> = bound
                .into_iter()
                .map(|held| (held, fresh(&held, &mut self.spelled)))
                .collect();
            self.settle(&names, target, &marks);
            up.push((target, Statement::rename(&alone, &own)));
            moved = true;
        }
        Ok(match moved {
            true => with_bodies(&built, vec![l.body.cone(&kept)?]),
            false => built,
        })
    }
    /// Values both branches of a condition compute, with their operands held ahead of it, move ahead of it.
    fn common(&mut self, children: &mut [Walked], depth: usize) -> Vec<(usize, Arc<Statement>)> {
        let else_kept: Kept = children[1].0.clone();
        let mut in_else: HashMap<PlaceKey, usize> = HashMap::new();
        for (index, (_, key)) in else_kept.iter().enumerate() {
            if let Some(key) = key {
                in_else.entry(key.clone()).or_insert(index);
            }
        }
        let mut hoisted = Vec::new();
        let mut taken: HashSet<usize> = HashSet::new();
        let mut remaining = Vec::new();
        let mut bound: HashSet<Name> = HashSet::new();
        for (stmt, key) in children[0].0.clone() {
            let reads = Placer::reads(&stmt);
            // What reads a name the branch goes on binding, a sum it starts, stays with it.
            let stays = reads.iter().any(|name| bound.contains(name));
            let index = (key.as_ref().filter(|_| !stays)).and_then(|k| in_else.get(k).copied());
            if let (Some(key), Some(index)) = (&key, index)
                && !taken.contains(&index)
            {
                let where_ = self.target(depth, &stmt, &reads, &key.2);
                if where_ <= depth {
                    taken.insert(index);
                    for (other, own) in else_kept[index].0.defines().iter().zip(stmt.defines()) {
                        self.alias.insert(*other, own);
                    }
                    let defines = stmt.defines();
                    self.settle(&defines, where_, &key.2);
                    self.available[where_].insert(key.clone(), defines);
                    hoisted.push((where_, stmt));
                    continue;
                }
            }
            bound.extend(stmt.defines());
            remaining.push((stmt, key));
        }
        children[0].0 = remaining;
        children[1].0 = else_kept
            .iter()
            .enumerate()
            .filter(|(index, _)| !taken.contains(index))
            .map(|(_, (stmt, key))| (rename_free(stmt, &self.alias), key.clone()))
            .collect();
        hoisted
    }
}

/// Place every pure value once, at the shallowest loop scope on its consumers' path that binds its coordinates and
/// holds its operands; a second computation of a value a scope can already see reads the first instead.
pub fn place_values(body: &Body) -> Result<Body> {
    place_values_numbered(body, &value_numbers(body, &spelled_key, Chains::Flat))
}

/// [`place_values`] under `numbering`, the numbering of `body` with its buffers by name.
pub fn place_values_numbered(body: &Body, numbering: &Numbering) -> Result<Body> {
    let mut written: HashSet<Name> = HashSet::new();
    let mut updated: HashSet<Name> = HashSet::new();
    body.walk(&mut |here| {
        written.extend(here.stmt().external_writes());
        updated.extend(here.stmt().updates());
    });
    written.extend(updated.iter().copied());
    let mut updates: HashMap<Name, usize> = HashMap::new();
    for accum in body.accums() {
        if let Statement::Accum(a) = &**accum.stmt() {
            *updates.entry(a.name).or_default() += 1;
        }
    }
    let mut placer = Placer {
        folded_once: updates
            .into_iter()
            .filter_map(|(name, count)| (count == 1).then_some(name))
            .collect(),
        spelled: body
            .definitions()
            .keys()
            .chain(body.axis_names())
            .chain(body.ssa_uses())
            .chain(body.free())
            .copied()
            .collect(),
        updated,
        numbering,
        written,
        alias: HashMap::new(),
        defined: HashMap::new(),
        taint: HashMap::new(),
        version: HashMap::new(),
        version_depth: HashMap::new(),
        binders: vec![HashSet::new()],
        available: vec![HashMap::new()],
        floor: vec![0],
        held: vec![0],
        ctx: vec![SimplifyCtx::empty()],
    };
    let (kept, escaped, _) = placer.walk(body, 0)?;
    debug_assert!(escaped.is_empty());
    Ok(body.rebuilt(kept.into_iter().map(|(stmt, _)| stmt).collect()))
}

/// Whether `stmt`, or one under it, updates `name`: a copy taken ahead of it does not see the update.
/// Whether `l` is proved to take a trip under `ctx`: over its whole axis it does, and over a range where the end is past
/// the start wherever the coordinates around it are.
pub(super) fn takes_a_trip(l: &Loop, ctx: &SimplifyCtx) -> bool {
    let Range { start, end } = l.walk();
    l.range.is_none() || before(&start, &end, ctx)
}

/// Whether `start < end` wherever the coordinates are. A bound that is the largest or the smallest of sides is taken
/// side by side, and each difference is taken as one sum, so its two ends are read together: `maximum(0, i - 3) < i + 1`
/// holds.
fn before(start: &Expression, end: &Expression, ctx: &SimplifyCtx) -> bool {
    match (start.operation(), end.operation()) {
        (Some((Operation::Maximum, sides)), _) => sides.iter().all(|side| before(side, end, ctx)),
        (_, Some((Operation::Minimum, sides))) => sides.iter().all(|side| before(start, side, ctx)),
        (Some((Operation::Minimum, sides)), _) => sides.iter().any(|side| before(side, end, ctx)),
        (_, Some((Operation::Maximum, sides))) => sides.iter().any(|side| before(start, side, ctx)),
        _ => {
            let trips = Expression::binary(Operation::Subtract, end.clone(), start.clone());
            let trips = Affine::of(&trips, &|_| true).map_or(trips, |sum| sum.expression());
            trips.range(ctx).is_some_and(|trips| trips.lo >= 1)
        }
    }
}

fn updates(stmt: &Statement, name: Name) -> bool {
    let under = |body: &Body| body.stmts().iter().any(|inner| updates(inner, name));
    matches!(stmt, Statement::Accum(a) if a.name == name)
        || stmt.updates().contains(&name)
        || stmt.nested().iter().any(under)
}

/// The name a value is an alias of: the name itself, or the one operand of a copy.
fn alias_read(value: &Expression) -> Option<Name> {
    if let Some(name) = value.as_var() {
        return Some(*name);
    }
    match value.operation() {
        Some((op, args)) if op.info().copies && args.len() == 1 => args[0].as_var().copied(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elementwise::Operation;
    use crate::normalize::testing::*;
    use crate::normalize::written_out;

    /// A load stays in a loop that may take no trip, where it would read a cell no trip reads.
    #[test]
    fn a_read_stays_in_a_loop_that_may_take_no_trip() {
        let normal = text(
            &crate::normalize::normalize_body(&body(
                "for i in 0..2:
  for k in 0..i of 2:
    x = load X[9 - k - i, k]
    t <- minimum(t, x) over k
  O[i] = t",
            ))
            .unwrap(),
        );
        let lines: Vec<&str> = normal.lines().collect();
        let at = |held: &str| lines.iter().position(|line| line.contains(held)).unwrap();
        assert!(at("for a1") < at("load X"), "{normal}");
    }

    /// A loop over a window of keys, `maximum(0, i - 3)..i + 1`, takes a trip at every row, so a read of the row
    /// leaves it, as attention's maximum and sum leave the loop of the keys they are read in.
    #[test]
    fn a_read_leaves_a_window_that_always_takes_a_trip() {
        let normal = text(
            &crate::normalize::normalize_body(&body(
                "for i in 0..16:
  for k in maximum(0, i - 3)..i + 1 of 16:
    x = load X[i]
    y = load Y[k]
    p = x * y
    t <- add(t, p) over k
  O[i] = t",
            ))
            .unwrap(),
        );
        let lines: Vec<&str> = normal.lines().collect();
        let at = |held: &str| lines.iter().position(|line| line.contains(held)).unwrap();
        assert!(at("load X") < at("for a1"), "{normal}");
    }

    /// The names a value reads, sorted.
    fn reads(value: &Expression) -> Vec<String> {
        let mut out: Vec<String> = value.free_vars().iter().map(|n| n.to_string()).collect();
        out.sort();
        out
    }

    /// Whether `value` applies `op` at its root.
    fn applies(value: &Expression, op: Operation) -> bool {
        value.operation().is_some_and(|(applied, _)| applied == op)
    }

    fn placed(text: &str) -> Body {
        place_values(&body(text)).unwrap()
    }

    fn unchanged(text: &str) {
        let given = body(text);
        assert_eq!(place_values(&given).unwrap(), given, "{text}");
    }

    /// How many statements of `out`, at any depth, `matches` holds.
    fn count(out: &Body, matches: &dyn Fn(&Statement) -> bool) -> usize {
        let mut found = 0;
        out.walk(&mut |here| found += matches(here.stmt()) as usize);
        found
    }

    /// Two sums over one range stand in one loop under the columns, and one of them reads the row alone. It is
    /// placed at the rows, as a value that reads the row alone is, and the loop keeps the other.
    #[test]
    fn a_reduction_leaves_a_loop_that_folds_another_further_in() {
        let out = placed(
            "
      for i in 0..4:
        for j in 0..8:
          for k in 0..16:
            x = load X[i, k]
            w = load W[j, k]
            p = multiply(x, w)
            a <- add(a, p) over k
            b <- add(b, x) over k
          v = multiply(a, b)
          O[i, j] = v",
        );
        assert_eq!(
            text(&out),
            "for i in 0..4:
  for k__e0 in 0..16:
    x__e0 = load X[i, k__e0]
    b <- add(b, x__e0) over k__e0
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      w = load W[j, k]
      p = x * w
      a <- add(a, p) over k
    v = a * b
    O[i, j] = v"
        );
        // The loop it leaves may come to stand in a loop of one range beside it. Written out, that loop still reads
        // its own coordinate and the one around it: the kernel is the one with the sum written at the rows.
        let nested = "for i in 0..4:
  for j in 0..8:
    for k in 0..8:
      x = load X[i, k]
      w = load W[k, j]
      p = x * w
      a <- add(a, p) over k
      b <- add(b, x) over k
    v = a * b
    s <- add(s, v) over j
  O[i] = s";
        let at_the_rows = "for i in 0..4:
  for k in 0..8:
    x = load X[i, k]
    b <- add(b, x) over k
  for j in 0..8:
    for m in 0..8:
      y = load X[i, m]
      w = load W[m, j]
      p = y * w
      a <- add(a, p) over m
    v = a * b
    s <- add(s, v) over j
  O[i] = s";
        let written = written_out(&body(nested)).unwrap();
        assert_eq!(written, written_out(&body(at_the_rows)).unwrap());
        assert!(
            text(&written).contains("load W[a3, a2]"),
            "{}",
            text(&written)
        );
        // A sum of sums leaves with the sums it folds: the loop over the groups holds two sums of the same inner
        // loop, and the one that reads the row alone is placed at the rows with its own copy of what it folds.
        let out = placed(
            "
      for i in 0..4:
        for j in 0..8:
          for c in 0..6:
            for k in 0..16:
              x = load X[i, c, k]
              w = load W[j, c, k]
              a <- add(a, x) over k
              b <- add(b, w) over k
            p = multiply(a, a)
            q = multiply(a, b)
            s <- add(s, p) over c
            t <- add(t, q) over c
          v = multiply(s, t)
          O[i, j] = v",
        );
        let spelled = text(&out);
        let (rows, columns) = spelled.split_once("for j in 0..8:").unwrap();
        assert!(
            rows.contains("s <- add(s, ") && !rows.contains("load W["),
            "{spelled}"
        );
        assert!(
            columns.contains("t <- add(t, ") && !columns.contains("s <- add("),
            "{spelled}"
        );
        // A sum another statement reads while it runs stays where that statement is, and so does the only one.
        unchanged(
            "
      for i in 0..4:
        for j in 0..8:
          for k in 0..16:
            x = load X[i, k]
            b <- add(b, x) over k
            w = load W[j, k]
            p = multiply(b, w)
            a <- add(a, p) over k
          O[i, j] = a",
        );
    }

    /// A vector load's lanes are four values: the products of each lane stay four.
    #[test]
    fn the_lanes_of_one_load_are_values_apart() {
        let out = placed(
            "
      for i in 0..4:
        x0, x1, x2, x3 = load X[i]
        y0 = multiply(x0, 2.0)
        y1 = multiply(x1, 2.0)
        y2 = multiply(x2, 2.0)
        y3 = multiply(x3, 2.0)
        O[i, 0] = y0
        O[i, 1] = y1
        O[i, 2] = y2
        O[i, 3] = y3
            ",
        );
        assert_eq!(
            count(&out, &|s| matches!(s, Statement::Assign(_))),
            4,
            "{}",
            text(&out)
        );
    }

    /// Two accumulators seeded alike ahead of an unseeded loop hold two values inside it from the second step on:
    /// what reads them there reads the step before, not the seed.
    #[test]
    fn a_seeded_state_is_read_inside_its_loop_as_the_step_before() {
        let out = placed(
            "
      for r in 0..4:
        init f32 m1 = -1e+30
        init f32 m2 = -1e+30
        for k in 0..16 seed=false:
          s = load S[r, k]
          t = load T[r, k]
          g1 = maximum(m1, s)
          g2 = maximum(m2, s)
          W1[r, k] = g1
          W2[r, k] = g2
          m1 <- maximum(m1, s) over k
          m2 <- maximum(m2, t) over k
            ",
        );
        assert_eq!(
            count(&out, &|s| matches!(s, Statement::Assign(_))),
            2,
            "{}",
            text(&out)
        );
    }

    /// A value that reads an accumulator alone, ahead of its update, stays in the loop that folds it where the scope
    /// around the loop updates the accumulator too, as a cooperative fold's combine does after its loop. Placed at
    /// that outer update's scope it stood ahead of the loop, read once what the loop folds every pass, and left the
    /// scope with no order: the loop binds the accumulator and reads the value.
    #[test]
    fn a_read_of_an_accumulator_stays_in_its_loop_under_an_outer_update() {
        unchanged(
            "
      for r in 0..4:
        for k in 0..16:
          v = load X[r, k]
          wide = exp(peak)
          g = maximum(v, wide)
          W[r, k] = g
          peak <- maximum(peak, v) over k
        peak <- maximum(peak, 0.0) over r
        O[r] = peak
            ",
        );
    }

    /// A barrier pins the loop that holds it, and a value read after that loop is placed where it is read.
    #[test]
    fn a_loop_that_holds_a_barrier_stays_and_bounds_nothing_below_it() {
        let given = "
      for r in 0..4:
        init f32 acc = 0
        for k in 0..16 seed=false:
          x = load X[k]
          acc <- add(acc, x) over k
          Sync
        y = add(acc, 1.0)
        O[r] = y
            ";
        let out = placed(given);
        assert_eq!(loop_axes(&out), ["r"], "{}", text(&out));
        assert_eq!(count(&out, &|s| matches!(s, Statement::Sync(_))), 1);
    }

    /// A statement that updates a name in place reads the value it held: two MMAs of one product into two
    /// accumulators that held two values are two values.
    #[test]
    fn a_name_updated_in_place_keys_the_value_it_read() {
        let given = body(
            "
      RegFragment(name=c1, role=c, dtype=f32)
      RegFragment(name=c2, role=c, dtype=f32)
      LdmatrixLoad(frag=a, src_buffer=A, src_index=(0, 0), role=a, ldm=16)
      LdmatrixLoad(frag=b, src_buffer=B, src_index=(0, 0), role=b, ldm=8)
      LdmatrixLoad(frag=b2, src_buffer=B2, src_index=(0, 0), role=b, ldm=8)
      MmaSyncPtx(c_frag=c2, a_frag=a, b_frag=b2, shape=(16, 8, 16))
      MmaSyncPtx(c_frag=c1, a_frag=a, b_frag=b, shape=(16, 8, 16))
      MmaSyncPtx(c_frag=c2, a_frag=a, b_frag=b, shape=(16, 8, 16))
            ",
        );
        let numbering = crate::numbering::value_numbers(
            &given,
            &crate::numbering::spelled_key,
            crate::numbering::Chains::Flat,
        );
        let number = |index: usize| {
            numbering.numbers[numbering.ordinal(&given.at(index))]
                .clone()
                .map(|v| v.0)
        };
        assert_ne!(number(6), number(7));
    }

    /// What the whole driver leaves of `text`.
    fn normalized(text: &str) -> Body {
        written_out(&body(text)).unwrap()
    }

    /// The normal form of a fresh body of `out`'s statements, which no cache on `out` answers.
    fn renormalized(out: &Body) -> Body {
        written_out(&Body::new(out.stmts().to_vec())).unwrap()
    }

    /// The one value a scalar write stores.
    fn written(stmt: &Statement) -> &Name {
        match stmt {
            Statement::Write(write) if write.values.len() == 1 => &write.values[0],
            _ => panic!("not a scalar write: {}", stmt.ty()),
        }
    }

    /// The first name of every load in the tree, pre-order.
    fn load_names(body: &Body) -> Vec<String> {
        body.loads()
            .iter()
            .filter_map(|here| match &**here.stmt() {
                Statement::Load(l) => Some(l.names[0].to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn typed_copy_is_a_cast_not_an_alias() {
        unchanged("f32 wide = copy(narrow)");
    }

    /// A copy of a running state taken ahead of its update is the state before it, not after.
    #[test]
    fn a_copy_of_a_state_ahead_of_its_update_stays() {
        unchanged(
            "for i in 0..8:
  x = load X[i]
  p = copy(s)
  s <- add(s, x) over i
  O[i] = p",
        );
    }

    #[test]
    fn copy_aliases_do_not_leak_between_sibling_scopes() {
        let out = placed(
            "
      for i in 0..4:
        x = load A[i]
        y = copy(x)
        OA[i] = y
      for i in 0..4:
        x = load B[i]
        y = exp(x)
        OB[i] = y
            ",
        );
        assert_eq!(stmt_text(&inner(&out.stmts()[1]).stmts()[1]), "y = exp(x)");
    }

    #[test]
    fn rename_free_and_placement_reach_nested_statements() {
        for depth in [2, 24] {
            let mut spelled = String::from(
                "if outer:\n  shadow = exp(outer)\n  left[] = shadow\nelse:\n  right[] = outer",
            );
            for level in 0..depth {
                spelled = format!("for i{level} in 0..4:\n{}", indented(&spelled));
            }
            let alias = HashMap::from([
                (Name::from("outer"), Name::from("renamed")),
                (Name::from("shadow"), Name::from("wrong")),
            ]);
            let renamed = rename_free(&body(&spelled).stmts()[0], &alias);
            let eliminated = placed(&format!(
                "outer = copy(renamed)\nshadow = copy(wrong)\n{spelled}"
            ))
            .stmts()[0]
                .clone();
            for result in [renamed, eliminated] {
                let nest = Body::new(vec![result]);
                let branches = nest.of_types(&[StatementType::Cond]);
                let Statement::Cond(branch) = &**branches[0].stmt() else {
                    unreachable!()
                };
                assert_eq!(branch.cond.text(), "renamed");
                assert_eq!(text(&branch.body), "shadow = exp(renamed)\nleft[] = shadow");
                assert_eq!(text(&branch.else_body), "right[] = renamed");
            }
        }
    }

    #[test]
    fn cse_shares_selections_and_their_downstream_cones() {
        let out = placed(
            "
      let `zero` = 0
      let other_zero = 0
      left = select:
        x when p
        `zero` when 1
      right = select:
        x when p
        other_zero when 1
      a = exp(left)
      b = exp(right)
      out[0] = b
            ",
        );
        assert_eq!(statement_types(&out), ["Let", "Select", "Assign", "Write"]);
        let Statement::Write(write) = &*out.stmts()[3] else {
            unreachable!()
        };
        assert_eq!(strs(&write.values), ["a"]);
    }

    #[test]
    fn cse_selection_predicates_observe_rebound_coordinates() {
        unchanged(
            "
      a = select:
        x when k
        y when 1
      for k in 0..4:
        b = select:
          x when k
          y when 1
        out[k] = b
            ",
        );
    }

    #[test]
    fn cse_does_not_drop_repeated_accumulator_updates() {
        unchanged(
            "
      for k in 0..8:
        sum <- add(sum, x) over k
        sum <- add(sum, x) over k
            ",
        );
    }

    #[test]
    fn cse_does_not_alias_distinct_unseeded_accumulators() {
        unchanged(
            "
      for k in 0..8 seed=false:
        left <- add(left, x) over k
        right <- add(right, x) over k
            ",
        );
    }

    #[test]
    fn cse_partial_state_changes_invalidate_dependent_values() {
        unchanged(
            "
      for k in 0..8:
        before = exp(sum)
        sum <- add(sum, x) over k
        after = exp(sum)
        out[k] = after
            ",
        );
    }

    #[test]
    fn cse_nested_state_changes_invalidate_enclosing_values() {
        unchanged(
            "
      before = exp(sum)
      for k in 0..4 seed=false:
        sum <- add(sum, x) over k
      after = exp(sum)
      out[0] = after
            ",
        );
    }

    #[test]
    fn cse_does_not_reuse_a_staged_load_assignment() {
        unchanged("value = load x[0]\nvalue = load x[0] carried=load");
    }

    #[test]
    fn cse_removes_repeated_copies_of_one_binding() {
        let out = placed(
            "
      value = load x[0]
      first[0] = value
      value = load x[0]
      second[0] = value
            ",
        );
        assert_eq!(
            text(&out),
            "value = load x[0]\nfirst[0] = value\nsecond[0] = value"
        );
    }

    #[test]
    fn cse_never_aliases_a_value_to_an_overwritten_representative() {
        unchanged(
            "
      value = load x[0]
      copy = load x[0]
      value = load y[0]
      out[0] = copy
            ",
        );
        unchanged("value = exp(value)\nvalue = exp(value)");
    }

    #[test]
    fn cse_does_not_merge_reductions_with_distinct_explicit_seeds() {
        unchanged(
            "
      init f32 left = 0
      init f32 right = 1
      for k in 0..8:
        left <- add(left, x)
        right <- add(right, x)
            ",
        );
    }

    #[test]
    fn common_branch_load_cannot_cross_a_write_on_either_path() {
        let read = "  value = load x[0]\n  out[0] = value\n";
        let write = "  x[0] = replacement\n";
        for (left, right) in [
            (format!("{write}{read}"), read.to_string()),
            (read.to_string(), format!("{write}{read}")),
        ] {
            unchanged(&format!("if predicate:\n{left}else:\n{right}"));
        }
    }

    #[test]
    fn dedup_loads_closes_commutative_chains_after_aliasing() {
        // An alias that reverses sorted operands must not hide the rest of a duplicate chain.
        let out = placed(
            "
      z = load X[0]
      a = load X[0]
      m = load Y[0]
      z1 = multiply(m, z)
      a1 = multiply(a, m)
      z2 = add(m, z1)
      a2 = add(a1, m)
      left = subtract(m, z1)
      right = subtract(a1, m)
      O[0] = a2
      L[0] = left
      R[0] = right
            ",
        );
        let assigned: Vec<&str> = out
            .stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Assign(a) => Some(&*a.name),
                _ => None,
            })
            .collect();
        assert_eq!(assigned, ["z1", "z2", "left", "right"]);
        let n = out.len();
        assert_eq!(stmt_text(&out.stmts()[n - 4]), "right = z1 - m");
        assert_eq!(stmt_text(&out.stmts()[n - 3]), "O[0] = z2");
        assert_eq!(place_values(&out).unwrap(), out);
    }

    #[test]
    fn dedup_loads_still_rewires_an_inner_use_of_the_dropped_name() {
        // The loop only reads the dropped name, so the alias must reach inside.
        let out = placed(
            "
      in0 = load const[0]
      in1 = load const[0]
      for a in 0..4:
        v = add(in0, in1)
            ",
        );
        assert_eq!(load_names(&out), ["in0"]);
        let assigns: Vec<String> = out
            .iter_stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Assign(_)))
            .map(stmt_text)
            .collect();
        assert_eq!(assigns, ["v = in0 + in0"]);
    }

    #[test]
    fn cse_reuses_a_dominating_read_until_the_write_on_that_branch() {
        let out = placed(
            "
      old = load x[0]
      if p:
        before = load x[0]
        out[0] = before
        x[0] = replacement
        after = load x[0]
        new[0] = after
            ",
        );
        assert_eq!(
            stmt_text(&inner(&out.stmts()[1]).stmts()[0]),
            "out[0] = old"
        );
        assert_eq!(load_names(&out), ["old", "after"]);
    }

    #[test]
    fn dedup_loads_rewires_every_vector_lane() {
        let out = placed(
            "
      x0, x1 = load X[0]
      y0, y1 = load X[0]
      sum = add(y0, y1)
            ",
        );
        assert_eq!(text(&out), "x0, x1 = load X[0]\nsum = x0 + x1");
    }

    #[test]
    fn dedup_loads_invalidates_a_read_after_writing_its_buffer() {
        let out = placed(
            "
      old = load B[0]
      replacement = load R[0]
      B[0] = replacement
      new = load B[0]
      O[0] = new
            ",
        );
        let from_b: Vec<&str> = out
            .stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Load(l) if &*l.input == "B" => Some(&*l.names[0]),
                _ => None,
            })
            .collect();
        assert_eq!(from_b, ["old", "new"]);
    }

    #[test]
    fn dedup_loads_does_not_reuse_a_read_across_a_loop_that_writes_its_buffer() {
        let out = placed(
            "
      before = load B[0]
      for a in 0..4:
        current = load B[0]
        B[0] = current
            ",
        );
        assert_eq!(
            stmt_text(&inner(&out.stmts()[1]).stmts()[0]),
            "current = load B[0]"
        );
    }

    /// One of two reductions of a loop reads a buffer the body stores, so it stays inside the loop of the store. The
    /// other reads none, and leaves for the scope that binds what it reads.
    #[test]
    fn a_reduction_leaves_a_loop_whose_other_reads_what_the_body_stores() {
        let out = text(&placed(
            "
for t in 0..8:
  for i in 0..2:
    for k in 0..2:
      a = load w[i, k]
      b = load s[1 <= t ? t - 1 : 0, k]
      c = load x[t, k]
      m = a * b
      p <- add(p, m) over k
      q <- add(q, c) over k
    v = p + q
    s[t, i] = v
",
        ));
        let (apart, inner) = (out.find("q <- add"), out.find("for i in"));
        assert!(apart.is_some() && apart < inner, "{out}");
    }

    #[test]
    fn hoists_invariant_load_above_loop() {
        let out = placed(
            "
      for a in 0..4:
        x = load X[]
        o[a] = x
            ",
        );
        assert_eq!(statement_types(&out), ["Load", "Loop"]);
        assert_eq!(load_names(&out), ["x"]);
        assert_eq!(axis(&out.stmts()[1]), "a");
        assert_eq!(statement_types(&inner(&out.stmts()[1])), ["Write"]);
    }

    #[test]
    fn hoists_inner_loop_and_consumer_together() {
        // An inner reduce loop invariant in the outer axis and the statement that consumes its accumulator move
        // above the outer loop together: hoisting only the consumer would leave it reading an accumulator still
        // defined inside the outer loop's body.
        let out = placed(
            "
      for a in 0..4:
        for b in 0..8:
          xb = load X[b]
          acc <- add(acc, xb)
        v = exp(acc)
        out[a] = v
            ",
        );
        assert_eq!(
            statement_types(&out),
            ["Loop", "Assign", "Loop"],
            "{}",
            text(&out)
        );
        assert_eq!(axis(&out.stmts()[0]), "b");
        assert_eq!(stmt_text(&out.stmts()[1]), "v = exp(acc)");
        assert_eq!(axis(&out.stmts()[2]), "a");
        assert_eq!(statement_types(&inner(&out.stmts()[2])), ["Write"]);
        assert_eq!(accum_names(&inner(&out.stmts()[0])), ["acc"]);
    }

    #[test]
    fn keeps_inner_loop_when_it_references_outer_axis() {
        let out = placed(
            "
      for a in 0..4:
        for b in 0..8:
          xab = load X[a, b]
          acc <- add(acc, xab)
        out[a] = acc
            ",
        );
        assert_eq!(loop_axes(&out), ["a"]);
        assert_eq!(loop_axes(&inner(&out.stmts()[0])), ["b"]);
    }

    #[test]
    fn hoists_invariant_load_above_strided_loop() {
        // A strided loop binds a sequential axis the way a loop does, so it partitions its body the same way.
        let out = placed(
            "
      for a in 0..4 step 1:
        x = load X[]
        o[a] = x
            ",
        );
        assert_eq!(statement_types(&out), ["Load", "Loop"]);
        assert_eq!(load_names(&out), ["x"]);
        assert_eq!(axis(&out.stmts()[1]), "a");
        assert_eq!(statement_types(&inner(&out.stmts()[1])), ["Write"]);
    }

    #[test]
    fn hoists_inner_strided_loop_and_consumer_together() {
        let out = placed(
            "
      for a in 0..4:
        for b in 0..8 step 1:
          xb = load X[b]
          acc <- add(acc, xb)
        v = exp(acc)
        out[a] = v
            ",
        );
        assert_eq!(
            statement_types(&out),
            ["Loop", "Assign", "Loop"],
            "{}",
            text(&out)
        );
        assert_eq!(axis(&out.stmts()[0]), "b");
        assert_eq!(stmt_text(&out.stmts()[1]), "v = exp(acc)");
        assert_eq!(axis(&out.stmts()[2]), "a");
        assert_eq!(statement_types(&inner(&out.stmts()[2])), ["Write"]);
    }

    #[test]
    fn does_not_hoist_block_containing_write() {
        // The inner loop reads nothing of the outer axis but holds a write: hoisting it would change how often the
        // write happens, so it stays.
        let out = placed(
            "
      for a in 0..4:
        for b in 0..8:
          xb = load X[b]
          scratch[b] = xb
        out[a] = xb
            ",
        );
        assert_eq!(loop_axes(&out), ["a"]);
        assert_eq!(loop_axes(&inner(&out.stmts()[0])), ["b"]);
    }

    /// A block that updates a sum seeded ahead of it stays with the seed, though it reads nothing of the loop's axis:
    /// a branch, a branch in a branch, a loop that does not seed, one around a branch. So does one seeded outside the
    /// loop, whose every pass adds, and what reads the sum ahead of it.
    #[test]
    fn a_block_that_updates_a_sum_seeded_ahead_of_it_stays() {
        for block in [
            "
          if a + 1 < 6:
            next = load X[a + 1]
            acc <- add(acc, next)",
            "
          if a < 4:
            if 0 < a:
              next = load X[a + 1]
              acc <- add(acc, next)",
            "
          for k in 0..3 seed=false:
            next = load Y[a, k]
            acc <- add(acc, next)",
            "
          for k in 0..3 seed=false:
            if k < 2:
              next = load Y[a, k]
              acc <- add(acc, next)",
        ] {
            unchanged(&format!(
                "
      for a in 0..5:
        first = load X[a]
        for b in 0..6:
          init f32 acc = 0.0
          acc <- add(acc, first){block}
          out[a, b] = acc"
            ));
            unchanged(&format!(
                "
      for a in 0..5:
        init f32 acc = 0.0
        for b in 0..6 seed=false:
          before = exp(acc)
          out[a, b] = before{block}
        total[a] = acc"
            ));
        }
    }

    /// A branch that seeds the sum it updates holds all of it, and moves as a value does.
    #[test]
    fn a_branch_that_seeds_its_own_sum_moves() {
        let out = placed(
            "
      for a in 0..5:
        for b in 0..6:
          if a + 1 < 6:
            init f32 acc = 0.0
            first = load X[a]
            acc <- add(acc, first)
            next = load X[a + 1]
            acc <- add(acc, next)
          out[a, b] = a
            ",
        );
        assert_eq!(statement_types(&inner(&out.stmts()[0])), ["Cond", "Loop"]);
    }

    /// A loop that seeds starts every sum its body holds, also one a branch in it updates and one that names a loop
    /// further out among its axes: it leaves the loop it reads nothing of.
    #[test]
    fn a_loop_that_seeds_a_sum_moves_with_it() {
        for (block, axes) in [
            (
                "if j < 2:\n              x = load X[a, j]\n              acc <- add(acc, x)",
                "j",
            ),
            ("x = load X[a, j]\n            acc <- add(acc, x)", "b, j"),
        ] {
            let out = placed(&format!(
                "
      for a in 0..5:
        for b in 0..6:
          for j in 0..3:
            {block} over {axes}
          out[a, b] = acc"
            ));
            assert_eq!(loop_axes(&inner(&out.stmts()[0])), ["j", "b"]);
        }
    }

    #[test]
    fn hoist_keeps_a_read_of_a_buffer_the_loop_writes() {
        // Axis-invariance alone earns no hoist: a read behind a write to its own buffer stays, and so does a second
        // read of that buffer behind a barrier, where another thread's write of it lands. A read of a buffer nothing
        // in the body writes holds one value on either side of the barrier, and moves.
        let out = placed(
            "
      for i in 0..4:
        O[0] = one
        back = load O[0]
        Sync
        again = load O[0]
        staged = load S[0]
        P[i] = back
        Q[i] = staged
        R[i] = again
            ",
        );
        assert_eq!(statement_types(&out), ["Load", "Loop"]);
        assert_eq!(
            statement_types(&inner(&out.stmts()[1])),
            ["Write", "Load", "Sync", "Load", "Write", "Write", "Write"]
        );
    }

    #[test]
    fn a_slab_an_async_copy_fills_is_read_behind_its_barrier() {
        // The copy is the slab's only writer and its bytes land at the wait's barrier: a drain behind the barrier
        // reads the chunk, and neither moves out of the chunk loop nor shares a read ahead of the barrier.
        let out = placed(
            "
      Smem(name=slab, extents=(8))
      early = load slab[0]
      E[0] = early
      for k in 0..4:
        CpAsyncCopy(smem=slab, smem_index=(0), src=X, src_index=(k), nbytes=16)
        CpAsyncWait
        Sync
        x = load slab[0]
        O[k] = x
            ",
        );
        let chunk = inner(out.stmts().last().unwrap());
        assert_eq!(
            statement_types(&chunk),
            ["CpAsyncCopy", "CpAsyncWait", "Sync", "Load", "Write"]
        );
    }

    /// The optimized form of a round that fills `slab` with `fill`, reads it, and fills `slab[0]` again before it
    /// reads it once more.
    fn refilled_round(fill: &str) -> Body {
        let fill: String = fill
            .lines()
            .map(|line| format!("        {line}\n"))
            .collect();
        let given = format!(
            "
      Smem(name=slab, extents=(8))
      for r in 0..4:
{fill}        CpAsyncWait
        Sync
        x = load slab[0]
        O[r] = x
        Sync
        CpAsyncCopy(smem=slab, smem_index=(0), src=X, src_index=(r), nbytes=16)
        CpAsyncWait
        Sync
        y = load slab[0]
        P[r] = y
        Sync
"
        );
        crate::normalize::optimize_uncached(&body(&given)).unwrap()
    }

    /// A fill that reads nothing of the round still writes the slab the round writes again, so it stays in the round:
    /// out of it, every round but the first would read what the last one left.
    fn stays_in_the_round(fill: &str) {
        let out = refilled_round(fill);
        assert_eq!(statement_types(&out), ["Smem", "Loop"], "{}", text(&out));
        let round = inner(&out.stmts()[1]);
        assert_eq!(text(&round.slice(0, 1)), fill.trim_end(), "{}", text(&out));
    }

    #[test]
    fn a_loop_of_async_copies_stays_in_the_round_that_fills_its_slab_again() {
        stays_in_the_round(
            "for c in 0..2:\n  CpAsyncCopy(smem=slab, smem_index=(c), src=X, src_index=(c), nbytes=16)",
        );
    }

    #[test]
    fn a_guarded_loop_of_async_copies_stays_in_the_round() {
        stays_in_the_round(
            "if thread_idx.x < 32:\n  for c in 0..2:\n    CpAsyncCopy(smem=slab, smem_index=(c), src=X, src_index=(c), nbytes=16)",
        );
    }

    /// A TMA load, bare and as the kernel lowering writes it, under a test for one thread.
    #[test]
    fn a_loop_of_tma_loads_stays_in_the_round() {
        stays_in_the_round(
            "for c in 0..2:\n  TmaLoad(smem=slab, smem_index=(c), desc=d, coords=(c), mbar=mb)",
        );
        stays_in_the_round(
            "for c in 0..2:\n  if 0 == thread_idx.x:\n    TmaLoad(smem=slab, smem_index=(c), desc=d, coords=(c), mbar=mb)",
        );
    }

    #[test]
    fn a_loop_of_fragment_stores_stays_in_the_round() {
        stays_in_the_round(
            "for c in 0..2:\n  RegStore(dst_buffer=slab, dst_index=(c), frag=f, shape=(16, 8, 16))",
        );
    }

    /// A read of the slab reads nothing of the round, but stands behind a fill of it in the round, so it stays there:
    /// its version of the slab is the one the round's fill wrote.
    #[test]
    fn a_read_of_a_slab_stays_in_the_loop_that_fills_it() {
        for fill in [
            "for c in 0..2:\n  CpAsyncCopy(smem=slab, smem_index=(c), src=X, src_index=(r, c), nbytes=16)",
            "for c in 0..2:\n  if 0 == thread_idx.x:\n    TmaLoad(smem=slab, smem_index=(c), desc=d, coords=(r, c), mbar=mb)",
        ] {
            let fill: String = fill
                .lines()
                .map(|line| format!("        {line}\n"))
                .collect();
            let given = format!(
                "
      Smem(name=slab, extents=(8))
      for r in 0..4:
{fill}        CpAsyncWait
        Sync
        x = load slab[0]
        O[r] = x
        Sync
"
            );
            let out = crate::normalize::optimize_uncached(&body(&given)).unwrap();
            assert_eq!(statement_types(&out), ["Smem", "Loop"], "{}", text(&out));
            assert_eq!(
                statement_types(&inner(&out.stmts()[1])),
                ["Loop", "CpAsyncWait", "Sync", "Load", "Write", "Sync"],
                "{}",
                text(&out)
            );
        }
    }

    /// Two reads of one cell with a fill of the cell between them are two values, whatever spells the fill.
    #[test]
    fn two_reads_of_a_cell_are_two_values_across_a_fill_of_it() {
        for fill in [
            "CpAsyncCopy(smem=slab, smem_index=(0), src=X, src_index=(1), nbytes=16)",
            "for c in 0..2:\n  CpAsyncCopy(smem=slab, smem_index=(c), src=X, src_index=(c), nbytes=16)",
            "if 0 == thread_idx.x:\n  TmaLoad(smem=slab, smem_index=(0), desc=d, coords=(1), mbar=mb)",
            "for c in 0..2:\n  RegStore(dst_buffer=slab, dst_index=(c), frag=f, shape=(16, 8, 16))",
        ] {
            let fill: String = fill.lines().map(|line| format!("      {line}\n")).collect();
            let out = crate::normalize::optimize_uncached(&body(&format!(
                "
      Smem(name=slab, extents=(8))
      x = load slab[0]
      O[0] = x
{fill}      y = load slab[0]
      P[0] = y
"
            )))
            .unwrap();
            let loads = count(&out, &|stmt| matches!(stmt, Statement::Load(_)));
            assert_eq!(loads, 2, "{}", text(&out));
        }
    }

    #[test]
    fn a_value_of_unwritten_storage_is_shared_across_a_barrier() {
        // A cooperative reduce reads its row ahead of the combine's barrier and its projection reads it again
        // behind it: the row is no storage the kernel writes, so the second read is the first.
        let out = placed(
            "
      x = load X[0]
      y = multiply(x, 2.0)
      O[0] = y
      Sync
      x2 = load X[0]
      y2 = multiply(x2, 2.0)
      P[0] = y2
            ",
        );
        assert_eq!(
            statement_types(&out),
            ["Load", "Assign", "Write", "Sync", "Write"]
        );
    }

    #[test]
    fn escaped_reduce_loop_keeps_its_state_at_the_scope_it_moved_to() {
        // An invariant reduce loop two scopes down moves to the top. The loops it left no longer hold its state,
        // so they must not settle it at their own scope: the read of `accc` inside `b` would otherwise pin the `a`
        // loop below its own scope and the read of `acca` after it would index a scope that does not exist. The
        // shape is a GDN decoder layer's fused normalization (Qwen3.5-9B, layer 0).
        let out = placed(
            "
      z = load Z[]
      for a in 0..4:
        for b in 0..4:
          for c in 0..4:
            accc <- add(accc, z)
          x = load X[a, b]
          v1 = add(accc, x)
          accb <- add(accb, v1)
        acca <- add(acca, accb)
      v3 = exp(acca)
      Y[] = v3
            ",
        );
        assert_eq!(
            statement_types(&out),
            ["Load", "Loop", "Loop", "Assign", "Write"],
            "{}",
            text(&out)
        );
        assert_eq!(axis(&out.stmts()[1]), "c");
        assert_eq!(axis(&out.stmts()[2]), "a");
        let inner_b = inner(&inner(&out.stmts()[2]).stmts()[0]);
        assert!(inner_b.stmts().iter().any(
            |stmt| matches!(&**stmt, Statement::Assign(a) if reads(&a.value) == ["accc", "x"])
        ));
    }

    #[test]
    fn normalization_dedups_loads_and_rewires_gather_indices() {
        let out = normalized(
            "
      for a in 0..4:
        idx0 = load indices[a]
        idx1 = load indices[a]
        x0 = load values[idx0]
        x1 = load values[idx1]
        sum = add(x0, x1)
        out[a] = sum
            ",
        );
        assert_eq!(out.len(), 1, "{}", text(&out));
        let looped = inner(&out.stmts()[0]);
        let loads: Vec<String> = looped
            .stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Load(_)))
            .map(stmt_text)
            .collect();
        assert_eq!(loads, ["in0 = load indices[a0]", "in1 = load values[in0]"]);
        assert_eq!(stmt_text(&looped.stmts()[looped.len() - 2]), "v0 = 2 * in1");
    }

    #[test]
    fn normalization_keeps_the_values_of_hoisted_shadowed_loads() {
        // Motion preserves lexical bindings before CSE merges equal loads.
        for inner_input in ["x", "y"] {
            let out = normalized(&format!(
                "
        value = load x[0]
        for i in 0..4:
          value = load {inner_input}[0]
          inner[i] = value
        outer[0] = value
                "
            ));
            let loads: HashMap<Name, Name> = out
                .stmts()
                .iter()
                .filter_map(|stmt| match &**stmt {
                    Statement::Load(load) => Some((load.names[0], load.input)),
                    _ => None,
                })
                .collect();
            let writes: HashMap<Name, Name> = out
                .writes()
                .iter()
                .filter_map(|here| match &**here.stmt() {
                    Statement::Write(write) => Some((write.output, *written(here))),
                    _ => None,
                })
                .collect();
            assert_eq!(&*loads[&writes[&Name::new("outer")]], "x");
            assert_eq!(&*loads[&writes[&Name::new("inner")]], inner_input);
            assert_eq!(loads.len(), if inner_input == "x" { 1 } else { 2 });
            assert_eq!(renormalized(&out), out);
        }
    }

    #[test]
    fn normalization_closes_simplification_cse_and_invariant_motion() {
        // An equal gather index exposes a constant predicate, then an invariant shared cone.
        let out = normalized(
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
        );
        assert!(
            out.stmts().iter().any(
                |stmt| matches!(&**stmt, Statement::Assign(a) if applies(&a.value, Operation::Exp))
            ),
            "{}",
            text(&out)
        );
        assert_eq!(renormalized(&out), out);
    }

    #[test]
    fn cse_factors_common_branch_cones_without_speculation() {
        let branch = |prefix: &str, extra: &str| {
            indented(&format!(
                "{prefix}i = load indices[0]\n{prefix}x = load x[{prefix}i]\n{prefix}v = exp({prefix}x)\n\
                 {prefix}only = load {extra}[0]\n{prefix}out = add({prefix}v, {prefix}only)\nout[0] = {prefix}out"
            ))
        };
        let out = normalized(&format!(
            "if predicate:\n{}\nelse:\n{}",
            branch("a", "left"),
            branch("b", "right")
        ));
        assert_eq!(
            statement_types(&out),
            ["Load", "Load", "Assign", "Cond"],
            "{}",
            text(&out)
        );
        let Statement::Assign(shared) = &*out.stmts()[2] else {
            unreachable!()
        };
        assert!(applies(&shared.value, Operation::Exp));
        for arm in out.stmts()[3].nested() {
            assert_eq!(statement_types(&arm), ["Load", "Assign", "Write"]);
            let Statement::Assign(sum) = &*arm.stmts()[1] else {
                unreachable!()
            };
            assert!(sum.value.free_vars().contains(&shared.name));
        }
        assert_eq!(renormalized(&out), out);
    }

    #[test]
    fn normalized_quotient_addresses_fuse_and_share_the_whole_reduction() {
        let reduction = |axis: &str, name: &str, nested: bool| {
            let index = if nested {
                format!("{axis} / 128 / 2")
            } else {
                format!("{axis} / 256")
            };
            format!(
                "for {axis} in 0..1024:\n  {name}x = load x[{index}]\n  {name}v = exp({name}x)\n  \
                 {name} <- add({name}, {name}v) over {axis}"
            )
        };
        let out = normalized(&format!(
            "{}\n{}\nout[0] = right\nother[0] = left",
            reduction("i", "left", true),
            reduction("j", "right", false)
        ));
        assert_eq!(out.loads().len(), 1, "{}", text(&out));
        assert_eq!(out.accums().len(), 1, "{}", text(&out));
        // `x` is read at the quotient alone: the loop and the loop of its remainder.
        assert_eq!(out.loops().len(), 2, "{}", text(&out));
        let n = out.len();
        assert_eq!(written(&out.stmts()[n - 1]), written(&out.stmts()[n - 2]));
        assert_eq!(renormalized(&out), out);
    }

    #[test]
    fn normalization_dedups_identical_accumulations() {
        // Two consumers of one fused value carry two copies of its accumulation in one reduce loop after the splice;
        // the second is the first under another name.
        let out = normalized(
            "
      for m in 0..4:
        for k in 0..8:
          x0 = load x[m, k]
          w0 = load w[k]
          p0 = multiply(x0, w0)
          acc0 <- add(acc0, p0) over k
          x1 = load x[m, k]
          w1 = load w[k]
          p1 = multiply(x1, w1)
          acc1 <- add(acc1, p1) over k
        gate = exp(acc0)
        up = exp(acc1)
        out = multiply(gate, up)
        out[m] = out
            ",
        );
        assert_eq!(out.len(), 1, "{}", text(&out));
        let outer = inner(&out.stmts()[0]);
        let reduces: Vec<&Arc<Statement>> = outer
            .stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Loop(_)))
            .collect();
        let [reduce] = reduces[..] else {
            panic!("one reduce loop: {}", text(&out))
        };
        assert_eq!(
            statement_types(&inner(reduce)),
            ["Load", "Load", "Assign", "Accum"]
        );
        let product = outer
            .stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Assign(assign) => Some(assign),
                _ => None,
            })
            .next_back()
            .unwrap();
        assert_eq!(product.value.text(), "v1 * v1");
    }

    /// A reduction that reads another while it runs leaves the loop with it.
    #[test]
    fn a_reduction_leaves_its_loop_with_the_one_it_reads() {
        let one = "for i in 0..4:
  for j in 0..2:
    for m in 0..3:
      a = load Y[j, m]
      s <- add(s, a) over m
      b = load X[i, m]
      t <- add(t, b) over m
      u <- add(u, t) over m
    v = s * u
    O[i, j] = v";
        // The update of the one read stands ahead of the read, or behind it.
        let (update, read) = (
            "      t <- add(t, b) over m\n",
            "      u <- add(u, t) over m\n",
        );
        let other = one.replace(&format!("{update}{read}"), &format!("{read}{update}"));
        for given in [one, &other] {
            let form = text(&written_out(&body(given)).unwrap());
            let columns = form.find("in 0..2:").unwrap();
            assert!(form.find("load X[a0, a1]").unwrap() < columns, "{form}");
            assert_eq!(form.matches(" over ").count(), 3, "{form}");
        }
    }

    /// A reduction stands outside a loop it does not read, and one that could stand in two loops stands in the first:
    /// each pair is one kernel spelled with the reduction in and out, or early and late.
    #[test]
    fn a_reduction_stands_outside_the_loops_it_does_not_read_and_in_the_first_it_could() {
        let pairs = [
            (
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[k]
    s <- add(s, a) over k
  f32 b = load Y[i]
  v = b * s
  O[i] = v",
                "for k in 0..8:
  f32 a = load X[k]
  s <- add(s, a) over k
for i in 0..4:
  f32 b = load Y[i]
  v = b * s
  O[i] = v",
            ),
            (
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[k]
    s <- add(s, a) over k
    f32 c = load Z[i, k]
    t <- add(t, c) over k
  v = t * s
  O[i] = v",
                "for k in 0..8:
  f32 a = load X[k]
  s <- add(s, a) over k
for i in 0..4:
  for k in 0..8:
    f32 c = load Z[i, k]
    t <- add(t, c) over k
  v = t * s
  O[i] = v",
            ),
            (
                "for i in 0..4:
  for k in 0..16:
    f32 a = load X[i, k]
    p = a * a
    s <- add(s, p) over k
  r = rsqrt(s)
  for k in 0..16:
    f32 a = load X[i, k]
    f32 b = load Y[i, k]
    q = a * b
    t <- add(t, q) over k
    z = a * r
    u <- add(u, z) over k
  v = t * u
  O[i] = v",
                "for i in 0..4:
  for k in 0..16:
    f32 a = load X[i, k]
    p = a * a
    s <- add(s, p) over k
    f32 b = load Y[i, k]
    q = a * b
    t <- add(t, q) over k
  r = rsqrt(s)
  for k in 0..16:
    f32 a = load X[i, k]
    z = a * r
    u <- add(u, z) over k
  v = t * u
  O[i] = v",
            ),
            (
                "for i in 0..3:
  for j in 0..4:
    for k in 0..8:
      f32 a = load X[i, k]
      s <- add(s, a) over k
    f32 b = load Y[i, j]
    w = b * s
    t <- add(t, w) over j
  O[i] = t",
                "for i in 0..3:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
  for j in 0..4:
    f32 b = load Y[i, j]
    w = b * s
    t <- add(t, w) over j
  O[i] = t",
            ),
            (
                "for i in 0..3:
  for j in 0..4:
    for k in 0..8:
      f32 a = load X[i, k]
      s <- add(s, a) over k
    f32 b = load Y[j]
    w = b * s
    O[i, j] = w",
                "for i in 0..3:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
  for j in 0..4:
    f32 b = load Y[j]
    w = b * s
    O[i, j] = w",
            ),
            (
                "for i in 0..4:
  for j in i..4:
    for k in 0..8:
      f32 a = load X[i, k]
      m <- maximum(m, a) over k
    f32 b = load Y[i, j]
    w = b * m
    O[i, j] = w",
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    m <- maximum(m, a) over k
  for j in i..4:
    f32 b = load Y[i, j]
    w = b * m
    O[i, j] = w",
            ),
            (
                "for i in 0..4:
  for k in 0..16:
    f32 a = load X[i, k]
    s <- add(s, a) over k
  O[i] = s
  for k in 0..16:
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  P[i] = t",
                "for i in 0..4:
  for k in 0..16:
    f32 a = load X[i, k]
    s <- add(s, a) over k
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  O[i] = s
  P[i] = t",
            ),
            (
                "for i in 0..3:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
  for j in 0..4:
    for k in 0..8:
      f32 b = load Y[i, k]
      t <- add(t, b) over k
    f32 c = load Z[j]
    w = c * s
    w2 = w * t
    O[i, j] = w2",
                "for i in 0..3:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  for j in 0..4:
    f32 c = load Z[j]
    w = c * s
    w2 = w * t
    O[i, j] = w2",
            ),
            (
                "for i in 0..4:
  for k in i..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
  r = rsqrt(s)
  for k in i..8:
    f32 a = load X[i, k]
    f32 b = load Y[i, k]
    q = a * b
    t <- add(t, q) over k
    z = a * r
    u <- add(u, z) over k
  v = t * u
  O[i] = v",
                "for i in 0..4:
  for k in i..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
    f32 b = load Y[i, k]
    q = a * b
    t <- add(t, q) over k
  r = rsqrt(s)
  for k in i..8:
    f32 a = load X[i, k]
    z = a * r
    u <- add(u, z) over k
  v = t * u
  O[i] = v",
            ),
            (
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
    O[i, k] = s
  for k in 0..8:
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  P[i] = t",
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
    O[i, k] = s
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  P[i] = t",
            ),
            (
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
  r = rsqrt(s)
  for k in 0..8:
    f32 a = load X[i, k]
    z = a * r
    O[i, k] = z
  for k in 0..8:
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  P[i] = t",
                "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    s <- add(s, a) over k
    f32 b = load Y[i, k]
    t <- add(t, b) over k
  r = rsqrt(s)
  for k in 0..8:
    f32 a = load X[i, k]
    z = a * r
    O[i, k] = z
  P[i] = t",
            ),
        ];
        let normal = |given: &str| text(&crate::normalize::normalize_body(&body(given)).unwrap());
        for (one, other) in pairs {
            assert_eq!(normal(one), normal(other), "{one}");
        }
    }
}
