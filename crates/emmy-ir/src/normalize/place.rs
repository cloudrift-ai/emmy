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
fn rename_free(stmt: &Arc<Statement>, alias: &HashMap<Name, Name>) -> Arc<Statement> {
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

type Marks = BTreeSet<(Name, u64)>;
/// What tells two values apart for placement: the number applied to its coordinates, under the versions it read.
type PlaceKey = (Option<Number>, Arc<[Param]>, Marks);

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
                .map_or_else(Default::default, |v| (Some(v.0.clone()), v.1.clone()));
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

/// Whether `l` is proved to take a trip under `ctx`: over its whole axis it does, and over a range where the end is
/// past the start wherever the coordinates around it are.
pub(super) fn takes_a_trip(l: &Loop, ctx: &SimplifyCtx) -> bool {
    let Range { start, end } = l.walk();
    l.range.is_none() || before(&start, &end, ctx)
}

/// Whether `start < end` wherever the coordinates are. A bound that is the largest or the smallest of sides is taken
/// side by side, and each difference is taken as one sum, so its two ends are read together: `maximum(0, i - 3) < i +
/// 1` holds.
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

/// Whether `stmt`, or one under it, updates `name`: a copy taken ahead of it does not see the update.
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
    use crate::normalize::testing::*;

    fn placed(text: &str) -> Body {
        place_values(&body(text)).unwrap()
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
}
