//! The tree-wide canonical forms of a Tile IR fold tree: what only the WHOLE tree can decide.
//!
//! An identity projection dissolves into the one operand it re-exposes, a carrier the fusion left holding independent
//! contractions becomes one term per state, every operand result component no reader reads is dropped (the boundary
//! stores counting as readers), and same-value cones become ONE shared term. Object identity is how the placement
//! recognizes that two consumption sites read one value, so the sharing restored last is part of the form.
//!
//! Normalization carries no knob: it runs the same on every tree. The reached fixpoint is remembered on the result
//! per set of stored names, so a reconstruction answers without walking again.

use std::collections::{HashMap, HashSet};

use emmy_ir::body::Body;
use emmy_ir::{Name, Result};

use crate::fold::{Fold, Parts};
use crate::lambda::Lambda;
use crate::same::{Same, told};

/// The operands an identity projection merely re-exposes, or `None`.
fn passthrough(node: &Fold) -> Option<Vec<Fold>> {
    if node.axis().is_some() || !node.lift().body().is_empty() {
        return None;
    }
    let bound: Vec<Name> = node.bindings().iter().map(|b| b.param).collect();
    (node.lift().results() == bound.as_slice()).then(|| node.operands().to_vec())
}

fn with_operands(node: &Fold, operands: Vec<Fold>) -> Result<Fold> {
    let mut parts = node.parts();
    parts.operands = operands;
    Fold::new(parts)
}

fn with_lift(
    node: &Fold,
    operands: Option<Vec<Fold>>,
    params: Option<Vec<Name>>,
    emptied: bool,
) -> Result<Fold> {
    let mut parts: Parts = node.parts();
    if let Some(operands) = operands {
        parts.operands = operands;
    }
    let lift = node.lift();
    let lift = if emptied {
        Lambda::new(lift.params().to_vec(), &Body::empty(), Vec::new())?
    } else {
        Lambda::new(
            params.unwrap_or_else(|| lift.params().to_vec()),
            lift.body(),
            lift.results().to_vec(),
        )?
    };
    parts.lift = Some(lift);
    Fold::new(parts)
}

/// Dissolve pass-throughs and take carriers apart, bottom-up. A term that several positions share is normalized once
/// and stays shared: a kernel whose folds share their loops has few terms and very many paths to them.
fn normalize_fold(fold: &Fold, done: &mut HashMap<usize, Fold>) -> Result<Fold> {
    if let Some(found) = done.get(&fold.address()) {
        return Ok(found.clone());
    }
    let normal = normalize_term(fold, done)?;
    done.insert(fold.address(), normal.clone());
    Ok(normal)
}

fn normalize_term(fold: &Fold, done: &mut HashMap<usize, Fold>) -> Result<Fold> {
    let mut operands = Vec::new();
    for edge in fold.operands() {
        let child = normalize_fold(edge, done)?;
        match passthrough(&child) {
            Some(parts) if !parts.is_empty() => operands.extend(parts),
            _ => operands.push(child),
        }
    }
    let node = if operands != fold.operands() {
        with_operands(fold, operands)?
    } else {
        fold.clone()
    };
    if let Some(collapsed) = passthrough(&node)
        && collapsed.len() == 1
    {
        return Ok(collapsed[0].clone());
    }
    Ok(node.per_state()?.unwrap_or(node))
}

/// A node's lift params split the way the positional binding reads them: the iteration var, one slot per operand,
/// the trailing free coordinates.
fn binds(node: &Fold) -> (Vec<Name>, Vec<Vec<Name>>, Vec<Name>) {
    let params = node.lift().params();
    let lead_len = usize::from(node.axis().is_some());
    let mut slots = Vec::new();
    let mut cursor = lead_len;
    for edge in node.operands() {
        let width = edge.exposes().len();
        slots.push(params[cursor..cursor + width].to_vec());
        cursor += width;
    }
    (
        params[..lead_len].to_vec(),
        slots,
        params[cursor..].to_vec(),
    )
}

/// The lift params `node` reads: its body's reads, its results, and what its range reads, which is evaluated where
/// the term is.
fn reads(node: &Fold) -> HashSet<Name> {
    let mut read: HashSet<Name> = node.lift().body().ssa_uses().clone();
    read.extend(node.lift().results().iter().copied());
    for bound in node.range().iter().flat_map(|(start, end)| [start, end]) {
        read.extend(bound.free_vars());
    }
    read
}

/// The terms of `root`'s tree, each once, every term after all its readers.
fn readers_first(root: &Fold) -> Vec<Fold> {
    fn visit(node: &Fold, seen: &mut HashSet<usize>, out: &mut Vec<Fold>) {
        if seen.insert(node.address()) {
            (node.operands().iter()).for_each(|edge| visit(edge, seen, out));
            out.push(node.clone());
        }
    }
    let mut out = Vec::new();
    visit(root, &mut HashSet::new(), &mut out);
    out.reverse();
    out
}

/// Drop every operand result component no reader reads; a union over readers, tree-wide. Each term is cut to what its
/// readers want before what it reads itself is asked, so one walk drops a whole chain of values nobody reads.
fn prune_unread(root: &Fold, stored: &HashSet<Name>) -> Result<Fold> {
    /// The edges `node` keeps: each operand some parameter of which it reads, or that exposes a stored name, with the
    /// components of it taken here.
    fn taken(node: &Fold, stored: &HashSet<Name>) -> Vec<(Fold, Vec<Name>, HashSet<usize>)> {
        let (read, (_, slots, _)) = (reads(node), binds(node));
        (slots.into_iter().zip(node.operands()))
            .map(|(slot, edge)| {
                let here = (slot.iter().zip(edge.exposes()).enumerate())
                    .filter(|(_, (param, name))| read.contains(param) || stored.contains(name))
                    .map(|(at, _)| at)
                    .collect();
                (edge.clone(), slot, here)
            })
            .collect()
    }
    let order = readers_first(root);
    // Each term as its readers want it. A term no reader keeps an edge to has none.
    let mut cut: HashMap<usize, Fold> = HashMap::from([(root.address(), root.clone())]);
    let mut wanted: HashMap<usize, HashSet<usize>> = HashMap::new();
    for node in &order {
        if let Some(want) = wanted.get(&node.address()) {
            let names: Vec<Name> = (node.exposes().iter().enumerate())
                .filter(|(at, _)| want.contains(at))
                .map(|(_, name)| *name)
                .collect();
            cut.insert(node.address(), node.exposing(&names)?);
        }
        let Some(node) = cut.get(&node.address()) else {
            continue;
        };
        for (edge, _, here) in taken(node, stored) {
            if !here.is_empty() {
                wanted.entry(edge.address()).or_default().extend(here);
            }
        }
    }
    let mut done: HashMap<usize, Fold> = HashMap::new();
    for term in order.iter().rev() {
        let Some(node) = cut.get(&term.address()) else {
            continue;
        };
        let (mut params, _, trailing) = binds(node);
        let mut operands = Vec::new();
        for (edge, slot, here) in taken(node, stored) {
            if here.is_empty() {
                continue;
            }
            let new = done[&edge.address()].clone();
            let whole = new.exposes().len() == slot.len();
            params.extend(
                (slot.iter().enumerate())
                    .filter(|(at, _)| whole || wanted[&edge.address()].contains(at))
                    .map(|(_, param)| *param),
            );
            operands.push(new);
        }
        params.extend(trailing);
        let same = operands.len() == node.operands().len()
            && (operands.iter().zip(node.operands())).all(|(new, old)| new.ptr_eq(old));
        let pruned = match same {
            true => node.clone(),
            false => with_lift(node, Some(operands), Some(params), false)?,
        };
        done.insert(term.address(), pruned);
    }
    let mut pruned = done[&root.address()].clone();
    // The root answers to the stores alone: a zero-axis root none of whose own components a store writes collapses
    // onto the operand carrying them.
    while pruned.axis().is_none()
        && !stored.is_empty()
        && !pruned.exposes().iter().any(|n| stored.contains(n))
    {
        let carriers: Vec<Fold> = pruned
            .operands()
            .iter()
            .filter(|edge| stored.iter().all(|n| edge.exposes().contains(n)))
            .cloned()
            .collect();
        if carriers.len() != 1 {
            let step = pruned.step()?;
            if !step.defined().iter().any(|n| stored.contains(n)) {
                pruned = with_lift(&pruned, None, None, true)?;
            }
            break;
        }
        pruned = carriers[0].clone();
    }
    Ok(pruned)
}

/// Every name a term of `root`'s tree exposes or its lift defines.
fn tree_names(root: &Fold) -> HashSet<Name> {
    let mut names = HashSet::new();
    let mut seen = HashSet::new();
    let mut pending = vec![root.clone()];
    while let Some(node) = pending.pop() {
        if !seen.insert(node.address()) {
            continue;
        }
        names.extend(node.exposes().iter().copied());
        for stmt in node.lift().body().stmts() {
            names.extend(stmt.defines());
        }
        pending.extend(node.operands().iter().cloned());
    }
    names
}

/// Restore object sharing between same-value cones: every term replaced, bottom-up, by the first term in walk order
/// that leaves the same values under the same names ([`crate::same`], every name fixed). A term is never replaced by
/// one of its own parts: a term that passes a part's values on is that part's value, and is another place in the
/// tree.
fn share_common_cones(root: &Fold) -> Result<Fold> {
    /// The terms kept so far, by the names they expose: only terms that expose the same names can be one.
    type Kept = HashMap<Vec<Name>, Vec<Fold>>;
    fn inside(term: &Fold, part: &Fold) -> bool {
        let mut seen = HashSet::new();
        let mut pending = vec![term];
        while let Some(term) = pending.pop() {
            for operand in term.operands() {
                if operand.ptr_eq(part) {
                    return true;
                }
                if seen.insert(operand.address()) {
                    pending.push(operand);
                }
            }
        }
        false
    }
    fn visit(
        node: &Fold,
        kept: &mut Kept,
        seen: &mut HashMap<usize, Fold>,
        compared: &mut Same,
    ) -> Result<Fold> {
        if let Some(found) = seen.get(&node.address()) {
            return Ok(found.clone());
        }
        let operands: Vec<Fold> = node
            .operands()
            .iter()
            .map(|edge| visit(edge, kept, seen, compared))
            .collect::<Result<_>>()?;
        let changed = operands
            .iter()
            .zip(node.operands())
            .any(|(new, old)| !new.ptr_eq(old));
        let current = if changed {
            with_operands(node, operands)?
        } else {
            node.clone()
        };
        let held = kept.entry(current.exposes().to_vec()).or_default();
        let mut prior = None;
        for other in held.iter() {
            if told(compared.terms(other, &current, &[]))? && !inside(&current, other) {
                prior = Some(other.clone());
                break;
            }
        }
        let prior = prior.unwrap_or_else(|| {
            held.push(current.clone());
            current
        });
        seen.insert(node.address(), prior.clone());
        Ok(prior)
    }
    // One comparison for the whole tree, over one table for both with no axis declared in it: two folds bind one axis
    // where they name one, and are not told to be one where they name two.
    let none: &[std::sync::Arc<emmy_ir::axis::Axis>] = &[];
    visit(
        root,
        &mut Kept::new(),
        &mut HashMap::new(),
        &mut Same::of([none, none]),
    )
}

impl Fold {
    /// This tree with every operand result component no reader reads dropped, `stored` the names the boundary stores
    /// read.
    pub fn pruned(&self, stored: &[Name]) -> Result<Fold> {
        prune_unread(self, &stored.iter().copied().collect())
    }

    /// This complete tree normalized under the kernel's boundary stores: `values` the names they write, `reads` every
    /// name they read (of which only what some term of the tree defines or exposes is a value of the tree). The
    /// fixpoint is remembered on the result per stored set.
    pub fn normalized(&self, values: &[Name], reads: &[Name]) -> Result<Fold> {
        let mut stored: HashSet<Name> = values.iter().copied().collect();
        if reads.iter().any(|n| !stored.contains(n)) {
            let names = tree_names(self);
            stored.extend(reads.iter().copied().filter(|n| names.contains(n)));
        }
        let mut key: Vec<Name> = stored.iter().copied().collect();
        key.sort();
        if self.normal_under(&key) {
            return Ok(self.clone());
        }
        let mut normalized = share_common_cones(self)?;
        loop {
            let again = prune_unread(&normalize_fold(&normalized, &mut HashMap::new())?, &stored)?;
            if again == normalized {
                break;
            }
            normalized = again;
        }
        let result = if normalized == *self {
            self.clone()
        } else {
            normalized
        };
        let result = share_common_cones(&result)?;
        result.remember_normal(key);
        Ok(result)
    }
}
