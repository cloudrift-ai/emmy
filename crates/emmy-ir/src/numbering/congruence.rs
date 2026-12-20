//! Congruent carried states: two states one loop folds, seeded alike, whose updates are one value hold one value at
//! every step. The numbering knows a state by what its update computes, so such states are one number.

use std::collections::HashMap;

use super::{Key, Numbering};
use crate::Name;
use crate::body::Body;
use crate::statement::Statement;

/// The groups of congruent states of `body`, each of two or more, every member in the order of its update and the
/// groups in the order of their first members. A candidate is a state with one defining statement in the whole body:
/// an accumulator updated in a seeded loop, directly or through loops that seed nothing, so its seed is the operation's
/// identity at that loop's entry.
pub fn congruent_states(body: &Body, numbering: &Numbering) -> Vec<Vec<Name>> {
    let mut sites = Sites::default();
    sites.walk(body, None, true);
    // What two states of one group agree in: where and how each is updated, and what the update computes.
    let update = |name: &Name| {
        let site = &sites.sites[name];
        (&site.key, &numbering.numbers[site.ordinal])
    };
    let mut groups: Vec<Vec<Name>> = Vec::new();
    for name in &sites.order {
        let site = &sites.sites[name];
        if site.definitions != 1 || !site.candidate || sites.defining.get(name) != Some(&1) {
            continue;
        }
        match groups
            .iter_mut()
            .find(|members| update(&members[0]) == update(name))
        {
            Some(members) => members.push(*name),
            None => groups.push(vec![*name]),
        }
    }
    groups.retain(|members| members.len() > 1);
    groups
}

/// Where a state is defined: its update's ordinal in the numbering's pre-order walk, the start key (the update's
/// statement type, operation and dtype, and the scope that holds it), how many of its updates and seeds define it, and
/// whether its seed is known.
struct Site {
    ordinal: usize,
    key: Key,
    definitions: usize,
    candidate: bool,
}

#[derive(Default)]
struct Sites {
    sites: HashMap<Name, Site>,
    order: Vec<Name>,
    next: usize,
    /// How many statements, of any type, define each name: a kernel statement may update a state in place (a warp
    /// shuffle combining into it), which makes it no candidate.
    defining: HashMap<Name, usize>,
}

impl Sites {
    /// Every statement in the numbering's pre-order; `scope` is the block's ordinal and the position of the body in
    /// it, `seeded` whether that body is a seeded loop's.
    fn walk(&mut self, body: &Body, scope: Option<(usize, usize)>, seeded: bool) {
        for stmt in body.stmts() {
            let ordinal = self.next;
            self.next += 1;
            let defined = stmt.defines();
            for name in &defined {
                *self.defining.entry(*name).or_default() += 1;
            }
            let candidate = match &**stmt {
                Statement::Accum(_) => Some(seeded && scope.is_some()),
                Statement::Init(_) => Some(false),
                _ => None,
            };
            if let Some(candidate) = candidate {
                for name in defined {
                    match self.sites.get_mut(&name) {
                        Some(site) => {
                            site.definitions += 1;
                            site.candidate &= candidate;
                        }
                        None => {
                            self.order.push(name);
                            self.sites.insert(
                                name,
                                Site {
                                    ordinal,
                                    key: start_key(stmt, scope),
                                    definitions: 1,
                                    candidate,
                                },
                            );
                        }
                    }
                }
            }
            // A loop that does not seed its states inside one that does folds with it: the states are seeded at the
            // outer loop's entry, as a fold over several loops is.
            let inner_seeded = match &**stmt {
                Statement::Loop(l) => l.seed || (seeded && scope.is_some()),
                _ => false,
            };
            for (position, child) in stmt.nested().iter().enumerate() {
                self.walk(child, Some((ordinal, position)), inner_seeded);
            }
        }
    }
}

/// The statement type, operation and dtype of a state's update, and the scope that holds it.
fn start_key(stmt: &Statement, scope: Option<(usize, usize)>) -> Key {
    let (op, dtype) = match stmt {
        Statement::Accum(a) => (Key::str(a.op.name()), a.dtype),
        _ => (Key::None, None),
    };
    // Two folds are one only over the same loops: the outermost seeds each.
    let axes = match stmt {
        Statement::Accum(a) => Key::tuple(a.axes.iter().map(|axis| Key::str(axis.as_str()))),
        _ => Key::None,
    };
    Key::tuple([
        Key::str(stmt.ty().name()),
        op,
        axes,
        Key::option(dtype.as_ref().map(|d| d.text())),
        match scope {
            Some((block, position)) => {
                Key::tuple([Key::Int(block as i64), Key::Int(position as i64)])
            }
            None => Key::None,
        },
    ])
}
