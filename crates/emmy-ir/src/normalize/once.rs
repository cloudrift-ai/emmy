//! Each value of a Kernel IR body computed once.
//!
//! Two statements are one value when they are the same statement on the same values, with nothing between them that
//! could change what they read: no store to a buffer they load, no new binding and no update of a name they read.
//! They are compared exactly and in the written order. No law is used, nothing is moved and nothing is reordered:
//! in a launched kernel the written order is the meaning. The later of the two goes, and what read its names reads
//! the earlier one's.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::with_bodies;
use crate::body::Body;
use crate::protocol::Rewrite;
use crate::statement::*;
use crate::{Name, expr::Expression};

/// `body` with each repeated value computed once.
pub(crate) fn each_value_once(body: &Body) -> Body {
    let mut bound: HashMap<Name, usize> = HashMap::new();
    let mut stored: HashSet<Name> = HashSet::new();
    counted(body, &mut bound, &mut stored);
    let mut once = Once {
        bound,
        stored,
        versions: HashMap::new(),
        seen: HashMap::new(),
        instead: HashMap::new(),
    };
    once.scope(body)
}

/// How often each name of `body` is bound or updated, at any depth, and the buffers a statement of it stores to or
/// declares.
fn counted(body: &Body, bound: &mut HashMap<Name, usize>, stored: &mut HashSet<Name>) {
    for stmt in body.stmts() {
        for name in stmt.defines().into_iter().chain(stmt.updates()) {
            *bound.entry(name).or_default() += 1;
        }
        stored.extend(stmt.external_writes());
        stored.extend(stmt.local_decls());
        for inner in stmt.nested() {
            counted(&inner, bound, stored);
        }
    }
}

/// What a value was computed from: the statement with its own names put aside, and how often each name and each
/// buffer it reads had changed by then.
type Key = (Arc<Statement>, Vec<u64>);

struct Once {
    /// How often each name is bound or updated in the whole kernel.
    bound: HashMap<Name, usize>,
    /// The buffers the kernel stores to: what a barrier, or a statement whose effect is not told here, may change.
    stored: HashSet<Name>,
    /// How often each name and each buffer has changed so far, in the written order.
    versions: HashMap<Name, u64>,
    /// The values computed in the scopes around, each with the names that hold it.
    seen: HashMap<Key, Vec<Name>>,
    /// The names of the statements that went, each with the name that holds its value.
    instead: HashMap<Name, Name>,
}

impl Once {
    fn changed(&mut self, name: Name) {
        *self.versions.entry(name).or_default() += 1;
    }

    /// Everything `scope` may change, at any depth, has changed.
    fn changed_inside(&mut self, scope: &Body) {
        let mut bound = HashMap::new();
        let mut stored = HashSet::new();
        counted(scope, &mut bound, &mut stored);
        for name in bound.into_keys().chain(stored) {
            self.changed(name);
        }
        // A statement inside whose effect is not told may change any buffer the kernel stores to.
        if has_untold_effect(scope) {
            for name in self.stored.clone() {
                self.changed(name);
            }
        }
    }

    /// `stmt` with each name it reads that stood for a statement that went replaced by the name that holds its value.
    fn reading(&self, stmt: &Arc<Statement>) -> Arc<Statement> {
        if self.instead.is_empty() {
            return stmt.clone();
        }
        let rename = |roles: Roles, name: Name| match roles.contains_any(READING)
            && !roles.contains_any(DEFINING)
        {
            true => self.instead.get(&name).copied(),
            false => None,
        };
        let sigma: HashMap<Name, Expression> = (self.instead.iter())
            .map(|(gone, held)| (*gone, Expression::var(held)))
            .collect();
        Statement::rewrite(
            stmt,
            &Rewrite {
                rename: &rename,
                sigma: &sigma,
                axis_fn: None,
            },
        )
    }

    fn scope(&mut self, body: &Body) -> Body {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if !nested.is_empty() {
                // A block: what it reads itself is read ahead of its bodies, and a body may run more than once, so
                // what it changes has changed where it starts and where it ends. What it computes is not seen
                // behind it.
                let shell = self.reading(stmt);
                let (seen, instead) = (self.seen.clone(), self.instead.clone());
                let mut bodies = Vec::with_capacity(nested.len());
                for inner in &nested {
                    self.changed_inside(inner);
                    bodies.push(self.scope(inner));
                    self.changed_inside(inner);
                    (self.seen, self.instead) = (seen.clone(), instead.clone());
                }
                for name in stmt.defines().into_iter().chain(stmt.updates()) {
                    self.changed(name);
                }
                out.push(with_bodies(&shell, bodies));
                continue;
            }
            let stmt = self.reading(stmt);
            let names = stmt.defines();
            if let Some(key) = self.key(&stmt, &names) {
                if let Some(held) = self.seen.get(&key) {
                    // The same value: the statement goes, and its names read the ones that hold it.
                    for (gone, held) in names.iter().zip(held.clone()) {
                        self.instead.insert(*gone, held);
                    }
                    continue;
                }
                self.seen.insert(key, names.clone());
            }
            for name in names.into_iter().chain(stmt.updates()) {
                self.changed(name);
            }
            match &*stmt {
                Statement::Write(write) => self.changed(write.output),
                other if other.has_side_effects() => {
                    for name in self.stored.clone() {
                        self.changed(name);
                    }
                }
                _ => {}
            }
            out.push(stmt);
        }
        body.rebuilt(out)
    }

    /// What `stmt` computes, where it is a value that can be computed once: a load, an assignment, a constant or
    /// a choice, whose names are bound nowhere else in the kernel.
    fn key(&self, stmt: &Arc<Statement>, names: &[Name]) -> Option<Key> {
        let read: Vec<Name> = match &**stmt {
            Statement::Load(load) => stmt.deps().into_iter().chain([load.input]).collect(),
            Statement::Assign(_) | Statement::Let(_) | Statement::Select(_) => stmt.deps(),
            _ => return None,
        };
        if names.is_empty() || names.iter().any(|name| self.bound.get(name) != Some(&1)) {
            return None;
        }
        // Its own names put aside: the first, the second, and so on.
        let aside: HashMap<Name, Name> = (names.iter().enumerate())
            .map(|(at, name)| (*name, Name::new(&format!("_{at}"))))
            .collect();
        let versions = (read.iter())
            .map(|name| self.versions.get(name).copied().unwrap_or(0))
            .collect();
        Some((Statement::rename(stmt, &aside), versions))
    }
}

/// Whether `scope` holds, at any depth, a statement with an effect other than a plain store.
fn has_untold_effect(scope: &Body) -> bool {
    scope.stmts().iter().any(|stmt| {
        let nested = stmt.nested();
        match nested.is_empty() {
            true => !matches!(&**stmt, Statement::Write(_)) && stmt.has_side_effects(),
            false => nested.iter().any(has_untold_effect),
        }
    })
}
