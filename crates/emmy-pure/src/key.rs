//! The key of a term: a number two terms share where they are one value by the laws, with every name fixed.
//!
//! It is the names of the term's free coordinates, in one order, and the fingerprint (`emmy_ir::fingerprint`) of the
//! value with all its operands put in, one loop around it for each of those coordinates, each buffer seeded by its
//! own name. So there is nothing to label and nothing to search. The coordinates and the named sizes are part of
//! the key by name: a loop is a dummy to the fingerprint, and a size is told by its place among the sizes, so the
//! values `x[i]` and `x[j]` would else be one.
//!
//! A fingerprint is given a body, and three things a term holds are not in the body it is given. Each is refused
//! here by name, since a key that missed one would call two values one with nothing behind it to say no: a fold
//! with a recipe or an observer; a fold that starts at another value than its operation's own; and a load of a
//! buffer the kernel also stores, whose value depends on where the load stands among the stores.
//!
//! A refusal (`NotTold`) says nothing of the term: it stays alone.

use std::collections::HashSet;
use std::sync::Arc;

use emmy_ir::axis::Axis;
use emmy_ir::expr::Expression;
use emmy_ir::fingerprint::{self, Buffers, Cells, Kernel};
use emmy_ir::statement::{Statement, Write};
use emmy_ir::{Error, Name, Result};

use crate::fold::{Fold, Seed};
use crate::lower::Store;

/// How many statements a run of a term may take.
const LIMIT: u64 = 2_000_000;

/// What two terms share where they are one value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// The free coordinates, by name.
    pub coordinates: Vec<Name>,
    /// The sizes the value reads, by name.
    pub sizes: Vec<Name>,
    /// The fingerprint of the value over those coordinates, and how many cells it was taken over.
    pub number: u128,
    pub cells: usize,
}

fn refused<T>(what: &str) -> Result<T> {
    Err(Error::NotTold(format!("a term has no key: {what}")))
}

/// What the body a fingerprint reads does not hold of `term` and its operands: refused by name.
fn readable(term: &Fold, stored: &HashSet<Name>, seen: &mut HashSet<usize>) -> Result<()> {
    if !seen.insert(term.address()) {
        return Ok(());
    }
    if term.twist().is_some() || term.observe().is_some() {
        return refused("a fold with a recipe or an observer");
    }
    if let Some(base) = term.base() {
        let Some(ops) = base.components() else {
            return refused("a fold whose base is no operation for each state");
        };
        // Its own start is the operation's neutral value, or the bounded number a kernel starts it at.
        let own = |op: &emmy_ir::elementwise::ElementwiseOp, init: &Seed| {
            [op.neutral(), op.seed()]
                .iter()
                .flatten()
                .any(|start| Seed::Float(*start) == *init)
        };
        let starts = ops.iter().zip(term.init()).all(|(op, init)| own(op, init));
        if !starts || ops.len() != term.init().len() {
            return refused("a fold that starts at another value than its operation's own");
        }
    }
    for stmt in term.lift().body().stmts() {
        if matches!(&**stmt, Statement::Load(load) if stored.contains(&load.input)) {
            return refused("a load of a buffer the kernel stores");
        }
    }
    (term.operands().iter()).try_for_each(|operand| readable(operand, stored, seen))
}

impl Fold {
    /// The key of this term (the module's doc). `axes` is the kernel's table of axes and `extents` the symbolic
    /// extents the launch binds, as a lowering takes them; `buffers` the types the kernel's buffers are declared at;
    /// `stored` the buffers the kernel stores.
    pub fn key(
        &self,
        axes: &[Arc<Axis>],
        extents: &HashSet<Name>,
        buffers: &Buffers,
        stored: &HashSet<Name>,
    ) -> Result<Key> {
        readable(self, stored, &mut HashSet::new())?;
        let mut coordinates: Vec<Name> = self.free_axes().iter().copied().collect();
        coordinates.sort();
        let mut sweep = Vec::with_capacity(coordinates.len());
        for name in &coordinates {
            match axes.iter().rev().find(|axis| axis.name == *name) {
                Some(axis) => sweep.push(axis.clone()),
                None => return refused(&format!("a coordinate `{name}` that is no axis")),
            }
        }
        // Each result is stored at the term's coordinates, in a buffer of its place: a fingerprint is of what a
        // kernel stores.
        let stores: Vec<Store> = (self.exposes().iter().enumerate())
            .map(|(place, result)| Store {
                write: Arc::new(Statement::Write(Write {
                    output: Name::new(&format!("result__{place}")),
                    index: coordinates
                        .iter()
                        .map(|name| Expression::var(name))
                        .collect(),
                    values: Arc::from([*result]),
                    value_dtype: None,
                    atomic: false,
                    swizzle: Name::from("NONE"),
                })),
                sweep: sweep.clone(),
                when: None,
            })
            .collect();
        // The caller binds no coordinate: the lowering opens a loop for each.
        let body = self.lower(Some(&HashSet::new()), &stores, axes, extents)?;
        let mut sizes = fingerprint::named_sizes(&body)?;
        sizes.sort();
        let kernel = Kernel::of(&body, buffers, LIMIT, Cells::Free);
        let found = fingerprint::fingerprint_of(kernel, &fingerprint::by_name)?;
        Ok(Key {
            coordinates,
            sizes,
            number: found.key,
            cells: found.cells,
        })
    }
}
