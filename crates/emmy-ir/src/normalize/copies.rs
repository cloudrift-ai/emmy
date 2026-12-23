//! A kernel read at other values of its coordinates, and a statement replaced where it stands: what the range step
//! and the order of a recurrence's cells take a body apart with.

use std::collections::HashMap;
use std::sync::Arc;

use super::with_bodies;
use crate::Name;
use crate::body::Body;
use crate::expr::Expression;
use crate::statement::*;

/// `kernel`, the kernel of a copy, with the coordinates of `sigma` read as the expressions it gives inside their
/// loops. The store keeps them as they are: it says which loops stand around the copy.
pub(super) fn read_at(kernel: &Body, sigma: &HashMap<Name, Expression>) -> Body {
    fn inside(body: &Body, sigma: &HashMap<Name, Expression>, read: bool) -> Body {
        body.map_each(&mut |stmt| match &**stmt {
            Statement::Write(_) => stmt.clone(),
            // A reduction folds the axis whatever its value reads there.
            Statement::Accum(accum) if read => Arc::new(Statement::Accum(Accum {
                value: accum.value.substitute(sigma),
                ..accum.clone()
            })),
            Statement::Loop(l) => {
                let shell = with_bodies(stmt, vec![Body::empty()]);
                let shell = match read {
                    true => Statement::substitute(&shell, sigma),
                    false => shell,
                };
                let read = read || sigma.contains_key(&l.axis.name);
                with_bodies(&shell, vec![inside(&l.body, sigma, read)])
            }
            _ if read => Statement::substitute(stmt, sigma),
            _ => stmt.clone(),
        })
    }
    inside(kernel, sigma, false)
}

/// `root` with the statements `by` in the place of the one at `path`.
pub(super) fn replaced(root: &Body, path: &[usize], by: Vec<Arc<Statement>>) -> Body {
    let at = path[0];
    let mut stmts = root.stmts()[..at].to_vec();
    match path.len() {
        1 => stmts.extend(by),
        _ => {
            let inner = replaced(&root.stmts()[at].nested()[0], &path[1..], by);
            stmts.push(with_bodies(&root.stmts()[at], vec![inner]));
        }
    }
    stmts.extend(root.stmts()[at + 1..].iter().cloned());
    Body::new(stmts)
}
