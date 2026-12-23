//! Sibling loops. The reduce loops of one scope that walk one range are one loop wherever none waits on another: which
//! loop of the source held a reduction says nothing, and one that could stand ahead of the others of its loop does.
//! And a nest that goes on where a sibling ends is one nest with it ([`nests_that_go_on`]).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::axes::free;
use super::simplify::simplify_body;
use super::{canonicalize_expressions, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, exposed_defines, free_names, ordered_sibling_defs};
use crate::elementwise::Operation;
use crate::expr::Expression;
use crate::numbering::{Number, told};
use crate::statement::*;
use crate::{Name, Result};

/// `stmt`, a loop with each reduction it folds in a loop of its own, and what it stores last, with what that reads.
pub(super) fn reductions_apart(stmt: &Arc<Statement>) -> Result<Vec<Arc<Statement>>> {
    let parts = match &**stmt {
        Statement::Loop(l) if l.is_reduce() => reductions(&l.body)?,
        _ => Vec::new(),
    };
    Ok(match parts.is_empty() {
        true => vec![stmt.clone()],
        false => (parts.into_iter())
            .map(|body| with_bodies(stmt, vec![body]))
            .collect(),
    })
}

/// The statements of each reduction a loop over `body` folds, the ones that read one another while they run as one, and
/// what the body stores as one with the reductions it reads and the ones that store or load it back, the last; none where they
/// are one or a loop or a test inside the body folds a state.
fn reductions(body: &Body) -> Result<Vec<Body>> {
    let states = body.escaping_states();
    let folds = |stmt: &Statement| {
        stmt.defines()
            .into_iter()
            .filter(|name| states.contains(name))
    };
    // What a statement folds counts at any depth: a loop or a test that updates a state inside it folds it too, and the
    // loop that holds it stays whole. Where every update is a statement of this body, the updates of one state are
    // one reduction.
    let nested = body.stmts().iter().any(|stmt| {
        let deep = ordered_sibling_defs(stmt).into_iter();
        deep.filter(|name| states.contains(name)).count() != folds(stmt).count()
    });
    if nested {
        return Ok(Vec::new());
    }
    let mut order: Vec<Name> = Vec::new();
    for state in body.stmts().iter().flat_map(|stmt| folds(stmt)) {
        if !order.contains(&state) {
            order.push(state);
        }
    }
    let mut parts: Vec<(HashSet<Name>, BTreeSet<usize>)> = Vec::new();
    for state in order {
        // Every update of a total is its, with what each update reads: a total updated twice is one reduction.
        let own: BTreeSet<usize> = (0..body.len())
            .filter(|index| folds(&body.stmts()[*index]).any(|folded| folded == state))
            .collect();
        let read: Vec<Name> = (own.iter())
            .flat_map(|index| free_names(&body.stmts()[*index]))
            .collect();
        let (cone, _) = body.backward_cone(&read);
        let mut held: (HashSet<Name>, BTreeSet<usize>) = (
            cone.iter()
                .flat_map(|member| folds(member.stmt()))
                .chain([state])
                .collect(),
            cone.iter().map(|member| member.index).chain(own).collect(),
        );
        let (joined, apart): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|part| !part.0.is_disjoint(&held.0));
        for part in joined {
            held.0.extend(part.0);
            held.1.extend(part.1);
        }
        parts = apart;
        parts.push(held);
    }
    let stores = |index: &usize| body.stmts()[*index].has_side_effects();
    let mut held: BTreeSet<usize> = (0..body.len()).filter(stores).collect();
    if !held.is_empty() {
        let read: Vec<Name> = (held.iter())
            .flat_map(|index| free_names(&body.stmts()[*index]))
            .collect();
        held.extend(
            body.backward_cone(&read)
                .0
                .iter()
                .map(|member| member.index),
        );
        let loads_back = |index: &usize| {
            let loaded = body.stmts()[*index].external_reads();
            loaded.iter().any(|name| body.buffers().1.contains(name))
        };
        let (with, apart): (Vec<_>, Vec<_>) = (parts.into_iter()).partition(|(states, own)| {
            let mut folded = held.iter().flat_map(|index| folds(&body.stmts()[*index]));
            folded.any(|state| states.contains(&state))
                || own.iter().any(|index| stores(index) || loads_back(index))
        });
        parts = apart;
        let states = with
            .iter()
            .flat_map(|part| part.0.iter().copied())
            .collect();
        held.extend(with.iter().flat_map(|part| part.1.iter()));
        parts.push((states, held));
    }
    if parts.len() < 2 {
        return Ok(Vec::new());
    }
    let of = |(states, held): (HashSet<Name>, BTreeSet<usize>)| {
        let held = held.into_iter().map(|index| body.stmts()[index].clone());
        let states: Vec<Name> = states.into_iter().collect();
        body.rebuilt(held.collect()).pruned(&states)
    };
    parts.into_iter().map(of).collect()
}
// --- nests that go on where another ends ------------------------------------------------------------------

/// `l` over `extent` trips.
fn sized(l: &Loop, extent: i64) -> Loop {
    Loop {
        axis: Arc::new(Axis {
            name: l.axis.name,
            extent: Dim::static_(extent),
            window: l.axis.window.clone(),
        }),
        ..l.clone()
    }
}

/// The nest `first` at the `count` trips past its own `extent`: its body with the coordinate that far on.
fn past(first: &Loop, extent: i64, count: i64) -> Arc<Statement> {
    let on = Expression::binary(
        Operation::Add,
        Expression::var(&first.axis.name),
        Expression::int(extent),
    );
    let sigma = HashMap::from([(first.axis.name, on)]);
    let on = |stmt: &Arc<Statement>| Statement::substitute(stmt, &sigma);
    let body = Body::new(first.body.stmts().iter().map(on).collect());
    Arc::new(Statement::Loop(Loop {
        body,
        ..sized(first, count)
    }))
}

/// What a nest is told by once its expressions are simplified: its skeleton, and its integers ([`told`]).
fn read(nest: &Arc<Statement>) -> Result<(Number, Vec<i64>)> {
    let simplified = simplify_body(&Body::new(vec![nest.clone()]))?;
    Ok(told(&canonicalize_expressions(&simplified, &[], true)?))
}

/// The one nest `stmts[first]` and `stmts[next]` are where the second goes on where the first ends: the first nest
/// written at the trips past its own is the second, skeleton and integers. The nest that stands later in the body
/// moves up to the other, past nothing that touches what it stores or stores what it reads.
fn gone_on(stmts: &[Arc<Statement>], first: usize, next: usize) -> Result<Option<Arc<Statement>>> {
    let (Statement::Loop(a), Statement::Loop(b)) = (&*stmts[first], &*stmts[next]) else {
        return Ok(None);
    };
    let extent = |l: &Loop| {
        l.axis
            .extent
            .as_static()
            .filter(|_| l.axis.window.is_none())
    };
    let (Some(trips), Some(more)) = (extent(a), extent(b)) else {
        return Ok(None);
    };
    let storing = |l: &Loop| free(l) && !l.body.writes().is_empty();
    let (own, its) = (
        Body::new(vec![stmts[first].clone()]),
        Body::new(vec![stmts[next].clone()]),
    );
    let names = |held: &[Name]| held.iter().copied().collect::<BTreeSet<Name>>();
    let touches = |body: &Body| (names(&body.buffers().0), names(&body.buffers().1));
    let ((loads, stores), (others, stored)) = (touches(&own), touches(&its));
    if !storing(a) || !storing(b) || loads != others || stores != stored {
        return Ok(None);
    }
    if own.statement_count() != its.statement_count() {
        return Ok(None);
    }
    // The pair runs in the order of its cells once it is one nest: where it stood the other way round, neither
    // reads what the pair stores.
    if next < first && !loads.is_disjoint(&stores) {
        return Ok(None);
    }
    // The later one moves up past what stands between.
    let (early, late) = (first.min(next), first.max(next));
    let moving = Body::new(vec![stmts[late].clone()]);
    let between = Body::new(stmts[early + 1..late].to_vec());
    let (loaded, written) = (names(&between.buffers().0), names(&between.buffers().1));
    let defined: HashSet<Name> = (between.stmts().iter())
        .flat_map(|stmt| exposed_defines(stmt))
        .collect();
    if !stores.is_disjoint(&loaded)
        || !stores.is_disjoint(&written)
        || !loads.is_disjoint(&written)
        || moving.free().iter().any(|name| defined.contains(name))
    {
        return Ok(None);
    }
    Ok((read(&past(a, trips, more))? == read(&stmts[next])?)
        .then(|| Arc::new(Statement::Loop(sized(a, trips + more)))))
}

/// `body` with each nest that goes on where a sibling of it ends made one nest with it, over both ranges: two nests
/// of one body, the second at the cells past the first's, are one loop taken that much longer. It takes away the
/// second loop and adds nothing, and a kernel written in pieces has the form of the one written whole.
pub(super) fn nests_that_go_on(body: &Body) -> Result<Body> {
    let mut stmts: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        stmts.push(match &**stmt {
            Statement::Loop(l) if !l.body.writes().is_empty() => {
                let inner = nests_that_go_on(&l.body)?;
                match inner.ptr_eq(&l.body) {
                    true => stmt.clone(),
                    false => with_bodies(stmt, vec![inner]),
                }
            }
            _ => stmt.clone(),
        });
    }
    let nest = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Loop(l) if !l.body.writes().is_empty());
    'again: loop {
        let nests: Vec<usize> = (0..stmts.len()).filter(|at| nest(&stmts[*at])).collect();
        for &first in &nests {
            for &next in nests.iter().filter(|next| **next != first) {
                if let Some(one) = gone_on(&stmts, first, next)? {
                    stmts[first.min(next)] = one;
                    stmts.remove(first.max(next));
                    continue 'again;
                }
            }
        }
        return Ok(body.rebuilt(stmts));
    }
}
