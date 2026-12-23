//! Congruent accumulators made one: of each group `congruent_states` finds, one member stays and every other member
//! whose reads allow it goes, its readers reading the one that stays.

use std::collections::HashMap;
use std::sync::Arc;

use super::with_bodies;
use crate::Name;
use crate::body::Body;
use crate::statement::Statement;

/// `body` with every congruent state that can go gone: its update dropped and its reads reading the member of its group
/// that stays. That is the first member, or else the first its loop folds beside it that cannot go: a member of another
/// loop may not be there for the first one's readers. Congruent states hold one value at every step, so a read is
/// another member's wherever its value is the same version. An accumulator read in its own scope reads the old value
/// ahead of its update and the new one behind it, which another member's update may not match; such a member stays until
/// placement, numbering the group alike, has merged those reads into the first member's, and its reads after the loop
/// then read the first member's final value.
pub fn merge_congruent_states(body: &Body, groups: &[Vec<Name>]) -> Body {
    let mut alias: HashMap<Name, Name> = HashMap::new();
    for group in groups {
        let Some(scope) = scope_of(body, group[0]) else {
            continue;
        };
        let beside = |name: Name| scope.stmts().iter().any(|stmt| updates(stmt, name));
        let mut read = group.iter().filter(|member| !can_go(body, **member));
        let stays = *read.find(|member| beside(**member)).unwrap_or(&group[0]);
        for member in group {
            if *member != stays && can_go(body, *member) {
                alias.insert(*member, stays);
            }
        }
    }
    if alias.is_empty() {
        return body.clone();
    }
    without(body, &alias)
}

fn updates(stmt: &Statement, name: Name) -> bool {
    matches!(stmt, Statement::Accum(a) if a.name == name)
}

/// Whether `stmt`, or a statement nested in it, reads `name`.
fn reads(stmt: &Arc<Statement>, name: Name) -> bool {
    let mut found = false;
    Body::new(vec![stmt.clone()]).walk(&mut |here| {
        let stmt = here.stmt();
        found |= !updates(stmt, name)
            && (stmt.deps().contains(&name) || stmt.expressions().iter().any(|e| e.reads(name)));
    });
    found
}

/// Whether the congruent accumulator `name` can go now: it is read nowhere in the scope that updates it but by its
/// update.
fn can_go(body: &Body, name: Name) -> bool {
    scope_of(body, name).is_some_and(|scope| !scope.stmts().iter().any(|stmt| reads(stmt, name)))
}

/// The body whose own statements hold the update of the accumulator `name`.
fn scope_of(body: &Body, name: Name) -> Option<Body> {
    if body.stmts().iter().any(|stmt| updates(stmt, name)) {
        return Some(body.clone());
    }
    body.stmts()
        .iter()
        .flat_map(|stmt| stmt.nested())
        .find_map(|child| scope_of(&child, name))
}

/// `body` without the updates of the accumulators `alias` names, every read of one reading what it maps to.
fn without(body: &Body, alias: &HashMap<Name, Name>) -> Body {
    let rename = |_: crate::statement::Roles, name: Name| alias.get(&name).copied();
    let empty = HashMap::new();
    let stmts = body
        .stmts()
        .iter()
        .filter(|stmt| !alias.keys().any(|name| updates(stmt, *name)))
        .map(|stmt| {
            let nested = stmt.nested();
            let shell = if nested.is_empty() {
                stmt.clone()
            } else {
                with_bodies(stmt, nested.iter().map(|_| Body::empty()).collect())
            };
            let renamed = Statement::rewrite(
                &shell,
                &crate::protocol::Rewrite {
                    rename: &rename,
                    sigma: &empty,
                    axis_fn: None,
                },
            );
            if nested.is_empty() {
                renamed
            } else {
                with_bodies(
                    &renamed,
                    nested.iter().map(|child| without(child, alias)).collect(),
                )
            }
        })
        .collect();
    body.rebuilt(stmts)
}
