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

#[cfg(test)]
mod tests {
    use super::merge_congruent_states;
    use crate::normalize::normalize_uncached;
    use crate::normalize::testing::*;
    use crate::statement::Statement;

    /// The accumulators of the normal form of `given`, and its text.
    fn states(given: &str) -> (usize, String) {
        let normal = normalize_uncached(&body(given)).unwrap();
        let mut accums = 0;
        normal
            .walk(&mut |here| accums += usize::from(matches!(&**here.stmt(), Statement::Accum(_))));
        (accums, text(&normal))
    }

    #[test]
    fn two_seeded_reductions_of_one_value_are_one_read_where_the_first_is() {
        let (accums, listing) = states(
            "
      for a in 0..4:
        for b in 0..4:
          x = load X[a, b]
          acc1 <- add(acc1, x)
          y = load X[a, b]
          acc2 <- add(acc2, y)
        v = add(acc1, acc2)
        Y[a] = v
            ",
        );
        assert_eq!(accums, 1, "{listing}");
        assert!(listing.contains("v0 = 2 * acc0"), "{listing}");
    }

    #[test]
    fn twin_online_softmax_states_are_one_pair() {
        let (accums, listing) = states(
            "
      for r in 0..4:
        for k in 0..16:
          s = load S[r, k]
          g1 = maximum(m1, s)
          d1 = subtract(m1, g1)
          b1 = exp(d1)
          e1 = subtract(s, g1)
          p1 = exp(e1)
          lb1 = multiply(l1, b1)
          l1 <- add(lb1, p1) over k
          m1 <- maximum(m1, s) over k
          t = load S[r, k]
          g2 = maximum(m2, t)
          d2 = subtract(m2, g2)
          b2 = exp(d2)
          e2 = subtract(t, g2)
          p2 = exp(e2)
          lb2 = multiply(l2, b2)
          l2 <- add(lb2, p2) over k
          m2 <- maximum(m2, t) over k
        Y[r] = l1
        Z[r] = l2
        M[r] = m1
        N[r] = m2
            ",
        );
        assert_eq!(accums, 2, "{listing}");
        assert_eq!(listing.matches("exp(").count(), 2, "{listing}");
    }

    #[test]
    fn twin_pivots_read_inside_the_loop_are_one() {
        let (accums, listing) = states(
            "
      for r in 0..4:
        for k in 0..16:
          s = load S[r, k]
          g1 = maximum(m1, s)
          W1[r, k] = g1
          m1 <- maximum(m1, s) over k
          t = load S[r, k]
          g2 = maximum(m2, t)
          W2[r, k] = g2
          m2 <- maximum(m2, t) over k
        Y[r] = m1
        Z[r] = m2
            ",
        );
        assert_eq!(accums, 1, "{listing}");
    }

    /// The total that is read while it runs is the one that stays, wherever it stands.
    #[test]
    fn a_total_beside_one_that_is_read_while_it_runs_is_that_one() {
        for [read, other] in [["s", "r"], ["r", "s"]] {
            let (accums, listing) = states(&format!(
                "
      for i in 0..4:
        for k in 0..16:
          x = load X[i, k]
          s <- add(s, x) over k
          r <- add(r, x) over k
          t <- add(t, {read}) over k
        v = {other} * t
        Y[i] = v
            "
            ));
            assert_eq!(accums, 2, "{listing}");
        }
    }

    /// What reads the first total is outside a deeper loop that folds it again, and nothing reads a total that placement
    /// has merged away: neither stands in for the first.
    #[test]
    fn a_total_the_readers_of_the_first_do_not_reach_does_not_stay() {
        let kernel = body(
            "
      for i in 0..4:
        for k in 0..16:
          x = load X[i, k]
          s <- add(s, x) over k
        for j in 0..4:
          for l in 0..16:
            y = load X[i, l]
            r <- add(r, y) over l
            t <- add(t, r) over l
          P[i, j] = t
        Y[i] = s
            ",
        );
        for other in ["r", "gone"] {
            let group = ["s", other].map(crate::Name::from).to_vec();
            assert_eq!(merge_congruent_states(&kernel, &[group]), kernel);
        }
    }

    #[test]
    fn reductions_of_two_values_stay_two() {
        let (_, listing) = states(
            "
      for r in 0..4:
        for k in 0..16:
          s = load S[r, k]
          m1 <- maximum(m1, s) over k
          t = load T[r, k]
          m2 <- maximum(m2, t) over k
        Y[r] = m1
        Z[r] = m2
            ",
        );
        // One subroutine folds them, called over each of the two buffers.
        assert_eq!(listing.matches(" = call s_").count(), 2, "{listing}");
    }

    /// An unseeded loop's accumulators start from whatever they held before it, which need not agree.
    #[test]
    fn unseeded_accumulators_stay_two() {
        let (accums, listing) = states(
            "
      for k in 0..8 seed=false:
        x = load X[k]
        left <- add(left, x) over k
        right <- add(right, x) over k
      O[0] = left
      P[0] = right
            ",
        );
        assert_eq!(accums, 2, "{listing}");
    }

    /// A fold over two loops is seeded at the outer one, which the inner one seeds nothing under: two equal folds over
    /// the loops of a split loop are one, and the form is final.
    #[test]
    fn two_equal_folds_over_the_loops_of_a_split_loop_are_one() {
        let source = "
      for i in 0..512:
        x = load X[i / 256]
        v = exp(x)
        l <- add(l, v) over i
      for j in 0..512:
        y = load X[j / 256]
        w = exp(y)
        r <- add(r, w) over j
      A[0] = l
      B[0] = r
            ";
        let (accums, listing) = states(source);
        assert_eq!(accums, 1, "{listing}");
        assert_eq!(text(&afresh(&listing)), listing, "not final");
    }

    /// A member read ahead of its update after the first member's update has no equal value placement can merge it
    /// into, so it stays; what it computes is still the old value.
    #[test]
    fn a_member_read_after_the_first_update_stays() {
        let (accums, listing) = states(
            "
      for r in 0..4:
        for k in 0..16:
          s = load S[r, k]
          m1 <- maximum(m1, s) over k
          g2 = maximum(m2, s)
          W[r, k] = g2
          m2 <- maximum(m2, s) over k
        Y[r] = m1
        Z[r] = m2
            ",
        );
        assert_eq!(accums, 2, "{listing}");
    }
}
