//! What holds wherever something is read: the integer polyhedron of the tests over coordinates, and the tests that
//! are no constraint on coordinates. The select step reads the tests of a select's branches with it.

use super::coordinates;
use crate::expr::{Constraint, Expression, IntegerPolyhedron, LitType, Num, SimplifyCtx};

/// What holds wherever something is read: the integer polyhedron of the tests over coordinates, and the tests that
/// are no constraint on them, each a conjunct.
#[derive(Clone, Default, PartialEq)]
pub(super) struct Facts {
    held: IntegerPolyhedron,
    rest: Vec<Expression>,
}

impl Facts {
    /// These facts and what `condition` says over the coordinates of `ctx`.
    pub(super) fn with(&self, condition: &Expression, ctx: &SimplifyCtx) -> Facts {
        let (held, rest) = IntegerPolyhedron::of(condition, &coordinates(ctx));
        self.and(&Facts { held, rest })
    }

    /// These facts and that `condition` does not hold, where it is one test: what fails of two says nothing of
    /// either.
    pub(super) fn without(&self, condition: &Expression, ctx: &SimplifyCtx) -> Facts {
        let mut out = self.clone();
        if let Some(test) = Constraint::of(condition, &coordinates(ctx)) {
            // A point that fails an equality lies to one side of it or to the other, where the ranges leave both.
            let mut sides = test.failures();
            sides.retain(|side| {
                let range = side.sum.expression().range(ctx);
                range.is_none_or(|range| range.hi >= 0)
            });
            if let [only] = &sides[..] {
                out.held.constrain(only.clone());
            }
        } else if let Some(failed) = condition.failed(ctx) {
            // A test of more than coordinates fails where the test that holds then does (`i < 7` for `7 == i`).
            out = out.with(&failed, ctx);
        }
        out
    }

    /// Whether they hold at no point.
    pub(super) fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// These facts and `other`'s.
    fn and(&self, other: &Facts) -> Facts {
        let mut out = self.clone();
        for constraint in other.held.constraints() {
            out.held.constrain(constraint.clone());
        }
        for fact in &other.rest {
            if !out.rest.contains(fact) {
                out.rest.push(fact.clone());
            }
        }
        out
    }
}

pub(super) fn truth(holds: bool) -> Expression {
    Expression::literal(Num::Bool(holds), LitType::Bool)
}
