//! What the parameters of a subroutine are: each expression a value reads of the coordinates around it, whole.
//!
//! A value's cone reads the outside through its arguments, and each argument is a parameter as it stands: nothing is
//! read into digits and no offset is moved. What the parameters of the subroutine are is solved from the table of
//! what the values of one way hold at each ([`crate::solver`]).

use std::collections::HashMap;
use std::sync::Arc;

use super::outline::Passed;
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::expr::{Expression, SimplifyCtx};

/// One parameter at one value: the expression passed for it, and the axis where it is a coordinate over one of
/// symbolic extent, which is read as it is.
#[derive(Clone, Debug)]
pub(super) struct Parameter {
    value: Expression,
    axis: Option<Dim>,
    tested: bool,
}

impl Parameter {
    /// The parameter a value passes one integer for.
    pub(super) fn literal(value: i64) -> Parameter {
        Parameter {
            value: Expression::int(value),
            axis: None,
            tested: false,
        }
    }

    /// What a value passes for the parameter.
    pub(super) fn value(&self) -> &Expression {
        &self.value
    }

    /// Whether the value reads it only as the bound of a test, and at no place of a buffer.
    pub(super) fn tested(&self) -> bool {
        self.tested
    }

    /// The axis it stands over and the coordinate it is, where it is one read as it is.
    pub(super) fn axis(&self) -> Option<(&Dim, &Expression)> {
        self.axis.as_ref().map(|extent| (extent, &self.value))
    }

    /// The parameter where each coordinate `at` names stands at what it says, under the ranges `ctx`.
    pub(super) fn at(&self, at: &HashMap<Name, Expression>, ctx: &SimplifyCtx) -> Parameter {
        let value = self.value.substitute(at);
        let value = value.simplify(ctx).unwrap_or(value);
        Parameter {
            axis: self.axis.clone().filter(|_| value.as_var().is_some()),
            value,
            tested: self.tested,
        }
    }
}

/// The name of the parameter at `place` in the arguments ([`made_of`]).
pub(super) fn parameter(place: usize) -> Name {
    Name::new(&format!("_p{place}"))
}

/// `passed`, expressions of the coordinates `axes`, as parameters: each is one, in the order the value reads them.
/// `None` where one takes no range of values a kernel has.
pub(super) fn made_of(
    passed: &[Passed],
    axes: &HashMap<Name, Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> Option<(Vec<Expression>, Vec<Parameter>)> {
    let end = |value: i128| i64::try_from(value).ok().filter(|end| end.abs() < 1 << 40);
    let mut parameters = Vec::with_capacity(passed.len());
    for held in passed {
        let own = held.value.as_var().and_then(|name| axes.get(name));
        let axis = own
            .filter(|axis| !axis.extent.is_static())
            .map(|axis| axis.extent.clone());
        if axis.is_none() {
            let range = held.value.range(ctx)?;
            end(range.lo).and(end(range.hi))?;
        }
        parameters.push(Parameter {
            value: held.value.clone(),
            axis,
            tested: held.tested,
        });
    }
    let arguments = (0..passed.len()).map(|place| Expression::var(&parameter(place)));
    Some((arguments.collect(), parameters))
}
