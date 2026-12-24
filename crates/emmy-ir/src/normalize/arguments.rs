//! What the parameters of a subroutine are: each expression a value reads of the coordinates around it, whole.
//!
//! A value's cone reads the outside through its arguments, and each argument is a parameter as it stands: nothing is
//! read into digits and no offset is moved. What the parameters of the subroutine are is solved from the table of
//! what the values of one way hold at each ([`super::solve`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::outline::Passed;
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, SimplifyCtx};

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

    /// Whether this and `other` are two coordinates that are no one coordinate: each a sum of coordinates, neither
    /// the other taken some integer times with an integer more. An integer is none, and neither is `7 - i` beside `i`.
    pub(super) fn apart_from(&self, other: &Parameter) -> bool {
        let sum = |held: &Parameter| Affine::of(&held.value, &|_| true);
        let (Some(Affine { terms: own, .. }), Some(Affine { terms: base, .. })) =
            (sum(self), sum(other))
        else {
            return false;
        };
        let multiple = |of: &BTreeMap<Name, i64>, by: &BTreeMap<Name, i64>| {
            let times = by
                .iter()
                .next()
                .and_then(|(name, each)| Some(of.get(name)? / each));
            times.is_some_and(|times| {
                of.len() == by.len()
                    && by
                        .iter()
                        .all(|(name, each)| of.get(name) == Some(&(each * times)))
            })
        };
        !own.is_empty() && !base.is_empty() && !multiple(&own, &base) && !multiple(&base, &own)
    }

    /// The axis it stands over and the coordinate it is, where it is one read as it is.
    pub(super) fn axis(&self) -> Option<(&Dim, &Expression)> {
        self.axis.as_ref().map(|extent| (extent, &self.value))
    }
}

/// Whether the trips of the coordinate `name` repeat what `parameters` are between them: they read it through
/// quotients and remainders of it alone, which take fewer values between them than it has trips. Each takes as many
/// as it has values: a row read as `m / 4` over ten trips of `m` is three rows, and one read as `m / 4` beside
/// `m % 4` is every one of them. What a quotient stands in decides nothing: a clamp of one moves with it.
pub(super) fn repeated_over(parameters: &[Parameter], name: Name, ctx: &SimplifyCtx) -> bool {
    let count = |held: &Expression| {
        let range = held.range(ctx)?;
        i64::try_from(range.hi - range.lo + 1).ok()
    };
    let Some(trips) = count(&Expression::var(&name)) else {
        return false;
    };
    // Whether `held` reads the coordinate through such parts alone, each into `counts` with how many values it takes.
    fn through(
        held: &Expression,
        name: Name,
        count: &dyn Fn(&Expression) -> Option<i64>,
        counts: &mut BTreeMap<String, i64>,
    ) -> bool {
        let part = match held.operation() {
            Some((Operation::Divide | Operation::Remainder, [of, by])) => {
                by.int_literal().is_some() && of.free_vars().iter().all(|read| *read == name)
            }
            _ => false,
        };
        if part && let Some(values) = count(held) {
            counts.insert(held.text(), values);
            return true;
        }
        let mut alone = held.as_var() != Some(&name);
        held.each_child(&mut |child| alone = alone && through(child, name, count, counts));
        alone
    }
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    if !(parameters.iter()).all(|held| through(&held.value, name, &count, &mut counts)) {
        return false;
    }
    let values = (counts.values()).try_fold(1i64, |all, count| all.checked_mul(*count));
    !counts.is_empty() && values.is_some_and(|values| values < trips)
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
