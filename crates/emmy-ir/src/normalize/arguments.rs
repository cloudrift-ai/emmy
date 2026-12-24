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
use crate::expr::{Expression, QuasiAffine, SimplifyCtx, Term};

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
}

/// Whether the trips of the coordinate `name` repeat what `parameters` are between them: they read it through
/// quotients and remainders of it alone, which take fewer values between them than it has trips. Each takes as many
/// as it has values: a row read as `m / 4` over ten trips of `m` is three rows, and one read as `m / 4` beside
/// `m % 4` is every one of them. What a quotient stands in decides nothing: a clamp of one moves with it. A parameter
/// is read as its quasi-affine sum, so a quotient and a remainder are those the sum is written with, however the
/// parameter spelled them.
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
        ctx: &SimplifyCtx,
        count: &dyn Fn(&Expression) -> Option<i64>,
        counts: &mut BTreeMap<String, i64>,
    ) -> bool {
        let Some(sum) = QuasiAffine::with_others(held, ctx) else {
            return false;
        };
        let (left, remainders) = sum.written();
        // The quotients and the remainders the sum is written with, each with what it divides.
        let remainders = remainders.iter().map(|(_, of, by)| {
            let (of, by) = (of.expression(), Expression::int(*by));
            (Expression::binary(Operation::Remainder, of.clone(), by), of)
        });
        let quotients = left.terms.keys().filter_map(|term| match term {
            Term::Quotient(of, _) => Some((term.expression(), of.expression())),
            _ => None,
        });
        // One of the coordinate alone is a part; of anything else, what it divides is read.
        for (part, of) in remainders.chain(quotients) {
            let alone = of.free_vars().iter().all(|read| *read == name);
            match count(&part).filter(|_| alone) {
                Some(values) => drop(counts.insert(part.text(), values)),
                None if !through(&of, name, ctx, count, counts) => return false,
                None => {}
            }
        }
        left.terms.keys().all(|term| match term {
            Term::Name(read) => *read != name,
            Term::Quotient(..) => true,
            Term::Other(_) => {
                let read = term.expression().children();
                (read.iter()).all(|child| through(child, name, ctx, count, counts))
            }
        })
    }
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    if !(parameters.iter()).all(|held| through(&held.value, name, ctx, &count, &mut counts)) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Interval, parse};

    /// Ten trips of `m` repeat what is read of it through a quotient or a remainder alone, however that is
    /// spelled, and not what is read of both, or of `m` itself.
    #[test]
    fn the_trips_of_a_coordinate_repeat_what_is_read_through_its_quotients() {
        let ctx = SimplifyCtx::empty()
            .extend("m", Interval::new(0, 9), None)
            .extend("n", Interval::new(0, 3), None);
        for (passed, repeated) in [
            (&["m / 4"][..], true),
            (&["m % 4"], true),
            (&["m - 4 * (m / 4)"], true),
            (&["(m + 1) / 4"], true),
            (&["minimum(m / 4, 1) + n"], true),
            (&["m / 4", "n"], true),
            (&["m / 4", "m % 4"], false),
            (&["4 * (m / 4) + m % 4"], false),
            (&["m"], false),
            (&["m / 4 + m"], false),
            (&["n"], false),
        ] {
            let parameters: Vec<Parameter> = (passed.iter())
                .map(|value| Parameter {
                    value: parse(value).unwrap(),
                    ..Parameter::literal(0)
                })
                .collect();
            let name = Name::new("m");
            assert_eq!(
                repeated_over(&parameters, name, &ctx),
                repeated,
                "{passed:?}"
            );
        }
    }
}
