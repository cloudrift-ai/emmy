//! Things that stand at places in a row: what each argument of one computation is at any place.

use std::collections::HashMap;

use super::{kept_name, solve};
use crate::Name;
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, SimplifyCtx};
use crate::field::Exprs;

/// The copies of one computation as the solver reads them: what each argument is at any place.
///
/// The copies are the places of one computation, each a row of the arguments it passes, with the place it stands at
/// as one argument more. The solver ([`solve`]) says the parameters and what every argument is of them. Where the
/// place is a parameter of its own and each copy passes every other parameter alike, the arguments at any place are
/// what the solver says they are with the place put there. The copies a sum reads, the branches a select picks by a
/// coordinate, the steps of a walk and the tellings of one value at integers in a row are read so.
pub(crate) struct Placed {
    /// What each argument is of the parameters.
    stands: Vec<Expression>,
    /// What each parameter is, but the place: what every copy passes for it.
    passed: HashMap<Name, Expression>,
    /// The parameter the place is, and what the place is past it.
    place: (Name, i64),
    /// How far each argument moves from one place to the next.
    pub by: Vec<i64>,
    /// How many values the place takes from the first to the last.
    pub side: u128,
}

impl Placed {
    /// The copies `rows`, each its arguments and the place it stands at, under the ranges `ctx`. `None` where the
    /// solver has no answer, where the place is no parameter taken once, or where two copies pass another parameter
    /// two ways.
    pub(crate) fn of(rows: &[(&[Expression], i64)], ctx: &SimplifyCtx) -> Option<Placed> {
        let width = rows.first()?.0.len();
        if rows.iter().any(|(args, _)| args.len() != width) {
            return None;
        }
        // The place is stated first: of two parameters that say as much, the solver takes the one stated first.
        let table: Vec<Vec<Expression>> = (rows.iter())
            .map(|(args, place)| {
                let place = Expression::int(*place);
                [place].into_iter().chain(args.iter().cloned()).collect()
            })
            .collect();
        let given: Vec<&SimplifyCtx> = rows.iter().map(|_| ctx).collect();
        let solved = solve(&table, &given, &|_| false)?;
        let stood = Affine::of(&solved.stands[0], &|_| true)?;
        let [(place, 1)] = stood
            .terms
            .iter()
            .map(|(name, by)| (*name, *by))
            .collect::<Vec<_>>()[..]
        else {
            return None;
        };
        let (mut passed, mut side) = (HashMap::new(), None);
        for at in 0..solved.sides.len() {
            let name = kept_name(at);
            if name == place {
                side = Some(solved.sides[at]);
                continue;
            }
            let first = &solved.passed[0][at];
            if solved.passed.iter().any(|copy| copy[at] != *first) {
                return None;
            }
            passed.insert(name, first.clone());
        }
        let by: Option<Vec<i64>> = (solved.stands[1..].iter())
            .map(|held| match held.reads(place) {
                true => Affine::of(held, &|_| true)?.terms.get(&place).copied(),
                false => Some(0),
            })
            .collect();
        Some(Placed {
            stands: solved.stands[1..].to_vec(),
            passed,
            place: (place, stood.constant),
            by: by?,
            side: side?,
        })
    }

    /// Whether some argument moves from one place to the next.
    pub(crate) fn moves(&self) -> bool {
        self.by.iter().any(|by| *by != 0)
    }

    /// The arguments at the place `place`.
    pub(crate) fn at(&self, place: &Expression) -> Exprs {
        let (name, past) = self.place;
        let on = Expression::binary(Operation::Subtract, place.clone(), Expression::int(past));
        let mut held = self.passed.clone();
        held.insert(name, on);
        (self.stands.iter())
            .map(|stands| stands.substitute(&held))
            .collect()
    }

    /// The arguments at the integer `place`, where each is an integer there.
    pub(crate) fn integers_at(&self, place: i64) -> Option<Vec<i64>> {
        let held = self.at(&Expression::int(place));
        let integer = |held: &Expression| {
            let held = held.simplify(&SimplifyCtx::empty()).ok()?;
            held.literal_value()?.int()
        };
        held.iter().map(integer).collect()
    }

    /// The place at which the arguments are the integers `row`: `None` where they are those at no place, or where
    /// no argument moves and every place holds them.
    pub(crate) fn place_of(&self, row: &[i64]) -> Option<i64> {
        let moving = self.by.iter().position(|by| *by != 0)?;
        let apart = row.get(moving)? - self.integers_at(0)?[moving];
        let place = (apart % self.by[moving] == 0).then(|| apart / self.by[moving])?;
        (self.integers_at(place)? == row).then_some(place)
    }
}
