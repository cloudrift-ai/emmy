//! A block: a body seen from outside, by what it stores.
//!
//! A subroutine, a term of a sum, a branch of a select and a step of a walk are the block that stores their value at
//! the coordinates it is computed over. What the block reads of the outside, its buffers, are its inputs, and the
//! caller says how each is spelled: by its name where two blocks are to read the same buffers, by its place where the
//! buffers are parameters, by nothing where any buffer will do. A kernel is a block as it stands: its identity is the
//! number of what it stores, with its buffers keyed by use ([`super::digest`]).
//!
//! What a store computes is its number and the coordinate expressions the number is applied to ([`Numbering`]), so
//! neither where a statement stands nor what it is called is read.

use super::values::{numbered, numbered_at};
use super::{Chains, Key, Number, Numbering, Site, Value, hash_parts, offset_of, params_key};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::axis::{Axis, Dim};
use crate::body::{Body, StmtRef};
use crate::expr::Expression;
use crate::normalize::canonicalize_expressions;
use crate::statement::{Loop, Statement};
use crate::{Name, Result};

/// The extent of a coordinate that stands for any: wider than any the program has, so that no simplification holds
/// for it alone.
const ANY_EXTENT: i64 = 1 << 40;

impl Numbering {
    /// What the statements numbered `from..to` give, sorted: what they store, and under a loop what it folds too. Where
    /// that is nothing, every value there is: a body that stores nothing gives each value it computes, so a value that
    /// reads a fold is told from the fold alone.
    fn given(&self, from: usize, to: usize) -> Vec<&Value> {
        let held = |wanted: &dyn Fn(&Statement) -> bool| -> Vec<&Value> {
            let refs = (from..to).filter(|at| wanted(self.refs[*at].stmt()));
            refs.filter_map(|at| self.numbers[at].as_ref()).collect()
        };
        let stores = |stmt: &Statement| stmt.has_side_effects();
        let folds = |stmt: &Statement| matches!(stmt, Statement::Accum(_));
        let mut given = held(&stores);
        if from > 0 {
            given.extend(held(&folds));
        }
        if given.is_empty() {
            given = held(&|_| true);
        }
        given.sort();
        given
    }

    /// What the whole body gives, as one number.
    pub fn number(&self) -> Number {
        hash_parts(self.given(0, self.refs.len()).into_iter().map(value_key))
    }

    /// What the statement `here` gives, as one number: a value, or what the block of a loop does.
    pub fn statement(&self, here: &StmtRef) -> Number {
        let at = self.ordinal(here);
        match (&self.blocks[at], &self.numbers[at]) {
            (Some((header, params)), _) => {
                let given = self.given(at + 1, self.ends[at]);
                let given = given.into_iter().map(value_key).collect();
                hash_parts([header.clone(), params_key(params), Key::Tuple(given)])
            }
            (None, value) => hash_parts(value.iter().map(value_key)),
        }
    }
}

fn value_key((number, params): &Value) -> Key {
    Key::tuple([Key::Num(number.clone()), params_key(params)])
}

/// What `body` gives, as one number, its buffers spelled by `input`.
pub fn block_number(body: &Body, input: &dyn Fn(&Name) -> Key) -> Number {
    numbered(body, input, Chains::Flat, false).number()
}

/// What the coordinate at `place` of `coordinates` is to `body`: what the body gives, the value `gives` or all it
/// stores, where that coordinate is one, each of `kept` is one, and another stands for all the others, its buffers
/// spelled by `input`. Where the statements stand, what a value is called and which coordinate was stated first are
/// not read. The sums are spelled again, so a sum of two coordinates is one spelling whichever they were.
pub fn role(
    body: &Body,
    gives: Option<Name>,
    coordinates: &[Name],
    place: usize,
    kept: &[Name],
    input: &dyn Fn(&Name) -> Key,
) -> Result<Option<Value>> {
    let [own, rest] = SINGLED.map(Name::from);
    let stands: HashMap<Name, Expression> = (coordinates.iter().enumerate())
        .filter(|(_, name)| !kept.contains(name))
        .map(|(other, name)| {
            let stand = if other == place { own } else { rest };
            (*name, Expression::var(&stand))
        })
        .collect();
    let around: Vec<Name> = kept.iter().copied().chain([own, rest]).collect();
    let singled = body.substitute(&stands);
    let singled = canonicalize_expressions(&singled, &around, true)?;
    let mut numbering = numbered(&over_any(&singled, &around), input, Chains::Flat, false);
    Ok(match gives {
        Some(name) => numbering.values.remove(&name),
        None => Some((numbering.number(), Arc::default())),
    })
}

/// What [`role`] calls the coordinate it asks for, and every other.
const SINGLED: [&str; 2] = ["_self", "_rest"];

fn over_any(body: &Body, around: &[Name]) -> Body {
    let axes = around.iter().rev();
    axes.fold(body.clone(), |inner, name| {
        let axis = Axis::new(name, Dim::static_(ANY_EXTENT), None);
        Body::new(vec![Loop::over(axis, inner)])
    })
}

/// A block with its integers apart: the integer every coordinate expression adds and the extent of every loop. Two
/// blocks of one `number` are one computation at two places, and `integers`, in an order the number fixes, say how far
/// one lies from the other.
#[derive(Debug, Clone)]
pub struct Apart {
    pub number: Number,
    pub integers: Vec<Site>,
    /// The operands of the block that are alike once their integers are left out ([`Numbering::ties`]): for each
    /// of a run, the nodes of the integers it holds. Reading the integers of one as those of another is the same
    /// block.
    pub ties: Vec<Vec<Vec<usize>>>,
}

/// One value of `numbering`, which holds its integers apart: its number with those left out of its parameters, and
/// the integers.
fn set_apart(numbering: &Numbering, value: &Value) -> (Number, Vec<Site>) {
    let (number, integers, _) = set_apart_with_ties(numbering, value);
    (number, integers)
}

/// [`set_apart`], with the operands of the value that are alike once their integers are left out, each by the nodes
/// of the integers it holds ([`Apart::ties`]).
fn set_apart_with_ties(
    numbering: &Numbering,
    (number, params): &Value,
) -> (Number, Vec<Site>, Vec<Vec<Vec<usize>>>) {
    let mut integers = Vec::new();
    let mut at: HashMap<i64, usize> = HashMap::new();
    let form = params.iter().map(|param| match offset_of(param) {
        Some(site) => {
            // An integer inside a subroutine the value calls has no node of the value.
            let node = numbering.sites[site as usize].place;
            if node != 0 {
                at.insert(site, node);
            }
            integers.push(numbering.sites[site as usize]);
            Key::None
        }
        None => Key::Param(param.clone()),
    });
    let form = Key::Tuple(form.collect());
    let held = |side: &Vec<i64>| -> Option<Vec<usize>> {
        side.iter().map(|site| at.get(site).copied()).collect()
    };
    let ties = (numbering.ties.iter())
        .filter_map(|run| run.iter().map(held).collect::<Option<Vec<_>>>())
        .collect();
    (hash_parts([Key::Num(number.clone()), form]), integers, ties)
}

impl Apart {
    pub fn of(body: &Body, input: &dyn Fn(&Name) -> Key) -> Apart {
        let numbering = numbered(body, input, Chains::Flat, true);
        let mut stores: Vec<(Number, Vec<Site>)> = (numbering.given(0, numbering.refs.len()))
            .into_iter()
            .map(|value| set_apart(&numbering, value))
            .collect();
        let values = |sites: &[Site]| sites.iter().map(|site| site.value).collect::<Vec<_>>();
        stores.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| values(&a.1).cmp(&values(&b.1))));
        let (numbers, integers): (Vec<Key>, Vec<Vec<Site>>) = stores
            .into_iter()
            .map(|(number, integers)| (Key::Num(number), integers))
            .unzip();
        Apart {
            number: hash_parts(numbers),
            integers: integers.concat(),
            ties: Vec::new(),
        }
    }

    /// The value `name` of `body` as the block that stores it at the coordinates `around`, each of any extent, with
    /// its integers apart: what the rule for what is a subroutine compares two values by. Where its statements stand
    /// and what they are called is not read. The nodes `places` are places: each an integer set apart that is no
    /// number the body spells. A subroutine the value calls is told whole, its integers no integers of the value.
    pub fn value(
        body: &Body,
        name: Name,
        around: &[Name],
        input: &dyn Fn(&Name) -> Key,
        places: &HashSet<usize>,
    ) -> Option<Apart> {
        let over = over_any(body, around);
        let ahead = HashMap::new();
        let numbering = numbered_at(&over, input, Chains::Flat, true, places, false, &ahead);
        let (number, integers, ties) =
            set_apart_with_ties(&numbering, numbering.values.get(&name)?);
        Some(Apart {
            number,
            integers,
            ties,
        })
    }

    pub fn values(&self) -> Vec<i64> {
        self.integers.iter().map(|site| site.value).collect()
    }
}
