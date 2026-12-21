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

use super::values::numbered;
use super::{
    Chains, Key, Number, Numbering, Parameters, Site, Value, argument_of, hash_parts, offset_of,
    params_key, spelled_key,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::axis::{Axis, Dim};
use crate::body::{Body, StmtRef};
use crate::expr::{ExprClass, Expression, Interval, SimplifyCtx};
use crate::field::Exprs;
use crate::normalize::canonical::value_canonical;
use crate::normalize::{canonicalize_expressions, inner_ctx, summed};
use crate::statement::{Call, Loop, Statement};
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
    numbered(body, input, Chains::Flat, Parameters::Coordinates).number()
}

/// The value `name` of `body` as the block that stores it at the coordinates `around`, each of any extent: its number
/// and the coordinate expressions it is read at. Where its statements stand and what they are called is not read: it is
/// what the normal form shares equal values by.
pub fn value_in(
    body: &Body,
    name: Name,
    around: &[Name],
    input: &dyn Fn(&Name) -> Key,
) -> Option<Value> {
    let mut numbering = numbered(
        &over_any(body, around),
        input,
        Chains::Flat,
        Parameters::Coordinates,
    );
    numbering.values.remove(&name)
}

fn over_any(body: &Body, around: &[Name]) -> Body {
    let axes = around.iter().rev();
    axes.fold(body.clone(), |inner, name| {
        let axis = Axis::new(name, Dim::static_(ANY_EXTENT), None);
        Body::new(vec![Loop::over(axis, inner)])
    })
}

/// What the coordinate at `place` of `coordinates` is to `body`: what the body gives, the value `gives` or all it
/// stores, where that coordinate is one, each of `kept` is one, and a third stands for all the others, with no buffer
/// named. Two coordinates of one role are the block's to swap, as far as that tells. The sums are spelled again, so a
/// sum of two coordinates is one spelling whichever they were.
pub fn role(
    body: &Body,
    gives: Option<Name>,
    coordinates: &[Name],
    place: usize,
    kept: &[Name],
) -> Result<Option<Value>> {
    let [own, rest] = [Name::from("_self"), Name::from("_rest")];
    let stands: HashMap<Name, Expression> = (coordinates.iter().enumerate())
        .filter(|(_, name)| !kept.contains(name))
        .map(|(other, name)| {
            let stand = if other == place { own } else { rest };
            (*name, Expression::var(&stand))
        })
        .collect();
    let around: Vec<Name> = kept.iter().copied().chain([own, rest]).collect();
    let singled = body.map_each(&mut |stmt| Statement::substitute(stmt, &stands));
    let singled = canonicalize_expressions(&singled, &around, true)?;
    Ok(match gives {
        Some(name) => value_in(&singled, name, &around, &|_| Key::None),
        None => {
            let number = block_number(&over_any(&singled, &around), &|_| Key::None);
            Some((number, Vec::new()))
        }
    })
}

/// One place a block reads or stores: the buffer, or the state a called subroutine is, the index, and the ranges of
/// the coordinates the block binds around it.
pub struct Touch {
    pub stmt: Arc<Statement>,
    pub of: Name,
    pub stores: bool,
    pub index: Exprs,
    pub ctx: SimplifyCtx,
}

/// Everything `body` touches at an index, in order, its coordinates in the ranges `ctx`.
pub fn touches(body: &Body, ctx: &SimplifyCtx) -> Vec<Touch> {
    let mut out = Vec::new();
    for stmt in body.stmts() {
        let (of, stores, index) = match &**stmt {
            Statement::Load(load) => (load.input, false, &load.index),
            Statement::Write(write) => (write.output, true, &write.index),
            Statement::Call(call) => (state_of(call), false, &call.args),
            _ => {
                let inner = inner_ctx(ctx, stmt);
                let nested = stmt.nested();
                out.extend(nested.iter().flat_map(|child| touches(child, &inner)));
                continue;
            }
        };
        out.push(Touch {
            stmt: stmt.clone(),
            of,
            stores,
            index: index.clone(),
            ctx: ctx.clone(),
        });
    }
    out
}

/// A place of a buffer: the buffer, or the state a called subroutine is, and a position of its index.
pub type Place = (Name, usize);

/// One entry of an index at its place: in the one spelling of a sum, and the range it takes over the coordinates
/// around it, `None` where it has no ends.
pub struct Entry {
    pub index: Expression,
    pub range: Option<Interval>,
}

/// What `touches` hold at each place: every entry of an index there, in order.
pub fn places(touches: impl IntoIterator<Item = Touch>) -> BTreeMap<Place, Vec<Entry>> {
    let mut out: BTreeMap<Place, Vec<Entry>> = BTreeMap::new();
    for touch in touches {
        for (position, entry) in touch.index.iter().enumerate() {
            let index = summed(entry, &touch.ctx);
            let range = index.range(&touch.ctx);
            let held = out.entry((touch.of, position)).or_default();
            held.push(Entry { index, range });
        }
    }
    out
}

/// How far `entries` reach between them: `None` where one has no ends.
pub fn reach(entries: &[Entry]) -> Option<Interval> {
    let mut ranges = entries.iter().map(|entry| entry.range);
    let first = ranges.next()??;
    ranges.try_fold(first, |held, range| Some(held.hull(range?)))
}

/// A name for what `call` reads at its arguments: what its subroutine computes, over the buffers it reads.
fn state_of(call: &Call) -> Name {
    let buffers: Vec<&str> = call.target.buffers.iter().map(|name| &**name).collect();
    Name::from(format!("{}({})", call.target.name, buffers.join(", ")).as_str())
}

/// `index` with each name what `stands` says, in the one spelling of these names: whatever order its terms, its
/// operands and the sides of its tests were written in.
fn spelled_over(index: &Expression, stands: &dyn Fn(&Name) -> Name) -> Expression {
    let names = index.free_vars().into_iter();
    let sigma: HashMap<Name, Expression> = names
        .map(|name| (name, Expression::var(&stands(&name))))
        .collect();
    let index = index.substitute(&sigma);
    let mut names: Vec<Name> = index.free_vars().into_iter().collect();
    names.sort();
    let depth = |name: Name| names.iter().position(|held| *held == name);
    value_canonical(
        &index,
        &spelled_key,
        ExprClass::Index,
        Some(&depth),
        None,
        None,
    )
}

/// An index over coordinates of its block, whatever they are called: each with its role, which is the index where it is
/// one, every other coordinate a second and any other name a third, sorted; and the index over the coordinates by
/// their place in that order. Two indices of equal roles are one where the coordinates of each role are one and `over`
/// is equal.
#[derive(PartialEq)]
pub struct Form<T> {
    pub roles: Vec<(String, T)>,
    pub over: Expression,
}

impl<T: Copy + Ord> Form<T> {
    /// The form of `index`, a name of it a coordinate as `coordinate` says, or a value called what `value` says.
    pub fn of(
        index: &Expression,
        coordinate: &dyn Fn(&Name) -> Option<T>,
        value: &dyn Fn(&Name) -> Name,
    ) -> Form<T> {
        let mut roles: Vec<(String, T, Name)> = (index.free_vars().into_iter())
            .filter_map(|own| {
                let role = spelled_over(index, &|name| match coordinate(name) {
                    Some(_) if *name == own => Name::from("_s"),
                    Some(_) => Name::from("_re"),
                    None => Name::from("_val"),
                });
                Some((role.text(), coordinate(&own)?, own))
            })
            .collect();
        roles.sort();
        let place = |name: &Name| roles.iter().position(|(_, _, own)| own == name);
        let over = spelled_over(index, &|name| match place(name) {
            Some(place) => Name::from(format!("_{place:03}").as_str()),
            None => value(name),
        });
        let roles = roles.into_iter().map(|(role, at, _)| (role, at)).collect();
        Form { roles, over }
    }

    pub fn coordinates(&self) -> impl Iterator<Item = T> {
        self.roles.iter().map(|(_, at)| *at)
    }

    /// Whether two coordinates have one role, so the index does not say which is which.
    pub fn alike(&self) -> bool {
        self.roles.windows(2).any(|pair| pair[0].0 == pair[1].0)
    }
}

/// A block with its integers apart: the integer every coordinate expression adds and the extent of every loop. Two
/// blocks of one `number` are one computation at two places, and `integers`, in an order the number fixes, say how far
/// one lies from the other.
#[derive(Debug, Clone)]
pub struct Apart {
    pub number: Number,
    pub integers: Vec<Site>,
}

impl Apart {
    pub fn of(body: &Body, input: &dyn Fn(&Name) -> Key) -> Apart {
        let numbering = numbered(body, input, Chains::Flat, Parameters::Integers);
        let mut stores: Vec<(Number, Vec<Site>)> = (numbering.given(0, numbering.refs.len()))
            .into_iter()
            .map(|(number, params)| {
                let mut integers = Vec::new();
                let form = params.iter().map(|param| match offset_of(param) {
                    Some((_, site)) => {
                        integers.push(numbering.sites[site as usize]);
                        Key::None
                    }
                    None => Key::Param(param.clone()),
                });
                let form = Key::Tuple(form.collect());
                (hash_parts([Key::Num(number.clone()), form]), integers)
            })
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
        }
    }

    pub fn values(&self) -> Vec<i64> {
        self.integers.iter().map(|site| site.value).collect()
    }
}

/// Values of one number with arguments apart ([`Parameters::Arguments`]), as calls of one value. An argument every
/// value passes one constant at stays that constant; arguments every value passes one thing at are one parameter;
/// every other argument is a parameter of its own. Arguments are taken by their places, so a value read at `(i, i)`
/// is a call of one read at `(i, j)`.
#[derive(Debug)]
pub struct Calls {
    /// The constants, in the order of their arguments.
    pub constants: Vec<i64>,
    /// Per value, what it passes for each parameter, the parameters in the order of their first arguments.
    pub passed: Vec<Vec<Expression>>,
}

/// The [`Calls`] of `values` of `numbering`; `None` where they are not one number or a parameter is no argument.
pub fn calls(numbering: &Numbering, values: &[&Value]) -> Option<Calls> {
    let first = values.first()?;
    let argument = |param| argument_of(param).map(|(form, at)| (form, &numbering.arguments[at]));
    let mut taken = Vec::new();
    for (number, params) in values {
        if *number != first.0 || params.len() != first.1.len() {
            return None;
        }
        taken.push(params.iter().map(argument).collect::<Option<Vec<_>>>()?);
    }
    let (mut constants, mut parameters) = (Vec::new(), Vec::<usize>::new());
    for place in 0..first.1.len() {
        let mut passed = taken.iter().map(|held| held[place].1.int_literal());
        let constant = passed.next().flatten();
        if constant.is_some() && passed.all(|other| other == constant) {
            constants.extend(constant);
            continue;
        }
        let one = |other: &usize| taken.iter().all(|held| held[*other].0 == held[place].0);
        if !parameters.iter().any(one) {
            parameters.push(place);
        }
    }
    let passed = taken
        .iter()
        .map(|held| parameters.iter().map(|at| held[*at].1.clone()));
    Some(Calls {
        constants,
        passed: passed.map(|held| held.collect()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::*;

    /// A place holds every entry an index has there, each in one spelling of a sum and with its range: two loads of a
    /// row reach from the first cell either reads to the last, and a store is a place of its own buffer.
    #[test]
    fn a_place_holds_every_entry_read_or_stored_there() {
        let kernel = body(
            "
        for i in 0..4:
          for k in 0..8:
            x = load X[i, k + 2]
            y = load X[i, 1 + k + 4]
            v = x + y
            O[i, k] = v
            ",
        );
        let table = places(touches(&kernel, &SimplifyCtx::empty()));
        let spelled = |place: Place| -> Vec<String> {
            let held = table[&place].iter();
            held.map(|entry| entry.index.text()).collect()
        };
        let x = Name::from("X");
        assert_eq!(spelled((x, 1)), ["k + 2", "k + 5"]);
        assert_eq!(reach(&table[&(x, 0)]), Some(Interval::new(0, 3)));
        assert_eq!(reach(&table[&(x, 1)]), Some(Interval::new(2, 12)));
        assert_eq!(
            reach(&table[&(Name::from("O"), 1)]),
            Some(Interval::new(0, 7))
        );
    }

    /// An entry that reads a name no loop of the block binds has no ends, and neither has the place it is at.
    #[test]
    fn a_place_read_at_a_name_the_block_does_not_bind_has_no_ends() {
        let kernel = body(
            "
        for i in 0..4:
          x = load X[i + j]
          y = load X[0]
          v = x + y
          O[i] = v
            ",
        );
        let table = places(touches(&kernel, &SimplifyCtx::empty()));
        assert_eq!(reach(&table[&(Name::from("X"), 0)]), None);
    }
}
