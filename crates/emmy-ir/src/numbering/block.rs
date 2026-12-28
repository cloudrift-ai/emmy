//! A block: a body seen from outside, by what it stores.
//!
//! A subroutine, a term of a sum, a branch of a select and a step of a walk are the block that stores their value at
//! the coordinates it is computed over. What the block reads of the outside, its buffers, are its inputs, and the
//! caller says how each is spelled: by its name where two blocks are to read the same buffers, by its place where the
//! buffers are parameters, by nothing where any buffer will do.
//!
//! What a store computes is its number and the coordinate expressions the number is applied to ([`Numbering`]), so
//! neither where a statement stands nor what it is called is read.

use super::{Key, Number, Numbering, Value, hash_parts, params_key, value_numbers};
use crate::Name;
use crate::body::{Body, StmtRef};
use crate::statement::Statement;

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
    value_numbers(body, input).number()
}
