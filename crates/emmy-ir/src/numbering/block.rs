//! A block: a body seen from outside, by what it stores.
//!
//! A subroutine, a term of a sum, a branch of a select and a step of a walk are the block that stores their value at
//! the coordinates it is computed over. What the block reads of the outside, its buffers, are its inputs, and the
//! caller says how each is spelled: by its name where two blocks are to read the same buffers, by its place where the
//! buffers are parameters, by nothing where any buffer will do. A kernel's identity does not read a block yet: it
//! hashes the scope tree ([`super::digest`]).
//!
//! What a store computes is its number and the coordinate expressions the number is applied to ([`Numbering`]), so
//! neither where a statement stands nor what it is called is read.

use super::values::numbered;
use super::{Chains, Key, Number, Site, hash_parts, offset_of, params_key};
use crate::Name;
use crate::body::Body;

/// What `body` stores, as one number: its stores, each by what it computes and where, its buffers spelled by `input`.
pub fn block_number(body: &Body, input: &dyn Fn(&Name) -> Key) -> Number {
    let numbering = numbered(body, input, Chains::Flat, false);
    let mut stores: Vec<Key> = (numbering.stores.iter())
        .map(|(number, params)| Key::tuple([Key::Num(number.clone()), params_key(params)]))
        .collect();
    stores.sort();
    hash_parts(stores)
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
        let numbering = numbered(body, input, Chains::Flat, true);
        let mut stores: Vec<(Number, Vec<Site>)> = (numbering.stores.iter())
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
