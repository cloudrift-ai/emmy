//! Value numbering of a body with coordinates abstracted, and the one comparison of two bodies it gives.
//!
//! A statement's NUMBER is its statement type and payload over its operands' numbers, with every maximal
//! coordinate-only index expression a PARAMETER of the statement, numbered by first appearance. A reduce binds the
//! parameters that mention its axis. Commutative operands order by number. A read of a buffer the body has stored to
//! names what was stored, so the order of effects is in the numbers of the stores.
//!
//! A body is a BLOCK ([`block`]): what it gives is the numbers of its stores, sorted. Two bodies are compared by
//! that, with the buffers spelled as the question needs: by name, by place, by nothing, by role, or with one picked
//! out. The integers a block reads at may stand apart from its number, and then say how far two copies lie from one
//! another.
//!
//! Statements are numbered by position in the pre-order walk, so no statement is keyed by object identity.

pub mod advance;
pub mod block;
pub mod congruence;
pub mod digest;
pub mod key;
pub mod same;
pub mod values;

pub use advance::*;
pub use block::*;
pub use congruence::*;
pub use digest::*;
pub use key::*;
pub use same::*;
pub use values::*;
