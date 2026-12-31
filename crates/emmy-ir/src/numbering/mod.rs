//! Value numbering of a body with coordinates abstracted.
//!
//! A statement's NUMBER is its statement type and payload over its operands' numbers, with every maximal
//! coordinate-only index expression a PARAMETER of the statement, numbered by first appearance. A reduce binds the
//! parameters that mention its axis. Commutative operands order by number. A read of a buffer the body has stored to
//! names what was stored, so the order of effects is in the numbers of the stores.
//!
//! The one reader left is the order of a pure fragment's statements ([`crate::normalize::fragment_order`]). The
//! identity of a kernel and the comparison of two values, which read the numbers too, are gone, and a fingerprint
//! replaces them.
//!
//! Statements are numbered by position in the pre-order walk, so no statement is keyed by object identity.

pub mod block;
pub mod key;
pub mod values;

pub use block::*;
pub use key::*;
pub use values::*;
