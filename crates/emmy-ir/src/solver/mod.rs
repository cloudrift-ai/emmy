//! What is left of the search for a box: a coordinate read in its digits ([`digits`]), which the simplifier and the
//! readers of a kernel ask, and the exact box of a small set of cells ([`exact`]), found by trying every one, which a
//! test may hold an answer to. The search itself, which found the parameters of one computation at several places by
//! trying sets of columns, is gone: the readers of a kernel's meaning ask the decision procedure
//! ([`crate::expr::presburger`]) instead.

pub(crate) mod digits;
#[cfg(test)]
mod exact;
