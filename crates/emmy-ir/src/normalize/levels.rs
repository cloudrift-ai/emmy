//! A kernel's loops, each shared by every statement that may share it.

use crate::Result;
use crate::body::Body;

pub(super) fn loops_shared(body: &Body) -> Result<Body> {
    Ok(body.clone())
}

#[cfg(test)]
mod tests;
