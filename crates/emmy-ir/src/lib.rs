//! The compiler's statement and expression vocabulary, in Rust: the statement types every IR layer shares, bodies
//! and their text, value numbering, identity and normalization. Pure Rust; the Python extension beside it
//! (`emmy-ir-py`) wraps these types as the classes `emmy.compiler.ir.stmt` and `emmy.compiler.ir.expression` export.

pub mod axis;
pub mod body;
pub mod dtype;
pub mod elementwise;
pub mod expr;
pub mod field;
// Its arms spell second names (`O::Add | O::Sum`), which are one operation now: they leave with the arms.
#[allow(unreachable_patterns)]
pub mod fingerprint;
pub mod fragment;
mod hash;
pub mod identity;
pub mod input;
pub mod memo;
mod name;
pub mod normalize;
pub mod numbering;
pub mod order;
pub mod protocol;
mod solver;
pub mod statement;
pub mod text;
pub mod types;

pub use name::Name;

/// What a function of this crate refuses: a bad value, a wrong type, a division by zero, a missing key, an operation
/// with no host form. The extension maps each onto the Python exception of the same name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Value(String),
    Type(String),
    Key(String),
    ZeroDivision,
    NotImplemented(String),
    /// An expression nested past what the compiler walks: the Python side raises `RecursionError`.
    Recursion(String),
    /// A question about a kernel that its reader cannot answer, named: neither a yes nor a no. The Python side raises
    /// `NotTold`.
    NotTold(String),
    /// What the caller asked for is gone and its replacement is not written: the text says what it was
    /// ([`not_built`]). The Python side raises `NotBuilt`.
    NotBuilt(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Value(m)
            | Error::Type(m)
            | Error::NotImplemented(m)
            | Error::Recursion(m)
            | Error::NotTold(m)
            | Error::NotBuilt(m) => f.write_str(m),
            Error::Key(m) => write!(f, "{m:?}"),
            Error::ZeroDivision => f.write_str("integer division or modulo by zero"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The value of a result whose error type has no values: an infallible walk through a fallible one.
pub fn infallible<T>(result: std::result::Result<T, std::convert::Infallible>) -> T {
    match result {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

/// The answer of an entry point whose code is gone and whose replacement is not written: `what` it was.
pub(crate) fn not_built<T>(what: &str) -> Result<T> {
    Err(Error::NotBuilt(format!("not built: {what}")))
}

pub fn value_error(message: impl Into<String>) -> Error {
    Error::Value(message.into())
}

/// A closed set of spellings as an enum: one text per variant, `Display` and `FromStr` over them, and `ALL` in
/// declaration order. Strings of the set exist only where the text is read or written.
#[macro_export]
macro_rules! closed_set {
    ($(#[$attr:meta])* $vis:vis enum $Name:ident ($what:literal) { $( $Variant:ident = $text:literal, )* }) => {
        $(#[$attr])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        $vis enum $Name { $( $Variant, )* }

        impl $Name {
            pub const ALL: &[$Name] = &[ $( $Name::$Variant, )* ];

            pub fn text(self) -> &'static str {
                match self { $( $Name::$Variant => $text, )* }
            }
        }

        impl std::fmt::Display for $Name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.text())
            }
        }

        impl std::str::FromStr for $Name {
            type Err = $crate::Error;

            fn from_str(text: &str) -> $crate::Result<$Name> {
                match text {
                    $( $text => Ok($Name::$Variant), )*
                    _ => Err($crate::Error::Value(format!(concat!("no ", $what, " {}"), text))),
                }
            }
        }
    };
}

/// A lock's guard, reopened when a panic elsewhere poisoned it: the data behind every lock here is a memo, which a
/// torn update cannot leave inconsistent.
pub fn locked<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
