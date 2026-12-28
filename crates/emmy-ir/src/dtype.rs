//! Element types by name. The compiler's `DataType` objects live in Python; a statement holds a dtype by its canonical
//! name, which is what every rule here reads.

use crate::closed_set;
use crate::elementwise::Operation;

closed_set! {
    /// An element type: the compiler's `DataType` registry, by canonical name, the two packed pairs included.
    pub enum DType ("dtype") {
        F32 = "f32", F16 = "f16", F64 = "f64", BF16 = "bf16", F8E4M3 = "f8e4m3", F8E5M2 = "f8e5m2",
        I16 = "i16", I32 = "i32", I64 = "i64", U8 = "u8", U16 = "u16", U32 = "u32", U64 = "u64", Bool = "bool",
        F16x2 = "f16x2", F4E2M1x2 = "f4e2m1x2",
    }
}

impl DType {
    /// An integer dtype: arithmetic on them stays in the integer family.
    pub fn is_integer(self) -> bool {
        use DType::*;
        matches!(self, I16 | I32 | I64 | U8 | U16 | U32 | U64)
    }

    /// Whether a value of this type is a whole number: an integer or a truth value.
    pub fn is_whole(self) -> bool {
        self.is_integer() || self == DType::Bool
    }

    /// A floating dtype a literal computes at: what constant folding and the affine fold run over.
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F16 | DType::BF16)
    }

    /// Whether a value of this type is known to hold `value` as it is, unrounded: a float narrower than `f32` may not,
    /// and a number only its least or its greatest exponent reaches is taken for one it rounds. An integer holds the
    /// whole numbers of its range.
    pub fn holds(self, value: f64) -> bool {
        if self.is_whole() {
            let bits = self.width().max(1) - i32::from(self.signed());
            let least = if self.signed() {
                -(2f64.powi(bits))
            } else {
                0.0
            };
            return value.fract() == 0.0 && (least..2f64.powi(bits)).contains(&value);
        }
        let (digits, least) = match self {
            DType::F16 => (11, -14),
            DType::BF16 => (8, -126),
            DType::F8E4M3 => (4, -6),
            DType::F8E5M2 => (3, -14),
            _ => return true,
        };
        // The digits of the mantissa `value` uses, the leading one among them, and the exponent of that one.
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let used = 53 - ((bits & ((1 << 52) - 1)) | (1 << 52)).trailing_zeros() as i32;
        value == 0.0
            || (value.is_infinite() && self != DType::F8E4M3)
            || (used <= digits && (least..=-least).contains(&exponent))
    }

    /// The value a whole number has at this type: its low bits, and for a truth value whether it is any but zero.
    pub fn wrapped(self, value: i64) -> i64 {
        use DType::*;
        match self {
            Bool => i64::from(value != 0),
            U8 => i64::from(value as u8),
            I16 => i64::from(value as i16),
            U16 => i64::from(value as u16),
            I32 => i64::from(value as i32),
            U32 => i64::from(value as u32),
            _ => value,
        }
    }

    pub(crate) fn width(self) -> i32 {
        use DType::*;
        match self {
            Bool => 1,
            U8 => 8,
            I16 | U16 => 16,
            I32 | U32 => 32,
            I64 | U64 => 64,
            _ => 0,
        }
    }

    pub(crate) fn signed(self) -> bool {
        matches!(self, DType::I16 | DType::I32 | DType::I64)
    }

    fn integer(signed: bool, width: i32) -> DType {
        use DType::*;
        match (signed, width) {
            (false, 1) => Bool,
            (false, 8) => U8,
            (true, 16) => I16,
            (false, 16) => U16,
            (true, 32) => I32,
            (false, 32) => U32,
            (true, _) => I64,
            (false, _) => U64,
        }
    }
}

/// Promote an elementwise op's argument dtypes to one result dtype: for an operation with an integer meaning over whole
/// numbers alone, their common integer dtype by the C rank and sign rule, a truth value ranking below every integer
/// (`c + x` of an i64 is an i64). Over truth values alone a bitwise operation, a maximum, a minimum or a choice gives a
/// truth value (`a & b`), as torch does, and any other integer operation an i32, as C promotes them, so `c + c` is
/// `2 * c` and no arithmetic wraps at one bit; a fold that sums them, a count, holds an i64 (`types::folded`). `f16`
/// when every argument is `f16`; else `f32`.
pub fn promote(op: Option<Operation>, arg_dtypes: &[DType]) -> DType {
    if !arg_dtypes.is_empty()
        && op.is_some_and(|op| op.info().integer)
        && arg_dtypes.iter().all(|d| d.is_whole())
    {
        use Operation::{BitwiseAnd, BitwiseNot, BitwiseOr, BitwiseXor, Maximum, Minimum, Where};
        if arg_dtypes.iter().all(|d| *d == DType::Bool)
            && !matches!(
                op,
                Some(BitwiseAnd | BitwiseOr | BitwiseXor | BitwiseNot | Maximum | Minimum | Where)
            )
        {
            return DType::I32;
        }
        let widest = |signed: bool| {
            arg_dtypes
                .iter()
                .filter(|d| d.signed() == signed)
                .map(|d| d.width())
                .max()
                .unwrap_or(0)
        };
        let (signed, unsigned) = (widest(true), widest(false));
        return if unsigned >= signed {
            DType::integer(false, unsigned)
        } else {
            DType::integer(true, signed)
        };
    }
    if !arg_dtypes.is_empty() && arg_dtypes.iter().all(|d| *d == DType::F16) {
        return DType::F16;
    }
    DType::F32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dtype's text is identity material and a stored body's spelling: this list is what both were written with.
    #[test]
    fn every_dtype_spells_as_it_always_did() {
        let texts: Vec<&str> = DType::ALL.iter().map(|d| d.text()).collect();
        assert_eq!(
            texts,
            [
                "f32", "f16", "f64", "bf16", "f8e4m3", "f8e5m2", "i16", "i32", "i64", "u8", "u16",
                "u32", "u64", "bool", "f16x2", "f4e2m1x2",
            ]
        );
        assert_eq!(
            promote(Some(Operation::Add), &[DType::I32, DType::U16]),
            DType::I32
        );
        assert_eq!(
            promote(Some(Operation::Add), &[DType::U32, DType::I16]),
            DType::U32
        );
        assert_eq!(promote(Some(Operation::Exp), &[DType::I32]), DType::F32);
        assert_eq!(promote(None, &[DType::F16, DType::F16]), DType::F16);
    }
}
