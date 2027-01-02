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

    /// How many binary digits a float narrower than `f32` holds, and its least exponent.
    fn narrow(self) -> Option<(i32, i32)> {
        match self {
            DType::F16 => Some((11, -14)),
            DType::BF16 => Some((8, -126)),
            DType::F8E4M3 => Some((4, -6)),
            DType::F8E5M2 => Some((3, -14)),
            _ => None,
        }
    }

    /// The number a float narrower than `f32` holds for the whole number `value`: the nearest one, and of two as near the
    /// even one. `None` where that is past its range.
    pub fn nearest(self, value: i64) -> Option<i64> {
        let digits = self.narrow()?.0 as u32;
        let over = (64 - value.unsigned_abs().leading_zeros()).saturating_sub(digits);
        let unit = 1i64 << over;
        let (down, rest) = (value.div_euclid(unit), value.rem_euclid(unit));
        let up = 2 * rest > unit || (2 * rest == unit && down % 2 != 0);
        let near = (down + i64::from(up)) * unit;
        self.holds(near as f64).then_some(near)
    }

    /// Whether a value of this type is known to hold `value` as it is, unrounded: a float narrower than `f32` may not,
    /// and a number only its greatest exponent reaches is taken for one it rounds. Below its least exponent it holds
    /// the multiples of its smallest step, as every such type does: `f16` holds `17 * 2^-24`, which is what `1e-6`
    /// is at that type. An integer holds the whole numbers of its range.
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
        let Some((digits, least)) = self.narrow() else {
            return true;
        };
        // The digits of the mantissa `value` uses, the leading one among them, and the exponent of that one.
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let used = 53 - ((bits & ((1 << 52) - 1)) | (1 << 52)).trailing_zeros() as i32;
        // The exponent of the last digit `value` uses: below the least exponent the step stays that of the least.
        let last = exponent - (used - 1);
        value == 0.0
            || (value.is_infinite() && self != DType::F8E4M3)
            || (used <= digits && (least..=-least).contains(&exponent))
            || (value.is_finite() && exponent < least && last >= least - (digits - 1))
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
        use Operation::{BitwiseAnd, BitwiseOr, BitwiseXor, Maximum, Minimum, Where};
        if arg_dtypes.iter().all(|d| *d == DType::Bool)
            && !matches!(
                op,
                Some(BitwiseAnd | BitwiseOr | BitwiseXor | Maximum | Minimum | Where)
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

    #[test]
    fn a_whole_number_is_rounded_to_the_nearest_a_type_holds() {
        let of = |value| DType::BF16.nearest(value);
        // Of two as near, the even one: 256 over 258, and 260 over 258.
        let near = [
            (255, 255),
            (257, 256),
            (259, 260),
            (-257, -256),
            (1023, 1024),
        ];
        for (value, held) in near {
            assert_eq!(of(value), Some(held), "{value}");
            assert!(DType::BF16.holds(held as f64));
        }
        assert_eq!(DType::F16.nearest(2049), Some(2048));
        assert_eq!(DType::F16.nearest(1 << 20), None);
        assert_eq!(DType::I32.nearest(3), None);
    }

    /// Below its least exponent a narrow float holds the multiples of its smallest step and no other number.
    #[test]
    fn a_narrow_float_holds_the_multiples_of_its_smallest_step() {
        let step = |exponent: i32| 2f64.powi(exponent);
        // f16: the least exponent is -14 and the smallest step 2^-24. What 1e-6 is at f16 is 17 steps.
        assert!(DType::F16.holds(17.0 * step(-24)) && DType::F16.holds(1.0132789611816406e-06));
        assert!(DType::F16.holds(step(-24)) && DType::F16.holds(1023.0 * step(-24)));
        assert!(
            !DType::F16.holds(1e-6)
                && !DType::F16.holds(step(-25))
                && !DType::F16.holds(1.5 * step(-24))
        );
        assert!(DType::BF16.holds(step(-133)) && !DType::BF16.holds(step(-134)));
        assert!(
            DType::F8E4M3.holds(step(-9))
                && DType::F8E4M3.holds(7.0 * step(-9))
                && !DType::F8E4M3.holds(step(-10))
        );
        assert!(DType::F8E5M2.holds(3.0 * step(-16)) && !DType::F8E5M2.holds(step(-17)));
        // At and above the least exponent nothing changed: the digits decide, and the greatest exponent is left out.
        assert!(DType::F16.holds(step(-14)) && !DType::F16.holds(step(-14) * (1.0 + step(-11))));
        assert!(
            DType::F16.holds(2047.0) && !DType::F16.holds(4097.0) && !DType::F16.holds(step(15))
        );
    }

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
