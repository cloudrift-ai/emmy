//! The fragment statements: a fragment gathered from memory element by element (`FragmentLoad`), stored to it
//! (`RegStore`), computed on element by element (`FragmentApply`) and folded along its rows (`FragmentRowReduce`).
//!
//! Each is expanded from the lane-to-element table of `emmy-ir` (`fragment::fragment_table`): per register and
//! element the table gives the element's row and column in the tile as expressions over the lane, and the rule adds
//! them to the statement's own index. No rule holds a lane map of its own. The lane's coordinates are integer
//! expressions over the thread index like any other, so the value table keeps each once.

use std::collections::HashMap;

use emmy_ir::body::Body;
use emmy_ir::dtype::DType;
use emmy_ir::elementwise::Operation;
use emmy_ir::expr::{Expr, Expression, Num, SimplifyCtx};
use emmy_ir::fragment::{
    FragmentTable, LANE, fragment_table, paired_accumulator_table, paired_operand_table,
    volta_slab_index, volta_slab_period,
};
use emmy_ir::statement::{FragmentApply, FragmentLoad, FragmentRowReduce, RegStore, Statement};
use emmy_ir::{Name, Result};

use super::int::{constant_difference, divided, linear};
use super::memory::{Buffer, Elem};
use super::tensor::{lane, swizzle_exchange, swizzled};
use super::value::SM_ADA;
use super::{Lowerer, Needs, SM_LAST, VTy, Val};
use crate::inst::{Bank, Base, Inst, Opcode, Operand, Reg, Round, Shuffle, Space, Ty};

/// An element's `(row, column)` for each of the 32 lanes.
type LanePlaces = [(i64, i64); 32];

/// One register of a paired slab read: the register, the slab index of each element with no guard, per element each
/// lane's place in the slab, and its first element's offset in the tile as expressions over the lane.
struct SlabRegister {
    reg: Reg,
    elements: Vec<(Expression, Option<Expression>)>,
    places: Vec<LanePlaces>,
    first: (Expression, Expression),
}

/// The names a `FragmentApply`'s coordinate and gathered operands read the element's own row and column by, and
/// the names a `RegStore`'s epilogue reads the element's offset in its fragment by.
const FRAGMENT_ROW: &str = "__frow";
const FRAGMENT_COLUMN: &str = "__fcol";
const ELEMENT_ROW: &str = "__M__";
const ELEMENT_COLUMN: &str = "__N__";

pub(super) const F8_CONVERSION: Needs = Needs {
    what: "a conversion of 8-bit floats (`cvt` with `e4m3x2`)",
    sm: SM_ADA..=SM_LAST,
    arch_specific: false,
    version: (8, 4),
};

/// What a lane holds of one fragment: per register and element, the element's row and column offset in the tile
/// as expressions over the thread index.
pub(super) struct Lanes {
    registers: Vec<Vec<(Expression, Expression)>>,
    reduce_xors: Vec<i64>,
}

/// The lane coordinates of `table` over the thread index, each by its name.
fn coordinates(table: &FragmentTable) -> HashMap<Name, Expression> {
    let mut over_thread = HashMap::from([(Name::new(LANE), lane())]);
    for (name, value) in &table.coordinates {
        let value = value.substitute(&over_thread);
        over_thread.insert(*name, value);
    }
    over_thread
}

/// `expression` with each shift right by a constant written as the floor division it is, and each mask of low bits
/// as the floor remainder: the same value, in the operations the range analysis bounds. The lane tables spell a
/// lane's group as a shift.
fn arithmetic(expression: &Expression) -> Expression {
    expression.rebuild(&mut |node| {
        let Some((op, [left, right])) = node.operation() else {
            return node;
        };
        match (op, right.int_literal()) {
            (Operation::RightShift, Some(shift)) if (0..31).contains(&shift) => binary(
                Operation::FloorDivide,
                left.clone(),
                Expression::int(1 << shift),
            ),
            (Operation::BitwiseAnd, Some(mask)) if mask > 0 && mask & (mask + 1) == 0 => binary(
                Operation::Remainder,
                left.clone(),
                Expression::int(mask + 1),
            ),
            _ => node.clone(),
        }
    })
}

/// Whether a store's guard holds for every thread or for none, where the ranges of its two sides tell: a bound
/// below every value, or above every one. `None` where they overlap.
fn decided(guard: &Expression, ctx: &SimplifyCtx) -> Option<bool> {
    let (op, [left, right]) = guard.operation()? else {
        return None;
    };
    match op {
        Operation::LogicalAnd => match (decided(left, ctx), decided(right, ctx)) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        },
        Operation::Less => {
            let (left, right) = (arithmetic(left).range(ctx)?, arithmetic(right).range(ctx)?);
            if left.hi < right.lo {
                Some(true)
            } else if left.lo >= right.hi {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A store's guard of one side at `offset` past its base, which takes `least` to `most` over the lanes; `None` where
/// it holds for every lane: decided by the side's range, which the lane table gives exactly, else by the ranges of the
/// expressions. `Some(None)` is a guard no lane passes.
fn within(
    guard: &Option<(Expression, Expression)>,
    offset: &Expression,
    (least, most): (i64, i64),
    ctx: &SimplifyCtx,
) -> Option<Option<Expression>> {
    let (base, bound) = guard.as_ref()?;
    let ranges = (arithmetic(base).range(ctx), bound.range(ctx));
    if let (Some(base), Some(bound)) = ranges {
        if base.hi + i128::from(most) < bound.lo {
            return None;
        }
        if base.lo + i128::from(least) >= bound.hi {
            return Some(None);
        }
    }
    let guard = binary(
        Operation::Less,
        plus(base.clone(), offset.clone()),
        bound.clone(),
    );
    match decided(&guard, ctx) {
        Some(true) => None,
        Some(false) => Some(None),
        None => Some(Some(guard)),
    }
}

impl Lanes {
    fn of(table: &FragmentTable) -> Lanes {
        let over_thread = coordinates(table);
        let place = |(row, column): &(Expression, Expression)| {
            (
                row.substitute(&over_thread),
                column.substitute(&over_thread),
            )
        };
        Lanes {
            registers: table
                .registers
                .iter()
                .map(|register| register.iter().map(place).collect())
                .collect(),
            reduce_xors: table.reduce_xors.clone(),
        }
    }

    /// Per register of an accumulator of floats, which of the lane's rows its element stands in, the rows
    /// numbered in the order the registers reach them.
    fn rows(&self) -> Vec<usize> {
        let mut rows: Vec<&Expression> = Vec::new();
        self.registers
            .iter()
            .map(|register| {
                let row = &register[0].0;
                rows.iter()
                    .position(|seen| *seen == row)
                    .unwrap_or_else(|| {
                        rows.push(row);
                        rows.len() - 1
                    })
            })
            .collect()
    }
}

fn binary(op: Operation, left: Expression, right: Expression) -> Expression {
    Expression::binary(op, left, right)
}

fn plus(left: Expression, right: Expression) -> Expression {
    binary(Operation::Add, left, right)
}

fn times(left: Expression, right: Expression) -> Expression {
    binary(Operation::Multiply, left, right)
}

fn var(name: Name) -> Expression {
    Expression::new(Expr::Var(name))
}

/// The elements left of an axis from a tile's base: `bound - base`.
fn left((base, bound): &(Expression, Expression)) -> Expression {
    binary(Operation::Subtract, bound.clone(), base.clone())
}

pub(super) fn dtype_of(ty: VTy) -> DType {
    match ty {
        VTy::F32 => DType::F32,
        VTy::F64 => DType::F64,
        VTy::F16 => DType::F16,
        VTy::Bf16 => DType::BF16,
        VTy::I32 => DType::I32,
        VTy::U32 => DType::U32,
        VTy::I64 => DType::I64,
        VTy::U64 => DType::U64,
        VTy::I16 => DType::I16,
        VTy::U16 => DType::U16,
        VTy::U8 => DType::U8,
        VTy::Bool => DType::Bool,
        VTy::F8E4M3 => DType::F8E4M3,
        VTy::F8E5M2 => DType::F8E5M2,
        VTy::F4x2 => DType::F4E2M1x2,
    }
}

impl Lowerer {
    /// Compute, where the grid's body starts, the lane coordinates every fragment statement of `body` reads: the
    /// grid's own scope then keeps each for every statement below it, so a kernel computes them once.
    pub(super) fn lane_coordinates(&mut self, body: &Body, ctx: &SimplifyCtx) -> Result<()> {
        let accumulator = |layout: &Name| fragment_table(layout, "c", DType::F32).ok();
        for stmt in body.iter_stmts() {
            let tables = match &*stmt {
                Statement::FragmentLoad(node) if node.pair_frag.is_some() => {
                    let b_row = &*node.slab_layout == "V70B";
                    [0, 1]
                        .iter()
                        .filter_map(|cell| paired_operand_table(&node.role, b_row, *cell).ok())
                        .collect()
                }
                Statement::FragmentLoad(node) => node
                    .dtype
                    .and_then(|dtype| fragment_table(&node.fragment_layout, &node.role, dtype).ok())
                    .into_iter()
                    .collect(),
                Statement::RegStore(node) => self.store_table(node).ok().into_iter().collect(),
                Statement::FragmentApply(node) => accumulator(&node.layout).into_iter().collect(),
                Statement::FragmentRowReduce(node) => {
                    accumulator(&node.layout).into_iter().collect()
                }
                _ => Vec::new(),
            };
            for table in tables {
                let over_thread = coordinates(&table);
                for (name, _) in &table.coordinates {
                    self.int(&over_thread[name], ctx)?;
                }
            }
        }
        Ok(())
    }

    /// Whether `address` is proven a multiple of `bytes`.
    pub(super) fn aligned(&self, address: &Operand, bytes: i64) -> bool {
        match address {
            Operand::Addr(Base::Reg(base), offset) => {
                i64::from(self.b.alignment(*base)) % bytes == 0 && offset % bytes == 0
            }
            _ => false,
        }
    }

    /// The low 16 bits of a 32-bit register.
    pub(super) fn low_half(&mut self, word: Reg) -> Reg {
        let narrow = Inst::new(Opcode::Cvt(Ty::U32), Ty::U16, Vec::new(), vec![word.into()]);
        self.b.value(narrow, Bank::B16)
    }

    pub(super) fn word_of(&mut self, opcode: Opcode, ty: Ty, left: Reg, right: i64) -> Reg {
        let operands = vec![left.into(), Operand::Int(right)];
        self.b
            .value(Inst::new(opcode, ty, Vec::new(), operands), Bank::B32)
    }

    // --- conversions of one element ----------------------------------------------------------------------

    /// One 8-bit float, a byte in a 32-bit register, as the half of the same value. An e5m2 is the top byte of
    /// that half. An e4m3 goes through the hardware's conversion where the card has it; before it, its bits
    /// shifted seven places are a half 256 times smaller, a subnormal included, and its one NaN is picked out.
    pub(super) fn f8_as_f16(&mut self, byte: Reg, from: DType) -> Result<Reg> {
        if from == DType::F8E5M2 {
            let bits = self.word_of(Opcode::Shl, Ty::B32, byte, 8);
            return Ok(self.low_half(bits));
        }
        if self.target.sm() >= SM_ADA {
            self.requires(&F8_CONVERSION)?;
            let pair = self.low_half(byte);
            let convert = Inst::new(
                Opcode::Cvt(Ty::E4m3x2),
                Ty::F16x2,
                Vec::new(),
                vec![pair.into()],
            );
            let halves = self.b.value(convert.rounded(Round::Rn), Bank::B32);
            return Ok(self.low_half(halves));
        }
        let magnitude = self.word_of(Opcode::And, Ty::B32, byte, 0x7f);
        let placed = self.word_of(Opcode::Shl, Ty::B32, magnitude, 7);
        let sign = self.word_of(Opcode::And, Ty::B32, byte, 0x80);
        let sign = self.word_of(Opcode::Shl, Ty::B32, sign, 8);
        let join = Inst::new(
            Opcode::Or,
            Ty::B32,
            Vec::new(),
            vec![placed.into(), sign.into()],
        );
        let bits = self.b.value(join, Bank::B32);
        let small = self.low_half(bits);
        let constant = |this: &mut Lowerer, bits: i64| {
            let held = Inst::new(Opcode::Mov, Ty::B16, Vec::new(), vec![Operand::Int(bits)]);
            this.b.value(held, Bank::B16)
        };
        // 2^8 and the NaN, as halves.
        let (scale, nan) = (constant(self, 0x5c00), constant(self, 0x7fff));
        let scaled = Inst::new(
            Opcode::Mul,
            Ty::F16,
            Vec::new(),
            vec![small.into(), scale.into()],
        );
        let scaled = self.b.value(scaled.rounded(Round::Rn), Bank::B16);
        let is_nan = Inst::new(
            Opcode::Setp(crate::inst::Cmp::Eq),
            Ty::U32,
            Vec::new(),
            vec![magnitude.into(), Operand::Int(0x7f)],
        );
        let is_nan = self.b.value(is_nan, Bank::Pred);
        let operands = vec![nan.into(), scaled.into(), is_nan.into()];
        let pick = Inst::new(Opcode::Selp, Ty::B16, Vec::new(), operands);
        Ok(self.b.value(pick, Bank::B16))
    }

    /// One element of `from`, as a load gives it, as an f32.
    pub(super) fn widened(&mut self, value: Reg, from: DType) -> Result<Reg> {
        let (half, ty) = match from {
            DType::F32 => return Ok(value),
            DType::F16 => (value, Ty::F16),
            DType::BF16 => (value, Ty::Bf16),
            DType::F8E4M3 | DType::F8E5M2 => (self.f8_as_f16(value, from)?, Ty::F16),
            other => return Err(self.no_rule(format_args!("a conversion of {other} to f32"))),
        };
        let widen = Inst::new(Opcode::Cvt(ty), Ty::F32, Vec::new(), vec![half.into()]);
        Ok(self.b.value(widen, Bank::F32))
    }

    /// An f32 rounded to nearest into one element of `to`.
    pub(super) fn narrowed(&mut self, value: Reg, to: DType) -> Result<Reg> {
        let ty = match to {
            DType::F32 => return Ok(value),
            DType::F16 => Ty::F16,
            DType::BF16 => Ty::Bf16,
            other => return Err(self.no_rule(format_args!("a conversion of f32 to {other}"))),
        };
        let narrow = Inst::new(Opcode::Cvt(Ty::F32), ty, Vec::new(), vec![value.into()]);
        Ok(self.b.value(narrow.rounded(Round::Rn), Bank::B16))
    }

    /// The value of a 4-bit e2m1 code, the low four bits of `code`, as an f32. The code's three magnitude bits
    /// under an f32's two low exponent bits and its top mantissa bit spell the value times 2^-126, the format's
    /// subnormal 0.5 as a subnormal, and one exact multiply gives the value back. The multiply keeps subnormals
    /// whatever the kernel's flush decision says.
    pub(super) fn e2m1_value(&mut self, code: Reg) -> Reg {
        let sign = self.word_of(Opcode::And, Ty::B32, code, 8);
        let sign = self.word_of(Opcode::Shl, Ty::B32, sign, 28);
        let magnitude = self.word_of(Opcode::And, Ty::B32, code, 7);
        let magnitude = self.word_of(Opcode::Shl, Ty::B32, magnitude, 22);
        let join = Inst::new(
            Opcode::Or,
            Ty::B32,
            Vec::new(),
            vec![sign.into(), magnitude.into()],
        );
        let bits = self.b.value(join, Bank::B32);
        let small = Inst::new(Opcode::Mov, Ty::B32, Vec::new(), vec![bits.into()]);
        let small = self.b.value(small, Bank::F32);
        let operands = vec![small.into(), Operand::f32(2f32.powi(126))];
        let value = Inst::new(Opcode::Mul, Ty::F32, Vec::new(), operands);
        self.b.value(value.rounded(Round::Rn), Bank::F32)
    }

    /// The value of a 4-bit e2m1 code, the low four bits of `code`, as a half: the same bits under a half's two
    /// low exponent bits and its top mantissa bit are the value times 2^-14, and one exact half multiply gives it
    /// back. Two of them side by side are one instruction of the card.
    pub(super) fn e2m1_half(&mut self, code: Reg) -> Reg {
        let sign = self.word_of(Opcode::And, Ty::B32, code, 8);
        let sign = self.word_of(Opcode::Shl, Ty::B32, sign, 12);
        let magnitude = self.word_of(Opcode::And, Ty::B32, code, 7);
        let magnitude = self.word_of(Opcode::Shl, Ty::B32, magnitude, 9);
        let operands = vec![sign.into(), magnitude.into()];
        let bits = Inst::new(Opcode::Or, Ty::B32, Vec::new(), operands);
        let bits = self.b.value(bits, Bank::B32);
        let small = self.low_half(bits);
        let scale = Inst::new(Opcode::Mov, Ty::B16, Vec::new(), vec![Operand::Int(0x7400)]);
        let scale = self.b.value(scale, Bank::B16);
        let operands = vec![small.into(), scale.into()];
        let value = Inst::new(Opcode::Mul, Ty::F16, Vec::new(), operands);
        self.b.value(value.rounded(Round::Rn), Bank::B16)
    }

    // --- the gather --------------------------------------------------------------------------------------

    /// One element of `buffer` at `address`, as it stands in memory. Under `guard` it is read only where the
    /// guard holds, and is zero elsewhere.
    fn gathered(&mut self, buffer: &Buffer, address: Operand, guard: Option<Reg>) -> Reg {
        let ty = buffer.elem.mem;
        let load = Inst::new(buffer.load(), ty, Vec::new(), vec![address]);
        let Some(guard) = guard else {
            let reg = self.b.reg(ty.bank());
            self.b.emit(Inst {
                results: vec![reg],
                ..load
            });
            return reg;
        };
        let reg = self.b.state(ty.bank());
        let (held, zero) = match ty {
            Ty::F32 => (Ty::F32, Operand::f32(0.0)),
            Ty::B16 => (Ty::B16, Operand::Int(0)),
            _ => (Ty::B32, Operand::Int(0)),
        };
        self.b
            .emit(Inst::new(Opcode::Mov, held, vec![reg], vec![zero]));
        self.b.emit(
            Inst {
                results: vec![reg],
                ..load
            }
            .guarded(guard, false),
        );
        reg
    }

    /// The bits one element of `source` takes in a fragment of `dtype`: 16 bits in a 16-bit register, or a byte.
    fn element_bits(&mut self, value: Reg, source: DType, dtype: DType) -> Result<Reg> {
        use DType::{BF16, F8E4M3, F8E5M2, F16, F32};
        match (source, dtype) {
            _ if source == dtype => Ok(value),
            (F8E4M3 | F8E5M2, F16) => self.f8_as_f16(value, source),
            (F32 | F16 | BF16 | F8E4M3 | F8E5M2, F16 | BF16) => {
                let wide = self.widened(value, source)?;
                self.narrowed(wide, dtype)
            }
            _ => Err(self.no_rule(format_args!("a fragment of {dtype} gathered from {source}"))),
        }
    }

    /// One register of a fragment from the elements at `elements`, each an index into `name` and the guard it is
    /// read under. Elements that stand in memory as the register holds them, in a row and proven aligned, are
    /// one 32-bit load; two 8-bit floats in a row are one 16-bit load and one packed conversion where the card
    /// has it. Any other register is a load an element, each converted, then packed.
    fn gather_register(
        &mut self,
        reg: Reg,
        name: Name,
        elements: &[(Expression, Option<Expression>)],
        (source, dtype): (DType, DType),
        ctx: &SimplifyCtx,
    ) -> Result<()> {
        let buffer = self.buffer(name)?;
        let (first, shared) = &elements[0];
        let in_a_row = elements.iter().enumerate().all(|(at, (index, guard))| {
            guard == shared && constant_difference(index, first) == Some(at as i64)
        });
        if in_a_row {
            let address = self.address(name, std::slice::from_ref(first), ctx)?;
            let bytes = buffer.elem.bytes() * elements.len() as i64;
            if source == dtype && bytes == 4 && self.aligned(&address, 4) {
                let load = Inst::new(buffer.load(), Ty::B32, vec![reg], vec![address]);
                match shared {
                    Some(guard) => {
                        let guard = self.pred(guard, ctx)?;
                        self.zero(&[reg], VTy::U32);
                        self.b.emit(load.guarded(guard, false));
                    }
                    None => self.b.emit(load),
                }
                return Ok(());
            }
            let packed =
                source == DType::F8E4M3 && matches!(dtype, DType::F16 | DType::BF16) && bytes == 2;
            if shared.is_none() && packed && self.target.sm() >= SM_ADA && self.aligned(&address, 2)
            {
                self.requires(&F8_CONVERSION)?;
                let pair = self.b.reg(Bank::B16);
                let load = Inst::new(buffer.load(), Ty::B16, vec![pair], vec![address]);
                self.b.emit(load);
                let convert = Inst::new(
                    Opcode::Cvt(Ty::E4m3x2),
                    Ty::F16x2,
                    Vec::new(),
                    vec![pair.into()],
                );
                if dtype == DType::F16 {
                    self.b.emit(Inst {
                        results: vec![reg],
                        ..convert.rounded(Round::Rn)
                    });
                    return Ok(());
                }
                // Every e4m3 value is a bfloat16 too: the two halves widened and packed are exact.
                let halves = self.b.value(convert.rounded(Round::Rn), Bank::B32);
                let high = self.word_of(Opcode::Shr, Ty::U32, halves, 16);
                let [low, high] = [halves, high].map(|word| {
                    let half = self.low_half(word);
                    let widen =
                        Inst::new(Opcode::Cvt(Ty::F16), Ty::F32, Vec::new(), vec![half.into()]);
                    self.b.value(widen, Bank::F32)
                });
                let operands = vec![high.into(), low.into()];
                let pack = Inst::new(Opcode::Cvt(Ty::F32), Ty::Bf16x2, vec![reg], operands);
                self.b.emit(pack.rounded(Round::Rn));
                return Ok(());
            }
        }
        let mut parts = Vec::with_capacity(elements.len());
        for (index, guard) in elements {
            let guard = match guard {
                Some(guard) => Some(self.pred(guard, ctx)?),
                None => None,
            };
            let address = self.address(name, std::slice::from_ref(index), ctx)?;
            let value = self.gathered(&buffer, address, guard);
            parts.push(self.element_bits(value, source, dtype)?);
        }
        self.pack_into(reg, &parts);
        Ok(())
    }

    /// Define `reg` as `parts`, the lowest first: one 32-bit element as it is, two halves by one move, bytes by
    /// shifts and sums.
    fn pack_into(&mut self, reg: Reg, parts: &[Reg]) {
        let packed = match parts {
            [whole] => (*whole).into(),
            [low, high] => Operand::Tuple(vec![*low, *high]),
            parts => self.pack(parts).into(),
        };
        self.b
            .emit(Inst::new(Opcode::Mov, Ty::B32, vec![reg], vec![packed]));
    }

    /// One operand fragment gathered element by element, from global memory or from a shared slab that is no
    /// `ldmatrix`'s. An element at the table's `(row, column)` stands that many strides and elements past the
    /// tile's base, by the role and the source's orientation. Under a clamp the lanes past the bound read the last
    /// element in range, and a fragment wholly past it reads nothing and is zero; under a zero-fill of K an
    /// element past the bound is zero and is not read.
    pub(super) fn fragment_gather(&mut self, node: &FragmentLoad, ctx: &SimplifyCtx) -> Result<()> {
        let (Some(source), Some(dtype)) = (node.src_dtype, node.dtype) else {
            return Err(self.refuse(
                "a fragment load carries the element types of its source and of its fragment",
            ));
        };
        if &*node.slab_layout != "NONE" || node.pair_frag.is_some() {
            return self.paired_gather(node, (source, dtype), ctx);
        }
        let a = match &*node.role {
            "a" => true,
            "b" => false,
            role => return Err(self.refuse(format_args!("a fragment load of role {role}"))),
        };
        let lanes = Lanes::of(&fragment_table(&node.fragment_layout, &node.role, dtype)?);
        let regs = self.tensor_fragment(node.frag, lanes.registers.len(), VTy::U32)?;
        let name = node.src_buffer;
        let buffer = self.buffer(name)?;
        if (buffer.space == Space::Shared) != node.staged || buffer.elem.dtype != source {
            let held = buffer.elem.dtype;
            return Err(self.refuse(format_args!(
                "{name} holds {held} and is not the buffer of {source} the load names"
            )));
        }
        let base = self.flat_index(name, &node.src_index)?;
        let stride = match node.ldm {
            Some(ldm) => Expression::int(ldm),
            None => self.stride(name, None)?,
        };
        if node.scale_buffer.is_some() {
            return self.scaled_gather(node, &lanes, &regs, (source, dtype), (base, stride), ctx);
        }
        let (axis_left, k_left) = (
            node.clamp.as_ref().map(left),
            node.k_zero.as_ref().map(left),
        );
        // A fragment wholly past the clamp guards each of its loads, as a zero-fill does, and is no branch: a
        // branch closes a block at each fragment's packs, which wait on its loads before the next fragment's issue.
        let some = axis_left
            .as_ref()
            .map(|left| binary(Operation::Greater, left.clone(), Expression::int(0)));
        for (reg, register) in regs.iter().zip(&lanes.registers) {
            let mut elements = Vec::with_capacity(register.len());
            for (row, column) in register {
                // The operand's own axis, which a clamp bounds, and K, which a zero-fill does.
                let (axis, k) = if a { (row, column) } else { (column, row) };
                let axis = match &axis_left {
                    Some(left) => {
                        let last = binary(Operation::Subtract, left.clone(), Expression::int(1));
                        let last = binary(Operation::Maximum, last, Expression::int(0));
                        binary(Operation::Minimum, axis.clone(), last)
                    }
                    None => axis.clone(),
                };
                let (major, minor) = if a || node.b_trans {
                    (axis, k.clone())
                } else {
                    (k.clone(), axis)
                };
                let index = plus(plus(base.clone(), times(major, stride.clone())), minor);
                let k_guard = k_left
                    .as_ref()
                    .map(|left| binary(Operation::Less, k.clone(), left.clone()));
                let guard = match (k_guard, &some) {
                    (Some(k), Some(some)) => Some(binary(Operation::LogicalAnd, k, some.clone())),
                    (k, some) => k.or_else(|| some.clone()),
                };
                elements.push((index, guard));
            }
            self.gather_register(*reg, name, &elements, (source, dtype), ctx)?;
        }
        Ok(())
    }

    /// The two fragments of one cell pair of Volta's paired tile, from a slab stored under a paired layout: A or a
    /// transposed B from the crosswise one, a B by rows from the congruous one. Each element is read at the place
    /// the layout gives its logical row and column, by the paired rows of the lane table, `frag` the first cell and
    /// `pair_frag` the second.
    fn paired_gather(
        &mut self,
        node: &FragmentLoad,
        types: (DType, DType),
        ctx: &SimplifyCtx,
    ) -> Result<()> {
        let layout = &*node.slab_layout;
        let (Some(pair), true) = (node.pair_frag, node.staged) else {
            return Err(self.refuse("a paired layout is read by a staged load of two fragments"));
        };
        let b_row = match (layout, &*node.role) {
            ("V70A", "a") => false,
            ("V70A", "b") if node.b_trans => false,
            ("V70B", "b") if !node.b_trans => true,
            (layout, role) => {
                return Err(self.refuse(format_args!(
                    "a fragment of role {role} from a slab laid out as {layout}"
                )));
            }
        };
        let [row, column] = &node.src_index[..] else {
            return Err(self.refuse("a paired slab is indexed by row and column"));
        };
        let name = node.src_buffer;
        // The table's B is (k, n); a transposed B's slab holds n along its rows.
        let swapped = node.role == "b" && node.b_trans;
        let mut registers = Vec::new();
        for (frag, cell) in [(node.frag, 0), (pair, 1)] {
            let table = paired_operand_table(&node.role, b_row, cell)?;
            let lanes = Lanes::of(&table);
            let regs = self.tensor_fragment(frag, lanes.registers.len(), VTy::U32)?;
            let places = Self::lane_places(&table, swapped)
                .ok_or_else(|| self.refuse("a paired table's coordinates are the lane's alone"))?;
            for ((reg, register), places) in regs.iter().zip(&lanes.registers).zip(places) {
                let mut elements = Vec::with_capacity(register.len());
                let placed: Vec<(Expression, Expression)> = register
                    .iter()
                    .map(|(r, c)| {
                        if swapped {
                            (c.clone(), r.clone())
                        } else {
                            (r.clone(), c.clone())
                        }
                    })
                    .collect();
                for (r, c) in &placed {
                    let at = [
                        plus(row.clone(), r.clone()),
                        plus(column.clone(), c.clone()),
                    ];
                    elements.push((self.slab_index(name, &at, layout)?, None));
                }
                let first = placed[0].clone();
                registers.push(SlabRegister {
                    reg: *reg,
                    elements,
                    places,
                    first,
                });
            }
        }
        let runs = self.slab_runs(name, layout, (row, column), &registers, types);
        let mut done = vec![false; registers.len()];
        for (run, first) in runs {
            let regs: Vec<Reg> = run.iter().map(|at| registers[*at].reg).collect();
            let address = self.address(name, std::slice::from_ref(&first), ctx)?;
            // The run proves the whole address a multiple of its bytes; the register holds it but the constant.
            let bytes = 4 * run.len() as u32;
            let Operand::Addr(Base::Reg(base), offset) = address else {
                continue;
            };
            if offset % i64::from(bytes) != 0 {
                continue;
            }
            self.b
                .set_alignment(base, self.b.alignment(base).max(bytes));
            let buffer = self.buffer(name)?;
            self.b
                .emit(Inst::new(buffer.load(), Ty::B32, regs, vec![address]));
            run.iter().for_each(|at| done[*at] = true);
        }
        for (register, done) in registers.iter().zip(done) {
            if !done {
                self.gather_register(register.reg, name, &register.elements, types, ctx)?;
            }
        }
        Ok(())
    }

    /// Per register of `table` and per element, the element's `(row, column)` in the slab for each of the 32 lanes,
    /// swapped for a transposed B.
    fn lane_places(table: &FragmentTable, swapped: bool) -> Option<Vec<Vec<LanePlaces>>> {
        let int = |value: &Expression, env: &HashMap<Name, Num>| match value.eval(env) {
            Ok(Num::Int(value)) => Some(value),
            _ => None,
        };
        let mut lanes = Vec::with_capacity(32);
        for lane in 0..32 {
            let mut env = HashMap::from([(Name::new(LANE), Num::Int(lane))]);
            for (name, value) in &table.coordinates {
                env.insert(*name, Num::Int(int(value, &env)?));
            }
            lanes.push(env);
        }
        let mut registers = Vec::with_capacity(table.registers.len());
        for register in &table.registers {
            let mut elements = Vec::with_capacity(register.len());
            for (r, c) in register {
                let mut places = [(0, 0); 32];
                for (place, env) in places.iter_mut().zip(&lanes) {
                    let (r, c) = (int(r, env)?, int(c, env)?);
                    *place = if swapped { (c, r) } else { (r, c) };
                }
                elements.push(places);
            }
            registers.push(elements);
        }
        Some(registers)
    }

    /// The runs of registers of a paired slab read that stand side by side in it, each one vector load: four
    /// registers, or two, whose 16-bit elements are one run in the slab, starting on a multiple of the run's bytes,
    /// for every lane. The slab's tile position `(row, column)` must step by whole periods of its layout from a
    /// constant, so the places a lane reads stand as far apart there as they do at that constant, and the slab's
    /// own start must be aligned. Registers of no run are gathered as before.
    ///
    /// Each run comes with its first element's slab index in the form the periods give: the layout at the constant
    /// position plus the lane's offset, which only the lane decides and a kernel computes once, plus each period
    /// stepped times the distance one step moves an element. A stage of a loop then moves the address by one sum.
    fn slab_runs(
        &self,
        name: Name,
        layout: &str,
        (row, column): (&Expression, &Expression),
        registers: &[SlabRegister],
        (source, dtype): (DType, DType),
    ) -> Vec<(Vec<usize>, Expression)> {
        let Ok(buffer) = self.buffer(name) else {
            return Vec::new();
        };
        let extent = match (layout, self.extents.get(&name).map(Vec::as_slice)) {
            ("V70A", Some([rows, _])) => rows.int_literal(),
            ("V70B", Some([_, columns])) => columns.int_literal(),
            _ => None,
        };
        let residue = |expression: &Expression, period: i64| {
            let (mut terms, mut constant) = (Vec::new(), 0);
            linear(expression, 1, &mut terms, &mut constant)?;
            terms
                .iter()
                .all(|(coefficient, _)| coefficient % period == 0)
                .then_some(constant)
        };
        // The periods stepped, from the constant: each term's coefficient over the period.
        let steps = |expression: &Expression, period: i64| {
            let (mut terms, mut constant) = (Vec::new(), 0);
            linear(expression, 1, &mut terms, &mut constant)?;
            let stepped = terms
                .into_iter()
                .map(|(coefficient, term)| times(term, Expression::int(coefficient / period)));
            Some(stepped.fold(Expression::int(0), plus))
        };
        let period = volta_slab_period(layout);
        let origin = period.and_then(|(p, q)| Some((residue(row, p)?, residue(column, q)?)));
        let stepped = period.and_then(|(p, q)| Some((steps(row, p)?, steps(column, q)?)));
        let aligned = i64::from(self.b.alignment(buffer.base)) % 16 == 0 && buffer.offset % 16 == 0;
        let (
            Some(extent),
            Some((p, q)),
            Some((row_steps, column_steps)),
            Some((row, column)),
            true,
            true,
        ) = (
            extent.filter(|extent| extent % 8 == 0),
            period,
            stepped,
            origin,
            aligned,
            source == dtype && buffer.elem.bytes() == 2,
        )
        else {
            return Vec::new();
        };
        let index = |(r, c): (i64, i64)| {
            let place = volta_slab_index(
                layout,
                &Expression::int(row + r),
                &Expression::int(column + c),
                &Expression::int(extent),
            );
            match place.map(|place| place.eval(&HashMap::new())) {
                Some(Ok(Num::Int(value))) => value,
                other => panic!("{other:?} as a slab place"),
            }
        };
        // Each register's first element per lane, where its two elements stand side by side.
        let starts: Vec<Option<[i64; 32]>> = registers
            .iter()
            .map(|register| {
                let [low, high] = &register.places[..] else {
                    return None;
                };
                let starts: [i64; 32] = std::array::from_fn(|lane| index(low[lane]));
                (0..32)
                    .all(|lane| index(high[lane]) == starts[lane] + 1)
                    .then_some(starts)
            })
            .collect();
        let mut taken = vec![false; registers.len()];
        let mut runs = Vec::new();
        // The runs of four first, whichever cell holds their start, then the runs of two.
        for count in [4, 2] {
            for first in 0..registers.len() {
                let Some(start) = starts[first]
                    .filter(|start| !taken[first] && start.iter().all(|at| at % (2 * count) == 0))
                else {
                    continue;
                };
                let run: Option<Vec<usize>> = (0..count)
                    .map(|k| {
                        (0..registers.len()).find(|at| {
                            !taken[*at]
                                && starts[*at].is_some_and(|other| {
                                    (0..32).all(|lane| other[lane] == start[lane] + 2 * k)
                                })
                        })
                    })
                    .collect();
                if let Some(run) = run {
                    run.iter().for_each(|at| taken[*at] = true);
                    let (r, c) = &registers[run[0]].first;
                    let lane = volta_slab_index(
                        layout,
                        &plus(Expression::int(row), r.clone()),
                        &plus(Expression::int(column), c.clone()),
                        &Expression::int(extent),
                    )
                    .expect("a Volta layout has an index");
                    let down = index((p, 0)) - index((0, 0));
                    let across = index((0, q)) - index((0, 0));
                    let stepped = plus(
                        times(row_steps.clone(), Expression::int(down)),
                        times(column_steps.clone(), Expression::int(across)),
                    );
                    runs.push((run, plus(lane, stepped)));
                }
            }
        }
        runs
    }

    /// A transposed B fragment of 16-bit elements from a slab of codes beside a slab of block scales: each value
    /// is decoded, multiplied by the scale of its K block in f32 and rounded once into the fragment. A byte of
    /// packed 4-bit codes holds two K positions, the low four bits the first; an 8-bit float is one.
    fn scaled_gather(
        &mut self,
        node: &FragmentLoad,
        lanes: &Lanes,
        regs: &[Reg],
        (source, dtype): (DType, DType),
        (base, stride): (Expression, Expression),
        ctx: &SimplifyCtx,
    ) -> Result<()> {
        let fits = &*node.role == "b" && node.b_trans && node.staged;
        let packed = match source {
            DType::F4E2M1x2 => true,
            DType::F8E4M3 | DType::F8E5M2 => false,
            _ => return Err(self.no_rule(format_args!("a block-scaled gather of {source}"))),
        };
        let Some(scales) = node.scale_buffer.filter(|_| fits) else {
            return Err(self.no_rule("a block-scaled gather that is no transposed B from a slab"));
        };
        let name = node.src_buffer;
        let (buffer, scale_buffer) = (self.buffer(name)?, self.buffer(scales)?);
        let scale_base = self.flat_index(scales, &node.scale_index)?;
        for (reg, register) in regs.iter().zip(&lanes.registers) {
            let [(k, n), (next, _)] = &register[..] else {
                return Err(self.refuse("a block-scaled gather fills registers of two elements"));
            };
            if constant_difference(next, k) != Some(1) {
                return Err(
                    self.refuse("the two elements of a register are next to each other in K")
                );
            }
            let block = binary(Operation::FloorDivide, k.clone(), Expression::int(16));
            let block = block.simplify(ctx).unwrap_or(block);
            let scale_row = times(n.clone(), Expression::int(node.scale_ldm));
            let scale_index = plus(plus(scale_base.clone(), scale_row), block);
            let address = self.address(scales, &[scale_index], ctx)?;
            let scale = self.gathered(&scale_buffer, address, None);
            let scale = self.widened(scale, scale_buffer.elem.dtype)?;
            let row = plus(base.clone(), times(n.clone(), stride.clone()));
            let values = if packed {
                let address = self.address(name, &[plus(row, divided(k, 2))], ctx)?;
                let byte = self.gathered(&buffer, address, None);
                let low = self.word_of(Opcode::And, Ty::B32, byte, 0xf);
                let high = self.word_of(Opcode::Shr, Ty::U32, byte, 4);
                [self.e2m1_value(low), self.e2m1_value(high)]
            } else {
                let mut values = [scale; 2];
                for (value, k) in values.iter_mut().zip([k, next]) {
                    let address = self.address(name, &[plus(row.clone(), k.clone())], ctx)?;
                    let byte = self.gathered(&buffer, address, None);
                    *value = self.widened(byte, source)?;
                }
                values
            };
            let mut parts = Vec::with_capacity(2);
            for value in values {
                let operands = vec![value.into(), scale.into()];
                let product = Inst::new(Opcode::Mul, Ty::F32, Vec::new(), operands);
                let product = self.b.value(product.rounded(Round::Rn), Bank::F32);
                parts.push(self.narrowed(product, dtype)?);
            }
            self.pack_into(*reg, &parts);
        }
        Ok(())
    }

    // --- the store ---------------------------------------------------------------------------------------

    /// The elements between two neighbours along dimension `dim` of `name`: the product of the extents after it.
    /// With no dimension, the extent of the last one, a row's length.
    fn stride(&self, name: Name, dim: Option<i64>) -> Result<Expression> {
        let Some(extents) = self
            .extents
            .get(&name)
            .filter(|extents| !extents.is_empty())
        else {
            return Err(self.refuse(format_args!(
                "a stride of {name} is its shape's, and the interface gives none"
            )));
        };
        let after = match dim {
            None => extents.len() - 1,
            Some(dim) => usize::try_from(dim + 1)
                .unwrap_or(usize::MAX)
                .min(extents.len()),
        };
        let mut stride = Expression::int(1);
        let mut known = 1;
        for extent in &extents[after..] {
            match extent.int_literal() {
                Some(extent) => known *= extent,
                None => stride = times(stride, extent.clone()),
            }
        }
        Ok(match (known, stride.int_literal()) {
            (known, Some(_)) => Expression::int(known),
            (1, None) => stride,
            (known, None) => times(Expression::int(known), stride),
        })
    }

    fn store_table(&self, node: &RegStore) -> Result<FragmentTable> {
        if node.volta_interleaved {
            let cell = (node.fragment_index.0, node.fragment_index.1);
            return Ok(paired_accumulator_table(cell));
        }
        fragment_table(&node.fragment_layout, "c", DType::F32)
    }

    /// An accumulator of floats stored to memory, each lane its own elements. A run of cells is one store a row and
    /// lane where [`Lowerer::store_run`] can write it, else each cell is stored as its own statement says.
    pub(super) fn reg_store(&mut self, node: &RegStore, ctx: &SimplifyCtx) -> Result<()> {
        let mut cells = vec![node];
        for cell in node.run.iter() {
            match &**cell {
                Statement::RegStore(cell) => cells.push(cell),
                _ => return Err(self.refuse("a run of stores holds stores")),
            }
        }
        if let [a, b, c, d] = cells[..]
            && self.store_run([a, b, c, d], ctx)?
        {
            return Ok(());
        }
        cells.iter().try_for_each(|cell| self.store_cell(cell, ctx))
    }

    /// Four cells side by side along their rows, stored as one 16-byte row a lane: `false`, with nothing written,
    /// where the buffer holds no 16-bit floats, is paged, or a row is not proven to start on a multiple of 16 bytes.
    ///
    /// Four lanes hold a row of each cell between them, two columns each. They transpose their four by four pairs in
    /// two exchanges, with the next lane and with the one after it, and lane `t` then holds all eight columns of cell
    /// `t`. Every lane runs, as it does for the stores of the cells; a row past the tile's bound is not stored.
    fn store_run(&mut self, cells: [&RegStore; 4], ctx: &SimplifyCtx) -> Result<bool> {
        let node = cells[0];
        let (name, buffer) = (node.dst_buffer, self.buffer(node.dst_buffer)?);
        let half = matches!(buffer.elem.dtype, DType::F16 | DType::BF16);
        if !half || !buffer.writable || self.pages.contains_key(&name) {
            return Ok(false);
        }
        let table = self.store_table(node)?;
        // The registers as this store reads them: two rows eight apart, two columns each, four lanes a row.
        let quads = Self::lane_places(&table, false).is_some_and(|registers| {
            registers.len() == 4
                && registers.iter().enumerate().all(|(at, register)| {
                    let at = at as i64;
                    let place = |lane: i64| (lane / 4 + at / 2 * 8, lane % 4 * 2 + at % 2);
                    (0..32).all(|lane| register[0][lane as usize] == place(lane))
                })
        });
        if !quads {
            return Ok(false);
        }
        let lanes = Lanes::of(&table);
        let base = self.flat_index(name, &node.dst_index)?;
        let stride = match node.ldm {
            0 => self.stride(name, node.row_dim)?,
            ldm => Expression::int(ldm),
        };
        let column = lanes.registers[0][0].1.clone();
        let mut addresses = Vec::with_capacity(2);
        let mut guards = Vec::with_capacity(2);
        for (register, least) in [(0, 0), (2, 8)] {
            let row = lanes.registers[register][0].0.clone();
            guards.push(within(&node.m_guard, &row, (least, least + 7), ctx));
            let row = times(row, stride.clone());
            let index = plus(
                plus(base.clone(), row),
                times(column.clone(), Expression::int(4)),
            );
            addresses.push(self.address(name, &[index], ctx)?);
        }
        if !addresses.iter().all(|address| self.aligned(address, 16)) {
            return Ok(false);
        }
        let mut pairs = [[None; 4]; 2];
        for (at, cell) in cells.into_iter().enumerate() {
            let mut frags = Vec::with_capacity(1 + cell.extra_frags.len());
            for name in std::iter::once(&cell.frag).chain(cell.extra_frags.iter()) {
                frags.push(self.tensor_fragment(*name, 4, VTy::F32)?);
            }
            for (row, pairs) in pairs.iter_mut().enumerate() {
                let mut parts = Vec::with_capacity(2);
                for element in [2 * row, 2 * row + 1] {
                    let place = &lanes.registers[element][0];
                    let value = self.stored_value(cell, &frags, element, place, ctx)?;
                    parts.push(self.stored_element(value, buffer.elem)?);
                }
                let word = self.b.reg(Bank::B32);
                self.pack_into(word, &parts);
                pairs[at] = Some(word);
            }
        }
        // Whether the lane is the second of two neighbours, and one of the last two of its four.
        let second = binary(
            Operation::GreaterEqual,
            binary(Operation::Remainder, column.clone(), Expression::int(4)),
            Expression::int(2),
        );
        let later = binary(Operation::GreaterEqual, column, Expression::int(4));
        let sides = [self.pred(&second, ctx)?, self.pred(&later, ctx)?];
        for ((row, address), guard) in pairs.into_iter().zip(addresses).zip(guards) {
            if guard == Some(None) {
                continue;
            }
            let mut row = row.map(|word| word.expect("a pair of every cell"));
            for (side, step, exchanged) in [
                (sides[0], 1, [(0, 1), (2, 3)]),
                (sides[1], 2, [(0, 2), (1, 3)]),
            ] {
                for (one, other) in exchanged {
                    let (a, b) = (row[one], row[other]);
                    let sent = self.picked(side, a, b);
                    let every_lane = Operand::Int(-1);
                    let theirs =
                        self.shuffled(Shuffle::Bfly, (sent, VTy::U32), (step, 31), &every_lane)?;
                    row[one] = self.picked(side, theirs, a);
                    row[other] = self.picked(side, b, theirs);
                }
            }
            let operands = vec![address, Operand::Tuple(row.to_vec())];
            let store = Inst::new(Opcode::St(buffer.space), Ty::B32, Vec::new(), operands);
            let open = match guard.flatten() {
                Some(guard) => {
                    let pred = self.pred(&guard, ctx)?;
                    Some(self.b.open_if(pred))
                }
                None => None,
            };
            self.b.emit(store);
            if let Some(open) = open {
                self.b.close_if(open)?;
            }
        }
        Ok(true)
    }

    /// `yes` where `pred` holds, else `no`: 32 bits.
    fn picked(&mut self, pred: Reg, yes: Reg, no: Reg) -> Reg {
        let operands = vec![yes.into(), no.into(), pred.into()];
        let pick = Inst::new(Opcode::Selp, Ty::B32, Vec::new(), operands);
        self.b.value(pick, Bank::B32)
    }

    /// One cell: per element the address from the statement's index and the table's row and column by the two
    /// strides, the value (the register, or what the epilogue makes of it at the element's own coordinates),
    /// converted to the buffer's type. An element past a guard's bound is not stored and its epilogue reads
    /// nothing; a guard the ranges decide is no branch, and an element it always turns away is not written at
    /// all. Two elements next to each other in memory, under one guard and proven aligned, are one store.
    fn store_cell(&mut self, node: &RegStore, ctx: &SimplifyCtx) -> Result<()> {
        let table = self.store_table(node)?;
        let lanes = Lanes::of(&table);
        let count = lanes.registers.len();
        // The rows and columns each register's element takes over the 32 lanes, the least and the most.
        let spans: Vec<[(i64, i64); 2]> = Self::lane_places(&table, false)
            .unwrap_or_default()
            .iter()
            .map(|register| {
                let span = |at: fn(&(i64, i64)) -> i64| {
                    let values = register[0].iter().map(at);
                    (values.clone().min().unwrap_or(0), values.max().unwrap_or(0))
                };
                [span(|place| place.0), span(|place| place.1)]
            })
            .collect();
        let mut frags = Vec::with_capacity(1 + node.extra_frags.len());
        for name in std::iter::once(&node.frag).chain(node.extra_frags.iter()) {
            frags.push(self.tensor_fragment(*name, count, VTy::F32)?);
        }
        let name = node.dst_buffer;
        let buffer = self.buffer(name)?;
        let elem = buffer.elem;
        if !buffer.writable {
            return Err(self.refuse(format_args!("{name} is an input")));
        }
        let half = matches!(elem.dtype, DType::F16 | DType::BF16);
        if node.atomic && elem.dtype != DType::F32 {
            let stored = elem.dtype;
            return Err(self.no_rule(format_args!("an atomic store of a fragment into {stored}")));
        }
        let Some(exchange) = swizzle_exchange(&node.swizzle, elem.bytes()) else {
            let mode = node.swizzle;
            return Err(self.no_rule(format_args!(
                "a fragment stored to a slab laid out as {mode}"
            )));
        };
        // A buffer of several pages: a fragment whose rows and columns both run along dimensions inside the paged one,
        // at those dimensions' own strides, and whose every row and column it stores stays inside its dimension's
        // extent (by the index's range, or by a guard on that very index whose bound the extent holds), lies in the
        // page its index names, read from the table once, and every element is stored inside that page, whose
        // strides along those dimensions are the buffer's.
        let (page, base) = match self.pages.get(&name) {
            Some((paging, _)) => {
                let axis = paging.axis as i64;
                let strides = (
                    self.stride(name, node.row_dim)?.int_literal(),
                    self.stride(name, node.col_dim)?.int_literal(),
                );
                let strided = |ld: i64, stride: Option<i64>| ld == 0 || stride == Some(ld);
                let extents = self.extents.get(&name);
                let most = |side: usize| spans.iter().map(|span| span[side].1).max();
                let inside =
                    |dim: Option<i64>,
                     most: Option<i64>,
                     guard: &Option<(Expression, Expression)>| {
                        let (Some(dim), Some(most), Some(extents)) = (dim, most, extents) else {
                            return false;
                        };
                        let at = usize::try_from(dim).ok();
                        let (Some(at), Some(extent)) = (
                            at.and_then(|at| node.dst_index.get(at)),
                            at.and_then(|at| extents.get(at)),
                        ) else {
                            return false;
                        };
                        let (Some(range), Some(extent)) =
                            (arithmetic(at).range(ctx), extent.range(ctx))
                        else {
                            return false;
                        };
                        let guarded = guard.as_ref().is_some_and(|(base, bound)| {
                            base == at
                                && bound.range(ctx).is_some_and(|bound| bound.hi <= extent.lo)
                        });
                        dim > axis
                            && extents.len() == node.dst_index.len()
                            && range.lo >= 0
                            && (guarded || range.hi + i128::from(most) < extent.lo)
                    };
                if !(strided(node.ldm, strides.0)
                    && strided(node.ldn, strides.1)
                    && inside(node.row_dim, most(0), &node.m_guard)
                    && inside(node.col_dim, most(1), &node.n_guard))
                {
                    return Err(self.refuse(format_args!(
                        "a fragment stored to {name} may cross its pages"
                    )));
                }
                let (page, within) = self.page_of(name, buffer, &node.dst_index, ctx)?;
                (Some(page), within)
            }
            None => (None, self.flat_index(name, &node.dst_index)?),
        };
        let row_stride = match node.ldm {
            0 => self.stride(name, node.row_dim)?,
            ldm => Expression::int(ldm),
        };
        let column_stride = match (node.ldn, node.col_dim) {
            (0, Some(dim)) => self.stride(name, Some(dim))?,
            (0, None) => Expression::int(1),
            (ldn, _) => Expression::int(ldn),
        };
        let mut elements = Vec::with_capacity(count);
        let unknown = [(i64::MIN / 4, i64::MAX / 4); 2];
        for (at, register) in lanes.registers.iter().enumerate() {
            let [rows, columns] = spans.get(at).unwrap_or(&unknown);
            let (row, column) = &register[0];
            let index = plus(
                plus(base.clone(), times(row.clone(), row_stride.clone())),
                times(column.clone(), column_stride.clone()),
            );
            let index = match exchange {
                Some(exchange) => swizzled(index, exchange),
                None => index,
            };
            // A guard the ranges decide is no branch: an element always past its bound is not stored at all.
            match (
                within(&node.m_guard, row, *rows, ctx),
                within(&node.n_guard, column, *columns, ctx),
            ) {
                (Some(None), _) | (_, Some(None)) => elements.push((index, None, false)),
                (Some(Some(m)), Some(Some(n))) => {
                    elements.push((index, Some(binary(Operation::LogicalAnd, m, n)), true));
                }
                (m, n) => elements.push((index, m.flatten().or(n.flatten()), true)),
            }
        }
        let pairs = !node.atomic && (half || elem.dtype == DType::F32);
        let mut at = 0;
        while at < count {
            let (index, guard, stored) = &elements[at];
            if !stored {
                at += 1;
                continue;
            }
            let pair = pairs
                && elements
                    .get(at + 1)
                    .is_some_and(|(next, next_guard, next_stored)| {
                        *next_stored
                            && next_guard == guard
                            && constant_difference(next, index) == Some(1)
                    });
            let group = if pair { 2 } else { 1 };
            // The addresses are computed ahead of the guard, where every store of the statement shares their parts.
            let mut addresses = Vec::with_capacity(group);
            for (index, _, _) in &elements[at..at + group] {
                addresses.push(match page {
                    Some(page) => self.address_in(page, index, ctx)?,
                    None => self.address(name, std::slice::from_ref(index), ctx)?,
                });
            }
            let open = match guard {
                Some(guard) => {
                    let pred = self.pred(guard, ctx)?;
                    Some(self.b.open_if(pred))
                }
                None => None,
            };
            let mut values = Vec::with_capacity(group);
            for (element, registers) in lanes.registers.iter().enumerate().skip(at).take(group) {
                let val = self.stored_value(node, &frags, element, &registers[0], ctx)?;
                values.push(self.stored_element(val, elem)?);
            }
            let store = Opcode::St(buffer.space);
            if pair && self.aligned(&addresses[0], 2 * elem.bytes()) {
                let operands = vec![addresses[0].clone(), Operand::Tuple(values)];
                self.b
                    .emit(Inst::new(store, elem.mem, Vec::new(), operands));
            } else {
                for (address, value) in addresses.into_iter().zip(values) {
                    if node.atomic {
                        let held = self.b.reg(Bank::F32);
                        let add = Opcode::AtomAdd(buffer.space);
                        let operands = vec![address, value.into()];
                        self.b.emit(Inst::new(add, Ty::F32, vec![held], operands));
                    } else {
                        let operands = vec![address, value.into()];
                        self.b
                            .emit(Inst::new(store, elem.mem, Vec::new(), operands));
                    }
                }
            }
            if let Some(open) = open {
                self.b.close_if(open)?;
            }
            at += group;
        }
        Ok(())
    }

    /// What element `at` of a store's fragment is stored as: the register, or the result of the epilogue. The
    /// epilogue is a body of ordinary statements, run through their own rules in a scope of its own: its
    /// parameters are the element of each fragment, and the two reserved names the element's row and column
    /// offset in the fragment.
    fn stored_value(
        &mut self,
        node: &RegStore,
        frags: &[Vec<Reg>],
        at: usize,
        (row, column): &(Expression, Expression),
        ctx: &SimplifyCtx,
    ) -> Result<Val> {
        let (Some(epilogue), Some(result)) = (&node.epilogue, node.epilogue_result) else {
            return Ok(Val::reg(frags[0][at], VTy::F32));
        };
        if node.epilogue_params.len() != frags.len() {
            return Err(self.refuse("an epilogue has a parameter a fragment"));
        }
        let statement = self.statement.clone();
        self.names.push(HashMap::new());
        let done = (|| {
            for (param, frag) in node.epilogue_params.iter().zip(frags) {
                let val = self.named(Val::reg(frag[at], VTy::F32));
                self.bind(*param, val);
            }
            let mut ctx = ctx.clone();
            for (name, offset) in [(ELEMENT_ROW, row), (ELEMENT_COLUMN, column)] {
                let (name, val) = (Name::new(name), self.int(offset, &ctx)?);
                if let Some(range) = offset.range(&ctx) {
                    ctx.ranges.insert(name, range);
                }
                self.bind(name, val);
            }
            self.body(epilogue, &ctx)?;
            self.lookup(result)
        })();
        self.names.pop();
        self.statement = statement;
        done
    }

    /// `val` as one element of a store into a buffer of `elem`: a float rounded to nearest into a narrower one,
    /// an integer as it is.
    fn stored_element(&mut self, val: Val, elem: Elem) -> Result<Reg> {
        use DType::{BF16, F16, F32};
        if val.ty == elem.ty && val.ty.is_byte_float() {
            return Ok(self.register(&val));
        }
        if val.ty.is_int() && elem.ty.is_int() {
            let op = self.as_int(&val, VTy::I32);
            return Ok(self.register(&Val { op, ty: VTy::I32 }));
        }
        let held = dtype_of(val.ty);
        if !val.ty.is_float() || !matches!(elem.dtype, F32 | F16 | BF16) {
            let stored = elem.dtype;
            return Err(self.no_rule(format_args!(
                "a fragment element of {held} stored as {stored}"
            )));
        }
        let reg = self.register(&val);
        if held == elem.dtype {
            return Ok(reg);
        }
        let wide = self.widened(reg, held)?;
        self.narrowed(wide, elem.dtype)
    }

    // --- element by element in registers -----------------------------------------------------------------

    /// One operation over an accumulator of floats, element by element: `out[i] = op(arguments at i)`. An
    /// argument is the element of a fragment, the scalar of the element's row, one scalar for every element, a
    /// condition over the element's own row and column, or a value loaded from them.
    pub(super) fn fragment_apply(&mut self, node: &FragmentApply, ctx: &SimplifyCtx) -> Result<()> {
        let Some(op) = node.op.known() else {
            let name = node.op.name().to_string();
            return Err(self.no_rule(format_args!("the operation {name}")));
        };
        let lanes = Lanes::of(&fragment_table(&node.layout, "c", DType::F32)?);
        let (count, rows) = (lanes.registers.len(), lanes.rows());
        let out = if self.is_fragment(node.out) {
            self.tensor_fragment(node.out, count, VTy::F32)?
        } else if node.in_place {
            let name = node.out;
            return Err(self.refuse(format_args!("{name} is updated before it is declared")));
        } else {
            self.declare_fragment(node.out, count, VTy::F32)
        };
        for (at, register) in lanes.registers.iter().enumerate() {
            let (row, column) = &register[0];
            let mut place = HashMap::new();
            for (name, base, offset) in [
                (FRAGMENT_ROW, &node.row_base, row),
                (FRAGMENT_COLUMN, &node.col_base, column),
            ] {
                if let Some(base) = base {
                    place.insert(Name::new(name), plus(base.clone(), offset.clone()));
                }
            }
            self.names.push(HashMap::new());
            let done = (|| {
                let mut arguments = Vec::with_capacity(node.args.len());
                for (position, argument) in node.args.iter().enumerate() {
                    let held = Name::new(&format!("__fa{position}"));
                    let float = |this: &mut Lowerer, reg: Reg| {
                        this.bind(held, Val::reg(reg, VTy::F32));
                        var(held)
                    };
                    arguments.push(match (&*argument.kind, &argument.names[..]) {
                        ("frag", [fragment]) => {
                            let regs = self.tensor_fragment(*fragment, count, VTy::F32)?;
                            let val = self.named(Val::reg(regs[at], VTy::F32));
                            self.bind(held, val);
                            var(held)
                        }
                        ("row", names) if names.len() > rows[at] => var(names[rows[at]]),
                        ("uniform", []) if argument.expressions.len() == 1 => {
                            argument.expressions[0].clone()
                        }
                        ("uniform", [name]) => {
                            let val = self.lookup(*name)?;
                            match val.ty {
                                VTy::F32 => var(*name),
                                ty => {
                                    let reg = self.register(&val);
                                    let wide = self.widened(reg, dtype_of(ty))?;
                                    float(self, wide)
                                }
                            }
                        }
                        ("coord", []) if argument.expressions.len() == 1 => {
                            argument.expressions[0].substitute(&place)
                        }
                        ("gmem", []) if argument.buffer.is_some() => {
                            let name = argument
                                .buffer
                                .expect("a gathered operand names its buffer");
                            // The lane's coordinates in the operations the range analysis bounds: a clamp of
                            // the index the lane's range keeps inside the bound folds away.
                            let index = argument
                                .expressions
                                .iter()
                                .map(|coordinate| {
                                    arithmetic(&coordinate.substitute(&place)).simplify(ctx)
                                })
                                .collect::<Result<Vec<Expression>>>()?;
                            let buffer = self.buffer(name)?;
                            let address = self.address(name, &index, ctx)?;
                            let value = self.gathered(&buffer, address, None);
                            let wide = self.widened(value, buffer.elem.dtype)?;
                            float(self, wide)
                        }
                        (kind, _) => {
                            return Err(self.refuse(format_args!(
                                "a fragment operand of kind {kind} names what that kind takes"
                            )));
                        }
                    });
                }
                self.float(&Expression::apply(op, arguments), VTy::F32, ctx)
            })();
            self.names.pop();
            let value = done?;
            self.b
                .emit(Inst::new(Opcode::Mov, Ty::F32, vec![out[at]], vec![value]));
        }
        Ok(())
    }

    /// The fold of each of a lane's two rows over a chunk of accumulators side by side: first over the lane's
    /// own elements of the row, in the fragments' order, then with the lanes that hold the row's other columns, by
    /// the table's shuffles. Every lane of the warp takes part, and each then holds its row's whole fold.
    pub(super) fn fragment_row_reduce(&mut self, node: &FragmentRowReduce) -> Result<()> {
        let opcode = match node.op.known() {
            Some(Operation::Add) => Opcode::Add,
            Some(Operation::Maximum) => Opcode::Max,
            Some(Operation::Minimum) => Opcode::Min,
            Some(Operation::Multiply) => Opcode::Mul,
            _ => {
                let name = node.op.name().to_string();
                return Err(self.no_rule(format_args!("a row reduction of {name}")));
            }
        };
        if node.dtype != DType::F32 {
            let dtype = node.dtype;
            return Err(self.no_rule(format_args!("a row reduction at {dtype}")));
        }
        let lanes = Lanes::of(&fragment_table(&node.layout, "c", DType::F32)?);
        let (count, rows) = (lanes.registers.len(), lanes.rows());
        let mut frags = Vec::with_capacity(node.frags.len());
        for name in node.frags.iter() {
            frags.push(self.tensor_fragment(*name, count, VTy::F32)?);
        }
        let mut folds = Vec::with_capacity(2);
        for (row, name) in [node.top, node.bot].into_iter().enumerate() {
            let fold = self.b.state(Bank::F32);
            let mut parts = frags
                .iter()
                .flat_map(|frag| frag.iter().zip(&rows).filter(|(_, at)| **at == row))
                .map(|(reg, _)| *reg);
            let Some(first) = parts.next() else {
                return Err(self.refuse("a row reduction folds a fragment's elements"));
            };
            let start = Inst::new(Opcode::Mov, Ty::F32, vec![fold], vec![first.into()]);
            self.b.emit(start);
            for part in parts {
                let step = self.float_inst(opcode, VTy::F32, vec![fold.into(), part.into()]);
                self.b.emit(Inst {
                    results: vec![fold],
                    ..step
                });
            }
            if let Some(scope) = self.names.last_mut() {
                scope.insert(name, Val::reg(fold, VTy::F32));
            }
            folds.push(fold);
        }
        let every_lane = Operand::Int(-1);
        for xor in &lanes.reduce_xors {
            for fold in &folds {
                let theirs =
                    self.shuffled(Shuffle::Bfly, (*fold, VTy::F32), (*xor, 31), &every_lane)?;
                let step = self.float_inst(opcode, VTy::F32, vec![(*fold).into(), theirs.into()]);
                self.b.emit(Inst {
                    results: vec![*fold],
                    ..step
                });
            }
        }
        Ok(())
    }
}
