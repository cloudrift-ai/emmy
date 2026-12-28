//! The types of a body's values: what the promotion rule gives one that says none ([`promoted`], [`value_types`]), and
//! the check of a typed body.
//!
//! A body a code generator reads says every type itself.
//!
//! Every value-defining statement carries its dtype; an operation takes every operand at the dtype of its definition
//! and yields it; a value read at another dtype is converted by a definition of its own, `name = (dtype)source`; a
//! write stores values of its buffer's element type. A generator that reads such a body decides no promotion and no
//! conversion. The pass that brings a body to this form lives in Python (`ir.types.explicit_conversions`); this is
//! the property as a check, and its error names the statement.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::body::{Body, Seed, Subroutine};
use crate::dtype::{DType, promote};
use crate::elementwise::Operation;
use crate::expr::{CastTarget, Expr, Expression, LitType};
use crate::statement::*;
use crate::text::print::statement_text;
use crate::{Error, Name, Result};

/// The dtype a value expression computes at: a name's dtype by `of` (f32 where it has none), and for an operation the
/// promotion of its operands' dtypes ([`promote`]). A literal contributes no dtype (`2 * x` computes at `x`'s, as
/// `x + x` does), so a value of literals alone is f32, or i32 where every literal is an integer; but a float literal
/// over integer operands alone makes the operation a float one (`0.5 * code`), and an integer literal over truth values
/// alone an i32 one, as C promotes them (`where(c, d, 9)` is 9 where `c` fails). A choice ([`Expression::choice`])
/// promotes its two values alone, as a `where`: its test gives it no type. A cast has its target's type:
/// `(int)` is i32, `(long long)` i64. An operation the compiler knows no property of (an fp8 or fp4 conversion)
/// promotes its operands as one with no integer form: the decode of an fp8 value is an f32.
pub fn promoted<E>(
    value: &Expression,
    of: &mut dyn FnMut(&Name) -> std::result::Result<Option<DType>, E>,
) -> std::result::Result<DType, E> {
    /// The dtype the named operands give alone; `None` where `value` holds none.
    fn named<E>(
        value: &Expression,
        of: &mut dyn FnMut(&Name) -> std::result::Result<Option<DType>, E>,
    ) -> std::result::Result<Option<DType>, E> {
        let (op, operands) = match &**value {
            Expr::Var(name) => return Ok(Some(of(name)?.unwrap_or(DType::F32))),
            Expr::Literal(_) => return Ok(None),
            Expr::Cast(target, _) => return Ok(Some(cast_dtype(target).unwrap_or(DType::F32))),
            _ if let Some((_, values)) = value.choice() => (
                Some(Operation::Where),
                values.map(Expression::clone).to_vec(),
            ),
            Expr::Apply(op, operands) => (op.known(), operands.to_vec()),
            _ => return Ok(Some(DType::I32)),
        };
        let mut held = Vec::with_capacity(operands.len());
        for operand in &operands {
            held.extend(named(operand, of)?);
        }
        let literal = |e: &Expression, of: LitType| matches!(&**e, Expr::Literal(literal) if literal.dtype == of);
        if !held.is_empty()
            && held.iter().all(|dtype| dtype.is_whole())
            && operands.iter().any(|e| literal(e, LitType::Float))
        {
            held.push(DType::F32);
        }
        if !held.is_empty()
            && held.iter().all(|dtype| *dtype == DType::Bool)
            && operands.iter().any(|e| literal(e, LitType::Int))
        {
            held.push(DType::I32);
        }
        Ok((!held.is_empty()).then(|| promote(op, &held)))
    }
    fn integers(value: &Expression) -> bool {
        !matches!(&**value, Expr::Literal(literal) if literal.dtype == LitType::Float)
            && value.children().iter().all(integers)
    }
    Ok(named(value, of)?.unwrap_or(match integers(value) {
        true => DType::I32,
        false => DType::F32,
    }))
}

/// The type an assignment that says none computes at: what its operands give it ([`promoted`]), but `f32` where that
/// is `f16` and the value holds a square or a power, either of which passes what `f16` holds at operands it holds (the
/// squares of a norm). The compiler stamps this type, and the normal form reads it; the type a buffer of the value holds
/// ([`held_type`]) and the tile lift read [`promoted`] alone.
pub fn assigned<E>(
    value: &Expression,
    of: &mut dyn FnMut(&Name) -> std::result::Result<Option<DType>, E>,
) -> std::result::Result<DType, E> {
    fn overflows(value: &Expression) -> bool {
        let own = value.operation().is_some_and(|(op, operands)| match op {
            Operation::Pow => true,
            Operation::Multiply => operands.len() == 2 && operands[0] == operands[1],
            _ => false,
        });
        own || value.children().iter().any(overflows)
    }
    let dtype = promoted(value, of)?;
    Ok(match dtype == DType::F16 && overflows(value) {
        true => DType::F32,
        false => dtype,
    })
}

/// The dtype a fold of values of `value` holds. A combine that picks one of the values (`selecting`: max, min) stays at
/// their type: an f16 max folds in f16. Any other builds magnitude, so it holds the widest of their kind, as torch sums:
/// an integer or a truth value (a count) in i64, exact where an f32 rounds past 2**24 and a narrow integer wraps; a
/// float in f32, which keeps what a 16-bit sum loses.
pub fn folded(selecting: bool, value: DType) -> DType {
    match selecting {
        true => value,
        false => {
            let widest = if value.is_whole() {
                DType::I64
            } else {
                DType::F32
            };
            promote(Some(Operation::Add), &[value, widest])
        }
    }
}

/// The type of each value `body` defines, at any depth: the one its statement says, else the one its operands give it
/// together. A reduction that says none holds what [`folded`] says. A name the body only reads is a coordinate, an
/// integer. A float literal is spelled into the operations that read its name, so it gives them no type there either. A
/// value whose operands do not all say their types has none here, but where the others decide it ([`type_under`]): a
/// load says its buffer's once the loops are joined.
pub fn value_types(body: &Body) -> HashMap<Name, DType> {
    types_of(
        body,
        None,
        &mut Returned::new(Asked::Computed),
        &mut |_, _| (),
    )
}

/// The type each statement of `body` that says one would have if it said none, by its object, with those ahead of it
/// as they are.
pub(crate) fn given_types(body: &Body) -> HashMap<*const Statement, DType> {
    let mut given = HashMap::new();
    types_of(
        body,
        None,
        &mut Returned::new(Asked::Computed),
        &mut |stmt, dtype| {
            given.extend(dtype().map(|dtype| (Arc::as_ptr(stmt), dtype)));
        },
    );
    given
}

/// Which type of a value is asked for.
#[derive(Clone, Copy)]
pub(crate) enum Asked<'a> {
    /// The one the compiler computes it at: a square of `f16` values ([`assigned`]) and a sum of them ([`folded`]) at
    /// `f32`.
    Computed,
    /// The one its source gives it, which a buffer of it holds: those two are `f16`, as a tensor of them is. A load that
    /// says no type has its buffer's.
    Held(&'a HashMap<Name, DType>),
}

/// The types of what subroutines return, each read once, by its object and the type of the state it reads a step back.
pub(crate) struct Returned<'a> {
    asked: Asked<'a>,
    types: HashMap<(usize, Option<DType>), Option<DType>>,
}

impl Returned<'_> {
    fn new(asked: Asked) -> Returned {
        let types = HashMap::new();
        Returned { asked, types }
    }
}

/// What is told each statement that says its type, with the type its operands give it.
type Said<'a> = &'a mut dyn FnMut(&Arc<Statement>, &mut dyn FnMut() -> Option<DType>);

/// [`value_types`] of a body that reads a recurrence of the type `state` a step back, which tells `said` each statement
/// that says its type.
fn types_of(
    body: &Body,
    state: Option<DType>,
    made: &mut Returned,
    said: Said,
) -> HashMap<Name, DType> {
    let asked = made.asked;
    let coordinates = body.axis_names().iter().chain(body.free());
    let mut types: HashMap<Name, DType> = coordinates.map(|name| (*name, DType::I32)).collect();
    let mut literals: HashMap<Name, Expression> = HashMap::new();
    body.walk(&mut |here| {
        let stmt = here.stmt();
        if let Some((name, literal)) = literal_binding(stmt) {
            literals.insert(*name, literal.clone());
        }
        let of = |value: &Expression| {
            let names = value.free_vars();
            match names.iter().any(|name| literals.contains_key(name)) {
                true => given_type(&value.substitute(&literals), &types, asked),
                false => given_type(value, &types, asked),
            }
        };
        let mut given = || match &**stmt {
            // A value of a step reads the recurrence the call names, or the one whose step holds the call.
            Statement::Call(call) if call.target.is_open() => {
                let state = match &call.recur {
                    Some(recurrence) => returned(&recurrence.0, made),
                    None => state,
                };
                returns(&call.target.0, state, made)
            }
            Statement::Call(call) => returned(&call.target.0, made),
            Statement::Recur(_) => state,
            Statement::Assign(assign) => of(&assign.value),
            Statement::Let(held) => of(&held.value),
            Statement::Load(load) => match asked {
                Asked::Held(buffers) => buffers.get(&load.input).copied(),
                Asked::Computed => None,
            },
            Statement::Accum(accum) if matches!(asked, Asked::Held(_)) => of(&accum.value),
            Statement::Accum(accum) => {
                let selecting = accum.op.info().is_some_and(|op| op.selecting);
                match of(&accum.value) {
                    Some(value) => Some(folded(selecting, value)),
                    None => (!selecting).then_some(DType::F32),
                }
            }
            Statement::Select(select) => whatever(&types, &mut |of| {
                let held = select.branches.iter().map(|branch| of(&branch.value));
                promote(Some(Operation::Where), &held.collect::<Vec<_>>())
            }),
            _ => None,
        };
        let dtype = match stmt.dtype() {
            Some(dtype) => {
                said(stmt, &mut given);
                Some(*dtype)
            }
            None => given(),
        };
        if let Some(dtype) = dtype {
            types.extend(stmt.defines().into_iter().map(|name| (name, dtype)));
        }
    });
    types
}

/// The literal a `Let`, or a value that is no operation, binds its name to, when the literal reads through as itself: a
/// float constant at the default precision, or an integer constant with no declared width. A typed integer carries a
/// width the literal would lose.
pub(crate) fn literal_binding(stmt: &Statement) -> Option<(&Name, &Expression)> {
    let (name, value, dtype) = match stmt {
        Statement::Let(held) => (&held.name, &held.value, held.dtype),
        Statement::Assign(held) => (&held.name, &held.value, held.dtype),
        _ => return None,
    };
    let through = match value.as_literal()?.dtype {
        LitType::Float => dtype.is_none_or(|dtype| dtype == DType::F32),
        LitType::Int => dtype.is_none(),
        LitType::Bool => false,
    };
    through.then_some((name, value))
}

/// The type of what `sub` returns, as [`value_types`] gives a call of it; `None` where its body does not say it.
pub fn returned_type(sub: &Arc<Subroutine>) -> Option<DType> {
    returned(sub, &mut Returned::new(Asked::Computed))
}

/// The type a buffer of what `sub` returns holds ([`Asked::Held`]), `buffers` the types of the buffers its loads may
/// name and `recurrence` the one a call of it names where it is a value of a step; `None` where these do not say it.
pub fn held_type(
    sub: &Arc<Subroutine>,
    buffers: &HashMap<Name, DType>,
    recurrence: Option<&Arc<Subroutine>>,
) -> Option<DType> {
    let mut made = Returned::new(Asked::Held(buffers));
    match recurrence {
        Some(recurrence) => {
            let state = returned(recurrence, &mut made);
            returns(sub, state, &mut made)
        }
        None => returned(sub, &mut made),
    }
}

/// The type of what `sub` returns, read once. A recurrence is its seed or what its step returns, so it has the promotion
/// of the two, the step reading it at that type: a count of i64 values from an integer zero is an i64, and none where no
/// one type is both.
pub(crate) fn returned(sub: &Arc<Subroutine>, made: &mut Returned) -> Option<DType> {
    let key = (Arc::as_ptr(sub) as usize, None);
    if let Some(found) = made.types.get(&key) {
        return *found;
    }
    let seeded = match &sub.seed {
        Some(Seed::Value(seed)) => returned(seed, made),
        Some(Seed::Number(number)) => type_under(
            &Expression::literal(number.value, number.dtype),
            &HashMap::new(),
        ),
        None => return returns(sub, None, made),
    };
    let mut held = |state: DType| {
        returns(sub, Some(state), made).map(|step| promote(Some(Operation::Where), &[state, step]))
    };
    let dtype = seeded
        .and_then(&mut held)
        .filter(|state| held(*state) == Some(*state));
    made.types.insert(key, dtype);
    dtype
}

/// The type of what the body of `sub` returns where the recurrence it reads a step back has the type `state`.
fn returns(sub: &Arc<Subroutine>, state: Option<DType>, made: &mut Returned) -> Option<DType> {
    let key = (Arc::as_ptr(sub) as usize, state);
    if let Some(found) = made.types.get(&key) {
        return *found;
    }
    let dtype = types_of(&sub.body, state, made, &mut |_, _| ())
        .get(&sub.result)
        .copied();
    made.types.insert(key, dtype);
    dtype
}

/// The type `value` computes at where its names have the types `types`; `None` where one of them has none there and the
/// type follows from it.
pub(crate) fn type_under(value: &Expression, types: &HashMap<Name, DType>) -> Option<DType> {
    given_type(value, types, Asked::Computed)
}

fn given_type(value: &Expression, types: &HashMap<Name, DType>, asked: Asked) -> Option<DType> {
    whatever(types, &mut |of| {
        let mut of = |name: &Name| Ok::<_, std::convert::Infallible>(Some(of(name)));
        let named = match asked {
            Asked::Computed => assigned(value, &mut of),
            Asked::Held(_) => promoted(value, &mut of),
        };
        match named {
            Ok(dtype) => dtype,
        }
    })
}

/// A promotion over the types it asks of names.
type Promotes<'a> = &'a mut dyn FnMut(&mut dyn FnMut(&Name) -> DType) -> DType;

/// What `promotes` gives of the types of names, whatever the ones are that `types` does not hold: a promotion of one
/// `f32` is `f32`, and any other follows from every type in it.
fn whatever(types: &HashMap<Name, DType>, promotes: Promotes) -> Option<DType> {
    let mut missing = false;
    let mut at = |unknown: DType| {
        promotes(&mut |name| {
            types.get(name).copied().unwrap_or_else(|| {
                missing = true;
                unknown
            })
        })
    };
    let (half, integer) = (at(DType::F16), at(DType::I32));
    (!missing || (half == DType::F32 && integer == DType::F32)).then_some(half)
}

/// Whether `body`'s `assign` defines its value at the type its operation computes at, and that type: `None` where the
/// two part, and no type where nothing says it. The operation computes at the type its operands give it, and the value
/// is converted to the one the statement says.
pub(crate) fn computed_at(assign: &Assign, types: &HashMap<Name, DType>) -> Option<Option<DType>> {
    let given = type_under(&assign.value, types);
    (assign.dtype.is_none() || assign.dtype == given).then_some(given)
}

/// The type the operation of `assign` computes at ahead of any conversion of what it gives: `f16` where its operands and
/// its value are, and `f32` for any other floats. Integer algebra said to be a wider integer computes at that width, as
/// the compiler types it: `i32 v = -x` of a byte does not wrap. Said to be a narrower one, or a bitwise not, it computes
/// at its operands' type and converts, as torch does: `i32 v = x // y` of i64 values, `i64 v = bitwise_not(c)`.
pub(crate) fn computes(assign: &Assign, types: &HashMap<Name, DType>) -> Option<DType> {
    let given = type_under(&assign.value, types);
    let algebra = || {
        let floats = |e: &Expression| matches!(e.as_literal(), Some(literal) if literal.dtype == LitType::Float);
        let operation = assign.value.operation();
        operation.is_some_and(|(op, operands)| {
            op.info().integer && op != Operation::BitwiseNot && !operands.iter().any(floats)
        })
    };
    match (given, assign.dtype) {
        (Some(DType::F16), Some(to)) if to != DType::F16 => Some(DType::F32),
        (Some(from), Some(to))
            if from.is_whole() && to.is_whole() && to.width() >= from.width() && algebra() =>
        {
            Some(to)
        }
        _ => given,
    }
}

/// Check that `body` is typed in full. `buffers` gives the element dtype of the buffers the body reads and writes by
/// name; a write to a buffer it does not hold is checked against the write's own dtype alone.
pub fn check_types(body: &Body, buffers: &HashMap<Name, DType>) -> Result<()> {
    let mut scope = Scope {
        buffers,
        types: HashMap::new(),
        defined: HashSet::new(),
    };
    scope.declare(body);
    scope.body(body)
}

struct Scope<'a> {
    buffers: &'a HashMap<Name, DType>,
    /// The dtype of each name a typed statement defines. A body's names are unique, and a definition may stand in a
    /// sibling scope behind its reader, so the declared ones are collected before the walk.
    types: HashMap<Name, DType>,
    /// Every name some statement defines.
    defined: HashSet<Name>,
}

impl Scope<'_> {
    fn declare(&mut self, body: &Body) {
        for stmt in body.stmts() {
            self.defined.extend(stmt.defines());
            match &**stmt {
                Statement::Load(load) => {
                    if let Some(dtype) = load.dtype {
                        self.types
                            .extend(load.names.iter().map(|name| (*name, dtype)));
                    }
                }
                Statement::Let(index) if index.dtype.is_none() => {
                    self.types.insert(index.name, DType::I32);
                }
                Statement::Assign(_)
                | Statement::Accum(_)
                | Statement::Init(_)
                | Statement::Let(_) => {
                    if let (Some(name), Some(dtype)) = (stmt.name(), stmt.dtype()) {
                        self.types.insert(*name, *dtype);
                    }
                }
                _ => {}
            }
            for nested in stmt.nested() {
                self.declare(&nested);
            }
        }
    }

    /// The dtype of a name. One no typed statement defines is f32 when an exempt statement defines it (a fragment
    /// statement's scalar), and an integer when the body only reads it: an axis, a symbolic size, a thread coordinate.
    fn dtype(&self, name: &Name) -> DType {
        match self.types.get(name) {
            Some(dtype) => *dtype,
            None if self.defined.contains(name) => DType::F32,
            None => DType::I32,
        }
    }

    fn body(&mut self, body: &Body) -> Result<()> {
        for stmt in body.stmts() {
            self.statement(stmt).map_err(|why| {
                let text = statement_text(stmt).unwrap_or_else(|_| format!("{stmt:?}"));
                Error::Type(format!("untyped statement `{}`: {why}", text.trim()))
            })?;
            for nested in stmt.nested() {
                self.body(&nested)?;
            }
        }
        Ok(())
    }

    fn statement(&mut self, stmt: &Statement) -> std::result::Result<(), String> {
        match stmt {
            Statement::Load(load) => {
                declared(load.dtype)?;
            }
            Statement::Assign(assign) => self.value(&assign.value, declared(assign.dtype)?)?,
            Statement::Accum(accum) => self.operand(&accum.value, declared(accum.dtype)?)?,
            Statement::Let(binding) => {
                // An index with no dtype is an integer whose width the flat-index step decides.
                if binding.dtype.is_none() && binding.value.as_literal().is_some() {
                    return Err("a literal binding carries no dtype".into());
                }
            }
            Statement::Select(select) => {
                let Some(first) = select.branches.first() else {
                    return Ok(());
                };
                let dtype = self.dtype(&first.value);
                for branch in select.branches.iter() {
                    self.name(&branch.value, dtype)?;
                }
                self.types.insert(select.name, dtype);
            }
            Statement::Write(write) => {
                let dtype = declared(write.value_dtype)?;
                for value in write.values.iter() {
                    self.name(value, dtype)?;
                }
                if let Some(element) = self.buffers.get(&write.output)
                    && *element != dtype
                {
                    return Err(format!(
                        "stores {dtype} values into the {element} buffer {}",
                        write.output
                    ));
                }
            }
            // Cross-thread combines: the merge program runs at the statement's dtype, and the PTX compiler converts a
            // name read at another one where it compiles the combine.
            Statement::TreeHalve(_) | Statement::WarpShuffle(_) | Statement::WarpBroadcast(_) => {}
            // A fragment gathered element by element says both element types, as a `Load` says its own.
            Statement::FragmentLoad(load) => {
                let (source, fragment) = (declared(load.src_dtype)?, declared(load.dtype)?);
                if let Some(element) = self.buffers.get(&load.src_buffer)
                    && *element != source
                {
                    return Err(format!(
                        "reads {source} elements from the {element} buffer {}",
                        load.src_buffer
                    ));
                }
                if fragment.is_integer() {
                    return Err(format!("a fragment of {fragment} elements"));
                }
            }
            // A store's epilogue is a body of its own, typed like any: its parameters are the f32 elements of the
            // accumulators, and the other names it reads are coordinates. The cells stored with it carry their own.
            Statement::RegStore(store) => {
                if let Some(epilogue) = &store.epilogue {
                    let mut scope = Scope {
                        buffers: self.buffers,
                        types: store
                            .epilogue_params
                            .iter()
                            .map(|p| (*p, DType::F32))
                            .collect(),
                        defined: store.epilogue_params.iter().copied().collect(),
                    };
                    scope.declare(epilogue);
                    scope.body(epilogue).map_err(|why| why.to_string())?;
                }
                for cell in store.run.iter() {
                    self.statement(cell)?;
                }
            }
            // What computes on a fragment's registers: a pointwise operand's conversion to the fragment algebra's
            // f32 is typed by the PTX compiler's fragment expansion, from the fragments' declarations, because its
            // operands are register elements no name stands for.
            // The other statements move whole registers and convert nothing.
            Statement::FragmentApply(_) | Statement::FragmentRowReduce(_) => {}
            // Everything else defines no scalar value: structure, declarations, copies of bytes, barriers.
            _ => {}
        }
        Ok(())
    }

    /// A definition's value at `dtype`: a name or a literal, one conversion, or one operation.
    fn value(&self, value: &Expression, dtype: DType) -> std::result::Result<(), String> {
        match &**value {
            Expr::Cast(target, _) => match cast_dtype(target) {
                Some(to) if to == dtype => Ok(()),
                Some(to) => Err(format!("a conversion to {to} defines a {dtype} value")),
                None => Err(format!("a cast to {target}, which is no dtype")),
            },
            Expr::FlatIndex(..) | Expr::Builtin(_) if !dtype.is_integer() => {
                Err(format!("an index defines a {dtype} value"))
            }
            Expr::FlatIndex(..) | Expr::Builtin(_) => Ok(()),
            // A reinterpretation reads its operand's bits at whatever dtype holds them.
            Expr::Apply(..) if matches!(value.operation(), Some((Operation::Bitcast, _))) => Ok(()),
            // A comparison defines a truth value; its operands compute at one dtype, the first named one's.
            Expr::Apply(_, operands)
                if value.operation().is_some_and(|(op, _)| op.is_comparison()) =>
            {
                if dtype != DType::Bool {
                    return Err(format!("a comparison defines a {dtype} value"));
                }
                match operands.iter().find_map(|operand| operand.as_var()) {
                    Some(name) => operands
                        .iter()
                        .try_for_each(|operand| self.operand(operand, self.dtype(name))),
                    None => Ok(()),
                }
            }
            _ => self.operand(value, dtype),
        }
    }

    /// An operand of an operation at `dtype`: a name at that dtype, a literal it can spell, or a nested operation
    /// of the same region, whose operands are held to the same dtype.
    fn operand(&self, operand: &Expression, dtype: DType) -> std::result::Result<(), String> {
        match &**operand {
            Expr::Var(name) => self.name(name, dtype),
            Expr::Literal(literal) if literal.dtype == LitType::Float && dtype.is_integer() => {
                Err(format!("a float literal in {dtype} arithmetic"))
            }
            Expr::Literal(_) => Ok(()),
            // A choice's test is a truth value of any dtype.
            _ if let Some((_, values)) = operand.choice() => values
                .into_iter()
                .try_for_each(|value| self.operand(value, dtype)),
            Expr::Apply(_, operands) => operands
                .iter()
                .try_for_each(|operand| self.operand(operand, dtype)),
            _ => Err(format!(
                "the operand {} is neither a name, a literal nor an operation",
                operand
                    .try_text()
                    .unwrap_or_else(|_| format!("{operand:?}"))
            )),
        }
    }

    fn name(&self, name: &Name, dtype: DType) -> std::result::Result<(), String> {
        let own = self.dtype(name);
        if own == dtype {
            Ok(())
        } else {
            Err(format!(
                "reads {name} ({own}) at {dtype} with no conversion"
            ))
        }
    }
}

fn declared(dtype: Option<DType>) -> std::result::Result<DType, String> {
    dtype.ok_or_else(|| "it carries no dtype".to_string())
}

/// The dtype a cast converts to: a dtype by name, or one of the C spellings an index cast uses.
fn cast_dtype(target: &CastTarget) -> Option<DType> {
    match target {
        CastTarget::Known(LitType::Int) => Some(DType::I32),
        CastTarget::Known(LitType::Float) => Some(DType::F32),
        CastTarget::Known(LitType::Bool) => Some(DType::Bool),
        CastTarget::Other(name) if name.as_str() == "long long" => Some(DType::I64),
        CastTarget::Other(name) => name.as_str().parse().ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse::parse_body;

    fn check(source: &str) -> Result<()> {
        let buffers = HashMap::from([(Name::new("O"), DType::F16), (Name::new("A"), DType::F16)]);
        check_types(&parse_body(source).unwrap(), &buffers)
    }

    #[test]
    fn a_recurrence_has_the_type_that_holds_its_seed_and_its_step() {
        for (seed, step, held) in [
            ("0", "i64", Some(DType::I64)),
            ("0", "i32", Some(DType::I32)),
            ("0", "f32", Some(DType::F32)),
            ("0.0", "f16", Some(DType::F32)),
            ("0.0", "i64", Some(DType::F32)),
        ] {
            let text = format!(
                "sub f(k in 0..4) -> s seed {seed}:\n  p = recur(k - 1)\n  {step} a = load A[k]\n  s = p + a\nfor k in 0..4:\n  x = call f[A](k)\n  O[k] = x"
            );
            let types = value_types(&parse_body(&text).unwrap());
            assert_eq!(types.get(&Name::new("x")).copied(), held, "{text}");
        }
    }

    /// A buffer of a value holds the type its source gives it; the compiler computes a square of `f16` values and a sum
    /// of them at `f32`.
    #[test]
    fn a_buffer_holds_the_type_the_source_gives_where_the_compiler_computes_wider() {
        for (step, computed, held) in [
            ("v = a * a", DType::F32, DType::F16),
            ("v = a + a", DType::F16, DType::F16),
            ("f32 v = a * a", DType::F32, DType::F32),
            ("v <- add(v, a) over k", DType::F32, DType::F16),
        ] {
            let text = format!(
                "sub f(i in 0..4) -> v:\n  for k in 0..4:\n    f16 a = load A[i, k]\n    {step}\nfor i in 0..4:\n  x = call f[A](i)\n  O[i] = x"
            );
            let sub = called(&parse_body(&text).unwrap(), "f");
            assert_eq!(returned_type(&sub), Some(computed), "{step}");
            assert_eq!(held_type(&sub, &HashMap::new(), None), Some(held), "{step}");
        }
    }

    /// A value of a step has no type of its own where it reads the state: the recurrence its call names gives it.
    #[test]
    fn a_value_of_a_step_has_the_type_its_recurrence_gives_it() {
        let text = "sub start() -> z:\n  f16 z = load Z[0]\nsub gain(t in 0..3) -> u:\n  p = recur(t - 1)\n  u = p + p\n\
                    sub walk(t in 0..3) -> s seed start[Z]:\n  u = call gain[](t)\n  f16 a = load A[t]\n  s = u + a\n\
                    for t in 0..3:\n  u = call gain[](t) recur walk[Z, A]\n  O[t] = u";
        let body = parse_body(text).unwrap();
        let mut found = None;
        body.walk(&mut |here| {
            if let Statement::Call(call) = &**here.stmt()
                && let Some(recurrence) = &call.recur
            {
                found = Some((call.target.0.clone(), recurrence.0.clone()));
            }
        });
        let (gain, walk) = found.unwrap();
        assert_eq!(held_type(&gain, &HashMap::new(), None), None);
        assert_eq!(
            held_type(&gain, &HashMap::new(), Some(&walk)),
            Some(DType::F16)
        );
    }

    #[test]
    fn a_load_that_says_no_type_has_its_buffers() {
        let text = "sub f(i in 0..4) -> v:\n  a = load A[i]\n  v = a + a\nfor i in 0..4:\n  x = call f[A](i)\n  O[i] = x";
        let sub = called(&parse_body(text).unwrap(), "f");
        assert_eq!(held_type(&sub, &HashMap::new(), None), None);
        let buffers = HashMap::from([(Name::new("A"), DType::F16)]);
        assert_eq!(held_type(&sub, &buffers, None), Some(DType::F16));
    }

    fn called(body: &Body, name: &str) -> Arc<Subroutine> {
        let mut found = None;
        body.walk(&mut |here| {
            if let Statement::Call(call) = &**here.stmt()
                && call.target.0.name == Name::new(name)
            {
                found = Some(call.target.0.clone());
            }
        });
        found.unwrap()
    }

    #[test]
    fn a_fold_that_selects_keeps_its_values_type_by_either_spelling() {
        for (op, held) in [
            ("max", DType::F16),
            ("maximum", DType::F16),
            ("min", DType::F16),
            ("add", DType::F32),
        ] {
            let body = parse_body(&format!(
                "for k in 0..4:\n  f16 a = load A[k]\n  t <- {op}(t, a) over k"
            ))
            .unwrap();
            assert_eq!(value_types(&body)[&Name::new("t")], held, "{op}");
        }
    }

    /// A choice gives back one of its values, so it has their type, whatever its test is: a `where` is typed as a
    /// `?:` and a select are, by the promotion of its two values alone.
    #[test]
    fn a_choice_has_the_type_of_its_values_whatever_its_test() {
        let head = "f16 a = load A[i]\nf16 b = load B[i]\nbf16 h = load H[i]\nbf16 g = load G[i]\n\
                    f32 f = load F[i]\nu8 u = load U[i]\nu8 w = load W[i]\ni32 n = load N[i]\n\
                    bool c = a < b\nf16 e = (f16)c\nf32 x = (f32)c\nlet k = i < 2\n";
        let typed = |line: &str| {
            let body = parse_body(&format!(
                "for i in 0..4:\n{}",
                indent(&format!("{head}{line}"))
            ))
            .unwrap();
            value_types(&body)[&Name::new("v")]
        };
        let (f16, f32, u8) = (DType::F16, DType::F32, DType::U8);
        for test in ["c", "e", "x", "k", "a > 0.0", "i < 2"] {
            for (values, dtype) in [
                ("a, b", f16),
                ("a, 0.0", f16),
                ("0.0, a", f16),
                ("h, g", f32),
                ("a, h", f32),
                ("a, f", f32),
                ("u, w", u8),
                ("u, n", DType::I32),
                ("u, 0.5", f32),
                ("0.0, -1000000000.0", f32),
                ("where(k, a, b), b", f16),
            ] {
                assert_eq!(
                    typed(&format!("v = where({test}, {values})")),
                    dtype,
                    "where({test}, {values})"
                );
            }
        }
        assert_eq!(typed("v = where(c, a, b) + a"), f16);
        assert_eq!(typed("v = i < 2 ? a : b"), f16);
        assert_eq!(typed("v = maximum(a, b)"), f16);
        assert_eq!(typed("f32 v = where(c, a, b)"), f32);
    }

    /// An operation with an integer meaning over whole numbers alone computes at their integer type: a truth value is
    /// an integer of width one, a coordinate an `i32`, an integer literal takes its neighbours' type and a cast its
    /// target's. A true division, a float function and a float operand or literal make it a float one.
    #[test]
    fn an_operation_over_whole_numbers_computes_at_their_integer_type() {
        let head = "i64 x = load X[i]\ni64 y = load Y[i]\ni32 n = load N[i]\nu8 u = load U[i]\n\
                    f32 f = load F[i]\nbool c = x < y\nbool e = y < x\n";
        let typed = |line: &str, name: &str| {
            let body = parse_body(&format!(
                "for i in 0..4:\n{}",
                indent(&format!("{head}{line}"))
            ))
            .unwrap();
            value_types(&body)[&Name::new(name)]
        };
        let (i64, i32, f32) = (DType::I64, DType::I32, DType::F32);
        for (value, dtype) in [
            ("maximum(x, y)", i64),
            ("minimum(x, 3)", i64),
            ("maximum(i, 3)", i32),
            ("abs(x)", i64),
            ("square(x)", i64),
            ("copy(x)", i64),
            ("positive(x)", i64),
            ("bitwise_not(x)", i64),
            ("bitwise_not(c)", DType::Bool),
            ("c & e", DType::Bool),
            ("c + x", i64),
            ("c * u", DType::U8),
            ("c * 3", DType::I32),
            ("c + e", DType::I32),
            ("c * e", DType::I32),
            ("maximum(c, e)", DType::Bool),
            ("where(c, e, 0)", DType::I32),
            ("where(c, e, true)", DType::Bool),
            ("c & true", DType::Bool),
            ("x * 9 + i", i64),
            ("(i64)n + n", i64),
            ("(long long)n + n", i64),
            ("x // y", i64),
            ("x % y", i64),
            ("0.5 * x", f32),
            ("x / y", f32),
            ("exp(x)", f32),
            ("maximum(x, f)", f32),
            ("maximum(x, 0.5)", f32),
        ] {
            assert_eq!(typed(&format!("v = {value}"), "v"), dtype, "{value}");
        }
        for (fold, dtype) in [
            ("add(t, c)", i64),
            ("maximum(t, i)", i32),
            ("minimum(t, x)", i64),
        ] {
            assert_eq!(typed(&format!("t <- {fold} over i"), "t"), dtype, "{fold}");
        }
    }

    fn indent(text: &str) -> String {
        text.lines().map(|line| format!("  {line}\n")).collect()
    }

    #[test]
    fn a_body_with_every_conversion_spelled_passes() {
        check(
            "f16 a = load A[i]\n\
             f32 a__f32 = (f32)a\n\
             f32 y = a__f32 * 2 + a__f32\n\
             f16 y__f16 = (f16)y\n\
             f16 O[i] = y__f16",
        )
        .unwrap();
    }

    #[test]
    fn an_implied_conversion_names_its_statement() {
        let mixed = check("f16 a = load A[i]\nf32 y = a * 2").unwrap_err();
        assert!(
            mixed.to_string().contains("`f32 y = 2 * a`")
                || mixed.to_string().contains("`f32 y = a * 2`"),
            "{mixed}"
        );
        assert!(
            mixed.to_string().contains("reads a (f16) at f32"),
            "{mixed}"
        );
        let untyped = check("f16 a = load A[i]\ny = a").unwrap_err();
        assert!(
            untyped.to_string().contains("carries no dtype"),
            "{untyped}"
        );
        let store = check("f16 a = load A[i]\nf32 y = (f32)a\nf32 O[i] = y").unwrap_err();
        assert!(
            store.to_string().contains("into the f16 buffer O"),
            "{store}"
        );
    }

    #[test]
    fn a_comparison_defines_a_truth_value() {
        check("f16 a = load A[i]\nbool c = a < 1.0\nf32 m = (f32)c").unwrap();
        let implied = check("f32 a = (f32)i\nf32 m = a < 1.0").unwrap_err();
        assert!(
            implied
                .to_string()
                .contains("a comparison defines a f32 value"),
            "{implied}"
        );
    }

    #[test]
    fn a_choice_reads_its_test_at_any_dtype() {
        check("f16 a = load A[i]\nbool c = a < 1.0\nf16 v = where(c, a, 0.0)\nf16 y = where(c, a, a) * a\nf16 O[i] = v")
            .unwrap();
        let mixed =
            check("f16 a = load A[i]\nbool c = a < 1.0\nf32 v = where(c, a, 0.0)").unwrap_err();
        assert!(
            mixed.to_string().contains("reads a (f16) at f32"),
            "{mixed}"
        );
    }

    #[test]
    fn a_name_the_body_only_reads_is_an_integer() {
        check("i32 k = i * 4 + n\nf32 x = (f32)k").unwrap();
        assert!(check("f32 x = i * 4").is_err());
    }
}
