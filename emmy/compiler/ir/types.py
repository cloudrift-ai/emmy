"""The types of a statement body: the dtype every definition computes at, and every conversion a definition of its own.

Two steps, both pure ``Body -> Body`` and deciding nothing:

- :func:`stamp_types` gives each ``Load`` / ``Assign`` / ``Accum`` / ``Write`` its dtype by the promotion rule. Kernel
  lowering runs it early (``030_stamp_types``), so the passes after it read dtypes off the statements.
- :func:`explicit_conversions` leaves a code generator nothing to work out. Every operation takes its operands at the
  dtype it computes at and yields that dtype; a value read at another dtype is converted by a definition of its own,
  ``name = (dtype)source``; a write stores a value of its buffer's element type; a comparison defines a truth value
  (``bool``), converted once where it is declared another dtype. Which dtype an operation computes at is
  decided here and nowhere else: natively where the target has the operation at the result's dtype and every operand
  is already there, over integers where every operand is one, else in f32 with the result converted once.

The PTX compiler and the Loop IR runner compile what the body then says. ``check_types`` (the crate) is the property
as a check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from emmy.compiler.dtype import BOOL, F16, F32, I32, INTEGER_NAMES, DataType
from emmy.compiler.dtype import get as dtype_get
from emmy.compiler.ir.expression import CastExpression, Expression, Literal, TernaryExpression, Var, assigned_dtype, promoted_dtype
from emmy.compiler.ir.expression import folded_dtype as _folded_dtype
from emmy.compiler.ir.stmt import Accum, Assign, Body, Call, Init, Let, Load, Select, SelectBranch, Statement, Write, dtype_promote

#: The comparisons: whatever their operands compute at, each yields a truth value.
_COMPARISONS = frozenset({"equal", "not_equal", "greater", "less", "greater_equal", "less_equal"})

#: The operations that read integer operands as integers whatever they give: a comparison of two indices, and a choice.
_INTEGER_OPERATORS = _COMPARISONS | {"where"}

#: The dtypes of whole numbers: an integer, or a truth value, which arithmetic reads as an integer of width one.
_WHOLE = INTEGER_NAMES | {BOOL.name}


#: The operations that yield their operand: a copy, and the fp8 casts, whose value is the conversion of the operand.
_IDENTITIES = frozenset({"copy", "from_f8e4m3", "from_f8e5m2", "to_f8e4m3", "to_f8e5m2"})


@dataclass
class _StampCtx:
    """Per-walk state. ``buf_dtypes`` maps an op I/O buffer name to its
    dtype; ``ssa_dtypes`` accumulates as Stmts are stamped."""

    buf_dtypes: dict[str, DataType]
    ssa_dtypes: dict[str, DataType] = field(default_factory=dict)
    #: The names the body defines; one it only reads is a coordinate, an i32.
    defined: frozenset[str] = frozenset()


def stamp_types(body: Body, buf_dtypes: dict[str, DataType], known: dict[str, DataType] | None = None) -> Body:
    """``body`` with the dtype of every ``Load`` (of a buffer in ``buf_dtypes``), ``Assign``, ``Accum`` and ``Write``
    stamped. A stamp already there is kept: a declared dtype is the result type.

    - ``Load`` takes its buffer's dtype.
    - ``Assign`` takes the promotion of its value's named operands node by node (``assigned_dtype``; a literal
      contributes no dtype, so ``2 * x`` computes at ``x``'s), but a square ``x * x`` or a ``pow`` of f16 takes f32.
    - ``Accum`` takes the dtype its fold holds (:func:`folded_dtype`).
    - ``Write`` takes its value's dtype.
    - A ``Call``, which declares none, has the dtype of the value its subroutine returns (``Subroutine.dtype``).

    ``known`` types the names the body reads and something else defines.
    """
    defined = _defined(body)
    while True:
        ctx = _StampCtx(buf_dtypes=buf_dtypes, ssa_dtypes=dict(known or {}), defined=defined)
        _seed_explicit_dtypes(body, ctx)
        stamped = _stamp_body(body, ctx)
        if stamped == body:
            return body
        body = stamped


def value_dtypes(body: Body) -> dict[str, DataType]:
    """The dtype of every name ``body`` types: the declared ones, and those the promotion rule gives the rest."""
    ctx = _StampCtx({}, defined=_defined(body))
    _seed_explicit_dtypes(body, ctx)
    _stamp_body(body, ctx)
    return ctx.ssa_dtypes


def _defined(body: Body) -> frozenset[str]:
    return frozenset(name for s in body.iter() for name in s.defines())


def _seed_explicit_dtypes(body: Body, ctx: _StampCtx) -> None:
    """Register explicit SSA types before inference: what a statement declares, and what a subroutine returns to a call.

    Materialization can place a typed definition in a sibling body visited after one of its uses. Each inference walk
    still performs promotion in execution order, but no longer mistakes that known integer input for f32. The caller
    repeats the walk until inferred upstream types have propagated through every consumer.
    """
    for s in body:
        if isinstance(s, Load) and s.dtype is not None:
            ctx.ssa_dtypes.update((name, s.dtype) for name in s.names)
        elif isinstance(s, (Assign, Accum, Init, Let)) and s.dtype is not None:
            ctx.ssa_dtypes[s.name] = s.dtype
        elif isinstance(s, Call) and s.target.dtype is not None:
            ctx.ssa_dtypes[s.name] = dtype_get(s.target.dtype)
        for nested in s.nested():
            _seed_explicit_dtypes(nested, ctx)


def _stamp_body(body: Body, ctx: _StampCtx) -> Body:
    return Body(_stamp_stmt(s, ctx) for s in body)


def _stamp_stmt(s: Statement, ctx: _StampCtx) -> Statement:
    if isinstance(s, Load):
        return _stamp_load(s, ctx)
    if isinstance(s, Assign):
        return _stamp_assign(s, ctx)
    if isinstance(s, Select):
        ctx.ssa_dtypes[s.name] = dtype_get(dtype_promote("where", [(ctx.ssa_dtypes.get(b.value) or F32).name for b in s.branches]))
        return s
    if isinstance(s, Write):
        return _stamp_write(s, ctx)
    if isinstance(s, Accum):
        return _stamp_accum(s, ctx)
    if isinstance(s, Init):
        ctx.ssa_dtypes[s.name] = s.dtype or F32
        return s
    if isinstance(s, Let):
        # A float literal takes f32 when nothing narrows it, and a whole one, which a value that cancels leaves
        # (`x - x`), is an integer: a `/` is a true quotient of integers too. An index keeps its expression's type.
        if s.dtype is None and isinstance(s.value, Literal) and s.value.dtype in ("float", "int"):
            s = s.replace(dtype=F32 if s.value.dtype == "float" else I32)
        if s.dtype is not None:
            ctx.ssa_dtypes[s.name] = s.dtype
        return s
    # Block-structured stmts (Tile / Loop / Cond, …):
    # recurse through children via the generic ``nested()`` / ``with_bodies()``
    # protocol — no isinstance ladder.
    nested = s.nested()
    if not nested:
        return s
    return s.with_bodies(tuple(_stamp_body(b, ctx) for b in nested))


def folded_dtype(op, value: DataType) -> DataType:
    """The dtype a fold by ``op`` of values of ``value`` holds (the crate's ``types::folded``): a combine that selects
    stays at ``value``; any other holds the widest of its kind, an integer in i64 and a float in f32."""
    return dtype_get(_folded_dtype(op.name, value.name))


def _stamp_accum(s: Accum, ctx: _StampCtx) -> Accum:
    """The accumulator at the dtype its fold holds (:func:`folded_dtype`). A fold into a carrier already declared (a
    register copy's partial merged into copy 0) keeps the carrier's dtype, whatever the partial's: a masked copy's
    partial is f32, and the carrier's later readers read it at its declaration's dtype. A stamped ``Accum`` keeps its
    dtype."""
    if s.dtype is not None:
        ctx.ssa_dtypes[s.name] = s.dtype
        return s
    value_dt = dtype_get(promoted_dtype(s.value, lambda name: _stamped(ctx, name)))
    dt = ctx.ssa_dtypes.get(s.name) or folded_dtype(s.op, value_dt)
    ctx.ssa_dtypes[s.name] = dt
    return s.replace(dtype=dt)


def _stamp_load(s: Load, ctx: _StampCtx) -> Load:
    dt = s.dtype if s.dtype is not None else ctx.buf_dtypes.get(s.input)
    if dt is not None:
        for n in s.names:
            ctx.ssa_dtypes[n] = dt
        if s.dtype is None:
            return s.replace(dtype=dt)
    return s


def _stamped(ctx: _StampCtx, name: str) -> str | None:
    dt = ctx.ssa_dtypes.get(name)
    if dt is None:
        return None if name in ctx.defined else I32.name
    return dt.name


def _stamp_assign(s: Assign, ctx: _StampCtx) -> Assign:
    if s.dtype is not None:
        # A declared dtype is the result type: a width declared on integer algebra and a float declared over integer
        # operands both stay, and ``explicit_conversions`` converts the operation's result once.
        ctx.ssa_dtypes[s.name] = s.dtype
        return s
    # A square or a power of f16 computes at f32, which the squares of a norm need: the rule is the crate's, which the
    # normal form reads too.
    result_dt = dtype_get(assigned_dtype(s.value, lambda name: _stamped(ctx, name)))
    ctx.ssa_dtypes[s.name] = result_dt
    return s.replace(dtype=result_dt) if s.dtype != result_dt else s


def _stamp_write(s: Write, ctx: _StampCtx) -> Write:
    if s.value_dtype is not None:
        return s
    # In a multi-value (vector) Write all values share the same SSA dtype by
    # construction (vectorize_stores widens runs of same-dtype values).
    dt = ctx.ssa_dtypes.get(s.values[0])
    if dt is None:
        return s
    return Write(output=s.output, index=s.index, values=s.values, value_dtype=dt, atomic=s.atomic, swizzle=s.swizzle)


def explicit_conversions(
    body: Body, buf_dtypes: dict[str, DataType], native_f16: frozenset[str], known: dict[str, DataType] | None = None
) -> Body:
    """``body`` typed in full (the module doc). ``buf_dtypes`` holds every buffer's element dtype, f32 where absent;
    ``native_f16`` the operations the target computes at f16; ``known`` types the names the body reads and something
    else defines."""
    body = stamp_types(body, buf_dtypes, known)
    seed = _StampCtx(buf_dtypes=buf_dtypes, ssa_dtypes=dict(known or {}))
    _seed_explicit_dtypes(body, seed)
    states: set[str] = set()
    taken: set[str] = set()
    defined: set[str] = set(known or {})
    for s in body.iter():
        defined.update(s.defines())
        taken.update(s.defines())
        taken.update(s.deps())
        if isinstance(s, Let) and s.dtype is None:
            seed.ssa_dtypes[s.name] = I32  # an index
        if isinstance(s, Accum) or (isinstance(s, Load) and s.carried):
            states.update(s.defines())
    return _Conversions(buf_dtypes, native_f16, seed.ssa_dtypes, states, taken, defined).body(body, {})


def epilogue_conversions(epilogue: Body, params: tuple[str, ...], buf_dtypes: dict[str, DataType], native_f16: frozenset[str]) -> Body:
    """A ``RegStore`` epilogue typed in full. It computes on the f32 elements of the accumulators ``params`` name: a
    load that declares no dtype reads its buffer's element type, widened to f32 by a conversion of its own when that is
    a narrower float, and a select is f32, every branch at another dtype converted ahead of it. Then the epilogue is
    typed as any body (:func:`explicit_conversions`). Typing it again changes nothing."""
    known = dict.fromkeys(params, F32)
    taken = {name for s in epilogue.iter() for name in (*s.defines(), *s.deps())} | set(params)

    def narrow(name: str, dtype: DataType) -> str:
        """A fresh name for the value ``name`` holds at ``dtype`` before it is widened."""
        fresh, index = f"{name}__{dtype.name}", 0
        while fresh in taken:
            index += 1
            fresh = f"{name}__{dtype.name}_{index}"
        taken.add(fresh)
        return fresh

    out: list[Statement] = []
    for s in epilogue:
        if isinstance(s, Load) and s.dtype is None:
            stored = buf_dtypes.get(s.input, F32)
            if stored == F32 or stored.name in INTEGER_NAMES:
                out.append(s.replace(dtype=stored))
                continue
            loaded = [narrow(name, stored) for name in s.names]
            out.append(s.replace(names=tuple(loaded), dtype=stored))
            out.extend(Assign(name, CastExpression(F32.name, Var(held)), F32) for name, held in zip(s.names, loaded, strict=True))
        elif isinstance(s, Select):
            types = {**value_dtypes(stamp_types(Body(out), buf_dtypes, known)), **known}
            branches = []
            for branch in s.branches:
                dtype = types.get(branch.value, I32)
                if dtype != F32:
                    widened = narrow(branch.value, F32)
                    out.append(Assign(widened, CastExpression(F32.name, Var(branch.value)), F32))
                    branch = SelectBranch(widened, branch.select)
                branches.append(branch)
            out.append(s.replace(branches=tuple(branches)))
        else:
            out.append(s)
    return explicit_conversions(Body(out), buf_dtypes, native_f16, known)


@dataclass
class _Conversions:
    buf_dtypes: dict[str, DataType]
    native_f16: frozenset[str]
    #: The dtype of every name defined so far, seeded with the declared ones.
    types: dict[str, DataType]
    #: The names a later statement defines again (an accumulator, a carried state): a conversion of one is never reused.
    states: set[str]
    taken: set[str]
    #: The names some statement of the body defines. One with no declared dtype is f32 (a fragment statement's
    #: scalar); a name the body only reads is an integer: an axis, a symbolic size, a thread coordinate.
    defined: set[str]
    #: The names bound to the literal one.
    ones: set[str] = field(default_factory=set)

    def body(self, body: Body, conversions: dict[tuple[str, str], str]) -> Body:
        """``body`` converted. ``conversions`` are the conversions in scope, ``(source, dtype) -> name``: a scope reads
        the ones of the scopes around it, and its own end with it."""
        conversions = dict(conversions)
        out: list[Statement] = []
        for s in body:
            self.statement(s, conversions, out)
        return Body(out)

    def dtype(self, name: str) -> DataType:
        return self.types.get(name) or (F32 if name in self.defined else I32)

    def fresh(self, base: str, first: str = "") -> str:
        """A name no statement of the body holds: ``base`` and ``first``, then ``base`` and a number."""
        name, index = f"{base}{first}", 0
        while name in self.taken:
            index += 1
            name = f"{base}{'_' if first == '' else ''}{index}"
        self.taken.add(name)
        return name

    def at(self, name: str, dtype: DataType, conversions: dict[tuple[str, str], str], out: list[Statement]) -> str:
        """The name that holds ``name`` at ``dtype``: itself, or the conversion defined ahead of its reader."""
        if self.dtype(name) == dtype:
            return name
        key = (name, dtype.name)
        if key in conversions:
            return conversions[key]
        # A register element is read by its subscript (``_c0[1]``); the conversion's name spells it as an identifier.
        converted = self.fresh(f"{re.sub(r'\W+', '_', name).strip('_')}__{dtype.name}")
        out.append(Assign(converted, CastExpression(dtype.name, Var(name)), dtype))
        self.types[converted] = dtype
        if name not in self.states:
            conversions[key] = converted
        return converted

    def statement(self, s: Statement, conversions: dict[tuple[str, str], str], out: list[Statement]) -> None:
        if isinstance(s, Load):
            dtype = s.dtype or self.buf_dtypes.get(s.input) or F32
            self.types.update((name, dtype) for name in s.names)
            out.append(s if s.dtype is not None else s.replace(dtype=dtype))
        elif isinstance(s, Assign):
            dtype = s.dtype or F32
            out.append(Assign(s.name, self.value(s.name, s.value, dtype, conversions, out), dtype))
            self.types[s.name] = dtype
        elif isinstance(s, Accum):
            dtype = s.dtype or F32
            self.types[s.name] = dtype
            out.append(s.replace(value=self.operand(f"{s.name}__v", s.value, dtype, conversions, out), dtype=dtype))
        elif isinstance(s, Select):
            dtype = dtype_get(dtype_promote("where", [self.dtype(b.value).name for b in s.branches]))
            out.append(s.replace(branches=tuple(SelectBranch(self.at(b.value, dtype, conversions, out), b.select) for b in s.branches)))
            self.types[s.name] = dtype
        elif isinstance(s, Write):
            dtype = self.buf_dtypes.get(s.output) or F32
            if s.value_dtype is not None:
                for v in s.values:
                    self.types.setdefault(v, s.value_dtype)  # a value no shared statement defines: the stamp is its type
            out.append(s.replace(values=tuple(self.at(v, dtype, conversions, out) for v in s.values), value_dtype=dtype))
        else:
            if isinstance(s, (Init, Let)) and s.dtype is not None:
                self.types[s.name] = s.dtype
            if isinstance(s, Let) and s.value == Literal(1, "int"):
                self.ones.add(s.name)
            nested = s.nested()
            out.append(s.with_bodies(tuple(self.body(b, conversions) for b in nested)) if nested else s)
            for inner in nested:
                for stmt in inner.iter():
                    self.forget(stmt.defines(), conversions)
        self.forget(s.defines(), conversions)

    @staticmethod
    def forget(names, conversions: dict[tuple[str, str], str]) -> None:
        """Drop the conversions of ``names``, which a statement just defined: a later read sees the new value."""
        for key in [key for key in conversions if key[0] in names]:
            del conversions[key]

    def operand(self, base: str, node: Expression, dtype: DataType, conversions, out: list[Statement]) -> Expression:
        """``node`` as an operand at ``dtype``: a literal as it stands (it is spelled at its reader's dtype), a name
        converted where it must be, an operation a definition of its own ahead of its reader."""
        if isinstance(node, Literal):
            return node
        if not isinstance(node, Var):
            name = self.fresh(base, "0") if base.endswith("__e") else self.fresh(base)
            own = dtype_get(promoted_dtype(node, lambda n: self.dtype(n).name))
            out.append(Assign(name, self.value(name, node, own, conversions, out), own))
            self.types[name] = own
            node = Var(name)
        return Var(self.at(node.name, dtype, conversions, out))

    def value(self, name: str, value: Expression, result: DataType, conversions, out: list[Statement]) -> Expression:
        """The value of the definition ``name`` at ``result``: one operation over operands at its dtype, or one
        conversion. What it needs ahead of it is appended to ``out``."""
        if isinstance(value, Var):
            return value if self.dtype(value.name) == result else CastExpression(result.name, value)
        op = value.operation
        if op is None:
            if isinstance(value, TernaryExpression):
                arms = [self.operand(f"{name}__e", arm, result, conversions, out) for arm in (value.if_true, value.if_false)]
                return TernaryExpression(value.cond, *arms)
            return value  # a literal, an index, or a cast the body already spells
        if op.name == "bitcast":
            return value  # reads its operand's bits at whatever dtype holds them
        typed, compute = self.operation(name, value, result, conversions, out)
        if op.name in _COMPARISONS:
            # A truth value, declared another dtype: the comparison is a definition of its own, converted once.
            return typed if result == BOOL else CastExpression(result.name, Var(self.define(f"{name}__bool", "", typed, BOOL, out)))
        if compute == result or isinstance(typed, CastExpression):
            return typed
        return CastExpression(result.name, Var(self.define(f"{name}__{compute.name}", "", typed, compute, out)))

    def define(self, base: str, first: str, value: Expression, dtype: DataType, out: list[Statement]) -> str:
        name = self.fresh(base, first)
        out.append(Assign(name, value, dtype))
        self.types[name] = dtype
        return name

    def operation(self, name: str, node: Expression, result: DataType, conversions, out: list[Statement]) -> tuple[Expression, DataType]:
        """``node`` with every operand at the dtype it computes at, and that dtype; its result is declared ``result``.
        A nested operation stays in place where it computes at its reader's dtype (a node of one affine region), and
        is a definition of its own ahead of the reader otherwise."""
        op = node.operation
        if op.name == "subtract" and result == BOOL and isinstance(node.operands[1], Var) and self.dtype(node.operands[1].name) == BOOL:
            one, truth = node.operands
            if one == Literal(1, "int") or (isinstance(one, Var) and one.name in self.ones):
                # One less a truth value, declared a truth value, is its complement: nothing leaves the predicate.
                return node.with_children([Literal(1, "int"), truth]), BOOL
        operands: list[tuple[Expression, DataType | None]] = []  # a literal has no dtype of its own, nor a test
        for position, o in enumerate(node.operands):
            if isinstance(o, Literal):
                operands.append((o, None))
            elif op.name == "where" and position == 0:
                # A choice reads its test as a truth value at whatever dtype holds it, as a ``?:`` reads its condition.
                if not isinstance(o, Var):
                    o = Var(self.define(f"{name}__e", "0", self.value(name, o, BOOL, conversions, out), BOOL, out))
                operands.append((o, None))
            elif isinstance(o, Var):
                operands.append((o, self.dtype(o.name)))
            else:
                own = dtype_get(promoted_dtype(o, lambda n: self.dtype(n).name))
                if o.operation is None or o.operation.name == "bitcast":
                    operands.append((self.operand(f"{name}__e", o, own, conversions, out), own))
                    continue
                typed, compute = self.operation(name, o, own, conversions, out)
                if compute != own and not isinstance(typed, CastExpression):
                    typed = CastExpression(own.name, Var(self.define(f"{name}__e", "0", typed, compute, out)))
                operands.append((typed, own))
        stand_ins = {f"{name}__operand{i}": dtype.name for i, (_, dtype) in enumerate(operands) if dtype is not None}
        shape = node.with_children([o if dtype is None else Var(f"{name}__operand{i}") for i, (o, dtype) in enumerate(operands)])
        promoted = promoted_dtype(shape, stand_ins.get)
        named = list(stand_ins.values())
        if result == F16 and op.decodes is not None and named == [op.decodes] and isinstance(operands[0][0], Var):
            # Every fp8 value is an f16 value: the decode converts straight to it, not through f32 and back.
            return CastExpression(result.name, operands[0][0]), result
        if op.name == "from_f4e2m1":
            # Every e2m1 value is a value of each float type: the code stays an integer, its value comes at ``result``.
            return node.with_children([operands[0][0]]), result
        compute = dtype_get(self._compute(op.name, shape, named, promoted, result.name))
        if op.name in _IDENTITIES and isinstance(operands[0][0], Var):
            # The operation is its operand's conversion: to the dtype it computes at, then to the result's.
            source = operands[0][0]
            if compute != result:
                source = Var(self.at(source.name, compute, conversions, out))
            return self.value(name, source, result, conversions, out), result
        final: list[Expression] = []
        for o, dtype in operands:
            if dtype is None or (dtype == compute and not isinstance(o, CastExpression)):
                final.append(o)
                continue
            if not isinstance(o, Var):
                o = Var(self.define(f"{name}__e", "0", o, dtype, out))
            final.append(Var(self.at(o.name, compute, conversions, out)))
        return node.with_children(final), compute

    def _compute(self, op: str, node: Expression, named: list[str], promoted: str, result: str) -> str:
        """The dtype ``node`` computes at, its result declared ``result``."""
        literals = [o for o in node.operands if isinstance(o, Literal)]
        whole = all(d in _WHOLE for d in named)
        if whole and promoted in _WHOLE:
            # Integer algebra (integer literals alone included) declared a wider integer computes at that width
            # (``i32 v = -x`` of a byte does not wrap); declared a narrower one or a float, at its
            # operands' promotion, as torch does, and the result converts once: ``(float)(a + b)``, never
            # ``(float)a + (float)b``. The crate's ``computes`` says the same.
            wider = result in INTEGER_NAMES and dtype_get(result).nbytes >= dtype_get(promoted).nbytes
            return result if wider else promoted
        if whole and named:
            if op in _INTEGER_OPERATORS and all(o.dtype != "float" for o in literals):
                return dtype_promote("add", named)
            return "f32"
        # A literal is spelled at the dtype the named operands promote to, so it never keeps an operation from its
        # native form. Mixed dtypes (an explicit demotion) compute in f32 and convert once, which keeps more
        # precision than converting each operand to f16 first.
        native = result in ("f16", "f16x2") and op in self.native_f16
        if native and all(d == result for d in named) and (not literals or promoted == result):
            return result
        return "f32"
