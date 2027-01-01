"""Mechanical Loop IR reduction lifting.

A reduce ``Loop`` already states its fold algebra in its ``Accum`` members. Lift it directly:
recursively replace nested reductions in place, remove the ``Accum`` statements from the step,
and store their operations as the fold's componentwise monoid. The one shape formation reads is
the SEMIRING step (:func:`_factor_products`): its product arguments become operand edges — a slab,
a cone over the step, or the raw slab of a storage decode with the invariant factors hoisted to an
epilogue — so the bilinear reading is canonical by construction. There is no round-trip gate.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial, reduce
from itertools import count
from math import prod
from typing import NamedTuple

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import BF16, F16, F32
from emmy.compiler.ir.address import digits_of
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import (
    BinaryExpression,
    Expression,
    IntegerPolyhedron,
    Literal,
    SimplifyCtx,
    Var,
    affine_form,
    apply,
)
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import (
    copies_read_through,
    fed,
    in_step,
    loops_apart,
    next_step,
    over_shared_loops,
    recurrence,
    recurrences,
    seeded,
    seeds_stored,
    storing_nests,
)
from emmy.compiler.ir.pure import Lambda
from emmy.compiler.ir.pure.fold import EXTENTS, Fold, binding_extents
from emmy.compiler.ir.schedule.packing import PACKED_UNIT
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Init,
    Let,
    Load,
    Loop,
    NotTold,
    Recur,
    Select,
    SelectBranch,
    Statement,
    Subroutine,
    Write,
    optimize_body,
    read_where_used,
    state_step,
    steps_written_out,
    written_out,
)
from emmy.compiler.ir.tile import Placement, TileOp, extract_output_specs
from emmy.compiler.ir.tile.ir import guarded_store, loaded_buffers
from emmy.compiler.pipeline.passes.tile._free_axes import one_loop_a_fold, product_sides, stores_beside_folds
from emmy.compiler.structural import digest


def _stamp_axes(loop: Loop) -> Loop:
    """Attach each accumulator to the reduce axis that contains it."""
    body = tuple(
        _stamp_axes(stmt)
        if isinstance(stmt, Loop)
        else stmt.replace(axes=(loop.axis.name,))
        if isinstance(stmt, Accum) and not stmt.axes
        else stmt
        for stmt in loop.body
    )
    return loop.replace(body=Body(body))


@dataclass
class _Level:
    """One statement level under construction: the axes in scope and what the level has produced
    so far — its statements, and by name the terms it exposes. A term formed at or below this level
    closes over these (:func:`_supply`); what a reader took is remembered so the level can drop a
    statement or a sibling whose one remaining position is under that reader."""

    axes: tuple
    stmts: list = field(default_factory=list)
    exposed: dict = field(default_factory=dict)
    consumed: set = field(default_factory=set)
    drained: set = field(default_factory=set)
    _read: tuple = ()

    def body(self) -> tuple[Body, dict[str, int]]:
        """The statements as one body, and the place of each name they define among the names. Every term formed at or
        below the level asks for them, so they are read again only where a statement came or went: ``stmts`` is added
        to at its end or given anew."""
        if not self._read or self._read[0] is not self.stmts or self._read[1] != len(self.stmts):
            names = dict.fromkeys(name for stmt in self.stmts for name in stmt.defines())
            self._read = self.stmts, len(self.stmts), Body(tuple(self.stmts)), {name: place for place, name in enumerate(names)}
        return self._read[2:]


def _supply(names: set[str], levels: tuple[_Level, ...]) -> tuple[Fold, ...]:
    """The operands that close a term over the VALUES it reads from its levels, innermost first.

    A statement a term reads arrives as an operand — a bare load as a slab, a scalar chain as a
    zero-axis cone over that level's statements, itself closed the same way — and a sibling term's
    state as that sibling, the same object, so sharing keeps it one value.
    """
    extra: list[Fold] = []
    pending = set(names) - EXTENTS.get()
    for depth in range(len(levels) - 1, -1, -1):
        level = levels[depth]
        # In the order the level gives them, so the term follows no name.
        body, places = level.body()
        chain = sorted(pending & places.keys(), key=places.__getitem__)
        siblings = [name for name in level.exposed if name in pending]
        pending -= set(chain) | set(siblings)
        if chain:
            cone = body.backward_cone(tuple(chain))
            level.consumed.update(id(stmt) for stmt in cone.members)
            values = set(cone.external_reads) - {axis.name for axis in level.axes} - EXTENTS.get()
            # A load whose place is a value of an outer level is no slab: the value is no coordinate, and arrives as an
            # operand like any other.
            if len(cone.members) == 1 and isinstance(cone.members[0], Load) and not values:
                extra.append(Fold.slab(cone.members[0]))
            else:
                operands, lift = _close(
                    (), _supply(values, levels[: depth + 1]), Body(cone.members), tuple(chain), level.axes, levels[: depth + 1]
                )
                extra.append(Fold(operands=operands, lift=lift))
        for name in siblings:
            term = level.exposed[name]
            level.drained.add(id(term))
            if all(term is not edge for edge in extra):
                extra.append(term)
        if not pending:
            break
    if pending:
        raise ValueError(f"a term reads {sorted(pending)}, which no enclosing level defines")
    return tuple(extra)


def _close(lead: tuple, operands: tuple, body, results: tuple, scope: tuple, levels: tuple) -> tuple[tuple, Lambda]:
    """Form a lift CLOSED over its levels — ``(operands, lift)``.

    ``Lambda.closing`` binds the operand results positionally and leaves whatever else the body
    reads as trailing params. A VALUE among those arrives as one more operand (:func:`_supply`);
    what remains free are coordinates, which a term reads without binding — only the binder can
    tell the two apart, by ``scope``.
    """
    bound = tuple(name for edge in operands for name in edge.exposes)
    lift = Lambda.closing((*lead, *bound), body, results)
    values = set(lift.params[len(lead) + len(bound) :]) - {axis.name for axis in scope} - EXTENTS.get()
    if values:
        operands = (*operands, *_supply(values, levels))
        bound = tuple(name for edge in operands for name in edge.exposes)
        lift = Lambda.closing((*lead, *bound), body, results)
    return operands, lift


def product_spine(
    value: Expression, defs: dict, *, divide: bool = False, rounded: bool = False
) -> tuple[tuple[Expression, ...], tuple[Expression, ...], tuple[Statement, ...]]:
    """Flatten the ``⊗`` spine of ``value`` into ``(leaves, divisors, followed)`` — the spine recognized by the
    ``semiring_product`` TRAIT, never an op-name list, through the definitions in ``defs`` a name on the spine
    stands for (``followed``: the statements the spine runs through, which a caller checks nothing else reads). A
    leaf is an operand that is no product: a name, a literal or another operation. ``divide`` additionally admits a
    division on the numerator side: ``(Σ x)/c`` equals ``Σ (x/c)`` for a fold-invariant ``c``, but nothing licenses
    moving a fold into a denominator, so the divisor is a leaf and only the numerator continues the spine. ``rounded``
    follows a product through the float types it is rounded to on the way, which drops those roundings. A value with no
    product above it is the one-leaf product."""
    leaves: list[Expression] = []
    divisors: list[Expression] = []
    followed: list[Statement] = []

    def walk(current: Expression) -> None:
        op = current.operation
        if (
            isinstance(current, Var)
            and isinstance(stmt := defs.get(current.name), Assign)
            and (stmt.dtype is None or rounded and stmt.dtype in (F16, BF16, F32))
        ):
            inner = stmt.value.operation
            if rounded and isinstance(stmt.value, Var):
                followed.append(stmt)
                walk(stmt.value)
                return
            if inner is not None and (inner.semiring_product or (divide and inner.name == "divide")) and len(stmt.value.operands) == 2:
                followed.append(stmt)
                walk(stmt.value)
                return
        if op is not None and op.semiring_product and len(current.operands) == 2:
            for operand in current.operands:
                walk(operand)
            return
        if divide and op is not None and op.name == "divide" and len(current.operands) == 2:
            divisors.append(current.operands[1])
            leaves.append(current.operands[1])
            walk(current.operands[0])
            return
        leaves.append(current)

    walk(value)
    return tuple(leaves), tuple(divisors), tuple(followed)


@dataclass
class _Hoist:
    """Fold-invariant factors commuted off one product argument — ``Σ_k a·(s·w) = s·Σ_k a·w`` —
    the terms and statements that define them, and the factors in spine order, each with whether it
    divides."""

    terms: tuple = ()
    stmts: tuple = ()
    factors: tuple = ()


def _unpacks(stmt) -> bool:
    """Whether ``stmt`` decodes one code of a packed byte."""
    return isinstance(stmt, Assign) and stmt.value.operation is not None and stmt.value.operation.name == "from_f4e2m1"


def _decode_split(
    arg: str, plain: Body, defs: dict, exposed: dict, k_name: str, packed_dtype=None
) -> tuple[Fold | tuple[Statement, ...], _Hoist] | None:
    """A product argument that is a STORAGE DECODE times fold-invariant factors, split into ``(what the fold reads, its
    hoist)`` — or ``None`` for any other cone, which stays whole.

    The invariant factors commute out onto the accumulator: the same reassociation category as split-K. Only a decode
    licenses it, so an ordinary floating-point factor chain is never reassociated here. Two decodes split:

    - The cast of one raw slab. The slab's storage dtype absorbs it (every consumer converts a bits-carrier element by
      dtype, the mma fragment loaders included), so the fold reads the slab.
    - A packed 4-bit code times its block's decoded scale. The fold reads their product in :data:`PACKED_UNIT`, which f16
      holds exactly, computed by the statements returned; the unit goes behind the sum with the other factors. The kernel
      rounds the scale on the way, to the format's f16 and to the operand's type, and those roundings are dropped: the
      fold is exact for the stored numbers, not for the kernel as written. ``packed_dtype`` is the operand's type, the
      argument's own where it is ``None``."""
    stmt = defs.get(arg)
    if not isinstance(stmt, Assign):
        return None
    cone = plain.backward_cone((arg,)).members
    packed = any(_unpacks(member) for member in cone)
    leaves, divisors, followed = product_spine(stmt.value, defs, divide=True, rounded=packed)

    def varies(leaf: Expression) -> bool:
        for name in leaf.free_vars():
            if name in exposed:
                if k_name in exposed[name].free_axes:
                    return True
            elif name in defs:
                reads = plain.backward_cone((name,)).external_reads
                if k_name in reads or any(k_name in exposed[read].free_axes for read in reads if read in exposed):
                    return True
        return False

    def decoded(leaf: Expression) -> Fold | None:
        """The raw slab ``leaf`` is the storage cast of."""
        # The leaf is the argument's own value when the argument is a bare decode, else a name the step defines (the
        # normal form names every operation node).
        named = defs.get(leaf.name) if isinstance(leaf, Var) else None
        decode = named.value if isinstance(named, Assign) else leaf
        code = decode.operands[0] if decode.operation is not None and len(decode.operands) == 1 else None
        if decode.operation is None or decode.operation.decodes is None or not isinstance(code, Var) or code.name not in exposed:
            return None
        slab = exposed[code.name].as_slab()
        if slab is None or (slab.load.dtype is not None and slab.load.dtype.name != decode.operation.decodes):
            return None
        return exposed[code.name]

    if packed:
        codes = [leaf for leaf in leaves if isinstance(leaf, Var) and _unpacks(defs.get(leaf.name))]
        scales = [leaf for leaf in leaves if decoded(leaf) is not None]
        kept = [*codes, *scales]
        if len(codes) != 1 or len(scales) > 1 or all(isinstance(leaf, Literal) for leaf in leaves if leaf not in kept):
            return None
    else:
        kept = [leaf for leaf in leaves if varies(leaf)]
        if len(kept) != 1 or (raw := decoded(kept[0])) is None:
            return None
    if any(leaf in divisors if leaf in kept else varies(leaf) for leaf in leaves):
        return None
    inner = [member for leaf in kept if isinstance(leaf, Var) for member in plain.backward_cone((leaf.name,)).members]
    seen = {id(stmt), *(id(member) for member in (*followed, *inner))}
    stmts: list[Statement] = []
    terms: list[Fold] = []
    for leaf in leaves:
        if leaf in kept:
            continue
        for name in leaf.free_vars():
            if name in exposed:
                terms.append(exposed[name])
            elif name in defs:
                stmts.extend(member for member in plain.backward_cone((name,)).members if id(member) not in seen)
                seen.update(id(member) for member in stmts)
    if any(id(member) not in seen for member in cone):
        return None
    terms.extend(
        exposed[name] for member in stmts for name in member.deps() if name in exposed and all(exposed[name] is not t for t in terms)
    )
    factors = tuple((leaf, leaf in divisors) for leaf in leaves if leaf not in kept)
    if not packed:
        return raw, _Hoist(tuple(dict.fromkeys(terms)), tuple(stmts), factors)
    dtype = packed_dtype or stmt.dtype
    read = [member.replace(dtype=dtype) if _unpacks(member) else member for member in dict.fromkeys(inner)]
    (code,) = codes
    if scales:
        unit = Assign(f"{arg}__unit", apply("multiply", scales[0], PACKED_UNIT), dtype=dtype)
        read += [unit, Assign(arg, apply("multiply", code, unit.name), dtype=dtype)]
        factors = (*factors, (Literal(1 / PACKED_UNIT, "float"), False))
    else:
        read.append(Assign(arg, code, dtype=dtype))
    return tuple(read), _Hoist(tuple(dict.fromkeys(terms)), tuple(stmts), factors)


def _accums_sum_names(body: Body) -> Body:
    """``body`` with every accumulation summing a name. An ``Accum`` may sum an expression, and the lift's step reads the
    summed value by name: a literal takes a definition of its own ahead of the accumulation, and so does each operation
    of a summed expression, so a product the step sums is over names (:func:`_operand_names`)."""
    taken = set(body.ssa_uses) | body.defined
    out: list[Statement] = []

    def named(value: Expression, state: str) -> Var:
        if value.operation is not None:
            value = apply(value.operation.name, *(each if each.operation is None else named(each, state) for each in value.operands))
        name = next(f"{state}__e{index}" for index in count() if f"{state}__e{index}" not in taken)
        taken.add(name)
        out.append(Assign(name, value))
        return Var(name)

    for stmt in body:
        if isinstance(stmt, Accum) and not isinstance(stmt.value, Var):
            stmt = stmt.replace(value=named(stmt.value, stmt.name))
        out.append(stmt)
    return Body(tuple(out))


def _operand_names(product: Assign) -> tuple[str, ...]:
    """The names a product's operands read: every operand of a lifted step's product is a name (the normal form's one
    operation per definition)."""
    return tuple(operand.name for operand in product.value.operands if isinstance(operand, Var))


def _factor_products(
    plain: Body, values: tuple, ops: tuple, terms: tuple, scope: tuple, levels: tuple, axes: tuple, *, hoist: bool
) -> tuple:
    """Factor a SEMIRING step into ``(operand edges, products)`` — the bilinear form by construction.

    The step is a semiring step when every accumulated value is one product ``⊗`` of two distinct
    names, all products share the ⊗, and ⊗ distributes over the one commutative-monoid ⊕ the
    accumulators fold through. Each product argument the step computes (the storage decode ``w_bits ×
    scale``, the normalized ``x × rsqrt``) is then a cone over the step, hoisted into a zero-axis
    term closed like any other (:func:`_close`); arguments whose cones overlap share one term
    exposing both; a slab or a nested reduce an argument names outright rides as that edge. The
    products are all that remains of the step. Any other step — a non-semiring ⊕, a square
    ``x × x``, a member no product reads — is returned as it came. With ``hoist``, an argument that
    is a storage decode times invariant factors is split (:func:`_decode_split`) and the factors
    are returned per accumulator, for the epilogue :func:`_hoisted` wraps around the fold.

    The pair is ORIENTED here, where the enclosing axis order is known: a product argument shared
    by every channel leads (the fused sibling edge's one A), else the argument carrying the earlier
    output axis does, so ``operands[0]`` is A by construction and placement reads M/N off it."""
    unfactored = (terms, plain, {})
    plus = ops[0]
    if len(set(ops)) != 1 or not (plus.associative and plus.commutative and plus.has_identity):
        return unfactored
    defs = plain.definitions
    products = [defs.get(value) for value in values]
    if any(not isinstance(product, Assign) or len(set(_operand_names(product))) != 2 for product in products):
        return unfactored
    operation = products[0].value.operation
    if any(product.value.operation != operation or not product.value.operation.distributes_over(plus) for product in products):
        return unfactored
    product_ids = {id(product) for product in products}
    exposed = {name: term for term in terms for name in term.exposes}
    computed = tuple(dict.fromkeys(arg for product in products for arg in _operand_names(product) if arg in defs))
    if any(id(defs[arg]) in product_ids for arg in computed):
        return unfactored
    cones = {arg: plain.backward_cone((arg,)) for arg in computed}
    covered = product_ids | {id(member) for cone in cones.values() for member in cone.members}
    if any(id(stmt) not in covered for stmt in plain):
        return unfactored
    edge_of: dict[str, Fold] = {}
    hoists: dict[str, _Hoist] = {}
    k_name = scope[-1].name
    # Two packed operands hold in f16 whatever the model computes in (:data:`PACKED_UNIT`), so a card that multiplies no
    # bf16 has a tile for them; beside another operand one keeps that operand's type.
    unpacking = {arg for arg, cone in cones.items() if any(_unpacks(member) for member in cone.members)}
    packed_dtype = F16 if all(unpacking.issuperset(_operand_names(product)) for product in products) else None
    anew: dict[str, tuple[Statement, ...]] = {}
    for arg in computed if hoist else ():
        split = _decode_split(arg, plain, defs, exposed, k_name, packed_dtype)
        if split is not None:
            kept, hoists[arg] = split
            if isinstance(kept, Fold):
                edge_of[arg] = kept
            else:
                anew[arg] = kept
    if anew:
        gone = {id(member) for arg in anew for member in cones[arg].members}
        gone -= {id(member) for arg, cone in cones.items() if arg not in anew for member in cone.members}
        fresh = dict.fromkeys(stmt for stmts in anew.values() for stmt in stmts)
        plain = Body((*fresh, *(stmt for stmt in plain if id(stmt) not in gone and stmt not in fresh)))
        cones = {arg: plain.backward_cone((arg,)) for arg in computed}
    # A split argument's product reads the raw slab in its place.
    raw_names = {arg: edge.exposes[0] for arg, edge in edge_of.items()}
    products = [product.replace(value=product.value.rename(raw_names)) for product in products]
    # Overlapping cones are one term exposing every root they share members with.
    groups: list[list[str]] = []
    for arg in (arg for arg in computed if arg not in edge_of):
        members = {id(member) for member in cones[arg].members}
        touching = [group for group in groups if any(members & {id(member) for member in cones[other].members} for other in group)]
        if touching:
            touching[0].append(arg)
            for group in touching[1:]:
                touching[0].extend(group)
                groups.remove(group)
        else:
            groups.append([arg])
    consumed: set[int] = set()
    arguments = tuple(dict.fromkeys(arg for product in products for arg in _operand_names(product)))
    for group in groups:
        cone = plain.backward_cone(tuple(group))
        reads = tuple(term for term in terms if any(name in cone.external_reads for name in term.exposes))
        consumed.update(id(term) for term in reads)
        # A product argument this cone READS (``x`` beside ``x · scale``) rides the cone as a
        # pass-through result: the two arguments are ONE multi-result edge, not a term and a cone
        # over it competing for the shared A slot.
        passed = tuple(arg for arg in arguments if arg in exposed and arg not in edge_of and any(arg in term.exposes for term in reads))
        results = tuple(arg for arg in arguments if arg in group or arg in passed)  # as the products read them
        operands, lift = _close((), reads, Body(cone.members), results, scope, levels)
        edge_of.update((arg, Fold(operands=operands, lift=lift)) for arg in results)
    pairs = [
        tuple(edge_of.get(arg) or exposed.get(arg) for arg in _operand_names(product)) for product in products
    ]  # raw names are exposed
    # Argument edges that are one value (two loads of one slab, two spellings of one cone) are ONE edge:
    # the first survives and the later products read its names, so the channels share A outright.
    # The two are compared as terms with every name fixed (``Fold.same_of``); a refusal keeps them apart.
    survivors: list[Fold] = []
    renames: dict[str, str] = {}
    table = {axis.name: axis for axis in (*axes, *(axis for level in levels for axis in level.axes)) if hasattr(axis, "extent")}

    def unified(edge):
        if edge is None:
            return None
        keep = edge.same_of(survivors, table)
        if keep is None:
            survivors.append(edge)
            return edge
        if keep is not edge:
            renames.update(zip(edge.exposes, keep.exposes, strict=True))
            consumed.add(id(edge))
        return keep

    pairs = [tuple(unified(edge) for edge in pair) for pair in pairs]
    if renames:
        products = [product.replace(value=product.value.rename(renames)) for product in products]
    ordered = _orient(pairs, tuple(axis.name for axis in axes))
    split_names = {raw: arg for arg, raw in raw_names.items()}
    consumed.update(id(term) for hoist in hoists.values() for term in hoist.terms)  # a factor's slab rides the epilogue
    consumed -= {id(edge) for edge in ordered}
    leftover = tuple(term for term in terms if id(term) not in consumed and all(term is not edge for edge in ordered))
    per_state = {
        index: tuple(hoists[arg] for name in _operand_names(product) if (arg := split_names.get(name, name)) in hoists)
        for index, product in enumerate(products)
    }
    hoisted = {index: hoist for index, hoist in per_state.items() if any(h.factors for h in hoist)}  # a bare decode has no epilogue
    return (*ordered, *leftover), Body(tuple(products)), hoisted


def _hoisted(fold: Fold, names: tuple[str, ...], hoists: dict, axes: tuple, levels: tuple) -> Fold:
    """The epilogue projection that applies the hoisted factors to the fold's states, under the
    original state names: the fold reduces into ``<state>__sum``, the projection multiplies (or
    divides) that by each factor in spine order and exposes the result as ``<state>``."""
    inner = {name: f"{name}__sum" for index, name in enumerate(names) if index in hoists}
    fold = fold.replace(base=fold.base.rename(inner))
    terms: list[Fold] = [fold]
    epilogue: list[Statement] = []
    for index, name in enumerate(names):
        current = inner.get(name, name)
        factors = [factor for hoist in hoists.get(index, ()) for factor in hoist.factors]
        units = [leaf.value for leaf, divide in factors if isinstance(leaf, Literal) and not divide]
        if len(units) > 1:  # the units of two packed operands are one constant
            factors = [
                *((leaf, divide) for leaf, divide in factors if divide or not isinstance(leaf, Literal)),
                (Literal(prod(units), "float"), False),
            ]
        for hoist in hoists.get(index, ()):
            terms.extend(term for term in hoist.terms if all(term is not held for held in terms))
            epilogue.extend(stmt for stmt in hoist.stmts if all(stmt is not held for held in epilogue))
        for position, (leaf, divide) in enumerate(factors):
            result = name if position == len(factors) - 1 else f"{name}__by{position}"
            epilogue.append(Assign(result, apply("divide" if divide else "multiply", current, leaf)))
            current = result
    operands, lift = _close((), tuple(terms), Body(tuple(epilogue)), names, axes, levels)
    return Fold(operands=operands, lift=lift)


def _orient(pairs: list[tuple], axes: tuple[str, ...]) -> tuple[Fold, ...]:
    """The unique edges the products read, A first: the edge every channel shares, else — for one
    channel — the edge whose earliest own output axis comes earlier in ``axes``, which stand as the output is
    stored (:func:`_storage_order`). Where one edge owns no output axis, or an argument no edge here supplies (an
    enclosing value ``_close`` binds later), the order as read stays."""
    edges: list[Fold] = []
    for pair in pairs:
        edges.extend(edge for edge in pair if edge is not None and all(edge is not seen for seen in edges))
    if any(edge is None for pair in pairs for edge in pair):
        return tuple(edges)
    if len(pairs) > 1:
        shared = [edge for edge in edges if all(any(edge is member for member in pair) for pair in pairs)]
        lead = shared[0] if len(shared) == 1 else None
    else:
        left, right = pairs[0]
        left_only, right_only = left.free_axes - right.free_axes, right.free_axes - left.free_axes
        lead = None
        if left_only and right_only:
            position = {name: index for index, name in enumerate(axes)}
            earliest = [min(position.get(name, len(axes)) for name in own) for own in (left_only, right_only)]
            lead = left if earliest[0] <= earliest[1] else right
    return tuple(edges) if lead is None else (lead, *(edge for edge in edges if edge is not lead))


def lift_body(body, axes: tuple = (), levels: tuple = ()) -> tuple[tuple, Body]:
    """Lift one statement tree into ``(operand terms, statements)`` — SEPARATED, bottom up.

    A reduction becomes an operand EDGE of the level it sat in; it is never substituted into the
    statement sequence where its ``Loop`` stood. So no mixed stmt/term stream exists at any point
    and none crosses a function boundary: a ``Body`` holds statements because that is all it was
    ever given, rather than because a later boundary sorted a sequence that should not have been
    built. Separation IS the construction, and so is closure: a term takes what it reads from its
    levels as operands when it is FORMED (:func:`_close`), so the level lowers its operands first
    and its statements after, with nothing left to order by dependency.

    An output SWEEP lifts to terms evaluated over the sweep coordinate: a reduce under it —
    attention's ``Σ_k P·V`` per output column — joins the enclosing level's operands, its slabs
    reading the sweep axis, and the sweep's own per-cell projection joins beside it as a
    zero-axis term evaluated over that axis. The sweep keeps its stores alone; the boundary extracts
    them as sweep specs, and ``Fold.lower`` opens the sweep loop around exactly the terms evaluated
    over it.

    ``axes`` names the iteration variables the ENCLOSING loops bind, threaded down from
    :func:`_peel`; ``levels`` are the enclosing levels under construction, the providers a term
    formed here may close over. A term cannot tell an axis from a value — both are a bare ``Var``
    — but the binder can, because it bound them; so the classification arrives from above rather
    than being inferred by walking a lowered body for names that look axis-shaped.
    """
    level = _Level(axes)
    inner_levels = (*levels, level)
    edges: list = []
    for stmt in _accums_sum_names(Body.coerce(body)):
        if isinstance(stmt, Loop) and stmt.is_reduce:
            fold, trailing = scan_from_loop(stmt, axes, inner_levels)
            seeds = set(fold.exposes)  # the accumulators, or the epilogue's names for them once hoisted factors wrap the fold
            level.stmts = [m for m in level.stmts if not (isinstance(m, Init) and m.name in seeds)]
            edges.append(fold)
            level.exposed.update((name, fold) for name in fold.exposes)
            level.stmts.extend(trailing)
            continue
        if isinstance(stmt, Loop):
            # An OUTPUT SWEEP. Its reductions are terms of this level (hoisted just above); its
            # per-cell projection — the pure statements its stores read — is one more, a zero-axis
            # term evaluated over the sweep coordinate it declares, closed over the level like any
            # other. The loop keeps only its stores, which the boundary extracts as sweep specs.
            inner, cell = lift_body(stmt.body, (*axes, stmt.axis), inner_levels)
            edges.extend(inner)
            level.exposed.update((name, fold) for fold in inner for name in fold.exposes)
            writes = tuple(member for member in cell if isinstance(member, Write))
            # A NESTED output sweep is a statement of this cell, not projection material: its own
            # recursion already reduced it to its stores, so it stays in the retained cell — at
            # its source position among the writes — while the projection term is formed from the
            # pure members alone.
            stores = {id(member) for member in cell if isinstance(member, (Write, Loop)) or guarded_store(member) is not None}
            pure = Body(tuple(member for member in cell if id(member) not in stores))
            defined = {name for member in pure for name in member.defines()}
            retained = Body(tuple(member for member in cell if id(member) in stores))
            results = tuple(dict.fromkeys(value for write in writes for value in write.values if value in defined))
            # A store's coordinates and guard read values of the cell too (a scatter's row): the term exposes them.
            guards = tuple(member.cond for member in cell if guarded_store(member) is not None)
            read = {
                name for expression in (*(index for write in writes for index in write.index), *guards) for name in expression.free_vars()
            }
            read = (retained.ssa_uses | read) - set(results)
            results += tuple(dict.fromkeys(name for member in pure for name in member.defines() if name in read))
            if results:
                operands, lift = _close((), (), pure, results, (*axes, stmt.axis), inner_levels)
                term = Fold(operands=operands, lift=lift)
                edges.append(term)
                level.exposed.update((name, term) for name in term.exposes)
            level.stmts.append(stmt.replace(body=retained))
            continue
        nested = stmt.nested()
        if nested:
            lifted = tuple(lift_body(child, axes, inner_levels) for child in nested)
            if any(inner for inner, _ in lifted):
                # A reduce under a conditional is not a value the level can evaluate outright.
                # Leave it intact and let the raw-loop check report it.
                level.stmts.append(stmt)
                continue
            stmt = stmt.with_bodies(tuple(cell for _, cell in lifted))
        level.stmts.append(stmt)
    stmts = Body(tuple(level.stmts))
    rest = tuple(stmt for stmt in stmts if id(stmt) not in level.consumed)
    reads = {name for stmt in rest for name in Body((stmt,)).ssa_uses}
    keep = {id(stmt) for stmt in rest} | {id(stmt) for stmt in stmts.backward_cone(tuple(reads)).members}
    kept = tuple(stmt for stmt in stmts if id(stmt) in keep)
    # A statement or a sibling that moved under a reader stays at the level only while the level's
    # own KEPT statements still read it — a consumed statement the level keeps for another reader
    # reads its providers here too; otherwise its one position is under that reader.
    reads = {name for stmt in kept for name in Body((stmt,)).ssa_uses}
    remaining = tuple(edge for edge in edges if id(edge) not in level.drained or reads & set(edge.exposes))
    return remaining, Body(kept)


def fold_from_loop(loop: Loop) -> Fold:
    """Lift one PURE reduction from its explicit ``Accum`` statements."""
    fold, trailing = scan_from_loop(loop)
    if trailing:
        raise ValueError(f"reduce loop {loop.axis.name!r} carries per-step stores — a scan, not a pure reduction")
    return fold


def scan_from_loop(loop: Loop, axes: tuple = (), levels: tuple = ()) -> tuple[Fold, tuple[Write, ...]]:
    """Lift one reduction from its explicit ``Accum`` statements. A per-step ``Write`` makes it a
    SCAN: the store observes the carried state, so the fold gains an observer — a pure per-step
    tap binding fresh ``<state>__obs`` names — and each store returns rewritten to read the
    observed name. The rewritten stores ride the stream position after the node (the observed
    names are the fold's extra ``defines``), where boundary extraction claims them as ordinary
    ``OutputSpec``\\ s and reconstitution splices them back into the loop."""
    loop = _stamp_axes(loop)
    scope = (*axes, loop.axis)
    edges, body = lift_body(loop.body, scope, levels)
    accums = tuple(stmt for stmt in body if isinstance(stmt, Accum))
    if not accums:
        raise ValueError(f"reduce loop {loop.axis.name!r} has no Accum")
    if any(stmt.base is not None or stmt.dtype is not None for stmt in accums):
        raise ValueError(f"reduce loop {loop.axis.name!r} is not in canonical Loop IR")
    writes = tuple(stmt for stmt in body if isinstance(stmt, Write))
    write_ids = {id(stmt) for stmt in writes}
    names = tuple(stmt.name for stmt in accums)
    # Already separated by :func:`lift_body` — ``edges`` are the step's nested reductions, ``plain``
    # its statements. ``Fold.lower`` places each edge ahead of its reader, so the split preserves
    # evaluation order without the step ever having been a mixed sequence. A statement computing a
    # STORED value from the carried state — the rounding a narrowing store spells — observes the state
    # as the store does; it belongs to the observer below, not to the step.
    step = tuple(stmt for stmt in body if not isinstance(stmt, Accum) and id(stmt) not in write_ids)
    values = tuple(stmt.value.name for stmt in accums)  # one definition per node: every Accum sums a name
    observed, step = _observers(step, tuple(dict.fromkeys(value for stmt in writes for value in stmt.values)), names, loop.axis.name)
    # Every ``Load`` in the step becomes a SLAB — a term declaring the coordinates it indexes —
    # and a semiring step's product ARGUMENTS become operand edges too (:func:`_factor_products`):
    # a chain the step computes ahead of a product is a zero-axis cone. That is what makes a
    # semiring fold canonical BY CONSTRUCTION: the lift body is the products alone, so the bilinear
    # reading is a reading of the stored term and no later pass rewrites the tree into that form.
    # A load over COORDINATES is a slab; a data-dependent GATHER — an index reading a value the step
    # computes (a row picked by a loaded index) — is a statement of its cone: the value
    # it reads is not an axis, and a slab would declare it as one. A LOAD defines such a value too:
    # a code read from gmem indexes the next table read, and reading only the arithmetic
    # here left that index declared as a coordinate the kernel could hand no extent.
    slabs, plain = _slabs(step, _values_in_scope(levels))
    ops = tuple(stmt.op for stmt in accums)
    edges, plain, hoists = _factor_products(plain, values, ops, (*edges, *slabs), scope, levels, axes, hoist=not writes)
    # FORM the lift closed: a value the step reads from an enclosing level arrives as an operand;
    # the coordinates it reads outright (a mask's ``Select``) stay free — at the construction
    # site, which is the one that knows it is turning a Loop into a term.
    edges, lift = _close((loop.axis.name,), edges, plain, values, axes, levels)
    if not all(op.has_identity for op in ops):
        raise ValueError(f"reduce loop {loop.axis.name!r}: an Accum op without an identity is not a monoid ⊕")
    init, combine = tuple(op.identity for op in ops), Lambda.componentwise(ops, names)
    if not writes:
        fold = Fold(operands=edges, lift=lift, init=init, base=combine, range=loop.range)
        return (_hoisted(fold, names, hoists, axes, levels) if hoists else fold), ()
    stored = tuple(dict.fromkeys(value for stmt in writes for value in stmt.values))
    observe = Lambda(
        params=(loop.axis.name, *names),
        body=Body((*observed, *(Assign(f"{value}__obs", Var(value)) for value in stored))),
        results=tuple(f"{value}__obs" for value in stored),
    )
    fold = Fold(operands=edges, lift=lift, init=init, base=combine, observe=observe, range=loop.range)
    renamed = tuple(stmt.replace(values=tuple(f"{value}__obs" for value in stmt.values)) for stmt in writes)
    return fold, renamed


def _observers(step: tuple, stored: tuple[str, ...], names: tuple[str, ...], axis: str) -> tuple[tuple[Statement, ...], tuple]:
    """Split the step of a scan into the statements that compute its STORED values from the carried
    state — a per-step tap reading only the state, the axis and its own definitions, in step order —
    and the rest. A stored value that is the state itself needs no statement; one that reads anything
    the step computes is no observation of the state and is refused."""
    defined = {name: stmt for stmt in step for name in stmt.defines()}
    taken: dict[int, Statement] = {}
    pending = [value for value in stored if value not in names]
    while pending:
        value = pending.pop()
        stmt = defined.get(value)
        if stmt is None or isinstance(stmt, (Load, Loop)):
            raise ValueError(f"a per-step store may only observe the carried state {names}, not {value!r}")
        if id(stmt) in taken:
            continue
        taken[id(stmt)] = stmt
        pending.extend(dep for dep in stmt.deps() if dep not in names and dep != axis)
    observed = tuple(stmt for stmt in step if id(stmt) in taken)
    return observed, tuple(stmt for stmt in step if id(stmt) not in taken)


def _values_in_scope(levels: tuple) -> frozenset[str]:
    """The names the enclosing levels define — their statements' results and the terms they expose — which a
    step below may read as VALUES. Any other free name of a step is a coordinate."""
    return frozenset(name for level in levels for stmt in level.stmts for name in stmt.defines()) | frozenset(
        name for level in levels for name in level.exposed
    )


def _slabs(step: tuple, known: frozenset[str]) -> tuple[tuple[Fold, ...], Body]:
    """The step's reads as terms and what remains of it: every ``Load`` over COORDINATES becomes a
    SLAB — a term declaring the coordinates it indexes — a load of the kernel's own carried state among
    them. A data-dependent GATHER — an
    index reading a VALUE, one the step computes (a row picked by a loaded index) or
    one an enclosing level holds (``known``: an expert's weights picked by a routed index) — is a
    statement of its cone: the value it reads is not an axis, and a slab would declare it as one.
    A LOAD defines such a value too: a code read from gmem indexes the next table read, and reading
    only the arithmetic here left that index declared as a coordinate the kernel could hand no
    extent."""
    defined = {name for stmt in step for name in stmt.defines()} | known
    gathers = {id(stmt) for stmt in step if isinstance(stmt, Load) and any(expression.free_vars() & defined for expression in stmt.index)}
    slabs = tuple(Fold.slab(stmt) for stmt in step if isinstance(stmt, Load) and id(stmt) not in gathers)
    return slabs, Body(stmt for stmt in step if not isinstance(stmt, Load) or id(stmt) in gathers)


class State(NamedTuple):
    """A recurrence a kernel runs, read from its storing kernel (``stored_in_place``): the store of its state, at the
    step and the cell, and its seed, a subroutine over the cell that a read before the first step finds."""

    store: Write
    seed: Subroutine

    @property
    def name(self) -> str:
        return self.store.output

    @property
    def step(self) -> str:
        return self.store.index[0].name

    @property
    def cell(self) -> tuple[Var, ...]:
        return self.store.index[1:]

    @property
    def cells(self) -> tuple[str, ...]:
        return tuple(cell.name for cell in self.cell if isinstance(cell, Var))

    @property
    def value(self) -> str:
        return self.store.values[0]


def _from_zero(seed: Subroutine | Literal) -> bool:
    """Whether a recurrence starts from zero: the number written in place, or a seed that binds it at a type."""
    zeros = (Literal(0.0), Literal(0, "int"))
    if isinstance(seed, Literal):
        return seed in zeros
    return len(seed.body) == 1 and isinstance(seed.body[0], (Assign, Let)) and seed.body[0].value in zeros


def _added(target: Subroutine) -> Subroutine | None:
    """What each step of the recurrence ``target`` adds, where it is a running sum: a step is a sum, one term of it
    the step before at its own cell, from zero."""
    lagged = [stmt for stmt in target.body.iter() if isinstance(stmt, Recur)]
    last = target.body[-1]
    if len(lagged) != 1 or not isinstance(last, Assign) or last.name != target.result:
        return None
    before = Var(lagged[0].name)
    # One step back at its own cell: a size-one axis of the cell reads its one position.
    at = in_step(target, lagged[0].args)
    own = at is not None and all(arg == Var(axis.name) or axis.extent == 1 for arg, axis in zip(at, target.axes, strict=True))
    one_back = lagged[0].args[0] == BinaryExpression("-", Var(target.params[0]), Literal(1, "int"))
    if not own or not one_back or not _from_zero(target.seed):
        return None

    def rest(value: Expression) -> Expression | None:
        """``value`` less its term ``before``; ``None`` where it is not a sum with that one term."""
        if not isinstance(value, BinaryExpression) or value.op not in ("+", "-"):
            return None
        left, right = value.left, value.right
        if value.op == "+" and before.name in right.free_vars():
            left, right = right, left
        if before.name in right.free_vars():
            return None
        other = right if value.op == "+" else BinaryExpression("*", Literal(-1.0), right)
        if left == before:
            return other
        return None if (inner := rest(left)) is None else BinaryExpression(value.op, inner, right)

    added = rest(last.value)
    reads = sum(before.name in stmt.deps() for stmt in target.body.iter())
    if added is None or reads != 1:
        return None
    steps = tuple(stmt for stmt in target.body[:-1] if not isinstance(stmt, Recur))
    return Subroutine(f"{target.name}__added", target.axes, Body((*steps, last.replace(value=added))), target.result)


def _steps_innermost(body: Body, steps: Collection[str]) -> Body:
    """``body`` with, in every nest of loops one in another, the loops over ``steps`` the innermost: a running sum
    is reduced over its steps inside the loops over its cells."""
    out: list[Statement] = []
    for stmt in body:
        if not isinstance(stmt, Loop):
            out.append(stmt)
            continue
        chain = [stmt]
        while len(chain[-1].body) == 1 and isinstance(chain[-1].body[0], Loop):
            chain.append(chain[-1].body[0])
        nest = _steps_innermost(chain[-1].body, steps)
        if all(loop.range is None and not loop.is_reduce for loop in chain):
            chain.sort(key=lambda loop: loop.axis.name in steps)
        for loop in reversed(chain):
            nest = Body((loop.replace(body=nest),))
        out.extend(nest)
    return Body(tuple(out))


def _as_reductions(stmts: Body, added: dict[Subroutine, Subroutine], innermost: str | None, apart: set[Subroutine]) -> Body:
    """``stmts`` with every call of a sum of ``added`` the accumulator of the loop over its steps: the value the step
    adds stands where the call stood, its names and loops the call's own and its parameters the call's coordinates.
    ``apart`` takes each sum a call of which does not stand right under the loop over its steps."""
    out: list[Statement] = []
    for stmt in stmts:
        if isinstance(stmt, Loop):
            out.append(stmt.replace(body=_as_reductions(stmt.body, added, stmt.axis.name, apart)))
        elif isinstance(stmt, Call) and stmt.target in added:
            if stmt.args[0].name != innermost:
                apart.add(stmt.target)
            step = added[stmt.target]
            own = _suffixed(f"__{stmt.name}", _local(step))
            params = {own(param): arg for param, arg in zip(step.params, stmt.args, strict=True)}
            out.extend(each.rename(own).substitute(params) for each in step.body)
            out.append(Accum(name=stmt.name, value=own(step.result), op=ElementwiseImpl("add"), axes=(stmt.args[0].name,)))
        else:
            out.append(stmt)
    return Body(tuple(out))


def _local(step: Subroutine) -> frozenset[str]:
    """The names ``step`` binds: its parameters, what its statements define and the axes of its loops. Any other
    name it reads is the kernel's, a symbolic size among them."""
    inner = [stmt for stmt in step.body.iter()]
    return frozenset(step.params).union(
        *(stmt.defines() for stmt in inner),
        *(stmt.local_decls() for stmt in inner),
        (stmt.axis.name for stmt in inner if isinstance(stmt, Loop)),
    )


def _suffixed(suffix: str, names: frozenset[str]):
    return lambda name: f"{name}{suffix}" if name in names else name


def _unobserved(body: Body, sums: dict[str, Subroutine]) -> set[Subroutine]:
    """The sums, by the name of their accumulator, whose running state is read at a step by something no scan's
    observer is: a store of a value that is no observation of the state (``_observers``), a store under a loop of the
    step, or another reduction of the loop. An observer reads the state alone, once a round, and a reduction adds up
    values of its own step: such a sum is a recurrence."""
    out: set[Subroutine] = set()
    for loop in body.iter():
        if not isinstance(loop, Loop):
            continue
        accums = [stmt for stmt in loop.body if isinstance(stmt, Accum)]
        if not any(stmt.name in sums for stmt in accums):
            continue
        step = tuple(stmt for stmt in loop.body if not isinstance(stmt, (Accum, Write)))
        for stmt in accums:
            read = {stmt.value.name, *Body(step).backward_cone((stmt.value.name,)).external_reads}
            out.update(sums[name] for name in read if name in sums)
        stored = tuple(dict.fromkeys(value for stmt in loop.body if isinstance(stmt, Write) for value in stmt.values))
        below = any(isinstance(inner, Write) for stmt in loop.body if stmt.nested() for inner in Body((stmt,)).iter())
        if not (stored or below):
            continue
        try:
            if below:
                raise ValueError("a store under a loop of the step")
            _observers(step, stored, tuple(stmt.name for stmt in accums), loop.axis.name)
        except ValueError:
            out.update(sums[stmt.name] for stmt in accums if stmt.name in sums)
    return out


def running_sums(body: Body) -> tuple[Body, frozenset[Subroutine]]:
    """``body`` with each running sum it calls read as one ordered reduction over its steps, and the sums read so.
    A running sum is a recurrence whose step adds a value to the step before at its own cell, from zero
    (``025_lower_scan`` writes one, and fusion merges it with its producer and readers). Where ``body`` calls it
    only at its own steps, in a loop over them no other recurrence steps in, the call is the accumulator of that
    loop, observed at every step: the scan the lift reads as an observed fold (``scan_from_loop``). A sum called
    any other way stays a recurrence, and so does one another recurrence's step or seed reads (``fed``), and one a
    step stores a value of that is no observation of it (``_observers``)."""
    calls: dict[Subroutine, list[Call]] = {}
    for stmt in body.iter():
        if isinstance(stmt, Call) and stmt.target.seed is not None:
            calls.setdefault(stmt.target, []).append(stmt)
    read = fed(recurrences(body))
    added = {target: found for target in calls if target not in read and (found := _added(target)) is not None}
    while added:
        plain = {target for target in added if all(in_step(target, call.args) == call.args for call in calls[target])}
        others = [(target, in_step(target, call.args)) for target, found in calls.items() if target not in plain for call in found]
        stepped = {at[0].name for _, at in others if at is not None and isinstance(at[0], Var)}
        sums = {target: added[target] for target in plain if not any(call.args[0].name in stepped for call in calls[target])}
        steps = {call.args[0].name for target in sums for call in calls[target]}
        apart: set[Subroutine] = set()
        summed = _as_reductions(_steps_innermost(body, steps), sums, None, apart)
        apart |= _unobserved(summed, {call.name: target for target in sums for call in calls[target]})
        if not apart:
            return (written_out(summed), frozenset(sums)) if sums else (body, frozenset())
        added = {target: found for target, found in sums.items() if target not in apart}
    return body, frozenset()


def stored_form(body: Body, *, used: bool = False) -> tuple[Body, dict[str, State]]:
    """``body``'s storing kernel (``stored_in_place``) and its states, by name, each state read where a step uses what it
    reads where ``used`` asks for it (:func:`states_where_used`). A running sum is no state: it is the ordered reduction
    over its steps (``running_sums``)."""
    summed, _ = running_sums(body)
    nests, seeds = storing_nests(summed)
    if seeds:
        nests = over_shared_loops(states_where_used(nests, seeds) if used else nests, seeds)
    plain = _typed_states(nests, summed)
    return plain, {write.output: State(write, seeds[write.output]) for write in plain.writes if write.output in seeds}


def states_where_used(nests: Body, seeds: dict[str, Subroutine]) -> Body:
    """``nests``, the storing nests of the states ``seeds`` names (``storing_nests``), with each state read where a step
    uses what it reads. A read under a mask is at the side of a clamp its mask takes (``read_where_used``): the other
    side stands in for a cell nothing reads. A read of a cell no step has changed yet is of the seed (``state_step``),
    where that is a buffer or a number (``read_whole``). So the cells one step mixes are the ones it uses, and what a
    step reads of the seed is no part of its state."""
    return Body(tuple(_from_the_seed(nest, seeds) for nest in read_where_used(nests).pruned(())))


def _from_the_seed(nest: Statement, seeds: dict[str, Subroutine]) -> Statement:
    """``nest`` with each load that finds the seed of the state ``nest`` stores a read of that seed."""
    for write in Body((nest,)).writes:
        if write.output not in seeds or not isinstance(write.index[0], Var) or not read_whole(seeds[write.output]):
            continue
        state = State(write, seeds[write.output])
        try:
            _, found = state_step(Body((nest,)), state.name)
        except NotTold:
            continue

        def read(stmt: Statement, state=state, found=frozenset(found)) -> Statement:
            return seed_read(state, stmt.index[1:], stmt.name) if isinstance(stmt, Load) and stmt.name in found else stmt

        (nest,) = Body((nest,)).map(read)
    return nest


def _typed_states(plain: Body, body: Body) -> Body:
    """``plain``, the storing kernel of ``body``, with each load of a state saying the state's type (``value_dtype``).
    A state buffer is the kernel's own and no tensor types it, so a load of it with no type reads as f32. A state
    with no type to read stays as it is."""
    from emmy.compiler.pipeline.passes.tile._subroutine import value_dtype  # noqa: PLC0415 — it imports this module

    known: dict[Subroutine, object] = {}
    types = {target.name: value_dtype(target, {}, known) for target in recurrences(steps_written_out(body))}
    types = {name: dtype for name, dtype in types.items() if dtype is not None}

    def typed(stmt: Statement) -> Statement:
        if isinstance(stmt, Load) and stmt.dtype is None and stmt.input in types:
            return stmt.replace(dtype=types[stmt.input])
        return stmt

    return plain.map(typed) if types else plain


def _read_a_step_back(plain: Body, state: State) -> bool:
    """Whether all that ``plain`` computes from ``state`` beside its own next step reads it one step back. A launch a
    step finds the launch before there, and none of its own step, whose cells its blocks store side by side. The
    state's own step is a step back by what a recurrence is; where the loop runs on past the last step, it computes
    that one again, and nothing reads it."""
    others = plain.map(lambda stmt: () if isinstance(stmt, Write) and stmt.output == state.name else stmt).pruned(())
    return all(next_step(load.index[0]) == Var(state.step) for load in others.loads if load.input == state.name)


def carried(tile: TileOp) -> tuple[Body, dict[str, State]]:
    """``tile``'s storing kernel (``TileOp.stored_body``) and its states, by name."""
    return tile.stored_body, {spec.write.output: State(spec.write, spec.seed) for spec in tile.states}


def as_recurrences(body: Body, seeds: dict[str, Subroutine]) -> Body:
    """``body``, a storing kernel of the states ``seeds`` names, with each a recurrence (``recurrence``). A lowered
    term defines a value where each reader stands, a scope and one inside it alike; a step computes it once, outside
    the loops that repeat it (``optimize_body``)."""
    body = optimize_body(written_out(body))
    for state, seed in seeds.items():
        body = recurrence(body, state, seed)
    return body


def buffer_seed(buffer: str, axes: tuple[Axis, ...]) -> Subroutine:
    """The seed a state over the cell ``axes`` reads from ``buffer``, at the cell."""
    return Subroutine(f"{buffer}__seed", axes, Body((Load(("seed",), buffer, tuple(Var(axis.name) for axis in axes)),)), "seed")


def carries(loop: Loop, states: dict[str, State]) -> tuple[State, ...]:
    """The states ``loop`` is the steps of. A state of one step is stored at a number, and no loop is its steps."""
    return tuple(state for state in states.values() if state.store.index[0] == Var(loop.axis.name))


def read_whole(seed: Subroutine | Literal) -> bool:
    """Whether ``seed`` is a buffer or a number: a number, one load or one constant, which a launch reads at any step.
    Any other seed is a value the kernel computes ahead of the first step."""
    if isinstance(seed, Literal):
        return True
    return len(seed.body) == 1 and isinstance(seed.body[0], (Load, Assign, Let)) and seed.body[0].defines() == (seed.result,)


def seed_read(state: State, at: tuple[Expression, ...], name: str) -> Statement:
    """The seed of ``state`` at the cell ``at``, bound to ``name``: a load of a buffer or a number, the two seeds a
    kernel reads (the tensor an unrolled loop started from, or a constant)."""
    seed = state.seed
    # The lift keeps a state only where its seed reads a buffer or a number whole (``peeled_steps``).
    assert read_whole(seed), f"the seed of {state.name!r} is neither a buffer nor a number"
    if isinstance(seed, Literal):
        return Let(name=name, value=seed)
    (stmt,) = seed.body
    params = dict(zip(seed.params, at, strict=True))
    # The seed keeps its type: a select of the state and an untyped seed would be a float.
    if isinstance(stmt, Load):
        return Load(names=(name,), input=stmt.input, index=tuple(e.substitute(params) for e in stmt.index), dtype=stmt.dtype)
    return Let(name=name, value=stmt.value, dtype=stmt.dtype)


def _peel(body: Body, states: dict[str, State]) -> tuple[list, list, list[Statement]]:
    """Peel the outer loop chain into placement axes: the parallel loops, and among them the loop over a state's
    steps, which is the kernel's time (returned apart too). A loop whose rounds run in order (``in_order``) is no
    parallel loop: the blocks of a grid run at once and nothing orders them, so it stays a loop of what is left."""
    axes, time = [], []
    prefix: list[Statement] = []
    current = list(body)
    while True:
        index = 0
        while index < len(current) and isinstance(current[index], (Load, Assign, Init, Let, Select)):
            index += 1
        head, rest = current[:index], current[index:]
        loop = rest[0] if len(rest) == 1 and isinstance(rest[0], Loop) else None
        # The steps of a state are the kernel's time only where they are its outermost loop: under a parallel loop
        # each of its rounds runs every step.
        stepped = loop is not None and not axes and bool(carries(loop, states))
        if loop is None or ((loop.is_reduce or in_order(loop)) and not stepped):
            return axes, time, prefix + current
        prefix.extend(head)
        axes.append(loop.axis)
        if stepped:
            time.append(loop.axis)
        current = list(loop.body)


def _storage_order(free: list, cell: Body) -> list:
    """The parallel loops ``free`` around ``cell`` in the order its stores lay the output out, the last coordinate
    innermost. Any order of parallel loops computes the same, so the order the kernel came in says nothing.

    The last two are the rows and the columns of a product's tile, one of each side, so the grid of a product ends with
    the innermost axis each side owns (``product_sides``). Every other axis stands outside: a batch, the head of an output
    ``[tokens, heads, columns]``, whose heads and columns are both the weight's. So does an axis no store walks one
    position at a time: one no store names (a split's partition), one that counts groups within a coordinate (the head
    of ``256 * head + column``), and one that two stores carry at two places. Those stand in the order of the nest."""
    stores = [stmt.index for stmt in cell.iter() if isinstance(stmt, Write)]

    def depth(name: str) -> int | None:
        """How many coordinates of the output stand behind the last one ``name`` walks, ``None`` where that is not told."""
        depths = set()
        for index in stores:
            named = [at for at, entry in enumerate(index) if name in entry.free_vars()]
            forms = [affine_form(index[at], {name}) for at in named]
            if any(form is not None and form[1].get(name, 0) != 1 for form in forms):  # the digits of a joined loop are no sum
                return None
            depths |= {len(index) - named[-1] - 1} if named else set()
        return depths.pop() if len(depths) == 1 else None

    depths = {axis.name: depth(axis.name) for axis in free}
    owned = [side for sides in product_sides(cell, depths) for side in sides]
    tiled = {min(told, key=depths.get) for side in owned if (told := [name for name in side if depths[name] is not None])}

    def place(axis) -> tuple[int, int]:
        if depths[axis.name] is None:
            return 0, 0
        return 2 if axis.name in tiled else 1, -depths[axis.name]

    return sorted(free, key=place)


def _raw_loops(body: Body) -> list[Loop]:
    """Return every Loop that survived total reduction lifting.

    Takes a ``Body``: the lift hands back statements and terms already separated, so this walks a
    statement sequence with statement vocabulary and never meets a term."""
    out = []
    for stmt in body:
        if isinstance(stmt, Loop):
            out.append(stmt)
        for nested in stmt.nested():
            out.extend(_raw_loops(nested))
    return out


def _root_results(body: Body) -> tuple[str, ...]:
    """The names a root projection passes to its consumer — its body's last definition.

    Spelled here, at the one construction site that needs it, rather than as a former's default.
    """
    for stmt in reversed(tuple(body)):
        names = stmt.defines()
        if names:
            return (names[-1],)
    return ()


def lift_loop_op(op: LoopOp, *, body: Body | None = None, launched: bool = False, used: bool = False) -> TileOp | None:
    """Peel free axes and lift the complete remaining nest of ``op`` written out as one Fold tree.

    ``body`` lifts a rewritten spelling of ``op``'s program instead of the stored one. Constructing
    a ``LoopOp`` around such a spelling would not preserve it — Loop-IR normalization is what drops
    a size-one free axis, so the one caller that restores one (``_row``) hands its body here.
    ``launched`` and ``used`` lift a form of the kernel a schedule takes (``peeled_steps``), ``None`` where it has none.
    """
    with binding_extents(name for tensor in op.inputs.values() for dim in tensor.shape for name in dim.expression.free_vars()):
        return _lift_loop_op(op, body, launched, used)


def peeled_steps(body: Body, *, launched: bool = False, used: bool = False) -> tuple[dict[str, State], list, list, list] | None:
    """The storing kernel of ``body`` peeled (``_peel``): the states it carries from launch to launch, its placement
    axes, the one among them that is the steps of those states, and what is left under them.

    A kernel runs the steps of its states itself: each state's steps are a loop of what is left, among its other
    statements, and the state is a buffer of the kernel's own that holds its seed in its first slot (``seeded``). It
    carries nothing between launches, and has no serial axis.

    ``launched`` peels the kernel as one step of its states instead, for the schedule that launches it once a step
    (``_row.launched``): one outermost loop is the steps of every state and reads none at another step than the one
    before (``_read_a_step_back``), and each state starts from a buffer or a number, which a launch reads at any
    step (``read_whole``). That loop is the serial axis. ``None`` where the
    kernel is no such loop.

    ``used`` peels either as a schedule takes it, each state read where a step uses what it reads
    (:func:`states_where_used`). The kernel is the same, and no identity reads the form. ``None`` where a kernel that runs
    its steps itself reads its states so already."""
    if launched:
        plain, states = stored_form(body, used=used)
        free, serial, cell = _peel(loops_apart(stores_beside_folds(one_loop_a_fold(plain))), states)
        if not (
            states
            and serial
            and all(state.store.index[0] == Var(serial[0].name) and read_whole(state.seed) for state in states.values())
            and all(_read_a_step_back(plain, state) for state in states.values())
        ):
            return None
        return states, free, serial, cell
    summed, _ = running_sums(body)
    nests, seeds = storing_nests(summed)
    plain = _typed_states(nests, summed)
    if seeds:
        plain = seeds_stored(plain, seeds)
        if used:
            given, plain = plain, states_where_used(plain, seeds)
            if plain == given.pruned(()):
                return None
        plain, _ = seeded(plain, seeds)
        plain = steps_outside(plain, seeds)
    elif used:
        return None
    free, serial, cell = _peel(loops_apart(stores_beside_folds(one_loop_a_fold(plain))), {})
    return {}, free, serial, cell


def steps_outside(body: Body, states: Collection[str]) -> Body:
    """``body``, a kernel that runs the steps of ``states`` itself (``seeded``), with the steps standing outside each
    loop around them that a step reads at another position of, where that is legal: each such loop moves inside the
    loops it stands around, and runs right inside the steps, so every step runs its rounds side by side and they wait
    on each other once a step. The normal form puts such a loop outside the steps where a step reads its first round
    (column 0), which is an earlier round of each, and the loop then runs its rounds in order.

    It is legal where every load, inside the loop, of a buffer the loop stores is at the store's position along it
    (``same_position``), or is of a state inside its steps, at the step before the one stored, or of the state's first
    slot stored ahead of the steps, its seed, which no step stores: a step then reads nothing the same step stores at
    another round. The statements beside the steps take a loop of their own each, so the seed is stored at every
    round before the first step and the last slot read after the last; where a value one
    of them defines is read in another, the loop stays where it is, and the lowering runs its rounds in order."""

    def steps_loop(stmt: Statement) -> bool:
        return isinstance(stmt, Loop) and any(
            write.output in states and write.index[0] == next_step(Var(stmt.axis.name)) for write in Body(stmt.body).writes
        )

    def holds_steps(stmt: Statement) -> bool:
        return isinstance(stmt, Loop) and any(steps_loop(inner) for inner in Body((stmt,)).iter_of_type(Loop))

    def sinks(loop: Loop) -> bool:
        """Whether ``loop`` stands around steps a load reads at another of its positions, and may move inside them."""
        if steps_loop(loop) or not holds_steps(loop):
            return False
        axis, inside = {loop.axis.name}, Body(loop.body)
        first = next(n for n, stmt in enumerate(loop.body) if holds_steps(stmt) or steps_loop(stmt))
        fills = [write for write in Body(loop.body[:first]).writes if write.output in states and write.index[0] == Literal(0, "int")]
        apart = True
        for write in inside.writes:
            for load in inside.loads:
                if load.input != write.output or same_position(write.index, load.index, axis):
                    continue
                stepped = [steps for steps in inside.iter_of_type(Loop) if steps_loop(steps) and load in Body(steps.body).loads]
                if write in fills and stepped:
                    continue
                apart = False
                if not (write.output in states and stepped and next_step(load.index[0]) == write.index[0]):
                    return False
        return not apart

    def sunk(loop: Loop) -> list[Statement] | None:
        """``loop`` moved inside the loops around the steps, and right inside the steps; beside them, a loop each.
        ``None`` where a value one of those loops defines is read in another: the loop stays as it is."""
        out: list[Statement] = []
        beside: list[Statement] = []
        for stmt in loop.body:
            if not holds_steps(stmt) and not steps_loop(stmt):
                beside.append(stmt)
                continue
            if beside:
                out.append(loop.replace(body=Body(tuple(beside))))
                beside = []
            inner = loop.replace(body=stmt.body)
            within = (inner,) if steps_loop(stmt) else sunk(inner)
            if within is None:
                return None
            out.append(stmt.replace(body=Body(tuple(within))))
        if beside:
            out.append(loop.replace(body=Body(tuple(beside))))
        defined = [{name for each in Body((piece,)).iter() for name in each.defines()} for piece in out]
        reads = [{name for each in Body((piece,)).iter() for name in _value_reads(each)} for piece in out]
        read = [names - mine for names, mine in zip(reads, defined, strict=True)]
        return out if not any(mine & theirs for mine in defined for theirs in read) else None

    def over(stmts: Body) -> Body:
        out: list[Statement] = []
        for stmt in stmts:
            if isinstance(stmt, Loop) and sinks(stmt) and (moved := sunk(stmt)) is not None:
                out.extend(over(Body(tuple(moved))))
            elif nested := stmt.nested():
                out.append(stmt.with_bodies(tuple(over(child) for child in nested)))
            else:
                out.append(stmt)
        return Body(tuple(out))

    return over(body)


def _value_reads(stmt: Statement) -> tuple[str, ...]:
    """The values ``stmt`` reads, a store's included."""
    return (*stmt.deps(), *(stmt.values if isinstance(stmt, Write) else ()))


def _lift_loop_op(op: LoopOp, body, launched: bool, used: bool) -> TileOp | None:
    peeled = peeled_steps(op.written_out().body if body is None else Body.coerce(body), launched=launched, used=used)
    if peeled is None:
        return None
    states, free, serial, cell = peeled
    cell = copies_read_through(Body(cell))
    free = [*serial, *_storage_order([axis for axis in free if axis not in serial], cell)]
    edges, stmts = lift_body(cell, tuple(free))
    # A statement that reads an edge reads what the edge loads: behind the stores of those buffers, a state's included.
    outside = {name: [load.input for load in loaded_buffers(edge)] for edge in edges for name in edge.exposes}
    split = extract_output_specs(stmts, outside)
    if split is None:
        raise ValueError("Loop IR effects cannot be represented as output specifications")
    body, output_specs = split
    output_specs = tuple(
        replace(spec, seed=states[spec.write.output].seed if spec.write.output in states else None) for spec in output_specs
    )
    # Output specifications come back only where the rest of the body is pure, and no pure statement holds a loop.
    raw = _raw_loops(Body(body))
    assert not raw, f"total lift left raw inner loops: {', '.join(inner.axis.name for inner in raw)}"
    # The root term, constructed DIRECTLY: ``lift_body`` already handed back its operands and its
    # statements apart, so there is nothing for a former to separate, dedup or name. The lift binds
    # one param per operand result component, positionally, and reads the grid axes free.
    # It exposes what the kernel stores — its body's last definition, or with no body of its own
    # the operand values the boundary writes — so a wrapper over one operand is the identity
    # projection normalization dissolves, rather than a permanent layer over every bare kernel.
    # Those values keep the order the operands expose them in: which output takes which is the
    # stores' to say, and a root that only reordered them would be a layer, and a site route, the
    # same body has or lacks by how its outputs are numbered.
    exposed = [name for edge in edges for name in edge.exposes]
    stored = dict.fromkeys(value for spec in output_specs for value in spec.write.values)
    results = _root_results(Body(body)) or tuple(sorted(stored, key=lambda name: exposed.index(name) if name in exposed else len(exposed)))
    edges, lift = _close((), edges, Body(body), results, tuple(free), ())
    # The kernel's axis table: the free axes and every loop the nest bound (reduce, sweep), by
    # name — the term names them, the kernel holds their extents.
    axes = {axis.name: axis for axis in (*free, *(loop.axis for loop in Body.coerce(cell).loops))}
    return TileOp(
        op=Fold(operands=edges, lift=lift),
        place=Placement(free=tuple(axis for axis in free if axis not in serial), serial=tuple(serial)),
        axes=tuple(axes.values()),
        inputs=dict(op.inputs),
        output_specs=output_specs,
    )


def shared_state_bytes(shape: tuple[int, ...], dtype) -> int:
    """Shared memory a buffer of ``shape`` takes, each row padded by one column and the whole to 16 bytes."""
    return -(-prod(shape[:-1]) * (shape[-1] + 1) * dtype.nbytes // 16) * 16


def block_positions(indices, block: Mapping[str, int]) -> tuple[int, ...] | None:
    """The positions of a buffer's index that the ``block`` coordinates (each with its extent, 0 where that is
    symbolic) fill, alone or as the digits of one coordinate, the same in each of ``indices`` (every store and load of
    the buffer), or ``None`` where an access reaches a cell another block stores: it spells a ``block`` coordinate
    anywhere else. Dropped, the rest of the index is the cells one block holds alone."""
    first = indices[0]
    positions = tuple(at for at, entry in enumerate(first) if set(entry.free_vars()) <= set(block) and digits_of(entry, block))
    for index in indices:
        for at, entry in enumerate(index):
            if (entry != first[at]) if at in positions else bool(set(entry.free_vars()) & set(block)):
                return None
    return positions


def own_shared_shapes(tile: TileOp) -> dict[str, tuple[int, ...]]:
    """For a kernel that runs its states itself, a cell of its free axes a block (a sweep width): the buffers of its
    own (:attr:`TileOp.own_buffers`) shared memory can hold, each by the static shape of the cells one block holds, the
    positions its free axes fill dropped (:func:`block_positions`). One a block reaches another's cells of, or of a
    symbolic shape, is none of them."""
    if tile.place.serial:
        return {}
    free = {axis.name: axis.extent.as_static() if axis.extent.is_static else 0 for axis in tile.place.free}
    loads = list(loaded_buffers(tile.op))
    shapes = {}
    for name in tile.own_buffers:
        indices = [spec.write.index for spec in tile.output_specs if spec.write.output == name]
        indices += [load.index for load in loads if load.input == name]
        positions = block_positions(indices, free)
        held = [dim for at, dim in enumerate(tile.outputs[name].shape) if positions is not None and at not in positions]
        if held and all(dim.is_static for dim in held):
            shapes[name] = tuple(dim.as_static() for dim in held)
    return shapes


def state_port(tile: TileOp, buffer: str, node: str) -> str:
    """The port the node ``node`` keeps ``buffer``, one of the buffers of ``tile``'s own (``TileOp.own_buffers``), in:
    named after the node, the kernel and the buffer. A piece a fragment puts at a node can hold the same state as the
    kernel it replaces there, and the two ports are both in the graph while the fragment is spliced in."""
    return f"{node}_{digest(tile.identity_key() or '')[:10]}__{buffer}"


def node_ports(tile: TileOp) -> tuple[str, ...]:
    """The node's buffers that keep the kernel's own buffers, once ``tile`` is bound to its node: those no store of
    the term names, in the order the node took them."""
    written = {spec.write.output for spec in tile.output_specs}
    return tuple(name for name in tile.outputs if name not in written)


def own_ports(tile: TileOp, prefix: str) -> dict[str, str]:
    """Each buffer of the kernel's own that its node keeps in a port, and that port (:func:`node_ports`), or a name
    under ``prefix`` where ``tile`` is bound to no node. Read off the node, never named again from it: a node is
    named after its first output, which a cut may hand to another piece than the one that named the ports."""
    owned = [name for name in tile.own_buffers if name not in tile.outputs]
    ports = (node_ports(tile) or [state_port(tile, name, prefix) for name in owned]) if owned else ()
    return dict(zip(owned, ports, strict=True))


def ported(carrying: TileOp, port: dict[str, str]) -> TileOp:
    """``carrying`` with each buffer of its own the port ``port`` names for it. Where ``carrying`` is one step of its
    states (``lift_loop_op(launched=True)``), it is launched once a step: each launch
    reads what the launch before stored. Every state is the port ``port`` names for it, laid out as the kernel that
    runs its steps itself lays it out (``seeded``): the slot of step ``k + 1`` holds the state after step ``k``. A load
    of the state becomes a load of the slot at this step, the seed where there is no step before the first, and the
    state's update a store of the slot after it. A store that does not read the step stores at the last launch alone.
    A buffer of the kernel's own that is no state is stored and loaded in one launch, as the term says: it only takes
    the name of its port. Nothing of the step's own algebra changes: the
    term is the same step over ordinary slabs, and its source is ``carrying``, which the register schedule reads."""
    _, states = carried(carrying)
    kept = {name: buffer for name, buffer in port.items() if name not in states}
    if not states:
        return _renamed(carrying, kept, carrying) if kept else carrying
    (time,) = carrying.place.serial
    step = Var(time.name)
    after_first = BinaryExpression("<", Literal(0, "int"), step)

    def read(load: Load) -> tuple[Load, Statement, Select]:
        carry, at = states[load.input], load.index[1:]
        held, seed = f"{load.name}__prev", f"{load.name}__seed"
        chosen = Select(name=load.name, branches=(SelectBranch(held, after_first), SelectBranch(seed, Literal(True, "bool"))))
        # The port holds the state at its own type, which the load says: the select of the two is at that type too.
        stored = Load(names=(held,), input=port[load.input], index=(step, *at), dtype=load.dtype)
        return stored, seed_read(carry, at, seed), chosen

    done: dict[int, Fold] = {}

    def over(node: Fold) -> Fold:
        if id(node) not in done:
            slab = node.as_slab()
            if slab is not None and slab.load.input in states:
                held, seeded, chosen = read(slab.load)
                edges = tuple(Fold.slab(stmt) for stmt in (held, seeded) if isinstance(stmt, Load))
                body = Body(stmt for stmt in (seeded, chosen) if not isinstance(stmt, Load))
                params = tuple(name for edge in edges for name in edge.exposes)
                done[id(node)] = Fold(operands=edges, lift=Lambda.closing(params, body, (slab.load.name,)))
            else:
                operands = tuple(over(edge) for edge in node.operands)
                inline = [stmt for stmt in node.lift.body if isinstance(stmt, Load) and stmt.input in states]
                body = node.lift.body.map(lambda stmt: read(stmt) if any(stmt is load for load in inline) else stmt)
                changed = bool(inline) or any(new is not old for new, old in zip(operands, node.operands, strict=True))
                lift = Lambda.closing(node.lift.params, body, node.lift.results) if inline else node.lift
                done[id(node)] = node.replace(operands=operands, lift=lift) if changed else node
        return done[id(node)]

    # What a store that does not read the step stores, every launch stores over: the last launch's is what is read.
    steps = time.extent
    last = BinaryExpression(
        "==", step, Literal(steps.as_static() - 1, "int") if steps.is_static else time.extent_expression() - Literal(1, "int")
    )

    def store(spec):
        if spec.seed is None:
            if any(time.name in entry.free_vars() for entry in spec.write.index):
                return spec
            return replace(spec, when=last if spec.when is None else BinaryExpression("&&", spec.when, last))
        write = spec.write
        return replace(spec, write=write.replace(output=port[write.output], index=(next_step(write.index[0]), *write.index[1:])), seed=None)

    specs = tuple(store(spec) for spec in carrying.output_specs)
    return _renamed(replace(carrying, op=over(carrying.op), output_specs=specs), kept, carrying)


def _renamed(tile: TileOp, buffers: dict[str, str], source: TileOp) -> TileOp:
    """``tile`` with each buffer of ``buffers`` under its new name: a form of the kernel ``source``."""
    return replace(_accessed(tile, lambda access: access.rename_buffers(buffers)), source=source)


def _accessed(tile: TileOp, accessed: Callable[[Load | Write], Load | Write]) -> TileOp:
    """``tile`` with every load of the term and every store as ``accessed`` gives it."""

    def named(stmt: Statement) -> Statement:
        return accessed(stmt) if isinstance(stmt, Load) else stmt

    specs = tuple(replace(spec, write=accessed(spec.write)) for spec in tile.output_specs)
    return replace(tile, op=_restated(tile.op, lambda body: body.map(named)), output_specs=specs)


def _restated(op: Fold, restated: Callable[[Body], Body]) -> Fold:
    """The term ``op`` with the body of each step as ``restated`` gives it: a step reads the coordinates its body
    names, and what its operands give it."""
    done: dict[int, Fold] = {}

    def over(node: Fold) -> Fold:
        if id(node) not in done:
            operands = tuple(over(edge) for edge in node.operands)
            body = restated(node.lift.body)
            changed = body != node.lift.body or any(new is not old for new, old in zip(operands, node.operands, strict=True))
            given = node.lift.params[: sum(len(edge.exposes) for edge in node.operands)]
            lift = node.lift if body == node.lift.body else Lambda.closing(given, body, node.lift.results)
            done[id(node)] = node.replace(operands=operands, lift=lift) if changed else node
        return done[id(node)]

    return over(op)


def in_fewest_slots(tile: TileOp) -> tuple[TileOp, frozenset[str]]:
    """``tile``, whose buffers have their node's names (:func:`own_ports`), with each state it runs itself in the
    fewest slots one launch needs, and the states it holds in one. It is how the kernel's memory is laid out, taken
    where the term is lowered to Kernel IR and where shared memory is sized for it: a step stores over a cell an
    earlier one stored, which no body of a kernel may.

    A state whose step loads no slot but its own and the one it stores, and which is loaded after the steps at the last
    slot alone, needs two: a step stores over the slot two steps back, which nothing loads again. It needs one where a
    step changes no cell it loads (:func:`_changed_alone`): the step stores the cells it changes, and the others stand.
    The accesses of such a state inside its steps still name the term's slots, which say that the rounds of the loop
    run in order; :func:`in_one_slot` drops them from the body the schedule is written into."""
    slots: dict[str, int] = {}
    for name in tile.own_buffers:
        if (loop := _steps(tile, name)) is not None:
            alone = _changed_alone(tile, name, loop)
            slots[name], tile = (2, tile) if alone is None else (1, alone)

    def slot(access: Load | Write) -> Load | Write:
        count = slots.get(access.input if isinstance(access, Load) else access.output)
        if count is None or (count == 1 and not isinstance(access.index[0], Literal)):
            return access
        at = access.index[0]
        held = Literal(at.value % count, "int") if isinstance(at, Literal) else BinaryExpression("%", at, Literal(count, "int"))
        return access.replace(index=(held, *access.index[1:]))

    if not slots:
        return tile, frozenset()
    shapes = {name: replace(tile.outputs[name], shape=(Dim(count), *tile.outputs[name].shape[1:])) for name, count in slots.items()}
    held = replace(_accessed(tile, slot), outputs={**tile.outputs, **shapes})
    return held, frozenset(name for name, count in slots.items() if count == 1)


def in_one_slot(body: Body, states: Collection[str]) -> Body | None:
    """``body``, the Kernel IR of a term :func:`in_fewest_slots` gave, with every load and store of ``states`` of their
    one slot. ``None`` where another statement reads or writes one of them: the address it holds names the slot."""

    def held(stmt: Statement) -> Statement:
        if isinstance(stmt, Load | Write) and (stmt.input if isinstance(stmt, Load) else stmt.output) in states:
            return stmt.replace(index=(Literal(0, "int"), *stmt.index[1:]))
        return stmt

    touching = [stmt for stmt in body.iter() if not stmt.nested() and {*stmt.external_reads(), *stmt.external_writes()} & set(states)]
    return body.map(held) if all(isinstance(stmt, Load | Write) for stmt in touching) else None


def in_order(stmt: Statement) -> bool:
    """Whether ``stmt`` is a loop whose rounds run in order: a state stored at one round and loaded at the next
    (``Loop.reads_back``), or the loop around a state's steps where a round loads what another stored (each column's
    steps read column 0). No thread of a block may take a round for itself: every thread runs every round."""
    return isinstance(stmt, Loop) and (stmt.reads_back or not _steps_apart(stmt))


def _steps_apart(loop: Loop) -> bool:
    """Whether each round of ``loop`` runs the steps of its states alone: every load of a state is at the position the
    steps store it at, wherever that position names the loop."""
    axis, body = {loop.axis.name}, Body(loop.body)
    stores = [write for steps in body.iter_of_type(Loop) if steps.reads_back for write in Body(steps.body).writes]
    return all(same_position(write.index, load.index, axis) for write in stores for load in body.loads if load.input == write.output)


def same_position(stored: Sequence[Expression], loaded: Sequence[Expression], axes: Collection[str]) -> bool:
    """Whether a load of a buffer at ``loaded`` is where a store of it at ``stored`` is along the loops ``axes``: the
    two spell alike each entry of the index the store names one of them in."""
    return all(at == to for to, at in zip(stored, loaded, strict=True) if set(to.free_vars()) & set(axes))


def _steps(tile: TileOp, name: str) -> Loop | None:
    """The loop of the steps of ``name``, a state ``tile`` runs itself, where a step loads no slot but its own and the
    one it stores, at the position the loops around the steps are at, and every other load is of the last slot; ``None``
    where that does not hold. The steps of another position have all run, or none has: a load there wants the slot of an
    earlier step."""
    if tile.place.serial:
        return None
    body, slots = tile.stored_body, tile.outputs[name].shape[0]
    steps = [
        (loop, write)
        for loop in body.iter()
        if isinstance(loop, Loop)
        for write in Body(loop.body).writes
        if write.output == name and write.index[0] == next_step(Var(loop.axis.name))
    ]
    if len(steps) != 1:
        return None
    ((loop, write),) = steps
    step, inside = Var(loop.axis.name), {inner.axis.name for inner in Body((loop,)).iter_of_type(Loop)}
    last = Literal(slots.as_static() - 1, "int") if slots.is_static else (slots - 1).expression
    within = [load.index for load in Body(loop.body).loads if load.input == name]
    early = [load for load in body.loads if load.input == name and load.index[0] != last]
    around = {name for at in write.index for name in at.free_vars()} - inside
    here = all(at[0] in (step, next_step(step)) and same_position(write.index, at, around) for at in within)
    return loop if here and len(early) == len(within) else None


def _changed_alone(tile: TileOp, name: str, loop: Loop) -> TileOp | None:
    """``tile`` with each step of its state ``name``, a round of ``loop``, storing the cells it changes alone, where it
    changes no cell it loads; ``None`` where that is not proved.

    A step stores a new value where one test of the cell holds, and elsewhere the cell as the step before left it. No
    other load of the state in the step is of a cell the test names, whatever position the loops around the load and
    around the store are at. So the state can stand in one slot under every schedule: what a round loads is the same
    before and after each of its stores, whichever thread runs them and however many run the same one. A step that
    loads a cell it changes keeps its second slot, even where it is the cell's own old value: a thread that runs a
    round another ran already would load the cell changed. So does one that loads no cell of the state but the one it
    keeps: that load is what says the rounds run in order (``Loop.reads_back``), and the one slot drops it. The forward
    substitution of a triangular solve is held in one slot: a step changes one row and loads the rows above it."""
    (spec,) = (spec for spec in tile.output_specs if spec.write.output == name and not isinstance(spec.write.index[0], Literal))
    write, step = spec.write, loop.axis.name
    round_ = [(stmt, around) for stmt, around in _placed(tile.stored_body) if loop in around and not stmt.nested()]
    named = {defined: stmt for stmt, _ in round_ for defined in stmt.defines()}
    select = named.get(write.values[0])
    if spec.when is not None or not isinstance(select, Select) or len(select.branches) != 2:
        return None
    test, new, kept = select.branches[0].select, select.branches[0].value, named.get(select.branches[1].value)
    if not isinstance(kept, Load) or kept.input != name or kept.index != (Var(step), *write.index[1:]):
        return None
    # The cell kept is loaded once, for the select, and the select is what the store alone reads.
    if sum(defined in stmt.deps() for defined in (kept.name, select.name) for stmt, _ in round_) != 2:
        return None

    def within(loops: Iterable[Loop], at: Mapping[str, Expression]) -> list[Expression]:
        """The tests that each of ``loops`` is in its range, its position the one ``at`` gives it."""
        walks = [(at.get(each.axis.name, Var(each.axis.name)), *each.walk()[:2]) for each in loops]
        ends = [BinaryExpression("<", position, end.substitute(at)) for position, _, end in walks]
        return [BinaryExpression("<=", start.substitute(at), position) for position, start, _ in walks] + ends

    def points(tests: list[Expression], axes: Iterable[str]) -> IntegerPolyhedron:
        return IntegerPolyhedron.of(reduce(partial(BinaryExpression, "&&"), tests), {*axes, *tile.extents})[0]

    if not any(isinstance(stmt, Load) and stmt.input == name and stmt is not kept for stmt, _ in round_):
        return None

    ((_, storing),) = [(stmt, around) for stmt, around in round_ if stmt == write]
    axes = [each.axis.name for each in storing]
    elsewhere = {axis: Var(f"{axis}__stored") for axis in axes if axis != step}
    changed = [test.substitute(elsewhere), *within(storing, elsewhere)]
    for load, around in round_:
        if isinstance(load, Load) and load.input == name and load is not kept:
            same = [
                BinaryExpression("==", cell.substitute(elsewhere), at) for cell, at in zip(write.index[1:], load.index[1:], strict=True)
            ]
            names = (*axes, *(var.name for var in elsewhere.values()), *(each.axis.name for each in around))
            tests = [*changed, *same, *within(around, {})]
            if load.index[0] != Var(step) or not any(map(points(tests, names).refutes, tests)):
                return None

    alone = _restated(
        tile.op,
        lambda body: (
            Body(Assign(select.name, Var(new)) if stmt == select else stmt for stmt in body if stmt != kept) if select in body else body
        ),
    )
    # A cell the test pins to the step is one position of its loop, which the store is under only where its value is.
    inner = {each.axis.name: each for each in storing[storing.index(loop) + 1 :]}
    pinned: dict[str, Expression] = {}
    for axis, past in points([test], (step, *inner)).pinned_to(step):
        at = {axis: (Var(step) + Literal(past, "int")).simplify(SimplifyCtx.empty())}
        if (
            axis in inner
            and axis not in _value_axes(alone, select.name)
            and all(map(points(within(storing, {}), axes).implies, within((inner[axis],), at)))
        ):
            pinned.update(at)
    spec_alone = replace(
        spec,
        write=write.replace(index=tuple(cell.substitute(pinned) for cell in write.index)),
        sweep=tuple(axis for axis in spec.sweep if axis.name not in pinned),
        when=test.substitute(pinned).simplify(SimplifyCtx.empty()),
    )
    return replace(tile, op=alone, output_specs=tuple(spec_alone if each is spec else each for each in tile.output_specs))


def _placed(body: Body, around: tuple[Loop, ...] = ()) -> Iterator[tuple[Statement, tuple[Loop, ...]]]:
    """Every statement of ``body``, at any depth, and the loops around it, outermost first."""
    for stmt in body:
        yield stmt, around
        for nested in stmt.nested():
            yield from _placed(nested, (*around, stmt) if isinstance(stmt, Loop) else around)


def _value_axes(op: Fold, name: str) -> frozenset[str]:
    """The coordinates the term of ``op`` that defines ``name`` is evaluated over."""
    if any(name in stmt.defines() for stmt in op.lift.body):
        return op.free_axes
    return frozenset().union(*(_value_axes(edge, name) for edge in op.operands))


__all__ = [
    "State",
    "carried",
    "as_recurrences",
    "buffer_seed",
    "carries",
    "fold_from_loop",
    "in_fewest_slots",
    "in_one_slot",
    "lift_body",
    "lift_loop_op",
    "node_ports",
    "own_ports",
    "ported",
    "seed_read",
    "state_port",
    "stored_form",
]
