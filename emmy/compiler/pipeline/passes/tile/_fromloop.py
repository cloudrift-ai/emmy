"""Mechanical Loop IR reduction lifting.

A reduce ``Loop`` already states its fold algebra in its ``Accum`` members. Lift it directly:
recursively replace nested reductions in place, remove the ``Accum`` statements from the step,
and store their operations as the fold's componentwise monoid. The one shape formation reads is
the SEMIRING step (:func:`_factor_products`): its product arguments become operand edges — a slab,
a cone over the step, or the raw slab of a storage decode with the invariant factors hoisted to an
epilogue — so the bilinear reading is canonical by construction. There is no round-trip gate.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from itertools import count
from math import prod
from typing import NamedTuple

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F32
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import (
    BinaryExpression,
    Expression,
    Interval,
    Literal,
    SimplifyCtx,
    TernaryExpression,
    Var,
    affine_form,
    apply,
)
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import fed, in_step, recurrence, recurrences, seeded, stored_in_place
from emmy.compiler.ir.pure import Lambda
from emmy.compiler.ir.pure.fold import EXTENTS, Fold, binding_extents
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Init,
    Let,
    Load,
    Loop,
    Recur,
    Select,
    SelectBranch,
    Statement,
    Subroutine,
    Write,
    steps_written_out,
    written_out,
)
from emmy.compiler.ir.tile import Placement, TileOp, extract_output_specs
from emmy.compiler.ir.tile.ir import guarded_store, loaded_buffers
from emmy.compiler.ir.tile.state import state_cells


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
        defined = {name for stmt in level.stmts for name in stmt.defines()}
        chain = sorted(name for name in pending if name in defined)
        siblings = sorted(name for name in pending if name in level.exposed)
        pending -= set(chain) | set(siblings)
        if chain:
            cone = Body(tuple(level.stmts)).backward_cone(tuple(chain))
            level.consumed.update(id(stmt) for stmt in cone.members)
            if len(cone.members) == 1 and isinstance(cone.members[0], Load):
                extra.append(Fold.slab(cone.members[0]))
            else:
                values = set(cone.external_reads) - {axis.name for axis in level.axes}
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
    value: Expression, defs: dict, *, divide: bool = False
) -> tuple[tuple[Expression, ...], tuple[Expression, ...], tuple[Statement, ...]]:
    """Flatten the ``⊗`` spine of ``value`` into ``(leaves, divisors, followed)`` — the spine recognized by the
    ``semiring_product`` TRAIT, never an op-name list, through the definitions in ``defs`` a name on the spine
    stands for (``followed``: the statements the spine runs through, which a caller checks nothing else reads). A
    leaf is an operand that is no product: a name, a literal or another operation. ``divide`` additionally admits a
    division on the numerator side: ``(Σ x)/c`` equals ``Σ (x/c)`` for a fold-invariant ``c``, but nothing licenses
    moving a fold into a denominator, so the divisor is a leaf and only the numerator continues the spine. A value
    with no product above it is the one-leaf product."""
    leaves: list[Expression] = []
    divisors: list[Expression] = []
    followed: list[Statement] = []

    def walk(current: Expression) -> None:
        op = current.operation
        if isinstance(current, Var) and isinstance(stmt := defs.get(current.name), Assign) and stmt.dtype is None:
            inner = stmt.value.operation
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


def _decode_split(arg: str, plain: Body, defs: dict, exposed: dict, k_name: str) -> tuple[Fold, _Hoist] | None:
    """A product argument that is a STORAGE DECODE of one raw slab times fold-invariant factors,
    split into ``(the raw slab, its hoist)`` — or ``None`` for any other cone, which stays whole.

    The decode is absorbed by the slab's storage dtype (every consumer converts a bits-carrier
    element by dtype, the mma fragment loaders included), and the invariant factors commute out
    onto the accumulator: the same reassociation category as split-K. Only a decode licenses it,
    so an ordinary floating-point factor chain is never reassociated here."""
    stmt = defs.get(arg)
    if not isinstance(stmt, Assign):
        return None
    leaves, divisors, followed = product_spine(stmt.value, defs, divide=True)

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

    varying = [leaf for leaf in leaves if varies(leaf)]
    if len(varying) != 1:
        return None
    # The decode is the one varying leaf: the argument's own value when the argument is a bare decode, else a name the
    # step defines (the normal form names every operation node).
    named = defs.get(varying[0].name) if isinstance(varying[0], Var) else None
    decode = named.value if isinstance(named, Assign) else varying[0]
    code = decode.operands[0] if decode.operation is not None and len(decode.operands) == 1 else None
    if decode.operation is None or decode.operation.decodes is None or not isinstance(code, Var) or code.name not in exposed:
        return None
    slab = exposed[code.name].as_slab()
    if slab is None or (slab.load.dtype is not None and slab.load.dtype.name != decode.operation.decodes):
        return None
    seen = {id(stmt), *(id(member) for member in followed), *([id(named)] if named is not None else [])}
    stmts: list[Statement] = []
    terms: list[Fold] = []
    for leaf in leaves:
        if leaf is varying[0]:
            continue
        for name in leaf.free_vars():
            if name in exposed:
                terms.append(exposed[name])
            elif name in defs:
                stmts.extend(member for member in plain.backward_cone((name,)).members if id(member) not in seen)
                seen.update(id(member) for member in stmts)
    if any(id(member) not in seen for member in plain.backward_cone((arg,)).members):
        return None
    terms.extend(
        exposed[name] for member in stmts for name in member.deps() if name in exposed and all(exposed[name] is not t for t in terms)
    )
    factors = tuple((leaf, leaf in divisors) for leaf in leaves if leaf is not varying[0])
    return exposed[code.name], _Hoist(tuple(dict.fromkeys(terms)), tuple(stmts), factors)


def _accums_sum_names(body: Body) -> Body:
    """``body`` with every accumulation summing a name: the normal form lets an ``Accum`` sum a literal, and the lift's
    step reads the summed value by name, so a literal takes a definition of its own ahead of the accumulation."""
    taken = set(body.ssa_uses) | body.defined
    out: list[Statement] = []
    for stmt in body:
        if isinstance(stmt, Accum) and isinstance(stmt.value, Literal):
            name = next(f"{stmt.name}__e{index}" for index in count() if f"{stmt.name}__e{index}" not in taken)
            taken.add(name)
            out.append(Assign(name, stmt.value))
            stmt = stmt.replace(value=Var(name))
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
    for arg in computed if hoist else ():
        split = _decode_split(arg, plain, defs, exposed, k_name)
        if split is not None:
            edge_of[arg], hoists[arg] = split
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
    # Alpha-equal argument edges (two loads of one slab, two spellings of one cone) are ONE edge:
    # the first survives and the later products read its names, so the channels share A outright.
    survivors: dict[tuple, Fold] = {}
    renames: dict[str, str] = {}

    def unified(edge):
        if edge is None:
            return None
        keep = survivors.setdefault((edge.canonical(), frozenset(edge.free_axes)), edge)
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
        index: tuple(hoists[split_names[name]] for name in _operand_names(product) if name in split_names)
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
        for hoist in hoists.get(index, ()):
            terms.extend(term for term in hoist.terms if all(term is not held for held in terms))
            epilogue.extend(stmt for stmt in hoist.stmts if all(stmt is not held for held in epilogue))
        for position, (leaf, divide) in enumerate(factors):
            result = name if position == len(factors) - 1 else f"{name}__c{position}"
            epilogue.append(Assign(result, apply("divide" if divide else "multiply", current, leaf)))
            current = result
    operands, lift = _close((), tuple(terms), Body(tuple(epilogue)), names, axes, levels)
    return Fold(operands=operands, lift=lift)


def _orient(pairs: list[tuple], axes: tuple[str, ...]) -> tuple[Fold, ...]:
    """The unique edges the products read, A first: the edge every channel shares, else — for one
    channel — the edge whose earliest own output axis comes earlier in ``axes`` (the normal form orders a
    product's operands by name, so the order as read decides nothing). An argument no edge here supplies (an
    enclosing value ``_close`` binds later) leaves the order as read."""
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


def _renamed_sweep(loop: Loop, taken: set[str]) -> Loop:
    """``loop`` under a FRESH axis name — a sibling sweep that reuses an enclosing or sibling loop's
    name (the fused encode kernel's byte sweep and scale sweep, both ``a1`` at different
    extents). Loop IR binds per loop, so the reuse is legal there; a term tree names one coordinate
    per name, so the second sweep is alpha-renamed, binder and references together."""
    taken = taken | Body(loop.body).defined
    fresh = next(name for index in range(1, len(taken) + 2) if (name := f"{loop.axis.name}_{index}") not in taken)
    coords = Sigma({loop.axis.name: Var(fresh)})
    return loop.replace(axis=replace(loop.axis, name=fresh), body=Body(tuple(stmt.substitute(coords) for stmt in loop.body)))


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
    bound = {axis.name for axis in axes}  # one coordinate per name: a sibling sweep reusing one is renamed apart
    for stmt in _accums_sum_names(Body.coerce(body)):
        if isinstance(stmt, Loop) and not stmt.is_reduce:
            if stmt.axis.name in bound:
                stmt = _renamed_sweep(stmt, bound)
            bound.add(stmt.axis.name)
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
            results += tuple(sorted((defined & (retained.ssa_uses | read)) - set(results)))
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
    # computes (the packed-pair table read by a decoded code) — is a statement of its cone: the value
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
    index reading a VALUE, one the step computes (the packed-pair table read by a decoded code) or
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


def _added(target: Subroutine) -> Subroutine | None:
    """What each step of the recurrence ``target`` adds, where it is a running sum: a step is a sum, one term of it
    the step before at its own cell, from zero."""
    lagged = [stmt for stmt in target.body.iter() if isinstance(stmt, Recur)]
    last, zero = target.body[-1], target.seed.body[0]
    if len(lagged) != 1 or not isinstance(last, Assign) or last.name != target.result or not isinstance(zero, (Assign, Let)):
        return None
    before = Var(lagged[0].name)
    # One step back at its own cell: a size-one axis of the cell reads its one position.
    at = in_step(target, lagged[0].args)
    own = at is not None and all(arg == Var(axis.name) or axis.extent == 1 for arg, axis in zip(at, target.axes, strict=True))
    one_back = lagged[0].args[0] == BinaryExpression("-", Var(target.params[0]), Literal(1, "int"))
    if not own or not one_back or zero.value not in (Literal(0.0), Literal(0, "int")):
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
    """The sums, by the name of their accumulator, whose loop stores at a step a value that is no observation of
    the running state (``_observers``), or stores under a loop of the step: the fold over the steps has no place
    for either."""
    out: set[Subroutine] = set()
    for loop in body.iter():
        if not isinstance(loop, Loop):
            continue
        accums = [stmt for stmt in loop.body if isinstance(stmt, Accum)]
        stored = tuple(dict.fromkeys(value for stmt in loop.body if isinstance(stmt, Write) for value in stmt.values))
        below = any(isinstance(inner, Write) for stmt in loop.body if stmt.nested() for inner in Body((stmt,)).iter())
        if not (stored or below) or not any(stmt.name in sums for stmt in accums):
            continue
        step = tuple(stmt for stmt in loop.body if not isinstance(stmt, (Accum, Write)))
        try:
            if below:
                raise ValueError("a store under a loop of the step")
            _observers(step, stored, tuple(stmt.name for stmt in accums), loop.axis.name)
        except ValueError:
            out.update(sums[stmt.name] for stmt in accums if stmt.name in sums)
    return out


def running_sum(target: Subroutine) -> bool:
    """Whether the recurrence ``target`` is a running sum (``_added``)."""
    return _added(target) is not None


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


def stored_form(body: Body) -> tuple[Body, dict[str, State]]:
    """``body``'s storing kernel (``stored_in_place``) and its states, by name. A running sum is no state: it is
    the ordered reduction over its steps (``running_sums``)."""
    summed, _ = running_sums(body)
    plain, seeds = stored_in_place(summed)
    plain = _typed_states(plain, summed)
    return plain, {write.output: State(write, seeds[write.output]) for write in plain.writes if write.output in seeds}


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


def _in_floats(plain: Body, states: Collection[str]) -> bool:
    """Whether every state of ``states`` holds floats, by the type its loads in ``plain`` say. A launch reads a
    state it carries through a select of the state and its seed, which the lowering types as a float: an integer
    past what a float holds exactly would come back another integer. A running sum is no state (``running_sums``):
    it is folded as every reduction of integers is."""
    return all(load.dtype is None or load.dtype.np.kind == "f" for load in plain.loads if load.input in states)


def carried(tile: TileOp) -> tuple[Body, dict[str, State]]:
    """``tile``'s storing kernel (``TileOp.stored_body``) and its states, by name."""
    return tile.stored_body, {spec.write.output: State(spec.write, spec.seed) for spec in tile.states}


def as_recurrences(body: Body, seeds: dict[str, Subroutine]) -> Body:
    """``body``, a storing kernel of the states ``seeds`` names, with each a recurrence (``recurrence``). A lowered
    term defines a value where each reader stands, a scope and one inside it alike; the normal form keeps one
    definition, which is what the outlining of a state's value reads by name."""
    body = written_out(body)
    for state, seed in seeds.items():
        body = recurrence(body, state, seed)
    return body


def buffer_seed(buffer: str, axes: tuple[Axis, ...]) -> Subroutine:
    """The seed a state over the cell ``axes`` reads from ``buffer``, at the cell."""
    return Subroutine(f"{buffer}__seed", axes, Body((Load(("seed",), buffer, tuple(Var(axis.name) for axis in axes)),)), "seed")


def carries(loop: Loop, states: dict[str, State]) -> tuple[State, ...]:
    """The states ``loop`` is the steps of."""
    return tuple(state for state in states.values() if state.step == loop.axis.name)


def read_whole(seed: Subroutine) -> bool:
    """Whether ``seed`` is a buffer or a number: one load or one constant, which a launch reads at any step. Any
    other seed is a value the kernel computes ahead of the first step."""
    return len(seed.body) == 1 and isinstance(seed.body[0], (Load, Assign, Let)) and seed.body[0].defines() == (seed.result,)


def seed_read(state: State, at: tuple[Expression, ...], name: str) -> Statement:
    """The seed of ``state`` at the cell ``at``, bound to ``name``: a load of a buffer or a number, the two seeds a
    kernel reads (the tensor an unrolled loop started from, or a constant)."""
    seed = state.seed
    if not read_whole(seed):
        raise ValueError(f"the seed of {state.name!r} is neither a buffer nor a number")
    (stmt,) = seed.body
    params = dict(zip(seed.params, at, strict=True))
    if isinstance(stmt, Load):
        return Load(names=(name,), input=stmt.input, index=tuple(e.substitute(params) for e in stmt.index))
    return Let(name=name, value=stmt.value)


def carrying_loops(body: Body, states: dict[str, State], outer: tuple[Axis, ...] = ()) -> list[tuple[Loop, tuple[Axis, ...]]]:
    """Every loop of ``body`` that is the steps of one of ``states``, with the free loops outside it."""
    out = []
    for stmt in Body.coerce(body):
        if isinstance(stmt, Loop) and carries(stmt, states):
            out.append((stmt, outer))
        elif isinstance(stmt, Loop):
            out.extend(carrying_loops(stmt.body, states, (*outer, stmt.axis)))
    return out


def stored_states(loop: Loop, outer: tuple[Axis, ...], states: dict[str, State]) -> dict[str, tuple[State, Write]]:
    """The states ``loop`` is the steps of whose value the term stores itself, every step: a plain store of the
    state's value (or an exact copy of it a normalization step named) at the step, the free coordinates outside the
    loop and the cell, with ``0`` where a size-one dim pins the coordinate — the per-step store the roll gives a
    rolled recurrence's state. Such a state needs no buffer of its own: that output holds every step, so the lagged
    read is a read of it one step back (:func:`serial_form`)."""
    fixed = {loop.axis.name, *(axis.name for axis in outer)}
    stmts = tuple(loop.body.iter())
    # A size-one axis the lift bound back holds its one coordinate, as a ``0`` does.
    unit = {s.axis.name for s in stmts if isinstance(s, Loop) and s.axis.extent == 1}
    own = {state.value: state for state in carries(loop, states)}
    copies = {s.name: s.value.name for s in stmts if isinstance(s, Assign) and isinstance(s.value, Var) and s.dtype in (None, F32)}
    out: dict[str, tuple[State, Write]] = {}
    for stmt in stmts:
        if not (isinstance(stmt, Write) and stmt.is_scalar and not stmt.atomic) or stmt.output in states:
            continue
        value = stmt.value
        while value not in own and value in copies:
            value = copies[value]
        if value not in own:
            continue
        state = own[value]
        cells = set(state.cells)
        names = [expression.name for expression in stmt.index if isinstance(expression, Var) and expression.name not in unit]
        plain = all(isinstance(expression, Var) or expression == Literal(0, "int") for expression in stmt.index)
        if plain and len(set(names)) == len(names) and set(names) == fixed | cells:
            out.setdefault(state.name, (state, stmt))
    return out


def _peel(body: Body, states: dict[str, State]) -> tuple[list, list, list[Statement]]:
    """Peel the outer loop chain into placement axes: the parallel loops, and among them the loop over a state's
    steps, which is the kernel's time (returned apart too). A loop whose rounds run in order (``Loop.reads_back``)
    is no parallel loop: it stays a loop of what is left. In a kernel that runs its states itself, nests side by
    side are one loop where they share a batch (``_batched``)."""
    axes, time = [], []
    prefix: list[Statement] = []
    current = list(body)
    own = {write.output for write in body.writes} & {load.input for load in body.loads}
    while True:
        index = 0
        while index < len(current) and isinstance(current[index], (Load, Assign, Init, Let, Select)):
            index += 1
        head, rest = current[:index], current[index:]
        if not states and len(rest) > 1 and (batched := _batched(rest, own)) is not None:
            rest = [batched]
        loop = rest[0] if len(rest) == 1 and isinstance(rest[0], Loop) else None
        # The steps of a state are the kernel's time only where they are its outermost loop: under a parallel loop
        # each of its rounds runs every step.
        stepped = loop is not None and not axes and bool(carries(loop, states))
        if loop is None or ((loop.is_reduce or loop.reads_back) and not stepped):
            return axes, time, prefix + current
        prefix.extend(head)
        axes.append(loop.axis)
        if stepped:
            time.append(loop.axis)
        current = list(loop.body)


def _batched(stmts: list[Statement], own: set[str]) -> Loop | None:
    """``stmts``, nests side by side, as one loop over a batch they share, or ``None``. A batch is a coordinate every
    nest runs in parallel, a loop around every store of the nest, at which each nest stores and loads the kernel's
    own buffers ``own`` (those it stores and loads again) and nowhere else: each takes the cells of the batch's
    position, the same position of a buffer in every nest, at its own coordinate. Its rounds then touch apart cells
    of every buffer, so the nests run one round of the batch after another, each round the nests in order. What
    stands between the top of a nest and its batch loop stores nothing; inside the batch it runs once a round, and
    so does every statement beside the nests, which touches no buffer of the kernel's own.

    A nest may read a batch in groups: a loop over a coordinate that spells a head and its cells in one, whose reads
    of the kernel's own buffers take the head as the coordinate over a group's size. Its loop is a loop over the
    groups around a loop over a group's cells (:func:`_grouped`), and the loop over the groups can be the batch.

    A kernel that runs its recurrences itself keeps each in a nest of its own beside the nests that read it: the
    batch is what makes such a kernel a launch of many blocks."""
    if not own or not all(isinstance(stmt, Loop) or not Body((stmt,)).writes for stmt in stmts):
        return None

    def access(stmt: Statement) -> list:
        return [
            inner
            for inner in Body((stmt,)).iter()
            if isinstance(inner, (Load, Write)) and (inner.input if isinstance(inner, Load) else inner.output) in own
        ]

    def spine(loop: Loop) -> list[Loop]:
        """The loops of a nest a round of its batch may be: down from its top, each around every store."""
        found = []
        while not loop.is_reduce:
            found.append(loop)
            storing = [stmt for stmt in loop.body if Body((stmt,)).writes]
            if len(storing) != 1 or not isinstance(storing[0], Loop):
                break
            loop = storing[0]
        return found

    def places(stmt: Statement, at_batch: Expression) -> frozenset:
        """Where each access of an own buffer in ``stmt`` takes ``at_batch`` as a coordinate: by buffer and position."""
        return frozenset(
            (inner.input if isinstance(inner, Load) else inner.output, at)
            for inner in access(stmt)
            for at, index in enumerate(inner.index)
            if index == at_batch
        )

    def options(nest: Loop) -> list[tuple[Loop, int, frozenset]]:
        """Each loop of ``nest``'s spine a round may be, with the group it reads the batch in (``1``: by its own
        coordinate) and where it does."""
        found = []
        for loop in spine(nest):
            name, extent = loop.axis.name, loop.axis.extent
            found.append((loop, 1, places(nest, Var(name))))
            groups = {
                index.right.value
                for inner in access(nest)
                for index in inner.index
                if isinstance(index, BinaryExpression) and index.op == "/" and index.left == Var(name) and isinstance(index.right, Literal)
            }
            if extent.is_static and not loop.reads_back:
                found.extend(
                    (loop, group, places(nest, BinaryExpression("/", Var(name), Literal(group, "int"))))
                    for group in sorted(groups)
                    if group > 1 and extent.as_static() % group == 0
                )
        return found

    # A loop of a nest that holds nests side by side holds their batch first: the chunk loop around a chunk's
    # outputs and its state's step.
    stmts = [_inner_batched(stmt, own) if isinstance(stmt, Loop) else stmt for stmt in stmts]
    nests = [stmt for stmt in stmts if Body((stmt,)).writes]
    if any(access(stmt) for stmt in stmts if not any(stmt is nest for nest in nests)):
        return None
    candidates = [options(nest) for nest in nests]
    for first in candidates[0]:
        chosen, taken = {0: first}, set(first[2])
        while len(chosen) < len(nests) and taken:
            grown = False
            for at, choices in enumerate(candidates):
                found = [choice for choice in choices if at not in chosen and choice[2] & taken]
                if len(found) == 1:
                    chosen[at] = found[0]
                    taken |= found[0][2]
                    grown = True
            if not grown:
                break
        extents = {loop.axis.extent if group == 1 else Dim(loop.axis.extent.as_static() // group) for loop, group, _ in chosen.values()}
        if len(chosen) < len(nests) or len(extents) != 1:
            continue
        split = {at: _grouped(nests[at], loop, group) for at, (loop, group, _) in chosen.items()}
        # Every access of an own buffer at a batch position takes the batch of its nest, and every store keeps the
        # rounds apart (:func:`_apart`).
        legal = all(
            all(
                inner.index[at] == Var(outer.axis.name)
                for inner in access(nest)
                for buffer, at in taken
                if (inner.input if isinstance(inner, Load) else inner.output) == buffer
            )
            and all(_apart(nest, write, outer.axis.name) for write in Body((nest,)).writes)
            for nest, outer in split.values()
        )
        if not legal:
            continue
        grouped = {id(nests[at]): nest for at, (nest, _) in split.items()}
        placed = [grouped.get(id(stmt), stmt) for stmt in stmts]
        batched = _sunk(_rounds(placed, [nest for nest, _ in split.values()], dict(enumerate(outer for _, outer in split.values()))), own)
        if batched is not None:
            return batched
    return None


def _sunk(batched: Loop, own: set[str]) -> Loop | None:
    """``batched`` with every value of a round that reads a buffer of the kernel's own computed again inside each loop
    of the round that reads it, or ``None`` where a statement that is no loop reads one. A round's values stand ahead
    of its stores in the term, and a store of the kernel's own buffer ahead of the loops that load it
    (``in_store_order``): a value of the round that read one would read it before the round stored it, like the last
    step of a state that a nest after the steps reads once a round."""
    reading: dict[str, Statement] = {}
    kept: list[Statement] = []
    for stmt in batched.body:
        uses = Body((stmt,)).ssa_uses
        if isinstance(stmt, Loop):
            needed = [value for name, value in reading.items() if name in _reached(uses, reading)]
            kept.append(stmt.replace(body=Body((*dict.fromkeys(needed), *stmt.body))) if needed else stmt)
        elif any(load.input in own for load in Body((stmt,)).loads) or uses & reading.keys():
            if Body((stmt,)).writes:
                return None
            reading.update(dict.fromkeys(stmt.defines(), stmt))
        else:
            kept.append(stmt)
    return batched.replace(body=Body(tuple(kept)))


def _reached(uses: set[str], values: dict[str, Statement]) -> set[str]:
    """The names of ``values`` that ``uses`` reaches, through the values that define them."""
    found, frontier = set(), set(uses) & values.keys()
    while frontier:
        found |= frontier
        frontier = {name for value in frontier for name in Body((values[value],)).ssa_uses} & values.keys() - found
    return found


def _grouped(nest: Loop, loop: Loop, group: int) -> tuple[Loop, Loop]:
    """``nest`` with ``loop``, a loop of it, read in groups of ``group`` cells: a loop over the groups around a loop
    over a group's cells, the coordinate ``group * outer + cell`` and every read of it by the group folded to the
    outer coordinate. Returns the nest and the loop over the groups; a group of one is the loop itself."""
    name = loop.axis.name
    if group == 1:
        return nest, loop
    taken = {axis.name for stmt in Body((nest,)).iter() for axis in stmt.bound_axes()}
    outer = Axis(next(f"{name}_{n}" for n in count() if f"{name}_{n}" not in taken), Dim(loop.axis.extent.as_static() // group))
    ctx = SimplifyCtx(ranges={outer.name: Interval(0, outer.extent.as_static() - 1), name: Interval(0, group - 1)})
    spread = Sigma({name: BinaryExpression("+", BinaryExpression("*", Literal(group, "int"), Var(outer.name)), Var(name))}, ctx)
    cells = loop.replace(axis=Axis(name, Dim(group)), body=Body(tuple(stmt.rewrite({}, spread) for stmt in loop.body)))
    groups = Loop(outer, Body((cells,)))

    def within(stmt: Statement) -> Statement:
        if stmt is loop:
            return groups
        if not stmt.nested():
            return stmt
        return stmt.with_bodies(tuple(Body(tuple(within(child) for child in body)) for body in stmt.nested()))

    return within(nest), groups


def _apart(nest: Loop, write: Write, batch: str) -> bool:
    """Whether ``write``, a store of ``nest``, keeps two rounds of ``batch`` apart: an entry of its index is the
    batch, or a coordinate the batch is the group of, ``c * batch`` and less than ``c`` more, by the loops of the
    nest."""
    ranges = {
        axis.name: Interval(0, axis.extent.as_static() - 1)
        for stmt in Body((nest,)).iter()
        for axis in stmt.bound_axes()
        if axis.extent.is_static
    }
    for index in write.index:
        if index == Var(batch):
            return True
        found = affine_form(index, index.free_vars())
        group = None if found is None else found[1].get(batch)
        if isinstance(group, int) and group > 1:
            if BinaryExpression("/", index, Literal(group, "int")).simplify(SimplifyCtx(ranges=ranges)) == Var(batch):
                return True
    return False


def _inner_batched(loop: Loop, own: set[str]) -> Loop:
    """``loop`` with the nests side by side in it, at any depth, each one loop over the batch they share
    (``_batched``)."""
    if loop.is_reduce:
        return loop
    stmts = [_inner_batched(stmt, own) if isinstance(stmt, Loop) else stmt for stmt in loop.body]
    storing = [stmt for stmt in stmts if Body((stmt,)).writes]
    if len(storing) > 1 and (batched := _batched(stmts, own)) is not None:
        stmts = [batched]
    return loop.with_bodies((Body(tuple(stmts)),))


def _rounds(stmts: list[Statement], nests: list[Loop], chosen: dict[int, Loop]) -> Loop:
    """``stmts`` as one loop over the batch ``chosen`` names a loop of each nest of: each nest without that loop, its
    coordinate the batch's."""
    batch = chosen[0].axis

    def without(stmt: Statement, loop: Loop) -> tuple[Statement, ...]:
        if stmt is loop:
            return tuple(loop.body)
        if not stmt.nested():
            return (stmt,)
        return (stmt.with_bodies(tuple(Body(tuple(inner for child in body for inner in without(child, loop))) for body in stmt.nested())),)

    out: list[Statement] = []
    for stmt in stmts:
        at = next((at for at, nest in enumerate(nests) if nest is stmt), None)
        if at is None:
            out.append(stmt)
            continue
        loop = chosen[at]
        name = loop.axis.name
        out.extend(inner.rename(lambda each, name=name: batch.name if each == name else each) for inner in without(stmt, loop))
    return Loop(batch, Body(tuple(out)))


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


def lift_loop_op(op: LoopOp, *, body: Body | None = None) -> TileOp:
    """Peel free axes and lift the complete remaining nest of ``op`` written out as one Fold tree.

    ``body`` lifts a rewritten spelling of ``op``'s program instead of the stored one. Constructing
    a ``LoopOp`` around such a spelling would not preserve it — Loop-IR normalization is what drops
    a size-one free axis, so the one caller that restores one (``_row``) hands its body here.
    """
    with binding_extents(name for tensor in op.inputs.values() for dim in tensor.shape for name in dim.expression.free_vars()):
        return _lift_loop_op(op, body)


def peeled_steps(body: Body) -> tuple[dict[str, State], list, list, list]:
    """The storing kernel of ``body`` peeled (``_peel``): the states it carries from launch to launch, its placement
    axes, the one among them that is the steps of those states, and what is left under them.

    A kernel is launched once a step where it is the steps of its states and nothing else: one outermost loop is the
    steps of every state, and each state holds floats (``_in_floats``) and starts from a buffer or a number, which a
    launch reads at any step (``read_whole``). That loop is the kernel's serial axis. Any other kernel runs its steps
    itself, each a loop of what is left, among its other statements: a state is then a buffer of the kernel's own
    that holds its seed in its first slot (``seeded``), and the kernel carries nothing between launches."""
    plain, states = stored_form(body)
    free, serial, cell = _peel(plain, states)
    launched = (
        serial and _in_floats(plain, states) and all(state.step == serial[0].name and read_whole(state.seed) for state in states.values())
    )
    if states and not launched:
        # The normal form places what the seeds brought in: a value of no loop ahead of every loop.
        plain = written_out(seeded(plain, {name: state.seed for name, state in states.items()})[0])
        states = {}
        free, serial, cell = _peel(plain, states)
    return states, free, serial, cell


def _lift_loop_op(op: LoopOp, body) -> TileOp:
    states, free, serial, cell = peeled_steps(op.written_out().body if body is None else Body.coerce(body))
    edges, stmts = lift_body(cell, tuple(free))
    split = extract_output_specs(stmts)
    if split is None:
        raise ValueError("Loop IR effects cannot be represented as output specifications")
    body, output_specs = split
    output_specs = tuple(
        replace(spec, seed=states[spec.write.output].seed if spec.write.output in states else None) for spec in output_specs
    )
    raw = _raw_loops(Body(body))
    if raw:
        axes = ", ".join(inner.axis.name for inner in raw)
        raise ValueError(f"total lift left raw inner loops: {axes}")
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
    axes.update((axis.name, axis) for spec in output_specs for axis in spec.sweep)  # a renamed sibling sweep
    return TileOp(
        op=Fold(operands=edges, lift=lift),
        place=Placement(free=tuple(axis for axis in free if axis not in serial), serial=tuple(serial)),
        axes=tuple(axes.values()),
        inputs=dict(op.inputs),
        output_specs=output_specs,
    )


def carried_program(op):
    """The one loop ``op`` runs a recurrence's steps in, as ``(loop, state, owned cells)``, read off the storing
    kernel (``stored_in_place``) of the Loop IR of the first op of its rewrite chain that holds one — or ``None``
    where the loop is none shared storage can hold: several states, an atomic store, a per-step output off the
    state's own cells."""
    for source in op.source_chain():
        if not isinstance(source, TileOp) or source.op is None:
            continue
        body, states = carried(source)
        loops = [s for s in body.iter() if isinstance(s, Loop) and carries(s, states)]
        if not loops:
            continue
        if len(loops) != 1 or len(states) != 1:
            return None
        loop = loops[0]
        if any(not isinstance(s, (Loop, Let, Load, Assign, Select, Accum, Write)) for s in loop.body.iter()):
            return None
        (state,) = states.values()
        if any(s.atomic for s in loop.body.iter() if isinstance(s, Write)):
            return None
        # A store keeps every step, at the step and the cells, or the cells alone: the state the loop ends with.
        # The cells may stand in any order in it: a store is at its own index.
        cells, step = sorted(state.cells), loop.axis.name
        if any(
            sorted(e.name for e, n in zip(s.index, source.outputs[s.output].shape, strict=True) if n != 1 and isinstance(e, Var))
            not in (sorted((step, *cells)), cells)
            or any(not isinstance(e, Var) for e, n in zip(s.index, source.outputs[s.output].shape, strict=True) if n != 1)
            for s in loop.body.iter()
            if isinstance(s, Write) and s.output not in states
        ):
            return None
        # The batch is what the step repeats over (``state_cells``), wherever it stands in the state's store.
        return loop, state, state_cells(source.op, loop.body, state.store, states).batch
    return None


def shared_state(op, program) -> tuple[str, tuple[int, ...], tuple[int, ...]] | None:
    """The buffer the serial kernel ``op`` keeps its carried state in, the static shape of the state's cells that are
    no batch, in the order of the state's store, and the dimension of the buffer each of them stands at; or ``None``.
    The buffer is the port the lift added, laid out as the state's store, or the output the term stores the state
    into itself, laid out as that store's own index. Its two padded copies are what shared storage holds
    (:func:`shared_state_bytes`)."""
    loop, carry, batch = program
    written = {s.output for s in loop.body.iter() if isinstance(s, Write) and s.output != carry.name}
    ports, index = [name for name in op.outputs if name not in written], tuple(e for e in carry.store.index if isinstance(e, Var))
    if not ports and carry.name in (stored := stored_states(loop, (), {carry.name: carry})):
        ports, index = [stored[carry.name][1].output], stored[carry.name][1].index
    if len(ports) != 1 or len(index) != len(op.outputs[ports[0]].shape):
        return None
    tensor = op.outputs[ports[0]]
    stands = {entry.name: dim for dim, entry in enumerate(index) if isinstance(entry, Var)}
    places = tuple(stands[name] for name in carry.cells if name not in batch)
    dimensions = tuple(tensor.shape[dim] for dim in places)
    if not dimensions or any(not n.is_static for n in dimensions):
        return None
    return ports[0], tuple(n.as_static() for n in dimensions), places


def shared_state_bytes(shape: tuple[int, ...], dtype, copies: int = 2) -> int:
    """Shared memory ``copies`` buffers of a state of ``shape`` take, each row padded by one column."""
    return copies * prod(shape[:-1]) * (shape[-1] + 1) * dtype.nbytes


def block_positions(indices, block: Collection[str]) -> tuple[int, ...] | None:
    """The positions of a buffer's index that the ``block`` coordinates fill, the same in each of ``indices`` (every
    store and load of the buffer), or ``None`` where an access reaches a cell another block stores: it spells a
    ``block`` coordinate anywhere else. Dropped, the rest of the index is the cells one block holds alone."""
    first = indices[0]
    positions = tuple(at for at, entry in enumerate(first) if isinstance(entry, Var) and entry.name in block)
    for index in indices:
        for at, entry in enumerate(index):
            if (entry != first[at]) if at in positions else bool(set(entry.free_vars()) & set(block)):
                return None
    return positions


def own_shared_shapes(tile: TileOp) -> dict[str, tuple[int, ...]] | None:
    """For a kernel that runs its states itself, a cell of its free axes a block (a sweep width): each of its own
    buffers (:attr:`TileOp.own_buffers`) by the static shape of the cells one block holds, the positions its free
    axes fill dropped (:func:`block_positions`). ``None`` where a block reaches another's cells or a shape is
    symbolic: shared memory cannot hold those buffers."""
    if tile.place.serial or tile.carries or not tile.own_buffers:
        return None
    free = {axis.name for axis in tile.place.free}
    loads = list(loaded_buffers(tile.op))
    shapes = {}
    for name in tile.own_buffers:
        indices = [spec.write.index for spec in tile.output_specs if spec.write.output == name]
        indices += [load.index for load in loads if load.input == name]
        positions = block_positions(indices, free)
        held = [dim for at, dim in enumerate(tile.outputs[name].shape) if positions is not None and at not in positions]
        if positions is None or not held or any(not dim.is_static for dim in held):
            return None
        shapes[name] = tuple(dim.as_static() for dim in held)
    return shapes


def state_port(tile: TileOp, state: str, prefix: str, declared: Collection[str] = ()) -> str:
    """The buffer the node of ``tile`` keeps ``state`` in, one of the kernel's own buffers (``TileOp.own_buffers``),
    named under ``prefix`` by its place among those the node has no buffer for yet: a recurrence's name is its
    content's, which a piece that carries the same state with another step does not share. The node's buffers are
    the tile's outputs, or ``declared`` where the tile is not bound to its node yet."""
    ported = [name for name in tile.own_buffers if name not in declared and name not in tile.outputs]
    return f"{prefix}__state{ported.index(state)}"


def node_ports(tile: TileOp) -> tuple[str, ...]:
    """The node's buffers that keep the kernel's own buffers, once ``tile`` is bound to its node: those no store of
    the term names, in the order the node took them."""
    written = {spec.write.output for spec in tile.output_specs}
    return tuple(name for name in tile.outputs if name not in written)


def own_ports(tile: TileOp, prefix: str) -> dict[str, str]:
    """Each buffer of the kernel's own that its node keeps in a port, and that port (:func:`node_ports`), or a name
    under ``prefix`` where ``tile`` is bound to no node. Read off the node, never named again from it: a node is
    named after its first output, which a cut may hand to another piece than the one that named the ports. A state
    the kernel already stores every step itself (:func:`stored_states`) has no port."""
    plain, states = carried(tile)
    stored = {name for loop, above in carrying_loops(plain, states) for name in stored_states(loop, above, states)}
    owned = [name for name in tile.own_buffers if name not in stored and name not in tile.outputs]
    return dict(zip(owned, node_ports(tile) or [state_port(tile, name, prefix) for name in owned], strict=True))


def _cells(cell: tuple[Expression, ...], at: tuple[Expression, ...]) -> tuple[Expression, ...]:
    """The entries of ``at`` at the cells of a state's store at ``cell``: those it spells by a coordinate."""
    return tuple(here for entry, here in zip(cell, at, strict=True) if isinstance(entry, Var))


def serial_form(tile: TileOp, prefix: str) -> TileOp:
    """A kernel that carries a state as the classic schedule realizes it: one launch per step, in order, each
    reading the previous launch's stores, with every state a buffer the kernel owns. The buffer keeps every step,
    indexed by the step and the cell: the port the lift added (:func:`own_ports`), or, for a state the kernel
    already stores that way every step (:func:`stored_states`), that output. A load of the state becomes a load of
    the buffer one step back, the seed where there is no step before the first, and the state's update a write of
    its value at this step. Nothing of the step's own algebra changes: the term is the same step over ordinary
    slabs, and its source is the carrying kernel, which the register schedule reads."""
    if not tile.own_buffers:
        return tile
    plain, states = carried(tile)
    port = own_ports(tile, prefix)
    # A buffer of the kernel's own that is no state it carries between launches is stored and loaded in one launch,
    # as the term says: it only takes the name of the node's buffer.
    kept = {name: buffer for name, buffer in port.items() if name not in states}
    if not states:
        return _renamed(tile, kept, tile) if kept else tile
    (time,) = tile.place.serial
    step = Var(time.name)
    # Spelled as the normal form spells it: the shared-memory storage finds the first step by this test.
    after_first = BinaryExpression("<", Literal(0, "int"), step)
    previous = TernaryExpression(after_first, step - Literal(1, "int"), Literal(0, "int"))
    stored = {
        name: write for loop, above in carrying_loops(plain, states) for name, (_, write) in stored_states(loop, above, states).items()
    }

    def read(load: Load) -> tuple[Load, Statement, Select]:
        carry, at = states[load.input], load.index[1:]
        if load.input in stored:
            write = stored[load.input]
            cells = {cell.name: here for cell, here in zip(carry.cell, at, strict=True) if isinstance(cell, Var)}
            buffer, index = write.output, tuple(expression.substitute({time.name: previous, **cells}) for expression in write.index)
        else:
            # The port is indexed by the step and the cells: a size-one dim the state spells ``0`` has none.
            buffer, index = port[load.input], (previous, *_cells(carry.cell, at))
        held, seed = f"{load.name}__prev", f"{load.name}__seed"
        seeded = seed_read(carry, at, seed)
        chosen = Select(name=load.name, branches=(SelectBranch(held, after_first), SelectBranch(seed, Literal(True, "bool"))))
        return Load(names=(held,), input=buffer, index=index), seeded, chosen

    done: dict[int, Fold] = {}

    def ported(node: Fold) -> Fold:
        if id(node) not in done:
            slab = node.as_slab()
            if slab is not None and slab.load.input in states:
                held, seeded, chosen = read(slab.load)
                edges = tuple(Fold.slab(stmt) for stmt in (held, seeded) if isinstance(stmt, Load))
                body = Body(stmt for stmt in (seeded, chosen) if not isinstance(stmt, Load))
                params = tuple(name for edge in edges for name in edge.exposes)
                done[id(node)] = Fold(operands=edges, lift=Lambda.closing(params, body, (slab.load.name,)))
            else:
                operands = tuple(ported(edge) for edge in node.operands)
                inline = [stmt for stmt in node.lift.body if isinstance(stmt, Load) and stmt.input in states]
                body = node.lift.body.map(lambda stmt: read(stmt) if any(stmt is load for load in inline) else stmt)
                changed = bool(inline) or any(new is not old for new, old in zip(operands, node.operands, strict=True))
                lift = Lambda.closing(node.lift.params, body, node.lift.results) if inline else node.lift
                done[id(node)] = node.replace(operands=operands, lift=lift) if changed else node
        return done[id(node)]

    def store(spec):
        if spec.seed is None:
            return (spec,)
        if spec.write.output in stored:
            return ()
        index = (spec.write.index[0], *_cells(spec.write.index[1:], spec.write.index[1:]))
        return (replace(spec, write=spec.write.replace(output=port[spec.write.output], index=index), seed=None),)

    specs = tuple(kept for spec in tile.output_specs for kept in store(spec))
    return _renamed(replace(tile, op=ported(tile.op), output_specs=specs), kept, tile)


def _renamed(tile: TileOp, buffers: dict[str, str], source: TileOp) -> TileOp:
    """``tile`` with each buffer of ``buffers`` under its new name, in every load of the term and every store: a
    form of the kernel ``source``."""
    done: dict[int, Fold] = {}

    def named(stmt: Statement) -> Statement:
        return stmt.replace(input=buffers[stmt.input]) if isinstance(stmt, Load) and stmt.input in buffers else stmt

    def over(node: Fold) -> Fold:
        if id(node) not in done:
            operands = tuple(over(edge) for edge in node.operands)
            body = node.lift.body.map(named)
            changed = body != node.lift.body or any(new is not old for new, old in zip(operands, node.operands, strict=True))
            lift = node.lift if body == node.lift.body else Lambda.closing(node.lift.params, body, node.lift.results)
            done[id(node)] = node.replace(operands=operands, lift=lift) if changed else node
        return done[id(node)]

    specs = tuple(replace(spec, write=spec.write.rename_buffers(buffers)) for spec in tile.output_specs)
    return replace(tile, op=over(tile.op), output_specs=specs, source=source)


def scheduled_form(tile: TileOp, prefix: str) -> TileOp:
    """The term the classic schedule addresses and the kernel lowering reads: the serial form of a kernel that
    carries a state (:func:`serial_form`, its buffers named under ``prefix``), each block of a partition walking
    from zero and each range stated of the axis as a tier walks it (``TileOp.scheduled``). Every reader of a
    kernel's schedule sites takes the kernel through here."""
    return serial_form(tile, prefix).scheduled()


__all__ = [
    "State",
    "carried",
    "as_recurrences",
    "buffer_seed",
    "carried_program",
    "carries",
    "carrying_loops",
    "fold_from_loop",
    "lift_body",
    "lift_loop_op",
    "node_ports",
    "own_ports",
    "scheduled_form",
    "seed_read",
    "state_port",
    "serial_form",
    "stored_form",
    "stored_states",
]
