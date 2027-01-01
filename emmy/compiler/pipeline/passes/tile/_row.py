"""Restore the contraction row a size-one output dimension carries.

Loop-IR normalization inlines every size-one free axis as ``Literal(0)`` — the coordinate is
constant, so the loop is not iteration. For a contraction that leaves the term with no free axis
of its own, though, the dropped coordinate was its ROW: what remains shares every coordinate with
the operand it is contracted against, and a B that moves with the row it multiplies is no slab per
tile (:meth:`TileOp.contracts`), so the whole family falls to the per-cell tier. Decode attention
is the standing instance — one query per head reduces ``q[0, h, 0, d]`` against the whole key set,
and every output channel then re-runs the score's own contraction.

Binding the coordinate back as an extent-one axis costs the term nothing and hands the tiers a row.
The per-cell choices stay exactly what they were — the catalog offers them beside the fragment ones
— so this widens the schedule space rather than choosing inside it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Expression, Literal, Var, affine_form
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import recurrences
from emmy.compiler.ir.pure import Fold
from emmy.compiler.ir.pure.fold import EXTENTS, binding_extents
from emmy.compiler.ir.schedule.choices import Stage, Tile, Work
from emmy.compiler.ir.schedule.classic import ClassicProblem
from emmy.compiler.ir.schedule.classic.schedule import classic_state_keys
from emmy.compiler.ir.schedule.classic.sites import site_offers
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Body, Load, Loop, Statement, Write, loops_shared
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import UnbindableProjection, output_regions
from emmy.compiler.ir.tile.path import sites
from emmy.compiler.pipeline.passes.tile._free_axes import canonical_free_axes
from emmy.compiler.pipeline.passes.tile._fromloop import (
    in_fewest_slots,
    lift_loop_op,
    own_ports,
    own_shared_shapes,
    ported,
    running_sums,
    shared_state_bytes,
)
from emmy.compiler.pipeline.passes.tile._twist import rewrite_twisted
from emmy.compiler.structural import form
from emmy.compiler.wire import formed_from, symbolic_bindings

ROW_AXIS = "_row"


def rowless(tile: TileOp) -> bool:
    """Whether some contraction shares a coordinate with its B and owns no free axis."""
    return any((view := node.as_contraction()) is not None and not view.left_axes for node in tile.views)


def _unit_positions(body: Body, shapes: Mapping) -> tuple[int, ...]:
    """Right-aligned positions where every buffer ``body`` stores carries a size-one dimension, read off ``shapes``:
    a program's loop op and a bare nest a cut is forming answer alike, so a piece binds the row its stored
    definition binds when it is lifted again.

    Right alignment is the broadcast correspondence the elementwise lifting already used when it
    turned these dimensions into ``Literal(0)``, so reading it back needs no other agreement.
    """
    shapes = [shapes[name] for name in dict.fromkeys(write.output for write in body.iter_of_type(Write)) if name in shapes]
    if not shapes:
        return ()
    depth = min(len(shape) for shape in shapes)
    return tuple(
        -offset for offset in range(1, depth + 1) if all(shape[-offset].is_static and shape[-offset].as_static() == 1 for shape in shapes)
    )


def _bind(body: Body, axis: Axis, position: int, shapes: dict) -> Body:
    """Substitute ``axis`` for the constant coordinate at ``position`` of every aligned buffer."""

    def rebind(stmt: Statement) -> Statement:
        buffer, index = (
            (stmt.input, stmt.index) if isinstance(stmt, Load) else (stmt.output, stmt.index) if isinstance(stmt, Write) else (None, None)
        )
        if buffer is None or buffer not in shapes:
            return stmt
        shape = shapes[buffer]
        if len(index) != len(shape) or -position > len(shape):
            return stmt
        dim = shape[position]
        if not (dim.is_static and dim.as_static() == 1) or index[position] != Literal(0, "int"):
            return stmt
        replaced = list(index)
        replaced[position] = Var(axis.name)
        return stmt.replace(index=tuple(replaced))

    return body.map(rebind)


def row_bound_body(op: LoopOp, position: int, name: str, shapes: Mapping) -> Body:
    """``op``'s body with the coordinate at ``position`` bound as one extent-one free axis."""
    axis = Axis(name=name, extent=1)
    return Body((Loop(axis=axis, body=_bind(Body.coerce(op.body), axis, position, shapes)),))


def binds_the_row(tile: TileOp, name: str) -> bool:
    """Whether ``name`` is the OWN free axis of some contraction — the row it was missing.

    Stated of the named axis rather than of the tile, because a contraction reorients: asking only
    whether some term now has a left axis accepts a binding that gave it to the other side, and a
    row an operand does not read is exactly the shape this module exists to stop producing.
    """
    return any((view := node.as_contraction()) is not None and name in view.left_axes for node in tile.views)


def row_candidates(op: LoopOp, tile: TileOp, shapes: Mapping) -> tuple[int, ...]:
    """The output positions worth binding: none unless a contraction is missing its row ENTIRELY.

    A placement that already carries an extent-one free axis has been served by
    ``_implicit_unit_row``, which proves the row from the stores and announces it without binding.
    That is the weaker statement, but it is the only one available where there is nothing to bind
    into — a matvec whose A is a bare vector — and rebinding those terms costs them the schedule
    they had: the reshaped-output matvec loses its TMA store descriptor and falls off the mma tier.
    So the two readings divide by what the term can support, and this one yields.
    """
    unit = any(axis.extent.is_static and axis.extent.as_static() == 1 for axis in tile.place.free)
    # The batched-matvec unit row is only placement geometry. A size-one output
    # coordinate may still bind into A, which gives the contraction its own row.
    batched_unit = any(axis.name == "_um" for axis in tile.place.free) and any(
        (view := node.as_contraction()) is not None and not view.left_axes and tile.batch_axes(node) for node in tile.views
    )
    if unit and not batched_unit:
        return ()
    return _unit_positions(Body.coerce(op.body), shapes) if rowless(tile) else ()


def io_shapes(op) -> dict:
    """The shape of every buffer ``op`` reads or writes, by name."""
    return {name: tensor.shape for name, tensor in {**op.inputs, **op.outputs}.items()}


def lift_kernel(loop: LoopOp, *, shapes: Mapping | None = None, launched: bool = False, used: bool = False) -> TileOp | None:
    """One kernel formed from its program, a fused region and a piece alike: its free coordinates canonical over the
    buffer ``shapes`` (``loop``'s own io by default), the complete nest as one Fold tree, then, for a contraction
    that owns no free axis, its size-one row bound back so a tier has a row to tile. Every question reads ``shapes``,
    so a bare nest a cut is forming binds the row its stored definition binds when the lift takes it back: the piece
    and its stored definition are one kernel with one identity. ``launched`` forms it as one step of its states
    instead, and ``used`` as a schedule reads its states (``_fromloop.peeled_steps``), ``None`` where it has no such form:
    a realization of the kernel, never a kernel.
    The kernel keeps ``loop`` as the program it was formed from (``wire.formed_from``). Its own loops bind every
    coordinate of ``loop``, so a name it reads free is a size the launch binds, whoever asks and with no compile around."""
    with binding_extents(loop.body.free):
        given, shapes = loop, io_shapes(loop) if shapes is None else shapes
        # The kernel is read with its subroutines written out, each computed where it is read. Fusion stands the nests of a
        # region side by side: every loop they may share they share here, so the grid is the loops around all of them, and
        # two folds over one range are one fold with two states.
        # A running sum is a fold by then. A kernel with a recurrence joins its nests once its states are buffers, whose
        # loads say what waits (``seeded``).
        loop = loop.written_out()
        summed, _ = running_sums(loop.body)
        if shares := not recurrences(summed):
            loop = replace(loop, body=loops_shared(summed))
        if (body := canonical_free_axes(loop.body, shapes)) is not None:
            # A loop over every cell of a matrix is its rows and its columns by now, and a sum of a row leaves the columns.
            loop = replace(loop, body=loops_shared(body) if shares else body)
        tile = lift_loop_op(loop, launched=launched, used=used)
        if tile is None:
            return None
        # A contraction that owns no free axis has no row for any tier to tile. Its row is a size-one
        # output dimension Loop-IR normalization inlined; bound back, the term keeps every per-cell
        # choice it had and gains the fragment ones beside them.
        # The row binds where the kernel it forms still stores every output: a store the row reaches in a region whose
        # term never reads it (a q norm's contraction beside a k norm's that reads flat workspaces) has no loop of the
        # term binding it, and the term's lowering refuses that store.
        for position in row_candidates(loop, tile, shapes):
            bound = lift_loop_op(loop, body=row_bound_body(loop, position, ROW_AXIS, shapes), launched=launched, used=used)
            if bound is not None and binds_the_row(bound, ROW_AXIS) and (stores := _stores(bound)) is not None and stores == _stores(tile):
                return _in_scope(replace(bound, loop=given))
        return _in_scope(replace(_store_ordered(tile), loop=given))


def _in_scope(tile: TileOp) -> TileOp:
    """``tile``, whose lowered body binds every name ahead of each statement that reads it, in a scope around it. Loop IR
    lets a name of one definition be read ahead of it, but the lift writes the order a card runs, so here such a read
    is a compiler fault. The states of a recurrence are buffers in this body. A term whose lowering refuses a store has
    no body to check: whoever lowers it takes the refusal."""
    try:
        body = tile.stored_body
    except ValueError:
        return tile
    # A size of the program is bound by the launch, whether or not a buffer or a loop of this kernel has it.
    outside = tile.extents | EXTENTS.get()
    if unbound := [(stmt, name) for stmt, name in body.unbound_reads() if name not in outside]:
        (stmt, name), *more = unbound
        # No refusal, which a cut or a restamp that tries one would pass over.
        raise RuntimeError(
            f"the lift of the kernel that stores {', '.join(dict.fromkeys(body.buffers[1]))} reads {name!r} where nothing ahead binds it: "
            f"`{stmt}` ({len(more)} more such reads)"
        )
    return tile


def schedule_terms(tile: TileOp, ctx, prefix: str) -> tuple[ClassicProblem, ...]:
    """The terms the classic schedule offers ``tile`` on, each scheduled (``TileOp.scheduled``) and as the problem of
    its catalog on ``ctx``'s card: no row, under the widest precision policy. The first is the kernel as
    it is, each buffer of its own its node's port (``_fromloop.own_ports``, named under ``prefix`` where ``tile`` is
    bound to no node), its steps run in one launch: direct keeps a buffer in global memory, ``d1/smem`` in each
    block's shared memory. Where its steps are an outermost loop every launch can read a step back, the second is the
    kernel launched once a step (:func:`launched`): ``serial`` keeps each state in global memory, read one launch
    back, and ``d1/reg`` in register fragments, which the lowering reads off the term of one step."""
    run = _form(tile, used=True)
    if run is None or set(run.own_buffers) != set(tile.own_buffers):
        run = tile  # a state every read of which finds its seed is none, and the row spells its storage all the same
    assert run.own_buffers == tile.own_buffers, "a form of a kernel stores its buffers in the kernel's order"
    lifted = replace(ported(run, own_ports(tile, prefix)), source=tile)
    shared = _shared_bytes(lifted, ctx)
    stages = (Stage.direct(), *((Stage(transport="smem"),) if shared else ()))
    terms = [(lifted, {"state_stages": stages, "state_bytes": shared})]
    if (once := launched(tile, prefix)) is not None:
        tiles = _resident_tiles(once, ctx)
        stages = (Stage(transport="serial"), *((Stage(transport="reg"),) if tiles else ()))
        terms.append((once, {"state_stages": stages, "state_tiles": tiles}))
    return tuple(
        ClassicProblem(scheduled, ctx, allow_f32_as_bf16=True, **states)
        for term, states in terms
        if isinstance((scheduled := term.scheduled()).op, Fold)
    )


def _shared_bytes(tile: TileOp, ctx) -> dict[str, int]:
    """The buffers of ``tile``'s own a block's shared memory has room for, each beside nothing else, by route, and the
    bytes each takes: at the cells one block holds (:func:`own_shared_shapes`), a state in the slots one launch needs
    (:func:`in_fewest_slots`). What only the lowered kernel shows is the kernel lowering's to decline."""
    if not tile.own_buffers:
        return {}
    shapes = own_shared_shapes(in_fewest_slots(tile)[0])
    sizes = {name: shared_state_bytes(shape, tile.outputs[name].dtype) for name, shape in shapes.items()}
    routes = zip(tile.own_buffers, tile.state_routes, strict=True)
    return {route: sizes[name] for name, route in routes if sizes.get(name, ctx.max_dynamic_smem + 1) <= ctx.max_dynamic_smem}


def _resident_tiles(tile: TileOp, ctx) -> tuple[Tile, ...]:
    """The fragment geometries registers may hold ``tile``'s state in on this card: per atom whose operands the
    state's accumulator fragments can be (a 16-bit one, or a TF32 one, which reads the f32 state as it is), the
    geometry the state's columns give. Offered on the state's shape alone
    (:attr:`TileOp.resident_state`); a step the fragments cannot evaluate declines the row where it is lowered."""
    from emmy.compiler.dtype import BF16, F16, F32  # noqa: PLC0415
    from emmy.compiler.ir.atom import ATOM_REGISTRY, atoms_for  # noqa: PLC0415

    if tile.resident_state is None:
        return ()
    columns = tile.axis_of(tile.resident_state.col).extent.as_static()
    names = dict.fromkeys(name for dtype in (F16, BF16, F32) for acc in (F32, dtype) for name in atoms_for(dtype, acc=acc, ctx=ctx))
    return tuple(
        Tile.parse(f"{atom.name}/f1x{columns // atom.atom_n}/k{period}", Work.parse("w1x1"))
        for atom in (ATOM_REGISTRY[name] for name in names)
        if atom.resident_operands and columns % atom.atom_n == 0
        for period in (2, 4, 8)
    )


def pinned_terms(terms: tuple[ClassicProblem, ...], row: Mapping[str, str]) -> tuple[ClassicProblem, ...]:
    """The terms of ``terms`` (:func:`schedule_terms`) a ``row`` of knobs can schedule: those whose states may take
    the storage the row names for them at their keys; every term where the row names none."""

    def takes(term: ClassicProblem) -> bool:
        named = [row[key] for key in classic_state_keys(term.tile) if key in row]
        return all(storage in {stage.spell() for stage in term.state_stages} for storage in named)

    return tuple(term for term in terms if takes(term)) or terms


def launched(tile: TileOp, prefix: str) -> TileOp | None:
    """``tile``, a kernel that runs the steps of its states itself, as one launch a step: the kernel it is formed from
    lifted as one step (:func:`lift_kernel`), each state the port the node keeps it in (``_fromloop.ported``, the
    ports named under ``prefix`` where ``tile`` is bound to no node). ``None`` where the steps are no outermost loop
    of the kernel that every launch can read a step back. A realization of ``tile`` the classic schedule offers, its
    source ``tile``: computed where it is read, never a kernel of its own (``wire.kernel_tile``)."""
    carrying = one_step(tile, used=True)
    return None if carrying is None else ported(carrying, own_ports(tile, prefix))


def one_step(tile: TileOp, *, used: bool = False) -> TileOp | None:
    """``tile`` lifted as one step of its states, ``None`` where it is none (:func:`launched`), each state read as a
    schedule takes it where ``used`` asks for it."""
    return _form(tile, launched=True, used=used)


def _form(tile: TileOp, **form: bool) -> TileOp | None:
    """The form of ``tile`` that ``form`` names (``_fromloop.peeled_steps``), ``None`` where it runs no states itself. Its
    exp family is rewritten (``_twist``) as every kernel's is before its schedule (``020_twisted``)."""
    if tile.op is None or not tile.own_buffers or (loop := formed_from(tile)) is None:
        return None
    walk, name = _walk(tile), ("form", *sorted(form.items()))
    if name not in walk:
        formed = lift_kernel(loop, shapes=io_shapes(tile), **form)
        if formed is not None:
            formed = replace(
                formed,
                op=rewrite_twisted(formed.op, formed.axes, formed.output_specs),
                source=tile,
                loop=tile.loop,
                inputs=tile.inputs,
                outputs=tile.outputs,
                knobs=tile.knobs,
                split_consumed=tile.split_consumed,
                placement_decided=tile.placement_decided,
                layout_decided=tile.layout_decided,
            )
        walk[name] = formed
    return walk[name]


def kernel_offers(tile: TileOp, ctx, node: str = "") -> tuple[tuple[ClassicProblem, dict[str, tuple[str, ...]]], ...]:
    """Each term the classic schedule offers ``tile`` on (:func:`schedule_terms`), with the values each of its keys
    offers on ``ctx``'s card: its site's catalog (``site_offers``), joined over the kernel's terms, since a row
    schedules the kernel on one of them and says which by its states' storage. A key whose site offers one value
    spells nothing (``unspelled``). Read once per kernel and card, for the schedule fork too, which narrows the
    term's problem: a site has one catalog. ``node`` names the buffers of the kernel's own where ``tile`` is bound to
    no node; the same kernel read under two names is two readings."""
    walk = _walk(tile)
    prefix = node or tile.name
    card = ("offers", ctx.hardware_id(), ctx.structural_key(), *own_ports(tile, prefix).values())
    if card not in walk:
        terms = schedule_terms(tile, ctx, prefix)
        offers = [site_offers(term) for term in terms]
        joined: dict[str, set[str]] = {}
        for each in offers:
            for key, values in each.items():
                joined.setdefault(key, set()).update(values)
        walk[card] = tuple((term, {key: tuple(sorted(joined[key])) for key in each}) for term, each in zip(terms, offers, strict=True))
    return walk[card]


def _walk(tile: TileOp) -> dict:
    """What is read once of ``tile``'s kernel: its forms (:func:`_form`) and, per card, its sites' offers
    (:func:`kernel_offers`). Kept by the kernel's ``id`` beside the kernel itself, so an ``id`` is never read for
    another object; a kernel is no key (``Op`` holds no hash), and nothing of it is stored on the op. The kernels read
    last are kept: a walk holds what its problems derived of every site, about a megabyte."""
    found = _WALKS.pop(id(tile), None)
    if found is None or found[0] is not tile:
        found = (tile, {})
        if len(_WALKS) >= 128:
            del _WALKS[next(iter(_WALKS))]
    _WALKS[id(tile)] = found
    return found[1]


_WALKS: dict[int, tuple[TileOp, dict]] = {}


def _stores(tile: TileOp) -> set[str] | None:
    """The buffers ``tile``'s Loop-IR body writes; ``None`` where its term's lowering refuses a store."""
    try:
        return {write.output for write in tile.loop_body.iter_of_type(Write)}
    except ValueError:
        return None


def lift_nest(body: Body, shapes: Mapping) -> TileOp:
    """The kernel :func:`lift_kernel` forms from a bare loop nest a cut, split or re-form builds. The arms of one
    kernel-set fork build many of the same pieces, and a nest's kernel depends on its normal form and the buffer
    ``shapes`` alone, so each one is lifted once."""
    formed = LoopOp(body=body).body
    sizes = symbolic_bindings((), (dim for shape in shapes.values() for dim in shape))
    return _lift_formed((formed.exact_hash, *sorted(sizes.items())), formed, tuple(sorted(shapes.items())))


@lru_cache(maxsize=512)
def _lift_formed(sizes: tuple, body: Body, shapes: tuple) -> TileOp:
    # Equality leaves the expected size of a symbolic axis out, right for identity and wrong for a memo that hands the
    # axis back, so ``sizes`` keys it beside the two.
    return lift_kernel(LoopOp(body=body), shapes=dict(shapes))


def _store_ordered(tile: TileOp) -> TileOp:
    """A kernel with no contraction opens its grid in the order its first store writes: last coordinate fastest,
    within one coordinate the larger stride slower (``c + 8·s`` writes consecutive addresses along ``c``), and an axis
    the store does not name (a scatter's row, a split's partition) slowest, so consecutive threads write consecutive
    addresses. With a RoPE piece's head-dim slowest a 2 MB write took 39 us on the H100, uncoalesced. A
    contraction's grid order is not linearization only: its last two axes are the fragment's rows and columns, so an
    axis that counts groups of a coordinate stays outside them (``_fromloop._storage_order``)."""
    if any(site.node.as_contraction() is not None for site in sites(tile.op)):
        return tile
    written = [name for spec in tile.output_specs[:1] for index in spec.write.index for name in _slowest_first(index)]
    free = tuple(sorted(tile.place.free, key=lambda axis: written.index(axis.name) if axis.name in written else -1))
    return replace(tile, place=replace(tile.place, free=free))


def _slowest_first(index: Expression) -> list[str]:
    """The axes one store coordinate names, the larger stride first; a coordinate not affine in them keeps its
    names' sorted order."""
    names = sorted(index.free_vars())
    form = affine_form(index, set(names))
    return names if form is None else sorted(names, key=lambda name: -abs(form[1].get(name, 0)))


def _orients_by_nest(tile: TileOp) -> bool:
    """Whether some single-product contraction of ``tile`` took its A from the loop nest: one with
    a computed operand, which the lift orients by nest order where two slabs orient by layout."""
    return any(
        node.as_contraction() is not None
        and len(node.bilinear_channels()) == 1
        and any(edge.as_slab() is None for edge in node.operands[:2])
        for node in tile.views
    )


def _align_owned_sweeps(piece: TileOp) -> TileOp:
    """Give independent, equal-domain output sweeps common coordinates before re-forming the piece."""
    op = piece.op
    if piece.schedule is not None or len(piece.output_specs) < 2 or not isinstance(op, Fold) or op.axis is not None:
        return piece
    try:
        regions = output_regions(op, piece.output_specs)
    except UnbindableProjection:
        return piece
    if len(regions) < 2 or any(tail or len(stores) != 1 or not stores[0].sweep for _, tail, stores in regions):
        return piece
    sweeps = tuple(stores[0].sweep for _, _, stores in regions)
    anchor = next((sweep for sweep in sweeps if len(sweep) == 1), sweeps[0])
    axes = tuple(axis for sweep in sweeps for axis in sweep)
    names = {axis.name for axis in axes}
    outputs = tuple(stores[0].write.output for _, _, stores in regions)
    if len(names) != len(axes) or len(set(outputs)) != len(outputs) or names & {axis.name for axis in piece.place.free}:
        return piece
    if len(anchor) == 1 and all(len(sweep) == 1 for sweep in sweeps):
        if any(sweep[0].extent != anchor[0].extent or form(sweep[0].window) != form(anchor[0].window) for sweep in sweeps):
            return piece
    elif any(axis.window is not None or not axis.extent.is_static for axis in axes):
        return piece
    for (region, _, stores), sweep in zip(regions, sweeps, strict=True):
        owned = {axis.name for axis in sweep}
        store_axes = {name for index in stores[0].write.index for name in index.free_vars()}
        if region.free_axes & names != owned or store_axes & names != owned:
            return piece
        bound = set().union(
            *(
                {
                    site.node.axis,
                    *site.node.lift.params[: (site.node.axis is not None) + len(site.node.bindings)],
                    *site.node.exposes,
                    *site.node.lift.body.definitions,
                    *site.node.lift.body.axis_names,
                }
                for site in sites(region)
            )
        )
        if bound & names or any(
            site.node.observe is not None
            or set(site.node.lift.results) & owned
            or any(set(stmt.deps()) & owned for stmt in site.node.lift.body.iter() if not isinstance(stmt, Load))
            for site in sites(region)
        ):
            return piece

    def sigma(sweep: tuple[Axis, ...], mapping: dict[str, Var]) -> Sigma | None:
        # The axes left pair one to one: a sweep read as the quotient and remainder of another is a digit of it, and
        # the merge of sibling nests matches no digit to a whole loop, so a flattened alignment would be parted again.
        remaining = tuple(axis for axis in sweep if axis.name not in mapping)
        available = tuple(axis for axis in anchor if axis.name not in {expression.name for expression in mapping.values()})
        if [axis.extent for axis in remaining] != [axis.extent for axis in available]:
            return None
        return Sigma({**mapping, **{axis.name: Var(other.name) for axis, other in zip(remaining, available, strict=True)}})

    def loads(region: Fold) -> tuple[Load, ...]:
        return tuple(
            stmt
            for site in sites(region)
            for node in (site.node, *(edge for edge in site.node.operands if edge.as_slab() is not None))
            for stmt in node.lift.body.iter()
            if isinstance(stmt, Load)
        )

    anchor_region = next(region for (region, _, _), sweep in zip(regions, sweeps, strict=True) if sweep == anchor)
    anchor_loads = loads(anchor_region)
    extents = {axis.name: axis.extent for axis in piece.axes}
    reference = {axis.name for axis in anchor}

    def correspondence(region: Fold, sweep: tuple[Axis, ...]) -> dict[str, Var] | None:
        if len(anchor) == 1:
            return {}
        owned = {axis.name for axis in sweep}
        for load in loads(region):
            for other in anchor_loads:
                if load.input != other.input or len(load.index) != len(other.index):
                    continue
                coordinates = tuple(
                    (left, right)
                    for left, right in zip(load.index, other.index, strict=True)
                    if isinstance(left, Var)
                    and isinstance(right, Var)
                    and left.name in extents
                    and right.name in extents
                    and extents[left.name] == extents[right.name]
                )
                shared = {left.name: right for left, right in coordinates if left.name in owned and right.name in reference}
                reduced = {
                    left.name: right
                    for left, right in coordinates
                    if left.name not in region.free_axes and right.name not in anchor_region.free_axes
                }
                # Equal load indices prove the shared coordinates, modulo equal-domain reduce binders.
                # The rest of the output domain may flatten without mixing those coordinates.
                if (
                    shared
                    and len({expression.name for expression in shared.values()}) == len(shared)
                    and tuple(expression.substitute({**reduced, **shared}) for expression in load.index) == other.index
                ):
                    return shared
        return None

    substitutions: dict[tuple[Axis, ...], Sigma] = {}
    for (region, _, _), sweep in zip(regions, sweeps, strict=True):
        if sweep == anchor or len(sweep) == len(anchor) == 1:
            substitutions[sweep] = Sigma({sweep[0].name: Var(anchor[0].name)}) if sweep != anchor else Sigma.IDENTITY
            continue
        mapping = correspondence(region, sweep)
        substitution = sigma(sweep, mapping) if mapping is not None else None
        if substitution is None:
            return piece
        substitutions[sweep] = substitution
    operands = tuple(region.rewrite(lambda name: name, substitutions[sweep]) for (region, _, _), sweep in zip(regions, sweeps, strict=True))
    specs = tuple(replace(spec, write=spec.write.substitute(substitutions[spec.sweep]), sweep=anchor) for spec in piece.output_specs)
    aligned = replace(piece, op=op.replace(operands=operands), output_specs=specs)
    return aligned if all(not spec.sweep for spec in aligned.output_specs) else piece


def reformed(piece: TileOp, shapes: Mapping) -> TileOp:
    """``piece`` formed as its own kernel: its tree lowered to the closed loop nest and lifted
    again, the way a kernel fusion had ended at a graph edge is formed.

    A piece minted by replacing cones in the parent's tree keeps the parent's structure, and that
    structure was formed around what is now a workspace read: a decoder half's gate and up
    contractions are two terms when a contraction feeds the norm ahead of them, and one twin term
    with both channels once the o_proj result is a load. The twin is the term the warp tier tiles;
    two terms give one of them the scalar tier. Formed fresh, the piece is the kernel the same
    program gets on its own, which is also the kernel the card's rows were recorded on. A nest the
    lift cannot take whole keeps the piece as minted. ``shapes`` names every buffer the piece
    touches, as its own program does."""
    piece = _align_owned_sweeps(piece)
    body = piece.op.lower(bound=frozenset(), stores=piece.output_specs, axes=piece.axes)
    try:
        # Through the LoopOp's normalization: that is where two reduce loops over one axis become
        # one loop with two accumulators, the twin the lift forms one term from.
        formed = lift_nest(body, shapes)
        if _orients_by_nest(formed):
            # The closed nest's grid order is ``lower``'s choice. Formed once, the piece is lowered
            # again inside its own grid loops: nothing sits ahead of that chain, so normalization
            # orders it by the output layout, and the lift orients the contraction by that order.
            # This pass lowers the formed terms, so it keeps the twin the first pass merged.
            # Normalization can hoist a table read's index out of the reduce loop there, a nest the lift
            # cannot take whole; such a piece keeps the first form.
            again = formed.op.lower(bound=frozenset(axis.name for axis in formed.place.free), stores=formed.output_specs, axes=formed.axes)
            for axis in reversed(formed.place.free):
                again = Body((Loop(axis=axis, body=again),))
            try:
                reoriented = lift_nest(again, shapes)
                reoriented.op.lower(bound=frozenset(), stores=reoriented.output_specs, axes=reoriented.axes)
            except ValueError:
                pass
            else:
                body, formed = again, reoriented
    except ValueError:
        return piece
    if {spec.write.output for spec in formed.output_specs} != {spec.write.output for spec in piece.output_specs}:
        # A piece that owns an output beside its workspace, at one row: the closed nest keeps the region that does
        # not read the row outside the row loop and loses its store, so the formed kernel would declare an output
        # nothing writes. Such a piece stays as minted.
        return piece
    # The lift peels every outer plain loop into the grid, a store's sweep included when nothing
    # sits ahead of it. The piece takes that grid whatever grid it was minted with: formed alone it
    # binds those axes, so a row measured on it alone describes the kernel its program runs.
    grid = formed.place.free
    # The loop nest carries no buffer shapes, so a row the minted piece announced (an elided unit
    # dimension) cannot be proven again from it. Without one, a contraction whose only shared axis is
    # a split partition would tile that partition as its row, and every row past the first would
    # read the first partition's B.
    unit = next((axis for axis in piece.place.free if axis.extent.is_static and axis.extent.as_static() == 1), None)
    if unit is not None and rowless(formed) and not any(axis.extent.is_static and axis.extent.as_static() == 1 for axis in grid):
        grid = (unit, *grid)
    place = replace(formed.place, free=grid)
    # The loop op the piece was formed from rides as its ``source``, as a fused kernel's does: the body a
    # kernel row stores and an export lowers again is the one the lift was given.
    loop = LoopOp(body=body)
    return replace(
        piece,
        op=rewrite_twisted(formed.op, formed.axes, formed.output_specs),
        place=place,
        axes=formed.axes,
        output_specs=formed.output_specs,
        source=loop,
    )
