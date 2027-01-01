"""Tile IR — a map/reduce kernel with its *schedule* made explicit.

One :class:`TileOp` is the article's reduction skeleton — ``project ∘ reduce(⊕, e) ∘ map(f)`` —
scheduled but not yet bound to hardware threads. It sits between Loop IR (pure iteration) and
Kernel IR (threads / smem):

    Loop IR ──tile/*──▶ Tile IR ──lowering/kernel──▶ Kernel IR

The whole point of the layer is the article's thesis: **the schedule is separate from the
combine.** The combine is not defined here — it is the :class:`~emmy.compiler.ir.pure.fold.Fold`
term (``ir/pure/fold.py``), which a ``TileOp`` holds whole in ``op``. What this module owns is
everything the term deliberately does not carry:

- the free-axis → grid :class:`~.schedule.Placement` (``place``), an accepted site-indexed
  :class:`Schedule`, and its separate materialization;
- the kernel's EFFECTS — the :class:`OutputSpec` decorations and the ``apply_output_specs`` /
  ``extract_output_specs`` pair that reconstitutes the effectful stmt stream from them.

That split is the layer's invariant, not a convenience. The stored term is pure algebra, IMMUTABLE
across the whole schedule search — a fork is a different schedule, never a rebuilt tree — which is
what keeps kernel identity (``Op.identity_key`` over the derived ``loop_body``) schedule-free, with
the schedule, materialization, placement binding and workers excluded. Tile IR stores only
pure terms; statements appear when the term is
lowered, never inside it (``ir/ARCHITECTURE.md``, "Pure terms vs statements").

There is no per-kind kernel/schedule type: dispatch reads the role structurally off the node (a
fold's role derives), so a projection, a reduction and a contraction all ride the same ``TileOp``.
The kernel materializer reads the schedule by site — it never re-recognizes structure the tile IR already holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import NamedTuple

from frozendict import frozendict

from emmy.compiler.dim import Dim
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import Op, buffer_types
from emmy.compiler.ir.expression import BinaryExpression, Interval, Literal, SimplifyCtx, Var
from emmy.compiler.ir.loop.assembly import recurrence, storing
from emmy.compiler.ir.pure.fold import Fold, binding_extents
from emmy.compiler.ir.schedule import Placement, WarpSpec
from emmy.compiler.ir.schedule.base import Schedule
from emmy.compiler.ir.schedule.mask import keys_ranged
from emmy.compiler.ir.schedule.packing import packed_readings
from emmy.compiler.ir.schedule.views import (
    ContractionFacts,
    EdgeSite,
    NodeId,
    contraction_facts,
)
from emmy.compiler.ir.stmt import Body, Cond, Load, Loop, OutputSpec, Statement, Subroutine, Write, free_names, written_out
from emmy.compiler.ir.tile.boundary import apply_output_specs
from emmy.compiler.ir.tile.normalize import normalize_fold_tree
from emmy.compiler.ir.tile.ops import Sched, carries_partition, chain_members, kernel_roots, loaded_buffers, refused_roots, swept_projection
from emmy.compiler.ir.tile.path import Site, sites
from emmy.compiler.ir.tile.state import Cells, state_cells


def observed_result_names(op) -> frozenset[str]:
    """Every observer result name on the term's folds — the STREAMED stores' values. A boundary
    write over one of these is the scan store: it rides each iteration of the observed fold's
    reduce loop (after the observer stmts) rather than the kernel tail. Derived from the term at
    each reconstitution site — never stored on the spec (store only what extraction destroyed)."""
    names: set[str] = set()
    stack = [op]
    while stack:
        node = stack.pop()
        if not isinstance(node, Fold):
            continue
        if node.observe is not None:
            names.update(node.observe.results)
        stack.extend(node.operands)
        stack.extend(s for s in node.lift.body if isinstance(s, Fold))
    return frozenset(names)


def _dense_axis_suffix(index: tuple, name: str) -> bool:
    """Whether ``index`` is one dense coordinate, directly or split by a row-major reshape."""
    if not index:
        return False
    stride = 1
    for position in reversed(range(len(index))):
        expression = index[position]
        dim = None
        if position:
            if not (
                isinstance(expression, BinaryExpression)
                and expression.op == "%"
                and isinstance(expression.right, Literal)
                and isinstance(expression.right.value, int)
                and expression.right.value > 0
            ):
                return False
            expression, dim = expression.left, expression.right.value
        if stride != 1:
            if not (
                isinstance(expression, BinaryExpression)
                and expression.op in ("/", "//")
                and isinstance(expression.right, Literal)
                and expression.right.value == stride
            ):
                return False
            expression = expression.left
        if expression != Var(name):
            return False
        if dim is not None:
            stride *= dim
    return True


def promoted_sweep(op, output_specs: tuple[OutputSpec, ...], *, free: tuple[Axis, ...] = ()) -> set[str]:
    """The output-sweep axes ``op``'s grid binds instead of sweeping — the kernel's grid RANK above
    its free axes, and the reason a contraction site can name an ``(m, n)`` pair at all.

    Only an axis EVERY store rides promotes: a sibling nest's own axis would replicate every other
    nest per cell (DeepSeek-V4 post4096's root: four nests, a 2^56-cell grid). A shared axis then
    promotes on either of two grounds, and what both answer is the same question — WHAT WOULD THE
    GRID REPLICATE:

    - a contraction operand reads it. The coordinate is that contraction's own output coordinate,
      so the tiles do that work per cell whatever the placement says, and a statistic evaluated
      ahead of the sweep beside them is cheap against it.
    - every reduce the term holds reads the axis, so each cell folds its own and binding the axis
      replicates none of them — the NVFP4 encode's packed codes over a maximum taken across each
      sixteen of them. A term with NO reduce satisfies that vacuously, and then it promotes only
      when ``free`` launches ONE block — no free axis, or only static unit ones (a decode row) —
      so its shared sweep is the only axis the launch could spread over. Where the placement already
      has an axis, a bare elementwise sweep stays a sweep — the kernel materializer distributes
      exactly that across a worker inventory (``_lane_close``, the close a cooperating reduce's
      projection takes), and binding it here would decide for the schedule that measured the
      alternative (``cases/reduce/rms-norm-cut-sweep-work.json``: 885.9 us walked in one thread,
      4.2 us split across 512).

    The complement is what the reduce clause protects: a reduce that does NOT read the axis is the
    row's statistic, evaluated once for the whole sweep — softmax's maximum, rms-norm's sum of
    squares. Binding the sweep would recompute it per output element, so that sweep stays a loop.

    A STATIC UNIT axis promotes on neither ground and still binds: it spreads the launch over one
    cell, so it replicates nothing whatever the term does, and it is the geometry a contraction's
    ``(m, n)`` pair is read off — sweeping it drops an elided matrix row.

    One caller, :meth:`TileOp.__post_init__`, so every kernel takes it, a cut's piece too: an output
    peeled off a multi-output kernel may promote a grid pair the fused kernel cannot have. The
    full-projection cut reads its refusal from the other side: a reduce this will not bind past is
    one that cut hands its own kernel (``tile/_subroutine.py``).
    """
    if not output_specs:
        return set()
    rides = [{axis.name: axis.extent for axis in store.sweep} for store in output_specs]
    shared = set.intersection(*(set(ride) for ride in rides))
    # An axis every store rides at a DIFFERENT extent is not one axis. Loop IR scopes its axes
    # lexically, so two sibling nests may spell one name at two extents, and ``LoopOp.axes``
    # deduplicates them on the name — rightly, for softmax's two equal K-sweeps. Promoting such a
    # name sizes the grid for whichever extent the dedup kept, and every store riding another is
    # written over the wrong cells. A Gated DeltaNet chunk kernel returned half of one output as
    # zeros this way, at a plausible latency and with nothing to say it was wrong. Declining leaves
    # the kernel sweeping in one block: slow, and correct, which is what this refusal is for.
    shared = {name for name in shared if len({ride[name] for ride in rides}) == 1}
    if not shared:
        return set()
    nodes = tuple(site.node for site in sites(op))
    contractions = tuple(node for node in nodes if node.as_contraction() is not None)
    reduces = tuple(node for node in nodes if isinstance(node, Fold) and node.axis is not None)
    gridless = all(axis.extent.is_static and axis.extent.as_static() == 1 for axis in free)
    return {
        name
        for name in shared
        if (rides[0][name].is_static and rides[0][name].as_static() == 1)
        or any(any(name in edge.free_axes for edge in con.operands) for con in contractions)
        or (all(name in reduce.free_axes for reduce in reduces) and (reduces or gridless))
    }


def _implicit_unit_row(specs: tuple[OutputSpec, ...], free: tuple[Axis, ...]) -> Axis | None:
    """Recover an elided matrix row when every boundary write proves leading zero coordinates.

    The column axis may already be free or may still be the one shared output sweep that
    contraction canonicalization will promote. The unit coordinates must be a non-empty leading
    zero prefix, followed by dense column coordinates directly or through a row-major reshape.
    Several free coordinates may partition the columns into groups.
    """
    if not specs:
        return None
    if free and all(not spec.sweep for spec in specs):
        columns = tuple(axis.name for axis in free)
    elif not free and all(len(spec.sweep) == 1 for spec in specs) and len({spec.sweep[0].name for spec in specs}) == 1:
        columns = (specs[0].sweep[0].name,)
    else:
        return None
    for spec in specs:
        index = spec.write.index
        split = next(
            (position for position, expression in enumerate(index) if not (isinstance(expression, Literal) and expression.value == 0)),
            len(index),
        )
        suffix = tuple(expression for expression in index[split:] if not (isinstance(expression, Literal) and expression.value == 0))
        dense = _dense_axis_suffix(suffix, columns[0]) if len(columns) == 1 else suffix == tuple(Var(name) for name in columns)
        if split == 0 or not dense:
            return None
    return Axis("_um", Dim(1))


def guarded_store(stmt: Statement) -> Write | None:
    """The one ``Write`` a bare ``Cond`` guards — a store that runs only where its predicate holds."""
    if isinstance(stmt, Cond) and not stmt.else_body and len(stmt.body) == 1 and isinstance(stmt.body[0], Write):
        return stmt.body[0]
    return None


def _parted(stmts, path: tuple = ()) -> tuple[list[Statement], list[OutputSpec]] | None:
    """The pure statements of one scope and its stores in order, each store with the ``path`` of the output loops it
    stands in, or ``None`` where a statement is neither, nor an output loop of both. The path is the one fact putting
    the stores back cannot derive: a write's index names its coordinates but not the order of the loops around it."""
    pure: list[Statement] = []
    stores: list[OutputSpec] = []
    for stmt in stmts:
        if stmt.pure:
            pure.append(stmt)
        elif isinstance(stmt, Write):  # a recurrence's state is the kernel's store into its own buffer
            stores.append(OutputSpec(write=stmt, sweep=path))
        elif (write := guarded_store(stmt)) is not None:
            stores.append(OutputSpec(write=write, sweep=path, when=stmt.cond))
        elif isinstance(stmt, Loop) and not stmt.is_reduce and (held := _parted(stmt.body, (*path, stmt.axis))) is not None:
            pure.extend(held[0])
            stores.extend(held[1])
        else:
            return None
    return pure, stores


def _sides(stmts, outside) -> dict:
    """For each statement of a kernel that reads a buffer the kernel stores, and each store of that buffer, whether the
    reader stands ahead of the store. A statement is taken as the lift parts it (:func:`_parted`): one that stores
    nothing whole, a store, and the statements of an output loop each. Equal statements are told by their number."""
    units = []

    def walk(scope) -> None:
        for stmt in scope:
            if stmt.pure or isinstance(stmt, Write) or guarded_store(stmt) is not None or not isinstance(stmt, Loop):
                units.append(stmt)
            else:
                walk(stmt.body)

    walk(stmts)
    counts: dict = {}
    keys, stores = [], []
    for at, unit in enumerate(units):
        write = unit if isinstance(unit, Write) else guarded_store(unit)
        key = ("store", write.output, write.index) if write is not None else ("reads", str(unit))
        counts[key] = counts.get(key, 0) + 1
        keys.append((*key, counts[key]))
        if write is not None:
            stores.append((at, write.output))
    stored = {buffer for _, buffer in stores}
    sides = {}
    for at, unit in enumerate(units):
        read = set(Body((unit,)).buffers[0]) | {buffer for name in free_names(unit) for buffer in (outside or {}).get(name, ())}
        for place, buffer in stores:
            if place != at and buffer in read & stored:
                sides[keys[at], keys[place]] = at < place
    return sides


def extract_output_specs(stmts, outside=None) -> tuple[tuple[Statement, ...], tuple[OutputSpec, ...]] | None:
    """Split an effectful projection stmt stream into ``(pure stmts, OutputSpec decorations)`` — the conversion-side
    inverse of :func:`apply_output_specs`. Putting the stores back places the statements anew, every statement that
    reads no stored buffer first; a kernel computes the same in any order of its statements that keeps each load
    on its side of the store of its buffer, so the split is valid where every statement that reads a buffer the
    kernel stores stands on the same side of each store of it once the stores are put back (:func:`_sides`), and
    ``None`` otherwise. A store is a plain spec, one under output loops a ``sweep`` spec over their axis path
    (:func:`_parted`). An already pure stream returns ``(stmts, ())``. ``outside`` maps each value the stream reads
    that it does not compute, a fold's edge, to the buffers it loads: a statement that reads one reads them."""
    if (parted := _parted(stmts)) is None:
        return None
    pure, stores = parted
    if stores and _sides(apply_output_specs(pure, stores, outside=outside), outside) != _sides(stmts, outside):
        return None
    return tuple(pure), tuple(stores)


def _index_reads(edge: Fold):
    """Every gmem index expression read under ``edge``: its own slab or inline loads, then its operands'."""
    reads = [edge.as_slab().load] if edge.as_slab() is not None else [stmt for stmt in edge.lift.body if isinstance(stmt, Load)]
    yield from (index for load in reads for index in load.index)
    for operand in edge.operands:
        yield from _index_reads(operand)


def _partitions_the_reduction(edge: Fold, axis: str, coord: str) -> bool:
    """Whether every read of ``coord`` under ``edge`` composes it with ``axis`` in one index
    expression — a partition of the reduction (``x[p·bk + k]``), never a dimension of its own."""
    return all(axis in index.free_vars() for index in _index_reads(edge) if coord in index.free_vars())


def _reads_move_with(edge: Fold, coord: str, ctx: SimplifyCtx) -> bool:
    """Whether some read under ``edge`` still depends on ``coord`` once its index simplifies under
    the kernel's extents — a merged weight's reshape residue ``((m·1024 + n) / 128 % 8) · 128 + …``
    folds ``m`` away, a grouped address ``m·H·D + …`` does not."""
    return any(coord in index.simplify(ctx).free_vars() for index in _index_reads(edge) if coord in index.free_vars())


class ResidentState(NamedTuple):
    """The one state a kernel keeps between steps, as register fragments hold it (:attr:`TileOp.resident_state`)."""

    #: The step: the kernel's term.
    fold: Fold
    #: The state's store, at the step and the cell, its seed, and the axis of the steps.
    carry: Write
    seed: Subroutine
    time: str
    #: The cells a block holds one position of: every cell but the state's matrix.
    batch: tuple[str, ...]
    #: The state's matrix (``state.state_cells``): the cell the step mixes, and the cell a warp owns sixteen of.
    col: str
    row: str
    #: The kernel's outputs: every store but the state's own.
    outputs: tuple[OutputSpec, ...]

    def matrix(self, index: tuple) -> tuple[int, int] | None:
        """Where the column and the row of a matrix stored at ``index`` stand in it, the state's own store or another
        output's: the row is the state's row, and the column the one other coordinate that is neither the step nor
        a cell of the batch. ``None`` where the store is no such matrix."""
        held = {self.time, *self.batch}
        places = [place for place, entry in enumerate(index) if isinstance(entry, Var) and entry.name not in held]
        rows = [place for place in places if index[place].name == self.row]
        if len(places) != 2 or len(rows) != 1:
            return None
        return next(place for place in places if place != rows[0]), rows[0]


@dataclass(frozen=True)
class TileOp(Op):
    """One scheduled map/reduce kernel (see module docstring).

    Holds the structural-IR root ``op`` (a :class:`Fold`, at any role, or ``None`` for a
    placeholder node) plus the schedule fields — not a pre-lowered body. The per-cell loop-IR
    body is generated at materialize time by ``op.lower()``, and a bare reduction / contraction's
    output ``Write`` is glue generated there too (from ``place.grid`` + the graph node's output
    buffer; see ``lowering/materialize/010_materialize``). ``inputs`` / ``outputs`` come from the base
    :meth:`Op.with_io` (graph edges) — no body walk.

    Schedule fields (all defaulted, so a fresh / placeholder node is well-formed):

    - ``place`` — the free-axis → grid binding (:class:`~.schedule.Placement`); root-global.
    - ``workers`` — the warp-specialization split (:class:`~.schedule.WarpSpec`); root-global, ``None`` =
      uniform SIMT.

    There is **no** let table: a computed operand is stored inline on its edge, and sharing is the
    product contraction's arity (see the module docstring), so stored trees are already
    resolved and every walk is a plain tree walk. An accepted ``schedule`` contains
    choices only; ``materialization`` separately contains placed geometry and resolved transport
    facts. There is no second schedule map or per-node schedule field. The ``op`` term is pure
    algebra, IMMUTABLE across the whole schedule search. Read through
    :class:`~emmy.compiler.ir.tile.ops.Sched`; ``lower`` never sees the schedule, so kernel identity
    (``identity_key(with_io=True, with_knobs=True)``) is untouched."""

    op: object = None
    place: Placement = field(default_factory=Placement)
    # The kernel's AXIS TABLE — the extent and window of every axis the term binds or reads: the
    # free axes, each reduce axis, a split's slice and partition, a sweep. The term itself carries
    # names only; this is the domain it is evaluated on, and ``Fold.lower`` takes it whole.
    axes: tuple[Axis, ...] = ()
    workers: WarpSpec | None = None
    # The accepted semantic schedule and its derived lowering facts. Unscheduled Tile IR carries
    # neither; scheduling installs both together.
    schedule: Schedule | None = field(default=None, compare=False, repr=False)
    materialization: object | None = field(default=None, compare=False, repr=False)
    # The kernel's output specifications: every explicit ``Write`` (and the legacy rms/softmax
    # output-sweep spelling) as a kernel-boundary fact beside ``place``. Empty for a
    # bare reduction / contraction — its grid-cell store
    # stays the materializer's default glue (``_factor.with_store``). Consumers reconstitute
    # the effectful stmt stream via ``apply_output_specs`` — never read a ``Write`` out of the term.
    output_specs: tuple[OutputSpec, ...] = ()
    # Whether the graph-level Fold-edge placement decision is consumed. Unpinned cut pieces keep
    # the default ``False`` and may expose their own smaller seam set.
    placement_decided: bool = False
    # Folded constant inputs whose layout choice this kernel already declined. The source arm
    # replaces its input with a new constant, so only the folded arm needs this receipt.
    layout_decided: tuple[str, ...] = field(default=(), compare=False, repr=False)
    # Whether the split QUESTION is consumed for this kernel: the structural cross-CTA fork
    # (``030_cut``) declined it (the unsplit arm), or the kernel is a realized split's
    # independent projection SIBLING — which has no sliced axis, so it carries this flag as its
    # consumed-split receipt (a ``REDUCE`` pin's ``g`` half strips on it). The partial / finalize
    # pieces need no flag: their sliced axis's partition ``Window`` is the receipt. Widening the
    # flag past "declined" is safe because the partition receipt is an explicit pool-key term of
    # the schedule memo — a receipt-bearing twin can never serve a receipt-free one.
    split_consumed: bool = False
    # The Loop kernel this tile was lifted from, with the calls of its subroutines: the body a placement cut
    # rewrites. ``None`` on a tile no Loop kernel stands behind (a split's piece), which offers no seam.
    loop: object | None = field(default=None, compare=False, repr=False)

    @cached_property
    def name(self) -> str:
        """The kernel's name, computed from its exact identity (:func:`~emmy.compiler.wire.kernel_name`)."""
        from emmy.compiler.wire import kernel_name  # noqa: PLC0415 — the wire module imports the IR

        return kernel_name(self)

    def __post_init__(self) -> None:
        Op.__post_init__(self)
        normalized = normalize_fold_tree(self.op, self.output_specs)
        # A row the lift could not BIND — a bare vector A has no unit dimension to bind one into —
        # is still provable from the stores, and the placement needs one to carry a fragment
        # geometry (:func:`_implicit_unit_row`). Binding and announcing answer different questions:
        # the bound row gives a contraction its missing LEFT axis, this one gives a term with no row
        # at all a geometry, and a matvec against a 1-D operand can only be served by the latter.
        unit_row = _implicit_unit_row(self.output_specs, self.place.free)
        if len(self.place.free) > 1:
            view = normalized.as_contraction()
            if view is None or view.left_axes or self.batch_axes(normalized):
                unit_row = None
        if unit_row is not None and any(site.node.as_contraction() is not None for site in sites(normalized)):
            object.__setattr__(self, "place", replace(self.place, free=(unit_row, *self.place.free)))
        if self.schedule is not None and normalized != self.op:
            raise ValueError("cannot canonicalize a TileOp after a schedule has been attached")
        object.__setattr__(self, "op", normalized)

        promoted = promoted_sweep(normalized, self.output_specs, free=self.place.free)
        if not promoted:
            self._rowless_unit_row()
            self._own_axes()
            self._validate_schedule()
            return
        free_names = {axis.name for axis in self.place.free}
        extra = tuple(
            {axis.name: axis for store in self.output_specs for axis in store.sweep if axis.name in promoted - free_names}.values()
        )
        if extra:
            free = (*self.place.free, *extra)
            if self.place.is_mapped:
                grid = self.place.grid or self.place.free
                object.__setattr__(self, "place", replace(self.place, free=free, grid=(*grid, *extra), mapped=True))
            else:
                object.__setattr__(self, "place", replace(self.place, free=free))
        object.__setattr__(
            self,
            "output_specs",
            tuple(
                replace(store, sweep=tuple(axis for axis in store.sweep if axis.name not in promoted))
                if any(axis.name in promoted for axis in store.sweep)
                else store
                for store in self.output_specs
            ),
        )
        self._rowless_unit_row()
        self._own_axes()
        self._validate_schedule()

    def _rowless_unit_row(self) -> None:
        """Give a matvec its missing physical axis after output sweeps join the grid: when every kernel root is a
        vector against a matrix (:meth:`_vector_against_matrix`), a unit axis ``_um`` is placed before the trailing
        free axis, so a tensor-core tile has both a row and a column whichever operand role the vector fills."""
        free = self.place.free
        if not free or any(axis.name == "_um" for axis in free):
            return
        if self.place.is_mapped and (not self.place.grid or self.place.grid[-1].name != free[-1].name):
            return
        roots = kernel_roots(self.op)
        if not roots or not all(self._vector_against_matrix(root) for root in roots):
            return
        unit = Axis("_um", Dim(1))
        grid = self.place.grid
        if self.place.is_mapped:
            grid = (*grid[:-1], unit, grid[-1])
        object.__setattr__(self, "place", replace(self.place, free=(*free[:-1], unit, free[-1]), grid=grid))

    def batch_axes(self, node: Fold) -> frozenset[str]:
        """The coordinates both operands of the contraction ``node`` ride besides the reduction: the ones both read,
        and the block coordinate of a split, which moves the positions both are read at. A tier reads such a block
        with the coordinate in both indices (``Fold.scheduled``), so the two spellings of one kernel answer alike."""
        view = node.as_contraction()
        shared = frozenset(view.shared_axes) if view is not None else frozenset()
        start = node.block_start(self.axes) if node.range is not None else None
        return shared if start is None else shared | (frozenset(start.free_vars()) & {axis.name for axis in self.place.free})

    def _vector_against_matrix(self, node: Fold) -> bool:
        """Whether the contraction ``node`` reads as has one empty operand role, the other role owning the trailing
        free axis, and the free axes are that role's axes, one dense column every boundary store writes, or shared
        batch coordinates beside a column. The physical matrix pair then puts the unit coordinate in the empty role."""
        free = self.place.free
        view = node.as_contraction()
        if view is None or (view.left_axes and view.right_axes):
            return False
        role = view.left_axes | view.right_axes
        if free[-1].name not in role:
            return False
        if self.batch_axes(node):
            return len(free) >= 2
        if len(free) == 1:
            return all(_dense_axis_suffix(spec.write.index, free[0].name) for spec in self.output_specs)
        return {axis.name for axis in free} == role

    @cached_property
    def split_taken(self) -> bool:
        """Whether the split question is answered for this kernel, the one reading of its two records: the flag
        (:attr:`split_consumed`: the split was declined, or the kernel is a piece with no sliced axis), and the
        receipt the kernel's own IR keeps and a stored kernel reads back, a partition window on a sliced axis
        (``ops.carries_partition``)."""
        return self.split_consumed or carries_partition(self)

    @cached_property
    def states(self) -> tuple[OutputSpec, ...]:
        """The stores of this kernel into a carried state of its own, one per state: the term is one step, the state
        a buffer the kernel keeps for itself, and a slab of the term reads it one step back."""
        return tuple(spec for spec in self.output_specs if spec.seed is not None)

    @cached_property
    def own_buffers(self) -> tuple[str, ...]:
        """The buffers this kernel stores and loads again, in the order it first stores them: each a buffer of its
        own, which no other kernel reads. A state it carries from launch to launch (:attr:`states`) is one. So is a
        value it keeps for its later statements, and a state whose steps it runs itself, each a loop of its term
        (``_fromloop.peeled_steps``): the store of one of those and its loads stand in one launch."""
        loaded = {load.input for load in loaded_buffers(self.op)} if self.op is not None else set()
        return tuple(dict.fromkeys(spec.write.output for spec in self.output_specs if spec.write.output in loaded))

    @cached_property
    def loaded(self) -> frozendict:
        """The tensors this kernel's loads read, by name: its inputs, and the buffers of its own (:attr:`own_buffers`)
        it stores and loads again."""
        return frozendict({**self.inputs, **{name: self.outputs[name] for name in self.own_buffers if name in self.outputs}})

    @cached_property
    def carries(self) -> bool:
        """Whether this kernel carries a state (:attr:`states`), so its steps run in order along its serial axis and
        the kernel stays one kernel — the classic schedule realizes the steps as one launch each over a state buffer,
        the register schedule as a loop inside each CTA."""
        return bool(self.states)

    @cached_property
    def state_routes(self) -> tuple[str, ...]:
        """The address of the storage of each buffer this kernel keeps between steps: its content, ``s_<hex>``,
        whatever port a later form of the kernel keeps it in. A carried state (:attr:`states`) is one, its own or, for
        its serial form (:attr:`Placement.serial`), the carrying kernel's; so is a buffer of the kernel's own
        (:attr:`own_buffers`) where it runs its states itself. A state is named by the recurrence it stores
        (``storing_nests``), a value the kernel keeps by the nest that stores it. Each is a ``STAGE`` site, one key per
        buffer: no node of the term is the state, so the address is the content's, never a position or a buffer
        name."""
        carrying = self._carrying
        if carrying is not None:
            return tuple(spec.write.output for spec in carrying.states)
        if self.place.serial or not self.own_buffers:
            return ()
        lifted = [op for op in self.source_chain() if isinstance(op, TileOp)][-1]
        assert len(lifted.own_buffers) == len(self.own_buffers), "a later form of a kernel keeps the buffers it was lifted with"
        if lifted is not self:
            return lifted.state_routes
        body = Body(()) if self.loop is None else self.loop.body
        stored = {write.output for write in body.iter_of_type(Write)}
        routes: list[str] = []
        for name in self.own_buffers:
            if name in stored:  # a value the kernel keeps: the lift names the states alone
                name = f"s_{written_out(storing(body, (name,))).identity().key[:12]}"
            alike = sum(route.split("_")[1] == name.split("_")[1] for route in routes) if name.startswith("s_") else 0
            routes.append(f"{name}_{alike + 1}" if alike else name)
        return tuple(routes)

    @cached_property
    def resident_state(self) -> ResidentState | None:
        """The one state this kernel keeps between steps, where register fragments can hold it, else ``None``. One
        warp owns sixteen positions of the state's last cell and every position of the one before it, so: one state
        of static shape under no free axis of more than one position but its own cells, a row count the fragment's
        sixteen rows divide and column counts its eight divide, and every output a matrix over the state's rows.
        Which cell is the row and which the column is what the step does with each (``state.state_cells``: the one
        cell the step mixes is the column, the one a product takes from the state alone the row), not where the
        cell stands in the store. What the step computes is the lowering's to accept or decline."""
        carrying = self._carrying
        states = carrying.states if carrying is not None else ()
        if len(states) != 1 or any(not axis.extent.is_static for axis in (*carrying.axes, *carrying.place.free)):
            return None
        carry, (time,) = states[0].write, carrying.place.serial
        cells = tuple(cell.name for cell in carry.index[1:] if isinstance(cell, Var))
        if len(cells) < 2 or any(axis.extent.as_static() != 1 for axis in carrying.place.free if axis.name not in cells):
            return None
        roles = carrying.state_roles
        # A dimension of size one is stored at zero and is no cell.
        if any(not isinstance(cell, Var) and cell != Literal(0, "int") for cell in carry.index[1:]):
            return None
        if len(roles.mixed) != 1 or len(roles.rows) != 1:
            return None
        (col,), (row,), batch = roles.mixed, roles.rows, roles.batch
        extent = {axis.name: axis.extent.as_static() for axis in (*carrying.axes, *carrying.place.free)}
        outputs = tuple(spec for spec in carrying.output_specs if spec is not states[0])
        state = ResidentState(carrying.op, carry, states[0].seed, time.name, batch, col, row, outputs)
        matrices = [state.matrix(spec.write.index) for spec in outputs]
        if any(len(spec.write.values) != 1 for spec in outputs) or None in matrices:
            return None
        columns = [spec.write.index[place].name for spec, (place, _) in zip(outputs, matrices, strict=True)]
        if extent[row] % 16 or any(extent[name] % 8 for name in (col, *columns)):
            return None
        return state

    @cached_property
    def state_roles(self) -> Cells | None:
        """The cells of the one state this kernel carries, each by what the step does with it
        (``state.state_cells``), or ``None`` where it carries no state or several."""
        if len(self.states) != 1:
            return None
        write = self.states[0].write
        return state_cells(self.op, self.stored_body, write, {write.output})

    @cached_property
    def _carrying(self) -> TileOp | None:
        if self.carries:
            return self
        ancestors = (op for op in self.source_chain() if isinstance(op, TileOp) and op.carries)
        return next(ancestors, None) if self.place.serial else None

    def _own_axes(self) -> None:
        """The kernel owns its axis table, COMPLETE by construction: the free axes' extents are the
        placement's and join the table here; every reduce axis the term binds and every store
        sweep must already be in it. The term carries names only, so a reader resolving a name the
        table lacks would fail long after the site that dropped it — the cut piece that forgot a
        traced reduce axis surfaced as ``lower: no extent`` under the greedy's pricing."""
        if self.op is None:
            return
        table = {axis.name: axis for axis in self.axes}
        for axis in (*self.place.serial, *self.place.free):
            table.setdefault(axis.name, axis)
        needed = {site.node.axis for site in sites(self.op) if site.node.axis is not None}
        needed |= {axis.name for spec in self.output_specs for axis in spec.sweep}
        if missing := needed - table.keys():
            raise ValueError(
                f"TileOp {self.name!r}: the axis table has no extent for {sorted(missing)} — "
                "every reduce axis the term binds and every store sweep is the kernel's to hold"
            )
        object.__setattr__(self, "axes", tuple(table.values()))

    def _validate_schedule(self) -> None:
        """Enforce the schedule/materialization boundary on construction."""
        if self.schedule is None and self.materialization is None:
            return
        if self.schedule is None or self.materialization is None:
            raise ValueError("a scheduled TileOp requires both a schedule and materialization")
        validate = getattr(self.materialization, "validate", None)
        if not callable(validate):
            raise TypeError("schedule materialization must provide validate(schedule, source, place=..., workers=...)")
        validate(self.schedule, self, place=self.place, workers=self.workers)

    @cached_property
    def grid_sched(self):
        """This kernel read on the grid — the view a legality check offers a CANDIDATE plan to.

        Built ONCE per kernel, like :attr:`sites`: everything it caches is a site fact, and a
        candidate plan changes tile sizes, never which output axes a slice tiles. The reading takes
        no target either, so one view serves every compile of this kernel."""
        return Sched(self, place=self.place.on_grid())

    @cached_property
    def sites(self) -> tuple[Site, ...]:
        """The ONE walk over this kernel's term, one record per node identity, indexed by node id.

        Every structural reading is a FIELD of these records — the node, the axes in scope there,
        its segment path — so the walk runs once per kernel and nothing re-derives a label it
        already carries. Those labels are POSITIONS in this kernel's tree, which is why they live
        here and never on the shared subterms the tree is built from: one Fold reached down two
        paths keeps the first position that reached it.
        """
        out, seen = [], set()
        for site in sites(self.op) if isinstance(self.op, Fold) else ():
            if id(site.node) not in seen:
                seen.add(id(site.node))
                out.append(site)
        return tuple(out)

    @cached_property
    def node_sites(self) -> tuple[NodeId, ...]:
        """Every node identity, in stable schedule order."""
        return tuple(range(len(self.sites)))

    @cached_property
    def edge_sites(self) -> tuple[EdgeSite, ...]:
        """Every consumer operand position in stable schedule order."""
        return tuple((consumer, operand) for consumer, site in enumerate(self.sites) for operand in range(len(site.node.operands)))

    @cached_property
    def _node_ids(self) -> dict[int, NodeId]:
        return {id(site.node): node_id for node_id, site in enumerate(self.sites)}

    def node_id(self, node: Fold) -> NodeId:
        """Return ``node``'s schedule identity by object identity."""
        try:
            return self._node_ids[id(node)]
        except KeyError:
            raise KeyError("Fold is not a node of this TileOp") from None

    @cached_property
    def incident_edges(self) -> frozendict[NodeId, tuple[EdgeSite, ...]]:
        """Each consumer's operand positions."""
        out: dict[NodeId, list[EdgeSite]] = {site: [] for site in range(len(self.sites))}
        for edge in self.edge_sites:
            out[edge[0]].append(edge)
        return frozendict({site: tuple(edges) for site, edges in out.items()})

    @cached_property
    def views(self) -> tuple[Fold, ...]:
        """The TERM at each node site — a term is its own classification.

        ``axis is None`` is the projection reading, :meth:`Fold.as_contraction` the bilinear one,
        so a wrapper kind restating them bought nothing. Indexed BY node id, which is a dense
        ordinal — a tuple, not a map keyed by the integers it is already ordered by.
        """
        return tuple(site.node for site in self.sites)

    def contracts(self, site: NodeId) -> bool:
        """Whether one site is a contraction-capable reduction — the shape TILE and STAGE want.

        A bilinear pair with a role-less side qualifies only while every shared coordinate in
        the placed matrix pair leaves the other side's reads value-dead under this kernel's
        extents. A shared grid coordinate outside that pair is a batch coordinate: both operands
        may vary between batches. A B that changes with the fragment row is no slab per tile.

        A carrier the tiers cannot fold WHOLE is no tile site however bilinear one channel reads
        (:meth:`Fold.tiles_whole`): a twisted carrier holds a running maximum and a denominator
        beside its expectation, and neither is an mma accumulator — nor is the stored lift what a
        step may fold there, since for a twist it is the BASE contribution and denotes
        ``Sum exp(score)``. Refusing HERE rather than at the binder is what keeps the offer honest:
        a row nothing realizes costs the greedy a blocklist retry per rank, and there are more
        ranked rows than the retry budget."""
        node = self.views[site]
        view = node.as_contraction()
        if view is None or not node.tiles_whole():
            return False
        # A tile folds a rectangle of every position. The chunk tier alone reads a range, as the chunks it walks
        # and the mask of the block a bound cuts; any other contraction that walks one is no tile site.
        if node.range is not None and not node.chunked():
            return False
        mn = self.grid_sched.mn_of(node)
        if (
            mn is not None
            and all(not (axis.extent.is_static and axis.extent.as_static() == 1) for axis in mn)
            and any({axis.name for axis in mn} <= owned for owned in (view.left_axes, view.right_axes))
        ):
            return False  # both output axes of one operand are not a matrix-multiply pair
        if mn is not None and any(
            axis.name in view.shared_axes
            and not (axis.extent.is_static and axis.extent.as_static() == 1)
            and any(_partitions_the_reduction(edge, view.axis, axis.name) for edge in node.operands[:2])
            for axis in mn
        ):
            # A split-K partition BOTH operands read (``x[p·bk + k]`` beside ``w[n, p·bk + k]``) is
            # a batch of independent products, not a fragment row or column: tiled, one staged
            # operand slab serves every column of the tile at the tile's first partition, and every
            # other column contracts against the wrong slice of it. Only a coordinate composed with
            # the reduction index is such a partition: a grouped-query head, which the query reads
            # as ``h`` and the key as ``h / 2``, is not, and refusing it took the chunk tier off
            # every sequence-major attention.
            return False
        if not view.shared_axes or (view.left_axes and view.right_axes):
            return True
        roleless, roled = (node.operands[0], node.operands[1]) if not view.left_axes else (node.operands[1], node.operands[0])
        tiled = {axis.name for axis in mn} if mn is not None else view.shared_axes
        return all(
            _partitions_the_reduction(roleless, view.axis, coord) or not _reads_move_with(roled, coord, self._simplify_ctx())
            for coord in view.shared_axes & tiled
        )

    def _simplify_ctx(self) -> SimplifyCtx:
        """This kernel's axis extents as ranges — what a value-dead index residue folds under. A
        symbolic extent contributes non-negativity alone, which is what the residue's divisions need."""
        return SimplifyCtx(
            ranges={axis.name: Interval(0, axis.extent.as_static() - 1 if axis.extent.is_static else 2**31 - 1) for axis in self.axes}
        )

    @cached_property
    def family_sites(self) -> frozendict[str, tuple[NodeId, ...]]:
        """The node sites each classic node family can address, by family name.

        One classification, filtered once per family, so a reader dispatches on the family NAME it
        already holds instead of picking a differently-named member per family.
        """
        return frozendict(
            {
                "TILE": tuple(
                    site
                    for site in self.node_sites
                    if self.contracts(site) or (self.views[site].axis is None and site == 0 and not self.sites[site].node.operands)
                ),
                "REDUCE": tuple(site for site in self.node_sites if self.views[site].axis is not None),
            }
        )

    @cached_property
    def stage_edges(self) -> tuple[EdgeSite, ...]:
        """The operand positions a ``STAGE`` transport can address — every operand of every site
        that contracts, a CHUNKED carrier's included.

        The chunked carrier used to be excluded, on the reading that its tier "takes its chunk off
        the ``TILE``, so a transport spelling there would decide nothing". A ``STAGE`` never spelled
        the chunk: :class:`Stage` carries a transport and two buffer depths, and the resolver
        derives ``bk_elems`` from ``Tile.bk`` — the same number the tier already computes. What the
        exclusion actually decided was that attention's value channel reads gmem-direct, which is
        worth ~3x against a staged fill on the cards measured.

        Which of a site's operands then rides a slab is the TIER's business, not this list's: the
        chunk tier stages its streamed value and keeps the score in registers where the repack
        needs it."""
        return tuple(edge for edge in self.edge_sites if self.contracts(edge[0]))

    @cached_property
    def _packed_readings(self) -> frozendict:
        return packed_readings(tuple(site.node for site in self.sites if site.node.as_contraction() is not None), self.inputs)

    def packed_reading(self, node) -> tuple:
        """One node's ``(B copy, pair)`` packed-operand readings.

        Only a contraction carries the operand roles the readings match on, so anything else
        answers ``(None, None)`` rather than being absent."""
        return self._packed_readings.get(id(node), (None, None))

    @cached_property
    def contractions(self) -> frozendict[NodeId, ContractionFacts]:
        """The per-contraction structure every schedule choice over this kernel shares."""
        return contraction_facts(self) if isinstance(self.op, Fold) else frozendict()

    @cached_property
    def shared_roots(self) -> frozenset[NodeId]:
        """The contraction roots a schedule may not bind together, as sites
        (:func:`~emmy.compiler.ir.tile.ops.refused_roots`): where the projection does not partition its
        outputs by root, one root is the kernel's and every other reduce lowers serially inside it, so a
        schedule selecting a second — an output tile, a cooperative or ILP reduce — spells a kernel the
        binder never builds. The binder's rule, read at the offer by the classic compatibility."""
        if not isinstance(self.op, Fold):
            return frozenset()
        return frozenset(self.node_id(root) for root in refused_roots(self.op, tuple(self.output_specs)))

    @cached_property
    def swept_sites(self) -> frozendict[NodeId, frozenset]:
        """The contraction sites whose output rides a store's sweep, a loop of the block the grid does not bind
        (:meth:`Sched.swept`): a tile there is walked by that loop. A map's register strip is no product, so it is none.
        Each with the stores its tile writes (:func:`~emmy.compiler.ir.tile.ops.swept_projection`), none where no region
        is its own."""
        out = {}
        for site in self.node_sites:
            node = self.sites[site].node
            if node.as_contraction() is None or not self.grid_sched.swept(node):
                continue
            with binding_extents(self.extents):
                found = swept_projection(self.op, tuple(self.output_specs), node, self.axes)
            out[site] = frozenset((spec.write.output, tuple(spec.write.index)) for spec in found[1]) if found else frozenset()
        return frozendict(out)

    @cached_property
    def chain_pairs(self) -> tuple[tuple[NodeId, NodeId], ...]:
        """The ``(root, member)`` site pairs whose two partitions the binder cannot both realize: a chain
        binds in ONE of the binder's arms, and a root that leaves it — output-tiled, or a transposed band —
        cannot carry a partitioned member, whose partition nothing would then read. A member that is itself
        a kernel root is no pair: it binds through its own arm whatever its neighbour took. Identity is the
        site table's, never ``node_id``: the peel and the cone walk reach Folds the site walk does not carry."""
        if not isinstance(self.op, Fold):
            return ()
        sites = {id(self.sites[site].node): site for site in self.node_sites}
        roots = {sites[id(root)] for root in kernel_roots(self.op) if id(root) in sites}
        return tuple(
            (sites[id(root)], sites[id(member)])
            for root in kernel_roots(self.op)
            if id(root) in sites
            for member in chain_members(root)
            if id(member) in sites and sites[id(member)] not in roots
        )

    @cached_property
    def nested_tiles(self) -> frozendict[tuple[NodeId, NodeId], bool]:
        """The ``(reduce, site)`` pairs of a reduce and a site below it that can take a ``TILE``, each with
        whether the reduce folds that site: a chunked root folds its score (``ContractionFacts.need``). The
        binder lowers such a tile only there, and only when the root takes the tensor-core tier. Anything
        else below a reduce is evaluated once per step of that reduce's loop: a root it does not output-tile
        lowers its subtree serially, an output-tiled one evaluates its cone per cell in its fill, and a reduce
        the binder does not build around (a norm statistic beside the root, a fold the projection reads) is
        lowered serially whole — so a tile there is dropped. A kernel root (``ops.kernel_roots``) is never
        such a site. The classic compatibility rules (``refusals._relation_refusal``) apply this binder rule
        at the offer."""
        if not isinstance(self.op, Fold):
            return frozendict()
        roots = {self._node_ids[id(root)] for root in kernel_roots(self.op) if id(root) in self._node_ids}
        return frozendict(
            ((reduce, site), self.views[reduce].chunked() and reduce in self.contractions and self.contractions[reduce].need == site)
            for reduce in self.node_sites
            if self.views[reduce].axis is not None
            for site in self.family_sites["TILE"]
            if site not in roots and self.sites[site].under(self.sites[reduce])
        )

    @cached_property
    def score_roots(self) -> frozenset[NodeId]:
        """The sites that fold a score below them (:attr:`nested_tiles`), which the score's tile asks after."""
        return frozenset(root for (root, _), folded in self.nested_tiles.items() if folded)

    @cached_property
    def nested_sites(self) -> frozenset[NodeId]:
        """The sites below a reduce (:attr:`nested_tiles`). None takes a transport of its own: the binder reads
        one only at the root it builds around, and the chunk tier stages its score's operands through the
        carrier's."""
        return frozenset(site for _, site in self.nested_tiles)

    def __getstate__(self):
        """Pickle stored fields only; derived schedule inventories recompute after transport."""
        return {name: self.__dict__[name] for name in self.__dataclass_fields__ if name in self.__dict__}

    def pretty_body(self) -> str:
        """The structural dump — delegated to :mod:`~emmy.compiler.ir.tile._dump`, which owns
        every presentation concern in the layer."""
        from emmy.compiler.ir.tile._dump import tile_body  # noqa: PLC0415 — presentation, loaded on demand

        return tile_body(self)

    @cached_property
    def stored_body(self) -> Body | None:
        """The complete schedule-free Loop-IR body this kernel executes, derived from the term, each state
        (:attr:`states`) a buffer it stores at the step and the cell. The closed program: ``Fold.lower`` with nothing
        bound and the boundary stores handed in, so the term binds every free coordinate with its own loops (their
        extents the placement's, handed in — a term carries none for the coordinates it reads) and places each store
        after the term defining its value — the extents, the store program (index spelling, ``atomicAdd``, width, output
        sweeps) and a cut child's typed seam ``Load`` are all in the body. Schedule-free by construction: ``lower``
        never reads the classic schedule, and ``place`` stays out entirely — which coordinates the grid binds, and in
        what order the source nest spelled them, is execution choice, not identity. A bare reduction carries no
        ``Write`` — its grid-cell store is materializer glue derived from ``place.grid``, so the empty store stream is
        itself derivable. Cached: the term and the kernel-boundary fields are immutable across the schedule search.
        ``None`` for a placeholder."""
        if self.op is None:
            return None
        # A grid axis only the stores read — a pointwise cell indexed by its coordinate, nothing
        # evaluated over it — is the kernel's to bind: the term opens every coordinate it declares
        # and those loops wrap outside, in grid order. Under a serial axis every grid axis is bound here: the
        # steps enclose the state's cells, each a loop of its own, so a kernel a split of the sequence lifts from
        # this body has every cell for a grid axis as this one does.
        serial = tuple(self.place.serial)
        glue = tuple(axis for axis in self.place.free if serial or axis.name not in self.op.free_axes)
        with binding_extents(self.extents):
            body = self.op.lower(frozenset(axis.name for axis in (*glue, *serial)), self.output_specs, self.axes)
        # A serial axis is time: it encloses every cell, so a lagged read of this kernel's own
        # output sees the previous step's stores from every cell.
        for axis in reversed((*serial, *glue)):
            body = Body((Loop(axis=axis, body=body),))
        return body

    @cached_property
    def loop_body(self) -> Body | None:
        """:attr:`stored_body` with each state a recurrence: what the kernel stores into it, a subroutine that reads
        itself one step back. What the identity lattice digests."""
        body = self.stored_body
        if body is None or not self.states:
            return body
        # The term's lowering defines a value where each reader stands, a scope and one inside it alike; the normal
        # form keeps one definition, which is what the outlining of a state's value reads by name.
        body = written_out(body)
        for spec in self.states:
            body = recurrence(body, spec.write.output, spec.seed)
        return body

    @property
    def extents(self) -> frozenset[str]:
        """The symbolic sizes this kernel reads: those of its buffers and axes, and those its Loop kernel names itself (a
        bound worked out from a size alone reads no buffer that has it). The launch binds them, so the term reads one
        free, like a coordinate the grid binds (a gather's wrap of a negative index adds its source's extent)."""
        dims = (
            *(dim for tensor in (*self.inputs.values(), *self.outputs.values()) for dim in tensor.shape),
            *(a.extent for a in self.axes),
        )
        named = self.loop.body.free if self.loop is not None else frozenset()
        return named | frozenset(name for dim in dims for name in dim.expression.free_vars())

    def scheduled(self) -> TileOp:
        """This kernel as the classic schedule addresses it and the kernel lowering takes it (``Fold.scheduled``):
        a block of a partition walks from zero, and every term keeps its range, stated of its axis as a tier walks
        it. A tier reads the range itself: a scalar walk and a cooperative reduce as their loop's bounds, the chunk
        tier as the chunks it walks and the mask of the block a bound cuts. A tile, which folds a rectangle of every
        position, is offered on no other term that walks one (:meth:`contracts`). A softmax carrier whose score a
        program masked by the coordinates walks the range that mask states, the mask gone from its lift
        (``schedule.mask.keys_ranged``), so a tier reads one thing whichever way the program said which keys a row
        attends. The form does not change which kernel this is (``wire.kernel_tile``)."""
        if self.op is None:
            return self
        op, axes = self.op.scheduled(self.axes)
        op = keys_ranged(op, axes)
        return self if op is self.op else replace(self, op=op, axes=axes)

    def axis_of(self, name: str) -> Axis:
        """The axis table's entry for ``name`` — a reduce axis's extent and window, a free axis's extent."""
        try:
            return next(axis for axis in self.axes if axis.name == name)
        except StopIteration:
            raise KeyError(f"axis {name!r} is not in this kernel's axis table {[axis.name for axis in self.axes]}") from None

    def _body_identity(self, *, typed: bool = False):
        """Override :meth:`Op._body_identity` with the DERIVED body: :attr:`loop_body`'s
        identity, so a golden record derives the SAME key from its persisted program (both
        sides lower through the one spelling) and term re-spellings that lower alike share it."""
        body = self.loop_body
        return None if body is None else body.identity(types=buffer_types(self, body) if typed else None)


__all__ = [
    "OutputSpec",
    "TileOp",
    "extract_output_specs",
    "observed_result_names",
    "promoted_sweep",
]
