"""A carried state kept in register fragments: the walk's steps as one loop inside the CTA.

One warp owns sixteen positions of the state's row and every position of its column, as C-layout fragments
(``TileOp.resident_state``: which cell is which is what the step does with it, wherever it stands in the store).
Nothing in a step mixes two positions of the row, so the warps never talk. A step is the carrying
fold's term evaluated block by block (:class:`_Blocks`): a read from memory is a fragment load, a lift is its
statements at fragment residence (:func:`~._atom._residence`, the evaluation the chunk tier uses), and a product
packs the fragments of its row-side operand into the atom's A, loads its other operand as B, and runs the atom.

The seed is selected in at the first step, every value of a step is computed and stored before the state's fragments
are overwritten, and the state itself has no store.

Leading ``_`` so the pass loader skips this module.
"""

from __future__ import annotations

from emmy.compiler.dtype import F32
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.kernel.ir import (
    COORD,
    FRAG,
    FRAG_COL,
    FRAG_ROW,
    GMEM,
    UNIFORM,
    FragmentApply,
    FragmentLoad,
    FragmentPromote,
    FragmentRepack,
    MmaSyncPtx,
    RegFragment,
    RegStore,
    Tile,
    fragment_args,
)
from emmy.compiler.ir.stmt import Assign, Body, Let, Load, Loop
from emmy.compiler.pipeline.passes.tile._fromloop import State, seed_read

from ._atom import _direct_operand, _residence


class Unresident(ValueError):
    """The term has a shape these fragments do not hold: the row is not offered."""


def _at_unit_dims(index: tuple, shape: tuple) -> tuple:
    """``index`` over a buffer of ``shape``, a zero at every size-one dim the index has no coordinate for."""
    if len(index) == len(shape):
        return index
    units = [dim for dim, extent in enumerate(shape) if extent == 1]
    if len(shape) - len(index) != len(units):
        raise Unresident(f"an index of {len(index)} coordinates does not address a buffer of shape {shape}")
    rest = iter(index)
    return tuple(Literal(0, "int") if dim in units else next(rest) for dim in range(len(shape)))


class _Blocks:
    """The values of a term over register fragments, a block of ``atom_m`` rows by ``atom_n`` columns at a time.

    A block is named by the node, the axis its rows run along and where they start (``None``: the warp's own
    sixteen), and the axis its columns run along and where they start. Equal blocks are computed once, and a value
    that does not read the column axis is one block for every column."""

    def __init__(self, tile, atom, period: int, row_base, state: tuple[str, ...]):
        self.tile, self.atom, self.period, self.row_base, self.state = tile, atom, period, row_base, state
        self.resident = tile.resident_state
        self.carrying = self.resident.fold
        self.time = self.resident.time
        self.carry = State(self.resident.carry, self.resident.seed)
        self.carried = self.carry.name
        self.layout = atom.fragment_layout
        self.extents = {axis.name: axis.extent.as_static() for axis in (*tile.axes, *tile.place.free)}
        self.out: list = []
        self.memo: dict = {}
        self.blocks: dict = {}
        self.uniform: set[str] = set()
        self.count = 0

    def fresh(self, stem: str) -> str:
        self.count += 1
        return f"_{stem}{self.count}"

    def copied(self, args: tuple, kinds: tuple, rb: int | None, cb: int) -> str:
        """The fragment a copy fills: from memory, or with one value for every element."""
        name = self.fresh("g")
        self.out.append(
            FragmentApply(
                out=name,
                op=ElementwiseImpl("copy"),
                args=fragment_args(args, kinds),
                layout=self.layout,
                row_base=self.row_base if rb is None else Literal(rb, "int"),
                col_base=Literal(cb, "int"),
            )
        )
        return name

    def seeded(self, cb: int) -> str:
        """The state one step back at column ``cb``: the warp's own fragment of it, and at the first step the seed,
        a constant or the seed tensor read at the block. Selecting the seed inside the step is measured, not
        principle: seeding the fragments ahead of the loop does less work and ran 5 to 8% slower on an RTX 5090."""
        key = ("seeded", cb)
        if key not in self.memo:
            start = seed_read(self.carry.seed, self.carry.cell, "seed")
            if isinstance(start, Load):
                # The seed is read at its own index, the block's rows and columns standing for the state's matrix:
                # a seed tensor keeps its own layout, whatever order the state's cells stand in.
                block = {self.resident.col: Var(FRAG_COL), self.resident.row: Var(FRAG_ROW)}
                cells = tuple(entry.substitute(block) for entry in start.index)
                seed = self.copied(((start.input, _at_unit_dims(cells, self.tile.inputs[start.input].shape)),), (GMEM,), None, cb)
                kinds = (COORD, FRAG, FRAG)
            else:
                seed, kinds = start.value, (COORD, FRAG, UNIFORM)
            name = self.fresh("s")
            first = BinaryExpression(">", Var(self.time), Literal(0, "int"))
            self.out.append(
                FragmentApply(
                    out=name,
                    op=ElementwiseImpl("where"),
                    args=fragment_args((first, self.state[cb // self.atom.atom_n], seed), kinds),
                    layout=self.layout,
                    row_base=self.row_base,
                    col_base=Literal(cb, "int"),
                )
            )
            self.memo[key] = name
        return self.memo[key]

    def gmem(self, buffer: str, index: tuple, row: str, col: str, rb: int | None, cb: int) -> str:
        """The fragment of ``buffer`` at ``index``, the block's rows and columns standing for ``row`` and ``col``. A
        read that does not move with the columns is one block for every column."""
        if not any(col in e.free_vars() for e in index):
            cb = 0
        index = tuple(e.substitute({row: Var(FRAG_ROW), col: Var(FRAG_COL)}) for e in index)
        key = (buffer, tuple(str(e) for e in index), rb, cb)
        if key not in self.memo:
            self.memo[key] = self.copied(((buffer, index),), (GMEM,), rb, cb)
        return self.memo[key]

    def fragment(self, node, result: str, row: str, col: str, rb: int | None, cb: int) -> str:
        """:meth:`value` as a fragment, a value uniform over the block copied into one."""
        value = self.value(node, result, row, col, rb, cb)
        if value not in self.uniform:
            return value
        key = ("uniform", value)
        if key not in self.memo:
            self.memo[key] = self.copied((value,), (UNIFORM,), rb, cb)
        return self.memo[key]

    def value(self, node, result: str, row: str, col: str, rb: int | None, cb: int):
        """``result`` of ``node`` over the block: a fragment's name, or the name of a value uniform over it."""
        if node is not self.carrying and col not in node.free_axes:
            cb = 0
        key = (id(node), result, row, col, rb, cb)
        if key not in self.blocks:
            contracts = node.axis is not None and node is not self.carrying
            self.blocks[key] = self._contract(node, row, col, rb, cb) if contracts else self._lifted(node, result, row, col, rb, cb)
        return self.blocks[key]

    def _lifted(self, node, result: str, row: str, col: str, rb: int | None, cb: int):
        """A lift at fragment residence: the statements ``result`` needs, each operand it reads as its block."""
        bound = {param: (edge, edge.exposes[component]) for param, edge, component in node.bindings}
        if result in bound and result not in node.lift.body.defined:
            edge, name = bound[result]
            return self.value(edge, name, row, col, rb, cb)
        cone = node.lift.body.backward_cone((result,))
        frags: dict[str, str] = {}
        # In the order the lift binds them: the cone's reads are a set, and its order is another one every run.
        for param in node.lift.params:
            if param in cone.external_reads and param in bound:
                edge, name = bound[param]
                operand = self.value(edge, name, row, col, rb, cb)
                if operand not in self.uniform:
                    frags[param] = operand
                elif operand != param and param not in self.uniform:
                    self.uniform.add(param)
                    self.out.append(Assign(param, Var(operand)))
        for stmt in cone.members:
            if isinstance(stmt, Load) and stmt.input == self.carried:
                at_col, at_row = self.resident.matrix(self.resident.carry.index)
                if rb is not None or (stmt.index[at_col], stmt.index[at_row]) != (Var(col), Var(row)):
                    raise Unresident("a read of the state off its own row and column")
                frags[stmt.name] = self.seeded(cb)
            elif isinstance(stmt, Load):
                # Every read is a fragment, one that reads neither axis too. Held as a scalar across the step it
                # costs a register the assembler has none to spare of: 8% on a 16-step dense recurrence.
                frags[stmt.name] = self.gmem(stmt.input, stmt.index, row, col, rb, cb)
            elif isinstance(stmt, Let) or (isinstance(stmt, Assign) and not set(stmt.deps()) & frags.keys()):
                # One value for the whole block: a scalar statement, emitted once.
                if stmt.name not in self.uniform:
                    self.uniform.add(stmt.name)
                    self.out.append(stmt)
            elif isinstance(stmt, Assign):
                emitted, frags, _ = _residence([stmt], frags=frags, rows={}, tag=self.fresh("v"), memo=self.memo, layout=self.layout)
                self.out.extend(emitted)
            else:
                raise Unresident(f"a {type(stmt).__name__} in a step kept in registers")
        return frags.get(result, result)

    def _contract(self, node, row: str, col: str, rb: int | None, cb: int) -> str:
        """A product over the block: for each ``atom_k`` positions of the node's axis, the row-side operand's
        fragments packed into A, the other operand as B, and the atom into one accumulator. B is loaded straight
        from memory where the operand is a read the fragment loader takes, else packed from the operand's own
        block, whose rows run along the node's axis."""
        view = node.as_contraction()
        if view is None or (view.product.name, view.plus.name) != ("multiply", "add") or len(node.operands) != 2:
            raise Unresident("a reduction that is no product under a sum")
        if node.range is not None:
            raise Unresident("a product that walks a range of its axis, where the atom folds every position")
        atom, axis = self.atom, node.axis
        bound = {param: (edge, edge.exposes[component]) for param, edge, component in node.bindings}
        (left, left_name), (right, right_name) = sorted(bound.values(), key=lambda pair: row not in pair[0].free_axes)
        if rb is not None or row not in left.free_axes or self.extents[axis] % atom.atom_k:
            raise Unresident("a product that is not over the warp's own rows and whole atoms")
        slab, direct = right.as_slab(), None
        if slab is not None:
            try:
                trans, ldm = _direct_operand(slab.load, self.tile.inputs, k_name=axis, own=col, legacy=(False, 0))
                direct = dict(b_trans=trans, ldm=ldm) if ldm else None
            except ValueError:
                direct = None
        steps = range(0, self.extents[axis], atom.atom_k)
        # Each step's operands are computed and packed beside the atom that reads them, so no step's fragments
        # are held across the others.
        begin, operands, prepared = len(self.out), [], []
        for k in steps:
            start = len(self.out)
            first = k // atom.atom_n * atom.atom_n
            span = range(0, max(atom.atom_k, atom.atom_n), atom.atom_n)
            a = tuple(self.fragment(left, left_name, row, axis, None, first + d) for d in span)
            if direct is not None:
                at = {axis: Literal(k, "int"), col: Literal(cb, "int")}
                b = tuple(str(e.substitute(at)) for e in slab.load.index)
            else:
                b = self.fragment(right, right_name, axis, col, k // atom.atom_m * atom.atom_m, cb)
            operands.append((a, (k - first) // atom.atom_k, b, (k % atom.atom_m) // atom.atom_k))
            prepared.append(self.out[start:])
        del self.out[begin:]
        # Two products over the same fragments and the same memory are one product, whatever their axes are called.
        key = ("product", tuple(operands), slab.load.input if direct is not None else None)
        if key in self.memo:
            self.out += [stmt for prepare in prepared for stmt in prepare]
            return self.memo[key]
        total = self.fresh("c")
        narrow = atom.operand_dtype("c").nbytes == 2
        partial = self.fresh("p") if narrow else total
        self.out.append(RegFragment(name=total, role="c", dtype=F32, fragment_layout=self.layout))
        if narrow:
            self.out.append(RegFragment(name=partial, role="c", dtype=atom.operand_dtype("c"), fragment_layout=self.layout))
        for step, (k, (a_sources, a_part, b_source, b_part), prepare) in enumerate(zip(steps, operands, prepared, strict=True), 1):
            a, b = self.fresh("a"), self.fresh("b")
            if direct is not None:
                at = {axis: Literal(k, "int"), col: Literal(cb, "int")}
                index = tuple(e.substitute(at) for e in slab.load.index)
                filled = FragmentLoad(frag=b, src_buffer=slab.load.input, src_index=index, role="b", fragment_layout=self.layout, **direct)
            else:
                filled = FragmentRepack(
                    frag=b, srcs=(b_source,), role="b", fragment_layout=self.layout, part=b_part, ab_dtype=atom.ab_dtype
                )
            self.out += [
                *prepare,
                RegFragment(name=a, role="a", dtype=atom.operand_dtype("a"), fragment_layout=self.layout),
                FragmentRepack(frag=a, srcs=a_sources, role="a", fragment_layout=self.layout, part=a_part, ab_dtype=atom.ab_dtype),
                RegFragment(name=b, role="b", dtype=atom.operand_dtype("b"), fragment_layout=self.layout),
                filled,
                MmaSyncPtx(
                    c_frag=partial,
                    a_frag=a,
                    b_frag=b,
                    shape=atom.ptx_shape,
                    ab_dtype=atom.ab_dtype,
                    c_dtype=atom.operand_dtype("c").name,
                ),
            ]
            if narrow and (step % self.period == 0 or step == len(steps)):
                self.out.append(FragmentPromote(dst=total, src=partial, fragment_layout=self.layout))
        self.memo[key] = total
        return total


def resident_walk(tile, atom, warps: int, period: int) -> Tile:
    """The kernel of ``tile``, whose one fold carries a state, with that state in the fragments of ``atom``:
    ``warps`` warps a CTA, a narrow accumulator promoted every ``period`` atom steps."""
    if tile.resident_state is None:
        raise Unresident("one state of static shape, its rows and columns whole fragments")
    fold, store, seed, step, batch, col, row, outputs = tile.resident_state
    carry = State(store, seed)
    extents = {axis.name: axis.extent.as_static() for axis in (*tile.axes, *tile.place.free)}
    matrices = [tile.resident_state.matrix(spec.write.index) for spec in outputs]
    widths = [extents[col], *(extents[spec.write.index[at_col].name] for spec, (at_col, _) in zip(outputs, matrices, strict=True))]
    if extents[row] % atom.atom_m or any(width % atom.atom_n for width in widths):
        raise Unresident("a state or an output the atom's fragments do not tile exactly")
    time = tile.axis_of(step)
    row_base = Literal(atom.atom_m, "int") * (Literal(warps, "int") * Var("_rb") + Var("_rw"))
    state = tuple(f"_state{j}" for j in range(extents[col] // atom.atom_n))
    blocks = _Blocks(tile, atom, period, row_base, state)
    declared = [RegFragment(name=name, role="c", dtype=F32, fragment_layout=atom.fragment_layout) for name in state]

    # Every stored value of the step, then the state's next value; the state's fragments are overwritten last.
    stores: list = []
    for spec, (at_col, at_row) in zip(outputs, matrices, strict=True):
        (value,) = spec.write.values
        out_col, out_row = spec.write.index[at_col].name, spec.write.index[at_row].name
        for cb in range(0, extents[out_col], atom.atom_n):
            frag = blocks.fragment(fold, value, out_row, out_col, None, cb)
            block = {at_col: Literal(cb, "int"), at_row: row_base}
            stores.append(
                RegStore(
                    dst_buffer=spec.write.output,
                    dst_index=tuple(block.get(place, entry) for place, entry in enumerate(spec.write.index)),
                    frag=frag,
                    shape=atom.shape,
                    fragment_layout=atom.fragment_layout,
                    row_dim=at_row,
                    col_dim=at_col,
                    m_guard=(row_base, Literal(extents[out_row], "int")),
                    n_guard=(Literal(cb, "int"), Literal(extents[out_col], "int")),
                )
            )
    following = [blocks.fragment(fold, carry.value, row, col, None, j * atom.atom_n) for j in range(len(state))]
    commit = [
        FragmentApply(
            out=name, op=ElementwiseImpl("copy"), args=fragment_args((value,), (FRAG,)), layout=atom.fragment_layout, in_place=True
        )
        for name, value in zip(state, following, strict=True)
    ]
    loop = Loop.strided(
        axis=time, start=Literal(0, "int"), step=Literal(1, "int"), body=Body((*blocks.out, *stores, *commit)), unroll=False
    )
    rows = extents[row]
    axes = (
        *(axis for axis in tile.place.free if axis.name not in carry.cells),
        *(tile.axis_of(name) for name in batch),
        Axis("_rb", -(-rows // (warps * atom.atom_m))),
        Axis("_rw", warps),
        Axis("_rl", 32),
    )
    return Tile(axes=axes, body=Body((*declared, loop)), block_threads=warps * 32)
