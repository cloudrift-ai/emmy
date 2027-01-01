"""The byte-slab k-block operand reading — the NVFP4 and block-scaled fp8 weights' shape, recognized once.

One question, asked by consumers that must not drift apart: classic domain projection, the schedule
stage resolver, and kernel materialization each ask :func:`packed_readings` and get the same answer
or ``None``. The placement cut asks :func:`match_packed_pair_node` before those three, for a
different purpose: a contraction that reads this way keeps its operand cones rather than offering
them as seams, because materializing one leaves the consumer without the codes and the block scale
the cell binds on.

It reads a SHAPE, never a checkpoint format: a 1-byte storage dtype decoded by its own cast, of one of the
two codes a byte holds (a packed pair, ``logical_elems == 2``) or of the byte (fp8, one element each), times
a scale factor whose every ``k`` reference is block-guarded.
Any weight spelled that way is recognized; nothing here names a quantization scheme.

It is a CONSUMER'S reading of an already-built contraction — ``TileOp`` post-init binds the computed
B as a plain projection, and this asks what that projection contains — so it is not one of the
stages that build the tree, and it does not belong inside one.

It lives with the classic schedule model because projection and staging must share this reading;
kernel materialization consumes the same result without redefining the operand shape.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from frozendict import frozendict

from emmy.compiler.ir.expression import BinaryExpression, CastExpression, Expression, Literal, Var
from emmy.compiler.ir.stmt import Assign, Body, Load

#: What a packed 4-bit value is counted in, as a factor of its code times its block's scale. Codes reach 6 and block scales
#: 448, so a value reaches 1.3125, and its smallest step 2^-21: f16 holds every one exactly, as bf16 does, and a sum of them
#: stays as far from f16's ends whatever the tensor's own scale is, which the lift applies behind the sum.
PACKED_UNIT = 2.0**-11


def _idx_vars(index) -> set[str]:
    """Every free Var name across an index tuple's expressions."""
    return {v for e in index for v in e.free_vars()}


@dataclass(frozen=True)
class PackedKBlockB:
    """A computed B recognized as ``decode(stored bytes) x k-block scale``.

    ``bits`` is the 1-byte storage Load, ``factor`` the
    scale factor the product multiplies, and ``block`` the k extent the factor is constant on. The packed byte-slab offer
    consumes this: the bits stage raw, and the drain decodes them and multiplies the factor into
    the decoded values at the fragment load (one factor read per k block).
    """

    bits: Load | None
    #: The factor operand as the root product multiplies it: a name, or a literal scale; :meth:`factor_program` names
    #: it either way.
    factor: Expression
    #: The root product's name, which names a literal factor's binding.
    root: str
    block: int
    #: Logical k elements per stored byte — two for a packed pair, one for an fp8 byte. The slab's
    #: byte columns and the drain's k-to-column step both divide by it.
    per_byte: int = 2
    #: The SSA name when the codes are COMPUTED rather than stored — an operand whose quantize
    #: loop fusion inlined into the matmul, so its byte exists only as a value. ``None`` (and
    #: ``bits`` a real ``Load``) unless the caller passed ``codes_may_compute``; the packed
    #: byte-slab stage, whose bits COPY from gmem, never asks for it.
    codes: str | None = None
    #: The OTHER weight channels' readings when the node folds several channels over one A (a
    #: fused gate/up edge): each is this same reading of its own decode cone. Every channel shares
    #: ``block`` and ``per_byte`` — the matcher declines a node whose channels disagree — so the
    #: shared facts are read off this first channel and only the per-channel ones (``bits``,
    #: ``table``, ``factor``) come from :attr:`channels`. Empty for the single-channel node.
    siblings: tuple = ()

    @property
    def channels(self) -> tuple:
        """Every channel's reading in channel order, this one first."""
        return (self, *self.siblings)

    def factor_program(self, cone) -> tuple[list, str]:
        """The statements of ``cone`` the factor reads, and the name the factor goes by: its own when it is a name,
        else the binding of the literal, named after the root product."""
        stmts = list(Body(tuple(cone)).backward_cone(sorted(self.factor.free_vars())).members)
        if isinstance(self.factor, Var):
            return stmts, self.factor.name
        name = f"{self.root}__factor"
        return [*stmts, Assign(name, self.factor)], name

    def scale_cols(self, bk_elems: int) -> int:
        """The scale slab's columns per chunk: one per block the chunk spans, and a single one when
        one block holds the whole chunk."""
        return max(1, bk_elems // self.block)


def _multiple_of(e, b: int) -> bool:
    """Whether ``e`` is a multiple of ``b`` by its spelling."""
    if isinstance(e, Literal):
        return isinstance(e.value, int) and e.value % b == 0
    if isinstance(e, BinaryExpression):
        if e.op == "*":
            return _multiple_of(e.left, b) or _multiple_of(e.right, b)
        if e.op == "+":
            return _multiple_of(e.left, b) and _multiple_of(e.right, b)
    return False


def _terms(e) -> list:
    """The terms of the sum ``e``."""
    return _terms(e.left) + _terms(e.right) if isinstance(e, BinaryExpression) and e.op == "+" else [e]


def _aligned(e, k_name: str, b: int) -> bool:
    """Whether ``e`` is ``k`` beside terms that are each a multiple of ``b`` and hold no ``k``: ``e / b`` is one value on
    each aligned block of ``b``, and ``e % b`` the place of ``k`` in it."""
    terms = _terms(e)
    beside = [t for t in terms if t != Var(k_name)]
    return len(terms) == len(beside) + 1 and all(k_name not in t.free_vars() and _multiple_of(t, b) for t in beside)


def _pair_of(e, k_name: str) -> bool:
    """Whether ``e`` is the byte that holds the code of ``k``, ``k / 2`` past a start of whole bytes, wrapped or not into
    its dimension."""
    if isinstance(e, BinaryExpression) and e.op == "%" and k_name not in e.right.free_vars():
        e = e.left
    walked = [t for t in _terms(e) if k_name in t.free_vars()]
    if len(walked) != 1 or not isinstance(walked[0], BinaryExpression):
        return False
    (half,) = walked
    return half.op == "/" and half.right == Literal(2, "int") and _aligned(half.left, k_name, 2)


def _decodes_code(cast: Assign, byte: str, defs: dict, k_name: str) -> bool:
    """Whether ``cast`` decodes the code of ``k`` in the packed ``byte``: the byte shifted right by ``4 * (k % 2)``, the
    order of the packed dtype, low code first. A cell that reads the byte itself takes both codes in that order."""

    def value(e):
        """``e`` through the names, copies and conversions that carry it."""
        while True:
            if isinstance(e, CastExpression):
                e = e.expression
            elif isinstance(e, Var) and e.name != byte and hasattr(defs.get(e.name), "value"):
                e = defs[e.name].value
            elif e.operation is not None and e.operation.name == "copy":
                (e,) = e.operands
            else:
                return e

    code = value(cast.value.operands[0])
    if code.operation is None or code.operation.name != "right_shift" or value(code.operands[0]) != Var(byte):
        return False
    shift = value(code.operands[1])
    if not isinstance(shift, BinaryExpression) or shift.op != "*":
        return False
    place = next((e for four, e in ((shift.left, shift.right), (shift.right, shift.left)) if four == Literal(4, "int")), None)
    return isinstance(place, BinaryExpression) and place.op == "%" and place.right == Literal(2, "int") and _aligned(place.left, k_name, 2)


def k_block_guard(expression, k_name: str) -> tuple[bool, set[int]]:
    """Walk ``expression`` for the k-block-invariance proof: ``(k_seen_naked, guards)``.

    A ``k`` occurrence is GUARDED by ``(X + k) / B`` (a literal ``B``) when ``X`` is a
    provable multiple of ``B`` — only then is the floor constant on aligned k blocks of
    ``B``. Any shape this walk does not prove declines the match; the operand then stays
    a generic computed B, never a wrong one.
    """

    def walk(e) -> tuple[bool, set[int]]:
        if isinstance(e, Var):
            return e.name == k_name, set()
        if isinstance(e, Literal) or e is None:
            return False, set()
        if isinstance(e, CastExpression):
            return walk(e.expression)
        if isinstance(e, BinaryExpression):
            ln, lg = walk(e.left)
            rn, rg = walk(e.right)
            if e.op == "/" and isinstance(e.right, Literal) and isinstance(e.right.value, int) and ln:
                b = e.right.value
                # (X + k) / B guards k iff the k-free remainder is a multiple of B.
                if _aligned(e.left, k_name, b):
                    return rn, lg | rg | {b}
            return ln or rn, lg | rg
        if e.operation is not None:  # a call: k is guarded inside it exactly where its operands prove it
            walked = [walk(operand) for operand in e.operands]
            return any(naked for naked, _ in walked), set().union(*(guards for _, guards in walked))
        return True, set()  # an unmodeled expression containing anything: treat as naked — decline upstream

    return walk(expression)


def _partition_slice(index: Expression, k_name: str) -> list[tuple[str, int]]:
    """``[(partition, length)]`` when ``index`` is ``length * partition + k``, the index a cross-CTA split leaves: the
    fold runs over ``k``, one slice of ``length`` elements, and ``partition`` says which slice. Empty for any other
    index. Only the spelling is read: nothing here proves that a split made ``partition``."""
    if not isinstance(index, BinaryExpression) or index.op != "+":
        return []
    starts = [e for e in (index.left, index.right) if e != Var(k_name)]
    if len(starts) != 1 or not isinstance(starts[0], BinaryExpression) or starts[0].op != "*":
        return []
    length, partition = starts[0].left, starts[0].right
    if isinstance(length, Var):
        length, partition = partition, length
    if isinstance(length, Literal) and isinstance(length.value, int) and isinstance(partition, Var):
        return [(partition.name, length.value)]
    return []


def match_packed_kblock_b(cone: list, k_name: str, inputs, *, codes_may_compute: bool = False) -> PackedKBlockB | None:
    """Recognize the byte-slab k-block shape in a computed-B cone.

    Two decodes read the same way. A packed pair (the NVFP4 speller's lowered form): the packed
    byte is shifted to the code of ``k`` and that code decoded (:func:`_decodes_code`). An fp8 byte,
    one element each (the block-scaled fp8 form): a stored fp8 load feeds its dtype's decode cast. Either way
    the final multiply combines the decoded value with a factor whose every ``k`` reference is a
    block-guarded index (:func:`k_block_guard`). An fp8 split whose slice is no longer than a block reads the scale by
    the partition (``bits[n, length * partition + k]`` beside ``scale[partition]``): one block of the slice's
    whole length. Everything else returns ``None``, and a factor that moves with neither ``k`` nor the partition
    in particular does too: that scale commutes out of the fold onto the epilogue instead.

    The byte is normally a ``Load`` — a stored weight, or an activation whose codes a fan-out
    forced into memory. ``codes_may_compute`` also admits a packed pair whose quantize loop fusion
    inlined into this matmul, so the byte is an ``Assign`` at the packed dtype and there is no
    buffer to copy: the operand's slab is then compute-filled from this very cone instead. Only
    the block-scaled reading asks for that; the packed byte-slab stage copies its bits and would
    have nothing to address.
    """
    if not cone or inputs is None:
        return None
    root = cone[-1]
    op = root.value.operation if isinstance(root, Assign) else None
    if op is None or op.name != "multiply" or len(root.value.operands) != 2:
        return None
    operands = root.value.operands
    defs = {name: st for st in cone for name in st.defines()}
    body = Body(tuple(cone))
    sides = {operand: list(body.backward_cone(sorted(operand.free_vars())).members) for operand in operands}
    loads = [st for st in cone if isinstance(st, Load)]
    packed = [ld for ld in loads if getattr(inputs.get(ld.input), "dtype", None) is not None and inputs[ld.input].dtype.logical_elems == 2]
    computed = (
        [st for st in cone if isinstance(st, Assign) and st.dtype is not None and st.dtype.logical_elems == 2] if codes_may_compute else []
    )
    if len(packed) + len(computed) > 1:
        return None
    if packed or computed:
        bits = packed[0] if packed else None
        codes = None if bits is not None else computed[0].name
        byte, per_byte = (codes if bits is None else bits.names[0]), 2
        casts = [st for st in cone if isinstance(st, Assign) and (cast := st.value.operation) is not None and cast.name == "from_f4e2m1"]
        if len(casts) != 1 or not _decodes_code(casts[0], byte, defs, k_name):
            return None
        if bits is not None and [e for e in bits.index if k_name in e.free_vars() and not _pair_of(e, k_name)]:
            return None
        # One multiply operand's cone holds the decode; the other is the factor.
        decoding = [o for o in operands if casts[0].name in {name for st in sides[o] for name in st.defines()}]
    else:
        # The fp8 byte: its decode cast is itself one of the root's two factors — a statement the product names — so
        # the other one is the scale; a decode feeding anything else (a decoded scale byte) is not it.
        stored = {ld.names[0]: ld for ld in loads if len(ld.names) == 1 and inputs.get(ld.input) is not None}

        def decode(operand) -> Load | None:
            """The stored byte ``operand`` is the dtype's decode of, else ``None``."""
            if not isinstance(operand, Var) or not isinstance(defs.get(operand.name), Assign):
                return None
            node = defs[operand.name].value
            cast = node.operation
            if cast is None or cast.decodes is None or len(node.operands) != 1:
                return None
            (byte,) = node.operands
            if not isinstance(byte, Var) or byte.name not in stored or cast.decodes != inputs[stored[byte.name].input].dtype.name:
                return None
            return stored[byte.name]

        decoded = {operand: byte for operand in operands if (byte := decode(operand)) is not None}
        if len(decoded) != 1:
            return None
        ((gathered, bits),) = decoded.items()
        if inputs[bits.input].dtype.nbytes != 1:
            return None
        codes, per_byte, decoding = None, 1, [gathered]
    if len(decoding) != 1:
        return None
    factors = [o for o in operands if o != decoding[0]]
    if len(factors) != 1:
        return None  # multiply(x, x): the gathered value on both operands leaves no factor
    factor = factors[0]
    if any(k_name in e.free_vars() for e in (factor, *(st.value for st in sides[factor] if isinstance(st, Assign)))):
        return None
    blocks: set[int] = set()
    for st in sides[factor]:
        expressions = st.index if isinstance(st, Load) else ()
        for e in expressions:
            naked, guards = k_block_guard(e, k_name)
            if naked:
                return None
            blocks |= guards
    if not blocks and per_byte == 1:
        # The scale of a split's slice that lies inside one block reads the partition and not ``k``.
        reads = {v for st in sides[factor] if isinstance(st, Load) for v in _idx_vars(st.index)}
        blocks = {length for e in bits.index for partition, length in _partition_slice(e, k_name) if partition in reads}
    if len(blocks) != 1:
        return None
    return PackedKBlockB(bits=bits, factor=factor, root=root.name, block=next(iter(blocks)), per_byte=per_byte, codes=codes)


@dataclass(frozen=True)
class BlockScaledOperand:
    """One side of the block-scaled reading, split into the three things the instruction wants.

    ``scale`` is the RAW block-scale Load the factor decodes (a 1-byte, one-value-per-element
    storage dtype — what the instruction takes as its scale operand), and ``unit`` the constant the
    factor multiplies the decoded scale by (:data:`PACKED_UNIT`), which the instruction knows nothing of: the
    epilogue applies it once per output element.

    The codes arrive one of two ways, and the operand's slab follows. ``bits`` set: they are
    stored, so the slab COPIES them. ``codes`` set instead: this matmul's own kernel computes
    them (loop fusion inlined the quantize), so there is no buffer to copy and the slab is
    compute-FILLED from ``cone`` — the stmts producing that byte, which derive both its nibbles
    from one k coordinate exactly as the copied form's index does.
    """

    bits: Load | None
    scale: Load
    unit: float
    codes: str | None = None
    cone: tuple = ()


@dataclass(frozen=True)
class BlockScaledPair:
    """Every contraction operand read as a block-scaled packed pair, over one block extent.

    ``a`` is the SHARED row operand and ``b`` holds one entry per product channel, in channel
    order — the arity the node itself carries. A plain matmul has one entry; the fused gate⊗up MLP
    edge has two, and both read the same ``a``. Sharing is what the cell is built on: one A
    fragment and one A scale are staged once and feed every channel's mma, so the operands cannot
    be modelled as N independent pairs without losing the guarantee that their ``a`` is the same
    one.
    """

    a: BlockScaledOperand
    b: tuple[BlockScaledOperand, ...]
    block: int


def _split_block_scale(read: PackedKBlockB, cone: list, k_name: str, inputs) -> BlockScaledOperand | None:
    """One operand's factor read as its raw block-scale Load, decoded, times a constant.

    The load is the one the k-block guard proved constant per block, at a 1-byte storage dtype the instruction's scale
    operand can take. A factor that reads or computes anything else declines, and the operand keeps the decode-based
    readings."""
    codes_cone = () if read.codes is None else tuple(Body(tuple(cone)).backward_cone([read.codes]).members)
    factor_cone, _ = read.factor_program(cone)
    (*loads, scale), unit = [st for st in factor_cone if isinstance(st, Load)] or [None], 1.0
    dt = getattr(inputs.get(scale.input), "dtype", None) if scale is not None else None
    if loads or dt is None or dt.nbytes != 1 or dt.logical_elems != 1 or k_name not in _idx_vars(scale.index):
        return None
    for st in factor_cone:
        if st is scale or not isinstance(st, Assign) or isinstance(st.value, Var):
            continue
        op, constants = st.value.operation, [e.value for e in st.value.operands if isinstance(e, Literal)]
        if op.name == "multiply" and len(constants) == 1:
            unit *= constants[0]
        elif op.decodes is None:
            return None
    return BlockScaledOperand(bits=read.bits, scale=scale, unit=unit, codes=read.codes, cone=codes_cone)


def block_scaled_atom(atom) -> bool:
    """Whether ``atom`` multiplies PACKED PAIRS — the one cell whose operands are read as a pair
    rather than off an ``a`` edge's leaf.

    Asked by both the stage resolver and the materializer, because WHICH cell is being lowered
    decides which reading applies: two packed operands under a 16-bit atom are still the
    single-sided shape, whose drain decodes each into 16-bit fragments. The scalar tier's atom
    carries no operand dtypes at all and answers False.
    """
    dtype_of = getattr(atom, "operand_dtype", None)
    return dtype_of is not None and dtype_of("a").logical_elems == 2


def copied_reading(readings, atom, stage) -> tuple[PackedKBlockB | None, BlockScaledPair | None]:
    """The one of a node's two packed ``readings`` a ``stage`` lowers it by, the other ``None``: under a copy transport
    the pair for the cell that multiplies packed pairs, the single side for any other atom. Both ``None`` under any
    other transport, which evaluates the decode as the kernel writes it."""
    single, pair = readings
    if stage is None or not stage.is_async:
        return None, None
    return (None, pair) if pair is not None and block_scaled_atom(atom) else (single, None)


def operand_statements(edge, result: str | None = None) -> list | None:
    """A COMPUTED operand's statements, optionally restricted to one result, with its definition last.

    ``result`` defaults to the edge's first exposed value; a channel selects the value it multiplies.
    That is the open body of a zero-axis term (:meth:`Fold.lower` with nothing bound); a
    term that reduces, is a bare slab, or holds a reduce among its operands is not a scalar cone
    and answers ``None``."""
    if edge.axis is not None or edge.as_slab() is not None:
        return None
    pending = list(edge.operands)
    while pending:
        term = pending.pop()
        if term.axis is not None:
            return None
        pending.extend(term.operands)
    stmts = list(edge.lower(axes=()))
    if result is not None:
        stmts = list(Body(tuple(stmts)).backward_cone([result]).members)
    result = edge.exposes[0] if result is None else result
    root = next((stmt for stmt in stmts if result in stmt.defines()), None)
    return None if root is None else [*(stmt for stmt in stmts if stmt is not root), root]


def match_packed_b_node(node, inputs) -> PackedKBlockB | None:
    """The contraction ``node``'s packed-pair k-block B operand, or ``None``.

    The whole node shape the packed byte-slab stage stands on: a computed B per channel, each
    cone :func:`match_packed_kblock_b`'s, all over one block extent and byte width. A may be materialized OR a producer cone — it rides
    whichever side the compute fill gives it — so only B decides this. Asked here rather than
    spelled at each consumer, so the schedule's offer, the stage resolver and the materializer
    recognize one set of nodes and cannot drift apart. Everything else answers ``None`` and keeps
    the generic computed-B reading, which computes the same values through the smem compute fill.
    """
    if inputs is None or node.as_contraction() is None:
        return None
    # The weight edges are the node's bilinear channels, read off the algebra: one A (the first
    # operand) against one streamed B per accumulator. A gate/up edge has two, the ordinary
    # matmul one; a node with none is no contraction this reading stands on.
    reads = []
    for _index, edge, value in node.channel_operands():
        cone = operand_statements(edge, value)
        read = match_packed_kblock_b(cone, node.axis, inputs) if cone is not None else None
        if read is None:
            return None
        reads.append(read)
    # Every channel rides ONE slab geometry and one drain: the same block extent and the same
    # bytes-per-element on every weight, or the node keeps the generic computed-B reading.
    if not reads or len({(read.block, read.per_byte) for read in reads}) != 1:
        return None
    return replace(reads[0], siblings=tuple(reads[1:]))


def match_packed_pair_node(node, inputs) -> BlockScaledPair | None:
    """The contraction ``node`` read as a BLOCK-SCALED packed pair, or ``None``.

    The instruction's own node shape: every operand edge a scalar cone, each a
    :func:`match_packed_kblock_b` decode chain that splits into (packed codes, raw block-scale
    load, k-invariant residue), and all over the SAME block extent — the cell applies one scale
    per block per side and has one block size. A packed weight beside a 16-bit activation answers
    ``None`` here and keeps the single-sided reading (:func:`match_packed_b_node`), whose drain
    decodes into 16-bit fragments.

    ANY channel arity reads: A (``operands[0]``) is matched once and then the value each channel multiplies, so
    a fused gate⊗up MLP edge is the two-channel case of the same shape rather than a form the cell
    declines. Two channels may multiply one value, or two values of one edge: the sides are the channels', never the
    edges'.
    """
    if inputs is None or node.as_contraction() is None:
        return None
    k_name = node.axis
    (row, *_), channels = node.operands, node.channel_operands()
    # The cell reads what the channels multiply and nothing else: one row value, and the edges of the channels.
    if len(row.exposes) != 1 or {id(edge) for edge in node.operands[1:]} != {id(edge) for _, edge, _ in channels}:
        return None
    sides = []
    for edge, value in ((row, row.exposes[0]), *((edge, value) for _, edge, value in channels)):
        cone = operand_statements(edge, value)
        read = match_packed_kblock_b(cone, k_name, inputs, codes_may_compute=True) if cone is not None else None
        split = _split_block_scale(read, cone, k_name, inputs) if read is not None else None
        if split is None:
            return None
        sides.append((read, split))
    if len({read.block for read, _ in sides}) != 1:
        return None
    return BlockScaledPair(a=sides[0][1], b=tuple(split for _, split in sides[1:]), block=sides[0][0].block)


def packed_readings(nodes, inputs) -> frozendict:
    """Each node's ``(B copy, pair)`` packed readings, by object identity.

    Both are a function of the node and the kernel's typed inputs, so this is
    :meth:`~emmy.compiler.ir.tile.TileOp.packed_reading` — read there, never re-matched at a
    call site and never carried through a schedule choice.
    """
    return frozendict({id(node): (match_packed_b_node(node, inputs), match_packed_pair_node(node, inputs)) for node in nodes})


__all__ = [
    "BlockScaledOperand",
    "k_block_guard",
    "block_scaled_atom",
    "BlockScaledPair",
    "PackedKBlockB",
    "copied_reading",
    "match_packed_b_node",
    "match_packed_kblock_b",
    "match_packed_pair_node",
    "operand_statements",
    "packed_readings",
]
