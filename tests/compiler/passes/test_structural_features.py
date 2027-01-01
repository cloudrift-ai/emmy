"""Unit tests for structural feature extraction
(``search/features.structure_features``).

Hand-written ``Body`` fixtures (bodies as text) exercise the skeleton histogram, the extent-free
invariant, the ``S_ext_*`` extent block, and the ``S_dtype_*`` multiset; a
second group compiles real frontend graphs (triple-matmul, matmul + epilogue,
attention-like) through the loop passes and checks the features computed from
the fused kernels (``search/features.stamps``).
"""

from __future__ import annotations

from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body, parse_body
from emmy.compiler.pipeline.search.features import STRUCT_PREFIX, stamps, structure_features
from emmy.compiler.tensor import Tensor


def _rms_body(ext_i: int = 8, ext_k: int = 64, *, stored_k_major: bool = False) -> Body:
    """Free ``i`` over reduce ``k``: sum of squares of ``a`` → ``o``. One
    reduce (RMSNorm-like); ``stored_k_major`` stores ``a`` as ``[k, i]``."""
    index = "k, i" if stored_k_major else "i, k"
    return parse_body(
        f"""
        for i in 0..{ext_i}:
            for k in 0..{ext_k}:
                x = load a[{index}]
                sq = multiply(x, x)
                s <- add(s, sq)
            o[i] = s
        """
    )


def _softmax_body() -> Body:
    """Free ``i`` with two reduce loops (max then sum) — two reduces (softmax-like)."""
    return parse_body(
        """
        for i in 0..8:
            for k in 0..64:
                x = load a[i, k]
                m <- max(m, x)
            for k2 in 0..64:
                x2 = load a[i, k2]
                s <- add(s, x2)
            o[i] = s
        """
    )


def test_all_keys_struct_prefixed():
    feats = structure_features(_rms_body())
    assert feats and all(k.startswith(STRUCT_PREFIX) for k in feats)


def test_skeleton_histogram():
    feats = structure_features(_rms_body())
    assert feats["S_n_load"] == 1.0
    assert feats["S_n_distinct_input"] == 1.0
    assert feats["S_n_write"] == 1.0
    assert feats["S_n_accum"] == 1.0
    assert feats["S_n_assign"] == 1.0
    assert feats["S_pw_multiply"] == 1.0
    assert feats["S_reduce_add"] == 1.0
    assert feats["S_n_loop"] == 2.0
    assert feats["S_n_reduce_loop"] == 1.0
    assert feats["S_n_free_loop"] == 1.0
    assert feats["S_loop_depth"] == 2.0


def test_a_load_along_the_reduction_in_memory_order_is_counted():
    """The same reduction over a buffer stored the other way round reads it across the reduction axis."""
    assert structure_features(_rms_body())["S_n_load_reduce_inner"] == 1.0
    assert structure_features(_rms_body(stored_k_major=True))["S_n_load_reduce_inner"] == 0.0


def test_reduce_multiset_distinguishes_one_vs_two_reduce():
    one = structure_features(_rms_body())
    two = structure_features(_softmax_body())
    assert one["S_n_reduce_loop"] == 1.0
    assert two["S_n_reduce_loop"] == 2.0
    assert two["S_reduce_maximum"] == 1.0 and two["S_reduce_add"] == 1.0
    assert "S_reduce_maximum" not in one
    assert one != two


def test_skeleton_is_extent_free():
    """Two bodies differing only in axis extents share every non-``S_ext_`` key;
    only the ``S_ext_*`` block differs."""
    small = structure_features(_rms_body(ext_i=8, ext_k=64))
    big = structure_features(_rms_body(ext_i=16, ext_k=128))
    skel_small = {k: v for k, v in small.items() if not k.startswith("S_ext_")}
    skel_big = {k: v for k, v in big.items() if not k.startswith("S_ext_")}
    assert skel_small == skel_big
    assert small["S_ext_free_prod"] != big["S_ext_free_prod"]
    assert small["S_ext_reduce_prod"] != big["S_ext_reduce_prod"]


def test_extents_split_free_vs_reduce():
    feats = structure_features(_rms_body(ext_i=8, ext_k=64))
    assert feats["S_ext_free_prod"] == 8.0
    assert feats["S_ext_free_max"] == 8.0
    assert feats["S_ext_n_free_axis"] == 1.0
    assert feats["S_ext_reduce_prod"] == 64.0
    assert feats["S_ext_reduce_max"] == 64.0
    assert feats["S_ext_n_reduce_axis"] == 1.0
    assert feats["S_ext_n_symbolic_axis"] == 0.0


def test_extent_products_saturate_without_building_unbounded_integers():
    # A loop is a reduce iff its body carries an ``Accum``: the two inner loops fold, the outer is free.
    body = parse_body(
        f"""
        for outer in 0..{2**62}:
            for middle in 0..{2**62}:
                for inner in 0..{2**62}:
                    acc <- add(acc, x) over inner
                tot <- add(tot, acc) over middle
        """
    )

    feats = structure_features(body)

    assert feats["S_ext_free_prod"] == 2.0**62
    assert feats["S_ext_reduce_prod"] == 2.0**124


def test_a_symbolic_axis_counts_at_the_size_the_kernel_is_compiled_for():
    """Every extent feature of a symbolic kernel is its static twin's at the same size, and only the count of symbolic
    axes tells the two apart: one kernel at two token counts is two rows."""

    def body(tokens: int, extent: str) -> Body:
        written = parse_body(
            f"""
            for s in 0..{extent}:
                for k in 0..64:
                    x = load a[s, k]
                    acc <- add(acc, x)
                o[s] = acc
            """
        )
        return Body(stmt.rewrite(lambda name: name, axis_fn=lambda axis: _sized(axis, tokens)) for stmt in written)

    def _sized(axis: Axis, tokens: int) -> Axis:
        return axis if axis.extent.is_static else Axis(axis.name, Dim(axis.extent, hint=tokens))

    for tokens in (512, 131072):
        symbolic, static = structure_features(body(tokens, "seq_len")), structure_features(body(tokens, str(tokens)))
        assert (symbolic.pop("S_ext_n_symbolic_axis"), static.pop("S_ext_n_symbolic_axis")) == (1.0, 0.0)
        assert symbolic == static
        assert symbolic["S_ext_free_prod"] == tokens


def test_a_loop_over_a_range_counts_the_steps_it_takes():
    """A split's partial walks its share of the sum in each block, so it does the work of the whole sum once and not once
    per block; a causal row folds the keys up to its own, half of them on average."""
    split = structure_features(
        parse_body(
            """
            for block in 0..8:
                for i in 0..4:
                    for k in block * 16..block * 16 + 16 of 128:
                        x = load a[i, k]
                        acc <- add(acc, x) over k
                    o[block, i] = acc
            """
        )
    )
    whole = structure_features(_rms_body(ext_i=4, ext_k=128))
    assert (split["S_ext_reduce_max"], split["S_ext_serial_cell_work"], split["S_ext_free_prod"]) == (16.0, 16.0, 32.0)
    assert split["S_ext_free_prod"] * split["S_ext_reduce_prod"] == whole["S_ext_free_prod"] * whole["S_ext_reduce_prod"]
    assert split["S_ext_trips"] == 8 * 4 * (16 * 2 + 1)
    causal = parse_body(
        """
        for row in 0..64:
            for k in 0..row + 1 of 64:
                x = load a[row, k]
                acc <- add(acc, x) over k
            o[row] = acc
        """
    )
    assert structure_features(causal)["S_ext_trips"] == 64 * (32.5 * 2 + 1)


def _nested_reduce_body(ext_k1: int = 16, ext_k2: int = 32) -> Body:
    """Free ``i`` over reduce ``k1`` whose step recomputes an inner reduce ``k2`` — the
    recomputation nest shape: a thread serializes ``k1 * k2`` trips per output cell."""
    return parse_body(
        f"""
        for i in 0..8:
            for k1 in 0..{ext_k1}:
                for k2 in 0..{ext_k2}:
                    x = load a[i, k2]
                    inner <- add(inner, x)
                w = multiply(inner, inner)
                s <- add(s, w)
            o[i] = s
        """
    )


def test_serial_cell_work_multiplies_nested_reduces_only():
    """The stamp is the reduce-loop NEST product: a free axis never multiplies, a nested
    reduce does — the recomputation shape ``S_ext_reduce_prod`` cannot see is priced here."""
    assert structure_features(_rms_body(ext_i=8, ext_k=64))["S_ext_serial_cell_work"] == 64.0
    feats = structure_features(_nested_reduce_body(ext_k1=16, ext_k2=32))
    assert feats["S_ext_serial_cell_work"] == 16.0 * 32.0


def test_serial_cell_work_takes_the_max_path_over_sibling_reduces():
    """Sibling reduce loops run in sequence, not nested: the worst path is their max, while
    the flat ``S_ext_reduce_prod`` multiplies them — the two features must disagree here."""
    feats = structure_features(_softmax_body())
    assert feats["S_ext_serial_cell_work"] == 64.0
    assert feats["S_ext_reduce_prod"] == 64.0 * 64.0


def test_serial_cell_work_saturates():
    # A reduce loop is one that accumulates: the nested pair folds a load through ``acc``.
    huge = parse_body(
        f"""
        for outer in 0..{2**62}:
            for inner in 0..{2**62}:
                x = load a[outer, inner]
                acc <- add(acc, x)
            total <- add(total, acc)
        """
    )
    assert structure_features(huge)["S_ext_serial_cell_work"] == 2.0**124


def test_trips_count_every_statement_once_per_enclosing_trip():
    """``S_ext_trips`` is the kernel's work: each leaf once per trip of the loops around it, free loops included —
    the recomputation of a cone per output that no reduce-only stamp sees. The RMS body runs three statements per
    ``k`` trip and one store per ``i``; the nested reduce recomputes its inner loop per ``k1`` step."""
    assert structure_features(_rms_body(ext_i=8, ext_k=64))["S_ext_trips"] == 8 * (64 * 3 + 1)
    feats = structure_features(_nested_reduce_body(ext_k1=16, ext_k2=32))
    assert feats["S_ext_trips"] == 8 * (16 * (32 * 2 + 2) + 1)


def test_trips_count_a_value_the_cells_of_a_row_share_once_a_cell():
    """The body computes a row's norm once and divides every cell of the row by it. Each cell of the grid is computed
    on its own and sums the row again, so the work is one cell's times the cells; the count of what varies stays."""
    body = parse_body(
        """
        for i in 0..8:
            for k in 0..64:
                x = load a[i, k]
                s <- add(s, x)
            for j in 0..64:
                y = load a[i, j]
                z = y / s
                o[i, j] = z
        """
    )
    shared, run = structure_features(body), structure_features(body, cells={"i", "j"})
    assert shared["S_ext_trips"] == 8 * (64 * 2 + 64 * 3)
    assert run["S_ext_trips"] == 8 * 64 * (64 * 2 + 3)
    assert {name for name in run if run[name] != shared[name]} == {"S_ext_trips"}


def test_trips_saturate():
    huge = parse_body(
        f"""
        for outer in 0..{2**62}:
            for inner in 0..{2**62}:
                o[] = x
        """
    )
    assert structure_features(huge)["S_ext_trips"] == 2.0**124


def test_dtype_multiset_needs_the_kernels_buffers():
    feats = structure_features(_rms_body(), {"a": Tensor("a", (8, 64), "f16")})
    assert feats["S_dtype_f16"] == 1.0
    # Without the buffers there are no dtype features.
    assert not any(k.startswith("S_dtype_") for k in structure_features(_rms_body()))


# --- complex, compiled-through-the-loop-passes graphs ----------------------


def _fused_loops(graph: Graph):
    """Run the loop dialect and return ``(fused_graph, [LoopOp, ...])``, each loop op bound to its
    buffers — what its stamps read the dtypes off."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.db import SearchDB  # noqa: PLC0415

    fused = Pipeline.build(LOOP_PASSES).run(graph, ctx=Context(compute_capability=(8, 0)), db=SearchDB())
    return fused, [n.op.with_io(fused, n) for n in fused.nodes.values() if isinstance(n.op, LoopOp)]


def _matmul_chain(shapes: list[tuple[str, tuple[int, int]]], mms: list[tuple[str, str, str, tuple[int, int]]]) -> Graph:
    """Build a frontend matmul graph: ``shapes`` are (id, shape) inputs; ``mms``
    are (out_id, lhs_id, rhs_id, out_shape) MatmulOps applied in order."""
    from emmy.compiler.ir.frontend.ir import MatmulOp  # noqa: PLC0415

    g = Graph()
    for nid, shape in shapes:
        g.add_node(InputOp(), [], Tensor(nid, shape), node_id=nid)
    for out, lhs, rhs, shape in mms:
        g.add_node(MatmulOp(), [lhs, rhs], Tensor(out, shape), node_id=out)
    g.inputs = [nid for nid, _ in shapes]
    g.outputs = [mms[-1][0]]
    return g


def test_triple_matmul_features_include_both_nested_reductions():
    """A chained triple-matmul ``((a@b)@d)`` fuses into one LoopOp whose
    ``S_*`` features describe both nested K reductions."""
    g = _matmul_chain(
        [("a", (64, 128)), ("b", (128, 48)), ("d", (48, 80))],
        [("c", "a", "b", (64, 48)), ("e", "c", "d", (64, 80))],
    )
    fused, loops = _fused_loops(g)
    assert len(loops) == 1
    struct = stamps(loops[0])
    written = loops[0].written_out().body
    assert struct == structure_features(written, loops[0].inputs), "a loop kernel's S_* row is its own body's, written out"
    assert not loops[0].knobs, "and nothing writes it onto the op"
    assert struct["S_n_reduce_loop"] == 2.0
    assert struct["S_ext_n_reduce_axis"] == 2.0
    assert struct["S_ext_reduce_prod"] == 128.0 * 48.0
    assert struct["S_ext_reduce_max"] == 128.0


def test_a_recurrence_is_stamped_where_its_kernel_runs_it():
    """A kernel's identity holds a state's step in a subroutine. Its stamps read the step where the kernel calls it,
    once per step and cell: the loads, the reduction and the work of a step are the kernel's own."""
    carrying = LoopOp(
        body=parse_body(
            """
            sub zero(p0 in 0..8) -> v0:
              let f32 v0 = 0.0
            sub state(p0 in 0..4, p1 in 0..8) -> v2 seed zero[]:
              for a0 in 0..16:
                in0 = load w[p1, a0]
                in1 = load x[p0, a0]
                v0 = in0 * in1
                acc0 <- add(acc0, v0) over a0
              v1 = recur(p0 - 1, p1)
              v2 = acc0 + v1
            for a0 in 0..4:
              for a1 in 0..8:
                v0 = call state[w, x](a0, a1)
                out[a0, a1] = v0
            """
        )
    )
    struct = stamps(carrying)
    assert struct["S_n_load"] == 3.0, "the step's two operands and the state one step back"
    assert struct["S_n_reduce_loop"] == 1.0 and struct["S_ext_reduce_prod"] == 16.0
    assert struct["S_ext_trips"] > 4 * 8 * 16, "a step's product is counted per step and cell"


def test_uncommon_shape_extents_land_in_features():
    """A non-power-of-2 matmul (48×80×96): the free/reduce extents land in the
    ``S_ext_*`` block (max free = N=80, reduce = K=96)."""
    g = _matmul_chain([("a", (48, 96)), ("b", (96, 80))], [("c", "a", "b", (48, 80))])
    fused, loops = _fused_loops(g)
    assert len(loops) == 1
    struct = stamps(loops[0])
    assert struct["S_ext_reduce_max"] == 96.0
    assert struct["S_ext_free_max"] == 80.0


def test_matmul_features_differ_from_reduction():
    """A matmul kernel's structural skeleton differs from a pure reduction's —
    the multiply-accumulate inner vs the single reduce — so the prior can tell
    them apart from features alone."""
    g = _matmul_chain([("a", (48, 96)), ("b", (96, 80))], [("c", "a", "b", (48, 80))])
    _, loops = _fused_loops(g)
    matmul_skel = {k: v for k, v in structure_features(loops[0].body).items() if not k.startswith("S_ext_")}
    rms_skel = {k: v for k, v in structure_features(_rms_body()).items() if not k.startswith("S_ext_")}
    assert matmul_skel != rms_skel


def test_dtype_multiset_stamps_f8_generically():
    """``S_dtype_*`` is generated from buffer dtype NAMES, so an fp8 buffer stamps
    ``S_dtype_f8e4m3`` with no stamp-side change — the fp8 storage-class signal
    ``ShapeKey.from_s_features`` reads (M2a of the FP8 plan)."""
    feats = structure_features(_rms_body(), {"a": Tensor("a", (8, 64), "f8e4m3")})
    assert feats["S_dtype_f8e4m3"] == 1.0


def test_in_graph_fp8_decode_cone_stamps_the_f8_dtype_feature():
    """End to end through the loop dialect: the birth-time decode cone survives the generic
    constant fold and fuses into the matmul kernel, whose dtype multiset carries the fp8 load."""
    from emmy.compiler.ir.base import ConstantOp  # noqa: PLC0415
    from emmy.compiler.ir.frontend.ir import MatmulOp  # noqa: PLC0415
    from emmy.compiler.ir.tensor.ir import ElementwiseOp  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to  # noqa: PLC0415

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 16), "f16"), node_id="x")
    w = g.add_node(
        op=ConstantOp(name="p_w", source_path="layer.weight", source_shape=(16, 8), source_dtype="f8e4m3"),
        inputs=[],
        output=Tensor("w_bits", (16, 8), "f8e4m3"),
    )
    scale = g.add_node(
        op=ConstantOp(name="p_w_scale", source_path="layer.weight_scale", source_shape=(16, 1), source_dtype="f32"),
        inputs=[],
        output=Tensor("w_scale", (16, 1), "f32"),
    )
    cast = g.add_node(op=ElementwiseOp(op="from_f8e4m3"), inputs=[w], output=Tensor("w_dq", (16, 8), "f16"))
    s_bc = broadcast_to(g, scale, (16, 8))
    g.add_node(op=ElementwiseOp(op="multiply"), inputs=[cast, s_bc], output=Tensor("w", (16, 8), "f16"), node_id="w")
    g.add_node(MatmulOp(), ["x", "w"], Tensor("y", (4, 8), "f16"), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    _, loops = _fused_loops(g)
    fp8 = [op for op in loops if stamps(op).get("S_dtype_f8e4m3")]
    assert fp8, "no LoopOp reads an fp8 buffer for the in-graph fp8-B decode cone"
