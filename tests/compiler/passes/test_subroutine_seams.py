"""A cut is a rewrite of a kernel's outlined body: the body computed from the kernel written out, with every seam a
call. The subroutine is the seam, its piece stores the value over the subroutine's parameters, and every call of it
reads that store. The kernel itself keeps the subroutines fusion built, a reduction each."""

from dataclasses import replace

import numpy as np

from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp, splice_loops
from emmy.compiler.ir.loop.assembly import definitions, written_out
from emmy.compiler.ir.stmt import Accum, Body, Call, Loop, expand_calls, normalize_body, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._subroutine import cut_subroutines, cuttable_seams, outlined, realize

_PRODUCT = """
for i in 0..4:
    for j in 0..6:
        for k in 0..5:
            xv = load x[i, k]
            wv = load w[j, k]
            p = multiply(xv, wv)
            s <- add(s, p) over k
        h[i, j] = s
"""

# A row statistic of the product, and the product over it: the product is read by the output and by the statistic.
_NORM = """
for i in 0..4:
    for j in 0..6:
        hv = load h[i, j]
        sq = multiply(hv, hv)
        m <- add(m, sq) over j
    for c in 0..6:
        hc = load h[i, c]
        o = divide(hc, m)
        y[i, c] = o
"""


def _kernel() -> LoopOp:
    loops = {"h": LoopOp(body=parse_body(_PRODUCT)), "y": LoopOp(body=parse_body(_NORM))}
    return splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),))


def _tile(kernel: LoopOp) -> TileOp:
    return replace(lift_kernel(kernel), loop=kernel)


def _outlined() -> Body:
    return outlined(_tile(_kernel()))


def _run(body: Body, arrays: dict[str, np.ndarray]) -> np.ndarray:
    op = LoopOp(body=expand_calls(body))
    return op.forward(*(arrays[name] for name in op.inputs))


def _inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {"x": rng.standard_normal((4, 5)).astype(np.float32), "w": rng.standard_normal((6, 5)).astype(np.float32)}


def test_a_kernel_keeps_its_subroutines_and_reads_its_buffers_through_them():
    """Fusion leaves each reduction a call of its subroutine, and forming a kernel writes none out. The kernel's
    inputs are read through them, and the outlined body, written out, is the kernel written out."""
    kernel = _kernel()
    assert len(definitions(kernel.body)) == 2 and set(kernel.inputs) == {"x", "w"}
    assert LoopOp(body=kernel.body).body == kernel.body
    assert written_out(_outlined()).structural_key() == written_out(kernel.body).structural_key()


def test_a_kernel_is_stored_with_its_subroutines_and_reads_back_as_itself():
    """A kernel's stored definition is the body fusion built, its subroutines kept. It reads back as that body and
    lifts to the kernel it was, which is the kernel the same body written out lifts to: the lift reads it so."""
    from emmy.compiler.wire import kernel_identity, kernel_wire

    def lifted(op: LoopOp) -> TileOp:
        return replace(lift_kernel(op), loop=op, outputs=dict(op.outputs))

    kernel = _kernel()
    tile = lifted(kernel)
    stored = Graph.from_wire(kernel_wire(tile))
    (node,) = (node for node in stored.nodes.values() if isinstance(node.op, LoopOp))
    back = node.op.with_io(stored, node)
    assert back.body == kernel.body and len(definitions(back.body)) == 2
    assert kernel_identity(lifted(back)) == kernel_identity(tile)
    flat = kernel.written_out()
    assert not definitions(flat.body) and flat.identity_key(structural=False) != kernel.identity_key(structural=False)
    assert kernel_identity(lifted(flat)) == kernel_identity(tile)


def test_the_outlined_body_calls_every_seam_named_by_its_content():
    """The outlined body calls the product, which its output and its row statistic both read, the statistic, which
    every element of a row reads, and the value the kernel stores. A subroutine is named by its content, with the
    parameters a call binds."""
    product, statistic, output = definitions(_outlined())
    assert product.name.startswith("s_") and [axis.name for axis in product.axes] == ["p0", "p1"]
    assert statistic.name.startswith("s_") and [axis.name for axis in statistic.axes] == ["p0"]
    assert [axis.name for axis in output.axes] == ["p0", "p1"]


def test_one_subroutine_is_one_key_for_every_call():
    """The output and the statistic call the same product, whichever Python object each call hands out. The value
    the kernel stores is a subroutine like the ones it reads."""
    body = _outlined()
    product, statistic, output = definitions(body)
    called = [call.target for stmts in (body, output.body, statistic.body) for call in stmts.iter_of_type(Call)]
    assert called.count(product) == 2 and set(called) == {product, statistic, output}


def test_a_seam_is_a_subroutine_a_stored_value_saves_work_for():
    """The product is read by the statistic and by the output, and the statistic by every element of its row. The
    output's value is only stored: a cut of it would store it and copy it."""
    product, statistic, _ = definitions(_outlined())
    assert [seam.target for seam in cuttable_seams(_tile(_kernel()))] == [product, statistic]


def test_the_outlined_body_reads_back_as_itself():
    """The text of an outlined body is its body with its subroutines ahead of it: read back and normalized, it is the
    same body, and its calls name the same subroutines."""
    body = _outlined()
    again = normalize_body(parse_body(str(body)))
    assert again == body and set(definitions(again)) == set(definitions(body))


_SUM = """
for i in 0..4:
    for j in 0..6:
        xv = load x[i, j]
        wv = load w[i, j]
        s = add(xv, wv)
        h[i, j] = s
"""

_SQUARE = """
for i in 0..4:
    for j in 0..6:
        hv = load h[i, j]
        o = multiply(hv, hv)
        y[i, j] = o
"""


def test_a_value_the_kernel_stores_and_reads_is_one_seam():
    """The kernel stores the sum and reads it: it computes the sum once, and its store and its reader call one
    subroutine, the kernel's one seam."""
    loops = {"h": LoopOp(body=parse_body(_SUM)), "y": LoopOp(body=parse_body(_SQUARE))}
    kernel = splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("h", "h"), ("y", "y")))
    assert str(kernel.body).count(" + ") == 1
    total, _ = definitions(outlined(_tile(kernel)))
    assert [seam.target for seam in cuttable_seams(_tile(kernel))] == [total]


def test_a_cut_stores_the_subroutine_and_every_call_reads_the_store():
    body = _outlined()
    product, *_ = definitions(body)
    pieces, rest = cut_subroutines(body, {product: "ws"})
    piece = LoopOp(body=expand_calls(pieces["ws"]))
    reader = LoopOp(body=expand_calls(rest))
    assert set(piece.inputs) == {"x", "w"} and set(piece.outputs) == {"ws"}
    # The statistic and the output both read the store: no product is left in the reader.
    assert set(reader.inputs) == {"ws"}
    arrays = _inputs()
    want = _run(body, arrays)
    arrays["ws"] = _run(pieces["ws"], arrays).reshape(4, 6)
    np.testing.assert_allclose(_run(rest, arrays), want, rtol=1e-6, atol=1e-6)


def test_cuts_compose_and_a_piece_reads_another_pieces_store():
    body = _outlined()
    product, statistic, _ = definitions(body)
    pieces, rest = cut_subroutines(body, {product: "ws_h", statistic: "ws_m"})
    assert set(LoopOp(body=expand_calls(pieces["ws_m"])).inputs) == {"ws_h"}
    assert set(LoopOp(body=expand_calls(rest)).inputs) == {"ws_h", "ws_m"}
    arrays = _inputs()
    want = _run(body, arrays)
    arrays["ws_h"] = _run(pieces["ws_h"], arrays).reshape(4, 6)
    arrays["ws_m"] = _run(pieces["ws_m"], arrays).reshape(4)
    np.testing.assert_allclose(_run(rest, arrays), want, rtol=1e-6, atol=1e-6)


def test_the_outlined_body_expands_to_the_stored_kernel():
    """Nothing cut is the kernel itself: the outlined body with every call expanded is the stored body, and computes
    what it computes."""
    kernel, body, arrays = _kernel(), _outlined(), _inputs()
    pieces, rest = cut_subroutines(body, {})
    assert not pieces
    assert LoopOp(body=expand_calls(rest)).body.structural_key() == written_out(kernel.body).structural_key()
    np.testing.assert_allclose(kernel.forward(*(arrays[name] for name in kernel.inputs)), _run(body, arrays), rtol=1e-6)


def test_a_size_hint_changes_no_seam_name_and_each_outlined_body_keeps_its_own():
    """A size hint guides tuning and is no part of a kernel's identity, so a kernel offers the same seams whatever
    size its program was hinted at. Two such kernels, written out, are equal bodies, and each is outlined with its
    own hint."""

    def kernel(extent: str) -> LoopOp:
        text = {"h": _PRODUCT.replace("0..4", f"0..{extent}"), "y": _NORM.replace("0..4", f"0..{extent}")}
        loops = {name: LoopOp(body=parse_body(body)) for name, body in text.items()}
        return splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),))

    plain, hinted = kernel("rows"), kernel("rows~4096")
    assert written_out(plain.body) == written_out(hinted.body)
    assert written_out(plain.body).exact_hash != written_out(hinted.body).exact_hash
    first, second = outlined(_tile(plain)), outlined(_tile(hinted))
    assert [target.name for target in definitions(first)] == [target.name for target in definitions(second)]
    assert "~4096" not in str(first) and "~4096" in str(second)


def test_the_type_a_load_says_changes_no_seam_and_each_outlined_body_keeps_its_own():
    """A load's type is its buffer's fact and no part of a kernel's identity, so a kernel whose loads say their
    types is the kernel whose loads do not, and offers the same seams under the same names. Each is outlined with
    its own loads: the statistic, which holds no load, is not one subroutine shared by the two."""

    def kernel(dtype: str) -> LoopOp:
        text = {"h": _PRODUCT.replace("xv =", f"{dtype}xv =").replace("wv =", f"{dtype}wv ="), "y": _NORM}
        loops = {name: LoopOp(body=parse_body(body)) for name, body in text.items()}
        return splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),))

    plain, typed = kernel(""), kernel("f32 ")
    assert plain.body != typed.body and plain.identity_key(structural=False) == typed.identity_key(structural=False)
    first, second = outlined(_tile(plain)), outlined(_tile(typed))
    assert [target.name for target in definitions(first)] == [target.name for target in definitions(second)]
    assert [seam.spelling for seam in cuttable_seams(_tile(plain))] == [seam.spelling for seam in cuttable_seams(_tile(typed))]
    assert "f32 " not in str(first) and str(second).count("f32 ") == str(second).count("= load")


# A statistic of one head read at every cell of the head: the sum reads the cell's coordinate only as its head.
_HEAD_NORM = """
for t in 0..3:
    for c in 0..8:
        for k in 0..4:
            xk = load x[t, c / 4, k]
            sq = multiply(xk, xk)
            m <- add(m, sq) over k
        xc = load x[t, c / 4, c % 4]
        o = divide(xc, m)
        y[t, c] = o
"""


def test_a_value_read_only_at_a_quotient_is_a_subroutine_over_the_quotient():
    """The head's statistic reads the cell only as ``c / 4``: its subroutine is over the head, every cell of the head
    calls it at ``c / 4``, and a cut stores one value per head; the pieces compute the fused kernel's value."""
    kernel = LoopOp(body=parse_body(_HEAD_NORM))
    body = outlined(_tile(kernel))
    (statistic,) = [target for target in definitions(body) if target.body.accums]
    assert [axis.extent.as_static() for axis in statistic.axes] == [3, 2]
    assert all(str(call.args[1]).endswith("/ 4") for call in body.iter_of_type(Call) if call.target == statistic)
    pieces, rest = cut_subroutines(body, {statistic: "ws"})
    arrays = {"x": np.random.default_rng(0).standard_normal((3, 2, 4)).astype(np.float32)}
    want = LoopOp(body=kernel.body).forward(arrays["x"])
    arrays["ws"] = _run(pieces["ws"], arrays)
    assert arrays["ws"].size == 6
    arrays["ws"] = arrays["ws"].reshape(3, 2)
    np.testing.assert_allclose(_run(rest, arrays), want, rtol=1e-6, atol=1e-6)


# A normalized query read by two reductions: one over each head's value columns, one over the columns flattened. The
# second reads the first's value at another coordinate only once the normalized query each calls is put back in.
_QUERY_TIMES_STATE = """
for t in 0..3:
    for h in 0..2:
        for c in 0..4:
            for k in 0..4:
                xk = load q[t, h, k]
                sq = multiply(xk, xk)
                m <- add(m, sq) over k
            r = rsqrt(m)
            for j in 0..4:
                xq = load q[t, h, j]
                qn = multiply(xq, r)
                sv = load s[h, j, c]
                p = multiply(qn, sv)
                acc <- add(acc, p) over j
            y[t, h, c] = acc
    for f in 0..8:
        for k2 in 0..4:
            xk2 = load q[t, f / 4, k2]
            sq2 = multiply(xk2, xk2)
            m2 <- add(m2, sq2) over k2
        r2 = rsqrt(m2)
        for j2 in 0..4:
            xq2 = load q[t, f / 4, j2]
            qn2 = multiply(xq2, r2)
            sv2 = load s[f / 4, j2, f % 4]
            p2 = multiply(qn2, sv2)
            acc2 <- add(acc2, p2) over j2
        e = exp(acc2)
        z[t, f] = e
"""


def test_a_value_read_at_flattened_coordinates_is_a_call_so_a_cut_replaces_every_read():
    """The reduction over the flattened columns is the one over head and column, read at ``(f / 4, f % 4)``: every
    reader of the normalized query calls one subroutine, a cut of it leaves no read of the query behind, and the
    pieces compute the fused kernel's values."""
    kernel = LoopOp(body=parse_body(_QUERY_TIMES_STATE))
    body = outlined(_tile(kernel))
    (normalized,) = [
        target for target in definitions(body) if not target.body.accums and any(load.input == "q" for load in target.body.loads)
    ]
    assert [axis.extent.as_static() for axis in normalized.axes] == [3, 2, 4]
    assert len([target for target in definitions(body) if target.body.accums and "s" in target.buffers]) == 1
    pieces, rest = cut_subroutines(body, {normalized: "ws"})
    assert "q" not in LoopOp(body=expand_calls(rest)).inputs
    rng = np.random.default_rng(0)
    arrays = {"q": rng.standard_normal((3, 2, 4)).astype(np.float32), "s": rng.standard_normal((2, 4, 4)).astype(np.float32)}
    want = dict(zip(LoopOp(body=expand_calls(kernel.body)).outputs, _run(kernel.body, arrays), strict=True))
    arrays["ws"] = _run(pieces["ws"], arrays).reshape(3, 2, 4)
    for name, got in zip(LoopOp(body=expand_calls(rest)).outputs, _run(rest, arrays), strict=True):
        np.testing.assert_allclose(got, want[name], rtol=1e-5, atol=1e-5)


# A contraction over ``d`` whose state operand is one per chunk of 4 tokens, read at ``t / 4``, and whose query
# operand is read at the token itself: the chunk and the position in it wear one name.
_CHUNK_STATE_TIMES_QUERY = """
for t in 0..8:
    for h in 0..2:
        for j in 0..3:
            for d in 0..4:
                sv = load s[t / 4, h, j, d]
                qv = load q[t, h, d]
                p = multiply(sv, qv)
                acc <- add(acc, p) over d
            e = exp(acc)
            y[t, h, j] = e
"""


def test_a_piece_whose_contraction_reads_a_coordinate_at_a_quotient_and_whole_loops_over_both_halves():
    """Cut at the contraction, the piece that stores it loops over the chunk and the position in it, so neither
    operand depends on the coordinate the other is read at; the workspace keeps the token, so the piece that reads it
    is unchanged, and the pieces compute the fused kernel's values."""
    shapes = {"s": (2, 2, 3, 4), "q": (8, 2, 4)}
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, dtype=F32), node_id=name)
    kernel = LoopOp(body=parse_body(_CHUNK_STATE_TIMES_QUERY))
    graph.add_node(kernel, list(shapes), outputs=[Tensor("y", (8, 2, 3), dtype=F32)], node_id="y")
    graph.inputs, graph.outputs = list(shapes), ["y"]
    graph = Pipeline.build(["tile/lift"]).run(graph)
    node = graph.nodes["y"]
    node.op = node.op.with_io(graph, node)
    (seam,) = [seam for seam in cuttable_seams(node.op) if isinstance(seam.target.body.definitions[seam.target.result], Accum)]
    fragment = realize(node, (seam,))
    producer, reader = (fragment.nodes[name] for name in fragment.topological_order() if isinstance(fragment.nodes[name].op, TileOp))
    assert [axis.extent.as_static() for axis in producer.op.axes][:2] == [2, 4]
    assert [loop.axis.extent.as_static() for loop in producer.op.loop.body.iter_of_type(Loop)][:2] == [2, 4]
    assert producer.outputs[0].shape == (8, 2, 3)
    assert reader.op.loop.body[0].axis.extent.as_static() == 8
    rng = np.random.default_rng(0)
    arrays = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()}
    want = kernel.forward(*(arrays[name] for name in kernel.inputs))
    loop = producer.op.loop
    arrays[producer.outputs[0].name] = loop.forward(*(arrays[name] for name in loop.inputs))
    loop = reader.op.loop
    np.testing.assert_allclose(loop.forward(*(arrays[name] for name in loop.inputs)), want, rtol=1e-5, atol=1e-5)
