"""A cut is a rewrite of fusion's body with calls: the subroutine is the seam, its piece stores the value over the
subroutine's parameters, and every call of it reads that store."""

import numpy as np

from emmy.compiler.ir.loop import LoopOp, splice_loops
from emmy.compiler.ir.loop.assembly import Program, Splicer, definitions, expand_calls, seams
from emmy.compiler.ir.stmt import Body, Call, parse_body
from emmy.compiler.pipeline.passes.tile._subroutine import cut_subroutines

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


def _fused() -> Body:
    loops = {"h": LoopOp(body=parse_body(_PRODUCT)), "y": LoopOp(body=parse_body(_NORM))}
    program = Program({tag: op.analyze() for tag, op in loops.items()}, {("y", "h"): ("h", "h")})
    return Splicer(program, roots=(("y", "y"),)).compact()


def _run(body: Body, arrays: dict[str, np.ndarray]) -> np.ndarray:
    op = LoopOp(body=expand_calls(body))
    return op.forward(*(arrays[name] for name in op.inputs))


def _inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {"x": rng.standard_normal((4, 5)).astype(np.float32), "w": rng.standard_normal((6, 5)).astype(np.float32)}


def test_one_subroutine_is_one_key_for_every_call():
    """The output and the statistic call the same product, whichever Python object each call hands out. The value
    the region stores is a subroutine like the ones it reads."""
    body = _fused()
    product, statistic, output = definitions(body)
    called = [call.target for stmts in (body, output.body, statistic.body) for call in stmts.iter_of_type(Call)]
    assert called.count(product) == 2 and set(called) == {product, statistic, output}


def test_a_seam_is_a_subroutine_a_stored_value_saves_work_for():
    """The product is read by the statistic and by the output, and the statistic by every element of its row. The
    output's value is called once, at every coordinate of its scope: storing it would only copy it."""
    body = _fused()
    product, statistic, _ = definitions(body)
    assert seams(body) == (product, statistic)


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


def test_a_value_the_region_stores_and_reads_is_one_subroutine():
    """The region stores the sum and reads it. The store and the reader call one subroutine, so the sum is a seam
    and the kernel computes it once."""
    loops = {"h": LoopOp(body=parse_body(_SUM)), "y": LoopOp(body=parse_body(_SQUARE))}
    program = Program({tag: op.analyze() for tag, op in loops.items()}, {("y", "h"): ("h", "h")})
    body = Splicer(program, roots=(("h", "h"), ("y", "y"))).compact()
    total, _ = definitions(body)
    assert seams(body) == (total,)
    kernel = splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("h", "h"), ("y", "y")))
    assert str(kernel.expanded.body).count(" + ") == 1


def test_a_cut_stores_the_subroutine_and_every_call_reads_the_store():
    body = _fused()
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
    body = _fused()
    product, statistic, _ = definitions(body)
    pieces, rest = cut_subroutines(body, {product: "ws_h", statistic: "ws_m"})
    assert set(LoopOp(body=expand_calls(pieces["ws_m"])).inputs) == {"ws_h"}
    assert set(LoopOp(body=expand_calls(rest)).inputs) == {"ws_h", "ws_m"}
    arrays = _inputs()
    want = _run(body, arrays)
    arrays["ws_h"] = _run(pieces["ws_h"], arrays).reshape(4, 6)
    arrays["ws_m"] = _run(pieces["ws_m"], arrays).reshape(4)
    np.testing.assert_allclose(_run(rest, arrays), want, rtol=1e-6, atol=1e-6)


def test_the_body_with_calls_expands_to_the_fused_kernel():
    """Nothing cut is the fused kernel fusion already hands the lift."""
    body = _fused()
    pieces, rest = cut_subroutines(body, {})
    assert not pieces
    assert LoopOp(body=expand_calls(rest)).body.structural_key() == LoopOp(body=expand_calls(body)).body.structural_key()


def _kernel() -> LoopOp:
    loops = {"h": LoopOp(body=parse_body(_PRODUCT)), "y": LoopOp(body=parse_body(_NORM))}
    return splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),))


def test_fusion_keeps_the_calls_of_its_seams():
    """The fused kernel calls the product, which its output and its row statistic both read, and the statistic,
    which every element of a row reads, and holds every other value itself. A subroutine is named by its content,
    with the parameters a call binds."""
    kernel = _kernel()
    product, statistic = definitions(kernel.body)
    assert product.name.startswith("s_") and [axis.name for axis in product.axes] == ["p0", "p1"]
    assert statistic.name.startswith("s_") and [axis.name for axis in statistic.axes] == ["p0"]
    assert len(kernel.body.iter_of_type(Call)) == 2 and set(kernel.inputs) == {"x", "w"}


def test_a_kernel_with_calls_reads_back_as_itself():
    """The text of a kernel is its body with its subroutines ahead of it: read back, it is the same kernel, and its
    calls name the same subroutines as the kernel fusion built."""
    kernel = _kernel()
    again = LoopOp(body=parse_body(str(kernel.body)))
    assert again.body == kernel.body and again.name == kernel.name
    assert set(definitions(again.body)) == set(definitions(kernel.body))


def test_the_expanded_kernel_holds_every_operation_and_computes_the_same():
    """With every call expanded the kernel holds no call: it is the region spliced whole, and the host runner, which
    runs the expanded kernel, computes what the pieces of a cut compute."""
    kernel, arrays = _kernel(), _inputs()
    loops = {"h": LoopOp(body=parse_body(_PRODUCT)), "y": LoopOp(body=parse_body(_NORM))}
    whole = splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),), whole=True)
    assert not definitions(kernel.expanded.body) and kernel.expanded.body == whole.body
    assert whole.expanded is whole
    np.testing.assert_allclose(kernel.forward(*(arrays[name] for name in kernel.inputs)), _run(_fused(), arrays), rtol=1e-6)
