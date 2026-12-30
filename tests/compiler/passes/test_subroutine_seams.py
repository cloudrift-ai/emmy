"""A cut is a rewrite of a kernel's body with every seam a call: the subroutines the kernel keeps, which name its
repeated work, and each reduction it reads once, made a subroutine where the cut reads the kernel. The subroutine is
the seam, its piece stores the value over the subroutine's parameters, and every call of it reads that store."""

from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.graph import Graph
from emmy.compiler.ir.loop import LoopOp, splice_loops
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.stmt import Body, Call, expand_calls, optimize_body, parse_body, written_out
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._subroutine import cut_subroutines, cuttable_seams, outlined, workspace_orders
from tests.compiler.helpers import key, same_computation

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


def _stored(piece: Body, target, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """What ``piece`` stores of ``target``: its value over the subroutine's parameters, in their order."""
    return _run(piece, arrays).reshape([axis.extent.as_static() for axis in target.axes])


def test_the_cut_reads_a_kernel_as_its_subroutines_over_the_buffers_it_reads():
    """The kernel may be written out; the cut reads it with its repeated work outlined. The product, which the output
    and the row statistic both read, is one subroutine called by both, over the kernel's own buffers, and the outlined
    body is the kernel."""
    kernel, body = _kernel(), _outlined()
    assert set(kernel.inputs) == {"x", "w"}
    (product,) = (target for target in definitions(body) if not tuple(target.body.iter_of_type(Call)))
    assert set(product.buffers) == {"x", "w"}
    readers = [statistic.body for statistic in definitions(body) if statistic is not product] + [body]
    assert len(readers) == 2 and all(product in [call.target for call in reader.iter_of_type(Call)] for reader in readers)
    assert same_computation(body, kernel.body) and key(body) == key(kernel.body)


def test_a_stored_kernel_reads_back_as_itself():
    """A kernel's stored definition is the body fusion built. It reads back as that body and lifts to the kernel it was,
    which is the kernel the same body written out lifts to: the lift reads it so. What stays a subroutine is no part
    of the kernel's identity, which the Loop kernel and its tile read off one body."""
    from emmy.compiler.wire import kernel_identity, kernel_wire

    def lifted(op: LoopOp) -> TileOp:
        return replace(lift_kernel(op), loop=op, outputs=dict(op.outputs))

    kernel = _kernel()
    tile = lifted(kernel)
    stored = Graph.from_wire(kernel_wire(tile))
    (node,) = (node for node in stored.nodes.values() if isinstance(node.op, LoopOp))
    back = node.op.with_io(stored, node)
    assert back.body == kernel.body
    assert kernel_identity(lifted(back)) == kernel_identity(tile)
    flat = kernel.written_out()
    assert not definitions(flat.body) and flat.identity_key() == kernel.identity_key()
    assert kernel_identity(lifted(flat)) == kernel_identity(tile)


def test_a_stored_decision_finds_its_seam():
    """A decision is stored under the kernel's exact identity and names a seam by the key of its value. The
    kernel read back from its stored definition, the kernel over buffers of other names and the kernel fused from
    its loops in another order have that identity and offer that seam under that name: the seams are read off the
    kernel's one form."""
    from emmy.compiler.wire import kernel_identity, kernel_wire

    def offered(op: LoopOp) -> tuple[str, list[str]]:
        tile = replace(lift_kernel(op), loop=op, outputs=dict(op.outputs))
        return kernel_identity(tile), [seam.spelling for seam in cuttable_seams(tile)]

    kernel = _kernel()
    identity, seams = offered(kernel)
    assert seams and all(seam.startswith("PLACE@v_") for seam in seams)
    stored = Graph.from_wire(kernel_wire(replace(lift_kernel(kernel), loop=kernel, outputs=dict(kernel.outputs))))
    (node,) = (node for node in stored.nodes.values() if isinstance(node.op, LoopOp))
    assert offered(node.op.with_io(stored, node)) == (identity, seams)
    assert offered(kernel.rename_buffers({"x": "tokens", "w": "weight", "y": "normed"})) == (identity, seams)
    # The same two loops, the statistic's body written first: fusion's order of its members is no part of the form.
    loops = {"y": LoopOp(body=parse_body(_NORM)), "h": LoopOp(body=parse_body(_PRODUCT))}
    assert offered(splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),))) == (identity, seams)


def test_the_outlined_body_calls_every_seam_named_by_its_content():
    """The outlined body calls the product, which the kernel keeps, and the statistic, a reduction the kernel reads
    once. A subroutine is named by its content, with the parameters a call binds."""
    product, statistic = definitions(_outlined())
    assert product.name.startswith("s_") and [axis.name for axis in product.axes] == ["p0", "p1"]
    assert statistic.name.startswith("s_") and [axis.name for axis in statistic.axes] == ["p0"]


def test_one_subroutine_is_one_key_for_every_call():
    """The output and the statistic call the same product, whichever Python object each call hands out."""
    body = _outlined()
    product, statistic = definitions(body)
    called = [call.target for stmts in (body, statistic.body) for call in stmts.iter_of_type(Call)]
    assert called.count(product) == 2 and set(called) == {product, statistic}


def test_a_seam_is_a_subroutine_a_stored_value_saves_work_for():
    """The product is read by the statistic and by the output, and the statistic by every element of its row."""
    product, statistic = definitions(_outlined())
    assert [seam.target for seam in cuttable_seams(_tile(_kernel()))] == [product, statistic]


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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, shared-outputs): two output regions that share a value are offered as a cut apart "
        "(region_seams), which repeats that value; main offers none"
    ),
)
def test_a_value_the_kernel_stores_and_reads_is_computed_once_and_is_no_seam():
    """The kernel stores the sum and reads it. Lifted, both stand in one nest, whose sum a card's kernel computes once,
    and there is no repeated work to cut."""
    loops = {"h": LoopOp(body=parse_body(_SUM)), "y": LoopOp(body=parse_body(_SQUARE))}
    kernel = splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("h", "h"), ("y", "y")))
    assert str(optimize_body(_tile(kernel).loop_body)).count(" + ") == 1
    assert not definitions(outlined(_tile(kernel)))
    assert not cuttable_seams(_tile(kernel))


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
    arrays["ws"] = _stored(pieces["ws"], product, arrays)
    np.testing.assert_allclose(_run(rest, arrays), want, rtol=1e-6, atol=1e-6)


def test_cuts_compose_and_a_piece_reads_another_pieces_store():
    body = _outlined()
    product, statistic = definitions(body)
    pieces, rest = cut_subroutines(body, {product: "ws_h", statistic: "ws_m"})
    assert set(LoopOp(body=expand_calls(pieces["ws_m"])).inputs) == {"ws_h"}
    assert set(LoopOp(body=expand_calls(rest)).inputs) == {"ws_h", "ws_m"}
    arrays = _inputs()
    want = _run(body, arrays)
    arrays["ws_h"] = _stored(pieces["ws_h"], product, arrays)
    arrays["ws_m"] = _stored(pieces["ws_m"], statistic, arrays)
    np.testing.assert_allclose(_run(rest, arrays), want, rtol=1e-6, atol=1e-6)


def test_the_outlined_body_expands_to_the_stored_kernel():
    """Nothing cut is the kernel itself: the outlined body with every call expanded is the stored body, and computes
    what it computes."""
    kernel, body, arrays = _kernel(), _outlined(), _inputs()
    pieces, rest = cut_subroutines(body, {})
    assert not pieces
    assert written_out(rest).structural_key() == written_out(kernel.body).structural_key()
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
    types is the kernel whose loads do not, and offers the same seams under the same names: a seam is named by the key
    of its value. Each is outlined with its own loads."""

    def kernel(dtype: str) -> LoopOp:
        text = {"h": _PRODUCT.replace("xv =", f"{dtype}xv =").replace("wv =", f"{dtype}wv ="), "y": _NORM}
        loops = {name: LoopOp(body=parse_body(body)) for name, body in text.items()}
        return splice_loops(loops, {("y", "h"): ("h", "h")}, roots=(("y", "y"),))

    plain, typed = kernel(""), kernel("f32 ")
    assert plain.body != typed.body and key(plain.body) == key(typed.body)
    first, second = outlined(_tile(plain)), outlined(_tile(typed))
    assert len(definitions(first)) == len(definitions(second))
    assert [seam.spelling for seam in cuttable_seams(_tile(plain))] == [seam.spelling for seam in cuttable_seams(_tile(typed))]
    assert "f32 " not in str(first) and str(second).count("f32 ") == str(second).count("= load")


# One loop read as three digits and a remainder: ``i / 64`` is constant on 64 positions of ``i``, ``i / 2 % 16`` on
# two, ``i % 64`` and ``i % 2`` on one.
_DIGITS = """\
sub digits(p0 in 0..8, p1 in 0..64, p2 in 0..2, p3 in 0..16, p4 in 0..4) -> v0:
  v0 = load x[p0, p1, p2, p3, p4]
for i in 0..512:
  for j in 0..4:
    v1 = call digits[x](i / 64, i % 64, i % 2, i / 2 % 16, j)
    out[i, j] = v1
"""


def test_a_workspace_is_laid_out_by_how_slowly_each_argument_moves_along_its_readers_walk() -> None:
    """The layout rule is one key: a coordinate stands by how slowly its argument moves along the reader's walk.
    Between loops that is the loop's depth, so what reads the outer loop stands ahead of what reads the inner one.
    Inside one loop it is the block of positions the argument is constant on: a quotient ahead of the digit below
    it, ahead of the remainders, which is the order the reader's walk of the loop is contiguous in. Arguments that
    move alike keep the order of their parameters."""
    body = parse_body(_DIGITS)
    (target,) = definitions(body)
    assert workspace_orders(body, (target,))[target] == (0, 3, 1, 2, 4)


# One argument under a mask: its test reads the inner loop, the value it selects the outer one.
_MASKED = """\
sub masked(p0 in 0..4, p1 in 0..8, p2 in 0..8) -> v0:
  v0 = load x[p0, p1, p2]
for i in 0..8:
  for j in 0..4:
    v1 = call masked[x](j, j < 2 ? i : 0, (j < 2 ? i / 4 : 0) + 1)
    out[i, j] = v1
"""


def test_an_argument_under_a_mask_stands_where_the_values_it_selects_stand() -> None:
    """A select's test says which of its values stands, not where. So an argument ``j < 2 ? i : 0`` moves as ``i``
    moves, though its test reads the inner loop, and it stands ahead of the argument that addresses with ``j``. A
    mask inside a sum is read the same way: ``(j < 2 ? i / 4 : 0) + 1`` is constant on four positions of ``i``."""
    body = parse_body(_MASKED)
    (target,) = definitions(body)
    assert workspace_orders(body, (target,))[target] == (2, 1, 0)


# A subroutine called inside another: the inner call's arguments are the outer subroutine's parameters, which stand
# in another order than the loops their caller binds them to.
_NESTED = """\
sub inner(p0 in 0..4, p1 in 0..8) -> v0:
  v0 = load x[p0, p1]
sub outer(p0 in 0..4, p1 in 0..8) -> v2:
  v1 = call inner[x](p0, p1)
  v2 = exp(v1)
for i in 0..8:
  for j in 0..4:
    v3 = call outer[x](j, i)
    out[i, j] = v3
"""


def test_a_call_inside_a_subroutine_is_walked_through_the_subroutines_own_call() -> None:
    """Inside a subroutine's body a parameter is a name for the argument its caller binds to it. The reader's walk
    is read through it: the inner workspace stands by the loops of the kernel, the outer loop's coordinate ahead,
    and not by where a parameter stands in the outer subroutine's list."""
    body = parse_body(_NESTED)
    by_name = {target.name: target for target in definitions(body)}
    orders = workspace_orders(body, tuple(by_name.values()))
    assert orders[by_name["outer"]] == (1, 0) and orders[by_name["inner"]] == (1, 0)


# One argument a constant: the call reads one row of the value at every position of its loops.
_CONSTANT = """\
sub rows(p0 in 0..4, p1 in 0..8, p2 in 0..3) -> v0:
  v0 = load x[p0, p1, p2]
for i in 0..8:
  for j in 0..4:
    v1 = call rows[x](j, i, 2)
    out[i, j] = v1
"""


def test_an_argument_that_reads_no_loop_is_the_slowest_and_stands_first() -> None:
    """A constant moves along no loop of the reader's walk, so by the key's own measure it is slower than every
    argument that does, and its coordinate stands first: what the walk reads of the workspace is one block of it."""
    body = parse_body(_CONSTANT)
    (target,) = definitions(body)
    assert workspace_orders(body, (target,))[target] == (2, 1, 0)
