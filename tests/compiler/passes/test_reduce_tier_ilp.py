"""The reduce tier's ILP replication and the names it must NOT rename.

``_tile_reduce_axis`` copies the reduce body once per register chain, suffixing per-copy SSA
names. A name the body READS but does not DEFINE is one shared value (a hoisted scalar load, a
provider chain emitted ahead of the loop) — renaming its uses emits an undefined identifier at
nvcc. The Expression channel (``s.expressions()``) was already protected; ``Assign`` args travel the
SSA-deps channel (``s.deps()``), surfaced by DeepSeek-V4 post4096's two-cut piece
(``identifier "in3__r1" is undefined``).
"""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest

from emmy.compiler.dtype import F16, F32
from emmy.compiler.graph import Node, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.schedule import Reduce
from emmy.compiler.ir.stmt import Accum, Body, parse_body
from emmy.compiler.pipeline.passes.lowering.kernel._factor import Ctx, _tile_reduce_axis, combine_tail


def _names_read(stmts) -> set[str]:
    out: set[str] = set()
    for s in stmts:
        out.update(s.deps())
        for e in s.expressions():
            out.update(e.free_vars())
        for b in s.nested():
            out |= _names_read(b)
    return out


def test_an_external_ssa_read_is_shared_by_every_ilp_copy() -> None:
    from tests.compiler.terms import projection, reduction, slab

    # ``alpha`` is a per-row value the fold closes over through an operand term — hoisted ahead
    # of the loop by the lowering, one binding every ILP copy reads.
    alpha = projection((), parse_body("alpha = load s[m]"), results=("alpha",))
    red = reduction("k", (slab("x_e", "x", "m", "k"), alpha), parse_body("acc__v = multiply(x_e, alpha)"), ("acc",))
    axes = (Axis("m", 4), Axis("k", 128))
    sched = SimpleNamespace(
        get=lambda *_: None, tile=SimpleNamespace(axes=axes), axis_of=lambda name: next(a for a in axes if a.name == name)
    )
    ctx = Ctx(grid=(Axis("m", 4),), inputs={}, output="o", sched=sched)

    _state, fold, _close, _lane = _tile_reduce_axis(red, ((red, Reduce.of(reg=2)),), ctx, tail=(), out_val="acc")

    read = _names_read(fold)
    assert "alpha__r1" not in read, "the shared external value must not be renamed per copy"
    assert "alpha" in read
    assert any(name.endswith("__r1") for name in read), "the per-copy chains themselves still rename"


@pytest.mark.parametrize(("op", "dtype", "masked"), [("maximum", F16, False), ("add", F32, False), ("maximum", F16, True)])
def test_ilp_merge_keeps_the_streaming_accumulator_dtype(op, dtype, masked):
    """Register partials merge into the existing carrier; they cannot change its declaration's dtype. A masked copy
    clamps its tail to an f32 identity, so its own carrier is f32, and its merge still takes copy 0's: a carrier read
    after the merge at another dtype than its declaration's emits ``float - __half``, which nvcc refuses."""
    from tests.compiler.terms import reduction, slab

    axis = Axis("k", 2)
    fold = reduction(axis, (slab("x_e", "x", "k"),), parse_body("acc__v = copy(x_e)"), ("acc",), op)
    tail = ["init f32 b__id = -1e+30", "b__m = select:", "    b when k + 2 < 3", "    b__id when 1"] if masked else []
    step = ["a = load x[k]", f"acc <- {op}(acc, a)", "b = load x[k + 2]", *tail, f"acc__r1 <- {op}(acc__r1, {'b__m' if masked else 'b'})"]
    loop = parse_body("\n".join(["for k in 0..2:", *(f"    {line}" for line in step)]))
    body = Body((*loop, *combine_tail(fold, reg=2, coop=1, lane=None)))
    kernel = KernelOp(body=body, inputs={"x": Tensor("x", (4,), F16)})
    stamped = import_module("emmy.compiler.pipeline.passes.lowering.materialize.030_stamp_types").rewrite(
        Node(id="out", op=kernel, inputs=["x"], outputs=())
    )
    accumulators = [stmt for stmt in stamped.body.iter() if isinstance(stmt, Accum)]
    assert len(accumulators) == 3
    assert {stmt.dtype for stmt in accumulators if stmt.name == "acc"} == {dtype}
    assert {stmt.dtype for stmt in accumulators if stmt.name == "acc__r1"} == {F32 if masked else dtype}


@pytest.mark.parametrize("op", ["maximum", "add"])
def test_an_integer_state_combines_across_threads_at_its_own_dtype(op):
    """The cross-thread combine is built before the stamps type its state. An ``i64`` maximum or sum is stamped as
    such and folds through ``i64`` slabs and shuffles: through f32 it would round past 2**24."""
    from emmy.compiler.dtype import I64
    from emmy.compiler.ir.kernel.ir import Smem, TreeHalve, WarpShuffle
    from tests.compiler.terms import reduction, slab

    fold = reduction(Axis("k", 256), (slab("x_e", "x", "k"),), parse_body("acc__v = copy(x_e)"), ("acc",), op)
    loop = parse_body(f"for k in 0..256:\n    a = load x[k]\n    acc <- {op}(acc, a)")
    body = Body((*loop, *combine_tail(fold, reg=1, coop=256, lane=Axis("t", 256))))
    kernel = KernelOp(body=body, inputs={"x": Tensor("x", (256,), I64)})
    stamped = import_module("emmy.compiler.pipeline.passes.lowering.materialize.030_stamp_types").rewrite(
        Node(id="out", op=kernel, inputs=["x"], outputs=())
    )
    combines = [stmt for stmt in stamped.body.iter() if isinstance(stmt, (WarpShuffle, TreeHalve, Smem, Accum))]
    assert {type(stmt) for stmt in combines} == {WarpShuffle, TreeHalve, Smem, Accum}
    assert {stmt.dtype for stmt in combines} == {I64}


def test_a_masked_copy_of_a_welford_fold_leaves_every_state_where_it_was() -> None:
    """Softmax absorbs a score clamped to its pivot's identity; no element is absent from a variance, which counts
    it. A Welford copy past the walk's end folds the identity of each state's own accumulation instead."""
    from emmy.compiler.ir.stmt import Init, Loop
    from tests.compiler.passes.test_twisted_rewrite import _mean_of_sum, _rewrite, _sum_sq_dev, _sum_x, _twisted_folds

    root, axes = _rewrite(_sum_x(), _mean_of_sum(), _sum_sq_dev())
    (fold,) = _twisted_folds(root)
    sched = SimpleNamespace(
        get=lambda *_: None, tile=SimpleNamespace(axes=axes), axis_of=lambda name: next(a for a in axes if a.name == name)
    )
    ctx = Ctx(grid=(axes[0],), inputs={}, output="o", sched=sched)

    # 128 threads, two chains each, over 128 elements: the second chain of every thread is past the end.
    _state, body, _close, _lane = _tile_reduce_axis(fold, ((fold, Reduce.of(coop=128, reg=2)),), ctx, tail=(), out_val="acc1")

    (loop,) = [stmt for stmt in body if isinstance(stmt, Loop)]
    clamps = {stmt.name: stmt.identity for stmt in loop.body if isinstance(stmt, Init)}
    assert clamps == {f"{state}__r1__id": 0.0 for state in fold.as_reduction().states}
