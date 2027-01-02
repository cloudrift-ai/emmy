"""A computed operand cone is evaluated once per value it stands for — never once per reader.

Two ways the cone re-derived what it had already computed:

- Attention's output is normalized by its own row sum, and the tree forms the softmax fold twice on
  the way — once under the normalize, once under the reciprocal it derives — as two equal ``Fold``
  nodes it could not share. The o_proj's compute fill replicates the cone per cell, so lowering both
  declared every state of that fold twice in one scope (``acc3__c3 has already been declared``: the
  prefill SDPA + o_proj + residual target on every card). The seam keeps the first lowering only.
- The cone's row-invariant prologue belongs ahead of the K-loop, and the gmem-direct register tile
  emitted it inside — so a fused norm→linear re-derived the row's whole statistic once per
  contraction step, and once per register row on top.

No GPU."""

from __future__ import annotations

from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.schedule import Tile, Work
from emmy.compiler.ir.schedule.views import cone_seam
from emmy.compiler.ir.stmt import Accum, Body, Load, Loop, optimize_body, parse_body
from emmy.compiler.pipeline import CUDA_PASSES, TILE_LOWERING, Pipeline
from emmy.compiler.pipeline.passes.lowering.kernel._atom import _hoist_k_invariant, reduce_codegen, store_sink
from emmy.compiler.pipeline.passes.lowering.kernel._tiling import atomize, grid_tile, register_tile, unit_tile
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.terms import contraction, projection, reduction, slab

S = Axis("s", Dim(8))
M, N, K, J = Axis("m", Dim(64)), Axis("n", Dim(64)), Axis("k", Dim(32)), Axis("j", Dim(32))


def _pv():
    """The P·V fold over the key axis, reading the contraction axis ``k`` of the o_proj it feeds — built
    afresh each time, the way the tree forms one traced value twice."""
    return contraction(S, slab("p", "p", "m", "s"), (slab("v", "v", "s", "k"), "acc"))


def _cone():
    """``out = acc · f(acc)``: the fold read directly and through a derived edge."""
    derived = projection(operands=(_pv(),), body=parse_body("inv = multiply(acc, acc)"), results=("inv",))
    return projection(operands=(_pv(), derived), body=parse_body("out = multiply(acc, inv)"), results=("out",))


def test_the_seam_lowers_a_twice_read_fold_once() -> None:
    _, cell, _, _ = cone_seam(_cone(), "k", axes=(S,))
    loops = [stmt for stmt in cell if isinstance(stmt, Loop)]
    assert len(loops) == 1
    defined = [name for stmt in cell for name in stmt.defines()]
    assert len(defined) == len(set(defined)), defined
    assert {"inv", "out"} <= Body(cell).definitions.keys()


def test_the_prologue_lowers_a_shared_statistic_once() -> None:
    """Two row-invariant edges over one row statistic bridge two values but fold the statistic once."""
    stat = reduction(J, (slab("xj", "x", "m", "j"),), parse_body("sq = multiply(xj, xj)"), ("acc0",))
    scale = projection(operands=(stat,), body=parse_body("r1 = rsqrt(acc0)"), results=("r1",))
    shift = projection(operands=(stat,), body=parse_body("r2 = multiply(acc0, acc0)"), results=("r2",))
    cone = projection(
        operands=(scale, shift, slab("xk", "x", "m", "k")),
        body=parse_body(
            """
            t = multiply(r1, xk)
            a = multiply(t, r2)
            """
        ),
        results=("a",),
    )
    pro, cell, stats, chunk = cone_seam(cone, K.name, axes=(M, N, K, J))
    assert stats == ("r1", "r2") and chunk == ()
    assert [stmt for stmt in pro if isinstance(stmt, Loop)] == [stmt for stmt in pro if isinstance(stmt, Loop)][:1]
    defined = [name for stmt in pro for name in stmt.defines()]
    assert len(defined) == len(set(defined)), defined
    assert {"acc0", "r1", "r2"} <= Body(pro).definitions.keys()
    assert "acc0" not in Body(cell).definitions


def test_dedup_keeps_a_repeated_effect_and_the_first_definition() -> None:
    fold = _pv().lower(axes=(S,))
    assert (fold + fold).coalesce() == fold
    assert fold.coalesce() == fold
    (write,) = parse_body("out[m, k] += acc")
    assert Body((*fold, *fold, write, write)).coalesce() == Body((*fold, write, write))
    effectful = Loop(axis=S, body=(*fold, write))
    assert Body((effectful, effectful)).coalesce() == Body((effectful, effectful))


def _norm_linear() -> tuple:
    """``out[m, n] = Σ_k w[n, k] · (x[m, k] · Σ_j x[m, j]²)`` — the fused norm→linear shape, whose A is a
    cone over a row statistic (the ``j`` reduce, invariant in the contraction axis) and a k-varying read."""
    stat = reduction(J, (slab("xj", "x", "m", "j"),), parse_body("sq = multiply(xj, xj)"), ("acc0",))
    cone = projection(operands=(stat, slab("xk", "x", "m", "k")), body=parse_body("a = multiply(acc0, xk)"), results=("a",))
    return cone, contraction(K, cone, (slab("w", "w", "n", "k"), "acc"))


def test_the_seam_does_not_bridge_a_statistic_the_cell_defines() -> None:
    """A shared row statistic can also be computed inside a varying operand's cone."""
    inner, _ = _norm_linear()
    cone = projection(operands=(inner.operands[0], inner), body=parse_body("out = multiply(acc0, a)"), results=("out",))
    pro, cell, stats, chunk = cone_seam(cone, K.name, axes=(M, N, K, J))
    assert "acc0" in Body(cell).definitions
    assert pro == stats == chunk == ()


def _register_tiled(spelling: str) -> Body:
    """The gmem-direct register tile's body for the norm→linear shape, sealed the way ``_factor._bind`` seals it."""
    return _tiled(*_norm_linear(), spelling)


def _tiled(cone, c, spelling: str, inner: Axis = J) -> Body:
    axes = (M, N, K, inner)
    plan = Tile.parse(spelling, Work.parse("w1x1")).at(M, N)
    state, region = reduce_codegen(c, plan, seam=cone_seam(cone, K.name, axes=axes), k_axis=K, axes=axes)
    epilogue = parse_body(f"out[m, n] = {c.combine.results[0]}")
    return grid_tile(
        unit_tile(register_tile(atomize(plan.atom.shape[:2]), plan.mn), plan.mn),
        mn=plan.mn,
        block_threads=plan.launch_threads,
        lanes=plan.atom.lanes,
        state_decls=state,
        reduce_region=region,
        store=store_sink(c, plan, epilogue, k_axis=K, axes=axes),
    ).body


def _statistic_loops(body: Body, under: str | None = None) -> int:
    """How many ``j`` reduce loops sit under ``under`` (``None`` = at any depth outside the ``k`` loop)."""

    def walk(stmts, enclosing):
        found = 0
        for stmt in stmts:
            name = stmt.axis.name if isinstance(stmt, Loop) else None
            if name == J.name and enclosing == under:
                found += 1
            for nested in stmt.nested():
                found += walk(nested, name if name in (K.name, J.name) else enclosing)
        return found

    return walk(body, None)


def test_the_row_statistic_lifts_out_of_the_contraction_loop() -> None:
    """One evaluation per register ROW, ahead of the K-loop — not one per row per contraction step."""
    body = _register_tiled("f2x2")
    assert _statistic_loops(body, under=None) == 2
    assert _statistic_loops(body, under=K.name) == 0


def test_every_register_row_keeps_its_own_statistic() -> None:
    """The lift is per row: a taller tile hoists one statistic for each of its rows, since each reads a
    different row of the input."""
    assert _statistic_loops(_register_tiled("f2x4"), under=None) == 4


def test_the_rows_of_a_tile_compute_their_operand_in_one_loop() -> None:
    """``out[m, n] = Σ_k (Σ_j q[m, j] · x[k, j]) · w[n, k]``, the last pass of attention: a row's weight at ``k`` is a
    product of its own over ``j``. The two rows of a tile walk ``j`` once and load each cell of ``x`` once."""
    wide = Axis("j", Dim(256))
    weight = contraction(wide, slab("q", "q", "m", "j"), (slab("x", "x", "k", "j"), "score"))
    cone = projection(operands=(weight,), body=parse_body("a = exp(score)"), results=("a",))
    body = optimize_body(_tiled(cone, contraction(K, cone, (slab("w", "w", "n", "k"), "acc")), "f1x2", wide))
    (walk,) = [stmt for stmt in body.iter() if isinstance(stmt, Loop) and stmt.axis.name == J.name]
    assert sum(isinstance(stmt, Accum) for stmt in walk.body) == 2
    assert sorted(stmt.input for stmt in walk.body if isinstance(stmt, Load)) == ["q", "q", "x"]


_MASKED_SOFTMAX = """
for i in 0..8:
  for j in 0..64:
    i64 here = load position[0]
    let f32 none = 0.0
    let f32 hidden = -1000000000.0
    for k0 in 0..minimum(512, here + 1) of 512:
      for d0 in 0..256:
        f32 q0 = load Q[i, d0]
        f32 x0 = load X[k0, d0]
        p0 = q0 * x0
        s0 <- add(s0, p0) over d0
      top <- maximum(top, s0) over k0
    for k1 in 0..minimum(512, here + 1) of 512:
      for d1 in 0..256:
        f32 q1 = load Q[i, d1]
        f32 x1 = load X[k1, d1]
        p1 = q1 * x1
        s1 <- add(s1, p1) over d1
      low1 = s1 - top
      e1 = exp(low1)
      total <- add(total, e1) over k1
    for k2 in 0..512:
      for d2 in 0..256:
        f32 q2 = load Q[i, d2]
        f32 x2 = load X[k2, d2]
        p2 = q2 * x2
        s2 <- add(s2, p2) over d2
      let i64 at2 = k2
      bool seen2 = at2 <= here
      mask2 = where(seen2, none, hidden)
      score2 = s2 + mask2
      low2 = score2 - top
      e2 = exp(low2)
      weight = e2 / total
      bf16 rounded = weight
      f32 v = load V[k2, j]
      wv = rounded * v
      out <- add(out, wv) over k2
    O[i, j] = out
"""


def _materialized(text: str, shapes: dict[str, tuple]) -> Body:
    """The kernel the softmax ``text`` over buffers of ``shapes`` and a position is, two rows a tile."""
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), inputs=[], output=Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(InputOp(), inputs=[], output=Tensor("position", (1,), "i64"), node_id="position")
    op = LoopOp(body=parse_body(text))
    graph.add_node(op, inputs=[*op.inputs], output=Tensor("O", (8, 64), "f32"), node_id="O")
    graph.inputs, graph.outputs = [*shapes, "position"], ["O"]
    with pinned_knobs({"PLACE": "fuse", "WORK": "", "TILE": "f1x2", "STAGE": "", "REDUCE": "", "RASTER": ""}):
        built = Pipeline.build([*TILE_LOWERING, "lowering/materialize"]).run(graph, ctx=Context.from_target((7, 0)))
    (kernel,) = (node.op for node in built.nodes.values() if isinstance(node.op, KernelOp))
    return kernel.body


def test_the_rows_of_a_tile_sum_a_masked_row_in_one_pass() -> None:
    """Two rows in one tile each take the softmax of a row of scores up to a loaded position. Each copy loads the
    position and ends its loop there. It is one value, so the two walk one range: the keys are loaded in one loop for
    both softmaxes and in one for the product."""
    body = optimize_body(_materialized(_MASKED_SOFTMAX, {"Q": (8, 256), "X": (512, 256), "V": (512, 64)}))
    assert sum(isinstance(stmt, Load) and stmt.input == "X" for stmt in body.iter()) == 2, body


def test_a_masks_bound_is_read_where_it_is_computed_beside_the_mask() -> None:
    """A cache may hold no key, so the position stays loaded inside the loop over the keys, and what is computed from it
    (``here + 0``) stands beside the mask. The mask states a range all the same: each loop over the keys that folds the
    softmax ends at the position, and the row does not read the keys behind it."""
    score = """
      for d{i} in 0..256:
        f32 q{i} = load Q[i, d{i}]
        f32 x{i} = load X[k{i}, d{i}]
        p{i} = q{i} * x{i}
        s{i} <- add(s{i}, p{i}) over d{i}
      let i64 at{i} = k{i}
      i64 here{i} = load position[0]
      let i64 offset{i} = 0
      last{i} = here{i} + offset{i}
      bool seen{i} = at{i} <= last{i}
      let f32 none{i} = 0.0
      let f32 hidden{i} = -1000000000.0
      mask{i} = where(seen{i}, none{i}, hidden{i})
      score{i} = s{i} + mask{i}"""
    text = f"""
for i in 0..8:
  for j in 0..64:
    for k0 in 0..n:{score.format(i=0)}
      top <- maximum(top, score0) over k0
    for k1 in 0..n:{score.format(i=1)}
      low1 = score1 - top
      e1 = exp(low1)
      total <- add(total, e1) over k1
    for k2 in 0..n:{score.format(i=2)}
      low2 = score2 - top
      e2 = exp(low2)
      weight = e2 / total
      f32 v = load V[k2, j]
      wv = weight * v
      out <- add(out, wv) over k2
    O[i, j] = out
"""
    shapes = {"Q": (8, 256), "X": (Dim("n"), 256), "V": (Dim("n"), 64)}
    body = _materialized(text, shapes)
    ends = [
        stmt.walk()[1]
        for stmt in body.iter()
        if isinstance(stmt, Loop) and any(isinstance(s, Accum) and s.op.name == "maximum" for s in stmt.body)
    ]
    assert ends and all("minimum" in str(end) for end in ends), body


def test_a_read_of_a_loop_bound_accumulator_stays_with_its_loop() -> None:
    """A reduce over the CONTRACTION axis binds its accumulator inside its own body, so the projection
    that reads the accumulator back is loop-varying too. Reading only the loop's head left that
    accumulator invariant and hoisted the projection ahead of the loop that fills it."""
    inner = reduction(J, (slab("xj", "x", "k", "j"),), parse_body("acc0__v = multiply(xj, xj)"), ("acc0",))
    body = (*inner.lower(axes=(M, N, K, J)), *parse_body("a = multiply(acc0, acc0)"))
    hoisted, rest = _hoist_k_invariant(body, K.name)
    assert hoisted == ()
    assert rest == body


#: A norm feeding a product, as the lowering of a model writes it: a value of a subroutine written out is `v0__c2`.
_NORM_INTO_PRODUCT = """
for a0 in 0..64:
  for a1 in 0..128:
    for a2 in 0..1024:
      for a3 in 0..1024:
        in0__c1 = load x[a0, a3]
        v0__c2 = in0__c1 * in0__c1
        acc0__c3 <- add(acc0__c3, v0__c2) over a3
      v1__c4 = rsqrt(acc0__c3)
      in1__c5 = load x[a0, a2]
      v2__c6 = in1__c5 * v1__c4
      bf16 v0 = v2__c6
      in0 = load w[a2, a1]
      v1 = in0 * v0
      acc0 <- add(acc0, v1) over a2
    y[a0, a1] = acc0
"""


def test_the_copies_of_a_filled_cell_take_no_name_of_the_kernel() -> None:
    """A fill computes eight cells at once, each under names of its own. A copy named by the suffix a written-out
    subroutine uses would make the third copy of the bf16 cell ``v0`` the f32 square ``v0__c2`` that the statistic sums:
    one name of two types, and the kernel is refused as untyped."""
    graph = Graph()
    for name, shape in {"x": (64, 1024), "w": (1024, 128)}.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "bf16"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(_NORM_INTO_PRODUCT)), ["x", "w"], Tensor("y", (64, 128), "f32"), node_id="y")
    graph.inputs, graph.outputs = ["x", "w"], ["y"]
    pins = {"WORK": "w1x4", "TILE": "mma_m16n8k16_bf16_f32/f2x2/k8", "STAGE": "d2/smem-tma"}
    with pinned_knobs({"FAST_MATH": False, "PLACE": "fuse", **pins}):
        lowered = Pipeline.build(CUDA_PASSES).run(graph, ctx=Context.from_target((12, 0)))
    (kernel,) = (node.op for node in lowered.nodes.values() if isinstance(node.op, CudaOp))
    assert pins.items() <= kernel.knobs.items()
