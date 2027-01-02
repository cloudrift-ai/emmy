"""CLI tests for ``emmy run`` — accuracy check + ``--bench`` table.

Accuracy failures (``max_diff >= 1.0``) make ``emmy run`` exit
non-zero, so ``rc == 0`` is the accuracy assertion.
"""

import argparse
import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch  # used by test_bind_inputs_preserves_int_dtype

from emmy.commands.compile import CommandError, PinnedRow
from emmy.compiler.backend.base import BenchmarkResult
from tests.compiler.helpers import requires_cuda, requires_sm


def _run_parser():
    from emmy.commands.run import register_run_command

    parser = argparse.ArgumentParser()
    register_run_command(parser.add_subparsers())
    return parser


def _classic_row(*, work: str = "", tile: str = "", reduce: str = "", stage: str = "", raster: str = "") -> dict[str, str]:
    """One complete global schedule for synthetic single-node CUDA graphs."""
    return {
        "WORK": work,
        "TILE": tile,
        "REDUCE": reduce,
        "STAGE": stage,
        "RASTER": raster,
    }


def _randn(shape: str, dtype, scale: float | None = None) -> str:
    """Build a ``torch.randn(...)`` snippet for the given dtype.

    ``shape`` is a comma-joined dim list as it would appear inside the
    parens. fp16 inputs are scaled down (default 0.1) so reductions
    stay in fp16's representable range; fp32 inputs use the raw value.
    """
    if dtype.name == "f16":
        s = 0.1 if scale is None else scale
        return f"(torch.randn({shape}, dtype=torch.float16) * {s})"
    return f"torch.randn({shape})"


def test_random_input_values_bound_u8_scale_codes_without_changing_adjacent_inputs():
    """MXFP4 boundary scales use biased E8M0 bytes, so arbitrary signed-looking values overflow.

    The input name distinguishes those scale codes from ordinary u8 storage. Plain u8 inputs retain
    the existing random values, while native fp8 carriers still filter non-finite encodings.
    """
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_input_values
    from emmy.compiler.dtype import decode_f8

    scales = _random_input_values(np.random.default_rng(7), (1024,), "u8", name="w_gate_up_scale")
    assert scales.dtype == np.uint8
    assert 120 <= int(scales.min()) <= int(scales.max()) <= 122
    decoded_scales = np.exp2(scales.astype(np.int16) - 127)
    assert np.isfinite(decoded_scales).all() and float(decoded_scales.max()) <= 1 / 32

    plain_rng = np.random.default_rng(11)
    expected_rng = np.random.default_rng(11)
    plain = _random_input_values(plain_rng, (32,), "u8", name="w_gate_up")
    expected = expected_rng.standard_normal((32,), dtype=np.float32)
    assert np.array_equal(plain, expected), "ordinary u8 input generation must not change"

    fp8 = _random_input_values(np.random.default_rng(13), (256,), "f8e4m3", name="activation_scale")
    assert fp8.dtype == np.uint8 and np.isfinite(decode_f8(fp8, "f8e4m3")).all()


def test_an_fp8_input_no_scale_multiplies_holds_ordinary_values():
    """The products of two such inputs stay in the range of f16 over thousands of steps, so a strict check compares numbers.
    Where a scale multiplies the codes, they are drawn over their whole range."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_input_values
    from emmy.compiler.dtype import decode_f8

    rng = np.random.default_rng(7)
    x, w = (decode_f8(_random_input_values(rng, (16, 5120), "f8e4m3", name=name, scaled=False), "f8e4m3") for name in "xw")
    assert 0.9 < float(x.std()) < 1.1
    assert float(np.abs(x.astype(np.float32) @ w.astype(np.float32).T).max()) < 1000
    assert float(np.abs(decode_f8(_random_input_values(rng, (4096,), "f8e4m3", name="w"), "f8e4m3")).max()) == 448


def test_a_native_chunk_is_benched_last_in_the_window_it_is_priced_at():
    """A causal chunk reads keys only up to its rows, and a random draw puts its rows at the cache's start: a bench
    gives native's attention the position of the window's last chunk, so its time is the window's."""
    from emmy.compiler.backend.cuda.compare import _chunk_position
    from emmy.compiler.specialize import specialize_program
    from emmy.compiler.trace.torch import trace_module
    from emmy.serving.native.prepare import attend_module

    window = torch.export.Dim("cache_tokens", min=64, max=1 << 20)
    examples = (torch.zeros(16, 32), torch.zeros(512, 2, 8), torch.zeros(512, 2, 8), torch.zeros(1, dtype=torch.int64))
    traced = trace_module(attend_module(4, 2, 8, 16), examples, dynamic_shapes={"keys": {0: window}, "values": {0: window}})

    def static(shape):
        return tuple(dim.as_static() for dim in shape)

    assert _chunk_position(specialize_program(traced, {"cache_tokens": 4096}), static) == 4096 - 16
    assert _chunk_position(trace_module(torch.nn.ReLU(), (torch.zeros(4),)), static) is None


def test_a_piece_that_holds_the_causal_range_is_benched_at_its_programs_position():
    """A cut gives the scores to one kernel and the masked softmax to another, which reads ``position`` and not the
    cache. A tune benches that piece as a program of its own: it takes the position its program's bench takes, read
    off the range the position ends. At a random position it folds a few keys, and its rows price the cut far below
    what the two kernels take in their program. The same holds for a step of one row, whose range adds a row index
    a leaf binds to zero."""
    from emmy.compiler.backend.cuda.compare import _chunk_position, _range_end_inputs
    from emmy.compiler.context import Context
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
    from emmy.compiler.pipeline.search.golden.repository import evidence_scope
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.pipeline.search.slice import single_node_graph
    from emmy.compiler.specialize import specialize_program
    from emmy.compiler.trace.torch import trace_module
    from emmy.serving.native.prepare import attend_module

    window = torch.export.Dim("cache_tokens", min=64, max=1 << 20)
    sized = {"keys": {0: window}, "values": {0: window}}

    def scores_cut(program) -> dict:
        """The cut of the scores, as a pin: the one subroutine of the step's kernel that reads the queries and the
        keys and nothing else."""
        with evidence_scope([]):
            lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(program, ctx=Context.from_target((12, 0)), db=None)
        (node,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
        seams = cuttable_seams(node.op.with_io(lifted, node))
        (scores,) = [seam for seam in seams if seam.target is not None and set(seam.target.buffers) == {"q", "keys"}]
        return {scores.spelling: "cut"}

    def holder(rows: int, pins: dict | None = None):
        """The kernel that holds the range, as a program of its own, of those a compile of the step builds under
        ``pins``, or under the cut of the scores: the one that reads the values. The prior decides the forks the pins
        leave open, so how many kernels the others make is not this test's question."""
        examples = (torch.zeros(rows, 32), torch.zeros(512, 2, 8), torch.zeros(512, 2, 8), torch.zeros(1, dtype=torch.int64))
        traced = trace_module(attend_module(4, 2, 8, rows, grouped=True), examples, dynamic_shapes=sized)
        program = specialize_program(traced, {"cache_tokens": 4096})
        with pinned_knobs(scores_cut(program) if pins is None else pins), evidence_scope([]):
            lowered = Pipeline.build(CUDA_PASSES).run(program, ctx=Context.from_target((12, 0)), db=None)
        alone = [single_node_graph(lowered, nid) for nid, node in lowered.nodes.items() if isinstance(node.op, CudaOp)]
        assert len(alone) >= 2
        (found,) = [kernel for kernel in alone if "values" in kernel.nodes]
        return found

    piece = holder(3)
    assert "keys" not in piece.nodes and _chunk_position(piece, lambda shape: tuple(dim.as_static() for dim in shape)) is None
    assert _range_end_inputs(piece, {}) == {"position": 4096 - 3}
    # A key split walks the keys in blocks, each from zero: the value is where the last block's last row ends.
    assert _range_end_inputs(holder(3, {"REDUCE@map.1/twist": "g4k"}), {}) == {"position": 4096 - 3}
    assert _range_end_inputs(holder(1), {}) == {"position": 4096 - 1}


def test_random_input_values_use_adapter_scale_and_binary_selection():
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_input_values
    from emmy.serving.lora import WEIGHT_INPUTS

    assert WEIGHT_INPUTS == {"q_a", "q_b", "k_a", "k_b", "v_a", "v_b", "o_a", "o_b", "gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"}
    for name in WEIGHT_INPUTS:
        values = _random_input_values(np.random.default_rng(7), (1024,), "f16", name=name)
        assert values.dtype == np.float32
        assert 0.015 < float(values.std()) < 0.025

    mask = _random_input_values(np.random.default_rng(7), (1024, 1), "f16", name="lora_mask")
    assert set(np.unique(mask)) == {0.0, 1.0}


def test_random_input_values_draw_routed_expert_weights_at_weight_scale():
    """An expert program takes its weights as inputs; drawn at unit scale its FP16 projections overflow."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_input_values
    from emmy.compiler.trace.huggingface import EXPERT_WEIGHT_INPUTS

    for name in EXPERT_WEIGHT_INPUTS:
        values = _random_input_values(np.random.default_rng(7), (1024,), "f16", name=name)
        assert 0.015 < float(values.std()) < 0.025
    assert 0.9 < float(_random_input_values(np.random.default_rng(7), (1024,), "f16", name="x").std()) < 1.1


def test_weight_scale_inputs_are_drawn_as_a_checkpoint_scale():
    """A stored kernel reads an FP8 weight's block scale as an input, and a program reads an NVFP4 expert's per-tensor
    scale as one. Drawn at unit std, a gated MLP's FP16 output is infinity or zero but for a few elements: the eager
    reference holds NaN, or two orders of the same FP32 sum disagree on those."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_source_values
    from emmy.compiler.dtype import decode_f8
    from emmy.compiler.loader.synthesize import scale_input_leaves

    dtypes = {
        "x": "f16",
        "p_gate_weight_bits": "f8e4m3",
        "p_gate_weight_scale": "f32",
        "x_scale": "f32",
        "q_bits": "f4e2m1x2",
        "q_scale": "f16",
        "w_gate_up": "f4e2m1x2",
        "w_gate_up_scale": "f8e4m3",
        "w_gate_up_scale_2": "f32",
        "w_down": "f8e4m3",
        "w_down_scale": "f32",
        "attn_out_static_fp8_scale": "f32",
    }
    leaves = scale_input_leaves(dtypes)
    assert leaves == {
        "p_gate_weight_scale": "weight_scale_inv",
        "w_gate_up_scale_2": "weight_scale_2",
        "w_down_scale": "weight_scale_inv",
        "attn_out_static_fp8_scale": "activation_scale",
    }
    scale = _random_source_values(np.random.default_rng(7), (136, 1, 40, 1), "f32", name=leaves["p_gate_weight_scale"])
    assert scale.dtype == np.float32
    assert 0.02 <= float(scale.min()) * 448 and float(scale.max()) * 448 <= 0.08
    # The largest e2m1 code (6) times an e4m3 block scale (drawn as a checkpoint's from its dtype) times this
    # per-tensor scale is one to four weight std (0.02): each 16-value block's amax.
    scale_2 = _random_source_values(np.random.default_rng(7), (64, 1), "f32", name=leaves["w_gate_up_scale_2"])
    block = _random_source_values(np.random.default_rng(7), (64, 160), "f8e4m3", name="w_gate_up_scale")
    amax = 6 * decode_f8(block, "f8e4m3") * scale_2
    assert np.allclose([amax.min(), amax.max()], [0.02, 0.08])


def test_static_fp8_activation_scale_keeps_a_unit_activation_in_e4m3_range():
    """A static FP8 checkpoint stores ``activation_scale`` beside a linear, its calibrated ``amax / 448``. Drawn below
    that, a unit-std activation divided by it passes 448, and torch's cast to e4m3 gives NaN."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_source_values

    scale = _random_source_values(np.random.default_rng(7), (1, 1), "f32", name="activation_scale")
    x = np.random.default_rng(8).standard_normal((32, 16384))
    assert float(np.abs(x / scale).max()) < 448


def test_a_norms_weight_is_drawn_near_one():
    """At the std of a projection's weights a norm shrinks its unit input to a few hundredths, so each branch of a decoder
    layer adds about 1% to the residual and a wrong branch passes the layer's check."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _random_source_values

    for name in ("model.layers.0.input_layernorm.weight", "q_norm.weight", "norm1.weight", "linear_attn.norm.weight"):
        weight = _random_source_values(np.random.default_rng(7), (4096,), "f32", name=name)
        assert abs(float(weight.mean()) - 1) < 0.01 and 0.05 < float(weight.std()) < 0.2
    for name in ("model.layers.0.mlp.up_proj.weight", "norm1.bias", "norm.linear.weight"):
        assert float(np.abs(_random_source_values(np.random.default_rng(7), (4096,), "f32", name=name)).max()) < 0.2


def test_integers_are_drawn_over_the_range_their_reader_gives_them():
    """An expert's number picks its weights: drawn at unit std nearly every number is -1, 0 or 1, and a kernel that reads
    the wrong expert's weights passes. A packed word is read by its bits: drawn as a weight is, every one is 0, and so is
    every output. A row that is one of several terms of an index, and a count nobody indexes with, are left alone."""
    from emmy.compiler.backend.cuda.compare import _integer_ranges
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.pipeline import Pipeline
    from emmy.compiler.tensor import Tensor

    body = """
for a0 in 0..4:
  row = load expert[a0]
  part = load block[a0]
  for a1 in 0..8:
    w = load weights[(int)row < 0 ? (int)row + 512 : (int)row, a1]
    b = load blocks[8 * part + a1]
    u8 code = load packed[a0, a1 / 2]
    i32 wide = code
    let i32 shift = 4
    high = wide >> shift
    n = load count[a0]
    f32 scale = high
    f32 total = n
    x = w * b
    y = x * scale
    v = y * total
    out[a0, a1] = v
"""
    graph = Graph()
    shapes = {"expert": ((4,), "i64"), "block": ((4,), "i64"), "weights": ((512, 8), "f32"), "blocks": ((128,), "f32")}
    shapes |= {"packed": ((4, 4), "u8"), "count": ((4,), "i32")}
    for name, (shape, dtype) in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, dtype), node_id=name)
    graph.add_node(LoopOp(body=parse_body(body)), list(shapes), Tensor("out", (4, 8), "f32"), node_id="out")
    graph.inputs, graph.outputs = list(shapes), ["out"]
    lifted = Pipeline.build(["tile/lift"]).run(graph)
    ranges = _integer_ranges(lifted, lambda shape: tuple(dim.as_static() for dim in shape))
    assert ranges == {"expert": (0, 511), "packed": (0, 255)}


def test_scatter_row_inputs_are_drawn_distinct():
    """A page table's update writes rows named by its inputs. Drawn at unit std the rows repeat, two writes of different
    values land in one row in either order, and eager and Emmy disagree there."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import _distinct_rows, _scatter_index_inputs
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ScatterOp
    from emmy.compiler.tensor import Tensor

    graph = Graph()
    for name, shape in (("table", (33,)), ("slot", (65,)), ("value", (65,))):
        graph.add_node(op=InputOp(), inputs=[], output=Tensor(name, shape, "i64"))
    graph.add_node(op=ScatterOp(), inputs=["table", "slot", "value"], output=Tensor("out", (33,), "i64"))
    assert _scatter_index_inputs([graph]) == {"slot": [33]}

    rows = _distinct_rows(np.random.default_rng(7), 65, 33)
    assert sorted(rows[:33]) == list(range(33))
    assert (rows[33:] == 32).all()
    assert len(set(_distinct_rows(np.random.default_rng(7), 8, 33))) == 8


def test_a_kernels_scatter_rows_are_read_off_its_stores():
    """A stored kernel benched with no Torch twin to run (a paging program's table update) holds no scatter node: its
    rows are the inputs a store's index loads, and they are drawn distinct like a traced scatter's."""
    from emmy.compiler.backend.cuda.compare import _scatter_index_inputs
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.pipeline import Pipeline
    from emmy.compiler.tensor import Tensor

    body = """
for a0 in 0..65:
  row = load slot[a0]
  v = load value[a0]
  if row < 33:
    out[row] = v
"""
    graph = Graph()
    for name, shape in (("table", (33,)), ("slot", (65,)), ("value", (65,))):
        graph.add_node(InputOp(), [], Tensor(name, shape, "i64"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(body)), ["table", "slot", "value"], Tensor("out", (33,), "i64", alias="table"), node_id="out")
    graph.inputs, graph.outputs = ["table", "slot", "value"], ["out"]
    assert _scatter_index_inputs([Pipeline.build(["tile/lift"]).run(graph)]) == {"slot": [33]}


def test_run_no_code_errors(run_cli):
    rc, stdout, stderr = run_cli("run")
    assert rc != 0
    # argparse complains about the missing required ``--code`` flag.
    assert "code" in (stdout + stderr).lower() or "ir" in (stdout + stderr).lower()


def test_run_code_and_ir_mutually_exclusive(run_cli, tmp_path):
    fake_ir = tmp_path / "fake.json"
    fake_ir.write_text("{}")
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--ir", str(fake_ir))
    assert rc != 0
    assert "mutually exclusive" in (stdout + stderr).lower()


def test_run_input_and_code_mutually_exclusive(run_cli):
    rc, stdout, stderr = run_cli("run", "some/model", "--code", "torch.zeros(4)")
    assert rc != 0
    assert "mutually exclusive" in (stdout + stderr).lower()


def test_pinned_knobs_sets_and_restores_env(monkeypatch):
    """``pinned_knobs`` pins ``EMMY_<KNOB>`` for the block, then restores the
    prior environment — removing keys that were unset, restoring preexisting ones
    (the golden-bench A/B relies on this to compile a pinned variant cleanly)."""
    import os

    from emmy.compiler.pipeline.search.pins import pinned_knobs

    monkeypatch.delenv("EMMY_TILE", raising=False)
    monkeypatch.setenv("EMMY_STAGE", "preexisting")
    with pinned_knobs({"TILE": "f2x4", "WORK": "t32x8", "STAGE": "d2/smem-async", "WARP_SPECIALIZE": False}):
        assert os.environ["EMMY_TILE"] == "f2x4"
        assert os.environ["EMMY_STAGE"] == "d2/smem-async"
        assert os.environ["EMMY_WARP_SPECIALIZE"] == "False"
    assert "EMMY_TILE" not in os.environ  # was unset → removed
    assert os.environ["EMMY_STAGE"] == "preexisting"  # restored
    assert "EMMY_WARP_SPECIALIZE" not in os.environ


def test_pinned_knobs_merges_scoped_keys_into_aggregate_and_restores(monkeypatch):
    """Axis-scoped programmatic pins preserve the raw aggregate and their environment splat."""
    import os

    from emmy.compiler.pipeline.knob import parse_knob_spec
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    monkeypatch.setenv("EMMY_KNOBS", "FAST_MATH=true,STAGE@a=d1/smem")
    monkeypatch.setenv("EMMY_STAGE@A", "d1/smem")
    with pinned_knobs({"STAGE@map.2/inner": "d2/smem", "TILE@map.3/inner": "f2x2"}):
        assert os.environ["EMMY_STAGE@MAP.2/INNER"] == "d2/smem"
        assert os.environ["EMMY_TILE@MAP.3/INNER"] == "f2x2"
        assert os.environ["EMMY_KNOBS"] == "FAST_MATH=true,STAGE@a=d1/smem,STAGE@map.2/inner=d2/smem,TILE@map.3/inner=f2x2"
        assert parse_knob_spec(os.environ["EMMY_KNOBS"])["STAGE@map.2/inner"] == "d2/smem"
    assert os.environ["EMMY_STAGE@A"] == "d1/smem"
    assert "EMMY_TILE@MAP.3/INNER" not in os.environ
    assert os.environ["EMMY_KNOBS"] == "FAST_MATH=true,STAGE@a=d1/smem"


def test_pinned_knobs_restores_scoped_placement_keys(monkeypatch):
    import os

    from emmy.compiler.pipeline.knob import parse_knob_spec
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    monkeypatch.setenv("EMMY_KNOBS", "FAST_MATH=true,PLACE@s_0123456789ab=fuse")
    monkeypatch.setenv("EMMY_PLACE@S_0123456789AB", "fuse")
    with pinned_knobs({"PLACE@s_0123456789ab": "cut", "TILE@dd": "f2x2"}):
        assert os.environ["EMMY_PLACE@S_0123456789AB"] == "cut"
        assert os.environ["EMMY_KNOBS"] == "FAST_MATH=true,PLACE@s_0123456789ab=fuse,PLACE@s_0123456789ab=cut,TILE@dd=f2x2"
        assert parse_knob_spec(os.environ["EMMY_KNOBS"])["PLACE@s_0123456789ab"] == "cut"
    assert os.environ["EMMY_PLACE@S_0123456789AB"] == "fuse"
    assert os.environ["EMMY_KNOBS"] == "FAST_MATH=true,PLACE@s_0123456789ab=fuse"


def _symbolic_input_graph():
    """Frontend-ish graph with one symbolic input (``x``, seq axis 1) and one
    static input (``w``) — enough for ``_hint_sized_inputs``' input pairing."""
    from emmy.compiler.dim import Dim
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1, Dim("seq_len"), 8)), node_id="x")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("w", (4, 8)), node_id="w")
    g.inputs = ["x", "w"]
    g.outputs = ["x"]
    return g


def test_hint_sized_inputs_tiles_symbolic_axes():
    """A symbolic input axis grows to its Dim hint (DEFAULT_SEQ_HINT) by tiling
    the trace-time values; static inputs pass through untouched (the full-model table
    must bench torch at the same hint shape emmy benches at)."""
    from emmy.compiler.backend.cuda.compare import _hint_sized_inputs
    from emmy.compiler.dim import DEFAULT_SEQ_HINT

    x = torch.randn(1, 32, 8)
    w = torch.randn(4, 8)
    args, kwargs, sym_env = _hint_sized_inputs(_symbolic_input_graph(), (x, w), {})
    assert sym_env == {"seq_len": DEFAULT_SEQ_HINT}
    assert kwargs == {}
    rx, rw = args
    assert rx.shape == (1, DEFAULT_SEQ_HINT, 8)
    assert rw is w  # static input untouched
    # Values are tiled repeats of the trace input, not fresh randoms.
    assert torch.equal(rx[:, :32], x)
    assert torch.equal(rx[:, 32:64], x)


def test_hint_sized_inputs_static_graph_is_noop():
    from emmy.compiler.backend.cuda.compare import _hint_sized_inputs
    from tests.compiler.helpers import matmul_graph

    a, b = torch.randn(4, 8), torch.randn(8, 4)
    args, kwargs, sym_env = _hint_sized_inputs(matmul_graph(4, 8, 4), (a, b), {})
    assert sym_env == {}
    assert args[0] is a and args[1] is b


def test_hint_sized_inputs_resizes_kwargs_in_nested_structure():
    """Tensors inside kwargs containers (HF's ``position_embeddings`` tuple
    style) are paired in ``flatten_tensors`` order and rebuilt in place."""
    from emmy.compiler.backend.cuda.compare import _hint_sized_inputs
    from emmy.compiler.dim import Dim
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1, Dim("seq_len"), 8)), node_id="x")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("cos", (Dim("seq_len"), 4)), node_id="cos")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("sin", (Dim("seq_len"), 4)), node_id="sin")
    g.inputs = ["x", "cos", "sin"]
    g.outputs = ["x"]

    x, cos, sin = torch.randn(1, 32, 8), torch.randn(32, 4), torch.randn(32, 4)
    args, kwargs, sym_env = _hint_sized_inputs(g, (x,), {"position_embeddings": (cos, sin)})
    assert args[0].shape == (1, 512, 8)
    rcos, rsin = kwargs["position_embeddings"]
    assert isinstance(kwargs["position_embeddings"], tuple)
    assert rcos.shape == (512, 4) and rsin.shape == (512, 4)
    assert torch.equal(rsin[:32], sin)


def test_tile_to_non_divisible_and_dtype():
    from emmy.compiler.backend.cuda.compare import _tile_to

    t = torch.tensor([[1, 2]], dtype=torch.long)
    out = _tile_to(t, 1, 5)
    assert out.dtype == torch.long
    assert out.tolist() == [[1, 2, 1, 2, 1]]
    assert _tile_to(t, 1, 2) is t  # already sized → identity


def test_symbolic_bench_note():
    from emmy.commands.run import _symbolic_bench_note

    assert _symbolic_bench_note({}) is None
    note = _symbolic_bench_note({"seq_len": 512})
    assert "seq_len=512" in note and "symbolic" in note


def test_build_torch_fns_resets_dynamo_before_compile(monkeypatch):
    """Persistent bench processes compile a fresh closure of the SAME torch_ref
    ``fn`` code object per row; dynamo's per-code-object recompile limit then
    silently degrades torch.compile to eager after ~8 rows, corrupting the
    tcompile column. ``_build_torch_fns`` must reset dynamo before each compile."""
    import torch._dynamo

    from emmy.compiler.backend.cuda.compare import _build_torch_fns

    calls: list[bool] = []
    real_reset = torch._dynamo.reset
    monkeypatch.setattr(torch._dynamo, "reset", lambda: (calls.append(True), real_reset())[1])

    module = torch.nn.Linear(4, 4)
    fns = _build_torch_fns(module, (torch.randn(2, 4),), {}, warmup=0, backends={"tcompile"})
    assert calls, "dynamo must be reset before the bench compile"
    assert "torch.compile" in fns

    calls.clear()
    fns = _build_torch_fns(module, (torch.randn(2, 4),), {}, warmup=0, backends={"eager"})
    assert not calls, "eager-only benches must not touch dynamo"
    assert "Eager PyTorch" in fns


def test_build_torch_fns_reports_a_wrong_inductor_output_as_a_failed_backend(monkeypatch, capsys):
    """A torch.compile that answers wrong is not a baseline, and it is not dropped either: the
    builder runs in the bench worker, whose log the parent never shows, so the failure travels
    in the closure dict and stands in the table and the record where the latency would."""
    import torch._dynamo

    from emmy.commands.run import _print_table
    from emmy.compiler.backend.cuda.compare import BackendFailure, _build_torch_fns

    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)

    def wrong_compile(_module, *, fullgraph, mode):
        assert fullgraph is True
        assert mode == "max-autotune-no-cudagraphs"
        return lambda: torch.tensor([2.0])

    monkeypatch.setattr(torch, "compile", wrong_compile)

    fns = _build_torch_fns(lambda: torch.tensor([1.0]), (), {}, warmup=0, backends={"tcompile"})

    assert isinstance(fns["torch.compile"], BackendFailure) and "accuracy check failed" in fns["torch.compile"]
    _print_table({"Eager PyTorch": 10.0, "torch.compile": fns["torch.compile"], "Emmy": 5.0})
    out = capsys.readouterr().out
    assert "failed" in out and "accuracy check failed" in out and "2.00x" in out


def test_build_torch_fns_accepts_inductor_rounding_drift(monkeypatch):
    """Inductor's own FP16 GEMM differs from cuBLAS by output rounding at large K; the gate is the
    scaled check the Emmy output gets, not a flat 1e-3 that rejected it on three of six shapes."""
    import torch._dynamo

    from emmy.compiler.backend.cuda.compare import _build_torch_fns

    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)
    reference = torch.full((8,), 60.0, dtype=torch.float16)
    monkeypatch.setattr(torch, "compile", lambda _module, *, fullgraph, mode: lambda: reference + 0.0625)

    fns = _build_torch_fns(lambda: reference, (), {}, warmup=0, backends={"tcompile"})

    assert callable(fns["torch.compile"])


def test_run_ab_requires_bench(run_cli):
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--ab", "BM=8")
    assert rc == 2
    assert "--ab requires --bench" in (stdout + stderr)


def test_run_ab_sweep_below_the_bench_standard_fails_before_any_work(run_cli):
    """A sweep exists to leave its rows in the tune DB; below the bench standard it records none, and a
    record run that copies that DB then falls to the prior without a word. So the run refuses up front,
    naming the standard, unless ``--no-record-evidence`` says the sweep only measures."""
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--bench", "--ab", "BM=8", "--warmup", "3", "--iters", "10")
    assert rc == 2
    assert "below the tune bench standard (--warmup >= 5, --iters >= 20)" in (stdout + stderr)


def test_run_json_rejects_a_directory_for_one_target(run_cli, tmp_path):
    """One target writes one FILE, and it writes it last.

    A directory used to reach ``Path(args.json).write_text`` and raise ``IsADirectoryError`` after
    the bench had run and the recording had been skipped, so a ``--record-greedy`` batch reported
    success per target and recorded nothing. The check has to fire before any work, which is what
    ``rc == 2`` with no compile output shows."""
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--bench", "--json", str(tmp_path))
    assert rc == 2
    assert "is a directory" in (stdout + stderr)


def test_run_json_rejects_a_trailing_separator_for_one_target(run_cli, tmp_path):
    """A path that NAMES a directory is refused even before it exists — otherwise a trailing slash
    silently writes a file beside the intended directory."""
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--bench", "--json", f"{tmp_path}/nope/")
    assert rc == 2
    assert "is a directory" in (stdout + stderr)


def test_run_ab_requires_relowerable_input(run_cli):
    """``--ab`` on a model-ID positional has no code / IR to re-lower per config."""
    rc, stdout, stderr = run_cli("run", "some/model", "--ab", "BM=8", "--bench")
    assert rc == 2
    assert "re-lowerable" in (stdout + stderr)


def test_run_ab_rejects_malformed_spec(run_cli):
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--bench", "--ab", "BM8")
    assert rc == 2
    assert "missing '='" in (stdout + stderr)


def test_run_record_shape_option_is_retired(run_cli):
    """The obsolete shape-identity surface is no longer accepted by the parser."""
    rc, stdout, stderr = run_cli("run", "--code", "torch.zeros(4)", "--record-shape", '{"kernel": "warp_drive"}')
    assert rc == 2
    assert "unrecognized arguments: --record-shape" in (stdout + stderr)


def test_ab_samples_parse_label_and_shape():
    """``_ab_samples`` parses each spec with the ``EMMY_KNOBS`` grammar, labels
    the row with the raw spec, and marks it shapeless (the ``_print_kernel_stats``
    cue to nest by kernel ``S_*`` signature instead of a golden matmul shape)."""
    from emmy.commands.run import _ab_samples

    (s,) = _ab_samples(["tile=f2x4, STAGE=d2/smem-async"])
    assert s.knobs == {"TILE": "f2x4", "STAGE": "d2/smem-async"}  # names uppercased, whitespace tolerated
    assert s.pins == {}
    assert s.name == "ab tile=f2x4, STAGE=d2/smem-async"
    assert s.shape is None
    assert s.dynamic is None
    # A --dynamic run stamps its specs on the pseudo-sample so the A/B re-trace
    # builds the same symbolic graph as the greedy run.
    (d,) = _ab_samples(["TILE=f2x4"], dynamic=["seq_len@x0:0"])
    assert d.dynamic == ("seq_len@x0:0",)

    # Registered Boolean values are input pins, not kernel-row knobs: replay must
    # retain an explicit False.
    (p,) = _ab_samples(["FAST_MATH=False,FAST_EXP=0,TILE=f2x4"])
    assert p.pins == {"FAST_MATH": "False", "FAST_EXP": "0"}
    assert p.knobs == {"TILE": "f2x4"}

    assert p.replay_knobs() == {
        "FAST_MATH": "False",
        "FAST_EXP": "0",
        "TILE": "f2x4",
    }


def test_ab_replay_retains_scoped_off_exception_to_bare_pin():
    """A scoped OFF overrides a non-OFF bare pin at that exact site."""
    from emmy.commands.run import _ab_samples

    (sample,) = _ab_samples(["REDUCE=coop,REDUCE@a.fold.a3=,REDUCE@a7="])

    assert sample.replay_knobs() == {
        "REDUCE": "coop",
        "REDUCE@a.fold.a3": "",
        "REDUCE@a7": "",
    }


def test_ir_ab_replay_retains_boolean_input_pins(tmp_path, monkeypatch):
    """The re-lowered IR path must use the same merged input-and-schedule pin map."""
    import contextlib

    from emmy.commands import run as run_mod
    from emmy.compiler.graph import Graph
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.pipeline.search.space import FAST_MATH, precision_pin

    seen = []

    @contextlib.contextmanager
    def capture_pins(knobs):
        seen.append(knobs)
        with pinned_knobs(knobs):
            yield

    class Backend:
        tune_db = None

        async def bench_pinned_async(self, _graph, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
            assert (warmup, num_iters) == (1, 2)
            assert precision_pin(FAST_MATH) is False
            return BenchmarkResult(min_ms=0.1, time_ms=0.1), None

    source = tmp_path / "loop.json"
    source.write_text("{}")
    monkeypatch.setattr(run_mod, "pinned_knobs", capture_pins)
    monkeypatch.setattr(run_mod, "_cuda_knob_dicts", lambda _graph: [{"TILE": "f2x4"}])
    monkeypatch.setattr(run_mod, "_cuda_kernel_names", lambda _graph: [("k_mock", "k_mock")])
    monkeypatch.setattr(run_mod, "_placement_knob_dicts", lambda _graph: [])
    monkeypatch.setattr(Graph, "from_dict", staticmethod(lambda _document: Graph()))

    rows = run_mod._ab_samples(["FAST_MATH=False,TILE=f2x4"])
    rows = asyncio.run(run_mod._bench_golden_variants(Backend(), Graph(), rows, passes=(), warmup=1, iters=2))

    assert seen and all(knobs == {"FAST_MATH": "False", "TILE": "f2x4"} for knobs in seen)
    assert len(rows) == 1 and rows[0].status == "ok"


def test_a_strict_code_bench_holds_its_ab_rows_to_eager(monkeypatch):
    """``--code --ab --strict``: each pinned row is compared with eager directly, as the greedy row is, so the strict
    verdict can pass. The traced path asked no strict check of its rows and then failed every one for lacking it."""
    from emmy.commands import run as run_mod
    from emmy.compiler.graph import Graph

    seen = {}

    class Backend:
        bench_compile_timeout_s = bench_run_timeout_s = 1.0

        async def benchmark_compare_async(self, _graph, **kwargs):
            seen["compare"] = kwargs
            bench = BenchmarkResult(time_ms=0.001, captured=True)
            reference = ({"x": 1.0}, {"out": 2.0})
            return {
                "results": {"Emmy": 1.0},
                "result": bench,
                "captured": True,
                "torch_available": True,
                "accuracy_error": None,
                "run_io": reference,
            }

        async def aclose_async_worker(self):
            pass

    async def pinned(_backend, _source, rows, **kwargs):
        seen["rows"] = kwargs
        return [run_mod._GoldenBench(row, None, None) for row in rows]

    async def isolated(*_args, **_kwargs):
        return run_mod._GoldenBench(PinnedRow(name="greedy (isolated)"), None, None)

    monkeypatch.setattr(run_mod, "_bench_golden_variants", pinned)
    monkeypatch.setattr(run_mod, "_bench_greedy_isolated", isolated)
    args = SimpleNamespace(strict_correctness=True, tune=None, bench_backends="emmy", warmup=5, iters=20, seed=0)
    session = asyncio.run(
        run_mod._bench_session(
            args,
            Backend(),
            Graph(),
            torch_spec=("trace_args", {}),
            base_s=1.0,
            twin=None,
            source="torch.relu(torch.randn(4))",
            rows=run_mod._ab_samples(["TILE=f2x4"]),
            accuracy=True,
            accuracy_fatal=True,
        )
    )

    assert seen["compare"]["strict_accuracy"] and seen["compare"]["want_ref"]
    assert seen["rows"]["strict_correctness"] is True and seen["rows"]["strict_reference"] == "eager"
    assert [row.sample.name for row in session.rows] == ["ab TILE=f2x4"]


def test_a_tune_of_an_ir_file_is_refused(tmp_path, monkeypatch):
    """``--tune`` enumerates the schedules of a program it lowers itself; an IR file holds none, so the run is refused
    before anything compiles instead of benching the greedy pick and tuning nothing."""
    import torch

    from emmy.commands import run as run_mod

    ir = tmp_path / "loop.json"
    ir.write_text("{}")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    args = _run_parser().parse_args(["run", "--ir", str(ir), "--bench", "--tune", "8"])
    with pytest.raises(CommandError, match="--tune requires --code, --realization or --kernel") as refused:
        run_mod._handle_run_once(args)
    assert refused.value.code == 2


def test_the_ncu_child_compiles_the_program_the_parent_benched(monkeypatch):
    """``--profile`` runs the same input again under ncu: a traced program of a golden stays that program (alone,
    ``--golden PATH`` would walk every target of the file), and a quantized or paged compile stays one."""
    from emmy.commands import ncu

    commands = []
    monkeypatch.setattr(ncu.config, "ncu_child", lambda: False)
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/ncu")
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kwargs: commands.append(cmd) or SimpleNamespace(stdout="", stderr="", returncode=0)
    )

    ncu.run_ncu_profile(_run_parser().parse_args(["run", "--golden", "g.json", "--program", "3", "--pin-route", "--paged", "w", "--bench"]))
    ncu.run_ncu_profile(_run_parser().parse_args(["run", "--code", "torch.relu(x)", "--quantize", "nvfp4", "--bench"]))

    golden, code = (cmd[cmd.index("run") + 1 :] for cmd in commands)
    assert golden[:4] == ["--golden", "g.json", "--program", "3"] and "--pin-route" in golden and golden[golden.index("--paged") + 1] == "w"
    assert code[:4] == ["--code", "torch.relu(x)", "--quantize", "nvfp4"]


def test_bench_golden_variants_retraces_with_dynamic_spec(monkeypatch):
    """A pinned sample carrying ``dynamic`` specs (a dynamic golden) re-traces its
    snippet with the matching ``torch.export`` dynamic_shapes, so the pinned kernel
    is the same masked-tile artifact as the greedy run; a static sample re-traces
    with ``dynamic_shapes=None``."""
    from types import SimpleNamespace

    from emmy.commands import trace as tmod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph

    seen = []

    def fake_graph_from_code(code, dynamic_shapes=None):
        seen.append(dynamic_shapes)
        return Graph(), "slug", (None, (), {})

    monkeypatch.setattr(tmod, "graph_from_code", fake_graph_from_code)

    async def fake_bench_pinned_async(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), None

    backend = SimpleNamespace(compile=lambda g: g, bench_pinned_async=fake_bench_pinned_async)
    dyn = PinnedRow(name="g.dynM", knobs={"TILE": "f2x2"}, dynamic=("seq_len@x0:0",))
    static = PinnedRow(name="g", knobs={"TILE": "f2x2"})
    benches = asyncio.run(
        _bench_golden_variants(backend, "torch.matmul(torch.randn(8,8), torch.randn(8,8))", [dyn, static], warmup=1, iters=1)
    )
    assert len(benches) == 2
    assert seen[0] is not None and 0 in seen[0]["x0"]  # {x0: {0: Dim(seq_len)}}
    assert seen[1] is None


def test_bench_golden_variants_quantizes_each_retraced_ab(monkeypatch):
    """A ``--quantize`` A/B row must spell the fresh trace before compiling it.

    Otherwise an NVFP4 schedule pin can appear in the table while the row actually
    benchmarks the ordinary floating-point linear produced by ``graph_from_code``.
    """
    from types import SimpleNamespace

    from emmy.commands import trace as trace_mod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.loader import synthesize

    traced = object()
    bundle = (object(), (), {})
    calls = []
    monkeypatch.setattr(trace_mod, "graph_from_code", lambda code, dynamic_shapes=None: (traced, "slug", bundle))

    def quantize_and_spell(graph, got_bundle, out, *, scheme):
        calls.append((graph, got_bundle, scheme, out))

    monkeypatch.setattr(synthesize, "quantize_and_spell", quantize_and_spell)

    compiled = Graph()
    compiled.add_node(
        op=CudaOp(kernel_name="k", knobs={"TILE": "nvfp4"}),
        inputs=[],
        output=Tensor("o", (4,)),
        node_id="n0",
    )

    async def bench(_graph, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        return BenchmarkResult(min_ms=0.1, time_ms=0.1, per_launch=[]), None

    backend = SimpleNamespace(compile=lambda graph: compiled, bench_pinned_async=bench)
    sample = PinnedRow(name="ab", knobs={"TILE": "nvfp4"}, pins={})

    rows = asyncio.run(_bench_golden_variants(backend, "torch linear", [sample], warmup=1, iters=2, quantize="nvfp4"))

    assert len(rows) == 1 and rows[0].status == "ok"
    assert len(calls) == 1
    assert calls[0][:3] == (traced, bundle, "nvfp4")
    assert Path(calls[0][3]).name.startswith("emmy-ab-")


def test_wrong_answer_flag_catches_bad_pinned_output():
    """The pinned-row output gate: identical outputs pass, reduction-reorder noise passes
    the loose 5% tolerance, a silently-wrong kernel (the g2a skipped-finalize class) flags,
    and a missing / mis-shaped output flags rather than crashing."""
    import numpy as np

    from emmy.compiler.backend.correctness import wrong_answer_flag

    ref = {"o": np.full((4, 4), 100.0)}
    none = frozenset()
    assert wrong_answer_flag({"o": ref["o"].copy()}, ref, none) is None
    assert wrong_answer_flag({"o": ref["o"] + 1.0}, ref, none) is None  # 1% off — reorder noise
    assert "wrong-answer" in wrong_answer_flag({"o": ref["o"] * 0.5}, ref, none)
    assert "missing" in wrong_answer_flag({}, ref, none)
    assert "shape" in wrong_answer_flag({"o": np.zeros((2, 2))}, ref, none)


def test_wrong_answer_flag_forgives_sparse_code_flips_only_in_quantized_outputs():
    """One bad row among 64 has a mean error under 0.5% of peak. It is a fault in an ordinary output, and the same
    sparse pattern is a rounding-boundary code flip in a quantized one; an output wrong everywhere fails either way."""
    from emmy.compiler.backend.correctness import wrong_answer_flag

    ref = {"o": np.full((64, 64), 6.0)}
    one_row = ref["o"].copy()
    one_row[17] *= 0.7  # 30% off on one row: mean error 0.47% of peak
    assert "wrong-answer" in wrong_answer_flag({"o": one_row}, ref, frozenset())
    flips = ref["o"].copy()
    flips.flat[::97] = 4.0  # sparse code flips, one quantization step each
    assert wrong_answer_flag({"o": flips}, ref, frozenset({"o"})) is None
    assert "wrong-answer" in wrong_answer_flag({"o": ref["o"] * 0.5}, ref, frozenset({"o"}))
    with pytest.raises(AssertionError, match="frozenset"):
        wrong_answer_flag({"o": flips}, ref, {"o"})


@pytest.mark.parametrize(
    ("got", "ref", "flagged"),
    [
        (np.nan, 1.0, True),  # a NaN from the pinned kernel
        (1.0, np.nan, True),  # a NaN in the reference only
        (-np.inf, -np.inf, False),  # a mask on both sides
        (np.inf, -np.inf, True),  # infinities of opposite sign
        (1.0, -np.inf, True),  # a finite value where the reference masks
    ],
)
def test_wrong_answer_flag_compares_non_finite_values_by_position(got, ref, flagged):
    """A NaN must not pass because ``max`` ignores it; a matching mask is not a wrong answer."""
    from emmy.compiler.backend.correctness import wrong_answer_flag

    reference = np.full((2, 3), 100.0)
    reference[1, 2] = ref
    output = reference.copy()
    output[1, 2] = got
    assert (wrong_answer_flag({"o": output}, {"o": reference}, frozenset()) is not None) is flagged


def test_random_packed_sources_spread_codes_and_scales_stay_positive():
    """A generated NVFP4 weight looks like a real one: its 4-bit codes spread over the format and its
    block scales decode positive and finite. Near-zero codes or negative scales bench a kernel on data no
    checkpoint holds."""
    from emmy.compiler.backend.cuda.compare import _random_source_values
    from emmy.compiler.dtype import decode_f8

    rng = np.random.default_rng(0)
    packed = _random_source_values(rng, (64, 256), "f4e2m1x2", name="model.layers.3.mlp.gate_proj.weight")
    assert packed.dtype == np.uint8
    assert len(np.unique(packed & 0xF)) >= 12 and len(np.unique(packed >> 4)) >= 12
    scales = _random_source_values(rng, (64, 32), "f8e4m3", name="model.layers.3.mlp.gate_proj.weight_scale")
    decoded = decode_f8(scales, "f8e4m3")
    assert np.isfinite(decoded).all() and (decoded > 0).all()
    tensor_scale = _random_source_values(rng, (64,), "f32", name="model.layers.3.mlp.gate_proj.weight_scale_2")
    assert (tensor_scale > 0).all()


def test_random_nvfp4_scales_match_the_synthesized_weights_and_activations():
    """A synthesized NVFP4 linear dequantizes to weights of the 0.02 standard deviation the unquantized sources have,
    and its ``input_scale`` quantizes a synthesized activation with e4m3 block scales well under the e4m3 maximum of
    448. Scales out of proportion saturate every activation block scale and pin its codes at the e2m1 extremes, and
    the eager reference then differs from a float64 evaluation of the same graph by thousands."""
    from emmy.compiler.backend.cuda.compare import _random_input_values, _random_source_values
    from emmy.compiler.dtype import decode_f4x2, decode_f8

    rng = np.random.default_rng(0)
    base = "model.layers.3.mlp.down_proj"
    codes = decode_f4x2(_random_source_values(rng, (64, 128), "f4e2m1x2", name=f"{base}.weight")).reshape(64, 16, 16)
    block = decode_f8(_random_source_values(rng, (64, 16), "f8e4m3", name=f"{base}.weight_scale"), "f8e4m3")
    global_scale = _random_source_values(rng, (), "f32", name=f"{base}.weight_scale_2")
    weight = codes * block[..., None] * global_scale
    assert 0.01 < float(np.sqrt(np.mean(weight**2))) < 0.04

    activation = _random_input_values(rng, (32, 256), "f32", name="x")
    input_scale = _random_source_values(rng, (), "f32", name=f"{base}.input_scale")
    block_scale = np.abs(activation).reshape(32, 16, 16).max(-1) / 6 / input_scale
    assert float(block_scale.max()) < 448 / 2


def test_random_block_fp8_scales_match_the_synthesized_weights():
    """A synthesized block-FP8 linear (e4m3 codes, an f32 ``weight_scale_inv`` per block) dequantizes to weights of the
    0.02 standard deviation the unquantized sources have. Scales out of proportion make weights hundreds of times too
    large, and an FP16 trunk's projections then overflow and the eager reference holds NaN."""
    from emmy.compiler.backend.cuda.compare import _random_source_values
    from emmy.compiler.dtype import decode_f8

    rng = np.random.default_rng(0)
    base = "model.layers.3.mlp.down_proj"
    codes = decode_f8(_random_source_values(rng, (64, 128), "f8e4m3", name=f"{base}.weight"), "f8e4m3")
    scale = _random_source_values(rng, (1, 1), "f32", name=f"{base}.weight_scale_inv")
    weight = codes * scale
    assert 0.002 < float(np.sqrt(np.mean(weight**2))) < 0.04
    assert float(np.abs(weight).max()) <= 4 * 0.02


@requires_cuda
def test_a_capture_outlives_garbage_whose_finalizer_cuda_refuses_while_capturing():
    """Inductor's autotune leaves the kernels it dropped dead in reference cycles, and a kernel's finalizer unloads
    its CUDA module, a call CUDA refuses while a stream captures. A garbage collection that runs inside the capture
    of any backend's closure then invalidates it, and the whole table falls back to uncaptured timing. The capture
    collects what is dead before it begins."""
    import gc

    from emmy.compiler.backend.cuda.compare import _capture_torch_fn

    class Dropped:
        """Stands for a dropped kernel: dead in a cycle, with a finalizer a capturing stream refuses."""

        def __init__(self):
            self.cycle = self

        def __del__(self):
            torch.cuda.synchronize()

    x, out = torch.ones(8, device="cuda"), torch.zeros(8, device="cuda")

    def forward():
        if torch.cuda.is_current_stream_capturing():
            gc.collect()  # a forward that allocates enough starts a collection inside the capture
        out.copy_(x * 2)

    Dropped()
    replay = _capture_torch_fn(forward)
    out.zero_()
    replay()
    assert out.tolist() == [2.0] * 8


@requires_cuda
def test_bf16_bits_bind_by_reinterpretation_for_the_eager_reference():
    """A folded BF16 table evaluates to its bits on a ``uint16`` carrier; converting them would read each bit pattern
    as a number, and the eager reference would disagree with every NVFP4 kernel by orders of magnitude."""
    from emmy.compiler.backend.correctness import to_cuda_tensor
    from emmy.compiler.dtype import encode_bf16

    values = np.array([0.5, -6.0, 1.5], dtype=np.float32)
    assert to_cuda_tensor(encode_bf16(values), "bf16").float().cpu().numpy().tolist() == values.tolist()


def test_strict_correctness_proof_uses_compiler_baseline_tolerance():
    import numpy as np

    from emmy.compiler.backend.correctness import strict_correctness_proof

    eager = {"o": np.array([1.0, 100.0], dtype=np.float32)}
    passed = strict_correctness_proof({"o": np.array([1.0015, 100.05], dtype=np.float32)}, eager)
    assert passed["status"] == "pass"
    assert passed["reference"] == "eager"
    assert passed["rtol"] == 1e-3 and passed["atol"] == {"o": 1e-3}
    assert passed["max_abs_error"] > 0
    assert passed["mean_abs_error"] > 0

    failed = strict_correctness_proof({"o": np.array([1.01, 100.0], dtype=np.float32)}, eager)
    assert failed["status"] == "fail"
    assert "exceeds" in failed["error"]

    greedy = strict_correctness_proof(
        {"o": np.array([1.0015, 100.05], dtype=np.float32)},
        eager,
        reference="same-input-greedy",
    )
    assert greedy["status"] == "pass"
    assert greedy["reference"] == "same-input-greedy"
    assert greedy["rtol"] == 1e-3 and greedy["atol"] == {"o": 1e-3}
    assert greedy["max_abs_error"] > 0
    assert greedy["mean_abs_error"] > 0
    assert greedy["max_rel_error"] > 0


@pytest.mark.parametrize("size", [0.01, 50.0])
def test_the_strict_limit_follows_the_size_of_a_small_output(size):
    """An error of 5e-4 is a twentieth of an output of values around 0.01, and a fixed limit of 1e-3 passed it. The limit
    shrinks with the output and never grows with it."""
    from emmy.compiler.backend.correctness import strict_correctness_proof

    exact = {"o": np.array([1.0, -1.0, 1.0, -1.0]) * size}
    eager = {"o": exact["o"] + 1e-7}
    off = np.array([5e-4, 0.0, 0.0, 0.0])
    proof = strict_correctness_proof({"o": eager["o"] + off}, eager, exact_out=exact)
    assert proof["atol"] == {"o": pytest.approx(1e-3 * min(size, 1.0))}
    assert proof["status"] == ("fail" if size < 1 else "pass")
    far = strict_correctness_proof({"o": eager["o"] + 120 * off}, eager, exact_out=exact)
    assert far["status"] == "fail", "0.06 off 50 is over 0.051, and would be under a limit grown to 0.05"

    # Eager is no nearer to the exact values, so the same distance from eager proves nothing wrong.
    assert strict_correctness_proof(exact, {"o": exact["o"] + off}, exact_out=exact)["status"] == "pass"


def test_an_output_inside_its_limit_is_not_weighed_against_the_exact_values():
    """One output leaves its limit and is as near to the exact values as eager. Another stays inside its own, so that its
    mean error is twice eager's fails nothing. Over the limit, a mean error a twentieth above eager's is no loss, which
    is what one set of random inputs moves it by on a small output; a tenth is."""
    from emmy.compiler.backend.correctness import strict_correctness_proof

    exact = {"o": np.zeros(4), "p": np.arange(1.0, 5.0)}
    eager = {"o": np.array([0.02, 0.02, 0.02, 0.03]), "p": exact["p"] + 1e-6}
    near = {"o": -eager["o"], "p": exact["p"] + 2e-6}
    assert strict_correctness_proof(near, eager, exact_out=exact)["status"] == "pass"
    for grown, status in ((1.04, "pass"), (1.1, "fail")):
        worse = np.array([-0.02, -0.02, -0.02, -0.03]) - np.array([(grown - 1) * 0.09, 0.0, 0.0, 0.0])
        assert strict_correctness_proof({**near, "o": worse}, eager, exact_out=exact)["status"] == status


def test_the_strict_limit_stays_where_nothing_weighs_a_failure():
    """With no exact values a good kernel over a smaller limit has no second rule to pass by, so the limit is the fixed
    one: where the caller has none, and where their evaluation turns out unavailable. An output of zeros leaves no room."""
    from emmy.compiler.backend.correctness import strict_correctness_proof

    small = {"o": np.array([0.01, -0.01])}
    off = {"o": small["o"] + 5e-4}
    for given in (None, lambda: None):
        proof = strict_correctness_proof(off, small, exact_out=given)
        assert proof["status"] == "pass" and proof["atol"] == {"o": 1e-3}
        assert strict_correctness_proof({"o": small["o"] + 5e-3}, small, exact_out=given)["status"] == "fail"
    zeros = {"o": np.zeros(4), "p": np.arange(4.0)}
    assert strict_correctness_proof({**zeros, "o": np.full(4, 1e-6)}, zeros, exact_out=zeros)["status"] == "fail"


def test_strict_correctness_proof_accepts_a_mask_that_matches_its_reference():
    """An attention mask holds -inf by design: it passes where the reference has the same -inf, and
    fails where the two disagree."""
    import numpy as np

    from emmy.compiler.backend.correctness import strict_correctness_proof

    mask = {"o": np.array([0.0, -np.inf], dtype=np.float32)}
    assert strict_correctness_proof({"o": np.array([0.0005, -np.inf], dtype=np.float32)}, mask)["status"] == "pass"
    for wrong in ([0.0, np.inf], [-np.inf, 0.0], [0.0, np.nan]):
        assert strict_correctness_proof({"o": np.array(wrong, dtype=np.float32)}, mask)["status"] == "fail"
    # The verdict says which side holds them: a NaN the reference alone computes is the reference's fault to find.
    theirs = strict_correctness_proof({"o": np.array([0.0, 1.0], dtype=np.float32)}, {"o": np.array([0.0, np.nan], dtype=np.float32)})
    assert theirs["status"] == "fail" and "Emmy's 0, the eager one 1" in theirs["error"]


def test_a_reference_that_holds_nan_proves_its_other_cells_alone():
    """A root of a negative random input is NaN under every schedule. Both sides agree there and nothing was compared,
    so the proof is partial and says how much it covers; an infinity is a value and counts as compared."""
    import numpy as np

    from emmy.compiler.backend.correctness import compared_in_part, strict_correctness_proof

    some = {"o": np.array([1.0, np.nan, -np.inf, np.nan]), "p": np.arange(3.0)}
    proof = strict_correctness_proof(some, some)
    assert (proof["status"], proof["cells"]) == ("partial", {"o": (2, 4), "p": (3, 3)})
    assert "'o' 2 of 4" in proof["error"] and "'p'" not in proof["error"]
    none = {"o": np.full(4, np.nan)}
    assert strict_correctness_proof(none, none)["cells"] == {"o": (0, 4)}
    assert strict_correctness_proof({"o": np.array([2.0, np.nan, -np.inf, np.nan]), "p": np.arange(3.0)}, some)["status"] == "fail"
    whole = {"o": np.array([1.0, -np.inf])}
    assert strict_correctness_proof(whole, whole)["status"] == "pass" and compared_in_part(whole) is None


def test_a_reference_of_one_value_proves_nothing():
    """Packed 4-bit weights drawn as zero words made every output zero, and a kernel that writes zeros passed."""
    import numpy as np

    from emmy.compiler.backend.correctness import strict_correctness_proof

    zeros = {"o": np.zeros((2, 3)), "p": np.arange(3.0)}
    proof = strict_correctness_proof(zeros, zeros)
    assert proof["status"] == "partial" and "one value in every cell: 'o' (0.0)" in proof["error"] and "'p'" not in proof["error"]
    for one in ({"o": np.ones(1)}, {"o": np.zeros(8, dtype=np.int64)}):  # one cell; the slots a program fills with zeros
        assert strict_correctness_proof(one, one)["status"] == "pass"


def test_strict_correctness_proof_weighs_a_rounding_flip_against_fp64():
    """A candidate that leaves the elementwise rule against a low-precision reference passes only when
    it is no less accurate than that reference against the exact values; a real fault still fails."""
    import numpy as np

    from emmy.compiler.backend.correctness import strict_correctness_proof

    exact = {"o": np.array([0.0422, 1.0, 2.0, 3.0])}
    eager = {"o": np.array([0.0432, 1.0005, 2.0004, 3.0002])}
    flip = {"o": np.array([0.0412, 1.0, 2.0, 3.0])}
    assert strict_correctness_proof(flip, eager)["status"] == "fail"
    proof = strict_correctness_proof(flip, eager, exact_out=lambda: exact)
    assert proof["status"] == "pass"
    stats = proof["exact_comparison"]["per_output"]["o"]
    assert stats["candidate_max"] <= stats["reference_max"]

    wrong = {"o": np.array([0.0412, 1.0, 2.0, 3.01])}
    assert strict_correctness_proof(wrong, eager, exact_out=exact)["status"] == "fail"
    biased = {"o": np.array([0.0412, 1.001, 2.001, 3.001])}
    assert strict_correctness_proof(biased, eager, exact_out=exact)["status"] == "fail"


def test_a_failed_strict_proof_says_how_far_beyond_eagers_error_it_is():
    """The distance is the worst failing output's mean and largest error over eager's. A proof that passes has none, nor
    has one with no exact values, with an exact reference to divide by, or compared in part."""
    from emmy.compiler.backend.correctness import BEYOND_STRICT, strict_correctness_proof, within_mark

    exact = {"o": np.array([1.0, 2.0, 3.0, 4.0]), "p": np.array([1.0])}
    eager = {"o": exact["o"] + 0.01, "p": np.array([1.001])}

    def distance(error, **kwargs):
        candidate = {"o": exact["o"] + error, "p": np.array([1.0])}
        return strict_correctness_proof(candidate, eager, **{"exact_out": exact, **kwargs}).get("beyond_strict")

    near = distance(np.array([0.012, 0.012, 0.012, 0.016]))
    assert near == pytest.approx({"mean_error": 1.3, "max_error": 1.6}) and not within_mark(near)
    assert within_mark(distance(-0.014)) and not within_mark(distance(-0.016)), BEYOND_STRICT
    assert distance(-0.009) is None and distance(-0.014, exact_out=None) is None
    assert strict_correctness_proof({"o": exact["o"] + 0.01}, {"o": exact["o"]}, exact_out={"o": exact["o"]}).get("beyond_strict") is None
    nan = {**eager, "p": np.array([np.nan])}
    partly = strict_correctness_proof({"o": exact["o"] - 0.014, "p": np.array([np.nan])}, nan, exact_out=exact)
    assert partly["status"] == "fail" and "beyond_strict" not in partly


def test_strict_proof_allows_one_rounding_step_above_the_references_largest_error():
    """A bf16 candidate whose worst element sits at a larger magnitude than the reference's may exceed the reference's
    largest error against FP64 by one bf16 ULP there, when its mean error is no worse. Several ULPs, a worse mean, or
    no known format still fail."""
    from emmy.compiler.backend.correctness import _rounding_step, strict_correctness_proof

    exact = {"o": np.array([4.19, 2.62, 1.0, 1.0])}
    eager = {"o": exact["o"] + [0.02, 0.0222, 0.022, 0.022]}
    candidate = {"o": exact["o"] + [0.0247, 0.0, 0.0, 0.0]}
    bf16 = {"o": "bf16"}
    proof = strict_correctness_proof(candidate, eager, exact_out=exact, formats=bf16)
    assert proof["status"] == "pass", proof
    assert proof["exact_comparison"]["per_output"]["o"]["rounding_step"] == 2.0**-5
    assert strict_correctness_proof(candidate, eager, exact_out=exact)["status"] == "fail"
    assert strict_correctness_proof(candidate, eager, exact_out=exact, formats={"o": "f32"})["status"] == "fail"

    several_ulps = {"o": exact["o"] + [0.0222 + 2 * 2.0**-5, 0.0, 0.0, 0.0]}
    assert strict_correctness_proof(several_ulps, eager, exact_out=exact, formats=bf16)["status"] == "fail"
    worse_mean = {"o": exact["o"] + [0.0247, 0.03, 0.03, 0.03]}
    assert strict_correctness_proof(worse_mean, eager, exact_out=exact, formats=bf16)["status"] == "fail"

    assert _rounding_step(2.62, "bf16") == 2.0**-6
    assert _rounding_step(-4.0, "f4e2m1x2") == 2.0
    assert _rounding_step(256.0, "f8e4m3") == 32.0
    assert _rounding_step(250.0, "f8e4m3") == 16.0
    assert _rounding_step(1.0, "u8") == 0.0


def _cast_chain_graph(input_dtype: str, *chain: str):
    """Input ``x`` (``input_dtype``) times a bf16 constant, then one cast per format of ``chain``; output ``o`` is the
    last cast."""
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.tensor.ir import CastOp, ElementwiseOp

    *casts, last = chain
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4,), input_dtype), node_id="x")
    g.add_node(op=ConstantOp(name="w", source_path="w"), inputs=[], output=Tensor("w", (4,), "bf16"), node_id="w")
    g.add_node(op=ElementwiseOp(op="multiply"), inputs=["x", "w"], output=Tensor("m", (4,), input_dtype), node_id="m")
    previous = "m"
    for i, fmt in enumerate(casts):
        g.add_node(op=CastOp(dtype=fmt), inputs=[previous], output=Tensor(f"c{i}", (4,), fmt), node_id=f"c{i}")
        previous = f"c{i}"
    g.add_node(op=CastOp(dtype=last), inputs=[previous], output=Tensor("o", (4,), last), node_id="o")
    g.inputs, g.outputs = ["x"], ["o"]
    return g


def test_strict_proof_takes_a_float_outputs_step_in_the_format_it_is_computed_in():
    """An f32 output cast from bf16 math may differ from FP64 by the reference's largest error plus one bf16 step, not
    one f32 step, when its mean error is no worse. Graph inputs, constants and quantized values in the chain do not
    set the format; an f32 output of f32 math keeps the f32 step. Several bf16 steps or a worse mean still fail."""
    from emmy.compiler.backend.correctness import computed_from_formats, output_formats, strict_correctness_proof

    def formats(g):
        return output_formats({"o": None}, g, computed_from_formats(g))

    assert formats(_cast_chain_graph("bf16", "f32")) == {"o": "bf16"}
    assert formats(_cast_chain_graph("f32", "f32")) == {"o": "f32"}
    assert formats(_cast_chain_graph("f32", "bf16", "f32", "f8e4m3")) == {"o": "f8e4m3"}
    assert formats(_cast_chain_graph("f32", "f8e4m3", "f32")) == {"o": "f32"}
    assert output_formats({"o": None}, _cast_chain_graph("f32", "f32")) == {"o": "f32"}

    # The shape of gdn64's view_5 (an f32 copy of bf16 values): 0.00078 above eager's largest error, under one bf16
    # step at 0.2 (2**-10) and some 26,000 f32 steps; the mean is better.
    exact = {"o": np.array([0.2, 0.1, 0.1, 0.1])}
    eager = {"o": exact["o"] + [0.0, 0.003724, 0.003, 0.003]}
    candidate = {"o": exact["o"] + [0.004501, 0.0, 0.0, 0.0]}
    bf16_math, f32_math = formats(_cast_chain_graph("bf16", "f32")), formats(_cast_chain_graph("f32", "f32"))
    proof = strict_correctness_proof(candidate, eager, exact_out=exact, formats=bf16_math)
    assert proof["status"] == "pass", proof
    assert proof["exact_comparison"]["per_output"]["o"]["rounding_step"] == 2.0**-10
    assert strict_correctness_proof(candidate, eager, exact_out=exact, formats=f32_math)["status"] == "fail"

    several_steps = {"o": exact["o"] + [0.003724 + 3 * 2.0**-10, 0.0, 0.0, 0.0]}
    assert strict_correctness_proof(several_steps, eager, exact_out=exact, formats=bf16_math)["status"] == "fail"
    worse_mean = {"o": exact["o"] + [0.004501, 0.003, 0.003, 0.003]}
    assert strict_correctness_proof(worse_mean, eager, exact_out=exact, formats=bf16_math)["status"] == "fail"


@pytest.mark.parametrize(
    ("code", "fmt"),
    [
        ("x = torch.randn(4, 8, dtype=torch.bfloat16); torch.exp(x[:, :4].float() * 0.5)", "f32"),
        ("x = torch.randn(4, 8, dtype=torch.bfloat16); torch.exp((x[:, :4] * 0.5).float())", "bf16"),
        ("x = torch.randn(4, 8); torch.exp(x[:, :4].bfloat16().float() * 0.5)", "bf16"),
    ],
)
def test_strict_proof_takes_a_float_outputs_step_from_the_ops_that_round(code, fmt):
    """A bf16 input sliced and cast to f32 carries no bf16 rounding, so f32 math on it gets the f32 step. bf16 math
    before the cast, or a cast that narrows f32 to bf16, rounds into bf16 and sets the bf16 step."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.backend.correctness import computed_from_formats, output_formats

    graph, *_ = graph_from_code(code)
    formats = output_formats(dict.fromkeys(graph.outputs), graph, computed_from_formats(graph))
    assert formats == dict.fromkeys(graph.outputs, fmt)


def test_strict_proof_passes_a_quantized_output_one_code_from_the_reference():
    """A quantized output whose values are each the reference's code or one beside it passes when it misses the FP64
    code on no more elements than the reference and its mean error is no worse, even where its worst element sits two
    codes from FP64. Two codes from the reference, or a worse mean, still fail."""
    from emmy.compiler.backend.correctness import strict_correctness_proof

    fp8 = {"o": "f8e4m3"}
    exact = {"o": np.array([240.0, 256.0, 256.0, 256.0])}
    eager = {"o": np.array([256.0, 240.0, 240.0, 240.0])}
    candidate = {"o": np.array([288.0, 256.0, 256.0, 256.0])}
    proof = strict_correctness_proof(candidate, eager, exact_out=exact, formats=fp8)
    assert proof["status"] == "pass", proof
    stats = proof["exact_comparison"]["per_output"]["o"]
    assert (stats["candidate_misses"], stats["reference_misses"], stats["beyond_one_code"]) == (1, 4, 0)
    assert stats["candidate_max"] > stats["reference_max"] + stats["rounding_step"]

    two_codes = {"o": np.array([320.0, 256.0, 256.0, 256.0])}
    assert strict_correctness_proof(two_codes, eager, exact_out=exact, formats=fp8)["status"] == "fail"
    worse_mean = {"o": np.array([288.0, 224.0, 256.0, 256.0])}
    assert strict_correctness_proof(worse_mean, eager, exact_out=exact, formats=fp8)["status"] == "fail"


def test_same_input_proof_passes_a_quantized_output_one_code_from_the_reference():
    """Without an FP64 evaluation (a pinned row against the greedy program on the same inputs), a quantized output one
    code from the reference passes and reports its differing values. Two codes, an unknown format, or a float output
    off by the same amount still fail."""
    from emmy.compiler.backend.correctness import strict_correctness_proof

    greedy = {"scales": np.array([-11.0, 1.0, 2.0, 448.0]), "y": np.array([1.0, 2.0])}
    pinned = {"scales": np.array([-12.0, 1.0, 2.0, 416.0]), "y": np.array([1.0, 2.0])}
    formats = {"scales": "f8e4m3", "y": "bf16"}
    proof = strict_correctness_proof(pinned, greedy, reference="same-input-greedy", formats=formats)
    assert proof["status"] == "pass", proof
    assert proof["one_code_outputs"] == {"scales": 2}
    assert strict_correctness_proof(pinned, greedy, reference="same-input-greedy")["status"] == "fail"

    two_codes = {**pinned, "scales": np.array([-13.0, 1.0, 2.0, 448.0])}
    assert strict_correctness_proof(two_codes, greedy, reference="same-input-greedy", formats=formats)["status"] == "fail"
    float_off = {**pinned, "y": np.array([1.0, 2.0078125])}
    assert strict_correctness_proof(float_off, greedy, reference="same-input-greedy", formats=formats)["status"] == "fail"


def test_strict_proof_adopts_the_candidates_fp4_codes_at_an_activation_quantize(tmp_path):
    """A candidate whose 4-bit activation codes sit one step from the reference's fails the strict check without
    adoption, though both rounded correctly. The check that adopts the candidate's codes at the quantize node passes
    it, reports the differing code, still fails a real error after the node, and fails a code two steps away at the
    node itself."""
    import torch

    from emmy.compiler.backend import torch_ref
    from emmy.compiler.backend.correctness import _graft_candidate, quantize_nodes, strict_eager_proof
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from tests.compiler.passes.test_nvfp4_w4a4 import _w4a4_linear

    g = _w4a4_linear(tmp_path, m=4, n=32, k=64)
    quantized = quantize_nodes(g, g)
    assert sorted(g.nodes[name].output.dtype.name for name in quantized) == ["f4e2m1x2", "f8e4m3"]
    bits = next(name for name in quantized if g.nodes[name].output.dtype.name == "f4e2m1x2")

    feed = {"x": (np.random.default_rng(3).standard_normal((4, 64)) * 0.5).astype(np.float16)}
    data = {**load_constants_from_safetensors(g, str(tmp_path)), **feed}
    inputs = {nid: torch.from_numpy(np.asarray(v)).to(torch_ref.torch_dtype(g.nodes[nid].output.dtype)) for nid, v in data.items()}

    def evaluate(graph, tensors):
        fn, args = torch_ref.build_callable(graph, tensors)
        with torch.no_grad():
            return [t.numpy() for t in fn(*args)]

    probe = g.copy()
    probe.outputs = list(quantized)
    taps = dict(zip(quantized, evaluate(probe, inputs), strict=True))
    # One code one step up (down from the largest magnitude): a value near the midpoint between two codes may round to
    # its neighbour in another correct implementation.
    taps[bits] = taps[bits].copy()
    code = int(taps[bits].flat[0]) & 0xF
    taps[bits].flat[0] = (int(taps[bits].flat[0]) & 0xF0) | (code + 1 if code & 7 < 7 else code - 1)
    fed = {f"{name}_candidate": torch.from_numpy(v) for name, v in taps.items()}
    outputs = {"y": evaluate(_graft_candidate(g, quantized), {**inputs, **fed})[0].astype(np.float32)}

    assert strict_eager_proof(g, inputs, outputs, g, {})[0]["status"] == "fail"
    proof = strict_eager_proof(g, inputs, outputs, g, taps)[0]
    assert proof["status"] == "pass", proof
    assert proof["quantize_nodes"][bits]["rounded_differently"] == 1

    wrong = {"y": outputs["y"].copy()}
    wrong["y"].flat[5] += 0.01 * float(np.abs(outputs["y"]).max())
    proof = strict_eager_proof(g, inputs, wrong, g, taps)[0]
    assert proof["status"] == "fail" and "codes" not in proof["beyond_strict"]

    far = {**taps, bits: taps[bits].copy()}
    far[bits].flat[0] = (int(taps[bits].flat[0]) & 0xF0) | (code + 2 if code & 7 < 6 else code - 2)
    proof = strict_eager_proof(g, inputs, outputs, g, far)[0]
    assert proof["status"] == "fail" and f"quantize node {bits!r}: 1/" in proof["error"], proof
    assert proof["quantize_nodes"][bits]["beyond_one_code"] == 1
    assert "beyond_strict" not in proof, "a code and the output computed from another"
    fed = {f"{name}_candidate": torch.from_numpy(v) for name, v in far.items()}
    outputs = {"y": evaluate(_graft_candidate(g, quantized), {**inputs, **fed})[0].astype(np.float32)}
    proof = strict_eager_proof(g, inputs, outputs, g, far)[0]
    assert proof["status"] == "fail" and proof["beyond_strict"] == {"codes": 1 / proof["quantize_nodes"][bits]["values"]}


def test_quantize_tap_codes_pass_within_one_code_and_fail_beyond():
    """The strict proof accepts a tap value that is the reference's code or one of the two beside it on the format's
    grid, and rejects one two codes away: in either direction, across zero, at the largest magnitude, for every
    quantized format."""
    from emmy.compiler.backend.correctness import _adjacent_codes, _quantized_values

    def decode(codes, fmt):
        return _quantized_values(np.array(codes, dtype=np.uint8), fmt)

    cases = {
        # reference codes, codes one step from them, codes two steps from them (e2m1 packs two codes per byte)
        "f4e2m1x2": ([0x21, 0x08], [0x12, 0x19], [0x03, 0x2A]),
        "f8e4m3": ([0x40, 0x00, 0x7E], [0x41, 0x01, 0x7D], [0x42, 0x02, 0x7C]),
        "f8e5m2": ([0x40, 0x00], [0x3F, 0x81], [0x3E, 0x02]),
    }
    for fmt, (reference, near, far) in cases.items():
        theirs = decode(reference, fmt)
        assert _adjacent_codes(theirs, theirs, fmt).all(), fmt
        assert _adjacent_codes(decode(near, fmt), theirs, fmt).all(), fmt
        assert not _adjacent_codes(decode(far, fmt), theirs, fmt).any(), fmt


def test_unreproducible_pin_flag(monkeypatch):
    """The realized-vs-pinned gate: a pin the compile silently dropped (the fallback
    substituted the planner's own pick — the retired ``w2x1`` hd128 flash form) flags
    with the pinned and realized values; a pin realized on ANY kernel of a multi-kernel
    lowering passes; site-scoped schedule pins match only the same canonical site key;
    value compare is registry-canonical (``knob.values_equal``); a registered family
    with no stamp anywhere is ungateable (a reloaded ``--ir`` graph drops serialized
    knobs, so absence ≠ dropped), while an unregistered family flags as a pin typo.
    A synthetic registry (mirroring space.py's TILE/STAGE/FAST_EXP declarations)
    keeps the test independent of module-load order."""
    from emmy.compiler.pipeline import knob as knob_mod
    from emmy.compiler.pipeline.knob import Knob, KnobType
    from emmy.compiler.pipeline.search.pins import unreproducible_pin_flag

    knob_mod.registry()  # declare space.py's Knobs into the REAL registry — one constructed under the swap is lost with it

    monkeypatch.setattr(
        knob_mod,
        "_REGISTRY",
        {
            "TILE": Knob("TILE", KnobType.STR, off=""),
            "STAGE": Knob("STAGE", KnobType.STR, off=""),
            "FAST_EXP": Knob("FAST_EXP", KnobType.BOOL, off=False),
        },
    )

    # Honored pin — realized exactly.
    assert unreproducible_pin_flag({"TILE": "mma_m16n8k16_f16_f32/f1x8"}, [{"TILE": "mma_m16n8k16_f16_f32/f1x8"}]) is None
    # Silently swapped pin — the greedy-vs-greedy case the gate exists for.
    flag = unreproducible_pin_flag({"TILE": "mma_m16n8k16_f16_f32/f1x8"}, [{"TILE": "mma_m16n8k16_f16_f32/f2x4"}])
    assert "unreproducible pin" in flag and "TILE=mma_m16n8k16_f16_f32/f1x8" in flag and "mma_m16n8k16_f16_f32/f2x4" in flag
    # A classic schedule family with no site stamp is a miss. Typed schedule serialization may
    # not silently discard a choice.
    assert "unreproducible pin" in unreproducible_pin_flag({"STAGE": "k8"}, [{"TILE": "w2x1"}])
    # An UNREGISTERED family with no stamp is a typo in the pin — flagged.
    assert "(unset)" in unreproducible_pin_flag({"TIEL": "w2x1"}, [{"TILE": "w2x1"}])
    # Multi-kernel lowering (split main + finalize): honored on the second kernel.
    assert unreproducible_pin_flag({"STAGE": "k8"}, [{"TILE": "w2x1"}, {"STAGE": "k8"}]) is None
    # A global parameter matches a realized site in the same family; exact parameters remain exact.
    assert unreproducible_pin_flag({"TILE@map.3/inner": "f2x2"}, [{"TILE@map.3/inner": "f2x2"}]) is None
    assert unreproducible_pin_flag({"TILE": "f2x2"}, [{"TILE@map.3/inner": "f2x2"}]) is None
    # A keyed pin whose site differs: a genuine miss, but the
    # diagnostic names the family's realized value instead of (unset).
    flag = unreproducible_pin_flag({"TILE@map.3/inner": "mma_m16n8k16_f16_f32/f1x16"}, [{"TILE@map.4/inner": "mma_m16n8k16_f16_f32/f1x8"}])
    assert "TILE@map.4/inner=mma_m16n8k16_f16_f32/f1x8" in flag and "(unset)" not in flag
    # Registry-canonical value compare (bool knob pinned via the string grammar).
    assert unreproducible_pin_flag({"FAST_EXP": "true"}, [{"FAST_EXP": True}]) is None
    # OFF values are "declined", not conflicts: the honored axis wins, the off-stamped
    # sibling never pollutes the diagnostic...
    assert unreproducible_pin_flag({"TILE@map.3/inner": "w2x1"}, [{"TILE@map.2/inner": ""}, {"TILE@map.3/inner": "w2x1"}]) is None
    # ...and a family realized ONLY as off reports (off), not the empty string.
    assert "realized (off)" in unreproducible_pin_flag({"STAGE": "d2/smem-tma"}, [{"STAGE": ""}])
    # No kernel knobs → ungateable, not a flag — [] and all-empty dicts alike.
    assert unreproducible_pin_flag({"TILE": "w2x1"}, []) is None
    assert unreproducible_pin_flag({"TILE": "w2x1"}, [{}]) is None
    assert unreproducible_pin_flag({"TILE": "w2x1"}, [{}, {}]) is None
    # A pinned cut the resolution trace does not carry was not taken: the compile kept the fused kernel.
    untaken = unreproducible_pin_flag({"PLACE@s_0123456789ab": "cut"}, [{"TILE": "f2"}], placement_knobs=[])
    assert "PLACE@s_0123456789ab=cut realized (unset)" in untaken
    assert unreproducible_pin_flag({"PLACE@s_0123456789ab": "cut"}, [{"TILE": "f2"}]) is None, "no trace, no gate"
    # Global fuse prohibits cuts even when the kernel offers no placement choice. A scoped pin still names a site.
    assert unreproducible_pin_flag({"PLACE": "fuse"}, [{"TILE": "f2"}], placement_knobs=[]) is None
    assert unreproducible_pin_flag({"PLACE@s_0123456789ab": "fuse"}, [{"TILE": "f2"}], placement_knobs=[])
    assert unreproducible_pin_flag({"PLACE": "fuse"}, [{"TILE": "f2"}], placement_knobs=[{"PLACE@s_0123456789ab": "cut"}])
    # Beside a named cut it prohibits every other one, whichever way the cut is named.
    for named in ("PLACE@s_0123456789ab", "PLACE@k_ba9876543210/s_0123456789ab"):
        pins, taken = {"PLACE": "fuse", named: "cut"}, {"PLACE@s_0123456789ab": "cut"}
        assert unreproducible_pin_flag(pins, [{}], placement_knobs=[taken], applied_place_pins={named: "cut"}) is None
        other = unreproducible_pin_flag(
            pins, [{}], placement_knobs=[taken, {"PLACE@s_ffffffffffff": "cut"}], applied_place_pins={named: "cut"}
        )
        assert other == "unreproducible pin: PLACE=fuse realized PLACE@s_ffffffffffff=cut"
    # A trace holding only another family's receipt (a layout decision) took no cut either.
    assert unreproducible_pin_flag({"PLACE": "fuse"}, [{"TILE": "f2"}], placement_knobs=[{"LAYOUT@w": "source"}]) is None
    # A bare folded layout reads alike: a kernel with no layout to choose reads every weight as it is.
    assert unreproducible_pin_flag({"LAYOUT": "folded"}, [{"TILE": "f2"}], placement_knobs=[]) is None
    assert unreproducible_pin_flag({"LAYOUT": "folded"}, [{"TILE": "f2"}], placement_knobs=[{"LAYOUT@w": "source"}])


@pytest.mark.parametrize("ambient_tile", (None, "mma_m16n8k16_f16_f32/f2x4"))
def test_bench_golden_variants_unmatched_pin_fails_row_without_benching(monkeypatch, ambient_tile):
    """End-to-end through ``_bench_golden_variants``: a pinned config whose compiled
    kernels realized different knobs FAILS its row loudly before any bench — status
    ``pin_unmatched``, no bench (benching the fallback realization would measure the
    planner's own pick under the pin's name, the sweep-misleading silent-degrade class) —
    while a config whose pin was honored benches clean, so one bad pin never blocks the
    remaining rows."""
    from types import SimpleNamespace

    from emmy.commands import trace as tmod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    monkeypatch.setattr(tmod, "graph_from_code", lambda code, dynamic_shapes=None: (object(), "slug", (None, (), {})))

    def graph_with(knobs):
        g = Graph()
        g.add_node(op=CudaOp(kernel_name="k", knobs=knobs), inputs=[], output=Tensor("o", (4,)), node_id="n0")
        return g

    compiled = iter([graph_with({"TILE": "mma_m16n8k16_f16_f32/f2x4"}), graph_with({"TILE": "mma_m16n8k16_f16_f32/f1x8"})])
    benched: list = []

    async def fake_bench_pinned_async(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        benched.append(g)
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), None

    backend = SimpleNamespace(compile=lambda g: next(compiled), bench_pinned_async=fake_bench_pinned_async)
    dropped = PinnedRow(name="g.dropped", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"})
    honored = PinnedRow(name="g.honored", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"})
    benches = asyncio.run(_bench_golden_variants(backend, "torch.matmul(a, b)", [dropped, honored], warmup=1, iters=1))
    assert len(benches) == 2
    assert benches[0].status == "pin_unmatched" and benches[0].bench is None
    assert any("unreproducible pin" in f and "NOT benched" in f for f in benches[0].flags)
    assert len(benched) == 1  # only the honored row spent GPU time
    assert benches[1].status == "ok" and benches[1].flags == [] and benches[1].bench is not None


def test_bench_golden_variants_unmatched_place_pin_fails_row_without_benching(monkeypatch):
    """A structural PLACE pin is checked against the greedy resolution trace, not CUDA
    knob stamps: the splice consumes placement before either resulting kernel exists."""
    from types import SimpleNamespace

    from emmy.commands import trace as tmod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.pipeline.search.pins import PLACEMENT_DECISIONS_HINT

    monkeypatch.setattr(tmod, "graph_from_code", lambda code, dynamic_shapes=None: (object(), "slug", (None, (), {})))

    def graph_with(route):
        graph = Graph()
        graph.add_node(op=CudaOp(kernel_name="k"), inputs=[], output=Tensor("o", (4,)), node_id="n0")
        graph.hints.set(PLACEMENT_DECISIONS_HINT, [route])
        return graph

    compiled = iter(
        [
            graph_with({"PLACE": "fuse"}),
            graph_with({"PLACE@s_0123456789ab": "cut"}),
        ]
    )
    benched: list = []

    async def fake_bench_pinned_async(graph, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        benched.append(graph)
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), None

    backend = SimpleNamespace(compile=lambda graph: next(compiled), bench_pinned_async=fake_bench_pinned_async)
    pin = {"PLACE@s_0123456789ab": "cut"}
    missed = PinnedRow(name="g.missed", knobs=pin)
    realized = PinnedRow(name="g.realized", knobs=pin)

    benches = asyncio.run(_bench_golden_variants(backend, "torch.exp(a)", [missed, realized], warmup=1, iters=1))

    assert benches[0].status == "pin_unmatched" and benches[0].bench is None
    assert any("PLACE@s_0123456789ab=cut" in flag for flag in benches[0].flags)
    assert benches[1].status == "ok" and benches[1].flags == []
    assert len(benched) == 1


def test_bench_golden_variants_gates_the_live_env_route_too(monkeypatch):
    """A sweep publishes its route through EMMY_KNOBS and varies schedules per --ab row: a row
    whose compile dropped that route must not bench as a clean result under the row's name."""
    from types import SimpleNamespace

    from emmy.commands import trace as tmod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.pipeline.search.pins import PLACEMENT_DECISIONS_HINT

    monkeypatch.setattr(tmod, "graph_from_code", lambda code, dynamic_shapes=None: (object(), "slug", (None, (), {})))
    monkeypatch.setenv("EMMY_PLACE@S_0123456789AB", "cut")

    graph = Graph()
    graph.add_node(op=CudaOp(kernel_name="k", knobs={"WORK": "t128"}), inputs=[], output=Tensor("o", (4,)), node_id="n0")
    graph.hints.set(PLACEMENT_DECISIONS_HINT, [])

    async def fake_bench_pinned_async(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        raise AssertionError("a row whose env route did not realize must not be benched")

    backend = SimpleNamespace(compile=lambda g: graph, bench_pinned_async=fake_bench_pinned_async)
    row = PinnedRow(name="g.row", knobs={"WORK": "t128"})

    (bench,) = asyncio.run(_bench_golden_variants(backend, "torch.exp(a)", [row], warmup=1, iters=1))

    assert bench.status == "pin_unmatched" and bench.bench is None
    assert any("PLACE@s_0123456789ab=cut" in flag for flag in bench.flags)


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("benchmark run stage exceeded 10.0s"),
        RuntimeError("bench worker exceeded 100.0s wall budget — SIGKILL'd, stream cleaned"),
    ],
    ids=["budget", "hung-worker-sigkill"],
)
def test_bench_golden_variants_survives_row_bench_fail(monkeypatch, failure):
    """A pinned config whose worker job fails is kept as a ``bench_fail`` row (never
    dropped — the table / ``--json`` must show why) and the remaining rows still bench.
    A HANG is not a special case anymore: it dies with the SIGKILL'd worker child and
    surfaces as the same RuntimeError — the parent's CUDA context is never touched, so
    there is no escalation path and no ``os._exit``."""
    from types import SimpleNamespace

    from emmy.commands import trace as tmod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    monkeypatch.setattr(tmod, "graph_from_code", lambda code, dynamic_shapes=None: (object(), "slug", (None, (), {})))

    def graph_with(knobs):
        g = Graph()
        g.add_node(op=CudaOp(kernel_name="k", knobs=knobs), inputs=[], output=Tensor("o", (4,)), node_id="n0")
        return g

    compiled = iter([graph_with({"TILE": "mma_m16n8k16_f16_f32/f1x8"}), graph_with({"TILE": "mma_m16n8k16_f16_f32/f1x8"})])
    calls = iter([failure, None])

    async def fake_bench_pinned_async(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        exc = next(calls)
        if exc is not None:
            raise exc
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), None

    backend = SimpleNamespace(compile=lambda g: next(compiled), bench_pinned_async=fake_bench_pinned_async)
    rows = [
        PinnedRow(name="g.slow", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"}),
        PinnedRow(name="g.fine", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"}),
    ]
    benches = asyncio.run(_bench_golden_variants(backend, "torch.matmul(a, b)", rows, warmup=1, iters=1))
    assert len(benches) == 2
    assert benches[0].status == "bench_fail" and benches[0].bench is None
    assert any("bench_fail" in f for f in benches[0].flags)
    assert benches[1].status == "ok" and benches[1].bench is not None


def test_bench_golden_variants_wrong_answer_gate_uses_worker_outputs(monkeypatch):
    """With a greedy reference supplied, each row's worker job re-executes the pinned
    config on the greedy run's inputs and the RETURNED outputs feed the wrong-answer
    gate: matching outputs stay clean, a silently-wrong kernel flags. Without a
    reference no execution is requested (``run_inputs is None``)."""
    from types import SimpleNamespace

    import numpy as np

    from emmy.commands import trace as tmod
    from emmy.commands.run import _bench_golden_variants
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    monkeypatch.setattr(tmod, "graph_from_code", lambda code, dynamic_shapes=None: (object(), "slug", (None, (), {})))

    def graph_with(knobs):
        g = Graph()
        g.add_node(op=CudaOp(kernel_name="k", knobs=knobs), inputs=[], output=Tensor("o", (4,)), node_id="n0")
        return g

    compiled = iter([graph_with({"TILE": "mma_m16n8k16_f16_f32/f1x8"}), graph_with({"TILE": "mma_m16n8k16_f16_f32/f1x8"})])
    ref_outputs = {"n0": np.array([100.0, 99.0, 98.0, 97.0])}
    row_outputs = iter([{"n0": ref_outputs["n0"].copy()}, {"n0": ref_outputs["n0"] * 0.5}])
    seen_inputs: list = []

    async def fake_bench_pinned_async(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        seen_inputs.append(run_inputs)
        outs = next(row_outputs) if run_inputs is not None else None
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), outs

    backend = SimpleNamespace(compile=lambda g: next(compiled), bench_pinned_async=fake_bench_pinned_async)
    rows = [
        PinnedRow(name="g.good", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"}),
        PinnedRow(name="g.bad", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"}),
    ]
    ref = ({"x": np.zeros((4,))}, ref_outputs)
    benches = asyncio.run(_bench_golden_variants(backend, "torch.matmul(a, b)", rows, warmup=1, iters=1, ref=ref))
    assert seen_inputs == [ref[0], ref[0]]  # the greedy inputs rode each row's job
    assert benches[0].flags == []
    assert any("wrong-answer" in f for f in benches[1].flags)


def test_bench_greedy_isolated_ok_and_bench_fail():
    """The isolated greedy re-bench ships the ALREADY-compiled greedy graph through
    ``bench_pinned_async`` — pinned-row timing semantics, no re-trace / recompile — so
    pinned speedups get a comparable baseline (the interleaved greedy number is ~7% off
    pinned-row semantics). A worker failure is kept as a ``bench_fail`` row and must not
    raise (the pinned rows still bench after it)."""
    from types import SimpleNamespace

    from emmy.commands.run import _bench_greedy_isolated

    compiled = object()
    benched: list = []

    async def ok_bench(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        benched.append(g)
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), None

    gb = asyncio.run(_bench_greedy_isolated(SimpleNamespace(bench_pinned_async=ok_bench), compiled, warmup=1, iters=1))
    assert benched == [compiled]  # the deployed graph itself rode the worker job
    assert gb.status == "ok" and gb.bench is not None and gb.flags == []
    assert gb.sample.name == "greedy (isolated)" and gb.sample.shape is None

    # With the run's reference, the greedy row is timed on its inputs under the pinned rows' key.
    timed_on: list = []

    async def ref_bench(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        timed_on.append((run_inputs, run_inputs_key))
        return BenchmarkResult(min_ms=1.0, time_ms=1.0, per_launch=[]), None

    inputs = {"x": [1.0]}
    asyncio.run(
        _bench_greedy_isolated(SimpleNamespace(bench_pinned_async=ref_bench), compiled, warmup=1, iters=1, ref=(inputs, {}), ref_key="k")
    )
    assert timed_on == [(inputs, "k")]

    async def hung_bench(g, *, run_inputs=None, run_inputs_key=None, warmup, num_iters):
        raise RuntimeError("bench worker exceeded 100.0s wall budget — SIGKILL'd, stream cleaned")

    gb = asyncio.run(_bench_greedy_isolated(SimpleNamespace(bench_pinned_async=hung_bench), compiled, warmup=1, iters=1))
    assert gb.status == "bench_fail" and gb.bench is None
    assert any("bench_fail" in f for f in gb.flags)


def test_lane_discriminates_fast_math_from_std():
    """``_lane`` reads the precision regime off the realized knobs (never a stored flag):
    an f16-accumulate mma atom or ``FAST_EXP`` is ``"fm"``, everything else ``"std"``."""
    from emmy.commands.run import _lane

    assert _lane({"TILE": "mma_m16n8k16_f16_f16/f2x2/k4"}) == "fm"
    assert _lane({"FAST_EXP": "1"}) == "fm"
    assert _lane({"TILE": "f2x8", "WORK": "t32x8"}) == "std"
    assert _lane({}) == "std"


def test_graph_lane_is_any_kernel_not_a_dict_union(monkeypatch):
    """``_graph_lane`` judges each kernel's knobs separately: an fm kernel followed by a std
    kernel realizing the same ``TILE`` key must report ``fm`` in either launch order — a dict
    union keeps only the last kernel's value, making the reported lane launch-order-dependent
    (the phantom-regression trap the lane exists to prevent)."""
    import emmy.commands.run as run_mod

    fm = {"TILE": "mma_m16n8k16_f16_f16/f2x2/k4"}
    std = {"TILE": "f2x8", "WORK": "t32x8"}
    for order in ([fm, std], [std, fm]):
        monkeypatch.setattr(run_mod, "_cuda_knob_dicts", lambda graph, order=order: order)
        assert run_mod._graph_lane(object()) == "fm", f"order {order} must still report fm"
    monkeypatch.setattr(run_mod, "_cuda_knob_dicts", lambda graph: [std, dict(std)])
    assert run_mod._graph_lane(object()) == "std"


def test_pinned_lane_uses_realized_boolean_policy(monkeypatch):
    from types import SimpleNamespace

    from emmy.commands import run as run_mod

    sample = SimpleNamespace(knobs={}, pins={"FAST_EXP": "1"})
    row = run_mod._GoldenBench(sample, object(), None, (), "ok")
    monkeypatch.setattr(run_mod, "_cuda_knob_dicts", lambda _graph: [{"FAST_EXP": True}])

    assert run_mod._pinned_lane(row) == "fm"


@pytest.mark.parametrize(
    ("pins", "lane"),
    [
        ({"FAST_MATH": "True"}, "fm"),
        ({"FAST_MATH": "False"}, "std"),
        ({"F16_MMA_F32_ACC": "1"}, "fm"),
        ({"FP8_MMA": True}, "fm"),
        (
            {"FAST_MATH": True, "FAST_EXP": False, "F16_MMA_F32_ACC": False, "FP8_MMA": False},
            "fm",
        ),
    ],
)
def test_failed_pinned_lane_uses_requested_precision_inputs(pins, lane):
    """A row without a compiled graph keeps the lane its Boolean pins requested."""

    from emmy.commands import run as run_mod

    row = run_mod._GoldenBench(PinnedRow(name="row", pins=pins), None, None, (), "bench_fail")

    assert run_mod._pinned_lane(row) == lane


def test_ab_json_labels_each_row_with_its_lane(tmp_path, monkeypatch):
    """The A/B ``--json`` carries a ``lane`` on the greedy block and on every pinned row so a
    sweep can filter to the greedy's lane — never comparing a pinned ``[fm]`` latency against a
    ``std`` greedy (the phantom-regression trap). CUDA-free: the kernel-node walk is stubbed."""
    import json
    from collections import namedtuple
    from types import SimpleNamespace

    from emmy.commands import run as run_mod

    _FakeNode = namedtuple("_FakeNode", "op id")

    def _node(knobs):
        return _FakeNode(SimpleNamespace(kernel_name="k_matmul", smem_bytes=0, knobs=knobs), "k_matmul")

    greedy_graph, fm_graph, std_graph = (SimpleNamespace(hints={}) for _ in range(3))

    def _nodes(graph):
        knobs = _classic_row(tile="mma_m16n8k16_f16_f16/f2x2/k4") if graph is fm_graph else _classic_row(work="t32x8", tile="f2x8")
        return [_node(knobs)]

    monkeypatch.setattr(run_mod, "_launch_order_cuda_nodes", _nodes)
    monkeypatch.setattr(run_mod, "_placement_knob_dicts", lambda _graph: [])

    def recorded(us):
        return SimpleNamespace(measurements=SimpleNamespace(emmy_us=us, reference_us=None))

    fm = PinnedRow(name="mlp_gate_up", knobs={"TILE": "mma_m16n8k16_f16_f16/f2x2/k4"}, pins={"FAST_MATH": True}, record=recorded(100.0))
    std = PinnedRow(name="mlp_gate_up", knobs={"TILE": "f2x8", "WORK": "t32x8"}, pins={"FAST_MATH": False}, record=recorded(140.0))
    golden_benches = [
        run_mod._GoldenBench(fm, fm_graph, None, (), "ok"),
        run_mod._GoldenBench(std, std_graph, None, (), "ok"),
    ]

    out = tmp_path / "ab.json"
    args = SimpleNamespace(code="x", input=None, ir=None, golden="mlp_gate_up", dynamic=None, warmup=2, iters=5, json=str(out))
    run_mod._write_ab_json(args, {}, greedy_graph, None, golden_benches, greedy_fail=None, greedy_iso=None)

    rec = json.loads(out.read_text())
    assert rec["greedy"]["lane"] == "std"
    lanes = {p["name"] + p["lane"]: p["lane"] for p in rec["pinned"]}  # both rows share the name
    assert sorted(lanes.values()) == ["fm", "std"]
    assert {p["pinned_knobs"]["FAST_MATH"] for p in rec["pinned"]} == {"True", "False"}
    # The filter a sweep applies: only same-lane rows are comparable to the greedy.
    same_lane = [p for p in rec["pinned"] if p["lane"] == rec["greedy"]["lane"]]
    assert len(same_lane) == 1 and same_lane[0]["lane"] == "std"


def test_ab_evidence_captures_each_rows_precision_scope(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from emmy.commands import compile as compile_mod
    from emmy.commands import run as run_mod
    from emmy.compiler.pipeline.search import bench_record
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    seen = []
    monkeypatch.setattr(run_mod, "_records_evidence", lambda _args: True)
    monkeypatch.setattr(compile_mod, "resolve_tune_db", lambda: tmp_path / "bench.db")

    def record(_path, ctx, _graph, _bench):
        seen.append(ctx)
        return 1

    monkeypatch.setattr(bench_record, "record_bench_perf", record)
    samples = run_mod._ab_samples(["FAST_EXP=false,WORK=t32", "FAST_EXP=true,WORK=t64"])
    benches = [run_mod._GoldenBench(sample, object(), object(), [], "ok") for sample in samples]
    with pinned_knobs({"FAST_MATH": False}):
        run_mod._record_bench_evidence(SimpleNamespace(), benches, None)
    assert [ctx.precision_pins()["FAST_EXP"] for ctx in seen] == [False, True]
    assert seen[0].structural_key() != seen[1].structural_key()


_NCU_CSV = """"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","k_matmul_abc123","gpu__time_duration.sum","nsecond","10,000"
"0","k_matmul_abc123","sm__warps_active.avg.pct_of_peak_sustained_active","%","41.5"
"0","k_matmul_abc123","smsp__inst_executed_pipe_lsu.sum","inst","100"
"1","k_matmul_abc123","gpu__time_duration.sum","nsecond","12,000"
"1","k_matmul_abc123","sm__warps_active.avg.pct_of_peak_sustained_active","%","42.5"
"1","k_matmul_abc123","smsp__inst_executed_pipe_lsu.sum","inst","100"
"2","ampere_sgemm_128x64_nn","gpu__time_duration.sum","nsecond","8,000"
"2","ampere_sgemm_128x64_nn","sm__warps_active.avg.pct_of_peak_sustained_active","%","80.0"
"2","ampere_sgemm_128x64_nn","launch__registers_per_thread","register/thread","90"
"""


def test_parse_ncu_csv_keeps_both_sides_and_aggregates():
    """The parser keeps the reference (cuBLAS / aten) rows beside the ``k_*`` rows
    (the comparison table needs both) and aggregates multi-launch rows: ``.sum`` /
    ``smsp__*`` counters add up, percentages average."""
    from emmy.commands.ncu import _ncu_units, _parse_ncu_csv

    parsed = _parse_ncu_csv(_NCU_CSV)
    assert set(parsed) == {"k_matmul_abc123", "ampere_sgemm_128x64_nn"}
    dep = parsed["k_matmul_abc123"]
    assert dep["gpu__time_duration.sum"] == 22000.0  # summed over the two launches
    assert dep["sm__warps_active.avg.pct_of_peak_sustained_active"] == 42.0  # averaged
    assert dep["smsp__inst_executed_pipe_lsu.sum"] == 200.0
    assert _ncu_units(_NCU_CSV)["gpu__time_duration.sum"] == "nsecond"


def test_print_ncu_compare_renders_dep_then_ref(capsys):
    """The compare table puts emmy rows above the reference rows, carries the
    duration unit in the header, and dashes out metrics a side didn't report."""
    from emmy.commands.ncu import _ncu_units, _parse_ncu_csv, _print_ncu_compare

    _print_ncu_compare(_parse_ncu_csv(_NCU_CSV), _ncu_units(_NCU_CSV))
    out = capsys.readouterr().out
    assert "ncu compare" in out
    assert out.index("k_matmul_abc123") < out.index("ampere_sgemm_128x64_nn")  # dep side first
    assert "dur (nsecond)" in out
    lines = [ln for ln in out.splitlines() if "ampere_sgemm" in ln]
    assert lines and lines[0].split()[-1] == "90"  # regs lands in the last column
    assert "-" in lines[0]  # unreported metrics dash out


@requires_cuda
def test_run_ab_bench_shows_pinned_row(run_cli):
    """``run --code ... --bench --ab KNOBS`` benches the pinned config and prints it
    as an ``ab KNOBS``-labeled row in the kernel table. The pin must REALIZE (a valid
    scalar-tile spelling for this shape) — an unmatched pin now fails its row loudly
    and exits non-zero instead of benching the planner's pick under the pin's name."""
    rc, stdout, stderr = run_cli(
        "run", "--code", "torch.matmul(torch.randn(64, 64), torch.randn(64, 64))", "--bench", "--ab", "TILE=f2x2,WORK=t16x16"
    )
    assert rc == 0, f"stderr: {stderr}"
    assert "ab TILE=f2x2,WORK=t16x16" in stdout, stdout


@requires_cuda
def test_run_ab_bench_unmatched_pin_fails_loudly(run_cli):
    """An ``--ab`` pin that matches no offered row (a knob family that does not exist)
    is NOT benched — the row fails loudly (``unreproducible pin`` on the row, no timing)
    and the run exits non-zero, instead of silently benching the planner's own pick
    under the pin's name (the pin-spelling trap the golden sweeps kept hitting)."""
    rc, stdout, _stderr = run_cli(
        "run", "--code", "torch.matmul(torch.randn(64, 64), torch.randn(64, 64))", "--bench", "--ab", "BM=8,BN=16"
    )
    assert rc != 0, "an unmatched --ab pin must fail the run"
    assert "unreproducible pin" in stdout, stdout
    assert "! ab BM=8,BN=16" in stdout, stdout


@requires_cuda
def test_run_code_rmsnorm_accuracy(run_cli, dtype):
    rc, _, stderr = run_cli("run", "--code", f"torch.nn.RMSNorm(64)({_randn('1,8,64', dtype)})")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_rmsnorm_via_pow_neg_half(run_cli):
    """Gemma-style RMSNorm normalization uses ``torch.pow(ms, -0.5)`` (not
    ``rsqrt``); the exponent arrives as a broadcast constant. Guards the
    ``030_pow`` regression where every ``pow`` was squared — here that would
    compute ``x * (mean+eps)²`` and fail the eager comparison."""
    code = "x = torch.randn(2,64,256); torch.mul(x, torch.pow(torch.mean(torch.pow(x,2),-1,keepdim=True)+1e-6, -0.5))"
    rc, _, stderr = run_cli("run", "--code", code)
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_matmul_accuracy(run_cli, dtype):
    rc, _, stderr = run_cli("run", "--code", f"torch.matmul({_randn('16,32', dtype)}, {_randn('32,16', dtype)})")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
@requires_sm(8)
def test_run_code_target_override(run_cli):
    """``--gpu-arch sm_80`` gates lowering to the cp.async path (no TMA); the kernel still runs
    on the live device and must match eager, so ``rc == 0`` is the accuracy assertion."""
    rc, _, stderr = run_cli("run", "--code", "torch.matmul(torch.randn(256, 256), torch.randn(256, 256))", "--gpu-arch", "sm_80")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_rmsnorm_blockify(run_cli, dtype):
    """Wide hidden + ≥16 rows triggers blockify on the row axis. Regression
    test: cooperative load step must match the actual thread count, not
    BLOCK_SIZE=256, or staged-weight indices get skipped."""
    rc, _, stderr = run_cli("run", "--code", f"torch.nn.RMSNorm(2048)({_randn('1,32,2048', dtype)})")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_softmax_blockify(run_cli, dtype):
    rc, _, stderr = run_cli("run", "--code", f"torch.nn.functional.softmax({_randn('32,2048', dtype)}, dim=-1)")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_matmul_blockify(run_cli, dtype):
    rc, _, stderr = run_cli("run", "--code", f"torch.matmul({_randn('64,128', dtype)}, {_randn('128,64', dtype)})")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_wide_rmsnorm_accuracy(run_cli):
    """A whole-command smoke over a 2048-wide RMS-norm reduce, where the partition matters.

    This used to sweep ``EMMY_FK`` x ``EMMY_BR`` for the register-tiled reduce. Neither name is a
    registered knob any more — the reduce partition is spelled by ``REDUCE`` — so all six cells ran
    the identical greedy compile. The partition variants are covered as data, per schedule, in
    ``tests/compiler/realization/cases/reduce/``."""
    rc, _, stderr = run_cli("run", "--code", "torch.nn.RMSNorm(2048)(torch.randn(4,32,2048))")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_fp16_matmul_accuracy(run_cli):
    """A whole-command smoke over an fp16 matmul: ``rc == 0`` asserts it matches eager.

    This used to pin ``EMMY_MMA=0`` plus an ``EMMY_FK`` window; neither is a registered knob any
    more (the tier and its register tile are both spelled by ``TILE``), so all three cells ran the
    same greedy compile. The scalar fp16 tier is a corpus case."""
    rc, _, stderr = run_cli("run", "--code", "torch.randn(256,256,dtype=torch.float16) @ torch.randn(256,256,dtype=torch.float16)")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_softmax_accuracy(run_cli):
    """A whole-command smoke over softmax, which carries both a ``max`` and a ``sum`` reduce.

    Same dead-pin story as the RMS-norm smoke above: the ``EMMY_FK`` / ``EMMY_BR`` sweep it used to
    carry pinned nothing. The cross-accumulator folds are covered per schedule in the corpus."""
    rc, _, stderr = run_cli("run", "--code", "torch.softmax(torch.randn(4,32,2048), dim=-1)")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_linear_blockify(run_cli):
    rc, _, stderr = run_cli("run", "--code", "torch.nn.Linear(2048, 2048, bias=False)(torch.randn(1, 32, 2048))")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_matmul_k_chunked(run_cli):
    """Matmul with K large enough to exercise the K-chunked SGEMM path
    (BK=64). Regression: the K_o outer loop is syntactically a free
    Loop (no immediate Accum) but the Init for the running accumulator
    must still land at the surrounding Tile body so it persists across
    K_o iterations."""
    rc, _, stderr = run_cli("run", "--code", "torch.matmul(torch.randn(128, 2048), torch.randn(2048, 128))")
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_sdpa_k_chunked(run_cli):
    """SDPA: the per-output free loop (head_dim) wraps a reduce loop +
    a Write — its body has a Write so it is *not* a reduce-passthrough
    and the per-output accumulator must reset per iteration. Pairs
    with the matmul case above to cover both branches of the recursive
    reduce-crossing rule."""
    rc, _, stderr = run_cli(
        "run",
        "--code",
        "torch.nn.functional.scaled_dot_product_attention(torch.randn(1,2,32,64), torch.randn(1,2,32,64), torch.randn(1,2,32,64))",
    )
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_sdpa_tinyllama_per_head(run_cli):
    """Per-head SDPA at TinyLlama-block-seq=512 dimensions (M=512, K=512,
    N=64). The K=512 reduction does not fit a full smem slab once register-tile
    + double-buffer apply, so this exercises the chunked blockify + staging
    path on the per-head shape."""
    rc, _, stderr = run_cli(
        "run",
        "--code",
        "torch.nn.functional.scaled_dot_product_attention(torch.randn(1,1,512,64), torch.randn(1,1,512,64), torch.randn(1,1,512,64))",
    )
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_sdpa_seq1024_dynamic_smem(run_cli):
    """SDPA at seq_len=1024, 32 heads: the Q·Kᵀ kernel needs ~50 KB of
    smem after register-tile + double-buffer + bank-pad — well past the
    48 KB static cap. Pins the dynamic-smem pool path: kernel must
    declare ``extern __shared__ ... _smem_pool[]``, the launch must pass
    ``shared_mem=smem_bytes``, and ``cudaFuncSetAttribute(MaxDynamicShared
    MemorySize)`` must opt this kernel into the device's larger dynamic
    allowance."""
    rc, _, stderr = run_cli(
        "run",
        "--code",
        "torch.nn.functional.scaled_dot_product_attention(torch.randn(1,32,1024,64), torch.randn(1,32,1024,64), torch.randn(1,32,1024,64))",
    )
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_code_sdpa_tinyllama_full(run_cli):
    """Full multi-head TinyLlama-block-seq=512 SDPA (1 batch × 32 heads ×
    512 × 64). Regression: the blockify + staging interaction
    over-allocated per-block smem (PTXAS rejected the kernel with
    ``uses too much shared data``, 0xc600 > 0xc000 = 49152 cap)."""
    rc, _, stderr = run_cli(
        "run",
        "--code",
        "torch.nn.functional.scaled_dot_product_attention(torch.randn(1,32,512,64), torch.randn(1,32,512,64), torch.randn(1,32,512,64))",
    )
    assert rc == 0, f"stderr: {stderr}"


@requires_cuda
def test_run_bench_prints_table(run_cli):
    rc, stdout, stderr = run_cli("run", "--code", "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "--bench", "--warmup", "2", "--iters", "5")
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    assert "Eager PyTorch" in log
    assert "Emmy" in log
    assert "vs Eager" in log


# --- --ir mode -------------------------------------------------------------


def _dump_ir(project_root: Path, code: str, stage: str, out_dir: Path) -> Path:
    """Run ``emmy compile --code <code> --dump-dir`` and return the path
    to the JSON dump for the requested stage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(
        [sys.executable, "-m", "emmy.emmy", "compile", "--code", code, "--dump-dir", str(out_dir), "--ir", stage],
        capture_output=True,
        text=True,
        cwd=project_root,
    )
    assert rc.returncode == 0, rc.stderr
    # Stage dumps are named ``NN_<pass>.json`` after the stage's last pass — pick the matching one. The PTX stage's
    # last pass is ``lowering/cuda``.
    dumped = {"ptx": "lowering/cuda"}.get(stage, stage)
    candidates = sorted(out_dir.glob(f"*_{dumped.replace('/', '_')}*.json"))
    candidates = [p for p in candidates if not p.name.endswith(".rules.json") and not p.name.endswith(".kernels.json")]
    assert candidates, f"no dump matched stage={stage} in {out_dir}: {list(out_dir.iterdir())}"
    return candidates[-1]


@requires_cuda
def test_run_ir_loop_stage(run_cli, project_root, tmp_path):
    """``emmy run --ir <loop.json>`` loads loop IR and runs the
    remaining tile / kernel / cuda passes, executes with random inputs."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "loop", tmp_path)
    rc, stdout, stderr = run_cli("run", "-v", "--ir", str(ir_path))
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    assert "Loaded loop IR" in log
    assert "tile/lift" in log


@requires_cuda
def test_run_positional_json_like_ir(run_cli, project_root, tmp_path):
    """A ``.json`` passed as the positional input takes the same IR path as ``--ir``."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "loop", tmp_path)
    rc, stdout, stderr = run_cli("run", "-v", str(ir_path))
    assert rc == 0, f"stderr: {stderr}"
    assert "Loaded loop IR" in (stdout + stderr)


@requires_cuda
def test_run_ir_tile_stage(run_cli, project_root, tmp_path):
    """Tile-IR JSON loads and runs only the kernel + cuda tail."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "tile", tmp_path)
    rc, stdout, stderr = run_cli("run", "-v", "--ir", str(ir_path))
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    assert "Loaded tile IR" in log
    assert "lowering/kernel" in log
    # tile-stage already ran the tile passes, so none of them should be in the tail list.
    assert "running tail passes: ['lowering/materialize', 'lowering/kernel'" in log


@requires_cuda
def test_run_ir_kernel_stage(run_cli, project_root, tmp_path):
    """Kernel-IR JSON loads and runs only the cuda tail."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "kernel", tmp_path)
    rc, stdout, stderr = run_cli("run", "-v", "--ir", str(ir_path))
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    assert "Loaded kernel IR" in log
    assert "running tail passes: ['lowering/cuda']" in log


@requires_cuda
def test_run_ir_ptx_stage_no_tail(run_cli, project_root, tmp_path):
    """Already-lowered PTX-stage IR has no remaining passes."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "ptx", tmp_path)
    rc, stdout, stderr = run_cli("run", "-v", "--ir", str(ir_path))
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    assert "Loaded ptx IR" in log
    assert "running tail passes: (none)" in log


@requires_cuda
def test_run_ir_bench(run_cli, project_root, tmp_path):
    """``--bench`` with ``--ir`` prints just the emmy latency row
    (no eager reference is available for partial-IR mode)."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "tile", tmp_path)
    rc, stdout, stderr = run_cli("run", "--ir", str(ir_path), "--bench", "--warmup", "2", "--iters", "5")
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    assert "Emmy" in log
    assert "Latency (us)" in log


@requires_cuda
def test_run_ir_seed_reproducible(run_cli, project_root, tmp_path):
    """Two runs with the same seed produce the same output mean."""
    ir_path = _dump_ir(project_root, "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "tile", tmp_path)
    runs = []
    for _ in range(2):
        rc, stdout, stderr = run_cli("run", "-v", "--ir", str(ir_path), "--seed", "42")
        assert rc == 0
        # Output line: "Output rms_norm: shape=... finite=True mean=<value>"
        for line in (stdout + stderr).splitlines():
            if "mean=" in line:
                runs.append(line.split("mean=")[-1].strip())
                break
    assert len(runs) == 2 and runs[0] == runs[1], runs


def test_run_ir_invalid_json(run_cli, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    rc, _, stderr = run_cli("run", "--ir", str(bad))
    assert rc != 0


def test_run_ir_missing_file(run_cli, tmp_path):
    rc, _, stderr = run_cli("run", "--ir", str(tmp_path / "does_not_exist.json"))
    assert rc != 0


@requires_cuda
def test_run_code_dynamic_seq_len(run_cli):
    """``run --code --dynamic seq_len@x:1`` traces with torch.export's
    dynamic_shapes, compiles to a single ``int seq_len``-arg kernel,
    runs it at the canonical shape, and checks accuracy against eager."""
    rc, _, stderr = run_cli(
        "run",
        "--code",
        "torch.nn.RMSNorm(64)(torch.randn(1,8,64))",
        "--dynamic",
        "seq_len@x:1",
    )
    assert rc == 0, f"stderr: {stderr}"


# ---------------------------------------------------------------------------
# bind_inputs: integer-dtype preservation
# ---------------------------------------------------------------------------


def test_bind_inputs_preserves_int_dtype():
    """``bind_inputs`` must cast each torch input to the numpy dtype
    that matches the graph's declared ``Tensor.dtype`` — not blanket-
    cast to float32 as it did before integer placeholders (``input_ids``,
    ``position_ids``) became part of whole-model traces. A float32 cast
    of int64 indices would silently corrupt the embedding-lookup path."""
    import numpy as np

    from emmy.compiler import dtype as dt
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.loader.binder import bind_inputs

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("input_ids", (1, 8), dt.I64), node_id="input_ids")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("position_ids", (1, 8), dt.I32), node_id="position_ids")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("activations", (1, 8, 16), dt.F32), node_id="activations")
    g.inputs = ["input_ids", "position_ids", "activations"]

    class _EmptyModule:
        def named_parameters(self, remove_duplicate=True):
            return iter(())

        def named_buffers(self, remove_duplicate=True):
            return iter(())

    input_ids = torch.zeros((1, 8), dtype=torch.long)
    position_ids = torch.arange(8, dtype=torch.int32).unsqueeze(0)
    activations = torch.randn(1, 8, 16)

    bound = bind_inputs(g, _EmptyModule(), (input_ids, position_ids, activations), {})

    assert bound["input_ids"].dtype == np.int64
    assert bound["position_ids"].dtype == np.int32
    assert bound["activations"].dtype == np.float32
    # Values must round-trip without precision loss.
    np.testing.assert_array_equal(bound["position_ids"], np.arange(8, dtype=np.int32)[None, :])


def test_bind_inputs_preserves_bf16_bits_for_inputs_and_constants():
    import numpy as np

    from emmy.compiler import dtype as dt
    from emmy.compiler.backend.correctness import comparison_outputs
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.loader.binder import bind_inputs

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (2,), dt.BF16), node_id="x")
    g.add_node(
        op=ConstantOp(name="weight", source_path="weight"),
        inputs=[],
        output=Tensor("weight", (2,), dt.BF16),
        node_id="weight",
    )
    g.inputs = ["x"]
    g.outputs = ["x"]

    class _Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([3.0, -4.0], dtype=torch.bfloat16))

    x = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    bound = bind_inputs(g, _Module(), (x,), {})

    assert bound["x"].dtype == np.uint16
    assert bound["weight"].dtype == np.uint16
    np.testing.assert_array_equal(bound["x"], x.view(torch.uint16).numpy())
    np.testing.assert_array_equal(
        comparison_outputs({"x": bound["x"]}, g)["x"],
        np.array([1.0, -2.0], dtype=np.float32),
    )


@pytest.mark.parametrize(
    "fmt,codes,reference,changed",
    [
        ("f4e2m1x2", [0x88, 0x21], [0x00, 0x21], [0x22, 0x31]),
        ("f8e4m3", [0x80, 0x38], [0x00, 0x38], [0x39, 0x40]),
        ("f8e5m2", [0x80, 0x3C], [0x00, 0x3C], [0x3D, 0x40]),
    ],
)
def test_quantized_correctness_decodes_signed_zero_but_rejects_other_codes(fmt, codes, reference, changed):
    import numpy as np

    from emmy.compiler import dtype as dt
    from emmy.compiler.backend.correctness import (
        _exact_outputs,
        check_accuracy,
        comparison_outputs,
        eager_outputs_by_name,
        quantized_outputs,
        strict_correctness_proof,
        wrong_answer_flag,
    )
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp

    graph = Graph()
    graph.add_node(op=InputOp(), inputs=[], output=Tensor("packed", (1, 2), fmt), node_id="packed")
    graph.inputs = graph.outputs = ["packed"]

    emmy = comparison_outputs({"packed": np.array([codes], dtype=np.uint8)}, graph)
    tensor = torch.tensor([reference], dtype=torch.uint8)
    eager = eager_outputs_by_name(emmy, tensor, graph)
    exact = _exact_outputs(graph, {"packed": tensor}, emmy)
    np.testing.assert_array_equal(exact["packed"], eager["packed"])
    quantized = quantized_outputs(emmy, graph)
    assert quantized == (frozenset({"packed"}) if fmt == "f4e2m1x2" else frozenset())
    assert wrong_answer_flag(emmy, eager, quantized) is None
    assert check_accuracy(emmy, eager) is None
    assert strict_correctness_proof(emmy, eager, exact_out=exact)["status"] == "pass"
    if fmt != "f4e2m1x2":
        torch_format = torch.float8_e4m3fn if fmt == "f8e4m3" else torch.float8_e5m2
        native = eager_outputs_by_name(emmy, tensor.view(torch_format), graph)
        np.testing.assert_array_equal(native["packed"], eager["packed"])
    for code in changed:
        bad = comparison_outputs({"packed": np.array([[codes[0], code]], dtype=np.uint8)}, graph)
        assert wrong_answer_flag(bad, eager, quantized) is not None
        assert strict_correctness_proof(bad, eager, exact_out=exact)["status"] == "fail"

    opaque = Graph()
    opaque.add_node(op=InputOp(), inputs=[], output=Tensor("packed", (1, 2), dt.U8), node_id="packed")
    opaque.inputs = opaque.outputs = ["packed"]
    bits = comparison_outputs({"packed": np.array([[0x88, 0x21]], dtype=np.uint8)}, opaque)
    assert bits["packed"].dtype == np.uint8
    np.testing.assert_array_equal(bits["packed"], [[0x88, 0x21]])


def test_bind_inputs_arity_mismatch_raises():
    """Binding failures RAISE (with the real cause) instead of ``sys.exit`` — the function
    also runs inside the bench worker child, where an exit(1) reached the parent as an
    opaque ``SystemExit(1)`` with the cause stranded in the child's log stream."""
    from emmy.compiler import dtype as dt
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.loader.binder import bind_inputs

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4,), dt.F32), node_id="x")
    g.inputs = ["x"]

    class _EmptyModule:
        def named_parameters(self, remove_duplicate=True):
            return iter(())

        def named_buffers(self, remove_duplicate=True):
            return iter(())

    with pytest.raises(RuntimeError, match="arity mismatch"):
        bind_inputs(g, _EmptyModule(), (), {})


def test_compare_wall_s_scales_with_kernel_count():
    """The comparison job's SIGKILL wall cap derives from the workload — a fixed cap
    false-fails big-model runs whose child legitimately pays a first kernel build per
    kernel (bounded by the in-child compile budget) before ever benching."""
    from types import SimpleNamespace

    from emmy import config
    from emmy.commands.run import _compare_wall_s
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.cuda.ir import CudaOp

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4,)), node_id="x")
    for i in range(3):
        g.add_node(op=CudaOp(kernel_name=f"k{i}"), inputs=[], output=Tensor(f"o{i}", (4,)), node_id=f"n{i}")
    backend = SimpleNamespace(bench_compile_timeout_s=30.0, bench_run_timeout_s=10.0)
    # The first-iteration watchdog deadline is in the cap, so a hang is named before the kill.
    watchdog_s = config.first_iter_timeout_ms() / 1000.0
    assert _compare_wall_s(g, backend, base_s=240.0) == 240.0 + 3 * 30.0 + watchdog_s + 10.0
    # A kernel-less graph still gets one compile budget of headroom.
    assert _compare_wall_s(Graph(), backend, base_s=60.0) == 60.0 + 30.0 + watchdog_s + 10.0


def test_launch_order_cuda_nodes_pairs_by_topo_not_dict_order():
    """The per-kernel table pairs ``bench.per_launch`` times to kernels by launch index,
    and the backend launches in ``graph.topological_order()`` — NOT graph dict order.
    Node-splitting passes insert a producer (the split ``__partial``) after its consumer
    in dict order, which used to cross-label the rows: the 4 µs norm kernel printed the
    1573 µs matmul-partial's time and vice versa (nsys-verified on the gemma-4-12B
    QK-norm reproducer). ``_launch_order_cuda_nodes`` must return topo order regardless
    of insertion order."""
    from emmy.commands.run import _launch_order_cuda_nodes
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.cuda import CudaOp

    def _cuda_op(name, args):
        return CudaOp(kernel_source="", kernel_name=name, arg_order=args, grid=(1, 1, 1), block=(1, 1, 1))

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("A", (8,)), node_id="A")
    g.add_node(op=_cuda_op("k_producer", ("A", "T")), inputs=["A"], output=Tensor("T", (8,)), node_id="T")
    g.add_node(op=_cuda_op("k_consumer", ("T", "C")), inputs=["T"], output=Tensor("C", (8,)), node_id="C")
    g.inputs = ["A"]
    g.outputs = ["C"]
    # Simulate the split pass's dict layout: the consumer precedes its producer in insertion order.
    g.nodes = {nid: g.nodes[nid] for nid in ("A", "C", "T")}

    names = [n.op.kernel_name for n in _launch_order_cuda_nodes(g)]
    assert names == ["k_producer", "k_consumer"]


def test_accuracy_check_fails_scrambled_output_passes_outliers():
    """The accuracy verdict's three clauses each do their one job (the PR #354 sync-fill
    incident: a swizzle fill/drain mismatch SCRAMBLED the A slab and the old fp16 form —
    ``max ≤ peak OR mean ≤ peak`` — passed the permuted output at mean_diff 15% of peak):

    - a PERMUTED fp16 output must FAIL (systematic corruption — the tight mean gate), even
      though its max error can sit near the loose fp16 outlier ceiling;
    - a correct fp16 output with small noise plus a few atomic-reorder-style OUTLIERS must
      PASS (the near-zero mean vouches for them — the split-K escape hatch);
    - a correct low-noise output must PASS the plain path.

    The verdict is a pure return value (no print / exit — it runs in the bench worker
    child, whose stdout is the pickle protocol channel)."""
    import numpy as np
    import torch

    from emmy.compiler.backend.correctness import check_accuracy

    rng = np.random.default_rng(0)
    eager = torch.from_numpy((rng.standard_normal(1 << 16) * 20).astype(np.float32))

    def verdicts(arr):
        return check_accuracy({"o": arr}, eager) is not None

    base = eager.numpy()
    # Scrambled (permutation of the correct values): must FAIL.
    assert verdicts(rng.permutation(base).astype(np.float16)), "a permuted output must fail the mean gate"
    # Correct + tiny noise + a few big outliers (the split-K atomic-reorder class): must PASS.
    noisy = base + rng.standard_normal(base.shape) * 0.01
    noisy[:4] += np.abs(base).max() * 0.5  # outliers past the fp32 max ceiling, near the fp16 one
    assert not verdicts(noisy.astype(np.float16)), "outliers with a near-zero mean must pass (escape hatch)"
    # Correct low-noise: must PASS.
    assert not verdicts((base + rng.standard_normal(base.shape) * 0.001).astype(np.float16))


def test_accuracy_check_rejects_missing_or_misordered_output_shape():
    import numpy as np
    import torch

    from emmy.compiler.backend.correctness import check_accuracy

    outputs = {
        "small": np.zeros(4, dtype=np.float32),
        "large": np.zeros(8, dtype=np.float32),
    }
    eager = (torch.zeros(8), torch.zeros(4))

    error = check_accuracy(outputs, eager)

    assert error is not None
    assert "size 4 does not match eager 8" in error


def test_accuracy_check_pairs_named_outputs_independent_of_mapping_order():
    import numpy as np
    import torch

    from emmy.compiler.backend.correctness import check_accuracy, strict_correctness_proof

    outputs = {
        "small": np.arange(4, dtype=np.float32),
        "large": np.arange(8, dtype=np.float32) + 1,
    }
    eager = {
        "large": torch.arange(8) + 1.0,
        "small": torch.arange(4) * 1.0,
    }

    assert check_accuracy(outputs, eager) is None
    assert strict_correctness_proof(outputs, eager)["status"] == "pass"


def test_accuracy_check_gaussian_fp16_budget_not_free():
    """A GAUSSIAN fp16 output earns no outlier budget (``peak ≈ 5·RMS`` — the heavy-tail
    signature ``peak > 8·RMS`` doesn't fire), and the escape hatch consults the budget:

    - a mass corruption whose amplitude keeps the mean near zero (a tail-guard window
      clobbering thousands of cells at ~1×peak on a 2^20 output: mean ≈ 0.3% of peak,
      under ``escape_tol``) must FAIL — before the escape hatch was budgeted, a near-zero
      mean vouched for it;
    - a handful of over-peak cells riding ELEVATED broad noise (mean between ``escape_tol``
      and ``mean_tol``) must FAIL — on a gaussian output cells past ``tol`` = peak are
      corruption, and without the near-zero mean the escape hatch won't vouch;
    - the same handful on an otherwise-clean output still PASSES (the legit split-K
      reorder class — the accepted blind spot the escape hatch exists for)."""
    import numpy as np
    import torch

    from emmy.compiler.backend.correctness import check_accuracy

    rng = np.random.default_rng(3)
    n = 1 << 20
    base = rng.standard_normal(n) * 20
    eager = torch.from_numpy(base.astype(np.float32))
    peak = float(np.abs(base).max())

    def fails(arr):
        return check_accuracy({"o": arr.astype(np.float16)}, eager) is not None

    window = base.copy()
    window[10_000:13_000] += 1.1 * peak
    assert fails(window), "thousands of over-tol cells must fail even with a near-zero mean"
    # 5.5% relative noise → mean_diff ≈ 0.8% of peak: over escape_tol (0.5%), under mean_tol (3%).
    dirty = base * (1 + rng.standard_normal(n) * 0.055)
    dirty[:5] = base[:5] + 2.5 * peak
    assert fails(dirty), "over-peak cells on a gaussian output must not ride the max-path budget"
    clean = base.copy()
    clean[:5] = base[:5] + 2.5 * peak
    assert not fails(clean), "a handful of reorder-class outliers with a near-zero mean still passes"


def test_accuracy_check_heavy_tailed_fp16_outputs():
    """The HEAVY-TAILED fp16 regime (a gemma-4 layer output: peak ≈ 24·RMS from outlier
    channels + layer_scalar): the current legitimate fp16 path measures per-cell diffs up
    to ~peak with mean_diff ≈ 1% of peak, so a binary ``max ≤ peak`` ceiling was a rerun-
    passes coin flip (the layer-0 bench abort flake). The fp16 max clause is an outlier
    BUDGET (≤ ~0.0015% of cells over ``tol``) under a HARD 4×tol garbage ceiling, and the
    mean gate is floored by the output's own permutation score (3%-of-peak over-scales by
    ~25× here — a scramble was a coin flip against it). Shapes mirror measured layer-0
    captures (2026-07-16, RTX 4080): correct mean ≈ 0.65× the gate, scramble ≈ 1.4×."""
    import numpy as np
    import torch

    from emmy.compiler.backend.correctness import check_accuracy

    rng = np.random.default_rng(7)
    n = 1 << 20
    # Gaussian bulk (σ=1) + 0.5% outlier channels at ~12-26σ — peak/RMS ≈ 20+.
    base = rng.standard_normal(n)
    hot = rng.choice(n, n // 200, replace=False)
    base[hot] *= rng.uniform(12.0, 26.0, hot.size)
    eager = torch.from_numpy(base.astype(np.float32))
    peak = float(np.abs(base).max())

    def fails(arr):
        return check_accuracy({"o": arr.astype(np.float16)}, eager) is not None

    # The measured correct-run shape: ~1.5% relative noise on every cell plus a heavy
    # diff tail — a few cells drifting past peak (the flake draw). Must PASS.
    correct = base * (1 + rng.standard_normal(n) * 0.015)
    correct[:3] = base[:3] + 1.3 * peak
    assert not fails(correct), "a heavy-tailed correct run with a few over-peak tail cells must pass"
    # One garbage cell (uninitialized read / Inf math class): must FAIL the hard ceiling.
    garbage = correct.copy()
    garbage[7] = 8 * peak
    assert fails(garbage), "a single cell past the 4x garbage ceiling must fail"
    # A corrupt tile (a CTA's worth of cells shifted past peak): must FAIL the budget.
    tile = base.copy()
    tile[1000:5096] += 1.5 * peak
    assert fails(tile), "thousands of over-tol cells must blow the outlier budget"
    # A permutation: must FAIL the permutation-floored mean gate (3%-of-peak alone is a
    # coin flip on this distribution — the floor is what catches it deterministically).
    assert fails(rng.permutation(base)), "a permuted heavy-tailed output must fail the mean gate"


def test_accuracy_check_holds_a_large_output_in_arrays_not_lists():
    """The check once walked Python lists, one float object per cell: measured at 2M cells it peaked at 13.3 f64
    copies of the output and took 6.6 s, which for an LM-head output at sequence 512 (134M cells) is 14 GB. In
    arrays the same verdict costs 4.3 copies and well under a second."""
    import tracemalloc

    import numpy as np
    import torch

    from emmy.compiler.backend.correctness import check_accuracy

    cells = 1 << 21
    eager = torch.from_numpy(np.random.default_rng(0).standard_normal(cells).astype(np.float16))
    tracemalloc.start()
    assert check_accuracy({"o": eager.numpy().copy()}, eager) is None
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Measured: 4.3 f64 copies of the output in arrays, 13.3 in lists.
    assert peak < 8 * 8 * cells


def test_write_ab_json_greedy_bench_fail_and_record_knobs(tmp_path):
    """The ``--json`` record survives a failed greedy row: the greedy block carries
    ``status: bench_fail`` + ``error`` with null timings, pinned rows carry their own
    ``status``, and every kernel row exposes ``record_knobs`` — the realized tuning knobs
    as the complete exact-site schedule a golden recording copies verbatim."""
    import json
    from types import SimpleNamespace

    from emmy.commands.run import _GoldenBench, _write_ab_json
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    def graph_with(knobs):
        g = Graph()
        g.add_node(op=CudaOp(kernel_name="k", knobs=knobs), inputs=[], output=Tensor("o", (4,)), node_id="n0")
        return g

    greedy_knobs = _classic_row(tile="mma_m16n8k16_f16_f32/f1x1", reduce="g2k")
    greedy_graph = graph_with(greedy_knobs)
    unmatched = _GoldenBench(
        PinnedRow(name="g.unmatched", knobs={"TILE": "mma_m16n8k16_f16_f32/f1x8"}),
        graph_with(_classic_row(tile="mma_m16n8k16_f16_f32/f2x4")),
        None,
        ["unreproducible pin: TILE=mma_m16n8k16_f16_f32/f1x8 realized mma_m16n8k16_f16_f32/f2x4 — row NOT benched"],
        "pin_unmatched",
    )
    args = SimpleNamespace(
        json=str(tmp_path / "ab.json"), code="torch.matmul(a, b)", input=None, ir=None, golden=None, dynamic=None, warmup=1, iters=1
    )
    _write_ab_json(args, {}, greedy_graph, None, [unmatched], greedy_fail="greedy bench failed: hung")
    rec = json.loads((tmp_path / "ab.json").read_text())
    assert rec["greedy"]["status"] == "bench_fail" and "hung" in rec["greedy"]["error"]
    assert rec["greedy"]["total_us"] is None
    krow = rec["greedy"]["kernels"][0]
    assert krow["us"] is None
    assert krow["record_knobs"] == greedy_knobs
    row = rec["pinned"][0]
    assert row["status"] == "pin_unmatched" and row["total_us"] is None
    assert any("NOT benched" in f for f in row["flags"])


def test_the_bench_record_always_says_whether_the_emmy_row_was_checked(tmp_path):
    """A latency is not evidence until something says the output was right, so the record carries
    that verdict in every state — including the two that used to be an absence.

    Without ``--strict`` the bench still compares against eager, on dtype-scaled tolerances wide
    enough to pass fp16 accumulation drift, and that verdict reached the log and nothing else. So
    a failed check and a target with no eager reference at all both landed in the file as a
    latency with no ``correctness`` key, indistinguishable from a row that passed. A survey pass
    ranks on this file: one kernel here passed the scaled check, failed the strict one on 198 of
    3.1M elements, and was ranked on a number nothing had verified."""
    import json
    from types import SimpleNamespace

    from emmy.commands.run import _write_ab_json
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    graph = Graph()
    graph.add_node(op=CudaOp(kernel_name="k", knobs=_classic_row()), inputs=[], output=Tensor("o", (4,)), node_id="n0")

    def record(results, column="Emmy", **kwargs):
        args = SimpleNamespace(
            json=str(tmp_path / "ab.json"), code="torch.matmul(a, b)", input=None, ir=None, golden=None, dynamic=None, warmup=1, iters=1
        )
        _write_ab_json(args, results, graph, None, [], **kwargs)
        return json.loads((tmp_path / "ab.json").read_text())["backends"][column]["correctness"]

    both = {"Emmy": 10.0, "Eager PyTorch": 20.0}
    assert record(both, checked=True) == {"status": "pass", "reference": "eager", "tolerance": "scaled"}

    failed = record(both, checked=True, accuracy_error="CORRECTNESS FAIL: output o contains NaN")
    assert failed["status"] == "fail" and "NaN" in failed["error"]

    proof = {"status": "pass", "reference": "eager", "rtol": 1e-3, "atol": {"o": 1e-3}}
    assert record(both, checked=True, correctness=proof, accuracy_error=None) == proof, "a strict proof stands as written"

    assert record(both, checked=False) == {"status": "unchecked"}, "no eager reference is its own state, not a pass"
    # The check runs against the twin whether or not eager was timed: a bench of emmy and torch.compile alone is checked.
    assert record({"Emmy": 10.0, "torch.compile": 8.0}, checked=True) == {"status": "pass", "reference": "eager", "tolerance": "scaled"}

    # torch.compile carries its own verdict: checked against eager, or timed unchecked on a quantized twin.
    tc = {"Emmy": 10.0, "torch.compile": 8.0}
    assert record(tc, "torch.compile") == {"status": "pass", "reference": "eager", "tolerance": "scaled", "fullgraph": True}
    assert record(tc, "torch.compile", tc_checked=False) == {"status": "unchecked", "fullgraph": True}


def test_a_strict_run_with_no_torch_twin_says_its_values_are_not_checked(tmp_path):
    """The pick of a target PyTorch has no form of was held to its own output, which cannot fail, and the record said the
    strict check passed. It says that nothing checked the values, and for a target the pick cuts how to compare two forms."""
    import json
    from types import SimpleNamespace

    from emmy.commands.run import _unchecked, _write_ab_json
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    graph = Graph()
    graph.add_node(op=CudaOp(kernel_name="k", knobs=_classic_row()), inputs=[], output=Tensor("o", (4,)), node_id="n0")
    alone = _unchecked(graph)
    assert alone == "no PyTorch reference: values not checked"

    args = SimpleNamespace(json=str(tmp_path / "ab.json"), code=None, input=None, ir=None, golden=None, dynamic=None, warmup=1, iters=1)
    _write_ab_json(args, {"Emmy": 10.0}, graph, None, [], correctness={"status": "unchecked", "reason": alone}, strict_errors=[])
    written = json.loads((tmp_path / "ab.json").read_text())
    assert written["strict"] == {"status": "unchecked", "errors": []}
    assert written["backends"]["Emmy"]["correctness"] == {"status": "unchecked", "reason": alone}

    graph.add_node(op=CudaOp(kernel_name="l", knobs=_classic_row()), inputs=["n0"], output=Tensor("p", (4,)), node_id="n1")
    assert _unchecked(graph).startswith(alone) and '--ab "PLACE=fuse"' in _unchecked(graph)


def test_build_torch_fns_times_an_unchecked_twin_without_holding_it_to_eager(monkeypatch):
    """On a quantized twin Inductor's reordering legitimately lands codes apart from eager, so the column is
    timed unchecked, as Emmy's row is, instead of lost to the verdict."""
    import torch._dynamo

    from emmy.compiler.backend.cuda.compare import BackendFailure, _build_torch_fns

    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda _module, *, fullgraph, mode: lambda: torch.tensor([2.0]))

    checked = _build_torch_fns(lambda: torch.tensor([1.0]), (), {}, warmup=0, backends={"tcompile"})
    unchecked = _build_torch_fns(lambda: torch.tensor([1.0]), (), {}, warmup=0, backends={"tcompile"}, check=False)

    assert isinstance(checked["torch.compile"], BackendFailure)
    assert callable(unchecked["torch.compile"])


def test_a_twin_is_quantized_when_it_rounds_a_value_not_when_it_reads_one():
    """A twin that quantizes an activation is held to no elementwise verdict; one that only reads quantized weights
    (a weight-only format) computes in floats and stays checked."""
    from emmy.compiler.backend.correctness import quantized_twin
    from emmy.compiler.dtype import F8E4M3, F16
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp

    assert quantized_twin(None) is False
    reads = Graph()
    reads.add_node(InputOp(), [], Tensor("w_bits", (6, 8), F8E4M3), node_id="w_bits")
    reads.add_node(ElementwiseOp(op="from_f8e4m3"), ["w_bits"], Tensor("w", (6, 8), F16), node_id="w")
    assert quantized_twin(reads) is False
    rounds = Graph()
    rounds.add_node(InputOp(), [], Tensor("x", (4, 8), F16), node_id="x")
    rounds.add_node(ElementwiseOp(op="to_f8e4m3"), ["x"], Tensor("x_bits", (4, 8), F8E4M3), node_id="x_bits")
    assert quantized_twin(rounds) is True


def test_write_ab_json_records_a_forkless_kernel_row(tmp_path):
    """A forkless kernel's schedule space collapsed to its OFF anchors — no node choice — and
    its ``record_knobs`` is that row as-is: the one enumerated row a golden entry for it spells.
    The residual of a placement cut is one such kernel, and it must not sink the whole record.

    ``complete_kernel_row`` accepts the row rather than refusing it: ``TILE`` and ``REDUCE`` key off
    the tile's contraction and reduction sites, so a kernel with neither has nothing to choose and
    is complete without one. The policy stamp rides along exactly as it does on a kernel that DOES
    carry forks — ``schedule_row_key`` projects it out when the row is matched against a leaf, so it
    is recorded, not identity."""
    import json
    from types import SimpleNamespace

    from emmy.commands.run import _write_ab_json
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.pipeline.knob import schedule_row_key

    graph = Graph()
    forkless = CudaOp(kernel_name="k", knobs={"WORK": "", "RASTER": "", "UNROLL": 0})
    graph.add_node(op=forkless, inputs=[], output=Tensor("o", (4,)), node_id="n0")
    args = SimpleNamespace(
        json=str(tmp_path / "ab.json"), code="torch.zeros(4)", input=None, ir=None, golden=None, dynamic=None, warmup=1, iters=1
    )

    _write_ab_json(args, {}, graph, None, [])

    rec = json.loads((tmp_path / "ab.json").read_text())
    assert rec["greedy"]["kernels"][0]["record_knobs"] == {"WORK": "", "RASTER": "", "UNROLL": "0"}
    assert schedule_row_key(rec["greedy"]["kernels"][0]["record_knobs"]) == (("WORK", ""), ("RASTER", ""))


def test_kernel_stats_reuse_runtime_loader(monkeypatch):

    from emmy.commands.run import _collect_kernel_attrs
    from emmy.compiler.backend.cuda import program
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda import CudaOp

    graph = Graph()
    source = "emmy_wgmma_"
    graph.add_node(op=CudaOp(kernel_name="k", kernel_source=source), inputs=[], output=Tensor("out", (4,)), node_id="out")
    seen = []

    def attributes(name, spec):
        seen.append((name, spec.source))
        return {"num_regs": 128, "local_size_bytes": 0, "shared_size_bytes": 256}

    monkeypatch.setattr(program, "kernel_attributes", attributes)
    assert _collect_kernel_attrs(graph) == {"k": {"num_regs": 128, "local_size_bytes": 0, "shared_size_bytes": 256}}
    assert seen == [("k", source)]


def test_print_kernel_stats_greedy_bench_fail_row(capsys):
    """Degraded kernel table: ``bench=None`` + ``greedy_fail`` prints the greedy kernels
    with ``--`` timings, a ``bench_fail`` TOTAL, the failure reason as a ``!`` line, and the
    pinned rows still render — the exact view the golden workflow needs when the greedy pick
    hangs (previously the whole run aborted before any pinned row printed)."""

    from emmy.commands.run import _GoldenBench, _print_kernel_stats
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    def graph_with(knobs):
        g = Graph()
        g.add_node(op=CudaOp(kernel_name="k_pinned", knobs=knobs), inputs=[], output=Tensor("o", (4,)), node_id="n0")
        return g

    greedy = Graph()
    greedy.add_node(
        op=CudaOp(kernel_name="k_greedy", knobs=_classic_row(tile="mma_m16n8k16_f16_f32/f1x8")),
        inputs=[],
        output=Tensor("o", (4,)),
        node_id="n0",
    )
    pinned_bench = BenchmarkResult(min_ms=0.5, time_ms=0.5, per_launch=[], e2e_min_ms=None)
    ok_row = _GoldenBench(
        PinnedRow(name="ab TILE=mma_m16n8k16_f16_f32/f2x4", knobs={"TILE": "mma_m16n8k16_f16_f32/f2x4"}),
        graph_with({"TILE": "mma_m16n8k16_f16_f32/f2x4"}),
        pinned_bench,
        [],
    )
    _print_kernel_stats(greedy, None, golden_benches=[ok_row], greedy_fail="greedy bench failed: hung")
    outp = capsys.readouterr().out
    assert "bench_fail" in outp and "greedy bench failed: hung" in outp
    assert "k_greedy" in outp and "ab TILE=mma_m16n8k16_f16_f32/f2x4" in outp


def test_print_kernel_stats_uses_execution_symbolic_environment(capsys):
    from types import SimpleNamespace

    from emmy.commands.run import _print_kernel_stats
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.ir.expression import Var

    graph = Graph()
    graph.add_node(
        op=CudaOp(kernel_name="k_dynamic", grid=((Var("num_tokens"),), (1,), (1,))),
        inputs=[],
        output=Tensor("out", (1,)),
        node_id="out",
    )
    graph.outputs = ["out"]
    bench = BenchmarkResult(
        min_ms=0.5,
        time_ms=0.5,
        per_launch=[SimpleNamespace(idx=0, samples=[0.5], time_ms=0.5)],
        e2e_min_ms=None,
    )

    _print_kernel_stats(graph, bench, sym_env={"num_tokens": 32})

    assert "k_dynamic" in capsys.readouterr().out


def _iso_bench_fixtures():
    """One-kernel greedy graph + interleaved bench (500 µs) + isolated re-bench (400 µs)
    ``_GoldenBench`` — the ``greedy_iso`` display/json inputs."""
    from types import SimpleNamespace

    from emmy.commands.run import _GoldenBench
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.cuda.ir import CudaOp

    greedy = Graph()
    greedy.add_node(
        op=CudaOp(kernel_name="k_greedy", knobs=_classic_row(tile="mma_m16n8k16_f16_f32/f1x8")),
        inputs=[],
        output=Tensor("o", (4,)),
        node_id="n0",
    )
    bench = BenchmarkResult(min_ms=0.5, time_ms=0.5, per_launch=[SimpleNamespace(idx=0, samples=[0.5], time_ms=0.5)], e2e_min_ms=None)
    iso_bench = BenchmarkResult(min_ms=0.4, time_ms=0.4, per_launch=[SimpleNamespace(idx=0, samples=[0.4], time_ms=0.4)], e2e_min_ms=None)
    iso_sample = PinnedRow(name="greedy (isolated)", knobs={})
    return greedy, bench, _GoldenBench(iso_sample, greedy, iso_bench, [])


def test_print_kernel_stats_greedy_isolated_rows(capsys):
    """With ``greedy_iso`` present, each greedy kernel row gets a ``greedy (isolated)``
    twin with the emmy-only re-bench's per-launch timing (same graph — indexes align 1:1),
    the pinned-comparable baseline. A failed iso re-bench prints as a ``!`` note only —
    its rows would just duplicate the greedy geometry with ``--`` timings."""
    from emmy.commands.run import _GoldenBench, _print_kernel_stats

    greedy, bench, iso = _iso_bench_fixtures()
    _print_kernel_stats(greedy, bench, golden_benches=[], greedy_iso=iso)
    outp = capsys.readouterr().out
    assert "greedy (isolated)" in outp and "400.0" in outp and "500.0" in outp

    failed = _GoldenBench(iso.sample, greedy, None, ["bench_fail: hung"], "bench_fail")
    _print_kernel_stats(greedy, bench, golden_benches=[], greedy_iso=failed)
    outp = capsys.readouterr().out
    assert "! greedy (isolated): bench_fail: hung" in outp
    assert outp.count("greedy (isolated)") == 1  # the note, no `--` twin rows


def test_write_ab_json_greedy_isolated_block(tmp_path):
    """``greedy.isolated`` rides the ``--json`` record when pinned rows benched: the
    emmy-only re-bench of the greedy graph, shaped like a pinned row (``status`` /
    ``total_us`` / ``kernels`` / ``flags``) — the block pinned ``total_us`` compares
    against, where the greedy block's own number is interleaved with torch (~7% apart)."""
    import json
    from types import SimpleNamespace

    from emmy.commands.run import _write_ab_json

    greedy, bench, iso = _iso_bench_fixtures()
    args = SimpleNamespace(
        json=str(tmp_path / "ab.json"), code="torch.matmul(a, b)", input=None, ir=None, golden=None, dynamic=None, warmup=1, iters=1
    )
    results = {"Eager PyTorch": 100.0, "torch.compile": 50.0, "Emmy": 25.0}
    _write_ab_json(args, results, greedy, bench, [], greedy_iso=iso, greedy_reference_us=510.0)
    rec = json.loads((tmp_path / "ab.json").read_text())
    assert rec["backends"]["Eager PyTorch"] == {
        "latency_us": 100.0,
        "captured": True,
        "timing_semantics": "captured_whole_forward",
        "speedup_vs_eager": 1.0,
    }
    assert rec["backends"]["torch.compile"]["speedup_vs_eager"] == 2.0
    assert rec["backends"]["Emmy"]["speedup_vs_eager"] == 4.0
    assert rec["greedy"]["total_us"] == 500.0
    assert rec["greedy"]["reference_run_us"] == 510.0
    iso_rec = rec["greedy"]["isolated"]
    assert iso_rec["status"] == "ok" and iso_rec["total_us"] == 400.0 and iso_rec["e2e_us"] is None
    assert iso_rec["kernels"][0]["us"] == 400.0 and iso_rec["flags"] == []


def test_write_ab_json_uses_whole_program_time_for_multi_launch_pinned_row(tmp_path):
    import json
    from types import SimpleNamespace

    from emmy.commands.run import _GoldenBench, _write_ab_json

    greedy, bench, _iso = _iso_bench_fixtures()
    multi_bench = BenchmarkResult(
        min_ms=0.8,
        time_ms=0.9,
        per_launch=[
            SimpleNamespace(idx=0, samples=[0.3], time_ms=0.3),
            SimpleNamespace(idx=1, samples=[0.5], time_ms=0.5),
        ],
        num_launches=2,
        captured=True,
        e2e_min_ms=0.6,
    )
    sample = PinnedRow(name="ab TILE=f2x4", knobs={"TILE": "f2x4"})
    row = _GoldenBench(sample, greedy, multi_bench, [])
    args = SimpleNamespace(
        json=str(tmp_path / "ab.json"),
        code="torch.matmul(a, b)",
        input=None,
        ir=None,
        golden=None,
        dynamic=None,
        warmup=1,
        iters=1,
    )

    _write_ab_json(args, {"Emmy": 600.0}, greedy, bench, [row])

    pinned = json.loads((tmp_path / "ab.json").read_text())["pinned"][0]
    assert pinned["total_us"] == 600.0
    assert pinned["timing_semantics"] == "whole_program_e2e"
    assert pinned["captured"] is True
    assert pinned["num_launches"] == 2


def test_unreproducible_pin_flag_reads_a_cross_cta_split_structurally(monkeypatch):
    """A realized cross-CTA ``REDUCE`` split leaves no knob stamp, so the gate must not read one.

    ``030_cut`` mints brand-new pieces and ``knob.consume_kernel_row`` strips their
    schedule row, so no piece may carry the ``g<n>`` it came from — ``test_split_fresh_kernels``
    asserts exactly that. The receipt is the piece's sliced reduce axis, which knob stamps cannot
    show, so a ``g2a`` pin that DID realize used to be reported ``realized (off)`` and its row went
    unbenched. What the pieces still stamp is the rest of the row, and that stays gateable.
    """
    from emmy.compiler.pipeline import knob as knob_mod
    from emmy.compiler.pipeline.knob import Knob, KnobType
    from emmy.compiler.pipeline.search.pins import unreproducible_pin_flag

    knob_mod.registry()  # declare space.py's Knobs into the REAL registry — one constructed under the swap is lost with it

    monkeypatch.setattr(
        knob_mod,
        "_REGISTRY",
        {"REDUCE": Knob("REDUCE", KnobType.STR, off=""), "WORK": Knob("WORK", KnobType.STR, off="")},
    )

    # Wholly structural: the whole value is the cross-CTA stage, so there is nothing left to gate.
    assert unreproducible_pin_flag({"REDUCE": "g2a"}, [{"REDUCE": "", "WORK": "t16x8"}]) is None
    assert unreproducible_pin_flag({"REDUCE": "g4k"}, [{"REDUCE": "", "WORK": "t16x8"}]) is None
    # The remainder is still gated: ``coop`` is stamped by the piece that realizes it.
    assert unreproducible_pin_flag({"REDUCE": "g2k/coop"}, [{"REDUCE": "coop"}]) is None
    flag = unreproducible_pin_flag({"REDUCE": "g2k/coop"}, [{"REDUCE": ""}])
    assert flag is not None and "REDUCE=g2k/coop" in flag
    # A value with no cross-CTA stage is unaffected — the old behaviour stands.
    assert "unreproducible pin" in unreproducible_pin_flag({"REDUCE": "coop"}, [{"REDUCE": ""}])
    assert unreproducible_pin_flag({"REDUCE": "coop"}, [{"REDUCE": "coop"}]) is None


def test_run_on_the_cpu_target_benches_and_records_a_symbolic_kernel(run_cli, tmp_path, monkeypatch):
    """``--gpu-arch cpu`` compiles on the CPU backend, checks against eager torch and files each kernel's row
    under the host CPU's context, at the size the symbolic dim was bound to — 1 here, which torch would otherwise
    specialize away."""
    import json
    import shutil
    import sqlite3

    pytest.importorskip("llvmlite")
    if not (shutil.which("cc") or shutil.which("clang")):
        pytest.skip("needs a C linker")
    monkeypatch.setenv("EMMY_TUNE_DB", str(tmp_path / "tune.db"))
    code = "x = torch.randn(1, 64)\nw = torch.randn(32, 64)\nF.linear(x, w)"
    flags = ("--gpu-arch", "cpu", "--bench", "--warmup", "5", "--iters", "20", "--dynamic", "rows@x:0", "--json", str(tmp_path / "r.json"))
    rc, stdout, stderr = run_cli("run", *flags, "--code", code)
    assert rc == 0, stderr
    assert "Eager PyTorch" in stdout and "Emmy" in stdout
    record = json.loads((tmp_path / "r.json").read_text())
    assert record["sizes"] == {"rows": 1} and record["kernels"] and all(len(k["us"]) == 20 for k in record["kernels"])
    with sqlite3.connect(tmp_path / "tune.db") as db:
        rows = db.execute("SELECT c.backend, c.arch, p.bindings FROM perf p JOIN context c ON c.id = p.context").fetchall()
    assert rows and all(backend == "cpu" and arch and bindings == '{"rows":1}' for backend, arch, bindings in rows)


def test_run_checks_a_bf16_output_by_its_values(run_cli, tmp_path, monkeypatch):
    """A bf16 output comes back as its 16-bit codes; the accuracy check compares the values they stand for. Read as
    integers, ``x + x`` on ones is 16384 (the code of 2.0) against eager's 2.0."""
    import shutil

    pytest.importorskip("llvmlite")
    if not (shutil.which("cc") or shutil.which("clang")):
        pytest.skip("needs a C linker")
    monkeypatch.setenv("EMMY_TUNE_DB", str(tmp_path / "tune.db"))
    rc, _, stderr = run_cli("run", "--gpu-arch", "cpu", "--code", "x = torch.ones(8, 8, dtype=torch.bfloat16)\nx + x")
    assert rc == 0, stderr


@pytest.mark.usefixtures("room_for_workers")
def test_pinned_rows_compile_the_same_on_forked_workers(monkeypatch):
    """The rows of a pinned bench are compiled side by side on forked workers (``EMMY_WORKERS``): each row builds the
    kernel its own pins name, the same code as when one process compiles them one after another, and no pin is
    left in the environment."""
    from types import SimpleNamespace

    from emmy.commands.run import _ab_samples, _compile_pinned_rows, _cuda_knob_dicts
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.context import Context
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.pipeline.search.autotune import schedule_space
    from tests.compiler.passes.test_fp8_coop_run import _graph

    ctx = Context.from_target((7, 0))
    _, space = schedule_space(_graph(), ctx)
    picked = space[:: max(1, len(space) // 4)][:4]
    assert len({tuple(sorted(row.items())) for row in picked}) > 1
    samples = _ab_samples([",".join(f"{k}={v}" for k, v in row.items()) for row in picked])
    backend = SimpleNamespace(compile=lambda graph: CudaBackend().compile(graph, ctx=ctx))

    def compiled(workers):
        monkeypatch.setenv("EMMY_WORKERS", str(workers))
        before = dict(os.environ)
        graphs = _compile_pinned_rows(backend, _graph(), samples)
        assert dict(os.environ) == before
        return [
            (_cuda_knob_dicts(graph), [node.op.kernel_source for node in graph.nodes.values() if isinstance(node.op, CudaOp)])
            for graph in graphs
        ]

    serial, parallel = compiled(1), compiled(3)
    assert parallel == serial
    for row, (knobs, _) in zip(picked, parallel, strict=True):
        assert any(all(str(kernel.get(k)) == str(v) for k, v in row.items()) for kernel in knobs)


@pytest.mark.usefixtures("room_for_workers")
def test_a_pinned_row_that_does_not_compile_keeps_its_place_on_forked_workers(monkeypatch):
    """A row whose lowering raises on a worker comes back as the error's text, in its own position."""
    from types import SimpleNamespace

    from emmy.commands.run import _compile_pinned_rows
    from emmy.compiler.graph import Graph

    def compile(graph):
        if os.environ.get("EMMY_TILE") == "bad":
            raise ValueError("no such tile")
        return os.environ["EMMY_TILE"], os.environ["EMMY_WORKERS"]

    monkeypatch.setenv("EMMY_WORKERS", "2")
    samples = [PinnedRow(name=tile, knobs={"TILE": tile}) for tile in ("f2", "bad", "f4")]
    assert _compile_pinned_rows(SimpleNamespace(compile=compile), Graph(), samples) == [("f2", "1"), "no such tile", ("f4", "1")]
    assert "EMMY_TILE" not in os.environ
