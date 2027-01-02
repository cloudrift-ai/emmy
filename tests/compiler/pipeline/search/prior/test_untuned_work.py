"""An untuned compile must leave kernels that end. A decoder block fuses into one kernel that recomputes a layer's work for
every output element, 1e13 statements and more; only its cuts bring that down. Where no golden records the kernel, the
placement prior alone decides them, and the reproduction gate says nothing about it. Each node here takes every kernel-set
decision of one program by the shipped prior, with no measurement in scope and no card, and holds the work of what is left
to one bound: three Gated DeltaNet layers, and two small models' plain blocks as a cold start compiles them. They run in
the nightly refresh, minutes of CPU for a Gated DeltaNet layer.

A red node is no known miss and the bound does not move: refit the priors (README, "Fit the priors"), or find the cut
that is missing."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.pipeline import Run
from emmy.compiler.pipeline.search.features import stamps
from emmy.compiler.pipeline.search.golden import GoldenFile
from emmy.compiler.pipeline.search.pins import pinned_knobs, unpinned_decisions
from emmy.compiler.pipeline.search.policy.greedy import greedy_decide
from emmy.compiler.trace.torch import trace_module

_ROOT = Path(__file__).parents[5]
_SERVING = _ROOT / "tests/serving/goldens/serving_sm120.golden.json"
_INT4 = _ROOT / "recipes/Qwen3.8-27B-AWQ-INT4/golden/rtx4090_sm89.json"

#: The statements a kernel may run for one cell of its grid. The most of any kernel the hardware goldens have a time of
#: is 3.6e8, which takes 1.3 ms.
CELL_TRIPS = 1e10

#: The sizes of TinyLlama 1.1B and Qwen3 0.6B. One layer holds random weights, so nothing is downloaded.
_SMALL = {"num_hidden_layers": 1, "vocab_size": 64, "pad_token_id": None, "bos_token_id": None, "eos_token_id": None}
_BLOCKS = {
    "tinyllama": (
        LlamaForCausalLM,
        LlamaConfig(hidden_size=2048, intermediate_size=5632, num_attention_heads=32, num_key_value_heads=4, rms_norm_eps=1e-5, **_SMALL),
    ),
    "qwen3": (
        Qwen3ForCausalLM,
        Qwen3Config(
            hidden_size=1024,
            intermediate_size=3072,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            rms_norm_eps=1e-6,
            **_SMALL,
        ),
    ),
}


def _busiest(program: Graph, card: tuple[tuple[int, int], str], fast_math: bool, passes: list[str]) -> tuple[float, str]:
    """The most statements a cell any kernel of ``program`` runs after ``passes``, and the node it stands at. The shipped
    placement prior takes every kernel-set decision."""
    capability, name = card
    with pinned_knobs({"FAST_MATH": fast_math}), unpinned_decisions():
        ctx = Context.from_target(capability, gpu_name=name)
        graph, _trace = Run(pipeline=Pipeline.build(passes), ctx=ctx).resolve(program, greedy_decide(prior=None))
    kernels = [(name, node.op) for name, node in graph.nodes.items() if isinstance(node.op, TileOp)]
    return max((stamps(op)["S_ext_trips"] / math.prod(a.hint_extent for a in op.place.free), name) for name, op in kernels)


@pytest.mark.goldens
@pytest.mark.parametrize(("path", "program", "fast_math"), [(_INT4, 0, False), (_SERVING, 36, True), (_SERVING, 38, True)])
def test_an_untuned_gated_deltanet_layer_leaves_kernels_that_end(path: Path, program: int, fast_math: bool) -> None:
    document = GoldenFile.load(path)
    card = (tuple(document.compute_cap), document.gpu_name)
    whole, _node = _busiest(document.program(program), card, fast_math, [*LOOP_PASSES, "tile/lift"])
    assert whole > CELL_TRIPS, "the program needs no cut, so this node holds nothing: name the layer's program again"
    work, node = _busiest(document.program(program), card, fast_math, [*LOOP_PASSES, "tile/lift", "tile/cut"])
    assert work <= CELL_TRIPS, f"{node} runs {work:.1e} statements for one cell of its grid, {whole:.1e} with nothing cut"


@pytest.mark.goldens
@pytest.mark.parametrize("card", [((9, 0), "NVIDIA H100 80GB"), ((12, 0), "NVIDIA GeForce RTX 5090")], ids=["sm_90", "sm_120"])
@pytest.mark.parametrize("tokens", [1, 32, 512])
@pytest.mark.parametrize("model", sorted(_BLOCKS))
def test_a_cold_start_of_a_plain_block_leaves_kernels_that_end(model: str, tokens: int, card: tuple) -> None:
    build, config = _BLOCKS[model]
    block = build(config).float().model.layers[0].eval()
    head = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    positions = (torch.randn(1, 1, tokens, head), torch.randn(1, 1, tokens, head))
    program = trace_module(block, (torch.randn(1, tokens, config.hidden_size),), kwargs={"position_embeddings": positions})
    work, node = _busiest(program, card, True, [*LOOP_PASSES, "tile/lift", "tile/cut"])
    assert work <= CELL_TRIPS, f"{node} runs {work:.1e} statements for one cell of its grid"
