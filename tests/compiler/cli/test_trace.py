from __future__ import annotations

import argparse
import json
from dataclasses import replace

import pytest

from emmy.commands.trace import handle_trace, register_trace_command, trace_inline_code
from emmy.compiler import provenance
from emmy.compiler.backend import torch_ref
from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.frontend.ir import Conv1dOp, LinearOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.tensor.ir import CastOp, ElementwiseOp, GatherOp
from emmy.compiler.pipeline.search.dataset import ShapeKey
from emmy.compiler.pipeline.search.features import stamps
from emmy.compiler.pipeline.search.golden import GoldenFile, append_trace_inventory, write_trace_inventories, write_trace_inventory
from emmy.compiler.pipeline.search.golden.repository import _file_gpu_name

# An inventory stamps the card its context is for, and reading a record back reconstructs that
# card from the ``emmy.gpu`` registry — where an unregistered card is a hard error, not a
# fallback. Probing the live device would make these tests depend on whichever GPU the runner
# happens to have, so pin a target context the way ``test_golden_file_replay`` does.
_TARGET_CTX = Context.from_target((8, 9))


def _coverage(document: GoldenFile) -> set[tuple]:
    """Each row as ``(twin, the kernel's sizes, the row's regime)`` — what the release audit checks a golden covers."""
    return {
        (row.name.split(".", 1)[0], tuple(sorted(document.kernel(row.kernel).bindings.items())), tuple(sorted(row.pins.items())))
        for row in document.rows
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    register_trace_command(parser.add_subparsers(dest="command"))
    return parser


def test_trace_parser_has_one_golden_output() -> None:
    args = _parser().parse_args(["trace", "some/model", "-o", "work.json"])
    assert args.output == "work.json"
    assert not hasattr(args, "golden_output")
    with pytest.raises(SystemExit):
        _parser().parse_args(["trace", "some/model", "--golden-output", "legacy.json"])


def test_trace_parser_shares_model_adapter_and_dynamic_inputs() -> None:
    args = _parser().parse_args(
        ["trace", "some/model", "--adapter", "causal-lm", "--layer", "2", "--dynamic", "seq_len@x:1", "--target", "sm_90"]
    )
    assert (args.input, args.layer, args.dynamic, args.target) == ("some/model", 2, ["seq_len@x:1"], "sm_90")


def test_trace_serving_twins_requires_a_model_input() -> None:
    args = _parser().parse_args(["trace", "--serving-twins", "-o", "work.json"])
    with pytest.raises(SystemExit) as exc:
        handle_trace(args)
    assert exc.value.code == 2


def test_trace_serving_twins_requires_serving_config() -> None:
    args = _parser().parse_args(["trace", "org/model", "--serving-twins"])
    with pytest.raises(SystemExit) as exc:
        handle_trace(args)
    assert exc.value.code == 2


def test_trace_serving_twins_writes_one_exact_inventory_with_explicit_provenance(monkeypatch, tmp_path) -> None:
    import emmy.serving.twins as twins

    graphs = {
        "pre1@b2": trace_inline_code("torch.relu(torch.randn(8))")["graph"],
        "expert512@b2": trace_inline_code("torch.neg(torch.randn(16))")["graph"],
    }
    captured = {}

    def fake_capture(model, **kwargs):
        captured.update(model=model, **kwargs)
        return graphs

    monkeypatch.setattr(twins, "capture_twin_graphs", fake_capture)
    output = tmp_path / "serving.json"
    config = tmp_path / "release.env"
    config.write_text(
        f"SERVE_MODEL=cloudriftai/model-exl3\nSERVE_REVISION=0123456789abcdef0123456789abcdef01234567\n"
        f"SERVE_GPU=NVIDIA-Test\nSERVE_GOLDEN_FILE={output}\nSERVE_DECODE_BUCKET=64\n"
        'SERVE_MAX_NUM_BATCHED_TOKENS=1088\nSERVE_PREFILL_BUCKET=512\nSERVE_WARM_SHAPES=":: :1024:1088:fm"\n'.replace(":: ", "::1088 ")
    )
    handle_trace(
        _parser().parse_args(
            [
                "trace",
                str(tmp_path / "local-checkpoint"),
                "--serving-twins",
                "--serving-config",
                str(config),
                "--model-provenance",
                "cloudriftai/model-exl3@0123456789abcdef0123456789abcdef01234567",
                "-o",
                str(output),
            ]
        )
    )

    document = GoldenFile.load(output)
    # The audit's graph set (``emmy eval golden``): the symbolic programs plus the config's static widths.
    assert captured == {
        "model": str(tmp_path / "local-checkpoint"),
        "decode_bucket": 0,
        "prefill_bucket": 0,
        "extra_widths": (1, 64, 512, 1024),
        "symbolic": True,
        "expert_slices": 1,
        "slot_width": 64,
        "verify_width": 0,
        "embed_gpu": None,
        "dtype": "float16",
    }
    assert document.model == "cloudriftai/model-exl3@0123456789abcdef0123456789abcdef01234567"
    assert {row.name.split(".", 1)[0] for row in document.rows} == {"pre1@b2", "expert512@b2"}
    assert all(torch_ref.is_runnable(document.reference_program(kernel)) for kernel in document.targets())
    # A static twin's kernel is specialized at its own width and carries a row in every lane the config reaches it.
    assert _coverage(document) == {
        ("pre1@b2", (("num_tokens", 1),), (("FAST_MATH", False),)),
        ("pre1@b2", (("num_tokens", 1),), (("FAST_MATH", True),)),
        ("expert512@b2", (("num_tokens", 512),), (("FAST_MATH", False),)),
    }


def test_trace_serving_twins_static_only_release_forwards_exact_scope(monkeypatch, tmp_path) -> None:
    import emmy.serving.twins as twins

    graphs = {"pre1@b2": trace_inline_code("torch.relu(torch.randn(8))")["graph"]}
    captured = {}

    def fake_capture(model, **kwargs):
        captured.update(model=model, **kwargs)
        return graphs

    monkeypatch.setattr(twins, "capture_twin_graphs", fake_capture)
    output = tmp_path / "static.json"
    config = tmp_path / "static.env"
    config.write_text(
        f"SERVE_MODEL=org/model\nSERVE_GPU=NVIDIA-Test\nSERVE_GOLDEN_FILE={output}\nSERVE_STATIC_ONLY=1\n"
        "SERVE_MAX_NUM_BATCHED_TOKENS=1\nSERVE_DECODE_BUCKET=1\nSERVE_PREFILL_CAPACITY=1\n"
        "SERVE_PREFILL_BUCKET=0\nSERVE_M1_TIER=1\nSERVE_CAPTURE_SIZES=[1]\n"
    )
    handle_trace(
        _parser().parse_args(
            [
                "trace",
                "org/model",
                "--serving-twins",
                "--serving-config",
                str(config),
                "-o",
                str(output),
            ]
        )
    )

    assert captured == {
        "model": "org/model",
        "decode_bucket": 1,
        "prefill_bucket": 0,
        "symbolic": False,
        "static_only": True,
        "expert_slices": 1,
        "slot_width": 1,
        "dtype": "float16",
        "verify_width": 0,
        "embed_gpu": None,
    }
    assert {(bindings, pins) for _twin, bindings, pins in _coverage(GoldenFile.load(output))} == {
        ((("num_tokens", 1),), (("FAST_MATH", False),))
    }


def test_trace_static_only_release_rejects_unsafe_config(tmp_path) -> None:
    config = tmp_path / "bad.env"
    config.write_text(
        "SERVE_MODEL=org/model\nSERVE_GPU=NVIDIA-Test\nSERVE_GOLDEN_FILE=golden.json\nSERVE_STATIC_ONLY=1\n"
        "SERVE_MAX_NUM_BATCHED_TOKENS=8\nSERVE_DECODE_BUCKET=1\n"
    )
    args = _parser().parse_args(["trace", "org/model", "--serving-twins", "--serving-config", str(config)])
    with pytest.raises(SystemExit) as exc:
        handle_trace(args)
    assert exc.value.code == 2


def test_trace_command_writes_only_a_golden_file(monkeypatch, tmp_path) -> None:
    import emmy.commands.compile as compile_command

    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    monkeypatch.setattr(compile_command, "load_or_trace", lambda _args, **_kwargs: (graph, "auto-name", (None, (), {})))
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "trace.json"
    handle_trace(_parser().parse_args(["trace", "some/model", "-o", str(output)]))
    document = GoldenFile.load(output)
    assert document.rows and all(document.program(kernel.traced).nodes for kernel in document.targets())
    assert sorted(path.name for path in tmp_path.iterdir()) == ["trace.json"]


def test_trace_quantize_spells_before_writing_inventory(monkeypatch, tmp_path) -> None:
    import emmy.commands.compile as compile_command
    import emmy.compiler.loader.quant as quant_loader

    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    bundle = (object(), (), {})
    seen = {}

    def load_or_trace(_args, *, architecture_only):
        seen["architecture_only"] = architecture_only
        return graph, "quantized", bundle

    def quantize_traced(got_graph, got_bundle, _args):
        seen["quantize"] = (got_graph, got_bundle)
        return str(tmp_path / "checkpoint")

    monkeypatch.setattr(compile_command, "load_or_trace", load_or_trace)
    monkeypatch.setattr(compile_command, "_quantize_traced", quantize_traced)
    monkeypatch.setattr(quant_loader, "checkpoint_quant_digest", lambda path: "0123456789abcdef")

    output = tmp_path / "trace.json"
    handle_trace(_parser().parse_args(["trace", "--code", "unused", "--quantize", "nvfp4", "--target", "sm_89", "-o", str(output)]))

    assert seen == {"architecture_only": False, "quantize": (graph, bundle)}
    assert GoldenFile.load(output).model_quant_digest == "0123456789abcdef"


def test_trace_accepts_debug_graph_json_as_input_but_emits_a_golden_file(monkeypatch, tmp_path) -> None:

    source_graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    source = tmp_path / "source.json"
    source.write_text(json.dumps(source_graph.to_dict()))
    output = tmp_path / "working.json"
    handle_trace(_parser().parse_args(["trace", str(source), "-o", str(output)]))
    assert GoldenFile.load(output).rows
    assert json.loads(source.read_text()) == source_graph.to_dict()


def test_trace_appends_a_program_another_golden_stores(tmp_path) -> None:
    # The wire a golden stores (`compile --golden PATH --program N --ir torch -o`) is a trace input, so one card's
    # program can be appended to another card's golden; nodes a list is that wire, nodes a mapping a debug dump.
    stored, relu = tmp_path / "stored.json", trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    write_trace_inventory(trace_inline_code("torch.softmax(torch.randn(4, 16), dim=-1)")["graph"], stored, ctx=_TARGET_CTX)
    program = tmp_path / "program.json"
    program.write_text(json.dumps(GoldenFile.load(stored).programs[0]))
    working = tmp_path / "working.json"
    write_trace_inventory(relu, working, ctx=_TARGET_CTX)
    append_trace_inventory(Graph.from_dict(json.loads(program.read_text())), working, ctx=_TARGET_CTX)
    assert GoldenFile.load(working).programs == [relu.to_wire(), GoldenFile.load(stored).programs[0]]


def test_trace_writes_deterministic_self_contained_programs(tmp_path) -> None:

    graph = trace_inline_code("torch.relu(torch.randn(16,32))")["graph"]
    original_wire = graph.to_wire()
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    write_trace_inventory(graph.copy(), first, model="org/model", ctx=_TARGET_CTX)
    write_trace_inventory(graph.copy(), second, model="org/model", ctx=_TARGET_CTX)
    first_doc, second_doc = GoldenFile.load(first), GoldenFile.load(second)
    assert first_doc == second_doc
    assert first_doc.programs == [original_wire]
    assert first_doc.programs and first_doc.kernels
    stored = {"loop_ir", "formed", "traced", "origins"}  # inputs only: nothing computed from the Loop IR
    assert all(set(kernel.to_wire()) == stored for kernel in first_doc.kernels)
    assert all(set(row.to_wire()) == {"name", "kernel", "pins"} for row in first_doc.rows)


def test_trace_inventory_replays_depthwise_conv1d_program(tmp_path) -> None:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (1, 8, 16), "f16"), node_id="x")
    graph.add_node(InputOp(), [], Tensor("weight", (8, 1, 4), "f16"), node_id="weight")
    graph.add_node(
        Conv1dOp(stride=1, padding=3, dilation=1, groups=8),
        ["x", "weight"],
        Tensor("conv", (1, 8, 19), "f16"),
        node_id="conv",
    )
    graph.inputs, graph.outputs = ["x", "weight"], ["conv"]

    path = tmp_path / "conv1d.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)

    assert document.rows
    expected = Conv1dOp(stride=1, padding=3, dilation=1, groups=8)
    assert all(
        kernel.origins == ("conv",) and document.program(kernel.traced).nodes["conv"].op == expected for kernel in document.targets()
    )


def test_trace_keeps_materialized_storage_outputs_and_quant_digest(tmp_path) -> None:

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 32), "f16"), node_id="x")
    bits = graph.add_node(ElementwiseOp("to_f8e4m3"), ["x"], Tensor("x_bits", (4, 32), "f8e4m3"), node_id="x_bits")
    graph.nodes[bits].hints.set("trace.materialize", True)
    graph.add_node(ElementwiseOp("from_f8e4m3"), [bits], Tensor("out", (4, 32), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    path = tmp_path / "working.json"
    result = write_trace_inventory(
        graph,
        path,
        ctx=_TARGET_CTX,
        model_quant_digest="0123456789abcdef",
    )
    document = GoldenFile.load(path)

    assert result.target_count == 1
    assert document.model_quant_digest == "0123456789abcdef"
    assert "x_bits" in document.programs[0]["outputs"]
    assert document.targets()[0].origins == ("out", "x_bits")


def test_trace_target_resolves_in_original_multi_op_fusion_context(tmp_path) -> None:

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (16, 64), "f16"), node_id="x")
    graph.add_node(InputOp(), [], Tensor("w1", (32, 64), "f16"), node_id="w1")
    graph.add_node(InputOp(), [], Tensor("w2", (32, 64), "f16"), node_id="w2")
    graph.add_node(LinearOp(), ["x", "w1"], Tensor("gate", (16, 32), "f16"), node_id="gate")
    graph.add_node(LinearOp(), ["x", "w2"], Tensor("up", (16, 32), "f16"), node_id="up")
    graph.add_node(ElementwiseOp("multiply"), ["gate", "up"], Tensor("out", (16, 32), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["x", "w1", "w2"], ["out"]

    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.targets()

    assert len(document.programs) == 1
    assert set(kernel.origins) == {"gate", "up", "out"}
    assert ShapeKey.from_s_features(stamps(kernel.op())).reduce_max == 64


def test_trace_inventory_keeps_fused_sdpa_as_one_frontend_target(tmp_path) -> None:
    """Recognized score reuse admits the whole SDPA frontend target.

    Placement separately exposes fused and shared-score materialization siblings; the source
    inventory remains one frontend program so either structural form can be tuned in context.
    """

    graph = trace_inline_code(
        "F.scaled_dot_product_attention(torch.randn(1,2,8,16), torch.randn(1,2,8,16), torch.randn(1,2,8,16), is_causal=True)"
    )["graph"]
    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.kernels
    (row,) = document.rows
    assert kernel.origins == ("scaled_dot_product_attention",)
    assert row.name == kernel.name


def test_trace_serializes_gather_target_with_a_torch_reference_mapping(tmp_path) -> None:

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    graph.add_node(InputOp(), [], Tensor("index", (4, 8), "i64"), node_id="index")
    graph.add_node(GatherOp(axis=1), ["x", "index"], Tensor("gather", (4, 8)), node_id="gather")
    graph.inputs, graph.outputs = ["x", "index"], ["gather"]
    assert torch_ref.is_runnable(graph) is True

    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.targets()
    assert kernel.origins == ("gather",)
    assert document.program(kernel.traced).nodes["gather"].op == GatherOp(axis=1)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, inventory-by-text): write_trace_inventory stores kernels by exact text, so two "
        "occurrences of one key are stored twice; main stores one"
    ),
)
def test_trace_inventory_stores_identical_kernels_once(tmp_path) -> None:
    """Two occurrences of one kernel are one kernel: the same identity, so the same rows decide both. Each writes
    in place over a buffer of zeros, which keeps the two apart: side by side, or one feeding the other through a
    plain buffer, they would fuse into one."""
    write = "torch.zeros(16).index_copy(0, torch.arange(16), torch.relu({}))"
    graph = trace_inline_code(f"torch.relu({write.format(write.format('torch.randn(16)'))})")["graph"]

    path = tmp_path / "working.json"
    result = write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)

    # The rectified write, once, and the rectifier that reads the second.
    assert result.target_count == 2
    assert len(document.kernels) == len(document.rows) == 2
    assert sorted(kernel.origins for kernel in document.kernels) in (
        [("index_copy", "relu"), ("relu_2",)],
        [("index_copy_1", "relu_1"), ("relu_2",)],
    )


def test_trace_inventory_embeds_loop_ir_when_frontend_provenance_is_missing(monkeypatch, tmp_path) -> None:

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (16,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (16,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    monkeypatch.setattr(provenance, "seed", lambda _graph: None)

    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.kernels

    assert set(document.to_wire()) == {"compute_cap", "programs", "kernels", "rows"}
    assert kernel.origins == ()
    assert isinstance(Graph.from_wire(kernel.loop_ir).nodes["y"].op, LoopOp)
    assert stamps(kernel.op())["S_pw_maximum"] == 1.0


def test_trace_inventory_stamps_the_card_its_context_is_for(tmp_path) -> None:
    """The pinned contexts above leave ``gpu_name`` out, so one test names a registered card
    and checks the stamp deterministically, instead of it depending on the runner's device."""

    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=Context.from_target((8, 9), gpu_name="NVIDIA GeForce RTX 4090"))

    assert GoldenFile.load(path).gpu_name == "NVIDIA GeForce RTX 4090"


def test_trace_inventory_stores_the_kernel_and_its_traced_ops(tmp_path) -> None:

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (16,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (16,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]

    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.kernels
    (row,) = document.rows

    assert kernel.origins == ("y",)
    assert row.pins == {"FAST_MATH": True} and row.kernel == kernel.ref
    # The stored kernel stays the identity; its traced ops give the PyTorch slice it is compared against.
    reference = document.reference_program(kernel)
    assert torch_ref.is_runnable(reference)
    assert reference.outputs == kernel.program({}).outputs == ["y"]


def test_the_executable_program_binds_a_weight_beside_the_twin(tmp_path) -> None:
    """A stored body reads a checkpoint weight as a plain input; the program a compile or a bench starts from binds
    it the way the twin's lowering does — the same source tensor, through the same transpose — so a correctness check
    compares the kernel against its own weights, not random ones."""
    from emmy.compiler.ir.base import ConstantOp

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 16), "f16"), node_id="x")
    graph.add_node(ConstantOp(name="w", source_path="proj.weight"), [], Tensor("w", (8, 16), "f16"), node_id="w")
    graph.add_node(LinearOp(), ["x", "w"], Tensor("linear", (4, 8), "f16"), node_id="linear")
    graph.inputs, graph.outputs = ["x"], ["linear"]
    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.kernels

    body = kernel.program({})
    weights = [name for name in body.inputs if name != "x"]
    assert len(weights) == 1, "the standalone body reads the weight as an input"
    executable = document.executable(kernel, {})
    assert executable.inputs == ["x"]
    op = executable.nodes[weights[0]].op
    assert isinstance(op, ConstantOp) and {*dict(op.source_parts or ()), op.source_path} & {"proj.weight"}
    assert document.reference_program(kernel).nodes["w"].op.source_path == "proj.weight"


def test_a_kernel_reading_a_value_computed_from_constants_has_a_twin_that_binds_it(tmp_path) -> None:
    """A trace that transposes a weight (an lm_head's ``hidden @ weight.T``) leaves the kernel reading the transposed
    weight, a value the program computes from a constant. It is a constant to the twin, which folds it into one: the
    kernel has a PyTorch reference, and the program a bench starts from binds that input to the folded weight, the
    checkpoint's source tensor, not random data."""
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.ir.frontend.ir import MatmulOp, TransposeOp

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 16), "f16"), node_id="x")
    graph.add_node(ConstantOp(name="w", source_path="head.weight"), [], Tensor("w", (8, 16), "f16"), node_id="w")
    graph.add_node(TransposeOp(axes=(0, 1)), ["w"], Tensor("transpose", (16, 8), "f16"), node_id="transpose")
    graph.add_node(MatmulOp(), ["x", "transpose"], Tensor("mm", (4, 8), "f16"), node_id="mm")
    graph.inputs, graph.outputs = ["x"], ["mm"]
    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = GoldenFile.load(path)
    (kernel,) = document.targets()
    assert "transpose" in kernel.program({}).inputs, "the stored body reads the transposed weight as an input"

    reference = document.reference_program(kernel)
    assert reference is not None and torch_ref.is_runnable(reference)
    executable = document.executable(kernel, {})
    assert executable.inputs == ["x"]
    op = executable.nodes["transpose"].op
    assert isinstance(op, ConstantOp) and {*dict(op.source_parts or ()), op.source_path} & {"head.weight"}


def test_a_stored_kernel_holding_part_of_an_op_has_no_pytorch_reference(monkeypatch, tmp_path) -> None:

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (16,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (16,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    path = tmp_path / "working.json"
    monkeypatch.setattr(provenance, "coverage", lambda prov, _totals: {origin: (1, 2, False) for origin in prov})
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)

    document = GoldenFile.load(path)
    (kernel,) = document.kernels

    assert kernel.origins == (), "a kernel holding part of an op keeps no traced ops"
    assert document.reference_program(kernel) is None


def test_exact_loop_targets_disambiguate_same_body_at_distinct_cast_boundaries(tmp_path) -> None:

    graph = Graph()
    outputs = []
    for suffix in ("a", "b"):
        graph.add_node(InputOp(), [], Tensor(f"left_{suffix}", (16,), "i32"), node_id=f"left_{suffix}")
        graph.add_node(InputOp(), [], Tensor(f"right_{suffix}", (16,), "i32"), node_id=f"right_{suffix}")
        graph.add_node(
            ElementwiseOp("subtract"),
            [f"left_{suffix}", f"right_{suffix}"],
            Tensor(f"centered_{suffix}", (16,), "i32"),
            node_id=f"centered_{suffix}",
        )
        graph.add_node(CastOp(dtype="f16"), [f"centered_{suffix}"], Tensor(f"values_{suffix}", (16,), "f16"), node_id=f"values_{suffix}")
        graph.add_node(InputOp(), [], Tensor(f"scale_{suffix}", (16,), "f16"), node_id=f"scale_{suffix}")
        graph.add_node(
            ElementwiseOp("multiply"),
            [f"values_{suffix}", f"scale_{suffix}"],
            Tensor(f"scaled_{suffix}", (16,), "f16"),
            node_id=f"scaled_{suffix}",
        )
        graph.inputs.extend((f"left_{suffix}", f"right_{suffix}", f"scale_{suffix}"))
        outputs.append(f"scaled_{suffix}")
    graph.outputs = outputs

    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    names = [row.name for row in GoldenFile.load(path).rows]
    assert len(names) == len(set(names))


def test_combined_trace_inventory_deduplicates_identical_loop_targets(tmp_path) -> None:

    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    path = tmp_path / "combined.json"
    result = write_trace_inventories({"pre1": graph, "pre8": graph.copy()}, path, model="org/model@revision", ctx=_TARGET_CTX)
    document = GoldenFile.load(path)

    assert result.target_count == 1
    assert len(document.kernels) == len(document.rows) == 1
    assert document.rows[0].name.startswith("pre1.")
    assert document.model == "org/model@revision"


def test_a_golden_file_spells_a_node_a_statement_and_a_row_field_per_line(tmp_path) -> None:
    """A diff of a golden lands on what changed: every graph node, body statement and row field is a line of its own,
    and the card's name is the first line alone, which a card-scoped reader parses without the body."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x0", (512, 512), "f16"), node_id="x0")
    graph.add_node(InputOp(), [], Tensor("x1", (512, 512), "f16"), node_id="x1")
    graph.add_node(LinearOp(has_bias=True), ["x0", "x1"], Tensor("linear", (512, 512), "f16"), node_id="linear")
    graph.inputs, graph.outputs = ["x0", "x1"], ["linear"]

    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    document = replace(GoldenFile.load(path), gpu_name="NVIDIA GeForce RTX 5090")
    document.dump(path, overwrite=True)
    lines = [line.strip().removesuffix(",") for line in path.read_text().splitlines()]
    wire = document.to_wire()

    nodes = wire["programs"][0]["nodes"] + wire["kernels"][0]["loop_ir"]["nodes"]
    for node in nodes:
        if "body" not in node.get("attrs", {}):
            assert json.dumps(node, separators=(",", ":")) in lines
    [body] = [node["attrs"]["body"] for node in nodes if "body" in node.get("attrs", {})]
    assert all(json.dumps(statement) in lines for statement in body.split("\n"))
    row = wire["rows"][0]
    for key, value in row.items():
        field = f"{json.dumps(key)}:{json.dumps(value, separators=(',', ':'))}"
        assert any(line.lstrip("{") in (field, field + "}") for line in lines), field
    assert GoldenFile.load(path) == document
    assert _file_gpu_name(path) == "NVIDIA GeForce RTX 5090"


def test_trace_refuses_to_replace_an_existing_golden(tmp_path) -> None:
    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    path = tmp_path / "working.json"
    write_trace_inventory(graph, path, ctx=_TARGET_CTX)
    with pytest.raises(FileExistsError, match="refusing to replace"):
        write_trace_inventory(graph, path, ctx=_TARGET_CTX)


def test_append_collects_separately_traced_paths_into_one_inventory(tmp_path) -> None:

    relu = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    sigmoid = trace_inline_code("torch.sigmoid(torch.randn(16))")["graph"]
    path = tmp_path / "working.json"

    write_trace_inventory(relu, path, model="org/model@revision", ctx=_TARGET_CTX)
    result = append_trace_inventory(sigmoid, path, ctx=_TARGET_CTX)

    document = GoldenFile.load(path)
    assert result.target_count == 1
    assert len(document.programs) == len(document.rows) == 2
    # A later path keeps the provenance the inventory was opened with.
    assert document.model == "org/model@revision"
    # Each target still resolves against the program it was traced in.
    assert {kernel.traced for kernel in document.targets()} == {0, 1}


def test_append_keeps_a_kernel_already_covered_once(tmp_path) -> None:

    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    path = tmp_path / "working.json"

    write_trace_inventory(graph.copy(), path, ctx=_TARGET_CTX)
    result = append_trace_inventory(graph.copy(), path, ctx=_TARGET_CTX)

    document = GoldenFile.load(path)
    assert result.target_count == 0
    assert len(document.kernels) == len(document.rows) == 1


def test_append_rejects_an_inventory_traced_for_another_card(tmp_path) -> None:
    graph = trace_inline_code("torch.relu(torch.randn(8))")["graph"]
    path = tmp_path / "working.json"
    write_trace_inventory(graph.copy(), path, ctx=_TARGET_CTX)
    with pytest.raises(ValueError, match="compute capability"):
        append_trace_inventory(graph.copy(), path, ctx=Context.from_target((7, 0)))
