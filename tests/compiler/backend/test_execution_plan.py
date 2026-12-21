"""Execution-plan projection + JSON round-trip (``backend/plan.py``) — CPU-only.

The plan is the runtime projection of a lowered ``Graph[CudaOp]``; these tests pin
(1) the projection (buffers/constants/launches/kernels/weights/symbols pulled off a
hand-built graph), (2) the JSON round-trip through the pack expression grammar —
including the composite ceil-div grid factors that the Graph-JSON path can't
round-trip — and (3) the pack-side weight load-op vocabulary matching the binder.
"""

import dataclasses
import json

import numpy as np
import pytest

from emmy.compiler.backend.plan import (
    PLAN_FORMAT_CPU,
    PLAN_FORMAT_GENERATED,
    PLAN_FORMAT_PAGED,
    KernelSpec,
    WeightSpec,
    _encode_load_ops,
    apply_weight_loads,
    merge_kernels,
    plan_from_dict,
    plan_from_graph,
    plan_to_dict,
)
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.cuda import CudaOp, TmaDescMeta
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.frontend.ir import ReshapeOp, TransposeOp
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.loader.binder import apply_load_ops


def _sample_graph() -> Graph:
    """One symbolic-seq CudaOp launch over an input, a weight (with a load chain), a static
    scalar, and a runtime (context_value) constant — every plan field populated."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", ("seq_len", 64)), node_id="x")
    g.add_node(op=ConstantOp(name="eps", value=1e-6), inputs=[], output=Tensor("eps", (1,)), node_id="eps")
    g.add_node(
        op=ConstantOp(name="w", source_path="model.w", load_ops=(TransposeOp(axes=(1, 0)),), source_shape=(64, 64)),
        inputs=[],
        output=Tensor("w", (64, 64)),
        node_id="w",
    )
    g.add_node(op=ConstantOp(name="div", context_value=Var("seq_len")), inputs=[], output=Tensor("div", (1,)), node_id="div")
    ceil_div = BinaryExpression("//", BinaryExpression("+", Var("seq_len"), Literal(15, "int")), Literal(16, "int"))
    g.add_node(
        op=CudaOp(
            kernel_source="__global__ void k_test() {}",
            kernel_name="k_test",
            arg_order=("x", "w", "eps", "div", "y"),
            grid=((ceil_div,), ("seq_len", 2), (1,)),
            block=((128,), (1,), (1,)),
            smem_bytes=1024,
            zero_outputs=("y",),
            tma_descriptors=(TmaDescMeta(name="x_desc", src_buf="x", box_extents=(64, 32), swizzle="B128"),),
            runtime_args=("seq_len",),
        ),
        inputs=["x", "w", "eps", "div"],
        output=Tensor("y", ("seq_len", 64)),
        node_id="y",
    )
    g.inputs = ["x"]
    g.outputs = ["y"]
    return g


def test_plan_projection():
    plan = plan_from_graph(_sample_graph())
    assert plan.backend == "cuda"
    assert plan.inputs == ["x"] and plan.outputs == ["y"]
    roles = {b.name: b.role for b in plan.buffers}
    assert roles == {"x": "input", "eps": "constant", "w": "constant", "div": "constant", "y": "output"}
    assert plan.constants == {"eps": 1e-6}
    assert plan.runtime_constants == {"div": Var("seq_len")}
    assert plan.weights == {"w": WeightSpec(source_path="model.w", load_ops=(("transpose", (1, 0)),), graph_dtype="f32")}
    assert set(plan.kernels) == {"k_test"}
    assert plan.kernels["k_test"].source.startswith("__global__")
    assert plan.symbolic_bindings == {"seq_len": ("x", 0)}
    (launch,) = plan.launches
    assert launch.kernel_name == "k_test" and launch.runtime_args == ("seq_len",)


def test_plan_json_round_trip():
    plan = plan_from_graph(_sample_graph())
    wire = json.loads(json.dumps(plan_to_dict(plan)))
    assert plan_from_dict(wire) == plan


def test_a_buffer_stored_over_another_rides_the_plan():
    """An output written in place (``Tensor.alias``) is declared on its buffer and survives the JSON."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (8, 4)), node_id="x")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("idx", (3,), "i64"), node_id="idx")
    g.add_node(
        op=CudaOp(kernel_source="__global__ void k_scatter() {}", kernel_name="k_scatter", arg_order=("idx", "y")),
        inputs=["idx", "x"],
        output=Tensor("y", (8, 4), alias="x"),
        node_id="y",
    )
    g.inputs, g.outputs = ["x", "idx"], ["y"]
    plan = plan_from_graph(g)
    assert {b.name: b.alias for b in plan.buffers} == {"x": None, "idx": None, "y": "x"}
    again = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))))
    assert [dataclasses.asdict(b) for b in again.buffers] == [dataclasses.asdict(b) for b in plan.buffers]
    assert all("alias" not in b for b in plan_to_dict(plan)["buffers"] if b["name"] != "y")


def test_a_scatter_into_a_value_folded_to_a_constant_stores_over_a_copy():
    """At fixed sizes a value built from literals alone folds to a constant, which the host uploads once and reads
    back unchanged. A scatter into it stores over a copy, so the runtime builds the plan, and what it computes is
    torch's."""
    import torch

    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.context import Context
    from emmy.compiler.trace.torch import trace_module

    class Scatter(torch.nn.Module):
        def forward(self, at, rows):
            return (torch.zeros(5, dtype=torch.int64) + 7).index_copy(0, at, rows)

    at, rows = torch.tensor([3, 0]), torch.tensor([-1, -2])
    graph = trace_module(Scatter(), (at, rows))
    plan = plan_from_graph(CudaBackend().compile(graph.copy(), ctx=Context.from_target((12, 0))))
    roles = {b.name: b.role for b in plan.buffers}
    assert [roles[b.alias] for b in plan.buffers if b.alias] == ["scratch"]
    emmy_runtime.Program(json.dumps(plan_to_dict(plan)))
    backend = LoopBackend()
    result, _ = backend.run(backend.compile(graph), input_data={"at": at.numpy(), "rows": rows.numpy()})
    np.testing.assert_array_equal(result.outputs[graph.outputs[0]], Scatter()(at, rows).numpy())


def test_plan_json_spells_a_non_finite_constant_as_a_string():
    """JSON has no number for infinity; the runtime reads ``"-inf"`` where Python would write ``-Infinity``."""
    plan = dataclasses.replace(plan_from_graph(_sample_graph()), constants={"fill": float("-inf")})
    wire = json.loads(json.dumps(plan_to_dict(plan), allow_nan=False))
    assert wire["constants"] == {"fill": "-inf"}
    assert plan_from_dict(wire) == plan


def test_cpu_plan_round_trips_with_its_thread_split_in_place_of_the_cuda_grid():
    cuda = plan_from_graph(_sample_graph())
    split = {"mode": "reduce", "extent": 64, "partial_floats": 32, "parallel": True}
    launches = [dataclasses.replace(lc, grid=(), block=(), smem_bytes=0, tma_descriptors=(), cpu=split) for lc in cuda.launches]
    plan = dataclasses.replace(cuda, backend="cpu", launches=launches)
    wire = json.loads(json.dumps(plan_to_dict(plan)))
    assert wire["format"] == PLAN_FORMAT_CPU
    assert all(lc["cpu"] == split and "cuda" not in lc for lc in wire["launches"])
    assert plan_from_dict(wire) == plan


def test_only_a_kernel_that_waits_on_its_predecessor_launches_dependent():
    """A programmatic dependent launch may start a kernel before the grid ahead of it finished, so
    only a kernel that waits on that grid is marked (the lowering marks every kernel it writes), and a plan
    stored before the mark existed reads unmarked: its kernels launch serialized."""
    graph = _sample_graph()
    assert plan_from_graph(graph).kernels["k_test"].dependent_launch is False
    node = graph.nodes["y"]
    node.op = dataclasses.replace(node.op, dependent_launch=True)
    plan = plan_from_graph(graph)
    assert plan.kernels["k_test"].dependent_launch is True
    wire = json.loads(json.dumps(plan_to_dict(plan)))
    assert plan_from_dict(wire).kernels["k_test"].dependent_launch is True
    del wire["kernels"]["k_test"]["dependent_launch"]
    assert plan_from_dict(wire).kernels["k_test"].dependent_launch is False


def test_a_plan_without_the_dtype_field_keeps_the_stored_dtype_read():
    """A pack baked before ``WeightSpec.graph_dtype`` existed must keep loading.

    The field tells a plan-keyed loader when a constant wants RAW fp8 bits rather than decoded
    values. Absent, the spec reads ``None`` and the loader keeps its historical stored-dtype
    behaviour — the old pack binds exactly as it did, rather than the field's absence being read
    as some third thing.
    """
    wire = json.loads(json.dumps(plan_to_dict(plan_from_graph(_sample_graph()))))
    for spec in wire["weights"].values():
        spec.pop("dtype", None)
    plan = plan_from_dict(wire)
    assert plan.weights, "the sample graph binds at least one weight"
    assert all(w.graph_dtype is None for w in plan.weights.values())


def test_a_plan_records_the_graph_dtype_of_every_weight_it_binds():
    """Plan construction writes the CONSUMING node's dtype, so the plan describes its own binding
    without needing the graph back. This is what lets the serving trunk bind an f8-stored constant
    as raw bits when the graph's own cone owns the decode."""
    graph = _sample_graph()
    plan = plan_from_graph(graph)
    for nid, w in plan.weights.items():
        assert w.graph_dtype == graph.nodes[nid].output.dtype.name


def test_plan_round_trip_preserves_binary_key():
    plan = plan_from_graph(_sample_graph())
    spec = plan.kernels["k_test"]
    spec.source = None
    spec.binary_key = "deadbeef" * 5
    restored = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))))
    assert restored.kernels["k_test"].binary_key == spec.binary_key
    assert restored.kernels["k_test"].source is None
    assert restored == plan


def test_plan_format_version_gate():
    d = plan_to_dict(plan_from_graph(_sample_graph()))
    # past every format the runtime speaks
    d["format"] = max(PLAN_FORMAT_GENERATED, PLAN_FORMAT_PAGED, PLAN_FORMAT_CPU) + 1
    with pytest.raises(ValueError, match="format"):
        plan_from_dict(d)


def test_grid_expression_survives_round_trip():
    plan = plan_from_graph(_sample_graph())
    restored = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))))
    (launch,) = restored.launches
    # The composite ceil-div factor must come back as a real Expression (evaluable), not a string.
    (factor,) = launch.grid[0]
    assert factor.eval({"seq_len": 33}) == 3
    assert launch.grid[1] == ("seq_len", 2)


@pytest.mark.parametrize(
    "load_ops",
    [
        (TransposeOp(axes=(1, 0)),),
        (TransposeOp(axes=(0, 2)),),  # 2-tuple = swap, aten.transpose semantics
        (TransposeOp(axes=(2, 0, 1)),),
        (ReshapeOp(shape=(6, -1)),),
        (TransposeOp(axes=(1, 0, 2)), ReshapeOp(shape=(4, 6))),
        (ElementwiseOp(op="reciprocal"),),
        (ElementwiseOp(op="reciprocal"), ReshapeOp(shape=(4, 6))),
    ],
)
def test_apply_weight_loads_matches_binder(load_ops):
    src = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)[:, :, :, 0] + 0.5  # (2, 3, 4) non-contiguous
    encoded = _encode_load_ops(load_ops)
    assert encoded is not None
    np.testing.assert_array_equal(apply_weight_loads(src, encoded), apply_load_ops(src, load_ops))


def test_unsupported_load_op_encodes_as_none():
    # A symbolic reshape can't ride the pack vocabulary — the weight must be marked unbindable.
    assert _encode_load_ops((ReshapeOp(shape=("seq_len", 64)),)) is None


def test_weight_spec_source_parts_projection_and_round_trip():
    """A ``source_parts`` (merged sibling weight) constant projects into the plan and survives
    the JSON round-trip; ``assemble_source`` binds it as the axis-0 concat on both spec kinds."""
    from emmy.compiler.loader.binder import assemble_source

    g = Graph()
    g.add_node(
        op=ConstantOp(
            name="w_cat",
            source_parts=(("m.wq", (3, 4)), ("m.wk", (2, 4))),
            source_shape=(5, 4),
            load_ops=(TransposeOp(axes=(1, 0)),),
        ),
        inputs=[],
        output=Tensor("w_cat", (4, 5)),
        node_id="w_cat",
    )
    g.add_node(
        op=CudaOp(
            kernel_source="__global__ void k_t() {}",
            kernel_name="k_t",
            arg_order=("w_cat", "y"),
            grid=((1,), (1,), (1,)),
            block=((32,), (1,), (1,)),
            smem_bytes=0,
        ),
        inputs=["w_cat"],
        output=Tensor("y", (4, 5)),
        node_id="y",
    )
    g.outputs = ["y"]

    plan = plan_from_graph(g)
    spec = plan.weights["w_cat"]
    assert spec.source_path is None
    assert spec.source_parts == (("m.wq", (3, 4)), ("m.wk", (2, 4)))
    restored = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))))
    assert restored == plan

    wq = np.arange(12, dtype=np.float32).reshape(3, 4)
    wk = np.arange(8, dtype=np.float32).reshape(2, 4) + 9.0
    sources = {"m.wq": wq, "m.wk": wk}
    expected = np.concatenate([wq, wk], axis=0)
    np.testing.assert_array_equal(assemble_source(restored.weights["w_cat"], sources), expected)
    np.testing.assert_array_equal(assemble_source(g.nodes["w_cat"].op, sources), expected)


def _one_weight_plan(op, nid="w"):
    """A minimal plan over one loadable constant ``op``, so a weight spec can be inspected."""
    g = Graph()
    g.add_node(op=op, inputs=[], output=Tensor(nid, (4, 4)), node_id=nid)
    g.add_node(
        op=CudaOp(
            kernel_source="__global__ void k_t() {}",
            kernel_name="k_t",
            arg_order=(nid, "y"),
            grid=((1,), (1,), (1,)),
            block=((32,), (1,), (1,)),
            smem_bytes=0,
        ),
        inputs=[nid],
        output=Tensor("y", (4, 4)),
        node_id="y",
    )
    g.outputs = ["y"]
    return plan_from_graph(g)


def test_reciprocal_load_op_rebinds_after_plan_json_round_trip():
    """A saved plan replays the same f32 reciprocal as direct constant binding."""
    source = np.array([[0.1, 0.03, 2.0, 4.0]] * 4, dtype=np.float32)
    ops = (ElementwiseOp(op="reciprocal"),)
    plan = _one_weight_plan(ConstantOp(name="w", source_path="model.w", source_shape=(4, 4), source_dtype="f32", load_ops=ops))
    wire = json.loads(json.dumps(plan_to_dict(plan)))
    assert wire["weights"]["w"]["ops"] == [["reciprocal", []]]
    restored = plan_from_dict(wire)
    assert restored.weights["w"].load_ops == (("reciprocal", ()),)
    np.testing.assert_array_equal(apply_weight_loads(source, restored.weights["w"].load_ops), apply_load_ops(source, ops))


def _slice_index_map(out_shape, spans):
    """A single-source ``IndexMapOp`` reading ``spans`` (per-axis ``(start, step)``)."""
    from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
    from emmy.compiler.ir.tensor.ir import IndexMapOp, IndexSource

    coords = tuple(
        BinaryExpression("+", BinaryExpression("*", Var(f"out_coord_{i}"), Literal(step, "int")), Literal(start, "int"))
        for i, (start, step) in enumerate(spans)
    )
    return IndexMapOp(out_shape=out_shape, sources=(IndexSource(input_idx=0, coord_map=coords),))


@pytest.mark.parametrize(("shape", "spans"), [((3,), ((0, 1),)), ((2, 3), ((1, 1), (0, 2))), ((4,), ((2, 1),))])
def test_slice_index_map_encodes_and_matches_the_binder(shape, spans):
    """A folded ``SliceOp`` reaches the plan as an ``IndexMapOp``; the pack vocabulary encodes
    the affine per-axis form as a plain numpy slice."""
    op = _slice_index_map(shape, spans)
    encoded = _encode_load_ops((op,))
    assert encoded is not None and encoded[0][0] == "slice"
    src = np.arange(8 * 9, dtype=np.float32).reshape(8, 9)
    src = src if len(shape) == 2 else src[0]
    np.testing.assert_array_equal(apply_weight_loads(src, encoded), apply_load_ops(src, (op,)))


def test_non_affine_index_map_stays_outside_the_vocabulary():
    """A transposing index map is NOT a slice — it must encode as ``None`` rather than as a
    silently wrong per-axis read."""
    from emmy.compiler.ir.expression import Var
    from emmy.compiler.ir.tensor.ir import IndexMapOp, IndexSource

    swap = IndexMapOp(out_shape=(3, 2), sources=(IndexSource(input_idx=0, coord_map=(Var("out_coord_1"), Var("out_coord_0"))),))
    assert _encode_load_ops((swap,)) is None


def test_unreproducible_bind_record_marks_the_weight_unbindable(caplog):
    """A record the plan cannot reproduce (more than one leaf it would have to read from the
    checkpoint) must mark the weight ``load_ops=None`` — the pack save then refuses, and the
    serving runner's binding raises, rather than a boot that silently drops the weight."""
    import logging

    from emmy.compiler.ir.tensor.ir import ElementwiseOp

    record = Graph()
    for leaf in ("a", "b"):
        record.add_node(
            op=ConstantOp(name=leaf, source_path=f"model.{leaf}", source_shape=(4, 4), source_dtype="f32"),
            inputs=[],
            output=Tensor(leaf, (4, 4)),
            node_id=leaf,
        )
    record.add_node(op=ElementwiseOp(op="add"), inputs=["a", "b"], output=Tensor("sum", (4, 4)), node_id="sum")
    record.outputs = ["sum"]
    with caplog.at_level(logging.WARNING, logger="emmy.compiler.backend.plan"):
        plan = _one_weight_plan(ConstantOp(name="h", source_graph=record, source_shape=(4, 4)))
    assert plan.weights["w"].load_ops is None
    assert plan.weights["w"].generated is None
    assert "bind record" in caplog.text


def test_source_free_bind_record_is_generated_serialized_and_rebound():
    from emmy.compiler.ir.tensor.ir import CastOp, RangeOp
    from emmy.compiler.loader.binder import assemble_source

    record = Graph()
    axis = record.add_node(op=RangeOp(stop=16, dtype="i32"), inputs=[], output=Tensor("axis", (16,), "i32"))
    values = record.add_node(op=CastOp(dtype="f32"), inputs=[axis], output=Tensor("values", (16,), "f32"))
    record.add_node(op=ReshapeOp(shape=(4, 4)), inputs=[values], output=Tensor("generated", (4, 4)), node_id="generated")
    record.outputs = ["generated"]

    plan = _one_weight_plan(ConstantOp(name="generated", source_graph=record, source_shape=(4, 4), source_dtype="f32"))
    spec = plan.weights["w"]
    assert spec.generated is not None and spec.load_ops == ()
    wire = json.loads(json.dumps(plan_to_dict(plan)))
    assert wire["format"] == PLAN_FORMAT_GENERATED
    restored = plan_from_dict(wire)
    assert restored == plan
    np.testing.assert_array_equal(assemble_source(restored.weights["w"], {}), np.arange(16, dtype=np.float32).reshape(4, 4))


def test_plan_mimo_node_mints_per_buffer_specs_and_writes():
    """A multi-output CudaOp node yields one BufferSpec per BUFFER (aux buffer
    scratch-roled) and a launch whose ``writes`` lists every produced buffer."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (32, 64)), node_id="x")
    g.add_node(
        op=CudaOp(
            kernel_source="__global__ void k_mo() {}",
            kernel_name="k_mo",
            arg_order=("x", "y", "y__sq"),
            grid=((1,), (1,), (1,)),
            block=((128,), (1,), (1,)),
            zero_outputs=("y__sq",),
        ),
        inputs=["x"],
        outputs=[Tensor("y", (32, 64)), Tensor("y__sq", (32,))],
        node_id="y",
    )
    g.add_node(
        op=CudaOp(
            kernel_source="__global__ void k_c() {}",
            kernel_name="k_c",
            arg_order=("y", "y__sq", "z"),
            grid=((1,), (1,), (1,)),
            block=((128,), (1,), (1,)),
        ),
        inputs=["y", "y__sq"],
        output=Tensor("z", (32, 64)),
        node_id="z",
    )
    g.inputs, g.outputs = ["x"], ["z"]
    plan = plan_from_graph(g)
    roles = {b.name: b.role for b in plan.buffers}
    assert roles == {"x": "input", "y": "scratch", "y__sq": "scratch", "z": "output"}
    launch_mo = next(lc for lc in plan.launches if lc.kernel_name == "k_mo")
    assert launch_mo.writes == ("y", "y__sq")
    restored = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))))
    assert restored == plan
    assert next(lc for lc in restored.launches if lc.kernel_name == "k_mo").writes == ("y", "y__sq")


def test_base_backend_runs_tuple_forward_per_buffer():
    """The default Backend.run stores per-buffer values for a multi-output
    node whose ``forward`` returns a tuple matched to ``node.outputs``."""
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import Op
    from emmy.compiler.ir.tensor.ir import ElementwiseOp

    class _SquareAndRowsum(Op):
        def forward(self, x):
            return x * x, (x * x).sum(axis=1)

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4, 8)), node_id="x")
    g.add_node(op=_SquareAndRowsum(), inputs=["x"], outputs=[Tensor("y", (4, 8)), Tensor("y__sq", (4,))], node_id="y")
    g.add_node(op=ElementwiseOp(op="exp"), inputs=["y__sq"], output=Tensor("z", (4,)), node_id="z")
    g.inputs, g.outputs = ["x"], ["z"]

    x = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    result, _ = NumpyBackend().run(g, input_data={"x": x})
    np.testing.assert_allclose(result.outputs["z"], np.exp((x * x).sum(axis=1)), rtol=1e-5)


def test_merged_kernels_keep_their_names_unless_another_source_holds_one():
    """Two programs joined into one plan: a kernel already there under its name is shared, and a different
    source under a taken name takes a suffix from its own source, in its name and its entry point."""
    kernels = {"k_copy": KernelSpec(source='extern "C" __global__ void k_copy() {}')}
    other = KernelSpec(source='extern "C" __global__ void k_copy() { return; }')
    names = merge_kernels(kernels, {"k_copy": other, "k_add": KernelSpec(source="add")})
    renamed = names["k_copy"]
    assert renamed.startswith("k_copy_") and names["k_add"] == "k_add"
    assert kernels[renamed].source == other.source.replace("k_copy", renamed) and set(kernels) == {"k_copy", renamed, "k_add"}
    assert merge_kernels(kernels, {"k_copy": other}) == {"k_copy": renamed}


def test_a_name_with_two_sources_launches_each_under_its_own_symbol():
    """Kernels of one identity share a name; under one schedule they compile to one code and share it, while one that
    carries other code (a neighbor's zero-init) launches under a symbol of its own, never the first source."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (64,)), node_id="x")
    twin = ".visible .entry k_twin(\n\t.param .u64 k_twin_param_0,\n\t.param .u64 k_twin_param_1\n)\n{\n\tret;\n}\n"
    sources = (twin, twin)
    other = twin.replace("\tret;", "\t// zero-init\n\tret;")
    for node, (source, inp) in enumerate(zip((*sources, other), ("x", "y0", "y1"), strict=True)):
        g.add_node(
            op=CudaOp(kernel_source=source, kernel_name="k_twin", arg_order=(inp, f"y{node}")),
            inputs=[inp],
            output=Tensor(f"y{node}", (64,)),
            node_id=f"y{node}",
        )
    g.inputs, g.outputs = ["x"], ["y2"]
    plan = plan_from_graph(g)
    first, second, third = (launch.kernel_name for launch in plan.launches)
    assert first == second == "k_twin" and third.startswith("k_twin_")
    assert plan.kernels[third].source == other.replace("k_twin", third)  # the entry and the symbols derived from it
