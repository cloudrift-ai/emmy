"""Native preparation accepts Qwen3 and Qwen3.5 text models, dense or MoE, and rejects the rest before CUDA work."""

import contextlib

import numpy as np
import pytest

from emmy.serving.native.prepare import load_model, validate_model
from tests.compiler.helpers import requires_cuda
from tests.serving.helpers import add_mtp_head, fp8_block_checkpoint, qwen3_5_model, qwen3_5_moe_model, qwen3_model


def test_configuration_rejections():
    model = qwen3_model(2).half()
    validate_model(model, 8)
    model.config.quantization_config = {"quant_method": "fp8"}
    with pytest.raises(ValueError, match="load_model"):
        validate_model(model, 8)
    del model.config.quantization_config
    for length in (0, 65, 4097):
        with pytest.raises(ValueError, match="context"):
            validate_model(model, length)
    model.float()
    with pytest.raises(ValueError, match="FP16"):
        validate_model(model, 8)
    # One model dtype, FP16 or BF16.
    model.bfloat16()
    validate_model(model, 8)
    model.model.norm.half()
    with pytest.raises(ValueError, match="BF16"):
        validate_model(model, 8)
    model.half()
    model.config.layer_types[0] = "sliding_attention"
    with pytest.raises(ValueError, match="sliding"):
        validate_model(model, 8)


def test_native_cli_modes_reject_unsupported_sampling():
    import argparse

    from emmy.commands.generate import handle_generate, register_generate_command

    parser = argparse.ArgumentParser()
    register_generate_command(parser.add_subparsers())
    for mode in ("--native-pack", "--export-native"):
        args = parser.parse_args(["generate", "unused", mode, "artifact", "--top-k", "5"])
        with pytest.raises(ValueError, match="top-k"):
            handle_generate(args)
    args = parser.parse_args(["generate", "unused", "--native-pack", "artifact", "--max-new-tokens", "-1"])
    with pytest.raises(ValueError, match="nonnegative"):
        handle_generate(args)


def test_native_only_arguments_fail_before_loading_a_model():
    import argparse

    from emmy.commands.generate import handle_generate, register_generate_command

    parser = argparse.ArgumentParser()
    register_generate_command(parser.add_subparsers())
    for options in (
        ["--prefill-size", "16"],
        ["--capture"],
        ["--json", "unused"],
        ["--timeout", "60"],
        ["--context-length", "8"],
        ["--golden", "unused"],
        ["--strict-evidence"],
    ):
        with pytest.raises(ValueError, match="require"):
            handle_generate(parser.parse_args(["generate", "unused", *options]))


@pytest.mark.parametrize(
    "temperature,top_p,seed", [(-1, 1, 0), (float("nan"), 1, 0), (1, 0, 0), (1, 1.1, 0), (1, 1, -1), (1, 1, 2**64), (1, 1, True)]
)
def test_invalid_sampling_controls(temperature, top_p, seed):
    from emmy.serving.native.client import validate_sampling

    with pytest.raises(ValueError):
        validate_sampling(temperature, top_p, seed)


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf"])
def test_native_cli_rejects_invalid_deadlines(timeout):
    import argparse

    from emmy.commands.generate import handle_generate, register_generate_command

    parser = argparse.ArgumentParser()
    register_generate_command(parser.add_subparsers())
    args = parser.parse_args(["generate", "unused", "--native-pack", "artifact", "--timeout", timeout])
    with pytest.raises(ValueError, match="finite and positive"):
        handle_generate(args)


def test_qwen3_5_text_model_is_accepted_and_its_decoder_returned():
    """Partial rotary embedding and Gated DeltaNet layers are this family's shape, not a rejection;
    the rotated part of a head must still be even, as the rotation pairs its halves."""
    model = qwen3_5_model().half()
    assert validate_model(model, 8) is model.model
    model.config.rope_parameters["partial_rotary_factor"] = 3 / 16
    with pytest.raises(ValueError, match="rotary"):
        validate_model(model, 8)


def test_quantized_checkpoint_loads_as_a_coded_twin(tmp_path):
    """An FP8 checkpoint loads onto the serving runner's checkpoint-sourced lane: the twin passes
    validation with its coded linears as FP16 placeholders, and the ``ckpt`` pair names the
    checkpoint and each parameter's key in it — what the exporter spells and binds from. An
    ordinary checkpoint keeps the module lane. Either loads in the checkpoint's dtype unless one is asked for."""
    import torch

    fp8_block_checkpoint(qwen3_model(2).half(), tmp_path / "fp8")
    model, (directory, id_to_key) = load_model(str(tmp_path / "fp8"))
    assert validate_model(model, 8) is model.model
    assert directory == str(tmp_path / "fp8")
    assert id_to_key[id(model.model.layers[0].self_attn.q_proj.weight)] == "model.layers.0.self_attn.q_proj.weight"

    qwen3_model(2).half().save_pretrained(tmp_path / "plain")
    model, ckpt = load_model(str(tmp_path / "plain"))
    assert ckpt is None and validate_model(model, 8) is model.model

    fp8_block_checkpoint(qwen3_model(2).bfloat16(), tmp_path / "fp8-bf16")
    qwen3_model(2).bfloat16().save_pretrained(tmp_path / "bf16")
    for path in ("fp8-bf16", "bf16"):
        model, ckpt = load_model(str(tmp_path / path))
        assert model.dtype == torch.bfloat16 and validate_model(model, 8, ckpt) is model.model
        assert load_model(str(tmp_path / path), dtype="float16")[0].dtype == torch.float16
    qwen3_model(2).float().save_pretrained(tmp_path / "fp32")
    assert load_model(str(tmp_path / "fp32"))[0].dtype == torch.float16, "auto serves an FP32 checkpoint in FP16, as vLLM does"


def test_fp8_moe_checkpoint_streams_its_routed_experts(tmp_path):
    """An FP8 MoE checkpoint's twin leaves its routed experts unread on the meta device, which only the
    checkpoint-sourced lane admits; the export reads them a layer at a time as the plugin's fixed-slot
    program takes them: E-stacked e4m3 codes and their block scales, which decode to the checkpoint's
    experts."""
    from emmy.compiler.loader.quant import decode_f8, dequantize
    from emmy.serving.native.prepare import checkpoint_experts

    model = qwen3_5_moe_model().half()
    fp8_block_checkpoint(model, tmp_path / "fp8")
    twin, ckpt = load_model(str(tmp_path / "fp8"))
    assert validate_model(twin, 8, ckpt) is twin.model
    with pytest.raises(ValueError, match="FP16"):
        validate_model(twin, 8)
    for index, layer in enumerate(model.model.layers):
        assert twin.model.layers[index].mlp.experts.gate_up_proj.is_meta
        fmt, inputs = checkpoint_experts(ckpt[0], twin.dtype, index)
        assert fmt == "f8e4m3"
        for name, expected in (("w_gate_up", layer.mlp.experts.gate_up_proj), ("w_down", layer.mlp.experts.down_proj)):
            codes, scales = inputs[name].numpy(), inputs[f"{name}_scale"].numpy()
            values = np.stack([dequantize(decode_f8(c, "f8e4m3"), s) for c, s in zip(codes, scales, strict=True)])
            np.testing.assert_array_equal(values.astype(np.float16), expected.detach().numpy())


def test_router_picks_and_scores_as_transformers_does():
    """The router program's ranks, counted per expert and scattered to their slots, pick Transformers'
    top-k experts in its order and score them as it does, eager and through the traced graph, a chunk's
    picks as one ``[rows, k]`` selector. A tie goes to the lowest expert ID, and a NaN row picks the last
    expert in every slot, so its gather stays inside the stack, while the other rows keep their picks."""
    import torch

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module_with_constants
    from emmy.serving.native.prepare import router_module

    model = qwen3_5_moe_model().half()
    assert validate_model(model, 8) is model.model
    gate, rows = model.model.layers[1].mlp.gate, 3
    xn = torch.randn(rows, 64).half()
    with torch.no_grad():
        _, scores, picks = gate(xn)
        module = router_module(gate, rows)
        eager = module(xn)
    expected = (scores, picks)
    assert len(eager) == len(expected)
    for actual, value in zip(eager, expected, strict=True):
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
    graph, targets = trace_module_with_constants(module, (xn,))
    tensors = dict(module.named_parameters())
    inputs = {graph.inputs[0]: xn.numpy(), **{name: tensors[path].detach().numpy() for name, path in targets.items()}}
    result, _ = NumpyBackend().run(graph, input_data=inputs)
    for name, value in zip(graph.outputs, expected, strict=True):
        np.testing.assert_allclose(result.outputs[name], value.numpy(), rtol=1e-3, atol=1e-3)
    # A NaN row picks the last expert in every slot, so the slot program's gather stays inside the stack;
    # the other rows keep their picks.
    keep = [[int(e) for e in row] for row in expected[1]]
    keep[1] = [gate.num_experts - 1] * gate.top_k
    xn[1, 5] = float("nan")
    with torch.no_grad():
        eager = module(xn)
    result, _ = NumpyBackend().run(graph, input_data=inputs | {graph.inputs[0]: xn.numpy()})
    for picks in (eager[1], result.outputs[graph.outputs[1]]):
        assert [[int(e) for e in row] for row in picks] == keep
    # Equal probabilities rank by ID: the lowest IDs win every row.
    xn[1, 5] = 0.0
    with torch.no_grad():
        gate.weight.zero_()
        eager = module(xn)
    weights = {name: tensors[path].detach().numpy() for name, path in targets.items()}
    result, _ = NumpyBackend().run(graph, input_data={graph.inputs[0]: xn.numpy(), **weights})
    for picks in (eager[1], result.outputs[graph.outputs[1]]):
        assert [[int(e) for e in row] for row in picks] == [list(range(gate.top_k))] * rows


def test_a_chunk_runs_every_rows_experts_in_one_program():
    """The fixed-slot program over a chunk gathers each row's own picks from the E-stacked experts and computes what
    the one-row program computes for that row, eager and through the traced graph: picks shared across rows and an
    expert picked twice by one row included. The combine weights each row's partials by its own scores."""
    import torch

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.huggingface import build_moe_slots_wrapper, build_moe_split_wrapper, moe_block_parts
    from emmy.compiler.trace.torch import trace_module_with_constants
    from emmy.serving.native.prepare import combine_module

    layer = qwen3_5_moe_model().model.layers[1]
    _, stacked = moe_block_parts(layer.mlp)
    wrapper = build_moe_slots_wrapper(build_moe_split_wrapper(layer, float32_residual=True)[2])
    weights = (stacked.gate_up_proj.detach(), stacked.down_proj.detach())
    x, sel = torch.randn(3, 64), torch.tensor([[7, 0], [0, 7], [3, 3]])
    with torch.no_grad():
        expected = torch.stack([wrapper(x[r : r + 1], sel[r], *weights) for r in range(3)])
        torch.testing.assert_close(wrapper(x, sel, *weights), expected)
    graph, _ = trace_module_with_constants(wrapper, (x, sel, *weights))
    feed = dict(zip(graph.inputs, (t.numpy() for t in (x, sel, *weights)), strict=True))
    result, _ = NumpyBackend().run(graph, input_data=feed)
    np.testing.assert_allclose(result.outputs[graph.outputs[0]], expected.numpy(), rtol=1e-4, atol=1e-5)
    residual, scores = torch.randn(3, 64), torch.rand(3, 2)
    combined = combine_module()(residual, scores, expected)
    torch.testing.assert_close(combined, torch.stack([residual[r] + scores[r] @ expected[r] for r in range(3)]))


def test_a_wide_native_chunk_keeps_its_quarters_above_the_plugins_chunk():
    """Each quarter of native's chunk that stays wider than the plugin's is a tail width; without a plugin chunk
    (zero, or the runner's -1 default) the chunk stands alone."""
    from emmy.serving.release import native_prefill_widths

    assert native_prefill_widths(1024, 64) == (1024, 256)
    assert native_prefill_widths(256, 64) == (256,)
    assert native_prefill_widths(2, -1) == native_prefill_widths(2, 0) == (2,)


def test_a_wide_chunk_runs_its_experts_in_blocks_of_one_expert():
    """A chunk whose picks outnumber the blocks they fill runs its experts in blocks, each reading one expert's
    weights once, and gives each pick the fixed-slot program's partial, eager and through the traced graphs: picks
    crowded onto one expert past a block, and every other expert picked once or not at all. A narrow chunk keeps the
    fixed-slot form, which reads fewer weights there."""
    import torch

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.huggingface import build_moe_slots_wrapper, build_moe_split_wrapper, moe_block_parts
    from emmy.compiler.trace.torch import trace_module_with_constants
    from emmy.serving.native.prepare import combine_module, expert_blocks, group_module, grouped_module

    layer = qwen3_5_moe_model().model.layers[1]
    gate, stacked = moe_block_parts(layer.mlp)
    expert = build_moe_split_wrapper(layer, float32_residual=True)[2]
    weights = (stacked.gate_up_proj.detach(), stacked.down_proj.detach())
    experts, k, rows = gate.num_experts, gate.top_k, 16
    assert expert_blocks(experts, 2, k) is None
    block, blocks = expert_blocks(experts, rows, k)
    sel = torch.stack([torch.tensor([3, r % experts]) if r % experts != 3 else torch.tensor([3, 5]) for r in range(rows)])
    assert (sel == 3).sum() > block
    x = torch.randn(rows, 64)
    with torch.no_grad():
        expected = build_moe_slots_wrapper(expert)(x, sel, *weights)
    owner, place = (torch.from_numpy(t) for t in _eager_and_traced(group_module(experts, rows, k, block, blocks), (sel,)))
    grouped = grouped_module(expert, rows, k, block, blocks)
    examples = (x, place, owner, *weights)
    with torch.no_grad():
        outputs = grouped(*examples)
        torch.testing.assert_close(outputs.index_select(0, place.reshape(-1)).view(rows, k, -1), expected)
    graph = trace_module_with_constants(grouped, examples)[0]
    feed = dict(zip(graph.inputs, (t.numpy() for t in examples), strict=True))
    result, _ = NumpyBackend().run(graph, input_data=feed)
    np.testing.assert_allclose(result.outputs[graph.outputs[0]], outputs.numpy(), rtol=1e-4, atol=1e-5)
    # The combine reads each pick's partial from its place, as the fixed-slot combine reads it from the pick.
    residual, scores = torch.randn(rows, 64), torch.rand(rows, k)
    combine, examples = combine_module(grouped=True), (residual, scores, outputs, place)
    graph = trace_module_with_constants(combine, examples)[0]
    feed = dict(zip(graph.inputs, (t.numpy() for t in examples), strict=True))
    combined = NumpyBackend().run(graph, input_data=feed)[0].outputs[graph.outputs[0]]
    with torch.no_grad():
        np.testing.assert_allclose(combined, combine(*examples).numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(combined, combine_module()(residual, scores, expected).numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("model", [qwen3_5_model, qwen3_5_moe_model])
def test_native_trunk_programs_are_the_plugins_serving_twins(model, tmp_path):
    """Native's trunk is the plugin's programs, so the recipe golden's rows are its rows: every program an export
    traces as the plugin's (the attention halves at the decode width and the chunk, the Gated DeltaNet layer at one
    row and the chunk, the one-row fixed-slot experts) is one of the twins the plugin's serving config at those
    widths traces, wire for wire but for its checkpoint addresses. So are the drafter's under speculative decoding:
    the programs that keep a verify step's Gated DeltaNet state after each row and the head's layer, which has the
    trunk's shape; the head's prologue runs at each pass's own rows and is native's."""
    import torch

    from emmy.compiler.backend.plan_cache import binding_neutral_key
    from emmy.serving.native.prepare import _steps, load_drafter
    from emmy.serving.twins import capture_twin_graphs

    model = model().to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    add_mtp_head(tmp_path)
    widths = {"decode_bucket": 0, "prefill_bucket": 0, "extra_widths": (4, 8), "symbolic": False, "dtype": "bfloat16"}
    plugin = capture_twin_graphs(str(tmp_path), verify_width=3, **widths)
    twins = {}
    for name, graph in plugin.items():
        twins.setdefault(binding_neutral_key(graph), set()).add(name)
    for drafter in (None, load_drafter(str(tmp_path), None, model, 2)[0]):
        traced = {}
        _steps(model, 16, None, 8, None, traced=traced, decode_width=4, drafter=drafter)
        trunk = [key for key, (_name, _graph, theirs) in traced.items() if theirs]
        assert trunk and all(key in twins for key in trunk)
        names = set().union(*(twins[key] for key in trunk))
        assert {"gdn1", "gdn8", "pre4-global", "post4-global", "pre8-global"} <= names
    assert "gdn3rows" in names and "mtp-prologue-sym" not in names


def _eager_and_traced(module, examples):
    """``module``'s outputs at ``examples``, through the traced graph, which must equal its eager ones."""
    import torch

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    graph = trace_module(module, examples)
    result, _ = NumpyBackend().run(graph, input_data=dict(zip(graph.inputs, (e.numpy() for e in examples), strict=True)))
    traced = [result.outputs[name] for name in graph.outputs]
    with torch.no_grad():
        eager = module(*examples)
    for actual, expected in zip(traced, eager if isinstance(eager, tuple) else (eager,), strict=True):
        np.testing.assert_array_equal(actual, expected.numpy())
    return traced


def test_a_verify_step_takes_the_drafts_the_targets_picks_confirm():
    """The accept program counts the leading drafts the target's pick at the row before confirms: a draft after a
    miss stands for nothing, and one that matches by chance stands, since it is the greedy token all the same. It
    gives the drafter's later steps their positions, one past the last accepted row each; the pick takes that row of
    the drafter's first step, with M-RoPE positions also the later steps' on every axis. Eager and through the traced
    graph alike."""
    import torch

    from emmy.serving.native.prepare import accept_module, pick_module

    run = _eager_and_traced
    # Three drafts after token 9; the target's picks at each of the four rows.
    for picks, accepted in (([4, 5, 6, 7], 3), ([3, 5, 6, 7], 0), ([4, 3, 6, 7], 1), ([4, 5, 3, 7], 2)):
        count, *positions = run(accept_module(3), (torch.tensor(picks), torch.tensor([9, 4, 5, 6]), torch.tensor([10])))
        assert count.tolist() == [accepted] and [p.tolist() for p in positions] == [[11 + accepted], [12 + accepted]]
    # The first verify step's drafts are zeros: one the target picks stands.
    assert run(accept_module(2), (torch.tensor([0, 1, 1]), torch.tensor([9, 0, 0]), torch.tensor([3])))[0].tolist() == [1]
    rows = torch.randn(3, 4)
    np.testing.assert_array_equal(run(pick_module(3), (rows, torch.tensor([2])))[0], rows[2:].numpy())
    mrope = torch.tensor([[20, 20, 20], [21, 21, 21], [22, 22, 22]])
    picked, *later = run(pick_module(3), (rows, torch.tensor([1]), mrope))
    assert [m.tolist() for m in later] == [[[22, 22, 22]], [[23, 23, 23]]]


def test_a_batched_step_stores_and_attends_each_row_over_its_own_cache():
    """Each row of a batched step is a request of its own: the rotary program stores its key and value at the row's
    own position in the row's page of the cache, and attention reads each row's keys up to that position alone, its
    key index clamped there, so a NaN past it, where a shorter row's region ends inside the step's window, changes
    nothing. Each row computes what the one-row step computes over its own cache, eager and through the traced
    graph."""
    import torch

    from emmy.serving.native.prepare import attend_module, rope_module

    heads, kv, d, rows, context, window = 4, 2, 8, 3, 16, 12
    torch.manual_seed(0)
    positions = torch.tensor([5, 0, 11])
    q, k, v = (torch.randn(rows, n * d) for n in (heads, kv, kv))
    cosine, sine = torch.randn(context, d), torch.randn(context, d)
    keys, values = torch.randn(rows, context, kv, d), torch.randn(rows, context, kv, d)
    batched = rope_module(heads, kv, d, d, rows, torch.float32, grouped=True, batched=True)
    rotated, stored_keys, stored_values = _eager_and_traced(batched, (q, k, v, positions, cosine, sine, keys, values))
    one = rope_module(heads, kv, d, d, 1, torch.float32, grouped=True)
    for row in range(rows):
        with torch.no_grad():
            expected = one(
                q[row : row + 1], k[row : row + 1], v[row : row + 1], positions[row : row + 1], cosine, sine, keys[row], values[row]
            )
        for actual, value in zip((rotated[row : row + 1], stored_keys[row], stored_values[row]), expected, strict=True):
            np.testing.assert_array_equal(actual, value.numpy())
    cached = [torch.from_numpy(t[:, :window].copy()) for t in (stored_keys, stored_values)]
    poisoned = [t.clone() for t in cached]
    for row, position in enumerate(positions.tolist()):
        for t in poisoned:
            t[row, position + 1 :] = float("nan")
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    attend = attend_module(heads, kv, d, rows, grouped=True, batched=True)
    examples = (torch.from_numpy(rotated), *poisoned, positions)
    graph = trace_module(attend, examples)
    result, _ = NumpyBackend().run(graph, input_data=dict(zip(graph.inputs, (e.numpy() for e in examples), strict=True)))
    with torch.no_grad():
        eager = attend(*examples).numpy()
    one = attend_module(heads, kv, d, 1, grouped=True)
    for attended in (result.outputs[graph.outputs[0]], eager):
        assert np.isfinite(attended).all()
        for row in range(rows):
            with torch.no_grad():
                expected = one(examples[0][row : row + 1], cached[0][row], cached[1][row], positions[row : row + 1])
            np.testing.assert_allclose(attended[row : row + 1], expected.numpy(), rtol=1e-5, atol=1e-6)


def test_a_batched_verify_step_computes_each_requests_verify_step_over_its_own_cache():
    """A batched verify step's rows are each request's rows from its own position: the rotary program stores them in
    the request's page of the cache and hands the query out per request as the one-request verify step does; attention
    folds each request's rows with their groups over its own page alone, its keys clamped to its last row, so a NaN
    past it changes nothing; the accept and pick programs decide per request; and the router gives the rows of every
    request past the step's count the first row's experts. Each request's part equals its one-request verify step's,
    eager and through the traced graph."""
    import torch

    from emmy.serving.native.prepare import accept_module, attend_module, pick_module, rope_module, router_module, unfold_module

    heads, kv, d, requests, per, context, window = 4, 2, 8, 3, 3, 16, 12
    rows = requests * per
    torch.manual_seed(0)
    positions = torch.tensor([5, 0, 8])
    q, k, v = (torch.randn(rows, n * d) for n in (heads, kv, kv))
    cosine, sine = torch.randn(context, d), torch.randn(context, d)
    keys, values = torch.randn(requests, context, kv, d), torch.randn(requests, context, kv, d)
    batched = rope_module(heads, kv, d, d, rows, torch.float32, grouped=True, batched=True, requests=requests)
    rotated, stored_keys, stored_values = _eager_and_traced(batched, (q, k, v, positions, cosine, sine, keys, values))
    one = rope_module(heads, kv, d, d, per, torch.float32, grouped=True)
    for b in range(requests):
        mine = slice(b * per, (b + 1) * per)
        with torch.no_grad():
            expected = one(q[mine], k[mine], v[mine], positions[b : b + 1], cosine, sine, keys[b], values[b])
        for actual, value in zip((rotated[mine], stored_keys[b], stored_values[b]), expected, strict=True):
            np.testing.assert_array_equal(actual, value.numpy())
    cached = [torch.from_numpy(t[:, :window].copy()) for t in (stored_keys, stored_values)]
    poisoned = [t.clone() for t in cached]
    for b, position in enumerate(positions.tolist()):
        for t in poisoned:
            t[b, position + per :] = float("nan")
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    attend = attend_module(heads, kv, d, rows, grouped=True, batched=True, requests=requests)
    examples = (torch.from_numpy(rotated), *poisoned, positions)
    graph = trace_module(attend, examples)
    result, _ = NumpyBackend().run(graph, input_data=dict(zip(graph.inputs, (e.numpy() for e in examples), strict=True)))
    with torch.no_grad():
        eager = attend(*examples).numpy()
    single, unfold = attend_module(heads, kv, d, per, grouped=True), unfold_module(kv, per)
    for folded in (result.outputs[graph.outputs[0]], eager):
        assert np.isfinite(folded).all()
        unfolded = _eager_and_traced(unfold_module(kv, rows, requests), (torch.from_numpy(folded),))[0]
        for b in range(requests):
            with torch.no_grad():
                expected = single(torch.from_numpy(rotated[b * per : (b + 1) * per]), cached[0][b], cached[1][b], positions[b : b + 1])
            np.testing.assert_allclose(folded[b], expected.numpy(), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(unfolded[b], unfold(expected).numpy(), rtol=1e-5, atol=1e-6)
    # Each request's picks and tokens: all drafts stand, none, one.
    picks = torch.tensor([4, 5, 6, 3, 5, 6, 4, 3, 6])
    tokens = torch.tensor([9, 4, 5, 9, 4, 5, 9, 4, 5])
    count, later = _eager_and_traced(accept_module(2, requests), (picks, tokens, positions))
    assert count.tolist() == [2, 0, 1] and later.tolist() == [8, 1, 10]
    out = torch.randn(rows, 4)
    mrope = torch.arange(rows).unsqueeze(1).expand(rows, 3).contiguous()
    picked, after = _eager_and_traced(pick_module(2, requests), (out, torch.from_numpy(count), mrope))
    np.testing.assert_array_equal(picked, out[[2, 3, 7]].numpy())
    assert after.tolist() == [[3] * 3, [4] * 3, [8] * 3]
    model = qwen3_5_moe_model()
    gate = model.model.layers[1].mlp.gate
    with torch.no_grad():
        xn = torch.randn(rows, 64)
        _, expected = router_module(gate, rows)(xn)
        _, sel = router_module(gate, rows, counted=True, per=per)(xn, torch.tensor([2]))
    assert sel.tolist() == expected[:6].tolist() + [expected[0].tolist()] * 3


def test_a_batched_router_gives_its_padded_rows_the_first_rows_experts():
    """A batched step's router picks each request's experts as the chunk's router does, and gives every row past the
    step's count of requests the first row's experts, a request's, so its padded rows add no copies."""
    import torch

    from emmy.serving.native.prepare import router_module

    model = qwen3_5_moe_model()
    gate, rows = model.model.layers[1].mlp.gate, 4
    xn = torch.randn(rows, 64)
    with torch.no_grad():
        scores, picks = router_module(gate, rows)(xn)
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module_with_constants

    module = router_module(gate, rows, counted=True)
    graph, targets = trace_module_with_constants(module, (xn, torch.tensor([rows])))
    weights = {name: dict(module.named_parameters())[path].detach().numpy() for name, path in targets.items()}
    for count in (rows, 2):
        with torch.no_grad():
            eager = module(xn, torch.tensor([count]))
        inputs = {graph.inputs[0]: xn.numpy(), graph.inputs[1]: np.array([count]), **weights}
        result, _ = NumpyBackend().run(graph, input_data=inputs)
        expected = [row if r < count else picks[0].tolist() for r, row in enumerate(picks.tolist())]
        torch.testing.assert_close(eager[0], scores, rtol=0, atol=0)
        assert eager[1].tolist() == result.outputs[graph.outputs[1]].tolist() == expected


def test_a_batched_export_traces_its_own_programs_at_each_width(monkeypatch):
    """Each batch width adds its own programs (the Gated DeltaNet layer over a batch, rotary and attention, and the
    row-wise ones), named after the width and ``-batch``, over the trunk's attention halves at the narrowest width the
    pack already runs them at, which add none. A width that stages its experts declares no slots for them, as a grouped
    chunk does; the other pages them through decode's. A width no trunk width holds, or one staging that is not
    batched, is refused."""
    import torch

    from emmy.serving.native.prepare import trace_programs

    model = qwen3_5_model().to(torch.float16)
    batched = {n for n in trace_programs(model, prefill_size=1, decode_width=16, batch_widths=(8, 16)) if "-batch" in n}
    kinds = ("gdn", "rope", "attend", "norm", "head", "greedy")
    assert batched == {f"{k}{n}-batch-native" for k in kinds for n in (8, 16)}
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "16")
    model = qwen3_5_moe_model(num_hidden_layers=3, layer_types=["full_attention"] * 3, num_experts=32).to(torch.bfloat16)
    traced = trace_programs(model, prefill_size=1, decode_width=16, batch_widths=(8, 16), staged_widths=(16,))
    assert {n for n in traced if "-batch" in n} == {
        f"{k}{n}-batch-native" for k in ("router", "experts", "combine", *kinds[1:]) for n in (8, 16)
    }
    assert traced["experts8-batch-native"].hints.get("cuda.paged_buffers") == (("w_gate_up", 0, 1, 2), ("w_down", 0, 1, 2))
    assert traced["experts16-batch-native"].hints.get("cuda.paged_buffers") == (("w_gate_up", 0, 1, 0), ("w_down", 0, 1, 0))
    for widths in ({"batch_widths": (32,)}, {"batch_widths": (8,), "staged_widths": (16,)}):
        with pytest.raises(ValueError):
            trace_programs(model, prefill_size=1, decode_width=16, **widths)


def test_a_chunk_reads_its_last_row_and_its_drafter_takes_its_pick_past_the_prompt():
    """A chunk's head reads its last normalized row, and its drafter pass embeds the token after each row: the
    prompt's where the host has one, and past the prompt (-1) the chunk's own pick. Eager and traced alike."""
    import torch

    from emmy.serving.native.prepare import last_module, next_module

    rows = torch.randn(4, 3)
    np.testing.assert_array_equal(_eager_and_traced(last_module(), (rows,))[0], rows[3:].numpy())
    (tokens,) = _eager_and_traced(next_module(), (torch.tensor([6, 7, 8, -1]), torch.tensor([9])))
    assert tokens.tolist() == [6, 7, 8, 9]


@pytest.mark.parametrize("backend", ["loop", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("value", [0.0, np.inf, -np.inf, np.nan], ids=["finite", "inf", "-inf", "nan"])
def test_greedy_token_is_the_lowest_peak_and_no_token_on_a_nonfinite_logit(backend, value):
    """The greedy module returns the lowest token ID among the maximum logits, and the vocabulary
    size, which the runtime rejects, when any logit is nonfinite — eager and compiled alike. The
    compiled maximum skips NaN (``fmaxf``), so a NaN must not leave a finite peak behind."""
    import torch

    from emmy.compiler.trace.torch import trace_module
    from emmy.serving.native.prepare import greedy_module

    vocab = 8
    logits = np.array([[0.5, -2.0, 1.0, 0.25, -1.0, 1.0, value, 0.75]], np.float32)
    expected = 2 if np.isfinite(value) else vocab
    module = greedy_module(vocab)
    assert module(torch.from_numpy(logits)).tolist() == [expected]

    graph = trace_module(module, (torch.zeros(1, vocab, dtype=torch.float32),))
    if backend == "loop":
        from emmy.compiler.backend.loop import LoopBackend as Backend
    else:
        from emmy.compiler.backend.cuda.backend import CudaBackend as Backend
    compiled = Backend().compile(graph)
    (token,) = Backend().run(compiled, input_data={"logits": logits})[0].outputs.values()
    assert token.tolist() == [expected]


def test_the_expert_budget_pages_a_layer_only_below_its_expert_count(monkeypatch):
    """Below the expert count a token's picks of the budget are slots and the rest of it resident experts."""
    from emmy import config

    monkeypatch.delenv("EMMY_GEN_EXPERTS_GPU", raising=False)
    assert config.gen_expert_slots(8, 2) is None
    for budget, split in (("1", (1, 0)), ("2", (2, 0)), ("6", (2, 4)), ("8", None)):
        monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", budget)
        assert config.gen_expert_slots(8, 2) == split
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "0")
    with pytest.raises(ValueError, match="at least one expert"):
        config.gen_expert_slots(8, 2)


def test_wide_chunks_staging_memory_comes_out_of_the_resident_experts(monkeypatch):
    """The layers' resident experts, their slots and one layer's staged experts together fit the budget of every layer,
    and one more resident expert a layer would not; without the room nothing is staged."""
    from emmy import config

    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "128")
    assert config.gen_expert_stage(256, 24, 40) == 100
    for resident, fits in ((100, True), (101, False)):
        assert (40 * (resident + 24) + (256 - resident) <= 40 * 128) is fits
    for budget, resident in (("5", None), ("6", 0), ("7", 2), ("8", None)):
        monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", budget)
        assert config.gen_expert_stage(8, 2, 2) == resident
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "7")
    assert config.gen_expert_stage(8, 2, 1) is None


def test_a_grouped_chunk_stages_the_experts_decode_holds_in_slots(monkeypatch):
    """An eight-row chunk groups its experts, so its program declares no slots for them, where the budget has
    room for the staging memory; below that it reads them through decode's slots."""
    import torch

    from emmy.serving.native.prepare import trace_programs

    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "7")
    traced = trace_programs(qwen3_5_moe_model().to(torch.bfloat16), prefill_size=8, decode_width=1)
    assert traced["experts8-native"].hints.get("cuda.paged_buffers") == (("w_gate_up", 0, 1, 0), ("w_down", 0, 1, 0))
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "4")
    traced = trace_programs(qwen3_5_moe_model().to(torch.bfloat16), prefill_size=8, decode_width=1)
    assert traced["experts8-native"].hints.get("cuda.paged_buffers") == (("w_gate_up", 0, 1, 2), ("w_down", 0, 1, 2))


def test_a_drafted_export_batches_the_verify_steps_its_trunk_widths_hold(tmp_path):
    """A pack that drafts two tokens batches verify steps of three rows a request: at a 32-row trunk, 8 requests' 24
    rows and not 16's 48; at the default 16-row trunk none, nor with a paged cache, and it serves each request's verify
    step on its own, as a pack with no batched steps does, rather than refusing the export."""
    import torch

    from emmy.serving.native.prepare import _steps, load_drafter, trace_programs

    model = qwen3_5_model(layer_types=["full_attention"] * 2).to(torch.bfloat16)
    model.save_pretrained(tmp_path / "mtp")
    add_mtp_head(tmp_path / "mtp")
    drafter, _ = load_drafter(str(tmp_path / "mtp"), None, model, 2)
    for decode_width, widths in ((32, {8}), (16, set())):
        traced = trace_programs(model, prefill_size=1, decode_width=decode_width, drafter=drafter, batch_widths=(8, 16))
        assert {int(n.removeprefix("accept").split("-")[0]) // 3 for n in traced if n.startswith("accept") and "-verify" in n} == widths
    # A paged cache holds no batched step: the pack verifies each request on its own, as on a 16-row trunk.
    traced = {}
    _steps(model, 64, 16, 1, None, traced=traced, decode_width=32, drafter=drafter, batch_widths=(8, 16))
    assert not any("-verify" in n or "-batch" in n for n in traced)


def test_a_drafted_export_slots_every_pick_of_its_verify_step(tmp_path, monkeypatch):
    """The slots hold every page one decode launch lists, so no verify step reads an expert in place over the link: one
    row's two picks without a drafter, the three verify rows' six with one, from the same budget of seven. The
    drafter's own experts stay on the device."""
    import torch

    from emmy.serving.native.prepare import load_drafter, trace_programs

    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "7")
    model = qwen3_5_moe_model().to(torch.bfloat16)
    model.save_pretrained(tmp_path / "mtp")
    add_mtp_head(tmp_path / "mtp")
    drafter, _ = load_drafter(str(tmp_path / "mtp"), None, model, 2)
    for draft, slots in ((None, 2), (drafter, 6)):
        traced = trace_programs(model, prefill_size=3, decode_width=4, drafter=draft)
        paged = {name: graph.hints.get("cuda.paged_buffers", ()) for name, graph in traced.items() if name.startswith("experts")}
        assert paged.pop("experts3-native1", ()) == ()
        assert paged and all(hint == (("w_gate_up", 0, 1, slots), ("w_down", 0, 1, slots)) for hint in paged.values()), paged


def test_native_programs_are_the_twins_a_native_serving_config_adds(tmp_path):
    """The programs an export compiles, traced and not compiled, one per kind, width and shape, in the model dtype:
    the twins ``SERVE_NATIVE`` adds to a serving config, each reached in the config's lane at its own width."""
    import torch

    from emmy.compiler.dtype import BF16
    from emmy.serving.native.prepare import _Step, load_drafter, trace_programs
    from emmy.serving.release import load_serving_config
    from emmy.serving.twins import twin_realizations

    model = qwen3_5_moe_model().to(torch.bfloat16)
    twins = trace_programs(model, prefill_size=3, decode_width=4)
    # The trunk is the plugin's: its attention halves, Gated DeltaNet layers and one-row fixed-slot experts are none of
    # native's twins. A chunk runs every layer whole and the final norm, then the head and greedy selection over its
    # last row, which the decode step's programs run; the gather is one any-width program.
    decode = ["router", "combine", "rope", "attend", "norm", "head", "greedy"]
    prefill = ["router", "experts", "combine", "rope", "attend", "norm", "pick"]
    assert sorted(twins) == sorted([f"{k}1-native" for k in decode] + [f"{k}3-native" for k in prefill] + ["embed-sym-native"])
    # A drafter adds the verify step's programs at its three rows, its decision and its pick, and a chunk's drafter pass
    # takes the chunk's own pick past the prompt (``next``); the drafter's own layer has the trunk's shape, its
    # prologue is native's at each pass's rows (the decode step's and the drafter's second step's are one).
    # A decode width below the chunk adds a second chunk at that width, for the tail of a prompt that no longer
    # fills the first.
    model.save_pretrained(tmp_path / "mtp")
    add_mtp_head(tmp_path / "mtp")
    drafter, _ = load_drafter(str(tmp_path / "mtp"), None, model, 2)
    drafted = trace_programs(model, prefill_size=8, decode_width=4, drafter=drafter)
    # A verify step attends per key-value head over all its rows at once, and puts the rows back in order (``unfold``).
    verify = ["router", "experts", "combine", "rope", "attend", "unfold", "norm", "head", "greedy", "accept", "pick", "prologue"]
    chunk = ["router", "experts", "combine", "rope", "attend", "norm", "pick", "next", "prologue"]
    expected = [f"{k}1-native" for k in (*decode, "prologue")] + [f"{k}3-native" for k in verify]
    # A chunk whose picks outnumber its expert blocks sorts them first (``group``): 8 rows here, not 4.
    grouped = [f"group{rows}-native" for rows in (16, 8)]
    assert sorted(drafted) == sorted([*expected, *(f"{k}{rows}-native" for rows in (8, 4) for k in chunk), grouped[1], "embed-sym-native"])
    # A chunk wider than the plugin's keeps the plugin's chunk too, between it and the decode width.
    wide = trace_programs(model, prefill_size=16, prefill_bucket=8, decode_width=4, drafter=drafter)
    assert sorted(wide) == sorted([*expected, *(f"{k}{rows}-native" for rows in (16, 8, 4) for k in chunk), *grouped, "embed-sym-native"])
    router = twins["router1-native"]
    assert router.buffer(router.inputs[0]).dtype == BF16
    # Tracing binds no weights: a traced step never calls for a buffer's host values.
    _Step(BF16, 1, 8, traced={}).buffer("weights", (2,), data=lambda: pytest.fail("a traced step binds nothing"))
    env = tmp_path / "serving.env"
    env.write_text(
        "SERVE_MODEL=org/model\nSERVE_GPU=gpu\nSERVE_GOLDEN_FILE=golden.json\nSERVE_MAX_NUM_BATCHED_TOKENS=64\nSERVE_DECODE_BUCKET=4\n"
        "SERVE_M1_TIER=0\nSERVE_WARM_SHAPES=:::fm\nSERVE_NATIVE=1\n"
    )
    serving = load_serving_config(env)
    assert serving.native and serving.experts_gpu is None and serving.dtype is None
    assert (serving.decode_width, serving.prefill_width, serving.fast_math) == (4, 0, False)
    # Native compiles in one regime, the server's, so a second lane adds no native row.
    for name, width in (("router3-native", 3), ("head1-native", 1), ("experts3-native", 3), ("router4-native", 4)):
        assert [(row.name, row.bindings) for row in twin_realizations(serving, name)] == [(f"m{width}", (("num_tokens", width),))]
    env.write_text(env.read_text() + 'SERVE_PREFILL_BUCKET=64\nSERVE_ENV="EMMY_FAST_MATH=1"\n')
    serving = load_serving_config(env)
    assert (serving.decode_width, serving.prefill_width, serving.fast_math) == (4, 64, True)
    realizations = twin_realizations(serving, "rope64-native")
    assert [(row.name, dict(row.pins)["FAST_MATH"]) for row in realizations] == [("m64.fm", True)]


def test_attention_is_traced_once_per_window_range_at_its_price():
    """A context that reaches the long range traces every attention program once per range of windows, priced at the
    range's window, and names the long range's twin apart (a context short of it traces the short range alone: the
    tiny model's own, in the twins test above)."""
    import torch

    from emmy.compiler.wire import symbolic_bindings
    from emmy.serving.native.prepare import WINDOW, trace_programs
    from emmy.serving.twins import twin_width

    model = qwen3_5_moe_model(max_position_embeddings=262144).to(torch.bfloat16)
    twins = trace_programs(model, prefill_size=3, decode_width=4)
    attention = {
        name: symbolic_bindings(node.output for node in g.nodes.values()) for name, g in twins.items() if name.startswith("attend")
    }
    assert attention == {
        f"attend{rows}{suffix}-native": {WINDOW: price} for rows in (1, 3) for suffix, price in (("", 4096), ("-long", 131072))
    }
    assert twin_width("attend3-long-native") == 3


def test_a_native_serving_config_traces_native_twins_as_its_export_would(tmp_path, monkeypatch):
    """``SERVE_NATIVE`` adds native's programs to the twins, traced with the config's expert budget and in the dtype
    ``emmy serve --native`` exports: the checkpoint's when ``--dtype`` names none, where the plugin's twins take FP16."""
    from emmy import config
    from emmy.serving import twins
    from emmy.serving.release import load_serving_config

    seen = {}
    monkeypatch.setattr(twins, "capture_twin_graphs", lambda _model, **kw: seen.update(plugin=kw["dtype"]) or {"pre4": "plugin"})
    monkeypatch.setattr(
        "emmy.serving.native.prepare.load_model", lambda _model, _revision, dtype: seen.update(native=dtype) or (None, None)
    )

    def trace(_model, ckpt=None, **widths):
        seen.update(widths, budget=config.gen_experts_gpu(), embed=config.gen_embed_slots(1000))
        return {"router1-native": "native"}

    monkeypatch.setattr("emmy.serving.native.prepare.trace_programs", trace)
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "7")
    monkeypatch.delenv("EMMY_GEN_EMBED_GPU", raising=False)
    env = tmp_path / "serving.env"
    env.write_text(
        "SERVE_MODEL=org/model\nSERVE_GPU=gpu\nSERVE_GOLDEN_FILE=golden.json\nSERVE_MAX_NUM_BATCHED_TOKENS=64\nSERVE_DECODE_BUCKET=4\n"
        "SERVE_M1_TIER=0\nSERVE_PREFILL_BUCKET=64\nSERVE_NATIVE=1\nSERVE_EXPERTS_GPU=4\nSERVE_EMBED_GPU=0\n"
    )
    serving = load_serving_config(env)
    assert twins.capture_serving_twins("org/model", serving) == {"pre4": "plugin", "router1-native": "native"}
    assert seen == {
        "plugin": "float16",
        "native": "auto",
        "budget": 4,
        "embed": (0, 0),
        "decode_width": 4,
        "prefill_size": 64,
        "prefill_bucket": 64,
        "kv_cache_dtype": "auto",
        "vision": None,
        "drafter": None,
        "batch_widths": (),
    }
    # Native's own wider chunk: its programs trace at it, the plugin's chunk stays a width, and the trunk's twins at
    # it are rows of the config's matrix, with no any-width row of their own.
    env.write_text(env.read_text() + "SERVE_NATIVE_PREFILL=256\n")
    wide = load_serving_config(env)
    twins.capture_serving_twins("org/model", wide)
    assert (seen["prefill_size"], seen["prefill_bucket"], wide.static_widths) == (256, 64, (4, 64, 256))
    assert [row.name for row in wide.realizations if not row.bindings] == [row.name for row in serving.realizations if not row.bindings]
    # A chunk four times wider than the plugin's takes its quarter as a tail width too, for the trunk and native alike.
    env.write_text(env.read_text().replace("SERVE_NATIVE_PREFILL=256", "SERVE_NATIVE_PREFILL=1024"))
    assert load_serving_config(env).static_widths == (4, 64, 256, 1024)
    assert config.gen_experts_gpu() == 7 and config.gen_embed_slots(1000) is None, "the budgets are the config's for the trace alone"
    # Batched steps' widths trace their programs; each twin takes its own width's row.
    env.write_text(env.read_text() + 'SERVE_NATIVE_BATCH="16 8"\n')
    twins.capture_serving_twins("org/model", load_serving_config(env))
    assert seen["batch_widths"] == (8, 16)
    env.write_text(env.read_text().replace('"16 8"', '"1 8"'))
    with pytest.raises(ValueError, match="SERVE_NATIVE_BATCH"):
        load_serving_config(env)


def _standard_lane_golden(path):
    """A golden whose one row was recorded with fast math off."""
    import torch

    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.golden.working import write_trace_inventories
    from emmy.compiler.trace.torch import trace_module

    realization = {"name": "std", "bindings": {}, "pins": {"FAST_MATH": False}}
    graph = trace_module(torch.nn.ReLU(), (torch.zeros(4),))
    write_trace_inventories({"relu": graph}, path, ctx=Context.from_target((12, 0)), realizations=[realization])
    return path


def test_an_export_from_a_golden_runs_in_its_rows_regime(monkeypatch, tmp_path):
    """A golden's rows are evidence only in the regime they were recorded in, so an export from one compiles in it,
    as the plugin's boot runs its engine, through ``generate --export-native`` and native serving's preparation alike;
    a hand pin at another value, as ``EMMY_<KNOB>`` or in ``EMMY_KNOBS``, is refused."""
    import argparse
    from types import SimpleNamespace

    from emmy import config
    from emmy.commands.generate import handle_generate, register_generate_command
    from emmy.serving.native import launch

    golden = _standard_lane_golden(tmp_path / "golden.json")
    seen = []
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=1))
    tokenizer = SimpleNamespace(is_fast=True, chat_template="", backend_tokenizer=SimpleNamespace(save=lambda _path: None))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *_a, **_k: tokenizer)
    monkeypatch.setattr("emmy.serving.native.prepare.load_model", lambda *_a: (model, None))
    monkeypatch.setattr("emmy.serving.native.prepare.export_model", lambda *_a, **_k: seen.append(config.knob_raw("FAST_MATH")))
    monkeypatch.setattr("emmy.compiler.backend.gpu_lock.gpu_lock", contextlib.nullcontext)
    parser = argparse.ArgumentParser()
    register_generate_command(parser.add_subparsers())
    args = parser.parse_args(["generate", "unused", "--export-native", str(tmp_path / "artifact"), "--golden", str(golden)])
    monkeypatch.delenv("EMMY_FAST_MATH", raising=False)
    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    handle_generate(args)
    launch.prepare("unused", None, tmp_path, 8, str(golden), False)
    assert seen == ["False", "False"] and config.knob_raw("FAST_MATH") is None
    for name, value in (("EMMY_FAST_MATH", "1"), ("EMMY_KNOBS", "FAST_MATH=1")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match="FAST_MATH"):
            handle_generate(args)
        with pytest.raises(ValueError, match="FAST_MATH"):
            launch.prepare("unused", None, tmp_path, 8, str(golden), False)
        monkeypatch.delenv(name)
