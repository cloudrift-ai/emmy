"""Independent cached model logits, host sampling, capture, and request reset."""

import asyncio
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from emmy.compiler.backend.gpu_lock import gpu_lock
from emmy.compiler.backend.native import NativeWorker
from emmy.serving.native.prepare import export_model
from tests.compiler.helpers import requires_cuda
from tests.serving.helpers import evidence_scope, qwen3_5_model, qwen3_5_moe_model, qwen3_model

pytestmark = [requires_cuda, pytest.mark.xdist_group("cuda")]


def _python_reference(root):
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.plan import plan_from_dict

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    plan = plan_from_dict(json.loads((root / manifest["programs"]["decode"]).read_text()))
    buffers = {buffer.name: buffer for buffer in plan.buffers}
    data = {
        name: np.fromfile(root / path, dtype=buffers[name].dtype.np).reshape(buffers[name].resolve_shape({}))
        for name, path in manifest["bindings"]["decode"].items()
    }
    data.update({name: np.zeros(buffers[name].resolve_shape({}), dtype=buffers[name].dtype.np) for name in plan.inputs})
    program = CompiledProgram.build_from_plan(plan, data, cubin_dir=root / "cubin")
    # The cache lives in the request memory, which the runtime's generator owns: here one zeroed allocation per buffer,
    # its pages in order behind its table.
    program.request_memory = []
    for name in manifest["key"]["generation"]["cache"]:
        axis, page = plan.paged[name][:2]
        shape = buffers[name].resolve_shape({})
        memory = torch.zeros(int(np.prod(shape)) * np.dtype(buffers[name].dtype.np).itemsize, dtype=torch.uint8, device="cuda")
        pages = shape[axis] // page
        table = torch.tensor([memory.data_ptr() + i * memory.numel() // pages for i in range(pages)], dtype=torch.int64, device="cuda")
        program.executor.set_external(f"{name}__pages", table.data_ptr(), table.numel() * 8)
        program.request_memory += [memory, table]
    return program


def _python_step(program, position, token):
    """One step of the same program through the Python executor: the position, and the token it embeds (the
    prompt's, or the one the host selected from the previous step's logits), are its only per-step inputs."""
    program.upload_prefix({"position": np.array([position], np.int64), "tokens": np.array([token], np.int64)})
    program.run_once()
    return program.outputs()["logits"].reshape(-1)


def test_cached_qwen3_logits_and_generation(tmp_path, monkeypatch):
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    # Bit-identical replay requires a fixed reduction order, excluding atomic split reductions.
    monkeypatch.setenv("EMMY_REDUCE", "")
    model = qwen3_model(2).half()
    model.config._attn_implementation = "eager"
    with gpu_lock():
        # Pages of 4 tokens: the rotary program writes the cache through its page table and attention reads it to the
        # window through the same table; every other export here keeps the cache flat.
        root = export_model(model, tmp_path / "pack", context_length=8, prefill_size=3, page_tokens=4)
        reference_program = _python_reference(root)
        monkeypatch.setenv("PATH", "/nonexistent")
        model.cuda()
        # Strict reference products use FP32 accumulation, including on Torch versions with split-K defaults.
        from emmy.compiler.backend.correctness import reference_precision

        async def check():
            worker = NativeWorker(executable=executable)
            path = tmp_path / "prompt.bin"
            logits_path = tmp_path / "logits.bin"
            try:
                await worker.run_job({"op": "load_generation", "root": str(root)}, wall_timeout_s=30)
                for capture, prompt in (
                    (False, [1, 2, 3, 4, 5, 6, 7, 8]),
                    (False, [1, 2, 3, 4, 5, 6, 7]),
                    (True, [1, 2, 3, 4, 5, 6]),
                    (None, [8, 9]),
                    (True, [3]),
                    (True, [4, 5, 6, 7]),
                ):
                    np.asarray(prompt, np.int64).tofile(path)
                    await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=30)
                    prefix = []
                    next_token = None
                    selected = []
                    for position in range(8):
                        prefix.append(prompt[position] if position < len(prompt) else next_token)
                        result = await worker.run_job(
                            {
                                "op": "generation_step",
                                "capture": (position >= len(prompt) if capture is None else capture),
                                "logits": str(logits_path),
                            },
                            wall_timeout_s=30,
                        )
                        with torch.no_grad(), reference_precision():
                            expected = model(torch.tensor([prefix], device="cuda")).logits[0, -1].float().cpu().numpy()
                        actual = np.fromfile(logits_path, np.float32)
                        np.testing.assert_array_equal(actual, _python_step(reference_program, position, prefix[-1]).astype(np.float32))
                        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
                        if position >= len(prompt) - 1:
                            (next_token,) = result["tokens"]
                            assert next_token == int(expected.argmax())
                            selected.append(next_token)
                        else:
                            assert result["tokens"] == []
                    # Chunk dispatch advances only valid prompt rows, and the chunk that ends at the prompt's last token
                    # (the six-token prompt's second) generates the first token. Reusing captured graphs across
                    # different tails must neither expose padding nor retain an old cache.
                    await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=30)
                    position = 0
                    chunked = []
                    while position < 8:
                        result = await worker.run_job(
                            {"op": "generation_step", "prefill": True, "capture": bool(capture), "logits": str(logits_path)},
                            wall_timeout_s=30,
                        )
                        rows = 3 if position + 3 == len(prompt) else min(3, len(prompt) - position - 1)
                        expected_position = position + (rows if position < len(prompt) - 1 else 1)
                        assert result["position"] == expected_position
                        position = expected_position
                        if result["tokens"]:
                            prefix = prompt + chunked
                            with torch.no_grad(), reference_precision():
                                expected = model(torch.tensor([prefix], device="cuda")).logits[0, -1].float().cpu().numpy()
                            actual = np.fromfile(logits_path, np.float32)
                            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
                            chunked += result["tokens"]
                    assert chunked == selected
                    output = tmp_path / "generated.bin"
                    result = await worker.run_job(
                        {
                            "op": "generate",
                            "prompt": str(path),
                            "max_new_tokens": 8 - len(prompt),
                            "capture": bool(capture),
                            "output": str(output),
                        },
                        wall_timeout_s=30,
                    )
                    assert np.fromfile(output, np.int64).tolist() == selected[:-1]
                    # One time per token, since the request started: never decreasing.
                    assert len(result["token_ms"]) == len(selected) - 1 and result["token_ms"] == sorted(result["token_ms"])
                # Same seed resets the random stream, including when a graph survives requests.
                sampled = []
                for capture, seed in ((False, 81), (True, 81), (True, 19), (True, 81)):
                    await worker.run_job(
                        {
                            "op": "generate",
                            "prompt": str(path),
                            "max_new_tokens": 4,
                            "capture": capture,
                            "output": str(output),
                            "sampling": {"temperature": 1.5, "top_p": 0.9, "seed": seed},
                        },
                        wall_timeout_s=30,
                    )
                    sampled.append(np.fromfile(output, np.int64).tolist())
                assert sampled[0] == sampled[1] == sampled[3]
                assert sampled[2] != sampled[0]
                manifest_path = root / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["key"]["generation"]["eos_ids"] = [selected[0]]
                manifest_path.write_text(json.dumps(manifest))
                await worker.run_job({"op": "load_generation", "root": str(root)}, wall_timeout_s=30)
                for budget in (0, 3):
                    await worker.run_job(
                        {"op": "generate", "prompt": str(path), "max_new_tokens": budget, "capture": True, "output": str(output)},
                        wall_timeout_s=30,
                    )
                    assert np.fromfile(output, np.int64).tolist() == ([selected[0]] if budget else [])
                with pytest.raises(RuntimeError, match="stopped|context|no started generation"):
                    await worker.run_job({"op": "generation_step", "capture": True}, wall_timeout_s=30)
            finally:
                await worker.aclose()

        asyncio.run(check())


def test_cached_qwen3_5_carries_state_across_steps_and_resets(tmp_path, monkeypatch):
    """The Gated DeltaNet plan's gate on a tiny two-layer Qwen3.5 text model, one layer of each
    type: logits match transformers at prompt lengths 1, 16, 17 and 65, a second request after a
    reset equals the first, and capture on and off select the same tokens.

    Sequential prefill only. The Gated DeltaNet program is the plugin's one-row twin of the lane's
    hybrid, so it compiles from the lane golden's cuts: without them it is one kernel that runs as
    one thread block and recomputes the chunk's triangular solve per output element, past the
    worker's step deadline. The chunk rule for state is a runtime unit test."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    monkeypatch.setenv("EMMY_REDUCE", "")
    context, decode_steps = 80, 4
    model = qwen3_5_model(max_position_embeddings=context).half()
    model.config._attn_implementation = "eager"
    with gpu_lock():
        with evidence_scope(strict=False):
            root = export_model(model, tmp_path / "pack", context_length=context, prefill_size=1)
        manifest = json.loads((root / "manifest.json").read_text())
        generation = manifest["key"]["generation"]
        assert generation["state"] == {"layer0.state": "layer0.state_next", "layer0.history": "layer0.history_next"}
        assert generation["cache"] == ["layer1.keys", "layer1.values"]
        monkeypatch.setenv("PATH", "/nonexistent")

        def reference(prefix):
            # On the CPU: transformers' Gated DeltaNet fast path would build Triton kernels, which
            # the hidden PATH forbids, and the tiny model needs no card.
            with torch.no_grad():
                return model(torch.tensor([prefix])).logits[0, -1].float().numpy()

        async def check():
            worker = NativeWorker(executable=executable)
            path, logits_path, output = tmp_path / "prompt.bin", tmp_path / "logits.bin", tmp_path / "generated.bin"
            try:
                await worker.run_job({"op": "load_generation", "root": str(root)}, wall_timeout_s=60)
                for length in (1, 16, 17, 65):
                    prompt = [(7 * i + length) % 64 for i in range(length)]
                    np.asarray(prompt, np.int64).tofile(path)
                    runs = []
                    for capture in (False, True, False):
                        await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=60)
                        prefix, logits, tokens = list(prompt), [], []
                        for position in range(length + decode_steps):
                            result = await worker.run_job(
                                {"op": "generation_step", "capture": capture, "logits": str(logits_path)}, wall_timeout_s=60
                            )
                            assert result["position"] == position + 1
                            if position + 1 < length:
                                assert result["tokens"] == []
                                continue
                            actual = np.fromfile(logits_path, np.float32)
                            np.testing.assert_allclose(actual, reference(prefix), rtol=1e-3, atol=1e-3)
                            assert result["tokens"] == [int(actual.argmax())]
                            logits.append(actual)
                            tokens += result["tokens"]
                            prefix += result["tokens"]
                        runs.append((np.stack(logits), tokens))
                    # Captured and not: the same tokens. A request after a reset equals the first,
                    # bit for bit where the same program ran.
                    assert runs[1][1] == runs[0][1]
                    np.testing.assert_array_equal(runs[2][0], runs[0][0])
                    await worker.run_job(
                        {"op": "generate", "prompt": str(path), "max_new_tokens": decode_steps, "capture": True, "output": str(output)},
                        wall_timeout_s=60,
                    )
                    assert np.fromfile(output, np.int64).tolist() == runs[0][1][:decode_steps]
            finally:
                await worker.aclose()

        asyncio.run(check())


@pytest.mark.parametrize(("experts_gpu", "prefill_size"), [(None, 2), (4, 2), (1, 2), (None, 8), (4, 8), (1, 8), (7, 8)])
def test_cached_qwen3_5_moe_routes_like_transformers(tmp_path, monkeypatch, experts_gpu, prefill_size):
    """Native MoE's gate on a tiny Qwen3.5-MoE whose two full-attention layers each carry eight
    routed experts (two per token) and the gated shared expert: every logit matches transformers'
    and every greedy token is its own, through sequential and chunked prefill, with capture on and
    off; a request after a reset repeats the first. A two-row chunk runs the fixed-slot program once over
    all its rows, and the four-token prompt's second chunk ends at its last token and generates the
    first; an eight-row chunk's picks outnumber the blocks they fill, so it runs its experts in blocks of one
    expert. The device holds every expert, or four or one of them per layer: then the pager
    moves the experts the router picks into the slots, and with one slot the other picks are read
    in place from host memory. With seven the eight-row chunk stages its experts: two are resident, two
    slots serve decode and the six off the device are copied ahead of each expert launch. The experts
    are wide, so they dominate the worker's memory, and the host holds them once: the heap keeps no
    copy, and the load's peak never passes through one.

    The layers are attention only: without evidence a Gated DeltaNet layer's kernels take minutes
    to compile (the dense Qwen3.5 gate above), and a MoE layer's routed half is the same programs
    after either mixer. Fast math is off: the logits are held to transformers' at 1e-3."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    monkeypatch.setenv("EMMY_REDUCE", "")
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    if experts_gpu is not None:
        monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(experts_gpu))
    context = 10
    model = qwen3_5_moe_model(max_position_embeddings=context, layer_types=["full_attention"] * 2, moe_intermediate_size=16384).half()
    model.config._attn_implementation = "eager"
    experts = sum(t.nbytes for layer in model.model.layers for t in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj))
    with gpu_lock():
        root = export_model(model, tmp_path / "pack", context_length=context, prefill_size=prefill_size)
        monkeypatch.setenv("PATH", "/nonexistent")

        def reference(prefix):
            with torch.no_grad():
                return model(torch.tensor([prefix])).logits[0, -1].float().numpy()

        async def check():
            worker = NativeWorker(executable=executable)
            path, logits_path = tmp_path / "prompt.bin", tmp_path / "logits.bin"
            try:
                await worker.run_job({"op": "load_generation", "root": str(root)}, wall_timeout_s=60)
                if experts_gpu is not None:
                    status = (line.split(":") for line in (Path("/proc") / str(worker._proc.pid) / "status").read_text().splitlines())
                    memory = {key: int(value.split()[0]) * 1024 for key, value in status if key in ("VmHWM", "VmRSS", "RssAnon")}
                    assert memory["RssAnon"] < experts / 2 and memory["VmHWM"] - memory["VmRSS"] < experts / 2, memory
                for prompt in ([3], [5, 1, 4, 1, 5, 9, 2], [3, 1, 4, 1]):
                    np.asarray(prompt, np.int64).tofile(path)
                    runs = []
                    for capture, prefill in ((False, False), (True, False), (False, False), (True, True)):
                        await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=60)
                        prefix, logits = list(prompt), []
                        while len(prefix) < context:
                            step = {"op": "generation_step", "prefill": prefill, "capture": capture, "logits": str(logits_path)}
                            result = await worker.run_job(step, wall_timeout_s=60)
                            if not result["tokens"]:
                                continue
                            actual, expected = np.fromfile(logits_path, np.float32), reference(prefix)
                            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
                            assert result["tokens"] == [int(expected.argmax())]
                            logits.append(actual)
                            prefix += result["tokens"]
                        runs.append((prefix, np.stack(logits)))
                    # The same tokens every way; the same program after a reset, the same logits bit for bit.
                    assert runs[0][0] == runs[1][0] == runs[2][0] == runs[3][0]
                    np.testing.assert_array_equal(runs[2][1], runs[0][1])
            finally:
                await worker.aclose()

        asyncio.run(check())


@pytest.mark.parametrize(
    ("layer_types", "dtype", "prefill_size", "experts_gpu"),
    [
        (["full_attention"] * 2, torch.bfloat16, 3, None),
        (["linear_attention", "full_attention"], torch.float16, 4, None),
        (["full_attention"] * 2, torch.bfloat16, 3, 7),
    ],
    ids=["attention", "gdn", "paged-experts"],
)
def test_drafted_generation_keeps_greedy_tokens(tmp_path, monkeypatch, layer_types, dtype, prefill_size, experts_gpu):
    """Speculative decoding's gate on a tiny Qwen3.5 and a one-layer multi-token-prediction head drafting two tokens:
    at temperature zero the verify steps generate transformers' greedy tokens, the same pack's with the drafter left
    unloaded, captured or not, through chunked prefill, which writes the drafter's cache too. The eight-token prompt and
    the nine-token one, the eight and its first greedy token, cover both ends of a prompt: with attention layers and
    3-row chunks the nine-token prompt ends at its third chunk, which generates the first token, and the eight-token one
    leaves its last token to a verify step; with the Gated DeltaNet layer, whose carried state takes a chunk of prompt
    tokens only, and 4-row chunks the eight-token prompt ends at its second chunk and the nine-token one leaves its last
    token to a verify step. The head drafts the target's own pick again, so once the target repeats one token every
    draft stands and a step generates three tokens; before, a step takes one draft or none. Each step's logits are its
    tokens' rows. At positive temperature every step decodes one token. With a Gated DeltaNet layer, a verify step
    keeps the state after each of its rows and the next step continues from the one after its last accepted row; its
    programs (one row, the 4-row chunk, the 3-row verify) are twins of the lane's hybrid, so they compile from the lane
    golden's cuts. With MoE layers paged at seven of eight experts, the slots hold a verify step's six picks; that
    model never repeats a token, so no draft stands, and every step is still a verify step over three rows."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    from emmy.serving.native.prepare import load_drafter
    from tests.serving.helpers import add_mtp_head

    monkeypatch.setenv("EMMY_REDUCE", "")
    monkeypatch.setenv("EMMY_GEN_M1_TIER", "0")
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "4")
    context, new = 48, 24
    if experts_gpu is None:
        model = qwen3_5_model(max_position_embeddings=context, layer_types=layer_types).to(dtype)
    else:
        monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(experts_gpu))
        model = qwen3_5_moe_model(max_position_embeddings=context, layer_types=layer_types).to(dtype)
    model.config._attn_implementation = "eager"
    model.save_pretrained(tmp_path / "checkpoint")
    add_mtp_head(tmp_path / "checkpoint", repeats=True)
    drafter, _ = load_drafter(str(tmp_path / "checkpoint"), None, model, 2)
    with gpu_lock():
        with evidence_scope(strict=False):
            root = export_model(model, tmp_path / "pack", context_length=context, prefill_size=prefill_size, drafter=drafter)
        monkeypatch.setenv("PATH", "/nonexistent")

        async def run(prompt, draft, capture, temperature=0.0):
            worker = NativeWorker(executable=executable)
            path, logits = tmp_path / "prompt.bin", tmp_path / "logits.bin"
            np.asarray(prompt, np.int64).tofile(path)
            try:
                await worker.run_job({"op": "load_generation", "root": str(root), "draft": draft}, wall_timeout_s=60)
                sampling = {"temperature": temperature, "top_p": 1.0, "seed": 3}
                await worker.run_job({"op": "start_generation", "prompt": str(path), "sampling": sampling}, wall_timeout_s=60)
                tokens, steps = [], []
                while len(tokens) < new:
                    step = {"op": "generation_step", "prefill": True, "capture": capture, "logits": str(logits)}
                    result = await worker.run_job(step, wall_timeout_s=60)
                    if result["tokens"]:
                        rows = np.fromfile(logits, np.float32).reshape(len(result["tokens"]), -1)
                        if temperature == 0:
                            assert rows.argmax(axis=1).tolist() == result["tokens"]
                        steps.append(len(result["tokens"]))
                        tokens += result["tokens"]
                return tokens[:new], steps
            finally:
                await worker.aclose()

        def continuation(prompt):
            with torch.no_grad():
                return model.generate(torch.tensor([prompt]), max_new_tokens=new, do_sample=False)[0, len(prompt) :].tolist()

        eight = [5, 6, 7, 5, 6, 7, 5, 6]
        for prompt in (eight, [*eight, continuation(eight)[0]]):
            greedy = continuation(prompt)
            plain, steps = asyncio.run(run(prompt, False, True))
            assert plain == greedy and set(steps) == {1}
            for capture in (True, False):
                drafted, steps = asyncio.run(run(prompt, True, capture))
                assert drafted == greedy and (experts_gpu is not None or (steps[-1] == 3 and len(steps) < new))
            sampled = [asyncio.run(run(prompt, draft, True, temperature=0.8)) for draft in (False, True)]
            assert sampled[0] == sampled[1] and set(sampled[1][1]) == {1}


def test_nvfp4_head_checkpoint_exports_its_w4a4_head(tmp_path, monkeypatch):
    """An NVFP4 output head stored with its activation's calibrated scale, as NVIDIA's Qwen3.8-27B stores it, exports
    W4A4 into every program that runs it: the one-token step, the prefill chunks and the verify step, at its three rows
    and at each draft's one. Each binds the head's codes and the stored activation scale, never a decoded head, and
    drafting keeps the greedy tokens. The logits are checked only for gross errors: at this size a trunk difference
    of one rounding flips an activation code now and then, which moves a row by up to ~10%, as far as the uncoded
    head sits; the head's numerics are pinned where both sides code the same rows (``test_coded_head.py``)."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    from emmy.compiler.backend.correctness import reference_precision
    from emmy.compiler.backend.plan import plan_from_dict
    from emmy.serving.native.prepare import load_drafter, load_model
    from tests.serving.helpers import add_mtp_head, nvfp4_head_checkpoint, static_fp4

    monkeypatch.setenv("EMMY_GEN_M1_TIER", "0")
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "4")
    context, new, input_scale = 24, 8, 0.002
    model = qwen3_5_model(max_position_embeddings=context, layer_types=["full_attention"] * 2).to(torch.bfloat16)
    model.config._attn_implementation = "eager"
    model.save_pretrained(tmp_path / "ckpt")
    add_mtp_head(tmp_path / "ckpt", repeats=True)
    nvfp4_head_checkpoint(model, tmp_path / "ckpt", input_scale=input_scale)
    twin, ckpt = load_model(str(tmp_path / "ckpt"))
    drafter, ckpt = load_drafter(str(tmp_path / "ckpt"), None, twin, 2, ckpt)
    with gpu_lock():
        with evidence_scope(strict=False):
            root = export_model(twin, tmp_path / "pack", context_length=context, prefill_size=3, ckpt=ckpt, drafter=drafter)
    manifest = json.loads((root / "manifest.json").read_text())
    assert {"decode", "verify"} <= set(manifest["programs"]) and any(name.startswith("prefill") for name in manifest["programs"])
    vocab, hidden = model.config.vocab_size, model.config.hidden_size
    for name, path in manifest["programs"].items():
        plan = plan_from_dict(json.loads((root / path).read_text()))
        head = {b.name: b for b in plan.buffers if b.role == "constant" and b.name.startswith("head.")}
        shapes = {(b.dtype.name, tuple(b.resolve_shape({}))) for b in head.values()}
        assert ("f4e2m1x2", (vocab, hidden // 2)) in shapes, f"{name} runs no coded head"
        assert not any(dtype in ("bf16", "f32") and shape == (vocab, hidden) for dtype, shape in shapes), f"{name} binds a decoded head"
        scalars = {
            float(np.fromfile(root / manifest["bindings"][name][n], np.float32)[0])
            for n, b in head.items()
            if b.dtype.name == "f32" and int(np.prod(b.resolve_shape({}))) == 1
        }
        assert {np.float32(input_scale), np.float32(1) / np.float32(input_scale)} <= scalars, f"{name} codes no rows"
    model.cuda()
    weight = model.lm_head.weight.detach().float().cpu().numpy()

    def reference(prefix):
        with torch.no_grad(), reference_precision():
            row = model.model(torch.tensor([prefix], device="cuda")).last_hidden_state[0, -1]
        return static_fp4(row.float().cpu().numpy(), input_scale) @ weight.T

    async def run(prompt, draft):
        worker = NativeWorker(executable=executable)
        path, logits = tmp_path / "prompt.bin", tmp_path / "logits.bin"
        np.asarray(prompt, np.int64).tofile(path)
        try:
            await worker.run_job({"op": "load_generation", "root": str(root), "draft": draft}, wall_timeout_s=60)
            await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=60)
            tokens = []
            while len(tokens) < new:
                step = {"op": "generation_step", "prefill": True, "capture": False, "logits": str(logits)}
                result = await worker.run_job(step, wall_timeout_s=60)
                rows = np.fromfile(logits, np.float32).reshape(len(result["tokens"]), -1) if result["tokens"] else ()
                for row, token in zip(rows, result["tokens"], strict=True):
                    assert _logit_errors(row, reference(prompt + tokens))["relative_l2_error"] < 0.25
                    tokens.append(token)
            return tokens[:new]
        finally:
            await worker.aclose()

    prompt = [5, 6, 7, 5, 6, 7, 5, 6]
    assert asyncio.run(run(prompt, True)) == asyncio.run(run(prompt, False))


# Per-position absolute budgets and per-prompt RMS comparison, fixed before the
# held-out cases below. FP32 uses the same FP16-rounded weights. The qualification
# report retains the failed exploratory per-position comparison contract.
FULL_MODEL_ERROR = 2e-2
REFERENCE_ERROR_FACTOR = 2.0
CHECKPOINT_CASES = (
    ("france", "The capital of France is", None, 15, False),
    ("arithmetic", "2 + 2 =", None, 15, True),
    ("explanation", "Explain why the sky appears blue in one sentence.", None, 16, False),
    ("code", 'def square(x):\n    """Return x squared."""\n    return', None, 16, True),
    ("german", "Translate to English: Der kleine Hund wartet vor der Tür.", None, 16, True),
    ("json", 'Return JSON with keys "name" and "count" for three apples:', None, 16, False),
    ("long", "The observatory records stars, planets, and comets every clear night. ", 127, 16, True),
    ("boundary", "A library stores books on history, science, art, and travel. ", 240, 16, True),
    ("heldout_spanish", "Translate to English: La estación está cerca del río.", None, 24, True),
    ("heldout_math", "A box has 7 red balls and 5 blue balls. How many balls are in the box?", None, 24, False),
    ("heldout_code", "def is_even(number):\n    return", None, 24, True),
    ("heldout_context", "The train crosses a bridge and stops beside a quiet village. ", 128, 24, True),
    ("context_1024", "The garden has a pond, a wooden bench, and a path lined with trees. ", 1008, 16, False),
    ("context_4096", "The museum catalog describes paintings, pottery, maps, and tools from different centuries. ", 4080, 16, True),
    # Held out until the FP32 attention-intermediate fix and its independent regression were committed.
    ("heldout_attention", "Why does an ice cube float in water? Give a brief explanation.", None, 24, True),
    ("heldout_context_4096", "The coastal survey records tides, winds, water temperatures, and seabird sightings. ", 4080, 16, False),
    # Selected after the rotary precision fix; also qualifies Python dispatch beyond its old shared-memory limit.
    ("heldout_rotary_context", "The field notebook lists soil samples, rainfall, seed counts, and flowering dates. ", 496, 16, True),
    # Fixed after distinguishing whole-prompt RMS from the much shorter chunked output window.
    ("heldout_prefill_tail", "The laboratory log records sample weights, temperatures, and observation times. ", 1007, 24, True),
    ("heldout_prefill_long", "The archive contains letters, photographs, shipping records, and handwritten notes. ", 4080, 16, False),
)


def test_fp8_checkpoint_exports_its_coded_trunk(tmp_path):
    """A dynamic block-FP8 checkpoint exports onto the checkpoint-sourced lane: the pack carries the
    trunk's e4m3 codes, never decoded weights, and every step computes what the dequantized model
    does — through a prefill chunk as well as the one-token program."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    from emmy.compiler.backend.plan import plan_from_dict
    from emmy.serving.native.prepare import load_model
    from tests.serving.helpers import fp8_block_checkpoint

    model = qwen3_model(2).half()
    model.config._attn_implementation = "eager"
    fp8_block_checkpoint(model, tmp_path / "ckpt")  # the model now holds the values the checkpoint stores
    twin, ckpt = load_model(str(tmp_path / "ckpt"))
    with gpu_lock():
        root = export_model(twin, tmp_path / "pack", context_length=8, prefill_size=3, ckpt=ckpt)
    manifest = json.loads((root / "manifest.json").read_text())

    def weights(module):
        return sum(m.weight.numel() for m in module.modules() if isinstance(m, torch.nn.Linear))

    layers = model.model.layers
    # Every trunk weight a program runs is in the pack as its e4m3 code, so none was bound decoded.
    for name in ("decode", "prefill3"):
        plan = plan_from_dict(json.loads((root / manifest["programs"][name]).read_text()))
        coded = [b for b in plan.buffers if b.role == "constant" and b.dtype.name == "f8e4m3"]
        assert sum(int(np.prod(b.resolve_shape({}))) for b in coded) == weights(layers)
    _computes_the_dequantized_model(model, root, executable, tmp_path)


@pytest.mark.parametrize(
    "experts_gpu,dtype", [(None, torch.float16), (4, torch.float16), (4, torch.bfloat16)], ids=["resident", "paged", "paged-bf16"]
)
def test_fp8_moe_checkpoint_exports_its_coded_experts(tmp_path, monkeypatch, experts_gpu, dtype):
    """A dynamic block-FP8 Qwen3.5-MoE checkpoint exports its routed experts as the plugin's
    fixed-slot program reads them, streamed from the shards: E-stacked e4m3 codes beside their block
    scales, decoded in-graph. On the card they are constants of the step; four of eight per layer,
    codes and scales alike are the pack's pages. Every step computes what the dequantized model
    does, through a prefill chunk as well as the one-token program. Two attention layers, as in the
    FP16 MoE gate above. A BF16 checkpoint exports in BF16, as the plugin serves it."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    from emmy.compiler.backend.plan import plan_from_dict
    from emmy.serving.native.prepare import load_model
    from tests.serving.helpers import fp8_block_checkpoint

    if experts_gpu is not None:
        monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(experts_gpu))
    model = qwen3_5_moe_model(max_position_embeddings=8, layer_types=["full_attention"] * 2).to(dtype)
    model.config._attn_implementation = "eager"
    fp8_block_checkpoint(model, tmp_path / "ckpt")
    twin, ckpt = load_model(str(tmp_path / "ckpt"))
    assert twin.dtype == dtype
    with gpu_lock():
        root = export_model(twin, tmp_path / "pack", context_length=8, prefill_size=3, ckpt=ckpt)
    manifest = json.loads((root / "manifest.json").read_text())
    plan = plan_from_dict(json.loads((root / manifest["programs"]["decode"]).read_text()))
    inputs = [f"layer{i}.{n}{part}" for i in range(2) for n in ("w_gate_up", "w_down") for part in ("", "_scale")]
    buffers = {b.name: b for b in plan.buffers}
    assert [buffers[name].dtype.name for name in inputs] == ["f8e4m3", "f32"] * 4
    assert buffers["layer0.xn"].dtype.name == {torch.float16: "f16", torch.bfloat16: "bf16"}[dtype]
    assert set(manifest.get("pages", ())) == (set() if experts_gpu is None else set(inputs))
    # The reference rounds its logits to the model dtype; BF16 keeps 8 bits of precision, FP16 11.
    _computes_the_dequantized_model(model, root, executable, tmp_path, tolerance=1e-3 if dtype == torch.float16 else 8e-3)


def _computes_the_dequantized_model(model, root, executable, tmp_path, tolerance=1e-3):
    """Every logit and greedy token of the pack at ``root`` is the eager model's, within ``tolerance``,
    through the one-token program and through prefill chunks."""
    from emmy.compiler.backend.correctness import reference_precision

    model.cuda()

    async def check():
        worker = NativeWorker(executable=executable)
        path, logits_path = tmp_path / "prompt.bin", tmp_path / "logits.bin"
        try:
            await worker.run_job({"op": "load_generation", "root": str(root)}, wall_timeout_s=30)
            for prefill, prompt in ((False, [1, 2, 3, 4, 5]), (True, [6, 7, 8, 9])):
                np.asarray(prompt, np.int64).tofile(path)
                await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=30)
                generated = []
                while len(prompt) + len(generated) < 8:
                    result = await worker.run_job(
                        {"op": "generation_step", "prefill": prefill, "capture": False, "logits": str(logits_path)}, wall_timeout_s=30
                    )
                    if not result["tokens"]:
                        continue
                    with torch.no_grad(), reference_precision():
                        expected = model(torch.tensor([prompt + generated], device="cuda")).logits[0, -1].float().cpu().numpy()
                    np.testing.assert_allclose(np.fromfile(logits_path, np.float32), expected, rtol=tolerance, atol=tolerance)
                    assert result["tokens"] == [int(expected.argmax())]
                    generated += result["tokens"]
        finally:
            await worker.aclose()

    asyncio.run(check())


def _logit_errors(actual, expected):
    def probabilities(values):
        values = values.astype(np.float64)
        exponentials = np.exp(values - values.max())
        return exponentials / exponentials.sum()

    return {
        "max_absolute_error": float(np.max(np.abs(actual - expected))),
        "relative_l2_error": float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
        "probability_tv": float(np.abs(probabilities(actual) - probabilities(expected)).sum() / 2),
    }


@pytest.mark.parametrize("name,text,prompt_length,decode_steps,capture", CHECKPOINT_CASES, ids=[case[0] for case in CHECKPOINT_CASES])
@pytest.mark.parametrize("prefill", [False, True], ids=["sequential", "chunked"])
def test_checkpoint_logits_and_completions(request, tmp_path, monkeypatch, name, text, prompt_length, decode_steps, capture, prefill):
    import copy

    checkpoint = request.config.getoption("--native-checkpoint")
    artifact = request.config.getoption("--native-artifact")
    if not checkpoint or not artifact:
        pytest.skip("pass local --native-checkpoint and --native-artifact to qualify a checkpoint")
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.fail("checkpoint qualification requires the native worker")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from emmy.compiler.backend.correctness import reference_precision

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16, attn_implementation="eager", local_files_only=True).eval()
    precise = copy.deepcopy(model).float()
    prompt = tokenizer.encode(text)
    if prompt_length is not None:
        prompt = (prompt * ((prompt_length + len(prompt) - 1) // len(prompt)))[:prompt_length]
    with gpu_lock():
        model.cuda()
        precise.cuda()
        # Include a longer cache history in exact dispatcher parity, exercising dynamic shared memory.
        reference_program = (
            _python_reference(artifact) if not prefill and name in ("france", "arithmetic", "heldout_rotary_context") else None
        )
        monkeypatch.setenv("PATH", "/nonexistent")
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

        async def check():
            worker = NativeWorker(executable=executable)
            path, logits_path = tmp_path / "prompt.bin", tmp_path / "logits.bin"
            measurements = []
            precise_outputs = []
            try:
                await worker.run_job({"op": "load_generation", "root": artifact}, wall_timeout_s=60)
                np.asarray(prompt, np.int64).tofile(path)
                await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=30)
                prefix, next_token, past, precise_past = [], None, None, None
                native_position = 0
                for position in range(len(prompt) + decode_steps):
                    prefix.append(prompt[position] if position < len(prompt) else next_token)
                    if position == native_position:
                        result = await worker.run_job(
                            {"op": "generation_step", "capture": capture, "prefill": prefill, "logits": str(logits_path)},
                            wall_timeout_s=30,
                        )
                        native_position = result["position"]
                    with torch.no_grad(), reference_precision():
                        ids = torch.tensor([[prefix[-1]]], device="cuda")
                        reference = model(ids, past_key_values=past, use_cache=True)
                        past = reference.past_key_values
                        expected = reference.logits[0, -1].float().cpu().numpy()
                        accurate = precise(ids, past_key_values=precise_past, use_cache=True)
                        precise_past = accurate.past_key_values
                        fp32 = accurate.logits[0, -1].cpu().numpy()
                    if prefill and position < len(prompt) - 1:
                        continue
                    if prefill:
                        precise_outputs.append(fp32)
                    actual = np.fromfile(logits_path, np.float32)
                    if reference_program is not None:
                        np.testing.assert_array_equal(actual, _python_step(reference_program, position, prefix[-1]).astype(np.float32))
                    assert np.isfinite(actual).all() and np.isfinite(expected).all() and np.isfinite(fp32).all()
                    native_error, reference_error = _logit_errors(actual, fp32), _logit_errors(expected, fp32)
                    measurements.append(
                        {
                            "case": name,
                            "position": position,
                            "capture": capture,
                            "prefill": prefill,
                            "prompt_length": len(prompt),
                            "native_fp32": native_error,
                            "hf_fp32": reference_error,
                            "native_fp16": _logit_errors(actual, expected),
                            "python_native_equal": True if reference_program is not None else None,
                            "native_token": int(actual.argmax()),
                            "reference_token": int(expected.argmax()),
                            "fp32_token": int(fp32.argmax()),
                            "reference_margin": float(np.sort(expected)[-1] - np.sort(expected)[-2]),
                            "fp32_margin": float(np.sort(fp32)[-1] - np.sort(fp32)[-2]),
                            "strict_close": bool(np.allclose(actual, expected, rtol=1e-3, atol=1e-3)),
                            "full_model_close": bool(np.allclose(actual, expected, rtol=2e-2, atol=2e-2)),
                        }
                    )
                    if position % 64 == 0 or position + 1 == len(prompt) + decode_steps:
                        (tmp_path / "measurements.json").write_text(json.dumps(measurements, indent=2))
                    if result["tokens"]:
                        (next_token,) = result["tokens"]
                        assert next_token == int(actual.argmax())
                if prefill:
                    # Teacher-force the exact observed prefix through one-token execution. A chunk
                    # exposes no intermediate prompt logits, so its shorter RMS window must also
                    # be compared with the baseline on that same window, not the old whole prompt.
                    np.asarray(prefix, np.int64).tofile(path)
                    await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=30)
                    for position in range(len(prefix)):
                        await worker.run_job({"op": "generation_step", "capture": capture, "logits": str(logits_path)}, wall_timeout_s=30)
                        if position >= len(prompt) - 1:
                            index = position - len(prompt) + 1
                            baseline = np.fromfile(logits_path, np.float32)
                            measurements[index]["sequential_fp32"] = _logit_errors(baseline, precise_outputs[index])
                    (tmp_path / "measurements.json").write_text(json.dumps(measurements, indent=2))
                # Experimental acceptance budgets, not a theorem about FP16. A per-prompt
                # RMS comparison avoids unstable ratios at nearly exact reference positions;
                # the absolute per-position limits still prohibit hiding an outlier in a mean.
                for row in measurements:
                    for metric in ("relative_l2_error", "probability_tv"):
                        assert row["native_fp32"][metric] <= FULL_MODEL_ERROR, row
                    assert row["native_token"] in (row["reference_token"], row["fp32_token"]), row
                for metric in ("relative_l2_error", "probability_tv"):
                    native_rms = np.sqrt(np.mean([row["native_fp32"][metric] ** 2 for row in measurements]))
                    reference_rms = np.sqrt(np.mean([row["hf_fp32"][metric] ** 2 for row in measurements]))
                    sequential_rms = np.sqrt(np.mean([row["sequential_fp32"][metric] ** 2 for row in measurements])) if prefill else 0
                    assert native_rms <= max(REFERENCE_ERROR_FACTOR * reference_rms, np.finfo(np.float16).eps, sequential_rms), (
                        name,
                        metric,
                        native_rms,
                        reference_rms,
                        sequential_rms,
                    )
                if prompt_length is not None and prompt_length >= 1008:
                    # A short request after a full cache must see only its own overwritten prefix.
                    np.asarray(prompt[:3], np.int64).tofile(path)
                    await worker.run_job({"op": "start_generation", "prompt": str(path)}, wall_timeout_s=30)
                    for _ in range(3):
                        reset = await worker.run_job({"op": "generation_step", "capture": True}, wall_timeout_s=30)
                    with torch.no_grad(), reference_precision():
                        expected = model(torch.tensor([prompt[:3]], device="cuda")).logits[0, -1]
                    assert reset["tokens"] == [int(expected.argmax())]
            finally:
                await worker.aclose()

        asyncio.run(check())


def test_a_step_attends_through_its_window_ranges_program(tmp_path, monkeypatch):
    """Each range of windows attends through its own program, priced at its window: the step holds every layer's
    attention once per range, each launch running only in its range, and a step gives the model's logits at a window
    of either range. The boundary sits at the second window here, so a short context reaches both."""
    from emmy.compiler.backend.correctness import reference_precision
    from emmy.serving.native.prepare import WINDOW

    monkeypatch.setattr("emmy.serving.native.prepare.WINDOW_RANGES", (("", 1, 4096), ("-long", 8192, 131072)))
    model = qwen3_5_model(max_position_embeddings=8192, layer_types=["full_attention"] * 2).half()
    model.config._attn_implementation = "eager"
    with gpu_lock():
        with evidence_scope(strict=False):
            root = export_model(model, tmp_path / "pack", context_length=8192, prefill_size=1)
        program = _python_reference(root)
        ranges = [launch.size_range for launch in program.plan.launches if launch.size_range]
        assert sorted(set(ranges)) == [(WINDOW, 1, 8191), (WINDOW, 8192, 8192)] and len(ranges) % 2 == 0
        prompt = [5, 9, 2, 7, 1, 3]
        for position, token in enumerate(prompt):
            program.set_sym_values({WINDOW: 4096})
            short = _python_step(program, position, token)
        # The same step again at the long range's window rewrites the same cache row and reads the same positions.
        program.set_sym_values({WINDOW: 8192})
        long = _python_step(program, len(prompt) - 1, prompt[-1])
        model.cuda()
        with torch.no_grad(), reference_precision():
            expected = model(torch.tensor([prompt], device="cuda")).logits[0, -1].float().cpu().numpy()
    np.testing.assert_allclose(short, expected, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(long, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cache", ["float16", "float8_e4m3fn", "near_tie"])
def test_attention_reads_only_the_written_cache_prefix(cache):
    """The compiled attention reads the cache to the window the runtime sets and masks every position past the current
    one on the device, so the unwritten rest of the cache — poisoned here with large finite values — never reaches the
    output, at both ends of the context and at a window past the current position alike."""
    import inspect

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.trace.torch import trace_module
    from emmy.serving.native.prepare import WINDOW, attend_module

    heads, kv, d, context = 4, 2, 128, 4096
    dtype = torch.float8_e4m3fn if cache == "float8_e4m3fn" else torch.float16
    rng = np.random.default_rng(19)
    query = torch.from_numpy(rng.normal(size=(1, heads * d)).astype(np.float32)).half()
    # The keys and values, token-major, as the cache stores them.
    stored = torch.from_numpy(rng.normal(size=(2, context, kv, d)).astype(np.float32)).to(dtype)
    if cache == "near_tie":
        # QK is about 1024: FP16 score storage would erase a real 0.125 difference.
        query.fill_(1)
        stored[0] = 8
        stored[0, 0, :, 0] += 0.125
        stored[1] = -1
        stored[1, 0] = 1

    def host(t):
        # An FP8 buffer takes its codes; numpy holds no FP8 values.
        return t.view(torch.uint8).numpy() if t.dtype == torch.float8_e4m3fn else t.numpy()

    window = torch.export.Dim(WINDOW, min=1, max=context)
    examples = (torch.zeros(1, heads * d, dtype=torch.float16), torch.zeros(512, kv, d, dtype=dtype), torch.zeros(512, kv, d, dtype=dtype))
    module = attend_module(heads, kv, d, 1, grouped=True)  # the decode step's spelling
    shapes = {n: {0: window} if n in ("keys", "values") else {} for n in inspect.signature(module.forward).parameters}
    compiled = CudaBackend().compile(trace_module(module, (*examples, torch.zeros(1, dtype=torch.int64)), dynamic_shapes=shapes))
    with gpu_lock():
        program = CompiledProgram.build(
            compiled, {"q": query.numpy(), "position": np.array([0], np.int64), "keys": host(stored[0]), "values": host(stored[1])}
        )
        # Ascending and descending lengths catch stale future data after request reset.
        for count in (1, 127, 128, 129, context - 1, context, 2):
            poisoned = stored.clone()
            poisoned[:, count:] = torch.tensor(1e4).to(dtype) if dtype.itemsize == 2 else torch.tensor(448.0).to(dtype)
            # The whole cache, as the runtime allocates it; a step reads its window.
            program.set_sym_values({WINDOW: context})
            program.upload_prefix({"keys": host(poisoned[0]), "values": host(poisoned[1])})
            reference = stored[:, :count].double().numpy()
            group = heads // kv
            kk, vv = (reference[i].transpose(1, 0, 2).repeat(group, axis=0) for i in range(2))
            # Independent float64 attention over the written prefix only; the output is FP16.
            scores = np.einsum("hd,htd->ht", query.reshape(heads, d).double().numpy(), kk) * d**-0.5
            probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            expected = np.einsum("ht,htd->hd", probabilities, vv).astype(np.float16)
            # The window the runtime sets reaches this position at least; the rest of it is masked.
            for span in sorted({count, -(-count // 512) * 512, context}):
                program.set_sym_values({WINDOW: span})
                program.upload_prefix({"position": np.array([count - 1], np.int64)})
                program.run_once()
                actual = program.outputs()[compiled.outputs[0]].reshape(heads, d)
                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    ("layer_types", "experts_gpu"),
    [(["linear_attention", "full_attention"], None), (["full_attention"] * 2, 7)],
    ids=["gdn", "paged-experts"],
)
def test_requests_take_zeroed_regions_and_give_them_back(tmp_path, monkeypatch, layer_types, experts_gpu):
    """Requests on one pack with a drafter, each in a region of one request memory: a request admitted into the
    region another request held generates its tokens alone, since admission zeroes the region (a Gated DeltaNet layer
    would otherwise start from the other request's state); requests admitted side by side and stepped in turn, a
    retired one's region taken by the next, generate their tokens alone, captured or not; and once every request is
    retired the request memory is one free run again and the device holds what it held after the load."""
    executable = shutil.which("emmy-runtime-worker")
    if not executable:
        pytest.skip("build native worker and add it to PATH")
    from emmy.serving.native.prepare import load_drafter
    from tests.serving.helpers import add_mtp_head

    monkeypatch.setenv("EMMY_REDUCE", "")
    monkeypatch.setenv("EMMY_GEN_M1_TIER", "0")
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "4")
    context, new = 48, 12
    if experts_gpu is None:
        model = qwen3_5_model(max_position_embeddings=context, layer_types=layer_types).half()
    else:
        monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(experts_gpu))
        model = qwen3_5_moe_model(max_position_embeddings=context, layer_types=layer_types).to(torch.bfloat16)
    model.config._attn_implementation = "eager"
    model.save_pretrained(tmp_path / "checkpoint")
    add_mtp_head(tmp_path / "checkpoint", repeats=True)
    drafter, _ = load_drafter(str(tmp_path / "checkpoint"), None, model, 2)
    # The lane golden's evidence is the RTX 5090's; elsewhere the tiny Gated DeltaNet verify step runs past the worker's
    # deadline, so that pack loads with its drafter off: the drafter still writes its cache, and nothing drafts.
    draft = experts_gpu is not None
    eight = [5, 6, 7, 5, 6, 7, 5, 6]
    prompts = [eight, [(7 * i + 3) % 64 for i in range(21)], [*eight, 9], [11, 3]]
    with gpu_lock():
        with evidence_scope(strict=False):
            root = export_model(model, tmp_path / "pack", context_length=context, prefill_size=1, drafter=drafter)
        monkeypatch.setenv("PATH", "/nonexistent")

        async def check():
            worker = NativeWorker(executable=executable)
            job = worker.run_job

            async def admit(index, keep=False, temperature=0.0):
                path = tmp_path / f"prompt{index}.bin"
                np.asarray(prompts[index], np.int64).tofile(path)
                sampling = {"temperature": temperature, "top_p": 1.0, "seed": 3}
                started = await job({"op": "start_generation", "prompt": str(path), "sampling": sampling, "keep": keep}, wall_timeout_s=60)
                return started["request"]

            async def step(request, capture):
                result = await job({"op": "generation_step", "prefill": True, "capture": capture, "request": request}, wall_timeout_s=60)
                return result["tokens"]

            async def solo(index, capture=False, temperature=0.0):
                request, tokens = await admit(index, temperature=temperature), []
                while len(tokens) < new:
                    tokens += await step(request, capture)
                return tokens[:new]

            try:
                # One request's region at the whole context: each request takes the region the one before held.
                await job({"op": "load_generation", "root": str(root), "draft": draft}, wall_timeout_s=60)
                region = (await job({"op": "generation_memory"}, wall_timeout_s=60))["free"]
                alone = [await solo(index) for index in range(len(prompts))]
                for index in (1, 0, 3):
                    assert await solo(index, capture=True) == alone[index]
                assert await solo(2, temperature=0.8) == await solo(2, temperature=0.8)
                # Room for three regions: three requests side by side, and a fourth once one is retired.
                await job({"op": "load_generation", "root": str(root), "draft": draft, "memory": 3 * region}, wall_timeout_s=60)
                rest = await job({"op": "generation_memory"}, wall_timeout_s=60)
                assert (rest["free"], rest["runs"]) == (3 * region, 1)
                running = {await admit(index, keep=True): index for index in range(3)}
                assert (await job({"op": "generation_memory"}, wall_timeout_s=60))["free"] == 0
                tokens, turn = {request: [] for request in running}, 0
                while any(len(tokens[request]) < new for request in running):
                    for request in running:
                        if len(tokens[request]) < new:
                            tokens[request] += await step(request, capture=turn % 2 == 0)
                    turn += 1
                    if turn == 3:
                        first = next(iter(running))
                        await job({"op": "retire_generation", "request": first}, wall_timeout_s=60)
                        running.pop(first)
                        admitted = await admit(3, keep=True)
                        running[admitted], tokens[admitted] = 3, []
                for request, index in running.items():
                    assert tokens[request][:new] == alone[index], index
                    await job({"op": "retire_generation", "request": request}, wall_timeout_s=60)
                after = await job({"op": "generation_memory"}, wall_timeout_s=60)
                assert (after["free"], after["runs"], after["device_free"]) == (3 * region, 1, rest["device_free"])
            finally:
                await worker.aclose()

        asyncio.run(check())
