"""``emmy serve`` command construction + flag routing + dry-run (no vllm/GPU)."""

import argparse
import json
import logging
from pathlib import Path

import pytest

from emmy.commands.serve import build_bench_cmd, build_serve_cmd, handle_serve, register_serve_command

MODEL = "Qwen/Qwen3-Embedding-0.6B"


def _parse(argv):
    parser = argparse.ArgumentParser()
    register_serve_command(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


def test_serve_cmd_plugin_defaults():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[])
    assert cmd[:3] == ["vllm", "serve", MODEL]
    assert "--runner" in cmd and "pooling" in cmd
    assert "--enforce-eager" in cmd
    assert '{"architectures": ["EmmyEmbedModel"]}' in cmd
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"
    assert "--gpu-memory-utilization=0.9" in cmd


def test_serve_cmd_stock_drops_plugin_but_keeps_parity():
    cmd = build_serve_cmd(MODEL, stock=True, vllm_args=[])
    assert "--enforce-eager" not in cmd
    assert "--hf-overrides" not in cmd
    assert "pooling" in cmd
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"  # same cap as the plugin → apples-to-apples
    assert "--gpu-memory-utilization=0.9" in cmd


def test_serve_cmd_passthrough_and_max_model_len_override():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--max-model-len", "2048", "--gpu-memory-utilization", "0.8"])
    assert cmd.count("--max-model-len") == 1
    assert cmd[cmd.index("--max-model-len") + 1] == "2048"
    assert "--gpu-memory-utilization=0.9" not in cmd
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.8"


def test_serve_cmd_gpu_memory_utilization_equals_style_override():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--gpu-memory-utilization=0.8"])
    assert "--gpu-memory-utilization=0.9" not in cmd
    assert "--gpu-memory-utilization=0.8" in cmd


def test_serve_cmd_max_model_len_equals_style():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--max-model-len=2048"])
    assert "--max-model-len" not in cmd  # no separate default token added
    assert "--max-model-len=2048" in cmd
    assert "4096" not in cmd


def test_bench_cmd_targets_embeddings():
    cmd = build_bench_cmd(MODEL, port="8123", max_concurrency=8, num_prompts=32, random_input_len=64, seed=7)
    assert cmd[:3] == ["vllm", "bench", "serve"]
    assert cmd[cmd.index("--backend") + 1] == "openai-embeddings"
    assert cmd[cmd.index("--endpoint") + 1] == "/v1/embeddings"
    assert cmd[cmd.index("--base-url") + 1] == "http://localhost:8123"
    assert "--random-output-len" not in cmd


def test_bench_cmd_generate_targets_completions():
    cmd = build_bench_cmd(
        MODEL, port="8123", max_concurrency=8, num_prompts=32, random_input_len=64, seed=7, generate=True, random_output_len=96
    )
    assert cmd[cmd.index("--backend") + 1] == "openai"
    assert cmd[cmd.index("--endpoint") + 1] == "/v1/completions"
    assert cmd[cmd.index("--random-output-len") + 1] == "96"


def test_own_flags_after_model_are_extracted(capsys):
    # The argparse-REMAINDER footgun: everything after MODEL lands in
    # vllm_args, INCLUDING emmy's own flags. They must still be honored
    # (this exact case once exec'd a real server out of a --dry-run test).
    args = _parse(
        ["serve", MODEL, "--runner", "pooling", "--bench", "--dry-run", "--random-input-len", "32", "--gpu-memory-utilization", "0.8"]
    )
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2, out
    assert "--bench" not in out[0] and "--dry-run" not in out[0]
    assert "--gpu-memory-utilization 0.8" in out[0]
    assert "--random-input-len 32" in out[1]  # bench param, not forwarded to serve
    assert "--random-input-len" not in out[0]


def test_verbatim_passthrough_after_double_dash(capsys):
    args = _parse(["serve", MODEL, "--runner", "pooling", "--bench", "--dry-run", "--", "--port", "8222", "--seed", "3"])
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2
    assert out[0].startswith(f"vllm serve {MODEL}")
    assert "--port 8222" in out[0] and "--seed 3" in out[0]
    assert " -- " not in out[0]  # the separator itself is not forwarded
    assert "http://localhost:8222" in out[1]  # bench targets the passthrough port


def test_pinned_revision_splits_off_the_model_id(capsys):
    """``<repo>@<revision>`` is emmy's pin spelling, not vLLM's.

    Leaving the two joined does more than lose the pin: the id resolves nowhere, so every local
    config probe returns ``None`` and each checkpoint special case it feeds — the coded-checkpoint
    unquantized override, the MoE capture cap — silently no-ops. Both the server and the bench
    client must see the bare repo, and the bench client must match what vLLM serves under."""
    args = _parse(["serve", f"{MODEL}@abc123", "--runner", "pooling", "--bench", "--dry-run"])
    handle_serve(args)
    serve_line, bench_line = capsys.readouterr().out.strip().splitlines()
    assert serve_line.startswith(f"vllm serve {MODEL} ")
    assert "--revision abc123" in serve_line
    assert "@abc123 " not in serve_line and not serve_line.endswith("@abc123")
    assert f"--model {MODEL} " in f"{bench_line} " and "@abc123" not in bench_line


def test_explicit_revision_flag_wins_over_the_pin_suffix(capsys):
    args = _parse(["serve", f"{MODEL}@abc123", "--runner", "pooling", "--dry-run", "--revision", "def456"])
    handle_serve(args)
    line = capsys.readouterr().out.strip()
    assert "--revision def456" in line and "abc123" not in line


def test_dry_run_serve_only(capsys):
    args = _parse(["serve", MODEL, "--runner", "pooling", "--dry-run"])
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert "bench" not in out[0]


def test_bench_seed_is_distinct_from_vllm_seed(capsys):
    args = _parse(["serve", MODEL, "--runner", "pooling", "--bench", "--dry-run", "--bench-seed", "9", "--seed", "1"])
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert "--seed 1" in out[0]  # vllm serve gets --seed
    assert "--seed 9" in out[1]  # the bench client gets --bench-seed


def test_child_env_prepends_interpreter_bin_to_path(monkeypatch):
    """The vLLM child gets this interpreter's bin dir at the FRONT of PATH — so the venv's
    ninja (needed by the generative server's inductor compile) resolves even when emmy was
    invoked by absolute path, which does not activate the venv."""
    import sys
    from pathlib import Path

    from emmy.commands.serve import _child_env

    bin_dir = str(Path(sys.executable).parent)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    env = _child_env()
    assert env["PATH"].split(":")[0] == bin_dir
    assert "/usr/bin" in env["PATH"].split(":")  # the original entries are preserved


def test_child_env_is_idempotent_when_bin_already_leads(monkeypatch):
    """A bin dir already at the front of PATH is not duplicated (re-exec / nested invocation)."""
    import sys
    from pathlib import Path

    from emmy.commands.serve import _child_env

    bin_dir = str(Path(sys.executable).parent)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin")
    assert _child_env()["PATH"] == f"{bin_dir}:/usr/bin"


def _capture_cfg(cmd: list[str]) -> dict:
    return json.loads(cmd[cmd.index("--compilation-config") + 1])


def test_serve_cmd_generate_branch():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    assert cmd[cmd.index("--runner") + 1] == "generate"
    assert '{"architectures": ["EmmyGenModel"]}' in cmd
    assert cmd[cmd.index("--dtype") + 1] == "float16"  # forced for seam coherence
    # Default = dynamic-dim cap + decode bucket (16): the rider headroom the chunk+decode
    # twin split covers, so full chunk steps keep carrying their decode riders.
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4112"
    # Whole-step capture is the DEFAULT: FULL graphs (decode AND chunk/mixed steps), capture
    # sizes following --max-num-seqs plus the chunk rungs; no --enforce-eager.
    assert "--enforce-eager" not in cmd
    cfg = _capture_cfg(cmd)
    assert cfg["cudagraph_mode"] == "FULL"
    sizes = cfg["cudagraph_capture_sizes"]
    assert {1, 2, 4, 16, 256} <= set(sizes)  # the decode ladder (bucket 16, max_seqs 256)
    # The chunk width (prefill capacity 4096) and the rider top (chunk + bucket = mnbt).
    assert {4096, 4112} <= set(sizes)
    assert max(sizes) == 4112
    # Mixed-batch full capture needs an ALWAYS-support attention backend; FA2 is
    # uniform-batch only, so the emmy arm selects TRITON_ATTN.
    assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"
    # The emmy generative arm defaults util to 0.97, the line measured when its residents were
    # invisible to vLLM's profiler and 0.90 failed the min-KV fit at long model lens. Stock
    # (and the embedding plugin) keep 0.90.
    assert "--gpu-memory-utilization=0.97" in cmd
    stock_cmd = build_serve_cmd(MODEL, stock=True, vllm_args=[], generate=True)
    assert "--gpu-memory-utilization=0.9" in stock_cmd
    assert "--attention-backend" not in stock_cmd


def test_serve_cmd_generate_lora_uses_adapter_model_and_symbolic_capacity():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--enable-lora"], generate=True)
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1])["architectures"] == ["EmmyGenLoRAModel"]
    assert "--enforce-eager" in cmd
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4096"
    assert cmd[-1] == "--enable-lora"


def test_serve_cmd_generate_capture_sizes_follow_max_num_seqs():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-seqs", "48"], generate=True)
    # The decode bucket (16) and the cap itself always ride the list; the dense ladder fills between.
    assert {1, 2, 4, 8, 16, 32, 48} <= set(_capture_cfg(cmd)["cudagraph_capture_sizes"])


def test_serve_cmd_generate_chunk_capture_off_restores_decode_only(monkeypatch):
    monkeypatch.setenv("EMMY_GEN_CHUNK_CAPTURE", "0")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    cfg = _capture_cfg(cmd)
    assert cfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert cfg["cudagraph_capture_sizes"] == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert "--attention-backend" not in cmd


def test_serve_cmd_generate_chunk_capture_respects_user_attention_backend():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--attention-backend", "FLASH_ATTN"], generate=True)
    assert cmd.count("--attention-backend") == 1  # the user's own flag forwards, nothing added
    assert _capture_cfg(cmd)["cudagraph_mode"] == "FULL"  # vLLM downgrades it if the backend can't


def test_serve_cmd_generate_rider_top_rung_above_model_len_survives(monkeypatch):
    """The rider-top rung (chunk quantum + decode bucket) may exceed --max-model-len — the
    plugin's dummy-run seq-lens clamp (``serving/vllm_patches.py``) makes such a capture
    size safe on vLLM 0.23, so the rung list is NOT capped by head width or model len."""
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "32")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    cfg = _capture_cfg(cmd)
    assert cfg["cudagraph_mode"] == "FULL"
    sizes = cfg["cudagraph_capture_sizes"]
    assert 4128 in sizes  # rider top = 4096 chunk quantum + 32 bucket, past model len 4096
    assert 4096 in sizes  # the exact chunk width
    assert 272 in sizes  # the short-prompt rungs stay dense (a 257-token prefill pads to 272)
    assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"


def test_serve_cmd_generate_chunk_rungs_follow_prefill_bucket(monkeypatch):
    # The c4/c8 lane shape: chunk quantum 2048, bucket 8, mnbt = chunk + bucket. The rung
    # list must carry the exact chunk width and the rider top, drop the rider interior
    # (2049..2055 would each capture a near-duplicate rider graph), and stop at mnbt.
    monkeypatch.setenv("EMMY_GEN_PREFILL_BUCKET", "2048")
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "8")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-batched-tokens", "2056"], generate=True)
    sizes = _capture_cfg(cmd)["cudagraph_capture_sizes"]
    assert {2048, 2056} <= set(sizes)
    assert max(sizes) == 2056
    assert not any(2048 < s < 2056 for s in sizes)


def _spec(depth: int) -> list[str]:
    return ["--speculative-config", json.dumps({"method": "mtp", "model": "m", "num_speculative_tokens": depth})]


def _sizes(depth: int, vllm_args: list[str] | None = None) -> list[int]:
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=_spec(depth) + (vllm_args or []), generate=True)
    return json.loads(cmd[cmd.index("--compilation-config") + 1])["cudagraph_capture_sizes"]


@pytest.mark.parametrize("depth", [1, 2, 3, 5])
def test_serve_cmd_generate_spec_ladder_never_overshoots_the_bucket(depth):
    """THE invariant. vLLM rounds every capture size UP to a multiple of query_len and dispatches a
    step to the first size at or above its width, so the runner sees a PADDED width. If the first
    rung at or above a step's width exceeds the decode bucket, that step misses the static decode
    twin and silently runs the symbolic program. Every reachable verify width must therefore land on
    a rung that is still <= the bucket."""
    query_len = depth + 1
    sizes = _sizes(depth)
    bucket = 16  # emmy_config default
    assert all(s % query_len == 0 for s in sizes), sizes
    for width in range(query_len, bucket + 1, query_len):
        rung = min((s for s in sizes if s >= width), default=None)
        assert rung is not None and rung <= bucket, f"width {width} -> rung {rung} > bucket {bucket}"


def test_serve_cmd_generate_spec_ladder_is_dense_enough_to_avoid_padding():
    """A ladder that merely stays under the bucket can still waste rows: floored powers of two give
    15 then 30, so a 24-token step pads to 30. Mirroring vLLM's own dense default (stride 8) lands
    the common verify widths exactly, which is also why the shipped image never hit the fault."""
    sizes = _sizes(2, ["--max-num-seqs", "256"])
    for width in (24, 192):
        assert min(s for s in sizes if s >= width) == width, (width, sizes)


def test_serve_cmd_generate_capture_sizes_ignore_absent_spec_config():
    # An unreadable --speculative-config means "no spec adjustment", not a different ladder.
    bare = _capture_cfg(build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True))
    unreadable = _capture_cfg(build_serve_cmd(MODEL, stock=False, vllm_args=["--speculative-config", "not-json"], generate=True))
    assert unreadable == bare
    assert bare["cudagraph_mode"] == "FULL"


def test_serve_cmd_generate_spec_decode_keeps_decode_only_capture():
    # Chunk capture is not spec-adjusted; under speculative decoding the config stays on the
    # floored decode-only ladder (and no attention-backend override rides along).
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=_spec(2), generate=True)
    assert _capture_cfg(cmd)["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert "--attention-backend" not in cmd


def test_serve_cmd_generate_enforce_eager_opts_out_of_capture():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--enforce-eager"], generate=True)
    assert "--compilation-config" not in cmd
    assert cmd.count("--enforce-eager") == 1  # the user's own flag forwards, nothing added


def test_serve_cmd_generate_user_compilation_config_wins():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--compilation-config", "{}"], generate=True)
    assert cmd.count("--compilation-config") == 1
    assert "--enforce-eager" not in cmd


def test_serve_cmd_generate_bucket_off_forces_eager(monkeypatch):
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "0")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    assert "--enforce-eager" in cmd
    assert "--compilation-config" not in cmd


def _force_moe_probe(monkeypatch):
    monkeypatch.setattr("emmy.commands.serve._is_moe_model", lambda model, vllm_args: True)


def test_serve_cmd_generate_moe_captures_at_size_one(monkeypatch):
    """MoE decode capture is fixed-slot: FULL_DECODE_ONLY with the ladder capped at capture
    size 1 (single-token steps ride the fixed-slot expert path; wider decode steps stay eager
    routed dispatch) — not --enforce-eager. The boot guard in EmmyGenModel validates
    authoritatively against the runner."""
    _force_moe_probe(monkeypatch)
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    assert "--enforce-eager" not in cmd
    cfg = cmd[cmd.index("--compilation-config") + 1]
    assert '"cudagraph_mode": "FULL_DECODE_ONLY"' in cfg
    assert '"cudagraph_capture_sizes": [1]' in cfg


def test_serve_cmd_generate_moe_enforce_eager_forwards(monkeypatch):
    _force_moe_probe(monkeypatch)
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--enforce-eager"], generate=True)
    assert cmd.count("--enforce-eager") == 1
    assert "--compilation-config" not in cmd


def test_serve_cmd_generate_moe_user_compilation_config_forwards(monkeypatch):
    # A caller-supplied config forwards untouched; the EmmyGenModel boot guard validates it
    # against the runner (fixed-slot tier present, sizes capped at 1).
    _force_moe_probe(monkeypatch)
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--compilation-config", "{}"], generate=True)
    assert cmd.count("--compilation-config") == 1
    assert "--enforce-eager" not in cmd


def test_serve_cmd_generate_moe_bucket_off_forces_eager(monkeypatch):
    _force_moe_probe(monkeypatch)
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "0")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    assert "--enforce-eager" in cmd
    assert "--compilation-config" not in cmd


def test_serve_cmd_generate_rejects_incompatible_dtype():
    with pytest.raises(ValueError, match="fp16, bf16, or fp32"):
        build_serve_cmd(MODEL, stock=False, vllm_args=["--dtype", "float64"], generate=True)


def test_serve_cmd_generate_accepts_bfloat16_dtype():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--dtype", "bfloat16"], generate=True)
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16"


def test_serve_cmd_generate_rejects_oversized_batched_tokens():
    with pytest.raises(ValueError, match="prefill capacity"):
        build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-batched-tokens", "8192"], generate=True)


def test_serve_cmd_generate_batched_tokens_rider_headroom(monkeypatch):
    # An explicit mnbt inside the rider headroom (cap + bucket) is accepted; one past it is not.
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "32")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-batched-tokens", "4128"], generate=True)
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4128"
    with pytest.raises(ValueError, match="prefill capacity"):
        build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-batched-tokens", "4129"], generate=True)
    # Bucket off -> no split coverage: the default falls back to the bare cap.
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "0")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4096"


def test_serve_cmd_generate_prefill_capacity_moves_the_batched_tokens_default(monkeypatch):
    """``EMMY_GEN_PREFILL_CAPACITY`` sizes the runner's activation arena, so the scheduler's
    flattened width has to follow it down — a weight-filled card (GLM-4.5-Air) pays for every
    token of capacity it never serves."""
    monkeypatch.setenv("EMMY_GEN_DECODE_BUCKET", "16")
    monkeypatch.setenv("EMMY_GEN_PREFILL_CAPACITY", "512")
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=[], generate=True)
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "528"
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"  # unchanged: chunked prefill covers long prompts
    with pytest.raises(ValueError, match="prefill capacity"):
        build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-batched-tokens", "529"], generate=True)


def test_serve_cmd_generate_nulls_the_quantization_config_for_exl3(tmp_path, monkeypatch):
    """vLLM has no EXL3 quant method and refuses the boot; the emmy runner owns every coded
    weight and the head decodes to fp16 at load, so the override says "unquantized"."""
    cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "quantization_config": {"quant_method": "exl3", "bits": 2.0}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    cmd = build_serve_cmd(str(tmp_path), stock=False, vllm_args=[], generate=True)
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1]) == {"architectures": ["EmmyGenModel"], "quantization_config": None}
    # An unquantized checkpoint keeps the plain override.
    (tmp_path / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "quantization_config"}))
    cmd = build_serve_cmd(str(tmp_path), stock=False, vllm_args=[], generate=True)
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1]) == {"architectures": ["EmmyGenModel"]}


def test_serve_cmd_generate_boots_the_hybrid_class_with_decode_capture_for_gdn_layers(tmp_path):
    """A checkpoint with GDN layers (``linear_attention`` in ``layer_types``) boots ``EmmyGenHybridModel``, the
    class that declares the layers' per-request state to vLLM, and captures decode steps only: a GDN layer runs
    over per-request token ranges read on the host, which only a uniform decode step repeats from its capture."""
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from tests.serving.helpers import QWEN3_5_TINY

    Qwen3_5TextConfig(**QWEN3_5_TINY).save_pretrained(tmp_path)
    cmd = build_serve_cmd(str(tmp_path), stock=False, vllm_args=[], generate=True)
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1])["architectures"] == ["EmmyGenHybridModel"]
    assert "--enforce-eager" not in cmd and "--attention-backend" not in cmd
    assert json.loads(cmd[cmd.index("--compilation-config") + 1])["cudagraph_mode"] == "FULL_DECODE_ONLY"
    # Without GDN layers the same family keeps the plain class and its capture config.
    Qwen3_5TextConfig(**(QWEN3_5_TINY | {"layer_types": ["full_attention", "full_attention"]})).save_pretrained(tmp_path)
    cmd = build_serve_cmd(str(tmp_path), stock=False, vllm_args=[], generate=True)
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1])["architectures"] == ["EmmyGenModel"]
    assert "--enforce-eager" not in cmd


def test_serve_cmd_generate_boots_the_vision_class_only_when_images_are_served(tmp_path):
    """A Qwen3.5 / Qwen3.8 vision-language checkpoint boots ``EmmyGenQwenVLModel``, vLLM's vision tower in front of the
    hybrid trunk. ``--language-model-only`` keeps the text-only hybrid class, whose decode graph records the gather."""
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    from tests.serving.helpers import QWEN3_5_TINY

    def architecture(args):
        cmd = build_serve_cmd(str(tmp_path), stock=False, vllm_args=args, generate=True)
        assert json.loads(cmd[cmd.index("--compilation-config") + 1])["cudagraph_mode"] == "FULL_DECODE_ONLY"
        return json.loads(cmd[cmd.index("--hf-overrides") + 1])["architectures"]

    Qwen3_5Config(text_config=QWEN3_5_TINY, architectures=["Qwen3_5ForConditionalGeneration"]).save_pretrained(tmp_path)
    assert architecture([]) == ["EmmyGenQwenVLModel"]
    assert architecture(["--language-model-only"]) == ["EmmyGenHybridModel"]
    # Another family's vision-language wrapper keeps the text-only class.
    Qwen3_5Config(text_config=QWEN3_5_TINY, architectures=["Qwen3_5MoeForConditionalGeneration"]).save_pretrained(tmp_path)
    assert architecture([]) == ["EmmyGenHybridModel"]


def test_serve_cmd_generate_nulls_the_quantization_config_for_nvfp4(tmp_path):
    """Same ownership rule for a modelopt/NVFP4 checkpoint (the nvidia/* shape): emmy's loader
    reads the packed weight / block scale / global scale trio itself, so vLLM must be handed an
    unquantized twin rather than left to stand up its own NVFP4 quantizer beside it."""
    quant_config = {"quant_method": "modelopt", "quant_algo": "NVFP4", "ignore": ["lm_head"]}
    cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "quantization_config": quant_config}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    cmd = build_serve_cmd(str(tmp_path), stock=False, vllm_args=[], generate=True)
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1]) == {"architectures": ["EmmyGenModel"], "quantization_config": None}


def test_serve_cmd_generate_honors_explicit_batched_tokens():
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=["--max-num-batched-tokens", "2048"], generate=True)
    assert cmd.count("--max-num-batched-tokens") == 1  # the user's, no added default
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "2048"


@pytest.mark.parametrize("flag", [["--kv-cache-dtype", "fp8_e4m3"], ["--kv-cache-dtype=fp8_e4m3"]])
def test_serve_cmd_generate_kv_cache_dtype_passes_through(flag):
    """``--kv-cache-dtype`` is vLLM's own flag — emmy adds nothing, it just forwards. Pinned
    because the quantized-KV deployments depend on it reaching BOTH arms unchanged, and on it
    not disturbing the generative util default (fp8 KV halves the bytes per token, so the same
    byte budget buys ~2x the KV tokens — no utilization change is needed or made)."""
    cmd = build_serve_cmd(MODEL, stock=False, vllm_args=flag, generate=True)
    assert cmd[-len(flag) :] == flag
    assert "--gpu-memory-utilization=0.97" in cmd
    stock_cmd = build_serve_cmd(MODEL, stock=True, vllm_args=flag, generate=True)
    assert stock_cmd[-len(flag) :] == flag


def test_serve_kv_cache_dtype_survives_the_remainder_reparse(capsys):
    # The argparse-REMAINDER re-parse extracts emmy's own flags and forwards the rest; a
    # vLLM flag emmy does not own must come out the other side intact.
    args = _parse(["serve", MODEL, "--runner", "generate", "--dry-run", "--kv-cache-dtype", "fp8_e4m3"])
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert "--kv-cache-dtype fp8_e4m3" in out[0]


def test_serve_generate_bench_targets_completions(capsys):
    args = _parse(["serve", MODEL, "--runner", "generate", "--bench", "--dry-run"])
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2  # serve + bench
    assert "--runner generate" in out[0]
    assert "--backend openai" in out[1] and "/v1/completions" in out[1]
    assert "--random-output-len" in out[1]  # generative bench needs a generation length


def test_bench_mixes_lengths_and_samples(capsys):
    """``--random-range-ratio`` and ``--temperature`` are the bench client's, as vLLM's bench spells them: mixed prompt
    and output lengths, and a sampling temperature in place of greedy."""
    args = _parse(["serve", MODEL, "--runner", "generate", "--bench", "--dry-run", "--random-range-ratio", "0.5", "--temperature", "1"])
    handle_serve(args)
    serve_line, bench_line = capsys.readouterr().out.strip().splitlines()
    assert "--random-range-ratio 0.5" in bench_line and "--temperature 1.0" in bench_line
    assert "--random-range-ratio" not in serve_line and "--temperature" not in serve_line


def test_health_timeout_default():
    args = _parse(["serve", MODEL, "--runner", "pooling", "--bench"])
    assert args.health_timeout == 1800


def test_health_timeout_after_model_is_extracted_not_forwarded(capsys):
    # A fresh-shape first boot can compile past the 1800 s default; --health-timeout
    # widens the --bench /health window. Like every emmy flag it must be extracted
    # from the REMAINDER, not forwarded to vllm serve.
    args = _parse(["serve", MODEL, "--runner", "pooling", "--bench", "--dry-run", "--health-timeout", "5400"])
    handle_serve(args)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2
    assert "--health-timeout" not in out[0] and "--health-timeout" not in out[1]
    assert args.health_timeout == 5400


def test_moe_probe_recognizes_the_deepseek_published_spelling(tmp_path):
    """DeepSeek V4 publishes its expert count as ``n_routed_experts`` with per-layer structure
    derived from ``compress_ratios``; the native config derives ``num_local_experts`` from it, which
    is what the probe keys on — so an MoE serve of this checkpoint gets the capture-size-1 default."""
    pytest.importorskip("transformers")
    from emmy.commands.serve import _is_moe_model

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "model_type": "deepseek_v4",
                "vocab_size": 64,
                "hidden_size": 64,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 16,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "o_groups": 1,
                "o_lora_rank": 16,
                "index_n_heads": 2,
                "index_head_dim": 128,
                "index_topk": 2,
                "hc_mult": 2,
                "hc_sinkhorn_iters": 2,
                "compress_ratios": [0, 0],
                "num_hash_layers": 0,
                "compress_rates": {"compressed_sparse_attention": 4, "heavily_compressed_attention": 4},
                "sliding_window": 4,
                "swiglu_limit": 10.0,
                "max_position_embeddings": 64,
            }
        )
    )
    assert _is_moe_model(str(tmp_path), []) is True


def test_an_unreadable_config_is_named_once_and_an_uncached_model_stays_quiet(tmp_path, caplog):
    """The config probe decides the boot class, the capture ladder and the unquantized override, so a config that is there
    but cannot be read says so, once for all the probes of a launch. A model not downloaded yet has no config to read."""
    with caplog.at_level(logging.WARNING, logger="emmy.commands.serve"):
        build_serve_cmd("some-org/not-downloaded", stock=False, vllm_args=[], generate=True)
        assert not caplog.records

        for name, text in {"unknown": '{"model_type": "no_such_family"}', "broken": "{"}.items():
            caplog.clear()
            (tmp_path / name).mkdir()
            (tmp_path / name / "config.json").write_text(text)
            cmd = build_serve_cmd(str(tmp_path / name), stock=False, vllm_args=[], generate=True)
            assert json.loads(cmd[cmd.index("--hf-overrides") + 1]) == {"architectures": ["EmmyGenModel"]}
            (record,) = caplog.records
            assert record.levelname == "WARNING" and str(tmp_path / name) in record.getMessage()


_REGIME_GOLDEN = (
    Path(__file__).resolve().parents[2] / "emmy" / "compiler" / "pipeline" / "search" / "golden" / "records" / "rtx4080_sm89.json"
)


def test_golden_and_strict_evidence_reach_the_vllm_child_as_env(monkeypatch):
    """``serve --golden PATH --strict-evidence`` spell the same flags every replaying command has; they
    are emmy's own (never forwarded to vllm) and reach the child process, where every program compiles
    through the one evidence pick, as ``EMMY_GOLDEN_FILE`` / ``EMMY_STRICT_EVIDENCE`` — together with
    the precision regime the file's rows share, because a row is evidence only in its own regime and
    the child learns it from nowhere else."""
    from emmy.commands import serve as serve_mod

    golden = _REGIME_GOLDEN
    args = _parse(["serve", "--golden", str(golden), "--strict-evidence", "--dry-run", MODEL, "--runner", "pooling"])
    assert args.golden == str(golden) and args.strict_evidence is True
    captured = {}
    monkeypatch.delenv("EMMY_FAST_MATH", raising=False)
    monkeypatch.setattr(serve_mod, "_vllm_bin", lambda: "/bin/vllm")
    monkeypatch.setattr(serve_mod, "_serve_and_bench", lambda cmd, *_a, env=None, **_k: captured.update({"cmd": cmd, "env": env}))
    args = _parse(["serve", MODEL, "--runner", "pooling", "--golden", str(golden), "--strict-evidence", "--bench"])
    handle_serve(args)
    assert captured["env"]["EMMY_GOLDEN_FILE"] == str(golden.resolve())
    assert captured["env"]["EMMY_STRICT_EVIDENCE"] == "1"
    assert captured["env"]["EMMY_FAST_MATH"] == "False", "the rows' regime reaches the child as its pin"
    assert "--golden" not in captured["cmd"] and "--strict-evidence" not in captured["cmd"]


def test_serve_refuses_an_environment_pin_that_contradicts_the_golden_regime(monkeypatch):
    """An operator's ``EMMY_FAST_MATH=1`` against a file measured under ``FAST_MATH: False`` would deploy
    an empty evidence index; the boot fails at the launcher, naming both, rather than at the first fork
    twenty-five minutes in."""
    from emmy.commands import serve as serve_mod

    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    monkeypatch.setattr(serve_mod, "_vllm_bin", lambda: "/bin/vllm")
    monkeypatch.setattr(serve_mod, "_serve_and_bench", lambda *_a, **_k: pytest.fail("the child must not launch"))
    with pytest.raises(SystemExit):
        handle_serve(_parse(["serve", MODEL, "--runner", "pooling", "--golden", str(_REGIME_GOLDEN), "--strict-evidence", "--bench"]))


def test_serve_resolves_the_runner_of_the_pinned_revision(monkeypatch):
    """``MODEL@rev`` pins a checkpoint that may differ from the default branch, so the runner probe
    sees the pin as vLLM's own ``--revision`` before it reads any config."""
    seen = []

    def runner(model, vllm_args):
        seen.append((model, list(vllm_args)))
        return "generate"

    monkeypatch.setattr("emmy.commands.serve.serving_runner", runner)
    handle_serve(_parse(["serve", f"{MODEL}@abc", "--dry-run"]))
    assert seen == [(MODEL, ["--revision", "abc"])]


def test_serving_runner_resolves_like_vllm(tmp_path):
    """The runner is vLLM's flag: explicit wins, a pooling convert pools, a Sentence Transformers
    checkpoint pools even as a *ForCausalLM, the architecture suffix decides otherwise, and a
    checkpoint that cannot be read generates, which is vLLM's own last resort."""
    import json

    from emmy.commands.serve import serving_runner

    causal = tmp_path / "causal"
    causal.mkdir()
    (causal / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}))
    assert serving_runner(str(causal), []) == "generate"
    assert serving_runner(str(causal), ["--runner", "pooling"]) == "pooling"
    assert serving_runner(str(causal), ["--convert", "embed"]) == "pooling"
    (causal / "modules.json").write_text("[]")
    assert serving_runner(str(causal), []) == "pooling"
    assert serving_runner(str(causal), ["--runner", "generate"]) == "generate"
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "config.json").write_text(json.dumps({"architectures": ["XLMRobertaModel"], "model_type": "xlm-roberta"}))
    assert serving_runner(str(encoder), []) == "pooling"
    assert serving_runner(str(tmp_path / "missing"), []) == "generate"
