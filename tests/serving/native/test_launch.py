"""Native CLI routing rejects unsupported engine settings before model loading."""

import argparse

import pytest

from emmy.commands.serve import _add_own_flags, _split_own_flags
from emmy.serving.native.launch import command, launch, options
from emmy.serving.native.prepare import MAX_CONTEXT


def arguments(*flags):
    parser = argparse.ArgumentParser()
    _add_own_flags(parser, suppress_defaults=False)
    args = parser.parse_args([])
    args.model = "Qwen/Qwen3-0.6B"
    args.vllm_args = list(flags)
    forwarded = _split_own_flags(args)
    return args, forwarded


def test_native_probes_the_runner_of_the_pinned_revision(monkeypatch):
    """The pin in ``MODEL@rev`` reaches the runner probe as ``--revision`` before any config is read."""
    seen = []

    def runner(model, vllm_args):
        seen.append((model, list(vllm_args)))
        return "generate"

    monkeypatch.setattr("emmy.commands.serve.serving_runner", runner)
    args, forwarded = arguments("--native", "--dry-run")
    args.model = "Qwen/Qwen3-0.6B@abc"
    launch(args, forwarded)
    assert seen == [("Qwen/Qwen3-0.6B", ["--revision", "abc"])]


def test_native_dry_run(caplog):
    args, forwarded = arguments(
        "--native",
        "--runner",
        "generate",
        "--dry-run",
        "--revision",
        "pinned",
        "--golden",
        "working.json",
        "--strict-evidence",
        "--port",
        "8123",
        "--prefill-size",
        "16",
        "--kv-cache-dtype",
        "fp8",
        "--speculative-config",
        '{"method": "mtp", "num_speculative_tokens": 2}',
        "--bench",
        "--random-range-ratio",
        "0.5",
        "--temperature",
        "1",
    )
    with caplog.at_level("INFO"):
        launch(args, forwarded)
    assert "revision=pinned" in caplog.text
    assert "drafts=2" in caplog.text
    assert "strict=True" in caplog.text
    assert "prefill_size=16" in caplog.text
    assert "kv_cache_dtype=fp8" in caplog.text
    # The context defaults to the checkpoint's window, which the server reads from the pack.
    assert "context=the checkpoint's window" in caplog.text
    assert "emmy-server" in caplog.text and "--max-model-len" not in caplog.text
    assert "--port 8123" in caplog.text
    assert "--random-range-ratio 0.5" in caplog.text and "--temperature 1.0" in caplog.text


@pytest.mark.parametrize(
    "flags", [("--stock", "--runner", "generate"), ("--runner", "pooling"), ("--runner", "generate", "--revision", "b")]
)
def test_native_rejects_incompatible_modes(flags):
    args, forwarded = arguments("--native", "--dry-run", *flags)
    args.model += "@a"
    with pytest.raises(ValueError):
        launch(args, forwarded)


@pytest.mark.parametrize("flags", [["--tensor-parallel-size", "2"], ["--dtype", "float32"], ["--enforce-eager"]])
def test_native_rejects_forwarded_engine_options(flags):
    with pytest.raises(SystemExit):
        options(flags)


def test_native_command_and_capacity():
    opts = options(["--native-pack", "/tmp/prepared", "--max-model-len", "128"])
    assert command("model", opts, opts.native_pack)[-2:] == ["--max-model-len", "128"]
    assert "--max-num-seqs" not in command("model", opts, opts.native_pack)
    opts = options(["--native-pack", "/tmp/prepared", "--max-num-seqs", "32", "--kv-cache-memory-bytes", "4096"])
    assert command("model", opts, opts.native_pack)[-4:] == ["--max-num-seqs", "32", "--kv-cache-memory-bytes", "4096"]
    with pytest.raises(ValueError):
        options(["--max-num-seqs", "0"])
    assert options(["--max-model-len", str(MAX_CONTEXT)]).max_model_len == MAX_CONTEXT
    with pytest.raises(ValueError):
        options(["--max-model-len", str(MAX_CONTEXT + 1)])


def test_native_page_size_divides_the_context(caplog):
    """The page size is a preparation choice: it must divide the context, it is logged with the
    other preparation settings, and it cannot be applied to an already prepared pack."""
    assert options(["--max-model-len", "128", "--page-tokens", "16"]).page_tokens == 16
    args, forwarded = arguments("--native", "--runner", "generate", "--dry-run", "--page-tokens", "16")
    with caplog.at_level("INFO"):
        launch(args, forwarded)
    assert "page_tokens=16" in caplog.text
    for flag, value in (("--page-tokens", "16"), ("--kv-cache-dtype", "fp8")):
        args, forwarded = arguments("--native", "--runner", "generate", "--dry-run", "--native-pack", "/tmp/prepared", flag, value)
        with pytest.raises(ValueError):
            launch(args, forwarded)


def test_a_prepared_pack_keeps_its_expert_budget(monkeypatch):
    """The expert budget, like the page size, is a preparation choice a reused pack cannot change."""
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", "4")
    args, forwarded = arguments("--native", "--runner", "generate", "--dry-run", "--native-pack", "/tmp/prepared")
    with pytest.raises(ValueError, match="EMMY_GEN_EXPERTS_GPU"):
        launch(args, forwarded)


@pytest.mark.parametrize(
    "flags", [["--prefill-size", "0"], ["--prefill-size", str(MAX_CONTEXT + 1)], ["--prefill-size", "16", "--native-pack", "pack"]]
)
def test_prefill_size_requires_preparation(flags):
    with pytest.raises(ValueError, match="prefill size"):
        options(flags)


@pytest.mark.parametrize(
    "config",
    ['{"method": "ngram", "num_speculative_tokens": 2}', '{"method": "mtp", "num_speculative_tokens": -1}', '{"method": "mtp"}', "[2]"],
)
def test_native_drafts_with_an_mtp_head_only(config):
    """Native drafts with the checkpoint's multi-token-prediction head, a count of tokens it prepares the pack with."""
    assert options(["--speculative-config", '{"method": "mtp", "num_speculative_tokens": 2}']).drafts == 2
    assert options([]).drafts == 0
    with pytest.raises(ValueError, match="draft"):
        options(["--speculative-config", config])
    with pytest.raises(ValueError, match="preparation"):
        options(["--native-pack", "pack", "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 2}'])


def test_native_export_prepares_the_bundle_and_serves_nothing(monkeypatch, tmp_path):
    """``--export DIR`` is the image bake's preparation: it needs no emmy-server and never starts one."""
    prepared = []
    monkeypatch.setattr("emmy.commands.serve.serving_runner", lambda model, vllm_args: "generate")
    monkeypatch.setattr("emmy.serving.native.launch.shutil.which", lambda name: None)
    monkeypatch.setattr("emmy.serving.native.launch.prepare", lambda *a, **k: prepared.append((a, k)))
    args, forwarded = arguments("--native", "--export", str(tmp_path / "pack"), "--kv-cache-dtype", "fp8", "--strict-evidence")
    launch(args, forwarded)
    ((positional, keywords),) = prepared
    assert positional[2] == tmp_path / "pack"
    assert positional[5] is True
    assert keywords["kv_cache_dtype"] == "fp8"
    assert keywords["batch_widths"] == ()
    # Above one request the pack holds the batched steps, verify steps when it drafts.
    prepared.clear()
    launch(*arguments("--native", "--export", str(tmp_path / "wide"), "--max-num-seqs", "8"))
    assert prepared[0][1]["batch_widths"] == (8, 16)
    prepared.clear()
    drafted = ("--speculative-config", '{"method": "mtp", "num_speculative_tokens": 2}')
    launch(*arguments("--native", "--export", str(tmp_path / "drafted"), "--max-num-seqs", "8", *drafted))
    assert prepared[0][1]["batch_widths"] == (8, 16)


def test_native_export_and_an_existing_pack_are_exclusive():
    with pytest.raises(ValueError, match="--export"):
        options(["--export", "out", "--native-pack", "in"])


def test_native_lane_prepares_its_pack_from_the_recipe_golden_alone():
    """The bake's preparation of NVIDIA's native lane: its golden under strict evidence, its flags and widths."""
    from emmy.serving.native.image import native_lane, preparation

    recipe_dir = "recipes/Qwen3.8-27B-NVFP4-NVIDIA"
    env, argv = preparation(native_lane(recipe_dir, "NVIDIA GeForce RTX 5090"), recipe_dir)
    assert argv[:6] == ["emmy", "serve", "nvidia/Qwen3.8-27B-NVFP4", "--runner", "generate", "--native"]
    assert argv[argv.index("--golden") + 1] == f"{recipe_dir}/golden/rtx5090_sm120.json"
    assert "--strict-evidence" in argv
    assert argv[argv.index("--max-model-len") + 1] == "262144"
    assert env["EMMY_GEN_EMBED_GPU"] == "0"
