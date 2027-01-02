"""Prepare a checkpoint-owned native serving artifact and launch prebuilt Rust binaries."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)
#: The batched steps' widths a pack prepared to serve more than one request holds.
BATCH_WIDTHS = (8, 16)


def options(arguments):
    """Parse only the supported native options; never silently forward a vLLM option."""
    from emmy.serving.native.prepare import MAX_CONTEXT
    from emmy.serving.release import DTYPES, KV_CACHE_DTYPES

    parser = argparse.ArgumentParser(prog="emmy serve --native", allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--revision")
    parser.add_argument("--runner", default="auto", help="vLLM's runner; the native server generates only")
    parser.add_argument("--max-model-len", type=int, help="Context (default: the checkpoint's window, or a reused pack's)")
    parser.add_argument("--page-tokens", type=int, help="Tokens of KV cache per page (default: one page spanning the context)")
    parser.add_argument("--kv-cache-dtype", default="auto", choices=tuple(KV_CACHE_DTYPES), help="KV cache dtype (default: the model's)")
    parser.add_argument("--native-pack", type=Path)
    parser.add_argument("--max-num-seqs", type=int, default=1, help="Requests accepted at once; one above them is answered busy")
    parser.add_argument(
        "--gpu-memory-utilization", type=float, help="Above one request: the device memory the request memory fills (server: 0.9)"
    )
    parser.add_argument("--kv-cache-memory-bytes", type=int, help="Above one request: the request memory's bytes, in place of the above")
    parser.add_argument("--export", type=Path, help="Prepare the serving bundle into this new directory and exit, serving nothing")
    parser.add_argument(
        "--prefill-size", type=int, help="Native export chunk width (default: 16; 1 disables chunking); a decode-width chunk follows"
    )
    parser.add_argument("--dtype", default="auto", choices=("auto", *DTYPES), help="Model dtype (default: the checkpoint's)")
    parser.add_argument(
        "--limit-mm-per-prompt", type=json.loads, default={}, help='Images a prompt may carry, vLLM\'s spelling: {"image": 1, "video": 0}'
    )
    parser.add_argument(
        "--speculative-config",
        type=json.loads,
        help='Draft with the checkpoint\'s multi-token-prediction head, as vLLM spells it: {"method": "mtp", "num_speculative_tokens": N}',
    )
    args = parser.parse_args(arguments)
    limits = args.limit_mm_per_prompt
    if not isinstance(limits, dict) or set(limits) - {"image", "video"} or limits.get("video", 0) or limits.get("image", 0) not in (0, 1):
        raise ValueError("native generation answers at most one image per prompt and no video")
    args.images = bool(limits.get("image", 0))
    spec = args.speculative_config
    if spec is not None and (
        not isinstance(spec, dict) or spec.get("method") != "mtp" or set(spec) != {"method", "num_speculative_tokens"}
    ):
        raise ValueError('native drafting takes --speculative-config {"method": "mtp", "num_speculative_tokens": N} only')
    args.drafts = 0 if spec is None else spec["num_speculative_tokens"]
    if type(args.drafts) is not int or args.drafts < 0 or (args.drafts and args.native_pack):
        raise ValueError("draft tokens are a nonnegative count that applies to preparation, not an existing pack")
    if not 1 <= (args.max_model_len or 1) <= MAX_CONTEXT or not 1 <= args.port <= 65535:
        raise ValueError(f"native context must be 1–{MAX_CONTEXT} and port must be 1–65535")
    if args.max_num_seqs < 1:
        raise ValueError("--max-num-seqs must be at least one")
    if args.export and args.native_pack:
        raise ValueError("--export prepares a bundle; --native-pack serves an existing one")
    if args.prefill_size is not None and (args.native_pack or not 1 <= args.prefill_size <= MAX_CONTEXT):
        raise ValueError(f"prefill size requires preparation and must be 1–{MAX_CONTEXT}")
    return args


def prepare(
    model,
    revision,
    root,
    context,
    golden,
    strict,
    *,
    page_tokens=None,
    prefill_size=None,
    dtype="auto",
    kv_cache_dtype="auto",
    images=False,
    drafts=0,
    batch_widths=(),
):
    """Export weights and the same checkpoint's tokenizer/template into one serving bundle; ``context`` defaults to the
    checkpoint's window. With ``images`` the bundle answers images: the pack holds the vision tower, and the bundle
    the checkpoint's image processor config, its largest image bounded by the tower's widest program. ``drafts`` above
    zero drafts that many tokens a step with the checkpoint's multi-token-prediction head. ``batch_widths`` are the
    batched steps' widths, which decode several requests in one step."""
    from transformers import AutoConfig, AutoTokenizer

    from emmy.serving.native.prepare import default_context, export_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    if not tokenizer.is_fast or not isinstance(tokenizer.chat_template, str):
        raise ValueError("native serving requires a fast tokenizer and a single checkpoint chat template")
    context = context or default_context(AutoConfig.from_pretrained(model, revision=revision))
    export_checkpoint(
        model,
        revision,
        root,
        dtype=dtype,
        golden=golden,
        strict=strict,
        context_length=context,
        page_tokens=page_tokens,
        prefill_size=prefill_size,
        kv_cache_dtype=kv_cache_dtype,
        images=images,
        drafts=drafts,
        batch_widths=batch_widths,
    )
    if images:
        (root / "preprocessor_config.json").write_text(json.dumps(_processor(model, revision)))
    tokenizer.backend_tokenizer.save(str(root / "tokenizer.json"))
    (root / "chat_template.jinja").write_text(tokenizer.chat_template)
    (root / "serving.json").write_text(json.dumps({"model": model, "revision": revision, "context_length": context}))


def _processor(model, revision):
    """The checkpoint's image processor config with its largest image no wider than the vision tower's widest program
    (``vision_tower.IMAGE_TOKEN_BUCKETS``): the pixels of that many merged patches."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig

    from emmy.serving.vision_tower import IMAGE_TOKEN_BUCKETS

    local = Path(model) / "preprocessor_config.json"
    path = local if local.exists() else hf_hub_download(model, "preprocessor_config.json", revision=revision)
    processor = json.loads(Path(path).read_text())
    vision = AutoConfig.from_pretrained(model, revision=revision).vision_config
    pixels = IMAGE_TOKEN_BUCKETS[-1] * (vision.patch_size * vision.spatial_merge_size) ** 2
    processor["size"]["longest_edge"] = min(processor["size"]["longest_edge"], pixels)
    return processor


def command(model, opts, root, executable="emmy-server"):
    """Build the native argv without importing compiler or model dependencies; the server takes the pack's context
    when none is named."""
    context = [] if opts.max_model_len is None else ["--max-model-len", str(opts.max_model_len)]
    flags = {
        "--max-num-seqs": opts.max_num_seqs if opts.max_num_seqs != 1 else None,
        "--gpu-memory-utilization": opts.gpu_memory_utilization,
        "--kv-cache-memory-bytes": opts.kv_cache_memory_bytes,
    }
    concurrency = [part for flag, value in flags.items() if value is not None for part in (flag, str(value))]
    return [executable, "--artifact", str(root), "--model", model, "--host", opts.host, "--port", str(opts.port), *concurrency, *context]


def launch(args, arguments):
    """Select an existing bundle or prepare one, then replace Python with the native server."""
    from emmy import config
    from emmy.commands.serve import _child_env, _serve_and_bench, _vllm_bin, build_bench_cmd, serving_runner
    from emmy.compiler.loader.safetensors import split_revision

    if args.stock:
        raise ValueError("--native is incompatible with --stock")
    opts = options(arguments)
    model, pinned = split_revision(args.model)
    if pinned and opts.revision and pinned != opts.revision:
        raise ValueError("conflicting model revisions")
    revision = opts.revision or pinned
    # The runner probe reads the pinned checkpoint, so the pin reaches it as vLLM's own flag.
    probe = arguments if opts.revision or not pinned else [*arguments, "--revision", pinned]
    if serving_runner(model, probe) != "generate":
        raise ValueError("--native serves a generate runner only; pass --runner generate for a checkpoint vLLM would pool")
    preparation = (opts.page_tokens is not None, opts.dtype != "auto", opts.kv_cache_dtype != "auto", config.gen_experts_gpu() is not None)
    preparation += (opts.images,)
    if opts.native_pack and (args.golden or args.strict_evidence or any(preparation)):
        raise ValueError(
            "golden, strict evidence, page size, dtype, KV cache dtype, images and EMMY_GEN_EXPERTS_GPU apply to preparation, not an "
            "existing pack"
        )
    root = opts.native_pack or Path(tempfile.gettempdir()) / "emmy-native-prepare"
    serve = command(model, opts, root)
    bench = build_bench_cmd(
        model,
        port=str(opts.port),
        max_concurrency=args.max_concurrency if args.max_concurrency is not None else opts.max_num_seqs,
        num_prompts=args.num_prompts,
        random_input_len=args.random_input_len,
        seed=args.bench_seed,
        generate=True,
        random_output_len=args.random_output_len,
        random_range_ratio=args.random_range_ratio,
        temperature=args.temperature,
    )
    if args.dry_run:
        if not opts.native_pack:
            logger.info(
                "Prepare native artifact: model=%s revision=%s context=%s page_tokens=%s prefill_size=%s dtype=%s kv_cache_dtype=%s "
                "drafts=%s golden=%s strict=%s",
                model,
                revision,
                opts.max_model_len or "the checkpoint's window",
                opts.page_tokens,
                opts.prefill_size if opts.prefill_size is not None else "default",
                opts.dtype,
                opts.kv_cache_dtype,
                opts.drafts,
                args.golden,
                args.strict_evidence,
            )
        logger.info("%s", shlex.join(serve))
        if args.bench:
            logger.info("%s", shlex.join(bench))
        return
    binary = shutil.which("emmy-server")
    if not binary and not opts.export:
        raise FileNotFoundError("emmy-server is not installed; install the matching native binary package before serving")
    if opts.native_pack:
        metadata = json.loads((root / "serving.json").read_text())
        if metadata["model"] != model or metadata["revision"] != revision or (opts.max_model_len or 0) > metadata["context_length"]:
            raise ValueError("native pack model, revision, or context does not match the request")
    else:
        # Export publishes a fresh directory. Keep the resulting bundle for deliberate reuse.
        root = opts.export or Path(tempfile.mkdtemp(prefix="emmy-native-")) / "artifact"
        prepare(
            model,
            revision,
            root,
            opts.max_model_len,
            args.golden,
            args.strict_evidence,
            page_tokens=opts.page_tokens,
            prefill_size=opts.prefill_size,
            dtype=opts.dtype,
            kv_cache_dtype=opts.kv_cache_dtype,
            images=opts.images,
            drafts=opts.drafts,
            # Above one request the pack holds the design's batched steps, verify steps in a pack that drafts.
            batch_widths=BATCH_WIDTHS if opts.max_num_seqs > 1 else (),
        )
        logger.info("Prepared native serving artifact: %s", root)
        if opts.export:
            return
    serve = command(model, opts, root.resolve(), binary)
    env = _child_env()
    if args.bench:
        bench[0] = _vllm_bin()
        _serve_and_bench(serve, bench, str(opts.port), env=env, health_timeout_s=args.health_timeout)
    else:
        os.execve(binary, serve, env)
