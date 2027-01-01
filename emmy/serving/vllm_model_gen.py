"""``EmmyGenModel`` — the vLLM out-of-tree **generative** model class (Phase 3).

Serve a decoder-only chat model (Qwen3 / Llama / Gemma-3/4) through emmy-compiled per-layer
kernels with vLLM owning the API / sampler / scheduler / paged KV-cache. Gemma's per-layer
sliding/global attention rides vLLM's `per_layer_sliding_window` + a per-layer-type RoPE:

    vllm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 --runner generate \\
      --dtype float16 --hf-overrides '{"architectures":["EmmyGenModel"]}' \\
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8, 16]}'

(the whole-step decode-capture default `emmy serve --runner generate` assembles; add `--enforce-eager`
instead to serve eager — the runner's `run_device` is capture-aware either way).

NOT ``IsAttentionFree``: it constructs real vLLM ``Attention`` layers (one per decoder
layer, unique ``prefix``) so vLLM allocates a KV-cache spec and runs paged attention. All
weight-bearing **trunk** compute lives in the emmy ``EmmyGenRunner``. Under pipeline
parallelism, each rank loads only its absolute decoder interval; the first rank owns the
embedding and the last owns the final norm and ``lm_head``. vLLM owns stage transport,
scheduling and the last-rank head. RoPE is applied between each ``pre`` replay and paged
attention (A2), followed by the matching ``post`` replay.

Numpy host I/O at the runner boundary (the per-layer host-sync interleave — Top risk #1);
the device zero-copy path is the Phase-4 optimization.

Speculative decoding on one pipeline rank (MTP drafter, e.g. gemma-4-assistant) works: vLLM's drafter reaches into
``target.model.embed_tokens`` to share the target's raw embedding with the draft head, so this
class exposes a thin ``.model`` shim over the tied embed/``lm_head`` weight the runner gathers from
(built only when a draft is configured). Pipeline-parallel speculative decoding is rejected.
See ``_SharedRawEmbedding``.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import re
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.distributed import get_pp_group, get_tp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    _encode_layer_name,
    unified_attention_with_output,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import YaRNScalingRotaryEmbedding
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE, SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader, PPMissingLayer, WeightsMapper, make_empty_intermediate_tensors_factory
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.linear_attn import (
    LinearAttentionBackend,
    LinearAttentionMetadata,
    LinearAttentionMetadataBuilder,
)

try:
    from vllm.v1.attention.backends.linear_attn import BailingLinearAttentionMetadataBuilder as _CountingLinearBuilder
except ImportError:
    # vLLM < 0.25 and the 1Cat fork's vLLM have no such builder, so they never pass a verify step's counts to ours:
    # ``_check_gdn_serving`` refuses speculative decoding on Emmy's GDN programs there. The fork serves
    # Qwen3.8-Flash-Next, whose GDN layers it hosts itself, so no Emmy GDN program there needs the counts.
    _CountingLinearBuilder = LinearAttentionMetadataBuilder
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

from emmy import config as emmy_config  # aliased: `config` is the HF config in this module
from emmy.serving.coded_head import NVFP4_HEAD_LEAVES, CodedHead, Exl3HeadSpec, Nvfp4HeadSpec, nvfp4_head_dir, nvfp4_head_sources
from emmy.serving.gen_runner import EmmyGenRunner
from emmy.serving.vllm_model import _trunk_dtype_str, pinned_model_id

logger = logging.getLogger(__name__)


def _pipeline_layer_range(num_layers: int, pp_group=None) -> tuple[int, int]:
    """The absolute decoder interval owned by one vLLM pipeline rank."""
    pp_group = get_pp_group() if pp_group is None else pp_group
    return get_pp_indices(num_layers, pp_group.rank_in_group, pp_group.world_size)


def prefill_widths(vllm_config) -> tuple[int | None, int]:
    """``(capacity, prefill_bucket)`` for a runner serving this engine: the token width its symbolic programs size
    their device buffers at (``None`` without a step budget) and its static prefill-chunk width. The target and its
    MTP head compile at the same widths, so a drafter step over a prefill chunk runs the static twin too.

    The flattened width T = num_tokens is the SUM of newly-scheduled tokens across all requests per step (continuous
    batching), bounded by max_num_batched_tokens — NOT max_model_len. It must stay within the compiler's dynamic-dim /
    RoPE-buffer cap."""
    from emmy.compiler.trace.dynamic import DYNAMIC_DIM_MAX

    max_batched = vllm_config.scheduler_config.max_num_batched_tokens
    # RIDER HEADROOM: mnbt may sit up to decode_bucket ABOVE the dynamic-dim cap — the
    # chunk-twin + decode-twin row SPLIT covers T in (DYNAMIC_DIM_MAX, DYNAMIC_DIM_MAX
    # + bucket] (``EmmyGenRunner.rider_width``), so a full chunk step keeps carrying
    # its decode riders instead of freezing every decoding request for the chunk.
    rider = max(emmy_config.gen_decode_bucket(), 0)
    # ``max_tokens`` sizes the symbolic programs' device buffers at the widest step they
    # serve (wider steps are the split's) — the device-resident PREFILL path
    # (``run_device_sym``) needs fixed capacity buffers; without it prefill falls back to the
    # per-layer host numpy hops. Capacity is pinned at a CONFIGURED width, not at mnbt: the
    # pack key carries `max_tokens`/`prefill_bucket`, so tying them to the scheduler knob
    # would recompile the whole program set (and cold-build twins at unseeded golden widths)
    # every time mnbt is tuned per lane. It defaults to the dynamic-dim cap;
    # ``EMMY_GEN_PREFILL_CAPACITY`` lowers it for a model whose activation arena competes
    # with the KV cache. The prefill-chunk twin defaults to that same width (chunked prefill
    # fills steps to mnbt whenever the queue is deep); EMMY_GEN_PREFILL_BUCKET=0 disables, an
    # explicit value overrides.
    capacity = emmy_config.gen_prefill_capacity()
    if capacity < 0:
        capacity = DYNAMIC_DIM_MAX
    if not 0 < capacity <= DYNAMIC_DIM_MAX:
        raise ValueError(f"EMMY_GEN_PREFILL_CAPACITY={capacity} must be in 1..{DYNAMIC_DIM_MAX} (or -1 for the cap)")
    if max_batched and max_batched > capacity + rider:
        raise ValueError(
            f"max_num_batched_tokens={max_batched} exceeds the prefill capacity + decode_bucket "
            f"({capacity} + {rider}); serve with --max-num-batched-tokens {capacity + rider} or lower"
        )
    capacity = capacity if max_batched else None
    prefill_bucket = emmy_config.gen_prefill_bucket()
    return capacity, (capacity or 0) if prefill_bucket < 0 else prefill_bucket


def _hidden_intermediate_tensors_factory(hidden_size: int, transport_dtype: torch.dtype):
    """Allocate PP hidden buffers in the runner's residual-stream dtype.

    vLLM supplies the model activation dtype to this callback. Laguna EXL3 deliberately keeps
    norms and q/k/v in fp16 while transporting an fp32 residual stream, so the runner's explicit
    dtype is authoritative at every pipeline boundary.
    """
    factory = make_empty_intermediate_tensors_factory(["hidden_states"], hidden_size)

    def make_empty_intermediate_tensors(batch_size: int, dtype: torch.dtype, device: torch.device):
        del dtype
        return factory(batch_size, transport_dtype, device)

    return make_empty_intermediate_tensors


class _BoundedYaRNScalingRotaryEmbedding(YaRNScalingRotaryEmbedding):
    """YaRN with its frequency correction anchored at the training length but a served-size cache.

    vLLM's stock YaRN implementation correctly uses ``original_max_position_embeddings`` to
    compute the correction ramp, but also unconditionally allocates
    ``original_max_position_embeddings * factor`` cache rows.  Laguna advertises 1M context
    (8192 * 128), which is hundreds of MiB of dead RoPE cache when the engine serves 4K.  Keep
    the original length on the module for the correction math and bound only the generated
    position rows.
    """

    def __init__(self, *args, cache_max_position: int, **kwargs):
        self.cache_max_position = int(cache_max_position)
        if self.cache_max_position <= 0:
            raise ValueError(f"RoPE cache length must be positive, got {self.cache_max_position}")
        super().__init__(*args, **kwargs)

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.scaling_factor)
        positions = torch.arange(self.cache_max_position, dtype=torch.float32)
        freqs = torch.einsum("i,j -> ij", positions, inv_freq)
        cos = freqs.cos() * self.mscale
        sin = freqs.sin() * self.mscale
        return torch.cat((cos, sin), dim=-1)


def _eager_dispatch(rope):
    """Dispatch ``rope`` the way vLLM does when nothing compiles the model, whatever
    ``--compilation-config`` says. The plugin runs its forward eagerly inside the cudagraph, but
    under vLLM's default inductor mode ``custom_ops`` is ``none``, so CustomOp hands out
    ``forward_native`` for inductor to fuse — and nothing ever does: on Gemma 4 decode that is 17
    small kernels per layer, 0.8 ms per step. ``enforce_enable`` is vLLM's own per-instance
    override; re-running the dispatch with it set selects the fused in-place kernel."""
    if isinstance(rope, CustomOp):
        rope._enforce_enable = True
        rope._forward_method = rope.dispatch_forward(compile_native=False)
    return rope


def _get_rope(head_dim, max_position, rope_parameters, dtype):
    """Build one dtype-correct RoPE whose cache is bounded by the served context length."""
    rope_parameters = rope_parameters or {}
    if rope_parameters.get("rope_type", "default") != "yarn" or "mrope_section" in rope_parameters:
        return _eager_dispatch(
            get_rope(
                head_dim,
                max_position=max_position,
                rope_parameters=rope_parameters,
                is_neox_style=True,
                dtype=dtype,
            )
        )

    partial_rotary_factor = rope_parameters.get("partial_rotary_factor", 1.0)
    if partial_rotary_factor <= 0.0 or partial_rotary_factor > 1.0:
        raise ValueError(f"partial_rotary_factor={partial_rotary_factor} must be between 0.0 and 1.0")
    rotary_dim = rope_parameters.get("rope_dim") or int(head_dim * partial_rotary_factor)
    extra_kwargs = {
        key: value
        for key, value in rope_parameters.items()
        if key in ("extrapolation_factor", "attn_factor", "beta_fast", "beta_slow", "apply_yarn_scaling", "truncate")
    }
    return _eager_dispatch(
        _BoundedYaRNScalingRotaryEmbedding(
            head_dim,
            rotary_dim,
            rope_parameters["original_max_position_embeddings"],
            rope_parameters.get("rope_theta", 10000),
            True,
            rope_parameters["factor"],
            dtype,
            cache_max_position=max_position,
            **extra_kwargs,
        )
    )


def _build_rotary(config, head_dim, max_position, dtype):
    """Construct the model's RoPE the way stock vLLM does — applying each architecture's
    default-theta mutation first (Qwen3 → 1e6, else a missing rope_theta silently falls
    back to 10000 → wrong logits)."""
    try:
        from vllm.transformers_utils.config import set_default_rope_theta

        if getattr(config, "model_type", None) == "qwen3":
            set_default_rope_theta(config, default_theta=1000000)
    except Exception:  # noqa: BLE001 — older vLLM without the helper; config carries theta already
        pass
    return _get_rope(head_dim, max_position, getattr(config, "rope_parameters", None), dtype)


def _build_rotaries(config, runner, n_layers, max_position, dtype):
    """One RoPE module per decoder layer, built at the LAYER's head_dim. Homogeneous models
    (Qwen3 / Llama) share a single rotary across all layers; Gemma-3/4 keys RoPE on the layer's
    attention type (local θ for ``sliding_attention``, global θ + partial/proportional for
    ``full_attention``) — and Gemma-4 also uses a larger head_dim on global layers — so one rotary
    is built per layer type at that type's head_dim. ``config.rope_parameters`` is then a dict keyed
    by those layer types, not a flat spec."""
    layer_types = getattr(config, "layer_types", None)
    rope_params = getattr(config, "rope_parameters", None)
    if layer_types and isinstance(rope_params, dict) and set(layer_types) <= set(rope_params):
        by_type: dict = {}
        for i in range(n_layers):
            global_i = runner.global_layer_id(i)
            lt = layer_types[global_i]
            if lt not in by_type:
                hd = runner.layer_meta(i)[0]
                by_type[lt] = _get_rope(hd, max_position, rope_params[lt], dtype)
        return [by_type[layer_types[runner.global_layer_id(i)]] for i in range(n_layers)]
    # ``runner.head_dim`` is the first attention layer's: layer 0 may be a GDN layer, which has no RoPE.
    return [_build_rotary(config, runner.head_dim, max_position, dtype)] * n_layers


def _rope_cache_limit(model_config, config) -> int:
    """Use vLLM's validated served length, not the checkpoint's advertised maximum."""
    return int(getattr(model_config, "max_model_len", None) or getattr(config, "max_position_embeddings", 8192))


#: The ``lm_head`` sibling leaves an EXL3 checkpoint stores in place of a plain ``.weight``.
_CODED_HEAD_LEAVES = ("trellis", "suh", "svh", "mcg", "mul1")
#: Output rows an NVFP4 head decodes at a time, bounding the f32 host copy while the trunk is resident.
_NVFP4_HEAD_ROWS = 1024


def _coded_lm_head_source(model_id: str) -> dict | None:
    """The EXL3 head's sibling tensors as numpy, or ``None`` when this checkpoint has a plain
    ``lm_head.weight`` for the ordinary weight stream to load.

    An EXL3 checkpoint quantizes the output head like any other linear (GLM-4.5-Air:
    ``head_bits`` 6, 0.434 GiB coded), so ``lm_head.weight`` does not exist and vLLM's weight
    iterator has nothing the model can match. Reading the three leaves straight from the
    checkpoint also skips a second full pass over the shards — on a 2-bit MoE that stream is
    ~29 GiB of expert codes, none of which this model owns."""
    from emmy.compiler.trace.huggingface import quantized_checkpoint_dir

    qdir = quantized_checkpoint_dir(model_id)
    if qdir is None:
        return None
    from emmy.compiler.loader.safetensors import load_sources_by_path

    src = load_sources_by_path(str(qdir), [f"lm_head.{leaf}" for leaf in _CODED_HEAD_LEAVES])
    return src if "lm_head.trellis" in src else None


def _nvfp4_lm_head_source(model_id: str) -> dict | None:
    """The NVFP4 head's stored tensors as numpy, its block scales as raw e4m3 bits, or ``None`` when this
    checkpoint's head is not NVFP4. Its ``lm_head.weight`` holds packed codes, so the weight stream
    must not load it. ``load_weights`` reads them, so the codes (0.67 GiB on Qwen3.8-27B) are not
    held through the trunk load, and hands them to the compiled head or decodes them."""
    if (qdir := nvfp4_head_dir(model_id)) is None:
        return None
    src = nvfp4_head_sources(qdir)
    if not {f"lm_head.{leaf}" for leaf in NVFP4_HEAD_LEAVES} <= src.keys():
        raise ValueError("NVFP4 lm_head is missing its packed weight or block scale")
    return src


def _decode_lm_head_into(head: nn.Module, src: dict) -> None:
    """Decode the EXL3 or NVFP4 head into vLLM's ``lm_head.weight``, block by block.

    Blocked to bound the decoded host memory while the trunk is resident: EXL3's Hadamard fold runs
    in float64 (~5 GiB for a vocab-sized head decoded whole). EXL3's loader orientation is
    ``(in, out)``, so its blocks transpose on the way in; NVFP4 blocks already hold output rows.
    EXL3 rounds the out extent to 128, so its rows past the parameter are padding and are dropped;
    an NVFP4 head stores exactly the vocab, so a row past the parameter is a checkpoint/config
    mismatch and raises. vLLM's ``ParallelLMHead`` pads to 64; those rows stay zero — the logits
    processor slices the logical vocab off the front either way."""
    from emmy.compiler.loader.exl3 import decode_exl3_blocks
    from emmy.compiler.loader.quant import dequantize_nvfp4

    if getattr(head, "tp_size", 1) != 1:
        raise NotImplementedError("EmmyGenModel: a coded lm_head writes whole rows, so it is single-GPU only")
    param = head.weight
    if (trellis := src.get("lm_head.trellis")) is not None:
        hidden = trellis.shape[0] * 16
        exl3 = decode_exl3_blocks(trellis, src["lm_head.suh"], src["lm_head.svh"], mcg=src.get("lm_head.mcg"), mul1=src.get("lm_head.mul1"))
        blocks = ((lo, block.T) for lo, _hi, block in exl3)
    else:
        packed, scales, scale_2 = (src[f"lm_head.{leaf}"] for leaf in NVFP4_HEAD_LEAVES)
        hidden, step = packed.shape[1] * 2, _NVFP4_HEAD_ROWS
        if packed.shape[0] > param.shape[0]:
            raise ValueError(f"NVFP4 lm_head stores {packed.shape[0]} rows, but vLLM's head parameter is {tuple(param.shape)}")
        blocks = ((lo, dequantize_nvfp4(packed[lo : lo + step], scales[lo : lo + step], scale_2)) for lo in range(0, packed.shape[0], step))
    if param.shape[1] != hidden:
        raise ValueError(f"coded lm_head has in_features {hidden}, but vLLM's head parameter is {tuple(param.shape)}")
    param.data.zero_()
    for lo, block in blocks:
        hi = min(lo + block.shape[0], param.shape[0])
        if lo >= hi:
            break
        param.data[lo:hi].copy_(torch.from_numpy(np.ascontiguousarray(block[: hi - lo])))
    logger.info("[EmmyGenModel] decoded the lm_head (%d x %d) from the checkpoint", param.shape[0], param.shape[1])


def _fork_attention_key(name):
    """``(absolute layer, key relative to the attention sublayer)`` of a checkpoint key the hosted
    fork attention owns, or ``None``. DeepSeek V4 publishes ``layers.N.attn.*`` in its own flat
    namespace, Qwen3.8-Flash-Next ``model.language_model.layers.N.self_attn.*`` for its sparse attention and
    ``…linear_attn.*`` for its Gated DeltaNet; the MTP head's attention (``mtp.*``) is neither."""
    qwen = "model.language_model.layers."
    for layers, site in (("layers.", "attn."), (qwen, "self_attn."), (qwen, "linear_attn.")):
        if name.startswith(layers):
            layer, _, rest = name.removeprefix(layers).partition(".")
            if rest.startswith(site):
                return int(layer), rest.removeprefix(site)
    return None


def _fork_attention_shards(rel, packed_indexer=False):
    """The shards a fork attention parameter needs from the checkpoint: ``{None}`` for a whole one."""
    if rel.startswith("qkv_proj."):
        return {0, 1, 2, 3} if packed_indexer else {"q", "k", "v"}
    if rel.startswith("in_proj_qkvz."):
        return {(0, 1, 2), 3}
    return {0, 1} if "fused_" in rel or rel.startswith("in_proj_ba.") else {None}


def _fork_attention_dest(rel, packed_indexer=False):
    """A checkpoint attention key, relative to the attention sublayer → ``(module-relative param
    name, shard_id)``, spelled the way the fork's own loader spells it. DeepSeek V4: the published
    ``.scale`` sibling is the fp8 block scale (``weight_scale_inv``), the attention-level compressor
    lives under the fork's ``mla_attn`` submodule (the indexer's own compressor does not), and the
    two fused pairs load as shards of their merged projections — ``wq_a``+``wkv`` into
    ``fused_wqa_wkv``, and each compressor's ``wkv``+``wgate`` into its ``fused_wkv_wgate`` (matched
    by substring, so the indexer's compressor fuses the same way, exactly as the fork's substring
    matching does). Qwen3.8-Flash-Next: ``q_proj`` (query and output gate), ``k_proj`` and
    ``v_proj`` load as the ``q``, ``k`` and ``v`` shards of ``qkv_proj``; a Gated DeltaNet layer's ``in_proj_qkv``
    loads as the first three shards of ``in_proj_qkvz`` and ``in_proj_z`` as the fourth, ``in_proj_b`` and
    ``in_proj_a`` as the two of ``in_proj_ba``, as vLLM's Qwen3.5 loader spells them. Upstream vLLM's sparse attention
    packs the indexer's projection behind them (``packed_indexer``, the layer's ``fuse_indexer_projection``), and that
    projection numbers its four shards."""
    if packed_indexer:
        for shard, source in enumerate(("q_proj.", "k_proj.", "v_proj.", "indexer.index_qk_proj.")):
            if rel.startswith(source):
                return "qkv_proj." + rel[len(source) :], shard
    if rel.endswith(".scale"):
        rel = rel[: -len(".scale")] + ".weight_scale_inv"
    if rel.startswith("compressor."):
        rel = "mla_attn." + rel
    for source, fused, shard in (
        ("compressor.wkv.", "compressor.fused_wkv_wgate.", 0),
        ("compressor.wgate.", "compressor.fused_wkv_wgate.", 1),
    ):
        if source in rel:
            return rel.replace(source, fused), shard
    for source, fused, shard in (
        ("wq_a.", "fused_wqa_wkv.", 0),
        ("wkv.", "fused_wqa_wkv.", 1),
        ("q_proj.", "qkv_proj.", "q"),
        ("k_proj.", "qkv_proj.", "k"),
        ("v_proj.", "qkv_proj.", "v"),
        ("in_proj_qkv.", "in_proj_qkvz.", (0, 1, 2)),
        ("in_proj_z.", "in_proj_qkvz.", 3),
        ("in_proj_b.", "in_proj_ba.", 0),
        ("in_proj_a.", "in_proj_ba.", 1),
    ):
        if rel.startswith(source):
            return fused + rel[len(source) :], shard
    return rel, None


def _build_fork_attention(vllm_config, runner, n_layers, prefix):
    """One engine-owned attention sublayer per local decoder layer of a hyper-connection model.

    The 1Cat fork's ``DeepseekV4Attention`` is self-contained: ``forward(positions, hidden_states,
    llama_4_scaling) -> [num_tokens, hidden]`` runs the low-rank query path, the shared-KV projection,
    RoPE, the FP8 paged cache insert, the HCA/CSA compressor, the lightning indexer, sparse MLA and
    the grouped output projection, against paged caches it registers itself. Emmy therefore hands it
    the normalized hidden states its own ``pre`` program produced and takes the sublayer's output
    back — there is no q/k/v seam to place a vLLM ``Attention`` in. Qwen3.8-Flash-Next's sparse
    attention (``Qwen4ExpQSAAttention``) is self-contained the same way, from the fused query, gate,
    key and value projection through the indexer and its two side caches to the gated, all-reduced
    output projection; it takes the gated residual's mixed input. Its Gated DeltaNet layers take vLLM's
    ``QwenGatedDeltaNetAttention``, as the fork's own model builds them: the module declares its own per-request
    state, sliced across tensor-parallel ranks, and registers it under the absolute layer's ``linear_attn``
    prefix.

    Engine-level objects are shared across the layers exactly as the fork's own model builds them:
    one reserved top-k indices buffer for every indexer, and for DeepSeek the auxiliary streams its
    GEMMs overlap on. The prefix carries the ABSOLUTE layer index so each layer's cache layers
    register distinct names — vLLM keys its KV-cache specs on them and rejects duplicates, and under
    pipeline parallelism the local index is not the absolute one. Qwen's prefix also keeps the
    checkpoint's ``self_attn`` spelling, which its quantization config excludes."""
    import torch

    config = getattr(vllm_config.model_config.hf_config, "text_config", vllm_config.model_config.hf_config)
    if getattr(config, "indexer_n_heads", None) is not None:
        if not getattr(vllm_config, "use_v2_model_runner", True):
            # The fork picks that runner by architecture name, and this class's is not one of its own. Upstream
            # vLLM has that runner alone, and no switch.
            raise ValueError(
                "the 1Cat fork lays out Qwen3.8-Flash-Next's sparse-attention ring cache only in its Model Runner V2; "
                "serve with VLLM_USE_V2_MODEL_RUNNER=1"
            )
        # Upstream's sparse attention imports only after its model module.
        import vllm.models.qwen4_exp.nvidia.model as hosted_model
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

        # The fork's indexer selects tokens, upstream's the compressed blocks, whose count its model module gives.
        width = getattr(hosted_model, "get_qsa_topk_buffer_width", None)
        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            width(config) if width else config.indexer_budget + config.indexer_compress_ratio - 1,
            dtype=torch.int32,
        )
        layers = []
        for i in range(n_layers):
            layer = runner.global_layer_id(i)
            if config.layer_types[layer] == "linear_attention":
                layers.append(
                    QwenGatedDeltaNetAttention(
                        config, vllm_config=vllm_config, prefix=f"{prefix}.layers.{layer}.linear_attn", gqa_interleaved_layout=False
                    )
                )
                continue
            layers.append(
                Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=layer,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.layers.{layer}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                )
            )
        if _SM70_FORK:
            _fork_fp16_projections(layers)
            _fork_one_pass_norms(layers)
        return layers

    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4Attention

    topk_indices_buffer = torch.empty(
        vllm_config.scheduler_config.max_num_batched_tokens,
        config.index_topk,
        dtype=torch.int32,
    )
    aux_streams = [torch.cuda.Stream() for _ in range(3)]
    return [
        DeepseekV4Attention(
            vllm_config,
            prefix=f"{prefix}.layers.{runner.global_layer_id(i)}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_streams,
        )
        for i in range(n_layers)
    ]


def _emmy_query_key(layers, rows, dtype, positions):
    """Give each hosted sparse-attention layer Emmy's program for its query and key norms and rope
    (:func:`~emmy.serving.gen_runner.query_key_graph`) on a step of up to ``rows`` tokens, in place of the fork's eager
    modules, about twenty small kernels per layer on a decode step; a wider step keeps the fork's. One instance per
    layer, lent the layer's two norm weights and the rotary cache, over one arena: the layers run one after another,
    and each consumes the outputs before the next runs. The program reads one row of positions, the text positions
    every rotary axis carries (``get_mrope_input_positions``), and the first ``positions`` rows of the rotary cache, the
    model's positions: M-RoPE caches four times as many for video, which a text position never reaches."""
    import torch
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    from emmy.compiler.backend.cuda.program import BufferArena
    from emmy.compiler.backend.plan_cache import PlanTemplateCache
    from emmy.compiler.dtype import get
    from emmy.serving.gen_runner import _compile_split, query_key_graph

    arena, plans = BufferArena(), PlanTemplateCache()
    for layer in layers:
        # Upstream's layer runs these norms and the rope inside its own fused kernel, and never calls the method below.
        if not isinstance(layer, Qwen4ExpQSAAttention) or getattr(layer, "use_fused_qsa_prepare", False):
            continue
        # The cache the fork's rope reads for a query of the model dtype.
        rope = layer.rotary_emb
        cos_sin = rope._match_cos_sin_cache_dtype(layer.q_norm.weight.new_empty(0, dtype=dtype))[:positions]
        dims = (layer.num_heads, layer.num_kv_heads, layer.head_dim, rope.rotary_dim, cos_sin.shape[0])
        graph, example = query_key_graph(*dims, layer.q_norm.variance_epsilon, dtype)
        lent = [layer.q_norm.weight.to(dtype), layer.k_norm.weight.to(dtype), cos_sin]
        program, _ = _compile_split(
            torch.nn.Module(),
            example,
            ["qkv", "positions"],
            get(str(dtype).removeprefix("torch.")),
            arena=arena,
            capacity=rows,
            aux_examples=dict(zip(("q_weight", "k_weight", "cos_sin"), lent, strict=True)),
            plan_cache=plans,
            twin="qk-norm-rope-sym",
            traced=graph,
        )

        def project(qkv, positions, program=program, lent=lent, fork=layer._project_qkv_gate, layer=layer):
            if qkv.shape[0] > rows:
                return fork(qkv, positions)
            query, key, gate = program.run_device_sym([qkv, positions[0] if positions.ndim == 2 else positions, *lent])
            return query, key, qkv[:, 2 * layer.q_size + layer.kv_size :], gate

        layer._project_qkv_gate = project


# The 1Cat fork, vLLM for Volta cards, where Emmy hosts these layers beside upstream vLLM's. Its two Volta kernels below
# exist nowhere else.
_SM70_FORK = importlib.util.find_spec("vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv") is not None


def _fork_fp16_projections(layers):
    """Move the hosted sublayers' unquantized projections onto the fork's single-token fp16 GEMV before the
    checkpoint loads, as the fork's own model does (``enable_qwen38_sm70_fp16_gemv``): every projection one of its
    role plans names, and the fused input of a Gated DeltaNet layer whose two input projections both moved. The fork
    admits that switch by its own architecture name, which serving replaces with Emmy's class, so the admission is
    made here. Each operator still checks its rows, dtype and card when it runs, and falls back to the plain
    linear."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import Qwen38SM70FP16LinearMethod, _plan_for

    for layer in layers:
        for child in layer.modules():
            weight = getattr(child, "weight", None)
            if (
                isinstance(child, LinearBase)
                and type(child.quant_method) is UnquantizedLinearMethod
                and weight is not None
                and weight.ndim == 2
                and _plan_for(str(getattr(child, "prefix", "")), tuple(weight.shape)) is not None
            ):
                child.quant_method = Qwen38SM70FP16LinearMethod()
        inputs = (getattr(layer, "in_proj_qkvz", None), getattr(layer, "in_proj_ba", None))
        if (
            all(isinstance(getattr(p, "quant_method", None), Qwen38SM70FP16LinearMethod) for p in inputs)
            and not getattr(layer, "gqa_interleaved_layout", True)
            and not getattr(layer, "disable_tp_for_ba_proj", True)
        ):
            layer.sm70_qwen38_fp16_fused_input = True


def _fork_one_pass_norms(layers):
    """Run each hosted Gated DeltaNet layer's gated output norm as one kernel at every width. The fork's exact fusion
    (``VLLM_SM70_RMSNORM_GATED_EXACT``) takes a decode step's rows; the fork compiles the wider steps, which run eager
    here, about eight kernels, so they take the norm's own one-pass kernel, float32 inside as the eager form is."""
    from vllm.model_executor.layers.layernorm import RMSNormGated, _sm70_gated_norm_shape_supported

    for layer in layers:
        norm = getattr(layer, "norm", None)
        if not isinstance(norm, RMSNormGated):
            continue

        def forward(x, z=None, norm=norm, narrow=norm._forward_method):
            supported = _sm70_gated_norm_shape_supported(x, z, norm.weight)
            return (narrow if supported else norm.forward_cuda)(x, z)

        norm._forward_method = forward


def _build_fork_ple(vllm_config, runner, n_layers, prefix):
    """The fork's n-gram PLE (``Qwen4ExpPLELayer``) for each local layer that reads it, keyed by the local index as a
    string. Qwen3.8-Flash-Next's ``ple_layer_ids`` name those layers one-indexed. The module holds the n-gram table and
    its lookup, the gate and the short convolution, and declares the convolution's per-request history as vLLM state
    under the absolute layer's ``ple`` prefix. Its table is numbered densely over the PLE layers, as the fork's own
    model numbers it."""
    config = getattr(vllm_config.model_config.hf_config, "text_config", vllm_config.model_config.hf_config)
    ids = sorted(set(getattr(config, "ple_layer_ids", None) or ()))
    if not ids:
        return {}
    import vllm.envs as envs
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401  upstream's PLE imports only after its model module
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer

    if getattr(envs, "VLLM_PLE_CPU_OFFLOAD", False):
        # The fork's offload process builds the model again by its architecture, on the meta device, which Emmy's
        # runner cannot be built on.
        raise ValueError("Emmy reads Qwen3.8-Flash-Next's n-gram table inside the worker; serve with VLLM_PLE_CPU_OFFLOAD=0")
    if not _SM70_FORK and getattr(config, "ple_embedding_dtype", None) is None:
        # Upstream's layer picks the table's format when it is built, off the quantization config serving hides from
        # vLLM or off this field. The checkpoint says how it stores the rows.
        from emmy.compiler.loader.safetensors import stored_dtype

        layer = min(ids) - 1
        table = f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        if stored_dtype(pinned_model_id(vllm_config.model_config), table) == "F8_E4M3":
            config.ple_embedding_dtype = "float8_e4m3fn"

    return {
        str(i): Qwen4ExpPLELayer(
            config, vllm_config=vllm_config, layer_idx=layer, ple_dense_layer_id=ids.index(layer + 1), prefix=f"{prefix}.layers.{layer}.ple"
        )
        for i in range(n_layers)
        if (layer := runner.global_layer_id(i)) + 1 in ids
    }


class _SharedRawEmbedding(nn.Module):
    """The token embedding vLLM's speculative-decoding drafter shares off the target model.

    The drafter reaches into ``target.model.embed_tokens`` and adopts it as its own embedding, so this module
    gathers from the table the runner gathers from, with no copy. vLLM's Gemma-4 MTP drafter applies the
    ``* sqrt(hidden)`` normalizer itself, so it needs the **raw, unscaled** rows: the runner folds an embed scale
    into its own table, except for a tied checkpoint, whose raw ``lm_head.weight`` it adopts at load
    (``adopt_embed_table``). ``validate`` checks that a scaled embedding was adopted raw.
    """

    def __init__(self, model: EmmyGenModel):
        super().__init__()
        # Not a registered submodule (``object.__setattr__``): the owner already owns this module,
        # so registering it back would make ``named_modules`` recurse through a cycle.
        object.__setattr__(self, "_model", model)

    @property
    def weight(self) -> torch.Tensor:
        return self._model.runner._embed_weight_dev

    def forward(self, input_ids):
        # Pure gather, no guards: vLLM torch.compiles the drafter's forward (this module included),
        # and dynamo cannot trace ``data_ptr()`` — the check runs once, eagerly, in ``validate``.
        return F.embedding(input_ids.long(), self.weight)

    def validate(self):
        """One-time eager check, from ``load_weights`` after the adopt hand-off, that a scaled embedding is the raw
        tied head the runner adopted. Same storage, not object identity: ``Tensor.data`` yields a fresh view each
        access."""
        runner = self._model.runner
        if getattr(runner, "_embed_scale", 1.0) == 1.0:
            return
        head = getattr(self._model.lm_head, "weight", None)
        if self.weight is None or head is None or self.weight.data_ptr() != head.data_ptr():
            raise RuntimeError(
                "EmmyGenModel MTP shim: this target scales its embedding, and only a tied target's raw table can "
                "be shared with the draft head, which applies the scale itself (e.g. gemma-4)."
            )


class _EmmyTargetInner(nn.Module):
    """The ``.model`` attribute vLLM's spec-decode drafter expects on a target model.

    Stock vLLM model classes nest their trunk under ``.model`` and the drafter reads
    ``target.model.embed_tokens`` from it to share the embedding. EmmyGenModel keeps its trunk
    (embedding included) inside the emmy runner, not a vLLM-style ``.model`` submodule, so this thin
    container re-exposes just that one attribute — the shim's whole compatibility surface."""

    def __init__(self, embed_tokens: nn.Module):
        super().__init__()
        self.embed_tokens = embed_tokens


def _captures_cuda_graphs(vllm_config) -> bool:
    """Whether this boot records whole-step CUDA graphs: not under ``--enforce-eager``, and only when the
    compilation config asks for a capture mode other than ``NONE``."""
    mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
    return not vllm_config.model_config.enforce_eager and (mode is None or getattr(mode, "name", str(mode)) != "NONE")


def _gdn_state_layout(config, dtype):
    """``(shapes, dtypes)`` of one request's state for one GDN layer, in the order vLLM stores them: the
    convolution history ``[conv_dim, kernel]`` in the trunk dtype, then the recurrent matrix
    ``[value heads, key head dim, value head dim]`` in float32. These are the ``history`` and ``state``
    inputs of a GDN layer program, without their leading axis."""
    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim
    history = (2 * key_dim + value_dim, config.linear_conv_kernel_dim)
    state = (config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)
    return (history, state), (dtype, torch.float32)


def _hosts_gdn(config) -> bool:
    """Whether the engine hosts this checkpoint's GDN layers: a hyper-connection model's token mixers are the
    fork's (Qwen3.8-Flash-Next), so its Gated DeltaNet runs as vLLM's own layer, not as an Emmy program."""
    return int(getattr(config, "hc_count", 0) or 0) > 1


@dataclass
class _GdnMetadata(LinearAttentionMetadata):
    """vLLM's linear-attention metadata for one GDN cache group, plus what a GDN layer reads without a
    device read: ``requests`` holds each request's token range ``(start, end)`` in the step on the host,
    and ``blocks`` the KV cache block its state starts from on the device, as int64. Under speculative
    decoding ``verify`` marks, on the host, the requests in a verify step, and ``writes[i, t]`` is the block
    that takes request ``i``'s state after its row ``t``; ``writes`` is ``None`` otherwise."""

    requests: tuple[tuple[int, int], ...]
    blocks: torch.Tensor
    verify: tuple[bool, ...]
    writes: torch.Tensor | None


class _GdnMetadataBuilder(_CountingLinearBuilder):
    """vLLM's linear-attention builder, extended to :class:`_GdnMetadata`. vLLM's own metadata holds the
    token ranges only as device tensors, and a GDN layer reading them back would drain the CPU lead of
    vLLM's async scheduling once per step.

    Under speculative decoding vLLM gives a request ``1 + k`` state blocks and, after a verify step, the
    number of tokens it accepted on the device: the state after its last accepted token is in block
    ``accepted - 1``, and a verify step keeps the state after its row ``t`` in block ``t``. A request still
    in its prompt has ``-1`` draft tokens, known on the host, and keeps its state in block 0. vLLM passes
    both counts only to the builder classes it knows, so this one derives from one of them.

    vLLM never zeroes a GDN state block, so the builder zeroes the blocks of every request the step
    starts, in every layer of its cache group. It runs on the host each step, before the forward, so the
    forward holds no branch on whether a request is new. A request is new when its sequence is exactly
    its scheduled tokens (no token computed yet); ``seq_lens_cpu_upper_bound`` counts every draft token
    as accepted, so it is exact for a prompt and never matches a verify step. A 1-token prompt arrives
    shaped like a decode step, and its sequence length is what tells it apart."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # A captured decode step reads the block indices from the address it was recorded with.
        scheduler = vllm_config.scheduler_config
        rows = max(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
        # From the config, not the counting base's ``num_spec_tokens``: the fallback base has no such attribute.
        self._draft_tokens = vllm_config.num_speculative_tokens if vllm_config.speculative_config is not None else 0
        self._blocks = torch.zeros(rows, dtype=torch.long, device=device)
        self._writes = torch.zeros(rows, 1 + self._draft_tokens, dtype=torch.long, device=device)

    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, *, num_accepted_tokens=None, num_decode_draft_tokens_cpu=None
    ):
        m = common_attn_metadata
        base = LinearAttentionMetadataBuilder.build(self, common_prefix_len, m, fast_build)
        n = base.state_indices_tensor.shape[0]
        blocks = self._blocks[:n]
        bounds = m.query_start_loc_cpu.tolist()
        requests = tuple(zip(bounds[:-1], bounds[1:], strict=True))
        if num_accepted_tokens is None:
            blocks.copy_(base.state_indices_tensor)
            verify, writes = (False,) * n, None
        else:
            drafting = num_decode_draft_tokens_cpu[:n] >= 0
            verify = tuple(drafting.tolist())
            mode = getattr(self.vllm_config.cache_config, "mamba_cache_mode", "align")
            table = mamba_get_block_table_tensor(m.block_table_tensor, m.seq_lens, self.kv_cache_spec, mode)[:n, : 1 + self._draft_tokens]
            writes = self._writes[:n, : table.shape[1]]
            writes.copy_(table)
            column = torch.where(async_tensor_h2d(drafting, m.query_start_loc.device), num_accepted_tokens[:n] - 1, 0)
            blocks.copy_(writes.gather(1, column.long()[:, None])[:, 0])
        lengths = m.seq_lens_cpu_upper_bound.tolist()
        context = self.vllm_config.compilation_config.static_forward_context
        caches = [cache for name in self.layer_names for cache in context[name].kv_cache]
        for i, ((start, end), length) in enumerate(zip(requests, lengths, strict=True)):
            if length == end - start > 0:  # a padding row of a captured step has no token
                for cache in caches:
                    cache.index_fill_(0, blocks[i : i + 1], 0)
        return _GdnMetadata(
            **{field.name: getattr(base, field.name) for field in fields(base)},
            requests=requests,
            blocks=blocks,
            verify=verify,
            writes=writes,
        )


class _GdnBackend(LinearAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return _GdnMetadataBuilder


class _GdnStateLayer(nn.Module, MambaBase):
    """One GDN layer's per-request state, as vLLM sees it. vLLM allocates the state in its KV cache
    blocks, frees it with the request, and binds the cache here as ``kv_cache``: ``(history, state)``,
    each with the KV cache block index as its leading axis. The runner computes the layer; this module
    only declares the layout, and has no weights."""

    def __init__(self, vllm_config, layout, prefix):
        super().__init__()
        self._shapes, self._dtypes = layout
        self.prefix = prefix
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        context[prefix] = self

    def get_state_shape(self):
        return self._shapes

    def get_state_dtype(self):
        return self._dtypes

    @property
    def mamba_type(self):
        # The plain linear-attention backend: its metadata carries each request's token range, sequence
        # length and state block, and none of the kernel-specific inputs of vLLM's own GDN layer.
        return MambaAttentionBackendEnum.LINEAR

    def get_attn_backend(self):
        return _GdnBackend


class EmmyGenModel(nn.Module, SupportsPP, SupportsMRoPE):
    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        mc = vllm_config.model_config
        # Multimodal wrappers (gemma-4 "unified") nest the text attributes (layer_types,
        # rope_parameters, sliding_window, vocab/hidden size, final softcap) under ``text_config``.
        config = getattr(mc.hf_config, "text_config", mc.hf_config)
        self.config = config
        self.dtype = mc.dtype
        # Revision-tagged: ``load_weights`` re-opens the checkpoint for an EXL3- or NVFP4-coded head,
        # and the runner resolves it again for the trace — both must land on the rung vLLM was pinned to.
        self._model_id = pinned_model_id(mc)
        pp = get_pp_group()
        self._pp_rank = pp.rank_in_group
        self._pp_size = pp.world_size
        self.start_layer, self.end_layer = _pipeline_layer_range(config.num_hidden_layers, pp)
        self._is_first_rank = self.start_layer == 0
        self._is_last_rank = self.end_layer == config.num_hidden_layers
        # A coded head an eligible spec names stays coded and runs as a compiled program (``CodedHead``);
        # otherwise ``load_weights`` decodes it into vLLM's parameter. EXL3's codes are read here, where
        # its spec needs them; an NVFP4 head's spec needs only the config, and its codes load later.
        self._coded_head_source = _coded_lm_head_source(self._model_id) if self._is_last_rank else None
        self._coded_head_spec = None
        head = dict(
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            tensor_parallel_size=vllm_config.parallel_config.tensor_parallel_size,
            tied=getattr(config, "tie_word_embeddings", False),
        )
        if self._coded_head_source is not None:
            self._coded_head_spec = Exl3HeadSpec.from_source(self._coded_head_source, **head)
        elif self._is_last_rank and (qdir := nvfp4_head_dir(self._model_id)) is not None:
            self._coded_head_spec = Nvfp4HeadSpec.from_config(dtype=_trunk_dtype_str(mc.dtype), checkpoint=qdir, **head)
        # The rows one step samples: every request's next token, and a verify step's draft tokens too.
        spec_decode = vllm_config.speculative_config
        draft = spec_decode.num_speculative_tokens if spec_decode is not None else 0
        self._coded_head_rows = vllm_config.scheduler_config.max_num_seqs * (1 + (draft or 0))

        # Per-layer sliding/global attention (Gemma-3/4) IS supported: each vLLM Attention below
        # gets its layer's window and each layer its own-theta RoPE. A single uniform sliding
        # window (Qwen2-style ``use_sliding_window``) and dual-chunk are NOT wired — reject those.
        layer_types = getattr(config, "layer_types", None)
        if getattr(config, "use_sliding_window", False) and getattr(config, "sliding_window", None):
            raise NotImplementedError("EmmyGenModel: uniform sliding-window attention is not supported")
        if getattr(config, "dual_chunk_attention_config", None):
            raise NotImplementedError("EmmyGenModel: dual-chunk attention is not supported")

        max_batched = vllm_config.scheduler_config.max_num_batched_tokens
        decode_bucket = emmy_config.gen_decode_bucket()
        capacity, prefill_bucket = prefill_widths(vllm_config)
        # Routed experts are sliced across the tensor-parallel group along their intermediate axis:
        # every rank holds 1/world of EVERY expert (a rank cannot hold whole experts of the models
        # this exists for — one DeepSeek V4 stage's experts alone outweigh a 32 GB card), runs the
        # same picks, and the group all-reduce (installed below) sums the slices. Every rank doing
        # the same work is what keeps the ranks in step and the fixed-slot decode tier legal.
        tp = get_tp_group()
        expert_slice = (tp.rank_in_group, tp.world_size) if tp.world_size > 1 else None
        self.runner = EmmyGenRunner.create(
            model_id=self._model_id,
            dtype_str=_trunk_dtype_str(mc.dtype),
            decode_bucket=decode_bucket,
            max_tokens=capacity,
            prefill_bucket=prefill_bucket,
            layer_range=(self.start_layer, self.end_layer),
            include_embed=self._is_first_rank,
            include_norm=self._is_last_rank,
            expert_slice=expert_slice,
            # A verify step's widest request: the token it continues from and every draft token.
            verify_width=vllm_config.num_speculative_tokens + 1 if vllm_config.speculative_config is not None else 0,
        )
        if max_batched and max_batched > max(self.runner.prefill_capacity, self.runner.prefill_bucket + self.runner.rider_width):
            # The over-cap headroom was granted on the promise of the split; if the twin
            # families it needs failed to build, an over-wide step would silently take the
            # per-layer host numpy path — refuse the boot instead.
            raise ValueError(
                f"max_num_batched_tokens={max_batched} needs the chunk+decode twin split, which is "
                f"unavailable (prefill_bucket={self.runner.prefill_bucket}, rider_width={self.runner.rider_width}); "
                f"serve with --max-num-batched-tokens {self.runner.prefill_capacity} or lower"
            )
        n_layers = self.runner.num_layers
        # The pipeline boundary transports whatever the SEAM carries — the flattened hyper-connection
        # stream stack for DeepSeek V4, the plain hidden vector otherwise. Re-deriving it from the
        # config here would silently truncate every stage transition to one stream's worth.
        self.make_empty_intermediate_tensors = _hidden_intermediate_tensors_factory(self.runner.carrier_size, self.runner.residual_dtype)

        # AUTHORITATIVE MoE capture guard (the serve command's config probe is best-effort UX
        # only): a decode step is capture-legal while the runner's FIXED-SLOT tier serves it
        # (``_moe_combine_slots`` — fixed launch set, no host sync): one token on a rank holding
        # whole experts, up to the decode bucket where each rank holds a slice of every expert.
        # Every wider step rides the routed dispatch, which host-syncs and cannot be recorded —
        # so capture sizes above that width, or a boot where the fixed-slot tier failed to build
        # (M=1 expert compile failure, or a schedule that stages weights through TMA
        # descriptors), are rejected LOUDLY here.
        # Failing with the real reason beats the cryptic CUDA 'operation not permitted during
        # stream capture' crash vLLM's capture pass would hit later.
        if self.runner._moe is not None and _captures_cuda_graphs(vllm_config):
            width = self.runner.moe_slot_width
            if not width:
                raise ValueError(
                    "MoE decode capture needs the fixed-slot expert tier, which is unavailable on this "
                    "boot (the M=1 expert program failed to build, or its schedule stages weights through "
                    "TMA descriptors — see the gen_runner warnings above); serve with --enforce-eager"
                )
            sizes = getattr(vllm_config.compilation_config, "cudagraph_capture_sizes", None) or []
            over = sorted(s for s in sizes if s > width)
            if over:
                raise ValueError(
                    f"MoE decode capture is limited to capture sizes up to {width} (the fixed-slot tier "
                    f"covers no wider step on this boot; wider decode steps run the routed dispatch "
                    f"eager) — capture sizes {over} exceed that; use cudagraph_capture_sizes [1] (the "
                    f"emmy serve --runner generate default for MoE) or --enforce-eager"
                )

        sliding_window = getattr(config, "sliding_window", None)

        def _layer_window(i):
            # Gemma sliding layers get the config window; global layers (and homogeneous
            # full-causal models with no layer_types) get None → plain causal.
            if layer_types is not None and layer_types[self.runner.global_layer_id(i)] == "sliding_attention":
                return sliding_window
            return None

        # Attention sinks (gpt-oss): a per-layer ``sinks`` weight, shape [num_heads], that the
        # attention softmax treats as one extra always-present logit column. The config carries
        # no flag — sinks exist purely as checkpoint weights — so key on the architecture.
        # Passing ``sinks=`` into ``Attention`` makes vLLM's backend selection sinks-aware
        # (on sm_120 it lands on TRITON_ATTN; FA2 and FlashInfer both reject sinks there); the
        # params are the second vLLM-owned weight beside ``lm_head`` (``load_weights`` claims
        # ``*.self_attn.sinks``).
        self.sinks = None
        if getattr(config, "model_type", None) == "gpt_oss":
            self.sinks = nn.ParameterList(
                [nn.Parameter(torch.empty(self.runner.layer_meta(i)[1], dtype=mc.dtype), requires_grad=False) for i in range(n_layers)]
            )

        # GDN layers (Qwen3.5 / Qwen3.8 ``linear_attention``): the runner computes the whole layer, and
        # vLLM keeps each request's recurrent state in its KV cache blocks. One state layer per GDN
        # layer declares that state to vLLM; an attention layer holds ``None`` here, and a GDN layer
        # holds ``None`` among the attention modules below.
        gdn_layers = [self.runner.layer_meta(i) is None for i in range(n_layers)]
        if any(gdn_layers):
            self._check_gdn_serving(vllm_config)
        self.gdn_state = nn.ModuleList(
            _GdnStateLayer(
                vllm_config, _gdn_state_layout(config, mc.dtype), f"{prefix}.layers.{self.runner.global_layer_id(i)}.linear_attn"
            )
            if gdn
            else None
            for i, gdn in enumerate(gdn_layers)
        )

        # One real vLLM Attention per layer — unique prefix (vLLM keys static_forward_context /
        # cache-spec discovery by it and rejects duplicates). No weights (except sinks, above).
        # per_layer_sliding_window makes vLLM's paged attention window that layer (and size its
        # KV-cache spec accordingly).
        # Dims come from the runner PER LAYER: Gemma-4's global layers use a larger head_dim than
        # its sliding ones, so a single (num_heads, head_dim) would misshape the global layers.
        # A hyper-connection architecture hands the WHOLE attention sublayer to the engine (see
        # ``hyper_connection_seam``): its projections, compressors, indexer, paged FP8 cache insert
        # and grouped output projection are fused with caches Emmy never sees, so there is no q/k/v
        # to hand a vLLM ``Attention`` and no external RoPE to apply.
        self.fork_attn = None
        if self.runner.hc_mult > 1:
            self.fork_attn = nn.ModuleList(_build_fork_attention(vllm_config, self.runner, n_layers, prefix))
            if any(isinstance(module, MambaBase) for module in self.fork_attn):
                self._check_gdn_serving(vllm_config, hosted=True)
            self.fork_ple = nn.ModuleDict(_build_fork_ple(vllm_config, self.runner, n_layers, prefix))
            # The sublayers' one argument beside positions and hidden states: DeepSeek's takes
            # ``llama_4_scaling``, Qwen's sparse attention an ``output`` buffer.
            self._fork_attn_args = {"llama_4_scaling": None}
            if getattr(config, "indexer_n_heads", None) is not None:
                # The fork's Qwen layers write into a buffer they are handed; upstream's return their output.
                self._fork_fills_output = any("output" in inspect.signature(type(m).forward).parameters for m in self.fork_attn)
                self._fork_attn_args = {"output": None} if self._fork_fills_output else {}
            self.attn = nn.ModuleList()
            self.rotary_emb = nn.ModuleList()
        else:
            attn = []
            for i in range(n_layers):
                if gdn_layers[i]:
                    attn.append(None)
                    continue
                global_i = self.runner.global_layer_id(i)
                hd, nh, nkv, scaling = self.runner.layer_meta(i)
                attn.append(
                    Attention(
                        nh,
                        hd,
                        scaling,
                        num_kv_heads=nkv,
                        cache_config=vllm_config.cache_config,
                        quant_config=vllm_config.quant_config,
                        per_layer_sliding_window=_layer_window(i),
                        prefix=f"{prefix}.layers.{global_i}.self_attn.attn",
                        **({"sinks": self.sinks[i]} if self.sinks is not None else {}),
                    )
                )
            self.attn = nn.ModuleList(attn)
            # RoPE is NOT in Attention. One module per layer (applied between pre and attn): homogeneous
            # models share a single rotary; Gemma-3/4 keys theta AND head_dim on layer type (local/global).
            max_pos = _rope_cache_limit(mc, config)
            self.rotary_emb = nn.ModuleList(_build_rotaries(config, self.runner, n_layers, max_pos, mc.dtype))

        # A rank's routed output is its slice's PARTIAL sum; the group reduction completes it before
        # the placement closes the layer.
        if tp.world_size > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            self.runner._reduce_routed = tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.fused_moe import fused_topk

        self.runner._softmax_topk = fused_topk

        # vLLM owns the output head on the last pipeline rank; the runner owns only its
        # absolute decoder interval plus the first-rank embedding / last-rank final norm.
        self.lm_head = (
            ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.lm_head",
            )
            if self._is_last_rank and self._coded_head_spec is None
            else PPMissingLayer()
        )
        # Gemma-4 softcaps final logits (``final_logit_softcapping``, e.g. 30.0); other models leave
        # it None (no-op). Passed to the LogitsProcessor exactly as stock vLLM's gemma3 does.
        self.logits_processor = LogitsProcessor(
            config.vocab_size,
            logits_as_input=self._coded_head_spec is not None,
            scale=getattr(config, "logit_scale", 1.0),
            soft_cap=getattr(config, "final_logit_softcapping", None),
        )
        # The checkpoint's generation config may list tokens to suppress outright (gemma-4 lists
        # the mm delimiters '<image|>'/'<audio|>'; a degenerate text prompt can genuinely rank
        # one top-1, and an emitted mm token decodes to empty text). HF generate honors the
        # list; stock vLLM's gemma4 models -inf those ids in compute_logits — mirror that.
        gen_cfg = vllm_config.model_config.try_get_generation_config()
        self._suppress_token_ids = gen_cfg.get("suppress_tokens") if gen_cfg else None
        # ``EMMY_GEN_ALIAS_ATTN`` — write attention output directly into the M=1 post twin's
        # ``attn_out`` input backing (the seam-copy closer; see ``config.gen_alias_attn``).
        self._alias_attn = bool(emmy_config.gen_alias_attn())

        # Speculative-decoding shim: vLLM's MTP drafter reaches into ``target.model.embed_tokens`` to share
        # the target's embedding with the draft head. The runner keeps the trunk (embedding included) outside
        # a vLLM-style ``.model`` submodule, so expose that one attribute over the table the runner gathers
        # from, no copy. Only built when a draft is configured; plain serving is untouched. A draft head of
        # the kind Emmy compiles (``vllm_model_mtp``) is served by Emmy's class.
        if getattr(vllm_config, "speculative_config", None) is not None:
            if self._pp_size != 1:
                raise NotImplementedError("EmmyGenModel: speculative decoding is not supported with pipeline parallelism")
            self.model = _EmmyTargetInner(_SharedRawEmbedding(self))
            from emmy.serving.vllm_model_mtp import use_for_draft

            use_for_draft(vllm_config)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        # Snapshot BEFORE this uncaptured call so a short probe can delimit the preceding
        # workload. Captured decode replay still updates the device counters because the
        # scatter itself lives inside the graph; only this host read is capture-excluded.
        self.runner.maybe_log_routing_histogram()
        device = positions.device
        # Under M-RoPE (Qwen3.5 / Qwen3.8: ``mrope_section`` in the rope parameters) vLLM hands positions
        # as ``[3, T]``, one row per rotary axis; the per-layer rotary modules take either form.
        t = int(positions.shape[-1])
        # Every rank clamps the step's ids (vLLM hands them to all pipeline stages): the first rank
        # embeds them, and any rank's hash-routed MoE layers select experts by them. The clamp
        # guards vLLM's _dummy_run garbage-id profiling batches (out-of-vocab → IndexError).
        ids = input_ids.clamp(0, self.config.vocab_size - 1) if input_ids is not None else None
        if self._is_first_rank:
            if inputs_embeds is not None:
                hidden = inputs_embeds
            else:
                hidden = self.runner.embed_device(ids)
        else:
            if intermediate_tensors is None:
                raise ValueError("a non-first pipeline stage requires intermediate_tensors")
            hidden = intermediate_tensors["hidden_states"]
        # Device-resident forward for EVERY width the compiled programs cover: decode
        # (T <= bucket, the captured static twins), prefill / mixed chunked-prefill steps
        # (bucket < T <= prefill_capacity, the symbolic programs via ``run_device_sym``),
        # AND rider-carrying full-chunk steps (prefill_bucket < T <= prefill_bucket +
        # rider_width, the chunk+decode twin row split) — no per-layer host numpy
        # round-trip. The numpy path below survives only as the fallback for a runner built
        # without capacity (the standalone oracle) or an over-coverage T.
        decode_ok = self.runner.has_device_decode and 0 < t <= self.runner.decode_bucket
        prefill_ok = 0 < t <= max(self.runner.prefill_capacity, self.runner.prefill_bucket + self.runner.rider_width)
        if (decode_ok or prefill_ok) and self.fork_attn is not None:
            return self._forward_streams(hidden, positions, ids, kwargs)
        if decode_ok or prefill_ok:
            return self._forward_device(hidden, positions, ids)
        if self.fork_attn is not None:
            # The host numpy fallback carries q/k/v across the seam and has no stream form; a step
            # this wide would silently take the wrong path rather than run slowly.
            raise ValueError(
                f"token width {t} exceeds the compiled widths for this hyper-connection model "
                f"(prefill capacity {self.runner.prefill_capacity}); lower --max-num-batched-tokens"
            )
        if self.runner.residual_dtype == torch.bfloat16:
            raise ValueError(
                f"BF16 token width {t} exceeds the compiled widths (prefill capacity {self.runner.prefill_capacity}); "
                "lower --max-num-batched-tokens"
            )
        hidden_np = hidden.detach().cpu().numpy()
        for layer in range(self.runner.num_layers):
            residual_np = hidden_np
            q_np, k_np, v_np, *gate = self.runner.forward_layer_pre(layer, hidden_np, positions)
            q = torch.from_numpy(np.ascontiguousarray(q_np)).to(device)
            k = torch.from_numpy(np.ascontiguousarray(k_np)).to(device)
            v = torch.from_numpy(np.ascontiguousarray(v_np)).to(device)
            q, k = self.rotary_emb[layer](positions, q, k)  # A2: per-layer RoPE (Gemma local/global theta)
            # Some rotary impls (e.g. 0.22's proportional Gemma4 rope) promote to fp32; flash-attn
            # rejects anything but fp16/bf16, so restore the trunk dtype (no-op when already right).
            q, k = q.to(self.dtype), k.to(self.dtype)
            attn_out = self.attn[layer](q, k, v)  # vLLM paged attention (pulls attn_metadata from forward context)
            hidden_np = self.runner.forward_layer_post(layer, attn_out.detach().cpu().numpy(), residual_np, *gate)
        if self._is_last_rank:
            hidden_np = self.runner.final_norm(hidden_np)
            return torch.from_numpy(np.ascontiguousarray(hidden_np)).to(device)
        return IntermediateTensors({"hidden_states": torch.from_numpy(np.ascontiguousarray(hidden_np)).to(device)})

    def _forward_streams(self, hidden, positions, token_ids, engine_inputs):
        """Device-resident forward for a hyper-connection architecture (DeepSeek V4, Qwen3.8-Flash-Next).

        ``hidden`` is the flattened residual-stream carrier. Per layer: Emmy's ``pre`` collapses the
        streams and normalizes, the engine-owned sublayer runs the whole of attention against its own
        paged caches, and Emmy's ``post`` mixes the result back onto the streams, runs the
        feed-forward collapse, norm and shared expert, and closes with the routed combine (reduced
        across the expert shards inside the runner). A layer with an n-gram PLE first adds the PLE's
        output to the streams, as the fork's layer does; it reads ``engine_inputs``, each request's
        start in the step and the tokens before it, which the fork's model state hands the forward."""
        for layer in range(self.runner.num_layers):
            if str(layer) in self.fork_ple:
                ple_inputs = (engine_inputs["query_start_loc"], engine_inputs["ngram_context"])
                hidden = hidden + self.fork_ple[str(layer)](hidden, token_ids, *ple_inputs)
            carrier = hidden
            x = self.runner.forward_layer_pre_device(layer, carrier)
            x = (x[0] if isinstance(x, tuple) else x).to(self.dtype)
            mixer = self.fork_attn[layer]
            if isinstance(mixer, MambaBase) and self._fork_fills_output:
                # The fork's Gated DeltaNet layer writes its output into the buffer it is handed, as the fork's layer
                # calls it: the post program's own input.
                attn_out = self.runner.seam_input("post", layer, x)
                attn_out = torch.empty_like(x) if attn_out is None else attn_out
                mixer(hidden_states=x, output=attn_out)
            elif isinstance(mixer, MambaBase):
                attn_out = mixer(hidden_states=x)
            else:
                attn_out = mixer(positions=positions, hidden_states=x, **self._fork_attn_args)
            hidden = self.runner.forward_layer_post_device(layer, attn_out, carrier, token_ids=token_ids)
        if self._is_last_rank:
            return self.runner.final_norm_device(hidden)
        return IntermediateTensors({"hidden_states": hidden})

    def _forward_device(self, hidden, positions, token_ids=None):
        """Device-resident decode forward (T <= decode_bucket): q/k/v and attn_out stay CUDA
        tensors through RoPE + vLLM attention — no per-layer numpy↔torch host hop."""
        pointed = self._point_gdn(hidden.shape[0])
        for layer in range(self.runner.num_layers):
            if self.gdn_state[layer] is not None:
                hidden = self._forward_gdn(layer, hidden, token_ids, pointed=pointed)
                continue
            residual = hidden
            # A gated layer's fourth tensor is its attention output gate; it skips attention and goes to ``post``.
            q, k, v, *gate = self.runner.forward_layer_pre_device(layer, hidden)
            q, k = self.rotary_emb[layer](positions, q, k)  # A2: per-layer RoPE (Gemma local/global theta)
            q, k = q.to(self.dtype), k.to(self.dtype)  # rotary may promote to fp32; flash-attn needs fp16/bf16
            attn_out = self._attn_aliased(layer, q, k, v) if self._alias_attn else None  # A4: any tier; the backing router decides
            if attn_out is None:
                attn_out = self.attn[layer](q, k, v)  # vLLM paged attention
            hidden = self.runner.forward_layer_post_device(layer, attn_out, residual, *gate)
        if self._is_last_rank:
            return self.runner.final_norm_device(hidden)
        return IntermediateTensors({"hidden_states": hidden})

    def get_mrope_input_positions(self, input_tokens, mm_features):
        """M-RoPE positions for a text prompt: vLLM asks for them whenever the config carries ``mrope_section``
        (Qwen3.5 / Qwen3.8), and for text every rotary axis carries the plain token position. This class serves
        text only (``EmmyGenQwenVLModel`` serves the images), so a prompt with multimodal features is refused."""
        if mm_features:
            raise NotImplementedError("EmmyGenModel serves text only: multimodal inputs are not supported")
        positions = torch.arange(len(input_tokens), dtype=torch.int64).unsqueeze(0).expand(3, -1)
        return positions, 0

    @classmethod
    def _check_gdn_serving(cls, vllm_config, *, hosted=False):
        """Refuse, with the reason, what serving a model with GDN layers does not support. A GDN layer the engine
        hosts (``hosted``) keeps its state in vLLM's own Gated DeltaNet layer, so only the class must declare it;
        the rest guards the GDN programs Emmy runs."""
        if not getattr(cls, "is_hybrid", False):
            raise ValueError(
                "this checkpoint has GDN (linear_attention) layers; serve it with the architecture "
                "EmmyGenHybridModel, which declares their per-request state to vLLM"
            )
        if hosted:
            if getattr(vllm_config.cache_config, "mamba_cache_mode", "align") == "all":
                raise NotImplementedError(
                    "the fork's own model refuses mamba_cache_mode 'all' for its Gated DeltaNet layers; serve with --mamba-cache-mode align"
                )
            return
        if vllm_config.speculative_config is not None and _CountingLinearBuilder is LinearAttentionMetadataBuilder:
            raise NotImplementedError(
                "speculative decoding on a model with GDN layers needs vLLM >= 0.25: this vLLM does not pass a verify "
                "step's accepted-token counts to the GDN state builder, so each verify step would read the wrong state"
            )
        if vllm_config.cache_config.enable_prefix_caching:
            raise NotImplementedError(
                "prefix caching is not supported on a model with GDN layers: a request keeps one recurrent "
                "state and no snapshot that a cached prefix could resume from; serve with --no-enable-prefix-caching"
            )
        mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
        if _captures_cuda_graphs(vllm_config) and getattr(mode, "name", str(mode)) != "FULL_DECODE_ONLY":
            raise ValueError(
                "a model with GDN layers captures CUDA graphs of decode steps only (cudagraph_mode "
                "FULL_DECODE_ONLY): a GDN layer runs request after request over token ranges it reads on the "
                "host, and a capture records the ranges of its own step, which only a uniform decode step "
                "repeats; serve with FULL_DECODE_ONLY or --enforce-eager"
            )

    @staticmethod
    def _alone(metadata, t):
        """Whether a GDN layer's step of ``t`` tokens is one request's, outside a verify step."""
        return metadata.requests == ((0, t),) and not metadata.verify[0]

    def _point_gdn(self, t):
        """For a step that runs one request alone, point every GDN layer's state outputs at that request's blocks
        with one launch (:meth:`EmmyGenRunner.point_gdn_layers`) and return ``True``; otherwise each layer fills
        its own page table per request."""
        modules = [module for module in self.gdn_state if module is not None]
        metadata = get_forward_context().attn_metadata if modules else None
        if metadata is None or not self._alone(metadata[modules[0].prefix], t):
            return False
        caches = [None if module is None else module.kv_cache[::-1] for module in self.gdn_state]
        blocks = [None if module is None else metadata[module.prefix].blocks[:1] for module in self.gdn_state]
        self.runner.point_gdn_layers(caches, blocks)
        return True

    def _forward_gdn(self, layer, hidden, token_ids=None, pointed=False):
        """One GDN layer over a step that may hold the tokens of several requests.

        The layer's metadata (:class:`_GdnMetadata`) gives, per request, its token range in the step on
        the host and the KV cache blocks of its state on the device; its builder has already zeroed the
        blocks of the requests the step starts. Nothing is read back from the device: a read would wait
        until the GPU drained the work vLLM's async scheduling queues ahead of it. The runner runs the
        layer for one request after another, each on its own blocks; a verify request keeps the state
        after each of its rows. A request alone in the step takes the program's own output rows, with no copy
        into a step-wide tensor; ``pointed`` says its page table already points at its blocks
        (:meth:`_point_gdn`). A layer's routed experts then run once over the whole step."""
        module = self.gdn_state[layer]
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            # vLLM's memory-profiling run carries no metadata and no request: run on a scratch state,
            # so that the programs' own memory still falls inside the profiled footprint.
            scratch = [
                torch.zeros(1, *shape, dtype=dtype, device=hidden.device)
                for shape, dtype in zip(module.get_state_shape(), module.get_state_dtype(), strict=True)
            ]
            block = torch.zeros(1, dtype=torch.long, device=hidden.device)
            out = self.runner.forward_layer_gdn_device(layer, hidden, scratch[1], scratch[0], block)
            return self.runner.finish_layer_gdn(layer, out, token_ids)
        metadata = metadata[module.prefix]
        history_cache, state_cache = module.kv_cache
        if self._alone(metadata, hidden.shape[0]):
            out = self.runner.forward_layer_gdn_device(layer, hidden, state_cache, history_cache, metadata.blocks[:1], pointed=pointed)
            return self.runner.finish_layer_gdn(layer, out, token_ids)
        out = self.runner.gdn_outputs(layer, hidden)
        for i, (start, end) in enumerate(metadata.requests):
            block, rows = metadata.blocks[i : i + 1], [o[start:end] for o in out]
            if metadata.verify[i] and end > start:
                writes = metadata.writes[i, : end - start]
                self.runner.forward_layer_gdn_rows_device(layer, hidden[start:end], state_cache, history_cache, block, writes, rows)
            else:
                self.runner.forward_layer_gdn_device(layer, hidden[start:end], state_cache, history_cache, block, out=rows)
        return self.runner.finish_layer_gdn(layer, out, token_ids)

    def _attn_aliased(self, layer, q, k, v):
        """vLLM paged attention writing INTO the post program's ``attn_out`` input backing —
        whichever tier :meth:`post_attn_backing` routes these rows to (M=1, the decode bucket, the
        exact prefill chunk, or the symbolic program), not the M=1 twin alone —
        ``Attention.forward`` minus its own output allocation, so ``run_device``'s prefix upload
        self-copy-skips (the seam copy drops out of the captured decode graph). Returns ``None``
        to fall back to the ordinary module call (no tier covers these rows, or the layer still
        owes its one-shot kv-scale calculation)."""
        attn = self.attn[layer]
        if getattr(attn, "calculate_kv_scales", False):  # gone from vLLM 0.29's Attention
            # ONE-SHOT: the fallback module call below runs ``maybe_calc_kv_scales``, which
            # clears the flag for this layer, so the alias resumes from the next step on.
            # (Off by default anyway — ``--calculate-kv-scales`` is deprecated in vLLM 0.23;
            # unless the checkpoint carries q/k/v scales they stay 1.0.)
            return None
        out = self.runner.post_attn_backing(layer, rows=q.shape[0])
        if out is None or out.dtype != q.dtype:
            return None
        if getattr(attn, "query_quant", None) is not None and attn.impl.supports_quant_query_input:
            # ``--kv-cache-dtype fp8*``: vLLM statically quantizes the QUERY to the cache dtype
            # before the backend call. Replicated here (dtype-checking ``out`` against the
            # PRE-quant q first — the attention output keeps the original query dtype, exactly
            # as ``Attention.forward``'s ``output_dtype`` does).
            q, _ = attn.query_quant(q, attn._q_scale)
        query = q.view(-1, attn.num_heads, attn.head_size)
        key = k.view(-1, attn.num_kv_heads, attn.head_size)
        value = v.view(-1, attn.num_kv_heads, attn.head_size_v)
        output = out.view(-1, attn.num_heads, attn.head_size_v)
        kv_dep = None
        update_kv = not attn.attn_backend.forward_includes_kv_cache_update and attn.kv_sharing_target_layer_name is None
        if attn.use_direct_call:
            if update_kv:
                kv_dep = unified_kv_cache_update(key, value, attn.layer_name)
            unified_attention_with_output(query, key, value, output, attn.layer_name, kv_cache_dummy_dep=kv_dep)
        else:
            encoded = _encode_layer_name(attn.layer_name)
            if update_kv:
                kv_dep = torch.ops.vllm.unified_kv_cache_update(key, value, encoded)
            torch.ops.vllm.unified_attention_with_output(query, key, value, output, encoded, kv_cache_dummy_dep=kv_dep)
        return out

    def compute_logits(self, hidden_states, *args):
        if not self._is_last_rank:
            raise RuntimeError("only the last pipeline stage computes logits")
        coded = isinstance(self.lm_head, CodedHead)
        if getattr(self, "_coded_head_spec", None) is not None and not coded:
            raise RuntimeError("coded lm_head was not loaded")
        # A coded head computes f32 logits itself; the processor (``logits_as_input``) then scales and softcaps.
        logits = self.logits_processor(self.lm_head, self.lm_head(hidden_states) if coded else hidden_states)
        if logits is not None and self._suppress_token_ids:
            logits[:, self._suppress_token_ids] = -float("inf")
        return logits

    def embed_input_ids(self, input_ids):
        # vLLM embedding hook → the runner owns embedding; on-device gather (no host hop).
        if not self._is_first_rank:
            raise RuntimeError("only the first pipeline stage owns the token embedding")
        return self.runner.embed_device(input_ids.clamp(0, self.config.vocab_size - 1))

    def load_weights(self, weights):
        """vLLM owns ONLY ``lm_head`` (the runner already loaded embed + trunk). Load
        ``lm_head.weight`` from the checkpoint; when ``tie_word_embeddings`` the checkpoint
        may carry only the embedding, so accept an ``*embed_tokens.weight`` alias for the head
        (the multimodal 'unified' checkpoint nests it at ``model.language_model.embed_tokens.weight``).

        An EXL3 checkpoint carries no ``lm_head.weight`` at all — the head is trellis-coded — and an
        NVFP4 checkpoint's ``lm_head.weight`` holds packed codes, so either head loads straight
        from the checkpoint instead (:func:`_coded_lm_head_source`, read at construction;
        :func:`_nvfp4_lm_head_source`, read here) and the weight stream is consumed only for what
        remains. An eligible head stays coded as a compiled program; any other decodes into the
        parameter. An unsourced head is a hard error: vLLM's
        own strict check waives any parameter whose quant method defines
        ``process_weights_after_loading``, which the head's does, so nothing downstream would
        notice a head left at its construction garbage and the server would serve noise while
        looking healthy.

        A hyper-connection model adds a second vLLM-owned family: every attention key of this rank's
        layer interval (``_fork_attention_key``) loads into the fork's attention sublayer
        (``_fork_attention_dest`` spells the destination and fused shard). The ownership table is enforced loudly BOTH ways —
        an attention key that maps to no fork parameter raises, and a fork parameter the stream did
        not fully load raises — because vLLM's strict check waives the fork's fp8-quantized
        parameters the same way it waives the head's. The checkpoint's other families need no claim:
        the runner already loaded the trunk, experts and embedding at construction, ``head.weight``
        is the published spelling of ``lm_head.weight``, and the MTP head serves no twin."""
        is_last_rank = getattr(self, "_is_last_rank", True)
        coded_spec = getattr(self, "_coded_head_spec", None)
        param = self.lm_head.weight if is_last_rank and coded_spec is None else None
        loader = getattr(param, "weight_loader", default_weight_loader) if param is not None else None
        tied = getattr(self.config, "tie_word_embeddings", False)
        loaded: set[str] = set()
        coded = getattr(self, "_coded_head_source", None)
        if coded is None and is_last_rank and not hasattr(self, "_coded_head_source"):
            coded = _coded_lm_head_source(self._model_id)
        if coded is None and is_last_rank:
            coded = _nvfp4_lm_head_source(self._model_id)
        if coded is not None and coded_spec is not None:
            self.lm_head = CodedHead(coded_spec, coded, capacity=self._coded_head_rows)
            self._coded_head_source = None
            loaded.add("lm_head.weight")
        elif coded is not None:
            _decode_lm_head_into(self.lm_head, coded)
            self._coded_head_source = None
            loaded.add("lm_head.weight")
        fork_attn = getattr(self, "fork_attn", None)
        fork_ple = getattr(self, "fork_ple", nn.ModuleDict())
        fork_params = None
        if fork_attn is not None:
            fork_params = [dict(module.named_parameters()) for module in fork_attn]
            packed_indexer = [getattr(module, "fuse_indexer_projection", False) for module in fork_attn]
            # Upstream's PLE packs its key and value projections into one, as its own model's loader maps them.
            ple_mappers = {
                local: WeightsMapper(orig_to_new_stacked={"key_proj": ("kv_proj", 0), "value_proj": ("kv_proj", 1)})
                if hasattr(module, "kv_proj")
                else None
                for local, module in fork_ple.items()
            }
            fork_loaded: dict[tuple[int, str], set] = {}
        if (is_last_rank and coded is None) or self.sinks is not None or fork_params is not None:
            for name, w in weights:
                if is_last_rank and name in ("lm_head.weight", "head.weight") and coded is None:
                    loader(param, w)
                    loaded.add("lm_head.weight")
                elif is_last_rank and tied and coded is None and name.endswith("embed_tokens.weight") and "lm_head.weight" not in loaded:
                    loader(param, w)
                    loaded.add("lm_head.weight")
                elif self.sinks is not None and name.endswith(".self_attn.sinks"):
                    # gpt-oss attention sinks are stage-local beside the runner's layer interval.
                    layer = int(name.split(".layers.")[1].split(".")[0])
                    if self.start_layer <= layer < self.end_layer:
                        local_layer = layer - self.start_layer
                        self.sinks[local_layer].data.copy_(w)
                        # vLLM's strict tracker compares the returned names with this module's
                        # registered parameters, not with the checkpoint source spelling.
                        loaded.add(f"sinks.{local_layer}")
                elif fork_params is not None and (ple := re.fullmatch(r"model\.language_model\.layers\.(\d+)\.ple\.(.+)", name)):
                    # The PLE loads itself, as under the fork's own loader: the n-gram table arrives as row shards.
                    local = str(int(ple[1]) - self.start_layer)
                    if local in fork_ple:
                        claimed = AutoWeightsLoader(fork_ple[local]).load_weights([(ple[2], w)], mapper=ple_mappers[local])
                        loaded |= {f"fork_ple.{local}.{key}" for key in claimed}
                elif fork_params is not None and (site := _fork_attention_key(name)) is not None:
                    layer, rel = site
                    if not (self.start_layer <= layer < self.end_layer):
                        continue  # another pipeline rank's attention
                    local = layer - self.start_layer
                    rel, shard = _fork_attention_dest(rel, packed_indexer[local])
                    params = fork_params[local]
                    if rel not in params:
                        raise ValueError(
                            f"EmmyGenModel: attention checkpoint key '{name}' maps to '{rel}', which is not a "
                            "parameter of the fork's attention sublayer — the ownership table is stale"
                        )
                    if shard in fork_loaded.get((local, rel), set()):
                        raise ValueError(
                            f"EmmyGenModel: attention checkpoint key '{name}' loads 'fork_attn.{local}.{rel}' "
                            f"(shard {shard}) a second time — two checkpoint keys map to one destination, and "
                            "the later one would silently win"
                        )
                    if rel == "attn_sink":
                        # Head-sharded copy, exactly as the fork loads it: each tensor-parallel rank
                        # keeps its own head range of the per-head sink logits.
                        tp = get_tp_group()
                        n_local = self.config.num_attention_heads // tp.world_size
                        narrow = w[tp.rank_in_group * n_local : (tp.rank_in_group + 1) * n_local]
                        params[rel].data[: narrow.shape[0]].copy_(narrow)
                    elif shard is not None:
                        params[rel].weight_loader(params[rel], w, shard)
                    else:
                        getattr(params[rel], "weight_loader", default_weight_loader)(params[rel], w)
                    fork_loaded.setdefault((local, rel), set()).add(shard)
                    loaded.add(f"fork_attn.{local}.{rel}")
        if fork_params is not None:
            for local, params in enumerate(fork_params):
                for rel in params:
                    need = _fork_attention_shards(rel, packed_indexer[local])
                    got = fork_loaded.get((local, rel), set())
                    if got != need:
                        raise ValueError(
                            f"EmmyGenModel: fork attention parameter 'fork_attn.{local}.{rel}' was not fully "
                            f"loaded from the checkpoint (needed shards {sorted(need, key=str)}, got "
                            f"{sorted(got, key=str)}) — this layer's attention would run on construction garbage"
                        )
            unloaded = {f"fork_ple.{name}" for name, _ in fork_ple.named_parameters()} - loaded
            if unloaded:
                raise ValueError(f"EmmyGenModel: the checkpoint did not load the n-gram PLE parameters {sorted(unloaded)}")
            if self.runner.decode_bucket > 0:
                _emmy_query_key(fork_attn, self.runner.decode_bucket, self.dtype, self.config.max_position_embeddings)
        if not is_last_rank:
            self.reclaim_device_memory()
            return loaded
        if "lm_head.weight" not in loaded:
            raise ValueError(
                "EmmyGenModel: no source for lm_head.weight in this checkpoint (no 'lm_head.weight', "
                f"no tied '*embed_tokens.weight'{'' if tied else ' — the config is untied'}, no EXL3 "
                "'lm_head.trellis', and no NVFP4 'lm_head.weight_scale_2'). The head would stay uninitialized "
                "and every logit would be garbage."
            )
        # Tied checkpoints: the loaded head IS the raw embed table — hand it to the runner and drop
        # the runner's own ~2 GiB folded device copy (uploaded eagerly at construction for the
        # profiling-order contract). The runner re-applies the gemma embed_scale at gather; the
        # shared table stays raw (the head must read it unscaled).
        if tied and param.data.is_cuda:
            self.runner.adopt_embed_table(param.data, scale=getattr(self.runner, "_embed_scale", 1.0))
        # RECLAIM, unconditionally: empty_cache RELEASES freed blocks back to
        # the driver, and vLLM's KV-cache sizing (which runs right after load) budgets
        # ``util x total - currently-used`` off the driver's own accounting — it cannot see that a
        # cached block is free. Everything this boot churned through counts: the adopted table's
        # replaced copy above, the runner's staging buffers, and the head decode's own upload
        # blocks. This is where reclaimed memory becomes KV blocks.
        self.reclaim_device_memory()
        # The spec-decode shim shares this table with the drafter; verify the tie once, here,
        # where the adopt hand-off just happened (the compiled forward carries no guards).
        shim = getattr(self, "model", None)
        if shim is not None:
            shim.embed_tokens.validate()
        return loaded

    @staticmethod
    def reclaim_device_memory() -> None:
        """Return the caching allocator's free blocks to the driver. Idempotent and cheap; call it
        before anything sizes itself off the driver's free-memory reading.

        Logged in the driver's own units, because that is the accounting vLLM's KV sizing reads
        and the reclaim is otherwise invisible — which is how the untied path went without one."""
        before = torch.cuda.mem_get_info()[0]
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        logger.info(
            "[EmmyGenModel] reclaimed %.3f GiB of allocator free blocks; %.3f of %.3f GiB now free for the KV cache",
            (free - before) / 2**30,
            free / 2**30,
            total / 2**30,
        )


class EmmyGenHybridModel(EmmyGenModel, IsHybrid):
    """``EmmyGenModel`` for a checkpoint that mixes attention layers with GDN layers (Qwen3.5 /
    Qwen3.8). vLLM asks a hybrid class for the layout of the per-request state before it builds the
    model, then allocates that state in its KV cache blocks beside the attention layers' pages. It is
    an architecture of its own because the hybrid flag belongs to the class: on ``EmmyGenModel`` it
    would switch every model emmy serves to hybrid KV cache sizing."""

    @classmethod
    def _state_layout(cls, vllm_config):
        mc = vllm_config.model_config
        config = getattr(mc.hf_config, "text_config", mc.hf_config)
        if _hosts_gdn(config):
            # A hosted layer's state is the one the fork's own model class declares for it: sliced across
            # tensor-parallel ranks, with room for draft tokens.
            from vllm.models.qwen4_exp import Qwen4ExpForCausalLM as fork

            return fork.get_mamba_state_shape_from_config(vllm_config), fork.get_mamba_state_dtype_from_config(vllm_config)
        return _gdn_state_layout(config, mc.dtype)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return cls._state_layout(vllm_config)[0]

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return cls._state_layout(vllm_config)[1]

    @classmethod
    def get_mamba_state_copy_func(cls):
        # vLLM copies state between KV cache blocks only for prefix caching. ``_check_gdn_serving`` refuses it for
        # the GDN programs Emmy runs (a verify step's states are written by ``_forward_gdn``); a hosted layer's
        # state is vLLM's own Gated DeltaNet state, and copies the way vLLM copies it.
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator

        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        # A hosted n-gram PLE's short convolution keeps one state and copies it as vLLM copies a short convolution's.
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator

        short_conv, gdn = MambaStateCopyFuncCalculator.short_conv_state_copy_func(), cls.get_mamba_state_copy_func()
        return {kind: short_conv if kind == MambaAttentionBackendEnum.SHORT_CONV else gdn for kind in mamba_types}

    def get_model_state_cls(self):
        """The model state vLLM's Model Runner V2 keeps for this model. A hosted checkpoint (Qwen3.8-Flash-Next) takes
        the fork's own, which hands the forward what the n-gram PLE reads: each request's start in the step and the
        tokens before its first one."""
        if _hosts_gdn(self.config):
            from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState

            return Qwen4ExpModelState
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        return MambaHybridModelState
