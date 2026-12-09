"""``EmmyGenRunner`` — per-layer attention-split runner (Phase 2).

Sibling to ``EmmyForwardRunner`` (the embedding runner). Carves SDPA out of every
decoder layer (``build_attention_split_wrapper``), compiles **two programs per layer**
(``pre`` + ``post``) over the flattened ``[num_tokens, H]`` layout with ``num_tokens``
symbolic, and exposes the per-token, everything-but-attention compute:

- ``embed(input_ids) -> hidden[T, H]`` — token embedding lookup (the runner owns embedding).
- ``forward_layer_pre(L, hidden, positions) -> (q, k, v)`` — un-rotated 2-D seam q[T,Hq·D],
  k/v[T,Hkv·D] (RoPE is applied downstream by the caller / vLLM, A2 — ``positions`` unused here).
  A layer with a fused query/gate projection (Qwen3.5's full attention) also returns its output
  ``gate[T,Hq·D]``, and its ``post`` takes it back.
- ``forward_layer_post(L, attn_out, residual[, gate]) -> hidden`` — o_proj + residual + post-norm + MLP.
- ``final_norm(hidden) -> hidden``.

The caller stitches attention between ``pre`` and ``post`` (a reference torch SDPA in the
Phase-2 host stitch; vLLM's paged ``Attention`` in Phase 3). I/O: the vLLM plugin runs
device-resident at EVERY width — decode (``T <= bucket``) through the captured static twins,
prefill / chunked-prefill (``bucket < T <= prefill_capacity``) through the symbolic programs'
``run_device_sym`` (grids sized per step, capacity buffers, no per-layer host hop). When the
configured capacity fits entirely inside the static decode bucket, the runner omits the
redundant symbolic tier so its dynamic upper-bound arena does not consume the model's VRAM.
The host numpy ``rebind`` path survives for ordinary runners; a static-only runner rejects
over-capacity calls explicitly.
NOTE: the per-layer ``CompiledProgram``s share BOTH their
weights (one device buffer per constant, ``_bind_plan_constants``) and their activation
buffers + scratch slabs (one ``BufferArena`` per runner) — the footprint no longer scales
with ``num_layers`` (the memory budget the plan flagged, Phase 2 / Top risk #9).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from emmy.serving.release import EXPERT_GROUP, EXPERT_PREFILL_M, SUMMED_SLOT_ROWS, slot_widths
from emmy.serving.twins import LayoutConflict, LayoutScope, fork_less_weights, plan_layouts

logger = logging.getLogger(__name__)

_LAGUNA_EXL3_PRECISION_CONTRACT = "laguna-exl3-precision-v4"
_GPT_OSS_MXFP4_PRECISION_CONTRACT = "gpt-oss-mxfp4-fp32-residual-v1"
# ``cudaHostRegisterPortable | cudaHostRegisterMapped``: pinned for every context and mapped into the device's
# address space, so a kernel reads the host bytes at their own address.
_HOST_REGISTER_PORTABLE_MAPPED = 3

# The Transformers routers whose forward is exactly ``linear → float32 softmax → top-k → renormalize when
# norm_topk_prob → cast``, the one form a fused softmax top-k computes (checked against Transformers 5.19's source).
_SOFTMAX_TOPK_ROUTERS = frozenset(
    {
        "FlexOlmoTopKRouter",
        "MellumTopKRouter",
        "OlmoeTopKRouter",
        "Qwen2MoeTopKRouter",
        "Qwen3MoeTopKRouter",
        "Qwen3NextTopKRouter",
        "Qwen3OmniMoeThinkerTextTopKRouter",
        "Qwen3OmniMoeTalkerTextTopKRouter",
        "Qwen4ExpTextTopKRouter",
    }
)


def serving_router(gate, dtype):
    """The runner's own copy of an HF router, cast to ``dtype`` except for its expert-selection bias:
    Transformers keeps that float32 whatever the model dtype. The bias shifts O(1) scores by up to ~27
    on DeepSeek V4, where float16 rounding (up to 8e-3) flips the last of the top-k picks."""
    import copy

    router = copy.deepcopy(gate).to(dtype)
    if (bias := getattr(gate, "e_score_correction_bias", None)) is not None:
        router.e_score_correction_bias = bias.float()
    return router


def _generation_precision_contract(model_type, expert_store):
    """Pack-key component for architecture precision rewrites that run only on cold trace."""
    if model_type == "laguna" and (expert_store or {}).get("fmt") == "exl3":
        return _LAGUNA_EXL3_PRECISION_CONTRACT
    if model_type == "gpt_oss" and (expert_store or {}).get("fmt") == "mxfp4":
        return _GPT_OSS_MXFP4_PRECISION_CONTRACT
    return None


def _program_config_sha(config) -> str:
    """Hash only config fields that can change the compiled twin programs.

    ``eos_token_id`` is generation policy consumed by the scheduler after the model forward;
    it changes no tensor geometry or algebra.  Base and instruction-tuned checkpoints may differ
    only in that field, so retaining it here needlessly prevents their weight-independent plans
    from sharing an execution-pack identity.  All architecture/geometry fields remain hashed.
    """
    import hashlib
    import json

    cfg_dict = config.to_dict()
    for non_program in ("_name_or_path", "transformers_version", "eos_token_id"):
        cfg_dict.pop(non_program, None)
        for sub in cfg_dict.values():
            if isinstance(sub, dict):
                sub.pop(non_program, None)
    return hashlib.sha1(json.dumps(cfg_dict, sort_keys=True, default=str).encode()).hexdigest()[:16]


class _Program:
    """One compiled dynamic-``num_tokens`` split subgraph, run via the host ``rebind`` path."""

    def __init__(self, program, input_names, output_names, const_bytes=0, input_weight_bytes=0):
        self.program = program
        self.input_names = input_names
        self.output_names = output_names
        self.const_bytes = const_bytes  # deduped bound-constant footprint — the boot roofline audit's floor input
        # Weight bytes that arrive as INPUTS, not constants (an expert program's per-expert
        # slices). Same role in the floor: every one is read at least once per forward.
        self.input_weight_bytes = input_weight_bytes

    @property
    def weight_bytes(self) -> int:
        """Bytes this program must read per forward however the weights arrive — the roofline
        audit's floor input. An expert program holds ZERO constants, so counting only the
        constant side would give it no floor and audit nothing."""
        return self.const_bytes + self.input_weight_bytes

    def run(self, arrays):
        """arrays: numpy arrays aligned to ``input_names`` (each ``[T, …]``). Returns the
        outputs in ``output_names`` order, sliced to the runtime ``T``."""
        from emmy.compiler.backend.gpu_lock import gpu_lock

        t = arrays[0].shape[0]
        feed = dict(zip(self.input_names, arrays, strict=True))
        with gpu_lock():
            self.program.rebind(feed)  # resolves num_tokens from the input shapes
            self.program.run_once()
            out = self.program.outputs({"num_tokens": t})
        return [out[n] for n in self.output_names]

    def run_device(self, arrays, out=None, *, clone=True):
        """Device-resident captured-replay twin of :meth:`run` for the **static M=bucket** decode
        programs. ``arrays``: torch CUDA tensors aligned to ``input_names`` (each ``[T, …]``,
        ``T <= bucket``). Uploads the ``T`` real rows into the buffer prefix (device-to-device),
        captures-or-replays the whole-program graph, and returns the outputs as torch CUDA tensors
        sliced to ``T`` — no host round-trip. Stale prefix padding rows are safe (pre/post are
        per-token-independent; only ``[:T]`` is read out). Every launch and copy runs on torch's
        current stream so the upload, replay and output read stay ordered.

        ``out`` (A3): a list of torch CUDA destination views aligned to ``output_names``,
        each ``[T, …]``. The single protective copy lands directly in the caller's
        destination (``dest.copy_(view)``) instead of a freshly allocated clone — the
        rider path passes slices of one shared joint tensor, so the halves need no
        ``torch.cat`` (which paid a second full copy plus the allocation). Under an outer
        capture the copies are RECORDED into the graph (the rider split's captured form —
        whole-step chunk capture): correct because the destinations are persistent
        pointer-stable tensors minted on an uncaptured warmup step (``_rider_dest`` guards)
        and the graph's fixed kernel order runs each half's copy before the other half's
        kernels overwrite the shared output backing. A ``None`` entry returns that output's
        buffer view uncopied, for a caller that consumes it on the stream before the next run; ``clone=False``
        returns every output so.

        Under an OUTER capture (vLLM's whole-step decode cudagraph — torch's current stream is
        capturing) the program's own graph machinery is illegal (nested stream capture aborts, and
        a graph launch cannot be recorded), so the raw launch sequence is issued instead
        (``run_once`` — the exact work ``capture_program_graph`` records: prebuilt buffers, no
        allocation, no sync). The outer graph absorbs the launches and the per-call Python
        overhead vanishes at replay."""
        import torch

        from emmy.compiler.backend.gpu_lock import gpu_lock

        t = arrays[0].shape[0]
        with gpu_lock(), self.program.on_stream(torch.cuda.current_stream()):
            feed = {n: a.detach().contiguous() for n, a in zip(self.input_names, arrays, strict=True)}
            self.program.upload_prefix_device(feed)
            if torch.cuda.is_current_stream_capturing():
                self.program.run_once()
                # Under the outer whole-step capture the output CLONES are dead weight: the graph's
                # fixed kernel order guarantees every consumer (RoPE — in-place on the view is fine,
                # its target is rewritten fresh next replay — attention, the next twin's prefix
                # upload) reads before this program's next-replay overwrite, and each layer runs its
                # OWN program instance so no other layer touches these buffers. Dropping them removes
                # ~4 D2D copy nodes per layer per step from the captured graph (the emmy↔vLLM seam
                # traffic the decode-gap trace attributed). The uncaptured path keeps the clone —
                # there the program graph may replay again before the caller consumes the view.
                # ``out`` (the rider split) keeps its copies even here — they land in the
                # persistent joint destination, recorded into the graph.
                return self._device_outputs(t, out, clone=False)
            self.program.capture_program_graph()  # static graph → one cached entry (empty sym_values)
            self.program.replay_program_graph()
            return self._device_outputs(t, out, clone=clone)

    def _device_outputs(self, t, out, *, clone):
        """The outputs of the run just queued, sliced to ``t`` rows, as :meth:`run_device` returns them: with
        ``out``, copied into each destination it names and the buffer view where it holds ``None``; without it, the
        views, cloned when ``clone``. A paged output is ``None``: the program wrote it into the pages its table
        points at."""
        outs = {n: v[:t] for n, v in self.program.output_prefix_device().items()}
        if out is not None:
            return [outs.get(n) if o is None else o.copy_(outs[n]) for o, n in zip(out, self.output_names, strict=True)]
        return [None if n not in outs else outs[n].clone() if clone else outs[n] for n in self.output_names]

    def run_device_sym(self, arrays, *, clone=True):
        """Device-resident twin of :meth:`run` for the SYMBOLIC (prefill) programs at any width
        ``T`` up to the build capacity: size the launch grids to ``T`` (``set_sym_values`` — no
        re-allocation, the buffers stay at capacity), upload the ``T`` real rows into the buffer
        prefix device-to-device, issue the launch sequence on torch's current stream, and return
        the outputs as torch CUDA tensors at their resolved ``T`` shapes — no per-layer host numpy
        round-trip (the pre-device prefill path's ~2×48 ``.cpu()`` hops per step were the TTFT
        wall). No per-T graph capture: at prefill widths the dispatch hides behind the GPU work,
        and chunked-prefill ``T`` varies step to step — a per-T graph cache would re-capture
        constantly. Requires the program to have been built with a ``capacity`` feed
        (:func:`_compile_split`); ``set_sym_values`` raises past it.

        Under an OUTER capture (an over-bucket decode size in vLLM's capture ladder) the output
        clones drop, mirroring :meth:`run_device`'s captured branch: the outer graph's fixed
        kernel order guarantees every consumer (RoPE, attention, the next twin's prefix upload)
        reads before this program's next-replay overwrite, and each layer runs its own program
        instance. ``set_sym_values`` stays capture-safe because vLLM's uncaptured per-size warmup
        has already populated this sym key's TMA descriptor overlay — the descriptor H2D never
        lands inside the capture window. The uncaptured path keeps the clone: there the buffers
        may be rewritten before the caller consumes the view. ``clone=False`` drops it there too, for
        a caller that consumes the views on the stream before anything rewrites them."""
        import torch

        from emmy.compiler.backend.gpu_lock import gpu_lock

        t = arrays[0].shape[0]
        with gpu_lock(), self.program.on_stream(torch.cuda.current_stream()):
            feed = {n: a.detach().contiguous() for n, a in zip(self.input_names, arrays, strict=True)}
            self.program.set_sym_values({"num_tokens": t})
            self.program.upload_prefix_device(feed)
            self.program.run_once()
            outs = self.program.output_prefix_device({"num_tokens": t})
            clone = clone and not torch.cuda.is_current_stream_capturing()
            return [outs[n].clone() if clone else outs[n] for n in self.output_names]


def combine_routed_experts(xn, gated, run_experts, *, num_experts, accumulate_float32=False, position=None):
    """Route + combine for one MoE layer — shared by :meth:`EmmyGenRunner._moe_combine` and its
    parity tests so both always exercise the same math. ``gated`` is the HF router module's
    return, whose LAST two entries are ``scores[T, k]`` / ``indices[T, k]``. One
    ``run_experts(xn, take, counts)`` call runs every HIT expert: ``take`` lists the rows of ``xn`` each expert
    gets, contiguously in ascending expert order, ``counts[e]`` how many are expert ``e``'s, and it returns the
    outputs and, for each entry of ``take``, the output row that holds it. Each row's partials are weighted and summed
    in one pass over the outputs (``embedding_bag``), in its picks' ascending expert order, the products and the sum in
    float32 and the result rounded once to the activation dtype.
    Scores cast to the activation dtype — some HF routers (Mixtral) return fp32 scores, and the weighted sum takes
    the outputs' dtype. A router whose scaled weights can overflow fp16 requests ``accumulate_float32``; that lane
    returns the float32 weighted sum so its caller can combine every marked MoE contribution before one final
    model-dtype cast.

    On a tensor-parallel rank ``run_experts`` runs that rank's intermediate slice of each expert
    (``slice_routed_experts``): every rank runs the same picks, and the all-reduce the caller issues
    sums the ranks' partials into the whole expert output.

    The general path reads the routing to the host ONCE per layer (the per-expert row counts) and
    takes each expert's rows from one stable sort; on a sliced-expert rank a step reaches most of the
    experts, so one device wait per expert would pace the whole layer. A single row (every decode
    step of one request) reads its ``k`` picks instead and runs each picked expert on the row, in the
    same ascending expert order, with no sort.

    ``position`` is the layer's expert order (``EMMY_GEN_EXPERTS_ORDER``): the place each expert is stored at.
    ``run_experts`` then takes stored places, in ascending order of them, and a row's sum still takes its picks
    in ascending expert id, so an order changes no bit of the result."""
    import torch

    scores, indices = gated[-2], gated[-1]
    accumulate_dtype = torch.float32 if accumulate_float32 else xn.dtype
    scores = scores.to(accumulate_dtype)
    if indices.shape[0] == 1:
        picks = stored = indices[0].tolist()
        if position is not None:
            stored = position[indices[0].long()].tolist()
        counts = [0] * num_experts
        for e in stored:
            counts[e] += 1
        outputs, at = run_experts(xn, torch.zeros(len(picks), dtype=torch.long, device=xn.device), counts)
        # ``take`` lists the picks in ascending order of their stored places; the sum takes them by expert id.
        by_id = sorted(range(len(picks)), key=picks.__getitem__)
        if position is not None:
            taken = sorted(range(len(picks)), key=stored.__getitem__)
            at = at[[taken.index(pick) for pick in by_id]]
        pos, scores = at.view(1, -1), scores[:, by_id]
    else:
        # Every hit expert's rows in one sort and ONE host read of the per-expert counts: a stable
        # sort of the flattened picks lists each expert's (row, slot) pairs in row order, exactly the
        # rows a per-expert ``where`` would find — without one device wait per expert. The experts'
        # outputs come back in one buffer.
        rows, k = indices.shape
        # Each row's picks in ascending expert order, the order the single-row path adds them in.
        indices, by_expert = indices.sort(dim=1, stable=True)
        scores = scores.gather(1, by_expert)
        flat = indices.reshape(-1).long()
        if position is not None:
            flat = position[flat]
        order = torch.argsort(flat, stable=True)
        counts = torch.zeros(num_experts, dtype=torch.long, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat))
        outputs, at = run_experts(xn, order // k, counts.tolist())
        # The inverse of ``order`` says where row ``r``'s ``j``-th pick landed in ``take``, ``at`` which output row
        # holds it.
        pos = at[order.argsort()].view(rows, k)
    return torch.nn.functional.embedding_bag(pos, outputs.to(accumulate_dtype), per_sample_weights=scores, mode="sum")


def _pinned(tensor, nbytes=0):
    """A copy of ``tensor`` in pinned, mapped host memory, as ``(pinned bytes, the device-readable view)``: one
    layer's E-stacked expert tensor (every expert's page, at its home) or a paged token-embedding table, which
    ``nbytes`` pads to whole pages (the bytes past the tensor's are zero), or with an empty ``tensor`` the zeroed home
    of a vision tower's pages, which the caller fills block by block. Pinned as bytes and viewed back, so any dtype
    (packed codes, scales, bfloat16) maps the same way.

    The bytes are a mapping of their own, their size rounded up to a page, registered with the driver while the
    returned bytes live. torch's pinned allocator would round them up to a power of two: a 2.37 GiB embedding
    table took 4 GiB of host memory."""
    import mmap  # noqa: PLC0415
    import weakref  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from emmy.compiler.backend.cuda.program import device_view  # noqa: PLC0415

    size = tensor.numel() * tensor.element_size()
    nbytes = max(nbytes, size)
    raw = torch.frombuffer(mmap.mmap(-1, nbytes), dtype=torch.uint8)
    cudart = torch.cuda.cudart()
    torch.cuda.check_error(cudart.cudaHostRegister(raw.data_ptr(), nbytes, _HOST_REGISTER_PORTABLE_MAPPED))
    weakref.finalize(raw, cudart.cudaHostUnregister, raw.data_ptr()).atexit = False
    raw[:size].view(tensor.dtype).view(tensor.shape).copy_(tensor)
    return raw, device_view(raw)


def _expert_order(layers, layer, num_experts):
    """One MoE layer's expert order from an order file's ``layers`` (``EMMY_GEN_EXPERTS_ORDER``): the expert ids, the
    ones to keep on the device first, as an index along the expert axis."""
    import torch

    order = layers.get(str(layer))
    if order is None:
        raise ValueError(f"the expert order lists no layer {layer}")
    if sorted(order) != list(range(num_experts)):
        raise ValueError(f"the expert order of layer {layer} is not a permutation of its {num_experts} experts")
    return torch.tensor(order, dtype=torch.long)


def _place_experts(tensors, paging, order=None):
    """One MoE layer's E-stacked expert tensors where the expert budget puts them, each entry of ``tensors`` replaced
    as it lands, so the host holds one loaded tensor at most beside the pinned pages: on the device whole when
    ``paging`` is ``None``, else, under its ``(slots, resident)`` split (``config.gen_expert_slots``), as ``(the first
    resident experts on the device, the rest's pinned bytes, those bytes' device view)``, the experts stored in
    ``order`` (:func:`_expert_order`) when the layer has one."""
    for n in list(tensors):
        t = tensors[n] if order is None else tensors[n][order]
        tensors[n] = t.cuda() if paging is None else (t[: paging[1]].cuda(), *_pinned(t[paging[1] :]))
    return tensors


def _combine_slot_partials(scores, partials, output_dtype, *, accumulate_float32=False):
    """Weighted fixed-slot sum with the same optional precision contract as the routed path."""
    if accumulate_float32:
        return scores.float() @ partials.float()
    return scores.to(output_dtype) @ partials


def _combine_moe_output(h, routed, shared=None):
    """Finish one MoE block without narrowing a marked float32 residual stream."""
    import torch

    if shared is None:
        return h + routed
    if shared.dtype != torch.float32 or routed.dtype != torch.float32:
        raise RuntimeError("separate shared and routed MoE outputs must both use float32")
    return (h.float() + shared + routed).to(h.dtype)


def _pad_rows(arr, bucket):
    """Pad axis 0 from ``t`` up to ``bucket`` with zeros. The decode programs are static at
    M=bucket; padding rows are computed then sliced away — safe because pre/post are
    per-token-independent (pointwise + matmul over the hidden axis)."""
    import numpy as np

    t = arr.shape[0]
    if t == bucket:
        return arr
    out = np.zeros((bucket, *arr.shape[1:]), dtype=arr.dtype)
    out[:t] = arr
    return out


@dataclass
class _WeightScope(LayoutScope):
    """What the programs of one wrapper — its width twins — share: the layout each transposed weight is bound in
    (:class:`~emmy.serving.twins.LayoutScope`), and one device array per bound ``(checkpoint tensor, load-op chain)``
    (``arrays``, the :func:`_bind_plan_constants` cache)."""

    arrays: dict = field(default_factory=dict)


def _bind_plan_constants(plan, sources, cache, *, paged=False):
    """Build the constant feed from the plan's weight specs (works identically whether the
    plan came from a fresh compile or a pack). With a ``cache`` (per-wrapper), each distinct
    ``(source_path, load_ops)`` weight uploads ONCE and the device tensor is shared across
    program builds — the symbolic and decode/prefill-bucket twins bind the same weights;
    per-build numpy feeds would upload a second full on-GPU copy of the trunk (~2× the
    weight footprint). ``cache`` must be scoped to one wrapper — param paths are
    wrapper-relative, so a cross-wrapper cache would collide. A weight the plan cannot rebuild
    from ``sources`` raises: the program would otherwise read its buffer as zeros. A paged weight
    is bound by its page table, never as an array, so the feed leaves it out; ``paged`` builds those
    alone instead, as host arrays in the layout the kernels read, for the caller to place as pages."""
    from emmy.compiler.backend.binding import numpy_storage
    from emmy.compiler.backend.plan import apply_weight_loads
    from emmy.compiler.loader.binder import assemble_source

    out = {}
    buffer_dtypes = {b.name: b.dtype for b in plan.buffers}
    for nid, w in plan.weights.items():
        if (nid in plan.paged) != paged:
            continue
        src = assemble_source(w, sources)
        if src is None or w.load_ops is None:
            reason = "no source" if src is None else "no load-op chain the plan can replay"
            raise RuntimeError(f"plan constant {nid!r} cannot bind: {reason}")
        dtype = buffer_dtypes[nid]
        if cache is None or paged:
            out[nid] = numpy_storage(apply_weight_loads(src, w.load_ops), dtype)
            continue
        import numpy as np
        import torch

        key = (w.source_path, w.source_parts, w.generated, w.load_ops, dtype.name)
        arr = cache.get(key)
        if arr is None:
            arr = torch.from_numpy(np.ascontiguousarray(numpy_storage(apply_weight_loads(src, w.load_ops), dtype))).cuda()
            cache[key] = arr
        out[nid] = arr
    return out


def _retarget_constants(graph, wrapper, id_to_key) -> None:
    """Re-address every traced constant of ``graph`` from its WRAPPER-relative parameter path to
    the checkpoint key that parameter came from.

    A split wrapper holds submodules of one decoder block, so ``named_parameters`` spells
    ``o_proj.weight`` where the checkpoint says ``model.layers.7.self_attn.o_proj.weight``. The
    trace stamps the wrapper spelling onto ``ConstantOp.source_path``, which is why the
    checkpoint-driven spellers (``spell_trellis_constants``) can never fire on a serving trunk
    and why the trunk had to bind off the live module. ``id_to_key`` — built once over the whole
    twin — maps a parameter TENSOR's identity to its full path, so the mapping needs no naming
    convention and survives any wrapper shape."""
    key_map = {}
    for path, t in list(wrapper.named_parameters(remove_duplicate=False)) + list(wrapper.named_buffers(remove_duplicate=False)):
        full = id_to_key.get(id(t))
        if full is not None:
            key_map[path] = full
    for nid, op in graph.loadable_constants():
        retargeted = replace(
            op,
            source_path=key_map.get(op.source_path, op.source_path),
            source_parts=tuple((key_map.get(p, p), s) for p, s in op.source_parts) if op.source_parts else op.source_parts,
        )
        if retargeted != op:
            graph.nodes[nid].op = retargeted


def _coded_trunk(qdir) -> bool:
    """Whether a quantized checkpoint's dense weights stay coded on the card. Generic EXL3/packed-int4/NVFP4/FP8
    reconstruction algebra is dissolved before lowering, so its checkpoint sources can stay coded. A static-FP8
    trunk also quantizes each linear input at a stored scale; a dynamic one runs its coded weights under 16-bit
    activations, the weight-only form a card without FP8 arithmetic serves."""
    from emmy.compiler.loader.quant import is_exl3_checkpoint, is_fp8_checkpoint, is_nvfp4_checkpoint, is_packed_int4_checkpoint

    return is_exl3_checkpoint(qdir) or is_packed_int4_checkpoint(qdir) or is_nvfp4_checkpoint(qdir) or is_fp8_checkpoint(qdir)


def checkpoint_key_map(model, keys=None) -> dict[int, str]:
    """``{id(tensor): checkpoint key}`` over every parameter and buffer of ``model`` — the
    ``id_to_key`` half of a ``ckpt`` pair. VALUES are checkpoint keys, not twin paths: the
    coded-weight spellers resolve ``source_path`` against the safetensors index, where a family
    whose checkpoint names differ from its parameter names (a vision-language wrapper's
    ``model.language_model.``) has no such entry. Transformers' registered mapping, run backwards,
    supplies the real name — the same table the forward load reads. ``keys`` (the shard loader's
    ``expert_store["keys"]``) names the key each parameter was loaded from, ahead of that table: a
    multi-token-prediction head's layer loads from ``mtp.layers.0.``, not the trunk's layer 0."""
    from emmy.compiler.trace.huggingface import _checkpoint_key_renamer  # noqa: PLC0415

    to_checkpoint = _checkpoint_key_renamer(model, reverse=True) or (lambda k: k)
    keys = keys or {}
    return {
        id(t): keys.get(path) or to_checkpoint(path)
        for path, t in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    }


def spell_checkpoint_trunk(graph, wrapper, ckpt) -> None:
    """Put a freshly traced wrapper graph on the checkpoint-sourced lane: every constant is
    re-addressed to its checkpoint key (:func:`_retarget_constants`), then the checkpoint's
    spellers fire on it — coded weights (fp8/AWQ/NVFP4), the static input encode a W4A4 or a
    static-FP8 checkpoint declares, then EXL3 trellis, the order ``emmy compile`` stamps them in.
    ``ckpt`` is ``(checkpoint_dir, id_to_key)``; its constants then bind from the shards
    (:func:`_plan_sources`). This is what puts a coded trunk on the card at its stored size."""
    from emmy.compiler.loader.quant import (
        spell_quantized_constants,
        spell_static_fp4_activations,
        spell_static_fp8_activations,
        spell_trellis_constants,
    )
    from emmy.compiler.trace.huggingface import promote_laguna_exl3_post_float32, promote_shared_expert_float32

    _retarget_constants(graph, wrapper, ckpt[1])
    if kind := getattr(wrapper, "_emmy_laguna_exl3_post", None):
        promote_laguna_exl3_post_float32(graph, kind)
    if getattr(wrapper, "_emmy_shared_expert_float32", False):
        promote_shared_expert_float32(graph)
    spell_quantized_constants(graph, ckpt[0])
    spell_static_fp4_activations(graph, ckpt[0])
    spell_static_fp8_activations(graph, ckpt[0])
    spell_trellis_constants(graph, ckpt[0])


def _plan_sources(plan, wrapper, dtype, ckpt_dir, id_to_key):
    """The constant feed's raw sources for a plan whose weights are addressed by CHECKPOINT key.

    Reads exactly the paths the plan asks for — straight from the shards — and falls back to the
    live wrapper only for what the checkpoint has no key for (buffers a module computes at init,
    e.g. rotary tables). Deliberately NOT the whole ``named_parameters`` sweep the module lane
    does: on a compressed trunk those parameters are uninitialized placeholders, and
    materializing them as f32 numpy would cost more host memory than the decoded checkpoint.
    Raises when a weight cannot be sourced at all — a silently unbound trunk weight computes
    garbage, and the folded checkpoint-basis cone (which the plan cannot reproduce) reaches here
    exactly that way."""
    import numpy as np
    import torch

    from emmy.compiler.dtype import DataType
    from emmy.compiler.loader.safetensors import load_sources_by_path

    assert isinstance(dtype, DataType)

    unbindable = [
        nid
        for nid, w in plan.weights.items()
        if w.load_ops is None or (w.source_path is None and not w.source_parts and w.generated is None)
    ]
    if unbindable:
        raise RuntimeError(
            f"checkpoint-sourced compile: {len(unbindable)} weight(s) carry no plan-reproducible source "
            f"(e.g. {unbindable[0]!r}) — a trellis linear that fell back to the folded checkpoint-basis cone "
            f"binds nothing here and the program would run weightless"
        )
    from emmy.compiler.loader.quant import F8_SAFETENSORS_DTYPES

    f8_dtypes = set(F8_SAFETENSORS_DTYPES.values())
    want = set()
    bits = set()  # paths whose consuming node wants RAW fp8 bits, not decoded values
    for w in plan.weights.values():
        paths = {p for p, _shape in w.source_parts}
        if w.source_path is not None:
            paths.add(w.source_path)
        want |= paths
        # ``graph_dtype`` is the constant node's OWN dtype in the graph — not
        # ``ConstantOp.source_dtype``, which names the STORED dtype and is the opposite fact. An f8
        # graph dtype owns its own decode (an NVFP4 block scale feeds a ``from_f8e4m3`` cone), so
        # decoding it here would decode it twice. A plan written before the field carries ``None``
        # and keeps the stored-dtype read.
        if w.graph_dtype in f8_dtypes:
            bits |= paths
    sources = load_sources_by_path(ckpt_dir, want, bits_paths=frozenset(bits)) if want else {}
    missing = want - set(sources)
    if missing:
        for path, t in list(wrapper.named_parameters(remove_duplicate=False)) + list(wrapper.named_buffers(remove_duplicate=False)):
            key = id_to_key.get(id(t), path)
            if key in missing:
                source_dtype = np.float32 if dtype.name == "bf16" else dtype.np
                sources[key] = t.detach().cpu().to(torch.float32).numpy().astype(source_dtype, copy=False)
        still = want - set(sources)
        if still:
            raise RuntimeError(f"checkpoint-sourced compile: no source for {sorted(still)[:3]} (of {len(still)})")
    return sources


def trace_split(wrapper, example_args, argnames):
    """Trace ``wrapper`` into the Graph :func:`_compile_split` compiles — the trace half,
    split out so a capture (``emmy trace --serving-twins``) records the graphs serving
    actually runs rather than a hand-rolled approximation of them. ``argnames``
    ties each named arg's axis-0 to a shared symbolic ``num_tokens`` Dim; ``None`` traces
    fully static at the example shapes."""
    from emmy.compiler.trace.torch import trace_module

    dynamic_shapes = None
    if argnames:
        from emmy.compiler.trace.dynamic import build_torch_dynamic_shapes, parse_position_specs

        dynamic_shapes = build_torch_dynamic_shapes(parse_position_specs([f"num_tokens@{n}:0" for n in argnames]))
    return trace_module(wrapper, tuple(example_args), dynamic_shapes=dynamic_shapes)


def _traced_split(wrapper, example_args, argnames, ckpt):
    """The traced program :func:`_compile_split` compiles for a wrapper with no input spellers: the trace, the float32
    expert output promotion, and the checkpoint trunk spelling."""
    graph = trace_split(wrapper, example_args, argnames)
    if getattr(wrapper, "_emmy_output_float32", False):
        from emmy.compiler.trace.huggingface import promote_expert_output_float32

        promote_expert_output_float32(graph)
    if ckpt is not None:
        spell_checkpoint_trunk(graph, wrapper, ckpt)
    return graph


def module_sources(wrapper, dtype) -> dict:
    """``wrapper``'s parameters and buffers as the host arrays a plan's weights bind from, by their paths in it, for a
    program compiled in ``dtype``."""
    import numpy as np
    import torch

    source_dtype = np.float32 if dtype.name == "bf16" else dtype.np
    named = [*wrapper.named_parameters(remove_duplicate=False), *wrapper.named_buffers(remove_duplicate=False)]
    return {path: t.detach().cpu().to(torch.float32).numpy().astype(source_dtype, copy=False) for path, t in named}


def _compile_split(
    wrapper,
    example_args,
    argnames,
    dtype,
    dev_consts=None,
    arena=None,
    capacity=None,
    plan=None,
    paged_inputs=None,
    paged_outputs=(),
    quant_specs=None,
    mxfp4_specs=None,
    mxfp4_transposed=None,
    nvfp4_specs=None,
    trellis_specs=None,
    aux_examples=None,
    weight_inputs=(),
    ckpt=None,
    plan_cache=None,
    twin="program",
    traced=None,
):
    """Trace ``wrapper`` and build a :class:`_Program`; returns ``(program, plan)``. ``argnames``
    (a list) ties each named arg's axis-0 to a shared symbolic ``num_tokens`` Dim — the
    **prefill** program (one program, any width). ``argnames=None`` traces a **fully static**
    graph at the example shapes — the **decode-bucket** program (efficient at small M; the
    symbolic program's hint-sized M-tile is pathological at decode). ``dev_consts`` (a
    per-wrapper :class:`_WeightScope`) shares each weight's device buffer and layout across the
    builds that pass the same scope — see :func:`_bind_plan_constants`; ``twin`` names this build in its
    layout record. ``arena`` (one per runner) pools the activation
    buffers + scratch slab across every program built with it — layers run sequentially, so N
    layers hold ~one layer's worth. ``capacity`` (symbolic programs only) sizes the BUILD
    feed's token axis so the device buffers hold any step up to it — the
    :meth:`_Program.run_device_sym` prefill path needs fixed capacity buffers
    (``set_sym_values`` never re-allocates); without it the build feed is the example (the
    host ``rebind`` path re-sizes per call). ``plan`` (a pack-loaded ``ExecutionPlan``) skips
    the trace + compile entirely and builds from the stored plan — kernels load by cubin key,
    weights rebind from the live wrapper through the same shared-upload cache.
    ``paged_inputs`` names graph INPUT buffers to compile as paged buffers, one page per row along
    axis 0 with that many device slots (the MoE fixed-slot dispatch's E-stacked expert tensors):
    set as the ``cuda.paged_buffers`` hint before compile, so the schedule search is untouched and
    the final lowering reads them through page tables and splices the paging program ahead of
    every launch touching them. ``paged_outputs`` names graph outputs, by position, to compile as
    one-page paged buffers whose page table the caller binds (:meth:`CompiledProgram.alias_buffer`)
    and points wherever the program should write them; ``run_device`` returns ``None`` for them.
    Both are ignored when ``plan`` is supplied. ``quant_specs``
    (the fp8 expert path) feeds ``spell_quantized_inputs`` post-trace: the named weight inputs
    become fp8 bits inputs with appended scale inputs; ``example_args`` then carries the scale
    EXAMPLES as its LAST ``len(quant_specs)`` entries (matching the speller's append order),
    while only the leading entries are the wrapper's forward args for the trace.
    ``mxfp4_specs`` is the native MXFP4 counterpart: each logical weight input is
    replaced by uint8 blocks and an appended uint8 E8M0 scale input. Its build feed
    comes by name through ``aux_examples`` because both the shape and dtype differ
    from the traced logical argument. ``nvfp4_specs`` is the NVFP4 one
    (:func:`~emmy.compiler.loader.quant.spell_nvfp4_inputs`): packed e2m1 pairs with appended e4m3
    block-scale and per-row f32 global-scale inputs, fed by name the same way.
    ``trellis_specs`` (the EXL3 expert path) feeds ``spell_trellis_inputs`` the same way — the
    named weight inputs become int16 CODES inputs with appended channel-vector inputs — but its
    extra examples come by NAME in ``aux_examples`` rather than by position, so the build feed
    is independent of the speller's append order. ``weight_inputs`` names the inputs that carry
    WEIGHT bytes (an expert program's per-expert slices): they count toward the program's
    weight-streaming floor in the boot roofline audit, where a constant-free expert program
    would otherwise report no floor at all.
    ``ckpt`` — ``(checkpoint_dir, id_to_key)`` — switches the TRUNK to the checkpoint-sourced
    lane: every traced constant is re-addressed to its checkpoint key
    (:func:`_retarget_constants`), the checkpoint's spellers then fire on a serving wrapper for
    the first time (the compressed lane forced, not env-gated) — coded weights (fp8/AWQ/NVFP4),
    then the static input encode a W4A4 or a static-FP8 checkpoint declares, then EXL3 trellis,
    the order ``emmy compile`` stamps them in — and the constant feed comes from the shards rather than
    the live module (:func:`_plan_sources`).
    This is what puts a coded trunk on the card at its stored size; without it a trunk linear
    binds decoded values.
    ``plan_cache`` is a session-scoped, binding-neutral plan-template cache. It runs only on the
    cold path (an explicit pack ``plan`` still wins), after every loader spelling and ABI hint has
    reached the graph; each hit returns a fresh plan carrying THIS wrapper's real source paths.
    ``traced`` is the :func:`_traced_split` of these arguments when the caller already holds it."""
    if sum(bool(specs) for specs in (quant_specs, mxfp4_specs, nvfp4_specs, trellis_specs)) > 1:
        raise ValueError("expert input formats are mutually exclusive")
    if mxfp4_specs and mxfp4_transposed is None:
        raise ValueError("mxfp4_specs needs mxfp4_transposed: the experts module's weight layout decides the decode's orientation")
    import numpy as np
    import torch

    from emmy.compiler.backend.binding import is_device_tensor
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock
    from emmy.compiler.dtype import DataType, encode_bf16

    assert isinstance(dtype, DataType)

    from_pack = plan is not None
    if plan is None:
        from emmy.compiler.backend.cuda.backend import CudaBackend
        from emmy.compiler.backend.plan import plan_from_graph

        n_fwd = len(example_args) - (len(quant_specs) if quant_specs else 0)
        graph = traced if traced is not None else _traced_split(wrapper, example_args[:n_fwd], argnames, ckpt)
        if quant_specs:
            from emmy.compiler.loader.quant import spell_quantized_inputs

            spell_quantized_inputs(graph, quant_specs)
        if mxfp4_specs:
            from emmy.compiler.loader.quant import spell_mxfp4_inputs

            spell_mxfp4_inputs(graph, mxfp4_specs, transposed=mxfp4_transposed)
        if nvfp4_specs:
            from emmy.compiler.loader.quant import spell_nvfp4_inputs

            spell_nvfp4_inputs(graph, nvfp4_specs)
        if trellis_specs:
            from emmy.compiler.loader.quant import spell_trellis_inputs

            spell_trellis_inputs(graph, trellis_specs)
        paged = tuple((name, 0, 1, slots) for name, slots in paged_inputs or ()) + tuple((graph.outputs[i], 0, 1) for i in paged_outputs)
        if paged:
            graph.hints.set("cuda.paged_buffers", paged)

        settled = tuple(dev_consts.settled().items()) if dev_consts is not None else ()

        def compile_plan(g):
            from emmy.compiler.pipeline.passes.tile._layout import settled_layouts

            with settled_layouts(dict(settled)):
                return plan_from_graph(CudaBackend(tune_db="auto").compile(g))

        plan = plan_cache.resolve(graph, compile_plan, settled) if plan_cache is not None else compile_plan(graph)
    if dev_consts is not None:
        try:
            dev_consts.record(twin, plan_layouts(plan))
        except LayoutConflict as exc:
            if from_pack:
                raise LayoutConflict(f"{exc}; this plan comes from a serving pack written before that rule: remove the pack") from exc
            raise

    # The inputs the caller feeds: every plan input but the pager's tables, which the runtime pager binds.
    from emmy.compiler.backend.paging import TABLES

    tables = {f"{n}__{t}" for n, (_, _, slots) in plan.paged.items() if slots is not None for t in TABLES}
    fed = [n for n in plan.inputs if n not in tables]
    if aux_examples:
        # By NAME, over the plan's own input list: the trellis speller both RE-MINTS inputs at a
        # new shape (a dense weight arg becomes its packed codes) and APPENDS new ones, so the
        # traced positional args no longer describe the build feed.
        padded = list(example_args) + [None] * (len(fed) - len(example_args))
        example_args = [aux_examples.get(n, a) for n, a in zip(fed, padded, strict=True)]

    sources = _plan_sources(plan, wrapper, dtype, ckpt[0], ckpt[1]) if ckpt is not None else module_sources(wrapper, dtype)

    build_args = example_args
    if capacity is not None and argnames:
        # Only the args whose axis 0 IS the symbolic token axis get resized to capacity — a
        # non-symbolic arg (an expert program's weight slice) keeps its true shape AND its
        # example dtype (an fp8 bits slice stays fp8; the per-input feed below binds it).
        build_args = [
            torch.zeros((capacity, *a.shape[1:]), dtype=a.dtype) if n in argnames else a for n, a in zip(fed, example_args, strict=True)
        ]

    # Each plan input binds at its own traced dtype, not one blanket model dtype: an
    # f8-dtype input (an input-sourced fp8 expert weight) binds the raw bit pattern on the
    # uint8 carrier — the same rule as the constant side in ``loader/safetensors.py`` — and
    # a scale input keeps its traced f32. A torch fp8 example tensor reinterprets via
    # ``.view``; a value cast would decode it.
    input_dtypes = {b.name: b.dtype for b in plan.buffers}
    torch_f8 = (torch.float8_e4m3fn, torch.float8_e5m2)

    def _np_in(n, a):
        dt = input_dtypes.get(n)
        if dt is not None and dt.name in ("f8e4m3", "f8e5m2"):
            if a.dtype.is_floating_point and a.dtype not in torch_f8:
                # A dense example of a coded input (the expert trace is quantization-blind) encodes to its codes.
                a = a.to(torch.float8_e4m3fn if dt.name == "f8e4m3" else torch.float8_e5m2)
            if a.dtype in torch_f8:
                a = a.view(torch.uint8)
            return a.detach().cpu().numpy().astype(np.uint8, copy=False)
        if dt is not None and not a.dtype.is_floating_point:
            # An integer example (an EXL3 expert's packed CODES) binds its stored word pattern;
            # the f32 round-trip below is a value cast and means nothing for codes. Keyed on the
            # EXAMPLE's dtype, not the buffer's — a bf16 buffer also carries an integer numpy
            # dtype (the uint16 bits carrier) but arrives as a float tensor.
            return a.detach().cpu().numpy().astype(dt.np, copy=False)
        values = a.detach().cpu().to(torch.float32).numpy()
        if dt is not None and dt.name == "bf16":
            return encode_bf16(values)
        return values.astype(dt.np if dt is not None else dtype.np, copy=False)

    # A CUDA tensor is lent to the program as it is (``CompiledProgram.build_from_plan``).
    feed = {n: a if is_device_tensor(a) else _np_in(n, a) for n, a in zip(fed, build_args, strict=True)}
    with gpu_lock():
        const_feed = _bind_plan_constants(plan, sources, dev_consts.arrays if dev_consts is not None else None)
        program = CompiledProgram.build_from_plan(plan, {**const_feed, **feed}, arena=arena)
    # Deduped by storage: a weight bound under two nids (e.g. gemma's K=V projection reuse) is
    # one physical read stream, and the shared-upload cache aliases arrays across nids.
    const_bytes = sum(a.nbytes for a in {id(a): a for a in const_feed.values()}.values())
    weight_in = sum(feed[n].nbytes for n in weight_inputs if n in feed)
    return _Program(program, list(plan.inputs), list(plan.outputs), const_bytes=const_bytes, input_weight_bytes=weight_in), plan


class _GdnLayer:
    """The programs of one GDN layer, keyed by static width, and the page table their state outputs write through.

    Each program compiles its new recurrent state and convolution history as one-page paged outputs, and every
    width binds the same two-entry table once, at build: binding a table waits for the GPU and drops the
    program's captured graphs, so it never happens per call. The table is row ``row`` of ``tables``, which holds
    one row per layer of the runner, so that one launch can fill every layer's table
    (:meth:`EmmyGenRunner.point_gdn_layers`). :meth:`write_to` fills this layer's row on the device before a
    call, with the addresses of the request's block in the two caches. The program then writes the block itself,
    and no scatter copies the state back from the program's buffers."""

    def __init__(self, programs, tables, row):
        self.programs = programs
        self.tables = tables
        self._table = tables[row]  # [state page, history page]
        self._geometry = None  # ((cache addresses, block strides), [[bases], [strides in bytes]] on the device)
        for program in programs.values():
            for k, name in enumerate(program.output_names[-2:]):
                if name not in program.program.plan.paged:
                    raise RuntimeError(
                        f"GDN output {name!r} is not paged: its plan comes from a serving pack older than that; remove the pack"
                    )
                program.program.alias_buffer(f"{name}__pages", self._table[k : k + 1])

    def geometry(self, state, history):
        """``(key, geometry)`` for the two caches: ``geometry`` holds their base addresses and block strides in
        bytes as a ``[2, 2]`` int64 CUDA tensor, kept for the caches last seen, whose addresses and strides
        ``key`` names. vLLM's uncaptured warmup sees the caches a decode capture then records."""
        import torch

        caches = (state, history)
        key = tuple((c.data_ptr(), c.stride(0)) for c in caches)
        if self._geometry is None or self._geometry[0] != key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GDN caches first seen inside an active CUDA-graph capture; warm the step first")
            if not all(c[0].is_contiguous() for c in caches):
                raise ValueError(f"a GDN cache block must be contiguous: strides {[c.stride() for c in caches]}")
            bases = [c.data_ptr() for c in caches], [c.stride(0) * c.element_size() for c in caches]
            self._geometry = key, torch.tensor(bases, dtype=torch.int64, device=state.device)
        return self._geometry

    def write_to(self, state, history, block):
        """Point the programs' state outputs at block ``block`` (a one-element int64 CUDA tensor) of the two
        caches, on the current stream."""
        import torch

        geometry = self.geometry(state, history)[1]
        torch.addcmul(geometry[0], block, geometry[1], out=self._table)


#: The rows a page of a paged token-embedding table holds: a block of rows, not one, because the paging program ranks
#: every page against every other on each step. A quarter-million-row vocab is then about a thousand pages.
EMBED_PAGE_ROWS = 256


def embed_gather_graph(rows, hidden, dtype):
    """The program gathering rows ``ids`` of a ``rows x hidden`` token-embedding table in ``dtype``, any number of them
    (the ``num_tokens`` axis), compiled and measured at one row, a single request's decode step: torch's indexing,
    traced as native generation's embedding spells it. Serving pages the table it reads (:class:`_PagedTable`);
    ``embed-sym`` is its twin."""
    import torch

    from emmy.compiler.specialize import rehint_program

    class Gather(torch.nn.Module):
        def forward(self, ids, weight):
            return weight[ids]

    # The trace reads the table's shape, never its values.
    graph = trace_split(Gather(), (torch.zeros(2, dtype=torch.int64), torch.empty(rows, hidden, dtype=dtype)), ["ids"])
    return rehint_program(graph, {"num_tokens": 1})


def query_key_graph(heads, kv_heads, head_dim, rotary_dim, positions, eps, dtype):
    """The program normalizing and rotating a sparse-attention layer's query and key, any number of tokens, compiled and
    measured at the decode bucket's eight rows: the hosted ``Qwen4ExpQSAAttention``'s step from its fused projection
    ``qkv`` (``[T, 2·q + 2·kv]``, each query head beside its gate) to the query, the key and the gate, as the fork's
    eager modules compute it for text positions: each head's Gemma RMS norm in float32 (``x · (1 + w)``), then the
    NeoX rotation of its first ``rotary_dim`` channels in ``dtype`` against the rows ``positions`` gathers from the
    rotary cache. Returns the traced program and its example arguments; ``qk-norm-rope-sym`` is its twin."""
    import torch

    from emmy.compiler.specialize import rehint_program

    q_size, kv_size = heads * head_dim, kv_heads * head_dim

    def norm(x, weight):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x32 * (1.0 + weight.float())).to(x.dtype)

    def rotate(x, cos, sin):
        x1, x2 = x[..., : rotary_dim // 2], x[..., rotary_dim // 2 : rotary_dim]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rotary_dim:]), dim=-1)

    class QueryKey(torch.nn.Module):
        def forward(self, qkv, positions, q_weight, k_weight, cos_sin):
            t = qkv.shape[0]
            q_gate = qkv[:, : 2 * q_size].reshape(t, heads, 2 * head_dim)
            key = qkv[:, 2 * q_size : 2 * q_size + kv_size].reshape(t, kv_heads, head_dim)
            cos, sin = cos_sin[positions].unsqueeze(1).chunk(2, dim=-1)
            query = rotate(norm(q_gate[..., :head_dim], q_weight), cos, sin)
            key = rotate(norm(key, k_weight), cos, sin)
            return query.reshape(t, q_size), key.reshape(t, kv_size), q_gate[..., head_dim:].reshape(t, q_size)

    rows = 8
    example = (
        torch.zeros(rows, 2 * q_size + 2 * kv_size, dtype=dtype),
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros(head_dim, dtype=dtype),
        torch.zeros(head_dim, dtype=dtype),
        torch.empty(positions, rotary_dim, dtype=dtype),
    )
    return rehint_program(trace_split(QueryKey(), example, ["qkv", "positions"]), {"num_tokens": rows}), example


def _embed_gather_plan(rows, hidden, dtype, slots):
    """:func:`embed_gather_graph`'s plan, its table a paged buffer of :data:`EMBED_PAGE_ROWS`-row pages with ``slots``
    device slots."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph

    graph = embed_gather_graph(rows, hidden, dtype)
    graph.hints.set("cuda.paged_buffers", (("weight", 0, EMBED_PAGE_ROWS, slots),))
    return plan_from_graph(CudaBackend(tune_db="auto").compile(graph))


class _PagedTable:
    """A token-embedding table the device holds ``slots`` pages of (``EMMY_GEN_EMBED_GPU``), and ``gather``, the
    program reading up to ``capacity`` of its rows per call through the page table. The table's home is pinned,
    mapped host memory, which ``view`` addresses as a device tensor (vLLM's MTP drafter gathers from it); with zero
    slots every row is read there."""

    def __init__(self, table, slots, capacity):
        import numpy as np

        from emmy import emmy_runtime
        from emmy.compiler.backend.cuda.device import device
        from emmy.compiler.backend.cuda.program import CompiledProgram
        from emmy.compiler.backend.gpu_lock import gpu_lock

        nbytes = table.numel() * table.element_size()
        pages, page_bytes = -(-table.shape[0] // EMBED_PAGE_ROWS), nbytes // table.shape[0] * EMBED_PAGE_ROWS
        # Whole pages, the last one too: the paging program copies a page whole.
        self.pinned, home = _pinned(table, pages * page_bytes)
        self.view = home[:nbytes].view(table.dtype).view(table.shape)
        plan = _embed_gather_plan(*table.shape, table.dtype, slots)
        with gpu_lock():
            program = CompiledProgram.build_from_plan(plan, {"ids": np.zeros(capacity, dtype=np.int64)})
            self.pager = emmy_runtime.Pager()
            self.pager.declare(device(), "weight", (0, self.pinned.data_ptr()), (pages, page_bytes, slots, 0))
            self.pager.bind(program.executor, "weight")
        self.gather = _Program(program, ["ids"], list(plan.outputs))
        logger.info("[gen_runner] embed table (%.3f GiB) paged: %d of its %d pages on the device", nbytes / 2**30, slots, pages)


def _static_decode_covers_capacity(max_tokens, decode_bucket, prefill_bucket=0) -> bool:
    """Whether every scheduler-visible width is covered by the static decode twins.

    This is deliberately a strict capacity proof, not a performance heuristic.  In this lane
    symbolic programs are unnecessary and their dynamic-shape arena can be much larger than the
    quantized model's remaining VRAM.  A static compile failure must therefore fail the boot
    rather than silently reintroduce the symbolic tier after earlier layers omitted it.
    """
    return bool(
        max_tokens is not None
        and decode_bucket
        and 0 < max_tokens <= decode_bucket
        and not (prefill_bucket and prefill_bucket > decode_bucket)
    )


class EmmyGenRunner:
    def __init__(
        self,
        *,
        embed_weight,
        norm,
        hidden_size=None,
        hc_head=None,
        layer_ids=None,
        output_gates=None,
        pre,
        post,
        attn_meta,
        np_dtype,
        pre_decode=None,
        post_decode=None,
        pre_m1=None,
        post_m1=None,
        decode_bucket=16,
        prefill_capacity=None,
        pre_prefill=None,
        post_prefill=None,
        prefill_bucket=0,
        gdn=None,
        gdn_rows=None,
        moe=None,
        expert_tiers=None,
        residual_float32=False,
        activation_dtype=None,
    ):
        self._embed_weight = embed_weight  # numpy [vocab, H]
        self._norm = norm  # torch module
        # The hyper-connection stack's learned final collapse, a module beside the norm.
        self._hc_head = hc_head
        if hidden_size is None:
            if embed_weight is None:
                raise ValueError("hidden_size is required when this runner does not own the embedding table")
            hidden_size = embed_weight.shape[1]
        self._hidden_size = int(hidden_size)
        self._layer_ids = tuple(range(len(attn_meta))) if layer_ids is None else tuple(int(i) for i in layer_ids)
        if len(self._layer_ids) != len(attn_meta):
            raise ValueError(f"layer_ids has {len(self._layer_ids)} entries for {len(attn_meta)} attention layers")
        # Per layer: whether ``pre`` returns a fourth tensor, the attention output gate, which that
        # layer's ``post`` takes as its third input (a fused query/gate projection, Qwen3.5's full attention).
        self._output_gates = (False,) * len(attn_meta) if output_gates is None else tuple(output_gates)
        if len(self._output_gates) != len(attn_meta) or not all(isinstance(g, bool) for g in self._output_gates):
            raise ValueError(f"output_gates must be one bool per attention layer, got {output_gates!r}")
        self._pre = pre  # list[_Program] — symbolic (prefill / any width), empty when static-covered
        self._post = post
        self._pre_decode = pre_decode  # list[_Program] — static M=decode_bucket (or None → no bucket)
        self._post_decode = post_decode
        self._pre_m1 = pre_m1  # list[_Program] — static M=1 gemv-class twins (or None → bucket twins take T=1)
        self._post_m1 = post_m1
        self._decode_bucket = decode_bucket
        # The tensor-parallel width the routed experts are sliced across (``slice_routed_experts``).
        self._expert_slices = 1
        self._prefill_capacity = prefill_capacity  # symbolic programs' device-buffer token capacity (None -> host rebind only)
        self._pre_prefill = pre_prefill  # list[_Program] — static M=prefill_bucket chunk twins (or None → symbolic prefill)
        self._post_prefill = post_prefill
        self._prefill_bucket = prefill_bucket
        self._attn_meta = attn_meta  # per-layer list of (head_dim, num_heads, num_kv, scaling); None for a GDN layer
        # Per-layer ``{width: _Program}`` for a GDN layer, None for an attention layer. A GDN layer holds
        # None in every pre/post tier above, and an attention layer holds None here.
        self._gdn = gdn if gdn is not None else [None] * len(attn_meta)
        # The same layers' programs that keep the state after each row, keyed by width up to the verify width.
        self._gdn_rows = gdn_rows if gdn_rows is not None else [None] * len(attn_meta)
        self._gdn_geometry = None  # (cache keys, every layer's page-table geometry) for point_gdn_layers
        # MoE third seam: per-layer dict (router module + the E-stacked expert INPUT tensors
        # under ``inputs`` — weights, and for gpt-oss biases + fp8 bits/scales — plus ``top_k``
        # and the expert SHAPE GROUP the layer belongs to) or None for dense layers.
        # ``expert_tiers`` is one program set per group: ``sym`` (any width), ``bucket`` (static
        # M=decode_bucket) and ``one`` (static M=1) for the decode hot path, ``m256`` for
        # prefill-width routed row sets (see ``_launch_experts``), and
        # ``slots`` — the FIXED-SLOT decode tier: one program per group computing a row's k routed
        # experts at once over the E-stacked expert tensors (``ExpertFFN.slots``), instantiated per
        # layer in ``_ensure_device`` over that layer's experts — device tensors, or pages the
        # runtime pager moves into a per-layer budget of device slots (``EMMY_GEN_EXPERTS_GPU``) ahead
        # of each launch (the capture-legal T=1 dispatch, ``_moe_combine_slots``). A homogeneous MoE
        # has exactly one group; EXL3's mixed bit
        # allocation gives one per distinct codes shape. A tier whose schedule stages no operand
        # through a TMA descriptor (descriptors bake pointers at build) launches with
        # POINTER-SWAPPED per-expert weight slices — no D2D weight copy; descriptor-bearing
        # tiers fall back to the upload copy, still correct.
        self._moe = moe
        self._expert_tiers = expert_tiers
        from emmy import config as emmy_config

        self._routing_histogram_interval = max(0, emmy_config.gen_routing_histogram_interval()) if moe else 0
        self._routing_histogram_calls = 0
        self._routing_histogram_counts = None
        self._routing_histogram_capture_seen = False
        self._routing_histogram_file = emmy_config.gen_routing_histogram_file() if moe else ""
        # The fixed-slot tier is ALL-OR-NOTHING across groups: a whole-step CUDA graph capture
        # records one launch set for every layer, so a group left on the routed (eager) path
        # would make the captured step wrong for its layers.
        self._slots_ok = bool(expert_tiers) and all(t["slots"] is not None for t in expert_tiers)
        self._expert_swap_safe = {
            id(prog): not any("_desc" in a for launch in prog.program.plan.launches for a in launch.arg_names)
            for tiers in expert_tiers or ()
            for prog in (tiers["sym"], tiers["bucket"], tiers["one"], tiers["m256"])
            if prog is not None
        }
        # Convenience scalars of the first attention layer — correct for homogeneous models (Qwen3 /
        # Llama). Gemma-4's global layers differ, so the vLLM model reads per-layer dims via
        # ``layer_meta``. A model with GDN layers only has no attention dims at all.
        first_attn = next((meta for meta in attn_meta if meta is not None), (None, None, None, None))
        self.head_dim, self.num_heads, self.num_kv_heads, self.scaling = first_attn
        self._np_dtype = np_dtype
        self._residual_float32 = residual_float32
        self._activation_dtype = activation_dtype
        self._sym_decode_warned: set[int] = set()  # widths already reported by _warn_symbolic_decode

    def _warn_symbolic_decode(self, t: int) -> None:
        """Report ONCE per width when a decode-shaped step misses the decode twin and falls to
        the symbolic path. Silent here is a ~40% throughput loss that no audit sees: the twins
        only cover the widths in :mod:`emmy.serving.twins`, so a step landing just above the
        bucket looks like ordinary symbolic traffic. The live cause is the cudagraph ladder —
        vLLM pads a step UP to a captured size before the runner ever sees it, so a rung sitting
        one step above the bucket silently retires the twin (see ``_gen_graph_args``).

        The advice deliberately leads with the ladder rather than with the bucket: widening the
        bucket to an UNCOVERED width trades a throughput loss for a correctness risk, because such
        a width resolves its kernels cold at boot, which is neither reproducible nor accuracy-gated
        (bucket 256 on the gemma-4 image returns empty completions)."""
        if t in self._sym_decode_warned or t > 2 * self._decode_bucket:
            return
        self._sym_decode_warned.add(t)
        logger.warning(
            "[gen_runner] decode-shaped step of %d tokens missed the decode twin (bucket %d) and fell to the "
            "symbolic path — check that the cudagraph capture ladder has a rung <= the bucket (speculative "
            "decoding re-rounds it), or raise EMMY_GEN_DECODE_BUCKET to >= %d. Prefer a width this deployment "
            "has tuned kernels for: an uncovered width resolves its kernels cold, which is neither reproducible "
            "nor accuracy-gated",
            t,
            self._decode_bucket,
            t,
        )

    def layer_meta(self, layer: int) -> tuple[int, int, int, float] | None:
        """Per-layer ``(head_dim, num_heads, num_kv_heads, scaling)``. Not uniform for Gemma-4:
        its global (``full_attention``) layers use ``global_head_dim`` > the sliding layers' head_dim."""
        return self._attn_meta[layer]

    def global_layer_id(self, layer: int) -> int:
        """Absolute decoder-layer index for one rank-local program slot."""
        return self._layer_ids[layer]

    @property
    def num_layers(self) -> int:
        return len(self._attn_meta)

    @property
    def carrier_size(self) -> int:
        """Width of the residual the seam carries — ``hidden`` classically, ``hc_mult * hidden`` for a
        hyper-connection architecture. Sizes the activation arenas AND every pipeline boundary."""
        return getattr(self, "_carrier_size", None) or self._hidden_size

    @property
    def hc_mult(self) -> int:
        """Number of hyper-connection residual streams (1 when the architecture has none)."""
        return getattr(self, "_hc_mult", 1) or 1

    @property
    def decode_bucket(self) -> int:
        return self._decode_bucket

    @property
    def has_device_decode(self) -> bool:
        """True when the static decode-bucket programs exist → the device-resident decode path
        (``embed_device`` / ``forward_layer_*_device`` / ``final_norm_device``) is available."""
        return self._pre_decode is not None

    @property
    def moe_slot_width(self) -> int:
        """The widest step the fixed-slot MoE tier serves, which is the widest decode step that is
        capture-legal (``_moe_combine_slots``: no host sync, fixed launch set): 0 without the tier
        (every shape group must have its slots — see ``_slots_ok``), one token on a rank holding
        whole experts, the decode bucket where each rank holds a slice of every expert (see
        :meth:`_moe_routed`). The boot guard in ``EmmyGenModel`` keys the MoE capture ladder on it."""
        if self._moe is None or not self._slots_ok:
            return 0
        return max(1, self._decode_bucket) if self._expert_slices > 1 else 1

    @property
    def has_moe_fixed_slot(self) -> bool:
        return self.moe_slot_width > 0

    @property
    def residual_dtype(self):
        """Torch dtype transported between decoder layers (and across a pipeline boundary)."""
        if self._residual_float32:
            import torch  # noqa: PLC0415

            return torch.float32
        return self._activation_dtype

    # Group-0 views of the expert tiers: the shapes an introspecting caller (tests, the boot
    # audit) means when a model has one group, which is every homogeneous MoE.
    @property
    def _expert_sym(self):
        return self._expert_tiers[0]["sym"] if self._expert_tiers else None

    @property
    def _expert_m256(self):
        return self._expert_tiers[0]["m256"] if self._expert_tiers else None

    @property
    def _expert_slots(self):
        return self._expert_tiers[0]["slots"] if self._slots_ok else None

    @property
    def prefill_capacity(self) -> int:
        """The widest configured device-resident step.  It may be served wholly by the
        static decode twins, in which case no symbolic program or symbolic arena exists."""
        return self._prefill_capacity or 0

    @property
    def prefill_bucket(self) -> int:
        """The static prefill-chunk twins' M (0 = twins not built — prefill rides the
        symbolic programs). Chunked prefill fills steps to ``max_num_batched_tokens``
        whenever the queue is deep, so a twin at that width runs exact static grids
        (and captured-replay) on the hot chunk shape."""
        return self._prefill_bucket if self._pre_prefill is not None else 0

    @property
    def rider_width(self) -> int:
        """Static-tier coverage ABOVE the chunk twin: a step of ``T`` in
        ``(prefill_bucket, prefill_bucket + rider_width]`` splits row-wise into the chunk
        twin (first ``prefill_bucket`` rows) + the decode twin (the rider rows) — correct
        because pre/post are per-token-independent, so the row split is request-agnostic.
        This is what lets ``--max-num-batched-tokens`` sit ABOVE the chunk width: a full
        chunk step keeps carrying its decode riders (and the previous prompt's tail
        tokens) instead of freezing every decoding request for the whole chunk. 0 = no
        split coverage (either twin family missing)."""
        if self._pre_prefill is None or self._pre_decode is None:
            return 0
        return self._decode_bucket

    @classmethod
    def create(
        cls,
        model_id,
        *,
        dtype_str="float16",
        decode_bucket=16,
        max_tokens=None,
        prefill_bucket=0,
        layer_range=None,
        include_embed=True,
        include_norm=True,
        expert_slice=None,
        plan_cache=None,
        lora_rank=None,
        verify_width=0,
    ):
        """``model_id`` is a local checkpoint directory or an HF repo id, the latter optionally
        carrying its revision as ``<repo>@<revision>`` (the serving shim tags vLLM's
        ``--revision`` on). Everything the runner resolves from the checkpoint — detection,
        snapshot, the coded allocation, the pack key — goes through the tagged id, so a repo
        publishing one rung per branch serves the rung that was asked for."""
        import torch
        from transformers import AutoModelForCausalLM

        from emmy.compiler.loader.safetensors import split_revision, warn_if_unpinned
        from emmy.compiler.trace.huggingface import _auto_config_from_pretrained, quantized_checkpoint_dir, slice_routed_experts

        warn_if_unpinned(model_id)  # covers both lanes below, including the plain from_pretrained one
        expert_slices = expert_slice[1] if expert_slice else 1
        # A quantized checkpoint cannot go through ``from_pretrained`` (transformers would
        # engage its own quantizer machinery); build the twin from config and stream the shards —
        # dense trunk coded or loaded as real values (see ``coded_trunk`` below), expert tensors
        # kept fp8 as raw bits; a packed NVFP4 expert raises (``load_quantized_split``).
        qdir = quantized_checkpoint_dir(model_id)
        if qdir is not None:
            # EXL3, AWQ, NVFP4 and FP8 keep the TRUNK coded too: expanding the checkpoint before
            # compile gives back most of its memory savings.
            from functools import partial

            from emmy import config as emmy_config
            from emmy.compiler.loader.quant import checkpoint_quant_digest, checkpoint_quant_summary
            from emmy.compiler.trace.huggingface import load_quantized_split

            coded_trunk = _coded_trunk(qdir)
            # The RESOLVED directory and the scheme summary are logged, not just the requested id:
            # a repo that publishes one rung per branch resolves to a per-commit snapshot, and this
            # line is how a boot proves which rung it actually opened.
            logger.info(
                "[gen_runner] loading %s (%s, quantized checkpoint: dense trunk %s, experts compressed) — resolved %s, %s, key %s...",
                model_id,
                dtype_str,
                "coded" if coded_trunk else "as values",
                qdir,
                checkpoint_quant_summary(qdir),
                checkpoint_quant_digest(qdir),
            )
            # Under an expert budget the load reads the experts' shapes alone, and the device path reads each layer's
            # values after the compile, placing it before it reads the next: the host never holds every expert, and
            # never holds them beside the compile's workers.
            stream = emmy_config.gen_experts_gpu() is not None
            model, expert_store = load_quantized_split(
                qdir,
                getattr(torch, dtype_str),
                compress_trunk=coded_trunk,
                layer_range=layer_range,
                include_embed=include_embed,
                include_norm=include_norm,
                expert_slice=expert_slice,
                hosted_by_engine=True,  # the runner never runs a hyper-connection layer's attention or PLE
                experts="meta" if stream else True,
            )
            if stream:
                dtype = getattr(torch, dtype_str)
                expert_store["read"] = partial(load_quantized_split, qdir, dtype, trunk=False, expert_slice=expert_slice)
            with torch.device("cpu"):
                return cls.from_model(
                    model,
                    dtype_str=dtype_str,
                    decode_bucket=decode_bucket,
                    max_tokens=max_tokens,
                    prefill_bucket=prefill_bucket,
                    expert_store=expert_store,
                    layer_range=layer_range,
                    include_embed=include_embed,
                    include_norm=include_norm,
                    expert_slices=expert_slices,
                    plan_cache=plan_cache,
                    lora_rank=lora_rank,
                    verify_width=verify_width,
                )
        logger.info("[gen_runner] loading %s (%s, CPU trace)...", model_id, dtype_str)
        repo, revision = split_revision(model_id)
        with torch.device("cpu"):
            # Resolve the config through the shared helper: a host vLLM process re-registers some
            # model types onto its own minimal config class (no derived fields — DeepSeek V4 loses
            # ``layer_types``), and the helper reloads with Transformers' native class in that case.
            config = _auto_config_from_pretrained(repo, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=getattr(torch, dtype_str), config=config).eval()
            if expert_slice is not None:
                slice_routed_experts(model, *expert_slice)
            return cls.from_model(
                model,
                dtype_str=dtype_str,
                decode_bucket=decode_bucket,
                max_tokens=max_tokens,
                prefill_bucket=prefill_bucket,
                layer_range=layer_range,
                include_embed=include_embed,
                include_norm=include_norm,
                expert_slices=expert_slices,
                plan_cache=plan_cache,
                lora_rank=lora_rank,
                verify_width=verify_width,
            )

    @classmethod
    def create_mtp(cls, model_id, *, dtype_str="float16", decode_bucket=16, max_tokens=None, prefill_bucket=0):
        """A runner over the checkpoint's multi-token-prediction head, and the head's prologue program.

        The head is one attention decoder layer and a final norm, fed by a prologue that projects the token's
        embedding and the target's last hidden state, each normalized, into one hidden vector. The layer and the
        norm load into a one-layer CausalLM of the target's architecture, so the runner compiles them as it
        compiles any layer; the embedding and the output head are the target's. Returns ``(runner, prologue)``,
        where ``prologue(embeds, hidden)`` maps two ``[T, H]`` CUDA tensors to the layer's ``[T, H]`` input."""
        import copy

        import torch
        from transformers import AutoModelForCausalLM

        from emmy.compiler.dtype import get
        from emmy.compiler.loader.safetensors import load_sources_by_path, split_revision
        from emmy.compiler.trace.huggingface import (
            _auto_config_from_pretrained,
            build_mtp_prologue,
            load_quantized_split,
            quantized_checkpoint_dir,
        )

        repo, revision = split_revision(model_id)
        config = _auto_config_from_pretrained(repo, revision=revision)
        text = copy.deepcopy(getattr(config, "text_config", config))
        text.num_hidden_layers = 1
        text.layer_types = ["full_attention"]
        dtype = getattr(torch, dtype_str)
        qdir = quantized_checkpoint_dir(model_id)
        expert_store = None
        if qdir is not None:
            # A quantized head streams from the shards as the trunk does, its weights kept coded.
            model, expert_store = load_quantized_split(
                qdir, dtype, compress_trunk=_coded_trunk(qdir), include_embed=False, hosted_by_engine=True, config=text, mtp=True
            )
        else:
            # The trunk's own layers rename out of the model's way; the head's layer and norm take their places.
            mapping = {r"^model\.language_model\.": "trunk.", r"^mtp\.layers\.0\.": "model.layers.0.", r"^mtp\.norm\.": "model.norm."}
            with torch.device("cpu"):
                model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype, config=text, key_mapping=mapping).eval()
        with torch.device("cpu"):
            runner = cls.from_model(
                model,
                dtype_str=dtype_str,
                decode_bucket=decode_bucket,
                max_tokens=max_tokens,
                prefill_bucket=prefill_bucket,
                expert_store=expert_store,
                include_embed=False,
                include_norm=True,
            )
        prologue = build_mtp_prologue(type(model.model.norm), text.hidden_size, text.rms_norm_eps)
        names = {
            "mtp.fc.weight": prologue.fc.weight,
            "mtp.pre_fc_norm_embedding.weight": prologue.norm_embedding.weight,
            "mtp.pre_fc_norm_hidden.weight": prologue.norm_hidden.weight,
        }
        stored = load_sources_by_path(model_id, names)
        with torch.no_grad():
            for name, param in names.items():
                param.copy_(torch.from_numpy(stored[name]))
        prologue = prologue.to(dtype).eval()
        # A symbolic trace at one row would read the token axis as a size-one broadcast.
        example = [torch.zeros(8, text.hidden_size, dtype=dtype), torch.zeros(8, text.hidden_size, dtype=dtype)]
        program, _ = _compile_split(prologue, example, ["embeds", "hidden"], get(dtype_str), capacity=max_tokens, twin="mtp.prologue")

        def run(embeds, hidden):
            (out,) = program.run_device_sym([embeds, hidden])
            return out

        return runner, run

    @classmethod
    def from_model(
        cls,
        model,
        *,
        dtype_str="float16",
        decode_bucket=16,
        max_tokens=None,
        prefill_bucket=0,
        expert_store=None,
        layer_range=None,
        include_embed=True,
        include_norm=True,
        expert_slices=1,
        plan_cache=None,
        lora_rank=None,
        verify_width=0,
    ):
        """Build from an already-loaded CausalLM module (the network-free path). ``model``
        must be on CPU for the trace. ``expert_store`` (a quantized checkpoint's
        ``load_quantized_split`` result) supplies the per-layer expert input tensors —
        fp8 bits + scales + biases — in place of the twin's expert params (which stay meta
        on the quantized path); the expert programs are then compiled with the decode + scale
        algebra spelled in-graph (``spell_quantized_inputs`` via ``_compile_split``), one program
        set per distinct expert SHAPE. A store whose ``trunk`` is ``"codes"`` (AWQ/EXL3) also puts
        the TRUNK on the checkpoint-sourced lane, so its coded linears stay compressed on the card.
        ``expert_slices`` is the tensor-parallel width the routed experts arrive sliced across
        (``slice_routed_experts``); it keys the pack, since the slicing changes every expert program."""
        import numpy as np
        import torch

        from emmy.compiler.dtype import get
        from emmy.compiler.trace.huggingface import (
            build_attention_split_wrapper,
            build_gdn_state_wrapper,
            build_moe_slots_wrapper,
            build_moe_split_wrapper,
            deinterleave_gate_up,
            hyper_connection_seam,
            moe_block_parts,
            moe_expert_layout,
        )
        from emmy.serving.twins import _attention_query_layout

        dtype = getattr(torch, dtype_str)
        compiler_dtype = get(dtype_str)
        np_dtype = compiler_dtype.np
        trunk = getattr(model, "model", model)
        # Multimodal wrappers (gemma-4 "unified") nest the decoder stack + embed/norm under
        # ``language_model`` and carry the text dims on ``config.text_config``.
        trunk = getattr(trunk, "language_model", trunk)
        all_layers = trunk.layers
        text_config = getattr(model.config, "text_config", model.config)
        if lora_rank is not None and (getattr(text_config, "model_type", None) != "llama" or expert_store is not None):
            raise ValueError("LoRA serving currently supports plain FP16 Llama decoder layers")
        hidden = text_config.hidden_size
        precision_contract = _generation_precision_contract(getattr(text_config, "model_type", None), expert_store)
        residual_float32 = precision_contract is not None
        residual_dtype = torch.float32 if residual_float32 else dtype
        start, end = layer_range or (0, len(all_layers))
        if not 0 <= start < end <= len(all_layers):
            raise ValueError(f"layer_range must be within 0..{len(all_layers)}, got {(start, end)}")
        layer_items = list(enumerate(all_layers[start:end], start=start))
        layers = [block for _i, block in layer_items]

        def _meta(attn):
            # Per-layer attention dims. Gemma-4's global layers use a larger head_dim
            # (``global_head_dim``) than its sliding layers, so this is NOT uniform across layers.
            hd = attn.head_dim
            if getattr(attn, "q_proj", None) is None:
                # A hyper-connection architecture hands the WHOLE attention sublayer to the engine
                # (DeepSeek V4 → the 1Cat fork's paged MLA), so there is no external q/k/v to size.
                # The declared head count still describes what that sublayer returns.
                return hd, int(getattr(attn, "num_heads", 0) or 0), 1, float(getattr(attn, "scaling", hd**-0.5))
            # Not ``q_proj.out_features // hd``: a fused query/gate projection is twice the query width.
            num_heads, _width = _attention_query_layout(attn)
            return hd, num_heads, attn.k_proj.out_features // hd, attn.scaling

        attn_meta = []  # per-layer (head_dim, num_heads, num_kv, scaling)
        output_gates = []  # per-layer: does ``pre`` emit an attention output gate for ``post``?

        def gate_example(gated, rows, width):
            """``post``'s third example input on a layer with a fused query/gate projection: the gate
            half ``pre`` emits, as wide as the attention output. Nothing on any other layer."""
            return [torch.zeros(rows, width, dtype=dtype)] if gated else []

        carrier = hidden  # the seam's residual width; a hyper-connection layer widens it below
        from emmy.compiler.backend.cuda.program import BufferArena

        pre_programs, post_programs = [], []
        pre_decode, post_decode = [], []
        pre_m1, post_m1 = [], []
        pre_prefill, post_prefill = [], []
        decode_ok = decode_bucket and decode_bucket > 0
        from emmy import config as emmy_config

        # The gemv-class T=1 tier is OFF by default (EMMY_GEN_M1_TIER=1 to enable): the M=1
        # matvec forms are gemv-fast, but the fused norm→merged edges lift with ZERO free axes
        # at M=1 and schedule as grid-1 kernels — recognition cannot bind the degenerate
        # composition yet, so an enabled tier would deploy ms-class kernels. Infra is complete
        # (build/routing/chaining/pack names); flip the gate once the recognizer gap closes.
        m1_ok = bool(decode_ok and decode_bucket > 1 and emmy_config.gen_m1_tier())
        # The prefill-chunk twin only pays ABOVE the decode bucket (an equal-or-smaller
        # bucket is fully shadowed by the decode twins' routing).
        prefill_ok = prefill_bucket and prefill_bucket > max(decode_bucket or 0, 0)

        # Pack lookup (EMMY_PACK_DIR): one pack for the whole per-layer program set, each program valid while the
        # golden rows its compile read are (``backend.pack``). The
        # validity key is the model's config hash + the serving shape — deliberately NO model
        # id/path: the baked image resolves the model to a snapshot *path* offline while the
        # warm boot uses the hub id, and the config hash already pins identity.
        # The config hash must strip the VOLATILE fields or the path sneaks back in:
        # ``_name_or_path`` records the load spelling (the hub id at warm time, the snapshot
        # path on a baked offline boot), so hashing to_json_string() keyed the warm pack and
        # the baked boot APART — the 2026-07-24 verify failure (66 runtime recompiles on an
        # image whose warm had converged). ``transformers_version`` churns the same way.
        # ``eos_token_id`` is generation policy, not program structure: excluding only that
        # semantic field lets base/IT checkpoints with identical tensor geometry share plans.

        from emmy import config as emmy_config
        from emmy.compiler.backend.pack import load_pack, pack_path
        from emmy.compiler.backend.plan_cache import PlanTemplateCache
        from emmy.compiler.loader.quant import checkpoint_quant_digest
        from emmy.compiler.pipeline.search.policy.greedy import evidence_reads

        pack_key = {
            "kind": "gen-split",
            "model": str(getattr(text_config, "model_type", "gen")),  # label + key; config-derived, path-stable
            "config_sha": _program_config_sha(model.config),
            "dtype": dtype_str,
            "decode_bucket": int(decode_bucket or 0),
            "max_tokens": int(max_tokens or 0),
            "prefill_bucket": int(prefill_bucket or 0),
            "layer_start": int(start),
            "layer_end": int(end),
        }
        if lora_rank is not None:
            pack_key["lora_rank"] = int(lora_rank)
        if verify_width:
            pack_key["verify_width"] = int(verify_width)
        if expert_slices > 1:
            pack_key["expert_slices"] = int(expert_slices)
        if precision_contract is not None:
            pack_key["precision_contract"] = precision_contract
        # The config hash alone does NOT identify a compressed checkpoint: the twin is built from a
        # config the loader band strips of its compression scheme, so two rungs of one repo — same
        # architecture, different per-tensor rates and therefore different coded extents and
        # programs — hash identically and would share this pack. Key on the loader's own digest of
        # the checkpoint too (``None`` for an uncompressed one, which keeps its existing key).
        if (ckpt_dir := (expert_store or {}).get("dir")) and (qd := checkpoint_quant_digest(ckpt_dir)) is not None:
            pack_key["quant_sha"] = qd
        pack_at = pack_path(emmy_config.pack_dir(), pack_key) if emmy_config.pack_dir() is not None else None
        loaded = load_pack(pack_at, key=pack_key) if pack_at is not None else None
        if loaded is not None:
            # "pack hit" is a contract: the serving image's verify.sh greps docker logs for it.
            hits = sum(entry.plan is not None for entry in loaded.values())
            logger.info("[gen_runner] pack hit at %s — skipping trace + compile for %d program(s)", pack_at, hits)
            # A logger-independent hit marker: the container logging config swallows this
            # module's INFO lines, so the image verify (docker/vllm-emmy-serve/verify.sh)
            # asserts the pack hit on this file instead of a log grep.
            try:
                (pack_at / ".pack_hit").touch()
            except OSError:
                pass
            # The pack records which twin sets survived their compiles — honor that instead
            # of re-attempting a twin the save-time boot already saw fail.
            # Any attention layer's program stands for the set: the stage's first layer may be a GDN
            # layer, which has no ``pre`` program at all.
            decode_ok = decode_ok and any(name.endswith(".pre.decode") for name in loaded)
            prefill_ok = prefill_ok and any(name.endswith(".pre.prefill") for name in loaded)

        static_only = _static_decode_covers_capacity(max_tokens, decode_bucket, prefill_bucket) and bool(decode_ok)
        if static_only:
            logger.info(
                "[gen_runner] static decode tier covers configured capacity %d (bucket %d) — omitting symbolic arenas",
                max_tokens,
                decode_bucket,
            )

        def stored(name):
            entry = loaded.get(name) if loaded is not None else None
            return entry.plan if entry is not None else None

        plans: dict = {}
        reads: dict = {}  # program -> the kernels whose evidence its compile read (``evidence_reads``), for the pack
        # One cold-boot compile session for every split. Plans remain per program (and retain
        # each layer's actual checkpoint provenance); only binding-neutral compiled structure
        # is shared. A pack hit supplies ``plan=`` and bypasses this cache entirely. A caller
        # building SEVERAL runners in one process passes its own cache to make the session span
        # them: the templates are binding-neutral, so two models sharing a layer shape compile it
        # once (the whole point of the cache, which a per-runner instance cannot reach).
        plan_cache = PlanTemplateCache() if plan_cache is None else plan_cache

        traced: dict = {}  # twin -> its trace from the fork-less prescan, which its build compiles

        def build(name, *args, **kw):
            with evidence_reads() as read:
                prog, built_plan = _compile_split(
                    *args, plan=stored(name), plan_cache=plan_cache, twin=name, traced=traced.pop(name, None), **kw
                )
            plans[name], reads[name] = built_plan, loaded[name].reads if stored(name) is not None else frozenset(read)
            return prog

        # A CODED trunk (``load_quantized_split(..., compress_trunk=True)``) binds its constants
        # from the CHECKPOINT rather than from the twin's parameters, which are placeholders
        # there. ``id_to_key`` maps a parameter tensor's identity to its full checkpoint path, so
        # each wrapper's trace can be re-addressed and its coded-weight speller can fire (see
        # :func:`_retarget_constants`). Everything else keeps the module lane.
        ckpt = (
            (expert_store["dir"], checkpoint_key_map(model, expert_store["keys"])) if (expert_store or {}).get("trunk") == "codes" else None
        )
        fork_less_of: dict[str, frozenset] = {}  # binding-neutral program -> its fork-less weights

        def settle_fork_less(scope, twin, wrapper, example_args, argnames):
            """Before a wrapper's first twin decides any layout, settle folded each weight one of its twins reads with
            no layout fork: that reader stays folded whatever the narrowest twin would pick. A twin from the pack
            compiles nothing."""
            if stored(twin) is not None:
                return
            from emmy.compiler.backend.plan_cache import binding_neutral_key
            from emmy.compiler.context import Context

            graph = traced[twin] = _traced_split(wrapper, example_args, argnames, ckpt)
            key = binding_neutral_key(graph)
            if key not in fork_less_of:
                fork_less_of[key] = frozenset(fork_less_weights(graph, Context.probe()))
            scope.fix(twin, fork_less_of[key])

        # One arena for every program this runner builds: layers run sequentially, so
        # all layers' activation buffers + scratch slabs share one layer's worth of
        # device memory instead of scaling with num_layers.
        arena = BufferArena()
        # Fixed-slot programs also execute serially, but their scratch must not alias the trunk
        # arena because the post program's h/xn outputs stay live across every slot launch.
        # One separate arena can safely serve every slot and every expert shape group.
        slot_arena = BufferArena()
        group_arena = BufferArena()
        moe_meta: list = []  # per-layer: None (dense) or the router + 3-D expert weight tensors
        # ONE expert program set per SHAPE GROUP, shared by every MoE layer in that group
        # (weights are inputs): the symbolic any-width program plus static decode-bucket / M=1
        # twins (the decode hot path — the symbolic grids are the wrong shape at decode widths)
        # and the fixed-slot instances. Homogeneous MoEs (gpt-oss, OLMoE) have exactly one
        # group, and group 0 keeps the original pack names so their packs stay valid; EXL3's
        # mixed bit allocation is what makes a second group appear — K varies per layer, so the
        # codes shape does, so the baked program does.
        expert_tiers: list[dict] = []
        expert_groups: dict[tuple, int] = {}  # shape key → group index
        moe_top_k = int(getattr(text_config, "num_experts_per_tok", 0) or 0)

        def _build_expert_group(g, experts, einputs, expert_w, expert_fmt, trellis, has_bias, transposed, layer):
            """Compile one expert SHAPE GROUP's whole program set: the symbolic any-width
            program, the static decode-bucket / M=1 / M=256 twins, and the fixed-slot program over
            the E-stacked expert tensors. Returns the tier dict every layer of this group
            routes through (:meth:`_launch_experts`, :meth:`_moe_combine_slots`).

            Group 0 keeps the original pack names (``moe.expert.sym`` and friends), so a
            single-group model — every shipped MoE image today — packs exactly as before; later
            groups take a ``g<N>`` infix. Each twin keeps its own failure contract: a compile
            failure drops that tier FOR THIS GROUP and the symbolic program stays the fallback.
            The fixed-slot tier is the one all-or-nothing decision, resolved by the caller: a
            whole-step capture cannot mix a captured group with a routed one."""
            pre = "moe.expert." if g == 0 else f"moe.expert.g{g}."
            # Forward-arg examples in wrapper-signature order (weights, then biases) at
            # the VALUE dtype — the trace is quantization-blind; fp8 bits and trellis
            # codes alike trace as the dense logical weight. Quantized experts append
            # the scale examples (the speller appends the scale inputs after the forward
            # args, in spec order); EXL3 passes its channel vectors by NAME instead.
            if trellis:
                inter, hidden_e = experts.gate_up_proj.shape[1] // 2, experts.gate_up_proj.shape[2]
                logical = {"w_gate": (inter, hidden_e), "w_up": (inter, hidden_e), "w_down": (hidden_e, inter)}
                w_names = list(logical)
            elif expert_fmt in ("mxfp4", "nvfp4"):
                w_names = ["w_gate_up", "w_down"] + (["b_gate_up", "b_down"] if has_bias else [])
                logical = {
                    "w_gate_up": tuple(experts.gate_up_proj.shape[1:]),
                    "w_down": tuple(experts.down_proj.shape[1:]),
                }
                if has_bias:
                    logical.update({n: tuple(einputs[n].shape[1:]) for n in ("b_gate_up", "b_down")})
            else:
                w_names = ["w_gate_up", "w_down"] + (["b_gate_up", "b_down"] if has_bias else [])
                logical = {n: tuple(einputs[n].shape[1:]) for n in w_names}
            example_w = [torch.zeros(*logical[n], dtype=dtype) for n in w_names]
            quant_specs = mxfp4_specs = nvfp4_specs = trellis_specs = aux_examples = None
            if expert_fmt not in (None, "mxfp4", "nvfp4") and not trellis and einputs["w_gate_up"].dtype == torch.uint8:
                quant_specs = {
                    "w_gate_up": (expert_fmt, tuple(einputs["w_gate_up_scale"].shape[1:]), "f32"),
                    "w_down": (expert_fmt, tuple(einputs["w_down_scale"].shape[1:]), "f32"),
                }
                example_w += [torch.zeros(*einputs[f"{n}_scale"].shape[1:], dtype=torch.float32) for n in ("w_gate_up", "w_down")]
            if expert_fmt == "mxfp4":
                mxfp4_specs = {n: (tuple(einputs[n].shape[1:]), tuple(einputs[f"{n}_scale"].shape[1:])) for n in ("w_gate_up", "w_down")}
                aux_examples = {
                    n: torch.zeros(*einputs[n].shape[1:], dtype=torch.uint8)
                    for n in ("w_gate_up", "w_down", "w_gate_up_scale", "w_down_scale")
                }
            if expert_fmt == "nvfp4":
                nvfp4_specs = {n: (tuple(einputs[n].shape[1:]), tuple(einputs[f"{n}_scale"].shape[1:])) for n in ("w_gate_up", "w_down")}
                aux_examples = {
                    n + leaf: torch.zeros(*einputs[n + leaf].shape[1:], dtype=einputs[n + leaf].dtype)
                    for n in ("w_gate_up", "w_down")
                    for leaf in ("", "_scale", "_scale_2")
                }
            if trellis:
                cbs = (expert_store or {}).get("codebooks", {}).get(layer) or {}
                trellis_specs = {n: (int(cbs.get(n, 0)), tuple(einputs[n].shape[1:])) for n in w_names}
                # The build feed by NAME: the codes replace their dense trace placeholder
                # (the speller re-mints the input at the packed shape) and the channel
                # vectors are new inputs. Each takes the store's own per-expert shape.
                aux_examples = {
                    f"{n}{leaf}": torch.zeros(*einputs[f"{n}{leaf}"].shape[1:], dtype=einputs[f"{n}{leaf}"].dtype)
                    for n in w_names
                    for leaf in ("", "_suh", "_svh")
                }
            # EVERY per-expert input, in a stable order: the fixed-slot tier
            # table-resolves exactly these, and they are the expert program's whole
            # weight-streaming floor (expert weights are graph inputs).
            ind_names = (
                tuple(w_names) + tuple(f"{n}_scale" for n in quant_specs or ()) + tuple(n for n in aux_examples or () if n not in w_names)
            )
            expert_kw = {
                "quant_specs": quant_specs,
                "mxfp4_specs": mxfp4_specs,
                "mxfp4_transposed": transposed if mxfp4_specs else None,
                "nvfp4_specs": nvfp4_specs,
                "trellis_specs": trellis_specs,
                "aux_examples": aux_examples,
                "weight_inputs": ind_names,
            }
            tiers = {
                "sym": None,
                "bucket": None,
                "one": None,
                "m256": None,
                "slots": None,
                "slot_rows": {},
                "group": {},
                "ind_names": ind_names,
            }
            with torch.device("cpu"):
                if not static_only:
                    tiers["sym"] = build(
                        pre + "sym",
                        expert_w,
                        [torch.zeros(8, hidden, dtype=dtype), *example_w],
                        ["x"],
                        compiler_dtype,
                        arena=arena,
                        # The one program that can be handed the WHOLE step: pre/post split a
                        # rider-width step across their static twins, but the routed dispatch
                        # runs per expert over the step's own rows, and nothing stops every row
                        # from choosing one expert (vLLM's profiling run, whose dummy rows are
                        # identical, always does). Size it to the widest step the plugin admits
                        # — the prefill capacity plus the decode-bucket rider allowance.
                        capacity=None if max_tokens is None else max_tokens + decode_bucket,
                        **expert_kw,
                    )
                # Static expert twins — the decode hot path. Same failure contract as
                # the per-layer twins: a compile failure drops the tier, the symbolic
                # program stays the correct fallback. Names avoid the ".decode"/".m1"
                # pack keep-filter suffixes — these tiers are not gated by the per-layer
                # twin flags.
                for tier, m in (("bucket", decode_bucket if decode_ok else 0), ("one", 1), ("m256", EXPERT_PREFILL_M)):
                    # The M=256 prefill twin is the mean per-expert chunk width (§4 of the
                    # dispatch design); it only pays above the decode bucket (an equal-or-larger
                    # bucket fully shadows it).
                    if not m or (tier == "m256" and (static_only or m <= max(decode_bucket or 0, 0))):
                        continue
                    try:
                        tiers[tier] = build(
                            pre + tier,
                            expert_w,
                            [torch.zeros(m, hidden, dtype=dtype), *example_w],
                            None,
                            compiler_dtype,
                            arena=arena,
                            **expert_kw,
                        )
                    except Exception as ex:  # noqa: BLE001 — any compile failure → the group's symbolic program
                        logger.warning(
                            "[gen_runner] expert %s twin compile failed for group %d (%s); that width rides a wider tier", tier, g, ex
                        )
                # FIXED-SLOT decode tier (MoE): ONE program per group computing a row's k routed experts at
                # once (``ExpertFFN.slots``) — the E-stacked expert tensors are its inputs, gathered along the
                # expert axis by the router's indices, so the kernels read them directly with no per-step
                # staging. Below the device budget (``EMMY_GEN_EXPERTS_GPU``) those inputs are PAGED one expert
                # per page: the compiler splices the paging program ahead of every launch that touches them and
                # the runtime pager holds the device slots (``_ensure_device`` binds one program instance per
                # layer over that layer's experts). A compile failure drops the tier (routed, eager decode; the
                # boot capture guard sees it gone).
                if tiers["one"] is not None and moe_top_k > 0:
                    from emmy import config as emmy_config

                    num_e = next(iter(einputs.values())).shape[0]
                    paging = emmy_config.gen_expert_slots(num_e, moe_top_k)
                    # Shape carriers as large as every expert of a layer: never written, so their pages cost no host memory.
                    stacked_w = [torch.empty(num_e, *logical[n], dtype=dtype) for n in w_names]
                    if quant_specs:
                        stacked_w += [torch.empty(*einputs[f"{n}_scale"].shape, dtype=torch.float32) for n in ("w_gate_up", "w_down")]
                    stacked_kw = {
                        "quant_specs": {n: (fmt, tuple(einputs[f"{n}_scale"].shape), dt) for n, (fmt, _, dt) in quant_specs.items()}
                        if quant_specs
                        else None,
                        "mxfp4_specs": {n: (tuple(einputs[n].shape), tuple(einputs[f"{n}_scale"].shape)) for n in mxfp4_specs}
                        if mxfp4_specs
                        else None,
                        "mxfp4_transposed": transposed if mxfp4_specs else None,
                        "nvfp4_specs": {n: (tuple(einputs[n].shape), tuple(einputs[f"{n}_scale"].shape)) for n in nvfp4_specs}
                        if nvfp4_specs
                        else None,
                        "trellis_specs": {n: (codebook, tuple(einputs[n].shape)) for n, (codebook, _) in trellis_specs.items()}
                        if trellis_specs
                        else None,
                        "aux_examples": {n: torch.zeros(*einputs[n].shape, dtype=einputs[n].dtype) for n in aux_examples}
                        if aux_examples
                        else None,
                        "weight_inputs": ind_names,
                    }
                    # One row's k picks; on experts sliced across ranks (resident, in the ``F.linear`` form) also
                    # several rows at once, each against its own picks, at every slot width up to the decode bucket: a
                    # decode step of several tokens then runs one launch set, of the narrowest program that holds it,
                    # instead of one per row. A Qwen4Exp program of up to ``SUMMED_SLOT_ROWS`` rows also takes the
                    # router's scores and the shared expert's output and returns the layer's routed sum
                    # (``ExpertFFN.slots_sum``).
                    sliced = expert_slices > 1 and paging is None and not transposed
                    widths = (1, *slot_widths(decode_bucket or 0)) if sliced else (1,)
                    qwen4_exp = getattr(text_config, "model_type", None) == "qwen4_exp_text"
                    for rows in widths:
                        summed = qwen4_exp and rows <= SUMMED_SLOT_ROWS
                        wrapper = build_moe_slots_wrapper(expert_w, "slots_sum" if summed else "slots")
                        name = pre + ("slots" if rows == 1 else f"slots{rows}")
                        picks = (moe_top_k,) if rows == 1 else (rows, moe_top_k)
                        sums = [torch.zeros(picks, dtype=dtype), torch.zeros(rows, hidden, dtype=dtype)] if summed else []
                        slot_examples = [torch.zeros(rows, hidden, dtype=dtype), torch.zeros(picks, dtype=torch.int64), *sums, *stacked_w]
                        try:
                            with evidence_reads() as read:
                                _, slot_plan = _compile_split(
                                    wrapper,
                                    slot_examples,
                                    None,
                                    compiler_dtype,
                                    plan=stored(name),
                                    plan_cache=plan_cache,
                                    paged_inputs=tuple((n, paging[0]) for n in ind_names) if paging is not None else None,
                                    # Only the plan is kept: off the arena, this build's memory goes with it.
                                    **stacked_kw,
                                )
                            reads[name] = loaded[name].reads if stored(name) is not None else frozenset(read)
                            tier = {
                                "wrapper": wrapper,
                                "plan": slot_plan,
                                "examples": slot_examples,
                                "aux_examples": stacked_kw["aux_examples"],
                                "weight_inputs": ind_names,
                                "dtype": compiler_dtype,
                                "arena": slot_arena,
                                "paged": paging,
                            }
                            if rows == 1:
                                tiers["slots"] = tier
                            else:
                                tiers["slot_rows"][rows] = tier
                            plans[name] = slot_plan
                        except Exception as ex:  # noqa: BLE001 — any compile failure → routed fallback, loudly
                            logger.warning(
                                "[gen_runner] fixed-slot expert program build failed for group %d at %d rows (%s); %s",
                                g,
                                rows,
                                ex,
                                "single-token decode keeps the routed expert path (eager, no whole-step capture)"
                                if rows == 1
                                else "a wider decode step runs the one-row program row by row",
                            )
                            break
                    # The grouped prefill programs (``ExpertFFN.blocks``) on the same resident sliced experts: a prefill
                    # step runs its experts ``EXPERT_GROUP`` at a time, each against blocks of its rows, in place of one
                    # launch set per expert (:meth:`_launch_experts`): blocks of the decode bucket for the experts routed
                    # that many rows or fewer, blocks of ``EXPERT_PREFILL_M`` for the rest. A compile failure leaves that
                    # width's experts on the per-expert tiers.
                    if expert_slices > 1 and paging is None and not transposed and not static_only and hasattr(expert_w, "blocks"):
                        for rows in sorted({decode_bucket or 0, EXPERT_PREFILL_M} - {0, 1}):
                            name = pre + f"group{rows}"
                            examples = [
                                torch.zeros(EXPERT_GROUP, rows, hidden, dtype=dtype),
                                torch.zeros(EXPERT_GROUP, dtype=torch.int64),
                                *stacked_w,
                            ]
                            try:
                                with evidence_reads() as read:
                                    _, group_plan = _compile_split(
                                        build_moe_slots_wrapper(expert_w, "blocks"),
                                        examples,
                                        None,
                                        compiler_dtype,
                                        plan=stored(name),
                                        plan_cache=plan_cache,
                                        **stacked_kw,
                                    )
                                reads[name] = loaded[name].reads if stored(name) is not None else frozenset(read)
                                tiers["group"][rows] = {
                                    "wrapper": build_moe_slots_wrapper(expert_w, "blocks"),
                                    "plan": group_plan,
                                    "examples": examples,
                                    "aux_examples": stacked_kw["aux_examples"],
                                    "weight_inputs": ind_names,
                                    "dtype": compiler_dtype,
                                    "arena": group_arena,
                                }
                                plans[name] = group_plan
                            except Exception as ex:  # noqa: BLE001 — any compile failure → the per-expert tiers, loudly
                                logger.warning(
                                    "[gen_runner] grouped prefill expert program build failed for group %d at %d rows (%s); "
                                    "prefill keeps one launch set per expert at that width",
                                    g,
                                    rows,
                                    ex,
                                )
                if static_only and tiers["bucket"] is None:
                    raise RuntimeError(
                        f"expert group {g} static decode compile failed while bucket {decode_bucket} "
                        f"covers the configured capacity {max_tokens}; no symbolic fallback was allocated"
                    )
            return tiers

        # A GDN layer never pads: a padded token would still decay its recurrent state and enter its
        # convolution history. It therefore gets one exact-width program per static width, and width 1
        # is always among them so that any token count decomposes into these widths.
        gdn_widths = sorted({w for w in (1, decode_bucket, prefill_bucket) if w and w > 0}, reverse=True)
        gdn_programs: list = []  # per-layer: None (attention) or a _GdnLayer
        gdn_rows: list = []  # per-layer: None (attention) or {width: _Program} keeping every row's state
        gdn_tables: list = []  # the per-layer page tables of every GDN layer, one tensor made by the first GDN layer

        def _build_gdn_layer(i, block):
            """The whole-layer programs of one GDN layer, keyed by static width. The recurrent state and the
            convolution history are explicit inputs and outputs, so a program at any of these widths continues
            a request from the state another one returned."""
            mixer = block.linear_attn
            wrapper = build_gdn_state_wrapper(block)
            consts = _WeightScope()  # every width binds the SAME weights — share one upload

            def example(width):
                return [
                    torch.zeros(1, width, hidden, dtype=dtype),
                    torch.zeros(1, mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim, dtype=torch.float32),
                    torch.zeros(1, mixer.conv_dim, mixer.conv_kernel_size, dtype=dtype),
                ]

            # Narrowest first: the first width built settles each transposed weight's layout for the layer.
            with torch.device("cpu"):
                for width in gdn_widths:
                    settle_fork_less(consts, f"L{i:02d}.gdn{width}", wrapper, example(width), None)
                built = {
                    width: build(
                        f"L{i:02d}.gdn{width}",
                        wrapper,
                        example(width),
                        None,
                        compiler_dtype,
                        dev_consts=consts,
                        ckpt=ckpt,
                        arena=arena,
                        paged_outputs=(-2, -1),  # the new state and history, after the row outputs
                    )
                    for width in sorted(gdn_widths)
                }
                # A verify step of up to ``verify_width`` rows keeps the state after each row.
                rows = build_gdn_state_wrapper(block, rows=True)
                verify = {
                    width: build(
                        f"L{i:02d}.gdn{width}rows", rows, example(width), None, compiler_dtype, dev_consts=consts, ckpt=ckpt, arena=arena
                    )
                    for width in range(1, verify_width + 1)
                }
            if not gdn_tables:
                one = next(iter(built.values()))
                device = one.program.buffer_view(one.input_names[0]).device
                gdn_tables.append(torch.zeros(len(layer_items), 2, dtype=torch.int64, device=device))
            return _GdnLayer({width: built[width] for width in gdn_widths}, gdn_tables[0], len(gdn_programs)), verify

        def add_moe(i, local_i, block):
            """Record a MoE layer's router and E-stacked expert inputs, building its expert shape group's tier the
            first time the shape appears. Returns the split's ``(pre, post)`` wrappers, ``None`` for a GDN block."""
            gate, experts = moe_block_parts(block.mlp)
            expert_fmt = (expert_store or {}).get("fmt")
            trellis = expert_fmt == "exl3"
            pre_w, post_w, expert_w = build_moe_split_wrapper(block, split_gate_up=trellis, float32_residual=residual_float32)
            transposed, interleaved, has_bias = moe_expert_layout(experts)
            # The per-layer expert INPUT tensors, keyed by the expert program's input
            # names. A quantized checkpoint supplies them from the shard stream (fp8 bits
            # + f32 scales + dtype biases — the twin's expert params stay meta); otherwise
            # they come off the twin, de-interleaved here when the layout needs it so the
            # wrapper's chunk-half gate/up split holds.
            einputs = (expert_store or {}).get("layers", {}).get(i)
            if einputs is None:
                einputs = {"w_gate_up": experts.gate_up_proj.detach().to(dtype), "w_down": experts.down_proj.detach().to(dtype)}
                if has_bias:
                    einputs["b_gate_up"] = experts.gate_up_proj_bias.detach().to(dtype)
                    einputs["b_down"] = experts.down_proj_bias.detach().to(dtype)
                if interleaved:
                    for nm in ("w_gate_up", "b_gate_up"):
                        if nm in einputs:
                            einputs[nm] = deinterleave_gate_up(einputs[nm])
            # DeepSeek V4's reference runtime scores its experts in float32; in float16 a near-tie
            # for the last of the top-k flips on rounding alone, and the tokens part ways.
            router_float32 = getattr(text_config, "model_type", None) == "deepseek_v4"
            moe_meta.append(
                {
                    "gate": serving_router(gate, torch.float32 if router_float32 else dtype),
                    "router_float32": router_float32,
                    # A hash router selects experts by TOKEN ID (a frozen tid2eid table); the
                    # learned gate only weights them. Its call needs the step's token ids.
                    "hash": getattr(gate, "tid2eid", None) is not None,
                    "softmax_topk": type(gate).__name__ in _SOFTMAX_TOPK_ROUTERS,
                    "inputs": einputs,
                    # A streamed load holds their shapes alone, and this reads their values (``load_quantized_split``).
                    "read": (expert_store or {}).get("read"),
                    "local_layer": local_i,
                    "layer": i,
                    "num_experts": int(next(iter(einputs.values())).shape[0]),
                    # k routed experts per token — the fixed-slot tier's slot count.
                    "top_k": int(getattr(text_config, "num_experts_per_tok", 0) or 0),
                    "accumulate_float32": bool(getattr(gate, "_emmy_routed_accumulate_float32", False)),
                }
            )
            # ONE expert program serves every MoE layer, so the expert shape and activation
            # must be uniform across layers — verify, don't assume.
            act_fn = getattr(experts, "act_fn", None)
            act_tag = (
                type(act_fn).__name__
                if act_fn is not None
                else f"clamped_swiglu[{getattr(experts, 'alpha', None)},{getattr(experts, 'limit', None)}]"
            )
            # Every per-expert tensor's per-layer shape (plus the codebook ids on the EXL3
            # path) is in the key: the shared program bakes the CODES shape too, and EXL3's
            # mixed allocation lets K vary per layer.
            shape_key = (
                tuple(sorted((n, tuple(t.shape[1:]), str(t.dtype)) for n, t in einputs.items())),
                tuple(sorted(((expert_store or {}).get("codebooks", {}).get(i) or {}).items())),
                act_tag,
                transposed,
                has_bias,
            )
            g = expert_groups.get(shape_key)
            if g is None:
                g = expert_groups[shape_key] = len(expert_tiers)
                expert_tiers.append(_build_expert_group(g, experts, einputs, expert_w, expert_fmt, trellis, has_bias, transposed, i))
            moe_meta[-1]["group"] = g
            return pre_w, post_w

        for local_i, (i, block) in enumerate(layer_items):
            # A hyper-connection layer's token mixer is the engine's, a Gated DeltaNet one included: such a layer
            # takes the seam below, and only a GDN layer Emmy runs whole compiles as one GDN program.
            seam = hyper_connection_seam(block)
            if getattr(block, "linear_attn", None) is not None and seam is None:
                logger.info("[gen_runner] compiling layer %d (rank-local %d/%d, gdn)...", i, local_i + 1, len(layers))
                step, verify = _build_gdn_layer(i, block)
                gdn_programs.append(step)
                gdn_rows.append(verify)
                attn_meta.append(None)
                output_gates.append(False)
                if moe_block_parts(block.mlp) is None:
                    moe_meta.append(None)
                else:
                    add_moe(i, local_i, block)
                continue
            gdn_programs.append(None)
            gdn_rows.append(None)
            # A hosted Gated DeltaNet mixer has no attention dims to declare; ``None`` would mark a layer Emmy
            # runs whole.
            meta = _meta(block.self_attn) if getattr(block, "self_attn", None) is not None else (0, 0, 0, 1.0)
            attn_meta.append(meta)
            attn_width = meta[1] * meta[0]  # this layer's num_heads * head_dim (gemma-4: global ≠ sliding)
            # A hyper-connection layer carries hc_mult residual STREAMS across the seam, flattened to
            # ``[num_tokens, hc_mult * hidden]``, and takes the attention sublayer's own ``[T, hidden]``
            # output back rather than a per-head attention result.
            if seam is not None:
                carrier, attn_width = seam
            logger.info(
                "[gen_runner] compiling layer %d (rank-local %d/%d, pre + post%s)...",
                i,
                local_i + 1,
                len(layers),
                " + decode" if decode_ok else "",
            )
            moe_parts = moe_block_parts(block.mlp) if hasattr(block, "mlp") else None
            if moe_parts is not None:
                pre_w, post_w = add_moe(i, local_i, block)
            else:
                if lora_rank is None:
                    pre_w, post_w = build_attention_split_wrapper(block, float32_residual=residual_float32)
                else:
                    from emmy.serving.lora import build_lora_attention_split_wrapper

                    pre_w, post_w = build_lora_attention_split_wrapper(block)
                moe_meta.append(None)
            # Per-wrapper device-constant caches: the symbolic program and its static
            # decode-bucket twin bind the SAME weights — share one upload, not two.
            pre_consts = _WeightScope()
            post_consts = _WeightScope()
            gated = bool(getattr(pre_w, "emits_gate", False))
            output_gates.append(gated)
            post_names = ["attn_out", "residual", "gate"] if gated else ["attn_out", "residual"]

            if lora_rank is None:

                def pre_args(width, carrier=carrier):
                    return [torch.zeros(width, carrier, dtype=residual_dtype)]

                def post_args(width, attn_width=attn_width, carrier=carrier, gated=gated):
                    return [
                        torch.zeros(width, attn_width, dtype=dtype),
                        torch.zeros(width, carrier, dtype=residual_dtype),
                        *gate_example(gated, width, attn_width),
                    ]

                pre_dynamic, post_dynamic = ["hidden"], post_names
                pre_weight_names = post_weight_names = ()
            else:
                from emmy.serving.lora import POST_INPUTS, POST_PROJECTIONS, PRE_INPUTS, PRE_PROJECTIONS, weight_examples

                examples = weight_examples(block, lora_rank, dtype)

                def pre_args(width, carrier=carrier, examples=examples):
                    return [
                        torch.zeros(width, carrier, dtype=residual_dtype),
                        torch.zeros(width, 1, dtype=dtype),
                        *(tensor for name in PRE_PROJECTIONS for tensor in examples[name]),
                    ]

                def post_args(width, attn_width=attn_width, carrier=carrier, examples=examples):
                    return [
                        torch.zeros(width, attn_width, dtype=dtype),
                        torch.zeros(width, carrier, dtype=residual_dtype),
                        torch.zeros(width, 1, dtype=dtype),
                        *(tensor for name in POST_PROJECTIONS for tensor in examples[name]),
                    ]

                pre_dynamic, post_dynamic = ["hidden", "lora_mask"], ["attn_out", "residual", "lora_mask"]
                pre_weight_names, post_weight_names = PRE_INPUTS[2:], POST_INPUTS[3:]

            with torch.device("cpu"):
                # Narrowest first: the first twin built settles each transposed weight's layout for the layer
                # (``_WeightScope``), and the decode widths are where a weight's layout costs most. A tier that is
                # dropped takes the layouts its builds recorded and its device copies back out of the scope; the
                # folded settlements of its fork-less readers stay, since the prescan fixed them before any build.
                for tier, width, symbolic, built in (
                    ("m1", 1, False, m1_ok),
                    ("decode", decode_bucket, False, decode_ok),
                    ("prefill", prefill_bucket, False, prefill_ok),
                    ("sym", 8, True, not static_only),
                ):
                    if built:
                        settle_fork_less(pre_consts, f"L{i:02d}.pre.{tier}", pre_w, pre_args(width), pre_dynamic if symbolic else None)
                        settle_fork_less(post_consts, f"L{i:02d}.post.{tier}", post_w, post_args(width), post_dynamic if symbolic else None)
                # Static M=1 twins — the gemv-class c=1 decode tier: at one row the contractions
                # demote to the PLANAR coop-reduce forms, which at b64/b128 stream the weights at
                # ~1.68 TB/s (>= cuBLAS gemv) where the bucket-32 twins' computed-A forms run
                # ~1.5. Routed at T == 1 only; T in [2, bucket] keeps the bucket twins. Same
                # failure contract: any layer's compile failure disables the tier.
                if m1_ok:
                    kept = [(scope, dict(scope.layouts), dict(scope.arrays)) for scope in (pre_consts, post_consts)]
                    try:
                        pre_m1.append(
                            build(
                                f"L{i:02d}.pre.m1",
                                pre_w,
                                pre_args(1),
                                None,
                                compiler_dtype,
                                dev_consts=pre_consts,
                                ckpt=ckpt,
                                arena=arena,
                                weight_inputs=pre_weight_names,
                            )
                        )
                        post_m1.append(
                            build(
                                f"L{i:02d}.post.m1",
                                post_w,
                                post_args(1),
                                None,
                                compiler_dtype,
                                dev_consts=post_consts,
                                ckpt=ckpt,
                                arena=arena,
                                weight_inputs=post_weight_names,
                            )
                        )
                    except LayoutConflict:
                        raise
                    except Exception as ex:  # noqa: BLE001 — any lowering/compile failure → disable the tier
                        for scope, layouts, arrays in kept:  # the dropped tier's layouts and device copies go
                            scope.layouts, scope.arrays = layouts, arrays
                        logger.warning("[gen_runner] M=1 twin compile failed at layer %d (%s); T=1 decode rides the bucket twins", i, ex)
                        m1_ok = False
                # Static M=decode_bucket twins — fast at decode (small M). If a layer's static
                # compile fails (e.g. a demoted-matmul lowering gap at this bucket), drop the
                # decode path entirely and fall back to the symbolic programs (slow but correct).
                if decode_ok:
                    kept = [(scope, dict(scope.layouts), dict(scope.arrays)) for scope in (pre_consts, post_consts)]
                    try:
                        pre_decode.append(
                            build(
                                f"L{i:02d}.pre.decode",
                                pre_w,
                                pre_args(decode_bucket),
                                None,
                                compiler_dtype,
                                dev_consts=pre_consts,
                                ckpt=ckpt,
                                arena=arena,
                                weight_inputs=pre_weight_names,
                            )
                        )
                        post_decode.append(
                            build(
                                f"L{i:02d}.post.decode",
                                post_w,
                                post_args(decode_bucket),
                                None,
                                compiler_dtype,
                                dev_consts=post_consts,
                                ckpt=ckpt,
                                arena=arena,
                                weight_inputs=post_weight_names,
                            )
                        )
                    except LayoutConflict:
                        raise
                    except Exception as ex:  # noqa: BLE001 — any lowering/compile failure → disable the bucket
                        for scope, layouts, arrays in kept:  # the dropped tier's layouts and device copies go
                            scope.layouts, scope.arrays = layouts, arrays
                        if static_only:
                            raise RuntimeError(
                                f"layer {i} static decode compile failed while bucket {decode_bucket} "
                                f"covers configured capacity {max_tokens}; no symbolic fallback was allocated"
                            ) from ex
                        logger.warning("[gen_runner] decode-bucket compile failed at layer %d (%s); decode falls back to symbolic", i, ex)
                        decode_ok = False
                # Static M=prefill_bucket chunk twins — exact grids on the hot chunked-prefill
                # width (the symbolic masked-tile programs at off-hint T are the residual
                # prefill cost). Same failure contract as the decode twins.
                if prefill_ok:
                    kept = [(scope, dict(scope.layouts), dict(scope.arrays)) for scope in (pre_consts, post_consts)]
                    try:
                        pre_prefill.append(
                            build(
                                f"L{i:02d}.pre.prefill",
                                pre_w,
                                pre_args(prefill_bucket),
                                None,
                                compiler_dtype,
                                dev_consts=pre_consts,
                                ckpt=ckpt,
                                arena=arena,
                                weight_inputs=pre_weight_names,
                            )
                        )
                        post_prefill.append(
                            build(
                                f"L{i:02d}.post.prefill",
                                post_w,
                                post_args(prefill_bucket),
                                None,
                                compiler_dtype,
                                dev_consts=post_consts,
                                ckpt=ckpt,
                                arena=arena,
                                weight_inputs=post_weight_names,
                            )
                        )
                    except LayoutConflict:
                        raise
                    except Exception as ex:  # noqa: BLE001 — any lowering/compile failure → disable the twin
                        for scope, layouts, arrays in kept:  # the dropped tier's layouts and device copies go
                            scope.layouts, scope.arrays = layouts, arrays
                        logger.warning("[gen_runner] prefill-bucket compile failed at layer %d (%s); prefill falls back to symbolic", i, ex)
                        prefill_ok = False
                if not static_only:
                    pre_programs.append(
                        build(
                            f"L{i:02d}.pre.sym",
                            pre_w,
                            pre_args(8),
                            pre_dynamic,
                            compiler_dtype,
                            dev_consts=pre_consts,
                            ckpt=ckpt,
                            arena=arena,
                            capacity=max_tokens,
                            weight_inputs=pre_weight_names,
                        )
                    )
                    post_programs.append(
                        build(
                            f"L{i:02d}.post.sym",
                            post_w,
                            post_args(8),
                            post_dynamic,
                            compiler_dtype,
                            dev_consts=post_consts,
                            ckpt=ckpt,
                            arena=arena,
                            capacity=max_tokens,
                            weight_inputs=post_weight_names,
                        )
                    )

        # post→pre buffer CHAINING (M=1, symbolic and chunk twins; the decode twins alternate two
        # buffers instead, below): rewire every post twin's OUTPUT array onto the
        # pre twins' shared hidden-INPUT backing (one arena backing per role:name across layers).
        # The next layer's pre "upload" then sees its own buffer as the source and self-copy-skips
        # (``upload_prefix_device``) — one D2D seam copy per layer per step drops out of the
        # captured decode graph. Safe because within a step post[l] writes the backing only AFTER
        # its residual upload copied the previous hidden out of it (the residual copy is the
        # protective copy and stays), and the decode/symbolic paths never interleave within one
        # step (the runner routes on T). Rewiring happens before any run or capture, so both the
        # per-program graphs and vLLM's outer whole-step capture bake the chained pointers.
        # MoE post programs are EXCLUDED from every chaining block below (the two-output guard):
        # their layer output is a fresh torch tensor (h + expert combine), so a rewire buys no
        # skip — and h must survive the torch interlude, not sit on the next pre's input backing.
        def chain(pre_handles, post_handles):
            """Point every one-output post twin's output at the pre twins' shared input memory."""
            pre_in = pre_handles[0].input_names[0]
            shared_in = pre_handles[0].program.buffer_view(pre_in)
            for prog in post_handles:
                if len(prog.output_names) != 1:
                    continue
                out_name = prog.output_names[0]
                cur = prog.program.buffer_view(out_name)
                if cur.shape == shared_in.shape and cur.dtype == shared_in.dtype:
                    prog.program.alias_buffer(out_name, shared_in)

        if m1_ok and pre_m1 and post_m1:
            # Same chaining for the M=1 twins. Their pre input is a [1, H] view into the SAME
            # role:name arena backing the other pre tiers use, so the post outputs rewire onto a
            # [1, H] view over that backing's memory (the pointer is what the upload self-copy
            # skip keys on).
            chain(pre_m1, post_m1)
        # A2: the same chaining for the SYMBOLIC programs (capacity-view buffers — device path
        # only, `max_tokens` set; the oracle's host `rebind` re-takes arena views per call and
        # neither needs nor keeps the rewire) and for the static prefill-chunk twins. The skip
        # fires on pointer equality, so it pays exactly where the caller receives a VIEW of the
        # post output — i.e. under an outer capture (the A1 no-clone branch): the per-layer seam
        # copy node drops from captured over-bucket sym decode graphs. On EAGER steps the
        # protective output clone breaks pointer equality and the upload still copies — the
        # chunk-twin chaining is groundwork that activates when chunk steps get whole-step
        # captured (the recorded future work), not an eager win today. Rider steps stay safe
        # under the cross-tier aliasing (all tiers' views share one backing base): they are
        # eager by construction (prefill is never captured), and `run_device`'s uncaptured path
        # CLONES the chunk-twin head before the decode-twin tail overwrites the shared rows.
        if max_tokens is not None and pre_programs and post_programs:
            chain(pre_programs, post_programs)
        if prefill_ok and pre_prefill and post_prefill:
            chain(pre_prefill, post_prefill)

        embed_weight = None
        # Gemma scales embeddings by sqrt(hidden) (a ``Gemma3TextScaledWordEmbedding`` carries it as
        # an ``embed_scale`` buffer); a plain ``nn.Embedding`` has none (scale 1). Fold it into the
        # gather table so ``embed`` / ``embed_device`` both apply it with zero per-step cost.
        embed_scale = 1.0
        if include_embed:
            from emmy.compiler.dtype import encode_bf16

            twin_table = trunk.embed_tokens.weight.detach().cpu()
            embed_scale = float(getattr(trunk.embed_tokens, "embed_scale", 1.0))
            if embed_scale == 1.0 and twin_table.dtype == dtype:
                # Nothing to fold: the table is the twin's own storage, so the host holds it once.
                embed_weight = twin_table.view(torch.int16).numpy().view(np.uint16) if dtype == torch.bfloat16 else twin_table.numpy()
            elif compiler_dtype.name == "bf16":
                embed_weight = encode_bf16(twin_table.to(torch.float32).numpy() * np.float32(embed_scale))
            else:
                embed_weight = twin_table.to(torch.float32).numpy().astype(np_dtype, copy=False)
                if embed_scale != 1.0:
                    embed_weight = embed_weight * np_dtype.type(embed_scale)
        attn_layers = gdn_programs.count(None)
        use_decode = decode_ok and len(pre_decode) == attn_layers
        use_m1 = m1_ok and len(pre_m1) == attn_layers and len(post_m1) == attn_layers
        use_prefill = prefill_ok and len(pre_prefill) == attn_layers

        def per_layer(tier):
            """Index a complete pre/post tier by layer: a GDN layer has no such program and holds ``None``."""
            programs = iter(tier)
            return [next(programs) if gdn is None else None for gdn in gdn_programs]

        # The decode-tier hidden rows alternate between two buffers: layer j reads its input from buffer j % 2 and
        # writes its output into the other one. Each layer's input buffer is then the previous layer's output, so a
        # step whose programs hand back their buffer views (one request under vLLM's decode capture) uploads
        # nothing between layers, and a post twin's residual is its pre twin's input, left intact because the post
        # writes elsewhere. A GDN layer joins through its width-1 program, an attention layer through its decode
        # twins, whose gate input is also its pre twin's gate output. A step that hands back copies, or runs
        # several requests through one GDN layer, still uploads, into the same buffers. The buffers belong to these
        # programs alone: the other tiers' pre twins share an arena backing that a mixed step's GDN calls would
        # otherwise overwrite.
        decode_pre, decode_post = (per_layer(pre_decode), per_layer(post_decode)) if use_decode else ((None,) * len(gdn_programs),) * 2
        lends = []  # (program, buffer name, which of the two buffers)
        for j, (gdn, pre, post) in enumerate(zip(gdn_programs, decode_pre, decode_post, strict=True)):
            src, dst = j % 2, (j + 1) % 2
            if gdn is not None:
                one = gdn.programs[1]
                lends.append((one, one.input_names[0], src))
                if len(one.output_names) == 3:  # one row output; a MoE layer's two meet the expert combine first
                    lends.append((one, one.output_names[0], dst))
            elif pre is not None:
                lends += [(pre, pre.input_names[0], src), (post, post.input_names[1], src)]
                if len(post.output_names) == 1:
                    lends.append((post, post.output_names[0], dst))
                if output_gates[j]:
                    post.program.alias_buffer(post.input_names[2], pre.program.buffer_view(pre.output_names[3]))
        # A hyper-connection model's layer output is placed into the next layer's pre input (``seam_input``) after its
        # post ran, so in the wider tiers the pre input is the post's residual too. The post writes elsewhere.
        wide_tiers = {}
        if carrier != hidden and max_tokens is not None:
            if not static_only:
                wide_tiers["sym"] = per_layer(pre_programs), per_layer(post_programs)
            if use_prefill:
                wide_tiers["chunk"] = per_layer(pre_prefill), per_layer(post_prefill)
        if lends:
            views = [program.program.buffer_view(name) for program, name, _ in lends]
            hidden_rows = [torch.empty(max(v.numel() for v in views), dtype=views[0].dtype, device=views[0].device) for _ in range(2)]
            for (program, name, k), view in zip(lends, views, strict=True):
                if view.dtype == hidden_rows[k].dtype:
                    program.program.alias_buffer(name, hidden_rows[k][: view.numel()])
        for pres, posts in wide_tiers.values():
            for pre, post in zip(pres, posts, strict=True):
                if pre is not None:
                    post.program.alias_buffer(post.input_names[1], pre.program.buffer_view(pre.input_names[0]))
        # Each tier's first pre and post input at its whole capacity, for ``seam_input`` to hand out: the symbolic
        # programs' own views shrink to the width last run.
        seam_inputs = {
            (tier, site, j): program.program.buffer_view(program.input_names[0]).flatten()
            for tier, sites in ({"decode": (decode_pre, decode_post), **wide_tiers} if carrier != hidden else {}).items()
            for site, programs in zip(("pre", "post"), sites, strict=True)
            for j, program in enumerate(programs)
            if program is not None
        }

        if plan_cache.hits or plan_cache.misses:
            logger.info(
                "[gen_runner] structural plan cache: %d hit(s), %d miss(es), %d template(s)",
                plan_cache.hits,
                plan_cache.misses,
                len(plan_cache),
            )
        # Best-effort save after any program compiled: only the program sets that survived
        # (a mid-run twin failure leaves partial lists — those must not be recorded).
        keep = {
            name: p
            for name, p in plans.items()
            if (".decode" not in name or use_decode) and (".prefill" not in name or use_prefill) and (".m1" not in name or use_m1)
        }
        if pack_at is not None and any(stored(name) is None for name in keep):
            if any(w.load_ops is None for p in keep.values() for w in p.weights.values()):
                logger.warning("[gen_runner] not writing pack: a weight load-op chain is outside the pack vocabulary")
            else:
                try:
                    from emmy.compiler.backend.pack import save_pack

                    save_pack(pack_at, keep, key=pack_key, reads={name: reads[name] for name in keep})
                except Exception:  # noqa: BLE001 — the pack is an optimization, never a boot blocker
                    logger.warning("[gen_runner] pack write failed at %s", pack_at, exc_info=True)
        runner = cls(
            embed_weight=embed_weight,
            # Qwen4Exp has no final norm: its last gated residual collapses the streams into the head's input.
            norm=(getattr(trunk, "hyper_connection_mixer", None) or trunk.norm) if include_norm else None,
            hc_head=getattr(trunk, "hc_head", None) if include_norm else None,
            hidden_size=hidden,
            layer_ids=[i for i, _block in layer_items],
            output_gates=output_gates,
            pre=pre_programs if static_only else per_layer(pre_programs),
            post=post_programs if static_only else per_layer(post_programs),
            attn_meta=attn_meta,
            np_dtype=np_dtype,
            pre_decode=per_layer(pre_decode) if use_decode else None,
            post_decode=per_layer(post_decode) if use_decode else None,
            pre_m1=per_layer(pre_m1) if use_m1 else None,
            post_m1=per_layer(post_m1) if use_m1 else None,
            decode_bucket=decode_bucket,
            prefill_capacity=max_tokens,
            pre_prefill=per_layer(pre_prefill) if use_prefill else None,
            post_prefill=per_layer(post_prefill) if use_prefill else None,
            prefill_bucket=prefill_bucket,
            gdn=gdn_programs,
            gdn_rows=gdn_rows,
            moe=moe_meta if any(m is not None for m in moe_meta) else None,
            expert_tiers=expert_tiers or None,
            residual_float32=residual_float32,
            activation_dtype=dtype,
        )
        runner._embed_scale = embed_scale  # raw-table scale for adopt_embed_table (host table keeps it folded)
        # The seam's residual width. It is the hidden size for a classic layer and the flattened
        # hyper-connection stream stack (hc_mult * hidden) for DeepSeek V4; the plugin sizes its
        # pipeline transport on it, so it must not be re-derived from the config there.
        runner._carrier_size = carrier
        runner._hc_mult = carrier // hidden
        runner._seam_inputs = seam_inputs
        runner._expert_slices = expert_slices
        runner._lora_rank = lora_rank
        del embed_weight  # the runner holds the table; ``_ensure_device`` may move it off the host
        if runner.has_device_decode or (max_tokens is not None and runner._moe is not None):
            # EAGER, not lazy: vLLM sizes its KV cache from a profiling pass that runs
            # after model construction — anything allocated later (the embed table is
            # ~1.9 GiB for gemma-4-12B) lands on memory the KV cache already claimed
            # and OOMs at high --gpu-memory-utilization, only at the first
            # small-batch decode (T <= bucket). Allocating here puts the device
            # residents inside the profiled footprint.
            runner._ensure_device()
        # Boot roofline audit over the STATIC twins (symbolic programs sit at capacity shape at
        # boot — wrong width to time). One layer per attention class: homogeneous models audit
        # layer 0 only; gemma-4 adds its first global layer (different head_dim → different
        # programs). Advisory, but a program that does not finish one run stops the boot, naming it.
        from emmy.serving.roofline import audit_boot_programs

        audit_layers = [0]
        hetero = next((i for i in range(1, len(attn_meta)) if attn_meta[i] != attn_meta[0]), None)
        if hetero is not None:
            audit_layers.append(hetero)
        named = [
            (f"L{runner.global_layer_id(li)}.{role}.{tag}", plist[li], m)
            for li in audit_layers
            for tag, role, plist, m in (
                (f"decode.m{decode_bucket}", "pre", runner._pre_decode, decode_bucket),
                (f"decode.m{decode_bucket}", "post", runner._post_decode, decode_bucket),
                ("decode.m1", "pre", runner._pre_m1, 1),
                ("decode.m1", "post", runner._post_m1, 1),
                (f"chunk.m{prefill_bucket}", "pre", runner._pre_prefill, prefill_bucket),
                (f"chunk.m{prefill_bucket}", "post", runner._post_prefill, prefill_bucket),
            )
            if plist is not None and plist[li] is not None
        ]
        named += [
            (f"moe.expert.{'' if g == 0 else f'g{g}.'}{tag}", tiers[key], m)
            for g, tiers in enumerate(expert_tiers)
            for key, tag, m in (("bucket", f"bucket.m{decode_bucket}", decode_bucket), ("one", "one.m1", 1), ("m256", "m256", 256))
            if tiers[key] is not None
        ]
        measured = audit_boot_programs(named, dtype_bytes=np_dtype.itemsize)
        # The M=1 tier is an OPTIMIZATION: the bucket twins already cover T=1 by padding up, and
        # this tier exists only because the contractions demote to faster planar forms at one row.
        # When its programs do not measure faster, keeping it is strictly worse. On 2026-09-12 it
        # was 485x worse — a DeepSeek-V4 V100 boot elected an M=1 pre program at 29.7 s per forward
        # and every request died on the engine's RPC deadline, with the roofline audit blind to it
        # because that program's floor was too small to form a ratio. The audit already timed both
        # tiers under the GPU lock, so this reads its numbers rather than measuring again.
        if runner._pre_m1 is not None:
            m1_us = sum(us for label, us in measured.items() if label.endswith(".decode.m1"))
            bucket_us = sum(us for label, us in measured.items() if label.endswith(f".decode.m{decode_bucket}"))
            if m1_us and bucket_us and m1_us >= bucket_us:
                logger.warning(
                    "[gen_runner] the static M=1 decode twins measure %.3f ms against %.3f ms for the bucket-%d "
                    "twins they replace — dropping the M=1 tier; T=1 decode rides the bucket twins. Tune the M=1 "
                    "twins (`emmy tune`; see emmy/serving/ARCHITECTURE.md → 'Tuning what serving actually runs').",
                    m1_us / 1e3,
                    bucket_us / 1e3,
                    decode_bucket,
                )
                runner._pre_m1 = runner._post_m1 = None
        return runner

    def embed(self, input_ids):
        """``input_ids``: list/1-D of ints → ``[T, H]`` numpy in the runner dtype, from the host table, or from the
        device's when the device holds the only copy, its embed scale applied as :meth:`embed_device` does."""
        import numpy as np
        import torch

        ids = np.asarray(input_ids, dtype=np.int64)
        if self._embed_weight is not None:
            rows = self._embed_weight[ids]
        elif (table := getattr(self, "_embed_weight_dev", None)) is not None:
            rows = table[torch.from_numpy(ids).to(table.device)]
            if (scale := getattr(self, "_embed_dev_scale", 1.0)) != 1.0:
                rows = (rows.float() * scale).to(table.dtype)
            rows = rows.cpu()
            rows = rows.view(torch.int16).numpy().view(np.uint16) if rows.dtype == torch.bfloat16 else rows.numpy()
        else:
            raise RuntimeError("this pipeline stage does not own the token embedding")
        return rows.astype(np.float32) if self._residual_float32 else rows

    def forward_layer_pre(self, layer, hidden, positions=None):
        """``hidden[T, H]`` numpy → un-rotated ``(q[T,Hq·D], k[T,Hkv·D], v[T,Hkv·D])``, plus the
        attention output ``gate[T,Hq·D]`` as a fourth tensor on a layer whose ``post`` takes one
        (see :meth:`forward_layer_post`).
        ``positions`` is unused under A2 (RoPE applied downstream); kept for signature parity.
        Uses the static decode-bucket program when ``T <= decode_bucket`` (pad → run → slice)."""
        del positions
        h = self._host_input(hidden, residual=True)
        t = h.shape[0]
        if self._pre_decode is not None and t <= self._decode_bucket:
            return tuple(out[:t] for out in self._pre_decode[layer].run([_pad_rows(h, self._decode_bucket)]))
        if not self._pre:
            raise RuntimeError(f"token width {t} exceeds static-only capacity {self.prefill_capacity}")
        return tuple(self._pre[layer].run([h]))

    def forward_layer_post(self, layer, attn_out, residual, gate=None):
        """``(attn_out[T,Hq·D], residual[T,H])`` numpy → ``layer_out[T, H]`` numpy. Decode-bucketed
        like ``forward_layer_pre``. ``gate`` is the fourth tensor ``forward_layer_pre`` returned, on
        the layers that return one; ``post`` multiplies the attention output by its sigmoid."""
        if self._moe is not None and self._moe[layer] is not None:
            raise NotImplementedError(
                "MoE layers run device-resident only — the routed expert dispatch has no host numpy path; "
                "serve within the compiled programs' token capacity"
            )
        a = self._host_input(attn_out)
        r = self._host_input(residual, residual=True)
        ins = [a, r] if gate is None else [a, r, self._host_input(gate)]
        t = a.shape[0]
        if self._post_decode is not None and t <= self._decode_bucket:
            out = self._post_decode[layer].run([_pad_rows(x, self._decode_bucket) for x in ins])[0]
            return out[:t]
        if not self._post:
            raise RuntimeError(f"token width {t} exceeds static-only capacity {self.prefill_capacity}")
        return self._post[layer].run(ins)[0]

    def _host_input(self, values, *, residual=False):
        import numpy as np
        import torch

        assert isinstance(values, np.ndarray)
        if residual and self._residual_float32:
            return values.astype(np.float32, copy=False)
        if self._activation_dtype == torch.bfloat16:
            from emmy.compiler.dtype import encode_bf16

            return values if values.dtype == np.uint16 else encode_bf16(values)
        return values.astype(self._np_dtype, copy=False)

    def final_norm(self, hidden):
        """Apply the model's final norm (held as a torch module) to ``hidden[T, H]`` numpy."""
        import numpy as np
        import torch

        if self._norm is None:
            raise RuntimeError("this pipeline stage does not own the final norm")
        with torch.no_grad():
            if self._activation_dtype == torch.bfloat16:
                from emmy.compiler.dtype import decode_bf16, encode_bf16

                assert isinstance(hidden, np.ndarray) and hidden.dtype == np.uint16
                out = self._norm(torch.from_numpy(decode_bf16(hidden)).to(torch.bfloat16))
                return encode_bf16(out.float().numpy())
            out = self._norm(torch.from_numpy(np.ascontiguousarray(hidden)))
            if self._residual_float32:
                out = out.to(self._activation_dtype)
        return out.numpy()

    # --- Device-resident decode path (Phase A) ---
    # Used by the vLLM plugin for the decode hot path (T <= decode_bucket); the numpy methods
    # above stay for prefill / the standalone ``emmy generate`` oracle.

    def _ensure_device(self):
        """Build CUDA copies of the embed table (or page it, ``EMMY_GEN_EMBED_GPU``) + final norm
        (idempotent). Called EAGERLY by ``from_model`` when the device-decode path exists — vLLM's
        KV-cache sizing profiles the model right after construction, so these residents must be
        allocated before it, never at the first decode (see ``from_model``). A **deep copy** of the
        norm — `.to()` is in-place, and the host `final_norm` (oracle / prefill) still feeds it CPU
        tensors, so the shared module must stay on CPU."""
        if getattr(self, "_dev_ready", False):
            return
        import copy

        import numpy as np
        import torch

        from emmy import config as emmy_config

        if self._embed_weight is not None and getattr(self, "_embed_weight_dev", None) is None:
            host = np.ascontiguousarray(self._embed_weight)
            table = torch.from_numpy(host)
            if self._activation_dtype == torch.bfloat16:
                table = table.view(torch.bfloat16)
            paging = emmy_config.gen_embed_slots(-(-table.shape[0] // EMBED_PAGE_ROWS))
            if paging is None:
                # The device holds the table: the host keeps no copy, and ``embed`` gathers on the device.
                self._embed_weight_dev, self._embed_weight = table.cuda(), None
            else:
                # As wide as a step: the plugin refuses a scheduler budget past prefill capacity plus the decode bucket.
                # The gather may list every page, so every page of the budget is a slot and the home is the whole table.
                self._embed_pages = _PagedTable(table, paging[0], max(1, self.prefill_capacity + self._decode_bucket))
                # The host gather (the oracle, the prefill fallback) reads the pinned home: the host holds one copy.
                self._embed_weight = self._embed_pages.pinned[: host.nbytes].numpy().view(host.dtype).reshape(host.shape)
                self._embed_weight_dev = self._embed_pages.view
            del host, table  # the table's old host copy goes before the experts take the host
        if self._norm is not None:
            self._norm_dev = copy.deepcopy(self._norm).to("cuda")
        if self._hc_head is not None and not getattr(self, "_hc_head_on_device", False):
            self._hc_head = copy.deepcopy(self._hc_head).to("cuda")
            self._hc_head_on_device = True
        if self._moe is not None:
            # The routers and the 3-D expert weight tensors move to CUDA HERE — eagerly, inside
            # vLLM's profiled footprint (same contract as the embed table above). The expert
            # tensors ARE the model's dominant weights. Each expert's slice addresses are read ONCE
            # here and reused by every expert run.
            from emmy.compiler.backend.gpu_lock import gpu_lock

            with gpu_lock():
                # Program construction churns the allocator. Release its FREE blocks before the
                # dominant expert-store transfer: vLLM cannot reclaim them until
                # ``load_weights`` returns, and on a 32-GiB card that ordering alone can make
                # the final layer's codes fail despite enough live-memory headroom.
                before = torch.cuda.mem_get_info()[0]
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
                logger.info(
                    "[gen_runner] pre-expert allocator reclaim: %.3f GiB released; %.3f of %.3f GiB free",
                    (free - before) / 2**30,
                    free / 2**30,
                    total / 2**30,
                )
                orders = None
                if path := emmy_config.gen_experts_order():
                    import json

                    with open(path) as f:
                        orders = json.load(f)["layers"]
                for m in self._moe:
                    if m is None:
                        continue
                    m["gate"] = m["gate"].to("cuda")
                    num_e = m["num_experts"]
                    sizes = m["bytes"] = {n: t[0].numel() * t.element_size() for n, t in m["inputs"].items()}
                    paging = emmy_config.gen_expert_slots(num_e, m["top_k"])
                    # Paged: the first ``resident`` experts on the device for good, the rest in pinned, mapped host
                    # memory, and ``slots`` device slots the paging program moves those into (bound below); the
                    # routed path reads each expert at its home, a host one in place over the link. In place: the
                    # store the loader built shares this dict, so replacing an entry drops the loaded tensor as it
                    # lands, and the host holds the pinned pages plus one tensor, never two copies of every expert.
                    # A streamed load read the layer's shapes alone: its values are read now, one layer at a time.
                    if (read := m.pop("read", None)) is not None:
                        m["inputs"] = read(layer_range=(m["layer"], m["layer"] + 1))[1]["layers"][m["layer"]]
                    # Under an expert order the layer stores its experts in it, so the resident ones are the order's
                    # first, and both combines map the router's picks to their stored places (``position``).
                    order = None
                    if paging is not None and orders is not None:
                        order = _expert_order(orders, m["layer"], num_e)
                        m["position"] = torch.argsort(order).cuda()
                    m["inputs"] = _place_experts(m["inputs"], paging, order)
                    if paging is not None:
                        resident = paging[1]
                        m["addrs"] = {
                            n: [on_device.data_ptr() + e * sizes[n] for e in range(resident)]
                            + [view.data_ptr() + e * sizes[n] for e in range(num_e - resident)]
                            for n, (on_device, _, view) in m["inputs"].items()
                        }
                        m["paging"] = paging
                    else:
                        m["addrs"] = {n: [t.data_ptr() + e * sizes[n] for e in range(num_e)] for n, t in m["inputs"].items()}
                    # Each expert's slice of every E-leading tensor as (input, address, bytes): the routed path's
                    # pointer swaps.
                    m["slices"] = [[(n, m["addrs"][n][e], sizes[n]) for n in m["inputs"]] for e in range(num_e)]
                if self._routing_histogram_interval:
                    width = max(m["num_experts"] for m in self._moe if m is not None)
                    self._routing_histogram_counts = torch.zeros(2, len(self._moe), width, dtype=torch.int64, device="cuda")
                if self._slots_ok:
                    # One fixed-slot program INSTANCE per layer over its group's plan, its E-stacked inputs bound to
                    # the layer's experts: the device tensors, or — paged — the pager's tables (the page table the
                    # kernels read through and the tables the paging program keeps; ``emmy_runtime.Pager``). The
                    # [k] int64 selector the router writes per row and the [k, H] partials the program lands in are
                    # shared by every layer: one layer runs at a time. Bound here ONCE, so per-layer cached graphs
                    # and vLLM's whole-step capture bake fixed pointers.
                    from emmy import emmy_runtime
                    from emmy.compiler.backend.cuda.device import device

                    k = next(t["slots"] for t in self._expert_tiers)["examples"][1].shape[0]
                    h = self._hidden_size
                    self._slot_sel = torch.zeros(k, dtype=torch.int64, device="cuda")
                    act_dtype = self._activation_dtype
                    slot_precision = {m["accumulate_float32"] for m in self._moe if m is not None}
                    if len(slot_precision) != 1:
                        raise RuntimeError("fixed-slot expert groups must agree on their output precision")
                    partial_dtype = torch.float32 if slot_precision.pop() else act_dtype
                    self._slot_partials = torch.empty(k, h, dtype=partial_dtype, device="cuda")
                    # Several rows at once, at the slot widths every group has a program for: one selector and
                    # partials pair of the widest, shared by every layer as the one-row pair is, and a narrower
                    # program works on its leading rows.
                    shared = [(1, self._slot_sel, self._slot_partials)]
                    widths = set.intersection(*(set(t["slot_rows"]) for t in self._expert_tiers))
                    # The scores of a program that weights its own picks: one buffer of the widest, as the selector.
                    self._slot_scores = torch.zeros(max(widths, default=1), k, dtype=act_dtype, device="cuda")
                    if widths:
                        self._slot_rows_sel = torch.zeros(max(widths), k, dtype=torch.int64, device="cuda")
                        self._slot_rows_partials = torch.empty(max(widths), k, h, dtype=partial_dtype, device="cuda")
                        shared += [(rows, self._slot_rows_sel[:rows], self._slot_rows_partials[:rows]) for rows in sorted(widths)]
                    for layer, m in enumerate(self._moe):
                        if m is None:
                            continue
                        m["slot_rows"] = {}
                        for rows, sel, partials in shared:
                            tiers = self._expert_tiers[m["group"]]
                            slots = tiers["slots"] if rows == 1 else tiers["slot_rows"][rows]
                            # A plan from a serving pack keeps the slots it was compiled with.
                            if {spec[2] for spec in slots["plan"].paged.values()} != ({m["paging"][0]} if "paging" in m else set()):
                                raise RuntimeError("the fixed-slot program was compiled for another expert budget than the device holds")
                            # Unpaged, the instance is built over the layer's own expert tensors: lent at build, they take
                            # no arena backing, which would otherwise hold a dead copy of one layer's experts.
                            prog, _ = _compile_split(
                                slots["wrapper"],
                                slots["examples"],
                                None,
                                slots["dtype"],
                                plan=slots["plan"],
                                aux_examples=slots["aux_examples"] if "paging" in m else {**(slots["aux_examples"] or {}), **m["inputs"]},
                                weight_inputs=slots["weight_inputs"],
                                arena=slots["arena"],
                            )
                            p = prog.program
                            p.alias_buffer("sel", sel)
                            if "scores" not in prog.input_names:
                                p.alias_buffer(prog.output_names[0], partials)
                            else:
                                p.alias_buffer("scores", self._slot_scores[:rows])
                                if self._post_decode is not None and len((post := self._post_decode[layer]).output_names) == 4:
                                    # The routed input and the shared expert's output are the post twin's own buffers:
                                    # under a step's capture the program reads them where the twin wrote them.
                                    for name, out in (("x", post.output_names[1]), ("shared", post.output_names[3])):
                                        p.alias_buffer(name, post.program.buffer_view(out)[:rows])
                            if "paging" in m:
                                pager = emmy_runtime.Pager()
                                for name, (on_device, raw, _) in m["inputs"].items():
                                    homes = (on_device.data_ptr(), raw.data_ptr())
                                    pager.declare(device(), name, homes, (m["num_experts"], m["bytes"][name], *m["paging"]))
                                    pager.bind(p.executor, name)
                                m["pager"] = pager
                            if rows == 1:
                                m["slots"] = prog
                            else:
                                m["slot_rows"][rows] = prog
                    torch.cuda.empty_cache()
                # One instance of each grouped prefill program per layer over its own experts, as the fixed-slot ones;
                # each launch is lent its rows, output and selector (:meth:`_launch_experts`), so the instances share
                # one arena: the decoded weights of a launch's experts.
                for m in self._moe:
                    if m is None:
                        continue
                    m["blocks"] = {}
                    for rows, grouped in self._expert_tiers[m["group"]]["group"].items():
                        prog, _ = _compile_split(
                            grouped["wrapper"],
                            grouped["examples"],
                            None,
                            grouped["dtype"],
                            plan=grouped["plan"],
                            aux_examples={**(grouped["aux_examples"] or {}), **m["inputs"]},
                            weight_inputs=grouped["weight_inputs"],
                            arena=grouped["arena"],
                        )
                        if any("_desc" in a for launch in prog.program.plan.launches for a in launch.arg_names):
                            raise RuntimeError(
                                "the grouped prefill expert program stages an operand through a descriptor; it cannot be lent its rows"
                            )
                        m["blocks"][rows] = prog
                torch.cuda.empty_cache()
        self._dev_ready = True

    def adopt_embed_table(self, weight, *, scale=1.0):
        """Share an already-resident device copy of the RAW (unscaled) embed table — gemma ties
        ``lm_head.weight`` to ``embed_tokens.weight``, so a server that holds the head can hand
        it here and the runner skips its own ~2 GiB upload (the KV-cache budget gets it back).
        ``weight``: torch CUDA ``[vocab, H]`` in the trunk dtype; ``scale``: the model's
        ``embed_scale`` (sqrt(H) for gemma), applied at gather time since the SHARED table must
        stay raw — the head reads it unscaled (a folded scale would retemper every logit)."""
        self._embed_weight_dev = weight
        self._embed_dev_scale = float(scale)

    def embed_device(self, input_ids):
        """``input_ids``: 1-D int torch CUDA tensor → ``[T, H]`` CUDA tensor (on-device gather).
        An adopted (raw, shared) table applies the embed scale here — in fp32, matching the
        host table's fold-at-fp32-then-cast numerics."""
        if self._embed_weight is None and getattr(self, "_embed_weight_dev", None) is None:
            raise RuntimeError("this pipeline stage does not own the token embedding")
        self._ensure_device()
        pages = getattr(self, "_embed_pages", None)
        rows = self._embed_weight_dev[input_ids.long()] if pages is None else pages.gather.run_device_sym([input_ids.long()])[0]
        scale = getattr(self, "_embed_dev_scale", 1.0)
        if scale != 1.0:
            rows = rows.float() * scale
            if not self._residual_float32:
                rows = rows.to(self._embed_weight_dev.dtype)
        elif self._residual_float32:
            rows = rows.float()
        return self._broadcast_streams(rows)

    def _rider_dest(self, name, rows, cols, ref, *, dtype=None):
        """A3: the shared joint destination for a rider step's combined result — one persistent
        tensor per ``(name, cols, dtype)`` sized ``[prefill_bucket + rider_width, cols]``, sliced to the
        step's rows. Shared across layers: q/k/v are consumed within their layer (RoPE + paged
        attention + KV-cache write), and the hidden dest's residual read happens at the NEXT
        post's upload, before that post's rider halves overwrite the dest. Cached per column
        width because gemma-4's global layers are wider than its sliding ones."""
        import torch  # noqa: PLC0415

        dests = getattr(self, "_rider_dests", None)
        if dests is None:
            dests = self._rider_dests = {}
        cap = self._prefill_bucket + self.rider_width
        dtype = ref.dtype if dtype is None else dtype
        d = dests.get((name, cols, dtype))
        if d is None:
            # ``ref.is_cuda`` first: only a CUDA destination can be captured, and the capture
            # probe is unavailable on a CPU-only torch build (which is what CI installs, and
            # the host-path tests reach this line there).
            if ref.is_cuda and torch.cuda.is_current_stream_capturing():
                # A tensor allocated inside an active capture lives in the graph's private
                # memory pool, whose blocks are recycled between replays — a "persistent"
                # destination minted here would silently dangle. vLLM's uncaptured warmup
                # of each capture size mints every destination first; reaching this raise
                # means a capture ran without that warmup.
                raise RuntimeError(f"rider destination {name!r} requested inside an active CUDA-graph capture; warm the width first")
            d = dests[(name, cols, dtype)] = torch.empty(cap, cols, dtype=dtype, device=ref.device)
        return d[:rows]

    def gdn_outputs(self, layer, hidden):
        """Empty tensors for a GDN layer's row outputs over ``hidden[T, H]``: its ``[T, H]`` output, or
        ``(h, xn)`` for a layer whose routed experts :meth:`finish_layer_gdn` runs."""
        import torch

        return [torch.empty_like(hidden) for _ in self._gdn[layer].programs[1].output_names[:-2]]

    def forward_layer_gdn_device(self, layer, hidden, state, history, block, out=None, pointed=False):
        """One GDN layer over ``hidden[T, H]``, the consecutive tokens of ONE request → its row outputs
        (:meth:`gdn_outputs`).

        ``state`` (float32 recurrent matrices) and ``history`` (convolution histories) are CUDA caches
        with a leading block axis, and ``block``, a one-element int64 CUDA tensor, names the request's
        block in both. The index stays on the device, so the caller never reads it back. Zeros start a
        request, and this call updates the block in place: the programs write the new state straight into
        it (:class:`_GdnLayer`), and the runner keeps no state between calls. A block holds each cache's
        per-request shape contiguously, as vLLM lays it out. ``pointed`` says the layer's page table already
        points at ``block`` (:meth:`point_gdn_layers`). No
        program pads; the tokens are decomposed into the static widths, widest first, and the state threads
        through the calls (width 1 is always built, so every count decomposes). ``out``, the row outputs'
        CUDA tensors, receives the result in place of new ones. Without ``out``, when one program covers all
        ``T`` rows, the result is that program's own output rows: buffer views under an outer CUDA-graph
        capture, valid until the program runs again, and copies otherwise (:meth:`_Program.run_device`)."""
        import torch

        assert state.dtype == torch.float32 and history.dtype == hidden.dtype, (state.dtype, history.dtype, hidden.dtype)
        gdn = self._gdn[layer]
        if not pointed:
            gdn.write_to(state, history, block)
        whole = gdn.programs.get(hidden.shape[0]) if out is None else None
        if whole is not None:
            state_in, history_in = self._gather_gdn_block(whole, state, history, block)
            return [rows[0] for rows in whole.run_device([hidden[None], state_in, history_in])[:-2]]
        out = self.gdn_outputs(layer, hidden) if out is None else out
        start = 0
        for width in sorted(gdn.programs, reverse=True):
            program = gdn.programs[width]
            while hidden.shape[0] - start >= width:
                rows = slice(start, start + width)
                # The block is gathered straight into the program's input buffers, so the upload skips them. The
                # program cannot read the block in place: some of its kernels read the old state after another
                # one has written the new state.
                state_in, history_in = self._gather_gdn_block(program, state, history, block)
                program.run_device([hidden[rows][None], state_in, history_in], out=[*(o[rows][None] for o in out), None, None])
                start += width
        return out

    def point_gdn_layers(self, caches, blocks):
        """Point every GDN layer's state outputs at one request's blocks with one launch, for a step that runs that
        request alone: its layers then call :meth:`forward_layer_gdn_device` with ``pointed=True``.

        ``caches`` holds each layer's ``(state, history)`` caches and ``blocks`` the request's block in them, a
        one-element int64 CUDA tensor; both hold ``None`` for an attention layer."""
        import torch

        layers = [(row, gdn, cache) for row, (gdn, cache) in enumerate(zip(self._gdn, caches, strict=True)) if gdn is not None]
        geometries = [gdn.geometry(*cache) for _row, gdn, cache in layers]
        key = tuple(k for k, _geometry in geometries)
        if self._gdn_geometry is None or self._gdn_geometry[0] != key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GDN caches first seen together inside an active CUDA-graph capture; warm the step first")
            # [2, layers, 2]: every layer's bases and strides, zero for an attention layer, whose table stays zero.
            stacked = torch.zeros(2, len(self._gdn), 2, dtype=torch.int64, device=blocks[layers[0][0]].device)
            for (row, _gdn, _cache), (_key, geometry) in zip(layers, geometries, strict=True):
                stacked[:, row] = geometry
            self._gdn_geometry = key, stacked
        stacked = self._gdn_geometry[1]
        filler = blocks[layers[0][0]]
        torch.addcmul(stacked[0], torch.cat([filler if b is None else b for b in blocks])[:, None], stacked[1], out=layers[0][1].tables)

    def forward_layer_gdn_rows_device(self, layer, hidden, state, history, block, writes, out):
        """One GDN layer over one request's verify rows ``hidden[T, H]``, into ``out`` (:meth:`gdn_outputs`).

        The state starts from ``block`` of the caches, as in :meth:`forward_layer_gdn_device`, and the
        state and history after row ``t`` go to block ``writes[t]``: ``writes`` is a ``[T]`` int64 CUDA
        tensor."""
        program = self._gdn_rows[layer][hidden.shape[0]]
        state_in, history_in = self._gather_gdn_block(program, state, history, block)
        program.run_device([hidden[None], state_in, history_in], out=[*(o[None] for o in out), None, None])
        # ``run_device`` cuts each output to the program's one batch row; the per-row states are whole
        # in the output buffers.
        states, histories = (program.program.buffer_view(name) for name in program.output_names[-2:])
        state.index_copy_(0, writes, states.reshape(-1, *state.shape[1:]))
        history.index_copy_(0, writes, histories.reshape(-1, *history.shape[1:]))
        return out

    @staticmethod
    def _gather_gdn_block(program, state, history, block):
        """Gather one cache block into a GDN program's state and history input buffers."""
        import torch

        state_in, history_in = (program.program.buffer_view(name) for name in program.input_names[1:])
        torch.index_select(state, 0, block, out=state_in)
        torch.index_select(history, 0, block, out=history_in)
        return state_in, history_in

    def finish_layer_gdn(self, layer, outs, token_ids=None):
        """A GDN layer's ``[T, H]`` output from its row outputs over the whole step: a layer with routed experts
        adds their combine to ``h``, over every request's rows at once."""
        moe = self._moe[layer] if self._moe is not None else None
        if moe is None:
            (out,) = outs
            return out
        h, xn = outs
        return _combine_moe_output(h, self._moe_routed(moe, xn, token_ids))

    def _run_lora_prefill_chunks(self, inputs, row_inputs, outputs, static, decode, symbolic):
        """Run per-token-independent LoRA twins a chunk at a time, keeping adapter weights whole."""
        bucket = self._prefill_bucket
        for start in range(0, inputs[0].shape[0], bucket):
            stop = min(start + bucket, inputs[0].shape[0])
            part = [value[start:stop] for value in inputs[:row_inputs]] + list(inputs[row_inputs:])
            dest = [value[start:stop] for value in outputs]
            rows = stop - start
            if rows > bucket - self._decode_bucket:
                static.run_device(part, out=dest)
            elif decode is not None and rows <= self._decode_bucket:
                decode.run_device(part, out=dest)
            else:
                for target, value in zip(dest, symbolic.run_device_sym(part), strict=True):
                    target.copy_(value)

    def _pads_into_chunk(self, t, lora) -> bool:
        """Whether a step of ``t`` tokens runs the chunk twin, its rows padded up to ``prefill_bucket``. Pre and post
        are row-independent, so padding is exact; the question is only cost. A LoRA step pads fewer than
        ``decode_bucket`` rows. Any other step above the decode bucket pads when the chunk is at most four decode
        buckets wide: the symbolic programs are slowest at small widths, where their tiles are sized for wide steps.
        On Qwen3.8-27B-NVFP4 on an RTX 5090 (decode bucket 16, chunk 64), a 25-token step ran pre and post on the
        symbolic programs in 21.7 ms, and the chunk twins take 4.8 ms at 64 tokens. Under a wider chunk a step pads
        when it fills at least three quarters of it: on Qwen3.8-Flash-Next on four V100s (chunk 4096), prefix
        caching's block alignment ends a 4K prompt's first step at 3,920 tokens, whose post ran on the symbolic
        program in 13 ms per layer against 4.4 ms for the chunk twin. A narrower step keeps the symbolic programs,
        which pay for its own rows only."""
        pb, db = self._prefill_bucket, self._decode_bucket
        if t == pb:
            return True
        if lora:
            return pb - db < t < pb
        return db < t < pb and (pb <= 4 * db or 4 * t >= 3 * pb)

    def forward_layer_pre_device(self, layer, hidden, lora=None):
        """Device twin of :meth:`forward_layer_pre`: ``hidden[T,H]`` CUDA → un-rotated
        ``(q, k, v)`` CUDA tensors (plus the attention output gate on a gated layer, as
        :meth:`forward_layer_pre` returns it), or the single hidden-width activation the fork-attention
        seam hands its own sublayer. ``T <= decode_bucket`` rides the static decode twin
        (captured-replay); ``T == prefill_bucket`` rides the static chunk twin's exact grids.
        A LoRA step just below it pads fewer than ``decode_bucket`` rows into that twin;
        ``prefill_bucket < T <= prefill_bucket + rider_width`` — a full chunk step carrying
        decode riders / a prompt tail — splits row-wise across the chunk twin + the decode
        twin (see :attr:`rider_width`). LoRA steps above the chunk width run consecutive
        static chunks and send a short remainder to the decode or symbolic program.
        Other widths ride the SYMBOLIC program device-resident (``run_device_sym``) —
        no per-layer host numpy hop any way.
        A step between the decode bucket and the chunk width pads into the chunk twin when the chunk is at
        most four decode buckets wide or the step fills three quarters of it (:meth:`_pads_into_chunk`)."""
        if bool(lora) != (getattr(self, "_lora_rank", None) is not None):
            raise ValueError("LoRA program inputs must match the runner's LoRA configuration")
        ins = [hidden, *lora] if lora else [hidden]
        t = hidden.shape[0]
        clone = self.hc_mult == 1  # a hyper-connection sublayer reads the one output before any program rewrites it
        if t == 1 and self._pre_m1 is not None:
            return tuple(self._pre_m1[layer].run_device(ins, clone=clone))
        if self._pre_decode is not None and t <= self._decode_bucket:
            return tuple(self._pre_decode[layer].run_device(ins, clone=clone))
        if self._pre_prefill is not None and self._pads_into_chunk(t, lora):
            return tuple(self._pre_prefill[layer].run_device(ins, clone=clone))
        if lora and self._pre_prefill is not None and t > self._prefill_bucket:
            import torch  # noqa: PLC0415

            head_dim, heads, kv_heads, _ = self._attn_meta[layer]
            outputs = [
                torch.empty(t, width, dtype=self._activation_dtype, device=hidden.device)
                for width in (heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
            ]
            decode = self._pre_decode[layer] if self._pre_decode is not None else None
            self._run_lora_prefill_chunks(ins, 2, outputs, self._pre_prefill[layer], decode, self._pre[layer])
            return tuple(outputs)
        if not lora and 0 < t - self._prefill_bucket <= self.rider_width:
            # A3: both halves copy ONCE, straight into slices of one shared joint destination —
            # no torch.cat (which allocated 3 tensors and re-copied every row per layer per
            # rider step). Under a whole-step capture the copies are recorded (run_device's
            # out= contract); the destinations are persistent, minted on the warmup step.
            pb = self._prefill_bucket
            if len(self._pre_prefill[layer].output_names) == 1:
                # The fork-attention seam hands back ONE hidden-width activation: the engine's
                # attention sublayer owns the projections, so there is no q/k/v split to size.
                specs = (("x", self._hidden_size),)
            else:
                hd, nh, nkv, _ = self._attn_meta[layer]
                specs = (("q", nh * hd), ("k", nkv * hd), ("v", nkv * hd)) + ((("gate", nh * hd),) if self._output_gates[layer] else ())
            dests = [self._rider_dest(nm, t, w, hidden, dtype=self._activation_dtype) for nm, w in specs]
            self._pre_prefill[layer].run_device([hidden[:pb]], out=[d[:pb] for d in dests])
            self._pre_decode[layer].run_device([hidden[pb:]], out=[d[pb:] for d in dests])
            return tuple(dests)
        self._warn_symbolic_decode(t)
        if not self._pre:
            raise RuntimeError(f"token width {t} exceeds static-only capacity {self.prefill_capacity}")
        return tuple(self._pre[layer].run_device_sym(ins, clone=clone))

    def _tier(self, rows):
        """Which program tier runs pre and post on ``rows`` rows: ``"m1"``, ``"decode"``, ``"chunk"`` or ``"sym"``, or
        ``None`` for a step that splits over several programs or that no tier covers. Mirrors the routing of
        :meth:`forward_layer_pre_device` and :meth:`forward_layer_post_device`."""
        lora = getattr(self, "_lora_rank", None) is not None
        if rows == 1 and self._post_m1 is not None:
            return "m1"
        if self._post_decode is not None and rows <= self._decode_bucket:
            return "decode"
        if self._post_prefill is not None and self._pads_into_chunk(rows, lora):
            return "chunk"
        if lora and self._post_prefill is not None and rows > self._prefill_bucket:
            return None  # multiple chunk programs have no single attention-output backing
        if not lora and 0 < rows - self._prefill_bucket <= self.rider_width:
            return None  # rider split: two programs, no single contiguous attn_out backing
        return "sym" if self._prefill_capacity and rows <= self._prefill_capacity else None

    def seam_input(self, site, layer, like):
        """The first input buffer of ``layer``'s ``site`` (``"pre"`` or ``"post"``) program as a ``[T, W]`` view when one
        program runs a step shaped like ``like``, else ``None``. A tensor written there is the program's input
        already, so its upload copies nothing."""
        flat = self._seam_inputs.get((self._tier(like.shape[0]), site, layer))
        if flat is None or flat.dtype != like.dtype or flat.numel() < like.numel():
            return None
        return flat[: like.numel()].view(like.shape)

    def forward_layer_post_device(self, layer, attn_out, residual, gate=None, token_ids=None, lora=None):
        """Device twin of :meth:`forward_layer_post`: ``(attn_out, residual[, gate])`` CUDA → ``[T,H]``
        CUDA. Decode-bucketed / chunk / symbolic-routed like
        :meth:`forward_layer_pre_device`. A MoE layer's post program returns ``(h, xn)``; the
        routed expert dispatch + weighted combine run here in torch (the third seam) and the
        layer output is ``h + combine``. ``token_ids`` are the step's (clamped) token ids —
        a hash-routed layer selects its experts by them."""
        outs = self._route_post_device(layer, attn_out, residual, gate, lora=lora)
        moe = self._moe[layer] if self._moe is not None else None
        if moe is None:
            return outs[0]
        if self.hc_mult > 1:
            # Hyper-connection seam: the post program already mixed the attention output onto the
            # streams (DeepSeek V4's also placed the shared expert), and returns the per-stream weights
            # the ROUTED result still needs. A Qwen4Exp post returns its shared expert's output too, which
            # joins the routed result; that is reduced across the ranks' expert slices before the
            # placement closes the layer.
            from emmy.compiler.trace.huggingface import place_routed_streams

            mixed, xn, mix, *shared = outs
            # A compiled variant may hand its outputs back in its ACCUMULATION dtype (some
            # geometries' post twins emit float32); the seam contract is the residual dtype for
            # the carrier and the activation dtype for the routed input, so normalize before the
            # consumers — the router and expert programs take activation-dtype rows, and the next
            # layer's pre uploads the carrier at the residual dtype.
            mixed = mixed.to(self.residual_dtype)
            xn = xn.to(self._activation_dtype)
            # Placed straight into the next layer's input, which is also that layer's post residual.
            out = self.seam_input("pre", layer + 1, mixed)
            return place_routed_streams(mixed, self._moe_routed(moe, xn, token_ids, *shared), mix, out=out)
        if len(outs) == 3:
            h, xn, shared = outs
        else:
            h, xn = outs
            shared = None
        if shared is not None:
            if not moe.get("accumulate_float32", False):
                raise RuntimeError("a separate float32 shared-expert output requires float32 routed accumulation")
        return _combine_moe_output(h, self._moe_routed(moe, xn, token_ids), shared)

    def _moe_routed(self, moe, xn, token_ids, shared=None):
        """The routed experts' output for one MoE layer. Single-token decode rides the FIXED-SLOT
        combine (capture-legal — no host sync, a fixed launch set); every wider step keeps the routed
        dispatch, whose launch set varies with the routing (eager only). On a tensor-parallel group
        each rank computes its slice of every pick, and the group reduction sums the slices — so a
        decode batch reaches nearly as many distinct experts as it has picks, and its rows ride the
        fixed slots too (:attr:`moe_slot_width`): k launches per row cost less than one host-synced
        dispatch per expert. A ``shared`` expert output (this rank's slice of it) is added ahead of
        the reduction, so one all-reduce sums both."""
        if xn.shape[0] <= self.moe_slot_width:
            routed = self._moe_combine_slots(moe, xn, token_ids, shared)
        else:
            routed = self._moe_combine(moe, xn, token_ids)
            if shared is not None:
                routed += shared
        if (reduce_routed := getattr(self, "_reduce_routed", None)) is not None:
            routed = reduce_routed(routed)
        return routed

    def _post_views(self, layer):
        """Whether a layer's post may hand back buffer views: a hyper-connection MoE layer's, whose outputs the routed
        experts and the closing placement read before another post run. Not when an expert program copies its rows
        through the arena the outputs live in: the others write only their scratch and the memory lent to them."""
        if self.hc_mult == 1 or self._moe is None or (moe := self._moe[layer]) is None:
            return False
        tiers = self._expert_tiers[moe["group"]]
        programs = [tiers[tier] for tier in ("sym", "bucket", "one", "m256") if tiers[tier] is not None]
        return all(self._expert_swap_safe[id(p)] for p in programs)

    def _route_post_device(self, layer, attn_out, residual, gate=None, *, lora=None):
        """Tier-route one post program launch; returns the full output list (1 output for a
        dense layer's post, 2 — ``h, xn`` — for an ordinary MoE post, or 3 — ``h, xn,
        shared`` — for the marked float32 shared-expert path)."""
        import torch

        t = attn_out.shape[0]
        if bool(lora) != (getattr(self, "_lora_rank", None) is not None):
            raise ValueError("LoRA program inputs must match the runner's LoRA configuration")
        ins = [attn_out, residual, *lora] if lora else ([attn_out, residual] if gate is None else [attn_out, residual, gate])
        clone = not self._post_views(layer)
        if t == 1 and self._post_m1 is not None:
            return self._post_m1[layer].run_device(ins, clone=clone)
        if self._post_decode is not None and t <= self._decode_bucket:
            return self._post_decode[layer].run_device(ins, clone=clone)
        if self._post_prefill is not None and self._pads_into_chunk(t, lora):
            return self._post_prefill[layer].run_device(ins, clone=clone)
        if lora and self._post_prefill is not None and t > self._prefill_bucket:
            output = torch.empty_like(residual)
            decode = self._post_decode[layer] if self._post_decode is not None else None
            self._run_lora_prefill_chunks(ins, 3, [output], self._post_prefill[layer], decode, self._post[layer])
            return [output]
        if not lora and 0 < t - self._prefill_bucket <= self.rider_width:
            # A3: same slice-bound joint destination as the pre path. The residual reads are
            # ordered before the overwrites: each half's upload copies its residual slice into
            # the program's own buffer before that half's kernels run, and the NEXT layer's
            # post uploads its residual (this dest) before its own halves overwrite it.
            pb = self._prefill_bucket
            output_count = len(self._post_prefill[layer].output_names)
            width = residual.shape[1]
            if output_count == 1:
                specs = (("hidden", residual.dtype, width),)
            elif output_count == 2:
                specs = (("hidden", residual.dtype, width), ("moe_xn", self._activation_dtype, width))
            elif self.hc_mult > 1:
                # A hyper-connection post returns DIFFERENT widths: the mixed carrier, the hidden-width
                # normed activation the experts consume, the per-stream weights, and (Qwen4Exp) the
                # shared expert's output.
                specs = (
                    ("hidden", residual.dtype, width),
                    ("moe_xn", self._activation_dtype, self._hidden_size),
                    ("moe_mix", residual.dtype, self.hc_mult),
                    ("moe_shared", self._activation_dtype, self._hidden_size),
                )[:output_count]
            elif output_count == 3:
                specs = (
                    ("hidden", residual.dtype, width),
                    ("moe_xn", self._activation_dtype, width),
                    ("shared_expert", torch.float32, width),
                )
            else:
                raise RuntimeError(f"unexpected post program output count {output_count}")
            dests = [self._rider_dest(nm, t, w, residual, dtype=dt) for nm, dt, w in specs]
            self._post_prefill[layer].run_device([x[:pb] for x in ins], out=[d[:pb] for d in dests])
            self._post_decode[layer].run_device([x[pb:] for x in ins], out=[d[pb:] for d in dests])
            return dests
        if not self._post:
            raise RuntimeError(f"token width {t} exceeds static-only capacity {self.prefill_capacity}")
        return self._post[layer].run_device_sym(ins, clone=clone)

    def _route(self, moe, xn, token_ids):
        """One HF router call. A hash router selects experts by the step's TOKEN IDS (its frozen
        ``tid2eid`` table); the learned gate only weights the selection — so a hash layer without
        the ids cannot route at all, and silently routing on garbage would serve noise.

        A plain softmax top-k router (:data:`_SOFTMAX_TOPK_ROUTERS`) keeps its linear and hands the logits to the
        engine's fused softmax top-k when the engine gave the runner one (``_softmax_topk``, vLLM's ``fused_topk``):
        one kernel for the softmax, the selection and the renormalization the router runs as six. Its scores
        come back float32 and its indices int32."""
        if moe.get("router_float32"):
            xn = xn.float()
        if moe.get("softmax_topk") and (topk := getattr(self, "_softmax_topk", None)) is not None:
            import torch  # noqa: PLC0415

            gate = moe["gate"]
            logits = torch.nn.functional.linear(xn, gate.weight)
            scores, indices, _ = topk(xn, logits, gate.top_k, bool(gate.norm_topk_prob))
            return logits, scores, indices
        if not moe.get("hash"):
            return moe["gate"](xn)
        if token_ids is None:
            raise RuntimeError(f"layer {moe['layer']} is hash-routed and needs the step's token ids to route")
        return moe["gate"](xn, token_ids)

    def _moe_combine(self, moe, xn, token_ids=None):
        """The torch half of the MoE third seam: route via the HF router module (linear +
        softmax + top-k — ops the tracer cannot map), run the tier-routed shared expert
        programs on every HIT expert's routed rows, and weighted-scatter the partials.
        ``xn[T, H]`` → combined expert output ``[T, H]``. The GPU lock is hoisted around the
        whole layer's expert runs."""
        from emmy.compiler.backend.gpu_lock import gpu_lock

        self._ensure_device()
        gated = self._route(moe, xn, token_ids)
        self._record_routing(moe, gated[-1], 0)
        with gpu_lock():
            return combine_routed_experts(
                xn,
                gated,
                lambda xn, take, counts: self._launch_experts(moe, xn, take, counts),
                num_experts=moe["num_experts"],
                accumulate_float32=moe.get("accumulate_float32", False),
                position=moe.get("position"),
            )

    def _moe_combine_slots(self, moe, xn, token_ids=None, shared=None):
        """Fixed-slot combine for a decode step, one row at a time — the capture-legal twin of
        :meth:`_moe_combine`, with the ``shared`` expert's output added. A program that takes the router's scores
        weights, sums and adds ``shared`` itself: its output is the routed sum. The routing stays data-dependent in
        VALUES only: one fixed-shape write per row puts its top-k indices into the persistent selector — no ``unique()``, no
        ``.tolist()``, no host sync — and the layer's fixed-slot program computes the k experts at
        once, gathering their weights by those indices (through the page tables, with the paging
        program ahead of it, when the experts are paged); each row's partials combine through one
        score matmul. Every op is fixed-shape with a fixed launch set, so a whole-step decode CUDA
        graph records it; under an outer capture the program issues its raw launch sequence,
        mirroring :meth:`_Program.run_device` (nested graph machinery is illegal in a capturing
        stream). ``combine_routed_experts`` (the routed path) stays the parity oracle."""
        import torch

        from emmy.compiler.backend.gpu_lock import gpu_lock

        self._ensure_device()
        gated = self._route(moe, xn, token_ids)
        scores, indices = gated[-2], gated[-1]  # [T, k] each
        self._record_routing(moe, indices, 1)
        if (position := moe.get("position")) is not None:
            # The programs read each pick at its stored place: one fixed-shape gather, which a capture records.
            indices = position[indices.long()]
        t = xn.shape[0]
        if t > 1 and (width := min((rows for rows in moe.get("slot_rows", ()) if rows >= t), default=0)):
            # Every row's picks at once through the narrowest slot program that holds the step: the rows past this
            # step's keep the picks and inputs of an earlier one, whose partials no row reads.
            slots = moe["slot_rows"][width]
            with gpu_lock():
                self._slot_rows_sel[:t].copy_(indices)
                routed = self._run_slots(slots, xn, scores, shared)
                if routed is None:
                    # [T, 1, k] @ [T, k, H] — each row's weighted combine, one batched product.
                    routed = _combine_slot_partials(
                        scores.unsqueeze(1),
                        self._slot_rows_partials[:t],
                        xn.dtype,
                        accumulate_float32=moe.get("accumulate_float32", False),
                    ).squeeze(1)
                    if shared is not None:
                        routed += shared
                return routed
        combined = []
        with gpu_lock():
            # Row by row through the one selector and partials pair: a row's combine is queued on
            # this stream before the next row's launches overwrite them.
            for row in range(t):
                self._slot_sel.copy_(indices[row])
                rows = slice(row, row + 1)
                routed = self._run_slots(moe["slots"], xn[rows], scores[rows], None if shared is None else shared[rows])
                if routed is None:
                    # [1, k] @ [k, H] — the fixed-shape weighted combine.
                    routed = _combine_slot_partials(
                        scores[rows], self._slot_partials, xn.dtype, accumulate_float32=moe.get("accumulate_float32", False)
                    )
                    if shared is not None:
                        routed += shared[rows]
                elif t > 1 and torch.cuda.is_current_stream_capturing():
                    routed = routed.clone()  # the next row's launches overwrite the program's output
                combined.append(routed)
        return combined[0] if len(combined) == 1 else torch.cat(combined)

    def _run_slots(self, slots, xn, scores, shared):
        """Run one fixed-slot program on the step's rows ``xn``, its selector already written. Returns the routed sum
        of a program that takes the router's scores and the shared expert's output, a view of its output under a
        capture and a copy otherwise; ``None`` for a program that leaves the picks' partials to combine."""
        import torch

        p = slots.program
        t = xn.shape[0]
        summed = "scores" in slots.input_names
        inputs = {"x": xn.detach().contiguous()}
        if summed:
            # One write casts the scores into the buffer the program reads; its upload then only marks them bound.
            self._slot_scores[:t].copy_(scores)
            inputs |= {"scores": self._slot_scores[:t], "shared": shared.contiguous()}
        capturing = torch.cuda.is_current_stream_capturing()
        with p.on_stream(torch.cuda.current_stream()):
            p.upload_prefix_device(inputs)
            if capturing:
                p.run_once()
            else:
                p.capture_program_graph()  # static program → one cached graph per layer
                p.replay_program_graph()
        if not summed:
            return None
        out = p.buffer_view(slots.output_names[0])[:t]
        return out if capturing else out.clone()

    def _record_routing(self, moe, indices, decode) -> None:
        """Count the router's picks per expert on the current device, the fixed-slot decode's (``decode`` 1) apart
        from the routed path's (0).

        ``scatter_add_`` has a fixed destination and no host read, so the mutation is recorded
        by an outer CUDA graph and repeated by every decode replay. The histogram is optional;
        its disabled hot path is one attribute check."""
        counts = self._routing_histogram_counts
        if counts is None:
            return
        import torch

        if counts.is_cuda and torch.cuda.is_current_stream_capturing():
            self._routing_histogram_capture_seen = True
        flat = indices.reshape(-1).to(torch.int64)
        counts[decode, moe["local_layer"]].scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int64))

    def routing_histogram(self, *, reset: bool = False) -> dict | None:
        """Return the cumulative routed-buffer selection histogram, or ``None`` when disabled.

        This synchronizes the small counter tensor to the host and must not run during CUDA
        capture. ``reset`` starts a new measurement window after taking the snapshot."""
        counts = self._routing_histogram_counts
        if counts is None:
            return None
        import torch

        if counts.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("routing_histogram cannot snapshot during CUDA capture")
        host = counts.detach().cpu()
        layers = []
        for moe in self._moe:
            if moe is None:
                continue
            selections = host[:, moe["local_layer"], : moe["num_experts"]].sum(0).tolist()
            layers.append(
                {
                    "layer": moe["layer"],
                    "num_experts": moe["num_experts"],
                    "top_k": moe["top_k"],
                    "total_selections": sum(selections),
                    "selections": selections,
                }
            )
        if reset:
            counts.zero_()
        return {"event": "emmy_routing_histogram", "layers": layers}

    def maybe_log_routing_histogram(self) -> None:
        """Log the cumulative histogram at the configured uncaptured-forward interval."""
        if not self._routing_histogram_interval:
            return
        import json
        import os

        import torch

        counts = self._routing_histogram_counts
        if counts is None:
            return
        if counts.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if getattr(self, "_routing_histogram_capture_seen", False):
            # Capture executes the graph once while recording it. That warmup route is not a
            # served row; clear it before the first uncaptured boundary snapshot. Replays still
            # execute the captured scatter, without re-running this Python flag assignment.
            counts.zero_()
            self._routing_histogram_capture_seen = False
            self._routing_histogram_calls = 0
        self._routing_histogram_calls += 1
        if self._routing_histogram_calls % self._routing_histogram_interval:
            return
        if payload := self.routing_histogram():
            logger.info("[gen_runner] routing histogram %s", json.dumps(payload, separators=(",", ":")))
        if path := getattr(self, "_routing_histogram_file", ""):
            # The expert order the decode steps so far ask for (``EMMY_GEN_EXPERTS_ORDER`` reads it): every layer's
            # experts, the most picked first. Renamed into place, so a reader never sees half a file.
            decode = counts[1].cpu()
            layers = {}
            for moe in self._moe:
                if moe is not None:
                    picked = decode[moe["local_layer"], : moe["num_experts"]].tolist()
                    layers[str(moe["layer"])] = sorted(range(len(picked)), key=lambda e: (-picked[e], e))
            with open(f"{path}.tmp", "w") as f:
                json.dump({"layers": layers}, f)
            os.replace(f"{path}.tmp", path)

    def _launch_experts(self, moe, xn, take, counts):
        """Every hit expert of one MoE layer on its routed rows (caller holds the GPU lock; the runs
        go on torch's current stream): ``take`` lists the rows of ``xn`` each expert gets, contiguously
        in expert order, ``counts[e]`` how many; returns the outputs and, for each entry of ``take``, the
        output row that holds it. Tier routing mirrors the main programs: M=1 twin, then the
        decode-bucket twin (pad → run; stale padding rows are per-token-independent), then the static
        M=256 prefill twin for row sets up to ``EXPERT_PREFILL_M`` (same pad-up contract), then the
        symbolic program. A layer with the grouped prefill programs instead runs its experts through them: an
        expert routed up to the decode bucket's rows fills one block of that many, a wider one blocks of
        ``EXPERT_PREFILL_M``; each program's blocks come first, padded to whole launches of ``EXPERT_GROUP``, and each
        launch is lent its blocks and their experts' entries of the selector. Each tier runs its experts in ONE
        runtime call (``run_each``): per expert it binds the width and points the weight operands at the expert's
        resident slices (a tier with TMA descriptors, which bake pointers at build, copies the slices in instead).
        Issuing those calls
        from Python, a dozen per expert, kept the GPU idle about three quarters of a routed prefill
        layer on V100. The rows are gathered once into blocks, one per expert, padded to its static
        twin's width, so a tier without descriptors is lent its block of the gathered rows and of the
        output and runs in place; a descriptor-bearing tier copies its block in and out. Copied per
        expert, the rows cost two device copies a run, about 160 ms of a 4K-token prefill step on V100.
        The symbolic program's buffers span the whole step, and a launch that clears its output clears
        all of it: its blocks come last, in the order they run, followed by that span spare, and every
        block is lent with everything after it. Eager only — never under an outer capture (MoE serves
        eager above T=1; see the boot guard)."""
        import numpy as np
        import torch

        tiers = self._expert_tiers[moe["group"]]  # this layer's shape group
        groups = moe.get("blocks") or {}  # the layer's grouped prefill programs, by block width
        grouped: dict = {}  # each grouped program's experts, by block width
        blocks = []
        start = 0
        for e, count in enumerate(counts):
            if count:
                if (block_rows := self._decode_bucket if count <= self._decode_bucket else EXPERT_PREFILL_M) in groups:
                    grouped.setdefault(block_rows, []).append((e, start, count))
                else:
                    if tiers["m256"] is not None and self._decode_bucket < count <= EXPERT_PREFILL_M:
                        prog, width = tiers["m256"], EXPERT_PREFILL_M
                    elif count == 1 and tiers["one"] is not None:
                        prog, width = tiers["one"], 1
                    elif tiers["bucket"] is not None and count <= self._decode_bucket:
                        prog, width = tiers["bucket"], self._decode_bucket
                    elif (prog := tiers["sym"]) is not None:
                        width = count
                    else:
                        raise RuntimeError(f"expert row width {count} exceeds the static-only decode bucket {self._decode_bucket}")
                    blocks.append((prog is tiers["sym"], e, prog, start, count, width))
            start += count
        offsets = [0] * len(counts)  # each expert's block start less its first entry in ``take``
        launches = []  # (grouped program, block width, its first row, its first pick, its pick count)
        picks = []  # the grouped programs' experts, one per block
        block = 0
        # The grouped experts first, each program's blocks padded to whole launches with its last expert; then the
        # per-expert tiers, the symbolic program's last.
        for block_rows, experts in sorted(grouped.items()):
            first, pick = block, len(picks)
            for e, at_take, count in experts:
                offsets[e] = block - at_take
                picks += [e] * -(-count // block_rows)
                block = first + (len(picks) - pick) * block_rows
            picks += [picks[-1]] * (-(len(picks) - pick) % EXPERT_GROUP)
            block = first + (len(picks) - pick) * block_rows
            launches.append((groups[block_rows], block_rows, first, pick, len(picks) - pick))
        batches: dict = {}
        for _, e, prog, first, count, width in sorted(blocks, key=lambda b: b[0]):
            batches.setdefault(prog, []).append((e, block, count))
            offsets[e] = block - first
            block += width
        # The index lists cross without a blocking copy, which would wait for the stream once per layer and keep the
        # card idle while it does.
        count_t, offset_t = torch.from_numpy(np.array([counts, offsets])).to(xn.device, non_blocking=True)
        at = torch.arange(start, device=xn.device) + offset_t.repeat_interleave(count_t, output_size=start)
        source = torch.zeros(block, dtype=torch.long, device=xn.device)
        source[at] = take
        like_prog = next(iter(batches), launches[0][0] if launches else None)
        like = like_prog.program.buffer_view(like_prog.output_names[0])
        row_in, row_out = xn.shape[1] * xn.element_size(), like.shape[-1] * like.element_size()
        spare = 0
        if (sym := tiers["sym"]) in batches:
            spare = max(-(-sym.program.buffer_nbytes("x") // row_in), -(-sym.program.buffer_nbytes(sym.output_names[0]) // row_out))
        rows = torch.empty((block + spare, xn.shape[1]), dtype=xn.dtype, device=xn.device)
        torch.index_select(xn.detach(), 0, source, out=rows[:block])
        out = torch.empty((block + spare, like.shape[-1]), dtype=like.dtype, device=xn.device)
        x, o = rows.data_ptr(), out.data_ptr()
        stream = torch.cuda.current_stream()
        if picks:
            # One launch per EXPERT_GROUP blocks, each lent its blocks of the rows and of the output and its experts'
            # entries of the selector; a padding block repeats the program's last expert and lands in rows nothing reads.
            sel = torch.from_numpy(np.array(picks, dtype=np.int64)).to(xn.device, non_blocking=True)
            for prog, width, first, pick, n in launches:
                span, name = EXPERT_GROUP * width, prog.output_names[0]
                runs = [
                    (
                        {},
                        [
                            ("x", x + (first + i * width) * row_in, span * row_in),
                            (name, o + (first + i * width) * row_out, span * row_out),
                            ("sel", sel.data_ptr() + (pick + i) * sel.element_size(), EXPERT_GROUP * sel.element_size()),
                        ],
                        [],
                        [],
                    )
                    for i in range(0, n, EXPERT_GROUP)
                ]
                with prog.program.on_stream(stream):
                    prog.program.run_each(runs)
        for prog, picks in batches.items():
            name, swap = prog.output_names[0], self._expert_swap_safe[id(prog)]
            runs = []
            for e, at_row, count in picks:
                rows_in, rows_out = ("x", x + at_row * row_in), (name, o + at_row * row_out)
                if swap:  # in place: the lent block is its own input, so binding it copies nothing
                    rest = block + spare - at_row
                    lent = [*moe["slices"][e], (*rows_in, rest * row_in), (*rows_out, rest * row_out)]
                    copied, written = [(*rows_in, count * row_in)], []
                else:
                    lent, copied, written = [], [(*rows_in, count * row_in), *moe["slices"][e]], [(*rows_out, count * row_out)]
                runs.append(({"num_tokens": count} if prog is sym else {}, lent, copied, written))
            with prog.program.on_stream(stream):
                prog.program.run_each(runs)
        return out, at

    def post_attn_backing(self, layer: int, rows: int):
        """A torch CUDA view (first ``rows`` rows) of the ``attn_out`` INPUT backing of the post
        program that :meth:`forward_layer_post_device` will route ``rows`` to — EVERY tier since
        A4: M=1, the decode bucket, the exact prefill chunk, and the symbolic program. vLLM's
        paged attention writes into this view under ``EMMY_GEN_ALIAS_ATTN`` so the post upload
        self-copy-skips — the attention→post seam copy drops from captured decode graphs (static
        and over-bucket sym alike) and skips on eager chunk steps. ``None`` when no tier covers
        ``rows`` or the alias cannot be honored — notably RIDER widths: the step splits across
        two programs, and one contiguous attention output cannot alias two buffers.

        A tier (:meth:`_tier`) that mismatches the routing is still correct (the upload simply
        copies) but silently loses the skip. The view is CACHED per
        ``(layer, tier)`` and minted on an uncaptured (warmup) step; an uncached entry asked for
        mid-capture returns ``None`` (the caller falls back to the ordinary copy path)."""
        tier = self._tier(rows)
        if tier is None:
            return None
        handle = {"m1": self._post_m1, "decode": self._post_decode, "chunk": self._post_prefill, "sym": self._post}[tier][layer]
        if handle is None:
            return None
        views = getattr(self, "_post_attn_views", None)
        if views is None:
            views = self._post_attn_views = {}
        view = views.get((layer, tier))
        if view is None:
            import torch  # noqa: PLC0415

            if torch.cuda.is_current_stream_capturing():
                return None
            if not any(b.name == "attn_out" for b in handle.program.plan.buffers):
                return None
            view = views[(layer, tier)] = handle.program.buffer_view("attn_out")
        return view[:rows]

    def _broadcast_streams(self, rows):
        """Open the hyper-connection carrier: ``[T, H]`` → ``[T, hc_mult * H]``.

        DeepSeek V4 enters its stack with the embedding copied across every residual stream
        (``inputs_embeds.unsqueeze(2).expand(-1, -1, hc_mult, -1)``), and the seam carries those
        streams flattened. A classic architecture has one stream and passes through."""
        hc = self.hc_mult
        return rows if hc == 1 else rows.unsqueeze(-2).expand(*rows.shape[:-1], hc, rows.shape[-1]).reshape(rows.shape[0], -1)

    def _collapse_streams(self, hidden):
        """Close the carrier before the final norm: ``[T, hc*H]`` → ``[T, H]`` through the model's
        own learned head collapse (``hc_head``), which is a module like the norm, not a mean."""
        head = getattr(self, "_hc_head", None)
        if head is None:
            return hidden
        t = hidden.shape[0]
        return head(hidden.view(1, t, self.hc_mult, self._hidden_size)).view(t, self._hidden_size)

    def final_norm_device(self, hidden):
        """Apply the final norm on CUDA to a ``hidden[T,H]`` CUDA tensor (a hyper-connection stack
        collapses its streams through the model's own ``hc_head`` first)."""
        import torch

        if self._norm is None:
            raise RuntimeError("this pipeline stage does not own the final norm")
        self._ensure_device()
        with torch.no_grad():
            out = self._norm_dev(self._collapse_streams(hidden))
            # ALWAYS the activation dtype: the head consumes it, and the norm (or the stream
            # collapse before it) may compute — and hand back — float32.
            return out.to(self._activation_dtype)
