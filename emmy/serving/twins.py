"""Weight-free serving-twin capture — the graphs serving compiles, without the weights.

``EmmyGenRunner`` compiles two programs per decoder layer (the ``pre`` and ``post``
attention halves) at three widths (static decode bucket, static prefill chunk, symbolic).
Capturing those graphs normally means downloading the full checkpoint, but nothing in a TRACE
reads a weight value — only
config-derived shapes and dtypes matter. So this module builds a random-init skeleton from
the model's ``config.json`` alone (a few-KB fetch, or a checked-in fixture directory) and
traces the twins through the exact ``build_attention_split_wrapper`` / ``trace_split``
path serving uses.

The skeleton is constructed on ``meta`` and one representative of every distinct per-layer
structure is materialized: attention type, dense-vs-MoE MLP type, and per-layer head count.
The vocab shrinks to a stub since the twins never touch the embedding or lm_head. This is two
profiles for Gemma-4 (local/global), but three for Laguna (dense/full, sparse/sliding,
sparse/full). Routed expert weights remain graph inputs and are never materialized.

A coded checkpoint gets one more loader-owned step. The weight-free inventory of which modules
are coded, at what rate, and with what sibling shapes comes from the checkpoint allocation
sidecar. The same generic birth-time reconstruction builder used by deployed model tracing is
applied here, so checkpoint metadata never escapes into compiler IR.

Because an "optimized" rung allocates bits per tensor, one traced layer does not represent the
whole trunk: GLM-4.5-Air 2.25 stores q/k/v at 4 bits on 42 layers and 3 bits on 4. The rate is
recorded in the inventory, so a coded twin is emitted once per distinct rate profile and named
``<twin>@b<rates>`` before equivalent generic targets are deduplicated.

A DeepSeek V4 layer takes the attention-sublayer seam instead of the q/k/v one: its carrier is the
``hc_mult`` hyper-connection residual streams flattened to ``[num_tokens, hc_mult * hidden]``, ``pre`` emits the
normalized ``[num_tokens, hidden]`` input of the 1Cat fork's paged MLA attention, and ``post`` takes that
sublayer's output back (see ``hyper_connection_seam``).

Consumed by ``emmy eval golden GOLDEN_FILE --serving-config PATH`` and the serving-image release gate. Note the traced
graph tracks the installed ``transformers`` modeling code: a transformers bump that
changes the model's forward changes these twins — exactly as it would change serving.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from emmy.compiler.loader.exl3 import coded_tensor_storage
from emmy.serving.coded_head import Nvfp4HeadSpec, head_graph, nvfp4_head_stored
from emmy.serving.release import EXPERT_GROUP, EXPERT_PREFILL_M, QWEN4_EXP_TEXT_TYPES, SUMMED_SLOT_ROWS, slot_widths

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph
    from emmy.serving.release import ServingConfig

logger = logging.getLogger(__name__)

#: Serving's default static widths (``EmmyGenRunner`` conventions).
DECODE_BUCKET = 32
PREFILL_BUCKET = 256


def twin_width(name: str) -> int | None:
    """The static token width a twin's name spells (``post32``, ``pre8-global``, ``expert16@mxfp4``),
    or ``None`` for a symbolic twin (``pre-sym``)."""
    match = re.match(r"[a-z_]+(\d+)", name)
    return int(match.group(1)) if match else None


def _bound_tensors(graph) -> frozenset:
    """The checkpoint tensors a traced program binds, each with the shape it is read at. A path alone names a tensor
    inside one checkpoint only: a hardware golden holds programs of many models, whose ``weight`` or
    ``input_layernorm.weight`` are different tensors, and the shape keeps them apart where it differs."""
    return frozenset(
        (path, tuple(shape or ()))
        for _, op in graph.loadable_constants()
        for path, shape in ((op.source_path, op.source_shape), *op.source_parts)
        if path
    )


def _width(graph) -> float:
    """How wide a twin is: the elements of its inputs and outputs. The twins of one family differ only in their token
    width, so this orders them by it; a symbolic twin is widest."""
    buffers = (graph.buffer(name) for name in (*graph.inputs, *graph.outputs))
    sizes = [[dim if isinstance(dim, int) else dim.to_wire() for dim in buffer.shape] for buffer in buffers]
    if any(not isinstance(dim, int) for shape in sizes for dim in shape):
        return float("inf")
    return sum(math.prod(shape) for shape in sizes)


def fork_less_weights(graph, ctx) -> set[str]:
    """The transposed weights of traced program ``graph`` that one of the kernels the cut pass starts from reads with
    no layout fork: they stay folded, so a family holding them settles them folded before any twin decides."""
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._layout import fork_less_reads  # noqa: PLC0415

    return fork_less_reads(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph.copy(), ctx=ctx, db=None))


def twins_in_build_order(graphs, fork_less, *, of=None):
    """``(key, scope)`` for each traced program of ``graphs`` (key -> program), in the order the serving runner builds a
    wrapper's twins (it orders its builds explicitly; the serving audit, the golden target walk and a run of one named
    realization order through this).

    A *family* is the programs that bind the same checkpoint tensors: one serving wrapper's twins. They share one
    :class:`LayoutScope` and build narrowest first, a symbolic one last, so the decode widths, where a weight's layout
    costs most, decide it. Before any of them decides, the scope settles folded every weight ``fork_less`` (graph ->
    names; :func:`fork_less_weights`) finds a fork-less reader of in any of them. A program that binds no checkpoint
    tensor has a scope of its own, and so does each of native generation's twins (``-native``): native preparation
    compiles every program alone, under no settled layout, but a batched step's Gated DeltaNet layer (``gdn8-batch``,
    and a batched verify step's ``gdn24-verify``),
    which it compiles in the layouts of the plugin's, so the pack binds its weights once. The grouping needs the exact
    same set: two twins of one wrapper that differed by one bound tensor would get separate scopes here, though serving
    shares one per wrapper.
    With ``of``, only the family of program ``of`` is built: no other program is lowered for ``fork_less``."""
    families: dict[frozenset, list] = {}
    for key, graph in graphs.items():
        native = "-native" in str(key) and not (str(key).startswith("gdn") and ("-batch" in str(key) or "-verify" in str(key)))
        alone = native or not _bound_tensors(graph)
        families.setdefault(frozenset({("own", key)}) if alone else _bound_tensors(graph), []).append(key)
    for keys in families.values():
        if of is not None and of not in keys:
            continue
        scope = LayoutScope()
        for key in keys:
            scope.fix(str(key), fork_less(graphs[key]))
        for key in sorted(keys, key=lambda key: _width(graphs[key])):
            yield key, scope


class LayoutConflict(RuntimeError):
    """A program would read a weight in a second layout, a second device copy: never a reason to drop a tier."""


@dataclass
class LayoutScope:
    """The layout each transposed weight of one family of twins is bound in (folded buffer name -> ``folded`` /
    ``source``) and what settled it. The cut pass offers a layout fork per kernel and the first kernel to decide fixes
    it for its program; serving keeps one device copy per layout, so a later twin compiles with these layouts settled
    (:meth:`settled`, for :func:`~emmy.compiler.pipeline.passes.tile._layout.settled_layouts`)."""

    layouts: dict[str, tuple[str, str]] = field(default_factory=dict)

    def settled(self) -> dict[str, str]:
        return {weight: layout for weight, (layout, _by) in sorted(self.layouts.items())}

    def describe(self) -> str:
        return ", ".join(f"{weight}={layout} settled by {by}" for weight, (layout, by) in sorted(self.layouts.items()))

    def fix(self, twin: str, weights) -> None:
        """Settle folded each of ``weights``, which a reader in twin ``twin`` reads with no layout fork."""
        for weight in sorted(weights):
            self.layouts.setdefault(weight, ("folded", f"{twin}'s reader with no layout fork"))

    def record(self, twin: str, constants) -> None:
        """Take the layouts twin ``twin`` binds — ``constants`` pairs each bound constant's buffer name with whether
        its load chain ends in a transpose — into the scope; raise :class:`LayoutConflict` when it reads a weight in
        both layouts, or in the other layout than the scope already holds."""
        from emmy.compiler.pipeline.passes.tile._layout import SOURCE_SUFFIX  # noqa: PLC0415

        bound: dict[str, set[str]] = {}
        for name, transposed in constants:
            if name.endswith(SOURCE_SUFFIX):
                bound.setdefault(name.removesuffix(SOURCE_SUFFIX), set()).add("source")
            elif transposed:
                bound.setdefault(name, set()).add("folded")
        for weight, layouts in sorted(bound.items()):
            if len(layouts) > 1:
                raise LayoutConflict(f"{twin} reads weight {weight!r} both folded and source — two device copies")
            (layout,) = layouts
            held, settled_by = self.layouts.setdefault(weight, (layout, twin))
            if held != layout:
                raise LayoutConflict(
                    f"{twin} reads weight {weight!r} {layout}, but it is {held}, settled by {settled_by} — two device copies"
                )


def graph_layouts(graph):
    """The ``(buffer name, read through a trailing transpose)`` pairs of a compiled graph's bound constants."""
    from emmy.compiler.ir.frontend.ir import TransposeOp  # noqa: PLC0415

    return [(name, bool(op.load_ops) and isinstance(op.load_ops[-1], TransposeOp)) for name, op in graph.loadable_constants()]


def plan_layouts(plan):
    """:func:`graph_layouts` of the program an execution plan was built from."""
    return [(name, bool(w.load_ops) and w.load_ops[-1][0] == "transpose") for name, w in plan.weights.items()]


def twin_realizations(serving: ServingConfig, name: str) -> tuple:
    """The serving config's rows the twin ``name`` reaches (:meth:`ServingConfig.realizations_for`)."""
    return serving.realizations_for(
        twin_width(name),
        expert=name.startswith("expert"),
        gdn=name.startswith("gdn"),
        verify="rows" in name,
        native="-native" in name,
        tower=name.startswith("tower"),
    )


def _serving_twin_buckets(
    decode_bucket: int,
    prefill_bucket: int,
    extra_widths: tuple[int, ...],
    *,
    symbolic: bool,
    static_only: bool,
) -> list[tuple[str, int | None]]:
    """Return exactly the requested serving widths and optional symbolic template."""
    if static_only:
        if decode_bucket != 1 or prefill_bucket != 0 or extra_widths:
            raise ValueError("static-only serving capture requires decode_bucket=1, prefill_bucket=0, and no extra widths")
        return [("1", 1)]

    widths = [decode_bucket, prefill_bucket, *extra_widths]
    buckets: list[tuple[str, int | None]] = [(str(m), m) for m in sorted({w for w in widths if w})]
    if symbolic:
        buckets.append(("-sym", None))
    return buckets


def capture_serving_twins(model: str, serving: ServingConfig) -> dict[str, Graph]:
    """The twins of one serving config's matrix, in its data type: its static widths plus the any-width
    programs, or exactly width 1 for a static-only config; with ``SERVE_NATIVE``, native generation's programs too.
    ``emmy trace --serving-twins`` records these and ``emmy eval golden`` compiles them."""
    from emmy.serving.release import PLUGIN_DTYPE  # noqa: PLC0415

    common = {
        "dtype": serving.dtype or PLUGIN_DTYPE,
        "expert_slices": serving.tensor_parallel_size,
        "slot_width": serving.decode_bucket,
        "verify_width": serving.verify_width,
        "embed_gpu": serving.embed_gpu,
    }
    if serving.lora_rank is not None:
        common["lora_rank"] = serving.lora_rank
    if serving.images:
        common["images"] = True
    if serving.static_only:
        graphs = capture_twin_graphs(model, decode_bucket=1, prefill_bucket=0, symbolic=False, static_only=True, **common)
    else:
        graphs = capture_twin_graphs(model, decode_bucket=0, prefill_bucket=0, extra_widths=serving.static_widths, symbolic=True, **common)
    if serving.native:
        graphs.update(native_twins(model, serving))
    return graphs


def native_twins(model: str, serving: ServingConfig) -> dict[str, Graph]:
    """Native generation's own programs for ``model`` (``<repo>@<revision>`` or a local checkpoint), traced as its
    preparation compiles them at any context (``prepare.trace_programs``): in the config's dtype, the checkpoint's
    when it names none, as ``emmy serve --native`` does; at the config's decode and prefill widths, where native's
    trunk is the plugin's twins, and at native's own wider chunk when the config names one; with its cache data type;
    with its expert and embedding budgets on the device; for a config that answers images, with the image path
    (``native/vision.py``), whose tower pieces are the plugin's tower twins; under speculative decoding with the
    checkpoint's multi-token-prediction head drafting the config's draft tokens; and with its batched steps. Unlike
    the other twins they read the checkpoint: native preparation traces the loaded model."""
    from emmy import config  # noqa: PLC0415
    from emmy.compiler.loader.safetensors import split_revision  # noqa: PLC0415
    from emmy.serving.native.prepare import PREFILL_SIZE, load_drafter, load_model, trace_programs  # noqa: PLC0415

    lm, ckpt = load_model(*split_revision(model), serving.dtype or "auto")
    drafter = None
    if serving.verify_width:
        drafter, ckpt = load_drafter(*split_revision(model), lm, serving.verify_width - 1, ckpt)
    with config.gen_budgets_override(experts=serving.experts_gpu, embed=serving.embed_gpu):
        return trace_programs(
            lm,
            ckpt=ckpt,
            decode_width=serving.decode_width,
            prefill_size=serving.native_prefill or serving.prefill_width or PREFILL_SIZE,
            prefill_bucket=serving.prefill_width,
            kv_cache_dtype=serving.kv_cache_dtype,
            drafter=drafter,
            vision=model if serving.images else None,
            batch_widths=serving.native_batch,
        )


def capture_twin_graphs(
    model: str,
    *,
    decode_bucket: int = DECODE_BUCKET,
    prefill_bucket: int = PREFILL_BUCKET,
    extra_widths: tuple[int, ...] = (),
    symbolic: bool = True,
    dtype: str = "float16",
    static_only: bool = False,
    expert_slices: int = 1,
    slot_width: int = 1,
    lora_rank: int | None = None,
    verify_width: int = 0,
    embed_gpu: int | None = None,
    images: bool = False,
) -> dict[str, Graph]:
    """Trace every serving twin of ``model`` from its config alone (no weights).

    ``model`` is an HF hub id or a local directory holding ``config.json``; a hub id may pin a
    branch or commit as ``<repo>@<revision>`` (a coded checkpoint's rung lives on a branch, and
    the rungs differ in exactly the bit allocation the keys carry). Returns
    ``{"pre32": Graph, "post32": …, "pre256": …, "pre-sym": …}`` plus ``-global``
    variants of each when the model has ``full_attention`` layers — the names the serving-twin
    trace writes. A gated DeltaNet layer traces one whole-layer program per static width plus width 1
    (``gdn1``, ``gdn32``) and has no any-width form, unless it sits on a hyper-connection seam (Qwen4Exp),
    where the fork runs the mixer and the layer takes the pre/post/expert programs. ``extra_widths`` adds release-specific decode or
    prefill buckets. On an EXL3 checkpoint each twin holding coded weights is replaced by its
    spelled forms, one per rate profile (``…@b4``); on an NVFP4, FP8 or packed-int4 (AWQ, GPTQ,
    compressed-tensors) checkpoint, by the program the checkpoint's own spellers write over the stored
    tensors (``…@fp8``, ``…@ct-int4``). A checkpoint declaring a quantization none of these lanes
    spells is refused: a dense twin under its name would record kernels serving never runs. An FP8 expert twin is replaced by the
    config-declared storage form (``…@f8e4m3``), retaining a plain form only when its layer
    profile includes unconverted experts. Native MXFP4 expert twins carry the corresponding
    ``@mxfp4`` suffix and the exact packed block/scale inputs. ``static_only`` is the deliberate exception: it accepts
    only the proven decode-1/prefill-0 envelope and emits M=1 without any standard or symbolic twins.
    ``expert_slices`` is the serving tensor-parallel width: each rank holds that slice of every routed expert and
    of a Qwen4Exp shared expert (:func:`~emmy.compiler.trace.huggingface.slice_routed_experts`), so the expert and
    post twins are the sliced programs serving compiles, and the fixed-slot program is also traced at ``slot_width``
    rows (the decode bucket), which a decode step of sliced experts rides. ``verify_width`` is a speculative verify
    step's widest request: a GDN layer then also traces the programs that keep each row's state (``gdn3rows``) at
    widths 1 to it, and a checkpoint with a multi-token-prediction head traces its prologue (``mtp-prologue-sym``);
    the head's layer is a full-attention
    layer of the trunk's shape, whose twins the trunk's carry, unless a coded checkpoint stores the head dense: its
    layer then has twins of its own (``pre16-mtp``). A checkpoint whose output head serving keeps coded
    (NVFP4, untied, one rank) adds the head program (``head-sym``), and an untied table ``embed_gpu`` pages (fewer
    pages than the table's on the device, ``EMMY_GEN_EMBED_GPU``) adds its gather (``embed-sym``). ``images`` adds the
    vision tower's programs (``tower256-pre``; :func:`~emmy.serving.vision_tower.tower_twins`)."""
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel  # noqa: PLC0415

    from emmy.compiler.loader.quant import (  # noqa: PLC0415
        declared_quantization,
        declares_coded_weights,
        fp8_weight_profile,
        mxfp4_weight_profile,
        nvfp4_weight_profile,
        strip_engine_quant_config,
    )
    from emmy.compiler.loader.safetensors import split_revision  # noqa: PLC0415
    from emmy.compiler.trace.huggingface import (
        # noqa: PLC0415,
        build_attention_split_wrapper,
        build_gdn_state_wrapper,
        build_moe_slots_wrapper,
        build_moe_split_wrapper,
        build_mtp_prologue,
        hyper_connection_seam,
        moe_block_parts,
        moe_expert_layout,
        retarget_constants_to_model,
        slice_routed_experts,
    )
    from emmy.serving.gen_runner import EMBED_PAGE_ROWS, embed_gather_graph, query_key_graph, trace_split  # noqa: PLC0415

    model, revision = split_revision(model)
    cfg = AutoConfig.from_pretrained(model, revision=revision)
    text = getattr(cfg, "text_config", cfg)
    if lora_rank is not None and (lora_rank < 1 or getattr(text, "model_type", None) != "llama"):
        raise ValueError("LoRA serving twins require a positive rank and a Llama checkpoint")
    storage = coded_tensor_storage(model, cfg, revision=revision)
    coded_weights = declares_coded_weights(cfg)
    nvfp4 = nvfp4_weight_profile(cfg)
    if lora_rank is not None and storage:
        raise ValueError("LoRA serving twins currently require an unquantized Llama checkpoint")
    # A multimodal checkpoint declares its quantization on the outer config.
    fp8 = fp8_weight_profile(text) or fp8_weight_profile(cfg)
    mxfp4 = mxfp4_weight_profile(text)
    method = declared_quantization(cfg) or declared_quantization(text)
    if method is not None and not (storage or coded_weights or fp8 or nvfp4 or mxfp4):
        # The skeleton below would trace dense weights the checkpoint does not hold, under its name: a twin whose
        # kernels serving never runs, and nothing in the file to say so.
        raise ValueError(f"{model}: the serving twins do not spell its {method!r} quantization, so no dense twin is traced")
    strip_engine_quant_config(text)
    vocab, tied = text.vocab_size, getattr(text, "tie_word_embeddings", False)
    text.vocab_size = 32  # the decoder twins never touch the embedding or the output head
    if (text.pad_token_id or 0) >= text.vocab_size:
        text.pad_token_id = 0  # the stub vocab must still contain the padding index (nn.Embedding asserts it)
    td = getattr(torch, dtype)
    # Keep every original layer index: Laguna's per-layer head counts, attention types, and
    # dense/sparse MLP types are three parallel arrays. Collapsing only ``layer_types`` silently
    # constructs the wrong architecture (and materializing all 256 experts per sparse layer is
    # several GiB). Meta construction costs no weight memory; only the small split wrappers below
    # are materialized on CPU.
    with torch.device("meta"):
        try:
            trunk = AutoModel.from_config(text, dtype=td).eval()
        except ValueError as exc:
            if "trust_remote_code" not in str(exc):
                raise
            trunk = AutoModel.from_config(text, dtype=td, trust_remote_code=True).eval()
        if expert_slices > 1:
            slice_routed_experts(trunk, 0, expert_slices)
    hidden = text.hidden_size

    # Every static width a serving mode deploys gets a twin, so the in-model golden audit
    # sees the SAME forms the packs compile: the decode bucket (32), the documented c=4/c=8
    # decode-bucket knob (8) and the c=64 one (64), the MTP c=64 verify bucket (192 — the
    # serving_mtp_rtx5090 depth-2 lane; it had no records of any kind until the 2026-07-30/31
    # m192 seeding, which is the misdeploy class this list exists to make visible), the legacy
    # prefill bucket (256), the c=4/c=8 chunk-quantum knob (2048 — EMMY_GEN_PREFILL_BUCKET=2048
    # + mnbt 2056), and the chunked-prefill static width (4096 — the --max-num-batched-tokens
    # chunk every 4K+ prompt rides). The 2026-07-23 lane regressions (m64 decode TPOT 74 ms,
    # m4096 TTFT +260 ms) were merged-key coverage gaps INVISIBLE to the audit precisely
    # because these widths were missing here — MATCH 74/0/0 while serving cold-resolved.
    if any(width <= 0 for width in extra_widths):
        raise ValueError(f"serving twin widths must be positive, got {extra_widths}")
    buckets = _serving_twin_buckets(
        decode_bucket,
        prefill_bucket,
        extra_widths,
        symbolic=symbolic,
        static_only=static_only,
    )

    signatures = _layer_signatures(trunk, text)
    layers = _profile_layers(trunk, text)

    graphs: dict[str, Graph] = {}
    layer_scopes: dict[str, set[int]] = {}

    def emit_experts(parts, expert_w, suffix, members):
        """The expert twins of one MoE profile: one per serving width, the M=1 and prefill ones every MoE boot
        builds, the fixed-slot decode program and, on sliced experts, the grouped prefill programs."""
        transposed = moe_expert_layout(parts[1])[0]

        def spell(name, graph, lead=()):
            """Record one expert program, its weights spelled in the checkpoint's coding (``lead``: a stacked expert
            axis)."""
            if storage:
                graphs.update(_spell_expert_twins(name, graph, storage, lead=lead))
            elif mxfp4 is not None:
                # BEFORE fp8: a checkpoint can declare an fp8 trunk beside natively MXFP4
                # routed experts (DeepSeek V4), and the experts are what this twin records.
                graphs.update(_spell_mxfp4_expert_twins(name, graph, mxfp4, members, transposed))
            elif nvfp4 is not None:
                graphs.update(_spell_nvfp4_expert_twins(name, graph, nvfp4, members, transposed))
            elif fp8 is not None:
                graphs.update(_spell_fp8_expert_twins(name, graph, fp8, members))
            else:
                graphs[name] = graph

        # Every MoE boot compiles the M=1 expert program — the fixed-slot tier runs it — whatever
        # widths the trunk serves, so the expert twins carry width 1 too. A boot with an any-width
        # program also compiles the static M=256 expert prefill twin.
        widths = {m for _name, m in buckets}
        expert_buckets = [*buckets, *((str(m), m) for m in (1, EXPERT_PREFILL_M) if m not in widths and (m == 1 or None in widths))]
        for name, m in expert_buckets:
            rows = 8 if m is None else m
            examples = _expert_examples(parts[1], rows, hidden, td, split_gate_up=bool(storage))
            argnames = ["x"] if m is None else None
            spell(f"expert{name}{suffix}", trace_split(expert_w, examples, argnames))
        # The fixed-slot decode program: the row's k picks gathered from the E-stacked expert tensors
        # (``build_moe_slots_wrapper``), spelled like the per-expert twins with the expert axis leading. On sliced
        # experts a decode step up to the slot width rides the slots too, every row against its own picks at once, in
        # the narrowest of the slot widths that holds it (``expert-slots2``, ``-slots4``, ``-slots8``); the one-row
        # program stays the one-token step's.
        top_k = int(getattr(text, "num_experts_per_tok", 0) or 0)
        chunk = slot_width if expert_slices > 1 and slot_width > 1 and not transposed else 1
        # A Qwen4Exp program of up to ``SUMMED_SLOT_ROWS`` rows also weights its picks by the router's scores, sums
        # them and adds the shared expert's output: the layer's routed sum (``ExpertFFN.slots_sum``).
        qwen4_exp = getattr(text, "model_type", None) in QWEN4_EXP_TEXT_TYPES
        for rows in (1, *slot_widths(chunk)) if top_k else ():
            summed = qwen4_exp and rows <= SUMMED_SLOT_ROWS
            count = int(parts[1].gate_up_proj.shape[0])
            one = _expert_examples(parts[1], rows, hidden, td, split_gate_up=bool(storage))
            picks = (top_k,) if rows == 1 else (rows, top_k)
            sums = [torch.zeros(picks, dtype=td), torch.zeros(rows, hidden, dtype=td)] if summed else []
            stacked = [
                one[0],
                torch.zeros(picks, dtype=torch.int64),
                *sums,
                *(torch.zeros((count, *a.shape), dtype=a.dtype) for a in one[1:]),
            ]
            graph = trace_split(build_moe_slots_wrapper(expert_w, "slots_sum" if summed else "slots"), stacked, None)
            spell(f"expert-slots{rows if rows > 1 else ''}{suffix}", graph, (count,))
        # The grouped prefill programs on sliced experts, for a boot with an any-width program: one launch over
        # ``EXPERT_GROUP`` experts, each against a block of its routed rows (``x[G, R, H]``, ``sel[G]``), gathered from
        # the same E-stacked tensors. Blocks of ``EXPERT_PREFILL_M`` rows carry the experts routed more rows than the
        # slot width, blocks of the slot width the rest.
        if top_k and expert_slices > 1 and not transposed and None in widths and hasattr(expert_w, "blocks"):
            count = int(parts[1].gate_up_proj.shape[0])
            for rows in sorted({chunk, EXPERT_PREFILL_M} - {1}):
                one = _expert_examples(parts[1], rows, hidden, td, split_gate_up=bool(storage))
                stacked = [torch.zeros((EXPERT_GROUP, *one[0].shape), dtype=td), torch.zeros(EXPERT_GROUP, dtype=torch.int64)]
                stacked += [torch.zeros((count, *a.shape), dtype=a.dtype) for a in one[1:]]
                graph = trace_split(build_moe_slots_wrapper(expert_w, "blocks"), stacked, None)
                spell(f"expert-group{EXPERT_GROUP}x{rows}{suffix}", graph, (count,))

    def emit_halves(block, pre_w, post_w, suffix, members):
        """The ``pre`` and ``post`` twins of one attention layer at every serving width, scoped to ``members`` (the
        trunk layers the profile stands for; ``None`` keeps a twin out of the checkpoint spelling)."""
        # ``pre`` and ``post`` reference only attention/dense/shared-expert parameters. Calling
        # to_empty on the wrappers avoids materializing the packed routed-expert table that still
        # hangs off ``block.mlp`` (4.8 GiB for one Laguna layer).
        pre_w.to_empty(device="cpu").to(td)
        post_w.to_empty(device="cpu").to(td)
        # The classic seam carries ``[T, hidden]`` in and ``[T, num_heads·head_dim]`` attention out; a
        # hyper-connection layer carries its flattened residual streams and the attention sublayer's output.
        carrier, attn_width = hyper_connection_seam(block) or (hidden, _attention_query_layout(block.self_attn)[1])
        for name, m in buckets:
            # The symbolic program traces at the example width serving uses (8) and ties
            # axis-0 to a ``num_tokens`` Dim; a static twin traces at its bucket, no Dim.
            rows = 8 if m is None else m
            post_args = [torch.zeros(rows, attn_width, dtype=td), torch.zeros(rows, carrier, dtype=td)]
            post_names = ["attn_out", "residual"]
            if getattr(pre_w, "emits_gate", False):
                post_args.append(torch.zeros(rows, attn_width, dtype=td))
                post_names.append("gate")
            pre_args = [torch.zeros(rows, carrier, dtype=td)]
            pre_names = ["hidden"]
            if lora_rank is not None:
                from emmy.serving.lora import POST_PROJECTIONS, PRE_PROJECTIONS, weight_examples

                examples = weight_examples(block, lora_rank, td)
                pre_args += [torch.zeros(rows, 1, dtype=td)]
                pre_args += [tensor for projection in PRE_PROJECTIONS for tensor in examples[projection]]
                post_args += [torch.zeros(rows, 1, dtype=td)]
                post_args += [tensor for projection in POST_PROJECTIONS for tensor in examples[projection]]
                pre_names.append("lora_mask")
                post_names.append("lora_mask")
            halves = [
                ("pre", pre_w, pre_args, pre_names if m is None else None),
                (
                    "post",
                    post_w,
                    post_args,
                    post_names if m is None else None,
                ),
            ]
            for half, wrapper, example_args, argnames in halves:
                with torch.device("cpu"):
                    twin_name = f"{half}{name}{suffix}"
                    graphs[twin_name] = trace_split(wrapper, example_args, argnames)
                    if members is not None:
                        layer_scopes[twin_name] = members

    for layer_idx, block, suffix in layers:
        members = {i for i, signature in enumerate(signatures) if signature == signatures[layer_idx]}
        mixer = getattr(block, "linear_attn", None)
        if mixer is not None and hyper_connection_seam(block) is None:
            # A GDN state program exists at static widths only, and a padded token would corrupt the state, so the
            # runner serves any token count as a sum of static widths. Width 1 makes every count reachable, so a GDN
            # layer always has a width-1 twin and never an any-width one.
            static = sorted({rows for _name, rows in buckets if rows is not None} | {1})
            programs = [
                ("", build_gdn_state_wrapper(block), static),
                ("rows", build_gdn_state_wrapper(block, rows=True), range(1, verify_width + 1)),
            ]
            for kind, wrapper, widths in programs:
                wrapper.to_empty(device="cpu").to(td)
                for rows in widths:
                    args = [
                        torch.zeros(1, rows, hidden, dtype=td),
                        torch.zeros(1, mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim, dtype=torch.float32),
                        torch.zeros(1, mixer.conv_dim, mixer.conv_kernel_size, dtype=td),
                    ]
                    twin_name = f"gdn{rows}{kind}{suffix}"
                    graphs[twin_name] = trace_split(wrapper, args, None)
                    retarget_constants_to_model(graphs[twin_name], wrapper, block)
                    layer_scopes[twin_name] = members
            parts = moe_block_parts(block.mlp)
            if parts is not None:
                emit_experts(parts, build_moe_split_wrapper(block, split_gate_up=bool(storage))[2], suffix, members)
            continue
        parts = moe_block_parts(block.mlp)
        if lora_rank is not None and parts is not None:
            raise ValueError("LoRA serving twins currently require dense Llama layers")
        if parts is None:
            if lora_rank is None:
                pre_w, post_w = build_attention_split_wrapper(block)
            else:
                from emmy.serving.lora import build_lora_attention_split_wrapper

                pre_w, post_w = build_lora_attention_split_wrapper(block)
            expert_w = None
        else:
            pre_w, post_w, expert_w = build_moe_split_wrapper(block, split_gate_up=bool(storage))
        emit_halves(block, pre_w, post_w, suffix, members)
        if expert_w is not None:
            emit_experts(parts, expert_w, suffix, members)
    if verify_width and getattr(text, "mtp_num_hidden_layers", 0):
        norm = type(trunk.norm)
        with torch.device("cpu"):
            prologue = build_mtp_prologue(norm, hidden, text.rms_norm_eps).to(td)
            example = [torch.zeros(8, hidden, dtype=td), torch.zeros(8, hidden, dtype=td)]
            graphs["mtp-prologue-sym"] = trace_split(prologue, example, ["embeds", "hidden"])
        # A head the checkpoint keeps in the model dtype beside a coded trunk compiles its layer's programs dense:
        # the trunk's twins are spelled from the checkpoint and no longer carry it. Its layer is a full-attention
        # layer of the trunk's shape, without a layer scope, so the spelling below leaves it as traced.
        head = next((block for _i, block, _s in layers if getattr(block, "self_attn", None) is not None), None)
        if coded_weights and head is not None and moe_block_parts(head.mlp) is None and _dense_mtp_head(_weight_names(model, revision)):
            emit_halves(head, *build_attention_split_wrapper(head), "-mtp", None)
    if storage:
        graphs = _spell_coded_twins(graphs, storage, layer_scopes=layer_scopes)
    elif coded_weights:
        graphs = _spell_checkpoint_twins(graphs, model, revision, layer_scopes)
        # The output head serving keeps coded (``CodedHead``): one any-width program over its NVFP4 codes, spelled from
        # the checkpoint as the trunk's linears are.
        if nvfp4_head_stored(_weight_names(model, revision)):
            from emmy.compiler.loader.safetensors import _resolve_model_dir  # noqa: PLC0415

            checkpoint = str(_resolve_model_dir(model, revision))
            spec = Nvfp4HeadSpec.from_config(
                hidden_size=hidden, vocab_size=vocab, tensor_parallel_size=expert_slices, tied=tied, dtype=dtype, checkpoint=checkpoint
            )
            if spec is not None:
                graphs["head-sym"] = head_graph(spec)
    # The gather of a token-embedding table serving pages (``EMMY_GEN_EMBED_GPU`` below its page count).
    if embed_gpu is not None and embed_gpu < -(-vocab // EMBED_PAGE_ROWS) and not tied:
        graphs["embed-sym"] = embed_gather_graph(vocab, hidden, td)
    # The query and key norms and rope of the sparse attention the 1Cat fork hosts (Qwen3.8-Flash-Next), one program
    # for every such layer, whose weights are its inputs, at a rank's heads.
    if getattr(text, "model_type", None) in QWEN4_EXP_TEXT_TYPES:
        heads, kv_heads, head_dim = text.num_attention_heads, text.num_key_value_heads, text.head_dim
        rotary = int(head_dim * text.rope_parameters.get("partial_rotary_factor", 1.0))
        graphs["qk-norm-rope-sym"] = query_key_graph(
            heads // expert_slices, max(1, kv_heads // expert_slices), head_dim, rotary, text.max_position_embeddings, text.rms_norm_eps, td
        )[0]
    if images:
        from emmy.serving.vision_tower import tower_twins  # noqa: PLC0415

        graphs.update(tower_twins(cfg, dtype))
    return graphs


def _profile_layers(trunk, config) -> list[tuple[int, object, str]]:
    """One decoder layer per distinct serving structure.

    Historically twins distinguished only local vs global attention and kept the local profile's
    empty suffix plus ``-global``. Preserve those names for existing models. Architectures with
    heterogeneous MLP type or per-layer head counts (Laguna) get explicit, reviewable suffixes:
    ``-dense-full``, ``-sparse-sliding``, and ``-sparse-full`` for Laguna-S-2.1.
    """
    signatures = _layer_signatures(trunk, config)

    selected: list[tuple[int, tuple[str, str, int]]] = []
    seen = set()
    for i, signature in enumerate(signatures):
        if signature not in seen:
            seen.add(signature)
            selected.append((i, signature))

    rich = len({m for m, _a, _h in signatures}) > 1 or len({h for _m, _a, h in signatures}) > 1
    if not rich:
        out = []
        for i, (_mlp, attn, _heads) in selected:
            out.append((i, trunk.layers[i], "-global" if "full" in attn and any("full" not in a for _m, a, _h in signatures) else ""))
        return out

    pairs = [(m, _attention_label(a)) for m, a, _h in (sig for _i, sig in selected)]
    out = []
    for i, (mlp, attn, nheads) in selected:
        pair = (mlp, _attention_label(attn))
        suffix = f"-{pair[0]}-{pair[1]}"
        if pairs.count(pair) > 1:
            suffix += f"-h{nheads}"
        out.append((i, trunk.layers[i], suffix))
    return out


def _layer_signatures(trunk, config) -> list[tuple[str, str, int]]:
    """The construction-relevant per-layer fields that select a serving program."""
    from emmy.compiler.trace.huggingface import hyper_connection_seam, moe_block_parts  # noqa: PLC0415

    types = list(getattr(config, "layer_types", None) or [])
    mlp_types = list(getattr(config, "mlp_layer_types", None) or [])
    heads = list(getattr(config, "num_attention_heads_per_layer", None) or [])

    def at(values, i, default):
        return values[i] if i < len(values) else default

    out = []
    for i, block in enumerate(trunk.layers):
        if hyper_connection_seam(block) is not None:
            # The token mixer is the fork's and the router runs outside the twins, so every DeepSeek V4 layer
            # (sliding/HCA/CSA attention, hash/top-k router) and every Qwen4Exp layer (Gated DeltaNet or sparse
            # attention, with or without the n-gram PLE) compiles the same pre/post/expert programs: one profile.
            out.append(("sparse", "hyper_connection", 0))
            continue
        attn = at(types, i, "homogeneous")
        attention = getattr(block, "self_attn", None)
        if attention is None:
            mixer = getattr(block, "linear_attn", None)
            if mixer is not None:
                mlp = at(mlp_types, i, "sparse" if moe_block_parts(block.mlp) is not None else "dense")
                out.append((str(mlp), "linear_attention", int(mixer.num_v_heads)))
                continue
            raise NotImplementedError(
                f"serving twins: layer {i} ({type(block).__name__}, {attn}) has no self_attn; "
                "blocks whose token mixer is not attention (e.g. a gated delta net) have no serving program yet"
            )
        inferred_heads, _width = _attention_query_layout(attention)
        mlp = at(mlp_types, i, "sparse" if moe_block_parts(block.mlp) is not None else "dense")
        nheads = at(heads, i, inferred_heads)
        out.append((str(mlp), str(attn), int(nheads)))
    return out


def _attention_query_layout(attn) -> tuple[int, int]:
    """Return ``(num_heads, flattened query width)`` for a supported attention signature.

    Classic attention exposes one ``q_proj``. DeepSeek V4 instead exposes a low-rank
    ``q_a_proj`` / ``q_b_proj`` path and a single-head shared ``kv_proj``. Validate the
    complete shape relation before accepting the latter; a partial unfamiliar signature
    must fail instead of producing a plausible but wrong post-attention example tensor.
    """
    head_dim = getattr(attn, "head_dim", None)
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        raise NotImplementedError(f"serving twin attention {type(attn).__name__} requires a positive integer head_dim, got {head_dim!r}")

    q_proj = getattr(attn, "q_proj", None)
    if q_proj is not None:
        width = getattr(q_proj, "out_features", None)
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0 or width % head_dim:
            raise ValueError(
                f"serving twin attention {type(attn).__name__} q_proj width {width!r} is not a positive multiple of head_dim={head_dim}"
            )
        groups = getattr(attn, "num_key_value_groups", None)
        kv_width = getattr(getattr(attn, "k_proj", None), "out_features", None)
        if groups and kv_width and width == 2 * groups * kv_width:
            width //= 2  # the other half is the per-query output gate carried by the pre wrapper
        num_heads = width // head_dim
        declared = getattr(attn, "num_heads", None)
        if declared is not None and declared != num_heads:
            raise ValueError(
                f"serving twin attention {type(attn).__name__} declares num_heads={declared!r} but q_proj/head_dim imply {num_heads}"
            )
        return num_heads, width

    deepseek_fields = ("q_a_proj", "q_a_norm", "q_b_proj", "q_b_norm", "kv_proj", "kv_norm", "o_a_proj", "o_b_proj")
    if not all(getattr(attn, field, None) is not None for field in deepseek_fields):
        raise NotImplementedError(
            f"serving twin attention {type(attn).__name__} has neither q_proj nor the complete DeepSeek low-rank query/shared-KV signature"
        )
    num_heads = getattr(attn, "num_heads", None)
    if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
        raise ValueError(f"serving twin DeepSeek attention requires positive integer num_heads, got {num_heads!r}")
    width = getattr(attn.q_b_proj, "out_features", None)
    kv_width = getattr(attn.kv_proj, "out_features", None)
    if width != num_heads * head_dim or kv_width != head_dim:
        raise ValueError(
            f"serving twin DeepSeek attention shape mismatch: q_b_proj={width!r}, kv_proj={kv_width!r}, "
            f"num_heads={num_heads}, head_dim={head_dim}"
        )
    return num_heads, width


def _attention_label(layer_type: str) -> str:
    return layer_type.removesuffix("_attention").replace("_", "-")


def _expert_examples(experts, rows: int, hidden: int, dtype, *, split_gate_up: bool):
    """Shape-only forward arguments for one routed expert; no packed expert is materialized."""
    import torch  # noqa: PLC0415

    from emmy.compiler.trace.huggingface import moe_expert_layout  # noqa: PLC0415

    gate_up = tuple(int(d) for d in experts.gate_up_proj.shape[1:])
    down = tuple(int(d) for d in experts.down_proj.shape[1:])
    args = [torch.zeros(rows, hidden, dtype=dtype)]
    if split_gate_up:
        if gate_up[0] % 2:
            raise ValueError(f"coded expert gate/up output dimension must be even, got {gate_up}")
        args += [torch.zeros((gate_up[0] // 2, gate_up[1]), dtype=dtype) for _ in range(2)]
    else:
        args.append(torch.zeros(gate_up, dtype=dtype))
    args.append(torch.zeros(down, dtype=dtype))
    _transposed, _interleaved, has_bias = moe_expert_layout(experts)
    if has_bias:
        args += [
            torch.zeros(tuple(experts.gate_up_proj_bias.shape[1:]), dtype=dtype),
            torch.zeros(tuple(experts.down_proj_bias.shape[1:]), dtype=dtype),
        ]
    return args


def _spell_fp8_expert_twins(name: str, graph: Graph, profile, layers: set[int]) -> dict[str, Graph]:
    """The fp8 routed-expert twins of one profile, weight-free.

    Serving spells the expert program from the per-layer store (``spell_quantized_inputs`` with
    the store's bits + scale shapes); the golden must record that program, not the f16 GEMM
    the trace promised. ``name@<fmt>`` carries ``w_gate_up`` / ``w_down`` as fp8 bits with the
    block scales the config's ``weight_block_size`` tiles over the traced weight shapes, for
    the layers the quantizer converted; the plain ``name`` stays beside it when any layer of the
    profile kept its experts unquantized (Laguna's last four layers deploy f16). ``profile`` is
    :func:`loader.quant.fp8_weight_profile`'s reading of the config."""
    from emmy.compiler.loader.quant import _is_skipped, spell_quantized_inputs  # noqa: PLC0415

    fmt, block, patterns = profile
    coded = {i for i in layers if not _is_skipped(f"model.layers.{i}.mlp.experts.weight", patterns)}
    out: dict[str, Graph] = {}
    if coded:
        specs = {}
        for inp in ("w_gate_up", "w_down"):
            *lead, n, k = (int(d.as_static()) for d in graph.nodes[inp].output.shape)  # lead: a stacked expert axis
            specs[inp] = (fmt, (*lead, *((1, 1) if block is None else (-(-n // block[0]), -(-k // block[1])))), "f32")
        spelled = graph.copy()
        spell_quantized_inputs(spelled, specs)
        out[f"{name}@{fmt}"] = spelled
    if layers - coded:
        out[name] = graph
    return out


def _spell_nvfp4_expert_twins(name: str, graph: Graph, patterns: list[str], layers: set[int], transposed: bool) -> dict[str, Graph]:
    """The NVFP4 routed-expert twin derived from logical input shapes, weight-only.

    Serving binds each expert's packed e2m1 pairs, e4m3 block scales and one global scale per row
    (:func:`~emmy.compiler.loader.quant.spell_nvfp4_inputs`), and the activations stay in the model dtype: the
    checkpoint's static input scales are not read, as the 1Cat fork's V100 NVFP4 experts do not read them."""
    from emmy.compiler.loader.quant import NVFP4_BLOCK, _is_skipped, spell_nvfp4_inputs  # noqa: PLC0415

    if transposed:
        raise NotImplementedError(f"NVFP4 expert twin {name!r}: only the F.linear (out, in) expert layout is spelled")
    coded = {i for i in layers if not _is_skipped(f"model.layers.{i}.mlp.experts.weight", patterns)}
    if skipped := layers - coded:
        raise NotImplementedError(
            f"NVFP4 serving requires every routed-expert layer in profile {name!r} to stay compressed; "
            f"quantization skip patterns exclude layer(s) {sorted(skipped)}"
        )
    specs = {}
    for inp in ("w_gate_up", "w_down"):
        *lead, n, k = (int(d.as_static()) for d in graph.nodes[inp].output.shape)  # lead: a stacked expert axis
        specs[inp] = ((*lead, n, k // 2), (*lead, n, k // NVFP4_BLOCK))
    spelled = graph.copy()
    spell_nvfp4_inputs(spelled, specs)
    return {f"{name}@nvfp4": spelled}


def _spell_mxfp4_expert_twins(name: str, graph: Graph, patterns: list[str], layers: set[int], transposed: bool) -> dict[str, Graph]:
    """The native MXFP4 routed-expert twin derived from logical input shapes.

    ``transposed`` is the experts module's weight layout: the stored blocks are always
    ``(out, in/32, 16)``, but the traced placeholder is ``(in, out)`` only for the ``x @ W``
    layout — the ``F.linear`` orientation traces the stored one."""
    from emmy.compiler.loader.quant import _is_skipped, spell_mxfp4_inputs  # noqa: PLC0415

    coded = {i for i in layers if not _is_skipped(f"model.layers.{i}.mlp.experts.gate_up_proj_blocks", patterns)}
    if skipped := layers - coded:
        raise NotImplementedError(
            f"native MXFP4 serving requires every routed-expert layer in profile {name!r} to stay compressed; "
            f"quantization skip patterns exclude layer(s) {sorted(skipped)}"
        )
    specs = {}
    for inp in ("w_gate_up", "w_down"):
        *lead, a, b = (int(d.as_static()) for d in graph.nodes[inp].output.shape)  # lead: a stacked expert axis
        k, n = (a, b) if transposed else (b, a)
        if k % 32:
            raise ValueError(f"MXFP4 expert input {inp!r} has input width {k}, not divisible by 32")
        specs[inp] = ((*lead, n, k // 32, 16), (*lead, n, k // 32))
    spelled = graph.copy()
    spell_mxfp4_inputs(spelled, specs, transposed=transposed)
    return {f"{name}@mxfp4": spelled}


def _spell_expert_twins(name: str, graph: Graph, storage: dict, *, lead: tuple[int, ...] = ()) -> dict[str, Graph]:
    """Spell each distinct EXL3 routed-expert allocation profile into input-sourced twins. ``lead`` is the stacked
    expert axis of the slots twin, which every expert's codes carry ahead of their own shape."""
    from emmy.compiler.loader.quant import spell_trellis_inputs  # noqa: PLC0415

    groups: dict[tuple[str, int, int], dict[str, str]] = {}
    for base in storage:
        head, sep, rest = base.partition(".layers.")
        fields = rest.split(".")
        if not sep or len(fields) < 5 or not fields[0].isdigit() or fields[1:3] != ["mlp", "experts"] or not fields[3].isdigit():
            continue
        proj = fields[4]
        if proj in {"gate_proj", "up_proj", "down_proj"}:
            groups.setdefault((head, int(fields[0]), int(fields[3])), {})[proj] = base

    out: dict[str, Graph] = {}
    seen = set()
    for modules in groups.values():
        if set(modules) != {"gate_proj", "up_proj", "down_proj"}:
            continue
        specs = {}
        profile = []
        for inp, proj in (("w_gate", "gate_proj"), ("w_up", "up_proj"), ("w_down", "down_proj")):
            base = modules[proj]
            args = _spell_args(base, storage[base])
            specs[inp] = (args["cb"], (*lead, *args["shapes"]["trellis"]))
            profile.append((inp, int(storage[base]["bits_per_weight"]), specs[inp]))
        frozen = tuple(profile)
        if frozen in seen:
            continue
        candidate = graph.copy()
        try:
            spell_trellis_inputs(candidate, specs)
        except ValueError:
            continue  # a different expert width/layout; another structural twin owns it
        seen.add(frozen)
        rates = "-".join(str(b) for b in sorted({bits for _inp, bits, _spec in profile}))
        out[f"{name}@b{rates}"] = candidate
    if not out:
        raise ValueError(f"no coded routed-expert allocation matches serving twin {name!r}")
    return out


def _spell_coded_twins(graphs: dict[str, Graph], storage: dict, *, layer_scopes: dict[str, set[int]] | None = None) -> dict[str, Graph]:
    """Replace every twin holding coded weights by its spelled forms, one per rate profile.

    A twin traces ONE representative decoder layer, and its constant paths are wrapper-relative
    and partly flattened (``q_proj.weight`` for the checkpoint's ``…self_attn.q_proj``), so a
    module is matched to a checkpoint entry by dotted-suffix within one layer. Each layer then
    offers one candidate allocation; distinct allocations are distinct kernels now that the rate
    keys, so each is emitted, suffixed with its rates (``pre32@b4`` / ``pre32@b3``). Twins with
    no coded weight pass through untouched under their original name."""
    by_layer = _layers(storage)
    out: dict[str, Graph] = {}
    for name, graph in graphs.items():
        spelled = _spell_one(graph, storage, by_layer, allowed_layers=None if layer_scopes is None else layer_scopes.get(name))
        out.update({f"{name}@b{rates}": g for rates, g in spelled.items()} if spelled else {name: graph})
    return out


def _weight_names(model: str, revision: str | None) -> list[str]:
    """The checkpoint's tensor names from its weight index, fetching no shard; a single-file checkpoint is read whole."""
    from emmy.compiler.loader.safetensors import _build_index, _resolve_model_dir, checkpoint_weight_names  # noqa: PLC0415

    names = checkpoint_weight_names(model, revision)
    return list(_build_index(_resolve_model_dir(model, revision))) if names is None else names


def _dense_mtp_head(names) -> bool:
    """Whether a checkpoint stores its multi-token-prediction head in the model dtype: each of its tensors is a plain
    weight or bias, with no scale or packed-code sibling (NVIDIA's NVFP4 Qwen3.8 leaves ``mtp*`` out of its
    quantization)."""
    from emmy.compiler.trace.huggingface import is_mtp_key  # noqa: PLC0415

    head = [name for name in names if is_mtp_key(name)]
    return bool(head) and all(name.endswith((".weight", ".bias")) for name in head)


def _spell_checkpoint_twins(
    graphs: dict[str, Graph], model: str, revision: str | None, layer_scopes: dict[str, set[int]]
) -> dict[str, Graph]:
    """Replace every twin holding checkpoint-coded trunk weights by the program the checkpoint
    declares over them (``pre32@nvfp4``, ``pre32@fp8``, ``gdn32@ct-int4``), leaving a twin with no such
    weight untouched under its original name.

    The transferable form is the whole point: tuning evidence reaches serving only when the twin's
    kernels have serving's identities, so this runs the SAME spellers on the SAME checkpoint that
    ``gen_runner._compile_split``'s stamp runs, in that order — the coded weights first
    (``spell_quantized_constants``: NVFP4's packed bits, e4m3 block scales and tensor scale, FP8's
    bits and scale, or a packed-int4 family's nibble words, zero points and group scales), then the
    activation half the checkpoint's calibration declares
    (``spell_static_fp4_activations``: a ``to_f4e2m1`` encode ahead of each marked linear;
    ``spell_static_fp8_activations``: an FP8 encode at the stored per-linear scale).
    ``spell_trellis_constants``, the stamp's last speller, is EXL3's and this lane reaches it
    through :func:`_spell_coded_twins`.

    Those spellers address a checkpoint key, while a twin's constants are wrapper-relative
    (``q_proj.weight`` for ``model.layers.0.self_attn.q_proj.weight``), so each constant is first
    re-addressed by dotted-suffix within one layer — the same pairing :func:`_spell_coded_twins`
    makes, and the same re-addressing ``_compile_split`` does off parameter identity.

    Unlike the EXL3 lane, no rate multiplies the twins: each of these formats codes every weight at
    one rate. The layer whose keys are read is the profile's representative (its lowest member —
    :func:`_profile_layers` selects each signature's first layer), which is also where the
    recorded program's activation-quantize sharing comes from: consumers reading one activation
    share a quantize when their stored scale values are equal, and a checkpoint is free to
    calibrate one layer's fused q/k/v group differently from another's.

    The re-addressing needs only the checkpoint's weight index, so the shards are fetched only when some twin reads
    a weight stored with its scales. A checkpoint that codes its routed experts alone (Qwen3.8-Flash-Next's NVFP4)
    leaves every trunk twin as traced and is never downloaded here: its expert twins spell from logical shapes."""
    from emmy.compiler.loader.quant import (  # noqa: PLC0415
        PACKED_INT4_LAYOUTS,
        _packed_int4_config,
        is_nvfp4_checkpoint,
        spell_quantized_constants,
        spell_static_fp4_activations,
        spell_static_fp8_activations,
    )
    from emmy.compiler.loader.safetensors import _resolve_model_dir  # noqa: PLC0415

    names = _weight_names(model, revision)
    present = set(names)
    # A packed-int4 checkpoint stores no plain ``.weight``: its ``qweight`` / ``weight_packed`` leaf stands for it.
    packed = tuple("." + layout.leaves[0] for layout in PACKED_INT4_LAYOUTS)
    weights = {next((n[: -len(leaf)] + ".weight" for leaf in packed if n.endswith(leaf)), n) for n in names}
    by_layer = dict(_layers(_trunk_names(weights)))
    readdressed: dict[str, Graph] = {}
    for name, graph in graphs.items():
        members = layer_scopes.get(name)
        keys = by_layer.get(min(members)) if members else None
        if keys is None:
            continue  # a routed-expert twin, whose weights are program INPUTS, not constants
        spelled, coded = graph.copy(), False
        for nid, op in list(spelled.loadable_constants()):
            if op.source_path and (key := _match(keys, op.source_path)):
                spelled.nodes[nid].op = replace(op, source_path=key)
                coded |= key not in present or f"{key}_scale" in present or f"{key}_scale_inv" in present
        if coded:
            readdressed[name] = spelled
    if not readdressed:
        return graphs
    model_dir = _resolve_model_dir(model, revision)
    if (packed4 := _packed_int4_config(model_dir)) is not None:
        suffix = packed4[1].name
    else:
        suffix = "nvfp4" if is_nvfp4_checkpoint(model_dir) else "fp8"
    out: dict[str, Graph] = {}
    for name, graph in graphs.items():
        spelled = readdressed.get(name)
        if spelled is None or not spell_quantized_constants(spelled, str(model_dir)):
            out[name] = graph
            continue
        spell_static_fp4_activations(spelled, str(model_dir))
        spell_static_fp8_activations(spelled, str(model_dir))
        out[f"{name}@{suffix}"] = spelled
    return out


def _trunk_names(names) -> list[str]:
    """The ``names`` under the decoder trunk: the ``<head>.layers.N`` stack with the most layers.

    A checkpoint may carry a second stack whose layer numbers collide with the trunk's, such as Qwen3.5's
    multi-token-prediction head (``mtp.layers.0`` beside ``model.language_model.layers.0``). Twins trace
    trunk layers only, so pairing a twin with the other stack's keys would spell the wrong program. An MTP
    head is never the trunk, whatever its layer count; between other stacks a tie names no trunk."""
    from emmy.compiler.trace.huggingface import is_mtp_key  # noqa: PLC0415

    stacks: dict[str, set[str]] = {}
    for name in names:
        head, sep, rest = name.partition(".layers.")
        idx = rest.split(".", 1)[0]
        if sep and idx.isdigit() and not is_mtp_key(name):
            stacks.setdefault(head, set()).add(idx)
    trunk = max(stacks, key=lambda head: len(stacks[head]), default=None)
    if [len(layers) for layers in stacks.values()].count(len(stacks.get(trunk, ()))) > 1:
        raise ValueError(f"no single decoder trunk among the checkpoint's layer stacks {sorted(stacks)}")
    return [name for name in names if trunk is not None and name.startswith(f"{trunk}.layers.")]


def _layers(names) -> list[tuple[int, list[str]]]:
    """The checkpoint tensor (or coded module) ``names`` grouped by decoder layer, in layer order
    (a string sort would run ``layers.10`` before ``layers.2``, so the first profile would not be
    layer 0's)."""
    groups: dict[tuple, list[str]] = {}
    for name in names:
        head, sep, rest = name.partition(".layers.")
        idx = rest.split(".", 1)[0]
        if sep and idx.isdigit():
            groups.setdefault((head, int(idx)), []).append(name)
    return [(key[1], groups[key]) for key in sorted(groups)]


def _spell_one(
    graph: Graph, storage: dict, by_layer: list[tuple[int, list[str]]], *, allowed_layers: set[int] | None = None
) -> dict[str, Graph]:
    """``{rate label: spelled copy}`` for one twin — empty when it holds no coded weight."""
    from emmy.compiler.loader.quant import _spell_trellis_linear  # noqa: PLC0415

    weights = {op.source_path[: -len(".weight")]: nid for nid, op in graph.loadable_constants() if _is_weight(op)}
    out: dict[str, Graph] = {}
    seen: set[tuple] = set()
    for layer_idx, names in by_layer:
        if allowed_layers is not None and layer_idx not in allowed_layers:
            continue
        matched = {mod: base for mod in weights if (base := _match(names, mod))}
        # A suffix may exist on a structurally different profile (Laguna full-attention q/o
        # projections have different N/K from its sliding layers). Never emit a partially coded
        # twin: every matched module must reproduce the traced logical weight shape.
        if any(not _storage_matches_weight(storage[base], graph.nodes[weights[mod]].op) for mod, base in matched.items()):
            continue
        hits = matched
        profile = tuple(sorted((mod, int(storage[base]["bits_per_weight"])) for mod, base in hits.items()))
        if not profile or profile in seen:
            continue
        seen.add(profile)
        g = graph.copy()
        for mod, base in hits.items():
            _spell_trellis_linear(g, weights[mod], **_spell_args(base, storage[base]))
        out["-".join(str(b) for b in sorted({b for _, b in profile}))] = g
    return out


def _storage_matches_weight(entry: dict, op) -> bool:
    shape = tuple(int(d) for d in (op.source_shape or ()))
    if len(shape) != 2:
        return False
    n, k = shape
    stored = entry["stored_tensors"]
    base = next(iter(stored)).rsplit(".", 1)[0]
    suh = tuple(stored[f"{base}.suh"]["shape"])
    svh = tuple(stored[f"{base}.svh"]["shape"])
    return suh == (-(-k // 128) * 128,) and svh == (-(-n // 128) * 128,)


def _match(names: list[str], mod: str) -> str | None:
    """The one module in this layer whose checkpoint name ends with the traced module path
    ``mod`` — ``mlp.gate_proj`` hits the dense MLP and never ``mlp.experts.3.gate_proj``. An
    ambiguous suffix names no module: guessing there would spell the wrong rate."""

    # Original Laguna checkpoints use ``shared_expert`` while built-in Transformers exposes
    # ``shared_experts``. Match through that load-boundary alias without changing provenance.
    def canonical(name: str) -> str:
        return name.replace(".shared_expert.", ".shared_experts.")

    hits = [name for name in names if canonical(name).endswith("." + canonical(mod))]
    return hits[0] if len(hits) == 1 else None


def _is_weight(op) -> bool:
    return bool(op.source_path) and op.source_path.endswith(".weight")


def _spell_args(base: str, entry: dict) -> dict:
    """``base`` / ``cb`` / ``shapes`` for one coded module, read off ``tensor_storage`` — the
    same three arguments the checkpoint-driven speller derives from the safetensors index."""
    stored = entry["stored_tensors"]
    return {
        "base": base,
        # Marker-sibling PRESENCE selects the codebook, exactly as ``quant._exl3_codebook`` reads
        # it off the index; the stored values are never read.
        "cb": 1 if f"{base}.mcg" in stored else 2 if f"{base}.mul1" in stored else 0,
        "shapes": {leaf: tuple(stored[f"{base}.{leaf}"]["shape"]) for leaf in ("trellis", "suh", "svh")},
    }
