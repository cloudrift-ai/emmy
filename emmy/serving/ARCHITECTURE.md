# emmy.serving — vLLM out-of-tree embedding plugin

Serve an embedding model (Qwen3-Embedding family) with vLLM's serving shell — OpenAI `/v1/embeddings`, tokenizer,
scheduler, pooling — while the transformer trunk runs on emmy-compiled CUDA kernels. The point is a clean A/B
inside one serving stack: stock vLLM kernels vs emmy kernels, same API, same batching, same pooler.

```
vllm serve Qwen/Qwen3-Embedding-0.6B --runner pooling --enforce-eager \
  --max-model-len 4096 --hf-overrides '{"architectures":["EmmyEmbedModel"]}'
```

`emmy serve` (`commands/serve.py`) wraps that boilerplate: `emmy serve <model> [vllm flags...]`, with
`--stock` for the raw-vLLM baseline at the same max-model-len, and `--bench` for a one-shot start → `/health` →
`vllm bench serve --backend openai-embeddings` → results → shutdown cycle.

Requires the `serving` extra (`pip install -e ".[compile,serving]"`) and the runtime extension `make setup` builds.
vLLM discovers the plugin through the
`vllm.general_plugins` entry point (`emmy.serving:register` in pyproject.toml), which registers
`EmmyEmbedModel` by lazy string path; `--hf-overrides` swaps the served repo's `architectures` to it, so the
checkpoint, tokenizer, and sentence-transformers pooling config still come from the original HF repo.

The opt-in native text server is a separate consumer of the Rust execution runtime. Its preparation and launcher
contract lives in [native/ARCHITECTURE.md](native/ARCHITECTURE.md); vLLM remains this integration's default.

## Module map

- `__init__.py` — `register()`, the entry-point hook. Never imports vllm/torch at module level. Besides registering
  the model classes it calls `ensure_plugin_logging()` (`emmy/logging_setup.py`): under a bare vLLM entrypoint
  nothing handles emmy's INFO records, which would silence the runners' boot/pack lines in `docker logs` — the
  gemma4 image's verify gate greps the "pack hit" line there (no-op when logging is already configured, e.g. the
  `emmy` CLI).
- `vllm_model.py` — `EmmyEmbedModel` (the only module importing vllm). An `nn.Module` with **no parameters**:
  `is_pooling_model = True`, `IsAttentionFree` (no vLLM `Attention` layers → V1 builds an empty KV-cache spec),
  `attn_type = "encoder_only"` (vLLM disables chunked prefill → every request reaches `forward` whole),
  `pooler = DispatchPooler.for_embedding(...)` (last-token pooling + L2 normalize + matryoshka — identical to stock
  Qwen3-Embedding serving), stub `embed_input_ids`, no-op `load_weights` (the runner loads the checkpoint itself; not
  consuming the iterator skips reading the safetensors). `forward` keeps everything **on-device**: it clamps + casts
  the packed ids to int64 on the GPU, slices each span straight into the runner (torch tensors, no `.cpu()`/numpy), and
  `torch.cat`s the torch results back. The only host touch is a small `positions.cpu()` to find span boundaries for
  `split_spans` (a `(num_tokens,)` int vector). With `batch_cap > 1` it hands all spans to
  `runner.forward_hidden_states_batched` (one padded batched forward) instead of looping per span.
- `runner.py` — `EmmyForwardRunner`. At engine start: load the `AutoModel` **trunk** (hidden states out — no
  lm_head), `build_full_model_wrapper(dynamic=True)`, trace with the canonical 4-spec dynamic seq_len
  (`seq_len@input_ids:1`, `@attention_mask:2`, `@attention_mask:3`, `@position_ids:1`), compile through `CudaBackend`
  (greedy fork picks from the measured evidence, then the prior), bind weights as graph
  constants (`named_parameters` + `named_buffers`, `remove_duplicate=False`, in the traced dtype), and build ONE
  `CompiledProgram` over a buffer set sized at **`max_seq_len`** (`--max-model-len`). Per
  sequence (`forward_hidden_states`) it takes a **1-D int torch CUDA tensor** and returns an `(S, hidden)` **torch CUDA
  tensor** — no host round-trip. It binds the program to torch's current stream (`on_stream`), then: size the
  launch grids to S (`set_sym_values`), copy ids / **device-built** causal mask / position_ids into the buffers'
  contiguous **prefix** device-to-device (`upload_prefix_device`, torch tensors in), **capture-or-reuse** the
  whole-program CUDA graph for this S, **replay** it — one host launch instead of the ~hundreds the uncaptured loop
  issues — and hand the output buffer's real-S prefix back as a torch view (`output_prefix_device`, cloned because the
  shared buffer is reused next request; the program's memory IS torch tensors the runtime borrows). The causal mask is
  built once per S as a device tensor (the device twin of `_causal_mask_np`) and reused. Captured graphs are cached per
  seq_len (bounded LRU);
  each is captured at its EXACT S so every kernel runs at its exact grid — no oversized-grid masking (a single
  capacity-baked graph for all S is **not** viable: several symbolic-M kernels do illegal reads at an oversized grid,
  the swizzle decode + staged loads among them). See `compiler/backend/cuda/ARCHITECTURE.md`
  → repeated execution + captured replay. The pooling trunk supports fp16 and fp32. It still maps a BF16 vLLM dtype
  to fp16 with a warning. The generative trunk accepts explicit BF16: its host arrays carry encoded `uint16` bits,
  its device buffers expose `torch.bfloat16`, and its default remains fp16.
  With `EMMY_SERVING_BATCHED=1` (`config.serving_batched`) the symbolic-seq trace bakes the batch extent at
  `max_num_seqs` and `forward_hidden_states_batched` runs each step as one batched forward padded to the step's
  longest sequence; `EMMY_SERVING_STATIC=1` (`config.serving_static`) instead traces a **fully-static**
  `(max_num_seqs, max_seq_len)` graph (no dynamic_shapes) — see "Batched modes" below.
- `packed.py` — `split_spans(positions, max_seq_len)`: vLLM V1 hands pooling models one packed `(num_tokens,)` tensor
  with per-request 0-based positions; spans split at `positions == 0`. Hardened for `_dummy_run`'s garbage profiling
  batches (index 0 always opens a span; overlong spans are chopped).
- `roofline.py` — **boot roofline audit**. `EmmyGenRunner.from_model` event-times each STATIC twin (one layer per
  attention class; symbolic programs skipped — they sit at capacity shape at boot) against the higher of two floors:
  the **weight-streaming floor** (`weight_bytes / dram_bw`, bandwidth self-calibrated with a D2D copy) and the
  **compute floor** (`2 · weight_elems · m_tokens / matmul_flops`, throughput self-calibrated with an f16 cublas
  GEMM through torch — no per-card table for either). At m1 decode the weight floor binds; at chunk-prefill widths
  the compute floor dominates by an order of magnitude — auditing against the weight floor alone misread healthy
  gemma-4-12B m4096 chunk twins as 24–29x misses (2026-08-12 5090 re-baseline; ~1.4–1.5x against the compute floor).
  `weight_bytes` counts bound constants PLUS the weight INPUTS a program takes per launch: a MoE expert program
  binds no weights at all (its per-expert slices arrive as inputs), so a constants-only floor would be zero and
  audit nothing. A floor under `MIN_FLOOR_US` is still skipped as timer noise, which at low bit rates an expert
  launch can be — a 2.25 bpw GLM expert streams ~4 MB — so read the expert tiers' silence as "below the noise
  floor", not "clean".
  Logs a loud WARNING naming any program >10x over it. Conservative by construction
  (each floor is a true lower bound for its regime, both calibrations undershoot peak, quantized weights only
  underestimate the compute floor, and FAST_MATH kernels can only sit *under* the f32-acc-calibrated compute floor),
  advisory only (never raises, never blocks boot). A measurement failure is swallowed to debug, but an unusable
  `EMMY_GPU_LOCK` path is not — taking the lock is setup, not measurement, so that WARNs and an environment fault
  never reads as a clean audit. The one exception is a program that never finishes: its warmup runs under the
  runtime's hung-kernel watchdog, and a launch that misses it stays resident on the card, where every later CUDA
  call waits behind it — vLLM's own unwinding included. The audit names the program on stderr and ends the process,
  as `emmy run` does, instead of hanging with nothing in the log (a Qwen3.8-Flash-Next post program no row had
  measured did not finish one run in 30 minutes, 2026-10-17). Born from the 2026-07-29 TinyLlama/4080 incident: a cold deploy
  served a fused-norm kernel ~150x off the floor (54x TPOT gap) with zero boot-time signal.
  Under strict evidence, read a flagged program as a recording gap first: a fork with one measured row deploys
  that row however slow. DeepSeek V4's single-token pre program ran 29.7 s per layer on its only row until a cut
  route was recorded, with no compiler capability missing; list the program's rows before suspecting the compiler.
  **Two structural blind spots, and a compressed model lands in both.** The audit times ONE layer per attention
  class, and `MIN_FLOOR_US` drops anything whose weights stream in under 20 µs — so on GLM-4.5-Air at 2.25 bpw it
  reports on layer 0 alone, and layer 0 is the model's only DENSE layer (it clears the floor only because the
  quantizer left its `o_proj` uncoded at fp16, 100 MB). Every one of the 45 MoE layers, and the expert programs,
  sit under the floor and are silent. In the 2026-08-08 golden sweep the one flagged program was 18x over and the
  UNREPORTED representative MoE layer was 77x — so on a low-bit model treat a quiet audit as no information, and
  measure the twins directly (`_Program.program.iter_once()` gives the per-kernel split).
  **A LOUD audit is also no information about where the time is**, which the 2026-08-09 prefill round settled: the
  ratio ranks a program by how far it sits above its own floor, and the biggest floor belongs to the least
  representative program. GLM-4.5-Air's one boot flag, `L0.post.chunk.m512` at 46x, is **0.15 % of a 512-token
  prefill step**; 85 % of that step's GPU time is in the routed-expert programs, which the audit cannot even build a
  twin for. Rank by measured cost, not by ratio-over-floor, when deciding what to tune.
- **Routed input-slice usage histogram.** `EMMY_GEN_ROUTING_HISTOGRAM_INTERVAL=N` adds one persistent int64 counter per
  layer and routed-expert input slice, then emits the cumulative selection counts as compact JSON every `N`
  uncaptured `EmmyGenModel` forwards. The counter update is a device-side `scatter_add_` at the router boundary, so
  whole-step CUDA-graph capture records it and every decode replay contributes without a host synchronization. The
  capture-time execution is discarded before the first uncaptured boundary snapshot; subsequent graph replays remain
  counted. A snapshot runs before an uncaptured forward, so a short probe can delimit the workload that preceded it.
  Counts are routed rows, not kernel launches: a prefill step can select the same slice for many rows while loading
  its weights once for that grouped dispatch. The feature is off by default and intended to measure whether a
  persistent input-slice residency policy has enough skew to justify moving cold weights out of GPU memory.
- `sampling.py` — **no vLLM, no CUDA**. Pure-numpy token sampling (`Sampler`: greedy / temperature / top-k / top-p) +
  `apply_chat_template` (delegates to the HF tokenizer). Used by the standalone **generation oracle**
  (`commands/generate.py`) — `emmy generate`'s host loop re-runs the whole fp16 prefix each step on the CUDA
  backend and samples with this. The generative *vLLM plugin* (`EmmyGenModel`) builds on this oracle.
- `twins.py` — **weight-free serving-twin capture**. Builds a trimmed random-init skeleton from a model's
  `config.json` alone (no checkpoint download — a trace never reads a weight value; `layer_types` collapses to one
  local + one `full_attention` layer, the vocab shrinks to a stub) and traces the `pre`/`post` twins through the same
  `build_attention_split_wrapper` / `trace_split` path serving uses. Backs the file-scoped `emmy eval golden
  --golden GOLDEN_FILE --serving-config PATH` release audit and serving-image gate.
  The audit traces under the installed Transformers, and the version changes what a GDN layer traces to: 5.14.1 and
  5.19 differ in the query/key norm (FP32, in another layout) and a divide by sqrt(128). The serving image installs the
  compile pin's 5.19 over the stock vLLM image's own, so run the audit under the pin. A version mismatch has reported
  GDN twins broken that serving ran: an audit under 5.19 against programs traced under 5.14.1.
  Static linear-attention profiles additionally capture `gdn<width>` programs with explicit matrix state and
  convolution history inputs and outputs. Each uses the installed block forward and can hand its returned state
  from prefill into decode. Parameter identity retargets wrapper paths to the underlying block before checkpoint
  spelling, including NVFP4. A GDN program has no symbolic form. Padding would also corrupt its recurrent state. So
  capture traces a GDN layer at the decode and prefill buckets plus width 1; together these widths cover every token
  count. The `emmy eval golden` audit therefore expects `gdn1` rows in every lane (each set of widths compiled under one
  `FAST_MATH` setting). Twins trace in the data type of the `--dtype` flag in the serving config's
  `SERVE_EXTRA_ARGS`, because buffer types are part of a kernel's identity; when it names none, the plugin's twins
  take FP16 (`release.PLUGIN_DTYPE`, what `emmy serve` passes vLLM) and native's the checkpoint's. Checkpoint spelling
  matches constants only against the layer stack with the most layers (the decoder trunk). It never takes a
  multi-token-prediction layer numbered like a trunk layer for a trunk layer, whatever the head's layer count. A tie
  between two other stacks is refused: a pick by iteration order would name the twins differently in each process.
  A config that serves images adds the vision tower's twins (`tower1024-post`, `vision_tower.py` below).
  `EmmyGenRunner` builds the same GDN programs for serving (see `gen_runner.py` below). Native HTTP request dispatch
  does not run them: it lacks allocation, reset and scheduling of the recurrent state.
  A config with `SERVE_NATIVE=1` also carries native generation's own programs (`native_twins`), which native
  preparation traces without compiling them (`native/prepare.trace_programs`) at the checkpoint's window, attention's
  symbolic, in the config's dtype and KV cache dtype (`--kv-cache-dtype` in `SERVE_EXTRA_ARGS`), at the config's
  decode and prefill widths and under its expert and embedding budgets (`SERVE_EXPERTS_GPU`, `SERVE_EMBED_GPU`, the
  boot's `EMMY_GEN_EXPERTS_GPU` and `EMMY_GEN_EMBED_GPU`, which decide whether those programs
  read paged inputs), one per kind, width and shape: `router1-native`, `rope64-native` and the like. Under
  `--speculative-config` they include the verify step's, at its rows, with the checkpoint's multi-token-prediction
  head drafting (`accept3-native`, `pick3-native`, `attend3-native`, `unfold3-native`). Native's trunk is the plugin's
  twins at those widths, and so is the drafter's prologue and layer, so they are not among them. A config that names
  a wider chunk for native alone (`SERVE_NATIVE_PREFILL`, native's `--prefill-size`) adds native's programs at it and
  the trunk's static twins at it, as rows of the server's lane; the plugin's chunk stays a width of both. Each is reached at its own width in
  the one lane the server runs (`SERVE_ENV`'s `EMMY_FAST_MATH`, standard by default), since native preparation
  compiles in one regime, and each has a layout scope of its own, since native preparation compiles every one of its
  own programs alone. Unlike the other twins they read the checkpoint, as native preparation traces the loaded model.
  A config that also answers images adds native's image path (native `ARCHITECTURE.md`, "Images"): the tower's
  position rows and each block's attention at both tower widths (`vpos256-native`, `vattn1024-native`), the image
  merge and the M-RoPE rotary in place of the plain one; the tower's other pieces are its twins above.
  Fused query/output-gate full-attention profiles retain the gate as the fourth pre output and third post input.
  A CODED TRUNK is spelled by the checkpoint's own spellers, in the order `gen_runner._compile_split`'s stamp runs them:
  the twin's wrapper-relative constant paths (`q_proj.weight`) are re-addressed to the representative layer's
  checkpoint keys by dotted suffix (a packed-int4 checkpoint's `qweight` / `weight_packed` leaf stands for the plain
  `.weight` it does not store), then `spell_quantized_constants` and the static input encode the checkpoint
  declares — `spell_static_fp4_activations` for NVFP4, `spell_static_fp8_activations` for FP8 with static
  activations, nothing for FP8 with dynamic ones or for a weight-only int4 family — run over the checkpoint directory
  itself, yielding `…@nvfp4`, `…@fp8`, or the packed-int4 family's token (`…@ct-int4`, `…@awq4`, `…@gptq4`).
  Tuning evidence transfers to serving only while the twin's kernels have serving's identities, and one trace path
  plus one spell sequence is what makes them equal. None of these formats has a weight-free description: the packed
  shapes live in the safetensors headers and a calibrated activation scale in the shards, so the capture reads the
  checkpoint: `loader.quant.declares_coded_weights` asks the loaded config first, so no other model touches the hub,
  and the weight index alone (`loader.safetensors.checkpoint_weight_names`) then says whether any trunk twin reads a
  coded weight. Only then are the shards fetched, so a checkpoint that codes its routed experts alone
  (Qwen3.8-Flash-Next's NVFP4) is never downloaded. No rate multiplies these twins — one rate, one block size, and
  the representative layer is the profile's lowest member. A checkpoint declaring a quantization that none of the
  twin lanes spells (EXL3, NVFP4, FP8, packed int4, native MXFP4 experts) is refused outright: the skeleton would
  otherwise trace dense weights the checkpoint does not hold and write them under its name, a twin whose kernels
  serving never runs and nothing in the file to say so.
  Coded routed experts are spelled weight-free so the golden records the program serving deploys, not the f16 GEMM the
  trace promised: EXL3 from the allocation sidecar (`…@b4`, one twin per rate profile), fp8 from the config's
  `quantization_config` alone (`loader.quant.fp8_weight_profile` — format token, `weight_block_size`, skip patterns;
  `…@f8e4m3` carries `w_gate_up` / `w_down` as bits + block scales tiled over the traced weight shapes), with the
  plain twin kept beside it only for a profile whose layers the quantizer left unconverted (Laguna's last four), and
  native MXFP4 from logical expert shapes (`…@mxfp4`, uint8 blocks plus uint8 E8M0 scales, in the layout the experts
  module declares), and NVFP4 the same way (`…@nvfp4` via `loader.quant.nvfp4_weight_profile`: packed e2m1 pairs, e4m3
  block scales and one f32 global scale per row, so a gate/up weight stacked from two stored tensors keeps each one's
  own). The NVFP4 expert program is weight-only: the checkpoint's static input scales are not read, as the 1Cat fork's
  V100 NVFP4 experts do not read them. The format follows the EXPERTS, not the trunk: a checkpoint may declare an fp8
  trunk beside natively MXFP4 routed experts (DeepSeek V4's `expert_dtype: fp4`), and
  `loader.quant.native_mxfp4_experts` is the one predicate both this capture and the serving loader read, so the two
  cannot disagree about what the expert program binds.
  Query-head discovery validates the classic `q_proj` signature and DeepSeek's complete low-rank `q_a_proj` /
  `q_b_proj` plus shared-`kv_proj` layout. A DeepSeek V4 layer is captured through the attention-sublayer seam
  (`hyper_connection_seam` in `compiler/trace/huggingface.py`): the carrier is the `hc_mult` hyper-connection residual
  streams flattened to `[num_tokens, hc_mult * hidden]`, `pre` emits the normalized `[num_tokens, hidden]` input of the
  1Cat fork's paged MLA attention and `post` takes that sublayer's output back, with the routed experts on the
  ordinary third seam. The pinned checkpoint pairs its layers four ways (hash/top-k router × sliding/HCA/CSA
  attention), but none of that reaches the twins — the attention sublayer is the fork's and the router runs outside
  the programs — so `_layer_signatures` folds every hyper-connection layer into ONE profile (`pre-sym`, `post-sym`,
  `expert-sym`) and the post twin is lowered once, not once per pairing. The checked-in V100 golden was traced as full
  layers (`emmy trace --layer`), so the first release gate on the host must record these serving forms before the
  image can warm; on that host the `pre`/`expert` forms realize in minutes while the `post` twin's lowering sits in
  the Loop splicer's merge-region dependency resolution for hours — the fresh-trace stall the recipe's RESULTS.md
  already records for full DeepSeek V4 layers.
  Qwen3.8-Flash-Next (`qwen4_exp`) takes the same seam. Its gated residual keeps `hc_count` streams already flattened;
  `pre` emits the attention-site gated residual's mixed input, which the fork's Gated DeltaNet or sparse-attention
  sublayer consumes, and `post` injects that sublayer's output, runs the MLP-site gated residual and places the gated
  shared expert on the streams, returning the same three tensors. The n-gram PLE on layer 2 adds to the carrier ahead
  of `pre`, outside the twins, so every layer folds into the one profile.
  For EXL3 checkpoints the loader-only allocation inventory supplies exact sibling shapes and
  provenance; `loader/trellis.py` spells those weights as generic tensor algebra before capture.
  Distinct allocation profiles may still produce distinct inventory rows, but no checkpoint-specific
  operation or search key survives decomposition.
- `vision_tower.py` — **the Qwen3.5 / Qwen3.8 vision tower as compiled programs** (`CompiledTower`), in vLLM's tower
  slot the way `CodedHead` sits in the head's: vLLM calls the tower, the tower runs Emmy's programs. A tower block is
  a decoder layer in small and splits where the trunk's does. Its `pre` (norm1 and the q/k/v projection) and `post`
  (the output projection, the residual, norm2, the MLP and its residual) are compiled programs; the attention between
  them stays vLLM's, the rotary embedding and `MMEncoderAttention` over each image's patches (`cu_seqlens`), as the
  trunk's attention stays vLLM's paged attention. Two more programs bracket the blocks: the patch embedding (the patch
  convolution, which the tracer takes as the linear it is, plus the position table) and the merger (norm, the 2 x 2
  patches of each image token side by side, fc1, GELU, fc2). vLLM keeps what depends on the grid alone, the position
  table's interpolation and the rotary tables (`prepare_encoder_metadata`), and the processor, the merge into the
  token embeddings and M-RoPE stay vLLM's too. Every program reads each patch row, or image-token row, on its own,
  so an image needs no mask and no any-width program: it runs at the smallest compiled width that holds it and its
  padding rows are computed and dropped, as a decode step pads to its bucket. The widths are two image sizes in image
  tokens, 256 and 1024 (`IMAGE_TOKEN_BUCKETS`: a 512 x 512 and a 1024 x 1024 image at 16-pixel patches and a 2 x 2
  merge). Consecutive images run together while their patches fit the widest; an image wider than it is refused, at
  the latest by vLLM's profile run, which sends the largest image the processor allows, so a boot bounds its images
  (`--mm-processor-kwargs '{"size":{"longest_edge":1048576}}'` for 1024 x 1024). Each piece binds its constants once
  for both widths (`gen_runner._WeightScope`), read straight from the checkpoint, beside the tower's activation buffers
  (one `BufferArena`); below `EMMY_GEN_VISION_GPU` blocks, the blocks' projection weights are pager pages instead
  ("The vision tower, and `EMMY_GEN_VISION_GPU`" below).
  The traced modules are transformers', whose norms, linears, MLP and merger compute the same in 5.14.1 and 5.19. The
  twins (`tower_twins`, `tower<tokens>-<piece>`: `tower1024-post`) trace the same pieces weight-free from the config.
  A serving config whose `SERVE_EXTRA_ARGS` lets a prompt carry an image (`--limit-mm-per-prompt`) adds them, and each
  carries its own width's row in every lane; their recorded rows reach a boot the way `head-sym`'s do, since every
  boot reads its card's recipe goldens. Native preparation builds its tower from the same pieces, read from the
  checkpoint (`checkpoint_tower`, `load_piece`) and traced at both widths in one layout scope (`traced_widths`).
- `release.py` — shell-free parsing of one pinned `models/<slug>.env` plus derivation of the release identity and
  exact compiler realization matrix. Trace and eval share it, so model, revision, GPU, canonical file, decode,
  prefill, M=1, warm shapes, symbolic fallbacks, input pin regimes (the `:fm` lanes, the cache regime `SERVE_ENV`
  declares, and a server `SERVE_ENV` puts in the fast-math lane, whose every shape runs there) and whether native
  generation's programs are twins (`SERVE_NATIVE`) cannot drift across independent flags.
- `gen_runner.py` — `EmmyGenRunner` (Phase 2; sibling to `EmmyForwardRunner`). Carves SDPA out of every
  decoder layer (`build_attention_split_wrapper`; Gemma-nano PLE blocks — `hidden_size_per_layer_input` — are
  rejected loudly there: the carve has no seam for the `per_layer_input` multiply), compiles **two dynamic-`num_tokens`
  programs per layer** (`pre` + `post`) over the flattened `[num_tokens, H]` layout, and exposes `embed` (Gemma's
  √hidden embed-scale folded into the
  gather table) / `forward_layer_pre(L,…)→(q,k,v)` (un-rotated 2-D seam; carves q/k/**v**-norm, and Gemma-4's global
  `attention_k_eq_v` where V reuses K's projection) / `forward_layer_post(L, attn_out, residual)→hidden` / `final_norm`.
  A Laguna post program recomputes the input normalization needed by its softplus `g_proj` and applies that gate to
  the flattened attention output before `o_proj`; a per-head gate temporarily views the seam as
  `[num_tokens, num_heads, head_dim]`.
  A Qwen3.5 full-attention layer's `q_proj` is twice its query width: per head, the second half is an output gate.
  Its `pre` returns that gate as a fourth tensor and its `post` takes it as a third input and multiplies the attention
  output by its sigmoid before `o_proj` (`EmmyGenRunner.from_model` reads which layers do this off `pre.emits_gate`).
  The gate does not go through attention: every forward path, tier and rider split carries it from `pre` to `post`.
  Head counts come from the query half, the same rule the serving-twin capture uses.
  A GDN layer (gated DeltaNet; `layer_types` value `linear_attention` in Qwen3.5 / Qwen3.8) has no `pre`/`post` pair
  unless it sits on a hyper-connection seam, as Qwen3.8-Flash-Next's do, where the fork runs the mixer.
  It carries recurrent state per request: a fp32 matrix state and a convolution history. Every token updates that
  state, padded ones included: a padded token decays the matrix state and enters the convolution history.
  `EmmyGenRunner.from_model` builds one whole-layer `gdn<width>` program per static width (1, the decode bucket,
  `prefill_bucket`), with the state as explicit inputs and outputs. `forward_layer_gdn_device` runs the layer over the
  consecutive tokens of ONE request. It decomposes the token count into those widths, widest first, and updates the
  request's block of the caller's state caches in place. The block index is a device tensor. The block is gathered
  into the program's input buffers: some GDN kernels read the old state after another one wrote the new state, so the
  program cannot read the block in place. The new state goes straight into the block: the state outputs compile as
  one-page paged buffers, and every width of a layer shares one page table, bound once at build and filled on the
  device before each call with the block's addresses. The tables of all layers are rows of one tensor, so a step that
  runs one request alone fills every layer's table with one launch (`point_gdn_layers`). In such a step, a layer whose
  token count is one program width returns that program's own output rows (views under capture, clones when eager)
  instead of copying them into a step-wide tensor. The runner keeps no state between calls. `layer_meta(L)` returns
  `None` for a GDN layer, and every `pre`/`post` tier holds `None`.
  Attention dims are **per layer** (`layer_meta(L)` → head_dim / num_heads / num_kv / scaling) — Gemma-4's global layers
  use a larger `global_head_dim` than its sliding ones, so each layer's `pre`/`post` compiles at its own width. The
  caller stitches between `pre` and `post` (a reference torch SDPA in the Phase-2 host stitch; vLLM paged `Attention`
  in Phase 3). **I/O:**
  the plugin runs **device-resident at every width**: the **decode hot path** (`num_tokens ≤ bucket`) rides the
  captured static twins (`run_device` — captured-replay, torch tensors in and out, zero-copy), a **FULL chunked-prefill
  step** rides the static **prefill-chunk twin** (`num_tokens == prefill_bucket` — default = the dynamic-dim
  cap, `EMMY_GEN_PREFILL_BUCKET` overrides / `0` disables; exact grids on the hot chunk width. When the chunk is at
  most four decode buckets wide, a step between the decode bucket and the chunk width pads into the chunk twin too: the
  symbolic programs are slowest at small widths. Under a wider chunk a step pads when it fills at least three
  quarters of the chunk, as prefix caching's block-aligned steps do (3,920 of 4,096 tokens); a narrower one keeps the
  symbolic programs, which pay for its own rows rather than the full-chunk grids), a **rider-carrying full
  chunk step** (`prefill_bucket < num_tokens ≤ prefill_bucket + rider_width`, `rider_width` = the decode bucket when
  both twin families exist) **splits row-wise** across the chunk twin + the decode twin — correct because pre/post are
  per-token-independent; since A3 both halves copy once into slices of one persistent shared joint destination
  (`_rider_dest`, cached per column width for gemma-4's heterogeneous layers) instead of clone + `torch.cat`,
  halving the rider seam bytes and removing the per-layer allocation churn — the caller must consume rider
  outputs before its next rider call (attention does, within the layer). Each destination uses its declared output
  dtype, so an fp32 residual model's normalized MoE activation remains in the projection dtype. This is what lets
  `--max-num-batched-tokens` default to `capacity + bucket`: a full
  chunk step keeps carrying its decode riders and the previous prompt's 1-token BOS tail instead of freezing every
  decoding request for the whole chunk and deferring first-token sampling (the measured c=4/c=8 TTFT structure), and
  every other width rides the SYMBOLIC programs' `run_device_sym`
  (`num_tokens ≤ prefill_capacity`, capacity = `DYNAMIC_DIM_MAX` unless `EMMY_GEN_PREFILL_CAPACITY` pins it lower,
  passed as `max_tokens` at runner build) — grids sized per step via
  `set_sym_values` over capacity-built buffers, launches issued on torch's stream, no per-T graph capture
  (chunked-prefill T varies per step; the dispatch hides behind prefill-width GPU work). The per-layer host numpy
  `rebind` path survives only for the standalone `emmy generate` oracle and as the over-capacity fallback — its
  ~2-per-layer `.cpu()` hops per prefill step were the TTFT wall. **Decode bucket:** it
  also compiles a **static M=`decode_bucket` (default 16)** `pre`/`post` twin per layer and uses it when
  `num_tokens ≤ bucket` (pad → run → slice the real rows) — the symbolic hint-512 M-tile is ~66× too slow at decode
  M=1; falls back to symbolic above the bucket or if a static compile fails. So
  up to 4 capacity programs/layer — a real memory-budget risk for the activation buffers, though the twin's
  **weights are shared**: `_compile_split` binds constants through a per-wrapper device cache
  (`_bind_plan_constants` — one upload per `(source_path, load_ops, plan dtype)`, the same device tensor lent to both
  builds when their logical dtypes agree), so
  the decode twin adds no weight copy. The cut pass may store a transposed weight folded or in its source layout, a
  choice per kernel. The per-wrapper scope (`twins.LayoutScope`) keeps one layout per weight: before any twin
  compiles it settles folded every weight a twin reads with no layout fork, the runner builds the twins narrowest
  first (M=1 when that tier is on, else the decode bucket; then the prefill bucket; the symbolic program last), and
  each later twin compiles with the layouts settled so far (`settled_layouts`). A dropped tier takes its layouts and
  device copies back out, and a plan that would still bind a weight in a second layout is refused (`LayoutConflict`,
  never a reason to drop a tier). `emmy eval golden`, the `emmy run --golden` target walk and a run of one named
  realization order twins with `twins.twins_in_build_order`, from the checkpoint tensors each program binds and its
  input and output sizes, so a twin is recorded with the layouts it deploys with; the
  serving test suite's golden (`tests/serving/regen.py`) replays the layouts the runner settled.
  **`EMMY_GEN_DECODE_BUCKET=0`** (`config.gen_decode_bucket`) still disables the twin entirely at the cost of decode
  speed. A further static **M=1** twin pair (`EMMY_GEN_M1_TIER`, default on)
  routes true single-token decode onto gemv-class matvec programs, and `EMMY_GEN_ALIAS_ATTN` lets
  vLLM's paged attention write directly into the post program's `attn_out` input backing — since A4 for EVERY
  tier (`post_attn_backing` routes rows exactly like `forward_layer_post_device`: M=1, decode bucket, exact
  chunk, symbolic; rider widths and LoRA steps spanning multiple chunks return None — one contiguous attention output
  cannot alias two programs' buffers) — so the prefix upload self-copy-skips on pointer equality, dropping the
  attention→post seam copy
  from captured decode graphs and eager chunk steps alike.
  **The decode twins and the GDN width-1 programs alternate two hidden buffers**: layer j reads its input rows
  from buffer j % 2 and writes its output into the other, so each layer's input is the previous layer's output
  memory and the uploads between layers self-copy-skip under an outer capture. A post twin's residual input is its
  pre twin's input buffer, which the post does not write, so the residual needs no protective copy; its gate input
  is its pre twin's gate output. The two buffers belong to these programs only: a mixed step's GDN calls must not
  write into the arena backing the other tiers' pre twins share. A hyper-connection MoE layer's output is computed in
  torch (`place_routed_streams`), which writes it into the next layer's input, and a hosted Gated DeltaNet
  layer writes into its post program's attention input (`seam_input`), so neither upload copies. Such a model's
  symbolic and chunk posts read their residual from their pre program's input, and its pre and post hand back views
  on every tier: the hosted sublayer, the routed experts and the placement read them before a program that writes
  them runs. An expert program that copies its rows through the same arena keeps the copies.
  **Post→pre chaining covers the other program families** (M=1, symbolic, prefill-chunk — the vLLM
  integration plan's Milestone A2): each family's post OUTPUT array is rewired at build onto its pre twins'
  shared hidden-INPUT backing, so the between-layer upload self-copy-skips on pointer equality. The skip pays
  where the caller holds a VIEW of the post output — under an outer capture (the no-clone branch) — so the seam
  copy node drops from every captured step; EAGER steps still clone (the pointer-breaker), which is why
  whole-step CHUNK capture (below) is what activates the chunk-twin chaining. Safe
  because the residual upload copies the previous hidden
  out of the backing before post overwrites it, rider steps (all tiers alias one backing base) copy the chunk
  head into the persistent joint destination before the decode tail runs — an ordering the eager stream and a
  captured graph's fixed kernel order both preserve (`run_device`'s `out=` copies RECORD under capture; the
  destinations are minted on the uncaptured warmup, and `_rider_dest` raises if first asked mid-capture, since a
  capture-pool allocation would not survive replays) — and the host `rebind` path — which
  re-takes arena views and unwinds the rewire — is never mixed with the device path on one runner (the oracle
  and the device server are separate runners; `tests/serving/generation/test_gen_prefill_device_gpu.py` pins both the
  pointers and the two-phase discipline).
  **Llama LoRA prefill:** the `pre` and `post` twins take the per-row adapter mask and the selected adapter's whole
  weight matrices. Base and adapter rows can share one vLLM batch. With a prefill twin, a LoRA step at the full chunk
  width uses it directly; a step less than one decode bucket short of that width pads into it. Wider steps run
  consecutive static chunks, then send a short tail to the decode twin or the symbolic program. The mask and token
  activations are sliced by row; adapter weights are never sliced. Pre/post projections are token-independent, so
  this split preserves mixed-request outputs. The exact-width and rider rules above remain the base-model path.
  **Multimodal wrappers:** the trunk is resolved through `language_model` (gemma-4 "unified" nests the decoder stack +
  embed/norm there) and the text dims come from `config.text_config`.
  **MoE third seam (token-choice top-k, e.g. OLMoE / gpt-oss):** a layer whose `mlp` exposes the transformers-v5
  experts interface (`moe_block_parts` — a router module named `gate` or `router` beside 3-D `gate_up_proj` /
  `down_proj` parameters) is carved by `build_moe_split_wrapper` instead: its post program (`post_attn`) computes
  o_proj + residual + post-attention norm and returns BOTH `h` and the normed `xn` (the norm output must materialize
  at the seam — it is shared across the k routed experts, so the norm→gate⊗up fused form is out of reach by design),
  and the layer output is assembled in torch (`_moe_combine`): the HF router module (linear + softmax + top-k — ops
  the tracer cannot map) runs on `xn`, each HIT expert launches ONE shared expert program (`moe.expert.sym`:
  `expert(x, w_gate_up, w_down[, b_gate_up, b_down])` with the weights — and gpt-oss's per-expert biases — as
  forward args → graph INPUTS, fed per-expert dim-0 slices of the E-stacked tensors, which live on device beside
  the routers via `_ensure_device` under the per-layer `inputs` map), and the partials' weighted sum is added to
  `h`. **Under tensor parallelism every rank holds a slice of EVERY expert** (`slice_routed_experts`, the slicing vLLM's
  fused MoE does without expert parallelism): gate and up keep the same 1/world of the intermediate rows, down the
  matching columns, so a rank's expert output is a partial sum the caller's all-reduce completes. The router is
  replicated, so every rank runs the same picks and the same launches — the ranks stay in step, and the fixed-slot
  tier below serves them. This is what makes a 256-expert model fit at all: one DeepSeek V4 pipeline stage's experts
  are ~9.4 GB against a 32 GB card that also carries attention, arenas and the KV cache, ~1.2 GB per rank once sliced
  eight ways. The slicing reaches the checkpoint read (`load_quantized_split`'s `expert_slice`), the twin's declared
  expert shapes, the serving-twin capture (the config's `--tensor-parallel-size`) and the pack key. Qwen3.8-Flash-Next's
  gated shared expert is sliced the same way: its `post` returns the shared expert's output apart, the runner adds it
  to the routed output, and one all-reduce sums both, as the 1Cat fork does. Everything else the layer's programs hold
  runs whole on every rank, DeepSeek V4's shared expert included. The router the
  combine calls is the runner's own copy (`serving_router`), cast to the activation dtype except for the
  expert-selection bias (`e_score_correction_bias`),
  which stays float32 as Transformers keeps it: DeepSeek V4's bias reaches ~27, where float16 rounding flipped a top-6
  pick in 9 of 27 layers for a probed token. DeepSeek V4's router runs wholly in float32, as its reference runtime
  does. Qwen3.8-Flash-Next's has no such bias and runs as its module and the 1Cat fork do: float16 logits, a float32
  softmax. A router whose forward is exactly that softmax, top-k and renormalization (the Qwen-family and OLMoE
  `TopKRouter`s, `_SOFTMAX_TOPK_ROUTERS`) keeps its linear and hands the logits to the engine's fused softmax top-k,
  vLLM's `fused_topk`, which the plugin gives the runner: one kernel where the module runs six, with float32 scores and
  int32 indices. The expert layout (orientation / interleave / bias —
  gpt-oss vs OLMoE, incl. the clamped-SwiGLU spelling and
  the de-interleave-at-load contract) is the trace ARCHITECTURE's `moe_expert_layout` story; the runner just feeds
  named inputs. Program count is 2/layer + one expert program per SHAPE GROUP (see below) — not `E`/layer. MoE
  layers are
  device-resident only (`forward_layer_post` raises on the host path) and are excluded from post→pre chaining (two
  outputs; the layer output is a fresh torch tensor). The ROUTED dispatch host-syncs once per layer (the per-expert
  row counts; each expert's rows come from one stable sort of the picks — a single row reads its `k` picks instead
  and runs each expert on the row itself), which a whole-step decode capture cannot record — but single-token decode
  is capture-legal through the
  fixed-slot tier below, so `_is_moe_model` in `emmy/commands/serve.py` (local-config probe, UX only) has
  `_gen_graph_args` emit a FULL_DECODE_ONLY compilation-config with the capture ladder capped at size 1 instead of
  forcing `--enforce-eager`, and `EmmyGenModel.__init__` validates authoritatively against the runner: an MoE capture
  boot is rejected loudly when the fixed-slot tier is unavailable or any capture size exceeds the width that tier
  serves (`moe_slot_width`: one token on whole experts, the decode bucket on sliced ones; serve with
  `--enforce-eager` then).
  When the model declares `routed_scaling_factor`, the expert program ordinarily applies it to each routed expert
  result; an always-on dense shared expert remains unscaled and folds into `h` before the routed combine. Laguna
  EXL3 instead folds its base factor and the format's `interm_div=128` inverse into router weights. Its embedding and
  residual stream stay fp32 through every block, while norms, q/k/v, paged-attention output, and gate/up intermediates
  stay fp16. Checkpoint-provenanced attention, dense, routed, and shared down outputs return fp32; routed and fixed-slot
  combines accumulate fp32, and the final norm returns fp16 for the head. The marked post program returns the fp32
  base residual, fp16 normalized activation, and fp32 shared result separately; the runner adds base + shared + routed
  without a narrowing cast. gpt-oss MXFP4 uses the narrower form of the same residual contract: embedding and the
  inter-layer residual stay fp32, pre/post norms cast their projection and router activations back to fp16, expert
  partials and the routed result stay fp16, and the routed result is added to the fp32 base before the final norm
  returns fp16 for the output head. This prevents late-layer residual adds from overflowing on fp16-only GPUs without
  widening attention or expert kernels. Other checkpoints retain their existing hot paths.
  **Expert tiers (decode + prefill perf lanes):** the expert program comes in four tiers mirroring the main ladder —
  static M=1 (`moe.expert.one`), static M=decode-bucket (`moe.expert.bucket`, pad → run → slice), static M=256
  (`moe.expert.m256` — the prefill twin at the mean per-expert chunk width T·k/E, serving routed row sets in
  (bucket, 256]), and the symbolic fallback for anything wider — routed per HIT expert by its routed row count.
  Host framing, not weight bytes, paces this path: issued from Python, a dozen calls per expert (width, weight swaps,
  input copy, launch, output view and copy) cost about three times an expert's GPU time on V100, so a routed prefill
  layer left the GPU idle most of the time. `combine_routed_experts` therefore hands every hit expert to ONE
  `run_experts(xn, take, counts)` call, and `_launch_experts` issues each tier's experts as one `run_each` — a runtime
  call that, per expert, binds the width, lends the weight slices and launches. The per-expert weight addresses are
  read once per layer and program. A tier whose schedule stages no operand through a TMA descriptor (descriptors bake
  pointers at build) takes the weight slices by POINTER SWAP — no D2D weight copy, and no stream drain per swap: the
  slices are resident, so launches already queued may keep reading the previous expert's; descriptor-bearing tiers
  copy the slices in instead. The rows are gathered once into blocks, one per expert, padded to its static twin's
  width, so a tier without descriptors is lent its block of the gathered rows and of the output and runs in place;
  descriptor-bearing tiers copy the block in and out. The symbolic program's buffers span the whole step, and a launch
  that clears its output clears all of it, so its blocks come last, in the order they run, with that span spare
  after them. The combine reads each pick's output through the row map the launcher returns and weighs and sums every
  row's picks in one pass (`embedding_bag`), in ascending expert order, in float32, rounding once to the activation
  dtype: on Qwen3.8-Flash-Next's V100 slices a 3,920-token step's combine takes about 0.9 ms per layer against 1.9 ms
  for a gather, a weighting and k adds in fp16.
  **Fixed-slot decode tier (T=1, capture-legal):** ONE batched program per shape group over the E-stacked expert
  tensors (`moe.expert.slots`): `x[1, H]` and the row's `k` picks `sel[k]` in, `partials[k, H]` out. The module is
  the expert twin's `slots` form (`ExpertFFN.slots`, trace ARCHITECTURE): each weight is gathered along its expert
  axis by the selector (`index_select`, never a data-dependent `select`) and the two projections run as batched
  products over the k picks, so the kernels read the E-tensors directly and the whole expert layer is one fused
  kernel. `_ensure_device` instantiates the group's plan once per layer over that layer's experts, binding the
  shared `[k]` int64 selector the router writes and the shared `[k, H]` partials (one layer runs at a time) and the
  layer's stacked tensors: resident, lent to the instance at build as the plan's weight inputs (an arena backing held
  a dead copy of one layer's experts); paged (`EMMY_GEN_EXPERTS_GPU` below the
  expert count), the first experts on the device and the rest in pinned host memory, declared to the runtime pager,
  which binds the page tables the kernels read through and the tables the compiler-spliced paging program keeps
  (backend ARCHITECTURE, "Paging"). Bound once, so per-layer cached graphs
  and the whole-step capture bake fixed pointers. `_moe_combine_slots` runs the router, writes the picks into the
  selector (one fixed-shape device write — no `unique()`/`.tolist()`/host sync, no per-step weight staging), runs
  the layer's program and combines the partials with one score matmul, so vLLM's whole-step decode graph records it
  (under the outer capture the program issues its raw launch sequence, mirroring `run_device`). On a sliced-expert
  rank a decode batch up to the bucket width rides the slots too: its picks reach nearly as many distinct experts as
  there are picks, so the routed dispatch would launch about as often and add the per-layer host read. There each
  group's program is also built at every slot width (`slot_widths`: the bucket and its halvings down to two rows;
  `slot_rows`: `x[B, H]` and every row's picks `sel[B, k]` in, `partials[B, k, H]` out, the twins `expert-slots2`,
  `-slots4`, `-slots8`), and a step of several rows runs the narrowest that holds it once, through a second shared
  selector and partials pair, and combines every row with one batched score product. A Qwen4Exp program of one or
  two rows (`SUMMED_SLOT_ROWS`) takes the router's scores and the shared expert's output too (`ExpertFFN.slots_sum`:
  `scores[B, k]` and `shared[B, H]` in, the layer's routed sum `[B, H]` out): it weights, sums and adds in the
  program, reads the routed rows and the shared output where the layer's post twin wrote them, and leaves the runner
  the selector's write and the scores' (one shared buffer each, as the partials are). The wider programs keep the
  partials: cut from the sum, the down product writes its picks fastest, and a block of four or eight rows' picks
  reads the rows of thirty-two experts. A program reads every slot's
  expert whatever the step's rows, so the narrower programs are what makes a step's expert work follow its rows. The
  rows past the step keep an earlier step's picks and inputs, whose partials no row reads. A step of one row keeps
  the one-row program, and a step no built width holds goes through it one row at a time. Wider steps, prefill and whole-expert
  ranks ride the routed dispatch. **Grouped prefill tier:** on the same resident sliced experts each group also builds
  `ExpertFFN.blocks` over the stacked tensors (`x[G, R, H]` and one expert per block `sel[G]` in, `[G, R, H]` out,
  G = `EXPERT_GROUP`) at two block widths: R = the decode bucket for the experts a step routes that many rows or
  fewer, R = `EXPERT_PREFILL_M` for the wider ones (the twins `expert-group32x8` and `expert-group32x256`), one
  instance of each per layer, all sharing one arena. `_launch_experts` lays each program's blocks first in the gathered
  rows, an expert's rows filling one or more blocks, each program's padded to whole launches of G, and one `run_each`
  per program lends each launch its blocks of the rows and of the output and its experts' entries of a selector. One
  launch set over 32 experts in place of a launch set per expert keeps the card's waves full: on Qwen3.8-Flash-Next's
  V100 slices, 32 experts of 256 rows take about 0.65 ms cold against about 2.7 ms one expert at a time, and 32 of up
  to 8 rows about 0.19 ms against about 1.1 ms. A width that does not build leaves its experts to the per-expert
  tiers. `combine_routed_experts` stays the parity oracle (`test_gen_runner_gpu` fixed-slot-vs-routed, grouped-vs-per-expert, the
  slot-program-vs-direct bit-exactness pin and the paged-vs-resident pin, `test_gen_capture_gpu` captured-step
  live-replay).
  **Per-input feed dtypes:** `_compile_split` binds every plan input at its own traced dtype rather than one blanket
  model dtype — an f8-dtype input binds the raw bit pattern on the uint8 fp8 bits carrier (a torch fp8 example tensor
  reinterprets via `.view`), a scale input keeps its traced f32. This is what lets input-sourced fp8 expert weights
  (`loader.quant.spell_quantized_inputs`, see the compiler ARCHITECTURE's quantized-checkpoints section) feed the
  expert programs. Native MXFP4 blocks and scales bind as plain `u8`; the slots program gathers every stored input
  by the same selector. A logical BF16 plan input uses encoded BF16 bits in the host carrier, and a BF16 device
  output is exposed as `torch.bfloat16`. The constant cache materializes each destination's plan dtype before upload, so one
  source can serve BF16 and F32 buffers without aliasing their physical storage. This boundary does not change the
  runner's model-dtype selection described above.
  **Quantized-checkpoint serving load (FP8, MXFP4 and NVFP4):** `EmmyGenRunner.create` detects a quantized checkpoint
  (`quantized_checkpoint_dir`) and takes `load_quantized_split` (trace ARCHITECTURE): config-built META twin,
  dense trunk shard-streamed in as real values, expert tensors kept compressed in a per-layer store keyed by program
  input name, and gate/up de-interleaved once on its physical output axis. FP8 keeps raw bits,
  f32 scales and value-dtype biases; `_compile_split` applies `spell_quantized_inputs`. MXFP4 keeps raw uint8 blocks,
  uint8 E8M0 scales and value-dtype biases; `_compile_split` applies `spell_mxfp4_inputs` and binds the physical feed
  by name because its shapes differ from the traced logical weights. Stored blocks are always `(out, in/32, 16)`, so
  the decode lands in the `(out, in)` orientation — the spelling ends in a transpose only for the `x @ W` expert
  layout, and none for the `F.linear` one the published DeepSeek experts share with their stored blocks. That layout
  is DECLARED by the experts module (`moe_expert_layout`), never read off the shapes: a square expert matrix fits both
  readings, and the wrong one silently transposes the weights. Native MXFP4 currently requires every routed
  expert layer to remain compressed; skip patterns that would mix plain and MXFP4 expert formats are rejected before
  twin compilation. Every per-expert input is a per-launch slice of
  the store's E-stacked device tensors; the fixed-slot tier gathers its k picks from the same stacked tensors, so
  the T=1 dispatch stays capture-legal with compressed experts. Gpt-oss checkpoints already store E-leading MXFP4
  expert tensors; the DeepSeek / Laguna lineage stores one module per expert, so the split loader stacks each layer
  into the same program inputs,
  concatenating gate/up weights and block scales along their output axis while leaving ignored dense layers unscaled.
  NVFP4 experts (modelopt trios, one module per expert: RadixArk's Qwen3.8-Flash-Next) keep the e2m1 pairs and the
  e4m3 block-scale bits on the uint8 carrier and each tensor's global scale as one f32, which the stacking spreads
  over that tensor's rows, so `[gate | up]` keeps each half's own; `_compile_split` applies `spell_nvfp4_inputs`, fed
  by name like MXFP4. A rank's slice keeps the same intermediate rows of gate and up and the matching block columns of
  down. The stored `input_scale` tensors are skipped: the expert program is weight-only, as the 1Cat fork's V100 NVFP4
  experts are.
  **EXL3 experts.** The loader stacks each per-expert checkpoint module into E-leading
  codes and padded channel-vector tensors. Gate and up remain separate program inputs.
  `spell_trellis_inputs` replaces each logical weight input and its linear consumer with the
  generic factorized contraction from `loader/trellis.py`; all per-expert sources remain
  table-resolved inputs and no decoded dense expert weight exists.
  Single-token sparse decode uses the generic fixed-slot tier: the selected experts' E-leading coded tensors are
  gathered by the selector, their factorized contraction runs batched over the picks, and the routed outputs combine
  in fp32. EXL3 has no format-specific operation, native helper, or hand-written kernel below the birth-time spelling
  boundary.
  Prefill and unsupported fixed-slot shapes use the same generic symbolic programs rather than a separate kernel path.

  A **hyper-connection** architecture (DeepSeek V4, Qwen3.8-Flash-Next) changes what the seam carries, and the runner
  follows it end to end. `carrier_size` is `hc_mult * hidden`, not `hidden`: every `pre` / `post`
  example, the activation arenas and every pipeline boundary are sized on it. `embed_device` opens
  the carrier by copying the gathered row into each residual stream (the model's own `expand`), and
  `final_norm_device` closes it through the model's learned `hc_head` collapse before the final norm
  — a module held beside the norm, not a mean. Qwen3.8-Flash-Next has no final norm: its last gated residual
  (`hyper_connection_mixer`) takes the norm's place and collapses the streams into the head's input. The `post` program returns THREE tensors of three
  different widths (`mixed[T, hc·H]`, `xn[T, H]`, `mix[T, hc]`), so the rider path sizes each
  destination on its own width; the routed combine runs on `xn` (the fixed-slot tier for a decode
  step, the routed dispatch otherwise), is reduced across the ranks' expert slices, and lands on the
  streams through `place_routed_streams`. Verified on an sm_70 V100: the compiled seam reproduces the
  eager `DeepseekV4DecoderLayer` (`tests/serving/generation/test_gen_runner_deepseek_gpu.py`).

  Inside the plugin, the whole attention sublayer is the FORK's: `EmmyGenModel` constructs one of the
  fork's own attention modules per local layer (shared top-k indexer buffer, shared aux streams,
  absolute-layer prefixes so every SWA/compressor/indexer cache registers its own KV-cache spec), and
  `load_weights` owns the attention family of the checkpoint stream: every attention key of the rank's interval
  (`_fork_attention_key`: DeepSeek's `layers.N.attn.*`, Qwen's `model.language_model.layers.N.self_attn.*` and
  `….linear_attn.*`) routes
  through `_fork_attention_dest` — the fp8 `.scale` sibling rename, the
  compressor's `mla_attn` placement, the two fused-projection stackings (which also cover the
  indexer's inner compressor), and the head-sharded `attn_sink` copy — into the fork module's own
  `weight_loader`s. The ownership table is enforced loudly BOTH ways (an unmapped attention key, and
  a fork parameter the stream did not fully load), because vLLM's strict check waives fp8-quantized
  parameters the same way it waives the head's. The trunk, experts and embedding need no claim (the
  runner loaded them at construction), `head.weight` is the published spelling of `lm_head.weight`,
  and the MTP head serves no twin. The forward hands each layer's `post` the step's (clamped) token
  ids: a hash-routed MoE layer selects its experts by them (the frozen `tid2eid` table; the learned
  gate only weights the selection), and the runner refuses to route such a layer without them.
  Qwen3.8-Flash-Next's sparse-attention layers get the fork's `Qwen4ExpQSAAttention` the same way: one top-k buffer
  for every layer, and a prefix that keeps the checkpoint's `self_attn` spelling, which its quantization config
  excludes. Its `q_proj` (query and output gate), `k_proj` and `v_proj` load as the three shards of `qkv_proj`. On a
  step of up to the decode bucket's tokens, each such layer takes its query and key norms and rope from one Emmy
  program (`qk-norm-rope-sym`, `query_key_graph`) in place of the fork's eager modules, about twenty small kernels
  per layer: one instance per layer, lent the layer's norm weights and the rotary cache to the model's positions, which
  the twin traces at a rank's heads (`_emmy_query_key`). A wider step keeps the fork's modules. Its
  Gated DeltaNet layers get vLLM's `QwenGatedDeltaNetAttention`, as the fork's own model builds them: `in_proj_qkv`
  and `in_proj_z` load as the shards of `in_proj_qkvz`, `in_proj_b` and `in_proj_a` as those of `in_proj_ba`. Before
  the checkpoint loads, both kinds of sublayer move their unquantized projections onto the fork's single-token fp16
  GEMV, and a Gated DeltaNet layer onto its fused input (`_fork_fp16_projections`), as the fork's own model does; the
  fork admits that switch by its own architecture name, which serving replaces with Emmy's class. The V100 serving
  config turns on the fork's fused gated norm itself (`VLLM_SM70_RMSNORM_GATED_EXACT`), which the fork also sets by
  its architecture name only; that fusion takes a decode step's rows, and a wider step takes the norm's own one-pass
  kernel (`_fork_one_pass_norms`), where the fork compiles it. The
  module keeps each request's state in vLLM's KV-cache blocks, sliced across tensor-parallel ranks, and
  `EmmyGenHybridModel` declares the layout the fork's model class declares. The n-gram PLE of layer 2 (one-indexed)
  is the fork's `Qwen4ExpPLELayer`: its output is added to the streams ahead of that layer's `pre`, as the fork's layer
  adds it, and its keys, the n-gram table's FP8 row shards included, load through the module's own loader; every PLE
  parameter must be claimed. The fork lays out the sparse attention's ring cache only in its Model Runner V2, which it
  picks by architecture name, so the plugin refuses the old runner (serve with `VLLM_USE_V2_MODEL_RUNNER=1`). There
  the hybrid class hands the runner the fork's model state, which passes the forward each request's start in the step
  and the tokens before it: the PLE's inputs. Emmy reads the n-gram table inside the worker and refuses the fork's
  offload process (`VLLM_PLE_CPU_OFFLOAD`), which would build the model again on the meta device. Placing the table
  itself there, the fork sizes the KV cache for it before vLLM widens the attention pages to the Gated DeltaNet state,
  and refuses the narrower pages, so a boot fixes the table's host share (`VLLM_QWEN4EXP_PLE_HOST_GIB`).
  `recipes/Qwen3.8-Flash-Next-NVFP4/serving-v100.env` pins the V100 serving shape with these settings.

  The same layers are hosted from upstream vLLM (0.35, the stock image), which serves this family on newer cards:
  Qwen4's sparse models are the same architecture under another name (`QWEN4_EXP_TEXT_TYPES`). The fork stays the
  Volta path. The plugin follows the layer it built, not a version. Upstream's sparse attention packs the indexer's
  projection behind the query, key and value and numbers the four shards (the layer's `fuse_indexer_projection`), its
  indexer selects compressed blocks, so the shared top-k buffer takes the width its model module gives, and its PLE
  packs the key and value projections into one, loaded through the weight mapper its own model uses. Its layers return
  their output, where the fork's fill a buffer. Its PLE picks the table's format when it is built, off the quantization
  config serving hides from vLLM, so the plugin reads how the checkpoint stores the rows and says so. The fork's two
  Volta kernels above are applied only where the fork has them. Upstream has Model Runner V2 alone and no
  `mamba_cache_mode`, and takes n-gram table settings only for the classes it names, so the plugin adds the hybrid
  class to that list at registration. Two of its rules still name its own class and do not reach Emmy's: the NVFP4
  key and value cache is refused, and the chat encoder is not picked, so a serving config passes the checkpoint's
  chat template. The serving image keeps a base's Transformers when it is newer than the compile pin, since Qwen4's
  architecture traces only there. Of the GDN
  refusals below, a hosted layer takes only the fork's own: `mamba_cache_mode` "all". Captured decode steps and prefix
  caching need nothing more: the fork's modules keep their state in vLLM's blocks, which vLLM copies at a cached
  block's end (`mamba_cache_mode` "align") and a captured step reads at the addresses it recorded. Prefix caching
  ends a prompt on a step of its last token, which Model Runner V2 would run eager because it holds a prompt token;
  with no speculative decoding a step whose every row is one token replays the decode graph instead
  (`vllm_patches.one_token_prompt_rows_replay_decode_graphs`), since the hosted Gated DeltaNet already runs such a row
  as a decode row and the sparse attention has no prefill path of its own. A captured
  single-token step can run the symbolic programs. The static decode tier needs a recorded golden: picked cold, its
  16-token `post` is one fused kernel that recomputes every normalization in its loops, and the boot audit stops it.

  Under tensor parallelism the plugin hands the runner the rank's slice (`expert_slice=(rank, world)`): the quantized
  loader keeps that slice of every per-expert checkpoint tensor, the unquantized lane slices the twin's own expert
  tables, and the group all-reduce sums the ranks' partial outputs. The distributed gate is a REAL-engine parity test:
  the same tiny checkpoint served single-rank and TP2×PP2 must produce identical greedy token ids
  (`tests/serving/generation/test_vllm_engine_deepseek_gpu.py`). Two seam contracts the engine enforces that
  in-process gates cannot: compiled twins may hand outputs back in their ACCUMULATION dtype, so the runner normalizes
  the carrier to the residual dtype and the routed input / final-norm output to the activation dtype at the seam; and
  the cross-process GPU lock is scoped per physical device — serving ranks each own a card, and one machine-wide lock
  deadlocks a rank inside its combine against the peer its pending collective is waiting for.

  **Expert shape groups.** One expert program set per DISTINCT per-expert weight shape, not one per model.
  `shape_key` covers every per-expert tensor's shape, the codebook ids, the activation and the layout flags;
  `from_model` interns it into a group index, compiles that group's whole tier set on first sight
  (`_build_expert_group`), and stamps the index on the layer's `moe` entry, which is what `_launch_experts` and
  `_moe_combine_slots` route through. Homogeneous MoEs (gpt-oss, OLMoE) have exactly one group and group 0 keeps
  the original pack names (`moe.expert.sym` …), so their packs and plans are unchanged; later groups take a `g<N>`
  infix. The live driver is EXL3's MIXED bit allocation: bits are spent by Hessian sensitivity, so K varies per
  layer, so the codes shape does — the pinned GLM-4.5-Air 2.25bpw checkpoint has FOUR distinct expert signatures
  across its 45 MoE layers (`K(gate,up,down)` = 2/2/2 on 38, 3/3/3 on 4, 2/2/3 on 2, 4/4/4 on 1). Per-tier failure
  stays per-group (a group's failed twin falls back to that group's symbolic program), but the fixed-slot tier is
  ALL-OR-NOTHING across groups (`_slots_ok`): a whole-step capture records one launch set for every layer, so a
  group left on the routed eager path would make the captured step wrong for its layers.

  **EXL3 trunk.** Serving always requests the coded trunk from `load_quantized_split`; placeholder
  module parameters are never read. Birth-time spelling re-sources the traced constants from the
  checkpoint and keeps trunk linears on generic factorized contractions, never a dense weight. The coded output head
  invokes the same factorized spelling directly and stays compressed without a separate native path. Any unmatched
  coded trunk weight aborts compilation.

  **NVFP4 trunk (W4A4).** A modelopt/NVFP4 checkpoint takes the same coded-trunk lane, and its stamp additionally
  runs `spell_static_fp4_activations` (between the coded-weight and trellis spellers, `emmy compile`'s order): each
  linear the checkpoint marks with a stored `input_scale` gets the declared activation quantize→dequantize written
  into the pre/post graphs, so serving compiles the W4A4 program rather than 16-bit activations over packed
  weights. vLLM never sees the scheme — `engine_config_overrides` nulls the quant config for NVFP4 declarations
  (including modelopt MIXED_PRECISION with a 4-bit weight group) exactly as for EXL3/AWQ/MXFP4.

  **FP8 trunk.** Every FP8 checkpoint takes the coded-trunk lane too (`loader.quant.is_fp8_checkpoint`): the loader
  leaves each paired FP8 weight undecoded, so the trunk sits on the card at its stored size rather than doubled. A
  checkpoint that declares static activations (W8A8) also gets `spell_static_fp8_activations` after the coded-weight
  speller. One with dynamic activations (the Qwen, DeepSeek and GLM block-FP8 releases) is served weight-only: each
  weight decodes inside its GEMM under 16-bit activations, the form a card with no FP8 arithmetic runs, and the
  dynamic activation quantize `emmy compile` spells is not applied. Qwen3.8-27B-FP8 fits four 16 GB V100s only this
  way: decoded, its trunk alone needs 13.5 GB of each card.

  **gpt-oss attention (sinks + SWA-128 + YaRN), all vLLM-side:** `EmmyGenModel` creates a per-layer `sinks`
  `nn.Parameter` (`[num_heads]`; keyed on `model_type == "gpt_oss"` — the config carries no flag) and passes
  `sinks=` into each `Attention`, which makes vLLM's backend selection sinks-aware (sm_120 lands on TRITON_ATTN;
  FA2/FlashInfer reject sinks there); `load_weights` maps stage-local `*.self_attn.sinks` checkpoint tensors to the
  registered `sinks.<local-layer>` names beside `lm_head.weight` (untied embeddings — no embed adoption; the runner
  owns the embed table from the checkpoint). The alternating
  sliding/full pattern rides the existing `_layer_window` (`layer_types`), and YaRN flows through the flat
  `config.rope_parameters` into `_build_rotary`/`get_rope` unchanged — one nuance: stock vLLM builds the gpt-oss
  rope at fp32 while the plugin's rotary follows the model dtype (fp16); q/k re-cast to the trunk dtype either
  way, a known small numeric drift.
  **Tuning what serving actually runs.** The deploy pick reads one measured-evidence index — the golden rows in
  scope (the card's repository files, or the file `emmy serve --golden PATH` names, which reaches the vLLM child as
  `EMMY_GOLDEN_FILE`; set directly, that variable may name several files joined by `os.pathsep` — a model golden
  beside its card's hardware golden) beside the box-local `perf` rows, fastest first, the prior only where nothing was
  measured; `--strict-evidence` (`EMMY_STRICT_EVIDENCE`) fails the boot on a fork nothing measured decides — and only
  evidence recorded against the *serving graph* carries serving. An isolated snippet does not:
  fusion inside a real block produces a different graph (`F.rms_norm(x) @ w` binds a cone the in-model op does not).
  The cache regime is the serving config's declaration, never an inference from the rows: `EMMY_COLD_CACHE=1` in
  `SERVE_ENV` puts a `COLD_CACHE` pin on every lane's rows, `serve.sh` exports it before the server starts, and the
  runner compiles every plan template under the live knob, reading that regime's rows only. A row recorded in the
  other regime is no evidence, and the release audit `emmy eval golden` counts it as a missing row. The regime
  selects evidence; serving inserts no eviction.
  So the evidence path is the **twins**. `emmy trace CHECKPOINT --serving-twins --serving-config PATH` captures
  every distinct structural target once as symbolic Loop IR and attaches the exact config-derived realization
  matrix; a checkpoint whose output head serving keeps coded adds the head program (`head-sym`), and a config that pages
  an untied embedding table (`SERVE_EMBED_GPU` below its page count) adds the gather (`embed-sym`). `emmy run --golden
  PATH --bench --record` (or `--record-greedy`) measures and records each binding and precision regime. Capture a
  **global** (`full_attention`) layer alongside the sliding one for any model whose layers are not homogeneous — gemma-4's
  global layers carry a larger `head_dim`, so their projections are different shapes with different optimal configs.
  Re-capture whenever a tracer/recognizer change alters the graphs. The release audit re-traces the exact widths
  weight-free, checks every realization, reports MATCH / DRIFT / GAP per twin and precision lane, and ratchets the

  > **Memory budget (measured, gemma-4-12B / 32 GB RTX 5090).** The two artifacts that made the 12B need ~2–3× stock
  > vLLM's memory (it only fit at `ctx 256` with the decode twin off) are both fixed:
  > 1. ~~the decode twin binds a second copy of every layer's weights~~ **fixed** — the symbolic and decode programs
  >    share one device buffer per weight via the per-wrapper constant cache (see decode bucket above);
  > 2. ~~every layer's program retains its own capacity-sized activation buffers~~ (~350 MB/layer ⇒ ~17 GB across
  >    48 layers at `max_num_batched_tokens=4096`) **fixed** — every program the runner builds shares one
  >    `BufferArena` (`backend/cuda/program.py`): input/output regions and the scratch slab are per-key grow-only
  >    torch backings the runtime borrows, so all layers hold ~one layer's worth. Safe because layers run
  >    sequentially and each
  >    program's outputs are host-copied/cloned before the next program runs; a backing that grows (e.g. gemma-4's
  >    wider global layers, or a bigger prefill `T`) leaves earlier generations alive so captured graphs / TMA
  >    descriptors never dangle. The re-validation of the 12B footprint on a real 5090 is pending (Phase-A exit run).
- `vllm_model_gen.py` — `EmmyGenModel` (Phase 3; the generative vLLM model class; Qwen3 / Llama / **Gemma-3/4**).
  Resolves `mc.hf_config` through **`text_config`** first (gemma-4's multimodal "unified" checkpoint nests every text
  attribute — `layer_types` / `rope_parameters` / `sliding_window` / vocab+hidden size / `final_logit_softcapping` —
  under it), and accepts an `*embed_tokens.weight` alias for the tied `lm_head` (that checkpoint nests the embedding at
  `model.language_model.embed_tokens.weight`).
  **NOT** `IsAttentionFree`: it builds real vLLM `Attention` layers (one per decoder layer, unique `prefix` → vLLM
  allocates a KV-cache spec and runs paged attention; each is built at its **per-layer** dims (`runner.layer_meta` —
  Gemma-4 global layers use a larger head_dim) and gets `per_layer_sliding_window` so Gemma's sliding/global layers
  window correctly) + one RoPE module **per layer** (`_build_rotaries`: homogeneous models share one; Gemma-3/4
  keys theta AND head_dim on layer type — local vs global — a bare `Attention` does no RoPE; each module takes vLLM's
  fused kernel whatever `--compilation-config` says, because under inductor's default `custom_ops: none` vLLM would
  hand it `forward_native` and nothing compiles the plugin) + `ParallelLMHead` +
  `LogitsProcessor` (`soft_cap=final_logit_softcapping`, so Gemma-4's final-logit softcap applies; `compute_logits`
  also -infs the generation config's `suppress_tokens` — gemma-4 lists the mm delimiter tokens
  `<image|>`/`<audio|>` there, HF
  generate and stock vLLM honor the list, and a degenerate text prompt can genuinely rank one top-1, which would
  decode to empty output). The trunk compute (embed + per-layer
  pre/post + final norm) is the `EmmyGenRunner`; the last vLLM stage owns the output-head boundary, and `load_weights`
  sources it from `lm_head.weight` in the stream, the tied embed alias, or the checkpoint's coded head.
  EXL3 checkpoints have no `lm_head.weight`; their coded `lm_head.{trellis,suh,svh}` tensors load directly. An NVFP4
  head's `lm_head.weight` holds packed codes, so `load_weights` reads it, its raw e4m3 block scales and its global
  scale directly from the checkpoint, at load time rather than construction. An eligible coded head (untied,
  single-TP, and for EXL3 the `mul1` codebook) stays compressed. `CodedHead` (`serving/coded_head.py`) takes the
  `lm_head` slot, so vLLM's MTP proposer, which hands the draft model the target's head, shares it too, and both
  `compute_logits` paths pass its fp32 logits through a `logits_as_input` processor that scales and softcaps them.
  It compiles one program whose input is the step's sampled rows, on the `num_tokens` axis of serving's any-width
  programs (built for `max_num_seqs` × (1 + draft tokens) rows), over the codes, spelled per format and bound from
  the checkpoint's stored tensors: EXL3's factorized algebra; NVFP4 as the trunk spells a linear over a checkpoint
  weight, the constant `lm_head.weight` turned into its codes and scales by the trunk's weight speller, and, where the
  checkpoint stores `lm_head.input_scale`, the rows coded by its activation speller. That head is W4A4, as stock vLLM
  runs it: both operands reach the product as packed e2m1 pairs, so at sm_120 the head is offered the block-scaled
  tensor-core tile, and its logits stay f32. One launch serves a verify step's rows; whether they share one read of
  the codes is the schedule's choice, and a schedule that gives each row its own blocks reads them once per row,
  which at a few rows can cost more than the dense matmul it replaces. The program is compiled and measured at one
  row: the spellers name the rows' axis afresh in the buffers they add, so the program takes its input's one-row hint
  again after spelling, and each of its kernels is keyed at one row. On Qwen3.8-27B-NVFP4 the card holds 0.67 GiB
  of codes and scales where the decoded BF16 head took 2.37 GiB, and on an RTX 5090 the W4A4 head takes the e2m1 tile
  with its warps across the vocabulary: 0.44 ms at one or three rows, where the weight-only head's schedule read the
  codes once per row (0.62 ms at one row, 1.86 ms at three). The head
  program is a serving twin (`head-sym`) and a kernel of its own, so like any twin it takes its schedule from a
  measured row in the card's golden, and from the prior where there is none. Any other coded head decodes into
  vLLM's parameter in output-row blocks (`decode_exl3_blocks`, whose whole-tensor fold runs in float64, ~5 GiB for a
  vocab-sized head; the loader's NVFP4 math). An NVFP4 head stores exactly the vocab, so a row past the head
  parameter raises, where EXL3's rows past it are padding. The decoded forms are single-TP as well, and every form
  releases its coded host source after loading.
  Reading the checkpoint directly also skips a second full pass over the shards, which on a 2-bit MoE is ~29 GiB of
  expert codes this model owns none of. **An unsourced head raises**: vLLM's own strict weight-tracking check waives
  any parameter whose quant method defines `process_weights_after_loading`, which `ParallelLMHead`'s does, so nothing
  downstream would notice a head left at its construction garbage and the server would answer with noise while
  looking healthy.
  On a tied checkpoint `load_weights` then hands the loaded head to the runner
  (`adopt_embed_table`) so the runner drops its own ~2 GiB folded device copy and gathers from the SHARED raw table
  (the gemma embed-scale re-applies at gather in fp32 — the head must read the table unscaled). An **untied**
  checkpoint has no table to share, and `EMMY_GEN_EMBED_GPU` pages it for that case — see "The vocab table"
  under the device-footprint section. Either way it ends by
  releasing the allocator's free blocks to the driver (`reclaim_device_memory` — torch's `empty_cache`)
  **before vLLM's KV-cache profiling**: vLLM budgets `util × total − currently-used` off the
  driver's accounting and cannot see that a cached block is free. The reclaimed memory becomes KV blocks
  (gemma-4-12B on a 5090: 17.7k → 27.5k KV tokens, the difference between admission-queueing and beating stock TTFT
  on the 4K/4K c=8 workload). `forward` brackets each `self.attn[L](q,k,v)` with two emmy replays (pre/post), applying that
  layer's RoPE in between (A2). Uniform sliding-window (Qwen2-style `use_sliding_window`) and dual-chunk are rejected.
  **LoRA Llama:** `vllm_model_lora.py` registers `EmmyGenLoRAModel` for one FP16 Llama adapter slot. vLLM fills stable
  GPU buffers for the seven projection pairs and supplies a per-token adapter index; the model turns it into a mask
  and passes the mask and adapter weights to the runner's pre/post programs. vLLM still schedules mixed requests and
  runs paged attention. The deployment defaults to eager execution until mixed CUDA graph replay is validated.
  **GDN layers.** A checkpoint with GDN layers boots `EmmyGenHybridModel`, a subclass registered under its own
  architecture name. vLLM's hybrid flag (`IsHybrid`) belongs to the class: on `EmmyGenModel` it would switch every
  model emmy serves to hybrid KV-cache sizing. vLLM keeps each request's GDN state in its KV-cache blocks. For the GDN
  layers the runner computes (not the ones the fork hosts on a hyper-connection seam, above), one
  `_GdnStateLayer` per layer declares the layout to vLLM (the convolution history in the trunk dtype, then the
  fp32 matrix state) through vLLM's linear-attention backend for per-request state
  (`MambaAttentionBackendEnum.LINEAR`), whose metadata builder emmy extends. Per step and cache group, the builder
  takes every request's token range from vLLM's host copies and keeps the index of the KV-cache block that holds its
  state on the device. vLLM never zeroes a GDN state block, so the builder also zeroes the blocks of the requests the
  step starts (no token computed yet), before the forward. `_forward_gdn` reads nothing back from the device: a read
  would wait for the GPU to drain the work vLLM's async scheduling queues ahead of it. It runs the runner's GDN call
  for one request after another. Under speculative decoding a request owns one state block per verify row, in
  vLLM's layout: a verify step reads the state after the last accepted token and keeps the state after each of its
  rows in its own block, through the runner's per-row (`rows`) GDN programs, compiled for every verify width. Their
  states are scattered from the program's buffers into those blocks, since one paged output writes a single block. The
  builder derives from a vLLM builder that vLLM hands the accepted counts (on the device) and the draft counts (on
  the host, which tell a verify request from a prompt). `EmmyGenModel.__init__` refuses two settings on a model with
  GDN layers. It refuses prefix caching: a request keeps one state, with no snapshot for a cached prefix to resume
  from. It refuses every CUDA graph capture but decode-only (`FULL_DECODE_ONLY`): `_forward_gdn` runs over token
  ranges it reads on the host, and a captured step replays the ranges it was recorded with, which only a uniform
  decode step repeats. A captured step reads the block indices from the builder's own buffers, at a fixed address;
  a padding row runs on vLLM's null block 0, which no request owns.
  `serve --runner generate` picks the class and, when the checkpoint's `layer_types` contain `linear_attention`,
  captures decode steps only (no chunk capture), unless the caller already passed `--enforce-eager` or
  `--compilation-config`. A caller-supplied compilation config also faces the init refusal.
  **Images (Qwen3.5 / Qwen3.8).** `vllm_model_vision.py` registers `EmmyGenQwenVLModel`, vLLM's own
  `Qwen3_5ForConditionalGeneration` with `EmmyGenHybridModel` as its language model and `CompiledTower`
  (`vision_tower.py` above) in its tower's slot. The multimodal processor, each tower block's attention, the merge of
  the image embeddings into the token embeddings and the M-RoPE positions stay vLLM's; the tower's projections, MLPs,
  patch embedding and merger, and every decoder layer, are Emmy's. vLLM hands a multimodal model embeddings on every
  step, text steps too, so the token-embedding gather runs before the captured decode graph instead of inside it. The
  tower reads its tensors straight from the checkpoint, since the trunk's loader leaves vLLM's weight stream unread.
  `serve --runner generate` boots the class for a `Qwen3_5ForConditionalGeneration` checkpoint unless
  `--language-model-only` is passed. Text steps take the same tokens and logprobs as with the text-only class.
  `EMMY_GEN_VISION_GPU` keeps the tower's blocks in host memory ("The vision tower, and `EMMY_GEN_VISION_GPU`" under
  the device-footprint section).
  **Pipeline parallelism.** vLLM owns the pipeline schedule and hidden-state transport. Each `EmmyGenModel` rank uses
  `get_pp_indices` to load and compile only its absolute decoder interval; the first rank owns the embedding, the last
  owns the final norm and output head, and intermediate ranks return `IntermediateTensors`. Quantized checkpoint reads
  are filtered before shard files open, so a rank never reads or materializes another stage's coded weights, nor the
  token mixer and n-gram PLE the fork runs for a hyper-connection layer. Execution
  plan names and pack identity retain absolute layer numbers and the interval, preventing one stage's plans from being
  replayed on another. Pipeline hidden buffers use `runner.residual_dtype`, not vLLM's blanket model dtype: the marked
  Laguna EXL3 and gpt-oss MXFP4 contracts therefore preserve their fp32 residual streams across ranks while q/k/v and
  attention stay fp16.
  A later stage blocks on the earlier one for a whole forward, so two deadlines bound every forward pass at two
  stages: vLLM's `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` (default 300 s, raisable) and the NCCL collective watchdog,
  which fired at 600 s on the 16× V100 DeepSeek V4 deployment whatever `TORCH_NCCL_ASYNC_ERROR_HANDLING` was set to.
  A program that needs longer per forward cannot be served there, or measured there; bench it alone first.
  The coded output head remains whole only on the last rank (`tp_size == 1` within that pipeline stage); no
  `ParallelLMHead` or decoded copy is allocated there. Profile batches above one row execute the coded compiler program
  row-by-row, while captured decode requires one sampled row. Speculative decoding is unsupported with pipeline
  parallelism.
  **Speculative decoding (MTP drafter, vllm#41745 — gemma-4-assistant).** vLLM's drafter shares the target's embedding
  by reaching into `target.model.embed_tokens` (stock model classes nest their trunk under `.model`; the emmy trunk lives
  in the runner instead). So — only when a draft is configured — the model exposes a thin `.model` shim
  (`_EmmyTargetInner`) whose `embed_tokens` (`_SharedRawEmbedding`) gathers RAW rows from the SAME tied embed/`lm_head`
  tensor the runner adopts (no copy); the gemma-4 drafter applies its own `sqrt(hidden)` normalizer, matching the
  runner's folded embed-scale. The KV cache is genuinely shared through vLLM's own attention-layer registry — the
  drafter's Q-only layers read K/V from the target's real `Attention` layers. A target whose embedding is scaled must
  share its tied `lm_head` tensor, since the drafter applies the scale itself; a one-time check at the end of
  `load_weights` verifies that (not in the gather itself — vLLM compiles the drafter's forward, and dynamo can't trace
  `data_ptr()`). **Qwen3.5-family MTP heads** (`vllm_model_mtp.py`) are served by `EmmyMTPModel`: the target's
  constructor renames the draft's stock head architecture to it (vLLM caches a class per architecture name), and its
  programs come from `EmmyGenRunner.create_mtp` — the prologue `fc(cat(norm(embed), norm(hidden)))`, the head's
  attention layer split around vLLM's paged attention like a target layer, and the final norm. The head's layer
  compiles at the target's widths (`prefill_widths`), so a drafter step over a prefill chunk runs the static twin. A
  quantized checkpoint's head streams from the shards as the trunk does (`load_quantized_split` with `mtp=True`), and its
  coded weights bind by the checkpoint key the loader read each one from, so the head's layer never resolves to the
  trunk's layer 0. A coded checkpoint can store the head dense (NVIDIA's NVFP4 Qwen3.8 keeps `mtp*` in BF16): the
  layer's programs are then dense too, and the serving twins trace them as its own (`pre16-mtp`, `post-sym-mtp`), since
  the trunk's spelled twins no longer carry it. vLLM's proposer keeps the draft KV cache, positions and sampling. From
  vLLM 0.25 it reads the width of the draft's own `embed_tokens` before it shares the target's, so the head's `.model`
  holds a placeholder of that width and no row, and it reads a vision target's image token as `image_token_index`
  off any class outside its list of stock ones, which the vision class sets on its config. `forward` branches on
  `num_tokens`: the decode hot path (`≤ bucket`) runs `_forward_device` (q/k/v + attn_out stay CUDA tensors through
  RoPE + attention, no host hop); prefill runs the symbolic device programs. Select via `--runner generate` +
  `--hf-overrides '{"architectures":["EmmyGenModel"]}'` + `--dtype float16` (the `serve --runner generate` branch defaults
  this for seam coherence; explicit `--dtype bfloat16` runs a BF16 residual stream). Registered in `__init__.py`.
  **Whole-step CUDA graphs are the `emmy serve
  --runner generate` DEFAULT — decode AND chunk/mixed steps**: no `--enforce-eager`; instead a `--compilation-config`
  with `cudagraph_mode: FULL` (full cudagraphs need no torch.compile — vLLM wraps the model in its
  `CUDAGraphWrapper`) and
  `cudagraph_capture_sizes` laddered up to `--max-num-seqs` PLUS token-count chunk rungs spanning the prefill
  widths (`_chunk_capture_rungs`: dense where short prompts land, geometric above, plus the exact chunk width —
  the chunk twin's exact grids — and the rider top, served by the chunk+decode row split whose `out=` copies
  record into the graph). vLLM dispatches every step by PADDED token count, so a partial tail chunk or a mixed
  prefill+decode step pads to its rung and rides the symbolic programs (`run_device_sym`) under the capture —
  eager mixed steps' per-program host framing and per-step staging D2D were the measured c64 TPOT loss, and the
  eager symbolic-prefill burst the short-prompt TTFT loss (2026-08-12 5090 re-baseline). Mixed-batch FULL
  capture requires an attention backend declaring `AttentionCGSupport.ALWAYS`, so the emmy arm passes
  `--attention-backend TRITON_ATTN` (FA2 declares uniform-batch support only; on such a backend vLLM silently
  downgrades FULL back to FULL_DECODE_ONLY — the pre-chunk-capture behavior, also restorable explicitly with
  `EMMY_GEN_CHUNK_CAPTURE=0`, which drops the rungs and the backend override too). A capture size above
  `--max-model-len` (only the rider-top rung can be) is safe ONLY because the plugin patches vLLM 0.23's
  dummy-run seq lens (`vllm_patches.py`): unpatched, `_dummy_run` fills every dummy request's seq_len with the
  step's token count, so an over-model-len capture size overruns the block table's
  `cdiv(max_model_len, block_size)`-page rows — TRITON_ATTN's unmasked block-table load then feeds garbage page
  ids into its K/V loads (capture-warmup illegal memory access, reproduced standalone: clean at 4096, faulting
  from 4097, at head_dim 256 AND 512 — head width is irrelevant), and FLEX_ATTENTION fails the same arithmetic
  loudly in its sliding-window block-mask shapes. Reported upstream as vllm-project/vllm#53658; the patch goes
  away once the vllm pin reaches a release that closes it. 5090-measured with the earlier 2112 rung cap (2026-08-15,
  fcbc880f+fix tree, medians of 3): small_c1 256/256 TTFT 90.4 → 72.2 ms (capture off → on; stock 66.5 — the
  1.36x gap closes to 1.09x)
  with TPOT unchanged, and c64 np256 on the capped lane TPOT 34.9 → 33.1 ms, 1243 → 1255 tok/s, greedy chat
  outputs content-identical. Capture sizes at or below
  the decode bucket run the static
  decode twin; sizes above it capture the device-resident symbolic programs — both paths are capture-validated,
  `test_gen_capture_gpu` (the two-size live-replay test, the rider-split capture test), and BOTH drop their
  output clones under the outer
  capture (`run_device_sym` mirrors `run_device`'s captured no-clone branch — the graph's fixed kernel order
  makes the views safe, and the per-layer clone D2D nodes leave the captured graph; the uncaptured paths keep
  the clone); over-bucket capture was worth +10.6% req/s at c=64,
  and a decode bucket matched to the concurrency beats riding the symbolic captures — the bucket-64 golden set
  took c=64 TPOT 35.4 → 22.5 ms, and the bucket-8 set (m8 goldens, 2026-07-25) took c=4 TPOT 19.6 → 18.9 and
  c=8 21.4 → 20.6 on the same per-lane-knob rule). The mixed prefill+decode cells take a second per-workload
  knob, the CHUNK QUANTUM: `EMMY_GEN_PREFILL_BUCKET=2048` + `--max-num-batched-tokens 2056` (chunk width +
  bucket-sized rider headroom; m2048 goldens 2026-07-26) pipelines queued prompts in ~200 ms static-twin steps
  instead of ~500 ms 4096-chunks — c=4 TTFT 1363 → 1063 and c=8 1828 → 1014 on the 5090, both below stock —
  and as a side effect the smaller profiling dummy peak restores KV capacity to stock parity (38k vs 24k
  tokens at util 0.96). Under the
  outer capture,
  `_Program.run_device` detects `torch.cuda.is_current_stream_capturing()` and issues the raw launch sequence
  (`run_once`) instead of its own graph machinery — nested stream capture and graph launch are both illegal in a
  capturing stream — so the whole decode step (embed + 48× pre/RoPE/paged-attention/post + final norm) records
  into ONE vLLM graph and the ~2-per-layer host launches vanish at replay. Opt out with vLLM's own
  `--enforce-eager` (forwards untouched; also forced automatically when `EMMY_GEN_DECODE_BUCKET=0` — nothing is
  capturable then); a caller-supplied `--compilation-config` wins over the default. Steps wider than the top
  rung (and, under speculative decoding or `EMMY_GEN_CHUNK_CAPTURE=0`, every chunk/mixed step) stay eager by
  construction.

**The capture ladder under speculative decoding.** vLLM rounds every requested capture size UP to a multiple of
`query_len = num_speculative_tokens + 1` (`CompilationConfig.adjust_cudagraph_sizes_for_spec_decode`, guarding vLLM
issue #28207), then pads each step to the first captured size at or above its width — so the runner routes on the
PADDED width, never the real one. A sparse power-of-two ladder loses every rung to that rounding whenever `query_len`
is not itself a power of two: at depth 2 (`query_len` 3) the `16` and `32` rungs become `18` and `33`, one rung ABOVE
the decode bucket each existed to serve, and every steady-state verify step then misses its static twin and runs the
symbolic masked-tile program. The cost is kernel quality, not launch overhead — vLLM still captures the whole step at
the padded size, so nothing runs eager. The ladder is therefore built from DENSE candidates (mirroring vLLM's stride-8
default), each FLOORED to a multiple of `query_len`: flooring only moves a rung down, so the bucket's own rung stays
reachable and vLLM's round-up becomes a no-op, while density removes the leftover padding. The invariant the tests
assert, parametrised over depths 1/2/3/5: **for every reachable verify width, the first rung at or above it is still at
or below the decode bucket.** Overshoot WITHIN the bucket is nearly free — doubling the padded rung costs under 1% of
TPOT, since a decode step reads the weights once regardless of width — so a bucket should be chosen for kernel
coverage at that width, not for tightness against the verify width. Overshoot PAST the bucket is the fatal case.
`gen_runner._warn_symbolic_decode` reports once per width when a decode-shaped step misses the twin: the twins audit
only covers widths it is handed, so without that line a rung one step above the bucket looks like ordinary symbolic
traffic.

## Batched modes — `EMMY_SERVING_BATCHED=1` (symbolic seq) and `EMMY_SERVING_STATIC=1` (static extents)

The default path is symbolic-seq, **one sequence per forward** (`batch_cap = 1`). Two opt-ins run a whole scheduler
step as ONE padded batched forward instead (`runner.forward_hidden_states_batched`). In both, the batch cap is
**vLLM's own `max_num_seqs`** (`vllm_config.scheduler_config.max_num_seqs`), read at init — the batch is sized by the
standard `--max-num-seqs` flag, not a separate emmy knob (the toggle is boolean; the size comes from what vLLM hands
us). Mind the default `max_num_seqs=256`: the buffer set allocates at `(max_num_seqs, max_seq_len)` capacity, so pair
either opt-in with a sane `--max-num-seqs` and a workload-sized `--max-model-len`.

- **`EMMY_SERVING_BATCHED=1` — the preferred batched mode.** The trace keeps `seq_len` symbolic with the batch extent
  baked at the cap; each step pads only to the **step's longest sequence** (not `max_seq_len`), sizes the grids to it
  (`set_sym_values`), and replays the captured graph for that seq_len (one capture per distinct S, the same LRU cache
  as the per-sequence path). Uniform-length steps pad nothing; mixed steps waste only the intra-step length spread —
  the remaining padding waste is what the cu_seqlens varlen work (follow-up #1) removes.
- **`EMMY_SERVING_STATIC=1`** builds ONE fully-static `(N, max_seq_len)` program (static extents on both axes) and
  pads every step to `(N, max_seq_len)`. Zero waste only when all requests are exactly `max_seq_len`; kept as the
  fixed-shape stand-in (static traces need no masked tiles at all). Takes precedence if both vars are set.

Padding is safe in both: causal masking makes a row's real prefix independent of its right-padding (a token attends
only to earlier positions), and dummy rows below the cap are never read out. Historically the symbolic-seq kernels
miscomputed batch>1, which is why only the static mode existed; the root cause was the serving capacity-buffer path's
**TMA descriptors baking allocation-shaped strides** (a batch axis above the symbolic seq axis has a `seq_len`-dependent
global stride, so batch row 0 was right and every higher row read shifted garbage — invisible at `batch_cap = 1`).
Fixed in `backend/cuda/program.py`: symbolic-src descriptors re-encode at the RESOLVED shape per sym key, cached
beside the per-S graph cache (`_descs_now`); `tests/serving/generation/test_runner_batched_gpu.py` pins both modes per row
against eager, and the batch {2, 4, 32} × seq matrix in `tests/compiler/ir/test_dynamic_shapes.py` pins the kernels.

## Execution model (v2: captured graphs) and its known costs

Each sequence runs **individually** through the compiled dynamic-seq_len program (batch axis is compile-time fixed at
1), as a captured whole-program CUDA graph (one host launch) replayed over a single capacity-sized buffer set, with the
request's torch inputs copied into the buffers' prefix device-to-device (no host hop) and the output handed back
as a torch view of the output buffer. One captured graph is cached per
distinct seq_len (bounded LRU); a new length pays one capture (~one forward) on first sight, then replays. The captured
graph removes the per-launch dispatch overhead and the ~hundreds of host calls the uncaptured loop made — the
precondition for fast low-concurrency serving. (Measured A/B is ~flat today: the uncaptured `run_once` loop already
queues launches async, so the Python dispatch overlaps GPU execution and stays hidden while the symbolic kernels are
slow — 0.6B at S=32 ≈ 32 ms GPU. The win materializes once those kernels are fast enough that dispatch stops hiding;
the captured path is in place for that.) Low-concurrency latency is representative; high-concurrency throughput
structurally trails stock vLLM's packed-batch prefill — that gap measures the integration, not kernel quality.
Recorded follow-ups, in impact order:

1. **Packed-varlen attention** (cu_seqlens-aware SDPA tiles) — run vLLM's whole packed batch in one launch at *mixed*
   lengths; the general form of the throughput fix. At concurrency 1 (no batching) emmy is ~1.5× stock; the rest of
   the concurrency-32 gap is batching. Step (a) — batch-correct masked tiles + the symbolic-seq batched program — is
   **done** (`EMMY_SERVING_BATCHED`, see the batched-modes section above); remaining is (b) cu_seqlens varlen tiles so
   one launch handles mixed lengths with no padding at all (its own session — the ragged row→sequence mapping in the
   attention schedule + the mask derivation from `cu_seqlens`).
2. **Zero-copy device I/O** — **done**: `forward_hidden_states` takes/returns torch CUDA tensors; the buffers are torch
   tensors the runtime borrows, filled device-to-device on torch's stream — no GPU↔host round-trip
   (`upload_prefix_device` / `output_prefix_device`). The only residual host touch is `positions.cpu()` for span
   boundaries.
3. **Device-side causal mask** — host build + upload **removed**: the `(1,1,S,S)` mask is now built once per S as a
   device tensor (`runner._mask`) and copied into the prefix device-to-device. Still open: an in-kernel `j <= i`
   predicate would drop the mask input + its per-request D2D copy entirely.
4. **Single capacity-baked graph** — would collapse the per-S cache to one graph, but needs every symbolic-M kernel to
   be correct at an oversized (capacity) grid; today several aren't (swizzle decode + staged loads read OOB). Future
   work.

## Serving constraints

- `--max-model-len` ≤ `DYNAMIC_DIM_MAX` (4096, `compiler/trace/dynamic.py`) — the runner raises at startup otherwise.
  Qwen3-Embedding natively supports 32k; raising the cap means re-examining the `torch.export.Dim` bounds and the
  rotary buffer (`_SlicedRotary` precomputes `DYNAMIC_DIM_MAX + 1` positions).
- `--enforce-eager`: the **embedding** plugin still serves eager — vLLM never torch.compiles an undecorated OOT
  class, and enforce-eager keeps the engine from capturing around the runner's own kernel launches. The
  **generative** path no longer needs it: `run_device` is capture-aware and `serve --runner generate` defaults to
  whole-step decode graphs (see `gen_runner.py` above). A checkpoint with GDN layers is the exception: it serves
  eager (see `vllm_model_gen.py` above).
- Startup compiles the whole model (~1–2 min for 0.6B warm-cubin-cache; first boot pays ptxas). `EMMY_CUBIN_CACHE`
  persistence across container restarts is what keeps reboots fast. **`EMMY_PACK_DIR`** cuts the rest of the warm
  boot: `EmmyForwardRunner.create` keys an execution-plan pack (`compiler/backend/pack.py`) on model id + config
  hash + serving shape — a hit loads binary-keyed plans (`CompiledProgram.build_from_plan`) and skips trace, pass
  pipeline, fork resolution, and codegen entirely (weights still bind from the checkpoint via the plan's
  `source_path` refs); a miss compiles in full and writes the pack for the next boot. Any mismatch — retune under
  a different config, ptxas change, evicted cubin — silently falls back to the full compile; a changed golden
  recompiles only the programs whose rows it changed (next bullet).
  The generative arm's key drops the model id (a baked image resolves the model to a snapshot *path* offline while
  the warm boot uses the hub id) and excludes only `eos_token_id` from the config digest: EOS is generation policy
  consumed after the forward and cannot change a twin program, so base/IT checkpoints with identical tensor geometry
  share their weight-independent plans. Architecture and geometry fields remain in the digest. The key also adds
  `quant_sha`, the loader's digest of the checkpoint's compression declaration. That entry is load-bearing, not
  defensive: the twin is built from a config **stripped** of its
  compression scheme, so two rungs of one coded conversion — same architecture, different per-tensor rates and
  therefore different coded extents — hash identically on `config_sha` alone and would share one pack, each warm
  overwriting the other's plans. A marked architecture precision rewrite that runs before trellis spelling also adds
  an explicit semantic-contract field; this keeps pre-contract packs from bypassing the cold-trace rewrite.
  On a generative pack **miss**, one session-scoped `PlanTemplateCache` also collapses repeated layer profiles within
  that same boot. Its exact graph key retains names, node order, shapes/dtypes, scalar fields, aliases and every hint,
  but replaces checkpoint `source_path` / ordered `source_parts` addresses with binding slots. A hit instantiates a
  fresh plan with the current layer's real paths before source loading, program construction, or pack serialization;
  mutable buffers, constants, descriptors and CUDA graphs remain per-program. The cache is intentionally in-memory
  only: the pack remains the sole cross-boot artifact and validity contract.
- **The pack is keyed per program by the golden rows its compile read.** The directory and the manifest's
  environment carry no golden digest; each program's entry does. While compiling a program, every evidence lookup
  of the greedy pick records the exact identity it asks for (`policy.greedy.evidence_reads`): the fork's kernel, the
  pieces a priced cut or split leaves, the readers a layout arm settles, the kernels a failure check names. The
  plan template cache keeps those identities with each template and records them again on a hit. The entry keeps
  them, beside a digest of the evidence they reach in the tune DB (`SearchDB.evidence_digest`), where the golden
  rows in scope are imported beside the rows this machine measured: the live regime's rows of those kernels (sizes,
  schedule row, status, median), the routing rows stored on them, the same for every piece those routing rows
  reach, and whether the regime holds any clean row at all (a compile with none prices no arm from its pieces, so
  it looks no piece up). So a program's row set is known before it compiles again: its previous compile named it,
  and the load imports the scope now in force and reads those kernels' rows from the DB. A program
  the pack does not hold compiles, as before. The manifest also keeps the card's scope digest (file bytes, no lift):
  while it holds, the load compares nothing. When it moved, the load imports the scope into the tune DB — the import
  the first compile needs anyway, which lifts every file in scope once — and recomputes each entry's digest. An entry
  whose digest moved compiles again, and so does every other twin of its wrapper (the programs binding the same checkpoint tensors), because the
  first twin built settles each weight's layout for the rest. Every other entry loads; when none moved, the manifest
  takes the new scope digest. The rows the box itself measured are evidence those compiles read, so they are part of
  each digest; a change to them alone, with the scope unmoved, is not looked for. The first boot after this
  rule landed misses every existing pack once: the golden digest left the directory name and the card joined it, so
  the boot compiles in full and writes the pack under its new name (delete the old directories). From then on a
  golden edit no longer moves the directory, so copying a pack under a new key and rewriting its digest is never
  needed. The embedding runner keys its one program the same way, and native export writes the same evidence into
  its standalone manifest, which nothing checks: an existing native pack is served as named.
- **`--revision` reaches the runner, as a tagged id.** vLLM keeps the repo id and the revision in two fields and only
  the id ever reached emmy, so the runner re-resolved the checkpoint off the repo's DEFAULT branch while vLLM's config
  came from the pinned one. Both shims now compose `<repo>@<revision>` (`pinned_model_id`) and hand the runners that
  one string; every resolver splits it (`loader.safetensors.split_revision`), so detection, the snapshot, the coded
  allocation sidecar, the `lm_head` siblings and the pack key all land on the same commit. It matters for a repo that
  publishes one rung of a conversion per branch — the rungs differ in exactly the per-tensor bit allocation the shape
  keys, the goldens and the coded twins carry. An unpinned load of such a repo warns loudly and names the branches
  (`warn_if_unpinned`, the library half of `warm.sh`'s hard refusal). A local checkpoint path passes through untouched,
  including when vLLM's offline resolver retains the original revision after replacing the repository id with an
  absolute snapshot path. The boot logs the RESOLVED snapshot directory, the scheme summary and the digest, which is
  how a running server can be checked against the rung it was asked for.
- The shared buffer set is allocated at `max_seq_len` (`--max-model-len`); every accepted request (S ≤ `max_seq_len`)
  uses the captured-graph path. The S²-attention scratch dominates that allocation (0.6B at 4096 ≈ 15 GB), so lower
  `--max-model-len` for bigger models / smaller cards.
- The runner's weights and activations are torch tensors the runtime borrows, so vLLM's memory profiler counts them
  inside `--gpu-memory-utilization` (the attention-free model needs no KV cache, so vLLM's own budget is
  tiny). The GENERATIVE arm has the opposite problem — it needs a real KV cache, and vLLM budgets
  `util × total − currently-used`, so the default 0.90 line can fall below the emmy residents and fail the
  min-KV fit at long `--max-model-len` (gemma-4-12B at mml 8448: 1.37 GiB left of the 1.7 needed). `emmy serve
  --runner generate` therefore defaults the emmy arm to `--gpu-memory-utilization 0.97` (stock keeps 0.90; an explicit
  flag wins).
- **DeepSeek V4 (`deepseek-ai/DeepSeek-V4-Flash-0731`) serves the published checkpoint at TP8 × PP2.**
  The pieces above — the fork's attention hosted per layer, the native-naming loader lane with its `.scale` ue8m0
  block scales and compressed MXFP4 routed experts, every routed expert sliced across the tensor-parallel ranks with the
  group all-reduce summing the slices, the carrier-width pipeline transport — are implemented and gated (see the
  hyper-connection section), including a real-engine TP2×PP2 greedy-parity test on a small config. Decode is captured
  up to the decode bucket (capture sizes 1 to 16): with every rank running the same picks, the fixed-slot expert tier
  serves the hyper-connection seam too, a batch's rows one after another. The 16× V100 boot serving mixed
  prefill/decode, its memory and KV numbers, and greedy agreement against the fork's own implementation are recorded
  in the recipe's `RESULTS.md`. The prebuilt serving image with its warmed pack is published
  (`cloudriftai/vllm-emmy-deepseek-v4-flash-0731`) and the model's recipe serves it at the checkpoint's full
  1,048,576-token context. It was warmed at 4,096: the pack is keyed on the prefill and decode widths, not on the
  context length, so it hits at both. The equal-envelope A/B against the plain fork is
  `experiments/DeepSeek-V4-Flash-0731/emmy_ab_v100_sxm3/RESULTS.md`: faster on one request, level at 8 concurrent.
  That report names what is left against the fork: the 8-row decode step, the 4,096-token post program and start-up.

## Quantized KV — `--kv-cache-dtype fp8_e4m3` (generative)

emmy owns no KV cache. The generative carve runs vLLM's paged `Attention` (and its cache) between the `pre` and
`post` programs, so the cache dtype is entirely vLLM's: `--kv-cache-dtype fp8_e4m3` is an ordinary passthrough flag
on both arms of `emmy serve --runner generate` (nothing in `commands/serve.py` reads it), and it **doubles the KV token
capacity** out of the same byte budget — the emmy arm's `--gpu-memory-utilization 0.97` needs no adjustment, since
fp8 halves the bytes per token rather than changing what the budget is. Measured on `Qwen/Qwen3-0.6B` at
`--max-model-len 4096`, 32 GB RTX 5090: 264 048 tokens out of 28.2 GiB (fp16) → 518 224 out of 27.68 GiB (fp8), i.e.
exactly 2x per byte. Decode cost is unchanged (TPOT 2.85 → 2.70 ms median at concurrency 4).

The one emmy-side piece of glue is in `EmmyGenModel._attn_aliased` (the A4 alias tail, which reimplements
`Attention.forward` minus its output allocation). vLLM's own `forward` has two quantization steps around the
backend call, and the alias tail must agree with it or fall back:

- **query quantization** (`attn.query_quant`, built when `kv_cache_dtype` starts with `fp8` **and** the selected
  backend advertises `supports_quant_query_input`). Whether it fires is a BACKEND property, not an fp8 property:
  FlashAttention and Triton say yes on any CUDA device, while FlashInfer — what vLLM auto-selects for fp8 KV on
  sm_120, FlashAttention having dropped out of the candidate list — additionally requires TRTLLM attention, i.e.
  SM100. So a 5090 deployment never reaches this, and an SM100 or `VLLM_ATTENTION_BACKEND=TRITON_ATTN` one reaches
  it on every layer of every step. The tail replicates the quantization rather than bailing (bailing would cost the
  alias entirely on those backends). The attention OUTPUT keeps the PRE-quant query dtype, which is what the post
  twin's `attn_out` backing already is — so the backing's dtype check runs against `q` before the quantization, not
  after.
- **`calculate_kv_scales`** (`--calculate-kv-scales`, deprecated in vLLM 0.23 and off by default) stays a bail: the
  flag is one-shot and self-clearing, so the fallback module call computes the scales, clears it, and the alias
  resumes from the next step. Without it — and without scales in the checkpoint — q/k/v scales are simply **1.0**,
  i.e. the cache stores fp8 values of k/v directly.

One operational note the A/B surfaced: `--gpu-memory-utilization 0.97` demands ~30.4 of the 5090's 31.3 GiB free at
startup, so *any* other process on the card (a sibling kernel A/B holding 0.5 GiB was enough) fails the boot on
vLLM's free-memory check. Nothing to do with fp8 — but an fp8-KV deployment sized against a full card inherits it.

## Device footprint sets admission capacity (generative)

The generative arm's throughput on long-request batched workloads is set by how many sequences vLLM can
admit, and that is decided by emmy's device footprint rather than by kernel speed.

**Mechanism.** The runner holds its trunk weights, activation arenas and scratch slabs in torch tensors
the runtime borrows, claimed before vLLM's memory profiler runs; vLLM budgets the KV cache as
`util × total − currently-used`, i.e. out of whatever is left after emmy has already claimed its
residents. Every byte of emmy's non-KV footprint therefore comes straight out of the
KV cache, and the KV cache is what caps concurrency: a request needing `input + output` tokens of KV
consumes that much of a fixed pool, so a smaller pool admits proportionally fewer streams and queues or
**preempts** the rest (a preempted request recomputes its prefill — wasted work that yields no token).

**Scale of the effect.** Against stock vLLM at the same utilisation on gemma-4-12B, emmy's larger
footprint costs on the order of half a GiB of KV, which on the 4k-in/4k-out batched workload is the
difference between sustaining roughly seven concurrent streams and roughly five and a half. Throughput
tracks that ratio almost exactly. It is not a kernel effect and cannot be recovered by tuning kernels.

**`--gpu-memory-utilization` does not recover it.** Raising it far enough to match stock's KV budget
leaves no headroom for allocations vLLM's profiler does not reserve — under speculative decoding the
rejection sampler's transient buffers then fail at first use — and raising it further exceeds the free
VRAM at startup and refuses to boot. The footprint has to shrink; the knob cannot substitute.

**Where the footprint goes, and the actionable invariant:** the symbolic programs are built at
`capacity = max_tokens` and the prefill twin at `prefill_bucket`, so the buffers are sized by the
*serving shape*, not by the widths a lane actually reaches. A single `[max_tokens, intermediate]` fp16
intermediate is already hundreds of MB. **A lane that only ever schedules `prefill_bucket`-sized chunks
still pays for `max_tokens`-row buffers** — so the first place to look when reclaiming footprint is
`BufferArena` occupancy measured against the widths a deployment can actually reach.

`capacity` defaults to the dynamic-dim cap and is deliberately NOT derived from
`max_num_batched_tokens` — the pack key carries it, so tying it to a scheduler knob recompiles the whole
program set every time a lane is retuned. **`EMMY_GEN_PREFILL_CAPACITY` pins it instead**, and
`emmy serve --runner generate` moves its `--max-num-batched-tokens` default (`capacity + decode_bucket`, the
rider headroom) to match. Reach for it when the arena is competing with the KV cache rather than with
nothing: a model that fills the card with weights pays for every token of capacity it never serves.

### The vocab table, and `EMMY_GEN_EMBED_GPU`

The runner's other large resident is the token-embedding table, and it does not scale with the serving
shape at all — it is `vocab x hidden` in the trunk dtype, over a GiB on a modern vocab (GLM-4.5-Air:
151552 x 4096 fp16 = **1.156 GiB**). On a **tied** checkpoint it costs nothing beyond the head, because
`adopt_embed_table` shares the one tensor. An **untied** checkpoint has no such route: the table is a
second full-size resident, and on a card the weights already fill it is competing directly with the KV
cache.

**`EMMY_GEN_EMBED_GPU` pages it**, as `EMMY_GEN_EXPERTS_GPU` pages the routed experts (below). It is how many pages of
the table the device holds, a page being 256 rows. Unset, or at the table's page count, the table sits in device memory,
torch gathers from it, and the host keeps no copy (the host gather reads the device table). Below that the table is a
paged buffer (runtime `ARCHITECTURE.md`, "Paging"): its home is pinned host memory mapped into the device's address
space, a mapping of its own at the table's size registered with the driver (`cudaHostRegister`), as the expert pages
are; torch's pinned allocator would round it up to a power of two, 4 GiB for a 2.37 GiB table. The gather is one
compiled program, torch's indexing traced as native generation's embedding is, which reads each row through the page
table. The pager moves the pages a step touches into the device slots and reads a page that gets no slot in place over
the link. The gather takes any number of rows, so one launch may list every page, and every page of the budget is a
slot: none is resident, and the home holds the whole table. **Zero holds no page**: nothing can move, so the plan has no
inspector and no paging program, and the pager binds a page table that points every page at its home, once. Either way
the gather is a device-side launch, so whole-step decode capture records it. Host memory does not double: the numpy
table the oracle and the prefill fallback read is rebound to a view of the pinned home. vLLM's MTP drafter gathers from
that home too, because its proposer shares the target's `embed_tokens` (`_SharedRawEmbedding`), which reads the runner's
table; the home holds the table's rows wherever the pager also keeps a copy. The home's device view is on the rank's
own device: one on device 0 opened a CUDA context on rank 0's card from every other rank of a tensor-parallel group. At
zero pages on a V100 SXM3 (Qwen3.8-Flash-Next, 248,320 x 2,560 fp16) the gather reads a 4,096-row prefill chunk over the
link in 7 ms and a decode row in 9 us.

A page is a block of rows, not one, because the paging program ranks every page against every other on each step:
NVIDIA's Qwen3.8-27B-NVFP4 table (248,320 x 5,120 BF16) is 970 pages of 2.5 MiB, with tables of a few KB.
Byte-pair vocabularies list their tokens in merge order, roughly by frequency, so the rows a step reads cluster in
the low pages. The page enters the kernel's index arithmetic and nothing else; the slots enter nothing a kernel, a
schedule or a golden sees, so the gather is one kernel at every budget below the page count, and its row is
recorded unpaged, as the `embed-sym` twin, compiled and measured at one row (a single request's decode step).
NVIDIA's Qwen3.8-27B-NVFP4 recipe golden holds it.

The price of reading in place is PCIe latency per embedded token, about `2 x hidden` bytes each, so it scales with
a step's width and with the link. Measured with torch's gather from the mapped table on a 5090 sitting on a
**gen5 x1** link (3.6 GB/s — a slot-limited box, not the format's fault): 22.6 us for an 8-token decode step and
1.25 ms for a 512-token prefill chunk, against a device-resident gather's 3.4 us flat. On that model those are
0.02 % of TPOT and 0.1 % of TTFT. On a **gen5 x16** link, with NVIDIA's Qwen3.8-27B-NVFP4 on an RTX 5090 at the same
KV cache size, one boot per budget:

| Pages on the device | Device after graph capture | TPOT at batch 1 | Host memory in use |
|---|---:|---:|---:|
| 970, the whole table | 29.47 GiB | 23.16, 23.19 ms | 8.11 GiB |
| 128 | 27.74 GiB | 23.36, 23.39 ms | 8.51 GiB |
| 0 | 27.10 GiB | 23.14, 23.17 ms | 8.19 GiB |

Every budget gives the same greedy tokens and logprobs. With no page on the device, the captured gather of 1, 16 or
64 rows takes 8.2, 10.4 or 20.5 us, against torch's 6.3, 6.4 or 7.9 us from device memory, and the 2.37 GiB the
device gives up become KV cache (at 0.97 utilization the same placement held 393,991 tokens against 333,496, through
the mapped-memory switch this budget replaced). A partial budget costs more
than none here: the paging program runs every step, and a miss copies a whole 2.5 MiB page for one row, so gathers
of uniformly random rows at 128 slots take 0.21, 0.84 or 2.78 ms. It is still strictly a *reclaim* budget — leave it
unset wherever the card has room, because the device gather is faster and needs no pinned host memory.

### The vision tower, and `EMMY_GEN_VISION_GPU`

A vision-language checkpoint served with its images (`EmmyGenQwenVLModel`) holds one more resident that a text
request never reads: the vision tower, 0.86 GiB on Qwen3.8-27B, as `CompiledTower`'s programs (`vision_tower.py` in
the module map) beside one activation arena.

**`EMMY_GEN_VISION_GPU` pages it**, as `EMMY_GEN_EXPERTS_GPU` pages the routed experts and `EMMY_GEN_EMBED_GPU` the
embedding table. It is how many of the tower's blocks the device holds. Unset, or at the block count, every program
binds its weights on the device. Below it, each block's projection weights (q/k/v, the output projection, the MLP's
two) are pages of the runtime pager: a pool per weight, one page per block, its home pinned host memory at its own
size, in the layout the block's kernels read the weight in. The norms, the biases, the patch embedding and the merger
stay on the device (0.09 GiB, nearly all of it the merger's). A block's programs declare their projection weights
paged with no slot of their own, so the compiler splices no paging program into them, and each reads its page
through that block's entry of the pool's page table. The blocks run in order, so the tower writes the page list
itself: before a block, one run of the pager's step over every pool (`paging.listed_paging`) moves the block's pages
into the slots of the least recently used ones. An image reads the tower over the link once, and a text request
never touches it. Every image runs the blocks in the same cycle, which never hits what the last image left in the
slots, so one block of the budget is the slot and the rest are the first blocks, resident: they never move and their
pools' homes do not hold them. Zero reads every block in place, where a matmul reads its weight again for every
tile of rows: vLLM's tower read that way took 1.4 s for a 1,024-token image.

A paged weight cannot feed a TMA descriptor, which holds a fixed address, so the paged programs stage their weights
with cp.async. The recipe golden's tower rows are the cp.async forms of its TMA schedules at the same tiles, recorded
with the weights paged (`emmy run --golden ... --paged p_qkv_weight --record-greedy`), and the tower on the device
takes them too: within 4 % of the TMA rows per program, and its outputs are the same bits.

Measured on the x16 RTX 5090 with NVIDIA's Qwen3.8-27B-NVFP4, one session, at the same KV cache size:

| Tower | Device after graph capture | Tower, 196 tokens | Tower, 1,024 tokens | TPOT at batch 1 | Host memory in use |
|---|---:|---:|---:|---:|---:|
| none (text only) | 27.10 GiB | | | 23.19, 23.21 ms | 7.8 GiB |
| on the device | 28.23 GiB | 8.9 ms | 40.7 ms | 22.70, 22.70 ms | 9.8 GiB |
| one block on the device | 27.57 GiB | 25.8 ms | 58.7 ms | 22.72, 22.72 ms | 10.3 GiB |

The tower times are steady images. The first image at the narrow width also captures its graphs: 16.7 ms on the
device, 100.7 ms paged; vLLM's profile run at boot, the first wide image, takes 0.45 and 6.8 s, which the device's
first read of the pools' home (33 ms more than a later one) does not explain. Paging adds one read of the tower over
the link per image, 17 to 18 ms, the pager's copy moving 28 MB per block; vLLM's own tower, which forward hooks staged
one block at a time before this, took 26.1 and 55.0 ms. The paged tower's outputs equal the resident tower's bit for
bit, so the answers and logprobs do too. What the paged boot holds above the text-only one is the tower's activation
buffers and program graphs, the weights that stay on the device (0.09 GiB) and the pools' slots (0.06 GiB: the slot
and the spare page the paging program stores a dropped copy into, per pool). Host memory holds the pools' 0.77 GiB
home.

**`EMMY_GEN_EXPERTS_GPU` pages the routed experts.** It is how many experts per MoE layer the device holds at once.
Below the layer's expert count the budget splits (`config.paged_split`): a token's picks of it are the pager's slots,
and the rest are resident experts, the layer's first ones, which stay on the device and have no host copy. Every other
expert lives in pinned host memory as one page per expert. The fixed-slot decode program reads the E-stacked expert
tensors through page tables, and the compiler splices the paging program ahead of its launches: a resident expert, or a
routed one already in a slot, is a hit; a miss moves into the least recently used slot that no pick of the step holds;
and when no slot is free the page is read in place over the link (runtime `ARCHITECTURE.md`, "Paging"). A decode launch
lists a token's picks at most, so the slots always take its misses. Every write a hit would make lands on a spare entry
past the end of each table, so a step is a fixed launch set and the whole-step decode graph records it. Tokens do not
change. Prefill reads each expert of a paged layer at its home: a resident one on the device, the others in place from
host memory. A quantized checkpoint's experts stream in under a budget: the load reads their headers alone
(`load_quantized_split(experts="meta")`), the compile sees each layer's tensors on the meta device, and `_ensure_device`
reads one layer's values after the compile and places it, resident experts on the device and the rest in pinned memory,
before it reads the next. The host never holds every expert, nor the pinned pages beside the compile's workers. With the
budget at or above the expert count nothing is paged: the stacked tensors sit in device memory and the same program
gathers from them directly. Native preparation reads the same budget
([`native/ARCHITECTURE.md`](native/ARCHITECTURE.md)).

### The attention workspace is invisible to the KV budget

One more resident does not appear in vLLM's KV sizing at all, and on a card with no slack it decides whether the
server survives its first concurrent step. FlashInfer's `float_workspace_buffer`
(`VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE`, default **394 MiB**) is allocated **lazily, on the first attention
plan** — after the profiling pass, so vLLM
budgets the KV cache as if it did not exist and then the allocation comes out of whatever is physically left.

Two failure modes follow, both measured on GLM-4.5-Air. Sized too small, the boot succeeds and the *engine dies
mid-benchmark*: at 16 MiB the batch-1 lane serves normally and the first `c >= 4` step raises
`Buffer overflow ... batch_prefill_tmp_v` and kills the EngineCore. Sized at the default with the KV pool already
claiming the free memory, the OOM lands on the workspace itself. So on a weight-saturated card the workspace has to
be budgeted **by hand** — pick a size the deployment's widest step actually needs, then lower
`--gpu-memory-utilization` until the physical leftover covers it. It is a serving-shape constant like the arena
width, and a baked image must pin it.

### Reclaiming footprint re-opens the capture-ladder question

These two knobs are coupled, and the coupling is a trap for whoever does the footprint work.

A KV-starved lane admits few streams, so its verify width under speculative decoding
(`streams × query_len`) stays small and lands on a low capture rung — comfortably at or below the decode
bucket, i.e. on the static twin, **even with a ladder that violates the invariant above**. Reclaim the
footprint and concurrency rises; the verify width rises with it; and it can cross the bucket, at which
point every steady-state step silently falls to the symbolic program. Measured at decode-bucket widths,
that path costs roughly **2x** the static twin per step.

**Invariant: any change that raises sustained concurrency must re-check the ladder invariant above for
the widths it newly makes reachable**, and raise the decode bucket (to a width with tuned kernels) or fix
the ladder in the same change. Otherwise the reward for fixing the memory problem is silently losing the
static decode twin.

Re-check it, but do not assume it is the dominant cost once found. On GLM-4.5-Air a 1.156 GiB reclaim
took admission from 1 stream to 14 and duly opened this hole (bucket 8, steps of 9–32 rows); rebuilding
at bucket 32 closed it and bought **6 %** of c=16 TPOT, while the step cost stayed proportional to the
number of DISTINCT experts the step routes to — the per-expert launch chain, not the tier.

This applies with particular force to **baked serving images**, which may ship a hand-written
`cudagraph_capture_sizes` list in their entrypoint rather than going through `_gen_graph_args`. Such a
list does not get the flooring treatment described above, so it can violate the invariant while
`emmy serve` on the same revision does not — check the image's entrypoint, not just the code.

## Testing

- `tests/serving/test_packed.py` — pure span-split logic, runs everywhere.
- `tests/serving/generation/test_gen_mtp_shim.py` — the spec-decode `.model.embed_tokens` shim (no GPU): pins the attribute
  contract vLLM's MTP drafter shares off the target, that it gathers from the table the runner gathers from, that a
  scaled embedding must be the raw tied head, and that the drafter computes logits through a coded target head.
  Imports vllm at module level, so it runs where vllm is installed (skips otherwise).
- `tests/serving/generation/test_vision_tower.py` — the compiled tower's contract (no GPU): a tiny Qwen3.5 config's
  tower twins at both widths and their shapes, the rows a serving config that allows images gives them in each lane,
  how images group into one run or are refused, the block budget and the paged programs' declarations (their
  projection weights one page each in the layout the kernels read, no TMA on them, no paging program of their own),
  and a text step that embeds and runs the trunk without running the tower.
- `tests/serving/generation/test_vision_tower_gpu.py` — needs CUDA: a tiny random tower's programs against its
  transformers modules, at both widths, with a stand-in for vLLM's tower surface (the batch metadata and an attention
  whose projections are the programs'), with the tower on the device, with one block's projections on the device
  (the slot ends holding the last block's pages), and with every projection read at its home.
- `tests/serving/generation/test_gen_lm_head.py` — where the one vLLM-owned weight comes from (no GPU): the plain
  weight, tied embed alias, EXL3 head and NVFP4 head, and the loud failure
  when none applies. Also pins that the coded path does NOT walk vLLM's weight stream, and that a compiled coded
  head receives the stored codes while the dense parameter stays untouched.
- `tests/serving/generation/test_coded_head.py` — coded output heads: which EXL3 and NVFP4 heads stay coded, the
  NVFP4 head spelled as the trunk's linears (W4A4 where the checkpoint stores `lm_head.input_scale`, offered the
  e2m1 tile at sm_120 lowering), its W4A4 logits against an independent coding of the rows (no GPU), and, on CUDA,
  both compiled heads at one row, a full group and more rows than a group holds, with their code buffers kept in
  place.
- `tests/serving/generation/test_gen_runner_gdn_gpu.py` — GDN layers through the runner, needs CUDA: prompt lengths
  on both sides of the static widths against the eager model, prefill followed by single-token steps, a request run
  after another one that must be bit-identical to the same request run alone, a padded step that must corrupt the
  state, and a hybrid model (one GDN layer, one gated full-attention layer).
- `tests/serving/generation/test_vllm_plugin_gdn_gpu.py` — `perf`-marked, needs CUDA + vllm: a tiny hybrid Qwen3.5
  through `EmmyGenHybridModel` in an in-process engine. Greedy tokens must equal Hugging Face's for single requests,
  for several requests in one batch, and for the same requests again on reused KV-cache blocks.
- `tests/serving/generation/test_vllm_plugin_gdn_spec_gpu.py` — `perf`-marked, needs CUDA + vllm: speculative
  decoding with n-gram drafts on a tiny hybrid that repeats itself, so drafts are accepted. Tokens and their
  log-probabilities must match Hugging Face greedy decoding.
- `tests/serving/generation/test_vllm_plugin_mtp_gpu.py` — `perf`-marked, needs CUDA + vllm: a random MTP head in the
  tiny hybrid's checkpoint drafts through `EmmyMTPModel`, and the tokens stay greedy's.
- `tests/serving/generation/test_gen_gdn_refusals.py` — no GPU, needs vllm: `EmmyGenModel` refuses GDN layers and
  names `EmmyGenHybridModel`; the prefix-caching and CUDA-graph refusals, and a hosted layer's refusal of
  `mamba_cache_mode` "all"; the state layout matches the GDN programs' inputs.
- `tests/serving/generation/test_gen_fork_attention_load.py` — no GPU, needs vllm: every published key of DeepSeek V4's
  attention and Qwen3.8-Flash-Next's sparse attention, Gated DeltaNet and n-gram PLE lands where the fork's module
  holds it, and an unmapped key, a doubled shard and an unloaded parameter fail loudly.
- `tests/serving/generation/test_vllm_plugin_qwen4_exp_gpu.py` — `perf`-marked, runs only in the pinned 1Cat image on
  sm_70: a tiny Qwen3.8-Flash-Next builds under a real vLLM config with the fork's modules registered, the class
  declares the state the hosted Gated DeltaNet layers hold, the checkpoint's weights load into the fork's modules,
  and the last gated residual closes the streams.
- `tests/serving/generation/test_vllm_plugin_qwen4_exp_engine_gpu.py` — `perf`-marked, same image: the fork's own
  model and `EmmyGenHybridModel` serve the same tiny checkpoint in-process, and Emmy's greedy tokens must equal the
  fork's: one request at a time and in a batch, eager, then with prefix caching on and Emmy capturing its single-token
  decode steps, which adds a cache hit over 700 shared tokens.
- `tests/serving/test_vllm_plugin_gpu.py` — `perf`-marked (deselected by default), needs CUDA + vllm: in-process
  `vllm.LLM(runner="pooling", hf_overrides=...)` on Qwen3-Embedding-0.6B, `.embed()` cosine vs the HF eager reference.
  The three texts have different token counts, so it exercises the per-seq_len captured-graph cache end to end.
- `tests/compiler/ir/test_dynamic_shapes.py` — the captured-replay primitives directly (RMSNorm + a 1-layer Qwen3
  trunk through `set_sym_values` + `upload_prefix` + `capture_program_graph` + `replay_program_graph` +
  `outputs(sym_values)`); run under `compute-sanitizer` in dev to confirm zero illegal accesses. Plus
  `test_capture_replay_device_io_matches_eager` — the zero-copy device path (`upload_prefix_device` with torch
  tensors in, `output_prefix_device` views out) matches eager, the primitive behind the runner's torch I/O.
- `tests/serving/generation/test_runner_batched_gpu.py` — `perf`-marked: a 1-layer static `(batch, S)` trunk wrapped
  in a runner;
  `forward_hidden_states_batched` runs several different-length sequences in one padded batched forward and matches
  eager per row (the causal-independence-under-padding gate for `EMMY_SERVING_STATIC`).
- `scripts/compare_embeddings.py` — the accuracy gate against a *server*: embeds a fixed text set through two
  OpenAI-compatible endpoints (emmy-backed and stock) and asserts pairwise cosine > 0.99.

## Standalone cached generation

The experimental Rust cached-generation path is documented in
[`native/ARCHITECTURE.md`](native/ARCHITECTURE.md). It prepares Qwen3 and Qwen3.5 artifacts whose trunk is this
plugin's programs and executes them without Python model operations. It does not change the vLLM adapter, scheduler,
or serving defaults.
