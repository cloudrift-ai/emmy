# Commands Architecture

## Layered Design

```
commands/bench ──► benchmark (config, tasks, execution)
commands/bench ──► deploy (DeployParams, deploy/teardown)
commands/bench ──► provisioning (cloud VM lifecycle)
commands/deploy ─► deploy (DeployParams, deploy/teardown)
commands/deploy ─► provisioning (remote setup, cloud VMs)
commands/vm ────► provisioning (create/delete instances)
commands/recipe ─► recipe (catalog queries and onboarding shell creation)
recipe/query ───► provisioning (read-only CloudRift availability and team access)
commands/publish ─► publish (image naming, metadata, collision and digest gates)
```

**Dependency rule:** `commands/` is the CLI-only layer. All reusable business logic lives in top-level library packages:
- `emmy/recipe/` — recipe loading, dataclass types (`Recipe`, `LLMConfig`, etc.), engine flag mapping, catalog
  queries, and onboarding shell creation
- `emmy/deploy/` — compose generation, deploy orchestration
- `emmy/provisioning/` — VM types, SSH polling, shell helpers, cloud providers
- `emmy/publish.py` — the canonical serving-image name parser, model slug, Docker metadata gates, and publication
  runner
- `emmy/serving/release.py` — shell-free pinned serving-config parsing and the exact realization matrix shared by
  trace and eval
- `emmy/logging_setup.py` — CLI logging setup (`setup_cli_logging()`), which suppresses routine HTTP request INFO
  records so versioned JSON remains parseable, plus `ensure_plugin_logging()` — makes emmy INFO logs visible when
  nothing configured logging (a bare vLLM entrypoint; called by `emmy.serving.register()`)
- `emmy/config.py` — the single owner of `os.environ` for all `EMMY_*` config vars. Typed getters
  (`tune_db_path`, `debug_enabled`, `dump_dir`, `workers`, `bench_backends_raw`, `cubin_cache_dir`, …) read the
  env live, so every callsite (CLI, programmatic, tests) shares one precedence; the thin `compile.resolve_tune_db`
  wrapper just adapts argparse to it. (Provider/secret vars stay
  with `redact.py`; the dynamic `EMMY_<KNOB>` namespace stays with `compiler/pipeline/knob.py`, which borrows
  `config.knob_var` / `config.knob_raw`.)
- `emmy/redact.py` — `redact_secrets()`, `SecretRedactingFilter`, `install_redaction()` (attach the filter to a handler — must be a handler, not a logger, so child-logger records that propagate up are still redacted), `register_secret()` (call after resolving any secret from a CLI flag — `--hf-token`, `--api-key`, `--serving-api-key` — or env var so its value is added to the redaction set)
- `emmy/benchmark/` — config, logging, workload, tasks, execution, and YAML experiment records

Golden replay keeps the selected input precision pins active through lowering, assembly, measurement, and
recording. It publishes all effective recorded precision decisions, so omitted independent pins inherit the recorded
umbrella rather than the caller's environment. Raw pins stay unchanged for exact row matching. Partial `--ab` pins
still override only the named live choices; an empty or mixed golden scope publishes no regime. The scope is the rows
selected: the named realization's, a `--program N`'s (the rows of the kernels traced from it), a `--kernel REF`'s (its
rows and its pieces'), else the file's. A hand pin (`EMMY_<KNOB>`, `EMMY_KNOBS`) at another value than the scope's
regime is refused, as the vLLM child's boot refuses it: under the pinned regime none of the selected rows would be
evidence. A scope recording two regimes says so once and names the live lane the replay takes; a bare `--golden PATH`
walk skips the targets a hand pin contradicts and runs the rest.
Tuning creates its measurement context inside each target's precision scope. `FAST_MATH` defaults to true
and turns on the approximate instructions a kernel names and flush to zero; `EMMY_CONTRACT_FMA=0` is the
contraction diagnostic, a regime of its own.

## Layers

### `emmy/recipe/` — Recipe Library

Recipe loading, configuration dataclasses (`Recipe`, `ModelConfig`, `EngineConfig`, `LLMConfig`, `VllmConfig`,
`SglangConfig`, `BenchmarkConfig`), deep merge / hardware resolution / extra-arg validation, engine flag mapping
(`VLLM_FLAG_MAP`, `SGLANG_FLAG_MAP`), compact catalog queries, and onboarding shell creation. `load_recipe()` returns a
`Recipe` dataclass; all consumers use attribute access (e.g. `recipe.engine.llm.tensor_parallel_size`).

### `emmy/deploy/` — Deploy Library

The central orchestration layer. Provides a single entry point (`run_deploy()` / `run_teardown()` and the lower-level
`deploy()` / `teardown()`) for deploying recipes to servers, plus compose / nginx generation, SSH and local-subprocess
transports, and the scale-out strategies (`DataParallelismScaleOutStrategy`, `ReplicaParallelismScaleOutStrategy`).
`DeployParams` carries the `recipe`, `gpu_device_ids`, etc. `run_deploy()` / `deploy()` accept an optional
`timer: PhaseTimer` that records per-step durations (see [Timing metrics](#timing-metrics)).

The post-health **smoke test** branches on the recipe model config. Embedding models (`model.task: embed`) POST
`/v1/embeddings` and require a non-empty finite vector with L2 norm in [0.9, 1.1]. Generative models use the chat
endpoint by default ("What is 2+2?" must contain "4"); base checkpoints set `model.smoke_test: completion` to test the
same arithmetic through `/v1/completions`. All paths share the retry, timeout, and log-dump loop. Benchmark
orchestration uses the same probe as a transport-readiness check but does not interpret the returned model content.
`parse_engine_load_phases()` extracts best-effort `weights_load` / `cuda_graph_capture` from container logs.

`model.revision` is the one immutable Hugging Face revision for a deployment. The model-download phase passes it to
`hf download`, and Compose passes the same revision to vLLM or SGLang; recipes must not duplicate it in `extra_args`.

`DeployParams.proxy` (`--vm-proxy` on `deploy ssh` and `deploy cloud`) is the HTTP proxy the host reaches the
internet through. `generate_compose()` puts it into every engine service's environment, and the model-download
container gets the same six variables (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` and their lower-case twins), so vLLM,
SGLang and `hf download` fetch weights through it; nginx gets none. Without it the compose file is unchanged.

`DeployParams.api_key` (`--serving-api-key KEY` on every deploy target, `EMMY_SERVING_API_KEY` as the fallback)
makes a protected deployment: every engine of the deployment, including each model of a plan, rejects a `/v1`
request that does not send `Authorization: Bearer KEY`. Without it the endpoints are open and the compose file is
unchanged. The key must be at least 16 characters from letters, digits and `. _ ~ -`; anything else is an argparse
error that does not repeat the value. Each engine enforces the key itself, and `generate_compose()` hands it over
the way that engine can keep out of its own log:

| Engine | How it gets the key | What stays open or visible |
| --- | --- | --- |
| vLLM | `VLLM_API_KEY` in the service environment — vLLM logs its command-line arguments at start-up, so the key never goes on the command | routes outside `/v1` (`/health`, `/metrics`, `/tokenize`, …) answer without the key |
| SGLang | `--api-key` on the command; it has no environment option | `/health*` and `/metrics*` answer without the key; SGLang prints its start-up arguments, key included, into its own container log |
| native | refused before anything is provisioned: the native server has no API key option | — |

Both engines leave `/health` open, so the container health check and the deploy's health poll send nothing; only the
smoke test sends the key. Emmy registers the key as a secret when it parses it, so no line Emmy logs shows it — a
command, a streamed remote line, the container logs printed on a failure — and the printed curl example names the
variable instead of the value. The key is still readable where the deployment keeps it: in `docker-compose.yaml` on
the host (as the HF token is), in `docker inspect`, and, for SGLang, in `docker logs`. Traffic is plain HTTP, so a
protected deployment on an untrusted network also needs TLS in front of it. A recipe cannot carry the key:
`--api-key` in `extra_args` and `VLLM_API_KEY` in `extra_env` are validation errors. `emmy bench` deploys open
endpoints.

**GPU visibility:** `generate_compose()` accepts a `gpu_device_ids` parameter to restrict GPU visibility via
`device_ids: [...]` instead of `count: all`. Used by bench when a task needs fewer GPUs than the VM has.

### `emmy/provisioning/` — Provisioning Library

VM lifecycle management and cloud provisioning. `VMConnectionInfo` is the connection dataclass; `wait_for_ssh()` does
provider-agnostic SSH polling. The `Host` / `LocalHost` / `RemoteHost` hierarchy is a sudo-gated command runner
(`LocalHost.run(sudo=True)` raises so local deploys can't modify the dev box). `provision_remote()` installs Docker, the
NVIDIA container toolkit, and optional NVIDIA driver/CUDA (rebooting and waiting for the host on driver/CUDA install).
`RemoteHost(proxy=…)` exports the host's HTTP proxy to every command it runs, and `provision_remote()` writes the
Docker daemon's proxy drop-in and checks the proxy answers before anything is pulled (see the provisioning
architecture).
`provision_cloud_vm()` / `delete_cloud_vm()` orchestrate cloud VMs over the CloudRift (REST API) and GCP (gcloud)
providers.

### `emmy/benchmark/` — Benchmark Library

Benchmark configuration (`load_config()`; every section optional), per-run logging, task enumeration
(`enumerate_tasks()`), execution (`run_execution_group()` — times provisioning per group + deploy/bench/teardown per
task; task results are `(task, ok, timing)` triples), and the sole structured output (`experiment_record` — the typed
experiment-record schema, lifecycle transitions, and atomic YAML serialization). Top-level `system_info` owns the
shared typed host-information probe used by experiment records and fixed-host GPU detection.

The benchmark library is an experiment-agnostic runner: it retains complete client output, server logs, timing,
generic system information, and partial raw results after failure. It treats execution and result-collection
failures as authoritative, but does not parse or record experiment measurements and does not judge model output,
backend selection, or scientific claims. Recipes cannot run post-processing or report generation. Command recipes
may opt into the single `command.strict` integrity contract for clean declared stage paths, required declared results,
and Git/GPU/ptxas/cuBLAS provenance. Staged Git provenance comes from the invoking worktree, not a shared virtual
environment or reused remote source tree. The complete boundary lives in `emmy/benchmark/ARCHITECTURE.md`.

`run_benchmark_workload()` drives `vllm bench serve`. Embedding recipes (`model.task: embed`) bench with
`--backend openai-embeddings --endpoint /v1/embeddings` and drop `--random-output-len` because nothing is generated.
The client output remains an uninterpreted raw artifact.

### `planner/` — Planner Layer

Groups benchmark tasks into execution groups for VM allocation. The abstract interface defines `BenchmarkTask` (one
recipe+variant combination, with run-directory management helpers), `ExecutionGroup` (tasks sharing one VM; its `label`
property returns a unique label like `rtx5090_x_8` or `rtx5090_x_8_r01` when an index is set), and the
`BenchmarkPlanner` ABC (`plan(tasks) -> list[ExecutionGroup]`).

`GroupByModelAndGpuPlanner(gpu_concurrency=1)` groups by `(model_name, gpu_name)` so the same model on the same GPU
shares a VM and reuses cached weights; max gpu_count determines VM size, tasks sorted descending. With
`gpu_concurrency > 1`, each group is split into up to N sub-groups via round-robin, each provisioning its own VM (trades
weight-cache reuse for wall-clock time).

### `commands/` — CLI Layer (thin handlers only)

Each command module contains only argparse registration and `handle_*` functions that delegate to library packages. CLI handlers use `asyncio.run()` to bridge sync argparse entry points into async internals:

```python
def handle_foo(args):
    asyncio.run(_handle_foo(args))


async def _handle_foo(args):
    await ...
```

`run --pack DIR --bench --json PATH` is the standalone artifact comparison: it bypasses tracing and compares the
existing Python dispatcher with the Rust worker on the same bundled binaries and inputs. It requires a matching
`emmy-runtime-worker` on `PATH`; `--warmup` and `--iters` retain their meaning. Captured/uncaptured execution and both
worker lifetimes are recorded with three repeats. See the backend and native runtime architectures for the supported
static subset and timing boundaries. It cannot be combined with model/IR inputs or compilation benchmark modes.

The compiler commands (`trace`, `compile`, and `run`) share the same input loader and model-adapter selector.
They accept a Hugging Face model, debug Graph IR, a golden's stored program (what `compile --golden PATH --program N
--ir torch -o FILE.json` writes, so `trace FILE.json -o GOLDEN --append` on another card adds it to that card's golden),
or inline `--code`; `causal-lm` is the default and keeps the existing Transformers path. `dit` delegates to the Diffusers block adapter in `compiler/trace/dit.py`; it
requires `--layer`, accepts the checkpoint's layers 0-27, and rejects dynamic shapes in v1. `run --bench`
includes the adapter in the isolated worker's reconstruction payload, so eager PyTorch, `torch.compile`,
and Emmy always rebuild the same module and example inputs. Reference-free runs also honor `--warmup` and `--iters`.
Inductor compiles with
`fullgraph=True, mode="max-autotune-no-cudagraphs"`; the harness captures each backend's calibrated batch into one
graph before its event window, then submits one replay. Reference samples exclude the same dynamically extended
warmup as Emmy. A backend whose capture fails has no time: the table and the JSON record give the reason in its place,
and a record stores the other sides' times. Inductor output must match eager on the same inputs before
its latency is accepted. `run --strict` makes every requested backend, captured timing, exact pin, and direct
Emmy-vs-eager proof authoritative. It changes what is checked and never what is timed: eager and `torch.compile` are
timed with Torch's defaults, with `--strict` and without. `--strict-evidence` (`run`, `compile`, `serve`;
`EMMY_STRICT_EVIDENCE`) is the deploy-side strictness: a fork no measured row decides raises `EvidenceError` naming the
kernel instead of deploying a prediction. BF16 inputs and constants bind through the compiler's raw `uint16` carrier. BF16, packed FP4 and FP8
output carriers are decoded to numeric values on both sides of every command-layer correctness check, including
the FP64 reference; different encodings of signed zero therefore compare equal. The eager forward
that serves as the correctness reference runs inside `backend/correctness.reference_precision`, which turns torch's
reduced-precision GEMM
reductions off: with them on, the FP16 GEMM at K = 15360 leaves one element in ten of its own output outside
a thousandth of an FP64 product, and a kernel nearer the truth than eager failed `--strict` for eager's error.
Strictly a value may lie a thousandth of itself plus a thousandth of its output's size (the root mean square, at most 1)
from eager's. The second part follows the output: a fixed 0.001 passed errors of a tenth of the values where they lie
around 0.01. The proof's `atol` names what each output was held to.
Eager still rounds every intermediate to FP16, so a different summation order can land one element an FP16 step away
from it, past the elementwise rule once a later residual add cancels most of the value. When that rule fails and the
frontend graph can run, the proof evaluates the same graph in FP64 on the same inputs. An output that failed the rule
then passes if its mean error against FP64 is at most 5% above eager's (on a small output the inputs alone move it by
4%) and either its largest error is at most eager's plus one rounding step of the output's format at the candidate's
worst element, or, for a quantized output, every value is eager's code or one beside it and the candidate misses the
FP64 code on no more elements than eager. The step absorbs the two
sides' worst elements sitting at different magnitudes; a value near the midpoint between two codes rounds either way.
A float output's format is the coarsest float format an op of its producing chain rounds into, so an f32 copy of
bf16 math gets a bf16 step. A layout op or a cast only moves values and rounds them only when it narrows them, so f32
math on a bf16 input sliced and cast to f32 keeps the f32 step; graph inputs, constants and quantized values in the
chain do not count. A wrong element beyond eager's own error and one step, a code two steps off, or a bias across the
output still fails. Without an FP64 evaluation (a pinned row against the greedy program on the same inputs, a module's
own eager forward, a graph FP64 cannot run) nothing can weigh a failure, so the second part stays 0.001; and a
quantized output one code from the reference passes, where a float output gets no such slack.
A NaN in the reference judges nothing, also where the candidate holds one too: a strict verdict lists each output's cells
compared and cells in all (`cells`), and one that found no error over a part of them is `partial`, which is no pass. An
infinity is a value, as in a mask. A float output of one value in every cell is `partial` too: a kernel that ignores its
inputs writes it as well.
The TIMED eager forward keeps torch's defaults, the library a user runs. The `torch.compile` column is admitted by the
same dtype-scaled verdict as the Emmy output (Inductor's own FP16 GEMM is outside a flat `1e-3` of cuBLAS at these
depths on an RTX 4090), and a backend that cannot be built travels as a failure in the results, printed `failed` in
the table and recorded `status: failed`, because the builder runs in the bench worker, whose log the parent shows
only on a crash. On a quantized twin — one that rounds a computed value into a quantized format — two correct
evaluations land codes apart, so the column is timed without that verdict and recorded `unchecked`, like the Emmy row
of a target with no eager check; and because the twin's quantize can trip a device-side assert that poisons the
context, torch.compile is built and timed in a window of its own after Emmy's, so a dead column costs the record
only that column (the worker then retires its context). The Emmy row's `checked` verdict says whether the eager
check ran, whichever columns were timed. Both checks compare in arrays: a Python list
holds one float object per cell, which for an LM-head output is gigabytes. The command records
max/mean/relative error in `--json` and exits
nonzero on any missing or failed evidence. Dynamic-shape parsing, quantized architecture twins and
their in-graph storage algebra, sliding-window stamps, and the guarded `trust_remote_code` fallback therefore behave
identically for all four commands (see `compiler/ARCHITECTURE.md`, "Quantized checkpoints").
`compile --quantize <scheme>` quantizes a TRACED module's linear weights and compiles the result. It is deliberately
not a second way to build a quantized graph: `loader/synthesize.py` writes a real checkpoint and the ordinary
spellers read it, so the program is the one that checkpoint would give and the directory is on disk to inspect
(`--dump-dir` keeps it, else a temp dir whose path is logged). The weight side is derived from each tensor. The two
NVFP4 schemes calibrate the activation scale over the trace's ONE example input, by modelopt's own formula, and write
it into the checkpoint so the number is readable rather than implied; `fp8-block` declares the official FP8 form, whose
activations are quantized dynamically, so it has nothing to calibrate. It needs a linear whose weight is a module
parameter — `a @ b` over two tensors has none, and says so.
For isolated frontend-graph runs, the worker returns the symbolic environment used for execution with its benchmark
result; `run` uses that same binding when rendering dynamic per-kernel grid statistics. Register and spill
attributes come from the runtime cubin loader, so reporting reuses the measured binary and its compiler flags
and architecture target instead of compiling a separate diagnostic kernel. The kernel table includes per-thread
local-memory bytes beside register counts, making spills visible in the archived benchmark log.

`run --bench --cold-cache` uses a separate evidence regime: `COLD_CACHE` is a golden input pin and a context-key field,
independent of compiler flags. An omitted pin means hot-cache measurement. Import, lookup and export preserve that
distinction, so a cold measurement cannot replace or price a hot one, or the reverse. Cold kernel timing uses one
launch per event window after same-stream eviction of L2 and the instruction caches, outside the measured interval.
It models weights and code read from memory, not the partial cache reuse of a served model.
Cold mode times Emmy kernels only; peer Torch forwards retain internal cache reuse and are not comparable to
per-kernel cold sums. Explicit peer timings and whole-row `--record` are refused. The correctness oracle, per-kernel
DB writes, tuner candidates, and `--record-greedy` retain their usual roles. Cold windows always contain one replay;
whole-program e2e timing is absent, rather than a hot measurement under a cold label.

`run --gpu-arch cpu` compiles a model id or `--code` on the CPU backend under the host CPU's context instead, checks it
against eager torch on the CPU (against the numpy backend on the same graph under `--quantize`, whose graph eager
torch no longer computes), and with `--bench` times each kernel alone through the runtime — cold under `--cold-cache`,
where every thread first reads twice the last-level cache — beside eager torch's whole forward. A bench at the tune
standard files each kernel's row under the CPU's context, at the sizes it ran at, and `--json` writes the record.
The thread count is one per physical core the process may run on, so a cpuset or `taskset` sets it. The GPU-only
paths (`--golden`, `--ir`, `--ab`, `--tune`, `--profile`) are refused; a CPU schedule is swept by pinning its knobs.
For a single-layer trace, the loader derives a missing attention `layer_type` from
`config.layer_types[self_attn.layer_idx]`. Rotary modules keyed by that attention label supply one `(cos, sin)` tuple;
modules with independent rotary keys (for example DeepSeek V4's `main` / `compress`) supply the complete mapping.

The trace and run handlers delegate working-golden inventory construction, target reconstruction and the record
write-back to the golden package (`compiler/pipeline/search/golden/working.py`, every write one locked
`GoldenFile.edit`). Scoped exact knob pins shared by `run` and the golden replay live beside that search lifecycle in
`compiler/pipeline/search/pins.py`; command handlers retain only the workflow's argument validation and user-facing
error/reporting.

`emmy trace MODEL -o PATH` lowers through post-fusion Loop IR and writes one self-contained golden file inventory
(`golden.working.inventory`): the traced program, every kernel it lowers to — its standalone Loop IR and the traced
ops it computes whole, no identity or stamps, which are computed from the Loop IR when read — and one unmeasured row
per kernel. Two occurrences of one kernel are one kernel.
Trace records neither knobs nor timings, refuses replacement, and never writes a traced Graph JSON or provenance
sidecar. Quantized traces store their checkpoint-declaration digest in the same file.
A model that holds several decoder stacks (Qwen3-Omni's thinker, talker, code predictor and codec transformer) is
traced one stack at a time: `--decoder PATH` names the stack `--layer` indexes, and `--append` collects them, with the
model's other paths (`--code` and `--model-provenance`), into one inventory.

`emmy trace LOCAL_CHECKPOINT --serving-twins --serving-config PATH -o PATH` is the release inventory variant. It
calls the config/allocation-metadata-only `serving.twins.capture_twin_graphs` path, combines every distinct
pre/post/expert and coded rate-profile kernel into one document, and stores each structural target once as symbolic
Loop IR. The pinned env supplies the model provenance and complete realization matrix: decode, prefill, M=1, extra
warm shapes, symbolic fallbacks, and standard/precision-trading input pin regimes. Each row template with sizes
specializes the twin's program first, since a kernel at a size is a kernel of its own, and every kernel receives a row
per template in each regime (`ServingConfig.realizations_for`, keyed on the width the twin's name spells): a static
twin's kernels carry that width's rows in both lanes, a symbolic twin's the dynamic rows. An MoE's expert twins also
take width 1, with the standard M=1 row, whatever M=1 the trunk serves: every MoE boot compiles that expert program
for the fixed-slot tier. They take width 256 too, with an M=256 row per any-width lane: a boot with an any-width
program also compiles that static expert prefill program. Expert twins are traced at the slice of every expert that
each rank of the config's `--tensor-parallel-size` holds, and on more than one rank the fixed-slot program is also
traced at the decode bucket's rows and its halvings down to two (`expert-slots2`, `-slots4`, `-slots8`), the
programs a decode step of several rows runs, the narrowest that holds it, and, for a
config with an any-width program, the grouped prefill programs (`expert-group32x8` and `expert-group32x256`), which
a prefill step's experts run 32 at a time, blocks of the decode bucket's rows or of 256. They are symbolic by name
and take the dynamic rows. The audit expects the same split per twin. A
static-only release is accepted only when the same env proves that no wider or symbolic path is reachable. The
resulting working file is measured and verified by `run --golden PATH [--realization NAME] --bench`. With `--append`,
the twins join an existing working golden and its rows stay: a kernel the file already holds is kept once, so a
serving config that adds widths adds only the new kernels.

`emmy golden list [PATH…]` prints every measured row — its kernel's time and reference, the schedules tried, the whole
row's time beside `torch.compile` where a record run timed it, its mark where that run did not pass strict, the note —
sorted by that ratio, filterable, and as JSON. A directory argument is searched for golden files, so the realization
corpus lists the same way. `--missing` lists what a record run on the file's card must measure instead — each proposal
row, and each target with no `torch.compile` time — named by the realization to run; the nightly golden fill reads it.
It reads and judges nothing; the nightly refresh posts its counts.

`emmy golden check [PATH…]` says what a restamp onto the fresh lowering of a golden's own programs would change (a
re-keyed kernel counts even when the file would not change: the compile then meets an identity the rows are not keyed
by), and `emmy golden restamp [PATH…]` writes it (the pipeline ARCHITECTURE's Part 7 owns what a restamp keeps per
entry:
a kernel that kept its identity keeps its rows' measurements, a re-keyed kernel keeps its rows as
proposals, a kernel or decision the fresh lowering no longer takes is dropped with its rows, the fresh kernels that
write a split kernel's outputs, or all of a program's that no stored kernel stands in, are added with no row).
A whole-target timing
names the kernel set it timed and is cleared when one of those kernels is re-keyed or dropped.
A kernel no program of the file leads to is never lowered again, so a restamp keeps it; the check says how many there
are, with the decisions and the measured rows on them. Both default to every
repository golden, neither needs a card, and the `refresh-golden` skill is the flow around them. The command never
deletes a file: one no row survives in is left alone and reported. `restamp --ptx-baseline DIR [--jobs N]` decides
every time by the code in place of the identity: each row of the restamped file is compiled under its own schedule
and compared with the PTX `golden realize --ptx DIR` wrote for it before the change. Equal bytes keep the
measurement, whether or not the kernel was re-keyed; changed bytes, or a row that no longer realizes, lose it, and
the command names each such row. A schedule key follows the site it named in the baseline: a site's name is its
position, so two sums written in the other order swap their names. A row the baseline holds no PTX for stays as the
plain restamp left it. A whole-target timing is kept when every kernel it timed still stands and every measured row of
those kernels kept its code; a kernel of it with no measured row has to be as it was stored, unless a decision cuts it,
so that it never runs.
Every command that reads a golden by path loads it
through `GoldenFile.load`, which validates a repository golden strictly and anything else as a working file.

`emmy candidates {build,check,restamp,realize}` maintains the candidate files (GLOSSARY, "Candidate file"; the module
`search/candidates`). `build [GOLDEN…] [--db PATH] [--out DIR] [--json PATH]` writes each hardware golden's candidate
file: the golden's programs, kernels and decisions, the measured candidate rows the file already holds (a row a
restamp left with a schedule and no time is dropped), and each group topped up to its target from the rows the DB
instance `--db` names holds of it on the same card — the tune DB the card's tunes wrote — a spread across their
latency, never a schedule the golden holds. With no `--db` it adds no row: the file takes its golden's tables again,
the step that follows a change to the golden. It logs the groups still under their target, which a tune on the card
fills, and `--json PATH` writes them with the kernel, regime and sizes a tune runs at: the list
`.github/candidates-fill/recipe.yaml` tunes from. It warns of a candidate faster than its golden's row. A card nothing
was measured on gets no file. `check`, `restamp` and `realize` are the
`emmy golden` subcommands over the candidate files, every repository candidate file where no path is named, the PTX
baseline (`realize --ptx DIR`, `restamp --ptx-baseline DIR [--jobs N]`) included.

`emmy golden realize PATH… [--drop] [--jobs N] [--json PATH] [--ptx DIR]` compiles every row that has a schedule under
it — the row's kernel as the whole program and held whole, its regime and schedule pinned, the file the compile's golden
evidence, at the file's card — and names the rows the compiler no longer realizes: the kernel it built is not the row's,
or a knob the row spells is not the one the kernel carries (the gate a bench holds a pinned row to before it times it).
A piece is rebuilt through the decisions the file records. `--drop` writes each file back without the rows named; the
kernels and decisions stay (`search/golden/realize.py`). A directory argument is searched for golden files, rows compile
`--jobs` at a time (`EMMY_WORKERS` by default), and the exit status is non-zero when a row does not realize and was not
dropped. `--ptx DIR` also writes the code of every row that realizes, a folder per file (named by its path under the
working directory) and a file per row (named by the row's position), the kernel named alike in every file so that a
kernel whose identity moved and whose code did not compares equal. Under the code stands what each schedule key of the
kernel names: the kind of the site, the length of its loop and the loads below it. Taken before a change to
normalization or the lowering, it is the baseline `golden restamp --ptx-baseline` reads.

**One golden flag pair on every command.** `--golden PATH` names a golden file (working or canonical) on `run`,
`compile`, `serve`, `generate` and `eval golden`: its MEASURED rows are the golden evidence that command deploys from,
instead of the repository's per-card goldens, joining the tune DB's rows in the one measured-evidence index the
greedy pick reads (`search.golden.evidence_scope` in-process; `EMMY_GOLDEN_FILE` for the vLLM child `serve`
spawns, together with the precision regime the file's rows share — `EMMY_FAST_MATH` and friends — because a row
is evidence only in its own regime and the child learns it from nowhere else; an environment pin at another value
fails the boot; a native export, `serve --native` or `generate --export-native`, compiles in the same regime).
`--realization NAME` (`run`, `compile`) selects one realization by exact name or an unambiguous
substring — inside `--golden PATH`, or, on `run` / `compile` without it, inside the live card's repository goldens
(with no card, every repository golden: the same kernel recorded on several cards is one target, and each file that
records it is evidence for it).
There is no second spelling: no file flag beside `--golden`, no name flag beside `--realization`. `--pin-route` compiles
the named row under the kernel-set decisions that mint its kernel — the cut, a cross-CTA split — as a hand pin, the
same one `EMMY_KNOBS` publishes (a hand pin of the same seam with another value is refused); without it the compile
picks the kernel set from the evidence, and a routing row alone prices nothing. With `--program N` it pins the kernel
sets the rows of every target traced from program N time, so a stored program compiles under the cuts its file records
whether or not they are measured; a program none of whose rows times a cut is refused.
Replay remints the stored path to address fresh child names. Each cut keeps its parent's kernel and remainder-step
scope, including a bare cut recorded on a child with one site.

`run --golden PATH` without `--realization` walks every target kernel of the file once per input regime and set of
sizes its rows record, in one process; a kernel two programs price at two sizes runs at each, under a row name per
size, since a name selects the run. A row whose kernel's buffers name none of its sizes (a split's combine step) runs
at every size of its target. Measured rows whose kernel is the complete target also run as pinned schedules;
descendant rows remain evidence for their own pieces, even when a descendant's name selects the target. Proposals
remain unbenched. A piece a decision minted runs with its
target, not as a target of its own; the target is named by the shortest row name on it or on its pieces — the seed a
record run wrote the set under. A failing target does not stop the walk. Every target reports, and the command exits
non-zero at the end naming the failures. It parses and validates the document once and hands that object to each
name's resolution step, because a whole-model inventory is large enough that re-reading it per target dominates the
replay. Only this read-only replay path shares a document; a record write-back loads its own copy under the file's
lock. The walk compiles a family's twins narrowest first, each with the weight layouts the twins before it bound, as
serving builds them; `--realization NAME` gets the same scope by compiling its narrower twins first, from the file's
evidence and with no hand-pinned decision, so a record or tune of one wide twin measures the kernels serving deploys.
Those compiles end after the cut pass, which decides the layouts: no kernel of a narrower twin is scheduled.
It lowers its own family's programs only, so its cost does not grow with the other programs of the file.

The in-model audit uses those serving twins for every architecture, DeepSeek V4 included (its layers take the
attention-sublayer seam; see `emmy/serving/ARCHITECTURE.md`).

`emmy compile --golden PATH --realization NAME` and `emmy run --golden PATH [--realization NAME]` are the
verification counterparts. They resolve targets only in the explicit golden file and compile its exact provenance or
Loop IR, without canonical-corpus or live-card filtering; `compile` requires the name (it prints one program), `run`
visits every target name sequentially in the current process unless `--realization` narrows the file to one
exact or unambiguous substring match. With several targets, `--json DIR` writes one readable JSON record per target;
there is no repeat or child-process orchestration layer. Invoke `emmy run` again when independent process
observations are required. `--program N` (both commands, instead of `--realization`) takes the file's traced program
N whole, with the file's rows as its evidence; `run --bench` then times the whole layer against its Torch twin. That is
the one Torch comparison of a program that lowers to several kernels whose boundaries are no exact slice of the traced
ops (a whole-layer GDN twin): such a kernel has no twin of its own. It names no row, so it records none.
Which rows bench as pinned rows: a realization named explicitly is benched regardless of measurement state — the
realization corpus and the perf lane replay unmeasured cases this way. A whole-target latency
without schedule knobs or a kernel measurement supplies no pinned comparison; `--pin-route` pins the decisions that
mint the kernel set the latency names — for a kernel two recorded routes mint, the route whose parent and children all
lie in that set. Recorded cuts and reduction splits are scoped to the parent kernel where they
were taken; layout
decisions retain their buffer scope. The whole-file walk pins only measured
rows of the complete target. Every pinned row (a golden row and an
`--ab` hand row alike) is MEASURED under a hand pin published to the
environment for that one compile, then recorded (see `--record` and the bench-to-DB recording below); deploying it
is the evidence pick's business, never the pin's. The rows of one pinned bench (a tune's batch among them) are all
compiled before the first is timed, side by side on forked worker processes (`EMMY_WORKERS`, one per core), each
holding one row's pins in its own environment; the GPU then times them one after another, in the rows' order. The
compiled rows are the same at any worker count. The selected target's records are also the compile's golden
evidence for the greedy row. The selected realization's input regime is published even when it supplies no automatic
pin, so its rows read as live measurements. A schedule or routing row deploys only where it is the fastest measured
row for its kernel.
Embedded Loop IR stores stable algebra rather than derived structural stamps. Registered
Boolean values in an explicit `--ab` row remain input pins, so the JSON record identifies the inputs that were
compiled. A scoped schedule-key OFF beside a non-OFF bare family
pin also remains explicit as the exact-site exception to that bare pin. A failed row with
no realized graph reports the precision lane requested by those parsed input pins, including explicit false
overrides, rather than defaulting every failure to the standard lane. `run --golden PATH` replays it through the
full compiler pipeline. Its greedy execution returns same-input outputs when checking pinned rows, recording a pick,
or strictly verifying an embedded Loop target, including a file walk whose measured rows name only cut pieces.
Where no Torch twin exists, strict JSON labels the reference of each pinned row `same-input-greedy`, and the pick itself,
which has nothing but its own output beside it, `unchecked`: "no PyTorch reference: values not checked". Its time is
recorded as any other. That reference is accepted only
for an embedded Loop target whose worker returned the exact same inputs and outputs; runnable frontend targets still
require direct eager correctness. A Torch reference exception returns through `accuracy_error`, so the parent logs
its type and message and preserves it in JSON even in a non-strict run. A completed reference survives a later greedy
timing watchdog: JSON records the exact failure and one-run timing, omits the isolated greedy row, and keeps the command
nonzero while the pinned schedules receive their normal timed and reference-clean checks. Frontend replay can instead
request a direct eager correctness proof. Reference-free Loop replay does not allocate a duplicate Torch device copy
of each boundary input; full-program price probes therefore retain the execution path's device-memory contract.
Repeated names that resolve to different embedded targets remain ambiguous;
qualification scopes a temporary working golden file to one target rather than guessing. A direct `run --ir` input remains a
stage-complete artifact and runs only the later passes. JSON records whole-program end-to-end timing for multi-kernel
rows, so promotion compares aggregate execution rather than a sum of isolated launch windows.
`--record` (with `--golden PATH --bench`) attributes that latency to the measured row by exact name, pins, and knobs;
a repeated name alone is never enough to choose a row. The times are of one round: a row whose code the compile picked
takes the pick's time, which was taken in turn with torch, and not its own, which is taken afterwards and alone.
`--record-greedy` (with `--golden PATH --realization NAME
--bench`) records the OTHER side of the table — the kernel set the greedy row picked — as the DB holds it: the kernels
it minted, one routing row per kernel-set decision the compile took, and one measured row per kernel at its own
isolated launch, with the greedy comparison row as its `same-input-greedy` reference (`golden.record_greedy_pick`; the
pipeline ARCHITECTURE's Part 7 has the spelling). Recording a set the file describes takes `--pin-route` beside it: a routing row's own time prices nothing,
so without the pin the greedy row is the compiler's own pick, whole, and the rows this writes are what price the
decision for a compile nothing pins. `--record-greedy` turns on strict evidence, so a golden never holds a schedule the
prior chose as if it were measured. A new candidate is therefore measured first with `--bench`, which writes its
per-kernel rows into the tune DB, and is then recorded with that same DB in scope. This includes a fresh whole-file
walk with no measured rows: its successful greedy comparison is re-benched in isolation to record each kernel. A
`run --golden PATH` bench also writes, as tune-DB routing rows, the kernel-set decisions its greedy compile took,
when the same bench measured every piece of the decision; a piece that is itself cut again counts as measured when
the decision that cuts it is written too. It writes none under `--no-record-evidence`, outside the deployable
regime, or when the greedy isolated re-bench is not clean or records no perf rows. In a nested cut (a cut one of
whose pieces is cut again) the piece cut again never runs as a kernel, so only the decision that cuts it gives it a
price. A cut route no golden stores is therefore recorded with no pinned decisions or schedules: `--bench`, then
`--record-greedy`. A `--record-greedy` run benches no proposal (a row with no schedule and no measurement, such as a
trace inventory's seed) as a pinned comparison: beside the pick it would compile the arm its route spells (on a
whole-target row, the fused kernel) with nothing measured to schedule it, and strict evidence refuses that.
A `--strict` record keeps the whole-target time of a pick that fails the strict check in two cases, with a mark that
says how far beyond it the run was (`Latency.beyond_strict`; `correctness.BEYOND_STRICT` holds the bounds, the one
place). The first is fast math: the mean and the largest error against the FP64 values are each within 1.5 times
eager's, and the same cuts compiled without fast math, each kernel's schedule open, pass the strict check on the same
inputs in the same run (`_exact_version`, one more pinned row). The second is inner 4-bit codes: every output passes
and at most 1% of the values of any quantize node lie more than one code from eager's; nothing is compiled again. A
mark does not say the answer is as good as eager's, only how far off it is. Every other failure is refused with the
measured distance and the exact version's verdict in the message, and a strict run that records nothing refuses all of
them. In a marked run a pinned row that fails within the same bounds refuses nothing, but it is no evidence, and its
own time is not stored as the target's.
Both recording modes refuse any other integrity flag on a pinned comparison or the greedy isolated re-bench, a rejected
strict answer, or an unrealized env pin (`record_refusal`). The run reports the reason and exits nonzero before writing
golden rows, target latency, or bench evidence; its diagnostic JSON is preserved. Under `EMMY_KNOBS` the recorded pick
is the pin, so an unrealized pin would file the planner's own schedule under the pin's name and lane.
Outside a refused recording, every clean pinned row and the greedy isolated re-bench are written into
the tune DB by default: per-kernel `perf` rows through `search/bench_record.py` —
the deploy evidence the next `compile` / `run` / `serve` picks from, which is how a replayed golden or a hand-pinned
`--ab` row becomes what the compiler chooses. An
embedded golden lowers in-process, knobs and all, so it records like a traced model; only the `--ir` JSON path, whose
serialization drops the knobs, stays unrecorded. A greedy row that fails to bench is recorded through the same
writer (`bench_record.record_bench_failure`, over `persist_bench_failure`): the kernel
the failure names — the one the watchdog saw hang, or the one ptxas refused to assemble — or a one-kernel graph's only
kernel earns a `bench_fail` perf row at the run budget's fail sentinel and the innocent kernels earn none, so the
next compile disqualifies that arm instead of electing the same route and failing the same way again; a failure
that names no kernel records nothing, and a compile-budget overrun measured nothing and records nothing. The bench
worker's wall caps outlast the first-iteration watchdog deadline (the CUDA backend's `ARCHITECTURE.md`), so a hang is
the watchdog's named failure and never the parent's nameless kill. `--no-record-evidence` opts out of all of it. This recording happens before any pinned row
compiles — including when an embedded Loop's same-input reference completed but its repeated greedy timing crossed
the watchdog — and a pinned row that pins no knobs beyond the greedy compile's own input regime is then skipped
rather than re-elected and re-failed identically; a pinned row carrying its own knobs (a genuinely different config,
or an `--ab` row) still benches.

**One bench session.** A traced model, a `--code` expression, an IR file and a golden target all bench through one
session and one report (`_bench_session`, `_report` in `commands/run.py`): the greedy comparison, the greedy graph's
isolated re-bench, the pinned rows, the tune rows, then the tables, the `--json` record, the golden write-back and
the tune DB evidence. The paths differ only in what they hand the session: how the child rebuilds the torch side, what
a pinned row lowers again (the `--code` string, the golden's embedded program, or the IR file's graph with its tail
of passes), and whether a wrong answer is fatal (a traced module on its own inputs) or reported (an IR reproducer on
random inputs). So the rules above hold on every path: a greedy pick that failed to bench is not benched again and
is not tuned, and its pinned rows bench unverified where a Torch twin exists. `--tune` needs a program it can lower
itself, so an IR file is refused. The command module holds the session, the report and the recording; what a worker
job runs lives with the backend (`backend/cuda/compare.py`, the comparison; `backend/correctness.py`, the checks;
`loader/binder.py`, the input binding), and `commands/ncu.py` is `--profile`. A helper refuses a run by raising
`CommandError` with the message and the exit code; the handler logs it and exits, and the whole-file walk moves on
to its next target.

**Autotuning.** `run --bench --tune N` measures N rows of a kernel
(`search/autotune.py`) — every schedule row crossed with the arms of each fork the kernel lowering opens on it
afterwards, the carried-state storage among them: the schedule prior's ten best first, then batches of eight Bayesian
optimization proposes from the log latencies measured so far. Each row benches exactly as an `--ab` row does, so its
clean rows land in the tune DB through the same recording and the next compile picks the fastest; a row that fails,
does not realize, or is flagged counts as a failure, never as a time. The CPU work of a tune runs on `EMMY_WORKERS`
forked processes — the walk of the schedule rows, their featurizing for the prior, each batch's compiles — and the
rows, their scores and their kernels are the same at any count.

A program of several kernels, or of one kernel that met a kernel-set fork of several arms, is tuned kernel by kernel
(`_tune_kernel_sets`), because a kernel set is priced as the sum of its pieces' rows and a piece measured only at the
prior's first schedule prices its set wrong. Before the first round it times the kernel set the priors take with nothing
measured, because a stored set wins every fork its rows reach, however few schedules were tried, and the arms beside it
still read those rows below their own fork. That set gets a quarter of the rows of the first round, one to ten a kernel,
and the compile then picks between the two sets. So to move a target off a slow stored set, tune the target
(`--realization NAME`): a tune of one of its pieces (`--kernel`) opens the forks of that piece alone. The step is left
out, with a line that says so, where the compile takes over 30 kernels, where the set holds a kernel that only ever
failed, and where one of its kernels runs over 100 times the statements of the compiled set's largest: a launch that
does not end holds the card. The last two rules hold for the arms below too. A round compiles the program as a deploy
would, tunes each kernel of that kernel set alone (N rows; a kernel the tune DB already holds N rows of is skipped),
then takes each arm a fork of that compile offered and did not take — the placement prior's best eight a fork — on the
fork's kernel alone, tunes the kernels that leaves (ten rows each at most), and stores every decision whose pieces
hold rows as a routing row. The compile that follows picks each of those forks from measured arms; a round on its
kernel set follows while that set changes, four at most. Each kernel alone is a program of one kernel with a bench
session of its own, so its rows are checked against its own greedy outputs and recorded as any tune's are, and the
session of the whole program reports the kernel set and its price after each round (`[tune]` lines) and adds no row to
its table. An arm is explored one decision off the compiled kernel set: a kernel set two unmeasured decisions away is
reached only when the first is measured faster. A layout arm of a weight several kernels read is measured for the
fork's kernel only, and stays unpriced until the other readers are. A pin that leaves a fork one arm leaves nothing to
explore there.

`--kernel NAME` (with `--golden PATH`) selects a file-local kernel reference (`Kernel.ref`, which can distinguish
kernels sharing one C name) and runs that kernel alone. A formed kernel uses its stored body, its weights and computed
tables bound to its program's constants, a piece's through the target it was cut from (`GoldenFile.executable`). A
derived cut piece replays its recorded parent decisions through the shared golden restamp replay, then takes a
single-node slice of the exact piece as those decisions minted it: its own cut, layout and split forks stay open, and
what it inherited, such as a split piece's partitioned axis, stays. Missing or stale routes and missing or ambiguous
exact identities are refused; relifting a derived body could tune a different kernel. The isolated rows file under the
identity the layer's compile reads. Adding `--realization NAME` selects an exact row owned by that kernel, holds the
kernel whole and pins its sizes, input regime and schedule. Explicit regime or schedule pins may disambiguate repeated
names; unresolved ambiguity is refused. `--record-greedy` then refreshes that proposal through the same guarded writer,
preserving its name and equivalent stored precision pins. It records only the kernel measurement, never a whole-target
latency; `--record` is refused for an isolated kernel. Unless evidence recording is off (`--no-record-evidence`, a
non-deployable regime, a bench below the tune bench standard), its `--bench` re-benches the greedy pick in isolation,
even with no pinned row beside it, and stores the kernel-set decisions the compile took into the tune DB, as a
realization's bench does: a cut or split of the kernel itself, pinned with `EMMY_KNOBS`, becomes a routing row whose
parent is that kernel, and a strict compile of its layer prices the kernel through it. A kernel can time differently
alone than inside its layer, so a winner still needs a whole-target re-bench to qualify its effect and record the
target's comparison with `torch.compile`.

`emmy eval golden --golden GOLDEN_FILE --serving-config PATH` is the release audit. The env must name that exact
canonical file. The command validates the nested schema and model provenance, requires the live GPU to match both the
config and the golden file, proves that every twin's kernels carry a row at every size and regime the config reaches the twin at (the width rows
of a static twin, the dynamic rows of a symbolic one), and re-traces the exact
static/symbolic precision matrix. A warm shape names its lane (the ``:fm`` suffix), so a served process in a lane
compiles the static twins of that lane's widths and nothing else; a server whose `SERVE_ENV` sets `EMMY_FAST_MATH=1`
runs every shape in the fast-math lane, the pinned one included, so its config has no standard lane to audit. The
serving-matrix compile asks the same of each
lane's rows — a symbolic twin in every lane, a static twin where its width is warmed. Any missing row or twin the
golden rows do not decide is a non-zero release failure. Model, revision, GPU, and serving widths therefore have no
independent audit flags.

The gate is strict evidence: the **serving-matrix compile** lowers each precision lane's serving twins inside
`golden.sole_evidence` — only that lane's rows as golden evidence, the machine-local prior and tune DB out of the way,
strict evidence on — on the live card the golden names and under the precision regime the environment spells, the one
`serve` deploys under: a fork no golden row decides is an `EvidenceError` naming the kernel and the fork, and the gate
reports it per twin. A kernel whose lowering stops forking, or a schedule that stops being offered, therefore fails
loudly here instead of silently deploying from the prior.

Each twin compiles in the cache regime the serving config declares (`EMMY_COLD_CACHE` in `SERVE_ENV`), the
`COLD_CACHE` pin every lane's rows then carry, under the context `serve` probes under that lane's pins. The coverage
check matches rows on their full pins, so a row recorded in the other cache regime is a missing row, never evidence.

**Command modules:** `commands/bench/`, `commands/deploy/{ssh,local,cloud}.py` (`deploy ssh` auto-detects the remote GPU
via SSH, `deploy local` the local GPU
via PCI sysfs, both resolve the matrix + apply a scale-out strategy; `deploy cloud` resolves the matrix from
`--gpu`/`--gpu-count`, or from a plan file naming several models), `commands/teardown.py`, and `commands/vm/` (a CLI
handler per provider). Each exposes a `handle_*` and a `register_*` function. Every deploy hands the orchestrator one
list of services (a resolved recipe, its GPU devices, its host port), built by `replica_services` for one recipe and
by `deploy/plan.py` for a plan.

## Data Flow

```
Recipe dirs (positional args)
    |
    v
enumerate_tasks() -> list[BenchmarkTask]
    |
    v
Prepare per-recipe run directories:
    +-- create <recipe_dir>/<YYYY-MM-DD_HH-MM-SS> for a real run (dry runs only report it)
    +-- initialize one atomic YAML experiment record per task
    |
    v
GroupByModelAndGpuPlanner.plan() -> list[ExecutionGroup]
    |
    v
asyncio.gather(*groups)  -- each group runs as async task:
    |
    v
provision_cloud_vm() -> VMConnectionInfo
    |
    v
For each task in group:
    +-- set gpu_device_ids if task.gpu_count < group.gpu_count
    +-- deploy(DeployParams) -> compose up
    +-- run_benchmark_workload()
    +-- capture raw client/server logs and update the experiment record
    +-- teardown() (also after a failed deploy; skipped with --no-teardown)
    |
    v
delete_cloud_vm(conn.delete_info) (skipped with --no-teardown; the active handle stays in each affected record)
```

## Timing metrics

`emmy/timing.py` provides `PhaseTimer` — an ordered collector of `phase -> seconds` durations, threaded by
mutation through the async deploy/bench chain (so `run_deploy()` keeps its `bool` return). Each phase is wrapped in
`async with timer.ameasure(name)` (sync `measure()` also exists); the elapsed is recorded even if the body raises,
and a `[timing] <name>: 12.3s` line is logged. Phase-name constants live in `timing.py`.

**Measured phases:** provisioning `vm_provision`, `remote_provision`; deploy `image_pull`, `model_download`,
`model_load_and_warmup` (detached `compose up -d` until `/health` answers — weight load into GPU + CUDA graph capture +
warmup; polled with short SSH calls, so a reset connection costs one probe, and a service that exits fails at once),
`smoke_test`; plus `benchmark`, `teardown`, and `command` (command recipes). After `model_load_and_warmup`,
`orchestrate.py` scrapes `docker compose logs` and runs `log_phases.parse_engine_load_phases()` +
`log_phases.decompose_model_load()` to break that window into a **non-overlapping** set of sub-phases that sums to the
parent: `startup` (container + CUDA init + imports) / `weights_load` / `torch_compile` (engine kernel / torch.compile
time) / `engine_warmup` (profile + KV cache + warmup, derived from vLLM's `init engine … took X s` line) /
`cuda_graph_capture`. When the engine-init line isn't present (older vLLM / SGLang) the unattributed time collapses into
a single `other` remainder. All of these are a breakdown of `model_load_and_warmup`, so they are **excluded from
`total`** (which would otherwise double-count). Near-zero phases
(removing the container, health poll, system-information retrieval) are intentionally not timed, so the phases don't
fully sum to raw wall-clock.

**Attribution:** provisioning runs once per `ExecutionGroup` (shared VM) but is seeded into each task's timer, so every
task's record reflects what it cost to stand up its host. `vm_provision` is omitted for fixed/local hosts (no VM
created). `timing["benchmark"]` is the wall-clock client phase, including docker bench-client startup. Workload timing
values stay only in raw experiment artifacts.

**Output:** `bench` persists timing under `execution.timing_seconds` in each experiment record and prints a per-task
`TIMING` table in the end-of-run summary (`commands/bench/__init__.py::_format_timing_table`).
Standalone `deploy local/ssh/cloud` are display-only (no results dir) — they log the `PhaseTimer.format_table()`
breakdown at the end.

### Fixed-host mode (`--local` / `--ssh`)

When the user supplies pre-allocated hosts via `--local` and/or `--ssh user@host[:port]`,
`bench` skips cloud provisioning entirely. `benchmark/fixed_hosts.py` resolves each host
into an `AllocatedHost(conn, gpu_name, gpu_count)` (GPU detected through `detect_local_gpus()` /
`detect_remote_gpus()` using the shared `system_info` PCI probe), then validates that every
planned `ExecutionGroup` can run on at least one supplied host. The dispatcher
`_run_groups_on_hosts()` routes each group to a compatible idle host (locking per-host so
each runs at most one group at a time) and calls `run_execution_group(...,
preallocated_conn=host.conn)` — which skips both `provision_cloud_vm()` and
`delete_cloud_vm()`. The host outlives the run, but its serving workload does not: each task tears it down exactly as
a provisioned VM's would, unless `--no-teardown` keeps it. `provision_remote()` (Docker, NVIDIA Container Toolkit, optional
driver/CUDA pinning) still runs and is idempotent, so already-provisioned hosts are a
fast no-op while bare VMs (e.g. straight from `vm create`) get set up on first use.

## CLI Command Tree

```
emmy
+-- deploy
|   +-- local    -- deploy locally via docker compose
|   +-- ssh      -- deploy to remote server via SSH
|   +-- cloud    -- provision cloud VM + deploy via SSH
+-- bench        -- deploy + benchmark + teardown on cloud VMs
+-- serve        -- vllm serve with the emmy embedding plugin (optional one-shot bench)
+-- teardown     -- clean up VMs left by bench --no-teardown
+-- publish      -- validate, tag, and push the canonical image named by one recipe
+-- db
|   +-- import    -- fill a DB instance from golden files and tune DBs, each source's rows row for row
|   +-- export    -- write a DB instance's rows as a dataset directory: golden pools, measured pools, provenance
|   +-- check     -- count the rows of a DB instance whose tables disagree with themselves
+-- recipe
|   +-- list      -- inspect and filter compact recipe metadata
|   +-- query     -- filter and order normalized recipe or deployment rows
|   +-- create    -- create a validated onboarding shell
+-- vm
    +-- create
    |   +-- gpu        -- name a GPU from the hardware table (orchestrator: retries + fallback)
    |   +-- gcp
    |   +-- cloudrift
    +-- delete
        +-- gcp
        +-- cloudrift
```

## CLI Reference

`emmy --version` prints the installed distribution version (`unknown` when running straight from a source checkout
with nothing installed).

Everywhere a recipe directory is accepted — `deploy local` / `ssh` / `cloud` via `--recipe`, and `bench`'s
positional arguments — a bare name with no path component instead selects one of the recipes from the automatically
detected editable checkout or installed bundle, copying it into the current directory first. An existing path wins.
See [`emmy/recipe/ARCHITECTURE.md`](../recipe/ARCHITECTURE.md) for why the copy is mandatory.

### `emmy recipe`

`recipe list` renders compact metadata without loading complete serving configurations into an automation prompt.
It detects the installation: editable checkouts use their live top-level `recipes/`, while wheels use their packaged
runnable set.
`--json` emits the versioned catalog object documented in the recipe architecture; each record includes the current
heat score, matrix-expanded GPU/count/context metadata, and whether the recipe is runnable. Machine consumers reject
unknown versions.
`recipe query` applies repeatable constrained predicates and stable sort keys to normalized catalog rows. A
`deployment.*` field expands recipes into deployment rows. CloudRift availability, Robots-team access, and committed
results history are lazy computed fields, so ordinary catalog-only queries perform no provider or Git work.
`--candidate MODEL GPU COUNT` supplies one exact external deployment; a matching recipe contributes its lifecycle
metadata, while an absent model becomes onboarding work. `--root` exists on this automation-oriented interface so
callers can run control code from one checkout against recipe data in another; without it, query and list use the same
installation-aware catalog.
`recipe create` writes a minimal disabled `onboarding`/`untested` shell, validates every GPU against the hardware
table, accepts one to three native `deploy.gpu`/`deploy.gpu_count` setups, and never overwrites an existing model or
directory. A manually created shell starts with `model.heat: 0` until discovery refreshes it.

```bash
emmy recipe list [--json]
emmy recipe query [--filter EXPRESSION]... [--sort EXPRESSION]... [--limit N] \
  [--candidate MODEL GPU COUNT] [--root ROOT] [--json]
emmy recipe create <org/model> [--root ROOT] [--task generate|embed] --rationale TEXT \
  --deployment GPU COUNT [--deployment GPU COUNT]...
```

### `emmy deploy local`

Runs `docker compose` directly on the current machine. Auto-detects the local GPU via PCI sysfs and selects the matching `matrices` entry from the recipe.
`--engine {vllm,sglang,native}` keeps only the card's entries that engine serves, so a card with a native lane beside
its vLLM lane deploys either (recipe ARCHITECTURE, "The Native Lane").

```bash
emmy deploy local --recipe <path> [--dry-run] [--teardown]
emmy deploy local --recipe <path> --gpu "..." --gpu-count N    # override detection
emmy deploy local --recipe <path> --engine native               # the card's native lane
```

### `emmy deploy ssh`

Deploys to a remote server via SSH + SCP. Auto-detects the remote GPU and resolves the matrix the same way as `deploy local`. The remote host is responsible for having Docker + NVIDIA toolkit installed (or supplying `deploy.driver_version` / `deploy.cuda_version` in the recipe — see Recipe ARCHITECTURE).

```bash
emmy deploy ssh --recipe <path> --ssh user@host[:port] [--ssh-key ~/.ssh/id_ed25519] [--serving-api-key KEY] \
  [--dry-run] [--teardown]
emmy deploy ssh --plan plan.json --ssh user@host[:port] [--vm-proxy URL]
```

`--plan` (exclusive with `--recipe`) runs a plan's models on the host it was written for: the detected GPU name and
count must equal the plan's `gpu` and `gpu_count`, or the command exits before provisioning anything. The plan is
validated and its services deployed exactly as under `deploy cloud --plan` below (one container per model on host
port `8000 + i`, shared-device start order, a health check and smoke test per slot, no nginx); there is no rental,
lease or result file, so `--teardown` is how the project comes down.

`--vm-proxy URL` routes the host's image pulls, weight downloads and package installs through an HTTP proxy; it
behaves exactly as under `deploy cloud` below.

`--serving-api-key KEY` (on `deploy local`, `ssh` and `cloud`; default `$EMMY_SERVING_API_KEY`) makes the
deployment protected: every model request must send `Authorization: Bearer KEY`. One key covers every model of a
plan. See "protected deployment" in the deploy library section above for what each engine leaves open.

### `emmy deploy cloud`

Provisions a cloud VM and deploys via SSH. Requires `--gpu` and `--gpu-count` to select the matching matrix entry from
the recipe (no auto-detection — there is no host yet). When several providers offer a GPU, their hardware-table order
sets fallback preference; pass `--provider {gcp,cloudrift}` to restrict the search to one provider.

```bash
emmy deploy cloud --recipe <path> --gpu "NVIDIA H200 141GB" --gpu-count 8 [--provider gcp] [--name prefix]
emmy deploy cloud --plan plan.json [--result-json out.json] [--lease lease.json --owner NAME] \
  [--vm-active-timeout SECONDS] [--vm-proxy URL] [--node ID_OR_HOSTNAME] \
  [--instance-type BASE_TYPE]
```

Without a fraction, `--gpu`/`--gpu-count` pick the highest `engine.llm.gpu_memory_utilization` among the entries
for that GPU and count: the whole-GPU qualification, whatever order the recipe lists them in.

`--vm-active-timeout SECONDS` (default 1800) bounds how long a rented CloudRift VM may take to become Active before
Emmy terminates it and tries the next candidate. A node that has to download the VM image first can need more than
the default (an on-prem cluster fetching it through a proxy took about an hour). GCP has its own `create_timeout_*`
provider keys.

`--node ID_OR_HOSTNAME` rents on exactly that CloudRift node, for a caller that has already chosen the machine. It
implies `--provider cloudrift` and is an error with `--provider gcp`. A hostname is resolved through an
operator-only listing, so a customer key passes the node ID. Nothing is rented anywhere else: when the node is full,
or the VM never becomes Active, the deploy fails.

`--instance-type BASE_TYPE` names the CloudRift base instance type to rent, such as `h200-8-generic`: the name a
node carries, without the GPU count, which still comes from the recipe or the plan. It replaces the types the
hardware table lists for the GPU, so no other type is tried, and like `--node` it implies `--provider cloudrift`.
A node carries one base type, so a caller that names both gets exactly one rental request.

`--vm-proxy URL` (also on `deploy ssh`) is for a host that reaches the internet only through an HTTP proxy, such as a
VM on a VLAN with no default route. The URL must be `http://HOST:PORT` or `https://HOST:PORT` — anything else is an
argparse error before anything is rented — and credentials in it are redacted from every log line. Once Docker is
known to be installed and before the first pull, Emmy writes `/etc/systemd/system/docker.service.d/http-proxy.conf`
(`HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY=localhost,127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16`),
restarts the daemon only when that file changed, and fails the deploy at once if
`curl -x URL https://registry-1.docker.io/v2/` gets no HTTP status back through the proxy. The same six variables, in
both spellings, go into every engine container and the model-download container, and every provisioning command runs
with them exported, so Docker, the NVIDIA packages and the weights all come through the proxy. Name the proxy by IP
when the host has no working DNS: a hostname only draws a warning, since only the host itself could resolve it.

`--plan` (exclusive with `--recipe`) deploys several models on one VM. The plan is JSON:

```json
{
  "schema_version": 1,
  "gpu": "NVIDIA H200 141GB",
  "gpu_count": 2,
  "models": [
    {"recipe": "Qwen3-30B-A3B-Instruct-2507", "gpu_memory_utilization": 0.55, "gpu_device_ids": [0]},
    {"recipe": "Qwen3-Embedding-0.6B",        "gpu_memory_utilization": 0.35, "gpu_device_ids": [0]},
    {"recipe": "Qwen3.5-27B-AWQ",             "gpu_memory_utilization": 0.9,  "gpu_device_ids": [1]}
  ]
}
```

Every check runs before anything is rented, and each error names the model: a recipe (bare name or path, resolved
like `--recipe`) must have a matrix entry matching the plan's GPU, `len(gpu_device_ids)` and the fraction exactly;
that entry must run as one container (its GPU count equals its tensor × pipeline × data parallelism, so an entry that
relies on replica fan-out is rejected); device ids are distinct and below `gpu_count`; the fractions of the models
sharing a device add up to at most 0.95; the recipes agree on driver/CUDA pins. The VM is rented at exactly this
shape (no larger fallback candidate) with ports 22 and `8000 + i` for model *i*, which becomes Compose service
`{engine}_{i}` pinned to its devices. A service starts only after every earlier service it shares a GPU with is
healthy (vLLM checks free memory against its whole fraction at start-up), and each is health-checked and
smoke-tested on its own port. No nginx.

`--result-json PATH` writes, atomically and only on success, `{"schema_version": 1, "cloud_instance_id": …,
"models": [{"index": i, "recipe": …, "endpoint": "http://HOST:PORT/v1"}, …]}` with the externally reachable port
of each model. `--lease PATH --owner NAME` persists the instance id the moment the provider returns it, before the
VM is ready, and leaves it in place on every later failure so the VM can always be torn down; it is the same lease
`vm create gpu` writes and `vm delete lease` consumes (see the provisioning architecture). Neither file is written
in `--dry-run`, which validates the plan and prints what would run.

### Hardware-Aware Deploy (Local / SSH)

Both `deploy local` and `deploy ssh` auto-detect the target GPU by scanning PCI sysfs device IDs (locally or over SSH) and select the matching `matrices` entry. If more GPUs are available than the recipe's base configuration needs, a scale-out strategy is applied (`--scale-out-strategy {data-parallelism,replica-parallelism}`, default `data-parallelism`).

### `emmy serve`

`--runner generate --native` selects the experimental Rust text server. Its launcher prepares or reuses a checkpoint-owned
bundle and executes a prebuilt binary. Native arguments are validated separately; vLLM forwarding remains the default.
See the [native serving contract](../serving/native/ARCHITECTURE.md) for supported options and preparation controls.


Serves an embedding model (or a generative chat model via `EmmyGenModel` with `--runner generate`, defaulting to
fp16 and accepting explicit `--dtype bfloat16`) through vLLM with the emmy plugin flags baked in (`serving/` plugin;
needs the `serving` extra). Without `--runner` the
runner is resolved the way vLLM resolves `--runner auto`, from the checkpoint's config and a Sentence Transformers
`modules.json`, cached or fetched, so a bare `emmy serve MODEL` needs no flag. Unrecognized flags forward to `vllm serve`; tokens after a literal `--` forward verbatim (emmy's
own flags are otherwise extracted wherever they appear — argparse REMAINDER swallows everything after MODEL, so the
handler re-parses it; see `commands/serve.py::_split_own_flags`). `--max-model-len 4096` (the dynamic-dim cap) is
applied for both engines unless overridden, so `--stock` is an apples-to-apples baseline. **`--revision` forwards to
vLLM *and* reaches the emmy runner** — the plugin composes `<repo>@<revision>` and every checkpoint read inside emmy
resolves that commit (see `serving/ARCHITECTURE.md`); without it a repo publishing several branches warns loudly and
takes its default. `MODEL` itself also accepts the `<repo>@<revision>` spelling `emmy pull` / `compile` / `run` use:
the handler splits it into the bare id plus `--revision` before building either command, because vLLM takes the two
apart and, left joined, the id resolves nowhere — every local config probe then returns `None` and the checkpoint
special cases those feed (the coded-checkpoint unquantized override, the MoE capture-size cap) no-op. An
explicit `--revision` wins. So a served rung can be reproduced off the CLI. A probe also returns `None` for a config
it cannot read, a family Transformers does not know among them: `serve` then warns once, with the model and the error,
and goes on. Only a config that is not in the local cache, or a hub out of reach, stays quiet. Generative serving
defaults to **whole-step CUDA graphs for decode AND chunk/mixed steps** (a `--compilation-config` with
`cudagraph_mode: FULL` + capture sizes laddered up to `--max-num-seqs` plus the chunk rungs, and
`--attention-backend TRITON_ATTN` — mixed-batch full capture needs a backend declaring always-supported capture;
`EMMY_GEN_CHUNK_CAPTURE=0` restores the decode-only `FULL_DECODE_ONLY` config; capture sizes above
`--max-model-len` — the rider-top rung — are made safe by the plugin's dummy-run seq-lens clamp
(`serving/vllm_patches.py`); see
`serving/ARCHITECTURE.md`); pass vLLM's own `--enforce-eager` to opt out (forced automatically when
`EMMY_GEN_DECODE_BUCKET=0`). An MoE model's ladder is capped at capture size 1: single-token decode rides the
fixed-slot expert tier, while wider steps ride the routed expert dispatch, which host-syncs and a whole-step capture
cannot record (a tensor-parallel boot, whose ranks each hold a slice of every expert, serves batches up to the decode
bucket through the slots, and a caller's ladder may then reach that width); `_is_moe_model` probes the LOCAL config
cache as UX, a caller-supplied `--compilation-config` on an MoE model is checked at boot, and `EmmyGenModel.__init__`
carries the authoritative guard for probe misses). A checkpoint with GDN layers (`linear_attention` in its
`layer_types`: Qwen3.5 / Qwen3.8) boots the `EmmyGenHybridModel` architecture and captures decode steps only
(`FULL_DECODE_ONLY`, no chunk capture), because a GDN layer runs over per-request token ranges read on the host, which
only a uniform decode step repeats from its capture; `_has_gdn_layers` probes the local config
the same way, and `EmmyGenModel.__init__` refuses such a checkpoint by name when the probe missed (see
`serving/ARCHITECTURE.md`). A Qwen3.5 / Qwen3.8 vision-language checkpoint (`Qwen3_5ForConditionalGeneration`)
boots `EmmyGenQwenVLModel` instead, vLLM's vision tower in front of the same hybrid trunk with the same capture,
unless `--language-model-only` is passed; on a probe miss (`_serves_images`) the boot serves text only.
With `--enable-lora`, the generative arm selects the LoRA model and defaults to eager execution while mixed
base/adapter CUDA graph replay remains unqualified. An explicit vLLM compilation setting is forwarded unchanged.
Under `--speculative-config` the ladder is derived from the resulting
`query_len = num_speculative_tokens + 1`: dense candidates, each floored to a multiple of `query_len`, so that vLLM's
round-up to that multiple cannot push a step's padded width past the decode bucket and off the static decode twin
(`serving/ARCHITECTURE.md` carries the rule and its invariant). The emmy generative arm also defaults
`--gpu-memory-utilization` to **0.97** (its
runtime residents are invisible to vLLM's torch-only profiler, so the 0.90 line can fail the min-KV fit at long
model lens; stock keeps 0.90) and `--max-num-batched-tokens` to **the runner's prefill capacity + the decode
bucket** for the base path — the bucket-sized rider headroom is covered by the chunk+decode twin row split
(`serving/ARCHITECTURE.md`), so full chunk steps keep carrying their decode riders; an explicit value past that cap
is rejected. The LoRA path uses the prefill capacity without rider headroom and chunks wider steps. Capacity is the
dynamic-dim cap unless `EMMY_GEN_PREFILL_CAPACITY` pins it lower (the activation-arena
lever for a card the weights nearly fill), and the default follows it down. `EMMY_SERVING_BATCHED=1`
embedding serving defaults `--max-num-batched-tokens` to `max_num_seqs × max_model_len` so scheduler steps can fill
the batch. A checkpoint whose compressed weights emmy's loader owns end to end (**EXL3**, **AWQ**, **MXFP4** and **NVFP4**)
is additionally presented to vLLM as **unquantized** through the `--hf-overrides` — either vLLM carries no method
for the scheme and would refuse the boot outright, or it would stand up its own quantizer over weights the runner
already reads coded; nothing in the engine needs one, since the runner owns every coded
weight and the one vLLM-owned parameter (`lm_head`) decodes to fp16 at load. Which schemes those are is the loader
band's call (`compiler/loader/quant.py::engine_config_overrides`), not the command layer's.

```bash
emmy serve Qwen/Qwen3-Embedding-0.6B --gpu-memory-utilization 0.8   # plugin server (Ctrl-C to stop)
emmy serve Qwen/Qwen3-Embedding-0.6B --bench --random-input-len 32  # start → bench → results → shutdown
emmy serve Qwen/Qwen3-Embedding-0.6B --bench --stock                # raw-vLLM baseline of the same bench
```

Without `--bench` the process execs `vllm serve` (signals flow to vLLM directly). With `--bench` the server runs as a
subprocess (logs to a temp file), `/health` is polled (`--health-timeout` seconds, default 1800 — first boot compiles
the model; raise it when a fresh-serving-shape compile runs longer, e.g. a new prefill-bucket/max-num-batched-tokens
combination on a big model, or the kill lands mid-compile and no pack is saved), then
`vllm bench serve` runs against it (`--max-concurrency` / `--num-prompts` / `--random-input-len` / `--bench-seed`, and
`--random-range-ratio`, which draws each prompt's and output's length uniformly within that ratio of theirs) and the
server is torn down. The bench backend follows the model: embeddings hit `--backend openai-embeddings --endpoint
/v1/embeddings`; **`--runner generate`** hits `--backend openai --endpoint /v1/completions` with `--random-output-len`,
and `--temperature` samples at that temperature where the bench is greedy by default. `--native` takes the same bench.

The vLLM child inherits an environment with this interpreter's bin dir prepended to `PATH` (`serve.py::_child_env`):
invoking `./venv/bin/emmy` by absolute path does not activate the venv, so the generative server's inductor-compile
subprocess would otherwise die with `FileNotFoundError: ninja` (ninja is pip-installed into that same bin). A
**multimodal `--stock` baseline** (e.g. gemma-4-12B) still needs `--language-model-only` passed through — stock vLLM
loads the full multimodal checkpoint and the vision encoder's budget check rejects the small `--max-num-batched-tokens`
the emmy arm runs at; the flag is a plain vLLM passthrough, only meaningful for the raw-vLLM arm.

### `emmy bench`

Loads each recipe, provisions cloud VMs, deploys the model, runs `vllm bench serve`, captures results, and tears down. Recipes sharing the same model and GPU type are grouped onto the same VM (see `GroupByModelAndGpuPlanner`).

```bash
emmy bench recipes/*                                    # All recipes
emmy bench experiments/.../optimal_mcr_rtx5090          # An experiment
emmy bench recipes/* --filter "deploy.gpu=*5090*"       # Subset (fnmatch glob, AND across multiple --filter)
emmy bench recipes/* --gpu-concurrency 4                # Split each (model, GPU) group across up to N VMs
emmy bench recipes/* --no-teardown                      # Retain the VM handle in experiment records for later cleanup
emmy bench recipes/* --local                            # Run on this machine via ssh to 127.0.0.1
emmy bench recipes/* --ssh user@host1 --ssh user@host2  # Pre-allocated host pool (no provisioning; hosts are kept, workloads torn down)
```

Each actual run creates `{recipe_dir}/<YYYY-MM-DD_HH-MM-SS>/`. Every expanded row writes one `*.experiment.yaml` plus
raw logs or declared command results; dry runs do not create a directory. The runner emits no JSON/TXT wrapper or
report.

### `emmy publish`

Publishes the local serving image named by one concrete inference recipe. The recipe image is the destination and
must match `cloudriftai/(vllm-emmy|1cat-vllm|emmy-native)-<model-slug>:<runtime-version>-<source-sha>`, where the
source SHA is
7–12 lowercase hexadecimal characters. The model slug comes from the same `emmy.publish.model_slug()` implementation
used by `docker/vllm-emmy-serve/model_slug.sh`; `latest`, hardware tags, and qualification suffixes are rejected.

The local source must carry `ai.emmy.publish.family`, `ai.emmy.model.id`, `org.opencontainers.image.version`, and
`org.opencontainers.image.revision` labels matching the recipe destination. `--source-image` retags a local build
whose temporary name differs from that destination. A matrix is accepted only when it expands to one concrete
variant, among those `--engine` serves when given: `--engine native` publishes a card's native lane
([emmy-native](../../docker/emmy-native/ARCHITECTURE.md)), whose runtime version is the Emmy package's.

Before any mutation, the command checks the registry destination. An existing destination is accepted only when its
digest is already among the local image's `RepoDigests`; a different or unprovable digest is never overwritten. After
a push, the registry digest must appear on the local destination image. `--dry-run` performs every read-only gate and
prints the pending Docker commands; an actual push requires the explicit noninteractive `--yes` confirmation.

```bash
emmy publish recipes/MyModel --source-image local/my-model:baked --dry-run
emmy publish recipes/MyModel --source-image local/my-model:baked --yes
```

**`--local` note:** runs the workload over SSH to `127.0.0.1` (same code path as remote hosts). Requires a running SSH server on localhost and that `--ssh-key` (default `~/.ssh/id_ed25519`) is in `~/.ssh/authorized_keys`. Quick check: `ssh -i ~/.ssh/id_ed25519 $USER@127.0.0.1 echo ok`.

**Fixed-host mode:** when `--local` and/or `--ssh` are supplied, `bench` detects each host's GPU and verifies that every planned execution group can run on at least one host (matching `deploy.gpu` and sufficient `deploy.gpu_count`). Unsatisfied groups abort the run before any work starts. Fixed hosts are never deleted at the end of the run.

### `emmy teardown`

Cleans up VMs left running by `bench --no-teardown`. It finds active infrastructure handles in the experiment records,
deduplicates shared VMs, and atomically updates their state after deletion.

```bash
emmy teardown <experiment_dir> [--ssh-key ~/.ssh/id_ed25519]
```

### `emmy vm create / delete / audit / available`

Manages cloud GPU VM lifecycles directly. Instances are ephemeral — `delete` removes them entirely. Run `emmy vm create {gpu,gcp,cloudrift} --help` for full flag lists.

There are two `vm create` modes:

* **`gpu`** (recommended) — name a GPU from the hardware table; the orchestrator picks the provider and instance type, retries transient failures, and falls back to alternative candidates on capacity errors. Same code path as `deploy cloud` and `bench`.
* **`gcp` / `cloudrift`** — single-shot manual create. You pass the exact `--machine-type` / `--instance-type`. No retries, no fallback. Useful for debugging an exact instance shape or for instance types not yet in the hardware table.

```bash
# GPU-based (uses orchestrator: retries, candidate fallback, orphan cleanup)
emmy vm create gpu --gpu "NVIDIA H200 141GB" --gpu-count 2 \
  --ssh-key ~/.ssh/id_ed25519 --provider cloudrift

# Manual single-shot
emmy vm create gcp --instance my-vm --zone us-central1-a --machine-type a2-highgpu-1g
emmy vm delete gcp --instance my-vm --zone us-central1-a

emmy vm create cloudrift --instance-type rtx4090.1 --ssh-key ~/.ssh/id_ed25519.pub
emmy vm delete cloudrift --instance-id <id>
emmy vm delete cloudrift --tag "$EMMY_RENTAL_TAGS"     # every active VM carrying all the tags, verified stopping

# Which of these GPUs CloudRift can rent right now, as a JSON list (one exact single-GPU instance type each)
emmy vm available "NVIDIA GeForce RTX 5090" "NVIDIA Tesla V100 SXM3 32GB"
```

`available` reads the same availability `emmy recipe query`'s `deployment.availability.cloudrift` reads
(`candidates.rentable`). The tag form of `delete` is the cleanup every renting workflow runs: a VM a dead run left
behind carries the workflow's tags, so it is found without a lease.

Automated jobs can require an exact physical GPU count and persist an interrupt-safe ownership lease:

```bash
emmy vm create gpu --gpu "NVIDIA H200 141GB" --gpu-count 1 --exact-gpu-count \
  --lease /tmp/onboard-vm.json --owner cloudrift-ai/emmy/123-1 --json
emmy vm delete lease /tmp/onboard-vm.json --owner cloudrift-ai/emmy/123-1
emmy vm audit lease /tmp/onboard-vm.json --owner cloudrift-ai/emmy/123-1
```

The lease records the provider deletion handle before readiness polling, then adds SSH connection details. Delete and
audit accept only the exact recorded owner and never enumerate unrelated provider resources.

CloudRift attach to a specific network with `--network <name>` (on `vm create cloudrift`, `vm create gpu`, `deploy cloud`, and `bench`). The name must exist in the target datacenter; omit to let CloudRift pick a public network.

**Extra authorized keys.** `--ssh-key` is the *private* key emmy connects with; its `.pub` is always installed in
the VM's `authorized_keys`. To grant additional people access, pass `--authorized-key PATH` (repeatable, on `vm create
gpu` and `deploy cloud`) — each points to one public key file. The authorized set becomes `[ssh-key's .pub] + [every
--authorized-key]` (CloudRift via the rent payload's `PublicKeys` list; GCP via newline-joined `ssh-keys` metadata).
Missing or empty `--authorized-key` files fail fast before any VM is provisioned; a missing `--ssh-key` `.pub` warns
(no `ssh-keys` metadata is set) instead of aborting, since OS-Login-only projects can still SSH without it.

**GCP OS Login.** On GCP the `ssh-keys` metadata above is **instance-level** (temporary — it dies with the VM, no
project-wide key needed). But a project whose common metadata sets `enable-oslogin=TRUE` makes GCP **ignore** instance
`ssh-keys` entirely, so emmy also pins `enable-oslogin=FALSE` in the **same** `--metadata` flag (a second
`--metadata` would overwrite the first; `enable-oslogin` goes first so the multi-line `ssh-keys` value stays last). The
instance value overrides the project one — *unless* an org policy **enforces** `constraints/compute.requireOsLogin`, in
which case instance metadata can't turn OS Login off and keys must be registered through OS Login
(`gcloud compute os-login ssh-keys add`). Check with `gcloud resource-manager org-policies describe
compute.requireOsLogin --effective --project=PROJECT`: `booleanPolicy: {}` (or absent) = not enforced = the
`enable-oslogin=FALSE` path works.

```bash
emmy vm create gpu --gpu "NVIDIA H200 141GB" --gpu-count 2 --provider cloudrift \
  --authorized-key ~/.ssh/alice.pub --authorized-key ~/.ssh/bob.pub
```

**GCP provisioning model.** `vm create gpu` defaults to the per-GPU model from `hardware.GPU_GCP_PROVISIONING_MODEL`
(`DEFAULT_GCP_PROVISIONING_MODEL = FLEX_START`). Pass `--provisioning-model {FLEX_START,SPOT,STANDARD}` to override it —
`STANDARD` rents an **on-demand** VM. Because this routes through the orchestrator, on-demand still gets the full
`config.yaml` treatment (CUDA image, large boot disk, service account, SSH-key metadata) — the manual `vm create gcp`
path does not. GCP-only; ignored for CloudRift candidates.

```bash
emmy vm create gpu --gpu "NVIDIA B200" --gpu-count 8 --provider gcp --provisioning-model STANDARD
```

#### Allocation strategy (shared by `deploy cloud`, `bench`, `vm create gpu`)

All three commands go through `provision_cloud_vm()` in `emmy/provisioning/cloud.py`. It enumerates preference-ordered
candidates from `hardware.GPU_INSTANCE_TYPES` and fans GCP entries across `GPU_GCP_ZONES`. Each candidate gets up to
`SAME_CANDIDATE_RETRIES` transient attempts. `CapacityExhausted` advances; `TerminalProvisionError` aborts. Without a
filter, fallback can cross providers in hardware-table order; `--provider` restricts the complete search.

Capacity-class signals recognized today: CloudRift HTTP 503/429 on rent, CloudRift `Inactive` terminal status /
readiness timeout, GCP `ZONE_RESOURCE_POOL_EXHAUSTED` / `QUOTA_EXCEEDED` / `STOCKOUT` in `gcloud` stderr, and GCP
`RUNNING`-status timeout. Both providers terminate VMs they created but couldn't bring to readiness, so orchestrator
fallback does not leak orphan instances.

GCP project is inferred from `gcloud` config. CloudRift reads `CLOUDRIFT_API_KEY` and `CLOUDRIFT_API_URL` from the
environment by default. **H200 on CloudRift** is only available on on-prem clusters — set `CLOUDRIFT_API_URL` to the
on-prem endpoint (the public `api.cloudrift.ai` does not offer H200).

### `emmy db`

The dataset DB is the tune DB's tables in a file of their own, never read by a compile: the file `--db PATH` names on
every subcommand — never a default, so nothing here can touch the tune DB (`_data/dataset.db` in the examples, under
the ignored `_data/`).
`import [SOURCES…] --db PATH [--fresh] [--repository]` fills it, and nothing else does: a source is a golden file or
a tune DB file; `--repository` adds every hardware golden, the set the priors are fit on under `--fresh` (README, "Fit
the priors"). A recipe's golden is no training data: its rows reach the priors once promoted into the card's hardware
golden. A golden file is the DB's shape, so the import
goes row for row (`golden.evidence.import_file`), each row under the context of its own regime and the exact identity
computed from its stored kernel (one whose body no longer lowers is skipped with a warning). A tune DB is an instance
of the same schema: the rows it measured itself are copied under the keys it holds them by
(`SearchDB.import_measured`), which is what gives the dataset its measured pools; a row it imported from a golden
file stays behind. A source's rows are filed under its kind and digest — `golden:` for a golden file, `tune:` for a
tune DB; a source the instance already holds is skipped, and `--fresh` rebuilds from nothing. A held source is
recorded in the `source` table whatever became of its rows, so naming it again is a no-op and a report can list its
sources. `export --db PATH OUT
[--space {schedule,placement}] [--pool-sample N] [--seed N] [--jobs N] [--candidates PATH…]` writes the instance's rows as the dataset of
one space at `OUT` (`search/dataset/document.py` owns the format): the schedule space is every golden pool enumerated
from its kernel's definition and packed (`db/export.py` over `ranking.build_golden_groups`; the pipeline
ARCHITECTURE's Part 8 owns the pool), each holding the rows the candidate files `--candidates` names (files or
directories) measured on its group — over 1.1× slower than the golden a labeled negative, faster a stale golden the
manifest lists (`stale`) — and every measured pool labelled with its microseconds; the placement space is
every golden kernel's placement forks, each the arms the cut pass offers with the golden's arm marked
(`ranking.build_placement_groups`); each pool carries the constant inputs its own file's program binds, which the
import filed beside the rows (the `constant` table), so the walk offers the forks a deploy sees, the layout fork of
a transposed weight among them, and the export opens no golden file. Both spaces carry the provenance — the DB, its
sources by digest, the space, the sample and seed, the featurizer version and the compiler commit. `emmy fit` and
`eval prior` read that directory and never
the DB; exporting the same instance twice writes the same bytes. The pools are enumerated, walked and featurized
`--jobs` at a time, one pool per worker process (default: `EMMY_WORKERS`, one per core) — the export's whole cost; the
pools are independent and the draw is seeded, so the dataset is the same at any count. `check [--db PATH]` counts
the rows of an instance whose tables disagree with themselves (`SearchDB.drift`) and exits non-zero when any do. Every
subcommand resolves its instance through `commands/db.db_path`, which refuses a missing one with the command that
fills it.

Every refit command — `db import`, `db export`, `fit` and `eval prior` — logs a progress line about every 30 s while a
long phase runs (done of total, rate, elapsed time, time left), also while no pool finishes, and a timing summary at the
end: each phase's wall time and worker count, the pools per card, and the ten slowest pools by kernel, card, sizes and
the schedule rows they enumerated (`search/progress.py`). Each worker times its own pool and sends the seconds back
with the result. The export writes the summary to `timing.json` beside the manifest, the fit beside `metrics.json`,
and `eval prior --json` under `timing`; the manifest and the metrics carry no clock, so they stay the same bytes.

### `emmy fit`
Fit an offline-prior weights artifact and cross-validate it, GPU-free, over the golden groups of a dataset `emmy db
export` wrote — the directory the positional argument names — the same groups `eval prior` reads (`Dataset.load`; the
pipeline ARCHITECTURE's Part 8 owns the pool). The fit reads every feature the dataset holds; there is no feature view
to leave a computed feature out of. The artifact is one JSON file — the trees in CatBoost's own JSON model format —
and any written one can be pointed at with `EMMY_OFFLINE_FILE` and A/B'd against the shipped one.

The fit is a `QuerySoftMax` CatBoost ranker, one group per candidate pool with every golden matched into that pool as
a positive: `--iterations N` (trees; 400 by default, 3000 for the placement space — `fit/catboost.PLACEMENT_ITERATIONS`
records the cross-validation behind it; the model is the average of `fit/catboost.FITS` such fits, seeded from `--seed` up), `--depth D`, `--learning-rate η`, `--negatives K` (sampled negatives per pool per
round, drawn from the rows with no measurement, beside every labeled negative the pool holds — the full corpus is ~38 M rows, so training samples while the rank metric still
covers whole pools) and `--rounds R` (the first draws negatives uniformly, each further one mines hard negatives from
what the current model ranks near the golden — **default 1, so mining is off**: held out over the 2098-group dataset with the labeled negatives it moved top-1
from 1113 to 1081, and `fit/catboost.DEFAULT_ROUNDS` records the numbers and why that is the expected direction while
most negatives are unlabeled rather than known-bad). Fits are not byte-reproducible —
CatBoost's histogram build is threaded — so two fits are compared by their metrics files rather than by a checksum.

**A group is a candidate pool, not a golden.** A pool is one kernel on one card, in one precision regime, at one
set of sizes — every golden row measured on it pins a row of that ONE group, whatever name or file recorded it, and
the group's rank is the best of them. The fast-math rows of a kernel are another pool: the fast-math enumeration
offers an f16-accumulate atom the standard one never emits, so pinning row indices across the two would name rows
that do not exist. Two pools that featurize byte-identically are folded into one group after packing. The realized
merge count is therefore an output of the run — the header's `groups` block records the total, positives and merged,
and every `per_golden` row carries `positives`, so a group count that dropped against an earlier fit says why
instead of looking like lost data. A golden row whose signature matches no candidate of its pool is skipped and
counted per card as `unranked`; a kernel formed from no loop op (a piece carved from a twisted tree, which only its
parent's program reaches) is skipped the same way.

**Pools are SAMPLED during enumeration.** `--pool-sample N` (default 2000; `0` walks every row) draws that
many complete rows per pool by seeded random descents through the pool's lazy schedule tree, a child at random
at every branch, with every golden row reached by its own directed descent — because the corpus is millions of
rows and tens of gigabytes otherwise, and a walk that visits every leaf takes an hour over the hardware goldens
alone. The draw is a pure function of the tree and `(N, --seed)`, so a refit of the same corpus is byte-identical
and two goldens over one pool still retain identical rows and still merge into one group. Every recorded
config survives the draw wherever it sits in its pool, so a golden that misses its pool still means what it
always meant — a pin or dtype mismatch — rather than an unlucky draw. Reported ranks are RAW ranks within the
draw with the true pool size beside them (`per_golden` carries both `pool` and `sampled`), never scaled: a
sample's rank resolution floor is `pool / N`. The setting is recorded in the metrics header and the artifact
provenance, so two fits are only comparable when it matches. `catboost`'s `--negatives` is a SECOND uniform
draw from whatever pool it is handed, and a uniform draw from a uniform draw is a uniform draw from the
original — the two nest by construction, and the trainer warns when `--negatives` reaches the size of the
pools it is given and therefore selects nothing.
Shared: `--seed`, `--folds N` (default 5; `0` skips cross-validation) and `--out DIR`. `--out DIR` defaults
to `_tune/fits/<timestamp>/`. A run writes `metrics.json` — the per-run record two fits are diffed by:
`full_train` (per-golden dual ranks plus per-card **summaries**) and the `cv` block (holdout and train summaries,
per-card gap, per-fold detail); folds group by shape, so goldens sharing a candidate pool are held out together rather
than scored by a model trained on that pool. The per-card blocks are the same `Summary` `emmy eval prior` emits — same
four fields, built by the same `prior/report.rank_metrics` — so a fit's file and an eval report state the golden
screen identically rather than agreeing by coincidence; each summary's `axes` carry the `cv_split` (`full_train` /
`holdout` / `train`) beside the card, because one file holds all three. Goldens that never produced a candidate pool
sit BESIDE the summaries in `full_train.skipped`, keyed by card: they have no pool and no rank, so they are a fact
about the corpus rather than about a scored card, and keeping them out preserves the shared summary shape. The
full-train artifact is written at `WEIGHTS`, the second positional argument, in the shipped format:
`prior/weights/schedule.json` when a refit rewrites the shipped weights, any other path for a candidate to
A/B through `EMMY_OFFLINE_FILE` (the flow that replaced the retired `scripts/golden_knob_heuristics.py`). The header
names the dataset it read and the dataset's provenance — the DB, the golden files (by source digest) the pools were
read from: two fits are comparable only when they were computed over the same rows. `emmy/commands/fit.py` owns the
trainer wiring, the artifact assembly and the file writing; the pool builder is
`emmy/compiler/pipeline/search/ranking.py`, and the run harness and fold/metrics machinery are library code in
`emmy/compiler/pipeline/search/prior/fit/` (`run.py` / `cv.py`), documented there and in the pipeline ARCHITECTURE's
prior sections.

The command layer builds one `CatBoostTrainer` from these flags; it serves the full-train fit and every fold, since a
tree ensemble has no warm start through which a held-out golden could leak. The metrics header records its
hyperparameters; two fits are only comparable when those match.

The dataset's space selects the rest: a placement dataset writes `space` into the artifact,
which the loader checks against the fork it is asked at.

```bash
emmy db import --db _data/dataset.db --fresh emmy/compiler/pipeline/search/golden/records/*.json   # the rows
emmy db export --db _data/dataset.db _data/schedule --space schedule \
  --candidates emmy/compiler/pipeline/search/candidates/records          # the dataset the schedule fit reads
emmy db export --db _data/dataset.db _data/placement --space placement   # the dataset the placement fit reads
emmy fit _data/schedule emmy/compiler/pipeline/search/prior/weights/schedule.json     # the shipped weights, 5 shape folds
emmy fit _data/placement emmy/compiler/pipeline/search/prior/weights/placement.json
emmy fit _data/schedule _tune/fits/ab/offline.json --folds 0 --out _tune/fits/ab     # full-train only, a candidate to A/B
```

The greedy reproduction walk compiles one matmul pool per worker process (`EMMY_WORKERS`, one per core); each worker
draws its cold pools in-process. Over a placement dataset, the walk takes one placement pool per worker process the same
way. `emmy eval prior --rank-only --json PATH` writes the same golden rank report while
skipping that walk. `emmy eval prior DATASET --offline-file CURRENT --compare-to CANDIDATE --json PATH` scores both
weights over the same golden pools and writes their summaries and a comparison decision to one report. It requires a
5% lower median golden rank in at least one GPU/tier/pool-size group, no higher median in any group, and unchanged
coverage. `--min-rank-improvement` changes the threshold.

## Experiments

Experiments are self-contained parameter sweeps in `experiments/{model}/{name}/`. Each directory keeps the recipe and
one durable snapshot per exact GPU platform:

```
experiments/Qwen3-Coder-30B-A3B-Instruct-AWQ/optimal_mcr_rtx5090/
  recipe.yaml
  <YYYY-MM-DD_HH-MM-SS>/  # ignored local raw output
  results_rtx5090x1.tar.gz  # Git LFS archive of the platform's last run and row records
  RESULTS.md                # one interpretation across retained platforms
```

```bash
emmy bench experiments/Qwen3-Coder-30B-A3B-Instruct-AWQ/optimal_mcr_rtx5090
```

Use the repository `run-experiment` skill to select/customize the harness, execute Emmy, validate every row, replace
the platform's named raw-results archive containing its system-only records, update its section in the shared
`RESULTS.md`, and commit the complete platform snapshot without changing other platform results. The CLI and
experiment code do not interpret measurements; the skill performs the intelligent review and the CLI itself performs
no Git operation.

## Adding a New VM Provider

1. Create `provisioning/<provider>.py` with `create_instance()` -> `VMConnectionInfo | None` and `delete_instance()`. The function must raise `CapacityExhausted` on no-capacity errors and `TerminalProvisionError` on auth/malformed-request errors, and terminate any VM it created but couldn't bring to readiness before re-raising (see `emmy/provisioning/errors.py`).
2. Add CLI handlers in `commands/vm/<provider>.py` (the single-shot manual subcommand).
3. Register CLI in `commands/vm/__init__.py`.
4. Add entries to `hardware.py` `GPU_INSTANCE_TYPES` table. If the provider has zone-affinity, add `GPU_<provider>_ZONES` and teach `iter_candidates` in `provisioning/candidates.py` to fan out across them.
5. Add provider dispatch in `provisioning/cloud.py` (`_provision_candidate`) and `delete_cloud_vm()`.

## Native generation preparation and execution

`generate --export-native DIR` prepares a standalone dense Qwen3 artifact; `generate --native-pack DIR` invokes the
supervised Rust generation loop. These modes are mutually exclusive. The command layer owns argument parsing and
tokenizer I/O; model preparation and binary worker transport live in `serving/native`. Native execution accepts
`--temperature`, `--top-p`, and `--seed`; temperature zero is greedy, and nonzero `--top-k` is rejected.
`--prefill-size` selects the exported chunk width (default 16; one selects sequential prefill) and `--dtype` the
model dtype (default `auto`, the checkpoint's: BF16 when its config declares it, else FP16); both require preparation.
`--timeout` controls the native worker operation deadline, including the complete prefill/decode loop. Native
generation logs the pack's load time, the first token's time and the time per later token; `--json PATH` keeps the
prompt and generated token IDs, when each token came and the load time.
Native HTTP serving is opt-in through `serve --runner generate --native`; vLLM remains the default. Generation artifacts
from before the chunked prefill contract must be exported again.
