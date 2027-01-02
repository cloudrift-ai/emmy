<p align="center">
  <a href="https://pypi.org/project/emmy-ml/"><img src="https://img.shields.io/pypi/v/emmy-ml" alt="PyPI"></a>
  <a href="https://github.com/cloudrift-ai/emmy/actions/workflows/tests.yml"><img src="https://github.com/cloudrift-ai/emmy/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://discord.gg/cloudrift"><img src="https://img.shields.io/discord/1150997934113030174?label=Discord" alt="Discord"></a>
</p>

**Compile → Benchmark → Deploy.** Emmy compiles PyTorch models into CUDA kernels, benchmarks LLM inference, and
deploys models on local or cloud GPUs with vLLM and SGLang.

[Compile](#compile) · [Tune](#tune) · [Deploy](#deploy) · [Benchmark](#benchmark) · [Serve](#serve) · [Recipes](#recipes)

See Emmy in action: [Outperforming vLLM on Gemma4-12B](https://riftstack.ai/research/optimizing-gemma-4-12b-rtx).

## Install

Requires Python 3.12 or newer.

```bash
pip install emmy-ml
emmy --version
```

The package includes ready-to-use recipes. Remote deployment and benchmarking do not require a local GPU or CUDA
installation. For gated Hugging Face models, accept the model's license and set `HF_TOKEN`.

## Compile

Compile a PyTorch operation, compare its speed with PyTorch, or inspect the generated CUDA:

```bash
pip install "emmy-ml[compile]"

# Compile an operation
emmy compile -c "nn.RMSNorm(2048)(torch.randn(1,32,2048))"

# Benchmark against eager PyTorch and torch.compile
emmy run --bench -c "nn.Softmax(dim=-1)(torch.randn(1,28,2048,2048))"

# Inspect the generated PTX
emmy compile -c "nn.RMSNorm(2048)(torch.randn(1,32,2048))" --ir ptx
```

Running compiled kernels requires an NVIDIA GPU and the CUDA toolkit's PTX assembler (`ptxas`); source builds also
need Rust.
For GPUs older than Turing, use CUDA 12 and a PyTorch build that supports your GPU. Fast math is enabled by default;
set `EMMY_FAST_MATH=0` to disable it.
The optional CPU LLVM backend and C++ Loop reference runner are packaged separately via `pip install "emmy-ml[cpu]"`.
On Ubuntu 24.04 (Python 3.12), install `python3.12-dev` first (`sudo apt-get install -y python3.12-dev`) so
`cpycppyy` can build against `Python.h`.

You can also compile a custom module:

```bash
emmy compile -c "
class LN(nn.Module):
    def forward(self, x):
        m = x.mean(-1, keepdim=True)
        v = ((x - m) ** 2).mean(-1, keepdim=True)
        return (x - m) * torch.rsqrt(v + 1e-6)
LN()(torch.randn(64, 2048))"
```

For Python integration, use `torch.compile(model, backend="emmy", dynamic=False)` under `torch.no_grad()`.
Read the [compiler guide](emmy/compiler/ARCHITECTURE.md) or the
[compiler walkthrough](https://riftstack.ai/research/building-gpu-compiler-from-scratch-1) for more.

### Lowered kernel example

**Readable Schedule**: `emmy compile -c "nn.RMSNorm(2048)(torch.randn(1,32,2048))" --ir tile`
```
kernel k_b70c36714207  inputs: rms_norm_mean_count, rms_norm_eps, x, p_weight  outputs: rms_norm
    in0 = load rms_norm_mean_count[0]
    in1 = load rms_norm_eps[0]
    Tile(axes=(a0:256=THREAD, a1:32=BLOCK)):
        x_smem = Stage(x, origin=(0, a1, 0), slab=(a2:2048@2)) async
        p_weight_smem = Stage(p_weight, origin=(0), slab=(a3:2048@0)) async
        StridedLoop(a2 = a0; < 2048; += 256):  # reduce
            in2 = load x_smem[a2]
            v0 = multiply(in2, in2)
            acc0 <- add(acc0, v0)
        v1 = divide(acc0, in0)
        v2 = add(v1, in1)
        v3 = rsqrt(v2)
        StridedLoop(a3 = a0; < 2048; += 256):  # free
            in3 = load x_smem[a3]
            in4 = load p_weight_smem[a3]
            v4 = multiply(in3, v3)
            v5 = multiply(v4, in4)
            rms_norm[0, a1, a3] = v5
```

**Optimized kernel, as PTX**: `emmy compile -c "nn.RMSNorm(2048)(torch.randn(1,32,2048))" --ir ptx` (an excerpt;
each Kernel IR statement stands as a comment above its instructions)

```
.visible .entry k_b70c36714207(
	.param .u64 .ptr .align 16 k_b70c36714207_param_0,
	.param .u64 .ptr .align 16 k_b70c36714207_param_1,
	.param .u64 .ptr .align 16 k_b70c36714207_param_2
)
.maxntid 256, 1, 1
{
	...
	// Grid(axes=(a0 in 0..32, a1_co in 0..256), decode=(block_idx.x, thread_idx.x), block_threads=256):
	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %tid.x;
	// init f32 acc0 = 0
	mov.f32 %f0, 0f00000000;
	// f32 in0__u0 = load buf0[2048 * a0 + a1_co]
	mul.wide.s32 %rd3, %r0, 8192;
	add.s64 %rd4, %rd0, %rd3;
	mul.wide.s32 %rd5, %r1, 4;
	add.s64 %rd6, %rd4, %rd5;
	ld.global.nc.f32 %f1, [%rd6];
	// f32 v0__u0 = in0__u0 * in0__u0
	// f32 acc0 <- add(acc0, v0__u0) over a1_co
	fma.rn.ftz.f32 %f0, %f1, %f1, %f0;
	// f32 in0__u1 = load buf0[2048 * a0 + a1_co + 256]
	ld.global.nc.f32 %f2, [%rd6+1024];
	...
```

## Tune

Try 20 schedules for a single kernel on your GPU, with cold-cache measurements:

```bash
emmy run --bench --cold-cache --tune 20 -c "nn.Linear(4096,4096,bias=False)(torch.randn(1,4096))"
```

Successful measurements are saved so later compiles can reuse them when the kernel and measurement settings match.
A program of several kernels is tuned kernel by kernel, and so are the other ways the compiler could have cut it
into kernels, so the next compile picks both the kernels and their schedules from measurements.

### Fit the priors

The schedule prior ranks kernel schedules; the placement prior chooses how to split work into kernels. Both guide
compilation when no compatible measurement is available. You can refit them from the hardware goldens in a
[source checkout](#contributing), without a GPU. A recipe's golden is no training data until its rows are promoted
into the card's hardware golden.

```bash
# Load the hardware goldens into a separate database
emmy db import --db _data/dataset.db --fresh --repository

# Export a dataset for each prior
emmy db export --db _data/dataset.db _data/schedule --space schedule \
  --candidates emmy/compiler/pipeline/search/candidates/records
emmy db export --db _data/dataset.db _data/placement --space placement

# Refit the shipped weights
emmy fit _data/schedule emmy/compiler/pipeline/search/prior/weights/schedule.json
emmy fit _data/placement emmy/compiler/pipeline/search/prior/weights/placement.json

# Evaluate both priors
emmy eval prior _data/schedule
emmy eval prior _data/placement
```

Each command logs a progress line about every 30 seconds and a timing summary at the end, with the slowest pools; the
export and the fit also write that summary to `timing.json` beside their output.

Each prior is the average of four fits with fixed seeds, because one fit decides close choices on kernels nobody measured
partly by chance. Averaging makes those choices steadier; it does not replace a measurement.

To experiment without replacing the shipped weights, fit a separate candidate and compare it on the same dataset:

```bash
emmy fit _data/schedule _data/schedule-candidate.json --folds 0
emmy eval prior _data/schedule \
  --offline-file emmy/compiler/pipeline/search/prior/weights/schedule.json \
  --compare-to _data/schedule-candidate.json --json _data/schedule-comparison.json
```

Adjust `--iterations`, `--depth`, or `--learning-rate` to try different fits. `--folds 0` skips cross-validation;
omit it to use the default five folds. Each fit writes metrics under `_tune/fits/`, and the comparison command writes
a JSON report. See the [CLI reference](emmy/commands/ARCHITECTURE.md) for all tuning and fitting options.

### Keep what a tune measured

`emmy run --bench --tune N` writes every clean row it measures into the tune DB of the machine it ran on
(`~/.cache/emmy/autotune.db`, or the file `EMMY_TUNE_DB` names), where the next compile on that machine picks the
fastest. The rows travel with that file: after tuning on a rented card, copy it back before the VM goes. The best
schedule reaches the repository through a record into a golden (`--record-greedy`) and a few of the others through
the card's candidate file (below). A tune DB is also a source a dataset can name beside the goldens
(`emmy db import --db _data/dataset.db --repository autotune.db`), which gives `emmy eval prior --pools measured` its
pools.

### Candidate files

A hardware golden holds the best known schedule of each kernel. A candidate file, one per hardware golden under
`emmy/compiler/pipeline/search/candidates/records/`, holds a few other measured schedules of the same kernels: 3 where
the kernel's schedule space is small, up to 10 where it is large, the slow ones beside the near misses. `emmy
candidates build --db TUNE_DB` fills the files from the tune DB the card's tunes wrote and lists the groups still
under their target; `emmy bench .github/candidates-fill --filter golden=PATH` tunes those kernels on the golden's
card and returns the filled file. `emmy candidates check`, `restamp` and `realize --drop` keep the files current, as
the `emmy golden` commands keep a golden; the `refresh-candidates` skill is the flow around them. No compile reads a
candidate file; the schedule dataset export reads them (`--candidates`), and a candidate over 1.1× slower than its
group's golden trains the schedule prior as a negative.

## Deploy

Choose a recipe that matches your GPU. This Gemma recipe targets one RTX 5090:

```bash
emmy recipe list

# Local Docker Compose
emmy deploy local --recipe gemma-4-12B-it

# An existing server
emmy deploy ssh --recipe gemma-4-12B-it --ssh user@host

# Rent a cloud VM and deploy
emmy deploy cloud --recipe gemma-4-12B-it
```

A recipe name creates an editable copy in the current directory. You can also pass a recipe directory with
`--recipe path/to/recipe`. Deployment leaves the server running and prints its endpoint.

By default the endpoint answers anyone who can reach its port. Add `--serving-api-key KEY` (or set
`EMMY_SERVING_API_KEY`) to any deploy command for a protected deployment: requests must then send
`Authorization: Bearer KEY`. The [deploy reference](emmy/commands/ARCHITECTURE.md) says what each engine leaves
open.

Local deployment needs Docker Compose and NVIDIA container support. Cloud deployment needs provider credentials:
`CLOUDRIFT_API_KEY` for CloudRift, or an authenticated `gcloud` CLI for GCP.
See the [deployment reference](emmy/commands/ARCHITECTURE.md) for teardown, provider options, and multi-model plans.

## Benchmark

From a [source checkout](#contributing), run an experiment on cloud GPUs, your machine, or existing servers:

```bash
# Rent GPUs, run one experiment, and tear down
emmy bench experiments/gemma-4-12B/gsm8k_mtp_rtx5090

# Select RTX 5090 variants across Gemma experiments
emmy bench experiments/gemma-4-12B/* --filter "deploy.gpu=*5090*"

# Use this machine or an existing server
emmy bench experiments/gemma-4-12B/gsm8k_mtp_rtx5090 --local
emmy bench experiments/gemma-4-12B/gsm8k_mtp_rtx5090 --ssh user@host
```

Results and logs are saved in a timestamped directory beside the experiment recipe. Cloud VMs are removed after the
run; existing hosts are kept. Local benchmarks use SSH to localhost, so local SSH access must be configured.
Browse [experiments and results](experiments/) or read the [benchmark reference](emmy/commands/ARCHITECTURE.md).

## Serve

Serve an embedding model through vLLM with Emmy-compiled kernels:

```bash
pip install "emmy-ml[compile,serving]"
emmy serve Qwen/Qwen3-Embedding-0.6B
```

Then send a request from another terminal:

```bash
curl localhost:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-Embedding-0.6B","input":"Hello"}'
```

For a one-shot benchmark and a stock-vLLM comparison:

```bash
emmy serve Qwen/Qwen3-Embedding-0.6B --bench --random-input-len 32
emmy serve Qwen/Qwen3-Embedding-0.6B --bench --random-input-len 32 --stock
```

See the [serving guide](emmy/serving/ARCHITECTURE.md) for text generation and the
[native generation guide](emmy/serving/native/ARCHITECTURE.md) for the experimental Rust server.

## Recipes

A recipe sets the model, serving engine, GPU, and optional benchmark workload. Save this as `my-benchmark/recipe.yaml`
and run `emmy bench my-benchmark`:

```yaml
model:
  huggingface: "Qwen/Qwen3-0.6B"

engine:
  llm:
    tensor_parallel_size: 1
    context_length: 4096
    vllm:
      image: "vllm/vllm-openai:v0.23.0"

benchmark:
  num_prompts: 256
  random_input_len: 1024
  random_output_len: 128

# Cross-product: 2 GPUs × 2 concurrency settings = 4 variants
matrices:
  cross:
    deploy.gpu_count: 1
    deploy.gpu: ["NVIDIA GeForce RTX 5090", "NVIDIA H100 80GB"]
    zip:
      engine.llm.max_concurrent_requests: [32, 128]
      benchmark.max_concurrency: [32, 128]
```

Browse [serving recipes](recipes/) for existing configurations. The [recipe reference](emmy/recipe/ARCHITECTURE.md)
covers fields, parameter sweeps, LoRA adapters, and custom commands.

## Virtual Machine Management

```bash
# Rent a GPU server and save its lease for cleanup
emmy vm create gpu --gpu "NVIDIA GeForce RTX 5090" --gpu-count 1 --exact-gpu-count \
  --lease /tmp/emmy-vm.json --owner local-run --json

# Delete that server
emmy vm delete lease /tmp/emmy-vm.json --owner local-run
```

See the [VM reference](emmy/commands/ARCHITECTURE.md) for provider-specific commands and availability queries.

## Documentation

- [CLI reference](emmy/commands/ARCHITECTURE.md) — command options, tuning, refitting priors, and image publication
- [Compiler tutorials](docs/docs/tutorials/) — tracing, optimization, and measuring kernels
- [Glossary](GLOSSARY.md) — compiler and serving terminology

## Related Projects

These repositories provide the platform, serving runtimes, and deployment services that Emmy integrates with. The
CloudRift repositories are typically checked out beside Emmy, so use `../<repository-name>` for local code inspection
when that sibling exists, and verify the remote source when current compatibility matters. Some are internal and
require CloudRift organization access.

| Project | Relationship to Emmy |
| --- | --- |
| [CloudRift](https://github.com/cloudrift-ai/cloudrift) | GPU cloud platform and API/protocol implementation behind Emmy's CloudRift provisioning and deployments. |
| [1Cat-vLLM](https://github.com/cloudrift-ai/1Cat-vLLM) | Volta/SM70 vLLM fork and source for `docker/1cat-vllm-sm70`; consult it when stock vLLM lacks target-GPU support. |
| [Rift Provisioning](https://github.com/cloudrift-ai/rift-provisioning) | Ansible automation for CloudRift provider nodes and the CI and agent runner hosts used by Emmy workflows. |
| [Rift Relay](https://github.com/cloudrift-ai/rift-relay) | OpenAI-compatible inference proxy and model-offering service that consumes Emmy recipes and invokes Emmy deployments. |
| [vLLM](https://github.com/vllm-project/vllm) | Primary serving engine upstream and authoritative model-support, release, and image source. |
| [SGLang](https://github.com/sgl-project/sglang) | Alternative serving engine upstream and model-support source. |

## Project Structure

- [AGENTS.md](AGENTS.md) — shared coding-agent instructions; [CLAUDE.md](CLAUDE.md) imports the same guidance for
  Claude Code
- [.agents/skills/](.agents/skills/) — canonical repository skills; [.claude/skills/](.claude/skills/) exposes them
  through compatibility symlinks
- [prompts/](prompts/) — reusable agent prompts shared by repository skills and non-interactive workflows
- [.opencode/](.opencode/) — API-agent provider, permissions, and workflow profiles
- [.github/](.github/) — Pull-request checks, releases, cloud experiments, and model discovery/onboarding workflows
  (see [ARCHITECTURE.md](.github/ARCHITECTURE.md))
- [emmy/](emmy/) — Python package
  - [emmy.py](emmy/emmy.py) — CLI entrypoint
  - [logging_setup.py](emmy/logging_setup.py) — CLI logging configuration
  - [hardware.py](emmy/hardware.py) — GPU specs and instance type mapping
  - [detect.py](emmy/detect.py) — GPU detection via PCI sysfs (local and remote)
  - [redact.py](emmy/redact.py) — Secret redaction for logs and dumps
  - [commands/](emmy/commands/) — CLI layer (thin argparse handlers, see
    [ARCHITECTURE.md](emmy/commands/ARCHITECTURE.md))
    - [deploy/](emmy/commands/deploy/) — `deploy local`, `deploy ssh`, `deploy cloud` commands
    - [bench/](emmy/commands/bench/) — `bench` command
    - [vm/](emmy/commands/vm/) — `vm create/delete/audit` commands (GCP, CloudRift, owned leases)
    - [teardown.py](emmy/commands/teardown.py) — `teardown` command
    - [pull.py](emmy/commands/pull.py) — `pull` command (download HF model)
    - [trace.py](emmy/commands/trace.py) — `trace` command (PyTorch → Graph IR)
    - [compile.py](emmy/commands/compile.py) — `compile` command (decomposition → optimization → fusion → kernel/CUDA
      lowering)
    - [run.py](emmy/commands/run.py) — `run` command (compile + execute on CUDA backend, optional benchmarks)
    - [inspect_graph.py](emmy/commands/inspect_graph.py) — `inspect` command (graph summary)
  - [compiler/](emmy/compiler/) — PyTorch → Graph IR → CUDA compiler (see
    [ARCHITECTURE.md](emmy/compiler/ARCHITECTURE.md))
    - [graph.py](emmy/compiler/graph.py) — `Graph`, `Node`, `Tensor`, `Hints` container
    - [pretty.py](emmy/compiler/pretty.py) — graph dumps as Rust-shaped pseudocode (see
      [IR-PSEUDOCODE-TORCH.md](emmy/compiler/IR-PSEUDOCODE-TORCH.md))
    - [ir/](emmy/compiler/ir/) — per-dialect op definitions (torch / tensor / loop / kernel / cuda) (see
      [ARCHITECTURE.md](emmy/compiler/ir/ARCHITECTURE.md))
      - [schedule/](emmy/compiler/ir/schedule/) — schedule interfaces, reusable choices, and classic scheduling (see
        [ARCHITECTURE.md](emmy/compiler/ir/schedule/ARCHITECTURE.md); the classic schedule is compared with the best
        known hand-written kernels in [classic/ARCHITECTURE.md](emmy/compiler/ir/schedule/classic/ARCHITECTURE.md))
    - [trace/](emmy/compiler/trace/) — PyTorch/HuggingFace → Graph IR capture (see
      [ARCHITECTURE.md](emmy/compiler/trace/ARCHITECTURE.md))
    - [pipeline/](emmy/compiler/pipeline/) — rewrite engine + passes + dump hooks (see
      [ARCHITECTURE.md](emmy/compiler/pipeline/ARCHITECTURE.md))
    - [backend/](emmy/compiler/backend/) — numpy / loop / CUDA execution (see
      [ARCHITECTURE.md](emmy/compiler/backend/ARCHITECTURE.md))
      - [cuda/](emmy/compiler/backend/cuda/) — CUDA backend internals (see
        [ARCHITECTURE.md](emmy/compiler/backend/cuda/ARCHITECTURE.md))
  - [recipe/](emmy/recipe/) — Recipe loading, dataclass types, engine flag mapping (see
    [ARCHITECTURE.md](emmy/recipe/ARCHITECTURE.md))
  - [serving/](emmy/serving/) — vLLM out-of-tree embedding plugin (see [ARCHITECTURE.md](emmy/serving/ARCHITECTURE.md))
  - [deploy/](emmy/deploy/) — Compose generation, deploy orchestration
  - [provisioning/](emmy/provisioning/) — Cloud provisioning, SSH transport, VM lifecycle
  - [benchmark/](emmy/benchmark/) — Benchmark tracking, config, task enumeration, execution
    (see [ARCHITECTURE.md](emmy/benchmark/ARCHITECTURE.md))
  - [planner/](emmy/planner/) — Groups benchmark tasks into execution groups for VM allocation
- [recipes/](recipes/) — The recommended serving configuration and per-GPU model goldens, one directory per model —
  what `emmy deploy` runs (see [ARCHITECTURE.md](recipes/ARCHITECTURE.md); benchmark grids belong in `experiments/`)
- [docker/](docker/) — Custom image builds ([vllm-emmy](docker/vllm-emmy/) — vLLM + the emmy plugin;
  [vllm-emmy-serve](docker/vllm-emmy-serve/) — prebuilt per-model images: warmed cubins + baked model snapshot;
  [emmy-native](docker/emmy-native/) — a recipe's native lane: the native server and its prepared pack;
  [1cat-vllm-sm70](docker/1cat-vllm-sm70/) — source-pinned 1Cat-vLLM runtimes and request-time GPU caches for Volta)
- [experiments/](experiments/) — Benchmark parameter sweeps, self-contained recipe + committed results —
  what `emmy bench` runs (see [ARCHITECTURE.md](experiments/ARCHITECTURE.md))
- [kernels/](kernels/) — Standalone CUDA kernel sources
- [crates/emmy-runtime/](crates/emmy-runtime/) — The Rust runtime: the executor behind every launch, the standalone
  pack loader and cached generation (design, hosts, and qualification in
  [ARCHITECTURE.md](crates/emmy-runtime/ARCHITECTURE.md)); [crates/emmy-runtime-py/](crates/emmy-runtime-py/) is
  its in-process host, the `emmy.emmy_runtime` extension setuptools-rust builds into the package
- [crates/emmy-ir/](crates/emmy-ir/) — The compiler's statement and expression vocabulary in Rust: the statement types,
  bodies, their text, normalization, and the key that says two kernels are one (see
  [ARCHITECTURE.md](crates/emmy-ir/ARCHITECTURE.md)); [crates/emmy-ir-py/](crates/emmy-ir-py/) is the `emmy.emmy_ir`
  extension the `ir/stmt`, `ir/expression` and `ir/pure` modules export from
- [crates/emmy-pure/](crates/emmy-pure/) — The pure terms in Rust: the `Lambda` every IR level binds with, the Tile IR
  `Fold` term and its twist recipe, the tree normalization and the lowering to Loop IR (see
  [ARCHITECTURE.md](crates/emmy-pure/ARCHITECTURE.md))
- [crates/emmy-ptx/](crates/emmy-ptx/) — The compiler from Kernel IR to PTX: an instruction list, its builder, printer
  and verifier, and the rule of each statement type; a second printer writes the list as LLVM IR for an AMD card (see
  [ARCHITECTURE.md](crates/emmy-ptx/ARCHITECTURE.md))
- [crates/emmy-server/](crates/emmy-server/) — Native HTTP adapter: text and image processing
  (see [ARCHITECTURE.md](crates/emmy-server/ARCHITECTURE.md))
- [proofs/](proofs/) — The Lean proof that one computation has one normal form, for the kernels of a small opset (see
  [ARCHITECTURE.md](proofs/ARCHITECTURE.md))
- [docs/](docs/) — Docusaurus user-docs site (getting started, benchmarking, custom configurations, deployment)
- [tests/](tests/) — pytest tests (see [ARCHITECTURE.md](tests/ARCHITECTURE.md))
  - [compiler/passes/](tests/compiler/passes/) — compiler pass tests (see
    [ARCHITECTURE.md](tests/compiler/passes/ARCHITECTURE.md))
  - [compiler/realization/](tests/compiler/realization/) — the realization corpus: checked-in reproducers of pinned
    schedules, replayed as data (see [ARCHITECTURE.md](tests/compiler/realization/ARCHITECTURE.md))
  - [perf/](tests/perf/) — GPU perf comparison vs PyTorch (see [ARCHITECTURE.md](tests/perf/ARCHITECTURE.md))
- [scripts/](scripts/) — Analysis and visualization scripts
- [utils/](utils/) — Standalone utility scripts
- [config.yaml](config.yaml) — Benchmark configuration
- [Makefile](Makefile) — Build automation
- [pyproject.toml](pyproject.toml) — Package metadata and tool config

## Contributing

Source setup requires Python 3.12+ and a Rust toolchain. `make setup` builds the Rust extensions into the
package and runs again on its own after a Rust or `pyproject.toml` change:

```bash
git clone https://github.com/cloudrift-ai/emmy.git
cd emmy
make setup
```

Follow [STYLE.md](STYLE.md) and the [contribution instructions](AGENTS.md) for development, testing, and PRs.
Release procedures live in the [workflow documentation](.github/ARCHITECTURE.md).

## License

Licensed under the [Apache License 2.0](LICENSE).
