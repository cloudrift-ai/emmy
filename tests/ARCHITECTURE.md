# Test Architecture

## Overview

All tests use **pytest** with **pytest-asyncio** (`asyncio_mode = "auto"` in `pyproject.toml`) and live in the `tests/` directory, organized into subdirectories that mirror the `emmy/` source tree. Tests are designed to run without GPU hardware, Docker, or network access — every external interaction is avoided via dry-run mode or by testing pure functions directly.

## Directory Structure

`tests/` mirrors the `emmy/` source tree: a test directory exists because a source package does, and a test
module is named for the source module it covers. To find the tests for `emmy/<a>/<b>.py`, look in
`tests/<a>/test_<b>.py`. Five files sit at the root: `conftest.py` — shared fixtures plus the CUDA xdist routing
hook (see **Running**) — `test_emmy.py`, which mirrors `emmy/emmy.py`, the CLI entrypoint that belongs to no package,
`test_logging_setup.py`, which covers the process-wide CLI and serving-plugin logging boundary, and `stale_goldens.py`
with `test_stale_goldens.py`, the list of tests that wait for the stored goldens and the check of its names.

Mirroring is the rule, not a coincidence — when a source package grows subpackages, the test directory follows.
`tests/compiler/pipeline/search/` is the worked example: its `data/`, `policy/`, and `prior/` subdirectories exist
because `emmy/compiler/pipeline/search/` has them, so a test for `policy/greedy.py` lives in `policy/`, one for
`prior/offline.py` in `prior/`, and only tests of the package's own top-level modules (`db.py`, `features.py`,
`slice.py`, …) stay flat. Tests that span several modules of a package — a cross-cutting property like
deploy-pick order invariance, or a process-wide cache over two subsystems — sit at the level that owns all of
them, not inside one arbitrary child.

Ten directories break the `emmy/` mirror deliberately, because their organizing axis is the *kind* of test or their
source lives outside the package:

| Directory | Axis |
|---|---|
| `compiler/e2e/` | end-to-end coverage matrices — the whole pipeline per regime (matmul / reduce / attention / fused), not per pass |
| `compiler/realization/` | checked-in reproducers of pinned schedules, replayed as data (see its `ARCHITECTURE.md`) |
| `compiler/forms/` | the normalization of a Loop IR body, its key and kernel fusion, held as data: the computations that were decided, the bodies that must settle, the kernels held to their values, the kernels that are one, the Kernel IR bodies and the expressions the crate simplifies, and the gates over stored programs (see its `ARCHITECTURE.md`) |
| `compiler/numbering/` | which values of one body are one value, replayed on the key as data by a crate test (see its `ARCHITECTURE.md`) |
| `compiler/cli/` | `emmy <command>` as a subprocess, via the `run_cli` fixture |
| `compiler/fixtures/` | checked-in traces and model configs, not tests |
| `perf/` | GPU perf comparison vs PyTorch, gated by the `perf` marker (see `tests/perf/ARCHITECTURE.md`) |
| `github/` | unit tests for repository automation helpers under `.github/scripts/` and `.github/workflows/scripts/` |
| `scripts/` | tests for executable helpers under the repository's `scripts/` directory |
| `architecture/` | repository-wide dependency and layering invariants |

The GitHub automation tests also pin workflow-level safety contracts that cannot be expressed inside a helper, such
as loading onboarding control code from the exact workflow commit while editing the rolling branch, and the nightly
jobs committing to `main` only from a run on `main`. Discovery tests check that the nightly task carries each
recipe's `DISCOVERY.md`, that the agent can create or edit only those notes, and that unchanged notes need not be
rewritten. One more guards the tracked pull-request template: outside its instruction comments it holds only the
heading and the rule.

Three small organizing directories are also intentional:

| Directory | Purpose |
|---|---|
| `benchmark/models/` | named-model configuration contracts spanning recipes, experiments, and runtime images |
| `serving/generation/` | the generation runner, loop, capture, and vLLM generation adapter as one serving workflow |
| `support/` | suite-wide data shared across source-subsystem boundaries; never tests or pytest hooks |

Do not add a directory merely to shorten a file listing. These directories exist because their tests share one workflow
or span several source trees. `compiler/passes/` and `perf/` carry their own `ARCHITECTURE.md`; read those before adding
to them.

`serving/` compiles under its **own golden**, not a cold search. These tests ask whether the runner stitches,
dispatches and allocates correctly — vLLM integration and materialization — and cold deploy is the prior's contract,
tested elsewhere. So `serving/helpers.py` spells every shape the lane compiles in one place (`RUNNERS` for the runner
builds, `WRAPPERS` for the attention-split carves), `serving/regen.py` writes the golden covering exactly those, and the
`built` / `build_runner` fixtures build inside `helpers.evidence_scope()`. Two properties follow, and both are the
point: a replay costs a rebind instead of ~1M `schedule()` calls per model, and the compile no longer depends on the
machine-local tune DB a cold pick resolves through. Strict evidence keeps the golden honest — a fork no
row decides raises `EvidenceError` naming the kernel, so a stale or partial golden fails loudly instead of quietly
restoring the search. Regenerate with `python -m tests.serving.regen` when a shape changes or a new one joins a table.
The plugin's Gated DeltaNet engine tests serve a float16 hybrid that `RUNNERS` holds at their widths, so their engines
compile from the golden strictly too. On those shapes the compiler's own pick is not used: it keeps a kernel of one
thread block that computes the steps of a chain again for every value that reads them, more work than a card finishes.
The regen takes the full-projection cut on each of their kernels instead (`helpers.whole_cut`), and the golden's
routing rows record it. Those shapes make the regen slow (hours of compiles at one worker), so its two halves
also run apart: `--capture PATH` needs the card, `--complete PATH` runs GPU-free. Native generation's tiny GDN tests
compile the same GDN programs, so they take the lane's golden as evidence beside the prior
(`evidence_scope(strict=False)`).
These unmeasured scalar schedules are scoped to the live card. Missing or stale schedules still fail strict evidence;
they must be refreshed when compiler changes alter the traced kernels.

One serving test reads no golden: a small model of each served family, built in code from its config, traces its
serving twins at f16 and bf16 and lowers them to Loop IR (`serving/test_small_models_lower.py`). The stored programs
were traced when they were recorded, so a fault in the trace shows only in a fresh trace, and this is the one that
`make test` takes.

## Test Layers

The standalone Rust runtime keeps unit tests beside its modules. `make test-native` builds the worker and runs the
Python parity and process-recovery tests against it; GPU cases skip when CUDA or the worker binary is unavailable.
Native HTTP tests also verify checkpoint text parity, seeded streaming, stops, overload, cancellation recovery,
and shutdown against a prepared artifact. Cargo tests cover transport semantics without GPU dependencies.
Native generation and exact host/device parity fixtures pin serial reductions, excluding atomic accumulation whose
addition order can vary. Native tests exercise cached tiny-Qwen3 logits, full and partial prefill chunks, EOS,
seeded request reset, and exact-once
graph replay, independent rotary rounding, and attention/cache boundaries, including near-tied scores checked against
float64 attention. Local checkpoint qualification compares FP16
and FP32 references using the same rounded weights; it is opt-in. The normal suite still exercises export, protocol, and
command validation. Sampling tests compare GPU frequencies with an independently sorted NumPy nucleus distribution,
including tied/extreme FP32 logits, distinct scores within one FP16 bin, invalid values, and captured replay.
A CPU reference test checks transposed FP16 matrix multiplication with a precision-preserving FP32 output. Long
checkpoint cases check a short request after a full cache. Pull-request CI also runs locked Cargo tests, Rustfmt, and
Clippy without a GPU.

The suite runs in four layers, distinguished by what they touch rather than by where they live:

- **Unit** — pure functions and dataclasses with synthetic inputs. No I/O. Compiler IR units also pin construction
  idempotence and output-specification round trips, including sibling output sweeps. The bulk of the suite.
- **CLI dry-run** — the full argument-parsing → config-loading → orchestration path invoked as a subprocess with
  `--dry-run`, stopping just before any real side effect (SSH, Docker, file writes). Covers `deploy ssh/local/cloud`,
  `bench`, `teardown`, and `vm create/delete/audit`. These use real recipes from `recipes/` so config drift fails a
  test.
- **GPU** — guarded by `requires_cuda` / `requires_sm90` / `importorskip` so they skip cleanly off-GPU, and routed
  onto a serial worker chain by the root conftest (see **Running**).
- **End-to-end** — a traced model or snippet through the whole compiler, compared against PyTorch eager or numpy.

A test belongs to the lowest layer that can prove the property. Reach for a subprocess or a GPU only when the
behavior genuinely lives there — each costs roughly an order of magnitude more wall time than the layer below it.

## Fixtures and Helpers

| Fixture | Scope | Purpose |
|---------|-------|---------|
| `project_root` | session | Absolute path to repo root |
| `recipes_dir` | session | Absolute path to `recipes/` |
| `run_cli` | session | Callable that invokes `python -m emmy.emmy` as a subprocess |
| `make_bench_config` | function | Factory that writes a temp `config.yaml` for bench tests (benchmark section only) |
| `tmp_recipe_dir` | function | Temp directory with a sample `recipe.yaml` for unit tests |
| `sample_config` | function | Single-instance vLLM config dict for compose tests |
| `sample_config_sglang` | function | Single-instance SGLang config dict for compose tests |
| `sample_config_multi` | function | Multi-instance config dict for compose tests |

`conftest.py` files expose only pytest-discovered fixtures and hooks; private hook implementation stays beside its hook.
Reusable callables live in an explicit helper module at the nearest directory shared by their callers: compiler-wide
helpers and CUDA markers in `tests/compiler/helpers.py`, the hand-spelled tile-term builders (`slab`, `projection`,
`reduction`, `contraction` — the vocabulary the total lift forms, for fixtures the lift cannot yet form from Loop IR)
in `tests/compiler/terms.py`, search-only node builders in `tests/compiler/pipeline/search/helpers.py`, and the
cross-subsystem synthetic checkpoint builder in `tests/support/checkpoints.py`. Test modules import those dependencies
directly; they never import from another test module or from `conftest.py`. A test module never re-declares a builder
the shared module already provides.

## Conventions

- **A check of a kernel's structure reads its Kernel IR, not its code.** Which statements a kernel holds, how many,
  in what order, with which fields (a product's shape, a load's clamp, a copy's swizzle, a slab's size, a loop's
  bounds) is asserted on the statements the code was generated from: `compile_with_kernels` in
  `tests/compiler/helpers.py` runs the compile a test would run and returns, beside the compiled graph, each kernel's
  `KernelOp` as the last lowering pass read it (`recording_kernels` does the same for a compile the test does not run
  itself), and `statements` lists a kernel's statements by type. A launch fact (a runtime argument, the argument
  order, a TMA descriptor) is read off the `CudaOp`. Only a check of which instructions the code holds (a vector
  access, a rounding, a page table's read) reads the kernel's PTX; how one statement compiles is the PTX
  compiler's own test (`crates/emmy-ptx/tests`, `tests/compiler/ptx`).
- **Prefer combinatorial coverage matrices over per-capability test files.** The compiler e2e suite covers each
  regime with one parameterized matrix (`test_matmul_coverage.py`'s tile × stage × reduce × static/dynamic grid,
  `test_reduce_coverage.py`, `test_attention_coverage.py`, `test_fused_edge.py`'s producer × tier product) rather
  than a file per capability. When a legacy one-off test's behavior is subsumed by such a matrix (or by the matmul
  coverage matrix specifically), DELETE the one-off — do not maintain both. A new capability extends the nearest
  matrix with a parameter/case before it earns its own file.
- **Keep model/card qualification out of the default suite.** `make test` does not retrace and compile a complete
  serving-twin matrix for a named checkpoint and GPU. The serving-image release workflow owns exact
  model/revision/card qualification. Retain a small model fixture only when it proves reusable behavior that a
  synthetic input cannot.
- **Do not load checked-in golden files in the default suite — except to hold them to the fresh lowering, and except
  the realization corpus.** Unit tests use synthetic documents and working files, and the nightly `onboard-model`
  workflow owns exact-GPU replay for `recipes/*/golden/*.json`. `tests/compiler/realization/cases/` differs on both
  counts that motivated the rule: its files are hand-minimized reproducers or a small capability baseline from a
  model-agnostic hardware golden, and they carry no measurement claim, so nothing about them is card-specific. They
  also target a **declared** capability rather than the live card — `Context.from_target(compute_cap)` — so the
  lowering stage is machine-independent and an sm_70 lockout is exercised on a box that has no sm_70. Only the build
  and accuracy stages consult the live card, and they gate on `device_compute_capability() == compute_cap`, beside
  `requires_sm90` in spirit but keyed on equality rather than a floor. The restamp check is machine-independent the
  same way: every repository golden is held to the fresh lowering of its programs, GPU-free, so a
  stale golden is detectable on any machine; re-recording a row is what needs the card.
- **Keep one subprocess smoke per report path.** Filtering, join, and presentation variants use small synthetic
  records at the owning unit layer instead of launching the CLI repeatedly over the full repository corpus.
- **Async tests** — tests for async functions are plain `async def` (no decorator needed; `asyncio_mode = "auto"` handles it). Mock async callables with `AsyncMock`.
- **No mocking** — dry-run mode is the primary strategy for testing command orchestration without side effects.
- **Real recipes** — CLI dry-run tests use recipes from the `recipes/` directory to catch config drift.
- **Recipe lifecycle** — named-model deployment assertions skip when their recipe is disabled; maintained and
  best-effort recipes keep the full serving contract coverage, while obsolete recipes remain covered by lifecycle
  validation. Catalog and command tests cover the versioned JSON inventory, effective deployment metadata,
  query-filtered inventory, the minimal installation-selected CLI, editable-versus-wheel catalog selection, recipe-name
  materialization, and validated shell creation. Repository-automation tests validate required lifecycle rationales
  and heat scores, the unbounded set of onboarding shells, each shell's one-to-three-entry deployment matrix, and the
  bounded read-only source-agent configuration, the research-only edit boundary, a changed research note even when no
  recipe changes, and preservation of Emmy blocker tags. Onboarding-artifact tests check the blocker tag against the
  agent's summary. Notification tests cover modified-model lifecycle groups with heat and
  validated deployment/performance summaries. Query tests cover constrained expression parsing, implicit deployment
  expansion, external candidates, heat ordering, lifecycle ordering, and the versioned row result.
  Discovery-filter tests pin deterministic recipe batching, exact score coverage, mechanically preserved onboarding
  shells, filtering of repeated existing candidates, derived best-effort decisions, and the bounded tool-free scoring
  subagent. Qualification-manifest tests also pin the requested operation mode, exact model ID, target, preserved
  lifecycle tag
  and heat, compact notification evidence, current-platform records inside the named archive, bounded compatibility
  fixes, regression notices, and isolation from other platform results before artifacts may be staged.
- **Temp recipes** — unit tests and multi-instance edge cases create throwaway recipes via `tmp_path`.
- **Plain functions** — no test classes; tests are grouped by file and separated with comment headers.
- **Assertions on stdout** — dry-run tests verify that the correct commands and messages appear in the expected order.
- **Mirror source layout, subpackages included** — test directories match `emmy/` subdirectories (e.g.
  `tests/deploy/` ↔ `emmy/deploy/`), and that holds all the way down: when a source package gains a subpackage,
  its tests move into a matching test subpackage rather than staying flat beside their new siblings. One test
  module per source module; a file covering several modules of a package sits at the level that owns them all.
  The exceptions are the kind- and workflow-organized directories listed under **Directory Structure**.
- **One file per subject, not per bug.** A behavior discovered later belongs in the file that already owns its
  subject, as a new section with a comment header — not in a new file named after the incident. Several small
  files re-declaring the same fixtures is the signal to merge them; a file whose sections share no scaffolding
  and no subject is the signal to leave them apart.
- **Known failures are marked inline** with `@pytest.mark.xfail`, carrying a reason that says what was
  removed or broken and when it should come back. For a deliberate whole-subsystem removal whose casualties span
  dozens of files, prefer one registry module of exact node ids applied as a **strict** xfail from the root
  `conftest.py` — exact ids, never path globs, so each id is an acceptance obligation and the list shrinking to
  empty is the completion gate. Arbitrary assertion failures stay visible, and strict XPASS closes recovered
  obligations.
- **Card-conditional expectations stay inline**, non-strict, at their own test — a flaky or SKU-specific failure
  needs a reason that names the condition.

## Running

Cold-cache coverage lives with backend program tests, CLI recording tests and the search DB/pin tests. CPU tests
check both directions of regime isolation, export retention, worker propagation and eviction ordering.
The CUDA program tests compare hot timing against a single replay after eviction: one streams float buffers smaller
than L2, and its kernel processes every allocated element; the other runs 32 KB of straight-line code, which a
repeated launch finds in the instruction cache.

While developing, run only the tests that cover the change, under a two-minute budget. The whole suite takes many
minutes and belongs to the finalization stage of a PR — see the Contribution Instructions in `AGENTS.md`.

```bash
pytest tests/deploy/test_recipe.py -v   # single file — the development lane
pytest tests/deploy/ -k recipe -v      # a few tests — the development lane
pytest tests/ -v                       # all tests, finalization only (skips the off-lane `perf`, `sweep`, `goldens` tests)
pytest tests/perf/ -m perf -v          # GPU perf suite (see tests/perf/ARCHITECTURE.md)
pytest tests/ -m goldens -n auto       # every golden but the RTX 5090's, which the nightly refresh holds
pytest tests/compiler/ptx/ -m sweep    # each math function over every f32 input, half a minute a function
```

Under `make test` (`-n auto --dist=loadgroup`) the root `conftest.py` routes every CUDA-touching test onto two
serial chains via dynamic `xdist_group` markers — `cuda` for in-process device work (one shared context, keeps
the attention-chain accuracy thresholds deterministic) and `cuda-cli` for `run_cli` subprocess tests (each owns a
fresh CUDA context; bounding their concurrency prevents GPU OOM from ~30 simultaneous subprocesses). CUDA items
are detected via the `requires_cuda` skipif reason, a `[cuda...]` callspec id, or an explicit
`xdist_group("cuda")` pytestmark (the `tests/serving/**/*_gpu.py` convention). The hook is
`tryfirst` because xdist's worker-side hook bakes group names into nodeids before plain conftest hooks run —
without it the markers land too late and CUDA tests silently scatter across workers.

xdist hands each worker one unit at a time, a group or a test without one, and a worker that runs low asks for the
next. It orders its queue by unit size, so the groups go out first. On a worker the hook puts the tests without a
group longest first, by recorded cost, so a long test does not start last and run alone at the end. It adds no group:
pytest-xdist joins every group name on a test into one, so a second group would move a test out of the group its
module gave it. `test_durations.py` checks on every `make test` worker that the order took effect.

The prior reproduction gate runs under the `goldens` marker, off the PR lane: on the CI run of 2026-12-08 its RTX 5090
nodes alone were 164 of the test phase's 284 CPU-minutes, and its longest chain set the phase's 43 minutes. `make
test` holds its proxy instead, four nodes of about a minute on a dev box. Off the `goldens` lane the gate's module
counts no pools at collection, where the count took a minute and a half of every worker. In the same lane
`test_untuned_work.py` compiles three Gated DeltaNet programs and the plain blocks of two small models by the placement
prior alone and bounds the work of the kernels it leaves: where no hardware golden records a kernel, the gate would not see
a fit that leaves it endless.

The groups do more than route CUDA work: the prior reproduction gate's groups bound how many workers build a
hardware golden's pools, minutes each on a CI runner. pytest-xdist carries a
group to its scheduler as a suffix of the test's node id (`...::test_name@group`), through a field of pytest's that is
not public. pytest 9.2.0 dropped the field, so under pytest-xdist 3.8.0 every test was routed alone and nothing said
so; the `test` extra caps pytest below 9.2 for that reason. `tests/test_xdist_groups.py` fails on a pair of the two
that loses a test's group, and is the check to run before lifting the cap.

Collection runs in every worker, and a worker runs a small share of the nodes. A module that parametrizes over the
repository goldens therefore keeps nothing from the count: it reads a file with `GoldenFile.load`, not through the
process-wide `document_of`, and the prior reproduction gate counts a golden's pools on forked processes that take the
pools with them. Kept, they were 2.7 GB a worker before the first test ran, which put eight workers at a CI runner's
limit; a worker now holds 0.5 GB after collection and loads a golden when one of its own nodes reads it.

A worker also keeps nothing from one test to the next that the next test does not need, because it never gives back
the heap it once used: what a cache freed at the end of the run is still the worker's. The gate builds a golden's
pools on a forked process that sends back only the pools (40 MB for the RTX 5090's placement pools, where the build
left 1 GB in the process that ran it). And the root `conftest.py` empties the compiler's process-wide memos after
every test (`ranking.forget_kernels`, which an export worker calls after each pool too): the body memos
(`emmy_ir.clear_memos`, which also drops the statement wrappers only they kept alive), the pieces a cut lifted and the
featurizer's schedule geometry. A test meets its own bodies again, the next test seldom does. Kept, they filled to
their bounds in every worker of a CI run. It then asks glibc to give the freed heap back (`malloc_trim`, 2 ms), which
glibc does only when asked. Restamping thirty programs of a golden takes the same time either way, and ends at 0.35 GB
with both after each and 0.8 GB with neither.

Routing every CUDA test onto one chain is what makes a faulting kernel expensive: an illegal or misaligned access
leaves the context in a STICKY error state that no in-process caller can clear, so every later CUDA call in that
worker returns the same status. One fault therefore takes the whole chain down, and the reports name the innocent
tests that followed rather than the one that faulted — the run that motivated the guard showed 1 failure and 51
errors. A fault does not even have to fail anything: an `xfail(strict=False)` swallows it and the context stays
poisoned regardless. So the root `conftest.py` probes the context after every test (the `deviceSynchronize` probe the
bench worker already relies on in `_bench_worker._context_dirty`) and stops the process at the NEXT test's setup —
deferred deliberately, because dying mid-test leaves the controller re-queueing the poisoning test onto a fresh worker
and poisoning that one too. Under xdist the controller respawns the worker on a clean context and reschedules only
what it had not reached, so the run still finishes and reports exactly one failure, named.

Those costs come from `tests/durations_cpu.json` — a checked-in nodeid → seconds map — with the box's own pytest
cache overlaid on top. The file exists because CI starts every job with an empty cache. It records only tests without
a group, at or above 5 s; anything unlisted keeps its collection order after them. The **Nightly refresh** workflow
runs `make test-durations` on the CPU runner, which measures on the machine the order is for, replaces the file's rows
with that run's timings, and commits a change directly to `main`. The refresh uses all available cores with xdist
loadgroup. Point it at the whole suite, never a subset.

A recorded CPU timing holds through any measurement within 50% of its value, even one under 5 s, so a test near the
floor does not flip in and out of the file night after night. Outside that band the measurement replaces it, and a
row enters only at 5 s or more. Rows for tests no longer measured are removed.

Keep the JSON entries alphabetized by full node ID, one entry per line. `make format` restores this order without
changing timings; `make lint` checks it. The duration writer uses the same format.

Missing baseline rows do not fail the suite; the nightly run updates CPU rows.

The `perf` marker gates **suite-wide**, not just `tests/perf/`: the root `tests/conftest.py` hook skips every
perf-marked item unless `-m perf` was passed, and since the root conftest loads for any `tests/` collection the gate
also covers subset runs like `pytest tests/serving/`. Reserve `perf` for two things — the
perf-comparison tests `make bench-kernels` runs, and tests that genuinely cannot ride the parallel suite (today the
two in-process vLLM engine tests, `test_vllm_plugin_gpu.py` / `generation/test_vllm_plugin_gen_gpu.py`: the engine demands a
large fraction of the card FREE at startup, plus checkpoint downloads and minutes of whole-model compile — since
`make bench-kernels` only runs `tests/perf/`, these two run nowhere by default; exercise them explicitly with
`pytest tests/serving/ -m perf` on a machine with the card mostly free). A perf
mark on anything else silently drops it from `make test` even on GPU machines (this hid the serving runner's GPU
correctness pins for a while). GPU correctness tests guard themselves with `requires_cuda` / `importorskip` instead.

The `sweep` marker is gated the same way. It holds the tests that put every f32 bit pattern through a math function
of the PTX compiler on the card (`tests/compiler/ptx/test_math.py`; the default suite samples the same functions), and
those that bind every offered schedule of a tile over a store's sweep in 16-bit operands
(`tests/compiler/passes/test_sweep_tile.py`, minutes each, no card). No CI lane runs them: run them by hand for a change
to that tile. A run asks for a marker only where its `-m` expression takes tests because of it, so `-m "not goldens"`
asks for none (`tests/off_lane.py`).

A lane whose torch has no CUDA hides the device from the compiler as well (`tests/conftest.py` empties
`CUDA_VISIBLE_DEVICES`). The CI runners carry a GTX 1080 Ti that CPU-only torch cannot use, yet the runtime reached
it through the driver and the prior featured its SM count, so an unpinned pick there diverged from every other host.
Hidden, the lane features the default card everywhere.

For the same reason every session runs on its own tune DB: on import the root `conftest.py` points `EMMY_TUNE_DB` at
a fresh file, removed at exit, unless the caller already names one. The default `~/.cache/emmy/autotune.db` is
machine-local evidence a CLI compile picks from, and the CI runners keep their home directory between jobs. Set on
import, the one file reaches every xdist worker and subprocess; a test that needs a DB of its own still sets one.

`tests/compiler/pipeline/search/test_golden.py` holds every repository golden — the hardware goldens and each
maintained recipe's model golden — to the fresh lowering of its own traced programs: a restamp
(`golden.restamp`, the rewrite `emmy golden restamp` writes) must leave the file unchanged, one node per traced
program so the work scatters over the workers and a failure names the kernels, decisions and rows the compiler now
disagrees with. A golden the compiler re-keys is red until `emmy golden restamp` rewrites the file, which needs no
card (the `refresh-golden` skill is the flow; rows of a re-keyed kernel keep their schedule and lose their microseconds
until a record run on the card measures them again).
Never re-record a row to make a red node green: a re-keyed kernel is a change in the lowering, and re-recording
enshrines it. The realization corpus's staleness test is the same restamp (see
`tests/compiler/realization/ARCHITECTURE.md`). Every test that reads the repository goldens one node per file or
program marks its node through `golden_lane`: the RTX 5090's goldens stay on the default lane, every other card's
carry the off-lane `goldens` marker and run in the nightly refresh, since all six full hardware goldens together
outlast the PR job.

The one list of expected failures is `tests/stale_goldens.py`, for a stack of PRs that re-keys kernels and restamps
once, in its last PR. `FUNCTIONS` names whole test functions, each with what it holds a stored golden or candidate file
to: the fresh lowering, its one final form, its import, the pieces its cuts mint, or the priors. The root `conftest.py`
marks every node of one an expected failure that does not run: a strict one that ran would fail wherever no PR has
re-keyed the file yet, and these tests are most of the suite's time. `tests/test_stale_goldens.py` fails on a name that
matches no collected test. Only a test that reads a stored file belongs there, and a part of one that does not depend on
the compiler is split off and stays live. A live test that reads a stored file names a kernel by its place or its row,
never by its `k_` name, which moves with the text of the kernel's body while the file stays as it is.

The form gates (`tests/compiler/forms/test_normal_form_is_final.py`) need no stored kernel, so a stale file does not
silence them. They lower each distinct traced program of the repository goldens and hold every Loop IR kernel to a final
form: read back from its text, and written out and formed again, it is itself, each with every memo emptied first
(`helpers.afresh`), since a memo would answer. The default lane holds the RTX 5090's programs to it, the `goldens` lane
every program, and there five hash seeds must give the same text too. One more test on that lane holds a program at two
sizes to the same form with only its numbers moved: a symbolic program bound twice, or one layer the goldens hold traced
at two widths a power of two apart (at another ratio a divisor may have an exact reciprocal at one size alone).

Beside them, `test_settles.py` replays the bodies under `settles/`: valid kernels normalization was seen to refuse,
crash on or leave not final, whose form nobody has decided, so they are no case of the forms set. Each is a few lines of
prose (what the kernel is, what goes wrong, the generator seed, who is expected to act) and one body, and its node holds
what normalization owes any valid body: it is formed without an error, formed again it is itself, and run on the host it
stores what the body as written stores, on inputs drawn twice: once finite, once with some cells infinite, which are
compared exactly. A case walks each loop inside its extent and reads its buffers at no place below 0, since the host
runner reads memory as it is given. Its marks follow the forms set's rule: `xfail: <reason>` is strict, never added to
make a red node green, and taken off in the PR that makes the node pass.

A golden file and a corpus case store inputs only — no kernel identity, no `S_*` stamp — so a change to how
identity is computed turns no golden red. What it does turn red is the pinned-identity test in
`tests/compiler/pipeline/search/db/test_db.py`: the tune DB keys its `kernel` rows by that identity, and the fix is a
bump of the DB's version. Two guards hold the rule itself: `tests/architecture/test_layering.py` pins the golden
format's field lists, and `tests/compiler/pipeline/test_strategies.py` checks that every knob on every op of a
lowered program is a registered decision knob.

Repository golden *qualification* is intentionally outside pytest. Model goldens are GPU-specific qualification
evidence, so the nightly `onboard-model` workflow validates the selected recipe-local file and replays it on the named
GPU. This keeps expensive model/card qualification out of the default suite. The restamp half needs no card and runs on
the default lane (above); the measured replay is what the nightly's GPU is for.

Optional adapter tests use `pytest.importorskip` for their own dependency extras. The network-free tiny Diffusers DiT
trace runs when the `image` extra is installed; the real checkpoint/CUDA comparison is additionally `perf`-marked and
requires `EMMY_RUN_DIT_PRETRAINED=1`, so normal CI never downloads the multi-gigabyte checkpoint.
Neither `make setup` nor CI installs the `serving` extra, so every test that needs vLLM is skipped there, and a green
`make test` does not cover the vLLM adapter. The run ends with a line that counts the skips of each module that is not
installed (a test module skipped whole is one). After a change to the adapter, run its tests in an environment that
has vLLM.

 `tests/compiler/helpers.py` exposes `device_compute_capability()`, the `requires_sm(major, minor)` marker, and
`requires_sm90`. Tests pinning a particular instruction must name its minimum capability: sm_80 for cp.async and
m16n8k16, sm_89 for FP8 mma, and sm_90 for TMA. Native block-scaled FP4 tests require sm_12x. Scalar and Volta
schedules remain covered on V100. The serving fixture's authored scalar schedules are scoped to the live card; their
original tracing card does not restrict these unmeasured correctness cases, and strict evidence remains required. The
fixture publishes the golden's shared precision pins while building the runner, so its precise schedules remain valid
when the compiler default is fast math. The mma.sync warp tier (swizzled `ldmatrix` + `mma.sync`, TMA transport)
auto-enumerates and is validated on **sm_90+**; on sm_80-89 it is pin-only and currently non-functional for two
independent reasons — the `sm_NNa` arch-accelerated target the TMA path emits does not exist below sm_90 (ptxas
refuses `sm_89a`), and `ldmatrix` itself faults at runtime on at least Ada (sm_89). Tests that **force** the
warp tier via a warp `TILE` codec (`<atom>/…`) + `STAGE` carry `requires_sm90` so they skip below sm_90 instead of
faulting (a single warp-tier fault corrupts the shared `cuda` context and cascades `cudaErrorIllegalAddress` into
every later test on the worker, CUDA or not). The warp-tier matmul coverage all lives in `test_matmul_coverage.py` —
the scalar vs warp `TILE` accuracy/structure matrix, the masked-symbolic sweep (symbolic M/N/K at off-hint sizes), the
static-vs-dynamic parity across the `STAGE=d2/smem-async` and `d2/smem-tma` transports, and the operand-pipelining
transforms — the gmem→smem ring (`d<depth>/smem-async`) and the smem→register double-buffer (`/p<n>`), each asserted
**bit-identical** to the single-buffer / gmem-direct baseline (a pure perf transform) — gating its GPU cases on
`requires_sm90` / `_supports_tma()` (≥ sm_90); its GPU-less render / structure cases run anywhere. The TMA accuracy
path additionally exercises the host descriptor encoder (`backend/cuda/_tma.py`). Live capability checks also guard
TMA variants in quantized-weight tests. Native FP8 MMA tests require sm_89+, while their FP16/BF16 decode-and-compute
counterparts remain eligible on older cards. The same TMA gate applies to TMA-transport `STAGE` pins (`…/tma…`)
anywhere: below sm_90 the pin refuses rather than selecting a different transport, so `test_attention_coverage.py`'s
TMA-staged flash cases carry `requires_sm90` (their `cp` siblings run on sm_80+). Golden-scoped CLI tests are the
other environment trap: `--realization` without `--golden PATH`, and the deploy check `eval prior --pools golden` runs
after its report, resolve against the **live card's** recordings (the report itself reads an exported dataset and has
no such scope), so tests asserting specific golden names (or monkeypatching `repository_documents` with card-less fakes)
must pin themselves off-GPU (`torch.cuda.is_available → False` in-process, `CUDA_VISIBLE_DEVICES=""` for `run_cli`
subprocesses) to take the multi-card-union path — otherwise they pass or fail depending on which shapes the local card
happens to have recorded.
