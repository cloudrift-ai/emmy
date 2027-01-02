# Pipeline Architecture

The pipeline is the part of the compiler that turns a traced graph into finished CUDA kernels, one rewrite at a time.
This document explains it end to end for someone new to the code. It assumes you know the shared vocabulary in
[`GLOSSARY.md`](../../../GLOSSARY.md) — fork, knob, candidate, prior, evidence, golden configuration — but nothing
about the internals of this package. Words that carry a special meaning inside the pipeline are explained in plain
language where they first appear; the few that also turn up in neighboring documents are in the glossary.

Four companion documents cover what this one doesn't:

- The rewrite rules themselves and their authoring invariants → [`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md).
- What each IR dialect looks like → `ir/ARCHITECTURE.md`.
- A gentler, worked-example introduction to the same material, written for someone who has not read the code → the
  Tutorials section of the course site (`docs/docs/tutorials/`). It covers forks, the deploy evidence hierarchy, the
  prior and the goldens in eight short pages; this file remains the reference the tutorials defer to.

**How to read this.** "The big picture" below is the mental model everything else refines — read it first, in order.
After that the Parts are largely independent:

| Part | Covers | Read it when |
|------|--------|--------------|
| 1 | The rewrite engine: patterns, rule contract, splicing | you are writing or debugging a rule |
| 2 | Forks: how a rule's alternatives are represented | a fork's options look wrong or incomplete |
| 3 | The prior and **the deploy evidence hierarchy** | you need to know why a compile picked what it picked |
| 4 | The driver: the greedy compile through `Run.resolve` | you are tracing control flow through a compile |
| 5 | Recording evidence: how a measurement reaches the tune DB | you want a bench to decide the next compile |
| 6 | Persistence: the two identities, the tables, the admission rule | you are adding a cache, a table, or a column |
| 7 | Golden configs and the A/B integrity gates | you are recording or replaying goldens |
| 8 | Evaluating the prior and the goldens (`emmy eval`) | the prior is picking badly and you want to know where |
| 9 | Tile lowering, at the pipeline level | you want the pipeline-side view of `tile/` |

The reference sections after Part 9 — "Tunable knobs", the pass table, the dump hooks — are lookup material, not
reading material.

## The big picture

The compiler lowers a graph by repeatedly applying small rewrite rules. Most rewrites are deterministic: there is one
right answer and the rule just returns it. Some choices are not. Tile sizes, staging depth and split-K all have many
valid answers, and which one is fastest depends on the GPU and the shapes. A rule facing such a choice returns *all*
its options. That return is a **fork**, and the machinery around the rules — never the rule itself — decides which
option wins.

Almost everything in this package exists to answer one question well: *at each fork, which option do we take?*
Measuring and picking are two different jobs, done at different times.

**`emmy run --bench` has a GPU and time to spend.** It builds kernels, times them, and records every clean
measurement as a `perf` row in the tune DB, a SQLite database (Part 5). A golden row is such a measurement, reviewed
and checked in (Part 7).

**`emmy compile` / `emmy run` / `emmy serve` (a "greedy" compile) benchmarks nothing.** Every fork is decided on the
spot from knowledge recorded earlier, in a fixed order — measured first:

1. **Measured evidence** — every measurement the compile can see, in one index: the tune database's `perf` rows for
   this compile's context, and the **golden rows** in scope — the repository's per-card golden files, or the file
   `--golden PATH` names (Part 3). A golden row is a measurement like any other: it joins a candidate by the kernel's
   exact identity and value-of-position agreement. It competes with local rows on µs alone.
2. **The prior** — the offline model, fit ahead of time and shipped with the repo (Part 3).
3. **Option-0** — the first option in the order the rule emitted them. This is only the no-evidence fallback;
   enumeration order carries no performance meaning. Under **strict evidence** (`--strict-evidence`,
   `EMMY_STRICT_EVIDENCE`) a compile refuses to reach steps 2 and 3 at all: a fork no measurement decides raises
   `EvidenceError` naming the kernel.

That order has a name — the **deploy evidence hierarchy**. The list above is only a summary. **Part 3's "The deploy
evidence hierarchy" is the authoritative statement** of the exact order, of what the evidence index holds, and of the
rule that measured evidence applies only to a compile in the regime it was measured in.

Kernel-set forks — a cut, a split, a weight layout: the ones that change a kernel's identity or the kernel set —
follow the same rule, and are decided before any schedule. A cut or split decision the tune DB stores on the kernel (a
**routing row**, imported from a golden) is priced as the sum of its pieces' fastest rows; a layout arm by the rows of
every reader the decision settles, each in the layout the arm gives it (a reader still to cut by the cut recorded on
it as it stands), since the layout is the program's. With no measured arm, the fork goes to the placement prior, which
ranks every arm from the kernels it leaves; with no placement prior, the first arm keeps the kernel as it is. No arm
is scheduled to decide the fork: each piece an arm mints gets its schedule at its own fork (Part 4).

### The four stores

Four stores hold everything a compile can know. They have different writers, different readers and different
lifetimes, and telling them apart is the single most useful thing to learn early.

| Store | Where it lives | Written by | Consulted by |
|-------|----------------|------------|--------------|
| **Golden files** | model goldens under `recipes/<model>/golden/`; hardware goldens under `search/golden/records/` — the tune DB's tables for one card, beside the traced programs (Part 7) | `run --bench --record-greedy` / `--record` into a working golden, reviewed and promoted (Part 7) | greedy compile — measured rows in the one evidence index (the per-card files, or `--golden PATH`); `run --golden PATH --bench` measures them; `emmy db import` loads them into the dataset DB, whose export (`emmy db export`) is the dataset `emmy fit` and `emmy eval prior` read |
| **`perf` table** | the tune DB (`~/.cache/emmy/autotune.db`), beside the `kernel` and `routing` rows its rows are of | `run --bench` — every clean pinned row (golden / `--ab` / `--tune`) and the greedy re-bench, per kernel (`search/bench_record.py`, Part 5); the golden import — the golden rows in scope, once per golden digest | greedy compile (measured evidence) |
| **Dataset DB** | the file `emmy db … --db PATH` names (`_data/dataset.db` in the examples, under the ignored `_data/`; never the tune DB) — the same tables in a file of their own | `emmy db import`, from the golden files and tune DB files named on its command line (the hardware goldens `search/golden/records/*.json` for the offline prior; nothing by default) — each golden's tables, its rows filed under the identity computed from each stored kernel, and the constant inputs its programs bind on each target; the rows a tune DB measured itself, under the keys it holds them by | `emmy db export` and nothing else — **never** a deploy |
| **Dataset** | the directory `emmy db export` is given (`_data/dataset` in the examples) — a `manifest.json` beside one matrix file per pool (`search/dataset/document.py`) | `emmy db export`: every golden pool enumerated from its kernel's definition and featurized, every measured pool, the provenance | `emmy eval prior` (both kinds of pool) and `emmy fit` — **never** a deploy |

Of the four, only the goldens travel with a clone: they are the only *measured* data a fresh machine has. The tune
DB is a machine-local cache written by local benches, so a freshly rented box starts with the goldens plus the
shipped offline prior artifact and nothing else.

```
WRITERS                                STORES                                READERS

run --bench pinned/golden/--ab rows ──▶ perf table   (autotune.db) ─┐
golden import (once per digest) ─────▶ perf table   (autotune.db) ─┴──▶ greedy compile: ONE measured-evidence index
                                                                         (perf + golden rows on µs) — schedule AND
                                                                         kernel-set forks
emmy db import ◀─ goldens, tune DBs ─▶ dataset DB (_data/dataset.db) ─▶ emmy db export ─▶ dataset (_data/dataset)
dataset (manifest.json + one matrix per pool) ─┬▶ emmy eval prior (never a deploy)
  one per space: _data/schedule, _data/placement └▶ emmy fit ─▶ weights/schedule.json, weights/placement.json (repo)
recorded from those rows ────────────▶ recipe-local / hardware golden file ──▶ greedy compile (golden rows: the
                                                                              card's files, or --golden PATH)
                                       weights/schedule.json, placement.json ▶ greedy compile, the priors
```

Benchmarks measure the code a deploy runs. Their context distinguishes precision and hot/cold cache regimes:
a compile reads only matching evidence, and the export preserves the regime. Cold timing fetches weights from
memory before each kernel; it does not predict the partial cache reuse of a complete serving request. The regime a
compile runs in is declared, never inferred from the rows: a serving config declares its server's cache regime
(`EMMY_COLD_CACHE` in `SERVE_ENV`), which puts a `COLD_CACHE` pin on every lane's rows, and the server compiles under
that live knob.

### How one fork gets decided, end to end

A worked example, to fix the vocabulary. Take `emmy compile` on a machine whose tune DB holds rows. A tile-lowering
rule matches a `LoopOp` and returns several tile options.

1. The engine turns the option list into a lazy fork tree and hands the fork point to `greedy_decide` (Parts 2, 4).
2. `greedy_decide` first tries to descend directly to a measured complete row. Without direct evidence,
   it ranks the complete offered rows — streamed off the lazy walk in bounded chunks, so memory stays O(chunk)
   however large the pool; no kernel is built until the choice is made (Part 4).
3. Each compared row contains the compile context's `H_*` features (which GPU, which regime), the kernel's `S_*`
   features (a summary of its body and loop extents, computed from the kernel), and complete knob values (Part 6).
4. **The evidence index.** The fastest measured row of the same kernel — the same exact identity — at the sizes the
   compile binds its symbolic dims to, that agrees with an offered leaf: a tune DB `perf` row under this compile's own
   context key, or a golden row in scope; the two compete on µs alone. Agreement means every knob the leaf has decided
   has the same value in the row.
5. **The prior.** Otherwise: the `mean_scores` argmin over complete offered rows. A pool whose minted size bound
   exceeds the cold-pool budget is ranked over a deterministic drawn subset (seeded uniform descents through the
   lazy tree — legal complete rows, every level covered) instead of walked at full length: the cold pick needs a
   reasonable kernel, and the optimal one comes from measured evidence, which descends directly whatever the pool
   size. The seed is the pool's schedule-space stamp, which spells the precision gates by effect (Part 6's pool
   identity), so equivalent effective precision gates draw the same subset, while precise and fast defaults can
   draw different subsets. Drawing has a hard option-check budget while one descent fits
   inside it. If one complete descent's declared bound is already larger, exactly one descent attempt is the
   soft-cap exception; an empty sample fails rather than walking the full pool or substituting a partial
   branch. Under strict evidence this step is never reached: the
   compile raises `EvidenceError` for the kernel instead.
6. Ties at every step break by `knob.canonical_row_key`, never by the order the rule emitted its options in.
7. The winning leaf is built for real. The µs of whichever row decided it is written onto the fork's
   `Decision.score`, and the resolve moves to the next fork.

With no evidence and no prior at all, every fork falls to the first emitted leaf — not a chosen default, just what
is left when there is nothing to rank with (env pins still apply — a pinned family never reaches a decide).

### Terms used throughout

Everything in this table recurs on nearly every page below. The rest of the document uses these words freely.

| Term | Meaning |
|------|---------|
| **rule** | One pattern + rewrite function in a `NNN_<name>.py` file under a pass directory. |
| **pass** | An ordered directory of rules; the pass layout is frozen in a `Pipeline`. |
| **candidate** | One in-flight compilation state (a graph snapshot part-way through the pipeline). |
| **fork** | A rule returning multiple alternatives; the engine turns each option into a child candidate. |
| **knob** | A named tuning dimension (e.g. `TILE`, `STAGE`). Every fork option is identified by the knob values it fixes. |
| **to pin a knob** | To force a knob's value by hand instead of letting the compiler choose — from the environment (`EMMY_STAGE=d2/smem-async`), or by reproducing a golden entry's recorded values. A *pinned row* is a benchmark of such a forced configuration. |
| **to stamp a value** | To write a value onto an op as metadata, where later passes can read it: the knob values a fork decided. Nothing computed from the op is stamped onto it: a kernel's name is computed from its exact identity (`wire.kernel_name`), and its `S_*` *stamps* — its shape/body features — keep the word but are computed from the kernel where they are read (`features.stamps`). |
| **to realize** | A recorded configuration *realizes* at a fork when the options the compiler actually offers there include one that matches it. A recording that realizes nowhere cannot be deployed, no matter how good its recorded µs. |
| **regime** | The precision pins and hot/cold cache mode a measurement was taken under; a compile reads evidence from its matching regime. |
| **prior** | The ranking model — the **offline prior**, fit ahead of time by `emmy fit` and shipped with the repo. It answers only where nothing measured decides. |
| **terminal** | A fully-lowered candidate (every fork on its path resolved) that can be benchmarked. |
| **golden file** | A card's measurements in the tune DB's shape — kernels, kernel-set decisions, measured rows — beside the traced programs they came from. It stores inputs only; a compile imports its rows under the identity it computes from each stored kernel. |
| **the variant key** | The variant key measurements are stored under — `identity_key(with_io=True, with_knobs=True)`: the canonical Loop-IR body (a `TileOp` derives it schedule-free from its term) with its buffer roles typed + the knob row. Dialect-free: every stage of one rewrite chain keys off the same content. |

## Module map

| Module | What lives there |
|--------|------------------|
| `pipeline.py` | Engine core: `Pattern` / `Match` / `Rule` / `Pass` / `Pipeline` (the frozen pass layout) plus `Run` — the per-run state and engine loop. |
| `fork.py` | The `Fork` interface, `DeferredFork` (a leaf whose rewrite is built on expansion) and the lazy schedule tree (`_ScheduleTree` / `_ScheduleFork`) that `schedule.py` builds; `iter_leaves` / `leaf_for`, the walks `ForkPoint` wraps. |
| `schedule.py` | The generic adapter from a semantic `ScheduleContext` and codec to lazy schedule Forks, including pool sampling. |
| `knob.py` | The `Knob` descriptor system and the `EMMY_<KNOB>` env namespace (borrowing `config.knob_var` / `config.knob_raw`; `tuning_knob_items` is the tuning-knob view of a row). Holds NO concrete knob declarations. |
| `search/space.py` | **The single home of concrete `Knob` declarations.** It declares the structural, schedule codec, pin-only and precision knobs; the classic typed move catalogs live with the classic model under `ir/schedule`. Registration is construction (`Knob.__post_init__`), and `knob.registry()` imports `space.py` before answering. |
| `search/features.py` | The featurizers (`Featurizer`, the one feature row every prior reads; `stamps`, a kernel's `S_*` features computed from its body; `knob_features`, `tile_signature`, the `D_*` / `MMA_*` encodings) — kept beside `space.py` so the whole space (dimensions × values × encoding) is analyzable in one package. |
| `search/db.py` | `SearchDB`, the persistent SQLite store (Part 6). |
| `search/policy/greedy.py` | `greedy_decide` — the fork resolver `compile` / `run` / `serve` use: Part 3's hierarchy, one pick per fork. |
| `search/strategy/` | The search shape above the loop: `base.SearchStrategy` and its one realization, `greedy.GreedyStrategy` — the greedy compile's retry orchestration (Part 4). |
| `search/inventory.py` | `KernelInventory`, the splice watcher that reports each kernel-set decision a lowering takes, and the tune-DB routing-row writers. The golden restamp and `run --golden PATH` compose one into their pipeline (Parts 5–7). |
| `search/autotune.py` | `run --tune`'s proposal side: `kernel_set` walks a program as a greedy compile does and returns its kernels, each alone as a program, and the kernel-set forks it met with their arms by the placement prior — what a tune of a whole program measures; `schedule_space` enumerates one scheduled kernel under the greedy kernel set — every complete schedule row, a carried state's storage among its sites — `prior_scores` ranks its rows, and `Autotuner` proposes the prior's best rows, then Bayesian optimization batches over the knob values split into their parts. A nonempty pool of all-off rows has zero feature dimensions; its rows are still measured, not skipped. It never touches the GPU; `run` measures. |
| `search/bench_record.py` | The perf-row writers: `persist_kernel_perf` (a `kernel` + `perf` row per benched kernel), `persist_bench_failure` (the `bench_fail` row of the kernel a failure names) and `kernel_row`. `run --bench` records through them (Part 5). |
| `search/prior/` | The ONE ranking path: the `Prior` ABC (`base.py`) and its one implementation, `OfflinePrior` (`offline.py`), which `load_prior` builds from the weights artifact. `catboost_model.py` holds `CatBoostModel`, the offline prior's scoring function as a value object — the one definition the fitter trains and the deploy path ranks by. `fit/` is the offline fitter, split by responsibility — `catboost.py` trainer, `cv.py` fold harness, `tables.py` the rank-table rendering, `run.py` the pure `emmy fit` run harness. The candidate pool it all trains over is `search/dataset/group.Group`, one layer down: a pool is data, not a fitter detail. |
| `search/metrics.py` | What a scored candidate pool is worth, as pure functions over numbers: golden ranks and their tie conventions, `topk_pick` / `topk_regret` against measured latencies, and Spearman ρ. No model, no I/O, no strings, so the callers cannot each hold a slightly different definition — every rank and regret metric resolves here. Rendering lives with the caller (`prior/fit/tables.py` for the fit's rank tables; the other top-k summaries have not been unified yet). |
| `search/dataset/` | The training data as values and as a document. `Group` (`group.py`) — one candidate pool packed as a matrix plus one label per row; the base says nothing about what the labels mean, which is all a ranking metric needs. `GoldenGroup` is the subclass whose labels MARK rows (`golden_ids`) rather than measure them, and it carries the `GoldenPool`s it was built from (`pool.py`: card, regime, sizes, the verified `GoldenRow`s, and the `KernelDef` the pool is enumerated from — `kernel.py`); `MeasuredGroup` is the one whose labels ARE the microseconds. `Dataset` (`document.py`) is the groups as a directory — `manifest.json` beside one `.npy` per group — written by `emmy db export`, read by `emmy fit` and `eval prior`; the leaf values are wire classes. `measured_features` (`sample.py`) is the feature row of a measured `perf` row, computed from the row's kernel, and `ShapeKey` the compact shape key read off a kernel's stamps. Nothing here reads a DB — `db/export.py` builds the groups, the one place the two packages meet — and nothing imports `search/prior/`: a group carries every column it was given, and the model narrows to the ones it wants when it asks for the matrix. |
| `search/db/` | The SQLite store (`SearchDB`: the kernels, the decisions that minted them, their measurements) and what drains it: `admission.py`, the one rule for which rows a pool reads (`admission_reason`), and `export.py`, its rows as the dataset (`golden_pools`, `measured_groups`, `export_dataset`) — where `db` rows become `dataset` values, in that one direction. |
| `search/golden/` | The golden package, one module per job: the file format in the DB's shape (`format`: `GoldenFile`, `Kernel`, `Row`), the import into the DB a compile reads (`evidence`), the repository index and the evidence scope (`repository`), the rewrite onto a fresh lowering (`restamp`: `restamp`, `mint`, `lift_targets`), the working golden's writers (`working`: trace inventories, `record_greedy_pick`, `record_latency`). |
| `slice.py` | Isolates one finalized kernel into a standalone graph (used by the working golden's per-kernel slices). |
| `dump.py`, `rule_diff.py` | The dump and `-vv` presentation layers (see the end of this file). |
| `passes/{frontend,loop,lowering}/` | The rules themselves — documented in [`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md); a per-pass overview table is near the end of this file. |

## Part 1: The rewrite engine

This Part covers the mechanics every rule author touches: how a pattern matches, what a rewrite may return, and how
the engine splices the result back. Nothing here involves tuning.

### Patterns and matching

A `Pattern(name, op_type, constraints={})` matches one node by op type plus optional `node.op` field equality. A *list*
of patterns matches a chain: the seed node matches `pattern[0]`, its sole consumer matches `pattern[1]`, and so on.
Multi-node patterns only fire when each intermediate node has exactly one consumer.

`match_pattern(graph, pattern) → list[Match]` walks every topo-ordered seed. Overlapping matches are allowed — the
rewriter exits after the first successful rewrite per iteration, so overlap is just candidate enumeration.
`Match.nodes` maps each pattern entry's name to the matched `Node`. `Match.consumed` and `Match.output` are
overridable by the rewrite function, to control which nodes the splicer removes and which buffer edges get rewired.
Matches retain the watched node objects themselves, so `Match.is_alive()` rejects removal followed by a different
node at the same graph id even when the Python allocator would otherwise recycle an integer object address.

### Writing a rule

Every file named `NNN_<name>.py` under a pass directory is a rule:

```python
PATTERN = [Pattern("root", SomeOp), ...]  # required


def rewrite(ctx: Context, graph: Graph, match: Match) -> Graph | Op | list[Graph | Op]: ...
```

- The dispatcher binds `rewrite`'s parameters **by name**. Reserved names: `graph`, `match`, `root`, `out`, `ctx`.
  Pattern names from `PATTERN` bind to their matched `Node` objects. Anything else binds positionally to
  `root.inputs[i]`. Take only what you need — `ctx` is optional.
- Files starting with `_` (e.g. `_broadcast.py`) are **not** loaded as rules — they're shared helpers.
- Raise `RuleSkipped(reason)` to decline a match; the engine logs the reason at DEBUG and moves on. Add
  `reject=True` when the decline is a **lowering** refusing the offered row rather than a pass legitimately passing
  the node on: that records into the `rejections` sink below, so the report a stranded node raises can name the pass
  and the reason it declined. Without it the node still stops the compile — what counts as stranded is read off the
  terminal graph, not off the sink — but the report can only name the op the node is stuck on.
- A rule module may declare `FIXPOINT = True`. After every successful rewrite the cursor stays on that rule; only a
  quiescent match batch advances. `030_cut` uses this so every fresh kernel finishes structural cuts before scheduling.

### Strategies — engine events for cross-cutting concerns

The engine is IR-dialect-agnostic: it emits a small fixed set of EVENTS — frozen records of an engine moment
(handlers act on the compilation state an event references, never on the event) — and never branches on pass
names, dialects, or per-concern flags. Two prefixed protocols share the "strategy" vocabulary, each with its own
ABC, told apart by what the loop is doing when they act:

- **`PipelineStrategy`** (`pipeline/strategy.py`) — reacts to what the loop DID (events below): the cross-cutting
  concerns (provenance, the kernel inventory). Never steers the resolution; the loop's trajectory is
  identical without them.
- **`SearchStrategy`** (`search/strategy/base.py`) — the search SHAPE above the loop: which pass lists a resolve
  covers, what decides its forks (`greedy_decide`'s decide callback), and what happens when a pick fails to lower
  (`GreedyStrategy`, which implements `run(graph, ctx)`).

The composition chain for a compile: a `SearchStrategy` constructs a run with a decide callback inside; the loop emits
events that `PipelineStrategy` instances act on. Each layer only knows the one below it. Every cross-cutting
concern is a `PipelineStrategy` implementing the event methods it cares about; extension is a new strategy over
the existing events (or a new event field), never a new engine parameter. The events, each a payload object:
`RunStartEvent` (a loop starts driving a graph), `SpliceEvent` (before a `Graph` fragment splices in — op identities
stable; it carries the selected fork's knob delta because a fragment does not inherit the consumed op's knobs;
strategies may mutate fragment OPS, never the graph or cursor), `SplicedEvent` (after the splice, carrying its
`SpliceReceipt` — `Graph.splice` is pure surgery and hands back what it did), and `PassEndEvent` (a named pass
completed a quiescent scan).

Two binding scopes share the protocol:

- **Discovered** (build-scoped): strategy modules are plain `.py` files at the top level of `passes/`
  (`passes/provenance.py`); `Pipeline.build` collects every `PipelineStrategy` subclass they
  define into shared instances (`strategy.discovered_strategies`), class-name-sorted. Dispatch order MUST NOT be
  load-bearing — no strategy may depend on another having handled an event first. Build-scoped instances are shared
  across runs and candidates: immutable config plus content-keyed caches only, never trajectory state.
- **Composed per run** (`Pipeline.with_strategies`): instances with per-run state — e.g. a record run's
  `KernelInventory` — composed into the run's own pipeline instance after the discovered set. A pipeline
  composed with stateful strategies serves one run; sharing across runs is only safe when every strategy is
  stateless.

The one discovered strategy: **`ProvenanceStrategy`** owns op provenance end to end (`seed` at run start,
`propagate` from the splice receipt, mint for `frontend/decomposition`'s fragments, aggregate for everything else)
and keeps the replaced result's ultimate `Op.source` object on its rewrite fragments. The pattern root may be an
upstream producer while `Match.output` names the consumer result that the fragment replaces. A fragment may consume
inputs from other origins without losing that result identity; those producer edges retain their own sources. The
source identity lets semantic rewrites distinguish a frontend operation's private decomposition edges from tensor
boundaries between operations. A pipeline built without the strategy has no provenance anywhere, and `graph.py`
imports none of it.
No strategy stamps a kernel's identity or its `S_*` features: both are computed from the kernel where they are read
(Part 6), so no rule can observe a kernel before its facts exist. The search shapes (`SearchStrategy` subclasses)
are the same idea one level up — they own
loop composition and terminal aggregation — but are constructed by their entry points, not discovered.

A rule always sees **graph-true operand Tensors**: op `inputs` / `outputs` are refreshed from the graph at match build
AND again at apply time (`Candidate.try_rewrite`). This matters because an earlier apply in the same batch may have
swapped a consumed node's op for a rebuilt instance still carrying its `(f32, ())` seeding placeholders — a change
`Match.is_alive`'s node-identity check cannot see. (This was the gemma o_proj misdeploy: a scalar tile shipped at 16x
the kernel's measured mma rows because the warp atom gate read placeholder dtypes off an all-f16 graph.)

### The three kinds of rewrite result

The return type discriminates the rewrite flavor:

- **Functional** — returns a `Graph` fragment, spliced in place of `match.output` (defaults to `match.root_node_id`).
  A dictionary maps several old buffers, including secondary outputs, to fragment output buffers in one splice.
  Fragment `InputOp` nodes reference existing graph buffers by id; non-Input nodes get fresh ids.
- **In-place** — returns an `Op`. The engine assigns it to `root.op` directly, preserving the node id, inputs list,
  output Tensor and hints. The lowering rules use this because `KernelOp.arg_order` / `CudaOp.arg_order` embed the
  original node id as the output buffer name — a fresh id would break the generated kernel's buffer binding.
- **List = fork.** A rule unsure which parameter to use returns the alternatives as a list, in any order. The engine
  offers them ALL to the resolve's decide callback as one `ForkPoint`, and the greedy pick chooses by measured
  evidence, then by a `Prior` (Part 3). A single-option return (or a bare `Graph` / `Op`) is the deterministic
  case — no fork.

### Rules must be idempotent

Every rule MUST be idempotent on its own output. The engine re-runs the entire pipeline on each popped candidate from
pass 0, so a rule whose output is already in the graph must `RuleSkipped` or have a pattern that no longer matches.
Most rules satisfy this implicitly via op-type changes (`LoopOp` → `TileOp`); the rest carry explicit
`raise RuleSkipped("already X")` guards.

### How fragments are spliced in (`Graph.splice`)

1. Walk the fragment in topo order. `InputOp` nodes forward their id to the existing graph buffer (external
   reference); non-Input nodes are added with fresh ids.
2. Rewire each requested old buffer's consumers and `graph.outputs` slots to its fragment output buffer.
3. Merge redirected owners' hints onto their new producers; when all ports belong to one multi-output node, merge
   the dissolved internal nodes there too.
4. Remove consumed nodes, restore each redirected primary or secondary buffer's old identity, and drop orphans.

## Part 2: Forks — how choices are represented

A fork is how a rule says "these N options are all correct; you pick". This Part covers how the options are
represented, what identifies one, and what happens to an option that turns out to be invalid. Part 3 covers how one
gets chosen.

### Lazy hierarchical forks

A fork with many options would be expensive to build eagerly, and most options are never visited. So forks are lazy
trees. `Fork` (`fork.py`) is an interface with four members:

- `knobs` — the knob values this fork level fixes. Those values are the variant's identity: both the perf DB and the
  prior are keyed on them, and they can be read **without expanding** the fork.
- `is_leaf` — whether this is a concrete option or an inner branch.
- `expand()` — builds the next level of options.
- `sample_child(rng)` — one option of the next level, drawn uniformly, or `None` where the branch has none. The
  default expands and draws; the schedule fork answers without expanding, by asking its context for one extension
  (`ScheduleContext.random_step`). This is the step of a random descent (`fork.descent_sample`): the cold-pool
  draw of a greedy compile and the pool draw of a dataset export (`PoolSample.draw`) both walk it, so a draw costs
  the extensions it tries, never the frontiers it passes. The cold-pool draw runs in 64 pieces, each seeded on
  the pool identity and its index, on `EMMY_WORKERS` forked processes (`fork.parallel_descent_rows`; one per
  core by default, `1` in this process, which the test suite sets). A worker returns knob rows, since the lazy tree
  cannot be pickled, and the greedy builds only the leaf it picks; the rows are the same at any worker count.
  Every forked pool (`fork.forked`) also takes no more workers than the available memory holds copies of the
  parent's private resident memory, since over a long job a child writes most of the pages it shares. The available
  memory is the least of the machine's and what the limits of the process's control groups leave: a CI runner's
  service and a systemd scope see the whole machine in `/proc/meminfo`.
  A kernel-set fork's arms are built the same way before the placement prior ranks them (`fork.parallel_expand`):
  each arm is a splice of the whole kernel, so a cut offering dozens of seams costs one arm per worker instead of
  their sum, and the parent memoizes what each worker built on the arm, where its own expansion would. The worker
  also binds each piece the arm leaves to the fragment's buffers and computes what the pick reads of every arm —
  the piece's derived body, its `S_*` stamps and, where a measurement or a failed kernel is in scope, its exact
  identity — which come back beside the fragment and are
  memoized on the piece where its own computation would put them (`fork._piece_facts`): a `TileOp` pickles its
  stored fields only, and without them the parent lowered every piece of every arm again, once to featurize it and
  once more to price or check it by identity when the DB holds a row or a failure. Nothing else comes back, so the
  redirect of the kernel's buffers onto its outputs rides the arm as data (`DeferredFork.output`), set at
  enumeration and applied to the match when the arm is spliced.
  An offered arm the compiler refuses to build is left out with a warning that names the kernel, the arm and the reason
  (`fork.ArmLeftOut`), and the compile goes on with the others; so is a stored decision that cannot be built. An arm a
  pin took is the only one of its fork, so its refusal stops the compile, as it does where no arm is left. An offer that
  cannot be built is a compiler fault, and the suite turns the warning into an error (`pyproject.toml`).

A pick calls `expand()` only on the branches it descends into, so only the subtrees a resolve actually walks ever get
built. `DeferredFork` is a leaf whose selected rewrite is materialized only when expanded — what the cut and split
passes offer, and what the engine lifts a concrete `Op` or `Graph` option into. Structural leaves mark themselves
directly, so graph-building can remain lazy without policy inspecting their implementation.

The one hierarchical fork is the lazy schedule tree (`schedule.py`, over a semantic `ScheduleContext`): each
`_ScheduleFork` prefix expands to the next decided site, and its leaves are `ScheduleLeaf`s. Complete leaf walks are
iterative and depth-first, so a maximal fused kernel with thousands of schedule levels does not consume the Python
call stack.

### Every finished option carries a value for every knob

**Every emitted variant carries an explicit value for every declared knob** — no complete option leaves a knob absent.
This rule is known in the code as the knob-stamp invariant.

Each `Knob` declares an `off` value, meaning "unused here / this pass declined it". At the end of each pass
(`Cursor.advance` → `_off_fill_pass`, via `knob.apply_off_defaults`), the pipeline fills in that `off` value for any
of *that pass's* knobs the variant left unspecified. It covers a pass that acted, one that declined, one that was
skipped and one that returned no variants, all the same way. Filling only the just-finished pass's knobs is
deliberate: writing a later pass's knob early would trip that pass's idempotency guard.

Why it matters: the featurizer fills any missing feature column with NaN. Because a finished option always writes an
explicit "off", NaN can mean exactly one thing — *not yet decided*, i.e. a partly-decided option seen part-way down
the fork tree — and never "decided: unused", which is the explicit off value on a complete option. A knob with no
`off` value (the `_UNSET` default — a knob its owning pass always writes itself) is never auto-filled. Which code path
a variant belongs to is always read off knob *values* (`knob.is_warp` / `knob.mma_atom`), never off a knob's presence.
Verified by `tests/compiler/passes/test_knob_stamp_invariant.py`.

### Invalid options: rewrites that get filtered, and rewrites that raise

A rewrite that *returns* an op failing `Op.validate(ctx)` — e.g. a `KernelOp` whose smem exceeds
`ctx.max_dynamic_smem` — is dropped by `Candidate.try_rewrite`. In a single-path greedy compile that is fatal: it
leaves the node un-lowered. The
same holds for a rewrite that *declines* the row (`RuleSkipped`) and for a node no rule matched: the node reaches the
terminal with its pre-final op either way. So:

- **The settled terminal is the evidence, not the sink.** A pipeline whose last pass is `lowering/cuda`
  (`Pipeline.lowers_to_cuda`) promised a graph of `CudaOp`, so any node still holding a `LoopOp` / `TileOp` once the
  resolution settles is stranded — whether or not a rule recorded anything. That set is what drives the greedy
  retries and what `_raise_on_unlowered` raises the loud `LoweringError` on, instead of leaking a cryptic
  `non-CudaOp` `TypeError` to the backend. Reading the sink alone missed every strand nothing records — a
  materializer declining a row with an ordinary `RuleSkipped`, or no rule matching the node at all — and those
  compiles returned a half-lowered graph and reported success. A truncated pipeline (`TILE_PASSES`, `LOOP_PASSES`)
  terminates in an earlier dialect by design, so there only a node with a recorded rejection counts.
- `Pipeline.run` installs a `rejections` sink on the `Run`, recording each drop as `(node, pass, reason)`. It does not
  decide what is stranded; it supplies the pass and reason the error names.

A rewrite that *raises* mid-lowering — a deterministic pass hitting an un-representable shape — is the same dead end
expressed as an exception, and `resolve` lets it propagate. The raise lands wherever the rule's code runs: in the rule
batch itself, or later, when a deferred `Fork`'s thunk fires at expand/resolve time — both sit inside the sink.

## Part 3: The prior — how choices are ranked

This Part answers "how does a fork get decided when nothing may be benchmarked?". Its core is **the deploy
evidence hierarchy**: the fixed order a greedy compile walks, measured evidence first, then the prior. The sections
before it explain the machinery that order leans on; the ones after it are the guards that keep the machinery honest.

### One ranking path

Ranking always happens in one place: the greedy pick asks a single `Prior`. Forks carry no score of their own, and
nothing builds or scores a `TileOp` merely to rank it — the one featurizer (`features.Featurizer`) turns the kernel
and the row's knob values straight into features. It reads the schedule, not the keys: a site with one legal value
spells no key (`ir/schedule/ARCHITECTURE.md`), so the featurizer walks the kernel's sites and reads each at the row's
value or the site's one value. Several older per-variant scoring mechanisms were removed in favor of this single path
and the design it retired.

That one path has one model: the `OfflinePrior` that ships with the repo, which `load_prior` builds from its weights
artifact. It is the *cold* ranker — what answers on a machine that has no measurement of the kernel, a freshly rented
box, say — and it answers nowhere else, because measured evidence outranks it at every fork (the hierarchy below).

### The offline prior

`OfflinePrior` scores a candidate with a CatBoost ranker — a sum of small decision trees — over the `D_*` features,
hand-designed descriptions of a tile's geometry and its occupancy, fitted ahead of time. It never falls back on the
order the rule emitted its options in. The complete scoring function lives in the repo-checked artifact
`search/prior/weights/schedule.json`: the column order, the scalar `scale`, a `feat_ver` version, a `provenance`
block, and the trees themselves in CatBoost's own JSON model format (`model`), which CatBoost loads back with
predictions identical to its binary form. The offline fitter writes it (`search/prior/fit/`, driven by `emmy fit`).
The training pools are the golden groups of the dataset `emmy db export` writes (`db/export.py` over
`search/ranking.build_golden_groups`, Part 8): one per kernel, card, regime and sizes a golden file recorded a row on,
enumerated from the kernel's own definition — the fit reads the directory and enumerates nothing.

**The placement prior** is the same model class over another space. `weights/placement.json` ranks the arms of a
kernel-set fork (`pins.KERNEL_SET_DOMAINS`) — keep the kernel whole, cut one offered seam, split it across CTAs at one
width, store a constant in its source layout — each featurized by the same `Featurizer` row a schedule candidate gets.
The `P_*` block describes the kernels the arm leaves (`features.piece_features`: the piece count, each `S_*` stamp
summed and maxed over the pieces, and the number of kernel roots that fold a whole contraction, which separates cuts
with equal Loop histograms but different projection placement). Among the stamps is the kernel's work, `S_ext_trips`:
the statement executions its body performs, every leaf once per trip of the static loops around it, free loops
included, so a cone recomputed per output counts per output where the per-cell `S_ext_serial_cell_work` and the
flat extent products cannot see the recompute; and the arm's `P_trips_ratio` reads its pieces' work against the
kernel the fork decides — 1 for the arm that keeps it whole, far below it for a cut that computes a cone once. A
whole Gated DeltaNet decode kernel recomputes its chunk's solve per output element, and before this column every
arm but one left that recompute standing and the prior could not tell them apart. Beside it stands
`S_ext_varying_trips`, the same count with each statement run only as often as its value changes — once per trip of
the loops its value depends on — and the arm's `P_varying_ratio` over it. A recurrence with a rank-one step and one
with a dense step have the same loop nest and the same `S_ext_trips`, but the first walks a row of work a step: a
composition of its steps into dense maps does a matrix product where the walk paid a row, a ratio that grows with the
state's width, where composing a dense step stays within a few times its walk. A split arm's `REDUCE` width also
gives it the `D_*` occupancy features — its CTA count, its waves against the card's SM count and how full the last
wave is — which say what a split buys on a given card where the piece stamps only say how large the pieces are. Its
dataset is
`emmy db export --space placement`: one pool per kernel-set fork of every golden kernel, walked through the lift and
the cut pass only (`ranking.walk_placement`) one seam at a time, as a deploy with no recorded route walks it. A
several-seam cut a golden recorded is the kernel set it left: at the kernel's fork every single seam carving a piece
of that set is positive, the deepest first, and each piece the set does not hold yet re-enters the walk owing what is
left to carve, until it is itself a piece of the set and stays whole; a naturally offered arm leaving exactly that set is positive instead of the
seams. A split fork's positive is the width the golden took; the first arm, which keeps the kernel as it is, is the
positive where it took none. A decision of several seams — the one a pinned compile took them as — steers no walk and
is no arm of the ballot: a cold compile never offers one. A kernel set no single-seam walk reaches is skipped by name.
Dataset version 8 requires re-exporting older labels; the feature vocabulary and artifact version are unchanged. A
fork's group carries the report tier of its domain — `place`, `split` or `layout` — or `dyn` where the kernel has a
symbolic axis, as every golden group of a symbolic kernel does. The tier comes from the root kernel's derived shape
and must agree with the dynamic flag in every arm's features. The greedy asks it at every kernel-set fork no
measured arm decides (`policy/greedy.kernel_set_ranking`), with the same featurizer, so the dataset's rank and the
deploy's pick are one computation. Both artifacts name their `space`, and a reader refuses the other's. A kernel's
standalone definition reads every input as an activation, so the import files, beside a file's rows, the constant
inputs its program binds on each target at the sizes the rows reach it (`GoldenFile.executable`, the `constant`
table); a pool carries its own file's, bound before the walk, so the walk offers the forks a deploy sees and a layout
fork is a training pool rather than an extrapolation, and the export opens no golden file.

The card's `H_*` features (capability, SM count, memory, fast math, …) are constant inside a fork, but a tree
can combine them with arm features to learn a different ranking per card, including same-die SKUs with different VRAM,
and per precision regime: a golden can split a kernel under fast math and keep it whole in the precise regime.
The export prices nothing: the label is what the golden did. A golden therefore records on a kernel only the
decision that won there: an arm that was measured and lost keeps its pieces' measured rows and no
routing row, which the fit would read as the kernel's label. The import marks every decision on the way down to a
golden row as taken under that row's card, precision regime and sizes (the `taken` table), whether or not the row
holds a time, so a golden that cut a kernel marks the cut and one that kept it whole marks keep-fused. Two
decisions on one kernel can share a piece, and one way down names one of them, so a decision whose pieces all have a
time is taken too where it beats the times of the whole kernel and of the named ones; the fastest one is the label. A routing row
names no card, so it cannot mark a cut on a card whose golden did not take it. Shared cut parents receive one pool
per context a golden cut them under, and the walk keeps decisions within it.
At that same fork, a natural arm leaving the same exact kernel identities, with multiplicity, also matches the
recorded decision. Cutting the last output explicitly can leave the same kernel set as leaving it in the other piece.

The proxy stays uncalibrated, and nothing in the deploy path corrects it by hand. Where a prior ends up deciding a
production election, the defect is the missing evidence — no recorded golden or measured row for that kernel — and
the fix is to record it, not to bound the estimate. (`D_serial_cell_work`, the kernel's per-thread serial work
log-scaled, rides the featurization as an ordinary fit signal.)

What a newcomer needs to know about the fit:

- **Each model is an average.** It is four fits with the seeds 0 to 3, averaged into one artifact (`fit/catboost.FITS`):
  a single fit decides near ties on a kernel nobody recorded by chance. With a single placement fit an untuned Gated
  DeltaNet layer or a plain decoder block keeps a kernel that never ends on some seeds; `test_untuned_work.py` holds such
  programs.
- **The objective is the deployed ranking.** `QuerySoftMax` over one group per candidate pool: every row a golden
  verified is a positive. The negatives are the labeled ones (`GoldenGroup.negative_ids`: a candidate from the card's
  candidate file, or a verified row, measured more than `ranking.POSITIVE_WITHIN` slower than the pool's golden),
  every one in every fit, and a uniform draw (`--negatives` per pool) of the rows with no measurement
  (`GoldenGroup.measured_ids`): a candidate within the noise of the golden, or faster than it (a stale golden, which
  the dataset lists), is neither a positive nor a negative. The rank
  every report quotes is still taken over the FULL pool, through the same `CatBoostModel.score_rows` the deploy path
  ranks by, so the sampling never reaches a metric.
- **The trainer is an object, and fitting is pure.** `CatBoostTrainer` carries the hyperparameters — feature names,
  trees, depth, learning rate, negatives, mining rounds, seed — and `fit(groups)` returns a `CatBoostFit` without
  touching the trainer, so one instance serves every cross-validation fold. A fit is not byte-reproducible (CatBoost's
  histogram build is threaded); two fits are compared by their metrics files.
- **A group is a candidate pool, and it may have more than one right answer.** `GoldenGroup.golden_ids` is the
  set of rows in that pool a golden verified: usually one, several when the builder matched
  several goldens onto one pool (the same shape recorded under two names, or one name recorded twice). Which
  goldens share a pool is settled before any group is built, so a group's labels are final at construction.
  The per-group rank is then the BEST rank over that set (`search/metrics.best_rank`), because deploy ships one
  config: any acceptable one ranked first is the win. Sibling positives are never drawn as negatives.
- **A pool may be a SAMPLE of itself.** `emmy db export --pool-sample N` draws its candidates during enumeration
  (`search/pool.py`), so `Group` carries both the drawn rows and `total`, the true pool size a report prints beside
  the raw sample rank.
- **Absent is not zero.** A feature a row never stamped is `NaN`, CatBoost's own missing bucket, so "this knob is not
  decided" stays a different fact from a knob legitimately at 0. The dataset stores `NaN` and the model reads it.
- **Loading is strict.** A missing artifact, one whose `feat_ver` does not match, or one lacking `cols`, `params` or
  `model` is a hard error — refit it, never a silent fallback. The error surfaces in `eval` / `fit`, which load the
  prior directly. A greedy compile wraps `load_prior` best-effort, so there a bad artifact does not abort the compile:
  it produces the no-prior resolve described under the hierarchy below (first leaf, with the evidence index unread
  along with the prior object). `EMMY_OFFLINE_FILE` (or `emmy eval … --offline-file`) swaps in a candidate fit for
  an A/B.
- **Symbolic-axis kernels are one more split.** A kernel whose tiles are masked because an axis is symbolic carries
  the stamp `S_ext_n_symbolic_axis`, a feature like any other, and the trees split on it to price both regimes in
  one model. Every size feature counts a symbolic axis at the size the kernel is compiled for (a deploy's own, or the
  one a row was measured at), so one kernel at two token counts is two rows.
- **The quality score is turned into a positive stand-in for latency by an exponential** (`exp(-scale·quality)`),
  so a greedy argmin reads it like a latency.

**Known gap: the fit never sees the rows a deploy ranks.** The fit trains on a 2000-row draw of each pool and 500
sampled negatives, and the reproduction gate scores a 512-row draw. A cold deploy ranks 8192 rows (`EMMY_POOL_DRAW`)
drawn from the WHOLE pool (`policy/greedy._descent_sample`), so it reaches candidates no fit or gate ever scored, and
the model can rate some of them far above the golden. On the V100 Qwen3.8-27B-FP8 golden the deployed lm_head ran
29× slower than its golden row and a fused matmul-reduce exceeded the 60 s bench limit, while every gate slice
reproduced. The fix is a fit and a gate that draw the way the deploy draws; until then a cold V100 compile needs
recorded evidence.

**A subtlety about features.** The `H_*` features (which GPU, which regime) have the same value for every
candidate competing at one fork, so on their own they cannot change a ranking within that set. A tree can still
combine one with a per-candidate feature — split on the card, then on the accumulator width — which is how a single
model can prefer f16 accumulation on one architecture and f32 on another; the default view carries `H_cc` for that
reason. The `D_w_grid_*` features separate candidates with the same tile but a different warp grid, which used to
produce byte-identical feature vectors. A feature that is a monotone transform of another, or a threshold on one,
does not exist: a tree forms it with a split.

### What a `Prior` offers its callers

The names below recur throughout this document; together they are the whole public API of a `Prior`:

| Member | Caller | What it is |
|--------|--------|------------|
| `mean_score` / `mean_scores` | deploy + eval ranking | The model's latency prediction for one row / for a batch of candidates. |
| `pick(rows)` | deploy + eval | The `mean_scores` argmin with the canonical tie-break. Returns `(index, predicted µs)`. `greedy_decide` consults the evidence index before it asks, so the `Prior` never owns the whole hierarchy. |
| `mean_score_features` / `mean_scores_features` | the model class's own seam | Scoring a row that is ALREADY in feature form. `mean_score` / `mean_scores` featurize and delegate here, so a model class implements the featurized half only. Not a pool-scoring surface — that is `score_rows`, which projects a packed matrix and is what the fitter and the evaluation report use. |

### The deploy evidence hierarchy

`greedy_decide` (`compile` / `run` / `serve`, via `Run.resolve`) never explores: at each fork it picks once, working
down the list below from the top.
**This list is the authoritative order** — the summaries elsewhere in this file defer to it.

**Measured evidence, then the prior — that is the whole ranking mechanism.** Every measured row is a recording of
something that ran, and the prior is a model fitted to such recordings; there is no hand-written step anywhere below
them. The passes that produced the candidates ordered nothing, defaulted to nothing and withheld nothing (see
[`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md)), so when nothing measured and no prior speaks the pick falls out of
the enumeration's emission order, which carries no meaning. Such a pick can be far off the best kernel in the space,
and that is an accepted outcome of the design — the fix is a measurement (a benched golden row, a `run --bench`) or a
better-fitted prior, never a preference written into a pass or into this policy. A compile that would rather fail than
guess says so: under **strict evidence** (`config.strict_evidence`, `EMMY_STRICT_EVIDENCE`, set by
`--strict-evidence` on `run` / `compile` / `serve`) a fork with more than one option that no measured row decides
raises `EvidenceError` (`greedy._require_evidence`) naming the kernel and the fork, and the greedy compile's per-node
emission-order fallback raises the same way at a node with several leaves left.

At a **schedule fork** (one kernel's row):

1. the **evidence index** (`SearchDB.measured`): the fastest row of the same kernel — rows are keyed by the
   exact identity of the kernel they measured and the sizes they were measured at, and the fork asks the DB for its
   own (`wire.kernel_identity`, `wire.kernel_bindings`) — that an offered leaf realizes, whether it came from the
   tune DB or from a golden file.
   A leaf realizes a row when it carries every schedule knob the row names at the row's value (`knob.realizes`, the
   reading `unreproducible_pin_flag` holds a pinned row to before a bench or `golden realize` keeps it). A row that
   names a schedule at a site the kernel does not carry, because the lift moved the site and kept the kernel's
   identity, is no evidence: the fork takes the next row or the prior, and strict evidence refuses it.
   `_direct_measured_pick` descends the lazy tree straight to it, asking each branch whether it admits the row
   (`Fork.admits`: a schedule branch spells a
   prefix of what its leaves will spell, a level branch a projection of it, a knob the row leaves undecided is
   free, and a row naming a site no leaf spells is admitted by none), so a partial row reaches its leaf whatever the
   pool size. The prefix reading excludes the empty spelling: a
   site the branch itself DECIDED off admits only off, since every string extends the empty one and the descent would
   otherwise fail no earlier than leaf matching. An off merely inherited down the branch is a pin rather than a
   decision and still admits. Every such question is a query of the DB, one per kernel: nothing loads the rows into
   a second index, so what a pick reads is what the tables hold. They are the DB's `perf` rows of the context's
   backend, card and regime (one lane, because a sweep measures in the regime a deploy compiles in) — the box's own
   `run --bench` rows and the **golden rows** in scope, which the compile imports before it picks
   (`golden.evidence.evidence_db`): the live card's repository files, or the file `--golden PATH` names, once per
   golden digest, card and regime into the tune DB — created on first use, and imported under the lock beside the file
   so the workers of a parallel boot sharing one DB import it once — or into an in-memory instance when the compile
   has none. The DB notes the import itself (the `source` table), so a scope none of whose rows is evidence in the
   live regime is read once too. A re-recorded file changes the digest, and what the earlier scope imported on this
   card and regime is let go first (`SearchDB.forget`): its rows, the decisions it took, and the routing rows it
   stored once no regime holds that scope — never a row or a decision a bench here recorded. A golden file is
   the DB's shape, so the import goes row for row: every kernel a `kernel` row, every decision a `routing` row (and a
   `taken` row where a row of the file sits below it), every measured row in the live input regime
   (`evidence.regime_live`) a `perf` row of its kernel. The import computes two things of each kernel, both off its
   Loop IR (`GoldenFile.identities`): the exact identity the DB names it by, where the file points at it by its
   position, and the key a kernel in another spelling is found by. And it names each
   decision: a file may spell a cut as an earlier compiler did, while a fork spells it by the key of its value, so the
   import reads the arm off the kernels the decision minted (`evidence.arms_by_key`, `passes/ARCHITECTURE.md`). The
   named arm is a computed value, held in the DB under its version and never in the file. A decision whose pieces do
   not say which cut it is keeps the arm it is stored with, which no fork offers, and the log counts it. An
   unmeasured row (a proposal) is not evidence: `run --golden PATH --bench` measures it under a hand pin and writes
   the measurement as `perf` rows, after which it deploys like any other;
2. the prior's `mean_scores` argmin — only when no candidate has any evidence at all. Score ties break by
   `knob.canonical_row_key`, never by the order options were emitted in.

At a **kernel-set fork** (the cut pass's placement fork and its cross-CTA split fork), the same rule holds — measured
first — over one more kind of evidence. A kernel-set decision is a `routing` row on the exact kernel — a golden's cut
or split, imported as one — and its price on this card is the sum of its pieces' fastest rows, each piece at its own
projection of the fork's bindings, all-or-nothing (`SearchDB.priced_arms`); a decision no piece's row prices is off
the measured ballot, which is what a golden's cross-CTA split timed as a whole is until its pieces are benched. A
decision's pieces never include its parent, whose price would then read itself: the DB refuses to store such a row
(`SearchDB.record_routing`), and the cut pass offers no cut that hands the kernel back. An
offered split or cut that no routing row names is priced the same way, from its own pieces' rows, so a bench that
measured a split's partial and finalize (and wrote no routing row) still puts that split on the ballot. Pricing an
arm from its pieces builds them, so the pick asks the DB whether the regime holds any clean row before it prices the
offered arms, and computes a piece's exact identity only where a kernel's measured variants have failed; a fresh
card's compile skips both. Nor does it build a cut that no measured kernel can price: a kernel is a stored one only over
buffers of the same shapes, and what the kernels of a cut of one value or one output region write, and which of them read
the value, is known ahead of the build (`DeferredFork.leaves_kernels`). Each has to be the shapes of a kernel the DB can
price (`SearchDB.shapes`, `can_price`).
`greedy._route_candidates` maps measured rows and priced decisions to the pass's OWN arms (`pins.spelled_arm`).
A schedule row prices fused / unsplit. A later layout decision prices fuse at a placement fork so replay reaches
that layout; it does not price a later split fork. A cut route prices the arm of its decision (`pins.spelled_arm`): the
ballot's arm where the decision is one, else the arm `arm` builds for it. A split route prices the offered plan matching the `g<n>` half of its `REDUCE` value. A route whose seams are not all the kernel's decides nothing. The fastest measured arm wins; strict evidence refuses an unmeasured fork with multiple
arms. A hand pin leaving one arm decides it, allowing a kernel set to be recorded before its routing row exists;
the strict check then falls on the pieces. With no measured arm,
the fork goes to the placement prior (`kernel_set_ranking`: the first of the arms by their `P_*` rows, the arm that
keeps the kernel whole included); without the shipped placement weights, the first arm wins — the kernel stays fused,
unsplit and folded. Disabling the schedule prior does not disable placement ranking. No arm is scheduled to decide the fork (Part 4). A measurement can
also disqualify: an arm that leaves a kernel whose every measured variant failed (`_Measured.failed`, the watchdog's
`bench_fail` rows) is off the ballot while another arm remains. A failure also rules out keeping a kernel whole where
the kernel failed or where a piece one of its cuts leaves failed: each piece computes part of its parent. Nothing is installed on the kernel: a piece a cut or
split mints is a brand-new kernel (`knob.consume_kernel_row` strips every decision family), its own forks consult the
rows of its own identity, and a piece that fails to lower re-ranks at its own forks and, once no row of it binds,
retires the one cut that minted it (`Pipeline.run`'s retry).

The cut pass's layout fork also changes the kernel identity. It offers a transposed constant's folded storage and its
source storage as separate kernels; weights with equal reads may choose source storage together. Search prices each
arm by the kernel it leaves: that kernel's measured rows, and the kernel-set decisions stored on it whose fork still
lies ahead of it (`pins.fork_ahead`, the one rule every kernel-set fork reads routing rows by — a decision the kernel
has already taken left another kernel). A layout routing row records the choice, but it is the fork's own other arm,
so it never prices the folded parent from the source child's row. With no measured arm, strict evidence refuses the
fork; otherwise the placement prior ranks its arms like any kernel-set fork's.

Env pins sit ABOVE the whole list: a hand pin (`--ab`, `EMMY_KNOBS`, `EMMY_<KNOB>`) settles the pinned families before
any fork reaches a decide. That is how a row is MEASURED — `run --golden PATH --bench` pins each golden row and each
`--ab` row for its own compile — not how a golden deploys.

**What a compile read.** Every lookup above names the exact identity it asks for, and a greedy compile inside
`policy.greedy.evidence_reads` records each one: the fork's kernel, the pieces a priced arm leaves, a layout arm's
readers, the kernels a failure check names, and the shape of each cut no kernel can price. Beside the routing rows those kernels carry, and whether the regime holds
any row at all, nothing else of the evidence can move the compile's picks, so a digest of the DB rows those
identities reach (`SearchDB.evidence_digest`) is what a serving pack entry is keyed by (`backend/ARCHITECTURE.md`).

**Auditing the golden rows.** Whether the recorded goldens still decide a deploy is the strict-evidence question
asked of a whole serving matrix. `eval golden --golden … --serving-config` compiles each precision lane's serving
twins inside `golden.sole_evidence([file])` — the lane's rows are the golden scope, no tune DB is passed, and strict
evidence is on — so a fork no golden row decides is an `EvidenceError` naming the kernel rather than a prediction, and
the answer is the same on every machine that holds the same file.

### Golden rows: what a golden file is at deploy

**The per-GPU golden files are the only *measured* data that ships with a clone.** A golden file holds the tune DB's
three tables for one card — the kernels it measured, the kernel-set decisions taken on them and the measured rows —
beside the traced programs the targets were lowered from. Its uses are measured evidence for the greedy compile
(above), pinned measurement (`run --golden PATH --bench`, `--ab`), training data for the offline prior (`emmy fit`,
through `emmy db import` and `emmy db export`), the `emmy eval` datasets, and regression reference points.

At deploy a golden is tune DB rows, nothing more (`golden.evidence.import_rows`): each kernel entry is a `kernel` row,
each routing entry the `routing` row of the decision it records, each measured row the `perf` row of its kernel, with
the golden's digest as its source. A file stores no identity, so the import computes it: each stored kernel's exact
identity and its key, from its Loop IR (`GoldenFile.identities` — a lift per formed kernel, once per loaded file, on
`EMMY_WORKERS` forked processes), and the rows are filed under it. A kernel the DB stores word for word takes both from
there (`SearchDB.recall`), so a changed file lifts only its new kernels. A record finds a kernel already stored through
the same identities (`GoldenFile.add_kernel`). A stored kernel whose body no longer lowers is skipped with a warning,
and its rows are no evidence. An import writes in one transaction (`SearchDB.transaction`): the tune DB otherwise commits
each statement on its own, and a working golden is imported again whenever it changed. Whether a file still describes
what the compiler builds is the restamp's question (Part 7): a stale file is one `emmy golden restamp` would change.

**Goldens are the prior's training data.** `emmy fit` enumerates, for each kernel a golden row was measured on, the
candidates that kernel offers, and trains the weights to rank the recorded row well inside that set (Part 8).

### Featurizer versioning

`features.FEATURIZER_VERSION` is written onto every stored training artifact:

- **The offline weights artifact** carries it as `feat_ver`, and a mismatch refuses the load (above). The dataset
  `emmy db export` writes carries it too, and `emmy fit` / `eval prior` refuse a stale one: rows featurized under a
  retired version's names produce meaningless feature vectors, and a fit on them collapses to constant predictions.
- **The DB's rows and a golden file's** carry no featurizer version, because they store no feature: a kernel's `S_*`
  stamps are computed from its stored Loop IR where a row is featurized, so a stored row outlives a featurizer
  change. What the DB does version is its kernel key (Part 6).

Bump the constant on any incompatible change to knob naming or feature encoding; artifacts from the old version are
then refused instead of poisoning the model. This includes formation changes that derive different structural
stamps from the same stored Loop IR, even when the feature names stay the same.

## Part 4: The driver — the greedy compile

`Pipeline.build(passes)` wraps a pass list; the result exposes the compile entry point, `Pipeline.run`, which drives
the one `Run` engine loop, `Run.resolve`: a deterministic resolution whose forks a decide callback answers.

### `Run` — the per-run state

`Run` bundles everything scoped to one compilation: the pipeline, the `ctx`, the tune DB, the dump and the
`rejections` sink. `Pipeline` stays a frozen, shareable pass layout, while everything that collects output for one run
lives on the `Run` and is reached through the candidate (`cand.run.dump`, `cand.ctx`).

### `Run.resolve` — deterministic resolution

`Run.resolve(graph, decide) -> (Graph, list[Decision])` walks the graph once, one rule batch (`Run._step`) at a time:
ONE live graph is mutated in place, with no sibling snapshots and no per-fork copies, so the terminal IS the graph it
started from. The symbolic sizes of the graph's inputs are bound for the whole walk, as its launch binds them, so a
golden replay lowers a piece over a symbolic axis exactly as a compile does. A piece may read a size that none of its
buffers has: a name its Loop kernel reads free is a size too, with no walk around it (`TileOp.extents`). At each
undecided fork a `decide` callback gets a `ForkPoint` (the `Match`, the raw options as the rule emitted them, the op
as it was before the decision, `ctx`) and returns the option to apply. The fork point owns the walk over its offer:
`leaves()` streams the complete leaves depth-first in emission order (the order a score tie falls back to, option-0
first), `flat()` lists them, and `find(row)` is the one row-directed descent the evidence pick, the decision memo's
replay and the golden replay share — so every consumer reads an offer the same way. The `fork` module's `iter_leaves`
and `leaf_for` remain for option sequences that are no fork point: a rule's forks before they are offered, a
filtered sibling list.

The returned trace — one `Decision(rule_name, node_id, chosen_kind, knob_delta, score, n_options)` per decided fork —
is the resolution's process-state output. Questions like "did this compile take a structural pick" or "what did the
partition fork predict for this kernel" are trace queries, never accumulated policy attributes. The greedy compile
copies only the final trace's placement receipts into graph attribution so a later A/B integrity check can verify
structural pins after the splice has consumed them.

### `Pipeline.run` — the greedy compile

`Pipeline.run(graph, *, backend=None, db=None) -> Graph` is a single-shot greedy compile: a deterministic resolution
(`Run.resolve`) with the greedy pick (`greedy_decide`) — NOT a search. No frontier, no tree, no benching. The graph is
copied once per attempt and resolved in place — no per-fork copies.

`emmy run --golden PATH --strict` consumes a working golden. It visits every distinct realization name sequentially
in the current process, or one selected with `--realization NAME`. A named realization benches as a pinned row
whatever its measurement state; the whole-file walk benches a name's verified rows and skips its proposals (the
unmeasured rows). The ordinary strict run accepts only captured whole-forward
timing with direct strict eager correctness. Process isolation and repeated observations come from
independent command invocations, not a second orchestration layer inside `run`.

**Greedy compares complete rows.** A branch carries only a partial schedule and is not a valid prior input. Measured
rows descend directly to their exact offered row; otherwise the prior ranks the complete offered rows
and selects the global argmin. A carried state's storage is a site of the row, so the schedule and the storage
are picked together, in one step. This preserves the fitted model's semantics, at the
cost of traversing the row space until schedule composition and scoring are factorized end to end. The `OfflinePrior` ranks (including a positive
`MMA_tier` warp preference — a fitted weight, not a hand-written rule); if `load_prior` returns nothing every fork
falls to the first leaf in emission order, which is meaningless and may be slow. Greedy benches nothing, so it can
only *use* a prior.

**And it scores each decision once.** A decision is a conclusion over evidence, so it is memoized GREEDY-SIDE, for
one compile and every attempt of it (`GreedyStrategy.run` makes the memo; within one run the DB is the same object;
never shared ambient state). A schedule fork keys on the minted pool identity (`Fork.pool_id` — the deploy identity
plus the knob / hint / pin discriminators it excludes) plus the node's blocklist content, so N same-shape kernels
score once and the rest replay by descending the lazy tree to the one matching leaf (`_find_decided_leaf`, through
the same `Fork.admits` — an O(path) descent). A kernel-set fork keys on its domain (one kernel meets its placement,
layout and split forks in turn), the root's exact variant, its sizes, the live pins and the cuts retired at its node,
and replays onto the offered arm with the kept receipt, or, where the ballot offers no such leaf (a recurrence's cut of
its steps), onto the arm that takes it (`pins.spelled_arm`), so no ballot is ranked again. A retry is a different key only where it blocked something, and decides again there alone; an `unranked` node
of the last resolve takes nothing from the memo, which holds the prior's pick there.

**Every deploy pick breaks ties by candidate content, never enumeration order.** The model can score many
same-featurized siblings identically (the offline `D_*` geometry doesn't separate an `f2x4` from an `f4x2` fragment or
the `bk` variants — 8 exact ties at the gemma-4 m16 mlp_down/o_proj forks), and one measured row / one golden prefix
can match several offered candidates. Every tier therefore resolves its ties through `knob.canonical_row_key` (the
sorted tuning-knob rendering): the model argmin (`Prior.pick` and the greedy fallback), the measured-evidence
argmin, and the golden realization pick. An order-broken tie is a per-boot coin flip — leaf order
can shift across processes — and shipped the 2026-07 RTX 5090 gemma-4 image with a bimodal boot-time cubin set
across boots.
Rendered bytes are pinned across fresh interpreters by `test_source_determinism.py`.

**The kernel set is decided first, then each kernel's schedule.** A kernel-set fork — a cut, a split, a layout —
is decided from what its arms are: a measured arm, else the placement prior over the kernels each arm leaves, else
the first arm (Part 3). No arm is scheduled to price it, so the two kinds of decision never meet: the pieces an arm
mints are brand-new kernels, and each gets its schedule at its own schedule fork, from its own pool, like any other
kernel. A pipeline that ends between `tile/cut` and `tile/schedule` (`compile --passes dolftp`) therefore decides
its cuts exactly as a full compile does, and schedules nothing. **No arm is withheld to keep a kernel set
unchanged.** A retired cut withdraws ONE splice — the blocklisted decision identity at that node — and the fork is
decided again over what remains.

**Evidence joins on the kernel's exact identity and the context, and no feature takes part.** A measured row describes a
candidate when it was measured on the candidate's kernel: the index (`SearchDB`) is keyed by exact identity for
the evidence pick (tune DB rows and golden rows alike) and for the disqualification tier, and a fork asks for the rows
of its own kernel (`wire.kernel_identity`), or of the stored kernel that is its kernel in another spelling (below). So a
featurizer change cannot disable a measured read, distinct bodies with equal histograms never exchange schedules, and a
piece a cut mints never reads its parent's rows. The index spans the deploy's own context key — one regime, one key, one
lane — and the pick is the plain argmin over the matching measured rows.

**Which stored kernel a live one is, the key decides** (`SearchDB.same_as`). The exact identity is a key of a kernel's
text, so one kernel written in two ways has two. A kernel the DB holds no row of is asked for among the stored kernels
with its key (`KernelKey`, the `emmy_ir.labelled_key` of its body), which follows no spelling and no name. The key is
a text that says what the kernel stores. The `key` column holds a hash of it, which finds the rows that may have it,
and `key_text` holds the text, which decides. The key comes with a label for each buffer and an order of the named
sizes: buffers of one label are one buffer, and sizes at one place are one size. The matched buffers have to have one
type and shape, compared by label.

How much of the stored kernel's evidence applies depends on the order of its body (`Same.in_order`). Where the buffers
fill the same roles, all of it does, at the live kernel's sizes under the stored kernel's names: a schedule row names
buffers by role and places by the order of the body, so it applies as spelled. Where they fill other roles, a place such
as `TILE@map.1/inner` may be another fold, so no schedule row is read, and neither is a split or a layout. A row whose
keys name no place is left out too, since the one place it means is found by the order as well. A cut is named by the
key (`passes/ARCHITECTURE.md`) and means one cut on both, so the cuts are read, each at the sum of its stored pieces'
prices. Where one is priced, the time the stored kernel ran whole in is read beside it (`SearchDB.whole_time`), as the
price of keeping the kernel whole and never as a schedule. A compile then takes such a cut on evidence, and the forks of
the pieces it mints ask for their own rows under the same rule: a piece in another order than the stored one takes a
schedule by the prior.

Of several stored kernels of one key, one in the live kernel's order goes first, then one that holds a decision.
Nothing is taken for a kernel with no key, or for one with a buffer that no stored cell depends on, which has no
label. Each outcome is counted (`SearchDB.matched`) and logged. A live kernel's key is computed once per DB object.

**Retries are decide-wrappers over a deterministic re-resolve** — every other choice replays identically (cheap
non-chronological backtracking, no snapshots). A fragment kernel's refused row blocklists at that piece's own schedule
fork, so the route of several seams replays while the piece re-ranks, across as many retries as the piece has rows. Only once
no row of it binds is a structural pick retired, and only one: the cut that minted the piece (the trace's `Decision`
records the ids a splice minted), blocklisted by its decision identity at its own fork, where the decide withdraws
that splice and decides the fork again over the remaining arms with the same evidence — so a disqualified fused side
keeps losing, and the fused root returns only when every cut above the piece has been retired in turn. The
retirement is logged at WARNING with the rejection reason.

**Greedy validity fallback.** The whole greedy retry orchestration is search policy, owned by
`strategy/greedy.GreedyStrategy` — `Pipeline.run` is a thin entry point delegating to it. The prior ranks by
predicted latency, which can rank a tile that fails `validate(ctx)` (smem / thread budget) first, and greedy
benches nothing, so it cannot find out by trying. So when a deterministic compile leaves a node un-lowered, the
strategy blocklists the `tile_identity` of the pick the resolve made at that node — read off the trace, never off
the terminal node's own knob row, which a later pass may stamp with a knob no schedule leaf spells — and
re-resolves: `greedy_decide(blocked=…)` drops the matching leaf and picks the next-best. This is
bounded by `_MAX_GREEDY_RETRIES`.
When the retry budget runs out, or the retries have nothing left to block, with the node still un-lowered (a prior
can rank many over-budget tiles above the first in-budget one), the strategy takes one last **emission-order resolve**
(`greedy_decide(blocked=…, unranked=…)`): at the nodes still un-lowered it ignores the prior whose extrapolation
caused the overflow, while every other schedule fork keeps its prior-ranked pick, so one stuck kernel cannot take
the whole program to emission order. Emission order there is the first leaf the enumeration produces that the
blocklist does not list, so the fallback never re-picks a leaf a retry already refused; the measured arms still
decide the kernel-set forks they spell. It is a validity fallback,
not a quality one — it makes no claim about the speed of what it lands on, and the enumeration promises it no
particular leaf. When that leaf leaves the node un-lowered too, `_raise_on_unlowered` fires the loud `LoweringError`.

What counts as un-lowered depends on how far the pipeline runs (`Pipeline.lowers_to_cuda`). A pipeline that reaches
the final lowering pass promises a graph of `CudaOp`, so **every** surviving `TileOp` / `LoopOp` is stranded, whether
or not a rule recorded a rejection for it — a materializer that declines a row with a plain `RuleSkipped`, or a rule
that never matched, strands the node while recording nothing, and used to escape all three fallbacks above and leave
a half-lowered graph the compile reported as a success. A truncated pipeline terminates in an earlier dialect by
design, so there only a node with a recorded rejection counts.

## Part 5: Recording evidence

Nothing in this package benchmarks on its own initiative. A measurement is taken by `run --bench`, and it reaches
the next compile as a `perf` row of the tune DB. Every writer records in the deployable regime — the precision
decisions `compile` / `run` / `serve` use — so a recorded latency is the deployed latency and no store carries a per-regime lane (Part 3).

- **`run --bench`** records every clean pinned row (a golden row, an `--ab` row) and the greedy pick's own isolated
  re-bench, one `kernel` + `perf` row per benched kernel (`bench_record.persist_kernel_perf`), so a replayed golden
  and a hand pin are indistinguishable to the evidence pick. A failed bench records the `bench_fail` row of the
  kernel the failure names (`bench_record.persist_bench_failure`) and nothing for the innocent kernels; a
  compile-budget overrun records nothing (Part 6 has the blame rule). `--no-record-evidence` turns the recording
  off, and a row that failed one of Part 7's integrity gates is never recorded. A `run --golden PATH` bench also
  records each kernel-set decision the greedy compile took as a `routing` row (`inventory.record_measured_routing`).
  It records a decision only when the same bench measured each piece; a piece that is itself cut again counts as
  measured when the decision that cuts it is recorded too. A decision has no time of its own; it is priced from its
  pieces' rows. So a decision with an unmeasured piece is skipped, and the run prints why and how many decisions it
  stored as routing rows. These rows price a nested cut (a cut one of whose pieces is cut again), whose piece cut again
  never runs as a kernel, so a strict `--record-greedy` run with the same tune DB can take that cut with no pinned
  decisions or schedules.
- **`run --golden PATH --bench --record`** writes the measurement into the working golden as well, onto the row it
  measured by exact name, pins and knobs. **`--record-greedy`** writes the kernel set the greedy pick took — the
  kernels, one routing row per kernel-set decision, one measured row per kernel (Part 7). Either row is evidence
  wherever the file is in scope.
- **The golden import** (`golden.evidence.evidence_db`) files the golden rows in scope into the tune DB, once per
  golden digest, before a compile picks (Part 3). That is how a row recorded on one card reaches every compile on that
  card.

All bench timings are **CUDA-graph-captured** by default (pure GPU time). A `perf` row keeps the median of its
timed launches and nothing else of them.

**One measurement regime.** A search ranks candidates by the code a deploy runs, never by a cheaper proxy build: a
proxy's error lies along the axes being tuned. ptxas assembles every kernel one way, and no context, feature or `perf`
row names an optimization level.

`run --bench --tune N` searches one kernel's schedule space on the card (`search/autotune.py`): the prior's best rows
first, then the rows Bayesian optimization expects to improve most, each benched as an `--ab` row and written as rows
of this same DB.

**A program's tune measures kernel sets through their pieces.** A kernel-set arm has no time of its own, and a piece
benched once, at the schedule the prior guessed, prices its arm at that guess: a merged piece whose tuned schedule
runs in 9 us lost at 60 to 500 us, so the kernel set that merges it lost before anyone tuned it. A tune of a program of
several kernels therefore tunes kernels, never sets (`autotune.kernel_set`, driven by `run`): each kernel of the
kernel set the greedy compile takes, alone, then the kernels each untaken arm of each fork that compile met leaves —
the arm taken on the fork's kernel alone, its pieces deciding their own forks as a deploy would — with every decision
whose pieces hold rows stored as a routing row. Before those it times the kernel set the priors take with nothing
measured (`kernel_set(measured=False)`), the one way a stored set that few schedules were tried for meets another set
as a whole. Nothing new decides: the compile that follows reads those rows at
the same forks through the same measured pick (Part 3), and an arm with an unmeasured piece stays off the measured
ballot. The arms are ranked by the placement prior (`policy/greedy.kernel_set_ranking`, the ranking whose first is
the greedy pick), which only orders what is measured first and bounds how many arms a fork has measured; it prices
nothing. A kernel alone is the slice of the live graph at its fork (`slice.KernelAlone`), so its rows land
under the identity the whole program's compile asks for. The search is local: arms one decision off the compiled
kernel set, round after round while the set changes.

## Part 6: Persistence and keys

This Part is about what survives a process: which identity a row is keyed by, which table it lands in, and how a live
store becomes a reproducible snapshot. Read the keying map before adding any cache or column.

### The keying map: two identities

Everything the `search` package stores or replays is keyed by one of TWO identities — when adding a cache or table,
pick one; don't invent a third:

- **Variant identity = `(context, kernel, knobs)`** — anything *predictive or replayable*. A prior is a pure function
  of it: `Featurizer.features(kernel, knobs)` joins the context's `H_*` features, the kernel's `S_*` stamps
  (`features.stamps`: a stmt/op histogram, loop extents and operand dtypes) and the knob row (tuning knobs encode by
  type, `MMA` expands to atom props). The knob row holds decisions only; every fact about the kernel is computed
  from the kernel.
- **Measurement identity = the kernel's exact identity, the sizes it was benched at and its knobs**, under the card and
  the regime — ground truth about *materialized kernels*: `perf` rows and the kernels a routing row names. The exact
  identity (`identity_key(with_io=True)`) keys the `kernel` table too.

### Kernel facts are computed, never stored

A source of truth holds inputs only, and anything computed from them is computed where it is read. The sources of
truth are an op (its body, its io, and the decisions on `op.knobs`), a golden file and a corpus case (the Loop IR,
the decisions, the measurements). What is computed:

- **The kernel of an op** is the tile its schedule fork was offered: the nearest unscheduled `TileOp` on the op's
  `source` chain (`wire.kernel_tile`). A schedule that realizes the kernel through another term (the kernel launched once a
  step) does not change which tile that is, so a scheduled tile and the `KernelOp` and `CudaOp` lowered from
  it name the same kernel.
- **Its exact identity** is that tile's (`wire.kernel_identity`) — the one key measured evidence joins on: a `perf`
  row, a routing row, a fork's offer and a golden's stored kernel name one kernel alike.
- **Its name** is `k_` and the first 12 hex digits of that identity (`wire.kernel_name`, a property of every loop,
  tile and kernel op): every kernel of one identity has one name, and two identities have two. An op no tile stands
  behind is named by its own exact identity, a bodiless placeholder by a digest of the op. A name is never stored —
  not on an op, in a golden or in the tune DB — and says nothing about the ops a kernel realizes: that provenance is a
  graph fact (a golden's `origins`).
- **Its `S_*` stamps** are `features.stamps(op)`: `structure_features` of the body the identity digests — the tile's
  derived `loop_body`, or a loop op's own body where no tile stands behind it — with each recurrence stored in place
  and the operand dtypes read off the kernel's own io, memoized on the kernel. The identity keeps a state's step in a
  subroutine; read as one call, a state kernel would show no load, no reduction and one statement of work per cell.
- **Warp eligibility** is the classic scheduling problem's answer on that kernel (`Featurizer.warp_eligible`), asked
  when a schedule row is featurized and emitted there as the column `S_warp_eligible`. A placement arm gets none.
- **The launch of a schedule row with a tile** — its blocks, the threads of one, the blocks a sum is split over — is read
  off the axes the kernel's grid binds and the row, once for the whole kernel. The other `D_*` columns are sums over the
  nodes that carry a schedule; summed the same way, a node with no tile would count a block for every output cell beside
  the tiled one's. A row that tiles nothing keeps the sums. A placement arm has no such row, and its split's occupancy is
  counted from the cells of the output alone.

A cache may hold a computed value under a version, and is re-created when stale: the tune DB's `kernel` key (below),
a dataset (its format version and `feat_ver`), the weights (`feat_ver`), a memo on an immutable kernel. Nothing
writes a computed value into a source of truth: `tests/architecture/test_layering.py` pins the golden field lists,
and `tests/compiler/pipeline/test_strategies.py` checks that every knob on every op of a lowered program is a
registered decision knob.

### Measured evidence is read from a DB instance

`SearchDB` is the one representation of what was measured: the kernels, the decisions that minted them and their
measurements, in one schema, whichever instance holds them — the tune DB, a dataset DB, an in-memory one. Every
reader asks an instance through `SearchDB`'s methods: the pick (`measured`, `failed`, `priced_arms`), a serving
pack's key (`evidence_digest`), the candidate build (`measured`), the export (`iter_perf_rows`, `iter_taken`). The
join on a kernel's exact identity, its sizes, the card and the regime, the rule for which of two rows stands, and the
price of a kernel-set decision are each written once, there.

A golden-shaped file — a golden, a candidate file — is how rows are kept in the repository and exchanged. It enters
an instance through the one importer (`golden/evidence.py`); a record run writes its file from the kernels and the
timings of its own bench, and a candidate build from the rows a tune DB holds. Nothing else reads a file's rows as
evidence:

- **A reader that needs a file's measurements imports the file and queries the instance.** It never groups rows by
  identity, sizes or regime itself.
- **Nothing keeps the rows in a second structure beside the tables.** A pick asks per kernel; a dictionary of every
  row, kept fresh by the file's times, is a second evidence index with its own staleness.
- **A new question about measurements is a `SearchDB` method**, never a walk of documents.
- **A file is read directly only for what it alone holds**: its traced programs; its row names, pins and notes, by
  which a command lists, replays or benches a row; and its own upkeep (`check`, `restamp`, `realize`, a record's
  write-back, the rows a candidate file already holds).

`tests/architecture/test_layering.py` pins the modules that read a measurement off a file's row, and holds the
compile path to the DB alone: a new reader there is one going around it.

### Search persistence: the tables on disk
 **`SearchDB`** (`db.py`) is a SQLite store — one schema in several instances. The tune DB (`EMMY_TUNE_DB`) is what
a compile reads and `run --bench` writes — a compile creates it on first use and imports the golden rows in scope
into it before
it picks (`golden/evidence.py`); a dataset DB (the file `emmy db … --db PATH` names) holds the same tables filled by
`emmy db import`, and is what the measurement-data readers read, so an import there can never change a deploy. The
tables hold compilable kernels, the decisions that minted them, and measurements of them — nothing else.

- **`kernel`** — one row per kernel, keyed by its exact identity: its Loop IR wire (`wire.kernel_wire` — the one-node
  program of the loop body the kernel was formed from, bound to its own buffers) and `formed`. The key
  is the one computed value the DB holds: a cache key, computed from the wire by whoever writes the row (a bench off
  its live kernel, an import off a golden's stored one) and valid under the DB's version (below). Nothing else
  computed from a kernel is stored — its `S_*` stamps are computed from the wire where a row is featurized. The
  lowering passes take a formed kernel's wire back to the kernel — the lift and the twist give the same tile, so the
  same exact identity and stamps are computed from it (`tests/compiler/ir/test_kernel_wire.py` holds every kind of
  kernel the corpus mints to it) — which is what an export lowers again. A piece carved from a twisted tree (an attention
  cut or split piece) is formed from no loop op: the lift does not take its derived body back, so its row keeps that
  body, `formed` false — a loop op over it has the kernel's identity and stamps as it stands — and only its parent's
  program reaches it. The fused kernel of a slice and a piece a cut or a split minted are rows alike, so the same
  kernel reached from two parents has one definition — what a candidate pool enumerates from. A kernel wire enters
  the LOWERING passes, never the Loop passes, which normalize a size-one axis away and mint another kernel.
- **`context`** — one row per backend, card and regime: the card (`Context.hardware_id`, the PCIe product name — two
  SKUs off one die, H100 and H200, RTX 5090 and RTX PRO 6000, share a compute capability, and without it their rows
  would overwrite each other), the target as the backend spells it (`sm_120`; on the CPU backend, LLVM's name for
  the host CPU, with the card its product name and thread count — `Context.for_cpu`), every effective precision
  decision, and `cold_cache`. Independent overrides of the `FAST_MATH` umbrella partition evidence like any other
  decision. The context captures these
  inputs before compilation; A/B recording reconstructs it inside each row's replay-pin scope. Omitted independent pins
  inherit the recorded umbrella.
  Publishing a recorded regime spells those effective defaults explicitly, so ambient overrides cannot leak in;
  equivalent omitted and explicit defaults share one regime without rewriting the stored row's pins.
  Cold measurements evict L2 and the instruction caches before each timed launch. The replayable `COLD_CACHE` golden input pin carries that
  regime through import and export; an omitted pin means hot. Neither regime prices the other's rows.
  The regime knobs are one tuple, `space.REGIME_KNOBS` — the precision-trading family and `COLD_CACHE` — and every
  reader of a regime iterates it through `space.regime_pins`: the live-regime test (`evidence.regime_live`), the
  pins a record writes (`pins.measured_regime_pins`), the dataset's `REGIME_PINS`, and the context a recorded row is
  filed under (`Context.from_target(precision=pins)`). A knob a row omits reads as its default — a precision knob
  the recorded umbrella, the cache knob hot; no reader names one of them on its own.
- **A knob row is a text column** (`db.row_text`: the knobs as strings, since a knob's value is its spelling, keys
  sorted), which is also its key. A `perf` row's `schedule` is the in-kernel choices a leaf kernel was measured
  with, never a placement knob: a `PLACE` key or a cross-CTA `REDUCE` half is refused as a measurement. A
  `routing` or `taken` row's `arm` is the kernel-set decision a cut arm spells, with one key per seam actually cut.
- **`routing`** — one row per PIECE of one decision on one parent, in the fragment's order: the parent's exact
  identity, the arm, the position and the piece's exact identity, resolved after the splice, when a piece's
  buffers are bound and its identity is the one the assembled route runs (`inventory.record_routing`, from the
  `KernelInventory` splice watcher a record run composes in), and the `source` that stored it: `measured` for a
  bench here, which no import takes over, else the golden scope or file it was imported from, which goes when no
  context holds that scope any more. A piece with forks of its own is the parent of further rows. A decision has no
  measurement of its own: its price on a context is the sum of its pieces' fastest rows there, all-or-nothing
  (`SearchDB.priced_arms`), which is what the deploy pick reads.
- **`perf`** — one measurement per compilable kernel variant per context, keyed `(context, kernel, bindings,
  schedule)`: the sizes a dynamic kernel's symbolic dims were benched at (`bindings`, `{}` for a static kernel — the
  identity ignores the hint, so without them one kernel at two sizes would be one row), then `status`, the median
  of its timed launches (`us`), a `bench_fail` row's `error` and `source` (`measured`; `golden:<digest>` or
  `tune:<digest>` for an imported row — the digest of the golden scope or file, or of the tune DB, it came from, which
  is how a re-recorded golden's rows are told from the current file's and let go). The row written last wins: a schedule
  benched again takes the new number, faster or slower. Three rows are never replaced: a row measured here by an
  import, a golden file's row by a tune DB's (the golden readers read `golden:` rows alone, so a tune repeating a
  golden's schedule would otherwise take the pool out of the fit), and an `ok` row by a later failure. Failed rows ARE
  recorded — the next compile disqualifies that arm instead of failing the same way again; a config whose **compile**
  ran past its budget is not recorded at all, since a stored row would make it a permanent cache hit that is never
  re-benched (see the two bench budgets in `backend/cuda/ARCHITECTURE.md`). No route rows, no whole-slice totals, no kernel-set verdicts.
- **`constant`** — one row per constant input a golden file's program binds on a target kernel at one set of sizes,
  keyed `(source, kernel, bindings, name)`, holding the constant's wire. `emmy db import` copies them out of the
  file's traced programs (`golden.evidence.import_constants`, through `GoldenFile.executable`, at the sizes the
  file's rows reach the target) and the placement export reads them back by the pool's source, kernel and sizes
  (Part 8). A wire the file holds, not a fact computed from the kernel; a compile never writes or reads the table.
- **`source`** — one row per import the instance holds: a golden-shaped file `emmy db import` read, whatever became
  of its rows, or the golden scope a compile imported under one context. An import asks it before it reads a file
  again, so a file or a scope none of whose rows is a measurement is still read once.

Readers see a FLAT `PerfRow` — the context's columns, the kernel named by its exact identity (`PerfRow.kernel`),
the sizes, and `knobs`, the schedule row alone. A reader that needs the kernel's features lifts its stored definition
(`admission.kernel_ops`: `KernelDef.op` at the row's sizes) and computes them; the joins live in `db.py` and nowhere
else.

**Nothing migrates.** A file whose tables have other columns than the DDL was written by another emmy: a writer open
re-creates EVERY table empty (dropping one would orphan the rows that reference it) — the rows are regenerable
(re-bench, or `emmy db import --fresh`) — and a read-only open refuses the file. Foreign keys are enforced on every
connection. The same holds for what a `kernel` row holds computed, its exact identity and its key with the text, the
labels and the order of sizes behind it: `PRAGMA user_version` (`db.VERSION`) names the wire and the two computations
the rows were written under, and a file under another version is re-created the same way. Bump it when any of them
changes — `tests/compiler/pipeline/search/db/test_db.py` pins a few identities and goes red when the computation moves.

**Drift checks** (`emmy db check`, `SearchDB.drift`). A tune DB is a cache: a row the current code disagrees with
is re-benched or re-imported, never patched, so the checks are the cheap ones over the tables themselves: every row
names the rows it references and every CUDA context names a registry card. Nothing decodes a stored wire here.

**What a dataset reads of an instance** (`db/admission.py`, `db/export.py`). A DB instance holds every row a bench
wrote, the failed and the implausible among them, so the readers of the measurement data share one admission rule and
one way in.

- **What is admitted** is `admission_reason(row, shape)`'s call, `shape` being the stamps of the row's kernel,
  computed from its stored definition (`admission.kernel_ops`): an `ok` row on a card the GPU registry knows whose
  kernel still lowers (one that does not is dropped as a stale kernel), that passes the two physical-plausibility
  checks (`implausible_value_reason` and `impossible_kernel_reason`). The effective precision decisions and cache mode define its regime (`regime_of`),
  including independent overrides. A failed bench is not a measurement (the tune DB keeps it). The golden pools and
  `measured_groups` apply the same filter and key their pools by regime.
- **A source's identity is its bytes.** `emmy db import` files a source's rows under its kind and digest —
  `golden:<sha256[:12]>` for a golden file, `tune:<sha256[:12]>` for a tune DB (`golden.evidence.file_source`) — so
  a report over an instance names the exact sources it was computed over, and naming one again is a no-op. A held
  source is a fact of its own (the `source` table, written by the import whatever became of the rows), so a golden
  none of whose rows is a measurement — a restamped one keeps its schedules and loses its microseconds — is held and
  simply contributes no row.
- **Importing goes row for row.** `emmy db import` reads the golden files and tune DBs named on its command line, or
  every hardware golden (`--repository`: the priors' training set, which a recipe golden's rows join only once
  promoted into the card's hardware golden — README, "Fit the priors"); nothing by default. A golden file goes to the golden importer
  (`golden.evidence.import_file`) once per regime it holds: `record_kernel`, `record_routing`, `record_perf`, each
  under the exact identity computed from the stored kernel's Loop IR, then `record_constants` for each target the
  rows reach. A stored kernel whose body no longer lowers is skipped with a warning, with its rows; a stale file is
  a restamp, not an import option. A tune DB is an instance of the same schema, so the rows it measured itself are
  copied under the keys it holds them by (`SearchDB.import_measured`); a row it imported from a golden file is the
  file's and stays behind. A golden file's rows become, through `emmy db export`, the golden pools `emmy fit` and
  `eval prior` read, and a tune DB's the measured pools of `eval prior --pools measured` (Part 8); a compile never
  reads this instance, and the tune DB imports the goldens on its own.
- **The candidate files** (`search/candidates`, one file per hardware golden under its `records/`) hold measured
  schedules that are not the best known one, for the groups the hardware golden holds: a group is filled to a count
  set by the size of its kernel's schedule space (`candidates.target`: 3 at ten schedules or fewer, 10 at a million or
  more, by the logarithm between; the size is the bound the schedule fork declares, `Fork.pool_bound`, and only a
  space of at most 64 schedules is walked, to ask its group for no more than it holds). A file is in the golden file
  format and copies its golden's programs, kernels and decisions; its rows are the candidates alone, and join the
  golden's rows on the kernel's exact identity, the sizes and the regime. A candidate is never a schedule its golden
  holds: two rows are one schedule when they agree on every knob that is not at its default or OFF value and is no
  regime knob, each read as its knob parses it, since a tune's row spells every knob its kernel carries and a golden
  row only what its record pinned (`db.schedule_of`). A record's write-back asks the same question of the row it
  replaces, beside the kernel, the sizes and the regime its pins name.
  `candidates.build` fills a file from the DB instance the card's tunes wrote (`SearchDB.measured`, the group's
  kernel on the card, in its regime and at its sizes) and keeps the rows it already holds. It is not a repository
  golden: no compile, import, fit or gate reads it. The schedule export reads it when `--candidates` names it, to
  label each golden pool's negatives (Part 8). It restamps as its golden does, and a change to a
  hardware golden is followed by a build, which copies the golden's tables again.

**Recording benches** is Part 5's subject: a `run --bench` that benched rows with hand-forced knob values (golden or
`--ab` rows) records each clean measurement — plus the greedy pick, through its comparable `greedy (isolated)`
re-bench — per kernel through `bench_record.persist_kernel_perf`, so a replayed golden and a hand-pinned row are
indistinguishable to the evidence pick. Rows that were flagged (a pin that did not match, a wrong answer) and
anything from the `--ir` path are never recorded.

**A failure blames one kernel** (`bench_record.persist_bench_failure`, the one writer for a failed bench, which `run
--bench`'s greedy row comes through). A kernel whose row is a `bench_fail` fails every graph it is in — its identity
is its PTX and launch geometry, the same bytes wherever it appears — so a failure is recorded only
against the kernel the failure names — the watchdog's hang, or ptxas's refusal of a kernel's PTX — and the innocent
kernels stay rowless; the name is read off the message text, since the exception class does not cross the worker
pipe, and with the quote `repr` escapes when the message also holds a `"`. A failure that names no kernel in a
multi-kernel graph — a wall kill — blames none of them and records nothing: the DB holds measurements of kernels and
nothing else.

## Part 7: Golden files and the A/B integrity gates

Hardware goldens under `search/golden/records/` hold standalone operations and programs derived from models, one
file per exact GPU. Extend that file with missing cases, storing each kernel once and preserving existing
measurements. Retain the selected routing graph and measured descendants, with parent decisions before children.
Experiment records stay in place; only accepted routes join the hardware corpus.

A golden file is a card's measurements in the tune DB's shape. It serves four purposes: measured evidence for the
greedy compile (Part 3), pinned measurement (`run --golden PATH --realization NAME --bench`, `--ab`), training data for
the offline prior, and a regression reference. This Part covers the file, what a record run writes into it, the
restamp that keeps it current, and the checks that keep the A/B honest.

**The file is the DB's shape.** `golden/format.py` declares it as `GoldenFile`: the card and model; `programs`, the
traced Torch IR programs the targets were lowered from (provenance: the Torch twin a bench compares against, and what
a record run re-compiles); `kernels`, one `Kernel` per kernel — its definition (`dataset.KernelDef`: the standalone
Loop IR body and `formed`), plus, for a target, the traced program it came from
(`traced`), the ops it computes whole (`origins`) and the sizes that specialized it (`bindings`); `routing`, the
`RoutingRow` of every kernel-set decision — the parent, the arm, the pieces it minted; and `rows`, one `Row` per
`perf` row — the kernel, the sizes its symbolic dims were benched at, the input regime (`pins`), the
schedule row (`knobs`), the measurement, and a `name` a command selects it by. A piece a decision minted has no
program of its own: a routing row reaches it from its parent (`GoldenFile.path_to`). A target that a bigger target's
decisions mint too is still a target: its name runs its own program. A row with no measurement is a
proposal, not evidence; a row with no schedule is a target that has only been traced. Every object writes its own
wire (`emmy/compiler/wire.py`: one mixin, one walker, a field at its default omitted), `GoldenFile.check` holds the
cross-object rules (every reference resolves to one kernel, a row spells a schedule and never a kernel-set
decision, a repository golden names its card and measures with a reference), `load` / `dump` read and write a file
through it, and `edit` is the one locked read-modify-write every record run goes through. The dump writes a header key
per line with `gpu_name` alone on the first (a card-scoped reader skips a foreign file off that line), an entry per
line in each table, and inside an entry a graph's nodes, a body's statements and a row's fields a line each — a body
as a list of its lines, joined back on load — so a diff lands on the node, statement or knob that changed.

**The file stores inputs only.** A stored kernel has no identity, no name and no stamps beside its Loop IR. Rows
(`kernel`), routing rows (`parent`, `children`) and latencies (`kernels`) point at a kernel by its position in the
file's kernel list. In memory each `Kernel` carries a `ref` handle that never travels: its position when the file is
read, a fresh number for a kernel added since, and its position again when the file is written. The exact identity is
computed from the wire when something asks (`KernelDef.exact_identity`, through `KernelDef.op`: a formed kernel's
body goes through `tile/lift`; a kernel formed from no loop op stores its derived body, and a loop op over it has the
kernel's identity as it stands), and the name from the identity (`KernelDef.name`); `GoldenFile.identities` gives
every kernel's by `ref` — which only an import, a restamp or a record asks. `run --golden PATH --kernel NAME` selects a
kernel by its computed name, exact or else a unique substring. A stored kernel whose body the compiler no longer takes back has no identity: a stale kernel, whose rows are no evidence.
`tests/architecture/test_layering.py` pins the field lists, so a new field is an input or it does not go in the file.

**Isolating a recorded kernel preserves its identity.** A formed kernel's stored body runs on its own. A derived
piece is reached through its parent and recorded decisions: `golden.restamp.isolated_program` shares the restamp's
route replay, then uses the existing single-node slice of the exact live TileOp. Every decision and its children
must replay unchanged, and exactly one live kernel must match the requested identity. Missing or stale routes are
refused. Isolation takes the piece before replay keeps it whole, so its own cut, layout and split choices stay open;
receipts inherited when its parent created it remain intact. The slice keeps constants and makes other kernels'
outputs inputs; no derived Tile IR is persisted and no normalization or fusion rule changes for isolation.

**Repository goldens are the entire compatibility boundary.** The file carries no format version. When its layout or
the IR's wire changes, regenerate every repository golden in the same change; the checked-in corpus staying loadable is
the compatibility gate. `emmy trace` writes a working golden: every kernel a program lowers to at the card's context,
and one unmeasured row per kernel and template (`golden.working.inventory`); a template with sizes specializes the
program first, since a kernel at a size is a kernel of its own.

**A record run writes the measured kernel set.** `run --golden PATH --realization NAME --bench --record-greedy`
(`golden.record_greedy_pick`) writes the kernel set the greedy compile picked: the kernels it minted, one routing row
per kernel-set decision the splice watcher reported (`search/inventory.py`), and one measured row per CUDA kernel —
the tile kernel it lowered from, its realized schedule and later storage choices, its own isolated launch timing —
under the seed row's input regime — the seed's pins name the realization and its precision regime, a gate it leaves
open is the compile's own, and the cache mode is the measurement's (`pins.measured_regime_pins`) — and the greedy
comparison row as `same-input-greedy` reference. The isolated median and reference timing come from
that invocation. The DB can retain a faster historical median; it is not substituted beside the current reference.
A row of the same kernel, sizes, regime and schedule
takes the new timings. Matching includes later decisions and ignores only declared OFF defaults; precision pins
compare by their effective regime, so recording fills an existing proposal while preserving its name and stored
pin spelling. Recorded this way, a strict-evidence compile picks the same kernel set again from the file's rows alone
(no tune DB, no prior). A routing row the unpinned cut pass does not take again is
refused before anything is written, since the next restamp would drop it. A cut of several seams leaves its children
open, so a cut pinned on one of them by its name (`PLACE@k_<hash>/<seam>`) records as a later decision on that child.
The pin spells the child's own seams after its name; the child's name
is read off a dump or a first compile. The strict record needs rows for the pieces
that cut mints — a piece's cross-CTA split fork refuses with none — so the child is benched first under the pin
alone (`run --golden PATH --kernel CHILD --bench` with `EMMY_KNOBS=PLACE@<child>=cut` at the tune standard, which writes its
routing row and its pieces' rows into the tune DB); the strict whole-target record then takes the cut from those rows
with no pin. The isolated record of a named row (`--kernel CHILD --realization ROW`) pins the row's kernel whole, so it
takes no hand `PLACE` pin. A kernel pin whose site names none of the child's seams decides nothing, and the audit
answers with the seams it offers. Each measured row
carries `tried`: the schedules of its kernel the tune DB held at its sizes and regime on the card
(`bench_record.measured_schedules`) —
the search behind the row, which nothing else in the file can tell, and which goes with the measurement when a restamp
demotes the row. `--record` writes a row's per-card latencies (`golden.record_latency`), the corpus's ratchet. A record
run requests `torch.compile`, and `--record-greedy` writes the same block onto the seed row: the whole pick's time
beside `torch.compile` and eager, the number `emmy golden list` reads a gap against `torch.compile` from. Each latency
names the kernel set it timed, by position in the file: `--record-greedy` the seed's target, every kernel its
decisions name and every kernel that ran; `--record` the row's target and every piece the file's decisions reach from
it. That set is what a restamp holds the timing to, and what `--pin-route` pins for a timed row that benches as no
pinned row. A route replays as pins on names: each recorded decision becomes a pin on its parent's name, computed
from the parent's stored body — `PLACE@<parent>/<seam>` for a cut (a bare `PLACE` as `PLACE@<parent>`),
`REDUCE@<parent>` for a split. A file stores
one kernel per identity, so a re-record that reaches a stored kernel by another route leaves it the child of two
decisions; the pin takes the route whose parent and children all lie in the timed set, never another route that
mints the same kernel. An isolated
`--kernel KERNEL --realization NAME --record-greedy` refreshes only the selected kernel's measurement; its timing cannot
stand for the target and never writes that latency block. A latency whose run did not pass the strict check holds
how far beyond it the run was (`beyond_strict`: the mean and the largest error over eager's, or the share of inner
4-bit codes off), a measurement like the time, which a restamp clears with it. A row's `note` is free text a person writes about it, never
a label computed from the numbers. Both writers refuse a canonical path:
a re-record works on a copy.

**One builder writes every kernel entry.** `golden.definition` builds every entry — a trace inventory's, a record
run's, a restamp's — from the tile kernel through `bench_record.kernel_row`, so a kernel recorded off a compiled
program and the same kernel re-derived from its program are one entry.

**The restamp keeps a file current, and a current file is one the restamp leaves unchanged.** `golden.restamp`
lowers every traced program afresh (`lift_targets`: the loop passes and the lift, at the kernel's sizes), matches each
target kernel to a fresh one by the buffers it writes, and takes every kernel-set decision again on the fresh parent
(`mint`: the parent's body through the lift and the cut pass, each fork on a kernel the stored path decides taking
the arm its routing row spells through the same `pins.spelled_arm` the deploy reads a row with, the pieces read off the
splice watcher). The watcher matches fresh children to stored references by exact identity before replaying the
next decision; unmatched children pair in relative order for re-keying. A reordered child keeps its measured rows,
and a changed child identity cannot close its placement fork. Where the stored path has no decision,
the replay keeps the piece fused and takes the layouts the path recorded, so an earlier sibling cannot default to a
conflicting one. A kernel the path decides takes no layout but its own: one split first is split as it was recorded,
and a piece of it may read the weight another way. A reader fixed in the other layout still refuses the path. What it keeps is
decided per entry, never guessed: a kernel that kept its identity
keeps its entry, and its stored body where that is the fresh one up to its buffers' names (one identity can be minted
by several parents, each spelling the body's buffers its own way; an identity is of a body written out, so a stored
body that keeps other subroutines than the fresh one gives way to it, re-written, its rows as they are); one the fresh
lowering re-keys — the stored body and the fresh one are two kernels, their exact
identities, both computed now, differ — takes the fresh body in the stored entry's place; a piece two
decisions shared that one of them now mints as another kernel is re-pointed by that decision to the kernel of the
fresh identity (a stored one, or the fresh piece stored anew) while the decisions that still mint the stored kernel
keep it and its rows, whatever order the file lists them in (when none does, the decision replayed first keeps it,
re-keyed), and a piece that only
a decision outside the restamp's scope still reaches is carried through unchanged (a kernel no program of the file
reaches has no fresh lowering at all, and a restamp of the whole file stores it as a loop op reads it, re-written
where an older compiler stored another body); a target stands for the fresh
kernel that writes its outputs, re-keyed when that kernel writes more (targets the fresh lowering merges are one kernel,
stored once, their rows proposals on it); a target whose outputs took another name — the lift names the buffer a
recurrence is stored in after the recurrence — stands for the fresh kernel of its own exact identity and keeps its
body and rows; a target no fresh kernel writes all the outputs of, and none is under another name, is dropped with its
decisions and rows; the fresh kernels that write a split target's outputs, and every fresh kernel of a program no
stored target stands in, become targets with no row, so no traced program loses its kernels (one that holds some of
its kernels on purpose, as a realization case does, keeps just those);
a decision whose seams the fresh parent no longer offers is re-spelled by the values its stored pieces store, which
name the cut by their keys (`arm_of_pieces`), or, where they do not, when
another cut of the fresh parent — subroutines that store the stored workspaces' dtypes and sizes, output regions that
store the stored outputs — mints exactly its stored pieces (the pieces' identities, computed now from their stored
bodies, are what the decision cut; every combination of subroutines is tried, the seams the decision still names first,
and a cut of too many for that is found one workspace at a time; and a decision stores one workspace per subroutine it
cuts, so a write of its pieces beyond those is an output, whatever the piece calls it) — or, where the change
re-keyed a piece too, pieces that read the same target inputs and write outputs of the same dtypes and sizes, one to
one (a stored kernel the file holds for several places, the pieces of two projections of one shape or another
program's target, has the buffer names of one of them, so it counts by what it writes), at the seam that mints the
most stored pieces again, then the most pieces that load, apply and fold what a stored one does, and at none on a tie
between kernel sets (seams that mint one kernel set are one re-spelling, the first taken); a decision that keeps a
value mints no piece to find it by, so
each value the fresh parent can keep is tried in the place of a key it no longer offers, and the one that leaves the
stored kernel is the decision; a seam a re-keyed parent still offers but whose pieces are
neither the stored ones nor read and write as they do (a chain of single cuts peeling the projections off one kernel,
in another order) is re-spelled the same way — and is otherwise dropped with its pieces' rows, as is a decision the
fresh parent takes with another arm, or one that mints another number of pieces of a re-keyed parent. Of a parent that
kept its exact identity such a decision is the one it was, since a cut's name is of one value there: the pieces that
stand as they are stored keep their rows and the decisions on them, a new piece comes in with no row, and one that goes
takes its own rows along; a row whose kernel was re-keyed keeps its schedule and loses its measurement — a proposal,
no evidence until a record run on the card measures it again. A row's schedule is spelled as the offer spells the
kernel it builds (`ClassicScheduleCodec.canonical`: a value the kernel builder does not read takes the one the offer
keeps), and a key no registered knob declares is dropped; both keep the measurement, since the kernel is the one
measured. Rows on one measurement key — kernel, regime, sizes and schedule — are measurements of one kernel, whether
a re-spelling put them there or the file already held them, and the one a DB import leaves standing stays (the row
written last, a proposal never over a measurement). A whole-target latency is
cleared exactly when a kernel of the set it names is re-keyed or dropped, whichever row carries it; one written before
latencies named their set is filled once, with every kernel the file's decisions reach from its row's target, and
`GoldenFile.dump` refuses a latency naming no kernel, so no file keeps that shape. Unchanged isolated kernel
measurements survive. The file holds no identity or stamp to take, so a change to how identity is computed re-keys
nothing and costs no measurement.
Decisions are replayed by depth regardless of file order, a decision on a piece after every decision that mints it,
so a restamp of one program and of the whole file agree on whether that program's kernel set is current; surviving
routing entries retain their stored order.
`emmy golden check` reports what a restamp would change, `emmy golden restamp` writes it, the suite holds every
repository golden to "nothing" per traced program (`tests/compiler/pipeline/search/test_golden.py`), and the
check and the suite read the restamp's report beside the file: a kernel re-keyed under its own body leaves the file
equal (a golden stores no identity) while the compile meets an identity the file's rows are not keyed by. The
realization corpus's staleness test is the same restamp (`tests/compiler/realization/ARCHITECTURE.md`). Both are
GPU-free; the `refresh-golden` skill is the flow around them, including the record run a demoted row needs.
A row's time was measured on its kernel's code, and the identity is only what names the kernel. So a restamp given a
PTX baseline (`emmy golden restamp --ptx-baseline DIR`, the baseline written by `emmy golden realize --ptx DIR` on the
tree before the change) decides each time by the code (`restamp.carried`): every row of the restamped file is
compiled under its own schedule, and it keeps its measurement exactly when the instructions are the baseline's, byte
for byte with the comments left out, whether or not its kernel was re-keyed. A row whose code changed, or that no
longer realizes, becomes a proposal and is named. A change that re-spells kernels without changing what they compile
to then costs no measurement, and one that changes the code under an unchanged identity does not keep a stale one.
The baseline also says what each schedule key of a row's kernel names (`restamp.site_terms`): the kind of the site, the
length of its loop and the loads below it, with no position and no name. A key names a site by its position, so a
change that writes two sums in another order makes each key name the other sum, and the new tree alone cannot tell.
With the baseline the key goes to the site that computes what it named; without it, a key whose name still stands stays.
`emmy golden realize` (`search/golden/realize.py`) asks the other question of a file's rows: every row compiled under
its own schedule, the row's kernel as the whole program and the file as the evidence, at the file's card, a piece
rebuilt through the decisions the file records, and the rows the compiler no longer realizes named. `--drop` writes
the file back without them; it is how a candidate file is pruned.

**A replay holds the row's kernel whole.** A row is of one kernel; a cut or a split of it is a kernel-set decision,
which the file records in its routing and never in a row. So every replay of a row with a schedule pins its kernel whole
beside that schedule (`pins.held_whole`): no cut, and no split where the row leaves the split's key out because its site
offers one value. `golden realize`, `candidates realize`, the PTX check of a restamp, `run --kernel --realization` and
the pinned rows of a bench all take their pins there. A replay of the kernel alone also reads each weight as the stored
kernel does (`realize.isolated_pins`); in a whole target the layout stays the program's. A row without a schedule, or
with none for a site that offers several values, leaves the kernel's forks open there. So does a target's row whose
schedule is empty and that has no measurement: it names the target, as a row that holds its whole time does. A compile
and a serve hold nothing: they take the kernel set the evidence says.

When a row is dropped, restamp rechecks the surviving rows against their remaining siblings until no further row is
lost. A kernel set missing a member loses its verified state even if it has a stored measurement. Kept and demoted
counts include only surviving rows; an empty result is refused instead of replacing the file with incomplete evidence.

The preferred reference is the runnable Torch slice (`torch-eager`) or the applicable library kernel (`cublas`). A
target's slice is its stored origins cut from the traced program (`GoldenFile.reference_program`), taken when the
kernel writes only values those ops compute and reads no activation the slice does not; nothing is lowered to find
it. The program a compile or a bench of the target starts from is its stored body with every input the slice's
lowering produces from a constant bound the same way (`GoldenFile.executable`): a weight the kernel reads is the
checkpoint's beside the twin's, through the same transpose, never a random input. A kernel that reads a buffer
neither the trace nor such a constant holds — a recurrence another kernel of its set stores — has no slice: the
bench would feed it random data where the slice computes the state. A kernel with no stored origins has
no frontend callable; such a target may use a separately
compiled, repeated O3 `same-input-greedy` row as its reference only when the candidate and reference execute on
identical deterministic inputs, their outputs pass the normal accuracy policy, and the model report discloses that
this checks compiler-configuration parity rather than independent framework correctness.

**A kernel benched alone reads what its program computes.** A cut stores a value in a buffer, a sum of squares say, and
random numbers in its place are inputs no program gives: a root of a negative sum is NaN, and a check of NaN proves
nothing. So a bench of one piece of a cut (`run --kernel`) or a tune of one kernel of a program first runs the kernels
ahead of it, once, on random inputs of the program (`slice.producers_graph`; for a stored piece the program is its
target under its recorded decisions, `restamp.producing_program`), and every row of the session reads what they stored.
The kernels ahead take measured schedules, or the prior's pick of a small draw, since nobody times them; both sides of
the comparison read the same values, whatever they are. Where one of them does not compile, fails or hangs, nothing is
benched and the bench names the reason: the piece earns no row, no verdict and no failure. A piece whose recorded
decisions no longer make it, or that no decision reaches, reads random inputs and says so. The end of a range alone
stays the bench's own, the longest walk (`compare._range_end_inputs`), since the time depends on it. The states a kernel
runs are its own and no data of the program: a slice lists them neither as an output of the kernel nor as an input of
the next, so a schedule lays them out alone as it does in the program.

**A matmul golden's layout is part of what it measures.** The embedded Torch IR spells the serving Linear layout — B
given `(N, K)`, contracted as `x @ w.T`; the traced contraction carries `b_trans`. The warp tier stages it like any
canonical matmul, so the same STAGE spellings realize on both layouts — but the measured µs still differ per layout
(different slab geometry and gmem walk), which is why a record meant for a served model's linear fork must be MEASURED
on the `F.linear` snippet, and why a canonical entry (the harness/eval truth) and a `trans_b` entry (the serving truth)
both stay current.

**Provenance validation.** `emmy eval golden --golden GOLDEN_FILE --serving-config PATH` derives model, revision,
GPU, canonical file, precision regimes, and reachable static/symbolic widths from one pinned env, requires that exact
file and live GPU, validates that every twin's target kernels carry a row at every size and regime the config reaches
the twin at, and compiles the serving twins with the file's rows as the only evidence under strict evidence (Part 3): a
twin with a fork no row decides fails the gate naming the kernel. A recorded row's health beyond that is its pinned
measurement (`--ab` / `run --golden PATH --realization NAME --bench`, gated by the A/B integrity checks below).

**Live-GPU scoping.** `run` / `compile --realization NAME` (no `--golden PATH`) search the **live** card's repository
goldens (`repository_documents`) — names repeat across per-GPU golden files with diverging shapes/dtypes, so a flat
union can select another card's spelling — and every file on an uncovered card or off-GPU. `--golden PATH` instead
names an explicit file, whose GPU header is checked against the live device.

**The A/B carries two integrity gates:**

1. **Realized-vs-pinned knob check — a miss FAILS the row before it benches.** A structurally invalid pin silently
   falls back to the planner's own pick, so benching it would compare greedy against itself and report a fake 1.00×
   under the pin's name. The check runs right after the
   pinned compile. A pin that matches none of the knob values the compile actually produced marks the row
   `pin_unmatched` / `unreproducible pin … NOT benched` (a loud error log; the row is kept in the table and in
   `--json`, and no GPU time is spent), and the remaining rows still run. Matching is aware of knob families — a
   golden key must equal the exact site the compile produced — while values are compared through the registered
   knob's canonical `Knob.parse`, so alternative spellings of the same value, like `FAST_EXP=1`, do not raise a false
   alarm. A pin satisfied by ANY kernel counts as honored, which is what makes split main+finalize pairs
   work, but it does mean that a pin dropped on its intended kernel goes undetected if a sibling kernel happens to
   match it. `PLACE` is consumed before CUDA emission, so the final greedy resolution's placement receipts ride the
   compiled graph as attribution and supply its realized side. Bare `PLACE=fuse` and `LAYOUT=folded` accept an empty
   trace; a site-scoped pin still requires its site. A kernel pin (`PLACE@k_<hash>…`) also retains the exact source key
   the cut pass applied. The `g<n>` cross-CTA stage of a `REDUCE` value is structural and cannot be read
   off a knob stamp, so the check skips it. A split replaces the kernel it splits, and
   `knob.consume_kernel_row` strips the schedule row from the pieces it mints — no piece may carry the `g<n>` it came
   from — so the receipt is the piece's sliced reduce axis, not a stamp. Only that stage is exempt: the rest of the
   value (`coop` / `r<n>`) is decided by the piece on its own body and stays gated. The cost of the exemption is that a
   `g<n>` pin which genuinely never split cannot be told apart from one that did.
2. **Wrong-answer check.** Each pinned config is executed once on the greedy run's inputs and its outputs are
   compared, which catches kernels that are silently wrong (a skipped finalize produces plausible-looking garbage).

**Every `run --bench` row is measured in a bench worker process that can be SIGKILLed — the parent never launches a
kernel.** The greedy comparison (eager / torch.compile / emmy, with the torch side rebuilt inside the child) and
every pinned golden / `--ab` row run as jobs on ONE persistent worker per run
session. That makes the A/B survive any failed row by construction: a hung kernel dies with the SIGKILLed child, the
parent's CUDA context stays clean, the row is reported `bench_fail` with its reason, and the next row's job starts a
fresh child — no escalation modes, no `os._exit`.

- NOTE: the *process* is the same for every row, but the measurement *environment* is not. The greedy row is benched
  interleaved with the live torch closures, so torch's allocator state and cuBLAS's L2 carve-outs are resident, while
  a pinned row is benched emmy-only in a job that never touches torch. A greedy-row µs and a pinned-row µs for the
  same config are therefore NOT directly comparable (the gap observed in practice is ~7% on split-K pairs).
- One number cannot be both comparable to torch and comparable to the pinned rows. So whenever pinned rows are
  benched, the greedy graph is ALSO re-benched emmy-only through the same pinned path (one extra worker job, no
  recompile). That produces the `greedy (isolated)` row printed beneath each greedy kernel in the table, and the
  `greedy.isolated` block in `--json`. Those are the baseline the pinned rows' speedups are measured against.
  **Record goldens from `--ab` / golden rows only, never from the greedy row's number.**
- The greedy pick hanging, or blowing the bench budget, is itself a *finding* — precisely the hazard a golden exists
  to prevent — so the pinned rows are still benched afterwards: unverified where the target has a Torch twin (the flag
  keeps them out of every record), refused where the greedy outputs were the only reference. The failed pick is not
  benched again in isolation and is not tuned. Pinned rows that fail to compile or to bench are kept as `bench_fail`
  rows, never dropped, and the run exits non-zero if any row failed.
- The greedy job also carries the accuracy check: the emmy program runs on the rebuilt module's real inputs in-child,
  and a numeric failure aborts the run, because a latency table for a miscompiling program is meaningless. That run's
  `(inputs, outputs)` become the pinned rows' wrong-answer reference; under `--strict` the outputs handed on are
  eager's, since a strict row is held to eager directly.
- Only the no-`--bench` accuracy probe still runs in-process (it hosts the `--debug` per-launch dumps and the ncu
  child's profiled launches), so with `--bench` those two want a separate plain `run`.

Plus `--json PATH` — a machine-readable record of the whole comparison (backends / greedy kernels / pinned rows with
their flags and a `status` field: `ok` / `pin_unmatched` / `bench_fail` / `compile_timeout` (the config's compile ran
past its budget, so nothing about it was measured and the row is reported but never recorded) / `lock_timeout` (the
same: the bench ended while it waited for the GPU lock); a failed greedy block carries `status: bench_fail` and an `error`, with null timings), so a sweep's judgments can be traced to flagged fields
instead of to parsed terminal text. Each kernel row also carries **`record_knobs`**: the tuning knobs the compile
actually produced, validated as one complete exact classic row by `knob.complete_kernel_row`. That is the map to
copy verbatim into a golden file `knobs:` entry; no recording helper fills absent choices or drops scopes. Golden
rows attach to the run's SHAPE rather than to a kernel node, so a pinned row
whose shape matches no greedy kernel — because greedy deployed a split partial+finalize pair — still prints and still
lands in the record.

## Part 8: Evaluating the prior and the goldens (`emmy eval`)

`emmy eval prior` is how you find out whether a prior is any good and, when it isn't, where it goes wrong. It runs
over a dataset `emmy db export` wrote — its golden pools or its measured pools — and scores them with the shipped
prior of the dataset's space, or with the artifact `--offline-file` names. Beside the ranks it re-decides every pool
with no measurement in scope (`prior/reproduce.py`: the greedy tile lowering against the closest golden row; the cut
pass with the placement prior deciding against the golden's arm) — the deploy-faithful check the reproduction gate
asserts a rate on, per slice of a repository golden's pools.

**The reproduction gate.** `tests/compiler/pipeline/search/prior/test_reproduction.py` checks both shipped priors
against every hardware golden with no measurements in scope. A placement fork must
choose its recorded arm, at every fork of the golden's path to its kernel set; a recorded schedule must rank within
the better half of its sampled pool. Tests split each golden's pools into slices of 16 — a placement slice walks with
every decision of its golden in scope — drawing schedule rows with the same `EMMY_POOL_DRAW` as a greedy compile in
the suite. A failure names the rows the prior cannot reproduce. The whole gate costs hours of CPU and runs off the PR
lane, under the `goldens` marker; `make test` holds a proxy of it, the RTX 5090's smallest placement pools that carry a
recorded decision, which is where a change to the prior's inputs shows first. A PR that changes a hardware golden, or
turns the gate or its proxy red with a compiler change, refits both priors; no nightly job does.
A recipe golden is evidence for compiles, but neither training data nor gated: its rows reach the priors once promoted
into the card's hardware golden. Never lower the tolerance or exempt a hardware golden. The
[refit commands](../../../README.md#fit-the-priors) are that refit.

**Two datasets, two questions, one report.** `search/prior/report.py` assembles both into one serialisable schema
(`--json`). With `--compare-to`, `eval prior` scores two weights on the same golden pools and compares their median
ranks group by group; changed coverage or a higher median in any group prevents a candidate from qualifying. This mode
skips the separate reproduction walk. Without it, `--json` also carries one entry per pool of that walk: the prior's
pick, the closest golden row and, when a golden row of the pool is exactly the pick, its time over the pool's best as
`regret` (`unmeasured` in the table otherwise — the cost of a pick nobody measured is unknown until that schedule is
recorded as an ordinary row).
`emmy fit` writes the same summaries into its `metrics.json`, through the same
`report.rank_metrics`. The report does not define the metrics:
`search/metrics.py` owns every metric's definition, and `Prior.score_rows(group)` — the pool-shaped scoring surface,
projecting the packed matrix onto the model's own columns with its own absent-value fill — is where a score comes
from.
 - A MEASURED pool (`--pools measured`: the dataset's measured pools — the DB's `perf` rows, every candidate benched,
grouped by `(gpu, kernel signature, regime)`) can answer what a wrong pick COST — Spearman over the pool, and regret at
k=1 (the deploy question: the pick ships, so its latency IS the cost) and k=10 (the tuning question: bench the top
ten, keep the measured best). This is the half that tracks deployed speed.
- A GOLDEN pool (`--pools golden`: an enumeration with the verified-optimum row marked) can only answer WHERE the
  known-good row landed, and is reported as a SCREEN. A rank is blind to the latency gap behind it, and the corpus
  aggregate is dominated by pools small enough to rank by accident, so golden summaries are stratified by pool size.

**Every summary publishes what it covered.** Summaries carry the axes they were keyed on as a dict — measured: `gpu`;
golden: `gpu` × `tier` × pool-size bucket — along with how many pools keyed into them, how many the model
could not score at all, and — where a metric has a size minimum and so covers fewer pools than the summary holds —
that metric's own count. The minimums differ (regret needs two rows, Spearman five, regret@10 eleven), so over 176
measured pools of the RTX 5090 those counts were 149, 107 and 45. An aggregate that averaged the excluded pools in
would be reporting mostly arithmetic.

**A measured pool is keyed on the KERNEL, not on the site that offered it.** The key digests the `S_*` stamps of
the kernel the row measured (`export.kernel_sig`, over `features.stamps` of the kernel's stored definition). Two
kernels of one feature structure on one card share a training pool whatever produced them. Deploy evidence is
stricter: it joins on the exact identity, so distinct bodies with equal histograms never exchange measured schedules.
The stamps are a function of the kernel alone — the tile its schedule fork was offered — so nothing a schedule fork
decides can move an `S_*` value, and sibling schedules cannot be split apart.

Keying on the site that offered the kernel gets it wrong in both directions, and the RTX 5090's rows showed both. It
**over-merges**, because that key digests the *pre-descent offer op*: nine pools paired a fused `rms_norm`→linear
megakernel with a row for just one kernel of the same op's unfused realization — a 5.9 µs norm kernel filed as a
rival of a 131 ms whole-op row, where the unfused pair actually costs 24–191 µs. And it **fragments**: 73 structures
were searched in two separate pools, the losing pool's best landing a median 1.46× behind the winning pool's (p90
3.89×, worst 14×) — the same kernel appeared in two structural contexts. Against the offer-site key the
kernel key gives 336 pools rather than 401, but more rows sitting beside a rival (3778 of 3817 against 3760) and a
median pool of 7 rather than 5; the pool count falls because merging is the point.

**Both kinds of pool come from the dataset** (`Dataset.load`): the positional argument names the directory — the
export of the dataset DB `emmy db import --db PATH` filled. Another instance's data — a tune DB, for one machine's
measurements — reaches the report through `emmy db export --db PATH OUT`, never through the report opening a DB
itself. A dataset is a build product, read back under the format version and the featurizer version it was written
at: the manifest interns each kernel's definition once and carries its exact identity beside it (`identities`), so a
reader names a pool without lifting its kernel again.

**A golden's rank counts ties against it** (via `search/metrics.dual_rank`). The golden's rank counts every candidate
scoring strictly better PLUS every candidate that ties with it and was emitted earlier. A tie is counted as a loss
because greedy's argmin, faced with equal scores, takes whichever came first. Counting only strictly-better candidates
would report rank 0 for every row inside a plateau of equal scores, which once let a saturated prior score "top-1" on
goldens that real cold deploys missed by 12–29×. Both counts come from ONE computation (`search/metrics.dual_rank`):
the pessimistic rank is the one that gates, and the strictly-better **optimistic** rank is reported beside it in `emmy
fit`'s metrics file. The gap between them is the width of the tie plateau at the golden's score, and thus an early
warning that the scores are saturating. **A golden pool is one kernel's schedule space, read from the dataset DB by
the export.** `db/export.golden_pools` groups the instance's `golden:` rows the admission rule keeps
(`admission_reason`) by card, regime, kernel (the exact one the rows were measured on — the pool has to be enumerated
from a definition, which is why it keys on the kernel where the measured pools key on the stamp signature) and sizes,
beside a count of the rows it dropped, as `measured_groups` does; `ranking.build_golden_groups` enumerates each pool
from the kernel's own definition (`KernelDef.program`: the stored body at the rows' sizes, through the tile and kernel
lowering, under the regime's pins) and finds each golden row in it by `features.tile_signature`. The rows are the
kernel's schedule rows, the same ones the greedy's schedule fork and `run --tune` enumerate: a pool spells every knob
a greedy compile decides on the kernel, and only the values the schedule offers there, so every labelled row is a real
alternative. A pool's positives are its fastest verified rows (`ranking.POSITIVE_WITHIN`):
a verified row another verified row of the same pool beats by more than measurement noise — the row a re-record
replaced — is a measured slower row, neither a positive nor a drawn negative. The base features are the pool's context
and the kernel's stamps, computed from that definition — a golden's program is never read. Two pools that featurize byte-identically fold into one group after packing, so pointwise siblings of one shape
still train as one pool. `emmy db export` runs this ONE builder and writes its groups as the dataset `emmy fit` and
`eval prior` read, so the eval and the fit see the same pools, the same sampling draw and the same rows. The builder
enumerates pools `jobs` at a time, one pool per worker process: a pool's draw is a pure function of its tree and the
seed, and the results are folded in the pools' order, so the groups are the same at any count; the library default is
one process (the suite runs its own workers) and the CLI asks for every core. A pool's context is
`Context.from_target(cap, gpu_name=…, precision=pins)` — the card the rows were measured on with its known SM count
and smem specs, and the regime its input pins spell (precision decisions and cache mode; the fast-math flag follows
the decision) — never the host's. Import and export preserve those decisions; incompatible DB and dataset
versions must be rebuilt.
Offline pools publish every effective precision and cache pin, so ambient overrides cannot change their candidates.
The host's context makes golden ranks machine-dependent, because the occupancy features then describe tiles for a
GPU that is not the one the row came from. A golden that lowers to several kernels is one pool per piece, each
holding the rows measured on it.

The export packs the pools over the FULL featurization, and a fit trains on every column it packed: the featurizer
(`search/features.Featurizer`) is the one definition of what both priors read, at fit and at deploy, so no
hand-written list can leave a computed feature out. The model records the columns it reads.

`--offline-file` (env `EMMY_OFFLINE_FILE`) swaps in a candidate weights artifact — comparing two fits is running the
same eval against two files and diffing the reports.

**`emmy eval golden`** is the other evaluation, of a golden file rather than of the prior. `emmy eval golden --golden
GOLDEN_FILE --serving-config PATH` asks whether the file's rows still decide every fork of the serving matrix under
strict evidence, on the card the file names; Part 7's provenance validation describes the gate.

## Part 9: Tile lowering at the pipeline level

`tile/lift/010_lift` converts each maximally fused `LoopOp` to one unmapped `TileOp`. It peels the outer parallel
axes and mechanically lifts every inner reduction as a nested `Fold`; each term orients a bilinear lift A-first at
formation, and `TileOp` construction canonicalizes the complete tree — an identity projection dissolves into its
operand, same-value cones become one shared object. No Tile IR classifier runs. An output loop's per-cell
projection is a zero-axis term evaluated over its sweep axis, while its writes live as `OutputSpec`s at the `TileOp`
boundary.

`020_twisted` rewrites the exp-family composition over that canonical tree. The single `030_cut` pass reaches a fixpoint
over three ordered domains: it offers the maximal kernel and every seam of its outlined body through `PLACE`, then
folded and source storage for eligible transposed constants through `LAYOUT`, then the unsplit tree beside every
cross-CTA reduce split the head Fold admits. A selected cut stores a subroutine's value in a workspace and loads it
where the kernel called it; a selected split slices the same Fold and folds partial state tuples with its stored
combine. Those pieces and a selected source-layout variant return fresh unmapped TileOps. `040_schedule` then enumerates
schedules over each stored Fold tree only. Independent roots stay fused and combine only schedules with matching
physical output-axis tile widths and unit counts.

The complete structural invariant is documented in
[`ir/tile/ARCHITECTURE.md`](../ir/tile/ARCHITECTURE.md), and pass behavior in
[`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md).

## Tunable knobs

A **`Knob`** (`knob.py`) is the canonical schema for one tuning dimension: name, type (`INT` / `BOOL` / `BINMASK` /
`STR`), candidate `hints` (advisory — the rule still validates structural fit), and a help string. Rules stamp values
into `TileOp.knobs` dicts; the search reads those back as the row a measurement is filed under. Every
knob is declared **in `search/space.py`** — the single home for the whole tunable surface — and imported by the rule
that resolves it (for the schedule codecs, the tile scheduler's row enumerator). Declaring a `Knob` IS
registering it (`Knob.__post_init__`); `knob.registry()` imports `space.py` before answering, so the set is complete
in any process — no module scanning, no manual registration. `knob.py`
also owns the `EMMY_<KNOB>` env namespace (decode per `Knob` type; `config.py` remains the sole owner of
`os.environ`).

### Pinning knobs from the environment

Two equivalent forms:

- **Per-knob:** `EMMY_<NAME>=<value>` (e.g. `EMMY_STAGE=d2/smem-async`). Read by the rule that owns the knob via
  `Knob.narrow`. The env-var key is built by `config.knob_var` and read via `config.knob_raw` / `config.int_env`.
- **Aggregate:** `EMMY_KNOBS="K1=V1,K2=V2,..."` (e.g.
  `EMMY_KNOBS="WORK=w2x2,TILE=mma_m16n8k16_f16_f32/f2x2/k2,STAGE=d2/smem-async"` — the worker widths ride `WORK`, so a
  `TILE` / `REDUCE` pin that embeds its own raises). Parsed once at `knob.py` import via
  `apply_knobs_env()`, which splats each entry into the corresponding `EMMY_<K>` var
  (`config.set_knob(..., overwrite=False)`). An explicit per-knob var wins over the aggregate.

For structural and kernel-lowering knobs, a pin replaces the compiler's choice through `Knob.narrow`; a value
outside the knob's hint tuple can therefore remain authoritative while downstream structural gates still apply.
Classic schedule parameters are deliberately stricter: `WORK`, `TILE`, `REDUCE`, `STAGE`, and `RASTER` are the values
the sites of Algorithm 1 offer, checked with the catalog's own rules, and never add a member. A value the applicable
site cannot take yields no schedule row. The replay paths
(`run --bench --golden` / `--ab`) verify realized-vs-pinned knobs on every pinned row right after the pinned compile
and fail a mismatch (`unreproducible pin … NOT benched`) instead of benching a fallback (see Part 7).

Classic schedule parameters use exact canonical spelling. Invalid widths, unavailable atoms or transports, K-step
mismatches, and over-budget scalar tiles are absent from their static factors, so those values match no row. Persistent
rows still pass through `ClassicScheduleCodec`, which rejects aliases, malformed values, and incompatible complete
schedules. Outside the classic schedule families, each owning `Knob` retains its parser; for example, a `BOOL` knob
rejects an unrecognized value instead of coercing a typo (`ture`) to `False`.

### Registered knobs

All declared in `search/space.py`; see [`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md) for the per-rule mechanics.
The "owning rule" for the schedule codecs is the tile scheduler (the `040_schedule` rule), whose recursive row
enumerator spells each family exactly once, site-local, where a row becomes stored state.

**`PLACE`** (STR structural fork, `fuse`, `cut` or `keep`) — the kernel placement of a seam: a subroutine of the
kernel's outlined body, addressed by the key of its value (`PLACE@v_<12 hex>`, `PLACE@s_<12 hex>` for a value with no
key), or an output region (`PLACE@store.b<n>`), decided
before classic sites exist. The maximal fused kernel and every cut are siblings (`passes/ARCHITECTURE.md`). A value no
piece can compute ahead of the steps it reads (a value of a step, or a value that reads a recurrence the kernel runs
itself) is a seam whose one arm is `keep`: the kernel computes it once into a buffer of its own. A cut is
consumed by the graph splice and therefore is not stamped on either fresh kernel; exact routing replay reads it from
the structural decision trace. A pinned cut decides the one fork its pins name; the pieces it leaves are kernels of
their own names, re-enter placement and take their own fork, which a kernel pin naming them
(`PLACE@k_<hash>/<seam>`), evidence or the prior decides. A pin names its seam: a bare `PLACE=cut` is refused, and a
pin that names no seam of a kernel says nothing about it.

**`WORK`** (STR codec) — the kernel-global **worker inventory**, spelled exactly once per row (step 7):
`w<M>x<N>[+p<np>]` (warps — the mma tier; `+p<np>` the dedicated producer band the retired per-row `WSPEC` key
spelled) / `t<N>x<M>` (the scalar thread tile, native n-then-m) / `t<N>` (the 1-D cooperative width). Empty = a
1-thread register strip whose launch geometry stays derived. The tier discriminator IS the worker kind — never a
per-`TILE` spelling. Option assembly derives the inventory from site choices, the complete typed schedule stores it
once, and acceptance fails loudly on cross-site disagreement (one kernel, one inventory).

**`TILE`** (STR codec, the tile schedule) — the **output-fragment** codec, site-local since step 7. A
contraction's output tile is *either* the **scalar** register sub-tile `f<fn>[x<fm>]` *or* the **warp** tensor-core
mma tile `<atom>/f<FM>x<FN>[/k<bk>]` (atom + register sub-tile + K-chunk) — no worker tokens; the worker halves live
in `WORK`. Empty means only per-cell; a parallel unit-register thread tile spells `f1`, so the exact row is
injective without inferring one node's choice from another node's `WORK` claim. The retired embedded-worker
spellings (`n<N>[x<M>]/f…`, `a:<atom>/w<WM>x<WN>/f…/k<bk>`) RAISE —
the worker widths have exactly one home, so a value carrying its own cannot decode into a second, self-contained
reading. There is no alias vocabulary: old `a:scalar` / `a:none` scalar tags, alternative atom names, reordered
tokens, leading-zero widths, and surrounding whitespace all raise rather than naming the same schedule twice.

**`REDUCE`** (STR codec, the tile schedule) — the reduce-axis partition codec, site-local since step 7:
`[g<n>[a|k[<p>]]][/coop[-t]][/v<n>][/r<n>]` — `g` cross-CTA split-K (+ finalize letter, and under `k` the pairwise
compositions of a carried state's part maps), `coop` the cooperative-thread fold (its WIDTH lives in `WORK`; `-t`
the transposed lane map), `v` the lane's contiguous run (adjacent reduce elements under `coop`, which one vector
load reads; adjacent output columns under `coop-t`), `r` ILP register fold.
Empty = serial (the per-thread remainder is derived, never spelled); the retired `b<n>` coop-width spelling raises.
The cross-CTA split is the `g<n>` field (GRID stage), and the
**finalize** is that field's trailing letter — `g<n>a` = in-place `atomicAdd` (one kernel, additive single-fold
carriers only, with no f16/bf16 destination; both tiers — an mma partial's C fragment rides `RegStore.atomic`),
`g<n>k` = deferred f32 `__partial` workspace + a sibling combine kernel (any carrier; the only legal arm for a
low-precision output, a multi-component twisted carrier, and a multi-channel ⊗-combine). A direct atomic low-precision
destination would round once per partition and can cross the strict correctness boundary; the deferred arm combines
carrier state in f32 and rounds once. Pin
via `EMMY_REDUCE=g2k` (one flat knob — no per-axis `EMMY_REDUCE_<axis>`, no `EMMY_FINALIZE`). The split is realized by
`tile/cut/030_cut` as a graph rewrite whose pieces are **brand-new kernels** — unmapped, knob-free,
each scheduled at its own fork; whether to split is a kernel-set decision taken before
any of them is scheduled, and the split is
CONSUMED by the kernel that realizes it (the sliced axis is a `Window` of its parent, so nothing partitions it
twice). See [`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md) for the invariant. The
letter round-trips through `Reduce.parse`/`spell` and reads back as `Reduce.finalize`. The atomic finalize
applies the kernel's projection epilogue **per partition** before the `atomicAdd`, so it is only correct when that
projection *distributes* over the add (`Σ φ(xₛ) = φ(Σ xₛ)`): a constant scale like `mean`'s `×1/N` distributes and
rides the atomic; a non-distributive epilogue (`l2`'s `sqrt`, a fused bias/activation) is refused
(`ValueError` → pin `g<n>k`, which projects once after the combine). The check is
`projection_distributes`, applied by `atomic_finalize` beside it in `tile/_split`.

Two deploy-only dominance/default rules live beside the generic schedule enumeration. A coalesced wide-K `F.linear`
MATVEC (the M=1 contraction-demotion tier) always uses a `b32` single-warp fold unless `REDUCE` is explicitly pinned;
the serial sibling walks all of K in one thread and measured 4–16× slower on DiT conditioning projections. That
dominance rule is generic (any card, any coalesced wide-K matvec), which is why it stays here.

The SKU-exact `facebook/DiT-XL-2-256` deploy overrides that used to sit beside it are GONE — a hardcoded contraction
table, a flash-winner matcher and a `b128` LayerNorm `REDUCE` narrowing, all string-matched on `NVIDIA GeForce RTX
4080`. A recorded winner belongs in the golden corpus as a versioned, exactly-replayable pinned row — never in code.

What could NOT be expressed was deleted rather than mis-filed, for one reason: **no recorded program in the corpus
describes a LayerNorm**. The DiT prologue is AdaLayerNorm-Zero, while every fused recorded program (`norm_linear` /
`mlp_geglu`) is RMSNorm by construction, and the reduce entries are `torch.sum` / `torch.nn.RMSNorm`. An entry filed
under those would hand every re-tune consumer the wrong kernel to rebuild. So the two LayerNorm→linear
contractions and the LayerNorm statistic reduce now deploy off the prior; adding a LayerNorm-cone kind is what would
let them be recorded.

**`STAGE`** (STR codec, the tile schedule → `lowering/materialize/010_materialize`) — the operand-staging codec
`d<depth>/smem|smem-async|smem-tma[/p<reg_depth>]` on the typed `Stage` schedule struct (composes with both
fragments of the `TILE` knob): `d<depth>` the gmem→smem ring depth, `sync`/`cp.async`/TMA transport, `p<reg_depth>` the
smem→register double-buffer (on a `wgmma` drain, which loads no fragments, the MMA groups left in flight).
`stage=None` (unset / unparseable) = gmem-direct. A `STAGE` value names only what
the schedule CHOOSES — rotation and refill discipline derive at materialization from the depth alone (which is why the
retired `ring` flag compiled byte-identically with and without it), and `smem` / `bk_elems` are resolver outputs,
never spelled. See `lowering/kernel/ARCHITECTURE.md`.

`STAGE` names where a site keeps a value it reads more than once. A staged operand is one such value; a buffer of the
kernel's own (a state's slots, a kept value) is another, with a site at the content of each, `s_<hex>`, never bare
(`ir/schedule/ARCHITECTURE.md`). That site takes four values:

- empty — the buffers live in global memory and the steps run inside one launch, on every kernel.
- `serial` — the buffers live in global memory and each step is one ordered launch (`_row.launched`). The schedule
  offers it only where the kernel's steps are its outermost loop and each reads its state one step back.
- `d1/smem` — the buffer lives in the shared memory of the block that owns it, each row padded by one column, and the
  steps run inside one launch. Each buffer takes it or global memory on its own. The schedule offers it only where one
  block owns the buffer's cells with their readers and they fit the card's shared memory, and declines a row whose
  buffers do not fit there together. `lowering/materialize/010_materialize` realizes it. A store that does not
  read the step — the state a recurrence ends with — is written once under every storage. Shared storage is not a
  rule: with few independent batches and a large per-step grid it serializes the card (2 CTAs doing every row: 163
  ms against 2.8 ms for ordered launches on a V100), so evidence decides.
- `d1/reg` — persistent register storage for a matrix recurrence whose rows are independent across warps. The chunk
  loop runs inside each CTA, with one FP32 carry slot and reused matrix fragments. The row spells the register
  geometry as the `TILE` of the same route, whose K chunk is the promotion interval, and leaves every site of the
  step off.

The prior reads the storage as two indicators, one for shared and one for register storage, rather than
shared-memory pipeline features.

**The producer band** — the warp-specialization band `p<np>` is INVENTORY: a row spells it as `WORK`'s `+p<np>` suffix
(pin `EMMY_WORK=w4x2+p2`), and the materializer reads it off `TileOp.workers` as `WarpSpec.producer_warps`. A band is
legal on a warp `TILE` over a resolved **TMA** `STAGE` within the thread budget (`block_threads + 32·p ≤ 1024`,
`32·p ≤ block_threads`) with no cross-CTA split; an inventory whose band nothing can drive enumerates no row at
all, rather than silently degrading to uniform. Empty = uniform SIMT. Materialized as the staged K-loop's
producer/compute band split (`_stage._producer_band_kloop`).

**`RASTER`** (STR codec, the tile schedule → `lowering/materialize/010_materialize`) — the CTA launch-order
codec (bare/root-global; the fifth schedule-fork level): `gm<G>` iterates `G` M block-tiles fastest per
launch stripe so consecutive CTAs share the streamed B slab (L2 reuse — the flat order streams B from DRAM once per
M-row: `A + C + B×2` measured on the 4090's `mlp_gate_up`, 503.6 vs cuBLAS's 365.8 MB); `gn<G>` is the transpose
(A streamed); empty = the flat N-fastest row-major order. Changes
no per-CTA work, layout, or schedule — only the block-id decode (`ir/kernel` `Tile`'s render, `Tile.raster_axes` the
`grid_tile` eligibility), and only where the tiled grid spans the grouped side in more than one block: with one block
there the decode renders the flat order. The fixed 2-D contraction domain is `('', 'gm8', 'gn4', 'gn8')`; the schedule restriction
keeps `gn4` and `gn8` out unless an exact `RASTER` parameter selects one. Wall-time effect is small and shape-dependent
(±2–4% measured), so golden evidence arbitrates per shape.

**`S_*` and `H_*` are not knobs.** They are feature columns (`features.STRUCT_PREFIX` / `CTX_PREFIX`): `S_*` a
kernel's structural features (statement/op histogram + loop extents + operand dtypes), computed from the kernel
(`features.stamps`); `H_*` the card and regime (`Context.features`). Neither is written onto an op: an op's knobs
hold decisions only, every key a registered knob (Part 6).

**`FAST_MATH` / `F16_MMA_F32_ACC` / `FP8_MMA` / `TF32_MMA` / `F32_AS_BF16_MMA` / `FAST_EXP` / `FAST_DIV` /
`FAST_SQRT` / `FLUSH_TO_ZERO` / `CONTRACT_FMA`** (BOOL, pin-only precision restrictions) — the **precision-trading
family**. Precedence per knob: its own pin > the `FAST_MATH` umbrella > true (`space.precision_pin`); `CONTRACT_FMA`
alone keeps its own default, on in both regimes, so only its own pin turns contraction off
(`space.precision_default`). Four of them are atom gates (`space.ATOM_GATES`): `F16_MMA_F32_ACC` admits the fixed
domain's f16-accumulate atom choices (`mma_m16n8k16_f16_f16` — chunked f32 register promote), `FP8_MMA` its native fp8
atoms, `TF32_MMA` the TF32 atom of a product of two f32 operands, and `F32_AS_BF16_MMA` the bf16 atoms on that same
product, each operand rounded to bf16 where its slab is filled. A product with a bf16 or f16 operand takes that
operand's cell whatever the last gate says. Without the effective gate, Algorithm 1's immutable context excludes those
choices while composing its lazy frontier.
The other five are one knob per instruction class, each picking the instruction its class compiles to.
`FAST_EXP` swaps the exact exponential for the approximate one (`lowering/kernel/130_approximate_math`); `FAST_DIV`
picks approximate division and reciprocal, and is the one home of multiplying by a reciprocal
(`lowering/kernel/040_split_invariant_divides`);
`FAST_SQRT` the approximate square root; `FLUSH_TO_ZERO` flushes subnormals; `CONTRACT_FMA` fuses a multiply and an
add. `FAST_EXP` with `FLUSH_TO_ZERO` off is the fast exponential that keeps subnormal results: ptxas lowers the
non-flushing `ex2.approx.f32` to one hardware exponential on a halved argument and a squaring of its
result, as accurate there as an explicit shift and scale. The approximate instruction of a class is an operation the
kernel body names (`exp_fast`, `divide_fast`, `reciprocal_fast`, `sqrt_fast`), written by
`lowering/kernel/130_approximate_math`; with the umbrella and `FAST_EXP` both on, the same pass picks the approximate
logarithm, sine, cosine, hyperbolic tangent and power, which no knob names. Flush to zero and contraction hold for a
whole kernel, so they reach the PTX compiler as its two precision decisions. What the body does not name approximate
is compiled exact. The context key folds in every effective precision decision, the umbrella's included, and a
dataset names a regime by the umbrella and the decisions that differ from it (`dataset.regime_of`: `FAST_MATH`,
`FAST_MATH CONTRACT_FMA=0`). `FAST_MATH` remains `unfeatured`: schedule choices keep their concrete knob identity,
and the regime separates measurement contexts.
New golden inventories and measurements record the effective umbrella explicitly, so replay preserves that regime.

### Classic schedule keys

Structural choices finish before the `TileOp` indexes its Fold root. Each shared Fold object gets one preorder integer
id; every consumer operand position gets a distinct `(consumer id, operand position)` tuple, even when two edges reach
the same producer. The strict codec spells kernel choices as bare `WORK` / `RASTER`. `TILE`, `REDUCE`, and `STAGE` are
also bare when their family has one applicable consumer node; only an ambiguous family names its site, by its route from
the root (`TILE@map.1/twist.1/inner`). `STAGE` is one transport decision shared by the applicable operand edges at that
consumer. Empty direct values remain explicit, so every leaf has the same key vocabulary.

`PLACE` names no node: a cut is spelled by the key of its value, since it changes kernel boundaries before classic sites
exist (`passes/ARCHITECTURE.md`). Mutable tune DB rows are discarded after a re-key, never migrated. `tuning_knob_items`
renders keys as stored and all decode paths use `ClassicScheduleCodec`.

### Odds and ends

- `BINMASK` parsing accepts a binary string (`"101"` = bits 0 and 2), the keywords `"all"` / `"none"`, or a decimal /
  `0x`-hex int clamped to the candidate width.
- `tuning_knob_items` leaves `BOOL` knobs out of the tuning-knob view: a `BOOL` a row carries is a decision of its
  regime (`FAST_EXP`, …), not a schedule choice. No pass stamps a marker knob; a kernel-lowering peephole that always
  runs stops where it changes nothing.
- The alignment padding for a masked-K MMA block is **not** a fork. It is written onto the `Source` at staging as an
  intrinsic property, because it is almost always a win, and a greedy compile deploys it without needing a measurement.

## Pass directories

Pass files are numerically prefixed so `sorted()` picks them up deterministically. Pick a fresh prefix when adding a
rule; the loader ignores the prefix itself — it only makes the ordering readable. Per-pass authoring invariants are in
[`passes/ARCHITECTURE.md`](passes/ARCHITECTURE.md); the tile passes (`010_lift` → `040_schedule`) and the set
of algebraic rewrites they may apply are documented there too.

| Pass                      | What rules do                                                                                |
|---------------------------|----------------------------------------------------------------------------------------------|
| `frontend/decomposition/` | Rewrite frontend ops (`LinearOp`, `MatmulOp`, `SdpaOp`, layout ops, fused `rms_norm` / `layer_norm` / `softmax`) into tensor-IR primitives + layout-only `IndexMapOp`s, broadcast-explicit via `_broadcast.broadcast_to`. |
| `frontend/optimization/`  | `compose_indexmaps`: collapse chains of single-source / single-consumer `IndexMapOp` into one coord_map, so trivial layout kernels don't block fusion. |
| `loop/lowering/`           | `lower_*` rules wrap each surviving tensor primitive in a single-op `LoopOp` (one wrapper, `_kernel.lowered`); a scan writes its running fold after every ordered scan-axis update. |
| `loop/fusion/` | `merge_loop_ops` decides every region of the Loop subgraph, then joins each into one kernel without consulting Tile IR or schedule support: each loop's stored value is a subroutine and each read of it a call (`assembly.joined`), and normalization rolls an unrolled recurrence into one (`passes/ARCHITECTURE.md`). Non-reconvergent consumers become ports of one multi-output `LoopOp`. Only semantic splice legality stops a merge. `type_loads` then writes on every load of a fused kernel, and of the subroutines it keeps, the type of the buffer it reads, so the body says how wide each value is. |
| `tile/{lift,cut,schedule}/` | `010_lift` forms each kernel through `lift_kernel`, its recurrences included (each a loop of the term whose state is a buffer of the kernel's own; cutting one out is a choice of `030_cut`, and launching the kernel once a step one of `040_schedule`), the formation cut and split pieces share: it re-fuses free axes a fused reshape split (`p → f/Q, q → f%Q`, kept only when every access folds clean), so split and unsplit spellings of one contraction converge to one kernel identity, then converts the complete inner loop nest to a canonically factored Fold tree; `020_twisted` rewrites the exp family; `030_cut` reaches a fixpoint over stored-edge cuts, constant layouts, then cross-CTA splits; `040_schedule` schedules each stored tree. |
| `lowering/kernel/`        | `010_materialize` lowers the selected schedule through `_factor.factorize`, followed by the Kernel IR peepholes. See [`passes/lowering/kernel/ARCHITECTURE.md`](passes/lowering/kernel/ARCHITECTURE.md). |
| `lowering/cuda/`          | `delegate_zero_init` (first) moves an atomic accumulator's per-launch zero-init off the runtime memset and into a dataflow-predecessor kernel as a `ZeroPrologue` stmt (every thread of the grid writes a stride of zero words ahead of the kernel's own work; stream order guarantees happen-before) — one CUDA-graph MEMSET node saved per site; the capture's first launch and symbolic-shaped accumulators keep their memset, and the slab planner starts the buffer's live interval at the delegating launch (`CudaOp.zero_prologues`). `lower_kernelop` then compiles the kernel to PTX with the Kernel IR to PTX compiler (`ir/kernel/ptx.py`, the `emmy-ptx` crate) and mutates the node's op to `CudaOp` in place; a refusal of the compiler is an error. |

`020_operation_texts` holds one table: each operation Loop IR does not hold, as its text over the ones it does. One
rule gives the types. The steps of a text compute at f32 where the value is f16 or bf16, and the last step has the type
of the operation, so a composite (`silu`, `sigmoid`, `softplus`, `gelu`) rounds once, as PyTorch's does. A text of one
step has the type of the operation, a text of truth values is a truth value, and one of whole numbers or f64 keeps its
type. The lift into Loop IR (`010_lower_elementwise`) refuses an operation outside the set, which is what holds the
rule to having run everywhere.

## Dump hooks (`dump.py`)

`CompilerDump.on_pass(idx, pass_name, graph)` dumps the post-pass graph uniformly for every pass:
`NN_<pass_name>.{json,txt,dot}` (+ `NN_<pass_name>.kernels.txt` if any node has a non-empty `pretty_body()`). Slashes
in the pass name flatten to underscores. The pre-pipeline input graph is dumped separately as `00_input.*` via
`dump.dump_input_graph(graph)`. The uniform strategy means adding a pass automatically gets dumped — no registration.

Per compute kernel, `_dump_per_kernel` writes `<prefix>.kernels/<kname>.json` — a standalone lowered sub-graph
(kernel + its `InputOp` / `ConstantOp` producers) loadable via `emmy run --ir`. Original frontend slices selected by
provenance stay in memory for `run --bench`'s per-kernel benchmarking and are never written as trace artifacts.

## Per-rule diff output (`rule_diff.py`)

At `compile -vv` (DEBUG) the engine emits one block per rule application: a unified diff between the matched subgraph
and the rewritten fragment, bracketed by `>>> <pass>:NNN_rulename` and `<<< <pass>:NNN_rulename` markers. The `<pass>`
prefix is the single-letter shorthand from `PASS_SHORTHAND` (`d` / `o` / `l` / `f` / `t` / `p` / `h` / `k` / `c`) —
the same letters the CLI accepts in `--passes dolftph` (`commands/compile.py` imports `PASS_SHORTHAND` so the flag
and the marker prefix can't drift). The three tile passes have a letter each, so `--passes dolftp` ends
after the cut pass: the greedy decides every kernel-set fork as a full compile does (no arm is scheduled to decide
one) and the tile IR shows the chosen kernel set unscheduled. Skipped rules collapse to a one-liner. The bracketing
makes per-rule / per-pass slicing trivial via `awk`; ANSI color is applied only inside the diff body so the markers
stay plain ASCII. Color follows `compile --color`. Body-carrying ops render through their own `pretty_body`, so a
tile-pass diff reads as a change of the term. The
structured `.rules.json` dump is unaffected — the diff is purely presentation.

## Invariants

- A rule module must not reach into the engine's internals; its interface is `PATTERN` + `rewrite(graph, match)`.
- `pipeline/` imports from `ir/` but never from `backend/`. Lowering rules produce IR; executing that IR is the
  backend's job.
