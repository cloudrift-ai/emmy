---
name: refresh-golden
description: >-
  Refresh one repository golden file, several, or all of them after a compiler change left them stale: a stale
  golden's stored kernels are no longer what a fresh lowering of its own programs writes. Use when `emmy golden
  check` or the fresh-lowering test in `make test` names a golden, or when asked to restamp, re-measure, re-record or
  delete a golden. Works file by file: restamps with the CLI where
  it can, sends what needs a card to a record run, and leaves deletion to the author.
---

# Refresh goldens

The unit of work is one golden file. The input is a golden path, a list of them, or nothing, which means every
repository golden — the same argument shape `emmy golden check` and `emmy golden restamp` take. A repository golden is
a hardware golden under `emmy/compiler/pipeline/search/golden/records/` or a recipe's
`recipes/<model>/golden/<card>.json`. It is the tune DB's shape — `kernels`, `routing` and `rows`, beside the traced
`programs` the kernels came from — and `make test` asks one question of it, per traced program and without a card:

**Is the file the fresh lowering of its own programs?** A restamp of it must change nothing: every stored kernel is
the kernel the current compiler lowers the program to (the stored body and the fresh one compute the same exact
identity), and every kernel-set decision is one the fresh parent takes the same way. A golden stores no identity, no
name and no stamps — all are computed from the stored body — so a change to how identity is computed makes no file
stale.

A file failing that is *stale*: its rows are rows of kernels a deploy no longer builds, so a strict boot finds no
evidence. A red node stays red until the file is refreshed. Never re-record a row to make it green. While
`tests/stale_goldens.py` names the check, a stack of PRs is waiting to restamp every file at once: `make test` does not
run it, and `emmy golden check` is what names a stale file.

## Inputs to confirm

- **Which files.** A path, a recipe (all its cards), or all repository goldens. With no argument, start from
  `emmy golden check` with no argument: it names every stale file, and a file it passes needs nothing.
- **Which cards are reachable.** Step 3 runs on the golden's exact card (`gpu_name` and `compute_cap` in the file
  head). Without it, the file stops at step 2 with proposals, and the report says so.
- **Whether deletion is on the table.** Step 4 proposes it; the author decides.

## Per file

Run the steps below on one file at a time, and finish each file — committed, its test nodes run, its lines in the
two lists removed — before starting the next. Refreshing every golden is this loop over the list `emmy golden check`
prints, cheapest first: hardware goldens, then recipe goldens by file size; the Qwen3.8 and DeepSeek V100 files lower
whole-layer traces and take minutes each. Group step 3 by card so one rental measures every file that needs it.

### 1. Measure the drift

```bash
emmy golden check recipes/<model>/golden/<card>.json
```

Read the reason on each line:

- `re-keyed OLD -> NEW` — the kernel still exists (same outputs), but its stored body and the fresh lowering are two
  kernels: their names, each computed from the exact identity, differ. A restamp gives the file's entry the fresh body,
  so the kernel takes the new name; each of its rows survives and loses its measurement.
- `re-wrote the body of NAME` — the kernel kept its identity, which is of its body written out, and its stored body
  keeps other subroutines than the fresh one. A restamp gives the entry the fresh body. Its rows keep their
  measurements: the kernel is the one measured. A kernel no program of the file reaches has no fresh body; a restamp
  of the whole file stores it as the compiler reads it, under the same line.
- `dropped kernel NAME: no fresh kernel writes its outputs` — the layer regrouped (fused into a neighbour, split).
  The kernel and its rows describe no kernel; a restamp drops them, and the fresh kernels are unrecorded inventory.
- `dropped decision PARENT ARM: the fresh parent does not take it the same way` — the seam the arm names moved (a
  node re-read as another kind), or the cut of a re-keyed parent mints another number of pieces. A restamp drops the
  decision with its pieces' rows.
- `re-pointed PARENT ARM: N pieces now, M before, K stand` — the parent kept its identity and the cut builds other
  pieces now. The decision stays; the K pieces keep their rows, and the new ones have none until a record run.
- `demoted to a proposal NAME` — a measured row whose kernel was re-keyed: the schedule stays, the microseconds go.
- `re-spelled row NAME OLD -> NEW` — a scoped schedule key (`TILE@…`, `REDUCE@…`, `STAGE@…`) the kernel's fresh tile
  no longer offers, moved as a seam is: to the one offered key of its family and kind one segment away (a node the
  lift now forms before the site moved its operand index, or a change to how a value is written renamed the
  subroutine the key names, since every subroutine name is one kind). `dropped key NAME: KEY names no site of KERNEL`
  is a key no such rule maps to exactly one site, removed from its row.

To see what moved in one program, compare the stored body (the kernel's `loop_ir` entry in the file) with the fresh
one:

```bash
emmy compile --golden recipes/<model>/golden/<card>.json --program <N> --ir loop
```

Name the compiler change that moved the lowering (`git log` over `emmy/compiler/pipeline/passes/`) and say whether it
is a gain, a re-spelling or a loss before touching the file. A loss — a kernel the compiler used to fuse and no longer
does — is a regression to report, not a golden to refresh; stop there for every file it explains.

### 2. Restamp what the CLI can

```bash
emmy golden restamp recipes/<model>/golden/<card>.json    # rewrites the file in place; no card needed
```

It lowers every traced program again, gives each kernel the body the fresh lowering gives it, takes every kernel-set
decision again on the fresh parent, and keeps each row on its kernel. A row keeps its measurement only while its
kernel kept its exact identity; otherwise it keeps its schedule and loses its microseconds: a *proposal*, no evidence
until measured again. It refuses to write a file nothing survives in.

Decide the times by the code instead where a compiler change re-spells many kernels. Take the baseline with the compiler
the rows were measured under, then restamp with the new one:

```bash
emmy golden realize --ptx <baseline-dir> recipes/<model>/golden/<card>.json            # before the change
emmy golden check --ptx-baseline <baseline-dir> recipes/<model>/golden/<card>.json     # after it: a dry run
emmy golden restamp --ptx-baseline <baseline-dir> recipes/<model>/golden/<card>.json   # after it: writes the file
```

A row then keeps its measurement exactly when its kernel, compiled under the row's schedule, does the work of the PTX
the baseline holds: the same loops over the same memory accesses and float operations, whatever computes the places.
Re-keyed or not decides nothing. A schedule key follows the site it named in the baseline, where a change wrote the sums
of a kernel in another order. Without a baseline such a key stays on the name and schedules the other sum. The report
names each row that lost its time and why (`NAME lost its time: REASON`).
`check` writes no golden; it counts what the restamp would keep, demote and drop, and `--json PATH` writes the counts.
Run all of them from the root of the tree, with the file's path under it: the baseline's folders are named by that path.

Read the restamp's report:

| Report line | Meaning | Next |
| --- | --- | --- |
| `demoted to a proposal NAME` | the kernel changed under the row | measure it again on the card (step 3) |
| `re-spelled row NAME OLD -> NEW` | the row's site address moved by an operand index | measure it again on the card (step 3) |
| `dropped key NAME: KEY names no site of KERNEL` | the key's site is not one segment away from any offered site | the row keeps its other keys; measure it again (step 3) |
| `re-spelled seam PARENT OLD -> NEW` | the seam moved, and the new seam cuts the same pieces, or pieces that read and write alike | where a piece shows as demoted too, compare the fresh cut's operands |
| `dropped decision …` | the fresh parent takes no such decision | record the fresh kernel set (step 3) |
| `dropped decision …: A or B: several cuts …` | the cuts A and B fit the stored pieces equally well | pick one by what the stored pieces compute, or record both (step 3) |
| `dropped kernel NAME: no fresh kernel writes its outputs` | the layer regrouped | trace and record the fresh kernels (step 4) |
| `no kernel survives the fresh lowering` | nothing is left | delete or re-record (step 4) |

When sibling pieces all change identity, the restamp pairs unmatched children by their relative order. A changed
emission order can therefore attach an authored schedule to the wrong child even when counts and freshness pass.
Compare the original and fresh cut operands and declared outputs before recording. Boundary names, dtypes and shapes
help find swaps, but do not prove equal computations. The restamp re-spells a moved seam when the new seam mints the
stored pieces, or, where a piece was re-keyed too, pieces that read the same program inputs and write outputs of the
same dtypes and sizes, one to one, taking the seam that mints the most stored pieces again. That match does not prove
the same cut either, so compare the fresh cut's operands the same way. A route it drops had pieces whose reads or
output sizes changed too, so repair child correspondence explicitly from the original program, then check freshness
again. Never use that correspondence to transfer old timings: evidence
still requires exact kernel identity, bindings, hardware, cache mode, effective precision and schedule.

Commit the rewritten file with the report's counts in the message. Then run the file's nodes:

```bash
./venv/bin/pytest tests/compiler/pipeline/search/test_golden.py -k "<file id>" -n auto --dist=loadgroup
```

The file id is the hardware golden's name (`h100_sm90.json`) or `<recipe>/<name>` for a model golden.

### 3. Measure the file's proposals on its card

The measurement writers refuse a canonical path, so work on a copy. Select both the kernel's name and the row name
when refreshing an existing schedule, including a cut piece:

```bash
mkdir -p _tune/<run> && cp recipes/<model>/golden/<card>.json _tune/<run>/working.json
EMMY_KNOBS="PLACE=fuse,<the row's knobs, every family spelled>" \
  emmy run --golden _tune/<run>/working.json --kernel <kernel name> \
    --realization <exact row name> --bench --record-greedy --strict
```

Spell unused schedule families OFF, but do not add a global OFF pin beside a scoped pin of the same family. Spell
each precision lane explicitly, including independent overrides; omitted precision gates inherit `FAST_MATH`.
The named isolated run reconstructs the recorded cut and checks its exact identity. Its correctness reference is
the same-input greedy execution, not eager PyTorch, and its timing never becomes a whole-target latency.

Equivalent aliases may be filled from one successful guarded record only when their complete evidence keys match.
Keep each authored row, preserve unchanged measurements, and verify the recorded schedule and captured DB measurement
against the raw result. The writer may update the first equivalent row rather than the selected alias. Preserve the
writer's isolated median beside its same-run reference. The DB may retain a faster median from an earlier run; verify
its exact key and capture status independently, but do not substitute that median beside a later reference.

Then qualify the containing targets separately with eager PyTorch and `torch.compile`, restoring invalidated
whole-target latencies on working copies. Use `--record` for a measured root or `--record-greedy` for an unmeasured
root seed. An isolated time cannot replace that comparison. Keep capture failures, numerical failures and timeouts
visible, and promote no failed latency. A serving file also needs the strict serving audit in step 5.

For the whole-target check, request `--bench-backends eager,tcompile,emmy --strict --strict-evidence`. Once the
isolated rows are recorded, `--no-record-evidence` keeps that check from replacing their measurements. The
`--record-greedy` writer copies the picked kernel set from the DB and records a root seed's whole-pick latency beside
`torch.compile`; each measured row's `tried` is the number of schedules the DB held for that kernel. Missing
`torch.compile` timing remains a reported gap. A `--tune` run's rows stay in the card's tune DB. After a hardware
golden's tunes, copy that DB back with the working golden and fill the golden's candidate file from it
(`emmy candidates build GOLDEN --db TUNE_DB`; the `refresh-candidates` skill).

Promote the validated entries through `GoldenFile.edit(path)` with `add_kernel`, `add_routing` and `upsert_row`,
including qualified whole-target latency on its root seed. A canonical file holds the same exact kernel at another
position, so copied rows and routing entries must use the reference returned by `add_kernel`. Verify that
`emmy golden check PATH` stays clean, a target compiled with `--strict-evidence --golden PATH` uses the recorded rows,
and `emmy golden list PATH` shows the restored whole-target comparisons. Distinguish proposals already present before
the compiler change from measurements this refresh invalidated.

### 4. Re-record or delete

When the restamp leaves nothing, or drops the kernels a deploy needs (a serving golden's twins):

- **Still a maintained recipe** — the `onboard-model` skill re-traces the inventory on the card, records it
  (`emmy run --golden PATH --bench --record` / `--record-greedy`) and promotes the winners. Start from a fresh
  `emmy trace` inventory; the old file is history, not a seed. Its measured rows reach the priors only once they are
  promoted into the card's hardware golden (the `onboard-model` skill, "Promote into the hardware golden").
- **A kernel regrouped into a bigger one** (a whole layer fused into one) — the unpinned greedy may hang on it.
  Loop fusion stays maximal, so the fix is a cut, never a smaller region. Find one without scheduling:
  `emmy compile --golden PATH --realization NAME --ir tile --passes dolftp` under `EMMY_KNOBS="PLACE@<seam>=cut,…"`
  prints the unscheduled kernel set in seconds, with the seam spellings the cut pass accepts. Cut first where a
  piece's value is recomputed under consumer axes it does not read, judged from the realized piece's grid (a seam's
  raw axes omit the strides the cut applies). Add cuts one at a time; more cuts are not faster by themselves. Then
  record the kernel set with `--record-greedy` under its pins, and for multi-millisecond pieces pass
  `--warmup 2 --iters 5` so the isolated re-bench stays under the GPU cap.
- **A cut of a re-keyed parent that now mints another number of pieces** (the restamp reports `dropped decision …` across
  many programs) — record into a copy of the file from *before* the restamp,
  so the rows of the pieces that kept their identity stay in scope, and restamp the copy after. Go target by target,
  narrow to wide, with one tune DB per card. Give a root that has no root row a traced-only row to name; naming a
  piece's row replays its knobs on every kernel. Bench the root unpinned until a round is clean, then record it with
  `--record-greedy --strict`. A strict record also compiles the family's narrower targets from evidence, so an
  unmeasured narrower root stops it, named by a kernel that is not in the target (`-v` prints the realization it
  was compiling); bench that root first. A re-keyed reduce comes out of the prior on a thread tile, often a hundred
  times slow: tune it alone (`--kernel NAME --tune N` without `--realization`, which pins the schedule) and record
  the target again. Keep a record only where the root is no slower than the unchanged compiler on the same card.
- **A program nothing writes any more** (the code that traced it now spells it another way, so its kernel is one no
  deploy compiles) — `GoldenFile.drop_program(index)` inside `GoldenFile.edit(path)` removes the traced program, its
  targets, the pieces only it reaches, their decisions and their rows. Trace the program as it is written today and
  add it as an unmeasured seed, the way a promotion adds one, then record it on the card. Give the candidate file its
  golden's tables again (`emmy candidates build GOLDEN`).
- **No longer relevant** (an experiment's card, a retired quantization) — `git rm` the file and its nodes' entries in
  `tests/durations.json`, and say in the PR what evidence went with it. That call is the author's; propose it, do not
  make it.

### 5. Close the file

The file is refreshed when `emmy golden check PATH` passes and every proposal the restamp left was measured again or
dropped on purpose. For a serving golden the release gate is the strict audit on the card,
`emmy eval golden --golden PATH --serving-config <models/slug.env>`; run it before calling the file refreshed.
`make test`'s check does not replace it: that check has passed while a serving golden's twins refused strict
evidence at a cut fork (DeepSeek V4, after #981 and again after #1003). It proves the file is the fresh lowering,
not that every fork a deploy meets has a measured arm.

A hardware golden has a candidate file beside it (`emmy/compiler/pipeline/search/candidates/records/<same name>`,
GLOSSARY "Candidate file"), which copies the golden's programs, kernels and decisions. A change to the golden leaves
it stale and the candidate tests red: finish with the `refresh-candidates` skill's repair steps (`emmy candidates
restamp`, then `emmy candidates build`) in the same PR.
Keep the prior reproduction gate green (AGENTS.md finalization step 22): a refreshed hardware golden refits both priors
in the same PR. The gate holds only hardware goldens: a refreshed recipe golden bears on the priors only through the
rows promoted into the card's hardware golden, which then refits.

## Record-run traps

Each of these cost a record run on a rented card:

- `emmy golden check` never re-traces: "current" means the stored programs still lower to the stored kernels, not that
  a fresh trace of the model gives those programs.
- A strict record also benches the named realization's own stored row as a pinned config, and that row's schedule knobs
  replay as bare, unscoped pins on every kernel of the compile. Name a row whose knobs suit every piece of the route
  (the big piece's own row); a small piece's row can leave the big piece with no measured candidate or with a pick over
  the 10 s GPU bench budget.
- `--pin-route` on a target root's own row that has no latency pins nothing, so the fused kernel benches (a hung kernel
  shows up as `HungKernelError`). Name one of the route's piece rows as `--realization`; the bench still compiles the
  whole target.
- `GoldenFile.path_to` takes the first route that reaches a piece, so a hand pin spelled along a sibling root's path
  names no seam of this target. Spell the pins along the target's own decisions.
- A piece with one CTA and a multi-ms or hung time has lost its split decision (a restamp can drop producer decisions).
  Cut its seams by hand with `PLACE@k_<hash>/<seam>=cut`, the piece's name read off a dump or a first compile.
- A pin on a cut piece names the piece and spells its own seams (`PLACE@k_<hash>/<seam>=cut`); a cut that names no
  seam is refused, and the audit's "names no seam" warning lists a pin that reaches no seam of a kernel. A strict
  record of such a cut needs rows for the pieces it mints: bench the piece alone under
  `EMMY_KNOBS=PLACE@k_<hash>/<seam>=cut` at the tune standard (its routing row and the pieces' rows land in the tune
  DB), then record the whole target with that DB in scope.
  `--kernel PIECE --realization ROW` pins the row's kernel whole and takes no hand `PLACE` pin.
- A recorded cut replays as a pin on its parent's name (`PLACE@k_<hash>/<seam>=cut`), and under strict evidence a record stops at an unpriced piece's own fork, naming it, instead of
  fusing it. Every piece is a kernel of its own name, so pin one piece down a chain of cuts by that name.
- `--record-greedy` spells every precision gate in the new rows' pins (`FAST_MATH`, `FAST_EXP`, `F16_MMA_F32_ACC`,
  `FP8_MMA`); the golden rows carry `{"FAST_MATH": lane}` alone. The audit reads both spellings as one lane.
- A whole-target bench now and then falls back from CUDA graph capture, and a strict record refuses it ("backend
  comparison did not use CUDA graph capture"). The capture that fails is the eager PyTorch backend's; a rerun usually
  records.
- `run --kernel <cut FP4 piece>` filled the piece's FP4 decode tables with random values before #1298 computed table
  lookups, so tile rows failed correctness there. If one still does, check the candidate through the whole target
  (`--realization <target row> --pin-route --strict`).
- `benchmark run stage exceeded 10.0s of GPU time`: a multi-ms pick in the pinned or greedy set. Replace the pick with
  a kernel-scoped schedule pin, or for a record-only run use `--warmup 2 --iters 5`.
- `unreproducible pin`: a hand schedule pin clashes with a pinned golden row of the same realization. Drop the hand pin
  before the strict record.
- `--cold-cache` bench times come in steps of about 2.05 us, too coarse to rank decode matmul schedules. Cold A/B runs
  go under nsys and read per-launch durations instead.
- Hot benches of weight readers keep the weights in the card's L2 (RTX 5090, 96 MiB; a 100 MB gate-up weight: 25 us hot,
  68 us cold), so a hot `--tune` can rank schedules that gain nothing cold. Decode matmul rows carry only schedules that
  also win with a cold cache.
- After a merge that re-keys pieces, a re-keyed piece can lose its only measured row, or keep a schedule the re-formed
  piece no longer offers (`WORK=t512` fails as "realized (off)"). Re-record it on an offered schedule.

## Report

One row per file in the PR body, plus the compiler change that moved the lowering:

| File | Kernels re-keyed / dropped | Decisions dropped | Rows kept / demoted / dropped | Measured on | Timed vs torch.compile | State |
| --- | --- | --- | --- | --- | --- | --- |
| `h100_sm90.json` | 15 / 8 of 45 | 2 | 22 / 20 / 8 | — | — | proposals await an H100 |

`State` is one of: refreshed, proposals await `<card>`, needs re-record, proposed for deletion, stopped on a loss.
