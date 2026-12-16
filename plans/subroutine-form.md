# Loop IR keeps its subroutines: the work that is left

Audited and rewritten 2026-12-15 on main `384e8b60c`. The PRs that built the form (#1543 to #1565) are merged. Their
sections were cut from this file: what they built is in the `ARCHITECTURE.md` files and the PR bodies, and the old text
is in git (`git show 80640f344:plans/subroutine-form.md`). This file holds what is left, and replaces the old plan's "PR
6b, the second half", "PR 6e" and "PR 7".

| PR | What | Needs | Re-keys kernels |
| --- | --- | --- | --- |
| 8 | The stored files wait for the last PR | nothing | no |
| 9 | The form, closed: one nest for one range, a subroutine's box by content, no text kept for old files | 8 | yes |
| 10 | The small pairs: one implementation each, in the files PR 9 does not touch | 8, beside 9 | a few |
| 11 | One lift and one realization of a recurrence | 9 | yes |
| 12 | One reading of a kernel's decisions: every seam and every schedule site | 9; its last stage after 11 | keys only |
| 13 | A tensor-core tile in a kernel that runs its recurrences itself, and a storage per buffer | 11 | no |
| 14 | Restamp, tune, record, refit, and everything the others put off | all | the last time |

## The goals

The user's words (2026-12-13):

* "The form is unique and minimal. Not two kernels computing the same thing produce different forms. No more compact
  representations exists that fits our other goals."
* "No emmy code is repeated. Nothing is spelled twice." This covers a kernel's text and the compiler's code ("Both").
* "All relevant seams and scheduling sites are exposed."
* "All irrelevant seams and scheduling sites are eliminated. Say, if something is computed once, no point in offering
  seam."
* "The form is convenient for scheduling. We may relatively easy convert it to Tile IR and all sites are easy to
  enumerate."
* "GDN is one kernel and we can express FlashInfer style kernel with scheduling knobs."
* "Also we need to make sure the code complexity is manageable. As much as possible needs to be done with generic
  algorithms and the amount of one-offs, hacks, workarounds should be minimized."

And for the work that is left (2026-12-15): design purity first, with no weight on effort or on compatibility; move
fast and break things; put off as much as possible to the last PR, restamp and refit included; CI stays green, by
expected failures where needed, which the last PR recovers.

**Answers that stand:**
- Call sites that read a subroutine's box in different ways are a subroutine per way of reading.
- A reduction read once stays a seam: cutting there gives a contraction a kernel of its own.
- A choice between two plain values is a `where`; a select stays where it guards a load or reads a coordinate.
- The tuning in PR 14 is manual, done by Opus agents. Each decides kernel by kernel what to tune and what only to
  record, and which cases a golden holds.
- The user's local RTX 5090 is for quick experiments only. Every rented host gets a run limit and is deleted with its
  disk.
- The user merges.

## What the audit found

Read in the code at `384e8b60c`, not taken from the PR bodies. Nothing here was run.

**The order was wrong.**
1. Merging sibling nests by content was last in the cleanup, while the tensor-core work was to start beside it, on top of
   the code that merge deletes. Three places pair sibling nests today, each by its own rule: fusion by the axis's name
   (`_sharing_loops`), the lift by a search over shared loads (`_paired_by_loads`), and the lift again for a kernel with
   buffers of its own (`_batched` and its five helpers, about 240 lines). It goes first now.
2. A recurrence has two realizations, each with its own shared-memory code (`_resident` and `_held` in
   `035_shared_carry`). The tensor-core tile would have been built on one of them. They become one first.

**The merged work breaks rules this repository states.**
3. **The size of a kernel decides its form.** `planned` in `normalize/outline.rs` splits a subroutine by how its sites
   read it only where the parts stand over fewer cells than the whole, and `outline_values` breaks a tie between two
   readings by cells too. So one program at two sizes can take two forms. `AGENTS.md` says no size decides what is a
   subroutine, and the user's answer had no such condition.
4. **The sites are grouped first fit, in the order of their printed text** (`read_alike`). The form then follows
   spelling.
5. **The lift still takes a cut no evidence chose** (`one_block`, `gridded`), and the pick has a policy of its own for
   the same case (`recurrence_unmeasured`). `AGENTS.md` leaves kernel boundaries to evidence.
6. **The crate keeps old text alive for old files.** `ties.rs` orders by a hash of how Python once printed an extent,
   and a load's number holds an empty place "so every kernel keys as it did".

**Items the plan had lost or called done.**
7. `demand.rs` stops two fixed points after four rounds with no error (K3 of the inventory). It was never fixed, and the
   old plan did not list it as left.
8. The term's lowering refuses a store it cannot place, where the fix is to place it. `stored_body` still steps around
   the fault (K2).
9. A `PLACE` pin that names another kernel's seam decides `fuse` on this one. The docstring says such a kernel takes its
   own fork.
10. The check that own buffers fit shared memory adds a padding column per row. The lowering allocates none, and its
    docstring says it does.
11. Forming a recurrence still runs the Python worklist (`Program`, `Splicer`) the crate's `stored_subroutine` replaces.
12. **What each step of a loop outputs is spelled once per step.** In the Gated DeltaNet chunks of 2 and 3 tokens the
    state is one recurrence, and keys and values are written once over the tokens. The query path and the read of the
    state are written once per token, and a select over the token picks the copy. The text grows with the chunk: 377
    lines at 2 tokens, 446 at 3 (Qwen3.6-35B FP8). Every card's golden holds such kernels. Found 2026-12-15 in the
    stored kernels.

**The sizes were wrong.** The old plan gave the in-launch recurrence "one to two weeks"; its PR (#1562) went from opened
to merged in about four hours. The stack's other PRs took 4 to 26 hours each. Sizes in weeks are gone from this plan.

## Rules for every PR

- **The design decides.** No effort, no old file, no old key and no old name is a reason to keep a second path.
- **A PR is done when its list of names is gone** (each section's "Gone"), checked with grep, and its gates pass.
  What replaces them is smaller: `emmy/` and the crates together do not grow, PR 13 excepted.
- **No special case goes in.** Work that needs one stops, and comes back to the orchestrator as a design question.
- **Slowdowns, lost rows and a slow default pick are reported, never worked around.** A wrong answer is fixed where it
  is found.
- **No golden or candidate file is touched before PR 14.** The realization corpus is the exception: each PR that
  re-keys it runs `make test-corpus-regen`, so every case still builds in CI.
- **The tune DB's version moves in each PR that re-keys a kernel.** A stale DB fails silently, so this one is not put
  off.
- **The form gates run on the fresh lowering,** once per PR that changes the form, on the CPU host: one form per kernel
  over every golden program and corpus case; final after one reading; the same under five hash seeds; and, new, **the
  same form at two sizes** with only the extents moved.

## PR 8: the stored files wait for the last PR

Small, and first. Every later PR re-keys kernels, and a restamp in each would rewrite the same 13 MB files on parallel
branches.

- `tests/stale_goldens.py` takes whole test functions beside exact node ids: those that hold a stored golden or
  candidate file to the fresh lowering, to its one final form, to its import, or to the priors. They are expected
  failures that do not run. By the recorded durations they are about 77% of the suite's test time (12,023 of 15,645 s),
  so CI gets much shorter too.
- The form gates above become one script-free test over the goldens' traced programs, in the `goldens` lane. It reads
  no stored kernel.
- The nightly job that fills golden measurements is paused. It rents cards to measure rows PR 14 measures again, and it
  commits to the files PR 14 rewrites. #1538 (a nightly refit) waits for the same reason.

Done when: CI is green with a deliberately re-keyed kernel, and red with a wrong answer in a corpus case.

## PR 9: the form, closed

One author, in this order. The orchestrator writes the rule of 9.1, 9.2 and 9.5 before the work starts.

**9.1 Sibling nests over one range are one nest, by content** (F1). Two loops of two nests are one coordinate where the
nests store or load one buffer at one position by them. That is what `_paired_by_loads` and `_batched` each look for in
part. Nests that share no buffer pair by extent, in the canonical order. Two nests do not merge where one reads what the
other stores at another coordinate. A coordinate some nest reads as a quotient is split into a group and a cell by the
same step (today three functions do this split).

Gone: `_sharing_loops`, `_paired_by_loads`, `_batched`, `_inner_batched`, `_rounds`, `_sunk`, `_grouped`, `_apart`,
`_fuse_sibling_producers`, `_splice_pieces`, and the `close` flag of `joined`. A cut writes each piece as one body from
the parent.

**9.2 A subroutine's box follows from what its sites read** (F4, K4). Every argument is cut into the digits of the
coordinates it reads, by the divisors the sites use, and a parameter is one digit, or a run of digits no site reads
apart. A parameter starts at the least value read, as a bound of its axis and not as an offset in the body. Sites that
read in different ways are always different subroutines. No count of cells is compared anywhere.

Gone: `scaled`, `unscaled`, `given`, `recovered`, the two readings `outline_values` chooses between, and both
comparisons of cells. The subroutine that stands over 100 times the cells its calls read goes with them, or is named
with the reason.

**9.3 Nothing is kept for old files.** Ties go by content, not by old Python text. The load's empty place goes. Every
fixed point runs to its end or refuses. A store whose coordinate opens ahead of its term is placed, and `stored_body`
binds no extra axis for a kernel with buffers of its own. A value that loads such a buffer is placed after the store.
One rule says where a recurrence reads its seed (it has two).

**9.4 The rule leaves Python** (M4). `recurrence` takes the crate's `stored_subroutine`. The cut asks the crate which
value a reduction's seam is, and gets every reduction as a subroutine from one entry. One crate walk maps the
subroutines a body reaches.

Gone: `Splicer`, `Program.subroutine`, `ir/loop/builder.py`, `_folded`, and the six Python copies of the walk.

**9.5 What a step outputs is written once, whatever the number of steps** (item 12 above). The step's number is a
parameter of it, as it is of the state. Sites that read it at step 0 and at step 1 read it in one way, so the rule of
9.2 does not part them.

The cause, confirmed by a run: `merge_select_branches` is the rule for such copies, and it compares them written out.
By then each copy's step is an integer, and its tests are folded. The causal convolution reads three values of the
history and one new one at step 0, two and two at step 1, so the copies hold other loads and no proof pairs them. In the
joined body the copies are the same code but for that number. The roll reads the state there, ahead of the folding.

A prototype is on the local branch `feature/step-outputs-prototype` (`normalize/copies.rs`, about 320 lines, not
pushed). It holds back what the copies share while they are compared, and then lets the existing rule merge them. Over
the 700 distinct programs of the goldens, the recipes and the corpus:

| | main | prototype |
| --- | --- | --- |
| GDN chunk of 2 tokens, subroutines / lines | 44 / 363 | 31 / 260 |
| GDN chunk of 3 tokens | 52 / 428 | 31 / 264 |
| GDN chunk of 256 tokens | 73 / 570 | 58 / 440 |
| GPTQ layer, 512 tokens | 90 / 811 | 86 / 724 |
| Programs that changed, grew, failed | | 14, 0, 0 |
| Programs not final on a second reading | 0 | 3 |

A small GDN chunk of 2, 3 and 5 steps matches PyTorch on the host. Nothing ran on a card, and the Python suite did not
run.

What it settles: `merge_select_branches` stays. Without it on the written-out body 18 programs grow: nine GDN chunks,
and nine small recurrences whose steps are stacked. Copies that read no state were not looked at apart. What the design
note still has to settle:

- **Where the rule lives.** The prototype is a step of its own beside the roll. One reading for both, under the roll's
  proof, would be smaller. Try that first.
- **What it reads.** It finds the copies by the calls the join wrote, as the roll does. A body joined without those
  calls would keep its copies apart, which the rule "the subroutines a body was given decide nothing" does not allow.
- **The join of sibling reduce loops is not final.** The three programs are the GPTQ layer. Its first reading leaves two
  loops of 128 side by side in a step, and the second makes them one. Main's own steps move the same body, so the fault
  is not the prototype's. `merge_sibling_reduce_loops` takes loops greedily in statement order, which is the likely
  cause and is not proven. It is fixed here, beside 9.1.

The five kernels of a long GDN chunk are another matter. Every chunk is one Loop kernel. The lift parts it, because it
finds no grid (`one_block`, `gridded`), and PR 11 removes both.

Done when: the chunks of 2 and of 3 tokens have the same number of subroutines, with no select over the token between
copies of one computation. A test that every token passes or none does still folds, so their texts may differ in that. A
small corpus case holds it: a recurrence of a few steps whose output reads a short convolution of its input.

PR 9 is done when: the gates pass, the two-size gate included; every corpus case builds; the output of a layout copy
takes the same form inside a region and at a graph output, or the reason is written down
(`_retarget_equivalent_output`).

## PR 10: the small pairs

Beside PR 9, by three agents on separate files. The rows are in the inventory (see "Where the notes are"); each is
checked against the code before it is changed, and one that serves no goal is left alone.

| Share | Files | Rows |
| --- | --- | --- |
| Kernel lowering | `lowering/kernel/`, `backend/cpu/` | one barrier step, one spread of a cell's loops over a block, one count of a kernel's own buffers, `WORK` read from the typed schedule, the card's numbers on the target, an integer sum folded at its own type (D5, D7, D8, D12, D13, D15, D18) |
| Search and stored files | `search/db/`, `search/candidates/`, `search/golden/` | one answer to "which rows are one measurement", candidate files grouped by the DB, the restamp lowers a program once (E8, E11, E12, E15) |
| Loop lowering and typing | `passes/loop/lowering/`, `ir/types.py` | one typing of Loop values, one wrapper for the six lowering rules, any monoid as a scan (B16, B33, B34) |

## PR 11: one lift and one realization of a recurrence

A recurrence is always a loop of the term whose state is a buffer of the kernel's own. Launching the kernel once a step
becomes a schedule choice of that loop, offered where the loop is outermost. Shared memory has one path. Every Loop
kernel is lifted by one function, with one rule for its ports.

Gone: `_resident`, `_launched`, `_parallel_copy` and `_untouched` in `035_shared_carry`, `036_keep_last_store`,
`carried_program`, `shared_state`, `serial_form`, `stored_states`, `_in_floats`, `piece_prefix`, `one_block`, `gridded`,
and five of the six spellings of the lift. A kernel with no grid is an ordinary arm. The pick's policy stays until PR 14,
so the default pick still cuts where nothing is measured.

The row copy `_parallel_copy` makes was worth its code on the solve. It is measured on a card before it goes: either it
is a general rule of the one path, or it is dropped and the loss is in the PR body. Register storage stays as one more
storage of the same site.

Done when: the chunk rule at one and at four chunks, the solve and the delta rule match eager on an RTX 5090, launched
once a step and inside one launch.

## PR 12: one reading of a kernel's decisions

One walk lists every seam with its legal values and every schedule site with its offer, and every reader takes it: the
cut, the codec, the restamp, the pick, the features and the CPU backend.

- **A seam takes `fuse`, `cut` or `keep`, in one decision.** Today the seams of a cut and those of a keep are two lists,
  and a kernel that keeps a value takes no cut beside it, so golden program 7's arm needs two decisions in a row.
- **Where `keep` is legal is read, not tried.** One ownership reading says which coordinate every access of a buffer
  takes at one position. Today each candidate is lifted whole to find out, about 7 s each on golden program 7.
- **A site with one legal value spells no key.**
- **A state's storage is addressed by content,** like its seam, one key per buffer. This stage waits for PR 11.
- **A pin that names no seam of a kernel says nothing about it.** A bare `PLACE=cut` goes; it means two things today.

Gone: `kept_seams`, `_keeps`, `owned_by_a_block`, `steps_apart` as an arm of its own, the process-wide list of composed
routes, `map.<n>/scan`.

Done when: a test holds each reader to the one walk, and no kernel of the corpus offers a key with one value.

## PR 13: a tensor-core tile in a kernel that runs its recurrences itself

1. **A tile whose cells are a block's threads over an output sweep.** Today a product is tiled only over the grid, so
   every product of such a kernel is refused (`_swept_root_refusal`). The tile is general: any kernel with a sweep the
   grid does not bind takes it, and the refusal goes with its twin in the binder.
2. **A storage for each buffer.** Golden program 7's 19 kept values do not fit shared memory together.
3. **Operands staged inside a round.**
4. **`keep` for a value read in groups** (the FP4 group scale), which falls out of 9.1's split or is fixed there.
5. **A trial record on one card, before PR 14 rents any.** #1539 found that the dense NVFP4 programs of 16 tokens could
   not be recorded: the prior's pick hung. The whole family waits on them, on every card.

**Not in this plan:** FlashInfer's blocked inverse (another algorithm than the traced one, which no compiler chooses),
warp groups with different roles in one kernel, and register storage at depth. Each is a project of its own.

Done when: golden program 7's Gated DeltaNet kernel runs as one kernel with its products on tensor cores, by pins,
correct on the RTX 5090. Its time goes beside today's 0.30 s and beside FlashInfer's.

## PR 14: everything put off

1. Move the versions still to move: the featurizer, the dataset, the plan format.
2. Restamp every golden and candidate file from main's. Take the test functions of PR 8 off the list.
3. **Record first, then tune.** Each card replays its golden with the schedules the restamp kept. The old times are in
   git at `d4bbb796d`; an agent reads them beside the new ones when it decides what to tune. Both arms of every
   recurrence are recorded, and the kept arms, or the refit sees none.
4. Fill the candidate files from what the runs measured.
5. Refit both priors and run the whole reproduction gate. Remove `recurrence_unmeasured` for good. If the gate then
   fails on those kernels, the evidence or the features are short, and that is what gets fixed.
6. Restamp the recipe goldens. Recording them again is each model's own flow.
7. Empty `tests/stale_goldens.py`, start the nightly fill again, rewrite the stale documents (about 35 places) and
   `AGENTS.md`, run the full suite and the other cards' goldens, and delete every host.

Done when: every hardware golden restamps to no change, the reproduction gate passes without the policy, and the list
of expected failures is empty.

**Known for the run:**
- With no evidence the prior keeps the chunk rule's state in the output's kernel: 244 µs against 43 µs cut out.
- 47 stored programs traced before #1546 keep unused constants, and an MXFP4 or EXL3 program traced afresh lowers to
  other kernels (#1548). Trace them again.
- `recipes/Qwen3.8-27B-EXL3/golden/v100_sm70.json` was deleted; its recipe's flow records it.
- The RTX 4080 golden (9 rows) has no card to rent. It is deleted unless the user has one.

## Hardware

Availability and CloudRift prices were read on 2026-12-15 and will move. GCP prices and the H100 quota were not checked.

| When | Host | Why |
| --- | --- | --- |
| PRs 8 to 13 | GCP `emmy-cleanup-cpu` (64 cores, 243 GB). Running and idle; its run limit stops it about 2026-12-18 | every agent's checkout, the suite (14 minutes), the form gates |
| PRs 11 and 13 | CloudRift RTX 5090, 2 cards (4 nodes free, $0.65 an hour a card) | correctness and timing |
| PR 14 | GCP `c4d-standard-192`, about a day | restamp, refit, reproduction gate: 7 to 8 hours on 128 cores last time |
| PR 14 | CloudRift RTX 5090, 4 cards | record and tune |
| PR 14 | CloudRift RTX 4090, 4 cards (1 node free, $0.39) | same; the free type is not in `emmy/hardware.py` yet |
| PR 14 | CloudRift V100 SXM2, 4 cards (3 nodes free, $0.25) | same |
| PR 14 | GCP `a2-highgpu-4g`, 4 A100 40GB (quota 16 a region) | same; CloudRift has one node as the second choice |
| PR 14 | GCP `a3-highgpu-1g`, 4 H100 as separate spot hosts | same |
| PR 14 | GCP `g4-standard-192`, 4 RTX PRO 6000 Server Edition | same |
| PR 14 | CloudRift RTX PRO 6000 Workstation, Max-Q and V100 SXM3, 1 card each | the three small goldens, an hour or so each; only the Workstation card is free now |

#1539 estimated 16 to 18 GPU hours a card (12 on the V100 SXM2) for about 105 programs, roughly a quarter of a golden.
A whole golden is therefore more than a day on one card, which is why each gets four. The RTX 5090 goes first, alone.
Its measured time sizes the other five before they are rented.

## Who does what

**Each PR is a session of its own,** started from the orchestrating session, with its own worktree and branch. It builds
the PR, finalizes it, opens it as a draft and reports. The user can open, steer or stop it.

**The orchestrator** (the session that runs this plan) writes each design note and each session's brief, reads every
diff and runs the gates itself. It does not hand these out. A PR is marked ready only after that.

**The builders are Opus.** A session's brief is one page: the goal, the files it owns, the names that must be gone, the
gate to run, and when to stop. A PR with several shares gives them to Opus subagents of its session, each with a
checkout of its own on the CPU host. At most four write at once over all sessions, never two in one file.

| Step | Agents | Work |
| --- | --- | --- |
| 1 | 1 | PR 8 |
| 2 | 1 + 3 | PR 9, one author from start to end; PR 10, one agent a share |
| 3 | 1 + 1 | PR 11; PR 12's seams, in `_subroutine.py`, `030_cut.py` and `search/` |
| 4 | 1 + 1 | PR 13, with a card; PR 12's keys, after PR 11 |
| 5 | 1 a card | PR 14, the RTX 5090 first; then one more for the refit |

**Because the last round's reports could not be taken at their word:**
- A second Opus agent, which did not write the code and is given the goals and the diff but not the author's report,
  looks for a size, a spelling or a shape that decides something, and for a refusal standing in for a fix.
- The orchestrator greps for the names, runs the gates, and compares what the brief asked with what the diff does. An
  item that was not done goes back into this file, by name.
- An author that meets a fault it cannot explain in two hours, or that needs a special case, stops and reports.

**How long.** The stack so far took 4 to 26 hours from opening a PR to its merge. At that pace PRs 8 to 13 are three to
four days, with 9 and 10 in parallel and then 11 and 12, and PR 14 about two more. Waiting for a merge adds to that. The
least certain are 9.1 and item 1 of PR 13.

## Where the notes are

On the user's local RTX 5090 box, in
`~/.config/Claude/side-session-notes/local_815fa991-ac41-45d7-b755-9088fd1b075e/`:
- `pr6b-inventory/`: six reports, 180 rows, with `SUMMARY.md`. The letters and numbers above name its rows. A row is a
  reader's claim until it is checked.
- `cells-read/` (the count of cells a subroutine stands over), `pr5b-host/`, `pr6-host/` and `pr6c-host/` (the form
  gates as scripts), `pr6d-flashinfer-form-handover.md` (golden program 7's pins and numbers).

They are copied to the CPU host at the start.

## Risks

- **9.1 may not have one canonical pairing.** Two nests can share buffers at positions that pair their loops two ways. A
  tie then needs a rule read off the content. If none exists, the design comes back to the user and no search goes in.
- **Main is worse until PR 14.** No golden row may match, the priors are stale, and the default pick is slow in places.
  Nothing should be released from main in between, and the native serving work that lands on main meanwhile should not
  trust a speed it measures there.
- **CI sees less.** With the stored files off, the corpus and the form gates on the host are what catch a wrong kernel.
- **Other PRs touch the same files:** #1568 (the runtime and the PTX crate) and #1540 (staging). Whoever lands second
  rebases.
- **PR 14 is the largest cost.** The trial on one card bounds it.
