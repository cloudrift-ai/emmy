# Loop IR keeps its subroutines, and each subroutine has a storage site

Written 2026-12-09 on `main` (60e7b7347), revised 2026-12-10, 2026-12-12, 2026-12-13, 2026-12-14 and 2026-12-15.
Thirteen PRs, one after the other, in the order that needs the fewest workarounds between them. Any of them may re-key
a kernel: nothing in the order protects a measured row, and the last PR records every hardware golden again.

**To pick the work up, read "Checkpoint, 2026-12-15" first.** It holds the user's goals and rules, where every
branch stands, and what comes next.

| PR | What | State |
| --- | --- | --- |
| ahead | Constants as expressions (#1543), typed loads (#1545), three follow-ups (#1546, #1547, #1548) | merged |
| 1 | Undo an unrolled loop: the branches of a select that are one body become that body | merged (#1550) |
| 2 | The crate writes a call out, and Python's way goes | merged (#1551) |
| 3 | A kernel keeps its subroutines from fusion to the stored file, and a reader that needs every operation reads it written out | merged (#1553) |
| 4 | Only repeated work stays a subroutine: the normal form decides, fusion joins, the cut reads the kernel's own | #1554, merged |
| 4b | The limits PR 4 left in the form: a subroutine's parameters are the least its sites allow, and the first layer is final on every stored body | merged (#1555) |
| 5 | A chain of subroutines is a recurrence: the roll is a step of the normal form | merged (#1557) |
| 5b | Fusion decides every region in one reading of the graph and joins each once. A recurrence's cells in the order of their content was built with it, is not contained, and moved into PR 6 | #1559, merged. Every gate passed at its head and every stored file was restamped from main's |
| 6 | Scheduling and realization on the GPU | #1561, merged. 6.0 is measured. 6.1: the forced cut is the cut's own one arm. 6.1b: a stored value's layout follows one rule, no reader takes a state's cell by place, and a recurrence's cells stand by content. 6.4: a kernel runs a state it only reads a step back along one of its loops, and that state is a seam. 6.5, lean: a value of a step is kept in its kernel, as a third value of its seam's placement (`keep`). 6.6 moved to PR 6c |
| 6c | A state's steps as a loop of the term at any depth: a recurrence runs inside a launch, beside the rest of its kernel | #1562, merged 2026-12-14. The lift holds every recurrence; a batch is a grid axis; cutting a recurrence out is an arm, and the one arm where its kernel would have no grid |
| 6d | FlashInfer's form by knobs: the grid and the cuts it needs, shared storage at depth, keep for a value a step reads, the schedule as pins | #1563, merged 2026-12-15. A block a head at one chunk, states in shared memory, values kept; FlashInfer's schedule as pins builds without tensor cores; its section lists what does not |
| 6b | Cleanup ahead of the tune, held to the user's seven goals: the form closed, each thing said once, the special cases general, then time and memory | in two PRs, on the user's word (2026-12-15: "Yes, finish the work in flight and finalize"). The first, #1565, merged 2026-12-15 (below, "Done on the branch so far"). The second is not started; its items are listed there. Its plan below is the cleanup session's draft |
| 6e | The lowering FlashInfer's form needs: a tensor-core tile in a kernel that runs its recurrences itself, one storage for its own buffers, operand staging; the blocked inverse and warp roles sized first | not started; next, by the user's word: "After cleanup PR is ready proceed with realization PR". Beside 6b's second half, before 7 |
| 7 | The one manual re-tune, re-record and refit: the hardware goldens, on every card | not started |

## Checkpoint, 2026-12-15

First written on 2026-12-14, when the user asked for "a clean checkpoint that we can use to continue this work", and
brought up to date on 2026-12-15, when the user asked that the plan reflect the current state and the work that is
left. PRs 1 to 6, 6c, 6d and the first half of 6b are merged; no PR of the stack is open but this plan's. Every PR's
hand-over is folded into its section below.

### The user's goals

The four properties of "The shape" were refined on 2026-12-13, in the user's words: "I want to achieve the following
goals at the high-level (to the extent of practically possible):
* The form is unique and minimal. Not two kernels computing the same thing produce different forms. No more compact
  representations exists that fits our other goals.
* No emmy code is repeated. Nothing is spelled twice.
* All relevant seams and scheduling sites are exposed.
* All irrelevant seams and scheduling sites are eliminated. Say, if something is computed once, no point in offering
  seam.
* The form is convenient for scheduling. We may relatively easy convert it to Tile IR and all sites are easy to
  enumerate.
* GDN is one kernel and we can express FlashInfer style kernel with scheduling knobs."

And a seventh, the same day: "Also we need to make sure the code complexity is manageable. As much as possible needs
to be done with generic algorithms and the amount of one-offs, hacks, workarounds should be minimized." Goal 2 covers
both a kernel's text and the compiler's own code (the user's answer, "Both").

Every fork is decided by these goals, and the decision names the goal that decided it ("Make decisions that bring us
closer to this ideal form", 2026-12-11). A fork that changes the plan's design, drops something that works today, or
sets weeks of scope goes to the user.

### The user's rules for the remaining PRs

- **Light requirements** (2026-12-14): "Don't require too much from subsessions. We're doing cleanup, re-record and
  re-fit in the end, so a lot can be postponed till those stages." So no count before a change is built; one restamp
  and one run of the form gates per PR, at its end; re-keyed kernels, lost measured rows and slowdowns are reported,
  not avoided. Where "How each PR goes" asks for more per change, this rule wins.
- **"Ignore slowdown"** (2026-12-12): compile time, test time and memory hold no PR. PR 6b takes them down once.
- **A hang is not a slowdown.** A default pick that runs past the watchdog is fixed in the PR that causes it (PR 6c's
  one-block rule, PR 6d's pick policy).
- **The user merges.** A PR's session marks it ready when its gates pass and CI is green; nothing is merged without
  the user's word.
- **Hosts are rented per PR on the user's word, and deleted when the work is done.** The user shut berserk down
  (2026-12-13) and had every rented GCP host deleted with its disk (2026-12-14: "Delete all rented VMs and their
  resources"). Since then: PR 6d's CPU host, rented on "Rent a gcloud VM for 6d work if needed, shut it down when
  done" and deleted with its disk when 6d closed; the cleanup's `emmy-cleanup-cpu`, rented on "Feel free to rent a
  CPU host on GCP", which stops by itself about 2026-12-18; and for PR 6e: "Let agent rent whatever GPUs needed on
  cloudrift and GCP. On local 5090 only quick experiments and tests." Every host gets a run limit and is deleted with
  its disk when its work is done. CloudRift rentals are personal ones only. If auto mode in a PR's session refuses a
  rental, the orchestrating session creates it on the user's word. The dev box (8 GB, one job, two minutes) is for
  quick experiments and tests.
- **"Forget about nightly for now"**: the nightly's time limit is set aside.
- **Models.** The Fable usage limit ran out on 2026-12-14 and resets 2026-12-19; the sessions run on Opus 5.5 since.
  The user: "Let Opus handle the cleanup" (6b), and for 6e "Opus is fine, helper agents are fine". So no PR waits for
  the reset, and a session may use helper agents. An Opus session stops after about two hours on a fault that
  resists, or before a hand-pinned schedule, a case named for one shape or a deep bisection, and sends it up as a
  fork.

### Where every branch stands

| PR | Branch | Head | State |
| --- | --- | --- | --- |
| 6 | merged | main `0875f49fd` | merged 2026-12-14 |
| 6c | merged | main `133bc9d1f` | merged 2026-12-14 |
| 6d | merged | main `886c92e80` | merged 2026-12-15 |
| 6b, first half | merged | main `384e8b60c` | #1565, merged 2026-12-15 |
| 6b, second half | none yet | | its items are in the 6b section ("Done on the branch so far"); the cleanup session builds it on main |
| 6e | none yet | | next; it starts from main |
| 7 | none | | |

Main moves under the stack: a bot fills measurements in the goldens and refreshes the test durations. Look at
`origin/main` before every push and every restamp. Main takes each PR as one squashed commit, so a stacked branch
moves onto main with `git rebase --onto origin/main <the merged PR's head>`, never a plain rebase.

### What comes next, in order

1. **PR 6e, the lowering** (its section): a tensor-core tile in a kernel that runs its recurrences itself, one storage
   for a kernel's own buffers with a storage keyed by content, operand staging, the FP4 group scale as a keep seam;
   the blocked inverse, warp roles and register storage at depth sized and taken to the user before anything is built.
   It starts from main, on Opus, renting the cards it needs.
2. **PR 6b, the second half**, in the user's cleanup session, beside 6e: goal 4's schedule sites, K4 (the subroutine
   at 100 times its cells), the larger merges (one lift of a Loop kernel, one realization of a recurrence, one
   ownership reading), the small pairs, and F1 last (sibling nests merged by content, a change of the form). F1 moves
   what 6e's kernels look like where nests run side by side (`_batched`), so 6e reads it before building on it.
   Whichever of the two lands second rebases.
3. **PR 7**, the tune, record and refit, after both. It removes PR 6d's pick policy if the reproduction gate holds
   without it.

### Where the notes are

Each PR's session kept its working notes, its hand-over, its scripts and its outputs in a notes folder on the dev box,
outside the repository: `~/.config/Claude/side-session-notes/local_815fa991-ac41-45d7-b755-9088fd1b075e/`. This plan
carries what the hand-overs hold. The folder also has what the plan does not: the form-gate scripts (`pr6-host/` and
`pr6c-host/`: the restamp from main's files, one form per kernel, stored bodies final, the order switches, five hash
seeds; PR 5b's `pr5b-host/form_check.py` and `corpus_form.py`), the cells-read count (`cells-read/`, with its README
and every output), the stage 6.0 report and tables, the 6c start notes and the map of the serial axis's readers, the
6d hand-over (`pr6d-flashinfer-form-handover.md`: golden program 7's numbers, what FlashInfer's schedule lacks,
sized), and the cleanup's inventory (`pr6b-inventory/`, one report per area). PR 6b turns the form gates into
tests; the one-form gate is one already (`test_normal_form_is_final.py`).

## The shape

What the form is for, in the user's words (2026-12-11): "What we need is the representation with the following
properties: Minimal and unique. Exposes all relevant seams, but no more. All seams are easy to enumerate. All
schedule sites are easy to enumerate." Every choice below is held to these four, and since 2026-12-13 to the seven
goals that refine them (Checkpoint).

1. **A kernel keeps its subroutines**, from fusion to the stored file, and the identity of the Loop kernel is read
   from that body, calls and all. **A reader that needs every operation reads it written out**: each call expanded
   and the normal form taken again. The Tile lift is the first such reader, because it forms a fold from a reduce
   loop and the normal form of the written-out body is what makes two reductions over one range one loop. A splice
   that takes a fused kernel as a member, the cut, the roll and the host runner read it the same way. The term holds
   no call, and a Tile kernel's identity, the key of measured evidence, is the lowering of its term. This is PR 3.
2. **A region is joined, not written out.** Fusion writes each member of a region as a subroutine over its output's
   cells, and a reader's load of that buffer as a call. Fusion writes nothing out at a read: what is written out is
   settled once the region is whole, by the next rule. This is PR 4.
3. **A subroutine stays only where it names repeated work**: a recurrence, a value read more than once, or a value a
   loop repeats and placement cannot hoist (it reads an inner coordinate and not the outer one). Every use counts: two
   at one cell are two, and a kernel's store of a value is one. The normal form finds such a value where it shares
   equal values, and makes it a subroutine whether fusion made it one or not. Every other call is written out where it
   is read. So the form follows from the computation alone, and one kernel has one form. This is PR 4.
4. **The normal form finds the repetition the trace unrolled.**
   - The branches of a select that are one body at a stride, each under a test that pins the coordinate, are that
     body at the coordinate. This is PR 1.
   - A chain of subroutines that are one body at a stride, each calling the one before, is a recurrence. The roll on
     the graph goes. This is PR 5.
5. **The boundaries are today's.** A scatter whose index is loaded from data, a write in place and a packed buffer end
   a region. A static scatter is a select at the trace already, so no scatter enters a region.
6. **A Loop kernel holds no buffer but its inputs and outputs**, and no store of a state.
7. **Each subroutine has two choices, and they sit where their evidence does.** The kernel-set fork decides whether it
   is cut into a kernel of its own, as today. The schedule decides how the kernel that holds it stores it: computed
   where it is read, or kept in a buffer, in shared memory or in registers. Keeping is no arm of the fork: a kept
   value and a recomputed one are the same kernel. This is PR 6. **As built, it went the other way:** keeping a
   value changes the kernel's term, so it is a third value of the seam's placement, `PLACE@s_<name>=keep`, beside
   fuse and cut. A kept value has one memory so far, global, and a site with one legal value is no site (goal 4), so
   the storage site waits for a second memory (PR 6, 6.2 as taken; PR 6d).

The chunk rule in this form, written by hand in the closed draft, is one store and thirteen subroutines: three
recurrences (the gate's running sum, the solve over rows, the state over chunks), their three seeds and seven shared
values. The draft's form from the tracer kept seventeen values beside the three recurrences.

## Where we are

Measured 2026-12-09 on `main`, Transformers' chunk rule at chunk 8, 32 tokens, 2 heads, dim 8.

- **One Loop kernel, three recurrences, everything else written out.** The output holds one copy of its work per chunk
  under a select, 4 copies at 4 chunks and 8 at 8.
- **A subroutine form exists and is thrown away.** The splice builds a region with every reduction a call of its
  shared subroutine, and the kernel's construction writes every call out but a recurrence's. The cut then builds an
  outline of its own from the kernel written out. Of the 2,459 kernels of the RTX 5090 hardware golden, 31 hold a
  subroutine, all recurrences.
- **The step's value `v_new` is computed twice**: inside the state's step, and again by the output, there once for
  every row that reads it. Loop IR cannot say the two are one value: a `Recur` names no target, so a subroutine that
  reads the state a step back lives only inside the state's own step.
- **Sharing `v_new` needs one kernel.** The state at chunk `c` reads `v_new` of `c`, which reads the state at `c - 1`.
  Two kernels cannot take turns step by step.
- **The Tile lift cuts every recurrence it cannot run step by step** (`005_cut_recurrences`): 5 kernels after the
  lift, 15 after a cut with no evidence, 21 launches.
- **The cut already finds the subroutines** and offers a seam for each. Its only arm is another kernel, and nothing
  picked it: at this commit the multi-token programs of the goldens did not finish. #1539 has since made them compile.
- **A value kept inside one kernel works in Loop IR and on the host runner**, 10 to 100 times faster than written out
  on a small program. The Tile lift loses the order of the fill and the readers, and the GPU kernel returns zeros.

**Since then: #1539, merged 2026-12-10.** The numbers above are from before it. What follows is from its PR body.

- **Every golden and candidate file is restamped.** A program whose roots fusion regrouped holds no kernel, decision
  or row in its file until a record run adds them: about 105 roots in each hardware golden (69 on the V100 SXM2) and
  4 to 34 in a recipe golden.
- **The priors are not refit.** Their picks on a kernel that holds a recurrence are not to be trusted until they are.
- **The multi-token programs compile, and the dense NVFP4 ones cannot be recorded.** Their 16-token kernel recomputes
  every projection per cell, and the cut the prior picks leaves a piece that hangs.
- **The stale list held two nodes on main**: the reproduction gate's proxy, which waits for the refit, and one
  restamp test that reads a carried kernel the RTX 5090 golden no longer holds. The work merged ahead of the plan
  added to it (below).

## What was tried before

- **#1456** (closed 2026-11-22) let a body define a value once and kept it in shared memory. Nothing wrote the form,
  and it bought no speed for the walk over chunks alone. Here fusion writes the form for every region, and the case
  is the rule with its solve and its `v_new`, which the walk did not have.
- **Fusion that binds a producer once** was built and backed out twice in November. Its causes, and where they
  stand:

| Cause | Now |
| --- | --- |
| The twist needs a value written out | The lift's recognizers read the body with its subroutines written out, and the result takes the normal form again (PR 3). |
| The passes ahead of the schedule do not read through a definition | PR 3's first stage lists them, and each takes a body with calls before a kernel keeps any. |
| The roll read the spliced step by its spelling | Goes in PR 5: the roll is a step of the normal form. |
| The normal form did not settle on five bodies | The risk grows: three steps join the fixed point. |
| A copy computed twice a value two reads take at one cell | Met only if what writes a call out shares equal demands. PR 2 holds the crate's to that. |

## The order, and what it avoids

The order follows one rule: **a stage of the compiler learns to take a form before anything produces it.** Then
nothing has to turn the new form back into the old one for a stage that is not ready. And a PR that adds a mechanism
removes the one it replaces.

An order that kept every measured row would need these, and this one does not:
- **A second copy of each kernel, written out, kept beside it.** A kernel has one body, the one with its
  subroutines. What a reader takes written out is computed where it is read and kept nowhere.
- **A normal form with a switch that turns the making of a subroutine off**, so that a kernel written out stays its
  own normal form. The normal form is two layers instead (PR 4, accepted by the user): the written-out form is the
  first, the rule reads it, and a reader that needs every operation takes the first alone.
- **The cut keeping its own search beside the kernel's subroutines**, to hold the names of the seams still. It
  switches in PR 4, and a decision on a seam that is gone is dropped.
- **The new roll held to f32** until the old one is gone. It takes a state of any type from its first commit.
- **A stale list kept program by program**, and a restamp of one program. Every PR restamps whole files.

**The lift reads a kernel written out, and that was chosen** (stage 3.0, by the user). The plan first had the term
hold a call as a node. Then two reductions that the written-out normal form makes one loop, the gate and up
projections of a gated MLP for one, would be two folds: other sites and other code. So "computed where it is read"
is the Loop body with the call written out and the normal form taken again, as a recurrence is read from its
storing kernel. Two things follow, and later PRs meet them:
- **A Tile kernel's identity reads no call** until the normal form makes subroutines. PR 3 re-keys only the few
  kernels the normal form spells another way when it runs ahead of the writing out.
- **From PR 4 the written-out form is the first layer of the normal form.** With the rule in the normal form, the
  normal form of a written-out body makes the subroutines again. What the lift reads is the layer under the rule:
  every call written out and the operations in normal form.

What is left between PRs is unfinished, not provisional:
- From PR 3 a kernel keeps the subroutines the splice builds today, a reduction each. PR 4 changes which ones a
  kernel has, not how any stage takes them.
- From PR 3 a subroutine that is no recurrence has one storage: computed where it is read. PR 6 adds the others,
  each a reading of the Loop body, as the storing kernel of a recurrence is.
- The roll over the graph and the pass that cuts a recurrence out of a step are today's code. They go in PR 5 and
  PR 6, when what replaces them lands.

## How each PR goes

- **One PR each, stacked.** Each branch is cut from the one before, PR 1 from `main`. Each PR is opened against
  `main`, because the test workflow runs only for a PR whose base is `main`. Its body names the PR it sits on and
  which commits are its own. None is merged until the user says.
- **Its stages are its commits.** The draft opens with the first push. A stage's "done when" is checked on the tests
  that cover it before the next stage starts.
- **No workaround lands.** A PR adds no mechanism that a later PR of this plan removes, keeps no second path beside
  the one it adds, and adds no switch that turns a step off. What it replaces goes in the same PR. If a stage cannot
  be done without one of these, the PR stops there and the order is taken back to the user. The PR body lists
  anything provisional it still holds. The aim is an empty list.
- **The closed draft is read, not merged.** The branch of #1542 shows what works and what it cost. Its code is taken
  only where it is the final design, and is reviewed as new code: the select merge, the call that names a recurrence,
  the roll in the crate. Its rule in Python, its form carried beside the body and its fixes to the worklist are not
  taken.
- **It is finalized once, after its last stage**: the test audit, the recorded files, the documentation, the full
  suite on a CPU host with no card, the linter. The few checks that need a card run on the dev box's RTX 5090 in
  small named batches, and the PR body says what did not run on a card. PRs 1 to 6d change hardware goldens and
  still run no whole reproduction gate and no refit: both are PR 7's, as #1539 left them. Each PR body says so. The
  host was berserk (128 cores) until the user shut it down on 2026-12-13; since then each PR rents a 64-core GCP host
  on the user's word and deletes it when done (Checkpoint).
- **The test audit.** The PR reads the tests it touched and removes the outdated and the low-utility ones. Outdated:
  it tests code the PR removed, or pins a text, a name or an order the PR changed on purpose. Low-utility: another
  test or a check of the PR already reports its failure, or it pins how a thing is spelled and not what it computes,
  or it costs run time out of proportion to what it guards. A test is removed, not skipped or marked. The PR body
  lists what went and why.
- **The recorded files.** A PR restamps every repository golden, candidate file and corpus case it changed, whole
  files, with the commands that exist. A row whose kernel was re-keyed keeps its schedule and loses its time, and a
  decision on a seam that is gone is dropped. Nothing is recorded before PR 7. `tests/stale_goldens.py` holds only
  the tests that cannot pass until then, such as the reproduction gate's proxy.
- **The tune DB's version** moves in every PR that re-keys a kernel. On main it is 22, PR 1 moves it to 23, and the
  DB's test pins the identities it was cut at.
- **A slowdown is reported, not reduced.** Each PR body gives its times against its base (the bullet below). None is
  held for them and none spends a stage on them: a reduction made while the form moves is measured against a form
  that moves again. PR 6b takes them down once.
- **What each PR is held to.** Not to kernels standing still, but to this:
  - Every case and every program of the suite matches eager. The realization corpus builds, and is correct on a card
    at finalization.
  - A PR that changes no computation shows it on the realization corpus: every case builds and is correct as before,
    and the PR body names what its restamp changed.
  - `test_normal_form_is_final` over every stored kernel.
  - The time of the Loop passes, base and head, in the PR body: on the slowest programs of the RTX 5090 hardware
    golden to lower (#1545 names 432 and 433, over 40 s each) and over that golden's programs as a whole.
  - The lines added and removed under `emmy/` and in the crate, in the PR body.
  - A check over every golden program runs in CI or on berserk. On the dev box only a handful of named programs fit
    the two-minute budget.

## Merged ahead of the plan

The plan starts from `main` at `d4bbb796d` (2026-12-10). Five PRs were merged ahead of it: constants as expressions
(#1543), typed loads (#1545), dead constant and arange code removed (#1546), ranges stated directly in the loaders
and the native modules (#1548), and a static half-precision scalar as a typed literal (#1547). What they left:

- **The stale list holds 1298 ids.** Two are main's own (the placement prior's proxy and the restamp test of a
  carried kernel). 680 are fresh-lowering nodes #1543 re-keyed, and 616 are ones #1547 re-keyed. None of the five
  restamped a golden or a candidate file. #1547 restamped 16 corpus cases. PR 1's restamp takes the 1296 off the
  list.
- **After fusion every load of a kernel says its buffer's type.** A load a later pass builds (a cut's workspace, a
  split's map, a recurrence's seed) carries none. No identity reads a load's type.
- **A load's value key still holds an empty place where its type would go**, kept only so that no kernel re-keyed.
  Dropping it moves every value number, and the normal form orders the operands of a sum by them, so every kernel's
  text and operand order move with it. It goes in the PR that re-keys every kernel: PR 3 does not.
- **Stored kernels still hold untyped text.** Every kernel's text changes at the next restamp, with the same
  identity.
- **A static FP16 or BF16 scalar, and a nonfinite FP32, FP16 or BF16 one, is a typed `Let` literal** in the kernel
  body and no longer a buffer.
- **Two commits of the closed draft are on main already** through #1545 (`66ce8c505`, `35915bb32`). The chunk rule's
  copy on main reads a call's target only. The draft's reads `Call.recur`.
- **For PR 7 only.** Stored programs traced before #1546 keep unused scalar constants of a static arange (47 unique
  programs). A fresh trace of an MXFP4 routed-expert program or of the EXL3 block lowers to other kernels than the
  stored ones (#1548). Both wait for the record.
- **One GPU test fails on main too**: `test_e2e_matmul_blockify[cuda-f32]` stops with a misaligned address on the dev
  box's RTX 5090. It needs a card, so CI does not show it.

## PR 1: undo an unrolled loop

A traced loop over chunks is unrolled by the tracer, and its results are concatenated. The fused kernel then holds one
copy of the loop's work per chunk under a select on the row: 4 copies at 4 chunks, 8 at 8. This PR makes the normal
form write the copies as one body, with the chunk as arithmetic on the row.

It is a step of the normal form, so it runs on every body and nothing decides it. It fires only where the branches are
one computation at a stride. A select whose branches compute different things, a causal mask for one, is left as it
is.

**What the closed draft has** (the branch of #1542, not merged). The step was built in the crate (commit eeee0c998),
and this PR starts from that commit alone.
- **What the commit holds**: the step, about 700 lines beside `flatten_selects`; a part of the step proof; a change
  that lets a call nothing reads drop like any unread value; and the tests of a chunk loop.
- **What it takes**: tests that pin successive values, and tests that cut successive ranges of one width, where the
  body is at the quotient.
- **What it gave**: a chunk loop with no state as 16 lines at 4 and at 8 chunks, and the chunk rule as 439 lines at
  both, from 616 and growing. The kernels written out differed from main in 17 programs of the RTX 5090 hardware
  golden. Two corpus cases of the Gated DeltaNet convolution were restamped.
- **What it cost**: fusing that golden's 426 programs went from 82 s to between 95 and 106 s.
- **What it leaves**: the first chunk's copy. A later commit there merges it too, but it reads the recurrence, so it
  is PR 5's (stage 5.2). It also leaves a cost: where the chunk is the quotient of the row, a value of the chunk the
  merged body reads is computed at every row, since placement cannot hoist what reads `c / width` (four sums of
  eight become thirty-two). PR 4's rule settles it: a value a loop repeats and placement cannot hoist stays a
  subroutine. The step is not restricted for it.

**1.0 Merge the branches of a select.** A step of the crate beside `flatten_selects`, on the step proof: each branch
at the value its test pins, the copies proved one body, the select replaced by that body at the coordinate. An edge
copy the proof does not take stays a branch.

Done when: a chunk loop with no state is one copy of its work at 4 and at 8 chunks, and the chunk rule's output is one
body beside the first chunk's.

**1.1 Count the scatters a region still meets.** The shape says no static scatter enters a region. This stage checks
it: over the goldens' programs, count the traced scatters whose index is computed from coordinates and still reaches
the scatter lowering as data. #1543 changes what reaches it, so the PR body says which tree was counted. Nothing is
changed here. A count above zero is reported with its programs: writing those as selects changes the regions of other
programs, so it is a change of its own and no part of this PR.

Done when: the count and the programs are in the PR body.

**1.2 Audit the tests.** Read again the tests of a chunk loop that count its copies or pin its kernel's text, and the
tests of `flatten_selects` the new step makes redundant.

Held to, as "How each PR goes" says: the two cases of 1.0 match eager, and the time of the Loop passes is set against
the draft's cost above. The kernels of a chunk loop and of a multi-token Gated DeltaNet program are re-keyed. Their
files are restamped, and the tune DB's version moves.

Done when: the two cases of 1.0 hold and match eager, and CI is green.

## PR 2: the crate writes a call out

Writing a call out is `expand_calls` today: Python, run on fusion's worklist, called at eleven places in four files.
The normal form of PR 4 needs it inside the crate, and the lift of PR 3 needs it for what it recognizes. This PR moves
it there and removes Python's, so there is one way to write a call out before anything new depends on it. No kernel
keeps a call it did not keep, and no computation changes.

**2.0 The crate writes a call out.** The target's body at the call's arguments, each statement placed where the
coordinates it reads are bound, so two calls that differ in another parameter share it. Equal demands and reduce loops
over one axis are shared by the steps the normal form has for them, the placement of values and the merge of sibling
reduce loops, and not by a second mechanism. A call of a recurrence stays, and the calls its body holds are written
out, as today.

Done when: for every kernel the goldens' programs fuse into, the crate and `expand_calls` give one kernel. A kernel
where they differ shows a bug, or two spellings of one computation that the normal form leaves apart. A bug is fixed.
A gap in the normal form is closed here where it is small, and listed for PR 4 where it is not.

**2.1 It replaces Python's.** At every call of `expand_calls`. `expand_calls` and the worklist's mode for it go in the
same commit. The statement package exports the crate's step beside `normalize_body`: the layering test's list of
steps and the wording of AGENTS.md on the one entry point change with it.

**2.2 Audit the tests.** The tests of `expand_calls` move to the crate's step or go.

Held to: every program matches eager, the corpus builds as before, and the Loop passes take no longer than before.
This is new code under every kernel, so the done test of 2.0 runs before 2.1 removes anything.

Done when: nothing under `emmy/` writes a call out but through the crate, and CI is green.

## PR 3: a kernel keeps its subroutines, and its readers read it written out

`main` has a subroutine form already: the splice builds a region with every reduction a call of its shared subroutine,
and the kernel's construction writes every call out but a recurrence's. This PR keeps that body, from fusion to the
stored file, and the Loop kernel's identity reads it. It is the form the splice writes today: PR 4 decides what stays
a subroutine.

**3.0 Read first.** Every place that reads a kernel's body as written out was listed, each with one of two answers:
it takes a body with calls, or it is a recognizer that reads the body with its subroutines written out by PR 2's step
and whose result takes the normal form again. The list is in the PR body. One reader fit neither answer, **the
lift's forming of a fold**:
- The lift makes one fold from one reduce loop, and every accumulator of the loop is a state of it.
- Which reductions share a loop is settled by the normal form of the kernel written out. The gate and up projections
  of a gated MLP are two calls in the splice's body and one loop with two accumulators written out. 19 of the 260
  corpus cases and 471 of the 1,922 stored kernels of the RTX 5090 hardware golden hold such a loop.
- A call held as a node of the term would be a fold of its own: other sites and other code. PR 4's rule does not
  remove the case, since the gate is read twice by its activation.

The user chose: inline and share again. So the stage settled:
- **How the lift takes a subroutine.** It reads the kernel written out, each call expanded and the normal form taken
  again. The term holds no call.
- **How a kernel reads its inputs, its outputs and its axes through calls.** Its buffers read through a subroutine.
  Its own loops are those of its own statements, and a reader that needs every loop reads the subroutines too.
- **What a file stores when two programs reach one kernel through two bodies.** The body each was formed from.
  Measured evidence joins on the Tile kernel's identity, which is read from the term, so the two are one kernel with
  two stored texts.

**3.1 The readers read a kernel written out.** One reading (`written_out`: the calls expanded by PR 2's step, then
the normal form) is taken by the lift's entry, the storing kernel of a recurrence (so the host runner, the cut's
outline and the structural features), the pass that cuts a recurrence out of a step, the roll's proof of a step, a
splice that takes a fused kernel as a member, and the pieces a cut writes. A subroutine that is no recurrence has
this one storage, computed where it is read, and it has no schedule key while it has no second value. A recurrence
keeps the storages it has.

**3.2 The kernel keeps the body the splice built.** Nothing writes a call out where a kernel is formed, and no copy
of a kernel written out is kept beside it. The Loop kernel's identity reads the calls. A Tile kernel is lifted from
the written-out body, so its identity moves only where the normal form, run ahead of the writing out, spells the
kernel another way.

**3.3 A kernel is stored as it is.** A kernel written to a golden file, a candidate file, a corpus case or the tune
DB holds its subroutines, and building a kernel from its stored text changes nothing. A restamp keeps a stored kernel
whose identity holds, so a file changes only where a kernel is re-keyed, and every other stored kernel keeps the
written-out text it has until a record writes it again.

**3.4 The select merge takes copies that call different subroutines: built, and not in the PR.** The closed draft's
part of the step proof was ported and does what it says: the kept body of a chunk loop with no state is one copy at 4
and at 8 chunks, calling one subroutine with the chunk as its first argument. But the kernel the lift reads is the
kept body written out, and for the chunked gated delta rule that kernel then holds 11 more reductions (522 lines
against 435). So the kept body of a chunk loop keeps one call per chunk, and written out it is one copy, as it is
today. The patch is with the stack's notes. It belongs with whatever makes the written-out form of a merged family
the kernel it is today.

**3.5 Audit the tests.** The tests that pin a fused kernel's text as written out, the splicer's own tests of its
expansion, and the tests of how a kernel is stored.

Held to: every program matches eager, each corpus case lowers to the code it had, a stored kernel reads back as
itself, and the time of the Loop passes and of the lift.

Done when: a kernel reaches the stored file with its subroutines, every reader that needs its operations reads it
through the one written-out reading, and CI is green.

## PR 4: only repeated work stays a subroutine

PR 3 left a kernel with the subroutines the splice builds, a reduction each, and every reader that needs its
operations reading it written out. This PR makes the normal form decide which subroutines a kernel has, makes fusion
join a region instead of writing it out, and makes the cut read the kernel's own subroutines. The lift still reads a
kernel written out. With the rule in the normal form, the normal form of a written-out body makes the subroutines
again, so this PR also says which form the written-out reading takes: the normal form's other steps, without the
rule. The plan listed "a normal form that may write a call out but may not make a subroutine" as a thing to avoid;
stage 3.0 found the lift cannot form its folds without it.

**How the written-out form is one reading (decided by the user, 2026-12-11: "Accept").** The normal form is two
layers. The first is the written-out form: every call but a recurrence's written out, then the steps the normal form
had before this PR, the operations in normal form. The second is the rule, which reads the first once and makes the
subroutines. `normalize_body` is both. `written_out` is the first alone, and the crate exports it beside
`normalize_body`. No caller passes a flag, no step is turned off and no step is written twice: a reader that needs
every operation takes the form one layer earlier. Who reads `written_out`: the lift, a recurrence's storing kernel
(so the host runner and the structural features), the pass that cuts a recurrence out of a step and the roll's proof
of a step. A Tile kernel is lifted from the first layer, so the rule moves no Tile kernel's identity. The crate names
a subroutine through the normal form of its operations directly, never through the public entry, so nothing has to
tell a subroutine's storing kernel from a kernel by its shape. A `LoopOp` read written out is a `WrittenOut`, formed written out,
because the lift rewrites the kernel it reads and forming a `LoopOp` makes the subroutines again.

**The form is read off the computation alone (the user's four properties, above).** The rule does not read the calls
fusion gave: they are one spelling of the computation, written out before the rule runs. So the form is unique by
construction where writing it out gives the written-out kernel back, and that is checked over every kernel the
goldens' programs fuse into. A kernel that fails is a gap in the rule, closed in the rule. Two things follow:
- **The parameters are part of how the crate makes a value a subroutine (4.0).** A subroutine is over the coordinate
  expressions its value reads of what is bound outside it (`h / 2`, not `h`; a column expression, not the column),
  and values that are one computation at other coordinates are one subroutine, called at each of them. Nothing
  searches for parameters in the cut and nothing takes them from fusion.
- **There is one enumeration of seams, read off the form in one place**, and the cut offers exactly that. A
  subroutine is one schedule site, named by its content. A decision read from the DB joins on the Tile kernel's
  identity, which names the same kernel as the kept body, so it always finds its seam.

**What building it added to the stages below, and why:**
- **4.1 and 4.2 are one commit.** The cut's old outline normalizes a body whose every seam is a call, which the rule
  writes out. Keeping it alive for one commit needs a normal form without the rule.
- **A value whose one reader is repeated with it is no repeated work.** The repeated work is the reader's, which is
  the value to name. Without it every statement of a repeated chain was a subroutine of its own.
- **The write-out expands a subroutine once per demand, and simplifies a call's arguments first.** With every loop
  of a region a subroutine, a shared producer was copied once per path through the layer (2.5 million statements
  for one program), and an index through a few reshapes doubled at each level (48 GB for another).
- **A chain of subroutines is refused where it is written out**, at 256 statements for each statement of the kernel
  and its subroutines. Joined, a chain is as many subroutines as it has links. The splicer's bound on bindings goes
  with the splice of several loops.
- **A call of a canonical subroutine is numbered by the subroutine's name.** Spelled out, each call printed
  everything under it, and a kernel's subroutines call one another a hundred deep. A recurrence is still spelled
  out, so the identity of a kernel written out, which Tile kernels are lifted from, does not move.
- **PR 5's roll runs ahead of the writing out** (see PR 5, step 1).
- **A rounding is part of its value, a reduction's too.** With the rounding of a reduction a copy, the cut stored
  the reduction's workspace at the rounded type and each reader kept a conversion after its load, which a
  contraction's operand does not read through. The cut offers a reduction as its reader takes it, and its analysis of
  a workspace every reader narrows is gone.
- **The question is asked of the values that become one subroutine.** A number leaves out the tests a value takes,
  and the outline does not: values that number alike and take other tests were made a subroutine each, called once.
- **A value that reads an accumulator while it runs is no subroutine.** It is no value of its coordinates. The
  stored wire of a twisted piece held such subroutines, and written out again folded its running maximum twice.
  Nor is an accumulation a later loop goes on folding: as a subroutine it hid two operations on one accumulator
  from the Loop kernel's validation.
- **The outline takes the reading of a group's parameters that leaves fewer values behind**, then the one of fewer
  cells. By cells alone, which reading won followed the sizes, and the chunked gated delta rule held other
  statements at four chunks than at eight.
- **A Loop kernel's identity reads its body written out.** It digested the kept body, so a kernel that keeps a
  subroutine and the tile lifted from it had two identities, and the wire of a kernel formed from no loop op was no
  longer keyed as the tile it was written from.
- **A pickled body keeps its canonical subroutines.** The pipeline expands forks in worker processes. A body came
  back through its text, its subroutines no canonical objects, and the cut, which reads the kernel's own
  subroutines, saw two objects of one and split an output region that shares a value.
- **The storing kernel reads a written-out kernel as it is given.** The lift's row binding hands it a body the
  normal form would undo.
- **A Loop IR sum is one region wherever its terms stand.** The normal form joined a sum into its one reader only
  where both stood in one scope, so one value was spelled two ways in the gated delta rule's step: under a loop
  that held two of its terms outside, and whole. The rule made two chains of subroutines, and written out again they
  were one: three kernels of the A100 golden were not final. The join now reaches a reader in a scope under the
  sum's. A Kernel IR body keeps it in one scope.
- **A restamp writes the fresh body of a kernel that kept its identity.** An identity is of a body written out, so a
  stored body can hold it and keep other subroutines. Main's stored pieces of the gated delta rule read back in a
  form that was not final.
- **Terms that read one coordinate move with it together.** A row read as its quotient by one load and as its
  remainder by another was taken for repeated work: neither load moves with the row, and the rule did not count the
  two together. A projection over flattened rows became a subroutine called once a cell.
- **A nest beside a scalar is ordered as one that stands alone.** The normal form put a kernel's free loops in the
  order of its store only where the nest was the whole body. A scalar the kernel loads ahead of its nest kept the
  loops as they came, the rule moved the scalar's reader into a subroutine, the nest stood alone and was ordered,
  and written out again it kept that order beside the scalar: two written-out forms, and a split piece whose live
  tile and stored definition had two identities.
- **The CPU backend reads a kernel written out**, as every reader that translates each operation does. It cuts at
  every seam, so the seams the rule adds are kernels there: a product two statements read, a softmax's exponent.
- **The range of a select follows its test.** The range analysis answered nothing for a select, so a test of a clamp
  (`(t < 4 ? t : 0) + 4 < 10`) stood in the kernel written out and was decided only once the clamp was a
  subroutine's parameter with an extent. One corpus kernel (the convolution of the gated delta rule under a clamped
  step) was written out in two forms. The range is the hull of the branches, each under its side of the test.
- **The placement walk follows the seam the golden cut a kernel at.** A seam is named by its content, so the seam a
  piece was cut at is offered at the kernel the piece was carved from too. The walk took the first seam that carves
  a recorded piece, and cutting a piece's seam first leaves other kernels than the golden's: 2 of the 12 nested
  routes of the RTX 5090 golden did not reach their recorded set.
- **A restamp stores a kernel no program reaches as it reads.** Such a kernel has no fresh lowering, and the
  restamp left it as stored. The goldens hold 300 of them on main, in main's form, and one read back in a form that
  was not final (the second item below).
- **A recurrence whose step reads decoded codes keeps its seed.** The cut reads a value decoded from codes the
  kernel quantized through the subroutine of the codes, and rebuilds each subroutine that calls one. It rebuilt a
  recurrence without its seed, and the cut refused six kernels of the goldens' programs (the gated delta rule over
  quantized activations). The seam count found it: no test compiled such a kernel through the cut.
- **A candidate group's cap is the build's, at each size.** A restamp that makes two kernels one leaves the
  candidates of both in one group; `emmy candidates build`, which follows a restamp of a hardware golden, keeps the
  most a group holds, across their latency.

**Left open by this PR, and closed by PR 4b (below):** a reduction merged into a loop it does not move with, a
nest with a value between its loops, a select's extent taken from up to 4096 of its values, and the seams the
form offered over more cells than their values have.

**Still open after PR 4b:**
- **What the PR costs**: CI's test job, a golden's import, a test worker's memory, the Loop passes and the lift, with
  the numbers under PR 6b, which takes them down.
- **Forming a recurrence outlines its step's value in Python** (the worklist of `loop/assembly`), beside the crate's
  `value_subroutine`. The cut asks two of the rule's questions again in Python: whether a rounding belongs to its
  reduction, and the walk that outlines each reduction a kernel folds. PR 6b moves them.
- **A per-row value ahead of a sweep is no seam** (the scale after a row statistic). About a dozen stored cuts took
  it, none the fastest of several options. The rule holds it outside the sweep, so it is no repeated work.

**Where each part lives:**
- **The crate's normal form**: the rule for what stays a subroutine, with the two steps it needs: writing a call out
  (PR 2) and making a value a subroutine (4.0). All run inside `normalize_body`.
- **Fusion**: the join. It builds the body the normal form takes.
- **The cut**: it reads the kernel's subroutines as seams.

The crate work of this PR and of PR 5 was estimated at 1,500 to 2,000 lines of Rust, before the making of a
subroutine was part of it.

**What the closed draft has** (the branch of #1542, not merged):
- **The rule and the join, in Python**, with the rule's form carried beside a body still written out. Neither is
  taken as code. The rule is ported to the crate, about 100 lines, with one change: it counted two reads at one cell
  as one. The join is written for a kernel that keeps its body.
- **A check of the form written out again**, on 406 of the 430 programs of the RTX 5090 hardware golden: 446 of 453
  kernels came back as they were, and seven came out shorter.
- **A warning about the join**: alone, it moved four large Gated DeltaNet programs.
- **Nothing for making a value a subroutine in the crate.** Only Python does that, in the cut's outline and in the
  worklist. It is new code.

The stages are in the order that keeps the tree compiling at every commit.

**4.0 The crate makes a value a subroutine.** The value with everything only it reads, down to the loads and to the
calls of other subroutines, over what it reads of the coordinates bound outside it. As built, it is two layers, as
the normal form is:
- **The making** (`value_subroutine`): the value over the bare coordinates it reads, with no canonical parameters
  and no name. The join takes this layer alone: what it joins is written out at once, and naming each loop of a
  region cost about as much as the whole of fusion.
- **The canonical subroutine** (`outline_value`): what the rule and the cut take.
  - Parameters are whole expressions of the outside coordinates (never a test), or the bare coordinates where those
    give fewer cells.
  - Sites are one computation where their values number alike, the expressions made parameters.
  - The order of the parameters is their roles': the number of the value with that parameter singled out, compared
    by content. No order read off the kernel is the same for two sites, since operands stand in the order of value
    hashes there.
  - A parameter every site reads as the same multiple plus the same offset is what is multiplied; one the others
    give is computed in the body; each spans what its sites read; a clamp's extent is taken from its values.

**Where the form was unique and not minimal.** PR 4 counted two limits over the goldens' 506 programs: a select
over more than 4096 cells had no extent as a parameter (905 subroutines in 28 programs), and a coordinate beside a
flat index of it was not found as given (41 subroutines of the gated delta rule). PR 4b closes both and counts what
is left.

Done when: for every kernel the goldens' programs fuse into, making each value used more than once a subroutine and
writing it out again gives the kernel it was.

**4.1 The cut reads the kernel's own subroutines.** They are its seams. For a value it offers that the kernel does
not keep, it makes the subroutine with 4.0 and hands it to its writer with no normal form in between. A reduction read
once is such a value: that seam is a boundary between two kernels, not repeated work. The cut's outline of a kernel
written out, its search for the values a kernel stores and the split of a fused pair go, in one commit with 4.2.

**4.2 The rule is a step of the normal form.** It reads the kernel written out, once: the groups of values that are
repeated work are found on that one reading, and each is then made a subroutine, the values it reads first. Nothing
the rule makes is read again to find more, so the form is a function of the written-out kernel alone. A value is
repeated work, and so a subroutine, where it is read more than once, or where a loop repeats it and placement cannot
hoist it. A recurrence and its seed stay as they are. A load, a constant and a copy compute nothing and are never a
subroutine.
- **A rounding is part of its value.** A conversion to a narrower type computes, a reduction's too: the rounded sum
  is the value every reader takes. A conversion that loses nothing is a copy, and a copy passes its readers on to
  what it copies.
- **Every use counts.** Two uses at one cell are two, and a kernel's store of a value is one. A sigmoid that one
  output stores and another reads is a subroutine, and so a seam. So is one that two outputs read and none stores.
- **Values of one computation are one question.** They are grouped by their numbers, coordinates left out. A group
  is repeated work where its values are read twice between them or a loop repeats one, and not where another
  computation carries it: each value has one reader, and the readers are one computation themselves.
- **A loop repeats what does not move with it.** That is a value that does not read the loop's coordinate, or reads
  it only as a quotient or a remainder that takes fewer values than the loop has trips. The terms that read one
  coordinate are counted together: a row read as its quotient by one load and as its remainder by another moves
  with the row. Its reader must move with the loop: where the reader is repeated too, the repeated work is the
  reader's.
- **A value that reads an accumulator while it runs is no subroutine.** It is no value of its coordinates. Nor is
  an accumulation a later loop goes on folding.
- **A place is a body with the coordinates around it.** The kernel's body is one, and so is the body of each
  recurrence and of each seed, its parameters the coordinates around it.
- **One kernel has one form.** Writing a kernel's form out and taking the normal form again gives the form, for
  every kernel the goldens' programs fuse into. Nothing follows the subroutines a body was given, since they are
  written out before the rule reads it.
- **The seams are counted.** The subroutines each kernel of the goldens keeps, against the seams the cut offers it
  today. Each is a seam the kernel-set fork prices.

With the rule in, a value a kernel stores and also reads is a subroutine by its store.

**4.3 The join.** Fusion writes the value each loop of a region stores as a subroutine over its cells
(`value_subroutine`), and a load of another loop's buffer as a call at the cell it names. It is one function. The
loads of what the region does not compute are typed where the region is joined, so the merged kernel is formed
once. A store through layout copies is retargeted
as today, and a scatter's store is written with what it reads. The splice of several loops through splice edges
leaves the worklist, which keeps outlining one loop's value. In the draft the join alone moved four large Gated
DeltaNet programs: each one that moves here is explained in the PR body.

**4.4 Audit the tests.** The tests of the cut's outline and its search for a kernel's values, of the split of a
fused pair and of the worklist's splice of several loops go with that code. A test that pins a seam's name or a
subroutine's content name is kept only where the name is what it guards.

Held to: every program matches eager; one kernel has one form; `test_normal_form_is_final`; the time of the Loop
passes, where the draft's forming in Python cost about half of fusion's time again and several times fusion's on the
largest Gated DeltaNet programs; and the count of seams.

Done when: a kernel's subroutines are those the rule names and no others, fusion writes no producer out at a read,
the cut has no search of its own, and CI is green.

## PR 4b: the parameters are the least the sites allow, and the first layer is final

PR 4 left the form unique and, in two counted places, not minimal, and final only on the kernels the compiler
builds. This PR closes those limits before PR 5 builds on the form. It adds no capability and changes nothing
outside the crate's normal form but the restamp's reading of a kernel no program reaches.

**The two first-layer fixes were built before they were measured.** Against PR 4, 80 of 505 programs lower to a
re-keyed Tile kernel. One change off at a time: the nest order re-keys 56, the reduction's placement 6. With every
first-layer change off, 16 stay re-keyed, by the range analysis.

**What decided each fork** (the four properties of "The shape"):
- **A parameter's extent comes from an exact range, and no count is left** (minimal). The range analysis says where
  its answer is exact: both ends are values the expression takes. A select is read case by case, a comparison its
  test makes splitting one name's range in halves until the ranges decide it. So a clamp has an extent whatever the
  axis, and so has a clamp inside a flat index, a pad, a test of a quotient or of a flat index. Where the analysis
  cannot tell, the group takes the bare coordinates, as it did past 4096 cells: no group of the goldens' 506
  programs does. A name a symbolic size bounds takes no range. A name another coordinate bounds, a loop that runs
  as far as an outer one has come, takes its range where the expression does not read that coordinate too: read
  as a name with no range, it sent 105 groups of the gated delta rule to the bare coordinates. An extent is asked
  only of the parameters a subroutine keeps.
- **The range of a select is the exact one everywhere** (unique). With a clamp a parameter, the ranges decided
  more of the parameter than of the clamp it stands for, and a clamp of a clamp stood in the kernel where the
  subroutine had none. One range for both keeps the kernel written out again the kernel it was.
- **A test has one spelling whether it compares a coordinate or an integer of coordinates** (unique). `clamp + 1 <
  4` came back from a subroutine as `clamp < 3`. A clamp, a remainder or an index's quotient now stands in a
  constraint as a coordinate does.
- **A parameter the others give is computed in the body, however it is given** (minimal). A coordinate another
  parameter gives back is taken from it (a row from a flat index of it, a column from the column shifted), a
  parameter that gave another is given in turn, and a flat index beside what gives its group keeps the column.
  One rule, a pass over the parameters from the largest extent: given whole, the parameter is gone; given in part,
  it keeps the terms of its sum the others do not give.
- **A quotient beside its remainder has one spelling where the rule compares sums** (minimal). `x` is
  `k * (x / k) + x % k`, and two of the three are the third. One site writes a flat index as a row and a column
  and another writes it whole beside its quotient: less the row's cells, the second is left the remainder and not
  a difference (`row / 8` less its remainder was a parameter over 1,265 cells for 80 values, and `m` beside
  `m / 128` kept the whole index, 80 times the cells read). Written out again, the simplifier joins the quotient
  and the remainder back into the index.
- **A select reads an integer of coordinates its tests compare as a coordinate** (unique). The three whole-model
  kernels took two readings for this, and not for any rule of the parameters. Fusion leaves a select over a chunk's
  number with a last branch no point reaches. As a subroutine over that number the select step dropped the branch;
  in the kernel the number is a quotient of a coordinate, the step tracked nothing, and the branch stayed. So the
  kernel written out again was another computation, and the parameters' roles came out in another order. The step
  now tracks such an integer over the values it takes, and a quotient of two integers of coordinates is an integer
  in a value as in an index, which the simplifier already held.
- **Two parameters are one value where the normal form spells them alike, and no further** (unique over minimal).
  Holding two selects equal case by case made one subroutine of two spellings, whose body took one site's
  spelling: the kernel written out again was another text. They are compared in the spelling the first layer gives
  an index.
- **A parameter does not start at the least value its sites take** (unique over minimal). Built and removed: which
  sites are one subroutine then decided its body, and one whole-model kernel needed two readings. A parameter
  every site reads at one offset is still what is added to it.
- **A reduction is placed as a value is, and a nest is ordered through what placement holds between its loops**
  (unique: final on every body). These are the two fixes PR 4 named. The loop a reduction leaves keeps the
  statements both read, so the new loop binds names of its own: without that the merge of sibling loops took one
  loop's axis for the other's in a stored piece of the gated delta rule.

**What is left, counted.** Every call of every kept subroutine was evaluated over the coordinates it reads, and the
cells read set beside the cells the subroutine stands over: 3,191 distinct subroutines in the 598 kernels of the 506
programs. 3,087 stand over exactly the cells their calls read, 281 of them over a symbolic size. 91 stand over more:
- 37 hold a parameter clamped under a test of another parameter (`p1 < 2 ? p2 : 0` beside `p1`): the cells read are
  no box of the parameters. Median 4 times the cells read, most 30.
- 43 hold a parameter read above its least value, a flat index at an offset (`128 * p + c + 2048`), and keep the
  cells under it. Median 1.5 times, most 6. Starting a parameter at its least value was built and removed: one
  kernel then had two forms.
- 11 hold a parameter the others give by another function at each site: six a pad of three before a row read at
  offsets one, two and three (6 to 35 times), one a flat index beside its head (80 times), and four in the
  whole-model kernels, where one weight's three blocks are read at row offsets 0, 256 and 512, so the sites agree on
  the multiple 16 and not on the offset, and the multiple stays (497 and 565 times).
13 more are too large to count, all in the three whole-model kernels: the dequantized weights and what reads them,
and one select over eight chunks with 25 parameters, a triple a chunk, each zero outside its chunk.
No group takes the bare coordinates for lack of an extent (PR 4: 1,272 groups, 905 subroutines).

**The 41 dropped decisions, by name.** PR 4 dropped 41 cut decisions that were the only or the fastest price of
their kernel and found no seam over their cells. Read again under this form, symbolic sizes spelled one way:
- 3 are carried by this restamp: `k_0d0f31415cba` (a100), `k_24e24dd11317` (rtx4090, rtx5090).
- 13 have a seam over the cells their pieces handed each other: `k_aed190e285a0` (a100, h100, rtx5090, v100_sxm2: its
  two projections, over 1,024 and 2,048 cells), `k_b9787ee218df` (h100, rtx4090, v100_sxm2), `k_2f3767bc3d99`
  (rtx4090, v100_sxm2), `k_f05458509c34` (rtx4090, DeepSeek v100), `k_db749a9f7c13`, `k_e915f0bb8155`. The restamp
  still drops the decision: the pieces the cut mints are other kernels than the stored ones, or the kernel itself
  is no longer minted because the decision above it mints another. A record run prices the route again.
- 1 was not read: `k_e7e9a9193346` (v100_sxm2) is no longer minted.
- 14 handed a buffer that is half of one seam now. The stored pieces handed two buffers of one size, and the form
  names both values as one subroutine over twice the cells: `k_9bd874fa3754` (a100, h100), `k_0e8f1f1cda70`,
  `k_3373757ed8e4`, `k_683a347f440a`, `k_ee7cf08ac528` (1,572,864 of 3,145,728); `k_182fecc49927`, `k_a75e2ee3e890`,
  `k_a7ec3a5c9cc4`, `k_f5962e9da13a` (393,216 of 786,432); `k_45276efebac8`, `k_8a32f5648553`, `k_c81b8f9d249d`
  (98,304 of 196,608); `k_333fd6c63134`. Read by hand on `k_8a32f5648553` alone.
- 7 handed a per-row f32 value ahead of a sweep, which is no seam: `k_7d492d669112`, `k_a3dc0af74e98`,
  `k_fa5f3cf43383`, `k_15654c8ee3b3`, `k_692e47585f27`, `k_fa2f51890079`, `k_91c7e394de41`.
- 2 handed 262,144 f32 cells and have no seam of that dtype over them: `k_345a495d3d00`, `k_ff880ad9d650` (rtx4090).
  Not read by hand.
- 1 cut the contraction from the copy of its own result: `k_efb36fbc8ba1` (a100). The kernel is the contraction, and
  the form offers the cut at the dequantized weight (6,144 by 5,120 cells).

**Left open by this PR:**
- **Its times**: the Loop passes, the lift and a golden's import each take a few percent more than at PR 4 (the PR
  body has them). PR 6b.
- **A parameter read at one multiple and site-specific offsets keeps the multiple** (above). A change of the form,
  so it is PR 5's or a follow-up's ahead of PR 6, and not PR 6b's.
- **The select step's merge of copies reads a coordinate only.** A chunk's number as a quotient is not merged in the
  kernel; as a subroutine's parameter it would be. No kernel has such branches today. PR 5 works in this place.
- **Parameters the computation does not tell apart stand in the order the kernel states them**, and what the others
  give of a parameter is read off them in order. No kernel states them in two orders today.

Held to: one kernel has one form, on every kernel of the goldens' programs and of the corpus, and every stored body
is final after one reading; the two counts; the seams against main; the time of the Loop passes, the lift and a
golden's import against PR 4's head; the line count under `emmy/` does not grow (it grows by 27 lines, all in the
IR document; the Python is six lines shorter).

Done when: the gates above pass, every stored file is restamped from main's, and CI is green.

## PR 5: a chain of subroutines is a recurrence

PR 4 left each step of a traced loop as one subroutine over the state's cells that calls the one before. This PR makes
the normal form write such a chain as one recurrence, with the step's shared value as one subroutine, and removes the
roll over the graph.

The computation changes for a multi-token Gated DeltaNet program, and for a program with a chain whose state is not
f32.

The steps under 5.1 are in the order that keeps the tree compiling at every commit.

**5.0 The chunk rule by hand.** The rule in the target form as Loop IR text, run on the host runner against eager.
It needs the one construct the form lacks: a value of a step that the rest of the kernel also reads. That is a call
that names the recurrence its target's `recur` reads, so `v_new` is one subroutine, called from the state's step and
from the output. The closed draft has both in its first commit (9f037bf72): the call, and the rule written by hand
as one Loop kernel.

Done when: the hand-written body matches eager at chunk 8.

**5.1 The roll is a step of the normal form.** A chain of subroutines at a stride becomes a recurrence, on the proof
the roll uses today. A chain no cell reads twice has no subroutines, so the skip rule is not needed.

**What the closed draft has.** The roll was built as a step of the crate, about 350 lines and a part of the step
proof, run at the top of the normal form. It was undone on the branch with the rest of the local rework, and is in
the branch's history (commit a1743be8d). On the host it passed 8 of the old roll's 12 tests: the delta rule, a step
with a float offset, masks and extents that grow, and forward substitution rolled and matched eager, and a chain no
cell reads twice stayed straight-line code.

Steps:
1. **Bring the draft's roll onto PR 4's tree. Changed by PR 4's decision:** it runs ahead of the writing out, as
   the first step of the normal form, and reads the chain as fusion joined it. It cannot run after the rule: the
   rule reads the kernel written out, and a chain written out doubles a link, which PR 4 refuses with an error. So
   the roll collapses each step itself: what a step holds between one state and the next is written out with the
   call of the state before kept. This is the one exception to "what the join gives decides nothing about the
   form", for PR 5's session to examine. "One kernel has one form" still holds past it: a recurrence is not written
   out, so the form written out and normalized again is the form. While the roll over the graph still runs ahead of
   the join, no chain reaches it.
2. **The proof.** Alike states are found and ordered by which reaches which. Each is held to the step proof with its
   call of the state before read as a load of one buffer. The recurrence is the step with its place as a parameter.
   Its seed is the state the first step reads, never an assumed zero.
3. **A state of any type rolls.** The proof reads the structure of the steps, not their type, and the normal form has
   one rule for every body. Main's roll skips a state that is not f32. A lift or a lowering that cannot hold such a
   state refuses the kernel by name. That is no reason to leave the chain unrolled.
4. **A value of the step falls out.** A subroutine a step calls that reads the state before it is a value of the step
   (stage 5.2), with no search by trial. The draft's search for a step's value in Python, about 150 lines, is not
   ported.
5. **A chain is rolled only in the body that holds all of it.** The kernel that stores a subroutine is left alone,
   as the rule leaves it (4.2): there the chain comes apart two states at a time. The draft's roll tells that kernel
   by the store of its result.
6. **Close the cases the draft left open**, on joined bodies the tests build:
   - A chain of two states: one step is no proof.
   - The first state has its zero folded before the roll sees it, so the recurrence starts a step late.
   - Alternating steps: two of four were proved.
   - Row chains whose first rows fold another way: the rows of the chunk rule did not roll at chunk 4.
   - Size: the chunk rule at chunk 8 and the nested case did not finish in two minutes, and fusing the rule at
     chunk 4 took 10.8 s.
7. **The switch.** The roll over the graph and the Python binding of the step proof go. Two things the graph gave
   for free are built here: equal constants of the steps are merged before the region is joined, and the candidates
   are taken in a sorted order. The PR does not land with two rolls.

Done when every case below holds, each matching eager where it computes, and each gives one kernel under five
hash seeds. The cases are those of the old roll's tests, of its own refusals, and of the goldens.

It rolls:
1. **A state across chunks from zeros**, every chunk's output reading it and the last state unread (the delta
   rule), at four chunks and at three, where the chain is two states.
2. **Every kind of start**: zeros, a fill (ones, 0.5), a value the program computes first (a softmax), an input,
   an input the program changed first (its lower triangle).
3. **A step with a float offset**, and steps that each hold their own copy of an equal constant.
4. **Steps that grow**: masks and reduction extents that widen by one a step (a prefix sum written in place), and
   slices that widen (forward substitution, a step reading rows above the one it writes).
5. **Alternating steps**: a row step then a column step (Sinkhorn), at 4 iterations and at the 20 of a real model.
   The softmax that seeds it ends in a division like the row step's and must not be taken for a step.
6. **A recurrence inside the step of another**: the rows of a chunk inside the chunk loop, with a state as wide as
   a chunk and one wider.
7. **The chunked gated delta rule of a real model**: the decays' running sum, the rows, the chunks, and a second
   value of the step (`v_new`) that the output reads. At chunk 8 and at the chunk size of the goldens.
8. **A chain among other members**: the chain rolls and the rest of the region merges with it.
9. **A state only the next step reads** is read at its last step alone.
10. **A state that is not f32**: a half-precision state across chunks, and an integer count.

It does not roll:
11. **A chain no cell reads twice** (a GELU, a tanh of a tanh): straight-line code with no recurrence.
12. **Steps that are not one body at a stride** (another tensor every other step). Rolled, it is a wrong answer.
13. **Steps that read other buffers**: the layers of a model with their weights, steps with different constant
    tensors.
14. **A chain that is no recurrence and cannot be written out** is an error, never a smaller region.

Around it:
15. **A running sum or a recurrence the lowering wrote** fuses with its producer and its readers, beside a rolled
    one.
16. **What consumes a recurrence still takes it**: the lift runs it step by step, one launch a step; the cut takes
    a subroutine that reads no state out of the kernel that carries it; the carry split composes the row
    substitution and the chunk loop.
17. **A refusal says why**: which step is another body, or which integer does not move as the others.

Held to: the seventeen cases; one kernel has one form, as in PR 4; `test_normal_form_is_final` over every stored
kernel and over the cases; and the time of the Loop passes.

**5.2 The chunk rule from the tracer is the hand-written one.** Three things are left after 5.1:
- **A step's value read outside the step.** `v_new` is one subroutine of the chunk rule, spelled as in 5.0. It falls
  out of 5.1, step 4.
- **The first chunk's copy joins the others.** PR 1 leaves it a branch of its own, because the trace folds the zero
  state into a shorter body. With the recurrence in place, an edge branch is the branch beside it at its place, and a
  state read before its first step is its seed. The closed draft has this (commit 80d89e2a3). PR 6 needs it: the
  output runs in the step only if it is one body for every chunk.
- **A fold the first chunk needs.** A reduction that folds nothing but its operation's neutral element is that
  element: the first chunk left a loop that sums zeros. The closed draft has it (commit 76a752842).

Done when: the chunk rule from the tracer is the hand-written body of 5.0.

**5.3 Audit the tests.** The graph roll's tests become the seventeen cases of 5.1, and the rest go with the pass.

## PR 5b: fusion decides its regions in one reading, and joins each once

PR 5 found two points of the form it does not carry, and the user put both ahead of PR 6 ("Both, before PR 6").
This PR lands the first. The second was built, is not contained in the form, and the user moved it into PR 6
("Move to PR 6"): stage 6.1b.

**What changed.** `regions` decided the regions a loop edge joins from the graph, and merged the loops that only
sit side by side in a second stage, once no edge joined two kernels any more: on the graph the first joins left, so
its members were kernels a join had made. A region joined in two stages can take another form than the same region
joined at once (16 of 51 tries match on PR 5's head, and the first layer's share is on main). Now the partition is
whole in one reading: the edge-joined regions, then their side-by-side groups by depth in the graph of regions.
Each final region is joined once, from the loops the lowering wrote. Nothing on an op says a join made it.

**What building found: read once, the partition was no partition.** On two paged programs (a100 385, rtx5090 434)
one reading gives two regions that each need the other's output. `_joined` checked that a union is convex among the
nodes, and did not see a path that enters a region at one loop and leaves it from another. Main has the same code
and never meets it: the pass joined the region of the first loop, read the graph again, and the other region came
apart. So "the graph decides every region before any is merged" was not true, and the kernel set followed the
order the producers were visited in. A union now takes every region on a path of the graph of regions between its
two, or is refused. And `_joined` read a loop's readers from a set, so where two unions conflict the pick followed
the hash seed: it reads them in topological order.

**What decided the fork** (the four properties of "The shape"). Where two legal unions exclude each other, or the
kernels of one depth clash, something has to pick. The choices were one reading with ties by the lowering's graph,
or a replay of the old pass's sequence inside `regions` to keep its regions exactly. One reading, decided by
"unique": the partition is a function of the graph, where the old one was a function of the order a pass walked a
graph it had changed. "A function of the graph" means the graph with its order: ties go by the lowering's edge and
topological order, not by content. That is accepted, not open. No region is split or shrunk and no legal union is
declined.

**Counted, against PR 5's head** (506 unique golden programs, 260 corpus programs):
- joins 596 to 570; join members that a join made 25, in 14 programs, to 0;
- the same final regions, as sets of the lowering's loops, on 503 golden programs and on all 260 corpus programs;
- three programs end with other regions, each legal and maximal. a100 385: 3 kernels (58, 26 and 8 loops) where
  PR 5's head has 5 (55, 17, 16, 3, 1): of the two unions that exclude each other the edge order takes the other.
  a100 306 and rtx5090 435: three stores of one depth of which two clash, and first fit meets them in the
  lowering's order, so another two share a kernel. rtx5090 434 has the first shape and keeps its regions;
- Tile kernels: 9 of 505 programs lift to a re-keyed kernel, 679 kernels to 677, and 496 listings are identical.
  Eight of the nine are among the 14 that staged a join; the ninth is a100 385.

**What it does not cover.** The cut joins pieces again: where several chosen seams' pieces read the same
workspaces, and where a decision pairs a subroutine with an output region, `_splice_pieces`
(`tile/_subroutine.py`) joins kernels the cut formed from a joined kernel's body. The count rides on the
restamp, where every stored decision is taken again: over the 35 golden files the cut joined pieces again 412 times,
in 14 files. That is 292 joins when one that repeats inside a file is counted once; 279 of them join two pieces, and
the largest joins six. Nothing is built for it.

**A recurrence's cells in the order of their content: built, and moved.** The crate's cell step takes an order as
well as a drop, read off each recurrence's step written out, and one recurrence written with its cells in two
orders is one text; the hand-written chunk rule in another order than the model's is still the traced kernel. It
is not contained: `005_cut_recurrences` lays a cut state's workspace out by the cells' order, and the passes that
store a state read that layout by place (20 tests of eight files fail). And the order moves with the size, since
roles are compared by their numbers: four sizes of the chunk rule give four orders of the state's cells. So where
a state's cells stand in memory has to be its storage site's before the cells can go by content. Stage 6.1b.

Held to: no legal union is left after fusion, checked directly (the pass read again on its own result joins
nothing, over every golden and corpus program); the same kernels under five hash seeds on the graphs where two
choices exclude each other; one kernel has one form, and every stored body final after one reading, as in PR 5;
the seams and the Tile kernels against PR 5's head; the time of the Loop passes.

Done when: the gates pass, every stored file is restamped from main's, and CI is green.

**Where it stands.** Every gate passes at the head, on main at `3357e8bbd`. Every stored file is restamped from
main's: six hardware goldens and their six candidate files change, and the recipe goldens and the corpus do not. The
hardware goldens go from 8,349 kernels, 2,673 decisions and 2,814 measured rows to 8,340, 2,673 and 2,807. Every
lost row is on the paged program whose two unions exclude each other, in four goldens: eight rows are dropped with
their kernels, and five are proposals until a record run measures them again. The candidate files keep their 11,991
rows. The full suite passes on the restamped files (7,545 passed), and the other cards' lane has 3,449 passed and the
one failure main has. The time did not move: on one host the RTX 5090 golden's 439 programs take 547 s in the Loop
passes against main's 549 and 656 s in the lift against 653, and a card's goldens import into a fresh tune DB in
138 s on both.

## PR 6: scheduling and realization on the GPU

**6.0 Measure first.** Two hand-written forms of the chunk rule against today's kernels and FlashInfer's, on one
card, at 256 and 1,024 rows. One keeps the running sum and the solve as kernels of their own, over all chunks at
once, and runs the state, `v_new` and the output in one kernel. The other puts the solve inside the step too. The
first needs stages 6.1 to 6.5. The second also needs 6.6, the costliest stage, and was to be built only if it won.

The two forms are built on a throwaway branch that bends the lift and the lowering just enough for this one program,
and are measured with `emmy run --bench`. None of that branch merges, and no timing code is written.

**6.0 as measured** (2026-12-13, RTX 5090, one sequence, 48 heads, 128 wide, chunk 64, f32 inputs, microseconds).
The whole rule with the prior's pick does not finish at 256 rows: its output kernel hangs. Hand pins apply to every
kernel of a compile, so each kernel was timed as a small program of its own, with the body the rule's kernel has
after its cuts, and each run matched eager. No lift was bent: today's compiler already makes the first form but for
its last two kernels (it cuts the state out and the output computes `v_new` again), and it lifts the state, `v_new`
and the output as one kernel where the program stores the state at every step too.

| Kernel, best hand pin | 256 rows | 1,024 rows |
| --- | --- | --- |
| Today's state kernel, the state in registers | 22.3 | 127.2 |
| Today's output kernel, three kernels after two cuts | 21.5 | 121 to 160 |
| The first form's one kernel (the state, `v_new` and the output), every state stored too | 86.0 | 596 to 604 |
| The solve, its state in shared memory (44.5 at 64 rows) | 47.0 | 132.0 |
| The system's product, and the solve applied to the values | 5.2 and 4.4 | 19.1 and 13.6 |

- **Of the two forms the first is the faster today.** The solve is bound by its 63 serial row steps: one chunk takes
  44.5 and four at once 47.0. Inside the step it runs chunk after chunk, about 178 at 256 rows and 712 at 1,024, and
  what it saves is a launch and a small round trip. It pays only with a blocked inverse on tensor cores inside the
  step, which no lowering builds yet.
- **6.6 is built all the same** (as PR 6c since), by the user's word after the measurement: the chunk rule is to
  be one kernel that a FlashInfer style schedule can be pinned on, and the solve inside the step is an arm for
  evidence to pick, not the only form. These numbers stand as what today's solve costs there.
- **The first form's one kernel is no faster than today's two.** It runs the output's products one chunk after
  another, where today's output kernel runs every chunk at once, and today's register lowering costs it four times
  the state kernel's time for 1.75 times the tensor-core steps. At the state kernel's cost per step it would be
  level with today's two. So keeping the state in the kernel is an arm for evidence, not a replacement.

**6.1 One mechanism finds and realizes every cut, the forced one included.** The fork's seams and its arms are Loop
IR already: it reads the Loop kernel a tile was lifted from, a cut rewrites that body, and each piece is a Loop
kernel. Beside that body it reads nine things of the lifted parent, and five cannot come from the Loop kernel without
a re-key (the name and the identity a decision joins on, the buffers' order that numbers seams, one arm's test on the
term, the placement's unit axes). So a decision is named by the kernel of its uncut arm, the Tile identity, and the
fork stays after the lift of its parent ("minimal": one identity for evidence). A recurrence the Tile kernel cannot
hold is a seam whose only arm is the cut: the cut's module finds it, the lift rule takes it before it lifts, and
`005_cut_recurrences` goes with its own code. That cut is forced because the lift cannot hold the parent yet, and
each one says what the lift lacks; 6.4 and PR 6c take the chunk rule's away. A seam of a parent the lift cannot hold is
not offered other than the forced ones, so on the chunk rule the solve applied to the values and to the keys is
computed by the state's kernel and by the output's until then. The forced cut adds no value to `PLACE` (6.5 adds
`keep`). The prior's work feature counts what a subroutine does where it is called.

The state port stays. It is how a kernel that is not cut runs a recurrence whose state does not fit on chip: the
state in global memory, one launch per step. The one-kernel form of the chunk rule needs it there. Cut out instead,
the state's kernel stores every step, and the output computes `v_new` again.

**6.1b A stored value's layout is its site's, then a recurrence's cells take the order of their content.** Moved
here from PR 5b by the user. Today `005_cut_recurrences` lays a cut state's workspace out by its recurrence's cells in
the order they were written, the model's, and the passes that store a state take a cell by its place: register
storage (the last cell is the row, the one before it the column), shared storage (a store at the step and the cells
in the state's order, the batch a leading prefix), the carry split, the compose walk, and a seam's layout where the
seam is called inside a step. First none of them reads a cell by place: each learns the row, the column and the batch
from what the step does with them, and where a state's cells stand follows the cut's one layout rule, read off the
kernel that reads the value (no layout knob: "sites easy to enumerate"). The forced cut takes that rule here too, and
from then on its realization is the cut's with nothing of its own. Then the cells go
by content, from the patch PR 5b built and held back (its hand-over has it, with its crate tests and the readers by
module). Two things are known going in. The order moves with the size, so no layout may follow it. And the tie rule
(cells neither the step nor the seed tells apart stand as written) decides nothing today: none of the 116
recurrences the goldens' programs pass through has two such cells. A seam's workspace is laid out as its reader
walks it (`workspace_orders`), its parameters' order only breaking a tie, so a state's layout is what is at stake.

As built so far:

- **The readers go by role.** One rule (`state_cells`): a cell is mixed where the step reads the state at another
  coordinate, every other cell is the state's own, an own cell a product takes from the state alone is a row, the
  rest is the batch. Register storage, shared storage, the carry split and the compose walk read it. No carried
  state of the goldens moves (54 states). A step that treats two own cells alike names no row and is refused (no
  carry split, no register storage): no golden or corpus state is such. Which cell is the row there is a real
  choice, to look at again with the storage site in 6.2.
- **Two fixes of the form came first.** A nest its stores do not order is ordered by the body's identity digest,
  not by its text (a kernel that stores one value in two layouts did not settle); 153 of the goldens' 538 programs
  reach that order and no Tile kernel re-keys. And a storing kernel's steps run outermost by the normal form's own
  rule: a loop the nest reads its own store back along stands outside the loops it does not, so no pass reorders
  a storing kernel after it.
- **The forced cut takes the layout rule.** One builder starts the chosen cut and the forced cut. 168 stored kernels
  of the goldens move and no measured row. On the RTX 5090 the small chunk rule is faster (43.0 to 30.7 us) and the
  Sinkhorn program slower (11.8 to 23.6 us): the writer's loops follow the reader's layout, and a sum its step
  needs once a row is computed once a cell. Keeping that value is 6.2's.
- **The layout rule is one key.** A coordinate stands by how slowly its argument moves along the reader's walk:
  between loops the innermost loop it reads, inside one loop the block of positions it is constant on (a quotient
  ahead of its remainder). 461 of 6,998 seams over the goldens' programs had two arguments on one loop, decided by
  the parameters' order; the key orders all but the 69 whose arguments stand under a mask. 19 stored kernels move
  and no measured row. A made subroutine's parameters' order moves with the size (two of the chunk rule's 45 seams
  at one of four sizes), so those 69 are not settled: "a masked argument is placed by what it selects" is counted,
  not built.
- **The layout key has no exception left but one.** An argument under a mask stands where the values it selects
  stand. A call inside a subroutine is walked through that subroutine's own call (1,673 seams of the goldens'
  programs take another layout, no Tile kernel another name). A constant moves at no loop and stands first.
  Arguments that move alike still keep their parameters' order (33 distinct seams of the goldens' programs).
- **A state takes the layout rule too.** The storing kernel wrote a state at its cells in the order of the
  recurrence's parameters; it now writes them as the kernel walks them, the step first, with the seed handed out in
  that order. The rule's part that reads only the body (`walk_orders`) stands beside `cut_subroutines`.
- **A subroutine's body is the normal form of one scope.** It was read off its storing kernel as it stood, so two
  reductions over one range were one loop or two by the parameters' order, and the chunk rule's recurrence held
  other statements at eight chunks than at four once its cells went by content.
- **The cells go by content.** With all of the above no reader takes a cell by place, a cut piece's state port
  follows the piece's own store, and the order of a recurrence's cells decides its identity and nothing else.

**6.2 and 6.3, as taken.** 6.4 was built first, since 6.3 has nothing to order until a kernel stores and loads one
value within a step. Then, with 6.5:

- **6.2: keeping a value is a placement, and the storage site waits.** A kept value changes the kernel's term (a
  store and loads of a buffer the kernel owns), so the choice is a kernel-set decision like a cut, not a choice
  inside one term's schedule. It is the third value of the seam's `PLACE` key: computed in each reader (`fuse`), in
  a kernel of its own (`cut`), once in the reader's kernel (`keep`). It reuses the cut's fork, pins, routing row and
  pricing, and no pair of keys can disagree. The kept buffer has one memory today, global, and a site with one
  legal value is no site. So `STAGE@s_<name>`, with the state's `STAGE`, `TILE` and `REDUCE` respelled by content
  (88 stored keys, 25 test lines), waits until a kept value has a second memory: shared memory or registers.
- **6.3: sibling loops that store stand in the order of the kernel's stores.** The term's lowering (`Fold.lower`)
  kept sibling loops in the order they were opened. It now puts those that store in the order of the output
  specifications, which is the order the lifted kernel stores in, so the kernel read back from Tile stores in the
  order of the kernel it was lifted from. A rule on indices (a loop that stores a buffer ahead of a loop that loads
  it, unless the load is a step back) was built first and dropped: the schedule's form of a state reads it at a
  clamped step, which no sound rule tells from a read of this step. No stored corpus kernel moves (260 cases).

**6.2 The storage site.** Today only a carried state has a storage site; a subroutine that is no recurrence has no
schedule key at all. This stage makes the site for every subroutine a kernel keeps, addressed by its content, with its
values: computed where it is read, a buffer, shared memory and registers. For a state the buffer is the state port of
6.1. For another value it is a buffer of one launch (6.5). A value is kept in one launch only where one block owns its
cells and every reader of them. That is checked at the schedule, where the grid is known, by the rule a state has
(`owned_cells`).

A subroutine that every reader calls at one cell is held in a register of that iteration, as the shared value is
today. Its site has nothing to choose. It is a seam for the cut all the same.

**One limit of the site: writing a recurrence's steps out is no value of it.** With the roll in the normal form a
short recurrence is never straight-line code again. Main has no such choice today for a chain it rolls, and register
storage runs the loop inside one launch. If 6.0 shows short loops losing, it is added as the site's "computed where
read" for a state.

**6.3 Tile IR orders by dependence.** A kept value's store, with the term that defines it, goes ahead of every term
that loads it. Today the term's lowering orders sibling loops by how many terms read each. The kernel read back from
Tile is the kernel it was lifted from.

**6.4 The output runs in the step.** After PR 5 the output of chunk `c` is one body for every chunk. It reads the
state at `c - 1` and `v_new` at `c`, so the kernel that carries the state runs it step by step and stores it with the
step's other values.

As built: a kernel runs a recurrence it only reads steps back along one of its loops, at any cell, in that loop
(`stepped_back` in `ir/loop/assembly`, the third way of `in_steps`). On the chunk rule the lift then holds the
output and the state as one kernel, and forces out the decays' running sum and the solve alone. The loop runs one
step more than the state has; the state's step is taken at its last step again there, which reads nothing the
recurrence does not and stores a state nothing reads. A guard on that store's own computation would save one step
of the state's update in `chunks`: left for the cleanup phase. No output holds such a state, so it is a seam of the
kernel (`PLACE@s_<name>`): cut, it is the kernel of its own steps, as the forced cut made it, and the carry split
is offered on that kernel. On the RTX 5090 at 32 rows both arms match eager: 43 us with the state cut out, as before
the stage, and 242 us with it kept, which is what the prior picks where nothing is measured.

**6.5 The lowering and the runtime.** A fill, a barrier, the readers, built from what `035_shared_carry` and the
register storage do for a state. The runtime takes a buffer that belongs to one launch: only a value kept in global
memory needs it.

As built, lean: a value of a step is a seam with one arm, `keep` (`kept_seams`). The kernel that keeps it stores it
once a step into a buffer of its own, at the head of the loop that is the step, and the state's step and the outputs
load it (`kept_kernel`, `realize_kept`). The buffer is an output of the node no other kernel reads,
in global memory, laid out by the layout rule. The arm is offered where the lift holds that kernel, the buffer has a
type, and one block owns each cell of it with every reader (`owned_by_a_block`). The kernel it leaves has its
placement decided. Two faults of 6.4 were found and closed on the way: a state's step, and a kept value, run over
only the cells the loops around the step loop do not bind (`cells_around`); the first ran every cell again in each
round of such a loop. And a barrier was missing: where a block's threads share out the kernel's loops, one thread
loads kept cells another stored, so a barrier now stands between the two loops, and the pass that drops barriers
which fence no shared memory keeps it. On the RTX 5090 both arms match eager. A small program of four chunks: 17.4
us kept against 27.7 us at the prior's schedule, 4.9 us against 5.3 us with the loops shared out over 32 threads
(`WORK=t32`). The chunk rule at 32 rows: 547 us kept against 244 us at the prior's schedule, and 93 us kept against
10,256 us under `WORK=t32`, where the kernel that computes the value in each reader has no grid axis. Nothing
measured picks `keep`, and the prior picks `fuse` on both.

Not built, for the cleanup phase or PR 6c: the storage site and a second memory for the buffer; `keep` for a
subroutine that is no value of a step (it needs the legality by grid for every seam, and the composed decision with
cuts); a further cut of a kernel that keeps a value; a guard so the last, unread step of a kept value is not
computed.

**6.6 A recurrence inside another's step** is PR 6c, below (the user, 2026-12-14: "Drop it and introduce a new
phase in the plan"). Its lean form, two serial axes with one launch a pair of coordinates, was sized and not built:
it would serve programs of several chunks only, as an arm evidence would not pick, and the goldens' Gated DeltaNet
programs are traced at one chunk, where the solve stands beside the rest of the kernel and not inside a step.

**6.7 Refusals.** A body that reaches the lift in a form it cannot say is refused by name, and a storage no lowering
builds is no value of the site.

**6.8 Audit the tests.** The tests of `005_cut_recurrences` go with it. Read again the tests of the carried state's
storage, now one site among every subroutine's, and of the order of sibling loops in the term's lowering.

Done when: the chunk rule runs as the kernels of 6.0's winner on the RTX 5090 and matches eager, every Gated DeltaNet
program of the goldens finishes, the full suite passes on the host, and the tests that need a card pass on the dev
box's RTX 5090. PR 6 closes with 6.1, 6.1b, 6.4, the lean 6.5, 6.7 and 6.8.

**Merged 2026-12-14** (#1561, main `0875f49fd`). At its head: the one restamp changed no stored file; one form per
kernel over 628 golden and 271 corpus kernels; five hash seeds; both order switches give the same 726 kernels; the
whole realization corpus correct on the RTX 5090 (970). Reported and not reduced: with no evidence the prior keeps the
chunk rule's state in the output's kernel, 244 µs against 43 µs with the state cut out (32 rows); under a 32-thread pin
that kernel takes 10,256 µs, 93 µs with the value kept. What it left open (eight one-offs, seven pairs of mechanisms,
the open limits and the refusals with no test) is sorted into the stages of PR 6b; what bears on the record is in
PR 7.

## PR 6c: a state's steps are a loop of the term

Added by the user on 2026-12-14, in place of PR 6's stage 6.6. It comes after PR 6 and before the cleanup phase
(PR 6b), so before the tune.

**What it builds.** A state's steps become a loop of the term at any depth, and the serial axis is the case where
that loop is the kernel's outermost. A recurrence then runs inside a launch, beside the rest of its kernel or inside
the step of another, with its state in shared memory or in registers.

**Why.** The user's goal: Gated DeltaNet is one kernel, and a FlashInfer style kernel is expressed with scheduling
knobs. The goldens' Gated DeltaNet programs are traced at one chunk (64 tokens at chunk size 64). Such a program
holds the decays' running sum and the solve's rows, read at its last step by the rest of the kernel, and no chunk
state. The solve is a loop that stands beside the rest, not inside a step, so nothing of PR 6 makes it one kernel:
6.4 serves programs of several chunks alone, and moved no stored kernel.

**What it stands on.** PR 6's 6.3, the term's lowering keeps sibling loops that store in the order of the kernel's
stores, so a store stands ahead of the loops that load its buffer; and PR 6's lean 6.5, a value of a step kept in a
buffer of the kernel, where one block owns its cells and their readers. A recurrence inside a launch is that with a
loop around it: its state is a kept value the next step reads. PR 6 keeps a value in global memory. Where a
block's threads share out the loops, a barrier stands between the loop that stores the buffer and a loop that loads
it (`with_barriers`); a kept value in shared memory needs the same one.

**Its size, and where the work is.** One to two weeks.
- **The form already says it.** The roll closes an inner recurrence over the outer step (the outer step is a cell
  of it) and refuses one that reads the outer state. `in_steps` never takes a recurrence another reads (`fed`),
  and one read at a step of the reader's choice (its last) is no way of the three.
- **A new node of the term.** The term has no ordered loop with a general carried value: a fold with a base is a
  monoid reduction, with an observer a scan of it, and a state is `Placement.serial` with `OutputSpec.seed` and
  nothing else.
- **About thirty readers of the serial axis in seventeen files.** The ones that do more than pass it along:
  `tile/_fromloop.py` (`_peel`, `peeled_steps`, `carrying_loops`, `stored_states`, `carried_program`,
  `serial_form`), `ir/tile/ir.py` (`resident_state`, `stored_body`), `tile/_split.py` (the carry split and
  `state_ports`), `035_shared_carry`, `036_keep_last_store`, `lowering/kernel/_resident.py`, `010_materialize`,
  `040_schedule`. The contract they share is in `Placement.serial`: outermost of everything, never a loop in the
  body.
- **The two in-kernel loop lowerings**, shared storage (`035_shared_carry`) and the register walk
  (`resident_walk`), are written for the kernel's one step loop, moved inside the block. They take a loop at any
  depth.
- The runtime already launches over several serial axes, nested in order.

**FlashInfer's schedule as pins: what does not build** (by reading, before 6c; 6c built item 1, and 6d takes up the
rest):
1. The solve inside the launch: this PR.
2. FlashInfer's solve is a blocked inverse on tensor cores. Ours is 63 row steps one after another (44.5 us a chunk
   at 64 rows on the RTX 5090, bound by depth). No lowering builds the blocked form.
3. The decays' running sum inside the kernel. It is read at many steps, so it is no running sum of the kernel's
   steps and stays a kernel of its own. As a scan of the term it lowers as a warp prefix scan of a monoid only.
4. One block a head with the chunk loop inside the launch. Shared storage for the state needs a one-dimensional
   thread tile and the direct raster (`holds_state`), is declined where a step stores an output off the state's
   own cells (`carried_program`), and holds two copies of the state. Register storage needs every site of the step
   off and every output a matrix over the state's rows, and costs an output's product of the state four times the
   state's own (6.0).
5. A value kept in shared memory. PR 6's lean 6.5 keeps it in global memory, in a kernel with a grid axis where
   one block owns the value's cells and all their readers.
6. A product under a subtraction, cut as one piece, takes no tensor-core atom; and the f16 atom is offered to
   register storage and not to a plain product of f32 operands (6.0's findings).

Done when: those golden programs lift as one kernel, with the decays' running sum named as the kernel that stays
beside it; and FlashInfer's schedule written as pins builds, or this section lists what does not.

**As built** (#1562, a draft). Two picks differ from the text above, both decided with the orchestrator: no new node
of the term, and the decays' running sum is taken in by the same rule as the solve.

- **No new node.** A state's steps are a coordinate the term opens, like an output loop, and the loop runs in order
  because the kernel loads there what it stored at the round before (`Body::reads_back` in the crate,
  `Loop.reads_back` in Python: the normal form's nest order asks it too). The state is a buffer of the kernel's own,
  whose first slot holds the seed (`seeded`, `ir/loop/assembly`, the reading the host runner already had): a step
  loads the slot at its own coordinate and stores the next one, so no read is of a step before the first. A kept
  value and a state are then one mechanism: a buffer the kernel stores and loads again (`TileOp.own_buffers`), which
  the node owns as a port and a launch keeps live (`own` in the plan and the runtime).
- **The serial axis is the case where a kernel is the steps of its states and nothing else**: one outermost loop is
  the steps of every state, each state holds floats and starts from a buffer or a number (`peeled_steps`). Any other
  kernel runs its steps itself. An integer state is no longer refused: it is held in its own buffer at its type
  (exact past 2^24 on the RTX 5090).
- **The lift holds every kernel fusion makes.** The forced cut and its code are gone (`forced`, `realize_forced`,
  `NotOneSerialAxis`). A recurrence the kernel does not carry between launches is a seam, and so is a seed it
  computes: cut, the recurrence is the kernel of its own steps, as the forced cut made it. Whether to cut is the
  placement fork's, by evidence.
- **No step runs inside a reduction** (`in_steps`): a recurrence called at its own step under a reduce loop runs
  ahead of the rest, over its cells. A running sum another recurrence reads, or one whose loop stores under a loop of
  its step, stays a recurrence.
- **A loop whose rounds run in order is no lane's to take.** The one-block spread, the lane striping of output
  sweeps and the barriers keep it whole: every thread runs every round, the loops of a round are shared out the same
  way, and a barrier ends the round (`in_order`, `over_rounds` in `lowering/kernel/_siblings`).
- **Where a kernel would run a recurrence with no grid, the lift cuts it out** (`one_block`, `steps_apart`): every
  recurrence and every seed it computes, each into the kernel of its own steps with a grid over its cells. That is
  the cut the lift forced before, now naming what the lowering lacks, a grid for the kernel that would hold the
  recurrence. Its one arm is the cut's own realization. It keeps main from a hang: at the prior's pick, golden program
  7 of the NVFP4 RTX 5090 recipe golden kept the solve's rows in a one-block kernel of five outputs (the chunk's
  final state, two FP4 outputs that read heads as h/3 and h/8, the padded input), which ran past the 62 s watchdog.
  As the grid reaches more kernels, fewer are cut, with no edit to the rule.
- **A batch is a grid axis.** A kernel that runs its recurrences itself keeps each in a nest of its own beside the
  nests that read it, and the lift peeled a grid from one chain of loops alone, so such a kernel was one block.
  Nests side by side are now one loop over a batch they share (`_batched` in `tile/_fromloop`): a coordinate every
  nest runs in parallel, around every store of the nest, at which each nest stores and loads the kernel's own
  buffers and nowhere else. Every grid axis of such a kernel is bound around the whole term, so a round holds every
  nest. The chunk rule at one chunk and at four is one kernel with its heads on the grid. Such a kernel offers no
  cross-CTA reduce split: a recurrence's split across the sequence is offered on the kernel its cut leaves.

**Closed** (2026-12-14, on main `b782fcc95`). Shared storage and register storage at depth (6c.5, 6c.6) and
FlashInfer's schedule as pins (6c.7) moved to PR 6d.
- **The restamp**, from main's files: 18 files (six hardware goldens, six candidate files, four recipe goldens, two
  corpus cases). The 16 RTX 5090 rows a bot measured on main just before keep their times.
- **`recipes/Qwen3.8-27B-EXL3/golden/v100_sm70.json` is deleted** on the user's word: its four kernels (a Gated
  DeltaNet chunk) were re-keyed and no row survived; no V100 was in reach to record it again. PRs 5, 5b and 6 had left
  it as main had it.
- **The gates:** one form per kernel over 628 golden and 271 corpus kernels, stored bodies final, five hash seeds;
  the full suite on the restamped tree, 7,573 passed and none failed (13.4 minutes at 56 workers on a 64-core host,
  112 GB at its peak).
- **Golden program 7 at the prior's pick:** correct on the RTX 5090, 47 launches. Its compile takes 1,468 s with 2
  workers under the dev box's 8 GB cap: reported, not reduced.
- **One-offs left in** (goal 7): the one-block rule itself, which shrinks as the grid reaches more kernels; the batch
  is found only in a kernel that runs its states itself; the batch needs every load of an own buffer inside a loop of
  the round, so an integer count stays unbatched and is cut; `stored_body` binds every grid axis around the whole
  term for a kernel with own buffers, to step around a latent fault of `lower_fresh` (a store whose extra coordinate
  precedes the term's own in the opened order is assembled nowhere), which is not fixed.
- **For PR 7:** the prior has never seen an in-launch arm, so until the record a gridded uncut arm may be picked where
  it is slower, as PR 6 measured at 242 against 43 µs.

## PR 6d: FlashInfer's form by knobs

Added on 2026-12-14 by the orchestrator, from what 6c found: one block for 48 heads is one kernel in name only. It
stacks on 6c in the same session, after 6c lands, and comes before the cleanup phase.

1. **Output regions on a kernel that holds a recurrence.** Today such a kernel offers none. Tried in 6c and taken
   out: the region walk stops at a reduction, so a recurrence read through one does not join two outputs, and each
   region's piece would compute the 63-step solve again. The regions have to count a recurrence as computed in common.
2. **A batch read in groups.** A head read as h/3 or h/8 (the GQA heads of an FP4 output) breaks the batch of
   `_batched`, which takes a coordinate at its own position only. With 1 and 2 the goldens' Gated DeltaNet kernels
   get a grid, and the one-block rule lets their uncut arm through by itself.
3. **Shared storage at depth** (`035_shared_carry`): a state's buffer in shared memory where the steps are a loop of
   the term beside other nests; today the pass wraps the whole tile body in the step loop of the serial axis. With it,
   a kept value in shared memory.
4. **FlashInfer's schedule as pins** on the goldens' one-chunk program, and the list of what does not build. Known
   before starting: the blocked inverse on tensor cores; a product inside an output sweep the grid does not bind takes
   no tile (`_swept_root_refusal`); one worker inventory a kernel; warp groups with different roles at once.
5. **Register storage at depth** (`resident_walk`) only if it comes cheap after 3; otherwise listed here.

For the cleanup phase, not 6d: the normal form merging sibling nests over equal ranges would give a kernel one nest
where `_batched` finds the batch at the lift; a change of the form that moves every multi-output kernel.

**As built so far** (#1563, a draft on #1562):

- **Regions count a recurrence as computed in common** (`_regions`): two outputs that reach one recurrence, through
  any reduction, are one region; with the recurrence cut, they part. A kernel with a recurrence offers its regions.
- **A piece's ports are its own.** A piece of a cut or a split that holds a buffer of its own takes a port named under
  its node and its parent's identity (`piece_prefix`), and the parent's ports are never redirected. The serial form
  reads each port off the node it is bound to (`own_ports`, `node_ports`), never names it again from the node id.
- **A batch read in groups** (`_grouped`): a nest whose loop spells a head and its cells in one, reading the kernel's
  own buffers at the coordinate over a group's size, is a loop over the groups around a loop over a group's cells.
  A store keeps two rounds apart where an entry folds to the batch over its coefficient (`_apart`). The batch search
  takes the kernel's own buffers from the whole kernel, and a loop that stores nothing runs once a round. A value of
  a round that reads an own buffer is computed again in each loop of the round that reads it (`_sunk`).
- **The one-block rule parts by regions first** (`gridded`): where a kernel would run a recurrence in one block, the
  lift parts it into its output regions, and cuts the recurrences out of a region that still has no grid. Golden
  program 7's padded input reads none of the steps and shares no batch with them.
- **Two slots for a state the next step alone reads** (`_two_slots` in `seeded`): each step reads its own slot or the
  one it stores, every other read is of the last slot. Golden program 7's rows fall from 64 slots to 2.
- Golden program 7 of the NVFP4 RTX 5090 recipe golden lifts its Gated DeltaNet kernel as one kernel with both
  recurrences, its 48 heads on the grid.
- **The uncut arm of a recurrence is taken on evidence or a pin, never by the prior alone**
  (`greedy.recurrence_unmeasured`, decided with the orchestrator): where none of the arms of a kernel that runs a
  recurrence itself is measured, the pick cuts its steps. At the prior's pick golden program 7 kept a piece that
  recomputed the solve's value for every cell of the chunk's state (8.6e9 operations a head, one thread a head) and
  hung. The lift's one-block rule stays for its own reason: a kernel with no grid has no arm that runs it in more
  than one block. PR 7 removes the policy if the reproduction gate holds without it.
- **A head a block exists:** the sweep width (`WORK=t<n>`) makes each cell of a kernel that runs its steps itself a
  block of `n` threads, which share the loops of each round and meet at its end. On the card the grouped delta rule
  runs its heads a block each and matches eager. The prior picks the direct inventory, one thread a head, only for
  want of evidence.
- **What a fast one-kernel arm still needs:** keep for a value read by a recurrence's step, which removes the
  duplicated work the uncut arm recomputes, and item 3 under the sweep width.

**State at the checkpoint** (2026-12-14, head `5147f956d`). With the pick policy golden program 7 was correct against
eager on all three outputs, 50 launches, compile 1,131 s; without it, at the prior's pick, kernel 20 hung.

**Built after the checkpoint** (2026-12-14 and 15; #1563 based on main since #1562 merged):

- **Shared storage at depth** (item 3). Each buffer of a kernel that runs its states itself is a route
  (`map.<n>/scan`, `TileOp.state_routes`), and the buffers take one storage, spelled under every key. `d1/smem` is
  offered under a sweep width where the cells one block holds fit together (`own_shared_shapes`: the positions a free
  axis fills, the same in every store and load, dropped); `035_shared_carry._held` moves each buffer into a 16-byte
  aligned, unpadded shared buffer of the block and drops its port. On the card the grouped delta rule and the gated
  delta rule at four chunks and at one match eager with their states in shared memory, a block a head.
- **A block a head at one chunk.** A sweep width is offered to a kernel that runs its states itself though a store of
  its own buffers has no sweep (the decays' seed, one value a head): every lane runs every round. Before, one chunk
  was offered one thread a head only, and golden program 7's uncut arm ran its 48 heads in one block.
- **Keep for a value that reads a recurrence** (`kept_seams`). In a kernel that runs its recurrences itself each value
  that reads one is a keep seam (none is a seam of a cut). One decision keeps every value its pins name, each stored
  once ahead of what reads it, in the order they call each other. Golden program 7 offers 19.
- **Two faults the kept kernels showed, fixed where they were.** The value numbering read an unrolled fold seeded in
  its own loop's trip as a sum over that loop, so the Kernel IR optimizer merged the norm of row `j` with the norm of
  row `i` of an outer loop of the same extent (a wrong answer on the card; `numbering/values.rs`, with a crate test).
  The storing kernel moved ahead only the stores a state's seed reads directly, so a recurrence run ahead read a kept
  value stored after it (`_seeds_ahead` now puts every store a statement reads ahead of it, at any remove).
- **The one-block rule stops where nothing parts a kernel** (`gridded` gives `None`). A region whose recurrence it
  already runs step by step has no region and no seam to cut, and the rule called itself without end: program 7 of the
  Qwen3.6-35B-A3B-FP8 RTX 5090 recipe golden, found by the restamp. Such a kernel stays one block, as before 6d.

**Golden program 7, the one-kernel arm** (RTX 5090). The Gated DeltaNet kernel's launch, under `WORK=t128` on it; the
test helper `uncut` takes every other fork's fuse arm as well, which leaves two other kernels of the program at 40 s
and 14 s.

| Arm | Its launch | Against eager |
| --- | --- | --- |
| uncut, states in shared memory | past the 62 s watchdog | |
| uncut, the 19 values kept | 46 s | 3 of 98,304 FP4 codes beyond one; the FP4 projection after them off in half its outputs |
| the 36 plain values cut, the 19 kept | 0.30 s | every output in tolerance; 2 of 98,304 FP4 codes beyond one |

Keep removes the recomputation of what reads the recurrences. What it does not reach is the projections, which read
none: they are computed where read, in every nest and inside the rows' 63 steps, which every lane runs whole (a round
is no lane's). The 36 plain values are those projections and norms, which FlashInfer's kernel takes as inputs. The
pins name kernels by identity, so they are found by realizing the decisions first:
`PLACE@k_513089ec2a8b/<seam>=cut` for the 36 and `=keep` for the 19 on the piece the cut leaves (`k_3fc818328e17`),
and `WORK@k_6460517c81f1=t128` on the kernel the keep leaves. The two FP4 codes are not chased: a fault of an arm only
a pin reaches.

**FlashInfer's schedule as pins** (item 4). What builds is the last arm above: one kernel for the chunk with a block a
head, the projections cut to inputs, every value computed once, the states in shared memory. What does not, sized:
1. **No tensor-core tile in a kernel that runs its recurrences itself.** Every product's output coordinate is a sweep
   the block's lanes share, no grid axis, so the offer refuses every tile (`_swept_root_refusal`): the kept one-chunk
   rule has four product sites and none is offered one. FlashInfer runs its five products a chunk (K Kᵀ, Q Kᵀ, A V,
   Kᵀ u, Q S) on tensor cores. It needs a tile whose cells are a block's threads over a round's sweep: the offer and
   the binder (`_factor`). Large, a week or more; 2, 4 and 5 wait on it.
2. **The solve as a blocked inverse on tensor cores.** Ours is 63 row steps, each run on every lane. Large, after 1.
3. **One storage for every buffer of a kernel's own.** With the 19 kept values the buffers do not fit shared memory
   together, so all of them stay in global memory; FlashInfer keeps the state and the chunk's tiles in shared memory.
   A storage site per buffer: the codec spells a key per buffer already, the kernel schedule holds one stage. Medium,
   days.
4. **Warp specialization**, producer warps loading by TMA beside consumer warp groups: one worker inventory a kernel.
   Large.
5. **Operand staging inside a round** (cp.async or TMA of a chunk's q, k and v tiles): the staged edges belong to tiled
   products, so none is reached before 1. Medium, after 1.
6. **The FP4 group scale is no keep seam:** its cells read the head over 8 (`p1 / 8`), not a coordinate of their own
   (`owned_by_a_block`). Small to medium: the grouped batch for a kept buffer.
7. **Register storage at depth** (item 5) is not built: `resident_walk` holds the one state of a serial kernel in
   fragments, every site of its step off. At depth it would hold several buffers across the rounds of a block. Not
   cheap.

**Closed** (2026-12-15, the restamp at `c66782629`, on main `133bc9d1f`).
- **The restamp**, from main's files on a 64-core host: every repository golden, candidate file and corpus case (43
  runs, none failed), 22 stored files changed. Its first attempt found the one-block rule's endless loop (above).
- **The gates:** one form for each of 627 golden and 271 corpus kernels, 18,930 stored bodies final, the five hash
  seeds. The full suite on the restamped tree: 7,574 passed, 4 failed in 13 minutes at 40 workers; the four were the
  sweep-width tests' stand-in kernel, which lacked the fields the rule now reads, fixed and passing.
- **Compile memory:** golden program 7 at the default pick no longer compiles under the dev box's 8 GB cap (killed at
  40 minutes; 1,131 s under the cap before). Likely the keep arm's trial lift of 19 values at each visit of the
  kernel's placement fork (6b.5 names that one-off). Reported, not reduced; that program was not checked on the card
  at the default pick again.
- **Not checked on the card:** the corpus and the golden lane at the new lowering (CI and the host have no GPU); the
  card tests this PR touches pass.

**One-offs left in** (goal 7): `_sunk` computes a round's value that reads an own buffer again in each loop of the
round that reads it, because the term places a round's values ahead of its stores; the one-block rule cuts a region
with no grid, and leaves one nothing parts in one block; a piece's port names, and the workspaces of a cut nested in
the lift's region cut, carry a temporary node id and the parent's digest (`add_70__placed_<digest>__state0`); the
pick's recurrence policy, until PR 7's gate says otherwise; one storage for every buffer of a kernel's own; the sweep
width's rule counts a kernel's own buffers apart from its outputs.

**Card tests that fail on main too:** nine TMA tests on the dev box's RTX 5090 ("STAGE pin 'd2/smem-tma' does not
resolve for this contraction", and `d2/smem-async`, `d2/smem`): `test_fp8_block_staged.py::test_the_byte_slab_
matches_the_compute_fill_bit_for_bit` (6), `test_nvfp4_w4a4.py::test_fp4_tma_matches_cp_async_bit_for_bit` (2),
`test_fused_edge.py::test_computed_f16_tma_matches_the_compute_fill_bitwise[one-chunk]`. Not chased.

## PR 6b: cleanup ahead of the tune, held to the seven goals

Added by the user on 2026-12-12, when PR 4 turned out to cost more than its body said: "Ignore slowdown. Add pre-tune
phase for optimization and cleanup." Rewritten on 2026-12-14 from the cleanup session's plan, by the seven goals. It
comes after PR 6d and before PR 7. It is the last work that may re-key a kernel: a change of the form after the tune
loses the rows the tune measured, and the tune's agents lower every program many times on rented hosts, so they would
pay the compile time in rented hours.

**Whose word is what.** The user's fork of the stack's session ("Clean up & Optimize") runs this phase: "Let's assume
that we'll do this in this session after PR6." The user also allowed it Opus subagents. Everything below that is not
quoted is that session's draft, and the user has not approved its order, its gates or its split. Not the user's word
either: that the phase is not split around PR 6c (the session's reading of "Before cleanup"), that it starts after PR
6d (the orchestrator's schedule, since 6d stacks on 6c), and that evidence on the Loop kernel's identity is not asked
of the user unless forced cuts remain (the orchestrator's decision). The session's first list of open points
(`pr6b-work-list.md` in the notes folder) is superseded by the goals: where it says "accept by name" for a latent gap
of the form, goals 1 and 2 say fix it or refuse it by name.

### What each goal is held to (draft)

A goal with no gate drifts. Each gets one, and each gate ends the phase as a test, not as a script on a host.

| Goal | The gate | At PR 6's head (merged) |
| --- | --- | --- |
| 1, unique | One kernel has one form over every golden and corpus kernel; every stored body is final after one reading; the same kernels with either order reversed and under five hash seeds; no join on a second reading | passes, as host scripts: 628 of 628 and 271 of 271 kernels; 18,672 of 18,675 stored bodies (the deleted EXL3 file's three); both order switches give the same 726 kernels |
| 1, unique | Each known case where two writings could give two forms is closed, or refused by name with a test | 6 open (6b.2) |
| 1, minimal | Every kept subroutine stands over exactly the cells its calls read | 155 of 2,931 stand over more, at PR 5b's head; PR 6 changed the normal form three times, so it is counted again |
| 2 | Each rule and each walk has one implementation | one place cuts since PR 6; PR 6 names seven pairs; the rule's three pieces in Python not checked again |
| 3 and 5 | One walk lists every seam and every schedule site of a kernel | no such walk |
| 4 | No site has one legal value; no seam is offered for a value computed once | never counted |
| 6 | A Gated DeltaNet program lifts as one kernel, as an arm evidence can pick; FlashInfer's schedule written as pins builds | PR 6c and PR 6d build it |
| 7 | Every special case is general, removed, or kept with its reason; the lines under `emmy/` and in the crate do not grow in this phase | PR 6 lists eight one-offs, PR 6c four, PR 6d four so far; the rest is the inventory's |

"Unique" means one computation written in different orders, names and joins. Two different algorithms with the same
result stay two forms: no compiler decides that.

### The order (draft)

Read first, then the form, then the code, then speed. A change of the form moves every count and every timing after
it, so nothing is measured or tidied on a form that still moves. The code is tidied before it is made fast, so no
optimization is spent on a path that goes.

**6b.0 Count and read.** Done ahead of the phase; no file of the repository changed.
- **The cells-read count, run to its end at PR 5b's head** (`3e725fe15`, 2026-12-13): all 538 unique programs of the
  goldens in nine minutes on one 64-core host, peak 16 GB. PR 4b's scripts were recovered; the cleanup session's copy
  evaluates a call's arguments in groups that share no coordinate (A100 program 434: 5.9e11 coordinates whole, 4.2e8
  by group), which let the six largest programs finish. Checked line for line against PR 4b's script on one program
  only. The scripts and every output are in the notes folder under `cells-read/`.

  | Of 2,931 distinct kept subroutines | Count | Times the cells read |
  | --- | --- | --- |
  | Stand over exactly the cells their calls read | 2,776 (302 of them over a symbolic size) | 1 |
  | The cells read are no box of the parameters | 71 | median 4, most 60 |
  | A parameter is read below its extent | 57 | median 1.25, most 6 |
  | A parameter the others give | 15 | median 46, most 80 |
  | Over a symbolic size, not read whole | 5 | |
  | Too large for a bitmap, counted by group | 7 | four at 418 to 511, then 80, 18 to 80, and 16 |

  36 of the 538 programs hold one. 32 stand over ten times their cells or more. The four at over 400 times are the
  whole-model kernels' (A100 programs 434 and 435, and program 0 of the GPTQ V100 golden). PR 5's count (92 of
  2,314) ran over a list of 506 programs and never finished six of them, so the two are not one series.
- **The 155 sorted by cause**, from the arguments their calls pass. The code that writes these arguments is not read
  yet.

  | Cause | Count | Times the cells read | Ten times or more |
  | --- | --- | --- | --- |
  | A. An argument clamped under a test (`p < 15 ? a : 0`): the box holds every combination, the calls read the cells where the test holds and one more | 94 | median 4, most 418 to 511 | 28 |
  | B. A parameter that starts above zero, or strides (`128 * p + c + 2048`) | 46 | median 1.25, most 80 | 1 |
  | C. Two parameters cut from one coordinate (a quotient beside its remainder, a flat index beside its part) | 16 | median 2, most 80 | 3 |

  Cause A holds every subroutine above 400 times and most of those above ten. It is mostly in kernels that hold a
  slice or a pad. One subroutine is exact in one kernel and stands over more in another, so the total is 155 or 156
  by which kernel is read first.
- **Run again at main `886c92e80` (2026-12-15, PR 6d merged)**, 537 programs (the EXL3 golden is gone), 2,849
  distinct kept subroutines: 152 stand over more cells than their calls read, cause A 95 (27 of them ten times or
  more, most 418), cause B 43, cause C 14. PR 6, 6c and 6d did not change the picture.

**6b.1 The inventory.** Read-only. Opus subagents, one to an area: the crate's normal form and value numbering;
fusion, the cut and forming a kernel; the Tile lift and how a subroutine is realized; the kernel lowering and the
runtime for a recurrence and its storage; the golden, restamp and DB code the stack touched; the tests; the documents
and the glossary. PR 6c's and PR 6d's code is in it. Each returns rows of one shape: the place, the kind, the
evidence, the action it proposes, and whether the action re-keys a kernel. The kinds: **said twice** (one rule or walk
in two places); **special case** (a branch for one shape, model, size or name; a refusal by name counts, it is a hole
in a rule); **fixed bound** (a literal limit that decides what the compiler does); **dead** (code no path reaches since
a later PR of the stack); **stale text** (a document, comment or test name that describes the form as it was). An
agent's row is a claim: each is checked against the code before it enters this plan, and each then gets a stage.

Ran 2026-12-15 at `886c92e80`: six readers, 180 rows, merged into the fixes below. The reports and the merge
(`pr6b-inventory/SUMMARY.md`) are in the notes folder; the letters and numbers name their rows. Each fix is checked
against the code when it is built.
- **Possible wrong answers, first.** K1: the CPU code generator asks a loop whether it carries state through an
  attribute gone since #1514, so a recurrence's loop may be split across threads (D11, checked by reading). K2: the
  term's lowering can assemble a store nowhere, and `stored_body` steps around it (C5). K3: two fixed points of
  demand stop after four rounds with no error (A20). K4: a subroutine `given` should shrink stands 80 times its
  cells (A2).
- **The form (6b.2):** F1 sibling free nests over one range are one nest by content, so fusion's sharing by
  spelling, the lift's repair and the cut's own join go (A17, B1, B2, C9); F2 a subroutine named by its storing
  kernel's identity, with `formed`'s rename and the ties by old spelling gone (A4, A5, A11, A22); F3 one spelling
  of a choice (A10); F4 the box as the digits of the coordinates the calls read (A1, A13, A18); F5 cause A, by the
  user's answer below; F6 one seed rule, the load key's empty place, PR 3's patch, the first chunk's branch.
- **One mechanism each (6b.4):** M1 one walk lists every seam with its legal values and every schedule site with
  its offer, for every reader, and a site with one legal value spells no key (goals 3, 4, 5); M2 a kernel-set
  decision read as "not fuse" everywhere, the composed routes asked of the DB, a keep of several values
  recordable; M3 a state's and an own buffer's storage keyed by content; M4 one crate walk over reached
  subroutines, the rule's three Python pieces into the crate; M5 one lift of a Loop kernel and one port rule; M6
  one ownership reading for the batch, the grid and the serial axis; M7 one realization of a recurrence; M8 to M10
  smaller pairs.
- **6b.3, 6b.5 to 6b.7** take the rest of the rows: any monoid as a scan, an integer state launched once a step;
  refusals by name with no test, rules for one shape, fixed bounds; keep's trial lift (the likely cause of program
  7's 8 GB), the import's double forming, the gate's count once a session; the form gates as tests, about 35
  stale texts, ten pieces of dead code.

**The user's answers (2026-12-15):**
- **Cause A: split a subroutine by how its sites read it.** A subroutine whose call sites each read another slice
  of its box is one subroutine per way of reading, each a box its calls fill; a part used once is no subroutine.
- **Goal 4 keeps reduction seams.** A reduction read once stays a seam: cutting there is how a contraction gets a
  kernel and a tile of its own. Goal 4 removes the seams of other values computed once, and sites with one legal
  value.

**Done on the branch so far (2026-12-15), each with its commit's tests.** The user split the phase: #1565 is finalized
with this work (one restamp, the form gates, the full suite, CI), and the rest goes on a branch stacked on it: goal
4's schedule sites, K4, the larger merges (one lift of a Loop kernel, one realization of a recurrence, one ownership
reading), the small pairs, and F1 last.
- **Cause A, the user's rule.** Sites of one computation are grouped by how they read it: a site joins the first
  way whose parameters the others give at it too, by the same expression, and each way is a subroutine where that
  stands over fewer cells. The count at that commit: 129 of 2,841 stand over more (152 at main); the most in cause
  A is 60 times (418 at main), ten times or more 11 (27). One kernel one form on all 627 golden and 271 corpus
  kernels.
- **A subroutine's own loops are numbered from zero.** Naming a subroutine by its storing kernel's identity does not
  hold: that kernel keeps a recurrence's first read as a bare `recur` with no seed, so two seeds give one identity.
- **K1, K2.** The CPU code generator asks `reads_back`; it gave no wrong answer, since the CPU backend refuses a
  kernel that keeps a recurrence's call. The term's lowering refuses a store it would place nowhere; the lift's row
  trial reads that refusal as a row that does not bind (on main the dropped store failed its store comparison).
- **M2 in part.** A recorded keep is a decision wherever a cut is (`pins.decided`), and a measured keep of several
  values is offered again as one arm. The composed routes are still a process-wide registry.
- **A fault on main:** two recurrences of one content over other buffers took one state buffer, and the lift failed
  with no name. Each has its own state now; the lift's re-pairing reads back inside its guard.
- **6b.6, program 7 of the NVFP4 RTX 5090 recipe golden.** Keep's trial lift is about 8 s a value, so 19 values are
  not what killed its compile in 8 GB. The kernel-set pick forks one copy per arm, about 2 GB each, and capped them
  by the machine's free memory: under an 8 GB scope it saw 26 GB. The cap reads the control group's limit now. On a
  64-core host with no limit the same compile holds 64 copies, 130 GB. Its profile at main (871 s): expanding the
  arms of the kernel-set forks on forked copies about 420 s (118 pools, 2,643 copies, 93 s of it forking), keep's
  trial lifts 147 s (20 at 7.4 s), the crate writing kernels out 115 s.
- **Also measured costs taken:** a stored kernel its sizes change nothing in is kept, so it is formed once on import
  (PR 4's patch, 468 s to 335 s over a golden's identities); the reproduction gate's pools are counted once a
  session on the xdist controller, not in every worker's collection.
- **The documents** describe the join, the cut, recurrences and the normal form as they are (an Opus subagent,
  checked against the code); the docstrings and test names it found stale are left to the finalization.
- **Left to PR 6e:** a state's and an own buffer's storage keyed by content (`STAGE@s_<name>`). PR 6e gives each own
  buffer a storage of its own, so the key is rebuilt there once, on the spelling it needs.
- **The one-form gate is a test** (`test_normal_form_is_final.py`), checked green against main's code and files.
- **Dead code removed:** five functions and a field.
- **The user's answers (2026-12-15, later):** F1, sibling nests merged by content, comes after the smaller items,
  last in this phase. F3: a choice between two plain values is a `where`; a select stays only where a branch holds
  statements of its own (2,530 selects and 330 `where` values in the stored kernels, 66 kernels with both).
- **F3 built, as the user chose and the form allows.** A select of two branches becomes `where` where its test reads
  values and what only one branch reads holds no load, recurrence read or call. A select that guards a load stays:
  a `where` reads both sides everywhere, and the normal form sees no buffer shape to tell a load in bounds. A select
  on a coordinate stays: an assigned value reads values only. So a select is the guarded or the coordinate choice,
  `where` the plain choice of a value.
- **The gates at the loop-renumbering commit** (`bb5173e04`): one form on all 627 golden and 271 corpus kernels, the
  same 724 kernels listed; 126 subroutines stand over more cells (152 at main). At the `where` commit one form holds
  on every golden kernel too.
- **M2 done:** the cut pass asks the run's DB for the decisions stored on its kernel (`SearchDB.decisions_on`, a
  rule's rewrite takes `db` like `ctx`); the process-wide list stays only for a replay's arms (the restamp, the
  placement walk), which are what to replay, not evidence.
- **6b.5's refusals:** eight got a test (an Opus subagent found an input for each); two had one; three no input can
  reach are assertions stating why; "fusion cannot splice cut pieces" stays a refusal, no input found and no reason
  that none can.
- **Open from this work:** K4: a parameter
  `given` should take in part off another (`p2 + 32` beside `128 * p2 + p3 + 4096`) stands 100 times its cells in
  the whole-model kernels.

**6b.2 The form.** One author, one change at a time; this is what re-keys.
1. **Minimal.** The three causes of 6b.0 are one fault: a subroutine's box is larger than the set its calls pass.
   Look for one rule first. Failing that, cause A alone is worth a rule: it is 94 of the 155 and every large one
   (2.1e10 cells against 5e7 read in A100 program 434). The rule to look for: a call under a test stands over the
   cells where the test holds. Cause B is small; PR 4b built "a parameter starts at its least value" and removed it,
   so its reason is read first. A cause no box can hold is named, with its count.
2. **Unique.** Six known cases: the first chunk that stays a branch in three whole-model kernels; parameters the
   computation does not tell apart; the select merge that reads a coordinate only; a `where` of a literal test that
   folds without asking a type; the cut joining its own pieces (PR 6 tried forming each piece once from the parent's
   body and got another kernel; what removes the join is the normal form merging sibling nests over equal ranges,
   which would also give a kernel one nest where PR 6c's `_batched` finds the batch at the lift); arguments that move
   alike keep their parameters' order in a layout, which can move with the size (33 seams).
3. **A subroutine's own loops are renumbered after its parameters**, a rename after the normal form (PR 6's one-off).
4. **Two leftovers of PR 3**, each taken or deleted for good: the load's value key without its empty place, and the
   select merge over copies that call different subroutines.

Held to: the gates of goal 1 after each change; one restamp from main's files at the end.

**6b.3 What lowers.** No change of the form.
- From PR 5: an integer running sum is folded in a float; a kernel that reads a size as a value does not lower; the
  CPU backend cuts at every seam. (PR 6c lifted the refusal of an integer state.)
- From PR 6: `keep` is offered for a value of a step alone, where every seam should have `fuse`, `cut` and `keep`; a
  kernel that keeps a value takes no further cut and no second keep; a kept value was not run under a tensor-core
  tile, a cooperating reduce, or shared and register storage of its state; a program whose output is the value of a
  step itself does not lift; a state read back along the quotient of a flat loop, or along a loop inside a loop that
  binds none of its cells, is forced out (read again after PR 6c, which removed the forced cut); Sinkhorn's row sum is
  computed once a cell since the layout step, because the swept axis is no choice.
- From PR 6c: the latent fault of `lower_fresh` that `stored_body` steps around (a store whose extra coordinate
  precedes the term's own in the opened order is assembled nowhere).
- Whatever PR 6d leaves of FlashInfer's schedule, from its section.

Each gets a general fix, or its refusal stays by name with the reason in the PR body.

**6b.4 One mechanism each.** No kernel is re-keyed: a restamp changes nothing. The rule's three pieces leave Python
(PR 4: forming a recurrence outlines its step's value; the cut asks two of the rule's questions again; four places
rebuild every subroutine a body reaches). Fusion computes its partition once. PR 6's pairs: four places give a node
its ports (the lift, the split, the cut, the kept arm); the lift of a Loop kernel is spelled twice (the lift rule and
the cut's `_lift_pieces`); two proofs of a state's row (`state_cells` and the crate's `varies`); a state's site and a
seam are addressed two ways (`STAGE@map.<n>/scan` and `PLACE@s_<name>`); two orders of sibling loops (the term's
lowering and `apply_output_specs`); the cut pairs the recurrences of two readings by order. (A state's buffer and a
kept value's buffer became one in PR 6c.) A recorded `keep` decision is not read by the restamp (four places), the
placement dataset (two) or the greedy strategy's registered routes. Then every "said twice" row of the inventory.

**6b.5 The special cases.** PR 6's: the state's step and a kept value run once more than they are read; the keep arm's
legality is a trial lift at every visit of the fork; a cut that takes states out relies on how ports are numbered;
eleven refusals by name have no test; the reasons a cut the lift takes gives are never raised or logged. PR 6c's and
PR 6d's one-offs, from their sections. Then every "special case" and "fixed bound" row of the inventory: made general,
removed, or kept with one line of reason where it stands. A fix that would need a new special case is not taken: it is
reported.

**6b.6 Time and memory.** Measured first, against main before PR 4 (`993c542f5`) and the phase's base, both trees side
by side on one host, with the commands that exist; a profile names where the time goes before anything is changed.
What was measured at PR 4: CI's test job 34.9 minutes on PR 3's last run and 60.3 on PR 4's (62.9 at PR 4b, 35 to 40
since PR 5b on the CI host); a golden's import into a fresh tune DB 260 s on main and 491 s at PR 4; one test worker
with its two children collecting the golden lane 2.17 GB and 14 minutes, 3.55 GB and 28 minutes at PR 4; the Loop
passes and the lift over the RTX 5090 hardware golden 7% and 13% above main at PR 4, and program 78 of Qwen3.6-35B
144 s against 34 s with twice the memory; the normal form over 400 stored kernels 19.1 s against 3.4 s; golden
program 7 of the NVFP4 RTX 5090 recipe golden 1,131 to 1,468 s to compile on the dev box at PR 6c and 6d. The known
items: a stored kernel is formed twice on import and built written out beside its kept form (read its identity in
the crate, form nothing); a kernel rebuilt unchanged in Python is normalized again (a patch is in the notes folder,
`pr6b-rehint-keeps-unchanged-kernel.patch`); the crate's memos hold more than their bound says (an entry's weight does
not descend into a call's target); the reproduction gate counts its pools in every xdist worker during collection.
The nightly's time limit is set aside ("Forget about nightly for now").

**6b.7 The gates become tests, and the phase is finalized.** Each gate of the table is a test of the `goldens` lane or
of `make test`, and its script goes (PR 5b's `form_check.py` and `corpus_form.py`, PR 6's `form_gates.py` and order
switches, the cells-read count). Goal 4's two counts and goal 5's one-walk test are written here. Then the documents,
`plans/` under its cap, the restamp, the full suite, the other cards' lane, the corpus on the dev box's card, CI.

### How the work is split (draft)

- **One author for the form.** Every change to the normal form, fusion and the cut is the cleanup session's, in order.
  They touch the same modules, and each needs the gates before the next.
- **Opus subagents for the reading**, and for the changes of 6b.4 to 6b.6 that touch files no other change touches,
  each in a worktree of its own, reviewed in the cleanup session before it joins the branch.
- **Three stacked PRs, on PR 6d's branch or on main**, because only the first re-keys: the form's open points (6b.2,
  6b.3); one mechanism each and the special cases (6b.4, 6b.5), where a restamp must change nothing; time, memory and
  the gates as tests (6b.6, 6b.7).
- **A CPU host of its own,** `emmy-cleanup-cpu`, on the user's word ("Feel free to rent a CPU host on GCP"); it stops
  by itself about 2026-12-18, and the cleanup session deletes it when the phase is done.

### Held to

- No decision about a schedule or about evidence is taken here.
- A change of the form names what it re-keys, and restamps whole files.
- No workaround lands. Where a goal cannot be met without one, the PR body says so and the user decides.
- The lines under `emmy/` do not grow. The crate's balance is reported against main before the stack.

### Open, and the user's to decide

- This section itself: its order, gates and three-PR split are a draft.
- Which limits of 6b.3 are in.
- The nightly's time limit, when it is taken up again.

### When it starts

Started 2026-12-15, when PR 6d was merged (main `886c92e80`), on `feature/subroutine-cleanup` from main. The user
allowed a CPU host for it the same day ("Feel free to rent a CPU host on GCP"). It stays free of lowering features:
PR 6e builds them. Its 6b.3 items stay here where the fix is a general rule or a refusal by name.

### Risks

- **A fix of the form opens another gap.** PR 5 met it more than once. The one-form gate runs after each change.
- **One rule for "minimal" may not exist.** Then three causes get three fixes, which is against goal 7. The count
  says which causes are worth one.
- **The inventory is as good as its checking.** An agent reports a duplicate that is not one in the same voice as one
  that is.
- **The phase grows.** Every row of the inventory is a possible change. A row that serves no goal is left alone.

## PR 6e: the lowering FlashInfer's form needs

Added by the user on 2026-12-15, after PR 6d was merged, to the question whether a lowering phase comes between the
cleanup and the re-record: "Yes, after cleanup". Then, when 6b was split: "After cleanup PR is ready proceed with
realization PR. Let agent rent whatever GPUs needed on cloudrift and GCP. On local 5090 only quick experiments and
tests", and "Opus is fine, helper agents are fine". So it starts from main now that 6b's first half (#1565) is
merged, runs beside 6b's second half, and comes before PR 7. It re-keys no kernel: it adds what a schedule can
realize. It could land after the record, but then the Gated DeltaNet kernels would need a second tune and the
placement prior a second refit; before it, the record measures a real one-kernel arm.

**What it builds,** from PR 6d's list of what FlashInfer's schedule lacks, in order:
1. **A tensor-core tile in a kernel that runs its recurrences itself** (`_swept_root_refusal` refuses it today). A
   week or more; most of the rest waits on it.
2. **One storage for all of a kernel's own buffers.** Golden program 7's 19 kept values do not fit shared memory one
   storage each. Medium.
3. **Operand staging inside a round.** Medium, after 1.
4. **The FP4 group scale as a keep seam.** Small to medium.
5. **Sized before anything is built, each taken to the user:** the blocked inverse (FlashInfer inverts the chunk's
   unit lower-triangular system by blocks on tensor cores; the trace solves it row by row, which may be another
   algorithm, and the goals leave a choice between algorithms to no compiler); warp groups with different roles at
   once; register storage at depth.

**Read first.**
- **From PR 6b:** a state's and an own buffer's storage keyed by content (`STAGE@s_<name>`) is left to this PR, which
  gives each own buffer a storage of its own (item 2), so the key is built once, on the spelling it needs. F1 of 6b's
  second half (sibling nests merged by content) changes the nests `_batched` finds the batch in; read where it stands
  before building on the batch.
- **Golden program 7's compile** fits the dev box's 8 GB again: the kernel-set pick capped its forked copies by the
  machine's free memory, and reads the control group's limit now (6b.6). On a 64-core host with no limit it takes
  871 s and about 130 GB, most of it expanding the arms of the kernel-set forks; a card host for it needs that much
  memory, or a cap on the workers.
- **From PR 6d, not chased:** the FP4 codes of program 7's kept arms (2 to 3 codes beyond one, reached by pins only).

Done when: golden program 7's Gated DeltaNet kernel runs as one kernel under a FlashInfer-style schedule written as
pins, correct on the RTX 5090, with its time set beside FlashInfer's; or this section says what still does not build
and why.

## PR 7: tune, record and refit, once

The only tune, record and refit of the plan, after the form (PR 4, 4b and PR 5) and the schedule space (PR 6) have
stopped moving, and after PR 6b, the last PR that may re-key a kernel, and PR 6e, the lowering. It carries the record
and the refit #1539 left to follow: nothing is recorded or refit before it.

- **Only the hardware goldens, on every card.** The recipe goldens are no part of the run. They are restamped at
  its end (step 8).
- **One large run, spread over the GPU fleet and over agents.** Each agent takes a card and a share of the work
  list.
- **The agents are Opus, not Fable.** Every agent of the run is started on an Opus model.
- **The tuning is manual.** A schedule is worked out and measured by hand. The tuner's search is not what fills
  the goldens.
- **Each agent decides, kernel by kernel, whether it needs tuning or only recording again.** No rule sorts the
  list ahead of the run. A kernel that likely has its best schedule already is recorded with the schedule it has.
- **Each agent also decides which cases a hardware golden holds.** It may add a case the set lacks and remove one
  that no longer earns its place. After this much change the set need not be the one recorded before.

**7.0 The work list.** It starts from the traced programs of every hardware golden, each fused into its kernels in the
form, at the sizes and on the card it was recorded for. Beside each kernel is the schedule its row still names, where
a restamp kept one. No row has kept a time. What an agent weighs: whether that schedule was the best of a tune that
measured others, and whether the kernel keeps a subroutine, whose storage site nothing has measured. Every kernel-set
decision is new, since the seams are the kernel's own subroutines now.

**7.1 The run.**
1. Move the versions that are still to move: the featurizer, the dataset if a pool's label changes, and the plan
   format for a buffer of one launch where PR 6 did not. The tune DB's version is not among them: it moved in each
   PR that re-keyed a kernel.
2. Split the work list by card and into shares, one Opus agent to a share, each on a rented host of its card, each
   from an empty tune DB. Size the run on one card before the others are rented.
3. Each agent tunes by hand the kernels it judges to need it and measures the others with the schedules they
   have, and says which it did for each. It lists the cases it added and the cases it removed, with the reason
   for each. Record rows that keep a value, or the refit sees none.
4. Gather the tune DBs per card and record each card's hardware golden from them.
5. Build the candidate files from what the runs measured beside the best.
6. Export and refit both priors (README, "Fit the priors"). Run the whole reproduction gate. Its known misses are
   the user's call. Then run the gate once more without the pick's recurrence policy
   (`greedy.recurrence_unmeasured`, PR 6d): if it holds, remove the policy.
7. Restamp the realization corpus (`make test-corpus-regen`): its cases pin schedules by hand and are tests, not
   evidence.
8. Restamp the recipe goldens once more. Recording them again is each model's own flow, after this plan. Then empty
   `tests/stale_goldens.py`. The `refresh-golden` skill pins `PLACE=fuse` in its record command and is read again
   against the new fork.
9. Audit the tests: those pinned to a kernel's name, a schedule or a case of the goldens recorded before, the perf
   cases of corpus cases an agent removed, and whatever `tests/stale_goldens.py` still names.

Covers the 10 hardware goldens (six full: A100, H100, RTX 4090, RTX 5090, RTX PRO 6000 SE, V100 SXM2), their 8
candidate files and the realization corpus. Last time a restamp and a refit took 7 to 8 hours on the 128-core box
and a record on six cards two days. Tuning by hand is longer than a record, which only replays.

Done when: every hardware golden is recorded on the form and restamps to no change, both priors are fit on them
and pass the reproduction gate, and the stale list is empty.

**What the PRs before it leave for the run** (from their hand-overs, 2026-12-14):
- **The default pick is the slow arm in places.** With no evidence the prior keeps the chunk rule's state in the
  output's kernel (244 µs against 43 µs cut out, RTX 5090, 32 rows), and it was never fit on an in-launch arm or a
  `keep` arm (a keep arm has one piece, and the placement prior's features read an arm's pieces). Two rules keep main
  from a hang until the refit: PR 6c's one-block rule (a kernel with no grid cuts its recurrences out) and PR 6d's
  pick policy (the uncut arm of a recurrence on evidence or a pin only). Step 6 tests the second away.
- **Record both arms of a recurrence**, the cut and the kernel that runs its steps itself, under a sweep width
  (`WORK=t<n>`), and the kept arms, or the refit sees none. As PR 6 measured by hand: a small program of four chunks
  17.4 µs kept against 27.7 µs; under `WORK=t32` 4.9 against 5.3 µs, and the chunk rule 93 against 10,256 µs.
- **A recorded `keep` decision does not restamp yet** and is no positive of the placement dataset (PR 6b, 6b.4).
- **The featurizer reads the stored form**, whose layout of a state changed in PR 6; no version was moved, so step 1
  moves it. The prior's work feature counts a kept value where it is called.
- **Main's bot fills** add measured rows to the goldens while the stack runs; each restamp of the stack kept them where
  their kernel stood.
- **`recipes/Qwen3.8-27B-EXL3/golden/v100_sm70.json` is deleted** (PR 6c); the recipe's own flow records it again.
- **No rented host is left**: the run rents its card hosts, as step 2 says, and a CPU host for the refit and the
  reproduction gate.

## Risks

- **The written-out form and the kept form can drift.** A step of the normal form that merges or shares in the kept
  body changes what the body is written out to. PR 3 met it twice: a kernel fused in two rounds shared less until a
  splice read its members written out, and the select merge over copies that call different subroutines (3.4) left
  the gated delta rule with more work. PR 4's rule and PR 5's roll run on the kept body and are held to the same
  check: the kernel written out is the kernel it was.
- **The crate's writing out of a call is new code under every kernel.** PR 2 holds it to Python's on every kernel of
  the goldens before Python's goes.
- **Main runs without measured evidence until PR 7.** Every PR restamps and drops the times of what it re-keys, and
  the priors are not refit. A compile from main in between falls to those priors, and a serving image built from it
  may be slower than its golden says.
- **Main is slower until PR 6b.** From PR 4, CI's test job takes about 60 minutes against 35, and the nightly
  `goldens` step does not finish inside its 230 minutes. The user accepted it (2026-12-12).
- **The heavy gates need a rented host.** The restamp, the full suite, the other cards' lane and the cells-read count
  each take minutes to an hour on a 64-core host and do not fit the dev box's limits. Each PR rents one on the
  user's word and deletes it when done; a host left running costs money every hour (Checkpoint).
- **The hardest stages run on Opus** (the user: "Opus is fine, helper agents are fine"). An Opus session sends a
  fault that resists up as a fork rather than digging on.
- **The normal form may not settle.** The rule for what stays reads the loop order, and writing a call out can change
  it. The select merge, the rule and the roll join one fixed point. `test_normal_form_is_final` and the test that one
  kernel has one form hold it.
- **Seams are added.** Every value used more than once is a subroutine, and each is a seam the kernel-set fork
  prices. Compile time on the largest programs goes to those arms today. PR 4 counts them.
- **Seams are lost.** Today a value the reader's own loops hoist is a seam. Under the rule it is no subroutine, and a
  decision that names one is dropped.
- **The roll's open cases hold PR 5.** PR 6 needs the step's shared value and the one body for every chunk, which
  PR 5 gives, so it waits.
- **A chain the roll misses stays a chain of calls**, each computed where it is read. Its cost shows at the lowering,
  where today it shows in fusion.
- **PR 6 may not pay.** Stage 6.0 measures before the lowering is built.
- **Main moves under the tune.** A hardware golden merged during PR 7 is one more item on its work list.
- **The set changes under the priors.** They train on the hardware goldens, so a case an agent adds or removes changes
  what the fit sees, and two agents may choose differently for two cards. The PR lists every addition and removal.
- **The manual tune is the largest job of the plan**, in rented hours, in agents and in days. It is sized on one card
  first, and recording without tuning is what keeps it bounded.
- **A kernel an agent only records may not have its best schedule.** It was the best of the old schedule space. PR 6
  adds sites it was never measured against, and two agents may judge alike kernels differently.
