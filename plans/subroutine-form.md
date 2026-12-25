# Loop IR keeps its subroutines: the work that is left

Audited and rewritten 2026-12-15 on main `384e8b60c`. The PRs that built the form (#1543 to #1565) are merged. Their
sections were cut from this file: what they built is in the `ARCHITECTURE.md` files and the PR bodies, and the old text
is in git (`git show 80640f344:plans/subroutine-form.md`). This file holds what is left, and replaces the old plan's "PR
6b, the second half", "PR 6e" and "PR 7".

| PR | What | Needs | Re-keys kernels |
| --- | --- | --- | --- |
| 8 | The stored files wait for the last PR | nothing | no |
| 9 | The form, closed: one nest for one range, a subroutine's box by content, no text kept for old files | 8 | yes |
| 9b | One form for a computation, whatever way its source spells it | 9 | a few |
| 9c | What PR 9b left: one wrong answer, one refusal, the forms that are not final, lowering time | 9b, before 14 | a few |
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
1. Merging sibling nests by content was last in the cleanup, while the tensor-core work was to start beside it, on top
   of the code that merge deletes. Three places pair sibling nests today, each by its own rule: fusion by the axis's
   name (`_sharing_loops`), the lift by a search over shared loads (`_paired_by_loads`), and the lift again for a
   kernel with buffers of its own (`_batched` and its five helpers, about 240 lines). It goes first now.
2. A recurrence has two realizations, each with its own shared-memory code (`_resident` and `_held` in
   `035_shared_carry`). The tensor-core tile would have been built on one of them. They become one first.

**The merged work breaks rules this repository states.**
3. **The size of a kernel decides its form.** `planned` in `normalize/outline.rs` splits a subroutine by how its sites
   read it only where the parts stand over fewer cells than the whole, and `outline_values` breaks a tie between two
   readings by cells too. So one program at two sizes can take two forms. `AGENTS.md` says no size decides what is a
   subroutine, and the user's answer had no such condition. **Corrected by PR 8's measurement:** this is the small
   part. Of 303 programs held at two sizes 129 keep their form, and with both comparisons out it is still 129. 166 hold
   the same statements in another order: the canonical order compares hashes that hold the sizes (9.0).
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

Merged as #1570. `tests/stale_goldens.py` lists the test functions that hold a stored golden or candidate file to the
compiler; they do not run until PR 14. The form gates run on fresh lowerings. The nightly fill is paused. The nightly
job that drops candidate rows the compiler no longer realizes keeps running (the user's decision): what it drops is in
git.

A review after the merge found what a follow-up PR fixes: CI never assembled a corpus kernel, since its runner has no
`ptxas`, so "every case still builds in CI" was not true; tests that named a stored kernel by its `k_` name would go red
at the first re-key; and no form gate ran on a pull request.

## PR 9: the form, closed

Merged as #1572. What it left to PR 9b: about 1 in 1,000 random kernels still changes when normalized again, and
lowering takes 24% more CPU time than before it. The compiler grew by 1,025 lines, most of it the proof of which loops
are one. Nothing ran on a GPU: the first PR with a card (PR 11) checks PR 9's kernels too.

One author, in this order. The rules of 9.0, 9.1, 9.2 and 9.5 are the orchestrator's design note. Where the code shows a
rule to be wrong, the author stops and says so; no special case goes in beside it.

**9.0 The order reads no size.** First, since every later step compares by the canonical order. A value's number and a
scope's tree are hashes of everything the value is, sizes included, and the canonical order compares them as numbers:
the order of a scope's statements (`ordered_within`), the operands of a product (`operand_ranks`), a subroutine's
parameters (`Site::role`), a recurrence's cells (`cells::role`) and a nest's free loops (`content_key`). So each size
deals the ties anew. A printed text does the same, by its `s_` names and by `1024` standing before `512`. A run supports
it: the prototype of 9.5 compares the statements, operands, parameters and cells with every loop and parameter extent
left out, each call by what it calls without its extents, and by the full hash only where that ties. The GDN chunks of 2
and of 3 tokens then have the same subroutines over the same parameters in the same order. What still differs beside
the extents is the order of the two operands in some products, not yet explained. The prototype leaves out extents
alone, not offsets or multiples, and it did not touch a nest's free loops. The two-size gate is the author's to run.

The rule: two things compare by their shape first, which is all they are with every integer that came from a size, an
offset or a multiple left blank, and then by those integers in the order the shape holds them, as numbers. A call
compares by the shape of what it calls, not by its name. Identity still hashes everything. The crate already numbers a
body with its offsets and extents apart for the stride proof (`value_numbers_apart`, `scope_tree_apart`), though not
its multiples. The order takes that reading, made to hold the multiples too, and no second one is written.

Gone: `extent_digest`, `sibling_spelling` as an order, and every comparison of a hash that holds an integer. One case
stays open by nature: two things of one shape where a size is compared with a constant of the program (`n` beside 16).
The gate says whether a real program has it.

What the second prototype found here (2026-12-16, branch `claude/form-search-fac8cb`):

- **The buffers have an order too, and it read the sizes.** Which buffer a subroutine binds first, and with it which
  operand of a product stands first, followed a hash of where each is read. Ranked by the body without its extents, one
  product of two matrices has one form at 30 sizes, where it had two. This is the order of operands left open above.
- **Two values alike in everything but the buffer they read** stand in the order of what they read. Their ties fell to
  the source order, and a few in a thousand programs changed form when respelled.
- **A symmetric value has one order of its arguments.** `sum_k X[a, k] * X[b, k]` is one value whichever row is named
  first, so a call states such arguments by rank, as a product states its operands. Asked of the subroutine itself: its
  number stays the same with the two parameters exchanged.
- **The cell of a recurrence has no loop order.** Its coordinates are parameters, so a value that reads a part of the cell
  is repeated by the rest, whichever the cell names first. This makes 13 programs longer by one subroutine each.

**9.1 Sibling nests over one range are one nest, by content** (F1). The step belongs to the written-out form, beside the
merge of sibling reduce loops, so a body takes it however it was joined. Fusion's join then only puts the root nests
side by side.

- *Which coordinates are one.* Two coordinates of two nests correspond where the nests touch one buffer at one position
  by them, by the same expression. Correspondences are taken in three ranks: buffers one nest stores and the other
  loads, then buffers both load or both store, then, for coordinates no shared buffer speaks of, equal extents in
  storage order. In a rank they go in the size-free order of 9.0. One joins its two classes unless that puts two
  coordinates of one nest together or two extents that differ.
- *What is legal* is asked of a correspondence before it joins, not of the nest afterwards. A buffer one nest stores
  and another loads must be read at the merged coordinates at every access, or the two nests stay apart at that loop.
  A step loop (one a nest reads its own store back along) runs its trips in order, so there a load of the same or an
  earlier step is legal too. Nothing else keeps two nests apart: no size, no count of reads saved.
- *The nest that results.* Loops stand by how many nests have them, however they were matched, the most shared
  outermost. Ties go to step loops, then to content matches, then to storage order. One thing overrides the count: a
  cell the step mixes, where it reads its state at another value of that cell, stands inside the step loop. A batch
  the state is apart along may stand outside it, and that is what keeps such a kernel many independent blocks.
- *One loop can be a step of one nest and a mixed cell of another.* Found in the review of PR 9 by random kernels run
  before and after: 130 of 7,931 gave a wrong answer, none did before PR 9. "Inside the step loop" is therefore asked
  per nest and not per loop: each nest puts its own step loop ahead of the cells it mixes, and nests that read each
  other's stores put the steps they share ahead of every loop one of them lacks. These orders hold between loops, and
  the count decides only between loops no such order ties. A match that would close a circle of them is not made.
- *A kernel stores each cell once, and a load of a buffer it stores reads what it stores there.* So a body is a set of
  definitions: what each nest reads says which goes first, and the order of the text says nothing. No fused kernel of
  the 506 golden programs stores a buffer in two places or loads one it stores; the storing kernels of states keep the
  contract. Two stores not provably apart are an error. (An earlier version of this rule kept the order of the text.)
- *The steps of a state run outside the cells they mix, in the text a storing kernel is given too.* A kernel runs the
  steps in its own loops only where no loop around the step loop binds a cell the state mixes.
- *A state of two steps* reads its earlier step at a constant. That is a load of an earlier step like any other, and
  one nest the merge cannot order keeps its own loops without keeping the whole body from merging.
- *Equal extents* are taken last, when the content matches of all nests are settled. Each nest, in the order of 9.0,
  gives each coordinate it has left to the first free coordinate of equal extent of the nest joined so far, in the
  order that nest results in. They are taken after the cut, and a digit meets only a digit, a loop some nest walks
  whole only such a loop: a digit is a part of a coordinate, and a chunk of 2 tokens would match it where a chunk of 3
  does not. Two digits meet by their extent alone, whatever the rest of their coordinates are cut into, so the k, q
  and v stores of a projection share the loop over the lanes of a head (PR 1596, which first put the rule in the
  code: read as "a digit takes no match by extent", it parted 51 of 596 golden kernels; read so, 21).
- *A coordinate read as a quotient* is split into digits first, by the one function 9.2 uses, and for all nests
  together: a divisor any nest reads a position by cuts every coordinate read there.

The count over the golden programs and the corpus (2026-12-15): the two ranks by content never disagree with
themselves. Equal extents did, in 10 of 519 golden bodies, when taken between two nests. Taken against the nest joined
so far they cannot. Two other orders were tried on paper and are wrong. Step loops outermost: five kernels lose every
parallel loop their nests share (`reduce/disjoint-output-sweeps-work-sm70` is the smallest). Content matches ahead of
the count: in `fused/gdn-conv-cut-inside-contraction` two of seven nests share nothing with the rest. With the order
above, 1379 pairs of stores share more loops than today, 1231 the same, 19 others and 28 fewer. The 28 are the loop
over two or three tokens in six short GDN chunks of the A100: 18 where an output copies the state after each step, so
its token is the step, and 10 where a token was matched to a digit by extent, which the rule no longer does. The
code had no such rule until PR 1596, whose count is in the rule above.

**A state's two slots are chosen after the nests are final.** Today `seeded` picks them by which reads share the step
loop, and the body is written out again after that. A step that merges and parts nests must never see a buffer whose
cells are stored twice. So the written-out form holds a slot for every step, and the two slots are a decision on
storage made on its result. The digits of `t / 2` and `t % 2` in a state's index, which cut nothing where the steps
are odd, then no longer reach 9.1 or 9.2.

Decided in the review of PR 9 (2026-12-16): the term, its ports and the goldens keep a slot for every step. Two slots
are computed where a term becomes Kernel IR, and by the check that the state fits in shared memory. The CPU generator
and the host runner keep every slot.

**A kernel that keeps a value of a step offers no split of its state.** The split never worked there. The probe loads
the kept value, which no kernel of the split stores (run on the small kept kernel of the tests at `8a7fc6298`). The
load also hides that the kept value reads the state, so the step is not known to be affine in it.

Gone: `_sharing_loops`, `_paired_by_loads`, `_batched`, `_inner_batched`, `_rounds`, `_sunk`, `_grouped`, `_apart`,
`_fuse_sibling_producers`, `_splice_pieces`, and the `close` flag of `joined`. A cut writes each piece as one body from
the parent.

**Sibling reduce loops merge the same way every time.** `merge_sibling_reduce_loops` takes loops greedily in statement
order, and its result is not always final. Instead, one walk (extent, range, step) at a time in the order of 9.0: each
loop of the walk gets the number of loops of that walk on its longest chain of dependences, through any statement, and
the loops of one number are one loop. The merged loops count as one for the next walk.

The number belongs to each reduction, not to each loop. A loop that folds several reductions otherwise stands where the
first of them does, and one that an earlier loop could fold stays where the source wrote it: one kernel in two orders had
two final forms. The second prototype of 9.2 shows it and needs it (commit `7936883e3`: five programs are not final
without it). All reductions that can move do so at once. One at a time, what they share is copied for each.

**9.2 A subroutine's box follows from what its sites read** (F4, K4). Every coordinate a site's arguments read is cut
into digits by the divisors the sites of that computation use. An argument is then a sum of multiples of digits and an
offset. A parameter is one digit, or a run of digits that every argument reads only together. What no divisor reaches
(a clamp, a loaded index) is a digit of its own.

- *A way of reading* is which parameters each argument is made of and by which multiples. It is computed from one site
  alone, and sites of one way are one subroutine: an equality, never first fit, so the order of the sites decides
  nothing. Sites that read in different ways are always different subroutines.
- *The box* spans, per parameter, the least to the greatest value the sites of the way read. The least value is a bound
  of the axis, not an offset in the body.
- No count of cells is compared anywhere, and there is one reading of the parameters, not two to choose between.

Gone: `scaled`, `unscaled`, `given`, `recovered`, `read_alike`, the two readings `outline_values` chooses between, and
both comparisons of cells. The subroutine that stands over 100 times the cells its calls read goes with them, or is
named with the reason.

What the prototype of 9.5 found here:

- **The offset belongs to the call, and it has to go before values are grouped.** The keys of step `t` and of step
  `t + 1` are one computation read elsewhere. `heads` groups by a number that holds the offset, so the sites never meet.
  Grouping them without their offsets, and comparing the sites so too, makes one subroutine of them.
- **A test moves with its coordinate.** `t + k < 3` a step on is folded to `t + k < 2`. The sites are one only once a
  test has its constants on one side. Only tests of coordinates are rewritten so: a test of a loaded value is not.
- **Shifting the argument's own text does not work.** The parameters are then no longer recognized in each other, the
  stream took five parameters instead of three, and the long chunks grew. The offset has to stand beside the argument,
  as the digits and the offset above do.
- **A value over other buffers is a call of a subroutine that exists.** The gate and the up projection are one sum over
  two weights: the gate's is read twice and is a subroutine, the up's stood inline. The rule that works: a value is a
  call where the same computation over the same box is already repeated work. Counting the readers of all buffers
  together does not work: it makes subroutines of single products, and 122 of 700 programs grew.

A second prototype (2026-12-16, commit `529b1a389` of the local branch `claude/form-search-fac8cb`) builds the rule of
this section, and it holds. The two readings and both comparisons of cells are gone. All 700 programs lower, all are
final, none changes its kernel count, and they take 41397 lines where the prototype of 9.5 takes 41738. The chunks of 64
and 256 tokens go from 51 / 362 and 55 / 365 to 46 / 339 and 51 / 357. What it settles:

- **Digits read in one proportion by every index are one parameter,** and a digit that stands right under another is
  one with it where one of the two is never read without the other. A digit two others stand under joins neither.
- **A parameter steps in the finest cells read:** `2 * j` and `2 * j + 1` are two cells of one parameter. In steps of
  the coarsest read they are two subroutines, and the programs take 45310 lines.
- **Whether a site takes a digit's full range is not asked.** Where it was, a site one row shorter read in another way.
- **A clamp is a coordinate of its own.** It is where the value is read, so the caller passes it, and the divisors it is
  read with cut it like any other. One clamp is none: where the value itself makes the clamp's test, the value is over
  what the test reads. Computing every clamp in the body made eight programs longer, the worst by 41 lines, and counting
  the clamps against the digits to choose was no rule.
- **A quotient drops the digit below it** whatever the terms above are multiples of: `(24 * i + 4 * j + k) / 16` with `k`
  below 4 is `(6 * i + j) / 4`. The simplifier learns this. Without it seven programs are not final.
- **A value read at one place, or at places that move together, is a call of the value at any.** The last row beside all
  rows, `X[j] * Y[j]` beside `X[i] * Y[j]`. The place is solved from the difference of the two values' indices, and equal
  content proves it. A place outside the others' range widens the box. Looking for the place among the literals the
  value spells does not work: row 0 of a flat table spells none.

- **The two values are compared as the kernels that store them,** each in its normal form over the ranges it is read at,
  and each read of the one must be a read of the other. A window at token 2 makes an equality of the test that is a bound
  at any token, so a comparison of the indices alone never found it. **The cells they read are compared
  too.** A value whose test never holds is zero at any place, so equal kernels say nothing of what it reads, and it was
  moved to a place where the subroutine reads outside its buffer. Folding such tests first does not close this, as one
  is always left, and counting the cells refuses good places.
- **A read that says only a digit of a parameter agrees with the one that says it whole:** a head scaled by the norm of its
  group is read at the head in one buffer and at the group in the other.

With these, those of 9.0 and those at the end of PR 9b, all programs take 39588 lines at commit `0874ba458`, where main
takes 47227. Take no commit of that branch before `c53da30a5`, and none of `feature/step-outputs-prototype`: they give
wrong answers (9.5). Four A100 programs are longer than on main, by 2 lines each. A GDN chunk takes 232 lines at 2 and 3
tokens, 321 at 64 and 325 at 256.

`values_that_number_alike_under_other_tests_are_each_read_once` sums two taps of a padded row. Decided: the second tap
is the first one step on, so the sum is one reduction over two taps (9.5) that reads the row's value once. The test
keeps its claim, that no subroutine stands there, and its comment gives this reason. The same two taps in two outputs,
not summed, are one subroutine called twice, and two whose tests do not move with the reads stay apart: both are new
tests. Two more tests of the crate look for parameters or loops by the names the old order gave, and fail.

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

A prototype is on the local branch `feature/step-outputs-prototype`, not pushed. It is dirty on purpose, and each
approach is a commit of its own. `normalize/copies.rs` holds back what the copies share while they are compared, and then
lets the existing rule merge them. The later commits go on to the form the GDN should have, the findings of 9.0 and 9.2
included. Over the 700 distinct programs of the goldens, the recipes and the corpus, subroutines / lines:

| | main | copies merged | 9.0 and 9.2 too | any spelling too |
| --- | --- | --- | --- | --- |
| GDN chunk of 2 tokens | 44 / 363 | 31 / 260 | 31 / 237 | 31 / 237 |
| GDN chunk of 3 tokens | 52 / 428 | 31 / 264 | 31 / 237 | 31 / 237 |
| GDN chunk of 64 tokens | 58 / 445 | 58 / 445 | 51 / 362 | 51 / 362 |
| GDN chunk of 256 tokens | 73 / 570 | 58 / 440 | 55 / 365 | 55 / 365 |
| GPTQ layer, 512 tokens | 90 / 811 | 86 / 724 | 81 / 594 | 78 / 549 |
| Lines of all programs | 47227 | 45700 | 41857 | 41738 |
| Programs that changed, grew, failed | | 14, 0, 0 | 360, 4, 0 | 360, 4, 0 |
| Programs not final on a second reading | 0 | 3 | 3 | 0 |
| CPU seconds to lower all programs | 1034 | | 671 | 1167 |

The four that grow are small and grow by two lines each. A small GDN chunk of 2, 3 and 5 steps matches PyTorch on the
host, its state and its convolution history included; the long chunks were lowered and not run. The crate's tests pass
but for the two that go by the old names (9.2). The convolution's Python tests pass but for
`test_bf16_depthwise_conv1d_accumulates_at_f32_and_rounds_once`, which counts the nodes of the unrolled sum. The rest of
the Python suite did not run, and nothing ran on a card.

**The form to reach.** A GDN chunk of any length is one Loop kernel, with each of these written once:

- `stream(t)`: the history where `t < 3`, the projection of token `t - 3` elsewhere. The new history is this, read at
  the last tokens.
- `conv(t)`: one sum over the taps of `weight[k] * stream(t + k)`. Then its activation, its norm and its normalized
  value, over all heads: the query, the key and the value are calls at another head.
- The state step: the decayed state, the key and the correction, a recurrence over the steps, the seed the stored state.
- The output of a step: the state at that step against the query.

The weight decoders stay five subroutines that differ in their box and buffers alone. One subroutine for them needs a
parameter with no extent, which is not asked for.

**The form does not depend on how the source spells the computation.** One causal depthwise convolution was written in
22 ways and lowered at 2, 3, 4, 5 and 9 tokens, alone and with GDN's activation and norm behind it. Before the rules
below, 5 tokens gave 9 forms. Now 21 ways give one form at every length, and every answer matches PyTorch. The ways:
the convolution padded on either side; a window summed, multiplied or stacked, time first or last, the weight first;
the taps unrolled in order, reversed, shuffled, balanced, from a zero, in pairs, or with the last one apart; a token at
a time; the tokens and the taps both unrolled; both flipped; the channels in halves; the history apart; a window that
moves on by a token. (The history apart has no meaning below 4 tokens.)

So `007_conv1d`, the decomposition that unrolls the taps, stays as it is. With it or with the one sum the prototype
first wrote in its place, all 700 programs lower to the same text. What the loop over the taps costs or saves on a card
is not measured.

Each rule is needed by at least one way, as a run with that rule off shows:

- **Terms of a sum that are one body at a stride are one reduction.** The proof is the one the selects take. A term
  whose tests folded joins where the proved body, at its place, is that term. A lone term that is one more trip of a
  reduction joins it. A term that reads the recurrence's step stays in the step.
  **Two equal terms are `2 * x` before any sum is read as a reduction.** The prototype looked at the first pair alone and
  took terms out by name, so `y0 + y0 + y1` lost a row. That is a wrong answer without an error. No stored program has
  such a sum, so the 700 programs, the spellings and the GDN chunks all passed. Random sums that read a row twice
  found it, and a test like that belongs to this rule. PR 9's own version of the rule is right on 2800 such sums.
- **Copies are found in sums as well as in selects,** ahead of the writing out, and what they share is known by its
  content, not by its object: a trace gives each reader a copy. A value several call is shared; a layout or a load is
  not, and is read through. A sum counts only where two of its terms have one shape. Without that limit every `x + y`
  is taken for copies, and the 64-token layers grow.
- **A reduction walks its axis upward,** by the sign most of its reads have. A test says nothing about the direction.
- **A branch that computes what another branch does, at that one's points, is that branch.**
- **A chain whose step only moves its state is no recurrence.** Written out it is a choice, which the selects merge.
- **An index guard has one direction** (`i < 3 ? a : b`, never `3 <= i ? b : a`), and no test that its other tests and
  the ranges already say.
- **A guard whose test holds another guard is unwound** only where it clamps the axis of the reduction right around the
  read. A clamp of a coordinate the whole value is read at is the value's place, and stays.
- **`1.0 * x` is `x`** where `x` is known to be a float.

What does not work: writing the tests a value is read under into its index. Two readers of one value then no longer look
alike: 17 long GDN layers grew, the worst by 241 lines, and 8 were not final.

Not covered, by choice: a convolution split into a sum over the history and a sum over the new tokens, each padded with
zeros. Making one of the two needs `a * x + a * y = a * (x + y)`, which rounds differently, so normalization may not do
it. Not normalization's: the tracer has no `unfold`, no indexing by two tensors at once, no grouped `conv2d` and no
`einsum("ctk,ck->ct")`.

The prototype is not the design: its rules are some 700 lines in a file of their own, lowering all programs takes 1.7
times what it took without them (about what `main` takes), and the fixed point is allowed 24 rounds.

**Decided: two PRs.** PR 9 leaves `007_conv1d` as it is and takes the one rule of these the GDN needs to have its
convolution once: the terms of a sum that are one body at a stride are one reduction. Any other rule comes along only
where a gate of PR 9 fails without it on a stored program. The rest, with the spellings as its test, is PR 9b.

What the prototype settles: `merge_select_branches` stays. Without it on the written-out body 18 programs grow: nine
GDN chunks, and nine small recurrences whose steps are stacked. Copies that read no state were not looked at apart.

The design note settles the rest:

- **It reads the body as the join gives it, as the roll does.** The folded copies of a 2-token chunk do not hold what a
  general step is: nothing in them says which test each folded. So no reading of the written-out body can find it. This
  is the one place the form reads the calls it was given, and it is the roll's already. `AGENTS.md` says so for the
  roll, and gains this. A body read back holds the merged form, so it is final.
- **It is part of the roll.** The roll finds the states of a chain and proves their steps one body at a stride. What a
  step computes beside its state is a second family over the same steps, and takes the same proof. A separate step with
  a proof of its own does not go in.
- **The GPTQ layer's second reading** was put down to the sibling reduce loops of 9.1. With the rules for spellings the
  prototype reads it back as it is, and which of them does it is not known. The author checks.

The kernels of a long GDN chunk are another matter: the lift makes 2, 2, 5 and 6 of the chunks of 2, 3, 64 and 256
tokens. Every chunk is one Loop kernel. The lift parts it, because it finds no grid (`one_block`, `gridded`), and PR 11
removes both.

Done when: the chunks of 2 and of 3 tokens have the same subroutines, with no select over the token between copies of
one computation, and the convolution, its activation and its norm are written once at every chunk length. A test that
every token passes or none does still folds, so their texts may differ in that. A small corpus case holds it: a
recurrence of a few steps whose output reads a short convolution of its input.

PR 9 is done when: the gates pass, the two-size gate included; 8,000 random kernels and 8,000 random recurrences have
the same answers before and after, and none is refused; every corpus case builds; the output of a layout copy takes the
same form inside a region and at a graph output, or the reason is written down (`_retarget_equivalent_output`).

## PR 9b: one form for every spelling

After PR 9, since it changes the same files. The goal is the user's: normalization gives one form for a computation
whatever way its source spells it. The rules that the 22 spellings of the convolution needed are in 9.5, each with a
way that fails without it. What the design asks of them beyond the prototype:

- **Each rule is part of the step that owns its subject.** The terms of a sum, the branches of a select and the steps of
  a chain are three families with one proof. An index guard belongs to the step that reads a value under its tests.
  No file of its own, no switch per rule, no state held beside the walk.
- **A reduction's direction is not a count of its reads.** A tie leaves the direction to the spelling, and how often a
  read stands in the body is not part of the computation. Of the two directions, the one whose body stands first in the
  order of 9.0.
- **What is rolled does not depend on which terms are tried first.** The prototype tries pairs in the order of a hash
  that holds the sizes. Terms of one shape are taken in the order of their offsets.
- **The reduction's type is the sum's,** so a bf16 convolution still adds at f32 and rounds once.
- **The fixed point runs to its end.** A rule that needs more rounds undoes what another did: that is looked for, and no
  count is raised.

**Decided by the user (2026-12-16):**

1. A rewrite may change the sign of a zero in a sum.
2. One chain of operations over different buffers stays written twice: no seam goes on what is computed once.
3. `where` on two `f16` values gives `f16`. That is a small PR of its own.
   **Done in #1607.** A choice (`?:`, `where`, a select) has the type of its two values; its test gives it none and
   is read as a truth value of any type (`Expression::choice` in the crate). On main a `where`'s test took part, so
   two f16 values gave f32 under a bool, integer or f32 test, and f16 under an f16 one. bf16 values still give f32,
   as every bf16 operation does. An f16 mask by coordinates is now one form with its select, which closes "Open:
   `f16` masks" of the rules below. No stored kernel holds a `where` of two f16 values. 25 of the 560 distinct
   kernels the 506 stored programs lower to re-key, all of them i64 `where`s that now take i64 from their values
   and say no type: the next token's choice, a MoE router's choice of experts, and the KV page decisions. On main
   those computed in f32 under a bool test. Their indices stay far below 2**24, so that was latent, but the paging
   program's eviction key, `(clock + 1) * (slots + 1) + slot`, grows with the pager's step counter: past 2**24, about
   2**24 / (slots + 1) steps, main can give one slot to two pages or evict a page the step reads. Two of the 25 change
   a value, that key's kernels, and only there; the other 23 give the same values. A traced f16 `where` keeps torch's
   values on both builds (the trace declares it f16), and is now one `selp.b16`; a card test holds it to torch.
   Left: a `maximum` or `minimum` of two integers still computes in f32, wrong past 2**24 as the `where` was, since
   the operation table gives it no integer form; the paging kernels take i64 minima of page indices (a small PR of its
   own; it re-keys integer maxima). An i64 sum with a bare loop index (`x * 9 + i`) is held as f32 after it, though
   it stays i64 with the index named first; the stored paging key names it, and no sweep of the stored kernels ran. A
   u8 statement has no PTX rule, a sum of two bytes on main too (the next PR that changes the PTX crate).
   **Integers: done in #1617.** One rule, in the crate (`dtype::promote`, the `integer` field of the operation
   table): an operation with an integer meaning whose operands are all whole numbers computes at their integer type.
   A maximum, a minimum, an abs, a square, a copy, a bitwise not and a choice now have one. A loop index is an i32 and
   a cast has its target's type. Over truth values alone, a bitwise operation, a maximum, a minimum or a choice keeps a
   truth value; any other operation is an i32, as C promotes them, so `c + c` is `2 * c` as the normal form writes it,
   and a count of truth values folds at i64 (`folded`). A true division and a float literal make the operation a
   float one. Integer algebra declared a narrower integer, or a bitwise not, computes at its operands' type and
   converts. The trace holds an integer scalar whole, wrapped to its tensor's dtype, traces
   `div(rounding_mode="floor")` as a floor division and refuses `"trunc"`. Main was wrong at any size for a true
   division of integers (7 / 2 gave 3.0), for a truncating one (-7 / 2 gave -4), and for `~x` of an integer (a logical
   not: `~7` gave 0); past 2**24 for an integer maximum, minimum, abs, a truth value in a sum and a scalar in a
   comparison (`x == 2**24 + 1`); past 2**53 for any integer scalar. No stored program reaches any of these at the
   sizes it serves. 34 of the 560 distinct kernels re-key in 29 programs, none with another value: integer maxima and
   minima lose a declared i64 (image-row clamps, page decisions), an `&` or `|` of truth values loses a declared bool
   (page decisions, MoE router), and a cast of an integer to f32 in weight dequantization is now an explicit
   conversion, which main kept only in a buffer's type and fusion dropped. An address is computed in 64 bits whatever
   the cell count: each index part is widened as it is scaled, and a grid past 2**32 threads decodes in 64 bits (a PTX
   test holds a 2**34-cell buffer). Left: a gather's row `(int)v` is held
   at 32 bits, which needs a table of more than 2**31 rows.
   **What #1617 left: done in #1648.** A quotient of integers rounded toward zero and `fmod` are rows of the
   operation table, and the floor ones where the ranges prove neither side negative. `floor`, `ceil`, `trunc`, `round`
   and `rint` of an integer are the integer (a `rounds` field), folded in the normal form. `relu` of an integer is
   `maximum(x, 0)` at its type. A byte is an integer type of the PTX compiler beside the 16-bit ones: held in 32 bits,
   computed there, kept to its low bits where it is defined. A call has the type of the value its subroutine returns.
   Faults met on the way, all of main. The PTX compiler gave a value the range of its expression where its type does
   not hold it, so a 16-bit product that wraps was divided as an unsigned number; a value now has its type's range
   there, and keeps of its factors the powers of two alone. The negation, complement and shift left of a 16-bit value
   kept bits past its type. A recurrence had its seed's type alone, so a count of i64 values from an integer zero was
   an i32. Literals folded on another type than the operation's: past 2**24 on an f32 or a double, past 2**53 through a
   double, past 64 bits as a float, and a constant its type does not hold kept its number. No stored kernel re-keys.
4. A subroutine that only passes on another's result is merged into it (32 of the Gated DeltaNet chunks have one).
5. A rewrite may assume that the values a kernel loads or computes are finite. Main already does where it folds
   `x - x` and `x * 0` to 0.

What the fifth decision joins, so that causal attention takes one form for its three spellings:

- `masked_fill` of the scores, and a mask of `-inf` added to them: `x + -inf` is `-inf`, though it is NaN where `x` is
  `+inf`.
- `masked_fill`, and loops that stop at the row: `exp(-inf - m)` is 0, though it is NaN where `m` is `-inf`.

An infinity the body itself spells is no assumed value: it keeps its exact arithmetic, so `-inf` in a branch of a
select is never folded as if it were finite. A mask that comes in as a buffer stays a load, and nothing is folded by
what it may hold. The assumption is stated once in the IR `ARCHITECTURE.md`, where the folds are, and in the PR body:
a score that overflows may give another wrong answer than PyTorch does.

A short reduction costs nothing by itself: `118_unroll_by_size` writes a loop of four taps out in full. Whether the code
is as fast as today's is measured in PR 14.

Three more rules were found after the 22 spellings (2026-12-16, branch `claude/form-search-fac8cb`), and checked on 700
programs and on random bodies run before and after:

- **A loop that runs as far as a coordinate has come says so to its body:** in `for j in 0..i + 1`, `j < i + 1` holds.
- **A sign moves outwards:** the sign of a factor is the product's, the sign of what a sum folds is the sum's. Both are
  exact but for the sign of a zero, which a reduction already takes from its seed.
- **A test of the place a value is read at goes on reading that place,** unless its readers decide it outright. The load
  beside it keeps the place whatever its readers say, so a test that took what they say told two readers of one value
  apart. A guard of nothing but the axis a reduction walks is that read's own, and no place. The other lines that were
  tried do not work: with every guard that reads the walked axis left out, one program grows by 79 lines.
- **An operation goes into a choice** where every branch but one is a literal or a value that is there already:
  `exp(i < j ? -inf : x)` is `i < j ? 0 : exp(x)`. A literal its type rounds stays a value, and what the operation gives
  of a literal has the type the operation computes at. Without both, f16 arithmetic gave other answers. The prototype
  holds a second copy of the typing rule for this, about 80 lines; this PR keeps one of the two.
- **A mask by coordinates is a select, however it is spelled.** A `where` whose test compares coordinates is the select by
  that test, with the branch that holds at the first cell first. `masked_fill`, `torch.where` and both directions of a
  comparison of two ranges are one form where they were three. One direction for every select does not work: 22 programs
  are then not final. Open: `f16` masks, and a select written the other way round.
- **The simplifier learns two facts of ranges.** `-i` has the range of `i`, turned, so a value read at `i` and at `7 - i` is
  one subroutine. Where the ranges of two sides do not decide a test, the range of their difference does: `i + 1 < i + 1`
  never holds.
- **A cell of one value is no cell of a recurrence's state.** A walk whose states are joined by `cat` is the walk whose
  states are stacked, and starts from the same buffer. Taking such cells out of every subroutine ahead of the roll does
  not work: 13 programs grow, one of the Qwen3.6 layers by 145 lines.
- **Where two values could be what a walk starts from, the later steps decide.** The first state of a running sum is
  `y0 + y1`, and either could be the start. The proof must hold over all the steps.
- **Repeated work is counted in computations, not in readers.** Follow the readers of a value until each ends in a
  subroutine or in the kernel. Where all end in one, the value is computed once, whatever the number of statements that
  read it: the input of a SiLU is no subroutine of its own. This is the largest step of the night, 40511 to 39605 lines
  and 110 subroutines fewer, and it follows the goal "if something is computed once, no point in offering seam". It
  changes the rule `AGENTS.md` states ("a value read more than once"), so that text changes with it.
  - The cut: 508 of the 1230 cuts the goldens record could be compared, and one loses its seam. Three tests of the cut ask
    for a seam on a value computed once, and change: one in `test_subroutine_seams`, one in `test_cut_forks`, one in
    `test_cut_workspace_boundary_store`.
  - Decided above: only values that hold a reduction are counted over several buffers together. A chain of
    operations alike over two pairs of buffers is therefore written twice. The goals "nothing is spelled twice" and "no
    seam on what is computed once" pull apart here.

- **A walk is one recurrence at any number of steps,** also where only its last state is stored. Written out, such a walk
  derives no state twice, so the roll left it flat and the number of steps changed the form. The body is read for chains
  once more after it is written out, until none is left. Rolling the joined chains at once does not work: a sum of taps is
  a chain of additions, and the spellings went from 2 forms to 7 (the search's own run, not repeated).
- **A walk starts from the neutral value** where its first state is its step taken from it: 0 of a sum, 1 of a product,
  minus infinity of a maximum. `cumsum` and the loop from the first row are then one form. An operation on its neutral
  value is its other operand, and the larger of a value and itself is the value.
- **A sum on its own becomes a reduction in the rounds, sums that read one another after the chains are rolled.** With all
  of them after the chains, the guards of a window over 2 or 3 tokens are simplified apart first, and the taps unrolled
  part from the other spellings. With all of them in the rounds, a running sum of `T` rows is `T` reductions.
- **A walk of two steps is the walk of more steps** where its first step holds no loop, as in a triangular solve of
  three rows: row 1 sums over one row, so its loop is gone. The one step that reads as it stands is taken back to the
  place before it, and must give the first step there. A chunk of 3 tokens takes 228 lines where it took 263, as
  chunks of 5 and 8 do, and 6 tokens in chunks of 3 take 230 where they took 521: a walk over chunks has the size of
  one chunk.
  - An integer of that step moves from the one the step before it holds for the same use, and two integers of one use
    come from two. `x[7] - x[5]` taken back to one row twice would be nothing, and was read as the start.
  - The second chunk of two is told the same way, so two chunks take the form of more.
  - What to test: solves of 2 to 5 rows, half of them with one thing changed in one row. 1200 such bodies were right.
- **A choice inside a test is read under the tests beside it:** `i == 2 && (i < 2 ? 0 : j) < 2` is `i == 2 && j < 2`.
- **A value is told apart from its own quotient:** `i < i / 2` never holds and `i / 2 < i + 1` always does, though the
  ranges of the two sides do not say so. The range of the difference does, with `x / k` read as `(x - x % k) / k`.
- **No order reads a size that stands in an index or a test** either: the last row, the width of a window. Any integer
  past zero is any integer there, and content decides what is left. One random body at four sizes, with sizes in its
  indices and tests, has one form in 3600 of 3600 cases. On main 84 of 400 had two or more, and PR 9 at `627be6f66`
  still has 2. Zero and an added constant are any integer too, so `x[i]` and `x[i + 1]` are ordered alike. Where two
  values then tie, their rows order them as numbers: the first row stands ahead of the last at every size. A hash with
  the sizes in it does not work there. Take `e6c7c6566` only together with `83cb01f2a`.
- **Where a body reads its parameters from is solved over all of them at once.** A parameter moved by one moves every
  read by the multiple it is read at, so two places read one value where whole moves of the parameters bring the one
  to the other. That is one linear solve in integers, and it replaces a search that took the parameters in turn, whose
  order showed. Of two ways to move a read, the one that moves fewer of the others. Test: one value at two random
  places; what a whole move joins is one subroutine.
- **A quotient and its value are two digits, and a multiple of the divisor goes out whichever its sign:** `i - i / 2` is
  `i / 2 + i % 2`, and `(c - 36) / 18` is `c / 18 - 2` where `c` is at least 36.
- **A walk is read after the walk it starts from,** so it starts from a step of that one and spells none of it again.
- **A loop over one row is what it does there,** also where a reduction stands inside it.
- **A test reads how far its sides are apart,** so a coordinate on one side and its quotient on the other are its
  digits: 2000 tests spelled three ways part in 10 cases, where 354 did (`a09e94121`).
- **What literals make a literal is read through in the same pass** (`80f819202`). Without it a chain of products from
  zero takes one round per step. Main allows 256 rounds, so a chain of 40 steps passes there and one of 400 ends in an
  error; no stored program is refused. Open: a maximum with zero and a row of reductions of zeros still take a round
  per step.
- **A sum of zeros is zero** in the loop of another sum too (`255eab144`).
- **A choice and the one by the opposite test are one** (`9e8e8c24f`): `x when i <= j, else y` and `y when j < i, else
  x`. It runs once, after the roll, since the copies of a walk must face one way until then. Open: `i == 0` against `1
  <= i`.
- **A test is read where the tests ahead of it fail** (`666998441`), and what a loop says of its reads reaches the
  values ahead of the loop (`c2d7ee36e`).
- **A quotient and the remainder beside it are ranged together** (`30814ed42`): `i - i / 3` is 5 at most for `i` below
  8.
- **Does not pay: one spelling for the guard of an index** (`a ? (b ? x : 0) : 0`, or the guard on the coordinate, or
  a read past its guard at the nearest cell the guard leaves). Four versions were tried. Each took some 400 lines,
  made 9 to 21 programs longer, and made up to 11 not final: a test that ties two coordinates (`tap + token < 3`)
  gives one value two places. Without any of them the 700 programs take fewer lines. The last version is the best
  start if it is tried again.

At commit `83cb01f2a`, the last one accepted as a whole, all programs take 39555 lines and every form is final. Two
A100 programs are 4 lines longer than at `0874ba458`, rightly: two projections sum one content over two weights, so
each sum is a subroutine. The four A100 programs that are 2 lines longer than on main are still so. 13000 random
bodies give the same answers before and after.

The prototype adds 3500 lines to the crate without its tests (25121 on main, 28617 now). Take its rules, not its code:
its switches per rule go, and the search for a digit of an index alone is 800 lines.

Done when: the 21 spellings give one form at 2, 3, 4, 5 and 9 tokens and the right answer, as a test; random small kernels
run before and after give one answer, rows read twice, walks and reads under tests among them, as a test; the form gates
pass; no stored program grows without its reason written down; lowering is not slower than after PR 9 without a reason
found by a profile.

### Found after PR 9b

PR 9b takes the rules up to commit `83cb01f2a`. What the search finds later stands here, each with its accepted
commit, and gets a PR of its own or none.

- **Rows computed from all the rows ahead of them are one recurrence** (`4081c14a8`), as in a triangular solve written
  out. The state is every row made so far. It takes 20 lines at 3, 4, 5 and 6 rows, where it took 25, 39, 56 and 76.
  Open: a source that puts a type on every assignment, and the solve by columns from 5 rows on. None of the 700
  programs changes by it, so it waits.
- **A dimension a kernel stores has one loop, and two where a value of a row stands between** (`fbff00470`). A source
  that stores `out[4 * a + b]` and one that stores `out[c]` are one computation. Every step of the normal form, and
  the join of fusion, reads one loop over each stored dimension; the last step takes the rows apart again where the
  nest computes a value of a row alone, so it is still computed once for each row. 400 of 400 random kernels are one
  form, where none was. Attention heads written four ways are one form, where they were two. Known gap: where the rows
  do not divide evenly, the value of a row stays in one loop, so in this one case a size decides the form.
- **The cells of a recurrence repeat a value only where no order of them computes each value once** (`6eacd65cf`). A
  value that reads a part of the cell gets a name only where another reads a part that does not hold it or lie inside
  it.
- **A choice at every row is one choice read at the row** (`a2ad1525f`), so rotary embedding written row by row takes
  the 26 lines of the short spelling, where it took 108.
- **Each reduction walks its axis its own way** (`89bdf6905`, in place of `05aa45781`), read off the places it reads.
  A sum written up and down is one form in all of 1,200 pairs; 135 of 400 parted before.
- **A maximum of several values is one operation, and rows compared by hand are the reduction over them** (`678c23cee`,
  `9a344e3ea`). The same rule as for a sum, and exact. Products do not pay: a row over its norm is taken apart, and 13
  programs grow.
- **What a branch takes as well as the last is the last's** (`0d703587a`, with `29686e04f`). Padding with zeros is one
  form as a pad, as a concatenation and by column: 4,800 of 4,800 random kernels, where about half were. A guard goes
  only where its test holds somewhere and shares no coordinate with what is read.
- **Each part of a branch's test is read where the tests ahead of it fail** (`39a137aa6`), and the opposite of `!=` is
  one test (`0da26d650`). A choice of choices and the same choices in one list are one form, in 800 of 800.
- **A branch that computes what the next one does at its cell is that branch** (`2bff52f2e`), by the same comparison
  as every other rule of branches. Chunks of two steps are 14 to 22 lines shorter.
- **A walk written out is found among all its values** (`3303595d2`). The classes of values that could be states go,
  with a rule for each shape; the one roll that reads chains of subroutines finds the states. Steps that differ only
  in the numbers they compute with are no walk, since any two numbers lie on a line. Five programs grow by 1 to 4
  lines.
- **A walk is found whatever number of bodies its step takes in turn** (`8b1dd5a7f`). Only steps one or two states
  apart were read, which is a size. A step that takes 3, 4 or 5 bodies in turn is 19, 23 or 27 lines at every number
  of rounds, where it was 30, 38 or 46. PR 9b has this over a buffer per body; over one buffer it still writes 2
  rounds out.
- **A value that reads what the kernel itself stores is no state of a recurrence** (`a4c12d749`), since the steps may
  run ahead of the store.
- **What a walk starts from is proved, not asked for** (`811520682`, `8c8b0efac`, `126ef3fec`, `9aaca01bf`). Every
  value, recurrence and buffer ahead of the first state is tried, and the proof says which is the start. About 200
  lines of conditions go. One has to stay: a buffer with other coordinates than the state has is no start
  (`load X[1, 0]` became `load X[]` without it).
- **A row a walk starts from is a value like a computed row** (`0bc6906be`, `d0417739c`). A running maximum, sum or
  product over loaded rows is one walk from 3 rows on, as over computed rows.
- **Any step that is the proved body at its place is a step of the walk** (`88989919f`). Where two rows a step reads
  are one row, the step holds another text, and the walk stopped there. Now 3 to 6 steps take 12 lines wherever the
  rows meet, where they took up to 23. Open: walks of 3 or 4 steps whose rows meet at more than one step.

The search ended on 2026-12-17 at commit `88989919f`. It passes every check the search had, and still has the three
faults below, so no commit of it is right as a whole. Do not take a commit from between `2746a4b8c` and `9aaca01bf`
alone: those start some walks from the wrong cell. Over the 700 programs:

| | subroutines | lines | crate lines without tests |
| --- | --- | --- | --- |
| main, before PR 9b | 4,662 | 47,227 | 26,994 |
| `83cb01f2a`, what PR 9b takes its rules from | 4,125 | 39,555 | |
| `88989919f` | 4,101 | 39,214 | 29,104 |

Against main 294 programs are shorter and none is longer, by the search's own count. The second day took few lines off
the stored programs. What it gave is one form for more spellings and for walks of any length, and a smaller set of
rules.

**Rules that go without a loss,** each by its checked commit: the second copy of the typing rule (`8e0748a81`); the
mode of the rule for sums that ran in every round, which takes about 30% of the compile time of the 700 programs'
passes with it (`d480921c9`); the reading of a guard off an index ahead of its readers, and the second place a sum was
asked for one region (`4c8a95b49`); two of the three ways to cut a branch out of a select and write it back, 232 lines
(`a9fd4d1b2`, `ccf4a4052`).

**Two wrong answers found in the rules taken up to `83cb01f2a`.** No stored program is hit by either.

- A reduction stored or read while it runs had its axis turned, so every value on the way came from the other end. PR
  9b had it too and is mended (`f8a45afa5`): such a loop keeps its way. The search's mend is `89bdf6905`.
- Two branches of a choice were joined over a branch between them that still held at some of their cells
  (`cover_branches`, mended in `b4fc306b6`). PR 9b does not have this rule.

**Three faults that are still in the search's last commit.** The review of PR 9b found them with kernels the random
tests did not draw. Main is right on all three, and no stored program is hit. A PR that takes a rule from the search
has to have them mended, each with its kernel as a test:

- Two updates of one total in one loop (`s <- add(s, z)`, then `s <- add(s, x)`): one update is lost, so the answer is
  wrong. Since the first night.
- A loop whose reads pull it both ways (`X[1 - k, k % 2]`) turns back and forth until the compiler gives up and
  refuses the kernel. About 3 in 100 of the review's random kernels are refused for it; more since `89bdf6905`.
- `-x * y` with an unsigned `x` becomes `-(x * y)`. The sign of an unsigned number wraps, so the answer is wrong.

One more was old and on main too: a load was moved out of a loop that may take no trip, so it read outside its buffer.
In `for k in 0..i: X[5 - i]` row 5 was read at `i = 0`, where the source reads nothing. PR 9b mends it: a read of memory
leaves a loop only where the loop is proved to take a trip, in placement and where a call is written out.

The kernels and the generator are in `review9b/` beside the search's notes. What the random tests did not draw: mixed
number types, triangles, two updates of one total, and two walks where one reads the other.

**What each rule is for.** The search wrote a table of its rules: what each one says, what breaks with it alone turned
off, and its lines (`PROPOSALS.md` in the notes, "The rules of the form, one by one"). Two findings:

- Four rules, 301 lines, change none of the 700 programs, also with all four off: a reduction stands outside a loop it
  does not read; a reduction that could stand in two loops stands in the first; a sum of a sum over two axes read only
  together is one loop; two ranges that together are one range are one. Each joins two spellings someone can write.
  The user decided on 2026-12-17 to keep them, since one computation has one form whatever its spelling. Neither main
  nor PR 9b has them, so they come in a PR of their own. That PR also takes what PR 9c left ("Left by PR 9c").
- The first two say for a reduction what placement says for a value. Next to try: one rule for both.
- **What #1609 did with them.** The first two are placement on main: a reduction is placed as a value is, and every
  reduction stands in a loop of its own before the merge of sibling loops joins those that walk alike. Eleven pairs
  are a test. Left: a reduction or value that reads no coordinate, inside a loop that takes no trip at some row
  (`for j in i + 1..4` under `for i in 0..4`), stays in it. The trip question has to be asked of the loops a read leaves
  together, which needs an exact test of a point (#1608). The third is not on main, and its pair is open: a sum over
  `c in 0..8` read at `X[i, c]`, a sum over `a in 0..2` of a sum over `b in 0..4` read at `X[i, 4 * a + b]`, and one fold
  over both loops are three final forms of one kernel. A rule for it is on the branch `feature/sum-of-sums-one-loop`
  with those kernels as tests, and was taken out of #1609: it goes with the split of a coordinate, on the list "Two
  forms, no general rule yet" (#1613). The fourth
  is `IntegerPolyhedron::union` in the merge of select branches, and reads those alone: two branches that bind one value
  are one where their points are one polyhedron and no branch between them takes a point of the later one. Left: two
  loops or two totals over ranges that are one range (a sum needs ranges apart, a maximum may overlap); a union the
  join's bounds do not bound (a diagonal less its first cell); a square in five pieces, no two of which are a range.

**Still open in the form:** rotary embedding and the running sum have 3 forms, the triangular solve 2 (3 at 5 tokens),
causal attention 3, which may be 1 now that values may be assumed finite. Rows that do not divide evenly part, as do
`x / x` and maxima that overlap. 32 subroutines in 29 programs hold the number zero alone, each the seed of a walk: to
write it in place is a change of the IR. A test of two written numbers, `5 / 3 == j`, is never true on main, since the
quotient folds to 1.667; PR 9b mends it.

**Not checked in the search:** nothing ran on a GPU and no kernel was measured. The whole Python suite, the goldens
and the cuts did not run on its commits.

### Left by PR 9b: PR 9c

The user decided on 2026-12-18 to finalize PR 9b at commit `98ec74020` and to move what it left to PR 9c (#1592). It
took ten items, each given by a kernel that became a test.

Where PR 9b stands against its base, on kernels neither had seen: 40,000 of the review's generator (ranged loops,
guards and totals; `review9b/gen.py` beside the search's notes, `gen.py show SEED` prints one) and 36,000 of mixed
number types (now the test of typed forms in the suite).

| | base | PR 9b |
| --- | --- | --- |
| wrong answer | 0 | 1 |
| reads a cell the source does not | 224 | 0 |
| refused | 0 | 1 |
| not final | 1,130 | 27 |
| typed kernels that differ | 140 | 25, all the rounding of an f16 sum |

What PR 9c did with each:

1. **Closed.** A range stands for a guard only where no total under it starts from an infinity at a loop that takes no
   trip: the folds read `0 * x` as `0`, which is wrong for the start of a maximum. Seed 10604982 is right.
2. **Closed by item 10's rule.** The direction step and the demand step turned a loop back and forth. A loop that
   reads memory and takes no trip now keeps its range under demand, and the rounds settle on seed 9401130.
3. **Partly closed.** Every reduction of a ranged loop stands in a loop of its own before directions and places are
   taken, and the merge of sibling loops joins those that walk alike. A round has settled where it gives back the body
   it was given. Seeds 9702925 and 9204218 are final; seven are not (below).
4. **Closed: every sum computes at one type.** A sum of whole numbers inside a sum of another type is a value of its
   own from the start of normalization, so `0.5 - 2 * x` and `0.5 * (x - y)` of bytes keep `2 * x` and `x - y` at the
   byte's width. A sum is spelled so that each of its operations computes at its type: ahead of whole numbers of
   another type it opens with a float offset or a term at its type (`0.5 - x`, `z + x + y`), and in an integer sum of
   a wider type such a number added more than once is added that many times. The join of a sum into its readers
   (#1598) keeps the same rule: it writes a definition through only where both compute at one type.
5. **Left.** A subroutine's box check is slow; not started.
6. **Left.** `i / 2 < 1` and `i < 2` are two forms. Reading `q / d < c` as `q < c * d` is exact, but over 120,000
   random kernels it closed two forms and opened four, so it was taken back.
7. **Left.** Lowering is still 14% slower than before PR 9b, and PR 9c adds about 5% of CPU time (below).
8. **Closed.** `max` and `min` are names of `maximum` and `minimum` in the crate's operation table, so the binding's
   flag went.
9. **Closed.** A fold in the Loop IR runner starts from its operation's identity as its type holds it.
10. **Closed.** The demand step reads an index under its guard only where each end of the new index is one the given
    index reaches, branch by branch, and moves a range only where the walk is proved to take a trip or the loop reads
    no memory. Seed 13703511 reads only what its source reads.

The review of PR 9c also found a store the merge of nests dropped (seed 21000588, and its shrunk kernel on main too):
where the direction step takes a nest's loop apart, the merge now takes each statement apart at its own place. Closed.

Numbers for PR 14 and later readers:

- No stored kernel changes identity from the sum rule: the 10,207 stored kernels (3,976 distinct bodies) of the
  hardware and recipe goldens keep their identities. 110 change text from PR 9c's earlier spelling `1.0 - 2.0 * v`
  back to main's `-(2.0 * v) + 1.0`.
- Lowering against main: PR 9c's head before the sum rule took as long as main on the three slowest stored programs
  (about 228 s each). The sum rule adds about 5% of CPU time.
- Random kernels against main: `gen.py` over 120,000 seeds has no wrong answer where main has two, and 49 not final
  against 51. The typed check with bytes and float literals in sums drawn often, over 64,000 seeds: 35 differ by more
  than 1%, all of them on the earlier build too, where 243 did.
- The free-axes rule (a coordinate the output shares with an operand is one axis, as long as each side of every
  product keeps a free axis of its own), against main 55948d31e. Of the hardware goldens' programs, 12 kernels move,
  2 in each of the six: one-row per-head attention, whose 24 heads are now 4 groups of 6 rows and 16 heads 2 of 8, as
  the grouped spelling reads them. Of their stored kernels, 135 change identity: A100 10, H100 21, RTX 4090 31, RTX
  5090 33, RTX PRO 6000 23, V100 17. 93 are copy and reshape pieces that store a flat output their loops walk by
  digits (16 x 512 is now 8192), 20 those attentions and their pieces, 22 kernels with a product, most of them linears
  whose output column was walked by digits (16 x 256 is now 4096). Of the recipe goldens, 27 stored kernels, among them four gated-delta pieces of
  Qwen3.8 27B NVFP4 whose 16 x 3 heads are now 48, and 3 kernels of one program. Their measured rows may name
  schedules the new axes do not offer; the realize step covers every kernel.

What the reviews taught, for every later change to the form: the suite and the random kernels of the crate missed most
of the above. Agents that read the rules and wrote kernels against them found the faults, and a generator written for
the thin spot counted them. Compare against main on the same seeds, compare an infinity exactly, and read a form back
with the memos empty.

### Left by PR 9c

Each goes to the PR of the four rules the user kept (under "Found after PR 9b"), with its kernel or seed as a test.

- **Closed by #1608 (PR A), both wrong answers:** a guarded index read a cell its source could name but never takes
  (`X[0 == k ? (0 == i ? 0 : 3) : 1]` under `0 == k`), and a range read under its guard widened inside its axis while
  a load of `X[2 * i - 2 * j]` in it read past the buffer. The rule: a read moves only where every cell it then reads
  lies between two cells the given read is proved to take, position by position, and a range moves only where every
  read of memory inside it stays between two of the given walk. A cell is proved taken by a point where the read runs,
  with exact eliminations over the integer polyhedron. The crate's random-kernel check now holds a form to the cells
  the source reads, not to its buffer's widest index, and eight reviewed kernels hold the two faults and their
  neighbours (a whole number of the walked axis, a stepped walk, a subroutine's box). What it costs: a read inside a
  subroutine never moves by its parameter's box, since no caller is known to read every cell of it, and a guard whose
  cells no point proves stays. No stored program changes form. Left, on main too and the same with it, from its
  review: a step whose place is read from a `let` is wrong and not final (H7, K1, K2); a step read through a choice
  reads past the source (H8, H9); two kernels raise that the rounds did not settle (J5, J7); one is not final (B13).
  They go to the next PR of the form, each with its kernel.
- **Not a fault, written down by #1609:** a loop of one trip written out seeds a maximum or minimum with ∓1e30, and
  that is right: the compiler starts every maximum and minimum from ∓1e30 (the crate's runner, the kernel's render,
  the protocol). The review's interpreter started from the exact infinity. Three reviewed kernels hold the compiler's
  start. A start from the exact infinity changes what a kernel computes and moves stored forms: the user's decision,
  and PR 14 if taken.
- **Closed by #1609:** the order told two loads apart by buffer name where their indices differ only in an integer
  (`x[a0]` beside `y[a0 + 1]`). Each numbering now decides in full, its integers too, before the next is read.
- **Item 3, closed by #1609 but for two seeds:** five of the seven seeds are final at full size, and six shrunk. A
  ranged reduction whose reads stand past its axis by several sums kept its range where one read was at its place; it
  now counts its trips from 0. Left: seed 8401134, whose shrunk kernel reads one place past its axis by a sum that
  leaves the axis. Counting such a range from 0 closed it but opened seed 21003486 (`store two`), which main has in
  one form, and sizing the axis of the moved range instead put each copy of an unrolled chunk loop on an axis of its
  own, so the merge of copies failed (`test_chunk_loop.py`): both were taken back, and such a range stays as it was
  given, as on main. Left too: seed 8801365 at full size, since `(2 * a + b + 1) / 2` and `a + (b + 1) / 2` are two
  spellings of one value and a subroutine's parameters stand in the order the spelling gives. Taking the multiple out
  of the quotient closed it and opened ten other seeds, so it was taken back. And a range a guard bounds keeps one
  read at its place, so where it was given still decides which read.
- **Closed by #1609:** seed 21001682 (`store two`) and its shrunk kernel. A total two statements update was no
  reduction of its own, so its loop was not taken apart from a maximum beside it. Where a loop or a test inside the
  loop folds the total too, the loop stays whole, as #1631 made main keep it: #1609 first read folds off each
  statement's own definitions and gave a wrong answer for a scan stored inside a nested loop after the update beside
  it, now a reviewed kernel. Whether such a loop may be taken apart is a form question left open.
- **Closed by #1609:** seed 25502222, refused on main and on #1608 (the merge, simplification and placement did not
  settle). A minimum's only reads of its axis stood in a loop that takes no trip, so the demand step spelled them anew
  each round, and the direction step read each spelling as the other way and turned the minimum back. A reduction's
  way is now read off the statements that run (`for k15 in k7 + 1..1` in the shrunk kernel, a reviewed kernel).
- **Closed by #1609:** reviewer kernel I6 B18, final on main and not on #1609 once #1608 was merged into it. A test
  under its branch was decided by the branch's polyhedron without the ranges of the coordinates it reads, so `0 == j`
  under `0 == j + k` stayed open where `1 == j` was refuted. The test now reads those ranges too, as the proof of a
  taken cell does.
- **Item 6, left.** Reading a bound on a quotient by a literal as the bound on its dividend, with an equality at an
  end of the quotient's values as the bound it is, closed `i / 2 < 1` against `i < 2` and changed five stored programs'
  forms. But the three slowest stored programs lowered 4.4 times slower (786 s against 178), so #1609 took it back.
  An equality between the ends (`i / 2 == 1` against `2 <= i && i < 4`) would stay two forms under it.
- **Left by #1609, final on main and not on #1609, with its shrunk kernel in the PR body.** Seed 31013916 (`store two`):
  a sum counted from 0 calls a maximum at `0 == a ? 0 : a - 1`, whose box is taken as -1 to 1, so each round moves the
  callee's parameter by 2. Without the count from 0 all seven item-3 seeds are open again, so #1609 keeps it. The fix
  is the box of a choice, each branch under its test. Seed 31015054 was a second one until #1633 gave two updates of
  one total one order: a subroutine whose parameters each read mirrored takes either direction. No rule decides that
  tie yet.
- **Found by #1609, on main too:** a loop that reads one way through a call reads both ways once the call is written
  out, so it is placed in one round and turned in the next (seed 21002444).
- **Found by #1652's sweeps, on main too, fixed in a PR of its own:** two reads of a running sum were taken for one value
  where a loop inside a loop adds to the sum, in the two branches of a condition, at two loops' steps, and for two
  sums that one loop adds the same to. The value numbering (#1581) now numbers a read by the loops that carry the sum,
  by what the sum held where the loop was entered, and by the branch. A loop that updates two sums stood in the run of
  commuting updates of one of them, whichever a hash map gave first, so a body's number could differ from one call to
  the next; it stands in both.
- **Found by #1652's sweeps, on main too, fixed in a PR of its own:** `i / 2 < k && k == i` became `i == 1 && 1.5 == k`
  in the kernel body (seed 50017242). A test of two integers now floors the quotient a number leaves in it. No stored
  program, corpus kernel or normal form of a generator kernel changes.
- **Found by a scan of seeds 46100000..46805999, on main too, fixed in a PR of its own:** 18 valid generator kernels
  did not settle because a reduction read both ways took the way that stood first in a comparison that read its two
  ways under less than the round knows (demand's facts, a one-trip axis's value), or from two places (placed one
  round, from 0 the next). The two ways are now read as the round's spelling steps leave them, and every reduction
  compared counts its trips from 0. Five more are the merge of sibling nests, which `dissolve-sibling-merge.md`
  replaces. One (seed 46364092) is a sum that holds a coordinate with its half and its parity, which the
  simplification spells two ways.
- **Open, no rule yet:** where reductions read both ways nest and the inner range reads the outer axis, which one is
  taken both ways first decides the comparison. Inner first settles seed 46247912 and makes 31013624 (right and final
  on main) run 256 rounds; outer first, main's order, does the reverse, and so does each order taken twice.
- **Held by tests, each marked with what goes wrong and who acts:** every valid kernel main was last seen to refuse,
  crash on or leave not final. Those with no decided form (the divide by zero in the subroutine solver, the merge of
  sibling nests, the quotient and remainder in one sum, the nest above and its twin, four forms that are not final) are
  under `tests/compiler/ir/stmt/implementation/settles/`; the two whose form is known (the product read twice since
  #1659, the subroutine settled on a second pass) are forms cases.
- **Found by a probe that wrote each normal form out again, fixed in a PR of its own:** a maximum over two cells of
  which only cell 0 is live, beside a store of the same choice, was not final (seed 21171, `store two`; on main since
  #1581). The step that reads a guard as a range read an equality on the axis (`0 == k`) as the bound it is only where
  the first branch held the neutral value, so a live first cell kept its choice, while a live last cell became its
  range. It now reads the equality as a bound on either branch. The probe took `maximum(-1e+30, in0)` for another
  value; it is the start every maximum has, so the body stores the same. The test that replays these kernels now
  checks values on inputs that hold infinities too.
- **The written-out form is not final under its own writing out, and nothing may rest on it:** the normal form written
  out is not always the body written out. A probe found 77 of about 30,000 normal forms (76 differ in content, one in
  names), none among the RTX 5090 golden's 24,600, and the fix above leaves 75 of them. The smallest is the forms case
  of a maximum over a clamped window: written out, the body keeps the range `0..a1 - (0 == a1 ? 0 : a1 - 1) + 1` and a
  choice in the index; the normal form written out has the range `0 == a1 ? 0 : a1 - 1..a1 + 1` and the index `0`. One
  computation, two spellings. Nothing depends on this today: each reader of a body written out writes out the body it
  was given. A memo that would give a body's written-out form from its normal form was not built for this reason; do
  not build one before the written-out form is final. The three seeds the probe saw panic (10860 `run`, 21570 `store
  two`, 30018 with all five flags) are the two divide-by-zero faults held by tests: no new fault.
- **Found by another session's sweep, on main too, fixed in a PR of its own:** the normal form overflowed the stack (seed
  31044846). The step that turns ranges upward moved a loop by how far its reads stand past its axis, and counted the
  reads inside its inner loops: one at `Y[m + k]` stands past `k` by the inner axis `m`. Moved by it, a loop further in
  read its own axis in its range, and asking whether that range is reached never ended. A distance that reads a name
  bound inside the loop is now no place to move to.
- **Found by a scan of seeds 46100000..46805999, on main too, fixed by #1668:** the subroutine rule's comparison
  could pin a parameter to a sum that reads the axis of a loop of the two values (seed 46403341; seed 50008765 ran for
  hours after #1665). #1668 makes such a parameter a value of none; a test holds both kernels to it.
- **Item 5, no cost of its own (#1645):** the box check is at most 2% of `add_89` in its cut form. What made PR 9b's
  stricter check slow is what it left behind, more groups of values to compare with each other. The stricter check is not on
  main and was not tried again, so a box may still cover cells no call reads.
- **Item 7, partly closed (#1645):** #1609 added no lowering time to speak of. The operations of one kernel were
  formed again under other names of its values: 751 of 3,734 times for the program of the slowest kernel (`add_89`).
  They are now formed once. A subroutine's second pass starts from the form its first gave, so one whose first form is
  not final is settled in one pass where main took two (forms case `guard_that_never_tells_in_a_range`); no stored
  program has one. The three slowest stored programs take 13% to 14% fewer instructions, three more 7% to 10% fewer.
  What is left is not in the rule for what is a subroutine: on the cut of the coordinate rule (#1640) with #1645,
  comparing values is 4% of the slowest program and writing the kernel out (`written_out`) 84%.
- The 35 large differences of the typed check, by kind: an f16 sum rounded after reassociation; infinity minus itself
  (values are taken as finite); a literal folded at a narrow or declared type (`x - (x + 2)` of bytes folds to `-2`);
  a float sum truncated into a declared i32 (`(x + 0.1 + 3.0) - (x + 0.1)`, 2.9999998 in the source, 3.0 after
  reassociation).

## Beside the numbered PRs: a sum is written into every sum that reads it

A PR of its own, beside PRs 12 and 13. It re-keys 3 of the 761 distinct forms the stored programs
lower to (`rtx5090_sm120.json` program 436, `a100_sm80.json` programs 386 and 387), so the tune DB's version moves in
it and PR 14's restamp carries them.

The fault: one computation had two final forms, since a sum joined its reader's sum only where exactly one statement
read it, and how many read it depends on how the source was spelled. The rule, in the Loop IR normal form alone:

- A sum is written into every sum that reads it, however many read it. A select takes in a select it picks the same
  way. Two facts keep a sum a value for a reader: the two compute at different types, or a statement the reader depends
  on updates a total the sum read (the rule of the PR beside this one, #1597, held for every reader).
- Once the rounds have settled, one step makes a value of each part two sums share, largest first. A sum that holds two
  parts of one size that share a term reads neither. The step always runs: no size, cost or count decides.

A Kernel IR body keeps the single-reader step: no identity reads it, and without it a sum was computed at another width.

**Left open by it,** each with its kernel:

1. **Parts it does not share.** A part at another multiple: `t = a + b` stored and `u = 2 * t + c` is spelled
   `2.0 * a + 2.0 * b + c`. A difference beside its opposite: `d = x - m` stored and `u = m - x + c` is spelled
   `m + c - x`. Overlapping parts: `a + b`, `b + c` and `a + b + c` keep 4 additions where 3 would do. Sharing the first
   two needs a rule for which of two parts is the value. On 400 random kernels of shared sums this is 1% more additions.
2. **`1.0 *` in a sum whose loads state no type**: `t = a + b + 1.0` stored and `u = t + c` gives `1.0 * c + t`. No
   stored kernel: every one types its loads.
3. **Selects have the write-through and no step that shares.** The two `a100` kernels are 9% longer as Kernel IR text
   (793 statements for 725) and run 11% fewer additions.
4. **A value read by an index.** `load X[k + 1]` computes at the index width and `t = k + 1` at the value's, so the two
   are two computations where the widths differ, and two forms is right there. The rule not built: an index reads a
   value by its name, never a sum of values written inside it. All 124 stored forms that read a value in an index read
   it by name.
5. **A part of a sum that a loop repeats, with one sum reading it,** stays in the loop (`A[j] + B[j] + C[i, j]` under a
   loop over `i`). With two readers it is a value and is moved out. Finding it is a rule about loops, not about parts.
6. **Two faults on main that the PR found and did not fix.** Terms that cancel change the type a sum is computed at: a
   sum of 16-bit terms with one 32-bit term adds at 32 bits, and at 16 bits where another spelling cancels that term (8
   of 400 random kernels of mixed widths). And a Kernel IR body joins a 16-bit sum that states no type into its one
   32-bit reader, since the step there tests no type.

## PR 10: the small pairs

PR #1584. One implementation each for: the count of a kernel's own buffers (D8), `WORK` and `RASTER` read from the typed
schedule (D15), the card's numbers (D18), the type a fold holds (D13), a scan by any combine with an identity (B33), the
wrapper of the six Loop lowering rules (B34), the restamp lowering a program once (E8), and one key for "which rows are
one measurement" (E11, first half). The export asks the DB for a candidate file's rows (E12, first half). The compiler
shrank by 38 lines. The tune DB's version is 34.

What it changes: an integer sum or running sum folds in i64, where it went through f32 and was wrong past 2**24 (12 of
the 815 stored programs get shorter, nothing else moves); an integer running max starts at its type's lowest value; and
a restamp drops 11 rows across four stored files that differ only in how their pins spell one regime, which PR 14's
restamp applies.

What the card run taught: the suite passed and four GPU tests failed, since the tests that hold a kernel's own buffers
were marked for a card though the failing step is a compile. Two CPU tests hold it now. A PR that touches the Kernel
lowering runs the GPU tests of the files it changes before it is marked ready.

Left, each with where it goes:

- **D7, one spread of a cell's loops over a block,** and **D12, the CPU backend's cut rounds:** PR 12. Either way of D7
  changes the schedule space or rewrites every single-cell kernel, so it is run on PR 13's card. D12 needs PR 12's one
  walk over a kernel's seams.
- **B16, one typing of Loop values:** left as two rules on purpose. The lift gives the type a cut's workspace stores and
  `stamp_types` the type a kernel computes at. One rule for both widens a 16-bit norm's workspace to f32, which no
  16-bit atom reads (the slowdown `3a30699c1` took back).
- **D5, one barrier step:** done as far as it goes. The pass that drops a template's barrier asks another question than
  the placing, and reads the same helpers.
- **E11, second half:** whether a record run's row is the schedule of a stored row is still decided twice, in the
  golden's write-back and in the candidate build. One answer changes what tests pin of both: PR 12, with the codec.
- **E12, second half:** "a row with no sizes counts at every size" is written four ways. One way changes the priors'
  training set (3 kernels on the RTX 4090, 4 on the RTX 5090): PR 14, before the refit.
- **The PTX compiler states the thread cap again** (`MAX_BLOCK_THREADS` in the PTX crate): the next PR that changes
  that crate.
- **The Loop IR runner starts an integer max from a float** (`-1e+30f` converted, which C leaves undefined). On main
  too. A kernel's seed takes the type's lowest value, as the scan's now does: PR 9c.
- **The crate does not know `max` and `min` as combines that select** (it knows `maximum` and `amax`), so it types an
  f16 fold spelled that way at f32. The Python side tells it for now. The fix respells every such fold and re-keys every
  softmax: PR 9c.

### Found on a card after PR 10

PRs 9, 9b and 10 were merged with no run of the realization corpus on a GPU. PR 11's first step ran its `correct` stage
on an RTX 5090, on main, on 2026-12-19.

- **PR 9 typed an fp8 or fp4 conversion as an integer.** It moved the promotion rule into the crate, where an operation
  with no row fell to the branch for indices. A decoded NVFP4 block scale became a whole number: one corpus case was
  wrong, 14 GPU tests failed, and 21 of 78 lowered NVFP4 recipe programs, in all three recipes, held such a decode.
  Served NVFP4 models were wrong on main from 2026-12-16. Fixed by #1588, with a CPU test.
- **Ten FP4 and NVFP4 corpus cases compared against a reference of zeros,** since the corpus fed f32 values to fp8 and
  fp4 buffers. #1590 feeds codes and fails a case whose reference is zero. An fp8 or fp4 output is compared code by
  code: no code more than one step from the reference's, and at most 1% one step away. Right kernels differ on at most
  0.51% of codes, the wrong ones of #1588 on 14% to 26%. The fixed floor under the tolerance is gone too: two more
  cases had every value under it and checked nothing.
- **Older than this plan, and still open:** eight GPU tests are refused since #1511 (`STAGE pin 'd2/smem-async' does not
  resolve for this contraction`, and `d2/smem-tma`: six nodes of `test_fp8_block_staged.py`, two of
  `test_nvfp4_w4a4.py`), and `test_run.py::test_run_ir_tile_stage` asserts a text the command no longer prints. PR 11's
  run found a ninth of the same kind (`STAGE pin 'd2/smem' does not resolve`, in `test_fused_edge.py`, the node
  `test_computed_f16_tma_matches_the_compute_fill_bitwise[one-chunk]`). They get a PR of their own, or PR 12 if the pin
  names a site whose key moved.
- **Only the RTX 5090 has run the corpus since PR 9.** PR 14 runs each card's `correct` stage before it records there.

**The rule from this, for every PR left:** before it is marked ready, the corpus's `correct` stage and the GPU tests of
the files it changes pass on a card, and what a compile can show is a CPU test. A suite that is green on a host with no
card says nothing about a kernel's values.

## PR 11: one lift and one realization of a recurrence

Merged as #1589 on 2026-12-19. Every recurrence is lifted one way: a loop of the kernel's term, its state a buffer of the
kernel's own, the seed in the first slot. That lifted kernel is the kernel's identity. The kernel launched once a step
is computed from it where the schedule asks, and is no kernel of its own. Shared memory has one path. A kernel with no
grid is an ordinary arm of the placement fork. A seed that is one number is written in place. Every name on this PR's
list is gone, and `emmy/` with the crates is 369 lines shorter.

**What a pin and a key say now.**
- The empty `STAGE` value means the same on every kernel: the state in global memory, the steps in one launch.
- `serial` is a new `STAGE` value: the state in global memory, one launch a step. It is offered where the loop of the
  steps is outermost. `d1/reg` keeps its spelling and is a storage of the launched kernel.
- A state's key is always its route (`STAGE@map.<n>/scan`), never the bare family. PR 12 replaces the route with the
  state's content.

**On the RTX 5090.** The chunk rule at one and at four chunks, the triangular solve and the delta rule match eager,
launched once a step and in one launch. The corpus has its first case launched once a step. Default picks, in µs:

| | main | PR 11 |
| --- | --- | --- |
| Chunk rule, 1 chunk | 12.5 | 6.6 |
| Chunk rule, 4 chunks | 45.8 | 28.7 |
| Solve, 16 rows | 17.5 | 10.7 |
| Solve, 32 rows, batch 32 | 53.7 | 7.5 |
| Delta rule | 2.6 | 5.8 |

The row copy went: on the 64-row solve the one path takes 152.6 µs, the copy 406.8 µs, direct 231.5 µs.

**Left, and where each goes.**
- The delta rule's default pick is slower, 8 launches where main took 2. The prior scores `serial` and direct the same:
  its features mark only shared memory and registers. PR 14 item 1.
- 43 golden rows and 1 candidate row of recurrence kernels spell a launch a step as `STAGE@map.1/scan=''` (A100 9, H100
  9, RTX 4090 9, V100 9, RTX 5090 7; A100's candidates 1). The restamp must write them `serial`, or they change their
  meaning. Up to 15 rows of the serving goldens spell a state's storage as a bare `STAGE`. PR 14 item 2.
- A bare `STAGE` pin still names one site by its value: `d1/reg` and `serial` can only be a state's. PR 12.
- `OutputSpec.seed`, `TileOp.states` and `carries` stay, in the launched kernel alone. Each reader computes that kernel
  again, behind a memo. PR 12's one walk gives it once.
- No cooperative reduce inside the loop of steps (PR 13 item 6). The solve at 32 rows has no shared-memory row: a block
  holds one cell and the step reads the whole row. PR 13 item 2.
- Launched once a step, a state that an output also stores every step is stored twice a step. PR 13.

## PR 12: one reading of a kernel's decisions

Merged as #1594 on 2026-12-20. One walk of a kernel lists its seams, each with the values it takes, and its schedule
sites, each with the values its catalog offers on the card. The cut, the codec, the restamp, the pick, the featurizer
and the CPU backend read it. Every name on this PR's list is gone, and the code is the same size (703 lines in, 702
out).

**What a key and a pin say now.**
- A seam takes `fuse`, `cut` or `keep` by one rule: `cut` where a piece can compute the value ahead of its readers,
  `keep` where none can and one block owns each cell of the kept buffer with every reader. One decision may mix them.
- The ballot is fuse, one arm per seam and value, and the full projection. Any other decision is built on request by
  one function: a pin, a measured route, the policy's cut of the steps, the CPU's decision.
- A site spells a key where its offer has more than one value, read on the card under its widest precision policy. So
  a kernel's keys differ from card to card and do not depend on `FAST_MATH`.
- A state's storage is keyed by the state's content: `STAGE@s_<hex>`, with `REDUCE@s_<hex>` and `TILE@s_<hex>`.
- A pin that names nothing in a kernel says nothing about it. A bare `PLACE=cut` or `PLACE=keep` is refused.
- The featurizer reads the walk's sites, each at the row's value or the site's one value, so no feature moved.
- The pass that spread a single-cell kernel over 256 threads is gone. The sweep width `WORK=t<n>` does that, as a
  choice, and an empty `WORK` on such a kernel now means one thread.

**Found on the way.**
- PR 11 broke a corpus case and nothing noticed. `reduce/sinkhorn-two-chains-sm70` runs a kernel as cut pieces. PR 11
  stopped the lift cutting a recurrence out, so the case compiled as one kernel and its other rows named kernels
  nothing formed. It still passed. The case now pins the cut by its seam. The check that would have caught it: a case
  holds no row of a kernel its compile never forms. PR 12 counted them, 0 of 262; a test holds it now (below).
- The nine GPU tests refused on main since #1511 were stale tests. They pinned a two-deep ring on a stream of one
  chunk, which is the one-deep ring since #1502. They pass again.
- Three GPU serving tests failed on main and on the branch, older than this plan. A PR of their own fixed them:
  - `test_gen_runner_gpu.py::test_bf16_nvfp4_native_mma_matches_numpy_with_quantization_tolerance` was a stale test, of
    the same kind as the nine: its stream is one chunk. It pins the one-slot ring now.
  - `test_gen_runner_gpu.py::test_sliced_experts_run_a_decode_step_through_the_decode_bucket_slot_program` caught a
    fault of the kernel binder. Two levels of the projection around a tiled product read one value; the inner level
    renamed its copy and the outer level's statements kept the old name. It takes a split as wide as the product's
    whole K, so the test's experts (K of 32) reach it and real ones (512 and up) do not. One rename covers both levels
    now. A corpus case and a walk of every row offered to the slot programs hold it.
  - The same step refuses rows it can build, where the projection's own statements define the value it reads. A PR of
    its own narrows that to a value nothing around the tiled product defines, with a corpus case. It is the one change
    here that moves a default pick.
  - `test_gen_capture_gpu.py::test_rider_split_inside_outer_capture_replays_live` had lost its evidence: the restamp of
    #1514 left kernels of the serving lane's golden with no row and no decision (PR 14 item 6 lists them). The test lets
    the prior pick there until that item records the golden again.

**Left, and where each goes.**
- The pager's table update on the RTX 5090, a single-cell kernel run once a step in paged MoE serving, is slower: 8.13
  µs from its stored row against 0.86 µs, and 67.8 µs against 1.5 µs with no evidence, since the prior picks one
  thread. With `WORK=t256` it takes 0.89 µs. PR 14 item 2 respells the rows, and item 3 records both ends.
- About a third of the stored rows spell a key their kernel no longer offers (5,300 of 17,400 rows with knobs). A
  restamp drops those keys. PR 14 item 2.
- 46 rows key a state by its position, and 18 routing rows spell a bare `PLACE=cut`. The restamp would drop the first
  and refuse the second. PR 14 item 2. PR 12's body has the counts by file, and how a single-cell kernel is read off a
  stored row.
- `tests/serving/helpers.CUTS` pins a bare cut on four Gated DeltaNet runners, so the serving regen raises. Nothing in
  `make test` calls it. PR 14 item 6.
- Each site's catalog was built twice in a compile, once by the walk and once by the schedule fork. Done in
  #1650: the walk names the buffers of the kernel's own by the node the fork names them by, and the fork narrows the
  walk's problem. No offer moved. It is a simpler design, not a faster one: the slow programs compile in the same
  time to within half a percent, so the 1 to 3% written here before was too high. A large restamp peaks about 100 MB
  higher.
- A row whose keys name two storages for the states of one kernel is not realized. PR 13 item 2.
- The wider reach of `keep`, a value a piece could compute ahead that is kept instead, is open. No code and no PR yet.
- The prior can no longer pick a decision over several seams with no evidence, except the full projection. A measured
  one is picked from the tune DB. PR 14 item 3 records the ones the old ballot offered.
- No test held "a corpus case has no row of a kernel its compile never forms". Done in #1650. On PR 11's merge
  commit the new check fails for `reduce/sinkhorn-two-chains-sm70` and for no other case.

## PR 13: a tensor-core tile in a kernel that runs its recurrences itself

Draft #1606. A product whose output rides a store's sweep, a loop of the block the grid does not bind, takes the grid
tile there: the block's threads walk it inside the loop of steps, so a kernel that runs its recurrences itself puts its
products on tensor cores without leaving its launch. It is offered where the product's own region stores each cell once
and loads none of what it stores, and the binder places it where the scalar lowering put that region's sweep.
`_swept_root_refusal` keeps only that rule; its twin in the binder still refuses a cooperative or ILP reduce over the
sweep. A load of a buffer of the kernel's own types its operand, so a product of two kept values is offered tensor-core
cells. A kernel keeps first and is cut after, so a kept value of a step survives the cut. A review by a second agent
found five miscompiles; the fixes are the rules below, and its nine programs then passed 127 checks against eager.

**What a key and a pin say now.**
- There is one tile and two things it is laid over. The kernel's `WORK=w<m>x<n>` is the warp grid of the grid tile and
  of every tile over the sweep, read the same way, and the scalar sweeps share those threads. `TILE@<site>` is spelled
  as before. A site over the sweep that offered one value now offers several, so it spells a key.
- A tile over the sweep fills one slot inside each step (`STAGE` depth 1) and never uses TMA. A kernel with no `WORK`
  takes none, and none is offered beside a scheduled root. Its cells are at most the `WORK`'s threads, and all of them
  where it stages its operands: the binder asserts what the offer promised.
- TMA never reads a buffer the kernel stores itself, at any site.

**On the RTX 5090.** Golden program 7, arm B (the cuts FlashInfer's kernel takes as inputs, the values that read the
recurrences kept): its Gated DeltaNet kernel `k_ea892526d046` runs both recurrences in one launch, 48 blocks, and
matches eager. Main refuses the arm, and main's default pick of the program did not finish. In µs:

| arm | threads | recurrence kernel | program |
| --- | --- | --- | --- |
| scalar, `WORK=t128` | 128 | 871 | 2,200 |
| the Gram product on a bf16 mma tile, `WORK=w1x2` | 64 | 856 | 2,182 |
| the same, the input norm's row statistics at `WORK=t256` | 64 | 874 | 1,093 |
| FlashInfer's recurrence, 64 rows (cited from the gaps plan, E3) | | 63 | |

The products are not where the time goes: most likely the solve's forward substitution (63 steps through global
memory, a barrier each), then the padded Gram products and the decay sums. The input norm's piece `k_38707ea26e05`
is offered sweep widths up to `t512`, and the prior picks none: 1,071 µs at one thread, 38 µs at `t256`. PR 12's offer
has no hole there. The default pick of program 7 now finishes, 36 kernels in 30 minutes with 32 workers.

**Left, and where each goes.**
- The kernel's second paired product (`map.7`, tf32) took a tensor-core tile before the review, at 1,247 µs, through
  TMA alone: its operand `in27` fails the cp.async alignment check ("a slice's offset or a row stride"). TMA is now
  refused there twice: the site rides the sweep, and it reads a buffer of the kernel's own. It needs a narrower cp.async
  copy of `in27`, or both of the next two items. PR 13b.
- A ring of more than one slot, and TMA, at a site over the sweep. `optimize_body` wrongly moves a loop of async
  copies that reads nothing of its enclosing loop out of it, even where that loop fills the same slab again; a ring
  there read a stale chunk. The one-slot rule stands until that is fixed, in a PR of its own, and goes with the fix. No
  corpus kernel on main reaches it. The smallest body is in the notes, `optimize-body-hoist.md`. Fixed by #1615: a
  statement has a side effect where it writes a buffer, so a loop of async copies, TMA loads or fragment stores stays
  in its loop. PR 13b drops the one-slot rule.
- TMA of a buffer the kernel stores itself needs `fence.proxy.async` for global memory, which the PTX compiler does
  not emit. PR 13b.
- A storage for each buffer of the kernel's own (item 2): one `STAGE@s_<hex>` key per buffer, keyed by the content of
  the recurrence or kept value it holds, no key for the kernel as a whole, no key where the offer has one value. Each
  buffer's shared memory is offered where it fits alone, and a complete row is declined in the schedule by one sum of
  every buffer's bytes at the cells a block holds against the card's shared memory; what only the lowered kernel shows
  (staged slabs beside the buffers) stays the lowering's to decline. Whether it gives the 32-row solve a shared-memory
  row is open. PR 13b, with the respell counts by file for PR 14.
- Operands staged inside a round (item 3), `keep` for a value read in groups (item 4), a cooperative reduce inside the
  loop of steps (item 6). PR 13b.
- The trial record (item 5, #1539). Run with the solve PR, below. The default pick that crashed on main ("double free or corruption" in a
  forked worker of the arm expansion, 32 workers, after 12 min 51 s) finished here with 32 workers; it finished on main's
  c74644cad too, 36 kernels each. The crash came once, beside another 16-worker suite on the card; it is not
  reproduced and its source is not known. PR 13b starts with the repro and the record.
- A state stored twice a step in a kernel launched once a step (from PR 11): not on this path, since program 7's arm
  runs in one launch. PR 13b.
- Each site's catalog built twice a compile (from PR 12): this PR does not change the fork. Done since, see PR 12.
- A tile for a side with two sweep axes or none (the kernel's other products), and a warp grid per site: one `WORK`
  for the kernel costs the scalar work around a 16-row tile its threads (64 threads, and the state update walking in
  8 rounds). PR 13b gives a side whose sweep axes are the digits of one coordinate, and a sweep loop of neither side
  between the sides' loops. A side with none, and the warp grid per site, are open, no PR yet.
- A pin the schedule cannot realize is dropped with no error (a `TILE` pin on `map.7` above). PR 13b raises for a pin
  that names a site.
- A kept piece lifted from its stored Loop IR lists a kept buffer both as an output and as a buffer of its own, and
  `own_ports` then zips one port too many (`zip() argument 2 is longer than argument 1`). The live compile does not hit
  it; a corpus case or a golden row on a kept piece does. So the corpus case of the tile over the sweep is written and
  not added. PR 13b, first, then the case.
- Slabs named where they are made, for both arms, in place of their renaming after the walk; and the binder's check of
  a dropped tile taking the swept sites as an argument. PR 13b.
- The default pick of two toys, with no evidence, on the RTX 5090: the chunk rule's kept kernel (chunk 8, 2 heads)
  takes 11.7 µs here against 4.1 µs on main. Both launch 128 threads: here its two products take a scalar tile over
  the sweep and its kept buffers stay in global memory, where main keeps them in shared memory. The bf16 toy takes
  33.3 µs against 36.4 µs, on mma tiles. PR 14 item 3.

## PR 13b: where program 7's recurrence kernel spends its time

In progress on `feature/tile-in-recurrence-kernel-b`. Measured first, before any code. Nsight Compute ran on the
kernel `k_ea892526d046` (golden program 7, arm B). Each stretch of its SASS between two block barriers was matched to
the profiler's timeline of instructions executed, and named by its loops in the Kernel IR. Shares of the scalar arm,
871 µs:

| stretch | share | µs | runs on |
| --- | --- | --- | --- |
| decay sum, 64 steps | 1.0% | 9 | the whole block |
| K·Kᵀ·decay, 64×64 over 128, padded from 16×16 (the solve's seed; no tile site) | 9.5% | 83 | 64 threads |
| the solve, 63 steps | 31.0% | 270 | 64 threads, one row each |
| `map.5`, 16×16 over 128 (the bf16 tile site) | 2.4% | 21 | 16 threads |
| `map.7`, the tf32 site | 0.4% | 3 | 16 threads |
| `map.8`, v_new = k·S, 16×128 by 128×128 | 12.7% | 111 | 16 threads of one warp |
| `map.9`, the output q·S and the chunk's own part | 29.6% | 258 | 16 threads of one warp |
| norm, FP4 quantization, `map.15` the state update | 13.4% | 117 | mixed |

- On a bf16 mma tile, `map.5` takes 2 µs. The two paired products are 24 µs together: `map.7`'s tile buys at most 3.
- The products against the state run on 16 threads: the sweep is the 16 tokens. Each output column is spelled as
  two axes (`a24 + 16·a25`, the FP4 quantization's groups of 16), so the state's side owns two axes of the sweep and
  is offered no tile.
- The solve keeps each thread's 64-cell row in global memory, in two slots. It copies the whole row each step, with
  rows 64 floats apart: L1-bound. 48 of its 63 steps compute the padding the model's own code adds.
- No row offers the solve's state in shared memory. The buffers index the head as `3·a0 + a1`, which
  `own_shared_shapes` does not read as the block's own cells. And the 18 buffers together (123 KB) exceed the card's
  99 KB, where the offer takes all or none. No seam cuts the solve out.
- The two-dimensional thread WORKs the kernel offers are slower: `t16x8` 966 µs, `t16x16` 1,075, `t32x8` 1,559.

**Done when, changed.** The plan's sentence ("both paired products on tensor cores") was written before anyone had
measured. The paired products are 3% of the kernel. The goal behind the sentence is a one-launch kernel that stands
beside FlashInfer's. Done when, for PR 13b: the products against the state (`map.8`, `map.9`, `map.15`) take
tiles, and the solve's state is not copied whole each step. Both by pins and matching eager on the card, with the
table of shares before and after. `map.7`'s feed comes last and may be left, named with its 3 µs. Stage 1 (the axis
over digits, the state products tiled) and stage 2 (the solve's state updated in place) may each be a PR.

**Done (stage 1).**
- A kept piece lifted from its stored Loop IR no longer gets a second port for a kept buffer it holds under its own
  name. The lift pass passes the node's names to `state_ports`, as the cut does. The corpus case
  `scan/recurrence-mma-tile-over-the-sweep` is added; its offer check failed before the fix.
- A coordinate walked by several loops as its digits is one axis of a tile over the sweep. `digits_of` (in
  `ir/address.py`) reads the loops an index entry adds as the digits of one coordinate: each loop once, the lowest at
  a multiple of one, each next at the product of the extents below it. `Sched.swept_sides` takes a side's sweep axes
  as one coordinate where every index entry of the side's operand that reads any of them reads all of them that way.
  The binder rewrites the tile's own cell with each digit read off the coordinate; the bounds fold the operand's
  index back to it. A toy product normalized in groups takes the same tile as the one normalized over its row.
- `map.8`'s two products, `map.9` and `map.15` are now offered tiles over the sweep. Only scalar register tiles at
  three of them: their region's epilogue holds another product or the chunk's own attention, which is no
  straight-line program per fragment. `map.15` is offered mma too.
- A TILE pin that names a site (`TILE@<route>`) the site does not offer raises at once with the site's reason.
  Before, it emptied the site, and the walk ran for minutes on this kernel before it found no schedule. A bare `TILE`
  reaches every kernel, and a kernel with one tile site spells its key bare too, so such a pin keeps the quiet
  reading: a kernel that cannot take it empties its site.
- A sweep loop that is neither side of a tile over the sweep, standing between the loops of its two sides, stands
  around the tile. Found on main from PR 13 by PR 12's session: `einsum("bik,bkj->ibj")` beside an unrelated product,
  fused into one kernel with no grid, was offered `TILE=f26x2` and `f1x2` under `WORK=t16x8` and failed at
  materialize, its batch `a1` bound by no loop. The binder lays the tile where the outer side's loop stood and already
  gave the cells the batch as a coordinate they share; it now writes the batch's loop around the tile, in order where
  the threads share it out. The walk of every offered row now also checks that the bound kernel reads no unbound
  name, and takes this kernel. Four loop orders of the batched product match eager on the card under four tiles.
- The default pick with no pins at all is unchanged. Five toys (the linear state, its bf16 and grouped forms, two
  heads, the batched einsum), each compiled with no pin and a fresh tune DB, pick the same kernels and schedules on
  main and here, within 0.5 µs. With no pin the placement keeps no value, so no product rides a sweep. The slower
  pick of program 7's kernel (2,114 µs against 544 pinned) needs its placement pinned; it is among PR 14's arms.
- A ring of two slots feeds a tile over the sweep: the one-slot rule went with #1615's fix. A ring's last chunk
  prefetches a copy nothing reads, and over a sweep the next round fills the same slots at once: the binder now waits
  for a cp.async copy left in flight at the end of each round. Two rings in rounds back to back, by cp.async and the
  state's two-slot fill, were wrong without that wait and match eager with it, as a test on the card.

**Done (the solve PR, #1642).**
- **A state in one slot.** A recurrence kept two slots and copied its whole state each step. Where no load of the step
  reads a cell the step changes, its own cell included, one slot holds it and nothing is copied. The rule is
  stricter than "no cell another position writes": the block's threads may run a round more than once. No knob.
- **A storage for each buffer of the kernel's own.** One `STAGE@s_<hex>` key per buffer, named by the content of what
  it holds; none where the offer has one value. A row is declined in the schedule where the buffers it shares do not fit
  together, and a row the lowered kernel has no room for is refused: before, on main too, it was compiled from global
  memory under a `d1/smem` label. `block_positions` reads `3·a0 + a1` as the block's own cell.
- **A sum whose every term is zero is skipped,** as one nothing reads was: K·Kᵀ outside the 16 tokens.
- **No cooperative reduce inside the loop of steps.** The solve is 17 µs of 168, and 14 of those are the padded steps.

Golden program 7's recurrence kernel on the RTX 5090, every arm matching eager:

| | µs |
| --- | --- |
| main, stage 1's arm | 541.6 |
| the state in one slot | 316.7 |
| the zero sums skipped, no buffer shared | 270.9 |
| the zero sums skipped, 16 of the 18 buffers shared (all are 113 KB, the block has 99) | 168.2 |
| the same, `map.5` on a tile (`TILE@map.5/map.1/inner=f1x2`, offered since stage 1) | 156.3 |
| the same, K·Kᵀ on a tile too (tried, not landed) | 143.3 |
| the 156.3 µs arm, `map.9` on `f4x2` in place of `f26x2` | 128.0 |
| the same, `map.15` on `f1x8` in place of `f1x14` | 108.0 |
| the compiler's own pick, only the cuts pinned | 938.2 |
| the compiler's own pick, the cuts and `WORK=t16x8` pinned | 281.3 |

Measured again with #1652 and #1654 in: 155.2, 107.4, 930.0 and 279.7 for the 156.3, 108.0, 938.2 and 281.3 rows. Main
on that day: 549.6 with stage 1's arm, 481.7 with the tiles of the 108.0 row, 1,424.1 for its own pick with the cuts pinned.

**Main then moved the kernel (#1659), and every arm got slower, on main and here alike.** The step reads the decayed
product K·Kᵀ·decay at row `s + 1` twice, in its sum and beside it. Both reads were calls of one subroutine,
`s_eb5b555aa166`. Since #1659 the one in the sum calls a second, `s_da9fe29e0696`: the same value one row on. So the
kernel computes the product twice. This is a fault on main, not a cost of the solve PR: plain main lists the same seams.
The kernel is `k_781c3770be1b` now. Nine `PLACE` keys and two `STAGE@s_` keys of the values that read the state have new
names, and one more value is kept. With the pins respelled and both copies kept, in µs, every arm matching eager:

| arm | main before | main now | solve PR before | solve PR now |
| --- | --- | --- | --- | --- |
| the best tiles known | 481.7 | 583.5 | 107.4 | 162.7 |
| the tiles of the 156.3 row | | | 155.2 | 210.5 |
| stage 1's arm | 549.6 | 638.4 | | |
| the compiler's own pick, the cuts pinned | 1,424.1 | 1,531.1 | 930.0 | 986.7 |
| the same, `WORK=t16x8` pinned too | | | 279.7 | 482.4 |

With the second copy not kept, the best tiles take 361. A 4 by 4 substitution shows the split with no padding; it is
written as a forms case and handed to the owner of #1659. When the two are one again, the old names and times should
come back.

The own picks keep every buffer in global memory: no evidence covers the storage choice yet.

Which buffers stay in global memory matters: 212 µs with the two products' outputs (`s_5f73f3712bf7`,
`s_b248df0bb5ed`) out, 257 with the solve's state out, both before the zero sums were skipped.

**The stretches, read again.** The profiler counts a thread's wait at a barrier at the first instruction after it. The
tables above charge that wait to the wrong stretch: the one after the slow one. Charged to the slow one, in µs, scaled
to the bench:

| stretch | main | 168.2 µs arm |
| --- | --- | --- |
| decay sum | 12 | 4 |
| K·Kᵀ·decay | 140 | 35 |
| the solve | 108 | 17 |
| `map.5` | 31 | 17 |
| `map.7` | 2 | 1 |
| `map.8` | 110 | 30 |
| `map.9` | 73 | 33 |
| norm, FP4, `map.15` | 65 | 32 |

**The trial record (#1539), run on the RTX 5090** into a scratch copy of the NVFP4 golden: the dense programs of 16
tokens, each root benched once from the compiler's own pick, then recorded with `--record-greedy --strict`.

| program | roots | time | the kernels' sum, µs |
| --- | --- | --- | --- |
| 1, after the attention | 4, all recorded | 10 min | 90 |
| 4, the attention's projections | 2, both recorded | 5 min | 1,247 |
| 7, the recurrence layer | 3 recorded, the recurrence's own root refused | 43 min | 345 |
| 6, the recurrence layer at one token (7's records need it) | 3 recorded, 1 refused | 20 min | 250 |

- The recurrence's root runs as 15 kernels in 253 µs, 156 of them the recurrence kernel, and a strict compile then picks
  exactly that set from the tune DB alone. It was seeded from this section's pins, not from the prior's own pick.
- **A root with FP4 codes among its outputs cannot pass the strict record.** 237 of 6,144 scale codes differ from
  eager's, by one code. Against the exact reference this kernel set is nearer than eager is (the state's largest error
  4.3e-4 against 4.9e-4; 392 missed codes against 421). A plain bench judges by that reference and passes; `--strict`
  holds a rounded code to one fixed tolerance. PR 14 needs the strict record to judge as the plain bench does.
- **Restamp before recording.** On the stale file the pins name no seam of the stored body, the root stays one kernel and
  hangs. After the restamp the same pins give the set above.
- **Record narrow to wide, every seed first.** A strict record compiles the narrower programs and the other roots from
  evidence, so a root whose siblings have no rows yet is refused. A second pass over the refused ones took them all but the
  two above.

**Three wrong results a review found.** Two are fixed in the solve PR: a state whose steps load no cell but the one they
keep lost its barrier with that load, and a step that loads the state at another column read a reused slot (on main too).
- The third was on main and is fixed there by #1652: `optimize_body` moved a branch that updates a sum out of the loop
  that seeds the sum. A state in one slot reached it. The last list below says what #1652 left.
- Of 4,200 random recurrences run on both trees, 144 checks that main gets wrong the solve PR gets right, 99 of them on
  one thread, and it gets none wrong that main has right. 166 were wrong under a sweep width on both: the next item.
- **Under a sweep width, a state was read before it was computed.** Fixed in the PR after the solve. The loop over the
  columns stands around the steps where a step reads the first column, since one thread walks the columns in order. The
  threads shared the columns out all the same. Now each thread runs that loop's rounds in order, like the steps', and
  shares out the loops inside. The review proposed to refuse the sweep width there; the lowering already had loops
  that run in order, so nothing is refused and no offer changed. No stored kernel's code changes: the 424 stored
  kernels with a recurrence, lowered under each row and under `WORK=t128`, run no other loop in order, and the
  corpus's PTX is the same on both trees.
  On the card, 168 random recurrences at 128 × 128 under every offered width: main 68 runs wrong, the fix none. The tune
  DB version moves to 51, since a row main measured for such a kernel timed racing code.
- **The steps outside the columns.** The lift moves such a loop of columns inside the steps (`steps_outside`):
  each step's columns are shared out, and one barrier ends each step. The state then stands in one slot, where the
  in-order run kept every slot. A loop whose value, defined beside the steps, is read after them stays where it is and
  runs in order: 5 of the 168 card recurrences. Every arm is faster with the steps outside (µs, RTX 5090):

  | program | one thread | `t8` | `t256` |
  | --- | --- | --- | --- |
  | 64 × 8 × 1024, five steps, columns outside | 6,899 | 323 | 414 |
  | the same, steps outside | 3,324 | 174 | 16 |
  | 32 × 512 × 256, two steps, columns outside | 79,026 | 7,791 | 667 |
  | the same, steps outside | 33,514 | 2,568 | 202 |

  So the order is no knob. The prior still picks one thread on both, the slowest arm; the record of PR 14 item 3
  fixes that. No stored kernel moves: all 424 stored kernels with a recurrence lift the same.
- **Left from the steps outside the columns.** A launch a step (`serial`, `d1/reg`) is not offered for such a kernel:
  the batch stands outside the steps, as in any batched kernel. A step that reads its state two steps back reads the
  slot ahead of the seed at the first step (`seeded`), on the host runner too: wrong on main, and not looked into.
- **Pins that ask for more shared memory than a block has** were a search of minutes that found nothing. They are an
  error now, with the sizes.

**Left, and where each goes.**
- **A fold that lists several digit loops** (the 181 kernels of the other line's coordinate split). Stage 1 reads a
  product's output axis only. The K side needs the same two pieces at the lift (`scan_from_loop`): a reduce nest
  whose `Accum` lists several loops becomes one fold axis over the product of their extents, its body reading each
  digit off the coordinate. Exact whatever the operands read, since the digits in full range are a bijection with
  the coordinate. The grid tile's sides need nothing: it tiles one digit and leaves the other as a grid axis.
- **The 48 padded steps of the solve.** The model's code pads the 16 tokens to 64 rows, solves, and slices the first 16
  rows of the solution (`slice_630`, dimension 2 from 0 to 16, right after the last step of the solve). That slice is
  the one reader. In the fused kernel it is a load of the state's last slot at `[63, head, 15 - a11, a12]`, `a11` and
  `a12` below 16. A compile can see the rest from three facts it already reads: the integer range of that load's row is
  0 to 15; step `k` writes row `k + 1` alone; and it reads rows up to `k`. So the rows read are closed under the steps
  that write them, steps 15 to 62 write rows no one reads, and the loop can end at 15. The first place that holds all
  three is the fused Loop IR, where the state is a recurrence and its reader stands beside it. A shorter recurrence is
  another computation with another identity, so it belongs to the normal form (work is only ever removed) or to a pass
  ahead of the cut, never to the lowering. **It is worth 14 µs of 168 now**, not the 290 of the scalar arm: the row
  copies are gone, and the zero cells of K·Kᵀ are no longer summed. Measured with those steps and columns cut by hand
  in the lowered kernel; the output still matches eager.
- **K·Kᵀ takes no tile, because its zero test stands inside the sum.** A product over a padded operand is written
  `Σ select(in range, a·b, 0)`, which is no contraction, so 16 of the block's 128 threads sum it while the others wait.
  The test reads no step of the sum, so `select(in range, Σ a·b, 0)` is the same value and a contraction. Tried in the
  lift: the site is offered every tile, and a 2×4 one takes the kernel from 156 to 143 µs, matching eager. Not landed: a
  cut piece's identity is read off its own form, so the kernel is renamed, and a whole root and its piece then hold one
  computation in two forms. The form is the normal form's to choose; with it there, the guard on a sum of zeros is not
  needed. Open: a decision. Few kernels are re-keyed: 4 of the RTX 5090 golden's 1,642 hold such a sum, and one of the
  103 in the recipe golden of `Qwen3.8-27B-NVFP4`.
- `map.7`'s feed (a narrower cp.async copy of `in27`): 1 µs. Dropped.
- **A grid over the heads of a kernel that runs its own steps: not built, since no kernel needs it.** It came from
  program 154's one-block kernel on main before #1690, which held the steps beside the output projection and the norm
  after it, both summed over all 32 heads: no loop order gives such a kernel a head grid, and #1690's seams cut it
  apart by default. The lift has no gap there: the delta rule's step as a kernel that runs its own steps lifts with its
  heads and columns free, and with its seed read flat or as rows it gives the same kernel. RTX 5090 program 419's
  kernel with no free axis, on main and with #1690, is the input norm's sum of squares over one row of 5120, with no
  recurrence: a reduce in one block, and no fault unless its time says otherwise.
- **The kernel's spill is `map.15`'s, and no rule on the tile's size finds it.** This list blamed `map.9`'s 26×2 tile of
  52 accumulators. Moved one at a time, `map.9` spills about 250 bytes a thread under every tile, none included. With
  `map.15` off `f1x14`, a tile of 14 accumulators, nothing spills, under `f26x2` either. The spill costs little: 128 to
  122 µs with that site untiled. Nor may the offer refuse such a tile: register pressure is the evidence's to judge, and
  the best known row of many kernels spills. Of 6,540 stored rows of the hardware goldens, compiled with today's code
  and assembled with ptxas, 139 spill, on six cards. Refusing a scalar tile of 52 or more cells would drop 14 of the
  rows, none of which spills, and find none of the 139. Closed: the two tiles above go to PR 14 as rows.
- A TMA ring of more than one slot over a sweep: its last box copy arrives on a barrier the next round
  initializes again. TMA feeds a tile over a sweep in one slot until the ring guards or waits for its last prefetch.
- `optimize_body` moved a branch that updates a sum out of the loop that seeds the sum, so the sum kept its first term
  alone. The solve's state in one slot (#1642) reaches it. Fixed in a PR of its own ahead of #1642: an update of a state
  that starts ahead of a block is an effect to placement and to the order, whether the block is a branch or a loop that
  does not seed. The Loop IR normal form had the fault as well. No stored program and no corpus kernel changes. Left, on
  main too: a value that reads a running sum in two nested loops that do not seed is taken for one value.
- The Loop IR normal form merged a loop that starts a sum with one beside it that goes on with another, so one of the
  two sums lost its start or an update. It also made a subroutine of the sum so far, read in the loop around the one
  that goes on with it, and dropped the update of one branch where the sum is read in the other. Fixed in a PR of its
  own on top of the fix above. No stored program and no corpus kernel has these shapes.

## Lowering for the one fusion path

The one-path prototype (#1625) broke lowering in four ways. Each was sorted by running the test's own graph through
main and through main with the prototype's diff; the kernels and the probes are in the notes, `lowering-breaks.md`.

- **Symptoms of the prototype's form, sent back.** Its tie rule put a loop of steps outside the batch, so a state's
  seed and steps shared no loop and the lift had no grid; the join dropped a loop's window, so a split piece lost its
  partition receipt and a bare `REDUCE` pin split it again; a call of a recurrence was read as no read of the state's
  cells. At the prototype's 52649653f all three pass. "A cut finds no subroutine ahead of the loop" was the first: the
  cut found the same piece, and the prior then split the kernel of the steps it was given.
- **A fault on main, in #1618.** A tile over a sweep that holds a loop on neither side of the tile bound no loop for
  it. Main reaches it with no prototype: a batched product whose batch stands between its two output loops, in a
  kernel with no grid.
- **A test that spelled a route.** The every-value-kept case of
  `test_a_buffer_held_in_shared_memory_is_no_buffer_the_launch_owns` said "no tile" at main's two product sites. On
  the prototype's form the products stand at other routes, the pins named nothing there, and the prior tiled them. It
  pins the bare `TILE` now, which reaches every product wherever the form places it. Nothing stored moves.
- **Left with the other line:** the digit cut (`test_a_nest_that_reads_the_heads_in_groups_shares_their_batch`), and
  the Tile lift reading a store in a fold's loop (#1630). The four `test_cut_pieces` nodes that count the requant
  kernel's pieces are the digit cut too: its decided form is main's, so they hold as written.
- **A fault on main under them: a value computed ahead of a sweep was found by names.** The full-projection cut makes
  each reduction computed once ahead of a sweep a kernel of its own. That was found where an argument named fewer
  loops than stand around the call, so a quotient `n / 16` hid a block statistic that each of its block's 16 cells
  folds again. A call is ahead of a sweep where the loops around its reader take more positions than its arguments
  take values; the values are bounded by the integer range of each argument and the loops it names, so a quotient or
  a remainder by a number, or a sum of them, is proved, and nothing is claimed where it is not.

## PR 14: everything put off

**On hold.** The user said on 2026-12-21 to hold PR 14 until they give a green light. The other line of work
(`plans/dissolve-sibling-merge.md`: the coordinate rule and the one fusion path) still changes forms and re-keys
kernels, so a restamp, a record and a refit run before it lands would be run again after it.

1. Move the versions still to move: the featurizer, the dataset, the plan format.
   The featurizer gains a feature for a state launched once a step (`serial`), which it cannot tell from direct today
   (from PR 11), and stops reading a bare `STAGE` as a lone state's storage once the rows are respelled.
   Before the refit, write "a row with no sizes counts at every size" once (E12's second half, from PR 10): it changes
   the training set by a few kernels.
   From #1690: the placement prior gains a feature for repeated work, so it can see an arm that computes one value at
   every reader. It is how often a block computes a value against how many values the value's arguments take: for each
   call in a piece, the trips of the loops a block runs around it over the values its arguments take there, read the
   way `_repeats` in `_subroutine.py` reads a call (an argument's values bounded from above by its range, never
   guessed), the largest of a piece's calls, then summed and maxed over the pieces like the other `S_*` features. It is
   computed in `piece_features` in `features.py`, never stored, and `FEATURIZER_VERSION` moves with it. No rule may
   use it: a key head read at half the query head and a readout read 2,048 times differ only by this count, and only
   the prior may read a count. The cases: RTX 5090 hardware golden program 154 (a whole Gated DeltaNet decode layer):
   on main its default with no evidence was a chain of one-block kernels, the last computing the state's readout again
   for each of the 2,048 outputs, stopped by the watchdog; with #1690's seams the prior finds an arm that runs right
   (700 µs, eager 842). And the 41 other programs where #1690 grew the arms of a kernel the prior decides with nothing
   measured: programs 416, 420, 421, 423, 424, 425 on A100 and H100; 418, 422, 423, 425, 426, 427 on RTX 4090; 101,
   102, 155, 426, 427 on RTX 5090; 410, 414, 415, 417, 419, 420 on RTX PRO 6000 SE; 123, 124, 175, 176, 336, 337 on V100
   SXM2; recipes Qwen3.6 35B A3B FP8 (RTX 5090: 7, 8) and Qwen3.8 27B NVFP4 NVIDIA (RTX 5090: 10, 11, 72, 73). Record
   the arms that repeat a value at every reader beside the ones that compute it once, or the refit sees no case of it.
   Two more RTX 5090 programs where the prior prices such an arm as cheap, both a projection kept whole with the norm
   that reads it. Program 380, before #1686: the root fork takes `PLACE@store.3` (0.014 against 0.023 for the
   seven-piece arm), then keeps the K and V products whole with their k-norm (0.055 against 0.137 for the cut), a
   CUDA-core kernel computing the 3840-long product again for each of the 256 norm positions, about 200 ms; with #1686
   the seven-piece arm is 0.009 and runs in 172 µs. Program 368, on both trees: the last fork keeps the q projection
   whole with its per-head q-norm (0.003 against 0.022 for `PLACE@s_eb2b2ad2cda7`, the cut), a kernel on a 32 × 512
   grid that walks 16 heads and computes the 512 × 3840 product again for each output; it is over the bench limit.
   From #1714, for the user: the placement prior reads each arm's pieces (`kernel_set_ranking`), so where nothing
   measured decides a kernel-set fork, every default compile builds every arm of that fork to rank it. On the RTX
   5090's golden, the cut stage with the pricing build skipped (the prior's builds and the cut itself) is 8.0 of 14.5
   minutes of program 186's first attempt; with that build on it was 7 of 25 minutes on program 427 and most of the
   first attempt's 4 hours on program 433. Features read without building the pieces would remove it; that is the
   prior's design, not taken up without the user.
2. Restamp every golden and candidate file from main's. Take the test functions of PR 8 off the list.
   Before the restamp, respell by hand the rows whose spelling changed its meaning. From PR 11: a state's empty
   `STAGE` value that meant a launch a step becomes `serial` (44 rows). From PR 12: a state keyed by its position takes
   its content key (46 rows), a bare `PLACE=cut` names its seam (18 rows), and an empty `WORK` on a single-cell kernel
   with a free loop becomes `WORK=t256` (67 rows). The keys of one-value sites need no hand: the restamp drops them.
   From PR 13: 172 golden rows over 105 kernels and 1 candidate row, every one a kernel with a product that reads a
   buffer of its own (A100 29, H100 28, RTX 4090 38, RTX 5090 29, RTX PRO 6000 19, V100 29; A100's candidates 1). Their
   operand is now typed, so the site offers tensor-core cells and spells a key, and TMA is withheld there: a row that
   names TMA at such a site is no longer realized and is respelled or dropped. No stored kernel has a tile over the
   sweep.
   From the solve PR (#1642): the storage key of a kept value is its content and no longer the graph node's name. No
   golden or candidate row stores the old spelling; the one corpus case that did is respelled.
   From PR 13b: none. On every row of the hardware goldens and candidate files, each key's offered values are the same
   on main (`b88c7646d`) and on PR 13b's head: the same keys, the same values, the same count of each. No stored
   kernel has a product over a sweep that the new reading, the rings or the batch loop reach. No identity moves,
   since PR 13b changes no Loop IR and no normalization, so the tune DB version stays.
3. **Record first, then tune.** Each card replays its golden with the schedules the restamp kept. The old times are in
   git at `d4bbb796d`; an agent reads them beside the new ones when it decides what to tune. Both arms of every
   recurrence are recorded, and the kept arms, or the refit sees none. So are both ends of the sweep width on every
   single-cell kernel, a launch a step beside one launch, and the decisions over several seams the old ballot offered.
   From PR 13: golden program 7 of `recipes/Qwen3.8-27B-NVFP4` with its arm B (the cuts and the kept values above),
   scalar and with the bf16 tile over the sweep, and its input norm at both ends of the sweep width, or the refit sees
   none of them. Its default pick takes 30 minutes on 32 workers: record it on its own, not beside other programs.
   And the chunk rule's kept kernel with a scalar tile over the sweep beside its scalar arm with the buffers in shared
   memory, which the prior, new to the site, picks 2.8 times slower.
   From PR 13b: program 7's recurrence kernel with the PR 12 placement and `WORK=t16x8`, both with the tiles the
   search picked before rings were offered (`map.9` f26x2, `map.8/map.1` f1x2, `map.15` f1x14, `map.7` f1x8:
   544 µs) and with the prior's own pick once rings are offered (`map.9` f26x14 among others: 2,114 µs), so the
   refit sees tiles over a sweep and rings at those sites.
   From the narrower refusal: the binder builds rows it used to refuse, and the prior picks one of them for a kernel of
   the four-chunk recurrence in `test_recurrence_realizations.py` launched once a step (`WORK=t16x8`, inner tile f4x4:
   5.5 µs, where a kernel on no tile takes 2.9). Record both. Of the 23 Gated DeltaNet programs of
   served shapes, 21 keep their picks (the PR lists them); the hardware golden's 432 did not finish, and 433 fails on
   main.
   From #1708 (closed): `cumsum(x @ w)` at 128 × 512 × 256 on the RTX 5090, a scan over a product. With no evidence
   the prior picks the scan in one launch with no cooperation (877 µs) where `WORK=t32` with a cooperative scan runs
   at 24.8 µs, as fast as eager (24 µs): a mispricing of 35 times. Record the uncooperative row, `WORK=t32` coop and
   `WORK=t8` coop (33.8 µs), or the refit sees no cooperative scan.
   From #1667: a program that stores a row a step and reads the column-0 cell the step before stored (64 × 8 × 1024,
   five steps, kept whole), at one thread (6,727 µs), `t8` (313 µs) and `t256` (372 µs). With no evidence the prior
   picks one thread, the slowest right arm, on main too.
   From the solve PR: the same kernel with every buffer but `s_5f73f3712bf7` and `s_b248df0bb5ed` in shared memory and
   `map.5` on `f1x2` (156 µs), with none shared (271 µs), and with the solve's state alone left out, or the refit sees no
   storage choice per buffer. The best arm known has `map.9` on `f4x2` and `map.15` on `f1x8` beside those (108 µs, no
   spill). Record it, the arm it came from (156 µs), and the compiler's own picks (938 µs with the cuts pinned, 281 with
   `WORK=t16x8` too). Those times are from before #1659, which computes the decayed product twice (`s_da9fe29e0696`
   beside `s_eb5b555aa166`): the same four arms take 163, 211, 987 and 482 µs since, with the pins respelled. Check first
   whether that is fixed: a fix renames the keys again and gives the 108 µs kernel back.
   From the evidence gate (`test_every_program_has_evidence_for_its_default`, on the list until this PR): a
   program has evidence for its default compile (no pins, at the sizes its traced program binds) when each of its root
   kernels is priced from the file's rows, its own or its pieces' through a stored decision. The record list starts
   from what it names, counted on main a1fc26605. A program priced only under another regime (all of them with fast
   math off) needs a record run with the default's pins; one with an unpriced root needs a row at all. Whether the
   rows of another regime stay beside the new ones is the user's call at this PR.

   | hardware golden | programs | evidence | only another regime | a root with no price | no stored kernel |
   | --- | --- | --- | --- | --- | --- |
   | A100 | 438 | 171 | 17 | 234 | 16 |
   | H100 | 438 | 160 | 34 | 229 | 15 |
   | RTX 4090 | 438 | 160 | 33 | 230 | 15 |
   | RTX 5090 | 439 | 161 | 40 | 223 | 15 |
   | RTX PRO 6000 SE | 438 | 189 | 0 | 233 | 16 |
   | V100 SXM2 | 433 | 185 | 18 | 215 | 15 |
   | V100 (`v100_sm70`) | 41 | 12 | 27 | 2 | 0 |
   | RTX 4080 | 8 | 0 | 8 | 0 | 0 |
   | RTX PRO 6000 (`rtxpro6000_sm120`) | 9 | 0 | 8 | 1 | 0 |
   | RTX PRO 6000 WS | 9 | 0 | 9 | 0 | 0 |
4. Fill the candidate files from what the runs measured.
5. Refit both priors and run the whole reproduction gate. Remove `recurrence_unmeasured` for good. If the gate then
   fails on those kernels, the evidence or the features are short, and that is what gets fixed.
6. Restamp the recipe goldens. Recording them again is each model's own flow. Name the seams in
   `tests/serving/helpers.CUTS` first, so the serving regen runs. Since #1514's restamp, 29 of the 290 kernels in the
   lane's sm_120 golden have no row and no decision (none of 423 before it):
   - `llama.l1.rider`: 1, in the program of any token count;
   - `qwen3_5.gdn.l2`: 9; `qwen3_5.gdn.l2.bf16`: 6;
   - `qwen3_5.hybrid.f16`: 10, six in the recurrence's programs and four in the attention layer's;
   - `qwen3_5.hybrid.f16.verify3`: 3, in its programs of two and three rows.
   No other runner and no wrapper has one. Once the regen covers them, the rider split test in `test_gen_capture_gpu.py`
   goes back to strict evidence (it passes `strict=False` until then).
   From #1711: a row is evidence only where the kernel carries every site the row names. 98 rows vouched before it and
   do not now, every one for a site or a family its kernel no longer carries (counted on 5d6d0a2a1 and 397f92859,
   with each row's own kernel rebuilt in isolation; 190 rows could not be rebuilt and are not counted):

   | file | rows | value still at some site of the old pick | old pick ran another schedule |
   | --- | --- | --- | --- |
   | lane `serving_sm120` | 21 | 17 | 4 |
   | lane `serving_sm80` | 19 | 17 | 2 |
   | lane `serving_sm90` | 19 | 17 | 2 |
   | lane `serving_sm70` | 17 | 13 | 4 |
   | lane `serving_sm89` | 17 | 13 | 4 |
   | recipe `gemma-4-12B-it` (RTX 5090) | 5 | 0 | 5 |

   In the 77, the row's value sits at a respelled site of what the pick took before #1711 (`coop` at `REDUCE@inner`
   where the row names `REDUCE@map.1/inner`): likely the measured schedule, not proven. In the 21 it ran another: a
   serial reduce where the row names `coop` (the `k_unsqueeze_reduce` rows), or no tile where the gemma rows name
   `TILE=f4` on a kernel with no TILE site. For a lane row, recording again is the serving regen: a record run of
   the lane that writes the schedule each kernel realizes as a stand-in row, with no card timing. The MoE generation
   tests build under strict evidence from those rows, so they are on `tests/stale_goldens.py` until this item; it
   takes them off.
7. Empty `tests/stale_goldens.py`, start the nightly fill again, rewrite the stale documents (about 35 places) and
   `AGENTS.md`, run the full suite and the other cards' goldens, and delete every host.

Done when: every hardware golden restamps to no change, the reproduction gate passes without the policy, and the list
of expected failures is empty.

**Known for the run:**
- A kernel can keep its identity and lose the schedules its rows name. The identity is of the computation, and the
  schedules a site offers have depended on how the body is spelled: a sum beside a store over one loop and over two
  loops is one identity, `k_cfe47a2af2de`, offered 9 schedule rows in the one form and 95 in the other. So after the
  form change `emmy golden realize` runs over every kernel of every golden and candidate file, not only the re-keyed
  ones. The third Tile PR of the other plan's lowering list makes the two spellings offer one schedule space.
- With no evidence the prior keeps the chunk rule's state in the output's kernel: 244 µs against 43 µs cut out.
- 47 stored programs traced before #1546 keep unused constants, and an MXFP4 or EXL3 program traced afresh lowers to
  other kernels (#1548). Trace them again.
- `recipes/Qwen3.8-27B-EXL3/golden/v100_sm70.json` was deleted; its recipe's flow records it.
- The RTX 4080 golden (9 rows) has no card to rent. It is deleted unless the user has one.
- PR 10's restamp was held to main's on a third of the stored programs (1,238), each restamped alone. They agree but
  for what PR 10 means to change: the rows that are one measurement twice (two in the RTX 4090 golden, one in the RTX
  5090's), and the kernels with an integer sum, which are re-keyed. One of those is dropped where main rewrites it
  (`recipes/Qwen3.6-35B-A3B-FP8/golden/rtx5090_sm120.json`, program 81: no fresh kernel writes its outputs). Read why
  before that file is restamped.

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
| 3 | 1 + 1 + 1 | PR 9b; PR 11; PR 12's seams, in `_subroutine.py`, `030_cut.py` and `search/` |
| 4 | 1 + 1 | PR 13, with a card; PR 12's keys, after PR 11 |
| 5 | 1 | PR 9c, any time after PR 9b and before PR 14 |
| 6 | 1 a card | PR 14, the RTX 5090 first; then one more for the refit |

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

On the user's Mac, in the orchestrating session's notes folder
(`~/Library/Application Support/Claude/side-session-notes/local_111d48fe-2cc6-476a-b7dc-707e267609b5/`), which every
session it starts can read:
- `pr6b-inventory/`: six reports, 180 rows, with `SUMMARY.md`. The letters and numbers above name its rows. A row is a
  reader's claim until it is checked. The copies on the RTX 5090 box and on the CPU host are gone.
- `pr9b-handover.md`, `pr10-pr-body.md` and `pr10-ptx-compare/` (the PTX of every corpus case before and after PR 10).

The older notes (`cells-read/`, the form gates as scripts, golden program 7's pins and numbers) were on the RTX 5090 box
and are not kept; the form gates are tests now.

On the user's Mac, in `~/Projects/emmy-worktrees/form-lab/`: the form search. `PROPOSALS.md` has its 91 entries, the
table of the rules and the summary; `VERDICTS.md` says which commits were accepted; `cx*.py` are the tests with random
kernels and `interp.py` runs a kernel by value. The commits are on the local branch `claude/form-search-fac8cb`, which
is not pushed.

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
