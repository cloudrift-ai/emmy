# A fingerprint as the identity of a kernel

Written 2026-12-27 on `d3819253f` of `prototype/subroutine-three-steps`. No code of the repository was changed. The
owner: "As the identity: Work out schedules and cost so that the fingerprint can replace the hash of the form".

**How each claim is marked.** **[code]** read from the code. **[scratch]** measured with a program of about 300 lines
outside the repository. **[plan]** or **[proof]** read there. **[mine]** my judgment. A table is marked once, above
it.

## The answer first

1. **It can replace the hash of the form where evidence is joined.** That is the one place where two spellings of one
   computation cost something today. The other uses ask only "is this the same body", and an exact hash of the body
   answers that faster and with no chance of a mistake.
2. **Schedules: the schedule travels with its body.** A row stays filed under the body it was measured on. A compile
   looks its own body up first. Only if that finds nothing does it look for a stored body with the same fingerprint,
   and then it compiles that body, with its buffers renamed. The kernel cache does this renaming already. It needs one
   new thing: a stored body taken as it stands, not normalized again as it is read.
3. **Cost: too high for every kernel, low enough for the few that need it.** At full sizes, with a few stored cells
   picked, the median kernel takes 0.04 s. About a quarter of the RTX 5090 golden's kernels would take more than 15 s
   a run. But the types and shapes of the buffers alone tell 1,582 of its 1,642 kernels from all others, so a
   fingerprint is needed only where two bodies agree in those.
4. **Loops may not be made smaller.** The proofs settled this the same day. Only stored cells may be left out.
5. **What goes is less than hoped.** No step has to give *one* form any more, so the pressure for new rules ends. But
   most steps also shorten a body, share a loop or name a cut, and those stay, as readers that may miss.
6. **One thing needs a decision first:** what a load reads when it runs ahead of the store of its cell. The form cases
   and the open wrong-value fault answer it in two ways, and a fingerprint has to pick one.

**An overhaul has been relayed since this task was given** (`plans/solver.md` at `399c18741`: not confirmed there).
Three of its points touch this plan: a schedule's keys keep their format and the hex of a site is the fingerprint of
what the site computes; a collision is "low risk", with a way to see one; goldens are restamped in full. "If the
overhaul is confirmed", at the end, says how this plan reads then.

# Part 1: where identity is used

Today's identity is a digest of the written-out normal form, with each buffer under a role in place of its name. It
gives two things: the **key**, and the **order of the roles**, which says which buffer of one kernel is which of
another (`canonicalize_identity` in `identity.rs`, `Identity` in `ir/stmt/glue.py`). **A fingerprint has to give
both.** [code]

What a use needs:

- **E**: equal computations have equal keys, however written.
- **D**: different computations have different keys. A miss here is the worse mistake.
- **S**: the same in every process and on every machine.
- **N**: computed without running the kernel's work, so cheap at any size.
- **R**: a person reads it.

[code] for the use, [mine] for the need:

| Use | Where | From what | Needs |
| --- | --- | --- | --- |
| Join of measured rows | `SearchDB.best_per_op_time`, `measured`; `policy/greedy.py` | body, buffer types and shapes, against `perf.kernel` | **E** D S |
| Price of a kernel-set decision | `SearchDB.priced_arms`: parent, arm, child in `routing` | parent's and pieces' identities | **E** D S |
| Import of a golden | `golden/evidence.py`; `GoldenFile.identities` | the stored Loop IR, computed at import | **E** D S |
| One stored kernel for one identity | `record_kernel` (`INSERT OR IGNORE`), `add_kernel` | the same | D S |
| Tune DB: primary key, `VERSION` = 60 | `search/db/__init__.py`, `test_db.py` | the same | D S |
| Restamp and check of goldens | `golden/restamp.py`, `golden/realize.py` | stored body against the fresh one | **E** D S |
| Recording a bench | `bench_record.py`, `inventory.py` | the compiled kernel | D S |
| Dataset, export, ranking | `db/export.py`, `dataset/`, `ranking.py` | the DB's key | D S |
| A kernel's name, `k_` and 12 hex digits | `wire.kernel_name` | the same key | D S N **R** |
| Name of a subroutine, so of a cut (`PLACE@…`) | `normalize/subroutines.rs`, `Seam` in `_subroutine.py` | the subroutine's own form | D S N R |
| Names of buffers a cut or a state makes | `seam_token`, `_fromloop.py` | parent's identity and the cut's key | D S N |
| Kernel cache in a compile | `pipeline/kernel_cache.py` | identity, knobs, pins; roles rename the buffers | D N, and the roles |
| Pools, replay of a decision, memos | `040_schedule.py`, `pipeline.py`, `fork.py`, `greedy.py` | mostly the *clustered* identity, where `a + b * c` and `a - b * c` are alike | D N |
| Keys of a graph | `Graph.structural_key` | the ops' identities | D N |
| Inside normalization | `identity_as_it_stands`, `block.rs` | part of a form being made | D N |
| Plan cache in serving | `backend/pack.py` | the number `VERSION` alone | nothing |
| Runtime, assembled kernels | `ir/cuda/ir.py` | the rendered source | nothing |
| Tests of one form | `test_one_table_one_form`, `test_enumerate`, `cases/` and `identity/`, the gate on goldens | two spellings, one key | **E** |

**Reading.** Only the first three rows and the restamp need **E** beyond "the same body". Those are where a
fingerprint pays. Everything else needs a key that is exact and cheap. So there should be two keys, never one put to
both uses [mine]:

- **the key of a body**: an exact hash of its text, with roles for names. It is what the row, the name and the caches
  use;
- **the fingerprint of a computation**: what finds a body of the same computation.

**What the hash of the form has cost.** The line `VERSION = …` changed in 42 commits from 2026-11-19 to 2026-12-24,
and each empties every tune DB. Most of those commits changed the normal form. [code, from git] A fingerprint does not
move with the form. That is the strongest reason for it.

# Part 2: schedules

## What a schedule names today

Read off the 1,420 rows and 586 kernel-set decisions of the RTX 5090 golden. The count is [scratch], the meaning is
[code]:

| Key | How often | What it says | A fact of |
| --- | ---: | --- | --- |
| `WORK`, `RASTER` | 1,118 each, all bare | sizes along the free axes, in the order the body has them | the body: which axis is meant is its place |
| `TILE` | 764 bare, 82 with a route | sizes along a contraction's axes | bare: nearly the computation, as the kernel has one such site. The route: the body |
| `REDUCE` | 861 bare, 129 with a route | how a reduction is split | the same |
| `STAGE` | 572 bare, 84 with a route | which operands are copied near | the same |
| `…@map.1/twist.1/inner` | in the rows above | a path through the kernel's operand tree | the body: another nesting is another path |
| `PLACE@<hex>` | 509, and 3 joined | which subroutine is cut out | the body: the hex is a digest of one form of the value |
| `PLACE@store.<n>` | 107 | which output is cut out | the computation, if the order of outputs is one of roles |
| `LAYOUT@<name>` | 18 | which constant is stored turned | the body: the name of a buffer |
| `REDUCE` across workgroups | about 69 | a sum split into two kernels | as `REDUCE` |
| `bindings` of a row | every row with a named size | the sizes measured at, by the size's name | the body: the name of a size |

So sizes are nearly facts of the computation. Which part of the kernel they apply to is a fact of the body.

**A danger to keep in view.** Today one key means one body, so `INSERT OR IGNORE` drops nothing. If two bodies get one
key and nothing else changes, the second body is dropped without a word and its rows are read against the first. The
schedule may then not fit, or fit and be slow. [code for the statement, mine for the consequence]

## Way A: the schedule travels with its body (recommended)

A row belongs to a body. A computation may have several bodies. The compile takes the fastest row of any of them, and
if that row's body is not its own, it compiles that body.

**How a compile finds its rows:**

1. The exact key of its own body. If the DB has it, all is as today, and no fingerprint is taken.
2. If not, the stored kernels with the same buffers by type, shape and loaded or stored. Nearly always none or one.
3. The fingerprint of each of those and of its own body. No match: no evidence, as today.
4. A match: check it (below), rename the stored body's buffers and named sizes by role, and put it in place of the
   kernel. Its rows, cuts and routes then apply as they are spelled.

**What has to be true for this to be safe.** Today a wrong match costs a bad schedule for the right kernel. Here a
wrong match would compile **another kernel, and give wrong values.** So a match needs a check [mine]:

- types and shapes of all buffers agree, role by role, and each stored cell the fingerprint left out is reported;
- both bodies give one fingerprint again with other random numbers and **other stored cells**. This check needs no
  form;
- a store that the theory leaves out (at a loaded index, or one cell stored by several trips) has to be equal as text;
- if any of this is not told, the body is not taken. The evidence is lost and the compile says so. That is today's
  cost.

**Two DBs with two bodies.** Nothing to settle. Both bodies are stored, each with its rows, and the fastest row wins.
The same holds for a golden and a tune DB.

**A kernel-set decision** says "this parent, cut here, gives these pieces". All of it is spelled in the parent's body.
With that body in place the cut is found, and the pieces are what they were when measured.

**A stored body has to be taken as it stands. Today it cannot be.** Every Loop IR body is brought to the normal form
when it is constructed, a body read from a golden or the DB too (`LoopOp._formed`). [code] So after a change of the
form a stored body is rewritten as it is read. Its cuts are then named by hexes that are gone, and its routes may lead
elsewhere. Way A needs one way to construct a kernel from its stored text with no rewriting. That touches the rule
"the canonical form every Loop IR body takes at construction", so it is a question for the owner (question 2). Without
it, way A holds only for as long as the form does not change.

**What it needs:** a kernel read as it is stored; `perf` and `routing` keyed by body; a table from fingerprint to
bodies; the lookup above in `SearchDB`, where the rule for the join lives; the renaming of `KernelCache` as a
function; and named sizes renamed the same way.

**What it costs:**

- **Old bodies live on.** If the compiler learns to write a better body, a kernel with rows keeps the old one until a
  tune measures the new. That is right by the evidence, but it hides the improvement. The restamp has to offer the new
  body as a proposal.
- The prior reads features off the body. One computation with two bodies has two sets of features. Pools hold one body
  each, so a fit is not hurt, but two pools may be of one computation.
- A later pass meets stored bodies it did not write. It does so today in every golden replay.

**Where it breaks:** a body stored by an old compiler that the passes of today cannot lower. The row then does not
realize, and it is dropped, as `emmy golden realize --drop` does now.

## Way B: one identity, and one form after all

The fingerprint is the key, and the normal form still gives one body for it.

- **Needs:** all that the normal form promises today.
- **Gains:** the key no longer moves when the form does, and names and ties cannot move it.
- **Costs:** every rule for uniqueness stays, which is what the owner wants to be rid of.
- **Breaks:** where two forms are left, which happens. Today they are two keys and the evidence is missed. Here they
  are one key and the rows of one are put on the other in silence. **So it is worse than today on its own.** It is
  safe only with the body beside the row, which is way A.

## Way C: a schedule names the computation

Each key is said in terms no body can change: a value by its fingerprint, an axis by the coordinate of the output or
of the buffer it walks, a buffer by its role.

- **Needs:** a new spelling for every key, with parsers, pins, the priors' columns and all goldens converted.
- **Gains:** a row fits every body, and nothing is replaced in a compile.
- **Breaks in three places** [mine]:
  - A site has to exist in the body. Two rules for names agree on a third of the kernels [plan], so for the rest a cut
    named by its value finds no subroutine to cut.
  - An axis that is a digit of another, or a loop no index ties, has no name of its own.
  - **A time is a fact of a body.** One comparison spelled `a + 16 < b + 17` in place of `a < b + 1` ran 2.5 times
    slower in a past measurement. Two bodies with one schedule are not one measurement.
- One part is worth taking alone: `LAYOUT` by role in place of a name. It is a small change and closes a real gap.

## Way D: the fingerprint only as a question about two bodies

Seen while measuring. Since types and shapes leave one or two candidates, nobody needs a *key* for a computation. One
needs an answer to "are these two one?". Way A with step 3 asked for a pair is exactly this. It drops three things:
the stored column, its version, and the search for the least fingerprint over tied buffers, since for a pair it is
enough to find *one* pairing of the buffers under which the two agree.

I recommend it as **the first form of way A**. If later something needs a key (a list of all bodies of a computation),
it is added then, as a cached column.

## What each way means for the two invariants

[code] for the rules, [mine] for the reading:

| | Kernel Facts Are Computed, Never Stored | The golden format |
| --- | --- | --- |
| A, with D first | Holds. A fingerprint is computed from the stored Loop IR. If the DB ever keeps one, that is a cached value under a version | **No field changes.** A stored kernel is its Loop IR and rows point at it by position, so a schedule already travels with its body. `add_kernel` keys by body. The pinned lists stay |
| B | Holds | No field changes |
| C | Holds only if a site's fingerprint counts as an input, being part of a decision. If the way of computing it changes, every row has to be converted, so in effect it is a stored computed value | Every row and decision is rewritten |

"Evidence joins on the kernel's exact identity and the context, nothing else" changes to: *on the same computation and
the context, and a row is applied to the body it was measured on.* The rule in `AGENTS.md` has to be reworded.

## Recommendation, and what would change my mind

**Way A, with D as its first form, and `LAYOUT` by role.** It needs no form to be unique, it changes no golden, and it
is the only one that stays right when two bodies are left.

I would change my mind if:

- the count of step 2 shows that bodies hardly ever differ for one computation. Then today's key is enough, and the
  work is better spent elsewhere;
- the check refuses more than a few of the matches that are right;
- compiling stored bodies loses speed often. Then C is needed for the sites that matter.

# Part 3: cost

## What was measured

An interpreter in Rust runs the kernel. A value is 4 words modulo `2^61 - 1`, with an exact literal beside it. A
product is scrambled and scrambled back, and a maximum keeps its operands in a table. This is as the note of the
proofs session says. One thread, on a laptop. "Today" is the normal form and its identity, with nothing remembered.
[scratch]

**Every stored cell**, at sizes that finish:

| Kernel | Today | One run | With the runs for the names |
| --- | ---: | ---: | ---: |
| matrix product, 256 x 256 x 256 | 0.005 s | 18.5 s | 57 s, 3 runs |
| row norm, 512 rows of 4,096 | 0.007 s | 4.2 s | 1 run |
| softmax, 512 x 512 | 0.010 s | 0.22 s | 1 run |
| attention scores, 4 heads, 128 x 128, width 32 | 0.007 s | 2.0 s | 6.1 s, 3 runs |
| recurrence, 512 steps over 64 x 64 | 0.004 s | 4.0 s | 14.6 s, 4 runs |

At 4,096 x 4,096 x 4,096 the matrix product would take about 21 hours a run. That is 1.1 microseconds a trip,
multiplied up and not run.

**A few stored cells**: first, last and one in between along each dimension. All loops at their full size:

| Kernel | Today | One run | With the runs for the names |
| --- | ---: | ---: | ---: |
| matrix product, 4,096 x 4,096 x 4,096 | 0.011 s | 0.05 s | 0.24 s, 7 runs |
| row norm, 4,096 x 4,096 | 0.007 s | 0.009 s | 0.025 s, 2 runs |
| softmax, 4,096 x 4,096 | 0.018 s | 0.6 s | 1.2 s, 2 runs |
| causal attention, 32 heads, 4,096 x 4,096, width 128 | 0.064 s | 8.8 s | 61 s, 7 runs |
| recurrence, 512 steps over 64 x 64 | 0.010 s | 2.1 s | 4.3 s, 2 runs |

**What dominates:**

- **the trips of the reductions**, which all have to be taken;
- **a product**: three inversions modulo a prime, 230 to 330 ns a statement;
- **the names**: a run for each buffer that types and shapes do not tell apart;
- **a maximum**: its set was copied at every trip in my program. Only the finished one needs an entry.

A recurrence gains little from picked cells: its last step needs every step before it.

**On the kernels stored in the RTX 5090 golden**, a few cells each, stopped at 2 million statements a run [scratch]:

- Of 883 reached in 50 s on 8 threads, 494 finished, 372 were stopped, and 17 have a reduction my program does not
  take.
- The finished ones: median 0.036 s with all runs, 90% within 0.30 s, the longest 1.1 s. Median 2 runs, at most 23.
- Of 56 of the stopped ones, drawn at random, 24 were reached in 75 s: 9 finished, 15 passed 60 million statements,
  which is about 15 s a run. So **about a quarter of the golden's kernels would take more than 15 s a run.** That is
  an estimate from a small sample. They are the kernels of whole layers, where one stored cell needs most of the
  layer.
- Today's form is not free either. On up to 710 of these kernels: median 0.046 s, 90% within 0.37 s, the longest 36 s.

A compiled version that inverts many numbers at once could be 10 to 20 times faster [mine]. It would not make a whole
layer cheap.

**Why the cost is bearable all the same.** Grouped by the types and shapes of their buffers, and by which are stored,
the golden's 1,642 kernels fall into 1,611 groups: 1,582 kernels are alone, and no group has more than 3. On the H100
it is 1,431 kernels in 1,395 groups, with 1,361 alone. [scratch] So a compile takes a fingerprint only for a kernel
whose body is not stored and that has a candidate. This counts stored kernels against each other. Step 2 has to count
compiled kernels against stored ones.

## Smaller sizes

**Settled by the proofs session on the same day: do not make a loop smaller.** On its branch, not yet on `main`:

- `no_shrink`: no replacement of the numbers in a kernel serves every kernel. A loop of `n + 1` is a loop of `n` and
  one trip more, and a loop of `a * b` is `a` by `b`. A replacement that keeps both changes nothing. So with smaller
  numbers one computation can get two fingerprints: `0..4096` in one body is 16 by 256 in another. [proof]
- `no_bound`: where a sum counts, no size can be computed that is large enough. [proof]

So the thresholds, divisors, window reaches and look-backs asked for in the task are not a list of numbers to stay
above. They are numbers that may not move at all, and neither may the sizes.

**The claim I put in its place.**

> Take a kernel in which every stored cell is stored once. Leave every number as it is, and take the fingerprint over
> *some* of the stored cells, picked by the shapes of the outputs alone. Then two bodies of one computation still have
> one fingerprint.

*Argument.* The fingerprint is a sum over stored cells, and a cell that is left out adds zero. Equal computations
store equal values in every cell, so also in the picked ones. The pick reads no body, so it is one pick for both.
`same_fingerprint` allows it as it stands, since `place` may give zero. [proof for the last sentence, mine for the
rest]

*The other way fails.* Two different kernels can agree in every picked cell. **Counterexample:** `O[i] = X[min(i,
4000)]` and `O[i] = X[i]` over 4,096 rows. If no row from 4,001 on is picked, they are one. With the last row picked
they are two. But `O[i] = i < 7 ? X[i] : Y[i]` and the same with `i < 8` differ in row 7 alone, and the first, the
last and one in between miss it.

*How to pick then.* First and last along each dimension, plus cells at the numbers written in *both* bodies. For one
kernel alone that would break the claim, since the numbers are facts of a body. For a **pair** it is allowed: the
union of both bodies' numbers is one pick for both. That is one more reason to begin with way D. [mine]

*Seen in the golden:* 918 kernels gave 911 fingerprints. Two groups were the same kernel with another name for a size.
Three groups were false: a cache write into 262,144 rows at a position given at run time, where no picked cell was
ever stored. [scratch] So such a store has to be compared by its trips and its text, and a store with no picked cell
has to be an error, never an answer.

**Another saving, tried and not recommended.** A model may give any value to a load, so also zero to most of them.
Equal kernels then stay equal. It made the same golden kernels 4 times faster and split no form case that was whole
before. But it made one fingerprint of 5 more groups of different kernels, among them the keys' and the values' cache
write. [scratch]

## A size that is a name

The rule in force: a form is right at every size from 1. A fingerprint at one size says "the same at this size".

- **Which sizes:** none can be derived that is always enough. `X[N - 1]` and `X[min(N, M) - 1]` agree up to `M`, and
  `enough_sizes` needs both kernels' numbers to be lines from some size on. [proof]
- **What to run** [mine]: size 1; two sizes past every number written in either body, one apart, so that a remainder
  shows; and the sizes the row was measured at.
- **What is given up:** two kernels that differ only at a size not run are taken for one. **Counterexample:** sizes 1,
  100 and 101 do not tell `X[min(i, N - 1)]` from the same with `N == 50 ? 0 : N - 1`. No lowering writes that. A
  clamp at a number is written in the kernel, so the sizes past it are run.
- **The name itself.** Today `seq_len` and `num_tokens` give two identities for one kernel, and `bindings` name the
  size. Way A has to rename sizes as it renames buffers.

## Where in the pipeline, and how often

- Today the identity is asked again and again: at every fork, name, cache lookup and evidence lookup. It is remembered
  by the body as written, in `NORMAL_FORMS` and `identities()`, for one process each. [code] How often one compile
  asks was not counted: this worktree has no built extension, and `make setup` was ruled out.
- With two keys those questions go to the body's exact key, which is a digest of text and cheaper than today's.
- A fingerprint is asked at two places alone: a kernel whose body has no row and has a candidate, and a restamp. A
  memo by the body as written is enough in one process. [mine]
- An import takes none. It stores bodies.
- With several worker processes, the parent should ask before it forks, or each worker pays again. [mine]

# Part 4: what goes

## Another body, and a longer body

This difference decides what can go.

- "**The reader may give another body**" is what a fingerprint buys. Two spellings may end in two bodies. Evidence is
  still found. Nothing has to be ordered, turned or broken a tie on for the sake of agreement.
- "**The reader may give a longer body**" is not bought. A longer body has a loop not shared, an operation done twice,
  a value with no name. It compiles to a slower kernel or offers fewer cuts, and no identity mends that. When a kernel
  has never been measured, the reader's body is the only one there is.

So a step can go when all it does is choose among bodies that are equally good. A step that makes a body shorter
stays. But it may miss, and a miss is then no fault of identity.

## The steps

Lines are of code, without tests. Sizes are [code], the verdict is [mine], from each file's own account and the order
of the steps in `normalize/mod.rs`. I did not switch a step off and run the suite.

| Step | Lines | Verdict |
| --- | ---: | --- |
| `axes.rs`: loops walked forwards, from their first trip, in the order of storage | about 500 of 861 | **Unique only**, if a reader takes a loop as it comes. The order of storage has to be checked: `WORK` reads the order of the axes |
| `axes.rs`: loops of one trip dropped, folds that name their loop | about 360 | Stays |
| `digits.rs`: a nest as one loop | 824 | **Unique only** in the main. The Tile lift turns the one loop back into its nest (`loops_in_their_digits`). But joins that are found by it have to be found another way |
| `canonical.rs`: order of statements, operands, terms and conditions by rank | about 700 of 1,215 | **Unique only.** Any order that is allowed will do |
| `canonical.rs`: a sum in its affine form, literals, names that differ | about 500 | Stays. It removes work, and passes read it |
| `numbering/digest.rs`: roles of buffers and their ties | 278 | **Goes to the fingerprint.** An exact key needs an order of the buffers too: that of first use |
| `identity.rs` | 180 | The key stays. The clustered identity needs a second set of operations, or an exact key of its own |
| `chains.rs` | 345 | Half: the order goes, what a loop further out can hold stays |
| `cells.rs`, `arguments.rs` | 335 | Mostly **unique only**: which parameters a subroutine has, and in what order |
| `mod.rs`: six restarts and three fixed points | about 150 of 460 | The **demand** to settle goes. Steps that feed each other still run more than once |
| `siblings.rs`, `cover.rs`, `solver/` | 1,363 + 260 + 1,937 | Stays, or the straight line replaces it: a shared loop is work saved. That *every* spelling finds it goes |
| `sums.rs`, `copies.rs`, `roll.rs`, `skeleton.rs`, `seeds.rs` | 2,585 | Stays: an unrolled loop has to be rolled for its size and its schedule |
| `repeated.rs`, `outline.rs`, `subroutines.rs`, `calls.rs`, `names.rs` | about 4,030 | Stays: names are the cuts that are offered |
| `place.rs`, `congruent.rs`, `definitions.rs`, `fold.rs`, `simplify.rs`, `selects.rs` | 2,616 | Stays: each removes work |
| `guards.rs`, `ranges.rs`, `regions.rs` | 685 | Stays: fewer trips |
| `stores.rs`, `levels.rs`, `states.rs` | 1,444 | Stays: readers of the meaning |
| `numbering/`, the rest | about 3,630 | Stays while equal values are found by it |

**About 2,500 to 3,000 lines are there for uniqueness alone**, of about 22,000 in the three folders. That is an
estimate of one reader, not a count of a deletion.

**The larger gain is in what is not added.** A new spelling that gives a second form is no longer a fault to fix,
unless the form is longer. Of the 14 tests on the branch that fail for one form for one computation [plan], each would
be asked one question: is one of the two bodies worse?

**Tests** [mine]:

- `test_enumerate`, `test_one_table_one_form` and the respellers, about 2,300 lines with their helpers, now say "one
  form". They would say "**one fingerprint**, and both bodies keep their values". The spellings are the best test a
  fingerprint can have, so they stay with a new question.
- The form cases stay where the decision is about a good body. A case that holds only an order goes.
- `test_normal_form_is_final` keeps two questions: does it settle, and is it the same under every hash seed. A body
  that changes from run to run would lose its exact key.

## The three counts of the straight line, read again

The three counts of `plans/straight-line.md`, "The counts read". The numbers are [plan], the reading [mine]:

| Stage | Agreement | Would the rest still matter? |
| --- | --- | --- |
| Nests of the stores | 1,980 of 2,060 | No, for evidence. The 20 that a region cut are out already |
| Names | 779 of 2,000, then a third | **Not for evidence, under way A.** A stored body carries its own names, and its cuts apply. It matters for a kernel that was *never measured*: the cuts offered are others, and their speed is not known. So the question changes from "do they agree" to "is the new set as good", and a bench answers that. Under way B or C it matters in full |
| Shared loops | 1,760 of 2,060, then 1,948 | **Yes.** In those kernels a loop is no longer shared. That is a longer body, and fusion is maximal |

## What does not get simpler

- **The wrong value of a loop that loads a fixed cell of a buffer it stores.** It is a fault of order. No identity
  mends it. A fingerprint can *show* it: run as written, the two orders of that kernel gave two fingerprints, where
  today's form gives them one identity. [scratch] It is a good judge in the answer tests, which cannot see this fault
  today.
- **Fusion** has to be maximal, whatever names a kernel.
- **The cut** still needs values with names.
- **The passes that read the text of a form.** There are 80 such places [plan]. They match one spelling, and miss when
  the form is another. With fewer promises about the form they miss *more*. So those places have to read descriptions
  *before* a step is taken out.
- **The decision procedure**, and the evenness of steps in a roll.
- **Outside the theory:** stores at a loaded index, about 3 in 100 kernels. They are compared as text.

# Part 5: the way there

Each step is one commit or one pull request with the tree green. Nothing is re-keyed before step 5.

**0. Decide what a load reads** (question 1 below). Verify: one sentence in the IR `ARCHITECTURE.md`, and a runner in
the answer tests that gives a load what the kernel stored.

**1. The fingerprint, as a test.** A module of the `emmy-ir` crate that no compile calls. Verify:

- every form case with several spellings gives one fingerprint;
- the hexagon and the two triangles give two, and the hexagon under other names gives one;
- it is the same in two processes and under two hash seeds;
- a store at a loaded index, and a store with no picked cell, are refused by name.

**2. The count.** Both identities on the form cases, the goldens' stored kernels, and a fresh lowering of their
programs. For each pair with one signature of types and shapes, in one of four boxes: both say one, both say two, and
the two ways to disagree. Also the number of kernels a compile would take a fingerprint for, and the time.

What my scratch program says so far [scratch]:

| Set | Compared | Result |
| --- | ---: | --- |
| Form cases with several bodies | 302 | 275 agree. 14 have one fingerprint and several identities today. 9 have several fingerprints and one identity, 4 have several of both |
| `identity/`, bodies that should be one | 50 groups | none split |
| `identity/`, kernels that should be two | the same | 5 pairs not told apart, all things my program leaves out: a window, a loop that seeds, the order of two folds |
| Golden kernels, stored and written out | 309 | all equal |
| Golden kernels, buffers renamed | 222, and 370 for today's identity | none moved, in either |
| Hexagon, renamed, and two triangles | 3 | the two hexagons one, the triangles another, in 2 to 4 ms each. Today's identity did the same in this run, though `plans/solver.md` has a hexagon where it does not |

Of the 13 cases with several fingerprints, 6 run a load ahead of its store, which is question 1. I put the other 7
down to my program: a stated type on a copy or on an integer difference, quotients of two whole numbers (3), a sum
that names an outer loop, and the start of a maximum of one trip. I did not mend and run them again.

*It must show:*

- no form case with several fingerprints, but for decided outliers;
- **no pair of kernels with one fingerprint that is known to be two.** One such pair stops the work until it is
  explained;
- how many golden kernels a compile misses by exact key and finds by fingerprint. This is the whole gain. If it is
  nearly zero, stop after step 3: the fingerprint is then a very good test and no more.

**3. The fingerprint as a judge.** The tests of one form ask it, and the answer tests as well. This is of use whatever
comes after.

**4. Rows belong to bodies.** Two bodies of one computation may stand beside each other in the DB. The key is still
today's, so nothing moves. `LAYOUT` goes by role. Verify: `test_db.py`, and an import of two files with two bodies.

**5. The switch.** A stored kernel is read as it stands. The exact key of the body for rows, names and caches; the
lookup of way A behind it. Re-keyed: the tune DB, once, by its `VERSION`; kernel names; the pinned identities of
`test_db.py`; `LAYOUT` keys in the goldens. **Re-measured: nothing**, if the goldens were restamped on the same form
just before: a golden stores no identity, and its rows stay with their bodies. Verify: every golden row that realizes
before realizes after, and a compile of each serving program picks rows no slower than before.

**6. The restamp asks another question.** Not "is the stored body the fresh one", but "is it the same computation, and
does the row realize". A fresh body that differs is offered beside the old one, to be measured.

**7. Take out what is for uniqueness alone**, one step at a time: first the reader that matches its text, then the
step. For each: the answer tests, no kernel with more loops or more operations on a fresh lowering, and the lowering
time. By way A no row is lost. From here a change of the form need not empty the tune DB: its bodies are taken as they
stand, their exact keys do not move, and a new body finds them by fingerprint. So `VERSION` changes only with the
tables or the exact key.

**What would stop it:**

- a wrong value from a body that was adopted;
- different kernels with one fingerprint, of a kind that picked cells keep missing;
- fingerprints needed so often that a compile grows by more than a few seconds;
- step 2 finding hardly any evidence that is lost today.

## If the overhaul is confirmed

- **Way A still holds, and matters more.** A new normal form writes other bodies for most kernels. With way A the rows
  of today's goldens are found and used, without a full restamp and new measurements. "Full restamp, refit and
  rebuild" is the price of *not* having it. [mine]
- **The hex of a site as a fingerprint of its value** is a piece of way C. It lets a cut survive a new spelling of the
  value. It does not make a route, an axis or a time carry over. And it has a cost: every kernel with cuts to offer
  needs a fingerprint of every value, on every compile, for the large kernels too. A stored body that travels has no
  need of it. If it is wanted, take the hex from the exact text, and use a fingerprint only when a hex is not found.
  [mine]
- **A collision as "low risk"** is right for the random numbers: below one in `2^60` [proof side, argued]. It is not
  right for cells left out. Those misses are not chance but blind spots, and there were three in 918 kernels.
- **Steps 1 to 3 should come before anything is deleted.** The fingerprint is the judge that the new form computes
  what the old one did.

# Questions for the owner

1. **What does a load read when it runs ahead of the store of its cell?** The form case
   `reader_given_ahead_of_its_store` says: what the kernel stores there, whatever the order of the text. The open
   wrong-value fault says: what was there before. A rule that fits both, as I read them: *between two nests the order
   of the text says nothing; between two trips of one loop it does.* A fingerprint cannot be built without an answer.
2. **May a compile replace the body it built by a stored one, taken as it stands?** Way A rests on it. Two things
   follow. A stored body is then Loop IR that is not in today's normal form. And a wrong match is a wrong value, so I
   ask for the check: is a second run with other numbers and other cells enough?
3. **Is a limit on the time allowed?** About a quarter of the kernels take more than 15 s a run. At the limit the
   answer would be "not told", evidence not found, and said aloud. It decides no form, but it decides a pick.
4. **Is the name of a size part of a kernel?** `seq_len` and `num_tokens` are two today. I would say no.
5. **What should `k_…` name, the body or the computation?** I would say the body: it is cheap, and it is what one
   looks up.
6. **Is an old, measured body preferred to a new, unmeasured one?** The evidence rule says yes.

# Limits of what is here

- The scratch program is an interpreter written in a day. It leaves out windows, one kind of reduction, and some
  types.
- It runs a kernel in the order of its text, and picks cells by running the outer loops. Going back from a picked
  cell, as the proofs session advises, was not tried.
- Not measured: how often a compile asks for an identity, how often a compiled body misses a stored one, and what
  adopting a body does to a compile. Step 2 is for the first two.
- The kernels of the form cases were run at two sizes, 5 and 9, for each name.
