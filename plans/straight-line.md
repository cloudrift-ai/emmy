# The normal form as a straight line

A plan for replacing the rounds of the normalizer by one pass of readers. Written by the proofs session for the owner
and the solver session, 2026-12-27, and corrected the same day by the solver session's reading of it against the code.
**Confirmed by the owner in the solver session, 2026-12-27:** "Start the straight line. Confirm the proofs' list; build
its first step beside today's code and count agreement". So the list under "For the owner" stands as decided, and
step 1 is built: `normalize/stores.rs`. Its count is in `plans/solver.md`, "The first count of the straight line".
Steps 2 and 3 are built too, at his word the same day (`normalize/names.rs`, `normalize/levels.rs`), with their
counts in `plans/solver.md`, "The second and third counts of the straight line". Step 4 is done at his word too:
the plan is kept and changed, under "The counts read" below.

## Why

The normal form is computed today by rewriting a body until nothing changes. `normalize_uncached` has six places that
start the round again, each through the kernel written out: the parts of a sum, the nests as one loop, a chain among the
statements, the roll after the rule, the copies after the rule, and the cut by region. Under it are two more fixed
points, the operations of a body and the placement of its values.

A step in such a round reads what the step before it wrote. So a step can undo another, a round can fail to settle, and
two spellings can settle in two places. The solver session, 2026-12-27: both faults it fixed that day "were faults of
the rounds", and "a straight line that reads the meaning would remove this class, and I would take it over another
patch."

The proofs say why a straight line is possible. The form is read off what a kernel stores, and never off how it was
written. A reader guesses a description, checks that it says exactly the given thing, and takes the first guess that
does. Two spellings then get one form, because no reader can see the difference. A reader that misses leaves a longer
form and never a second one. In Lean this is a pipeline of readers that each run once, and on one decoder layer it gives
one loop over tokens, 94 operations from 45,570 operands written out, the same text for two spellings.

## The one change of design

**Normalization stops rewriting a body. It reads the meaning once, builds a description, and writes the body once.**

- **The meaning** is what `plans/polyhedra.md` calls a read or write as a set and a sum: for each store, the trips it
  runs over, the cell it stores, and its value as a term over loads, each load with its own cell. A stored cell that is
  loaded stands for its value. This is built once, from the kernel written out.
- **A description** is what the readers return: nests, names, shared loops. Loads of a name exist only here.
- **The body** is written from the last description, once. Nothing reads a body between the first step and the last.

Every branch of a reader is then a question about the meaning, put to the decision. That is the invariant that replaces
a rule for each shape, and it can be tested: no reader takes a body or a text.

## The line

Each stage runs once. The column "asks" is what goes to the decision. "Lean" says where the stage is proved or shown.

| # | Stage | What it does | Asks | Lean |
| --- | --- | --- | --- | --- |
| 0 | Written out | Every call expanded, every term in its one form by the laws | nothing | the main proof |
| 1 | Meaning | Each store and load as a set of trips and a cell; quotients and remainders made linear | nothing | #1763, stage 2 |
| 2 | Nests of the stores | Cells of one buffer that hold the same kind of value are one candidate. Its loops are the coordinates of the buffer, and its ranges are read level by level | does a row have a gap; a part outside, two parts that meet, something missing | #1763 |
| 3 | Loops of a sum | Read off the cells its operands load, one coordinate at a time. Loads that repeat are a multiple | do two trips load the same cells | #1763 |
| 4 | Names | Terms from the longest to the shortest. One that stands at two places is named, with every term of its kind. Coordinates by one rule | does a value repeat | #1764 |
| 5 | Clamps | An index or an end that is no sum is a clamp of sums, kept. No loop is cut | is this clamp these values | #1764 |
| 6 | Shared loops | Levels, the least the loads allow. The same loop on one level is one loop, outermost first. The next depth's levels order a trip | is a cell loaded ahead of its store | #1761, #1767 |
| 7 | Order and names | Statements by level, then by the form's order; names in sequence | nothing | not proved |

What each stage needs from the one before is a description, not a body. No stage feeds an earlier one.

**Changed by the counts, 2026-12-27:** the loops of a nest in stages 2 and 6 are not its buffer's coordinates in
their order, but the axes of the kernel in one order. See "The counts read".

**The kind of a value comes ahead of the nests.** The code has a feed that runs backwards: after the rule it takes the
form again where the kernel has fewer stores, because two parts of one buffer are one nest only where they store the
same kind of value at each cell, and not merely where their cells make up a box. The Lean readers already work so: the
cells are grouped by what they compute, and then read as a nest. So "kind" is read in stage 1, off the terms, and stage 4
names what stage 1 has already told apart. The three questions of stage 2 are asked of the cells of one kind.

**"The same kind" is a question about the trips, and not only the graph's equality.** The solver session's cases: a
choice with a middle branch, where two values are one only where `row == r`; an edge part of a padded read, where
`X[i < 2 ? 0 : i - 2]` is `X[i - 2]` on the part `i >= 2`; a state read at a cell no step wrote yet, which is the seed's
value there. So two terms are one kind where they are equal on the trips in question. The graph's equality is the
cheap answer when it says yes; when it says no, the indexes of the loads are compared under the facts of the trips, by
the decision, and a value that is no load by its operands, the same way down.

That relation is not transitive, so, as with sharing, a rule has to name one result, and the grouping must not depend
on the order the parts are given in. The Lean readers have a rule in one place already: a nest takes in the cells
beside it where its description is right there, and that is checked at the added cells.

The order in which descriptions take cells must use no count. "The most cells first" was the first proposal and is
withdrawn, on the solver session's two grounds: with a named size, which of two descriptions has more cells changes
with the size; and the form cases' own rule is "No size, cost or count decides a form". Proposed in its place, argued
and not yet tried: each description has the set of cells where it is right, which is read off the meaning. A
description is dropped where another is right on every cell it is right on. Where two that are left are both right on
a cell, the cell goes to the one whose set has the lesser least cell. Both are questions for the decision (is a set
empty; which of two least cells is the lesser), and neither moves with a size. On the first row of a causal sum it gives
the form wanted: the sum over `0..i+1` is right at row 0, where the lone operand is right nowhere else, so the lone
operand is dropped. Trying descriptions by their least cell alone would not: the lone operand comes first and keeps
row 0.

**The terms are a graph.** The kernel written out holds each equal value once, at sizes of 4,096 or a name. Stage 4 is
"a term with two readers in that graph", never a walk of a tree and never a list of trips. The Lean readers list trips
and are a judge at small sizes, not the reader.

## What the line replaces

| Today | Lines | In the line |
| --- | ---: | --- |
| `solver/`, the search for a box | 1,836 | Stages 2 to 4 search nothing. `exact.rs` stays as a judge in tests |
| `siblings.rs`, nests joined in pairs | 1,363 | Stage 6, with no pair and no order of joining |
| `cover.rs`, a cover and a count | 372 | The check of stage 2. The count is the cheap answer where cells can be listed |
| `regions.rs` and the part of `ranges.rs` that serves it | about 600 | Gone from the form by "Keep the clamp in the index". A cut is a pass a reader asks for |
| `repeated.rs`, `outline.rs`, `skeleton.rs`, the rule and its reading | 4,074 | Stage 4. How much goes is not known; the reading of a value stays |
| `sums.rs` and `copies.rs`, parts of a sum and copies | 1,107 | Stage 3 reads the whole sum off its loads, so there are no parts to join; copies are one kind in stage 4 |
| `digits.rs` and `axes.rs`, loops in digits, turned, from their first trip | 1,776 | Stage 1 and 2. A nest is read off the cells, so there is no direction to turn |
| The six restarts and `until_final` in `normalize_uncached` | | Gone |

The sizes are of files at `f3cd6235e` and are not measured cuts.

## What the line does not carry yet

The proved opset is small. The solver session listed what a kernel has that "a set of trips and a cell" does not hold.
Each needs a place in the meaning or a rule that it is carried through untouched, before the stage it meets is built.

- **A window on a loop.** A piece of a split is known by it, and a loop over a window is a loop of its own whatever the
  cells say.
- **What a loop was told:** a seed or none, an unroll, a step, the size expected of a named extent. **And types:** a
  typed load, a typed constant, a store that narrows.
- **A load under a test.** A select that guards a load stays a select, since the load may fall outside its buffer
  where the test fails. So each load has the set where it may be read, and a value is not a term over loads alone.
- **A test on a loaded value.** It is no set of points, and the decision says "not told".
- **A store under a test, at an index that is a loaded value.** Found by the first count: 125 stores in the kernels of
  the RTX 5090 and H100 goldens, in a cache's next keys and values, a scatter, a copy of moved pages. In every one
  the index is a loaded position or slot and the test is the bound on that same loaded value. So such a store has no
  set of cells the decision can hold, and it is carried through as it is. No store of the goldens stands under a test
  with a plain index, which is the case that could be read as a store at every trip of a choice between the new
  value and the cell as it was.
- **Order that is the meaning:** a store that reads the running total at every trip, a reduction that is no sum, a
  state kept in a buffer and stored once a step, two stores that may fill one cell. "A stored cell that is loaded stands
  for its value" needs each cell stored once, which a launched kernel and a kept value break.
- **Identity and the other readings.** A subroutine's name is a hash of what it computes with its parameters in
  canonical order, and a kernel's identity is read off the normal form written out. So the switch re-keys every kernel
  once, and stage 7 is not a detail. The readings other passes take (written out, steps written out, stored values in
  place, loops in their digits, reductions outlined) have to exist from the first switch: fusion's join, the cut and the
  Tile lift call them.

## Where the line has no proof

These are the real risks. Each is a question to answer before the stage it touches is built.

1. **Recurrences.** The proofs have none, and the guess that the naming stage finds one by itself was tried in Lean
   on nine kernels and is **refuted as built**. The longest term does hold the one before it, and that one is named. But
   a kind is read down to the inputs, so each step is a kind and a name of its own; the laws flatten a step that is a
   sum, so the state before is no term; and a state stored at `t + 1` runs over another loop than its readers.
   Three mends were tried in scratch, each giving the kernel's table back, none proved:
   - **A:** a value that a stored cell holds is loaded from that cell wherever else it stands. The stored buffer is
     then the name, so this replaces "an output whose value has a name is a copy of it".
   - **B:** the loop of a nest counts from 0.
   - **C:** the same as A for a part of a sum. It brings back the step of a running sum where the state is stored.
   With all three, three of the four state cases of the form tests come out as one loop of steps with the recorded
   recurrence. The ring does not: its state steps over `0..3` and its values over `0..4`, and no part of a loop is
   shared. A state that no buffer stores needs more: a chain of names put into one buffer with the seed as its first
   cell, which is the roll the code has. A literal factor in the step is mended by none of these. **So the roll stays a
   reader of its own in the line,** after the names, and the seed is a cell of the state's buffer.
2. **Chunks.** A chunk loop keeps a copy of its work for each chunk. Nothing above speaks of it.
3. **The seed of a state.** A cell read before any step wrote it. In the line it is the first member of a kind that is
   "something else", which stays apart. Whether that is the form wanted is open.
4. **A named size.** The Lean readers list trips. Here every question goes to the decision with the size as an unknown,
   and a description must be right at every size from 1. The guesses of stages 2 and 3 are then solved from the index
   maps and not read off a list. This is `plans/polyhedra.md` as it stands.
5. **The two fixed points under the rounds,** the operations of a body and the placement of its values. The line does
   not remove them at first. Placement is in the end stages 4 and 6: a value once, at the shallowest place. Whether the
   simplifier needs rounds is a question about the laws and not about loops.
6. **Readers after the form.** The walk reader, the Tile lift and the cut match the text of a form, so a change of
   form breaks them without a word. With a description they can read nests, names and levels and no text. This plan does
   not do that, but it is what makes it possible.

## The counts read, 2026-12-27: the plan is kept, and changed

The owner, in the solver session: "Do step 4, then stop: Read the counts and decide to keep, change or drop the
plan". The counts are in `plans/solver.md`, under the first, second and third counts. This is their reading.

| Stage | Read beside today's form | Agree on the goldens | What the difference is | Verdict |
| --- | --- | ---: | --- | --- |
| 2, nests of the stores | `stores.rs` | 1,980 of 2,060 | A loop today's form cuts by region (all 20 with fewer nests); a chain that is no recurrence yet (3); a store under a test at a loaded index (125 stores) | Holds |
| 4, names | `names.rs` | 779 of 2,000 | Decisions on the form cases; on the goldens 587 kernels where the reader is the limit | Not judged yet |
| 6, shared loops | `levels.rs` | 1,760 of 2,060 | In 218 kernels today's form shares a loop the line does not | Wrong as written |

**Kept:** the one change of design. Reading what a kernel stores gives one reading from every spelling in all 95
form cases with several, for each of the three readers, where today's form gives two in one case, and where the
branch has 14 failures of one form for one computation. Nothing in the counts speaks against reading once.

**Not dropped, because** no difference found is a kernel the line reads wrongly. Every one is a decision, a thing
the line does not carry yet, or a limit of a reader built in a day.

**Changed, in four places.**

1. **A store's loops are not the coordinates of its buffer in their order.** This is the one place where the plan
   was wrong. Today's form walks a buffer of 4 by 256 under loops of 256 then 4, or reads a coordinate of 2,048 as
   16 by 128, to put two stores in one loop. The line as written shares a loop only where the outer coordinates are
   the same, in 11% of the goldens' kernels less than today, and the repository's rule is that fusion is maximal.
   The proofs session confirms its reader does the same and that nothing in the proofs needs the buffer's order.
   Proposed there, tried nowhere: an axis is a class of buffer coordinates tied by the indexes; one order of the
   axes for the whole kernel, an axis outside another where every nest that has the second has the first, and else
   by the lesser coordinate of a buffer in the order of roles; every nest takes its loops in that order. Stages 2 and
   6 read so from here on. A coordinate cut in digits by another store's axis is not covered by it.
2. **Names are counted again before they are judged.** On the form cases, read one by one, the differences are
   decisions: a state (no roll yet); a value that serves several trips, which today's form computes in each trip and
   leaves to a cut; a value at one place, the owner's "Every box"; a value read twice in one term. On the goldens 587
   kernels have boxes that fit neither way, and in at least 261 of them a box of today's is a whole multiple of a
   box of the reader's: the reader tells a kind by its text, so values that differ by a number in an index are
   several names where today's form has one over one more parameter. The reader also drops the number and the
   common factor of a coordinate, and it read the goldens' stored forms where it should read a fresh lowering. So
   stage 4 has no verdict on real kernels.
3. **What is carried through as it stands is said:** a store under a test at a loaded index, a store a loop repeats
   at one cell (a launched state), a loop over a window.
4. **The cut by region goes out of today's normal form now, and does not wait for the line.** All 20 kernels where
   the reader has fewer nests are that cut, it is the owner's "Keep the clamp in the index", and the store reader
   reads those kernels whole. It is a change to the rounds as they are.

**One thing for the owner that the counts turned up.** "Every box" (a value at one place over a box is a
subroutine, decided earlier in `plans/solver.md`) and "All of the kind" (a kind is named when one member stands at
two places) name different values: 21 form spellings and 96 golden kernels where today's form names a value and the
line names nothing. Confirming this plan put "All of the kind" in its place. That is said here so that it is not
missed.

**What would drop the plan:** an order of the axes that brings the fusion back only by trying pairs, as the joins
of today do. Stage 6 would then be no simpler than what it replaces, and the line would be stage 2 alone.

**The Lean forms of the named cases,** from the proofs session's trials: the recorded form for
`padded_read_cut_where_its_test_turns`, `padded_row_beside_the_row_shifted` and
`read_in_a_window_that_always_takes_a_trip`; another form for `two_taps_of_a_window_as_one_sum`, `two_taps_summed`,
`two_taps_of_two_outputs`, `window_at_one_token` and the two cases with a recurrence. The readers there are stopped
at the owner's word, and the roll is being built there.

## Steps

Each step is committed alone, with the tree green where it was green before.

1. **Done.** The meaning and the nests of the stores, beside the rounds (`normalize/stores.rs`).
2. **Done.** Names, beside the rounds (`normalize/names.rs`).
3. **Done.** Levels, beside the rounds (`normalize/levels.rs`).
4. **Done.** The counts read: above.
5. **Done, and its bar not met:** 205 of the 218 come back and 17 that agreed are lost; the roles follow the loops
   in 4 form cases. The count is in `plans/solver.md`, "Step 5 of the straight line". As it was set:
   **The order of the axes,** tried in `levels.rs` and counted again. It passes where the 218 kernels come back or
   are explained one class at a time, none of the 1,760 that agree is lost, every spelling still gives one reading,
   and the roles of the buffers are shown not to read the loops, on the form cases with several spellings.
6. **Done:** the cut by region is out of today's normal form, with the join of a buffer stored in parts and the
   lift's reading of a part, which were built on it. It broke one test: a product read through a clamp takes no
   tensor-core tile. In `plans/solver.md`, "Step 6 of the straight line".
7. **Done:** names counted again, with a kind told with its numbers apart, a coordinate as the index of the loaded
   cell, a kind refused where its cells are no nest, on a fresh lowering of the RTX 5090 golden's programs. The two
   rules agree on a third of the kernels, and the rest is the rules and not the reader. In `plans/solver.md`,
   "Step 7 of the straight line".
8. **The roll as a reader,** by what the proofs session's trial finds.
9. **Read again.** Only then the writer and the switch, a restart at a time: shared loops by levels in place of the
   joins; names in place of the rule, its parameters and the copies; the sum read whole in place of its parts; the
   roll last. Every kernel is re-keyed once.
10. **Delete** the search, the pairs, the count's conditions, and `until_final` in `normalize_uncached`. Restamp the
    form cases once, each held to its stated decision.

Held at each step by: the crate's tests; the form, settle and answer tests against the count before; one form for one
computation; no wrong value in the answer tests; the time to lower programs 127 and 128; on the goldens, no kernel
where today's form shares a loop and the line does not; and the whole suite on the VM after steps 6 and 9.

## For the owner

Decided, and to be confirmed in the solver session before it acts on them:

- Sharing is by levels; a sum shares a loop like anything else.
- "Keep the clamp in the index."
- Naming is "All of the kind".
- "Named sizes can't be 0."

Picked by the proofs session under "Pick simplest decisions that lead to the most of the cleanup", open to overrule:

- A stored cell is read as its value.
- A named size: guess at large sizes, right at every size from 1, no least size in a form.

Picked by the proofs session on 2026-12-27, when the owner said of the open points: "Open questions seem unimportant.
Pick some decision." Each is the choice that adds no rule, and each is open to overrule:

1. **The order of a name's coordinates:** for each coordinate the innermost place it has in any load of the name,
   outermost first, as built in Lean. It settles the solver session's kernel with two digit orders along one loop
   (`O[a/2, a%2]` and `P[a%2, a/2]`).
2. **The cells 0, 2, 3, 5** are what the box reader returns: one nest with sides 2 and 3 and a plain sum for an index.
   The code joins them too, as one loop with a quotient in the index, so only the writing moves.
3. **No count of steps decides a form.** Where the decision has a limit and meets it, that is an error that is raised
   and counted, never a quiet "not told" that leaves another form. It follows the form cases' rule, "No size, cost or
   count decides a form". What limits the decision has today is to be checked first.
4. **The order in which descriptions take cells,** as tried and then built in Lean: a nest goes where another is
   right at all its cells; if several are, to the one that starts first; a cell alone never leaves its nest. No count.
   The first wording, which moved a single cell two were right on, left a gap on one kernel and is withdrawn.
5. **No guess runs a law backwards.** Reading a multiple as that many operands was tried: it joins the border of a
   window with no weights to its interior, and it turns `5 * X[0]` and `(i + 1) * X[i]` into loops of additions, which
   nobody would want. Withdrawn. That border stays a nest of its own.
6. **A value that a stored cell holds is loaded from that cell,** mends A and C above, with nests counted from 0
   (B). This replaces the earlier pick that an output is a copy of a name, since it is what lets a stored state be read
   as a recurrence, and it takes back, for a state that is stored, the loss of a running sum.
7. **Not reopened:** digits ahead of a clamp where one size fits both, and a clamp on both sides written
   `max(lo, min(s, hi))`.
8. **The line is built as far as its first count:** step 1, the meaning and the nests of the stores beside the rounds.
   Whether to go on is read off that count.
