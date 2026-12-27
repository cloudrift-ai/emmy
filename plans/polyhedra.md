# Reads and writes as polyhedra

The owner, 2026-12-27: **"Let's work with polyhedra. I think we can lift all expression to affine."** This replaces
the plan of boxes compared by their columns, written and reviewed the same day. `plans/solver.md` holds what was
built before and why. Nothing here is built.

## The idea

Every read and every write of a kernel is two things:

- **where it runs:** the trips of the loops around it, a set of whole-number points held by sums that are at least
  nought. A range that reads another loop and a guard are such sums too, so a triangle is no special case;
- **what it touches:** the cell, a whole-number sum of those loops for each entry of the index.

Every question the normal form asks of two of them is then one question: **does this set of points have a point?**
The decision answers it (`expr/presburger.rs`, the Omega test). No box is looked for.

## Lifting an index to a sum

An index that is no sum becomes one by naming what it computes, with what holds of the name:

| Written | Lifted |
| --- | --- |
| `h / 4` | a new unknown `q` with `0 <= h - 4 * q <= 3` |
| `h % 4` | `h - 4 * q`, of the same `q` |
| `maximum(t - 3, 2)` | a new unknown `m` with `m >= t - 3`, `m >= 2`, and `m` equal to one of them |
| `c < 3 ? c : 0` | a new unknown, equal to `c` where `c < 3` and to `0` where not |

The decision reads tests this way already, since `71010a52a`, with the quotients of one sum held each to the next and
a choice written twice one unknown. The plan uses that reading for indexes, and adds nothing to it.

What does not lift: a product of two coordinates, a quotient by a coordinate, and an index that is a loaded value.
No index of the test kernels or the goldens is spelled so, as far as was seen. A read or write with one of these is
answered "not told", which every caller already takes.

## The questions

| Who asks | The set that must have no point |
| --- | --- |
| What a loop repeats | Two different trips that touch the same cells. Built since `b16e4a2c7` |
| Sibling nests that share loops | A trip of the writer and a trip of the reader that touch one cell, where the writer's comes later in the loops to be shared |
| A nest that goes on from another | A trip of the reader whose cell no trip of the writer stores |
| Two values that read the same cells | A cell of the one that is no cell of the other, asked both ways |
| A loop written in parts | Two parts that overlap; then the count of the cover against the counts of the parts (below) |
| The rule for what is a subroutine | Below |

Three of these say "no trip of the other", which is a question inside a question. It is made one question by
solving first: where the writer's cell is a sum of its loops that can be solved for the loops, the trip that stores
a cell is one sum of the cell, and "no trip stores it" is "that trip is outside the writer's ranges". The solving is
of whole-number equations and is searched for nowhere. Where it cannot be solved, as for `S[i + j]` written under
two loops, the answer is "not told".

## Sibling loops as one loop: a cover and a count

The owner, 2026-12-27: "I think it is about finding the polyhedron that covers the ones we feed to it and checking
that sum of volumes is equal to the volume of the covering polyhedron." Worked out here, and sent to the Lean
session for feedback.

**The rule.** The parts are sets of whole-number points. Find a set that covers them all. If the parts do not
overlap and their point counts add up to the count of the cover, the parts are the cover, and the loops that walk
the cover are the one loop. No case of how two parts lie to each other is looked at.

`for i in 0..4: O[i] = X[i]` and `for i in 4..8: O[i] = X[i]`: the cover is `0..8`, 4 + 4 = 8, one loop. Two
triangles, `j in 0..i + 1` and `j in i + 1..4` under `i in 0..4`: the cover is 4 by 4, 10 + 6 = 16, one nest.

**What it needs beside the count,** as the Lean session's review left it. The count is sound and is the judge: it
never says yes wrongly, whatever the cover, where the cover is a set one nest walks and what is counted is points.

1. **Points are counted, not trips.** Two trips of one part that pass one point are one point. For stores this
   cannot happen once the point holds the cell written, since a kernel stores each cell once. For copies in a row it
   can.
2. **The parts must not overlap.** The count alone is fooled: `{0, 1}`, `{1, 2}` and `{4}` in the cover `0..5` count
   2 + 2 + 1 = 5 and leave 3 out. For the stores of a buffer that is stored once nothing has to be asked: two parts
   with a common point would store one cell twice. For copies in a row, and for a buffer stored more than once, each
   pair is asked.
3. **A point is the cell written together with what the value reads.** By the cell alone, `O[i] = X[i]` and
   `O[i + 4] = X[i]` cover `0..8` and count right, and they are not one loop of one value. As points `(i, i)` and
   `(i + 4, i)` the cover has two directions, 4 by 2, and the answer is two loops: the row and which part.
4. **The cover, by one rule where the parts have the same steps.** The directions are the steps the parts' own
   loops take, each as fine as the parts of one line stand apart, and the edges of the box that the starts of the
   lines form. The ranges come from the ends. The count judges. A loop continued where another ended is the case
   where every start lies along the parts' own loops, and a row that starts one further on each time, cells `(a, 0)`
   beside `(a + 1, 1)`, is the case where it does not: the second side is `(1, 1)`. The Lean session first gave the
   box around the trips for parts of one index and then refuted it with that example: the box is 5 by 2 for 8
   trips. The cover as built takes the starts of the lines and gets 4 by 2; the example is in its test.
   For parts with other steps there is no rule: a fixed list of candidates, each judged by the count, sound for
   each and complete for none. Not built.
5. **A count needs a formula.** A box: the product of its ranges. Ranges that are plain sums of outer loops and
   never cross: a sum over the outer loop. Numbers and no formula: go through the outer loop. A name and no formula:
   not told. The same question without a count, "the cover has no point outside every part", multiplies its cases
   by the parts, so it is asked by taking one part away at a time, and for few parts.

**All or nothing.** The rule answers for all the parts together. A loop of eight written out beside one stray store
fails as nine parts and loses the loop. Anything finer, the largest group that tiles, has no one answer: `0, 1, 2,
5, 8` has two largest rows. **The owner, 2026-12-27: "let's do all or nothing and see how it works".**

**Built, not committed, and how it works.** The join of the stores of one buffer no longer asks the solver. The
cover is read off what the stores pass (`normalize/cover.rs`): each part's corner and the steps of its loops, in
digits; the parts that stand on one line of those steps, with how far along it each starts; the steps made as fine
as the parts of a line stand apart; the box the lines themselves form; and the ranges from the least and the
greatest the parts reach. The count that was there judges it: the trips of the cover against the trips of the
stores. A set of stores that fails as a whole is not tried two at a time any more.

Measured against `ea5fba3f5` on the form, settle and answer tests:

| | |
| --- | --- |
| Joins asked | 62 |
| Cover read, and filled | 44 |
| Cover read, and not filled | 15 |
| Cover not told | 3, all one table: `a / 2` beside `a / 3`, quotients that are no digits of one split |
| Test kernels whose form changed, of 1,474 | 0 |
| Nodes failing | 80, the same |
| The crate's tests; three fusion test files | as before |

So on these tests the cover gives every answer the search gave, and all or nothing loses no join: where the search
said yes for two stores of a set it said yes for the set. The three tables the cover is not told say no under the
search too. What this does not show: the lowering and the goldens, where a loop written in parts beside a stray
store would be the case all or nothing loses. The whole suite has not run on it.


**What it does not answer.** That the parts tile a cover says they can be walked as one nest. It does not say the
order is free. The one nest walks the trips in another order than the parts did, against each other and against
whatever stood between them in the text: for interleaved parts it mixes them trip by trip. So the question "no load
ahead of its store" is asked of the one nest, in the order it will walk, and of every statement between the parts
that touches the same buffers. And a writer and its reader are not parts of one loop: no count applies. The cover
says one thing of them: the shared loop runs over the trips of both, and where one runs over fewer it needs a
guard.

**Proved since, by the Lean session** (drafts, stacked on #1752):

- #1754, the cover and the count for parts of one index: parts of which no two share a trip are together a box of
  trips exactly when they have as many trips as the box around them. The order of the parts changes nothing. Five
  boxes laid as a pinwheel are 3 by 3 together though no two of them are a box: the count finds it and joining two
  at a time does not. The stated limit is the row that starts one further on each time, where the cover has to take
  a direction that is no loop of the parts.
- For that limit its first guess, the parts' own loops and the box of their corners, was refuted by two examples:
  unequal parts, and a step between corners that lies along a loop. **The cover as built passes both;** they are in
  its test. It does not take the corners: it takes the parts that stand on one line of the loops' steps together,
  and the box of where those lines start. A proof of a rule of that kind, the directions read off the least cells,
  is under way there.
- #1753, a place with a threshold: an index that bends at a number of one coordinate is cut where it turns, each
  piece a plain sum, and every answer is that of the pieces. `maximum(x - c, 0)`, `minimum(x, c)` and a choice on
  `x <= c` have two pieces at most. Two pieces can read one cell though neither repeats, `a < 4 ? a : a - 4` over
  eight. It is the short cut for a clamp where the lifting would ask the decision for two cases, and it proves the
  unsafe reading both ways: `S[maximum(t - 3, 2)]` read as its inner sum shares a loop, and cut it does not.

- #1755, the directions: for parts that are boxes, the corner is the least cell, each next direction the least cell
  that leads out of the directions so far, and the extent one more than the greatest multiple a cell takes. It finds
  the box whenever there is one and refuses where there is none (a bend, a checkerboard, rows `0..4` and `5..9`), in
  any order of the parts, three or more at once. **A correction with it: the count alone does not judge.** `{0, 2}`
  and `{5}` give the nest `0, 2, 4` under that rule, three cells for their three and the wrong ones, so the nest must
  also reach every part. The cover as built does not have that fault: its ranges run from the least to the greatest
  each part reaches, so it holds every part whole, and for those two parts it is 6 trips for 3 cells and is refused.
  That case is in its test.

- #1756, a range that reads the loop around it: an inner loop from a start to a stop that are each a whole multiple
  of the outer coordinate and a number. The count of such a part is a formula, also where start and stop cross; two
  parts share a trip by four divisions and a comparison; and the cover is taken row by row, from the least start to
  the greatest stop any part has there. Parts of which no two share a trip are that cover exactly when they have as
  many trips, and there is no other cover to try. A triangle in two parts is a triangle, two triangles are the 4 by 4
  box, and a box is the case where neither end reads the outer loop: one rule for sibling loops, not two. Outside
  it: a range that reads two outer loops, a guard beside a range, and nests deeper than one outer and one inner
  loop. **The cover as built does not take this yet:** it refuses a part whose range follows another coordinate.

- #1757, deeper nests and guards. A nest of any depth whose starts and stops are whole-number sums of the loops
  around them: its count is a formula where no start is past its stop, the least and the greatest of a coordinate
  are read at two trips with none listed, and the cover is found level by level. A guard is more parts: a part
  under a guard is one or two parts cut where two lines cross, so a guard needs no rule of its own, and a box under
  `j <= i` and the triangle written with a range come to the same parts. **One condition: every part must be full,**
  a trip of the loops around it for every trip of each loop. `j in i + k..4` under a 4 by 2 box has none at `i = 3`,
  `k = 1`, and has to be cut into full parts first; that cut is not proved yet. Other limits: a guard that takes
  the inner coordinate by another number than 0, 1 or -1, and ranges that cross, which have no closed count.

## The subroutine rule

Two values are candidates where they compute the same thing from what they load, as `ea5fba3f5` reads a value: that
stays. Each candidate then has one whole-number sum of its loops for each thing it reads, once lifted.

The parameters are chosen with no search: the things read are taken in the order the value fixes, and each one that
is no whole-number sum of those taken before it is a parameter. Every other is then one sum of the parameters,
solved for. What each value passes is what it reads there. The ranges of the parameters are the least and the
greatest each takes over all the values, which is the box around the cells and may hold cells no call reads, as now.

So `X[r] * X[s]` with a test of `r - s` has two parameters, `r` and `s`, and the test is their difference. Nothing
decides this but the order of what is read.

## How much is a plain sum already

Counted by the Lean session on `ea5fba3f5` over 414 programs of the RTX 5090 golden (branch
`claude/nf-cut-measure-1002b3`, commit `bd4ce8bcc`, `measure/DIGITS.md`). It was counted for the plan of boxes and
bears on this one.

- Once each coordinate is split into the digits its quotients and remainders need, 90.1 percent of the distinct
  entries of the solver's tables are plain whole-number sums, and 99.2 percent of the calls. Before the split, 23.4
  percent. About a third of the coordinates were split, into five digits at most.
- What is left is one kind: a threshold in one coordinate, such as `a < 64 ? a : 0`: 374 of 380 entries.
- A split did not fit 8 times, all one expression. In the generated tests it did not fit 2,791 times: they are
  harder than the real programs.
- Programs 127 and 128 differ: a quarter of their entries are thresholds, and those hold most of the decision's
  time there.
- 2,062,392 values were compared before and after the rewrite in digits and none differs.

Two things follow for this plan. A quotient may be lifted as a new unknown, or its coordinate may be split into
digits so that no unknown is needed: the second leaves the decision plain sums with small multiples, which is where
it is fast, and is to be tried first in step 1. And a threshold in one coordinate is the one case of weight that
needs the decision to try two cases; a proof of cutting a place where the choice turns is under way there.

## What can go wrong, and what holds it

- **The decision can take long.** It is exponential at worst. Three things hold it: the reading that already ended
  the two blow-ups met; the proved facts as short cuts ahead of it (a loop nothing reads repeats; a line or the
  digits of a coordinate do not; a tie solved by equations), each held to the decision's answer in tests; and a count
  of steps after which it says "not told". The count is a cost deciding a form in rare cases, and is the owner's
  to allow.
- **"Not told" must be safe at every caller:** not shared, not joined, not repeated, two subroutines. A caller that
  takes it for "yes" is a wrong value.
- **A loop written in parts asks one question with a case for each part,** so many parts multiply the cases. A row
  at equal steps is answered ahead of it.
- **The answers are only as right as the decision.** The Lean session held it to values on 22,958 real questions and
  none was contradicted. The cells check (`solver/exact.rs`) stays as the judge wherever cells can be listed.

## What the review of the plan of boxes taught, kept

- A clamp read as the sum inside it is wrong where order matters: `S[maximum(t - 3, 2)]` loads `S[2]` at `t = 0`,
  two trips ahead of where it is stored. Lifted, the clamp is read whole and the answer is right.
- Three places are not joined two at a time: the order changes the result. One question of all the parts together.
- A store is read with what its value reads, not by its cell alone: `O[i] = X[i]` and `O[i + 4] = X[i]` are not one
  loop of one value.
- The order of what a value reads is part of its form, and so must be fixed by the value.
- A size that is a name is an unknown like any other. A set with a point at some size has a point. For "no load
  ahead of its store" that is what is wanted: no point at any size. For repeated work it means "repeats at some
  size", which may differ from the answer at the size that runs.

## Steps

Each step is committed alone, with the tree green where it was green before. The search is deleted last.

1. **A read or write as a set and a sum.** One type: the trips, with ranges that read other loops and guards; the
   cell, lifted. Built from a statement and the loops around it. The lifting moves out of the reading of a test so
   both use it.
2. **Sharing loops, and going on from another nest,** by the questions above. These are the fusion questions and the
   ones the search was worst at.
3. **A loop written in parts,** and copies in a row.
4. **The subroutine rule:** parameters by the order of what is read. Every stored form with a subroutine may move;
   the form cases are restamped once, each held to its stated decision.
5. **Short cuts ahead of the decision,** from the proofs, where the measurement says they pay. Moved ahead of step
   2 if the decision's time is what hurts: the facts alone answer 78 percent of the real questions of repeated work
   in a hundredth of the time.
6. **Delete the search:** the candidates, the walk over sets of columns, the range rule, the pairing by trying.

Held at each step by: the crate's tests; the form, settle and answer tests against the count before (80 nodes and 4
comparison cases fail today); no wrong value in the answer tests; the cells check; the time to lower programs 127
and 128 of the RTX 5090 golden; and the whole suite on the berserk VM after steps 2, 3 and 4.

## Open, for the owner

1. **A count of steps on the decision,** after which it says "not told".
2. **Parameters by the order of what is read,** with no smallest box. A subroutine may then stand over a larger box
   than today's where another choice of parameters would be tighter.
3. **One subroutine or two** where two values differ only in a number that the others do not: today one, with the
   number a parameter. The comparison case `window_over_another_history` is this question.
4. **Whether the proofs should follow.** The Lean results are about boxes. For polyhedra the judge is the decision
   and the check by values, unless the owner asks for more.
