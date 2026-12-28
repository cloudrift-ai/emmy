# The solver: what it fits, and what it should fit next

The solver (`crates/emmy-ir/src/solver`) answers one question for the normal form: several things are one computation
at several places, so what are its parameters. This plan states the formulation the user gave for it, what was measured
against it on 2026-12-26, and the steps that follow. It belongs to the work of `normal-form-gaps.md`.

A decision below is the user's where it is marked so. A session builds it and does not reopen it. Everything under
"Open" waits for the user.

## The formulation

The user, 2026-12-26: "We know the form: `for i in ... for j in ... for k in ... x = load A[a*i + b*j + c*k + d]`. Find
a, b, c, d for us."

So the unknowns are the loop variables and, for every index entry, an affine sum of them. Two steps, also the user's:
"we can find an affine form, then try to convert it to quasi-affine. If we can't, we can keep affine form."

1. **Affine.** Find loop variables over a box, and each index entry as a whole-number sum of them and a number.
2. **Quasi-affine.** Write the nest as one loop where that can be done. An entry that was one variable becomes a
   quotient or a remainder of the loop.

In the solver's words: a row of the table is a place, a column is an argument, the loop variables are the parameters,
and the box is the product of how many values each takes.

## Who asks the solver

| Caller | What the places are | What it does with the answer |
| --- | --- | --- |
| The rule for what is a subroutine | The values that are one block with their integers left out | A subroutine over the box, called at each place |
| The join of a loop in parts | The stores of one buffer, each read as a value with its cell | One nest over the box, where the stores fill it |
| The sharing of loops by sibling nests | Two nests, at the positions of a buffer both touch | The loops that are one loop of both |
| What a loop repeats | One value | Repeated where the box holds fewer cells than the loops have trips |

A subroutine is a function over a box that is called at some of its cells. A nest runs every cell. So the join asks
for a box the places fill, and the rule may take a box with cells no call reads.

## What was measured

The solver's tables were dumped while the form cases ran: 8,104 solves, 752 distinct tables, 507 of them with two or
more independent arguments. On each, four integer bases of what the arguments span were computed and their boxes
compared with the solver's.

| | Same box | Bigger | Smaller |
| --- | --- | --- | --- |
| 425 tables of plain coordinates: Smith | 377 | 33 | 15 |
| Hermite | 400 | 9 | 16 |
| LLL | 401 | 9 | 15 |
| LLL weighted by the extents | 401 | 10 | 14 |
| 82 tables with a quotient, a clamp or a choice: any of the four | 21 or 22 | 60 or 61 | 0 |

- The solver takes as many parameters as the rank in 416 of the 425 plain tables. It takes more in 9, where a
  coordinate is read in its digits, and fewer in 55 of the other 82, where a clamp is a function of a coordinate.
- A basis taken from Smith's form keeps a flat index as a direction: `16 * g + e` over 64 values beside `16 * g`, a
  box of 256 for 64 cells. Hermite and LLL do not.
- Weighting by the extents changed nothing over plain LLL. The boxes that are still bigger come from digits and
  clamps, which no choice of basis mends.
- In 14 plain tables an integer basis is smaller than the solver's box, by 2 to 248 times: two places a step apart,
  where "which place" is a direction the solver had no candidate for.

The tables are those of the form cases, not of the goldens. The count of values of a mixed direction is by interval
arithmetic, which agreed with the solver's own count on all but 3 tables, left out.

## What fits and what does not

Each was run on the branch.

| Kernel | Fits the formulation | Today |
| --- | --- | --- |
| Two trips, one index rising and one falling (`O[0] = X[3]`, `O[1] = X[2]`) | Yes | One loop, with the grouping fix below |
| Four stores that read `K[0], K[0], K[1], K[1]`, no quotient written | Yes: two variables, then one loop | `K[a0 / 2]` in one loop |
| A value at one row of a flat index (`X[8 * i + k]` beside `X[k + 16]`) | Yes | Not one subroutine: the two never reach one table |
| A loop of 6 read by `h / 2` and `h / 3`, written as a loop or as a nest | Quasi-affine only | One loop with both quotients |
| The same, written out as six stores | Quasi-affine only | A second form: two loops and a subroutine |
| A clamp (`X[t < 3 ? 0 : t - 3]`) | In two pieces | The loop is cut where the choice turns |
| Three stores that read rows 0, 1 and 5 | No box of three | Rows 0 and 1 a loop, row 5 alone |
| A triangular loop (`for k in 0..i + 1`) | Only if a range may be affine in the outer loops | Kept as written |

For the loop of 6: no two variables make both entries affine. Split as 3 by 2, `A`'s row is one variable and `B`'s
row is `(2 * g + r) / 3`; split as 2 by 3 it is the other way round. The user, 2026-12-26: "for this example we can
just do a normal form with two nested loops". That works as the first step: two variables are found from the entries
that are affine, here the cell and `A`'s row, and the entry left over is asked as a quotient of a sum of them. Both
nests and the loop already come to one form today, the one loop with two quotients, since a nest is written as one loop
at the end. Which of the two splits the nest takes where both hold is not decided.

## Built, not committed

In the working tree of `prototype/subroutine-three-steps`, built on the user's word to "fix the solver to cover
decided cases". The pick among candidate columns stays; the decided cases are met by what it may pick.

- **The grouping fix.** The solver searched columns in groups that read nothing in common, and measured each column
  from its least value, so a rising and a falling column over two places fell into two groups and were never related.
  Every column whose number differs between places is one group now.
- **"Which place" as a candidate** (problem 1, and the shared block at two places). The number a place adds to a digit
  is a candidate parameter alone.
- **One place's own loops are the cells it reads** (problems 2 and 4). The range check is not asked where the
  parameters are the loops of one place, each a loop or a sum of loops no other parameter reads.
- **A clamp of a sum of loops** (problem 4). An argument is asked as one expression of a parameter that is a sum of
  loops: one loop of the sum is the parameter less the others, and those go out of the expression.
- **A loop read only inside a clamp** (problem 4). It is a candidate parameter at one place.
- The four cases of problem 1 are restamped with the smallest box, and the solver's test of two rows swapped between
  two places expects a box of 2,048 for the 16,384 it had.

### What it comes to

- Against the earlier solver, on the tables both solved: a smaller box in 11, a bigger one in none.
- Of 542 distinct tables, the box is no bigger than the cells the places read in 513. The other 29 are all of several
  places; no table of one place is left.
- The form cases: 30 fail against the tip, 31 before. `two_trips_that_rise_and_fall` passes and the four restamped
  cases pass. The crate tests fail the same 5 comparison cases as before.

### What still fails

The 29 tables, by kind:

| Kind | Example | Box | Cells read |
| --- | --- | --- | --- |
| Two taps of a window (problem 5) | `two_taps_of_two_outputs` | 15,360 | 384 |
| A loop beside one cell | `X[c] * Y[c]` over 8, and `X[3] * Y[4]` once | 64 | 9 |
| Cells in no line | `X[0] * Y[0]`, `X[1] * Y[1]`, `X[2] * Y[5]` | 18 | 3 |
| Offsets in no progression | `X[64 * c]`, `X[64 * c + 1]`, `X[64 * c + 63]` | 512 | 24 |
| Loops crossed between two places | a loop of one place read where the other reads another | 512 | 128 |
| Ranges that do not line up | rows 3 to 11 beside rows 2 to 12 | 352 | 320 |

The 30 form cases, by cause: a state kept in a buffer (11); which of several nested repeated values names the work,
and the operand swap (8); a value at an integer of a coordinate, or shared by two computations (7); the two taps (2);
the cells of a step (1); and `step_that_would_read_one_row_twice`, whose new form is the right one and waits for a
restamp.

## The new solver, problem by problem

The new solver is the formulation taken literally: the rank of the table says how many loop variables there are, a
reduced integer basis of what the arguments span says which (Hermite or LLL; they agreed on all but a handful of the
real tables), every index entry is a whole-number sum of them, and the nest is then written as one loop. It stands in
for the pick among candidate columns. Each problem below is a kernel that was run.

1. **A value read a step apart. Solved**, recorded by the user on 2026-12-26. `X[j] * Y[j]` beside `X[j] * Y[j + 1]`:
   the rank is 2, and reducing the two arguments leaves `j` over 8 values and "which place" over 2, a box of 16 with
   every cell read. The solver that picks among candidates gives the two rows, a box of 72. The smallest box stands.
   The cases that hold the two rows are restamped when the new solver lands: `rows_of_one_number_beside_the_next`,
   `two_rows_read_alike_far_on`, `sum_beside_one_that_reads_the_state`, `stores_written_in_two_orders`, and the test of
   the solver for two taps. The "which place" candidate in the working tree gets the same answer inside the old pick.
2. **Two flat indices that share a block. Solved for one place.** `X[8 * b + i] * X[8 * b + j]` under a loop that
   repeats it, `b` over 4 and `i`, `j` over 8. Asked alone, the value has two arguments, so the rank is 2 and the basis
   is `8 * b + i` over 32 values and `j - i` over 15: a box of 480 with 224 cells no call reads. The user, 2026-12-26:
   "Are we not incorporating stores in the optimizer? This store uses all four vars." The store `O[h, b, i, j]` fixes
   the loop variables of the nest, and with its entries in the table the rank is 4 and the answer is `h`, `b`, `i`,
   `j`. A value inside the nest takes the variables it reads of those, here `b`, `i`, `j`: a box of 256, every cell
   read. So one place is not solved from its arguments alone: its loop variables are its own loops, and the basis is
   for relating several places. On the 338 real one-place tables of plain coordinates, a place's own coordinates give
   the old solver's box in all 338; the basis alone was bigger in 7. Not yet looked at: a value whose arguments take
   fewer values than its loops have trips (`X[i + j]`), where the smaller box is the basis's.
   Of the 87 tables of several places, the basis gives the same box in 70, a bigger one in 3 and a smaller one in 14.
3. **Two places whose ranges do not line up. Fails, by a little.** `X[a, c]` with `c` from 3 to 11 at one tap, beside
   `X[a, d + 2]` with `d` from 0 to 10 at the other. The calls read 320 cells. The pick among candidates takes the row
   as it is read, 2 to 12 over both places: 11 values, a box of 352. The basis takes the loop variable of each place,
   `c` beside `d`, 0 to 11 over both: 12 values, a box of 384, and the row is that variable and twice "which place".
   A basis fixes a variable only up to a multiple of "which place", and the reduction takes the shortest vector, not
   the fewest values. The mend is a step after the basis: each variable is moved, place by place, to where it takes
   the fewest values. 1 of the 87 real tables of several places is of this kind.
   The other 2 of the 3 that are bigger are the shared block of problem 2 at two places. There each place's own loop
   variables and "which place" give 2,048 cells, every one read, where the pick among candidates gives 16,384 and the
   basis 30,720.
4. **A clamp or a quotient at one place. Solved by problem 2's rule.** 80 of the 82 real tables with a clamp, a
   quotient or a choice are of one place. A clamp of a loop variable is an expression of it and no variable of its
   own, so the place's own loops are the answer. Where the dump holds the ranges (64 tables) that gives the old
   solver's box in 59 and a smaller one in 5, never a bigger one. One thing goes with it: a value whose arguments take
   fewer values than its loops have trips (`K[h / 2]`, `X[i + j]`) is repeated work, and its box is the basis's. So of
   a place's own loops and the basis the smaller is taken, for each set of arguments that share a coordinate.
5. **Two taps of a window. Fails.** The case `two_taps_of_two_outputs`: `H[c, t < 3 ? t + 1 : 0]` and
   `X[c, t < 3 ? 0 : t - 3]` at tap 0, and the same a step on at tap 1, `t < 2 ? t + 2 : 0` and `t < 2 ? 0 : t - 2`.
   The calls read 384 cells. Both solvers take the two clamps for parameters of their own: a box of 15,360. What ties
   the two places is inside the clamp: the second is the first at `t + 1`. A mend, not built: an entry in pieces is
   its pieces and the bound of its test, each an affine argument. Here those are `t + 1` and `t + 2`, `t - 3` and
   `t - 2`, and the bounds `t - 3` and `t - 2`, all sums of `t` and "which place". The variables are then `t`, `c` and
   "which place", a box of 384, and the clamp is written back from its pieces. It is the rule that read a choice by
   its test bound, said for any entry in pieces. The form stored for the case has a box of 416.

6. **A value at one row of a flat index. Solved.** A sum of squares over `X[8 * i + k]` for four rows `i`, beside the
   same sum over `X[k + 16]`, which is row 2. The solver was never asked: the first was read with an argument,
   `8 * i`, and the second with none. Built: what an entry of a load's index adds to the value's own coordinates is a
   place, as a whole entry is, and is added back to the entry where the subroutine is written. The table has `8 * i`
   beside `16`, the solver gives one parameter over four rows, and the five calls fill its four cells: one subroutine,
   called at each row and at row 2. The case `value_at_a_row_of_a_flat_index` holds it. No other kernel of the form
   cases, the answers or the settles moves for it, 1,452 in all: none of the cases that lost the rule for a value at
   an integer was of this kind.

7. **A state kept in a buffer, and a reader of each step. Solved.** The case `state_and_reader_of_each_step`:
   steps `s[t + 1, i] = s[t, i] + X[t, i]`, and a reader `out[t, i] = exp(s[t + 1, i])` written after the loop of
   steps or inside it. The two spellings gave two forms, since the cut had made a nest that reads its own stores back
   share no loop. Built: the nest's own store and its own load are two places of one table, as the store of one nest
   and the load of another are. Here the store passes `(t + 1, i)` and the load `(t, i)`: along `t` the load reads the
   cell stored one trip before, so `t` carries the state; along `i` it reads the cell of the same trip. A nest shares
   loops where those that carry a state keep their order among themselves. Both spellings give the decided form now,
   one nest over `t` and `i` that holds the step and the reader.
   Measured: the cases with two forms for one computation go from 6 to 3, and no crate test moves. 18 of the cases
   that only differed from their stored form give the stored kernel once their subroutines are written out, and are
   restamped: the form cases that fail go from 51 to 33. Left with two forms: `ring_of_a_state_and_three_values`,
   `step_and_value_that_wait_under_shared_loops` and `two_taps_of_a_window_as_one_sum`.

8. **A state and a value that wait on each other under a loop both have. Fails: two forms, and no order.** A state
   `S[t + 1, g, i] = S[t, g, i] + K[t, g, i]` and a value `K[u, h, n] = exp(S[u, h, n])`, each reading what the other
   stores, with the last state stored beside the value under `h`: `O[h, l] = S[3, h, l]`. Without that last store the
   two are one nest today, the value ahead of the step in each trip. With it the value's nest holds two stores under
   `h`, so its loops that can stand in any order end at `h`, and the solver pairs `g` with `h` alone. Inside that
   shared loop the steps and the value still wait on each other, no order of the two stands, and the join is given
   up: the nests stay two, in the order they were written, which no run can follow. The cases
   `step_and_value_that_wait_under_shared_loops` and `ring_of_a_state_and_three_values`. A mend, not built: where the
   parts inside a shared loop wait on each other, the same question is asked of them one level down, which pairs `t`
   with `u`, before an order is asked for. It is the second pass the cut took out, and it asks the solver nothing new.

On the tables of the form cases the solver misses no box that sums could find: of the 29 whose box is bigger than the
cells read, a reduced integer basis fills none. What is left is of two kinds: places that fill no box, which are
boxes of their own now, and what does not reach the table as sums, problems 5 and 6.

### Problem 9: a place that is one row of another

Found 2026-12-26 by the exact-box check, run over the form, settle and answer tests as pytest runs them. Seven tables
of several places have cells that are an exact box and a bigger solver's box. Three kinds: this one (one table, from
generated kernel 24); a coordinate spelled the long way, `2 * ((1 <= c ? c : 0) / 2) + c % 2` for `c`, which the
simplifier does not fold, so two arguments that are one are two parameters, 36 cells for 6 (three tables); and a
choice that is `c` read as a range of 4 values where it takes 3 (three tables).

The kernel, cut down to the table:

```
for a in 0..3:
  for b in 0..2:
    x = load X[2 * a + b]
    y = load Y[a]
    v = x * y
    O[a, b] = v
  x2 = load X[2 * a]
  y2 = load Y[a]
  w = x2 * y2
  P[a] = w
```

The table is `2 * a + b | a` at the first place and `2 * a | a` at the second. The cells are 6, an exact box with
edges (1, 0) by 2 and (2, 1) by 3: the parameters `a` and `b`, the second place at `b = 0`. The solver takes the two
arguments as parameters, 3 by 6, 18 cells. The rule then finds the places fill no box, and writes two subroutines,
`X[2 * p0] * Y[p0]` and `X[2 * p0 + p1] * Y[p0]`. Every cell of the second place is a cell of the first.

Why: `b` is a digit of the first argument at one place and is not written at the other, so it is no candidate
column. A digit a place does not write is the number nought there.

**Built 2026-12-26, on the user's "Build and measure", not committed.** An argument is cut into digits where one
place holds every digit any place holds, and a digit another place does not hold is nought there. Before, it was cut
only where every place held the same digits. The whole argument less its number, and that number alone, stay
candidates beside those of the digits.

- The kernel above comes out as one subroutine over `a` and `b`, called at `(a0, a1)` and at `(a0, 0)`.
- The table is a row of the solver's test: sides 2 by 3, and the box check holds it to the 6 cells.
- Of the 3,607 tables the form, settle and answer tests ask, 16 get a smaller box and none a bigger one. One of
  the seven misses of several places is the exact box now; six are left, all of the simplifier.
- No form moved in the 1,457 test kernels. The tests fail at the same 80 nodes and the same four crate tests.
- The tests take 35.0 s for 33.4 s.

Two versions were tried first and dropped. Digits from every place, with no condition, gave 37 smaller boxes, but
one table of two places with nothing in common took 2 s to solve for 0.1 s, since each coordinate of either place
became a digit of its own. And without the whole argument less its number as a candidate, four tables got a bigger
box.

### Problem 10: a choice that always gives its coordinate

Found 2026-12-26, after problem 9, by the box check over the form, settle and answer tests. The check was mended
first: it could not evaluate a least or a greatest around a quotient, and reported 89 such tables as wrong answers.
It evaluates them now, and a table it cannot evaluate is not checked. Of 3,610 tables then: the cells are an exact box
and the solver finds it in 2,147; 39 miss the exact box; 1,151 have cells that are no exact box; 273 are not checked.
No answer reads a cell its place does not read.

27 of the 39 hold one expression, written by the generator of the answer tests: `1 == c % 2 || 1 != c ? c : 0`. The
test always holds, since `c` is 1 only where `c % 2` is 1, so the choice is `c`. The simplifier does not fold it.

```
for c in 0..4:
  for d in 0..4:
    x = load X[c, d]
    y = load Y[1 == c % 2 || 1 != c ? c : 0]
    v = x * y
    O[c, d] = v
```

The cells are the 16 of `X[c, d]`, a box of 4 by 4. Because the test reads `c % 2`, the solver cuts `c` into its two
digits, and the subroutine has three parameters, 4 by 2 by 2: `X[2 * p1 + p2, p0]` and
`Y[1 == p2 || 1 != 2 * p1 + p2 ? 2 * p1 + p2 : 0]`. With `Y[c]` written the same kernel has two parameters, 4 by 4. One
computation, two forms.

The fault is not the solver's: it is given an argument that reads a remainder, and the remainder is a digit.

The user, 2026-12-26: "Don't we have a general simplifier for presburger?" Not one by elimination. Two things stand
in the crate. The integer polyhedron holds a conjunction of affine comparisons, and reads no `||`, no `!=` and no
remainder. The exact range of a select (`Expression::exact_range`) is the general one: it splits the ranges of the
coordinates until every comparison is decided, with quotients and remainders read in digits. Probed here: it already
says the choice less `c` ranges over nought alone, so it proves the choice is `c`. What is missing is the use of it:
it answers a range, and the simplifier folds a select only where plain ranges decide its test. A test is not asked
for its exact range (`1 == c % 2 || 1 != c` comes back as 0 to 1). So the mend is no new rule: where plain ranges do
not decide the test of a select, ask the exact range of the test. Not built.

**Built 2026-12-26, on the user's "Investigate and implement a general fix. We should have one simplifier and it
should be complete." Not committed.** The case analysis was neither: it gives no answer on `c < 2 || c >= 2`, and
`(i < j ? i : j) <= i` over two coordinates of 65,536 took it 9.4 s. So the tests have a decision of their own,
`presburger::decided`, in `expr/presburger.rs`:

- A test is read as constraints, each a sum of unknowns that is nought or at least nought. A coordinate is an
  unknown in its range and under its bound. A quotient by a number is an unknown held between two bounds, one for
  each sum and divisor however often it is written. A least, a greatest and a choice are an unknown held to a side
  by a case.
- The Omega test says whether whole numbers satisfy a conjunction: an equality gives one unknown, with the
  remainder trick where none is taken once; an unknown is left out exactly where its bounds allow, and otherwise by
  the dark shadow, then the real one, then the cases just above each lower bound. Cases of `||` are searched.
- A test holds everywhere where its failing is satisfied nowhere, and nowhere where it is satisfied nowhere. It
  answers nothing of a name with no range, a product of two coordinates, or a quotient by a coordinate.

The simplifier asks it in three places: of a comparison, an `&&` or an `||` the ranges left undecided; of a choice,
whether it is one of its sides wherever the other is taken; and of a least or a greatest, whether one side is never
past the other. An inequality of plain sums of coordinates that each take their range is not asked: the ranges are
all there is to it.

The long spelling of a coordinate reached the solver unfolded because the join of a loop in parts ran ahead of the
simplifier. The join reads a simplified body now. Simplifying at the head of the normal form broke four tests,
since typing has to come first.

Measured:

- The decision's own test, 23 tests with their answers, takes 0.01 s. The one that took 9.4 s is among them.
- Of the 39 tables where the solver missed the exact box, 6 are left, none the simplifier's: three of
  `c / 2`, `c / 3` and its like, two of two least values, one of a choice between two numbers.
- Five forms move of the 1,457 test kernels. Three are better: a least folded to the side that is never past the
  other, a choice that never holds dropped with the subroutine it was, and `sum_of_a_choice_that_never_holds` now
  the number nought. One is a spelling of `two_taps_of_a_window_as_one_sum`, a case that had two forms already and
  still has. One is another form of the same thing: in `read_under_demand` a choice that never holds under a
  maximum was `-1e30`, and is a loop of `maximum(acc, -inf)` now. Two rules disagree there, and which runs first
  decided it: the fold of a reduction over a choice that never holds gives the seed, and the fold of a total over a
  neutral literal leaves a maximum as it is.
- The form, settle and answer tests fail at the same 80 nodes, the crate tests at the same four, and the Python
  expression tests pass. The tests take as long as before, within the noise of the machine.
- Two things made it fast enough: each quotient one unknown, and the dark shadow tried before the real one. The
  worst test of the generator, seven quotients of one coordinate, went from 2.8 s to 0.1 s.

**Consolidated 2026-12-26, on the user's "Do the polyhedron and solver consolidation". Not committed.** Three
readers that decided on their own ask the one decision now:

- **The integer polyhedron.** Whether a point is left, what it implies and what it refutes are said by the Omega
  test over its constraints (`presburger::nowhere`). Its own partial reading, one held constraint at a time through
  what the equalities pin, is gone. It still holds a conjunction in one spelling, and says what pins a coordinate and
  what bounds it: those are readings, not decisions.
- **The branches of a select.** A branch is read where the tests ahead of it failed
  (`presburger::decided_where`): it is gone where its test holds at none of those points, and ends the list where it
  holds at all of them. Before, the failures ahead were kept as a polyhedron, and only a test that was one bound was
  kept at all.
- **The solver's own check** that an answer reads what the table says asks whether the two are equal at every
  point, where it read the range of their difference.

For that the decision reads a test only part of which is a test of sums: a comparison of loaded values may hold or
fail anywhere, so the rest decides where it can. `c < 2 && c >= 2 && x < y` holds nowhere whatever `x` and `y` are.

Measured against the commit before: one form moves of the 1,457 test kernels, a kernel of
`parameter_reads_an_axis` that was refused ("the parameters of a subroutine take no range a kernel has") and has a
form now. Its test passes, so 79 nodes of the form, settle and answer tests fail where 80 did, and no other moves.
The crate tests fail at the same four; the Python tests of the polyhedron and of expressions pass. The box check
finds the same 6 misses and no wrong answer. The run time is the same. The Tile passes ask the polyhedron too: their
tests did not finish in 100 s on either build, and gave the same results as far as they went.

What is not one yet: the exact range still splits cases for the range of a select, and `SimplifyCtx::assuming`
still narrows ranges by a test. Both are readings of ranges, and the simplifier's own tests under them are decided by
the one decision. And the decision says whether a test is constant, not which of two spellings of a choice that is
not constant is the form: that is the question of the normal form of choices, not of the simplifier.

The other 12 of the 39: a coordinate spelled the long way, `2 * ((1 <= c ? c : 0) / 2) + c % 2`, which is also the
simplifier's (6); `c / 2`, `c / 3` and its like, where the edge is a difference of two arguments (3); two least
values, one twice the other, read as two parameters (2); and a choice between two numbers read as a range (1).

### The form cases that still fail, sorted

After every box, the hole and the state kept in a buffer, 33 form cases fail. By what is wrong:

- **29 give another kernel than their stored form**, one form each, and final. The stored form holds an older
  decision the solver does not make now. Whether each is restamped or mended is to be said case by case.
- **3 have two forms for one computation**: `ring_of_a_state_and_three_values`,
  `step_and_value_that_wait_under_shared_loops` and `two_taps_of_a_window_as_one_sum`.
- **1 has a form that is not final**: `fold_an_inner_loop_goes_on_with`.

A case counts as the same kernel as its stored form where the two are one text once every subroutine is written out.

## A box has one set of edges

Proved in Lean and merged (#1740, `proofs/NormalForm/Box.lean` and `Edges.lean`; the statements `box_unique` and
`box_exists` in `Statements.lean`). Passed on by the session that runs the proof, at the user's request. I read the
two statements and did not run the proof.

A box is a corner, edges that are linearly independent, and an extent of at least 2 for each: the points that are the
corner and whole multiples of the edges, each below its extent. Two boxes with the same points, each written with
every edge forwards and the edges in rising order, are one box. So the points fix the edges and the extents; only the
order and the direction of the edges are free.

What it gives this plan:

- **The answer for an exact box checks itself.** Where the cells read are as many as the product of the extents, every
  cell is the corner and whole multiples of the parameters, and the parameters are independent, it is the only such
  box. Nothing about the search has to hold for that, so the groups and the search can change freely (step 5), and a
  wrong answer fails the check instead of being a second form.
- **It says why an integer basis is not the answer.** A lattice has many bases and a box has one set of edges, most
  often not the shortest basis. For a value read a step apart the short basis is the two rows, 72 cells, and the edges
  are the row and "which place", 16.
- **Four cells in a row are a loop of 4**, and no 2 by 2 box in digits, since those two edges are not independent.
- **It does not say which places go together** where they do not all fill one box. "The first two that fill one"
  reads the order of the places, and what a place is follows the spelling: a loop is one place and the same loop
  written out is eight. One form needs a rule that reads the cells alone. See "Open".
- It does not bear on a state kept in a buffer, nor on a box taken bigger than its cells on purpose.

A check that follows: at small sizes, list the cells a computation reads from the table the forms tests build
(`tests/compiler/forms/unroll.py`), find the exact box by trying, and hold the solver's answer to it.

## Workarounds in what was built

Asked by the user on 2026-12-26 whether hacks went into the solver. They did. The user then: "Do the cleanup and then
box check." Each removal was measured the same way: the form of every one of the 1,457 test kernels against the form
before it, and the form, settle and answer tests.

Removed, with no form moved:

- **A loop read only inside a clamp as a candidate, at one place.** No kernel needed it.
- **A clamp of a sum of loops**, written with one loop as the parameter less the others. No kernel needed it.
- **A store read through a made-up buffer.** A store is a site of its own now: the value it writes, and the cell it
  writes it at as arguments the value does not read. The join of a loop in parts asks the solver for the box of those
  sites and writes the nest from the answer. The loops of the nest stand in the order of the cell they store, since
  the points of a box fix its edges and not their order. Two cases changed loop order for it and are restamped:
  `stores_written_in_two_orders` and `walk_from_a_step_of_another`. Both are the store order now.
- **A place that is part of an entry told from a whole one by whether the entry is a number.** Every place is added
  where it stands, to the nought of a whole entry or to what the entry reads of its own coordinates.

Kept:

- **The range check skipped where the parameters are the loops of one place.** Two generated kernels of the answer
  tests (282 and 296 of the test of sums, quotients and remainders) are refused without it: "the parameters of a
  subroutine take no range a kernel has". In its place, still: a clamp read as its pieces and its bound (problem 5).
- **The grouping fix.** The groups are a device for speed and were mended, not removed (step 5).
- **Filling a box is a count.** For a nest of stores it is exact: a kernel stores each cell once, and the check below
  holds that what a place passes lies inside the box. For calls of a subroutine it is not: calls that meet at one cell
  could hide a hole elsewhere. Of places that fill no box together, the first two that fill one are taken, in the
  order they stand, which may give two forms (Open 3).
- **A value of the coordinates alone** is kept out of the one-place rule, because its subroutine came to a copy of a
  parameter and was refused.
- **A loop of reductions in the step that shares loops** takes five branches of its own, and the solver adds nothing
  for it: such loops pair by extent.

After the cleanup the solver differs from the tip before this work by the grouping fix, the "which place" candidate
and the one skip of the range check. The tests stand as before it: 80 of the form, settle and answer nodes fail, the
same 80, and the same four crate tests.

### Second audit, 2026-12-26

Asked by the user after the simplifier's decision, the consolidation and the repeated-work decision. Read against the
code at `b16e4a2c7`.

Shaped by a symptom, not by what is right:

- **An argument is cut into digits only where one place holds every digit.** The condition was added because one
  table took 2 s without it. It gives up 21 of the 37 smaller boxes the plain rule found.
- **The simplifier runs just ahead of the join of a loop in parts.** At the head of the normal form it broke four
  tests, since typing comes first, so it stands between two steps. The steps ahead of it read expressions it has not
  read.
- **A loop of reductions is asked as a loop for each in three steps now**: the walk forwards, one value over a
  loop, and a guard as a range. Each was added when a kernel showed two forms. One place that takes reductions apart
  for every step would stand in for the three.
- Kept from the first audit: the range check skipped for one place, the grouping fix, "fills" as a count, the first
  two places that fill a box, a value of coordinates alone kept out, the five branches for reductions.

Left double by the consolidation:

- **A choice in the simplifier** asks the decision, and three older readers still run beside it: the opposite of a
  guard, the ranges a test leaves, and "at the one value that takes a side". Not shown to be needed still.
- **The branches of a select** ask the decision, and still narrow the ranges by each test for the spelling of the
  next.
- **The polyhedron** asks the decision whether a point is left, and still marks itself empty as constraints are
  told.
- **A comparison** is read by ranges first and by the decision after, with a skip for a plain inequality.

Held by no test of its own:

- The repeated-work decision: the decision's own rows and reviewed kernel 83.
- A guard as a range beside another reduction: kernel 83 alone.
- A place that is one row of another: a row of the solver's test, no form case.
- The box check over every table, and the comparison of decisions old and new, ran by a print patched in by hand
  each time. In the suite the box check holds the 15 decided tables.

Limits of the decision that are stated nowhere a caller reads:

- A size that is a name is any whole number, a negative one too. The start of a range that follows a coordinate is
  its least value, so the points are more than the kernel has.
- Its search has no bound. Seven tests with divisors of 4,096 over ranges of 196,608 took under a millisecond each;
  the worst seen is 0.1 s, on a generated test of seven quotients.
- A number that outgrows the arithmetic leaves the test undecided, with no word.
- The names it and the callers make up (`_again_`, `_store`) are not checked against the kernel's own.

### Acted on, 2026-12-26

The user: "Add the tests", then "Do A,B,C": the tests, the doubled readers, and one step for the reductions. Not
committed.

**The tests.**

- Four form cases: `place_that_is_one_row_of_another` (two orders of the places),
  `choice_that_always_takes_its_coordinate` (the choice and the plain index),
  `guard_beside_another_reduction` (the guarded sum beside another and alone), and `value_two_trips_pass_alike`
  (repeated at some outer value, the user's decision). Each spelling gives the one form, and each form is final.
- The box check is a test of the crate: every table the solver answers while the bodies of the form cases take their
  normal form is held to its cells. No answer may be wrong, and the tables that miss the exact box are a list to
  strike off: one today, `c / 2`, `c / 3` of `divisors_that_do_not_nest`. The solver notes its answers on the thread
  of the test alone. It takes 30 s in a debug build, where the crate's tests took 15 s.
- My first kernel for the fourth case, `X[a, c / 2, c / 3]`, was no case: its subroutine came over 2 by 3 by 4 where
  the cells are 16, and the new test said so.

**The doubled readers.** One of four went.

- "At the one value that takes a side" in a choice is removed. No form moved.
- The narrowing of ranges in the branches of a select stays. Without it `values_moved_on_are_one_sequence` keeps
  `2 == (p0 < 2 ? p0 + 1 : 0)` where it has `1 == p0`. The two are equal at every `p0`: the narrowing is what gives
  the short spelling, and the decision says a test is constant, not which spelling of it is the form.
- The other two were no doubles, and the audit said too much of them. The opposite of a guard is a spelling, and the
  ranges a test leaves are what the sides of a choice are simplified under. The polyhedron marking itself empty is
  part of how it keeps one bound for each sum.

**One step for the reductions.** Tried two ways.

- Every loop's reductions apart at the head of each round, joined again at its end: 18 nodes fail. The join leaves
  each load the reductions shared written twice, since the round's own step that reads a value once has run by then.
  Mending it means running that step twice a round. Dropped.
- One helper, `each_reduction_made`, that asks each reduction of a loop alone, in place of the three copies in the
  walk of a loop, one value over a loop, and a guard as a range. No form moved. The next step that reads one loop
  calls it, and need not find the pattern again.

Measured at the end: 79 nodes of the form, settle and answer tests fail and 1,406 pass, 11 more than before for the
new cases; the crate tests fail at the same four; the Python tests of expressions and the polyhedron pass.

**Found on the way, not decided.** A loop over a numbered range inside a wider axis keeps its axis: `0..3 of 8`,
which a guard `b < 3` leaves of a loop of 8, is not the loop `0..3`, and `2..5 of 8` is not a loop of 3 read at
`b + 2`. So the sum of the first three columns has two forms, by how it was written. The new case holds the one the
guard gives, in both its spellings.

### The identity fault, 2026-12-26

The user: "Fix the identity fault". Built, not committed.

The test said a body and its normal form have two identities. The identity was the key of the body as it stands, with
whatever subroutines it names. So a kernel written out and the same kernel with a subroutine were two identities. On
main that showed only where a form had a subroutine for repeated work, which the test's one kernel had not; since
every store is a subroutine it showed everywhere. The doc of the function, in the crate and in Python, already said
"key the normal form".

- **The identity is the key of the normal form written out.** A body and its normal form have one, and so have two
  bodies given with other subroutines. A Kernel IR body has no normal form and is keyed as it stands. The normal form
  asks for the key of a part it is still forming, and has an entry of its own for that, as it stands.
- Keyed by the normal form with its calls, 22 kernels of the identity cases got another identity when their buffers
  were renamed: a subroutine that reads three buffers alike lists them by name, and the key read the list in order.
  Written out there is no call and no list. The crate's own test helper already keyed kernels this way by hand, and
  now asks the library.
- **The second failing test was the test's own fault.** It renamed buffers in the text by `X[`, which misses the
  buffers a call lists. The two forms were the same kernel renamed. It renames the body now.

Measured on the 764 bodies and forms of the form cases:

| | Before | After |
| --- | --- | --- |
| A body and its normal form have two identities | 415 | 0 |
| Cases with more than one identity among their spellings and their form | 272 of 322 | 18 |
| Crate tests failing | 4 | 2 |

The 18 are the cases that already fail for giving two forms. No form moved, and the form, settle and answer tests
stand at 79 failing. 455 of the 764 identities moved, so every stored identity of this branch moves again; and since
the key no longer reads which values are subroutines, a change to the subroutine rule will not move it again.

Not measured: what the normal form and its writing out cost where an identity is asked in a compile. A body that is
a normal form already is answered from the memo. Left failing: the comparison cases, and `maximum(x, x)` inside a
subroutine.

### The last two crate tests, 2026-12-26

The user: "Fix maximum(x, x) inside a subroutine, and look at the comparison cases". Not committed.

**`a_chain_of_literals_settles_at_any_length` was no fault of the form.** I had read it as a maximum of a value with
itself not being folded inside a subroutine. It is not folded outside one either, and should not be: the rule keeps
an operation over a value whose type nothing says, and the test's load says none. Of the 400 links one is left, as
before. The test counted lines, four at most, and the one link is in the subroutine of the value the store writes
now, which is six. The test asks for six lines at most and one `maximum` at most.

**The five comparison cases are the cut, and the two taps.** None is a small fault. Each asks for something the user
had dropped on 2026-12-26, which no session puts back without the user's word, or for problem 5.

| Case | What the comparison says now | What it would need |
| --- | --- | --- |
| `window_at_one_token` | No value is called by the others | A choice read the same whichever way round it is written: at token 0 the simplifier writes the test `a1 < 3` as `3 == a1` with the sides changed over |
| `select_written_the_other_way_round` | The same | The same |
| `sum_of_calls_at_a_number_and_at_a_coordinate` | The same | A value that reaches its buffers through the subroutines it calls read as one that loads them (dropped) |
| `operands_in_another_order` | Three parameters where one is stated | A value read with two operands changed over (dropped) |
| `window_over_another_history` | Five parameters where three are stated | A clamp read as its pieces and the bound of its test (problem 5, the two taps) |

Two of the five are the same thing, and it is not the dropped rule in another dress: a test at an end of its range
has two spellings, an equality and a bound, and the simplifier takes the equality where the range allows it and the
bound where it does not. One spelling for both, the bound with its sides in one order, would make the window at
token 0 the window at any token at `a2 = 0`, which is a place that is one row of another (problem 9). That is a
question of the form of a test, and the owner's.

Corrected the same day: one spelling does not mend the two, as the section on it below says. The window at token 0
and the test written the other way round were also folded at their place, and that is what keeps them apart.

The crate's tests fail at the comparison cases alone now.

### The whole suite on berserk, and two blow-ups of the decision, 2026-12-26

The user: "Yes, start the run on berserk", in a VM rented on it, billing exempt, by an Opus subagent. The subagent
stopped before the run ended; this session read the VM itself. Not committed.

**The first run, at `a33c0ec65`, did not end.** 17,430 of 17,744 nodes finished in 45 minutes, then 24 nodes ran at
full CPU for another hour and a compile that imports the RTX 5090 golden held the tune DB's lock, with every other
compile of the suite waiting behind it. Two different things:

- **The decision blew up on two kinds of test.** Both are small tests that take seconds on main.
  1. Repeated work over a loop of 12,288 cells whose index reads `a / 1024 % 2`, `a / 2048 % 3`, `a % 32` and a
     bound `16 * (a / 6144) + 16`. Each quotient was an unknown held to the coordinate by two bounds with a large
     multiple, and `a / 1024 % 2` made one more for the quotient of the quotient. Eliminating the coordinate pairs
     every bound from below with every bound from above, so the bounds multiplied at each step: three of the
     quotients took 45 ms, four did not end. Now a quotient of a quotient is the quotient by the product, and the
     quotients of one sum are held each to the next, the one by the greatest number that divides it, not each to the
     sum. The same question takes 0.3 ms.
  2. A choice inside the test of a choice, written several times (`(r < 7 ? r : 0) < 5 ? (r < 7 ? r : 0) : 0` three
     deep). Each writing was a new unknown with its own two cases, so the cases doubled with every copy. Now a
     choice, a least or a greatest is one unknown however often the test writes it, as a quotient already was.
  Both are a reading of the test, not a bound on the work: no form moves (1,474 test kernels, the same 79 nodes
  fail), and the three files that hung run in 90 seconds. One crate test holds both
  (`two_trips_that_agree_in_quotients_by_large_numbers_are_found`).
- **The normal form is slow on a big kernel, and identity pays for it twice.** Kernel 676 of the RTX 5090 golden, a
  whole gated-delta layer of 320 lines, takes 24 s to normalize here and 35 to 41 s on the VM; it took 10 s on the
  build this branch started from. Its form is 975 lines for 302 then. Most of the time is in the step that takes
  sums in parts, which calls itself six deep. The import of that golden normalizes each of its kernels on one
  worker, so it sat for over an hour and was not stuck. Not fixed.

**No bound on the work is in the decision.** The two readings remove the blow-ups that were met. The method is still
exponential at worst, and a test with quotients by numbers that do not divide each other, or many choices that
differ, can still take long. A count of steps after which the decision says "not told" would end that, and it would
be a cost deciding a form, which the normal form does not allow as it stands. The owner's to decide.

**The second run** has the two readings and 15 minutes at most per node. Its failures are to be sorted into three
piles: a stored kernel that is stale, a form the lowering no longer takes, and a wrong answer. The first run's
failures, by file, for scale: the realization corpus 328, the form cases 72, golden replay 58, the tile fold 47,
the roll of a recurrence 32, the cut's forks 30, the form gates 25.

### One spelling of a test at the end of its range: tried, taken out, 2026-12-26

The user chose it: "Write a test at the end of its range as the bound, in one order. Mends two cases". **It mends
neither, and the claim was this session's mistake.**

What the form does today, measured on a choice of two under `i in 0..8`: in the middle of the range one order, the
end of a range first (`i < 3`, and `3 <= i` with its sides changed over). At the first value the same order, spelled
as the equality (`0 == i`). At the last value the other order: `i < 7` becomes `7 == i` with its sides changed over.
So the choice at the last value is not the choice at any value with a number put in.

Tried: the last value read as the bound, `i < 7` for `7 == i`. Six test kernels moved, all the respelling meant. It
was taken out again for two reasons.

- **The two comparison cases still fail,** also with their bodies written in the new spelling by hand. They are
  written out as the simplifier left them, and it did more than turn the test. In `window_at_one_token` the index
  of the tokens at token 0, `a < 3 ? 0 : a - 3` under `a in 0..4`, is folded to 0 and its load stands outside the
  loop, so the block is another block than the window at any token. In `select_written_the_other_way_round` the
  test `i + j < j + 2` is folded to `i < 2`, and a test of one coordinate and a number is not read as the test of
  two rows it came from. Both need what a value was before it was simplified at its place: the clamp read as its
  pieces (problem 5), and a test read by how far its sides are apart. The form cases of the same names fail
  earlier, where a guard becomes a range.
- **The form was not final for three generated kernels.** Which end of a range an equality is at was read from the
  side its coordinate stands on, and the spelling of a condition puts sides by its own rule (the innermost
  coordinate, and what stands in for a least or a quotient). Where the two disagree the test is turned twice and
  comes back as a bound it was not before. The reading that does not depend on a side: an equality at either end of
  its range is the bound (`7 <= i`, `i <= 0`), the step that writes a bound holding at one value as an equality goes,
  and the spelling of a condition alone says which side comes first. That moves every `0 == i` in the stored forms
  and the steps that read what an equality pins. Not built; it buys no failing case by itself.

The patch that was tried is kept outside the repository.

### Whole index expressions, not holes, 2026-12-27

The user: "I don't quite understand why do we keep using the approach with holes instead of just trying to relate
indexing expressions", and then **"Rebuild it. Replace the hole matching with expressions related by the solver."**

Today two values are candidates for one subroutine only where they are the same block once their integers are left
out, and the solver is asked about those integers and the coordinates outside. That first step asks for one shape,
not one computation: `i < 2` and `j < i + 7` are two blocks, and so are an index `0` and a clamp that is `0` at its
place. Several of the solver's candidates (a digit a place does not write, the whole hole less its number, a place
that is one row of another) mend that from the far side.

To build: a value with every index entry and every test left out is what two candidates have in common. Of each
entry the part over the value's own loops is the same at every place, and the rest, coordinates and number
together, is one column of the solver's table. An entry that is no sum, a clamp, is held by the decision: this
place's entry is the general one at the parameters found.

**Built.** Three parts.

*A value opened over what it reads.* Every integer of coordinates a value reads is a place where it reads the
outside alone, and where it adds the outside to the value's own loops what it adds is a place, coordinates and number
together. That was so for the entries of a load alone; now for the arguments of a call, the sides of a choice and
what a value computes from integers. A test of two integers is how far apart they are against nought: one sum, so
one place, and an equality takes the right less the left, as it is spelled. A place is written as a marked integer
and told by its node once the value is read, so it can stand anywhere, and the node is the one the numbering sets an
integer apart at: the nought, or the sum it is added in.

*The pairing is the solver's.* With every entry a place, two alike operands (`X[r] * X[s]`) have no order of their
own, and the order the statements stood in decided which place went with which. The numbering now says which
operands of a commutative node are alike once their integers are left out, and each value past the first has two of
them read one for the other where the solved table then has fewer parameters, or as many over a smaller box.

*A test is held to no cell.* The solver computes an argument from two parameters only where that stays, over the
whole box, among the values the places read: right for an entry, which reads a cell, and wrong for how far apart
the sides of a test are, which reads none. The table says which holes are tests, and those are not held so.

Four things stay arguments, since the numbering sets no integer apart there: the range of a loop, a constant, the
test of a branch, and a factor of a product. Each was found as a wrong value from the answer tests: a place there
was passed nothing. Nothing checks this but those tests: a place that no integer answers is dropped in silence, as a
dead load's always was.

Measured against the committed build `29f9715d4`:

| | Before | After |
| --- | --- | --- |
| Test kernels whose form changed | | 17 of 1,474 |
| Form, settle and answer nodes failing | 79 | 87: 8 more, none fewer |
| Wrong values among the answer tests | 0 | 0 |
| Comparison cases failing | 5 | 4 |
| The crate's other tests, and its case tests | pass | pass |
| Four pass files that lower kernels | 16 fail | the same 16 |
| The gated-delta kernel of the RTX 5090 golden | 24 s | 23 s |

The 8 nodes:

- `two_rows_of_a_block_swapped` and `two_rows_read_alike_far_on`, two nodes each. The stored forms hold a parameter
  that says which place, over two values, with `p1 - 4 * p0 + 4` in one and `124 * p0` and `132 * p0` in the other.
  The new forms have none: one subroutine called at `(p2, p3)` and at `(p3, p2)`, which is what the first case says
  in words, and one called at a row and 16 rows on. Better forms; the stored ones are to be restamped on the
  owner's word.
- `branches_of_a_select_at_a_stride`, three nodes. The same subroutine with its two parameters in the other order.
  The order follows what each parameter is to the value, a number of the value's content, and the content is
  spelled otherwise now. A restamp.
- One generated kernel (test seed 341) whose form is not final: read again, its parameters stand in another order.
  The first reading orders them while a test still reads two digits, and the form then folds the test to one.
  Order decided ahead of a fold is an older fault, met here once more.

The comparison cases: `sum_of_calls_at_a_number_and_at_a_coordinate` passes now. Four fail.

- `window_over_another_history` said two sums are apart, and they are one now: the window at token 2 over a
  history of 4 and the window at any token over a history of 3 are one subroutine with the length of the history
  one more parameter. That follows from the rule as it stands, an integer that differs is a parameter, and the
  verdict recorded what the shapes kept apart. **The owner's to decide:** one subroutine, or a stated reason to
  keep them two.
- `operands_in_another_order`: two parameters where one is stated.
- `select_written_the_other_way_round`: one test is an equality at the end of its range with its sides changed
  over and the other a bound. The spelling of a test, taken out above, is what it waits on.
- `window_at_one_token`: an entry folded to 0 at its place. To hold it by the decision the general entry has to
  be read at the parameters the solver found. Not built.

**Restamped on the owner's word, 2026-12-27** ("Restamp the three moved form cases, commit and push"): the three
cases hold the new forms, and the prose of `two_rows_read_alike_far_on` says the pairing. 80 nodes fail, the 79 and
the generated kernel.

None of the 79 nodes that failed before passes. The rebuild removes a way of reading, and the cases that fail are
held by other steps: the guard that becomes a range, the clamp, the two forms of a numbered range.

Not run: the whole suite, the lowering beyond four pass files, the goldens.

## Where the normal form is slow, 2026-12-27

The owner: "We likely won't be able to do the whole suite. We need to find slow parts." Measured on one kernel,
number 676 of the RTX 5090 golden: a whole gated-delta layer, 320 lines stored, 975 in its form here. It takes 22 s
at `68f3d25ef`. Timers around each step, since removed, gave how often a step runs and its own time.

| Step | Runs | Own time |
| --- | ---: | ---: |
| The value numbering of a body | 13,672 | 6.3 s |
| The roles of a body's buffers, a numbering and a sort of its keys | 447 | 2.2 s |
| A value read as a site, for the subroutine rule | 5,813 | 1.6 s |
| The digest of a body | 427 | 1.5 s |
| The simplifications and the placing of values | 682 | 1.4 s |
| Parts of a sum that are one reduction (before the fix below) | 3 | 8.0 s |
| The solver | 98,347 | 0.5 s |
| The decision | 7,268 | 0.4 s |

What it says:

- **The numbering is the cost.** With the sorting of its keys it is about 10 of the 17 s left after the fix. It is
  not slow once, at half a millisecond; it is run 13,672 times on a kernel of 320 lines, each time from nothing. The
  steps that ask most: the sharing of loops by sibling nests, run 7,267 times; the subroutine rule; the order of
  chains.
- **The subroutine rule reads each value alone.** 5,813 values, each opened over its own cone and that cone numbered,
  so the work grows with the square of the kernel. One numbering of a scope gives every value in it.
- **The operations of a body are formed 412 times** for the one kernel, each a round or two of the same steps.
- **The solver and the decision are not the cost here,** under a second together, though the solver is asked 98,347
  times.

**One fix, not committed.** The step that makes parts of a sum one reduction read every term of every sum as one
loop, the dear part, before asking whether any two terms could go together. The cheap test comes first now: two
parts go together only where they are taken as often and read the same buffers, which is told from the term as it
stands. 8.0 s became 2.9 s on this kernel, 22 s became 17 s, and no form of the 1,474 test kernels moves.

Not done: the same measurement on a whole golden program, where the import and the form gates spend their hours.

### More of the slow parts, 2026-12-27

The owner chose to number a scope once for the subroutine rule. Measured first: of 5,000 readings of a value on that
kernel 2,214 were computed and 704 were distinct. The same values are read again in each round of the normal form
and by each body that holds them, and each reading was kept only as long as the body it was asked of. So three
answers that are of a body alone are now kept for the process, and nothing about how a value is numbered changed:

- the reading of a value's cone, for the subroutine rule;
- the roles of a body's buffers;
- the key a sibling nest is ordered by.

The kernel takes 14 s, from 17 s. No form of the 1,474 test kernels moves and the crate's tests are as before, and
run in 13 s where they took 16 s. Not committed. Numbering a scope once was not done: it reaches into how values are
matched, which the plan of polyhedra replaces.

What is left on that kernel, by share: the roles of the whole kernel written out, asked by the step that makes parts
of a sum one reduction, a fifth; the normal form of each subroutine made, a quarter; the sorting of the numbering's
keys, a quarter, spread over all of it.

### What still asks the search, 2026-12-27

The owner: "Also clean up the holes code. I think we no longer need it." Nothing of it is dead yet: the compiler
warns of no unused part. The join of stores left it at `68f3d25ef`. These still ask:

| Who | What it asks |
| --- | --- |
| The rule for what is a subroutine | The values that are one block with their integers left out; the solver for their parameters; the solver again for each pairing of alike operands |
| Sibling nests that share loops | The solver, of two nests |
| A nest that goes on from another | The solver, of a store and a load |
| Copies in a row, and the roll | The integers of blocks of one skeleton, and the solver for how they move |
| Loops that are the digits of one number | The solver, of one sum |

It goes when these are moved, which is steps 2 to 4 of `plans/polyhedra.md`. The rule for what is a subroutine is
the largest and moves the most stored forms.

### The whole suite at `29f9715d4`, sorted, 2026-12-27

On the berserk VM, 48 workers. 895 failed, 10,088 passed, 5,878 skipped. Two form gates never ended (programs 432
and 433 of the RTX 5090 golden), and a rerun for the reasons left out the tests that go over a whole golden, which
take hours now. 853 failures have a reason:

| Pile | Tests | Mostly in |
| --- | ---: | --- |
| A stored kernel or its evidence is stale | 334 | the realization corpus, 314 |
| A test of what a form looks like | 137 | the tile fold, the split of divides, the cut's forks |
| The lowering refuses: a count of values, a missing name | 137 | the replay of golden files, integer operations, kept values |
| A form case: not final, or another spelling | 72 | the form cases |
| The lowering refuses: effects that are no output | 18 | |
| The lowering refuses: the body written out is too large | 16 | the roll of a recurrence |
| **A wrong value** | **14** | every spelling of the convolution, 10; the roll of a recurrence, 3; the order of stores, 1 |
| The lowering refuses: fusion cannot join a region | 7 | |
| Other | 117 | spread |
| A worker crashed | 1 | |

**The wrong values are still there at `ebf2215d5`,** and are older than this session: the convolution test gives them
on every saved build of this branch but the first, which fails it by its forms alone. Traced for one spelling, the
convolution written token by token and tap by tap, at two tokens: the kernel handed to the normal form holds two
subroutines under one name, which its own text refuses to print, and the form that comes out stores at both tokens
what the walk gives at the first: `stack[c, t] = call(3, c)`, with no `t`. Every stored cell of the second token is
wrong. The form, settle and answer tests do not see it: they give the normal form kernels with no subroutine of the
same name twice.

**Found and mended for 13 of the 14, not committed.** The owner: "find why a kernel holds two subroutines under one
name". The fault is in fusion's join of a region's loops, not in the normal form. One subroutine, the product of a
tap and its weight, is called once for each tap, bound to another buffer each time: one definition, several objects
of one name. The join turns each one's loads of a buffer another loop stores into a call of that loop. Each object
then holds other calls, and each kept the name. What follows reads them as one, the first for all, so every tap
read the first slot. Now the join gives each subroutine a name of its own wherever two it reaches share one; the
normal form writes them out and names what stays by its content, so those names hold only until then. A test of
the join holds it: one product bound to two stored buffers, which gave "two subroutines are named" before.

- The ten convolution tests and two of the three roll tests compute right values. The convolution tests still
  fail, by their forms: the spellings do not come to one kernel. The third roll test fails by its form too.
- Nothing else moves in the Loop IR tests or three fusion test files.

**One wrong value is left, and it is another fault.** Two loops that store the same cells of one buffer,
`b[j] = x[j]` and `b[7 - k] = y[k]`: the one given last must store last, and the normal form puts the two in an
order of its own whichever was given first. It does so on every saved build of this branch. On main such a kernel
was refused; the branch dropped that check and wrote the test to ask for the order given. Either the check comes
back, or two stores keep their order wherever they can store one cell, which is one question to the decision.

**The owner: "Keep their order."** Built, not committed. The order of a kernel's statements let two stores of one
buffer stand either way round, since a kernel stores each cell once. Now a store stands behind an earlier store of
the same buffer where the two may store one cell at one trip of the loops around them: some trips of the loops of
each give one cell. That is one test of whole-number sums over the two sets of trips, with each loop inside its
stated range, and they may wherever the decision does not say it fails everywhere. Entries that take no value in
common settle it with no decision.

- `b[j] = x[j]` and `b[7 - k] = y[k]` keep the order they were given, both ways round. The test passes, and the
  two orders are two reviewed answer kernels; the second failed before.
- Stores of other cells stay free: `B[k]` over `4..8` and `B[j]` over `0..4` are one form in either order, a third
  answer kernel. The first build of this read a loop over its whole axis and not its range, and moved seven test
  kernels for it; with the ranges read none of the 1,474 moves.
- A guard is not read: two stores of one cell under tests that exclude each other keep their order. Sound, and one
  form less than could be.
- The same 80 nodes fail, the crate's tests are as before, the Loop IR tests fail at 5 where they failed at 6, and
  the gated-delta kernel takes the same time.

So of the 14 tests with wrong values, 13 compute right values and none is known to compute a wrong one: the third
roll test fails by its form.

### Overnight, 2026-12-27: the suite, and a chain that no longer rolled

The owner: "Do the overnight session. Focus on fixing tests, crashes and performance issues. Try to make a PR green,
but don't introduce too many hacks and run a clean up agent periodically."

**The suite runs in 31 minutes** on the berserk VM (48 workers) once nothing hangs: 811 failed, 9,381 passed. Four
tests ran over 30 minutes and were killed.

**"Unpack" errors are not crashes.** They are tests that expect one seam or one step and find none. Searching the
branch's commits gave two causes:

- 022234f78 (the owner's word, the rule back to a key, the solver and the proof) removed the kept value of a step.
  The tests of it fail since. Not put back.
- 491bebf89 (the owner's word, the rules and conditions go) removed "a value two computations hold" and the order of
  making. Since then the chunked state update of the gated delta rule holds no recurrence: each state went into the
  subroutine of whatever read it, written out again in each, and no chain of steps was left to roll. The kernel
  written out doubled at every link: "the body written out takes over 256 statements", and tests killed at 30
  minutes.

**Mended, and it is a rule put back, so the owner should look at it.** A value that goes into more than one
computation is made a subroutine ahead of them (`read_beside`). It is the second clause of what a subroutine is
(AGENTS.md), and the fault it mends is in the present rule: the value was found as repeated work already, and was
made behind its readers, so it stood as a subroutine and as copies inside them. A value that goes into one
subroutine alone is still a part of it. And a chain among the statements is rolled ahead of the rule, or the walk
from a neutral value loses its first steps.

Measured on the 1,474 test kernels: 19 move. 17 are shorter, a copy inside a subroutine now a call; the nine form
cases that moved were all rewritten on this branch at "every box", and their new forms are nearer main's. The gated
delta kernel holds its two recurrences again. The simpler version, which does not read a part as its whole, moved 28
and made 10 longer: not taken.

Open on it: the first chunk of the gated delta kernel is written apart from the other three, where main folds the
four into one step, so the Tile lift does not read one step yet.

**The same night, later.** The suite at c6cc88670: 780 failed, 9,384 passed, in 16 minutes with a 15 minute
limit a test. A review agent read `read_beside` and found three holes, all mended: the one that goes first is told
by what goes into what, not by direct readers; a condition that reads a value counts as a reader; a set that was
refused is no subroutine to what reads it. No test kernel moves.

Four more causes, each found from a failing test, and each a consequence of "every box":

| Cause | Mended by |
| --- | --- |
| The select or sum that reads the copies of a kernel stands in the stored value's subroutine, where the fold of copies never looked | The fold reads each subroutine the kernel reaches too |
| Inside that subroutine nothing is repeated, so a value a loop of the kernel repeats was written in | The kernel's own repeated work is named first, under the kernel's loops, and the stored value's subroutine is made after, around calls of it |
| A choice among loads, repeated, was made a subroutine | A value that only loads is no repeated work, but where a store writes it |
| A loop cut into parts over ranges was never joined again: the join read whole loops only | The join reads a loop over a part of its axis |

Tried and not taken: reading the stored subroutine's parameters as the digits of one loop. It made 72 kernels
longer, and a row operand computed once ahead of its columns became a seam, which a test of the cut says it is not.

With these the gated delta kernel is 49 lines, one step for all four chunks, as on main plus the stored value's
subroutine. Of the form cases on main that moved, 14 now have main's count of subroutines and one more.

Still open, found tonight:

- **The cut reads the kernel through the stored value's subroutine.** A subroutine called inside it is not seen
  under the kernel's loops, so a value computed once a row counts as a seam. The cut needs the kernel with each
  stored value computed where it is stored, as it already takes the values of a step.
- **A loop in parts whose first part is the walk's start** (the first chunk of the gated delta rule beside its
  output) is not joined: three parts are one computation and the first is a constant, the step from a seed of zero.
- **A value that stands once and is read by two subroutines** is copied into both where no loop repeats it and no
  store writes it. The rule's text says it is a subroutine.
- **The roll of subroutines takes a shorter walk** than the roll of statements where a first step starts from the
  neutral value. Rolling the statements first avoids it and does not mend it.
- **A compile that imports every golden** lowers thousands of kernels through the normal form, and runs past 15
  minutes.

**The runs of the night, by pytest's own line** (48 workers, 15 minutes a test at most):

| Commit | Failed | Passed |
| --- | --- | --- |
| 086926c67 and the store order (the start) | 811 | 9,381 |
| c6cc88670, a value that goes into more than one computation | 780 | 9,384 |
| cfc70817f, the kernel's own repeated work named first | 731 | 9,461 |
| 3e4b29fc1, the cut and the join read stored values in place | 663 | 9,517 |

The message of 3e4b29fc1 says 656 failed, 9,500 passed and 715 before: those were read before the run ended and
are wrong. The table is right.

**What is left after the night, by cause** (663 failures at 3e4b29fc1):

| Tests | Cause | Whose call |
| --- | --- | --- |
| 352 | Stored kernels and evidence are stale: the realization corpus and the PTX corpus | A restamp, once the form holds |
| about 150 | Tests that read a kernel's statements, or assert a shape of the old form (47 expect a store in a loop apart; others expect nests where the form has one loop, or operations where a store's value is a subroutine) | Each needs its expectation rewritten to the branch's form |
| 37 | Seams: the cut finds one more or one fewer than a test says | See the row operand below |
| 14 | Fusion cannot join a region | A loop cut into parts by region stores one buffer twice, and the join reads one store a buffer |
| 11 | The Tile lift refuses a kernel's stores | The same parts: an output loop over a range has no output specification |
| 10 | Bodies whose form is not final when formed again | Sibling loops over a range that reads an outer loop |
| 7 | Killed at 15 minutes | Load: 48 workers each start a compile with a worker a core. Alone the same test takes 15 seconds |

Decisions that are the owner's, each found from a failing test:

- **A row operand: decided, 2026-12-27.** `O[i, j] = sigmoid(x[i]) * y[j]`. The owner: it does not matter, take this
  branch's decision. So a value a nest's columns repeat is a subroutine, as the case
  `row_sum_called_under_the_columns` says, and the row operand is a seam. The tests of the cut that say it is none
  are changed to expect it. The change that read the digits of one loop in order, outer first, is not taken; it
  stays unused on the local branch `prototype/digit-order-of-one-loop`.
- **A loop cut by region, joined: built, 2026-12-27** (the owner: make it readable to the Tile lift and the join,
  then restamp). See "A loop cut by region and its readers" below.
- **The kept value of a step** (removed at 022234f78): its tests still fail.

**A second review agent, on aca25b7bb, cfc70817f and 3e4b29fc1.** Applied: the alike operands of a value are taken from
the reading with buffers named, so a call bound to another buffer is not read for it either (the load check missed
calls); the trips of a ranged loop are counted by the count the crate has. Not applied, and small: three tests of "does
it compute" stand in three modules and disagree on a load rounded to a narrower type; the fold of copies turns an error
into "no copies"; the two passes of the rule could be one loop that admits the stored values once nothing else is made.
One of its fixes was applied and taken back: keeping a stored value's subroutine where something else calls it too. A
test says the opposite, a value the kernel stores and reads is computed once and is no seam, and four tests failed with
it.

**The first true run.** Until the last run my copies left `._` files on the VM (macOS `tar`), and the module of the
form cases did not load there: its 780 tests counted as 48 errors, in every run of the table above. With that
mended, at 3e0cdeff3: **726 failed, 10,199 passed, no errors.** The 75 form cases that fail there are the ones that
fail on the Mac, where the count is 86 with the settle and answer cases.

**The last run of the night, at 7c1e15eaf: 712 failed, 10,197 passed, no errors.**

**Tests of the old form.** Two files that check a kernel's text now read it written out with its one loop in its
digits, and name the loops as that reading does (`a0_d1` for `a1`): 12 tests pass again. That is the way to mend
most of the tests that read a kernel's statements. Four of them still fail, and for a reason worth the owner's eye:
a mask that compares two coordinates reads `9 * a0_d0 < 8 * a0_d0 + a0_d1` where main has `a0 + 1 <= a1`. The
test was written of the flat coordinate, and reading the loop in its digits does not take what both sides hold out
of it. An earlier note says such a spelling cost a kernel 2.5 times its speed.

### A loop cut by region and its readers, 2026-12-27

The region cut leaves a kernel that stores one buffer from several loops, each over a range of the cells. Two readers
refused it, and "fusion cannot join" had a second cause beside it.

- **Fusion's join.** The value of a buffer stored in parts is the choice among the values of the parts by the cell,
  each part called at the cell kept inside its own range (`stored_value` in the join). The cell is kept inside by a
  choice on the part's own tests, not by a minimum and a maximum: the reader is then cut exactly where the parts turn.
  With a minimum the cut came one cell early and left a select behind. Two form cases hold it
  (`buffer_stored_in_parts_read_by_another_kernel`, and the same in three parts, one of them one cell): the joined
  kernels give the form of the one kernel.
- **The Tile lift.** A part over a range that reads no loop around it is read as a loop over its own trips
  (`parts_over_their_trips`): `for a in 3..7` is `for a in 0..4` and what read `a` reads `a + 3`. The kernel is then
  one that stores a buffer from several loops, which the lift already takes (a concatenation). Nothing is added to the
  Tile IR. Such a kernel sweeps its parts in one block where their extents differ, so it is correct and may be slow:
  a grid for it is a cut along the parts, which is not built. A part whose range reads a loop around it is still
  refused.
- **The second cause of "fusion cannot join".** The join read a loop in the digits its reads name, and a store whose
  cells do not stand on those digits was refused: `x[a0 / 3840, a0 / 256 % 15]` stored to `[a0 / 65536, ...]`, a row
  of fifteen read into rows of 256. The join now reads the loop as it stands where the digits give no subroutine.
  This is the case of divisors that do not nest, and here it needs no answer: the store's own entries are digits of
  the loop.

**The whole suite with the two readers, on the VM: 696 failed, 10,218 passed, no errors** (712 and 10,197 before).
No test fails with "fusion cannot join" or with the Tile lift's refusal any more (15 and 11 before). The chunked gated
delta rule of the nested test joins through a buffer stored in parts and matches PyTorch to 2e-7. What those tests
meet next is counted elsewhere: seven more of a stale corpus case, three more that expect two recurrences and find
four. One staging test (`warp-dense-reshape-across-rows`) joins now and is offered no staged copy for the operand
read across rows: a question for the schedule space, open.

**The corpus restamp, 2026-12-27.** With the lift's refusal gone the restamp runs through: of 265 cases, 248 are
restamped and 17 are refused, none crashes. The suite after it, on the VM: **414 failed, 10,499 passed, no errors.**

The 17 refused cases stay red, as the corpus asks: each is a schedule the compiler no longer realizes.

- **10 lose their kernels.** The restamp drops every row, because no fresh kernel writes what the stored pieces wrote:
  the case pins a cut along a seam the new form does not have, or spells otherwise. `rmsnorm-gqa-b-cut`,
  `rmsnorm-qk-sdpa-composed-cut`, `gdn-conv-cut-inside-contraction`, `gdn-recurrence-join-shared-key`,
  `head-major-views-coop-reader`, `head-major-views-place-cut`, `nvfp4-gate-up-requant-full-projection-cut`,
  `nvfp4-gate-up-requant-place-cut`, `projection-value-read-past-tiled-root`, `recurrence-mma-tile-over-the-sweep`.
- **7 are not offered their schedule.** The kernel forms, and the schedule space does not offer the pinned tier for
  it: `sdpa-computed-value-cut-mma`, `fp4-tma-w4a4-two-channel-p2`, `gdn-conv-join-in-place-name` (its cut fork),
  `f32-computed-b-two-channels-sync-sm70`, `nvfp4-runtime-rows`, `nvfp4-unit-n`, `nvfp4-w4a4-packed-slab`.

What is left of the 414, by cause: about 200 tests of the old form (`test_fold_loop_stores` 47), 77 of the refused
cases above, 75 form cases, 39 seam or step counts, 9 answers, 8 killed at the limit under load.

### The tests of the old form, 2026-12-27

The owner: make the tests that read a kernel's statements read it written out. About 200 tests failed outside the
corpus, the form cases and the counts. Three agents and I went through them file by file under one rule: only how a
test reads a kernel may change (`LoopOp.written_out()`, `written_out`, `stored_values_in_place`), and a loop's name
in an expectation where the reading names it otherwise. No expected number, no mark, no weaker assertion. A test that
still fails is left red with its cause.

**The whole suite after it, on the VM: 294 failed, 10,615 passed** (414 and 10,499 before). 120 tests pass again,
about half by the reading and half by one fault the tests found.

**Mended by the reading: about 60 tests in 13 files.** `test_fold_loop_stores` 32 of 47 (its two-loop spelling is
the kernel written out), `test_loop_op` 13 (its helper returns the kernel written out), and one to three each in the
others.

**Faults of the compiler the tests found:**

- **The lift undid its own join of the free axes. Fixed, about 60 tests.** The kernel written out re-read its loop
  in digits every time a reader replaced its body, so the axis the lift had just joined (an `8 x 12` grid from
  `8 x 3 x 4`) was split back. That locks a kernel off the warp tier, left a row kernel with a thread a cell, and
  let a digit's name reach a kernel unbound (114 schedules of an expert slot program offered and refused). The
  digits are now read once, where the kernel is taken written out. An agent had renamed loops in seven files'
  expectations to match the split axes; with the fix the original names hold, and those renames are taken out. One
  corpus case is restamped for it (`softmax-pair-join-sm70`).
- **A narrowing store's rounding was not spelled. Fixed, 2026-12-27.** The pass that spells it read the kernel's
  own statements, found a call where it expects the accumulator, and skipped: a fused kernel added to an accumulator
  that should have been rounded to f16. The pass now reads the kernel written out. 3 tests, and 13 corpus cases
  whose kernels now round are restamped. No other pass under `loop/` reads a kernel's own statements this way.
- **A step that squares its state was read as affine. Fixed, 2026-12-27.** The reading looked up the state's next
  value among what the step's term exposes, did not find it, and took "not found" as "free of the state": it
  accepted any step, and so offered a split that would compute other values. The term exposes its body's last
  definition, which is no longer the state's next value. The reading now classes every value the step computes,
  and a value it does not find is not affine. 2 tests (`test_carry_split`). The same fix refuses a coefficient that
  varies with the kept cell.
**The whole suite after the two value faults, on the VM: 286 failed, 10,616 passed.** Of the 17 refused corpus
cases 16 are left: `sdpa-computed-value-cut-mma` realizes again with the rounding spelled. About six tests fail in
one run and pass in the next (a chunk rule's text, a moved keep's count, a form case's finality): they depend on an
order no run fixes, and are not counted as mended or broken by any change here.

- **A crash where a delta-rule walk is split. Fixed, 2026-12-27.** The owner: "The other open faults". A piece of a
  split is known by the window on its sliced loop. The step that writes a nest as one loop joined that loop with the
  loops around it, and the one loop has no window: the split fired again on its own probe, and again on that one's,
  until two pieces took one name. A loop over a window now stays whole in every join of loops, as it already did
  where a loop is read in its digits. The same cause made a split piece say it carries no partition. 3 tests
  (`test_carry_split`).
- **`nested-map`: one kernel, two identities. Fixed, 2026-12-27.** The two spellings differ in whether the store
  stands under the loop the fold walks. The nests are joined ahead of the rule, where that loop is no free nest in one
  spelling; the rule then names the fold and leaves a free nest of two loops, which nothing joined. The nests of what
  the rule leaves are joined too, and the kernel is read again. Both spellings are the kernel with the store's loops
  one loop. Only a real nest is read again there. Read on every kernel, the step did not settle on two made kernels
  (44 and 50 of the answers): they store two buffers along one loop in two orders, and the step turns the digits to
  one store's order ahead of the rule and to the other's after it. That it picks by the order of the statements is a
  fault of its own, not mended here. Two reviewed kernels of the answers give one answer now (46 and 50).
- **A pinned split of a traced row loop is not taken, and not refused. Open, and the owner's.** No split is offered,
  so a pin has nothing to refuse it. The reader of a walk expects a step with one choice of two branches, the new
  cells or the cell as it was. The step has three now: `new when row == r && col < r`, `S[r, col] when row == r`,
  `S[row, col] otherwise`. The middle branch reads, where it holds, the very cell the last one reads. The fold that
  made them one was among the select rules removed on 2026-12-22 at the owner's word (`487974f58`), and
  `simplify::decided` joins neighbours only where they bind one name. Putting it back is the owner's call: as one
  comparison of the two reads' indexes under the branch's test, asked of the decision of whole-number tests. 7 tests
  (`test_compose_walk`), the `AttributeError` among them. Checked by hand: the traced kernel written with the middle
  branch gone takes the form the reader reads. The step's result is then new cells or the cell as it was, so the
  reading of a seed (`seeds.rs`) fires, and the coefficients are loads of the input and no part of the state.
**The whole suite after these, on the VM: 278 failed, 10,622 passed** (286 and 10,616 before). Ten tests mended: the
three of the split, four of `nested-map`, two reviewed kernels of the answers and one of a kept value. No corpus case
went stale, so nothing is restamped. Two tests red in this run and green in the last are of those that flip between
runs (a recurrence inside the step of another, red in four of the last seven runs; the `built` stage of a refused
corpus case). New tests: the form case `window_on_a_loop_of_a_nest` and a group of the identity case
`one_kernel_or_two`, each red without its fix.

- **A half-precision state is kept in an f32 buffer.** 1 test. Open.

*What the new form does otherwise, for the owner to read:*

- **Chunks do not roll into one body.** A chunk loop holds a copy of its work per chunk, and the nested gated delta
  rule four copies of the rows' recurrence where two recurrences are expected. About 8 tests.
- **A recurrence kernel lifts with no grid:** the seed, the steps and the reader no longer share the batch loop.
  And a state takes more slots (2 for 1, 6 for 2). About 8 tests.
- **Seams:** the tests of the cut count other seams (a row's normalizing value is one more; two seams where a
  product was one over the wider box; no seam holds a select once a padded read is cut by range). About 40 tests.
  The two-channel contractions of gate and up are one-channel ones now. 4 tests.
- **`test_fold_loop_stores`:** three gated delta cases expect the store in a loop apart and the form does not put
  it there; two cases build other code from the two spellings. The sharing rule the proofs session relayed would
  turn this file's premise round.

### Third cleanup, 2026-12-27

The owner: "Rerun berserk, and while it's running do another cleanup pass". Not committed.

| Found | Done |
| --- | --- |
| A second ratio type and a second common divisor, written for the cover beside the solver's | The cover uses the solver's |
| A record of one field around each expression a cone passes | Gone: the expression stands as it is |
| The copying of a body so each node is its own, written again for the reading of places | One copy, which takes what to do at each expression |
| The entries of a cover called holes | Called entries |
| Loads had a reading of their own for the places of their index, beside the reading of every other integer | Gone: an entry of an index is read as every integer is, and a coordinate alone there is a place |

The last one moved one test kernel, and for the better: a recurrence called at step 1 by one value and at any step
by others was two subroutines, and is one now, called at 1. An argument of a call that is a coordinate alone was an
argument of the cone before and is a place now, as an entry of a load already was. The same 80 nodes fail, the
crate's tests are as before, and the change is 150 lines less than it adds.

Not done, and why: the two ways a subroutine's parameters are found (the cover for stores, the solver for values)
are still two, since the second goes only when the rule for what is a subroutine is moved; four greatest common
divisors stand in four modules, three of them older than this work.

## The exact-box check

Built 2026-12-26, in the solver's tests. It lists the cells the places of a table read, by going through every value
of every coordinate, and finds by search every set of edges they are an exact box by. The solver's answer is held to
that:

- At every cell, what a place passes lies inside the box, and each argument computed from it is what the place reads.
  This is the check that would have caught `X[8 * p0]` for `X[8 * p0 + a0]` had it been in the solver.
- Where the cells are an exact box, the solver's box has as many cells, and where every argument is a sum of whole
  multiples of the parameters, the parameters are the edges.
- The search confirms that no set of cells is an exact box by two sets of edges.

It runs on every decided table of the solver's test and all of them hold. Run once over every table the solver solves
for the 1,457 test kernels, 1,528 tables:

| | Tables |
| --- | --- |
| The cells are an exact box, and the solver's box is that box | 1,047 |
| The cells are no exact box, and the solver's box has as many cells | 194 |
| The cells are no exact box, and the solver's box is bigger (76 of one place, 51 of several) | 127 |
| The cells are an exact box, and the solver's box is bigger | 4 |
| Not listed: a coordinate whose range follows another, or more than 16,384 cells | 156 |

No answer reads another cell than its place does, and none passes a parameter outside its box. No set of cells had
two sets of edges.

The four where an exact box exists and the solver misses it are all one place whose arguments are no sums of its
loop, from generated kernels:

| The place reads | Loop | Cells | Exact box | Solver's box |
| --- | --- | --- | --- | --- |
| `c / 2`, `c / 3` | 6 | 4 | edges (1, 0) and (1, 1), 2 by 2 | 3 by 2 |
| `maximum(1, c)`, `c / 2` | 3 | 2 | edge (1, 1), 2 | 2 by 3 |
| `c`, `0 == d ? 0 : 3` | 2 by 2 | 4 | edges (1, 0) and (0, 3), 2 by 2 | 2 by 4 |
| `(c + 1) / 2`, `2 - c` | 2 | 2 | edge (-1, 1), 2 | 2 by 2 |

The first is the loop of 6 (Open 2): the cells it reads are a box of 4, smaller than the loop itself. The third is a
choice between two numbers read as a range of four values where it takes two. In all four the edge is a difference
of two arguments, or a step that is not 1, which is no candidate column today.

## A second measurement, and loops shared between nests

Reported 2026-12-26 by the session that runs the Lean proof, at the owner's request. Information, not decisions.
Checked here: the branch and the pull requests exist. Not checked here: its numbers and its proofs.

**The measurement.** Branch `claude/nf-cut-measure-1002b3`, cut from `0aab54bfa`, so it is without the cleanup. It
dumps every table the solver is asked and compares the solver's box with the cells read. It covers the form, settle
and answer tests as pytest runs them, kernel fusion included: 3,678 tables, where the check above saw 1,528 from the
normal form of each kernel alone.

| The cells read are | All | One place | Several places |
| --- | --- | --- | --- |
| One box, and the solver's box is that box | 2,243 | 1,771 | 472 |
| One box, the solver's is bigger | 32 | 25 | 7 |
| One box, the solver has other parameters | 30 | 30 | 0 |
| No one box, the solver's box has as many cells | 552 | 539 | 13 |
| No one box, the solver's box is bigger | 801 | 465 | 336 |
| No one box, the solver has no answer | 3 | 3 | 0 |

- It agrees with the check above where they overlap: `c / 2`, `c / 3` is in both. It finds more of the same kind, 32
  against 4, and 7 of them are tables of several places, which the check above did not meet. Those 7 are the ones to
  read first.
- The 30 with other parameters are boxes of as many cells along other edges, where an argument is a remainder or a
  quotient: `c % 8`, `(c + 4) % 8`, `c / 8` as loops of 8 and 3, where the cells are also 4 by 2 by 3. The check above
  passes these: it compares edges only where every argument is a sum of the parameters. Whether the loop's own trips
  or the cells' box is wanted there is the owner's.
- Where several places fill one box and are one subroutine today, 64 tables, the cells' box is the solver's box.
- Evidence for Open 3: in `box_of_three_rows_across_blocks` rows 1 and 63 are one subroutine and row 0 is its own.
  The three are alike as cells. The pair comes from the order they are met in.
- Two places read a common cell in 455 of the 828 tables of several places. A count of calls is not the union there.

**A rule that was tried and dropped** (PR #1742, open): cut the cells into boxes, largest box at the least cell first.
It splits whole loops, it depends on the order of the arguments, and it cuts a loop where a clamp turns. What that
session takes from it: the unit is the place, not the cell. A rule for places that fill no one box should join whole
places, never split one, and not read the order of the columns.

**Loops shared between nests** (PR #1743, merged). Merging loops of one key that stand in one body has one result,
whatever the order of merging, and a merge loses no nest. That holds where "the same loop" is an equivalence read off
each loop. Where it is a relation between two nests that is not transitive, two results exist, and that is proved
too. The solver is asked today which loops two sibling nests share at the positions of a buffer both touch: a relation
between two nests. Whether it is transitive in practice is not checked. Two more conditions: only loops directly in
one body merge, and the order of the stores inside one loop has to be free. A nest that reads what another stores is
not covered.

## Repeated work as a question, not a count

Proposed 2026-12-26 as the next problem, and the user: "Ok, proceed". Built, not committed.

A value was repeated work where the box of its parameters had fewer cells than its loops take trips. The count read
a range that follows another coordinate by its hull, a guard too wide and a named size at 2^30, and it depended on the
box the solver picked. Now: a value is repeated work where two different trips of the loops around it, as far in as
the innermost it reads, pass it the same arguments. That is a test of whole-number sums over the trips and the trips
again, and the decision says whether it holds somewhere (`presburger::somewhere`). No solver is asked.

- Of the decisions the form, settle and answer tests take, 86 differ, all the same way: repeated now, and not by the
  count. None goes the other way. `c / 2`, `c / 3` over 6 trips is repeated: trips 0 and 1 read one cell. So is
  `a1 - a0 - a2 + 4`, `a2` under `a1 in 0..a0 + 1`, at the trips (0, 0) and (1, 1). 17 of the 86 hold the generator's
  choice.
- Two forms move of the 1,457 test kernels, both reviewed kernels. Few move because every store is a subroutine
  already; the decision matters for a value that is not stored.
- One node more failed at first, 80 for 79: reviewed kernel 83, "a reduction that reads through a guard", whose
  form was not final. Traced on the user's word, and mended. The cause was not the decision. The kernel written out
  had two forms: a sum under a guard that shared its loop with another sum kept its guard, and the same sum in a loop
  of its own ran over the range the guard leaves. The form put the two sums in two subroutines, so read again from
  its own text the guard was a range, and the rule read another kernel. Now a loop of several reductions is asked as
  a loop for each where a guard bounds one of them, as the steps that walk a loop forwards and take one value out
  of it already ask (`reductions_apart`); those that walk alike are one loop again. Kernel 83 is final, and 79 nodes
  fail, the same as before the decision changed. One more form moved for it, in `read_under_demand`: a maximum under
  `p0 + 1 == a1` beside a minimum runs over `p0 + 1..2` in a loop of its own.
- The crate tests fail at the same four. The run time is about 5 percent more, within what the machine varies.

**Decided by the user, 2026-12-26: "At some outer value. Keep what is built: repeated if two trips agree
anywhere."** "Somewhere" also means at some value of the loops outside.
`1 == p ? a : 0` over two trips of `a` passes one number at both where `p` is not 1, and two where it is. It is called
repeated: at some `p` the work is done twice. The other reading, repeated only where two trips agree at every outer
value, is a question with two quantifiers, which the decision does not answer as it stands. A size that is a name is
read the same way: repeated where some size has two such trips.

## The decisions at every size below the bound

Reported 2026-12-26 by the session that runs the Lean proof, at the owner's request. Information, not decisions.
Checked here: the branch and its commit `6c880f992` exist. Not checked here: its numbers. It measured `203492bc0`,
before the simplifier's decision of tests and the consolidation.

No test kernel has a size that is a name, so about 3,200 were made of each kind from the tests' kernels: one loop as
`0..n of N` (bounded), and as `0..n` (the extent a name). Each was run at every size from 0 to N.

- **The values hold.** 28,921 pairs of a kernel and a size agree between body and form. None differs for a size.
- **The solver's answers hold.** 14,845 tables whose ranges follow a coordinate or a name, at 87,411 sizes: what a
  place passes lies in the box and reads the right cell at every one.
- **The decisions a count takes do not all hold.** Bounded, sizes from 2 up:

  | Decision | Taken | Right at every size | Right at the bound, wrong below | Wrong at the bound |
  | --- | --- | --- | --- | --- |
  | The calls of several places fill the box | 284 | 225 | 59 | 0 |
  | A value is repeated work (fewer cells than trips) | 2,994 | 2,816 | 158 | 20 |

  Stores of `0..n` beside `4..n + 4` fill 8 cells with 8 calls at 4, and 7 cells with 6 calls at 3. Of the 20 wrong at
  the bound, 17 read a range that follows another coordinate and count it by its hull: `a1 in 0..a0 + 1` under
  `a0 in 0..3` is counted as 9 trips where there are 6. The other 3 count a guarded argument too wide. The join of
  stores into one nest takes only loops with a number as extent, and cannot go wrong this way.
- **A size written as the extent is counted at 2^30**, the stand-in for a size nobody knows. The traced programs of
  the goldens write sizes so. Of 258 "fills" decisions 56 are wrong at every size held, 39 of them taken with no
  count at all; of 2,902 "repeats" decisions 130.
- **A wrong count costs another form, never a wrong value**: a subroutine is called inside its box and computes the
  right cell whether or not its calls fill it. So the form follows the bound: two sums share a subroutine with a
  bound of 8 and none with 3.
- In 375 decisions the right answer turns with the size, so no one answer is right. That session's reading: what is
  missing is a definition of "fills" and "repeated" for a named size, not a better count. The owner's.

Side findings: at size 0 the form of 138 kernels reads a cell the body does not, a load moved out of a loop that
takes no trip, with the same values; 17 made kernels did not finish the normal form in 30 s; the start of a range is
in no table, only its least value.

Two of these the decision of whole-number sums may now read exactly, and neither is tried: a range that follows
another coordinate, which it holds as a constraint and not by its hull, and a guarded argument's values.

## A normal form of one coordinate, and a decision of the owner

Reported 2026-12-26 by the session that runs the Lean proof. Checked here: the two pull requests exist. Not checked:
the proofs.

The owner asked that session whether a standard theory could stand in for the decision written by hand in
`expr/presburger.rs`, and decided to put the theory in place first and build the algorithm after. Proved so far, for
an expression of one loop variable: numbers, the variable, sums, multiples, quotients and remainders by a positive
number, a least, a greatest, and choices by tests.

- **With no size** (PR #1745, a draft). Past a threshold such an expression is a straight line on each residue class
  of a period, both computed from the expression. So two expressions are equal at every value exactly when they agree
  below a bound of threshold and periods, and a test holds everywhere exactly when it does below its own: decided by
  evaluating at a bounded number of points, with no prover. Every expression has one normal form, and two are equal
  exactly when their forms are. Its build checks `2 * ((1 <= x ? x : 0) / 2) + x % 2` is `x`, and
  `1 == x % 2 || 1 != x` holds at every `x`: the two the simplifier here missed. The form as computed is no
  algorithm to copy: a clamp at 4,096 stores 4,098 values. The test by values is practical as it stands.
- **On a range** (PR #1746, a draft). The form of a function on `0..n` is the one that fits it there with the fewest
  stored values, then the least period: exactly one, and two functions agree on the range exactly when their forms
  are one. A clamp that never bites on the range has the form of its operand, and a choice whose test holds all over
  it the form of its first side: properties of the form, not rewrite rules.
- **Decided by the owner, 2026-12-26: "Digits come first. Keep the rule; quotients and remainders of a box come from
  the box lemma."** On a loop that wraps exactly twice, fewest stored values reads `x % 4` on `0..8` as `x` ahead of
  4 and `x - 4` from 4 on. So where the cells of a nest fill a box, the box lemma fixes its edges, and a quotient and
  a remainder that are those edges come from the box. The form on a range is for what is left: a clamp, a choice, an
  irregular index.

Limits: one variable. An expression of two coordinates (`(i + j) / 2`, `minimum(i, j)`) and a test over several
joined by `||` still need a decision procedure, which is what `expr/presburger.rs` is. Where the two meet is not
settled: the decision here says whether a test is constant and whether two sums are equal, over any number of
coordinates, and gives no form.

## A normal form of several coordinates, and what is left for the decision

Reported 2026-12-26 by the session that runs the Lean proof. Checked here: the pull request exists. Not checked: the
proofs.

PR #1747, a draft, on top of the one-coordinate results. A comparison, a least or a greatest is mixed where its two
sides together read two coordinates or more.

- **An expression that is a sum of one part for each coordinate** (`8 * i + k`, `i / 2 + j`) has one normal form, the
  number at the origin and the one-coordinate form of each part. Two that split are equal exactly when they agree on
  the axes, so the cost is the sum of the one-coordinate bounds and not their product. Both must split:
  `(i + j) / 2` and `i / 2 + j / 2` agree on the axes and differ at (1, 1).
- **An expression with nothing mixed** is fixed by its values on a grid that does not grow with the sizes: in each
  coordinate, its threshold and two periods. So equality, and whether it splits, are exact there with no prover. A
  quotient of a sum is inside this: `(i + 4 * j) / 4` is `i / 4 + j` and splits; `(i + j) / 2` does not.
- **On a box of ranges** a function that splits has one normal form, the form of each part on its range.
- **The limit, proved:** `minimum(i, j)` has no threshold and period in one coordinate that serve every value of the
  other, and does not split. A mixed comparison, a choice by `j <= i`, a clamp of a sum of two coordinates are
  outside, and still need a decision procedure.

That session's reading: what is left for `presburger::decided` is the mixed comparison. It is measuring, on the
branch `claude/nf-cut-measure-1002b3`, every question `decided` is asked at `b16e4a2c7`, sorted into these three
levels with the time each takes, and holding the answers by values to the decision's for the first two. That
measurement is also a check of the decision written here, by a method that shares none of its code.

Unchanged and the owner's: digits come first, and quotients and remainders of a box come from the box lemma. Not
proved: that the two never disagree.

## What the decision is asked, and repeated work by coordinate

From the Lean session, 2026-12-27, sent at the owner's request. Information; which design follows is the owner's.

**Measured** on `c667c78c2`, which is before the two readings of `29f9715d4` (the quotients of one sum each by the
next, a choice written twice once). Branch `claude/nf-cut-measure-1002b3`, commit `72e7f2ace`, `measure/QUESTIONS.md`.
Every call of the decision was recorded on the form, settle and answer tests and on 416 programs of the RTX 5090
golden lowered afresh.

- In 414 real programs there are 18,972 distinct questions and 16.7 s of decision, 1.7 percent of the lowering.
  14,934 of them are repeated work, and that is 91.5 percent of the decision's time. A comparison of two different
  coordinates is asked 138 times.
- Programs 127 and 128, attention of an image encoder with rotary positions, are left out of that: there the
  decision is 97 percent of the lowering, 190.7 s of 195.7 s in 128. The ten slowest questions are all repeated
  work of 128, 3 to 12 s each, with choices one inside the other over one coordinate, and often the coordinate
  itself among the arguments. Whether the second reading of `29f9715d4` already ends these is not measured.
- The arguments of repeated work are simple taken one by one: each reads one coordinate in 9,005 questions,
  several with no comparison between them in 5,067, and none compares two. 862 stand under a range that follows
  another coordinate, and 1,637 read a named size.
- The decision was held to values on 22,958 questions and none is contradicted; 276 answers made false were found.
- 23 of 439 programs did not lower on that tip: 11 with "the body written out takes over 256 statements for each
  statement of the kernel", 5 with "fusion cannot join the region", 7 stopped for time. The same without the
  record. The run on berserk has to be read beside this.

**Proved** (PR #1749, `proofs/NormalForm/Work.lean`, `OneToOne.lean`): repeated work needs no variable taken twice.

- On a box, two trips pass the same arguments exactly where the trips pass fewer distinct tuples than there are
  trips (`work_by_count`).
- Where each argument reads the coordinates of one group, work repeats exactly where it repeats inside some group
  (`work_by_groups`). A coordinate no argument reads, over two trips or more, repeats (`work_free_coordinate`).
- One coordinate does not repeat exactly where it can be computed back from its arguments: where one of them is
  the coordinate, a line of it, its quotient with its remainder, or a chain of its digits (`coordinate_line`,
  `coordinate_quotient`, `coordinate_digits`). Otherwise its values over its range say (`coordinate_by_values`).
- Arguments that are sums of coordinates repeat exactly where a whole-number vector, not nought and shorter than
  the ranges, is sent to nought by every one (`work_of_sums`).
- Where nothing repeats on a box, nothing repeats on a part of it (`work_inside`). So under a range that follows
  another coordinate "does not repeat on the box" concludes, and "repeats on the box" does not.

Not covered: a quotient or remainder of a sum of several coordinates where the digits do not fit, a short listing
for one coordinate from its period alone, and a range whose size is a name. Also proved (PR #1748): a conjunction of
comparisons of two coordinates and a number is decided by its cycles, and a nest whose ranges read outer loops is
such a system.

**What it offers the solver.** The question that costs most can be answered by grouping the coordinates by the
arguments that read them and looking at each group alone, with no elimination. The decision would be left the few
questions that compare two coordinates, 138 in 414 programs, which is where a bound on its work would rarely bite.
Not built. The Lean session is answering every recorded question of repeated work by these steps and comparing.

## Repeated work by parts on real questions, and places compared with no search

From the Lean session, 2026-12-27, sent at the owner's request. Information.

**The direction, relayed and then confirmed.** The Lean session reports the owner's words that the hole approach
is dead for them ("it occasionally explodes and it is very hard to make it well behaved"), and that the direction is
to prove that indexing expressions define the same sets of cells, or can be connected for fusion, without finding a
box by search. Asked here whether that is theirs, the owner: **"Yes, plan it. Write a plan to compare and join
places by their columns, with no box search."** A plan of boxes compared by their columns was written and reviewed by the
Lean session, and the owner then chose otherwise: **"Let's work with polyhedra. I think we can lift all expression to
affine."** The plan is `plans/polyhedra.md`; the plan of boxes is gone, and what its review taught is kept there.

**Measured on `ea5fba3f5`** (branch `claude/nf-cut-measure-1002b3`, commit `7b77af0eb`, `measure/REPEATS.md`): every
recorded question of repeated work answered by the theorems of PR #1749 and compared with the decision.

| | Questions | Answered by parts | Contradicted |
| --- | ---: | ---: | ---: |
| Form, settle and answer tests | 2,277 | 96.9% | 0 |
| 414 real programs | 15,024 | 97.0% | 0 |
| Programs 127 and 128 | 383 | 95.8% | 0 |

- 38.1 percent of the real questions are a loop the value does not read at all: repeated by definition, and 54
  percent of the decision's time on repeated work.
- The facts alone, nothing listed, answer 78.1 percent of the questions in 38 ms where the decision takes 3,020 ms.
- The 18.9 percent that need a list are far slower by a list than by the decision, 360 s against 1.0 s, nearly all
  of it lists that end in "does not repeat" over a large box. The typical one is `128 * (a1 / 384) + a16` beside
  `a1 / 128` and `a1 % 128`. PR #1750 proves that shape needs no list; the run did not use it.
- Left out, 457 questions: 354 under a range that follows another coordinate, where the decision says "repeats"
  and the parts conclude only "does not repeat"; 103 over a box too large to list.

**Two numbers about this branch from the same run.** Programs 127 and 128 lower in 10.6 s each on `ea5fba3f5`, up
from 4.3 s on the tip before, and the rise is not in repeated work: the pairing asks the solver once more for each
swap it tries, which is where to look first. On `c667c78c2` the same two took 186 s and 196 s, so the two readings
of `29f9715d4` ended that. 23 of 439 programs still do not lower, the same ones.

**Proved since** (drafts):

- PR #1750: an argument that is a flat sum of parts that fit under their weights (`D * a + b`, `b` below `D`) is
  replaced by its parts, one argument each, and work repeats with the one exactly when with the others. A check
  from bounds says the parts fit, with no trip listed.
- PR #1751: a function of one coordinate with no threshold and period `L` is a line in `x / L` on each class of
  `x % L`. Digits do not make every such expression a whole-number sum: `(x + 3) / 8` leaves a table.
- PR #1752: a place is the ranges of its loops, a corner and a column for each coordinate. Two proper places read
  the same cells exactly where their canonical spellings are equal, and then one map between their trips joins
  them, a renaming with some coordinates reversed. Two places are one box end to end, by one more edge of two
  (which place, as an edge), interleaved, or as a row at equal steps, and where they share no point those are the
  only ways. A reader loads only cells its writer stores exactly where the writer's trip is a whole-number sum of
  the reader's, there is one such tie, and it says which loops the two may share. Every answer is a comparison of
  columns or the solution of a linear system. Outside it: three or more places that are no row at equal steps, an
  index over digits before it is read in its digits, index maps that are no whole-number sums, and ranges that
  read another loop.

## Answers from the Lean session

Asked 2026-12-26 at the owner's request, six questions. What is proved in Lean, what is only argued, what is refuted.
Nothing here is decided.

1. **The box lemma.** Proved for the corner that is least with the first entry most significant. One set of edges up
   to sign, whatever the corner, follows from it in two lines. The check's convention, an edge and its negative as
   one, is that invariant. Its corner must break ties by the other entries, which it does.
2. **Stores that fill a box by count.** Argued, the pigeonhole argument: as many trips as cells and each cell stored
   once give every cell stored once. It needs one function from parameters to cell for all the stores, the value
   stored one function of the parameters too, "each cell once" over all the stores together, and no load of those
   cells between the stores.
3. **Calls that fill a box.** The count is refuted: two places that both pass rows 0 to 3 of a box of 8 rows are 8
   calls for 8 cells, and half the box is never passed. The exact condition is the union. Where each place passes a
   range for each parameter it needs no listing: inclusion and exclusion over the places, or the box cut at every
   place's end points.
4. **One place whose arguments are no sums.** The arguments themselves are one form for every spelling, and may hold
   cells no call reads. The exact box of the cells is one form, proved, where the cells are a box. The loops as
   written are not one form. `c % 8`, `(c + 4) % 8`, `c / 8` is also a box in the space of the arguments, edges
   (1, 1, 0) by 4, (4, -4, 0) by 2 and (0, 0, 1) by 3; "8 by 3" is a box in the space of the loop. Which space to
   stand in is a decision. "Fewer distinct cells than trips" is the same for every spelling only when both counts are
   read off the meaning; read so, `c / 2`, `c / 3` is repeated work.
5. **Places that fill no one box.** No rule can always join something, ignore the order of the columns and have one
   result: the cells (0, 0), (1, 0), (0, 1) show it. Corrected by that session later: such a rule joins neither pair
   that holds (0, 0), and may still join the third pair, (1, 0) and (0, 1), which is a box along (1, -1) and which the
   swap of columns maps to itself. In general, where a permutation of the columns maps the cells to themselves, a
   group is joined exactly when its image is. Joining only where all the places fill one box has one result
   and never chooses. The largest set that fills a box has one result only because it refuses on ties. The least edge
   first reads the order of the columns, or has ties. All of them take the places as given, and a place can depend
   on the spelling.
6. **Sharing loops.** A loop of one nest that is like two loops of another is the proved case of two results. It is
   mended by comparing only loops at one depth, which makes the result follow the storage order. Among loops at one
   depth the relation is still not transitive, and merging to a fixed point reaches its closure, where every loop of a
   class has one extent and the trips agree along every path. Pairing leftover loops by extent is an equivalence only
   if the count runs over all the loops of the nest, and only at one depth. For a nest that reads what another
   stores, the largest sharing is not one result; the smallest example is three loops of 4, `S[i] = X[i]`,
   `T[i] = load S[3 - i]`, `U[i] = Y[i]`, where the third may join either. Sharing from the outermost inwards, up to
   the first loop where a load would come ahead of its store, has one result for two nests; for three it needs a
   fixed order of the nests.

Four of these are proved in Lean since (PR #1744, a draft): the corollary of 1, edges up to sign whatever the corner;
the pigeonhole of 2, which needs nothing more, while one function for every store and no load between the stores stay
assumptions of the join; the limit of 5 as corrected; and for 6, that the depths two nests may share are a prefix, so
stopping at the first loop that is not legal finds them. Still only argued: the covering test for calls of 3, and the
closure of 6.

## A note from the Lean session, 2026-12-27: one rule

Information the proofs session sent at the owner's word. Nothing in it is a decision, and nothing here is built on
it yet. Its marks are kept: LEAN is checked by the build there, JUDGED is read from records, MINE is that session's
view.

- **The one rule** (LEAN, `claude/nf-lean-core`, 29 statements). The form is read off what a description says, never
  off how it was written: guess a description, check that it says exactly the given thing, take the first guess
  that does. A missed guess costs a longer form, never a second form. For the code (MINE): every branch of the
  normalizer is a question about the set, or the table of terms, answered exactly. It can still break in three
  places: a check given up on a budget, the fallback "as written" when no guess checks, and a guess that reads the
  parts a set came in.
- **Short cuts, not rules.** Repeated work is one emptiness question (the arguments are one-to-one on the trips).
  "Parts make up the guess" is three: a part outside, two parts that overlap, something missing. The count answers
  one of them where sizes are known. A box in an unknown direction is read off the set from its least cells.
  Measured there on this branch at `c752a603d`: the decision answered all 15,024 recorded questions, and repeated
  work is about 1% of lowering, so no short cut for it is earned by time.
- **Not to build on:** ranges that follow another loop, guards, deeper nests, the cut into full nests. No measured
  join has such a part.
- **The 37 known two-form cases** (JUDGED): 19 a step that looked at the spelling (4 open: the two taps of a window,
  `0..3 of 8` against `0..3`, two sets of cells), 11 the table of terms decides and the code does not read it off
  the table (4 open), 5 need a decision (4 open: `fold_beside_store`, a form that goes back and forth,
  `ring_of_a_state_and_three_values`, `step_and_value_that_wait_under_shared_loops`), 2 other
  (`divisors_that_do_not_nest`, a form that follows the bound of a named size).
- **A missing test: added, 2026-12-27** (the owner: add it). `expr/presburger.rs` had three tests, a table of
  hand-written rows and two on polyhedra, and none held its answers to listed values. The new one asks 3,015 tests
  (3,000 random, to depth three, and fifteen of the written rows at small sizes) over 108 points, each three ways:
  everywhere or nowhere, somewhere, and where the tests ahead failed; and 3,000 polyhedra inside the box. Every
  answer is what the listing tells, a `None` only where the test holds at some points and fails at others. It
  found no fault. It fails when the procedure is broken on purpose: nine places were tried, in the reading of a
  comparison, a quotient and a bound, and in the solver (the divisor check, the floor of a bound, the dark shadow,
  the search between the shadows), and every one that changes an answer is caught. Not covered: numbers large
  enough to outgrow the arithmetic, more than three coordinates, and questions recorded from real programs.
- **The owner's, not taken:** what "for a named size" means (all sizes, large ones, or from a stated least size);
  the rule for which nests share loops; whether a stored cell is read as a cell or as its value.
- **Results that would go** if the proofs are cut to the small theory: `Work`, `Flat`, `Digits`, `Cover`, `Stairs`,
  `Deeper`, `Levels`, `Cut`. This plan cites `Work.lean` (#1749) for repeated work, and the polyhedra plan cites the
  cover and the count (#1754), the directions (#1755) and the deeper nests (#1757). No code cites a proof.

## A second note from the Lean session, 2026-12-27: sharing by levels

Relayed by the proofs session, not said to this session by the owner. Nothing on this branch is changed for it until
he confirms it here.

- **Relayed as the owner's decision: sharing is by levels.** Two nests with the same loop share it when they are on
  one level. A load never lowers the level, a load that forbids sharing raises it by one, and each nest takes the
  least level. A sum shares a loop like anything else, with no exception for a fold. In review there as #1761.
- **What it would change here.** `fold_beside_store` is one nest. The form in
  `step_and_value_that_wait_under_shared_loops.loop` keeps a loop of its own for the sum over `K`, and by the rule
  that sum goes into the loop that stores `K`. And the tests of a fold beside a store
  (`tests/compiler/ir/tile/test_fold_loop_stores.py`) assert that the normal form keeps the store in a loop apart:
  under the rule the one-loop spelling is the form, and the lift's reading of the two as loops beside each other
  stays what the term takes.
- **Picked there under his instruction, for him to overrule:** a stored cell is read as its value, so loading a cell
  back and passing the value on are one computation; a form for a named size is guessed at large sizes and checked
  at every size from 1, with no least size in a form; the proofs are cut to the small theory, about 150 results go.
- **Stale in the note:** it says the test of the decision against listed values is still missing. It was added
  today (above).

## A third note from the Lean session, 2026-12-27: the clamp stays in the index

Relayed by the proofs session, not said to this session by the owner. Nothing on this branch is changed for it until
he confirms it here.

- **Relayed as the owner's decision: "Keep the clamp in the index".** Where an index, or an end of a range, is a
  clamp of whole-number sums, the form keeps one loop and writes the clamp. It does not cut the loop where the clamp
  bends. Cutting is a scheduler's choice: the form joins and a scheduler only splits.
- **His reason, as relayed.** A clamp is an optimum over one polyhedron (`max(x, 0)` is the least `m` with `m >= x`
  and `m >= 0`), so its value is the kind of question the readers already ask. A `min` in an upper end of a range or
  a `max` in a lower end is two conditions that hold together, and the trips stay one convex set. Where the exact
  value is needed the decision resolves it by cases: the pieces move into the procedure and out of the form. Argued
  there, not in Lean yet.
- **What it would change here.** It takes the region cut out of the normal form (the prototype of 2026-12-25), and
  with it what was built today for its readers: the join of a buffer stored in parts, the lift's reading of a part
  as a loop over its own trips, and the two form cases `buffer_stored_in_parts_read_by_another_kernel` and
  `buffer_stored_in_three_parts_read_by_another_kernel`, whose forms would be one loop with the clamp. The form of
  `ring_of_a_state_and_three_values` cuts its steps in two ranges for `min(t, 2)` and would be one range. The form
  cases that cut a padded read where its test turns go the same way. Inside a sum the clamp can still go by the fold
  of copies: `sum over i of X[min(i, 3)]` holds a multiple of `X[3]`.
- **What it would mend for free.** The kernel in parts that sweeps in one block, the part whose range reads a loop
  around it that the lift refuses, and the seam a padded read lost when it was cut by range.

## A fourth note from the Lean session, 2026-12-27: the normal form as a straight line

Relayed, and a proposal until the owner confirms it here. Nothing is changed for it. The owner there: "Straight line:
I write the reader order as a plan for replacing the rounds; you confirm it there", and on its open points: "Open
questions seem unimportant. Pick some decision."

The plan is `plans/straight-line.md` in the proofs session's worktree, not copied here. Normalization stops rewriting
a body in rounds: it reads what the kernel stores once, builds a description (the kinds of the stored values, the
nests of the stores, the loops of a sum, names, clamps kept, shared loops by levels), and writes the body once. Both
faults of the rounds fixed today (a nest the rule leaves, a step that turns a loop's digits each round) are of the
class it removes.

What this session answered, all taken into the plan:

- Kinds come ahead of nests: two parts of a buffer are one loop only where they store one kind of value.
- A description must carry a loop's window, what a loop was told, types, a load under a test, and order where order
  is the meaning. The terms are a graph and no trip is listed.
- The switch re-keys every kernel once, and the readings other passes take exist from the first switch.
- Whether two values are one kind is sometimes a question for the decision. The middle branch of a traced row
  scatter is the example, and it is the pin fault above.
- "The most cells first" was withdrawn: a named size breaks it, and no count decides a form.
- The first step is small: the meaning with kinds and the nests of the stores, run beside the rounds, comparing only
  the loops around each store.

Picked by the proofs session under the owner's instruction there, each for his word here: the order of a name's
coordinates (the innermost place each has in any load of the name, outermost first); the cells 0, 2, 3, 5 as one nest
of sides 2 and 3; a limit of the decision that is met is an error, raised and counted; a description is dropped
where another is right on every cell it is right on, and a cell two are right on goes to the one with the lesser
least cell; a guess may run a law backwards and is then checked; the line is built as far as its first count. Waiting
with them: sharing by levels, "Keep the clamp in the index", "All of the kind", "Named sizes can't be 0".

**Its trials, the same day, on small kernels and not proved.** Three things moved:

- **Recurrences are not found by naming.** Nine kernels, none read as a recurrence. With three mends two cases come
  out as recorded, one with other loops, and the ring fails. The roll stays a reader of its own, after the names.
- **Two picks changed.** No guess runs a law backwards: it turned `5 * X[0]` into a loop of additions. A value that a
  stored cell holds is loaded from that cell, so an output is no copy of a name. And a nest goes into another only
  where the other is right at all its cells; a cell alone never leaves its nest.
- **The padded convolution is not one loop in every case.** Repeated edge with weights: one nest, the clamp in the
  index. Repeated edge with no weights: the border apart. Zeros: refused by the reader today. A history and new rows,
  as `test_one_form_per_computation` traces it: two nests, cut where the window leaves the history.

Of the form cases it ran, three give the recorded form (`padded_read_cut_where_its_test_turns`,
`padded_row_beside_the_row_shifted`, `read_in_a_window_that_always_takes_a_trip`) and five do not
(`two_taps_of_a_window_as_one_sum`, `two_taps_summed`, `two_taps_of_two_outputs`, `window_at_one_token`, and the two
with recurrences). The proofs session's own reading: stop proving shapes, and let the first count here say which
mends matter.

## The first count of the straight line, 2026-12-27

The owner: "Start the straight line. Confirm the proofs' list; build its first step beside today's code and count
agreement". The plan is `plans/straight-line.md`, taken in from the proofs session's worktree. With this the relayed
decisions stand as decided: sharing by levels with a sum sharing like anything else, "Keep the clamp in the index",
"All of the kind", "Named sizes can't be 0", and the proofs session's eight picks. Nothing of them is built into the
normal form yet.

**Built:** `normalize/stores.rs`, `nests_of_stores`. It takes the kernel written out and gives the nests of its
stores: a loop for each coordinate of the buffer, the range of each over the coordinates ahead of it. A store's index
is solved for its loops coordinate by coordinate. What a cell holds is the store's value written at the cell, as a
text, and stores of one buffer with one such text that stand in a row along one coordinate are one nest. No step of
the normal form calls it.

**Counted:** the reader on a kernel, against the same reader on the kernel's normal form with no joining, which is
the loops around today's stores.

| Kernels | Agree | Agree, a store not read | Fewer nests | More nests | Today's form not read |
| --- | ---: | ---: | ---: | ---: | ---: |
| Form cases, 446 spellings | 419 | 12 | 13 | 2 | 0 |
| Settles, 19 | 17 | 0 | 0 | 1 | 1 |
| Corpus, 270 stored kernels | 255 | 11 | 4 | 0 | 0 |
| RTX 5090 and H100 goldens, 1,980 stored kernels | 1,904 | 67 | 3 | 0 | 6 |

The goldens' kernels are 38 parts of 40: two parts were still on slow kernels after 12 minutes. A stored kernel is
already a normal form, main's for the goldens and this branch's for the corpus, so there the count says how the
reader takes a form and not how it takes a trace.

What the count says:

- **One reading from every spelling.** Of the 95 form cases with several spellings the reader gives one reading in
  all 95, and today's form in 94: `two_taps_of_a_window_as_one_sum` is three loops from one spelling and one loop from
  the other today, and one loop from both by the reader.
- **Every "fewer nests" is a loop today's form cuts by region** and the reader keeps whole, in all 20: a padded
  read, a choice of two in an index, a buffer stored in parts, the seed of a state beside its steps, a linear's output
  in two halves. This is "Keep the clamp in the index" seen from the stores.
- **Every "more nests" is a chain of steps that is no recurrence yet** (3): each step is a kind of its own until
  the roll. The proofs session found the same.
- **A store under a test is the main thing not read:** 125 stores of the goldens' kernels, counted once on each side
  above as 252 lines (a cache's next keys and values, a scatter, a copy of moved pages). Every one stores at an index
  that is a loaded value, under the bound on that value. The plan's list did not name it, and does now. Then a store a loop repeats at one
  cell (a launched state), and a coordinate the loops leave gaps in.
- **Six kernels of the goldens have a form today that the reader does not read** and a stored form that it does:
  today's form stores `rotated` in three parts at indexes that are no sum of the loops.

What this first step is not, so that the count is read rightly:

- The kind is the cheap yes alone, one text at the cell. No question goes to the decision.
- Parts are joined only in a row along one coordinate. The three questions of the plan (a part outside, two that
  meet, something missing) are not asked.
- The kernel written out is the first layer of today's form, which joins some parts itself.

## The second and third counts of the straight line, 2026-12-27

The owner: "Do these steps in order, then stop: 2. Names beside today's code: which values are named, over what,
compared the same way. 3. Levels beside today's code: which statements share which loop, and their order". Step 4,
reading the counts and keeping, changing or dropping the plan, is his and is not taken here.

**Built:** `normalize/names.rs` (`names_of_values`, and `subroutines_of_form` for today's side) and
`normalize/levels.rs` (`loops_of_stores`, and `loops_of_form`). Both stand on the store reader's solving of loops from
coordinates (`stores.rs`, `solve`), which now also takes several loops taken once each as one coordinate over their
sum, and lets a range span every trip of a loop the row does not read. No step of the normal form calls either.

**The naming rule is this session's reading**, sent to the proofs session as five questions that were not answered
before the count: a value is a statement that computes, never a load alone or a number; it is named where two
statements read it (`shared`), or where a reader's coordinates give a loop that the value's leave open, so that one
value serves several trips (`name`); a reader read once and not named passes its places on; the update of a
reduction stands where its total does; a stored value is not named, since its buffer is its name; every value of one
kind is one name; the coordinates are what the value reads of its loops, each entry of an index as the sum of loops
in it, falling back to the loops themselves where those sums leave gaps.

| Names | Kernels | Agree | Agree but for a shared value | Other |
| --- | ---: | ---: | ---: | ---: |
| Form cases, spellings | 446 | 307 | 22 | 117 |
| Corpus, stored kernels | 270 | 152 | 2 | 116 |
| RTX 5090 and H100 goldens, stored kernels | 2,000 | 779 | 45 | 1,176 |

| Shared loops | Kernels | Agree | Today's form shares more | The reader has fewer loops | Shared another way | Not read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Form cases, spellings | 446 | 403 | 13 | 11 | 7 | 12 |
| Corpus, stored kernels | 270 | 249 | 6 | 3 | 1 | 11 |
| RTX 5090 and H100 goldens, stored kernels | 2,060 | 1,760 | 218 | 5 | 3 | 74 |

The goldens were counted for seven minutes a reading in 40 parts; two or three parts were cut short on slow
kernels each time, which is why the totals differ. The stores reader, counted again after the shared work: 1,980 of
2,060 agree, as before. Each reader gives one reading from every spelling in all 95 form cases with several.

**What the names count says.** The two rules are far apart on real kernels, and for reasons that are decisions:

- **Today's form names a state, the reader has none** (40 form spellings, 44 golden kernels): no roll, as known.
- **The reader names a value that serves several trips and today's form computes it where it is read** (34 form
  spellings name a value where today's form names none; 219 golden kernels where the reader has every name of
  today's and more). A constant sum read under two loops, a row's statistic, a weight scaled once: today's form
  repeats the work in each trip and leaves it to a later cut, as the fusion rule says. The reader names it.
- **Today's form names a value at one place** (21 form spellings, 96 golden kernels where the reader names
  nothing): the owner's "Every box" of this plan. The reader's rule names nothing that stands once.
- **`shared`, a value two statements read at its own trips** (22 form spellings and 45 golden kernels agree but for
  these): `acc * sigmoid(acc)`, a sum two outputs read. Today's form computes it once inside one subroutine. Whether
  that is a name is the third question put to the proofs session.
- **Other boxes** (10 form spellings, 67 corpus and 716 golden kernels): today's parameters are digits and
  arguments chosen for the smallest box (`2 x 1088 x 8 x 16`); the reader's coordinates are whole (`16 x 17408`),
  and a triangle is a range over the coordinate ahead (`c2 in 0..c1 + 1`) where today's box is square. And a kind is
  told by its text here, so values that differ by a number in an index are several names where today's form has one
  over one more parameter.

**The proofs session's answers, after the count.** The five questions came back the same day, checked against the
Lean reader on small kernels. The reading above matches the rule, with three things to carry into step 4:

- **A value read twice inside one term is a name** where it computes and the laws keep it: `v * v` and
  `(v + 1) * (v * 2)` name `v`; `v + v` does not, since a sum merges equal operands; and a `v` that dissolves into
  what holds it (a product inside a product, a sum inside a sum) is not there to count. So the `shared` values are
  names by the line's rule, and the kernels that agree but for them are differences: 22 form spellings, 45 golden
  kernels.
- **A coordinate is the index of the loaded cell, not the sum of loops in it.** `X[i + k + 2]` is a name over
  `2..8`, and `X[2 * (i + k)]` keeps its step. The reader here drops the number and the common factor, so its boxes
  start at nought and have no step. It names the same values; the ranges differ.
- **A kind whose cells do not read as a nest is not named** and stays written out, and so does one whose naming
  would turn some operands of a sum into loads and leave others. The reader here says "not read" for the first and
  does not test the second.

**What the levels count says.**

- **Where the reader has fewer loops, today's form cuts a loop by region** and the reader keeps it whole, as in
  the first count.
- **Where today's form shares more, it walks a buffer's coordinates in another order, or in digits, to share a
  loop with another store** (218 golden kernels, 11%): `view_4` stored under loops of 256 then 4 where its buffer
  is 4 by 256, or a store over 2,048 read as 16 by 128 beside one that is 16 by 128. The reader takes the loops
  around a store to be the coordinates of its buffer in their order, as the plan says, and so shares a loop only
  where the outer coordinates are the same. On these kernels that is less fusion than today's form has, which
  the rule "fusion is maximal" does not allow. This is the main thing the third count found.
- **The order in a trip is not counted.** Levels fix an order only along a load, which today's form has to keep in
  any case, and stores on one level have no order to compare.

## The counts read, 2026-12-27

The owner: "Do step 4, then stop: Read the counts and decide to keep, change or drop the plan". The reading and the
decision are in `plans/straight-line.md`, "The counts read": the plan is kept and changed. The design stands, the
writer and the switch wait, and the next steps are the order of the axes, the cut by region out of today's form,
and names counted again.

For it the golden kernels with other names were split by the cells of their boxes: 60 are the same boxes cut into
other coordinates; in 280 the reader has every box of today's and more; and 587 fit neither way, of which in 261 a
box of today's is a whole multiple of one of the reader's, in 300 boxes are multiples of one another both ways, and
22 hold a triangle. So most of that class is the reader telling a kind by its text, and not a decision.

## Step 5 of the straight line: one order of the axes, 2026-12-27

The owner: "Do these steps in order, then stop: 5. Try one order of axes in the shared-loops reader and count again.
6. Take the cut by region out of today's normal form. 7. Fix the names reader's three limits and count on fresh
lowerings".

**Built**, in `levels.rs` (`items`): a nest takes its loops in the one order of the kernel's axes. An axis is a
class of buffer coordinates the indexes tie; a coordinate a load reads in digits is cut in them, and so is every
coordinate of its class, and a load at a sum that is the digits of one number cuts the place it loads and ties
each digit. An axis stands outside another where every nest that has the second has the first, and where a range
of the second reads the first; else by the lesser coordinate of a buffer in the order of the buffers' roles.

**The proposal alone was not enough.** With ties by indexes only, 20 of the 218 golden kernels came back. The rest
share loops that no index ties: a store of `T x 16 x 512` beside two of `T x 512`, each loading its own buffer.
Today's form puts the loop of 512 outside the loop of 16 to share it. So loops no index ties are one axis too where
they take the same range, the nests taken in the order of their buffers' roles and a loop of a nest being the first
axis of its range the nest does not have yet. That is a pairing by position, a choice, and not a tie.

| Shared loops, with the order of the axes | Kernels | Agree | Before |
| --- | ---: | ---: | ---: |
| Form cases, spellings | 446 | 410 | 403 |
| Corpus, stored kernels | 270 | 251 | 249 |
| RTX 5090 and H100 goldens, stored kernels | 2,060 | 1,948 | 1,760 |

Of the 218 golden kernels where today's form shared more, 205 agree now, 8 still share less and 5 have as many
loops shared another way. **17 kernels that agreed are lost:** 8 with as many loops shared another way (two loops of
one range in one nest, paired with another nest's the wrong way round), 6 where the reader has more loops, 3 where
it has fewer. The step's bar was that none is lost, so it is not met: the pairing by position is where it fails.
Every spelling of a form case still gives one reading, in all 95.

**The roles of the buffers do follow the loops, in 4 form cases of 95.** The order of a kernel's buffers by role,
read off the kernel written out, differs between spellings in `divisors_that_do_not_nest`,
`loops_one_reduction_folds_over`, `step_and_value_that_wait_under_shared_loops` and
`two_taps_of_a_window_as_one_sum`. So the tie-break rests on an order that a spelling can move. No reading of those
four cases moved with it here, but nothing forbids it.

## Step 6 of the straight line: the cut by region out of the normal form, 2026-12-27

**Done.** The step that cut a loop where a choice in an index of its body turns is gone from the normal form
(`normalize_uncached`), with what only it used in `regions.rs`, which keeps the reading of a loop's range (475 lines
to 190). A choice, a minimum or a maximum of coordinates in an index stays in the index. The join of a buffer
stored in parts and the lift's reading of a part as a loop over its own trips, built on the cut the same morning,
are gone too: after the removal no form case and no corpus kernel has a normal form that stores under a loop over a
part. The form of an index (`IndexForm`) takes a sum kept between two numbers, a clamp on both sides, which a
recorded form now holds.

Four form cases stated the cut as their decision and state the clamp now: `choice_of_two_in_an_index`,
`sum_beside_one_that_reads_the_state`, and the two of a buffer stored in parts, renamed
`read_kept_inside_its_buffer_joined_with_its_reader` and `read_kept_inside_at_both_ends_joined_with_its_reader`.
Each gives one form from every spelling, joined kernels included.

**Measured.** Form, settle and answer cases: 83 failed of 1,499 (84 before), none newly red. The whole suite on the
VM: 278 failed, 10,658 passed (278 and 10,622 before). Mended: a padded read stored at the promotion of its
branches, the seam the cut had taken; a pick that cuts the steps of a kernel with a grid; a reviewed kernel of the
answers. A seam inside a cut reduction was green in that run alone and is red on the same code run by itself, so
it was not mended. One corpus case restamped (`recurrence-step-convolution`); the 16 refused
cases are the same 16.

**What it broke.** `test_two_tiles_over_the_sweep_take_fragments_of_their_own`: a walk of four steps whose state
update reads its operands at `16 * (a3 < 3 ? a3 : 2) + a6`, the last step kept inside. Under the cut the loop of the
steps stood in two parts with plain indexes, and both products took a tensor-core tile. With the clamp in the index
the pinned tiles are not taken, and not refused: the kernel lowers with no `mma` at all. So a product whose operand
is read through a clamp takes no tensor-core tile today, and a schedule that cuts a loop by region, which the
decision leaves to the schedule, does not exist yet. One test; no corpus case lost its rows to it.

Two more tests are red in this run and were green in the last: a kept value's barrier, red in five of the seven
runs before, and a pinned row on forked workers, which passes when run alone.

## Step 7 of the straight line: the names counted again, 2026-12-27

**The three limits of the names reader, mended.**

- **A kind is told with the numbers of its indexes apart.** Each number a load adds to an entry of its index is
  left out of the kind's text. Values that differ by those numbers alone are one kind, and a coordinate more of the
  name where the numbers step by one amount from each value to the next: the sums of rows `64 * a` and
  `64 * a + 1` are one name over the block and two rows.
- **A coordinate is the index of the cell loaded.** Its range is taken by what the index takes the sum of loops
  by, from the number the index adds: `X[i + k + 2]` is a name over `2..8`, and `X[64 * a]` over `0..449 by 64`.
- **A kind whose cells are no nest is given no name,** and is said: rows 0, 1 and 3 of a block step by no one
  amount. The second refusal of the proofs' reader, a naming that would make some operands of one sum loads and
  leave others, is not built.
- **Counted on a fresh lowering** of the RTX 5090 golden's 439 programs, by the gate's own lowering
  (`test_normal_form_is_final`), in place of the goldens' stored forms: 467 kernels, each once, in 12 minutes with
  two parts of 44 cut short.

| Names, after the mends | Kernels | Agree | The same boxes by their cells | Other |
| --- | ---: | ---: | ---: | ---: |
| Form cases, spellings | 446 | 305 | 4 | 137 |
| Corpus, stored kernels | 270 | 152 | 8 | 110 |
| A fresh lowering of the RTX 5090 golden's programs | 467 | 156 | 10 | 301 |

Against today's form with the cut by region out. Every spelling of a form case gives one reading, in all 95.

**What it says: the mends did not close the gap, because the gap is not the reader's.** On the fresh lowering the
two rules agree on a third of the kernels, as they did on the stored forms. Of the 301 that differ: 226 have boxes
that fit neither way (in 217 of them a box of one is a whole multiple of a box of the other), 34 where the reader
has every box of today's and more, 13 where it names a value and today's form names none, 13 where today's has
more, 12 where today's form names a value and the reader none, and 3 that agree but for a value two statements read.

Read box by box, the 226 are two rules naming different values of one kernel:

- **Today's box holds a loop the reader's does not.** `16` against `16 x cache_tokens`: the reader names the value
  that is the same at every token, and today's subroutine is the value around it, with the token a parameter.
- **The reader has one name where today's form has several subroutines of a part each.** One box of 31,457,280
  cells against four of 7,864,320: four values that differ by a number in an index are one name over one
  coordinate more for the reader, and four subroutines today.
- **The reader names small values that serve a loop** beside the large one (three of 3,840 cells, two of 2,048),
  which today's form computes inside the large subroutine.

So stage 4 does have a verdict now: it is a different rule and not a different spelling of today's. Taking it
re-keys two thirds of the kernels with a subroutine and changes which values a cut can store. That is a decision
about the form, not a thing a count can settle.

## Two faults found while checking the proofs session's notes, 2026-12-27

Neither is fixed. Both were on the branch before today's steps.

**A wrong value: a loop that stores a buffer and loads a fixed cell of it is run in another order.** `reads_back`
says a loop reads its own store back only where a load of the stored buffer reads the loop's coordinate at the
store's place. A load at a fixed cell is not seen, so the loop counts as one whose trips may be taken in any order,
and the normal form turns it. Run statement by statement, with a load reading what was stored before it:

```
for i in 0..4:                   as written : 1001, 1008, 1015, 1022
  x = load B[0]                  normal form: 1001, 1009, 1016, 1023
  y = load X[3 - i]
  v = x + y
  B[3 - i] = v
```

The loop walks from the end, so `B[0]` is stored last and every trip reads it as it was. The normal form walks from
the start, stores `B[0]` first, and the other trips read the new value. The same with a nest stored in another
order than its loops, reading `B[1, 0]`. The answer tests cannot see it: their runner gives a load a number made
from the buffer's name and the place, and never what the kernel stored (`tests/compiler/forms/kernels.py`, `Run`).
Whether a lowering writes such a kernel is not known. Found by the proofs session's read-only audit of the passes,
confirmed here.

What has to be kept, as the proofs session put it after the run: the edge runs from the loads to the store. A load
ahead of its cell's store reads the cell as it came in, which is an input of the kernel, and the store of a cell
has to stand behind every load of what the cell held before. The level rule as proved has only the other edge, a
load behind the store whose value it reads. So the question `reads_back` should ask is one emptiness question: is
there a trip that loads a cell which another trip stores, and which of the two comes first as written. And the test
that is missing, to add before the mend, is a runner that gives a load what the kernel stored there.

**An identity that follows the names of the buffers.** A sum of six products around a hexagon,
`X1*X2 + X2*X3 + X3*X4 + X4*X5 + X5*X6 + X6*X1`, and the same hexagon with its inputs under other names have two
identities. The hexagon and two triangles have two as well, which is right. Every input of the hexagon is used
alike, so their roles tie, and what breaks the tie reads a name. A measured row of one spelling is then no evidence
for the other. The proofs session's test, run here.

## The walk reader merged, 2026-12-27

The owner: "Review the walk fix. Read the other branch's change, run its tests and the suite, then merge it here if
sound". Merged from `claude/nf-passes-audit-7e376d` (`bd1739104`) as `eac6197e7`.

**What it is.** A reader of a state's step, `normalize/states.rs` (`state_step`): the cells a step changes, each a
test and the value stored, and the loads of the state that still find its seed. A branch keeps its cells where it
loads the cell it stores, one step back, wherever it is taken, which is asked of the decision of whole-number tests.
So the three-branch step of a traced row loop is the walk it always was, with no select rule put back into the
normal form. The walk reader uses it. A `REDUCE` pin that asks for a split where the step allows none raises why,
and a question the decision leaves open is an error of its own (`NotTold`). The normal form is untouched and no
kernel is re-keyed.

**This closes the pin that was not taken and not refused,** open since the first three faults: 7 tests
(`test_compose_walk`).

**Read and run here.** The reader errs to the safe side: a branch whose value is no plain load of the state counts
as changed, and a load is said to find the seed only where no earlier step can have changed its cell. A pin on a
kernel that carries a state and is no walk raised nothing before and raises now. Crate tests 206 of 207. The whole
suite on the VM: 266 failed, 10,650 passed (278 and 10,658 before; the count of skipped tests moves by about 30
between runs). Nothing broke: the one test red in this run and green in the last fails the same way on the code
before the merge.

**Not in it:** the wrong value of a loop that loads a fixed cell of a buffer it stores, and the identity that
follows names. Its plan, `plans/passes-read-the-description.md`, came with it; its later steps are not started.

## Relayed: an overhaul on this branch, 2026-12-27

From the proofs session, as the owner's words to it. None of it is confirmed here, and nothing is changed for it.

- "Everything should be reworked to use new fingerprint and the new normalization algorithm. Complete overhaul. Run
  an agent to identiy and delete all the code that will be replaced first. Then rebuild from clean slate."
- "Solver Fixes session should carry out the rebuild. In the same prototype/subroutine-three-steps branch."
- A session, `nf-clean-slate`, on a branch cut from `d3819253f`, writes `plans/clean-slate.md` and deletes what goes,
  each entry point left as a name that says it is not built. Its draft pull request against this branch waits for
  the owner's word.
- His answers to six points, as relayed: a test of a kernel outside the theory may be marked as an expected
  failure for now ("xfail outlier tests, we'll resolve later"), which is an exception to this repository's rule and
  needs his word here; a collision of fingerprints is "low risk", with a way to see one; a schedule's keys keep
  their format and the hex of a site is the fingerprint of what the site computes; names: "full restamp, refit and
  rebuild"; the simplifier of expressions stays as it is; done is "green CI".
- Open with him: which sizes a fingerprint is taken at, and how loops no index ties are paired. The proofs: a
  fingerprint cannot be taken with smaller loops; only some of the stored cells may be skipped.

**Confirmed by the owner here, 2026-12-27:** "Yes, rebuild here. Merge the deletion when its pull request is ready,
then rebuild from its worklist". So the rebuild is this session's, on this branch. His answers to the six points
stand as relayed, but for the marking of tests of kernels outside the theory, which goes against the repository's
rule and waits for his word here.

**The last commit with the old normal form whole is `399c18741`** (its code is the merge `eac6197e7`). A copy of
that tree with its built extensions is kept on the VM as `~/emmy-old`, and `~/scr/old_run.py SCRIPT` runs a script
against it in place of the installed tree, so every count of the rebuild can be taken beside the old code.

**The deletion is not pushed yet:** no branch and no pull request against this branch on 2026-12-27. Nothing is
merged.

## Open

These are the user's to decide.

1. **Places that do not fill a box.** A loop beside one cell, cells in no line, offsets in no progression. Three ways:
   the arguments as parameters, as before (`X[p0] * Y[p1]` over 8 by 8 for 9 calls, every index one that is read); the
   row and "which place" (16 cells, 7 of them unread, where `X[c + 3]` runs to row 10, past what any call reads);
   or no one subroutine. The user, 2026-12-26: "I would say No subroutine, but not sure what the consequences would
   be." Tried in the working tree, in `outline_matched`: values at several places are one subroutine only where their
   calls are at least as many as the cells of its box. What it comes to:
   - The two kernels come out written out: the product in its loop and the one beside it, and three products.
   - Seven form cases lose a subroutine: `box_of_three_rows_across_blocks`, `call_past_the_rows_read`,
     `copies_at_uneven_steps_stay_apart`, `one_buffer_read_backwards`, `two_taps_with_one_test`,
     `value_at_a_row_in_two_digits`, and `sum_beside_one_that_reads_the_state`. Four of them say they hold the
     decision "a value at one place is a call of the value at any place"; that decision then holds only where the
     calls fill the box. Two cases that failed pass: `half_of_a_row_beside_the_row` and reviewed kernel 83, whose form
     was not final.
   - No work is computed twice for it: places that fill no box share no cell. What is lost is one text for code that
     is alike. A reader that needs every operation writes a subroutine out in any case.
   - Every box a subroutine has is then one its calls fill, as a nest's is. The range check and the question of unread
     cells have nothing left to decide for several places, and could go.
   - The test counts calls against cells. Calls that meet at one cell could hide a hole elsewhere; it is not the exact
     union.
   - The user, 2026-12-26: "Can we extract boxes into subroutines?" Built on top of the trial: where all the places
     of a group fill no box, the first two that fill one are its calls, and the others are read again. Two loops over
     rows 0 to 7 and 8 to 15 beside one stray cell give one subroutine over 16 rows, called by both loops, and the
     stray cell written out. No form case moved for it. One place alone is still no subroutine unless a loop repeats
     it: in the user's own example the loop of 8 fills its box alone, and making that a subroutine would make one of
     the value of every loop in every kernel.
   - The user, 2026-12-26: "Yes, every box. Make one place a subroutine too, and measure how many forms move." Built
     in the working tree: what a store of the kernel writes is a subroutine over the box of its cells, at one place
     too. The example comes out as `sub s(p0 in 0..8)` called in the loop and `sub s()` for the cell beside it.
     Measured on the 420 bodies of the form cases, against the trial before it:

     | | Two places or more | Every box |
     | --- | --- | --- |
     | Bodies with a subroutine | 129 | 352 |
     | Subroutines in all | 204 | 518 |
     | Bodies with no form | 1 | 1 |
     | Forms not final | 0 | 1 |
     | Cases whose spellings give two forms | 6 | 6 |
     | Kernel identities that move | | 292 of 420 |
     | Form cases that differ from their stored form | 35 | 218 of 312 |

     The forms are sound: the 193 cases that move are stored forms to restamp. Faults beside that: six kernels of the
     answer tests have a form that is not final and one is refused, none stores other numbers, and four nodes of the
     kernel fusion cases fail with "a fusion subroutine must define its result". The cost is the identities: seven
     kernels in ten are re-keyed, so the goldens and the realization corpus restamp and their rows lose their
     measurements until a card records them again. Not run: the crate tests, the lowering, the corpus, the goldens.
   - **Decided by the user, 2026-12-26: every box.** "Keep it, fix the 4 fusion failures, then restamp the form
     cases." Done in the working tree, not committed:
     - The four fusion failures were two cases that already failed at the tip: a stored value of the coordinates
       alone (`c = (8 * a + b) / 8`) became a subroutine whose body, over parameters, was a copy of one. A value is a
       subroutine at its one place only where it reads a buffer.
     - Twelve more cases failed at the kernel fusion level in the test's own helper, which read a kernel's loads off
       its statements and found none inside the subroutines it calls. It reads them off the kernel written out now.
     - 183 form cases are restamped: every case that passed before this change. The 51 that failed before it are left
       as they were.
     - What is red after it, beyond those 51: `fold_an_inner_loop_goes_on_with` and seven kernels of the answer
       tests, whose form is another once it is written out and formed again; and three tests of the crate.
       `a_normal_form_has_the_identity_of_its_body` fails: a body and its normal form have two identities.
       `loads_that_differ_in_an_integer_stand_in_the_order_of_their_indices` fails: two spellings of one product give
       a call that names its buffers in two orders. `a_chain_of_literals_settles_at_any_length` fails: a
       `maximum(x, x)` inside a subroutine is not made `x`. These three are faults to mend before a commit.
     - Not run: the lowering, the realization corpus, the goldens. Two folds over one loop that shared it, each stored,
       are two subroutines now, each with its loop and its load; a reader that writes the kernel out shares them again.
2. **The loop of 6: the one loop with two quotients, or a nest with one.** And which split where two hold.
3. **Which places go together where they do not all fill one box.** Today the first two that fill a box, in the order
   they stand. A rule that reads the cells alone is needed for one form.

## Steps

In the order I would take them. Each is measured the same way: the form cases against the tip, the crate tests, and
the dump of tables with the comparison of boxes.

1. Commit what is built above.
2. The two taps (problem 5): an entry in pieces as its pieces and the bound of its test.
3. **What an entry adds is always a hole.** A value is read with a hole for what each index entry adds to its own
   coordinates, whether that is a number, an expression of the outer loops, or nothing. `X[8 * i + k]` and `X[k + 16]`
   are then one table. It stands in for the rule that put a value at each integer of a coordinate, for the offset
   kind. Expected to bring back some of the 7 cases that rule held.
4. **An entry left over as a quotient.** Where the parameters are found from the entries that are affine and fill the
   box, an entry that is no sum of them is asked as a quotient of one: the divisor is how many trips it holds one
   value for. Covers the loop of 6 written out.
5. **The search without groups.** Walk the candidate columns from the fewest values, and keep one that is no
   whole-number sum of those kept, by exact elimination. Keep the range check and the clamps as they are. Compare
   every table's answer with today's before it replaces the search.
6. **A nest that reads its own stores back.** Its store and its load as two places of one table, as two nests are
   asked today. For the 11 cases of a state kept in a buffer.
7. **A clamp.** Not planned. The loop is cut where the choice turns, and each piece fits.

Not for the solver: which of several nested repeated values names the repeated work (8 cases). That is no question
about places.
