# The proof that one computation has one normal form

A Lean 4 project, apart from the Python package and the Rust crates. It proves that a kernel of a small opset, the one a
dense transformer layer needs, has exactly one normal form. Beside that it proves what the normalizer needs to know
about loops: when two places read the same cells, when sibling loops are one loop, when a value is computed twice, and
so on.

The proofs are about a model, not about the code. The normal form here is the easiest one to prove unique, and is not
the form `emmy-ir` writes. What the two share is the opset and the laws that make two terms equal. So the proofs say
which kernels are one computation, and do not say that the normalizer gives them one form.

Read "What a kernel computes" for the main result. For one question about a loop or an index, start at the table below.

## Which theorem answers which question

A *place* is a load or a store in a nest: the range of each loop, and the cell at each trip. It is *proper* when every
loop takes a trip and the multiples of the loops with two trips or more are linearly independent. A nest is *full* when
every trip of the outer loops has a trip inside it. A *whole-number sum* is a number plus a whole multiple of each
coordinate. Sizes are numbers: only the small theory (`Core`) speaks of a size that is a name.

| Question | Answer | It assumes |
| --- | --- | --- |
| **Kernels** | | |
| Do two kernels compute the same thing? | `uniqueness_by_laws`, `uniqueness` | Well-formed kernels of the opset below |
| Has a kernel a normal form, and how many? | `existence` | The same |
| Which nests of loops say what a kernel stores? | `nested_says` | A nested form was found |
| When is a nested form found? | `nested_finds`; with digits `inDigits_finds` | The cells are nests, and the loads tell the loops of each reduction apart |
| Is anything in this form computed twice? | `names_once`; no form is lost by naming: `names_keep` | A form with names was found, and the kind of the term was not refused |
| When are the digits of a range a nest? | `digits_level` | The range starts at 0 |
| Does a clamp in an index change a form without one? | `inClamps_keeps`: no | A form with sums was found |
| **An index or a test of loops** | | |
| Are two expressions equal? One loop | `formula_by_values`, `form_unique`; on a range `range_unique` | Nothing more |
| The same, several loops | `same_by_grid`; `same_by_axes`, `box_form_unique` | No comparison of two loops; both are sums of one part for each loop |
| Is this test always true? One loop | `test_by_values`; on a range `range_test` | Nothing more |
| The same, comparing two loops | `test_decided`, `implies_iff` | Each comparison is `x - y <= c`, also those of the ranges |
| What is an index in the digits of its loop? | `digit_table`, `digit_least` | It compares nothing |
| What is a quotient or a remainder of a flat index? | `flat_quotient`, `flat_remainder`, `flat_digit` | Each part but the first is below its range |
| Where does a clamp turn, and what is it there? | `bent_trips`, `coarsest_unique`, `threshold_pieces` | It reads one loop |
| **Repeated work** | | |
| Is this value repeated work? | `work_by_groups`, `work_by_coordinates` | The trips are a box |
| The same, for whole-number sums | `work_of_sums`, `work_two_weights`, `work_independent` | The trips are a box |
| The same, for a flat index | `work_flat_index`, `flat_parts` | The parts fit their ranges |
| May an argument be replaced by its digits? | `together_work`, `flat_together`, `written_together` | The parts fit their ranges |
| **Places** | | |
| Are these two places the same cells? | `same_cells`, and the loops by `same_cells_link` | Both proper |
| The same cells, equally often? | `same_reads_times` | Proper but for loops the cell does not read |
| Are these two places one place? | `box_only`, `one_nest` | Proper. For the first: the same sides, no shared cell |
| Which trip of the writer stored what this trip loads? | `tie_check`, `tie_solved` | A proper writer; a reader whose loops take a trip |
| May these loops be shared? | `share_back`, `share_ahead`, `legal_depths`; with a clamp `bent_share` | The equations of the tie are solved |
| **Sibling loops** | | |
| Are these sibling loops one loop? Boxes | `cover_one_loop`; in any direction `one_nest` | Independent columns, no shared cell |
| The same, a range reads the loop around it | `stairs_box`, `stairs_fill`; in any direction `stairs_one_nest` | Two loops, no shared trip |
| The same, any depth | `loops_fill`; with empty ranges `loops_join` | Full nests; for the second only the multiples of `Loops.CanCut` |
| Are these cells one box, and which? | `nest_decides`, `nest_finds` | A finite list of cells |
| Do two of them share a trip? | `trip_boxes_meet`, `stairs_meet`, `nests_meet`, `loops_meet` | For the last: the multiples 0, 1 and -1, or the outer loops are listed |
| How many trips has a nest? | `trip_box_count`, `stairs_count`, `loops_count` | For the last: no start past its stop |
| What is the most a sum reaches in a nest? | `loops_far`, `loops_ends`; is any range empty: `loops_long` | A full nest |
| Do two nests pass the same points? | `nest_unique`; full nests `loops_form` | For the first: ranges of the kind `x - y <= c` |
| How is a set that is no box cut into boxes? | `cut_unique` | A finite set |
| **Sharing** | | |
| Does the order in which loops are shared matter? | `merge_one_result`, `relation_two_results` | "The same loop" is read off each loop alone |

"What is not covered" near the end says where each of these stops.

## What a kernel computes

This is the main result: three theorems, the last ones of `Statements`.

- **Uniqueness by the laws.** The output cells of two well-formed kernels over the same buffers hold terms that are
  equal by the laws, cell by cell, exactly when their normal forms are the same. This is the one to read first.
- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same.
- **Existence.** Every well-formed kernel has exactly one normal form.

### The proved opset

A kernel is a Loop IR body over buffers of fixed sizes, with one float type and nothing but these:

- **Statements.** A loop over a whole axis, a reduce loop with a range from zero to an index of the loops around it, a
  load, an assignment, a choice, a reduction by `add` or `maximum`, a store, and a `Let` of a literal.
- **In an index.** Loop coordinates and integer literals, `+`, `-`, `*` by a literal, `/` and `%` by a positive literal,
  and the minimum and the maximum of two indices, which clamp one: `X[max(i - 1, 0)]`.
- **In a value.** `add`, `subtract`, `negative`, `multiply` and `maximum`, whose laws the proof knows, `divide`, of
  which it knows two, and the opaque `exp`, `rsqrt`, `silu`, `sin` and `cos`, of which it knows only the operands. A
  literal is a rational number: no infinity.

A choice is `v = i <= j ? x : y`, where `i` and `j` are two indices. So its test reads loop coordinates and literals,
never a buffer. The one comparison is enough: `i < j` is `i + 1 <= j`, and `i = j` is a choice in the arm of another. A
choice is a statement of its own, and another value reads it by its name. Both arms are values the kernel has at hand,
so a load that only one arm uses runs at every trip, and its place needs a clamp where it would leave the buffer.

### The laws

- A sum has no order, merges like terms and takes a literal scale inside. A subtraction and a sign are sums.
- `multiply` and `maximum` have no order and no nesting, and `1` is neutral to `multiply`.
- `maximum` holds an operand once: `maximum(x, x)` is `x`.
- A quotient by a number whose reciprocal is exact is the product by it: `x / 4` is `0.25 * x`. Such a number is a power
  of two, `2^k` or `-2^k` with `k` from -126 to 126. By any other number, `x / 3`, it stays a quotient.
- Zero over a value is zero.
- An operation on literals is its value, where that is rational.

`Equal` states them. A product of sums is not multiplied out. Running the kernel adds that an index is computed, and
that a reduction is its operation over its trips and over what it starts from. A sum starts from zero, which adds
nothing, so a sum of one trip is that trip. A maximum starts from `-1e30`, an operand like any other (`maximumStart`,
the `f64` nearest to that number). So a maximum over one trip of `x` is `maximum(-1e30, x)` and not `x`. A maximum over
no trip would be `-1e30`, but every loop here takes a trip.

`0 / y` is `0` because a value a kernel computes is taken to be finite. The law asks nothing of `y`. A condition that
`y` is not the literal zero would say no more: `x - x` is not that literal but equals it, so the laws would give `0 / 0`
the value `0` all the same. A kernel that divides zero by zero computes no number.

**A choice and a clamp need no law.** Both read loop coordinates alone, so running the kernel decides them at each trip.
A term has no choice in it, and the form is built from the terms. Where the two arms are different computations, the
cells of one arm and those of the other stand in different nests: a causal mask is the triangle it keeps and the one it
masks.

**A mask by `-1e30` under `exp` is not a shorter range.** The sum over `j` of `j <= i ? X[j] : 0` is the sum over the
shorter range `0..i + 1`, since adding zero changes nothing. A maximum masked by `-1e30` is the maximum over the shorter
range, since it starts from `-1e30`. But the masked operands of a sum of `exp` are `exp(-1e30)`, and no law says what
that is. To make the two one computation takes a literal `-inf` and laws for it, which is not decided.

### The normal form

A kernel's meaning is its table: each output cell with its term, an expression of the input cells. The normal form is
that table rolled into loops. What stands in a loop reads the trips around it.

- **A nest** stores the cells of an output buffer that are one computation: their terms differ only in their integers.
  It is one loop over these cells in the order of their places, so they need not fill a box. A normal kernel is a list
  of nests, one for each computation.
- **A reduction** holds the like operands of an operation, in the order of their integers. It is a loop
  `for k in 0..count`, where `count` is an integer. Row `i` of a causal sum has `i + 1` operands:
  `sum over k in 0..t + 1 of X[k]`.
- **An integer** has one spelling, short or long (`integer_unique`):
  - *Short.* A constant plus whole multiples of `x / d`, where `x` is a trip around the integer. There is one part at
    most for each trip and `d`, no multiple is zero, and `d` is no more than the last trip. Every integer that is a sum
    of one function of each trip is exactly one such sum (`affine_exists`, `affine_unique`).
  - *Long.* Any other integer reads one number: the position of the trips around it in the list of all of them. A
    function of one number always is such a sum.
- **A sum** holds an operand once with its coefficient: `X[0] + X[0]` is `2 * X[0]`. Like operands with two coefficients
  are two reductions. A product holds a factor as often as it takes it.
- **A maximum** has two operands or more, all different. A maximum of one operand is that operand.

A split of 8 values into 2 heads of 4 is `for t in 0..8: out[t / 4, t % 4] = X[t]`, where `t % 4` is spelled
`t - 4 * (t / 4)`. The product of a matrix of 2 rows and 3 columns with a vector is

```
for t in 0..2:
  out[t] = sum over k in 0..3 of A[t, k] * B[k]
```

**When an integer is long.** Only where it has no short spelling (`Integer.Fits`), and only that integer. That is a
property of the operands and not of how the kernel was written, so the form stays unique. These are long:

- An integer that reads two trips together: `(t + k) / 2` in `sum over k in 0..2 of A[k, (t + k) / 2]`.
- An integer whose steps along a reduction differ from row to row. `X[i] + X[3]` reads 0 and 3 in row 0, and 1 and 3 in
  row 1.
- A coordinate that divides by a number that changes from row to row. In row `i` the sum of `A[k, j]` over `k in 0..3`
  and `j in 0..i + 1` reads `A[r / (i + 1), r % (i + 1)]` at its own trip `r`. The sum of `A[j, k]` over the same loops
  is short: `A[r / 3, r % 3]`.

A long integer has up to one part for each operand of the reduction over all the trips around it, so it grows with the
buffers. A short one can have many parts too, where the cells of a nest fill a triangle: their row and column are then
irregular functions of `t`. Nothing in a causal attention is irregular. The examples write its form once with the length
of the sequence as a parameter, and check it at two lengths. The length stands in the sizes of the buffers and in the
number of trips of the nest, and in no integer.

Every integer of the form is an index of the opset (`index_in_opset`, `position_in_opset`). The form as a whole is a
type of its own, since the opset has no loop that multiplies, and none that takes a maximum without `-1e30`.

### Which kernels have one

Every well-formed one (`WellFormed`): the condition is that the kernel runs, and nothing about its form. Every name is
read where it holds a value, also in the arm a choice does not take. Every load and store is inside its buffer, and
every loop takes a trip. Every output cell is stored once, and no buffer is both an input and an output.

An irregular kernel has its form like any other. `X[i, j]` stored in the cells `[0, 0]`, `[1, 0]` and `[1, 1]`, which
fill no box, is `for t in 0..3: out[t - t / 2, t / 2] = X[t - t / 2, t / 2]`.

Two cells are one computation only where their terms have the same operations, coefficients and literals. A sum written
out as `X[0] + X[i]` is `2 * X[0]` in row 0 and a sum of two operands in row 1, so the rows are two nests. The first row
under a causal mask is the same computation as the rows below it, since a maximum over its one trip still has two
operands, the trip and `-1e30`. Written out with no start, `maximum(x, y)` is `x` at a cell where the two are equal, and
that cell is another computation than one where they differ.

## The small theory, and a kernel as nests of loops

`Core` is a second and smaller theory. It stands beside the proofs above and replaces none of them, and
[`THEORY.md`](NormalForm/Core/THEORY.md) is its page. Its one rule: a reader guesses a description of what is given,
checks that it says exactly that, and takes the first guess that does. So two spellings of one thing have one form,
and only what is found needs a proof.

**The nested form** (`Nested`) is such a description of a kernel. What it has to say is the `table`: each stored cell
with its term. It is a list of nests, each with one store. Every range and every index in it is a whole-number sum of
the loops around it, or a clamp of such sums (below). In the normal form above each reduction is one loop over all its operands, and an index of that
loop can need quotients. Here a reduction has as many loops as its operands need, and no index has a quotient.

- **The loops around a store** are the coordinates of the stored cell. Nothing is searched for. The cells give the
  ranges, one coordinate at a time, so a nest starts where its cells do.
- **The loops of a reduction** have no cell of their own. They are read off the cells that the operands load, one
  coordinate at a time: a coordinate that takes several values is a loop over its runs, and one that does not is no
  loop. They start at 0.
- **A way** puts computed coordinates ahead of those of the cell. The reader takes the first way that is right. One
  way is the steps along the sides of the box that the cells make. `A[i + k] * B[k]` with both loops reduced needs it,
  since no coordinate of `A` or `B` is `i`. So do cells with a step.

`nested_finds` says when there is a form: each computation has some nest in which the loads tell the loops of every
reduction apart, one after another. That is asked of the table, and not of the kernel as it was written. Cells with a
gap that does not repeat have no such nest at all. Other refusals are the reader's own: in `A[i] + A[3 - i]` the two
loads change places half way, because a sum has no order.

**Digits** (`NestedDigits`) are one more way. An index with `x / D` or `x % D` is no whole-number sum of `x`, but `x`
is one of its quotient and its remainder. So the coordinate is put ahead in its digits, and the reader goes on as
before. It tries this only where there is no form without (`inDigits_keeps`). The digits of a range that starts at 0
are a nest exactly when its last block is whole, or when there are two blocks at most (`digits_level`): two row
lengths always lie on a line. The reader tries one coordinate by one number, or all of them by the same one. Two
numbers at once it does not try.

**Clamps** (`Clamp`, `ClampExamples`) stay in the index. `min(s, t)` is the greatest number below two sums, and
`max(s, t)` the least above them, so nothing is cut: `O[i] = X[min(i, 3)]` is one loop. An index, and an end of a
range, is a sum or one of `min(s, t)`, `max(s, t)` and `max(low, min(s, high))`. A `min` in an upper end or a `max` in
a lower end is two conditions that hold together, so the trips are one convex set (`inside_min`). A range up to
`max(s, t)` is written with the clamp all the same.

- **The writing is read off the values.** The first that is right is taken, and the fewest sums come first. So a side
  that is never reached is not written, and a test and a `min` with the same values have one form. The sums tried are
  those that the function follows from a trip to the next. On few trips more than one set of sums can fit, and then
  the order decides.
- **Both sides.** `max(low, min(s, high))` and `min(high, max(s, low))` are equal where `low <= high`
  (`clamp_nesting`), and the first is written. Where `low > high` at some trip they differ. The first is still read
  there and the second is refused, unless some clamp of the first kind has its values.
- **In a sum** it depends on whether the operands repeat. In `sum over i of X[min(i, 3)]` the load `X[3]` repeats, and
  the table holds it once with a multiple, so no clamp is left. In `sum over i of X[min(i, 3)] * Y[i]` no operand
  repeats, and the clamp stays. A window without weights over a clamped border is of the first kind: its cells at the
  border hold a multiple, which is another computation than the cells inside, so they are nests of their own.
- **Order.** Sums come first, with the digits of whole blocks among them, then clamps of two sums, then digits with a
  short last block, then clamps of three. The range of a short last block is a clamp, so there may be any number of
  blocks. One size cannot tell a clamp from digits that have its values: over 6 trips `max(2, min(i, 3))` is
  `2 + i / 3`, and is read so.

A deeper nest of `min` and `max` is refused, and so is a clamp of a digit.

**Names** (`NestedNames`) are for what is computed more than once. A named value is a nest that stores a buffer of its
own, and a use of it is a load of that buffer. The load says the term that the name stands for, so names are in the
description only, and the meaning stays the table. What is named follows from the table alone. The kinds of terms are
taken from the longest to the shortest, so a term comes before all that is inside it. As soon as one term of a kind
stands at two places in what is written by then, every term of that kind is named: each place becomes a load, and each
term is written once more as what the name holds. So the scores under a causal mask are one triangle, and a cell of a
name may be used once. Terms of one kind are one buffer. Its coordinates are the integers of the loaded cells that tell
its terms apart, each one that those before it do not settle (`Partition`).

A kind is refused, and stays written out, in two cases. In the first, the cells it loads do not tell its terms apart as
a nest: sums over `j <= i` all start with the same load. In the second, some operands of one sum would be loads and
others not. That comes from a sum of one operand. It is that operand, so it is no term to name, though it has the kind
of the longer sums. Where such sums stand in a call under one more sum, naming the longer ones would leave it behind.

The reader checks that a form with names says the table, computes nothing twice and has no name without a cell that is
loaded twice, and otherwise takes the form without. So `names_once` holds of what it returns, and that the rule always
passes the check is not proved. A part that two sums share is no term, so it has no name, and a sum with a scale is
another term than the sum. A cell of the table whose value has a name is a copy of it.

**Three steps are statements about maps.** Stack the indices of all loads of a value into one map of the loops. Its
kernel is the directions along which the value is computed again: the partition of `Partition`, and no work repeats
exactly when the map is one-to-one on the trips. Its image is the cells that are read, and the nest is read off that
image. The third step is a basis for the image, and there the textbook answer does not fit. The Hermite normal form is
a basis of all the whole-number sums of some directions. The sides of a box also say how far each direction goes. The
cells 0, 2, 3 and 5 are a box with the sides 2 and 3, and the Hermite form of these is the one direction 1, in which
the cells have gaps. Reading one coordinate after another is the part that is like it: both bring the loops into
echelon form. Mathlib has the Smith normal form of a submodule and no Hermite form of a matrix.

## An integer read from loops

Everything from here on stands apart from the kernels. No theorem above rests on it.

### One loop, with no size (`Formula`)

The expressions are a number, the loop variable, sums, differences, multiples by a number, quotients and remainders by a
positive number, a least and a greatest, and `test ? a : b` with a test made of `a <= b` by `not`, `and` and `or`. An
index of the opset that reads one loop is one (`index_is_formula`).

From some threshold on, an expression is a straight line on each residue class of some period (`formula_straight`):
`x / 2` has period 2 and threshold 0, `max(x - 3, 0)` period 1 and threshold 3. Both numbers are computed from the
expression. Two lines that agree at two points agree. So two expressions are equal at every `x` when they are equal
below the greater threshold plus two common periods (`formula_by_values`), and a test holds at every `x` when it holds
below its threshold plus one period (`test_by_values`).

The normal form (`FormOf`) is the least period, the least threshold, and the values below that threshold plus two
periods. Every expression has exactly one, and two are equal exactly when their forms are the same (`form_exists`,
`form_unique`). It is computed (`form_computed`), it is bounded by the expression (`form_bounds`), and the function has
every other shape that its form allows and no more (`form_shapes`).

### One loop, on its range (`Range`)

On a short range two different forms can be one function: `min(x, 5)` and `x` agree on `0..6`. A form *fits* a function
on `0..n` when the values it stores are the function's, at places of the range alone, and it gives every value of the
range. The normal form there is the one that fits with the fewest stored values, and of those the one with the least
period. On a range of one place it is the constant.

- *Why the fewest values:* the last two values are always a line. So period 1 with threshold `n - 2` fits every function
  and says nothing about it.
- *Why a second rule:* the values `0, 7, 2, 3, 4` have two forms of 4 values, and none stores fewer.

There is exactly one (`range_exists`), and two functions are equal on the range exactly when theirs are the same
(`range_unique`). It is the form with no size once the range has twice as many places as that stores values
(`range_settles`), and it only grows with the range (`range_grows`, `range_next`). A clamp that never bites is not part
of it (`range_clamp`), nor is a choice whose test holds all over the range (`range_choice`). A test is the function that
is 1 where it holds and 0 where not (`range_test`).

By itself this form reads `x % 4` on `0..8` as `x` ahead of 4 and `x - 4` from 4 on, since that stores 6 values and the
period 4 stores all 8. The period wins from 11 places on. This was decided to stand: a quotient and a remainder that are
the digits of a box are read as the coordinates of that box first, and this form is for what is left.

### Several loops (`Several`)

`8 * i + k` *splits*: it is a number plus one function of each loop. So does `(i + 4 * j) / 4`, which is `i / 4 + j`.
`(i + j) / 2` does not. The parts of a function that splits are fixed (`split_unique`), so its form is the number and
the form of each part (`split_form_unique`, and `box_form_unique` on a box of ranges, each of one place or more).
Whether two that split are equal is decided on the axes, one loop at a time (`same_by_axes`).

A comparison is *mixed* when its two sides together read two loops or more. A least and a greatest are comparisons. An
expression without a mixed one is fixed by its values on a grid, the points below the threshold plus two periods in
every loop (`grid_fixes`). So equality and splitting are decided there (`same_by_grid`, `splits_by_grid`), also for a
quotient of a sum. Any function may be asked whether it splits on a box, since the values there decide it
(`box_splits_iff`). `(2 * i + j) / 4` does not split everywhere, and for `j` in `0..2` it is `i / 2`.

### One loop in its digits (`Digits`)

The digits of `x` for `L` are `x / L` and `x % L`. An expression that compares nothing adds the same number `s` over
each period, so it is `s * (x / L)` plus a table of `x % L` (`formula_slope`, `digit_table`): `x / 2 + x / 3` is
`5 * (x / 6)` plus the table `0, 0, 1, 2, 3, 3`. The least `L` is fixed by the function, not by how it is written
(`digit_least`, `digit_least_slope`), and none is needed exactly for a line (`digit_none`).

On `m` whole periods the pairs of digits are an `m` by `L` box, and the function splits there (`digit_box`,
`digit_parts`, `digit_splits`). A table may split again by a divisor of `L`. Every order of splitting ends at the same
last table (`digit_chain`, `digit_last`), though the ways there differ: the table of `x % 6` may split by 3 or by 2
first.

### A flat index and its parts (`Flat`)

A flat index such as `40 * i + 4 * j + k` multiplies each part by the product of the ranges after it. The parts *fit*
when each but the first is at least 0 and below its range. Then the sum says every part (`flat_parts`, `flat_two`). A
quotient by the weight of a part, or the remainder, is a flat sum of parts that fit again (`flat_quotient`,
`flat_remainder`, `flat_digit`): `(40 * i + 4 * j + k) / 4 % 10` is `j`. Where a part does not fit, `(D * a + b) / D` is
`a + b / D`, and the remainder is `b % D` (`quotient_of_sum`). A check reads the bounds of each part off how it is
written, and lists no trip (`bounds_hold`, `written_together`).

### Comparisons of two loops and a number (`Difference`)

A constraint is `x a - x b <= c`. Variable 0 stands for nought, so a bound on one loop is a constraint like any other. A
system has a solution exactly when no cycle of constraints adds up to less than zero (`solvable_iff`), and what it
implies comes from adding constraints up (`derives_complete`). Its closure is the tightest bound on every pair, found by
the shortest path algorithm of Floyd and Warshall (`closure_bounds`, `closure_reached`).

The closure is a normal form of the set of solutions (`closure_unique`, `solutions_unique`), and it decides whether a
test holds everywhere, nowhere or somewhere (`implies_iff`, `test_decided`, `test_mixed`). The points of a nest whose
ranges are such constraints are a system too, so two nests pass the same points exactly when their closures are the same
(`nest_points`, `nest_unique`): `for i in 0..8: for j in 0..i + 1` is `for j in 0..8: for i in j..8`.

## Boxes and places

### A box has one set of edges (`Box`)

A box is the points `d + a₁ * v₁ + … + aᵣ * vᵣ` with every `aᵢ` in `0..nᵢ`. The edges `vᵢ` are tuples of integers,
linearly independent, and every extent `nᵢ` is 2 or more. The points fix the edges and the extents, up to their order
and the end each edge is walked from (`box_sides`). In the canonical spelling every edge is above zero and they rise.
Every box has one, and the points fix all of it (`box_exists`, `box_unique`, `box_corner`). `Box.spelling` computes it
(`box_spelling`). So a search that returns an exact box has returned the only one, and nothing about the search needs a
proof.

### Two places, the same cells (`Place`)

The cell of a place is a whole-number sum of its loops, so the place is a box: the number is the corner, the multiples
of a loop are an edge, its range is the extent (`place_box`). A proper place reads each cell at one trip
(`place_injective`).

- Two proper places read the same cells exactly when their boxes have one canonical spelling (`same_cells`). One map of
  trips keeps the cell. It renames the loops and reverses some (`same_cells_link`).
- A loop the cell does not read makes every cell read more often. Two such places are compared without those loops, and
  then their counts (`reads_times`, `same_reads_times`). In general, two places read the same cells equally often
  exactly when some one-to-one map of trips keeps the cell (`same_reads`), which gives no test.

### Two places that are one

Two boxes with the same sides that share no point make one box in three ways and no other (`box_only`): *end to end*,
the step between the corners is an edge times its extent (`box_end_to_end`); in *a new direction* (`box_new_side`); or
*interleaved*, half an edge apart (`box_interleaved`). With shared points there is one more, an overlap along an edge
(`box_only_union`). A row of `k` boxes does the same (`box_row_new`, `box_row_end`). For any number of boxes in any
arrangement the rule is `one_nest`, in the next part.

### Which writer's trip a reader loads

The writer is proper and every loop of the reader takes a trip. The reader loads only cells the writer stores exactly
when there are a whole-number matrix `M` and vector `c` so that the writer's trip `M y + c` stores what the reader's
trip `y` loads (`tie_exists`). They are fixed (`tie_unique`): two linear equations with one solution at most
(`tie_solved`), and then each coordinate is checked at the two trips where it is least and greatest (`tie_check`,
`sum_ends`).

A loop of the two is the same loop, trip to trip, where a row of `M` is one coordinate and `c` is 0 there (`same_loop`).
The pairs `(M y + c, y)` are the dependences (`tie_dependences`). Where each of the first `d` loops of the writer is
that loop of the reader, or some trips back, sharing `d` loops is legal (`share_back`). Where the first is some trips
ahead, and any load is of a stored cell, sharing one is not (`share_ahead`). These two need the equations alone, and not
that every load is stored: a writer of `S[t + 1, i]` and a reader of `S[t, i]` in one loop are one trip apart, though
nothing stores what the reader loads at `t = 0`.

### A place with a threshold (`Bent`)

`max(a - 3, 0)`, `min(a, 5)` and `a < 64 ? a : 0` are no whole-number sums. Cut the range where the index turns, and
each piece is a `Place`. Each trip lies in one piece, with the same cell there (`bent_trips`, `bent_cells`,
`bent_reads`). The coarsest cut takes the longest line from the left, again and again. No cut has fewer pieces, and it
is fixed by the values (`coarsest_fewest`, `coarsest_unique`, `coarsest_fixed`). The fewest pieces alone would not fix
it, since two numbers are always a line. An expression with no quotient has at most one piece more than it has
comparisons, where none stands inside a side of another (`pieces_of_expressions`, `threshold_pieces`).

Under any cut into lines, each question is asked of the pieces: repeated work (`bent_repeats`, `pieces_meet`,
`pieces_meet_alone`), the tie (`bent_tie`, `bent_tie_trip`), and the loops that may be shared (`bent_dependences`,
`bent_share`, `bent_share_ahead`).

**A clamp is not the sum inside it.** A writer stores `S[i]` and a reader loads `S[max(t - 3, 2)]`. Read as `S[t - 3]`,
the writer is three trips back and sharing the loop comes out legal. It is not: at `t = 0` the reader loads `S[2]`,
which is stored two trips later. The examples hold both halves (`inner_sum_legal`, `clamp_not_legal`).

## Sibling loops that are one loop

`for i in 0..4: O[i] = X[i]` beside `for i in 4..8: O[i] = X[i]` is one loop written in parts, and two triangles can be
a square. Every answer here has the same shape: **find one candidate, and count.** The parts are the candidate when no
two share a trip, the candidate holds them all, and they have as many trips together as it has. How two parts lie to
each other is not looked at. Any number of parts is asked at once, since joining two at a time is not the same: five
boxes laid as a pinwheel are 3 by 3, and no two of them are a box. Loops that are the same in every part, and that no
range reads, can be left out (`shared_loops`).

Both conditions beside the count are needed. `{0, 1}`, `{1, 2}` and `{4}` have as many points as `0..5` and are not
`0..5`. And cells are counted, not trips: a loop that the cell does not read has to be left out first (`cover_cells`).

What changes from one part of this section to the next is the shape of the parts, and so how the candidate is found.

**Parts of one index map** (`Cover`). The candidate is the box around all the trips. The count is right for sets of any
shape (`cover_count`, `cover_count_apart`), a box is always found (`cover_only`, `cover_judges`), and neither the order
nor the grouping of the parts matters (`cover_order`, `cover_groups`). The one loop is written down (`cover_place`,
`cover_one_loop`). A part with its own corner, as `O[i + 4]`, is first read as shifted trips of the one map (`one_map`,
`one_map_shift`, `one_map_part`). For boxes the ranges answer everything (`trip_boxes_meet`, `trip_box_count`,
`trip_ends`).

**Boxes in any direction** (`Directions`). Take the least cell as the corner. The first direction leads to the least
other cell, and each next one to the least cell that no whole-number sum of the directions so far leads to. This is the
one candidate for any set of cells (`nest_finds`, `nest_decides`, `nest_count`), and it is the rule above in other
coordinates (`nest_fill_cover`). For parts that are boxes only a few cells of each are looked at, `r + 2 ^ r` for `r`
edges, whatever the extents (`marks_enough`, `one_nest`, `one_nest_is`). This finds rows that start one further on each
time, and two diagonals that make a square.

**A range that reads the loop around it** (`Stairs`). A part is an outer loop `i` in a range and an inner loop whose
start and stop are each a multiple of `i` plus a number: a triangle, a band, a box. Its ends, its count and whether two
of them meet are read from its numbers (`stairs_ends`, `stairs_count`, `stairs_meet`). The candidate is a box
(`stairs_box`) or one such part (`stairs_fill`), and the first is a case of the second (`stairs_fill_box`). Row by row,
any parts have a cover, which one such part need not be (`row_cover_only`, `row_cover_stairs`). In any direction, twelve
cells of each part are enough (`stairs_marks`, `stairs_one_nest`).

**Guards, and any depth** (`Deeper`). A guard that takes the inner loop by 1 or -1 is a second stop or a second start,
so a guarded part is a list of parts (`guard_parts`, `guards_parts`). In a nest of any depth each start and stop is a
whole-number sum of all the loops around it. A sum is greatest where the innermost loop is at one end, and the sign of
its multiple says which. So ends, counts and meetings are computed from the innermost loop outward (`loops_ends`,
`loops_count`, `loops_apart`, `loops_meet`). Full nests that share no trip are together a full nest exactly when they
fill the candidate, which is found level by level (`loops_fill`, `loops_around`, `loops_level`). One loop, a box and a
part with stairs are cases of it.

**Ranges that are empty at some trip** (`Emptied`). `j in 0..i` under `i in 0..4` has an empty first row, so it is not
full. A nest is cut into full ones: that a range has a trip is a guard on the loops around it (`loops_keep`,
`loops_cut`). Two loops give one part at most, three give two, four give eight (`loops_cut_two`, `loops_cut_length`).
Then parts as they are written are together one full nest exactly when no two meet and their full parts pass the rule
above (`loops_joined`, `loops_join`). The full parts depend on how the nest was written, and the one nest does not
(`loops_join_same`, `loops_form`).

**A set that is no box** can be cut into boxes by one rule (`IsCut`): from the least point left, take the box with the
most points, then the fewest edges, then the least edges, then the greatest extents. Every finite set has exactly one
such cut (`cut_unique`). Its boxes share no point and are the set, a box is left whole, and the corners rise
(`cut_partition`, `cut_pieces`, `cut_box`, `cut_corners`). It does not look for the fewest boxes, and cuts a triangle
into pieces that are not its rows.

**The count without a candidate** (`stores_fill`). Where stores pass only points of a given box, store no cell twice and
take as many trips as the box has points, they fill it, each point once. Which cell and which value a point gives must
be the same functions for every store. For calls the count is not enough, since two may pass the same point.

**What such an answer does not say:** that the join is allowed. Whether something loads one of the cells between the
stores, and whether the one nest keeps every load behind its store, is for the rule to check.

## Repeated work

A value is repeated work when two different trips pass the same arguments to it (`WorkRepeats`): the map from a trip to
its arguments is not one-to-one. An argument is any integer function of a trip. The trips are those of a box.

- **Take it apart.** Divide the loops into groups, so that each argument reads one group. Work repeats exactly when it
  does in some group (`work_by_groups`), and where every argument reads one loop, each loop is asked alone
  (`work_by_coordinates`). A loop that no argument reads repeats as soon as it has two trips (`work_free_coordinate`,
  `work_unread`). The box needs a trip: on an empty box nothing repeats (`work_no_trip`).
- **One loop does not repeat** exactly when it can be computed back from its arguments (`coordinate_back`): where one of
  them is one-to-one (`coordinate_settled`, `coordinate_line`), where a quotient stands beside its remainder
  (`coordinate_quotient`), or a chain of digits (`coordinate_digits`). Otherwise the list of values decides
  (`coordinate_by_values`).
- **Whole-number sums of several loops** repeat exactly when some step shorter than the ranges changes no argument
  (`work_of_sums`). A flat index settles it (`work_flat_index`), two weights are one comparison (`work_two_weights`),
  and independent columns repeat on no box (`work_independent`).
- **Equal together.** Only which trips pass equal arguments counts (`together_work`). So an argument may be replaced by
  any others that are equal at the same pairs of trips: a flat index by its parts (`flat_together`, `work_by_parts`,
  `work_parts_by_coordinates`), a quotient with its remainder by the number they say (`quotient_together`), a chain of
  digits by its number (`digits_together`). This is the bridge from reading digits first to repeated work: it changes no
  answer.
- **A count says the same:** fewer different tuples of arguments than trips (`work_by_count`).
- **A range that reads another loop.** If nothing repeats on a box around the trips, nothing repeats on them
  (`work_inside`). The converse fails: `i + k` in `for i in 0..2: for k in 0..i + 1` repeats on the box and not on the
  trips.

## Sharing loops

**Sharing every loop has one result** (`Share`, `merge_one_result`). Two stores can stand under one loop, or each under
a loop of its own. A step takes two loops of one body that have the same key and makes them one. Merging until nothing
is left has one result, whatever is merged first, up to the order of the statements. No nest is lost, gained or changed
(`merge_nests`), and the nests alone fix the result (`shared_unique`), where no loop is empty. Loops with one key at
different depths or in different bodies stay apart. This asks two things of the normalizer: the loops of a nest stand in
one order before any is shared, and "the same loop" is read off each loop by itself. A relation between two nests, such
as a buffer both read, can give two results (`relation_two_results`).

**The legal depths are `0..=D` for one `D`** (`legal_depths`). A dependence is a trip that stores a cell and a trip that
loads it. Where `d + 1` loops may be shared, so may `d` (`legal_outward`). So trying one loop after another and stopping
at the first that is not legal finds `D`.

**A rule that ignores the order of the columns cannot choose between two groups that a swap exchanges**
(`ignores_image`). Of the points `(0, 0)`, `(1, 0)` and `(0, 1)` it joins the first two exactly when it joins the first
and the last (`bend_sides`), so where groups may share no point it joins neither. It can still join `(1, 0)` and
`(0, 1)` (`bend_diagonal`).

## What is not covered

**In the kernels.**

- An infinity. The normalizer has the law that a sum that adds an infinity is that infinity. No literal here is one, so
  it has nothing to say. An infinity would be a second kind of number, with no product by zero and no difference with
  itself, and a sum could no longer be its coefficients.
- A nest that reads what another stores, a recurrence, a window, a subroutine, and a second float type.

**In a kernel as nests.** A kernel without a nested form: cells with a gap that does not repeat, a `min` or `max` of
another clamp, a clamp of a quotient or a remainder, and loads that change places half way. Nothing falls back to the
one-loop form there. Nests are not joined under shared loops, and the reader lists every trip, so it is for small
kernels.

**Everywhere else.** A size that is a name.

**In an index.**

- *One loop:* the stored values grow with the threshold and the period: `max(x - 4096, 0)` stores 4,098. A form is no
  expression, and how to write one back as one is not decided. `formOn` and `form_computed` say that a form can be
  computed, and are no advice on how. A test has no shorter form of its own.
- *Several loops:* a mixed comparison is outside the grid test. `min(i, j)` turns flat at `j`, so no threshold serves
  every `j`, and it does not split (`min_mixes`). The grid of `max(min(i, j) - 5, 0)` holds only zeros, and it is 1 at
  `(6, 6)`. What is mixed is read off the expression as written: `min(i + j, i + 5)` is, and equals `i + min(j, 5)`,
  which is not. The grid is a product of its sides, so it can be large, and its sides are not the least that would do.
  What does not split has no form here.
- *Digits:* a table need not be a line. `(x + 3) / 8` leaves a comparison of the trailing digit (`digit_shift`). A
  choice can give two slopes (`digit_choice`), a threshold gives no digits at all (`digit_threshold`), and a short last
  block is no box (`digit_short`, `digit_no_box`). It is not proved which digits several indices of one nest should
  agree on, nor that one nest results in whatever order they are put in, nor that the digits of a box and the form on a
  range never disagree.
- *Flat sums:* nothing finds the parts of an argument or rewrites it. The check of the bounds may say no of parts that
  do fit.
- *Comparisons:* a sum of two loops (`i + j <= c`), a multiple (`2 * i <= j`) and a quotient are outside. The failures
  of a test can be exponentially many. The closure is a set of bounds, and how to write it as ranges is not decided. The
  fewest constraints that say it need not be unique.

**In repeated work.** A quotient of a sum of two loops whose part does not fit, with no remainder beside it, such as
`(i + k) / 2` alone, and a choice that reads two loops. Both stay in one group, and the values have to be listed. The
values of one loop are listed up to its range, however long.

**In places.**

- A quotient in an index, and a range that reads another loop.
- A flat index is no proper place: `X[8 * i + k]` with `k` below 8 reads the cells of `X[t]`, and its columns 8 and 1
  depend on each other. It has to be read in digits first. `2 * i + 3 * k` over 2 by 2 reads 0, 2, 3 and 5, which are no
  proper box at all (`gaps_no_box`).
- A writer that is not proper need not be tied to a reader of its cells, and a tie need not be the only one. A partial
  overlap, a writer of `S[2 * i]` and a reader of `S[j]`, has dependences that the equations do not give.
- With a threshold: one that reads two loops, such as `min(i, j)`. `x % 4` over `0..64` has 16 pieces, so digits come
  first. Nothing says which pieces of two places make up the same cells.

**In sibling loops.**

- A step in a range, and parts of which only some are one loop.
- The cover of one map is a box along its loops. A nest in another direction needs the directions.
- Which of two triangles is a triangle in a direction that neither shows is not asked. For three loops or more the order
  of the loops is the one the parts are written in.
- An end that is a quotient, as from the guard `2 * j <= i`. The outer loop has to be cut by its remainder first.
- In a cut into full nests, a multiple other than 0, 1 and -1 of a loop that is not the outermost (`Loops.CanCut`). For
  three loops this asks it of one multiple (`loops_cut_three`). For four, a 2 can come up where none is written.
- A nest with empty ranges as the answer. The rule says no to `j in i + k..4` under a box of 4 by 2, though it is a
  nest.
- Whether two deep nests meet: without the multiples 0, 1 and -1 an answer of no is right, and a yes is not. The outer
  loops are then listed, and the two innermost decided by formula (`loops_meet_slices`). The count does the same where a
  start is past its stop (`loops_count_slices`).

**In sharing.** `merge_one_result` has no nest that reads what another stores. Such a read can forbid a sharing or force
one, and then the largest sharing need not be the only one. `legal_depths` takes both nests to have the loops in
question, matched trip to trip, with the first ahead in the body, and does not extend to three nests: where the first
stores `S[i]`, the second loads `S[3 - i]` and the third does not touch `S`, the third may share with either and the
first two may not share.

## What a person reviews

Lean checks every proof, but not that the definitions say what we mean. For the main result a person reads four things,
in this order, and nothing else:

1. `Opset`: what a kernel is, how it runs on symbols, and what makes one well formed.
2. `Meaning`: the laws, the one spelling of a term, and the `table` of a kernel.
3. `Normal`: what a normal kernel is (`IsNormal`), and when it is the form of a kernel (`NormalOf`).
4. The three theorems at the end of `Statements`. `uniqueness_by_laws` joins the laws (`Equal`) and the normal form in
   one statement, on the terms the kernels store, before any spelling.

For any other result a person reads one file, and the files it imports: the definitions first, and under "What is
proved" the statements.

| File | What it speaks of | Proved in |
| --- | --- | --- |
| `Statements` | The steps to the main theorems, and these | `Terms`, `Index`, `Roll`, `Main` |
| `Formula` | An index or a test of one loop, with no size | `Straight` |
| `Range` | The same on a range | `OnRange` |
| `Several` | An index of several loops | `Split` |
| `Digits` | An index in the digits of its loop | `InDigits` |
| `Flat` | A flat index and its parts | `Parts` |
| `Difference` | Comparisons of two loops and a number, and nests of them | `Tightest` |
| `Work` | Repeated work | `OneToOne` |
| `Box` | Boxes, and sets cut into boxes | `Edges`, `Cut` |
| `Place` | Places, two that are one, readers and writers | `SameCells`, `OnePlace`, `Tied` |
| `Bent` | A place with a threshold | `Pieces`, `ByPieces`, `Bends` |
| `Cover` | Sibling loops of one index map | `OneLoop` |
| `Directions` | The box that a set of cells must be | `OneBox` |
| `Stairs` | A range that reads the loop around it | `Rows` |
| `Deeper` | Guards, and nests of any depth | `Levels` |
| `Emptied` | Nests with empty ranges | `FullParts` |
| `Share` | Bodies that share loops | `Merge` |
| `Rules` | Rules that join points, stores that fill a box, legal depths | `Facts` |
| `Core/Nested`, `Core/NestedDigits` | A kernel as nests of loops, and its digits | `Core/NestedFinds`, `Core/NestedDigits` |
| `Core/Clamp`, `Core/ClampExamples` | A clamp of sums, read off its values, and kernels with one | `Core/Clamp` |
| `Core/NestedNames` | The same with names for what is computed more than once | `Core/NestedNames` |

`Examples` holds one file for each topic. They show the definitions at work and run in every build. `Rebuild` computes
the normal form of a kernel for them and decides whether a kernel is normal. That no short spelling exists is decided by
solving for one, which finds it wherever there is one (`short_iff`). No theorem rests on `Rebuild`, or on an example.

## Adding a result

A statement is a `def` of a proposition in the namespace `Statement`, and proves nothing. Its proof is the theorem of
the same name in `NormalForm`, declared as `theorem x : Statement.x`. A statement that cannot be proved as it stands is
a finding about the definitions.

1. Put the definitions and the statements in one file: that of the topic, or a new one.
2. Prove them in a file of their own. Look for a helper in the files it imports before writing one.
3. Put the examples in the file of the topic under `Examples`.
4. Add each new file to the imports of `NormalForm.lean`, in alphabetical order. Nothing else there changes: the check
   finds the statements by itself.
5. Here: a row in the first table, a paragraph where it belongs, its limits under "What is not covered", and for a new
   file a row in the table above.

So two results that are written at the same time touch the same file only in these lists.

## Building, and what fails the build

```bash
make proofs
```

It needs [elan](https://github.com/leanprover/elan), which installs the Lean version the project pins. The target
fetches Mathlib already compiled, several gigabytes the first time, and then builds the project in about a minute. Never
build Mathlib from source: where `lake build` starts to compile it, the fetch did not work.

A build that passes means every proof is complete. Two checks hold that:

- `NormalForm.lean` looks at every statement. It fails where a statement has no theorem of its name, where the theorem
  is not declared as its proof, and where the theorem rests on anything but the three axioms of Lean's own logic
  (`propext`, `Classical.choice`, `Quot.sound`). A `sorry` anywhere under a theorem is an error, and
  so is an axiom in any file. The three theorems on the normal form are pinned there once more by name.
- The target builds with `--wfail`, so a warning fails it. Lean only warns of a `sorry`, and this catches one in a lemma
  that no theorem rests on. A plain `lake build` does not: use it while a proof is open.

The **Proofs** workflow runs the same target on a pull request that changes the proofs.

## When normalization changes

- **A change to how normalization spells a form** changes nothing here.
- **A new law, one taken away, or a change to a statement or an operation of the opset** changes `Opset` or `Meaning` in
  the same PR, with the proofs that rest on them, and the opset above. Another operation with no law costs little: it
  joins the opaque ones.
- **Where a proof no longer goes through**, the change is wrong or the proved opset is too large. Fix the change, or
  take the statement or the operation out of the opset, here and in `Opset`. Never weaken a definition to make a proof
  pass.
