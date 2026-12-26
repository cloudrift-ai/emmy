# The gaps of the normal form

Kernels that compute the same thing should have one normal form. This is the list of where the normalizer does not
hold to that, for the opset of one layer of a dense transformer. It is a list of findings. Which of two forms is the
right one is not decided here.

A kernel's **table** is what it computes: for each output cell, one expression of the input cells. Three checks were
run: the form has the kernel's table (**right answer**), kernels with one table have one form (**one form**), and the
form of the form is itself (**final**).

## Summary

One entry a cause. The sections are kinds of gap; inside a section the entries stand by how much of a transformer
layer they touch: by the seeds, then by the steps. "Chains" counts steps of respelling chains from the twelve parts of
a layer, 17,997 steps in all. "Small" counts pairs of forms of one table in the enumeration at size 7, which has
244,634 tables, or kernels where it says so. A pair that takes two gaps to explain counts for both.

| | Cause | Check | Chains | Small | Seeds |
| --- | --- | --- | --- | --- | --- |
| 1.1 | A loop split in parts is not joined | one form | 591 | 22,777 | all 12 |
| 1.2 | Two equal halves are joined only where they were spelled alike | one form | in 1.1 | in 1.1 | `rope` |
| 1.3 | A loop walked backwards stays backwards | one form | 486 | 2,713 | all 12 |
| 1.4 | The digits of a loop have two orders | one form | 412 | none | all 12 |
| 1.5 | Two stores keep the order they were given in | one form | 130 | 1 | all 12 |
| 1.6 | The nesting of a product or a maximum is kept | one form | 306 | 95,125 | 9 |
| 1.7 | `2` and `2.0` are two numbers | one form | 18 | 105,151 | 8 |
| 1.8 | A reduction split in parts, or written out, is not joined | one form | 591 | 46,667 | 7 |
| 1.9 | A reduction walked backwards stays backwards | one form | 531 | 763 | 7 |
| 1.10 | A reduction that starts at another trip stays so | one form | 278 | 244 | 7 |
| 1.11 | Nested loops of one reduction are not joined | one form | 153 | 1,029 | 6 |
| 1.12 | A factor stands inside or behind a sum | one form | 87 | 996 | 6 |
| 1.13 | A sum of `x + y`, or two sums | one form | 3 | 116 | `gated_mlp`, `masked_softmax` |
| 1.14 | One loop with two stores, or a loop for each | one form | 2 | none | `rope` |
| 1.15 | A factor inside a sum that a product reads | one form | none | 1,351 | none |
| 1.16 | The terms of a row are paired with those of the next in two ways | one form | none | 26 | none |
| 2.1 | **Wrong numbers:** a reduction loses its start | right answer | 12 | none | `attention_scores`, `gated_mlp`, `linear`, `rmsnorm` |
| 2.2 | The start of a maximum is kept as a value | right answer, one form | 135 | none | 7 |
| 3.1 | `maximum(x, x)` is made `x` | right answer | none | 284,753 kernels | none |
| 3.2 | A quotient by a number is computed | right answer | none | none | none |
| 3.3 | `0 / y` is made `0` | right answer | none | none | none |
| 3.4 | `x + -inf` is made `-inf` | right answer | none | none | none |
| 4.1 | A product or a maximum of four operands or more becomes a recurrence | right answer | none | 2,924 kernels | none |
| 5.1 | A kernel is refused | there is no form | none | none | `attention`, `gated_mlp`, made smaller |
| 5.2 | A form goes back and forth between two forms | final | 1 | none | `masked_softmax` |

Only 2.1 stores wrong numbers. Every kernel that failed a check in the chains was also run on made-up numbers, as
given and in its normal form. In all of the others the two agree.

`main` was built at `057122dbd` and given the kernels of sections 2 to 5. It gives the same forms, 2.1 included, but
for two: it forms the kernel of 5.1, and its form of the kernel of 5.2 is final. So 5.1 and 5.2 are new in the
prototype.

## Closed since

The list below is as it was found. These entries were closed on the prototype branch after it, each with a case under
`cases/` or `answers/`, and the test no longer sets them aside.

| | Entry | State |
| --- | --- | --- |
| 2.1 | A reduction loses its start | closed: the first loop inside that folds the reduction starts it |
| 1.7 | `2` and `2.0` are two numbers | closed: a whole number beside a float value is written with a point |
| 1.6 | The nesting of a product or a maximum is kept | closed: operands from the left in one order, one number ahead |
| 4.1 | A product of four operands or more becomes a recurrence | closed with 1.6 |
| 3.1 | `maximum(x, x)` is made `x` | now on any nesting: a maximum holds a value once |
| 1.5 | Two stores keep the order they were given in | closed: two stores of one buffer wait on no other |
| 1.3 | A loop walked backwards stays backwards | closed, but for a loop some loads read one way and some the other |
| 1.9 | A reduction walked backwards stays backwards | closed, with the same exception |
| 1.12 | A factor stands inside or behind a sum | closed at `f32`: the number stands behind the sum |
| 1.13 | A sum of `x + y`, or two sums | closed at `f32`: a sum for each term, but for a term that is another total |
| 1.10 | A reduction that starts at another trip stays so | closed for any order of the same trips round the extent |
| 1.11 | Nested loops of one reduction are not joined | closed, but where the outer loop folds a second, other total |
| 1.8 | A reduction split in parts, or written out, is not joined | closed, but for the shapes named below |
| 1.8 | A sum of one value over several trips is a loop | closed at `f32`: it is that many times the value, where the loop states a number of trips |
| 1.1 | A loop split in parts is not joined | closed, but for two blocks each at a row of its own (`O[h] = K[0]`, `O[h + 2] = K[1]`) |
| 1.2 | Two equal halves are joined only where they were spelled alike | closed: each part is compared by the form it has alone |
| | A loop some loads read forwards and some backwards | closed by decision: the buffer of the least role in the kernel reads the coordinate forwards, the role read with every load of the loop forwards; names say only between buffers the kernel cannot tell apart |
| 3.1 to 3.4 | Laws the table does not have | closed by decision: all four are laws of the test's table now. `maximum(x, x)` is `x` and a quotient by a number whose reciprocal is exact is the product by it, both exact; zero over a value is zero and a sum that adds an infinity is that infinity, both under the assumption the design states, that a value a kernel computes is finite |
| 2.2 | The start of a maximum is kept as a value | closed by decision, the other way round: a maximum over a loop starts from `-1e30`, and that is a law of the test's table. A maximum over one trip is `maximum(-1e+30, x)` and no `x`, and a maximum over a loop is no maximum of its trips alone. A start from `-inf` was built and dropped: an online softmax whose first key is masked gave NaN with it |
| 1.4 | The digits of a loop have two orders | closed: in storage order, the last dimension of the stored buffer fastest; a reduction takes the order of its loads |

Still open: 1.14 to 1.16, 5.1 and 5.2. Of 1.8 these stay in parts:

- A maximum with every trip written out. It is no gap: its loop would start from `-1e30`, a number the kernel does not
  hold, so the two are two computations by the law (2.2).
- A sum of one value over trips a coordinate counts (`0..i + 1`), or at another type than `f32`, which stays a loop. So
  does one loop over trips of which a part repeats (`X[k % 4]` over 12).
- A part that starts at another trip and comes round (`X[(7 * k + 2) % 8]` over some of the trips).
- A part so short that its coordinate was read as its one value: `for j in 0..i` under `i < 2` reads `X[1]`.
- Three parts or more that no two of are one loop: `X[3 * k + 2]` over two trips beside `X[3 * k]` and `X[3 * k + 1]` over
  three.

Two sums of one length a step apart are one sum over both loops, with a hole between them or an overlap: the taps of a
convolution are such. A loop read by a quotient by 4 and one by 3, which no digits serve both, stays as written.

## Decided

Decided by the user on 2026-12-26. Everything decided is built and stands in the table above.

## Rules dropped

Decided by the user on 2026-12-26: "Drop all rules and conditions in sibling loops and making subroutines. Keep the
bare-minimum solver-based solution." Done in the working tree of the prototype branch, not yet reviewed. A session does
not put one of these back without the user's word.

| Area | Dropped | What it leaves |
| --- | --- | --- |
| The rule | A value at one integer of a coordinate is a call of the value at any, with every condition on where it is asked | Two values are one subroutine only where they are one block with their integers left out |
| The rule | A value two computations hold is one subroutine both call | Each computation is read on its own |
| The rule | The reader condition on a value a loop repeats, and which group is made ahead of its readers | Every value a loop repeats is repeated work; the value that reads the others is made first |
| The making | A site read with two operands changed over to leave fewer parameters; the cell by cell answer ahead of the solver | The table goes to the solver as the site states it |
| Shared loops | A nest that reads its own stores back, calls of a recurrence read as loads of its states, nests in a ring, a coordinate held at its last value, the loads moved ahead, the second try over fewer loops | Two nests share the loops the solver pairs, where the solver says each cell is stored by the time it is loaded |
| A loop in parts | The steps of a state as a part, and the test for a walk that scales a coordinate | A part is one store that reads none of its buffer back |
| The order | The error for a cell loaded ahead of the statement that stores it | Such a kernel is formed as it was given |

Kept: values over other buffers as calls of one subroutine (the gate and up weights), the two stores of one buffer
whose cells never meet, and the roll of a chain among the statements.

Then, the same day, the user chose to cut deeper: "Rewrite the reduce-loop merge and the loop-in-parts join onto the
solver." Both are rewritten in the same working tree.

- **A loop in parts.** Every store of a buffer is read as the rule reads a value, the entries of its cell among what it
  reads. The stores that are one computation go to the solver as one table, and those that fill the box it gives are
  one nest over it. There is no search along a loop, and no comparison of a loop's next trips. It also joins two blocks
  each at a row of its own, the exception 1.1 was left with.
- **Reduce loops.** There is no merge of reduce loops any more. A loop of reductions alone is a nest of one loop in the
  step that shares loops between sibling nests, and shares its loop with another that walks alike and that it does not
  wait on. A loop is no longer parted into its reductions to meet an equal one in another loop.

With both, 27 of the 312 form cases newly fail against the tip before the cut, and the 3 comparison cases. The form of
one reviewed kernel (83) is not final. No answer test stores other numbers. The form tests run in 24 s, 37 s before.
The cases: `half_of_a_row_beside_the_row`, `one_content_over_other_buffers`, `padded_product_read_twice`,
`ring_of_a_state_and_three_values`, `seed_at_another_place`, `state_and_reader_of_each_step`,
`state_and_reader_of_step_before`, `state_and_the_value_its_step_reads`, `step_and_value_that_wait_on_each_other`,
`step_and_value_that_wait_under_shared_loops`, `step_that_reads_its_state_through_a_call`,
`step_that_would_read_one_row_twice`, `steps_around_the_loop_they_read_backwards`,
`steps_inside_the_loops_of_their_cells`, `subroutine_settled_on_a_second_pass`,
`sum_in_a_step_and_sum_with_its_state`, `sum_of_sums_of_a_row`, `sum_read_beside_its_gate`, `two_columns_of_a_pair`,
`two_readers_of_a_recurrence_at_its_rows_and_columns`, `two_rows_of_a_block_swapped`, `two_states_read_each_other`,
`value_of_a_step_read_beside_it`, `value_read_at_a_quotient`, `walk_from_one_of_two_values`,
`walk_of_two_states_a_step`; and of the comparison cases `select_written_the_other_way_round`,
`sum_of_calls_at_a_number_and_at_a_coordinate`, `window_at_one_token`. `step_that_would_read_one_row_twice` fails
because its two stores at rows 0 and 2 are now one nest, which is the join 1.1 asked for: its stored form is the old
one.

Then the user chose to keep cutting the making of subroutines. Dropped in the same working tree:

- **A choice read by its test bound.** A choice of two under a test of integers was read as the bound the test is, an
  argument of its own the solver computed wherever the box took it. The flag for it is gone from the solver, the
  arguments and the making. It costs `two_taps_of_a_window_as_one_sum` and `two_taps_of_two_outputs`.
- **Three caches.** What an argument is to the values of a scope, the one spelling of a sum for a scope, and the box of
  a value by what it passes were each kept for the scope. Each is asked of the value now. No form moved and the form
  tests take the same time.
- **What a loop repeats.** One comparison: the loops around a value, as far in as the innermost it reads, repeat it
  where the box of its parameters holds fewer cells than they have trips. The cases for a loop it does not read, for a
  quotient, and for the cells of a step are gone as cases. It costs
  `recurrence_reading_a_row_an_earlier_step_defined`.

Tried and put back, since each gave two forms of one computation: the order of a subroutine's parameters by what each
is to the value (8 cases, `product_whose_two_loads_are_stated_either_way` among them), and the match of values over
the same buffers by those buffers (the same case). Left alone: the making of a stored value, whose reading of a cell
in its digits the roll and fusion need now that a nest is one loop. Measured and left in: the finder of a chain among
the statements, which costs 3 cases to drop (`walk_among_the_statements_of_a_kernel`, `walk_from_a_step_of_another`,
`walk_from_the_neutral_value`).

After this round 30 of the 312 form cases newly fail against the tip before the cut, and 5 comparison cases
(`operands_in_another_order` and `window_over_another_history` beside the three above). No answer test stores other
numbers. The making of subroutines is 1,732 lines, 2,842 before the cut.

The cut was rebased onto seven commits that landed beside it. One of them joins two trips of which one index rises
and the other falls, by the proof of a walk. The join of a loop in parts asks the solver's table now and not that
proof, and the table does not relate a column that falls to one that rises, so `two_trips_that_rise_and_fall` fails
too: 31 cases against the tip the cut stands on. The fix is the solver's, and is not built.

## How to see one

Each entry names a call. They read these two helpers:

```python
from tests.compiler.forms.test_one_table_one_form import *


def respelled(name, seed, number, ahead=None):  # a seed against one respelling of it
    kernel = SEEDS[seed]
    if ahead:
        kernel = RESPELLERS[ahead](kernel, Random(0))
    other = RESPELLERS[name](kernel, Random(number))
    print(apart(kernel, other), alone(other, table(kernel)), sep="\n\n")


def pair(one, other=None):  # the kernels of an entry, as text
    one = parse_body(one)
    print(apart(one, parse_body(other)) if other else alone(one, table(one)))
```

In the pairs below, the two kernels stand on the left and their two forms on the right. Where only the forms stand, a
form is a kernel too, and the two are the pair.

## 1. Two forms of one table

### 1.1 A loop split in parts is not joined

A storing loop, and the same loop as two loops or as its trips, keep apart. Two parts of the same size are put in one
loop with two stores, and stay two stores.

```
for i in 0..4:              for i in 0..3:                  for a0 in 0..4:          f32 in0 = load X[3]
  f32 x = load X[i]           f32 x = load X[i]               f32 in0 = load X[a0]   for a0 in 0..3:
  O[i] = x                    O[i] = x                        O[a0] = in0              f32 in1 = load X[a0]
                            f32 x = load X[3]                                          O[a0] = in1
                            O[3] = x                                                 O[3] = in0
```

Through `split_a_loop_in_two` (576), `run_a_loop_backwards` (6), `cut_a_loop_into_digits` (5),
`compute_a_reduction_twice` (1), `give_two_loops_one_loop` (1), `give_the_stores_of_a_loop_two_loops` (1) and 1 more.
`respelled("split_a_loop_in_two", "split_heads", 0)`. Splitting one nest can also change the loops of the nest beside
it, where the two shared one: 17 of the steps.

### 1.2 Two equal halves are joined only where they were spelled alike

Two halves that are one loop with the same text are joined into it. If one half was written another way, they are not,
although both take the same spelling in the end. So the join is decided ahead of the values taking their form.

```
for i in 0..2:                                              for a0 in 0..2:
  f32 x = load X[i]                                           f32 in0 = load C[a0]
  f32 c = load C[i]                                           f32 in1 = load X[a0]
  p = x * c                                                   v0 = in0 * in1
  O[i] = p                                                    f32 in2 = load C[a0 + 2]
for i in 0..2:                                                f32 in3 = load X[a0 + 2]
  f32 x = load X[i + 2]                                       v1 = in2 * in3
  f32 c = load C[i + 2]                                       O[a0] = v0
  p = -x * -c                                                 O[a0 + 2] = v1
  O[i + 2] = p
```

With `x * c` in the second half too, the form is one loop `for a0 in 0..4`. It was met on `rope`, where the second
half of a head has a sign of its own. `pair` of the kernel above, and of it with `x * c` for `-x * -c`.

### 1.3 A loop walked backwards stays backwards

The normalizer keeps the direction of a loop, so the index of every load and store keeps its minus.

```
for i in 0..2:              for i in 0..2:                  for a0 in 0..2:          for a0 in 0..2:
  f32 x = load X[i]           f32 x = load X[1 - i]           f32 in0 = load X[a0]     f32 in0 = load X[-a0 + 1]
  O[i] = x                    O[1 - i] = x                    O[a0] = in0              O[-a0 + 1] = in0
```

Through `run_a_loop_backwards` (476), `join_two_nested_loops` (5), `cut_a_loop_into_digits` (3), `split_a_loop_in_two`
(1), `give_the_stores_of_a_loop_two_loops` (1). `respelled("run_a_loop_backwards", "split_heads", 0)`.

### 1.4 The digits of a loop have two orders

A nest over two digits of an axis becomes one loop. Which digit runs first is taken from the kernel.

```
for i in 0..2:              for i in 0..2:                  for a0 in 0..8:          for a0 in 0..8:
  for d in 0..4:              for d0 in 0..2:                 f32 in0 =                f32 in0 =
    f32 y = load Y[i, d]        for d1 in 0..2:                 load Y[a0 / 4, a0 % 4]   load Y[a0 % 2, a0 / 2]
    O[i, d] = y                   f32 y =                     O[a0 / 4, a0 % 4] = in0  O[a0 % 2, a0 / 2] = in0
                                    load Y[i, 2 * d0 + d1]
                                  O[i, 2 * d0 + d1] = y
```

Through `cut_a_loop_into_digits` (242), `join_two_nested_loops` (134), `run_a_loop_backwards` (34),
`give_the_stores_of_a_loop_two_loops` (2). `respelled("cut_a_loop_into_digits", "merge_heads", 0)` and
`respelled("join_two_nested_loops", "split_heads", 0)`.

### 1.5 Two stores keep the order they were given in

Two stores to one buffer in one block, or two nests that store, stand in the form as they stood in the kernel.

```
for p in 0..2:              for p in 0..2:                  for a0 in 0..2:          for a0 in 0..2:
  f32 x = load Q[p]           f32 x = load Q[p]               f32 in0 = load Q[a0]     f32 in0 = load Q[a0]
  O[p] = x                    O[p + 3] = x                    O[a0] = in0              O[a0 + 3] = in0
  O[p + 3] = x                O[p] = x                        O[a0 + 3] = in0          O[a0] = in0
```

Through `move_a_statement` (77), `give_the_stores_of_a_loop_two_loops` (51), `name_a_part` (1),
`move_a_sign_in_a_product` (1). `respelled("give_the_stores_of_a_loop_two_loops", "rope", 1)`.

### 1.6 The nesting of a product or a maximum is kept

`(a * b) * c` and `a * (b * c)` stay two forms, and so do two nestings of `maximum`. A number stays with the factor it
was written on. A sum has no nesting in its form.

```
p = x * w                   p = 0.5 * x * (2.0 * w)         v0 = in0 * in1           v0 = 0.5 * in0
                                                                                     v1 = 2.0 * in1
                                                                                     v2 = v0 * v1
```

A nesting also decides whether an operand meets itself: `maximum(maximum(x, x), y)` is `maximum(x, y)`, and
`maximum(maximum(x, y), x)` keeps all three. In 17 more small pairs that repeat is a gap of its own. And it decides
whether 4.1 happens: 3,407 of the small pairs have a recurrence on one side only.

Through `move_a_scale_in_a_product` (199), `nest_an_operation_the_other_way` (102), `multiply_by_one` (2),
`take_the_maximum_with_minus_infinity` (2), `unroll_a_reduction` (1).
`respelled("nest_an_operation_the_other_way", "rmsnorm", 0)` and
`respelled("move_a_scale_in_a_product", "rmsnorm", 0)`.

### 1.7 `2` and `2.0` are two numbers

A whole number keeps the way it was written. The normalizer writes `x + x` as `2 * x`, so a kernel without one whole
number has the gap too. It is the most frequent cause in the enumeration, and rare in a layer.

```
v = 2.0 * x                 v = x + x                       v0 = 2.0 * in0           v0 = 2 * in0
```

Through `write_a_whole_number_with_or_without_a_point` (13), `bind_a_number_by_a_let` (2), `name_a_part` (2),
`take_the_maximum_with_minus_infinity` (1). `pair` of the two.

### 1.8 A reduction split in parts, or written out, is not joined

A sum over a loop, over two loops one behind the other, with its first trips ahead of it, or written out as its
operands, keeps those parts.

```
for i in 0..3:              f32 a = load X[0]               for a0 in 0..3:                   f32 in0 = load X[0]
  f32 x = load X[i]         f32 b = load X[1]                 f32 in0 = load X[a0]            f32 in1 = load X[1]
  s <- add(s, x) over i     f32 c = load X[2]                 acc0 <- add(acc0, in0) over a0  f32 in2 = load X[2]
O[0] = s                    s = a + b + c                   O[0] = acc0                       v0 = in0 + in1 + in2
                            O[0] = s                                                          O[0] = v0
```

Operands that are operations are put back into a loop: `x0 * y0 + x1 * y1 + x2 * y2` gets the form of its loop. So the
normalizer has the rule, but bare loads do not take it. It also depends on the rest of the sum: five products
`0.5 * x * (2.0 * y)` written out come back as two loops, of two trips and of three. The same cause holds for a sum of
one value: `x + x` is `2 * x`, and a loop of two trips over `x` stays a loop.

Through `split_a_reduction` (224), `peel_first_trips` (176), `unroll_a_reduction` (125), `fold_several_trips_at_once`
(44), `fold_the_parts_of_a_term_apart` (7), `run_a_reduction_backwards` (5) and 4 more.
`respelled("unroll_a_reduction", "rmsnorm", 0)`.

### 1.9 A reduction walked backwards stays backwards

As 1.3, for the loop of a reduction.

```
for k in 0..2:              for k in 0..2:                  for a0 in 0..2:                   for a0 in 0..2:
  f32 x = load X[k]           f32 x = load X[1 - k]           f32 in0 = load X[a0]              f32 in0 = load X[-a0 + 1]
  s <- add(s, x) over k       s <- add(s, x) over k           acc0 <- add(acc0, in0) over a0    acc0 <- add(acc0, in0) over a0
O[0] = s                    O[0] = s                        O[0] = acc0                       O[0] = acc0
```

It also keeps two reductions apart that are one: the product of a sum with itself, with one of the two walked
backwards, folds two sums. Through `run_a_reduction_backwards` (247), `walk_a_reduction_backwards` (238),
`start_a_reduction_at_another_trip` (24), `unroll_a_reduction` (10), `swap_the_loops_of_a_reduction` (6),
`peel_first_trips` (4) and 1 more. `respelled("run_a_reduction_backwards", "rmsnorm", 0)`.

### 1.10 A reduction that starts at another trip stays so

The order in which a reduction reads its operands is kept, where it is no walk backwards.

```
for k in 0..2:              for k in 0..2:                  for a0 in 0..2:                   for a0 in 0..2:
  f32 x = load X[k]           f32 x = load X[(k + 1) % 2]     f32 in0 = load X[a0]              f32 in0 = load X[(a0 + 1) % 2]
  s <- add(s, x) over k       s <- add(s, x) over k           acc0 <- add(acc0, in0) over a0    acc0 <- add(acc0, in0) over a0
O[0] = s                    O[0] = s                        O[0] = acc0                       O[0] = acc0
```

It is not only a start at another trip. The enumeration has a sum of `exp(X[i / 2])` and one of `exp(X[i % 2])` over
three trips: both are `2*exp(X[0]) + exp(X[1])`. Through `start_a_reduction_at_another_trip` (165),
`walk_a_reduction_backwards` (43), `unroll_a_reduction` (26), `run_a_reduction_backwards` (24),
`fold_the_parts_of_a_term_apart` (6), `split_a_reduction` (6) and 3 more.
`respelled("start_a_reduction_at_another_trip", "rmsnorm", 0)`.

### 1.11 Nested loops of one reduction are not joined

Two nested loops of one total become one loop. Three do not. Two do not either where the inner loop has a total of its
own, or where a value is loaded between the two.

```
for i in 0..8:              for i in 0..2:                  for a0 in 0..8:                   for a0 in 0..2:
  f32 x = load X[i]           for j in 0..2 seed=false:       f32 in0 = load X[a0]              for a1 in 0..2 seed=false:
  s <- add(s, x) over i         for k in 0..2 seed=false:     acc0 <- add(acc0, in0) over a0      for a2 in 0..2 seed=false:
O[0] = s                          f32 x =                   O[0] = acc0                             f32 in0 =
                                    load X[4*i + 2*j + k]                                             load X[4 * a0 + 2 * a1 + a2]
                                  s <- add(s, x)                                                    acc0 <- add(acc0, in0)
                                    over i, j, k                                                      over a0, a1, a2
                            O[0] = s                                                          O[0] = acc0
```

A sum of products taken several trips at once gets such an inner loop from the normalizer itself. Through
`fold_several_trips_at_once` (83), `split_a_reduction` (23), `unroll_a_reduction` (22), `peel_first_trips` (14),
`fold_an_inner_loop_first` (8), `cut_a_reduction_into_digits` (3).
`respelled("fold_several_trips_at_once", "rmsnorm", 0)`.

### 1.12 A factor stands inside or behind a sum

A number times a total, and the total of that number times each operand, are two forms.

```
for k in 0..2:              for k in 0..2:                  for a0 in 0..2:                   for a0 in 0..2:
  f32 x = load X[k]           f32 x = load X[k]               f32 in0 = load X[a0]              f32 in0 = load X[a0]
  s <- add(s, x) over k       y = 2.0 * x                     acc0 <- add(acc0, in0) over a0    v0 = 2.0 * in0
m = 2.0 * s                   m <- add(m, y) over k         v0 = 2.0 * acc0                     acc0 <- add(acc0, v0) over a0
O[0] = m                    O[0] = m                        O[0] = v0                         O[0] = acc0
```

This is the mean of RMSNorm and the scale of the attention scores. Through `move_a_factor_into_a_sum` (70),
`move_a_factor_out_of_a_sum` (12), `fold_the_parts_of_a_term_apart` (5).
`respelled("move_a_factor_into_a_sum", "rmsnorm", 0)`.

### 1.13 A sum of `x + y`, or two sums

One reduction of two terms and a reduction for each of them, over the same trips, are two forms.

```
for a0 in 0..2:                                             for a0 in 0..2:
  f32 in0 = load K[a0]                                        f32 in0 = load Q[a0]
  f32 in1 = load Q[a0]                                        f32 in1 = load K[a0]
  v0 = in0 * in1                                              v0 = in0 * in1
  v1 = in1 + v0                                               acc0 <- add(acc0, v0) over a0
  acc0 <- add(acc0, v1) over a0                               acc1 <- add(acc1, in0) over a0
O[0] = acc0                                                 v1 = acc0 + acc1
                                                            O[0] = v1
```

Through `fold_the_parts_of_a_term_apart` (2), `walk_a_reduction_backwards` (1). No seed sums two terms, so a chain has
to build such a sum first. `pair` of the two forms above.

### 1.14 One loop with two stores, or a loop for each

Two loops that stand side by side at the top of a kernel are joined into one. Under another loop they are not, and
then the nest is not one loop either.

```
for a0 in 0..4:                                             for a0 in 0..2:
  f32 in0 = load Q[a0 / 2, a0 % 2]                            for a1 in 0..2:
  O[a0 / 2, a0 % 2] = in0                                       f32 in0 = load Q[a1, a0]
  O[a0 / 2, a0 % 2 + 3] = in0                                   O[a1, a0] = in0
                                                              for a2 in 0..2:
                                                                f32 in1 = load Q[a2, a0]
                                                                O[a2, a0 + 3] = in1
```

Through `give_the_stores_of_a_loop_two_loops` (2). `pair` of the two forms above.

### 1.15 A factor inside a sum that a product reads

A number goes into a sum, so it cannot leave it where a product reads the sum. The normalizer does not bring the two
together: `(2 * x + 2 * y) * z` is not `2 * ((x + y) * z)`.

```
s = 2 * x + 2 * y           s = x + y                       v0 = 2.0 * in0 + 2.0 * in1    v0 = in0 + in1
p = s * z                   t = s * z                       v1 = in2 * v0                 v1 = in2 * v0
O[0] = p                    p = 2.0 * t                     O[0] = v1                     v2 = 2.0 * v1
                            O[0] = p                                                      O[0] = v2
```

Only the enumeration met it. `pair` of the two.

### 1.16 The terms of a row are paired with those of the next in two ways

Where each row is a sum of two loads, a kernel says which load of one row goes with which of the next. The table does
not. The form keeps what the kernel said.

```
f32 v0 = load X[1]          for i in 0..2:                  f32 in0 = load X[1]      for a0 in 0..2:
for i in 0..2:                f32 v0 = load X[i + 1]        for a0 in 0..2:            f32 in0 = load X[a0]
  f32 v1 = load X[2 * i]      f32 v1 = load X[i]              f32 in1 =                f32 in1 = load X[a0 + 1]
  v2 = v0 + v1                v2 = v0 + v1                      load X[2 * a0]         v0 = in0 + in1
  out[i] = v2                 out[i] = v2                     v0 = in0 + in1           out[a0] = v0
                                                              out[a0] = v0
```

Both are `X[0] + X[1]` and `X[1] + X[2]`. Only the enumeration met it, from size 6 on. `pair` of the two.

## 2. Wrong answers

### 2.1 A reduction loses its start

A loop of one trip starts a reduction, and an inner loop goes on with it. The normalizer drops the outer loop. The
inner one still says that it starts nothing, so nothing does: from the second row on, the total goes on from the row
ahead.

```
for j in 0..2:                                              for a0 in 0..2:
  for p in 0..1:                                              for a1 in 0..2 seed=false:
    for k in 0..2 seed=false:                                   f32 in0 = load X[a0, a1]
      f32 x = load X[j, k]                                      acc0 <- add(acc0, in0) over a1
      s <- add(s, x) over p, k                                O[a0] = acc0
  O[j] = s
```

On numbers, the kernel stores `0.695` and `-0.5525`, and its form stores `0.695` and `0.1425`. `main` does the same.
With no loop around it, nothing starts the total at all.

It takes a loop of one trip, and a chain makes one by splitting or peeling a reduction that is folded by two loops.
Through `split_a_reduction` (9), `peel_first_trips` (2), `fold_an_inner_loop_at_once` (1). `pair` of the kernel alone.

### 2.2 The start of a maximum is kept as a value

A `maximum` starts from `-1e+30`. If its loop has one trip, the form is no reduction any more, but it keeps the start.

```
for k in 0..1:                                              f32 in0 = load X[0]
  f32 x = load X[k]                                         v0 = maximum(-1e+30, in0)
  m <- maximum(m, x) over k                                 O[0] = v0
O[0] = m
```

The law is that a reduction of one trip is that trip, so the table is another one. The numbers differ only where `x`
is below `-1e+30`, as `-inf` is. It also gives a second form: the kernel without the loop stores `in0`. A sum has no
such trace, since its start is `0`. `main` does the same.

Through `fold_a_total_over_one_trip` (97), `split_a_reduction` (26), `split_a_loop_in_two` (12).
`respelled("fold_a_total_over_one_trip", "rmsnorm", 0)`. Under the causal mask the first row has one trip, so a split
reaches it too: `respelled("split_a_reduction", "masked_softmax", 0)`.

## 3. Laws the table does not have

The form of each of these has another table, by a rule that the law table does not list. All are true of real numbers,
but for 3.3 at `y = 0` and 3.4 at `x = inf`. The numbers agree, and `main` does the same.

| | Kernel | Form | Met |
| --- | --- | --- | --- |
| 3.1 | `maximum(x, x)` | `x` | 284,753 kernels of the enumeration |
| 3.2 | `x / 4.0`, `x / 1.0` | `0.25 * x`, `x` | by hand |
| 3.3 | `(x - x) / y` | `0.0` | by hand |
| 3.4 | `x + -inf` | `-inf` | by hand |

`alone` names 3.1 to 3.3. It has no name for 3.4, and calls it a new cause.

A product of decimals is rounded once in the form and is exact in the table. The test compares such numbers to five
digits, and no other difference was found.

## 4. A form outside the opset

### 4.1 A product or a maximum of four operands or more becomes a recurrence

Where the operands can be counted by a step, a nested product or `maximum` becomes a subroutine that calls its own
last step. The opset has no call, so the test cannot take the table of the form.

```
f32 x = load X[0]                                           sub s_1() -> v0:
f32 y = load X[1]                                             f32 in0 = load X[0]
a = x * y                                                     f32 in1 = load X[1]
b = a * x                                                     v0 = in0 * in1
c = b * y                                                   sub s_2(p0 in 0..2) -> v1 seed s_1[X]:
O[0] = c                                                      f32 in0 = load X[p0]
                                                              v0 = recur(p0 - 1)
                                                              v1 = in0 * v0
                                                            v0 = call s_2[X](1)
                                                            O[0] = v0
```

The same product written `(x * y) * (x * y)` stays a product, which is 1.6. A sum is never a recurrence: it is written
flat, or as a loop. An unrolled `maximum` of four loads does it too. The numbers agree, and `main` does the same.
`pair` of the kernel alone. No chain met it, since a seed's maximum has at most three operands when it is written out.

## 5. No form, and a form that is not final

### 5.1 A kernel is refused

The normalizer raises `the parameters of a subroutine take no range a kernel has`.

```
for h in 0..2:
  f32 q0 = load Q[h, 0, 0]
  f32 k0 = load K[h, 1, 1]
  m0 = q0 * k0
  for p in 0..2:
    f32 q = load Q[h, 0, p]
    f32 k = load K[(2 * h + 1) / 4, 0, p]
    m = q * k
    s <- add(s, m) over p
  c = s - m0
  O[h] = c
```

It is raised where the parameters of one subroutine are worked out for two products of two loads. Both buffers need
the same number of dimensions here: with `Q[h, 0]` and `Q[h, p]` the kernel has a form. The kernel comes from
`attention`, a score less another score, made smaller. The chains themselves never stopped on it: it was met while a
failure was made smaller, and in the MLP with its gaps set aside. `main` forms the kernel, with the right table.
`pair` of the kernel alone.

### 5.2 A form goes back and forth between two forms

The normal form of this kernel is final as long as it keeps its subroutines. Written out and formed again, it is
another one, and the form of that is the first again. Both have the right table.

```
for i in 0..2:                                              ...
  for j in 0..2:                                              for a3 in 0..a0 of 2:
    f32 a = load S[i, j]                                        for a4 in 0..2:
    m <- maximum(m, a) over j                                     f32 in2 = load S[a0, a4]
  for k in 0..2:                                                  acc3 <- maximum(acc3, in2) over a4
    f32 b = load S[i, k]                                        f32 in3 = load S[a0, 0]
    c = b - m                                                   v1 = in3 - acc3
    t <- add(t, c) over k                                       acc2 <- add(acc2, v1) over a3
  for k in 0..i of 2:                                       ...
    f32 b = load S[i, k]
    c = b - m                                               ...
    q <- add(q, c) over k                                     for a3 in 0..a0 of 2:
  for l in 0..2:                                                f32 in2 = load S[a0, 0]
    O[i, l + 1] = q                                             v1 = in2 - acc0
  f32 e = load S[i, 0]                                          acc2 <- add(acc2, v1) over a3
  f = e - m                                                 ...
  w = f / t
  O[i, 0] = w
```

In one form the loop of the masked sum takes the maximum again, and in the other it reads the one taken ahead of it.
It was met 1 time, after `peel_first_trips` on `masked_softmax`. `main` gives a form that is final. `pair` of the
kernel alone.

## The respellers left out of the suite

The suite leaves out a respeller that a gap was met through. Each row names the entry and a call that shows it. The
last argument of a call is a respeller that has to go ahead of it.

| Respeller | Entry | Call |
| --- | --- | --- |
| `cut_a_loop_into_digits` | 1.4 | `respelled("cut_a_loop_into_digits", "rmsnorm", 0)` |
| `cut_a_reduction_into_digits` | 1.11 | `respelled("cut_a_reduction_into_digits", "linear", 0, "cut_a_reduction_into_digits")` |
| `fold_a_total_over_one_trip` | 2.2 | `respelled("fold_a_total_over_one_trip", "rmsnorm", 0)` |
| `fold_an_inner_loop_at_once` | 2.1 | `pair` of the kernel of 2.1, which is what it writes |
| `fold_an_inner_loop_first` | 1.11 | `respelled("fold_an_inner_loop_first", "rmsnorm", 0, "cut_a_reduction_into_digits")` |
| `fold_several_trips_at_once` | 1.11 | `respelled("fold_several_trips_at_once", "rmsnorm", 0)` |
| `fold_the_parts_of_a_term_apart` | 1.13, 1.8 | `respelled("fold_the_parts_of_a_term_apart", "rmsnorm", 0, "fold_several_trips_at_once")` |
| `give_the_stores_of_a_loop_two_loops` | 1.5 | `respelled("give_the_stores_of_a_loop_two_loops", "rope", 1)` |
| `join_two_nested_loops` | 1.4 | `respelled("join_two_nested_loops", "split_heads", 0)` |
| `move_a_factor_into_a_sum` | 1.12 | `respelled("move_a_factor_into_a_sum", "rmsnorm", 0)` |
| `move_a_factor_out_of_a_sum` | 1.12 | `respelled("move_a_factor_out_of_a_sum", "rmsnorm", 0, "move_a_factor_into_a_sum")` |
| `move_a_scale_in_a_product` | 1.6 | `respelled("move_a_scale_in_a_product", "rmsnorm", 0)` |
| `move_a_statement` | 1.5 | `respelled("move_a_statement", "rmsnorm", 2, "split_a_loop_in_two")` |
| `nest_an_operation_the_other_way` | 1.6 | `respelled("nest_an_operation_the_other_way", "rmsnorm", 0)` |
| `peel_first_trips` | 1.8, 2.1 | `respelled("peel_first_trips", "rmsnorm", 0)` |
| `run_a_loop_backwards` | 1.3 | `respelled("run_a_loop_backwards", "rmsnorm", 0)` |
| `run_a_reduction_backwards` | 1.9 | `respelled("run_a_reduction_backwards", "rmsnorm", 0)` |
| `split_a_loop_in_two` | 1.1 | `respelled("split_a_loop_in_two", "rmsnorm", 0)` |
| `split_a_reduction` | 1.8, 2.1, 2.2 | `respelled("split_a_reduction", "rmsnorm", 0)` |
| `start_a_reduction_at_another_trip` | 1.10 | `respelled("start_a_reduction_at_another_trip", "rmsnorm", 0)` |
| `swap_the_loops_of_a_reduction` | 1.9 | `respelled("swap_the_loops_of_a_reduction", "rmsnorm", 0, "cut_a_reduction_into_digits")` |
| `unroll_a_reduction` | 1.8 | `respelled("unroll_a_reduction", "rmsnorm", 0)` |
| `walk_a_reduction_backwards` | 1.9 | `respelled("walk_a_reduction_backwards", "rmsnorm", 0)` |
| `write_a_whole_number_with_or_without_a_point` | 1.7 | `pair` of `v = 2 * x` and `v = 2.0 * x` |

## What was run

On a shared CPU box, with the test's own wide run. In the last run of each, every failure had a known cause.

| Source | Settings | Covered | Time |
| --- | --- | --- | --- |
| Chains | `FORMS_WIDE="chains=150 steps=10 workers=11"` | 1,800 chains, 17,997 steps, all 59 respellers | 7 min, and 6 more to make the examples small |
| Enumeration | `FORMS_WIDE="size=6 workers=11"` | 40,613 kernels, 13,759 tables, 6,187 of them with more than one form | 1 min |
| Enumeration | `FORMS_WIDE="size=7 workers=7"` | 886,805 kernels, 244,634 tables, 122,215 of them with more than one form | 30 min |

The seeds of the chains are the ones of the suite, five of them at smaller sizes. A chain ends early where a kernel
grows over 4,000 characters.

## Two respellers that make another kernel

These are faults of the test's own parts, not of the normalizer. The test leaves out the rewrites where they happen.

- `move_a_factor_into_a_sum` takes the `1` of `1 * (2.0 * s - m)` for a scale of `s` alone, and drops the rest. The
  table of the result is that of `s`.
- `split_a_value_into_like_terms` writes `x` as `2.0 * x - x`. Where `x` is the maximum of no trips, which the causal
  mask gives, that is `-inf - -inf` and no number.
