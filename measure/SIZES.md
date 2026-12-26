# Do the solver's answers hold at every size below the bound?

Measured on `203492bc0` (the prototype's tip), merged into this branch. Nothing the normal form or the solver does was
changed. The dump is off unless `EMMY_SOLVER_DUMP` is set.

**The values hold.** No kernel gave a wrong value because of a size: 28,921 pairs of a kernel and a size from 1 up agree,
on 6,135 kernels. **The answers hold** too: all 14,845 tables taken again at every size. **The count decisions do
not all hold below the bound**: 217 of the 3,258 that are right at the bound are wrong at some smaller size. None of these
gave a wrong value. They give another form.

Run it again with `measure/sizes.sh OUT_DIR PYTHON JOBS`. It takes about six minutes with 14 workers.

## How a size that is a name is written

- `for a in 0..n of 8` is a range inside an extent of 8. The solver sees `a` in `0..=7`, and the end `n`.
- `for a in 0..n` has the name as its extent. The solver sees `a` in `0..=2^30`: 2^30 stands in for a size nobody knows.
  The traced programs of the goldens write their sizes this way.
- The start of a range is never told to the solver, only its least value.
- No kernel of the form, settle and answer tests has a size that is a name. 111 of them have a range that reads a
  coordinate around it. So every kernel with a named size here was made, by turning one loop of a test's kernel, or all
  its loops of one extent, into `0..n of N` ("bounded") and into `0..n` ("extent"), with the old number as N.
- Neither the table of `unroll.py` nor the host runner runs a named extent. With the name replaced by a number in the
  text, the host runner of the form tests runs both. That is what was done.
- The first measurement listed the cells of a range that follows a coordinate exactly, point by point. The sides of the
  solver's boxes were by the hull.

## 1. The values

The body and its normal form run at every size from 0 to N, once with plain numbers and once with infinities among them,
compared exactly.

| kernels | kernels | sizes from 1 up that agree | differ because of the size | differ with plain numbers too |
| --- | ---: | ---: | ---: | ---: |
| a range that follows a coordinate, as given | 111 | 109 | 0 | 0 |
| bounded, `0..n of N` | 3,193 | 14,780 | 0 | 53 |
| extent, `0..n` | 3,105 | 14,064 | 0 | 53 |
| written for this, two parts that meet or overlap as n moves | 11 | 77 | 0 | 0 |

88 of the bounded kernels are sets of kernels that kernel fusion joins; they agree as well.

The 53 and 53 are made from six kernels that differ already as they are given, with no named size. It is the runner's
reading of the body: five bind a name twice or read it out of its order, and in `quotient_in_a_value_whose_coordinate_cancels/3`
the runner divides `3 / 2` as real numbers. `sizes_differs.txt` lists each with its body, its form and the first cell.

At size 0, 138 "extent" kernels have a form that reads a cell the body does not: a load moved out of a loop that takes no
trip. The values are the same.

What gave no answer:

| why | kernels or sizes |
| --- | ---: |
| the normal form of an "extent" kernel did not end in 30 s, or passed the memory limit (all are random answer kernels with remainders and guards; as given each takes under 0.5 s) | 17 kernels |
| the normal form refuses the kernel: "the parameters of a subroutine take no range a kernel has" | 3 kernels |
| sizes left out after 15 s (extents of 64 to 3,072, and a few slow kernels) | 9,736 sizes |
| the runner does not run the kernel | 1,600 sizes |
| the shortened loop no longer stores a cell another loop reads, so it is no whole kernel | 257 sizes |
| not a number on one side (zero times infinity) | 244 sizes |

The last three rows count sizes from 1 up.

## 2. The solver's tables

Every table with a coordinate whose range follows a coordinate or a name, each once, at each value.

| tables | tables | sizes | the answer fails |
| --- | ---: | ---: | ---: |
| of the three test files | 215 | 1,193 | 0 |
| of the made kernels | 14,630 | 86,218 | 0 |

In 221 tables with several places, the places are one whole box at the bound and leave holes below it. The answer still
holds: what is passed lies in the box and reads the right cell. Examples:

- `flat_index_one_site_writes_whole/1`, loops of 8 as `0..n`: 32 of 32 cells at 8, 31 of 32 at every smaller size.
- `ring_of_a_state_and_three_values/1`, loop 9 of 2: 8 of 8 cells at 2, 7 of 8 at 1.
- `ring_of_a_state_and_three_values/2`, loop 8 of 2: 6 of 6 cells at 2, 4 of 6 at 1.

Left out: 341 tables (a range with no end, or too many points to list) and 5 the solver has no answer for.

## 3. The decisions a count takes

Three decisions count. **Repeats**: is a value repeated work (fewer cells than trips). **Fills**: do the calls of several
places fill the box. **Nest**: do stores fill one nest. The last one takes only loops with a number as extent and no
range, so it never met a range that follows, and cannot be wrong below a bound.

Decisions that follow a name, held at each size from 2 up (at size 1 nothing repeats):

| decision | taken | right at every size | right at the bound, wrong at some size below | wrong at the bound |
| --- | ---: | ---: | ---: | ---: |
| fills, bounded | 284 | 225 | 59 | 0 |
| repeats, bounded | 2,994 | 2,816 | 158 | 20 |

For an extent `0..n` the bound is the stand-in 2^30, and the sizes held are 2 to N, far below it:

| decision | taken | right at every size | right at some, wrong at others | wrong at every size held |
| --- | ---: | ---: | ---: | ---: |
| fills, extent | 258 | 175 | 27 | 56 |
| repeats, extent | 2,902 | 2,645 | 127 | 130 |

Of the 56, 39 are taken with no count: with a named extent the rule does not count the calls and says they fill the box.

In the test files, 186 decisions follow a coordinate and no name. 138 are one count over the whole of the loops: 8 are
wrong when that is counted exactly. 48 stand under a parameter, which holds one value at a time: 10 are wrong at some
value of it.
108 decisions were left out (no end, or too many points).

Examples, as (cells of the box, calls or trips):

- **Fills, right at the bound and not below.** Stores of `0..n` beside `4..n + 4`: (8, 8) at 4, (7, 6) at 3, (6, 4) at 2.
  `two_rows_read_alike_far_on/1`, loop 2 of 4: (128, 128) at 4, (128, 112) at 3.
  `nest_going_on_where_another_ends/2`, loop 2 of 8: (96, 96) at 8, (96, 87) at 7.
- **Repeats, right at the bound and not below.** `value_read_at_a_quotient/1`, loop 4 of 16: (512, 1536) at 16, and
  (400, 192) at 2. Kernel seed 6, loop 2 of 4: (24, 24) at 4, so not repeated, and (12, 18) at 3, so repeated.
- **Wrong at the bound.** Kernel seed 26 has a triangle, `a1 in 0..a0 + 1` with `a0 in 0..3`: the rule counts 9 trips by
  the hull, there are 6, and 6 cells. It says repeated work, and it is not. 17 of the 20 bounded ones, and the 8 of the test
  files, read a range that follows another coordinate. The other 3 pass a guarded argument, whose side is counted too
  wide: kernel seed 13, loop 4 of 3, passes `0 == a3 ? 0 : a3 - 1`, which takes 2 values and is counted as 3.
- **Wrong by the stand-in.** `row_read_as_two_quotients/1`, loop 1 as `0..n`, passes `a0 / 8` and `a0 / 4`: at 2^30 the box
  has more cells than there are trips, so "not repeated". At 10 it is (42, 210).

## 4. What a wrong count costs

Another form, not a wrong value. A subroutine is called inside its box, and there it computes the right cell whether or
not the calls fill the box. 510 made kernels have a decision that some size contradicts: 505 agree at every size judged,
4 were stopped or had too little memory, and 1 could not be judged.

The form follows the bound, so one computation can have two forms. Two sums over `0..n` and `4..n + 4` share one
subroutine when written with the name and a bound of 8. The same kernel written with 3 in place of the name shares none.

## 5. Would a count as a formula in the size have decided right?

The formula was not built. It is judged here by its values at the sizes from 2 up: two counts are one formula where they
are equal at each of them.

- **Where the right answer is one at every size**, comparing the two formulas at every size gives it, by definition. Of
  the decisions the rule gets wrong this way, 16 are bounded and 186 are extents. The test for equality alone is right for
  9 of the 16 and 140 of the 186. It is not enough because calls may overlap (more calls than cells: 85 bounded "fills"
  are right for that reason) and a box may have holes (more cells than trips: 388 bounded "repeats").
- **Where the right answer turns with the size** (221 bounded, 154 extents), no single answer is right, with a formula or
  without. A formula would show that it turns. For the 30 bounded "fills" where the counts are equal at the bound and
  not below, the test for equality would say "not filled".
- **A count is not always a polynomial.** Of the 2,836 decisions with enough sizes to tell, both counts are one in 2,712
  and one of them is not in 124, where a quotient, a remainder or a guard is passed. Equal coefficients cannot be asked
  there.

## Limits

- The start of a range is in no table. One that follows a coordinate is read from its least value, so such a table is held
  at more points than the kernel has, and a decision's true count can be too high.
- Sizes go up to the number that stood in the test, and not to 2^30.
- A decision's sides are counted here again in Python, as the solver counts them: from the least value to the greatest, by
  the step between them.
- Not run: the crate tests, `make test`, `make lint`. The form tests fail 72 and the answer tests 8 on this tip, as before
  the merge.

## Files

`sized.py` makes the kernels, `values.py` runs them, `sizes_report.py` prints `sizes_values.txt`, `decisions.py` prints
`sizes_decisions.txt`, `sizes_formula.py` prints `sizes_formula.txt`.
