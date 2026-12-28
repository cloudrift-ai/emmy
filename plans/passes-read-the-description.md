# The passes read the description, not the text of the form

Written 2026-12-27 on `prototype/subroutine-three-steps` at `03110c934`. A reading task: no code was changed and no
test was run. It stands beside `plans/straight-line.md` (the line) and `plans/polyhedra.md` (the meaning), and uses
their words. It takes up item 6 of the line's list of risks: "Readers after the form".

## The answer first

- 80 places after normalization read a kernel by how it is written. A place is one row of the tables below, and may
  hold a few functions that ask one thing together. They ask 21 different questions. 16 of the 21 are asked by more
  than one means, so two passes can answer one question differently today.
- Most places miss without a word. The kernel is still right, and a split, a tile or a smaller buffer is not offered.
  Two of them gave wrong values and were fixed on 2026-12-27 (rows 37 and 71).
- The part worth moving now is the state of a recurrence: six questions, 29 of the 80 places. It holds the one open
  fault that is a reader's, and it needs nothing from the line.
- The straight line does not hold a state. Nothing in `stores.rs`, `names.rs` or `levels.rs` computes its seed, its
  step or how far back it loads. This is the largest gap.
- My judgment: **go** for the state and the types, now, in four small steps. **Wait** for the cut's values, the axes and
  the join until the line has names with a verdict and levels as a structure. **No** to one large move of every pass.

## How each claim is marked

- **[code]** read from the code. **[plan]** read from a plan, mostly `plans/solver.md`, or from the proofs' own
  `ARCHITECTURE.md` on `main`. **[test]** read from a test. **[mine]** my judgment, not checked by running anything.
- In the tables of part 1 "Where" and "What it matches" are [code] in every row. "Written another way" is [mine]
  unless the last column names a plan or a test: it is what the code does when its match fails, and I did not run it.
- No kernel was lowered. The extension built in this worktree is older than the branch, and the task ruled out
  `make setup`. Where a run would settle a question, the test is named in "What a run would settle".

"Silent" below means: the pass goes on, the kernel is right, and something is not offered or is slower. "Error" means
the compile stops. "Wrong value" means what it says.

# Part 1: the inventory

## The walk reader (`tile/_compose_walk.py`)

It reads the kernel launched once a step (`TileOp.stored_body`), where a state is a buffer stored at the step.

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 1 | `walks`, the kept cells | A `Select` with exactly two branches, the second `true`, its value a load of the state at `step - 1` and at the state's cell, index compared as written | Q4 | Silent: no split | The open fault below; 7 tests of `test_compose_walk` [plan] |
| 2 | `walks`, the row | One conjunct of the test that pins a cell a constant past the step. Each conjunct is asked alone | Q4 | Silent: no split. Two conjuncts that pin a row only together are missed | None known |
| 3 | `walks`, the new value | An `Assign` that is a `+` chain of bare names, exactly one of them a sum | Q5 | Silent: no split | None known |
| 4 | `_sum` | A reduce loop of exactly four statements: a load of the state, one other load, their `*`, an `add` | Q10 | Silent: no split | None known |
| 5 | `walks`, what a row starts from | No load of the state among the statements of the start, and a coefficient that is no load of the state | Q3 | Silent: a coefficient read from the row about to be defined is a load of the state unless the form made it a call of the seed | [plan], the same fault |
| 6 | `_left_of_diagonal`, `_column`, `_one_value`, `_reads_the_rows_above` | One condition; one cell the coefficient does not read; a start that is one load with the coefficient's index as written; a range from `0` or `column + 1` | Q4 | `ValueError`, caught in `_split._row_walk`: silent | None known |
| 7 | `walk_of` | A body of exactly one statement, the loop of the steps | Q1 | Silent: no split | None known |
| 8 | `_seed_number` | A seed that is one `Let` of one literal | Q3 | Read as "the seed is no number": a triangular sum over a computed zero is not read. Silent | None known |

The open fault, for row 1. The step of a traced row loop has three branches now [plan]:

```
new        when row == r && col < r
S[r, col]  when row == r
S[row, col] otherwise
```

The middle branch loads, where it holds, the very cell the last one loads. So the step keeps those cells, and the
question has the answer it always had. The reader counts branches and says no. The pin of that split is then neither
taken nor refused.

## The Tile lift: states (`tile/_fromloop.py`)

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 9 | `_added` | The last statement of a step is `+` or `-`, one term is the one load of the step before, its index `s - 1` as written | Q5 | Silent: a running sum stays a recurrence and takes no reduce schedule | None known |
| 10 | `_from_zero` | A seed that is the literal `0.0` or `0`, alone or in one statement | Q3 | Silent, as row 9 | None known |
| 11 | `running_sums`, `_unobserved`, `_observers` | Calls whose arguments are the bare loops of one nest; a stored value computed from the running total alone | Q11 | Silent in `_unobserved`; an error in `_observers` where the lift meets it itself | None known |
| 12 | `carries` | A loop with the same axis name as the state's store has in its first index | Q1 | Silent: the loop is not the steps | None known |
| 13 | `_read_a_step_back` | `next_step` of every load's first index is the step | Q2 | Silent: the kernel is not launched once a step | None known |
| 14 | `read_whole`, `seed_read` | A seed of exactly one statement, a load or a constant | Q3 | Silent in `read_whole`: not launched. `seed_read` asserts | None known |
| 15 | `peeled_steps`, launched | One outermost loop that is the steps of every state | Q1 | `None`, silent: no launched form, so no split and no fragments | None known |
| 16 | `steps_outside` | A store of a state at `next_step(step)`; a seed stored at slot `0`; loads at the store's position, entries compared as written | Q7 | Silent and slow: the rounds run in order | None known |
| 17 | `_steps` | Exactly one loop that stores the state at the next step; loads inside at `step` or `step + 1`; every other load at the last slot, a literal | Q6 | Silent: every step keeps a slot | "A state takes more slots (2 for 1, 6 for 2)" [plan] |
| 18 | `_changed_alone` | A `Select` with exactly two branches, the kept one a load of the state at `(step, *cell)` as written. The rest is asked of the integer polyhedron | Q4 | Silent: two slots in place of one | The same line of the plan. I could not tell which of rows 17 and 18 gives which count |
| 19 | `in_order`, `_steps_apart`, `same_position` | Index entries of a store and a load that are equal as written | Q7 | Mostly to the safe side: rounds run in order | None known |
| 20 | `_typed_states` | `value_dtype` finds a type for the recurrence; where it finds none the load keeps no type and reads as f32 | Q13 | Silent, and a load can take the wrong width | "A half-precision state is kept in an f32 buffer", open [plan]. That this row is its cause is a guess |
| 21 | `block_positions`, `own_shared_shapes` | Index entries equal as written in every store and load of a buffer | Q16 | Silent: the buffer is not held in shared memory | None known |

## The Tile lift: loops, axes and reductions

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 22 | `_fromloop._peel` | Loads, assigns, inits, lets and selects, then exactly one loop and nothing after it | Q15 | Silent: the grid stops there and a kernel is one block | "A recurrence kernel lifts with no grid", about 8 tests with rows 17 and 18 [plan] |
| 23 | `_factor_products`, `product_spine`, `_decode_split` | The summand is a product, by its defining assigns, of two operands that cover every statement | Q10 | Silent: a general reduce, no tensor cores | Two-channel contractions became one-channel, 4 tests [plan]; the reading they pass through is this one [mine] |
| 24 | `_orient` | Two slabs are ordered by their layout; a computed operand keeps the order the nest gives | Q10 | Silent: the operands stand the other way round and byte-slab staging does not apply | The passes `ARCHITECTURE.md` tells this story of a cut piece |
| 25 | `_slabs` | An index that reads a value the step or an outer level defines is a gather | Q19 | Error later: a coordinate with no extent | None known |
| 26 | `_free_axes._divisors`, `_split_once` | `i / H` and `i % H` as written, in both operands of a pair | Q14 | Silent: the head stays inside the row | None known |
| 27 | `_free_axes._fuse_once` with `_fuse_pair`, `_free_chain`, `_held_whole`, `_sides_alone`, `_stored_whole`, `_folds_clean`, `_access_ok` | Two loops perfectly nested, or with loops alone between them, and no `/` or `%` left after the change of variables | Q14 | Silent: locked off the warp tier | About 60 tests when the lift undid its own join, fixed [plan] |
| 28 | `_free_axes.one_loop_a_fold` | A fold over several loops that are the digits of one coordinate | Q14 | Error on an odd shape | `test_fold_loop_stores` [test] |
| 29 | `_free_axes.parts_over_their_trips` | A loop with a range that names no loop around it | Q18 | The loop keeps its range, and a later step refuses it | The lift refused a loop cut by region, fixed [plan] |
| 30 | `_free_axes.stores_beside_folds` | Plain stores that stand in the loop of a fold | Q15 | Silent: the fold is read with stores inside | The `xfail` case `fold_beside_store` and three cases of `test_fold_loop_stores` turn on the same choice of the form [test] |
| 31 | `_row._unit_positions`, `row_candidates` | An index entry that is the literal `0` at a dimension of size one | Q16 | Silent: a contraction with no row, so no tile | None known |
| 32 | `_row._store_ordered`, `_slowest_first` | The order of the loops in the index of the first store | Q17 | Silent: another grid order. Two stores in another order give another grid | None known |
| 33 | `_row._align_owned_sweeps` | Two regions that load one buffer with the same index, loop for loop, and sweeps of equal extents | Q15 | Silent: the piece stays as it was, one block | None known |

`lift_body`, `scan_from_loop`, `_lift_loop_op` and `extract_output_specs` walk every statement and turn it into a
term. They ask nothing by shape that could be missed: what they do not know is an error. They need the body.

## Readings on the Tile term, which is made from the form

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 34 | `ir/tile/ir.py`: `_dense_axis_suffix`, `_implicit_unit_row` | A reshape in an index, as nested `%` and `/` by literals in one order | Q14 | Silent: no row for a vector against a matrix | None known |
| 35 | `ir/tile/ir.py`: `promoted_sweep` | One axis name at one extent in the sweep of every store | Q15 | Silent: one block. Its text tells of a wrong value from one name at two extents, now refused | [code], its own comment |
| 36 | `ir/tile/state.py`: `own_cells`, `state_cells` | A load of the state whose entry is the cell itself. Tests of the path are asked of the polyhedron, but only to pick a branch of a choice inside the index | Q4 | Silent: no register fragments, no cell a block owns. `S[r, col]` under `row == r` is read as another cell | None known |
| 37 | `emmy-pure` `Fold::affine` | Each value of a step classed as free of the state, affine or neither; a read's cell compared as written | Q5 | Silent: no split | It took "not found" for "free of the state" and offered a split with wrong values, fixed [plan] |
| 38 | `tile/_twist.py` and `emmy-pure` `Fold::fuse` | A softmax or a mean by a recipe: the rest of a cone equals a pattern in its canonical form. `_factored`, `_hoist_invariant` and `_inline` try other spellings | Q21 | Silent: two passes in place of one. A debug log names the refusal | None known |
| 39 | `ir/schedule/mask.py`: `keys_ranged`, `select_masks`, `_key_bound` | A mask added to the score: a `where` over one comparison, a fill of at most `-1e4`, one reader | Q18 | Silent: every key is folded and then masked | None known |
| 40 | `ir/schedule/packing.py`: `match_packed_kblock_b`, `k_block_guard` | A `*` of a decoded byte and a scale, the scale's index in blocks of the summed axis | Q21 | Silent: no block-scaled tile | None known |

## The cut (`tile/_subroutine.py`, `tile/cut/030_cut.py`)

`030_cut` itself matches nothing. It takes seams and pins.

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 41 | `_value_seams`, `cuttable_seams`, `kernel_seams` | Each target of a call in the outlined kernel. The key is a hash of the subroutine | Q8 | Silent: other seams, other keys, and a stored row that names a seam no longer finds it | About 40 tests of the cut count other seams [plan] |
| 42 | `_stored_whole`, `_only_copied` | A value read by stores alone; a rest of the kernel that is loops, one load and stores of the same names | Q9 | Silent: a seam that only copies is offered. Its text says such a decision prices itself without end | [code], its own comment |
| 43 | `reduction`, `_folds`, `_sums_products`, `_indexes_only` | The result is an accumulator, or one bare rename of it; its value one name defined by a `*` | Q10 | Silent: the seam that hands a contraction its own kernel is not offered | None known |
| 44 | `_codes`, `_stored_as_codes` | A body of plain statements with exactly one decode of a value it computes | Q21 | Silent: the workspace holds decoded values, which are wider | None known |
| 45 | `_held_coordinates`, `workspace_orders`; `assembly.walk_orders` | The first call of a value, and which loops around it its arguments read | Q17 | Silent: another layout. The first call depends on the order of the statements | None known |
| 46 | `_regions`, `region_seams`, `join_pairs` | Names two stores both read; values both call | Q12 | Silent: other regions | About 40 tests, as row 41 [plan] |
| 47 | `_ahead_of_a_sweep`, `_repeats` | Values that take fewer values than the loops around their call have trips, bounded by ranges | Q8 | Silent: no full-projection cut | None known |
| 48 | `_can_keep`, `_owned`, `_grid`, `_rooted_calls`, `_bare` | Arguments that are a bare loop at one place in every call | Q16 | Silent: no `keep` | None known |
| 49 | `value_dtype`, `_returned`, `_promoted`, `workspace_dtype` | Types read off the statements of a value, one kind of statement at a time | Q13 | `None`, silent: no `keep`, or an f32 workspace | Row 20 |
| 50 | `_kept_last`, `_steps_read` | Every read of a recurrence at the literal of its last step | Q6 | Silent: a workspace with every step in it | None known |
| 51 | `_value_seams`, the pairing of two readings | The recurrences of `steps_written_out` and of the outlined kernel, in one order | Q1 | An error where the counts differ. Where the order differs, silent | None known |

## The split of a carried state (`tile/_split.py`)

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 52 | `_carrying_body` | The loop of the steps under loops of size one alone | Q1 | Silent: no split | None known |
| 53 | `_step_maps` | A reduce loop whose load of the state has the loop itself at the mixed cell, and a linear chain of assigns from `0.0` | Q5 | Silent: a probe walk in place of the step's own matrix. More work, right values | None known |
| 54 | `realize_carry_split`, the zero offset | After the normal form, every store holds a `Let` of `0.0` | Q5 | Silent: an extra kernel that stores zeros | None known |
| 55 | `_carry_stores` | Stores that name the step, or one store that is the state through plain copies | Q6 | Silent: no split | None known |
| 56 | `projection_distributes`, `_homogeneity` | A walk forwards that classes each value as linear in the running total | Q5 | Silent: no atomic finish | None known |
| 57 | `ops.carries_partition`, `merges_partition` | A window on an axis | Q18 | The split fires on its own piece again and again | A crash, fixed [plan]; `test_carry_split` |
| 58 | `state_ports` | Stores at a sum of coordinates and a number | Q6 | Assert | None known |

`realize_carry_split` writes every load of the state as `trip - 1`. That is safe only because `peeled_steps` refused
every other distance before it (row 13) [code].

## The shared helpers of recurrences (`ir/loop/assembly.py`, `emmy-ir` `body.rs`)

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 59 | `_one_back`, `in_step`, `next_step` | `x - 1` with a literal `1` on the right; arguments that are bare loops, or `0` on a size of one | Q2 | `None`, and each caller declines in its own way | None known |
| 60 | `step_parameter`, `stepped_at` | The one parameter the statements read the recurrence a step back from | Q1 | `None`, silent: no `keep` | None known |
| 61 | `own_steps` | Calls at one step, and others one step back from it | Q1 | Silent: a seam that is the kernel itself is offered, or one that is not is left out | None known |
| 62 | `_may_be_negative`, in `storing_nests` | An index of a step that can be below zero | Q3 | A step back that is not seen reads past the buffer. I could not tell whether it can happen | None known |
| 63 | `cells_around` | Per loop, the one argument every call takes that loop at, bare | Q16 | Silent: no `keep` | None known |
| 64 | `nest_of` | A chain of loops, each the last statement of the one around it | Q15 | Silent: the nest ends early | None known |
| 65 | `clamped`, `_inside` | An index whose range, from the loops around it, can leave the buffer | Q19 | A clamp too many, or a load outside. The range is asked and not matched, so I expect the first | None known |
| 66 | `Loop.reads_back` (`Body::reads_back` in Rust) | A store at an entry that reads the loop, and a load of the buffer at another entry that reads it too | Q7 | A load at an entry that reads no loop, `B[0]`, does not count. Row 19 adds that for the steps of a state alone. **Possibly a wrong value** [mine] | None known |

## Fusion's join

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 67 | `stored_value`, `_value_of_one_store` | An index that names no more than the loops around the store; read in digits first, then as it stands | Q9 | `NotSupported`, then the error "fusion cannot join" | None known |
| 68 | `_value_in_parts` | Each part's entry a bare loop or a literal, ranges over named loops | Q9 | The same error | The join refused a loop cut by region, fixed by this function [plan] |
| 69 | `stored_at`, `BodyAnalysis.observes_running_accumulator` | A store inside the loop that folds what it stores | Q11 | An error | None known |
| 70 | `splicer._layout_copy_inverse` | A body of loops, one load and one store, digits compared as written | Q9 | Silent: the copy stays, and a reduction is read through `/` and `%` | None known |

`010_merge_loop_ops` reads the graph and no body. `020_type_loads` and `095_bind_constants` look at each load alone.

## The other passes and the backends

| # | Where | What it matches | Asks | Written another way | Shown by |
| --- | --- | --- | --- | --- | --- |
| 71 | `090_spell_store_rounding._accum_dtype` | A stored value that is an accumulator, or a load of a private buffer that holds one | Q13 | **Wrong value**: the rounding of an f16 store is lost in fusion | It read a call and skipped. Fixed by reading `written_out`: 3 tests, 13 corpus cases [plan] |
| 72 | `ir/loop/ir.py`: `_bind_symbolic_axes` | A load whose entry is a bare loop of a named size | Q16 | Error | None known |
| 73 | CPU `codegen._nest`, `_parallel`, `_tiles`, `_split_k` | One chain of loops, one reduce loop innermost, few statements between | Q15 | Silent and slow: the serial strategy | None known |
| 74 | CPU `codegen._disjoint`, `_independent` | Every store names the loop | Q7 | Its text says `out[i // 2]` "is not caught", and relies on the lowering to write each cell once | [code], its own comment |
| 75 | CPU `codegen._observes_running_value` | A reader of the accumulator inside its loop | Q11 | To the safe side | None known |
| 76 | CPU `codegen._f4_chains` | `acc += x * (pair[bits] * scale)`, statement by statement | Q21 | Silent and slow | None known |
| 77 | `ir/schedule/cpu.py`: `accumulators` | The count of `Accum` statements | Q20 | Silent: other register tiles | None known |
| 78 | `search/features.py`: `structure_features` | Counts of loads, stores, loops, operations and trips | Q20 | Silent: the priors read other numbers | The prior tests are in `tests/stale_goldens.py` for the stored files |
| 79 | `backend/paging.py`, the inspector | What an index is computed from, closed over the statements | Q19 | Error | None known |
| 80 | `backend/cuda/compare.py`, the rows of a scatter | A loaded name that stands in a store's index itself | Q19 | Silent: a bench draws rows that are not distinct | None known |

The host runner (`ir/loop/runner.py`) matches nothing. It takes the kernel written out with its states stored, and
renders every statement [code].

## One place inside the form

`normalize/seeds.rs`, `ahead`: a `Select` with exactly two branches, the second `true` and a load of the state one step
back at its own cell; the first pins a coordinate to the step. It is row 1 again, in Rust, and it asks Q4 and Q3. It is
no reader after the form, so it is not counted. It matters twice: a miss there changes the form (the coefficients stay
loads of the state), and row 5 then misses for that reason.

## What the tests show, in short

- **Walk:** 7 tests of `test_compose_walk`, an `AttributeError` among them [plan].
- **Cut:** about 40 tests that count or name seams [plan]. They would move with any change of what is a name. They pin
  today's text and are no fault of the reader.
- **Recurrence kernels:** about 8 tests for the lost grid and the slots, and about 8 for chunks that do not roll [plan].
  The second group is the form's, not a reader's.
- **`tests/stale_goldens.py`:** its names wait for the stored files, not for a reader [test]. The serving lane's rows
  "name schedule sites the kernels no longer carry", which is a key that moved with the form.
- **`xfail` marks with such a reason:** `fold_beside_store.loop`, `operands_that_read_one_value.loop`, and `_DIFFER` in
  `test_fold_loop_stores.py`. All three are about which loops the form shares (Q15). `_NO_FILL` in `test_sweep_tile.py`
  ("the state's product is read directly, so its two-slot fill is not offered") is about staging; I did not follow it.
  I looked at the marks under `tests/compiler` that a search for `xfail` finds, not at each test.

## What I did not read

- `lowering/kernel/*` and `lowering/materialize/*`, 11,000 lines, but for `_registers.py` in part. They take Kernel IR
  or the scheduled Tile term. `_registers.py` reads `TileOp.resident_state` and no text. I expect more matches of index
  text there (`_tiling`, `_stage`, `split_addressable`), and they read a term made from the form.
- `ir/tile/ops.py` in most parts, `ir/schedule/classic/*`, `staging.py`, `choices.py`, `catalog.py`.
- `emmy-pure` beyond the views of a fold and the head of `fuse.rs`. `emmy-ptx`, which takes Kernel IR.
- The steps of the form itself. They are what the line replaces.
- `search/golden/restamp.py`, `wire.py` in most parts, `provenance.py`, `db/*`. They join on identity, not on shape.
- `_split.py` between its forks and `_walk_split_forks` in part, and the tests beyond those named.

# Part 2: the questions

"Means" counts ways of asking that can disagree. **Several** marks a question two passes can answer differently today.

| Q | The question | Rows | Means |
| --- | --- | --- | --- |
| Q1 | Which loop is the steps of this state, and is it the kernel's own? | 7, 12, 15, 51, 52, 60, 61 | **Several**: axis name; one outermost loop; the parameter read a step back; the pattern of calls; order in a list |
| Q2 | How many steps back, and at which cell, is each load of the state? | 13, 59 | **Several**: `x - 1` as written; the affine form of `next_step`; `_past` in the walk reader |
| Q3 | What does a state start from, and which loads of it still find that? | 5, 8, 10, 14, 62 | **Several**: count of statements; a list of literals; a range below zero; `seeds.rs` |
| Q4 | Which cells does a step change, which does it keep, and which may one block own? | 1, 2, 6, 18, 36 | **Several**: two branches, twice; per path with the polyhedron; `seeds.rs` |
| Q5 | How does a value depend on the state: not at all, by adding, linearly, otherwise? | 3, 9, 37, 53, 54, 56 | **Several**: six walks over the values |
| Q6 | Which steps does anything read, and how many must be held? | 17, 50, 55, 58 | **Several**: slot numbers; the literal of the last step; the step's name in an index |
| Q7 | Does a round of this loop load what another round stores? | 16, 19, 66, 74 | **Several**: entries equal as written; another entry that reads the loop; the loop named in a store |
| Q8 | Which values are computed once and read in several places, over which coordinates? | 41, 47 | **Several**: calls of the form; values against trips |
| Q9 | What value does this kernel store at a cell, and is it only a copy? | 42, 67, 68, 70 | **Several**: a subroutine; a choice of parts; a body of one load and one store |
| Q10 | What is this reduction: its loops, its sum, its two factors and what each reads? | 4, 23, 24, 43 | **Several**: four statements; the spine of a product; one `*` |
| Q11 | Does anything read a running total before its loop ends? | 11, 69, 75 | **Several**: three walks |
| Q12 | Which outputs share work? | 46 | One |
| Q13 | What type has this value, and does a store narrow it? | 20, 49, 71 | **Several**: `value_dtype`, `assign_dtype` of the term, the accumulator's own type |
| Q14 | Which loops are one axis, and is it read whole or in digits? | 26, 27, 28, 34 | **Several**: `/` and `%` as written, in three functions, and the form's own digits |
| Q15 | Which loops do the stores share, in what order, and what stands between them? | 22, 30, 33, 35, 64, 73 | **Several**: last statement; exactly one loop; axis names; equal loads |
| Q16 | Which loop walks this coordinate alone? | 21, 31, 48, 63, 72 | **Several**: a bare loop; digits of a block; the literal `0` |
| Q17 | In what order does the reader walk the cells of a value? | 32, 45 | **Several**: the first store; the first call |
| Q18 | Over which range does this loop walk, and is it a part of a longer one? | 29, 39, 57 | Three questions of one kind: a range, a mask that is a range, a window |
| Q19 | Is a load inside its buffer, and which index entries are loaded values? | 25, 65, 79, 80 | Not in conflict: a range for the first, uses for the second |
| Q20 | How much work does the kernel do? | 77, 78 | Counts of statements |
| Q21 | Is this value a known formula (softmax, a mean, a packed decode)? | 38, 40, 44, 76 | A pattern each, for a formula each |

Where two means can disagree and it matters most:

- **Q4.** `own_cells` follows each path of the choices, and so takes three branches. `walks` and `_changed_alone`
  take two. So the lift can say which cell a block owns in a kernel the split and the slots do not read [code]. And
  `own_cells` does not see that `S[r, col]` is `S[row, col]` where `row == r` [code].
- **Q5.** `_homogeneity` has no word for "affine", `Fold::affine` has. A step the one refuses the other takes [code].
- **Q7.** `reads_back` and `_steps_apart` differ on a load that names no loop [code].

# Part 3: what answers each

"The line" is what `plans/straight-line.md` says its description holds. "Computed today" is what the three readers do.

| Q | What of the line answers it | Computed today by | What is missing |
| --- | --- | --- | --- |
| Q1 | The roll, a reader of its own after the names | **Nothing.** `names.rs` prints today's recurrences as `state`, read off the form | The state with its step loop |
| Q2 | The load's index less the step | **Nothing.** `StoreNest.loads` holds loads with their cells, but a state of its own is no buffer there | The distance and the cell of each load |
| Q3 | The seed as cells of the state's buffer, one ahead of the first step (`NestedFold`, in Lean only) | **Nothing** | The seed, and the loads that still find it |
| Q4 | A question to the decision: under this test, is this cell the state's own? | **Nothing** in the line. The decision itself is there (`IntegerPolyhedron`, `decided_where`) | The changed and the kept cells |
| Q5 | The step's value as a term | `stores.rs` `value_at` holds a value as statements, private; `StoreNest.kind` as text | One walk over a term that says how it depends on a name |
| Q6 | The loads of a state from outside it | **Nothing** | The steps read outside. How many slots follows from it and Q4 |
| Q7 | Levels: is a cell loaded ahead of its store | `levels.rs`, for the loops stores share. Its answer is a text | The answer per loop, and own buffers stored more than once |
| Q8 | Names: a kind at two places, over a nest of coordinates | `names.rs` `names_of_values`. 779 of 2,000 agree, with no verdict [plan] | The value behind a name, and who loads it |
| Q9 | The nest of a store and its kind | `stores.rs` `nests_of_stores`. 1,980 of 2,060 agree [plan] | The value handed out, not only its text |
| Q10 | The loops of a sum (stage 3) | **Nothing apart.** A sum is inside the text of a kind | A reduction with its loops, its range and its summand |
| Q11 | Outside: "order that is the meaning" | **Nothing** | A mark on the store. Then nobody searches for it |
| Q12 | Names that two stores load | Follows from Q8 | The loads per name |
| Q13 | Nothing. The line lists types as not carried | **Nothing** | A type on each load, constant, name and store |
| Q14 | Digits of a coordinate, solved ahead of the nests | `stores.rs` `digits_read` and `StoreNest.digits`, inside the crate | The answer in the open. That two axes may be joined for a tile is the lift's |
| Q15 | Shared loops by levels | `levels.rs` `loops_of_stores`, 1,760 of 2,060 [plan], as text | The tree as a structure, and reductions in it |
| Q16 | The index of a store or a load over the coordinates of its nest | `stores.rs` `solve` | Nothing for stores. For a value: as Q8 |
| Q17 | The one order of the kernel's axes (step 5 of the line) | `levels.rs` `items`, private | The order in the open |
| Q18 | The ranges of a nest | `StoreNest.ranges` | **The window**, which the line lists as not carried. A mask as a range is a pass's rewrite |
| Q19 | The set of cells of a load | Ranges only | A load under a test, and the mark that an entry is a loaded value |
| Q20 | Nothing, and it should not | Nothing | Counts are of the body that runs |
| Q21 | Nothing, and it should not | Nothing | A formula is a pattern over a term |

What the description lacks, the ones that matter first:

1. **The state.** Six questions (Q1 to Q6) and the open fault. The proofs have a reader of states (`NestedFold`) whose
   file lists what it does not read: a literal factor, a gate on a loaded value, a state that runs down, a chunk loop,
   a state stored over its own seed [plan]. So the code cannot wait for the proof, and has to say where it stops.
2. **Types and a narrowing store.** One fault gave wrong values and one is open.
3. **A value, handed out.** The three readers give a text or nothing. A pass that writes a kernel needs the value.
4. **A window on a loop,** and what a loop was told (seed, unroll, step). The passes here ask for the window alone. The
   unroll and the step are read by Kernel IR passes, which I did not read. So they are carried and not described.
5. **Levels as a structure.**
6. **A launched kernel.** Not needed. It is a way to run a kernel, not another kernel (`_row.launched`). Its body is
   the kernel's with the states stored. A pass that launches should ask about the kernel, and write the launch after.
7. **A chunk loop.** Nothing speaks of it, and no reader here asks for it. The form should answer first.

# Part 4: the design

## In plain words

The description is one value, made from a kernel once and never changed. It says what the kernel computes: which cells
each store fills and with what, which values are computed once, which states it carries, and which loops are shared. A
pass gets it beside the body. It asks the description what is true, and takes the body only to write another one.

Three rules:

1. **An answer is a fact or "no".** "This step is no sum over the rows above" is an answer, and the pass goes on.
2. **"I cannot tell" is an error that names the question.** It is never "no", and never a default.
3. **A value is handed out as a subroutine over its coordinates.** That type exists, so a pass writes from it with the
   tools it has, and nobody looks up a statement by a name.

## The Rust side

It lives with the readers, in `crates/emmy-ir/src/normalize/`. Each field is there because a question above asks for
it, named on the right.

```rust
/// What a kernel computes, read once.
pub struct Description {
    pub stores: Vec<StoreNest>,       // Q9, Q14, Q16, Q18: exists; the value is to be handed out
    pub states: Vec<State>,           // Q1 to Q6: new
    pub names: Vec<Named>,            // Q8, Q12: exists as text
    pub reductions: Vec<Reduction>,   // Q10: new
    pub loops: LoopTree,              // Q7, Q15, Q17: exists as text
    pub carried: Vec<Carried>,        // a store outside the requirement, as written, with the reason
}

pub struct State {
    pub step: Arc<Axis>,              // Q1; the axis keeps its window, Q18
    pub cells: Vec<Arc<Axis>>,        // Q1
    pub seed: Seed,                   // Q3: exists, a number or a subroutine over the cells
    pub changed: Vec<Changed>,        // Q4, Q5: where a step writes, and what
    pub loads: Vec<StateLoad>,        // Q2, Q3: the loads of the state in its own step
    pub read_at: ReadAt,              // Q6: every step, or the last alone
    pub dtype: DType,                 // Q13
}

/// A step stores `value` at the cells where `test` holds. At every other cell it keeps what was there.
pub struct Changed { pub test: Expression, pub pinned: Option<(usize, i64)>, pub value: Subroutine }

/// A load of the state `back` steps behind, at `cell`. `seed` where no step before this one changed that cell.
pub struct StateLoad { pub back: i64, pub cell: Vec<Expression>, pub seed: bool }

pub struct Carried { pub store: Arc<Statement>, pub why: String }   // Q11: a scan's store is one

pub struct NotTold { pub question: &'static str, pub place: String, pub why: String }
```

How a branch of a step is put into "changed" or "kept" is the heart of it. A branch is kept where its value is a load of
the state one step back and the decision says, under the branch's test and the failure of the branches ahead of it, that
each entry of the load is the cell's own. No branch is counted. The middle branch of the traced row loop is then kept,
because `row == r` is its test. `decided_where` takes the failed tests already [code]. I expect it to answer this case,
since what is asked is the test itself, but it has not been tried.

How a value depends on a state (Q5) is no field. It is one function over a term, `depends(value, on) -> Free | Adds |
Linear | Affine | Other`, in place of the walks of rows 9, 37, 53 and 56.

## The Python side

One object with the same fields, made by one function and kept on the kernel as a memo, never stored with it. A kernel
fact is computed, never stored: that rule of the repository holds here.

```python
found = described(kernel)            # LoopOp or TileOp; one reading per kernel
state = found.state(name)            # KeyError is a bug in the caller
state.changed, state.loads, state.seed
found.nest_of(output)                # raises NotTold for a store carried through
```

A launched tile gives the description of its kernel, with its states as recurrences (`TileOp.loop_body`). So the walk
reader and the cut read one thing, where they read a buffer and a recurrence today.

**It can be filled from today's form.** Today's form already holds a state as a recurrence with a seed. So `states` can
be read from the form now, and from the meaning after the switch, behind the same fields. The passes that read it do not
notice the switch. This is the reason not to wait.

## What becomes of today's readings

| Reading | What it is | After |
| --- | --- | --- |
| `loops_in_their_digits` | A question under another name: is an axis read whole or in digits (Q14)? | Goes, once `StoreNest.digits` is handed out and the cut and the join ask it |
| `reductions_outlined` | A question: what are the reductions (Q10)? The cut also cuts that body | The question goes to `reductions`. The body stays until the cut writes from the description |
| `steps_written_out` | A question: which values belong to a step (Q1, Q8)? The cut and `storing_nests` also rewrite it | As above |
| `stored_values_in_place` | A question: what does this store hold (Q9)? | Goes, once the join takes the value of a nest |
| `written_out` | **A different body, truly needed.** The lift makes a term of every operation; the runner, the CPU generator, the features and identity read what runs | Stays |
| `stored_in_place`, `storing_nests` | **A different body, truly needed:** a state as a buffer, to run or launch | Stays. It is written from a state |
| `optimize_body` | The steps of a Kernel IR body | Not touched |

## When the description cannot answer

- The question raises `NotTold`, with the question, the store or state it was asked of, and the reason a reader gave.
  `Stores.untold` has reasons of this kind already.
- The lift, the cut and the join do not catch it.
- **One place may: the code that builds a fork.** A split is an offer, and a kernel without it still compiles. Raising
  there would stop programs that compile today, a gated state among them. So the fork keeps the reason as a refusal: it
  is shown with the arms, and a pin that names the missing arm raises it. This closes "not taken, and not refused". It
  is the one softening of rule 2, and the owner should say whether it stands.
- A gate counts them: every kernel of the goldens' programs, one line for each `NotTold`, held to a stored list. Then a
  change of the form that loses an answer is red on the day it is made.

## What it does not cover

- **Rewriting.** `cut_subroutines`, `clamped`, `recurrence`, `realize`, the composition and the lift write bodies. They
  take bodies.
- **A store outside the requirement:** at a loaded index, repeated at a cell, or two that may fill one cell. It is
  carried through and said. About 3 in 100 golden kernels hold one [plan].
- **Formulas** (Q21) **and counts** (Q20). A pattern over a term is the right tool for the first. The second is about
  the body that runs, and the priors are fit on it.
- **Decisions.** Whether two axes are joined for a tile, which operand is A, which layout a workspace takes. The
  description says what is true, and the pass chooses.
- **Kernel IR.**

# Part 5: the order

## First: the walk reader, with the state it reads

Why this one:

- It is red today, for a reason that is its own.
- It is small. `walks` and `_sum` are about 75 lines, and one place calls them.
- What it needs, the state, is what the most other places need next.
- It moves no identity and no golden: the form is not touched.
- It tests the idea at once. If the state cannot say "kept" for the middle branch, the design is wrong, and little is
  lost.

One limit to say plainly. Three things have to hold for the 7 tests, and I checked none by running: the decision
answers the middle branch; the coefficients, which stay loads of the state because `seeds.rs` does not fire, are read
as loads that still find the seed; and the test's own pins, which store the coefficients by a cut, still name seams
when the coefficients read the state. If the third fails the reader is mended and the tests stay red.

There is a smaller mend of the same fault: join neighbour branches in the form where the decision says they load one
cell. It is one comparison and the owner's call [plan]. It changes the form, so it re-keys kernels. It should
mend rows 1 and 5 and `seeds.rs` at once, and row 18 where its third branch is of this kind [mine]. It leaves every
reader as easy to break as before. The two do not exclude each other.

## The steps

Sizes are my estimates from the lengths of the functions. "Tests" are the files that hold the behaviour, with their
count of test functions.

| Step | What moves | Needs the switch | Size | Tests that move or hold it |
| --- | --- | --- | --- | --- |
| 1 | `states.rs`, its Python face, `NotTold`; rows 1 to 8; the pin that is refused | No | +300 Rust and binding, 150 Python touched, about -40 there | 7 red of `test_compose_walk` (12); new crate tests |
| 2 | The other readers of a state: rows 12 to 15, 17, 18, 36, 50 to 52, 55, 59 to 61 | No | 350 touched, about -120 | `test_kept_value` (18), `test_resident_state` (11), `test_carried_cut` (10), `test_seam_past_a_recurrence` (4); the slots among the 8 red |
| 3 | One reading of how a value depends on a state: rows 3, 9 to 11, 37, 53, 54, 56 | No | 300 touched, about -100 | `test_carry_split` (19), `test_scan_observer`, the split tests |
| 4 | Types, one function for a value: rows 20, 49, 71 | No | 200 touched, about -50 | `test_spell_store_rounding` (9), the open half-precision test |
| 5 | The value of a store and what a reduction is, for the cut: rows 42, 43 | No, but a sum as a nest comes with the line | 150 touched | `test_cut_forks` (66), `test_subroutine_seams` (16) |
| 6 | The join asks a nest for its value: rows 67, 69, 70. Row 68 is deleted by step 6 of the line, not moved | The switch | 200 touched, about -100 | `test_splicer`, the kernel fusion cases, `test_maximal_fusion` |
| 7 | The cut's values are the names: rows 41, 46 to 48, 63 | The switch, after names have a verdict | 300 touched | The 40 red tests of the cut, rewritten once to ask what is stored and not how many seams |
| 8 | Axes and the grid from the loop tree: rows 22, 26 to 28, 30, 32, 33, 34, 64 | The switch, with levels as a structure | 600 touched, about -300 | `test_fuse_split_free_axes` (21), `test_fold_loop_stores`, the corpus |

- After each step the tree is green where it was green. Steps 1 to 5 change no form, so the form cases, the identities
  and the goldens must not move. If one does, the step is wrong.
- Steps 1 to 4 can change which arms are offered. That is wanted. A recorded row then stands beside new arms with no
  measurement, and the prior decides among those.
- Step 7 moves seam keys, as the switch does. They should move once, together.
- Rows 16, 19 and 66 (rounds of a loop) are left out. They are on the safe side but for one case, and the right answer
  is the levels'. The one case should be tested now, apart from all this.

Not moved at all: rows 21, 25, 29, 31, 35, 39, 40, 44, 45, 58, 62, 65, 72 to 80, and row 23 with 24, 38 and 57. They
ask about the buffer, the term or a formula, or they already ask the range or the window. Rows 10 and 11 follow row 9 in
step 3. Row 74 should ask whether a store fills a cell once, which the nest of the store says. It is a small fix by
itself.

## Step 1, done 2026-12-27

- `state_step` (`normalize/states.rs`) says which cells a step changes and which loads of the state still find its
  seed. `NotTold` names a question it cannot answer. Rows 1, 2, 5 and 6 ask it, or ask the polyhedron of the whole test.
- The 7 red tests of `test_compose_walk` pass. All three things that had to hold did: the decision says "kept" for the
  middle branch, the coefficients find the seed, and the test's pins still name their seams.
- A pin that asks for a split the step does not allow raises the reason. Without a pin the reason goes to the debug log.
- Smaller than designed. There is no `Description` object and no field for the distance back, the type or the steps
  read: no pass of this step asks for them. Step 2 adds what it asks for.
- Not moved: rows 3 and 4 (the sum, with step 3), 7 and 8 (one outermost loop, a seed that is a number). They match as
  before. `seeds.rs` keeps its two branches, since a change there changes the form.
- No form, identity or corpus case moved in the tests run. The whole suite was not run.

## Step 2, done in part 2026-12-27

- **The lift writes a step as what it does.** `cells_kept` leaves one branch for the cells a step keeps, and
  `from_the_seed` reads the seed where a load still finds it. Every reader behind the lift then meets one spelling.
- `state_step` is two questions now, `state_step` and `seeded_loads`, so an answer to one is not lost with the other. It
  looks through copies, and reads a kernel that holds the seed in its first slot.
- **Row 18, the slot of a triangular solve:** one slot again. It was the third branch and the row read as the state's.
- **Row 36, the cells by what a step does:** a traced row loop's column is no longer read as one the step mixes, because
  its coefficients come from the seed. The function is as it was. Register fragments decline that step all the same: its
  sum walks a triangle.
- **Row 17 is no reader's fault.** The kernel that reads the state for a second output takes a slot a step (6 for 2),
  because the form stands that output's loops outside the steps. It waits for the loop tree, step 8, as do the grids of
  `test_shared_carry` and of the loops that run in order.
- **Not moved: rows 12 to 15, 50 to 52, 55, 59 to 61.** They read indexes our own code writes one way, `s - 1` and
  `s + 1`, and no fault of theirs is known. Moving them mends nothing. The same rows of `test_kept_value` stay red for
  the seams they count, which is step 7.
- A program of the tests read a row no step had written, where it meant the row an earlier step wrote. It is mended.

## Step 3, done in part 2026-12-27

- **One reading, `depends`,** in the crate's `depends` module. A value is `a * state + b`, and which of the two parts it
  has says free, linear, affine or zero. Rows 37, 53, 54 and 56 ask it, and their own walks are gone.
- **Row 56 had a fault, in a common program.** `x.sum(-1).int()` split over blocks with an atomic add gave
  `[31, -6, -31, -33]` for `[32, -5, -32, -34]` on an RTX 5090: a conversion was read as linear whatever its type, and
  the parts were cut to whole numbers before they were added. A conversion to a whole number is now neither linear nor
  affine, so the atomic arm is refused and the arm with a second kernel stays. Row 37 took the same conversion for
  affine. Row 56 also looked at the first store alone, and now looks at every one.
- **Row 54** no longer normalizes a kernel to see whether it stores zeros. The reading says the step adds nothing.
- **Not moved: rows 3, 4 and 9 to 11.** They take a sum apart to build another kernel from its terms, which is not the
  question how a value depends. No fault of theirs is known, and `Adds` would have them as its only readers.
- Open: a sum rounded to half precision ahead of an f32 store still takes the atomic arm, and rounds once a part.

## Step 4, done 2026-12-27

- **One reading of a value's type, the crate's.** `Subroutine.held_dtype` says the type a buffer of a value holds. It is
  the reading the normal form already used, asked for what the source gives: a square and a sum of `f16` values are
  `f16`, where the compiler computes them at `f32`. Rows 20 and 49 ask it, and the walk over the statements in
  `_subroutine.py` is gone.
- It is given the types of the kernel's buffers. The tools that lift a stored kernel by itself (the pools the priors
  rank, the candidate files) run no pass that types its loads first, and without the buffers a cut there found no type.
- **No known fault was mended.** Over the corpus and the 39 golden files the two readings were asked of 42,000 values.
  They differ on 15, where the old walk had no type and this one says `f32`. 27 large kernels took over 100 seconds each
  and were not compared. The gain is one reading fewer.
- **Row 20 is the mend of the half-precision fault, not the fault.** The open test passes. With `_typed_states` switched
  off it fails, and so does the integer count beside it: their states stand in an `f32` buffer.
- **Row 71 is not moved.** It asks whether a stored value is an accumulator, which a type does not say, and it runs
  before any load says its buffer's type.
- Not joined: `edge_dtypes` and `cone_stat_dtypes` (`ir/tile/ops.py`) read the types of a term, not of a body.

## Go or no-go

**Go for steps 1 to 4.** The state is asked for by the most means, it misses silently, it holds the open fault, and it
is independent of the line. What it costs: the core grows by about 300 lines at step 1, and by my estimates that is paid
back by the end of step 4 and no sooner. If step 1 does not make the walk read, stop there and take the smaller mend.

**Wait with steps 5 to 8.** The names have no verdict and levels are a text. A pass moved now would be moved twice.
Decide them at step 9 of the line, when it is read again.

**No to moving every pass for its own sake.** A third of the places are fine as they are: their question is about
an index, a formula or a count and not about the kernel's meaning.

What would change my mind: if the owner takes the mend in the form and no other form with three branches is expected,
the urgent reason for step 1 is gone. Steps 2 and 3 then stand on tidiness alone, and I would leave them for the switch.

## What a run would settle

None of these was run. Each needs an extension built from the tip.

1. **Does the decision say "kept" for the middle branch?** A crate test in `states.rs` with the three branches above,
   and `decided_where` asked of `row == r` with the first branch's test among the failed ones.
2. **Which test of `walks` says no first on the traced row loop?** `pytest tests/compiler/passes/test_compose_walk.py
   -k traced_row_loop`, with a stop in `walks`.
3. **Does a loop that stores `B[i]` and loads `B[0]` run its rounds at once?** A case beside `test_kept_value` with a
   kept value read at its first cell in the same loop (row 66). If a kernel can hold it, it is a wrong value.
4. **Is row 20 the half-precision fault?** Settled in step 4: it is what mends it.
5. **Which of rows 17 and 18 gives the extra slots?** The slot tests of `test_kept_value`, one at a time.

## For the owner

1. **An offer that cannot be told:** a refusal on the fork that a pin raises (my pick), or an error always?
2. **The middle branch:** the reader (step 1), the form, or both? My pick is step 1 first, since it re-keys nothing.
3. **The tests of the cut** pin a count of seams. Should they ask which values are stored, from step 7 on?
