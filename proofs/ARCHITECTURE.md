# The proofs under the normalizer

A Lean 4 project, apart from the Python package and the Rust crates. It says when two kernels are one computation, how
a program finds that out, and which rewritings keep what a kernel computes. **Which kernel it is, is read off what it
computes, and never off how it was written.**

**The design in force.** [`THEORY.md`](NormalForm/Core/THEORY.md) has it on one page, and "The key" has the reasons.

- **A key decides.** Each kernel gets a key, a hash of what it stores. Two kernels with one key are one kernel, and
  nothing is compared behind it. Two keys mean "not told", and not "two kernels".
- **Every trip and every named size is free in it.** A loop is read once, with a name for its trip, and a size is such a
  name too. So one key is one kernel at every trip and at every size (`free_key`, `free_kernel`).
- **The names of the buffers are not in it.** Each buffer has a label that is computed from the kernel. If all labels
  differ, they also say which buffer of the one kernel is which of the other.
- **A reader hands the key all that the kernel says, or refuses the kernel.** What it leaves out no theorem sees:
  see "What a reader must hand the key". What the code of the key can get wrong itself is in the section behind it.
- **No particular body is asked for.** A writer may take any step that is right, and its body is checked.

*What is not covered.* These proofs are about a model, not about the code. They share the opset and the laws with the
`emmy-ir` crate, and not its form. That a program reads a kernel rightly, and that a hash tells two values, is not
proved. For the key with every trip free the proofs leave out loops with a carried state, types, windows, tests on
loaded values, and a load of what the kernel stores. Some of these have theorems of their own, about a run with every
trip in it. "What is not covered" has the full list.

There are also three main statements, on a small language with one size, no tests on loaded values, no types and no
recurrences. There one computation has exactly one normal form. They are not the design in force. `uniqueness_by_laws`
is the ground that the key stands on: it says that the laws and the table settle what is one computation.

*How to read this.* For one question start at the table below. For the main result read "What a kernel computes". For
what was decided read "Decisions". What was once the rule is under "No longer in force" there, and nowhere else.

*Two words.* A **fingerprint** is the hash of a run of a kernel, with any values for its loads. The **key** is the
fingerprint that decides: every trip and every size is free in it, and labels stand in the place of the names.

## Which theorem answers which question

Each group names the files it speaks of. A theorem stands in one of them, or in the file behind its name. A
*whole-number sum* is a number plus a whole multiple of each coordinate. A *reader* is given a meaning and returns one
description of it, or none. *Decided* in the third column means that a program answers whether a set of trips is empty:
see "The decision procedure".

| Question | Answer | It assumes |
| --- | --- | --- |
| **The main result:** `Opset`, `Meaning`, `Normal`, `Statements`; proved in `Terms`, `Index`, `Roll`, `Main` | | |
| Do two kernels compute the same thing? | Exactly when their normal forms are the same: `uniqueness_by_laws`, `uniqueness` | Well-formed kernels of the proved opset |
| Has a kernel a normal form, and how many? | Exactly one: `existence` | The same |
| **A kernel as nests:** `Core/Reader`, `Core/Nested`, `Core/NestedFinds`, `Core/NestedExamples`, `Core/Clamp` | | |
| Which nests of loops say what a kernel stores, and when are they found? | `nested_says`, `nested_finds` | The cells are nests, and the loads tell the loops of each reduction apart |
| Why does a thing have one form? | The reader sees the meaning alone: `Reader.one_form`. More guesses change no form: `first_grows` | Nothing |
| **The key:** `Core/FreeTrips`, `Core/RunningSum`, `Core/OtherTrip`, `Core/FreeKernel`, `Core/FreeKey`, `Core/FreeTripsExamples`, `Core/KeyDecides`, `Core/Hash`, `Core/HashExamples`, `Core/HashLabels`, `Core/Leaves`, `Core/OwnFolds`, `Core/TestedTrips`, `Core/TestedTripsExamples` | | |
| Is one key with every trip free one kernel? | Yes, up to names and at every size: `free_kernel` | No two buffers of a kernel have one label, and the named sizes are free |
| May a loop be run once, with its trip kept free? | Yes, to any depth: `free_key`, `free_tells`, `free_decides` | A loop has another number than a loop around it that its body depends on, and its fold says which |
| May the step of a recurrence be run once, at a free step and a free cell? | Yes, also inside loops and other recurrences: `free_key`, with `walk_step` for what a recurrence computes | It is legal: a step reads the steps ahead of it. Its names have numbers that nothing else in it has. Where a test is settled by its range, every read is inside the range: `walk_inside` |
| May a key write a sum over a loop as a difference of two running sums? | Yes: `loop_sum`, `sum_running`. Then a loop that is cut, moved or turned is one statement: `runningSum_unique` | The loop has no fewer than no trips |
| What does a key have to say of one total of a loop whose folds read each other? | The folds that it reads, and those that they read, in any order: `own_folds`. One that reads no other is a plain reduction: `plain_total` | Exact numbers. For a maximum in a type that keeps the order: `rounded_maximum` |
| When is such a loop, cut in two, one loop for a total? | Where each of those folds goes on from what the first part left in it: `cut_own` | Nothing of the other folds |
| May a rule write the body of a loop again, with `a + d` or `d - a` for the trip `a`? | Yes: `put_value`, and for a whole loop `moved_inside`, `turned_inside` | No loop inside has the name of a trip that the new formula reads |
| Under `i == 1`, may a key read `X[1]` for `X[i]`? | Yes, in all that the test picks between: `pinned`, `pinned_times`, `pinned_choice` | Nothing for a number. For another name, that no loop shares its number: `put_right` |
| May a key tell a test by the trips it holds on? | Yes: `one_test`, and `alike_key` for the kernel. One spelling for each set of trips: `spell_holds`, `spelled_once` | The value is read inside the range alone. One spelling only from three trips on |
| Which buffer is which then, and which buffers are dead? | Those with one label: `free_match`, `search_ends`. A new label tells: `dead_told` | Labels that differ for all live buffers. For `dead_told`, for all buffers |
| Do the names of the buffers move a key? | No: `names_free`, `fingerprint_renamed` | Seeds by the labels |
| May first labels come from what is declared, and only tied buffers be marked? May one pass give several runs? | Yes: `short_search`, `round_follows`, `side_by_side` | What is declared moves with its buffer, dead buffers are out, and all runs of a pass take the trips, cells and branches of one |
| Are two kernels the same, with no form taken? | The same gives one fingerprint: `same_fingerprint`. With symbols for values also the other way: `fingerprint_exact` | For the other way, well-formed kernels. With numbers it holds up to a chance |
| When are two indices the same? | At every input that is allowed: `SameIndex`, `same_index` | Decided |
| **What a key does with a choice on a loaded value:** `Core/HashTests`, `Core/Graph`, `Core/WrittenChoices`, `Core/WrittenChoicesExamples`, `Core/WrittenByParts`, `Core/WrittenByPartsExamples` | | |
| How is an arm seen that no run takes? | By a second hash that takes no side: `both_arms`. A test as a value: `flag_says`. A store under a test: `held_says` | Nothing is drawn in it, and choices are in one form ahead of it |
| May a shared operation be written outside of a choice? | Yes: `join_says`, for all tests `written_says`, without all rows `quick_right` | "Kept apart" and "not read" are never a yes by mistake |
| **More that a key can do with a loop:** `Core/Outcomes`, `Core/OneForm` | | |
| Is one run for each outcome of the tests on trips enough? | Yes, for any tests: `outcomes_decide`, `outcomes_key`. Tests on one trip add up: `outcomes_add_up` | Every trip is free in each run, and the key says which trips have which outcome |
| Has the body of a loop one form, however its loads are spelled? | `one_form`, `form_exists` | One loop, and indices that are formulas in its trip |
| **Types, infinities, other operations:** `Core/HashTyped`, `Core/HashInfinite`, `Core/Ops`, `Core/OpsExamples`, `Core/OpsLaws`, `Core/OpsPass`, `Core/OpsPassExamples`, `Core/OpsCompact` | | |
| Have kernels with several types one fingerprint, and what do types keep apart? | Yes: `Typed.same_fingerprint`, `facts`. A rounding, and one sum at two types: `kept_apart`. A sum or a product at a narrow type, and at a wide one: `narrow_apart` | The loops have run. The other way is not proved |
| May a sum of literals be rounded? | No, or all values are one: `rounded_sums` | A sum has no order |
| And with a spelled infinity, or a function of a literal? | One computation has one hash, for every table of values: `Value.has_laws` | A loaded value is finite, and each hash has an exact number in the run |
| Is a minimum a maximum? What is a product over a loop? | `-max(-x, -y)`, with all the laws: `least_laws`. A factor for each trip: `trips` | A float type |
| What is an operation that the core does not have? | A head, an opaque function, or an expression of these: `heads`, `opaques`. It keeps its operands apart: `ordered_apart`, `three_apart`, `unordered_apart` | What a row needs of its operands is given |
| When are two expressions with such operations equal, and does a pass give them one result? | Exactly where their expansions have one spelling: `same_iff`, `same_core`. Yes, whatever rules it writes with: `pass_iff`, `pass_same`, `pass_twice` | One float type |
| **What a rewriting costs as floats:** `Core/Rounding`, `Core/RoundingExamples`, `Core/RoundingTypes`, `Core/RoundingStrict`, `Core/RoundingStrictExamples`, `Core/RoundingSoftmax`, `Core/RoundingRelaxed`, `Core/RoundingRelaxedExamples` | | |
| How far is a computed value from the exact one, and two ways to compute it from each other? | At most a growth less one, times the size of the terms: `computed_near`, `rewriting` | No value leaves its type, no divisor is lost, and each function has the error stated for it |
| Where does a typed expression round? | At the type that the operands give, and once more where another is declared: `read_exact`, `typed_rewriting` | The rule for types as it is read in the compiler |
| What does a rewriting by the laws cost, and which costs nothing? | The errors of both sides added: `laws_cost`, `table_cost`. Nothing: `Nearest.max`, `abs`, `neg_div`, `scale_max`, `shift_max`, `relu`, `less` | For nothing: a type rounds to its nearest number, alike on both sides of nought |
| A sum grouped another way? A softmax in one pass? | `groupings_cost`: its depth in roundings. `streamed_near`, `weights_near` | No weight falls below the smallest normal number |
| A matrix product with less precision? | `operands_cost`, `chunks_cost`. On average over the signs of the weights: `average_cost` | For the average, each sign is as likely as the other, and the sum is exact |
| An error in the scores of a softmax? | An error of `t` moves each weight by at most `exp(2 * t) - 1` of itself: `weight_moved` | The softmax itself is exact |
| When is a choice by a computed number the exact one? | Where the margin is more than the error: `decides`, `floors` | As for a computed value |
| **Two loops that are one reduction:** `Core/Twist`, `Core/TwistRecipes`, `Core/TwistMatch`, `Core/TwistMatchExamples`, `Core/TwistKey`, `Core/Shift`, `Core/ShiftRecipes`, `Core/ShiftLimits` | | |
| May two loops, where the second reads the result of the first, be one pass? | Yes, by a recipe: `one_pass`. A softmax and attention: `softmax_right`, `attention_right`. A variance: `variance_right` | Exact numbers. For a softmax, `exp` of a sum is a product, and a part starts from the kernel's own start. For a variance, the divisor is the number of items |
| Where does such a recipe match? | Where the pass gives the summand and the pattern one result: `find_right`. It finds every match: `find_all`, `find_text`. The weight may be found by its key: `find_key` | The score does not read the maximum, and a constant factor is taken out of the sum first |
| Can a recipe be derived? | Yes, where the summand has a shift law: `Law.recipe`, `Law.one_pass`. The softmax recipe is made so, and the derived variance has the values of the written one: `variance_derived` | Exact numbers. For the variance no part is empty |
| Which summands have such a law? | Exactly the finite sums of products of an item's factor and one of the first result: `law_iff_products`. A distance has none: `no_law`. Every state of a mean absolute deviation tells all the items: `no_state` | For the last, the state is brought from item to item |
| **Loops, with no trip listed:** `Core/Steps`, `Core/FoldDigits`, `Core/FoldDigitsRun`, `Core/Listed`, `Core/Solve`, `Core/Writing`, `Core/Siblings` | | |
| May this loop be rewritten so? | `step_keeps`, with `moved`, `swapped`, `in_digits`, `solved_keeps`; an operand that does not read the loop: `out_of_loop` | Old trips and new ones match one to one, and each does the same |
| May a fold over a loop run on across the nest of its digits? | Yes, with the same operations in the same order, for any fold and any number of them: `digits_run_on`, `radices_run_on`, and with a short last block `short_run_on`. A kernel stores the same terms: `digits_run`. Any such nest is one loop: `nest_as_loop` | No fold is read between the two loops, and each block starts where the one ahead of it ended: `blocks_run_on` |
| And a fold of folds, started again in each block? | It is the fold over the loop by the laws: `fold_of_folds` | The operation has no order. In a type that rounds it is another number |
| Is this the nest of the kernel? | `settled_read`; computed from an index: `solved_back` | One nest for each computation, each settled |
| Has a range one writing? | `ends_one`; the least of sums: `min_one`; a size alone: `size_one` | No range is empty, and a loop that is read takes two trips |
| Are these sibling loops one loop? | `judged`, `two_of_three` | A guess, decided |
| **A written body:** `Core/AnyNest`, `Core/AnyNestExamples`, `Core/FewestLoops`, `Core/RightSteps`, `Core/Repeats`, `Core/RepeatsExamples`, `Core/Roll`, `Core/RollExamples`, `Core/AnyOrder`, `Core/HashLoads`, `Core/HashLoadsExamples` | | |
| Which loops may share a body that is written from a key, and in what order? | Any that fit: it is read back as the key's text and computes it (`read_back`, `computes`), and two such bodies of one key agree (`one_key`) | A name stands behind what it is computed from, a fold behind its loop. The trip of a loop is new where it starts, and a fold reads the trip of no other fold in its loop |
| Which of the nests that fit has the fewest loops? | The one that a search finds scope by scope (`fewest`). Two loops that can be one are never better apart (`joined`) | The search is given every way to open a scope, and an opened loop leaves less to open |
| Is a body right at every size, with no run? | Where each step is right and every load is behind its store: `steps_right` | No cell depends on itself, and no value has a test on a loaded number |
| Does a written body do what its kernel does? | Where the two have one hash at each cell: `checked` | Every trip runs, no two values collide, and the numbers are not those that guided the writer |
| Is a value repeated, or a multiple of another? | Where every run says so: `repeats_hash`, `multiples_hash`, `one_core`. How often it is used: `found_by_hash` | For the count, no two values collide |
| May two values be one subroutine? | Where they have one key once the buffers of the first are renamed: `free_key` with `named_value` (`Core/FreeKernel`) | As for a key with every trip free |
| Are these copies one loop? | Where each is the body at its trip, with its arguments put in: `copies`, `stores`, `operands` | They stand in the body as written |
| Is this chain, or this prefix sum, a loop with a state? | `stores`, `rolled`; `running`, `collected`. One step at a time or several: `together`. Cut to a few steps: `few_steps` | For `rolled`, no load leads back to its own cell |
| What does a load of a stored cell read? | The stored value, and on a cycle what its place in the order says: `demand`. Then no order is left: `one_table`, `passed_on` | A mark is of a store that stands ahead: argued |
| Does a body run in its written order compute its table? | Where every load is behind its store: `run_solves`, `any_order` | No cell is stored twice |
| **Runs that are no part of a key:** `Core/TestSets`, `Core/HashLimits`, `Core/HashTestsExamples`, `Core/HashInputs`, `Core/HashInputsExamples`, `Core/SizeRuns`, `Core/SizesTold` | | |
| When do a few places tell two functions apart? | Exactly where the cut is told and the places are a test set: `one_key`. No fixed list of places does: `fixed_misses` | See "When a few places are enough" |
| May a kernel be run with smaller numbers? | No replacement of numbers serves every kernel: `no_shrink`. With a fixed number of operands a bound exists: `enough_trips`, `enough_sizes`. In general none can be computed: `no_bound` | For `enough_sizes`, the numbers of both are lines from some size on |
| How are tests on loaded values answered? | Each run is a possible row, and one computation has one fingerprint: `one_row`, `runs_same`. No number of runs is enough: `runs_miss` | Whole numbers do not wrap |
| May a run pick a number for each named size and each loaded whole number? | Yes: `one_input`. It reads no name: `input_renamed` | Nothing |
| Which sizes? | As large as the lines of the indices say: `one_size`. Primes keep products apart: `prime_sizes`. What the list tells: `two_periods_told` | No quotient of the size; a prime of its own for each; a period up to 4 |
| How often do two whole numbers look the same? | The share where they agree, to the power of the draws: `miss` | Each draw is a new one |
| **An index or a test of loops:** `Formula`, `Range`, `Several`, `Flat`, `Difference`; proved in `Straight`, `OnRange`, `Grid`, `Parts`, `Tightest` | | |
| Are two expressions equal? | One loop: `formula_by_values`, `form_unique`. Several: `same_by_grid`. At every named size: `same_sizes` (`Core/Writing`) | For several, no comparison of two loops |
| Is this test always true? | One loop: `test_by_values`. Two compared: `test_decided`, `implies_iff` | For two, comparisons `x - y <= c` alone |
| What is a quotient or a remainder of a flat index? | `flat_quotient`, `flat_remainder`, `flat_digit` | Each part but the first is below its range |
| **Repeated work:** `Work`, proved in `OneToOne`; `Core/Partition` | | |
| Is this value repeated work? | `injOn_pi`, `work_by_coordinates`, `coordinate_by_values` | The trips are a box. For sums of several loops: decided |
| May an argument be replaced by its digits? | `same_partition`, `injOn_of_partition`, `flat_injOn`, `digits_injective` | The parts fit their ranges |
| **Sets of trips and cells:** `Core/Box`, `Core/Nest`, `Core/Ties` | | |
| Is this set of trips a nest, or these cells a box? | `nest_finds`; `readBox_finds`, `box_one` | No gap in a row, and ends that are whole-number sums |
| Do two nests pass the same points? | `nest_points`, `closure_unique` (`Difference`) | Ranges `x - y <= c` |
| Which trip of the writer stored what this trip loads? | One function on trips: `tie` | The writer stores no cell twice |
| **Sharing and names:** `ShareLevels`, `LeastWriting` | | |
| Which orders and sharings of nests are legal? | Those with each load behind its store: `legal_exactly`. The level rule finds one where there is one: `levels_by_depth`, `levels_legal` | The trips that a load compares are given |
| Is this the same form under other names? | `key_right`; a shorter search: `labels_right` | The search reads no name |

The data files are written by `Core/OpsJson`, `Core/ChoicesJson`, `Core/StretchesJson`, `Core/SizeRuns`,
`Core/OneOrTwo`, `Core/RewritingsJson`, `Core/KernelsJson` and `Core/ValuesJson`: see "The data files". "What is not
covered" says where each of these stops.

## What a kernel computes

This is the main result, the last three theorems of `Statements`.

- **Uniqueness by the laws.** The output cells of two well-formed kernels over the same buffers hold terms that are
  equal by the laws, cell by cell, exactly when their normal forms are the same. Read this one first.
- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same.
- **Existence.** Every well-formed kernel has exactly one normal form.

### The proved opset

A kernel is a Loop IR body over buffers of fixed sizes, with one float type and nothing but these:

- **Statements.** A loop over a whole axis, a reduce loop with a range from zero to an index of the loops around it, a
  load, an assignment, a choice, a reduction by `add` or `maximum`, a store, and a `Let` of a literal.
- **In an index.** Loop coordinates and integer literals, `+`, `-`, `*` by a literal, `/` and `%` by a positive
  literal, and the minimum and the maximum of two indices, which clamp one: `X[max(i - 1, 0)]`.
- **In a value.** `add`, `subtract`, `negative`, `multiply` and `maximum`, whose laws the proof knows, `divide`, of
  which it knows two, and the opaque `exp`, `rsqrt`, `silu`, `sin` and `cos`, of which it knows only the operands. Any
  other function of one operand is opaque too, and has a number for a name (`other`). A literal is a rational number:
  no infinity.

Every other operation of the compiler is read as an expression of these: see "A table of operations".

A choice is `v = i <= j ? x : y`, where `i` and `j` are two indices. So its test reads loop coordinates and literals,
never a buffer. The one comparison is enough: `i < j` is `i + 1 <= j`, and `i = j` is a choice in the arm of another.
Both arms are values the kernel has at hand, so a load that only one arm uses runs at every trip, and its place needs
a clamp where it would leave the buffer.

### The laws

- A sum has no order, merges like terms and takes a literal scale inside. A subtraction and a sign are sums.
- `multiply` and `maximum` have no order and no nesting, and `1` is neutral to `multiply`.
- `maximum` holds an operand once: `maximum(x, x)` is `x`.
- A quotient by a number whose reciprocal is exact is the product by it: `x / 4` is `0.25 * x`. Such a number is a
  power of two, `2^k` or `-2^k` with `k` from -126 to 126. By any other number, `x / 3`, it stays a quotient.
- Zero over a value is zero.
- An operation on literals is its value, where that is rational.

`Equal` states them. A product of sums is not multiplied out. Running the kernel adds that an index is computed, and
that a reduction is its operation over its trips and over what it starts from. A sum starts from zero, so a sum of one
trip is that trip. A maximum starts from `-1e30`, an operand like any other (`maximumStart`, the `f64` nearest to that
number). So a maximum over one trip of `x` is `maximum(-1e30, x)` and not `x`.

`0 / y` is `0` because a value a kernel computes is taken to be finite. To ask that `y` is not the literal zero would
say no more: `x - x` is not that literal but equals it. A kernel that divides zero by zero computes no number.

**A choice and a clamp need no law.** Both read loop coordinates alone, so running the kernel decides them at each
trip. A term has no choice in it, and the form is built from the terms. Where the two arms are different computations,
their cells stand in different nests: a causal mask is the triangle it keeps and the one it masks.

**A mask by `-1e30` under `exp` is not a shorter range.** The sum over `j` of `j <= i ? X[j] : 0` is the sum over the
shorter range `0..i + 1`, since adding zero changes nothing. A maximum masked by `-1e30` is the maximum over the
shorter range too, since it starts from `-1e30`. But the masked operands of a sum of `exp` are `exp(-1e30)`, and no
law says what that is. A fingerprint has a spelled infinity for this: see "An infinity that is spelled".

### The normal form

A kernel's meaning is its *table*: each output cell with its term, an expression of the input cells. The normal form
is that table rolled into loops. What stands in a loop reads the trips around it.

- **A nest** stores the cells of an output buffer that are one computation: their terms differ only in their integers.
  It is one loop over these cells in the order of their places, so they need not fill a box. A normal kernel is a list
  of nests, one for each computation.
- **A reduction** holds the like operands of an operation, in the order of their integers. It is a loop
  `for k in 0..count`, where `count` is an integer. Row `i` of a causal sum has `i + 1` operands:
  `sum over k in 0..t + 1 of X[k]`.
- **An integer** has one spelling, short or long (`integer_unique`):
  - *Short.* A constant plus whole multiples of `x / d`, where `x` is a trip around the integer. There is one part at
    most for each trip and `d`, no multiple is zero, and `d` is no more than the last trip. Every integer that is a
    sum of one function of each trip is exactly one such sum (`affine_exists`, `affine_unique`).
  - *Long.* Any other integer reads one number: the position of the trips around it in the list of all of them. A
    function of one number always is such a sum.
- **A sum** holds an operand once with its coefficient: `X[0] + X[0]` is `2 * X[0]`. Like operands with two
  coefficients are two reductions. A product holds a factor as often as it takes it.
- **A maximum** has two operands or more, all different. A maximum of one operand is that operand.

A split of 8 values into 2 heads of 4 is `for t in 0..8: out[t / 4, t % 4] = X[t]`, where `t % 4` is spelled
`t - 4 * (t / 4)`. The product of a matrix of 2 rows and 3 columns with a vector is

```
for t in 0..2:
  out[t] = sum over k in 0..3 of A[t, k] * B[k]
```

**When an integer is long.** Only where it has no short spelling (`Integer.Fits`), and only that integer. That is a
property of the operands and not of how the kernel was written. These are long:

- An integer that reads two trips together: `(t + k) / 2` in `sum over k in 0..2 of A[k, (t + k) / 2]`.
- An integer whose steps along a reduction differ from row to row. `X[i] + X[3]` reads 0 and 3 in row 0, and 1 and 3
  in row 1.
- A coordinate that divides by a number that changes from row to row. In row `i` the sum of `A[k, j]` over `k in 0..3`
  and `j in 0..i + 1` reads `A[r / (i + 1), r % (i + 1)]` at its own trip `r`.

A long integer grows with the buffers. Nothing in a causal attention is long. The examples write its form once with
the length of the sequence as a parameter, and check it at two lengths.

Every integer of the form is an index of the opset (`index_in_opset`, `position_in_opset`). The form as a whole is a
type of its own, since the opset has no loop that multiplies, and none that takes a maximum without `-1e30`.

### Which kernels have one

Every well-formed one (`WellFormed`): the condition is that the kernel runs, and nothing about its form. Every name is
read where it holds a value, also in the arm a choice does not take. Every load and store is inside its buffer, and
every loop takes a trip. Every output cell is stored once, and no buffer is both an input and an output.

An irregular kernel has its form like any other. `X[i, j]` stored in the cells `[0, 0]`, `[1, 0]` and `[1, 1]`, which
fill no box, is `for t in 0..3: out[t - t / 2, t / 2] = X[t - t / 2, t / 2]`.

Two cells are one computation only where their terms have the same operations, coefficients and literals.
`X[0] + X[i]` is `2 * X[0]` in row 0 and a sum of two operands in row 1, so the rows are two nests. The first row
under a causal mask is the same computation as the rows below it, since a maximum over its one trip still has two
operands, the trip and `-1e30`.

### The nested form

The small theory (`Core`) reads a kernel too, by its one rule. **The nested form** (`Nested`) is a second description
of the table: a list of nests, each with one store. Every range and every index in it is a whole-number sum of the
loops around it, or a clamp of such sums. A reduction has as many loops as its operands need, and no index has a
quotient.

- **The loops around a store** are the coordinates of the stored cell. The cells give the ranges, one coordinate at a
  time, so a nest starts where its cells do.
- **The loops of a reduction** are read off the cells that the operands load, one coordinate at a time: a coordinate
  that takes several values is a loop over its runs. They start at 0.
- **A way** puts computed coordinates ahead of those of the cell. The reader takes the first way that is right. One
  way is the steps along the sides of the box that the cells make. `A[i + k] * B[k]` with both loops reduced needs it,
  and so do cells with a step.

`nested_finds` says when there is a form: each computation has some nest in which the loads tell the loops of every
reduction apart, one after another. That is asked of the table, and not of the kernel as it was written. Cells with a
gap that does not repeat have no such nest. In `A[i] + A[3 - i]` the two loads change places half way, because a sum
has no order, and the reader refuses it.

**Clamps** (`Clamp`) stay in the index: `O[i] = X[min(i, 3)]` is one loop. An index, and an end of a range, is a sum
or one of `min(s, t)`, `max(s, t)` and `max(low, min(s, high))`. A `min` in an upper end or a `max` in a lower end is
two conditions that hold together, so the trips are one convex set (`inside_min`).

- **The writing is read off the values.** The first that is right is taken, and the fewest sums come first. So a side
  that is never reached is not written. On few trips more than one set of sums can fit, and then the order decides.
- **Both sides.** `max(low, min(s, high))` and `min(high, max(s, low))` are equal where `low <= high`
  (`clamp_nesting`), and the first is written. Where `low > high` at some trip they differ, and the second is refused.
- **In a sum** it depends on whether the operands repeat. In `sum over i of X[min(i, 3)]` the load `X[3]` repeats, and
  the table holds it once with a multiple, so no clamp is left. In `sum over i of X[min(i, 3)] * Y[i]` the clamp
  stays.

A deeper nest of `min` and `max` is refused, and so is a clamp of a digit.

## The key

What decides that two kernels are one. The first four parts say what the key is and what one key means. Then comes what
is done ahead of it, what a reader has to hand it, and what its code must get right. "The method, for a program" has the
steps in order. [`KERNEL_IDENTITY.md`](KERNEL_IDENTITY.md) is a report on it for a reader who is new to it: the designs
that came before, what is measured, and how it stands beside prior work.

### A hash of what a kernel stores

Whether two kernels are the same computation can be asked without a normal form (`Core/Hash`). Every load gets a
value, and every operation is replaced by one on such values. The fingerprint is the sum, over the stored cells, of one
value made of the cell and of what it holds. No term is written out, sorted or merged.

- **What makes it right.** The operations on values have the laws of the proofs (`Model`). So two terms that the laws
  call equal have one hash (`one_hash`). Running a kernel on hashes gives the hashes of the terms it stores
  (`run_hash`), so kernels with one table have one fingerprint (`same_fingerprint`). This holds in every model,
  whatever its loads are.
- **The other way** depends on the values. With symbols for values the hash is the normal form of the term again, and
  the fingerprint is one exactly where the normal forms are one (`symbols_exact`, `fingerprint_exact`). With random
  numbers it is so up to a chance. That is argued and not proved.
- **A sum** is a sum of values, and a literal factor is a multiple. **A product** and **a maximum** are a plain
  product and maximum of scrambled values, scrambled back. They need a scramble that can be undone: `(x * y) * z` has
  to see the factors of `x * y` again. **A quotient** and **a call** are any function, but where the laws compute
  them.
- **What it does not add.** Distribution is no law, and the scramble is what keeps it out. `x / 3` and `x * (1 / 3)`
  stay two, and so do `x / y` and `x * (1 / y)`, and `max(-1e30, x)` and `x`.
- **What a maximum has to hold.** A maximum in the order of numbers can forget an operand. In the model of the
  examples `max(y, y * y, x * y)` and `max(y * y, x * y)` have one hash, and the laws tell them apart. No cleverer
  maximum helps: over `n` values one can be left out unseen where there are fewer than `2 ^ n` values in all
  (`forgets`). So the operands are kept, in a table from the value of a maximum to its operands. The laws hold as long
  as the table gives back what was put in (`sets_lawful`). A set beside the value would not do: `(max(a, b) + c) - c`
  is `max(a, b)`.
- **A test on a loaded value** is a value of its own, with both sides in it: see "A choice on a loaded value".
- **Other names.** Each buffer has a label: the key of the kernel with that buffer marked and the others under the
  labels they have, again until no more are told apart. The key is the least one over the numberings in the order of the
  labels. It does not move with the names (`names_free`). See "How the labels are found".

**A key is no body.** It says that two kernels are one, and not how to write either. A schedule names the loops of the
body it was measured on. So where kernels that are matched have two bodies, a schedule has to go with its own body.

### Every trip is free

A run of every trip is too long for most kernels, and no few trips will do for every kernel (`fixed_misses`). So the key
runs the body of a loop once, with a free name for the trip (`Core/FreeTrips`). An index is then a formula of such
names, and a program takes a random number for each name, so a formula is one number. A fold is one leaf. It has the
operation, the count of trips, the body, and the number that its loop took. A trip as a value, a quotient, and a test
that is not settled for all trips are symbols of their operands.

Two loops may share a number, and there such a rule can go wrong. A right one has two parts:

1. **A loop never takes the number of a loop around it if its body depends on the trip of that loop in any way**
   (`Body.Right`): through a value that is loaded outside, a sum, a test, a range, or a loop of a subroutine that is
   called. One more than the numbers of the loops inside that depend on the trip will do. To see too much dependence
   costs a match, and to see too little joins two kernels.
2. **The leaf of a fold says which number its loop took.**

**Then one key means one value at every trip** (`free_key`), to any depth. It holds for sums and maxima, with no load
counted and no step asked for. The two values may have other numbers for their loops.

- *Neither part can be left out* (`Core/FreeTripsExamples`). With one number for all loops, `X[a] * Y[b]` has one key
  with a kernel that loads `Y[a]` and `Y[11 - a]` outside the loop over `b`. And `X[a, c]` and `X[b, c]`, each summed
  over `a`, `b` and `c`, have keys that differ in the numbers of the leaves alone.
- *A loop may be read more than once.* A sum that is turned, cut at a test or split by its summands is one value, so
  a key may add the halves of both directions. The theorem speaks of what is read, and not of whether a program
  reads it rightly.
- *It is one way.* Two products whose loads meet at every trip of a short loop have two keys, as `X[a] * X[1 - a]` over
  2 trips and `X[0] * X[1]` twice.
- *A loop that is turned, moved, cut or changed over has another key,* unless a rule inside the key brings the two
  together ("The loop of a sum, inside the key"), or a step ahead of it ("The loops of a sum in one form").
  The five pairs of `stretches.json` that turn a loop get one key by such a rule. The two in `one_kernel_two_keys` that
  no rule joins have a test in the loop.
- *Outside:* a loop that reads what it folds (a carried state), types and infinities, and a load of what the kernel
  stores.

**A recurrence is one leaf** (`Symbol.recurrence`). Its step is run once, at a free step and a free cell, and what it
reads of an earlier step is a leaf with the place that it reads (`Symbol.before`). The leaf of the recurrence has that
step, the seed and the place where the recurrence is read. Its names are bound in it as the trip of a loop is, so the
first part of the rule is asked of them too. A subroutine reads nothing around it, so there it is enough that the step
and each coordinate have numbers of their own. The example with `X[i]` in a step under a loop is joined without that
(`Core/FreeTripsExamples`).

- *How long the recurrence is, is not in the leaf.* What it holds at a place does not depend on it.
- *A test that the range settles* is right only where the recurrence is read inside the range, by the kernel and by its own
  step (`walk_inside`). A place outside has to be refused, also where the range follows the step or another coordinate.
- *It is one way.* A recurrence and its steps written out have two keys, and so have two recurrences of one chain that
  start at another step. A program may put a few steps into each other by itself: then the key is that of the body
  without the recurrence.

**As a program has it** (`Core/FreeKey`) the key is a hash, with a random number for each trip. A small reader makes the
values from the statements of a kernel. It answers the pairs of `kernels.json` and `values.json`.

**The cost.** Loops inside each other are one run of the body, however deep they are. A short loop can be written out,
and then the run is as many times longer as it has trips.

### The loop of a sum, inside the key

A loop over 1,000 trips and the same loop cut in two at 400 store one number. As leaves, "the sum over 1,000 trips" and
"over 400, plus over 600 from 400 on" are two keys. **So a key may write the sum from `a` to `b` as `S(b) - S(a)`,**
where `S(n)` is the sum of the first `n` trips (`Core/RunningSum`). The cut is then `S(400) + (S(1000) - S(400))`, and
the laws of sums make it `S(1000)`.

**One statement serves every rule** (`runningSum_unique`): `S` is the only function that is 0 at 0 and grows by `f(n)`
from `n` to `n + 1`. It holds below 0 too, so a loop may be counted from any trip.

| The loop | A sum | A maximum | A carried state |
| --- | --- | --- | --- |
| Moved | Yes: `runningSum_moved` | Yes: `maximum_told` | Yes: `carried_moved` |
| Cut | Yes, by the laws of sums: `cut` | Yes, and the parts may overlap: `maximum_cut` | Yes, in order: `carried_cut` |
| Turned | Yes: `runningSum_turned` | Yes: `maximum_told` | No. It has one direction |
| A factor that does not read the trip | Moves out: `runningSum_map`. The factor alone is taken `n` times: `runningSum_still` | Does not move out | Does not move out |

- **The loop has to have no fewer than no trips** (`loop_sum`). A loop from 5 to 3 is empty and gives 0, and
  `S(3) - S(5)` takes away two trips (`no_trips`). So where a named size or a loop around it moves an end, the key has
  to know `a <= b` at every size and every trip, or keep the loop as one leaf with both its ends.
- **A running sum is one more kind of leaf,** with the same rule for the number of its loop. So `free_key` and
  `free_kernel` hold for a key that has them. Its body is a value, and a rule changes no value.
- **What the key does not say, and does not have to.** `S(b) - S(a)` does not say that `a <= b` was known. It is a
  fact on the two ends alone: one loop from `a` to `b` is right for every body exactly if `a <= b` (`one_loop_iff`).
  So it is the same for all kernels with this key.
- **Back from the key to a loop.** With `a <= b` known, `S(b) - S(a)` is one loop. With nothing known it is the loop
  from `a` to `b` less the loop from `b` to `a` (`two_loops`). One of the two is empty, so if `a <= b` does hold, no
  other cell is read. That is needed for 0 to `N` less 0 to 3: its key is `S(N) - S(3)`, and at `N = 1` one loop from
  3 to `N` is wrong. To know `a <= b` again, a program needs the ranges of the sizes and of the loops around, so it
  goes from the outermost loop in. Where the kernel knew it from a test alone, the test has to be at hand, or the two
  loops are written.
- **With more than two ends any pairing has the right value, and not each is a good one.** `S(3) - S(0) + S(13) -
  S(10)` is also the loop from 0 to 13 less the one from 3 to 10. That reads cells that the kernel never reads, maybe
  outside of the buffer. So the ends are paired with no trip both added and taken away. That is argued and not proved.
- **The body counts inside the loop alone** (`only_inside`). A step ahead may write it in a way that is right only
  there.
- **A maximum has no such difference.** It is told by the values that it takes, however often and in which order
  (`maximum_told`), so two parts are joined where they meet.
- **Two loops that change over are no rule inside the key, on purpose.** It is right where neither range reads the
  other trip (`swapped`). But it costs time: with it one stored kernel took over a minute, and under half a second
  without. And it gives no further case of `tests/compiler/forms/` one key. So such a pair is one kernel, and may have
  two keys: "Two loops that change places" in `values.json`.
- **A turned loop is found by reading it both ways,** at the trip `k` and at `n - 1 - k`, and keeping one of the two
  by some order (`turned_whole`). `Core/StretchesJson` computes such a key. It gives the five pairs with a turned loop
  one key, and joins none of the 32 pairs of two kernels that it can read. *A turned loop with a test is not found:*
  the turn makes `a < 18` to `79 - a < 18`, the other kernel asks `a < 62` with the arms swapped, and no rule says
  that these are opposites. *Nor is a loop that is cut at its test:* a rule cuts a loop at an end, and not where a
  test changes.
- **A loop is moved or turned by writing its body again,** with `a + d` or `d - a` in the place of the trip `a`
  (`Core/OtherTrip`). That asks one thing: no loop inside has the name of a trip that the new formula reads. Put `a + 1`
  for `b` in the sum over two trips `a` of `X[b]`, and the load follows the loop inside, where it should stand still
  (`Core/FreeTripsExamples`). So give the loop inside a name that is not taken, or leave the body as it is.
- **Which trip is number 0, and which way a loop runs,** is free. A key has to choose it by what the body reads and not
  by a name. A bad choice loses a match.

### A loop whose folds read each other

A trip then makes a new state of the old one, a value for each fold (`carried`). A key tells each total by itself
(`Core/OwnFolds`). **The total of a fold is told by the folds that it reads, and those that they read, and by none of
the others** (`own_folds`). These are the *group* of the fold. So a loop with two sums that read one running maximum has
the totals of two loops, each with a sum and the maximum. The step may be any, also one that rounds.

- *A program can run the loop once for each group,* with the folds of the group as its states. What the others leave
  is then in no total. They have a say in nothing: not in where the trips are counted from, and not in the number of
  the loop.
- *The order of the folds is no part of the value,* since `own_folds` takes any. A key that keeps the order in which
  they are written is right, and loses a match where two kernels write it in two ways. With the fold that is told
  first, a group of two has one order.
- **A loop that is cut is one loop for a total if each fold of its group goes on** (`cut_own`): each starts the second
  part from what the first part left in it. Of the other folds nothing is asked. To look at the one fold alone is
  wrong: a sum can go on while the maximum that it reads starts again. What the first part left in a fold is the total
  of *its own* group. So a program compares with that, and for a plain maximum it is a maximum over trips and no
  carried state.
- *Steps that do not read the trip* do not say where their loop starts, and need not (`carried_still`). So two such loops
  are one loop if the second goes on, and a program that asks where the first one ended loses the match.
- *A fold that is alone in its group* is a plain reduction, if a trip only takes in a term that reads no fold, and by
  one operation (`plain_total`). A fold that a trip updates by two operations, or that a loop inside starts again, is
  alone and not plain.
- *In a type.* `plain_total` is about exact numbers. A maximum may be rounded at each trip or once, as long as
  rounding keeps the order (`rounded_maximum`). A type that wraps does not. A sum that is rounded at each trip is
  another number than one that is rounded once (the examples). That a key takes the trips of a sum at one type for one
  collection, rounded once, is a rule of the key and nothing that is proved here. By `own_folds` it holds for a sum
  beside other folds exactly where it holds for a loop with that sum alone.

### A test of a trip

`i == 1 ? X[i] : 0` and `i == 1 ? X[1] : 0` are one value, and over nine trips so are the tests `7 < i` and `i == 8`.
With the trip free they have different texts. Two laws inside the key bring them together (`Core/TestedTrips`). Both are
one statement: **a value may be written in any way that is right where it is read** (`Alike`), inside the ranges of the
loops around it and under the tests around it. It goes through a choice, a loop, a loop written as `S(b) - S(a)`, and a
recurrence (`alike_choose`, `alike_fold`, `alike_between`, `alike_recurrence`). If two kernels have one key once each is
written its own way, they are one kernel, at every size (`alike_key`).

**1. Under a test that holds a trip at one number, the trip is that number** (`pinned`).

- *It is so in everything that the flag of the test multiplies* (`pinned_times`). A choice is `y + flag * (x - y)`, so
  the number goes into the whole difference, and into `y` there (`pinned_choice`). To put it in the arm `x` alone is
  right, and misses that `i == 1 ? X[1] : X[i]` is `X[i]`. Nothing is said of the `y` outside, nor under `i != 1`.
- *No loop is numbered again,* since a number reads no trip (`put_right`). Nor does this law ask for a range.
- **With another trip in the place of the number it is not enough to put it in.** Under `a == b`, `b` for `a` is the
  right value. But a loop inside that did not read `b` may have the number of `b`. Then the sum over `c` of `X[b]` has
  the key of the sum of `X[c]` (`Core/TestedTripsExamples`). A named size is safe, as no loop has its number.
- **In a finished key the number goes in for the coordinate, and not for a loop inside that has the same number.** Such
  a loop is right, if it does not read the coordinate, and there the number means its own trip (the same examples). A
  key that calls coordinates and trips by two kinds of names has no such loop.
- *For the trip of a fold it is right too, and need not help.* A key that cuts a loop where a test of its trip turns has
  two forms for one sum then. So a key may keep to the coordinates of stored cells.
- *It is a law of trips and not of loaded values.* Under `x == 0.0` a float `x` may be `-0.0`.
- *Infinities.* `pinned` is on the choice, which takes one arm, so it holds whatever the other arm is. `pinned_times`
  has 0 times a value as 0, and the values here have no infinity.

**2. A test is the trips that it holds on** (`one_test`, and `other_test` with the arms swapped).

- *At the end of a range* (`range_end`). Let `x` be a whole number of trips, coordinates and sizes. If it is never above
  0, `x < 0` is the opposite of `x == 0`. If it is never below -1, `x < 0` is `x + 1 == 0`. If it is only ever -1 or 0,
  both are right, and a key has to choose.
- *One spelling:* over the trips from `a` up to `b`, a test that holds on the first trip alone, or on the last alone, is
  `i == a` or `i == b - 1`, and one that holds on all but one of these is its opposite. All others stay as they are
  (`TripTest.spell`). It says what the test said, whatever the ends are (`spell_holds`). From three trips on two tests
  against numbers have one spelling exactly if they hold on the same trips (`spelled_once`).
- *The ends may be named sizes or trips around.* `N - 2 < i` is `i == N - 1` at every size `N`, and `i < a + 1` is
  `i == a`. What has to be known is that `i` is never below `a`, or never past `N - 1`.
- **It is right inside the range alone.** Over ten trips `7 < i` is not `i == 8`. So a value that was spelled for one
  range must not be read at a trip outside of it: a recurrence has to refuse that, as for a settled test
  (`alike_recurrence`). In `S(b) - S(a)` the trips outside fall out (`alike_between`).
- *A loop that is cut loses nothing by it.* If a cut makes a test hold on one trip alone at an end of a part, then
  that test is settled in the part beside it, and the two parts had two bodies ahead of this law. That is argued.

**The second law comes first,** since it makes `i == 8` of `7 < i`, and the first asks for that. Under the test the
other tests of the same trip are then tests of a number.

*What one key does not say here:* that the two kernels read the same cells. `X[3]`, loaded ahead of the test at every
trip, has the key of `X[i]` under `i == 3`. At a size of 2 the first reads past the end of `X`, and the second never
does. A load here is a symbol of its place, and knows no end of a buffer.

### Every named size is free

A named size is one more name that no loop binds, in the extents of the stores and in the values. So it is free as a
trip is, and it needs no theorem of its own: **one key is one kernel at every size** (`free_kernel`). What it needs is
the rule for free trips, so no loop may take the number of a size that its body reads.

- **A key computes with the number of a size, and settles nothing by it.** A test, a clamp or a quotient on a size is a
  symbol of its operands, also as the end of a range, unless it comes out one way at every size. *A quotient has to be
  one as well:* `(N + 7) // 16` and `(N + 8) // 16` have no test in them, and are two. A program can settle a test by
  bounds in symbols, with a size known only to be 1 or more: `a < N` holds for `a` in `0..N`, and `a < 13000000` is left
  as it stands. *An end that is not known stays so in a quotient.* With the greatest number of 64 bits in its place,
  `a // 2 ** 32` seems to be less than `2 ** 31` at every trip.
- **The two kernels have to call each size by one name.** A size gets a label as a buffer does: its label is the key
  with its number changed, and it goes through the same rounds. A renaming of both at once moves no run
  (`input_renamed`). It has to be done together: start with one label for all buffers and one number for all sizes, and
  let the rounds tell both apart. The extent of a buffer's axis would not do as a label: a size can be the bound of a
  loop and no extent, as in the sum of `X[0]` over `0..N`. That step is not proved.
- **What it loses.** A symbol tells by how it is written. `N // 32 // 2` and `N // 64` get two keys, and so do
  `min(M, N) + max(M, N)` and `M + N`, and a minimum with an operand that is never the least. A sum is told by the laws:
  `2 * N` and `N + N` have one key. A law for quotients ahead of the key can win back the first.
- **Two loops are joined only where that is right at every size.** The loops `0..3` and `3..N` are one loop `0..N` from
  size 3 on, and at size 1 they are not.
- **A size that cannot be.** A kernel can be meant for multiples of 4 alone, and its text does not say so. It can then
  load or store outside of a buffer at some sizes. Where the caller knows that 4 divides the size, it should write
  `4 * M` in the place of `N`.

Of the pairs in `one_or_two.loop` that try sizes, 18 are two kernels, and with the sizes free all 18 have two keys. No
fixed list of sizes does that: see "The list of sizes, a test".

### One key, one kernel

**The key of a whole kernel** (`Core/FreeKernel`) has the buffer, the sizes and the key of each stored value, and a
buffer goes into it as its label. **If all labels of a kernel differ, one key is one kernel, up to names**
(`free_kernel`): the cells of the one are the cells of the other with the buffers renamed. The labels are the matching,
so a caller of a stored kernel knows which of its buffers is which.

- *What it asks:* no two buffers of a kernel have one label, be they loaded or stored. Where the labels come from does
  not matter. The rule for free trips holds in each stored value, and the coordinates of a store have the same numbers
  in both kernels.
- *Where two buffers share a label,* one key says only that the kernels are one once each buffer is called by its label
  (`free_labelled`). It proposes, and gives no matching. `A[0] * A[1] + B[0] * B[1]` and `A[0] * B[1] + B[0] * A[1]`
  have one key when `A` and `B` have one label, and no renaming makes the one the other (`Core/FreeTripsExamples`).
- *So the search over the orders of tied buffers goes on* until each has a number of its own (`search_ends`). The key it
  ends with is one that `free_kernel` speaks of. Where several numberings give that key, each of them will do. A search
  that is cut short at two equal labels says "not told". Stopped at any one order, with all numbers apart, it is right
  and can lose a match.
- *A dead buffer may have any label* (`free_match`). `Dead` says that any other buffer may stand in its place. To find
  one, give it another label: if the key stays the same it is dead, **as long as all labels differ** (`dead_told`).
- *With labels that tie, a live buffer can look dead.* In `(P[0] - Q[0]) * (P[0] - Q[0]) * (B[0] * C[1])` a mark on `P`
  and one on `Q` give the same key. With these as labels `P - Q` is 0, and no mark on `B` or `C` moves the key. If
  both are then taken for dead and get one label, `B[0] * C[1]` and `B[0] * B[1]` there have one key. So in the run
  that asks for dead buffers each buffer needs a label of its own, and those that moved ahead of it do too.
- *A kernel with a symmetry* has several matchings, as a hexagon of products has 12. Each is right, for all that the
  labels have in them. So what a match has to respect, the type and the sizes of a buffer, is in the label from the
  start. Compared afterwards, the one matching at hand may be the one that fails.
- *What it leaves open:* a hash in place of the exact key, and what is outside above.

**A stored kernel is found by its key,** and it is stored with the labels of its buffers. *What names it* is an exact
hash of its stored body: a kernel with the key of a stored one takes the name of that one. So a name depends on what is
stored. Two stores that each met another spelling first have two names for one kernel, and names of two stores may not
be compared as they stand.

**A value inside a kernel** has a key too, with its operands put in (`key_decides`, `Core/KeyDecides`). A parameter that
is bound to an operand stands for the operand, and every name that is left means the same in both values. So no name has
to be matched. The key has the free coordinates by name, in one order for both sides, and each buffer and size under its
own name. With every trip free, two values with one key are one at every place, if the hash tells their terms there
(`free_decides`). With every trip run and symbols for hashes nothing is asked (`every_point`). Such values stand for
each other inside any larger one (`put_in`). The pairs are in [`values.json`](values.json). To number the coordinates of
each side on its own is wrong: `A[i, k]` and `A[j, k]` are then one.

### How the labels are found

A key costs one run, times the runs that tell its buffers apart (`Core/HashLabels`).

**The first label is what is declared:** the type of the buffer, its shape with one placeholder for every size that is
not a number, and whether the kernel stores it. The key still reads no name (`short_search`).

- *What a renaming has to respect.* A buffer goes to one with the same first label. Two kernels that are one only when
  a buffer of 8 cells is matched with one of 16 get two keys. A first label reads what a match of two buffers has to
  respect, and nothing more. To read less is not safe, since nothing looks at the declarations behind the key.
- *Whether it is loaded is no first label.* `A = X; B = A` loads `A` and `A = X; B = X` does not, and they have one
  table. That a buffer is stored is in the table.
- *The label goes into the seed, as it is.* A place among the labels would move with a dead buffer.

**Dead buffers go out before the ties are counted.** In `2 * A + (B - B)` `A` ties with the dead `B` and gets a new
label, and in `2 * A` it keeps its own. That would be two keys. A size that no cell depends on goes out too.

**The first round is only half of the test for that.** A buffer that moves the fingerprint is live. One that does not
may still be live: with equal labels `(A - B) * (C - D)` is `0 * 0`, and a mark of one buffer leaves the other 0. So a
buffer that did not move is asked again, in a run of its own where all labels differ. Its name will do as a label
there, since only yes or no is kept. What a mark gave will not do: two buffers can have the same one (`dead_told`).
That answer may not hang on which branch a run took, so in that run a test is a value made of its two sides and both
arms. A choice with two equal arms then keeps the buffers of its test, which costs runs and can miss a match. A buffer
that is alone under its label need not be asked.

**A round marks the tied buffers alone** (`round_follows`). It splits ties and makes none, if the new label holds the
old one. So the search stops as soon as no two labels are equal, or where a round splits nothing. Where the first
labels all differ the key is one run. When to stop is free, as long as it is read off the labels.

**The runs of a round can share one pass** (`side_by_side`). A value has one component with no mark and one for each
buffer that is marked, and every operation is done on each. This is right for *one* kernel with its trips, cells and
branches settled.

- *Who settles them.* The component with no mark, for all. So all components are runs of one possible row.
- *What is lost.* A buffer that is read only by an index, a range or a test moves nothing then, and stays tied. So
  does a named size. For the ties that are left, mark one at a time in a run of its own, numbers too, until that
  splits nothing.
- *What may not be shared.* All that is decided by a value and not by the trip: whether it is a literal, its exact
  number, whether it is infinite, the operands of a maximum. `A - B + 2` is a literal under equal labels, and is none
  with `A` marked. A value that is found again by its hash is found by all components.

### Which buffers are in the key

The key goes over the buffers that the table names: those stored, and those that some stored cell loads **after the
laws**. So `X[i] - X[i]` leaves `X` out. `names_free` holds for that set. Two kernels that differ in inputs that are
declared and in no term have one key. `Equivalent` still tells them apart, since it compares the declared inputs, so
the arguments of the kernel are matched beside the key.

*Is a buffer dead if marking it does not move the key?* A dead buffer never moves it, in any model (`one_hash`). A live
one can look dead for two reasons:

- Two hashes are equal. That is chance.
- Other buffers have equal labels in that run: see "How the labels are found". So this is asked with all labels
  different.

A run that leaves out trips, or that takes one arm of a test, has two reasons more. A key has neither: every trip is in
it, and a test is a symbol with both arms in it.

### A choice on a loaded value

`M[i] > 0 ? X[i] : Y[i]` has a test that no size and no trip settles (`Core/HashTests`). A run that answers it takes one
arm, and what the other arm says is in no value of that run. So the key holds a **second hash** for each stored cell,
which answers no test. A comparison is a value there, made of the second hashes of its two sides, that stands for 1 or
0: a **flag**. The choice `m ? a : b` is the sum `b + m * (a - b)`. All other operations are as they were.

- **It is enough** (`both_arms`). Two cells with one second hash are equal as expressions in the flags. So they are
  equal where the flags are 1 or 0 in any way that gives equal sides one answer, and there the sum is the arm that is
  taken (`Model.pick_says`). With symbols for values that is proved. With numbers it holds up to a chance.
- **Runs that answer the tests add nothing to it.** They still say something: two kernels with one value in every run
  and two second hashes are a match that may be missed, and go to the log. See "Tests that a run answers".
- **It is proved for a run with every trip in it.** That it holds beside free trips too is not proved.
- **A store under a test** is a choice in the cell that it stores: the test, the new value, and what the cell held
  ahead of it, which is a load of the stored cell itself (`held`, `held_says`). Two stores under opposite tests are
  then `t ? x : y`, in either order. That each cell is stored at most once has to hold in each row.

| What has to hold for the second hash | Without it these two kernels get one |
| --- | --- |
| Nothing is drawn. A loaded whole number is a hash, and so is a loaded mask | `max(x, -100000) < -200000 ? a : b` and `x < -200000 ? a : b`. And with a mask that is drawn as 1, `m ? a : b` and `a` |
| A value that is tested and may be more than 1 or 0 is asked whether it is 0 | `n ? a : b` and `b + n * (a - b)`, at `n = 2` |
| A choice has the type that its two arms share, and each arm is converted to it | With `h` narrower than `a`: `t ? h : a`, and the same rounded to the type of `h` |
| `x <= y` is a flag of its own, but for whole numbers | `sqrt(x) <= y ? a : b` and `y < sqrt(x) ? b : a`, at `x = -1`. That every load is finite is not enough |

For whole numbers `x <= y` is read as the choice on `y < x` with the arms swapped. It has to be read so: the product
does not distribute, so `a + (1 - m) * (b - a)` is another value than `b + m * (a - b)`.

**The laws of a choice.** As a sum, the choice has some of them with no step ahead: equal arms are that arm, a term
that both arms share stands outside, a test as a value is the choice between 1 and 0, and a test in a test is the
product of two flags. The others hold row by row, and a hash that takes no row does not know them. **So choices are
written in one form ahead of the key,** by the step of "A choice, written in one form".

| One computation, with two second hashes | What makes it one body |
| --- | --- |
| `p ? a * c : b * c` and `(p ? a : b) * c` | What both arms share goes outside (`join`) |
| `p ? a : (p ? b : c)` and `p ? a : c` | A test under itself is settled (`written`) |
| `if t: O = x; if !t: O = y`, in either order, and `O = t ? x : y` | "Not `t`" read as the choice on `t` with its arms swapped, and then `written` |
| `x < 1 ? a : (x < 2 ? b : c)` and `x < 2 ? (x < 1 ? a : b) : c` | Nothing: a row that cannot be |
| `1 < 2 ? a : b` and `a` | Nothing in the step. The laws may compute a test of two literals |
| On whole numbers, `x + 1 < y + 2` and `x < y + 1` | Nothing, unless comparisons have one spelling |
| `sum of (t ? X[i] : Y[i])` and `t ? sum of X[i] : sum of Y[i]` | Nothing: the step takes no test out of a loop |

**A comparison as a value** is the choice between 1 and 0 (`flag`). `m * x` is then `m ? x : 0` by the laws, and
`m != 0` is the comparison again (`flag_says`). So "and" is a product, "or" is a maximum and "not" is `1 - m`. The
product is proved. *All three hold only where both sides are truth values.* Of a loaded value `x`, "and" and "or" read
`x != 0` and not `x`: with `x = 2` the product would give twice the value.

### A choice, written in one form

`test ? a : b` on loaded values is an operation with four operands, the two sides of the test and the two arms
(`Core/Graph`). The operation has the comparison in it, `<`, `<=` or `==`, of whole numbers or of others.

**What stays two:** `x < y ? a : b` and `y <= x ? b : a`, since with a NaN they differ. For whole numbers they are one
if both have one spelling. `x > y` is written `y < x` ahead of the key, and `x != y` is `x == y` with the arms swapped.
`x < y` on whole numbers and on others are two operations. `(x == y) == z` and `x == (y == z)` are two.

**The step.** An operation is written once where every row has it, and otherwise the choice stands. `join` does that
for one test and its two arms, from the outside in:

1. *The arms are the same value:* that value, and the test is gone.
2. *Both have one operation whose operands have an order,* as a quotient or a call: the operation once, and the step
   again for each pair of operands. Two choices are one operation only where their tests are one.
3. *Both are a sum, a product or a maximum.* The operands that both have are written once, outside. All that is left
   of the two is one more operand, and the step goes on in it. The pairs come from which operands are the same alone.
   Nothing left is 0 in a sum and 1 in a product. In a maximum nothing left has no value, so there the choice stands.
4. *Nothing in common, or two operations:* the choice stands around both. `t ? x + 1 : x` stays, since one arm is no
   sum.

Which operands are the same is a question for a key, with every name as it is. `t ? a * x * y : b * x` is so
written `x * (t ? a * y : b)`. What is written says what the choice says, in every run (`join_says`).

**All rows.** The step alone does not give one body: in `f(t ? a : c) + f(t ? b : d)` no operation is inside a choice,
and `t ? f(a) + f(b) : f(c) + f(d)` has two sums with no operand in common. So a test is settled in the whole value
first, once as true and once as false. The laws act in each of the two, the next test follows, and the step joins on
the way back (`written`). Both spellings are then the second one. It says what the value says, for any list of tests
(`written_says`). `k` tests are `2 ^ k` rows.

*A test settled only in the smallest part that holds it* gives another body: `x + (t ? x : y)` is `t ? 2 * x : x + y`
by all rows, and the part `t ? x : y` alone never meets the `x` beside it.

**The same body without all rows** (`quick`, `Core/WrittenByParts`). For a value and the list of tests:

1. *A test that the value does not read* is skipped.
2. *An operation whose operands the laws keep apart in every row* is written once, and each operand is written on its
   own, with all the tests. For a sum, a product or a maximum that means: no test is read by two operands, two
   operands or more are left in every row, and no law acts between them. A multiple of a value is passed through the
   same way.
3. *Else* one test is settled in this part, both ways, and the two are joined.

It writes the body of all rows, for every value and every list of tests (`quick_right`). The proof asks that two texts
are the same only if they are one, that a set has one order, and that the laws keep what is nothing and keep one
operand one. It also asks that the answers "not read" and "kept apart" are never yes by mistake (`Apart`, `Passes`). A
no by mistake costs time alone. The examples answer the two without a row. That those answers are never yes by mistake
is not proved. All 1,600 small values that were tried come out right.

**What it costs.** A part that is not split costs at most `2 ^ j - 1` joins, for the `j` tests it reads. That is
argued and counted in the examples. A sum of `t_i ? a_i : b_i` takes `k` joins for `k` tests. With one `x` that all
read, as in `t_i ? x : b_i`, it takes `2 ^ k - 1`, and its body is still small. A body can be large as well, where the
order of the tests is bad for it. That order comes from fingerprints. No limit on tests is needed: such a part keeps
its choices as they stand, where a writer finds the work too large.

**What stays two bodies, and goes to the log:**

- *A row that cannot be,* or a test that always holds. The decision procedure would have to drop the row, for whole
  numbers only.
- *A choice in a loop.* `sum of (t ? X[i] : Y[i])` and `t ? sum of X[i] : sum of Y[i]`, where `t` does not read `i`.
  The step takes no test out of a loop. It is run on the body of the loop as a value of its own.
- *Another order of the tests.* Two tests with one fingerprint that are not the same are a tie as in any other set.
- *A test that reads a choice,* `(t ? x : y) < 1`, is settled only if the list has it as it stands once `t` is
  settled: `x < 1` and `y < 1`, both after `t`.
- *Two spellings of one test,* as `x < y` and `x + 1 < y + 1`, unless the laws give both one text.

### A kernel that loads a buffer it stores

A stored buffer has two values in a run: what came in, and what the kernel stores. **The rule** (see "Decisions"):

- A load of a stored cell reads the stored value, wherever the store stands.
- A cell that depends on itself through such loads is on a *cycle*. A load of a cell that is on a cycle, or whose
  loads lead to one, is read in the order the kernel is written: what came in where its store has not run yet, and the
  stored value after. The load in the storing statement itself reads what came in.

A cell that no statement stores is an input. **What is added to the opset:** a load may name a buffer that the kernel
stores. In Lean that buffer stands under the inputs and under the outputs, and `Kernel.run` runs it as it is.
`WellFormed` asks for each buffer once, so it does not cover such a kernel yet, and the three main statements do not
speak of one.

**How a program does it** (`Core/HashLoads`).

1. *Marks.* Run the kernel in its order on indices alone. Mark each load of a cell whose store ran ahead (`marks`).
2. *Links.* The laws come first, so a load that they cancel is none. Then every load of a stored cell becomes a link
   to that cell. A cell on a cycle, or one that leads to a cycle (`Endless`), keeps only the links that are marked
   (`link`).
3. *Terms.* Write the links out (`through`), or ask for the hash of a stored cell where a link is met. The two are one
   (`demand`). So a cell is hashed once, and no store has to be put ahead of its loads.

No cycle is left with these marks: a link between cells of one cycle goes back in the order of the kernel. **Once the
marks are there, no order is left** (`one_table`), so all that is proved of a table holds for these kernels. A value
loaded back and the same value passed on read the same cells in order (`passed_on`).

| Kernel | Under the rule |
| --- | --- |
| A state loaded back, passed on, or with its trips turned round | one |
| A reader nest behind the nest that stores, or ahead of it | one |
| `B[i] = B[i] + X[i]`, from either end | one: the new `B[i]` is the old one and `X[i]` |
| `E = A; A = C + X; C = 2 * A`, and with the value of `A` passed on to `C` | one |
| `B[3-i] = B[0] + X[3-i]` | each trip reads the old `B[0]`: 1001, 1008, 1015, 1022 |
| The same turned round | another one: 1001, 1009, 1016, 1023 |
| `B[0] = B[1] + X[0]`, then `B[1] = B[0] + X[1]` | the old `B[1]` and the new `B[0]` |

**A body runs in the order written, and computes its table** (`Core/AnyOrder`), where every load stands behind the
store of its cell (`run_solves`). So that is all a writer has to see to, and it may put the statements of a level in
any such order (`any_order`). A cell that is loaded ahead of its own store, as what came in, is not covered by this.

**What it costs.** In `s[t, i] = sum over k of w[i, k] * s[max(t-1, 0), k]` the cells of the first step are on a
cycle, and every later step leads to it. So all steps are read in the written order. The steps written from the last
to the first are then another kernel, and so is a nest that reads the last step and stands ahead of the state. Where
every load stands behind its store, as in most states, the mark changes no value.

**The loops stay free.** Only the marks have to be found on every trip. *Mark each load first; after that the loop is
turned, moved and cut like any other, with the two values of a buffer as two buffers.* A loop whose loads change their
mark on the way is more than one loop then: in the state above the first step, and the steps after it.

**In a key** the links are written out. What came in and what is stored are two values of one buffer: the load says
which of the two it reads, beside the label of the buffer.

**Not covered: loads that cancel only after a value is passed on.** In `A = C + X; E = A; C = A - E` each cell is read
in order, and in `A = C + X; C = A - A` none is, so they are two kernels. The graph that can be built before the run
is not the dependence after the laws.

*Not proved:* that a mark is always one of a store that stands ahead of the storing statement (`Ahead`). It is so
because a value is loaded before it is stored, and it is tested on every example. A store at a loaded index, a cell
stored by two trips, and two stores that may fill one cell stay outside the theory. None of the 4,752 different loop
bodies in the golden files loads a buffer that it stores.

### A body written from a key

A key is a text: names, each with the operation or the fold that gives it. It does not say which folds share a loop, how the
loops are ordered, or how the statements are. A writer has to choose. **No choice can be wrong if the nest fits the text**
(`Core/AnyNest`): each name stands behind all that it is computed from, and a fold behind its loop. The trip of a loop is new
where the loop starts, and a fold reads the trip of no other fold that shares its loop. `run_told` is the one statement,
for any operations, and there is no lemma for joining, swapping or moving a loop. Its two uses are that the nest is read
back as the text (`read_back`) and that it computes the values of the text (`computes`). So a writer checks that its nest
fits, and how it chose needs no proof.

Folds that share a loop keep a trip each, and the loop sets them together. So two folds whose trips have different
numbers in the key can share a loop, and no number changes.

A loop can be a reduction, a running sum `S(n)`, or one loop for `S(b) - S(a)` (`Line.span`), which is how a key holds a range. With
nothing known of `a` and `b` that loop runs from the lower end to the upper, and its sum is taken away if `b` is below `a`. If
`a ≤ b` it is the plain loop from `a` to `b`, and by `one_loop_iff` that is the only case where the plain loop will do.

**Which nest is best** is the one with the fewest loops. What one loop holds does not read how another was opened. So the fewest
loops of a scope come from the fewest of the scopes inside of it, and a search that asks each scope once finds them
(`fewest`, in `Core/FewestLoops`). Two loops that can be one are never better apart (`joined`). A search is still needed: of four
sums of one length, where `c` reads `b` and `d` reads `a`, joining `a` with `c` leaves three loops, and two are enough.

How many different trips a kernel asks of a sum is read off the key's text, so it is one number for every nest, and there is
nothing to prove. *Not proved:* that a writer's list of ways to open a scope is all of them. `free_key` has no loop with
a carried state, no window and no store at a loaded place, so nor has `one_key`.

### A fold across the digits of a loop

A loop over 64 trips that folds `x[k]`, and the loops `b` and `r` over 4 by 16 that fold `x[16 * b + r]` into one
state that is never started again, do the same operations in the same order. **So this step asks nothing of the
operation:** no law, no type, and the folds may read each other (`digits_run_on` in `Core/FoldDigits`). `in_digits` is
for the operands of a sum, which have no order.

- *The opset has such a fold.* A reduction names the loops that it folds, and its state runs on through them.
  `digits_run` says it of a kernel as it runs: with the loop `k` over `m * n` in its digits, each cell is stored with
  the same *term*, ahead of any law. The loop may stand anywhere, with stores and other reductions in it, and `m` and
  `n` are any numbers.
- *What it asks.* Nothing between the two loops reads a fold: a value of the state at the start of a block is another
  one than at the trip. Each block starts where the one ahead of it ended, so a stride has to be the count of the
  inner loop. Both have an example.
- *From the nest to the loop* (`nest_as_loop`). Read `k / n` for the outer trip and `k % n` for the inner. Every such
  nest is one loop then, also one that reads a trip alone, and `n * (k / n) + k % n` is `k`. So a program brings all
  nests of one loop together, and cuts digits behind that where a quotient is left. The other way would have to guess
  the blocks. The key reads a nest this way, ahead of its digits.
- *The other spelling,* a fold of folds that starts again in each block, is the same by the laws of a sum, a product
  or a maximum (`fold_of_folds`). It is another grouping, so it costs what `groupings_cost` says.

### The loops of a sum in one form

A key reads a loop as it finds it. So two spellings of one loop meet only where a step ahead of the key brings them
together. A normalizer has the loops as they are written, and rewrites them one step at a time. Three things have to
hold: a step keeps what the kernel computes, the steps end in the nest that a listing would find, and a range is written
in one way.

**A step keeps the table** (`Core/Steps`). One statement serves every step. The step says which new trip does the work
of each old one. No trip leaves the new nest, no two become one, none is missing, and the work is the same at both.
Then the table is the same (`step_keeps`, `table_kept`). A loop inside a sum is no different (`operands_kept`).

| Step | What is left to ask |
| --- | --- |
| Parts of a loop become one loop | Each part is inside it, no two overlap, none is missing. With known sizes the counts answer the last |
| A loop starts at 0 (`moved`) | Nothing |
| A loop runs the other way (`moved`) | No cell that the loop loads is on a cycle or leads to one. With the loads marked first: nothing |
| Two loops change places (`swapped`) | Neither range reads the other loop, and the same of the loads |
| A loop in its digits (`in_digits`) | The number of blocks `m`: `D * (m - 1) < t <= D * m`. The inner range is `min(D, t - D * q)`, and `D` where the blocks are whole |
| The loops around a store read off its index (`solved_keeps`) | Each coordinate is one loop, up or down, and a sum of the loops around it |
| Any other way to read loops off an index, or off the loads of a sum (`Asked.one`) | A way back: both maps stay in the ranges, and each undoes the other |
| An operand of a sum or a product leaves the loop (`out_of_loop`) | By the laws it is one value at every trip |

A load of a stored cell reads the stored value, so the order of the trips is no part of what is computed. The
exception is a cell on a cycle, or one that leads to one: see "A kernel that loads a buffer it stores". A written body
still puts every load behind its store. Where a fact fails, the step is not taken and the loops stay as they were.

The last step is no match of trips but a law of the terms: a sum over `n` trips of `X[j] + c` is the sum of `X[j]` and
`n * c`, and a product takes `c` to the power `n`. Whether the operand reads the loop is asked of its value and not of
its text: `X[j] - X[j] + c` does not. The step comes before trips are dropped. After that, the hash would meet `c`
four times and not `n` times.

**The steps end in the listed nest** (`Core/Listed`). A nest is *settled* when the store is at the loop variables
themselves, no range is empty, every end, count and index is a whole-number sum that reads no loop of one trip, and
the loads tell the loops of each sum apart, one after the other, and rise along them. The reader that lists every trip
gives back a settled nest as it stands (`settled_back`). So any steps that end in settled nests, one for each
computation, end in the listed ones (`settled_read`).

`Core/Solve` computes the nest for the smallest class: coordinate `i` of the store is loop `i`, up or down, plus a sum
of the loops around it (`solved_back`). What leaves the class:

- `for i in 0..1: O[i] = X[i]`. The loop has one value, so its value has to be written in its place: `O[i] = X[0]` is
  settled.
- Parts of a loop that are not fused, and loops of a sum in another order than the coordinates it loads, or falling
  along them. `swapped` and `moved` bring them in.
- `for j in 0..4: for i in j..4: O[i, j]`. `swapped` refuses, since one range reads the other loop. The settled nest
  is `for i in 0..4: for j in 0..i + 1`. `Asked.one` checks that answer and does not find it.
- Flat indices, quotients and remainders: digits first. A clamp in an index or an end, and two operands of one sum
  that load the same cell.

Where the steps refuse and a listing would find a nest, the loop runs every trip. Nothing is joined wrongly, but a
second spelling that is not refused gets another fingerprint. That is the case to count in the code.

**A range has one writing** (`Core/Writing`).

- *Ends that are sums.* Two nests with the same trips are the same text (`ends_one`). No range is empty, and each end
  reads a loop only where that loop takes two trips in a row. A size beside loops is one more loop, around everything.
- *The least of several sums.* Two such ends with the same values are the same set of sums (`min_one`), where the
  ranges are long enough: each sum is the least at some trip and one step to either side in every loop. With fewer
  trips one end has two writings: `min(2 * i, 5)` and `min(2 * i, i + 2)` agree for `i` below 4.
- *A size alone.* Two ranges are equal at every size from 1 on exactly where their forms at `N + 1` are (`size_one`).
  So `N` and `max(N, 1)` are one end, and `max(N, 3)` is another.

### One run for each outcome of the tests

A key can do more with tests on trips than to keep them as symbols (`Core/Outcomes`). It answers them ahead of a run,
and runs the body once for each way that they come out together at some trip. Each trip stays free in such a run. **If
two bodies give one value at each outcome that some trip has, they are one at every trip** (`outcomes_decide`). A loop
with no test has one outcome, so it has the one run from above.

- *Any tests will do,* and each kernel may have its own. A comparison, the edge of a clamp and the end of a window are
  tests. A loop that is run whole has a test for each trip. A test that is not answered stays a symbol, which joins
  nothing and can miss a match.
- *The key holds each value with the set of its trips* (`outcomes_key`). Without the set, `a < 18` and `a < 19` have
  one key. Outcomes with one value are one entry. A piece of a loop is written from 0 on, and then a loop with a test
  and the two loops it is cut in are one value (`loop_cut`).
- *No trip of the loop will do for the free one,* the first and the last included. At each trip two indices can meet
  that are not one (`no_trip_is_free`).
- *The outcomes have to be taken together.* Two values can differ only where both of two loops are off their first
  outcome (`one_at_a_time`).
- *How many.* `t` comparisons of one trip with a number have at most `t + 1` outcomes (`outcomes_add_up`). Tests on
  loops that share no test multiply, where both meet in one value.
- *A test that reads a named size* may be taken for settled only where it is settled at every size.

One run for each outcome is as many runs as there are outcomes. The key in force does not do this: a test stays a
symbol.

### What a reader must hand the key

A key says that two values are one, and nothing looks at the pair again. The wrong matches that were found in the
compiler came from two places. Either the reader left something out, or the key's own code broke a rule. This list is
for the reader, and the next section is for the key.

The theorems start at the values that a reader made from the text of a kernel. **What the reader leaves out, no theorem
sees.** Only the pairs of the data files and a random search hold a reader to this list. So it hands over each of these,
or it refuses the kernel. The names are those of pairs in [`kernels.json`](kernels.json), each of two kernels.

| What the reader hands over | Without it, one key for |
| --- | --- |
| *Of a buffer that the kernel also stores:* which store ran ahead of each load of it. The order of the stores alone does not say it | "The old value of a cell that is updated, or the new one", "A load of the next cell in the loop of an update, or behind it", "A cell stored twice, in one loop or in two", "A test read once, or read again behind the store it guards", "A stored cell that no other store needs, loaded ahead of its store or behind it" |
| *Which of two stores is the last* in a cell that both may store, at one trip or at two. At loaded places nothing says that they never meet | "Two stores at loaded places that meet at two trips, in one loop or in two" |
| *A fold that is read while it runs:* its value at this trip, ahead of its update or behind it. It is no named size and no coordinate, also in a test or in the range of an inner loop | "A running sum, of other summands", "A running sum, or a running maximum", "A running sum ahead of its update, or behind it", "The running sum of one buffer, or of another", "A sum under a test of itself, or under none", "A sum that takes in itself" |
| *A name that is bound again:* the value it has now, and not that of an older fold with this name | "A running sum with the name of an older sum" |
| *Every update of a fold,* and not the last one alone | "One sum with an update in each of two loops, or the last alone", "One sum with an update ahead of the inner loop, or without it" |
| *The loops that an update names,* where they are not the loops it stands in, as an update over `i` alone inside a loop over `k` that does not start the fold again | "An update that names another loop than the one it stands in". Lost, the key is that of a fold with no update |
| *A name in a test or an index:* what it is bound to, also where the text reads it ahead of its binding | "A test on a running sum, or on a running maximum: the third trip" |
| *The seed of a fold:* it is an operand | "The start of a maximum" |
| *The trips of a fold,* also where the summand does not read them | "Another number of trips, that the summand does not read", "A range, or the whole loop" |
| *A test:* its comparison, both sides and both arms, each in its place | "< and <=", "The arms turned round", "The sides of == with the arms" |
| *A recipe on a fold, or an observer* | None: the text of the pairs has neither. Refuse the kernel, or give it an operation of its own, named by all of it |
| *Which recurrence a call belongs to,* where the value of a call is kept and used again. "The step before" is another value in each recurrence | "The first step of one recurrence, or of another", "A call inside a step of a recurrence, and the same call behind it" |
| *The range in which a test was settled.* A test that a range settles holds only where the value is read inside that range. So a recurrence says the range of each of its places, or one that is read outside them is refused (`walk_inside`) | "A recurrence read past the range of its cell, with a test that turns there or none". A range may follow the step or another coordinate: "A recurrence whose range follows its step, read past it, with a test that turns there or none" |
| *Types:* of every operation, load, literal and store, and each conversion, also those that nobody wrote. A number with no stated type has one too | None here: `one_or_two.loop` has pairs with types, as "A quotient in a value that is cut to a whole number" |
| *What a buffer is declared as:* its type and its sizes, in its label. `X[i, 0]` with `X` 8 or 16 wide is one value, and the cells lie apart in memory | None: the kernels of the file have no declared sizes |
| *The mark of a window,* with the extent of the axis it is cut from. A loop over a block of a split and the same loop over a plain range store the same values, and are two kernels by decision ("Windows inside") | None: the kernels of the proofs have no window, and no value tells the two apart |

The last column is what a pair shows. That the list is all there is, is not proved.

- **A multiple at a whole type** has to be a whole number, compared as it is and not modulo `2 ^ n`. A quotient by 4
  at a whole type is an operation, and never the multiple `1/4`.
- **An infinity** has to be an operation with no operand. As the constant of a sum it would pass for any multiple of
  itself.
- **A buffer that only a dead load reads** is in no stored term. If the stored body still loads it, there is nothing to
  hand it. So a body is stored without its dead loads.
- **Anything else that a kernel says,** as a load at a loaded index, a recurrence, or a reduction with a base, needs a
  name that says all of it, and its operands in order. What has no such name is refused.
- **A sum in a sum is one sum** only where all its terms have one type. That the inner sum states no type is not the
  test: `x + y` at `f16` is still a sum at `f16` where `z` is `f32`, so `(x + y) + z` and `(z + y) + x` are then two.

**Two indices are the same** when they are equal at every input that is allowed (`SameIndex`). The input holds the
loops in their ranges, the sizes from 1 on and the loaded whole numbers in their types. One such index may then stand
for the other anywhere (`same_index`). A key with free trips does not find every such pair, so this is a question for
the decision procedure, ahead of the key. A loaded whole number is a variable there. A quotient and a remainder by a
literal are inside it, and so is a type that wraps, as a remainder. *Outside of the procedure* are a product of two
loaded whole numbers, a quotient by a loaded one, and a float cut to a whole number. There a match can be missed.

### What the key's own code must get right

Here the proofs speak: each theorem on the key has its rule as a condition. That a program keeps the rule is again held
by pairs and a random search. The names are those of pairs in [`one_or_two.loop`](one_or_two.loop), if no other file is
named.

| The rule | Where the proofs have it | Broken, one key for |
| --- | --- | --- |
| *The number of a loop.* It is never that of a loop around it that its body depends on, in any way | The condition of `free_key` (`Body.Right`) | "A loop inside that takes the number of the loop around it, whose trip comes in through a value". In `kernels.json`: "A short loop around a store at a loaded place, and the loop around it", "A loop in a subroutine that a short recurrence calls, and the loop around the recurrence" |
| *The number in the leaf of a fold.* The leaf says which one its loop took | The same (`Symbol.fold`) | "A fold whose key does not say which number its loop took". In `kernels.json`: "A sum whose term names a trip and does not follow it" |
| *The name of a loop.* A loop that is told by its depth needs the depth at which the loops of the sum start | The names are given in the theorems | In `kernels.json`: "A maximum of the row ahead of the loop, or of the cell in it: loops counted from outside have one name" |
| *The folds that a total is told with.* They are all that it reads, and all that those read. A loop that is cut is one loop only where each of them goes on | `own_folds`, `cut_own` | In `kernels.json`: "A sum that goes on in a second loop, and the maximum that it reads goes on too or starts again" |
| *A test, a clamp or a quotient on a trip or a size.* It is a symbol of its operands, unless it comes out one way at every size and every trip. No list of sizes settles it | `free_kernel` has each size free. That bounds settle a test rightly is not proved | "A test between two sizes of the list", "A clamp above the list", "A remainder in the middle", "A divisor that does not divide 430080", "A test of a trip against a number that no size of the list reaches", "A test of a trip against a number past 2^44", "A test of a quotient, where the end of the loop is not known". In `kernels.json`: "A test of a trip that starts at a remainder, or none" |
| *A test spelled by its range, and a trip read as the number that a test holds it at.* The range is that of every read of the value. The number goes in where the flag of the test multiplies, and another trip does not go in at all | The conditions of `one_test`, `pinned_times` and `put_right` | `Core/TestedTripsExamples`: a test over nine trips that is read over ten, and the number of another trip that a loop inside has |
| *A dead buffer.* It is asked for with all labels different | The condition of `dead_told` | "Two buffers that do not move the key while two others have one label" |
| *Tied buffers.* With one label for two of them a key only proposes | `free_labelled`, and the condition of `free_kernel` | "Two buffers that change places in both kernels" |
| *The arithmetic of the hash.* Two whole numbers that lie a multiple of its prime apart are two numbers, so a literal is kept as an exact number beside the hash | Nowhere: values are exact in the proofs, and the chance is argued. The pairs guard the arithmetic of a program alone | In `kernels.json`, for the prime `2^61 - 1`: "A cell, or the cell 2^61 - 1 behind it", "A factor of 2^61, or none", "2^61 more, or 1 more", "A maximum with the least normal number, or with 2^122 times that" |

That these are all is not proved. A search against the compiler's key found many of the faults in both tables, and each
of those has a pair.

### The chance that two kernels have one

This is argued and not proved. Take values of words modulo a prime `p`, and mixing functions that act as random ones.

- **One pair.** The difference of two terms that the laws tell apart is a polynomial in random numbers that is not
  zero. A random point is a root with a chance of at most `d / p` a word, for the degree `d` (Schwartz and Zippel).
  With `k` words, each with its own random numbers, it is `(d / p) ^ k`.
- **The degree.** A sum has the degree of its operands, and a product adds the degrees. A call, a quotient that is not
  computed and the hash of a set of operands start again at 1. So `d` is the number of factors of the longest product,
  written out, between two such operations.
- **All pairs.** A million operations have below `2 ^ 39` pairs. With `p = 2 ^ 61 - 1` and two words the chance is
  below `2 ^ -60` for every `d` up to `2 ^ 11`. One word is not enough at any degree.
- **Two halves.** Terms that differ by distribution alone agree in the half that is not scrambled. So each half needs
  two words, which is 4 words or 32 bytes for a value. A literal is kept beside it as an exact number, since modulo
  `p` a third is a number like any other.
- **What it leaves out.** Rows of tests that were not tried, and cells that were left out.

A maximum costs more: its table has a value for each operand. For a causal maximum over 4,096 rows that is 8.4 million
values, or 268 MB, where only the finished maxima are kept.

### The method, for a program

**The key is one run, with a second hash beside it.** Each named size and each trip has a random number in it, each
loaded whole number a number, and every other load a hash.

1. Give each buffer and each size a label. The number of a size is made of its label, as a load is made of the label of
   its buffer. It goes into sums and products.
2. A test, a clamp or a quotient on a size or on a trip is a symbol of its operands, also as the end of a range, unless
   it comes out one way at every size and every trip.
3. A load of a whole type is a fixed mix of the run, the label of its buffer and its cell. A boolean is 0 or 1. Draw
   half of the others from -3 to 4, and half from a power of two, give or take one, with either sign. Bring each into
   its type.
4. Do every operation between whole numbers on the numbers, in the width of the type. A comparison of them is 1 or 0.
   An index is then a plain place.
5. Where a whole number is stored or meets a float, its hash is the literal of its number.
6. Any other test mixes the two hashes with the run and with the comparison, and takes one bit. Swap `>` and `>=`
   first. For `==` mix the sum of two separate mixes. `!=` is `==` with the sides swapped.
7. A select takes one side. A condition that is a boolean is read as `!= 0`. A `Cond` block runs its body or its other
   body.
8. Bring the loops of a sum to one form, and a loop to its digits. Then fold each summand by itself, and read each loop
   once, with a random number for its trip ("Every trip is free"). The count of trips goes into the hash of
   the fold. A loop of up to 8 trips may be run whole.
9. At the end each output cell adds its value. A cell that was not stored in this run adds the load of itself. The key
   has the second hash of each cell beside it ("A choice on a loaded value"). That one answers no test, so what steps 6
   and 7 answer adds nothing to what the key tells.

The powers of two in step 3 are advice, and were not run. Steps 3 to 7 are explained in "A loaded whole number in a run"
and "Tests that a run answers".

**It refuses, by name:** a quotient or a remainder by what can be 0, as one by `N - M`, which is 0 where the two sizes
are equal; a number that leaves 128 bits where its type does not wrap; a store at a loaded place, since two trips can
store the same cell; a `Cond` with anything but stores and the values they read; two stores of one cell in one run;
and a loop over a large size for which no structure was found.

**It splits, and does not refuse,** two kernels that are one only for the numbers that somebody knows: `X[i]` and
`X[min(i, 9)]` where `i` is said to be below 10.

| A test for the program | One or two | What it catches |
| --- | --- | --- |
| `x < 1 ? a : (x < 2 ? b : c)` and `x < 2 ? (x < 1 ? a : b) : c`, whole | One | A coin for each test |
| `x + 1 < y + 2` and `x < y + 1`, whole | One | A number drawn for a computed value |
| `x < y ? a : b` and `y <= x ? b : a` | One whole, two for floats | A float test turned around |
| `x * (y + z) < c` and `x * y + x * z < c`, floats | Two | Float tests answered with numbers |
| `x == 3 ? a : b` and `b` | Two | Too few runs, or numbers from too far |
| `c && x ? y : 0` and `c ? x * y : 0`, or `c \|\| x ? y : 0` and `c ? y : x * y`, with `x` loaded | Two | A loaded value taken for a truth value |
| `if t: O[i] = x` and `O[i] = t ? x : 0` | Two | A cell that is not stored counted as 0 |
| `if t: O = x; if !t: O = y` and `O = t ? x : y` | One | Order of stores, or the opposite of a flag |
| `X[N - 1 - i]` over `0..N` stored at `i`, and `X[i]` stored at `N - 1 - i`, at two sizes | One, with one form of the loops | An index that is text |
| `X[min(i, N - 3)]` and `X[i]` over `0..N` | Two | The last trips left out |
| `X[min(i, 5)]` and `X[i]` over `0..N` | Two | Small sizes alone |
| `min(N, 3)` and `3` as a range | Two | Large sizes alone |
| `N // 4 * 4` and `N` as a range | Two | Multiples of 4 alone |
| `N % 2` and `1`, or `(N + 1) // 2 * 2` and `N + 1`, as a range | Two | Primes alone |
| `min(M, N)` and `M` as a range | Two | One order of the two sizes in all runs |
| One kernel with `M` and `N` named the other way round, neither of them an extent | One | A number by name, or by a buffer alone |
| `X[i % 1, i // 1]` and `X[0, i]`, `i` loaded | One | A quotient as a fresh value |
| `X[(i // 4) // 8]` and `X[i // 32]`, `i` loaded | One | A quotient that belongs to its divisor |
| `(a + b) // 2` in a byte, and in 32 bits | Two | A sum that does not wrap |
| `m = i > 0; y = m * x` and `i > 0 ? x : 0`, `i` loaded | One | A comparison that is hashed |

Five pairs that are one here can still be told apart by the second hash: the first two, the third for whole numbers,
the two stores under `t` and `!t`, and `m * x`. The last two are one once choices are written in one form.
[`one_or_two.loop`](one_or_two.loop) has the other pairs.

## A written body

A writer turns a kernel into the body that is compiled. It may take any step that is right. Its body is checked
against the kernel as it came in.

### The values of a kernel

A run gives a hash to each value. So it also says which values of one kernel are the same (`Core/Repeats`).

**Two places with one value** are repeated work. A place is anything that has a value: an operand in one trip, a trip
of a loop, a stored cell. By the laws the two are equal exactly when every run gives them one hash (`repeats_hash`).
So one run misses no repeat, and can only propose one too many. Where the places are the trips of a loop, the value
stands outside that loop (`repeats_loop`).

**How often a value is used.** Count one use for a stored cell that holds it, and one for each other value that reads
it, however often that one is computed. A load, a number and a multiple are no work. A factor taken twice is one use.
The count can be asked of the hashes (`found_by_hash`). Which of these values get a name is the writer's to choose.

**A sum and its multiples are one value** (`core`), so a name for one serves the others, each use with its own
multiple: `exp(2 * N[i])`. Two values have one core exactly where one is a multiple of the other (`one_core`).

- *Asked of hashes* (`multiples_hash`). Divide each hash by its first number that is not zero. Then two hashes are one
  exactly where one is a multiple of the other. A hash that is all zero, by chance, cannot be divided. Leave that
  value as it is.
- *A minus* is the multiple -1. So `x - y` and `y - x` are one value.
- *A number in the sum* goes along: `x + 1` and `2 * x + 2` are one value, `x + 1` and `2 * x + 1` are two.
- *A rounding.* `3 * x + y` and `6 * x + 2 * y` share `x + y / 3`, and no float is `1 / 3`. Numbers are exact in the
  proof.
- *A loop can split.* `exp(A[i] - A[3 - i])` at `i` is -1 times that at `3 - i`. So half of the values are enough, and
  a loop that names them becomes two.

**The values are those of the table,** and not those that a text computes on its way. `(2 * x) * y` computes `x * y`
nowhere, and the table has it there. So a program reads a sum in a sum as one sum, the same for products and maxima,
takes the multiples out of a product, and drops a sum of one operand. **A loop is the exception: it stays a value**
(see "Decisions"). In a flat table a loop inside a longer collection is lost: `(sum over j of C[j]) + A[i]` and the
same with `B[i]` are two flat sums, so the loop that they share runs twice. Where a kernel comes in with other loops
than its twin, the two can have two keys, and the match is lost. Such pairs, each with one table:

- a mean written as a loop, and the same with its operands written out;
- `sum over j of (A[j] + C[j])`, and the sum of the two loops;
- a loop with one trip taken back, as `(sum over j in 0..5 of A[j]) - A[4]`, and the shorter loop;
- the maximum over all `A[j]` and `A[i]`, and the maximum over all `A[j]`;
- two halves of a loop, unless the loops are first brought to their one form.

**A repeat that not every run has** is refused. `exp(t ? a + 1 : b)` and `exp(a + 1)` repeat where `t` holds, and only
there. The same for the number that a run picks for a named size.

### Ties under the labels

The statements of a level, sibling loops, and the operands of a sum, a product or a maximum are sets. A text needs an
order for each, and fingerprints give one but for ties. A tie is not always a symmetry, and a symmetry is not enough:

- *No symmetry.* `A*B + B*C + C*A + D*E + E*F + F*G + G*D` is a triangle and a square. Each input is in two products,
  so all seven have one label, and all products have one fingerprint. No renaming that keeps the kernel takes `A*B` to
  `D*E`.
- *A symmetry, and still two texts.* `exp(A) * exp(B) + sin(A) * sin(B)` stays as it is with `A` and `B` swapped. But
  each product settles its own tie. One text begins `exp(0) * exp(1)`, `sin(0) * sin(1)`, and the other ends in
  `sin(1) * sin(0)`.

**So number the buffers first, and once for the whole kernel.** The key already looks for that numbering: the labels,
then each buffer of a tie in turn, and the least fingerprint. Take the fingerprints of the members under the numbers
that it found, with every trip free. Two members then tie only by chance. Several numberings can be the least. They give
one text, as they are the least writings of `key_right`.

### The check

The fingerprint of the body is compared with that of the kernel as it came in, and where they differ the body is
refused (`checked`). So the writer may guess. The check cannot see that two spellings got two bodies.

**What the check may not share with the run that guided the writer.** A run is blind to what it proposed itself: where
two values have one hash in it, one can stand for the other in any text, and each hash above stays. So the check needs
its own

- **numbers:** for the loads, the operations, the tests, the loaded whole numbers and the named sizes.
- **trips:** `exp(A[max(0, min(i - 4, 3))])` and the same with `i - 5` agree at the first and the last two of 12
  trips. A check at those trips lets one stand for the other.
- **loops:** those of the kernel as it was written. If the kernel is first brought to its one structure by the code
  that the writer uses, a mistake there is on both sides.

`checked` asks that every trip runs, so it speaks of the full check alone. Run every trip of both at small sizes, or ask
a key that decides for each merge. The check in a compile is a sample (see "Decisions"), and finds a mistake only where
it meets it.

**Which cells a sample runs.** Both bodies are at hand, so one list of cells serves both, and it needs no form of the
loops. No theorem asks for certain cells. Cells drawn at random will do, with the first and the last cell of each axis.
Each cell is computed with all of its trips and with every stored cell that it loads.

**A key confirms.** If two values have one key with every trip free, once the buffers of the first are renamed, the
first with its buffers renamed is the second at every trip (`free_key`, `named_value`). The renaming is the list of
arguments. So a run whose loads read no name proposes the pair, and the key with the names in it confirms it. Where the
two have two keys they stay apart. That costs a subroutine that is not shared, and never a wrong value.

### Copies that move are one loop

*Copies* are one computation written out several times, with one whole number in it that counts the copies. They are
the trips of one loop: trip `t` is the body with `t` put in wherever the coordinate stands. That can be an index, the
extent of a loop inside, a test on a coordinate or a whole-number argument, and never a float literal, a type or a
buffer. The *roll* writes that loop (`Core/Roll`):

| Copies | As written | Rolled |
| --- | --- | --- |
| As statements | `O[0] = f(X[0]); O[1] = f(X[1]); ...` | `for i: O[i] = f(X[i])` |
| As operands of a sum, a product or a maximum | `a[0] + a[1] + ... + a[7]` | `sum over i in 0..8 of a[i]` |
| In a chain: each takes the result of the one before | `s1 = f(s0, X[0]); s2 = f(s1, X[1]); ...` | `S[0] = s0`, `for t: S[t + 1] = f(S[t], X[t])` |

The roll is a step on the body as written, where the copies stand one by one. It never looks for a loop in a flat
table. It comes first in the writer, ahead of the steps that bring the loops to one structure.

**The facts** (`copies`), with each load of a copy made an argument:

1. *One computation.* The body with `t` put in, and with the arguments of copy `t` in place of its own, is copy `t` by
   the laws. One key says so.
2. *The strides.* Each argument is at cell `a + t * d` of one buffer in copy `t`, and `d` can be 0. Each has its own
   `a` and `d`. If the copies are statements, the cells they store are asked the same.

With these, copy `t` is trip `t` of one body. The statements can stand in any order and between others (`stores`), and
so can the operands (`operands`). `stores` holds for cells that are read in the written order too, once the loads are
marked. If a copy has a symmetry, as `exp(a + b)` has, its arguments can be matched in two ways, and the strides may
hold in one of them only. So ask all of them.

**A chain needs no argument of its own.** A copy may load what another copy stores, and that load moves like any
other. The loop starts at the first real copy, and the *seed* is what that copy takes for the state. Two links are a
chain already, and nothing has to move from one to the next: with every stride 0, `stores`, `rolled` and `few_steps`
hold as they are. The laws come first: `x / 2 / 2` is `x / 4`, and is no chain.

| Kernel | What is done |
| --- | --- |
| The first or the last copy differs | It stays beside the loop of the others |
| One in the middle differs | Two loops, and that copy between them. In a chain the second loop starts from its result |
| The copies load `X[0]`, `X[1]`, `X[3]` | The first two roll. No stride has all three |
| Something else reads the result of step 2 | It rolls. Every step has a cell, so the reader loads `S[2]` |
| A test on a loaded value in a copy | The facts have to hold in every run. What holds in some runs only is refused |
| One copy alone | No loop |

**Prefix sums** (`running`). In `c[i] = x[0] + ... + x[i]` no cell reads another one. What makes it a state is that
the collections grow: each has the operands of the one before and some more (`collected`). One statement serves a sum,
a product and a maximum. The rolled body has loads that the kernel had not, so `rolled` serves it: it asks that no
load leads back to its own cell. `c[i]` has to be a whole value of the table, in a cell or inside another value.

- *What a collection starts from* is one of its operands, and is the seed: 0, 1, or the start of a maximum.
- *A multiple at each step* of a sum is a state as well. In `s = s / 2 + x` the operands of the step before are all
  halved. Where one multiple takes the old operands to some of the new ones, and the others are of one kind, the step
  is that multiple of the state and the others. Through a maximum none goes.
- *A window that moves,* `x[i] + x[i + 1] + x[i + 2]`, loses an operand at each step, so it is no such chain.

**Which chain is taken is the writer's.** Eight copies are one loop of eight, or one of four over pairs. One step at a
time and two at a time have one table (`together`), so either may be written. The first part of `together` says the same
of a recurrence of the frontend (`recur`, `run`). There is more than one chain in `g (f g)^3`, in `f` on `X[5]` and then
on `X[0]` to `X[7]`, and in a grid of copies, which rolls twice.

**The text of a step is not fixed by the values.** Two spellings of one computation still get two forms here:

- *A seed that hides the loads.* From the seed 0, `s * X[t]` and `s * X[t + 3]` are 0 at every step. Refuse the roll
  where all kept steps have one value.
- *A cell of the state that another one gives.* With `s1 = 2 * s0` at every step, the step of `s1` can read `s1` or
  `2 * s0`. So one rule has to say which stored cell a value is loaded from.

**A few steps** (`few_steps`). A run may keep a few steps of a rolled state, the first two and the last two as for a
loop. The load of the step before then has a value that belongs to its buffer and cell, and not the value of that
step. This is right where the state is in one form: the same cells, the same number of steps, the same seed by the
laws, and at each kept step the same text by the laws, *with the load of the state in it as a load like any other*.
Equal values are not enough, as the two cases above show. The seed is always kept, since a stand-in hides it. The
number of steps goes into the hash as written. A step with a test that holds only at trip 3 is missed, as in any loop.
So such a key does not decide where a step has a test on its trip.

**What is not proved.** That a rolled prefix sum has no cycle where the written kernel had none. The argument: a step
adds a link only to a value that it had inside it, so what the new link leads to, the step led to before. That a
program finds all copies. That the readers give two spellings one step text.

### A body that is right at every size

A kernel with a named size is compiled once and served at every size, and a check at a few sizes does not say that its
body is right at all. **A body that is reached from the kernel by right steps is right, and no run is needed**
(`steps_right`).

*What makes a step right* (`Step`). Each old term is, by the laws, what the new one means. A part of the new term may
be a load of a cell that the new body stores with that meaning. New cells may be there. The statements may stand in
any order. *What is asked of the last body.* No cell is stored twice. Every load of a stored cell stands behind the
store. No load asks for what a cell held before its store.

The statement speaks of a kernel and a body at one size, and it holds at each. So a step that is right at every size
has a yes for every size to its question. That each step below is a `Step` is argued from the theorem beside it.

| Step of the writer | Is it right at every size? |
| --- | --- |
| A loop is moved, turned, cut into digits, or changes places; two loops become one | Yes, where the facts of `step_keeps` hold at every size |
| An operand is taken out of a loop | Yes, by a law (`out_of_loop`). Its multiple is the number of trips, written as the range is |
| Copies become a loop | Yes, at every number of copies (`copies`, `stores`, `operands`) |
| A prefix sum becomes a state | Yes (`running`). It is one step for each cell, and the last cell comes first |
| A value gets a name | Yes, where a key that decides says yes and the cell of the name has every loop that the value reads |
| A named sum is written without its multiple | Yes: each use is that multiple of the load, by a law |
| The operands of a set are put in order | Yes, by a law |
| Statements are put in order, and nests share a loop | Yes, where every load is still behind its store at every size |

**What this does not cover.**

- *A repeat that is taken on its hash alone.* Two values can have one hash by chance, or at the sizes and trips of the
  run only. The run may propose the pair, and a key that decides has to say yes.
- *The loops of a name.* A writer that takes those that tell the values apart in a table has looked at one size. To
  close it, ask for every size that the value reads none of the loops left out.
- *Loops that are read off a table.* They are right at the size of the table, and only checked at others.
- *A value with a test on a loaded number.* `written_says` is right in every run and at any ranges, but `Step` is
  about terms without a choice. The two are not put together.
- *The numbers of the buffers.* The body has the names of the kernel here. With other numbers it is the kernel
  renamed.
- *A cell that is loaded ahead of its own store, a type, and a window.*

## Runs that are no part of a key

A run at picked places does not decide: another kernel can agree there and differ elsewhere. It has two uses. **It can
test a program:** two kernels with one key have to agree in every run. **And it can check a written body,** on a sample
of its cells. The first two sections say when a few places are enough, and why no fixed ones are. The others have the
runs. What two of them say of one run holds for the run of a key as well: "Tests that a run answers" and "A loaded whole
number in a run".

### When a few places are enough

`Core/TestSets` states once when a few places of a large domain tell what a kernel is. A kernel is read as a **cut** of
its domain into pieces, and a **function** on it. What is hashed is a mark for the cut, and at each kept place the place
and the value there. The kept places are chosen from the cut.

`one_key`: two readings have one key exactly where they have one cut and one function, if

1. the mark and the kept places tell the cut;
2. the kept places are a **test set** (`Tells`): two functions of the class that agree there agree everywhere;
3. the hash at a place tells the values there. With random numbers that is so up to a chance, and is argued.

And **no fixed list of places does**, where a test may turn anywhere: it tells all thresholds only if every place is on
the list (`fixed_misses`). **The key takes one place that is on no such list:** the one where every trip is free.

| Rule | Places, and the class of functions | What is kept | Condition 2 | It asks for |
| --- | --- | --- | --- | --- |
| Loops inside each other, read once | Trips of all the loops, and one point more | That point: every trip is free | `free_tells`, to any depth | The two parts in "Every trip is free" |
| A choice on a loaded value | Answers of the tests; the value of the arm | A second hash that takes no side | `both_arms` | Choices in one form ahead of it |
| A dead buffer | The kernel, and the same with the buffer marked | **All that the key keeps**, with every other label told apart | That of the key itself | One run alone is a smaller set, and can miss it |
| Named sizes | Sizes from 1, and one point more | That point: every size is free | `free_labelled` | No loop takes the number of a size that its body reads |
| Named sizes, in the test of a program | Sizes from 1 | A fixed list | `two_periods_told` for one size with a period up to 4; `one_size`, `prime_sizes`, each for its own class | By `fixed_misses`, a test on a size is told only where it turns between two sizes of the list |

Only `free_decides` goes through `one_key`. Where another theorem is named, it is condition 2 as it stands. What the one
statement adds is the list of what to ask of a new rule, and `fixed_misses`.

**One kernel, two cuts.** A cut that is read off the text can differ for one computation, and then a match is lost.
For the body of a loop there is a form that can not (`Core/OneForm`). From some trip on, the trips fall into classes,
and on each class every index is a start and a step. With the least number of classes, two bodies have one form
exactly where they are equal at every trip (`form_exists`, `one_form`). So `X[a]` and `X[a / 4 * 4 + a % 4]` have one
form. How a program finds the least number of classes is not proved.

**What the statement does not cover.**

- *The names of buffers.* `short_search` says that a key reads no name. Nothing is sampled there.
- *Values that a kernel never meets.* A size below 1 is outside the domain, so a run with one proves nothing.
- *Loops in another order,* or two loops for one. That is the matter of the steps on loops, and a lost match without
  them.
- *That a program computes the cut rightly.*

### With smaller sizes

The run takes every trip. Can a kernel with loops of 4,096 be told from another at a smaller size?

- **With a fixed number of operands: yes.** Take a term whose indices read one variable, a trip or a size. A threshold
  and a period that serve every test `a = b` of two of its indices are read off the numbers in them. Below their sum
  two such terms are told apart if they ever are (`enough_trips`).
- **With a sum that counts: no.** Nested loops give every polynomial with whole numbers, and a maximum of `exp` of
  them holds `exp(0) = 1` exactly where the polynomial has a root below `N`. So there are two kernels that are one up
  to the first root, and two from there on (`no_bound`). With `a * a = 61 * b * b + 1` that is 1,766,319,049, and the
  numbers in the kernel are 61 and 62.
- **So no bound can be computed.** One that could would decide whether a polynomial has a root in whole numbers, and
  no program does (Matiyasevich, 1970). This is so for every way to compare two kernels at all sizes, a normal form
  too.

**A number in a kernel is not a size.** Nobody said which of its numbers go together. A loop of `n + 1` is a loop of
`n` and one trip more, and a loop of `a * b` is `a` by `b`. A replacement of numbers that keeps both keeps every
number (`no_shrink`). One that does not splits one computation in two. It can also join two: `X[min(i, 5)]` is `X[i]`
over 4 trips and not over 8.

### Tests that a run answers

A key keeps a test on a loaded value as it is. A run has to answer it (`Core/HashTests`). **One run gives every load two
things: a hash, and a whole number.** Where a test on whole numbers comes, the run compares the two numbers and takes
one side. So a loop with 4,096 trips and a test in each is one run with 4,096 answers, and not `2 ^ 4096` rows.

- **A test on whole numbers** compares exact numbers. The number of a load is drawn, and the number of a sum, a
  product or a maximum is computed. So `x < 3` and `x < 4` get the answers of one `x`.
- **Any other test** is answered by a function of the two hashes, such as a coin made of them. `x > y` is read as
  `y < x`, and `x == y` gets a function that does not see the order. `y <= x` is a function of its own, since with a
  NaN it is not the opposite of `x < y`.
- **Every run is a possible row** (`one_row`): `I[0] < n` without `I[0] < n + 1` is none. And what is computed is what
  the kernel of that row gives with its tests resolved. So kernels that the laws call equal in every possible row agree
  in every run (`runs_same`).
- **What is given up:** `x < 3` gives `x < 4` for floats too, and two kernels that are one only by that have two
  fingerprints.

**How many runs.** The fingerprint of a kernel is the list of its runs, drawn once for all kernels. No number of them
is enough: for any list of runs there is an `n` so that `x < n ? a : b` and `a` agree in all of them (`runs_miss`). A
row that comes up with a chance of `q` is missed by `k` runs with a chance of `(1 - q) ^ k`. The numbers need both
sides of 0. They must not be taken from the numbers in the kernel's text, which `x < 7` and `x + 1 < 8` do not share.
A miss is a collision of the runs, and the second hash tells it.

### The list of sizes, a test

**One run is one possible input, and a size is part of the input** (`Core/HashInputs`). Then `0..N` has two plain
ends, `X[N - 1 - i]` and `X[min(i, N - 3)]` are plain cells, and nothing is left to decide about `N`. **Kernels that are
one at every size agree in every run** (`one_input`). It is `same_fingerprint` at the number that was picked.

**The other way does not hold.** `N` and `min(N, 10 ** 9)` agree at every size of the list, and no list closes that
(`fixed_misses`). So the list is a test of a program: **two kernels with one key have to agree in all 16 runs.** That
tries the part of a program that settles a test by bounds. Both were tried on the known pairs with a named size and on
9,600 random kernels, outside of Lean:

| Two kernels with one key | The list of 16 runs | One run with the sizes free |
| --- | --- | --- |
| Known pairs | 21 | 0 |
| Keys of random kernels that hold two kernels or more | 223 | 0 |

Each kind of run below has a pair of kernels that no other kind tells.

**Which numbers.** They are a fixed list, the same for all kernels ([`sizes.json`](sizes.json), `Core/SizeRuns`).

| Runs | Why |
| --- | --- |
| Three with the sizes 1, 2 and 3 | `min(N, 3) - 1` is 2 from size 3 on. A named size is at least 1 |
| Six with large primes, a different one for each size, some 1 more and some 1 less than a multiple of 430,080, which is `2 ** 12 * 3 * 5 * 7` | A prime is never a whole number of blocks, so a last block that is cut off is always there, with one trip in some runs and lacking one in others. `N * M` is then no other product of sizes (`prime_sizes`). A sum has no such law: 7 + 5 is 11 + 1 |
| Two with multiples of 430,080, and one with sizes that are 2 more than a multiple of 4 | All large primes are odd, so `N % 2` would always be 1. And `N // 4 * 4` is `N` at every multiple of 4 |
| Three in the middle, from 67, 1,024 and 16,381 | So that `N < 100` is not `N < 50`. One of them has multiples of 4 that 3 does not divide, or `N % 3 == 1` and `N % 4 == 1` come out alike |
| One with all sizes equal | So that `M == N` is not `false`, and `M < N` is not `M <= N` |

- **Large enough for the clamps.** From some size on, every index of sums, clamps and multiples is a line `a * N + b`,
  and `far` gives that size. Above it, and above the difference of the two `b`, one size shows the same as every
  larger one (`one_size`).
- **Not read off the kernel.** Above the largest literal is not enough: `min(5 * N, 4 * N + 7 * 5)` turns at 35. It is
  also not allowed: `x < 7` and `x + 1 < 8` are one test with other literals, so one kernel would get two sizes.
- **Two sizes get two numbers in each run** past the small ones and but for the equal one, or a swap of them is not
  seen. Each of two sizes has to be the larger one in some run, or `min(M, N)` is `M` in all. Their numbers should be
  no multiple of each other.
- **A size that cannot be.** A kernel that is meant for multiples of 4 alone can load or store outside of a buffer at a
  size of the list. Two equal kernels both give nothing there, and `one_input` holds. So do not read off the kernel
  which sizes it is meant for. A place that is a loaded whole number is not checked, since most drawn numbers are
  outside.
- **No list closes the middle:** `N < 100` and `N < 90` still agree in every run. A size that is kept free tells them.

**What the list tells** (`Core/SizesTold`). Take a function of one size with a period `p` up to 4: `p` more in the
size adds one fixed number, as in `N`, `N / 2`, `(N + 3) / 4` and `N % 3`. If two such functions agree in the runs,
they agree at every size, whatever period each has (`two_periods_told`, `periods_told`). Nothing like it is proved for
a longer period, for a kernel with several sizes in one index, or for a test that turns between two sizes of the list.
The first and the last have pairs that every run joins. What the table asks of each kind of run is proved for this
list. That the large numbers are far above what kernels hold is not. Each run has numbers for six sizes, so a kernel
with more is not tried.

### A loaded whole number in a run

`X[i % 1, i // 1]` with `i` loaded is `X[0, i]`. **A whole number is computed in a run and not hashed.** A loaded one
has the number that the tests on it use. So a quotient is a quotient, a load at a loaded place is a load of a plain
cell, and no law of whole numbers is in the model.

- **Kernels that are one by meaning agree in every run.** This is `one_input` again. All laws hold, those of two
  divisors too: `(i // 4) // 8` is `i // 32`.
- **Its hash is the literal of its number,** where it is stored or meets a float. Then it makes no difference whether
  a sum, a product or a maximum is taken on the numbers or on the hashes (`whole_hash`).
- **Bytes wrap.** The number is brought into the range of its type after each step. A sum that wraps may wrap at any
  step (`digits_same`), and a quotient of it may not: half of `200 + 100` is 22 for a byte.
- **No name is read.** The number is made of the label of the buffer, the cell and the run (`input_renamed`). A small
  range can give the same number again. Then two buffers tie that could be told apart, which costs tries and is never
  wrong.
- **They are not primes.** They are spread over their range, with both parities and both signs, and near the
  thresholds of tests.

**What is lost.** Of all ways to draw `k` numbers, two functions agree in the share of numbers where they agree, to
the power `k` (`miss`). `k` is the number of runs times the number of kept cells that load a number of their own.

| Two kernels that differ in | Share where they agree | Draws for a chance of `2 ^ -64` |
| --- | --- | --- |
| Two bytes that have nothing to do with each other | 1/256 | 8 |
| Two numbers from -3 to 4 | 1/8 | 22 |
| `i % 2` and `j % 2`, or two booleans | 1/2 | 64 |
| `i == 3 ? a : b` and `b`, `i` from -3 to 4 | 7/8 | 333 |
| `i == 3 ? a : b` and `b`, `i` a byte drawn evenly | 255/256 | 11,335 |
| `i == 1000 ? a : b` and `b`, `i` from -3 to 4 | 1 | No number |

**So do not add runs for this.** With 16 runs and four kept cells, `i % 2` and `j % 2` are at 64 draws. With one index
for the whole kernel they are at 16, a chance of 1 in 65,536. A test on one number stays the weak case, as `runs_miss`
says it must.

**Whole numbers and floats.** A whole number that becomes a float is the literal of its number, rounded to the type. A
float that is cut to a whole number needs a number: where the float is a literal in this run, cut the literal, and
else make the number from its hash and the run. For this a run has to carry, beside a hash, whether the value is a
literal and which one. So no conversion is refused. What is lost: `int(x) < 3` and `x < 3` are answered apart.

## Types, infinities and other operations in a run

Each part here ends with what to build, what to refuse, and the test that catches a wrong build. A refusal has a name
and is counted. "Tried" means computed with numpy or a short script, and not proved.

### With types

Numbers are exact, and a type is a set of numbers with a way to bring any number into it (`Core/HashTyped`).

- **A conversion** takes the exact number of a value and brings it into another type. It does nothing to a number that
  the type has (`Numbers`). Three things follow (`facts`). A conversion to the type a value has is nothing. A value
  that goes through a type which has all of its numbers is converted once, so wider and back is nothing. Rounding
  twice to one type is rounding once.
- **Kept apart** (`kept_apart`): `x.half().float()` and `x`, and `(x + y).float()` and `x.float() + y.float()`. An
  `i32` through an `f32` is the first of these again, as `f32` does not have every `i32`. Three more are in
  `narrow_apart`: `x * y * z` at `f16`, and at `f32` with the result brought to `f16`; the same for a sum; and
  `(x * y) * z + x` and `x * (y * z) + x` where each product is a `bf16`. The last `x` is there for the names: without
  it the second is the first with `x` and `z` changed over, and the two are one kernel.
- **What never rounds:** a minus, an absolute value, a maximum, a minimum, a clamp, and a choice. Each gives a number
  that the type of the operands has, so it goes through a widening: `max(x.float(), y.float())` is
  `max(x, y).float()`. The minus and the maximum are two laws (`Facts`), and the others follow. The operands have to
  come from one type.
- **A maximum over a loop is not on that list.** One at `f32` starts from a number that `f16` does not have. So
  `max(x.float())` over a loop is not `max(x).float()`: where every operand is `-inf` they give two starts.

| Type | It has every number of |
| --- | --- |
| `f16`, `bf16` | `bool`, `u8`, `i8`. Neither has the other |
| `f32` | `f16`, `bf16`, and also `u16`, `i16`. Not `i32` |
| `f64` | `f32`, and also `u32`, `i32`. Not `i64`, which no float type has. The compiler computes nothing at it |

- **There is more than one way into a type.** From a float to a float it is the nearest. From a float to a whole
  number it is cut toward zero: 2.7 gives 2. The model asks only that a way does nothing to a number that the type
  has. So the cut is a way of its own, and two ways may be exchanged only where both do nothing.

**Where the model leaves the machine.** Inside one type nothing is rounded, and a value is rounded when it leaves its
type. To round behind every operation cannot be kept together with sums in any order. At `f32`, with `e = 2 ^ -24`,
`(1 + e) + e` is 1 where each sum is rounded, and `1 + (e + e)` is not. If both are true and a sum has no order, all
values are one (`rounded_sums`).

- **A sum at a type is one collection, and so is a product** (`one_hash`). `(a * b) * c` and `a * (b * c)` at `f16`
  are one kernel. A sum or a product at `f16` inside one at `f32` is one operand of it. The card rounds behind each
  factor, and keeps the two apart for about a third of all random factors. *The type is the one it is computed at.*
  Nothing is computed at `bf16`, so there is no collection at it: each such line is one operation at `f32`, with a
  conversion behind it.
- **A literal factor goes through a sum:** `p * (x + y)` is `p * x + p * y`, and `p * x + q * x` is `(p + q) * x`.
  `Core/Hash` has both for `f32`. At `f16` each changes about a third of all random cases (tried). A runner whose
  rounding at `f16` stands between the factor and the sum does not have them, which is safe and misses these matches.
- **The sum and the product of literals are exact numbers.** Keep fractions, and no `f64`: `(0.1 + 0.2) + 0.3` and
  `0.1 + (0.2 + 0.3)` differ there, and a function of them gives one kernel two fingerprints.
- *Between types, and for literals.* Nothing overflows, so a large number that is brought to `f16` is finite in the
  hash and an infinity on the card. A computed value is finite, so `0 * x` and `0 / y` are 0. A zero has no sign. A
  function of a literal is what the compiler computes.

**Whole numbers** need no hash of their own: see "A loaded whole number in a run". The numbers of a run have to reach
past what a float type has. `i.float().int()` is `i` for every `i32` up to `2 ^ 24`, and not for `2 ^ 24 + 1`. A run on
small numbers alone would join the two.

**True, and not in the model,** so a match is lost: *a minus goes through a narrowing,* `(-x).half()` is
`-(x.half())`. The normalizer takes a minus out of a product, a quotient and a sum, also where the operand has another
float type than the result, and out of a quotient at one type, for which `Core/Hash` has no law. That was read in the
code, and no kernel was run. *Two narrowings are* **not** *one:* `1 + 2 ^ -8 + 2 ^ -12` by `f16` to `bf16` gives 1,
and in one step `1 + 2 ^ -7`.

**What the identity reads** are the types of the body as it is written. An accumulator at `f16`, or a product on
rounded operands, that a schedule picks is decided after it.

**Build.**

1. A value is its type and its hash at that type. The type goes into the seed of every operation, load and stored
   cell.
2. An operation at a type first converts its operands to it. The sum or the product is exact. Where the rounding is a
   function behind the operation, a sum that reads a sum of its type reads what stands inside that function, and a
   product does the same with a product.
3. A table goes from (type, hash) to the narrower type and the hash that this value came from. To convert: if the
   types are one, stop. Look the value up, and go on with what it came from, if anything. If that has the target type,
   it is the answer. If the target type has all of its numbers, make a new hash of the pair, and enter it in the
   table. Else make a new hash of the pair, the target and the way, with no entry.
4. **The type a value came from is found by its hash,** and is no mark that an operation sets. `x.float() + 0.0` is
   `x.float()`, and its `half()` is `x`. A mark "computed at `f32`" would lose that. "The narrowest type that has it"
   is not one type: `f16` and `bf16` both have a `u8`.
5. A literal that its own type has is converted by computing it, in one rounding. One that its type does not have, as
   `1 + 2 ^ -24` at `f32`, is converted like any other value. Computing it would make it 1 there and back.
6. A minus and a maximum of two values that both have an entry from one type: compute there, and enter the result. The
   start of a maximum over a loop has no such entry.

**Refuse:** a type whose arithmetic is not stated. A cut is a function like any other, also of a number that is too
large.

| A test for the program | One or two | What it catches |
| --- | --- | --- |
| `x.float().half()` and `x`, `x` at `f16` | One | No table |
| `(x.float() + y.float() - y.float()).half()` and `x`, at `f16` | One | A mark set by the operation |
| `x.half().float()` and `x`, `x` at `f32` | Two | A rounding that is dropped |
| `(x + y).float()` and `x.float() + y.float()`, at `f16` | Two | An operation without its type |
| `(i + j).float()` and `i.float() + j.float()`, at `i32` | Two | The same, and an `f32` that rounds nothing |
| `i.float().int()` and `i`, `i` at `i32` | Two | An `f32` that rounds nothing in a conversion, a table of types that is too kind, or a run on small numbers. At `i16` it is one |
| `(a * b) * c` and `a * (b * c)`, at `f16` | One | A rounding behind each factor |
| `(a * b) * c` at `f16`, and at `f32` with the result brought to `f16`; the same for a sum | Two | A type that is left out where the operands and the result have it |
| `(a * b) * c + a` and `a * (b * c) + a`, each product a `bf16` | Two | A collection at a type that nothing is computed at |
| `max(x.float(), -y.float()).half()` and `max(x, -y)`, at `f16` | One | A minus or a maximum that is rounded |
| `z.half().bfloat16()` and `z.bfloat16()`, `z` at `f32` | Two | Two roundings made one |
| `x + (1 + 2 ^ -24) + 2 ^ -24` and `x + (1 + 2 ^ -23)`, at `f32` | One | Literals that are rounded |

### A function of a literal

`has_laws` holds for **every** table of values, since no law looks inside a function. So this choice is not one of
soundness, and it is open.

- **(a) Only listed fractions,** one list for each function, as `Function.value`: `exp(0) = 1`, and `sigmoid(0) = 1/2`
  joins it. Then `sigmoid(0.0) * p` and `0.5 * p` are one, at every type and with every library.
- **(b) The exact value, rounded to the type.** This is what the model for types says. It gives (a) wherever the type
  has the listed value, and it makes `exp(1.0)` at `f32` and that number as a literal one kernel. And `exp(-1e30)` is
  0 at every type, so a mask by `-1e30` under `exp` is then a shorter range, which "The laws" say it is not.

What (b) asks for: the operand is an exact number, rounded to the type first. The value is computed once, by the
compiler, and the literal is carried. The library has to be a part of the compiler, with every last digit right, and a
change of it needs a new version. Today `exp` is that of the machine that compiles, and two machines whose `exp`
differs in the last place would name one kernel in two ways. Round to `f16` in one step, not by `f32`. `rsqrt(9)` is
then the number of the type next to 1/3. A value that is too large, as `exp(1000)`, has no number in its type and
stays a function. *Test:* `sigmoid(0.0) * p` and `0.5 * p` are one. `exp(0.1 + 0.2 + 0.3)` in two orders is one.

### An infinity that is spelled

**Each run has an exact number beside each hash,** as it has for tests. A value whose number is infinite, or is none,
is that literal (`Core/HashInfinite`). No rule on infinities is added. `has_laws` says that the laws are kept. It asks
that a literal has its own number and that a product has the product. With `m`, `x` finite in every run:

| Claim | It follows |
| --- | --- |
| `x + -inf` is `-inf`, in every run | Yes |
| `exp(-inf)` is 0 | Yes, from a table for the functions at an infinity. So is `rsqrt(inf)` |
| `max(-inf, x)` is `x`, and `min(inf, x)` is `x` | Yes. Where `x` is no number it is false: the card gives the infinity |
| `max(inf, x)` is `inf`, and `min(-inf, x)` is `-inf`, for every `x` | Yes |
| `x * -inf` is `-inf`, `inf` or no number, by the sign of `x` in the run | Yes. It is a literal in each run, so the kernel needs runs with a number above, at and below 0 |
| `0.0 * m` is 0 where `m` is finite, and no number where it is infinite | Yes. So the law `0 * x = 0` asks for an `x` without an infinity in it, and so does `p * x + q * x = (p + q) * x` |
| `-inf + inf` and `0 * inf` are one constant that takes in every sum and product | Yes. A maximum gives the other operand, as the card does |

- **The theorem** is for kernels that the laws call equal, in every run. `x * (y + z)` and `x * y + x * z` are one
  function, and are kept apart on purpose.
- **The number may decide this, and nothing else.** It is exact. So whether it is infinite, and whether it is above 0,
  is the same in every order of a sum. On the machine that is false where a part of a sum overflows, as
  `60000 + 60000 - 60000` at `f16`. It is false for an `f64` too: `1 + 2 ^ -60 - 1` is 0 or not by its order. So keep
  fractions, or draw whole numbers. The number of a function, as `exp(x)`, can be any fixed number made of the hash,
  with the right sign.
- **A conversion of an infinity between float types is that infinity.** This is not in the proof, which has one float
  type.
- **The assumption: a loaded value is finite.** Where it is false, a mask that is loaded holds `-inf`. Then
  `0.0 * M[i]` and `M[i] - M[i]` were folded to 0, and the kernel as written gives no number there. `X[i] + M[i]` and
  `max(X[i], M[i])` stay right.

**One key at an infinity.** The theorems on keys are about values that all have a negative, and an infinity has none
(`Core/HashInfinite`). So they do not cover a value that can be infinite, as a parameter of a function can. A step ahead
of the key that cancels `x - x` or drops `0 * x` has to know that `x` is finite. These can be folded with no run: a sum
with one sign of infinity whose other operands have no infinity in them, a maximum with an infinity (with `-inf`, only
beside such operands), an infinity times a literal that is not 0, a function of a literal or of an infinity, and `-inf +
inf` and `0 * inf` to the constant. All else stays as it is written, as `x * -inf` and `0.0 * m` where `m` may be
infinite. A spelling of those that differs is a missed match.

**Build:** four states beside each hash: finite with its number, `inf`, `-inf`, no number. A choice is settled in each
run. The fingerprint of a cell reads the state. **Refuse:** a quotient with an infinity that is not a literal case of
the above, since the proof has none, and a function at an infinity that is not in the table. **Test:** the sum over
`j` of `exp(j <= i ? x : -inf) * y` is that of `(j <= i ? exp(x) : 0) * y`. `(-inf + inf) * 0` is not 0. `x * -inf`
and `-inf` are two.

### What a maximum over a loop starts from

The start is `-inf` brought into the finite numbers of the type, and that of a minimum is `inf` brought in the same
way. **Only the start is brought in.** A conversion of `-inf` to `f16` is still `-inf`, so a mask keeps its infinity.

| Type of the accumulator | Start |
| --- | --- |
| `f32` | -3.4028e38 |
| `bf16` | -3.3895e38. The number of `f32` would round to `-inf` here |
| `f16` | -65504 |

**The proofs, and the compiler until it changes, have `-1e30` at every type,** and this text has that number wherever
it describes the proofs. `maximumStart` in the opset changes together with the one constant of the compiler, as a step
of its own. At `f16` the compiler's converter turns `-1e30` into `-inf`, as its own test says. No kernel at `f16` was
run.

- **The type of the accumulator in the body decides,** and nothing else. A maximum at `f32` of values that come from
  `f16` starts from the number of `f32`.
- **It drops out of a maximum of loaded values.** They are finite, so none is below it, and a maximum over the one
  trip `X[0]` is `X[0]`. `has_laws` has this, where the table of the maximum does it (`Infinite.start`). A table
  without this keeps the start as an operand, and such a pair is a missed match.
- **Where it still shows.** Where every operand is `-inf` in a run, `max(start, -inf)` is the start. And beside a
  computed operand: the proof has the law for a loaded value only. A sum is not rounded in its type, so its exact
  number can be below the start. To drop the start there too, a literal at or below it has to drop as well, or two
  literals become one. The card agrees unless a sum overflows. This was argued and not proved.
- **What it repairs** (tried): a row of scores that are all `-inf`, through `x - max`, `exp` and the sum. From the new
  start the maximum is that start, `x - max` is `-inf` and the sum is 0. From `-1e30` at `f16` the maximum is `-inf`
  and all behind it is no number.
- **A quotient by that sum** is `0 / 0`. The card gives no number, with any start, and the law `0 / y = 0` gives 0. So
  a runner refuses a quotient by a literal 0.

### Other operations

**Any function of its operands in order.** That `over` and `call` can be any function covers these, with a condition
on each:

- *A power, a remainder and a floor division of loaded whole numbers.* The operands are converted first, and the type
  goes into the seed. Where the operands are literals, compute the value in every spelling or in none.
- *An operation with no order,* as `==`, `!=` and the exclusive or: a function that does not see the order. Any
  function is safe, but then `a == b` and `b == a` are two. The logical and bitwise `and` and `or` also hold an
  operand once, so they take the table of a maximum.
- *A load at a loaded index:* a function of the role of the buffer and the hash of the index. Where the index turns
  out to be a literal it has to be the value of the plain load of that cell. Only for a buffer that the kernel does
  not store.

**A minimum is a maximum through a minus:** `min(x, y)` is `-max(-x, -y)`. A minus never rounds, so this is exact.
`least_laws` has what follows for float types:

- The operands have no order, a minimum inside a minimum is flat, an operand twice is there once, and of two literals
  it is the lesser. `-min(-x, -y)` is `max(x, y)`.
- A clamp is a minimum of a maximum, and no third operation. A minimum over a loop starts from the start of the
  maximum with its sign turned, and that drops out in the same way.
- *The corners, tried on 2 million pairs at `f16`:* where one operand is not a number, both writings give the same,
  for a `max` that spreads it and for one that ignores it. An instruction may return either zero for `max(0.0, -0.0)`,
  so there the sign of a zero can differ, and nothing else can.
- *At a whole type* the lowest number has no number with a minus. There a run computes the minimum itself.
- *Not a law:* `max(x, min(x, y))` is `x`.
- *The key has this law* where every minimum is read as a maximum.

*Test:* `min(x, y)`, `min(y, x)` and `-max(-x, -y)` are one, and `min(min(x, y), z)` and `min(x, min(y, z))` are.

**A product over a loop** has a factor for each trip and starts at the literal 1 (`trips`). The trips have no order,
and a product of products is flat.

- **A factor that reads nothing of the loop** is a power: `c ^ 4096`, and with a named size `c ^ N`, a function of `c`
  and `N`. In a sum it is that many times the value: `4096 * x`, and `N * x`. `trips` has both for a number of trips.
- **Take such a value out of its loop before trips are dropped** (`out_of_loop`). Without that the hash sees the value
  4 times, and not 4,096 times, and a loop of 4,096 and one of 2,048 can become one.
- *Refuse:* a product that starts at another value than 1, unless that value is taken as one more factor. *Test:* the
  product of `x` over 3 trips is `x * x * x`, and not `3 * x` and not `x`. The product of `c` over 4,096 trips and
  over 2,048 are two.

**A call of a subroutine** is its body in its place: each parameter is the operand converted to the type of the
parameter, and each name of the body is a new one for each call. *Refuse:* a body that stores, or that calls itself.
*Test:* a kernel with a call and the same one written out are one, with two calls whose bodies use one name.

## A table of operations

`Core/Ops` has a row for each operation of the compiler but `bitcast`. A row says what the operation is **read as**:
an expression of the core over its operands. An expression with such operations means what it is when each one is put
in (`expand`). So nothing in the core changes for a new operation.

- **A head** is an operation of the core with laws: a sum, a product, a maximum, a quotient.
- **A text** is an expression of the core: `abs(x)` is `maximum(x, -x)`, and `x // y` of whole numbers is
  `floor(x / y)`.
- **An opaque operation** is a function that nothing is known of. With two operands it is that function of their
  maximum, each under a mark of its place: `x < y` is `less(maximum(first(x), second(y)))`. The marks keep the two
  apart (`ordered_apart`). With one mark for both, the operands have no order, as for `==` (`unordered_apart`).

**The columns are proved.** A row that claims to be commutative, associative or idempotent, or to have a neutral
element, and is not, does not build. `false` claims nothing: `!=` is commutative because its text is.

**What is opaque.** Of the 94 operations with a row, 10 are heads, 32 have a text, 48 are opaque, and 4 are opaque
unless an operand is a literal: a power, the two shifts, and the bitwise "and". Among the opaque ones are `exp`, the
logarithms, the roots and the trigonometric functions; the roundings to a whole number but `ceil`; the comparisons
`<`, `<=` and `==`; the operations on bits; `where`; `fma`; the packed types; and every fast form but `sigmoid_fast`.
The core has a `silu` with no law, and no row uses it.

**If you add a row, two things are yours to judge. Lean checks neither.**

- **That the text is right for floats.** Take the text the operation is computed by, or one that takes the same
  roundings. A sum is one collection rounded once, and so is a product. A sign, a maximum and a multiple by a power of
  two round nothing. So `silu(x)` is `x / (1 + exp(-x))`, and not `x * sigmoid(x)`, which rounds once more. The wrong
  text would build, and would make two results one kernel. **Read it in a compiled kernel.** The rows of `pow(x, 3)`
  and of `fma` were once judged from the numbers and were wrong: the compiler keeps the power function, up to ten
  roundings from `x * x * x`. Every row with a text was then held to the compiler's output, or to the code that writes
  it where no traced program has the operation.
- **What the row needs of its operands** (`needs`). It is a sentence and not a proof. A shift is a product only for
  whole numbers. Where the condition does not hold, or no one can tell, the operation is opaque. **See at which type
  each step is computed.** The compiler computes a `sigmoid` of an `f16` value at `f32` and rounds once, and its text
  at `f16` rounds at each operation, so the row needs `f32` or wider. A `softplus` of an `f16` value rounds at each
  operation in the compiler too, so its row needs nothing. `//` and `%` are for whole numbers alone: at a float type
  the compiler has no code for them.

**`pow` with a literal exponent** is what the frontend makes of it: `x * x` for 2, `sqrt(x)` for 0.5 and `rsqrt(x)`
for -0.5. With any other exponent, 1 and -1 too, it stays the power function and is opaque. `power` is a second name of
it. `fma` rounds once and `a * b + c` twice, so it is opaque.

**What a maximum means at a NaN.** It gives the other operand, and a NaN only where all operands are one. That is what
the card computes, for `maximum` and for `fmax`, and the compiler has to fold a literal the same way. The laws of the
head hold with a NaN among the operands too (`has_laws` in `Core/HashInfinite`). So no row has a condition for it, and
none for a minimum.

### The compact opset of Loop IR

**The values of a loop kernel need 35 of these operations:** 34 with a row, and `bitcast` (`Core/OpsCompact`). The
compiler of today still holds more. `place` in `ops.json` says where each one lives, and `loop` what a loop kernel holds
in its place:

- `itself`: it is in the compact opset. These are the four heads, `less`, `less_equal`, `equal` and `where`, the
  roundings to a whole number, the operations on whole numbers and bits, the functions that a card has code for,
  `copy`, `abs` and the two conversions of a 4-bit float.
- `text`: a loop kernel holds its text over these. A second name is the first one. `x + -1 * y` may still be written
  `x - y`: that is a spelling of the sum.
- `conversion`: a conversion of an 8-bit float is `copy` at a stated type. The core has no types, so here it stands for
  itself.
- `below`: the fast forms and `fma`. They are picked when a loop kernel is compiled for a card.
- `nowhere`: no card has code for it, and no text is right for it.

**Nothing is lost.** An expression is equal by the table to its compact form (`same_compact`), and that form has only
operations that a loop kernel can hold, where the expression has none that is `below` or `nowhere` (`compact_stays`).
So a key cannot tell the two apart. The `needs` of a row still have to hold: a text is written only where they do.

**The set is for values.** An index, a range and a test keep their own words: `+`, `-`, `*`, `//`, `%`, `min`, `max`,
the six comparisons, "and" and "or". They are computed on whole numbers and never read as floats.

**Five stay that have a text:** `minimum`, `floor_divide`, `remainder`, `trunc_divide` and `abs`. For whole numbers the
text of a minimum wraps where the type has no sign and at the lowest number. The next three go through a fraction, and
no whole type holds one. The text of `abs` reads its operand twice, where a card has one instruction. So a key reads
their text, and a kernel keeps the operation.

### At which type an operation is computed

All the cases of the table rest on this, and so do those in `one_or_two.loop`. It is the compiler's rule (`promote` in
`dtype.rs`, `computes` in `types.rs`). It was read there and seen in printed kernels, and is not proved of the
compiler. The type on a line is the type of its value. The operation may be computed at another one, and its result is
then converted. `Core/RoundingTypes` has the rule in Lean for five operations.

- **An operation of floats** is computed at `f16` where all its operands and its value are `f16`, and at `f32`
  everywhere else. So `f32 v = x + y` of two `f16` values is a sum at `f32`. Nothing is computed at `f64` or `bf16`:
  `f64 v = x + y` is the sum at `f32`, made wider.
- **A float with a whole number** is an operation of floats, and one of an `f16` with an `i32` is computed at `f32`.
  So is an operation of whole numbers that has no meaning on them, as `exp(i)` or `i / j`, and one with a literal such
  as `0.5`.
- **A quotient `/` in a value is the float quotient,** also of two whole numbers, and `//` is the whole one. They are
  two operations. In a test, an index and a range, `/` of two whole numbers is the whole quotient, and with a float
  operand the float one. *(decided for the owner, 2026-12-29)*
  A choice between two whole numbers is a whole number, so that holds for `/` on it too. The pair in `kernels.json`: "A
  choice between two whole numbers in an index, rounded down to even or not".
- **An operation of whole numbers alone** is computed at their widest type: `i32` and `u16` give `i32`. Where the
  widest type without a sign is as wide as the widest with one, it has no sign: `i32` and `u32` give `u32`. Where the
  line has a whole type that is wider, it is computed at that type, so `i32 s = i + j` of two bytes does not wrap.
  Only `bitwise_not` stays at the type of its operand.
- **Of truth values** a bitwise operation, a maximum, a minimum and a choice give a truth value. Any other operation
  that has a meaning on whole numbers gives an `i32`, so `c + c` is 2.
- **A literal has no type of its own** and takes that of the operands. Where a line has no type, its value has the
  type it is computed at, but `x * x` and `pow(x, y)` of `f16` values are `f32`.

### A pass that writes one result

**The laws of the table are the laws of the core** (`Core/OpsLaws`). `Same` says when two expressions are equal by the
table alone: an operation is what it is read as, each column is a law, and the core's few laws between two operations
hold. Two expressions are equal so exactly where their expansions are equal in the core (`same_equal`), and exactly
where those are spelled as one tree (`same_iff`). For the core's own terms nothing changes (`same_core`). So a program
decides it: expand, spell, compare.

**The pass** (`Core/OpsPass`) has two steps. The first expands every operation and spells the result, which forgets
how the expression was written. The second writes the spelling back, with the operations that rules prefer:
`-maximum(-a, -b)` is written `minimum(a, b)`, and `a - b * (a // b)` is `a % b`.

- **Two expressions have one result exactly where they are equal by the table** (`pass_iff`). The result has the value
  of what came in (`pass_same`), and a second pass changes nothing (`pass_twice`).
- **That holds for every list of rules, in any order.** A rule only proposes a text. It is taken where it has the
  spelling of what it replaces, and that is checked each time. So no rule has a proof of its own, and a wrong rule can
  cost a shorter text and never a value. In a program the check is that the new text has the hash of the old one.
- **What the rules do decide** is how the result is written. For a sum, a multiple and a remainder they write what the
  compiler writes. `x * x` stays a product: where no type is stated, the compiler makes that text of `f16` values an
  `f32`, and `square(x)` an `f16`.
- **The rules that write `//` and `%` are for whole numbers** (`passAt`). At a float type `floor(a / b)` stays as it
  is. *A limit:* the core divides in fractions, so the pass writes `(a + 1) // 2` as `floor(0.5 * a + 0.5)`. No case
  in the file has that. A program keeps a quotient of whole numbers as one operation.
- **As written it is not a fast program.** It lists an operand each time it is read, and `abs` reads its operand
  twice. A program keeps each spelled value once.

**`==` as a value and `==` as a test.** Here `x == y` is a value inside an expression. A choice on a loaded value
holds its two sides itself ("A choice, written in one form"). So the table does not reach that test, and the second hash
has to take the two sides of `==` in either order by itself.

### Same computation, two results

These pairs compute one number and are not equal by the laws, so they get two results. `Core/OpsPassExamples` has them
all, 11 pairs, and the build fails if one of them becomes one. A program that gives such a pair one result knows a law
that is not proved here.

| Why | For example |
| --- | --- |
| A minus stays out of a quotient | `(-a) / b` and `-(a / b)` |
| A multiple and a term stay out of a maximum | `2 * max(a, b)` and `max(2 * a, 2 * b)`; `max(a, b) + c` and `max(a + c, b + c)` |
| No law says that a value is not below zero | `abs(a * a)` and `a * a`; `abs(abs(a))` and `abs(a)`; `square(abs(a))` and `a * a` |
| No law says that a value is whole | `floor(floor(a))` and `floor(a)`; `a // 2 // 2` and `a // 4` |
| An opaque function has no law | `sin(-a)` and `-sin(a)`; `(a ^ b) ^ c` and `a ^ (b ^ c)`; not of an "and", and an "or" of two nots |

- **Five pairs look like these and are two values.** `floor(a + 1)` and `floor(a) + 1` differ where `a + 1` is rounded
  up to a whole number. `a < b` and `a - b < 0` differ where a tiny difference is rounded to zero, as the card does.
  The other three differ where `a` is a NaN: `max(a, min(a, b))` is then `b` and not `a`, `min(max(a, 0), 1)` is 0 and
  `max(min(a, 1), 0)` is 1, and `relu(a)` is 0 where `a - min(a, 0)` is a NaN.
- **They are a loss and no error.** Two kernels that are one get two names. The first two rows look the most useful as
  laws of the core. But a search of the repository's goldens found no two stored kernels that they would join.
- **An exponent that is computed.** `pow(a, 1 + 1)` is `a * a` only if a program folds the literals ahead of looking
  for the row. Here an operation holds its literal, so this cannot be said.

## How far a rewriting moves a result

Floats do not have the laws exactly. `Core/Rounding` bounds what a rewriting costs. It is a theory beside the others,
and nothing else rests on it.

**The model.** An expression is as before, with one more operation: the rounding at a type. All others are exact. So a
sum rounded once, a sum rounded at each step, and a multiply and an add rounded together differ only in where they
round. A type has three numbers: `unit`, half a unit in the last place of 1, `small`, its smallest normal number, and
its largest. A rounding moves `x` by at most `unit * (|x| + small)`. That is an assumption on a type, and `binary`
proves it for `f32`, `f16` and `bf16`, small numbers included, where a tie goes up. A tie to the even digit is as
near, and has no proof here.

**The rule.** Each expression has a size, its value with every minus made a plus, and a growth, about one unit for
each rounding on the way. Computed and exact differ by at most `(growth - 1) * size` (`computed_near`). Two ways to
compute one value differ by at most both bounds added (`rewriting`).

**What it asks of the inputs** (`Fits`), and each is a hypothesis:

- *No value passes the largest of its type.* The check is `growth * size`, so it can refuse a sum that would have
  cancelled.
- *A divisor is off by at most half of itself.* `1 / ((1 + a) - 1)` at `a = 2 ^ -25` is refused: the computed divisor
  is nought.
- *A function has the error and the slope that are stated for it,* wherever its computed operand may be.
- *Against the result,* that the size is at most `k` times the result (`relative`). It fails where a sum cancels. At
  `f32` `(a + b) - b` with `a = 1` and `b = 2 ^ 25` is 1, and 0 is computed. The bound is 8, and a little.

**Where a typed expression rounds** (`Core/RoundingTypes`). The operands and the declared type decide at which type an
operation is computed: see "At which type an operation is computed". Each operand first goes to that type, the result
is rounded there, and is then converted once to the declared type. So `f64 v = a + b` is the `f32` sum of two rounded
values, and only its last step widens. `read` writes a typed expression with these roundings, and `typed_rewriting`
bounds what separates two of them. In a sum at `f32` of products of `f16` values, a product that is declared `f32` is
exact there, as in a matrix product. With no type declared, as in `(a * b).sum()`, it is rounded at `f16`, and a
tensor core that takes the same sum does not round it.

**The strict theory** (`Core/RoundingStrict`, `Core/RoundingSoftmax`) is about what is done with FAST_MATH off.

- *Every law.* The laws keep the exact value (`equal_value`). So two expressions that they call equal, with roundings
  placed in any way, differ by at most both errors added (`laws_cost`, and `table_cost` for the whole table of
  operations). No law falls outside. What can fail is an assumption on the inputs. Counted in roundings of the two
  sides at `f32`: `(a + b) - b` and `a` are 2 and 0, `x * 0.1 * 10` and `x` are 3 and 0, `a / 4` and `a * 0.25` are 1
  and 1, of the same number.
- *What costs nothing.* A rounding to the nearest number keeps order and sign, so it goes through a maximum, a sign
  and an absolute value. That is asked of a card, and is what IEEE 754 says of one. `a - b < 0` for `a < b` also needs
  small numbers to be kept, and not flushed to nought. Every value is a number here. A card's maximum gives the other
  operand where one is not a number, so `max(a, min(a, b))` as `a`, a clamp in its two orders and `relu(a)` as
  `a - min(a, 0)` hold only where the operands are numbers.
- *A sum grouped another way.* Each side is off by its depth in roundings, times the size of the terms. Where the
  terms are rounded in two ways as well, as the products above, that adds one unit of `f16`.
- *A factor moved out of a sum* (`factor_cost`), a multiple or a divisor that is one number for all terms. It is one
  rounding in each term, or one behind the sum. So each side is off by its depth and one unit, times the size of the
  terms, as in a sum grouped another way. The laws have this only for a literal multiple. The compiler does it, with
  FAST_MATH off too, where a softmax or a variance is then taken in one pass, and for the scale of a stored weight
  that is decoded. Any other sum keeps its factor.
- *A softmax in one pass.* Two states join by scaling each sum with `exp` of how far its maximum is below the new one.
  Written `u` for a unit, `e` for the error of `exp`, `d` for the depth and `n` for the number of scores, the sum of
  the weights is off by about `d * (e + 2 * u) + n * u` of itself, whatever the scores are. A sum of weighted values
  is off by as much of its size.
- *A choice by a computed number has no bound,* a comparison and a floor alike. At `x = 41` the floor of `x / 41` is
  1, and that of `x * (1 / 41)` is 0. A comparison is exact where the two sides differ by more than both errors
  (`decides`), and a floor where no whole number is within the error (`floors`). They do not say when such a rewriting
  is allowed: see "Decisions".

**The relaxed theory** (`Core/RoundingRelaxed`) is about what FAST_MATH adds. Most of it is more roundings of the same
exact value, or larger ones, so the one rule bounds it.

| What FAST_MATH does | Bound, to first order |
| --- | --- |
| Operands of a matrix product at a coarser type (`operands_cost`) | Two units of that type, of the size of the terms, at any length. The sum costs what it did |
| Sums at `f16` in chunks (`chunks_cost`) | One unit of `f16` for each step of one chunk. The number of chunks does not matter |
| A function in a fast form (`forms_cost`) | The errors of both forms added. Each is a hypothesis |
| `x / y` as `x` times a computed `1 / y` (`reciprocal_cost`) | The error of the reciprocal, and one unit |
| A sigmoid from a computed `exp` (`sigmoid_cost`) | Twice the error of `exp`, and three units |
| A result below the smallest normal number is nought (`Precision.flush`) | It is a type with a larger `small`, so every bound here holds for it |

- *On average over the signs of the weights* the error of coarser operands does not grow with the size of the terms
  (`average_cost`). The average is a finite sum over all `2 ^ n` ways to flip them. It says nothing of one row:
  `257 * 1 - 256 * 1` is 1, and with operands at `bf16` it is 2. Sums at `f16` have no such theorem.
- *An error in the scores of a softmax* of at most `t` moves each weight by at most `exp(2 * t) - 1` of itself
  (`weight_moved`).

| What the table of rewritings says | Rows |
| --- | --- |
| Costs nothing, and is not done today | A multiple and a sum go through a maximum, `max(a, min(a, b))` is `a`, `a - min(a, 0)` is `relu(a)`, `a - b < 0` is `a < b` |
| Costs 3 or 4 units of `f32`, and is not done today | `a * (1 / b)` is `a / b`, `a * (b + c)` is `a * b + a * c`, `x * sigmoid(x)` is `silu(x)` |
| Is done today with no bound | `rsqrt`, a variance in one pass, the `FP8` instruction, and a rewriting under a floor or a comparison |

## Two loops that are one reduction

A *secretly associative operation* is a reduction that looks sequential and is not. In a softmax the second loop sums
`exp(s - m)`, and `m` is the maximum that the first loop finds. So the second loop seems to have to wait. But parts of
the two can be computed together, each with the maximum of its own part, and two parts can be joined: scale each sum
by `exp` of how far its maximum is below the new one. So one pass over a richer state does the work of two loops, in
any grouping. `Core/Twist` is an add-on for this. A person may write the recipe, or it may be derived from a law of the
summand. What a law is, what it gives, and where that stops is told in
[`SECRETLY_ASSOCIATIVE.md`](SECRETLY_ASSOCIATIVE.md), and only there. What is derived is a recipe in the same sense.

**The recipe** is the twist recipe of the [glossary](../GLOSSARY.md). It has four parts and one equation.

| Part | In words | For a softmax |
| --- | --- | --- |
| `lift` | One item in the plain state | `(s, exp(s) * v)` |
| `plain` | The plain combine: a maximum or a sum in each place | `(max, +)` |
| `twist` | From a plain state to the one that the kernel keeps | `(m, O)` to `(m, exp(-m) * O)` |
| `combine` | The combine that the kernel runs | scale both sums to the new maximum, and add |
| `agrees` | The equation: `combine` does on twisted states what `plain` does on plain ones | `exp(a + b) = exp(a) * exp(b)` |

From the equation follows the one theorem: a fold with `combine`, grouped in any way, is the twist of the plain fold
(`one_pass`). The kernel never computes a plain state. For a softmax that is where it would overflow.

*How a recipe is found.* Carry the plain combine over a bijection. That gives a combine on the other side, it is
associative, and there is only one (`carried`, which is Mathlib's transport). A person then writes it so that it is
stable, and the equation is what is left to check. So the bijection is no part of a recipe.

*Which operations have one.* The third homomorphism theorem is the test. Say a result can be computed from the left end
and from the right end, each one item at a time. Then two results of two parts can be joined, so some associative
combine exists. It does not say which one. It is a method for a person who looks for a new recipe, and it is not proved
here.

**The two instances.** Both are for every list of items, in any order and grouping, with any number of empty parts.

- *A softmax and attention* (`softmax_right`, `attention_right`). They are one recipe, whose value is a vector: the
  value 1 gives the sum of the weights, and `(1, v)` gives attention. It is derived from the law of `exp`, and its
  combine is the one that the compiler runs (`softmax_combine`). Attention is stated as the kernel is written, with the
  quotient inside of the sum, and one pass gives it with one quotient behind the loop. The two laws of `exp` that it
  uses are a hypothesis (`Exponential`), and Mathlib's `exp` has them. No table and no pass has these laws, so they join
  no two kernels: for the question which kernel it is, `exp` stays opaque.
- *A variance* (`variance_right`), after Welford. The state is the sum, the count, the mean, and the sum of the squared
  distances from the mean. The divisor in the kernel has to be the number of items folded.

*The start.* The kernel's maximum starts from a very low number and not from minus infinity. Here the start is an item
like any other, with the value 0. So nothing is asked of the scores, and no infinity is needed. `attention` is the same
with no start: the maximum is then that of the items alone.

**The matcher.** A pattern is a summand with holes. The score, the maximum and the sum of the weights are known before
matching, and so is the number of items. A summand matches where its pass is the pass of the filled pattern. So order,
grouping, signs and names for one thing (`square(x)` and `x * x`) make no difference, and no second normal form is
needed. The value beside a weight is found by taking the weight out of the product.

- *A match is right* (`find_right`), and the kernel then has the values of the one pass (`softmax_found`,
  `attention_found`, `variance_found`).
- *It finds every match* that the laws of the table give, and the value is the only one (`find_all`, `find_text`).
- *The weight may be found by its key* (`find_key`, `Core/TwistKey`): a factor with the key of the filled pattern is the
  weight, so what is left of the product is the value. The product has to be read flat, with signs and constants in
  front, or the weight in `(-w * v) * u` is not seen. One copy of the weight is taken out, and not each. The maximum and
  the sum of the weights stay loads of their cells. The value may read neither, and that holds inside its own loops and
  selects as well. A score with a loop in it may give the weight another key, as when that loop is cut in two. Such a
  weight is missed. A wrong one is found only where the hash joins two terms: a chance.
- *A load is compared with its cell* (`one_cell`). `exp(x[j, k] - m)` is no softmax where `m` is the maximum of row `i`
  of `x`. A matcher that compares the loads and not their rows gives a wrong kernel there.
- *The value waits for nothing.* A value that reads the maximum or the sum of the weights is refused, as in
  `exp(s - m) * (s - m)`: one pass does not have them yet.
- *A constant factor is taken out of the sum first* (`outside`). `exp(s - m) * v / d` matches only then. Both recipes
  use this one statement. The compiler tries the step ahead of a match and keeps it only where a recipe then matches:
  any other sum keeps its factor. It is no law of the table, since it moves roundings.

Numbers are exact in all of this. What a step of it costs on floats is told in "How far a rewriting moves a result".

## An integer read from loops

This section and the next four stand apart from the kernels. The table at the top has the theorems. Here is what each
file speaks of.

- **One loop, with no size** (`Formula`). An expression has a number, the loop variable, sums, differences, multiples
  by a number, quotients and remainders by a positive number, a least and a greatest, and `test ? a : b`. From some
  threshold on it is a straight line on each residue class of some period: `x / 2` has period 2 and threshold 0,
  `max(x - 3, 0)` period 1 and threshold 3. So finitely many values decide whether two are equal, and whether a test
  always holds. The form is the least period, the least threshold, and the values below that threshold plus two
  periods. An index of the opset that reads one loop is such an expression (`index_is_formula`).
- **One loop, on its range** (`Range`). On a short range two forms can be one function: `min(x, 5)` and `x` agree on
  `0..6`. The form with no size is the one on the range as soon as the range is long enough (`range_settles`).
- **Several loops** (`Several`). A comparison is *mixed* when it reads two loops or more. An expression without a
  mixed one is fixed by its values on a grid: in every loop the points below the threshold plus two periods.
- **A flat index and its parts** (`Flat`). `40 * i + 4 * j + k` multiplies each part by the product of the ranges
  after it. The parts *fit* when each but the first is at least 0 and below its range. Then the sum says every part,
  and a quotient or a remainder by the weight of a part is a flat sum again: `(40 * i + 4 * j + k) / 4 % 10` is `j`.
- **Comparisons of two loops and a number** (`Difference`). A constraint is `x a - x b <= c`, and variable 0 stands
  for nought. The closure of a system is the tightest bound on every pair, found by the shortest path algorithm of
  Floyd and Warshall. It is a normal form of the set of solutions, and it decides whether a test holds everywhere,
  nowhere or somewhere. So `for i in 0..8: for j in 0..i + 1` is `for j in 0..8: for i in j..8`.

## Sets of trips and cells

**A box** (`Core/Box`) is the points `d + a₁ * v₁ + … + aᵣ * vᵣ` with every `aᵢ` in `0..nᵢ`, where the edges `vᵢ` are
tuples of integers and every extent `nᵢ` is 2 or more. `readBox` finds it, in directions nobody gives it. The least
cell is the corner. The least other cell is one step along the first direction, and the cells with no cell one step
before them are the box of the other sides (`readBox_finds`). The points fix all of it (`box_one`). So a search that
returns an exact box has returned the only one, and nothing about the search needs a proof.

**The writer's trip that a reader loads** (`Core/Ties`). Where the writer stores no cell twice, a reader loads only
stored cells exactly when one function gives the writer's trip for the reader's (`tie`).

**Sibling loops that are one loop** (`Core/Siblings`). `for i in 0..4: O[i] = X[i]` beside
`for i in 4..8: O[i] = X[i]` is one loop written in parts, and two triangles can be a square. Each part is a finite
set of trips. Guess one shape for all of them together, and check it.

- **The check** is three questions: does a part reach outside the shape, do two parts share a trip, and is some trip
  of the shape in no part? Where the sizes are known, a count answers one of the last two (`two_of_three`). All three
  are needed: `{0, 1}`, `{1, 2}` and `{4}` have as many points as `0..5`.
- **One guess is enough** where the reader finds every shape of its kind: the parts are such a shape exactly when they
  make up the guess (`judged`).
- **The guess** is a box in any direction, or a nest whose ranges read the loops around them (`Core/Nest`,
  `nest_finds`). A set of trips with no gap in a row is fixed by its outer trips and the two ends of each row
  (`rows_fix`, `inside_rows`). So a nest is read one loop at a time from the inside out. Guards, empty ranges and any
  depth are ways to write a set of trips, and the reader never sees them.

Any number of parts is asked at once, since joining two at a time is not the same: five boxes laid as a pinwheel are 3
by 3, and no two of them are a box. *What such an answer does not say* is that the join is allowed. Whether something
loads one of the cells between the stores is for the rule to check.

## Repeated work

A value is repeated work when two different trips pass the same arguments to it (`WorkRepeats`): the map from a trip
to its arguments is not one-to-one. An argument is any integer function of a trip.

- **Only the partition counts** (`Core/Partition`). All that the arguments say of a trip is which trips they do not
  tell apart. Two families of arguments make one partition exactly when each is computed from the other
  (`same_partition`). So an argument may be replaced by others that say as much (`injOn_of_partition`): a flat index
  by its parts (`flat_injOn`), a quotient with its remainder by the number they say (`quotient_injective`), a chain of
  digits by its number (`digits_injective`).
- **Take it apart.** Loops that no argument reads together are asked one by one (`injOn_pi`, and `work_by_coordinates`
  for the trips of a box). For one loop the list of values decides (`coordinate_by_values`).
- **What is left** is whether there is a pair of different trips with equal arguments. For whole-number sums the
  decision procedure answers it.

## Sharing loops

**What a legal order is** (`legal_exactly`). Any order of the loops in each nest, and any places of the nests with
every load behind its store. The order of two nests is no part of the meaning, so this is the only duty. A cell on a
cycle, or one that leads to a cycle, is read in the written order. So a load that finds it stored stays behind the
store, and a load of what came in stays ahead of it. The second is given as a load with the two nests exchanged,
without the trip of the storing statement itself.

**The level rule says which nests share a loop** (`ShareLevels`). Nests with the same loop share it when they are on
one level. A load never lowers the level, a load that forbids sharing raises it, and each nest has the least level its
loads allow. A load between two nests with different loops forbids sharing too.

- **It finds a way wherever there is one** with each nest whole (`levels_by_depth`). Each load is behind its store
  (`levels_legal`).
- **Inner loops.** The rule goes from the outermost loop inwards. At each depth it reads only the nests that already
  share the loops outside, and only the loads in one trip of those loops.
- **Order in one trip.** The levels of the next depth are the order of the statements in a body. A load of an earlier
  trip asks for none, so a state and the values its step waits on can stand in one loop. Statements on one level do
  not read each other in one trip, and may stand either way.

**How few loops a tree can have** is a question for the writer alone, and nothing here answers it. The level rule can
miss one: `T` is a total over 8, `B` over 16 loads it, and `C` over 16 loads nothing. By the rule `C` stands first and
alone, in three loops. Behind `T` it shares the loop of `B`, in two. No fast way to the fewest is known, since the
vertex cover problem of a graph can be written as such nests. That is argued.

**The operands of a sum, a product or a maximum are a collection with counts.** So `v` is at one place in `v * v` and
is no repeated work there. A body should write the power, since `v` written twice is computed twice. In a term only
the quotient keeps its order. In a kernel a choice does too, with the two sides of its test and its two arms.

## The same form under other names

A *renaming* is a permutation of the buffers, inputs, outputs and those of the form alike. A key of a form is right
when two forms have one key exactly when one is the other renamed.

- **The key** is the least writing of the form over all renamings (`LeastWriting`, `key_right`). A set is written with
  its members in the order of their own writings.
- **Refining** labels each buffer by how it is used, again and again. A label follows its buffer under every renaming,
  so only the renamings in the order of the labels have to be tried (`labels_right`). Where all labels differ there is
  one.
- **Its limit.** Labels alone are no key. `X1*X2 + X2*X3 + X3*X4 + X4*X5 + X5*X6 + X6*X1` is a hexagon, and
  `X1*X2 + X2*X3 + X3*X1 + X4*X5 + X5*X6 + X6*X4` is two triangles. Every input has the same label in both, and no
  renaming takes one to the other.

A step ahead of the key that reads a name, such as the least coordinate of an axis, can give two forms to one kernel.
So the buffers are numbered first, once for the whole kernel: see "Ties under the labels".

## Decisions

What was decided where more than one answer would be consistent. Each entry has a mark that says whose it is.

- *(the owner)*: decided by the owner, whose words are quoted where they were said in words.
- *(picked for the owner)*: picked under "Pick simplest decisions that lead to the most of the cleanup", or under
  "Pick your decision, anything else to decide?".
- *(decided for the owner)*: decided under the owner's word "Make simple decisions for me", on 2026-12-28.

The owner may undo any of the last two kinds.

**The design.**

- **No particular body is asked for.** *(the owner)* "Stop requiring one body, remove all rules. Update the theory."
  The table settles which kernels are the same, and it needs no rule for that. Every rule was in the writer, which had
  to pick one of several bodies with one table. Such a pick has nothing to be checked against. So two spellings of one
  kernel may be written as two bodies.
  - *What the writer owes.* Its body computes the table of the kernel, and that is always checked. It is a function of
    its input, with no random choice. Every load stands behind the store of its cell. Its steps are steps that it may
    take, each proved right.
  - *Whose the steps are.* Which it takes, and in what order, is the compiler's own, fixed and with no knob. It is
    judged by what the kernels cost, and is no part of the theory *(decided for the owner)*.
  - *Loops are brought to one form ahead of the key.* Two spellings that those steps bring to one range meet, and two
    that they do not are a lost match and never a wrong one *(decided for the owner)*.
- **The key decides, and a body is checked.** *(the owner, 2026-12-28)* "Let's drop the walk altogether then: from
  proofs and from the code. It is not particularly useful. Let's focus on the key." The reason: "We should find as many
  matches as possible and walk rejects a lot of them".
  - *The fingerprint is the identity.* "As the identity: Work out schedules and cost so that the fingerprint can
    replace the hash of the form." Its cost comes down by free trips, and not by smaller numbers: see "With smaller
    sizes".
  - *Which key decides.* The one with every trip free, where all labels of a kernel differ (`free_kernel`). Where two
    buffers share a label a key only proposes, and the search over their orders goes on.
  - *Nothing stands behind it.* So a reader hands the key all that a kernel says, or refuses the kernel: see "What a
    reader must hand the key".
  - *Two keys are "not told"* *(decided for the owner)*. The two may be one kernel in two spellings. They stay two until
    a step ahead of the key brings them together.
  - *The key is that of the kernel as read,* ahead of naming *(decided for the owner)*. That is every stored cell, with
    the value of each cell that it loads, and never a written body.
  - *What names a kernel.* "Key with an exact hash of the stored body." And later: "the key is the body's exact hash,
    fingerprint only for lookup". A kernel that is the same as a stored one gets the key of the stored one.
  - *A written body is always checked, on a sample of its cells.* "Yes, always check. The writer may guess; a body
    whose fingerprint differs is refused". The kernel is then compiled as it came. How much a check runs was asked
    later: "a sampled check". So every compile checks a sample of the cells, and the suite and the nightly run check
    every cell where a run finishes. The reason is a count: 900 of 1,642 real kernels do not finish a run of every
    trip. The cost: a mistake at a cell outside the sample passes the compile.
- **A refusal follows from what is computed, never from how it is written** *(decided for the owner)*. Two spellings
  of one kernel are then refused together or not at all. One breach is known: a loop over a large size for which the
  steps on loops found no structure. A second spelling can pass where the first is refused.

**What a key reads.**

- **A loop of a sum, a product or a maximum is a value.** *(the owner)* "Yes, keep the loop. A loop the body has is
  never merged into the sum that reads it; it is named when used twice". Asked of a maximum over a loop in a longer
  maximum and a product over a loop in a longer product: "Yes, all three". So the values of a kernel are those of the
  body as written, and not those of the flat table. The cost: two spellings with one table can be read as two things,
  and then they do not meet. "The values of a kernel" has the pairs.
  - *Not taken:* to find such a value in the table, as the operands of a sum that share a multiple and a kind. It
    would also name windows as short as `C[i] + C[i + 1]`, and it does not help a value less its mean.
- **A loop is read once, with its trip free** *(decided for the owner, 2026-12-29)*. No trip is left out and none is
  counted.
- **Each summand is folded by itself** *(decided for the owner)*. Then two loads in one loop and in two have one key.
- **A named size is free, as a trip is** *(decided for the owner, 2026-12-29)*. A key computes with the number of a
  size, and settles nothing by it. A test, a clamp or a quotient on a size goes in as a symbol of its operands, unless
  it comes out one way at every size. With nothing behind the key, one key would else be a wrong match: see "Every named
  size is free".
- **A test on a loaded value is a value,** in a second hash that takes no side: see "A choice on a loaded value".
- **Names and windows.** *(the owner)* "size names out": the name of a size is no part of a kernel. "Windows inside":
  a loop over a window that a split over workgroups leaves is in the theory, as a plain range with a mark that goes
  into the hash as written.
- **A loaded whole number is computed with, and not hashed.** *(the owner)* The owner agreed: "Yes, send it". See "A
  loaded whole number in a run".
- **Outputs are renamed by role too** *(picked for the owner)*. An identity reads the name of no buffer. So
  `P = exp(A), Q = sin(B)` and `Q = exp(A), P = sin(B)` are one kernel. The cost: the caller has to pass the outputs
  by role, as it does the inputs.

**What a kernel means.**

- **A named size is at least 1.** *(the owner)* "Named sizes can't be 0, keep it." So two kernels with a named size
  are one computation when they agree at every size from 1 on.
- **Each cell is stored at most once.** *(the owner)* "Yes, let's introduce such a requirement, and work out outliers
  separately. Probably outside the theory." And the index of each store is a sum, or a clamp of sums, of its loops.
  That is checked for each kernel, and is not a belief.
  - *Outside the theory:* a store at a loaded index, a store that a loop repeats at one cell, and two stores that may
    fill one cell. There the order of execution is the meaning. Such a store is carried through as it is written.
    About 3 in 100 kernels of the golden files have one, nearly all of them the write of a cache at a position given
    at run time.
  - *A kernel need not fill its outputs.* The three main statements ask for that, which made them shorter, and the
    readers do not need it.
- **A stored cell is read as its value.** *(the owner)* "By value." A load of a cell that the kernel stores stands for
  the term of that cell, wherever the store stands. The cost: a running sum is a sum of its own for each cell, unless
  its steps are rolled into a state.
  - *A key refuses a kernel that loads a cell ahead of another statement that stores it* *(decided for the owner,
    2026-12-29)*. There the stored value and the written order can say two things. `O = P; P = A` gives `O` the old `P`
    when it is run, and `P = A; O = P` gives it `A`. An update in place, as `P = P + A`, is no such case. It costs no
    match today, since no loop body of the golden files loads a buffer that it stores.
  - *A reader may refuse every kernel that loads a cell it stores* *(decided for the owner, 2026-12-29)*. That loses a
    match and joins nothing.
- **A cell that depends on itself, or leads to one that does,** is read by its place in the written order. *(the
  owner)* "Mb we can force the group split when we encounter such situations", and then: "I don't mean to force the
  split. I mean just use this trick for hash computation and comparison." So no compiled kernel is cut for it. "Seems
  that we need to do some cycle analysis right?" And of a text hash for such kernels or the wide rule: "Build the wide
  rule now". See "A kernel that loads a buffer it stores".
- **A choice is what its tests say.** *(the owner)* "Yes, tokens rule". A token is a test on a loaded value, and a row
  says how every token comes out. What is the same is what each row says. A test that is read as two tokens, or an
  impossible row that is left in, can still cost a match.
- **The tests of one value have no limit of their own** *(decided for the owner)*. Where a value can not be split, the
  work doubles with each test. A count of tests would be one more rule.

**Numbers and types.**

- **Numbers are exact, and a type is a rounding.** *(the owner)* "Yes, this model makes sense to me." A conversion
  brings an exact number into a type, and does nothing where the type has it. In one place the confirmed words had to
  be changed: inside a type a sum of literals is not rounded. See "With types".
- **A product at a type is rounded once.** *(the owner)* "Yes, like a sum. A product at any type is one collection in
  any order, rounded once".
- **A spelled infinity is settled in each run,** *(the owner)* by an exact number beside each hash. "Yes, send it to
  the Lean session". It asks that a loaded value is finite.
- **A maximum over a loop starts from the lowest finite number of its type.** *(the owner)* "Should we use float max
  instead of +1e30? Just for clarity.", and "we can take inf and say that float32(inf) = float32_max; float16(inf) =
  float16_max". It was put back to the owner as a rule for the start alone, with a conversion that keeps an infinity,
  and the answer was "Yes, send it that way". This reverses "Keep -1e30", and every kernel with a maximum over a loop
  gets a new identity. The proofs still have `-1e30`, until a step of its own.
- **An error is measured against the size of the terms, and not of the result** *(decided for the owner)*. The size is
  the value with every minus made a plus. That bound holds for `(a + b) - b` written as `a`, and it composes. A bound
  against the result asks how much a sum cancels, which is an assumption on the inputs.
- **Rewriting under a floor or a comparison stays, with no bound.** *(the owner, 2026-12-28)* "Keep rewriting under
  floor, it's fine as is". The compiler does it with FAST_MATH on and off, and neither theory takes it in. In the
  goldens it occurs only where a mixture of experts ranks its experts, in 7 of 34 files. Measured there, 8 of 256
  experts against the exact scores: sums at `f32` change the choice in none of 300 rows, and sums at `f16` in chunks
  of 64 in 4 of 300.

**Operations.**

- **Expressions have a normal form over a table of operations. Loops, names and rolls have none.** *(the owner)* "Do
  it on a best effort basis. The core theory should be proven, but uses the reduced opset. The add-on theory extends
  the opset, adds mathematical relationships between operations, proves that these mathematical relationships are
  enough to express all that the opset can express, proves that a normalization pass ensures that no same computation
  leads to two different normal form. When we hit a wall, just document it." For expressions the laws say when two are
  one, so a normal form can be held against them. For loops, names and rolls nothing does.
- **`exp` stays opaque.** *(the owner)* "Keep exp opaque; add "read as" rules for ops to make more kernels equal".
  There is no law for `exp`, nor for `log` against it. By such a law `exp(x - max) / sum(exp(x - max))` and
  `exp(x) / sum(exp(x))` would be one, and floats keep them apart.
- **A minimum is a maximum through a minus.** *(the owner)* "Yes". So `min(x, y)` and `-max(-x, -y)` are one value,
  and either may be written.
- **`fmax` is `maximum` and `fmin` is `minimum`, as the card computes them.** *(the owner)* "Make fmax and fmin second
  names of maximum and minimum", and asked again beside an earlier "Keep them apart": "Make them one". The code
  generator emits one instruction for both. Where one operand is a NaN that instruction gives the other one, and a NaN
  only where both are. On whether the compiler's own value of a `maximum` has to do the same: "Follow the card". *No
  proof checks that:* what the compiler folds for `maximum` and for `fmax` has to agree with each other and with the
  card at a NaN.

### No longer in force: they chose one body

"No particular body is asked for" replaces all of these. Each picked one of several bodies with one table. A step that
one of them names may still be taken, where it is right.

*On loops and nests:* digits come first; the form shares loops, and a scheduler only splits them; loops are shared by
levels, each nest as early as its loads allow; the loops of a reduction join the order of the axes; the loop tree has
the fewest loops; of trees with as many loops, tied loops first and then the least order; the tree is always the exact
pick, whatever the search costs; the writer does not stop at the sharing that is forced; where the nests over the axes
leave one tree, that tree is forced; no loop is cut to fit another nest. *On chains:* every chain of copies is one
recurrence, whether or not anything moves; a chain is rolled from the smallest seed first, then with the most copies,
then with the shortest step; a sum that is multiplied at each step is written as a state; a state is cut at its seed.
*On names and texts:* a set is written in the order of its fingerprints; a value with two uses gets a name, but no
part that two sums share; the first operand of a named sum has the multiple 1; a factor that is taken twice gets no
name for that; an operation that every branch of a choice has is written once, outside; no test on a size stands in a
form; of a minimum and a maximum, the one with the fewest minus signs.

### No longer in force: a walk

Until 2026-12-28 the rule was "a fingerprint proposes, a walk decides". A walk went through two kernels side by side,
matched their buffers and compared the rest as text, and a stored kernel was found by its fingerprint and then by such
a walk. **Now the key decides.** Where two buffers share a label it only proposes, and the search over their orders
goes on.

- *Why it went:* it knew one law, so it said no to pairs that the key had found. What it was needed for is proved of the
  key: one key is one value (`free_key`), and one kernel where all labels differ (`free_kernel`).
- *What it had shown:* a yes was right for all that it was handed, and still it was wrong three times as built. Each
  time the reader had left something out. That is kept as "What a reader must hand the key", with the pairs.
- *What went with it:* the budget of its steps, the log of refused pairs, and the one law it knew.

### No longer in force: kept trips

Until 2026-12-29 a key kept a few trips of each loop. **Now a loop is read once, with its trip free,** after the steps
that bring loops to one form ("Every trip is free"). The proofs of the old rule are gone from here.

| What went | What it was | What replaced it |
| --- | --- | --- |
| Kept trips | *(the owner)* "First and last two trips", and more where the loads or a number in the trip asked for it | `free_key`: every trip is free, so no load is counted and no loop is refused for its steps |
| Stretches | The trips were kept for each longest run of trips on which the tests of the loop answer one way | A test on a trip is a symbol in the key. The clean form of one run for each answer is `outcomes_decide` |
| Halving | It found where a long loop turns from one answer to the next, at few trips | Nothing: no cut is looked for |

- *Why it went.* That no two kernels had one key was argued, and no theorem said it. The number of loads to count for a
  loop inside another was broken by a new pair each time it was mended. A key that nothing stands behind can not rest
  on that.
- *What it costs.* Seven pairs of `stretches.json` are one kernel and got two keys then: a loop is turned in six, and
  cut at its test in one. A rule for a turned loop has won back five. On 1,632 stored kernels, against their
  written-out form, stretches and both directions on top of the free trip found 11 matches fewer, since they refused
  20 more kernels.
- *What is left of it.* The pairs of [`stretches.json`](stretches.json). Most were made to break the old rule, and a key
  has to tell them.

*Before that, smaller numbers.* *(the owner)* "I believe we only need to replace number in loop ranges, other numbers
can stay", and "we just need to ensure that the loop nest structure matches, and we should do that by loop fusion". No
replacement of its numbers is safe for every kernel: see "With smaller sizes".

### No longer in force: cells at the corners

Until 2026-12-29 a sample of a store was to be taken at the corners of its set of cells, and with it a few trips of each
sum. **Now both bodies run on one list of cells,** each cell with all of its trips ("The check"). The proofs are gone.

- *What it was.* *(the owner)* "I feel that loop ordering is the weak spot. Is there some geometric or graph invariant
  can we use?", and then: "Isn't there some geometric order to walk the polyhedron faces? Like clockwise in 2D?" A set
  of cells has no such order, but it has corners. So two kernels that never meet could take the same cells of what they
  store, with no order of the loops.
- *Why it went.* A key asks for no cell, since the coordinates of a store are free in it. A check has both bodies, so it
  needs no rule that finds the same cells twice. Corners also miss all that differs in the middle of a store.
- *What it costs.* A run of a few cells and trips can no longer stand for a kernel by itself.

### No longer in force: a list of sizes

Until 2026-12-29 a run picked a number for every named size, and a key was the list of 16 such runs. *(the owner)* "Yes,
send it", for each of the numbers. **Now a size is free** ("Every named size is free").

- *Why it went.* Two kernels that differ only at a size that is not on the list had one key, and with nothing behind the
  key that is a wrong match. No list closes that (`fixed_misses`). On the known pairs the list gives one key to 21 pairs
  of two kernels, and the free sizes to none.
- *What it costs.* A symbol tells by how it is written, so `N // 32 // 2` and `N // 64` get two keys.
- *What is left of it.* The list is a test of a program: see "The list of sizes, a test".

### Ruled out

Rules that were tried and refuted, each with the kernel that did it. Do not propose them again without an answer to
it.

*For a body or its loops:*

- *A multiple is read as that many operands.* It turns `5 * X[0]`, beside a sum of five loads, into five additions.
- *The nest with more cells takes in the other.* With a named size, which of `0..N` and `0..8` has more changes with
  `N`.
- *Nests share a part of a loop.* `0..3` and `1..3` stay two.
- *A relation between two nests says which share,* such as a buffer that both read. With `a` alike `b`, `b` alike `c`
  and not `a` alike `c`, there are two results.
- *A rule that joins cells and does not look at the order of the coordinates.* Of `(0, 0)`, `(1, 0)` and `(0, 1)` it
  joins the first two exactly when it joins the first and the last, so it can not choose.
- *A nest is read by the Hermite normal form.* The cells 0, 2, 3 and 5 are a box with the sides 2 and 3. The form
  gives the one direction 1, in which they have gaps.
- *The tests of a value are settled one at a time, each joined at once.* `u ? (t ? a + b : a * b) : a + c` then stays
  as it stands. By all rows `a` goes out of the choice on `u`.

*For a key that keeps some trips:*

- *Of every loop of a sum the first two and the last two trips are enough.* Over 80 trips `X[a % 7]` and `X[a % 11]`
  load the same at the trips 0, 1, 78 and 79. So do a loop of `X[a]` and the same loop with `Y[a]` for `18 <= a < 72`.
- *A number of kept trips, chosen by counting the loads.* A product does not say which operand comes first. So over 12
  trips the sum of `X[a] * X[111 - a]` and the sum of `X[10 * a] * X[111 - 10 * a]` are alike at the trips 0, 1, 10
  and 11. A loop inside made each count wrong that was tried. With two loads of each of four buffers, in a loop of 8
  trips inside, two kernels are alike at the trips 0, 1, 7 and 8 of 9. With five buffers they are alike at five trips,
  and so on. The pairs are in `stretches.json`.

*For the key:*

- *Only the cells on a cycle are read in the written order.* In `E = A; A = C + X; C = 2 * A` the cell `E` is then the
  old `A`. With the value of `A` passed on to `C` it is the new one. So one computation has two tables.
- *A test on floats is answered from drawn floats.* It joins `x * (y + z) < c` and `x * y + x * z < c`, which round in
  two ways.
- *The arms not taken go into the key as a set, beside the values.* With `p` and `q` two tests that hold in every run,
  the cells `p ? a : b`, `q ? c : d` and `a * b` get the key of `p ? a : d`, `q ? c : b` and `a * b`. The set does not
  say which choice an arm is of.
- *The second hash is taken with drawn whole numbers.* Then `max(x, -100000) < -200000 ? a : b` has the key of
  `x < -200000 ? a : b`, where no draw is that small: the two sides of the test are one number in every run. And a
  mask that is drawn takes a side, so `m ? a : b` has the key of `a` where `m` is drawn as 1.
- *The labels of a key come from the text around each load, or from a derivative of the fingerprint.* By the text
  `X + 2 * X` and `3 * X` get two labels. A maximum has no derivative: the first operand counts a quarter in
  `max(max(x, x), x)` and a half in `max(x, max(x, x))`.

## The data files

Eight files are for a program to be held to. Lean writes each, and the build fails where one differs (`Core/DataFiles`,
which says how to write one again). So a file is never changed by hand. Nothing here reads the compiler: a test of the
compiler has to replay the file. **Where a program answers otherwise, the fault is in the program.** The texts are in
the grammar of the compiler.

| File | It holds | Replay it so |
| --- | --- | --- |
| [`ops.json`](ops.json) | `ops`: what each operation is read as, and its columns; `literal` marks a row for a literal last operand, `place` and `loop` say what a loop kernel holds. `outside`: `bitcast`. `rules`: the rules of the pass. Then the groups below | See "Replaying the table of operations" |
| [`choices.json`](choices.json) | Pairs with a choice on a loaded value. A kernel is the list of what its cells store, with the type of each load | `two_kernels`: two keys, whatever the names are. Write the maximum of a drawn number as a loop too. `one_key`: one key, with no step ahead. `one_when_written`: one key, after the step that writes choices. `one_and_told_apart`: one kernel that the second hash splits; one key there is no fault |
| [`stretches.json`](stretches.json) | 57 pairs that try how a key reads a loop | With every trip free, as for a kernel too large to run whole. A run of every trip does not test that. The program has to fold each summand by itself first. `two_keys` (28). `two_keys_or_refused` (18): a key may refuse one of the two. `one_key` (8): the second and the third ask for one fold for each summand, and the last five for a rule that turns a loop. `one_kernel_two_keys` (3): one kernel, and a key may give two. That is a lost match and never a wrong one |
| [`sizes.json`](sizes.json) | The 16 runs, with numbers for six sizes each | A test, and no part of a key: two kernels with one key have to agree in all 16 runs |
| [`one_or_two.loop`](one_or_two.loop) | 65 pairs: those of "The method, for a program", "With types" and "Ruled out", and four for "Every trip is free", the last two of them for the labels of buffers | `# same`: one key. `# apart`: two keys or a refusal, also where no run of the list of sizes tells the two apart. `# same or two keys` (8): one kernel, and a key may give two or refuse it. Three spell a quotient or a clamp of sizes in two ways, one a quotient of a loaded number, three have a conversion that is exact, and one loads a cell ahead of its store |
| [`rewritings.json`](rewritings.json) | What each rewriting costs as floats | See "The columns of the table of rewritings" |
| [`kernels.json`](kernels.json) | 81 pairs of kernels, and for one kernel all right matchings of the buffers | Take the key of each kernel, with no name of a buffer in it, and with every trip free too. `two_keys` (56): one key is a fault, and a refusal is none. `one_key` (19): one key is asked. `one_kernel_two_keys` (6): one kernel, and a key may give two or refuse it, which is a lost match. One key has to give one of the matchings in the file |
| [`values.json`](values.json) | 42 pairs of functions with their operands, some under a sum or a maximum over a loop | Take the key of each value, with every buffer and the free coordinates `i` and `j` under their own names. `two_keys` (22): one key is a fault. `one_key` (18): one key is asked. `one_value_two_keys` (2): either |

**What the files do not say.**

- *`stretches.json`.* Lean computes what a pair is from every trip (`Core/StretchesJson`). The build reads each text
  back, and fails where that is not the kernel Lean computed from (`Core/StretchesRead`). No other file is read back.
  Beside that Lean computes a key that may turn a loop, for the pairs that it can read ("The loop of a sum, inside the
  key").
- *`kernels.json`.* What a pair is comes from the tables (`Core/KernelsJson`). Each way to match the buffers is tried.
  It is right where the two tables are then one, or for a pair with a choice where all of 12 runs give one value.
  Beside that Lean takes the key with every trip free (`keyOf` in `Core/FreeKey`), or the second hash for a choice. It
  joins no two kernels, gives no wrong matching, and refuses four pairs of `two_keys`: a stored buffer that is loaded
  at another place, or that has two stores. The four it loses, all in `one_kernel_two_keys`, have a loop turned, cut
  into digits or written out, and two tests in the other order. The other two of that group load a buffer that they
  store, so a reader may refuse them. The key here finds both. One pair of `two_keys` is one kernel by the rule that a
  load reads the stored value. It loads a cell ahead of its store, so it is to be refused, and one key is a fault
  there. 25 pairs have a text that is written by hand, beside the model that Lean answers. The model of a fold that is
  read while it runs folds again at each trip. That of a recurrence has each step and each call written out, each at
  the cell that the text asks for, also past the range of the subroutine. For a store at a loaded place it has one
  list of numbers for the loaded index: kernels that differ there are two. That such a text says what its model
  computes is read, and not checked in Lean. The kernels here cannot say types, declared sizes, named sizes, the mark
  of a window, or a name that is used twice.
- *`values.json`.* Lean puts the operands in, writes every trip out and compares the spellings at all 16 trips of `i`
  and `j` (`Core/ValuesJson`). The key with every trip free is taken beside that, and joins no two values. The terms
  have one type, and no range, no recipe and no observer.
- *`one_or_two.loop`.* Each pair says who answers it. Lean computes 40 from the kernels that are printed, and 13 for a
  model that stands beside the text. A pair that is `apart` stays two under every renaming of its buffers and of its
  sizes: the build tries each, but for the pairs with types, where a renaming only turns a sum or a product round or
  the theorem has every order. It proves 6. For 6 it has `kept_apart` or `narrow_apart`, on a pair of the same shape.
  The loops of these pairs are short, and a program that runs them whole tests nothing of the rule for free trips. 22
  pairs try named sizes. Of the 18 that are two kernels the runs of the list tell 6, and a key with the sizes free
  tells all 18. Three more test a trip against a number that no run of the list reaches. No pair has an `f64`, since
  the compiler computes nothing at that type. `N % 2` as a range has no trip at an even size, so the file has
  `N % 2 + 1` and `2`.

### Replaying the table of operations

- `one_result`: groups of texts that are one value, with the `result` of the pass. There is one for each law, for each
  row that has a text, for what each rule writes, and for each pair of the compiler's own tests that the table
  decides.
- `two_results`: pairs that compute one number and get two results. A key may join such a pair, and none is wrong if
  it does: a run on whole numbers knows laws that the table does not have.
- `two_values`: pairs that are two values. A pass that gives such a pair one result writes a wrong kernel, and so does
  a key. Two of them hold a program to its literals: `3.5 % 2.0` is not 1 and `-0.5 // 1.0` is not 0, since no float
  is cut to a whole number first.

`loads` is the type of the loads, since some rows are for whole numbers only. The texts of a group get one result, and
the two texts of a pair get two. Two texts of different groups have one result exactly where their `result` is the
same text. This is for `f32` loads: of whole numbers a program may know more than the table. The result is the text in
the file, up to the order of the operands of a sum, a product, a maximum, a minimum and `==`. One group is free in
more: whether `abs(a - b)` or `abs(b - a)` is written goes by the order of the names.

### The columns of the table of rewritings

- `left` and `right`: the two ways to compute, and `ops`: the operations it is about, by their names in `ops.json`. An
  operation that is read as a text there has a row here.
- `strict` and `relaxed`: the bound in each theory, and `null` where the theory does not take the rewriting in. The
  relaxed theory takes in all that the strict one does. A bound is a number of units, with what it is a share of, or a
  sentence.
- `mark`: what the bound rests on. `proved` names its theorems in `by`, `argued` is a reason with no proof, `measured`
  is a number and no reason, and `open` needs the card.
- `compiler_today`: `always`, `with FAST_MATH` or `no`. It was read in the compiler or seen in what it prints, and is
  not proved.
- `needs` and `note`: what is asked of the operands, and what was measured or decided.

Where a rewriting is between two expressions, Lean counts the units and asks the laws which theory has it. In all
other rows the bound is typed in. The build looks up each theorem that a row names, but that the bound is the one of
the theorem is for a reader to compare.

## What is not covered

A part that stands beside its rule above is not said again here. A refusal costs a match or a faster body, and never a
value: the kernel is then compiled as it came.

**In the kernels.** Pairs of expressions that compute one number, with no law that says so ("Same computation, two
results"). A normal form has no infinity and no second type; a fingerprint has both. It also has no load of what the
kernel stores, no window and no subroutine.

**In a kernel as nests.** A kernel without a nested form: cells with a gap that does not repeat, a `min` or `max` of
another clamp, a clamp of a quotient or a remainder, and loads that change places half way. Nothing falls back to the
one-loop form there. The reader lists every trip, so it is for small kernels.

**With a named size.** That a reader for every size gives one form is proved, and when it finds one. Not proved: that
the readers of a box and of a nest find one for a given kernel, and the check at every size.

**In a fold across digits.** `digits_run` is for whole blocks and a loop from 0, and has no reduction that is read
while it runs, as the opset has none. `Core/FoldDigits` has these, for the steps of a loop and not for a kernel. That
a program sees that nothing between the loops reads a fold is not proved.

**In the steps on loops.** That the loops a normalizer finds are settled, outside the class that `Core/Solve` computes.
That a clamp with both a least and a greatest has one writing.

**In a fingerprint.**

- *The chance* that two different kernels have one, with numbers for values, is argued. A row that is seldom possible
  may not be among those tried.
- *`enough_trips`* speaks of one variable and of no reduction whose range moves with it.
- *`no_bound`* speaks of the terms that the kernels store. That the kernels in the examples store them is run at small
  sizes and not proved. It needs a maximum. Whether sums alone have a bound is not known here.
- *`sets_lawful`* asks that the table gives back every set. No finite set of values can do that for all sets, so it is
  meant for the values that one comparison meets. Nothing here proves that a table filled on the way does it.

**In a fingerprint with types.** That two kernels with one fingerprint are the same: `fingerprint_exact` is for one
type. `kept_apart` and `narrow_apart` have two types of whole numbers and not `f16` and `f32`. That each real way into
a type does nothing to the numbers the type has: this is what a type means, and it was tried on numbers. Types and
infinities stand in two theorems, and the one on infinities has one float type and no quotient. That a hash can have
the tables, among them that of a maximum which drops its start. A call of a subroutine.

**In a fingerprint with tests.** Terms have tests there, and the statements of a kernel do not. That the statements of
a row run as `run_hash` says holds for each row, and that a program with a `Cond` gives those terms is not proved. A
store at a loaded place and a reduction under a test have no reading. That the first and the last trips tell two
clamps apart is not proved, and is wrong for one that turns in the middle. `one_input` has whole numbers, sizes and
the tests on them, and `runs_same` has the other tests. That a kernel with both agrees in every run is put together
from the two, and is not one theorem.

**In the key.** That a reader hands it all that a kernel says: the theorems start at the values, and not at the text.
That the list in "What a reader must hand the key" is all there is, or the one behind it. That a program settles a test
rightly by its bounds. That a hash tells two terms, which is a chance. A loop that folds a name which a loop inside it
folds too has no stated meaning, so a reader has to refuse it, and `kernels.json` has no such pair.

A key may also miss matches here. It need not know when a conversion is exact, so `x` at `i16`, taken to `f32` and back,
may have another key than `x`. An `f16` taken to `f32` and back is still asked to be `x`. It does not join a quotient of
a loaded number with its divisor, as `(i // 4) // 8` with `i // 32`. No law is added for these now *(decided for the
owner, 2026-12-29)*. The first to add would be the way through a type that holds every value of the first, and back.

**In a loop whose folds read each other.** The statements are about what the folds compute, as those on a running sum
are: the values of `Core/FreeTrips` have no such loop, and `free_key` does not speak of its leaf. How a program finds
the folds that a trip reads is not proved. To take one too many loses a match, and to miss one joins two kernels.
Nothing is said of a loop that stores and reads what it folds.

**In a choice that is written.** A reader from a kernel with tests to a graph. The laws done in a settled
arm: `written` takes them as a step from outside. That the check for operands kept apart, as the examples do it, is
never a yes by mistake: it is run on small values. The number of joins, which is counted and argued. Which rows are
possible, which the step does not ask. A choice in a loop whose test does not read the loop.

**In a written body.** That it computes no value twice. The compiler's writer keeps its loops, and no statement here
is about it. That a check of a few cells finds a wrong body. The count of uses is for one run without tests, and for
sizes that are numbers.

**In copies and chains.** How a program finds them, and that a step has one text. A step that reads the result of two
steps before. A chain whose number of steps is a named size: it arrives as a recurrence.

**In two loops that are one reduction.**

- *Recipes.* There is none for a softmax with no maximum, for a mean over a number that is not the count of the items,
  as with a mask, and for a covariance.
- *Prefixes.* The theorem holds for each prefix of a reduction, and nothing says how a kernel stores them.
- *What the matcher is given:* the two loops, that they take the same trips, and which cell has the first result.
- *What it does not see:* a law of `exp`, as in `exp(s) / exp(m)`, and a product taken through a sum, as in
  `w * a + w * b` or an expanded square.
- *What it refuses:* a pattern whose hole stands in a product under a sum, since to match one is hard in general.
- *Derived recipes.* How a program finds the law of a summand, and which law and which numbers on the way give the
  stable form, is argued in [`SECRETLY_ASSOCIATIVE.md`](SECRETLY_ASSOCIATIVE.md).

**In the error of a rewriting.** How the `FP8` instruction adds is not known, so it has no bound. A value that is not
a number, how a card rounds, and the error of `exp` itself: that error is a hypothesis. The reading of types has one
operation in a statement and no function. A whole number that wraps is outside, and so is a card with no `f16` form of
an operation: it computes at `f32` and rounds twice. In a softmax, a weight below the smallest normal number is
outside, so the weight of a masked score is. The error of a variance in one pass has no proof: the one rule gives a
useless factor of the number of terms. Several factors moved out of one sum at once: `factor_cost` is for one, and the
compiler may move more.

**In an index.**

- *One loop:* the stored values grow with the threshold and the period: `max(x - 4096, 0)` stores 4,098. A form is no
  expression, and how to write one back as one is not decided. `form_computed` says that a form can be computed, and
  is no advice on how. A test has no shorter form of its own.
- *Several loops:* a mixed comparison is outside the grid test. `min(i, j)` turns flat at `j`, so no threshold serves
  every `j`. The grid of `max(min(i, j) - 5, 0)` holds only zeros, and it is 1 at `(6, 6)`. What is mixed is read off
  the expression as written: `min(i + j, i + 5)` is, and equals `i + min(j, 5)`, which is not. The grid is a product
  of its sides, so it can be large, and its sides are not the least that would do. No form of such an expression is
  given here.
- *Flat sums:* nothing finds the parts of an argument or rewrites it.
- *Comparisons:* a sum of two loops (`i + j <= c`), a multiple (`2 * i <= j`) and a quotient are outside. The failures
  of a test can be exponentially many. The closure is a set of bounds, and how to write it as ranges is not decided.
  The fewest constraints that say it need not be unique.

**In repeated work.** For a quotient of a sum of two loops, such as `(i + k) / 2` alone, and for a choice that reads
two loops, no theorem takes the question apart. The values of one loop are listed up to its range, however long.

**In sibling loops.** A step in a range, and parts of which only some are one loop. The reader of a nest finds ends
that are whole-number sums: a quotient, as from the guard `2 * j <= i`, is no such end. It keeps the order of the
loops that the trips are given in, so it does not find a triangle in another direction.

**In sharing.** The order of the loops in each nest is given to the level rule, and another order can share more. In
`S[i, j] = X[i, j]`, `T[i, j] = S[3 - i, j]` the two share nothing with the loop `i` outside, and share `j` with `j`
outside. The trips that a load compares are given for each order of the loops and not derived.

**On the loop tree.** Which tree is best is not asked. One number is kept: where only loops that an index ties are
shared, the loads and stores leave one tree with the fewest loops in 1,169 of 1,610 kernels, and in 1,010 of 1,399.
That was counted outside Lean, on the stored bodies of two golden files.

**In the order of statements and in names.** `any_order` asks that no cell is loaded ahead of its store. That a kernel
which reads what came in, and stores it later, may be written in another order has no proof here. How long the search
for the least writing takes is not bounded. It tries every order of the buffers that the labels leave tied: 720 for
the hexagon, of which 12 keep the form.

## The decision procedure

Each reader ends in a check. Of a function on a range the values are listed. Every other check asks whether a set of
trips is empty: the trips of one part that are outside a shape, or two different trips with equal arguments. Such a
set is given by sums and comparisons of whole numbers, with quotients by a number. A program can decide that
(Presburger arithmetic; the Omega test is one way), and the proofs leave it to one. This is where they rest on trust.

- **What Lean proves.** That the answer to the check is the answer to the question. For comparisons of two coordinates
  and a number it also proves the procedure itself (`Difference`).
- **What it does not.** That the procedure of the normalizer answers rightly.
- **What holds it.** A test in the compiler asks the procedure and a listing of the points the same questions:
  `the_decision_tells_what_a_listing_of_values_tells`. It has 108 points of three loops, 15 written and 3,000 random
  tests, and 3,000 random polyhedra.
- **What is missing.** That test has no named size, and it does not reach the answer that is given once the budget of
  steps is used up.

A wrong "empty" can join what is not one loop. A "not told" costs a longer form, and never a wrong one.

## Working on the proofs

**What a person reviews.** Lean checks every proof, but not that the definitions say what we mean. For the main result
a person reads four things, in this order, and nothing else:

1. `Opset`: what a kernel is, how it runs on symbols, and what makes one well formed.
2. `Meaning`: the laws, the one spelling of a term, and the `table` of a kernel.
3. `Normal`: what a normal kernel is (`IsNormal`), and when it is the form of a kernel (`NormalOf`).
4. The three theorems at the end of `Statements`. `uniqueness_by_laws` joins the laws (`Equal`) and the normal form in
   one statement, on the terms the kernels store, before any spelling.

For any other result a person reads one file, and the files it imports: the definitions first, and then the
statements. In `Core` a theorem says itself what it proves. For the older files the table at the top says where the
statements are proved.

`Examples` holds one file for each topic, and `Core` has its own beside each file. They show the definitions at work
and run in every build. `Rebuild` computes the normal form of a kernel for them and decides whether a kernel is
normal. That no short spelling exists is decided by solving for one, which finds it wherever there is one
(`short_iff`). No theorem rests on `Rebuild`, or on an example. `Check` is a program that reads a kernel and prints
its table: `lake build check`.

**Adding a result.** Ask first whether it follows from a reader that is there. A new way of writing something is not a
new result: the reader sees only what it says. Outside `Core` a statement is a `def` of a proposition in the namespace
`Statement`, and its proof is the theorem of the same name, declared as `theorem x : Statement.x`. In `Core` a theorem
is written as usual. A statement that cannot be proved as it stands is a finding about the definitions.

1. Put the definitions and the statements in one file: that of the topic, or a new one. Look for a helper in the files
   it imports before writing one.
2. Put the examples in the file of the topic.
3. Add each new file to the imports of `NormalForm.lean`, in alphabetical order. The check finds the statements by
   itself.
4. Here: a row in the first table with the name of a new file, a paragraph where it belongs, and its limits under
   "What is not covered".
5. A new data file is a row in `Core/DataFiles`, an `input_file` in `lakefile.toml`, and a row in "The data files".
   `Core/Text` has the pieces that write a text.

**Building.**

```bash
make proofs
```

It needs [elan](https://github.com/leanprover/elan), which installs the Lean version the project pins. The target
fetches Mathlib already compiled, several gigabytes the first time, and then builds the project. From nothing that
takes about two minutes on twelve cores. Never build Mathlib from source: where `lake build` starts to compile it, the
fetch did not work.

A build that passes means every proof is complete. Two checks hold that:

- `NormalForm.lean` looks at every statement. It fails where a statement has no theorem of its name, where the theorem
  is not declared as its proof, and where the theorem rests on anything but the three axioms of Lean's own logic
  (`propext`, `Classical.choice`, `Quot.sound`). A `sorry` anywhere under a theorem is an error, and so is an axiom in
  any file. The three theorems on the normal form are pinned there once more by name.
- The target builds with `--wfail`, so a warning fails it. Lean only warns of a `sorry`, and this catches one in a
  lemma that no theorem rests on. A plain `lake build` does not: use it while a proof is open.

The **Tests** workflow runs the same target on a pull request into `main` that changes the proofs.

**When normalization changes.**

- **A change to how normalization spells a form** changes nothing here.
- **A new law, one taken away, or a change to a statement or an operation of the opset** changes `Opset` or `Meaning`
  in the same PR, with the proofs that rest on them, and the opset above.
- **An operation that the core does not have** is a row in `Core/Ops`: with a text, or opaque. The core stays as it
  is.
- **Where a proof no longer goes through**, the change is wrong or the proved opset is too large. Fix the change, or
  take the statement or the operation out of the opset, here and in `Opset`. Never weaken a definition to make a proof
  pass.
