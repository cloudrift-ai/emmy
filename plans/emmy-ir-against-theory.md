# `emmy-ir` against the proved theory

An independent read of how far the Rust crate `crates/emmy-ir` is from the theory proved in Lean, and of how
code-proving tools could tie the two. Written on 2026-12-28 for the owner. It changes no code.

**What was read.** The crate at `b249d25ad` of `prototype/subroutine-three-steps`, and the three commits after it
up to `87efabc80` by their diff (a coordinate in digits for the kept cells, and two entries of the plan). The
theory at `origin/main` `0c308d728`: `proofs/NormalForm/Core/THEORY.md`, `proofs/ARCHITECTURE.md`, the Lean files under
`proofs/NormalForm/Core/`, `proofs/ops.json`. The plan `plans/rebuild.md`. The notes of the proofs session.

**How a claim is marked.** *Read*: I read the code myself. *Survey*: a helper read it and gave file and line, and I
checked a sample. *Inferred*: concluded, not seen. Nothing here was run: no test, no kernel. An example kernel
below shows what the code would do by reading it, and should be run before it is relied on.

## After this report: the cleanup, and where the fingerprint moved (2026-12-28, evening)

The sections below describe the crate at `87efabc80`. Since then the building session (Solver Fixes) has done the
cleanup this report listed and has moved the fingerprint. This section says what is overtaken. I read the commits'
names, the plan's new sections and the fingerprint files at the branch's local tip `edf42d726`; the suite counts
are that session's own.

**The cleanup is done** (`0eba232ce`, `32e97b408`; local to that session's checkout when this was written, not yet
on the remote).

- *Cut, about 1,900 lines:* `normalize/levels.rs`, `normalize/names.rs`, `normalize/stores.rs` from 908 lines to
  506 (it keeps `solve`, `solved` and `loops_read`), the six bindings, and the typed branch of the ordering
  constraints with its two helpers and its argument.
- *The clustered identity is out of every signature:* `structural` in 108 calls of 44 files, and the `cluster`
  argument of `canonicalize_identity`.
- *Mended:* the roll takes the first run in the order of the input (note 14), and the comments named in section 2
  are rewritten.
- *Its check:* the Python suite before and after, on the 17,694 tests both runs finished: 1,237 red before, 1,234
  after, none newly red. The crate: 194 green, 6 red, each of a planned step. Three red tests of planned steps
  went with their files.

**Kept though this report listed them, with that session's reason.**

- `order::topological_sort` and `canonical::distinct_names`: the replay's test of a kernel under another order
  and other names reads them. They are test support, so "dead" was the wrong word for them.
- `canonicalize_expressions`: its red test marks the pass over the table of ops, and goes when that lands.
- The `rounds` column: kept because "the proofs' table of ops has a rounding column". Neither copy of `ops.json`
  has one (its fields are the name, the operands, the kind, the text, four columns of laws, `needs` and
  `literal`). So this reason needs a second look.
- The `cluster` column with `OP_CLUSTERS`: kept because `plans/clean-slate.md` on that branch keeps the table for
  a clustered fingerprint. That stood against "clustered identity dropped". **The owner, asked the same day
  whether the table stays for a clustered fingerprint or goes: "It goes".**

**Overtaken in section 1.**

- *Note 4.* The set of arms not taken is gone. A second run takes no side: every load is a hash, a comparison is
  a flag, and a choice is `no + flag * (yes - no)`. That is the second hash the proofs session's note asked for.
- *A named size* is no longer "not built": its numbers come from a table of sizes, sixteen runs
  (`fingerprint/sizes.rs`).
- *Notes 10 and 11.* The sample now refuses by name every loop that does not read its trip as a whole-number sum,
  after the proofs' sessions ran the sample and found wrong joins. With that 817 of the 1,642 stored kernels are
  read, where 1,316 were before the refusals. The three rotary kernels are refused. The plan's own words: "No key
  of the kept cells names a kernel yet", until the walk is there.

**Still as section 1 says, by a look at the local tip:** the type a value came from is a mark on the value (note
7), a load ahead of its store is settled by running the kernel again (note 8), and `Run::order` stands.

**One stray file:** `crates/emmy-ir/src/fingerprint/run.rs.orig`, 1,701 lines, came in with `289957bd2`.

## The walk is dropped: the key decides (the owner, 2026-12-29)

Relayed by the proofs session, his words in its window: "Let's drop the walk altogether then: from proofs and
from the code. It is not particularly useful. Let's focus on the key." Before it: "We should find as many matches
as possible and walk rejects a lot of them", and "Yes, replace it" of the sampled key. This section overrules
every line below that gives the walk a part. I have not read the new Lean.

**What changes in this report.**

- *The design has two parts and not three.* A key tells which kernels are the same, and a writer writes a body.
  The key is taken with every trip free, in one run: `free_key` for a value inside a kernel and `free_kernel`
  for a kernel are on `main`, with `key_decides`. The sampled key goes: it gave one key to two pairs of different
  kernels.
- *Note 12, "nothing decides",* is answered another way than it expected: the key decides, with no second reader
  behind it. The built walk had called eleven pairs of different kernels the same, so it was no reliable guard
  either.
- *Section 4, the targets for a proof of the code.* Target 2 was the walk, and it is gone. What is left to prove
  of the code is the run that gives a key: the arithmetic of the values (target 1), which waits on a form of
  `Model` that words modulo a prime satisfy (the owner: "Not now"), and the reader that hands the run a kernel
  or a term.
- *Section 5.* Changes 14 and 25 (the walk, and its proof) go. Change 15, the store and the lookup, is by the
  key alone. Change 12, lambdas, is `plans/lambdas-by-the-key.md`.

**What it rests on, since no second reader stands behind the key.** A wrong yes of the key now compiles one
kernel in place of another. Three things hold it:

- the proofs of the class in which a key decides, which say nothing of whether the program reads a kernel
  rightly. Every wrong yes found so far, of the walk and of the keys, came from the reading;
- the files of pairs a crate test replays, which Lean writes;
- the tests driven by the Lean statements of section 4, and above all the Lean program as the judge of "the same
  kernel" on generated kernels. With the walk gone this is the only independent check there is, and I would move
  it ahead of the cuts.

**How far that judge reaches today** (the proofs session, its note `test-sets/after-the-walk.md`, part 3). The
Lean program that prints a kernel's table reads the core: folds by a sum and by a maximum, choices on loops,
ranges. It reads no choice on a loaded value, no call, no recurrence and no type. So it can judge a random
search of that core, and beyond the core the judges are the files of pairs and a run of both kernels on real
numbers.

## Reconciled with the proofs (2026-12-28, `main` at `d71228487`)

The owner asked the proofs session: "Once proven, reconcile with Lean to Rust". Its message lists what the proofs
hold on `main` as of #1846. This section sets the report against it. Where a line below disagrees with a section
further down, this section holds. I checked the files it names on `main`; I did not read the new Lean.

**What the report said and the proofs now have.**

- *A choice on a loaded value* (note 4). The key holds a second hash for each stored cell that takes no side of a
  choice (`both_arms`), and choices are read in one form ahead of the key (`written`). The crate has the second
  run. So "no statement" no longer stands for that row.
- *What a fingerprint keeps* (notes 10 and 11, choice 8). Every rule is one statement: the key tells how the
  domain is cut, and the kept places tell any two functions of the class apart (`Tells`, `one_key`, `pieces_tell`,
  `fixed_misses`). Of a sum's loop: the first two and last two trips of each stretch where its tests answer one
  way, each hashed with its place (`stretches_tell`), and more trips where the loads ask: one more than all the
  loads of one buffer plus the degree in the trip, never fewer than four, with the number in the key and one fold
  for each summand. That is proved for one sampled loop.
- *The table of sizes* (`proofs/sizes.json`): proved to tell two functions of one size with periods up to 4
  (`two_periods_told`). It does not tell a test of a size against a literal between two sizes of the list.
- *The table of operations and the pass* (notes 15 and 16): as in `plans/op-table-design.md`.
- *Rounding* (note 16). `proofs/rewritings.json` has 67 rewritings, each with what a strict theory and a theory
  for FAST_MATH say it costs, and what the compiler does today. 30 are proved, 17 argued, 17 measured, 3 need the
  card. So each rule of the simplifier that the report marks as outside the laws has a row to be held to. "What
  the compiler does today" was read in the code and is checked by nothing.
- *The type an operation computes at:* stated in Lean, read off the compiler, not proved of it. See the design.

**What only proposes.** A sampled loop inside a sampled loop is argued and not proved, and was broken three times
by a new pair. 1,504 of the 1,642 stored kernels have that shape. So a key of the kept cells of such a kernel
proposes and is no identity. The report said that nothing decides until the walk is built (note 12); this is the
same point with a count, and it is the reason the walk comes before any use of the key.

**What the proofs do not have, as the report said:** `Model` over the words the crate computes with (the owner:
"Not now"); a statement for a name read ahead of the statement that binds it (`Run::order`); types in the Lean
terms; the walk for bodies with different loops, where a no is "not told".

**One decision the report did not carry, now built.** One requirement on the input in place of the writer's
repairs: every load behind the store of its cell, checked once. The building session built it at the owner's word
in its window ("Cleanup now"), commit `3dfdcc40e`, and reports:

- The check stays, once, where a body is written out. A body that fails is an error by name, with both statements.
- Gone from the writer: turning a loop, and moving a storing nest ahead of a loading one. So section 2's rows for
  `behind.rs` and `plain.rs::stores_first` are overtaken: the check is what remains.
- Counted first over a whole suite run: no loop was ever turned, and 23 real bodies were moved, all from one
  maker (the storing kernel of recurrences), which now orders its own nests.
- Kept: a loop of one trip written as that trip, since the kind of a kernel is read off its loops; and the update
  in place as the one special reading in the check.

**Files a crate test replays,** each written or checked by Lean: `ops.json`, `sizes.json`, `choices.json`,
`stretches.json`, `one_or_two.loop`, `rewritings.json`. The building session replays the first five. One fault is
open in `stretches.json`: two pairs are printed without the start of an inner range.

## Summary

1. **The fingerprint follows the theory closely in its algebra, and less in its shape.** The values, the product,
   the maximum and the quotient are the model of `Core/Hash`. The run around them is an interpreter in the written
   order, where the theory computes a cell on demand. Most of the listed deviations come from that one difference.
2. **Nothing decides yet.** The walk is not built, there is no store and no lookup, and no compile checks a written
   body. The tests take the fingerprint's key as the identity, which the theory says only proposes.
3. **Three things in the fingerprint have no statement behind them or go against one:** the arms a choice did not
   take (the proofs session's own note refutes it as a guarantee), the type a value came from carried as a mark,
   and a dependence between cells read off values before the laws.
4. **About 4,200 lines of the crate serve rules that the decision of 2026-12-28 dropped,** or serve nothing. About
   2,000 have no caller outside their own tests. About 2,150 are the old value numbering, kept alive by the
   canonical form of Pure IR lambdas alone.
5. **There is no one model of an operation.** About 14 places in Rust and 8 in Python each say what an operation
   is. The table of the crate has no column for what an operation is read as, and no test holds it to `ops.json`.
6. **For proving, the crate as it stands fits no tool that reads Lean.** Floats, `&dyn Fn`, interned names,
   caches and `Arc` trees rule it out. Two small parts can be cut to fit: the arithmetic of the values, and the
   walk, which is not written yet and can be written to fit. Tests driven by the Lean statements cover the rest
   at once and need no restructuring.

## 1. The map, statement by statement

Each row: what the theory states, where Lean has it, the code that realizes it, and a verdict. The verdicts are
*matches*, *deviates*, *not built*, and *no statement* (built with no statement behind it). A number in brackets
points to the notes under the tables.

### The values and their laws

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| Values with lawful operations give equal terms one hash | `Model`, `one_hash` (`Core/Hash`) | `fingerprint/model.rs`: `Value`, `Model::times`, `join`, `over`, `applied` | Matches in construction (read). The theorem does not cover it [1] |
| A sum is a linear combination, a literal is its multiple | `Model.eval` | `Value::plus`, `negated`, `scaled`, `embedded` | Matches (read) |
| A product is the plain one seen through a scramble | `numbers` (`HashExamples`) | `scrambled`, `Model::times` | Matches (read) |
| A maximum keeps the set of its operands in a table | `forgets`, `sets_lawful` (`HashLimits`) | `Model.maxima`, `known`, `joined`, `packed` | Matches (read). A fold holds its operands until it ends, as advised |
| A quotient: of literals, by an exact reciprocal, zero over a value | `over_lit`, `over_exact`, `zero_over` | `Model::over`, `exact_reciprocal` | Matches (read) |
| A function of a literal has a listed value | `Function.value`, `call_lit` | `literal_value` in `run.rs` | Matches for `exp`, `cos`, `sin`, `silu` at 0 and `rsqrt` of a square. `sigmoid(0)` is not listed |
| Four words modulo `2^61 - 1`, two in each half | "The chance that two kernels have one" | `P`, `Word = [u64; 4]` | Matches (read) |
| The exact number of a literal is kept beside the hash, as a fraction | "With types", `Core/HashInfinite` | `Value.number: f64`; a literal is known by four equal words | Deviates [2] |
| A minimum is a maximum through a minus | `least_laws` | `operated` at `Minimum`, `Slot::Minimum` | Matches (read) |
| A product over a loop is a product of its trips | `trips` | `update` at `Multiply` | Matches on every trip. The step `out_of_loop` ahead of a sample is not built |
| Every other operation is read as an expression of the core | `Op.read`, `same_iff` (`Core/Ops`, `OpsLaws`) | `operated` matches about ten operations by name, the rest is opaque by its spelling | Deviates [3] |

### One run

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| A run gives each stored cell its hash; the fingerprint is the sum over the cells | `run_hash`, `same_fingerprint` | `Run::of`, `of_run` | Matches over every cell (read) |
| The fingerprint is a list of runs, 16 of them, fixed for all kernels | choice 10 | `RUNS = 3` | Deviates in the number. The labels come from the first run alone |
| A test on whole numbers compares numbers; any other is answered from the two hashes | `one_row`, `runs_same` (`Core/HashTests`) | `answered`, `truth`, the comparisons in `operated`, `Cond`, `Select`, `where` | Matches the method (read) |
| A comparison as a value is the choice between 1 and 0 | `flag_says` | a comparison gives the whole number 1 or 0 | Matches (read) |
| The arm a choice did not take is in the key | none | `Run.untaken`, added in `of_run` | No statement, and it breaks `runs_same` [4] |
| A cell that was not stored in a run adds the load of itself | `held_says`, method step 9 | a store under a test that fails adds nothing to the sum | Deviates [5] |
| A whole number is computed, in the width of its type | `whole_hash`, `digits_same` (`Core/HashInputs`) | `whole_numbers`, `came_in`, `DType::wrapped` | Matches the rule. Deviates in the draw and in overflow [6] |
| A float cut to a whole number gets a number made of its hash | "With a loaded whole number" | refused: "a conversion from f32 to i32" | Not built |
| A named size gets a number from a fixed list, by its label | `one_input`, `one_size`, `prime_sizes`, `input_renamed` | refused: "a named size, or a name with no value" | Not built. 324 of 1,642 kernels stop here |
| A type is a rounding; where a value came from is found by its hash | `Numbers`, `facts`, `kept_apart`, `rounded_sums` (`Core/HashTyped`) | `Typed { ty, held, collected }`, `rounded_to`, `widens` | Deviates [7] |
| A sum at a type is one collection rounded once, and so is a product | `one_hash` with types | `Typed.collected`, `part` | Matches (read) |
| An infinity is settled in each run by a state beside the hash | `has_laws` (`Core/HashInfinite`) | refused: "a spelled infinity" | Not built |
| A maximum over a loop starts from the lowest finite number of its type, and the start drops beside a loaded value | choice 3, `Infinite.start` | `SEED_BOUND = 1e30` in `elementwise.rs`; the start stays an operand | Matches the proofs as they stand (`-1e30`), not the decision |
| A loop over a window is a range with a mark in the hash | "Decisions" | refused: "a loop over a window" | Not built. 109 kernels |

### Loads of stored cells

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| A load of a stored cell reads the stored value, wherever the store stands | `demand`, `one_table` (`Core/HashLoads`) | `Run::of` runs the whole kernel again until a pass stores what the one before did | Deviates in method [8] |
| A cell on a cycle, or one that leads to one, is read in the written order | `marks`, `link`, `Endless`, `passed_on` | `Reads`, `on_a_cycle_or_leading_to_one`, `load` | Deviates: the dependence is read before the laws [9] |
| Each cell is stored at most once; a store at a loaded place is outside | "Decisions" | `store`: "a cell stored twice"; `place` refuses a drawn index | Matches (read) |
| A name bound once is its value wherever it is read | no theorem found; relayed in the plan as needing the owner's word | `Run::order` | No statement that I found |

### What a fingerprint keeps

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| Of a store, the cells at the corners of what a buffer holds, with their neighbours | `no_order`, `kept_main`, `corners_tell`, `nest_corners`, `corners_of_parts` (`Core/Corners`, `HashCorners`) | `kept_cells_told`, `trips` with `ENDS = 2` | First stage: matches `kept_main` on a box that one statement stores. Else refused [10] |
| A kept cell is computed on demand, with every stored cell it loads | `demand`, `no_order` | refused: "kept cells that load a cell the kernel stores" | Not built |
| Of a sum, the first two and last two trips, after the steps on loops, with the range in the hash | `shrunk_same`, `kept_operands`, `loops_only`, `two_trips` (`Core/HashNests`) | `trips` skips the middle; `folded_in_part` marks the fold with its count of trips | Deviates: no step on loops comes first [11] |
| A state may be cut to a few steps where it is in one form | `few_steps` (`Core/Roll`) | a recurrence runs every step | Not built |
| The kept cells are taken always | THEORY 2, the proofs session's answer | `or_kept`: only where a run of every cell is past its limit | Deviates, known: one kernel has two fingerprints on either side of the limit |

### Names, the key, and what decides

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| The key reads no name: labels by rounds, the least over the ties | `names_free`, `fingerprint_renamed`, `round_follows` | `key_of`, `refined`, `least` | Matches (read) |
| The first label is the declared type, the shape and whether it is stored | `short_search` (`Core/HashLabels`) | type and stored; no shape | Matches in part |
| A dead buffer goes out before the ties, and is asked again with all labels apart | "How few runs a key needs" | the second ask in `key_of` | Matches. In that run a test still takes one side, where the theory makes it a value of both arms |
| The runs of a round share one pass | `side_by_side` | one run a buffer a round | Not built. It is the cost of a key (median 2.2 s) |
| A walk through both kernels decides | `walk`, `Alike`, `walk_sound`, `walk_complete`, `kernels_same`, `walk_choices` (`Core/Walk`, `WalkChoices`) | none. `normalize/cases.rs` answers "not built" | Not built [12] |
| A stored kernel is named by an exact hash of its body; lookup by fingerprint, then walk | `enter_right`, `lookup_right`, `key_same` | `identity::canonicalize_identity`: a hash of the text under names by first use | The key matches. The store and the lookup are not built |

### The writer

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| A written body is always checked against the kernel as it came | `checked` (`Core/Repeats`) | no compile does. The crate's replay and the Python form tests compare the two fingerprints | Not built in a compile |
| Every load stands behind the store of its cell | `any_order`, `run_solves` (`Core/AnyOrder`) | `normalize/behind.rs::loads_behind_stores`, `plain.rs::stores_first` | Matches, narrower [13] |
| A step on loops is right where each old trip is one new trip | `step_keeps`, `moved`, `swapped`, `in_digits`, `solved_keeps` (`Core/Steps`) | `behind.rs::turn`, `plain.rs::single_trips`; `stores.rs::solved` checks a reading both ways | Two steps rewrite a body. The rest are readers that print text |
| The steps end in the nest a listing would find | `settled_read`, `solved_back`, `ends_one` (`Core/Listed`, `Solve`, `Writing`) | `stores.rs::solve`, `solved`, `loops_read` | A reader, called by no compile. Not held to a listing |
| An operand that reads nothing of its loop leaves it | `out_of_loop` | none for Loop IR | Not built |
| Copies that walk are one loop | `copies`, `stores`, `operands`, `rolled`, `running`, `together` (`Core/Roll`) | `normalize/roll.rs::chains_rolled`: chains of subroutines, decided by text with holes | Deviates in what confirms it [14] |
| A repeated value is found by the hashes and confirmed by the walk | `repeats_hash`, `found_by_hash`, `multiples_hash`, `call_right` | none for Loop IR. `plain.rs` names each reduction for the cut | Not built |
| What the arms of a choice share is written outside | `join_says`, `written_says`, `quick_right` (`Core/WalkChoices`, `WalkJoin`) | none | Not built |
| Which orders and sharings of the nests are legal | `legal_exactly`, `levels_legal` | `order::ordering_constraints` for statements; `normalize/levels.rs` prints a tree | The legality is used. The tree is a reader with no caller |

### Expressions and the decision procedure

| The theory states | Lean | Code | Verdict |
| --- | --- | --- | --- |
| One table: a row an operation, what it is read as, its proved columns | `Op.read`, `commutes`, `associates`, `repeats`, `drops` (`Core/Ops`); `ops.json` | `elementwise.rs`: `OperationInfo`, 89 rows, 12 fields | Deviates [15] |
| A pass gives equal expressions one result: expand, spell, write back | `pass_iff`, `pass_same`, `pass_twice` (`Core/OpsPass`) | `Expression::simplify_as`, `expr/simplify.rs::simplify_binary`: local rules from the leaves up | Deviates [16] |
| Pairs that compute one number and are not one by the laws stay two | `Core/OpsWalls`, `two_results` | some rules join such pairs for whole numbers | Deviates for whole numbers, by design [16] |
| A program answers whether a set of trips is empty | trusted; `Difference` proves one fragment | `expr/presburger.rs`: the Omega test, `feasible`, `satisfiable`, `decided`, `somewhere`, `nowhere` | Matches the role. Ahead of the text in one point [17] |
| A refusal follows from what is computed | THEORY 6 | the limit of a run, the refusals of the kept cells, the budget of the decision | Deviates, three known breaches |

### Notes to the tables

**[1] The theorem is about a module over the rational numbers.** `Model V` asks for `[Module ℚ V]`. The values of
the code are words modulo a prime, and those are no such module: a literal whose denominator is a multiple of the
prime has no value. I found no model over a field of residues in `Core` (the only `ZMod` is the bytes of
`HashTyped`). So `one_hash` holds for the code by an argument, and no proof names the code's values. This matters
most for section 4: before the real arithmetic can carry `one_hash`, the statement has to be about a ring the
code's words live in.

**[2] The exact number is an `f64`.** The words are exact: `(0.1 + 0.2) + 0.3` has one word in both orders, and a
unit test holds that. The number beside them is a float, and the code reads it in four places: a test on two
literals (`apply_binop` on the two floats), the largest literal of a maximum, `as_whole`, and `DType::holds`. By
reading:

```text
t = (0.1 + 0.2) + 0.3 <= 0.6        t = 0.1 + (0.2 + 0.3) <= 0.6
v = where(t, a, b)                  v = where(t, a, b)
```

The left sum is `0.6000000000000001` as a float and the right one is `0.6`. So the two take different arms, where
the theory says one kernel. Whether a literal is one is read off its words (all four equal), not carried. The
theory asks for it to be carried, since it cannot be read off a hash modulo a prime.

**[3] The fingerprint has its own list of operations.** It knows `add`, `subtract`, `negative`, `multiply`,
`square`, `maximum`, `minimum`, `divide` and the comparisons. Every other operation is a function with no law,
told by its spelling. So `abs(x)` and `maximum(x, -x)` have two fingerprints, and so do `relu(x)` and
`maximum(0, x)`, `reciprocal(x)` and `1 / x`, `sigmoid(x)` and its text. The table of the theory reads each of
these as one value. That loses matches and joins nothing. It mattered less while every body took one form first.
With no body owed, the kernel as it came is what is hashed.

**[4] The arms not taken.** Commit `b249d25ad` puts into the key, as a set, the value of the arm a `where` or a
`select` did not take, and the cells a statement under a failed test would have stored. The proofs session's note
`tests/both-arms.md` says that as a guarantee this is false, with three pairs it joins wrongly: the set does not
say which choice an arm belongs to, where the choice is used, or which test it was. It also costs the laws of a
choice, which `runs_same` promises. By reading, with `t` a test on a loaded value, these are now two kernels
each:

```text
v = where(t, a, a)                 against   v = a
v = where(t, a + c, b + c)         against   v = where(t, a, b) + c
if t: O[i] = x; if !t: O[i] = y    against   O[i] = where(t, x, y)
```

In the last pair the store that did not run records the cell with its value, and the `where` records the value
alone, so the two sets differ. The theory's own table of tests for a program asks for "one" there. A ternary
expression records nothing, so `t ? a : b` and `where(t, a, b)` are treated apart. The plan records the first two
pairs as lost matches that are allowed, and says a statement for the set is owed by the proofs. The note says
what holds in its place: a second hash in which a choice is an operation of five operands (`both_arms`, proved in
a scratch file, on no branch). The proofs session wrote on 2026-12-28 that a Lean session is asked for it.

**[5] A store under a test.** In the theory `if t: O[i] = x` is the choice between `x` and what `O[i]` held. In a
run where `t` fails, the cell adds the load of itself. In the code it adds nothing to the sum, and goes to the set
of [4]. So `if t: O[i] = x` and `O[i] = where(t, x, O[i])` have two fingerprints (inferred from the read code).

**[6] Whole numbers.** A loaded whole number is drawn evenly below 32,768 (below 256 for a byte), with a sign
where the type has one. The theory's advice is half from -3 to 4 and half near a power of two. With the code's
draw `i == 3 ? a : b` meets `b` in all but one run in 32,768. `whole_numbers` adds and multiplies in `i64` with no
check. The theory refuses a number that leaves 128 bits where its type does not wrap. A product of large loaded
numbers would panic in a debug build and wrap in a release build.

**[7] Where a value came from is a mark.** The theory's build keeps a table from (type, hash) to the narrower
value it came from, and says a mark set by an operation would lose matches. The code carries `held`, the narrowest
type known to hold the value, on the value, and every operation sets it again. By reading:

```text
f16 x = load X[i]                  f16 x = load X[i]
f32 w = x                          O[i] = x
f32 s = w + 0.0
f16 v = s
O[i] = v
```

`w + 0.0` has the word of `x`, and the sum sets `held` to `f32`. The conversion to `f16` is then a rounding, a new
value. The theory's test for this ("`(x.float() + y.float() - y.float()).half()` and `x`: one") fails by reading.
Other gaps: no whole type goes into a float type in `widens`, so a non-literal conversion of that kind is
refused; a narrowing from `f64` to `f32` is refused. Both refuse and join nothing. The relation "has every number
of" stands in `run.rs` alone (`widens`, `rounds`, `exact`), and other type facts stand in `dtype.rs`, `types.rs`,
`emmy-ptx` and Python (survey).

**[8] An interpreter where the theory computes on demand.** The theory: one pass over indices marks the loads,
then each cell is hashed once on demand, and no store has to stand ahead of its loads. The code runs every
statement in the written order, and where a load stood ahead of its store it runs the whole kernel again with
what the pass before stored, until nothing moves. Where no cell depends on itself the two give the same values
(argued in the plan, not proved). Section 3 says what this shape costs.

**[9] A load that the laws cancel still counts.** The theory: "The laws come first, so a load that they cancel is
none." The code joins the set of cells read at every operation, whatever the value turns out to be. So in
`A = C + X; C = A - A` the code finds a cycle and reads in the written order, and the theory finds none. The plan
records this.

**[10] The kept cells of a store.** Built for a box that one statement stores at an index with one loop a
coordinate. It takes trips, which on such a box are the corners. Since `f93ccdef5` a coordinate that several loops
give in digits, as `O[a, 16 * q + r]`, is read as one range, and the store keeps the two cells at each end of it.
With that 1,044 of the 1,642 stored kernels are read. Refused by name: several statements that store one buffer, a
range that follows an outer loop, an index with a stride or a sum of loops that is no such digits, a store under a
test. The refusal reads the spelling: a box in two halves is refused where the whole box is not. The theory asks
that a refusal follow from the set of cells. The digits of a store are kept in a map by the address of the
statement.

**[11] The trips of a sum.** The theory: bring the loops of the sum to their one form, take a value that does not
read the loop out of it, then drop trips, with the range in the hash. The code drops trips of the loop as written
and puts the count of trips into a mark. So a sum over `0..8` and the same sum in the halves `0..4` and `4..8` are
two under kept cells and one under every cell, and so are `sum over k in 0..8 of c` and `8 * c`. Those are lost
matches. `loops_read` exists and the run does not call it.

The plan now records a wrong join from the same cause: the stored kernels 1427, 1428 and 1429 share a key. Each
has a loop of 80 trips whose body chooses by the trip (`a < 18`, and so on). The kept trips are 0, 1, 78 and 79,
so the arms taken in the middle never run, and a buffer only they load looks unread. The theory names this limit
("a test that holds only in the middle") and gives it to the walk. It also says where the loops come first: a
choice by loop coordinates has its arms in different nests, as an end with a `min` is cut at its turn. So of the
two ways the plan puts to the proofs session, keeping the ends of every stretch where the tests answer one way is
the one that the order "first the loops in their one form, then a few trips" describes. Until the walk is there,
a wrong join by the sample has nothing behind it (note 12).

**[12] Nothing decides.** The walk is the part of the design that is proved right for every yes. Today every
place that tells two kernels apart or together uses the key alone: the crate's replay (`told` in
`tests/cases.rs`) and the Python form tests. No compile reads a fingerprint yet, so no kernel runs in place of
another on a hash. That holds only until the fingerprint is wired into a lookup.

**[13] Loads behind stores.** For each load and each store of one buffer the decision procedure is asked whether
they meet at a cell with the store in the same step or a later one. Narrower than the theorem: a cell that depends
on itself is told only of an update in place, a longer cycle is an error, and the loads inside a subroutine are
not read. Since calls of plain values are expanded first, what goes unchecked is the body of a recurrence, rolled
ones included (survey).

**[14] The roll.** The theorem asks the walk to match copy `t` with the body at `t`, and takes the strides from
its matching. The code compares the text of two links under names by first use, with each whole number in a load
index a hole, and checks the strides by arithmetic. The proofs session agreed to this as a stand-in. It is one of
the roll's three uses: chains of subroutines, not statements and not the operands of a sum. Which run is rolled
is "the longest", over subroutines sorted by name alone, and the list comes from a map keyed by address. Two
subroutines with one name (one content bound to other buffers) keep the order of that map. That is a breach of
"a function of its input" (survey; I read the lines, and did not build a kernel that shows it).

**[15] The table.** By the survey, against `proofs/ops.json` (94 names):

- No column for the kind, for what an operation is read as, for "holds an operand once", or for what it needs of
  its operands. Five rows have a `definition` as text (`square`, `reciprocal`, `sigmoid`, `sigmoid_fast`, `relu`).
  `abs`, `minimum`, `ceil`, `fmod`, `//`, `%`, `!=`, `>`, `>=` have no reading at all.
- Columns that disagree: `fmax` and `fmin` (not commutative in Rust, commutative and associative in the file),
  `bitwise_and`, `bitwise_or`, `bitwise_xor` (not commutative in Rust), and the neutral element of a maximum
  (`-inf` in Rust, none in the file).
- Six conversions to and from the packed float types have a row in the file and none in Rust. The file has rows
  for a literal last operand (`pow` by 2, by 3, by a half; the shifts) and Rust has none.
- `cluster` serves the clustered identity, which is dropped. Python still reads it (`OP_CLUSTERS`), so it goes
  with the `structural` argument. `rounds` has no reader.
- No test compares the table with the file, and `proofs/` is not on this branch. The file's own text says a test
  of the compiler has to do this.

**[16] The simplifier.** One pass from the leaves up with local rules, some of which call it again on what they
built. It is not the two walks of the theory, and no rule is checked against a hash. By the survey:

- It folds literals as `f64`, so two nestings of one sum of literals can leave two literals. The fingerprint is
  exact on an unfolded body, but the simplifier runs first in `normalize_body`.
- It folds a function of float literals to the `f32` value of the machine's library, whatever the type
  (`exp(2.0)`, `tanh`, `erf`, `sigmoid(0.0)` to `0.5`). The fingerprint folds five listed cases only. So a fold
  moves a fingerprint, and the check of a written body would refuse the simplifier's own output. The plan has two
  such cases already.
- `1 && x` to `x` and its three siblings are right for truth values only.
- For whole numbers under known ranges it joins pairs from the list of two results: `(k / 128) / 2` to `k / 256`,
  and `a < b` through `a - b < 0`. These are facts of whole numbers, which the theory computes in a run and has
  no laws for. They are right there, and they are outside what `pass_iff` covers.
- Not present, which is good: a minus taken out of a general quotient, a multiple through a maximum, `sin(-a)`,
  `abs(a * a)`.

**[17] The decision procedure.** It is the Omega test with real and dark shadows, a case search for "or", and a
quotient by a literal as an unknown between two bounds. It answers yes, no, or nothing, and by design a part it
cannot read never gives a wrong "empty". Its budget is 102,100 steps in a thread-local counter. The theory's text
says no test holds the procedure to listed values. One does: `the_decision_tells_what_a_listing_of_values_tells`
lists 108 points and asks 15 written and 3,000 random tests, then 3,000 random polyhedra. What it does not reach:
named sizes, the path past the budget, large multiples. Three places where it could still be wrong (survey,
inferred): a few `i128` steps inside `feasible` with no check, a named size taken to be below `2^30`, and "a size
is at least 1" stated nowhere.

## 2. Code with no theory

The decision of 2026-12-28: no particular body is owed, and every rule that only chose between bodies of one table
is gone. Under it, each part of the crate is one of five things. Line counts include the tests inside a file.

### Still needed

| Code | Lines | Why |
| --- | ---: | --- |
| `normalize/plain.rs` | 731 | The writer of today: `written_out` rolls chains, expands calls, writes a loop of one trip as that trip, simplifies, puts stores first, checks loads behind stores, names the subroutines. Each is a step the writer may take, or the third thing it owes |
| `normalize/behind.rs` | 615 | Every load behind its store: what the writer owes |
| `normalize/roll.rs` | 430 | The roll, a step. Its pick of "the longest run" chooses a body; "the first found in the order of the input" is the rule now, and the order it has is not one of the input (note 14) |
| `normalize/simplify.rs`, `expr/simplify.rs`, the affine form in `canonical.rs` (lines 234 to 499) | 304, 977, 265 | The normal form of expressions, which the theory keeps. To be held to the table, see note 16 |
| `normalize/subroutines.rs` | 149 | A name for a subroutine from its content. It enters the stored text, so it has to be a function of the body |
| `identity.rs` | 296 | The exact key. Its `cluster` argument is ignored and still passed |
| `order.rs::ordering_constraints` | 165 | Which orders of statements are legal: what a reordering step has to ask |
| `normalize/once.rs` | 839 | The optimizer of a Kernel IR body. Decided, and outside the theory |
| `normalize/states.rs` | 307 | A reader for the Tile lift's composed walk. A pipeline reader, outside the theory |
| `stores.rs::solve` and `solved` | about 260 | A reading of a store's loops, checked both ways: the raw material of the steps on loops |

### Dead today: no caller outside its own tests

| Code | Lines | What it was for |
| --- | ---: | --- |
| `normalize/levels.rs` | 588 | The loop tree with the fewest loops and its tie-breaks. The tie-breaks are dropped rules. Two bindings that no Python file calls |
| `normalize/names.rs` | 628 | "What gets a name": a dropped rule. Two bindings that no Python file calls |
| `normalize/stores.rs` without `solve` and `solved` | about 650 | Nests of stores as text, parts in a row, digits. Readers of the one form of the loops around a store, which a fingerprint no longer needs (`no_order`) |
| `order.rs`: the branch under `types = Some`, `may_store_one_cell`, `stores_of` | about 130 | Every caller passes `None` |
| `order.rs::topological_sort`, `canonical.rs::distinct_names`, `canonicalize_expressions` (answers "not built") | about 25 | Called by `tests/cases.rs` alone |

That is about 2,000 lines. Deleting them breaks their own unit tests, six Python bindings with no caller, and a
section of the crate's `ARCHITECTURE.md` ("Three readings of a kernel"). Checked at `87efabc80`: no file under
`emmy/`, `tests/` or `scripts/` names one of the six bindings.

Not dead, and not what their names say: `steps_written_out`, `stored_values_in_place` and `loops_in_their_digits`
each return the body they were given. Python calls all three (the Loop IR assembly, the cut, the Tile lift). They
stand for readings that the writer of today makes unnecessary. Whether they go, or come back when a writer names
values again, is the builder's call.

### The old identity, alive for one caller

| Code | Lines | Who still reads it |
| --- | ---: | --- |
| `numbering/values.rs`, `numbering/block.rs` | 1,526 | Value numbering: "the same value" as the same number of a structure. Read by `canonical::fragment_order` and by `Subroutine::number`, which only the numbering calls |
| `canonical.rs`: `ordered`, `fragment_order`, `value_canonical`, `ranked`, `turned`, `canonical_values` | about 220 | The canonical order of statements and operands of a Pure IR lambda |
| `normalize/definitions.rs` | 310 | One operation a definition, for the same lambdas |
| `order.rs::commuting_runs` and its helpers | about 100 | The numbering alone |

That is about 2,150 lines. They no longer name any kernel. What keeps them is `emmy-pure`: two lambdas are one
where their canonical bodies are equal (`fuse.rs`, `tree.rs`, `lambda.rs`). That is the old design in small: a
required form, an order of a set by a number, equality of texts. The owner's words in the plan are "Subroutines
are just like kernels and should be able to use the same fingerprint". `numbering/key.rs` (584 lines) stays in
part: `Key` and `expression_key` serve `Body::exact_hash` and the rank of the affine sum.

**Decided by the owner on 2026-12-28, after this report: "Yes, lambdas are told by a fingerprint too".** So the
canonical form of a lambda is no longer owed, and these lines go once a lambda has a fingerprint. What that takes:

- *A fingerprint of a lambda.* A lambda has parameters and results and stores no cell, and the run refuses a kernel
  that stores none. Its results stand where the stored cells stand. Its parameters have places, so a seed by the
  place needs no search over labels. Today two lambdas with their parameters in another order are two.
- *Something exact behind it.* The comparison of today is exact. A fingerprint alone only proposes, and the walk
  is not built. **The owner, the same day: "Wait for the walk".** So the canonical form of a lambda stays as it
  is until the walk decides behind the fingerprint, and no fusion changes in between. The exact key is not put
  in as a stand-in.
- *The readers.* `Lambda::canonical` and `alpha_eq` (`lambda.rs`), the two comparisons in `fuse.rs`, the key of
  a map in `tree.rs`, and `normal_body` at each construction of a lambda.

Beside it, `emmy-pure/src/fuse.rs::alike` asks whether two folds are one by equality of the exact key. The key is
now a hash of the text, so two spellings of one fold are not alike. Its comment still claims otherwise. The plan
lists this as waiting for the fingerprint and the walk.

### Tests that hold a dropped rule

- `tests/compiler/forms/orders_not_one_form.txt` (292 lines) and the code in `tests/cases.rs` that fails where a
  body on the list has become one text, or one off the list has not. It is a ratchet toward one text for every
  order of the statements.
- `tests/compiler/forms/texts_not_the_form.txt` (662 lines), read by `test_forms.py`.
- `tests/compiler/numbering/` (30 case files) and `normalize/cases.rs`: they state the old rule for the parameters
  of a subroutine, and wait for the walk. The walk returns a matching, and which parameters a writer makes of it
  is the writer's own now. So these cases need a new question before they can go green.

The plan says these are not rewritten until the owner confirms the decision in the building session's window.

### In the fingerprint

- `Run.untaken` and its three sources (note 4): no statement, and against `runs_same`.
- `Typed.held` (note 7): the theory rules the mark out.
- `Run::order` (names by value): relayed, no theorem found.

### Comments that describe another design

The survey found eight. The ones that would mislead a reader most: the head of `normalize/mod.rs` says the kernel
is written "as it came", and `written_out` rolls, reorders and turns loops; `subroutines.rs` says the name from a
hash of the text is gone, and the code names by exactly that; `AGENTS.md`, "Normalization Carries No Knob",
describes two layers that no longer exist.

## 3. Where the shape of the code fights the theory

**1. No one model of an operation.** What an operation is, is said in about 14 places in Rust and 8 in Python
(survey): the table; the fingerprint's own match (49 lines that name an operation); `apply_binop` for the value on
numbers; the `eval` column for the value on `f32`; the rules of `simplify_as` and `simplify_binary` (about 150
lines that name one); the readers of whole-number sums in `quasi_affine.rs` and `presburger.rs`, each with the
same operations again; the type rules in `types.rs` and `dtype.rs`; the code generator of `emmy-ptx` (about 180);
and in Python the numpy table, the host renderer and `tests/compiler/forms/unroll.py`, a second model of the
laws. The theory has one: a row says what the operation is read as, and everything else follows from four heads
and functions with no law. A new operation is then one row. Today it is an edit in each place, and nothing says
when two of them disagree.

**2. The run interprets statements; the theory asks a cell for its value.** This one difference is behind most of
section 1:

- the passes that run the whole kernel again (note 8);
- the limit of statements, and with it a fingerprint that depends on how long the kernel is written (the known
  breach);
- kept cells as trips of loops, with a refusal for every shape where trips and corners differ (note 10);
- the refusal of a kept cell that loads a stored cell;
- `Run::order`, which sorts statements because a name is read ahead of its binding;
- the check of a written body on a sample of cells, which needs "the value of this cell" from two bodies with
  other loops.

A function from a cell to its value, with a memo and the marks taken first, gives each of these with one
mechanism. It is also what `demand` proves.

**3. One struct holds six theories.** `Typed` carries the hash, the type, the mark of note 7, the collection it
rounds, whether a whole number was drawn, and the set of cells it read. `Run` has twenty fields. In Lean each of
these is a file with its own theorem: `Hash`, `HashTyped`, `HashTests`, `HashInfinite`, `HashLoads`, `HashLabels`.
The Lean text itself says that two of them are "put together from the two, and is not one theorem". In the code
they cannot be told apart, so no part can be held to its theorem alone.

**4. There is one type for three things.** The theory has the kernel as read (a table, and the walk's graph of
nodes), a written body, and a stored entry (a body under its key, found by a fingerprint). The code has `Body`
for all of them and a string for the key. The walk's graph, `Node` with eight kinds of operation in Lean, has no
counterpart. The nearest thing is the `Key` of the old numbering.

**5. Text stands where the theory compares trees.** `identity::renamed` reads the printed text of a body
character by character to rename its names. The roll prints two links and compares strings with holes.
`stores.rs` parses sums back from text. Each is a second reader of the grammar.

**6. Identity by address.** `Name` is interned in a table of the process, and is equal and hashed by its
address. Subroutines and bodies are memo keys by `Arc::as_ptr`. So the order of any map of names differs from one
process to the next, and each place that turns a map into an order has to sort (note 14 is one that does not).
For a prover an address is not a value at all.

**7. Hidden state in the pure parts.** The decision procedure counts its steps in a thread-local and keeps a
memo of the process. `Body` has twelve lazy fields and a map behind a lock. `Expression` has thread-locals for
its drop. None of it changes an answer, and all of it stands between the code and any tool that reads Rust as
functions.

**8. Entry points are named for the design that is gone.** `normalize_body` is the writer of today.
`canonicalize_identity(body, cluster, colors)` ignores `cluster`. Three entry points return what they were given.
The plan counts 561 places that still pass `structural`.

### The layout the theory suggests

```text
ops/          the one table: name, kind, read as, columns, what it needs. Held to proofs/ops.json by a test
term/         the core: literal, leaf, sum, product, maximum, quotient, call. expand(operation) gives a term
model/        field (numbers modulo the prime), value (the laws), maxima (the table), typed (the table of
              conversions), tests (answers of a run), exact (the number beside a hash, as a fraction)
table/        the kernel as read: its stores, the marks of its loads, and cell -> value on demand, with a memo
fingerprint/  sample (corners, trips), runs (the fixed list, sizes, draws), labels (rounds, the least), key
walk/         graph (Node), walk (the pairing and the matching of names), index (two indices the same, by decide)
decide/       sum, omega, formula: on plain data. The reader from an Expression stands outside
writer/       steps (loops, out of a loop, roll, name, choice, order), behind (loads behind stores), check
store/        key (the exact hash of a body), enter, lookup
ir/           statement, body, expr, text, protocol: as today
kernel/       the optimizer of a Kernel IR body: outside the theory
```

Each directory under `model/`, `table/`, `walk/` and `decide/` is one Lean file or a few, and takes no `Body`,
no `Expression` and no `Name`. That is what makes them testable against their theorem, and later provable.

## 4. Code-proving tools

The state of each tool was looked up on the web on 2026-12-28 by a helper. A second fetch confirmed the points
marked *confirmed*. The rest has one source and was not opened again.

### What the crate looks like to a tool

Safe Rust, about 31,000 lines. Trees of `Arc` (about 290 uses), names interned in a global table and compared by
address, `HashMap` and `BTreeMap` throughout, about 110 callbacks passed as `&dyn Fn` or `&mut dyn`, no
`Box<dyn>`, floats in literals and in the fingerprint's values, thread-locals and two caches of the process, and
`blake3`. The pyo3 layer is a crate of its own, so nothing here depends on Python.

### Rust to Lean: Aeneas and Charon

- **What it is.** Charon reads a crate's MIR and Aeneas writes a pure Lean 4 function for each Rust function. A
  theorem then relates that function to a definition written by hand. This is the only route on which the
  existing proofs can be stated about the real code.
- **State.** Active, with nightly builds and no release (*confirmed*). Its Lean library pins Lean
  `v4.38.0-rc2` and Mathlib at the same tag (*confirmed*). The proofs here pin `v4.37.1`. One project has one
  Mathlib, so the proofs would move to Aeneas's pin and follow it.
- **The subset.** The README lists: no `return` inside nested loops, no `break` to an outer loop, no unsafe, no
  concurrency (*confirmed*). Floats are not supported: issue 828 is open (*confirmed*). By one probe of December
  2026: `Vec`, slices, generics, traits, `for` over ranges and `while` are modelled; closures extract; `Arc`,
  `HashMap`, `BTreeMap`, `String`, `RefCell` and iterator adapters extract only as axioms to be modelled by
  hand; a call through `dyn` is an error. Crates outside the workspace are opaque.
- **Fit.** The crate as it stands: no. `Expression`, `Body` and `Name` each hold something it refuses or leaves
  opaque. What fits is a part cut out so that it takes plain data: integers, arrays, `Vec`, enums that own
  their children.
- **Cost, from one reported case.** A cryptographic library of 16,700 lines of Rust took 207,000 lines of proofs
  written by hand or by agents, about twelve to one. A first target of 150 lines would be some thousands of
  lines of Lean. Not confirmed, and that code was integer arithmetic, which is the easy kind.
- **hax.** Since its version 0.4 its Lean backend is Charon and Aeneas, so the subset is the same. It adds
  contracts written in Rust. It gives nothing here that Aeneas alone does not (one source).

### Deductive verifiers: Creusot, Verus, Prusti

- **Creusot** 0.16 (*confirmed*) proves contracts written in Rust attributes, through Why3. It handles closures,
  iterators and ghost code. Floats and std maps were not confirmed.
- **Verus** has weekly releases. It supports `Arc`, `Vec` and its own maps; floats, iterators and `dyn` in part;
  no `RefCell`. Code has to stand inside its macro and use its library types, which is an intrusive rewrite.
- **Prusti** has had no stable release since early 2024. Not a choice.
- **Fit.** Each would have the theory stated a second time, in its own logic, with nothing that ties that
  statement to the Lean one. A drift between the two would be silent, which is the fault this work is meant to
  remove. I would not use them for the theory. For "this function does not panic" Kani is cheaper.

### Bounded model checking: Kani

- **State.** 0.69 (*confirmed*). It runs the real code, floats included, with library functions such as `sqrt`
  over-approximated. Contracts for loops are experimental. It has an experimental path that writes Charon's
  format for Aeneas (*confirmed* in the notes of the release).
- **Fit.** No restructuring. It proves a property for every input up to a bound, which suits small functions on
  numbers and is weak on maps and deep trees.
- **First targets.** Freedom from overflow and panic, for all inputs: `whole_numbers` (the unchecked `i64` sum
  and product of note 6), `DType::wrapped`, `embedded` (a float into the field), and `Sum::plus`, `Sum::with` and
  the three unchecked `i128` steps of `feasible`. And `reduce(x) == x % P` for every `x` below `2^122`, though a
  128-bit product can be slow for its solver; that is to be tried, not promised.

### Tests driven by the Lean statements: proptest, bolero, and Lean as the judge

This is the cheapest tie, and it reaches the whole crate today.

- **A judge in Lean exists already.** `proofs/NormalForm/Check.lean` builds a program that reads a kernel as JSON
  and prints its table as `Meaning.lean` defines it. `tests/compiler/forms/test_lean_agrees.py` holds a Python
  model to it and skips where `proofs/` is absent, as on this branch. It does not ask the Rust code anything. By
  `uniqueness_by_laws`, two kernels of the small opset are one exactly where their tables are equal. So the
  program is a judge for "the same kernel" with no new Lean.
- **The properties, each a theorem read as a test.**

| Theorem | Property of the code |
| --- | --- |
| `one_hash`, and the fields of `Model` | For random loads and literals: the product has no order and no nesting, a multiple goes through it, the maximum laws, the three quotient laws. And it does not distribute |
| `same_fingerprint` | For a kernel and a random respelling with the same Lean table: one key. The respellers exist under `tests/compiler/forms/respell/` |
| the other way, up to a chance | For a mutation with another Lean table: another key, and once the walk is there, a no |
| `names_free`, `any_order` | The key under a renaming and under a legal reordering. `tests/cases.rs` does this with a generator of its own; under proptest a failure shrinks |
| `no_order`, `kept_moves` | The kept-cell fingerprint under another order of the loops, a loop turned, a nest in parts |
| `shrunk_same`, both ways | No group that every cell joins and the kept cells split: the report the owner asked for |
| `runs_same`, `join_says` | The laws of a choice hold in every run. Note 4 would fail this today |
| `facts`, `kept_apart` | The ten rows of the theory's table of tests for types. Note 7 would fail one |
| `whole_hash`, `digits_same` | Whole-number operations in the width of a type, against wide integers |
| `pass_iff`, `pass_twice`, `ops.json` | Each `one_result` group has one result; no `two_values` pair has one; a second pass changes nothing |
| `checked`, `run_solves` | The written body has the fingerprint of the kernel as it came, with other numbers |
| `walk_sound`, `found_itself` | A yes of the walk gives equal Lean tables under its renaming; a body is found the same as itself |

- **Tools.** proptest for the properties; bolero where one harness should also run under a fuzzer and under
  Kani. Call the Lean program as a process with JSON, as the Python test does. Lean's foreign interface is
  documented as unstable, and the one large project that links Lean into Rust tests (Cedar) reports a build that
  is hard to carry.
- **Limit.** These are tests. They find a fault where a generator reaches it, and they prove nothing.

**The proofs session's own plan for this, sent on 2026-12-28.** It fits the above and is cheaper in one point.
Its three layers:

1. *Data both sides agree on, in one checked-in file under `proofs/`.* Lean writes the file, the Lean build fails
   where the file differs from what is proved, and a crate test replays it. `ops.json` is the first. Candidates:
   the sixteen runs of sizes for a named size, and each pair under "Ruled out" as two keys that must stay two.
2. *Lean as a reference.* The proved definitions run on a few hundred small inputs, and Lean writes inputs and
   results to a checked-in file that a crate test replays. A case the Rust answers otherwise is a fault of the
   Rust or of the theory, and the file is never edited by hand. A known pair of two results is a case too. This is
   being built for the pass over expressions, and is asked for the second hash of a choice.
3. *Checks at run time:* the check of every written body, and every load behind its store.

The second layer needs no Lean where the Rust tests run, which the process does. So: replay the files in the
crate's tests, and keep the process for generated kernels in the nightly run. Two requirements it states for the
code: each piece the theory speaks of names the Lean definition it follows and the file its test replays; and what
an operation is read as is a column of its own, apart from `definition`, by which the code generator computes.

It names the pass over expressions as the one candidate for a proof of the code, once written. I would still put
the two targets below first. The pass works on expressions, and `Expression` is the type a prover takes worst
(`Arc`, interned names, floats). It becomes a target only if it is written over a term type of its own.

### Two first targets for a proof

**Target 1: the arithmetic of the values.** `fingerprint/model.rs`: `reduce`, `add`, `neg`, `sub`, `mul`,
`power`, `inverse`, then `Value::plus`, `negated`, `scaled`, `lead`, `scrambled`, `Model::times` and
`Model::over`. About 150 lines, pure, and every fingerprint rests on them.

- *The theorem it would carry:* these functions are a `Model` in the sense of `Core/Hash`: `times_comm`,
  `times_assoc`, `times_scale`, `times_one`, `over_exact`, `over_lit`, `zero_over`. Then `one_hash` and
  `same_fingerprint` hold for the values the compiler computes, and no longer for a model beside them.
- *What has to change first, in the proofs:* `Model` is stated over a module of the rationals (note 1). It needs
  a form that the words modulo the prime satisfy, for the literals that have a value there. That the prime is
  one is a known fact (`2^61 - 1` is a Mersenne prime, and Mathlib has the test for those). The scramble's `mix`
  can stay opaque: the Lean model is lawful for every choice of that function.
- *What has to change first, in the code:* the float leaves the value. The exact number becomes a fraction or a
  whole number with a power of two, in a type of its own (this also mends note 2). The table of maxima, which is
  a `HashMap`, moves to a neighbour, since `sets_lawful` takes it as given. The functions move to a module, or a
  small crate, that depends on nothing else.
- *Cost:* small in Rust, perhaps 200 lines moved and 100 new. The Lean side is the real work.
- *Not now.* The proofs session put the first condition to the owner on 2026-12-28, in its window: the statement
  on the fingerprint holds for the code's arithmetic by argument only. His answer as relayed: "Not now". So this
  target waits on that, neither planned nor ruled out, and target 2 is the first target for a proof of the code.
  The split of the values onto plain data (change 3) is still worth doing for the tests and for note 2.

**Target 2: the walk.** It is not written. It is what decides, and the only part whose yes may let one kernel run
in place of another. In Lean it is small: `Node`, `Op`, `Fits`, `meet`, `picks`, `walk` and `walkAll` all
stand in the first 180 lines of `Core/Walk`.

- *The theorem it would carry:* `walk_sound`: where the Rust walk says yes, the Lean `Alike` holds under the
  renaming it returns, and so `kernels_same`.
- *What has to change first:* nothing, if it is written to fit from the start. A graph that owns its children
  (`Vec`, no `Arc`); names as numbers; multiples as exact fractions; the guide passed as a table or a type
  parameter, not as `&dyn Fn`; the matching as a list of pairs, as in Lean; a count of steps passed in, which is
  also what its budget needs. The reader from a `Body` to the graph stands outside, and is tested, not proved.
- *Cost:* 400 to 600 lines of Rust, written once in the stricter style. It costs little more than writing it
  loosely, and leaves the proof open.

**Not a first target: the decision procedure.** `feasible` is pure but for its counter, and a wrong "empty" is
the one harmful answer in the design. But Lean has a proof for comparisons of two coordinates only
(`Difference`), and none of the Omega test. A proof of the Rust would need that proof first. Until then: the
listing test that is there, made wider by generated cases, and Kani for its arithmetic.

## 5. An ordered list of changes

Sizes are rough. "Removes" and "adds" count lines of the crate. Each change is small enough for one pull request
unless it says otherwise.

### First: what makes later proving possible

| # | Change | Removes or adds | Depends on |
| --- | --- | --- | --- |
| 1 | Bring `proofs/` to the branch. Add a test that holds `OperationInfo` to `proofs/ops.json`: names, columns, readings. It will be red on note 15, and that list is the work of change 2 | adds about 100, in tests | nothing |
| 2 | One table of operations, read from `proofs/ops.json` or held to it. Add the kind, the reading as a column apart from `definition`, "holds an operand once" and what a row needs; drop `cluster` and `rounds`. Then the fingerprint expands an operation through its reading in place of its own match | removes about 150 in `run.rs`, adds about 150 in the table | 1 |
| 3 | Split the fingerprint's values into parts on plain data: the field, the value, the table of maxima, the exact number as a fraction. Mends note 2 | moves about 250, adds about 150 | nothing |
| 4 | Types by a table from (type, hash), not a mark. Add the whole types that a float type has. Mends note 7 | about 150 changed | 3 |
| 5 | The run on demand: the marks of the loads from one pass over indices, then cell to value with a memo. Removes the repeated passes, `Reads` at each operation, `Run::order`, and the limit as a reason to switch. The dependence follows the laws (note 9) | removes about 500, adds about 600. The largest change here | 3 |
| 6 | The decision procedure on plain data: `Sum`, `feasible`, `satisfiable` in a module with the count of steps passed in and the three unchecked steps checked. The reader from an `Expression` and the memo stay outside | moves about 400, changes about 50 | nothing |
| 7 | Property tests from the Lean statements (the table in section 4); a replay of each file of cases that Lean writes; and the Lean program as the judge of "the same kernel" for generated kernels | adds about 600, in tests | 1; the full list needs 2 to 5 |

### Then: what the decision of 2026-12-28 removes

| # | Change | Removes or adds | Depends on |
| --- | --- | --- | --- |
| 8 | Decide the arms not taken (note 4): take the set out, or put the second hash in its place once it is proved on a branch. The owner's and the proofs session's call | removes about 60, or changes about 150 | nothing |
| 9 | Delete what has no caller: `levels.rs`, `names.rs`, `stores.rs` but `solve` and `solved`, the dead branch of `order.rs`, the test-only helpers, the six bindings | removes about 2,000 | the owner's word, given on 2026-12-28 |
| 10 | Rewrite the tests that hold one text: the two lists and the ratchet around them. A form case holds a key, and a written body its own fingerprint and its answers | removes about 950 lines of lists; many tests change | the owner's confirmation, as the plan says |
| 11 | Drop the `cluster` argument, `structural`, and the `cluster` column with `OP_CLUSTERS` | a mechanical change: the plan counts 561 places; the word `structural` stands 443 times in 149 files at `87efabc80` | nothing |
| 12 | A Pure IR lambda is told by a fingerprint (decided 2026-12-28): its results in the place of stored cells, its parameters seeded by their place. Then `numbering/values.rs`, `block.rs`, the ordering half of `canonical.rs`, `definitions.rs` and `commuting_runs` go, and `fuse.rs::alike` is mended | removes about 2,150; adds about 150 | 14: the owner's word is "Wait for the walk" |
| 13 | The roll takes the first run in the order of the input, from a list and not from a map by address (note 14) | about 30 changed | nothing |

### Then: what the theory has and the code does not

| # | Change | Removes or adds | Depends on |
| --- | --- | --- | --- |
| 14 | The walk, on its own graph, written to fit a prover (target 2). With the log of refused pairs | adds 400 to 600 | 2, 6 |
| 15 | The store and the lookup: text, then types and shapes, then the fingerprint, then the walk; a match takes the key of the stored body | adds about 300 | 14 |
| 16 | Named sizes and the fixed list of 16 runs, with the draws of whole numbers as advised (note 6) | adds about 300 | 5 |
| 17 | The kept cells, second stage: corners of all stores of a buffer together, a loop cut where a test on its trip turns, a refusal that follows the set, kept cells always | adds about 400, removes `kept_cells_told` | 5 |
| 18 | The check of a written body in every compile, on a sample of cells with numbers of its own | adds about 150 | 5, 17 |
| 19 | A store under a test adds the load of its cell (note 5); a ternary and a `where` treated alike | about 50 changed | 8 |
| 20 | The pass over the table: expand, spell, write back, each rule checked by the hash. It replaces the local rules for values. The rules for whole numbers under ranges stay as a step of their own, with their conditions | new code, about 600; removes part of `expr/simplify.rs` | 2 |
| 21 | The start of a maximum by the type, with the proofs, the table and the form cases in one step | small in code, wide in tests | the proofs |
| 22 | Infinities, windows, a float cut to a whole number: each as its method arrives | each about 100 | 3, 4 |

### Then: proofs of the code

| # | Change | Removes or adds | Depends on |
| --- | --- | --- | --- |
| 23 | Kani on the small arithmetic: no overflow and no panic in `whole_numbers`, `wrapped`, `embedded`, `Sum` | adds about 150 of harnesses | 6 for `Sum` |
| 24 | Aeneas on target 1: the proofs move to Aeneas's Lean pin; `Model` gets a form the words satisfy; the extracted arithmetic is shown to be one | Lean work, some thousands of lines | 3, and the owner's word: on the form of `Model` he said "Not now" |
| 25 | Aeneas on target 2: the extracted walk refines the Lean `walk` | Lean work | 14, 24 for the tool set up |

### What I would do first

Changes 1, 3 and 7. They need no decision, they remove nothing, and they turn three of the findings above (the
table, the float beside a hash, the laws of a choice) from readings into red tests. Change 5 is the one that
moves the shape of the code to the shape of the theory, and the rest of the third group waits on it.

## What this report does not settle

- No example was run. Notes 2, 4, 5, 7 and 14 are readings of the code and should each become a test first.
- Whether `Run::order` (a name by value) has a statement in Lean: I found none and did not ask.
- The performance of Kani on this code, and the size of a proof with Aeneas: estimates from other people's work.
- The line counts of section 2 are from one survey with `rg` for callers. A caller through `getattr` in Python
  would be missed.
- What the design needs from the proofs and does not have, sent to the proofs session with this report: `Model`
  in a form that words modulo a prime satisfy (before change 24); the second hash of a choice on a branch (change
  8); the sixteen runs of sizes as a file (change 16); the pairs under "Ruled out" and the tables of tests for a
  program as files of cases (change 7); and whether a name read ahead of its binding has a statement.
