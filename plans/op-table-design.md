# One model of an operation: audit and design

Asked by the owner on 2026-12-28: "Run an agent to audit and come up with the best design. Changing the current is
fine, as long as the new design is cleaner." An agent read every place in Rust and Python that says what an
operation is, and held them to `proofs/ops.json`. This file has its audit and design, and under "Checked and
changed" what the session that started it verified and where it disagrees. No code was changed.

**How it was checked.** The agent read the code at `b249d25ad`. It also built a small program outside the
repository that links `emmy-ir` and replays the newer `ops.json` of the proofs session's notes. "Ran" below means
that program. No test suite was run.

## Overtaken in part: a compact opset in Loop IR (the owner, 2026-12-29)

His words in the proofs session's window, relayed: "Yes, design the compact opset, make a plan and once it is
ready, let the solver fixes rework the compiler to use the compact opset in Loop IR. Below it is free to use
expanded opset, whatever makes sense for the hardware." He was read the table first: 100 operations, 4 with
algebra under 9 names, 38 that are a text over others, 53 opaque.

The Lean session that built the table of operations is writing the design and the plan (`opset/compact.md` and
`opset/compact-plan.md` in the proofs session's notes, to come). It reads this file and the two steps already
built, says what stands and what the compact set replaces, and ends with one plan. So this file is the record of
the audit and of the decisions, and its order of steps is no longer the plan.

**What the compact set changes in this design.** Here every reader expands an operation through a column of the
table, `reads`. With a compact opset in Loop IR there is nothing to expand there: a kernel holds the four heads
and functions with no law, and the text of an operation is used twice, once where a composite is written out on
the way into Loop IR and once where it is recognised again below it. That is fewer concepts than this design.

**Sent to the proofs session for the new design to keep.** The owner's decisions on the table: `exp` stays
opaque; `fmax` and `fmin` are second names of `maximum` and `minimum`; the host's maximum follows the card at a
NaN; the start of a fold is the lowest finite number of its accumulator's type and no column; the table of
clusters is gone. And the conditions under which a composite may be written out in Loop IR, listed in that
message: its type, a reduction by a minimum, whole numbers and indices, and a test of a choice.

## The verdict

Keep one Rust table and the Python trait class, and redesign the row. One column, what the operation is read as,
takes the place of four of today's columns. Second names of an operation stop being rows. Python loses most of its
own tables. `ops.json` is held by a test and generates nothing. The estimate is about 540 fewer lines in `crates/`
and `emmy/`.

## What the audit found

**The fingerprint against `ops.json` (ran).** Only 57 of the 132 groups of texts that are one value get one
fingerprint today. All 11 pairs that are two values stay apart. 2 of the 16 pairs with two results are joined:
nested `^` on whole numbers, which a run computes, and "not of and", which a run answers.

**Where an operation is stated.** Paths: `I` is `crates/emmy-ir/src`, `X` is `crates/emmy-ptx/src/lower`, `C` is
`emmy/compiler`. Line counts are rough.

| Place | What it states | Lines | From one table? |
| --- | --- | ---: | --- |
| `I/elementwise.rs:39-218` | the table | 180 | it is the table |
| `I/fingerprint/run.rs:724-790, 831, 857-879` | laws, which operations round nothing | 90 | yes, but the six heads and the tests |
| `run.rs:1123, 1338, 1386, 1403` | folds | 25 | in part |
| `run.rs:1498-1541` | values on whole numbers, exact values at a literal | 44 | the first, yes |
| `I/expr/mod.rs:167-275` `apply_binop` | values on `i64` and `f64` | 108 | the `i64` half |
| `I/expr/mod.rs:1273-1431`, `simplify.rs:687-732, 861-914`, `axis.rs:242` | ranges of whole numbers | 250 | no |
| `quasi_affine.rs:138-152`, `presburger.rs:237-270, 344-367`, `polyhedron.rs:109`, `X/int.rs:117` | readers of an index | 90 | no |
| `I/normalize/canonical.rs:248-360` | the form of a sum | 110 | reads the table already |
| `I/dtype.rs:112-140`, `types.rs:88, 288` | type rules | 35 | `integer` is read; the rest stay |
| `X/value.rs:69-83` | which operations round nothing, a second time | 15 | yes |
| `X/value.rs`, `int.rs:415-487`, `math.rs:786-805` | which instruction | 250 | no |
| `X/int.rs:490-506` | values on whole numbers, a third time | 16 | yes |
| `crates/emmy-pure/src/readings.rs:79-92` | a Rust copy of Python's `reduce_canon` and `distributes_over` | 14 | yes |
| `C/ir/elementwise.py` | 12 tables or views, 10 properties | 368 | mostly |
| `C/ir/loop/render.py:117-215`, `runner.py:49-66` | C++ spellings | 115 | about half |
| `C/backend/cpu/codegen.py:33, 480-535` | the start of a fold, 8 composites | 60 | yes |
| `C/backend/torch_ref.py:156-208` | reference values | 52 | no: independent on purpose |
| the frontend passes `020`, `025`, `030`, `160`, `170` | definitions of composites as graph code | 294 | yes |
| `tests/compiler/forms/unroll.py:160-242` | the laws, independently | 80 | keep as a second opinion |

Columns with no use: `rounds` has no reader. `cluster` is only exported to Python. `neutral` is read through
`seed()` and "is there one" alone.

**Two places that disagree.**

1. **A wrong value.** `3.5 % 2.0` folds to `1` and the table's own `eval` says `1.5`. `-0.5 // 1.0` folds to `0`
   and `eval` says `-1` (ran). `apply_binop` cuts a float to a whole number first.
2. `fmax` and `fmin`: `reduce_canon` reads them as `maximum` and `minimum`, in Python and in `emmy-pure`. The
   table says not commutative, no neutral element, not selecting.
3. `bitwise_and`, `bitwise_or`, `bitwise_xor` are commutative in `ops.json` and not in the table.
4. A maximum starts from `-inf` in the CPU generator and from `-1e30` everywhere else.
5. "Rounds nothing" has `relu` and `fmax` in `emmy-ptx` and not in the fingerprint.
6. `silu` at `f16` is computed at `f32` and rounded once. `softplus`, `gelu` and `gelu_tanh` are computed at the
   output type, so an `f16` one rounds at each step. What `ops.json` says they need says otherwise.
7. `softplus` is `log1p` in `eval` and the CPU generator, and `log(1 + …)` in the frontend and `ops.json`.
8. The CPU generator knows `power`, and the tracer emits `pow`, so `pow` has no code there.
9. `sum`, `sub`, `prod` and `amax` are rows with no `eval` and no rule in the code generator.

## The design

**A row.** Eight columns where there are twelve.

```rust
pub enum Reads {
    Sum, Difference, Negation, Product, Quotient, Maximum,   // the heads: laws the evaluator has
    Text(&'static str),          // read as this expression of other operations
    Definition(&'static str),    // read as this, and computed by it
    AtLiteral(fn(f64) -> Option<(&'static str, f64)>),   // by a literal last operand; else opaque
    Opaque,                      // the default: a function with no law
}

pub struct OperationInfo {
    reads: Reads,
    needs: Needs,                // Nothing | Wide | Whole | Truth: what the reading asks of its operands
    commutative: bool,
    associative: bool,
    neutral: Option<f64>,
    integer: bool,
    eval: Eval,
    infix: Option<(&'static str, u8)>,
}
```

**Registration** stays the one list in `elementwise.rs`:

```rust
Add     = "add"     { reads: Sum, commutative: true, associative: true, neutral: Some(0.0), integer: true, eval: …, infix: Some(("+", 5)) },
Maximum = "maximum" { reads: Maximum, commutative: true, associative: true, neutral: Some(NEG_INFINITY), integer: true, eval: … },
Minimum = "minimum" { reads: Text("-maximum(-x, -y)"), commutative: true, associative: true, neutral: Some(INFINITY), integer: true, eval: … },
Abs     = "abs"     { reads: Text("maximum(x, -x)"), integer: true, eval: … },
Silu    = "silu"    { reads: Definition("x / (1.0 + exp(-x))"), needs: Wide },
Exp     = "exp"     { eval: … },
Pow     = "pow"     { reads: AtLiteral(power), eval: … },    // 2: "x * x"; 3; 0.5: "sqrt(x)"; -0.5: "rsqrt(x)"
Less    = "less"    { infix: Some(("<", 4)) },
Greater = "greater" { reads: Text("y < x"), infix: Some((">", 4)) },
// ALIASES: ("sum", Add), ("prod", Multiply), ("amax", Maximum), ("absolute", Abs), ("power", Pow), …
```

**What the one column takes in.**

- `affine`: its five roles are the first five heads.
- `copies`: an operation that returns its operand reads as `Text("x")`.
- `definition`: a text that is both read and computed is written once, as `Definition`. A text that is only read,
  as the one of `minimum`, is a `Text`, and the code generator never sees it.
- `cluster` and `rounds` go.
- "Holds an operand once" gets no column. Nothing would read it: the evaluator of a maximum has that law, and a
  text has what its expansion has.

**Second names are no rows.** `ElementwiseOp::new` resolves four today. With `sum`, `sub`, `prod`, `amax`,
`absolute`, `fabs`, `true_divide`, `mod`, `power`, `round` and `positive` resolved there too, 89 rows become about
76, and both copies of `reduce_canon` go. `fmax` and `fmin` join them, by the owner's word.

**An unknown name stays** `ElementwiseOp::Other`, with one meaning: a function only a code generator knows, always
opaque. The six conversions of the packed float types work so and need no row.

**What a reader calls.** The texts are parsed once.

```rust
fn reads_as(self, last: Option<f64>, at: Option<DType>) -> Option<&'static Expression>;
    // None: a head, an opaque operation, or a need that is not known to hold
fn computed_as(self) -> Option<&'static Expression>;      // a Definition only
fn rounds_nothing(self) -> bool;                          // from the reading
fn on_whole(self, operands: &[i64]) -> Result<Option<i64>>;   // the one evaluator on whole numbers
fn evaluate_f32(self, operands: &[f32]) -> Option<f32>;   // a Definition is evaluated by its text
```

| Reader | Afterwards |
| --- | --- |
| The fingerprint | Matches the heads and the tests. Else it evaluates `reads_as` with the operands bound. Else opaque. Its arms for a square, a minimum and "rounds nothing" go |
| The simplifier of today | `on_whole` and `evaluate_f32` for literals. Nothing else changes |
| The proved pass, later | `reads_as` by substitution, then it spells |
| The walk | The same `reads_as` |
| The readers of an index | Unchanged: they match a few names of whole-number operations |
| The type rules | `integer`, and whether it is a comparison. `promote` stays in `dtype.rs` |
| `emmy-ptx` | Its instruction first, then `computed_as`. `rounds_nothing` and `on_whole` replace two copies |
| The Python traits | One exported row an operation, read by `ElementwiseImpl` |
| The host runner | One call by name, with a map of C++ names |
| The torch reference | Unchanged but for the second names |
| The frontend decompositions | One rule that writes `computed_as` as graph nodes at `f32`, and `pow` through `reads_as` |

**What Python keeps:** the numpy callables of the primitives and the packed types, the arity of what numpy does not
know, the decode map, and the two scheduling traits `semiring_product` and `distributes_over`. The table of reduce
spellings goes: numpy's own `ufunc.reduce` and `accumulate` gave the same values and types as `np.sum`,
`np.cumsum` and the rest on `u8`, `bool` and `f16` (ran).

**`ops.json` is held by a test.** A crate test finds each row of the file by `ElementwiseOp::new(name)`, which
checks the second names on the way. It compares the two readings after expanding both, then the columns of laws,
then replays the lists of cases through the fingerprint. Generating the table from the file would be a second
mechanism beside the list, since the file has no `eval`, no infix and no type rule.

**What stays outside the table.** Facts of whole numbers under ranges, which depend on the ranges. The scheduling
traits, since the theory has no law that a product goes through a sum. Which instruction, native `f16`, cost and
the fast forms, which are facts of a card. The exact values at a literal (`exp(0)`), six lines in the fingerprint.

## Why it is cleaner

| | Before | After |
| --- | ---: | ---: |
| Columns of a row | 12 | 8 |
| Rows | 89 | about 76 |
| Tables in `elementwise.py` | 12 | 3 |
| Tables the crate exports to Python | 6 | 2 |
| Copies of "second name to first" | 3 | 1 |
| Evaluators on whole numbers, outside tests | 3 | 1 |
| Files that define a composite | 8 | 1, and the torch reference |

Lines, as estimated by the agent: about 810 removed and 270 added in `crates/` and `emmy/`. The largest parts are
`elementwise.py` (215 removed, 15 added), the five decomposition passes made one (294 removed, 85 added), and the
fingerprint (65 removed, 20 added). Tests lose about 180.

Not changed: the list and its macro, the Python trait class, `Operation` and `ElementwiseOp`, `promote`, the
readers of an index, the torch reference.

## The order, one pull request each

1. **Red tests.** Bring `proofs/ops.json` to the branch. Add the check of the rows and the replay of the cases,
   with today's differences as strict expected failures. Add cases for `3.5 % 2.0` and `-0.5 // 1.0`. Removes
   nothing.
2. **One evaluator on whole numbers, and the float `%` and `//` mended.** Removes `whole_numbers` in the
   fingerprint and the copy in `emmy-ptx`.
3. **Second names resolved at construction.** Removes about 13 rows, both `reduce_canon`, the reduce spellings.
   Two traps: whether a name is an elementwise operation has to be asked before the alias is applied, or a traced
   `prod` reduction becomes a multiply; and 152 places in the stored files spell `amax`, which a restamp rewrites.
4. **The dead columns.** `cluster` with the `structural` argument, `rounds`, the six exports.
5. **`reads` and `needs: Wide`, and the fingerprint reads them.** Removes `affine`, `copies`, `selecting`,
   `definition` and two lists of what rounds nothing. The expected failures of step 1 turn green. Fingerprints
   move here. Needs 3 and 4.
6. **One rule for the decompositions.** Removes five passes and the CPU generator's composites. `gelu` and
   `softplus` at `f16` change value and kernel, so it needs a restamp and a record run. Needs 5.
7. **`needs: Whole` and `Truth`,** with the rows for the shifts and masks, in the pull request that brings the
   proved pass. Nothing reads them before, since a run computes whole numbers.

## Built so far

**Step 1, the red tests** (`6ed85c46e` on `prototype/subroutine-three-steps`, by the building session; seen on the
remote, not run here). `crates/emmy-ir/tests/ops.rs` reads `proofs/ops.json` as on `main` after #1842: 100 rows,
129 groups of one result, 11 pairs of two results, 21 pairs of two values. It finds each row by
`ElementwiseOp::new(name)` and compares the columns of laws, the neutral element of a sum and a product, and the
reading. It replays the groups of one result through the fingerprint, and the pairs of two values through the
fingerprint and the simplifier. What differs today is one checked-in list, `ops_not_yet.txt`, a line a row or a
case: a line that differs no more fails until it is taken out, and a difference not on the list fails.

| What the test finds | |
| --- | ---: |
| Rows that differ, of 100 | 49 |
| of them in the reading alone | 44 |
| Groups of one result that do not get one key, of 129 | 76 |
| Pairs of two values that get one key, of 21 | 0 |
| Pairs of two values the simplifier writes as one text | 2 |
| Pairs of two results that get one key, of 11 | 0 |

The other five rows: the three bitwise operations (commutative in the file), and `fmax` and `fmin` until step 3.
The two pairs the simplifier joins are `3.5 % 2.0` and `-0.5 // 1.0`, the wrong fold that step 2 mends; they are
the file's own cases now. The steps are commits on the prototype branch and no pull requests against `main`,
since the fingerprint exists only there.

**Of step 4,** the `cluster` column, `OP_CLUSTERS`, `cluster_representative` and the `structural` argument are
gone already (`918adbb2f`).

## Checked and changed by the session that started the agent

**Verified by reading.** The wrong value is real: `Num::as_int` cuts a finite float toward nought, and the
remainder and the floor quotient call it (`expr/mod.rs:45`, `:239-242`). `ALIASES` holds four second names today
(`elementwise.rs:213`).

**Changed against the agent's report: the start of a fold is no column.** The agent proposed `start` in place of
`neutral`, with `-1e30` for a maximum, and `-1e30` everywhere. That goes against a decision of the owner: a
maximum over a loop starts from the lowest finite number of its accumulator's type. The start depends on the
type, so the row keeps the neutral element (`-inf` for a maximum) and the start is computed from it and the type,
as Python's `seed(dtype)` already does. `SEED_BOUND` goes with the step that builds that decision.

**Kept as a column until shown equal: `selecting`.** The agent derives it as "associative and rounds nothing".
That would also call the logical "and" and "or" selecting, which they are not today. Derive it only if the set
comes out as it is.

**A departure from what the proofs session asked, to be ruled on.** It asked that what an operation is read as be
a column apart from `definition`. `Definition` writes one text for both, where the two are the same text. The
rule holds in effect: a text that is only read is never computed. It fails for an operation that needs two
different texts, and none does today.

## Answers from the proofs session (2026-12-28)

Asked four things. It answered two as facts and sent two to the Lean session that owns the table.

- **Which `ops.json`: the one on `main`.** Since #1824 and #1827 it is the newer one. Checked at `85b3be747`: 101
  rows, 16 rules, 132 groups of one result, 16 pairs of two results, 11 pairs of two values, 26 rows with a need.
  A branch of the compiler brings in `main` and nothing from the notes. The audit's counts above were taken on
  the same content.
- **The file will move once more.** `pow` with a literal exponent becomes opaque but where the frontend really
  expands it: the compiler keeps the power function for `pow(x, 3)`, up to ten roundings from `x * x * x`. Every
  other row with a text is being checked against compiled output for the same fault. So the row of `pow` in "The
  design" above follows the file as it comes out, and the crate test is written so that a changed row shows as one
  failing row.
- **A column for rounding: none today, one planned.** It comes from other work: two theories of rounding error, a
  strict one and one for FAST_MATH, ending in a checked-in file with a row for each rewriting and a column for
  each theory. Until that is on `main`, keeping the crate's `rounds` column is right. So `rounds` stays, against
  "What the one column takes in" above.
- **A fact for the design, corrected by the proofs session the same day.** Loop IR computes a float operation at
  `f16` only where every operand and the result are `f16`. A square of an `f16` value is `f32`, and `f16` operands
  under a wider declared result are computed at `f32`. Whole operands stay whole but for a quotient or beside a
  float literal, which are `f32`. All else is `f32`, and nothing is computed at `f64` or `bf16`. Its first wording
  ("when every operand is `f16`") was wrong. This is #1840: stated in Lean and read off the compiler, not proved
  of it.
- **One text for "read as" and "computed by": not answered, sent on.** Its own view: the design keeps the rule,
  since a `Text` never reaches the code generator. The rule behind the rule, learnt from `pow(x, 3)`: a text may
  stand for an operation only if the operation is computed by it, or if it takes the same roundings. `Definition`
  is the first case and `Text` the second. A `Text` whose roundings differ from the operation's is the fault to
  guard against.
- **`fmax` and `fmin`: not answered, and not the proofs' to answer.** "A loaded value is finite" does not give "no
  operand is a NaN": a computed value can be one, as `sqrt(x)` at `x = -1`. If the code generator emits one
  instruction for `fmax` and `maximum`, they are one operation as computed, and it is the host's fold of
  `maximum` that differs from the card. That is a disagreement inside the compiler, and the owner's.

## What the proofs will reconcile with this design

The owner to the proofs session, 2026-12-28: "Once proven, reconcile with Lean to Rust". When the pieces now in
flight are on `main`, it sends one message that lists what the proofs then hold and where this design and the
report differ. What it says is coming, and where it lands here:

- *The table.* `pow` with a literal exponent opaque but where the frontend expands it; three rows restated at the
  widths Loop IR computes at; the answer on one column with two kinds of text. Each is a row or a column of "The
  design" above, and the row check of step 1 is where a difference shows.
- *The type an operation computes at* (the pull request on the model of rounding, #1840): whole operands stay
  whole but for a quotient or beside a float literal; `f16` only where every operand and the result are `f16`;
  `f32` for all else; nothing at `f64` or `bf16`. It is stated in Lean and read off the compiler, not proved of
  it. So it is what `needs: Wide` and the argument `at` of `reads_as` have to mean, and a crate test is where it
  is held. `promote` in `dtype.rs` is the code it describes.
- *Two theories of rounding error,* strict and for FAST_MATH, with a file that has a row for each rewriting and a
  column for each theory. This is the rounding column; the crate's `rounds` waits for it.
- *Files of pairs a crate test replays:* `proofs/choices.json`, `proofs/stretches.json`, `proofs/one_or_two.loop`,
  `proofs/sizes.json`, `proofs/ops.json`. Step 1 adds the last to a replay the building session has for the first
  three.

**`fmax` and `fmin` are second names of `maximum` and `minimum`: settled by the owner on 2026-12-28.** He had
given two answers that day, "Keep them apart" in this session's window and "Make fmax and fmin second names of
maximum and minimum" in the proofs session's. Asked which holds, he said: "Make them one". What it rests on, read
in the code and in the PTX manual (ISA 9.5, sections on `min` and `max`):

- The code generator emits the plain `max` for `maximum`, `amax` and `fmax`, and the plain `min` for `minimum`
  and `fmin` (`emmy-ptx/src/lower/value.rs:442-446`, `mod.rs:1072-1073`, `print.rs:115-116`). It never emits
  `max.NaN`. On the AMD path it emits `maxnum`.
- The plain `max` gives the other operand where one is a NaN, and a NaN where both are. That is `fmax`.
- So the card runs `fmax` for all of them, and the fold that disagrees with the card is the host's `maximum`: its
  `eval` in the table gives a NaN where either operand is one (`elementwise.rs:132-133`), as numpy's and
  torch's `maximum` do.

What follows: the two rows go, here and in `ops.json`; the one row's host value has to be what the card
computes, the other operand at one NaN; and where the compiler reads `maximum` through numpy or torch on a host,
the same holds. That last point changes what a host run and a constant fold say at a NaN, so it was put to the
owner apart from the names. **His answer, the same day: "Follow the card".** So the host's value of `maximum` and
`minimum` is the other operand where one is a NaN, and a NaN where both are. Owed before it is built for `f16`:
the half-precision text of the manual, which was not read.

## Answers from the Lean session that owns the table (2026-12-28, its pull request #1842, building)

Relayed by the proofs session. Its note is "One table of operations: three answers" in `opset/for-the-normalizer.md`
of the proofs session's notes.

- **One column with two kinds of text is enough.** `Definition` is the text an operation is computed by. `Text` is
  a reading that takes the same roundings and never reaches the code generator. So step 5 builds `reads` as
  designed, and `definition` goes into it.
- **`fmax` and `fmin` stay in `ops.json` as name rows,** as `amax` does: the text of the first name and no need.
  A crate test that finds each row by its name then checks the second name too. So the rows stay in the file, their
  need goes, and they are no rows of the crate's list.
- **What "Follow the card" does to the laws, proved in the model with infinities.** The laws of the head hold with
  a NaN among the operands: no order, no nesting, a repeated operand counts once. But **`-inf` is not neutral at
  a NaN**: `max(-inf, x)` is `x` only where `x` is a number, and at a NaN the card gives `-inf`. The law in Lean
  now asks for a number.
- **Three more pairs are two values,** since they differ where `a` is a NaN: `max(a, min(a, b))` against `a`, a
  clamp in its two orders, and `relu(a)` against `a - min(a, 0)`. The file has 11 pairs of two results and 21 of
  two values after that pull request.

**What this changes in the design.** The `neutral` column of `maximum` and `minimum` is what a fold starts from,
and no law that a reader may use: nothing may drop `-inf`, or the start of a fold, out of a maximum unless the
other operand is known to be a number. `ops.json` never listed a neutral element for a maximum, so the row check
compares that column for a sum and a product alone. A fold over operands that are all NaN gives its start.

## Reconciled with the proofs (2026-12-28, `main` at `d71228487`)

The proofs session's reconciling message, set against this file. Checked on `main`:

- `ops.json` has 100 rows, 16 rules, 129 groups of one result, 11 pairs of two results, 21 pairs of two values.
  The message said 132 groups; that was the count before #1842, and 129 is right.
- `pow` is read as a text at the exponents 2, 0.5 and -0.5 only, each needing a stated type. `pow(x, 3)` is
  opaque. So the row of `pow` in "The design" takes three cases from the file.
- `fmax` and `amax` are name rows with the text of `maximum` and no need, as said above.
- The type an operation computes at is as corrected above. A crate test over the rows of `ops.json` that state a
  type is where the code is held to it.
- The rounding data is `proofs/rewritings.json`: a row a rewriting, not a column of the table of operations. So
  it gives the crate's `rounds` column no counterpart. The proofs session confirms: nothing in the proofs would
  read such a mark, its earlier word to keep the column rested on a guess, and whether the column goes is the
  crate's own cleanup. The building session kept it on that word alone, so it goes with step 4.
- No proof checks two things of a row, for whoever adds one: that its text is right for floats, and that its
  need holds where the row is used.

## For the owner and the proofs to rule on

| Question | Whose | The agent's recommendation |
| --- | --- | --- |
| Is Rust or `ops.json` the place of registration? | owner | Rust. A new operation is a row in each, and the test is red until they agree |
| `fmax` and `fmin` | owner | **Decided, 2026-12-28: "Make them one".** Second names of `maximum` and `minimum`, no rows of their own. See the section above for the two answers of that day and what the card computes |
| One text for "read as" and "computed by" | proofs | **Answered: yes,** one column with two kinds of text is enough |
| `gelu`, `softplus`, `gelu_tanh` at `f16`: at `f32` with one rounding, as `silu`? | owner | Yes. Otherwise what `ops.json` says they need is wrong. It changes those kernels |
| `softplus` by `log1p` or by `log(1 + …)` | owner | `log(1 + …)`: it is what kernels run today |
| The bitwise operations commutative | nobody | Yes: proved, so mend the columns |
| The `cluster` column: does it go? | owner | **Decided, 2026-12-28: "It goes".** The building session had kept it, since `plans/clean-slate.md` on its branch keeps the table for a clustered fingerprint. The column, `OP_CLUSTERS` and `cluster_representative` go |
| The `rounds` column: does it go? | the crate's own | It goes with step 4: nothing reads it, and the proofs have no counterpart and withdrew their word to keep it |
