# Proof sketch: one computation has one normal form

## The claim

Two kernels that compute the same thing have the same normal form.

More exactly, for the kernels in scope:

- **Uniqueness.** Two normal kernels with the same meaning are the same kernel, up to the names of their buffers.
- **Existence.** Every kernel has a normal kernel with the same meaning.

The claim is about the kernel written out, which is what a kernel's identity reads. Subroutines are not part of it.

Two things hold the claim. A proof, about a normal form of its own that is the easiest to prove unique. And a test,
which asks the same of the form the normalizer really writes.

## Scope

One layer of a dense Llama or Qwen3 transformer. Prefill, fixed sequence length, one float type.

Not in scope: decode with a KV cache, the embedding lookup, half precision, symbolic sizes.

## The opset

A kernel in scope is a Loop IR body built from the statements, expressions and operations below, and nothing else.
Every value is `f32`. Every index is an integer. Every size is a number.

### Statements

| Statement | Text | In scope as |
| --- | --- | --- |
| `Loop` | `for i in 0..8:` | A loop over a whole axis |
| `Loop` with a range | `for j in 0..i + 1 of 8:` | A reduce loop from zero to an index expression of outer coordinates |
| `Load` | `x = load X[i, k]` | A read of an input buffer |
| `Assign` | `v = a * b` | One value expression |
| `Accum` | `s <- add(s, v) over k` | A reduction by `add` or `maximum`, read after its loop |
| `Write` | `out[i] = v` | A store of one value to an output buffer |
| `Let` | `let f32 c = 0.0` | A literal, bound to a name |

A buffer is an input or an output, never both. Every output cell is written once. Every load is inside its buffer.

Out of scope: `Select`, `Cond`, `Call`, `Recur`, `Init`, any other `Let`, a loop with a step, and every Kernel IR
statement.

The opset holds what the normal form writes, not only what a trace gives: a constant becomes a `Let`, and `7 - i`
becomes `-i + 7`.

### Expressions

A name (`Var`), a number (`Literal`), and an operation on expressions (`Apply`).

Out of scope: `Ternary`, `Cast`, `Builtin`, `FlatIndex`.

### Operations in an index

| Operation | Example | Limit |
| --- | --- | --- |
| `+`, `-` | `i + k`, `i - 1` | Loop coordinates and integer literals |
| `*` | `4 * h + p`, `-i + 7` | By an integer literal, which may be negative |
| `/` | `i / 4` | By a positive integer literal; it floors |
| `%` | `i % 4` | By a positive integer literal |

### Operations in a value

| Class | Operations | What the proof knows of them |
| --- | --- | --- |
| Sum | `add`, `subtract`, `negative`, `multiply` by a literal | They make one sum, in affine form |
| No order, no nesting | `multiply`, `maximum` | Commutative and associative; neutral values `1` and `-inf` |
| Quotient | `divide` | By a number with an exact reciprocal it is a product, and zero over a value is zero |
| Opaque | `exp`, `rsqrt`, `silu`, `sin`, `cos` | Nothing but their operands |

These are rows of the operation table of the `emmy-ir` crate, and the classes are the properties it states. Any other
operation with no property can join the opaque row: it costs the proof nothing. A composite operation is written as
its definition: `square(x)` is `x * x`.

### What each part of the layer uses

| Part | Statements and operations |
| --- | --- |
| Linear layer | `Loop`, `Load`, `multiply`, `Accum` by `add`, `Write` |
| Residual | `add` |
| RMSNorm | `multiply` (the square), `Accum` by `add`, `multiply` by a literal, `add` of a literal, `rsqrt`, `multiply` |
| Gated MLP | `silu`, `multiply` |
| Heads, grouped keys | `/` and `%` in an index |
| RoPE | `/` and `%` by 2 in an index, `sin`, `cos`, `multiply`, `add`, `subtract` |
| Attention scores | `multiply`, `Accum` by `add`, `multiply` by a literal or `divide` |
| Causal mask | `Loop` with a range |
| Softmax | `Accum` by `maximum`, `subtract`, `exp`, `Accum` by `add`, `divide` |

## The meaning of a kernel

Sizes are numbers, so a kernel can be run on symbols. The result is one expression of the input cells for each output
cell. That table is the kernel's **meaning**.

```
for i in 0..2:
  for k in 0..3:
    a = load A[i, k]
    b = load B[k]
    p = a * b
    s <- add(s, p) over k
  out[i] = s
```

Its meaning:

```
out[0] = A[0,0]*B[0] + A[0,1]*B[1] + A[0,2]*B[2]
out[1] = A[1,0]*B[0] + A[1,1]*B[1] + A[1,2]*B[2]
```

Two kernels are **equivalent** when their meanings are equal. The meaning has no loops, no names and no order of
statements, so none of those can make two kernels differ.

An expression in the table is a **term**: a sum of atoms with number coefficients. An atom is an input cell, or an
operation applied to terms. Terms are compared by a fixed set of laws:

| Law | Example |
| --- | --- |
| A sum has no order and merges like atoms | `x + y + x` is `2*x + y` |
| A literal scale goes into a sum | `2 * (x + y)` is `2*x + 2*y` |
| `multiply` and `maximum` have no order and no nesting | `(a * b) * c` is `c * (a * b)` |
| A reduction is its operation over its trips and what it starts from | `sum over k in 0..3 of X[k]` is `X[0] + X[1] + X[2]` |
| A sum starts from zero, a `maximum` from `-1e30` | `maximum` over `X[0]` alone is `maximum(-1e30, X[0])` |
| `maximum` holds an operand once | `maximum(x, x)` is `x` |
| An operation on literals is its value | `exp(0)` is `1` |
| A quotient by a number whose reciprocal is exact, a power of two, is the product by it | `x / 4` is `0.25 * x` |
| Zero over a value is zero | `0 / y` is `0` |
| A sum that adds an infinity is that infinity | `x + -inf` is `-inf` |
| A quotient or remainder by a number is computed | `X[5 / 4]` is `X[1]` |

Nothing else is a law. A product is not multiplied out: `(a + b) * c` and `a*c + b*c` are two meanings. An operation
like `exp` is opaque, and `x / 3` stays a quotient. So "the same thing" means equal by these laws. Each law is true of
real numbers. Two of them also take a value a kernel computes to be finite: zero over a value, and a sum that adds an
infinity.

## What "normal" means

The proof has its own normal form, chosen to be the easiest one to prove unique. It does not have to be the form the
normalizer writes. The test further down holds the normalizer to the same claim on the normalizer's own form.

A normal kernel is one nest for each output buffer, with one expression inside:

1. **The loops are the dimensions of the output buffer.** An `out` of shape `(2, 4)` is written at `out[h, p]` under
   `for h in 0..2:` and `for p in 0..4:`. There is nothing to choose.
2. **The value is one expression.** No named values, so no order of statements and no placement. A sum is in affine
   form, and the operands of a `multiply` or a `maximum` stand in one fixed order.
3. **Like operands are one reduction** where some cell has more than one of them. The reduction is one loop. Its
   trips are the operands in the order of their places, and its range ends at their count.
4. **Every index and every range end has its one spelling:** a number, plus whole multiples of the quotients of one
   coordinate at a time. `i % 4` is spelled `i - 4 * (i / 4)`.

```
for h in 0..2:                                  for i in 0..8:
  for p in 0..4:                                  out[i] = load X[i / 4, i - 4 * (i / 4)]
    out[h, p] = load X[4 * h + p]
```

Splitting heads is two loops because `out` has two dimensions. Merging heads is one loop because `out` has one.

The simple form asks four things of a kernel in scope:

- The cells of an output buffer that are one computation fill a box of that buffer. Two halves of a head with two
  computations, as in RoPE, are two nests.
- An index is a sum of parts that each read one coordinate: `4 * h + p` and `i / 4`, not `(a + b) / 2`.
- A reduction has at least one trip at every cell.
- Like operands of one product are equal, as in `x * x`.

One law of the table is outside the proof: a sum that adds an infinity. The Lean opset has no infinite literal, so the law
has nothing to say there.

## The proof

The idea: **rebuild the normal kernel from the meaning alone.** If every normal kernel is the one rebuilt from its own
meaning, then two normal kernels with the same meaning are the same kernel. Each step below shows that one part of the
kernel has only one possible choice.

### Step 1. A term has one spelling

A sum is fixed by its coefficients: `2*x + y` has coefficient 2 on `x` and 1 on `y`, and no other list gives the same
sum. An operation is fixed by its operands, which are smaller terms. So by induction on depth every term has one
spelling.

This is the known result for sums joined with opaque operations.

### Step 2. An index has one spelling

This is the main lemma.

**Lemma.** Every function `f` from `0..N` to the integers is `c + b1 * x + b2 * (x / 2) + … ` up to `x / (N - 1)`, for
exactly one list of whole numbers `c, b1, b2, …`.

```
x         0  1  2  3  4  5  6  7
x % 4     0  1  2  3  0  1  2  3     =  x - 4 * (x / 4)
x / 2     0  0  1  1  2  2  3  3     =  x / 2
3 - x     3  2  1  0 -1 -2 -3 -4     =  3 - x
```

Proof idea. Take the last part, `x / (N - 1)`. It is zero at every `x` but the last, where it is one. So the values
of `f` before the last fix every other number of the list, by the same lemma for `N - 1`. Then the last value of `f`
fixes the last number. `c` is `f(0)`.

An index that reads several coordinates is a sum of parts that each read one. Each part is fixed up to its constant,
and the constants are one number.

### Step 3. The reductions are fixed

In a term, group the operands of a sum or of a `maximum` that are copies of one computation: equal once their integers
are left out. Each copy is a **place**, its row of integers. Order the copies by their places.

```
out[0] = A[0,0]*B[0] + A[0,1]*B[1] + A[0,2]*B[2]

places:  (0, 0, 0)   (0, 1, 1)   (0, 2, 2)        three copies, in this order

out[0] = sum over k in 0..3 of A[0,k]*B[k]
```

The group is one reduction of three trips. Trip `k` is the copy at position `k`, so each integer of the copy is a
function of `k`, and Step 2 gives its spelling. Nothing was chosen: the groups, the order and the count all follow
from the term.

Inner reductions are found first: two operands are copies only once the reductions inside them are found.

### Step 4. A range is a count that changes

Under the causal mask, row `i` reads keys `0..i`. In the meaning there is no mask. The row just has fewer operands:

```
out[0] = s[0,0] * v[0]
out[1] = s[1,0] * v[0] + s[1,1] * v[1]
out[2] = s[2,0] * v[0] + s[2,1] * v[1] + s[2,2] * v[2]
```

The count of copies is 1, 2, 3. It is one more integer of the row, the function `i + 1`, and Step 2 spells it. So the
rows are one reduction with the range `0..i + 1`.

A `maximum` works the same way, because `-1e30` is one of its operands. Row 0 is `maximum(-1e30, s[0,0])`, so it has two
operands and is the same computation as rows 1 and 2. A `maximum` of one operand alone is that operand, which follows
from `maximum(x, x)` being `x`.

### Step 5. The nest is fixed

The loops are the dimensions of the output buffer, so the cells of the buffer are the trips. At every cell the term,
with its reductions found, is the same tree. Each integer in the tree, an index or a count, is a function of the
coordinates around it, and Step 2 gives its spelling.

```
out[0] = sum over k in 0..3 of A[0,k]*B[k]
out[1] = sum over k in 0..3 of A[1,k]*B[k]

for i in 0..2:
  out[i] = sum over k in 0..3 of A[i,k]*B[k]
```

The first index of `A` is 0 at cell 0 and 1 at cell 1: the function `i`.

### Conclusion

Steps 1 to 5 rebuild a kernel from a meaning, with no choice left at any step. A normal kernel meets the four
conditions, and each condition forces the choice its step makes. So a normal kernel is the one rebuilt from its
meaning, and two normal kernels with one meaning are equal.

For existence, run the steps on any meaning of a kernel in scope. Each step keeps the meaning and makes its condition
hold. The result is a normal kernel with that meaning.

## The test: one table, one form

The proof says what must be true. The test asks the real normalizer whether it is. It uses only the first half of the
proof, the unroll. It never rolls back.

For a kernel `K`, write `table(K)` for its meaning, with every term in its one spelling, and `form(K)` for its normal
form written out.

| Check | Statement | A failure is |
| --- | --- | --- |
| Right answer | `table(form(K)) == table(K)` | A normal form that computes something else |
| One form | `table(K1) == table(K2)` gives `form(K1) == form(K2)` | Two forms of one computation |
| Final | `form(form(K)) == form(K)` | A form that is not final |

Example of a "one form" failure, if the normalizer has it:

```
for i in 0..4:                       for i in 0..4:
  for k in 0..8:                       for k in 0..8:
    x = load X[i, k]                     x = load X[i, k]
    s <- add(s, x) over k                y = 0.125 * x
  m = 0.125 * s                          s <- add(s, y) over k
  out[i] = m                           out[i] = s
```

Both have the table `out[i] = 0.125*X[i,0] + … + 0.125*X[i,7]`. If their forms differ, the test prints the two
kernels, the table and the two forms.

Two random kernels almost never share a table. So the kernels come from two sources, each made to collide:

- **Respelling.** Take one kernel and rewrite it in ways that keep its table. The seeds are the parts of a transformer
  layer at tiny sizes.
- **Enumeration.** List every kernel of the opset up to a small size and group them by table.

## The Lean proof

The proof is written in Lean, in `proofs/` at the root of the repository. Lean checks every step, so nobody has to
trust a proof by reading it.

| File under `proofs/NormalForm/` | Holds | Sketch |
| --- | --- | --- |
| `Opset.lean` | The kernels in scope, as a data type | The opset |
| `Meaning.lean` | Terms, the laws, and `table` | The meaning of a kernel |
| `Normal.lean` | The normal kernels: the four conditions | What "normal" means |
| `Statements.lean` | Every lemma and both theorems, stated | The proof |
| `Terms.lean` | A term has one spelling | Step 1 |
| `Index.lean` | An index has one spelling | Step 2 |
| `Roll.lean` | Reductions, ranges and the nest are fixed | Steps 3 to 5 |
| `Main.lean` | Uniqueness and existence | Conclusion |
| `Check.lean` | A program: reads a kernel and prints its table | |

**What a person reviews.** `Opset.lean`, `Meaning.lean`, `Normal.lean` and the two theorems in `Statements.lean`. A
proof about the wrong definitions proves nothing, so these four are read by eye. Everything else is checked by Lean.

**How it runs.** `make proofs` builds the project. A build that passes with no `sorry` (Lean's mark for a missing
proof) means every proof checks. A `proofs` CI job runs it when `proofs/` changes. Lean and Mathlib are not part of
`make setup`: only CI and a PR that touches the proofs need them.

**How it is tied to the normalizer.** The proof's normal form is its own, so what the normalizer writes is not held
to it. What the two share is what "one computation" means. One test holds that, and skips where Lean is not
installed: Lean's `table` and the test's `table` agree on every seed kernel and its respellings.

### The step for `AGENTS.md`

The unit that closes the proof (L7 below) adds this to the finalization gates of `AGENTS.md`, after the prior
reproduction gate, and renumbers the steps behind it:

> **Keep the proofs in sync.** `proofs/` holds the Lean proof that the kernels of its opset have one normal form: two
> of them are equal by its laws exactly when their forms are equal. Its opset and its laws are a second statement of
> what normalization may treat as one computation. A PR that gives normalization a law, takes one away, or changes a
> statement or an operation of that opset changes them in the same PR and runs `make proofs`: every proof builds, with
> no `sorry`. Where a proof no longer goes through, say in the PR body what stops it, and either fix the change or
> make the proved opset smaller in the proofs `ARCHITECTURE.md`. Never weaken a definition to make a proof pass, and
> never leave a `sorry`. The proof's normal form is its own: a change to how normalization spells a form changes
> nothing there.

The same unit adds Lean to the prerequisites as optional, `make proofs` to the make targets, and a link to the proofs
`ARCHITECTURE.md` in the README index.

## Work split

The work is cut so that each unit owns its own files. Units of one wave run in parallel.

### The contract

The test's files are under `tests/compiler/forms/`. The names and signatures below are fixed, so units can be written
against each other before they land.

| File | Holds |
| --- | --- |
| `unroll.py` | `table(body)` and `form(body)`, below |
| `layer/<part>.loop` | One seed kernel a file: lines of prose, then `# body` and the body, as the `settles/` files are. |
| `respell/<family>.py` | `RESPELLERS`: a list of functions `(body, rng) -> body or None`. `None` means the rewrite does not apply. |
| `enumerate.py` | `kernels(size) -> iterator of bodies`: every kernel of the opset up to `size`, each once. |
| `test_one_table_one_form.py` | The three checks, over the seeds, the respellers and the enumeration. |
| `test_lean_agrees.py` | The test that ties Lean to the unroll. |

`table(body) -> dict[(buffer, cell), Term]` is the meaning. `Term` is hashable, and `==` on it is equality by the
laws. `table` raises `OutsideOpset`, naming the statement, for a body outside the opset. `form(body) -> str` is the
normal form written out.

For Lean the contract is `Statements.lean`: L1 writes every lemma there, each with `sorry` for a proof. The proof
units fill in the proofs, each in its own file, and take the other lemmas as stated.

### The units

| Unit | Wave | What | Owns | Needs |
| --- | --- | --- | --- | --- |
| T1 | 1 | The unroll | `unroll.py`, `test_unroll.py` | nothing |
| T2 | 1 | The seed kernels | `layer/` | nothing |
| L1 | 1 | The Lean project, definitions, stated lemmas | The project files, `Opset`, `Meaning`, `Normal`, `Statements`, `make proofs`, the CI job | nothing |
| T3a | 2 | Respellers of loops | `respell/loops.py` | T1 |
| T3b | 2 | Respellers of reductions | `respell/reductions.py` | T1 |
| T3c | 2 | Respellers of expressions and statements | `respell/expressions.py` | T1 |
| T4 | 2 | The enumeration | `enumerate.py` | T1 |
| L2 | 2 | Proof of step 1 | `Terms.lean` | L1 |
| L3 | 2 | Proof of step 2 | `Index.lean` | L1 |
| L4 | 2 | Proof of steps 3 to 5 | `Roll.lean` | L1 |
| L5 | 2 | Uniqueness and existence | `Main.lean` | L1 |
| T5 | 3 | The test, and the list of gaps | `test_one_table_one_form.py`, the forms `ARCHITECTURE.md` | all T units |
| L6 | 3 | The tie to the unroll | `Check.lean`, `test_lean_agrees.py` | L1, T1, T2 |
| L7 | 3 | Closing the proof | `AGENTS.md`, `README.md`, the proofs `ARCHITECTURE.md`, the CI job | L2 to L5 |

Wave 2 can be written as soon as wave 1 starts, against the contract. It can only be checked once T1 and L1 have
landed. **L1 is the one review point:** you read its definitions and its two theorems before wave 2's proofs build on
them.

### What each unit does

**T1. The unroll.** Done: `unroll.py` holds `table`, `Term`, `OutsideOpset` and `form`, and `test_unroll.py` holds each
row of the law table to two spellings with one table, each thing that is not a law to two tables, and each kind of body
outside the opset to its refusal. `table` runs a body on symbols with the walk of `Run` in `kernels.py`. Coefficients
are exact fractions, and a decimal literal is the double it is read as. A quotient of literals is exact; any other
operation on literals is the `f32` it computes. `-inf` may stand in a maximum or be added; scaling a value by it is
refused. `form` is `written_out(normalize_body(body))`: `written_out` alone leaves out the last step of the normal form,
which writes the loops of a nest. `table` reads every normal form T1 met, a masked softmax over several heads among
them. Left open, for whoever owns the plan:

- The prototype joins the loops of a nest and reads quotients (`out[i / 4, i % 4] = X[i]`). The test compares
  whatever form the normalizer writes, so it does not mind. The proof has a form of its own.
- The normal form follows a law only where it knows the type: a load that says no `f32` keeps `maximum(-inf, x)`. So
  the kernels of the test should state `f32` on every load.
- The disagreements with the law table that T1 met are listed, each with a small kernel, in its PR.

**T2. The seed kernels.** Done: `layer/` holds twelve seeds, one part of the layer each. `linear`, `residual`,
`rmsnorm`, `gated_mlp`, `split_heads`, `merge_heads`, `grouped_keys`, `rope`, `attention_scores`, `masked_softmax`,
`weighted_sum` and `attention`, which is the scores, the mask, the softmax, the weighted sum and the merge as one
kernel. A sequence of 3, 4 query heads over 2 key heads, a head of 6, a hidden size of 24, 5 numbers inside the MLP and
a norm over 8. `test_layer_seeds.py` holds each seed to the opset, and to one answer with its normal form (`checked`).
All twelve pass both. They follow the Loop IR of one layer of Qwen3 and of Llama, traced at these sizes and read one
operation at a time. Where a seed differs from the trace:

- RoPE has two stores, one for each half of a head, where the trace swaps the halves with a `Select` and a choice in
  the index. So it has no `/` or `%`. The seed computes the `sin` and `cos` that the trace is given as inputs.
- `silu` is one operation, where the trace has `x / (exp(-x) + 1)`.
- The mean of RMSNorm is a multiply by a literal, where the trace divides by the width.
- The trace has an axis of 1 for the batch, constants bound by `Let`, and casts between `f16` and `f32`.
- The causal mask is a range in the trace too: no `Select` and no infinity. The softmax also stores the cells past the
  mask, as the trace does.

Left open: the normal form of this branch writes a nest as one loop with quotients, so the forms of `masked_softmax`,
`weighted_sum` and `attention` have a range like `0..a0 % 3 + 1`. The opset and `table` now read that. For the same
reason fusion refuses every traced layer on this branch, so no seed was compared with a fused kernel.

**T3a. Respellers of loops.** Done: `respell/loops.py` holds eleven, and `test_respell_loops.py` holds each to the
table of every seed it applies to, alone and in chains of six.

| Respeller | Applies to |
| --- | --- |
| `cut_a_loop_into_digits` | every seed |
| `join_two_nested_loops`, `swap_two_nested_loops` | every seed but `rmsnorm` |
| `split_a_loop_in_two`, at any trip | every seed |
| `give_the_stores_of_a_loop_two_loops` | `rope` |
| `give_two_loops_one_loop`, two stores or two reductions | `gated_mlp` |
| `run_a_loop_backwards` | every seed |
| `run_a_reduction_backwards` | the seven seeds with a reduction |
| `add_a_loop_of_one_trip` | every seed |
| `compute_a_value_in_the_loop_that_reads_it` | `attention`, `masked_softmax`, `rmsnorm` |
| `compute_a_value_ahead_of_its_loop` | `rope` |

The last five were not in the first list of this plan. A loop is cut, joined, swapped or split only where it folds
nothing: the loops of a reduction are T3b's. Left open, for T5:

- No seed has two nests side by side that store. `give_two_loops_one_loop` meets them only in a chain, behind
  `split_a_loop_in_two` or `give_the_stores_of_a_loop_two_loops`. On a seed it joins two reductions, as T3b also does.
- Six rewrites were seen to give a second form: cut, join, split, two loops for two stores, and both that run
  backwards. The smallest pair of each is in the PR.

**T3b. Respellers of reductions.** Done: `respell/reductions.py` holds eighteen, and `test_respell_reductions.py` holds
each to the table of every seed it applies to, for two or three seed numbers. A name says what it does:

- The trips: `unroll_a_reduction`, `peel_first_trips`, `split_a_reduction`, `walk_a_reduction_backwards`,
  `start_a_reduction_at_another_trip`, `fold_several_trips_at_once`, `fold_a_total_over_one_trip`.
- The loops: `cut_a_reduction_into_digits` and `join_the_digits_of_a_reduction`, `swap_the_loops_of_a_reduction`,
  `fold_an_inner_loop_first` and `fold_an_inner_loop_at_once`.
- Two reductions: `put_two_reductions_in_two_loops` and `put_two_reductions_in_one_loop`,
  `fold_the_parts_of_a_term_apart` and `fold_two_totals_as_one`.
- A literal: `move_a_factor_into_a_sum` and `move_a_factor_out_of_a_sum`.

Left open:

- Eight of them apply to no seed as it stands, since no seed has what they undo, such as a sum of `x + y`. They apply to
  a seed that another respeller went over first. The test names the steps ahead, and a chain of T5 has to be long enough
  to meet them.
- Under the causal mask a reduction is peeled, split and walked backwards, but not unrolled whole, cut into digits, folded
  several trips at once or started at another trip. The opset has no spelling for those.
- A reduction in a loop that also stores is left alone.
- An unrolled `maximum` of four or more has a recurrence in its normal form, which is outside the opset. So `table`
  refuses that form, and T5 cannot hold it to the right answer by its table.
- The normalizer gives a wrong answer where a loop of one trip starts a reduction that an inner loop goes on with. The
  kernel is in the PR of this unit, with the pairs that get two forms.

**T3c. Respellers of expressions and statements.** Done: `respell/expressions.py` holds thirty respellers, each about
one law. `test_respell_expressions.py` holds each to the table of every seed it applies to, over five seed numbers (one
for the MLP, whose table takes seconds), and the first spelling of each to `checked`. Every one applies to a seed.

- Order and nesting: swap two operands, nest an operation the other way.
- Scales and signs: move either between a sum and its terms or inside a product, write a difference as a sum, write a
  sign as a scale by `-1.0`.
- Numbers: `2 * x` and `2.0 * x`, a number computed from two, a value as like terms.
- Names: name a part, bind a number by a `let`, write a name into its readers, give a value a second name, compute a
  value or a reduction twice.
- Places: move a statement in its block, out of a loop, into a loop.
- Renaming: values, loop coordinates, buffers.
- Added to the plan's list: `x + 0.0`, `1.0 * x`, `maximum(x, -inf)`, a value nothing reads, and four for an index:
  swapped operands, `i + 1 - 1`, `i % 4` by its quotient, `i / 4` as `(2 * i + 1) / 8`.

A rewrite of a value reads through one name, since a seed computes one operation a statement. `rename_buffers` is not in
`RESPELLERS`: it keeps the table up to the names, so it returns the names too, and forms are then compared by
`Body.identity`. Left open, for T5: single rewrites already give second forms. They are the nesting of a product or a
`maximum`, a scale or a sign in a product, a whole number without a point, and the order of two stores to one buffer.
The smallest pairs are in the unit's PR.

Done when, for each of T3a to T3c: every respeller applies to at least one seed, and a test holds
`table(respelled) == table(given)` for every seed it applies to.

**T4. The enumeration.** Done: `enumerate.py` holds `kernels(size)`, and its docstring says exactly what a size lists.
The size of a kernel is the number of its statements, plus the number of its indices and ranges that hold an
operation. A size holds every kernel built from loops over 2 and 3 trips, at most two deep, two inputs and one output
of one dimension, a small set of indices, five operations of a value, and both reductions. Two kernels that differ
only by names, by the order of statements or by the order of operands are listed once. Most of the kernels share a
table with another:

| Size | Kernels | Tables | Tables two or more kernels share | Kernels that share one |
| --- | --- | --- | --- | --- |
| 3 | 13 | 9 | 3 | 7 |
| 4 | 154 | 80 | 32 | 106 |
| 5 | 2,270 | 949 | 448 | 1,769 |
| 6 | 40,613 | 13,759 | 7,135 | 33,989 |
| 7 | 886,805 | 244,634 | 137,370 | 779,541 |

`test_enumerate.py` pins the sizes up to 5, in a few seconds. Listing and reading size 6 takes under a minute, and size
7 takes 23 minutes and 0.4 GB in one process: both are for a run on another machine. Left open:

- A row's reduction over `X[3 * i + j]` starts at size 6. Two reductions in one loop meet the same two in two loops
  at size 7.
- No kernel holds a `Let`, a subtraction, a division or a buffer of two dimensions. The seeds hold the last three.
- `maximum(x, x)` is in many kernels. The normalizer makes it `x`, which was no law of the table then, so T5 meets it first.

**T5. The test, and the list of gaps.** Done: `test_one_table_one_form.py` holds the three checks,
`tests/compiler/forms/gaps.py` explains a failure, the forms `ARCHITECTURE.md` has a section on both, and
`plans/normal-form-gaps.md` is the list of gaps. `gaps.py` was not in the table of files above: it names the known gaps
that tell two forms apart and finds the smallest kernel a failure shows on.

- The suite walks six chains of six steps from each of the twelve seeds, through the respellers no gap was met through,
  and reads the enumeration up to size 5. It takes under half a minute.
- The wide run is the same file with `FORMS_WIDE` set. It took 1,800 chains and 17,997 steps in 13 minutes, and the
  enumeration at size 7 in 30, on a shared CPU box. In the last run of each every failure had a known cause.
- A step is held to the form of the step ahead of it, not to the seed's. So one gap does not hide the next one, and every
  failure is one respeller.

Left open:

- 24 of the 59 respellers meet a gap and stay out of the suite. They are named in the test, and in the list under the gap
  they show.
- A second form is set aside by writing what the gap is about in one way on both sides. Two gaps that always come
  together are named as one, or as the pair.
- Two respellers make another kernel in a corner, and are not fixed. `move_a_factor_into_a_sum` takes the `1` of
  `1 * (2.0 * s - m)` for a scale of `s` alone and drops the rest. `split_a_value_into_like_terms` writes `x` as
  `2.0 * x - x`, which is no number where `x` is the maximum of no trips. The test skips those rewrites.

**L1. The Lean project, definitions, stated lemmas.** Done: `proofs/` builds with `make proofs` and in the `proofs` CI
job. A normal kernel is a type of its own, `NormalKernel`: a list of nests, each a box of one output buffer with one
expression. `IsNormal` and `NormalOf` can still be run. `Statements.lean` holds thirteen lemmas and the two theorems, each
a named proposition. The proof of each is the theorem of the same name in `Terms`, `Index`, `Roll` or `Main`, and those
are the only `sorry`s. The build checks tables and normal forms on the matrix product, splitting and merging heads, the
masked rows and a whole attention. By a script that is not kept, all twelve seeds have a normal form, and 1,165 random
normal kernels were rebuilt from their tables alone. Left open:

- The four things asked of a kernel in scope are not enough. `out[i] = X[i] + X[3]` over two rows meets them and has no
  normal form, and neither has the sum of `A[k, j]` over `k` in `0..3` and `j` in `0..i + 1`. So `InScope` reads the
  table: every integer in it, taken over the cells and the like operands in their order, is a sum of parts that each
  read one loop.
- "Like operands of one product are equal" is not asked: they are one group, as in a sum or a `maximum`. "At least one
  trip" is part of being well formed.
- For L6: a term differs from that of `unroll.py` by the law then left out (see L9), and where `unroll.py` computes an
  operation on literals as an `f32`. Lean computes one only where the result is rational: `exp(0)` is `1`, and `exp(1)` stays.

**L2 to L5. The proofs.** Each fills in the proofs of its file and takes every other lemma as stated. Done when: its
file builds with no `sorry` and no new axiom. A lemma that cannot be proved as stated is a finding: the unit reports
the kernel, or the set of places, that stops it, and proposes the changed statement. It does not edit `Statements.lean`
itself.

All four are done and merged, and the whole project builds with no `sorry`. `uniqueness` and `existence` rest only on
Lean's own axioms (`propext`, `Classical.choice`, `Quot.sound`). No statement and no definition had to change.

- **L2**, step 1: the four theorems of `Terms.lean` hold as stated. A sum is compared by its coefficients, a product by
  its scale and factors, and a maximum by its largest literal and its other operands.
- **L3**, step 2: the four lemmas of `Index.lean` hold as stated, by a shorter argument than first planned (step 2).
- **L4**, steps 3 to 5: the five lemmas of `Roll.lean` hold as stated. Its `mem_extend_iff` repeats `mem_extend` of
  `Index.lean` and can go.
- **L5**: `Main.lean` proves both theorems. `uniqueness` rests on `nests_unique` alone and `existence` on `nests_exist`
  alone. No lemma was missing or too weak.

**L6. The tie to the unroll.** Done: `Check.lean` builds into the program `check`, which reads a kernel as JSON and
prints its `table`, a record a cell. `lean_kernel.py` writes a Loop IR body for it and spells the terms of both sides one
way, by no law. `test_lean_agrees.py` holds the two tables to each other on all twelve seeds and on three chains of six
respellers of each (one for the MLP). They agree. Beyond the test, each respeller alone on each
seed and 136 chains showed no difference either.

The two tables differ in one more place, which no seed and no respelling holds: an operation on literals with a value
that is no rational number. `out[i] = exp(1.0) * x` is `2850325/1048576 * x` in `unroll.py`, the `f32` of it, and
`exp(1) * x` in Lean. Lean is the side that is true of real numbers: in `unroll.py`, `exp(-1000.0) * x` is `0`.

What `table` reads and the Lean opset cannot hold. The writer refuses the first three by name:

- `-inf`, which the respeller `take_the_maximum_with_minus_infinity` writes.
- A loop that takes no trip. `peel_first_trips` writes one under the causal mask: row 0 has nothing left to sum.
- A reduction that two statements go on with.
- An output buffer with a cell nothing stores. The program says it is not well formed.

Every seed is inside the Lean opset. Loop IR states no buffer sizes, so the writer takes a buffer to end at the last cell
the kernel reads or stores. Left open:

- `make proofs` does not build the program, and neither does CI, so the test skips until someone runs `lake build check`
  in `proofs/`. The first build compiles the part of Mathlib the definitions import, about 1,700 files.

**L7. Closing the proof.** Done. A clean build has no `sorry` and no warning, and both theorems rest on `propext`,
`Classical.choice` and `Quot.sound` alone. `make proofs` now fails on an open proof, and the CI job runs it. Two checks
hold that: `Axioms.lean` pins the statement and the axioms of the two theorems, and the build takes any warning for a
failure, which catches a `sorry` in a lemma no theorem rests on. Each was seen to fail on a `sorry` and on a new axiom.
The step is in `AGENTS.md` as number 23, word for word, with Lean in the prerequisites and `make proofs` in the make
targets. The README index links the proofs `ARCHITECTURE.md`, which now states the proved opset, what a kernel in scope
must meet, how the build fails, and what a change to normalization does there. `mem_extend_iff` is gone. Left open:

- The `proofs` check does not block a merge until the repository's owner marks it as required. It can be required: the
  job now reports on every pull request, and builds only where the proofs changed.
- The head of `Statements.lean` still says a `sorry` may stand in the four proof files. That file is not this unit's.
- The proofs `ARCHITECTURE.md` does not name the test of L6, which had not landed.

**L8. The laws and the normal form in one theorem.** Done. `uniqueness_by_laws` says that the output cells of two
well-formed kernels over the same buffers hold terms that are equal by the laws, cell by cell, exactly when their normal
forms are the same. It speaks of `Kernel.run` and `Equal`, not of `spell` or `table`. It follows from `spell_iff` and
`uniqueness`, through one lemma in `Main.lean`: the cells are equal by the laws exactly when the tables are the same.
No definition and no earlier statement changed. `Axioms.lean` pins it like the other two, and the head of
`Statements.lean` no longer says a `sorry` may stand.

**L9. The laws the normalizer's owner added.** Done. `maximum` holds an operand once, a quotient by a power of two is a
product, and zero over a value is zero. With the first, a `maximum` of one operand is that operand by the laws already
there, so the term for one is gone from `Opset.lean`, and a normal `maximum` has two different operands or more. The
statements of the three theorems and of every lemma are as they were, over the changed laws and trees. `InScope` is as it
was too. The law on an infinity is outside the opset.

**L10. What a maximum starts from.** Done. A loop starts a `maximum` from `-1e30`, and that number is an operand. Only
the first trip of a reduction changed (`Reduction.start` in `Opset.lean`): no law, no spelling, no statement and no
proof did. The rows under a causal mask are one nest again. A kernel is still out of scope where equal operands of a
`maximum` leave a count that does not separate (`maskedCorner` in `Examples.lean`).

### Rules for every unit

- One unit, one branch from `feature/normal-form-proof`, one draft PR into it. That branch is cut from
  `prototype/subroutine-three-steps`, so the normalizer under test is the prototype's.
- `prototype/subroutine-three-steps` is rebased by its owner. Work goes onto it only when the user asks, and then by
  replaying the new commits on its tip and fast-forwarding it. It is never merged into, and this branch is not moved.
- A unit edits only the files it owns. Its PR also rewrites the unit's own paragraph under "What each unit does": what
  is done, and what it left open.
- Run only the unit's own tests while working. Runs longer than two minutes go to a remote box, not the laptop.
- The laws are the law table of this file. Where the normalizer, the test and the Lean definitions disagree, report it.
  Do not change one of them to make a check pass.
- A gap the test finds is a finding. Do not mark it as an expected failure, and do not fix the normalizer in the same
  unit. A respeller that finds a gap stays out of the suite's run until the gap is decided, and is named in the list.
- T5 lists gaps. Which of two forms is the right one is not its call.
- A change to `Opset.lean`, `Meaning.lean`, `Normal.lean` or `Statements.lean` after L1 is a PR of its own, and the
  proof units rebase on it.
- The proof is kept simple before it is kept close to the code. Where the two pull apart, the proof takes the
  simpler form and says what it asks of a kernel in scope.
