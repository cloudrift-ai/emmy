# Proof sketch: one computation has one normal form

## The claim

Two kernels that compute the same thing have the same normal form.

More exactly, for the kernels in scope:

- **Uniqueness.** Two normal kernels with the same meaning are the same kernel, up to the names of their buffers.
- **Existence.** Every kernel has a normal kernel with the same meaning.

The claim is about the kernel written out, which is what a kernel's identity reads. Subroutines are not part of it.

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
| `Loop` with a range | `for j in 0..i + 1 of 8:` | A reduce loop from zero to a sum of outer coordinates |
| `Load` | `x = load X[i, k]` | A read of an input buffer |
| `Assign` | `v = a * b` | One value expression |
| `Accum` | `s <- add(s, v) over k` | A reduction by `add` or `maximum`, read after its loop |
| `Write` | `out[i] = v` | A store of one value to an output buffer |

A buffer is an input or an output, never both. Every output cell is written once. Every load is inside its buffer.

Out of scope: `Select`, `Cond`, `Call`, `Recur`, `Init`, `Let`, a loop with a step, and every Kernel IR statement.

### Expressions

A name (`Var`), a number (`Literal`), and an operation on expressions (`Apply`).

Out of scope: `Ternary`, `Cast`, `Builtin`, `FlatIndex`.

### Operations in an index

| Operation | Example | Limit |
| --- | --- | --- |
| `+`, `-` | `i + k`, `i - 1` | Loop coordinates and integer literals |
| `*` | `4 * h + p` | By an integer literal |
| `/` | `i / 4` | By a positive integer literal; it floors |
| `%` | `i % 4` | By a positive integer literal |

### Operations in a value

| Class | Operations | What the proof knows of them |
| --- | --- | --- |
| Sum | `add`, `subtract`, `negative`, `multiply` by a literal | They make one sum, in affine form |
| No order, no nesting | `multiply`, `maximum` | Commutative and associative; neutral values `1` and `-inf` |
| Opaque | `divide`, `exp`, `rsqrt`, `silu`, `sin`, `cos` | Nothing but their operands |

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
| A reduction is its operation over its trips | `sum over k in 0..3 of X[k]` is `X[0] + X[1] + X[2]` |
| A reduction of one trip is that trip | `maximum` over `X[0]` alone is `X[0]` |
| An operation on literals is its value | `exp(0)` is `1` |
| A quotient or remainder by a number is computed | `X[5 / 4]` is `X[1]` |

Nothing else is a law. A product is not multiplied out: `(a + b) * c` and `a*c + b*c` are two meanings. An operation
like `exp` is opaque. So "the same thing" means equal by these laws, and each law is true of real numbers.

## What "normal" means

A kernel is normal when all of these hold. None of them mentions how the form is reached.

1. **Expressions have their canonical spelling.** A sum is in affine form. A definition is one operation.
2. **Every value is computed once,** at the shallowest scope that can hold it.
3. **Like operands that fill a box are one reduction.** `X[i,0] + X[i,1] + X[i,2]` is a reduction over 3. A literal
   factor they share stands on the reduction.
4. **Output cells that fill a box are one nest,** over the fewest loops that keep every index free of quotients.
5. **Nests share every loop they can.** Reductions side by side over one range are one loop.
6. **Statements and names follow the canonical order.**

## The proof

The idea: **rebuild the normal kernel from the meaning alone.** If every normal kernel is the one rebuilt from its own
meaning, then two normal kernels with the same meaning are the same kernel. Each step below shows that one part of the
kernel has only one possible choice.

### Step 1. A term has one spelling

A sum is fixed by its coefficients: `2*x + y` has coefficient 2 on `x` and 1 on `y`, and no other list gives the same
sum. An operation is fixed by its operands, which are smaller terms. So by induction on depth every term has one
spelling.

This is the known result for sums joined with opaque operations.

### Step 2. A set of places has one smallest box

This is the main lemma. Steps 3 to 5 all use it.

Take copies of one computation that differ only in their integers. Each copy is a **place**: its row of integers.

```
A[0,0]*B[0]    A[0,1]*B[1]    A[0,2]*B[2]

places:  (0, 0, 0)   (0, 1, 1)   (0, 2, 2)
```

The first column never changes. The second and third are equal. So one parameter `k` over `0..3` gives every place:
`(0, k, k)`. That is a **box** of 3, and every cell of it is a place.

**Lemma.** If some box holds the places exactly, then the one with the fewest parameters is unique.

A parameter is a column or a digit of one. The interesting case is digits:

```
X[0] … X[7]                             one loop of 8:           X[i]
X[0] … X[7] beside Y[0],Y[0],Y[0],Y[0],Y[1],Y[1],Y[1],Y[1]       two loops, 2 and 4:  X[4*a + b], Y[a]
```

The first is never two loops, because one loop does it with fewer parameters. The second cannot be one loop, because
`Y`'s index is not a sum of `i`: it needs `i / 4`. And no other cut works: cutting by 2 leaves `Y` needing a quotient
still.

Proof idea. Look at how each column changes from one place to the next. A column is a sum of the digits of a cut
exactly when that change depends only on which digit rolls over. If two cuts both work, the change is constant
wherever either cut says so, so the cut made of their common boundaries works too. So there is one coarsest cut. With
several loops, two neighbours that every column reads only together (`4*a + b`) are one loop, and merging them in any
order ends in the same place.

### Step 3. The reductions are fixed

In a term, group the operands that are copies of one computation with the same coefficient. If their places fill a
box, they are one reduction over that box (Step 2). If not, they stay operands.

```
out[0] = A[0,0]*B[0] + A[0,1]*B[1] + A[0,2]*B[2]      three copies, box of 3

out[0] = sum over k in 0..3 of A[0,k]*B[k]
```

Inner reductions are found first: two operands are copies only once the reductions inside them are found.

### Step 4. A range is a reduction whose length changes

Under the causal mask, row `i` reads keys `0..i`. In the meaning there is no mask. The row just has fewer operands:

```
out[0] = s[0,0]
out[1] = maximum(s[1,0], s[1,1])
out[2] = maximum(s[2,0], s[2,1], s[2,2])
```

Step 3 finds a reduction of length 2 in row 1 and of length 3 in row 2. The length is one more integer of the row, and
it is `i + 1`. So the rows are one computation with a range `0..i + 1`.

Row 0 looks different: a `maximum` of one operand is that operand. It is still the same computation at length 1. So
"copies of one computation" means: one term with integer parameters gives each place's term, after the laws. Rows 1
and 2 fix that term, and row 0 only has to agree with it.

### Step 5. The nests and their loops are fixed

Now group the output cells whose terms are copies of one computation. Their places are the store's index and every
integer in the term.

```
out[0] = sum over k in 0..3 of A[0,k]*B[k]
out[1] = sum over k in 0..3 of A[1,k]*B[k]

places:  (0, 0)   (1, 1)        store index, row of A
```

One parameter `i` over `0..2` gives both. By Step 2 that is the only choice, so the nest is `for i in 0..2`.

Splitting heads is the digit case:

```
out[h, p] = X[4*h + p]     h in 0..2, p in 0..4
```

`out` reads `h` and `p` apart, so the nest is two loops. A plain copy `out[4*a + b] = X[4*a + b]` reads them only
together, so it is one loop of 8.

### Step 6. What is left carries no meaning

- **Shared loops.** Two nests over the same range stand under one loop. Which loops are shared is fixed by the ranges
  and the canonical order.
- **Placement.** Each value stands at the shallowest scope that binds what it reads. Two values with one term at one
  scope are one value, by Step 1.
- **Order and names.** Both are computed from the kernel with its names left out. This is the canonical labeling of a
  graph. It is correct as long as every tie the search cannot break is followed both ways.

### Conclusion

Steps 1 to 6 rebuild a kernel from a meaning, with no choice left at any step. A normal kernel meets the six
conditions, and each condition forces the choice its step makes. So a normal kernel is the one rebuilt from its
meaning, and two normal kernels with one meaning are equal.

For existence, run the steps on any meaning. Each step keeps the meaning and makes its condition hold, and no later
step breaks an earlier condition. The result is a normal kernel with that meaning.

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
| `Normal.lean` | `IsNormal`: the six conditions, as a check that runs | What "normal" means |
| `Statements.lean` | Every lemma and both theorems, stated | The proof |
| `Terms.lean` | A term has one spelling | Step 1 |
| `Box.lean` | A set of places has one smallest box | Step 2 |
| `Roll.lean` | Reductions, ranges and nests are fixed | Steps 3 to 5 |
| `Main.lean` | Order and names, uniqueness, existence | Step 6, conclusion |
| `Check.lean` | A program: reads a kernel, prints its table and whether it is normal | |

**What a person reviews.** `Opset.lean`, `Meaning.lean`, `Normal.lean` and the two theorems in `Statements.lean`. A
proof about the wrong definitions proves nothing, so these four are read by eye. Everything else is checked by Lean.

**How it runs.** `make proofs` builds the project. A build that passes with no `sorry` (Lean's mark for a missing
proof) means every proof checks. A `proofs` CI job runs it when `proofs/` changes. Lean and Mathlib are not part of
`make setup`: only CI and a PR that touches the proofs need them.

**How it is tied to the normalizer.** Lean proves a model, not the Rust code. Two tests connect them, and both skip
where Lean is not installed:

- Lean's `table` and the test's `table` agree on every seed kernel and its respellings. So the test and the proof
  mean the same thing by "one computation".
- `IsNormal` holds of what the normalizer gives for each of them. With the theorem, that says the normalizer's
  output is the one form of its computation.

### The step for `AGENTS.md`

The unit that closes the proof (L7 below) adds this to the finalization gates of `AGENTS.md`, after the prior
reproduction gate, and renumbers the steps behind it:

> **Keep the proofs in sync.** `proofs/` holds the Lean proof that one computation has one normal form, for the opset
> it states. Its definitions are a second statement of the normal form: the opset, the laws that make two terms equal,
> and the conditions of "normal". A PR that changes what normalization does to a body inside that opset changes those
> definitions in the same PR and runs `make proofs`: every proof builds, with no `sorry`. Where a proof no longer goes
> through, either the change gave one computation two forms, which is a finding to raise, or the proved scope gets
> smaller: say which in the PR body and in the proofs `ARCHITECTURE.md`. Never weaken a definition to make a proof
> pass, and never leave a `sorry`. A change outside the opset, or one that only moves code, changes nothing there.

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
| `test_lean_agrees.py` | The two tests that tie Lean to the normalizer. |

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
| L3 | 2 | Proof of step 2 | `Box.lean` | L1 |
| L4 | 2 | Proof of steps 3 to 5 | `Roll.lean` | L1 |
| L5 | 2 | Proof of step 6, uniqueness, existence | `Main.lean` | L1 |
| T5 | 3 | The test, and the list of gaps | `test_one_table_one_form.py`, the forms `ARCHITECTURE.md` | all T units |
| L6 | 3 | The tie to the normalizer | `Check.lean`, `test_lean_agrees.py` | L1, T1, T2 |
| L7 | 3 | Closing the proof | `AGENTS.md`, `README.md`, the proofs `ARCHITECTURE.md`, the CI job | L2 to L5 |

Wave 2 can be written as soon as wave 1 starts, against the contract. It can only be checked once T1 and L1 have
landed. **L1 is the one review point:** you read its definitions and its two theorems before wave 2's proofs build on
them.

### What each unit does

**T1. The unroll.** Run a body on symbols, as the interpreter in `kernels.py` runs one on numbers. A load gives its
cell, an `Accum` combines its trips, a `Write` sets its cell. Spell each term by the laws of this file: the rows of the
law table, no more. Refuse anything outside the opset. Done when: each row of the law table has a test of two
spellings with one table, each thing that is not a law has a test of two tables, and a body outside the opset is
refused.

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

Left open: the normal form of this branch writes a nest as one loop with quotients. So the forms of `masked_softmax`,
`weighted_sum` and `attention` have a range like `0..a0 % 3 + 1`, which is outside the opset, and `table(form(K))` is
not defined for them. No form with a quotient in a store meets condition 4 of "What 'normal' means" either. For the same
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

`test_enumerate.py` pins the sizes up to 5, in a few seconds. Size 6 takes under a minute to list and to read, and is
for a run on another machine. Left open:

- A row's reduction over `X[3 * i + j]` starts at size 6. Two reductions in one loop meet the same two in two loops
  at size 7.
- No kernel holds a `Let`, a subtraction, a division or a buffer of two dimensions. The seeds hold the last three.
- `maximum(x, x)` is in many kernels. The normalizer makes it `x`, which is no law of the table, so T5 meets it first.

**T5. The test, and the list of gaps.** For each seed, apply chains of respellers picked by a seed number, and hold the
three checks. For the enumeration, group by table and hold the same. Print a failure as its smallest pair: two
kernels, one table, two forms. Then run it wide and write the list of gaps: one entry a cause, each with its smallest
pair. Done when: the list is written, and the test in the suite holds the seeds and respellers that pass.

**L1. The Lean project, definitions, stated lemmas.** Make the project in `proofs/`, with Lean and Mathlib pinned.
Write the opset, the meaning and `IsNormal` from this file, with `IsNormal` a check that runs. State every lemma of
steps 1 to 6 and both theorems, each with `sorry` for its proof. Add `make proofs` and the `proofs` CI job, which does
not block a merge yet. Done when: the project builds, the only `sorry`s are the stated lemmas, and `table` and
`IsNormal` give the right answer on the matrix product, the split of heads and the masked rows of this file.

**L2 to L5. The proofs.** Each fills in the proofs of its file and takes every other lemma as stated. Done when: its
file builds with no `sorry` and no new axiom. A lemma that cannot be proved as stated is a finding: the unit reports
the kernel, or the set of places, that stops it, and proposes the changed statement. It does not edit `Statements.lean`
itself.

**L6. The tie to the normalizer.** Build `Check.lean` into a program that reads a kernel of the opset and prints its
table and whether it is normal. Write the kernel out from Python in a format both sides read. Hold the two tests of
"How it is tied to the normalizer", skipping where Lean is not installed. Done when: both tests run over every seed
and a sample of its respellings. A kernel the normalizer gives that is not `IsNormal` goes on T5's list of gaps.

**L7. Closing the proof.** Once L2 to L5 have landed: check that no `sorry` is left and that the two theorems depend on
no axiom beyond Lean's own. Make the CI job fail on a `sorry` and block a merge. Add the step to `AGENTS.md`, Lean to
its prerequisites, `make proofs` to its make targets, the link in the README index, and the proofs `ARCHITECTURE.md`.

### Rules for every unit

- One unit, one branch from `feature/normal-form-proof`, one draft PR into it. That branch is cut from
  `prototype/subroutine-three-steps`, so the normalizer under test is the prototype's.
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
