# The proof that one computation has one normal form

A Lean 4 project, apart from the Python package and the Rust crates. It proves three theorems about the kernels of a
small opset, the one a dense transformer layer needs:

- **Uniqueness by the laws.** The output cells of two well-formed kernels over the same buffers hold terms that are
  equal by the laws, cell by cell, exactly when their normal forms are the same. This is the one to read first.
- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same.
- **Existence.** Every kernel in scope has a normal form.

The proof is about a model, not about the code. Its normal form is its own, chosen to be the easiest one to prove
unique, and is not the form `emmy-ir` writes. What it shares with the normalizer is the opset and the laws that make
two terms equal. So it says which kernels are one computation, and does not say that the normalizer gives them one
form.

## The proved opset

A kernel is a Loop IR body over buffers of fixed sizes, with one float type and nothing but these:

- **Statements.** A loop over a whole axis, a reduce loop with a range from zero to an index of the loops around it, a
  load, an assignment, a reduction by `add` or `maximum`, a store, and a `Let` of a literal.
- **In an index.** Loop coordinates and integer literals, `+`, `-`, `*` by a literal, and `/` and `%` by a positive
  literal.
- **In a value.** `add`, `subtract`, `negative`, `multiply` and `maximum`, whose laws the proof knows, and the opaque
  `divide`, `exp`, `rsqrt`, `silu`, `sin` and `cos`, of which it knows only the operands. A literal is a rational
  number: no infinity.

The laws (`Equal`) are those of real numbers that need no more than this: a sum has no order, merges like terms and
takes a literal scale inside; `multiply` and `maximum` have no order and no nesting; an operation on literals is its
value, where that is rational. A product of sums is not multiplied out. Running the kernel adds that a reduction is its
operation over its trips, and that an index is computed.

One law that is true of numbers is left out: the maximum of one operand is not that operand. The first row under a
causal mask has one operand, and it has to be the same computation as the rows below it.

## The normal form

- A kernel's meaning is its table: each output cell with its term, an expression of the input cells.
- A normal kernel is a list of nests. A nest stores one box of cells of an output buffer, and its loops are the
  dimensions of that box. Two nests of one buffer hold two computations.
- A nest has one expression. At every cell it gives the one spelling of that cell's term. Like operands, which differ
  only in their integers, are one reduction, and its trips are the operands in the order of their places.
- An index or a range end is a constant plus whole multiples of `x`, `x / 2`, `x / 3` and so on, for the trip `x` of
  each loop around it. Every integer function of `x` is exactly one such sum.

## What a kernel must meet to be in scope

Existence asks two things of a kernel. Uniqueness asks nothing more than the two normal forms, and uniqueness
by the laws asks that both kernels are well formed.

- **It is well formed** (`WellFormed`). It runs: every name is read where it holds a value, every load and store is
  inside its buffer, and every loop takes a trip. It stores every output cell once, and no buffer is both an input and
  an output.
- **It fits the normal form** (`InScope`). The cells of an output buffer that are one computation fill a box, and every
  integer is a sum of parts that each read one loop. The condition reads the table alone, so of two kernels that
  compute the same thing both are in scope or neither.

## What a person reviews

Lean checks every proof, but not that the definitions say what we mean. A person reads four things, in this order, and
nothing else:

1. `Opset`: what a kernel is, how it runs on symbols, and what makes one well formed.
2. `Meaning`: the laws, the one spelling of a term, and the `table` of a kernel.
3. `Normal`: what a normal kernel is (`IsNormal`), and which kernels have one (`InScope`).
4. The three theorems, at the end of `Statements`. Read `uniqueness_by_laws` first: it joins the laws (`Equal`) and the
   normal form in one statement, on the terms the kernels store, before any spelling.

`Examples` shows the definitions at work: the matrix product, splitting and merging heads, masked rows and a whole
attention. Its checks run in every build. `Rebuild` computes the normal form of a kernel for them, and no theorem rests
on it.

## How the proofs are laid out

`Statements` states every lemma as a proposition and proves none. The theorem of the same name is in the file of its
step: `Terms` (a term has one spelling), `Index` (an index has one spelling), `Roll` (reductions, ranges and nests),
and `Main` (the theorems). A proof changes no statement: a lemma that cannot be proved as it stands is a finding
about the definitions.

## Building, and what fails the build

```bash
make proofs
```

It needs [elan](https://github.com/leanprover/elan), which installs the Lean version the project pins. The target
fetches Mathlib already compiled, several gigabytes the first time, and then builds the project in about a minute.
Never build Mathlib from source: where `lake build` starts to compile it, the fetch did not work.

A build that passes means every proof is complete. Two checks hold that:

- `Axioms` holds the three theorems to their statements and to the three axioms of Lean's own logic (`propext`,
  `Classical.choice`, `Quot.sound`). A `sorry` anywhere under a theorem, or a new axiom, is an error.
- The target builds with `--wfail`, so a warning fails it. Lean only warns of a `sorry`, and this catches one in a
  lemma that no theorem rests on. A plain `lake build` does not: use it while a proof is open.

The **Proofs** workflow runs the same target on a pull request that changes the proofs.

## When normalization changes

- **A change to how normalization spells a form** changes nothing here.
- **A new law, one taken away, or a change to a statement or an operation of the opset** changes `Opset` or `Meaning`
  in the same PR, with the proofs that rest on them, and the opset above. Another operation with no law costs little:
  it joins the opaque ones.
- **Where a proof no longer goes through**, the change is wrong or the proved opset is too large. Fix the change, or
  take the statement or the operation out of the opset, here and in `Opset`. Never weaken a definition to make a proof
  pass.
