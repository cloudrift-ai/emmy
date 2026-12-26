# The proof that one computation has one normal form

A Lean 4 project, apart from the Python package and the Rust crates. It proves two theorems about the kernels of a small
opset, the one a dense transformer layer needs:

- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same.
- **Existence.** Every kernel in scope has a normal form.

The proof is about a model, not about the code. Its normal form is its own, chosen to be the easiest one to prove unique,
and is not the form `emmy-ir` writes. What it shares with the normalizer is the opset and the laws that make two terms
equal.

## What a person reviews

Lean checks every proof, but not that the definitions say what we mean. Read these, in this order:

| Module | Says |
| --- | --- |
| `Opset` | What a kernel is, how it runs on symbols, and what makes one well formed |
| `Meaning` | The laws (`Equal`), the one spelling of a term (`spell`), and the `table` of a kernel |
| `Normal` | What a normal kernel is (`IsNormal`), and which kernels have one (`InScope`) |
| `Statements` | The two theorems, at the end of the file |

`Examples` shows the definitions at work: the matrix product, splitting and merging heads, masked rows and a whole
attention. Its checks run in every build. `Rebuild` computes the normal form of a kernel for them, and no theorem rests
on it.

## The normal form

- A kernel's meaning is its table: each output cell with its term, an expression of the input cells.
- A normal kernel is a list of nests. A nest stores one box of cells of an output buffer, and its loops are the
  dimensions of that box. Two nests of one buffer hold two computations.
- A nest has one expression. At every cell it gives the one spelling of that cell's term. Like operands, which differ
  only in their integers, are one reduction, and its trips are the operands in the order of their places.
- An index or a range end is a constant plus whole multiples of `x`, `x / 2`, `x / 3` and so on, for the trip `x` of each
  loop around it. Every integer function of `x` is exactly one such sum.

A kernel is in scope when it fits that form: the cells of one computation fill a box, and every integer is a sum of
parts that each read one loop.

One law that is true of numbers is left out: the maximum of one operand is not that operand. The first row under a
causal mask has one operand, and it has to be the same computation as the rows below it.

## How the proofs are laid out

`Statements` states every lemma as a proposition and proves none. The theorem of the same name is in the file of its
step: `Terms` (a term has one spelling), `Index` (an index has one spelling), `Roll` (reductions, ranges and nests), and
`Main` (the two theorems). An open proof is a `sorry`, and only those four files may hold one. A proof changes no
statement: a lemma that cannot be proved as it stands is a finding about the definitions.

## Building

```bash
make proofs
```

It needs [elan](https://github.com/leanprover/elan), which installs the Lean version the project pins. The target fetches
Mathlib already compiled, several gigabytes the first time, and then builds the project in under a minute. Never build
Mathlib from source: where `lake build` starts to compile it, the fetch did not work.

The **Proofs** workflow runs the same target on a pull request that changes `proofs/`. A `sorry` is a warning there and
not a failure.
