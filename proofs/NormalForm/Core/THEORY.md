# The design in force, on one page

## 1. The one rule

A kernel says one thing and can be written in many ways. What it says is its *table*: for each stored cell, its term
over the inputs, up to the laws. **Which kernel it is, is read off what it computes, and never off how it was written.**

**No particular body is asked for.** *(the owner)* "Stop requiring one body, remove all rules." Two spellings of one
kernel are one kernel, and may still be written as two bodies. Which of two bodies with one table is the right one has
no answer to check against, so the theory does not pick.

The main proof is about the first half. Every kernel of its small opset has one normal form (`uniqueness`, `existence`),
so there the table settles what is the same. A compiler can not list every cell, so the design has three parts.

## 2. The three parts

**A fingerprint proposes** (`Core/Hash`). It is a hash of the table, and its combining steps follow the laws. Kernels
with one table have one fingerprint (`same_fingerprint`). It is taken on a few inputs, a few cells of each store and a
few trips of each sum, so two kernels that differ can share one.

- The cells of a store need no form: which of them are kept is read off the set of cells (`no_order`).
- The trips of a sum's loop and the steps of a state are sampled after the steps on loops (`shrunk_same`, `few_steps`).
  So two spellings that those steps bring to one range meet, and two that they do not are a lost match and never a
  wrong one.
- Every rule for what is kept is one statement: the key tells how the domain is cut, and the kept places tell any two
  functions of the class apart (`one_key` in `Core/TestSets`). "The rules as one statement" in
  [`ARCHITECTURE.md`](../../ARCHITECTURE.md) has the condition of each rule, and what the statement does not cover.
- The key holds two things for each stored cell: its value in the runs, and a second hash that takes no side of a choice.
  A run takes one arm, and the other may differ unseen. With one second hash both arms are the same, whatever the tests
  answer (`both_arms`). A comparison is a value in it, and nothing is drawn. Choices are read in one form ahead of the
  key (`written`), since the second hash knows only some of the laws of a choice.

**A walk decides** (`Core/Walk`). It goes through two kernels side by side and matches their buffers. Where it says yes,
they are the same kernel (`kernels_same`).

- It compares the kernel as read, ahead of naming and rolling: every stored cell, with the value of each cell that it
  loads. It never compares written bodies. So what a writer is free to do costs no match.
- A no means "not told", and not "two kernels". It is logged and counted, and the two stay two until someone looks.

**A writer writes a body.** It owes three things, and no more:

- The body computes the table of the kernel. That is always checked (`checked`), and a body that fails is refused.
- It is a function of its input, with no random choice.
- Every load stands behind the store of its cell. Then the body, run in the order written, computes its table
  (`any_order`, `run_solves`).

**A kernel is named by an exact hash of its stored body.** The fingerprint finds the candidates and the walk decides. A
kernel that is the same as a stored one takes the name of that one, and the stored body is compiled (`enter_right`).

## 3. The steps a writer may take

Each step is proved right, and a body that right steps reach computes the table at every size (`steps_right`). None of
them has to be taken. Which steps the writer takes, and in what order, is the compiler's own, fixed and with no knob. It
is judged by what the kernels cost and is no part of this theory.

| Step | It is right where | Proved by |
| --- | --- | --- |
| Move, turn, swap or split loops, or join them | each old trip is one new trip with the same work | `step_keeps`, `moved`, `swapped`, `in_digits` |
| Take an operand out of a loop | it has one value at every trip | `out_of_loop` |
| Give a value a name and load it | the walk matches the two values | `call_right`, `named_right` |
| Make copies one loop | the walk matches each copy with the body at its trip | `copies`, `stores`, `operands` |
| Make a chain or a prefix sum a loop with a state, one step at a time or several | each step loads the result of the one before | `rolled`, `running`, `together` |
| Write what the branches of a choice share outside of it | it is written alike in the arms that are joined | `join_says`, `written_says` |
| Put operands or statements in another order | operands: always. Statements: every load stays behind its store | `one_hash`, `any_order` |
| Let nests share a loop | every load stays behind its store | `legal_exactly` |

Numbers are exact in all of this, so a rewriting by the laws can still move the last digits of a float. Two theories
beside this one bound by how much, one with FAST_MATH off and one with it on, and
[`rewritings.json`](../../rewritings.json) has the cost of each rewriting and what the compiler does today.

## 4. What each part sees

A law that the fingerprint knows and the walk does not is a pair that is proposed and then not told.

| Law | Fingerprint | Walk |
| --- | --- | --- |
| The operands of a sum, a product and a maximum have no order | yes | pairs them in any order |
| `x == y` is `y == x` | yes | pairs the two sides in either order |
| Equal operands: a multiple, a power, once in a maximum | yes | compares what it is given |
| A multiple goes through a sum and a product | yes | yes, the one law it knows |
| Rounding, infinity, a minimum as a maximum | yes | no |
| A stored cell is read as its value, and on a cycle in the written order | yes | compares the mark |
| A choice on a loaded value | takes one branch in each run, and in the second hash has both as they stand | compares it as it stands |
| The names of buffers and sizes | reads none | matches them |

## 5. The choices

All else follows from the rule and the laws. These 11 do not: another answer would be consistent too. "Decisions" in
[`ARCHITECTURE.md`](../../ARCHITECTURE.md) has the owner's words and the costs. The ones marked *(decided for the
owner)* were settled under the owner's word "Make simple decisions for me", and the owner may undo them.

| | Choice | It changes |
| --- | --- | --- |
| 1 | A named size is at least 1 | the meaning |
| 2 | Numbers are exact, and a sum or a product is rounded once | the meaning |
| 3 | A maximum over a loop starts from the lowest finite number of its type | the meaning |
| 4 | A loaded value is finite | the meaning |
| 5 | A stored cell is read as its value | the meaning |
| 6 | Outputs are renamed by role, as inputs are | which kernels are one |
| 7 | A loop that the body has is a value, and is not merged into the sum that reads it | what is read, so how often two spellings meet |
| 8 | A fingerprint keeps the corners of a buffer's stored cells with their neighbours *(decided for the owner)*, and of a sum's loop the first two and last two trips of each stretch where its tests answer one way, each hashed with its place *(the owner: "Confirm the refinement of first and last two trips", 2026-12-28)*. More than these four where the loads or a number in the trip ask for it *(the owner: "Confirm the addition to first and last two trips", 2026-12-28)*. Each summand is folded by itself *(decided for the owner)* | how often a walk is needed |
| 9 | The sizes it runs: multiples of 430,080, large primes, 1, 2 and 3, some in the middle, and all sizes equal once *(decided for the owner)* | how often a walk is needed |
| 10 | It takes 16 runs, with a fixed way to draw the numbers *(decided for the owner)* | how often a walk is needed |
| 11 | The check in a compile takes a sample of the cells | how often a fault is seen |

## 6. What it refuses

A refusal costs a match or a faster body, and never a value. The kernel is then compiled as it came.

- A store at a loaded place, and two stores that may fill one cell. There the order of execution is the meaning.
- A loop that a sample can not speak for, as one with a test on two loops. "A loop with tests" in
  [`ARCHITECTURE.md`](../../ARCHITECTURE.md) has the sentence.
- A step on loops whose question is not answered with yes, and a large loop for which no structure is found.
- A run that has no answer, as a quotient by 0.

**A refusal follows from what is computed, never from how it is written** *(decided for the owner)*. There are two
breaches. The steps on loops can fail for a large loop in one spelling and not in the other. And the walk has a budget
of steps, which many tests in one value can use up: past it the answer is "not told".

## 7. What is open

- **The body the writer keeps is right at every size from 1 where every step is** (`steps_right`). For three things that
  is not proved: which loops the cell of a name has, a value with a test on a loaded number, and the walk with a size in
  an index. There `checked` speaks of one choice of numbers, and a compile checks the sizes it picks and a sample of
  cells. That each loop step, roll and name is a right step is argued from its theorem. It matters, since a kernel with
  a named size is compiled once and then served at every size.
- The proofs still start a maximum from `-1e30`. That changes together with the compiler.
- That a program answers the questions about loops rightly. The proofs take its answers as given.
