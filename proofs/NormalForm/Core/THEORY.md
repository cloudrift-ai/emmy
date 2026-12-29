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
  functions of the class apart (`one_key` in `Core/TestSets`).
- The key holds two things for each stored cell: its value in the runs, and a second hash that takes no side of a
  choice. A run takes one arm, and the other may differ unseen. With one second hash both arms are the same, whatever
  the tests answer (`both_arms`). Choices are read in one form ahead of the key (`written`).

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
them has to be taken.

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

Beside these steps, two loops can be one pass where a recipe says so: a softmax with attention, and a variance
(`one_pass` in `Core/Twist`). A recipe matches where the pass of the summand is that of its pattern, and it is a
rewriting with a cost in rounding and no law, so it never makes two kernels one.

## 4. Where the rest is

[`ARCHITECTURE.md`](../../ARCHITECTURE.md) has all else, under these headings:

- "Decisions": every choice that does not follow from the rule and the laws, whose it is, and what was ruled out.
- "The rules as one statement" and "A loop with tests": what a fingerprint keeps, and which loops it refuses.
- "Two kernels compared by a walk": which laws the walk knows, and what a yes covers.
- "How far a rewriting moves a result": numbers are exact on this page, and there is what a float costs.
- "A body that is right at every size" and "What is not covered": what is open.
