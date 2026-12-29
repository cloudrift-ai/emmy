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

**A key is computed** (`Core/Hash`). It is a hash of the table, and its combining steps follow the laws. Kernels with
one table have one hash (`same_fingerprint`). A table is too long to list, so the trips and cells are not all run.

- *With every trip free* a loop is read once, and its trip is a name (`Core/FreeTrips`). Loops are brought to one form
  ahead of that. Two spellings that these steps do not bring together are a lost match and never a wrong one.
- *A run of a few trips and cells* is for a check, and no key. The cells of a store need no form there (`no_order`), and
  the trips of a sum are taken after the steps on loops (`shrunk_same`, `few_steps`). When a few places are enough is
  one statement: they tell any two functions of the class apart (`one_key` in `Core/TestSets`).
- The key holds a second hash for each stored cell, which takes no side of a choice. A run takes one arm, and the other
  may differ unseen. With one second hash both arms are the same, whatever the tests answer (`both_arms`). Choices are
  read in one form ahead of the key (`written`).

**The key decides.** *(the owner)* With every trip free, one key is one value at every trip (`free_key`). If all labels
of a kernel differ, one key is one kernel, and the labels say which buffer is which (`free_kernel`). Nothing is compared
behind it.

- Where two buffers share a label the key only proposes. The search over their orders goes on until none do.
- A reader hands the key all that the kernel says, or refuses the kernel. What it leaves out no theorem sees.
- The key is that of the kernel as read: every stored cell, with the value of each cell that it loads. It is never that
  of a written body. So what a writer is free to do costs no match.
- A named size is kept free too, and then one key is one kernel at every size (`free_kernel`). A list of sizes computes,
  and it settles no test, clamp or quotient. It is a test of a program, and no part of a key.
- Two keys mean "not told", and not "two kernels". The two stay two until a step ahead of the key brings them together.

**A writer writes a body.** It owes three things, and no more:

- The body computes the table of the kernel. That is always checked (`checked`), and a body that fails is refused.
- It is a function of its input, with no random choice.
- Every load stands behind the store of its cell. Then the body, run in the order written, computes its table
  (`any_order`, `run_solves`).

**A kernel is named by an exact hash of its stored body.** The key finds the stored body. A kernel with the key of a
stored one takes the name of that one, and the stored body is compiled.

## 3. The steps a writer may take

Each step is proved right, and a body that right steps reach computes the table at every size (`steps_right`). None of
them has to be taken.

| Step | It is right where | Proved by |
| --- | --- | --- |
| Move, turn, swap or split loops, or join them | each old trip is one new trip with the same work | `step_keeps`, `moved`, `swapped`, `in_digits` |
| Take an operand out of a loop | it has one value at every trip | `out_of_loop` |
| Give a value a name and load it | the two values have one key, with the buffers of the first renamed | `free_key`, `named_value` |
| Make copies one loop | each copy is the body at its trip, with its arguments put in | `copies`, `stores`, `operands` |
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
- "The rules as one statement" and "A loop with its trip kept free": what a key reads, and what it asks for.
- "What a reader must hand the key": where a wrong match comes from, and which buffer is which.
- "How far a rewriting moves a result": numbers are exact on this page, and there is what a float costs.
- "A body that is right at every size" and "What is not covered": what is open.
