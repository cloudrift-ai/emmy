# The design in force, on one page

## 1. The one rule

A kernel says one thing and can be written in many ways. What it says is its *table*: for each stored cell, its term
over the inputs, up to the laws. **Which kernel it is, is read off what it computes, and never off how it was written.**

**No particular body is asked for.** *(the owner)* "Stop requiring one body, remove all rules." Two spellings of one
kernel are one kernel, and may still be written as two bodies. Which of two bodies with one table is the right one has
no answer to check against, so the theory does not pick.

The main proof is about the first half. Every kernel of its small opset has one normal form (`uniqueness`, `existence`),
so there the table settles what is the same. A compiler can not list every cell, so it computes a key.

## 2. The key decides

*(the owner)* A key is a hash of what a kernel stores, and its combining steps follow the laws (`Core/Hash`). **If two
kernels have one key, they are one kernel,** and nothing is compared behind it. Two keys mean "not told", and not "two
kernels".

- **Every trip is free** (`Core/FreeTrips`). A loop is read once, with a name for its trip. A loop never takes the name
  of a loop around it that its body depends on. Then one key is one value at every trip (`free_key`).
- **A sum from `a` to `b` may be `S(b) - S(a)`,** with `S` the running sum, where `a` is known to be no more than `b`
  (`Core/RunningSum`). Then a loop that is cut, moved or turned has the key of the loop it came from.
- **Every named size is free** in the same way, so one key is one kernel at every size (`free_kernel`). A test, a clamp
  or a quotient on a size stays as it is written, unless it comes out one way at every size.
- **Buffers go in by label,** and never by name. If all labels of a kernel differ, they say which buffer is which. Where
  two share a label the key only proposes, and the search over their orders goes on until none do.
- **A choice on a loaded value** goes into a second hash, which takes no side. With one second hash both arms are the
  same, whatever the tests answer (`both_arms`). Choices are brought to one form ahead of the key (`written`), and so
  are loops. Two spellings that this does not bring together are a lost match, and never a wrong one.
- **A reader hands the key all that the kernel says, or refuses the kernel.** What it leaves out no theorem sees. It
  hands over the kernel as read, and never a written body, so what a writer is free to do costs no match.

*What is not covered:* that a hash tells two values, and that a reader reads rightly. `free_key` has recurrences, and no
loop with a carried state, no type, no window, no test on a loaded value, and no load of what the kernel stores.

**A writer writes a body.** It owes three things, and no more:

- The body computes the table of the kernel. That is always checked, on a sample of its cells, and a body that fails is
  refused. `checked` is about a check of every trip.
- It is a function of its input, with no random choice.
- Every load stands behind the store of its cell. Then the body, run in the order written, computes its table
  (`any_order`, `run_solves`).

*The check runs both bodies on one list of cells,* so it needs no form of the loops, and no rule says which cells. It
finds a fault of a program where it meets it, and proves nothing.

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
| Write a body from the key's text, with loops shared and ordered in any way | the nest fits the text: each name stands behind what it is computed from | `read_back`, `computes`, `one_key`; the fewest loops: `fewest` |

Beside these steps, two loops can be one pass where a recipe says so: a softmax with attention, and a variance
(`one_pass` in `Core/Twist`). A recipe matches where the pass of the summand is that of its pattern, and it is a
rewriting with a cost in rounding and no law, so it never makes two kernels one.

## 4. Where the rest is

[`ARCHITECTURE.md`](../../ARCHITECTURE.md) has all else, under these headings:

- "Decisions": every choice that does not follow from the rule and the laws, whose it is, and what was ruled out.
- "The key": what it reads, why it is right, and what it asks for. It ends with two lists of where a wrong match comes
  from: "What a reader must hand the key" and "What the key's own code must get right".
- "Runs that are no part of a key": what tests a program or checks a body, and decides nothing.
- "How far a rewriting moves a result": numbers are exact on this page, and there is what a float costs.
- "A body that is right at every size" and "What is not covered": what is open.
