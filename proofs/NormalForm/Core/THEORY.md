# The design in force, on one page

## 1. The one rule

A kernel says one thing and can be written in many ways. What it says is its *table*: for each stored cell, its term
over the inputs, up to the laws. **Whatever is decided about a kernel is read off what it computes, and never off how it
was written.** Two spellings then get one answer, because nothing that decides can see the difference. There is one
exception, and it is a choice: number 11 below.

The main proof has this rule in full: every kernel of its opset has one normal form (`uniqueness`, `existence`). A
compiler can not list every cell, so the design has three parts.

## 2. The three parts

1. **A fingerprint proposes** (`Core/Hash`). It is a hash of the table, and its combining steps follow the laws. It is
   taken on a few inputs, a few cells of each store and a few trips of each sum. Equal kernels have one fingerprint
   (`same_fingerprint`). With a few trips this asks that their loops are first brought to one structure (`shrunk_same`).
   Two that differ can share one, by chance or because of what was left out.
2. **A walk decides** (`Core/Walk`). It goes through two kernels side by side and matches their buffers. Where it says
   yes, they are the same kernel (`kernels_same`). Where it says no, they may still be: the pair is logged.
3. **A writer writes one body** (`Core/Repeats`, `Core/Roll`, `Core/Steps`, `FewestOverAll`). It brings the loops to one
   structure, names what is computed twice, rolls chains and picks the loop tree. It may guess, since its body is
   refused if the fingerprint changes (`checked`). A fault here costs a second body or a slower one. It costs a wrong
   value only where the check misses it, and the check in a compile looks at a sample of the cells.

**A body runs in the order written, and that computes its table** where every load stands behind the store of its cell
(`any_order`, `run_solves`). Every such order gives one table. So this is the one duty of whoever orders the statements
of a body.

**A kernel is named by an exact hash of its stored body.** The fingerprint only finds the candidates for the walk. A
kernel that is the same as a stored one gets the name of the stored one. `enter_right` proves the lookup right, with the
fingerprint in the name or without it.

## 3. Where each rule lives

A rule that stands in two columns has to be the same rule in both. A new rule belongs in one of the three, and never in
a fourth place.

| Rule | Fingerprint | Writer | Walk |
| --- | --- | --- | --- |
| The operands of a sum, a product and a maximum have no order | yes | sorts them | pairs them in any order |
| Equal operands: a multiple, a power, once in a maximum | yes | writes it so | compares what is written |
| A multiple goes through a sum and a product | yes | the first operand of a named sum has 1 | yes, the one law it knows |
| Rounding, infinity, a minimum as a maximum | yes | fewest minus signs | no |
| A stored cell is read as its value, and on a cycle in the written order | yes | yes | compares the mark |
| A value outside its loop, digits, the order of loops, rolled chains | no | yes | no |
| A choice is written once, outside what every branch has | takes one branch in each run | yes | compares it as it stands |
| Names, the loop tree, the order of a set | no | yes | matches names only |
| A few trips, a few sizes | yes | no | no |

**One order for every set.** Operands, statements, names, sibling loops, tests and buffers are sets. Each is written in
the order of its fingerprints, under one numbering of the buffers (`one_text`, `key_right`). The order of the loops
follows it too wherever a tie is free *(decided for the owner)*. No set needs a rule of its own. This rule puts members
in order and never chooses between two structures: a tie between two structures, as two ways to roll a chain, is one of
the choices below.

## 4. The choices

All else follows from the rule and the laws. These 27 do not: another answer would be consistent too. "Decisions" in
[`ARCHITECTURE.md`](../../ARCHITECTURE.md) has the owner's words and the costs. The ones marked *(decided for the
owner)* were settled under the owner's word "Make simple decisions for me", and the owner may undo them. Text means that
one body is written in place of another that computes the same.

| | Choice | It changes |
| --- | --- | --- |
| 1 | A named size is at least 1 | the meaning |
| 2 | Numbers are exact, and a sum or a product is rounded once | the meaning |
| 3 | A maximum over a loop starts from the lowest finite number of its type | the meaning |
| 4 | A loaded value is finite | the meaning |
| 5 | A stored cell is read as its value | the meaning |
| 6 | Outputs are renamed by role, as inputs are | the meaning: which kernels are one |
| 7 | The loop tree has the fewest loops, over every legal order of the nests | the speed |
| 8 | Of trees with as many loops, the one that shares tied loops first | the speed |
| 9 | Then the least order of the loops, by the rule for a set, then the earliest places | the text, seldom the speed |
| 10 | No loop is cut to fit another nest | the speed |
| 11 | A loop that the body has is a value, and is not merged into the sum that reads it | the speed, and one table can get two bodies |
| 12 | A part that two sums share has no name | the speed |
| 13 | A sum and its multiple are one value | the speed and the rounding |
| 14 | The first operand of a named sum has the multiple 1 | the text and the rounding |
| 15 | A factor taken twice gets no name for that, and the power is written | the text |
| 16 | When one value is named, all of its kind are | the speed |
| 17 | Every chain of two links or more is one recurrence, whether or not anything moves. Where its copies are not all one loop, it is cut into the fewest pieces, then the fewest loops, then from the smallest seed with the most steps | the speed and the text |
| 18 | At a tie, the first start and then the shortest step or the least stride | the text, seldom the speed |
| 19 | A sum that is multiplied at each step is a state | the speed and the rounding |
| 20 | A state is cut at its seed, and a seed without a cell is written as the seed | the text |
| 21 | An operation that every branch of a choice has is written once, outside | the speed and the text |
| 22 | Of a minimum and a maximum, the one with the fewest minus signs | the text |
| 23 | Where both have as many, the maximum *(decided for the owner)* | the text |
| 24 | A fingerprint keeps the corners of a buffer's stored cells with their neighbours, and the first two and last two trips of a sum's loop *(decided for the owner)* | how often a walk is needed |
| 25 | The sizes it runs: multiples of 430,080, large primes, and 1, 2 and 3 *(decided for the owner)* | how often a walk is needed |
| 26 | It takes 16 runs, with a fixed way to draw the numbers *(decided for the owner)* | how often a walk is needed |
| 27 | The check in a compile takes a sample of the cells | how often a fault is seen |

## 5. What it refuses

A refusal costs a match or a faster body, and never a value. The kernel is then compiled as it came.

- A store at a loaded place, and two stores that may fill one cell. There the order of execution is the meaning.
- A step on loops whose question is not answered with yes, and a large loop for which no structure is found.
- A run that has no answer, as a quotient by 0.
- A value with too many tests that can not be taken apart.

**A refusal follows from what is computed, never from how it is written** *(decided for the owner)*. So a limit on tests
counts those that a value depends on after the laws. A test that takes one side in every run is no refusal. One breach
is left: the large loop. The steps on loops can fail on one spelling and not on the other.

## 6. What is open

- **The body the writer keeps is right at every size from 1 where every step is** (`steps_right`). For three things that
  is not proved: which loops the cell of a name has, a value with a test on a loaded number, and the walk with a size in
  an index. There `checked` speaks of one choice of numbers, and a compile checks the sizes it picks and a sample of
  cells. That each loop step, roll and name is a right step is argued from its theorem. It matters, since a kernel with
  a named size is compiled once and then served at every size.
- How many tests a value may have before it is refused. That waits for a count.
- The proofs still start a maximum from `-1e30`. That changes together with the compiler.
- That a program answers the questions about loops rightly. The proofs take its answers as given.
