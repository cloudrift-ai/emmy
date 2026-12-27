# The small theory, on one page

This is a candidate. It stands beside the old proofs and replaces none of them yet.

## 1. The one rule

A loop nest, a box of cells, a table of values and a kernel are descriptions. Each one says something, and many say the
same thing. **The form is read off what is said, and never off how it was written.**

The reader guesses a description, checks that it says exactly the given thing, and takes the first guess that does. Two
ways of writing one thing then get the same form, because the reader cannot see the difference. That is the whole proof
of uniqueness. A guess may miss. If the last guess is the full list of what is said, a miss makes the form longer and
never makes a second one.

The main proof follows the same rule. What a kernel says is its table: for each output cell, its term. The proved normal
form is read off that table.

## 2. What it covers

Three readers: a box of cells, a nest of loops, and a function on a range. Beside them, repeated work is a class of
trips that pass the same arguments, and parts are one loop when they make up a guessed shape.

Of the 37 known cases of two forms, 19 come from a step that looked at the spelling where one of these questions decides.
They are 82% of the hits in chains over the parts of a transformer layer, and 27% in the list of small kernels.

## 3. What it does not cover

16 more cases are outside the three readers. Each was written as a pair of small kernels and given to the proved form.

- **11 are settled by the table alone** (4 of them open): terms, the pairing of like operands, the order of stores. The
  proved form already says which kernels are one. The compiler does not read it off the table yet.
- **5 need something the proved form does not hold** (4 of them open): which nests share a loop, and which values are
  kept. The two spellings have one table in these cases too, so nothing says that they differ. What is missing is a
  decision on what to write. Three of them load a cell that the kernel stores, which the proved kernels cannot do. They
  were tested with such a load as an input of its own.

One case more has a loop that no digits serve, and one has a form that follows the bound of a named size.

The rule gives one form, not always a short one. In `X[i] + X[3 - i]` the two loads change places half way, and the
proved form spells their places by a long index.

## 4. What it assumes

- The decision procedure answers every check, and rightly. Lean has proved that only for comparisons of two coordinates.
- No test compares the procedure with a list of values. That test is missing, and is the first thing to add.

## 5. Named sizes

With a named size the form is one description only from some size on: from 2 for a triangle, later for others. What a
decision then means is open, and the choice is the owner's:

- *All sizes.* Nothing to state, but a shape that changes at size 1 has no single form.
- *Large sizes.* Such shapes have one, but the form does not say from where.
- *From a stated least size.* Exact, but that size is a part of the form, and smaller sizes need an answer of their own.

## 6. Three levels

| | Lines | Old statements | What goes |
| --- | --- | --- | --- |
| 1 | 18,834 | 292 | nothing |
| 2 | 17,577 | 214 | what follows from the small theory, and that a writing is the only one |
| 3 | 13,311 | 142 | also the formulas for one question, and the block on ranges that follow a loop |

The three main theorems are the same at every level. At level 3 the decision procedure answers in place of 43 results, so
section 4 weighs more there. Removing a result is the owner's decision. Levels 2 and 3 are trial branches.

`lake build --wfail NormalForm.Core` checks all of it.
