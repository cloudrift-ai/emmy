# The small theory, on one page

## 1. The one rule

A loop nest, a box of cells, a table of values and a kernel are descriptions. Each one says something, and many say the
same thing. **The form is read off what is said, and never off how it was written.**

A reader guesses a description, checks that it says exactly the given thing, and takes the first guess that does. Two
ways of writing one thing then get the same form, because the reader cannot see the difference. That is the whole proof
that a form is unique (`Reader.one_form`). A guess may miss. If the last guess is the full list of what is said, a miss
makes the form longer and never makes a second one.

The main proof follows the same rule. What a kernel says is its table: for each output cell, its term over the inputs.
The proved normal form is read off that table.

## 2. What it covers

- **Four readers:** a box of cells (`Box`), a nest of loops (`Nest`), a function on a range (`Values`), and a family of
  any of these with a size in it (`Sizes`). For each, one theorem says when the guess is right.
- **Repeated work** is a class of trips that pass the same arguments (`Partition`).
- **Parts are one loop** when they make up a guessed shape (`Parts`).
- **A reader of a stored cell is tied to its writer** by a function on trips, and there is one (`Ties`).

37 cases are known where one computation got two forms. 19 of them come from a step that looked at the spelling where
one of these questions decides. They are 82% of the hits in chains over the parts of a transformer layer, and 27% in the
list of small kernels.

16 more are outside the readers. Each was written as a pair of small kernels and given to the proved form.

- **11 are settled by the table alone:** terms, the pairing of like operands, the order of stores.
- **5 have one table too, and needed a decision on what to write.** Two ask which nests share a loop: the level rule
  says it. Three load a cell that the kernel stores: such a load stands for the value of the cell (section 3).

Of the last two, one has a loop that no digits serve, and one has a form that follows the bound of a named size (section
4).

The rule gives one form, not always a short one. In `X[i] + X[3 - i]` the two loads change places half way, and the
proved form spells their places by a long index.

## 3. A stored cell is read as its value

A load of a cell that the kernel stores stands for the term of that cell. So the meaning stays the table of the main
proof, and nothing is added to the opset. A kernel that loads `s[t + 1]` back and one that passes the value on have one
table, and so one form. Loads of stored cells stand only in a form, which may name a stored value and load it. The level
rule for sharing reads those.

The cost: read through to the inputs, a running sum is a sum of its own for each cell, unless a reader finds the step
again. That form is longer, and it is still one form.

## 4. A named size

A kernel with a size `N` says one thing for each `N` from 1 on, since a loop takes at least one trip. Two such kernels
are one computation when they say the same at every size. **The guess looks at large sizes, and the check at every
size.** The guess is the description with `N` in it that a reader gives from some size on. It is the form where it is
right at every size from 1 on. Otherwise that reader has found none, and the long form stays. No least size is part of a
form.

- `N` and `max(N, 3)` differ at 1 and 2. They are two computations and have two forms.
- A side of `N` cells shows no direction at size 1. The larger sizes give the description, and it is right at 1 too.

`everySize` is this reader, and `everySize_finds` says when it finds the description. That a reader exists is all that
is proved: the check at every size is a question for the decision procedure.

The cost: a shape that is one description only from some size on, and another below it, has only the long form.

## 5. What it assumes

Two gaps stand between this page and a normalizer that follows it.

- **The checks are left to a decision procedure,** and nothing here proves that it answers rightly. Lean has proved that
  only for comparisons of two coordinates (`Difference`).
- **No test holds the procedure to listed values yet.** That test is the first thing to add: small sets, each question
  answered by the procedure and by listing the points.
