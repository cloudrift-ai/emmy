# The small theory, on one page

This is a candidate. It stands beside the old proofs and replaces none of them yet.

**The idea.** A loop nest, a box of cells and a table of values are descriptions. Each one says something: a set of
trips, a set of cells, the values of a function. Many descriptions say the same thing. The trouble with corner cases
came from comparing descriptions. The small theory never does that.

**One rule.** The form is read off what is said, and never off how it was written. The reader guesses a description,
checks that it says exactly the given thing, and takes the first guess that does. Two ways of writing one thing then get
the same form, because the reader cannot see the difference. That is the whole proof of uniqueness, and it is one line.

**A miss is harmless when the last guess is a plain list.** The reader may fail to find a short form. If the last guess
is the full list of what is said, the form is then longer, and still the only one. A new kind of description goes after
the old short ones, and no old form changes.

**Repeated work.** The arguments of a value put the trips into classes: two trips are in one class when they pass the same
arguments. Work repeats when some class has two trips. Any names for the classes will do as parameters. A line, a quotient
with its remainder, a flat index and the digits of a number are four examples of this, not four rules.

**Joining loops.** Parts are one loop when they make up a shape that the reader guesses. Three questions tell: is a part
outside the guess, do two parts overlap, is something of the guess missing. Each asks whether a set is empty. Counting is
a shortcut for one of them.

**Three readers.**

- *A box of cells.* The least cell is the corner. The least other cell gives the first direction. The cells with none one
  step before them are the box of the other directions, so the reader goes on with those.
- *A nest of loops.* Take the trips of the outer loops, and at each of them the first and the last number of the inner
  loop. The two ends are functions of the outer trips, and are read in the same way. Nothing has to be said about empty
  loops or empty ranges, since a set of trips does not have them.
- *A function on a range.* Try a table with few values and a period, from the shortest on. The full list of values is the
  last guess, so there is always a form.

**Where it stops.**

- The check must be answered every time. A check given up for time may be answered for one way of writing and not for
  another.
- A full list is no answer for large or named sizes. If the kernel then stays as it was written, two forms are possible.
  How often that happens has to be counted on real programs.
- With a named size the reader is asked at every size. It gives one description with the name in it only from some size
  on: from 2 for a triangle and for a box with independent directions, later for others. Below, the form is another one.
  Two numbers that are functions of the size are compared from that least size on, so it is part of the question.
- The guesses may read the set alone, not the parts it came in.
- It assumes that the decision procedure answers the check rightly. Lean has proved that only for comparisons of two
  coordinates.
- It says nothing on the terms a value is made of, on the order in which cells are read and written, on state, or on
  which loops may be shared. Nearly half of the known cases of two forms are of these kinds, and most of the open ones.
- It does not say which functions an expression can be, and does not touch the main proof. Those stay.

`lake build --wfail NormalForm.Core` checks all of it.
