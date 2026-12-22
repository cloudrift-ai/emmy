# The comparison cases

What the comparison the subroutine rule makes says of the values of one body, kept as data. A case is a body and what
the comparison must say of some of its values: that they are calls of one of them, with what each passes for each
parameter of that one, or that none is a call of another. The crate test `normalize::cases::the_comparison_cases_hold`
replays every case file under `cases/`. It reads no golden, needs no GPU, and runs in a few seconds.

## The comparison

A value's number is what it computes of its arguments, taken once. Two values of one number are asked where the one
is the other from their arguments, position by position, and the call is proved where the arguments agree there. Where
the numbers differ, the accesses of the two say where (`normalize/mapping.rs` in the `emmy-ir` crate):
each access of the value called goes with an access of the same buffer of the other, each entry of an index set equal to
the other's is an equation over the integers, solved for the parameters of the value called. A sum an entry divides by a
constant is a quotient and a remainder of its own, an equation whose parameter stays below a multiple is read as such a
pair, and two entries that hold a choice say what their values say, each against the same of the other, and what their
tests compare; any other part that is no sum gives no equation. That answer is proved by the normal form of the kernels
that store the two over the other's parameters, and a call is one the rule takes only where the box of the two reads
no further than they do. The parameters are the rule's: the digits of what a value reads, as
`normalize/arguments.rs` says; an argument holds the offset it reads them at. A
verdict is asked as the outline asks when it makes the subroutines, each buffer going with itself. One that says `over
other buffers` is asked as the rule groups its values: the buffers only one value reads go with one another in the
order the two first read them, and the two are one value only where they stand over one box. The state of a recurrence
goes with another buffer only in a value of its own step, which the forms cases `step_of_two_recurrences` and
`fold_over_two_states` hold: the rule tells a state and its step from the kernel it reads, and a case here is a body
alone.

## What earns a case

A decision about which values are one computation: one a forms case or a crate test holds, or one that follows from
what keeps the comparison exact (two values that differ in what a reduce folds, an operation, a buffer or a constant of
a value). A pair whose answer nobody decided is not a case: it goes on the list of open questions of the work that
meets it. One case per decision.

## The case file

`cases/<name>.loop` is a few lines of prose, then sections:

```
# What the case holds, and the decision behind it.
# body
<a body, read as it is written>
# same
s(i, j)
t(7, j)
# apart
p q
# apart over other buffers
s u
```

- `body` is read as written and not normalized: a case says what the comparison gives the body the rule would read, so
  where the normal form spells a value otherwise, the case writes it as the normal form does.
- `same`: the values named are calls of one of them. Each line says what a value passes for each parameter of that
  one. The parameters are compared in any order, column by column, each in the one spelling of a sum.
- `apart`: none of the values named on the line is a call of another.
- `same over other buffers`, `apart over other buffers`: the same two verdicts, asked as the rule groups its values.

## The marks

A verdict header that ends in `xfail: <reason>` is a strict expected failure: the verdict must not hold, and one that
holds fails the run. The reason is one line that says what the comparison does instead.

- **Never add a mark to make a red verdict green.** A verdict with no mark that fails is a regression of the
  comparison.
- **A marked verdict that holds loses its mark in the change that made it hold.**
- The open cases are `grep -l xfail cases/`.

## Beside this set

The forms set (`tests/compiler/forms/`) holds the forms the whole normal form gives, subroutines included: which values
the rule makes one subroutine follows from this comparison and from which of them are repeated work. A case here says
only whether values are one computation and how each is called.
