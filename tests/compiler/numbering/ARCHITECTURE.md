# The comparison cases

What the comparison the subroutine rule makes says of the values of one body, kept as data. A case is a body and what
the comparison must say of some of its values: that they are calls of one subroutine, with what each passes for
each parameter of it, or that none is a call of another. The crate test `normalize::cases::the_comparison_cases_hold`
replays every case file under `cases/`. It reads no golden, needs no GPU, and runs in a few seconds.

## The comparison

Two values are calls of one subroutine where they are one block once their integers are left out (`by_value` in
`normalize/outline.rs` of the `emmy-ir` crate). Each value is read with every expression of the coordinates around it an
argument, and an integer that is not the same at each value is one more. A value that is another at one integer of a
coordinate is put there first (`at_their_integers` in `normalize/repeated.rs`), since the normal form has simplified it
there. What multiplies a coordinate a value folds over, a loop's extent and a constant of a value are no arguments. The
parameters are the ones the rule gives the subroutine: of the arguments and their digits, those of the smallest box
every argument is computed from (`normalize/solve.rs`). A verdict is asked with each buffer going with itself. One that
says `over other buffers` is asked as the rule groups its values: a buffer goes with another, and values over other
buffers are calls of one subroutine only where theirs stands over one box.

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
- `same`: the values named are calls of one subroutine. Each line says what a value passes for each parameter of it.
  The parameters are compared in any order, column by column, each in the one spelling of a sum.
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
