# The comparison cases

What the value numbering says of the values of one body when what stands at an index position is an argument, kept as
data. A case is a body and what the numbering must say of some of its values: that they are one value, with what each
passes for each parameter and the constants they all pass, or that each is another value. The crate test
`numbering::cases::the_comparison_cases_hold` replays every case file under `cases/`. It reads no golden, needs no GPU,
and runs in a hundredth of a second. No pytest replays the set: the extension does not expose this numbering.

## The comparison

The numbering with arguments apart (`Parameters::Arguments` in the `emmy-ir` crate) leaves out of a value's number
what stands at each place of an index: a coordinate expression, or a constant, which stands where a coordinate may.
Each place is an argument of its own and is never joined with another place by what stands there, so a read at
`(i, i)` and one at `(i, j)` are one value. A test on coordinates keeps what it compares, and its sides are arguments.
Where a reduce folds part of an index, every part of it that reads no folded coordinate is an argument, and of a sum,
the terms that read none and the integer are one argument together: a window at another token, read through a test on
the token and the tap, is the window at any token. What a read stands behind, a store ahead of it, is no part of the
number. A loop's extent and range, a multiple of a coordinate a reduce folds over, and every constant of a value stay in
the number.

The replay reads values of one number as calls of one value (`calls`): an argument every value passes one constant at
stays that constant, arguments every value passes one thing at are one parameter, and every other argument is a
parameter of its own. This mapping is the replay's alone. The subroutine rule asks the values of one number, and the
values that read the same buffers and compute their value by one operation, which is where a copy the simplifier folded
stands; it finds where one value is another from their accesses and proves it by the normal form of their storing
kernels.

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
<a body, numbered as it is written>
# same
s(i, j)
t(7, j)
constants: 0, 0
# apart
p q
```

- `body` is read as written and not normalized: a case says what the numbering gives the body the rule would read, so
  where the normal form spells a value otherwise, the case writes it as the normal form does.
- `same`: the values named have one number. Each line says what a value passes for each parameter. The parameters are
  compared in any order, column by column, each argument in the one spelling of a sum. `constants:` lists the constants
  every value passes alike, in any order; none where the line is left out.
- `apart`: the values named on the line have numbers that differ, each from every other.

## The marks

A verdict header that ends in `xfail: <reason>` is a strict expected failure: the verdict must not hold, and one that
holds fails the run. The reason is one line that says what the numbering does instead.

- **Never add a mark to make a red verdict green.** A verdict with no mark that fails is a regression of the
  comparison.
- **A marked verdict that holds loses its mark in the change that made it hold.**
- The open cases are `grep -l xfail cases/`.

## Beside this set

The forms set (`tests/compiler/forms/`) holds the forms the whole normal form gives, subroutines included: which values
the rule makes one subroutine follows from this comparison and from which of them are repeated work. A case here says
only whether values are one computation and how each is called.
