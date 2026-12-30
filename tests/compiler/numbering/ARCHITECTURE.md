# The comparison cases

Which values of one body are one value, and at what coordinates of each, kept as data. The crate test
`normalize::cases::the_comparison_cases_hold` replays every case file under `cases/` on the key
(`emmy_ir::fingerprint`). It reads no golden, needs no GPU, and runs in a few seconds.

A value at a coordinate is a kernel that stores it there, so what tells two values is what tells two kernels: the key, and
what they hold in runs over every cell. The set was written for the comparison of the rule that chose a kernel's
subroutines. That rule is gone (the owner, 2026-12-28: "Stop requiring one body, remove all rules"), so a case says
nothing of which subroutine is written: it says which values are one.

## What earns a case

A decision about which values are one computation: one a forms case or a crate test holds, or one that follows from
what keeps the key exact (two values that differ in what a reduce folds, an operation, a buffer or a constant of a
value). A pair whose answer nobody decided is not a case: it goes on the list of open questions of the work that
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

- `body` is read as written and not normalized.
- `same`: each line names a value and what it passes: expressions of the loops around it. Two of the values are one value
  wherever they pass the same, and some two of them do.
- `apart`: of the values named on the line, none takes only values that another takes.
- `same over other buffers`, `apart over other buffers`: the values over all the loops around them have one key, or two,
  each buffer going with any other.

## The marks

A verdict header that ends in `xfail: <reason>` is a strict expected failure: the verdict must not hold, and one that
holds fails the run. The reason is one line that says what the key does instead.

- **Never add a mark to make a red verdict green.** A verdict with no mark that fails is a regression of the
  key.
- **A marked verdict that holds loses its mark in the change that made it hold.**
- The open cases are `grep -l xfail cases/`.

## Beside this set

The forms set (`tests/compiler/forms/`) holds which kernels are one. A case here holds which values inside one kernel are.
