# Dissolve the merge of sibling nests

The merge of sibling nests in the normal form is a second fusion algorithm beside kernel fusion. This plan removes it
as a separate path. It is part of the work of `subroutine-form.md` and follows that plan's rules for every PR.

One writer keeps this file: the session that runs this work. A session that finds a solution wrong, or finds a new case,
sends the change to that session and goes on; it does not edit this file in its own PR.

## The goal

- One fusion core. It joins two nests when their loops map onto each other. Kernel fusion calls it with the buffer the
  nests are joined along; the normal form calls it with no buffer.
- One form for one computation, however it was written, and every form final.
- Kernel fusion not made heavier. Today's measure: lowering the 506 stored programs, 8:21 on main.
- As few kernels as before: all 506 stored programs give 596 kernels.

## Rules the user set

- The form first. Broken lowering can wait, and is written down, not fixed.
- The smaller and fewer rules win over the rules that save work. Speed comes later.
- No rule for one shape. Two forms of one computation with no general rule in sight go on the list at the end.
- No size, cost or count decides a form (the project rule for normalization).
- Each PR removes some of the merge's code. Stacked PRs; a break is fine in a prototype and is reported.

## What the core needs

A join of two nests needs a map between their loops. It comes from one of two places:

1. **A buffer between them.** The index of the store and the index of the load give the map. The load is replaced by
   the value. This is kernel fusion today.
2. **Extents alone.** With no buffer between the nests, a loop maps onto a loop of the same extent.

Everything below is one of these two, or a rule about what a loop is.

## Solved

| Case | Solution | Where |
| --- | --- | --- |
| Two kernels with no data path between them | Kernel fusion joins them; the normal form does the rest | #1610, on main |
| Which loops pair when no buffer says | The first free loop of equal extent, in the order of the stored index | #1614, prototype |
| A store and a load of one buffer in one body | The merge reads one fact: a loop runs its rounds in order when one round may load what another stores. It stands outermost and is never cut. A store and a load that may touch one cell put the load's nest behind the store's | #1616, prototype |
| Two nests with data between them (case 3, a reader of a step, inside the loop of steps or after it) | A nest shares every loop it may share. Two nests with data between them share a loop where each round of the loading nest loads only what that round or an earlier one stores, through no nest outside the loop. Data to a later round makes the loop run its rounds in order. Inside a shared loop a nest waits only on what its own round stores | #1626, prototype |
| A fold beside a store over the same loop (case 6) | A loop that stores is one with the reduce loops of its walk at its place, in the merge of sibling reduce loops. A store that reads the fold's total stands at a later place and keeps its own loop | #1626, prototype |
| A loop read by a quotient or a remainder | The loop becomes the loops of its digits, and every index is affine. No quotient is read back later | #1600 to #1613, prototype |
| A tile over a coordinate walked by several loops | The tile reads the loops as one axis, proved from the index and the ranges | #1618, in the main plan |

The spelling of a split coordinate is a contract with the tile's side. A loop `h` of extent `n` read by `h / d` or
`h % d`, with `d` dividing `n`, is loops `q in 0..n/d` outside and `r in 0..d` inside, and `h` is `d*q + r`.

## Cases with a solution to build

### 1. One loop against several loops over the same cells

```
for h in 0..6:                 for a in 0..2:
  T[h] = X[h]                    for b in 0..3:
                                   T[3*a + b] = X[3*a + b]
```

**Solution: the map between loop extents takes a group of loops for one loop.** Loops of 2 and 3 that are read as
`3*a + b` over their whole ranges map onto one loop of 6. This is the same map the core already needs; it is extended
from one loop to one loop, to one loop to the digits of a coordinate.

What a coordinate's loops are is then one rule, read from the body alone:

- A coordinate is cut where some read needs it: a read of a digit alone, or of a quotient or a remainder.
- Where no read needs a cut, the coordinate is one loop. So loops read only together are one loop.

The split of #1600 and the join that was taken out of #1612 are the two halves of this rule. They must be one step, not
two. The join failed as a second step: within one pass the split cut a loop, a later step moved the reads that needed
the cut into a recurrence's call, and the join put the loop back, so 8 stored forms were not final. The rule has to read
the cuts a body needs once, from the written-out form where every read is in view, and write the loops from that.

Check: the pair above has one form; the 8 stored kernels (A100 programs 408 to 410, 422, 426 to 429) are final; no
stored form reads a quotient or a remainder of a loop.

### 2. A recurrence's parameters

```
walk(t, c in 0..16)            walk(t, a in 0..4, b in 0..4)
  reads X[t, c]                  reads X[t, 4*a + b]
```

**Solution: a parameter is a coordinate, under the rule of case 1.** A subroutine's parameter over a range is cut where
a read of its body needs it, and is one parameter otherwise. The cut of parameters into digits that exists today is
replaced by that rule; it is not a second rule beside it. Deleting the cut with nothing in its place left 5 stored
forms not final, so the two go together.

Check: the pair above is one subroutine; the same 8 stored kernels are final; the 5 kernels of the deletion experiment
(the 3 `add_89` kernels, the rotary kernels of A100 programs 386 and 387) are final.

## Cases that follow from case 1

### 4. Divisors that do not nest

```
for h in 0..6:            for a in 0..2:              for a in 0..3:
  x = load X[h / 3]         for b in 0..3:              for b in 0..2:
  y = load Y[h / 2]           x = load X[a]               x = load X[(2*a + b) / 3]
  T[h] = x + y                y = load Y[(3*a + b) / 2]   y = load Y[a]
                              T[3*a + b] = x + y          T[2*a + b] = x + y
```

**Solution, proposed: all the cuts or none.** The reads need a cut at 3 and a cut at 2. No one set of digits gives
both. Where the cuts a coordinate's reads need do not nest, the coordinate is not cut: it is one loop, and the reads
keep their quotients. With the rule of case 1 all three spellings become the first.

The price: these forms keep a quotient, against the aim of affine indices everywhere. It is 3 stored kernels (`add_89`
of the gated delta net layer, read by 3 and by 8). Taking the longest chain of cuts that nest would keep fewer
quotients, but it is a choice between chains, so it is a second rule. Not taken.

## Cases with no solution yet

### 5. Two updates of one fold in one block

```
for k in 0..4:                             for k in 0..4:
  if k < 2:                                  if k < 2:
    m <- maximum(m, X[i, k]) over k            for j in 0..2:
    for j in 0..2:                               m <- maximum(m, Y[i, k, j]) over k, j
      m <- maximum(m, Y[i, k, j]) over k, j    m <- maximum(m, X[i, k]) over k
O[i] = m                                   O[i] = m
```

Direction: two updates of one fold do not depend on each other where nothing between them reads the running value, so
the order of statements may sort them as it sorts any two statements with no data between them. Not built, not checked
against a fold whose running value is read. It touches no stored kernel, so it comes last.

## Not a case for the form

**Sharing a loop can add work.** A value computed once per row is computed once per cell when the nests share the
other loop:

```
for j in 0..4:
  Q[j] = Z[j] + 1
  for i in 0..8:
    e = exp(X[i])
    P[i, j] = e * Y[i, j]
```

There is one form, so the form is settled. The repeated value is a subroutine by the rule for subroutines, and a cut
that computes it once is a decision evidence takes. No cost goes into the merge.

## Order of work

1. **The coordinate rule** (cases 1, 2 and 4), on the split stack. One step that reads the cuts a body needs and writes
   the loops, for loops and for parameters. It replaces the split step, the cut of parameters, and what is left of the
   cut in the merge.
2. **The merge without states** (#1614, #1616), then case 3 and case 6 on that stack (#1626).
3. **The inventory.** What the lines left in the merge do, job by job, and which of them the core that kernel fusion
   uses already does. This decides the last PRs.
4. **One core.** Kernel fusion and the normal form call the same join.
5. **Lowering.** The Tile lift reads the forms the new rules write. Until then no PR of these stacks can go to main.
6. Case 5.

## Checks every PR reports

- Lines of the merge, and of the crate.
- Stored kernels whose form changes, of 596, and how many forms are not final. None may be not final.
- For a kernel that holds a store and a load of one buffer: the same answers as main on the CPU runner, at a size the
  runner finishes, infinities compared exactly.
- Time to lower the 506 stored programs, against main and against the PR below.
- Each rule attacked with kernels written to break it, by a reader who knows the rule's statement and not its code.
- What broke in lowering, written down and not fixed.

## What it costs so far

To be decided by the user before any of this goes to main:

- On #1614, 134 of 596 stored kernels share fewer loops than on main.
- The lift that launches a kernel once per step is offered for 9 kernels on main (the `stack` kernels of A100 programs
  80 and 82 to 89) and none on #1614. On #1626 it reads 80 and 82 again; for the other 7 it is offered and refuses the
  form ("Loop IR effects cannot be represented as output specifications").
- On #1626 the Tile lift refuses two forms the new rules write: a nest beside a state that shares its loop of steps
  ("Loop IR effects cannot be represented as output specifications"), and a store in the loop of a fold ("a per-step
  store may only observe the carried state"). The lift refuses 11 of the 42 storing kernels and the launched lift 7
  more, with 9 tests of the recurrence and cut passes
  and 4 of the realization corpus (`reduce/sinkhorn-two-chains-sm70` at `realized`, and the key check of the three
  `fused/gdn-recurrence-*` cases).
- The merge no longer refuses a body that loads a cell before anything stores it, nor a call that reads past its step.
- After the split, 181 stored kernels fold over more than one loop, which the Tile lift does not read yet.

## Two forms, no general rule yet

A case goes here when two spellings of one computation give two final forms and no general rule is in sight. Each entry
has the smallest kernel in both spellings, why no rule is in sight, and how many stored kernels it touches.

- Case 5 above. Stored kernels: none.
