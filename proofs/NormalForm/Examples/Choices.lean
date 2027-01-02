import NormalForm.Examples.Notation

/-!
# Choices and clamps

A test and a clamp read loops alone, so running the kernel decides them, and neither is in a table. Where the terms of
the two arms are different computations, the cells that take one and those that take the other are different nests.
-/

namespace NormalForm.Examples

open Stmt

/--
```
for i in 0..3:
  for j in 0..3:
    x = load S[i, j]
    m = j <= i ? x : -1e30
    out[i, j] = m
```
-/
def causalMask : Kernel where
  inputs := [(0, [3, 3])]
  outputs := [(1, [3, 3])]
  body := [
    loop 0 3 none [
      loop 1 3 none [
        load 0 0 [a 0, a 1],
        choose 1 (a 1) (a 0) (v 0) (.lit maximumStart),
        write 1 [a 0, a 1] (v 1)]]]

/-- The same mask by `i < j ? -1e30 : x`, where `i < j` is `i + 1 <= j`. -/
def causalMaskStrict : Kernel where
  inputs := causalMask.inputs
  outputs := causalMask.outputs
  body := [
    loop 0 3 none [
      loop 1 3 none [
        load 0 0 [a 0, a 1],
        choose 1 (a 0 + 1) (a 1) (.lit maximumStart) (v 0),
        write 1 [a 0, a 1] (v 1)]]]

/-- The masked triangle and the kept one are two nests.
```
for t in 0..3:
  out[t / 2, 1 + t - t / 2] = -1e30
for t in 0..6:
  out[row(t), column(t)] = S[row(t), column(t)]
```
A nest is one loop, so its cells in a triangle are no `[i, j]`: `row(t) = t - t / 2 - t / 5` and
`column(t) = t / 2 - t / 3 + t / 5`. -/
def causalMaskNormal : NormalKernel where
  inputs := causalMask.inputs
  outputs := causalMask.outputs
  nests :=
    let place := [trip 0 - trip 0 2 - trip 0 5, trip 0 2 - trip 0 3 + trip 0 5]
    [⟨1, 3, [trip 0 2, 1 + trip 0 - trip 0 2], literal maximumStart⟩, ⟨1, 6, place, once (.cell 0 place)⟩]

#guard causalMask.WellFormed ∧ causalMaskStrict.WellFormed
#guard NormalOf causalMask causalMaskNormal ∧ NormalOf causalMaskStrict causalMaskNormal

/-- `out[i] = X[max(i - 1, 0)] + X[i] + X[min(i + 1, 3)]` -/
def window : Kernel where
  inputs := [(0, [4])]
  outputs := [(1, [4])]
  body := [
    loop 0 4 none [
      load 0 0 [.max (a 0 - 1) 0], load 1 0 [a 0], load 2 0 [.min (a 0 + 1) 3],
      write 1 [a 0] (v 0 + v 1 + v 2)]]

/-- At an edge two operands are one cell, and a sum takes that cell twice: row 0 is `2 * X[0] + X[1]`, and row 3 is
`X[2] + 2 * X[3]`. So the two edges are one computation, and the rows between them are another.
```
for t in 0..2:
  out[1 + t] = sum over k in 0..3 of X[t + k]
for t in 0..2:
  out[3 * t] = X[1 + t] + 2 * X[3 * t]
```
-/
def windowNormal : NormalKernel where
  inputs := window.inputs
  outputs := window.outputs
  nests := [
    ⟨1, 2, [1 + trip 0], .apply (.sum [1] 0) [(3, .cell 0 [trip 0 + trip 1])]⟩,
    ⟨1, 2, [(3 : ℤ) * trip 0], .apply (.sum [1, 2] 0) [
      one (.cell 0 [1 + trip 0]), one (.cell 0 [(3 : ℤ) * trip 0])]⟩]

#guard window.WellFormed ∧ NormalOf window windowNormal

/-- `out[i] = 1 <= i ? X[place] : 0` -/
def shifted (place : Index) : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [3])]
  body := [loop 0 3 none [load 0 0 [place], choose 1 1 (a 0) (v 0) (.lit 0), write 1 [a 0] (v 1)]]

-- a load runs whichever arm is taken, so its place is clamped
#guard (shifted (.max (a 0 - 1) 0)).WellFormed ∧ ¬ (shifted (a 0 - 1)).WellFormed

/--
```
for i in 0..3:
  for k in 0..3:
    x = load X[k]
    s <- add(s, x) over k
  y = load X[i]
  below = i <= 1 ? s : y
  out[i] = 1 <= i ? below : y
```
The test `i = 1` is two choices, and an arm holds a reduction. -/
def sumInRowOne : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [3])]
  body := [
    loop 0 3 none [
      loop 1 3 none [load 0 0 [a 1], accum 1 .add (v 0) [1]],
      load 2 0 [a 0],
      choose 3 (a 0) 1 (v 1) (v 2),
      choose 4 1 (a 0) (v 3) (v 2),
      write 1 [a 0] (v 4)]]

/-- The same with no choice: rows 0 and 2 in a loop, and row 1 apart. -/
def sumInRowOneApart : Kernel where
  inputs := sumInRowOne.inputs
  outputs := sumInRowOne.outputs
  body := [
    loop 0 2 none [load 0 0 [(2 : ℤ) * a 0], write 1 [(2 : ℤ) * a 0] (v 0)],
    loop 1 3 none [load 1 0 [a 1], accum 2 .add (v 1) [1]],
    write 1 [1] (v 2)]

#guard sumInRowOne.WellFormed ∧ sumInRowOneApart.WellFormed
#guard Equivalent sumInRowOne sumInRowOneApart ∧ NormalOf sumInRowOne (rebuild sumInRowOne)

/-- `out[i] = op over j in 0..3 of f(j <= last ? X[j] : fill)` -/
def foldMasked (op : Reduction) (last : Index) (fill : ℚ) (f : Expr Name → Expr Name) : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [3])]
  body := [
    loop 0 3 none [
      loop 1 3 none [
        load 0 0 [a 1],
        choose 1 (a 1) last (v 0) (.lit fill),
        accum 2 op (f (v 1)) [1]],
      write 1 [a 0] (v 2)]]

/-- `out[i] = op over j in 0..count of f(X[j])` for `n` rows -/
def foldShort (op : Reduction) (count : Index) (f : Expr Name → Expr Name) (n : ℕ := 3) : Kernel where
  inputs := [(0, [n])]
  outputs := [(1, [n])]
  body := [
    loop 0 n none [
      loop 1 n (some count) [load 0 0 [a 1], accum 1 op (f (v 0)) [1]],
      write 1 [a 0] (v 1)]]

/-- The sums of `X[0]`, of `X[0]` and `X[1]`, and so on. The size stands in the buffers and in how many trips the
nest takes, and in no integer.
```
for t in 0..n:
  out[t] = sum over k in 0..t + 1 of X[k]
```
-/
def prefixSumsNormal (n : ℕ) : NormalKernel where
  inputs := [(0, [n])]
  outputs := [(1, [n])]
  nests := [⟨1, n, [trip 0], .apply (.sum [1] 0) [(trip 0 + 1, .cell 0 [trip 1])]⟩]

#guard [2, 3, 8].all fun n => NormalOf (foldShort .add (a 0 + 1) id n) (prefixSumsNormal n)
-- a sum masked by zero is the sum over the shorter range, since adding zero changes nothing
#guard (foldMasked .add (a 0) 0 id).WellFormed ∧ (foldShort .add (a 0 + 1) id).WellFormed
#guard NormalOf (foldMasked .add (a 0) 0 id) (prefixSumsNormal 3)
-- the same with a range that a clamp keeps in its axis; with no clamp, the last row would leave it
#guard (foldShort .add (.min (a 0 + 2) 3) id).WellFormed ∧ ¬ (foldShort .add (a 0 + 2) id).WellFormed
#guard Equivalent (foldMasked .add (a 0 + 1) 0 id) (foldShort .add (.min (a 0 + 2) 3) id)
-- a maximum masked by `-1e30` is the maximum over the shorter range, since every maximum over a loop holds `-1e30`
#guard Equivalent (foldMasked .maximum (a 0) maximumStart id) (foldShort .maximum (a 0 + 1) id)

/-- A sum of `exp` masked by `-1e30` is **not** the sum over the shorter range. Row 0 is `exp(X[0]) + 2 * exp(-1e30)`,
and no law says what `exp(-1e30)` is. -/
def maskedExp : Kernel := foldMasked .add (a 0) maximumStart (.call .exp)

#guard maskedExp.WellFormed ∧ (foldShort .add (a 0 + 1) (.call .exp)).WellFormed
#guard ¬ Equivalent maskedExp (foldShort .add (a 0 + 1) (.call .exp))
#guard (table maskedExp).head? = some (⟨1, [0]⟩, .apply (.sum [2, 1] 0) [
  [.apply (.call .exp) [[.lit maximumStart]]], [.apply (.call .exp) [[(cell 0 [0]).once]]]])
#guard NormalOf maskedExp (rebuild maskedExp)

end NormalForm.Examples
