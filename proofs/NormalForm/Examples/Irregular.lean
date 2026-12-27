import NormalForm.Examples.Notation

/-!
# Irregular kernels

A set of cells that is no box, and integers that read two coordinates together. Each has its form like any other. The
form of the first two is also written as a kernel of the opset, since every integer in it is an index
(`Statement.index_in_opset`). `rowAndLast`, `sharedQuotient`, `sharedRange` and `maskInside false` have an integer with no
short spelling.
-/

namespace NormalForm.Examples

open Stmt

/-- `out[i, j] = X[i, j]` in the cells `[0, 0]`, `[1, 0]` and `[1, 1]`, which fill no box, and `out[0, 1] = 0`. -/
def lowerTriangle : Kernel where
  inputs := [(0, [2, 2])]
  outputs := [(1, [2, 2])]
  body := [
    loop 0 2 none [load 0 0 [a 0, 0], write 1 [a 0, 0] (v 0)],
    load 1 0 [1, 1],
    write 1 [1, 1] (v 1),
    write 1 [0, 1] (.lit 0)]

/-- The rows of the three cells are 0, 1, 1 and their columns 0, 0, 1.
```
for t in 0..1:
  out[0, 1] = 0
for t in 0..3:
  out[t - t / 2, t / 2] = X[t - t / 2, t / 2]
```
-/
def lowerTriangleNormal : NormalKernel where
  inputs := lowerTriangle.inputs
  outputs := lowerTriangle.outputs
  nests := [
    ⟨1, 1, [0, 1], literal 0⟩,
    ⟨1, 3, [trip 0 - trip 0 2, trip 0 2], once (.cell 0 [trip 0 - trip 0 2, trip 0 2])⟩]

/-- That form as a kernel of the opset. -/
def lowerTriangleRolled : Kernel where
  inputs := lowerTriangle.inputs
  outputs := lowerTriangle.outputs
  body := [
    write 1 [0, 1] (.lit 0),
    loop 0 3 none [
      load 0 0 [a 0 - .div (a 0) 2, .div (a 0) 2],
      write 1 [a 0 - .div (a 0) 2, .div (a 0) 2] (v 0)]]

#guard lowerTriangle.WellFormed ∧ lowerTriangleRolled.WellFormed
#guard NormalOf lowerTriangle lowerTriangleNormal ∧ NormalOf lowerTriangleRolled lowerTriangleNormal

/-- `out[i, j] = maximum over k in 0..i + j + 1 of S[place(k)]` -/
def maskedCorner (place : Index → Index) : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [2, 2])]
  body := [
    loop 0 2 none [
      loop 1 2 none [
        loop 2 3 (some (a 0 + a 1 + 1)) [
          load 0 0 [place (a 2)],
          accum 1 .maximum (v 0) [2]],
        write 1 [a 0, a 1] (v 1)]]]

/-- The normal form of `maskedCorner` with `S[k / 2]`. A maximum holds an operand once, so a cell has `(i + j) / 2 + 1`
operands, which reads `i` and `j` together. The four cells have 1, 1, 1 and 2, so the range is `t / 3 + 1`.
```
for t in 0..4:
  out[t / 2, t % 2] = maximum(-1e30, maximum over k in 0..t / 3 + 1 of S[k])
```
-/
def maskedCornerNormal : NormalKernel where
  inputs := [(0, [3])]
  outputs := [(1, [2, 2])]
  nests := [⟨1, 4, [trip 0 2, trip 0 - (2 : ℤ) * trip 0 2], once (.apply .maximum [
    one (literal maximumStart), (trip 0 3 + 1, once (.cell 0 [trip 2]))])⟩]

/-- That form as a kernel of the opset. -/
def maskedCornerRolled : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [2, 2])]
  body := [
    loop 0 4 none [
      loop 1 2 (some (.div (a 0) 3 + 1)) [load 0 0 [a 1], accum 1 .maximum (v 0) [1]],
      write 1 [.div (a 0) 2, .mod (a 0) 2] (v 1)]]

#guard (maskedCorner (.div · 2)).WellFormed ∧ maskedCornerRolled.WellFormed
#guard NormalOf (maskedCorner (.div · 2)) maskedCornerNormal ∧ NormalOf maskedCornerRolled maskedCornerNormal
#guard (maskedCorner id).WellFormed ∧ NormalOf (maskedCorner id) (rebuild (maskedCorner id))

/-- `out[i] = X[i] + X[3]` for two rows. The operands in the order of their places are at 0 and 3 in row 0, and at 1 and 3
in row 1. From the first operand to the second that is 3 more in row 0 and 2 more in row 1, so it is no sum of a part for
the row and one for the operand. -/
def rowAndLast : Kernel where
  inputs := [(0, [4])]
  outputs := [(1, [2])]
  body := [loop 0 2 none [load 0 0 [a 0], load 1 0 [3], write 1 [a 0] (v 0 + v 1)]]

/-- The operands of the two rows, one after the other, are at 0, 3, 1 and 3.
```
for t in 0..2:
  out[t] = sum over k in 0..2 of X[3 * x - 5 * (x / 2) - x / 3], where x = 2 * t + k
```
-/
def rowAndLastNormal : NormalKernel where
  inputs := rowAndLast.inputs
  outputs := rowAndLast.outputs
  nests := [⟨1, 2, [trip 0], .apply (.sum [1] 0) [(2, .cell 0 [long 0 [(1, 3), (2, -5), (3, -1)]])]⟩]

/-- `out[i] = sum over j in 0..2 of A[j, (i + j) / 2]` -/
def sharedQuotient : Kernel where
  inputs := [(0, [2, 2])]
  outputs := [(1, [2])]
  body := [
    loop 0 2 none [
      loop 1 2 none [load 0 0 [a 1, .div (a 0 + a 1) 2], accum 1 .add (v 0) [1]],
      write 1 [a 0] (v 1)]]

/-- The quotient reads the two trips together. Over the four operands it is 0, 0, 0 and 1, so it is `x / 3` at position
`x`. The other coordinate of the same cell stays short.
```
for t in 0..2:
  out[t] = sum over k in 0..2 of A[k, (2 * t + k) / 3]
```
-/
def sharedQuotientNormal : NormalKernel where
  inputs := sharedQuotient.inputs
  outputs := sharedQuotient.outputs
  nests := [⟨1, 2, [trip 0], .apply (.sum [1] 0) [(2, .cell 0 [trip 1, long 0 [(3, 1)]])]⟩]

/-- `out[i] = sum over j in 0..2 of (maximum over k in 0..(i + j) / 2 + 1 of A[j, k])`, where a range has no short
spelling. -/
def sharedRange : Kernel where
  inputs := [(0, [2, 2])]
  outputs := [(1, [2])]
  body := [
    loop 0 2 none [
      loop 1 2 none [
        loop 2 2 (some (.div (a 0 + a 1) 2 + 1)) [load 0 0 [a 1, a 2], accum 1 .maximum (v 0) [2]],
        accum 2 .add (v 1) [1]],
      write 1 [a 0] (v 2)]]

/--
```
for t in 0..2:
  out[t] = sum over j in 0..2 of maximum(-1e30, maximum over k in 0..(2 * t + j) / 3 + 1 of A[j, k])
```
-/
def sharedRangeNormal : NormalKernel where
  inputs := sharedRange.inputs
  outputs := sharedRange.outputs
  nests := [⟨1, 2, [trip 0], .apply (.sum [1] 0) [(2, .apply .maximum [
    one (literal maximumStart), (long 1 [(3, 1)], once (.cell 0 [trip 1, trip 2]))])]⟩]

#guard rowAndLast.WellFormed ∧ NormalOf rowAndLast rowAndLastNormal
#guard sharedQuotient.WellFormed ∧ NormalOf sharedQuotient sharedQuotientNormal
#guard sharedRange.WellFormed ∧ NormalOf sharedRange sharedRangeNormal

-- the long spelling of an integer that has a short one is not normal: `k` is not to be written
-- `x - 2 * (x / 2)` for the position `x = 2 * t + k`
#guard ¬ IsNormal { sharedQuotientNormal with nests := [⟨1, 2, [trip 0], .apply (.sum [1] 0) [
  (2, .cell 0 [long 0 [(1, 1), (2, -2)], long 0 [(3, 1)]])]⟩] }

/-- `out[i] = sum over k in 0..3 and j in 0..i + 1 of A[k, j]`, or of `A[j, k]`. A reduction is one loop over its
operands in the order of their places. So row `i` takes `3 * i + 3` trips. At trip `r` of them `A[j, k]` is
`A[r / 3, r % 3]`, and `A[k, j]` is `A[r / (i + 1), r % (i + 1)]`, which has no short spelling. -/
def maskInside (swap : Bool) : Kernel where
  inputs := [(0, [3, 3])]
  outputs := [(1, [3])]
  body := [
    loop 0 3 none [
      loop 1 3 none [
        loop 2 3 (some (a 0 + 1)) [
          load 0 0 (if swap then [a 2, a 1] else [a 1, a 2]),
          accum 1 .add (v 0) [1, 2]]],
      write 1 [a 0] (v 1)]]

/-- `out[i] = X[0] + X[i]`. Row 0 holds `X[0]` twice, which is `2 * X[0]`: how often a sum holds an operand is its
coefficient. So row 0 is another computation than row 1. -/
def twiceInOneRow : Kernel where
  inputs := [(0, [2])]
  outputs := [(1, [2])]
  body := [loop 0 2 none [load 0 0 [0], load 1 0 [a 0], write 1 [a 0] (v 0 + v 1)]]

#guard (maskInside false).WellFormed ∧ NormalOf (maskInside false) (rebuild (maskInside false))
#guard (maskInside true).WellFormed ∧ NormalOf (maskInside true) (rebuild (maskInside true))
#guard twiceInOneRow.WellFormed ∧ NormalOf twiceInOneRow (rebuild twiceInOneRow) ∧
  (rebuild twiceInOneRow).nests.length = 2

end NormalForm.Examples
