import NormalForm.Bends
import NormalForm.ByPieces
import NormalForm.Cut
import NormalForm.Facts
import NormalForm.FullParts
import NormalForm.InDigits
import NormalForm.Levels
import NormalForm.Merge
import NormalForm.OnRange
import NormalForm.OneBox
import NormalForm.OneLoop
import NormalForm.OnePlace
import NormalForm.OneToOne
import NormalForm.Parts
import NormalForm.Rebuild
import NormalForm.Rows
import NormalForm.Split
import NormalForm.Tied
import NormalForm.Tightest

/-!
# Kernels the definitions are checked on

Every `#guard` here runs when the project builds. Each example is a kernel, its table, its normal form, and another
kernel that computes the same thing and so has the same normal form.

Above each kernel stands its Loop IR. Below, loops and values are numbers, by their place in the text: `a n` is the
coordinate of loop `n`, and `v n` is value `n`. Buffers are numbered as the kernel lists them. In a normal form `trip n`
is the trip of the loop with `n` loops around it, so `trip 0` is that of the nest, and `trip n d` is that trip over `d`.

Above a normal form stands its loop. A nest is one loop, over the cells in the order of their places. `t % 4` there is
`t - 4 * (t / 4)`, which is how an integer spells it. An operation that takes one operand of a kind is written without
its loop, which takes one trip: that loop still counts among those around an integer.
-/

namespace NormalForm.Examples

open Stmt

def a (n : Name) : Index := .axis n
def v (n : Name) : Expr Name := .leaf n
instance (n : ℕ) : OfNat Index n := ⟨.lit n⟩
instance : Add Index := ⟨.add⟩
instance : Sub Index := ⟨.sub⟩
instance : HMul ℤ Index Index := ⟨.mul⟩
instance : Add (Expr Name) := ⟨.add⟩
instance : Sub (Expr Name) := ⟨.sub⟩
instance : Mul (Expr Name) := ⟨.mul⟩

/-- An input cell as a tree. -/
def cell (b : Buffer) (place : List ℤ) : Tree := .cell b place

/-- The trip of the loop with `n` loops around it, over `divisor`. -/
def trip (n : ℕ) (divisor : ℕ := 1) : Integer := .short ⟨0, [⟨n, divisor, 1⟩]⟩

instance (n : ℕ) : OfNat Integer n := ⟨.short ⟨n, []⟩⟩
instance : HMul ℤ Integer Integer where
  hMul
    | m, .short a => .short ⟨m * a.constant, a.parts.map fun p => { p with multiple := m * p.multiple }⟩
    | _, long => long
instance : Add Integer where
  add
    | .short a, .short b => .short ⟨a.constant + b.constant, a.parts ++ b.parts⟩
    | long, _ => long
instance : Sub Integer := ⟨fun i j => i + (-1 : ℤ) * j⟩

/-- An integer with no short spelling: a constant, and whole multiples of `x / d` for the position `x` of the trips around
it, each as `(d, multiple)`. -/
def long (constant : ℤ) (multiples : List (ℕ × ℤ)) : Integer := .long ⟨constant, multiples.map fun (d, m) => ⟨0, d, m⟩⟩

/-- An operand that is alone of its kind: a reduction of one trip. -/
def one (v : Value) : Integer × Value := (1, v)

/-- The sum that is `v` taken once, as every operand but those of a sum is. -/
def once (v : Value) : Value := .apply (.sum [1] 0) [one v]

def literal (q : ℚ) : Value := .apply (.sum [] q) []

/-! ### The matrix product -/

/--
```
for i in 0..2:
  for k in 0..3:
    x = load A[i, k]
    y = load B[k]
    p = x * y
    s <- add(s, p) over k
  out[i] = s
```
-/
def matrixProduct : Kernel where
  inputs := [(0, [2, 3]), (1, [3])]
  outputs := [(2, [2])]
  body := [
    loop 0 2 none [
      loop 1 3 none [
        load 0 0 [a 0, a 1],
        load 1 1 [a 1],
        assign 2 (v 0 * v 1),
        accum 3 .add (v 2) [1]],
      write 2 [a 0] (v 3)]]

/-- The same product with its reduction written out: `s = A[i,0]*B[0] + A[i,1]*B[1] + A[i,2]*B[2]`. -/
def matrixProductUnrolled : Kernel where
  inputs := matrixProduct.inputs
  outputs := matrixProduct.outputs
  body := [
    loop 0 2 none [
      load 0 0 [a 0, 0], load 1 0 [a 0, 1], load 2 0 [a 0, 2],
      load 3 1 [0], load 4 1 [1], load 5 1 [2],
      assign 6 (v 0 * v 3), assign 7 (v 1 * v 4), assign 8 (v 2 * v 5),
      assign 9 (v 6 + v 7 + v 8),
      write 2 [a 0] (v 9)]]

#guard matrixProduct.WellFormed ∧ matrixProductUnrolled.WellFormed
#guard table matrixProduct = [0, 1].map fun i => (⟨2, [i]⟩, .apply (.sum [1] 0) [[0, 1, 2].map fun k =>
  .apply .product [[(cell 0 [i, k]).once], [(cell 1 [k]).once]]])
#guard Equivalent matrixProduct matrixProductUnrolled

/--
```
for t in 0..2:
  out[t] = sum over k in 0..3 of A[t, k] * B[k]
```
-/
def matrixProductNormal : NormalKernel where
  inputs := matrixProduct.inputs
  outputs := matrixProduct.outputs
  nests := [⟨2, 2, [trip 0], .apply (.sum [1] 0) [(3, .apply .product [
    one (once (.cell 0 [trip 0, trip 1])), one (once (.cell 1 [trip 1]))])]⟩]

#guard NormalOf matrixProduct matrixProductNormal ∧ NormalOf matrixProductUnrolled matrixProductNormal

/-! ### The split of heads -/

/--
```
for h in 0..2:
  for p in 0..4:
    x = load X[4 * h + p]
    out[h, p] = x
```
-/
def splitHeads : Kernel where
  inputs := [(0, [8])]
  outputs := [(1, [2, 4])]
  body := [
    loop 0 2 none [
      loop 1 4 none [
        load 0 0 [(4 : ℤ) * a 0 + a 1],
        write 1 [a 0, a 1] (v 0)]]]

/--
```
for i in 0..8:
  x = load X[i]
  out[i / 4, i % 4] = x
```
-/
def splitHeadsFlat : Kernel where
  inputs := splitHeads.inputs
  outputs := splitHeads.outputs
  body := [loop 0 8 none [load 0 0 [a 0], write 1 [.div (a 0) 4, .mod (a 0) 4] (v 0)]]

/-- `out[4 * h + p] = X[4 * h + p]`: a plain copy in two loops. -/
def copyInDigits : Kernel where
  inputs := [(0, [8])]
  outputs := [(1, [8])]
  body := [
    loop 0 2 none [
      loop 1 4 none [
        load 0 0 [(4 : ℤ) * a 0 + a 1],
        write 1 [(4 : ℤ) * a 0 + a 1] (v 0)]]]

/-- `out[i] = X[i]` -/
def copy : Kernel where
  inputs := [(0, [8])]
  outputs := [(1, [8])]
  body := [loop 0 8 none [load 0 0 [a 0], write 1 [a 0] (v 0)]]

#guard splitHeads.WellFormed ∧ splitHeadsFlat.WellFormed ∧ copyInDigits.WellFormed ∧ copy.WellFormed
#guard table splitHeads = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)].map fun (h, p) =>
  (⟨1, [h, p]⟩, (cell 0 [4 * h + p]).once)
#guard Equivalent splitHeads splitHeadsFlat ∧ Equivalent copy copyInDigits

/-- `for t in 0..8: out[t / 4, t % 4] = X[t]` -/
def splitHeadsNormal : NormalKernel where
  inputs := splitHeads.inputs
  outputs := splitHeads.outputs
  nests := [⟨1, 8, [trip 0 4, trip 0 - (4 : ℤ) * trip 0 4], once (.cell 0 [trip 0])⟩]

/-- `for t in 0..8: out[t] = X[t]` -/
def copyNormal : NormalKernel where
  inputs := copy.inputs
  outputs := copy.outputs
  nests := [⟨1, 8, [trip 0], once (.cell 0 [trip 0])⟩]

#guard NormalOf splitHeads splitHeadsNormal ∧ NormalOf splitHeadsFlat splitHeadsNormal
#guard NormalOf copy copyNormal ∧ NormalOf copyInDigits copyNormal

-- one nest for the two rows is the only one: two nests of one computation are not normal
#guard ¬ IsNormal { splitHeadsNormal with nests := [
  ⟨1, 4, [0, trip 0], once (.cell 0 [trip 0])⟩, ⟨1, 4, [1, trip 0], once (.cell 0 [trip 0 + 4])⟩] }

/--
```
for i in 0..8:
  x = load X[i / 4, i % 4]
  out[i] = x
```
-/
def mergeHeads : Kernel where
  inputs := [(0, [2, 4])]
  outputs := [(1, [8])]
  body := [loop 0 8 none [load 0 0 [.div (a 0) 4, .mod (a 0) 4], write 1 [a 0] (v 0)]]

/-- `for t in 0..8: out[t] = X[t / 4, t % 4]` -/
def mergeHeadsNormal : NormalKernel where
  inputs := mergeHeads.inputs
  outputs := mergeHeads.outputs
  nests := [⟨1, 8, [trip 0], once (.cell 0 [trip 0 4, trip 0 - (4 : ℤ) * trip 0 4])⟩]

#guard mergeHeads.WellFormed ∧ NormalOf mergeHeads mergeHeadsNormal

/-! ### The masked rows -/

/--
```
for i in 0..3:
  for k in 0..i + 1 of 3:
    x = load S[i, k]
    m <- maximum(m, x) over k
  out[i] = m
```
-/
def maskedRows : Kernel where
  inputs := [(0, [3, 3])]
  outputs := [(1, [3])]
  body := [
    loop 0 3 none [
      loop 1 3 (some (a 0 + 1)) [
        load 0 0 [a 0, a 1],
        accum 1 .maximum (v 0) [1]],
      write 1 [a 0] (v 1)]]

/-- Row 0 as `out[0] = first(S[0, 0])`, ahead of rows 1 and 2 in a loop. -/
def maskedRowsApart (first : Expr Name → Expr Name) : Kernel where
  inputs := maskedRows.inputs
  outputs := maskedRows.outputs
  body := [
    load 0 0 [0, 0],
    write 1 [0] (first (v 0)),
    loop 0 2 none [
      loop 1 3 (some (a 0 + 2)) [
        load 1 0 [a 0 + 1, a 1],
        accum 2 .maximum (v 1) [1]],
      write 1 [a 0 + 1] (v 2)]]

#guard maskedRows.WellFormed ∧ (maskedRowsApart id).WellFormed ∧ (maskedRowsApart (.max (.lit maximumStart))).WellFormed
#guard table maskedRows = [0, 1, 2].map fun i => (⟨1, [(i : ℕ)]⟩,
  (Tree.apply .maximum [[.lit maximumStart], (List.range (i + 1)).map fun k => (cell 0 [i, k]).once]).once)
-- a maximum over the one trip `S[0, 0]` is `maximum(-1e30, S[0, 0])`, and is not `S[0, 0]`
#guard Equivalent maskedRows (maskedRowsApart (.max (.lit maximumStart)))
#guard ¬ Equivalent maskedRows (maskedRowsApart id)

/-- The rows have 1, 2 and 3 operands `S`, so the range is `t + 1`.
```
for t in 0..3:
  out[t] = maximum(-1e30, maximum over k in 0..t + 1 of S[t, k])
```
-/
def maskedRowsNormal : NormalKernel where
  inputs := maskedRows.inputs
  outputs := maskedRows.outputs
  nests := [⟨1, 3, [trip 0], once (.apply .maximum [
    one (literal maximumStart), (trip 0 + 1, once (.cell 0 [trip 0, trip 2]))])⟩]

#guard NormalOf maskedRows maskedRowsNormal

/-- `out[0] = maximum over k in 0..2 of X[k]`, which is no `maximum(X[0], X[1])` written out. -/
def maximumOfTwo : Kernel where
  inputs := [(0, [2])]
  outputs := [(1, [1])]
  body := [loop 0 2 none [load 0 0 [a 0], accum 1 .maximum (v 0) [0]], write 1 [0] (v 1)]

/-- `out[0] = f(X[0], X[1])` -/
def ofTwo (f : Expr Name → Expr Name → Expr Name) : Kernel where
  inputs := maximumOfTwo.inputs
  outputs := maximumOfTwo.outputs
  body := [load 0 0 [0], load 1 0 [1], write 1 [0] (f (v 0) (v 1))]

#guard ¬ Equivalent maximumOfTwo (ofTwo .max)
#guard Equivalent maximumOfTwo (ofTwo fun x y => .max (.max x (.lit maximumStart)) y)

/-! ### Irregular kernels

A set of cells that is no box, and integers that read two coordinates together. Each has its form like any other. The
form of the first two is also written as a kernel of the opset, since every integer in it is an index
(`Statement.index_in_opset`). `rowAndLast`, `sharedQuotient`, `sharedRange` and `maskInside false` have an integer with no
short spelling. -/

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

/-! ### Choices and clamps

A test and a clamp read loops alone, so running the kernel decides them, and neither is in a table. Where the terms of
the two arms are different computations, the cells that take one and those that take the other are different nests. -/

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

/-! ### A whole attention

4 query heads over 2 key heads, a sequence of `n`, heads of 2 and a hidden size of 8, with the literal `2/5` for the
scale. -/

/-- One loop over the query heads, with the key head read as `h / 2`.
```
for h in 0..4:
  for i in 0..n:
    for j in 0..i + 1 of n:
      for p in 0..2:
        s0 <- add(s0, Q[h, i, p] * K[h / 2, j, p]) over p
      m <- maximum(m, 2/5 * s0) over j
    for j in 0..i + 1 of n:
      s1 as s0
      t <- add(t, exp(2/5 * s1 - m)) over j
    for d in 0..2:
      for j in 0..i + 1 of n:
        s2 as s0
        y <- add(y, exp(2/5 * s2 - m) / t * V[h / 2, j, d]) over j
      O[i, 2 * h + d] = y
```
-/
def attention (n : ℕ) : Kernel where
  inputs := [(0, [4, n, 2]), (1, [2, n, 2]), (2, [2, n, 2])]
  outputs := [(3, [n, 8])]
  body :=
    let score (j p q k m s : Name) : Stmt :=
      loop p 2 none [
        load q 0 [a 0, a 1, a p],
        load k 1 [.div (a 0) 2, a j, a p],
        assign m (v q * v k),
        accum s .add (v m) [p]]
    [loop 0 4 none [
      loop 1 n none [
        loop 2 n (some (a 1 + 1)) [
          score 2 3 0 1 2 3,
          assign 4 (.lit (2/5) * v 3),
          accum 5 .maximum (v 4) [2]],
        loop 4 n (some (a 1 + 1)) [
          score 4 5 6 7 8 9,
          assign 10 (.call .exp (.lit (2/5) * v 9 - v 5)),
          accum 11 .add (v 10) [4]],
        loop 6 2 none [
          loop 7 n (some (a 1 + 1)) [
            score 7 8 12 13 14 15,
            assign 16 (.div (.call .exp (.lit (2/5) * v 15 - v 5)) (v 11)),
            load 17 2 [.div (a 0) 2, a 7, a 6],
            assign 18 (v 16 * v 17),
            accum 19 .add (v 18) [7]],
          write 3 [a 1, (2 : ℤ) * a 0 + a 6] (v 19)]]]]

/-- The same attention with other loops: over the row, the key heads, and the two query heads of each. -/
def attentionInDigits (n : ℕ) : Kernel where
  inputs := (attention n).inputs
  outputs := (attention n).outputs
  body := [
    loop 0 n none [
      loop 1 2 none [
        loop 2 2 none [
          loop 3 n (some (a 0 + 1)) [
            loop 4 2 none [
              load 0 0 [(2 : ℤ) * a 1 + a 2, a 0, a 4],
              load 1 1 [a 1, a 3, a 4],
              assign 2 (v 0 * v 1),
              accum 3 .add (v 2) [4]],
            assign 4 (.lit (2/5) * v 3),
            accum 5 .maximum (v 4) [3]],
          loop 5 n (some (a 0 + 1)) [
            loop 6 2 none [
              load 6 0 [(2 : ℤ) * a 1 + a 2, a 0, a 6],
              load 7 1 [a 1, a 5, a 6],
              assign 8 (v 6 * v 7),
              accum 9 .add (v 8) [6]],
            assign 10 (.lit (2/5) * v 9 - v 5),
            assign 11 (.call .exp (v 10)),
            accum 12 .add (v 11) [5]],
          loop 7 2 none [
            loop 8 n (some (a 0 + 1)) [
              load 13 2 [a 1, a 8, a 7],
              loop 9 2 none [
                load 14 0 [(2 : ℤ) * a 1 + a 2, a 0, a 9],
                load 15 1 [a 1, a 8, a 9],
                assign 16 (v 14 * v 15),
                accum 17 .add (v 16) [9]],
              assign 18 (.lit (2/5) * v 17 - v 5),
              assign 19 (.call .exp (v 18)),
              assign 20 (.div (v 19) (v 12)),
              assign 21 (v 13 * v 20),
              accum 22 .add (v 21) [8]],
            write 3 [a 0, (4 : ℤ) * a 1 + (2 : ℤ) * a 2 + a 7] (v 22)]]]]]

/-- One nest, whatever the size. Cell `[i, c]` is at trip `t = 8 * i + c`, so the row is `t / 8`. The query head is
`c / 2 = t / 2 - 4 * (t / 8)`, the key head is `c / 4 = t / 4 - 2 * (t / 8)`, and the place in the head is `t % 2`.
```
for t in 0..8 * n:
  O[t / 8, t % 8] = sum over j in 0..t / 8 + 1 of V[key head, j, t % 2] * (weight(j) / (sum over l in 0..t / 8 + 1 of weight(l)))

score(q, j) = q * (sum over p in 0..2 of Q[query head, t / 8, p] * K[key head, j, p])
weight(j) = exp(score(2/5, j) - maximum(-1e30, maximum over l in 0..t / 8 + 1 of score(2/5, l)))
```
-/
def attentionNormal (n : ℕ) : NormalKernel where
  inputs := (attention n).inputs
  outputs := (attention n).outputs
  nests :=
    let row := trip 0 8
    let queryHead := trip 0 2 - (4 : ℤ) * trip 0 8
    let keyHead := trip 0 4 - (2 : ℤ) * trip 0 8
    -- `j` is the trip of the key, and `p` counts the loops around the one over the head
    let score (j : Integer) (p : ℕ) : Integer × Value := (2, .apply .product [
      one (once (.cell 0 [queryHead, row, trip p])), one (once (.cell 1 [keyHead, j, trip p]))])
    let weight (j : Integer) (p : ℕ) : Value := .apply (.call .exp) [one (.apply (.sum [2/5, -1] 0) [
      score j p,
      one (.apply .maximum [
        one (literal maximumStart), (row + 1, .apply (.sum [2/5] 0) [score (trip (p + 1)) (p + 2)])])])]
    [⟨3, 8 * n, [row, trip 0 - (8 : ℤ) * trip 0 8], .apply (.sum [1] 0) [(row + 1, .apply .product [
      one (once (.cell 2 [keyHead, trip 1, trip 0 - (2 : ℤ) * trip 0 2])),
      one (once (.apply .divide [
        one (once (weight (trip 1) 7)), one (.apply (.sum [1] 0) [(row + 1, weight (trip 5) 7)])]))])]⟩]

#guard (attention 3).WellFormed ∧ (attentionInDigits 3).WellFormed
#guard Equivalent (attention 3) (attentionInDigits 3)
#guard NormalOf (attention 2) (attentionNormal 2)
#guard NormalOf (attention 3) (attentionNormal 3)

/-! ### What the form keeps apart

Nothing but the laws makes two kernels compute the same thing. A product is not multiplied out, and a quotient is a
product only by a number whose reciprocal is exact. -/

/-- `out[0] = f(X[0], X[1], X[2])` -/
def ofThree (f : Expr Name → Expr Name → Expr Name → Expr Name) : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [1])]
  body := [load 0 0 [0], load 1 0 [1], load 2 0 [2], write 1 [0] (f (v 0) (v 1) (v 2))]

#guard ¬ Equivalent (ofThree fun x y z => (x + y) * z) (ofThree fun x y z => x * z + y * z)
#guard ¬ Equivalent (ofThree fun x y _ => .div x y) (ofThree fun x y _ => x * .div (.lit 1) y)
#guard ¬ Equivalent (ofThree fun x _ _ => .div x (.lit 3)) (ofThree fun x _ _ => .lit (1/3) * x)
#guard Equivalent (ofThree fun x _ _ => .div x (.lit (-4))) (ofThree fun x _ _ => .lit (-1/4) * x)
#guard Equivalent (ofThree fun x y _ => .div (x + y) (.lit 1)) (ofThree fun x y _ => x + y)
#guard Equivalent (ofThree fun x y _ => .div (x - x) y) (ofThree fun _ _ _ => .lit 0)
#guard Equivalent (ofThree fun x y _ => .max (.max x y) x) (ofThree fun x y _ => .max y x)
#guard ExactReciprocal (2 ^ 126) ∧ ExactReciprocal (-1 / 2 ^ 126) ∧ ¬ ExactReciprocal (2 ^ 127) ∧ ¬ ExactReciprocal 0
#guard Equivalent (ofThree fun x y z => .lit 2 * (x - y * .lit 3) + z) (ofThree fun x y z => z + x + x - .lit 6 * y)
#guard Equivalent (ofThree fun x y z => .lit 2 * x * (z * y)) (ofThree fun x y z => (y * x) * (z + z))

/-! ### Boxes of points

These stand apart from the kernels: what is a box, and what is no spelling of one. -/

/-- The cells `(j, j)` and `(j, j + 1)` for `j` in `0..8`. -/
def twoDiagonals : List (Point 2) := (List.range 8).flatMap fun j : ℕ => [![(j : ℤ), j], ![(j : ℤ), j + 1]]

/-- `for j in 0..8: for k in 0..2: (j, j + k)` -/
def alongDiagonal : Box 2 := ⟨![0, 0], [(![0, 1], 2), (![1, 1], 8)]⟩

/-- `for i in 0..8: for j in 0..9: (i, j)`, the smallest box over rows and columns that covers those cells. -/
def rowsAndColumns : Box 2 := ⟨![0, 0], [(![0, 1], 9), (![1, 0], 8)]⟩

#guard alongDiagonal.Spells twoDiagonals ∧ alongDiagonal.Canonical ∧ twoDiagonals.length = 16
#guard rowsAndColumns.Proper ∧ ¬ rowsAndColumns.Spells twoDiagonals ∧ rowsAndColumns.points.length = 72

-- Walked from the other ends and in the other order it is a box of the same cells, and not the canonical spelling.
#guard (⟨![7, 8], [(![-1, -1], 8), (![0, -1], 2)]⟩ : Box 2).Spells twoDiagonals
#guard ¬ (⟨![7, 8], [(![-1, -1], 8), (![0, -1], 2)]⟩ : Box 2).Canonical

/-- The points `0, 1, 2, 3` of length 1. -/
def four : List (Point 1) := [![0], ![1], ![2], ![3]]

#guard (⟨![0], [(![1], 4)]⟩ : Box 1).Spells four ∧ (⟨![0], [(![1], 4)]⟩ : Box 1).Canonical

-- The digits of `2 * a + b` give each of the four points once. They are no spelling: `2` is a multiple of `1`.
#guard (⟨![0], [(![1], 2), (![2], 2)]⟩ : Box 1).points.Perm four
#guard ¬ (⟨![0], [(![1], 2), (![2], 2)]⟩ : Box 1).Spells four

/-- Three points in no line. -/
def three : List (Point 2) := [![0, 0], ![1, 1], ![2, 5]]

/-- No box has these three points and no other. -/
theorem three_no_box (b : Box 2) : ¬ b.Spells three := by
  rintro ⟨_, h⟩
  obtain ⟨c, hc⟩ := across b.corner b.sides
  have hc : ∀ p ∈ three, c - p ∈ three := fun p hp => (h _).1 (hc p ((h p).2 hp))
  have first : c ∈ three := by simpa using hc 0 (by decide)
  exact (by decide : ∀ c ∈ three, ¬ ∀ p ∈ three, c - p ∈ three) c first hc

/-! ### Sets of points cut into boxes

`IsCut` is decided here in full: each box is compared with every other one that fits at its corner. A set has one cut
(`Statement.cut_unique`), so each list below is the cut of its set and no other list is. -/

-- A box is left whole.
#guard IsCut twoDiagonals.toFinset [alongDiagonal]

/-- The cells `(c, c)` for `c` in `0..8`, and the cell `(3, 4)`. -/
def diagonalAndCell : List (Point 2) := ![3, 4] :: (List.range 8).map fun c : ℕ => ![(c : ℤ), c]

#guard IsCut diagonalAndCell.toFinset [⟨![0, 0], [(![1, 1], 8)]⟩, ⟨![3, 4], []⟩]

-- The order the points are listed in says nothing.
#guard IsCut diagonalAndCell.reverse.toFinset [⟨![0, 0], [(![1, 1], 8)]⟩, ⟨![3, 4], []⟩]

-- The points `0, 1, 5` of length 1. The box of `0` and `5` has as many points as that of `0` and `1`, and a greater edge.
#guard IsCut ([![0], ![1], ![5]] : List (Point 1)).toFinset [⟨![0], [(![1], 2)]⟩, ⟨![5], []⟩]
#guard ¬ IsCut ([![0], ![1], ![5]] : List (Point 1)).toFinset [⟨![0], [(![5], 2)]⟩, ⟨![1], []⟩]

/-- The cells `(0, r)` for `r` in `0..8` and `(1, r)` for `r` in `4..12`. The two rows are one box, on a slant. -/
def shiftedRows : List (Point 2) :=
  (List.range 8).flatMap fun r : ℕ => [![0, (r : ℤ)], ![1, (r : ℤ) + 4]]

#guard IsCut shiftedRows.toFinset [⟨![0, 0], [(![0, 1], 8), (![1, 4], 2)]⟩]

/-- Five cells in the shape of an L. -/
def corner : List (Point 2) := [![0, 0], ![0, 1], ![0, 2], ![1, 0], ![2, 0]]

#guard IsCut corner.toFinset [⟨![0, 0], [(![0, 1], 3)]⟩, ⟨![1, 0], [(![1, 0], 2)]⟩]

-- The column first is a box as large, and its edge is greater.
#guard ¬ IsCut corner.toFinset [⟨![0, 0], [(![1, 0], 3)]⟩, ⟨![0, 1], [(![0, 1], 2)]⟩]

/-- The cells `(i, j)` for `i` in `0..4` and `j` in `0..i + 1`. -/
def triangle : List (Point 2) :=
  (List.range 4).flatMap fun i : ℕ => (List.range (i + 1)).map fun j : ℕ => ![(i : ℤ), j]

-- The rule cuts a triangle into pieces that are not its rows.
#guard IsCut triangle.toFinset
  [⟨![0, 0], [(![1, 0], 3), (![1, 1], 2)]⟩, ⟨![2, 2], [(![1, -2], 2)]⟩, ⟨![3, 2], [(![0, 1], 2)]⟩]

/-! ### Nests that share their loops

These stand apart from the kernels too. A key and a store are names here, and `apart` gives each nest loops of its own. -/

/-- `for i: { A }; for i: { B }` -/
def twoLoops : Body String String := apart [(["i"], "A"), (["i"], "B")]

/-- `for i: { A; B }` -/
def oneLoop : Body String String := .loop "i" (.store "A" (.store "B" .done)) .done

example : twoLoops.Merge oneLoop := .here "i" _ .done _ .done
#guard oneLoop.Shared ∧ ¬ twoLoops.Shared ∧ oneLoop.nests = twoLoops.nests

/-- `for i: { for j: { A; C }; for k: { B } }` -/
def threeNests : Body String String :=
  .loop "i" (.loop "j" (.store "A" (.store "C" .done)) (.loop "k" (.store "B" .done) .done)) .done

-- First the loops over `i`, one after the other, and then the two over `j` inside.
example : (apart [(["i", "j"], "A"), (["i", "k"], "B"), (["i", "j"], "C")]).Merges threeNests :=
  .head (.here "i" _ .done _ _) (.head (.here "i" _ .done _ .done)
    (.single (.inside "i" _ (.here "j" _ (.loop "k" (.store "B" .done) .done) _ .done))))
#guard threeNests.Shared
#guard threeNests.nests.Perm [(["i", "j"], "A"), (["i", "k"], "B"), (["i", "j"], "C")]

-- `for i: { for k: { A } }; for j: { for k: { B } }`: the outer keys differ, so nothing is shared, the loops over `k`
-- neither, since they do not stand in the same body.
#guard (apart [(["i", "k"], "A"), (["j", "k"], "B")]).Shared

-- `for i: { A }; for j: { for i: { B } }`: the loops over `i` stand at different depths, and stay apart. So do a loop
-- and one inside it, `for i: { A; for i: { B } }`.
#guard (apart [(["i"], "A"), (["j", "i"], "B")]).Shared
#guard (.loop "i" (.store "A" (.loop "i" (.store "B" .done) .done)) .done : Body String String).Shared

/-- `for i: { A }; for i: { B }; for i: { C }` -/
def threeLoops : Body String String := apart [(["i"], "A"), (["i"], "B"), (["i"], "C")]

/-- `for i: { … }` with these stores. -/
def storesUnder (stores : List String) : Body String String := .loop "i" (stores.foldr .store .done) .done

-- The order of the stores in a loop has to be free: it tells which loops were merged first.
example : threeLoops.Merges (storesUnder ["A", "B", "C"]) :=
  .head (.here "i" _ .done _ _) (.single (.here "i" _ .done _ .done))
example : threeLoops.Merges (storesUnder ["A", "C", "B"]) :=
  .head (.here "i" _ (.loop "i" (.store "B" .done) .done) _ .done) (.single (.here "i" _ .done _ .done))
#guard (storesUnder ["A", "B", "C"]).Shared ∧ (storesUnder ["A", "C", "B"]).Shared
#guard storesUnder ["A", "B", "C"] ≠ storesUnder ["A", "C", "B"]

-- A nest that is there twice stays there twice.
example : (apart [(["i"], "A"), (["i"], "A")]).Merge (storesUnder ["A", "A"]) := .here "i" _ .done _ .done
#guard ¬ (storesUnder ["A", "A"]).nests.Perm (storesUnder ["A"]).nests

-- An empty loop is in no nest: this body and the body with no statement have the same nests, and every loop shared.
#guard (storesUnder []).Shared ∧ (storesUnder []).nests = [] ∧ storesUnder [] ≠ .done

/-- Three nests of one loop each: nest 0 reads the buffer `X`, nest 1 reads `X` and `Y`, and nest 2 reads `Y`. -/
def reads : Fin 3 → List String := ![["X"], ["X", "Y"], ["Y"]]

/-- "The same loop" as a relation between two nests: some buffer is read by both. -/
def commonBuffer (a b : Fin 3) : Prop := ∃ x ∈ reads a, x ∈ reads b

instance : DecidableRel commonBuffer := fun a b => inferInstanceAs (Decidable (∃ x ∈ reads a, x ∈ reads b))

-- Nest 1 can share its loop with nest 0 or with nest 2, and then nothing is left to share. These are two results.
#guard NothingLeftToShare commonBuffer [[0, 1], [2]] ∧ NothingLeftToShare commonBuffer [[0], [1, 2]]
#guard ¬ NothingLeftToShare commonBuffer [[0, 1, 2]] ∧ ¬ NothingLeftToShare commonBuffer [[0], [1], [2]]

/-! ### Facts about joining and sharing

These stand apart from the kernels too. -/

-- Every box of the cells `(j, j)` and `(j, j + 1)` has the two sides of `alongDiagonal`, whatever its corner.
example (b : Box 2) (h : b.Spells twoDiagonals) :
    (b.sides.map Box.forwards).Perm (alongDiagonal.sides.map Box.forwards) :=
  have along : alongDiagonal.Spells twoDiagonals := by decide
  box_sides 2 b _ h.1 along.1 fun p => (h.2 p).trans (along.2 p).symm

/-- `for k in 0..4: S[2 * k] = …; for k in 0..4: S[2 * k + 1] = …`: the first store passes `(k, 0)`, the second `(k, 1)`,
and each stores the cell `2 * k + j` of what it passes. -/
def evenAndOdd : List (Point 2) :=
  (List.range 4).map (fun k : ℕ => point k 0) ++ (List.range 4).map fun k : ℕ => point k 1

-- No cell is stored twice, and there are 8 trips for the 8 points of `for k in 0..4: for j in 0..2`. So they fill it.
#guard (evenAndOdd.map fun p => 2 * p 0 + p 1).Nodup
#guard evenAndOdd.length = 8 ∧ evenAndOdd.Perm (⟨point 0 0, [(point 0 1, 2), (point 1 0, 4)]⟩ : Box 2).points

/-- Two calls in loops of their own, and both pass the rows `0..4`. -/
def rowsTwice : List ℕ := List.range 4 ++ List.range 4

-- They make 8 calls, as many as the box of the rows `0..8` has points, and every row passed is in it. But the rows
-- `4..8` are not passed. So the count is enough only where no two trips pass the same point.
#guard rowsTwice.length = (List.range 8).length ∧ rowsTwice ⊆ List.range 8 ∧ ¬ rowsTwice.Nodup
#guard ¬ rowsTwice.Perm (List.range 8) ∧ ∀ row ∈ List.range 8, 4 ≤ row → row ∉ rowsTwice

/-- `for i in 0..3: for j in 0..4: S[i, j] = …`, and then the same loops with a load of `S[i, max(j - 1, 0)]`. -/
def loadsBefore : List (Trip × Trip) :=
  (List.range 3).flatMap fun i : ℕ => (List.range 4).map fun j : ℕ => ([(i : ℤ), max ((j : ℤ) - 1) 0], [(i : ℤ), j])

/-- The same with a load of `S[i, min(j + 1, 3)]`, which the first nest stores one trip later. -/
def loadsAfter : List (Trip × Trip) :=
  (List.range 3).flatMap fun i : ℕ => (List.range 4).map fun j : ℕ => ([(i : ℤ), min ((j : ℤ) + 1) 3], [(i : ℤ), j])

-- Both loops can be shared with the first, and the loop over `i` alone with the second.
#guard shareFrom loadsBefore 0 2 = 2 ∧ shareFrom loadsAfter 0 2 = 1
#guard LegalToShare loadsAfter 0 ∧ LegalToShare loadsAfter 1 ∧ ¬ LegalToShare loadsAfter 2

/-- Three nests over `i` in `0..4`. Nest 0 stores `S[i]`, nest 1 loads `S[3 - i]`, and nest 2 does not touch `S`. These are
the dependences from one nest to another. -/
def reversed (a b : Fin 3) : List (Trip × Trip) :=
  if a = 0 ∧ b = 1 then (List.range 4).map fun i : ℕ => ([3 - (i : ℤ)], [(i : ℤ)]) else []

/-- "May share" as a relation between two nests: sharing their one loop is legal. -/
def mayShare (a b : Fin 3) : Prop := LegalToShare (reversed a b) 1 ∧ LegalToShare (reversed b a) 1

instance : DecidableRel mayShare := fun _ _ => inferInstanceAs (Decidable (_ ∧ _))

-- Nests 0 and 1 may not share, and nest 2 may share with either. So there are two ways to share with nothing left to
-- share, `{0, 2}, {1}` and `{0}, {2, 1}`: the legal depths of each two nests do not say how to share three.
#guard ¬ mayShare 0 1 ∧ mayShare 0 2 ∧ mayShare 2 1
example : NothingLeftToShare mayShare [[0, 2], [1]] ∧ NothingLeftToShare mayShare [[0], [2, 1]] :=
  have two := relation_two_results _ mayShare (by decide) (fun _ _ => And.symm) 0 2 1 (by decide) (by decide) (by decide)
  ⟨two.1, two.2.1⟩

/-! ### Integer expressions of one loop variable

These stand apart from the kernels as well. `x` is the loop variable, and no example gives the loop a size. Each is
decided by the first values of the two sides, in Lean's own kernel. -/

def x : Formula := .var
instance (n : ℕ) : OfNat Formula n := ⟨.lit n⟩
instance : Add Formula := ⟨.add⟩
instance : Sub Formula := ⟨.sub⟩
instance : HMul ℤ Formula Formula := ⟨.mul⟩
instance : HDiv Formula ℕ+ Formula := ⟨.div⟩
instance : HMod Formula ℕ+ Formula := ⟨.mod⟩

/-- `a == b` -/
def is (a b : Formula) : Test := .and (.le a b) (.le b a)

/-- `x / 2` is less than half by `x % 2`, and the choice in it does nothing: `2 * ((1 <= x ? x : 0) / 2) + x % 2` -/
def halves : Formula := (2 : ℤ) * (Formula.choose (.le 1 x) x 0 / (2 : ℕ+)) + x % (2 : ℕ+)

example : halves.Same x := by decide

-- `1 == x % 2 || 1 != x` holds at every trip. `x + 1 <= x` holds at none, and `x == 3` at some.
example : (Test.or (is 1 (x % (2 : ℕ+))) (.not (is 1 x))).Always := by decide
example : (Test.le (x + 1) x).Never ∧ ¬ (is x 3).Never ∧ ¬ (is x 3).Always := by decide

example : (x / (2 : ℕ+) / (3 : ℕ+)).Same (x / (6 : ℕ+)) := by decide
example : ((x + 4) / (2 : ℕ+)).Same (x / (2 : ℕ+) + 2) := by decide
example : (x % (4 : ℕ+) / (2 : ℕ+)).Same (x / (2 : ℕ+) % (2 : ℕ+)) := by decide
example : (x.min 5).Same (x - (x - 5).max 0) := by decide
example : ¬ (x / (2 : ℕ+)).Same ((x + 1) / (2 : ℕ+)) := by decide

/-- `x % 2 == 0 ? x : 0` -/
def evenOnly : Formula := .choose (is (x % (2 : ℕ+)) 0) x 0

-- Its period is 2. From 0 to 2 the even numbers rise by 2, and from 1 to 3 the odd ones by nothing: two slopes.
#guard evenOnly.form = ⟨0, 2, [0, 0, 2, 0]⟩
-- No threshold makes 1 a period.
example : ¬ ∃ past, Straight evenOnly.eval past 1 := fun ⟨_, h⟩ =>
  absurd ((form_shapes _ _ (form_computed evenOnly) _ _).1 h).2.2 (by decide)

-- The forms of expressions that are equal are the same, also where the shapes computed from them are not.
#guard halves.form = x.form ∧ halves.shape ≠ x.shape
#guard (x.min 5).form = ⟨5, 1, [0, 1, 2, 3, 4, 5, 5]⟩ ∧ (x - (x - 5).max 0).form = (x.min 5).form
#guard ((x - 3).max 0).form = ⟨3, 1, [0, 0, 0, 0, 1]⟩
#guard (x / (2 : ℕ+)).form = ⟨0, 2, [0, 0, 1, 1]⟩ ∧ (x % (2 : ℕ+)).form = ⟨0, 2, [0, 1, 0, 1]⟩

-- A form gives every value of its function, far past the stored ones.
#guard (x.min 5).form.at_ 1000 = 5 ∧ evenOnly.form.at_ 1000 = 1000 ∧ evenOnly.form.at_ 1001 = 0

-- `min(x, 5)` and `x` are equal on `0..6` and not on `0..7`. Their forms differ, and 7 values are enough for any range.
example : (∀ n < 6, (x.min 5).eval n = x.eval n) ∧ (x.min 5).eval 6 ≠ x.eval 6 := by decide
#guard (x.min 5).form ≠ x.form ∧ Shape.enough ⟨5, 1⟩ ⟨0, 1⟩ = 7

-- The stored values grow with the threshold: a clamp at 100 stores 102.
#guard ((x - 100).max 0).form.values.length = 102

/-! ### Integer functions on a fixed range

The same expressions in a loop `0..n`. `formOn` computes their form there. -/

-- On `0..8`.
#guard formOn x.eval 8 = ⟨0, 1, [0, 1]⟩
#guard formOn (x / (2 : ℕ+)).eval 8 = ⟨0, 2, [0, 0, 1, 1]⟩
#guard formOn ((x - 3).max 0).eval 8 = ⟨3, 1, [0, 0, 0, 0, 1]⟩

-- `x % 4` passes 4 once in `0..8`. There it is `x` ahead of 4 and `x - 4` from 4 on: 6 values. Its form with no size fits
-- as well, and stores 8. From 11 places on it is the shortest.
#guard formOn (x % (4 : ℕ+)).eval 8 = ⟨4, 1, [0, 1, 2, 3, 0, 1]⟩ ∧ (x % (4 : ℕ+)).form.Fits (x % (4 : ℕ+)).eval 8
#guard formOn (x % (4 : ℕ+)).eval 10 = ⟨2, 3, [0, 1, 2, 3, 0, 1, 2, 3]⟩
#guard formOn (x % (4 : ℕ+)).eval 11 = (x % (4 : ℕ+)).form

-- The clamp never bites on `0..6`, so there `min(x, 5)` has the form of `x`. On `0..8` it has its own.
#guard formOn (x.min 5).eval 6 = formOn x.eval 6
#guard formOn (x.min 5).eval 8 ≠ formOn x.eval 8 ∧ formOn (x.min 5).eval 8 = (x.min 5).form
example : FormOn (x.min 5).eval 6 ⟨0, 1, [0, 1]⟩ := (range_clamp 5 6).2 (by decide)

-- `max(x - 3, 0)` stores 5 values with no size. The range `0..4` is too short for them, and there it is 0.
#guard ((x - 3).max 0).form.values.length = 5 ∧ formOn ((x - 3).max 0).eval 4 = .constant 0

/-- `x % 2 == 0 ? x : 9 - 2 * x`, with the values `0, 7, 2, 3, 4, -1` -/
def twoLines : Formula := .choose (is (x % (2 : ℕ+)) 0) x (9 - (2 : ℤ) * x)

-- On `0..5` two forms with 4 values fit, and none with fewer. The normal form is the one with the least period.
#guard (⟨0, 2, [0, 7, 2, 3]⟩ : Form).Fits twoLines.eval 5 ∧ (⟨2, 1, [0, 7, 2, 3]⟩ : Form).Fits twoLines.eval 5
#guard formOn twoLines.eval 5 = ⟨2, 1, [0, 7, 2, 3]⟩
-- The next value tells them apart. So a form with 4 values can settle as late as at 6 places, and 8 are always enough.
#guard formOn twoLines.eval 6 = twoLines.form ∧ twoLines.form = ⟨0, 2, [0, 7, 2, 3]⟩
example : FormOn twoLines.eval 1000 twoLines.form := range_settles _ _ (form_computed twoLines) _ (by decide)

-- A range of one place has the constant.
#guard formOn (x + 7).eval 1 = .constant 7

-- `x <= 5` holds all over `0..6`, and not all over `0..7`.
#guard formOn (asInteger (Test.le x 5).eval) 6 = .constant 1 ∧ formOn (asInteger (Test.le x 5).eval) 7 ≠ .constant 1

/-! ### Integer expressions of several loop variables

`i` and `j` are two loop variables, and no loop has a size until the last part. An equality, and whether an expression
splits, are decided on a grid in Lean's own kernel. For that an expression is declared to mix no variables in a
comparison. -/

namespace Several

def i : MultiFormula 2 := .var 0
def j : MultiFormula 2 := .var 1
instance (c : ℕ) : OfNat (MultiFormula 2) c := ⟨.lit c⟩
instance : Add (MultiFormula 2) := ⟨.add⟩
instance : Sub (MultiFormula 2) := ⟨.sub⟩
instance : HMul ℤ (MultiFormula 2) (MultiFormula 2) := ⟨.mul⟩
instance : HDiv (MultiFormula 2) ℕ+ (MultiFormula 2) := ⟨.div⟩
instance : HMod (MultiFormula 2) ℕ+ (MultiFormula 2) := ⟨.mod⟩

/-- `8 * i + j`: the number 0, and the parts `8 * i` and `j`. -/
def address : MultiFormula 2 := (8 : ℤ) * i + j
instance : Fact (address.mixes = false) := ⟨by decide⟩

example : Splits address.eval := by decide
#guard address.splitForm = ⟨0, ![⟨0, 1, [0, 8]⟩, ⟨0, 1, [0, 1]⟩]⟩

/-- `i / 2 + j` -/
def halfAndNext : MultiFormula 2 := i / (2 : ℕ+) + j
instance : Fact (halfAndNext.mixes = false) := ⟨by decide⟩

example : Splits halfAndNext.eval := by decide
#guard halfAndNext.splitForm = ⟨0, ![⟨0, 2, [0, 0, 1, 1]⟩, ⟨0, 1, [0, 1]⟩]⟩

/-- `(i + 4 * j) / 4` is no sum as it is written, and it is `i / 4 + j`. -/
def carried : MultiFormula 2 := (i + (4 : ℤ) * j) / (4 : ℕ+)
def written : MultiFormula 2 := i / (4 : ℕ+) + j
instance : Fact (carried.mixes = false) := ⟨by decide⟩
instance : Fact (written.mixes = false) := ⟨by decide⟩

example : carried.Same written ∧ Splits carried.eval := by decide
#guard carried.splitForm = written.splitForm
-- Both split, so 8 values on each axis are enough. The grid has 64 points.
#guard carried.enough written = ![8, 8]

/-- `(i + j) / 2` does not split: it is 1 at `(1, 1)`, and 0 at the origin and one step along each axis. -/
def middle : MultiFormula 2 := (i + j) / (2 : ℕ+)
def middleTurned : MultiFormula 2 := (j + i) / (2 : ℕ+)
def twoHalves : MultiFormula 2 := i / (2 : ℕ+) + j / (2 : ℕ+)
instance : Fact (middle.mixes = false) := ⟨by decide⟩
instance : Fact (middleTurned.mixes = false) := ⟨by decide⟩
instance : Fact (twoHalves.mixes = false) := ⟨by decide⟩

example : ¬ Splits middle.eval := by decide
example : middle.Same middleTurned ∧ ¬ middle.Same twoHalves := by decide
-- Yet the two agree on both axes. Where one side does not split, the axes are not enough.
example (t : ℕ) : middle.eval (Pi.single 0 t) = twoHalves.eval (Pi.single 0 t) ∧
    middle.eval (Pi.single 1 t) = twoHalves.eval (Pi.single 1 t) :=
  ⟨show ((t : ℤ) + 0) / 2 = t / 2 + 0 / 2 by simp, show (0 + (t : ℤ)) / 2 = 0 / 2 + t / 2 by simp⟩

/-- `(2 * i + j) / 3` -/
def thirds : MultiFormula 2 := ((2 : ℤ) * i + j) / (3 : ℕ+)
instance : Fact (thirds.mixes = false) := ⟨by decide⟩

example : ¬ Splits thirds.eval := by decide

/-- `(i % 2 == 0 ? i : 0) + j`: the test reads one variable. -/
def evenRows : MultiFormula 2 :=
  .choose (.and (.le (i % (2 : ℕ+)) 0) (.le 0 (i % (2 : ℕ+)))) i 0 + j
instance : Fact (evenRows.mixes = false) := ⟨by decide⟩

example : Splits evenRows.eval := by decide
#guard evenRows.splitForm = ⟨0, ![evenOnly.form, ⟨0, 1, [0, 1]⟩]⟩

-- A comparison that mixes variables: `min(i, j)`, and `j <= i ? i : j`.
#guard (i.min j).mixes ∧ (MultiFormula.choose (.le j i) i j).mixes

-- What is mixed is read off the expression as written. `min(i + j, i + 5)` is mixed, and `i + min(j, 5)` is not.
#guard ((i + j).min (i + 5)).mixes ∧ (i + j.min 5).mixes = false
example : ((i + j).min (i + 5)).Same (i + j.min 5) := fun x =>
  show min ((x 0 : ℤ) + x 1) (x 0 + 5) = x 0 + min (x 1 : ℤ) 5 by omega

/-- `max(min(i, j) - 5, 0)` mixes variables, and there the grid says nothing: the expression is 0 on all of its grid, and
1 at `(6, 6)`. -/
def late : MultiFormula 2 := ((i.min j) - 5).max 0

example : late.mixes = true ∧ (∀ x, (∀ k, x k < late.grid k) → late.eval x = 0) ∧ late.eval ![6, 6] = 1 := by decide

-- On a box. `(2 * i + j) / 4` does not split, and it does for `j` in `0..2`: there `j` never carries, and it is `i / 2`.
def noCarry : MultiFormula 2 := ((2 : ℤ) * i + j) / (4 : ℕ+)
instance : Fact (noCarry.mixes = false) := ⟨by decide⟩

example : ¬ Splits noCarry.eval ∧ SplitsOn noCarry.eval ![8, 2] ∧ ¬ SplitsOn noCarry.eval ![8, 3] := by decide
#guard splitFormOn noCarry.eval ![8, 2] = ⟨0, ![⟨0, 2, [0, 0, 1, 1]⟩, .constant 0]⟩

-- `(i + j) / 2` does not split for `j` in `0..2`. For `j` in `0..1` it is a function of `i` alone.
example : ¬ SplitsOn middle.eval ![2, 2] ∧ SplitsOn middle.eval ![8, 1] := by decide

-- A box is finite, so there a comparison may mix variables. `min(i, j + 7)` is `i` for `i` in `0..8`.
example : (i.min (j + 7)).mixes = true ∧ SplitsOn (i.min (j + 7)).eval ![8, 4] ∧ ¬ SplitsOn (i.min j).eval ![2, 2] := by
  decide
#guard splitFormOn (i.min (j + 7)).eval ![8, 4] = splitFormOn i.eval ![8, 4]

-- On a large box the grid is still enough: 16 points for a million.
example : ∀ x, (∀ k, x k < ![1000, 1000] k) → middle.eval x = middleTurned.eval x :=
  ((same_by_grid 2 middle middleTurned (by decide) (by decide)).2 _).2 (by decide)

end Several

/-! ### When two trips pass the same arguments

`x` is the coordinate an argument reads. Lean's own kernel decides most of these, one coordinate at a time. -/

section Work

/-- The coordinates `a5` and `a6` are 0 and 1. The arguments are `a6`, `a6 < 5 ? a6 : 0` and `a5`. -/
def clamped {n : ℕ} : Fin 3 → Fin (n + 2) × Formula := ![(1, x), (1, .choose (.le x 4) x 0), (0, x)]

-- Nothing repeats, since each coordinate is an argument itself. This is so on every box, and not only on 6 by 8.
example : ¬ WorkRepeats (tripsOf ![6, 8]) (formulaArguments (clamped (n := 0))) := by decide
example (r : Fin 2 → ℕ) : ¬ WorkRepeats (tripsOf r) (formulaArguments (clamped (n := 0))) := by
  refine fun h => ?_
  obtain ⟨-, i, h⟩ := (work_by_coordinates _ _ (fun k => (clamped k).1) r fun k v => (clamped k).2.eval v).1 h
  match i with
  | 0 => exact coordinate_settled _ _ _ ⟨2, rfl⟩ (fun _ _ _ _ => Int.ofNat_inj.1) h
  | 1 => exact coordinate_settled _ _ _ ⟨0, rfl⟩ (fun _ _ _ _ => Int.ofNat_inj.1) h

-- With a third coordinate that no argument reads, in `0..2`, it repeats. With that one in `0..1` it does not.
example : WorkRepeats (tripsOf ![6, 8, 2]) (formulaArguments (clamped (n := 1))) := by decide
example : ¬ WorkRepeats (tripsOf ![6, 8, 1]) (formulaArguments (clamped (n := 1))) := by decide

-- A box with no trip repeats nothing, though the third coordinate alone still repeats.
example : ¬ WorkRepeats (tripsOf ![0, 8, 2]) (formulaArguments (clamped (n := 1))) := by decide
example : RepeatsBelow 2 fun k : {k // (clamped (n := 1) k).1 = 2} => fun v => (clamped (n := 1) k).2.eval v := by decide

-- `x / 16` on `0..64` repeats. With `x % 16` beside it, it does not. The clamp `x < 3 ? x : 0` on `0..8` repeats.
example : RepeatsBelow 64 fun (_ : Unit) v => (x / (16 : ℕ+)).eval v := by decide
example : ¬ RepeatsBelow 64 fun k v => (![x / (16 : ℕ+), x % (16 : ℕ+)] k).eval v :=
  coordinate_quotient _ _ _ 0 1 16 (fun _ _ => rfl) fun _ _ => rfl
example : RepeatsBelow 8 fun (_ : Unit) v => (Formula.choose (.le x 2) x 0).eval v := by decide

/-- `x / 96`, `x / 12 % 8` and `x % 12` -/
def threeDigits : Fin 3 → Formula := ![x / (96 : ℕ+), x / (12 : ℕ+) % (8 : ℕ+), x % (12 : ℕ+)]

-- On `0..4608` the chain of digits settles it, and no value is listed. It does so on every range.
example (n : ℕ) : ¬ RepeatsBelow n fun k v => (threeDigits k).eval v := by
  refine coordinate_digits _ _ _ 2 (fun j => if j = 0 then 12 else 8) (fun j hj => ?_) (.inr ⟨0, fun v _ => ?_⟩)
  · match j with
    | 0 => exact ⟨2, fun v _ => by simp; rfl⟩
    | 1 => exact ⟨1, fun v _ => by simp; rfl⟩
  · simp [Finset.prod_range_succ]; rfl

-- `8 * i + k` on 4 by 8 is a flat index, so nothing repeats. On 4 by 9 the step of one `i` and 8 `k` back fits.
example : ¬ WorkRepeats (tripsOf ![4, 8]) fun (_ : Unit) v => 8 * (v 0 : ℤ) + v 1 :=
  work_flat_index _ _ _ _ () 0 fun v _ => by
    simp [show flatWeight ![4, 8] 0 = 8 by decide, show flatWeight ![4, 8] 1 = 1 by decide]
example : WorkRepeats (tripsOf ![4, 9]) fun (_ : Unit) v => 8 * (v 0 : ℤ) + v 1 := by
  simpa using (work_two_weights ![4, 9] 8 1 (by decide)).2 (by decide)

-- `i + k` alone repeats on 2 by 2. With `i - k` beside it, nothing repeats on any box.
example : WorkRepeats (tripsOf ![2, 2]) fun (_ : Unit) v => (v 0 : ℤ) + v 1 := by
  simpa using (work_two_weights ![2, 2] 1 1 (by decide)).2 (by decide)
example (r : Fin 2 → ℕ) :
    ¬ WorkRepeats (tripsOf r) fun k v => 0 + ∑ i, (![![1, 1], ![1, -1]] : Fin 2 → Fin 2 → ℤ) k i * v i := by
  refine (work_independent (Fin 2) (Fin 2) (fun _ => 0) _).2 (Fintype.linearIndependent_iff.2 fun d h => ?_) r
  have h0 := congrFun h 0
  have h1 := congrFun h 1
  simp [Fin.sum_univ_two] at h0 h1
  exact Fin.forall_fin_two.2 ⟨by omega, by omega⟩

/-- The trips of `for i in 0..2: for k in 0..i + 1`: `(0, 0)`, `(1, 0)` and `(1, 1)`. -/
def lowerTrips : Set (Fin 2 → ℕ) := {v | v 0 < 2 ∧ v 1 < v 0 + 1}

-- `i + k` is 0, 1 and 2 on them, so nothing repeats. On the box around them it does: `(0, 1)` and `(1, 0)` both give 1.
example : lowerTrips ⊆ tripsOf ![2, 2] := fun v ⟨h0, h1⟩ => Fin.forall_fin_two.2 ⟨h0, show v 1 < 2 by omega⟩
example : ¬ WorkRepeats lowerTrips fun (_ : Unit) v => (v 0 : ℤ) + v 1 := by
  rintro ⟨v, ⟨h0, h1⟩, w, ⟨h0', h1'⟩, ne, same⟩
  have : (v 0 : ℤ) + v 1 = w 0 + w 1 := same ()
  exact ne (funext (Fin.forall_fin_two.2 ⟨by omega, by omega⟩))

end Work

/-! ### Arguments written over digits

`v 0` and `v 1` are the coordinates of a trip `v`. A flat sum of parts that fit is replaced by its parts, and Lean's own
kernel then decides one coordinate at a time. -/

section Digits

-- `(4 * d0 + d1) % 4` and `(4 * d0 + d1) / 4`, with `d1` below 4, are `d1` and `d0`. As expressions, on the box 6 by 4.
example : ∀ v, (∀ k, v k < ![6, 4] k) →
    (((4 : ℤ) * Several.i + Several.j) % (4 : ℕ+)).eval v = Several.j.eval v ∧
      (((4 : ℤ) * Several.i + Several.j) / (4 : ℕ+)).eval v = Several.i.eval v := by decide

/-- `40 * d0 + 4 * d1 + d2` as a flat sum. The first range is never read, and stands as 1. -/
theorem three_parts (d0 d1 d2 : ℤ) : flatSum ![1, 10, 4] ![d0, d1, d2] = 40 * d0 + 4 * d1 + d2 := by
  simp [flatSum, Fin.sum_univ_three, show flatWeight ![1, 10, 4] 0 = 40 by decide,
    show flatWeight ![1, 10, 4] 1 = 4 by decide, show flatWeight ![1, 10, 4] 2 = 1 by decide]

-- With `d1` below 10 and `d2` below 4: `% 4` is `d2`, `/ 4` is `10 * d0 + d1`, and `/ 4 % 10` is `d1`. `d0` is any integer.
example (d0 d1 d2 : ℤ) (h1 : 0 ≤ d1 ∧ d1 < 10) (h2 : 0 ≤ d2 ∧ d2 < 4) :
    (40 * d0 + 4 * d1 + d2) % 4 = d2 ∧ (40 * d0 + 4 * d1 + d2) / 4 = 10 * d0 + d1 ∧
      (40 * d0 + 4 * d1 + d2) / 4 % 10 = d1 := by
  have fit : Fits ![1, 10, 4] ![d0, d1, d2] := fun j hj => match j with
    | 0 => absurd hj (by decide)
    | 1 => h1
    | 2 => h2
  have weight : flatWeight ![1, 10, 4] 1 = 4 := by decide
  have rest := (flat_remainder 3 _ _ 1 fit).1
  have front := (flat_quotient 3 _ _ 1 fit).1
  have digit := flat_digit 3 _ _ 1 fit h1.1 h1.2
  rw [three_parts, weight] at rest front digit
  have last : flatSum (after 1 ![1, 10, 4]) (after 1 ![d0, d1, d2]) = d2 := by simp [flatSum, flatWeight, after]
  have two : flatSum (upTo 1 ![1, 10, 4]) (upTo 1 ![d0, d1, d2]) = 10 * d0 + d1 :=
    (Fin.sum_univ_two _).trans (congrArg₂ (· + ·) (congrArg (· * d0) (show ((flatWeight _ _ : ℕ) : ℤ) = 10 by decide))
      (one_mul d1))
  exact ⟨rest.trans last, front.trans two, digit⟩

-- The first part has no range. Where it is past the one written for it, the last remainder is not that part.
example : flatSum ![2, 4] ![5, 1] / flatWeight ![2, 4] 0 % 2 = 1 := by decide

/-- An argument `D * a + b + c` beside others, where `a`, `b` and the others are each an expression of one coordinate. Its
two parts take its place, and then `decide` reads one coordinate after another. -/
theorem by_two_parts {κ : Type} {n : ℕ} (range : Fin n → ℕ) (D c : ℤ) (a b : Fin n × Formula) (others : κ → Fin n × Formula)
    (fit : ∀ v ∈ tripsOf range, 0 ≤ b.2.eval (v b.1) ∧ b.2.eval (v b.1) < D) :
    WorkRepeats (tripsOf range)
        (Sum.elim ![fun v => D * a.2.eval (v a.1) + b.2.eval (v b.1) + c] (formulaArguments others)) ↔
      WorkRepeats (tripsOf range) (formulaArguments (Sum.elim ![a, b] others)) := by
  have parts : formulaArguments (Sum.elim ![a, b] others) =
      Sum.elim ![fun v => a.2.eval (v a.1), fun v => b.2.eval (v b.1)] (formulaArguments others) := by
    funext k
    match k with
    | .inl 0 | .inl 1 | .inr _ => rfl
  rw [parts]
  exact together_work _ _ _ _ _ _ (together_beside _ _ _ _ _ _ _ _ _ _
    (flat_two_together _ _ D c _ _ fit) (together_values _ _ _ _ _ fun _ _ _ => rfl))

theorem fits_range {n : ℕ} {range : Fin n → ℕ} {i : Fin n} {D : ℕ} (h : range i ≤ D) :
    ∀ v ∈ tripsOf range, 0 ≤ Formula.var.eval (v i) ∧ Formula.var.eval (v i) < D := fun _ hv =>
  ⟨Int.natCast_nonneg _, Int.ofNat_lt.2 ((hv i).trans_le h)⟩

-- `8 * (a1 / 6) + a7` and `a1 % 6`, with `a7` below 8: nothing repeats. The first argument alone repeats.
example : ¬ WorkRepeats (tripsOf ![24, 8])
    (Sum.elim ![fun v => 8 * (x / (6 : ℕ+)).eval (v 0) + x.eval (v 1) + 0] (formulaArguments ![(0, x % (6 : ℕ+))])) :=
  (by_two_parts _ 8 0 (0, _) (1, _) _ (fits_range (by decide))).not.2 (by decide)
example : WorkRepeats (tripsOf ![24, 8])
    (Sum.elim ![fun v => 8 * (x / (6 : ℕ+)).eval (v 0) + x.eval (v 1) + 0] (formulaArguments (![] : Fin 0 → _))) :=
  (by_two_parts _ 8 0 (0, _) (1, _) _ (fits_range (by decide))).2 (by decide)

-- `128 * (a1 / 384) + a7 + 2048` and `a1 % 384`, with `a7` below 128 and any range of `a1`. No value is listed: a quotient
-- with its remainder settles `a1`, and `a7` is a part itself.
example (n : ℕ) : ¬ WorkRepeats (tripsOf ![n, 128]) (Sum.elim
    ![fun v => 128 * (x / (384 : ℕ+)).eval (v 0) + x.eval (v 1) + 2048] (formulaArguments ![(0, x % (384 : ℕ+))])) := by
  refine (by_two_parts _ 128 2048 (0, _) (1, _) _ (fits_range le_rfl)).not.2 fun h => ?_
  obtain ⟨-, i, h⟩ := (work_by_coordinates _ _ (fun k => (Sum.elim ![(0, x / (384 : ℕ+)), (1, x)]
    ![(0, x % (384 : ℕ+))] k : Fin 2 × Formula).1) _ fun k v => (Sum.elim ![(0, x / (384 : ℕ+)), (1, x)]
    ![(0, x % (384 : ℕ+))] k : Fin 2 × Formula).2.eval v).1 h
  match i with
  | 0 => exact coordinate_quotient _ _ _ ⟨.inl 0, rfl⟩ ⟨.inr 0, rfl⟩ 384 (fun _ _ => rfl) (fun _ _ => rfl) h
  | 1 => exact coordinate_settled _ _ _ ⟨.inl 1, rfl⟩ (fun _ _ _ _ => Int.ofNat_inj.1) h

-- The same argument written as an expression. The check by bounds says that its parts fit, and lists no trip.
example : EqualTogether (tripsOf ![4608, 128])
    ![fun v => (MultiFormula.flat 2048 ![1, 128] ![Several.i / (384 : ℕ+), Several.j]).eval v]
    fun k v => (![Several.i / (384 : ℕ+), Several.j] k).eval v := written_together _ _ _ _ _ _ (by decide)
#guard fitsByBounds ![4608, 129] ![1, 128] ![Several.i / (384 : ℕ+), Several.j] = false

/-- `4 * d0 + d1` -/
def number (v : Fin 2 → ℕ) : ℤ := 4 * (v 0 : ℤ) + v 1

/-- One argument `4 * d0 + d1` repeats exactly when a step of 1 and 4 back fits in the box. -/
theorem number_repeats (range : Fin 2 → ℕ) : WorkRepeats (tripsOf range) ![number] ↔ 1 < range 0 ∧ 4 < range 1 := by
  rw [together_work _ _ _ _ ![number] (fun (_ : Unit) v => 4 * (v 0 : ℤ) + 1 * v 1) fun _ _ _ _ => by simp [number]]
  simpa using work_two_weights range 4 1 (by decide)

-- `(4 * d0 + d1) / 4` with `d1` below 8 is `d0 + d1 / 4`, and mixes the two coordinates still. With the remainder beside
-- it, the two are replaced by the number `4 * d0 + d1`. So work repeats on 2 by 8, and does not on 2 by 4.
example (d0 d1 : ℤ) : (4 * d0 + d1) / 4 = d0 + d1 / 4 ∧ (4 * d0 + d1) % 4 = d1 % 4 := quotient_of_sum 4 d0 d1 (by decide)
example : WorkRepeats (tripsOf ![2, 8]) ![fun v => number v / 4, fun v => number v % 4] :=
  (together_work _ _ _ _ _ _ (quotient_together _ _ number 4)).2 ((number_repeats _).2 (by decide))
example : ¬ WorkRepeats (tripsOf ![2, 4]) ![fun v => number v / 4, fun v => number v % 4] :=
  (together_work _ _ _ _ _ _ (quotient_together _ _ number 4)).not.2 ((number_repeats _).not.2 (by decide))

-- A quotient is rounded down, so with `b` below 0 it goes below `a`: `(4 * 1 - 1) / 4` is `1 + (-1)`, and the remainder 3.
example : ((4 : ℤ) * 1 + -1) / 4 = 1 + -1 / 4 ∧ (-1 : ℤ) / 4 = -1 ∧ ((4 : ℤ) * 1 + -1) % 4 = 3 := by decide

-- The parts have to fit. With `d1` below 8, `4 * d0 + d1` repeats: `(0, 4)` and `(1, 0)` both give 4. Its parts do not.
example : WorkRepeats (tripsOf ![2, 8]) ![number] ∧
    ¬ WorkRepeats (tripsOf ![2, 8]) (formulaArguments ![(0, x), (1, x)]) :=
  ⟨(number_repeats _).2 (by decide), by decide⟩

-- `a0 / 96`, `a0 / 12 % 8` and `a0 % 12` are the digits of `a0` over the ranges 8 and 12, so they are replaced by `a0`.
example (N : ℤ) : digit ![1, 8, 12] N = ![N / 96, N / 12 % 8, N % 12] := by
  funext j
  match j with
  | 0 => rfl
  | 1 => rfl
  | 2 => exact congrArg (· % 12) (Int.ediv_one N)
example (trips : Set (Fin 1 → ℕ)) :
    EqualTogether trips (fun j v => digit ![1, 8, 12] (v 0) j) ![fun v => (v 0 : ℤ)] :=
  digits_together _ _ _ 2 _ (by decide)

end Digits

/-! ### Comparisons of two loop coordinates and a number

Variable 0 is nought, 1 is `i` and 2 is `j`, by their places in the text. Each answer is computed in Lean's own kernel,
from the closure. -/

section Differences

open DifferenceTest

/-- `x a <= x b + c` -/
def atMost {n : ℕ} (a b : Fin (n + 1)) (c : ℤ := 0) : DifferenceTest n := .le ⟨a, b, c⟩
/-- `x a < x b + c` -/
def below {n : ℕ} (a b : Fin (n + 1)) (c : ℤ := 0) : DifferenceTest n := .le ⟨a, b, c - 1⟩
/-- `x a == x b + c` -/
def equals {n : ℕ} (a b : Fin (n + 1)) (c : ℤ := 0) : DifferenceTest n := .and (atMost a b c) (atMost b a (-c))

/-- `for i in 0..8: for j in 0..i + 1` -/
def byRow : List (DifferenceLoop 2) := [⟨1, (0, 0), (0, 8)⟩, ⟨2, (0, 0), (1, 1)⟩]
/-- `for j in 0..8: for i in j..8` -/
def byColumn : List (DifferenceLoop 2) := [⟨2, (0, 0), (0, 8)⟩, ⟨1, (2, 0), (0, 8)⟩]

/-- The ranges of the two nests: `0 <= i`, `i <= 7`, `0 <= j`, `j <= i`, and `0 <= j`, `j <= 7`, `j <= i`, `i <= 7`. -/
def rowSystem : System 2 := byRow.flatMap DifferenceLoop.range
def columnSystem : System 2 := byColumn.flatMap DifferenceLoop.range

-- Both nests pass 36 points, in another order. The ranges are not the same constraints, and have one normal form.
#guard (pointsFrom 0 byRow).length = 36 ∧ (pointsFrom 0 byColumn).length = 36 ∧ pointsFrom 0 byRow ≠ pointsFrom 0 byColumn
example : rowSystem.Same columnSystem := by decide
example : ∀ x, x ∈ pointsFrom 0 byRow ↔ x ∈ pointsFrom 0 byColumn :=
  (nest_unique 2 byRow byColumn (by simp [Nested, byRow]) (by simp [Nested, byColumn]) (by decide) (by decide)).2 (by decide)

-- The bounds on `x a - x b`, row `a`. The last row says `j <= 7` and `j <= i`, and the first `-i <= 0` and `-j <= 0`.
#guard rowSystem.normal = some ![![0, 0, 0], ![7, 0, 7], ![7, 0, 0]]
-- As written the first nest has no bound of `j` by a number. Tightening through `i` finds it.
#guard rowSystem.written 2 0 = ⊤ ∧ columnSystem.written 2 0 = 7
example : rowSystem.Implies 2 0 7 ∧ ¬ rowSystem.Implies 2 0 6 := by decide

-- The causal mask `j <= i` holds at every point and `i < j` at none. `j == i` holds at some and not at others.
example : (atMost 2 1).Is true rowSystem ∧ (below 1 2).Is false rowSystem := by decide
example : ¬ (equals 2 1).Is true rowSystem ∧ ¬ (equals 2 1).Is false rowSystem := by decide
-- On the square `0..8` by `0..8` the mask holds at some points only.
def square : System 2 := [⟨0, 1, 0⟩, ⟨1, 0, 7⟩, ⟨0, 2, 0⟩, ⟨2, 0, 7⟩]
example : ¬ (atMost 2 1).Is true square ∧ ¬ (atMost 2 1).Is false square := by decide

-- A test with `not`, `and` and `or`: `not (i < 3 and j >= 3)` holds all over the triangle, and not all over the square.
example : (not (and (below 1 0 3) (atMost 0 2 (-3)))).Is true rowSystem ∧
    ¬ (not (and (below 1 0 3) (atMost 0 2 (-3)))).Is true square := by decide
example : (or (below 2 1) (equals 2 1)).Is true rowSystem := by decide

/-- `for t in 0..8: for k in t..t + 3` -/
def windowSystem : System 2 := List.flatMap DifferenceLoop.range [⟨1, (0, 0), (0, 8)⟩, ⟨2, (1, 0), (1, 3)⟩]

-- `k < t + 3` and `k <= 9` hold all over the window. `k <= 8` does not.
example : (below 2 1 3).Is true windowSystem ∧ (atMost 2 0 9).Is true windowSystem ∧ ¬ (atMost 2 0 8).Is true windowSystem := by decide

-- `i < j`, `j < k` and `k <= i + 1` go round a cycle with the sum -1, so no point has all three. With `k <= i + 2` the
-- three are one apart, and nothing bounds them by a number: `⊤`.
example : ¬ System.Solvable (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 1⟩] := by decide
#guard System.normal (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 1⟩] = none
-- Two systems with no solution have the same solutions, none, and need not have the same closure.
example : System.Same (n := 1) [⟨0, 0, -1⟩] [⟨1, 1, -1⟩] := by decide
#guard System.closure (n := 1) [⟨0, 0, -1⟩] ≠ System.closure (n := 1) [⟨1, 1, -1⟩]
example : System.Implies (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 2⟩] 2 1 1 := by decide
#guard System.closure (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 2⟩] 1 0 = ⊤

-- Two systems for `i = j = k`, each with three constraints and no one to spare: they go round the other way. So the
-- fewest constraints for a set of points are not unique, and the closure is.
example : System.Same (n := 3) [⟨1, 2, 0⟩, ⟨2, 3, 0⟩, ⟨3, 1, 0⟩] [⟨2, 1, 0⟩, ⟨3, 2, 0⟩, ⟨1, 3, 0⟩] := by decide

end Differences

/-! ### A function of one loop variable in its digits

Each expression with the period, the slope and the table that `digit_table` speaks of. The table is the values below the
period. -/

section Digits

/-- The period, the slope and the table of an expression that compares nothing. -/
def inDigits (e : Formula) : ℕ × ℤ × List ℤ := (e.shape.period, e.slope, (List.range e.shape.period).map e.eval)

#guard inDigits (x / (8 : ℕ+)) = (8, 1, [0, 0, 0, 0, 0, 0, 0, 0])
#guard inDigits (x % (8 : ℕ+)) = (8, 0, [0, 1, 2, 3, 4, 5, 6, 7])
#guard inDigits ((x + 3) / (8 : ℕ+)) = (8, 1, [0, 0, 0, 0, 0, 1, 1, 1])
#guard inDigits (x / (2 : ℕ+) + x / (3 : ℕ+)) = (6, 5, [0, 0, 1, 2, 3, 3])
#guard inDigits ((3 : ℤ) * x + x % (4 : ℕ+)) = (4, 12, [0, 4, 8, 12])

example : OneSlope ((x + 3) / (8 : ℕ+)).eval 8 1 := formula_slope _ rfl
example (n : ℕ) : ((x + 3) / (8 : ℕ+)).eval n = (1 : ℤ) * (n / 8 : ℕ) + ((x + 3) / (8 : ℕ+)).eval (n % 8) :=
  ((digit_table ((x + 3) / (8 : ℕ+)).eval 8 1).1 (formula_slope _ rfl)).2 n
-- The table of the shift is a comparison of the trailing digit.
example (n : ℕ) : ((x + 3) / (8 : ℕ+)).eval n = ((n / 8 : ℕ) : ℤ) + if n % 8 < 5 then 0 else 1 :=
  digit_shift 8 3 (by decide) n

/-- `8 * (x / 8) + x % 8` -/
def putBack : Formula := (8 : ℤ) * (x / (8 : ℕ+)) + x % (8 : ℕ+)

-- As written it has period 8 and slope 8. Its least period is 1, so it is a line and needs no digits.
#guard inDigits putBack = (8, 8, [0, 1, 2, 3, 4, 5, 6, 7]) ∧ putBack.form = ⟨0, 1, [0, 1]⟩
example : ∃ c s : ℤ, ∀ n : ℕ, putBack.eval n = c + s * n :=
  (digit_none _ _ (form_computed putBack)).2 (by decide)

-- The other periods above are the least ones, so there the split is the least.
#guard ((x + 3) / (8 : ℕ+)).form.period = 8 ∧ (x / (2 : ℕ+) + x / (3 : ℕ+)).form.period = 6 ∧
  ((3 : ℤ) * x + x % (4 : ℕ+)).form.period = 4

/-- `(x + 3) / 8` at the digits of `x` for 8 -/
def shiftAtDigits (d : Fin 2 → ℕ) : ℤ := ((x + 3) / (8 : ℕ+)).eval (fromDigits 8 d)

-- On `0..24` it splits over the digits of 3 by 8, and the parts are `q` and the table.
example : SplitsOnAs shiftAtDigits ![3, 8] 0 ![fun q => 1 * q, fun r => ((x + 3) / (8 : ℕ+)).eval r - 0] :=
  digit_parts ((x + 3) / (8 : ℕ+)).eval 8 1 (formula_slope _ rfl) 3
example : SplitsOn shiftAtDigits ![3, 8] := by decide
#guard splitFormOn shiftAtDigits ![3, 8] = ⟨0, ![x.form, formOn ((x + 3) / (8 : ℕ+)).eval 8]⟩

-- A choice gives two slopes: 2 for the even numbers, and 0 for the odd ones. So it does not split over the digits of 2.
#guard evenOnly.eval 2 - evenOnly.eval 0 = 2 ∧ evenOnly.eval 3 - evenOnly.eval 1 = 0
example : ¬ SplitsOn (fun d => evenOnly.eval (fromDigits 2 d)) ![2, 2] := by decide
-- A choice need not: this one holds a choice, and is `x`.
example : OneSlope halves.eval 1 1 := (digit_table _ _ _).2 ⟨one_pos, fun n => by
  rw [show halves.eval n = n from (by decide : halves.Same x) n, Nat.div_one, Nat.mod_one]
  simp [show halves.eval 0 = 0 by decide]⟩

-- A threshold: `max(x - 3, 0)` is no line for each value of a trailing digit, whatever the digit.
example (L : ℕ) : ¬ LineByClass ((x - 3).max 0).eval L := digit_threshold 3 (by decide) L

-- A short last block: the numbers below 20 are two blocks of 8 and the first 4 places of a third. That is no box.
example : ¬ ∃ r, shortLast 8 2 4 = tripsOf r := by rw [digit_no_box 8 2 4 (by decide)]; decide

/-- `x / 2 % 4`. Its period is 8 and its slope 0. -/
def pairs : Formula := x / (2 : ℕ+) % (4 : ℕ+)

-- Its table is `0, 0, 1, 1, 2, 2, 3, 3`. That is `r / 2` plus a table below 2, which is 0 and splits down to one value.
example : SplitsTable pairs.eval 8 2 1 ∧ SplitsTable pairs.eval 2 1 0 := by decide
example : ¬ LastTable pairs.eval 8 ∧ ¬ LastTable pairs.eval 2 ∧ LastTable pairs.eval 1 := by decide
-- The end is fixed and the way there is not. The table of `x % 6` splits by 3, by 2 and by 1, and always ends at 1.
example : SplitsTable (x % (6 : ℕ+)).eval 6 3 3 ∧ SplitsTable (x % (6 : ℕ+)).eval 6 2 2 ∧
    SplitsTable (x % (6 : ℕ+)).eval 6 1 1 := by decide
-- The tables of `(x + 3) / 8` and of `x / 2 + x / 3` do not split again.
example : LastTable ((x + 3) / (8 : ℕ+)).eval 8 ∧ LastTable (x / (2 : ℕ+) + x / (3 : ℕ+)).eval 6 := by decide

end Digits

/-! ### Places whose cell is a whole-number sum of the loops -/

section Places

/-- The point `(z)`. -/
def point1 (z : ℤ) : Point 1 := toLex ![z]

/-- `O[i, j]` over 2 by 4. -/
def upright : Place 2 2 := ⟨![2, 4], point 0 0, ![point 1 0, point 0 1]⟩

/-- `O[i, 3 - j]` with the loop over `j` around the loop over `i`. -/
def turned : Place 2 2 := ⟨![4, 2], point 0 3, ![point 0 (-1), point 1 0]⟩

-- They read the same cells, since their boxes have one spelling: the edges `(0, 1)` by 4 and `(1, 0)` by 2.
example : upright.Proper ∧ turned.Proper := by decide
#guard turned.box.spelling = ⟨point 0 0, [(point 0 1, 4), (point 1 0, 2)]⟩
example : upright.cells = turned.cells :=
  (same_cells _ _ _ upright turned (by decide) (by decide)).2 (congrArg₂ Box.mk (by decide) (by decide))

-- The link between the trips: `(i, j)` of the first is `(3 - j, i)` of the second. No other map keeps the cell.
example : ∀ x ∈ upright.trips, ![3 - x 1, x 0] ∈ turned.trips ∧ turned.cell ![3 - x 1, x 0] = upright.cell x := by decide

/-- `X[8 * i + k]` with `k` below 8, and `X[t]` over 32. -/
def flat : Place 2 1 := ⟨![4, 8], point1 0, ![point1 8, point1 1]⟩
def straight : Place 1 1 := ⟨![32], point1 0, ![point1 1]⟩

-- They read the same cells, each once. But the columns 8 and 1 depend on each other, so the first is no proper place and
-- `same_cells` says nothing of it. Its one coordinate has to be read as the two digits first.
example : straight.Proper ∧ ¬ flat.Proper := by decide
#guard flat.cells = straight.cells ∧ flat.reads = straight.reads
#guard flat.box.spelling ≠ straight.box.spelling

/-- `X[2 * i + 3 * k]` over 2 by 2: the cells 0, 2, 3 and 5. -/
def gaps : Place 2 1 := ⟨![2, 2], point1 0, ![point1 2, point1 3]⟩
#guard gaps.cells = {point1 0, point1 2, point1 3, point1 5}

/-- No proper box has these cells, so no place with independent columns reads them. -/
theorem gaps_no_box (b : Box 1) (proper : b.Proper) : ¬ ∀ p, p ∈ b.points ↔ p ∈ gaps.cells := by
  intro h
  obtain ⟨d, s⟩ := b
  have mem (p) : Mem p d s ↔ p ∈ gaps.cells := h p
  match s, proper with
  | [], _ =>
    have h0 := mem_nil.1 ((mem (point1 0)).2 (by decide))
    have h2 := mem_nil.1 ((mem (point1 2)).2 (by decide))
    exact absurd (h0.trans h2.symm) (by decide)
  | x :: y :: s, proper =>
    -- two edges on one line depend on each other
    have cross : y.1 0 • x.1 = x.1 0 • y.1 := funext fun i => by
      rw [Subsingleton.elim i 0]
      exact mul_comm (y.1 0) (x.1 0)
    have y0 : y.1 0 = 0 := Independent.head (x := x) (s := y :: s) proper.1
      (cross ▸ Submodule.smul_mem _ _ (Submodule.subset_span List.mem_cons_self))
    exact LinearIndependent.ne_zero (⟨1, by simp⟩ : Fin (x :: y :: s).length) proper.1
      (funext fun i => by rw [Subsingleton.elim i 0]; exact y0)
  | [(v, n)], _ =>
    have row (z : ℤ) : point1 z ∈ gaps.cells ↔ ∃ a : ℕ, a < n ∧ z = d 0 + a * v 0 := by
      rw [← mem]
      simp only [mem_cons, mem_nil, sub_eq_iff_eq_add]
      refine exists_congr fun a => and_congr_right fun _ => ⟨fun e => congrFun e 0, fun e => ?_⟩
      exact funext fun i => by rw [Subsingleton.elim i 0]; exact e
    obtain ⟨a, ha, e0⟩ := (row 0).1 (by decide)
    obtain ⟨b, hb, e2⟩ := (row 2).1 (by decide)
    obtain ⟨c, hc, e3⟩ := (row 3).1 (by decide)
    -- the step divides 2 and 3, so it is 1 or -1, and the cell 1 lies between the cells 0 and 2
    have one : ((c : ℤ) - b) * v 0 = 1 := by rw [sub_mul]; linarith
    obtain ⟨h1, hv⟩ | ⟨h1, hv⟩ := Int.mul_eq_one_iff_eq_one_or_neg_one.1 one
    · rw [hv] at e0 e2
      exact absurd ((row 1).2 ⟨a + 1, by omega, by rw [hv]; push_cast; omega⟩) (by decide)
    · rw [hv] at e0 e2
      exact absurd ((row 1).2 ⟨b + 1, by omega, by rw [hv]; push_cast; omega⟩) (by decide)

/-- `X[i]` over 4, in a loop of 3 that it does not read, and in two loops of 3 and 2. -/
def thrice : Place 2 1 := ⟨![3, 4], point1 0, ![0, point1 1]⟩
def sixTimes : Place 3 1 := ⟨![4, 3, 2], point1 0, ![point1 1, 0, 0]⟩

-- They read the same cells, and not equally often.
example : thrice.once.Proper ∧ sixTimes.once.Proper ∧ thrice.times = 3 ∧ sixTimes.times = 6 := by decide
example : thrice.once.cells = sixTimes.once.cells ∧ thrice.reads ≠ sixTimes.reads := by
  have pos : (∀ i, 0 < thrice.range i) ∧ ∀ i, 0 < sixTimes.range i := by decide
  have := same_reads_times _ _ _ thrice sixTimes pos.1 pos.2 (by decide) (by decide)
  exact ⟨by decide, fun h => absurd (this.1 h).2 (by decide)⟩

-- A place with an empty loop has no cell, and its box still has its corner. So it is not proper.
def emptyPlace : Place 1 1 := ⟨![0], point1 0, ![point1 1]⟩
example : emptyPlace.cells = ∅ ∧ emptyPlace.box.points = [point1 0] ∧ ¬ emptyPlace.Proper := by decide

/-! Two places that are one. A side is written `(edge, extent)`. -/

/-- The rows `0..4` and `4..8` of 3 columns are the rows `0..8`. -/
example : (Box.mk (point 0 0) [(point 1 0, 8), (point 0 1, 3)]).MadeOf
    [⟨point 0 0, [(point 1 0, 4), (point 0 1, 3)]⟩, ⟨point 4 0, [(point 1 0, 4), (point 0 1, 3)]⟩] := by
  have := (box_end_to_end 2 (point 0 0) (point 1 0) 4 4 [(point 0 1, 3)] (by decide)).2
  rwa [show point 0 0 + ((4 : ℕ) : ℤ) • point 1 0 = point 4 0 by decide] at this

/-- The rows `0..4` at `(j, j)` and at `(j, j + 1)`: which place is the new side `(0, 1)`. -/
example : (Box.mk (point 0 0) [(point 0 1, 2), (point 1 1, 4)]).MadeOf
    [⟨point 0 0, [(point 1 1, 4)]⟩, ⟨point 0 1, [(point 1 1, 4)]⟩] := by
  have := (box_new_side 2 (point 0 0) (point 0 1) [(point 1 1, 4)] (by decide)).2 (by decide)
  rwa [show point 0 1 - point 0 0 = point 0 1 by decide] at this

/-- `0, 2, 4` and `1, 3, 5` are `0..6`. -/
example : (Box.mk (point1 0) [(point1 1, 6)]).MadeOf
    [⟨point1 0, [(point1 2, 3)]⟩, ⟨point1 1, [(point1 2, 3)]⟩] := by
  have := (box_interleaved 1 (point1 0) (point1 1) 3 [] (by decide)).2
  rwa [show (2 : ℤ) • point1 1 = point1 2 by decide, show point1 0 + point1 1 = point1 1 by decide] at this

/-- A loop of 3 written out as three stores of a row of 4. -/
example : (Box.mk (point 0 0) [(point 1 0, 3), (point 0 1, 4)]).MadeOf
    ((List.range 3).map fun p : ℕ => ⟨point 0 0 + (p : ℤ) • point 1 0, [(point 0 1, 4)]⟩) :=
  box_row_new 2 (point 0 0) (point 1 0) 3 [(point 0 1, 4)] (by decide)

-- Two squares of 2 by 2, the second 2 rows down and 1 column across: they share no point, and are no box together.
example : ¬ ∃ w : Box 2, w.Proper ∧ w.MadeOf
    [⟨point 0 0, [(point 1 0, 2), (point 0 1, 2)]⟩, ⟨point 2 1, [(point 1 0, 2), (point 0 1, 2)]⟩] := by
  rw [box_only 2 _ _ _ (by decide)]
  decide

-- `0..4` and `2..6` are `0..6`, by none of the three ways: they share the points 2 and 3.
example : (∃ w : Box 1, w.Proper ∧ ∀ p, p ∈ w.points ↔
      p ∈ (Box.mk (point1 0) [(point1 1, 4)]).points ∨ p ∈ (Box.mk (point1 2) [(point1 1, 4)]).points) ∧
    ¬ ∃ w : Box 1, w.Proper ∧ w.MadeOf [⟨point1 0, [(point1 1, 4)]⟩, ⟨point1 2, [(point1 1, 4)]⟩] := by
  refine ⟨(box_only_union 1 _ _ _ (by decide)).2
    (.inr (.inr ⟨_, List.mem_cons_self, .inl ⟨2, by decide, by decide⟩⟩)), ?_⟩
  rw [box_only 1 _ _ _ (by decide)]
  decide

/-! A reader and its writer. -/

/-- The writer stores `S[t + 1, i]` over 3 by 4. -/
def nextRow : Place 2 2 := ⟨![3, 4], point 1 0, ![point 1 0, point 0 1]⟩
/-- A reader of `S[t, i]`, and one of `S[t + 2, i]`. -/
def thisRow : Place 2 2 := { nextRow with corner := point 0 0 }
def rowAfter : Place 2 2 := { nextRow with corner := point 2 0 }
/-- Each loop of the writer is that loop of the reader. -/
def sameLoops : Fin 2 → Fin 2 → ℤ := ![![1, 0], ![0, 1]]

-- A reader of `S[t + 1, i]` loads what the same trip stores, so both loops may be shared.
example : nextRow.Proper ∧ nextRow.Tied nextRow sameLoops ![0, 0] := by decide
example : LegalToShare (Place.dependences nextRow nextRow) 2 :=
  share_back _ _ _ _ _ sameLoops ![0, 0] (by decide) (by decide) 2 le_rfl le_rfl
    (Fin.forall_fin_two.2 ⟨⟨0, le_rfl, by decide⟩, ⟨0, le_rfl, by decide⟩⟩)

-- A reader of `S[t, i]` loads what one trip back stores, and both loops may be shared. At `t = 0` it loads a row that
-- this writer does not store. So it is not tied to it, and the equations still say what every dependence is.
example : nextRow.Solves thisRow sameLoops ![-1, 0] ∧ ¬ nextRow.Tied thisRow sameLoops ![-1, 0] := by decide
example : LegalToShare (Place.dependences nextRow thisRow) 2 :=
  share_back _ _ _ _ _ sameLoops ![-1, 0] (by decide) (by decide) 2 le_rfl le_rfl
    (Fin.forall_fin_two.2 ⟨⟨1, by decide, by decide⟩, ⟨0, le_rfl, by decide⟩⟩)

-- A reader of `S[t + 2, i]` loads what one trip ahead stores, so no loop may be shared.
example : ¬ LegalToShare (Place.dependences nextRow rowAfter) 1 :=
  share_ahead 1 1 2 nextRow rowAfter sameLoops ![1, 0] (by decide) (by decide) ⟨![0, 0], by decide⟩
    ⟨1, by decide, by decide⟩

/-- The writer stores `S[i]` over 4, and the reader loads `S[3 - i]`. -/
def forth : Place 1 1 := ⟨![4], point1 0, ![point1 1]⟩
def back : Place 1 1 := ⟨![4], point1 3, ![point1 (-1)]⟩

-- It is tied by `M = -1` and `c = 3`. The writer's trip 3 stores what the reader's trip 0 loads, so the loop is not
-- shared.
example : forth.Proper ∧ forth.Tied back ![![-1]] ![3] := by decide
example : ¬ LegalToShare (Place.dependences forth back) 1 := fun legal =>
  absurd (legal ([3], [0]) ((tie_dependences _ _ _ forth back ![![-1]] ![3] (by decide) (by decide) _).2
    ⟨![0], by decide, by decide, by decide⟩)) (by decide)

-- The check reads the columns and the two ends alone, so the sizes cost nothing: 4 million trips here.
example : (Place.mk ![1000, 4096] (point 1 0) ![point 1 0, point 0 1]).Tied
    (Place.mk ![4096, 999] (point 1 4095) ![point 0 (-1), point 1 0]) ![![0, 1], ![-1, 0]] ![0, 4095] :=
  (tie_check _ _ _ _ _ _ _ (by decide)).2 (by decide)

end Places

/-! ### Places with a threshold in a coordinate -/

section Bends

/-- One loop of `n` trips over one dimension, and the index in it is the expression `e` of the loop. -/
def bent1 (n : ℕ) (e : Formula) : Bent 1 1 := ⟨![n], point1 0, partsOf fun _ _ => e⟩

/-- The one coordinate cut into pieces of these lengths, and one of its pieces. -/
def cut1 (lengths : List ℕ) : Fin 1 → List ℕ := fun _ => lengths
def at1 (t l : ℕ) : Fin 1 → ℕ × ℕ := fun _ => (t, l)

/-- `a < 4 ? a : 0` over `0..8`. -/
def head : Bent 1 1 := bent1 8 (.choose (.le x 3) x 0)

-- Two pieces: `0..4` reads `X[a]`, and `4..8` reads the one cell `X[0]` four times.
example : head.coarsest = cut1 [4, 4] := by decide
example : (head.piece (at1 0 4)).range = ![4] ∧ (head.piece (at1 0 4)).corner = point1 0 ∧
    (head.piece (at1 0 4)).column = ![point1 1] := by decide
example : (head.piece (at1 4 4)).range = ![4] ∧ (head.piece (at1 4 4)).corner = point1 0 ∧
    (head.piece (at1 4 4)).column = ![0] := by decide
#guard head.reads = (head.piece (at1 0 4)).reads + (head.piece (at1 4 4)).reads

-- `max(a - 3, 0)` is flat on `0..4` and `min(a, 5)` is `a` on `0..6`. The number at the turn is on both lines, and the
-- piece on the left takes it.
example : (bent1 8 (.max (x - 3) 0)).coarsest = cut1 [4, 4] := by decide
example : (bent1 8 (.min x 5)).coarsest = cut1 [6, 2] := by decide

/-- `X[i, max(a - 3, 0)]` for `i` in `0..3` and `a` in `0..8`, and `X[2 * i + max(a - 3, 0)]` over the same loops. -/
def beside : Bent 2 2 := ⟨![3, 8], point 0 0, partsOf ![![x, 0], ![0, .max (x - 3) 0]]⟩
def added : Bent 2 1 := ⟨![3, 8], point1 0, partsOf ![![(2 : ℤ) * x], ![.max (x - 3) 0]]⟩

-- The plain loop has one piece, so the pieces are the two of `a`. The second is `X[i, 1 + a]` over 3 by 4.
example : beside.coarsest = ![[3], [4, 4]] ∧ added.coarsest = ![[3], [4, 4]] := by decide
example : (piecesOf beside.coarsest).card = 2 := by
  rw [pieces_number _ _ _ _ (coarsest_cut beside)]
  decide
example : (beside.piece ![(0, 3), (4, 4)]).range = ![3, 4] ∧ (beside.piece ![(0, 3), (4, 4)]).corner = point 0 1 ∧
    (beside.piece ![(0, 3), (4, 4)]).column = ![point 1 0, point 0 1] := by decide

-- Where two coordinates bend, the pieces are the pairs: `X[min(i, 2), max(a - 3, 0)]` has four.
example : (piecesOf (Bent.coarsest ⟨![6, 8], point 0 0, partsOf ![![.min x 2, 0], ![0, .max (x - 3) 0]]⟩)).card = 4 := by
  rw [pieces_number _ _ _ _ (coarsest_cut _)]
  decide

/-- The points `0, 5, 1, 7`, and 0 after them. -/
def zigzag (t : ℕ) : Point 1 := point1 ([0, 5, 1, 7].getD t 0)

-- Two numbers are always a line, so the cut is `0, 5` and `1, 7`. The first three have two cuts into two lines, and the
-- one that takes the longest piece from the left is `0, 5` and `1`.
example : coarsest zigzag 4 = [2, 2] ∧ coarsest zigzag 3 = [2, 1] ∧ InLines zigzag 3 [1, 2] := by decide

/-- `a < 4 ? a : a - 4` over `0..8`: the cells `0..4` twice. -/
def twice : Bent 1 1 := bent1 8 (.choose (.le x 3) x (x - 4))

-- Neither piece repeats, and the two read a common cell: `u = v` solves the one equation. So the whole repeats.
example : ¬ WorkRepeats (tripsOf (twice.piece (at1 0 4)).range) (entries (twice.piece (at1 0 4)).cell) ∧
    ¬ WorkRepeats (tripsOf (twice.piece (at1 4 4)).range) (entries (twice.piece (at1 4 4)).cell) := by decide
example : WorkRepeats (tripsOf twice.range) (entries twice.cell) := by
  refine (bent_repeats _ _ twice (cut1 [4, 4]) (by decide)).2
    (.inr ⟨at1 0 4, by decide, at1 4 4, by decide, by decide, ?_⟩)
  exact (pieces_meet_alone _ _ _ _ 0 (by decide) (by decide) fun _ => .inl fun i hi => absurd (Subsingleton.elim i 0) hi).2
    (by decide)

/-- `X[10 * k + (a < 4 ? a : a + 6)]` for `k` in `0..2` and `a` in `0..8`. -/
def carried : Bent 2 1 := ⟨![2, 8], point1 0, partsOf ![![(10 : ℤ) * x], ![.choose (.le x 3) x (x + 6)]]⟩

-- The other loop counts where it moves the same entry. With `k` the same the two pieces read no common cell, `u` being
-- below 4 and `10 + v` not. One step of `k` moves the first onto the second.
example : (¬ ∃ u < (4 : ℕ), ∃ v < (4 : ℕ), (carried.piece ![(0, 2), (0, 4)]).corner + (u : ℤ) • point1 1 =
      (carried.piece ![(0, 2), (4, 4)]).corner + (v : ℤ) • point1 1) ∧
    ¬ Disjoint (carried.piece ![(0, 2), (0, 4)]).cells (carried.piece ![(0, 2), (4, 4)]).cells :=
  ⟨by decide, (pieces_meet _ _ _ _ 1 (by decide)).2
    ⟨0, by decide, 0, by decide, ![1, 0], by decide, by decide, by decide⟩⟩

/-! A clamp in a load, and the loop of its writer. -/

/-- The writer stores `S[i]` over `0..8`. -/
def stores : Place 1 1 := ⟨![8], point1 0, ![point1 1]⟩
/-- The reader loads `S[max(t - 3, 2)]` over `0..8`. -/
def clampedLoad : Bent 1 1 := bent1 8 (.max (x - 3) 2)
/-- The same load read as the sum inside the clamp: `S[t - 3]`. -/
def innerSum : Place 1 1 := ⟨![8], point1 (-3), ![point1 1]⟩

/-- **Read as the sum inside it, the clamp looks safe:** the writer is three trips back, and sharing the loop is legal. -/
theorem inner_sum_legal : stores.Solves innerSum ![![1]] ![-3] ∧ LegalToShare (Place.dependences stores innerSum) 1 :=
  ⟨by decide, share_back _ _ _ stores innerSum ![![1]] ![-3] (by decide) (by decide) 1 le_rfl le_rfl
    (Fin.forall_fin_one.2 ⟨3, by decide, by decide⟩)⟩

/-- **It is not.** Cut where the clamp turns, the first five trips all load `S[2]`, which the writer stores at trip 2. So
trip 0 loads what is stored two trips ahead, and sharing the loop is not legal. -/
theorem clamp_not_legal : clampedLoad.Cut (cut1 [5, 3]) ∧ stores.Solves (clampedLoad.piece (at1 0 5)) ![![0]] ![2] ∧
    ¬ LegalToShare (Bent.dependences stores clampedLoad) 1 :=
  ⟨by decide, by decide, bent_share_ahead 0 0 1 stores clampedLoad (cut1 [5, 3]) (by decide) (by decide) (at1 0 5)
    (by decide) ![![0]] ![2] (by decide) ![0] (by decide) (by decide) (by decide)⟩

-- At `t = 5` both sides of the clamp are 2, so the longest first piece is `0..6`. Any cut into lines will do.
example : clampedLoad.coarsest = cut1 [6, 2] := by decide

/-- The reader loads `S[min(t, 5)]` over `0..8`. -/
def lastLoad : Bent 1 1 := bent1 8 (.min x 5)

-- It is tied to the writer piece by piece: at the same trip on `0..6`, and at trip 5 on `6..8`. So every cell it loads is
-- stored, and since the writer is never ahead, sharing the loop is legal.
example : stores.Tied (lastLoad.piece (at1 0 6)) ![![1]] ![0] ∧ stores.Tied (lastLoad.piece (at1 6 2)) ![![0]] ![5] := by
  decide
theorem last_pieces {p} (hp : p ∈ piecesOf (cut1 [6, 2])) : p = at1 0 6 ∨ p = at1 6 2 := by
  have : p 0 = (0, 6) ∨ p 0 = (6, 2) := by simpa [cut1, piecesFrom] using mem_pieces.1 hp 0
  exact this.imp (fun h => funext (Fin.forall_fin_one.2 h)) fun h => funext (Fin.forall_fin_one.2 h)
example : ∀ y ∈ lastLoad.trips, lastLoad.cell y ∈ stores.cells := by
  refine (bent_tie _ _ _ stores lastLoad (cut1 [6, 2]) (by decide) (by decide)).2 fun p hp => ?_
  obtain rfl | rfl := last_pieces hp
  exacts [⟨![![1]], ![0], by decide⟩, ⟨![![0]], ![5], by decide⟩]

-- On the second piece the tie is written in the reader's own coordinate. For the piece `5..8` of `max(t - 3, 2)` it is
-- `t - 3`, and counted from the start of the piece it is `u + 2`.
example : stores.Tied (clampedLoad.piece (at1 5 3)) ![![1]] ![2] ∧ ownStart ![![1]] ![2] (at1 5 3) = ![-3] := by decide

/-! How many pieces an expression has. -/

-- Two comparisons side by side give three pieces. One inside a side of another can give more: `max(min(x, 20 - x), 5)`
-- has two comparisons and four pieces.
example : (coarsest (partsOf (fun (_ : Fin 1) (_ : Fin 1) => .min x 3 + .max (x - 9) 0) 0) 20).length = 3 := by decide
example : (Formula.max (.min x (20 - x)) 5).comparisons = 2 ∧ (Formula.max (.min x (20 - x)) 5).plain = false ∧
    coarsest (partsOf (fun (_ : Fin 1) (_ : Fin 1) => .max (.min x (20 - x)) 5) 0) 20 = [6, 5, 5, 4] := by decide

end Bends

/-! ### Sibling loops of one index map

A box of trips is written by its first trip and the one past its last, in each coordinate. -/

section Siblings

/-- `O[i]`, whatever the range of the loop: the parts say where it runs. Then `O[i, j]`. -/
def lineMap : Place 1 1 := ⟨![4], point1 0, ![point1 1]⟩
def planeMap : Place 2 2 := ⟨![4, 4], point 0 0, ![point 1 0, point 0 1]⟩

/-- A proper place whose loops all take two trips or more has independent columns. -/
theorem all_independent {n m : ℕ} {P : Place n m} (proper : P.Proper) (long : ∀ i, 2 ≤ P.range i) :
    LinearIndependent ℤ P.column :=
  ((place_proper _ _ P).1 proper).2.comp (fun i => ⟨i, long i⟩) fun _ _ h => congrArg Subtype.val h

theorem lineMap_independent : LinearIndependent ℤ lineMap.column := all_independent (by decide) (by decide)
theorem planeMap_independent : LinearIndependent ℤ planeMap.column := all_independent (by decide) (by decide)

/-- The rows `0..4` and `4..8`. -/
def twoRows : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![4], tripBox ![4] ![8]]

-- They are one loop of 8 from the cell 0.
example : FillCover twoRows ∧ cover twoRows = tripBox ![0] ![8] := by decide
example : (lineMap.over twoRows).range = ![8] ∧ (lineMap.over twoRows).corner = point1 0 := by decide
example : (together twoRows).image lineMap.cell = (lineMap.over twoRows).cells :=
  (cover_one_loop _ _ lineMap twoRows lineMap_independent (by decide)).2 (by decide)

/-- `O[i + 4]` over `0..4`. -/
def lineFrom4 : Place 1 1 := { lineMap with corner := point1 4 }

-- Beside `O[i]` over `0..4` it is the trips `4..8` of that map, and 4 is the only shift. Then the two are one loop.
example : lineFrom4.cells = (tripBox ![4] ![8]).image lineMap.cell := by
  rw [(one_map_part _ _ lineMap lineFrom4 ![4] rfl (by decide)).2]
  exact congrArg (Finset.image _) (by decide)
example (k : Fin 1 → ℤ) (h : ∀ x, lineFrom4.cell x = lineMap.cell (x + k)) : k = ![4] :=
  one_map_shift _ _ lineMap lineFrom4 lineMap_independent 0 0 k ![4] rfl (h 0) (by decide)
example : lineMap.cells ∪ lineFrom4.cells = (lineMap.over twoRows).cells := by decide

-- Three parts asked together, in two orders.
def thirdsOf8 : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![2], tripBox ![2] ![5], tripBox ![5] ![8]]
example : FillCover thirdsOf8 ∧ cover thirdsOf8 = tripBox ![0] ![8] := by decide
example : FillCover [tripBox ![5] ![8], tripBox ![0] ![2], tripBox ![2] ![(5 : ℤ)]] :=
  (cover_order _ thirdsOf8 _ (by decide)).2.1 (by decide)

/-- Five boxes laid as a pinwheel: 1 by 2, 2 by 1, 1 by 2, 2 by 1, and the trip in the middle. -/
def pinwheel : List (Finset (Fin 2 → ℤ)) :=
  [tripBox ![0, 0] ![1, 2], tripBox ![0, 2] ![2, 3], tripBox ![2, 1] ![3, 3], tripBox ![1, 0] ![3, 1],
    tripBox ![1, 1] ![2, 2]]

-- Together they are 3 by 3, and no two of them are a box. So joining two at a time does not find it.
example : FillCover pinwheel ∧ cover pinwheel = tripBox ![0, 0] ![3, 3] := by decide
example : pinwheel.Pairwise fun S T => ¬ FillCover [S, T] := by decide

/-- `j in 0..i + 1` and `j in i + 1..4`, both under `i in 0..4`. -/
def triangles : List (Finset (Fin 2 → ℤ)) :=
  [withInner (tripBox ![0] ![4]) (fun _ => 0) fun x => x 0 + 1,
    withInner (tripBox ![0] ![4]) (fun x => x 0 + 1) fun _ => 4]

-- They have 10 and 6 trips, and are together the 4 by 4 box.
example : triangles.map Finset.card = [10, 6] ∧ FillCover triangles ∧
    cover triangles = tripBox ![0, 0] ![4, 4] := by decide
example : (planeMap.over triangles).range = ![4, 4] ∧
    (together triangles).image planeMap.cell = (planeMap.over triangles).cells :=
  ⟨by decide, (cover_one_loop _ _ planeMap triangles planeMap_independent (by decide)).2 (by decide)⟩

-- That no two parts share a trip has to be asked beside the count. `{0, 1}`, `{1, 2}` and `{4}` have 5 trips, as `0..5`
-- has. They are not `0..5`, since they share the trip 1 and miss the trip 3.
def shared : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![2], tripBox ![1] ![3], tripBox ![4] ![5]]
example : cover shared = tripBox ![0] ![5] ∧ countOf shared = (cover shared).card ∧ ¬ FillCover shared ∧
    together shared ≠ cover shared := by decide

-- The rows `0..4` and `5..9` share no trip, and have 8 trips for a cover of 9.
def apart : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![4], tripBox ![5] ![9]]
example : apart.Pairwise Disjoint ∧ countOf apart = 8 ∧ (cover apart).card = 9 ∧ ¬ FillCover apart := by decide

-- A part beside itself, joined into one group, is that part. So the groups fill their cover and the parts do not.
example : FillCover ([[tripBox ![0] ![2], tripBox ![0] ![(2 : ℤ)]]].map together) ∧
    ¬ FillCover [tripBox ![0] ![2], tripBox ![0] ![(2 : ℤ)]] := by decide

-- Boxes are judged by their ends alone, so the sizes cost nothing: 8 million trips here.
example : FillCover [tripBox ![0, 0] ![1000, 4096], tripBox ![1000, 0] ![1999, (4096 : ℤ)]] := by
  have ends := (trip_ends 2).1
  have some {lo hi : Fin 2 → ℤ} (h : ∀ i, lo i < hi i) : (tripBox lo hi).Nonempty :=
    ⟨lo, mem_tripBox.2 fun i => ⟨le_rfl, h i⟩⟩
  have h := some (lo := ![0, 0]) (hi := ![1000, 4096]) (by decide)
  have h' := some (lo := ![1000, 0]) (hi := ![1999, 4096]) (by decide)
  have low := funext fun i => ((trip_ends 2).2 _ _ h h' i).1
  have high := funext fun i => ((trip_ends 2).2 _ _ h h' i).2
  rw [(ends _ _ h).1, (ends _ _ h').1] at low
  rw [(ends _ _ h).2, (ends _ _ h').2] at high
  refine ⟨List.pairwise_pair.2 (not_not.1 (mt (trip_boxes_meet _ _ _ _ _).1 (by decide))), ?_⟩
  rw [cover, together_cons, together_cons, together_nil, Finset.union_empty, low, high, countOf_cons, countOf_cons,
    countOf_nil, trip_box_count, trip_box_count, trip_box_count]
  decide

/-! Where the rule stops: a nest in another direction than the loops. -/

/-- The trips `(a, 0)` and `(a + 1, 1)`, for `a` in `0..4`. -/
def slanted : List (Finset (Fin 2 → ℤ)) := [tripBox ![0, 0] ![4, 1], tripBox ![1, 1] ![5, 2]]

-- They share no trip, and have 8 trips for a cover of 5 by 2. So the rule says no, and they are no box of trips.
example : slanted.Pairwise Disjoint ∧ countOf slanted = 8 ∧ cover slanted = tripBox ![0, 0] ![5, 2] ∧
    (cover slanted).card = 10 := by decide
example : ¬ ∃ lo hi, together slanted = tripBox lo hi := by
  rw [cover_judges _ _ (by decide)]
  decide

/-- Yet their cells are one proper box, with the sides `(1, 1)` by 2 and `(1, 0)` by 4: each row starts one further
on. -/
def slantedBox : Box 2 := ⟨point 0 0, [(point 1 1, 2), (point 1 0, 4)]⟩

example : slantedBox.Proper ∧
    slantedBox.MadeOf [⟨point 0 0, [(point 1 0, 4)]⟩, ⟨point 1 1, [(point 1 0, 4)]⟩] := by
  have := box_new_side 2 (point 0 0) (point 1 1) [(point 1 0, 4)] (by decide)
  rw [show point 1 1 - point 0 0 = point 1 1 by decide] at this
  exact ⟨by decide, this.2 (by decide)⟩
example : slanted.map (Finset.image planeMap.cell) =
    [(Box.mk (point 0 0) [(point 1 0, 4)]).cells, (Box.mk (point 1 1) [(point 1 0, 4)]).cells] := by decide

end Siblings

/-! ### The box that a set of cells must be

A box is written `⟨corner, [(edge, extent), …]⟩`. Lean's own kernel runs the rule here. -/

section Directions

/-- The slanted rows: `(a, 0)` and `(a + 1, 1)`, for `a` in `0..4`. -/
def slantedRows : List (Box 2) := [⟨point 0 0, [(point 1 0, 4)]⟩, ⟨point 1 1, [(point 1 0, 4)]⟩]

-- They are one nest, with the row and the step from row to row as its directions. The rule finds it, and it is the box.
#guard (nestOfParts slantedRows).box = ⟨point 0 0, [(point 1 0, 4), (point 1 1, 2)]⟩
example : ∃ w : Box 2, w.Proper ∧ w.MadeOf slantedRows :=
  (one_nest 2 slantedRows (by decide) (by decide)).2 (by decide +kernel)

-- The first row written in two parts, so the three corners are no box: the same nest.
def unequalRows : List (Box 2) :=
  [⟨point 0 0, [(point 1 0, 2)]⟩, ⟨point 2 0, [(point 1 0, 2)]⟩, ⟨point 1 1, [(point 1 0, 4)]⟩]
#guard (nestOfParts unequalRows).box = (nestOfParts slantedRows).box
example : AreOneNest unequalRows := by decide +kernel

-- Both rows in two parts. A step between two corners is then twice the direction of the row: the same nest.
def fourRows : List (Box 2) := [point 0 0, point 2 0, point 1 1, point 3 1].map fun c => ⟨c, [(point 1 0, 2)]⟩
#guard (nestOfParts fourRows).box = (nestOfParts slantedRows).box
example : AreOneNest fourRows := by decide +kernel

/-- The five boxes of the pinwheel. -/
def pinwheelBoxes : List (Box 2) :=
  [⟨point 0 0, [(point 0 1, 2)]⟩, ⟨point 0 2, [(point 1 0, 2)]⟩, ⟨point 2 1, [(point 0 1, 2)]⟩,
    ⟨point 1 0, [(point 1 0, 2)]⟩, ⟨point 1 1, []⟩]
#guard (nestOfParts pinwheelBoxes).box = ⟨point 0 0, [(point 0 1, 3), (point 1 0, 3)]⟩
example : AreOneNest pinwheelBoxes := by decide +kernel

-- `0, 2, 4` beside `1, 3, 5`: the direction is half the edge of either.
def evenOdd : List (Box 1) := [⟨point1 0, [(point1 2, 3)]⟩, ⟨point1 1, [(point1 2, 3)]⟩]
#guard (nestOfParts evenOdd).box = ⟨point1 0, [(point1 1, 6)]⟩
example : AreOneNest evenOdd := by decide +kernel

-- The two diagonals of the unit square. Its edges are edges of neither.
def diagonals : List (Box 2) := [⟨point 0 0, [(point 1 1, 2)]⟩, ⟨point 1 0, [(point (-1) 1, 2)]⟩]
#guard (nestOfParts diagonals).box = ⟨point 0 0, [(point 0 1, 2), (point 1 0, 2)]⟩
example : ∃ w : Box 2, w.Proper ∧ w.MadeOf diagonals :=
  (one_nest 2 diagonals (by decide) (by decide)).2 (by decide +kernel)

-- No cell is listed, so the sizes cost nothing: a thousand million cells in each part, every second row in each.
example : AreOneNest [⟨point 0 0, [(point 1 0, 1000000), (point 2 2, 1000)]⟩,
    ⟨point 1 1, [(point 1 0, 1000000), (point 2 2, 1000)]⟩] := by decide +kernel

/-! What it refuses. -/

-- The bend: three cells, and the nest of its directions has four.
def bendCells : List (Box 2) := [⟨point 0 0, []⟩, ⟨point 1 0, []⟩, ⟨point 0 1, []⟩]
#guard (nestOfParts bendCells).box = ⟨point 0 0, [(point 0 1, 2), (point 1 0, 2)]⟩
example : ¬ ∃ w : Box 2, w.Proper ∧ w.MadeOf bendCells := by
  rw [one_nest 2 bendCells (by decide) (by decide)]
  decide +kernel

/-- A checkerboard: the cells `(2 * a, 2 * b)` and `(2 * a + 1, 2 * b + 1)`, for `a` and `b` in `0..2`. -/
def checkerboard : List (Box 2) :=
  [point 0 0, point 1 1].map fun c => ⟨c, [(point 2 0, 2), (point 0 2, 2)]⟩

-- Its directions are `(0, 2)` and `(1, 1)`, and `(2, 0)` takes the first of them -1 times.
#guard (List.ofFn (nestOfParts checkerboard).column) = [point 0 2, point 1 1]
#guard ¬ (nestOfParts checkerboard).Reaches (point 2 0)
example : ¬ ∃ w : Box 2, w.Proper ∧ w.MadeOf checkerboard := by
  rw [one_nest 2 checkerboard (by decide) (by decide)]
  decide +kernel

-- The rows `0..4` and `5..9`: 8 cells, and the nest is `0..9`.
def gapRows : List (Box 1) := [⟨point1 0, [(point1 1, 4)]⟩, ⟨point1 5, [(point1 1, 4)]⟩]
#guard (nestOfParts gapRows).box = ⟨point1 0, [(point1 1, 9)]⟩
example : ¬ ∃ w : Box 1, w.Proper ∧ w.MadeOf gapRows := by
  rw [one_nest 1 gapRows (by decide) (by decide)]
  decide +kernel

-- The count alone is not enough. The cells 0, 2 and 5 give the nest `0, 2, 4`: as many, and it does not reach 5.
def missed : List (Box 1) := [⟨point1 0, [(point1 2, 2)]⟩, ⟨point1 5, []⟩]
#guard (nestOfParts missed).box = ⟨point1 0, [(point1 2, 3)]⟩
example : (missed.map Box.count).sum = ∏ i, (nestOfParts missed).range i ∧ ¬ (nestOfParts missed).Reaches (point1 5) ∧
    ¬ AreOneNest missed := by decide +kernel

end Directions

/-! ### Sibling loops whose ranges read the loop around them

Every answer here is computed from the numbers that a part is written with. -/

section StairsParts

/-- `j in 0..i + 1` under `i in 0..n`, and `j in i + 1..n` beside it. -/
def lower (n : ℤ) : Stairs := ⟨0, n, ⟨0, 0⟩, ⟨1, 1⟩⟩
def upper (n : ℤ) : Stairs := ⟨0, n, ⟨1, 1⟩, ⟨0, n⟩⟩

-- They are the two triangles from before. They have 10 and 6 trips and are the 4 by 4 box, by the two rules.
example : [lower 4, upper 4].map Stairs.trips = triangles := by decide
example : (lower 4).count = 10 ∧ (upper 4).count = 6 ∧ Stairs.around [lower 4, upper 4] = ⟨0, 4, ⟨0, 0⟩, ⟨0, 4⟩⟩ := by
  decide +kernel
example : FillCover ([lower 4, upper 4].map Stairs.trips) := (stairs_box _).2 (by decide +kernel)
example : FillCover ([lower 4, upper 4].map Stairs.trips) := (stairs_fill_box _).2 (by decide +kernel)

-- The last row of the upper one is empty, so its rows are `0..3` and its ends are read there.
example : (upper 4).rows = (0, 3) ∧ lowest (upper 4).trips = ![0, 1] ∧ past (upper 4).trips = ![3, 4] := by
  obtain ⟨lo, hi⟩ := stairs_ends (upper 4) (by decide)
  exact ⟨by decide, lo.trans (by decide), hi.trans (by decide)⟩

-- No trip and no row is listed, so the sizes cost nothing: a million million trips.
example : FillCover ([lower 1000000, upper 1000000].map Stairs.trips) := (stairs_box _).2 (by decide +kernel)

/-- The lower triangle in two parts along the outer loop. -/
def lowerParts : List Stairs := [⟨0, 2, ⟨0, 0⟩, ⟨1, 1⟩⟩, ⟨2, 4, ⟨0, 0⟩, ⟨1, 1⟩⟩]

-- They are the triangle, and not the box around them.
example : Stairs.Fill lowerParts ∧ Stairs.around lowerParts = lower 4 ∧ ¬ FillCover (lowerParts.map Stairs.trips) :=
  ⟨by decide +kernel, by decide +kernel, by rw [stairs_box]; decide +kernel⟩
example : (lower 4).trips = together (lowerParts.map Stairs.trips) :=
  ((stairs_fill lowerParts).1 (by decide +kernel)).2.elim fun W h =>
    (congrArg Stairs.trips (by decide +kernel)).trans (stairs_around lowerParts W h)

/-- Below a band, the band `j in i..i + 2`, and above it, under `i in 0..3`: a box of 3 by 4. -/
def banded : List Stairs := [⟨0, 3, ⟨0, 0⟩, ⟨1, 0⟩⟩, ⟨0, 3, ⟨1, 0⟩, ⟨1, 2⟩⟩, ⟨0, 3, ⟨1, 2⟩, ⟨0, 4⟩⟩]
example : banded.map Stairs.count = [3, 6, 3] ∧ FillCover (banded.map Stairs.trips) :=
  ⟨by decide +kernel, (stairs_box _).2 (by decide +kernel)⟩

-- The band and what is below it are one part with stairs. Two triangles and a box beside them are a box of 4 by 8.
example : Stairs.Fill (banded.take 2) ∧ Stairs.around (banded.take 2) = ⟨0, 3, ⟨0, 0⟩, ⟨1, 2⟩⟩ := by decide +kernel
example : FillCover ([lower 4, upper 4, ⟨0, 4, ⟨0, 4⟩, ⟨0, 8⟩⟩].map Stairs.trips) := (stairs_box _).2 (by decide +kernel)

-- A multiple of 2: `j in 0..2 * i + 1` beside `j in 2 * i + 1..7`, under `i in 0..4`.
example : FillCover ([⟨0, 4, ⟨0, 0⟩, ⟨2, 1⟩⟩, ⟨0, 4, ⟨2, 1⟩, ⟨0, 7⟩⟩].map Stairs.trips) :=
  (stairs_box _).2 (by decide +kernel)

/-- `j in i..4 - i` under `i in 0..5`. The start and the stop cross at `i = 2`. -/
def crossed : Stairs := ⟨0, 5, ⟨1, 0⟩, ⟨-1, 4⟩⟩

-- It has the rows 0 and 1, with 4 and 2 trips. The lengths as written add up to 4 + 2 + 0 - 2 - 4, which is 0.
example : crossed.rows = (0, 2) ∧ crossed.count = 6 ∧ crossed.trips.card = 6 ∧
    crossed.length.times * ((0 + 5 - 1) * (5 - 0) / 2) + crossed.length.plus * (5 - 0) = 0 := by decide +kernel

/-! What it refuses. -/

-- `j in 0..i + 1` and `j in i..4` share the diagonal. The one part is the box, and they have 4 trips too many.
def overlapped : List Stairs := [lower 4, ⟨0, 4, ⟨1, 0⟩, ⟨0, 4⟩⟩]
example : (lower 4).Meets ⟨0, 4, ⟨1, 0⟩, ⟨0, 4⟩⟩ ∧ ¬ Stairs.Fill overlapped ∧ (overlapped.map Stairs.count).sum = 20 ∧
    (Stairs.around overlapped).count = 16 := by decide +kernel

-- `j in 0..i + 1` and `j in i + 2..4` leave a diagonal out.
def gapped : List Stairs := [lower 4, ⟨0, 4, ⟨1, 2⟩, ⟨0, 4⟩⟩]
example : gapped.Pairwise (fun S T => ¬ S.Meets T) ∧ ¬ Stairs.Fill gapped ∧ (gapped.map Stairs.count).sum = 13 := by
  decide +kernel
example : ¬ FillCover (gapped.map Stairs.trips) := by rw [stairs_box]; decide +kernel

-- Rows 0 and 1 beside rows 3 and 4 of one triangle: the lines are the same, and the row 2 is missing.
example : ¬ Stairs.Fill [⟨0, 2, ⟨0, 0⟩, ⟨1, 1⟩⟩, ⟨3, 5, ⟨0, 0⟩, ⟨1, 1⟩⟩] := by decide +kernel

-- A triangle, and below it rows that no longer grow: no line is the stop of both, so they are not one part.
example : ¬ ∃ W : Stairs, W.trips = together ([lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩].map Stairs.trips) := fun h =>
  absurd ((stairs_fill [lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩]).2 ⟨by decide +kernel, h⟩) (by decide +kernel)

-- Yet they are their cover row by row, which asks for no line.
example : together ([lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩].map Stairs.trips) =
    rowCover ([lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩].map Stairs.trips) :=
  (row_cover_count 1 _ (by decide +kernel)).2 (by decide +kernel)

/-! The same questions to the comparisons of two coordinates. -/

example : ¬ (lower 4).Meets (upper 4) := by
  rw [stairs_comparisons _ _ (by decide)]
  decide +kernel

/-! Parts in several maps. -/

/-- `O[2 - a, 3 - b]`. Over `b in 0..a + 1` under `a in 0..3` these are the cells of the upper triangle. -/
def fromCorner : Place 2 2 := ⟨![3, 4], point 2 3, ![point (-1) 0, point 0 (-1)]⟩

theorem fromCorner_independent : LinearIndependent ℤ fromCorner.column := all_independent (by decide) (by decide)

/-- Both triangles are then written as lower ones. -/
def twoMaps : List (Place 2 2 × Stairs) := [(planeMap, lower 4), (fromCorner, lower 3)]

-- They are the 4 by 4 box, and with a box beside them 4 by 8.
example : AreOneNestToo [] twoMaps := by decide +kernel
#guard (nestOf (marksOf [] twoMaps)).box = ⟨point 0 0, [(point 0 1, 4), (point 1 0, 4)]⟩
example : ∃ w : Box 2, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ together (cellsOf [] twoMaps) := by
  have ind : ∀ a ∈ twoMaps, LinearIndependent ℤ a.1.column :=
    List.forall_mem_cons.2 ⟨planeMap_independent, List.forall_mem_singleton.2 fromCorner_independent⟩
  have apart : (cellsOf [] twoMaps).Pairwise Disjoint := by decide +kernel
  rw [stairs_one_nest 2 [] twoMaps (by simp) ind apart]
  decide +kernel
example : AreOneNestToo [⟨point 0 4, [(point 1 0, 4), (point 0 1, 4)]⟩] twoMaps := by decide +kernel

-- The corners alone would not do. They give the step `(2, 3)` from row to row, where the marks give `(1, 0)`.
#guard (nestOf (twoMaps.flatMap fun a => a.2.corners.map a.1.cell)).box ≠
  (nestOf (marksOf [] twoMaps)).box

-- A triangle alone is no box. With one more row in the second, the two are a box of 5 by 4, from `i = -1`. With one more
-- trip in each of its rows, they are none.
example : ¬ AreOneNestToo [] [(planeMap, lower 4)] := by decide +kernel
#guard (nestOf (marksOf [] [(planeMap, lower 4), (fromCorner, lower 4)])).box =
  ⟨point (-1) 0, [(point 0 1, 4), (point 1 0, 5)]⟩
example : AreOneNestToo [] [(planeMap, lower 4), (fromCorner, lower 4)] := by decide +kernel
example : ¬ AreOneNestToo [] [(planeMap, lower 4), (fromCorner, ⟨0, 3, ⟨0, 0⟩, ⟨1, 2⟩⟩)] := by decide +kernel

end StairsParts

/-! ### Guards, and ranges that read several loops -/

section Deeper

/-- `j in 0..n` under `i in 0..n`. -/
def wide (n : ℤ) : Stairs := ⟨0, n, ⟨0, 0⟩, ⟨0, n⟩⟩

-- With the guard `j <= i` the square is two parts, cut before the last row. They are the triangle `j in 0..i + 1`.
example : (wide 4).under ⟨-1, 1, 0⟩ = [⟨3, 4, ⟨0, 0⟩, ⟨0, 4⟩⟩, ⟨0, 3, ⟨0, 0⟩, ⟨1, 1⟩⟩] := by
  decide +kernel
example : together (((wide 4).under ⟨-1, 1, 0⟩).map Stairs.trips) = (lower 4).trips := by decide
example : Stairs.Fill ((wide 4).under ⟨-1, 1, 0⟩) ∧ Stairs.around ((wide 4).under ⟨-1, 1, 0⟩) = lower 4 := by
  decide +kernel

/-- The band `i - 2 <= j <= i + 2` in a square of 8, from two guards. -/
def band : List Stairs := (wide 8).underAll [⟨1, -1, 2⟩, ⟨-1, 1, 2⟩]

-- It is four parts of 12, 0, 12 and 10 trips: only the second guard bounds the rows 0 to 2, only the first the rows 5
-- to 7, and both the rows 3 and 4. No row is bounded by neither.
example : band.map Stairs.count = [0, 12, 12, 10] ∧
    band.map (fun S => (S.start, S.stop)) = [(⟨0, 0⟩, ⟨0, 8⟩), (⟨0, 0⟩, ⟨1, 3⟩), (⟨1, -2⟩, ⟨0, 8⟩),
      (⟨1, -2⟩, ⟨1, 3⟩)] := by
  decide +kernel
example (x : Fin 2 → ℤ) : x ∈ together (band.map Stairs.trips) ↔
    (wide 8).Has x ∧ ∀ g ∈ [Guard.mk 1 (-1) 2, ⟨-1, 1, 2⟩], g.Holds x :=
  (guards_parts (wide 8) _ (by decide)).2 x

-- With the two corners that the guards leave out it is the square again.
example : FillCover ((band ++ (wide 8).under ⟨-1, 1, -3⟩ ++ (wide 8).under ⟨1, -1, -3⟩).map Stairs.trips) :=
  (stairs_box _).2 (by decide +kernel)

/-- `j in 0..i + k + 1` under a box of 3 by 4, and `j in i + k + 1..7` beside it. -/
def ramp : Loops 3 := .inside (.box ![0, 0] ![3, 4]) ⟨![0, 0], 0⟩ ⟨![1, 1], 1⟩
def overRamp : Loops 3 := .inside (.box ![0, 0] ![3, 4]) ⟨![1, 1], 1⟩ ⟨![0, 0], 7⟩

-- The first has 42 trips: 12, and 12 for `i`, and 18 for `k`. Its longest range is at `i = 2` and `k = 3`.
example : ramp.Full ∧ ramp.count = 42 ∧ ramp.trips.card = 42 ∧ 1 * (3 * 4) + (1 * 3 * 4 + 1 * 6 * 3) = 42 ∧
    ramp.far ⟨![0, 0, 1], 0⟩ = ![2, 3, 5] := by decide +kernel

/-- The start and the stop of each loop, the outermost first, as multiples and a number. -/
def spell : {n : ℕ} → Loops n → List (List ℤ × ℤ × List ℤ × ℤ)
  | _, .none => []
  | _, .inside L s t => spell L ++ [(List.ofFn s.times, s.plus, List.ofFn t.times, t.plus)]

-- They do not meet, and are together the box of 3 by 4 by 7.
example : ¬ ramp.Meets overRamp ∧ Loops.Fill [ramp, overRamp] := by decide +kernel
#guard spell (Loops.around [ramp, overRamp]) = spell (.box ![0, 0, 0] ![3, 4, 7])
example : ∃ W : Loops 3, W.Full ∧ W.trips = together ([ramp, overRamp].map Loops.trips) :=
  (loops_fill 3 [ramp, overRamp] (by decide +kernel)
    (List.pairwise_pair.2 (loops_apart 2 ramp overRamp (by decide +kernel)))).1
    (by decide +kernel)

/-- `j in i + k..4` under a box of 4 by 2, which has no trip at `i = 3` and `k = 1`. -/
def sloped : Loops 3 := .inside (.box ![0, 0] ![4, 2]) ⟨![1, 1], 0⟩ ⟨![0, 0], 4⟩
/-- The same, cut into two full parts. -/
def slopedParts : List (Loops 3) := [.inside (.box ![0, 0] ![3, 2]) ⟨![1, 1], 0⟩ ⟨![0, 0], 4⟩,
  .inside (.box ![3, 0] ![4, 1]) ⟨![1, 1], 0⟩ ⟨![0, 0], 4⟩]
-- So it is not full. Its start is still never past its stop, and the formula counts its 16 trips. The two parts are
-- together no full nest: the loop `k` would have to stop at 2 for `i` below 3, and at 1 there.
example : ¬ sloped.Full ∧ sloped.count = 16 ∧ sloped.trips.card = 16 := by decide +kernel
example : sloped.NeverCross :=
  ⟨Loops.Full.never (by decide +kernel),
    (loops_long 2 (.box ![0, 0] ![4, 2]) _ _ 0 (by decide +kernel)).2 (by decide +kernel)⟩
example : sloped.trips = together (slopedParts.map Loops.trips) := by decide +kernel
example : ¬ ∃ W : Loops 3, W.Full ∧ W.trips = sloped.trips := by
  rw [show sloped.trips = together (slopedParts.map Loops.trips) by decide +kernel,
    ← loops_fill 3 slopedParts (by decide +kernel) (by decide +kernel)]
  decide +kernel

/-- `for i in a..b: for k in 0..i + 1: for j in 0..k + 1`. -/
def pyramid (a b : ℤ) : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], a⟩ ⟨![], b⟩) ⟨![0], 0⟩ ⟨![1], 1⟩)
    ⟨![0, 0], 0⟩ ⟨![0, 1], 1⟩

-- It has `n * (n + 1) * (n + 2) / 6` trips from 0 to `n`, by the formula. The sizes cost nothing.
example : (pyramid 0 6).count = 56 ∧ (pyramid 0 6).trips.card = 56 := by decide +kernel
example : (pyramid 0 1000000).Full ∧ (pyramid 0 1000000).count = 1000000 * 1000001 * 1000002 / 6 := by decide +kernel

/-- In two parts along the outermost loop. -/
def pyramidParts : List (Loops 3) := [pyramid 0 2, pyramid 2 5]

-- They are found as one, with the ranges `0..5`, `0..i + 1` and `0..k + 1`.
example : Loops.Fill pyramidParts ∧ ¬ (pyramid 0 2).Meets (pyramid 2 5) := by decide +kernel
#guard spell (Loops.around pyramidParts) = [([], 0, [], 5), ([0], 0, [1], 1), ([0, 0], 0, [0, 1], 1)]
example : (Loops.around pyramidParts).trips = together (pyramidParts.map Loops.trips) :=
  (loops_around 3 pyramidParts (pyramid 0 5) (by decide +kernel) (by decide +kernel) (by decide +kernel)).2

/-! In two parts along the innermost loop, `j in 0..1` and `j in 1..k + 1`. The second has no trip at `k = 0`, so it is
written from `k = 1` and `i = 1`. -/

def pyramidCore : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 1⟩ ⟨![], 5⟩) ⟨![0], 1⟩ ⟨![1], 1⟩)
    ⟨![0, 0], 1⟩ ⟨![0, 1], 1⟩
def pyramidFace : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 0⟩ ⟨![], 5⟩) ⟨![0], 0⟩ ⟨![1], 1⟩)
    ⟨![0, 0], 0⟩ ⟨![0, 0], 1⟩
example : pyramidCore.Full ∧ pyramidFace.Full ∧ ¬ pyramidCore.Meets pyramidFace ∧
    Loops.Fill [pyramidCore, pyramidFace] := by decide +kernel
#guard spell (Loops.around [pyramidCore, pyramidFace]) = spell (pyramid 0 5)

-- Refused: a missing step of the outermost loop, and a shared one.
example : ¬ Loops.Fill [pyramid 0 2, pyramid 3 5] ∧ ¬ (pyramid 0 2).Meets (pyramid 3 5) := by decide +kernel
example : ¬ Loops.Fill [pyramid 0 3, pyramid 2 5] ∧ (pyramid 0 3).Meets (pyramid 2 5) := by decide +kernel
example : ¬ ∃ W : Loops 3, W.Full ∧ W.trips = together ([pyramid 0 2, pyramid 3 5].map Loops.trips) := by
  rw [← loops_fill 3 [pyramid 0 2, pyramid 3 5] (by decide +kernel)
    (List.pairwise_pair.2 (loops_apart 2 (pyramid 0 2) (pyramid 3 5) (by decide +kernel)))]
  decide +kernel

end Deeper

/-! ### A nest with empty ranges, cut into full nests -/

section Emptied

/-- `for i in 0..4: for j in 0..i`, whose first row is empty. -/
def open4 : Loops 2 := .inside (.box ![0] ![4]) ⟨![0], 0⟩ ⟨![1], 0⟩
example : ¬ open4.Full ∧ open4.cut.length = 1 := by decide +kernel
#guard open4.cut.map spell = [[([], 1, [], 4), ([0], 0, [1], 0)]]

-- `j in i + k..4` under a box of 4 by 2 is two full parts: `k in 0..2` for `i in 0..3`, and `k in 0..4 - i` for `i = 3`.
#guard sloped.cut.map spell = [[([], 0, [], 3), ([0], 0, [0], 2), ([1, 1], 0, [0, 0], 4)],
  [([], 3, [], 4), ([0], 0, [-1], 4), ([1, 1], 0, [0, 0], 4)]]
example : sloped.CanCut ∧ (∀ W ∈ sloped.cut, W.Full) ∧ together (sloped.cut.map Loops.trips) = sloped.trips := by
  decide +kernel

/-- `for i in 0..4: for k in 0..i + 1: for j in i + k..5`, with no trip in the corner where `i` and `k` are greatest. -/
def cornered : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 0⟩ ⟨![], 4⟩) ⟨![0], 0⟩ ⟨![1], 1⟩) ⟨![1, 1], 0⟩ ⟨![0, 0], 5⟩
example : cornered.CanCut ∧ ¬ cornered.Full := by decide +kernel
#guard cornered.cut.map spell = [[([], 0, [], 3), ([0], 0, [1], 1), ([1, 1], 0, [0, 0], 5)],
  [([], 3, [], 4), ([0], 0, [-1], 5), ([1, 1], 0, [0, 0], 5)]]

/-- `j in k + 4..4` has no trip. The nest has no part. -/
def nothing : Loops 3 := .inside (.box ![0, 0] ![4, 2]) ⟨![0, 1], 4⟩ ⟨![0, 0], 4⟩
example : nothing.trips = ∅ := (loops_cut_none 3 nothing (by decide +kernel)).1 (List.length_eq_zero_iff.1 (by decide +kernel))

-- A box of 4 by 3 by 2 under the guard `i + k <= 3`, which is the sum `4 - i - k`. The third loop is inside and unread.
#guard ((Loops.box ![0, 0, 0] ![4, 3, 2]).keep ⟨![-1, -1, 0], 4⟩).map spell =
  [[([], 0, [], 2), ([0], 0, [0], 3), ([0, 0], 0, [0, 0], 2)],
    [([], 2, [], 4), ([0], 0, [-1], 4), ([0, 0], 0, [0, 0], 2)]]

/-! Parts that are not full and are together one full nest. -/

/-- `j in 0..i` and `j in i..3` under `i in 0..4`. The first is empty at `i = 0`, and the second at `i = 3`. -/
def openParts : List (Loops 2) := [open4, .inside (.box ![0] ![4]) ⟨![1], 0⟩ ⟨![0], 3⟩]
example : (∀ P ∈ openParts, ¬ P.Full) ∧ Loops.Joined openParts := by decide +kernel
#guard spell (Loops.join openParts) = spell (.box ![0, 0] ![4, 3])

/-- `j in 0..i + k` under a box of 4 by 2, which is empty at `i = 0` and `k = 0`. -/
def underSloped : Loops 3 := .inside (.box ![0, 0] ![4, 2]) ⟨![0, 0], 0⟩ ⟨![1, 1], 0⟩
example : ¬ underSloped.Full ∧ Loops.Joined [underSloped, sloped] := by decide +kernel
#guard spell (Loops.join [underSloped, sloped]) = spell (.box ![0, 0, 0] ![4, 2, 4])
example : ([underSloped, sloped].map Loops.trips).Pairwise Disjoint ∧
    ∃ W : Loops 3, W.Full ∧ W.trips = together ([underSloped, sloped].map Loops.trips) :=
  (loops_join 2 [underSloped, sloped] (by decide +kernel) (by decide +kernel)).1 (by decide +kernel)

-- Refused: `sloped` alone is a nest, but not a full one.
example : ¬ Loops.Joined [sloped] := by decide +kernel

-- That no two parts meet has to be asked. `0..2`, `0..1` and `3..4` have as many trips as `0..4`, share 0 and miss 2.
def shareAndMiss : List (Loops 1) := [.box ![0] ![2], .box ![0] ![1], .box ![3] ![4]]
example : Loops.Fill (shareAndMiss.flatMap Loops.cut) ∧ ¬ Loops.Joined shareAndMiss := by decide +kernel

/-! The full parts are not fixed by the trips, and the one nest is. Both have `j in i - k + 1..2` inside. One has `k in 1..3`
under `i in 1..4`, and the other `k in i - 2..3` under `i in 1..5`. -/
def oneWay : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 1⟩ ⟨![], 4⟩) ⟨![0], 1⟩ ⟨![0], 3⟩) ⟨![1, -1], 1⟩ ⟨![0, 0], 2⟩
def otherWay : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 1⟩ ⟨![], 5⟩) ⟨![1], -2⟩ ⟨![0], 3⟩) ⟨![1, -1], 1⟩ ⟨![0, 0], 2⟩
example : oneWay.trips = otherWay.trips ∧ oneWay.cut.length = 2 ∧ otherWay.cut.length = 1 := by decide +kernel
#guard spell (Loops.join [oneWay]) = [([], 1, [], 3), ([1], 0, [0], 3), ([1, -1], 1, [0, 0], 2)]
#guard spell (Loops.join [otherWay]) = spell (Loops.join [oneWay])

/-! What it cannot cut. -/

-- `j in 0..i - 2 * k`: whether the range has a trip is no end of `k` that is a whole-number sum.
example : ¬ (Loops.inside (.box ![0, 0] ![6, 3]) ⟨![0, 0], 0⟩ ⟨![1, -2], 0⟩).CanCut := by decide +kernel

-- With four loops the multiple 2 can come up where none is written: `l in k..5` and `j in 0..l + k - 2`.
example : ¬ (Loops.inside (.inside (.box ![0, 0] ![3, 3]) ⟨![0, 1], 0⟩ ⟨![0, 0], 5⟩)
    ⟨![0, 0, 0], 0⟩ ⟨![0, 1, 1], -2⟩).CanCut := by decide +kernel

end Emptied

end NormalForm.Examples
