import NormalForm.Cut
import NormalForm.Facts
import NormalForm.Merge
import NormalForm.Rebuild

/-!
# Kernels the definitions are checked on

Every `#guard` here runs when the project builds. Each example is a kernel, its table, its normal form, and another
kernel that computes the same thing and so has the same normal form.

Above each kernel stands its Loop IR. Below, loops and values are numbers, by their place in the text: `a n` is the
coordinate of loop `n`, and `v n` is value `n`. Buffers are numbered as the kernel lists them. In a normal form an index
is `index c [b₁, b₂, …]`: the constant `c`, and the multiples of the trip `t` and of its quotients `t / 2`, `t / 3`.

Above a normal form stands its loop. A nest is one loop, over the cells in the order of their places. `t % 4` there is
`t - 4 * (t / 4)`, which is how an index spells it.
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

def index (constant : ℤ) (multiples : List ℤ) : Affine := ⟨constant, multiples⟩

/-- An operand that is no reduction, in an expression read at `trips` trips: one is ahead for every trip before. -/
def one (trips : ℕ) (v : Value) : Affine × Value := (index 0 (1 :: List.replicate (trips - 1) 0), v)

/-- The sum that is `v` taken once, as every operand but those of a sum is. -/
def once (trips : ℕ) (v : Value) : Value := .apply (.sum [1] 0) [one trips v]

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

/-- The sums of the 2 cells have 6 products, and product `n` is `A[n / 3, n % 3] * B[n % 3]`.
```
for t in 0..2:
  out[t] = sum over k in 0..3 of A[(3 * t + k) / 3, (3 * t + k) % 3] * B[(3 * t + k) % 3]
```
-/
def matrixProductNormal : NormalKernel where
  inputs := matrixProduct.inputs
  outputs := matrixProduct.outputs
  nests := [⟨2, 2, [index 0 [1]], .apply (.sum [1] 0) [(index 0 [3, 0], .apply .product [
    one 6 (once 6 (.cell 0 [index 0 [0, 0, 1, 0, 0], index 0 [1, 0, -3, 0, 0]])),
    one 6 (once 6 (.cell 1 [index 0 [1, 0, -3, 0, 0]]))])]⟩]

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
  nests := [⟨1, 8, [index 0 [0, 0, 0, 1, 0, 0, 0], index 0 [1, 0, 0, -4, 0, 0, 0]],
    once 8 (.cell 0 [index 0 [1, 0, 0, 0, 0, 0, 0]])⟩]

/-- `for t in 0..8: out[t] = X[t]` -/
def copyNormal : NormalKernel where
  inputs := copy.inputs
  outputs := copy.outputs
  nests := [⟨1, 8, [index 0 [1, 0, 0, 0, 0, 0, 0]], once 8 (.cell 0 [index 0 [1, 0, 0, 0, 0, 0, 0]])⟩]

#guard NormalOf splitHeads splitHeadsNormal ∧ NormalOf splitHeadsFlat splitHeadsNormal
#guard NormalOf copy copyNormal ∧ NormalOf copyInDigits copyNormal

-- one nest for the two rows is the only one: two nests of one computation are not normal
#guard ¬ IsNormal { splitHeadsNormal with nests := [
  ⟨1, 4, [index 0 [0, 0, 0], index 0 [1, 0, 0]], once 4 (.cell 0 [index 0 [1, 0, 0]])⟩,
  ⟨1, 4, [index 1 [0, 0, 0], index 0 [1, 0, 0]], once 4 (.cell 0 [index 4 [1, 0, 0]])⟩] }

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
  nests := [⟨1, 8, [index 0 [1, 0, 0, 0, 0, 0, 0]],
    once 8 (.cell 0 [index 0 [0, 0, 0, 1, 0, 0, 0], index 0 [1, 0, 0, -4, 0, 0, 0]])⟩]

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

/-- The rows have 1, 2 and 3 operands `S`, so 0, 1 and 3 are ahead of a row, and 6 are at the end:
`ahead(t) = t + t / 2 + 2 * (t / 3)`. The places of the 6 operands are `[0, 0]`, `[1, 0]`, `[1, 1]`, `[2, 0]`, `[2, 1]` and `[2, 2]`, each a function of its
position.
```
for t in 0..3:
  out[t] = maximum(-1e30, maximum over k in 0..ahead(t + 1) - ahead(t) of S[row(ahead(t) + k), column(ahead(t) + k)])
```
-/
def maskedRowsNormal : NormalKernel where
  inputs := maskedRows.inputs
  outputs := maskedRows.outputs
  nests := [⟨1, 3, [index 0 [1, 0]], once 3 (.apply .maximum [
    one 3 (.apply (.sum [] maximumStart) []),
    (index 0 [1, 1, 2], once 6 (.cell 0 [index 0 [1, -1, 0, 0, -1], index 0 [0, 1, -1, 0, 1]]))])⟩]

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
(`Statement.index_in_opset`). -/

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
    ⟨1, 1, [index 0 [], index 1 []], .apply (.sum [] 0) []⟩,
    ⟨1, 3, [index 0 [1, -1], index 0 [0, 1]], once 3 (.cell 0 [index 0 [1, -1], index 0 [0, 1]])⟩]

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
operands, which reads `i` and `j` together. The four cells have 1, 1, 1 and 2, so `ahead(t) = t + t / 4`. The operands of all
the cells are at 0, 0, 0, 0 and 1, so operand `n` is `S[n / 4]`.
```
for t in 0..4:
  out[t / 2, t % 2] = maximum(-1e30, maximum over k in 0..ahead(t + 1) - ahead(t) of S[(ahead(t) + k) / 4])
```
-/
def maskedCornerNormal : NormalKernel where
  inputs := [(0, [3])]
  outputs := [(1, [2, 2])]
  nests := [⟨1, 4, [index 0 [0, 1, 0], index 0 [1, -2, 0]], once 4 (.apply .maximum [
    one 4 (.apply (.sum [] maximumStart) []),
    (index 0 [1, 0, 0, 1], once 5 (.cell 0 [index 0 [0, 0, 0, 1]]))])⟩]

/-- That form as a kernel of the opset. -/
def maskedCornerRolled : Kernel :=
  let ahead (t : Index) : Index := t + .div t 4
  { inputs := [(0, [3])]
    outputs := [(1, [2, 2])]
    body := [
      loop 0 4 none [
        loop 1 2 (some (ahead (a 0 + 1) - ahead (a 0))) [
          load 0 0 [.div (ahead (a 0) + a 1) 4],
          accum 1 .maximum (v 0) [1]],
        write 1 [.div (a 0) 2, .mod (a 0) 2] (v 1)]] }

#guard (maskedCorner (.div · 2)).WellFormed ∧ maskedCornerRolled.WellFormed
#guard NormalOf (maskedCorner (.div · 2)) maskedCornerNormal ∧ NormalOf maskedCornerRolled maskedCornerNormal
#guard (maskedCorner id).WellFormed ∧ NormalOf (maskedCorner id) (rebuild (maskedCorner id))

/-- `out[i] = X[i] + X[3]` for two rows. The operands in the order of their places are at 0 and 3 in row 0, and at 1 and 3
in row 1. That integer is no sum of a part for the row and one for the operand. -/
def rowAndLast : Kernel where
  inputs := [(0, [4])]
  outputs := [(1, [2])]
  body := [loop 0 2 none [load 0 0 [a 0], load 1 0 [3], write 1 [a 0] (v 0 + v 1)]]

/-- `out[i] = sum over k in 0..3 and j in 0..i + 1 of A[k, j]`, or of `A[j, k]`. -/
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

#guard rowAndLast.WellFormed ∧ NormalOf rowAndLast (rebuild rowAndLast)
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
`row` and `column` are those of `maskedRowsNormal`. -/
def causalMaskNormal : NormalKernel where
  inputs := causalMask.inputs
  outputs := causalMask.outputs
  nests :=
    let place := [index 0 [1, -1, 0, 0, -1], index 0 [0, 1, -1, 0, 1]]
    [⟨1, 3, [index 0 [0, 1], index 1 [1, -1]], .apply (.sum [] maximumStart) []⟩,
      ⟨1, 6, place, once 6 (.cell 0 place)⟩]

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
  out[1 + t] = sum over k in 0..3 of X[(3 * t + k) - 2 * ((3 * t + k) / 3)]
for t in 0..2:
  out[3 * t] = X[1 + t] + 2 * X[3 * t]
```
-/
def windowNormal : NormalKernel where
  inputs := window.inputs
  outputs := window.outputs
  nests := [
    ⟨1, 2, [index 1 [1]], .apply (.sum [1] 0) [(index 0 [3, 0], .cell 0 [index 0 [1, 0, -2, 0, 0]])]⟩,
    ⟨1, 2, [index 0 [3]], .apply (.sum [1, 2] 0) [
      one 2 (.cell 0 [index 1 [1]]), one 2 (.cell 0 [index 0 [3]])]⟩]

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

/-- `out[i] = op over j in 0..count of f(X[j])` -/
def foldShort (op : Reduction) (count : Index) (f : Expr Name → Expr Name) : Kernel where
  inputs := [(0, [3])]
  outputs := [(1, [3])]
  body := [
    loop 0 3 none [
      loop 1 3 (some count) [load 0 0 [a 1], accum 1 op (f (v 0)) [1]],
      write 1 [a 0] (v 1)]]

/-- The sums of `X[0]`, of `X[0]` and `X[1]`, and of all three, with `ahead` and `column` of `maskedRowsNormal`.
```
for t in 0..3:
  out[t] = sum over k in 0..ahead(t + 1) - ahead(t) of X[column(ahead(t) + k)]
```
-/
def prefixSumsNormal : NormalKernel where
  inputs := [(0, [3])]
  outputs := [(1, [3])]
  nests := [⟨1, 3, [index 0 [1, 0]],
    .apply (.sum [1] 0) [(index 0 [1, 1, 2], .cell 0 [index 0 [0, 1, -1, 0, 1]])]⟩]

-- a sum masked by zero is the sum over the shorter range, since adding zero changes nothing
#guard (foldMasked .add (a 0) 0 id).WellFormed ∧ (foldShort .add (a 0 + 1) id).WellFormed
#guard NormalOf (foldMasked .add (a 0) 0 id) prefixSumsNormal ∧ NormalOf (foldShort .add (a 0 + 1) id) prefixSumsNormal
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

4 query heads over 2 key heads, a sequence of 3, heads of 2 and a hidden size of 8, with the literal `2/5` for the
scale. Its normal form is long, so it is computed. -/

/-- One loop over the query heads, with the key head read as `h / 2`.
```
for h in 0..4:
  for i in 0..3:
    for j in 0..i + 1 of 3:
      for p in 0..2:
        s0 <- add(s0, Q[h, i, p] * K[h / 2, j, p]) over p
      m <- maximum(m, 2/5 * s0) over j
    for j in 0..i + 1 of 3:
      s1 as s0
      t <- add(t, exp(2/5 * s1 - m)) over j
    for d in 0..2:
      for j in 0..i + 1 of 3:
        s2 as s0
        y <- add(y, exp(2/5 * s2 - m) / t * V[h / 2, j, d]) over j
      O[i, 2 * h + d] = y
```
-/
def attention : Kernel where
  inputs := [(0, [4, 3, 2]), (1, [2, 3, 2]), (2, [2, 3, 2])]
  outputs := [(3, [3, 8])]
  body :=
    let score (j p q k m s : Name) : Stmt :=
      loop p 2 none [
        load q 0 [a 0, a 1, a p],
        load k 1 [.div (a 0) 2, a j, a p],
        assign m (v q * v k),
        accum s .add (v m) [p]]
    [loop 0 4 none [
      loop 1 3 none [
        loop 2 3 (some (a 1 + 1)) [
          score 2 3 0 1 2 3,
          assign 4 (.lit (2/5) * v 3),
          accum 5 .maximum (v 4) [2]],
        loop 4 3 (some (a 1 + 1)) [
          score 4 5 6 7 8 9,
          assign 10 (.call .exp (.lit (2/5) * v 9 - v 5)),
          accum 11 .add (v 10) [4]],
        loop 6 2 none [
          loop 7 3 (some (a 1 + 1)) [
            score 7 8 12 13 14 15,
            assign 16 (.div (.call .exp (.lit (2/5) * v 15 - v 5)) (v 11)),
            load 17 2 [.div (a 0) 2, a 7, a 6],
            assign 18 (v 16 * v 17),
            accum 19 .add (v 18) [7]],
          write 3 [a 1, (2 : ℤ) * a 0 + a 6] (v 19)]]]]

/-- The same attention with other loops: over the row, the key heads, and the two query heads of each. -/
def attentionInDigits : Kernel where
  inputs := attention.inputs
  outputs := attention.outputs
  body := [
    loop 0 3 none [
      loop 1 2 none [
        loop 2 2 none [
          loop 3 3 (some (a 0 + 1)) [
            loop 4 2 none [
              load 0 0 [(2 : ℤ) * a 1 + a 2, a 0, a 4],
              load 1 1 [a 1, a 3, a 4],
              assign 2 (v 0 * v 1),
              accum 3 .add (v 2) [4]],
            assign 4 (.lit (2/5) * v 3),
            accum 5 .maximum (v 4) [3]],
          loop 5 3 (some (a 0 + 1)) [
            loop 6 2 none [
              load 6 0 [(2 : ℤ) * a 1 + a 2, a 0, a 6],
              load 7 1 [a 1, a 5, a 6],
              assign 8 (v 6 * v 7),
              accum 9 .add (v 8) [6]],
            assign 10 (.lit (2/5) * v 9 - v 5),
            assign 11 (.call .exp (v 10)),
            accum 12 .add (v 11) [5]],
          loop 7 2 none [
            loop 8 3 (some (a 0 + 1)) [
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

#guard attention.WellFormed ∧ attentionInDigits.WellFormed
#guard Equivalent attention attentionInDigits
#guard NormalOf attention (rebuild attention)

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

end NormalForm.Examples
