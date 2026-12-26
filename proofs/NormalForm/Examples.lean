import NormalForm.Normal

/-!
# Kernels the definitions are checked on

Every `#guard` here runs when the project builds. The first three kernels are the plan's worked examples, each beside
a kernel with the same table that is not normal. Then comes a whole attention, and last are pairs of normal kernels with
one table: what the six conditions do not decide.

Above each kernel stands its Loop IR. Below, loops and values are numbers, by their place in the text: `a n` is the
coordinate of loop `n`, and `v n` is value `n`. Buffers are numbered as the kernel lists them.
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
#guard table matrixProduct =
  [0, 1].map fun i => (⟨2, [i]⟩, .apply (.sum [1, 1, 1] 0) ([0, 1, 2].map fun k =>
    .apply .product [cell 0 [i, k], cell 1 [k]]))
#guard Equivalent matrixProduct matrixProductUnrolled
#guard IsNormal matrixProduct ∧ Regular matrixProduct
#guard ¬ IsNormal matrixProductUnrolled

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

/-- `out[4 * h + p] = X[4 * h + p]`: a plain copy in two loops, which is one loop of 8. -/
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
#guard table splitHeads =
  [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)].map fun (h, p) => (⟨1, [h, p]⟩, cell 0 [4 * h + p])
#guard Equivalent splitHeads splitHeadsFlat ∧ Equivalent copy copyInDigits
#guard IsNormal splitHeads ∧ Regular splitHeads ∧ IsNormal copy ∧ Regular copy
#guard ¬ IsNormal splitHeadsFlat
#guard ¬ IsNormal copyInDigits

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

/-- Row 0 apart, as the copy `out[0] = S[0, 0]` it looks like, ahead of rows 1 and 2 in a loop. -/
def maskedRowsApart : Kernel where
  inputs := maskedRows.inputs
  outputs := maskedRows.outputs
  body := [
    load 0 0 [0, 0],
    write 1 [0] (v 0),
    loop 0 2 none [
      loop 1 3 (some (a 0 + 2)) [
        load 1 0 [a 0 + 1, a 1],
        accum 2 .maximum (v 1) [1]],
      write 1 [a 0 + 1] (v 2)]]

#guard maskedRows.WellFormed ∧ maskedRowsApart.WellFormed
#guard table maskedRows = [
  (⟨1, [0]⟩, cell 0 [0, 0]),
  (⟨1, [1]⟩, .apply .maximum [cell 0 [1, 0], cell 0 [1, 1]]),
  (⟨1, [2]⟩, .apply .maximum [cell 0 [2, 0], cell 0 [2, 1], cell 0 [2, 2]])]
#guard Equivalent maskedRows maskedRowsApart
#guard IsNormal maskedRows ∧ Regular maskedRows
#guard ¬ IsNormal maskedRowsApart

/-! ### A whole attention

The seed kernel of the plan's test: 4 query heads over 2 key heads, a sequence of 3, heads of 6 and a hidden size of 24,
with the literal `2/5` for its scale. It holds what a layer needs beside the examples above: reductions in reductions, a
chain of reductions over one range, grouped keys, and a first row where every score cancels. -/

/-- The attention as the seed writes it, with one loop over the query heads and the key head read as `h / 2`.
```
for h in 0..4:
  for i in 0..3:
    for j in 0..i + 1 of 3:
      for p in 0..6:
        s0 <- add(s0, Q[h, i, p] * K[h / 2, j, p]) over p
      m <- maximum(m, 2/5 * s0) over j
    for j in 0..i + 1 of 3:
      s1 as s0
      t <- add(t, exp(2/5 * s1 - m)) over j
    for d in 0..6:
      for j in 0..i + 1 of 3:
        s2 as s0
        y <- add(y, exp(2/5 * s2 - m) / t * V[h / 2, j, d]) over j
      O[i, 6 * h + d] = y
```
-/
def attentionSeed : Kernel where
  inputs := [(0, [4, 3, 6]), (1, [2, 3, 6]), (2, [2, 3, 6])]
  outputs := [(3, [3, 24])]
  body :=
    let score (j p q k m s : Name) : Stmt :=
      loop p 6 none [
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
        loop 6 6 none [
          loop 7 3 (some (a 1 + 1)) [
            score 7 8 12 13 14 15,
            assign 16 (.div (.call .exp (.lit (2/5) * v 15 - v 5)) (v 11)),
            load 17 2 [.div (a 0) 2, a 7, a 6],
            assign 18 (v 16 * v 17),
            accum 19 .add (v 18) [7]],
          write 3 [a 1, (6 : ℤ) * a 0 + a 6] (v 19)]]]]

/-- The same attention, normal: the loop over the query heads is two loops, over the key heads and over the two query
heads of each, and the row is the outermost, as the output stores it. -/
def attention : Kernel where
  inputs := attentionSeed.inputs
  outputs := attentionSeed.outputs
  body := [
    loop 0 3 none [
      loop 1 2 none [
        loop 2 2 none [
          loop 3 3 (some (a 0 + 1)) [
            loop 4 6 none [
              load 0 0 [(2 : ℤ) * a 1 + a 2, a 0, a 4],
              load 1 1 [a 1, a 3, a 4],
              assign 2 (v 0 * v 1),
              accum 3 .add (v 2) [4]],
            assign 4 (.lit (2/5) * v 3),
            accum 5 .maximum (v 4) [3]],
          loop 5 3 (some (a 0 + 1)) [
            loop 6 6 none [
              load 6 0 [(2 : ℤ) * a 1 + a 2, a 0, a 6],
              load 7 1 [a 1, a 5, a 6],
              assign 8 (v 6 * v 7),
              accum 9 .add (v 8) [6]],
            assign 10 (.lit (2/5) * v 9 - v 5),
            assign 11 (.call .exp (v 10)),
            accum 12 .add (v 11) [5]],
          loop 7 6 none [
            loop 8 3 (some (a 0 + 1)) [
              load 13 2 [a 1, a 8, a 7],
              loop 9 6 none [
                load 14 0 [(2 : ℤ) * a 1 + a 2, a 0, a 9],
                load 15 1 [a 1, a 8, a 9],
                assign 16 (v 14 * v 15),
                accum 17 .add (v 16) [9]],
              assign 18 (.lit (2/5) * v 17 - v 5),
              assign 19 (.call .exp (v 18)),
              assign 20 (.div (v 19) (v 12)),
              assign 21 (v 13 * v 20),
              accum 22 .add (v 21) [8]],
            write 3 [a 0, (12 : ℤ) * a 1 + (6 : ℤ) * a 2 + a 7] (v 22)]]]]]

#guard attentionSeed.WellFormed ∧ attention.WellFormed
#guard Equivalent attention attentionSeed
#guard IsNormal attention ∧ Regular attention
#guard ¬ IsNormal attentionSeed
-- the first token attends to itself alone
#guard (table attention)[0]? = some (⟨3, [0, 0]⟩, cell 2 [0, 0, 0])

/-! ### What the six conditions do not decide

Each pair below is two normal kernels with one table. So the uniqueness theorem asks for `Regular` kernels as well. -/

/-- `s` over a loop of `m` around one of `n`, at `X[c * j + d * k]`. -/
def sumOver (m n : ℕ) (c d : ℤ) : Kernel where
  inputs := [(0, [14])]
  outputs := [(1, [])]
  body := [
    loop 0 m none [
      loop 1 n none [
        load 0 0 [if d = 1 then c * a 0 + a 1 else c * a 0 + d * a 1],
        accum 1 .add (v 0) [0, 1]]],
    write 1 [] (v 1)]

/-! **Step 2 needs the places in a row.** The places `0, 2, 3, …, 11, 13` are a box of 4 by 3 and a box of 2 by 6, at
the index `3 * j + 2 * k`. Neither has fewer loops. In both, the inner loop passes the next trip of the outer one, so
neither walks its places upwards, and condition 4 as stated here takes neither. The sum stays twelve operands. -/

#guard Equivalent (sumOver 4 3 3 2) (sumOver 2 6 3 2)
#guard ¬ IsNormal (sumOver 4 3 3 2) ∧ ¬ IsNormal (sumOver 2 6 3 2)

/-- `out[i] = X[i] + X[3]` over two rows. -/
def rowAndLast : Kernel where
  inputs := [(0, [4])]
  outputs := [(1, [2])]
  body := [
    load 0 0 [3],
    loop 0 2 none [load 1 0 [a 0], assign 2 (v 1 + v 0), write 1 [a 0] (v 2)]]

/-- `out[i] = X[3 * i] + X[3 - 2 * i]` over two rows: row 1 reads the same two cells the other way round. -/
def rowAndLastCrossed : Kernel where
  inputs := rowAndLast.inputs
  outputs := rowAndLast.outputs
  body := [
    loop 0 2 none [
      load 0 0 [(3 : ℤ) * a 0],
      load 1 0 [(-2 : ℤ) * a 0 + 3],
      assign 2 (v 0 + v 1),
      write 1 [a 0] (v 2)]]

#guard rowAndLast.WellFormed ∧ rowAndLastCrossed.WellFormed
#guard Equivalent rowAndLast rowAndLastCrossed
#guard IsNormal rowAndLast ∧ IsNormal rowAndLastCrossed
#guard ¬ Regular rowAndLast ∧ ¬ Regular rowAndLastCrossed

/--
```
for i in 0..2:
  x = load S[i, 0]
  for k in 0..i + 1 of 2:
    y = load S[i, k]
    m <- maximum(m, y) over k
  d = x - m
  out[i] = exp(d)
```
In row 0 the maximum is `x` itself, so the row is `exp(0)`, whatever it reads. Only row 1 says what is read.
-/
def maskOfTwoRows : Kernel where
  inputs := [(0, [2, 2])]
  outputs := [(1, [2])]
  body := [
    loop 0 2 none [
      load 0 0 [a 0, 0],
      loop 1 2 (some (a 0 + 1)) [
        load 1 0 [a 0, a 1],
        accum 2 .maximum (v 1) [1]],
      assign 3 (v 0 - v 2),
      assign 4 (.call .exp (v 3)),
      write 1 [a 0] (v 4)]]

/-- The same with `S[1, 0]` and `S[1, k]` in both rows. -/
def maskOfTwoRowsStill : Kernel where
  inputs := maskOfTwoRows.inputs
  outputs := maskOfTwoRows.outputs
  body := [
    load 0 0 [1, 0],
    loop 0 2 none [
      loop 1 2 (some (a 0 + 1)) [
        load 1 0 [1, a 1],
        accum 2 .maximum (v 1) [1]],
      assign 3 (v 0 - v 2),
      assign 4 (.call .exp (v 3)),
      write 1 [a 0] (v 4)]]

#guard maskOfTwoRows.WellFormed ∧ maskOfTwoRowsStill.WellFormed
#guard Equivalent maskOfTwoRows maskOfTwoRowsStill
#guard IsNormal maskOfTwoRows ∧ IsNormal maskOfTwoRowsStill
#guard ¬ Regular maskOfTwoRows ∧ ¬ Regular maskOfTwoRowsStill

/-- Cells 0 to 2 copy `V`, and cells 3 to 5 are three masked rows of it.
```
for i in 0..3:
  x = load V[i]
  for k in 0..i + 1 of 3:
    y = load V[i + k + 3]
    m <- maximum(m, y) over k
  out[i] = x
  out[i + 3] = m
```
-/
def copyThenMask : Kernel where
  inputs := [(0, [8])]
  outputs := [(1, [6])]
  body := [
    loop 0 3 none [
      load 0 0 [a 0],
      loop 1 3 (some (a 0 + 1)) [
        load 1 0 [a 0 + a 1 + 3],
        accum 2 .maximum (v 1) [1]],
      write 1 [a 0] (v 0),
      write 1 [a 0 + 3] (v 2)]]

/-- The first masked row is a copy as well, so the copy can take it: cells 0 to 3, then two masked rows. -/
def copyThenMaskMoved : Kernel where
  inputs := copyThenMask.inputs
  outputs := copyThenMask.outputs
  body := [
    loop 0 2 none [
      loop 1 3 (some (a 0 + 2)) [
        load 0 0 [a 0 + a 1 + 4],
        accum 1 .maximum (v 0) [1]],
      write 1 [a 0 + 4] (v 1)],
    loop 2 4 none [
      load 2 0 [a 2],
      write 1 [a 2] (v 2)]]

#guard copyThenMask.WellFormed ∧ copyThenMaskMoved.WellFormed
#guard Equivalent copyThenMask copyThenMaskMoved
#guard IsNormal copyThenMask ∧ IsNormal copyThenMaskMoved
#guard ¬ Regular copyThenMask ∧ ¬ Regular copyThenMaskMoved

end NormalForm.Examples
