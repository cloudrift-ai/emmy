import NormalForm.Examples.Notation

/-!
# Dense kernels: the matrix product, the split of heads and the masked rows
-/

namespace NormalForm.Examples

open Stmt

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

end NormalForm.Examples
