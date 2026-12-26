import NormalForm.Rebuild

/-!
# Kernels the definitions are checked on

Every `#guard` here runs when the project builds. Each example is a kernel, its table, its normal form, and another
kernel that computes the same thing and so has the same normal form.

Above each kernel stands its Loop IR. Below, loops and values are numbers, by their place in the text: `a n` is the
coordinate of loop `n`, and `v n` is value `n`. Buffers are numbered as the kernel lists them. In a normal form an index
is `index c [b, …]`: the constant `c`, and for each loop around it the multiples of its trip and of its quotients.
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

def index (constant : ℤ) (parts : List (List ℤ)) : Affine := ⟨constant, parts⟩

/-- An operand that is no reduction, under `loops` loops: its extent and its count are 1. -/
def one (extents : List ℕ) (v : Value) : ℕ × Affine × Value := (1, ⟨1, extents.map fun n => List.replicate (n - 1) 0⟩, v)

/-- The sum that is `v` taken once, as every operand but those of a sum is. -/
def once (extents : List ℕ) (v : Value) : Value := .apply (.sum [1] 0) [one extents v]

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

/-- `for i in 0..2: out[i] = sum over k in 0..3 of A[i, k] * B[k]` -/
def matrixProductNormal : NormalKernel where
  inputs := matrixProduct.inputs
  outputs := matrixProduct.outputs
  nests := [⟨2, [0], [2], .apply (.sum [1] 0) [(3, index 3 [[0]], .apply .product [
    one [2, 3] (once [2, 3, 1] (.cell 0 [index 0 [[1], [0, 0], [], []], index 0 [[0], [1, 0], [], []]])),
    one [2, 3] (once [2, 3, 1] (.cell 1 [index 0 [[0], [1, 0], [], []]]))])]⟩]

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

/-- `for h in 0..2: for p in 0..4: out[h, p] = X[4 * h + p]` -/
def splitHeadsNormal : NormalKernel where
  inputs := splitHeads.inputs
  outputs := splitHeads.outputs
  nests := [⟨1, [0, 0], [2, 4], once [2, 4] (.cell 0 [index 0 [[4], [1, 0, 0], []]])⟩]

/-- `for i in 0..8: out[i] = X[i]` -/
def copyNormal : NormalKernel where
  inputs := copy.inputs
  outputs := copy.outputs
  nests := [⟨1, [0], [8], once [8] (.cell 0 [index 0 [[1, 0, 0, 0, 0, 0, 0], []]])⟩]

#guard NormalOf splitHeads splitHeadsNormal ∧ NormalOf splitHeadsFlat splitHeadsNormal
#guard NormalOf copy copyNormal ∧ NormalOf copyInDigits copyNormal

-- one nest for the two rows is the only one: two nests of one computation are not normal
#guard ¬ IsNormal { splitHeadsNormal with nests := [
  ⟨1, [0, 0], [1, 4], once [1, 4] (.cell 0 [index 0 [[], [1, 0, 0], []]])⟩,
  ⟨1, [1, 0], [1, 4], once [1, 4] (.cell 0 [index 4 [[], [1, 0, 0], []]])⟩] }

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

/-- `for i in 0..8: out[i] = X[i / 4, i - 4 * (i / 4)]` -/
def mergeHeadsNormal : NormalKernel where
  inputs := mergeHeads.inputs
  outputs := mergeHeads.outputs
  nests := [⟨1, [0], [8], once [8] (.cell 0 [
    index 0 [[0, 0, 0, 1, 0, 0, 0], []], index 0 [[1, 0, 0, -4, 0, 0, 0], []]])⟩]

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

/-- `for i in 0..3: out[i] = maximum(-1e30, maximum over k in 0..i + 1 of S[i, k])` -/
def maskedRowsNormal : NormalKernel where
  inputs := maskedRows.inputs
  outputs := maskedRows.outputs
  nests := [⟨1, [0], [3], once [3] (.apply .maximum [
    one [3, 1] (.apply (.sum [] maximumStart) []),
    (3, index 1 [[1, 0], []], once [3, 1, 3] (.cell 0 [index 0 [[1, 0], [], [0, 0], []], index 0 [[0, 0], [], [1, 0], []]]))])⟩]

#guard NormalOf maskedRows maskedRowsNormal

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

#guard (maskedCorner id).WellFormed ∧ NormalOf (maskedCorner id) (rebuild (maskedCorner id))
-- of `S[k / 2]` each operand stands once, so there are `(i + j) / 2 + 1`, and that count reads `i` and `j` together
#guard (maskedCorner (.div · 2)).WellFormed ∧ ¬ NormalOf (maskedCorner (.div · 2)) (rebuild (maskedCorner (.div · 2)))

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

/-! ### A whole attention

4 query heads over 2 key heads, a sequence of 3, heads of 6 and a hidden size of 24, with the literal `2/5` for the
scale. Its normal form is long, so it is computed. -/

/-- One loop over the query heads, with the key head read as `h / 2`.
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
def attention : Kernel where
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

/-- The same attention with other loops: over the row, the key heads, and the two query heads of each. -/
def attentionInDigits : Kernel where
  inputs := attention.inputs
  outputs := attention.outputs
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

/-- `out[i] = X[i] + X[3]` for two rows. The operands in the order of their places are at 0 and 3 in row 0, and at 1 and 3
in row 1. That integer is no sum of a part for the row and one for the operand, so the kernel is out of scope. -/
def rowAndLast : Kernel where
  inputs := [(0, [4])]
  outputs := [(1, [2])]
  body := [loop 0 2 none [load 0 0 [a 0], load 1 0 [3], write 1 [a 0] (v 0 + v 1)]]

/-- `out[i] = sum over k in 0..3 and j in 0..i + 1 of A[k, j]`. Operand `n` of row `i` is at `k = n / (i + 1)`, which reads
the row and the operand together. With `A[j, k]` it would be at `j = n / 3`, and in scope. -/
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

#guard rowAndLast.WellFormed ∧ ¬ NormalOf rowAndLast (rebuild rowAndLast)
#guard (maskInside false).WellFormed ∧ ¬ NormalOf (maskInside false) (rebuild (maskInside false))
#guard NormalOf (maskInside true) (rebuild (maskInside true))

end NormalForm.Examples
