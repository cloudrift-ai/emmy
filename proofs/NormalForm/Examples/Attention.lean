import NormalForm.Examples.Notation

/-!
# A whole attention

4 query heads over 2 key heads, a sequence of `n`, heads of 2 and a hidden size of 8, with the literal `2/5` for the
scale.
-/

namespace NormalForm.Examples

open Stmt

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

end NormalForm.Examples
