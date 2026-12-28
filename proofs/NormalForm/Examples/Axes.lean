import NormalForm.Axes
import NormalForm.Core.Partition
import NormalForm.Examples.ShareLevels

/-!
# The order of the axes on small kernels, and on one decoder layer
-/

namespace NormalForm.Examples

/-- A nest: what it stores, a letter for each place of the stored cell, the letters of its reduction, and what it loads.
`O[i, j] = f(A[i, j])` is `("O", "ij", "", [("A", "ij")])`. A place with a number has `-`. -/
abbrev Stored := String × String × String × List (String × String)

/-- The nests in the order of the rule: the letters of each from the outermost, and the axis of each letter, as its least
coordinate. The second loop on an axis has a mark. `inner` keeps the loops of a reduction inside. No theorem reads this. -/
def inOrder (buffers : String) (nests : List Stored) (inner := false) : List (String × String × List String) := Id.run do
  let names := (buffers.splitOn " ").toArray
  let at_ (b : String) (place : ℕ) : ℕ := 9 * names.idxOf b + place
  let mut axis := Array.range (9 * names.size)
  for (b, own, more, loads) in nests do
    for (c, place) in loads do
      for (letter, p) in place.toList.zipIdx do
        if let some q := (own ++ more).toList.idxOf? letter then
          let (s, t) := (axis[at_ b q]!, axis[at_ c p]!)
          axis := axis.map fun a => if a = max s t then min s t else a
  let loops : List (String × List ((ℕ × ℕ) × Char)) := nests.map fun (b, own, more, _) =>
    let on := (own ++ more).toList.zipIdx.map fun (letter, q) => (axis[at_ b q]!, letter)
    (b, on.zipIdx.map fun ((a, letter), q) => ((a, ((on.take q).map (·.1)).count a), letter))
  let all := (loops.flatMap (·.2.map (·.1))).dedup.mergeSort fun x y => toLex x ≤ toLex y
  let covers x y := loops.all fun N => !(N.2.map (·.1)).contains y || (N.2.map (·.1)).contains x
  let outside (x y : (ℕ × ℕ) × Char) : Bool := match all.find? fun z => covers x.1 z != covers y.1 z with
    | some z => covers x.1 z
    | none => toLex x.1 ≤ toLex y.1
  return (nests.zip loops).map fun ((b, own, _), _, on) =>
    let sorted := if inner then (on.take own.length).mergeSort outside ++ (on.drop own.length).mergeSort outside
      else on.mergeSort outside
    (b, .ofList (sorted.map (·.2)), sorted.map fun ((a, n), _) => s!"{names[a / 9]!}{a % 9}{"".pushn '\'' n}")

/-- Given in either order, the nests stand so. -/
def Stand (buffers : String) (nests : List Stored) (orders : List (String × String × List String)) : Bool :=
  inOrder buffers nests = orders ∧ inOrder buffers nests.reverse = orders.reverse

-- `O[i, j] = f(A[i, j])` beside `P[j, i] = g(A[i, j])`: both loops are shared, and `P` stores its cells column by column.
#guard Stand "A O P" [("O", "ij", "", [("A", "ij")]), ("P", "ji", "", [("A", "ij")])]
  [("O", "ij", ["A0", "A1"]), ("P", "ij", ["A0", "A1"])]

-- Tokens and width beside tokens: the tokens stand outside, though they are the inner coordinate and the greater one.
#guard Stand "A O P" [("O", "wt", "", [("A", "wt")]), ("P", "t", "", [("A", "-t")])] [("O", "tw", ["A1", "A0"]), ("P", "t", ["A1"])]

-- **Two sharings, each as large as can be.** `W` could share `a` with `U` or `b` with `V`. The lesser coordinate says `a`.
#guard Stand "A B U V W" [("U", "a", "", [("A", "a")]), ("V", "b", "", [("B", "b")]), ("W", "ba", "", [("A", "a"), ("B", "b")])]
  [("U", "a", ["A0"]), ("V", "b", ["B0"]), ("W", "ab", ["A0", "B0"])]

-- **Why the key, and not "by inclusion, else the lesser coordinate":** that has a cycle here. `a` would stand outside `b` by
-- inclusion, `b` outside `c` and `c` outside `a` as the lesser ones. By the key `a` covers `b`, which `c` does not.
#guard Stand "B C A R Q S T" [("R", "bca", "", [("B", "b"), ("C", "c"), ("A", "a")]), ("Q", "ba", "", [("B", "b"), ("A", "a")]),
  ("S", "a", "", [("A", "a")]), ("T", "c", "", [("C", "c")])]
  [("R", "abc", ["A0", "B0", "C0"]), ("Q", "ab", ["A0", "B0"]), ("S", "a", ["A0"]), ("T", "c", ["C0"])]

-- A name `N = exp(A[j, i] * B[j])` and `O[i, j] = N * N + N`: one body. By the innermost place in a load it was two.
#guard Stand "A B N O" [("N", "ji", "", [("A", "ji"), ("B", "j")]), ("O", "ij", "", [("N", "ji")])]
  [("N", "ji", ["A0", "A1"]), ("O", "ji", ["A0", "A1"])]

/-! ### Digits: `S[h] = 2 * X[h]` over 2,048 beside `T[c, r] = X[128 * c + r] + B[c]` over 16 by 128 -/

-- `T` cuts the axis of `X` into blocks of 128. In these digits `X` and `S` have two coordinates each, and both loops are shared.
#guard Stand "X B S T" [("S", "cr", "", [("X", "cr")]), ("T", "cr", "", [("X", "cr"), ("B", "c")])]
  [("S", "cr", ["X0", "X1"]), ("T", "cr", ["X0", "X1"])]

-- 16 by 128 and 32 by 64 have the common cut 16 by 2 by 64. The digits of both are sums of its digits.
#guard (List.range 2048).all fun n => let x : ℤ := n; match Core.digits [64, 2] x with
  | [r, m, c] => 0 ≤ c ∧ c < 16 ∧ (x / 128, x % 128) = (c, 64 * m + r) ∧ (x / 64, x % 64) = (2 * c + m, r)
  | _ => false

/-- The form test `divisors_that_do_not_nest`: `/ 2` and `/ 3` over a loop of 6 have no common cut. -/
example : ¬ ∃ C : Set ℕ, (∀ s : Bool, (if s then {2} else {3} : Set ℕ) ⊆ C) ∧ ∀ d ∈ C, ∀ e ∈ C, BlocksNest 6 d e := fun h => by
  have := (cuts_common 6 Bool (fun s => if s then {2} else {3}) (by simp) (by simp)).1.1 h 2 (by simp) 3 (by simp)
  omega

/-! ### Against the levels: the order reads no load of a stored cell -/

-- `S[i, j] = X[i, j]`, `T[i, j] = S[3 - i, j]`, `U[i] = T[3 - i, 0]`. All three have `i`, so it stands outside.
#guard Stand "X S T U" [("S", "ij", "", [("X", "ij")]), ("T", "ij", "", [("S", "ij")]), ("U", "i", "", [("T", "i-")])]
  [("S", "ij", ["X0", "X1"]), ("T", "ij", ["X0", "X1"]), ("U", "i", ["X0"])]
-- Each loads later trips of `i`, so nothing is shared. With `j` outside, `S` and `T` would share it.
#guard Gives [("S", ["i", "j"], []), ("T", ["i", "j"], [("S", [.lt, .eq]), ("S", [.gt, .eq])]),
  ("U", ["i"], [("T", [.lt]), ("T", [.gt])])] [("S", [0, 0, 0]), ("T", [1, 0, 0]), ("U", [2, 0])]
#guard Gives [("S", ["j", "i"], []), ("T", ["j", "i"], [("S", [.eq, .lt]), ("S", [.eq, .gt])]),
  ("U", ["i"], [("T", [])])] [("S", [0, 0, 0]), ("T", [0, 1, 0]), ("U", [1, 0])]

/-! ### One decoder layer, its nests as `NestedShare` lists them -/

/-- `t` is the token of the row, `k` that of a key, `w` the width and `p` the size of a head. `s..` are reductions. -/
def decoder : List Stored := [("s28", "t", "w", [("X", "tw")]), ("N27", "t", "", [("s28", "t")]),
  ("N26", "tp", "w", [("X", "tw"), ("G1", "w"), ("Wv", "wp"), ("N27", "t")]),
  ("N25", "tp", "w", [("X", "tw"), ("G1", "w"), ("Wk", "wp"), ("N27", "t")]),
  ("N24", "tp", "w", [("X", "tw"), ("G1", "w"), ("Wq", "wp"), ("N27", "t")]),
  ("N23", "tkp", "", [("N24", "tp"), ("N25", "kp")]), ("s34", "tk", "p", [("N23", "tkp")]), ("s35", "t", "k", [("s34", "tk")]),
  ("N22", "t", "", [("s35", "t")]), ("N21", "tk", "", [("s34", "tk"), ("N22", "t")]), ("N20", "t", "k", [("N21", "tk")]),
  ("N19", "tk", "", [("N21", "tk"), ("N20", "t")]), ("N18", "tp", "k", [("N26", "kp"), ("N19", "tk")]),
  ("N16", "tpw", "", [("Wo", "pw"), ("N18", "tp")]), ("s42", "tw", "p", [("N16", "tpw")]),
  ("N14", "tw", "", [("X", "tw"), ("s42", "tw")]), ("s44", "t", "w", [("N14", "tw")]), ("N12", "t", "", [("s44", "t")]),
  ("s46", "t", "w", [("G2", "w"), ("W1", "w-"), ("N12", "t"), ("N14", "tw")]), ("N10", "t", "", [("s46", "t")]),
  ("O", "tw", "", [("X", "tw"), ("s42", "tw"), ("W2", "-w"), ("N10", "t")])]

def layerBuffers := "X G1 Wq Wk Wv Wo G2 W1 W2 O " ++ " ".intercalate (decoder.dropLast.map (·.1))

/-- The letters of each nest, from the outermost. -/
def letters (inner : Bool) : List String := (inOrder layerBuffers decoder inner).map (·.2.1)

-- Width before head size: the coordinate `X1` is the least of the three. `N16` leaves the loop `p` of `N18`, and shares both
-- loops with `s42`. The head size of `Wv` and that of `Wk` and `Wq` are two axes, and `N26` still has the ranges of `N25`.
#guard letters false = ["tw", "t", "twp", "twp", "twp", "tkp", "tkp", "tk", "t", "tk", "tk", "tk", "tkp", "twp", "twp", "tw", "tw",
  "t", "tw", "t", "tw"]
-- With the loops of a reduction kept inside, `N26`, `N25`, `N24` and `N18` differ. `N18` no longer shares `k` with `N19`.
#guard letters true = ["tw", "t", "tpw", "tpw", "tpw", "tkp", "tkp", "tk", "t", "tk", "tk", "tk", "tpk", "twp", "twp", "tw", "tw",
  "t", "tw", "t", "tw"]
#guard inOrder layerBuffers decoder.reverse = (inOrder layerBuffers decoder).reverse

end NormalForm.Examples
