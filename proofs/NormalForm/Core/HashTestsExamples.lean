import NormalForm.Core.HashExamples
import NormalForm.Core.HashTests

/-!
# Runs of kernels with tests on loaded values

In the model with numbers. The hashes are the same in every run. A run draws the whole numbers and the answers to other tests.
-/

namespace NormalForm.Core.Hash

/-- Whole numbers from -3 to 4, so that small thresholds are met on both sides. Another test is a coin made of both hashes. -/
def drawn (k : ℕ) : Run Word where
  hashes := model
  whole c := mix (2000 + k) ((c.buffer : ℚ) :: c.place.map Int.cast) % 8 - 3
  other is u v := match is with
    | .equal => mix (3000 + k) [mix 1 (list u) + mix 1 (list v)] % 2 = 0
    | .less => mix (4000 + k) (list u ++ list v) % 2 = 0
    | .most => mix (5000 + k) (list u ++ list v) % 2 = 0
  swap u v := by simp only [add_comm]
/-- One fingerprint in each of 12 runs. -/
def agree (s t : Gated) : Bool := ((List.range 12).map drawn).all fun R => list (R.value s).1 = list (R.value t).1

def at_ (b : Buffer) (i : ℤ := 0) : Gated := .plain (.leaf ⟨b, [i]⟩)
instance (n : ℕ) : OfNat Gated n := ⟨.plain (.lit n)⟩
instance : Add Gated := ⟨fun x y => .apply (.add (.leaf 0) (.leaf 1)) ![x, y]⟩
instance : Sub Gated := ⟨fun x y => .apply (.sub (.leaf 0) (.leaf 1)) ![x, y]⟩
instance : Mul Gated := ⟨.times⟩
def x := at_ 0  def y := at_ 1  def z := at_ 2
def a := at_ 3  def b := at_ 4  def c := at_ 5

-- **Tests that are related.** `x < 1 ? a : x < 2 ? b : c` and `x < 2 ? (x < 1 ? a : b) : c`. Computed from one number they are one.
-- With a coin for each test, as for other values, a run has `x < 1` without `x < 2`, and they are two.
#guard [true, false].map (fun w => agree (.choose w .less x 1 a (.choose w .less x 2 b c))
  (.choose w .less x 2 (.choose w .less x 1 a b) c)) = [true, false]
-- **A computed value that is tested.** `x + 1 < y + 2` is `x < y + 1`, and `y + x < 1` is `x + y < 1` in both kinds.
#guard [true, false].map (fun w => agree (.choose w .less (x + 1) (y + 2) a b) (.choose w .less x (y + 1) a b)) = [true, false]
#guard [true, false].all fun w => agree (.choose w .less (y + x) 1 a b) (.choose w .less (x + y) 1 a b)
-- **A NaN.** `x < y ? a : b` is `y <= x ? b : a` for whole numbers alone.
#guard [true, false].map (fun w => agree (.choose w .less x y a b) (.choose w .most y x b a)) = [true, false]
-- `x == y` is `y == x`. Where the sides differ by distribution, which rounds, two tests stay two. Whole numbers do not round.
#guard agree (.choose false .equal x y a b) (.choose false .equal y x a b)
#guard [true, false].map (fun w => agree (.choose w .less (x * (y + z)) c a b) (.choose w .less (x * y + x * z) c a b)) = [true, false]
-- A test on what a choice gives.
#guard agree (.choose true .less (.choose true .less x y x y) 1 a b)
  (.choose true .less x y (.choose true .less x 1 a b) (.choose true .less y 1 a b))

/-- `sum over i in 0..4 of (I[i] < 1 ? X[i] : Y[i])`: one run answers a test for each trip. -/
def masked (l : List ℤ) (f : ℤ → Gated) : Gated := (l.map f).foldl (· + ·) 0
#guard agree (masked [0, 1, 2, 3] fun i => .choose true .less (at_ 0 i) 1 (at_ 1 i) (at_ 2 i))
  (masked [3, 2, 1, 0] fun i => .choose true .less (at_ 0 i) 1 (at_ 1 i) 0 + .choose true .most 1 (at_ 0 i) (at_ 2 i) 0)
#guard !agree (masked [0, 1, 2, 3] fun i => .choose true .less (at_ 0 i) 1 (at_ 1 i) (at_ 2 i))
  (masked [0, 1, 2, 3] fun i => .choose true .less (at_ 0 i) 2 (at_ 1 i) (at_ 2 i))
-- **A miss.** `x == 3` is met in some run, and `x == 1000` in none. Then the choice and its other side have one fingerprint.
#guard [3, 1000].map (fun n => agree (.choose true .equal x (.plain (.lit n)) a b) b) = [false, true]

/-! ### The arm that no run takes -/

/-- A comparison as a value of its own, made of the hashes of its sides. For `x == y` it does not see the order. -/
def flagged (w : Bool) (is : Compare) (u v : Word) : Word :=
  word (6000 + (if w then 10 else 0) + match is with | .less => 0 | .most => 1 | .equal => 2)
    (match is with | .equal => [mix 1 (list u) + mix 1 (list v)] | _ => list u ++ list v)
def second (t : Gated) : List ℚ := list (t.second model flagged)
/-- The values of the arms that a run does not take. -/
def Run.left (R : Run Word) : Gated → List Word
  | .plain _ => []
  | .apply (n := n) _ parts => (List.finRange n).flatMap fun i => R.left (parts i)
  | .choose w is x y a b => R.left x ++ R.left y ++ R.left a ++ R.left b ++
      [if R.answer w is (R.value x) (R.value y) then (R.value b).1 else (R.value a).1]
/-- Two kernels, by what each cell stores: one value at each cell, and one set of arms not taken, in each of 12 runs. -/
def oneSet (K L : List Gated) : Bool := ((List.range 12).map drawn).all fun R =>
  let key (K : List Gated) := (K.map fun t => list (R.value t).1, ((K.flatMap R.left).map list).dedup)
  (key K).1 = (key L).1 ∧ (key K).2.Perm (key L).2
/-- Tests that hold in every run. -/
def p (a b : Gated) : Gated := .choose true .less x 100 a b
def q (a b : Gated) : Gated := .choose true .less y 100 a b

-- **The fault:** no run tells `p ? a : b` from `a`. The arms not taken do, as a set, and so does the second hash.
#guard agree (p a b) a ∧ !oneSet [p a b] [a] ∧ second (p a b) ≠ second a
/-- **The set is refuted:** kernels that it joins, by what each cell stores. No renaming makes a pair one (`Core/WalkChoicesExamples`). -/
def joinedBySet : List (String × List Gated × List Gated) := [
  ("which choice an arm is of", [p a b, q c z, a * b], [p a z, q c b, a * b]),
  ("where a choice is used", [p a b * c, a], [a * c, p a b]),
  ("which test a choice has", [p a b], [.choose true .less x 200 a b])]
#guard joinedBySet.all fun (_, K, L) => oneSet K L ∧ K.map second ≠ L.map second
/-- The larger of two numbers, and a number so small that no run draws less. -/
def larger (x y : Gated) : Gated := .apply (.max (.leaf 0) (.leaf 1)) ![x, y]
def small : Gated := .plain (.lit (-100000))
/-- A loaded mask, a load of a narrower type, and the rounding to that type, as an operation that no law knows. -/
def mask := at_ 6  def h := at_ 7
def narrow (x : Gated) : Gated := .apply (.call (.other 16) (.leaf 0)) ![x]
/-- Kernels that a second hash joins if it is built in another way. -/
def joinedOtherwise : List (String × List Gated × List Gated) := [
  ("the side of a test is no number that was drawn", [.choose true .less (larger x small) (.plain (.lit (-200000))) a b],
    [.choose true .less x (.plain (.lit (-200000))) a b]),
  ("a number that is tested is no flag", [p b (x.when a b)], [p b (b + x * (a - b))]),
  ("the opposite of a comparison that a NaN fails", [p c (.choose false .most a b c z)], [p c (.choose false .less b a z c)]),
  ("the maximum of numbers that were drawn is drawn", [.choose true .less (larger x y) (.plain (.lit 100000)) a b], [a]),
  ("a mask is not drawn", [mask.when a b], [a]),
  ("a choice has the type of both its arms", [narrow (p h a)], [p h a])]
#guard joinedOtherwise.all fun (_, K, L) => K.map second ≠ L.map second
-- No run tells the first four apart, since `p` hides the second and the third. A mask is one arm in some runs, and there are no types here.
#guard (joinedOtherwise.take 4).all fun (_, K, L) => (K.zip L).all fun (s, t) => agree s t
/-- **The laws of a choice that the second hash has.** Each pair has one, with no step ahead of it. -/
def oneAtOnce : List (String × Gated × Gated) := [
  ("equal arms", p a a, a),
  ("a term that both arms share", p (a + c) (b + c), p a b + c),
  ("a test as a value", p a 0, p 1 0 * a),
  ("a test in a test", p (q a b) b, p 1 0 * q 1 0 * (a - b) + b),
  ("a comparison and its opposite", .choose true .less x y a b, .choose true .most y x b a)]
#guard oneAtOnce.all fun (_, s, t) => agree s t ∧ second s = second t
/-- **What the second hash costs:** values that are one in every run and have two of them. The step that writes choices makes each pair one
body. -/
def oneWritten : List (String × Gated × Gated) := [
  ("a factor that both arms share", p (a * c) (b * c), p a b * c),
  ("a test under itself", p a (p b c), p a c),
  ("two stores under opposite tests", p (p a c) b, p a b)]
/-- Such values that no step makes one. -/
def leftApart : List (String × Gated × Gated) := [
  ("a row that cannot be", .choose true .less x 1 a (.choose true .less x 2 b c), .choose true .less x 2 (.choose true .less x 1 a b) c),
  ("a test that always holds", .choose true .less 1 2 a b, a),
  ("one comparison spelled in two ways", .choose true .less (x + 1) (y + 2) a b, .choose true .less x (y + 1) a b)]
#guard (oneWritten ++ leftApart).all fun (_, s, t) => agree s t ∧ second s ≠ second t
-- **Two stores under opposite tests,** in either order, against one store of `p ? a : b`. `c` is what the cell held.
#guard [[(p 1 0, a), (1 - p 1 0, b)], [(1 - p 1 0, b), (p 1 0, a)]].all fun l => agree (held c l) (p a b) ∧ second (held c l) ≠ second (p a b)
#guard second (.choose false .equal x y a b) = second (.choose false .equal y x a b)

/-! ### A test as a value, a store under a test, and a named size -/

-- **A comparison as a value:** `m = x > 0; y = m * a`. As a test it is the comparison, and its opposite is `1 - m`.
def m : Gated := flag true .less 0 x
#guard agree (m * a) (.choose true .less 0 x a 0) ∧ agree (m.when a b) (.choose true .less 0 x a b)
#guard agree ((1 - m).when a b) (.choose true .most x 0 a b)
-- **Stores under tests,** in either order. With one store the cell keeps what it held where the test fails.
#guard [[(m, a), (1 - m, b)], [(1 - m, b), (m, a)]].all fun l => agree (held c l) (.choose true .less 0 x a b)
#guard [c, 0].map (fun old => agree (held c [(m, a)]) (.choose true .less 0 x a old)) = [true, false]
-- Where two stores hold in one row, their order says something. Such a kernel is refused.
#guard !agree (held c [(m, a), (1, b)]) (held c [(1, b), (m, a)])

-- **A named size.** Loop 0 is at a line, and `N` is name 1.
def line (i : Line) (e : Index) : Option (Line × ℕ) := far [(0, i), (1, (1, 0))] e
def i : Index := .axis 0  def N : Index := .axis 1
-- `0..N` runs the trips 0, 1, N - 2 and N - 1. `N - 3..N` runs all three.
#guard ends 2 (0, 0) (1, 0) = some [(0, 0), (0, 1), (1, -2), (1, -1)] ∧ ends 2 (1, -3) (1, 0) = some [(1, -3), (1, -2), (1, -1)]
-- `X[N - 1 - i]`, and `X[min(i, N - 3)]`, which is `X[i]` at the first two trips. **So the last trips have to run.**
def cells (e : Index) : List (Option Line) := (ends 2 (0, 0) (1, 0)).get!.map fun t => (line t e).map (·.1)
#guard cells (.sub (.sub N 1) i) = [some (1, -1), some (1, -2), some (0, 1), some (0, 0)]
#guard cells (.min i (.sub N 3)) = [some (0, 0), some (0, 1), some (1, -3), some (1, -3)]
-- **A miss.** `min(N, 3) - 1` is 2 from size 3 on. At the sizes 1 and 2 it is another cell.
#guard line (0, 0) (.sub (.min N 3) 1) = some ((0, 2), 3) ∧ line (0, 0) 2 = some ((0, 2), 0)
#guard [1, 2, 3, 4].map (fun n => (Index.sub (.min N 3) 1).eval [(1, n)]) = [some 0, some 1, some 2, some 2]
-- **Refused:** `N / 2`. For `N = 2 * n + r` it is a line in `n`, one for each `r`.
#guard line (0, 0) (.div N 2) = none
#guard [0, 1].map (fun r => far [(1, (2, r))] (.div (.add N 1) 2)) = [some ((1, 0), 0), some ((1, 1), 0)]

end NormalForm.Core.Hash
