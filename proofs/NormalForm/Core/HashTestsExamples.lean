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

/-! ### Loaded whole numbers -/

/-- A loaded whole number in 64 draws of up to 40 bits, with either sign. -/
abbrev Whole := Fin 64 → ℤ
def loaded (b : Buffer) (place : List ℤ) : Whole := fun k => mix (6000 + k) ((b : ℚ) :: place.map Int.cast) % 2 ^ 40 - 2 ^ 39
def number (n : ℤ) : Whole := fun _ => n
/-- A load at a loaded place: the place in every draw is in its hash. A place that is known is the same number in each. -/
def gather (b : Buffer) (place : List Whole) : Word := word 7000 ((b : ℚ) :: place.flatMap fun i => (List.ofFn i).map Int.cast)
def p := loaded 0 [0]  def q := loaded 0 [1]

-- `X[i % 1, i // 1]` is `X[0, i]`, with `i` loaded.
#guard gather 1 [rest p 1, quot p 1] = gather 1 [number 0, p] ∧ gather 1 [number 0, p] ≠ gather 1 [number 0, q]
-- **Two divisors,** in either order, and digits of a digit.
#guard quot (quot p 2) 3 = quot (quot p 3) 2 ∧ quot (quot p 2) 2 = quot p 4 ∧ quot (rest p 4) 2 = rest (quot p 2) 2
-- A digit built up again, and a multiple of the divisor beside the operand.
#guard number 4 * quot p 4 + number 2 * rest (quot p 2) 2 + rest p 2 = p ∧ quot (p + number 4 * q) 4 = quot p 4 + q
-- Other computations stay apart. A quotient that rounds toward zero is another one below 0.
#guard quot p 2 ≠ quot p 4 ∧ quot (p + number 1) 4 ≠ quot p 4 ∧ (fun k => (p k).tdiv 4) ≠ quot p 4
-- **Why many draws:** `i % 2` and `j % 2` are two values. Of 64 draws they agree in about half, so one draw would join them.
#guard rest p 2 ≠ rest q 2 ∧ 20 ≤ ((List.finRange 64).filter fun k => rest p 2 k = rest q 2 k).length
-- **A comparison is not done in each draw.** There `p > 0` is 1 in some and 0 in others, which is neither side of a choice.
#guard let m : Whole := fun k => if 0 < p k then 1 else 0; m ≠ number 1 ∧ m ≠ number 0

end NormalForm.Core.Hash
