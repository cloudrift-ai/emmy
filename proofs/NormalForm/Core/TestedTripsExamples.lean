import Mathlib.Algebra.MvPolynomial.Monad
import NormalForm.Core.FreeTripsExamples
import NormalForm.Core.TestedTrips

/-!
# One row, spelled two ways

The two pairs that the laws of `Core/TestedTrips` bring together, each at every size, and what goes wrong without a condition.
-/
namespace NormalForm.Core.FreeTrips
open Hash MvPolynomial
open _root_.Function (update)

/-- `i == c`, for the coordinate `i` and any index `c`. -/
noncomputable def row (c : MvPolynomial ℕ ℤ) : MvPolynomial ℕ ℤ := 1 - (X 0 - c) ^ 2
theorem row_holds (c : MvPolynomial ℕ ℤ) (e : Trips) : 0 < polynomials.at_ (row c) e ↔ e 0 = eval e c := by
  simp only [row, at_eq, map_sub, map_one, map_pow, eval_X]
  constructor
  · intro h; by_contra ne
    have : 0 < (e 0 - eval e c) ^ 2 := by have := sub_ne_zero.2 ne; positivity
    omega
  · intro h; simp [h]
/-- `for i in 0..N: for j in 0..M: O[i, j] = t ? X[at, j] : 0`. The coordinates are the names 0 and 1, and `N` and `M` are 2 and 3. -/
noncomputable def one_row (t at_ : MvPolynomial ℕ ℤ) : List (Stored (MvPolynomial ℕ ℤ) ℕ) := [⟨1, [2, 3], .choose t (.load 0 [at_, X 1]) (.lit 0)⟩]
def named (e : Trips) (a : ℕ) : ℕ := (e a).toNat

/-- **Under `i == c`, `X[i, j]` is `X[c, j]`,** at every size. -/
example (c : ℤ) (e : Trips) : cells polynomials (named e) e (one_row (row (C c)) (X 0)) = cells polynomials (named e) e (one_row (row (C c)) (C c)) := by
  suffices w : Written polynomials named .univ (one_row (row (C c)) (X 0)) (one_row (row (C c)) (C c)) from written_cells polynomials w (Set.mem_univ e)
  refine .cons ⟨rfl, rfl, ?_⟩ .nil
  rintro s s' - f -
  have := pinned put (F := polynomials) (t := row (C c)) (q := C c) (a := 0) (x := .load 0 [X 0, X 1]) (y := .lit 0) trivial
    (fun h => (row_holds (C c) f).1 h) s
  rw [this]
  simp [Body.put, put]
/-- **The last row is `i == N - 1`, or `N - 2 < i`,** at every size `N`. -/
example (at_ : MvPolynomial ℕ ℤ) (e : Trips) :
    cells polynomials (named e) e (one_row (X 0 - (X 2 - 2)) at_) = cells polynomials (named e) e (one_row (row (X 2 - 1)) at_) := by
  suffices w : Written polynomials named .univ (one_row (X 0 - (X 2 - 2)) at_) (one_row (row (X 2 - 1)) at_) from written_cells polynomials w (Set.mem_univ e)
  refine .cons ⟨rfl, rfl, ?_⟩ .nil
  refine alike_choose ?_ (fun _ _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl)
  rintro _ ⟨e, -, p, hp, rfl⟩
  obtain ⟨i, _, hi, hq, rfl⟩ := List.forall₂_cons_right_iff.1 hp
  obtain ⟨j, _, hj, hr, rfl⟩ := List.forall₂_cons_right_iff.1 hq
  obtain rfl := List.forall₂_nil_right_iff.1 hr
  rw [row_holds]
  have two : constantCoeff (2 : MvPolynomial ℕ ℤ) = 2 := map_ofNat _ 2
  simp [named] at hi ⊢
  omega
/-- **With the number in the whole difference `i == c ? X[c] : X[i]` has the key of `X[i]`,** and with it in the first arm alone it has not: the arm
reads no `i`, and stays as it is. -/
example (c : ℤ) (one none t : MvPolynomial ℕ ℤ) (ν : ℕ → ℕ) : let x : B := .load 0 [C c]; let y : B := .load 0 [X 0]
    (Body.add y (.mul (.flag one none t) ((x.less y).put put 0 (C c)))).key polynomials ν = y.key polynomials ν ∧ x.put put 0 (C c) = x := by
  have lit (q : ℚ) (m : NormalForm.Terms.Meaning) : symbols.times (q • 1) m = q • m :=
    (symbols.times_scale q symbols.one m).trans (congrArg (q • ·) (symbols.times_one m))
  have nought (m : NormalForm.Terms.Meaning) : symbols.times m 0 = 0 := by rw [symbols.times_comm]; simpa using lit 0 m
  refine ⟨?_, by simp [Body.put, put]⟩
  have : ((Body.less (.load 0 [C c]) (.load 0 [X 0]) : B).put put 0 (C c)).key polynomials ν = 0 := by
    simp only [Body.less, Body.put, Body.key, lit]; simp [put]
  exact (congrArg (fun d => Body.key polynomials ν (.load 0 [X 0]) + symbols.times _ d) this).trans (by rw [nought, add_zero])

/-! ### What goes wrong without a condition -/

/-- **A test is told by its trips inside the range alone.** `7 < i` is `i == 8` over nine trips, and not over ten. So a value that was spelled for one
range can not be read in another, as a step of a recurrence that is read past its end. -/
example : Side.spell 0 9 (false, .less 8) = (true, .is 8) ∧ Side.spell 0 9 (true, .less 8) = (false, .is 8) ∧
    Side.spell 0 10 (true, .less 8) = (true, .less 8) := by decide
/-- Over two trips one test has two spellings, and both are right. -/
example : Side.spell 0 2 (false, .is 0) = (false, .is 0) ∧ Side.spell 0 2 (true, .is 1) = (true, .is 1) := by decide

/-- What a polynomial reads with another put in. -/
theorem put_vars (a : ℕ) (q p : MvPolynomial ℕ ℤ) : polynomials.reads (put.put a q p) ⊆ polynomials.reads p ∪ polynomials.reads q := by
  intro b hb
  obtain ⟨c, hc, h⟩ := mem_vars_aeval _ _ hb
  by_cases e : c = a
  · subst e; rw [Function.update_self] at h; exact .inr h
  · rw [Function.update_of_ne e, vars_X, Finset.mem_singleton] at h; exact .inl (h ▸ hc)
/-- **So a number keeps every number of a loop right.** -/
example (a : ℕ) (c : ℤ) (ν : ℕ → ℕ) (x : B) : x.Right polynomials ν → (x.put put a (C c)).Right polynomials ν :=
  put_right put (put_vars a (C c)) (by simp [-eq_intCast]) x

/-- **The trip of another loop does not.** `a == b ? (the sum over two trips c of X[a]) : 0`, stored at each `a` and `b`, which are 0 and 1. The loop
`c` may have the number of `b`, since it does not read it. -/
noncomputable def shared (i : ℕ) : B := .choose (row (X 1)) (sum 2 2 (.load 0 [X i])) (.lit 0)
def numbered (a : ℕ) : ℕ := if a = 2 then 1 else a
example : (shared 0).Right polynomials numbered := by simp [shared, sum, Body.Right, Body.reads, numbered]
/-- With `b` in the place of `a` the value is right, and its number is not: it has the key of the sum of `X[c]`, -/
example : (shared 1).key polynomials numbered = (shared 2).key polynomials numbered ∧ ¬(shared 1).Right polynomials numbered := by
  constructor <;> simp [shared, sum, Body.key, Body.Right, Body.reads, numbered]
/-- and that is another value, at the cell 1, 1. -/
example : (shared 1).value polynomials (fun _ => 1) ≠ (shared 2).value polynomials (fun _ => 1) := fun h => by
  have := congrArg (on fun c => c.place.headD 0) h
  norm_num [shared, row, sum, Body.value, Fold.value, total, Multiset.range_succ, update] at this

/-- **The number goes in for the coordinate, and not for a loop that has its number.** `i == 1 ? (the sum over two trips c of X[c]) : 0`, where `i` is 0
and the loop `c` has the number 0 too, since it does not read `i`. In the finished key the two look alike, and to put 1 for both is wrong. -/
noncomputable def inner (i : MvPolynomial ℕ ℤ) : B := .choose (row 1) (sum 2 2 (.load 0 [i])) (.lit 0)
example : let ν (a : ℕ) := if a = 2 then 0 else a
    (inner (X 2)).Right polynomials ν ∧ (inner (X 2)).key polynomials ν = (Body.choose (row 1) (sum 2 0 (.load 0 [X 0])) (.lit 0) : B).key polynomials ν := by
  constructor <;> simp [inner, sum, Body.key, Body.Right, Body.reads]
example : (inner (X 2)).value polynomials (fun _ => 1) ≠ (inner 1).value polynomials (fun _ => 1) := fun h => by
  have := congrArg (on fun c => c.place.headD 0) h
  norm_num [inner, row, sum, Body.value, Fold.value, total, Multiset.range_succ, update] at this

end NormalForm.Core.FreeTrips
