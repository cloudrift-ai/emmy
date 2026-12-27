import NormalForm.Parts
import NormalForm.Examples.OneVariable

/-!
# When two trips pass the same arguments

`x` is the coordinate an argument reads. Lean's own kernel decides most of these, one coordinate at a time.
-/

namespace NormalForm.Examples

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

end NormalForm.Examples
