import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.LinearAlgebra.LinearIndependent.Lemmas
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import NormalForm.Work

/-!
# When two trips pass the same arguments

Work repeats exactly when the map from a trip to its arguments is not one-to-one. Two trips differ in some coordinate, and
putting every other coordinate at 0 keeps that difference. This is why the question splits.
-/

namespace NormalForm

variable {ι κ : Type}

theorem repeatsBelow_iff {n : ℕ} {f : κ → ℕ → ℤ} :
    RepeatsBelow n f ↔ ¬ Set.InjOn (fun x k => f k x) (Set.Iio n) := by
  simp only [RepeatsBelow, Set.InjOn, funext_iff, Set.mem_Iio]
  push Not
  exact ⟨fun ⟨x, hx, y, hy, ne, h⟩ => ⟨x, hx, y, hy, h, ne⟩, fun ⟨x, hx, y, hy, h, ne⟩ => ⟨x, hx, y, hy, ne, h⟩⟩

/-! ### The split -/

theorem reads_one : Statement.reads_one := fun _ i f =>
  ⟨fun h => ⟨fun v => f fun _ => v, fun x => h x (fun _ => x i) fun _ hj => by rw [hj]⟩,
    fun ⟨_, hp⟩ _ _ h => by rw [hp, hp, h i rfl]⟩

theorem work_by_coordinates : Statement.work_by_coordinates := by
  classical
  intro ι κ of r f
  constructor
  · rintro ⟨x, hx, x', hx', ne, same⟩
    obtain ⟨i, hi⟩ := Function.ne_iff.1 ne
    exact ⟨fun j => (hx j).pos, i, x i, hx i, x' i, hx' i, hi, fun ⟨k, hk⟩ => by simpa [hk] using same k⟩
  · rintro ⟨pos, i, v, hv, v', hv', ne, same⟩
    have inside {w : ℕ} (hw : w < r i) : Function.update (0 : ι → ℕ) i w ∈ tripsOf r := fun j => by
      by_cases h : j = i
      · subst h; simpa
      · simpa [h] using pos j
    refine ⟨_, inside hv, _, inside hv', fun h => ne (by simpa using congrFun h i), fun k => ?_⟩
    by_cases hk : of k = i
    · simpa [hk] using same ⟨k, hk⟩
    · simp [hk]

/-! ### One coordinate -/

theorem coordinate_by_values : Statement.coordinate_by_values := fun _ n _ => by
  rw [repeatsBelow_iff, List.nodup_map_iff_inj_on List.nodup_range]
  simp [Set.InjOn]

/-- One coordinate is decided by its values below `n`. -/
instance RepeatsBelow.decidable [Fintype κ] (n : ℕ) (f : κ → ℕ → ℤ) : Decidable (RepeatsBelow n f) :=
  decidable_of_iff _ (coordinate_by_values κ n f).symm

/-- So a box is decided, where each argument is an expression of one coordinate: one coordinate after another. -/
instance WorkRepeats.decidable [Fintype ι] [DecidableEq ι] [Fintype κ] (r : ι → ℕ) (args : κ → ι × Formula) :
    Decidable (WorkRepeats (tripsOf r) (formulaArguments args)) :=
  decidable_of_iff _ (work_by_coordinates ι κ (fun k => (args k).1) r fun k x => (args k).2.eval x).symm

end NormalForm
