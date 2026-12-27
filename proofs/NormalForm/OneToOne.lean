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

/-! ### Whole-number sums -/

theorem work_of_sums : Statement.work_of_sums := by
  intro ι κ _ r b A
  have step (x x' : ι → ℕ) (k : κ) : b k + ∑ i, A k i * x i = b k + ∑ i, A k i * x' i ↔
      ∑ i, A k i * ((x i : ℤ) - x' i) = 0 := by simp [mul_sub, sub_eq_zero]
  constructor
  · rintro ⟨x, hx, x', hx', ne, same⟩
    refine ⟨fun i => x i - x' i, fun h => ne (funext fun i => ?_), fun i => ?_, fun k => (step x x' k).1 (same k)⟩
    · have := congrFun h i
      simp only [Pi.zero_apply] at this
      omega
    · have := hx i
      have := hx' i
      rw [abs_lt]
      dsimp only
      omega
  · rintro ⟨d, ne, short, same⟩
    have part (i) : ((d i).toNat : ℤ) - (-d i).toNat = d i := by omega
    refine ⟨fun i => (d i).toNat, fun i => ?_, fun i => (-d i).toNat, fun i => ?_, fun h => ne (funext fun i => ?_),
      fun k => (step _ _ k).2 (by simpa only [part] using same k)⟩
    · have := abs_lt.1 (short i)
      dsimp only
      omega
    · have := abs_lt.1 (short i)
      dsimp only
      omega
    · have := congrFun h i
      dsimp only [Pi.zero_apply] at this ⊢
      omega

theorem work_two_weights : Statement.work_two_weights := by
  intro r a b nz
  have sums := work_of_sums (Fin 2) Unit r (fun _ => 0) fun _ => ![a, b]
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, zero_add, Fin.forall_fin_two] at sums
  rw [sums]
  have pos : 0 < a.gcd b := Nat.pos_of_ne_zero fun h => by rw [Int.gcd_eq_zero_iff] at h; tauto
  have one := Int.gcd_ediv_gcd_ediv_gcd pos
  have part {c : ℤ} (h : (a.gcd b : ℤ) ∣ c) : c.natAbs / a.gcd b = (c / a.gcd b).natAbs := by
    rw [Int.natAbs_ediv_of_dvd h, Int.natAbs_natCast]
  rw [part (Int.gcd_dvd_left ..), part (Int.gcd_dvd_right ..)]
  have ha := Int.mul_ediv_cancel' (Int.gcd_dvd_left a b)
  have hb := Int.mul_ediv_cancel' (Int.gcd_dvd_right a b)
  have g0 : (a.gcd b : ℤ) ≠ 0 := by exact_mod_cast pos.ne'
  generalize a / a.gcd b = a' at *
  generalize b / a.gcd b = b' at *
  have shorter {p q : ℤ} {n : ℕ} (dvd : p ∣ q) (zero : q = 0 → p = 0) (h : |q| < n) : p.natAbs < n := by
    by_cases q0 : q = 0
    · simpa [zero q0, q0] using h
    · have := Int.natAbs_le_of_dvd_ne_zero dvd q0
      rw [Int.abs_eq_natAbs] at h
      omega
  constructor
  · rintro ⟨d, ne, ⟨short0, short1⟩, zero⟩
    have e : a' * d 0 + b' * d 1 = 0 := mul_left_cancel₀ g0 (by linear_combination zero () + d 0 * ha + d 1 * hb)
    have some : ¬ (d 0 = 0 ∧ d 1 = 0) := fun h => ne (funext (Fin.forall_fin_two.2 h))
    constructor
    · refine shorter (Int.dvd_of_dvd_mul_right_of_gcd_one (b := a') ⟨-d 1, by linear_combination e⟩
        (by rwa [Int.gcd_comm])) (fun h => ?_) short0
      simpa [h, show d 1 ≠ 0 from fun h1 => some ⟨h, h1⟩] using e
    · refine shorter (Int.dvd_of_dvd_mul_right_of_gcd_one (b := b') ⟨-d 0, by linear_combination e⟩ one)
        (fun h => ?_) short1
      simpa [h, show d 0 ≠ 0 from fun h0 => some ⟨h0, h⟩] using e
  · rintro ⟨short0, short1⟩
    refine ⟨![b', -a'], fun h => ?_, ⟨?_, ?_⟩, fun _ => ?_⟩
    · have h0 : b' = 0 := congrFun h 0
      have h1 : -a' = 0 := congrFun h 1
      simp [h0, neg_eq_zero.1 h1] at one
    · exact (Int.abs_eq_natAbs b').trans_lt (Int.ofNat_lt.2 short0)
    · exact ((abs_neg a').trans (Int.abs_eq_natAbs a')).trans_lt (Int.ofNat_lt.2 short1)
    · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      linear_combination -b' * ha + a' * hb

theorem work_independent : Statement.work_independent := by
  intro ι κ _ b A
  rw [Fintype.linearIndependent_iff]
  simp only [work_of_sums ι κ _ b A, funext_iff, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
  constructor
  · intro no d zero
    by_contra ne
    exact no (fun i => (d i).natAbs + 1) ⟨d, fun h => ne fun i => congrFun h i, fun i => by simp,
      fun k => by simpa [mul_comm] using zero k⟩
  · rintro all r ⟨d, ne, -, zero⟩
    exact ne (funext (all d fun k => by simpa [mul_comm] using zero k))

end NormalForm
