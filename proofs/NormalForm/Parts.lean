import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FinCases
import NormalForm.Flat
import NormalForm.OneToOne

/-!
# A flat sum of parts that fit is its parts

What is said of the parts of a flat sum rests on one cut (`flat_split`): the sum is the weight of `j` times the flat sum of the parts
up to `j`, plus the flat sum of the parts after `j`, which is at least 0 and below that weight.
-/

namespace NormalForm

variable {ι κ κ' : Type} {m n : ℕ}

/-! ### The cut of a flat sum -/

@[to_additive]
theorem prod_two {M : Type} [CommMonoid M] (f : Fin m → M) (j : Fin m) :
    ∏ i, f i = (∏ i, upTo j f i) * ∏ i, after j f i := by
  have key (q : ℕ) (h : j + 1 + q = m) :
      ∏ i, f i = (∏ i : Fin (j + 1), f (i.castLE j.2)) * ∏ i : Fin q, f ⟨j + 1 + i, by omega⟩ := by
    obtain ⟨j, hj⟩ := j
    dsimp only at h
    subst h
    exact Fin.prod_univ_add f
  exact key _ (Nat.add_sub_of_le j.2)

theorem flatWeight_succ (r : Fin (m + 1) → ℕ) (i : Fin m) : flatWeight r i.succ = flatWeight (fun i => r i.succ) i :=
  Fin.prod_Ioi_succ r i

theorem flatWeight_zero (r : Fin (m + 1) → ℕ) : (flatWeight r 0 : ℤ) = ∏ i : Fin m, (r i.succ : ℤ) := by simp [flatWeight]

/-- A flat sum of parts that are all in their ranges is below the product of the ranges. -/
theorem flat_below : ∀ {m : ℕ} (r : Fin m → ℕ) (y : Fin m → ℤ), (∀ i, 0 ≤ y i ∧ y i < r i) →
    0 ≤ flatSum r y ∧ flatSum r y < ∏ i, (r i : ℤ)
  | 0, _, _, _ => by simp [flatSum]
  | _ + 1, r, y, inside => by
    obtain ⟨low, high⟩ := flat_below (fun i => r i.succ) (fun i => y i.succ) fun i => inside i.succ
    obtain ⟨least, most⟩ := inside 0
    rw [flatSum] at low high ⊢
    rw [Fin.sum_univ_succ, Fin.prod_univ_succ, flatWeight_zero]
    simp only [flatWeight_succ]
    constructor <;> nlinarith

theorem flatWeight_eq (r : Fin m → ℕ) (i : Fin m) : flatWeight r i = ∏ k, if i < k then r k else 1 := by
  rw [← Finset.prod_filter]
  exact Finset.prod_congr (by ext; simp) fun _ _ => rfl

theorem weight_cut (r : Fin m → ℕ) (j : Fin m) : flatWeight r j = ∏ i, after j r i := by
  rw [flatWeight_eq, prod_two _ j, Finset.prod_eq_one, one_mul]
  · exact Finset.prod_congr rfl fun i _ => ite_eq_left (Fin.lt_def.2 (by simp only; omega))
  · exact fun i _ => ite_eq_right (by simp only [Fin.lt_def, Fin.val_castLE]; omega)

theorem flat_weights : Statement.flat_weights := by
  refine fun m r j => ⟨fun i => ?_, fun i => ?_⟩
  · have low := prod_two (fun k => if i.castLE j.2 < k then r k else 1) j
    rw [← flatWeight_eq] at low
    rw [upTo, low, weight_cut r j, flatWeight_eq]
    refine congrArg _ (Finset.prod_congr rfl fun k _ => (ite_eq_left ?_).symm)
    simp only [Fin.lt_def, Fin.val_castLE]
    omega
  · have high := prod_two (fun k => if (⟨j + 1 + i, by omega⟩ : Fin m) < k then r k else 1) j
    rw [← flatWeight_eq] at high
    rw [after, high, Finset.prod_eq_one (f := upTo j _), one_mul, flatWeight_eq]
    · exact Finset.prod_congr rfl fun k _ => by simp only [after, Fin.mk_lt_mk, add_lt_add_iff_left, Fin.val_fin_lt]
    · refine fun k _ => ite_eq_right ?_
      simp only [Fin.lt_def, Fin.val_castLE]
      omega

theorem flat_split (r : Fin m → ℕ) (y : Fin m → ℤ) (j : Fin m) :
    flatSum r y = flatWeight r j * flatSum (upTo j r) (upTo j y) + flatSum (after j r) (after j y) := by
  obtain ⟨low, high⟩ := flat_weights m r j
  rw [flatSum, sum_two _ j, flatSum, flatSum, Finset.mul_sum]
  refine congrArg₂ _ (Finset.sum_congr rfl fun i _ => ?_) (Finset.sum_congr rfl fun i _ => ?_)
  · have := low i
    simp only [upTo] at this ⊢
    rw [← this]
    push_cast
    ring
  · rw [high i]; rfl

theorem fits_upTo {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) : Fits (upTo j r) (upTo j y) :=
  fun i hi => h (i.castLE j.2) hi

theorem inside_after {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) (i) :
    0 ≤ after j y i ∧ after j y i < after j r i := h _ (by simp only; omega)

theorem rest_below {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) :
    0 ≤ flatSum (after j r) (after j y) ∧ flatSum (after j r) (after j y) < flatWeight r j := by
  rw [weight_cut]
  push_cast
  exact flat_below _ _ (inside_after h j)

/-! ### Quotients and remainders -/

theorem flat_ends {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) :
    flatSum r y / flatWeight r j = flatSum (upTo j r) (upTo j y) ∧
      flatSum r y % flatWeight r j = flatSum (after j r) (after j y) :=
  have ⟨low, high⟩ := rest_below h j
  (Int.ediv_emod_unique (low.trans_lt high)).2 ⟨by rw [flat_split r y j, add_comm], low, high⟩

theorem flat_quotient : Statement.flat_quotient := fun _ _ _ j h => ⟨(flat_ends h j).1, fits_upTo h j⟩

theorem flat_remainder : Statement.flat_remainder := fun _ _ _ j h =>
  ⟨(flat_ends h j).2, fun i _ => inside_after h j i⟩

/-- The last weight is 1, and every other holds the last range. -/
theorem flat_last (r : Fin (m + 1) → ℕ) (y : Fin (m + 1) → ℤ) :
    ∃ q, flatSum r y = y (Fin.last m) + r (Fin.last m) * q := by
  have dvd : (r (Fin.last m) : ℤ) ∣ ∑ i : Fin m, (flatWeight r i.castSucc : ℤ) * y i.castSucc :=
    Finset.dvd_sum fun i _ => Dvd.dvd.mul_right
      (Int.natCast_dvd_natCast.2 (Finset.dvd_prod_of_mem r (Finset.mem_Ioi.2 (Fin.castSucc_lt_last i)))) _
  obtain ⟨q, hq⟩ := dvd
  refine ⟨q, ?_⟩
  have one : flatWeight r (Fin.last m) = 1 := by simp [flatWeight, ← Fin.top_eq_last]
  rw [flatSum, Fin.sum_univ_castSucc, hq, one]
  push_cast
  ring

theorem flat_digit : Statement.flat_digit := fun m r y j h low high => by
  rw [(flat_quotient m r y j h).1]
  obtain ⟨q, hq⟩ := flat_last (upTo j r) (upTo j y)
  rw [hq]
  exact (Int.add_mul_emod_self_left ..).trans (Int.emod_eq_of_lt low high)

theorem quotient_of_sum : Statement.quotient_of_sum := fun D a b h =>
  ⟨by rw [add_comm, Int.add_mul_ediv_left _ _ h.ne', add_comm], by rw [add_comm, Int.add_mul_emod_self_left]⟩

end NormalForm
