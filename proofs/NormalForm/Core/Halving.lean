import Mathlib.Order.Monotone.Basic
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The cuts of a loop, found by halving

A loop is cut where a test changes its answer. A long loop has too many trips to run its tests at each. Where every answer changes *one
way* along the loop, two trips with one answer have it at all trips between them. So only a part whose two ends differ is halved.
-/
namespace NormalForm.Core.Halving

/-- The answer of a test goes up along the loop, or down. -/
def OneWay {α : Type*} [Preorder α] (f : ℤ → α) : Prop := Monotone f ∨ Antitone f

/-- **No cut between equal ends,** for many tests at once: two trips where all of them agree. -/
theorem no_cut {ι : Type*} {α : ι → Type*} [∀ i, PartialOrder (α i)] {f : ℤ → ∀ i, α i} (h : ∀ i, OneWay (f · i)) {a t b : ℤ}
    (at_ : a ≤ t) (tb : t ≤ b) (e : f a = f b) : f t = f a := funext fun i => by
  have e : f a i = f b i := congrFun e i
  rcases h i with h | h
  · exact le_antisymm (e ▸ h tb) (h at_)
  · exact le_antisymm (h at_) (e ▸ h tb)

/-- The cuts in the trips `a..=a + n`. A cut is named by the first trip behind it. -/
def cuts {α : Type*} [DecidableEq α] (f : ℤ → α) (a : ℤ) (n : ℕ) : List ℤ :=
  if f a = f (a + n) then [] else if n ≤ 1 then [a + n] else cuts f a (n / 2) ++ cuts f (a + (n / 2 : ℕ)) (n - n / 2)
termination_by n

/-- **Halving finds the cuts,** all of them and nothing else. -/
theorem mem_cuts {ι : Type*} {α : ι → Type*} [∀ i, PartialOrder (α i)] [DecidableEq (∀ i, α i)] {f : ℤ → ∀ i, α i} (h : ∀ i, OneWay (f · i))
    (a : ℤ) (n : ℕ) (t : ℤ) : t ∈ cuts f a n ↔ a < t ∧ t ≤ a + n ∧ f (t - 1) ≠ f t := by
  induction n using Nat.strong_induction_on generalizing a with
  | _ n ih =>
    rw [cuts]; split_ifs with e one
    · refine iff_of_false (by simp) fun ⟨l, r, ne⟩ => ne ?_
      rw [no_cut h (by omega) (by omega) e, no_cut h (by omega) r e]
    · obtain rfl : n = 1 := by
        rcases Nat.le_one_iff_eq_zero_or_eq_one.1 one with rfl | rfl
        · simp at e
        · rfl
      rw [List.mem_singleton]; constructor
      · rintro rfl; refine ⟨by omega, le_rfl, ?_⟩; simpa using e
      · rintro ⟨l, r, _⟩; push_cast at r ⊢; omega
    · rw [List.mem_append, ih _ (by omega), ih _ (by omega)]
      constructor
      · rintro (⟨l, r, ne⟩ | ⟨l, r, ne⟩) <;> exact ⟨by omega, by omega, ne⟩
      · rintro ⟨l, r, ne⟩
        rcases le_or_gt t (a + (n / 2 : ℕ)) with le | gt
        · exact .inl ⟨l, le, ne⟩
        · exact .inr ⟨gt, by omega, ne⟩

/-! ### The tests that change one way -/

theorem OneWay.after {α β : Type*} [Preorder α] [Preorder β] {g : α → β} {f : ℤ → α} (hg : Monotone g ∨ Antitone g) (h : OneWay f) : OneWay (g ∘ f) := by
  rcases hg with hg | hg <;> rcases h with h | h
  · exact .inl (hg.comp h)
  · exact .inr (hg.comp_antitone h)
  · exact .inr (hg.comp_monotone h)
  · exact .inl (hg.comp h)

theorem sum_one_way (p q : ℤ) : OneWay fun t => p * t + q := by
  rcases le_total 0 p with h | h
  · exact .inl fun a b ab => by have := mul_le_mul_of_nonneg_left ab h; dsimp only; omega
  · exact .inr fun a b ab => by have := mul_le_mul_of_nonpos_left ab h; dsimp only; omega

/-- **Two sums compared,** with equal slopes too. That an inner range is empty, or not, is this test on its two ends. -/
theorem less_one_way (p q p' q' : ℤ) : OneWay fun t => p * t + q < p' * t + q' := by
  have : (fun t : ℤ => p * t + q < p' * t + q') = (fun z : ℤ => z < 0) ∘ fun t => (p - p') * t + (q - q') := by
    funext t; simp only [Function.comp, eq_iff_iff]; rw [sub_mul]; constructor <;> intro h <;> linarith
  rw [this]; exact .after (.inr fun a b ab (h : b < 0) => lt_of_le_of_lt ab h) (sum_one_way _ _)

/-- **A quotient that rounds down,** by a number of either sign. -/
theorem floor_one_way (p q d : ℤ) : OneWay fun t => (p * t + q).fdiv d := by
  have pos {d : ℤ} (h : 0 ≤ d) : Monotone fun z : ℤ => z.fdiv d := fun a b ab => by
    simp only [Int.fdiv_eq_ediv_of_nonneg _ h]; exact h.lt_or_eq.elim (fun h => Int.ediv_le_ediv h ab) fun h => by simp [← h]
  refine .after (g := fun z => z.fdiv d) ?_ (sum_one_way p q)
  rcases le_total 0 d with h | h
  · exact .inl (pos h)
  · exact .inr fun a b ab => by simpa only [Int.neg_fdiv_neg] using pos (d := -d) (by omega) (neg_le_neg ab)

/-- **A quotient that drops the fraction,** by a number of either sign. -/
theorem trunc_one_way (p q d : ℤ) : OneWay fun t => (p * t + q).tdiv d := by
  have pos {d : ℤ} (h : 0 < d) : Monotone fun z : ℤ => z.tdiv d := fun a b ab => Int.tdiv_le_tdiv h ab
  refine .after (g := fun z => z.tdiv d) ?_ (sum_one_way p q)
  rcases lt_trichotomy 0 d with h | rfl | h
  · exact .inl (pos h)
  · exact .inl fun a b _ => by simp
  · exact .inr fun a b ab => by simpa only [Int.tdiv_neg, neg_le_neg_iff] using pos (d := -d) (by omega) ab

/-- A remainder is one sum as long as its quotient stays the same. So a loop is cut at the quotient. -/
theorem remainder_a_sum {x d y : ℤ} (h : x.fdiv d = y) : x.fmod d = x - d * y := by
  have := Int.mul_fdiv_add_fmod x d; rw [h] at this; omega

/-- **An equality does not change one way.** `t = 40` holds at one trip in the middle. -/
theorem equal_not : ¬ OneWay fun t : ℤ => t = 40 := by
  rintro (h | h)
  · exact absurd (h (by norm_num : (40 : ℤ) ≤ 41) rfl) (by norm_num)
  · exact absurd (h (by norm_num : (39 : ℤ) ≤ 40) rfl) (by norm_num)
/-- **As two comparisons it is caught.** Where both have the answers of trip `a`, the equality has its answer too. -/
theorem equal_by_two {x y : ℤ → ℤ} {a t : ℤ} (h : (x t < y t) = (x a < y a)) (h' : (y t < x t) = (y a < x a)) : (x t = y t) = (x a = y a) := by
  simp only [eq_iff_iff] at h h' ⊢; omega

-- A comparison, an equality as two, and a quotient, over 80 trips.
#guard cuts (fun t => (decide (t < 18), decide (t < 40), decide (40 < t), t.fdiv (-30))) 0 79 = [1, 18, 31, 40, 41, 61]
-- The equality by itself is missed.
#guard cuts (fun t => decide (t = 40)) 0 79 = []

end NormalForm.Core.Halving
