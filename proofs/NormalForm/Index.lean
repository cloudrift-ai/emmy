import Mathlib.Data.List.Induction
import NormalForm.Statements

/-!
# Step 2. An index has one spelling

The proofs of step 2 of `Statements`. The last quotient is zero at every trip but the last, so the other multiples are
fixed without it, and the last trip fixes its own.
-/

namespace NormalForm

/-- One more multiple adds one more quotient. -/
theorem quotients_concat (b : List ℤ) (c : ℤ) (x : ℕ) :
    quotients (b ++ [c]) x = quotients b x + c * ((x / (b.length + 1) : ℕ) : ℤ) := by
  simp [quotients, List.mapIdx_append]

/-- At the first trip every quotient is zero. -/
theorem quotients_zero (b : List ℤ) : quotients b 0 = 0 := by
  induction b using List.reverseRecOn with
  | nil => rfl
  | append_singleton b c ih => simp [quotients_concat, ih]

/-- The last quotient is zero at every trip but the last. -/
theorem quotients_concat_before (b : List ℤ) (c : ℤ) {x : ℕ} (h : x ≤ b.length) :
    quotients (b ++ [c]) x = quotients b x := by
  simp [quotients_concat, Nat.div_eq_of_lt (Nat.lt_succ_of_le h)]

/-- The last quotient is one at the last trip. -/
theorem quotients_concat_last (b : List ℤ) (c : ℤ) :
    quotients (b ++ [c]) (b.length + 1) = quotients b (b.length + 1) + c := by
  simp [quotients_concat]

/-- Every function has multiples that give it at the trips up to `n`. -/
theorem quotients_exist (f : ℕ → ℤ) (n : ℕ) :
    ∃ b : List ℤ, b.length = n ∧ ∀ x ≤ n, f x = f 0 + quotients b x := by
  induction n with
  | zero => exact ⟨[], rfl, fun x hx => by simp [Nat.le_zero.mp hx, quotients_zero]⟩
  | succ n ih =>
      obtain ⟨b, rfl, hb⟩ := ih
      refine ⟨b ++ [f (b.length + 1) - f 0 - quotients b (b.length + 1)], by simp, fun x hx => ?_⟩
      rcases Nat.le_succ_iff.mp hx with h | rfl
      · rw [quotients_concat_before b _ h, hb x h]
      · rw [Nat.succ_eq_add_one, quotients_concat_last]; omega

/-- Multiples that agree at every trip are the same. -/
theorem quotients_injective (n : ℕ) (b d : List ℤ) (hb : b.length = n) (hd : d.length = n)
    (h : ∀ x ≤ n, quotients b x = quotients d x) : b = d := by
  induction n generalizing b d with
  | zero => rw [List.length_eq_zero_iff.mp hb, List.length_eq_zero_iff.mp hd]
  | succ n ih =>
      obtain ⟨b, c, rfl⟩ := List.eq_nil_or_concat' b |>.resolve_left (by rintro rfl; simp at hb)
      obtain ⟨d, e, rfl⟩ := List.eq_nil_or_concat' d |>.resolve_left (by rintro rfl; simp at hd)
      simp only [List.length_append, List.length_singleton, Nat.add_right_cancel_iff] at hb hd
      obtain rfl : b = d := ih b d hb hd fun x hx => by
        have := h x (by omega)
        rwa [quotients_concat_before b c (by omega), quotients_concat_before d e (by omega)] at this
      have := h (b.length + 1) (by omega)
      rw [quotients_concat_last, quotients_concat_last] at this
      rw [add_left_cancel this]

theorem quotients_unique : Statement.quotients_unique := by
  intro N f hN
  obtain ⟨b, hb, hf⟩ := quotients_exist f (N - 1)
  refine ⟨(f 0, b), ⟨hb, fun x hx => hf x (by omega)⟩, ?_⟩
  rintro ⟨c, d⟩ ⟨hd, hg⟩
  -- the constant is the value at the first trip
  obtain rfl : f 0 = c := by simpa [quotients_zero] using hg 0 (by omega)
  rw [quotients_injective (N - 1) d b hd hb fun x hx =>
    add_left_cancel ((hg x (by omega)).symm.trans (hf x hx))]

theorem index_unique : Statement.index_unique := by
  rintro trips ⟨c, b⟩ ⟨d, e⟩ pos hb he h
  obtain ⟨_, _, one⟩ := quotients_unique trips (fun x => c + quotients b x) pos
  have same := (one (c, b) ⟨hb, fun _ _ => rfl⟩).trans (one (d, e) ⟨he, h⟩).symm
  simpa using same

theorem index_exists : Statement.index_exists := fun trips f pos => by
  obtain ⟨⟨c, b⟩, ⟨fits, eq⟩, _⟩ := quotients_unique trips f pos
  exact ⟨⟨c, b⟩, fits, fun x hx => (eq x hx).symm⟩

theorem index_in_opset : Statement.index_in_opset := by
  rintro ⟨c, b⟩ i at_ x hx
  induction b using List.reverseRecOn with
  | nil => simp [Affine.index, Affine.at_, Index.eval, quotients]
  | append_singleton b q ih =>
    simp only [Affine.index, Affine.at_] at ih ⊢
    simp [List.zipIdx_append, Index.eval, ih, hx, quotients_concat, add_assoc]

end NormalForm
