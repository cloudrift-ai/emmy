import NormalForm.OnRange
import NormalForm.Straight

/-!
# Numbers that are functions of a size

Each number of a description with a size in it is a function of the size. The old form of a function with no size is the
one way to write such a number. These are the two things to know about it.
-/

namespace NormalForm.Core

/-- **Equal from a least size on is less than equal.** `N` and `max(N, 3)` are the same number from size 3 on and have two
forms. Read from size 3, as functions of how much larger the size is, they have one. -/
example : let a := Formula.var; let b := Formula.var.max (.lit 3)
    a.form ≠ b.form ∧ (Formula.add .var (.lit 3)).form = (Formula.max (.add .var (.lit 3)) (.lit 3)).form := by
  decide +kernel

/-- **So the least size is part of the question.** Two numbers are equal from `least` on exactly when their forms, read
from there, are the same. -/
theorem same_from {f g : ℕ → ℤ} {F G : Form} (least : ℕ) (hF : FormOf (fun k => f (least + k)) F)
    (hG : FormOf (fun k => g (least + k)) G) : (∀ N ≥ least, f N = g N) ↔ F = G := by
  constructor
  · intro h
    exact hF.unique (by simpa only [h _ (Nat.le_add_right least _)] using hG)
  · rintro rfl N hN
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hN
    exact (form_says _ _ hF k).symm.trans (form_says _ _ hG k)

end NormalForm.Core
