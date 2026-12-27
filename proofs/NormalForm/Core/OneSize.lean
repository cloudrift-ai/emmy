import NormalForm.OnRange
import NormalForm.Straight

/-!
# Numbers that are functions of a size

Each number of a description with a size in it is a function of the size. The form of a function with no size is the one
way to write such a number. The sizes start at 1, so a number is read at `N + 1` for each `N` from 0 on.
-/

namespace NormalForm.Core

/-- **Two numbers are equal at every size exactly when their forms are the same.** -/
theorem same_sizes {f g : ℕ → ℤ} {F G : Form} (hF : FormOf (fun N => f (N + 1)) F) (hG : FormOf (fun N => g (N + 1)) G) :
    (∀ N ≥ 1, f N = g N) ↔ F = G := by
  constructor
  · intro h
    exact hF.unique (by simpa only [h _ (Nat.le_add_left 1 _)] using hG)
  · rintro rfl N hN
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
    exact (form_says _ _ hF k).symm.trans (form_says _ _ hG k)

/-- **Equal at all large sizes is less than equal.** `N` and `max(N, 3)` differ at 1 and 2. They are two numbers and have
two forms. -/
example : (Formula.add .var (.lit 1)).form ≠ (Formula.max (.add .var (.lit 1)) (.lit 3)).form := by decide +kernel

end NormalForm.Core
