import NormalForm.Share

/-!
# Sharing every loop has one result

A step of sharing keeps two things: the nests, and which loops there are, each named by its key and the keys of the
loops around it (`paths`). In a body where every loop is shared these fix it up to order: the first statement of one is
found in the other, and what is inside it and what is after it have the same nests and the same loops again. Where no
loop is empty, the nests alone say which loops there are.
-/

namespace NormalForm

namespace Body

variable {κ α : Type}

/-! ### One body and then another -/

@[simp] theorem then_done : ∀ F : Body κ α, F.then_ done = F
  | done => rfl
  | store _ r => by rw [then_, then_done r]
  | loop _ _ r => by rw [then_, then_done r]

end Body

open Body

/-! ### The theorems -/

theorem relation_two_results : Statement.relation_two_results := by
  intro ν alike refl symm a b c ab bc ac
  have ne : a ≠ b := by rintro rfl; exact ac bc
  have ne' : a ≠ c := by rintro rfl; exact ac (refl a)
  simp [NothingLeftToShare, refl, ab, bc, ac, symm _ _ ab, symm _ _ bc, ne, ne.symm, ne']

end NormalForm
