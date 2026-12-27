import Mathlib.Data.Set.Function

/-!
# A reader tied to its writer

It is fixed before anything is written: which trip stores the cell that another loads.
-/

namespace NormalForm.Core

/-- **A tie is a function, and there is one.** The writer stores no cell twice. Then the reader loads only stored cells
exactly when one function gives the writer's trip for the reader's. It is read as any function on trips is, as a sum
where it is one (`readSum_finds`), and there is one such sum (`sum_unique`). -/
theorem tie {W R C : Type} {write : W → C} {load : R → C} {writes : Set W} {loads : Set R}
    (once : writes.InjOn write) :
    (∀ y ∈ loads, load y ∈ write '' writes) ↔ ∃! f : loads → writes, ∀ y, write (f y) = load y := by
  refine ⟨fun h => ?_, fun ⟨f, h, _⟩ y hy => ⟨f ⟨y, hy⟩, (f ⟨y, hy⟩).2, h ⟨y, hy⟩⟩⟩
  choose f hf eq using h
  exact ⟨fun y => ⟨f y y.2, hf y y.2⟩, fun y => eq y y.2, fun g hg => funext fun y =>
    Subtype.ext (once (g y).2 (hf y y.2) ((hg y).trans (eq y y.2).symm))⟩

end NormalForm.Core
