import Mathlib.Data.Set.Function
import Mathlib.Order.Setoid.Basic

/-!
# A reader tied to its writer, and nests that share loops

Both are fixed before anything is written: which trips touch one cell, and which stores have the same outer loops.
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

/-- **Sharing by equal keys has one result.** Each store has the keys of its loops, from the outside in. At each depth the
stores under one loop are a class of a partition. Where stores share a loop only if their keys are the same, and always
if they are, that partition is given by the keys. -/
theorem share_one {S κ : Type} (keys : S → List κ) (shared : ℕ → Setoid S)
    (all : ∀ d a b, shared d a b ↔ (keys a).take d = (keys b).take d) :
    shared = fun d => Setoid.ker fun a => (keys a).take d := funext fun d => Setoid.ext (all d)

/-- What is shared inside is shared outside. -/
theorem share_inside {S κ : Type} (keys : S → List κ) {d e : ℕ} (h : d ≤ e) :
    Setoid.ker (fun a => (keys a).take e) ≤ Setoid.ker fun a => (keys a).take d := fun a b hab => by
  have := congrArg (List.take d) (Setoid.ker_def.1 hab)
  simpa [List.take_take, h] using this

end NormalForm.Core
