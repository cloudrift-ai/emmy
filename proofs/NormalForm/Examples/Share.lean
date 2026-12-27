import Mathlib.Data.Fin.VecNotation
import NormalForm.Merge

/-!
# Nests that share their loops

A key and a store are names here, and `apart` gives each nest loops of its own.
-/

namespace NormalForm.Examples

/-- `for i: { A; B }` -/
def oneLoop : Body String String := .loop "i" (.store "A" (.store "B" .done)) .done

/-- `for i: { for j: { A; C }; for k: { B } }` -/
def threeNests : Body String String :=
  .loop "i" (.loop "j" (.store "A" (.store "C" .done)) (.loop "k" (.store "B" .done) .done)) .done

/-- `for i: { … }` with these stores. -/
def storesUnder (stores : List String) : Body String String := .loop "i" (stores.foldr .store .done) .done

-- An empty loop is in no nest: this body and the body with no statement have the same nests, and every loop shared.
#guard (storesUnder []).Shared ∧ (storesUnder []).nests = [] ∧ storesUnder [] ≠ .done

/-- Three nests of one loop each: nest 0 reads the buffer `X`, nest 1 reads `X` and `Y`, and nest 2 reads `Y`. -/
def reads : Fin 3 → List String := ![["X"], ["X", "Y"], ["Y"]]

/-- "The same loop" as a relation between two nests: some buffer is read by both. -/
def commonBuffer (a b : Fin 3) : Prop := ∃ x ∈ reads a, x ∈ reads b

instance : DecidableRel commonBuffer := fun a b => inferInstanceAs (Decidable (∃ x ∈ reads a, x ∈ reads b))

-- Nest 1 can share its loop with nest 0 or with nest 2, and then nothing is left to share. These are two results.
#guard NothingLeftToShare commonBuffer [[0, 1], [2]] ∧ NothingLeftToShare commonBuffer [[0], [1, 2]]
#guard ¬ NothingLeftToShare commonBuffer [[0, 1, 2]] ∧ ¬ NothingLeftToShare commonBuffer [[0], [1], [2]]

end NormalForm.Examples
