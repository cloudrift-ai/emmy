import Mathlib.Data.Fin.VecNotation
import NormalForm.Merge

/-!
# Nests that share their loops

A key and a store are names here, and `apart` gives each nest loops of its own.
-/

namespace NormalForm.Examples

/-- `for i: { A }; for i: { B }` -/
def twoLoops : Body String String := apart [(["i"], "A"), (["i"], "B")]

/-- `for i: { A; B }` -/
def oneLoop : Body String String := .loop "i" (.store "A" (.store "B" .done)) .done

example : twoLoops.Merge oneLoop := .here "i" _ .done _ .done
#guard oneLoop.Shared ∧ ¬ twoLoops.Shared ∧ oneLoop.nests = twoLoops.nests

/-- `for i: { for j: { A; C }; for k: { B } }` -/
def threeNests : Body String String :=
  .loop "i" (.loop "j" (.store "A" (.store "C" .done)) (.loop "k" (.store "B" .done) .done)) .done

-- First the loops over `i`, one after the other, and then the two over `j` inside.
example : (apart [(["i", "j"], "A"), (["i", "k"], "B"), (["i", "j"], "C")]).Merges threeNests :=
  .head (.here "i" _ .done _ _) (.head (.here "i" _ .done _ .done)
    (.single (.inside "i" _ (.here "j" _ (.loop "k" (.store "B" .done) .done) _ .done))))
#guard threeNests.Shared
#guard threeNests.nests.Perm [(["i", "j"], "A"), (["i", "k"], "B"), (["i", "j"], "C")]

-- `for i: { for k: { A } }; for j: { for k: { B } }`: the outer keys differ, so nothing is shared, the loops over `k`
-- neither, since they do not stand in the same body.
#guard (apart [(["i", "k"], "A"), (["j", "k"], "B")]).Shared

-- `for i: { A }; for j: { for i: { B } }`: the loops over `i` stand at different depths, and stay apart. So do a loop
-- and one inside it, `for i: { A; for i: { B } }`.
#guard (apart [(["i"], "A"), (["j", "i"], "B")]).Shared
#guard (.loop "i" (.store "A" (.loop "i" (.store "B" .done) .done)) .done : Body String String).Shared

/-- `for i: { A }; for i: { B }; for i: { C }` -/
def threeLoops : Body String String := apart [(["i"], "A"), (["i"], "B"), (["i"], "C")]

/-- `for i: { … }` with these stores. -/
def storesUnder (stores : List String) : Body String String := .loop "i" (stores.foldr .store .done) .done

-- The order of the stores in a loop has to be free: it tells which loops were merged first.
example : threeLoops.Merges (storesUnder ["A", "B", "C"]) :=
  .head (.here "i" _ .done _ _) (.single (.here "i" _ .done _ .done))
example : threeLoops.Merges (storesUnder ["A", "C", "B"]) :=
  .head (.here "i" _ (.loop "i" (.store "B" .done) .done) _ .done) (.single (.here "i" _ .done _ .done))
#guard (storesUnder ["A", "B", "C"]).Shared ∧ (storesUnder ["A", "C", "B"]).Shared
#guard storesUnder ["A", "B", "C"] ≠ storesUnder ["A", "C", "B"]

-- A nest that is there twice stays there twice.
example : (apart [(["i"], "A"), (["i"], "A")]).Merge (storesUnder ["A", "A"]) := .here "i" _ .done _ .done
#guard ¬ (storesUnder ["A", "A"]).nests.Perm (storesUnder ["A"]).nests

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
