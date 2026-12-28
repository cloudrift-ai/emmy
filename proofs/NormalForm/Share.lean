import Mathlib.Data.List.Perm.Basic

/-!
# Nests that share their loops

A kernel often has two stores under one loop, `for i: { for j: A[i, j] = …; for k: B[i, k] = … }`. Written as two nests,
each with a loop over `i` of its own, it is the same computation where neither store reads what the other wrote. This
file says what a body with shared loops is and which nests it holds. The last part says that the nests fix the body in
which every loop is shared, and `Merge` proves it. Nothing in the kernels or in their normal form reads this file.

What a loop is and what a store is stay open. A loop is its key, of any type `κ`: two loops are the same loop where
their keys are equal. A store is of any type `α`.
-/

namespace NormalForm

/-- A body is a list of statements, and a statement is a store or a loop with a body of its own. -/
inductive Body (κ α : Type)
  /-- The end of the body. -/
  | done
  /-- A store, and the statements after it. -/
  | store (what : α) (rest : Body κ α)
  /-- A loop with its key and what is inside, and the statements after it. -/
  | loop (key : κ) (inside rest : Body κ α)
deriving DecidableEq

namespace Body

variable {κ α : Type}

/-- The nests of a body: each store, with the keys of the loops around it, outermost first. -/
def nests : Body κ α → List (List κ × α)
  | done => []
  | store a rest => ([], a) :: rest.nests
  | loop k inside rest => inside.nests.map (fun n => (k :: n.1, n.2)) ++ rest.nests

/-- The statements of one body, and then those of another. -/
def then_ : Body κ α → Body κ α → Body κ α
  | done, G => G
  | store a rest, G => store a (rest.then_ G)
  | loop k inside rest, G => loop k inside (rest.then_ G)

/-- The keys of the loops that stand directly in the body. -/
def keys : Body κ α → List κ
  | done => []
  | store _ rest => rest.keys
  | loop k _ rest => k :: rest.keys

/-- Every loop is shared: no two loops that stand in the same body have one key. -/
def Shared : Body κ α → Prop
  | done => True
  | store _ rest => rest.Shared
  | loop k inside rest => k ∉ rest.keys ∧ inside.Shared ∧ rest.Shared

/-- No loop is empty. A loop with nothing inside is in no nest, so the nests do not say whether it is there. -/
def NoEmptyLoop : Body κ α → Prop
  | done => True
  | store _ rest => rest.NoEmptyLoop
  | loop _ inside rest => inside ≠ done ∧ inside.NoEmptyLoop ∧ rest.NoEmptyLoop

/-- The two bodies are one up to the order of the statements in each body: a part of a body may change places with the
part after it, here and inside every loop. -/
inductive Reordered : Body κ α → Body κ α → Prop
  | refl (F : Body κ α) : Reordered F F
  | trans {F G H : Body κ α} : Reordered F G → Reordered G H → Reordered F H
  | swap (F G : Body κ α) : Reordered (F.then_ G) (G.then_ F)
  | store (a : α) {F G : Body κ α} : Reordered F G → Reordered (store a F) (store a G)
  | loop (k : κ) {F G F' G' : Body κ α} : Reordered F G → Reordered F' G' → Reordered (loop k F F') (loop k G G')

end Body

/-! ## What is proved -/

namespace Statement

/-! ### Sharing every loop has one result

`Body` is a body with shared loops, over any type of keys and any type of stores. -/

/-- **The nests fix the shared body.** Two bodies in which every loop is shared, and none is empty, have the same nests
exactly when they are one up to the order of the statements in each body. A nest that is there twice counts twice. -/
def shared_unique : Prop :=
  ∀ (κ α : Type) (F G : Body κ α), F.Shared → G.Shared → F.NoEmptyLoop → G.NoEmptyLoop →
    (F.nests.Perm G.nests ↔ F.Reordered G)

end Statement

end NormalForm
