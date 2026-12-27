import Mathlib.Data.List.Perm.Basic

/-!
# Nests that share their loops

A kernel often has two stores under one loop, `for i: { for j: A[i, j] = …; for k: B[i, k] = … }`. Written as two nests,
each with a loop over `i` of its own, it is the same computation where neither store reads what the other wrote. This
file says what a body with shared loops is, which nests it holds, and what it is to merge two of its loops. The last part
says that merging until nothing is left to merge has one result, and `Merge` proves it. Nothing in the kernels or in
their normal form reads this file.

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

instance [DecidableEq κ] : DecidablePred (Shared (κ := κ) (α := α)) := go
where
  go : (F : Body κ α) → Decidable F.Shared
    | done => .isTrue trivial
    | store _ rest => go rest
    | loop k inside rest =>
      have := go inside
      have := go rest
      inferInstanceAs (Decidable (k ∉ rest.keys ∧ inside.Shared ∧ rest.Shared))

end Body

/-- A way to share when "the same loop" is a relation `alike` between two nests, and not a key. The nests have one loop
each, and a group is the nests under one loop. Any two nests of a group are alike, and no two groups can become one:
some nest of the first is not alike some nest of the second. -/
def NothingLeftToShare {ν : Type} (alike : ν → ν → Prop) (groups : List (List ν)) : Prop :=
  (∀ g ∈ groups, ∀ a ∈ g, ∀ b ∈ g, alike a b) ∧ groups.Pairwise fun g h => ¬ ∀ a ∈ g, ∀ b ∈ h, alike a b

instance {ν : Type} (alike : ν → ν → Prop) [DecidableRel alike] : DecidablePred (NothingLeftToShare alike) := fun _ =>
  have : DecidableRel fun g h : List ν => ¬ ∀ a ∈ g, ∀ b ∈ h, alike a b := fun _ _ => inferInstance
  inferInstanceAs (Decidable (_ ∧ _))

/-! ## What is proved -/

namespace Statement

/-! ### Sharing every loop has one result

`Body` is a body with shared loops, over any type of keys and any type of stores. -/

/-- **A relation between two nests is not enough.** Let `a` be alike `b`, and `b` alike `c`, but not `a` alike `c`. Then
`{a, b}, {c}` and `{a}, {b, c}` are two ways to share with nothing left to share, and only the first has `a` and `b`
under one loop. So "the same loop" has to be an equivalence, as equal keys are. -/
def relation_two_results : Prop :=
  ∀ (ν : Type) (alike : ν → ν → Prop), (∀ a, alike a a) → (∀ a b, alike a b → alike b a) →
    ∀ a b c, alike a b → alike b c → ¬ alike a c →
      NothingLeftToShare alike [[a, b], [c]] ∧ NothingLeftToShare alike [[a], [b, c]] ∧
        ¬ ∃ g ∈ [[a], [b, c]], a ∈ g ∧ b ∈ g

end Statement

end NormalForm
