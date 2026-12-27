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

/-- One step of sharing: two loops with one key that stand in the same body become one loop, which holds what both hold.
The statements `between` them stay. The two may stand anywhere: after a store, after a loop, or inside one. -/
inductive Merge : Body κ α → Body κ α → Prop
  | here (k : κ) (F between G rest : Body κ α) :
      Merge (loop k F (between.then_ (loop k G rest))) (loop k (F.then_ G) (between.then_ rest))
  | afterStore (a : α) {F G : Body κ α} : Merge F G → Merge (store a F) (store a G)
  | afterLoop (k : κ) (inside : Body κ α) {F G : Body κ α} : Merge F G → Merge (loop k inside F) (loop k inside G)
  | inside (k : κ) {F G : Body κ α} (rest : Body κ α) : Merge F G → Merge (loop k F rest) (loop k G rest)

/-- Any number of steps of sharing, one after the other. -/
abbrev Merges : Body κ α → Body κ α → Prop := Relation.ReflTransGen Merge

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

/-- How many loops the body has, at every depth. -/
def loops : Body κ α → ℕ
  | done => 0
  | store _ rest => rest.loops
  | loop _ inside rest => inside.loops + rest.loops + 1

/-- The two bodies are one up to the order of the statements in each body: a part of a body may change places with the
part after it, here and inside every loop. -/
inductive Reordered : Body κ α → Body κ α → Prop
  | refl (F : Body κ α) : Reordered F F
  | trans {F G H : Body κ α} : Reordered F G → Reordered G H → Reordered F H
  | swap (F G : Body κ α) : Reordered (F.then_ G) (G.then_ F)
  | store (a : α) {F G : Body κ α} : Reordered F G → Reordered (store a F) (store a G)
  | loop (k : κ) {F G F' G' : Body κ α} : Reordered F G → Reordered F' G' → Reordered (loop k F F') (loop k G G')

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

/-- A step of sharing keeps the nests: none is lost, none is new, and each has the loops it had in the order it had them.
Read from right to left, splitting a shared loop gives back nests that were there. -/
def merge_nests : Prop := ∀ (κ α : Type) (F G : Body κ α), F.Merge G → F.nests.Perm G.nests

/-- Each step leaves one loop fewer, so merging ends, whatever is merged first. -/
def merge_loops : Prop := ∀ (κ α : Type) (F G : Body κ α), F.Merge G → G.loops + 1 = F.loops

/-- No step is left exactly where no two loops in the same body have one key. -/
def merge_done : Prop := ∀ (κ α : Type) (F : Body κ α), F.Shared ↔ ¬ ∃ G, F.Merge G

/-- **Any order of merging has one result.** From every body, merging reaches one in which every loop is shared, and any
two that it reaches are one up to the order of the statements in each body. -/
def merge_one_result : Prop :=
  ∀ (κ α : Type) (F : Body κ α),
    (∃ G, F.Merges G ∧ G.Shared) ∧ ∀ G H, F.Merges G → F.Merges H → G.Shared → H.Shared → G.Reordered H

/-- **The nests fix the shared body.** Two bodies in which every loop is shared, and none is empty, have the same nests
exactly when they are one up to the order of the statements in each body. A nest that is there twice counts twice. -/
def shared_unique : Prop :=
  ∀ (κ α : Type) (F G : Body κ α), F.Shared → G.Shared → F.NoEmptyLoop → G.NoEmptyLoop →
    (F.nests.Perm G.nests ↔ F.Reordered G)

/-- Every list of nests has such a body. -/
def shared_exists : Prop :=
  ∀ (κ α : Type) (nests : List (List κ × α)), ∃ F : Body κ α, F.Shared ∧ F.NoEmptyLoop ∧ F.nests.Perm nests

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
