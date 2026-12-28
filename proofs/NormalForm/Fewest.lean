import Mathlib.Data.Set.Finite.Lemmas
import NormalForm.Axes
import NormalForm.ShareLevels

/-!
# The loop trees of a kernel, and which of them are legal

`ShareLevels` takes the order of the loops in a nest as given. Here any order is taken, for all nests at once. Two
loops with the same ends may be one, whether an index ties them or not. `Axes` is the case where only tied loops have the same
ends.

A loop is named by its axis, as in `Axes`, so tied loops have one name. No loop is cut to fit another nest.
-/

namespace NormalForm

variable {α β ρ ν : Type}

/-- The nests of a kernel before their loops have an order. `ends outer x` are the two ends of the loop `x` when the loops
`outer` stand around it: an end that reads one of them says at which depth. `loads` compares the trips of each load of a
stored cell, once the loops have an order. -/
structure LoopSets (α ρ ν : Type) where
  loops : ν → Finset α
  ends : List α → α → ρ
  loads : (ν → List α) → List (Load ν)

/-- The loops of the tree in which nests with these keys share all they can: each with the loops around it. -/
def places (keys : ν → List β) : Set (List β) := {p | p ≠ [] ∧ ∃ a, p <+: keys a}

/-- An order for the loops of each nest, and the levels. -/
abbrev LoopTree (α ν : Type) := (ν → List α) × (ℕ → ν → ℕ)

namespace LoopSets

variable (K : LoopSets α ρ ν)

/-- The nests with their loops in this order, each loop as its two ends. -/
def written (order : ν → List α) : Nests ρ ν :=
  ⟨fun a => (order a).mapIdx fun d x => K.ends ((order a).take d) x, K.loads order⟩

/-- **A legal order:** any order of the loops in each nest, and any places of the nests in which each load finds its cell
stored. Nests at one place with the same loop share it. -/
def IsLegal (t : LoopTree α ν) : Prop := Orders K.loops t.1 ∧ (K.written t.1).Written t.2

/-- How many loops the tree has if only tied loops are shared. -/
noncomputable def tiedSize (t : LoopTree α ν) : ℕ := (places (Nests.path ⟨t.1, K.loads t.1⟩ t.2)).ncard

end LoopSets

theorem places_finite [Finite ν] (keys : ν → List β) : (places keys).Finite :=
  (Set.finite_iUnion fun a => (keys a).inits.finite_toSet).subset fun _ ⟨_, a, h⟩ => Set.mem_iUnion.2 ⟨a, (List.mem_inits ..).2 h⟩

theorem Orders.perm {loops : ν → Finset α} {o o' : ν → List α} (h : Orders loops o) (h' : Orders loops o') (a) : (o a).Perm (o' a) :=
  (List.perm_ext_iff_of_nodup (h a).1 (h' a).1).2 fun x => ((h a).2 x).trans ((h' a).2 x).symm

theorem Orders.listed {loops : ν → Finset α} {o : ν → List α} (h : Orders loops o) (a) : (o a).Perm (loops a).toList :=
  h.perm (o' := fun a => (loops a).toList) (fun a => ⟨Finset.nodup_toList _, by simp⟩) a

end NormalForm
