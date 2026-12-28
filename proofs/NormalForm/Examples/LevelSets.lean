import Mathlib.Data.String.Basic
import Mathlib.Data.Fin.VecNotation
import NormalForm.LeastWriting

/-! # Levels as sets, and the key of a form, on small kernels -/

namespace NormalForm.Examples.LevelSets

open Equiv (Perm)
variable {n : ℕ} {ν μ : Type}

/-- `(O, f, [[(A, 0), (W, 0)], [(B, -1)]])` is `O[i] = f(A[i] * W[i] + B[i - 1])`. A sum and a product have no order. -/
abbrev Stores (ν : Type) := ν × String × Multiset (Multiset (ν × ℤ))

instance [DecidableEq ν] : DecidableEq (Stores ν) := inferInstance

def Stores.map (f : ν → μ) (s : Stores ν) : Stores μ := (f s.1, s.2.1, s.2.2.map (·.map fun l => (f l.1, l.2)))

instance : MulAction (Perm (Fin n)) (Stores (Fin n)) where
  smul g := .map g
  one_smul s := by change s.map _ = s; simp [Stores.map]
  mul_smul g h s := by change s.map _ = (s.map _).map _; simp [Stores.map]

def Stores.write [LinearOrder ν] (s : Stores ν) : ν ×ₗ String ×ₗ List (List (ν ×ₗ ℤ)) :=
  toLex (s.1, toLex (s.2.1, (s.2.2.map fun p => (p.map toLex).sort).sort))

theorem Stores.write_injective [LinearOrder ν] : (Stores.write (ν := ν)).Injective := fun ⟨a, f, s⟩ ⟨b, h, t⟩ e => by
  have sorted {β : Type} [LinearOrder β] {s t : Multiset β} (e : s.sort = t.sort) : s = t := by
    simpa using congrArg (fun l : List β => (l : Multiset β)) e
  simp only [Stores.write, EmbeddingLike.apply_eq_iff_eq, Prod.mk.injEq] at e
  obtain ⟨rfl, rfl, e⟩ := e
  exact congrArg (a, f, ·) (Multiset.map_injective (fun _ _ e => Multiset.map_injective toLex.injective (sorted e)) (sorted e))

/-- A form with `n` names. -/
abbrev Named (n : ℕ) := LevelSets String (Stores (Fin n))

/-- Statements in one loop, each with its level. -/
def inLoop (statements : List (ℕ × Stores (Fin n))) : Body (String × ℕ) (ℕ × Stores (Fin n)) :=
  .loop ("i", 0) (statements.foldr .store .done) .done

/-- The stores with `f a` for the name `a`, each as often as it is there. -/
def texts [LinearOrder ν] (f : Fin n → ν) (x : Named n) :=
  (x.val.map fun e => toLex (e.2.1, (e.2.2.map f).write)).sort

/-- One round of refining: names are ranked by all the stores, with labels for names and the name itself marked. -/
def round (x : Named n) (l : Fin n → ℕ) (a : Fin n) : ℕ :=
  let use (a : Fin n) := texts (fun c => toLex (l c, decide (c = a))) x; (Finset.univ.filter fun b => use b < use a).card

/-- The labels after `n` rounds, as a table. -/
def labels (x : Named n) : List ℕ := (fun l => List.ofFn (round x (l.getD · 0)))^[n] (.replicate n 0)

/-- The renamings in the order of these labels. -/
def inOrder (x : Named n) : Finset (Perm (Fin n)) := let l := labels x; byLabel (fun _ a => l.getD a 0) x

def key (x : Named n) := leastWriting (LevelSets.write Stores.write) (fun _ => (Finset.univ : Finset (Perm (Fin n)))) x

example (x y : Named n) : key x = key y ↔ ∃ g : Perm (Fin n), g • x = y :=
  let h := key_right _ (Named n) _ _ (LevelSets.write_injective Stores.write_injective); h.2 _ h.1 x y

/-- The renamings that give the least writing, each as the new numbers of the names in order. -/
def ties (x : Named n) : Finset (List (Fin n)) :=
  let k := key x; (Finset.univ.filter fun g : Perm (Fin n) => (g • x).write Stores.write = k).image fun g => List.ofFn (g ·)

/-- One trip, as a call: each buffer that is stored holds the sum of its products, and `f` is left out. -/
def call (x : Named n) (env : Fin n → ℤ) (b : Fin n) : ℤ :=
  if ∃ e ∈ x, e.2.2.1 = b then ∑ e ∈ x with e.2.2.1 = b, (e.2.2.2.2.map fun p => (p.map fun l => env l.1).prod).sum else env b

-- `A[i] = exp(X[i])` and `B[i] = sin(X[i])` in both orders: two texts, one form. The names are `X, A, B`.
def two : List (ℕ × Stores (Fin 3)) := [(0, 1, "exp", {{(0, 0)}}), (0, 2, "sin", {{(0, 0)}})]
#guard inLoop two ≠ inLoop two.reverse ∧ (inLoop two).form = (inLoop two.reverse).form

-- `O[i] = A[i] * W[i] + B[i]` with its names in the orders `A, W, B, O` and `B, O, W, A`: one key. In both, `O` has the
-- role 0 and `B` the role 1. `A` and `W` have 2 and 3, either way.
def scaled : Named 4 := (inLoop [(0, 3, "", {{(0, 0), (1, 0)}, {(2, 0)}})]).form
def again : Named 4 := (inLoop [(0, 1, "", {{(3, 0), (2, 0)}, {(0, 0)}})]).form
#guard key scaled = key again
#guard ties scaled = {[2, 3, 1, 0], [3, 2, 1, 0]} ∧ ties again = {[1, 0, 2, 3], [1, 0, 3, 2]} ∧ (inOrder scaled).card = 2

-- `O[i] = A[i] * B[i]`: a tie that is a symmetry. The output keeps its place, so either order of arguments gives it.
def product : Named 3 := (inLoop [(0, 2, "", {{(0, 0), (1, 0)}})]).form
#guard ties product = {[1, 2, 0], [2, 1, 0]} ∧ call product ![3, 5, 0] 2 = 15 ∧ call product ![5, 3, 0] 2 = 15

-- `P[i] = A[i] * A[i]` and `Q[i] = B[i] * B[i]` on one level: with `A` and `B` swapped, the outputs change places too.
def squares : Named 4 := (inLoop [(0, 2, "", {{(0, 0), (0, 0)}}), (0, 3, "", {{(1, 0), (1, 0)}})]).form
#guard ties squares = {[1, 3, 0, 2], [3, 1, 2, 0]}
#guard List.ofFn (call squares ![3, 5, 0, 0]) = [3, 5, 9, 25] ∧ List.ofFn (call squares ![5, 3, 0, 0]) = [5, 3, 25, 9]

-- Two states that wait on each other: `S[t] = f(T[t - 1])` and `T[t] = g(S[t - 1])`. The key needs no order of the two.
def states (f g : String) : Named 2 := (inLoop [(0, 0, f, {{(1, -1)}}), (0, 1, g, {{(0, -1)}})]).form
#guard key (states "exp" "sin") = key (states "sin" "exp")
#guard ties (states "exp" "sin") = {[0, 1]} ∧ ties (states "exp" "exp") = {[0, 1], [1, 0]}

-- **The limit of refining.** A sum of products of six inputs, around a hexagon and around two triangles. Every input gets one
-- label in both, and with labels for names the two are one text. Neither is the other renamed, so their keys differ.
def products (pairs : List (Fin 7 × Fin 7)) : Named 7 :=
  (inLoop [(0, 6, "", (pairs.map fun (a, b) => ({(a, 0), (b, 0)} : Multiset (Fin 7 × ℤ))))]).form
def hexagon := products [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
def triangles := products [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
#guard labels hexagon = [0, 0, 0, 0, 0, 0, 6] ∧ labels triangles = [0, 0, 0, 0, 0, 0, 6]
#guard texts ((labels hexagon).getD · 0) hexagon = texts ((labels triangles).getD · 0) triangles
#guard ∀ g : Perm (Fin 7), g • hexagon ≠ triangles
-- 720 renamings are in the order of the labels. Those that keep the form are 12 for the hexagon and 72 for the triangles.
def symmetries (x : Named 7) : ℕ := (Finset.univ.filter fun g : Perm (Fin 7) => g • x = x).card
#guard (inOrder hexagon).card = 720 ∧ symmetries hexagon = 12 ∧ symmetries triangles = 72

end NormalForm.Examples.LevelSets
