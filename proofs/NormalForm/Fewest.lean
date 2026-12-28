import Mathlib.Data.List.Lex
import Mathlib.Data.List.Permutation
import Mathlib.Data.Set.Finite.Lemmas
import NormalForm.Axes
import NormalForm.ShareLevels

/-!
# The loop trees of a kernel, and how many loops each has

`ShareLevels` takes the order of the loops in a nest as given. Here any order is taken, for all nests at once, and the loops
of the tree are counted. Two loops with the same ends may be one, whether an index ties them or not. `Axes` is the case where
only tied loops have the same ends. `FewestOverAll` has the pick.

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

/-- The loop trees of the kernel: any order in each nest, and the levels that the loads then ask for. -/
def IsTree (t : LoopTree α ν) : Prop := Orders K.loops t.1 ∧ (K.written t.1).Rule t.2

/-- How many loops the tree has. -/
noncomputable def size (t : LoopTree α ν) : ℕ := (places ((K.written t.1).path t.2)).ncard

/-- How many it would have if only tied loops were shared. -/
noncomputable def tiedSize (t : LoopTree α ν) : ℕ := (places (Nests.path ⟨t.1, K.loads t.1⟩ t.2)).ncard

end LoopSets

theorem places_finite [Finite ν] (keys : ν → List β) : (places keys).Finite :=
  (Set.finite_iUnion fun a => (keys a).inits.finite_toSet).subset fun _ ⟨_, a, h⟩ => Set.mem_iUnion.2 ⟨a, (List.mem_inits ..).2 h⟩

theorem Orders.perm {loops : ν → Finset α} {o o' : ν → List α} (h : Orders loops o) (h' : Orders loops o') (a) : (o a).Perm (o' a) :=
  (List.perm_ext_iff_of_nodup (h a).1 (h' a).1).2 fun x => ((h a).2 x).trans ((h' a).2 x).symm

theorem Orders.listed {loops : ν → Finset α} {o : ν → List α} (h : Orders loops o) (a) : (o a).Perm (loops a).toList :=
  h.perm (o' := fun a => (loops a).toList) (fun a => ⟨Finset.nodup_toList _, by simp⟩) a

theorem orders_finite [Finite ν] (loops : ν → Finset α) : {order | Orders loops order}.Finite :=
  (Set.Finite.pi' fun a => List.finite_toSet ((loops a).toList.permutations)).subset fun _ h a => List.mem_permutations.2 (h.listed a)

theorem places_map {γ : Type} {f : β → γ} (hf : f.Injective) (keys : ν → List β) :
    (places fun a => (keys a).map f).ncard = (places keys).ncard := by
  rw [← Set.ncard_image_of_injective _ (List.map_injective_iff.2 hf)]
  congr 1; ext p
  simp only [places, Set.mem_ofPred_eq, Set.mem_image, List.prefix_map_iff]
  exact ⟨fun ⟨h, a, q, hq, e⟩ => ⟨q, ⟨by simpa [e] using h, a, hq⟩, e.symm⟩, fun ⟨q, ⟨h, a, hq⟩, e⟩ => ⟨by simpa [← e] using h, a, q, hq, e.symm⟩⟩

theorem map_swap {x y : α} [DecidableEq α] {l : List α} (hx : x ∉ l) (hy : y ∉ l) : l.map (Equiv.swap x y) = l :=
  (List.map_congr_left fun _ hz => Equiv.swap_apply_of_ne_of_ne (ne_of_mem_of_not_mem hz hx) (ne_of_mem_of_not_mem hz hy)).trans l.map_id

/-- With two such loops swapped, the kernel is as before, and its trees have as many loops. -/
theorem LoopSets.swapped [LinearOrder α] (K : LoopSets α ρ ν) {x y : α} (both : ∀ a, x ∈ K.loops a ↔ y ∈ K.loops a)
    (ends : ∀ outer z, K.ends (outer.map (Equiv.swap x y)) (Equiv.swap x y z) = K.ends outer z)
    (loads : ∀ order : ν → List α, K.loads (fun a => (order a).map (Equiv.swap x y)) = K.loads order) (t : LoopTree α ν) (ht : Orders K.loops t.1) :
    let swap (a : ν) : List α := (t.1 a).map (Equiv.swap x y)
    Orders K.loops swap ∧ K.written swap = K.written t.1 ∧ K.size (swap, t.2) = K.size t ∧ K.tiedSize (swap, t.2) = K.tiedSize t := by
  intro swap
  have same : K.written swap = K.written t.1 := by
    simp only [LoopSets.written, swap, loads]
    exact congrArg (Nests.mk · _) (funext fun a => List.ext_getElem? fun i => by simp [List.getElem?_mapIdx, ← List.map_take, Function.comp_def, ends])
  refine ⟨fun a => ⟨(ht a).1.map (Equiv.injective _), fun z => ?_⟩, same, by simp only [LoopSets.size, same], ?_⟩
  · have := both a
    rw [← (Equiv.swap x y).apply_symm_apply z, List.mem_map_of_injective (Equiv.injective _), Equiv.symm_swap, (ht a).2, Equiv.swap_apply_self]
    by_cases hx : z = x <;> by_cases hy : z = y <;> simp_all [Equiv.swap_apply_of_ne_of_ne]
  · have inj : (Prod.map (Equiv.swap x y) (id : ℕ → ℕ)).Injective := (Equiv.injective _).prodMap Function.injective_id
    rw [LoopSets.tiedSize, LoopSets.tiedSize, ← places_map inj]
    exact congrArg (places · |>.ncard) (funext fun a => List.ext_getElem? fun i => by
      simp [swap, Nests.path, List.getElem?_mapIdx, Function.comp_def])

theorem Orders.swap_less [LinearOrder α] [LinearOrder ν] {loops : ν → Finset α} {order : ν → List α} (h : Orders loops order) {x y : α}
    (both : ∀ a, x ∈ loops a ↔ y ∈ loops a) (lt : x < y) {a : ν} (first : ∀ b < a, x ∉ loops b) (sub : [y, x].Sublist (order a)) :
    toLex (fun a => (order a).map (Equiv.swap x y)) < toLex order := by
  refine ⟨a, fun b hb => map_swap (mt ((h b).2 x).1 (first b hb)) (mt ((h b).2 y).1 (mt (both b).2 (first b hb))), ?_⟩
  obtain ⟨l, r, e, hl, hr⟩ := List.cons_sublist_iff.1 sub
  obtain ⟨l, m, rfl⟩ := List.append_of_mem hl
  have nd := (h a).1
  show (order a).map (Equiv.swap x y) < order a
  simp only [e, List.append_assoc, List.cons_append, List.nodup_append', List.disjoint_left, List.singleton_sublist] at nd hr ⊢
  rw [List.map_append, map_swap (fun h => nd.2.2 h (by simp [hr])) (fun h => nd.2.2 h (by simp)), List.map_cons, Equiv.swap_apply_right]
  exact List.Lex.append_left _ (.rel lt) _

end NormalForm
