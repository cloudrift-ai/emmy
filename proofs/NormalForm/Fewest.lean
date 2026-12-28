import Mathlib.Data.List.Lex
import Mathlib.Data.List.Permutation
import Mathlib.Data.Set.Finite.Lemmas
import NormalForm.Axes
import NormalForm.ShareLevels

/-!
# The loop tree of a kernel with the fewest loops

`ShareLevels` takes the order of the loops in a nest as given. Here it is chosen, for all nests at once, so that the kernel
has the fewest loops. Two loops with the same ends may be one, whether an index ties them or not. Where several trees have
the fewest, the one that keeps most of the tied loops together is picked, and then the one whose loops stand most in the
order of their places. `Axes` is the case where only tied loops have the same ends.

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

/-- What is compared: the loops, then the loops if only tied ones were shared, then the orders themselves, nest by nest. -/
noncomputable def rank (t : LoopTree α ν) : ℕ ×ₗ ℕ ×ₗ Lex (ν → List α) := toLex (K.size t, toLex (K.tiedSize t, toLex t.1))

/-- **The pick:** the least of all loop trees. -/
def Pick [LinearOrder α] [LinearOrder ν] (t : LoopTree α ν) : Prop := K.IsTree t ∧ ∀ u, K.IsTree u → K.rank t ≤ K.rank u

end LoopSets

/-! ## What is proved -/

namespace Statement

/-- **One pick,** for exactly the kernels that some order of the loops can write. It reads the nests by what they store, and
not in which order the statements are listed. -/
def fewest_one : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν),
    (∃ order, Orders K.loops order ∧ ∃ place, (K.written order).Written place) ↔ ∃! t, K.Pick t

/-- **Loops that nothing tells apart.** Where every nest has both `x` and `y` or none, and neither the ends nor the loads
change when the two change places, a tree with the two swapped has as many loops, tied or not. So in the pick the lesser one
stands outside in the first nest that has them, and the other order need not be tried there. -/
def fewest_swap : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν) (x y : α),
    let swap (order : ν → List α) (a : ν) : List α := (order a).map (Equiv.swap x y)
    (∀ a, x ∈ K.loops a ↔ y ∈ K.loops a) → (∀ outer z, K.ends (outer.map (Equiv.swap x y)) (Equiv.swap x y z) = K.ends outer z) →
    (∀ order, K.loads (swap order) = K.loads order) →
      (∀ t, K.IsTree t → K.IsTree (swap t.1, t.2) ∧ K.size (swap t.1, t.2) = K.size t ∧ K.tiedSize (swap t.1, t.2) = K.tiedSize t) ∧
      ∀ t, K.Pick t → x < y → ∀ a, (∀ b < a, x ∉ K.loops b) → ¬ [y, x].Sublist (t.1 a)

/-- **The tied case,** with no load, and with no two axes of the same ends. A tree has at least one loop for each axis. One has
no more exactly when, in every nest, of any two axes one covers the other. Then the order of the axes is the pick: it has
no more, and it is the least such order. -/
def fewest_tied : Prop :=
  ∀ (α ν : Type) [LinearOrder α] [WellFoundedLT α] [LinearOrder ν] [Finite ν] (loops : ν → Finset α),
    let all := (⋃ a, (loops a : Set α)).ncard
    let Few (order : ν → List α) := Orders loops order ∧ (places order).ncard = all
    (∀ order, Orders loops order → all ≤ (places order).ncard) ∧ ((∃ order, Few order) ↔ ∀ a, Chain loops a) ∧
    ((∀ a, Chain loops a) → ∀ order, Orders loops order → (∀ a, (order a).Pairwise (Outside (Covers loops))) →
      Few order ∧ ∀ other, Few other → toLex order ≤ toLex other)

end Statement

/-! ## The proofs -/

theorem places_finite [Finite ν] (keys : ν → List β) : (places keys).Finite :=
  (Set.finite_iUnion fun a => (keys a).inits.finite_toSet).subset fun _ ⟨_, a, h⟩ => Set.mem_iUnion.2 ⟨a, (List.mem_inits ..).2 h⟩

theorem Orders.perm {loops : ν → Finset α} {o o' : ν → List α} (h : Orders loops o) (h' : Orders loops o') (a) : (o a).Perm (o' a) :=
  (List.perm_ext_iff_of_nodup (h a).1 (h' a).1).2 fun x => ((h a).2 x).trans ((h' a).2 x).symm

theorem Orders.listed {loops : ν → Finset α} {o : ν → List α} (h : Orders loops o) (a) : (o a).Perm (loops a).toList :=
  h.perm (o' := fun a => (loops a).toList) (fun a => ⟨Finset.nodup_toList _, by simp⟩) a

theorem orders_finite [Finite ν] (loops : ν → Finset α) : {order | Orders loops order}.Finite :=
  (Set.Finite.pi' fun a => List.finite_toSet ((loops a).toList.permutations)).subset fun _ h a => List.mem_permutations.2 (h.listed a)

theorem fewest_one : Statement.fewest_one := fun α ρ ν _ _ _ K => by
  have one {t u : LoopTree α ν} (ht : K.IsTree t) (hu : K.IsTree u) (e : t.1 = u.1) : t = u :=
    Prod.ext e (((levels_by_depth ρ ν _).1 ⟨t.2, fun d => (ht.2 d).1⟩).unique ht.2 (e ▸ hu.2))
  have fin : {t | K.IsTree t}.Finite := Set.Finite.of_finite_image ((orders_finite K.loops).subset (Set.image_subset_iff.2 fun _ ht => ht.1))
    fun t ht u hu e => one ht hu e
  refine ⟨fun ⟨order, ho, place⟩ => ?_, fun ⟨t, ht, _⟩ => ⟨t.1, ht.1.1, t.2, fun d => (ht.1.2 d).1⟩⟩
  obtain ⟨level, hl, _⟩ := (levels_by_depth ρ ν _).1 place
  obtain ⟨t, ht, least⟩ := Set.exists_min_image _ K.rank fin ⟨(order, level), ho, hl⟩
  refine ⟨t, ⟨ht, least⟩, fun u hu => one hu.1 ht ?_⟩
  exact congrArg (fun r => ofLex (ofLex (ofLex r).2).2) ((hu.2 t ht).antisymm (least u hu.1))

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

theorem fewest_swap : Statement.fewest_swap := fun α ρ ν _ _ _ K x y => by
  intro swap both ends loads
  have main (t : LoopTree α ν) (ht : K.IsTree t) : K.IsTree (swap t.1, t.2) ∧ K.size (swap t.1, t.2) = K.size t ∧
      K.tiedSize (swap t.1, t.2) = K.tiedSize t :=
    have ⟨orders, same, sizes⟩ := K.swapped both ends loads t ht.1
    ⟨⟨orders, by rw [same]; exact ht.2⟩, sizes⟩
  refine ⟨main, fun t ht lt a first sub => ?_⟩
  obtain ⟨tree, s, s'⟩ := main t ht.1
  refine (ht.2 _ tree).not_gt ?_
  simp only [LoopSets.rank, s, s', Prod.Lex.toLex_lt_toLex, lt_irrefl, false_or, true_and]
  exact ht.1.1.swap_less both lt first sub

theorem fewest_tied : Statement.fewest_tied := fun α ν _ _ _ _ loops => by
  intro all Few
  have upTo {l : List α} {x} (h : x ∈ l) : ∃ s, s ++ [x] <+: l := by
    obtain ⟨s, t, rfl⟩ := List.append_of_mem h; exact ⟨s, t, by simp⟩
  have count {order} (h : Orders loops order) : (List.getLast? '' places order).ncard = all := by
    refine (congrArg _ (Set.ext fun o => ⟨?_, ?_⟩)).trans (Set.ncard_image_of_injective _ (Option.some_injective α))
    · rintro ⟨p, ⟨hp, a, pre⟩, rfl⟩
      exact ⟨_, Set.mem_iUnion.2 ⟨a, ((h a).2 _).1 (pre.subset (List.getLast_mem hp))⟩, (List.getLast?_eq_some_getLast hp).symm⟩
    · rintro ⟨x, hx, rfl⟩
      obtain ⟨a, ha⟩ := Set.mem_iUnion.1 hx
      obtain ⟨s, pre⟩ := upTo (((h a).2 x).2 ha)
      exact ⟨s ++ [x], ⟨by simp, a, pre⟩, by simp⟩
  have iff {order} (h : Orders loops order) : (places order).ncard = all ↔ (places order).InjOn List.getLast? := by
    rw [← count h, eq_comm, Set.ncard_image_iff (places_finite _)]
  have shared {order} (h : Orders loops order) (s : ∀ a b, ShareAll loops order a b) : Few order := by
    refine ⟨h, (iff h).2 fun p ⟨hp, a, pa⟩ q ⟨hq, b, qb⟩ e => ?_⟩
    obtain ⟨p, x, rfl⟩ := (List.eq_nil_or_concat' p).resolve_left hp
    obtain ⟨q, y, rfl⟩ := (List.eq_nil_or_concat' q).resolve_left hq
    obtain rfl : x = y := by simpa using e
    obtain ⟨r, ra, rb, hr⟩ := s a b
    obtain ⟨m, hm⟩ := upTo (hr x (((h a).2 x).1 (pa.subset (by simp))) (((h b).2 x).1 (qb.subset (by simp))))
    have one {c l} (hl : l ++ [x] <+: order c) (hm : m ++ [x] <+: order c) : l = m := by
      obtain ⟨⟨u, hu⟩, v, hv⟩ := And.intro hl hm
      have nd := hu ▸ (h c).1
      simp only [List.append_assoc, List.cons_append, List.nil_append, List.nodup_append', List.disjoint_left, List.nodup_cons] at nd
      exact ((List.append_cons_inj_of_notMem (fun hx => nd.2.2 hx (by simp)) nd.2.1.1).1 (by simpa using hu.trans hv.symm)).1
    rw [one pa (hm.trans ra), one qb (hm.trans rb)]
  have cover {o a x y s} (h : Few o) (pre : s ++ [y] <+: o a) (hx : x ∈ s ++ [y]) : Covers loops x y := fun b hy => by
    obtain ⟨s', pre'⟩ := upTo (((h.1 b).2 y).2 hy)
    exact ((h.1 b).2 x).1 (pre'.subset ((iff h.1).1 h.2 ⟨by simp, a, pre⟩ ⟨by simp, b, pre'⟩ (by simp) ▸ hx))
  have strict := (axes_ordered α ν loops).1
  obtain ⟨order, ⟨ok, sorted, two, _⟩, _⟩ := axes_share α ν loops
  refine ⟨fun o h => count h ▸ Set.ncard_image_le (places_finite _), ⟨fun ⟨o, h⟩ a x hx y hy => ?_, fun h =>
    ⟨order, shared ok fun a b => two a b (h a) (h b)⟩⟩, fun h o ho so => ?_⟩
  · obtain ⟨s, p⟩ := upTo (((h.1 a).2 x).2 hx)
    obtain ⟨s', p'⟩ := upTo (((h.1 a).2 y).2 hy)
    exact (List.prefix_or_prefix_of_prefix p p').imp (fun q => cover h p' (q.subset (by simp))) fun q => cover h p (q.subset (by simp))
  · obtain rfl : o = order := funext fun a => List.Perm.eq_of_pairwise (le := Outside (Covers loops))
      (fun _ _ _ _ h h' => absurd h' (asymm h)) (so a) (sorted a) (ho.perm ok a)
    refine ⟨shared ok fun a b => two a b (h a) (h b), fun other few => not_lt.1 fun ⟨a, _, lt⟩ => ?_⟩
    have perm := few.1.perm ho a
    obtain ⟨_, l⟩ | ⟨i, h₁, h₂, eq, lt⟩ := List.lt_iff_exists.1 (show other a < o a from lt)
    · exact l.ne perm.length_eq
    -- `other` has `y` where the axes have `x`, so there `x` comes after `y`, and here `y` after `x`.
    have later {l l' : List α} (nd : l'.Nodup) (p : l.Perm l') (h : i < l.length) (h' : i < l'.length)
        (eq : ∀ j (hj : j < i), l[j] = l'[j]) (ne : l[i] ≠ l'[i]) : ∃ j, ∃ hj : j < l'.length, i < j ∧ l'[j] = l[i] := by
      obtain ⟨j, hj, e⟩ := List.getElem_of_mem (p.subset (List.getElem_mem h))
      refine ⟨j, hj, lt_of_not_ge fun le => le.lt_or_eq.elim (fun lt => ?_) fun h => ne (by simp [← e, h]), e⟩
      exact lt.ne ((p.nodup_iff.2 nd).getElem_inj_iff.1 ((eq j lt).trans e))
    obtain ⟨j, hj, ij, e⟩ := later (ho a).1 perm h₁ h₂ eq lt.ne
    obtain ⟨k, hk, ik, e'⟩ := later (few.1 a).1 perm.symm h₂ h₁ (fun j hj => (eq j hj).symm) lt.ne'
    have out := List.pairwise_iff_getElem.1 (so a) i j h₂ hj ij
    refine asymm (e ▸ out) (outside_of_covers (cover few (s := (other a).take k) (a := a) ?_ ?_) fun _ => lt)
    · rw [← e', List.take_append_getElem]; exact List.take_prefix ..
    · exact List.mem_append_left _ (List.mem_take_iff_getElem.2 ⟨i, by omega, rfl⟩)

end NormalForm
