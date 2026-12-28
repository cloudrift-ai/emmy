import Mathlib.SetTheory.Cardinal.NatCard
import NormalForm.FewestOverAll

/-!
# Where the loop tree of a kernel is forced

`Fewest` and `FewestOverAll` search for a loop tree and break ties. Here nothing is searched. For each axis take the nests that
run over it. That set is part of the meaning (`AxisTies`). Where two such sets that meet are always one inside the other, the
tree is forced: the axis with more nests stands outside. Where they are not, nothing in the sets picks a tree.

A load of a stored cell can forbid two nests to share an axis. So an axis is first divided into the *groups* of nests that may run
in one loop, and the same is said of the groups. In `sets id` two loops are one only where they are tied, never by their range.
-/

namespace NormalForm

open Relation
variable {α ν ρ : Type}

/-- The nest `reader` loads a cell that `writer` stores. `trip x` compares the writer's trip of the axis `x` with the reader's. A
load that meets several of these is there once for each, as in `Load`. -/
structure AxisLoad (α ν : Type) where
  (reader writer : ν)
  trip : α → Ordering

/-- A kernel, for its loop tree: the axes that each nest runs over, no axis twice, and the loads of stored cells. -/
structure OnAxes (α ν : Type) where
  loops : ν → Finset α
  loads : List (AxisLoad α ν)

/-- The nests `a` and `b` run in one loop of the axis `x`: they share all loops of `a` down to it. -/
def InOne [DecidableEq α] (t : LoopTree α ν) (x : α) (a b : ν) : Prop :=
  x ∈ t.1 a ∧ Nests.Together ⟨t.1, []⟩ t.2 ((t.1 a).idxOf x + 1) a b

/-- The nests that may run in one loop of `x` with `a`. -/
def group (may : α → ν → ν → Prop) (x : α) (a : ν) : Set ν := {b | may x a b}

/-- Every two nests that may run in one loop do. -/
def Whole [DecidableEq α] (may : α → ν → ν → Prop) (t : LoopTree α ν) : Prop := ∀ x a b, may x a b → InOne t x a b

/-- In the nest `a`, the axis `x` has the larger group, or the same one and `x` is the lesser axis. -/
def Before [LT α] (may : α → ν → ν → Prop) (a : ν) (x y : α) : Prop := group may y a ⊂ group may x a ∨ group may y a = group may x a ∧ x < y

namespace OnAxes
variable (K : OnAxes α ν)

/-- The kernel of `Fewest` in which a loop of the axis `x` has the ends `range x`. -/
def sets (range : α → ρ) : LoopSets α ρ ν :=
  ⟨K.loops, fun _ => range, fun order => K.loads.map fun l => ⟨l.reader, l.writer, (order l.reader).map l.trip⟩⟩

/-- `y` waits for `x`: it loads what `x` stores, and on no axis that the two may share is the writer's trip an earlier one. So no
loop puts that load behind its store, and the statement of `x` has to stand ahead of that of `y`. -/
def Waits (may : α → ν → ν → Prop) (y x : ν) : Prop :=
  ∃ l ∈ K.loads, l.reader = y ∧ l.writer = x ∧ ∀ z, may z y x → l.trip z ≠ .lt

/-- Such a load, and it forbids to share `z`: the writer's trip of it is the later one, or `z` is not an axis of both. -/
def Bars (may : α → ν → ν → Prop) (z : α) (y x : ν) : Prop :=
  ∃ l ∈ K.loads, l.reader = y ∧ l.writer = x ∧ (∀ w, may w y x → l.trip w ≠ .lt) ∧ (l.trip z = .gt ∨ z ∉ K.loops y ∨ z ∉ K.loops x)

/-- **Tied, and may run in one loop:** both nests have the axis, and no way along waiting loads from one to the other passes one
that forbids to share it. `may` says which loops were possible so far. -/
def May (may : α → ν → ν → Prop) (z : α) (a b : ν) : Prop := z ∈ K.loops a ∧ z ∈ K.loops b ∧
  ∀ u v, K.Bars may z u v → ¬ (ReflTransGen (K.Waits may) a u ∧ ReflTransGen (K.Waits may) v b) ∧
    ¬ (ReflTransGen (K.Waits may) b u ∧ ReflTransGen (K.Waits may) v a)

/-- No legal tree has more than `may` says in one loop. -/
def Sound [DecidableEq α] (may : α → ν → ν → Prop) : Prop := ∀ t, (K.sets id).IsLegal t → ∀ x a b, InOne t x a b → may x a b

/-- On each axis `may` divides the nests into groups. -/
def Divides (may : α → ν → ν → Prop) : Prop := (∀ x a b, may x a b → x ∈ K.loops a ∧ may x b a) ∧
  (∀ a, ∀ x ∈ K.loops a, may x a a) ∧ ∀ x a b c, may x a b → may x b c → may x a c

/-- The groups of all axes, each with its axis: the loops of the forced tree. -/
def groups (may : α → ν → ν → Prop) : Set (α × Set ν) := {g | ∃ a, g.1 ∈ K.loops a ∧ g.2 = group may g.1 a}

/-- Of two groups that meet in a nest, one holds the other. -/
def Nested (may : α → ν → ν → Prop) : Prop :=
  ∀ a, ∀ x ∈ K.loops a, ∀ y ∈ K.loops a, group may y a ⊆ group may x a ∨ group may x a ⊆ group may y a

/-- The nests with each loop named by its group. -/
def named (may : α → ν → ν → Prop) (order : ν → List α) : Nests (α × Set ν) ν :=
  ⟨fun a => (order a).map fun x => (x, group may x a), ((K.sets id).loads order)⟩

/-- **The groups stand in one order:** `place` numbers the statements inside each `d` loops. The numbers respect the loads, and two
nests with a loop of one axis there have one number exactly when they are of one group. -/
def InOrder (may : α → ν → ν → Prop) (order : ν → List α) (place : ℕ → ν → ℕ) : Prop := ∀ d,
  place d ∈ (K.named may order).At 0 d ∧ ∀ a b, (K.named may order).Together 0 d a b → ((K.sets id).written order).SameLoop d a b →
    (place d a = place d b ↔ (K.named may order).SameLoop d a b)

end OnAxes

/-! ## What is proved -/
namespace Statement

/-- **What may run in one loop, from the loads alone.** That both nests have the axis is sound, and `May` of what is sound is
sound. So start there and take `May` until nothing changes: no tree is looked at. With no load the start is all there is. -/
def may_sound : Prop :=
  ∀ (α ν : Type) [LinearOrder α] [Finite ν] (K : OnAxes α ν),
    K.Sound (fun x a b => x ∈ K.loops a ∧ x ∈ K.loops b) ∧ ∀ may, K.Sound may → K.Sound (K.May may)

/-- **No tree has fewer loops than there are groups,** if only tied loops are shared. A tree has no more exactly when every
group runs in one loop. So two such trees share the same loops. -/
def groups_least : Prop :=
  ∀ (α ν : Type) [LinearOrder α] [Finite ν] (K : OnAxes α ν) (may : α → ν → ν → Prop), K.Divides may → K.Sound may →
    ∀ t, (K.sets id).IsLegal t → (K.groups may).ncard ≤ (K.sets id).tiedSize t ∧
      ((K.groups may).ncard = (K.sets id).tiedSize t ↔ Whole may t)

/-- **The larger group stands outside.** Let `x` stand outside `y` in the nest `a`, and let all of the group of `y` run in one
loop. Then the group of `x` holds that of `y`. So where neither of two groups holds the other, each tree divides one of them. -/
def larger_outside : Prop :=
  ∀ (α ν : Type) [LinearOrder α] (K : OnAxes α ν) (may : α → ν → ν → Prop), K.Sound may → ∀ t, (K.sets id).IsLegal t →
    ∀ a x y, [x, y].Sublist (t.1 a) → (∀ b ∈ group may y a, InOne t y a b) → group may y a ⊆ group may x a

/-- **The forced tree.** Let groups that meet be nested. Then each nest has one order with the larger group outside, and of two
axes with one group the lesser. So this holds for every order of the axes. Each group runs in one loop there, wherever the
groups can stand in one order. With no load of a stored cell they always can. -/
def forced_tree : Prop :=
  ∀ (α ν : Type) [LinearOrder α] [WellFoundedLT α] [Finite ν] (K : OnAxes α ν) (may : α → ν → ν → Prop), K.Divides may → K.Nested may →
    ∃! order, Orders K.loops order ∧ (∀ a, (order a).Pairwise (Before may a)) ∧ (K.loads = [] → ∃ place, K.InOrder may order place) ∧
      ∀ place, K.InOrder may order place → (K.sets id).IsLegal (order, place) ∧ Whole may (order, place)

/-- **Against the search.** Let no two axes have the same range. If every group can run in one loop, the pick over all legal
orders has them so. If that can be by the level rule, the pick of `Fewest` has too. -/
def forced_pick : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : OnAxes α ν) (may : α → ν → ν → Prop) (range : α → ρ),
    range.Injective → K.Divides may → K.Sound may →
      ((∃ u, (K.sets range).IsLegal u ∧ Whole may u) → ∀ t, (K.sets range).Best t → Whole may t) ∧
      ((∃ u, (K.sets range).IsTree u ∧ Whole may u) → ∀ t, (K.sets range).Pick t → Whole may t)

end Statement

/-! ## The proofs -/
theorem idx [DecidableEq α] {l : List α} (nd : l.Nodup) {i : ℕ} {x : α} (h : l[i]? = some x) : l.idxOf x = i := by
  obtain ⟨lt, rfl⟩ := List.getElem?_eq_some_iff.1 h; exact nd.idxOf_getElem i lt
theorem at_idx [DecidableEq α] {l : List α} {x : α} (h : x ∈ l) : l[l.idxOf x]? = some x := by
  rw [List.getElem?_eq_getElem (List.idxOf_lt_length_iff.2 h), List.getElem_idxOf]

open OnAxes
variable {K : OnAxes α ν} {may : α → ν → ν → Prop}

theorem OnAxes.same_loop {range : α → ρ} (inj : range.Injective) {order : ν → List α} {d a b} :
    ((K.sets range).written order).SameLoop d a b ↔ Nests.SameLoop ⟨order, []⟩ d a b := by
  simp [Nests.SameLoop, LoopSets.written, sets, List.getElem?_mapIdx, (Option.map_injective inj).eq_iff]

/-- A kernel whose loops are told apart by their axes alone shares what `InOne` says. -/
theorem OnAxes.together {range : α → ρ} (inj : range.Injective) {order : ν → List α} {p d a b} :
    ((K.sets range).written order).Together p d a b ↔ Nests.Together ⟨order, []⟩ p d a b :=
  forall₂_congr fun _ _ => and_congr_left' (same_loop inj)

theorem may_sound : Statement.may_sound := fun α ν _ _ K => by
  have both {t : LoopTree α ν} {x a b} (h : InOne t x a b) : x ∈ t.1 b :=
    List.mem_of_getElem? ((h.2 _ (Nat.lt_succ_self _)).1.2.symm.trans (at_idx h.1))
  refine ⟨fun t ht x a b h => ⟨((ht.1 a).2 x).1 h.1, ((ht.1 b).2 x).1 (both h)⟩, fun may sound t ht z a b h => ?_⟩
  have own := @together α ν α K id Function.injective_id t.1 t.2
  have own' := @same_loop α ν α K id Function.injective_id t.1
  have hb := both h; obtain ⟨ha, tog⟩ := h; let W := (K.sets id).written t.1; let D := (t.1 a).idxOf z
  have at_a : (t.1 a)[D]? = some z := at_idx ha
  -- The places down to `z`. A waiting load that finds its cell stored inside of `z` has both nests and both trips together there.
  let f (n : ν) : Lex (ℕ → ℕ) := toLex fun e => if e ≤ D then t.2 e n else 0
  have step {l} (hl : l ∈ K.loads) (wait : ∀ w, may w l.reader l.writer → l.trip w ≠ .lt) :
      f l.writer < f l.reader ∨ W.Together t.2 (D + 1) l.reader l.writer ∧ ((t.1 l.reader).map l.trip).getD D .eq = .eq := by
    obtain ⟨d, tg, same, lt | ⟨tg', early⟩⟩ := (legal_exactly _ _ W t.2).1 ht.2 _ (List.mem_map_of_mem hl)
    · exact (le_or_gt d D).imp (fun le => ⟨d, fun j hj => by simp [f, (tg j hj).2], by simpa [f, le] using lt⟩) fun gt =>
        ⟨fun e he => tg e (by omega), same D gt⟩
    · obtain ⟨w, hw⟩ : ∃ w, (t.1 l.reader)[d]? = some w := by
        rcases e : (t.1 l.reader)[d]? with _ | w; exacts [by simp [e] at early, ⟨w, rfl⟩]
      exact absurd (by simpa [hw] using early) (wait w (sound t ht w _ _ ⟨List.mem_of_getElem? hw, own.1 (idx (ht.1 _).1 hw ▸ tg')⟩))
  have down y x : K.Waits may y x → f x ≤ f y := by
    rintro ⟨l, hl, rfl, rfl, w⟩
    exact (step hl w).elim le_of_lt fun h => le_of_eq (congrArg toLex (funext fun e => by
      by_cases he : e ≤ D; exacts [by simp [he, (h.1 e (by omega)).2], by simp [he]]))
  have stay {y x} (way : ReflTransGen (K.Waits may) y x) : f x = f y → (t.1 y)[D]? = (t.1 x)[D]? := by
    induction way with
    | refl => exact fun _ => rfl
    | tail w s ih =>
      intro e; have h₁ := down _ _ s; have h₂ := respects_way down w
      obtain ⟨l, hl, rfl, rfl, no⟩ := s
      refine (ih (h₂.antisymm (e ▸ h₁))).trans (own'.1 (((step hl no).resolve_left (e ▸ h₂).not_gt).1 D (by omega)).1).2
  have main {a b} (hD : (t.1 a)[D]? = some z) (eq : f a = f b) u v (bar : K.Bars may z u v) (au : ReflTransGen (K.Waits may) a u)
      (vb : ReflTransGen (K.Waits may) v b) : False := by
    obtain ⟨l, hl, rfl, rfl, no, bar⟩ := bar
    have h₁ := respects_way down au; have h₂ := respects_way down vb; have h₃ := down _ _ ⟨l, hl, rfl, rfl, no⟩
    obtain ⟨tg, trip⟩ := (step hl no).resolve_left (h₁.trans (eq ▸ h₂)).not_gt
    have hu := (stay au (h₁.antisymm (eq ▸ h₂.trans h₃))).symm.trans hD
    have hv := (own'.1 (tg D (by omega)).1).2.symm.trans hu
    exact bar.elim (fun gt => by simp [hu, gt] at trip) (·.elim (· (((ht.1 _).2 z).1 (List.mem_of_getElem? hu))) (· (((ht.1 _).2 z).1 (List.mem_of_getElem? hv))))
  have eq : f a = f b := congrArg toLex (funext fun e => by
    by_cases he : e ≤ D; exacts [by simp [he, (tog e (by omega)).2], by simp [he]])
  refine ⟨((ht.1 a).2 z).1 ha, ((ht.1 b).2 z).1 hb, fun u v bar => ⟨fun w => main at_a eq u v bar w.1 w.2, fun w => ?_⟩⟩
  exact main ((tog D (by omega)).1.2.symm.trans at_a) eq.symm u v bar w.1 w.2

theorem OnAxes.Divides.same (div : K.Divides may) {x a b} (h : may x a b) : group may x a = group may x b :=
  Set.ext fun c => ⟨div.2.2 x b a c (div.1 _ _ _ h).2, div.2.2 x a b c h⟩

theorem groups_least : Statement.groups_least := fun α ν _ _ K may div sound t ht => by
  let σ := {s : ν × α // s.2 ∈ K.loops s.1}
  let path := Nests.path ⟨t.1, []⟩ t.2
  -- The loop of an axis around a nest, and the group of the two. The first says the second.
  let F (s : σ) : List (α × ℕ) := (path s.1.1).take ((t.1 s.1.1).idxOf s.1.2 + 1)
  let G (s : σ) : α × Set ν := (s.1.2, group may s.1.2 s.1.1)
  have mem (s : σ) := ((ht.1 _).2 _).2 s.2; have len (s : σ) := List.idxOf_lt_length_iff.2 (mem s)
  have shared (s s' : σ) := (levels_shared α ν ⟨t.1, []⟩ t.2).1 _ s.1.1 s'.1.1 (len s)
  have key (s s' : σ) (e : F s = F s') : s.1.2 = s'.1.2 ∧ may s.1.2 s.1.1 s'.1.1 := by
    have := congrArg List.length e; have := len s; have := len s'
    simp only [F, path, Nests.path, List.length_take, List.length_mapIdx] at *
    have i : (t.1 s'.1.1).idxOf s'.1.2 = (t.1 s.1.1).idxOf s.1.2 := by omega
    have tog := (shared s s').2 (by rw [i] at e; exact e)
    have := (at_idx (mem s)).symm.trans ((tog _ (Nat.lt_succ_self _)).1.2.trans (i ▸ at_idx (mem s')))
    exact ⟨Option.some.inj this, sound t ht _ _ _ ⟨mem s, tog⟩⟩
  have factor : Function.FactorsThrough (some ∘ G) F := fun s s' e => congrArg some (Prod.ext (key s s' e).1 (by
    simp only [G, div.same (key s s' e).2]; rw [(key s s' e).1]))
  let g := Function.extend F (some ∘ G) fun _ => none
  have at_ s : g (F s) = some (G s) := factor.extend_apply _ s
  have loops : places path = Set.range F := Set.ext fun p => by
    refine ⟨fun ⟨ne, a, pre⟩ => ?_, ?_⟩
    · have len : p.length ≤ (t.1 a).length := by simpa [path, Nests.path] using pre.length_le
      have pos := List.length_pos_iff.2 ne
      refine ⟨⟨(a, (t.1 a)[p.length - 1]), ((ht.1 a).2 _).1 (List.getElem_mem _)⟩, ?_⟩
      simp only [F, (ht.1 a).1.idxOf_getElem, Nat.sub_add_cancel pos]
      exact (List.prefix_iff_eq_take.1 pre).symm
    · rintro ⟨s, rfl⟩; exact ⟨List.ne_nil_of_length_pos (by have := len s; simp [F, path, Nests.path]; omega), _, List.take_prefix ..⟩
  have fin : (Set.range F).Finite := loops ▸ places_finite path
  have count : (g '' Set.range F).ncard = (K.groups may).ncard := by
    rw [← Set.ncard_image_of_injective (K.groups may) (Option.some_injective _), ← Set.range_comp]
    refine congrArg Set.ncard (Set.ext fun o => ⟨?_, ?_⟩)
    · rintro ⟨s, rfl⟩; exact ⟨G s, ⟨s.1.1, s.2, rfl⟩, (at_ s).symm⟩
    · rintro ⟨⟨x, A⟩, ⟨a, hx, e⟩, rfl⟩; exact ⟨⟨(a, x), hx⟩, (at_ _).trans (congrArg some (Prod.ext rfl e.symm))⟩
  rw [show (K.sets id).tiedSize t = (Set.range F).ncard from congrArg Set.ncard loops, ← count]
  refine ⟨Set.ncard_image_le fin, (Set.ncard_image_iff fin).trans ⟨fun inj x a b h => ?_, ?_⟩⟩
  · let s : σ := ⟨(a, x), (div.1 _ _ _ h).1⟩; let s' : σ := ⟨(b, x), (div.1 _ _ _ (div.1 _ _ _ h).2).1⟩
    have e : F s = F s' := inj ⟨s, rfl⟩ ⟨s', rfl⟩ (((at_ s).trans (congrArg (fun A => some (x, A)) (div.same h))).trans (at_ s').symm)
    refine ⟨mem s, (shared s s').2 (e.trans (congrArg (path b).take ?_))⟩
    have := congrArg List.length e; have := len s; have := len s'
    simp only [F, path, Nests.path, List.length_take, List.length_mapIdx] at *; omega
  · rintro whole _ ⟨s, rfl⟩ _ ⟨s', rfl⟩ e
    obtain ⟨hx, hg⟩ := Prod.ext_iff.1 (Option.some.inj ((at_ s).symm.trans (e.trans (at_ s'))))
    have tog := (whole _ _ _ ((Set.ext_iff.1 hg s'.1.1).2 (div.2.1 _ _ s'.2))).2
    refine ((shared s s').1 tog).trans (congrArg (path s'.1.1).take ?_)
    rw [← show s.1.2 = s'.1.2 from hx, idx (ht.1 _).1 ((tog _ (Nat.lt_succ_self _)).1.2.symm.trans (at_idx (mem s)))]

theorem larger_outside : Statement.larger_outside := fun α ν _ K may sound t ht a x y sub all b hb => by
  have nd := (ht.1 a).1; have lt : (t.1 a).idxOf x < (t.1 a).idxOf y := (List.pairwise_iff_forall_sublist (R := fun x y => (t.1 a).idxOf x < (t.1 a).idxOf y)).1
    (List.pairwise_iff_getElem.2 fun i j hi hj ij => by rwa [nd.idxOf_getElem, nd.idxOf_getElem]) sub
  exact sound t ht x a b ⟨sub.subset (List.mem_cons_self ..), fun e he => (all b hb).2 e (by omega)⟩

/-- The forced tree is the order of the axes of `Axes`, taken for the groups: each loop is named by its axis and its group. -/
theorem forced_tree : Statement.forced_tree := fun α ν _ _ _ K may div nested => by
  let code := Finite.equivFin (Set ν); let name (a : ν) (x : α) : α ×ₗ Fin _ := toLex (x, code (group may x a))
  let names (a : ν) := (K.loops a).image (name a)
  have mem {a b x} : name a x ∈ names b ↔ x ∈ K.loops b ∧ group may x b = group may x a := by simp [names, name, Prod.ext_iff]
  have covers {a x y} (hx : x ∈ K.loops a) (h : group may y a ⊆ group may x a) : Covers names (name a x) (name a y) := fun b hb => by
    have : may x a b := h ((mem.1 hb).2 ▸ div.2.1 b y (mem.1 hb).1)
    exact mem.2 ⟨(div.1 _ _ _ (div.1 _ _ _ this).2).1, (div.same this).symm⟩
  have chain a : Chain names a := by
    simp only [Chain, names, Finset.forall_mem_image]
    exact fun x hx y hy => (nested a x hx y hy).imp (covers hx) (covers hy)
  obtain ⟨list, ⟨ok, outside, share, _⟩, _⟩ := axes_share _ ν names
  have from_ {a n} (h : n ∈ list a) : ∃ x ∈ K.loops a, name a x = n := Finset.mem_image.1 (((ok a).2 n).1 h)
  let order (a : ν) : List α := (list a).map (·.1)
  have back {a n} (h : n ∈ list a) : name a n.1 = n := by obtain ⟨x, _, rfl⟩ := from_ h; rfl
  have ho : Orders K.loops order := fun a => ⟨(ok a).1.map_on fun n hn m hm e => by rw [← back hn, ← back hm, e], fun x =>
    ⟨fun h => by obtain ⟨n, hn, rfl⟩ := List.mem_map.1 h; obtain ⟨x, hx, rfl⟩ := from_ hn; exact hx,
      fun h => List.mem_map.2 ⟨_, ((ok a).2 (name a x)).2 (mem.2 ⟨h, rfl⟩), rfl⟩⟩⟩
  have sorted a : (order a).Pairwise (Before may a) := List.pairwise_map.2 ((outside a).imp_of_mem fun {n m} hn hm out => by
    obtain ⟨x, hx, rfl⟩ := from_ hn; obtain ⟨y, hy, rfl⟩ := from_ hm
    have asymm_ := (axes_ordered _ ν names).1; by_contra no
    have le : group may x a ⊆ group may y a := by_contra fun n => no (.inl ⟨(nested a x hx y hy).resolve_right n, n⟩)
    refine asymm out (outside_of_covers (covers hy le) fun c => Prod.Lex.toLex_lt_toLex.2 (.inl (lt_of_not_ge fun ge => ?_)))
    have eq : group may y a = group may x a := le.antisymm' fun b (h : may y a b) =>
      have := (mem.1 (c b (mem.2 ⟨(div.1 _ _ _ (div.1 _ _ _ h).2).1, (div.same h).symm⟩))); this.2 ▸ div.2.1 b x this.1
    exact no (.inr ⟨eq, ge.lt_of_ne fun e => by obtain rfl : x = y := e; exact irrefl _ out⟩))
  have together {x a b} (h : may x a b) : (K.named may order).Together 0 ((order a).idxOf x + 1) a b := by
    have hx := div.1 _ _ _ h
    obtain ⟨run, ra, rb, all⟩ := share a b (chain a) (chain b)
    obtain ⟨i, lt, hi⟩ := List.getElem_of_mem (all (name a x) (mem.2 ⟨hx.1, rfl⟩) (mem.2 ⟨(div.1 _ _ _ hx.2).1, (div.same h).symm⟩))
    have at_ {c} (pre : run <+: list c) e (he : e < run.length) := List.prefix_iff_getElem?.1 pre e he
    rw [idx (ho a).1 (List.getElem?_map.trans ((congrArg (Option.map _) (at_ ra i lt)).trans (by rw [hi]; rfl)) : (order a)[i]? = some x)]
    intro e he; have he : e < run.length := by omega
    have key {c} (pre : run <+: list c) : ((K.named may order).loops c)[e]? = some (run[e].1, group may run[e].1 c) := by
      simp [named, order, at_ pre e he]
    have own {c} (pre : run <+: list c) := congrArg (·.2) (back (pre.subset (List.getElem_mem he)))
    have eq : group may run[e].1 a = group may run[e].1 b := code.injective ((own ra).trans (own rb).symm)
    exact ⟨⟨(List.getElem?_eq_some_iff.1 (key ra)).1, by rw [key ra, key rb, eq]⟩, rfl⟩
  let N := K.named may order
  have loop {d a b} (h : N.SameLoop d a b) : ((K.sets id).written order).SameLoop d a b := (same_loop Function.injective_id).2
    ⟨by simpa [N, named] using h.1, by simpa [N, named, Function.comp_def] using congrArg (Option.map Prod.fst) h.2⟩
  refine ⟨order, ⟨ho, sorted, fun none => ?_, fun place h => ?_⟩, fun other h => ?_⟩
  · have number (d : ℕ) : ∃ u : ν → ℕ, ∀ a b : ν, u a = u b ↔ (N.loops a)[d]? = (N.loops b)[d]? :=
      let e := Finite.equivFin (Set.range fun a => (N.loops a)[d]?)
      ⟨fun a => e ⟨_, Set.mem_range_self a⟩, fun a b => (Fin.val_inj.trans e.injective.eq_iff).trans Subtype.mk_eq_mk⟩
    choose place same using number
    refine ⟨place, fun d => ⟨⟨?_, ?_⟩, fun a b _ l => (same d a b).trans ⟨fun e => ⟨by simpa [named, LoopSets.written] using l.1, e⟩, (·.2)⟩⟩⟩ <;>
      rintro y x ⟨_, l, hl, _⟩ <;> simp [named, sets, none] at hl
  · have tog d a b : ((K.sets id).written order).Together place d a b ↔ N.Together 0 d a b := by
      induction d with
      | zero => exact ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), fun _ _ h => absurd h (Nat.not_lt_zero _)⟩
      | succ d ih =>
        rw [Nests.together_succ, Nests.together_succ, ih]
        exact ⟨fun ⟨t, l, e⟩ => ⟨t, ((h d).2 a b t l).1 e, rfl⟩, fun ⟨t, l, _⟩ => ⟨t, loop l, ((h d).2 a b t (loop l)).2 l⟩⟩
    refine ⟨⟨ho, fun d => ⟨fun y x ⟨t, l⟩ => (h d).1.1 y x ⟨(tog d _ _).1 t, l⟩, fun y x ⟨t, l, hl, r, w, s, bar⟩ => ?_⟩⟩, fun x a b h =>
      ⟨((ho a).2 x).2 (div.1 _ _ _ h).1, (OnAxes.together Function.injective_id).1 ((tog _ a b).2 (together h))⟩⟩
    exact (h d).1.2 y x ⟨(tog d _ _).1 t, l, hl, r, w, s, bar.imp_right fun no h => no (loop h)⟩
  refine funext fun a => List.Perm.eq_of_pairwise (le := Before may a) (fun x y _ _ h h' => ?_) (h.2.1 a) (sorted a) (h.1.perm ho a)
  rcases h with h | h <;> rcases h' with h' | h'; exacts [(h.asymm h').elim, (h.ne h'.1.symm).elim, (h'.ne h.1.symm).elim, (h.2.asymm h'.2).elim]

theorem forced_pick : Statement.forced_pick := fun α ρ ν _ _ _ K may range inj div sound => by
  have legal t : (K.sets range).IsLegal t ↔ (K.sets id).IsLegal t := by
    have tog p : ((K.sets range).written t.1).Together p = ((K.sets id).written t.1).Together p :=
      funext₃ fun _ _ _ => propext ((together inj).trans (together Function.injective_id).symm)
    refine and_congr_right' (((legal_exactly _ _ _ _).trans ?_).trans (legal_exactly _ _ _ _).symm); rw [tog]; rfl
  have size t : (K.sets range).size t = (K.sets id).tiedSize t := by
    rw [LoopSets.size, LoopSets.tiedSize, ← places_map (inj.prodMap (g := (id : ℕ → ℕ)) Function.injective_id)]
    exact congrArg (places · |>.ncard) (funext fun a => List.ext_getElem? fun i => by
      simp [Nests.path, LoopSets.written, sets, List.getElem?_mapIdx, Function.comp_def])
  have least {t u} (ht : (K.sets range).IsLegal t) (hu : (K.sets range).IsLegal u ∧ Whole may u)
      (le : (K.sets range).size t ≤ (K.sets range).size u) : Whole may t := by
    have ht' := groups_least α ν K may div sound t ((legal t).1 ht); rw [size, size] at le
    exact ht'.2.1 (ht'.1.antisymm (((groups_least α ν K may div sound u ((legal u).1 hu.1)).2.2 hu.2) ▸ le))
  have fst {β γ} [Preorder β] [Preorder γ] {x y : β ×ₗ γ} (h : x ≤ y) := Prod.Lex.monotone_fst _ _ h
  exact ⟨fun ⟨u, hu⟩ t ht => least ht.1 hu (fst (fst (fst (ht.2 u hu.1)))), fun ⟨u, hu⟩ t ht =>
    least (legal_early _ _ _ _ _ ht.1).1 ⟨(legal_early _ _ _ _ _ hu.1).1, hu.2⟩ (fst (ht.2 u hu.1))⟩

end NormalForm
