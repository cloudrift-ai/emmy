import Mathlib.Data.DFinsupp.WellFounded
import NormalForm.Fewest

/-!
# The loop tree with the fewest loops, over every legal order of the nests

`Fewest` places each nest as early as the level rule does. Here a nest may stand later where that saves a loop. The
fewest loops come first. Then comes what `Fewest` compares next: the loops if only tied ones were shared. Then each nest
stands as early as it may, and last comes the least order of the loops.

The order of two nests is no part of the meaning. The only duty is that each load finds its cell stored. A load of what
came in, where the kernel stores that cell later, is given with the two nests exchanged: the store has to find it done.
-/

namespace NormalForm

variable {α κ ρ ν : Type}

namespace LoopSets

variable (K : LoopSets α ρ ν)

/-- **A legal order:** any order of the loops in each nest, and any places of the nests in which each load finds its cell
stored. Nests at one place with the same loop share it. -/
def IsLegal (t : LoopTree α ν) : Prop := Orders K.loops t.1 ∧ (K.written t.1).Written t.2

/-- The loops, and then the loops if only tied ones were shared. -/
noncomputable def few (t : LoopTree α ν) : ℕ ×ₗ ℕ := toLex (K.size t, K.tiedSize t)

/-- What is compared, from left to right: the loops, tied or not, the places of the nests from the outermost body inwards, and
the orders of the loops. -/
noncomputable def cost (t : LoopTree α ν) : ((ℕ ×ₗ ℕ) ×ₗ Lex (ℕ → Lex (ν → ℕ))) ×ₗ Lex (ν → List α) :=
  toLex (toLex (K.few t, toLex fun d => toLex (t.2 d)), toLex t.1)

/-- The same with the last two exchanged: the orders of the loops first, and then the places. -/
noncomputable def costByOrder (t : LoopTree α ν) : ((ℕ ×ₗ ℕ) ×ₗ Lex (ν → List α)) ×ₗ Lex (ℕ → Lex (ν → ℕ)) :=
  toLex (toLex (K.few t, toLex t.1), toLex fun d => toLex (t.2 d))

/-- **The pick over all legal orders.** -/
def Best [LinearOrder α] [LinearOrder ν] (t : LoopTree α ν) : Prop := K.IsLegal t ∧ ∀ u, K.IsLegal u → K.cost t ≤ K.cost u

/-- **The other pick:** the least orders of the loops first. Which of the two is written is open. -/
def BestByOrder [LinearOrder α] [LinearOrder ν] (t : LoopTree α ν) : Prop :=
  K.IsLegal t ∧ ∀ u, K.IsLegal u → K.costByOrder t ≤ K.costByOrder u

/-- **No later place saves a loop:** for each order of the loops, the tree of the level rule has the fewest, tied or not, of all
legal trees with that order. A search can test it, one order after another. -/
def NoGain : Prop := ∀ t u, K.IsTree t → K.IsLegal u → t.1 = u.1 → K.few t ≤ K.few u

end LoopSets

/-! ## What is proved -/

namespace Statement

/-- **What a legal order is.** The places are a way to write the kernel exactly when each load is behind its store: at some
depth the two nests share all loops outside, in one trip of them, and there the writer's statement is the earlier one, or
they share this loop too and the writer's trip of it is the earlier one. -/
def legal_exactly : Prop :=
  ∀ (κ ν : Type) (K : Nests κ ν) (place : ℕ → ν → ℕ), K.Written place ↔ ∀ l ∈ K.loads,
    ∃ d, K.Together place d l.reader l.writer ∧ l.Same d ∧ (place d l.writer < place d l.reader ∨
      K.Together place (d + 1) l.reader l.writer ∧ l.trip.getD d .eq = .lt)

/-- **One pick,** for exactly the kernels that some legal order can write. -/
def legal_one : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν), (∃ t, K.IsLegal t) ↔ ∃! t, K.Best t

/-- **The level rule is the earliest.** Its tree is legal, and of all legal trees with the same orders of the loops it has the
earliest places. Where no later place saves a loop, the pick stands by the level rule. -/
def legal_early : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν),
    (∀ t, K.IsTree t → K.IsLegal t ∧ ∀ place, K.IsLegal (t.1, place) →
      toLex (fun d => toLex (t.2 d)) ≤ toLex fun d => toLex (place d)) ∧
    (K.NoGain → ∀ t, K.Best t → K.IsTree t)

/-- **One pick with the orders first,** for the same kernels. -/
def by_order_one : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν), (∃ t, K.IsLegal t) ↔ ∃! t, K.BestByOrder t

/-- **With the orders first, the pick is that of `Fewest` exactly when it stands by the level rule.** Where no later place saves
a loop it always does. For `Best` that is not so: see the last kernel of the examples over all legal orders. -/
def by_order_agrees : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν),
    (∀ t, K.BestByOrder t → (K.Pick t ↔ K.IsTree t)) ∧ (K.NoGain → ∀ t, K.BestByOrder t ↔ K.Pick t)

/-- **The places follow from who shares.** In the pick, the places at each depth are the least that the loads allow and that keep
together what shares a loop there. So a nest is late only to share, and a search tries which nests share, and no places. -/
def legal_groups : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν) (t : LoopTree α ν), K.Best t → ∀ d,
    IsLeast {p ∈ (K.written t.1).At t.2 d | ∀ a b, (K.written t.1).Together t.2 (d + 1) a b → p a = p b} (t.2 d)

/-- **Loops that nothing tells apart,** as in `fewest_swap`: in the first nest that has them, the pick has the lesser outside. -/
def legal_swap : Prop :=
  ∀ (α ρ ν : Type) [LinearOrder α] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν) (x y : α),
    let swap (order : ν → List α) (a : ν) : List α := (order a).map (Equiv.swap x y)
    (∀ a, x ∈ K.loops a ↔ y ∈ K.loops a) → (∀ outer z, K.ends (outer.map (Equiv.swap x y)) (Equiv.swap x y z) = K.ends outer z) →
    (∀ order, K.loads (swap order) = K.loads order) →
      ∀ t, K.Best t → x < y → ∀ a, (∀ b < a, x ∉ K.loops b) → ¬ [y, x].Sublist (t.1 a)

end Statement

/-! ## The proofs -/

theorem legal_exactly : Statement.legal_exactly := fun κ ν K p => by
  refine ⟨levels_legal κ ν K p, fun h d => ?_⟩
  have behind {l} (hl : l ∈ K.loads) (t : K.Together p d l.reader l.writer) (s : l.Same d) : p d l.writer < p d l.reader ∨
      p d l.writer = p d l.reader ∧ K.SameLoop d l.reader l.writer ∧ l.trip.getD d .eq ≠ .gt := by
    obtain ⟨e, t', s', r⟩ := h l hl
    rcases lt_trichotomy e d with lt | rfl | lt
    · exact (r.elim (fun r => r.ne (t e lt).2.symm) fun r => nomatch (s e lt).symm.trans r.2).elim
    · exact r.imp_right fun r => ⟨(r.1 e e.lt_succ_self).2.symm, (r.1 e e.lt_succ_self).1, by rw [r.2]; decide⟩
    · exact .inr ⟨(t' d lt).2.symm, (t' d lt).1, by rw [s' d lt]; decide⟩
  refine ⟨?_, ?_⟩ <;> rintro _ _ ⟨t, l, hl, rfl, rfl, s⟩
  exacts [(behind hl t s).elim le_of_lt (·.1.le), (behind hl t s.1).resolve_right fun r => s.2.elim r.2.2 (· r.2.1)]

namespace Nests

variable {K : Nests κ ν}

/-- What stays together leaves no more loops. -/
theorem fewer [Finite ν] {p q : ℕ → ν → ℕ} (h : ∀ d a b, K.Together p d a b → K.Together q d a b) :
    (places (K.path q)).ncard ≤ (places (K.path p)).ncard := by
  have key (r d a b) (hd : d ≤ (K.loops a).length) := (levels_shared κ ν K r).1 d a b hd
  let f (n : List (κ × ℕ)) := {m | ∃ a, m = (K.path q a).take n.length ∧ n = (K.path p a).take n.length ∧ n.length ≤ (K.loops a).length}
  have one {n m m'} (h₁ : m ∈ f n) (h₂ : m' ∈ f n) : m = m' := by
    obtain ⟨⟨a, rfl, e, l⟩, b, rfl, e', _⟩ := And.intro h₁ h₂
    exact (key q _ _ _ l).1 (h _ _ _ ((key p _ _ _ l).2 (e.symm.trans e')))
  have sub : places (K.path q) ⊆ (fun n => Classical.epsilon (· ∈ f n)) '' places (K.path p) := fun m ⟨ne, a, pre⟩ => ?_
  · exact (Set.ncard_le_ncard sub ((places_finite _).image _)).trans (Set.ncard_image_le (places_finite _))
  have len : m.length ≤ (K.loops a).length := by simpa [path] using pre.length_le
  have size : ((K.path p a).take m.length).length = m.length := by simpa [path] using len
  have mem : m ∈ f ((K.path p a).take m.length) := ⟨a, by rw [size]; exact List.prefix_iff_eq_take.1 pre, by rw [size], by rwa [size]⟩
  exact ⟨_, ⟨List.ne_nil_of_length_pos (size.symm ▸ List.length_pos_iff.2 ne), a, List.take_prefix ..⟩, one (Classical.epsilon_spec ⟨m, mem⟩) mem⟩

/-- **Other places at one depth.** They respect the loads, and what shares a loop there still does. Then the kernel can be written
with them, and all that was together stays so: where two loops become one, the body of the earlier one comes first. -/
theorem Written.moved [Finite ν] {p : ℕ → ν → ℕ} (h : K.Written p) {d : ℕ} {q : ν → ℕ} (hq : q ∈ K.At p d)
    (keep : ∀ a b, K.Together p (d + 1) a b → q a = q b) :
    ∃ r, K.Written r ∧ (∀ e < d, r e = p e) ∧ r d = q ∧ ∀ {γ : Type} (T : Nests γ ν),
      (∀ e a b, T.Together p e a b → K.Together p e a b) → ∀ e a b, T.Together p e a b → T.Together r e a b := by
  obtain ⟨N, hN⟩ := (Set.finite_range (p (d + 1))).bddAbove
  let r e := if e = d then q else if e = d + 1 then fun a => (N + 1) * p d a + p (d + 1) a else p e
  have out e (he : e ≠ d) (he' : e ≠ d + 1) : r e = p e := by simp [r, he, he']
  have at_ : r d = q := by simp [r]
  have next a : r (d + 1) a = (N + 1) * p d a + p (d + 1) a := by simp [r]
  have stay {γ : Type} (T : Nests γ ν) (sub : ∀ e a b, T.Together p e a b → K.Together p e a b) e a b (t : T.Together p e a b) :
      T.Together r e a b := fun j hj => ⟨(t j hj).1, by
    by_cases hd : j = d
    · subst hd; rw [at_]; exact keep a b (sub _ a b fun i hi => t i (by omega))
    by_cases hd' : j = d + 1
    · subst hd'; rw [next, next, (t d (by omega)).2, (t _ hj).2]
    · rw [out j hd hd']; exact (t j hj).2⟩
  have all := stay K fun _ _ _ => id
  refine ⟨r, (legal_exactly _ _ K r).2 fun l hl => ?_, fun e he => out e (by omega) (by omega), at_, stay⟩
  obtain ⟨e, t, s, lt | ⟨t', lt⟩⟩ := (legal_exactly _ _ K p).1 h l hl
  rotate_left
  · exact ⟨e, all e _ _ t, s, .inr ⟨all _ _ _ t', lt⟩⟩
  have t' := all e _ _ t
  by_cases hd : e = d
  · subst hd
    rcases (hq.1 _ _ ⟨t, l, hl, rfl, rfl, s⟩).lt_or_eq with less | eq
    · exact ⟨e, t', s, .inl (at_ ▸ less)⟩
    have no := not_or.1 fun no => (hq.2 _ _ ⟨t, l, hl, rfl, rfl, s, no⟩).ne eq
    have both := together_succ.2 ⟨t', not_not.1 no.2, at_ ▸ eq.symm⟩
    rcases trip : l.trip.getD e .eq
    · exact ⟨e, t', s, .inr ⟨both, trip⟩⟩
    · refine ⟨e + 1, both, Nat.forall_lt_succ_right.2 ⟨s, trip⟩, .inl ?_⟩
      have := hN ⟨l.writer, rfl⟩; have := Nat.mul_le_mul_left (N + 1) (Nat.succ_le_of_lt lt)
      rw [Nat.mul_succ] at this; rw [next, next]; omega
    · exact absurd trip no.1
  refine ⟨e, t', s, .inl ?_⟩
  by_cases hd' : e = d + 1
  · subst hd'; rw [next, next, (t d (by omega)).2]; omega
  · rwa [out e hd hd']

end Nests

namespace LoopSets

variable {K : LoopSets α ρ ν}

/-- Nests that share tied loops share them by their ends too. -/
theorem tied_together (order : ν → List α) (p : ℕ → ν → ℕ) d a b (t : Nests.Together ⟨order, K.loads order⟩ p d a b) :
    (K.written order).Together p d a b := fun e he => ⟨by
  have same : (order a).take e = (order b).take e := List.ext_getElem? fun i => by
    by_cases hi : i < e; exacts [by simp [hi, (t i (hi.trans he)).1.2], by simp [hi]]
  refine ⟨by simpa [written] using (t e he).1.1, ?_⟩
  simp only [written, List.getElem?_mapIdx, (t e he).1.2, same], (t e he).2⟩

/-- No more loops, tied or not, where all that was together stays so. -/
theorem no_more [Finite ν] {order : ν → List α} {p q : ℕ → ν → ℕ} (h : ∀ {γ : Type} (T : Nests γ ν),
      (∀ d a b, T.Together p d a b → (K.written order).Together p d a b) → ∀ d a b, T.Together p d a b → T.Together q d a b) :
    K.size (order, q) ≤ K.size (order, p) ∧ K.tiedSize (order, q) ≤ K.tiedSize (order, p) :=
  ⟨Nests.fewer (h _ fun _ _ _ => id), Nests.fewer (h _ (tied_together order p))⟩

end LoopSets

theorem legal_groups : Statement.legal_groups := fun α ρ ν _ _ _ K t ht d => by
  refine ⟨⟨ht.1.2 d, fun a b h => (h d d.lt_succ_self).2⟩, fun q ⟨hq, keep⟩ => ?_⟩
  have low : t.2 d ⊓ q ∈ (K.written t.1).At t.2 d :=
    ⟨fun y x l => inf_le_inf ((ht.1.2 d).1 y x l) (hq.1 y x l), fun y x l => min_lt_min ((ht.1.2 d).2 y x l) (hq.2 y x l)⟩
  obtain ⟨r, legal, out, at_, stay⟩ := ht.1.2.moved low fun a b h => congrArg₂ min (h d d.lt_succ_self).2 (keep a b h)
  have few := K.no_more stay
  by_contra no
  refine (ht.2 (t.1, r) ⟨ht.1.1, legal⟩).not_gt (Prod.Lex.toLex_lt_toLex.2 (.inl ?_))
  refine Prod.Lex.toLex_strictMono (Prod.mk_lt_mk.2 (.inr ⟨Prod.Lex.toLex_mono few, d, fun j hj => congrArg toLex (out j hj), ?_⟩))
  exact Pi.toLex_strictMono (at_.trans_lt (lt_of_le_of_ne inf_le_left fun e => no (inf_eq_left.1 e)))

theorem legal_early : Statement.legal_early := fun α ρ ν _ _ _ K => by
  have first t (ht : K.IsTree t) : K.IsLegal t ∧ ∀ place, K.IsLegal (t.1, place) →
      toLex (fun d => toLex (t.2 d)) ≤ toLex fun d => toLex (place d) := ⟨⟨ht.1, fun d => (ht.2 d).1⟩, fun _ h =>
    not_lt.1 fun ⟨_, same, lt⟩ => lt.not_ge (Pi.toLex_monotone ((ht.2 _).2 (Nests.at_congr (fun j hj => (same j hj).symm) ▸ h.2 _)))⟩
  refine ⟨first, fun few t ht => ?_⟩
  obtain ⟨level, rule, _⟩ := (levels_by_depth ρ ν _).1 ⟨t.2, ht.1.2⟩
  have le : K.cost (t.1, level) ≤ K.cost t := Prod.Lex.toLex_mono
    ⟨Prod.Lex.toLex_mono ⟨few _ t ⟨ht.1.1, rule⟩ ht.1 rfl, (first (t.1, level) ⟨ht.1.1, rule⟩).2 t.2 ht.1⟩, le_rfl⟩
  exact ⟨ht.1.1, (congrArg (fun r => (ofLex (ofLex r).1).2) (le.antisymm (ht.2 _ (first (t.1, level) ⟨ht.1.1, rule⟩).1)) : level = t.2) ▸ rule⟩

/-- For one order of the loops there are least places. -/
theorem least_places [LinearOrder ν] [Finite ν] {K : LoopSets α ρ ν} {o : ν → List α} (some : ∃ q, K.IsLegal (o, q)) :
    ∃ p, K.IsLegal (o, p) ∧ ∀ q, K.IsLegal (o, q) →
      toLex (K.few (o, p), toLex fun d => toLex (p d)) ≤ toLex (K.few (o, q), toLex fun d => toLex (q d)) := by
  obtain ⟨n, hn⟩ : ∃ n, ∀ a, (K.loops a).card < n :=
    (Set.finite_range fun a => (K.loops a).card).bddAbove.imp' (· + 1) fun n hn a => Nat.lt_succ_of_le (hn ⟨a, rfl⟩)
  -- The least up to a depth that no nest has. From there on they are put to 0.
  obtain ⟨f, hf, best⟩ := exists_minimalFor_of_wellFoundedLT (fun q => K.IsLegal (o, q))
    (fun q => toLex (K.few (o, q), toLex fun d : Fin n => toLex (q d))) some
  let p d := if d < n then f d else 0
  have stay {γ : Type} (T : Nests γ ν) d a b (h : T.Together f d a b) : T.Together p d a b := fun e he =>
    ⟨(h e he).1, by by_cases hn : e < n <;> simp [p, hn, (h e he).2]⟩
  have le : K.few (o, p) ≤ K.few (o, f) := Prod.Lex.toLex_mono (K.no_more fun T _ => stay T)
  refine ⟨p, ⟨hf.1, (legal_exactly _ _ _ _).2 fun l hl => ?_⟩, fun q hq => not_lt.1 fun lt => ?_⟩
  · obtain ⟨e, t, s, r⟩ := (legal_exactly _ _ _ _).1 hf.2 l hl
    have he : e < n := not_le.1 fun no => (t _ ((hn l.reader).trans_le no)).1.1.ne (by simp [LoopSets.written, (hf.1.listed _).length_eq])
    exact ⟨e, stay _ _ _ _ t, s, r.imp (by simpa [p, he] using ·) fun r => ⟨stay _ _ _ _ r.1, r.2⟩⟩
  · refine absurd (Prod.Lex.toLex_lt_toLex.2 ?_) fun h => h.not_ge (best hq (le_of_lt h))
    obtain lt | ⟨e, d, same, lt⟩ := Prod.Lex.toLex_lt_toLex.1 lt
    · exact .inl (lt.trans_le le)
    have hd : d < n := not_le.1 fun no => lt.not_ge (Pi.toLex_monotone (show p d ≤ q d by simp [p, no.not_gt]))
    exact (e.trans_le le).lt_or_eq.imp id fun e =>
      ⟨e, ⟨d, hd⟩, fun j hj => by simpa [p] using same j hj, lt.trans_eq (congrArg toLex (by simp [p, hd]))⟩

/-- There is one least tree, whatever is compared after the loops, if for one order of the loops it is the places. -/
theorem one_least {γ : Type} [LinearOrder γ] [LinearOrder ν] [Finite ν] (K : LoopSets α ρ ν) (cost : LoopTree α ν → γ)
    (inj : cost.Injective) (mono : ∀ o p q, toLex (K.few (o, p), toLex fun d => toLex (p d)) ≤
      toLex (K.few (o, q), toLex fun d => toLex (q d)) → cost (o, p) ≤ cost (o, q)) :
    (∃ t, K.IsLegal t) ↔ ∃! t, K.IsLegal t ∧ ∀ u, K.IsLegal u → cost t ≤ cost u := by
  refine ⟨fun ⟨t, ht⟩ => ?_, fun ⟨t, ht, _⟩ => ⟨t, ht.1⟩⟩
  choose! p hp best using fun o (h : ∃ q, K.IsLegal (o, q)) => least_places h
  obtain ⟨o, ho, least⟩ := Set.exists_min_image {o | ∃ q, K.IsLegal (o, q)} (fun o => cost (o, p o))
    ((orders_finite K.loops).subset fun _ ⟨_, h⟩ => h.1) ⟨t.1, t.2, ht⟩
  have all u (hu : K.IsLegal u) : cost (o, p o) ≤ cost u := (least u.1 ⟨_, hu⟩).trans (mono _ _ _ (best _ ⟨_, hu⟩ _ hu))
  exact ⟨_, ⟨hp o ho, all⟩, fun u hu => inj ((hu.2 _ (hp o ho)).antisymm (all u hu.1))⟩

theorem legal_one : Statement.legal_one := fun _ _ _ _ _ _ K => one_least K K.cost
  (fun _ _ e => Prod.ext (congrArg (fun r => (ofLex r).2) e) (congrArg (fun r => (ofLex (ofLex r).1).2) e))
  fun _ _ _ le => Prod.Lex.toLex_mono ⟨le, le_rfl⟩

theorem by_order_one : Statement.by_order_one := fun _ _ _ _ _ _ K => one_least K K.costByOrder
  (fun _ _ e => Prod.ext (congrArg (fun r => (ofLex (ofLex r).1).2) e) (congrArg (fun r => (ofLex r).2) e))
  fun _ _ _ le => Prod.Lex.toLex_le_toLex.2 ((Prod.Lex.toLex_le_toLex.1 le).imp (fun lt => Prod.Lex.toLex_lt_toLex.2 (.inl lt))
    fun ⟨e, le⟩ => ⟨congrArg (fun n => toLex (n, _)) e, le⟩)

theorem by_order_agrees : Statement.by_order_agrees := fun α ρ ν _ _ _ K => by
  have first := (legal_early α ρ ν K).1
  have fewer t (ht : K.BestByOrder t) (tree : K.IsTree t) : K.Pick t := ⟨tree, fun u hu => by
    have := (Prod.Lex.toLex_le_toLex.1 (ht.2 u (first u hu).1)).elim le_of_lt (·.1.le)
    simp only [LoopSets.rank, LoopSets.few, Prod.Lex.toLex_le_toLex, Prod.Lex.toLex_lt_toLex, EmbeddingLike.apply_eq_iff_eq, Prod.mk.injEq] at this ⊢
    tauto⟩
  refine ⟨fun t ht => ⟨(·.1), fewer t ht⟩, fun gain => ?_⟩
  have by_rule t (ht : K.BestByOrder t) : K.Pick t := fewer t ht (by
    obtain ⟨level, rule, _⟩ := (levels_by_depth ρ ν _).1 ⟨t.2, ht.1.2⟩
    have tree : K.IsTree (t.1, level) := ⟨ht.1.1, rule⟩
    have le : K.costByOrder (t.1, level) ≤ K.costByOrder t := Prod.Lex.toLex_mono
      ⟨Prod.Lex.toLex_mono ⟨gain _ t tree ht.1 rfl, le_rfl⟩, (first _ tree).2 t.2 ht.1⟩
    exact ⟨ht.1.1, (congrArg (fun r => (ofLex r).2) (le.antisymm (ht.2 _ (first _ tree).1)) : level = t.2) ▸ rule⟩)
  refine fun t => ⟨by_rule t, fun h => ?_⟩
  obtain ⟨u, hu, _⟩ := (by_order_one α ρ ν K).1 ⟨t, (first t h.1).1⟩
  exact ((fewest_one α ρ ν K).1 ⟨t.1, h.1.1, t.2, fun d => (h.1.2 d).1⟩).unique (by_rule u hu) h ▸ hu

theorem legal_swap : Statement.legal_swap := fun α ρ ν _ _ _ K x y => by
  intro swap both ends loads t ht lt a first sub
  obtain ⟨orders, same, s, s'⟩ := K.swapped both ends loads t ht.1.1
  refine (ht.2 (swap t.1, t.2) ⟨orders, same ▸ ht.1.2⟩).not_gt (Prod.Lex.toLex_lt_toLex.2 (.inr ⟨?_, ht.1.1.swap_less both lt first sub⟩))
  exact congrArg₂ (fun n m => toLex (toLex (n, m), toLex fun d => toLex (t.2 d))) s s'

end NormalForm
