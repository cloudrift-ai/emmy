import Mathlib.Data.List.Nodup
import Mathlib.Data.List.Perm.Subperm
import NormalForm.Edges

/-!
# Facts about joining and sharing

Each stands apart from the others, and from the kernels.
-/

namespace NormalForm

variable {m : ℕ}

/-! ### Boxes -/

/-- Both have a canonical spelling, and it is one. -/
theorem box_sides : Statement.box_sides := by
  intro m b c hb hc h
  obtain ⟨b', pb, cb, sb, eb⟩ := box_exists m b hb
  obtain ⟨c', pc, cc, sc, ec⟩ := box_exists m c hc
  obtain rfl := box_unique m b' c' pb pc cb cc fun p => (sb p).symm.trans ((h p).trans (sc p))
  exact eb.symm.trans ec

theorem box_corner : Statement.box_corner := fun _ _ hb cb => ⟨mem_corner hb.2, fun _ => corner_le cb.1⟩

/-! ### Stores that fill a box -/

/-- The points passed are all different, all in the box, and as many as its points. So they are its points. -/
theorem stores_fill : Statement.stores_fill := by
  intro T P C V trips box pass f g inside once count
  have passed : (trips.map pass).Perm box :=
    (List.subperm_of_subset (List.Nodup.of_map f (by simpa [Function.comp_def] using once))
      (by simpa [List.subset_def] using inside)).perm_of_length_le (by simp [count])
  refine ⟨fun p hp => ?_, (passed.map f).nodup_iff.1 (by simpa [Function.comp_def] using once), ?_⟩
  · obtain ⟨t, ht, rfl⟩ := List.mem_map.1 (passed.mem_iff.2 hp)
    exact ⟨t, ⟨ht, rfl⟩, fun u hu => List.inj_on_of_nodup_map once hu.1 ht (congrArg f hu.2)⟩
  · simpa [Function.comp_def] using passed.map fun p => (f p, g p)

/-! ### Rules that ignore the order of the columns -/

theorem reorder_injective (σ : Equiv.Perm (Fin m)) : Function.Injective (reorder σ) :=
  Set.image_injective.2 fun p q h => funext fun i => by simpa using congrFun h (σ.symm i)

theorem ignores_image : Statement.ignores_image := by
  intro m rule σ S h hS g
  have : rule S = reorder σ '' rule S := by rw [← h, hS]
  conv_rhs => rw [this]
  exact (reorder_injective σ).mem_set_image.symm

theorem point_eq {a b c d : ℤ} : point a b = point c d ↔ a = c ∧ b = d :=
  ⟨fun h => ⟨congrFun h 0, congrFun h 1⟩, fun h => by rw [h.1, h.2]⟩

theorem swap_point (i j : ℤ) : (toLex fun k => ofLex (point i j) (Equiv.swap 0 1 k)) = point j i :=
  funext fun k => by fin_cases k <;> rfl

theorem swap_pair (a b c d : ℤ) :
    reorder (Equiv.swap 0 1) {point a b, point c d} = {point b a, point d c} := by
  simp only [reorder, Set.image_pair, swap_point]

theorem swap_bend : reorder (Equiv.swap 0 1) bend = bend := by
  simp only [reorder, bend, Set.image_insert_eq, Set.image_singleton, swap_point]
  rw [Set.pair_comm]

/-- The three points are no box: a box is the same from its far corner, and the bend is not. -/
theorem bend_no_box (b : Box 2) : bend ≠ {p | p ∈ b.points} := by
  intro h
  let points := [point 0 0, point 1 0, point 0 1]
  have mem (p) : Mem p b.corner b.sides ↔ p ∈ points := by
    change p ∈ b.points ↔ _
    simpa [bend, points] using (Set.ext_iff.1 h p).symm
  obtain ⟨c, hc⟩ := across b.corner b.sides
  simp only [mem] at hc
  have first : c ∈ points := by simpa [show point 0 0 = 0 by decide] using hc (point 0 0) (by decide)
  exact (by decide : ∀ c ∈ points, ¬ ∀ p ∈ points, c - p ∈ points) c first hc

theorem bend_sides : Statement.bend_sides := by
  intro rule h
  have both : {point 0 0, point 1 0} ∈ rule bend ↔ {point 0 0, point 0 1} ∈ rule bend := by
    rw [ignores_image 2 rule _ _ h swap_bend, swap_pair]
  refine ⟨both, fun sub apart box g hg => ?_⟩
  have neither : {point 0 0, point 1 0} ∉ rule bend := fun h1 => by
    have := apart _ h1 _ (both.1 h1) (point 0 0) (by simp) (by simp)
    simpa [point_eq] using Set.ext_iff.1 this (point 1 0)
  have only {p} (hp : p ∈ g) : p = point 0 0 ∨ p = point 1 0 ∨ p = point 0 1 := sub g hg hp
  have is {s : Set (Point 2)} (h1 : ∀ p ∈ s, p ∈ g) (h2 : ∀ p ∈ g, p ∈ s) : g = s := Set.Subset.antisymm h2 h1
  by_cases h0 : point 0 0 ∈ g <;> by_cases h1 : point 1 0 ∈ g <;> by_cases h2 : point 0 1 ∈ g
  · obtain ⟨b, _, hb⟩ := box g hg
    have : bend ⊆ g := by rintro p (rfl | rfl | rfl) <;> assumption
    exact absurd ((Set.Subset.antisymm this (sub g hg)).trans hb) (bend_no_box b)
  · refine absurd (is (s := {point 0 0, point 1 0}) (by simp [*]) fun p hp => ?_ : g = _) fun e => neither (e ▸ hg)
    rcases only hp with rfl | rfl | rfl <;> first | contradiction | simp
  · refine absurd (is (s := {point 0 0, point 0 1}) (by simp [*]) fun p hp => ?_ : g = _)
      fun e => neither (both.2 (e ▸ hg))
    rcases only hp with rfl | rfl | rfl <;> first | contradiction | simp
  · refine .inl fun p hp q hq => ?_
    rcases only hp with rfl | rfl | rfl <;> rcases only hq with rfl | rfl | rfl <;> first | rfl | contradiction
  · refine .inr (is (by simp [*]) fun p hp => ?_)
    rcases only hp with rfl | rfl | rfl <;> first | contradiction | simp
  all_goals
    refine .inl fun p hp q hq => ?_
    rcases only hp with rfl | rfl | rfl <;> rcases only hq with rfl | rfl | rfl <;> first | rfl | contradiction

theorem bend_diagonal : Statement.bend_diagonal := by
  refine ⟨⟨⟨point 0 1, [(point 1 (-1), 2)]⟩, by decide, ?_⟩,
    fun S => {g | S = bend ∧ g = {point 1 0, point 0 1}}, fun S => ?_, by simp⟩
  · have : (⟨point 0 1, [(point 1 (-1), 2)]⟩ : Box 2).points = [point 0 1, point 1 0] := by decide
    ext p
    simp [this, or_comm]
  · have : reorder (Equiv.swap 0 1) S = bend ↔ S = bend := by
      conv_lhs => rw [← swap_bend]
      exact (reorder_injective _).eq_iff
    have pair : reorder (Equiv.swap 0 1) {point 1 0, point 0 1} = {point 1 0, point 0 1} := by
      rw [swap_pair, Set.pair_comm]
    ext g
    constructor
    · rintro ⟨hS, rfl⟩
      exact ⟨_, ⟨this.1 hS, rfl⟩, pair⟩
    · rintro ⟨_, ⟨hS, rfl⟩, rfl⟩
      exact ⟨this.2 hS, pair⟩

/-! ### Legal depths of sharing -/

/-- Lists in order stay in order when both are cut one shorter: where the shorter ones differ, so do the longer ones, in
the same place. -/
theorem take_lt : ∀ (d : ℕ) (x y : Trip), x.take d < y.take d → x.take (d + 1) < y.take (d + 1)
  | 0, _, _, h => by simp at h
  | _ + 1, _, [], h => by simp at h
  | _ + 1, [], _ :: _, _ => by simp
  | d + 1, a :: x, b :: y, h => by
    rw [List.take_succ_cons, List.take_succ_cons, List.cons_lt_cons_iff] at h ⊢
    exact h.imp_right fun h => ⟨h.1, take_lt d x y h.2⟩

theorem legal_outward : Statement.legal_outward := fun _ =>
  ⟨fun _ _ => by simp, fun d h s hs => not_lt.1 fun lt => (h s hs).not_gt (take_lt d _ _ lt)⟩

/-- The walk from a legal depth ends at a legal one, and the next is not legal unless no loop is left. -/
theorem shareFrom_stops (dependences : List (Trip × Trip)) : ∀ (more d : ℕ), LegalToShare dependences d →
    let D := shareFrom dependences d more
    D ≤ d + more ∧ LegalToShare dependences D ∧ (D = d + more ∨ ¬ LegalToShare dependences (D + 1))
  | 0, _, h => ⟨le_rfl, h, .inl rfl⟩
  | more + 1, d, h => by
    by_cases next : LegalToShare dependences (d + 1)
    · simpa [shareFrom, next, Nat.add_right_comm, Nat.add_assoc, Nat.add_comm 1] using
        shareFrom_stops dependences more (d + 1) next
    · simp [shareFrom, next, h]

theorem legal_depths : Statement.legal_depths := by
  intro dependences loops
  obtain ⟨zero, down⟩ := legal_outward dependences
  have down {d e} (h : d ≤ e) : LegalToShare dependences e → LegalToShare dependences d := by
    induction h with
    | refl => exact id
    | step _ ih => exact ih ∘ down _
  obtain ⟨le, legal, stop⟩ := shareFrom_stops dependences loops 0 zero
  refine ⟨by simpa using le, fun d hd => ⟨fun h => ?_, fun h => down h legal⟩⟩
  by_contra lt
  exact stop.elim (fun e => by omega) fun no => no (down (by omega) h)

end NormalForm
