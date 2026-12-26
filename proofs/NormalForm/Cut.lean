import NormalForm.Edges

/-!
# A set of points has one cut into boxes

A box is fixed by its points (`box_unique`), so finitely many boxes fit in a finite set, and one of them is best. For
the same reason a box that is the whole set is the best one: a box inside it with as many points has the same points.
Of the order between boxes the proofs use only that more points come first, and that two boxes at one corner are never
level.
-/

namespace NormalForm

variable {m : ℕ}

theorem Box.mem_cells {b : Box m} {p : Point m} : p ∈ b.cells ↔ p ∈ b.points := List.mem_toFinset

theorem Box.Proper.corner_mem {b : Box m} (h : b.Proper) : b.corner ∈ b.cells := mem_cells.2 (mem_corner h.2)

/-- A box in canonical spelling is fixed by its set of points. -/
theorem Box.cells_inj {b c : Box m} (hb : b.Proper ∧ b.Canonical) (hc : c.Proper ∧ c.Canonical)
    (h : b.cells = c.cells) : b = c :=
  box_unique m b c hb.1 hc.1 hb.2 hc.2 fun p => by rw [← mem_cells, h, mem_cells]

/-- Two boxes at one corner are never level. -/
theorem Box.rank_inj {b c : Box m} (hd : b.corner = c.corner) (h : b.rank = c.rank) : b = c := by
  obtain ⟨d, s⟩ := b
  obtain ⟨e, t⟩ := c
  have h := congrArg (fun r => (ofLex (ofLex (ofLex r).2).2)) h
  have h1 : s.map (·.1) = t.map (·.1) := congrArg Prod.fst h
  have h2 : s.map (·.2) = t.map (·.2) := congrArg (fun r => OrderDual.ofDual r.2) h
  obtain rfl : d = e := hd
  have := congrArg₂ List.zip h1 h2
  simp only [List.zip_map', Prod.mk.eta, List.map_id'] at this
  rw [this]

theorem Box.IsBest.unique {left : Finset (Point m)} {b c : Box m} (hb : b.IsBest left) (hc : c.IsBest left) :
    b = c :=
  have hd := hb.1.unique hc.1
  rank_inj hd (le_antisymm (hb.2.2 c hd.symm hc.2.1) (hc.2.2 b hd hb.2.1))

/-- The least point alone fits, and finitely many boxes do. -/
theorem Box.exists_best {left : Finset (Point m)} (h : left.Nonempty) : ∃ b : Box m, b.IsBest left := by
  let d := left.min' h
  have hd : IsLeast (left : Set (Point m)) d := left.isLeast_min' h
  have finite : {b : Box m | b.corner = d ∧ b.Fits left}.Finite :=
    Set.Finite.of_injOn (f := cells) (t := left.powerset) (fun b hb => by simpa using hb.2.2.2)
      (fun b hb c hc => cells_inj ⟨hb.2.1, hb.2.2.1⟩ ⟨hc.2.1, hc.2.2.1⟩) (Finset.finite_toSet _)
  have point : (⟨d, []⟩ : Box m).Fits left :=
    ⟨⟨linearIndependent_empty_type (ι := Fin 0), by simp⟩, ⟨by simp, by simp⟩, by
      intro p hp
      rw [mem_nil.1 (mem_cells.1 hp)]
      exact hd.1⟩
  obtain ⟨b, ⟨hb, fits⟩, best⟩ := Set.exists_min_image _ rank finite ⟨_, rfl, point⟩
  exact ⟨b, hb ▸ hd, fits, fun c hc fc => best c ⟨hc.trans hb, fc⟩⟩

theorem cut_exists (S : Finset (Point m)) : ∃ boxes, IsCut S boxes := by
  induction S using Finset.strongInduction with
  | H S ih =>
    obtain rfl | h := S.eq_empty_or_nonempty
    · exact ⟨[], rfl⟩
    · obtain ⟨b, hb⟩ := Box.exists_best h
      obtain ⟨rest, hr⟩ := ih (S \ b.cells)
        (Finset.sdiff_ssubset hb.2.1.2.2 ⟨_, hb.2.1.1.corner_mem⟩)
      exact ⟨b :: rest, hb, hr⟩

theorem IsCut.unique : ∀ {S : Finset (Point m)} {bs cs : List (Box m)}, IsCut S bs → IsCut S cs → bs = cs
  | _, [], [], _, _ => rfl
  | _, [], _ :: _, h, h' => by cases (h : _ = ∅); simpa using h'.1.1.1
  | _, _ :: _, [], h, h' => by cases (h' : _ = ∅); simpa using h.1.1.1
  | _, b :: _, c :: _, h, h' => by
    obtain rfl := h.1.unique h'.1
    rw [h.2.unique h'.2]

theorem cut_unique : Statement.cut_unique := fun _ S =>
  (cut_exists S).elim fun boxes h => ⟨boxes, h, fun _ h' => h'.unique h⟩

/-- Every box of a cut lies in the points, in canonical spelling. -/
theorem IsCut.fits : ∀ {S : Finset (Point m)} {boxes : List (Box m)}, IsCut S boxes → ∀ b ∈ boxes, b.Fits S
  | _, _ :: _, h, b, hb => by
    obtain rfl | hb := List.mem_cons.1 hb
    · exact h.1.2.1
    · have := h.2.fits b hb
      exact ⟨this.1, this.2.1, this.2.2.trans Finset.sdiff_subset⟩

theorem cut_pieces : Statement.cut_pieces := fun _ _ _ h b hb => ⟨(h.fits b hb).1, (h.fits b hb).2.1⟩

theorem cut_partition : Statement.cut_partition := by
  intro m S boxes h
  induction boxes generalizing S with
  | nil => cases (h : S = ∅); simp
  | cons b rest ih =>
    obtain ⟨apart, all⟩ := ih _ h.2
    refine ⟨List.pairwise_cons.2 ⟨fun c hc => ?_, apart⟩, fun p => ?_⟩
    · exact Finset.disjoint_of_subset_right (h.2.fits c hc).2.2 Finset.disjoint_sdiff
    · have inside : p ∈ b.points → p ∈ S := fun hp => h.1.2.1.2.2 (Box.mem_cells.2 hp)
      have := all p
      rw [Finset.mem_sdiff, Box.mem_cells] at this
      simp only [List.mem_cons, exists_eq_or_imp, ← this]
      tauto

theorem cut_corners : Statement.cut_corners := by
  intro m S boxes h
  induction boxes generalizing S with
  | nil => exact .nil
  | cons b rest ih =>
    refine List.pairwise_cons.2 ⟨fun c hc => ?_, ih _ h.2⟩
    have fits := h.2.fits c hc
    have hc := Finset.mem_sdiff.1 (fits.2.2 fits.1.corner_mem)
    exact lt_of_le_of_ne (h.1.1.2 hc.1) fun e => hc.2 (e ▸ h.1.2.1.1.corner_mem)

/-- A box in canonical spelling is the best one in its own points. -/
theorem Box.best_self {c : Box m} (hc : c.Proper ∧ c.Canonical) : c.IsBest c.cells := by
  refine ⟨⟨hc.1.corner_mem, fun p hp => corner_le hc.2.1 (mem_cells.1 hp)⟩, ⟨hc.1, hc.2, subset_rfl⟩,
    fun b _ hb => ?_⟩
  obtain less | same := (Finset.card_le_card hb.2.2).lt_or_eq
  · exact (Prod.Lex.toLex_lt_toLex.2 (.inl less)).le
  · rw [cells_inj ⟨hb.1, hb.2.1⟩ hc (Finset.eq_of_subset_of_card_le hb.2.2 same.ge)]

theorem cut_box : Statement.cut_box := by
  intro m b hb
  obtain ⟨c, proper, canonical, same, _⟩ := box_exists m b hb
  have cells : b.cells = c.cells := Finset.ext fun p => by rw [Box.mem_cells, Box.mem_cells, same]
  have cut : IsCut b.cells [c] := cells ▸ ⟨Box.best_self ⟨proper, canonical⟩, Finset.sdiff_self _⟩
  exact ⟨c, proper, canonical, same, fun _ => ⟨fun h => h.unique cut, fun h => h ▸ cut⟩⟩

/-! ### Deciding it on examples

No theorem rests on this part. A box that fits has at most `m` sides, and each is a step between two of the points, so
there are finitely many boxes to compare with. -/

/-- The sides a box at the corner `d` can have where it fits in the points `left`. -/
def sidesIn (left : Finset (Point m)) (d : Point m) : Finset (Point m × ℕ) :=
  (left.image (· - d)).biUnion fun w =>
    ((Finset.range (left.card + 1)).filter fun n : ℕ => 2 ≤ n ∧ d + ((n : ℤ) - 1) • w ∈ left).image fun n => (w, n)

/-- Every point along a side is a point of the box. -/
theorem mem_side {d : Point m} {x : Point m × ℕ} {a : ℕ} (ha : a < x.2) :
    ∀ {s : List (Point m × ℕ)}, (∀ t ∈ s, 2 ≤ t.2) → x ∈ s → Mem (d + (a : ℤ) • x.1) d s
  | (v, n) :: s, hs, hx => by
    have hs' := fun t ht => hs t (List.mem_cons_of_mem _ ht)
    obtain rfl | hx := List.mem_cons.1 hx
    · exact mem_cons.2 ⟨a, ha, by simpa using mem_corner hs'⟩
    · exact mem_cons.2 ⟨0, by have := hs _ List.mem_cons_self; simp only at this; omega, by
        simpa using mem_side ha hs' hx⟩

theorem Box.Fits.side {left : Finset (Point m)} {b : Box m} (h : b.Fits left) {x : Point m × ℕ} (hx : x ∈ b.sides) :
    x ∈ sidesIn left b.corner := by
  have two := h.1.2 x hx
  have along {a : ℕ} (ha : a < x.2) : b.corner + (a : ℤ) • x.1 ∈ left :=
    h.2.2 (mem_cells.2 (mem_side ha h.1.2 hx))
  have few : x.2 ≤ left.card := by
    rw [← Finset.card_range x.2]
    refine Finset.card_le_card_of_injOn (fun a : ℕ => b.corner + (a : ℤ) • x.1)
      (fun a ha => along (Finset.mem_range.1 ha)) fun a _ a' _ e => ?_
    exact_mod_cast smul_left_injective ℤ (h.2.1.1 x hx).ne' (add_left_cancel e)
  simp only [sidesIn, Finset.mem_biUnion, Finset.mem_image, Finset.mem_filter, Finset.mem_range]
  refine ⟨x.1, ⟨_, along (a := 1) (by omega), by simp⟩, x.2, ⟨by omega, two, ?_⟩, rfl⟩
  have := along (a := x.2 - 1) (by omega)
  rwa [Nat.cast_sub (by omega), Nat.cast_one] at this

theorem Box.Proper.few_sides {b : Box m} (h : b.Proper) : b.sides.length ≤ m := by
  have h : LinearIndependent ℤ (M := Fin m → ℤ) fun i : Fin b.sides.length => b.sides[i].1 := h.1
  simpa using h.fintype_card_le_finrank

/-- Whether every list of at most `k` members of a set passes. -/
def decideLists {α : Type*} (O : Finset α) : ∀ (k : ℕ) (P : List α → Prop) [DecidablePred P],
    Decidable (∀ s, s.length ≤ k → (∀ x ∈ s, x ∈ O) → P s)
  | 0, P, _ => decidable_of_iff (P []) ⟨fun h s hs _ => by
        obtain rfl := List.length_eq_zero_iff.1 (Nat.le_zero.1 hs)
        exact h,
      fun h => h [] (by simp) (by simp)⟩
  | k + 1, P, _ =>
    have := fun x => decideLists O k fun s => P (x :: s)
    decidable_of_iff (P [] ∧ ∀ x ∈ O, ∀ s, s.length ≤ k → (∀ y ∈ s, y ∈ O) → P (x :: s)) <| by
      constructor
      · rintro ⟨h, _⟩ (_ | ⟨x, s⟩) hs hO
        · exact h
        · rename_i h'
          exact h' x (hO x List.mem_cons_self) s (by simpa using hs) fun y hy => hO y (List.mem_cons_of_mem _ hy)
      · exact fun h => ⟨h [] (by simp) (by simp), fun x hx s hs hO =>
          h (x :: s) (by simpa using hs) (by simpa using ⟨hx, hO⟩)⟩

instance (b : Box m) (left : Finset (Point m)) : Decidable (b.Fits left) :=
  decidable_of_iff (b.Canonical ∧ b.cells ⊆ left ∧ b.Proper) (by unfold Box.Fits; tauto)

theorem Box.rank_le_iff {b c : Box m} : b.rank ≤ c.rank ↔
    c.cells.card < b.cells.card ∨ b.cells.card = c.cells.card ∧ (b.sides.length < c.sides.length ∨
      b.sides.length = c.sides.length ∧ (b.sides.map (·.1) < c.sides.map (·.1) ∨
        b.sides.map (·.1) = c.sides.map (·.1) ∧ ¬ b.sides.map (·.2) < c.sides.map (·.2))) := by
  simp only [Box.rank, Prod.Lex.toLex_le_toLex, OrderDual.toDual_lt_toDual, OrderDual.toDual_inj,
    OrderDual.toDual_le_toDual, not_lt]

instance (b c : Box m) : Decidable (b.rank ≤ c.rank) := decidable_of_iff _ Box.rank_le_iff.symm

instance : DecidableLE (Point m) := fun x y => decidable_of_iff (¬ y < x) not_lt

instance (left : Finset (Point m)) (b : Box m) : Decidable (b.IsBest left) :=
  have := decideLists (sidesIn left b.corner) m fun s =>
    (⟨b.corner, s⟩ : Box m).Fits left → b.rank ≤ (⟨b.corner, s⟩ : Box m).rank
  decidable_of_iff ((b.corner ∈ left ∧ ∀ p ∈ left, b.corner ≤ p) ∧ b.Fits left ∧
      ∀ s : List (Point m × ℕ), s.length ≤ m → (∀ x ∈ s, x ∈ sidesIn left b.corner) →
        (⟨b.corner, s⟩ : Box m).Fits left → b.rank ≤ (⟨b.corner, s⟩ : Box m).rank) <|
    and_congr Iff.rfl <| and_congr_right' ⟨fun h c hc fits => by
      obtain ⟨d, s⟩ := c
      obtain rfl : d = b.corner := hc
      exact h s fits.1.few_sides (fun _ => fits.side) fits, fun h s _ _ => h _ rfl⟩

instance decideCut : ∀ (left : Finset (Point m)) (boxes : List (Box m)), Decidable (IsCut left boxes)
  | left, [] => inferInstanceAs (Decidable (left = ∅))
  | left, b :: rest =>
    have := decideCut (left \ b.cells) rest
    inferInstanceAs (Decidable (b.IsBest left ∧ IsCut (left \ b.cells) rest))

end NormalForm
