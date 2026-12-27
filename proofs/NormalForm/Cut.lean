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

instance Box.decidableFits (b : Box m) (left : Finset (Point m)) : Decidable (b.Fits left) :=
  decidable_of_iff (b.Canonical ∧ b.cells ⊆ left ∧ b.Proper) (by unfold Box.Fits; tauto)

theorem Box.rank_le_iff {b c : Box m} : b.rank ≤ c.rank ↔
    c.cells.card < b.cells.card ∨ b.cells.card = c.cells.card ∧ (b.sides.length < c.sides.length ∨
      b.sides.length = c.sides.length ∧ (b.sides.map (·.1) < c.sides.map (·.1) ∨
        b.sides.map (·.1) = c.sides.map (·.1) ∧ ¬ b.sides.map (·.2) < c.sides.map (·.2))) := by
  simp only [Box.rank, Prod.Lex.toLex_le_toLex, OrderDual.toDual_lt_toDual, OrderDual.toDual_inj,
    OrderDual.toDual_le_toDual, not_lt]

instance (b c : Box m) : Decidable (b.rank ≤ c.rank) := decidable_of_iff _ Box.rank_le_iff.symm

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
