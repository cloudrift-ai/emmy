import NormalForm.OnePlace
import NormalForm.Tied
import NormalForm.Examples.OneVariable

/-!
# Places whose cell is a whole-number sum of the loops
-/

namespace NormalForm.Examples

/-- The point `(z)`. -/
def point1 (z : ℤ) : Point 1 := toLex ![z]

/-- `O[i, j]` over 2 by 4. -/
def upright : Place 2 2 := ⟨![2, 4], point 0 0, ![point 1 0, point 0 1]⟩

/-- `O[i, 3 - j]` with the loop over `j` around the loop over `i`. -/
def turned : Place 2 2 := ⟨![4, 2], point 0 3, ![point 0 (-1), point 1 0]⟩

-- They read the same cells, since their boxes have one spelling: the edges `(0, 1)` by 4 and `(1, 0)` by 2.
example : upright.Proper ∧ turned.Proper := by decide
#guard turned.box.spelling = ⟨point 0 0, [(point 0 1, 4), (point 1 0, 2)]⟩
example : upright.cells = turned.cells :=
  (same_cells _ _ _ upright turned (by decide) (by decide)).2 (congrArg₂ Box.mk (by decide) (by decide))

-- The link between the trips: `(i, j)` of the first is `(3 - j, i)` of the second. No other map keeps the cell.
example : ∀ x ∈ upright.trips, ![3 - x 1, x 0] ∈ turned.trips ∧ turned.cell ![3 - x 1, x 0] = upright.cell x := by decide

/-- `X[8 * i + k]` with `k` below 8, and `X[t]` over 32. -/
def flat : Place 2 1 := ⟨![4, 8], point1 0, ![point1 8, point1 1]⟩
def straight : Place 1 1 := ⟨![32], point1 0, ![point1 1]⟩

-- They read the same cells, each once. But the columns 8 and 1 depend on each other, so the first is no proper place and
-- `same_cells` says nothing of it. Its one coordinate has to be read as the two digits first.
example : straight.Proper ∧ ¬ flat.Proper := by decide
#guard flat.cells = straight.cells ∧ flat.reads = straight.reads
#guard flat.box.spelling ≠ straight.box.spelling

/-- `X[2 * i + 3 * k]` over 2 by 2: the cells 0, 2, 3 and 5. -/
def gaps : Place 2 1 := ⟨![2, 2], point1 0, ![point1 2, point1 3]⟩
#guard gaps.cells = {point1 0, point1 2, point1 3, point1 5}

/-- No proper box has these cells, so no place with independent columns reads them. -/
theorem gaps_no_box (b : Box 1) (proper : b.Proper) : ¬ ∀ p, p ∈ b.points ↔ p ∈ gaps.cells := by
  intro h
  obtain ⟨d, s⟩ := b
  have mem (p) : Mem p d s ↔ p ∈ gaps.cells := h p
  match s, proper with
  | [], _ =>
    have h0 := mem_nil.1 ((mem (point1 0)).2 (by decide))
    have h2 := mem_nil.1 ((mem (point1 2)).2 (by decide))
    exact absurd (h0.trans h2.symm) (by decide)
  | x :: y :: s, proper =>
    -- two edges on one line depend on each other
    have cross : y.1 0 • x.1 = x.1 0 • y.1 := funext fun i => by
      rw [Subsingleton.elim i 0]
      exact mul_comm (y.1 0) (x.1 0)
    have y0 : y.1 0 = 0 := Independent.head (x := x) (s := y :: s) proper.1
      (cross ▸ Submodule.smul_mem _ _ (Submodule.subset_span List.mem_cons_self))
    exact LinearIndependent.ne_zero (⟨1, by simp⟩ : Fin (x :: y :: s).length) proper.1
      (funext fun i => by rw [Subsingleton.elim i 0]; exact y0)
  | [(v, n)], _ =>
    have row (z : ℤ) : point1 z ∈ gaps.cells ↔ ∃ a : ℕ, a < n ∧ z = d 0 + a * v 0 := by
      rw [← mem]
      simp only [mem_cons, mem_nil, sub_eq_iff_eq_add]
      refine exists_congr fun a => and_congr_right fun _ => ⟨fun e => congrFun e 0, fun e => ?_⟩
      exact funext fun i => by rw [Subsingleton.elim i 0]; exact e
    obtain ⟨a, ha, e0⟩ := (row 0).1 (by decide)
    obtain ⟨b, hb, e2⟩ := (row 2).1 (by decide)
    obtain ⟨c, hc, e3⟩ := (row 3).1 (by decide)
    -- the step divides 2 and 3, so it is 1 or -1, and the cell 1 lies between the cells 0 and 2
    have one : ((c : ℤ) - b) * v 0 = 1 := by rw [sub_mul]; linarith
    obtain ⟨h1, hv⟩ | ⟨h1, hv⟩ := Int.mul_eq_one_iff_eq_one_or_neg_one.1 one
    · rw [hv] at e0 e2
      exact absurd ((row 1).2 ⟨a + 1, by omega, by rw [hv]; push_cast; omega⟩) (by decide)
    · rw [hv] at e0 e2
      exact absurd ((row 1).2 ⟨b + 1, by omega, by rw [hv]; push_cast; omega⟩) (by decide)

/-- `X[i]` over 4, in a loop of 3 that it does not read, and in two loops of 3 and 2. -/
def thrice : Place 2 1 := ⟨![3, 4], point1 0, ![0, point1 1]⟩
def sixTimes : Place 3 1 := ⟨![4, 3, 2], point1 0, ![point1 1, 0, 0]⟩

-- They read the same cells, and not equally often.
example : thrice.once.Proper ∧ sixTimes.once.Proper ∧ thrice.times = 3 ∧ sixTimes.times = 6 := by decide
example : thrice.once.cells = sixTimes.once.cells ∧ thrice.reads ≠ sixTimes.reads := by
  have pos : (∀ i, 0 < thrice.range i) ∧ ∀ i, 0 < sixTimes.range i := by decide
  have := same_reads_times _ _ _ thrice sixTimes pos.1 pos.2 (by decide) (by decide)
  exact ⟨by decide, fun h => absurd (this.1 h).2 (by decide)⟩

-- A place with an empty loop has no cell, and its box still has its corner. So it is not proper.
def emptyPlace : Place 1 1 := ⟨![0], point1 0, ![point1 1]⟩
example : emptyPlace.cells = ∅ ∧ emptyPlace.box.points = [point1 0] ∧ ¬ emptyPlace.Proper := by decide

/-! Two places that are one. A side is written `(edge, extent)`. -/

/-- The rows `0..4` and `4..8` of 3 columns are the rows `0..8`. -/
example : (Box.mk (point 0 0) [(point 1 0, 8), (point 0 1, 3)]).MadeOf
    [⟨point 0 0, [(point 1 0, 4), (point 0 1, 3)]⟩, ⟨point 4 0, [(point 1 0, 4), (point 0 1, 3)]⟩] := by
  have := (box_end_to_end 2 (point 0 0) (point 1 0) 4 4 [(point 0 1, 3)] (by decide)).2
  rwa [show point 0 0 + ((4 : ℕ) : ℤ) • point 1 0 = point 4 0 by decide] at this

/-- The rows `0..4` at `(j, j)` and at `(j, j + 1)`: which place is the new side `(0, 1)`. -/
example : (Box.mk (point 0 0) [(point 0 1, 2), (point 1 1, 4)]).MadeOf
    [⟨point 0 0, [(point 1 1, 4)]⟩, ⟨point 0 1, [(point 1 1, 4)]⟩] := by
  have := (box_new_side 2 (point 0 0) (point 0 1) [(point 1 1, 4)] (by decide)).2 (by decide)
  rwa [show point 0 1 - point 0 0 = point 0 1 by decide] at this

/-- `0, 2, 4` and `1, 3, 5` are `0..6`. -/
example : (Box.mk (point1 0) [(point1 1, 6)]).MadeOf
    [⟨point1 0, [(point1 2, 3)]⟩, ⟨point1 1, [(point1 2, 3)]⟩] := by
  have := (box_interleaved 1 (point1 0) (point1 1) 3 [] (by decide)).2
  rwa [show (2 : ℤ) • point1 1 = point1 2 by decide, show point1 0 + point1 1 = point1 1 by decide] at this

/-- A loop of 3 written out as three stores of a row of 4. -/
example : (Box.mk (point 0 0) [(point 1 0, 3), (point 0 1, 4)]).MadeOf
    ((List.range 3).map fun p : ℕ => ⟨point 0 0 + (p : ℤ) • point 1 0, [(point 0 1, 4)]⟩) :=
  box_row_new 2 (point 0 0) (point 1 0) 3 [(point 0 1, 4)] (by decide)

-- Two squares of 2 by 2, the second 2 rows down and 1 column across: they share no point, and are no box together.
example : ¬ ∃ w : Box 2, w.Proper ∧ w.MadeOf
    [⟨point 0 0, [(point 1 0, 2), (point 0 1, 2)]⟩, ⟨point 2 1, [(point 1 0, 2), (point 0 1, 2)]⟩] := by
  rw [box_only 2 _ _ _ (by decide)]
  decide

-- `0..4` and `2..6` are `0..6`, by none of the three ways: they share the points 2 and 3.
example : (∃ w : Box 1, w.Proper ∧ ∀ p, p ∈ w.points ↔
      p ∈ (Box.mk (point1 0) [(point1 1, 4)]).points ∨ p ∈ (Box.mk (point1 2) [(point1 1, 4)]).points) ∧
    ¬ ∃ w : Box 1, w.Proper ∧ w.MadeOf [⟨point1 0, [(point1 1, 4)]⟩, ⟨point1 2, [(point1 1, 4)]⟩] := by
  refine ⟨(box_only_union 1 _ _ _ (by decide)).2
    (.inr (.inr ⟨_, List.mem_cons_self, .inl ⟨2, by decide, by decide⟩⟩)), ?_⟩
  rw [box_only 1 _ _ _ (by decide)]
  decide

/-! A reader and its writer. -/

/-- The writer stores `S[t + 1, i]` over 3 by 4. -/
def nextRow : Place 2 2 := ⟨![3, 4], point 1 0, ![point 1 0, point 0 1]⟩
/-- A reader of `S[t, i]`, and one of `S[t + 2, i]`. -/
def thisRow : Place 2 2 := { nextRow with corner := point 0 0 }
def rowAfter : Place 2 2 := { nextRow with corner := point 2 0 }
/-- Each loop of the writer is that loop of the reader. -/
def sameLoops : Fin 2 → Fin 2 → ℤ := ![![1, 0], ![0, 1]]

-- A reader of `S[t + 1, i]` loads what the same trip stores, so both loops may be shared.
example : nextRow.Proper ∧ nextRow.Tied nextRow sameLoops ![0, 0] := by decide
example : LegalToShare (Place.dependences nextRow nextRow) 2 :=
  share_back _ _ _ _ _ sameLoops ![0, 0] (by decide) (by decide) 2 le_rfl le_rfl
    (Fin.forall_fin_two.2 ⟨⟨0, le_rfl, by decide⟩, ⟨0, le_rfl, by decide⟩⟩)

-- A reader of `S[t, i]` loads what one trip back stores, and both loops may be shared. At `t = 0` it loads a row that
-- this writer does not store. So it is not tied to it, and the equations still say what every dependence is.
example : nextRow.Solves thisRow sameLoops ![-1, 0] ∧ ¬ nextRow.Tied thisRow sameLoops ![-1, 0] := by decide
example : LegalToShare (Place.dependences nextRow thisRow) 2 :=
  share_back _ _ _ _ _ sameLoops ![-1, 0] (by decide) (by decide) 2 le_rfl le_rfl
    (Fin.forall_fin_two.2 ⟨⟨1, by decide, by decide⟩, ⟨0, le_rfl, by decide⟩⟩)

-- A reader of `S[t + 2, i]` loads what one trip ahead stores, so no loop may be shared.
example : ¬ LegalToShare (Place.dependences nextRow rowAfter) 1 :=
  share_ahead 1 1 2 nextRow rowAfter sameLoops ![1, 0] (by decide) (by decide) ⟨![0, 0], by decide⟩
    ⟨1, by decide, by decide⟩

/-- The writer stores `S[i]` over 4, and the reader loads `S[3 - i]`. -/
def forth : Place 1 1 := ⟨![4], point1 0, ![point1 1]⟩
def back : Place 1 1 := ⟨![4], point1 3, ![point1 (-1)]⟩

-- It is tied by `M = -1` and `c = 3`. The writer's trip 3 stores what the reader's trip 0 loads, so the loop is not
-- shared.
example : forth.Proper ∧ forth.Tied back ![![-1]] ![3] := by decide
example : ¬ LegalToShare (Place.dependences forth back) 1 := fun legal =>
  absurd (legal ([3], [0]) ((tie_dependences _ _ _ forth back ![![-1]] ![3] (by decide) (by decide) _).2
    ⟨![0], by decide, by decide, by decide⟩)) (by decide)

-- The check reads the columns and the two ends alone, so the sizes cost nothing: 4 million trips here.
example : (Place.mk ![1000, 4096] (point 1 0) ![point 1 0, point 0 1]).Tied
    (Place.mk ![4096, 999] (point 1 4095) ![point 0 (-1), point 1 0]) ![![0, 1], ![-1, 0]] ![0, 4095] :=
  (tie_check _ _ _ _ _ _ _ (by decide)).2 (by decide)

end NormalForm.Examples
