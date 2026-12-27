import NormalForm.Rows
import NormalForm.Examples.Siblings

/-!
# Sibling loops whose ranges read the loop around them

Every answer here is computed from the numbers that a part is written with.
-/

namespace NormalForm.Examples

/-- `j in 0..i + 1` under `i in 0..n`, and `j in i + 1..n` beside it. -/
def lower (n : ℤ) : Stairs := ⟨0, n, ⟨0, 0⟩, ⟨1, 1⟩⟩
def upper (n : ℤ) : Stairs := ⟨0, n, ⟨1, 1⟩, ⟨0, n⟩⟩

-- They are the two triangles from before. They have 10 and 6 trips and are the 4 by 4 box, by the two rules.
example : [lower 4, upper 4].map Stairs.trips = triangles := by decide
example : (lower 4).count = 10 ∧ (upper 4).count = 6 ∧ Stairs.around [lower 4, upper 4] = ⟨0, 4, ⟨0, 0⟩, ⟨0, 4⟩⟩ := by
  decide +kernel
example : FillCover ([lower 4, upper 4].map Stairs.trips) := (stairs_box _).2 (by decide +kernel)
example : FillCover ([lower 4, upper 4].map Stairs.trips) := (stairs_fill_box _).2 (by decide +kernel)

-- The last row of the upper one is empty, so its rows are `0..3` and its ends are read there.
example : (upper 4).rows = (0, 3) ∧ lowest (upper 4).trips = ![0, 1] ∧ past (upper 4).trips = ![3, 4] := by
  obtain ⟨lo, hi⟩ := stairs_ends (upper 4) (by decide)
  exact ⟨by decide, lo.trans (by decide), hi.trans (by decide)⟩

-- No trip and no row is listed, so the sizes cost nothing: a million million trips.
example : FillCover ([lower 1000000, upper 1000000].map Stairs.trips) := (stairs_box _).2 (by decide +kernel)

/-- The lower triangle in two parts along the outer loop. -/
def lowerParts : List Stairs := [⟨0, 2, ⟨0, 0⟩, ⟨1, 1⟩⟩, ⟨2, 4, ⟨0, 0⟩, ⟨1, 1⟩⟩]

-- They are the triangle, and not the box around them.
example : Stairs.Fill lowerParts ∧ Stairs.around lowerParts = lower 4 ∧ ¬ FillCover (lowerParts.map Stairs.trips) :=
  ⟨by decide +kernel, by decide +kernel, by rw [stairs_box]; decide +kernel⟩
example : (lower 4).trips = together (lowerParts.map Stairs.trips) :=
  ((stairs_fill lowerParts).1 (by decide +kernel)).2.elim fun W h =>
    (congrArg Stairs.trips (by decide +kernel)).trans (stairs_around lowerParts W h)

/-- Below a band, the band `j in i..i + 2`, and above it, under `i in 0..3`: a box of 3 by 4. -/
def banded : List Stairs := [⟨0, 3, ⟨0, 0⟩, ⟨1, 0⟩⟩, ⟨0, 3, ⟨1, 0⟩, ⟨1, 2⟩⟩, ⟨0, 3, ⟨1, 2⟩, ⟨0, 4⟩⟩]
example : banded.map Stairs.count = [3, 6, 3] ∧ FillCover (banded.map Stairs.trips) :=
  ⟨by decide +kernel, (stairs_box _).2 (by decide +kernel)⟩

-- The band and what is below it are one part with stairs. Two triangles and a box beside them are a box of 4 by 8.
example : Stairs.Fill (banded.take 2) ∧ Stairs.around (banded.take 2) = ⟨0, 3, ⟨0, 0⟩, ⟨1, 2⟩⟩ := by decide +kernel
example : FillCover ([lower 4, upper 4, ⟨0, 4, ⟨0, 4⟩, ⟨0, 8⟩⟩].map Stairs.trips) := (stairs_box _).2 (by decide +kernel)

-- A multiple of 2: `j in 0..2 * i + 1` beside `j in 2 * i + 1..7`, under `i in 0..4`.
example : FillCover ([⟨0, 4, ⟨0, 0⟩, ⟨2, 1⟩⟩, ⟨0, 4, ⟨2, 1⟩, ⟨0, 7⟩⟩].map Stairs.trips) :=
  (stairs_box _).2 (by decide +kernel)

/-- `j in i..4 - i` under `i in 0..5`. The start and the stop cross at `i = 2`. -/
def crossed : Stairs := ⟨0, 5, ⟨1, 0⟩, ⟨-1, 4⟩⟩

-- It has the rows 0 and 1, with 4 and 2 trips. The lengths as written add up to 4 + 2 + 0 - 2 - 4, which is 0.
example : crossed.rows = (0, 2) ∧ crossed.count = 6 ∧ crossed.trips.card = 6 ∧
    crossed.length.times * ((0 + 5 - 1) * (5 - 0) / 2) + crossed.length.plus * (5 - 0) = 0 := by decide +kernel

/-! What it refuses. -/

-- `j in 0..i + 1` and `j in i..4` share the diagonal. The one part is the box, and they have 4 trips too many.
def overlapped : List Stairs := [lower 4, ⟨0, 4, ⟨1, 0⟩, ⟨0, 4⟩⟩]
example : (lower 4).Meets ⟨0, 4, ⟨1, 0⟩, ⟨0, 4⟩⟩ ∧ ¬ Stairs.Fill overlapped ∧ (overlapped.map Stairs.count).sum = 20 ∧
    (Stairs.around overlapped).count = 16 := by decide +kernel

-- `j in 0..i + 1` and `j in i + 2..4` leave a diagonal out.
def gapped : List Stairs := [lower 4, ⟨0, 4, ⟨1, 2⟩, ⟨0, 4⟩⟩]
example : gapped.Pairwise (fun S T => ¬ S.Meets T) ∧ ¬ Stairs.Fill gapped ∧ (gapped.map Stairs.count).sum = 13 := by
  decide +kernel
example : ¬ FillCover (gapped.map Stairs.trips) := by rw [stairs_box]; decide +kernel

-- Rows 0 and 1 beside rows 3 and 4 of one triangle: the lines are the same, and the row 2 is missing.
example : ¬ Stairs.Fill [⟨0, 2, ⟨0, 0⟩, ⟨1, 1⟩⟩, ⟨3, 5, ⟨0, 0⟩, ⟨1, 1⟩⟩] := by decide +kernel

-- A triangle, and below it rows that no longer grow: no line is the stop of both, so they are not one part.
example : ¬ ∃ W : Stairs, W.trips = together ([lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩].map Stairs.trips) := fun h =>
  absurd ((stairs_fill [lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩]).2 ⟨by decide +kernel, h⟩) (by decide +kernel)

-- Yet they are their cover row by row, which asks for no line.
example : together ([lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩].map Stairs.trips) =
    rowCover ([lower 4, ⟨4, 6, ⟨0, 0⟩, ⟨0, 4⟩⟩].map Stairs.trips) :=
  (row_cover_count 1 _ (by decide +kernel)).2 (by decide +kernel)

/-! The same questions to the comparisons of two coordinates. -/

example : ¬ (lower 4).Meets (upper 4) := by
  rw [stairs_comparisons _ _ (by decide)]
  decide +kernel

/-! Parts in several maps. -/

/-- `O[2 - a, 3 - b]`. Over `b in 0..a + 1` under `a in 0..3` these are the cells of the upper triangle. -/
def fromCorner : Place 2 2 := ⟨![3, 4], point 2 3, ![point (-1) 0, point 0 (-1)]⟩

theorem fromCorner_independent : LinearIndependent ℤ fromCorner.column := all_independent (by decide) (by decide)

/-- Both triangles are then written as lower ones. -/
def twoMaps : List (Place 2 2 × Stairs) := [(planeMap, lower 4), (fromCorner, lower 3)]

-- They are the 4 by 4 box, and with a box beside them 4 by 8.
example : AreOneNestToo [] twoMaps := by decide +kernel
example : (nestOf (marksOf [] twoMaps)).box = ⟨point 0 0, [(point 0 1, 4), (point 1 0, 4)]⟩ := by decide +kernel
example : ∃ w : Box 2, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ together (cellsOf [] twoMaps) := by
  have ind : ∀ a ∈ twoMaps, LinearIndependent ℤ a.1.column :=
    List.forall_mem_cons.2 ⟨planeMap_independent, List.forall_mem_singleton.2 fromCorner_independent⟩
  have apart : (cellsOf [] twoMaps).Pairwise Disjoint := by decide +kernel
  rw [stairs_one_nest 2 [] twoMaps (by simp) ind apart]
  decide +kernel
example : AreOneNestToo [⟨point 0 4, [(point 1 0, 4), (point 0 1, 4)]⟩] twoMaps := by decide +kernel

-- The corners alone would not do. They give the step `(2, 3)` from row to row, where the marks give `(1, 0)`.
example : (nestOf (twoMaps.flatMap fun a => a.2.corners.map a.1.cell)).box ≠
  (nestOf (marksOf [] twoMaps)).box := by decide +kernel

-- A triangle alone is no box. With one more row in the second, the two are a box of 5 by 4, from `i = -1`. With one more
-- trip in each of its rows, they are none.
example : ¬ AreOneNestToo [] [(planeMap, lower 4)] := by decide +kernel
example : (nestOf (marksOf [] [(planeMap, lower 4), (fromCorner, lower 4)])).box =
  ⟨point (-1) 0, [(point 0 1, 4), (point 1 0, 5)]⟩ := by decide +kernel
example : AreOneNestToo [] [(planeMap, lower 4), (fromCorner, lower 4)] := by decide +kernel
example : ¬ AreOneNestToo [] [(planeMap, lower 4), (fromCorner, ⟨0, 3, ⟨0, 0⟩, ⟨1, 2⟩⟩)] := by decide +kernel

end NormalForm.Examples
