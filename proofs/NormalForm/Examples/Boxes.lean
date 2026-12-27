import NormalForm.Cut

/-!
# Boxes of points, and sets of points cut into boxes
-/

namespace NormalForm.Examples

/-! ### What is a box, and what is no spelling of one -/

/-- The cells `(j, j)` and `(j, j + 1)` for `j` in `0..8`. -/
def twoDiagonals : List (Point 2) := (List.range 8).flatMap fun j : ℕ => [![(j : ℤ), j], ![(j : ℤ), j + 1]]

/-- `for j in 0..8: for k in 0..2: (j, j + k)` -/
def alongDiagonal : Box 2 := ⟨![0, 0], [(![0, 1], 2), (![1, 1], 8)]⟩

/-- `for i in 0..8: for j in 0..9: (i, j)`, the smallest box over rows and columns that covers those cells. -/
def rowsAndColumns : Box 2 := ⟨![0, 0], [(![0, 1], 9), (![1, 0], 8)]⟩

#guard alongDiagonal.Spells twoDiagonals ∧ alongDiagonal.Canonical ∧ twoDiagonals.length = 16
#guard rowsAndColumns.Proper ∧ ¬ rowsAndColumns.Spells twoDiagonals ∧ rowsAndColumns.points.length = 72

-- Walked from the other ends and in the other order it is a box of the same cells, and not the canonical spelling.
#guard (⟨![7, 8], [(![-1, -1], 8), (![0, -1], 2)]⟩ : Box 2).Spells twoDiagonals
#guard ¬ (⟨![7, 8], [(![-1, -1], 8), (![0, -1], 2)]⟩ : Box 2).Canonical

/-- The points `0, 1, 2, 3` of length 1. -/
def four : List (Point 1) := [![0], ![1], ![2], ![3]]

#guard (⟨![0], [(![1], 4)]⟩ : Box 1).Spells four ∧ (⟨![0], [(![1], 4)]⟩ : Box 1).Canonical

-- The digits of `2 * a + b` give each of the four points once. They are no spelling: `2` is a multiple of `1`.
#guard (⟨![0], [(![1], 2), (![2], 2)]⟩ : Box 1).points.Perm four
#guard ¬ (⟨![0], [(![1], 2), (![2], 2)]⟩ : Box 1).Spells four

/-- Three points in no line. -/
def three : List (Point 2) := [![0, 0], ![1, 1], ![2, 5]]

/-- No box has these three points and no other. -/
theorem three_no_box (b : Box 2) : ¬ b.Spells three := by
  rintro ⟨_, h⟩
  obtain ⟨c, hc⟩ := across b.corner b.sides
  have hc : ∀ p ∈ three, c - p ∈ three := fun p hp => (h _).1 (hc p ((h p).2 hp))
  have first : c ∈ three := by simpa using hc 0 (by decide)
  exact (by decide : ∀ c ∈ three, ¬ ∀ p ∈ three, c - p ∈ three) c first hc

/-! ### Sets of points cut into boxes

`IsCut` is decided here in full: each box is compared with every other one that fits at its corner. A set has one cut
(`Statement.cut_unique`), so each list below is the cut of its set and no other list is. -/

-- A box is left whole.
#guard IsCut twoDiagonals.toFinset [alongDiagonal]

/-- The cells `(c, c)` for `c` in `0..8`, and the cell `(3, 4)`. -/
def diagonalAndCell : List (Point 2) := ![3, 4] :: (List.range 8).map fun c : ℕ => ![(c : ℤ), c]

#guard IsCut diagonalAndCell.toFinset [⟨![0, 0], [(![1, 1], 8)]⟩, ⟨![3, 4], []⟩]

-- The order the points are listed in says nothing.
#guard IsCut diagonalAndCell.reverse.toFinset [⟨![0, 0], [(![1, 1], 8)]⟩, ⟨![3, 4], []⟩]

-- The points `0, 1, 5` of length 1. The box of `0` and `5` has as many points as that of `0` and `1`, and a greater edge.
#guard IsCut ([![0], ![1], ![5]] : List (Point 1)).toFinset [⟨![0], [(![1], 2)]⟩, ⟨![5], []⟩]
#guard ¬ IsCut ([![0], ![1], ![5]] : List (Point 1)).toFinset [⟨![0], [(![5], 2)]⟩, ⟨![1], []⟩]

/-- The cells `(0, r)` for `r` in `0..8` and `(1, r)` for `r` in `4..12`. The two rows are one box, on a slant. -/
def shiftedRows : List (Point 2) :=
  (List.range 8).flatMap fun r : ℕ => [![0, (r : ℤ)], ![1, (r : ℤ) + 4]]

#guard IsCut shiftedRows.toFinset [⟨![0, 0], [(![0, 1], 8), (![1, 4], 2)]⟩]

/-- Five cells in the shape of an L. -/
def corner : List (Point 2) := [![0, 0], ![0, 1], ![0, 2], ![1, 0], ![2, 0]]

#guard IsCut corner.toFinset [⟨![0, 0], [(![0, 1], 3)]⟩, ⟨![1, 0], [(![1, 0], 2)]⟩]

-- The column first is a box as large, and its edge is greater.
#guard ¬ IsCut corner.toFinset [⟨![0, 0], [(![1, 0], 3)]⟩, ⟨![0, 1], [(![0, 1], 2)]⟩]

/-- The cells `(i, j)` for `i` in `0..4` and `j` in `0..i + 1`. -/
def triangle : List (Point 2) :=
  (List.range 4).flatMap fun i : ℕ => (List.range (i + 1)).map fun j : ℕ => ![(i : ℤ), j]

-- The rule cuts a triangle into pieces that are not its rows.
#guard IsCut triangle.toFinset
  [⟨![0, 0], [(![1, 0], 3), (![1, 1], 2)]⟩, ⟨![2, 2], [(![1, -2], 2)]⟩, ⟨![3, 2], [(![0, 1], 2)]⟩]

end NormalForm.Examples
