import NormalForm.Edges

/-!
# Boxes of points
-/

namespace NormalForm.Examples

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

end NormalForm.Examples
