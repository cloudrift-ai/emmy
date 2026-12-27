import NormalForm.OneLoop
import NormalForm.OnePlace
import NormalForm.Examples.Siblings

/-!
# The box that a set of cells must be

A box is written `⟨corner, [(edge, extent), …]⟩`. Lean's own kernel runs the rule here.
-/

namespace NormalForm.Examples

/-- The slanted rows: `(a, 0)` and `(a + 1, 1)`, for `a` in `0..4`. -/
def slantedRows : List (Box 2) := [⟨point 0 0, [(point 1 0, 4)]⟩, ⟨point 1 1, [(point 1 0, 4)]⟩]

-- The first row written in two parts, so the three corners are no box: the same nest.
def unequalRows : List (Box 2) :=
  [⟨point 0 0, [(point 1 0, 2)]⟩, ⟨point 2 0, [(point 1 0, 2)]⟩, ⟨point 1 1, [(point 1 0, 4)]⟩]
example : (nestOfParts unequalRows).box = (nestOfParts slantedRows).box := by decide +kernel
example : AreOneNest unequalRows := by decide +kernel

-- Both rows in two parts. A step between two corners is then twice the direction of the row: the same nest.
def fourRows : List (Box 2) := [point 0 0, point 2 0, point 1 1, point 3 1].map fun c => ⟨c, [(point 1 0, 2)]⟩
example : (nestOfParts fourRows).box = (nestOfParts slantedRows).box := by decide +kernel
example : AreOneNest fourRows := by decide +kernel

/-- The five boxes of the pinwheel. -/
def pinwheelBoxes : List (Box 2) :=
  [⟨point 0 0, [(point 0 1, 2)]⟩, ⟨point 0 2, [(point 1 0, 2)]⟩, ⟨point 2 1, [(point 0 1, 2)]⟩,
    ⟨point 1 0, [(point 1 0, 2)]⟩, ⟨point 1 1, []⟩]
example : (nestOfParts pinwheelBoxes).box = ⟨point 0 0, [(point 0 1, 3), (point 1 0, 3)]⟩ := by decide +kernel
example : AreOneNest pinwheelBoxes := by decide +kernel

-- `0, 2, 4` beside `1, 3, 5`: the direction is half the edge of either.
def evenOdd : List (Box 1) := [⟨point1 0, [(point1 2, 3)]⟩, ⟨point1 1, [(point1 2, 3)]⟩]
example : (nestOfParts evenOdd).box = ⟨point1 0, [(point1 1, 6)]⟩ := by decide +kernel
example : AreOneNest evenOdd := by decide +kernel

-- No cell is listed, so the sizes cost nothing: a thousand million cells in each part, every second row in each.
example : AreOneNest [⟨point 0 0, [(point 1 0, 1000000), (point 2 2, 1000)]⟩,
    ⟨point 1 1, [(point 1 0, 1000000), (point 2 2, 1000)]⟩] := by decide +kernel

/-! What it refuses. -/

/-- A checkerboard: the cells `(2 * a, 2 * b)` and `(2 * a + 1, 2 * b + 1)`, for `a` and `b` in `0..2`. -/
def checkerboard : List (Box 2) :=
  [point 0 0, point 1 1].map fun c => ⟨c, [(point 2 0, 2), (point 0 2, 2)]⟩

-- The count alone is not enough. The cells 0, 2 and 5 give the nest `0, 2, 4`: as many, and it does not reach 5.
def missed : List (Box 1) := [⟨point1 0, [(point1 2, 2)]⟩, ⟨point1 5, []⟩]
example : (nestOfParts missed).box = ⟨point1 0, [(point1 2, 3)]⟩ := by decide +kernel
example : (missed.map Box.count).sum = ∏ i, (nestOfParts missed).range i ∧ ¬ (nestOfParts missed).Reaches (point1 5) ∧
    ¬ AreOneNest missed := by decide +kernel

end NormalForm.Examples
