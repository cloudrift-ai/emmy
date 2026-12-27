import NormalForm.OneLoop
import NormalForm.OnePlace
import NormalForm.Cover
import NormalForm.Difference
import NormalForm.Directions
import NormalForm.Tightest
import NormalForm.Examples.Siblings

/-!
# Sibling loops whose ranges read the loop around them

Every answer here is computed from the numbers that a part is written with.
-/

namespace NormalForm.Examples

/-! What it refuses. -/

/-! The same questions to the comparisons of two coordinates. -/

/-! Parts in several maps. -/

/-- `O[2 - a, 3 - b]`. Over `b in 0..a + 1` under `a in 0..3` these are the cells of the upper triangle. -/
def fromCorner : Place 2 2 := ⟨![3, 4], point 2 3, ![point (-1) 0, point 0 (-1)]⟩

theorem fromCorner_independent : LinearIndependent ℤ fromCorner.column := all_independent (by decide) (by decide)

end NormalForm.Examples
