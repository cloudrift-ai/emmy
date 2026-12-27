import Mathlib.Data.List.MinMax
import Mathlib.LinearAlgebra.Matrix.Adjugate
import NormalForm.Cover

/-!
# The box that a set of cells must be, read off its least cells

`Cover` tells whether sibling loops are one loop where the directions of that loop are the loops themselves. This file
finds the directions. The least cell is the corner. The first direction leads from it to the least other cell, and each
next one to the least cell that the directions so far do not reach. The extents follow from the multiples that the cells
take. This gives one nest, and the cells are a box only if they are that one. The last part says so, and `OneBox` proves
it. Nothing in the kernels or in their normal form reads this file.

All of it is computed, by integers alone. Whether a direction is new is a determinant, and the multiples are the solution
of a linear system by Cramer's rule.
-/

namespace NormalForm

variable {k m : ℕ}

/-- The products of the vectors with each other. Its determinant is zero exactly when they depend on each other. -/
def gram (V : Fin k → Point m) : Matrix (Fin k) (Fin k) ℤ :=
  (Matrix.of fun i => ofLex (V i)) * (Matrix.of fun i => ofLex (V i)).transpose

/-- The step `w` leads out of the directions `V`: no multiple of it but zero is a whole-number sum of them. -/
def LeadsOut (V : List (Point m)) (w : Point m) : Prop := (gram (w :: V).get).det ≠ 0

instance (V : List (Point m)) (w : Point m) : Decidable (LeadsOut V w) := inferInstanceAs (Decidable (_ ≠ _))

/-- The least of the cells, and nought where there is none. -/
def leastCell (cells : List (Point m)) : Point m := (cells.argmin id).getD 0

/-- **The directions.** From those found so far, the next one is the step from `corner` to the least cell it leads out to.
It ends where no cell is left outside. There are `m` at most, which bounds the walk. -/
def directions (cells : List (Point m)) (corner : Point m) : ℕ → List (Point m) → List (Point m)
  | 0, found => found
  | more + 1, found =>
      match (cells.filter fun p => LeadsOut found (p - corner)).argmin id with
      | none => found
      | some p => directions cells corner more (found ++ [p - corner])

/-- How often each of the vectors `V` is taken in `w`. Where `w` is no whole-number sum of them this is some number, and
the sum is not `w`. -/
def multiples (V : Fin k → Point m) (w : Point m) (i : Fin k) : ℤ :=
  Matrix.vecMul (Matrix.mulVec (Matrix.of fun i => ofLex (V i)) (ofLex w)) (gram V).adjugate i / (gram V).det

/-- The nest from `corner` along the directions `V`. A range is one more than the greatest multiple that a cell takes. -/
def nestAlong (cells : List (Point m)) (corner : Point m) (V : List (Point m)) : Place V.length m where
  range i := (cells.map fun p => (multiples V.get (p - corner) i).toNat).foldr max 0 + 1
  corner := corner
  column := V.get

/-- **The nest that the rule gives** for these cells. -/
def nestOf (cells : List (Point m)) : Place (directions cells (leastCell cells) m []).length m :=
  nestAlong cells (leastCell cells) (directions cells (leastCell cells) m [])

/-- The nest reaches the cell `p`: the multiples that `p` takes are a trip, and `p` is the cell of that trip. No cell of
the nest is listed. -/
def Place.Reaches (P : Place k m) (p : Point m) : Prop :=
  let x := multiples P.column (p - P.corner)
  (∀ i, 0 ≤ x i ∧ x i < P.range i) ∧ P.cell x = p

instance (P : Place k m) (p : Point m) : Decidable (P.Reaches p) := inferInstanceAs (Decidable (_ ∧ _))

/-- How many cells a proper box has: the product of its extents. -/
def Box.count (b : Box m) : ℕ := (b.sides.map (·.2)).prod

/-- **The cells of a part that the rule looks at:** in the canonical spelling, one step along each edge from the corner,
and the far ends of the edges with all their sums. For `r` edges these are `r + 2 ^ r` cells, whatever the extents. -/
def Box.marks (b : Box m) : List (Point m) :=
  (b.spelling.sides.map fun s => b.spelling.corner + s.1) ++
    (Box.mk b.spelling.corner (b.spelling.sides.map fun s => (((s.2 : ℤ) - 1) • s.1, 2))).points

/-- The nest that the rule gives for parts that are boxes, from their marks alone. -/
def nestOfParts (parts : List (Box m)) := nestOf (parts.flatMap Box.marks)

/-- **The rule.** The nest reaches the marks of every part, and has as many trips as the parts have cells. -/
def AreOneNest (parts : List (Box m)) : Prop :=
  (∀ p ∈ parts.flatMap Box.marks, (nestOfParts parts).Reaches p) ∧
    (parts.map Box.count).sum = ∏ i, (nestOfParts parts).range i

instance (parts : List (Box m)) : Decidable (AreOneNest parts) := inferInstanceAs (Decidable (_ ∧ _))

/-! ## What is proved -/

namespace Statement

/-! ### The box that a set of cells must be

The cells are any finite list of points, and the rule reads it as a set. `nestOf` is the one nest
it gives for them (`Directions`). -/

/-! For parts that are boxes, no cell is listed. -/

end Statement

end NormalForm
