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

/-- **A step leads out of independent directions** exactly when no multiple of it but zero is a whole-number sum of
them. -/
def leads_out : Prop :=
  ∀ (m : ℕ) (V : List (Point m)) (w : Point m), LinearIndependent ℤ V.get →
    (LeadsOut V w ↔ ∀ c : ℤ, c • w ∈ Submodule.span ℤ {v | v ∈ V} → c = 0)

/-- **The next edge of a box is its least cell outside.** In the canonical spelling, take the corner and the
whole-number sums of the first edges. The least point outside them is the corner plus the next edge. -/
def next_edge : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.Canonical → ∀ (s t : List (Point m × ℕ)) x, b.sides = s ++ x :: t →
    IsLeast {p | p ∈ b.points ∧ p - b.corner ∉ Submodule.span ℤ {v | v ∈ s.map (·.1)}} (b.corner + x.1)

/-- **So the directions are the edges.** For the points of a proper box the rule finds the corner and the edges of the
canonical spelling, in its order. -/
def directions_of_box : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper →
    leastCell b.points = b.spelling.corner ∧
      directions b.points b.spelling.corner m [] = b.spelling.sides.map (·.1)

/-- The rule reads a set: neither the order of the cells nor a cell listed twice changes the nest. -/
def nest_of_set : Prop :=
  ∀ (m : ℕ) (cells others : List (Point m)), (∀ p, p ∈ cells ↔ p ∈ others) →
    (⟨_, nestOf cells⟩ : Σ k, Place k m) = ⟨_, nestOf others⟩

/-- Whatever the cells are, the nest is a proper place, and its box is in canonical spelling. -/
def nest_proper : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)), (nestOf cells).Proper ∧ (nestOf cells).box.Canonical

/-- What `Place.Reaches` computes is whether the nest has the cell. -/
def nest_reaches : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)) (p : Point m), (nestOf cells).Reaches p ↔ p ∈ (nestOf cells).cells

/-- **It finds the box whenever there is one:** if the cells are the points of a proper box, the nest is the canonical
spelling of that box. -/
def nest_finds : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)) (b : Box m), b.Proper → (∀ p, p ∈ b.points ↔ p ∈ cells) →
    (nestOf cells).box = b.spelling

/-- **One candidate decides.** The cells are the points of some proper box exactly when they are those of the nest. -/
def nest_decides : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)),
    (∃ b : Box m, b.Proper ∧ ∀ p, p ∈ b.points ↔ p ∈ cells) ↔ ∀ p, p ∈ (nestOf cells).cells ↔ p ∈ cells

/-- **With the count.** Where the nest reaches every cell, it has no other exactly when it has as many trips as there are
cells. That it reaches them has to be asked: the cells 0, 2 and 5 give the nest 0, 2, 4, which has as many. -/
def nest_count : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)), cells.Nodup → (∀ p ∈ cells, (nestOf cells).Reaches p) →
    ((∀ p, p ∈ (nestOf cells).cells ↔ p ∈ cells) ↔ cells.length = ∏ i, (nestOf cells).range i)

/-- **Find the directions, change to their coordinates, and ask whether the parts fill their cover.** The parts are any
finite sets whose cells the nest reaches. The multiples that their cells take make each a set of trips of the nest. The
cover of those trips is all trips of the nest, and the one loop over them is the nest itself. They fill it exactly when
the parts share no cell and are together its cells. -/
def nest_fill_cover : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)) (parts : List (Finset (Point m))), cells ≠ [] →
    (∀ p, p ∈ cells ↔ ∃ S ∈ parts, p ∈ S) → (∀ p ∈ cells, (nestOf cells).Reaches p) →
      let P := nestOf cells
      let trips := parts.map fun S => S.image fun p => multiples P.column (p - P.corner)
      (trips.map fun T => T.image P.cell) = parts ∧ cover trips = P.trips ∧ P.over trips = P ∧
        (FillCover trips ↔ parts.Pairwise Disjoint ∧ ∀ p, p ∈ P.cells ↔ p ∈ cells)

/-! For parts that are boxes, no cell is listed. -/

/-- A proper box has as many cells as the product of its extents, each listed once. -/
def box_count : Prop := ∀ (m : ℕ) (b : Box m), b.Proper → b.points.Nodup ∧ b.points.length = b.count

/-- **The least cell of a box outside a corner `c` and whole-number sums `K`** is its own corner where that is outside.
Where it is not, it is its corner plus its least edge that is not in `K`, and no cell is outside where every edge is. -/
def box_least_outside : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.Canonical → ∀ (c : Point m) (K : Submodule ℤ (Point m)),
    let outside := {p | p ∈ b.points ∧ p - c ∉ K}
    (b.corner - c ∉ K → IsLeast outside b.corner) ∧
      (b.corner - c ∈ K →
        (∀ x ∈ b.sides, x.1 ∉ K → (∀ y ∈ b.sides, y.1 ∉ K → x.1 ≤ y.1) → IsLeast outside (b.corner + x.1)) ∧
          ((∀ x ∈ b.sides, x.1 ∈ K) → outside = ∅))

/-- **The marks of the parts are enough.** The rule gives the same nest for them as for all cells of the parts, and the
nest reaches every cell where it reaches the marks. -/
def marks_enough : Prop :=
  ∀ (m : ℕ) (parts : List (Box m)), (∀ b ∈ parts, b.Proper) →
    (⟨_, nestOfParts parts⟩ : Σ k, Place k m) = ⟨_, nestOf (parts.flatMap Box.points)⟩ ∧
      ((∀ p ∈ parts.flatMap Box.marks, (nestOfParts parts).Reaches p) ↔
        ∀ p ∈ parts.flatMap Box.points, (nestOfParts parts).Reaches p)

/-- **Parts that are boxes are together a box exactly when the rule says so.** The parts are proper boxes and no two share
a cell. `AreOneNest` is decided from the marks and the extents. -/
def one_nest : Prop :=
  ∀ (m : ℕ) (parts : List (Box m)), (∀ b ∈ parts, b.Proper) →
    (parts.Pairwise fun b c => ∀ p ∈ b.points, p ∉ c.points) →
      ((∃ w : Box m, w.Proper ∧ w.MadeOf parts) ↔ AreOneNest parts)

/-- **And then the one nest is that box,** in its canonical spelling. -/
def one_nest_is : Prop :=
  ∀ (m : ℕ) (parts : List (Box m)) (w : Box m), (∀ b ∈ parts, b.Proper) → w.Proper → w.MadeOf parts →
    (nestOfParts parts).box = w.spelling

end Statement

end NormalForm
