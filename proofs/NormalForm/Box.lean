import Mathlib.Algebra.Order.Group.PiLex
import Mathlib.LinearAlgebra.LinearIndependent.Defs

/-!
# A box of integer points

A nest of loops writes a box: each loop takes a step along its edge, as often as its range says. This file says what a
box is, and when it is in canonical spelling. `Statements` says that a set of points has one such spelling at most, and
`Edges` proves it. Nothing in the kernels or in their normal form reads this file.
-/

namespace NormalForm

/-- A point is `m` integers. The order of points is the lexicographic one, which the sum keeps. -/
abbrev Point (m : ℕ) := Lex (Fin m → ℤ)

/-- A box: its corner, and its sides. A side is an edge and its extent, the number of points along it. -/
structure Box (m : ℕ) where
  corner : Point m
  sides : List (Point m × ℕ)
deriving DecidableEq

namespace Box

/-- The points `corner + a₁ * v₁ + … + aᵣ * vᵣ` with `0 ≤ aᵢ < nᵢ`, for the sides `(v₁, n₁), …, (vᵣ, nᵣ)`. A box of no
side is its corner. -/
def points {m : ℕ} (b : Box m) : List (Point m) := from_ b.corner b.sides
where
  from_ (corner : Point m) : List (Point m × ℕ) → List (Point m)
    | [] => [corner]
    | (v, n) :: rest => (List.range n).flatMap fun a : ℕ => (from_ corner rest).map fun p => p + (a : ℤ) • v

/-- The edges are linearly independent, and no side is a single point. Integer vectors are independent over the integers
exactly when they are over the rationals: multiply a combination by its denominators. -/
def Proper {m : ℕ} (b : Box m) : Prop :=
  LinearIndependent ℤ (fun i : Fin b.sides.length => b.sides[i].1) ∧ ∀ s ∈ b.sides, 2 ≤ s.2

/-- The canonical spelling: every edge is above zero, so its first entry that is not zero is positive, and the edges
stand in rising order. -/
def Canonical {m : ℕ} (b : Box m) : Prop :=
  (∀ s ∈ b.sides, 0 < s.1) ∧ b.sides.Pairwise fun s t => s.1 < t.1

/-- The two boxes have the same points. -/
def SamePoints {m : ℕ} (b c : Box m) : Prop := ∀ p, p ∈ b.points ↔ p ∈ c.points

/-- A side walked from the end that puts its edge above zero: `|v|` is the greater of `v` and `-v`. -/
noncomputable def forwards {m : ℕ} (s : Point m × ℕ) : Point m × ℕ := (|s.1|, s.2)

end Box

end NormalForm
