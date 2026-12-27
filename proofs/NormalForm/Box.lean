import Mathlib.Algebra.Order.Group.PiLex
import Mathlib.Data.List.Lex
import Mathlib.Order.Prod.Lex.Basic
import Mathlib.LinearAlgebra.LinearIndependent.Defs

/-!
# A box of integer points

A nest of loops writes a box: each loop takes a step along its edge, as often as its range says. This file says what a
box is, and when it is in canonical spelling. The last part says that a set of points has one such spelling at most, and
`Edges` proves it. The second part says how a set of points that need not be a box is cut into boxes, and `Cut` proves
what the last part says of that. Nothing in the kernels or in their normal form reads this file.
-/

namespace NormalForm

/-- A point is `m` integers. The order of points is the lexicographic one, which the sum keeps. -/
abbrev Point (m : ℕ) := Lex (Fin m → ℤ)

instance {m : ℕ} : DecidableEq (Point m) := inferInstanceAs (DecidableEq (Fin m → ℤ))

instance {m : ℕ} : DecidableLT (Point m) := fun x y =>
  inferInstanceAs (Decidable (∃ i : Fin m, (∀ j : Fin m, j < i → ofLex x j = ofLex y j) ∧ ofLex x i < ofLex y i))

instance {m : ℕ} : DecidableLE (Point m) := fun x y => decidable_of_iff (¬ y < x) not_lt

/-- A box: its corner, and its sides. A side is an edge and its extent, the number of points along it. -/
structure Box (m : ℕ) where
  corner : Point m
  sides : List (Point m × ℕ)

-- One part at a time: Lean's own kernel cannot run the instance that `deriving` writes on a corner that is computed.
instance {m : ℕ} : DecidableEq (Box m)
  | ⟨c, s⟩, ⟨d, t⟩ => decidable_of_iff (c = d ∧ s = t) (Box.mk.injEq c s d t ▸ Iff.rfl)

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

/-! ### A set of points cut into boxes

The rule takes the least point left, and the best box with that corner inside the points left. It removes the points of
that box, and goes on until none is left. It reads a set, so it cannot read how the points were listed. -/

/-- The points of the box as a set. -/
def cells {m : ℕ} (b : Box m) : Finset (Point m) := b.points.toFinset

/-- The box is in its canonical spelling, and all its points are in `left`. -/
def Fits {m : ℕ} (b : Box m) (left : Finset (Point m)) : Prop := b.Proper ∧ b.Canonical ∧ b.cells ⊆ left

/-- What the boxes at one corner are compared by, the least first: the most points, then the fewest edges, then the
least list of edges, then the greatest list of extents. Lists are compared entry by entry from the first, and
`toDual` turns an order around. -/
def rank {m : ℕ} (b : Box m) : ℕᵒᵈ ×ₗ ℕ ×ₗ List (Point m) ×ₗ (List ℕ)ᵒᵈ :=
  toLex (.toDual b.cells.card, toLex (b.sides.length, toLex (b.sides.map (·.1), .toDual (b.sides.map (·.2)))))

/-- The box the rule takes from the points `left`: its corner is the least of them, it fits in them, and no box that
fits at that corner is better. -/
def IsBest {m : ℕ} (left : Finset (Point m)) (b : Box m) : Prop :=
  IsLeast (left : Set (Point m)) b.corner ∧ b.Fits left ∧
    ∀ c : Box m, c.corner = b.corner → c.Fits left → b.rank ≤ c.rank

end Box

/-- The boxes are the cut of the points `left`, in the order the rule takes them. -/
def IsCut {m : ℕ} (left : Finset (Point m)) : List (Box m) → Prop
  | [] => left = ∅
  | b :: rest => b.IsBest left ∧ IsCut (left \ b.cells) rest

/-! ## What is proved -/

namespace Statement

/-! ### A box has one set of edges -/

/-- **A box of points has one set of edges.** Two boxes in canonical spelling with the same points are one box: the same
corner, the same edges and the same extents. -/
def box_unique : Prop :=
  ∀ (m : ℕ) (b c : Box m), b.Proper → c.Proper → b.Canonical → c.Canonical → b.SamePoints c → b = c

/-- Every box has a canonical spelling. Its sides are those of the box, some of them walked from the other end, in
another order. -/
def box_exists : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper →
    ∃ c : Box m, c.Proper ∧ c.Canonical ∧ b.SamePoints c ∧ c.sides.Perm (b.sides.map Box.forwards)

/-! ### A set of points has one cut into boxes

`IsCut` is the rule. -/

/-- **One cut.** Every finite set of points has exactly one. -/
def cut_unique : Prop := ∀ (m : ℕ) (S : Finset (Point m)), ∃! boxes : List (Box m), IsCut S boxes

/-- The boxes of a cut share no point, and their points together are the set. -/
def cut_partition : Prop :=
  ∀ (m : ℕ) (S : Finset (Point m)) (boxes : List (Box m)), IsCut S boxes →
    boxes.Pairwise (fun b c => Disjoint b.cells c.cells) ∧ ∀ p, p ∈ S ↔ ∃ b ∈ boxes, p ∈ b.points

/-- Every piece is a box in canonical spelling, so its points have no other (`box_unique`). -/
def cut_pieces : Prop :=
  ∀ (m : ℕ) (S : Finset (Point m)) (boxes : List (Box m)), IsCut S boxes → ∀ b ∈ boxes, b.Proper ∧ b.Canonical

/-- **A box stays whole.** The cut of the points of a box is one box, the canonical spelling of that box. -/
def cut_box : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper →
    ∃ c : Box m, c.Proper ∧ c.Canonical ∧ b.SamePoints c ∧ ∀ boxes, IsCut b.cells boxes ↔ boxes = [c]

/-- The corners of a cut are in strictly rising order. -/
def cut_corners : Prop :=
  ∀ (m : ℕ) (S : Finset (Point m)) (boxes : List (Box m)), IsCut S boxes →
    boxes.Pairwise fun b c => b.corner < c.corner

/-- **A box has one set of edges, whatever the corner.** Two boxes with the same points have the same sides, up to their
order and the end each edge is walked from. Neither has to be in canonical spelling. -/
def box_sides : Prop :=
  ∀ (m : ℕ) (b c : Box m), b.Proper → c.Proper → b.SamePoints c →
    (b.sides.map Box.forwards).Perm (c.sides.map Box.forwards)

/-- The corner of a box in canonical spelling is the least of its points. -/
def box_corner : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.Canonical → b.corner ∈ b.points ∧ ∀ p ∈ b.points, b.corner ≤ p

end Statement

end NormalForm
