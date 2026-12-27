import Mathlib.Data.Fin.Tuple.Basic
import NormalForm.Place

/-!
# Sibling loops of one index map as sets of trips

Several loops beside each other store a buffer through one index map and differ only in where they run. Each is then a
finite set of trips of that map, of any shape: a box, a box that starts past nought, a triangle. This file says what the
box around such sets is, and the rule that tells whether they are one loop: no two share a trip, and together they have
as many trips as the box around them. `Statements` says what the rule decides, and `OneLoop` proves it. Nothing in the
kernels or in their normal form reads this file.

A trip is a list of whole numbers, as it is for a `Place`. A set of trips is a `Finset` and not a set of ranges, so that
the statements about the rule hold for every shape at once. What the ranges say about such a set stands apart: the
statements from `trip_boxes_meet` on.
-/

namespace NormalForm

variable {α : Type} {n m : ℕ}

/-- The points of all the parts. -/
def together [DecidableEq α] (parts : List (Finset α)) : Finset α := parts.foldr (· ∪ ·) ∅

/-- How many points the parts have, each part counted on its own. -/
def countOf (parts : List (Finset α)) : ℕ := (parts.map Finset.card).sum

/-- A box of trips: coordinate `i` is at least `lo i` and below `hi i`. -/
def tripBox (lo hi : Fin n → ℤ) : Finset (Fin n → ℤ) := Fintype.piFinset fun i => Finset.Ico (lo i) (hi i)

/-- The least value of coordinate `i` over the trips, and 0 where there is no trip. -/
def lowest (trips : Finset (Fin n → ℤ)) (i : Fin n) : ℤ := if h : trips.Nonempty then trips.inf' h (· i) else 0

/-- One more than its greatest value, and 0 where there is no trip. -/
def past (trips : Finset (Fin n → ℤ)) (i : Fin n) : ℤ := if h : trips.Nonempty then trips.sup' h (· i) + 1 else 0

/-- **The cover:** the box around the trips of all the parts. -/
def cover (parts : List (Finset (Fin n → ℤ))) : Finset (Fin n → ℤ) :=
  tripBox (lowest (together parts)) (past (together parts))

/-- **The rule.** No two parts share a trip, and they have as many trips as their cover. -/
def FillCover (parts : List (Finset (Fin n → ℤ))) : Prop :=
  parts.Pairwise Disjoint ∧ countOf parts = (cover parts).card

instance (parts : List (Finset (Fin n → ℤ))) : Decidable (FillCover parts) := inferInstanceAs (Decidable (_ ∧ _))

/-- **The one loop.** It has the columns of the map `P`, the ranges of the cover, and the corner moved to the least trip
of the cover. -/
def Place.over (P : Place n m) (parts : List (Finset (Fin n → ℤ))) : Place n m where
  range i := (past (together parts) i - lowest (together parts) i).toNat
  corner := P.cell (lowest (together parts))
  column := P.column

/-- One more loop inside the trips `outer`. Its range is `lo x` to `hi x` at the trip `x`, so both ends may read the
loops around it. -/
def withInner (outer : Finset (Fin n → ℤ)) (lo hi : (Fin n → ℤ) → ℤ) : Finset (Fin (n + 1) → ℤ) :=
  outer.biUnion fun x => (Finset.Ico (lo x) (hi x)).image fun j => Fin.snoc x j

end NormalForm
