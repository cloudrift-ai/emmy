import Mathlib.Data.Fin.Tuple.Basic
import NormalForm.Place

/-!
# Sibling loops of one index map as sets of trips

Several loops beside each other store a buffer through one index map and differ only in where they run. Each is then a
finite set of trips of that map, of any shape: a box, a box that starts past nought, a triangle. This file says what the
box around such sets is, and the rule that tells whether they are one loop: no two share a trip, and together they have
as many trips as the box around them. The last part says what the rule decides, and `OneLoop` proves it. Nothing in the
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

/-! ## What is proved -/

namespace Statement

/-! ### Sibling loops of one index map

The parts are finite sets of trips of one index map (`Cover`). Any number of them is asked at
once. -/

/-- **The count.** Parts inside `whole`, no two with a common point, are together `whole` where they have as many points
as it has. `stores_fill` is this fact for parts of one point each, the point that a trip passes. -/
def cover_count : Prop :=
  ∀ (α : Type) [DecidableEq α] (whole : Finset α) (parts : List (Finset α)),
    (∀ part ∈ parts, part ⊆ whole) → parts.Pairwise Disjoint → countOf parts = whole.card → together parts = whole

/-- Parts that together are `whole` have at least as many points as it has. They have exactly as many when no two share
a point, and only then. So neither half of the rule does the work of the other. -/
def cover_count_apart : Prop :=
  ∀ (α : Type) [DecidableEq α] (whole : Finset α) (parts : List (Finset α)), together parts = whole →
    whole.card ≤ countOf parts ∧ (countOf parts = whole.card ↔ parts.Pairwise Disjoint)

/-- The cover holds every part, and every box of trips that holds every part holds the cover. -/
def cover_around : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin n → ℤ))), (∀ part ∈ parts, part ⊆ cover parts) ∧
    ∀ lo hi, (∀ part ∈ parts, part ⊆ tripBox lo hi) → cover parts ⊆ tripBox lo hi

/-- **The cover is the only candidate.** Where the parts together are a box of trips, that box is their cover. -/
def cover_only : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin n → ℤ))) (lo hi : Fin n → ℤ),
    together parts = tripBox lo hi → cover parts = tripBox lo hi

/-- **The count judges.** Parts of which no two share a trip are together a box of trips exactly when they have as many
trips as their cover. The rule never says yes wrongly, and never says no to parts that are a box along the loops. -/
def cover_judges : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin n → ℤ))), parts.Pairwise Disjoint →
    ((∃ lo hi, together parts = tripBox lo hi) ↔ countOf parts = (cover parts).card)

/-- **The order of the parts changes nothing,** neither the cover nor the answer. -/
def cover_order : Prop :=
  ∀ (n : ℕ) (parts others : List (Finset (Fin n → ℤ))), parts.Perm others →
    cover parts = cover others ∧ (FillCover parts ↔ FillCover others)

/-- **Nor does grouping them.** Join each group into one part, whatever its shape, and ask of the groups: the cover is
that of all the parts. The answer is too, where no two parts share a trip. This has to be said, since a part joined
with itself is that part. A group need not be a box, and there may be no two parts that are one together
(`Examples`). -/
def cover_groups : Prop :=
  ∀ (n : ℕ) (groups : List (List (Finset (Fin n → ℤ)))),
    cover (groups.map together) = cover groups.flatten ∧
      (groups.flatten.Pairwise Disjoint → (FillCover (groups.map together) ↔ FillCover groups.flatten))

/-- **From trips to cells.** Where the columns are independent, two sets of trips share a trip exactly when they share a
cell, and a set of trips has as many cells as trips. -/
def cover_cells : Prop :=
  ∀ (n m : ℕ) (P : Place n m), LinearIndependent ℤ P.column → ∀ S T : Finset (Fin n → ℤ),
    (Disjoint S T ↔ Disjoint (S.image P.cell) (T.image P.cell)) ∧ (S.image P.cell).card = S.card

/-- **The one loop, written.** It is `P.over parts`: its trip `x` stands at the cell of the trip `x` past the least trip
of the cover, so its cells are those of the cover. It is proper where the columns are independent and some part has a
trip. -/
def cover_place : Prop :=
  ∀ (n m : ℕ) (P : Place n m) (parts : List (Finset (Fin n → ℤ))),
    (∀ x, (P.over parts).cell x = P.cell (lowest (together parts) + x)) ∧
      (P.over parts).cells = (cover parts).image P.cell ∧
        (LinearIndependent ℤ P.column → (together parts).Nonempty → (P.over parts).Proper)

/-- **Sibling loops of one index map are one loop exactly when the count says so.** The columns are independent, and no
two parts share a cell. For stores that is given, since a kernel stores each cell once. Then the parts touch the cells
of the one loop, all of them and no other, exactly when they have as many trips as their cover. -/
def cover_one_loop : Prop :=
  ∀ (n m : ℕ) (P : Place n m) (parts : List (Finset (Fin n → ℤ))), LinearIndependent ℤ P.column →
    (parts.Pairwise fun S T => Disjoint (S.image P.cell) (T.image P.cell)) →
      ((together parts).image P.cell = (P.over parts).cells ↔ countOf parts = (cover parts).card)

/-- **Two corners, one map.** Two places with the same columns are the same map over trips shifted by `k` exactly when
their corners differ by that whole-number sum of the columns. -/
def one_map : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (k : Fin n → ℤ), Q.column = P.column →
    ((∀ x, Q.cell x = P.cell (x + k)) ↔ Q.corner = P.corner + ∑ i, k i • P.column i)

/-- With independent columns there is one such shift at most, and a single trip shows it. -/
def one_map_shift : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m), LinearIndependent ℤ P.column → ∀ (x y k l : Fin n → ℤ), Q.column = P.column →
    Q.cell x = P.cell (x + k) → Q.cell y = P.cell (y + l) → k = l

/-- **A part written with its own corner is a set of trips of the first map.** Any set of trips of `Q` is that set moved
by `k`, and the box that `Q` itself runs over starts at `k`. -/
def one_map_part : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (k : Fin n → ℤ), Q.column = P.column →
    Q.corner = P.corner + ∑ i, k i • P.column i →
      (∀ S : Finset (Fin n → ℤ), S.image Q.cell = (S.image (· + k)).image P.cell) ∧
        Q.cells = (tripBox k fun i => k i + Q.range i).image P.cell

/-! What the ranges say, with no trip listed. -/

/-- Two boxes of trips share a trip exactly when their ranges overlap in every coordinate. -/
def trip_boxes_meet : Prop :=
  ∀ (n : ℕ) (a b c d : Fin n → ℤ),
    ¬ Disjoint (tripBox a b) (tripBox c d) ↔ ∀ i, max (a i) (c i) < min (b i) (d i)

/-- A box has as many trips as the product of its ranges. A range whose end is not past its start is empty. -/
def trip_box_count : Prop := ∀ (n : ℕ) (lo hi : Fin n → ℤ), (tripBox lo hi).card = ∏ i, (hi i - lo i).toNat

/-- The ends of a box with a trip are the ones it is written with, and those of two sets together are the lesser start
and the greater end. So the cover of boxes is read off their ends. -/
def trip_ends : Prop :=
  ∀ (n : ℕ), (∀ lo hi : Fin n → ℤ, (tripBox lo hi).Nonempty → lowest (tripBox lo hi) = lo ∧ past (tripBox lo hi) = hi) ∧
    ∀ S T : Finset (Fin n → ℤ), S.Nonempty → T.Nonempty → ∀ i,
      lowest (S ∪ T) i = min (lowest S i) (lowest T i) ∧ past (S ∪ T) i = max (past S i) (past T i)

/-- **A range that reads the loops around it** has the sum of its lengths as its count. Where the end is never before the
start, the length is their difference. -/
def inner_count : Prop :=
  ∀ (n : ℕ) (outer : Finset (Fin n → ℤ)) (lo hi : (Fin n → ℤ) → ℤ),
    (withInner outer lo hi).card = ∑ x ∈ outer, (hi x - lo x).toNat ∧
      ((∀ x ∈ outer, lo x ≤ hi x) → ((withInner outer lo hi).card : ℤ) = ∑ x ∈ outer, (hi x - lo x))

/-- The triangle `for i in 0..n: for j in 0..i + 1` has `n * (n + 1) / 2` trips. -/
def triangle_count : Prop :=
  ∀ n : ℕ, (withInner (tripBox ![0] ![(n : ℤ)]) (fun _ => 0) fun x => x 0 + 1).card = n * (n + 1) / 2

end Statement

end NormalForm
