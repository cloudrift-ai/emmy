import NormalForm.Cover
import NormalForm.Difference
import NormalForm.Directions

/-!
# Sibling loops whose ranges read the loop around them

`Cover` reads a part as a set of trips. This file is about parts that are written as two loops,
`for i in first..past: for j in start..stop`, where `start` and `stop` are each a whole multiple of `i` plus a number: a
triangle, a band, or a box where both multiples are 0. Such a part is called stairs here. Its ends, its count, whether
two of them share a trip, and the one part of this kind that several can be together are all computed from the numbers it
is written with. No trip is listed, and no row. `Statements` says so, and `Rows` proves it. Nothing in the kernels or in
their normal form reads this file.

A row is the trips of one `i`. The one fact behind the file is that the rows where a line is at least 1 are a range, and
one division finds its end (`Line.rows`).
-/

namespace NormalForm

variable {n m : ℕ}

/-! ### A line and the rows where it is at least 1 -/

/-- A whole multiple of the outer coordinate plus a number. -/
structure Line where
  times : ℤ
  plus : ℤ
deriving DecidableEq

def Line.at (e : Line) (i : ℤ) : ℤ := e.times * i + e.plus

/-- The line `e` less the line `f`. -/
def Line.less (e f : Line) : Line := ⟨e.times - f.times, e.plus - f.plus⟩

/-- The line that is `v` at `i` and `w` at `i + 1`. -/
def Line.through (i v w : ℤ) : Line := ⟨w - v, v - (w - v) * i⟩

/-- The rows of the range `r` where the line is at least 1. They are a range too. -/
def Line.rows (e : Line) (r : ℤ × ℤ) : ℤ × ℤ :=
  if 0 < e.times then (max r.1 (-((e.plus - 1) / e.times)), r.2)
  else if e.times < 0 then (r.1, min r.2 ((e.plus - 1) / -e.times + 1))
  else if 1 ≤ e.plus then r else (r.1, r.1)

/-! ### A part with stairs -/

/-- The loops `for i in first..past: for j in start.at i..stop.at i`. A row whose stop is not past its start has no
trip. -/
structure Stairs where
  first : ℤ
  past : ℤ
  start : Line
  stop : Line
deriving DecidableEq

namespace Stairs

def trips (S : Stairs) : Finset (Fin 2 → ℤ) :=
  withInner (tripBox ![S.first] ![S.past]) (fun x => S.start.at (x 0)) fun x => S.stop.at (x 0)

/-- The trip `x` is one of them, by comparisons. -/
def Has (S : Stairs) (x : Fin 2 → ℤ) : Prop :=
  (S.first ≤ x 0 ∧ x 0 < S.past) ∧ S.start.at (x 0) ≤ x 1 ∧ x 1 < S.stop.at (x 0)

instance (S : Stairs) (x : Fin 2 → ℤ) : Decidable (S.Has x) := inferInstanceAs (Decidable (_ ∧ _))

/-- The length of the row `i`. -/
def length (S : Stairs) : Line := S.stop.less S.start

/-- The rows that have a trip, as a range. Where the start and the stop cross, it is shorter than `first..past`. -/
def rows (S : Stairs) : ℤ × ℤ := S.length.rows (S.first, S.past)

/-- **The count,** as a formula: the sum of the lengths of the rows that have a trip. -/
def count (S : Stairs) : ℕ :=
  let a := S.rows.1
  let b := S.rows.2
  if a < b then (S.length.times * ((a + b - 1) * (b - a) / 2) + S.length.plus * (b - a)).toNat else 0

/-- The first and the last trip of the row `i`, where it has one. -/
def row (S : Stairs) (i : ℤ) : List (Fin 2 → ℤ) :=
  if S.first ≤ i ∧ i < S.past ∧ S.start.at i < S.stop.at i then [![i, S.start.at i], ![i, S.stop.at i - 1]] else []

/-- The ends of the first row that has a trip, and of the last. -/
def corners (S : Stairs) : List (Fin 2 → ℤ) := S.row S.rows.1 ++ S.row (S.rows.2 - 1)

/-- **Two parts share a trip:** some row has a trip in both, and the two ranges overlap there. Those are four lines that
are at least 1. -/
def Meets (S T : Stairs) : Prop :=
  let shared := T.length.rows (S.length.rows (max S.first T.first, min S.past T.past))
  let r := (T.stop.less S.start).rows ((S.stop.less T.start).rows shared)
  r.1 < r.2

instance (S T : Stairs) : Decidable (S.Meets T) := inferInstanceAs (Decidable (_ < _))

/-! ### What several parts are together -/

/-- The corners of all the parts, as a set of trips. -/
def cornersOf (parts : List Stairs) : Finset (Fin 2 → ℤ) := (parts.flatMap corners).toFinset

/-- The ends of the row `i` in all the parts. -/
def rowOf (parts : List Stairs) (i : ℤ) : Finset (Fin 2 → ℤ) := (parts.flatMap (row · i)).toFinset

/-- **The one part that several can be together.** Its rows go from their first row to their last. Its start is the line
through the least start in the first row and in the next one, and its stop the line through the greatest stops there.
Where there is one row, both are numbers. -/
def around (parts : List Stairs) : Stairs :=
  let a := NormalForm.lowest (cornersOf parts) 0
  let b := NormalForm.past (cornersOf parts) 0
  let next := if a + 1 < b then a + 1 else a
  { first := a
    past := b
    start := .through a (NormalForm.lowest (rowOf parts a) 1) (NormalForm.lowest (rowOf parts next) 1)
    stop := .through a (NormalForm.past (rowOf parts a) 1) (NormalForm.past (rowOf parts next) 1) }

/-- **The rule.** No two parts share a trip, the one part has the corners of each, and it has as many trips as they have
together. -/
def Fill (parts : List Stairs) : Prop :=
  parts.Pairwise (fun S T => ¬ S.Meets T) ∧ (∀ x ∈ parts.flatMap corners, (around parts).Has x) ∧
    (parts.map count).sum = (around parts).count

instance (parts : List Stairs) : Decidable (Fill parts) := inferInstanceAs (Decidable (_ ∧ _))

/-- The two loops as comparisons of two coordinates, where 1 is `i` and 2 is `j`. A multiple of 0 reads variable 0, which
is nought, and any other is taken for 1. -/
def loops (S : Stairs) : List (DifferenceLoop 2) :=
  let reads (e : Line) : Fin 3 × ℤ := (if e.times = 0 then 0 else 1, e.plus)
  [⟨1, (0, S.first), (0, S.past)⟩, ⟨2, reads S.start, reads S.stop⟩]

/-- The rows that have two trips or more, as a range. -/
def wide (S : Stairs) : ℤ × ℤ := (Line.mk S.length.times (S.length.plus - 1)).rows (S.first, S.past)

/-- **The trips of a part that the rule for a box in any direction looks at:** the ends of the first two rows and of the
last two, and in the first and the last row with two trips or more, the trips next to its ends. These are twelve at most,
whatever the ranges are. -/
def marks (S : Stairs) : List (Fin 2 → ℤ) :=
  S.row S.rows.1 ++ S.row (S.rows.1 + 1) ++ S.row (S.rows.2 - 2) ++ S.row (S.rows.2 - 1) ++
    if S.wide.1 < S.wide.2 then
      [S.wide.1, S.wide.2 - 1].flatMap fun i => [![i, S.start.at i + 1], ![i, S.stop.at i - 2]]
    else []

end Stairs

/-! ### Parts in several maps

A part here is a set of cells: a box, or a part with stairs under a place of two loops. -/

/-- The cells of each part. -/
def cellsOf (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)) : List (Finset (Point m)) :=
  (boxes.map fun b => b.points.toFinset) ++ parts.map fun a => a.2.trips.image a.1.cell

/-- The marks of all the parts. -/
def marksOf (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)) : List (Point m) :=
  boxes.flatMap Box.marks ++ parts.flatMap fun a => a.2.marks.map a.1.cell

/-- **The rule of `AreOneNest`, with parts that have stairs.** The nest of the marks reaches them all, and has as many
trips as the parts have cells. -/
def AreOneNestToo (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)) : Prop :=
  (∀ p ∈ marksOf boxes parts, (nestOf (marksOf boxes parts)).Reaches p) ∧
    (boxes.map Box.count).sum + (parts.map (·.2.count)).sum = ∏ i, (nestOf (marksOf boxes parts)).range i

instance (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)) : Decidable (AreOneNestToo boxes parts) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-! ### The cover taken row by row -/

/-- The trips of the loops around the innermost one that have a row. -/
def outerTrips (trips : Finset (Fin (n + 1) → ℤ)) : Finset (Fin n → ℤ) := trips.image Fin.init

/-- The trips in the row of `x`. -/
def rowAt (trips : Finset (Fin (n + 1) → ℤ)) (x : Fin n → ℤ) : Finset (Fin (n + 1) → ℤ) :=
  trips.filter fun y => Fin.init y = x

/-- **The cover row by row:** for each trip of the outer loops, from the least start to the greatest end that any part has
there. The parts are any sets of trips. -/
def rowCover (parts : List (Finset (Fin (n + 1) → ℤ))) : Finset (Fin (n + 1) → ℤ) :=
  withInner (outerTrips (together parts)) (fun x => lowest (rowAt (together parts) x) (Fin.last n)) fun x =>
    past (rowAt (together parts) x) (Fin.last n)

end NormalForm
