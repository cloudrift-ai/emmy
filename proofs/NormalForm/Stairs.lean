import NormalForm.Cover
import NormalForm.Difference
import NormalForm.Directions

/-!
# Sibling loops whose ranges read the loop around them

`Cover` reads a part as a set of trips. This file is about parts that are written as two loops,
`for i in first..past: for j in start..stop`, where `start` and `stop` are each a whole multiple of `i` plus a number: a
triangle, a band, or a box where both multiples are 0. Such a part is called stairs here. Its ends, its count, whether
two of them share a trip, and the one part of this kind that several can be together are all computed from the numbers it
is written with. No trip is listed, and no row. The last part says so, and `Rows` proves it. Nothing in the kernels or in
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

/-! ## What is proved -/

namespace Statement

/-! ### Sibling loops whose ranges read the loop around them

A part is `for i in lowest..past: for j in start..stop`, where `start` and `stop` are each a whole
multiple of `i` plus a number (`Stairs`). The multiples are any whole numbers, and the start and the stop may cross. -/

/-- **The rows that have a trip are a range,** which `Stairs.rows` computes. -/
def stairs_rows : Prop := ∀ (S : Stairs) (i : ℤ), (S.rows.1 ≤ i ∧ i < S.rows.2) ↔ ∃ x ∈ S.trips, x 0 = i

/-- **The ends of a part** are read in the first row that has a trip and in the last one. -/
def stairs_ends : Prop :=
  ∀ S : Stairs, S.rows.1 < S.rows.2 →
    lowest S.trips = ![S.rows.1, min (S.start.at S.rows.1) (S.start.at (S.rows.2 - 1))] ∧
      past S.trips = ![S.rows.2, max (S.stop.at S.rows.1) (S.stop.at (S.rows.2 - 1))]

/-- **The count is a formula,** also where the start and the stop cross. -/
def stairs_count : Prop := ∀ S : Stairs, S.trips.card = S.count

/-- **The start and the stop never cross** exactly when they do not at the two ends of the outer range. The formula is
then one of the ranges as they are written. -/
def stairs_never_cross : Prop :=
  ∀ S : Stairs, S.first < S.past →
    ((∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) ↔
      S.start.at S.first ≤ S.stop.at S.first ∧ S.start.at (S.past - 1) ≤ S.stop.at (S.past - 1)) ∧
    ((∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) → (S.trips.card : ℤ) =
      S.length.times * ((S.first + S.past - 1) * (S.past - S.first) / 2) + S.length.plus * (S.past - S.first))

/-- **Two parts share a trip** exactly when `Stairs.Meets` says so: four divisions at most, and one comparison. -/
def stairs_meet : Prop := ∀ S T : Stairs, ¬ Disjoint S.trips T.trips ↔ S.Meets T

/-- **Nests of any depth whose ranges are comparisons** share a point exactly when their constraints together have a
solution, which the closure tells. -/
def nests_meet : Prop :=
  ∀ (n : ℕ) (loops others : List (DifferenceLoop n)), Nested loops → Nested others →
    (∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) → (∀ a, a ≠ 0 → ∃ l ∈ others, l.coordinate = a) →
      ((∃ x, x ∈ pointsFrom 0 loops ∧ x ∈ pointsFrom 0 others) ↔
        ∀ a, 0 ≤ System.closure ((loops ++ others).flatMap DifferenceLoop.range) a a)

/-- A part whose multiples are 0 or 1 is such a nest, -/
def stairs_loops : Prop :=
  ∀ S : Stairs, (∀ e ∈ [S.start, S.stop], e.times = 0 ∨ e.times = 1) →
    Nested S.loops ∧ (∀ a, a ≠ 0 → ∃ l ∈ S.loops, l.coordinate = a) ∧
      ∀ x, x ∈ S.trips ↔ (Fin.cons 0 x : Fin 3 → ℤ) ∈ pointsFrom 0 S.loops

/-- so the closure and the divisions give one answer for two of them. -/
def stairs_comparisons : Prop :=
  ∀ S T : Stairs, (∀ e ∈ [S.start, S.stop, T.start, T.stop], e.times = 0 ∨ e.times = 1) →
    (S.Meets T ↔ ∀ a, 0 ≤ System.closure ((S.loops ++ T.loops).flatMap DifferenceLoop.range) a a)

/-- **Together a box.** The rule of `FillCover` for such parts, with no trip listed: no two meet, and the formulas add up
to the count of the box around the corners. -/
def stairs_box : Prop :=
  ∀ parts : List Stairs, FillCover (parts.map Stairs.trips) ↔
    parts.Pairwise (fun S T => ¬ S.Meets T) ∧ (parts.map Stairs.count).sum =
      ∏ i, (past (Stairs.cornersOf parts) i - lowest (Stairs.cornersOf parts) i).toNat

/-- **Together one part with stairs.** The parts are one, and no two share a trip, exactly when `Stairs.Fill` says so.
It lists no trip and no row: it reads the corners, and the ends of two rows. -/
def stairs_fill : Prop :=
  ∀ parts : List Stairs, Stairs.Fill parts ↔ (parts.map Stairs.trips).Pairwise Disjoint ∧
    ∃ W : Stairs, W.trips = together (parts.map Stairs.trips)

/-- **It finds the one part whenever there is one,** also where parts share trips. So there is no other to try. -/
def stairs_around : Prop :=
  ∀ (parts : List Stairs) (W : Stairs), W.trips = together (parts.map Stairs.trips) →
    (Stairs.around parts).trips = together (parts.map Stairs.trips)

/-- **A box is the case where neither end reads the outer loop.** So the rule for boxes is this rule and two
comparisons. -/
def stairs_fill_box : Prop :=
  ∀ parts : List Stairs, FillCover (parts.map Stairs.trips) ↔
    Stairs.Fill parts ∧ (Stairs.around parts).start.times = 0 ∧ (Stairs.around parts).stop.times = 0

/-- Two ways that two parts are one: end to end along the outer loop with the same start and stop, and side by side in
each row, where the stop of the one is the start of the other. -/
def stairs_join : Prop :=
  ∀ S T : Stairs,
    (S.past = T.first → S.start = T.start → S.stop = T.stop → S.first ≤ S.past → T.first ≤ T.past →
      S.trips ∪ T.trips = (Stairs.mk S.first T.past S.start S.stop).trips) ∧
    (S.first = T.first → S.past = T.past → S.stop = T.start →
      (∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) →
      (∀ i, T.first ≤ i → i < T.past → T.start.at i ≤ T.stop.at i) →
        S.trips ∪ T.trips = (Stairs.mk S.first S.past S.start T.stop).trips)

/-- **The cover row by row** holds every part and is inside the box around them. The parts are any sets of trips, under
any number of outer loops. -/
def row_cover_around : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin (n + 1) → ℤ))),
    (∀ part ∈ parts, part ⊆ rowCover parts) ∧ rowCover parts ⊆ cover parts

/-- **The count judges it too.** Parts of which no two share a trip are their cover row by row exactly when they have as
many trips. -/
def row_cover_count : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin (n + 1) → ℤ))), parts.Pairwise Disjoint →
    (together parts = rowCover parts ↔ countOf parts = (rowCover parts).card)

/-- **There is no other to try:** parts that together are one innermost loop, whatever its range reads and whatever the
trips around it are, are their cover row by row. -/
def row_cover_only : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin (n + 1) → ℤ))) (outer : Finset (Fin n → ℤ)) (lo hi : (Fin n → ℤ) → ℤ),
    together parts = withInner outer lo hi → rowCover parts = together parts

/-- **When that cover is one part with stairs,** for one outer loop: the rows that have a trip are a range, and the least
start and the greatest stop are each one line on it. The first of these has to be asked: the rows 0 and 2 have none
between them. -/
def row_cover_stairs : Prop :=
  ∀ parts : List (Finset (Fin 2 → ℤ)), (∃ W : Stairs, W.trips = rowCover parts) ↔
    ∃ W : Stairs, outerTrips (together parts) = tripBox ![W.first] ![W.past] ∧ ∀ x ∈ outerTrips (together parts),
      lowest (rowAt (together parts) x) 1 = W.start.at (x 0) ∧ past (rowAt (together parts) x) 1 = W.stop.at (x 0)

/-- **Loops that are the same in every part and that no range reads can be left out.** A trip is a pair here, and
`shared` are the trips of those loops. -/
def shared_loops : Prop :=
  ∀ (α β : Type) [DecidableEq α] [DecidableEq β] (shared : Finset α) (parts : List (Finset β)), shared.Nonempty →
    together (parts.map (shared ×ˢ ·)) = shared ×ˢ together parts ∧
      ((parts.map (shared ×ˢ ·)).Pairwise Disjoint ↔ parts.Pairwise Disjoint)

/-- **The marks of a part with stairs are enough** for the box in any direction (`marks_enough` is this for boxes). The
nest of the marks is the nest of all the cells, and it reaches all of them where it reaches the marks. The parts may be
boxes, and parts with stairs under any places of two loops. -/
def stairs_marks : Prop :=
  ∀ (m : ℕ) (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)) (cells : List (Point m)),
    (∀ b ∈ boxes, b.Proper) → (∀ p, p ∈ cells ↔ p ∈ together (cellsOf boxes parts)) →
      (⟨_, nestOf (marksOf boxes parts)⟩ : Σ k, Place k m) = ⟨_, nestOf cells⟩ ∧
        ((∀ p ∈ marksOf boxes parts, (nestOf (marksOf boxes parts)).Reaches p) ↔
          ∀ p ∈ cells, (nestOf (marksOf boxes parts)).Reaches p)

/-- **Such parts are together a box exactly when the rule says so.** No two share a cell, and the two columns of a part
with stairs are independent. -/
def stairs_one_nest : Prop :=
  ∀ (m : ℕ) (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)),
    (∀ b ∈ boxes, b.Proper) → (∀ a ∈ parts, LinearIndependent ℤ a.1.column) →
      (cellsOf boxes parts).Pairwise Disjoint →
        ((∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ together (cellsOf boxes parts)) ↔ AreOneNestToo boxes parts)

end Statement

end NormalForm
