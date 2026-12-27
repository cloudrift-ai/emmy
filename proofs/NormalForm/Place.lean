import Mathlib.Algebra.BigOperators.Pi
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Int.Interval
import Mathlib.Data.List.Sort
import NormalForm.Box
import NormalForm.Rules

/-!
# Places whose cell is a whole-number sum of the loops

A place is a load or a store in a nest of loops: the ranges of the loops, and the cell it reads or writes at each trip.
Here the cell is a number plus a whole multiple of each coordinate. Such a place already is a way to write its cells as a
box: the number is the corner, the multiples of a coordinate are an edge, and its range is the extent. `Statements` says
when two places read the same cells, when two are one, and how a reader is tied to the writer of the cells it loads.
`SameCells`, `OnePlace` and `Tied` prove it. Nothing in the kernels or in their normal form reads this file.

A trip is a list of whole numbers here and not of natural ones, since a coordinate walked backwards is `range - 1 - x`,
and the trip of a writer is computed from that of a reader before anyone knows that it is one.
-/

namespace NormalForm

/-- A place in a nest of `n` loops, whose cells are points of `m` integers. -/
structure Place (n m : ℕ) where
  range : Fin n → ℕ
  corner : Point m
  column : Fin n → Point m

namespace Place

variable {n k m : ℕ}

/-- The trips: coordinate `i` is at least 0 and below its range. -/
def trips (P : Place n m) : Finset (Fin n → ℤ) := Fintype.piFinset fun i => Finset.Ico 0 (P.range i : ℤ)

/-- The cell of the trip `x`. -/
def cell (P : Place n m) (x : Fin n → ℤ) : Point m := P.corner + ∑ i, x i • P.column i

/-- The cells of all trips, as a set. -/
def cells (P : Place n m) : Finset (Point m) := P.trips.image P.cell

/-- The cells of all trips, each as often as it is read. -/
def reads (P : Place n m) : Multiset (Point m) := P.trips.val.map P.cell

/-- The box of a place: its corner, and a side for each loop of two trips or more. A loop of one trip adds nothing. -/
def box (P : Place n m) : Box m :=
  ⟨P.corner, ((List.finRange n).filter fun i => 2 ≤ P.range i).map fun i => (P.column i, P.range i)⟩

/-- Every loop takes a trip, and the box is proper: the columns of the loops with two trips or more are independent. A
place with an empty loop has no cell, and its box still has its corner. -/
def Proper (P : Place n m) : Prop := (∀ i, 0 < P.range i) ∧ P.box.Proper

instance (P : Place n m) [Decidable P.box.Proper] : Decidable P.Proper := inferInstanceAs (Decidable (_ ∧ _))

/-! ### Cells read more than once -/

/-- The place with one trip for each loop whose column is zero. Its cell does not read those loops. -/
def once (P : Place n m) : Place n m := { P with range := fun i => if P.column i = 0 then 1 else P.range i }

/-- How many trips the loops whose column is zero take together. -/
def times (P : Place n m) : ℕ := ∏ i with P.column i = 0, P.range i

/-! ### A reader and its writer -/

/-- The writer's trip as a whole-number sum of the reader's trip `y`. -/
def writerTrip (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (y : Fin k → ℤ) : Fin n → ℤ := fun i => ∑ j, M i j * y j + c i

/-- **`M` and `c` tie the reader to the writer:** at every trip `y` of the reader, `M y + c` is a trip of the writer, and
the writer stores there the cell that the reader loads. -/
def Tied (writer : Place n m) (reader : Place k m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) : Prop :=
  ∀ y ∈ reader.trips, writerTrip M c y ∈ writer.trips ∧ writer.cell (writerTrip M c y) = reader.cell y

instance (writer : Place n m) (reader : Place k m) M c : Decidable (writer.Tied reader M c) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

/-- **The equations of a tie.** The writer's cell at `c` is the reader's corner, and each column of the reader is the sum
of the writer's columns that `M` says. A loop of the writer that takes one trip stays at 0. The columns of the reader's
loops of one trip do not count. -/
def Solves (writer : Place n m) (reader : Place k m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) : Prop :=
  writer.cell c = reader.corner ∧ (∀ j, 2 ≤ reader.range j → ∑ i, M i j • writer.column i = reader.column j) ∧
    ∀ i, writer.range i = 1 → c i = 0 ∧ ∀ j, 2 ≤ reader.range j → M i j = 0

instance (writer : Place n m) (reader : Place k m) M c : Decidable (writer.Solves reader M c) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

/-- The trip at which `∑ j, a j * y j` is least: a coordinate is at its last value where its factor is below zero, and at
0 where it is not. -/
def lowTrip (a : Fin k → ℤ) (range : Fin k → ℕ) : Fin k → ℤ := fun j => if a j < 0 then range j - 1 else 0

/-- The trip at which it is greatest. -/
def highTrip (a : Fin k → ℤ) (range : Fin k → ℕ) : Fin k → ℤ := fun j => if 0 < a j then range j - 1 else 0

/-- The dependences of a writer and a reader: each trip that stores a cell with each trip that loads it. -/
noncomputable def dependences (writer : Place n m) (reader : Place k m) : List (Trip × Trip) :=
  ((writer.trips ×ˢ reader.trips).filter fun t => writer.cell t.1 = reader.cell t.2).toList.map fun t =>
    (List.ofFn t.1, List.ofFn t.2)

end Place

namespace Box

variable {m : ℕ}

/-- The canonical spelling, computed: an edge below zero is walked from its other end, which moves the corner there, and
the sides are sorted by their edges. -/
def spelling (b : Box m) : Box m where
  corner := b.corner + (b.sides.map fun s => if s.1 < 0 then ((s.2 : ℤ) - 1) • s.1 else 0).sum
  sides := (b.sides.map fun s => if s.1 < 0 then (-s.1, s.2) else s).insertionSort fun s t => s.1 ≤ t.1

/-- **The parts make up the whole:** its points are those of the parts, and no two parts share one. -/
def MadeOf (whole : Box m) (parts : List (Box m)) : Prop :=
  (∀ p, p ∈ whole.points ↔ ∃ b ∈ parts, p ∈ b.points) ∧ parts.Pairwise fun b c => ∀ p ∈ b.points, p ∉ c.points

end Box

end NormalForm
