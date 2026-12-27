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
box: the number is the corner, the multiples of a coordinate are an edge, and its range is the extent. The last part says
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

/-! ## What is proved -/

namespace Statement

/-! ### Places whose cell is a whole-number sum of the loops

A `Place` is a box of trips and the cell of each trip, a number plus a whole multiple of each
coordinate. -/

/-- **A place is a way to write its cells:** where every loop takes a trip, they are the points of its box. -/
def place_box : Prop :=
  ∀ (n m : ℕ) (P : Place n m), (∀ i, 0 < P.range i) → ∀ p, p ∈ P.cells ↔ p ∈ P.box.points

/-- A place is proper exactly when every loop takes a trip and the columns of the loops with two trips or more are
linearly independent. -/
def place_proper : Prop :=
  ∀ (n m : ℕ) (P : Place n m),
    P.Proper ↔ (∀ i, 0 < P.range i) ∧ LinearIndependent ℤ fun i : {i // 2 ≤ P.range i} => P.column i

/-- A proper place reads each of its cells at one trip alone. -/
def place_injective : Prop := ∀ (n m : ℕ) (P : Place n m), P.Proper → Set.InjOn P.cell P.trips

/-- `Box.spelling` computes the canonical spelling of a proper box. -/
def box_spelling : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.spelling.Proper ∧ b.spelling.Canonical ∧ b.SamePoints b.spelling

/-- **Two proper places read the same cells exactly when their boxes have one canonical spelling.** -/
def same_cells : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m), P.Proper → Q.Proper →
    (P.cells = Q.cells ↔ P.box.spelling = Q.box.spelling)

/-- **The link between their trips.** Where two proper places read the same cells, exactly one map `e` from the trips of
the one to those of the other keeps the cell. It is one-to-one, and on the loops with two trips or more it is a renaming
`σ` with some loops reversed. The columns say which: loop `σ i` has the range of `i`, and its column or the opposite
one. -/
def same_cells_link : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m), P.Proper → Q.Proper → P.cells = Q.cells →
    ∃ e : P.trips ≃ Q.trips, (∀ x, Q.cell (e x) = P.cell x) ∧
      (∀ f : P.trips → Q.trips, (∀ x, Q.cell (f x) = P.cell x) → f = e) ∧
      ∃ (σ : {i // 2 ≤ P.range i} ≃ {j // 2 ≤ Q.range j}) (reversed : {i // 2 ≤ P.range i} → Bool), ∀ i,
        Q.range (σ i) = P.range i ∧ Q.column (σ i) = (if reversed i then -P.column i else P.column i) ∧
          ∀ x : P.trips, (e x).1 (σ i) = if reversed i then P.range i - 1 - x.1 i else x.1 i

/-- **As often.** Two places, proper or not, read the same cells equally often exactly when some one-to-one map between
their trips keeps the cell. -/
def same_reads : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m),
    P.reads = Q.reads ↔ ∃ e : P.trips ≃ Q.trips, ∀ x, Q.cell (e x) = P.cell x

/-- Where the columns are independent but for some that are zero, each cell is read as often as the loops of those columns
have trips together. -/
def reads_times : Prop :=
  ∀ (n m : ℕ) (P : Place n m), (∀ i, 0 < P.range i) → P.once.Proper →
    P.cells = P.once.cells ∧ ∀ p ∈ P.cells, P.reads.count p = P.times

/-- Two such places read the same cells equally often exactly when they read the same cells once those loops are left out,
and those loops have as many trips in both. -/
def same_reads_times : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m), (∀ i, 0 < P.range i) → (∀ i, 0 < Q.range i) →
    P.once.Proper → Q.once.Proper → (P.reads = Q.reads ↔ P.once.cells = Q.once.cells ∧ P.times = Q.times)

/-! ### Boxes that together are one box

The boxes have the same sides and stand at different corners. The side that changes is written first, and the order of the
sides does not matter (`box_order`). -/

/-- The order of the sides changes neither the points nor whether the box is proper. -/
def box_order : Prop :=
  ∀ (m : ℕ) (b : Point m) (s t : List (Point m × ℕ)), s.Perm t →
    (Box.mk b s).SamePoints ⟨b, t⟩ ∧ ((Box.mk b s).Proper ↔ (Box.mk b t).Proper)

/-- **End to end.** The second box starts where the edge `v` of the first ends. The extents add. -/
def box_end_to_end : Prop :=
  ∀ (m : ℕ) (b v : Point m) (n k : ℕ) (s : List (Point m × ℕ)), (Box.mk b ((v, n) :: s)).Proper →
    (Box.mk b ((v, n + k) :: s)).Proper ∧
      (Box.mk b ((v, n + k) :: s)).MadeOf [⟨b, (v, n) :: s⟩, ⟨b + (n : ℤ) • v, (v, k) :: s⟩]

/-- **A new direction.** The step between the corners is independent of the edges. It is one more edge, of extent 2. -/
def box_new_side : Prop :=
  ∀ (m : ℕ) (b c : Point m) (s : List (Point m × ℕ)), (Box.mk b s).Proper →
    ((Box.mk b ((c - b, 2) :: s)).Proper ↔
      LinearIndependent ℤ (Fin.cons (c - b) fun i : Fin s.length => s[i].1 : Fin (s.length + 1) → Point m)) ∧
    ((Box.mk b ((c - b, 2) :: s)).Proper → (Box.mk b ((c - b, 2) :: s)).MadeOf [⟨b, s⟩, ⟨c, s⟩])

/-- **Interleaved.** The step `h` between the corners is half an edge. The edge is halved and its extent doubled. -/
def box_interleaved : Prop :=
  ∀ (m : ℕ) (b h : Point m) (n : ℕ) (s : List (Point m × ℕ)), (Box.mk b (((2 : ℤ) • h, n) :: s)).Proper →
    (Box.mk b ((h, 2 * n) :: s)).Proper ∧
      (Box.mk b ((h, 2 * n) :: s)).MadeOf [⟨b, ((2 : ℤ) • h, n) :: s⟩, ⟨b + h, ((2 : ℤ) • h, n) :: s⟩]

/-- **A row of places in a new direction.** `k` boxes, each the step `t` after the last, are one box with the side `t` by
`k`. -/
def box_row_new : Prop :=
  ∀ (m : ℕ) (b t : Point m) (k : ℕ) (s : List (Point m × ℕ)), (Box.mk b ((t, k) :: s)).Proper →
    (Box.mk b ((t, k) :: s)).MadeOf ((List.range k).map fun p : ℕ => ⟨b + (p : ℤ) • t, s⟩)

/-- **A row of places end to end.** The step is an edge times its extent, and the box is `k` times as long. -/
def box_row_end : Prop :=
  ∀ (m : ℕ) (b v : Point m) (n k : ℕ) (s : List (Point m × ℕ)), 0 < k → (Box.mk b ((v, n) :: s)).Proper →
    (Box.mk b ((v, k * n) :: s)).Proper ∧
      (Box.mk b ((v, k * n) :: s)).MadeOf
        ((List.range k).map fun p : ℕ => ⟨b + (p : ℤ) • (n : ℤ) • v, (v, n) :: s⟩)

/-- **Only these.** Two boxes with the same sides, the first proper, make up a proper box exactly when the step between
their corners is independent of the edges, or is an edge times its extent, or is half an edge. The step may be taken from
either corner. -/
def box_only : Prop :=
  ∀ (m : ℕ) (b c : Point m) (s : List (Point m × ℕ)), (Box.mk b s).Proper →
    ((∃ w : Box m, w.Proper ∧ w.MadeOf [⟨b, s⟩, ⟨c, s⟩]) ↔
      (Box.mk b ((c - b, 2) :: s)).Proper ∨ ∃ e ∈ s, c - b = (e.2 : ℤ) • e.1 ∨ b - c = (e.2 : ℤ) • e.1 ∨
        (2 : ℤ) • (c - b) = e.1 ∨ (2 : ℤ) • (b - c) = e.1)

/-- Where the two may share points there is one more way, and no other: the step is a whole multiple of an edge and no
longer than its extent. The two then overlap, touch, or are one place. -/
def box_only_union : Prop :=
  ∀ (m : ℕ) (b c : Point m) (s : List (Point m × ℕ)), (Box.mk b s).Proper →
    ((∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ (Box.mk b s).points ∨ p ∈ (Box.mk c s).points) ↔
      b = c ∨ (Box.mk b ((c - b, 2) :: s)).Proper ∨ ∃ e ∈ s, (∃ j : ℤ, |j| ≤ e.2 ∧ c - b = j • e.1) ∨
        (2 : ℤ) • (c - b) = e.1 ∨ (2 : ℤ) • (b - c) = e.1)

/-! ### A reader tied to its writer

The writer is a proper place. The reader is any place whose loops all take a trip. -/

/-- **The reader loads only cells the writer stores exactly when it is tied to it:** the writer's trip is then a
whole-number sum of the reader's trip. -/
def tie_exists : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m), writer.Proper → (∀ j, 0 < reader.range j) →
    ((∀ y ∈ reader.trips, reader.cell y ∈ writer.cells) ↔ ∃ M c, writer.Tied reader M c)

/-- **There is one tie.** `c` is fixed, and so is the column of `M` for each loop of the reader with two trips or more. A
loop of one trip reads nothing of `M`. -/
def tie_unique : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m), writer.Proper → (∀ j, 0 < reader.range j) →
    ∀ M c M' c', writer.Tied reader M c → writer.Tied reader M' c' →
      c = c' ∧ ∀ i j, 2 ≤ reader.range j → M i j = M' i j

/-- **The least and the greatest of a whole-number sum over a box** are at the trips that the signs of its factors
pick. -/
def sum_ends : Prop :=
  ∀ (k : ℕ) (a : Fin k → ℤ) (r : Fin k → ℕ), (∀ j, 0 < r j) →
    (∀ j, 0 ≤ Place.lowTrip a r j ∧ Place.lowTrip a r j < r j) ∧
    (∀ j, 0 ≤ Place.highTrip a r j ∧ Place.highTrip a r j < r j) ∧
    ∀ y : Fin k → ℤ, (∀ j, 0 ≤ y j ∧ y j < r j) →
      ∑ j, a j * Place.lowTrip a r j ≤ ∑ j, a j * y j ∧ ∑ j, a j * y j ≤ ∑ j, a j * Place.highTrip a r j

/-- **The check of a tie, with no search and no trip listed.** `M` and `c` solve the equations, and each coordinate of the
writer's trip is in its range at the two ends. -/
def tie_check : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ),
    (∀ j, 0 < reader.range j) →
    (writer.Tied reader M c ↔ writer.Solves reader M c ∧
      ∀ i, 0 ≤ Place.writerTrip M c (Place.lowTrip (M i) reader.range) i ∧
        Place.writerTrip M c (Place.highTrip (M i) reader.range) i < writer.range i)

/-- The equations have one solution at most. So `M` and `c` are solved for and not searched for. -/
def tie_solved : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m), writer.Proper →
    ∀ M c M' c', writer.Solves reader M c → writer.Solves reader M' c' →
      c = c' ∧ ∀ i j, 2 ≤ reader.range j → M i j = M' i j

/-- The writer's coordinate `i` is the reader's coordinate `j` plus `a` at every trip exactly when row `i` of `M` is that
one coordinate and `a` is the entry of `c`. With `a` zero it is **the same loop, trip to trip**. -/
def same_loop : Prop :=
  ∀ (n k m : ℕ) (reader : Place k m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (i : Fin n) (j : Fin k) (a : ℤ),
    (∀ l, 0 < reader.range l) →
    ((∀ y ∈ reader.trips, Place.writerTrip M c y i = y j + a) ↔
      c i = a ∧ ∀ l, 2 ≤ reader.range l → M i l = if l = j then 1 else 0)

/-- **The dependences are the pairs `(M y + c, y)`** where `M y + c` is a trip of the writer. For a tied reader that is
every trip `y`. The equations are enough: the reader may load other cells as well, which the writer does not store. -/
def tie_dependences : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m) M c, writer.Proper → writer.Solves reader M c →
    ∀ s, s ∈ Place.dependences writer reader ↔ ∃ y ∈ reader.trips, Place.writerTrip M c y ∈ writer.trips ∧
      s = (List.ofFn (Place.writerTrip M c y), List.ofFn y)

/-- **Sharing `d` loops is legal** where in each of them the writer's trip is the reader's own coordinate less a number
that is zero or more. Both nests have those loops. -/
def share_back : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m) M c, writer.Proper → writer.Solves reader M c →
    ∀ (d : ℕ) (hn : d ≤ n) (hk : d ≤ k),
      (∀ i : Fin d, ∃ a ≥ 0, ∀ y ∈ reader.trips, Place.writerTrip M c y (i.castLE hn) = y (i.castLE hk) - a) →
        LegalToShare (Place.dependences writer reader) d

/-- **Sharing one loop is not legal** where in the first the writer's trip is the reader's coordinate plus a number above
zero, and the reader loads some cell the writer stores. So no deeper sharing is (`legal_depths`). -/
def share_ahead : Prop :=
  ∀ (n k m : ℕ) (writer : Place (n + 1) m) (reader : Place (k + 1) m) M c, writer.Proper → writer.Solves reader M c →
    (∃ y ∈ reader.trips, Place.writerTrip M c y ∈ writer.trips) →
      (∃ a > 0, ∀ y ∈ reader.trips, Place.writerTrip M c y 0 = y 0 + a) →
        ¬ LegalToShare (Place.dependences writer reader) 1

end Statement

end NormalForm
