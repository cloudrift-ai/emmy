import Mathlib.Data.Fintype.BigOperators
import NormalForm.Place
import NormalForm.Work

/-!
# Places with a threshold in a coordinate, and their pieces

The cell of a `Place` moves by a whole multiple of each coordinate. Here it moves by any function of each coordinate, one
function for each, and what one coordinate adds does not depend on the others. `X[i, max(a - 3, 0)]` is such a place: `i`
adds a line, and `a` adds a line only piece by piece. Cut the range of `a` where the line turns, and each piece is a
`Place`. The last part says what is proved: that everything known of a place applies to the pieces, and that the coarsest
cut is fixed by the place. `Pieces`, `ByPieces` and `Bends` prove it. Nothing in the kernels or in their normal form reads
this file.

One function for each coordinate is less to say than one for a chosen coordinate and a column for each of the others. A
coordinate that adds a line has one piece, so where one coordinate bends, the pieces are the pieces of that one.
-/

namespace NormalForm

variable {n k m : ℕ}

/-! ### A range cut into pieces on which a function is a line

A piece of a range is its first number and its length. A cut of `0..n` is written as the lengths of its pieces, in
order: 4 and 4 for `0..4` and `4..8`. -/

/-- `F` is a line on the `l` numbers from `t` on: every step adds the same `s`. -/
def LineOn (F : ℕ → Point m) (t l : ℕ) : Prop := ∃ s : Point m, ∀ u < l, F (t + u) = F t + (u : ℤ) • s

/-- What a step adds there. A piece of one number has no step, and this is zero. So no value past the piece is read. -/
def slope (F : ℕ → Point m) (t l : ℕ) : Point m := if 2 ≤ l then F (t + 1) - F t else 0

/-- The pieces with these lengths, one after the other from `t` on. -/
def piecesFrom (t : ℕ) : List ℕ → List (ℕ × ℕ)
  | [] => []
  | l :: lengths => (t, l) :: piecesFrom (t + l) lengths

/-- **The lengths cut `0..n` into lines of `F`:** no piece is empty, together they are the range, and `F` is a line on
each. -/
structure InLines (F : ℕ → Point m) (n : ℕ) (lengths : List ℕ) : Prop where
  pos : ∀ l ∈ lengths, 0 < l
  sum : lengths.sum = n
  line : ∀ p ∈ piecesFrom 0 lengths, LineOn F p.1 p.2

/-- **The coarsest cut:** from 0 on, take the longest piece on which `F` is a line, again and again. -/
def coarsest (F : ℕ → Point m) : ℕ → List ℕ
  | 0 => []
  | n + 1 => grow 0 1 n
where
  /-- The piece from `t` on has `l` numbers so far, and `left` numbers come after them. It takes the next one where that
  is on its line. One number has no line yet, so it takes the next one always. -/
  grow (t l : ℕ) : (left : ℕ) → List ℕ
    | 0 => [l]
    | left + 1 => if l = 1 ∨ F (t + l) = F t + (l : ℤ) • slope F t l then grow t (l + 1) left else l :: grow (t + l) 1 left

/-! ### The place and its pieces -/

/-- A place in a nest of `n` loops to whose cell each coordinate adds a function of its own. -/
structure Bent (n m : ℕ) where
  range : Fin n → ℕ
  corner : Point m
  part : Fin n → ℕ → Point m

/-- A place whose cell is a whole-number sum is the case where every part is a line. -/
def Place.asBent (P : Place n m) : Bent n m := ⟨P.range, P.corner, fun i t => (t : ℤ) • P.column i⟩

/-- Entry `e` of what coordinate `i` adds is the expression `f i e` of it. -/
def partsOf (f : Fin n → Fin m → Formula) (i : Fin n) (t : ℕ) : Point m := toLex fun e => (f i e).eval t

namespace Bent

/-- The trips, as for a `Place`. -/
def trips (B : Bent n m) : Finset (Fin n → ℤ) := Fintype.piFinset fun i => Finset.Ico 0 (B.range i : ℤ)

/-- The cell of the trip `x`. A trip is whole numbers, as for a `Place`, and a part is a function of a natural number. No
coordinate of a trip is below zero, so nothing is lost. -/
def cell (B : Bent n m) (x : Fin n → ℤ) : Point m := B.corner + ∑ i, B.part i (x i).toNat

/-- The cells of all trips, as a set. -/
def cells (B : Bent n m) : Finset (Point m) := B.trips.image B.cell

/-- The cells of all trips, each as often as it is read. -/
def reads (B : Bent n m) : Multiset (Point m) := B.trips.val.map B.cell

/-- `cut` gives a cut for each coordinate, into pieces on which its part is a line. -/
def Cut (B : Bent n m) (cut : Fin n → List ℕ) : Prop := ∀ i, InLines (B.part i) (B.range i) (cut i)

/-- The coarsest cut of each coordinate. -/
def coarsest (B : Bent n m) (i : Fin n) : List ℕ := NormalForm.coarsest (B.part i) (B.range i)

end Bent

/-- A piece of the trips is a piece of each range. These are all of them. -/
def piecesOf (cut : Fin n → List ℕ) : Finset (Fin n → ℕ × ℕ) := Fintype.piFinset fun i => (piecesFrom 0 (cut i)).toFinset

/-- The first trip of a piece. The trip `y` of the piece is the trip `y + first p` of the whole. -/
def first (p : Fin n → ℕ × ℕ) : Fin n → ℤ := fun i => (p i).1

/-- **A piece is a place.** Its ranges are the lengths, its corner is the cell at its first trip, and its columns are what
a step adds there. -/
def Bent.piece (B : Bent n m) (p : Fin n → ℕ × ℕ) : Place n m where
  range i := (p i).2
  corner := B.cell (first p)
  column i := slope (B.part i) (p i).1 (p i).2

/-! ### What is asked of the whole and of its pieces -/

/-- The arguments of repeated work (`WorkRepeats`) that a cell is: one for each entry. -/
def entries (cell : (Fin n → ℤ) → Point m) (e : Fin m) (x : Fin n → ℕ) : ℤ := ofLex (cell fun i => x i) e

/-- The number `c` of a tie to the piece `p`, for trips written in the coordinates of the whole:
`M y + ownStart M c p` at the trip `y` of the whole is `M (y - first p) + c`. -/
def ownStart (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (p : Fin k → ℕ × ℕ) : Fin n → ℤ :=
  fun i => c i - ∑ j, M i j * first p j

/-- The dependences of a writer and a bent reader, as `Place.dependences`. -/
noncomputable def Bent.dependences (writer : Place n m) (reader : Bent k m) : List (Trip × Trip) :=
  ((writer.trips ×ˢ reader.trips).filter fun t => writer.cell t.1 = reader.cell t.2).toList.map fun t =>
    (List.ofFn t.1, List.ofFn t.2)

/-- The dependences of the writer and the piece `p`, with the trips of the piece in the coordinates of the whole. -/
noncomputable def Bent.pieceDependences (writer : Place n m) (reader : Bent k m) (p : Fin k → ℕ × ℕ) :
    List (Trip × Trip) :=
  (writer.dependences (reader.piece p)).map fun s => (s.1, List.zipWith (· + ·) s.2 (List.ofFn (first p)))

/-! ### How often an expression bends -/

mutual

/-- How many comparisons the expression holds. A least and a greatest are one each. -/
def Formula.comparisons : Formula → ℕ
  | .lit _ | .var => 0
  | .add a b | .sub a b => a.comparisons + b.comparisons
  | .mul _ a | .div a _ | .mod a _ => a.comparisons
  | .min a b | .max a b => a.comparisons + b.comparisons + 1
  | .choose t a b => t.comparisons + (a.comparisons + b.comparisons)

def Test.comparisons : Test → ℕ
  | .le a b => a.comparisons + b.comparisons + 1
  | .not t => t.comparisons
  | .and t u | .or t u => t.comparisons + u.comparisons

end

mutual

/-- The expression has no quotient and no remainder, and no comparison stands inside a side of another. -/
def Formula.plain : Formula → Bool
  | .lit _ | .var => true
  | .add a b | .sub a b => a.plain && b.plain
  | .mul _ a => a.plain
  | .div _ _ | .mod _ _ => false
  | .min a b | .max a b => a.plain && b.plain && !a.compares && !b.compares
  | .choose t a b => t.plain && a.plain && b.plain

def Test.plain : Test → Bool
  | .le a b => a.plain && b.plain && !a.compares && !b.compares
  | .not t => t.plain
  | .and t u | .or t u => t.plain && u.plain

end

/-! ## What is proved -/

namespace Statement

/-! ### A range cut where a function turns

`F` gives a point for each number of a range, and a cut of the range is the lengths of its pieces, in order. -/

/-- One number or two are always a line. So many cuts can have the fewest pieces, and "the longest piece, from the left" is
what makes the cut one cut. -/
def short_line : Prop := ∀ (m : ℕ) (F : ℕ → Point m) (t l : ℕ), l ≤ 2 → LineOn F t l

/-- **The coarsest cut is a cut into lines, and the only one where no piece can take the number after it.** -/
def coarsest_unique : Prop :=
  ∀ (m : ℕ) (F : ℕ → Point m) (n : ℕ) (lengths : List ℕ),
    lengths = coarsest F n ↔ InLines F n lengths ∧
      ∀ p ∈ piecesFrom 0 lengths, p.1 + p.2 < n → ¬ LineOn F p.1 (p.2 + 1)

/-- **No cut into lines has fewer pieces.** -/
def coarsest_fewest : Prop :=
  ∀ (m : ℕ) (F : ℕ → Point m) (n : ℕ) (lengths : List ℕ), InLines F n lengths →
    (coarsest F n).length ≤ lengths.length

/-- It has one piece exactly when `F` is a line all along the range. -/
def coarsest_line : Prop :=
  ∀ (m : ℕ) (F : ℕ → Point m) (n : ℕ), 0 < n → (coarsest F n = [n] ↔ LineOn F 0 n)

/-- **It reads the values below the range and nothing else.** So two ways to write a function have one cut where they agree
on the range. -/
def coarsest_values : Prop :=
  ∀ (m : ℕ) (F G : ℕ → Point m) (n : ℕ), (∀ t < n, F t = G t) → coarsest F n = coarsest G n

/-! ### A place with a threshold in a coordinate is its pieces

Each coordinate of a `Bent` place adds a function of its own to the cell. `cut` is any cut of each range into pieces on
which that function is a line, not only the coarsest. -/

/-- **A `Place` is a bent place with one piece,** where every loop takes a trip. -/
def place_one_piece : Prop :=
  ∀ (n m : ℕ) (P : Place n m), (∀ i, 0 < P.range i) →
    P.asBent.trips = P.trips ∧ (∀ x ∈ P.trips, P.asBent.cell x = P.cell x) ∧ P.asBent.coarsest = fun i => [P.range i]

/-- **The coarsest cut is fixed by the place.** Two bent places with the same ranges and the same cell at every trip have
the same coarsest cut, however their functions are written, and under any cut they have the same pieces. -/
def coarsest_fixed : Prop :=
  ∀ (n m : ℕ) (B C : Bent n m), (∀ i, 0 < B.range i) → B.range = C.range → (∀ x ∈ B.trips, B.cell x = C.cell x) →
    B.coarsest = C.coarsest ∧ ∀ cut, B.Cut cut → ∀ p ∈ piecesOf cut, B.piece p = C.piece p

/-- There are as many pieces as the product of the numbers of pieces of each coordinate. So where one coordinate bends and
each other one has one piece, they are the pieces of that coordinate. -/
def pieces_number : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut → (piecesOf cut).card = ∏ i, (cut i).length

/-- **Every trip lies in exactly one piece, and the cell there is the cell of the piece.** The trip of the piece is counted
from the first one of the piece. -/
def bent_trips : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut →
    (∀ x ∈ B.trips, ∃! p, p ∈ piecesOf cut ∧ x - first p ∈ (B.piece p).trips) ∧
      ∀ p ∈ piecesOf cut, ∀ y ∈ (B.piece p).trips, y + first p ∈ B.trips ∧ B.cell (y + first p) = (B.piece p).cell y

/-- The cells are those of the pieces together. -/
def bent_cells : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut → B.cells = (piecesOf cut).biUnion fun p => (B.piece p).cells

/-- Each cell is read as often as the pieces read it, added up. -/
def bent_reads : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut → B.reads = ∑ p ∈ piecesOf cut, (B.piece p).reads

/-! ### Repeated work, by pieces -/

/-- **Two trips pass the same arguments exactly when two trips of one piece do, or two pieces read a common cell.** -/
def bent_repeats : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut →
    (WorkRepeats (tripsOf B.range) (entries B.cell) ↔
      (∃ p ∈ piecesOf cut, WorkRepeats (tripsOf (B.piece p).range) (entries (B.piece p).cell)) ∨
        ∃ p ∈ piecesOf cut, ∃ q ∈ piecesOf cut, p ≠ q ∧ ¬ Disjoint (B.piece p).cells (B.piece q).cells)

/-- For one piece it is the question about whole-number sums (`work_of_sums`): some step that is not zero and is shorter
than each range does not move the cell. -/
def place_repeats : Prop :=
  ∀ (n m : ℕ) (P : Place n m), WorkRepeats (tripsOf P.range) (entries P.cell) ↔
    ∃ d : Fin n → ℤ, d ≠ 0 ∧ (∀ i, |d i| < P.range i) ∧ ∑ i, d i • P.column i = 0

/-- **When two places read a common cell** that differ only in the corner and in the loop `j`, as two pieces of one bend
do: a trip `u` of `j` in the one, a trip `v` in the other, and a step along the other loops. -/
def pieces_meet : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (j : Fin n), (∀ i, i ≠ j → P.range i = Q.range i ∧ P.column i = Q.column i) →
    (¬ Disjoint P.cells Q.cells ↔ ∃ u < P.range j, ∃ v < Q.range j, ∃ d : Fin n → ℤ,
      d j = 0 ∧ (∀ i, i ≠ j → |d i| < P.range i) ∧
        P.corner + (u : ℤ) • P.column j + ∑ i, d i • P.column i = Q.corner + (v : ℤ) • Q.column j)

/-- **The other loops drop out** where each entry of the cell reads the loop `j` alone, or does not read it and is the same
at both corners. What is left is one equation in the two unknowns `u` and `v`, each below its range. -/
def pieces_meet_alone : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (j : Fin n), (∀ i, i ≠ j → P.range i = Q.range i ∧ P.column i = Q.column i) →
    (∀ i, i ≠ j → 0 < P.range i) →
    (∀ e, (∀ i, i ≠ j → P.column i e = 0) ∨ P.column j e = 0 ∧ Q.column j e = 0 ∧ P.corner e = Q.corner e) →
    (¬ Disjoint P.cells Q.cells ↔ ∃ u < P.range j, ∃ v < Q.range j,
      P.corner + (u : ℤ) • P.column j = Q.corner + (v : ℤ) • Q.column j)

/-! ### A bent reader and its writer, by pieces

The writer is a proper place. -/

/-- **A bent reader loads only cells the writer stores exactly when each of its pieces is tied to the writer.** -/
def bent_tie : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), writer.Proper → reader.Cut cut →
    ((∀ y ∈ reader.trips, reader.cell y ∈ writer.cells) ↔
      ∀ p ∈ piecesOf cut, ∃ M c, writer.Tied (reader.piece p) M c)

/-- **The writer's trip is that of the tie of the piece,** written in the reader's own coordinates: at a trip `y` that lies
in the piece `p` it is `M y + ownStart M c p`, and no other trip stores the cell. -/
def bent_tie_trip : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), writer.Proper → reader.Cut cut →
    ∀ p ∈ piecesOf cut, ∀ M c, writer.Tied (reader.piece p) M c → ∀ y, y - first p ∈ (reader.piece p).trips →
      Place.writerTrip M (ownStart M c p) y ∈ writer.trips ∧
        ∀ x ∈ writer.trips, writer.cell x = reader.cell y ↔ x = Place.writerTrip M (ownStart M c p) y

/-- **The dependences are those of the pieces,** with the trips of each piece in the reader's own coordinates. The writer is
any place here. -/
def bent_dependences : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), reader.Cut cut →
    ∀ s, s ∈ Bent.dependences writer reader ↔ ∃ p ∈ piecesOf cut, s ∈ Bent.pieceDependences writer reader p

/-- **So sharing `d` loops is legal exactly when it is legal for every piece.** -/
def bent_share : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), reader.Cut cut →
    ∀ d, LegalToShare (Bent.dependences writer reader) d ↔
      ∀ p ∈ piecesOf cut, LegalToShare (Bent.pieceDependences writer reader p) d

/-- The dependences of one piece from its equations, as `tie_dependences`: the pairs `(M y + ownStart M c p, y)` where `y`
lies in the piece. -/
def piece_dependences : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) p M c, writer.Proper → writer.Solves (reader.piece p) M c →
    ∀ s, s ∈ Bent.pieceDependences writer reader p ↔ ∃ y, y - first p ∈ (reader.piece p).trips ∧
      Place.writerTrip M (ownStart M c p) y ∈ writer.trips ∧
        s = (List.ofFn (Place.writerTrip M (ownStart M c p) y), List.ofFn y)

/-- Sharing `d` loops is legal for a piece where at the trips of the piece the writer's trip is, in each of the `d` loops,
the reader's own coordinate less a number that is zero or more. The number may differ from piece to piece. -/
def piece_share_back : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) p M c, writer.Proper → writer.Solves (reader.piece p) M c →
    ∀ (d : ℕ) (hn : d ≤ n) (hk : d ≤ k),
      (∀ i : Fin d, ∃ a ≥ 0, ∀ y, y - first p ∈ (reader.piece p).trips →
        Place.writerTrip M (ownStart M c p) y (i.castLE hn) = y (i.castLE hk) - a) →
          LegalToShare (Bent.pieceDependences writer reader p) d

/-- **One trip that loads a cell stored further ahead is enough:** where at some trip of some piece the writer's trip is
past the reader's in the first loop, sharing that loop is not legal. -/
def bent_share_ahead : Prop :=
  ∀ (n k m : ℕ) (writer : Place (n + 1) m) (reader : Bent (k + 1) m) (cut : Fin (k + 1) → List ℕ),
    writer.Proper → reader.Cut cut → ∀ p ∈ piecesOf cut, ∀ M c, writer.Solves (reader.piece p) M c →
      ∀ y, y - first p ∈ (reader.piece p).trips → Place.writerTrip M (ownStart M c p) y ∈ writer.trips →
        y 0 < Place.writerTrip M (ownStart M c p) y 0 → ¬ LegalToShare (Bent.dependences writer reader) 1

/-! ### How many pieces an expression has -/

/-- **One more than the comparisons, at the most,** where the expressions have no quotient and no remainder, and no
comparison stands inside a side of another. The comparisons of all entries of the cell count together. -/
def pieces_of_expressions : Prop :=
  ∀ (k m : ℕ) (f : Fin k → Fin m → Formula) (i : Fin k) (n : ℕ), (∀ e, (f i e).plain = true) →
    (coarsest (partsOf f i) n).length ≤ ∑ e, (f i e).comparisons + 1

/-- `max(x - c, 0)`, `min(x, c)` and `x <= c ? a * x + b : d` have two pieces at the most, on every range. So has
`s <= t ? a : b` where none of the four holds a comparison, a quotient or a remainder. -/
def threshold_pieces : Prop :=
  ∀ n : ℕ,
    let few (e : Formula) := (coarsest (partsOf (fun (_ : Fin 1) (_ : Fin 1) => e) 0) n).length ≤ 2
    (∀ c : ℤ, few (.max (.sub .var (.lit c)) (.lit 0))) ∧ (∀ c : ℤ, few (.min .var (.lit c))) ∧
      (∀ a b c d : ℤ, few (.choose (.le .var (.lit c)) (.add (.mul a .var) (.lit b)) (.lit d))) ∧
        ∀ s t a b : Formula, (∀ e ∈ [s, t, a, b], e.plain = true ∧ e.compares = false) → few (.choose (.le s t) a b)

end Statement

end NormalForm
