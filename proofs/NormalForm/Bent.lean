import Mathlib.Data.Fintype.BigOperators
import NormalForm.Place
import NormalForm.Work

/-!
# Places with a threshold in a coordinate, and their pieces

The cell of a `Place` moves by a whole multiple of each coordinate. Here it moves by any function of each coordinate, one
function for each, and what one coordinate adds does not depend on the others. `X[i, max(a - 3, 0)]` is such a place: `i`
adds a line, and `a` adds a line only piece by piece. Cut the range of `a` where the line turns, and each piece is a
`Place`. `Statements` says what is proved: that everything known of a place applies to the pieces, and that the coarsest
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

end NormalForm
