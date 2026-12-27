import NormalForm.Bends
import NormalForm.ByPieces
import NormalForm.Examples.Places

/-!
# Places with a threshold in a coordinate
-/

namespace NormalForm.Examples

/-- One loop of `n` trips over one dimension, and the index in it is the expression `e` of the loop. -/
def bent1 (n : ℕ) (e : Formula) : Bent 1 1 := ⟨![n], point1 0, partsOf fun _ _ => e⟩

/-- The one coordinate cut into pieces of these lengths, and one of its pieces. -/
def cut1 (lengths : List ℕ) : Fin 1 → List ℕ := fun _ => lengths
def at1 (t l : ℕ) : Fin 1 → ℕ × ℕ := fun _ => (t, l)

/-- `a < 4 ? a : 0` over `0..8`. -/
def head : Bent 1 1 := bent1 8 (.choose (.le x 3) x 0)

-- Two pieces: `0..4` reads `X[a]`, and `4..8` reads the one cell `X[0]` four times.
example : head.coarsest = cut1 [4, 4] := by decide
example : (head.piece (at1 0 4)).range = ![4] ∧ (head.piece (at1 0 4)).corner = point1 0 ∧
    (head.piece (at1 0 4)).column = ![point1 1] := by decide
example : (head.piece (at1 4 4)).range = ![4] ∧ (head.piece (at1 4 4)).corner = point1 0 ∧
    (head.piece (at1 4 4)).column = ![0] := by decide
#guard head.reads = (head.piece (at1 0 4)).reads + (head.piece (at1 4 4)).reads

-- `max(a - 3, 0)` is flat on `0..4` and `min(a, 5)` is `a` on `0..6`. The number at the turn is on both lines, and the
-- piece on the left takes it.
example : (bent1 8 (.max (x - 3) 0)).coarsest = cut1 [4, 4] := by decide
example : (bent1 8 (.min x 5)).coarsest = cut1 [6, 2] := by decide

/-- `X[i, max(a - 3, 0)]` for `i` in `0..3` and `a` in `0..8`, and `X[2 * i + max(a - 3, 0)]` over the same loops. -/
def beside : Bent 2 2 := ⟨![3, 8], point 0 0, partsOf ![![x, 0], ![0, .max (x - 3) 0]]⟩
def added : Bent 2 1 := ⟨![3, 8], point1 0, partsOf ![![(2 : ℤ) * x], ![.max (x - 3) 0]]⟩

-- The plain loop has one piece, so the pieces are the two of `a`. The second is `X[i, 1 + a]` over 3 by 4.
example : beside.coarsest = ![[3], [4, 4]] ∧ added.coarsest = ![[3], [4, 4]] := by decide
example : (piecesOf beside.coarsest).card = 2 := by
  rw [pieces_number _ _ _ _ (coarsest_cut beside)]
  decide
example : (beside.piece ![(0, 3), (4, 4)]).range = ![3, 4] ∧ (beside.piece ![(0, 3), (4, 4)]).corner = point 0 1 ∧
    (beside.piece ![(0, 3), (4, 4)]).column = ![point 1 0, point 0 1] := by decide

-- Where two coordinates bend, the pieces are the pairs: `X[min(i, 2), max(a - 3, 0)]` has four.
example : (piecesOf (Bent.coarsest ⟨![6, 8], point 0 0, partsOf ![![.min x 2, 0], ![0, .max (x - 3) 0]]⟩)).card = 4 := by
  rw [pieces_number _ _ _ _ (coarsest_cut _)]
  decide

/-- The points `0, 5, 1, 7`, and 0 after them. -/
def zigzag (t : ℕ) : Point 1 := point1 ([0, 5, 1, 7].getD t 0)

-- Two numbers are always a line, so the cut is `0, 5` and `1, 7`. The first three have two cuts into two lines, and the
-- one that takes the longest piece from the left is `0, 5` and `1`.
example : coarsest zigzag 4 = [2, 2] ∧ coarsest zigzag 3 = [2, 1] ∧ InLines zigzag 3 [1, 2] := by decide

/-- `a < 4 ? a : a - 4` over `0..8`: the cells `0..4` twice. -/
def twice : Bent 1 1 := bent1 8 (.choose (.le x 3) x (x - 4))

-- Neither piece repeats, and the two read a common cell: `u = v` solves the one equation. So the whole repeats.
example : ¬ WorkRepeats (tripsOf (twice.piece (at1 0 4)).range) (entries (twice.piece (at1 0 4)).cell) ∧
    ¬ WorkRepeats (tripsOf (twice.piece (at1 4 4)).range) (entries (twice.piece (at1 4 4)).cell) := by decide
example : WorkRepeats (tripsOf twice.range) (entries twice.cell) := by
  refine (bent_repeats _ _ twice (cut1 [4, 4]) (by decide)).2
    (.inr ⟨at1 0 4, by decide, at1 4 4, by decide, by decide, ?_⟩)
  exact (pieces_meet_alone _ _ _ _ 0 (by decide) (by decide) fun _ => .inl fun i hi => absurd (Subsingleton.elim i 0) hi).2
    (by decide)

/-- `X[10 * k + (a < 4 ? a : a + 6)]` for `k` in `0..2` and `a` in `0..8`. -/
def carried : Bent 2 1 := ⟨![2, 8], point1 0, partsOf ![![(10 : ℤ) * x], ![.choose (.le x 3) x (x + 6)]]⟩

-- The other loop counts where it moves the same entry. With `k` the same the two pieces read no common cell, `u` being
-- below 4 and `10 + v` not. One step of `k` moves the first onto the second.
example : (¬ ∃ u < (4 : ℕ), ∃ v < (4 : ℕ), (carried.piece ![(0, 2), (0, 4)]).corner + (u : ℤ) • point1 1 =
      (carried.piece ![(0, 2), (4, 4)]).corner + (v : ℤ) • point1 1) ∧
    ¬ Disjoint (carried.piece ![(0, 2), (0, 4)]).cells (carried.piece ![(0, 2), (4, 4)]).cells :=
  ⟨by decide, (pieces_meet _ _ _ _ 1 (by decide)).2
    ⟨0, by decide, 0, by decide, ![1, 0], by decide, by decide, by decide⟩⟩

/-! A clamp in a load, and the loop of its writer. -/

/-- The writer stores `S[i]` over `0..8`. -/
def stores : Place 1 1 := ⟨![8], point1 0, ![point1 1]⟩
/-- The reader loads `S[max(t - 3, 2)]` over `0..8`. -/
def clampedLoad : Bent 1 1 := bent1 8 (.max (x - 3) 2)
/-- The same load read as the sum inside the clamp: `S[t - 3]`. -/
def innerSum : Place 1 1 := ⟨![8], point1 (-3), ![point1 1]⟩

/-- **Read as the sum inside it, the clamp looks safe:** the writer is three trips back, and sharing the loop is legal. -/
theorem inner_sum_legal : stores.Solves innerSum ![![1]] ![-3] ∧ LegalToShare (Place.dependences stores innerSum) 1 :=
  ⟨by decide, share_back _ _ _ stores innerSum ![![1]] ![-3] (by decide) (by decide) 1 le_rfl le_rfl
    (Fin.forall_fin_one.2 ⟨3, by decide, by decide⟩)⟩

/-- **It is not.** Cut where the clamp turns, the first five trips all load `S[2]`, which the writer stores at trip 2. So
trip 0 loads what is stored two trips ahead, and sharing the loop is not legal. -/
theorem clamp_not_legal : clampedLoad.Cut (cut1 [5, 3]) ∧ stores.Solves (clampedLoad.piece (at1 0 5)) ![![0]] ![2] ∧
    ¬ LegalToShare (Bent.dependences stores clampedLoad) 1 :=
  ⟨by decide, by decide, bent_share_ahead 0 0 1 stores clampedLoad (cut1 [5, 3]) (by decide) (by decide) (at1 0 5)
    (by decide) ![![0]] ![2] (by decide) ![0] (by decide) (by decide) (by decide)⟩

-- At `t = 5` both sides of the clamp are 2, so the longest first piece is `0..6`. Any cut into lines will do.
example : clampedLoad.coarsest = cut1 [6, 2] := by decide

/-- The reader loads `S[min(t, 5)]` over `0..8`. -/
def lastLoad : Bent 1 1 := bent1 8 (.min x 5)

-- It is tied to the writer piece by piece: at the same trip on `0..6`, and at trip 5 on `6..8`. So every cell it loads is
-- stored, and since the writer is never ahead, sharing the loop is legal.
example : stores.Tied (lastLoad.piece (at1 0 6)) ![![1]] ![0] ∧ stores.Tied (lastLoad.piece (at1 6 2)) ![![0]] ![5] := by
  decide
theorem last_pieces {p} (hp : p ∈ piecesOf (cut1 [6, 2])) : p = at1 0 6 ∨ p = at1 6 2 := by
  have : p 0 = (0, 6) ∨ p 0 = (6, 2) := by simpa [cut1, piecesFrom] using mem_pieces.1 hp 0
  exact this.imp (fun h => funext (Fin.forall_fin_one.2 h)) fun h => funext (Fin.forall_fin_one.2 h)
example : ∀ y ∈ lastLoad.trips, lastLoad.cell y ∈ stores.cells := by
  refine (bent_tie _ _ _ stores lastLoad (cut1 [6, 2]) (by decide) (by decide)).2 fun p hp => ?_
  obtain rfl | rfl := last_pieces hp
  exacts [⟨![![1]], ![0], by decide⟩, ⟨![![0]], ![5], by decide⟩]

-- On the second piece the tie is written in the reader's own coordinate. For the piece `5..8` of `max(t - 3, 2)` it is
-- `t - 3`, and counted from the start of the piece it is `u + 2`.
example : stores.Tied (clampedLoad.piece (at1 5 3)) ![![1]] ![2] ∧ ownStart ![![1]] ![2] (at1 5 3) = ![-3] := by decide

/-! How many pieces an expression has. -/

-- Two comparisons side by side give three pieces. One inside a side of another can give more: `max(min(x, 20 - x), 5)`
-- has two comparisons and four pieces.
example : (coarsest (partsOf (fun (_ : Fin 1) (_ : Fin 1) => .min x 3 + .max (x - 9) 0) 0) 20).length = 3 := by decide
example : (Formula.max (.min x (20 - x)) 5).comparisons = 2 ∧ (Formula.max (.min x (20 - x)) 5).plain = false ∧
    coarsest (partsOf (fun (_ : Fin 1) (_ : Fin 1) => .max (.min x (20 - x)) 5) 0) 20 = [6, 5, 5, 4] := by decide

end NormalForm.Examples
