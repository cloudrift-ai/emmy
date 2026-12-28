import NormalForm.Core.HashCorners
import NormalForm.Core.HashNestsExamples

/-!
# Cells at the corners

`stored` lists the cells of a nest, and `found` is what a program keeps of them from the ends of its loops.
-/

namespace NormalForm.Core.Corners
open Finset Hash

def stored {n m : ℕ} (N : Nest n) (at_ : Fin m → Sum n) : Finset (Fin m → ℤ) := N.trips.image fun x k => (at_ k).at x
def found {n m : ℕ} (N : Nest n) (at_ : Fin m → Sum n) : Finset (Fin m → ℤ) := around ((ends N).image fun x k => (at_ k).at x) (stored N at_)
/-- The first two and the last two trips of each loop as it is written. -/
def byTrips : {n : ℕ} → Nest n → Finset (Trip n)
  | 0, _ => {()}
  | _ + 1, (outer, s, t) => (byTrips outer).biUnion fun x => ((keep 2 true (t.at x - s.at x).toNat).map fun a : ℕ => (x, s.at x + a)).toFinset

/-! **The triangle** `T[i, j]` for `0 <= j <= i < 6`, by rows `for i: for j in 0..i + 1`, and by columns `for j: for i in j..6`. -/
def rows : Nest 2 := (((), (0 : ℤ), (6 : ℤ)), ((0 : ℤ), (0 : ℤ)), ((1 : ℤ), (1 : ℤ)))
def columns : Nest 2 := (((), (0 : ℤ), (6 : ℤ)), ((0 : ℤ), (1 : ℤ)), ((6 : ℤ), (0 : ℤ)))
def out : Fin 2 → Sum 2 := ![(((0 : ℤ), (1 : ℤ)), (0 : ℤ)), (((0 : ℤ), (0 : ℤ)), (1 : ℤ))]
def in_ : Fin 2 → Sum 2 := ![out 1, out 0]
#guard found rows out = found columns in_ ∧ #(found rows out) = 10
#guard let trips (N : Nest 2) at_ := (byTrips N).image fun x (k : Fin 2) => (at_ k : Sum 2).at x
  ![4, 3] ∈ trips rows out ∧ ![2, 1] ∉ trips rows out ∧ ![4, 3] ∉ trips columns in_ ∧ ![2, 1] ∈ trips columns in_
example : kept (stored rows out) = found rows out := congrArg (around · _) <| (nest_corners rows
  ⟨⟨trivial, by decide⟩, fun (_, i) hx => by have := (mem_inside.1 hx).2.1; simp only [Sum.at] at *; omega⟩ out).2
  fun (((c : ℤ), a), b) => ⟨1, one_pos, ![a, b], c, fun ((_, i), j) => by simp [Sum.at, out, dotProduct, Fin.sum_univ_two]; ring⟩

/-! **Two samples that fail.** In a cross of five cells each sum `±i ± j` is least at two cells, so signs give no corner. The two least and
the two greatest values of each coordinate give nothing for `|i| + |j| <= 3`, and miss a corner of `O[i + j, j]`. -/
def round (r : ℤ) : Finset (Fin 2 → ℤ) := ((Icc (-r) r ×ˢ Icc (-r) r).filter fun p => |p.1| + |p.2| ≤ r).image fun p => ![p.1, p.2]
def byBox (S : Finset (Fin 2 → ℤ)) := {p ∈ S | ∀ k, #{v ∈ S.image (· k) | v < p k} < 2 ∨ #{v ∈ S.image (· k) | p k < v} < 2}
def square (n : ℤ) : Nest 2 := (((), (0 : ℤ), n), ((0 : ℤ), (0 : ℤ)), (n, (0 : ℤ)))
def slanted : Fin 2 → Sum 2 := ![(((0 : ℤ), (1 : ℤ)), (1 : ℤ)), out 1]
#guard [![1, 1], ![1, -1], ![-1, 1], ![-1, -1]].all fun w : Fin 2 → ℤ => ∀ p ∈ round 1, ∃ q ∈ round 1, q ≠ p ∧ w ⬝ᵥ q ≤ w ⬝ᵥ p
#guard byBox (round 3) = ∅ ∧ ![7, 0] ∈ found (square 8) slanted ∧ ![7, 0] ∉ byBox (stored (square 8) slanted) ∧ #(found (square 8) slanted) = 16

/-! **What is seen and what is missed,** on the cells kept of one loop. -/
def line (s t : ℤ) : Nest 1 := ((), s, t)
def one (a : ℤ) : Fin 1 → Sum 1 := ![((0 : ℤ), a)]
def on (S : Finset (Fin 1 → ℤ)) (K : Kernel) : ℚ := ((((model).run K).getD []).map fun e =>
  if spot 1 e.1.place ∈ S then (mix 600 (e.1.place.map Int.cast ++ list e.2) : ℚ) else 0).sum
def copy (n : ℕ) (at_ : Index → Index) : Kernel := kernel [(0, [24])] [(1, [n])] do loop n fun i => do emit (.write 1 [i] (← load 0 [at_ i]))
def turn (k : ℕ) (i : Index) : Index := .max 0 (.min (.sub i (.lit k)) 3)
#guard on (found (line 0 12) (one 1)) (copy 12 id) ≠ on (found (line 0 12) (one 1)) (copy 12 (.mul 2))
#guard on (found (line 0 12) (one 1)) (copy 12 (turn 4)) = on (found (line 0 12) (one 1)) (copy 12 (turn 5)) ∧ fp (copy 12 (turn 4)) ≠ fp (copy 12 (turn 5))
/-- `O[16 * q + 4 * r + s] = X[q, r, s]`, or `X[r, q, s]`. The two agree on the cells kept of the flat index, and not at the corners of its digits. -/
def flat (swap : Bool) : Kernel := kernel [(0, [4, 4, 4])] [(1, [64])] do loop 4 fun q => do loop 4 fun r => do loop 4 fun s => do
  emit (.write 1 [.add (.add (.mul 16 q) (.mul 4 r)) s] (← load 0 (if swap then [r, q, s] else [q, r, s])))
#guard on (found (line 0 64) (one 1)) (flat false) = on (found (line 0 64) (one 1)) (flat true) ∧ on {![12]} (flat false) ≠ on {![12]} (flat true)

/-! **Parts are taken together:** the halves of a loop keep 8 cells apart, and 4 as one set. **A `min` in a range** has a corner where it turns, here
`(3, 3)` of `for i in 0..8: for j in 0..min(i + 1, 4)`. **A gap:** `O[2 * i]` keeps its two corners alone. **Operands** `A[2, k] * B[k, 5]`. -/
#guard found (line 0 4) (one 1) ∪ found (line 4 8) (one 1) = stored (line 0 8) (one 1) ∧ #(found (line 0 8) (one 1)) = 4
#guard ∀ p ∈ stored (square 8) out, p 1 < min (p 0 + 1) 4 → p ≠ ![3, 3] → ![1, -2] ⬝ᵥ ![3, 3] < ![1, -2] ⬝ᵥ p
#guard found (line 0 8) (one 2) = {![0], ![14]}
#guard found (line 0 8) ![((2 : ℤ), (0 : ℤ)), one 1 0, one 1 0, ((5 : ℤ), (0 : ℤ))] = ({0, 1, 6, 7} : Finset ℤ).image fun k => ![2, k, k, 5]

end NormalForm.Core.Corners
