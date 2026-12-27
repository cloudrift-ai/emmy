import NormalForm.Core.NestedDigits

/-!
# Kernels whose indices and ranges are clamps

A clamp is kept in the index or in the end of a range, and no loop is cut for it. This is read after sums and after digits,
so a kernel that has a form without a clamp keeps it.
-/

namespace NormalForm.Core

/-- One coordinate ahead of the others. -/
def front (i : ℕ) : Way where
  ahead _ k := [k.getD i 0]

/-- The steps along the sides of a box, where the tuples are one. -/
def ofBox : Way where
  ahead all k := if boxes all then boxed all k else []

/-- The digits by `D` of the coordinates `i` with `chosen D n`, where `n` is how far coordinate `i` runs. -/
def blocks (chosen : ℕ → ℕ → Bool) (D : ℕ) : Way where
  ahead all k := digitsBy D (fun i => chosen D (1 + ((all.map fun k : List ℤ => k.getD i 0).foldr max 0).toNat)) all k

/-- The forms with sums: without digits, and then with those of whole blocks. -/
def withSums (T : List (Cell × Tree)) : List (List Stored) :=
  let whole (D n : ℕ) : Bool := D < n ∧ D ∣ n
  let runs := (T.flatMap fun e => e.1.place ++ e.2.key).dedup.map fun c => 1 + c.toNat
  let sizes := (List.range' 2 (runs.foldr max 0)).filter fun D => runs.any (whole D)
  [(parts T).map (readStored [plain, ofBox]), (parts T).map (readStored ([plain, ofBox] ++ sizes.map (blocks whole)))]

/-- The ways to read a clamp, the fewest sums first: two sums, digits whose last block is short, and three sums. The range
of a short last block is a clamp, and an index in digits is not, or the blocks would cut a loop where a clamp turns. -/
def clampWays (T : List (Cell × Tree)) : List (List Way) :=
  let most := ((T.flatMap fun e => e.1.place ++ e.2.key).map Int.natAbs).foldr max 0
  let ways := [plain, ofBox] ++ (List.range ((T.map (·.2.key.length)).foldr max 0)).map front
  let digits := (List.range' 2 most).map (blocks fun D n => D < n)
  let clamps (most : ℕ) := ways ++ ways.map ({ · with range := most, index := most })
  [clamps 2, [plain, ofBox] ++ digits.map ({ · with range := 2 }), clamps 3]

/-- **The nested form, with digits or clamps.** Clamps are tried where there is no form with sums. -/
def inClamps : Reader said := .first said fun T =>
  let sums := withSums T
  sums ++ if sums.any (said · = T) then [] else
    [firstRight (clampWays T) (fun ways => (parts T).map (readStored ways)) (said · = T) []]

/-- A form with sums as indices and ranges stays. -/
theorem inClamps_keeps {T : List (Cell × Tree)} {D : List Stored} (h : (Reader.first said withSums).read T = some D) :
    inClamps.read T = some D := Reader.first_grows _ h

namespace Examples

open NormalForm.Examples Stmt

def clamped (K : Kernel) : Option (List String) :=
  (inClamps.read (NormalForm.table K)).map (·.map (textStored ["A", "B", "O"]))

/-- `O[i] = A[index]`. -/
def at_ (size : ℕ) (index : Index) := kernel [8] [] [size] [.loop 0 size none [load 0 0 [index], write 2 [a 0] (v 0)]]
#guard clamped (at_ 8 (.min (a 0) 3)) = some ["for i in 0..8: O[i] = A[min(i, 3)]"]
#guard clamped (at_ 6 (.max (a 0 - 1) 0)) = some ["for i in 0..6: O[i] = A[max(0, -1+i)]"]
-- a clamp that never bends, and one that bends at the last trip
#guard clamped (at_ 8 (.min (a 0) 100)) = some ["for i in 0..8: O[i] = A[i]"]
#guard clamped (at_ 4 (.min ((2 : ℤ) * a 0) 5)) = some ["for i in 0..4: O[i] = A[min(2i, 5)]"]
-- both sides, in either nesting
#guard clamped (at_ 8 (.min 5 (.max (a 0) 2))) = some ["for i in 0..8: O[i] = A[max(2, min(i, 5))]"]
#guard clamped (at_ 8 (.max 2 (.min (a 0) 5))) = clamped (at_ 8 (.min 5 (.max (a 0) 2)))

/-- `O[t] = t < 3 ? A[t] : A[2]`, a test and not a `min`. -/
def tested := kernel [8] [] [4]
  [.loop 0 4 none [load 0 0 [a 0], load 1 0 [2], choose 2 (a 0) 2 (v 0) (v 1), write 2 [a 0] (v 2)]]
#guard clamped tested = some ["for i in 0..4: O[i] = A[min(i, 2)]"]
#guard clamped tested = clamped (at_ 4 (.min (a 0) 2))

/-- `A[min(i, 3)]` cut where it turns. It is the same computation: a scheduler may cut, and the form does not. -/
def cut := kernel [8] [] [8] [.loop 0 3 none [load 0 0 [a 0], write 2 [a 0] (v 0)],
  .loop 1 5 none [load 1 0 [3], write 2 [a 1 + 3] (v 1)]]
#guard (NormalForm.table cut).Perm (NormalForm.table (at_ 8 (.min (a 0) 3)))

/-- `O[0] = sum over i in 0..8 of A[min(i, 3)]`, or of the product with `B[i]`. -/
def summed (weights : Bool) := kernel [4] [8] [1] [.loop 0 8 none [load 0 0 [.min (a 0) 3], load 1 1 [a 0],
  accum 2 .add (if weights then v 0 * v 1 else v 0) [0]], write 2 [0] (v 2)]
-- loads that repeat are one load and a multiple, so no clamp is left; with weights the operands differ, and it stays
#guard clamped (summed false) = some ["for i in 0..1: O[i] = sum j in 0..3: A[j] + 5*A[3]"]
#guard clamped (summed true) = some ["for i in 0..1: O[i] = sum j in 0..8: A[min(j, 3)]*B[j]"]

/-- `O[i] = sum over k in 0..3 of A[max(0, min(i + k - 1, 3))]`, or of the product with `B[k]`. -/
def window (weights : Bool) := kernel [4] [3] [4] [.loop 0 4 none [.loop 1 3 none [
  load 0 0 [.max 0 (.min (a 0 + a 1 - 1) 3)], load 1 1 [a 1],
  accum 2 .add (if weights then v 0 * v 1 else v 0) [1]], write 2 [a 0] (v 2)]]
#guard clamped (window true) = some ["for i in 0..4: O[i] = sum j in 0..3: A[max(0, min(-1+i+j, 3))]*B[j]"]
-- without weights the two cells at the ends hold a multiple, which is another computation, so they are a nest of their own
#guard clamped (window false) = some
  ["for i in 1..3: O[i] = sum j in 0..3: A[-1+i+j]", "for i in 0..2: for j in 3i..1+3i: O[j] = A[1+i] + 2*A[3i]"]

/-- `O[i] = sum over the j of max(0, i - 2)..i + 1 of A[j]`, as a loop from 0. -/
def band := kernel [6] [] [6] [.loop 0 6 none [.loop 1 6 (some (a 0 + 1 - .max 0 (a 0 - 2))) [
  load 0 0 [a 1 + .max 0 (a 0 - 2)], accum 2 .add (v 0) [1]], write 2 [a 0] (v 2)]]
#guard clamped band = some ["for i in 0..6: O[i] = sum j in 0..min(1+i, 3): A[max(j, -2+i+j)]"]

/-- `O[i] = sum over the j below max(2, i) of A[j]`. -/
def longest := kernel [6] [] [6] [.loop 0 6 none [.loop 1 6 (some (.max 2 (a 0))) [load 0 0 [a 1], accum 2 .add (v 0) [1]],
  write 2 [a 0] (v 2)]]
#guard clamped longest = some ["for i in 0..6: O[i] = sum j in 0..max(2, i): A[j]"]

-- The forms with digits stay, and a short last block is a clamp in a range, for any number of blocks.
#guard clamped (split 8 4) = digitForm (split 8 4) ∧ clamped (split 6 4) = digitForm (split 6 4)
#guard clamped (split 9 4) = some ["for i in 0..3: for j in 0..min(4, 7+-3i): for k in 4i+j..1+4i+j: O[k] = A[i, j]"]

-- **One size cannot tell these apart:** over 6 trips `max(2, min(i, 3))` is `2 + i / 3`, and digits come first
#guard clamped (at_ 6 (.max 2 (.min (a 0) 3))) = clamped (at_ 6 (2 + .div (a 0) 3))
#guard clamped (at_ 7 (.max 2 (.min (a 0) 3))) = some ["for i in 0..7: O[i] = A[max(2, min(i, 3))]"]

/-! ### Refusals -/

-- a deeper nest
#guard clamped (at_ 8 (.min (.max (.min (a 0) 2) (a 0 - 2)) 4)) = none
-- **low above high** at the trips 0 and 1, where the high side wins: the other nesting is not written
#guard clamped (at_ 7 (.min 4 (.max (a 0) (6 - a 0)))) = none
#guard clamped (at_ 7 (.max (6 - a 0) (.min (a 0) 4))) = some ["for i in 0..7: O[i] = A[max(6+-1i, min(i, 4))]"]
-- a sum of two loads that change places: each is a clamp, and the operands of a sum have no order to tell them apart
#guard clamped crossing = none

end Examples
end NormalForm.Core
