import NormalForm.FullParts
import NormalForm.Examples.Deeper

/-!
# A nest with empty ranges, cut into full nests
-/

namespace NormalForm.Examples

/-- `for i in 0..4: for j in 0..i`, whose first row is empty. -/
def open4 : Loops 2 := .inside (.box ![0] ![4]) ⟨![0], 0⟩ ⟨![1], 0⟩
example : ¬ open4.Full ∧ open4.cut.length = 1 := by decide +kernel
#guard open4.cut.map spell = [[([], 1, [], 4), ([0], 0, [1], 0)]]

-- `j in i + k..4` under a box of 4 by 2 is two full parts: `k in 0..2` for `i in 0..3`, and `k in 0..4 - i` for `i = 3`.
#guard sloped.cut.map spell = [[([], 0, [], 3), ([0], 0, [0], 2), ([1, 1], 0, [0, 0], 4)],
  [([], 3, [], 4), ([0], 0, [-1], 4), ([1, 1], 0, [0, 0], 4)]]
example : sloped.CanCut ∧ (∀ W ∈ sloped.cut, W.Full) ∧ together (sloped.cut.map Loops.trips) = sloped.trips := by
  decide +kernel

/-- `for i in 0..4: for k in 0..i + 1: for j in i + k..5`, with no trip in the corner where `i` and `k` are greatest. -/
def cornered : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 0⟩ ⟨![], 4⟩) ⟨![0], 0⟩ ⟨![1], 1⟩) ⟨![1, 1], 0⟩ ⟨![0, 0], 5⟩
example : cornered.CanCut ∧ ¬ cornered.Full := by decide +kernel
#guard cornered.cut.map spell = [[([], 0, [], 3), ([0], 0, [1], 1), ([1, 1], 0, [0, 0], 5)],
  [([], 3, [], 4), ([0], 0, [-1], 5), ([1, 1], 0, [0, 0], 5)]]

/-- `j in k + 4..4` has no trip. The nest has no part. -/
def nothing : Loops 3 := .inside (.box ![0, 0] ![4, 2]) ⟨![0, 1], 4⟩ ⟨![0, 0], 4⟩
example : nothing.trips = ∅ := (loops_cut_none 3 nothing (by decide +kernel)).1 (List.length_eq_zero_iff.1 (by decide +kernel))

-- A box of 4 by 3 by 2 under the guard `i + k <= 3`, which is the sum `4 - i - k`. The third loop is inside and unread.
#guard ((Loops.box ![0, 0, 0] ![4, 3, 2]).keep ⟨![-1, -1, 0], 4⟩).map spell =
  [[([], 0, [], 2), ([0], 0, [0], 3), ([0, 0], 0, [0, 0], 2)],
    [([], 2, [], 4), ([0], 0, [-1], 4), ([0, 0], 0, [0, 0], 2)]]

/-! Parts that are not full and are together one full nest. -/

/-- `j in 0..i` and `j in i..3` under `i in 0..4`. The first is empty at `i = 0`, and the second at `i = 3`. -/
def openParts : List (Loops 2) := [open4, .inside (.box ![0] ![4]) ⟨![1], 0⟩ ⟨![0], 3⟩]
example : (∀ P ∈ openParts, ¬ P.Full) ∧ Loops.Joined openParts := by decide +kernel
#guard spell (Loops.join openParts) = spell (.box ![0, 0] ![4, 3])

/-- `j in 0..i + k` under a box of 4 by 2, which is empty at `i = 0` and `k = 0`. -/
def underSloped : Loops 3 := .inside (.box ![0, 0] ![4, 2]) ⟨![0, 0], 0⟩ ⟨![1, 1], 0⟩
example : ¬ underSloped.Full ∧ Loops.Joined [underSloped, sloped] := by decide +kernel
#guard spell (Loops.join [underSloped, sloped]) = spell (.box ![0, 0, 0] ![4, 2, 4])
example : ([underSloped, sloped].map Loops.trips).Pairwise Disjoint ∧
    ∃ W : Loops 3, W.Full ∧ W.trips = together ([underSloped, sloped].map Loops.trips) :=
  (loops_join 2 [underSloped, sloped] (by decide +kernel) (by decide +kernel)).1 (by decide +kernel)

-- Refused: `sloped` alone is a nest, but not a full one.
example : ¬ Loops.Joined [sloped] := by decide +kernel

-- That no two parts meet has to be asked. `0..2`, `0..1` and `3..4` have as many trips as `0..4`, share 0 and miss 2.
def shareAndMiss : List (Loops 1) := [.box ![0] ![2], .box ![0] ![1], .box ![3] ![4]]
example : Loops.Fill (shareAndMiss.flatMap Loops.cut) ∧ ¬ Loops.Joined shareAndMiss := by decide +kernel

/-! The full parts are not fixed by the trips, and the one nest is. Both have `j in i - k + 1..2` inside. One has `k in 1..3`
under `i in 1..4`, and the other `k in i - 2..3` under `i in 1..5`. -/
def oneWay : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 1⟩ ⟨![], 4⟩) ⟨![0], 1⟩ ⟨![0], 3⟩) ⟨![1, -1], 1⟩ ⟨![0, 0], 2⟩
def otherWay : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 1⟩ ⟨![], 5⟩) ⟨![1], -2⟩ ⟨![0], 3⟩) ⟨![1, -1], 1⟩ ⟨![0, 0], 2⟩
example : oneWay.trips = otherWay.trips ∧ oneWay.cut.length = 2 ∧ otherWay.cut.length = 1 := by decide +kernel
#guard spell (Loops.join [oneWay]) = [([], 1, [], 3), ([1], 0, [0], 3), ([1, -1], 1, [0, 0], 2)]
#guard spell (Loops.join [otherWay]) = spell (Loops.join [oneWay])

/-! What it cannot cut. -/

-- `j in 0..i - 2 * k`: whether the range has a trip is no end of `k` that is a whole-number sum.
example : ¬ (Loops.inside (.box ![0, 0] ![6, 3]) ⟨![0, 0], 0⟩ ⟨![1, -2], 0⟩).CanCut := by decide +kernel

-- With four loops the multiple 2 can come up where none is written: `l in k..5` and `j in 0..l + k - 2`.
example : ¬ (Loops.inside (.inside (.box ![0, 0] ![3, 3]) ⟨![0, 1], 0⟩ ⟨![0, 0], 5⟩)
    ⟨![0, 0, 0], 0⟩ ⟨![0, 1, 1], -2⟩).CanCut := by decide +kernel

end NormalForm.Examples
