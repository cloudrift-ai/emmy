import NormalForm.Levels
import NormalForm.Examples.Stairs

/-!
# Guards, and ranges that read several loops
-/

namespace NormalForm.Examples

/-- `j in 0..n` under `i in 0..n`. -/
def wide (n : ℤ) : Stairs := ⟨0, n, ⟨0, 0⟩, ⟨0, n⟩⟩

-- With the guard `j <= i` the square is two parts, cut before the last row. They are the triangle `j in 0..i + 1`.
example : (wide 4).under ⟨-1, 1, 0⟩ = [⟨3, 4, ⟨0, 0⟩, ⟨0, 4⟩⟩, ⟨0, 3, ⟨0, 0⟩, ⟨1, 1⟩⟩] := by
  decide +kernel
example : together (((wide 4).under ⟨-1, 1, 0⟩).map Stairs.trips) = (lower 4).trips := by decide
example : Stairs.Fill ((wide 4).under ⟨-1, 1, 0⟩) ∧ Stairs.around ((wide 4).under ⟨-1, 1, 0⟩) = lower 4 := by
  decide +kernel

/-- The band `i - 2 <= j <= i + 2` in a square of 8, from two guards. -/
def band : List Stairs := (wide 8).underAll [⟨1, -1, 2⟩, ⟨-1, 1, 2⟩]

-- It is four parts of 12, 0, 12 and 10 trips: only the second guard bounds the rows 0 to 2, only the first the rows 5
-- to 7, and both the rows 3 and 4. No row is bounded by neither.
example : band.map Stairs.count = [0, 12, 12, 10] ∧
    band.map (fun S => (S.start, S.stop)) = [(⟨0, 0⟩, ⟨0, 8⟩), (⟨0, 0⟩, ⟨1, 3⟩), (⟨1, -2⟩, ⟨0, 8⟩),
      (⟨1, -2⟩, ⟨1, 3⟩)] := by
  decide +kernel
example (x : Fin 2 → ℤ) : x ∈ together (band.map Stairs.trips) ↔
    (wide 8).Has x ∧ ∀ g ∈ [Guard.mk 1 (-1) 2, ⟨-1, 1, 2⟩], g.Holds x :=
  (guards_parts (wide 8) _ (by decide)).2 x

-- With the two corners that the guards leave out it is the square again.
example : FillCover ((band ++ (wide 8).under ⟨-1, 1, -3⟩ ++ (wide 8).under ⟨1, -1, -3⟩).map Stairs.trips) :=
  (stairs_box _).2 (by decide +kernel)

/-- `j in 0..i + k + 1` under a box of 3 by 4, and `j in i + k + 1..7` beside it. -/
def ramp : Loops 3 := .inside (.box ![0, 0] ![3, 4]) ⟨![0, 0], 0⟩ ⟨![1, 1], 1⟩
def overRamp : Loops 3 := .inside (.box ![0, 0] ![3, 4]) ⟨![1, 1], 1⟩ ⟨![0, 0], 7⟩

-- The first has 42 trips: 12, and 12 for `i`, and 18 for `k`. Its longest range is at `i = 2` and `k = 3`.
example : ramp.Full ∧ ramp.count = 42 ∧ ramp.trips.card = 42 ∧ 1 * (3 * 4) + (1 * 3 * 4 + 1 * 6 * 3) = 42 ∧
    ramp.far ⟨![0, 0, 1], 0⟩ = ![2, 3, 5] := by decide +kernel

/-- The start and the stop of each loop, the outermost first, as multiples and a number. -/
def spell : {n : ℕ} → Loops n → List (List ℤ × ℤ × List ℤ × ℤ)
  | _, .none => []
  | _, .inside L s t => spell L ++ [(List.ofFn s.times, s.plus, List.ofFn t.times, t.plus)]

-- They do not meet, and are together the box of 3 by 4 by 7.
example : ¬ ramp.Meets overRamp ∧ Loops.Fill [ramp, overRamp] := by decide +kernel
#guard spell (Loops.around [ramp, overRamp]) = spell (.box ![0, 0, 0] ![3, 4, 7])
example : ∃ W : Loops 3, W.Full ∧ W.trips = together ([ramp, overRamp].map Loops.trips) :=
  (loops_fill 3 [ramp, overRamp] (by decide +kernel)
    (List.pairwise_pair.2 (loops_apart 2 ramp overRamp (by decide +kernel)))).1
    (by decide +kernel)

/-- `j in i + k..4` under a box of 4 by 2, which has no trip at `i = 3` and `k = 1`. -/
def sloped : Loops 3 := .inside (.box ![0, 0] ![4, 2]) ⟨![1, 1], 0⟩ ⟨![0, 0], 4⟩
/-- The same, cut into two full parts. -/
def slopedParts : List (Loops 3) := [.inside (.box ![0, 0] ![3, 2]) ⟨![1, 1], 0⟩ ⟨![0, 0], 4⟩,
  .inside (.box ![3, 0] ![4, 1]) ⟨![1, 1], 0⟩ ⟨![0, 0], 4⟩]
-- So it is not full. Its start is still never past its stop, and the formula counts its 16 trips. The two parts are
-- together no full nest: the loop `k` would have to stop at 2 for `i` below 3, and at 1 there.
example : ¬ sloped.Full ∧ sloped.count = 16 ∧ sloped.trips.card = 16 := by decide +kernel
example : sloped.NeverCross :=
  ⟨Loops.Full.never (by decide +kernel),
    (loops_long 2 (.box ![0, 0] ![4, 2]) _ _ 0 (by decide +kernel)).2 (by decide +kernel)⟩
example : sloped.trips = together (slopedParts.map Loops.trips) := by decide +kernel
example : ¬ ∃ W : Loops 3, W.Full ∧ W.trips = sloped.trips := by
  rw [show sloped.trips = together (slopedParts.map Loops.trips) by decide +kernel,
    ← loops_fill 3 slopedParts (by decide +kernel) (by decide +kernel)]
  decide +kernel

/-- `for i in a..b: for k in 0..i + 1: for j in 0..k + 1`. -/
def pyramid (a b : ℤ) : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], a⟩ ⟨![], b⟩) ⟨![0], 0⟩ ⟨![1], 1⟩)
    ⟨![0, 0], 0⟩ ⟨![0, 1], 1⟩

-- It has `n * (n + 1) * (n + 2) / 6` trips from 0 to `n`, by the formula. The sizes cost nothing.
example : (pyramid 0 6).count = 56 ∧ (pyramid 0 6).trips.card = 56 := by decide +kernel
example : (pyramid 0 1000000).Full ∧ (pyramid 0 1000000).count = 1000000 * 1000001 * 1000002 / 6 := by decide +kernel

/-- In two parts along the outermost loop. -/
def pyramidParts : List (Loops 3) := [pyramid 0 2, pyramid 2 5]

-- They are found as one, with the ranges `0..5`, `0..i + 1` and `0..k + 1`.
example : Loops.Fill pyramidParts ∧ ¬ (pyramid 0 2).Meets (pyramid 2 5) := by decide +kernel
#guard spell (Loops.around pyramidParts) = [([], 0, [], 5), ([0], 0, [1], 1), ([0, 0], 0, [0, 1], 1)]
example : (Loops.around pyramidParts).trips = together (pyramidParts.map Loops.trips) :=
  (loops_around 3 pyramidParts (pyramid 0 5) (by decide +kernel) (by decide +kernel) (by decide +kernel)).2

/-! In two parts along the innermost loop, `j in 0..1` and `j in 1..k + 1`. The second has no trip at `k = 0`, so it is
written from `k = 1` and `i = 1`. -/

def pyramidCore : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 1⟩ ⟨![], 5⟩) ⟨![0], 1⟩ ⟨![1], 1⟩)
    ⟨![0, 0], 1⟩ ⟨![0, 1], 1⟩
def pyramidFace : Loops 3 :=
  .inside (.inside (.inside .none ⟨![], 0⟩ ⟨![], 5⟩) ⟨![0], 0⟩ ⟨![1], 1⟩)
    ⟨![0, 0], 0⟩ ⟨![0, 0], 1⟩
example : pyramidCore.Full ∧ pyramidFace.Full ∧ ¬ pyramidCore.Meets pyramidFace ∧
    Loops.Fill [pyramidCore, pyramidFace] := by decide +kernel
#guard spell (Loops.around [pyramidCore, pyramidFace]) = spell (pyramid 0 5)

-- Refused: a missing step of the outermost loop, and a shared one.
example : ¬ Loops.Fill [pyramid 0 2, pyramid 3 5] ∧ ¬ (pyramid 0 2).Meets (pyramid 3 5) := by decide +kernel
example : ¬ Loops.Fill [pyramid 0 3, pyramid 2 5] ∧ (pyramid 0 3).Meets (pyramid 2 5) := by decide +kernel
example : ¬ ∃ W : Loops 3, W.Full ∧ W.trips = together ([pyramid 0 2, pyramid 3 5].map Loops.trips) := by
  rw [← loops_fill 3 [pyramid 0 2, pyramid 3 5] (by decide +kernel)
    (List.pairwise_pair.2 (loops_apart 2 (pyramid 0 2) (pyramid 3 5) (by decide +kernel)))]
  decide +kernel

end NormalForm.Examples
