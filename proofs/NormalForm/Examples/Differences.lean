import Mathlib.Data.Fin.VecNotation
import NormalForm.Tightest

/-!
# Comparisons of two loop coordinates and a number

Variable 0 is nought, 1 is `i` and 2 is `j`, by their places in the text. Each answer is computed in Lean's own kernel,
from the closure.
-/

namespace NormalForm.Examples

open DifferenceTest

/-- `x a <= x b + c` -/
def atMost {n : ℕ} (a b : Fin (n + 1)) (c : ℤ := 0) : DifferenceTest n := .le ⟨a, b, c⟩
/-- `x a < x b + c` -/
def below {n : ℕ} (a b : Fin (n + 1)) (c : ℤ := 0) : DifferenceTest n := .le ⟨a, b, c - 1⟩
/-- `x a == x b + c` -/
def equals {n : ℕ} (a b : Fin (n + 1)) (c : ℤ := 0) : DifferenceTest n := .and (atMost a b c) (atMost b a (-c))

/-- `for i in 0..8: for j in 0..i + 1` -/
def byRow : List (DifferenceLoop 2) := [⟨1, (0, 0), (0, 8)⟩, ⟨2, (0, 0), (1, 1)⟩]
/-- `for j in 0..8: for i in j..8` -/
def byColumn : List (DifferenceLoop 2) := [⟨2, (0, 0), (0, 8)⟩, ⟨1, (2, 0), (0, 8)⟩]

/-- The ranges of the two nests: `0 <= i`, `i <= 7`, `0 <= j`, `j <= i`, and `0 <= j`, `j <= 7`, `j <= i`, `i <= 7`. -/
def rowSystem : System 2 := byRow.flatMap DifferenceLoop.range
def columnSystem : System 2 := byColumn.flatMap DifferenceLoop.range

-- Both nests pass 36 points, in another order. The ranges are not the same constraints, and have one normal form.
#guard (pointsFrom 0 byRow).length = 36 ∧ (pointsFrom 0 byColumn).length = 36 ∧ pointsFrom 0 byRow ≠ pointsFrom 0 byColumn
example : rowSystem.Same columnSystem := by decide
example : ∀ x, x ∈ pointsFrom 0 byRow ↔ x ∈ pointsFrom 0 byColumn :=
  (nest_unique 2 byRow byColumn (by simp [Nested, byRow]) (by simp [Nested, byColumn]) (by decide) (by decide)).2 (by decide)

-- The bounds on `x a - x b`, row `a`. The last row says `j <= 7` and `j <= i`, and the first `-i <= 0` and `-j <= 0`.
#guard rowSystem.normal = some ![![0, 0, 0], ![7, 0, 7], ![7, 0, 0]]
-- As written the first nest has no bound of `j` by a number. Tightening through `i` finds it.
#guard rowSystem.written 2 0 = ⊤ ∧ columnSystem.written 2 0 = 7
example : rowSystem.Implies 2 0 7 ∧ ¬ rowSystem.Implies 2 0 6 := by decide

-- The causal mask `j <= i` holds at every point and `i < j` at none. `j == i` holds at some and not at others.
example : (atMost 2 1).Is true rowSystem ∧ (below 1 2).Is false rowSystem := by decide
example : ¬ (equals 2 1).Is true rowSystem ∧ ¬ (equals 2 1).Is false rowSystem := by decide
-- On the square `0..8` by `0..8` the mask holds at some points only.
def square : System 2 := [⟨0, 1, 0⟩, ⟨1, 0, 7⟩, ⟨0, 2, 0⟩, ⟨2, 0, 7⟩]
example : ¬ (atMost 2 1).Is true square ∧ ¬ (atMost 2 1).Is false square := by decide

-- A test with `not`, `and` and `or`: `not (i < 3 and j >= 3)` holds all over the triangle, and not all over the square.
example : (not (and (below 1 0 3) (atMost 0 2 (-3)))).Is true rowSystem ∧
    ¬ (not (and (below 1 0 3) (atMost 0 2 (-3)))).Is true square := by decide
example : (or (below 2 1) (equals 2 1)).Is true rowSystem := by decide

/-- `for t in 0..8: for k in t..t + 3` -/
def windowSystem : System 2 := List.flatMap DifferenceLoop.range [⟨1, (0, 0), (0, 8)⟩, ⟨2, (1, 0), (1, 3)⟩]

-- `k < t + 3` and `k <= 9` hold all over the window. `k <= 8` does not.
example : (below 2 1 3).Is true windowSystem ∧ (atMost 2 0 9).Is true windowSystem ∧ ¬ (atMost 2 0 8).Is true windowSystem := by decide

-- `i < j`, `j < k` and `k <= i + 1` go round a cycle with the sum -1, so no point has all three. With `k <= i + 2` the
-- three are one apart, and nothing bounds them by a number: `⊤`.
example : ¬ System.Solvable (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 1⟩] := by decide
#guard System.normal (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 1⟩] = none
-- Two systems with no solution have the same solutions, none, and need not have the same closure.
example : System.Same (n := 1) [⟨0, 0, -1⟩] [⟨1, 1, -1⟩] := by decide
#guard System.closure (n := 1) [⟨0, 0, -1⟩] ≠ System.closure (n := 1) [⟨1, 1, -1⟩]
example : System.Implies (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 2⟩] 2 1 1 := by decide
#guard System.closure (n := 3) [⟨1, 2, -1⟩, ⟨2, 3, -1⟩, ⟨3, 1, 2⟩] 1 0 = ⊤

-- Two systems for `i = j = k`, each with three constraints and no one to spare: they go round the other way. So the
-- fewest constraints for a set of points are not unique, and the closure is.
example : System.Same (n := 3) [⟨1, 2, 0⟩, ⟨2, 3, 0⟩, ⟨3, 1, 0⟩] [⟨2, 1, 0⟩, ⟨3, 2, 0⟩, ⟨1, 3, 0⟩] := by decide

end NormalForm.Examples
