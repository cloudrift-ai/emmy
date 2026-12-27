import NormalForm.Split
import NormalForm.Examples.OneVariable

/-!
# Integer expressions of several loop variables

`i` and `j` are two loop variables, and no loop has a size until the last part. An equality, and whether an expression
splits, are decided on a grid in Lean's own kernel. For that an expression is declared to mix no variables in a
comparison.
-/

namespace NormalForm.Examples

namespace Several

def i : MultiFormula 2 := .var 0
def j : MultiFormula 2 := .var 1
instance (c : ℕ) : OfNat (MultiFormula 2) c := ⟨.lit c⟩
instance : Add (MultiFormula 2) := ⟨.add⟩
instance : Sub (MultiFormula 2) := ⟨.sub⟩
instance : HMul ℤ (MultiFormula 2) (MultiFormula 2) := ⟨.mul⟩
instance : HDiv (MultiFormula 2) ℕ+ (MultiFormula 2) := ⟨.div⟩
instance : HMod (MultiFormula 2) ℕ+ (MultiFormula 2) := ⟨.mod⟩

/-- `8 * i + j`: the number 0, and the parts `8 * i` and `j`. -/
def address : MultiFormula 2 := (8 : ℤ) * i + j
instance : Fact (address.mixes = false) := ⟨by decide⟩

example : Splits address.eval := by decide
#guard address.splitForm = ⟨0, ![⟨0, 1, [0, 8]⟩, ⟨0, 1, [0, 1]⟩]⟩

/-- `i / 2 + j` -/
def halfAndNext : MultiFormula 2 := i / (2 : ℕ+) + j
instance : Fact (halfAndNext.mixes = false) := ⟨by decide⟩

example : Splits halfAndNext.eval := by decide
#guard halfAndNext.splitForm = ⟨0, ![⟨0, 2, [0, 0, 1, 1]⟩, ⟨0, 1, [0, 1]⟩]⟩

/-- `(i + 4 * j) / 4` is no sum as it is written, and it is `i / 4 + j`. -/
def carried : MultiFormula 2 := (i + (4 : ℤ) * j) / (4 : ℕ+)
def written : MultiFormula 2 := i / (4 : ℕ+) + j
instance : Fact (carried.mixes = false) := ⟨by decide⟩
instance : Fact (written.mixes = false) := ⟨by decide⟩

example : carried.Same written ∧ Splits carried.eval := by decide
#guard carried.splitForm = written.splitForm
-- Both split, so 8 values on each axis are enough. The grid has 64 points.
#guard carried.enough written = ![8, 8]

/-- `(i + j) / 2` does not split: it is 1 at `(1, 1)`, and 0 at the origin and one step along each axis. -/
def middle : MultiFormula 2 := (i + j) / (2 : ℕ+)
def middleTurned : MultiFormula 2 := (j + i) / (2 : ℕ+)
def twoHalves : MultiFormula 2 := i / (2 : ℕ+) + j / (2 : ℕ+)
instance : Fact (middle.mixes = false) := ⟨by decide⟩
instance : Fact (middleTurned.mixes = false) := ⟨by decide⟩
instance : Fact (twoHalves.mixes = false) := ⟨by decide⟩

example : ¬ Splits middle.eval := by decide
example : middle.Same middleTurned ∧ ¬ middle.Same twoHalves := by decide
-- Yet the two agree on both axes. Where one side does not split, the axes are not enough.
example (t : ℕ) : middle.eval (Pi.single 0 t) = twoHalves.eval (Pi.single 0 t) ∧
    middle.eval (Pi.single 1 t) = twoHalves.eval (Pi.single 1 t) :=
  ⟨show ((t : ℤ) + 0) / 2 = t / 2 + 0 / 2 by simp, show (0 + (t : ℤ)) / 2 = 0 / 2 + t / 2 by simp⟩

/-- `(2 * i + j) / 3` -/
def thirds : MultiFormula 2 := ((2 : ℤ) * i + j) / (3 : ℕ+)
instance : Fact (thirds.mixes = false) := ⟨by decide⟩

example : ¬ Splits thirds.eval := by decide

/-- `(i % 2 == 0 ? i : 0) + j`: the test reads one variable. -/
def evenRows : MultiFormula 2 :=
  .choose (.and (.le (i % (2 : ℕ+)) 0) (.le 0 (i % (2 : ℕ+)))) i 0 + j
instance : Fact (evenRows.mixes = false) := ⟨by decide⟩

example : Splits evenRows.eval := by decide
#guard evenRows.splitForm = ⟨0, ![evenOnly.form, ⟨0, 1, [0, 1]⟩]⟩

-- A comparison that mixes variables: `min(i, j)`, and `j <= i ? i : j`.
#guard (i.min j).mixes ∧ (MultiFormula.choose (.le j i) i j).mixes

-- What is mixed is read off the expression as written. `min(i + j, i + 5)` is mixed, and `i + min(j, 5)` is not.
#guard ((i + j).min (i + 5)).mixes ∧ (i + j.min 5).mixes = false
example : ((i + j).min (i + 5)).Same (i + j.min 5) := fun x =>
  show min ((x 0 : ℤ) + x 1) (x 0 + 5) = x 0 + min (x 1 : ℤ) 5 by omega

/-- `max(min(i, j) - 5, 0)` mixes variables, and there the grid says nothing: the expression is 0 on all of its grid, and
1 at `(6, 6)`. -/
def late : MultiFormula 2 := ((i.min j) - 5).max 0

example : late.mixes = true ∧ (∀ x, (∀ k, x k < late.grid k) → late.eval x = 0) ∧ late.eval ![6, 6] = 1 := by decide

-- On a box. `(2 * i + j) / 4` does not split, and it does for `j` in `0..2`: there `j` never carries, and it is `i / 2`.
def noCarry : MultiFormula 2 := ((2 : ℤ) * i + j) / (4 : ℕ+)
instance : Fact (noCarry.mixes = false) := ⟨by decide⟩

example : ¬ Splits noCarry.eval ∧ SplitsOn noCarry.eval ![8, 2] ∧ ¬ SplitsOn noCarry.eval ![8, 3] := by decide
#guard splitFormOn noCarry.eval ![8, 2] = ⟨0, ![⟨0, 2, [0, 0, 1, 1]⟩, .constant 0]⟩

-- `(i + j) / 2` does not split for `j` in `0..2`. For `j` in `0..1` it is a function of `i` alone.
example : ¬ SplitsOn middle.eval ![2, 2] ∧ SplitsOn middle.eval ![8, 1] := by decide

-- A box is finite, so there a comparison may mix variables. `min(i, j + 7)` is `i` for `i` in `0..8`.
example : (i.min (j + 7)).mixes = true ∧ SplitsOn (i.min (j + 7)).eval ![8, 4] ∧ ¬ SplitsOn (i.min j).eval ![2, 2] := by
  decide
#guard splitFormOn (i.min (j + 7)).eval ![8, 4] = splitFormOn i.eval ![8, 4]

-- On a large box the grid is still enough: 16 points for a million.
example : ∀ x, (∀ k, x k < ![1000, 1000] k) → middle.eval x = middleTurned.eval x :=
  ((same_by_grid 2 middle middleTurned (by decide) (by decide)).2 _).2 (by decide)

end Several

end NormalForm.Examples
