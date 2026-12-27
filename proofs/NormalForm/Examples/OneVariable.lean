import NormalForm.OnRange

/-!
# Integer expressions of one loop variable

`x` is the loop variable, and no example gives the loop a size. Each is
decided by the first values of the two sides, in Lean's own kernel.
-/

namespace NormalForm.Examples

def x : Formula := .var
instance (n : ℕ) : OfNat Formula n := ⟨.lit n⟩
instance : Add Formula := ⟨.add⟩
instance : Sub Formula := ⟨.sub⟩
instance : HMul ℤ Formula Formula := ⟨.mul⟩
instance : HDiv Formula ℕ+ Formula := ⟨.div⟩
instance : HMod Formula ℕ+ Formula := ⟨.mod⟩

/-- `a == b` -/
def is (a b : Formula) : Test := .and (.le a b) (.le b a)

/-- `x / 2` is less than half by `x % 2`, and the choice in it does nothing: `2 * ((1 <= x ? x : 0) / 2) + x % 2` -/
def halves : Formula := (2 : ℤ) * (Formula.choose (.le 1 x) x 0 / (2 : ℕ+)) + x % (2 : ℕ+)

example : halves.Same x := by decide

-- `1 == x % 2 || 1 != x` holds at every trip. `x + 1 <= x` holds at none, and `x == 3` at some.
example : (Test.or (is 1 (x % (2 : ℕ+))) (.not (is 1 x))).Always := by decide
example : (Test.not (.le (x + 1) x)).Always ∧ ¬ (Test.not (is x 3)).Always ∧ ¬ (is x 3).Always := by decide

example : (x / (2 : ℕ+) / (3 : ℕ+)).Same (x / (6 : ℕ+)) := by decide
example : ((x + 4) / (2 : ℕ+)).Same (x / (2 : ℕ+) + 2) := by decide
example : (x % (4 : ℕ+) / (2 : ℕ+)).Same (x / (2 : ℕ+) % (2 : ℕ+)) := by decide
example : (x.min 5).Same (x - (x - 5).max 0) := by decide
example : ¬ (x / (2 : ℕ+)).Same ((x + 1) / (2 : ℕ+)) := by decide

/-- `x % 2 == 0 ? x : 0` -/
def evenOnly : Formula := .choose (is (x % (2 : ℕ+)) 0) x 0

-- Its period is 2. From 0 to 2 the even numbers rise by 2, and from 1 to 3 the odd ones by nothing: two slopes.
#guard evenOnly.form = ⟨0, 2, [0, 0, 2, 0]⟩
-- No threshold makes 1 a period.
example : ¬ ∃ past, Straight evenOnly.eval past 1 := fun ⟨_, h⟩ =>
  absurd ((form_shapes _ _ (form_computed evenOnly) _ _).1 h).2.2 (by decide)

-- The forms of expressions that are equal are the same, also where the shapes computed from them are not.
#guard halves.form = x.form ∧ halves.shape ≠ x.shape
#guard (x.min 5).form = ⟨5, 1, [0, 1, 2, 3, 4, 5, 5]⟩ ∧ (x - (x - 5).max 0).form = (x.min 5).form
#guard ((x - 3).max 0).form = ⟨3, 1, [0, 0, 0, 0, 1]⟩
#guard (x / (2 : ℕ+)).form = ⟨0, 2, [0, 0, 1, 1]⟩ ∧ (x % (2 : ℕ+)).form = ⟨0, 2, [0, 1, 0, 1]⟩

-- A form gives every value of its function, far past the stored ones.
#guard (x.min 5).form.at_ 1000 = 5 ∧ evenOnly.form.at_ 1000 = 1000 ∧ evenOnly.form.at_ 1001 = 0

-- `min(x, 5)` and `x` are equal on `0..6` and not on `0..7`. Their forms differ, and 7 values are enough for any range.
example : (∀ n < 6, (x.min 5).eval n = x.eval n) ∧ (x.min 5).eval 6 ≠ x.eval 6 := by decide
#guard (x.min 5).form ≠ x.form ∧ Shape.enough ⟨5, 1⟩ ⟨0, 1⟩ = 7

-- The stored values grow with the threshold: a clamp at 100 stores 102.
#guard ((x - 100).max 0).form.values.length = 102

/-! ### Integer functions on a fixed range

The same expressions in a loop `0..n`. `formOn` computes their form there. -/

-- On `0..8`.
#guard formOn x.eval 8 = ⟨0, 1, [0, 1]⟩
#guard formOn (x / (2 : ℕ+)).eval 8 = ⟨0, 2, [0, 0, 1, 1]⟩
#guard formOn ((x - 3).max 0).eval 8 = ⟨3, 1, [0, 0, 0, 0, 1]⟩

-- `x % 4` passes 4 once in `0..8`. There it is `x` ahead of 4 and `x - 4` from 4 on: 6 values. Its form with no size fits
-- as well, and stores 8. From 11 places on it is the shortest.
#guard formOn (x % (4 : ℕ+)).eval 8 = ⟨4, 1, [0, 1, 2, 3, 0, 1]⟩ ∧ (x % (4 : ℕ+)).form.Fits (x % (4 : ℕ+)).eval 8
#guard formOn (x % (4 : ℕ+)).eval 10 = ⟨2, 3, [0, 1, 2, 3, 0, 1, 2, 3]⟩
#guard formOn (x % (4 : ℕ+)).eval 11 = (x % (4 : ℕ+)).form

-- The clamp never bites on `0..6`, so there `min(x, 5)` has the form of `x`. On `0..8` it has its own.
#guard formOn (x.min 5).eval 6 = formOn x.eval 6
#guard formOn (x.min 5).eval 8 ≠ formOn x.eval 8 ∧ formOn (x.min 5).eval 8 = (x.min 5).form
example : FormOn (x.min 5).eval 6 ⟨0, 1, [0, 1]⟩ := (range_clamp 5 6).2 (by decide)

-- `max(x - 3, 0)` stores 5 values with no size. The range `0..4` is too short for them, and there it is 0.
#guard ((x - 3).max 0).form.values.length = 5 ∧ formOn ((x - 3).max 0).eval 4 = .constant 0

/-- `x % 2 == 0 ? x : 9 - 2 * x`, with the values `0, 7, 2, 3, 4, -1` -/
def twoLines : Formula := .choose (is (x % (2 : ℕ+)) 0) x (9 - (2 : ℤ) * x)

-- On `0..5` two forms with 4 values fit, and none with fewer. The normal form is the one with the least period.
#guard (⟨0, 2, [0, 7, 2, 3]⟩ : Form).Fits twoLines.eval 5 ∧ (⟨2, 1, [0, 7, 2, 3]⟩ : Form).Fits twoLines.eval 5
#guard formOn twoLines.eval 5 = ⟨2, 1, [0, 7, 2, 3]⟩
-- The next value tells them apart. So a form with 4 values can settle as late as at 6 places, and 8 are always enough.
#guard formOn twoLines.eval 6 = twoLines.form ∧ twoLines.form = ⟨0, 2, [0, 7, 2, 3]⟩
example : FormOn twoLines.eval 1000 twoLines.form := range_settles _ _ (form_computed twoLines) _ (by decide)

-- A range of one place has the constant.
#guard formOn (x + 7).eval 1 = .constant 7

-- `x <= 5` holds all over `0..6`, and not all over `0..7`.
#guard formOn (asInteger (Test.le x 5).eval) 6 = .constant 1 ∧ formOn (asInteger (Test.le x 5).eval) 7 ≠ .constant 1

end NormalForm.Examples
