import NormalForm.InDigits
import NormalForm.Examples.OneVariable

/-!
# A function of one loop variable in its digits

Each expression with the period, the slope and the table that `digit_table` speaks of. The table is the values below the
period.
-/

namespace NormalForm.Examples

/-- The period, the slope and the table of an expression that compares nothing. -/
def inDigits (e : Formula) : ℕ × ℤ × List ℤ := (e.shape.period, e.slope, (List.range e.shape.period).map e.eval)

#guard inDigits (x / (8 : ℕ+)) = (8, 1, [0, 0, 0, 0, 0, 0, 0, 0])
#guard inDigits (x % (8 : ℕ+)) = (8, 0, [0, 1, 2, 3, 4, 5, 6, 7])
#guard inDigits ((x + 3) / (8 : ℕ+)) = (8, 1, [0, 0, 0, 0, 0, 1, 1, 1])
#guard inDigits (x / (2 : ℕ+) + x / (3 : ℕ+)) = (6, 5, [0, 0, 1, 2, 3, 3])
#guard inDigits ((3 : ℤ) * x + x % (4 : ℕ+)) = (4, 12, [0, 4, 8, 12])

example : OneSlope ((x + 3) / (8 : ℕ+)).eval 8 1 := formula_slope _ rfl
example (n : ℕ) : ((x + 3) / (8 : ℕ+)).eval n = (1 : ℤ) * (n / 8 : ℕ) + ((x + 3) / (8 : ℕ+)).eval (n % 8) :=
  ((digit_table ((x + 3) / (8 : ℕ+)).eval 8 1).1 (formula_slope _ rfl)).2 n
-- The table of the shift is a comparison of the trailing digit.
example (n : ℕ) : ((x + 3) / (8 : ℕ+)).eval n = ((n / 8 : ℕ) : ℤ) + if n % 8 < 5 then 0 else 1 :=
  digit_shift 8 3 (by decide) n

/-- `8 * (x / 8) + x % 8` -/
def putBack : Formula := (8 : ℤ) * (x / (8 : ℕ+)) + x % (8 : ℕ+)

-- As written it has period 8 and slope 8. Its least period is 1, so it is a line and needs no digits.
#guard inDigits putBack = (8, 8, [0, 1, 2, 3, 4, 5, 6, 7]) ∧ putBack.form = ⟨0, 1, [0, 1]⟩
example : ∃ c s : ℤ, ∀ n : ℕ, putBack.eval n = c + s * n :=
  (digit_none _ _ (form_computed putBack)).2 (by decide)

-- The other periods above are the least ones, so there the split is the least.
#guard ((x + 3) / (8 : ℕ+)).form.period = 8 ∧ (x / (2 : ℕ+) + x / (3 : ℕ+)).form.period = 6 ∧
  ((3 : ℤ) * x + x % (4 : ℕ+)).form.period = 4

/-- `(x + 3) / 8` at the digits of `x` for 8 -/
def shiftAtDigits (d : Fin 2 → ℕ) : ℤ := ((x + 3) / (8 : ℕ+)).eval (fromDigits 8 d)

-- On `0..24` it splits over the digits of 3 by 8, and the parts are `q` and the table.
example : SplitsOnAs shiftAtDigits ![3, 8] 0 ![fun q => 1 * q, fun r => ((x + 3) / (8 : ℕ+)).eval r - 0] :=
  digit_parts ((x + 3) / (8 : ℕ+)).eval 8 1 (formula_slope _ rfl) 3
example : SplitsOn shiftAtDigits ![3, 8] := by decide
#guard splitFormOn shiftAtDigits ![3, 8] = ⟨0, ![x.form, formOn ((x + 3) / (8 : ℕ+)).eval 8]⟩

-- A choice gives two slopes: 2 for the even numbers, and 0 for the odd ones. So it does not split over the digits of 2.
#guard evenOnly.eval 2 - evenOnly.eval 0 = 2 ∧ evenOnly.eval 3 - evenOnly.eval 1 = 0
example : ¬ SplitsOn (fun d => evenOnly.eval (fromDigits 2 d)) ![2, 2] := by decide
-- A choice need not: this one holds a choice, and is `x`.
example : OneSlope halves.eval 1 1 := (digit_table _ _ _).2 ⟨one_pos, fun n => by
  rw [show halves.eval n = n from (by decide : halves.Same x) n, Nat.div_one, Nat.mod_one]
  simp [show halves.eval 0 = 0 by decide]⟩

-- A threshold: `max(x - 3, 0)` is no line for each value of a trailing digit, whatever the digit.
example (L : ℕ) : ¬ LineByClass ((x - 3).max 0).eval L := digit_threshold 3 (by decide) L

-- A short last block: the numbers below 20 are two blocks of 8 and the first 4 places of a third. That is no box.
example : ¬ ∃ r, shortLast 8 2 4 = tripsOf r := by rw [digit_no_box 8 2 4 (by decide)]; decide

/-- `x / 2 % 4`. Its period is 8 and its slope 0. -/
def pairs : Formula := x / (2 : ℕ+) % (4 : ℕ+)

-- Its table is `0, 0, 1, 1, 2, 2, 3, 3`. That is `r / 2` plus a table below 2, which is 0 and splits down to one value.
example : SplitsTable pairs.eval 8 2 1 ∧ SplitsTable pairs.eval 2 1 0 := by decide
example : ¬ LastTable pairs.eval 8 ∧ ¬ LastTable pairs.eval 2 ∧ LastTable pairs.eval 1 := by decide
-- The end is fixed and the way there is not. The table of `x % 6` splits by 3, by 2 and by 1, and always ends at 1.
example : SplitsTable (x % (6 : ℕ+)).eval 6 3 3 ∧ SplitsTable (x % (6 : ℕ+)).eval 6 2 2 ∧
    SplitsTable (x % (6 : ℕ+)).eval 6 1 1 := by decide
-- The tables of `(x + 3) / 8` and of `x / 2 + x / 3` do not split again.
example : LastTable ((x + 3) / (8 : ℕ+)).eval 8 ∧ LastTable (x / (2 : ℕ+) + x / (3 : ℕ+)).eval 6 := by decide

end NormalForm.Examples
