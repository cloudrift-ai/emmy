import Mathlib.Data.Fin.VecNotation
import NormalForm.Core.Rounding

/-!
# The rule on numbers

Each example runs the roundings of a card's types on exact rational numbers: what is computed, what is exact, and the bound. The
last ones are what the rule refuses, each with the number that shows why.
-/
namespace NormalForm.Core.Rounding.Examples
open Rounded

abbrev E := Rounded ℚ (Fin 2)
def a : E := leaf 0
def b : E := leaf 1
def one : E := lit 1
/-- The functions of these examples: every one is the absolute value. -/
def F : Function → ℚ → ℚ := fun _ x => |x|

/-! ### What the types do -/

example : f32.apply (1 / 3) = 11184811 / 2 ^ 25 := by decide +kernel
example : f16.apply 2049 = 2050 ∧ bf16.apply 257 = 258 := by decide +kernel
/-- Half of the smallest number of `f32` still rounds, with an error far above `unit * |x|`: that is what `small` is for. -/
example : f32.apply (2 ^ (-151 : ℤ)) = 0 := by decide +kernel

/-! ### `(a + b) - b` against `a`: no bound relative to the result, and the one against the size holds -/

def there : E := round f32 (sub (round f32 (add a b)) b)
def far : Fin 2 → ℚ := ![1, 2 ^ 25]

example : there.computed far = 0 ∧ there.exact F far = 1 := by decide +kernel
example : there.Fits F far := by simp only [there, Fits, a, b, true_and, and_true]; decide +kernel
/-- The bound: 8 and a little. The size is `2 ^ 26 + 1`. -/
example : 8 < there.error F far ∧ there.error F far < 8 + 1 / 1000 := by decide +kernel

/-! ### `a * (1 / b)` against `a / b` -/

def times : E := round f32 (mul a (round f32 (div one b)))
def over : E := round f32 (div a b)
def whole : Fin 2 → ℚ := ![41, 41]

example : over.computed whole = 1 ∧ times.computed whole = 1 - 2 ^ (-24 : ℤ) := by decide +kernel
/-- For every `a` and `b` in range, the two differ by at most both bounds. -/
example (v : Fin 2 → ℚ) (h : times.Fits F v) (k : over.Fits F v) :
    |times.computed v - over.computed v| ≤ times.error F v + over.error F v :=
  rewriting F v _ _ h k (by simp [times, over, a, b, one, exact, div_eq_mul_inv])
example : times.Fits F whole ∧ over.Fits F whole := by
  simp only [times, over, one, Fits, a, b, true_and]; decide +kernel
/-- Here that is just above three units of `f32`. -/
example : times.error F whole + over.error F whole < (3 + 1 / 1000) * 2 ^ (-24 : ℤ) := by decide +kernel

/-! ### A function -/

/-- The absolute value, computed with one more rounding at `f16`. Its error and its slope are proved here. For `exp` they are
assumed. The size of a value counts both the result and the operand, so the check of the top asks for twice the operand. -/
def rounded : Computed ℚ := ⟨fun x => |x|, 0, 1⟩
example (v : Fin 2 → ℚ) (top : 2 * |v 0| ≤ 65504) : (round f16 (call (.other 0) rounded a) : E).Fits F v := by
  refine ⟨⟨trivial, le_rfl, zero_le_one, fun y _ => ⟨?_, ?_⟩⟩, ?_⟩
  · simpa [F, rounded] using abs_abs_sub_abs_le y _
  · simp [F, rounded]
  · simpa [growth, size, exact, F, rounded, a, f16, binary] using by linarith

/-! ### What is refused -/

/-- The exact divisor is `2 ^ -25`, and the computed one is nought. -/
def lost : E := div one (sub (round f32 (add one a)) one)
example : ¬ lost.Fits F ![2 ^ (-25 : ℤ), 0] := by simp only [lost, one, Fits, a, true_and, and_true]; decide +kernel
example : lost.exact F ![2 ^ (-25 : ℤ), 0] = 2 ^ 25 ∧ lost.computed ![2 ^ (-25 : ℤ), 0] = 0 := by decide +kernel

/-- `300 * 300` is past the top of `f16`. -/
example : ¬ (round f16 (mul a b) : E).Fits F ![300, 300] := by simp only [Fits, a, b, true_and]; decide +kernel

end NormalForm.Core.Rounding.Examples
