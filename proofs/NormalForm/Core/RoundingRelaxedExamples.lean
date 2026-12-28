import NormalForm.Core.RoundingRelaxed
import NormalForm.Core.RoundingStrictExamples

/-!
# The relaxed theory on numbers

The size of each bound at the types of a card, that the average is no bound on one row, and what a flush to nought takes away.
-/
namespace NormalForm.Core.Rounding.RelaxedExamples
open StrictExamples (wholes)

/-! ### A matrix product -/

/-- The factor of each bound at a width of 4,096, with the sum in a chain: operands at `bf16`, then sums at `f16` in chunks of 64. -/
example : (1 + bf16.unit) ^ 2 * (1 + f32.unit) ^ 4095 - 1 < 81 / 10000 := by decide +kernel
example : (1 + f16.unit) ^ 63 * (1 + f32.unit) ^ 63 - 1 < 313 / 10000 := by decide +kernel

/-- **No bound against the result of one row.** `257 * 1 - 256 * 1` is 1, and with operands at `bf16` it is 2. The size is 513. -/
def row : Grouping (ℕ × ℕ) := .two (.one (0, 1)) (.one (2, 1))
example : (row.sum f32 (coarse bf16)).computed (fun i => if i = 0 then 257 else if i = 1 then 1 else -256) = 2 := by decide +kernel

/-! ### The average -/

-- Every way to flip two signs, and both sides of `flips_square`.
#guard flips [((1 : ℚ), 2), (3, 4)] = [[(1, 2), (3, 4)], [(-1, 2), (3, 4)], [(1, 2), (-3, 4)], [(-1, 2), (-3, 4)]]
#guard ((flips [((1 : ℚ), 2), (3, 4)]).map fun p => (p.map fun x => x.1 * x.2).sum ^ 2).sum = 4 * (2 ^ 2 + 12 ^ 2)
-- What `average_cost` asks for can hold. Two patterns of signs are off by 60% of their output, where the average is 13%.
def pairs : List (ℚ × ℚ) := [(7 / 2, 1), (9 / 4, 1)]
#guard pairs.all fun x => |wholes.apply x.1 - x.1| ≤ wholes.unit * |x.1| ∧ |wholes.apply x.2 - x.2| ≤ wholes.unit * |x.2|
#guard (flips pairs).map (fun p => ((p.map fun x => wholes.apply x.1 * wholes.apply x.2 - x.1 * x.2).sum, (p.map fun x => x.1 * x.2).sum))
  = [(1 / 4, 23 / 4), (-3 / 4, -5 / 4), (3 / 4, 5 / 4), (-1 / 4, -23 / 4)]

/-! ### Rewritings with one exact value, that the laws do not have -/

section
variable (t : Precision ℚ)
abbrev E := Rounded ℚ (Fin 3)
def x : E := .leaf 0
def y : E := .leaf 1
def z : E := .leaf 2

/-- `x * (y + z)` and `x * y + x * z`: two roundings on each side. -/
example (F : Function → ℚ → ℚ) (v : Fin 3 → ℚ) (h : (Rounded.round t (.mul x (.round t (.add y z)))).Fits F v)
    (k : (Rounded.round t (.add (.round t (.mul x y)) (.round t (.mul x z)))).Fits F v) :=
  Rounded.rewriting F v _ _ h k (by simp [x, y, z, Rounded.exact, mul_add])
example : (Rounded.round t (.mul x (.round t (.add y z)))).growth = (1 + t.unit) ^ 2 ∧
    (Rounded.round t (.add (.round t (.mul x y)) (.round t (.mul x z)))).growth = (1 + t.unit) ^ 2 := by
  simp [x, y, z, Rounded.growth]; ring
/-- `x / 3` and `x * (1 / 3)`: one, and two. -/
example : (Rounded.round t (.div x (.lit 3))).growth = 1 + t.unit ∧
    (Rounded.round t (.mul x (.round t (.lit (1 / 3))))).growth = (1 + t.unit) ^ 2 := by
  simp [x, Rounded.growth]; ring
end

/-! ### Flush to nought -/

def flushed : Precision ℚ := f32.flush (by decide +kernel) (2 ^ (-126 : ℤ))
/-- Two numbers that differ, and whose difference is nought: `a - b < 0` is no longer `a < b`. -/
example : (3 / 2 * 2 ^ (-126 : ℤ) : ℚ) < 7 / 4 * 2 ^ (-126 : ℤ) ∧
    flushed.apply (3 / 2 * 2 ^ (-126 : ℤ) - 7 / 4 * 2 ^ (-126 : ℤ)) = 0 := by decide +kernel
/-- The error of a flush is at most the smallest normal number and what the rounding had. -/
example : flushed.unit * flushed.small = 2 ^ (-126 : ℤ) := by decide +kernel

end NormalForm.Core.Rounding.RelaxedExamples
