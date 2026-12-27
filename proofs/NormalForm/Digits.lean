import Mathlib.Data.Fin.VecNotation
import Mathlib.Logic.Relation
import NormalForm.Several
import NormalForm.Work

/-!
# A function of one loop variable in its digits

What the statements about digits speak of. The digits of `x` for `L` are the leading one, `x / L`, and the trailing one,
`x % L`: so `x = L * q + r` with `r` below `L`. `Statements` says what is proved, and `InDigits` proves it. Nothing in the
kernels or in their normal form reads this file.
-/

namespace NormalForm

/-- In the digits for `L`, each value `r` of the trailing digit has its own line in the leading digit `q`. The line starts
at `f r`, and `f (L + r) - f r` is its slope. -/
structure LineByClass (f : ℕ → ℤ) (L : ℕ) : Prop where
  pos : 0 < L
  line : ∀ q, ∀ r < L, f (L * q + r) = f r + q * (f (L + r) - f r)

/-- All those lines have the one slope `s`: a step of `L` adds `s`, from wherever it starts. -/
structure OneSlope (f : ℕ → ℤ) (L : ℕ) (s : ℤ) : Prop where
  pos : 0 < L
  step : ∀ x, f (x + L) = f x + s

/-- What a step of the computed period adds to an expression that compares nothing (`formula_slope`). A sum is over a common
period, so each side counts as often as its own period fits in it. A quotient by `n` has a period `n` times as long, and
over that it adds what the expression under it adds over its own. A remainder comes back to where it was. With a
comparison there may be no such number, and the one here means nothing. -/
def Formula.slope : Formula → ℤ
  | .lit _ => 0
  | .var => 1
  | .add a b =>
    let L := a.shape.period.lcm b.shape.period
    (L / a.shape.period : ℕ) * a.slope + (L / b.shape.period : ℕ) * b.slope
  | .sub a b =>
    let L := a.shape.period.lcm b.shape.period
    (L / a.shape.period : ℕ) * a.slope - (L / b.shape.period : ℕ) * b.slope
  | .mul n a => n * a.slope
  | .div a _ => a.slope
  | .mod _ _ | .min _ _ | .max _ _ | .choose _ _ _ => 0

/-! ### The digits as two variables

A pair of digits is a point `d : Fin 2 → ℕ`, with the leading digit `d 0` and the trailing digit `d 1`. -/

/-- The number with these digits. -/
def fromDigits (L : ℕ) (d : Fin 2 → ℕ) : ℕ := L * d 0 + d 1

/-- The digits of a number. -/
def toDigits (L x : ℕ) : Fin 2 → ℕ := ![x / L, x % L]

/-- The digits where the last block is short: `m` whole blocks of `L`, and then the first `k` places of one more. -/
def shortLast (L m k : ℕ) : Set (Fin 2 → ℕ) := {d | (d 0 < m ∧ d 1 < L) ∨ (d 0 = m ∧ d 1 < k)}

/-! ### Digits inside digits -/

/-- The table of `f` below `L` splits again: `M` divides `L` and is smaller, and a step of `M` that stays below `L` always
adds `s`. -/
structure SplitsTable (f : ℕ → ℤ) (L M : ℕ) (s : ℤ) : Prop where
  divides : M ∣ L
  smaller : M < L
  step : ∀ x, x + M < L → f (x + M) = f x + s

/-- The table of `f` below `L` does not split again. -/
def LastTable (f : ℕ → ℤ) (L : ℕ) : Prop := ∀ M s, ¬ SplitsTable f L M s

/-- The table below `L` becomes the one below `M` by splitting it again and again, or not at all. -/
def SplitsDownTo (f : ℕ → ℤ) : ℕ → ℕ → Prop := Relation.ReflTransGen fun L M => ∃ s, SplitsTable f L M s

end NormalForm
