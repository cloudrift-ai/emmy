import Mathlib.Data.Fin.VecNotation
import Mathlib.Logic.Relation
import NormalForm.Several
import NormalForm.Work

/-!
# A function of one loop variable in its digits

What the statements about digits speak of. The digits of `x` for `L` are the leading one, `x / L`, and the trailing one,
`x % L`: so `x = L * q + r` with `r` below `L`. The last part says what is proved, and `InDigits` proves it. Nothing in the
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

/-! ## What is proved -/

namespace Statement

/-! ### A function of one loop variable in its digits

The digits of `x` for `L` are `x / L` and `x % L` (`Digits`). A statement about any function `f`
holds of every `Formula`. -/

/-- **A line for each value of the trailing digit.** A function is straight from 0 with period `L` exactly when, in the
digits for `L`, each value of the trailing digit has its own line in the leading one. -/
def digit_lines : Prop := ∀ (f : ℕ → ℤ) (L : ℕ), Straight f 0 L ↔ LineByClass f L

/-- The same with the digits written as a quotient and a remainder. -/
def digit_lines_at : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ), LineByClass f L →
    ∀ x, f x = f (x % L) + (x / L : ℕ) * (f (L + x % L) - f (x % L))

/-- `OneSlope` is the case where the slope is the same for every value of the trailing digit. -/
def digit_slopes : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ) (s : ℤ), OneSlope f L s ↔ LineByClass f L ∧ ∀ r < L, f (L + r) - f r = s

/-- **With one slope a function is a multiple of the leading digit plus a table of the trailing one,** and only then. The
table is the function itself below `L`. -/
def digit_table : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ) (s : ℤ), OneSlope f L s ↔ 0 < L ∧ ∀ x, f x = s * (x / L : ℕ) + f (x % L)

/-- **An expression that compares nothing has one slope,** over its computed period. So `digit_table` holds of it. -/
def formula_slope : Prop := ∀ e : Formula, e.compares = false → OneSlope e.eval e.shape.period e.slope

/-- **Which digits a function needs.** It is a line for each value of the trailing digit exactly for the multiples of the
period of its form, and for none where the threshold of its form is not 0. So the least split is by that period, and it
does not depend on how the function is written. -/
def digit_least : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ L, LineByClass f L ↔ 0 < L ∧ F.past = 0 ∧ F.period ∣ L

/-- A function with one slope for some `L` has one for its least split, and then for every multiple of it. -/
def digit_least_slope : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ L s,
    OneSlope f L s ↔ 0 < L ∧ F.period ∣ L ∧ ∃ s', OneSlope f F.period s' ∧ s = (L / F.period : ℕ) * s'

/-- **A function needs no digits exactly when it is a line:** its form has threshold 0 and period 1. -/
def digit_none : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F →
    ((∃ c s : ℤ, ∀ x : ℕ, f x = c + s * x) ↔ F.past = 0 ∧ F.period = 1)

/-- The form of a line. -/
def form_line : Prop := ∀ c s : ℤ, FormOf (fun x : ℕ => c + s * x) ⟨0, 1, [c, c + s]⟩

/-- **On a whole number of periods the digits fill a box.** The numbers below `L * m` and the pairs of a leading digit below
`m` and a trailing digit below `L` correspond one to one. -/
def digit_box : Prop :=
  ∀ L m : ℕ, Set.BijOn (fromDigits L) (tripsOf ![m, L]) (Set.Iio (L * m)) ∧
    Set.InvOn (toDigits L) (fromDigits L) (tripsOf ![m, L]) (Set.Iio (L * m))

/-- **There a function with one slope splits over its two digits.** The number is its value at 0, the part of the leading
digit is the multiple `s * q`, and the part of the trailing one is the table less that number. -/
def digit_parts : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ) (s : ℤ), OneSlope f L s → ∀ m,
    SplitsOnAs (fun d => f (fromDigits L d)) ![m, L] (f 0) ![fun q => s * q, fun r => f r - f 0]

/-- With two blocks or more, no other function with a line for each value of the trailing digit splits over the two. -/
def digit_splits : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ), LineByClass f L → ∀ m ≥ 2,
    (SplitsOn (fun d => f (fromDigits L d)) ![m, L] ↔ ∃ s, OneSlope f L s)

/-- **A limit: a choice can give two slopes.** `x % 2 <= 0 ? x : 0` is a line for each value of the digit `x % 2`. It has one
slope for no `L`, and is no sum of one part for each digit of 2. -/
def digit_choice : Prop :=
  let e : Formula := .choose (.le (.mod .var 2) (.lit 0)) .var (.lit 0)
  LineByClass e.eval 2 ∧ (∀ L s, ¬ OneSlope e.eval L s) ∧
    ∀ m ≥ 2, ¬ SplitsOn (fun d => e.eval (fromDigits 2 d)) ![m, 2]

/-- **A limit: a threshold.** `max(x - c, 0)` with `c` above 0 is a line for each value of the trailing digit for no `L`. -/
def digit_threshold : Prop :=
  ∀ c > 0, ∀ L, ¬ LineByClass (((Formula.var.sub (.lit (c : ℕ))).max (.lit 0))).eval L

/-- **A limit: a short last block.** The numbers below `L * m + k` correspond to `m` whole blocks and the first `k` places
of one more. -/
def digit_short : Prop :=
  ∀ L m k : ℕ, k ≤ L → Set.BijOn (fromDigits L) (shortLast L m k) (Set.Iio (L * m + k))

/-- With a short last block those pairs are no box, unless it is the only block or it is empty. -/
def digit_no_box : Prop :=
  ∀ L m k : ℕ, k < L → ((∃ r, shortLast L m k = tripsOf r) ↔ m = 0 ∨ k = 0)

/-- **A shift is no limit.** `(x + c) / d` with `c` below `d` is `x / d` plus a table of `x % d`: 0 below `d - c`, and 1 from
there on. -/
def digit_shift : Prop :=
  ∀ (d : ℕ+) (c : ℕ), c < d → ∀ x,
    ((Formula.var.add (.lit c)).div d).eval x = (x / d : ℕ) + if x % d < d - c then 0 else 1

/-- **Digits inside digits.** Each number `L (j + 1)` divides the one ahead of it, and splits the table below it. Then the
table below `L 0` is a sum of whole multiples of digits, plus the table below the last number. -/
def digit_chain : Prop :=
  ∀ (f : ℕ → ℤ) (k : ℕ) (L : ℕ → ℕ) (s : ℕ → ℤ), (∀ j < k, SplitsTable f (L j) (L (j + 1)) (s j)) → 0 < L 0 →
    ∀ x, f (x % L 0) = ∑ j ∈ Finset.range k, s j * (x % L j / L (j + 1) : ℕ) + f (x % L k)

/-- **The last table is fixed by the function.** Start from any `L` for which it has one slope, and split the table in any
order until it does not split again: the end is always the same. -/
def digit_last : Prop :=
  ∀ f : ℕ → ℤ, (∃ L s, OneSlope f L s) → ∃ M, LastTable f M ∧ ∀ L s, OneSlope f L s →
    SplitsDownTo f L M ∧ ∀ N, SplitsDownTo f L N → LastTable f N → N = M

end Statement

end NormalForm
