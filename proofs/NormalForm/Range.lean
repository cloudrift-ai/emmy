import NormalForm.Formula

/-!
# The normal form of an integer function on a fixed range

What the statements about a range `0..n` speak of. A `Form` is a threshold, a period and the first values, as in
`Formula`. There it is the form of a function at every `x`, and here of a function on `0..n` alone. The last part says what
is proved, and `OnRange` proves it.
-/

namespace NormalForm

/-- `F` fits `f` on `0..n`: it stores values of `f` at places of the range alone, and gives the value of `f` at every
place of the range. A form that stores a value past the range is not fixed by `f` on the range, so it does not fit. -/
structure Form.Fits (F : Form) (f : ℕ → ℤ) (n : ℕ) : Prop where
  pos : 0 < F.period
  inside : F.past + 2 * F.period ≤ n
  values : F.values = (List.range (F.past + 2 * F.period)).map f
  gives : ∀ x < n, F.at_ x = f x

/-- `F` is the shortest form that fits `f` on `0..n`: the one with the fewest stored values, and of those the one with
the least period. -/
structure Form.Shortest (F : Form) (f : ℕ → ℤ) (n : ℕ) : Prop where
  fits : F.Fits f n
  fewest : ∀ G : Form, G.Fits f n → F.values.length ≤ G.values.length
  period_least : ∀ G : Form, G.Fits f n → G.values.length = F.values.length → F.period ≤ G.period

/-- The form of a constant. -/
def Form.constant (c : ℤ) : Form := ⟨0, 1, [c, c]⟩

/-- `F` is the normal form of `f` on `0..n`: the shortest form that fits. A form stores two values or more, so none fits a
range of one place, and there it is the constant. A range of no place has no form. -/
def FormOn (f : ℕ → ℤ) (n : ℕ) (F : Form) : Prop := (n = 1 ∧ F = .constant (f 0)) ∨ F.Shortest f n

/-! ## What is proved -/

namespace Statement

/-! ### An integer function on a fixed range has one normal form

The range is `0..n`. A statement about any function `f` holds of every `Formula`. The form with no size is the one of
`FormOf`. -/

/-- The form on a range gives the value of its function at every place of the range. -/
def range_says : Prop := ∀ (f : ℕ → ℤ) (n : ℕ) (F : Form), FormOn f n F → ∀ x < n, F.at_ x = f x

/-- The form with no size fits as soon as the range holds its stored values. The form on a range never stores more than it
does, on any range. -/
def range_shorter : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ n, (F.values.length ≤ n → F.Fits f n) ∧
    ∀ G, FormOn f n G → G.values.length ≤ F.values.length

/-- **It settles at the form with no size,** on every range of twice as many places as that form stores values. -/
def range_settles : Prop := ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ n ≥ 2 * F.values.length, FormOn f n F

/-- `min(x, c)` has the form of `x` exactly on the ranges of two places or more where it never bites. -/
def range_clamp : Prop :=
  ∀ c n : ℕ, FormOn (Formula.var.min (.lit c)).eval n ⟨0, 1, [0, 1]⟩ ↔ 2 ≤ n ∧ n ≤ c + 1

end Statement

end NormalForm
