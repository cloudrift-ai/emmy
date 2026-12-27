import Mathlib.Data.Fin.VecNotation
import NormalForm.Several
import NormalForm.Work

/-!
# Flat sums of parts that fit

What the statements about arguments written over digits speak of. A flat index such as `40 * i + 4 * j + k` is a sum of
parts, each times the product of the ranges after it. The last part says what is proved, and `Parts` proves it. Nothing in
the kernels or in their normal form reads this file.

The parts are numbered from the first, which has the greatest weight, to the last, which has weight 1. The weight is
`flatWeight` of `Work`: it reads the ranges after a part, and so never the range of the first.
-/

namespace NormalForm

variable {ι κ κ' : Type} {m n : ℕ} {α : Type}

/-- The parts **fit**: each but the first is at least 0 and below its range. The first may be any integer. -/
def Fits (r : Fin m → ℕ) (y : Fin m → ℤ) : Prop := ∀ j : Fin m, 0 < (j : ℕ) → 0 ≤ y j ∧ y j < r j

/-- The flat sum of the parts `y`: each times the product of the ranges after it. -/
def flatSum (r : Fin m → ℕ) (y : Fin m → ℤ) : ℤ := ∑ j, (flatWeight r j : ℤ) * y j

/-- The entries up to `j`, with `j` itself. -/
def upTo (j : Fin m) (y : Fin m → α) : Fin (j + 1) → α := fun i => y (i.castLE j.2)

/-- The entries after `j`. -/
def after (j : Fin m) (y : Fin m → α) : Fin (m - (j + 1)) → α := fun i => y ⟨j + 1 + i, by omega⟩

/-! ### On expressions -/

/-! ## What is proved -/

namespace Statement

/-! ### Arguments written over digits

A flat sum of parts that fit is its parts, so an argument that is one may be replaced by them. -/

/-- The weights in a part of a flat sum. Up to `j` they are the old ones divided by the weight of `j`. After `j` they are
the old ones. -/
def flat_weights : Prop :=
  ∀ (m : ℕ) (r : Fin m → ℕ) (j : Fin m),
    (∀ i, flatWeight (upTo j r) i * flatWeight r j = upTo j (flatWeight r) i) ∧
      ∀ i, flatWeight (after j r) i = after j (flatWeight r) i

/-- **The quotient by the weight of `j` is the flat sum of the parts up to `j`,** with `j` itself. They fit again. -/
def flat_quotient : Prop :=
  ∀ (m : ℕ) (r : Fin m → ℕ) (y : Fin m → ℤ) (j : Fin m), Fits r y →
    flatSum r y / flatWeight r j = flatSum (upTo j r) (upTo j y) ∧ Fits (upTo j r) (upTo j y)

/-- **The remainder by the weight of `j` is the flat sum of the parts after `j`.** They fit again. -/
def flat_remainder : Prop :=
  ∀ (m : ℕ) (r : Fin m → ℕ) (y : Fin m → ℤ) (j : Fin m), Fits r y →
    flatSum r y % flatWeight r j = flatSum (after j r) (after j y) ∧ Fits (after j r) (after j y)

/-- **The quotient and then the remainder by the range of `j` is part `j`.** For the first part this needs that it is in
its range too, which `Fits` does not say. -/
def flat_digit : Prop :=
  ∀ (m : ℕ) (r : Fin m → ℕ) (y : Fin m → ℤ) (j : Fin m), Fits r y → 0 ≤ y j → y j < r j →
    flatSum r y / flatWeight r j % r j = y j

/-- **Where the last part does not fit.** This holds of all integers. A quotient is rounded down, so for a `b` below 0 it
is negative, and the remainder is not. -/
def quotient_of_sum : Prop := ∀ D a b : ℤ, 0 < D → (D * a + b) / D = a + b / D ∧ (D * a + b) % D = b % D

end Statement

end NormalForm
