import NormalForm.Several
import NormalForm.Work

/-!
# Flat sums of parts that fit

What the statements about arguments written over digits speak of. A flat index such as `40 * i + 4 * j + k` is a sum of
parts, each times the product of the ranges after it. `Statements` says what is proved, and `Parts` proves it. Nothing in
the kernels or in their normal form reads this file.

The parts are numbered from the first, which has the greatest weight, to the last, which has weight 1. The weight is
`flatWeight` of `Work`: it reads the ranges after a part, and so never the range of the first.
-/

namespace NormalForm

variable {ι κ κ' : Type} {m n : ℕ} {α : Type}

/-- Two families of arguments are **equal together** on a set of trips: any two trips of it pass equal arguments by the
one exactly when they do by the other. -/
def EqualTogether (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) (g' : κ' → (ι → ℕ) → ℤ) : Prop :=
  ∀ x ∈ trips, ∀ x' ∈ trips, (∀ k, g k x = g k x') ↔ ∀ k, g' k x = g' k x'

/-- The parts **fit**: each but the first is at least 0 and below its range. The first may be any integer. -/
def Fits (r : Fin m → ℕ) (y : Fin m → ℤ) : Prop := ∀ j : Fin m, 0 < (j : ℕ) → 0 ≤ y j ∧ y j < r j

/-- The flat sum of the parts `y`: each times the product of the ranges after it. -/
def flatSum (r : Fin m → ℕ) (y : Fin m → ℤ) : ℤ := ∑ j, (flatWeight r j : ℤ) * y j

/-- The entries up to `j`, with `j` itself. -/
def upTo (j : Fin m) (y : Fin m → α) : Fin (j + 1) → α := fun i => y (i.castLE j.2)

/-- The entries after `j`. -/
def after (j : Fin m) (y : Fin m → α) : Fin (m - (j + 1)) → α := fun i => y ⟨j + 1 + i, by omega⟩

/-- Digit `j` of the number `N`: the quotient by the weight of `j`, and of that the remainder by the range of `j`. The
first digit is all that is left above the others, so no remainder is taken there. -/
def digit (r : Fin m → ℕ) (N : ℤ) (j : Fin m) : ℤ :=
  if (j : ℕ) = 0 then N / flatWeight r j else N / flatWeight r j % r j

/-! ### On expressions -/

/-- The expression `b + weight * part + weight * part + …`. -/
def MultiFormula.flat (b : ℤ) (r : Fin m → ℕ) (p : Fin m → MultiFormula n) : MultiFormula n :=
  (List.finRange m).foldr (fun j e => .add (.mul (flatWeight r j) (p j)) e) (.lit b)

/-- A least and a greatest value of the expression on the box of the ranges `range`, read off how it is written. They hold
(`bounds_hold`), and need not be the nearest. -/
def MultiFormula.bounds (range : Fin n → ℕ) : MultiFormula n → ℤ × ℤ
  | .lit c => (c, c)
  | .var i => (0, range i - 1)
  | .add a b => ((a.bounds range).1 + (b.bounds range).1, (a.bounds range).2 + (b.bounds range).2)
  | .sub a b => ((a.bounds range).1 - (b.bounds range).2, (a.bounds range).2 - (b.bounds range).1)
  | .mul c a => if 0 ≤ c then (c * (a.bounds range).1, c * (a.bounds range).2)
      else (c * (a.bounds range).2, c * (a.bounds range).1)
  | .div a d => ((a.bounds range).1 / (d : ℕ), (a.bounds range).2 / (d : ℕ))
  | .mod _ d => (0, (d : ℕ) - 1)
  | .min a b => (Min.min (a.bounds range).1 (b.bounds range).1, Min.min (a.bounds range).2 (b.bounds range).2)
  | .max a b => (Max.max (a.bounds range).1 (b.bounds range).1, Max.max (a.bounds range).2 (b.bounds range).2)
  | .choose _ a b => (Min.min (a.bounds range).1 (b.bounds range).1, Max.max (a.bounds range).2 (b.bounds range).2)

/-- The check that parts fit on a box: by their bounds, each but the first is at least 0 and below its range. -/
def fitsByBounds (range : Fin n → ℕ) (r : Fin m → ℕ) (p : Fin m → MultiFormula n) : Bool :=
  decide (∀ j : Fin m, 0 < (j : ℕ) → 0 ≤ ((p j).bounds range).1 ∧ ((p j).bounds range).2 < r j)

end NormalForm
