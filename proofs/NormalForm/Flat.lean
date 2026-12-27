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

/-! ## What is proved -/

namespace Statement

/-! ### Arguments written over digits

A flat sum of parts that fit is its parts, so an argument that is one may be replaced by them. -/

/-- **A flat sum of parts that fit is the tuple of its parts.** A number `c` added to it changes nothing. -/
def flat_parts : Prop :=
  ∀ (m : ℕ) (r : Fin m → ℕ) (c : ℤ) (y y' : Fin m → ℤ), Fits r y → Fits r y' →
    (c + flatSum r y = c + flatSum r y' ↔ ∀ j, y j = y' j)

/-- With any number of parts: `p j x` is part `j` at the trip `x`. -/
def flat_together : Prop :=
  ∀ (ι : Type) (trips : Set (ι → ℕ)) (m : ℕ) (r : Fin m → ℕ) (c : ℤ) (p : Fin m → (ι → ℕ) → ℤ),
    (∀ x ∈ trips, Fits r fun j => p j x) → EqualTogether trips ![fun x => c + flatSum r fun j => p j x] p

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

/-- The bounds of an expression hold on the box. -/
def bounds_hold : Prop :=
  ∀ (n : ℕ) (range : Fin n → ℕ) (e : MultiFormula n), ∀ x ∈ tripsOf range,
    (e.bounds range).1 ≤ e.eval x ∧ e.eval x ≤ (e.bounds range).2

/-- **On expressions.** An expression written as a number plus weights times parts is replaced by its parts, where the
check by bounds says that they fit. No trip is listed. -/
def written_together : Prop :=
  ∀ (n m : ℕ) (range : Fin n → ℕ) (c : ℤ) (r : Fin m → ℕ) (p : Fin m → MultiFormula n), fitsByBounds range r p = true →
    EqualTogether (tripsOf range) ![fun x => (MultiFormula.flat c r p).eval x] fun j x => (p j).eval x

end Statement

end NormalForm
