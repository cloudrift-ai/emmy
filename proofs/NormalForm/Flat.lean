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

/-! ## What is proved -/

namespace Statement

/-! ### Arguments written over digits

A flat sum of parts that fit is its parts, so an argument that is one may be replaced by them. -/

/-- **Work depends only on which trips pass equal arguments.** -/
def together_work : Prop :=
  ∀ (ι κ κ' : Type) (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) (g' : κ' → (ι → ℕ) → ℤ),
    EqualTogether trips g g' → (WorkRepeats trips g ↔ WorkRepeats trips g')

/-- So some of the arguments may be replaced and the others left as they are, or replaced as well. -/
def together_beside : Prop :=
  ∀ (ι κ κ' μ μ' : Type) (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) (g' : κ' → (ι → ℕ) → ℤ)
    (h : μ → (ι → ℕ) → ℤ) (h' : μ' → (ι → ℕ) → ℤ), EqualTogether trips g g' → EqualTogether trips h h' →
      EqualTogether trips (Sum.elim g h) (Sum.elim g' h')

/-- Arguments with the same values on the trips are equal together, whatever they are elsewhere. So one that reads a single
coordinate on the box may stand for one that reads more outside it. -/
def together_values : Prop :=
  ∀ (ι κ : Type) (trips : Set (ι → ℕ)) (g g' : κ → (ι → ℕ) → ℤ),
    (∀ k, ∀ x ∈ trips, g k x = g' k x) → EqualTogether trips g g'

/-- Two families are equal together where each can be computed from the other on the trips. -/
def together_computed : Prop :=
  ∀ (ι κ κ' : Type) (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) (g' : κ' → (ι → ℕ) → ℤ),
    (∃ there : (κ → ℤ) → κ' → ℤ, ∀ x ∈ trips, there (fun k => g k x) = fun k => g' k x) →
      (∃ back : (κ' → ℤ) → κ → ℤ, ∀ x ∈ trips, back (fun k => g' k x) = fun k => g k x) → EqualTogether trips g g'

/-- **Two parts.** `D * a + b` with `b` in `0..D` says both `a` and `b`. -/
def flat_two : Prop :=
  ∀ D a b a' b' : ℤ, 0 ≤ b → b < D → 0 ≤ b' → b' < D → (D * a + b = D * a' + b' ↔ a = a' ∧ b = b')

/-- **A flat sum of parts that fit is the tuple of its parts.** A number `c` added to it changes nothing. -/
def flat_parts : Prop :=
  ∀ (m : ℕ) (r : Fin m → ℕ) (c : ℤ) (y y' : Fin m → ℤ), Fits r y → Fits r y' →
    (c + flatSum r y = c + flatSum r y' ↔ ∀ j, y j = y' j)

/-- **So such an argument is replaced by its parts.** Here with two parts: `D * p + q + c` by `p` and `q`. -/
def flat_two_together : Prop :=
  ∀ (ι : Type) (trips : Set (ι → ℕ)) (D c : ℤ) (p q : (ι → ℕ) → ℤ), (∀ x ∈ trips, 0 ≤ q x ∧ q x < D) →
    EqualTogether trips ![fun x => D * p x + q x + c] ![p, q]

/-- With any number of parts: `p j x` is part `j` at the trip `x`. -/
def flat_together : Prop :=
  ∀ (ι : Type) (trips : Set (ι → ℕ)) (m : ℕ) (r : Fin m → ℕ) (c : ℤ) (p : Fin m → (ι → ℕ) → ℤ),
    (∀ x ∈ trips, Fits r fun j => p j x) → EqualTogether trips ![fun x => c + flatSum r fun j => p j x] p

/-- **All arguments at once.** Argument `k` is a number plus the flat sum of its `m k` parts. One that is no such sum is
its own single part, which may be any integer. Work repeats with the arguments exactly when it does with all the parts. -/
def work_by_parts : Prop :=
  ∀ (ι κ : Type) (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) (m : κ → ℕ) (r : ∀ k, Fin (m k) → ℕ) (c : κ → ℤ)
    (p : ∀ k, Fin (m k) → (ι → ℕ) → ℤ),
    (∀ k, ∀ x ∈ trips, Fits (r k) (fun j => p k j x) ∧ g k x = c k + flatSum (r k) fun j => p k j x) →
      (WorkRepeats trips g ↔ WorkRepeats trips fun (part : (k : κ) × Fin (m k)) => p part.1 part.2)

/-- **By coordinate.** Where on the box part `j` of argument `k` is the function `f k j` of coordinate `of k j`, each
coordinate is asked alone, with the parts that read it. -/
def work_parts_by_coordinates : Prop :=
  ∀ (ι κ : Type) (range : ι → ℕ) (g : κ → (ι → ℕ) → ℤ) (m : κ → ℕ) (r : ∀ k, Fin (m k) → ℕ) (c : κ → ℤ)
    (of : ∀ k, Fin (m k) → ι) (f : ∀ k, Fin (m k) → ℕ → ℤ),
    (∀ k, ∀ x ∈ tripsOf range,
      Fits (r k) (fun j => f k j (x (of k j))) ∧ g k x = c k + flatSum (r k) fun j => f k j (x (of k j))) →
      (WorkRepeats (tripsOf range) g ↔ (∀ i, 0 < range i) ∧
        ∃ i, RepeatsBelow (range i) fun part : {part : (k : κ) × Fin (m k) // of part.1 part.2 = i} =>
          f part.1.1 part.1.2)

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

/-- **Arguments that together say one number, and nothing more, are replaced by it.** Argument `k` is the function `f k` of
the number `N x`, and two values of `N` with the same arguments are one. -/
def number_together : Prop :=
  ∀ (ι κ : Type) (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) (N : (ι → ℕ) → ℤ) (f : κ → ℤ → ℤ),
    (∀ k, ∀ x ∈ trips, g k x = f k (N x)) → Set.InjOn (fun v k => f k v) (N '' trips) → EqualTogether trips g ![N]

/-- Such are a quotient and its remainder. -/
def quotient_together : Prop :=
  ∀ (ι : Type) (trips : Set (ι → ℕ)) (N : (ι → ℕ) → ℤ) (D : ℤ),
    EqualTogether trips ![fun x => N x / D, fun x => N x % D] ![N]

/-- **Every integer is the flat sum of its digits, and they fit.** -/
def digits_sum : Prop :=
  ∀ (m : ℕ) (r : Fin (m + 1) → ℕ) (N : ℤ), (∀ j, 0 < r j) → Fits r (digit r N) ∧ flatSum r (digit r N) = N

/-- So a chain of digits of a number is replaced by the number. -/
def digits_together : Prop :=
  ∀ (ι : Type) (trips : Set (ι → ℕ)) (N : (ι → ℕ) → ℤ) (m : ℕ) (r : Fin (m + 1) → ℕ), (∀ j, 0 < r j) →
    EqualTogether trips (fun j x => digit r (N x) j) ![N]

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
