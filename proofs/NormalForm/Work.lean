import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Set.Card
import Mathlib.Order.Interval.Finset.Fin
import NormalForm.Formula

/-!
# When two trips pass the same arguments

What the statements about repeated work speak of. `ι` names the loops of a nest, and a trip gives each loop its
coordinate. The arguments are any integer functions of a trip, one for each `k : κ`: nothing here asks how they are
written. `Statements` says what is proved, and `OneToOne` proves it. Nothing in the kernels or in their normal form reads
this file.
-/

namespace NormalForm

variable {ι κ γ : Type}

/-- The trips of a box: coordinate `i` is below its range `r i`. -/
def tripsOf (r : ι → ℕ) : Set (ι → ℕ) := {x | ∀ i, x i < r i}

/-- **Work repeats** on a set of trips when two different trips of it pass the same arguments. -/
def WorkRepeats (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ) : Prop :=
  ∃ x ∈ trips, ∃ x' ∈ trips, x ≠ x' ∧ ∀ k, g k x = g k x'

/-- The same question for one coordinate: two different numbers below `n` give the same arguments. -/
def RepeatsBelow (n : ℕ) (f : κ → ℕ → ℤ) : Prop := ∃ x < n, ∃ x' < n, x ≠ x' ∧ ∀ k, f k x = f k x'

/-- The argument `f` reads only the coordinates in `s`: it is the same at two trips that agree on them. -/
def ReadsOnly (s : Set ι) (f : (ι → ℕ) → ℤ) : Prop := ∀ x x', (∀ i ∈ s, x i = x' i) → f x = f x'

/-- An argument as a function of the coordinates of group `c` alone. The others are put at 0, which changes nothing where
the argument does not read them. -/
def inGroup [DecidableEq γ] (group : ι → γ) (c : γ) (f : (ι → ℕ) → ℤ) (y : {i // group i = c} → ℕ) : ℤ :=
  f fun i => if h : group i = c then y ⟨i, h⟩ else 0

/-- Arguments that are each an expression of one coordinate: argument `k` is `(args k).2` at coordinate `(args k).1`. -/
def formulaArguments (args : κ → ι × Formula) (k : κ) (x : ι → ℕ) : ℤ := (args k).2.eval (x (args k).1)

/-- What one step of coordinate `i` adds to a flat index over the box: the product of the ranges after it. -/
def flatWeight {n : ℕ} (r : Fin n → ℕ) (i : Fin n) : ℕ := ∏ j ∈ Finset.Ioi i, r j

end NormalForm
