import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Set.Card
import Mathlib.LinearAlgebra.LinearIndependent.Defs
import Mathlib.Order.Interval.Finset.Fin
import NormalForm.Formula

/-!
# When two trips pass the same arguments

What the statements about repeated work speak of. `ι` names the loops of a nest, and a trip gives each loop its
coordinate. The arguments are any integer functions of a trip, one for each `k : κ`: nothing here asks how they are
written. The last part says what is proved, and `OneToOne` proves it. Nothing in the kernels or in their normal form reads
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

/-- Arguments that are each an expression of one coordinate: argument `k` is `(args k).2` at coordinate `(args k).1`. -/
def formulaArguments (args : κ → ι × Formula) (k : κ) (x : ι → ℕ) : ℤ := (args k).2.eval (x (args k).1)

/-- What one step of coordinate `i` adds to a flat index over the box: the product of the ranges after it. -/
def flatWeight {n : ℕ} (r : Fin n → ℕ) (i : Fin n) : ℕ := ∏ j ∈ Finset.Ioi i, r j

/-! ## What is proved -/

namespace Statement

/-! ### When two trips pass the same arguments

`WorkRepeats` asks it of a set of trips, and `RepeatsBelow` of one coordinate. The arguments
`g k` are any functions of a trip. `κ` names the arguments, and `ι` the coordinates. -/

/-- An argument reads one coordinate alone exactly when it is a function of that one number. -/
def reads_one : Prop :=
  ∀ (ι : Type) (i : ι) (f : (ι → ℕ) → ℤ), ReadsOnly {i} f ↔ ∃ p : ℕ → ℤ, ∀ x, f x = p (x i)

/-- **By coordinate.** Where argument `k` is the function `f k` of coordinate `of k`, work repeats on the box exactly when
the box has a trip and, for some coordinate `i`, two different numbers below `r i` give the same value to every argument
that reads `i`. -/
def work_by_coordinates : Prop :=
  ∀ (ι κ : Type) (of : κ → ι) (r : ι → ℕ) (f : κ → ℕ → ℤ),
    WorkRepeats (tripsOf r) (fun k x => f k (x (of k))) ↔
      (∀ i, 0 < r i) ∧ ∃ i, RepeatsBelow (r i) fun k : {k // of k = i} => f k

/-- **One coordinate, by its values.** List the arguments at each number below `n`: it repeats exactly when some entry is
there twice. -/
def coordinate_by_values : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ), RepeatsBelow n f ↔ ¬ ((List.range n).map fun x k => f k x).Nodup

/-- **Whole-number sums.** Where each argument is a number plus a multiple of each coordinate, work repeats on the box
exactly when some step `d` between two trips, not all zero and shorter than the range in each coordinate, changes no
argument. -/
def work_of_sums : Prop :=
  ∀ (ι κ : Type) [Fintype ι] (r : ι → ℕ) (b : κ → ℤ) (A : κ → ι → ℤ),
    WorkRepeats (tripsOf r) (fun k x => b k + ∑ i, A k i * x i) ↔
      ∃ d : ι → ℤ, d ≠ 0 ∧ (∀ i, |d i| < r i) ∧ ∀ k, ∑ i, A k i * d i = 0

/-- One argument `a * x 0 + b * x 1`, where `a` and `b` are not both zero: the shortest step that changes nothing is
`b / gcd a b` along one coordinate and `a / gcd a b` back along the other, and work repeats exactly when it fits. -/
def work_two_weights : Prop :=
  ∀ (r : Fin 2 → ℕ) (a b : ℤ), a ≠ 0 ∨ b ≠ 0 →
    (WorkRepeats (tripsOf r) (fun (_ : Unit) x => a * x 0 + b * x 1) ↔
      b.natAbs / a.gcd b < r 0 ∧ a.natAbs / a.gcd b < r 1)

/-- Work repeats on no box at all exactly when the columns of `A` are linearly independent. -/
def work_independent : Prop :=
  ∀ (ι κ : Type) [Fintype ι] (b : κ → ℤ) (A : κ → ι → ℤ),
    (∀ r, ¬ WorkRepeats (tripsOf r) fun k x => b k + ∑ i, A k i * x i) ↔ LinearIndependent ℤ fun i k => A k i

end Statement

end NormalForm
