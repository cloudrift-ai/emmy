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

/-- An argument as a function of the coordinates of group `c` alone. The others are put at 0, which changes nothing where
the argument does not read them. -/
def inGroup [DecidableEq γ] (group : ι → γ) (c : γ) (f : (ι → ℕ) → ℤ) (y : {i // group i = c} → ℕ) : ℤ :=
  f fun i => if h : group i = c then y ⟨i, h⟩ else 0

/-- Arguments that are each an expression of one coordinate: argument `k` is `(args k).2` at coordinate `(args k).1`. -/
def formulaArguments (args : κ → ι × Formula) (k : κ) (x : ι → ℕ) : ℤ := (args k).2.eval (x (args k).1)

/-- What one step of coordinate `i` adds to a flat index over the box: the product of the ranges after it. -/
def flatWeight {n : ℕ} (r : Fin n → ℕ) (i : Fin n) : ℕ := ∏ j ∈ Finset.Ioi i, r j

/-! ## What is proved -/

namespace Statement

/-! ### When two trips pass the same arguments

`WorkRepeats` asks it of a set of trips, and `RepeatsBelow` of one coordinate. The arguments
`g k` are any functions of a trip. `κ` names the arguments, and `ι` the coordinates. -/

/-- **The count and the pair say the same.** Work repeats on a box exactly when its trips pass fewer different tuples of
arguments than there are trips. -/
def work_by_count : Prop :=
  ∀ (ι κ : Type) [Fintype ι] (r : ι → ℕ) (g : κ → (ι → ℕ) → ℤ),
    (tripsOf r).ncard = ∏ i, r i ∧
      (WorkRepeats (tripsOf r) g ↔ ((fun x k => g k x) '' tripsOf r).ncard < ∏ i, r i)

/-- **It splits by groups of coordinates.** Coordinate `i` is in group `group i`, and argument `k` reads only coordinates
of group `of k`. Work repeats on the box exactly when the box has a trip and work repeats in some group: on the box of
that group's coordinates, with the arguments that read that group. -/
def work_by_groups : Prop :=
  ∀ (ι κ γ : Type) [DecidableEq γ] (group : ι → γ) (of : κ → γ) (r : ι → ℕ) (g : κ → (ι → ℕ) → ℤ),
    (∀ k, ReadsOnly {i | group i = of k} (g k)) →
      (WorkRepeats (tripsOf r) g ↔ (∀ i, 0 < r i) ∧
        ∃ c, WorkRepeats (tripsOf fun i : {i // group i = c} => r i) fun k : {k // of k = c} => inGroup group c (g k))

/-- With no argument, work repeats exactly when there are two trips. So this holds of a group that no argument reads. -/
def work_unread : Prop :=
  ∀ (ι κ : Type) [IsEmpty κ] (trips : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ), WorkRepeats trips g ↔ trips.Nontrivial

/-- On a box with no trip nothing repeats, whatever the groups say. -/
def work_no_trip : Prop :=
  ∀ (ι κ : Type) (r : ι → ℕ) (g : κ → (ι → ℕ) → ℤ), (∃ i, r i = 0) → ¬ WorkRepeats (tripsOf r) g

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

/-- A coordinate that no argument reads, with a range of two or more, always repeats, whatever the arguments are. -/
def work_free_coordinate : Prop :=
  ∀ (ι κ : Type) (r : ι → ℕ) (g : κ → (ι → ℕ) → ℤ) (i : ι), (∀ i, 0 < r i) → 2 ≤ r i →
    (∀ k, ReadsOnly {i}ᶜ (g k)) → WorkRepeats (tripsOf r) g

/-- **One coordinate, by its values.** List the arguments at each number below `n`: it repeats exactly when some entry is
there twice. -/
def coordinate_by_values : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ), RepeatsBelow n f ↔ ¬ ((List.range n).map fun x k => f k x).Nodup

/-- **A coordinate does not repeat exactly when it can be computed back from its arguments.** -/
def coordinate_back : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ), ¬ RepeatsBelow n f ↔ ∃ back : (κ → ℤ) → ℕ, ∀ x < n, back (fun k => f k x) = x

/-- One argument that never takes a value twice settles the coordinate, whatever the others are. -/
def coordinate_settled : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ) (k : κ), (∀ x < n, ∀ x' < n, f k x = f k x' → x = x') → ¬ RepeatsBelow n f

/-- Such is the coordinate itself, and the coordinate times a number that is not zero plus a number. -/
def coordinate_line : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ) (k : κ) (a b : ℤ), a ≠ 0 → (∀ x < n, f k x = a * x + b) → ¬ RepeatsBelow n f

/-- The quotient and the remainder by one divisor settle the coordinate. -/
def coordinate_quotient : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ) (k l : κ) (d : ℤ),
    (∀ x < n, f k x = x / d) → (∀ x < n, f l x = x % d) → ¬ RepeatsBelow n f

/-- **A chain of digits settles the coordinate.** Digit `j` is `x / (d 0 * … * d (j - 1)) % d j`, for `j` below `m`. What
is left above them is `x / (d 0 * … * d (m - 1))`. It is an argument as well, or the range is no longer than that product
and it is always 0. -/
def coordinate_digits : Prop :=
  ∀ (κ : Type) (n : ℕ) (f : κ → ℕ → ℤ) (m : ℕ) (d : ℕ → ℕ),
    (∀ j < m, ∃ k, ∀ x < n, f k x = (x / (∏ i ∈ Finset.range j, d i) % d j : ℕ)) →
      (n ≤ ∏ i ∈ Finset.range m, d i ∨ ∃ k, ∀ x < n, f k x = (x / ∏ i ∈ Finset.range m, d i : ℕ)) → ¬ RepeatsBelow n f

/-- **If nothing repeats on a set of trips, nothing repeats on a part of it.** So for loops whose range reads the loop
around them it is enough to ask on a box that holds their trips. The converse fails (`Examples`). -/
def work_inside : Prop :=
  ∀ (ι κ : Type) (inner outer : Set (ι → ℕ)) (g : κ → (ι → ℕ) → ℤ), inner ⊆ outer →
    ¬ WorkRepeats outer g → ¬ WorkRepeats inner g

/-- **Whole-number sums.** Where each argument is a number plus a multiple of each coordinate, work repeats on the box
exactly when some step `d` between two trips, not all zero and shorter than the range in each coordinate, changes no
argument. -/
def work_of_sums : Prop :=
  ∀ (ι κ : Type) [Fintype ι] (r : ι → ℕ) (b : κ → ℤ) (A : κ → ι → ℤ),
    WorkRepeats (tripsOf r) (fun k x => b k + ∑ i, A k i * x i) ↔
      ∃ d : ι → ℤ, d ≠ 0 ∧ (∀ i, |d i| < r i) ∧ ∀ k, ∑ i, A k i * d i = 0

/-- One argument that is a flat index over the box settles it, whatever the others are. -/
def work_flat_index : Prop :=
  ∀ (κ : Type) (n : ℕ) (r : Fin n → ℕ) (g : κ → (Fin n → ℕ) → ℤ) (k : κ) (b : ℤ),
    (∀ x ∈ tripsOf r, g k x = b + ∑ i, (flatWeight r i : ℤ) * x i) → ¬ WorkRepeats (tripsOf r) g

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
