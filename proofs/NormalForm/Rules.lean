import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Int.Order.Basic
import Mathlib.Data.List.Lex
import Mathlib.Logic.Equiv.Defs
import NormalForm.Box

/-!
# What the facts about joining and sharing speak of

`Statements` states a few small facts that rules of the normalizer rest on, and `Facts` proves them. This file says what
two of them speak of: a rule that joins points, and the depth to which two nests may share their loops. Nothing in the
kernels or in their normal form reads this file.
-/

namespace NormalForm

/-! ### Joining points -/

/-- A rule that joins points: from a set of points to groups of them. A rule for finite sets alone is one that gives no
group on the others. -/
abbrev Joining (m : ℕ) := Set (Point m) → Set (Set (Point m))

/-- The points with their columns in another order: column `i` of a new point is column `σ i` of the old one. -/
def reorder {m : ℕ} (σ : Equiv.Perm (Fin m)) (S : Set (Point m)) : Set (Point m) :=
  (fun p : Point m => toLex fun i => ofLex p (σ i)) '' S

/-- The rule does not see this change of the columns: reordering the points first, or the groups of the answer after, is
the same. -/
def Joining.Ignores {m : ℕ} (rule : Joining m) (σ : Equiv.Perm (Fin m)) : Prop :=
  ∀ S, rule (reorder σ S) = reorder σ '' rule S

/-- The point `(i, j)`. -/
def point (i j : ℤ) : Point 2 := toLex ![i, j]

/-- The points `(0, 0)`, `(1, 0)` and `(0, 1)`. Swapping the columns maps this set to itself. -/
def bend : Set (Point 2) := {point 0 0, point 1 0, point 0 1}

/-! ### Sharing the outer loops of two nests -/

/-- A trip of a nest is the list of its loop coordinates, outermost first. -/
abbrev Trip := List ℤ

/-- **Sharing the `d` outermost loops is legal.** A dependence `(x, y)` says that the trip `x` of the first nest stores a
cell that the trip `y` of the second nest loads. The shared nest runs the trips in the order of their first `d`
coordinates, and where these are equal, the first nest before the second. So the store is ahead of the load exactly when
the first `d` coordinates of `x` are at most those of `y`, in the lexicographic order. -/
def LegalToShare (dependences : List (Trip × Trip)) (d : ℕ) : Prop :=
  ∀ s ∈ dependences, s.1.take d ≤ s.2.take d

instance (dependences : List (Trip × Trip)) : DecidablePred (LegalToShare dependences) := fun _ =>
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

/-- With `d` loops shared and `more` loops left to try: share one more, and stop at the first loop where a load would come
ahead of its store. -/
def shareFrom (dependences : List (Trip × Trip)) (d : ℕ) : (more : ℕ) → ℕ
  | 0 => d
  | more + 1 => if LegalToShare dependences (d + 1) then shareFrom dependences (d + 1) more else d

end NormalForm
