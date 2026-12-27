import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Int.Order.Basic
import Mathlib.Data.List.Lex
import Mathlib.Logic.Equiv.Defs
import NormalForm.Box

/-!
# What the facts about joining and sharing speak of

The last part states a few small facts that rules of the normalizer rest on, and `Facts` proves them. This file says what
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

/-! ## What is proved -/

namespace Statement

/-! ### Facts about joining and sharing

Each backs a rule of the normalizer, and none decides it. -/

/-- **Stores that take as many trips as a box has points fill it.** Each trip passes a point of the box and stores the
cell `f` of it. No cell is stored twice, and there are as many trips as points. Then each point is passed by exactly one
trip, no two points have one cell, and the cells stored with their values are those of the box, each once.

The trips are those of all the stores together. So `f` and `g` are the same functions for every store: this is assumed,
not proved. So is that nothing loads one of the cells between the stores, which the statement does not speak of. -/
def stores_fill : Prop :=
  ∀ (T P C V : Type) (trips : List T) (box : List P) (pass : T → P) (f : P → C) (g : P → V),
    (∀ t ∈ trips, pass t ∈ box) → (trips.map fun t => f (pass t)).Nodup → trips.length = box.length →
      (∀ p ∈ box, ∃! t, t ∈ trips ∧ pass t = p) ∧ (box.map f).Nodup ∧
        (trips.map fun t => (f (pass t), g (pass t))).Perm (box.map fun p => (f p, g p))

/-- **A rule that ignores a change of the columns cannot tell a group from its image,** where that change maps the set of
points to itself. -/
def ignores_image : Prop :=
  ∀ (m : ℕ) (rule : Joining m) (σ : Equiv.Perm (Fin m)) (S : Set (Point m)), rule.Ignores σ → reorder σ S = S →
    ∀ g, g ∈ rule S ↔ reorder σ g ∈ rule S

/-- **No rule that ignores the order of the columns joins one of the two sides of the bend and not the other.** Where the
groups are of points of the bend, share no point and are boxes, it joins neither side. What is left to join is the pair
`(1, 0)`, `(0, 1)`, which the swap maps to itself. -/
def bend_sides : Prop :=
  ∀ rule : Joining 2, rule.Ignores (Equiv.swap 0 1) →
    (({point 0 0, point 1 0} ∈ rule bend ↔ {point 0 0, point 0 1} ∈ rule bend) ∧
      ((∀ g ∈ rule bend, g ⊆ bend) → (∀ g ∈ rule bend, ∀ h ∈ rule bend, ∀ p ∈ g, p ∈ h → g = h) →
        (∀ g ∈ rule bend, ∃ b : Box 2, b.Proper ∧ g = {p | p ∈ b.points}) →
          ∀ g ∈ rule bend, g.Subsingleton ∨ g = {point 1 0, point 0 1}))

/-- That pair can be joined: it is a box with the edge `(1, -1)`, and some rule that ignores the order of the columns
joins it and nothing else. So such a rule need not leave the bend as it is. -/
def bend_diagonal : Prop :=
  (∃ b : Box 2, b.Proper ∧ {point 1 0, point 0 1} = {p | p ∈ b.points}) ∧
    ∃ rule : Joining 2, rule.Ignores (Equiv.swap 0 1) ∧ rule bend = {{point 1 0, point 0 1}}

/-- Sharing no loop is legal, and where sharing `d + 1` loops is legal, so is sharing `d`. -/
def legal_outward : Prop :=
  ∀ dependences : List (Trip × Trip), LegalToShare dependences 0 ∧
    ∀ d, LegalToShare dependences (d + 1) → LegalToShare dependences d

/-- **The legal depths are `0..=D` for one `D`,** and trying one loop after another, up to the first that is not legal,
finds it. `loops` is how many loops both nests have. -/
def legal_depths : Prop :=
  ∀ (dependences : List (Trip × Trip)) (loops : ℕ), shareFrom dependences 0 loops ≤ loops ∧
    ∀ d ≤ loops, LegalToShare dependences d ↔ d ≤ shareFrom dependences 0 loops

end Statement

end NormalForm
