import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import NormalForm.Bent
import NormalForm.Box
import NormalForm.Cover
import NormalForm.Deeper
import NormalForm.Difference
import NormalForm.Digits
import NormalForm.Directions
import NormalForm.Emptied
import NormalForm.Flat
import NormalForm.Formula
import NormalForm.Normal
import NormalForm.Place
import NormalForm.Range
import NormalForm.Rules
import NormalForm.Several
import NormalForm.Share
import NormalForm.Stairs
import NormalForm.Work

/-!
# What is proved

Every lemma of the proof and the theorems, stated in full. A person reviews the three theorems at the end of this file,
with the definitions they stand on (`Opset`, `Meaning`, `Normal`). The last one, `uniqueness_by_laws`, is the one to
read first: it says in one sentence that the laws are what a normal form is unique up to.

## How the proofs are laid out

A statement here is a `def` of a proposition in the namespace `Statement`, and proves nothing. Its proof is the theorem
of the same name in the file of its step:

| File | Steps | Imports |
| --- | --- | --- |
| `Terms.lean` | 1 | this file |
| `Index.lean` | 2 | this file |
| `Roll.lean` | 3 to 5 | `Terms`, `Index` |
| `Main.lean` | the theorems | `Roll` |
| `Edges.lean` | a box has one set of edges | this file |
| `Cut.lean` | a set of points has one cut into boxes | `Edges` |
| `Merge.lean` | sharing loops has one result | this file |
| `Facts.lean` | facts about joining and sharing | `Edges` |
| `Straight.lean` | an integer expression of one loop variable has one normal form | this file |
| `OnRange.lean` | an integer function on a fixed range has one normal form | `Straight` |
| `Split.lean` | an integer expression of several loop variables: a sum of parts, and equality on a grid | `OnRange` |
| `OneToOne.lean` | when two trips pass the same arguments | this file |
| `Parts.lean` | a flat sum of parts that fit is its parts | `OneToOne` |
| `Tightest.lean` | comparisons of two coordinates: solutions, tightest bounds, tests and nests | this file |
| `InDigits.lean` | a function of one loop variable in its digits | `Split` |
| `SameCells.lean` | when two places read the same cells | `Edges` |
| `OnePlace.lean` | when two places are one | `SameCells` |
| `Tied.lean` | how a reader is tied to its writer | `SameCells` |
| `Pieces.lean` | a place with a threshold in a coordinate is its pieces, and the coarsest cut | this file |
| `ByPieces.lean` | repeated work, ties and shared loops of such a place, piece by piece | `Pieces`, `OneToOne`, `Tied` |
| `Bends.lean` | how many pieces an expression has | `Pieces` |
| `OneLoop.lean` | when sibling loops of one index map are one loop | `SameCells` |
| `OneBox.lean` | the box that a set of cells must be, read off its least cells | `OneLoop`, `OnePlace` |
| `Rows.lean` | sibling loops whose ranges read the loop around them | `OneBox`, `Tightest` |
| `Levels.lean` | guards, and ranges that read several loops | `Rows` |
| `FullParts.lean` | a nest with empty ranges, cut into full nests, and the whole rule | `Levels` |

- A proof uses a lemma of an earlier step as the theorem in the file of that step.
- A proof file adds what helper lemmas it needs, and changes no statement. A lemma that cannot be proved as it stands is
  a finding to report, with the kernel or the function that stops it.
- Every proof is complete. The build fails on a `sorry` (`Axioms.lean`).
-/

namespace NormalForm.Statement

/-! ### Step 1. A term has one spelling -/

/-- The term a tree says. -/
def term : Tree → Term
  | .cell b place => .leaf ⟨b, place⟩
  | .apply (.sum coefficients constant) groups =>
      ((coefficients.zip (ofGroups groups)).flatMap fun (q, g) => g.map fun t => .mul (.lit q) t).foldl .add (.lit constant)
  | .apply .product groups => (ofGroups groups).flatten.foldl .mul (.lit 1)
  | .apply .maximum groups =>
      match (ofGroups groups).flatten with
      | [] => .lit 0
      | t :: rest => rest.foldl .max t
  | .apply .divide groups =>
      match ofGroups groups with
      | [[s], [t]] => .div s t
      | _ => .lit 0
  | .apply (.call f) groups =>
      match ofGroups groups with
      | [[t]] => .call f t
      | _ => .lit 0
where
  ofGroups : List (List Tree) → List (List Term)
    | [] => []
    | g :: rest => ofGroup g :: ofGroups rest
  ofGroup : List Tree → List Term
    | [] => []
    | t :: rest => term t :: ofGroup rest

/-- The spelling of a term is a sum in the one spelling. -/
def spell_spelled : Prop := ∀ t : Term, (spell t).isSum ∧ Spelled (spell t)

/-- The spelling of a term says that term. -/
def spell_says : Prop := ∀ t : Term, Equal (term (spell t)) t

/-- A tree in the one spelling is the spelling of its term. -/
def spelled_fixed : Prop := ∀ t : Tree, t.isSum → Spelled t → spell (term t) = t

/-- Two terms are equal by the laws exactly where their spellings are one tree. -/
def spell_iff : Prop := ∀ s t : Term, Equal s t ↔ spell s = spell t

/-! ### Step 2. An integer has one spelling

This is the main lemma. -/

/-- The point `x` with trip `v` in loop `i`, and every loop inside that one at its first trip. -/
def cut (x : List ℕ) (i v : ℕ) : List ℕ := x.take i ++ v :: List.replicate (x.length - i - 1) 0

/-- What the points of `n` loops are, one inside the other, where every loop takes a trip whenever it runs. With a point
they hold the first point of every trip before it. -/
structure Full (n : ℕ) (points : List (List ℕ)) : Prop where
  pos : 0 < n
  some : points ≠ []
  nodup : points.Nodup
  length : ∀ x ∈ points, x.length = n
  cut : ∀ x ∈ points, ∀ i < n, ∀ v ≤ x.getD i 0, cut x i v ∈ points

/-- The points of a nest are such, and so are those of a reduction in it. -/
def full_line : Prop := ∀ trips : ℕ, 0 < trips → Full 1 (line trips)

def full_within : Prop :=
  ∀ (n : ℕ) (points : List (List ℕ)) (count : List ℕ → ℕ), Full n points → (∀ x ∈ points, 0 < count x) →
    Full (n + 1) (within points count)

/-- Two sums of parts that agree at every point are one. -/
def affine_unique : Prop :=
  ∀ (n : ℕ) (points : List (List ℕ)) (a b : Affine), Full n points → a.Fits points → b.Fits points →
    (∀ x ∈ points, a.at_ x = b.at_ x) → a = b

/-- An integer that is a sum of one function of each trip has a short spelling, whatever these functions are. -/
def affine_exists : Prop :=
  ∀ (n : ℕ) (points : List (List ℕ)) (g : ℕ → ℕ → ℤ), Full n points →
    ∃ a : Affine, a.Fits points ∧ ∀ x ∈ points, a.at_ x = ∑ i ∈ Finset.range n, g i (x.getD i 0)

/-- Every function of the points has exactly one spelling, short or long. -/
def integer_unique : Prop :=
  ∀ (n : ℕ) (points : List (List ℕ)) (f : List ℕ → ℤ), Full n points →
    ∃! i : Integer, i.Fits points ∧ ∀ x ∈ points, i.at_ points x = f x

/-- A short spelling is an index of the opset: with an index for each trip, it is one that gives the same integer. -/
def index_in_opset : Prop :=
  ∀ (points : List (List ℕ)) (a : Affine) (trips : List Index) (at_ : List (Name × ℤ)) (x : List ℕ), a.Fits points →
    (∀ i, (trips.getD i (.lit 0)).eval at_ = some (x.getD i 0 : ℤ)) → (a.index trips).eval at_ = some (a.at_ x)

/-- The position a long spelling reads, for a loop inside others: `ahead` operands stand ahead of those of the point `x`,
and `ahead` is a sum of parts that reads the position of `x`. The position in a nest is its trip. So by `index_in_opset`,
loop by loop from the nest inward, the position is an index of the opset, and a long spelling is too. -/
def position_in_opset : Prop :=
  ∀ (n : ℕ) (points : List (List ℕ)) (count : List ℕ → ℕ), Full n points → ∃ ahead : Affine,
    ahead.Fits (line points.length) ∧ ∀ x ∈ points, ∀ k < count x,
      ((within points count).idxOf (x ++ [k]) : ℤ) = ahead.at_ [points.idxOf x] + k

/-! ### Steps 3 and 4. The reductions and their ranges are fixed

A tree holds the groups, their order and how many operands each has. So how many trips a reduction takes is a function of
the point, and what is left is one expression for the operands at the points inside it. -/

/-- Two expressions that give the same tree at every point are one, the ranges of their reductions included. -/
def value_unique : Prop :=
  ∀ (v w : Value) (n : ℕ) (points : List (List ℕ)), Full n points → v.Fits points → w.Fits points →
    (∀ x ∈ points, v.at_ points x = w.at_ points x) → v = w

/-- Trees of one kind in the one spelling have an expression. -/
def value_exists : Prop :=
  ∀ (n : ℕ) (points : List (List ℕ)) (family : List ℕ → Tree), Full n points → (∀ x ∈ points, Spelled (family x)) →
    (∀ x ∈ points, ∀ y ∈ points, (family x).kind = (family y).kind) →
    ∃ v : Value, v.Fits points ∧ ∀ x ∈ points, v.at_ points x = family x

/-- An expression gives trees of one kind. So the cells of a nest are one computation. -/
def kind_fixed : Prop :=
  ∀ (v : Value) (points : List (List ℕ)), v.Fits points →
    ∀ x ∈ points, ∀ y ∈ points, (v.at_ points x).kind = (v.at_ points y).kind

/-! ### Step 5. The nests are fixed -/

/-- Two normal kernels with one table have the same nests. -/
def nests_unique : Prop :=
  ∀ F G : NormalKernel, IsNormal F → IsNormal G → F.table = G.table → F.nests = G.nests

/-- The table of a well-formed kernel is that of the nests of a normal kernel. -/
def nests_exist : Prop :=
  ∀ K : Kernel, K.WellFormed → ∃ nests : List Nest,
    IsNormal ⟨K.inputs, K.outputs, nests⟩ ∧ NormalKernel.table ⟨K.inputs, K.outputs, nests⟩ = table K

/-! ### A box has one set of edges

This stands apart: no other statement rests on it. -/

/-- **A box of points has one set of edges.** Two boxes in canonical spelling with the same points are one box: the same
corner, the same edges and the same extents. -/
def box_unique : Prop :=
  ∀ (m : ℕ) (b c : Box m), b.Proper → c.Proper → b.Canonical → c.Canonical → b.SamePoints c → b = c

/-- Every box has a canonical spelling. Its sides are those of the box, some of them walked from the other end, in
another order. -/
def box_exists : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper →
    ∃ c : Box m, c.Proper ∧ c.Canonical ∧ b.SamePoints c ∧ c.sides.Perm (b.sides.map Box.forwards)

/-! ### A set of points has one cut into boxes

`IsCut` is the rule. These stand apart as well. -/

/-- **One cut.** Every finite set of points has exactly one. -/
def cut_unique : Prop := ∀ (m : ℕ) (S : Finset (Point m)), ∃! boxes : List (Box m), IsCut S boxes

/-- The boxes of a cut share no point, and their points together are the set. -/
def cut_partition : Prop :=
  ∀ (m : ℕ) (S : Finset (Point m)) (boxes : List (Box m)), IsCut S boxes →
    boxes.Pairwise (fun b c => Disjoint b.cells c.cells) ∧ ∀ p, p ∈ S ↔ ∃ b ∈ boxes, p ∈ b.points

/-- Every piece is a box in canonical spelling, so its points have no other (`box_unique`). -/
def cut_pieces : Prop :=
  ∀ (m : ℕ) (S : Finset (Point m)) (boxes : List (Box m)), IsCut S boxes → ∀ b ∈ boxes, b.Proper ∧ b.Canonical

/-- **A box stays whole.** The cut of the points of a box is one box, the canonical spelling of that box. -/
def cut_box : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper →
    ∃ c : Box m, c.Proper ∧ c.Canonical ∧ b.SamePoints c ∧ ∀ boxes, IsCut b.cells boxes ↔ boxes = [c]

/-- The corners of a cut are in strictly rising order. -/
def cut_corners : Prop :=
  ∀ (m : ℕ) (S : Finset (Point m)) (boxes : List (Box m)), IsCut S boxes →
    boxes.Pairwise fun b c => b.corner < c.corner

/-! ### Sharing every loop has one result

This stands apart too. `Body` is a body with shared loops, over any type of keys and any type of stores. -/

/-- A step of sharing keeps the nests: none is lost, none is new, and each has the loops it had in the order it had them.
Read from right to left, splitting a shared loop gives back nests that were there. -/
def merge_nests : Prop := ∀ (κ α : Type) (F G : Body κ α), F.Merge G → F.nests.Perm G.nests

/-- Each step leaves one loop fewer, so merging ends, whatever is merged first. -/
def merge_loops : Prop := ∀ (κ α : Type) (F G : Body κ α), F.Merge G → G.loops + 1 = F.loops

/-- No step is left exactly where no two loops in the same body have one key. -/
def merge_done : Prop := ∀ (κ α : Type) (F : Body κ α), F.Shared ↔ ¬ ∃ G, F.Merge G

/-- **Any order of merging has one result.** From every body, merging reaches one in which every loop is shared, and any
two that it reaches are one up to the order of the statements in each body. -/
def merge_one_result : Prop :=
  ∀ (κ α : Type) (F : Body κ α),
    (∃ G, F.Merges G ∧ G.Shared) ∧ ∀ G H, F.Merges G → F.Merges H → G.Shared → H.Shared → G.Reordered H

/-- **The nests fix the shared body.** Two bodies in which every loop is shared, and none is empty, have the same nests
exactly when they are one up to the order of the statements in each body. A nest that is there twice counts twice. -/
def shared_unique : Prop :=
  ∀ (κ α : Type) (F G : Body κ α), F.Shared → G.Shared → F.NoEmptyLoop → G.NoEmptyLoop →
    (F.nests.Perm G.nests ↔ F.Reordered G)

/-- Every list of nests has such a body. -/
def shared_exists : Prop :=
  ∀ (κ α : Type) (nests : List (List κ × α)), ∃ F : Body κ α, F.Shared ∧ F.NoEmptyLoop ∧ F.nests.Perm nests

/-- **A relation between two nests is not enough.** Let `a` be alike `b`, and `b` alike `c`, but not `a` alike `c`. Then
`{a, b}, {c}` and `{a}, {b, c}` are two ways to share with nothing left to share, and only the first has `a` and `b`
under one loop. So "the same loop" has to be an equivalence, as equal keys are. -/
def relation_two_results : Prop :=
  ∀ (ν : Type) (alike : ν → ν → Prop), (∀ a, alike a a) → (∀ a b, alike a b → alike b a) →
    ∀ a b c, alike a b → alike b c → ¬ alike a c →
      NothingLeftToShare alike [[a, b], [c]] ∧ NothingLeftToShare alike [[a], [b, c]] ∧
        ¬ ∃ g ∈ [[a], [b, c]], a ∈ g ∧ b ∈ g

/-! ### Facts about joining and sharing

These stand apart too, and from each other. Each backs a rule of the normalizer, and none decides it. -/

/-- **A box has one set of edges, whatever the corner.** Two boxes with the same points have the same sides, up to their
order and the end each edge is walked from. Neither has to be in canonical spelling. -/
def box_sides : Prop :=
  ∀ (m : ℕ) (b c : Box m), b.Proper → c.Proper → b.SamePoints c →
    (b.sides.map Box.forwards).Perm (c.sides.map Box.forwards)

/-- The corner of a box in canonical spelling is the least of its points. -/
def box_corner : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.Canonical → b.corner ∈ b.points ∧ ∀ p ∈ b.points, b.corner ≤ p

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

/-! ### An integer expression of one loop variable has one normal form

These stand apart as well. A `Formula` is an expression of one loop variable, and no size of the loop is given. -/

/-- An index that reads no loop but `a`, and divides by no zero, is an expression of that loop's variable. So all of this
holds of such an index. The converse fails: an index has no choice in it. -/
def index_is_formula : Prop :=
  ∀ (a : Name) (i : Index), (i.eval [(a, 0)]).isSome → ∃ e : Formula, ∀ x : ℕ, i.eval [(a, x)] = some (e.eval x)

/-- **The shape.** From a threshold on, every expression is a straight line on each residue class of a period. Both
numbers are computed from the expression. -/
def formula_straight : Prop := ∀ e : Formula, Straight e.eval e.shape.past e.shape.period

/-- From a threshold on, every test is the same all along each residue class of a period. -/
def test_repeats : Prop := ∀ t : Test, Repeats t.eval t.shape.past t.shape.period

/-- **A bounded number of values decides equality.** Two functions of this shape that agree at each `x` below the greater
threshold and two common periods agree everywhere. -/
def agree_everywhere : Prop :=
  ∀ (f g : ℕ → ℤ) (s t : Shape), Straight f s.past s.period → Straight g t.past t.period →
    (∀ x < s.enough t, f x = g x) → ∀ x, f x = g x

/-- So two expressions are equal exactly when their first values are. On a range `0..n` the first values are enough as
well, where the range is longer than that. -/
def formula_by_values : Prop :=
  ∀ a b : Formula, (a.Same b ↔ ∀ x < a.shape.enough b.shape, a.eval x = b.eval x) ∧
    ∀ n, (∀ x < n, a.eval x = b.eval x) ↔ ∀ x < min n (a.shape.enough b.shape), a.eval x = b.eval x

/-- A test needs the values below the threshold and one period. -/
def test_by_values : Prop :=
  ∀ (t : Test) (holds : Bool), ((∀ x, t.eval x = holds) ↔ ∀ x < t.shape.past + t.shape.period, t.eval x = holds) ∧
    ∀ n, (∀ x < n, t.eval x = holds) ↔ ∀ x < min n (t.shape.past + t.shape.period), t.eval x = holds

/-- **Every expression has exactly one normal form.** -/
def form_exists : Prop := ∀ e : Formula, ∃! F : Form, FormOf e.eval F

/-- **Two expressions are equal exactly when their normal forms are the same.** -/
def form_unique : Prop :=
  ∀ (a b : Formula) (F G : Form), FormOf a.eval F → FormOf b.eval G → (a.Same b ↔ F = G)

/-- `Formula.form` computes it. -/
def form_computed : Prop := ∀ e : Formula, FormOf e.eval e.form

/-- **What the two numbers of a form are.** A function is straight from `past` with `period` exactly when `past` is at or
beyond the threshold of its form and `period` is a multiple of the period of its form. So every period that works from
some threshold works from the least one. -/
def form_shapes : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F →
    ∀ past period, Straight f past period ↔ 0 < period ∧ F.past ≤ past ∧ F.period ∣ period

/-- A form gives the value of its function at every `x`. -/
def form_says : Prop := ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ x, F.at_ x = f x

/-- **On a range.** Two expressions are equal on `0..n` exactly when their forms give the same values below `n`. Where `n`
is at least the greater threshold and two common periods, that is when the forms are the same. The forms are those of the
expressions with no size, so they are the same for every `n`. On a shorter range two different forms can agree. -/
def form_on_range : Prop :=
  ∀ (a b : Formula) (F G : Form), FormOf a.eval F → FormOf b.eval G → ∀ n,
    ((∀ x < n, a.eval x = b.eval x) ↔ ∀ x < n, F.at_ x = G.at_ x) ∧
      (Shape.enough ⟨F.past, F.period⟩ ⟨G.past, G.period⟩ ≤ n → ((∀ x < n, a.eval x = b.eval x) ↔ F = G))

/-- What bounds the period and the threshold: the period divides the product of the divisors, the threshold is at most
the one computed from the expression, and it is zero where the expression compares nothing. -/
def form_bounds : Prop :=
  ∀ (e : Formula) (F : Form), FormOf e.eval F →
    F.period ∣ e.divisors ∧ F.past ≤ e.shape.past ∧ (e.compares = false → F.past = 0)

/-- The normal form of a number, of the variable, of a quotient and a remainder of the variable, and of a clamp. -/
def form_lit : Prop := ∀ c : ℤ, FormOf (Formula.lit c).eval ⟨0, 1, [c, c]⟩

def form_var : Prop := FormOf Formula.var.eval ⟨0, 1, [0, 1]⟩

def form_div : Prop :=
  ∀ d : ℕ+, FormOf (Formula.var.div d).eval ⟨0, d, (List.range (2 * d)).map fun x : ℕ => (x : ℤ) / (d : ℕ)⟩

def form_mod : Prop :=
  ∀ d : ℕ+, FormOf (Formula.var.mod d).eval ⟨0, d, (List.range (2 * d)).map fun x : ℕ => (x : ℤ) % (d : ℕ)⟩

/-- `max(x - c, 0)` stores a zero for each step ahead of its threshold: `c + 2` values. -/
def form_clamp : Prop :=
  ∀ c : ℕ, FormOf (((Formula.var.sub (.lit c)).max (.lit 0))).eval ⟨c, 1, List.replicate (c + 1) 0 ++ [1]⟩

/-! ### An integer function on a fixed range has one normal form

The range is `0..n`. A statement about any function `f` holds of every `Formula`. The form with no size is the one of
`FormOf`. -/

/-- **Every function has exactly one normal form on every range** of one place or more, and none on the empty range. -/
def range_exists : Prop := ∀ f : ℕ → ℤ, (∀ F, ¬ FormOn f 0 F) ∧ ∀ n > 0, ∃! F, FormOn f n F

/-- `formOn` computes it. -/
def range_computed : Prop := ∀ (f : ℕ → ℤ), ∀ n > 0, FormOn f n (formOn f n)

/-- **Two functions are equal on a range exactly when their normal forms on it are the same.** So the form on a range is
fixed by the values there. -/
def range_unique : Prop :=
  ∀ (f g : ℕ → ℤ) (n : ℕ) (F G : Form), FormOn f n F → FormOn g n G → ((∀ x < n, f x = g x) ↔ F = G)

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

/-- A choice whose test holds all over the range has the form of its first arm there. -/
def range_choice : Prop :=
  ∀ (t : Test) (a b : Formula) (n : ℕ), (∀ x < n, t.eval x = true) →
    ∀ F, FormOn (Formula.choose t a b).eval n F ↔ FormOn a.eval n F

/-- The form on a longer range stores as many values or more. -/
def range_grows : Prop :=
  ∀ (f : ℕ → ℤ) (n m : ℕ) (F G : Form), FormOn f n F → FormOn f m G → n ≤ m → F.values.length ≤ G.values.length

/-- With one more place the form stays exactly when it gives the value there. -/
def range_next : Prop := ∀ (f : ℕ → ℤ) (n : ℕ) (F : Form), FormOn f n F → (FormOn f (n + 1) F ↔ F.at_ n = f n)

/-- A test is a function to 0 and 1, so all of this holds of it. Two tests are equal on a range exactly when their forms
there are the same, and a test holds all over the range exactly when its form there is the constant 1. -/
def range_test : Prop :=
  ∀ (p : ℕ → Bool) (n : ℕ) (F : Form), FormOn (asInteger p) n F → ((∀ x < n, p x = true) ↔ F = .constant 1) ∧
    ∀ (q : ℕ → Bool) (G : Form), FormOn (asInteger q) n G → ((∀ x < n, p x = q x) ↔ F = G)

/-! ### An integer expression of several loop variables that is a sum of one part for each has one normal form

A statement about any function `f` of a point holds of every `MultiFormula`, with a mixed comparison or without. -/

/-- With every variable but one a number, an expression is one of one variable. So all of the above holds of it. -/
def along_eval : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n) (i : Fin n) (x : Fin n → ℕ) (t : ℕ),
    (e.along i x).eval t = e.eval (Function.update x i t)

/-- **The parts are fixed.** The number is the value at the origin, and the part of a variable is read off its axis. -/
def split_unique : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (c : ℤ) (p : Fin n → ℕ → ℤ), SplitsAs f c p → c = f 0 ∧ p = part f

/-- The part of a variable is an expression of one variable, so it has a form. -/
def part_eval : Prop := ∀ (n : ℕ) (e : MultiFormula n) (i : Fin n), (e.part i).eval = part e.eval i

/-- So a function splits exactly when it is the sum of what it adds along each axis. -/
def splits_iff : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ), Splits f ↔ ∀ x, f x = f 0 + ∑ i, part f i (x i)

/-- **An expression that splits has exactly one normal form,** and one that does not split has none. -/
def split_form_exists : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n), (Splits e.eval → ∃! S, SplitFormOf e.eval S) ∧
    (¬ Splits e.eval → ∀ S, ¬ SplitFormOf e.eval S)

/-- `MultiFormula.splitForm` computes it. -/
def split_form_computed : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n), Splits e.eval → SplitFormOf e.eval e.splitForm

/-- **Two functions that split are equal exactly when their normal forms are the same.** -/
def split_form_unique : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ) (S T : SplitForm n), SplitFormOf f S → SplitFormOf g T →
    ((∀ x, f x = g x) ↔ S = T)

/-- **Two functions that split are equal exactly when they agree on the axes,** the points with one variable at most that
is not zero. -/
def split_by_axes : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ), Splits f → Splits g →
    ((∀ x, f x = g x) ↔ f 0 = g 0 ∧ ∀ i t, f (Pi.single i t) = g (Pi.single i t))

/-- For two expressions a bounded number of values on each axis is enough: the sum of the bounds, not their product. -/
def same_by_axes : Prop :=
  ∀ (n : ℕ) (a b : MultiFormula n), Splits a.eval → Splits b.eval →
    (a.Same b ↔ a.eval 0 = b.eval 0 ∧ ∀ i, ∀ t < a.enough b i, a.eval (Pi.single i t) = b.eval (Pi.single i t))

/-! ### Equality on a grid, where no comparison mixes variables -/

/-- **The shape in each variable.** Where no comparison mixes variables, an expression is straight in each variable from
one threshold with one period, whatever the values of the others. Both numbers are computed from the expression. -/
def multi_straight : Prop := ∀ (n : ℕ) (e : MultiFormula n), e.mixes = false → StraightIn e.eval e.shape

/-- **A grid of values fixes a function of this shape.** -/
def grid_fixes : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ) (s t : Fin n → Shape), StraightIn f s → StraightIn g t →
    (∀ x, (∀ i, x i < (s i).enough (t i)) → f x = g x) → ∀ x, f x = g x

/-- **So two expressions are equal exactly when they agree on a grid.** On a box of ranges the points of the grid inside
the box are enough. -/
def same_by_grid : Prop :=
  ∀ (n : ℕ) (a b : MultiFormula n), a.mixes = false → b.mixes = false →
    (a.Same b ↔ ∀ x, (∀ i, x i < a.enough b i) → a.eval x = b.eval x) ∧
      ∀ r : Fin n → ℕ, (∀ x, (∀ i, x i < r i) → a.eval x = b.eval x) ↔
        ∀ x, (∀ i, x i < min (r i) (a.enough b i)) → a.eval x = b.eval x

/-- **An expression splits exactly when it splits on its grid,** which is a box, so `box_splits_iff` decides it. -/
def splits_by_grid : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n), e.mixes = false → (Splits e.eval ↔ SplitsOn e.eval e.grid)

/-- **The limit.** `min(i, j)` mixes two variables. In neither variable does one threshold and one period serve every
value of the other, and it does not split. -/
def min_mixes : Prop :=
  let e : MultiFormula 2 := .min (.var 0) (.var 1)
  e.mixes = true ∧ (∀ i past period, ¬ ∀ x, Straight (fun t => e.eval (Function.update x i t)) past period) ∧
    ¬ Splits e.eval

/-! ### On a box of ranges

The variable `i` has the range `0..r i`. -/

/-- The parts are fixed on the box, where it has a point. -/
def box_split_unique : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) (c : ℤ) (p : Fin n → ℕ → ℤ), (∀ i, 0 < r i) →
    SplitsOnAs f r c p → c = f 0 ∧ ∀ i, ∀ t < r i, p i t = part f i t

/-- Whether a function splits on a box is a question about its values there. -/
def box_splits_iff : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ),
    SplitsOn f r ↔ ∀ x, (∀ i, x i < r i) → f x = f 0 + ∑ i, part f i (x i)

/-- **A function that splits on a box with a point has exactly one normal form there,** and one that does not split there
has none. -/
def box_form_exists : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ), (∀ i, 0 < r i) →
    (SplitsOn f r → ∃! S, SplitFormOn f r S) ∧ (¬ SplitsOn f r → ∀ S, ¬ SplitFormOn f r S)

/-- `splitFormOn` computes it. -/
def box_form_computed : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ), (∀ i, 0 < r i) → SplitsOn f r →
    SplitFormOn f r (splitFormOn f r)

/-- **Two functions that split on a box agree on it exactly when their normal forms there are the same.** -/
def box_form_unique : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) (S T : SplitForm n), SplitFormOn f r S → SplitFormOn g r T →
    ((∀ x, (∀ i, x i < r i) → f x = g x) ↔ S = T)

/-- **It settles at the form with no size,** once each range has twice as many places as the form of its part stores
values. -/
def box_form_settles : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (S : SplitForm n), SplitFormOf f S →
    ∀ r : Fin n → ℕ, (∀ i, 2 * (S.parts i).values.length ≤ r i) → SplitFormOn f r S

/-! ### When two trips pass the same arguments

These stand apart as well. `WorkRepeats` asks it of a set of trips, and `RepeatsBelow` of one coordinate. The arguments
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

/-! ### Arguments written over digits

A flat sum of parts that fit is its parts, so an argument that is one may be replaced by them. `Flat` has the words. -/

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

/-! ### Comparisons of two loop coordinates and a number

A `System` is a conjunction of constraints `x a - x b <= c` over integers, where variable 0 stands for nought. -/

/-- **When a system has a solution:** exactly when no cycle of its constraints has a negative sum. A cycle with the sum
`c` says `x a - x a <= c`. -/
def solvable_iff : Prop :=
  ∀ (n : ℕ) (S : System n), S.Solvable ↔ ¬ ∃ a, ∃ c < 0, S.Derives a a c

/-- The closure finds such a cycle: a system has a solution exactly when tightening leaves no variable with a negative
bound on itself. -/
def solvable_computed : Prop := ∀ (n : ℕ) (S : System n), S.Solvable ↔ ∀ a, 0 ≤ S.closure a a

/-- **Adding constraints up is complete.** Where there is a solution, a bound is implied exactly when a chain of
constraints gives it or a tighter one. -/
def derives_complete : Prop :=
  ∀ (n : ℕ) (S : System n), S.Solvable → ∀ a b c, S.Implies a b c ↔ ∃ d ≤ c, S.Derives a b d

/-- The solutions are the assignments within the closure, for every system. -/
def closure_bounds : Prop :=
  ∀ (n : ℕ) (S : System n) (x : Fin (n + 1) → ℤ),
    S.Solves x ↔ x 0 = 0 ∧ ∀ a b, ((x a - x b : ℤ) : WithTop ℤ) ≤ S.closure a b

/-- **No bound of the closure can be tightened.** Some solution reaches it, and where there is no bound the solutions go
past every number. -/
def closure_reached : Prop :=
  ∀ (n : ℕ) (S : System n), S.Solvable → ∀ a b,
    (∀ c : ℤ, S.closure a b = c → ∃ x, S.Solves x ∧ x a - x b = c) ∧
      (S.closure a b = ⊤ → ∀ c : ℤ, ∃ x, S.Solves x ∧ c < x a - x b)

/-- **The closure decides what a system implies.** A system with no solution implies everything. -/
def implies_iff : Prop :=
  ∀ (n : ℕ) (S : System n) (a b : Fin (n + 1)) (c : ℤ), S.Implies a b c ↔ (S.Solvable → S.closure a b ≤ c)

/-- **The closure is a normal form of the set of solutions.** Two systems that each have a solution have the same
solutions exactly when their closures are the same. -/
def closure_unique : Prop :=
  ∀ (n : ℕ) (S T : System n), S.Solvable → T.Solvable → (S.Same T ↔ S.closure = T.closure)

/-- With `none` as the form of a system that has no solution, this holds of all systems. -/
def solutions_unique : Prop :=
  ∀ (n : ℕ) (S T : System n), (S.Same T ↔ S.normal = T.normal) ∧ (S.normal = none ↔ ¬ S.Solvable)

/-- **A test is a disjunction of systems.** It is true exactly where one of `cases true` holds, and false exactly where
one of `cases false` does. -/
def test_cases : Prop :=
  ∀ (n : ℕ) (t : DifferenceTest n) (value : Bool) (x : Fin (n + 1) → ℤ),
    t.eval x = value ↔ ∃ S ∈ t.cases value, ∀ d ∈ S, d.Holds x

/-- **Deciding a test on a domain.** It has one value at every solution of the domain exactly when no system for the
other value has a solution together with the domain. -/
def test_decided : Prop :=
  ∀ (n : ℕ) (t : DifferenceTest n) (value : Bool) (domain : System n),
    t.Is value domain ↔ ∀ S ∈ t.cases !value, ¬ System.Solvable (S ++ domain)

/-- Where it is neither true all over the domain nor false all over it, it is true at some solution and false at another.
Both can be said only of a domain with no point. -/
def test_mixed : Prop :=
  ∀ (n : ℕ) (t : DifferenceTest n) (domain : System n),
    (¬ t.Is true domain ∧ ¬ t.Is false domain ↔
      (∃ x, domain.Solves x ∧ t.eval x = true) ∧ ∃ x, domain.Solves x ∧ t.eval x = false) ∧
    (t.Is true domain ∧ t.Is false domain ↔ ¬ domain.Solvable)

/-- **The points of a nest are the solutions of its ranges,** also where a range reads the loops around it. The nest sets
every coordinate. -/
def nest_points : Prop :=
  ∀ (n : ℕ) (loops : List (DifferenceLoop n)), Nested loops → (∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) →
    ∀ x, x ∈ pointsFrom 0 loops ↔ System.Solves (loops.flatMap DifferenceLoop.range) x

/-- So two nests over the same coordinates pass the same points exactly when their ranges have one normal form, whichever
loop is outside. -/
def nest_unique : Prop :=
  ∀ (n : ℕ) (loops others : List (DifferenceLoop n)), Nested loops → Nested others →
    (∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) → (∀ a, a ≠ 0 → ∃ l ∈ others, l.coordinate = a) →
      ((∀ x, x ∈ pointsFrom 0 loops ↔ x ∈ pointsFrom 0 others) ↔
        System.normal (loops.flatMap DifferenceLoop.range) = System.normal (others.flatMap DifferenceLoop.range))

/-! ### A function of one loop variable in its digits

These stand apart as well. The digits of `x` for `L` are `x / L` and `x % L` (`Digits`). A statement about any function `f`
holds of every `Formula`. -/

/-- **A line for each value of the trailing digit.** A function is straight from 0 with period `L` exactly when, in the
digits for `L`, each value of the trailing digit has its own line in the leading one. -/
def digit_lines : Prop := ∀ (f : ℕ → ℤ) (L : ℕ), Straight f 0 L ↔ LineByClass f L

/-- The same with the digits written as a quotient and a remainder. -/
def digit_lines_at : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ), LineByClass f L →
    ∀ x, f x = f (x % L) + (x / L : ℕ) * (f (L + x % L) - f (x % L))

/-- `OneSlope` is the case where the slope is the same for every value of the trailing digit. -/
def digit_slopes : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ) (s : ℤ), OneSlope f L s ↔ LineByClass f L ∧ ∀ r < L, f (L + r) - f r = s

/-- **With one slope a function is a multiple of the leading digit plus a table of the trailing one,** and only then. The
table is the function itself below `L`. -/
def digit_table : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ) (s : ℤ), OneSlope f L s ↔ 0 < L ∧ ∀ x, f x = s * (x / L : ℕ) + f (x % L)

/-- **An expression that compares nothing has one slope,** over its computed period. So `digit_table` holds of it. -/
def formula_slope : Prop := ∀ e : Formula, e.compares = false → OneSlope e.eval e.shape.period e.slope

/-- **Which digits a function needs.** It is a line for each value of the trailing digit exactly for the multiples of the
period of its form, and for none where the threshold of its form is not 0. So the least split is by that period, and it
does not depend on how the function is written. -/
def digit_least : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ L, LineByClass f L ↔ 0 < L ∧ F.past = 0 ∧ F.period ∣ L

/-- A function with one slope for some `L` has one for its least split, and then for every multiple of it. -/
def digit_least_slope : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ L s,
    OneSlope f L s ↔ 0 < L ∧ F.period ∣ L ∧ ∃ s', OneSlope f F.period s' ∧ s = (L / F.period : ℕ) * s'

/-- **A function needs no digits exactly when it is a line:** its form has threshold 0 and period 1. -/
def digit_none : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F →
    ((∃ c s : ℤ, ∀ x : ℕ, f x = c + s * x) ↔ F.past = 0 ∧ F.period = 1)

/-- The form of a line. -/
def form_line : Prop := ∀ c s : ℤ, FormOf (fun x : ℕ => c + s * x) ⟨0, 1, [c, c + s]⟩

/-- **On a whole number of periods the digits fill a box.** The numbers below `L * m` and the pairs of a leading digit below
`m` and a trailing digit below `L` correspond one to one. -/
def digit_box : Prop :=
  ∀ L m : ℕ, Set.BijOn (fromDigits L) (tripsOf ![m, L]) (Set.Iio (L * m)) ∧
    Set.InvOn (toDigits L) (fromDigits L) (tripsOf ![m, L]) (Set.Iio (L * m))

/-- **There a function with one slope splits over its two digits.** The number is its value at 0, the part of the leading
digit is the multiple `s * q`, and the part of the trailing one is the table less that number. -/
def digit_parts : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ) (s : ℤ), OneSlope f L s → ∀ m,
    SplitsOnAs (fun d => f (fromDigits L d)) ![m, L] (f 0) ![fun q => s * q, fun r => f r - f 0]

/-- With two blocks or more, no other function with a line for each value of the trailing digit splits over the two. -/
def digit_splits : Prop :=
  ∀ (f : ℕ → ℤ) (L : ℕ), LineByClass f L → ∀ m ≥ 2,
    (SplitsOn (fun d => f (fromDigits L d)) ![m, L] ↔ ∃ s, OneSlope f L s)

/-- **A limit: a choice can give two slopes.** `x % 2 <= 0 ? x : 0` is a line for each value of the digit `x % 2`. It has one
slope for no `L`, and is no sum of one part for each digit of 2. -/
def digit_choice : Prop :=
  let e : Formula := .choose (.le (.mod .var 2) (.lit 0)) .var (.lit 0)
  LineByClass e.eval 2 ∧ (∀ L s, ¬ OneSlope e.eval L s) ∧
    ∀ m ≥ 2, ¬ SplitsOn (fun d => e.eval (fromDigits 2 d)) ![m, 2]

/-- **A limit: a threshold.** `max(x - c, 0)` with `c` above 0 is a line for each value of the trailing digit for no `L`. -/
def digit_threshold : Prop :=
  ∀ c > 0, ∀ L, ¬ LineByClass (((Formula.var.sub (.lit (c : ℕ))).max (.lit 0))).eval L

/-- **A limit: a short last block.** The numbers below `L * m + k` correspond to `m` whole blocks and the first `k` places
of one more. -/
def digit_short : Prop :=
  ∀ L m k : ℕ, k ≤ L → Set.BijOn (fromDigits L) (shortLast L m k) (Set.Iio (L * m + k))

/-- With a short last block those pairs are no box, unless it is the only block or it is empty. -/
def digit_no_box : Prop :=
  ∀ L m k : ℕ, k < L → ((∃ r, shortLast L m k = tripsOf r) ↔ m = 0 ∨ k = 0)

/-- **A shift is no limit.** `(x + c) / d` with `c` below `d` is `x / d` plus a table of `x % d`: 0 below `d - c`, and 1 from
there on. -/
def digit_shift : Prop :=
  ∀ (d : ℕ+) (c : ℕ), c < d → ∀ x,
    ((Formula.var.add (.lit c)).div d).eval x = (x / d : ℕ) + if x % d < d - c then 0 else 1

/-- **Digits inside digits.** Each number `L (j + 1)` divides the one ahead of it, and splits the table below it. Then the
table below `L 0` is a sum of whole multiples of digits, plus the table below the last number. -/
def digit_chain : Prop :=
  ∀ (f : ℕ → ℤ) (k : ℕ) (L : ℕ → ℕ) (s : ℕ → ℤ), (∀ j < k, SplitsTable f (L j) (L (j + 1)) (s j)) → 0 < L 0 →
    ∀ x, f (x % L 0) = ∑ j ∈ Finset.range k, s j * (x % L j / L (j + 1) : ℕ) + f (x % L k)

/-- **The last table is fixed by the function.** Start from any `L` for which it has one slope, and split the table in any
order until it does not split again: the end is always the same. -/
def digit_last : Prop :=
  ∀ f : ℕ → ℤ, (∃ L s, OneSlope f L s) → ∃ M, LastTable f M ∧ ∀ L s, OneSlope f L s →
    SplitsDownTo f L M ∧ ∀ N, SplitsDownTo f L N → LastTable f N → N = M

/-! ### Places whose cell is a whole-number sum of the loops

These stand apart too. A `Place` is a box of trips and the cell of each trip, a number plus a whole multiple of each
coordinate. -/

/-- **A place is a way to write its cells:** where every loop takes a trip, they are the points of its box. -/
def place_box : Prop :=
  ∀ (n m : ℕ) (P : Place n m), (∀ i, 0 < P.range i) → ∀ p, p ∈ P.cells ↔ p ∈ P.box.points

/-- A place is proper exactly when every loop takes a trip and the columns of the loops with two trips or more are
linearly independent. -/
def place_proper : Prop :=
  ∀ (n m : ℕ) (P : Place n m),
    P.Proper ↔ (∀ i, 0 < P.range i) ∧ LinearIndependent ℤ fun i : {i // 2 ≤ P.range i} => P.column i

/-- A proper place reads each of its cells at one trip alone. -/
def place_injective : Prop := ∀ (n m : ℕ) (P : Place n m), P.Proper → Set.InjOn P.cell P.trips

/-- `Box.spelling` computes the canonical spelling of a proper box. -/
def box_spelling : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.spelling.Proper ∧ b.spelling.Canonical ∧ b.SamePoints b.spelling

/-- **Two proper places read the same cells exactly when their boxes have one canonical spelling.** -/
def same_cells : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m), P.Proper → Q.Proper →
    (P.cells = Q.cells ↔ P.box.spelling = Q.box.spelling)

/-- **The link between their trips.** Where two proper places read the same cells, exactly one map `e` from the trips of
the one to those of the other keeps the cell. It is one-to-one, and on the loops with two trips or more it is a renaming
`σ` with some loops reversed. The columns say which: loop `σ i` has the range of `i`, and its column or the opposite
one. -/
def same_cells_link : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m), P.Proper → Q.Proper → P.cells = Q.cells →
    ∃ e : P.trips ≃ Q.trips, (∀ x, Q.cell (e x) = P.cell x) ∧
      (∀ f : P.trips → Q.trips, (∀ x, Q.cell (f x) = P.cell x) → f = e) ∧
      ∃ (σ : {i // 2 ≤ P.range i} ≃ {j // 2 ≤ Q.range j}) (reversed : {i // 2 ≤ P.range i} → Bool), ∀ i,
        Q.range (σ i) = P.range i ∧ Q.column (σ i) = (if reversed i then -P.column i else P.column i) ∧
          ∀ x : P.trips, (e x).1 (σ i) = if reversed i then P.range i - 1 - x.1 i else x.1 i

/-- **As often.** Two places, proper or not, read the same cells equally often exactly when some one-to-one map between
their trips keeps the cell. -/
def same_reads : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m),
    P.reads = Q.reads ↔ ∃ e : P.trips ≃ Q.trips, ∀ x, Q.cell (e x) = P.cell x

/-- Where the columns are independent but for some that are zero, each cell is read as often as the loops of those columns
have trips together. -/
def reads_times : Prop :=
  ∀ (n m : ℕ) (P : Place n m), (∀ i, 0 < P.range i) → P.once.Proper →
    P.cells = P.once.cells ∧ ∀ p ∈ P.cells, P.reads.count p = P.times

/-- Two such places read the same cells equally often exactly when they read the same cells once those loops are left out,
and those loops have as many trips in both. -/
def same_reads_times : Prop :=
  ∀ (n k m : ℕ) (P : Place n m) (Q : Place k m), (∀ i, 0 < P.range i) → (∀ i, 0 < Q.range i) →
    P.once.Proper → Q.once.Proper → (P.reads = Q.reads ↔ P.once.cells = Q.once.cells ∧ P.times = Q.times)

/-! ### Boxes that together are one box

The boxes have the same sides and stand at different corners. The side that changes is written first, and the order of the
sides does not matter (`box_order`). -/

/-- The order of the sides changes neither the points nor whether the box is proper. -/
def box_order : Prop :=
  ∀ (m : ℕ) (b : Point m) (s t : List (Point m × ℕ)), s.Perm t →
    (Box.mk b s).SamePoints ⟨b, t⟩ ∧ ((Box.mk b s).Proper ↔ (Box.mk b t).Proper)

/-- **End to end.** The second box starts where the edge `v` of the first ends. The extents add. -/
def box_end_to_end : Prop :=
  ∀ (m : ℕ) (b v : Point m) (n k : ℕ) (s : List (Point m × ℕ)), (Box.mk b ((v, n) :: s)).Proper →
    (Box.mk b ((v, n + k) :: s)).Proper ∧
      (Box.mk b ((v, n + k) :: s)).MadeOf [⟨b, (v, n) :: s⟩, ⟨b + (n : ℤ) • v, (v, k) :: s⟩]

/-- **A new direction.** The step between the corners is independent of the edges. It is one more edge, of extent 2. -/
def box_new_side : Prop :=
  ∀ (m : ℕ) (b c : Point m) (s : List (Point m × ℕ)), (Box.mk b s).Proper →
    ((Box.mk b ((c - b, 2) :: s)).Proper ↔
      LinearIndependent ℤ (Fin.cons (c - b) fun i : Fin s.length => s[i].1 : Fin (s.length + 1) → Point m)) ∧
    ((Box.mk b ((c - b, 2) :: s)).Proper → (Box.mk b ((c - b, 2) :: s)).MadeOf [⟨b, s⟩, ⟨c, s⟩])

/-- **Interleaved.** The step `h` between the corners is half an edge. The edge is halved and its extent doubled. -/
def box_interleaved : Prop :=
  ∀ (m : ℕ) (b h : Point m) (n : ℕ) (s : List (Point m × ℕ)), (Box.mk b (((2 : ℤ) • h, n) :: s)).Proper →
    (Box.mk b ((h, 2 * n) :: s)).Proper ∧
      (Box.mk b ((h, 2 * n) :: s)).MadeOf [⟨b, ((2 : ℤ) • h, n) :: s⟩, ⟨b + h, ((2 : ℤ) • h, n) :: s⟩]

/-- **A row of places in a new direction.** `k` boxes, each the step `t` after the last, are one box with the side `t` by
`k`. -/
def box_row_new : Prop :=
  ∀ (m : ℕ) (b t : Point m) (k : ℕ) (s : List (Point m × ℕ)), (Box.mk b ((t, k) :: s)).Proper →
    (Box.mk b ((t, k) :: s)).MadeOf ((List.range k).map fun p : ℕ => ⟨b + (p : ℤ) • t, s⟩)

/-- **A row of places end to end.** The step is an edge times its extent, and the box is `k` times as long. -/
def box_row_end : Prop :=
  ∀ (m : ℕ) (b v : Point m) (n k : ℕ) (s : List (Point m × ℕ)), 0 < k → (Box.mk b ((v, n) :: s)).Proper →
    (Box.mk b ((v, k * n) :: s)).Proper ∧
      (Box.mk b ((v, k * n) :: s)).MadeOf
        ((List.range k).map fun p : ℕ => ⟨b + (p : ℤ) • (n : ℤ) • v, (v, n) :: s⟩)

/-- **Only these.** Two boxes with the same sides, the first proper, make up a proper box exactly when the step between
their corners is independent of the edges, or is an edge times its extent, or is half an edge. The step may be taken from
either corner. -/
def box_only : Prop :=
  ∀ (m : ℕ) (b c : Point m) (s : List (Point m × ℕ)), (Box.mk b s).Proper →
    ((∃ w : Box m, w.Proper ∧ w.MadeOf [⟨b, s⟩, ⟨c, s⟩]) ↔
      (Box.mk b ((c - b, 2) :: s)).Proper ∨ ∃ e ∈ s, c - b = (e.2 : ℤ) • e.1 ∨ b - c = (e.2 : ℤ) • e.1 ∨
        (2 : ℤ) • (c - b) = e.1 ∨ (2 : ℤ) • (b - c) = e.1)

/-- Where the two may share points there is one more way, and no other: the step is a whole multiple of an edge and no
longer than its extent. The two then overlap, touch, or are one place. -/
def box_only_union : Prop :=
  ∀ (m : ℕ) (b c : Point m) (s : List (Point m × ℕ)), (Box.mk b s).Proper →
    ((∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ (Box.mk b s).points ∨ p ∈ (Box.mk c s).points) ↔
      b = c ∨ (Box.mk b ((c - b, 2) :: s)).Proper ∨ ∃ e ∈ s, (∃ j : ℤ, |j| ≤ e.2 ∧ c - b = j • e.1) ∨
        (2 : ℤ) • (c - b) = e.1 ∨ (2 : ℤ) • (b - c) = e.1)

/-! ### A reader tied to its writer

The writer is a proper place. The reader is any place whose loops all take a trip. -/

/-- **The reader loads only cells the writer stores exactly when it is tied to it:** the writer's trip is then a
whole-number sum of the reader's trip. -/
def tie_exists : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m), writer.Proper → (∀ j, 0 < reader.range j) →
    ((∀ y ∈ reader.trips, reader.cell y ∈ writer.cells) ↔ ∃ M c, writer.Tied reader M c)

/-- **There is one tie.** `c` is fixed, and so is the column of `M` for each loop of the reader with two trips or more. A
loop of one trip reads nothing of `M`. -/
def tie_unique : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m), writer.Proper → (∀ j, 0 < reader.range j) →
    ∀ M c M' c', writer.Tied reader M c → writer.Tied reader M' c' →
      c = c' ∧ ∀ i j, 2 ≤ reader.range j → M i j = M' i j

/-- **The least and the greatest of a whole-number sum over a box** are at the trips that the signs of its factors
pick. -/
def sum_ends : Prop :=
  ∀ (k : ℕ) (a : Fin k → ℤ) (r : Fin k → ℕ), (∀ j, 0 < r j) →
    (∀ j, 0 ≤ Place.lowTrip a r j ∧ Place.lowTrip a r j < r j) ∧
    (∀ j, 0 ≤ Place.highTrip a r j ∧ Place.highTrip a r j < r j) ∧
    ∀ y : Fin k → ℤ, (∀ j, 0 ≤ y j ∧ y j < r j) →
      ∑ j, a j * Place.lowTrip a r j ≤ ∑ j, a j * y j ∧ ∑ j, a j * y j ≤ ∑ j, a j * Place.highTrip a r j

/-- **The check of a tie, with no search and no trip listed.** `M` and `c` solve the equations, and each coordinate of the
writer's trip is in its range at the two ends. -/
def tie_check : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ),
    (∀ j, 0 < reader.range j) →
    (writer.Tied reader M c ↔ writer.Solves reader M c ∧
      ∀ i, 0 ≤ Place.writerTrip M c (Place.lowTrip (M i) reader.range) i ∧
        Place.writerTrip M c (Place.highTrip (M i) reader.range) i < writer.range i)

/-- The equations have one solution at most. So `M` and `c` are solved for and not searched for. -/
def tie_solved : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m), writer.Proper →
    ∀ M c M' c', writer.Solves reader M c → writer.Solves reader M' c' →
      c = c' ∧ ∀ i j, 2 ≤ reader.range j → M i j = M' i j

/-- The writer's coordinate `i` is the reader's coordinate `j` plus `a` at every trip exactly when row `i` of `M` is that
one coordinate and `a` is the entry of `c`. With `a` zero it is **the same loop, trip to trip**. -/
def same_loop : Prop :=
  ∀ (n k m : ℕ) (reader : Place k m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (i : Fin n) (j : Fin k) (a : ℤ),
    (∀ l, 0 < reader.range l) →
    ((∀ y ∈ reader.trips, Place.writerTrip M c y i = y j + a) ↔
      c i = a ∧ ∀ l, 2 ≤ reader.range l → M i l = if l = j then 1 else 0)

/-- **The dependences are the pairs `(M y + c, y)`** where `M y + c` is a trip of the writer. For a tied reader that is
every trip `y`. The equations are enough: the reader may load other cells as well, which the writer does not store. -/
def tie_dependences : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m) M c, writer.Proper → writer.Solves reader M c →
    ∀ s, s ∈ Place.dependences writer reader ↔ ∃ y ∈ reader.trips, Place.writerTrip M c y ∈ writer.trips ∧
      s = (List.ofFn (Place.writerTrip M c y), List.ofFn y)

/-- **Sharing `d` loops is legal** where in each of them the writer's trip is the reader's own coordinate less a number
that is zero or more. Both nests have those loops. -/
def share_back : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Place k m) M c, writer.Proper → writer.Solves reader M c →
    ∀ (d : ℕ) (hn : d ≤ n) (hk : d ≤ k),
      (∀ i : Fin d, ∃ a ≥ 0, ∀ y ∈ reader.trips, Place.writerTrip M c y (i.castLE hn) = y (i.castLE hk) - a) →
        LegalToShare (Place.dependences writer reader) d

/-- **Sharing one loop is not legal** where in the first the writer's trip is the reader's coordinate plus a number above
zero, and the reader loads some cell the writer stores. So no deeper sharing is (`legal_depths`). -/
def share_ahead : Prop :=
  ∀ (n k m : ℕ) (writer : Place (n + 1) m) (reader : Place (k + 1) m) M c, writer.Proper → writer.Solves reader M c →
    (∃ y ∈ reader.trips, Place.writerTrip M c y ∈ writer.trips) →
      (∃ a > 0, ∀ y ∈ reader.trips, Place.writerTrip M c y 0 = y 0 + a) →
        ¬ LegalToShare (Place.dependences writer reader) 1

/-! ### A range cut where a function turns

`F` gives a point for each number of a range, and a cut of the range is the lengths of its pieces, in order. -/

/-- One number or two are always a line. So many cuts can have the fewest pieces, and "the longest piece, from the left" is
what makes the cut one cut. -/
def short_line : Prop := ∀ (m : ℕ) (F : ℕ → Point m) (t l : ℕ), l ≤ 2 → LineOn F t l

/-- **The coarsest cut is a cut into lines, and the only one where no piece can take the number after it.** -/
def coarsest_unique : Prop :=
  ∀ (m : ℕ) (F : ℕ → Point m) (n : ℕ) (lengths : List ℕ),
    lengths = coarsest F n ↔ InLines F n lengths ∧
      ∀ p ∈ piecesFrom 0 lengths, p.1 + p.2 < n → ¬ LineOn F p.1 (p.2 + 1)

/-- **No cut into lines has fewer pieces.** -/
def coarsest_fewest : Prop :=
  ∀ (m : ℕ) (F : ℕ → Point m) (n : ℕ) (lengths : List ℕ), InLines F n lengths →
    (coarsest F n).length ≤ lengths.length

/-- It has one piece exactly when `F` is a line all along the range. -/
def coarsest_line : Prop :=
  ∀ (m : ℕ) (F : ℕ → Point m) (n : ℕ), 0 < n → (coarsest F n = [n] ↔ LineOn F 0 n)

/-- **It reads the values below the range and nothing else.** So two ways to write a function have one cut where they agree
on the range. -/
def coarsest_values : Prop :=
  ∀ (m : ℕ) (F G : ℕ → Point m) (n : ℕ), (∀ t < n, F t = G t) → coarsest F n = coarsest G n

/-! ### A place with a threshold in a coordinate is its pieces

Each coordinate of a `Bent` place adds a function of its own to the cell. `cut` is any cut of each range into pieces on
which that function is a line, not only the coarsest. -/

/-- **A `Place` is a bent place with one piece,** where every loop takes a trip. -/
def place_one_piece : Prop :=
  ∀ (n m : ℕ) (P : Place n m), (∀ i, 0 < P.range i) →
    P.asBent.trips = P.trips ∧ (∀ x ∈ P.trips, P.asBent.cell x = P.cell x) ∧ P.asBent.coarsest = fun i => [P.range i]

/-- **The coarsest cut is fixed by the place.** Two bent places with the same ranges and the same cell at every trip have
the same coarsest cut, however their functions are written, and under any cut they have the same pieces. -/
def coarsest_fixed : Prop :=
  ∀ (n m : ℕ) (B C : Bent n m), (∀ i, 0 < B.range i) → B.range = C.range → (∀ x ∈ B.trips, B.cell x = C.cell x) →
    B.coarsest = C.coarsest ∧ ∀ cut, B.Cut cut → ∀ p ∈ piecesOf cut, B.piece p = C.piece p

/-- There are as many pieces as the product of the numbers of pieces of each coordinate. So where one coordinate bends and
each other one has one piece, they are the pieces of that coordinate. -/
def pieces_number : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut → (piecesOf cut).card = ∏ i, (cut i).length

/-- **Every trip lies in exactly one piece, and the cell there is the cell of the piece.** The trip of the piece is counted
from the first one of the piece. -/
def bent_trips : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut →
    (∀ x ∈ B.trips, ∃! p, p ∈ piecesOf cut ∧ x - first p ∈ (B.piece p).trips) ∧
      ∀ p ∈ piecesOf cut, ∀ y ∈ (B.piece p).trips, y + first p ∈ B.trips ∧ B.cell (y + first p) = (B.piece p).cell y

/-- The cells are those of the pieces together. -/
def bent_cells : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut → B.cells = (piecesOf cut).biUnion fun p => (B.piece p).cells

/-- Each cell is read as often as the pieces read it, added up. -/
def bent_reads : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut → B.reads = ∑ p ∈ piecesOf cut, (B.piece p).reads

/-! ### Repeated work, by pieces -/

/-- **Two trips pass the same arguments exactly when two trips of one piece do, or two pieces read a common cell.** -/
def bent_repeats : Prop :=
  ∀ (n m : ℕ) (B : Bent n m) (cut : Fin n → List ℕ), B.Cut cut →
    (WorkRepeats (tripsOf B.range) (entries B.cell) ↔
      (∃ p ∈ piecesOf cut, WorkRepeats (tripsOf (B.piece p).range) (entries (B.piece p).cell)) ∨
        ∃ p ∈ piecesOf cut, ∃ q ∈ piecesOf cut, p ≠ q ∧ ¬ Disjoint (B.piece p).cells (B.piece q).cells)

/-- For one piece it is the question about whole-number sums (`work_of_sums`): some step that is not zero and is shorter
than each range does not move the cell. -/
def place_repeats : Prop :=
  ∀ (n m : ℕ) (P : Place n m), WorkRepeats (tripsOf P.range) (entries P.cell) ↔
    ∃ d : Fin n → ℤ, d ≠ 0 ∧ (∀ i, |d i| < P.range i) ∧ ∑ i, d i • P.column i = 0

/-- **When two places read a common cell** that differ only in the corner and in the loop `j`, as two pieces of one bend
do: a trip `u` of `j` in the one, a trip `v` in the other, and a step along the other loops. -/
def pieces_meet : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (j : Fin n), (∀ i, i ≠ j → P.range i = Q.range i ∧ P.column i = Q.column i) →
    (¬ Disjoint P.cells Q.cells ↔ ∃ u < P.range j, ∃ v < Q.range j, ∃ d : Fin n → ℤ,
      d j = 0 ∧ (∀ i, i ≠ j → |d i| < P.range i) ∧
        P.corner + (u : ℤ) • P.column j + ∑ i, d i • P.column i = Q.corner + (v : ℤ) • Q.column j)

/-- **The other loops drop out** where each entry of the cell reads the loop `j` alone, or does not read it and is the same
at both corners. What is left is one equation in the two unknowns `u` and `v`, each below its range. -/
def pieces_meet_alone : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (j : Fin n), (∀ i, i ≠ j → P.range i = Q.range i ∧ P.column i = Q.column i) →
    (∀ i, i ≠ j → 0 < P.range i) →
    (∀ e, (∀ i, i ≠ j → P.column i e = 0) ∨ P.column j e = 0 ∧ Q.column j e = 0 ∧ P.corner e = Q.corner e) →
    (¬ Disjoint P.cells Q.cells ↔ ∃ u < P.range j, ∃ v < Q.range j,
      P.corner + (u : ℤ) • P.column j = Q.corner + (v : ℤ) • Q.column j)

/-! ### A bent reader and its writer, by pieces

The writer is a proper place. -/

/-- **A bent reader loads only cells the writer stores exactly when each of its pieces is tied to the writer.** -/
def bent_tie : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), writer.Proper → reader.Cut cut →
    ((∀ y ∈ reader.trips, reader.cell y ∈ writer.cells) ↔
      ∀ p ∈ piecesOf cut, ∃ M c, writer.Tied (reader.piece p) M c)

/-- **The writer's trip is that of the tie of the piece,** written in the reader's own coordinates: at a trip `y` that lies
in the piece `p` it is `M y + ownStart M c p`, and no other trip stores the cell. -/
def bent_tie_trip : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), writer.Proper → reader.Cut cut →
    ∀ p ∈ piecesOf cut, ∀ M c, writer.Tied (reader.piece p) M c → ∀ y, y - first p ∈ (reader.piece p).trips →
      Place.writerTrip M (ownStart M c p) y ∈ writer.trips ∧
        ∀ x ∈ writer.trips, writer.cell x = reader.cell y ↔ x = Place.writerTrip M (ownStart M c p) y

/-- **The dependences are those of the pieces,** with the trips of each piece in the reader's own coordinates. The writer is
any place here. -/
def bent_dependences : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), reader.Cut cut →
    ∀ s, s ∈ Bent.dependences writer reader ↔ ∃ p ∈ piecesOf cut, s ∈ Bent.pieceDependences writer reader p

/-- **So sharing `d` loops is legal exactly when it is legal for every piece.** -/
def bent_share : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) (cut : Fin k → List ℕ), reader.Cut cut →
    ∀ d, LegalToShare (Bent.dependences writer reader) d ↔
      ∀ p ∈ piecesOf cut, LegalToShare (Bent.pieceDependences writer reader p) d

/-- The dependences of one piece from its equations, as `tie_dependences`: the pairs `(M y + ownStart M c p, y)` where `y`
lies in the piece. -/
def piece_dependences : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) p M c, writer.Proper → writer.Solves (reader.piece p) M c →
    ∀ s, s ∈ Bent.pieceDependences writer reader p ↔ ∃ y, y - first p ∈ (reader.piece p).trips ∧
      Place.writerTrip M (ownStart M c p) y ∈ writer.trips ∧
        s = (List.ofFn (Place.writerTrip M (ownStart M c p) y), List.ofFn y)

/-- Sharing `d` loops is legal for a piece where at the trips of the piece the writer's trip is, in each of the `d` loops,
the reader's own coordinate less a number that is zero or more. The number may differ from piece to piece. -/
def piece_share_back : Prop :=
  ∀ (n k m : ℕ) (writer : Place n m) (reader : Bent k m) p M c, writer.Proper → writer.Solves (reader.piece p) M c →
    ∀ (d : ℕ) (hn : d ≤ n) (hk : d ≤ k),
      (∀ i : Fin d, ∃ a ≥ 0, ∀ y, y - first p ∈ (reader.piece p).trips →
        Place.writerTrip M (ownStart M c p) y (i.castLE hn) = y (i.castLE hk) - a) →
          LegalToShare (Bent.pieceDependences writer reader p) d

/-- **One trip that loads a cell stored further ahead is enough:** where at some trip of some piece the writer's trip is
past the reader's in the first loop, sharing that loop is not legal. -/
def bent_share_ahead : Prop :=
  ∀ (n k m : ℕ) (writer : Place (n + 1) m) (reader : Bent (k + 1) m) (cut : Fin (k + 1) → List ℕ),
    writer.Proper → reader.Cut cut → ∀ p ∈ piecesOf cut, ∀ M c, writer.Solves (reader.piece p) M c →
      ∀ y, y - first p ∈ (reader.piece p).trips → Place.writerTrip M (ownStart M c p) y ∈ writer.trips →
        y 0 < Place.writerTrip M (ownStart M c p) y 0 → ¬ LegalToShare (Bent.dependences writer reader) 1

/-! ### How many pieces an expression has -/

/-- **One more than the comparisons, at the most,** where the expressions have no quotient and no remainder, and no
comparison stands inside a side of another. The comparisons of all entries of the cell count together. -/
def pieces_of_expressions : Prop :=
  ∀ (k m : ℕ) (f : Fin k → Fin m → Formula) (i : Fin k) (n : ℕ), (∀ e, (f i e).plain = true) →
    (coarsest (partsOf f i) n).length ≤ ∑ e, (f i e).comparisons + 1

/-- `max(x - c, 0)`, `min(x, c)` and `x <= c ? a * x + b : d` have two pieces at the most, on every range. So has
`s <= t ? a : b` where none of the four holds a comparison, a quotient or a remainder. -/
def threshold_pieces : Prop :=
  ∀ n : ℕ,
    let few (e : Formula) := (coarsest (partsOf (fun (_ : Fin 1) (_ : Fin 1) => e) 0) n).length ≤ 2
    (∀ c : ℤ, few (.max (.sub .var (.lit c)) (.lit 0))) ∧ (∀ c : ℤ, few (.min .var (.lit c))) ∧
      (∀ a b c d : ℤ, few (.choose (.le .var (.lit c)) (.add (.mul a .var) (.lit b)) (.lit d))) ∧
        ∀ s t a b : Formula, (∀ e ∈ [s, t, a, b], e.plain = true ∧ e.compares = false) → few (.choose (.le s t) a b)

/-! ### Sibling loops of one index map

These stand apart too. The parts are finite sets of trips of one index map (`Cover`). Any number of them is asked at
once. -/

/-- **The count.** Parts inside `whole`, no two with a common point, are together `whole` where they have as many points
as it has. `stores_fill` is this fact for parts of one point each, the point that a trip passes. -/
def cover_count : Prop :=
  ∀ (α : Type) [DecidableEq α] (whole : Finset α) (parts : List (Finset α)),
    (∀ part ∈ parts, part ⊆ whole) → parts.Pairwise Disjoint → countOf parts = whole.card → together parts = whole

/-- Parts that together are `whole` have at least as many points as it has. They have exactly as many when no two share
a point, and only then. So neither half of the rule does the work of the other. -/
def cover_count_apart : Prop :=
  ∀ (α : Type) [DecidableEq α] (whole : Finset α) (parts : List (Finset α)), together parts = whole →
    whole.card ≤ countOf parts ∧ (countOf parts = whole.card ↔ parts.Pairwise Disjoint)

/-- The cover holds every part, and every box of trips that holds every part holds the cover. -/
def cover_around : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin n → ℤ))), (∀ part ∈ parts, part ⊆ cover parts) ∧
    ∀ lo hi, (∀ part ∈ parts, part ⊆ tripBox lo hi) → cover parts ⊆ tripBox lo hi

/-- **The cover is the only candidate.** Where the parts together are a box of trips, that box is their cover. -/
def cover_only : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin n → ℤ))) (lo hi : Fin n → ℤ),
    together parts = tripBox lo hi → cover parts = tripBox lo hi

/-- **The count judges.** Parts of which no two share a trip are together a box of trips exactly when they have as many
trips as their cover. The rule never says yes wrongly, and never says no to parts that are a box along the loops. -/
def cover_judges : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin n → ℤ))), parts.Pairwise Disjoint →
    ((∃ lo hi, together parts = tripBox lo hi) ↔ countOf parts = (cover parts).card)

/-- **The order of the parts changes nothing,** neither the cover nor the answer. -/
def cover_order : Prop :=
  ∀ (n : ℕ) (parts others : List (Finset (Fin n → ℤ))), parts.Perm others →
    cover parts = cover others ∧ (FillCover parts ↔ FillCover others)

/-- **Nor does grouping them.** Join each group into one part, whatever its shape, and ask of the groups: the cover is
that of all the parts. The answer is too, where no two parts share a trip. This has to be said, since a part joined
with itself is that part. A group need not be a box, and there may be no two parts that are one together
(`Examples`). -/
def cover_groups : Prop :=
  ∀ (n : ℕ) (groups : List (List (Finset (Fin n → ℤ)))),
    cover (groups.map together) = cover groups.flatten ∧
      (groups.flatten.Pairwise Disjoint → (FillCover (groups.map together) ↔ FillCover groups.flatten))

/-- **From trips to cells.** Where the columns are independent, two sets of trips share a trip exactly when they share a
cell, and a set of trips has as many cells as trips. -/
def cover_cells : Prop :=
  ∀ (n m : ℕ) (P : Place n m), LinearIndependent ℤ P.column → ∀ S T : Finset (Fin n → ℤ),
    (Disjoint S T ↔ Disjoint (S.image P.cell) (T.image P.cell)) ∧ (S.image P.cell).card = S.card

/-- **The one loop, written.** It is `P.over parts`: its trip `x` stands at the cell of the trip `x` past the least trip
of the cover, so its cells are those of the cover. It is proper where the columns are independent and some part has a
trip. -/
def cover_place : Prop :=
  ∀ (n m : ℕ) (P : Place n m) (parts : List (Finset (Fin n → ℤ))),
    (∀ x, (P.over parts).cell x = P.cell (lowest (together parts) + x)) ∧
      (P.over parts).cells = (cover parts).image P.cell ∧
        (LinearIndependent ℤ P.column → (together parts).Nonempty → (P.over parts).Proper)

/-- **Sibling loops of one index map are one loop exactly when the count says so.** The columns are independent, and no
two parts share a cell. For stores that is given, since a kernel stores each cell once. Then the parts touch the cells
of the one loop, all of them and no other, exactly when they have as many trips as their cover. -/
def cover_one_loop : Prop :=
  ∀ (n m : ℕ) (P : Place n m) (parts : List (Finset (Fin n → ℤ))), LinearIndependent ℤ P.column →
    (parts.Pairwise fun S T => Disjoint (S.image P.cell) (T.image P.cell)) →
      ((together parts).image P.cell = (P.over parts).cells ↔ countOf parts = (cover parts).card)

/-- **Two corners, one map.** Two places with the same columns are the same map over trips shifted by `k` exactly when
their corners differ by that whole-number sum of the columns. -/
def one_map : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (k : Fin n → ℤ), Q.column = P.column →
    ((∀ x, Q.cell x = P.cell (x + k)) ↔ Q.corner = P.corner + ∑ i, k i • P.column i)

/-- With independent columns there is one such shift at most, and a single trip shows it. -/
def one_map_shift : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m), LinearIndependent ℤ P.column → ∀ (x y k l : Fin n → ℤ), Q.column = P.column →
    Q.cell x = P.cell (x + k) → Q.cell y = P.cell (y + l) → k = l

/-- **A part written with its own corner is a set of trips of the first map.** Any set of trips of `Q` is that set moved
by `k`, and the box that `Q` itself runs over starts at `k`. -/
def one_map_part : Prop :=
  ∀ (n m : ℕ) (P Q : Place n m) (k : Fin n → ℤ), Q.column = P.column →
    Q.corner = P.corner + ∑ i, k i • P.column i →
      (∀ S : Finset (Fin n → ℤ), S.image Q.cell = (S.image (· + k)).image P.cell) ∧
        Q.cells = (tripBox k fun i => k i + Q.range i).image P.cell

/-! What the ranges say, with no trip listed. -/

/-- Two boxes of trips share a trip exactly when their ranges overlap in every coordinate. -/
def trip_boxes_meet : Prop :=
  ∀ (n : ℕ) (a b c d : Fin n → ℤ),
    ¬ Disjoint (tripBox a b) (tripBox c d) ↔ ∀ i, max (a i) (c i) < min (b i) (d i)

/-- A box has as many trips as the product of its ranges. A range whose end is not past its start is empty. -/
def trip_box_count : Prop := ∀ (n : ℕ) (lo hi : Fin n → ℤ), (tripBox lo hi).card = ∏ i, (hi i - lo i).toNat

/-- The ends of a box with a trip are the ones it is written with, and those of two sets together are the lesser start
and the greater end. So the cover of boxes is read off their ends. -/
def trip_ends : Prop :=
  ∀ (n : ℕ), (∀ lo hi : Fin n → ℤ, (tripBox lo hi).Nonempty → lowest (tripBox lo hi) = lo ∧ past (tripBox lo hi) = hi) ∧
    ∀ S T : Finset (Fin n → ℤ), S.Nonempty → T.Nonempty → ∀ i,
      lowest (S ∪ T) i = min (lowest S i) (lowest T i) ∧ past (S ∪ T) i = max (past S i) (past T i)

/-- **A range that reads the loops around it** has the sum of its lengths as its count. Where the end is never before the
start, the length is their difference. -/
def inner_count : Prop :=
  ∀ (n : ℕ) (outer : Finset (Fin n → ℤ)) (lo hi : (Fin n → ℤ) → ℤ),
    (withInner outer lo hi).card = ∑ x ∈ outer, (hi x - lo x).toNat ∧
      ((∀ x ∈ outer, lo x ≤ hi x) → ((withInner outer lo hi).card : ℤ) = ∑ x ∈ outer, (hi x - lo x))

/-- The triangle `for i in 0..n: for j in 0..i + 1` has `n * (n + 1) / 2` trips. -/
def triangle_count : Prop :=
  ∀ n : ℕ, (withInner (tripBox ![0] ![(n : ℤ)]) (fun _ => 0) fun x => x 0 + 1).card = n * (n + 1) / 2

/-! ### The box that a set of cells must be

These stand apart too. The cells are any finite list of points, and the rule reads it as a set. `nestOf` is the one nest
it gives for them (`Directions`). -/

/-- **A step leads out of independent directions** exactly when no multiple of it but zero is a whole-number sum of
them. -/
def leads_out : Prop :=
  ∀ (m : ℕ) (V : List (Point m)) (w : Point m), LinearIndependent ℤ V.get →
    (LeadsOut V w ↔ ∀ c : ℤ, c • w ∈ Submodule.span ℤ {v | v ∈ V} → c = 0)

/-- **The next edge of a box is its least cell outside.** In the canonical spelling, take the corner and the
whole-number sums of the first edges. The least point outside them is the corner plus the next edge. -/
def next_edge : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.Canonical → ∀ (s t : List (Point m × ℕ)) x, b.sides = s ++ x :: t →
    IsLeast {p | p ∈ b.points ∧ p - b.corner ∉ Submodule.span ℤ {v | v ∈ s.map (·.1)}} (b.corner + x.1)

/-- **So the directions are the edges.** For the points of a proper box the rule finds the corner and the edges of the
canonical spelling, in its order. -/
def directions_of_box : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper →
    leastCell b.points = b.spelling.corner ∧
      directions b.points b.spelling.corner m [] = b.spelling.sides.map (·.1)

/-- The rule reads a set: neither the order of the cells nor a cell listed twice changes the nest. -/
def nest_of_set : Prop :=
  ∀ (m : ℕ) (cells others : List (Point m)), (∀ p, p ∈ cells ↔ p ∈ others) →
    (⟨_, nestOf cells⟩ : Σ k, Place k m) = ⟨_, nestOf others⟩

/-- Whatever the cells are, the nest is a proper place, and its box is in canonical spelling. -/
def nest_proper : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)), (nestOf cells).Proper ∧ (nestOf cells).box.Canonical

/-- What `Place.Reaches` computes is whether the nest has the cell. -/
def nest_reaches : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)) (p : Point m), (nestOf cells).Reaches p ↔ p ∈ (nestOf cells).cells

/-- **It finds the box whenever there is one:** if the cells are the points of a proper box, the nest is the canonical
spelling of that box. -/
def nest_finds : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)) (b : Box m), b.Proper → (∀ p, p ∈ b.points ↔ p ∈ cells) →
    (nestOf cells).box = b.spelling

/-- **One candidate decides.** The cells are the points of some proper box exactly when they are those of the nest. -/
def nest_decides : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)),
    (∃ b : Box m, b.Proper ∧ ∀ p, p ∈ b.points ↔ p ∈ cells) ↔ ∀ p, p ∈ (nestOf cells).cells ↔ p ∈ cells

/-- **With the count.** Where the nest reaches every cell, it has no other exactly when it has as many trips as there are
cells. That it reaches them has to be asked: the cells 0, 2 and 5 give the nest 0, 2, 4, which has as many. -/
def nest_count : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)), cells.Nodup → (∀ p ∈ cells, (nestOf cells).Reaches p) →
    ((∀ p, p ∈ (nestOf cells).cells ↔ p ∈ cells) ↔ cells.length = ∏ i, (nestOf cells).range i)

/-- **Find the directions, change to their coordinates, and ask whether the parts fill their cover.** The parts are any
finite sets whose cells the nest reaches. The multiples that their cells take make each a set of trips of the nest. The
cover of those trips is all trips of the nest, and the one loop over them is the nest itself. They fill it exactly when
the parts share no cell and are together its cells. -/
def nest_fill_cover : Prop :=
  ∀ (m : ℕ) (cells : List (Point m)) (parts : List (Finset (Point m))), cells ≠ [] →
    (∀ p, p ∈ cells ↔ ∃ S ∈ parts, p ∈ S) → (∀ p ∈ cells, (nestOf cells).Reaches p) →
      let P := nestOf cells
      let trips := parts.map fun S => S.image fun p => multiples P.column (p - P.corner)
      (trips.map fun T => T.image P.cell) = parts ∧ cover trips = P.trips ∧ P.over trips = P ∧
        (FillCover trips ↔ parts.Pairwise Disjoint ∧ ∀ p, p ∈ P.cells ↔ p ∈ cells)

/-! For parts that are boxes, no cell is listed. -/

/-- A proper box has as many cells as the product of its extents, each listed once. -/
def box_count : Prop := ∀ (m : ℕ) (b : Box m), b.Proper → b.points.Nodup ∧ b.points.length = b.count

/-- **The least cell of a box outside a corner `c` and whole-number sums `K`** is its own corner where that is outside.
Where it is not, it is its corner plus its least edge that is not in `K`, and no cell is outside where every edge is. -/
def box_least_outside : Prop :=
  ∀ (m : ℕ) (b : Box m), b.Proper → b.Canonical → ∀ (c : Point m) (K : Submodule ℤ (Point m)),
    let outside := {p | p ∈ b.points ∧ p - c ∉ K}
    (b.corner - c ∉ K → IsLeast outside b.corner) ∧
      (b.corner - c ∈ K →
        (∀ x ∈ b.sides, x.1 ∉ K → (∀ y ∈ b.sides, y.1 ∉ K → x.1 ≤ y.1) → IsLeast outside (b.corner + x.1)) ∧
          ((∀ x ∈ b.sides, x.1 ∈ K) → outside = ∅))

/-- **The marks of the parts are enough.** The rule gives the same nest for them as for all cells of the parts, and the
nest reaches every cell where it reaches the marks. -/
def marks_enough : Prop :=
  ∀ (m : ℕ) (parts : List (Box m)), (∀ b ∈ parts, b.Proper) →
    (⟨_, nestOfParts parts⟩ : Σ k, Place k m) = ⟨_, nestOf (parts.flatMap Box.points)⟩ ∧
      ((∀ p ∈ parts.flatMap Box.marks, (nestOfParts parts).Reaches p) ↔
        ∀ p ∈ parts.flatMap Box.points, (nestOfParts parts).Reaches p)

/-- **Parts that are boxes are together a box exactly when the rule says so.** The parts are proper boxes and no two share
a cell. `AreOneNest` is decided from the marks and the extents. -/
def one_nest : Prop :=
  ∀ (m : ℕ) (parts : List (Box m)), (∀ b ∈ parts, b.Proper) →
    (parts.Pairwise fun b c => ∀ p ∈ b.points, p ∉ c.points) →
      ((∃ w : Box m, w.Proper ∧ w.MadeOf parts) ↔ AreOneNest parts)

/-- **And then the one nest is that box,** in its canonical spelling. -/
def one_nest_is : Prop :=
  ∀ (m : ℕ) (parts : List (Box m)) (w : Box m), (∀ b ∈ parts, b.Proper) → w.Proper → w.MadeOf parts →
    (nestOfParts parts).box = w.spelling

/-! ### Sibling loops whose ranges read the loop around them

These stand apart too. A part is `for i in lowest..past: for j in start..stop`, where `start` and `stop` are each a whole
multiple of `i` plus a number (`Stairs`). The multiples are any whole numbers, and the start and the stop may cross. -/

/-- **The rows that have a trip are a range,** which `Stairs.rows` computes. -/
def stairs_rows : Prop := ∀ (S : Stairs) (i : ℤ), (S.rows.1 ≤ i ∧ i < S.rows.2) ↔ ∃ x ∈ S.trips, x 0 = i

/-- **The ends of a part** are read in the first row that has a trip and in the last one. -/
def stairs_ends : Prop :=
  ∀ S : Stairs, S.rows.1 < S.rows.2 →
    lowest S.trips = ![S.rows.1, min (S.start.at S.rows.1) (S.start.at (S.rows.2 - 1))] ∧
      past S.trips = ![S.rows.2, max (S.stop.at S.rows.1) (S.stop.at (S.rows.2 - 1))]

/-- **The count is a formula,** also where the start and the stop cross. -/
def stairs_count : Prop := ∀ S : Stairs, S.trips.card = S.count

/-- **The start and the stop never cross** exactly when they do not at the two ends of the outer range. The formula is
then one of the ranges as they are written. -/
def stairs_never_cross : Prop :=
  ∀ S : Stairs, S.first < S.past →
    ((∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) ↔
      S.start.at S.first ≤ S.stop.at S.first ∧ S.start.at (S.past - 1) ≤ S.stop.at (S.past - 1)) ∧
    ((∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) → (S.trips.card : ℤ) =
      S.length.times * ((S.first + S.past - 1) * (S.past - S.first) / 2) + S.length.plus * (S.past - S.first))

/-- **Two parts share a trip** exactly when `Stairs.Meets` says so: four divisions at most, and one comparison. -/
def stairs_meet : Prop := ∀ S T : Stairs, ¬ Disjoint S.trips T.trips ↔ S.Meets T

/-- **Nests of any depth whose ranges are comparisons** share a point exactly when their constraints together have a
solution, which the closure tells. -/
def nests_meet : Prop :=
  ∀ (n : ℕ) (loops others : List (DifferenceLoop n)), Nested loops → Nested others →
    (∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) → (∀ a, a ≠ 0 → ∃ l ∈ others, l.coordinate = a) →
      ((∃ x, x ∈ pointsFrom 0 loops ∧ x ∈ pointsFrom 0 others) ↔
        ∀ a, 0 ≤ System.closure ((loops ++ others).flatMap DifferenceLoop.range) a a)

/-- A part whose multiples are 0 or 1 is such a nest, -/
def stairs_loops : Prop :=
  ∀ S : Stairs, (∀ e ∈ [S.start, S.stop], e.times = 0 ∨ e.times = 1) →
    Nested S.loops ∧ (∀ a, a ≠ 0 → ∃ l ∈ S.loops, l.coordinate = a) ∧
      ∀ x, x ∈ S.trips ↔ (Fin.cons 0 x : Fin 3 → ℤ) ∈ pointsFrom 0 S.loops

/-- so the closure and the divisions give one answer for two of them. -/
def stairs_comparisons : Prop :=
  ∀ S T : Stairs, (∀ e ∈ [S.start, S.stop, T.start, T.stop], e.times = 0 ∨ e.times = 1) →
    (S.Meets T ↔ ∀ a, 0 ≤ System.closure ((S.loops ++ T.loops).flatMap DifferenceLoop.range) a a)

/-- **Together a box.** The rule of `FillCover` for such parts, with no trip listed: no two meet, and the formulas add up
to the count of the box around the corners. -/
def stairs_box : Prop :=
  ∀ parts : List Stairs, FillCover (parts.map Stairs.trips) ↔
    parts.Pairwise (fun S T => ¬ S.Meets T) ∧ (parts.map Stairs.count).sum =
      ∏ i, (past (Stairs.cornersOf parts) i - lowest (Stairs.cornersOf parts) i).toNat

/-- **Together one part with stairs.** The parts are one, and no two share a trip, exactly when `Stairs.Fill` says so.
It lists no trip and no row: it reads the corners, and the ends of two rows. -/
def stairs_fill : Prop :=
  ∀ parts : List Stairs, Stairs.Fill parts ↔ (parts.map Stairs.trips).Pairwise Disjoint ∧
    ∃ W : Stairs, W.trips = together (parts.map Stairs.trips)

/-- **It finds the one part whenever there is one,** also where parts share trips. So there is no other to try. -/
def stairs_around : Prop :=
  ∀ (parts : List Stairs) (W : Stairs), W.trips = together (parts.map Stairs.trips) →
    (Stairs.around parts).trips = together (parts.map Stairs.trips)

/-- **A box is the case where neither end reads the outer loop.** So the rule for boxes is this rule and two
comparisons. -/
def stairs_fill_box : Prop :=
  ∀ parts : List Stairs, FillCover (parts.map Stairs.trips) ↔
    Stairs.Fill parts ∧ (Stairs.around parts).start.times = 0 ∧ (Stairs.around parts).stop.times = 0

/-- Two ways that two parts are one: end to end along the outer loop with the same start and stop, and side by side in
each row, where the stop of the one is the start of the other. -/
def stairs_join : Prop :=
  ∀ S T : Stairs,
    (S.past = T.first → S.start = T.start → S.stop = T.stop → S.first ≤ S.past → T.first ≤ T.past →
      S.trips ∪ T.trips = (Stairs.mk S.first T.past S.start S.stop).trips) ∧
    (S.first = T.first → S.past = T.past → S.stop = T.start →
      (∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) →
      (∀ i, T.first ≤ i → i < T.past → T.start.at i ≤ T.stop.at i) →
        S.trips ∪ T.trips = (Stairs.mk S.first S.past S.start T.stop).trips)

/-- **The cover row by row** holds every part and is inside the box around them. The parts are any sets of trips, under
any number of outer loops. -/
def row_cover_around : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin (n + 1) → ℤ))),
    (∀ part ∈ parts, part ⊆ rowCover parts) ∧ rowCover parts ⊆ cover parts

/-- **The count judges it too.** Parts of which no two share a trip are their cover row by row exactly when they have as
many trips. -/
def row_cover_count : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin (n + 1) → ℤ))), parts.Pairwise Disjoint →
    (together parts = rowCover parts ↔ countOf parts = (rowCover parts).card)

/-- **There is no other to try:** parts that together are one innermost loop, whatever its range reads and whatever the
trips around it are, are their cover row by row. -/
def row_cover_only : Prop :=
  ∀ (n : ℕ) (parts : List (Finset (Fin (n + 1) → ℤ))) (outer : Finset (Fin n → ℤ)) (lo hi : (Fin n → ℤ) → ℤ),
    together parts = withInner outer lo hi → rowCover parts = together parts

/-- **When that cover is one part with stairs,** for one outer loop: the rows that have a trip are a range, and the least
start and the greatest stop are each one line on it. The first of these has to be asked: the rows 0 and 2 have none
between them. -/
def row_cover_stairs : Prop :=
  ∀ parts : List (Finset (Fin 2 → ℤ)), (∃ W : Stairs, W.trips = rowCover parts) ↔
    ∃ W : Stairs, outerTrips (together parts) = tripBox ![W.first] ![W.past] ∧ ∀ x ∈ outerTrips (together parts),
      lowest (rowAt (together parts) x) 1 = W.start.at (x 0) ∧ past (rowAt (together parts) x) 1 = W.stop.at (x 0)

/-- **Loops that are the same in every part and that no range reads can be left out.** A trip is a pair here, and
`shared` are the trips of those loops. -/
def shared_loops : Prop :=
  ∀ (α β : Type) [DecidableEq α] [DecidableEq β] (shared : Finset α) (parts : List (Finset β)), shared.Nonempty →
    together (parts.map (shared ×ˢ ·)) = shared ×ˢ together parts ∧
      ((parts.map (shared ×ˢ ·)).Pairwise Disjoint ↔ parts.Pairwise Disjoint)

/-- **The marks of a part with stairs are enough** for the box in any direction (`marks_enough` is this for boxes). The
nest of the marks is the nest of all the cells, and it reaches all of them where it reaches the marks. The parts may be
boxes, and parts with stairs under any places of two loops. -/
def stairs_marks : Prop :=
  ∀ (m : ℕ) (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)) (cells : List (Point m)),
    (∀ b ∈ boxes, b.Proper) → (∀ p, p ∈ cells ↔ p ∈ together (cellsOf boxes parts)) →
      (⟨_, nestOf (marksOf boxes parts)⟩ : Σ k, Place k m) = ⟨_, nestOf cells⟩ ∧
        ((∀ p ∈ marksOf boxes parts, (nestOf (marksOf boxes parts)).Reaches p) ↔
          ∀ p ∈ cells, (nestOf (marksOf boxes parts)).Reaches p)

/-- **Such parts are together a box exactly when the rule says so.** No two share a cell, and the two columns of a part
with stairs are independent. -/
def stairs_one_nest : Prop :=
  ∀ (m : ℕ) (boxes : List (Box m)) (parts : List (Place 2 m × Stairs)),
    (∀ b ∈ boxes, b.Proper) → (∀ a ∈ parts, LinearIndependent ℤ a.1.column) →
      (cellsOf boxes parts).Pairwise Disjoint →
        ((∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ together (cellsOf boxes parts)) ↔ AreOneNestToo boxes parts)

/-! ### Guards, and ranges that read several loops

A guard compares a whole-number sum of the two coordinates of a part with a number (`Guard`). A nest here is of any depth,
and the start and the stop of each loop are whole-number sums of all the coordinates around it (`Loops`). -/

/-- **A guard is more parts.** Where its multiple of the inner coordinate is 0, 1 or -1, the part under it is one or two
parts with stairs, no two sharing a trip. -/
def guard_parts : Prop :=
  ∀ (S : Stairs) (g : Guard), g.j = 0 ∨ g.j = 1 ∨ g.j = -1 →
    ((S.under g).map Stairs.trips).Pairwise Disjoint ∧
      ∀ x, x ∈ together ((S.under g).map Stairs.trips) ↔ S.Has x ∧ g.Holds x

/-- So is a part under any number of guards. -/
def guards_parts : Prop :=
  ∀ (S : Stairs) (guards : List Guard), (∀ g ∈ guards, g.j = 0 ∨ g.j = 1 ∨ g.j = -1) →
    ((S.underAll guards).map Stairs.trips).Pairwise Disjoint ∧
      ∀ x, x ∈ together ((S.underAll guards).map Stairs.trips) ↔ S.Has x ∧ ∀ g ∈ guards, g.Holds x

/-- **A whole-number sum is greatest over a full nest at one trip,** which `Loops.far` finds with no other listed. -/
def loops_far : Prop :=
  ∀ (n : ℕ) (L : Loops n) (g : WholeSum n), L.Full → L.far g ∈ L.trips ∧ ∀ x ∈ L.trips, g.at x ≤ g.at (L.far g)

/-- So the ends of each coordinate are read at two trips, -/
def loops_ends : Prop :=
  ∀ (n : ℕ) (L : Loops n) (i : Fin n), L.Full →
    lowest L.trips i = L.far ⟨fun j => -(WholeSum.coordinate i).times j, 0⟩ i ∧
      past L.trips i = L.far (WholeSum.coordinate i) i + 1

/-- and whether every range has `least` trips or more is read at one: with 0 that no start is past its stop, and with 1
that the nest is full. -/
def loops_long : Prop :=
  ∀ (n : ℕ) (L : Loops n) (start stop : WholeSum n) (least : ℤ), L.Full →
    ((∀ x ∈ L.trips, start.at x + least ≤ stop.at x) ↔
      start.at (L.far (start.less stop)) + least ≤ stop.at (L.far (start.less stop)))

/-- **Outer loops that are a box** are such a nest, and the signs of the multiples say where a sum is greatest. -/
def loops_box : Prop :=
  ∀ (n : ℕ) (lo hi : Fin n → ℤ), (Loops.box lo hi).trips = tripBox lo hi ∧
    ((∀ i, lo i < hi i) → (Loops.box lo hi).Full) ∧
      ∀ (g : WholeSum n) (i : Fin n), (Loops.box lo hi).far g i = if 0 ≤ g.times i then hi i - 1 else lo i

/-- **The count of a range that reads all loops of a box,** where its start is never past its stop. The length of the range
is a number plus a multiple of each coordinate. The count is the number times the trips of the box, and for each
coordinate its multiple times the sum of its range times the trips of the other loops. -/
def box_inner_count : Prop :=
  ∀ (n : ℕ) (lo hi : Fin n → ℤ) (start stop : WholeSum n), (∀ i, lo i ≤ hi i) →
    (∀ x ∈ tripBox lo hi, start.at x ≤ stop.at x) →
      ((withInner (tripBox lo hi) start.at stop.at).card : ℤ) =
        (stop.less start).plus * ∏ i, (hi i - lo i) + ∑ i, (stop.less start).times i *
          ((lo i + hi i - 1) * (hi i - lo i) / 2) * ∏ j ∈ Finset.univ.erase i, (hi j - lo j)

/-- **The count of a nest of any depth is a formula,** where no start is past its stop. -/
def loops_count : Prop := ∀ (n : ℕ) (L : Loops n), L.NeverCross → (L.trips.card : ℤ) = L.count

/-- **Where some are,** the outer loops are gone through and the two innermost are counted by the formula for a part with
stairs. -/
def loops_count_slices : Prop :=
  ∀ (n : ℕ) (L : Loops (n + 2)), L.trips.card = ∑ y ∈ L.outer.outer.trips, (L.slice y).count

/-- **Two nests that do not meet share no trip.** `Loops.Meets` lists none. -/
def loops_apart : Prop := ∀ (n : ℕ) (L M : Loops (n + 1)), ¬ L.Meets M → Disjoint L.trips M.trips

/-- **And two that meet share one,** where every coordinate but the outermost has the multiples 0, 1 and -1 when it is
taken out. -/
def loops_meet : Prop :=
  ∀ (n : ℕ) (L M : Loops (n + 1)), Loops.Plain n (L.ranges ++ M.ranges) → (¬ Disjoint L.trips M.trips ↔ L.Meets M)

/-- With other multiples the outer loops are gone through, and the two innermost are decided by `Stairs.Meets`. -/
def loops_meet_slices : Prop :=
  ∀ (n : ℕ) (L M : Loops (n + 2)), ¬ Disjoint L.trips M.trips ↔
    ∃ y ∈ L.outer.outer.trips, y ∈ M.outer.outer.trips ∧ (L.slice y).Meets (M.slice y)

/-- **One level of the cover,** for any set of trips. It is a full nest exactly when its outer trips are one, it is its own
cover row by row, and its starts and its stops are each one whole-number sum of the outer coordinates. -/
def loops_level : Prop :=
  ∀ (n : ℕ) (U : Finset (Fin (n + 1) → ℤ)), (∃ W : Loops (n + 1), W.Full ∧ W.trips = U) ↔
    (∃ V : Loops n, V.Full ∧ V.trips = outerTrips U) ∧ rowCover [U] = U ∧
      ∃ start stop : WholeSum n, ∀ x ∈ outerTrips U,
        lowest (rowAt U x) (Fin.last n) = start.at x ∧ past (rowAt U x) (Fin.last n) = stop.at x

/-- **The one nest is found whenever there is one,** at any depth, and also where parts share trips. The parts are full
nests. -/
def loops_around : Prop :=
  ∀ (n : ℕ) (parts : List (Loops n)) (W : Loops n), (∀ P ∈ parts, P.Full) → W.Full →
    W.trips = together (parts.map Loops.trips) →
      (Loops.around parts).Full ∧ (Loops.around parts).trips = together (parts.map Loops.trips)

/-- **Parts are together one full nest exactly when the rule says so.** They are full nests and no two share a trip. -/
def loops_fill : Prop :=
  ∀ (n : ℕ) (parts : List (Loops n)), (∀ P ∈ parts, P.Full) → (parts.map Loops.trips).Pairwise Disjoint →
    (Loops.Fill parts ↔ ∃ W : Loops n, W.Full ∧ W.trips = together (parts.map Loops.trips))

/-- A part with stairs that has a trip is a full nest of two loops. -/
def stairs_nest : Prop := ∀ S : Stairs, S.nest.trips = S.trips ∧ (S.rows.1 < S.rows.2 → S.nest.Full)

/-! ### A nest with empty ranges, cut into full nests

A nest as a kernel writes it need not be full: some range may be empty at some trip of the loops around it (`Emptied`). -/

/-- **A guard on a nest of any depth is more nests,** no two sharing a trip. The guard is written as a whole-number sum `e`
that is at least 1, so `s <= c` is the sum `c + 1 - s`. It takes the multiples 0, 1 and -1 of every coordinate but the
outermost, also in the guards that it becomes on the outer loops (`Loops.CanKeep`). -/
def loops_keep : Prop :=
  ∀ (n : ℕ) (L : Loops n) (e : WholeSum n), L.CanKeep e →
    ((L.keep e).map Loops.trips).Pairwise Disjoint ∧
      ∀ x, x ∈ together ((L.keep e).map Loops.trips) ↔ x ∈ L.trips ∧ 1 ≤ e.at x

/-- One nest for one loop, and at most twice as many for each loop more. -/
def loops_keep_length : Prop := ∀ (n : ℕ) (L : Loops (n + 1)) (e : WholeSum (n + 1)), (L.keep e).length ≤ 2 ^ n

/-- **The cut into full parts.** They are full, no two share a trip, and together they are the nest. -/
def loops_cut : Prop :=
  ∀ (n : ℕ) (L : Loops n), L.CanCut → (∀ W ∈ L.cut, W.Full) ∧ (L.cut.map Loops.trips).Pairwise Disjoint ∧
    together (L.cut.map Loops.trips) = L.trips

/-- There is no part exactly when there is no trip. -/
def loops_cut_none : Prop := ∀ (n : ℕ) (L : Loops n), L.CanCut → (L.cut = [] ↔ L.trips = ∅)

/-- At most 1, 1, 2, 8 and 64 parts for one to five loops. -/
def loops_cut_length : Prop := ∀ (n : ℕ) (L : Loops n), L.cut.length ≤ 2 ^ (n - 1).choose 2

/-- **Two loops** are one full part or none, whatever the multiples. -/
def loops_cut_two : Prop :=
  ∀ L : Loops 2, L.CanCut ∧ (L.trips = ∅ ∧ L.cut = [] ∨ ∃ W : Loops 2, L.cut = [W] ∧ W.Full ∧ W.trips = L.trips)

/-- **Three loops** can be cut when the length of the innermost range has the multiple 0, 1 or -1 of the middle one. -/
def loops_cut_three : Prop :=
  ∀ L : Loops 3, L.CanCut ↔ (L.stop.less L.start).last = 0 ∨ (L.stop.less L.start).last = 1 ∨
    (L.stop.less L.start).last = -1

/-- **Parts that share no trip are together one full nest exactly when their full parts are,** by the rule. -/
def loops_fill_cuts : Prop :=
  ∀ (n : ℕ) (parts : List (Loops n)), (∀ P ∈ parts, P.CanCut) → (parts.map Loops.trips).Pairwise Disjoint →
    (Loops.Fill (parts.flatMap Loops.cut) ↔ ∃ W : Loops n, W.Full ∧ W.trips = together (parts.map Loops.trips))

/-- **The whole rule never says yes wrongly,** and then `Loops.join` is the nest. -/
def loops_joined : Prop :=
  ∀ (n : ℕ) (parts : List (Loops (n + 1))), (∀ P ∈ parts, P.CanCut) → Loops.Joined parts →
    (parts.map Loops.trips).Pairwise Disjoint ∧
      (Loops.join parts).Full ∧ (Loops.join parts).trips = together (parts.map Loops.trips)

/-- **The whole rule,** for parts as they are written. It says yes exactly when no two of them share a trip and together
they are one full nest. -/
def loops_join : Prop :=
  ∀ (n : ℕ) (parts : List (Loops (n + 1))), (∀ P ∈ parts, P.CanCut) →
    parts.Pairwise (fun P Q => Loops.Plain n (P.ranges ++ Q.ranges)) →
      (Loops.Joined parts ↔ (parts.map Loops.trips).Pairwise Disjoint ∧
        ∃ W : Loops (n + 1), W.Full ∧ W.trips = together (parts.map Loops.trips))

/-- **The nest is fixed by the trips.** Two lists of parts that are together the same full nest give one nest, with the same
starts and stops, though the full parts may differ. -/
def loops_join_same : Prop :=
  ∀ (n : ℕ) (parts others : List (Loops n)) (W : Loops n), (∀ P ∈ parts, P.CanCut) → (∀ P ∈ others, P.CanCut) → W.Full →
    W.trips = together (parts.map Loops.trips) → W.trips = together (others.map Loops.trips) →
      Loops.join parts = Loops.join others

/-- So `Loops.around` is a normal form of full nests. -/
def loops_form : Prop :=
  ∀ (n : ℕ) (L M : Loops n), L.Full → M.Full → (L.trips = M.trips ↔ Loops.around [L] = Loops.around [M])

/-! ### The two theorems -/

/-- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same. With one kernel for
both, a kernel has one normal form at most. -/
def uniqueness : Prop :=
  ∀ (K L : Kernel) (F G : NormalKernel), NormalOf K F → NormalOf L G → (Equivalent K L ↔ F = G)

/-- **Existence.** Every well-formed kernel has exactly one normal form. -/
def existence : Prop := ∀ K : Kernel, K.WellFormed → ∃! F : NormalKernel, NormalOf K F

/-! ### The laws and the normal form -/

/-- **Uniqueness by the laws.** Take two well-formed kernels over the same buffers. Their output cells hold terms that
are equal by the laws, cell by cell, exactly when their normal forms are the same.

The terms are the ones the kernels store when they run, before any spelling. A well-formed kernel runs and stores every
output cell once, so `x` and `y` are the two terms of the cell `c`, and no output cell is left out. -/
def uniqueness_by_laws : Prop :=
  ∀ (K L : Kernel) (F G : NormalKernel), K.WellFormed → L.WellFormed → K.inputs = L.inputs → K.outputs = L.outputs →
    NormalOf K F → NormalOf L G →
    ((∀ k ∈ K.run, ∀ l ∈ L.run, ∀ c x y, (c, x) ∈ k → (c, y) ∈ l → Equal x y) ↔ F = G)

end NormalForm.Statement
