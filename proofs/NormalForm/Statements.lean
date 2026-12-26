import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import NormalForm.Box
import NormalForm.Normal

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
