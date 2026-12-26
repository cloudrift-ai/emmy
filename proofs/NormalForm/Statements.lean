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
      | t :: rest => rest.foldl .max (.maxOne t)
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

/-! ### Step 2. An index has one spelling

This is the main lemma. -/

/-- Every function from `0..N` to the integers is a constant plus multiples of `x`, `x / 2`, up to `x / (N - 1)`, for
exactly one list of integers. -/
def quotients_unique : Prop :=
  ∀ (N : ℕ) (f : ℕ → ℤ), 1 ≤ N →
    ∃! a : ℤ × List ℤ, a.2.length = N - 1 ∧ ∀ x < N, f x = a.1 + quotients a.2 x

/-- The points an expression is read at, under loops of the given extents: those of a box, and those a reduction adds.
Every loop takes a trip at every point around it, and all the trips of its extent at one. -/
inductive Reached : List ℕ → List (List ℕ) → Prop
  | none : Reached [] [[]]
  | loop {extents points} (extent : ℕ) (count : List ℕ → ℕ) : Reached extents points →
      (∀ p ∈ points, 1 ≤ count p ∧ count p ≤ extent) → (∃ p ∈ points, count p = extent) →
      Reached (extents ++ [extent]) (extend points count)

/-- The points of a box are reached. -/
def box_reached : Prop := ∀ sizes : List ℕ, 0 ∉ sizes → Reached sizes (box sizes)

/-- An index of several loops has one spelling: two that agree at every point are one. -/
def index_unique : Prop :=
  ∀ (extents : List ℕ) (points : List (List ℕ)) (a b : Affine), Reached extents points → a.Fits extents →
    b.Fits extents → (∀ p ∈ points, a.at_ p = b.at_ p) → a = b

/-- An integer that is a sum of parts, each of one loop, has a spelling. -/
def index_exists : Prop :=
  ∀ (extents : List ℕ) (points : List (List ℕ)) (f : List ℕ → ℤ), Reached extents points → Separates points f →
    ∃ a : Affine, a.Fits extents ∧ ∀ p ∈ points, a.at_ p = f p

/-! ### Steps 3 and 4. The reductions and their ranges are fixed

A tree holds the groups, their order and how many operands each has. So a reduction is read off the tree of every point,
its range is the integer `count`, and what is left is one expression for many trees. -/

/-- Two expressions that give the same tree at every point are one, the extents and the ranges of their reductions
included. -/
def value_unique : Prop :=
  ∀ (v w : Value) (extents : List ℕ) (points : List (List ℕ)), Reached extents points → v.Fits extents points →
    w.Fits extents points → (∀ p ∈ points, v.at_ p = w.at_ p) → v = w

/-- Trees in the one spelling that split have an expression. -/
def value_exists : Prop :=
  ∀ (extents : List ℕ) (points : List (List ℕ)) (family : List ℕ → Tree), Reached extents points →
    Splits points family → (∀ p ∈ points, Spelled (family p)) →
    ∃ v : Value, v.Fits extents points ∧ ∀ p ∈ points, v.at_ p = family p

/-- An expression gives trees of one kind. So the cells of a nest are one computation. -/
def kind_fixed : Prop :=
  ∀ (v : Value) (extents : List ℕ) (points : List (List ℕ)), Reached extents points → v.Fits extents points →
    ∀ p ∈ points, ∀ q ∈ points, (v.at_ p).kind = (v.at_ q).kind

/-! ### Step 5. The nests are fixed -/

/-- Two normal kernels over the same output buffers with one table have the same nests. -/
def nests_unique : Prop :=
  ∀ F G : NormalKernel, IsNormal F → IsNormal G → F.outputs = G.outputs → F.table = G.table → F.nests = G.nests

/-- The table of a kernel in scope is that of the nests of a normal kernel. -/
def nests_exist : Prop :=
  ∀ K : Kernel, K.WellFormed → InScope K → ∃ nests : List Nest,
    IsNormal ⟨K.inputs, K.outputs, nests⟩ ∧ NormalKernel.table ⟨K.inputs, K.outputs, nests⟩ = table K

/-! ### The two theorems -/

/-- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same. With one kernel for
both, a kernel has one normal form at most. -/
def uniqueness : Prop :=
  ∀ (K L : Kernel) (F G : NormalKernel), NormalOf K F → NormalOf L G → (Equivalent K L ↔ F = G)

/-- **Existence.** Every kernel in scope has a normal form. -/
def existence : Prop := ∀ K : Kernel, K.WellFormed → InScope K → ∃ F : NormalKernel, NormalOf K F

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
