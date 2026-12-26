import Mathlib.Tactic.MkIffOfInductiveProp
import NormalForm.Meaning

/-!
# Normal kernels

A normal kernel is a type of its own, not a body of the opset. It is a list of nests. A nest stores one box of cells of
an output buffer, with one expression for all of them:

```
for h in 0..2:
  for p in 0..4:
    out[h, p] = sum over k in 0..3 of A[h, k] * X[4 * h + p]
```

The loops of a nest are the dimensions of its box and have no names: a *point* lists the trip of every loop around an
expression, the outermost first. Reading the expression at a point gives the term of that cell (`Value.at_`).

`IsNormal` states the conditions. `NormalOf` ties a normal kernel to a kernel of the opset: it has the same table.
-/

namespace NormalForm

/-! ### An index in its one spelling -/

/-- An integer as a function of a point: a constant, and for every loop whole multiples of the trip `x` and of its
quotients. The list `[b₁, b₂, b₃]` of a loop is `b₁ * x + b₂ * (x / 2) + b₃ * (x / 3)`. -/
structure Affine where
  constant : ℤ
  parts : List (List ℤ)
  deriving DecidableEq, Repr

/-- What the multiples of one loop give at trip `x`. -/
def quotients (b : List ℤ) (x : ℕ) : ℤ := (b.mapIdx fun i c => c * ((x / (i + 1) : ℕ) : ℤ)).sum

def Affine.at_ (a : Affine) (point : List ℕ) : ℤ := a.constant + (List.zipWith quotients a.parts point).sum

/-- An index under loops of the given numbers of trips has a multiple for each quotient that is not always zero: up to
`x / (N - 1)` for a loop of `N` trips. -/
def Affine.Fits (extents : List ℕ) (a : Affine) : Prop := a.parts.map List.length = extents.map (· - 1)

/-! ### The expression of a nest -/

/-- One expression for every cell of a nest: a `Tree` whose integers are functions of the point, and whose groups are
reductions. A group is one operand that also reads the trip of its own loop, the innermost. Its `count` says how many
trips the loop takes at a point, and its `extent` is the most it takes at any. A group of extent 1 is a plain operand. -/
inductive Value
  | cell (buffer : Buffer) (place : List Affine)
  | apply (head : Head) (groups : List (ℕ × Affine × Value))
  deriving Repr

/-- The term an expression gives at a point. Every reduction is written out. -/
def Value.at_ (point : List ℕ) : Value → Tree
  | cell b place => .cell b (place.map (·.at_ point))
  | apply h groups => .apply h (ofGroups groups)
where
  ofGroups : List (ℕ × Affine × Value) → List (List Tree)
    | [] => []
    | (_, count, body) :: rest =>
        (List.range (count.at_ point).toNat).map (fun k => body.at_ (point ++ [k])) :: ofGroups rest

/-- The points with one more loop inside, of `count` trips. -/
def extend (points : List (List ℕ)) (count : List ℕ → ℕ) : List (List ℕ) :=
  points.flatMap fun p => (List.range (count p)).map fun k => p ++ [k]

/-- Every point of a box. -/
def box : List ℕ → List (List ℕ)
  | [] => [[]]
  | n :: rest => (List.range n).flatMap fun k => (box rest).map (k :: ·)

/-- A nest: `buffer[corner + point] = value` for every point of the box of the given sizes. -/
structure Nest where
  buffer : Buffer
  corner : List ℕ
  sizes : List ℕ
  value : Value
  deriving Repr

def cellOf (b : Buffer) (corner point : List ℕ) : Cell := ⟨b, List.zipWith (fun c p => ((c + p : ℕ) : ℤ)) corner point⟩

def Nest.entries (n : Nest) : List (Cell × Tree) :=
  (box n.sizes).map fun p => (cellOf n.buffer n.corner p, n.value.at_ p)

structure NormalKernel where
  inputs : List (Buffer × List ℕ)
  outputs : List (Buffer × List ℕ)
  nests : List Nest
  deriving Repr

/-- The meaning of a normal kernel, as `table` is that of a kernel. -/
def NormalKernel.table (F : NormalKernel) : List (Cell × Tree) :=
  sortBy (fun e => (e.1.buffer : ℤ) :: e.1.place) (F.nests.flatMap Nest.entries)

/-! ### What is normal -/

/-- Whether a tree is a sum, as every operand but those of a sum is. -/
def Tree.isSum : Tree → Bool
  | apply (.sum ..) _ => true
  | _ => false

/-- A tree is the one spelling of its operation, given that its operands are. In every operation a group holds operands
of one kind, in order. -/
def SpelledHead (h : Head) (groups : List (List Tree)) : Prop :=
  (∀ g ∈ groups, g ≠ [] ∧ g.Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code) ∧
  match h with
  -- like operands with one coefficient are one group, and no operand is there twice
  | .sum coefficients _ =>
      coefficients.length = groups.length ∧ 0 ∉ coefficients ∧ groups.flatten.Nodup ∧
        (∀ t ∈ groups.flatten, t.isSum = false) ∧
        (coefficients.zip groups).Pairwise fun (p, g) (q, l) =>
          Tree.kind.ofFirst g ++ ratCode p < Tree.kind.ofFirst l ++ ratCode q
  -- no factor is a literal, a product or a multiple
  | .product =>
      2 ≤ groups.flatten.length ∧ groups.Pairwise (fun g l => Tree.kind.ofFirst g < Tree.kind.ofFirst l) ∧
        ∀ t ∈ groups.flatten, t.isSum ∧ t.literal? = none ∧ t.asProduct = (1, [t])
  -- there are two operands or more, none is there twice, none is a maximum, and one at most is a literal
  | .maximum =>
      2 ≤ groups.flatten.length ∧ groups.Pairwise (fun g l => Tree.kind.ofFirst g < Tree.kind.ofFirst l) ∧
        groups.flatten.Nodup ∧ (∀ t ∈ groups.flatten, t.isSum ∧ t.asMaximum = [t]) ∧
        (groups.flatten.filterMap Tree.literal?).length ≤ 1
  -- zero is not divided, and a quotient that is a multiple is written as one
  | .divide =>
      match groups with
      | [[s], [t]] => s.isSum ∧ t.isSum ∧ s ≠ .lit 0 ∧ s.divisor? t = none
      | _ => False
  -- a function of a literal is its value, where it has one
  | .call f =>
      match groups with
      | [[t]] => t.isSum ∧ t.literal?.bind f.value = none
      | _ => False

instance (h : Head) (groups : List (List Tree)) : Decidable (SpelledHead h groups) := by
  unfold SpelledHead
  refine @instDecidableAnd _ _ inferInstance ?_
  cases h <;> dsimp only <;> first | infer_instance | (split <;> infer_instance)

/-- A tree is the one spelling of its term: every operation in it is. -/
def Spelled : Tree → Prop
  | .cell .. => True
  | .apply h groups => SpelledHead h groups ∧ ofGroups groups
where
  ofGroups : List (List Tree) → Prop
    | [] => True
    | g :: rest => ofGroup g ∧ ofGroups rest
  ofGroup : List Tree → Prop
    | [] => True
    | t :: rest => Spelled t ∧ ofGroup rest

/-- The indices of an expression and its reductions, under loops of the given extents that run over `points`. -/
def Value.Fits : Value → (extents : List ℕ) → (points : List (List ℕ)) → Prop
  -- every index has its one spelling
  | cell _ place, extents, _ => ∀ a ∈ place, a.Fits extents
  | apply _ groups, extents, points => ofGroups groups extents points
where
  ofGroups : List (ℕ × Affine × Value) → List ℕ → List (List ℕ) → Prop
    | [], _, _ => True
    | (extent, count, body) :: rest, extents, points =>
        -- every range end has its one spelling
        count.Fits extents ∧
        -- a reduction takes a trip at every point, and its extent is the most trips it takes
        (∀ p ∈ points, 1 ≤ count.at_ p ∧ count.at_ p ≤ extent) ∧ (∃ p ∈ points, count.at_ p = extent) ∧
        body.Fits (extents ++ [extent]) (extend points fun p => (count.at_ p).toNat) ∧ ofGroups rest extents points

/-! Both conditions can be run. -/

mutual

private def decSpelled : (t : Tree) → Decidable (Spelled t)
  | .cell .. => isTrue trivial
  | .apply h groups => @instDecidableAnd _ _ (inferInstanceAs (Decidable (SpelledHead h groups))) (decGroups groups)

private def decGroups : (l : List (List Tree)) → Decidable (Spelled.ofGroups l)
  | [] => isTrue trivial
  | g :: rest => @instDecidableAnd _ _ (decGroup g) (decGroups rest)

private def decGroup : (l : List Tree) → Decidable (Spelled.ofGroup l)
  | [] => isTrue trivial
  | t :: rest => @instDecidableAnd _ _ (decSpelled t) (decGroup rest)

end

instance (t : Tree) : Decidable (Spelled t) := decSpelled t

instance (extents : List ℕ) (a : Affine) : Decidable (a.Fits extents) := inferInstanceAs (Decidable (_ = _))

mutual

private def decFits : (v : Value) → (extents : List ℕ) → (points : List (List ℕ)) → Decidable (v.Fits extents points)
  | .cell _ place, extents, _ => inferInstanceAs (Decidable (∀ a ∈ place, a.Fits extents))
  | .apply _ groups, extents, points => decFitsGroups groups extents points

private def decFitsGroups : (l : List (ℕ × Affine × Value)) → (extents : List ℕ) → (points : List (List ℕ)) →
    Decidable (Value.Fits.ofGroups l extents points)
  | [], _, _ => isTrue trivial
  | (_, _, body) :: rest, extents, points =>
      @instDecidableAnd _ _ inferInstance (@instDecidableAnd _ _ inferInstance (@instDecidableAnd _ _ inferInstance
        (@instDecidableAnd _ _ (decFits body _ _) (decFitsGroups rest extents points))))

end

instance (v : Value) (extents : List ℕ) (points : List (List ℕ)) : Decidable (v.Fits extents points) :=
  decFits v extents points

/-- The kind of the cells of a nest. -/
def Nest.kind (n : Nest) : List ℤ := (n.value.at_ (n.sizes.map fun _ => 0)).kind

/-- A kernel is normal. -/
@[mk_iff]
structure IsNormal (F : NormalKernel) : Prop where
  /-- **1.** The loops of a nest are the dimensions of its output buffer. The nests store every output cell, once. Two
  nests of one buffer are two computations, and the nests stand in the order of their first cells. -/
  loops : ∀ n ∈ F.nests, n.corner.length = n.sizes.length ∧ 0 ∉ n.sizes
  cells : ((F.nests.flatMap Nest.entries).map Prod.fst).Perm
    (F.outputs.flatMap fun (b, sizes) => (placesOf sizes).map (Cell.mk b))
  apart : F.nests.Pairwise fun n m => n.buffer = m.buffer → n.kind ≠ m.kind
  order : F.nests.Pairwise fun n m => n.buffer :: n.corner < m.buffer :: m.corner
  /-- **2 and 3.** At every cell the value is a sum in the one spelling of its term. So its operands stand in their one
  order, and like operands are one reduction, whose trips are the operands in the order of their places. -/
  spelled : ∀ n ∈ F.nests, ∀ p ∈ box n.sizes, (n.value.at_ p).isSum ∧ Spelled (n.value.at_ p)
  /-- **4.** Every index and every range end has its one spelling. -/
  indices : ∀ n ∈ F.nests, n.value.Fits n.sizes (box n.sizes)

instance (F : NormalKernel) : Decidable (IsNormal F) := decidable_of_iff _ (isNormal_iff F).symm

/-- `F` is a normal form of the kernel `K`: it is normal, over the same buffers, and has the same table. -/
@[mk_iff]
structure NormalOf (K : Kernel) (F : NormalKernel) : Prop where
  normal : IsNormal F
  inputs : F.inputs = K.inputs
  outputs : F.outputs = K.outputs
  table : F.table = table K

instance (K : Kernel) (F : NormalKernel) : Decidable (NormalOf K F) := decidable_of_iff _ (normalOf_iff K F).symm

/-! ### What the form asks of a kernel -/

/-- An integer that is a sum of parts, each of which reads the trip of one loop. -/
def Separates (points : List (List ℕ)) (f : List ℕ → ℤ) : Prop :=
  ∃ (c : ℤ) (part : ℕ → ℕ → ℤ), ∀ p ∈ points, f p = c + (p.mapIdx part).sum

/-- One term for each point, all of one kind, and every integer in them separates: each index, and how many operands
each group has. An operand of a group reads its position in the group as one more loop. -/
inductive Splits : List (List ℕ) → (List ℕ → Tree) → Prop
  | cell {points family} (b) (place : List (List ℕ → ℤ)) :
      (∀ f ∈ place, Separates points f) → (∀ p ∈ points, family p = .cell b (place.map (· p))) → Splits points family
  | apply {points family} (h) (groups : List ((List ℕ → ℕ) × (List ℕ → Tree))) :
      (∀ g ∈ groups, Separates points fun p => g.1 p) →
      (∀ g ∈ groups, Splits (extend points g.1) g.2) →
      (∀ p ∈ points, family p = .apply h (groups.map fun g => (List.range (g.1 p)).map fun k => g.2 (p ++ [k]))) →
      Splits points family

/-- The kernels that have a normal form. The cells of an output buffer that are one computation fill a box of that
buffer, and every integer of theirs separates. The condition reads the table alone, so of two equivalent kernels both
are in scope or neither. -/
def InScope (K : Kernel) : Prop :=
  ∀ e ∈ table K, ∃ (corner sizes : List ℕ) (family : List ℕ → Tree),
    corner.length = sizes.length ∧ Splits (box sizes) family ∧
    ((table K).filter fun d => d.1.buffer = e.1.buffer ∧ d.2.kind = e.2.kind).Perm
      ((box sizes).map fun p => (cellOf e.1.buffer corner p, family p))

end NormalForm
