import Mathlib.Tactic.MkIffOfInductiveProp
import NormalForm.Meaning

/-!
# Normal kernels

A normal kernel is a type of its own, not a body of the opset. It is a list of nests. A nest stores the cells of an
output buffer that are one computation, in the order of their places. It is one loop, and its trip is the position of a
cell in that list, so any set of cells is a nest.

A reduction is a loop inside it, over the operands in the order of their integers. What stands in it reads the trips
around it: that of the nest, and that of every reduction it stands in. Row `i` of a causal sum has `i + 1` operands:

```
for t in 0..3:
  out[t] = sum over k in 0..t + 1 of X[k]
```

An integer of a normal kernel is a function of these trips. It has one spelling as a sum of parts that each read one trip
(`Affine`), where it is such a sum. Where it is not, as `(t + k) / 2` is not, it reads one number instead: the position of
the trips in the list of all of them (`Integer`). Reading the expression of a nest at a trip gives the term of that cell
(`Value.at_`).

`IsNormal` states the conditions. `NormalOf` ties a normal kernel to a kernel of the opset: it has the same table.
-/

namespace NormalForm

/-! ### An integer in its one spelling

A *point* is the trip of every loop around an integer, the outermost first. The points an integer is read at are a list
in lexicographic order. -/

/-- `multiple * (x / divisor)`, where `x` is the trip of loop `trip`, counted from the outermost. -/
structure Part where
  trip : ℕ
  divisor : ℕ
  multiple : ℤ
  deriving DecidableEq, Repr

/-- An integer as a function of the trips around it: a constant, and parts that each read one trip. -/
structure Affine where
  constant : ℤ
  parts : List Part
  deriving DecidableEq, Repr

def Affine.at_ (a : Affine) (point : List ℕ) : ℤ :=
  a.constant + (a.parts.map fun p => p.multiple * ((point.getD p.trip 0 / p.divisor : ℕ) : ℤ)).sum

/-- The parts are in order, by their trip and then by their divisor, one for each. No part is zero at every point. -/
def Affine.Fits (points : List (List ℕ)) (a : Affine) : Prop :=
  a.parts.Pairwise (fun p q => p.trip < q.trip ∨ p.trip = q.trip ∧ p.divisor < q.divisor) ∧
    ∀ p ∈ a.parts, p.multiple ≠ 0 ∧ 0 < p.divisor ∧ ∃ x ∈ points, p.divisor ≤ x.getD p.trip 0

/-- The same integer as an index of the opset, with the indices `trips` for the trips. -/
def Affine.index (a : Affine) (trips : List Index) : Index :=
  a.parts.foldl (fun sum p => .add sum (.mul p.multiple (.div (trips.getD p.trip (.lit 0)) p.divisor))) (.lit a.constant)

/-- The points of one loop of `trips` trips. -/
def line (trips : ℕ) : List (List ℕ) := (List.range trips).map fun t => [t]

/-- The points of a loop inside others, which takes `count x` trips at the point `x` of these. -/
def within (points : List (List ℕ)) (count : List ℕ → ℕ) : List (List ℕ) :=
  points.flatMap fun x => (List.range (count x)).map fun k => x ++ [k]

/-- An integer of a normal kernel. The short spelling reads the trips around it. The long one reads one number, the
position of the point in the list of all points. -/
inductive Integer
  | short (a : Affine)
  | long (a : Affine)
  deriving DecidableEq, Repr

def Integer.at_ (points : List (List ℕ)) (x : List ℕ) : Integer → ℤ
  | short a => a.at_ x
  | long a => a.at_ [points.idxOf x]

/-- An integer has its one spelling, and the long one only where there is no short one. -/
def Integer.Fits (points : List (List ℕ)) : Integer → Prop
  | short a => a.Fits points
  | long a => a.Fits (line points.length) ∧
      ¬ ∃ b : Affine, b.Fits points ∧ ∀ x ∈ points, b.at_ x = a.at_ [points.idxOf x]

/-! ### The expression of a nest -/

/-- One expression for every point: a `Tree` whose integers are functions of the point, and whose groups are reductions.
A group is `(count, body)`: `for k in 0..count` over the operand `body`, which reads the trips around the reduction and
then its own trip `k`. -/
inductive Value
  | cell (buffer : Buffer) (place : List Integer)
  | apply (head : Head) (groups : List (Integer × Value))
  deriving Repr

/-- How many trips a reduction takes at each point. -/
def Integer.trips (points : List (List ℕ)) (count : Integer) (x : List ℕ) : ℕ := (count.at_ points x).toNat

/-- The term an expression gives at a point `x` of `points`. Every reduction is written out. -/
def Value.at_ : Value → (points : List (List ℕ)) → (x : List ℕ) → Tree
  | cell b place, points, x => .cell b (place.map (·.at_ points x))
  | apply h groups, points, x => .apply h (ofGroups groups points x)
where
  ofGroups : List (Integer × Value) → List (List ℕ) → List ℕ → List (List Tree)
    | [], _, _ => []
    | (count, body) :: rest, points, x =>
        (List.range (count.trips points x)).map (fun k => body.at_ (within points (count.trips points)) (x ++ [k])) ::
          ofGroups rest points x

/-- A nest: `for t in 0..trips: buffer[place at t] = value at t`. -/
structure Nest where
  buffer : Buffer
  trips : ℕ
  place : List Integer
  value : Value
  deriving Repr

/-- What a nest stores at trip `t`. -/
def Nest.entry (n : Nest) (t : ℕ) : Cell × Tree :=
  (⟨n.buffer, n.place.map (·.at_ (line n.trips) [t])⟩, n.value.at_ (line n.trips) [t])

def Nest.entries (n : Nest) : List (Cell × Tree) := (List.range n.trips).map n.entry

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

/-- Every integer of an expression that is read at `points` has its one spelling, and every reduction takes a trip. -/
def Value.Fits : Value → (points : List (List ℕ)) → Prop
  | cell _ place, points => ∀ i ∈ place, i.Fits points
  | apply _ groups, points => ofGroups groups points
where
  ofGroups : List (Integer × Value) → List (List ℕ) → Prop
    | [], _ => True
    | (count, body) :: rest, points =>
        count.Fits points ∧ (∀ x ∈ points, 0 < count.at_ points x) ∧
          body.Fits (within points (count.trips points)) ∧ ofGroups rest points

/-! Whether a tree is spelled can be run. Whether an expression fits can be too (`Rebuild`). -/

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

/-- Which computation a cell of a table is: its buffer, and the kind of its term. -/
def computationOf (e : Cell × Tree) : List ℤ := e.1.buffer :: e.2.kind

/-- A kernel is normal. -/
@[mk_iff]
structure IsNormal (F : NormalKernel) : Prop where
  /-- **1.** The nests store every output cell, once. There is one nest for each computation, in the order of these. -/
  cells : ((F.nests.flatMap Nest.entries).map Prod.fst).Perm
    (F.outputs.flatMap fun (b, sizes) => (placesOf sizes).map (Cell.mk b))
  apart : F.nests.Pairwise fun n m => computationOf (n.entry 0) < computationOf (m.entry 0)
  /-- **2.** A nest takes a trip, and its trips are its cells in the order of their places. -/
  trips : ∀ n ∈ F.nests, 0 < n.trips ∧ n.entries.Pairwise fun d e => d.1.place < e.1.place
  /-- **3.** At every trip the value is a sum in the one spelling of its term. So its operands stand in their one order,
  and like operands are one reduction, whose trips are the operands in the order of their integers. -/
  spelled : ∀ n ∈ F.nests, ∀ t < n.trips, (n.entry t).2.isSum ∧ Spelled (n.entry t).2
  /-- **4.** Every integer has its one spelling: short where there is a short one, and long otherwise. -/
  indices : ∀ n ∈ F.nests, (∀ i ∈ n.place, i.Fits (line n.trips)) ∧ n.value.Fits (line n.trips)

/-- `F` is a normal form of the kernel `K`: it is normal, over the same buffers, and has the same table. -/
@[mk_iff]
structure NormalOf (K : Kernel) (F : NormalKernel) : Prop where
  normal : IsNormal F
  inputs : F.inputs = K.inputs
  outputs : F.outputs = K.outputs
  table : F.table = table K

end NormalForm
