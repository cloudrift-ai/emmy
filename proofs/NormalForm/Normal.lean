import Mathlib.Tactic.MkIffOfInductiveProp
import NormalForm.Meaning

/-!
# Normal kernels

A normal kernel is a type of its own, not a body of the opset. It is a list of nests. A nest stores the cells of an
output buffer that are one computation, in the order of their places. It is one loop, and its trip `t` is the position
of a cell in that list, so any set of cells is a nest.

A reduction is rolled the same way. The operands it takes at all the trips around it are one list, the operands of trip
0 first, and an operand reads nothing but its position in that list. The sum of each row of a matrix is

```
for t in 0..2:
  out[t] = sum over k in 0..3 of A[(3 * t + k) / 3, (3 * t + k) - 3 * ((3 * t + k) / 3)]
```

where `3 * t` operands are ahead of those of row `t`. So every integer of a normal kernel is a function of one number,
and such a function has one spelling (`Affine`). Reading the expression of a nest at trip `t` gives the term of that cell
(`Value.at_`).

`IsNormal` states the conditions. `NormalOf` ties a normal kernel to a kernel of the opset: it has the same table.
-/

namespace NormalForm

/-! ### An index in its one spelling -/

/-- An integer as a function of one trip `x`: a constant, and whole multiples of `x` and of its quotients. The multiples
`[b₁, b₂, b₃]` are `b₁ * x + b₂ * (x / 2) + b₃ * (x / 3)`. -/
structure Affine where
  constant : ℤ
  multiples : List ℤ
  deriving DecidableEq, Repr

/-- What the multiples give at trip `x`. -/
def quotients (b : List ℤ) (x : ℕ) : ℤ := (b.mapIdx fun i c => c * ((x / (i + 1) : ℕ) : ℤ)).sum

def Affine.at_ (a : Affine) (x : ℕ) : ℤ := a.constant + quotients a.multiples x

/-- An index read at `trips` trips has a multiple for each quotient that is not always zero: up to `x / (trips - 1)`. -/
def Affine.Fits (trips : ℕ) (a : Affine) : Prop := a.multiples.length = trips - 1

/-- The same integer as an index of the opset, with `i` for the trip. -/
def Affine.index (a : Affine) (i : Index) : Index :=
  a.multiples.zipIdx.foldl (fun sum (c, n) => .add sum (.mul c (.div i (n + 1)))) (.lit a.constant)

/-! ### The expression of a nest -/

/-- One expression for every trip around it: a `Tree` whose integers are functions of the trip, and whose groups are
reductions. A group is `(ahead, body)`. `ahead` says how many operands of the group stand ahead of those of trip `t`, over
all the trips before it, and `body` is the operand at each position of the whole list. So at trip `t` the group is a loop
`for k in 0..ahead(t + 1) - ahead(t)` over `body` at `ahead(t) + k`. -/
inductive Value
  | cell (buffer : Buffer) (place : List Affine)
  | apply (head : Head) (groups : List (Affine × Value))
  deriving Repr

/-- The term an expression gives at a trip. Every reduction is written out. -/
def Value.at_ : Value → (t : ℕ) → Tree
  | cell b place, t => .cell b (place.map (·.at_ t))
  | apply h groups, t => .apply h (ofGroups groups t)
where
  ofGroups : List (Affine × Value) → ℕ → List (List Tree)
    | [], _ => []
    | (ahead, body) :: rest, t =>
        (List.range ((ahead.at_ (t + 1)).toNat - (ahead.at_ t).toNat)).map (fun k => body.at_ ((ahead.at_ t).toNat + k)) ::
          ofGroups rest t

/-- A nest: `for t in 0..trips: buffer[place at t] = value at t`. -/
structure Nest where
  buffer : Buffer
  trips : ℕ
  place : List Affine
  value : Value
  deriving Repr

/-- What a nest stores at trip `t`. -/
def Nest.entry (n : Nest) (t : ℕ) : Cell × Tree := (⟨n.buffer, n.place.map (·.at_ t)⟩, n.value.at_ t)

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

/-- Every index of an expression that is read at `trips` trips has its one spelling, and every reduction is rolled. -/
def Value.Fits : Value → (trips : ℕ) → Prop
  | cell _ place, trips => ∀ a ∈ place, a.Fits trips
  | apply _ groups, trips => ofGroups groups trips
where
  ofGroups : List (Affine × Value) → ℕ → Prop
    | [], _ => True
    | (ahead, body) :: rest, trips =>
        -- `ahead` is read at the end of the last trip too. No operand is ahead of the first trip, and every trip has one
        ahead.Fits (trips + 1) ∧ ahead.at_ 0 = 0 ∧ (∀ t < trips, ahead.at_ t < ahead.at_ (t + 1)) ∧
        -- the operand is read once for each position in the list of all of them
        body.Fits (ahead.at_ trips).toNat ∧ ofGroups rest trips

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

instance (trips : ℕ) (a : Affine) : Decidable (a.Fits trips) := inferInstanceAs (Decidable (_ = _))

mutual

private def decFits : (v : Value) → (trips : ℕ) → Decidable (v.Fits trips)
  | .cell _ place, trips => inferInstanceAs (Decidable (∀ a ∈ place, a.Fits trips))
  | .apply _ groups, trips => decFitsGroups groups trips

private def decFitsGroups : (l : List (Affine × Value)) → (trips : ℕ) → Decidable (Value.Fits.ofGroups l trips)
  | [], _ => isTrue trivial
  | (_, body) :: rest, trips =>
      @instDecidableAnd _ _ inferInstance (@instDecidableAnd _ _ inferInstance (@instDecidableAnd _ _ inferInstance
        (@instDecidableAnd _ _ (decFits body _) (decFitsGroups rest trips))))

end

instance (v : Value) (trips : ℕ) : Decidable (v.Fits trips) := decFits v trips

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
  and like operands are one reduction, whose trips are the operands in the order of their places. -/
  spelled : ∀ n ∈ F.nests, ∀ t < n.trips, (n.value.at_ t).isSum ∧ Spelled (n.value.at_ t)
  /-- **4.** Every index and every range end has its one spelling. -/
  indices : ∀ n ∈ F.nests, (∀ a ∈ n.place, a.Fits n.trips) ∧ n.value.Fits n.trips

instance (F : NormalKernel) : Decidable (IsNormal F) := decidable_of_iff _ (isNormal_iff F).symm

/-- `F` is a normal form of the kernel `K`: it is normal, over the same buffers, and has the same table. -/
@[mk_iff]
structure NormalOf (K : Kernel) (F : NormalKernel) : Prop where
  normal : IsNormal F
  inputs : F.inputs = K.inputs
  outputs : F.outputs = K.outputs
  table : F.table = table K

instance (K : Kernel) (F : NormalKernel) : Decidable (NormalOf K F) := decidable_of_iff _ (normalOf_iff K F).symm

end NormalForm
