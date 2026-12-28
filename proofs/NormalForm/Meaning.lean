import Mathlib.Data.List.Dedup
import NormalForm.Opset

/-!
# The meaning of a kernel

The meaning is a table: for each output cell, the expression of the input cells it holds. This file holds the laws
that make two terms equal, the one spelling of a term, and `table`.

Two laws are about loops and indices, and running the kernel applies them (`Kernel.run`): a reduction is its operation over
its trips and over what it starts from, and a quotient or a remainder in an index is computed. The others are the
constructors of `Equal`. What a maximum starts from is a literal operand, so the laws of `maximum` say all of it.
-/

namespace NormalForm

/-! ### The laws -/

/-- The value of an operation on a literal, where that is a rational number. `exp(0)` is `1`; `exp(1)` is no rational
number, so it stays `exp(1)`. For these functions zero is the only argument with a rational value, but for `rsqrt`,
which has one at every square. -/
def Function.value : Function → ℚ → Option ℚ
  | .exp, q => if q = 0 then some 1 else none
  | .cos, q => if q = 0 then some 1 else none
  | .sin, q => if q = 0 then some 0 else none
  | .silu, q => if q = 0 then some 0 else none
  | .rsqrt, q => if 0 < q ∧ Rat.sqrt q * Rat.sqrt q = q then some (Rat.sqrt q)⁻¹ else none
  | .other _, _ => none

/-- The reciprocal of `q` is exact: `q` is `2 ^ k` or `-2 ^ k` for a whole `k` from `-126` to `126`. So it is not zero. -/
def ExactReciprocal (q : ℚ) : Prop := ∃ k < 127, |q| = 2 ^ k ∨ |q|⁻¹ = 2 ^ k

instance (q : ℚ) : Decidable (ExactReciprocal q) :=
  inferInstanceAs (Decidable (∃ k < 127, |q| = 2 ^ k ∨ |q|⁻¹ = 2 ^ k))

/-- Two terms are equal by the laws. -/
inductive Equal : Term → Term → Prop
  -- it is an equivalence, and equal operands give equal results
  | refl (x) : Equal x x
  | symm {x y} : Equal x y → Equal y x
  | trans {x y z} : Equal x y → Equal y z → Equal x z
  | add {x x' y y'} : Equal x x' → Equal y y' → Equal (.add x y) (.add x' y')
  | mul {x x' y y'} : Equal x x' → Equal y y' → Equal (.mul x y) (.mul x' y')
  | max {x x' y y'} : Equal x x' → Equal y y' → Equal (.max x y) (.max x' y')
  | div {x x' y y'} : Equal x x' → Equal y y' → Equal (.div x y) (.div x' y')
  | call (f) {x x'} : Equal x x' → Equal (.call f x) (.call f x')
  -- a sum has no order and merges like atoms; a subtraction and a sign are sums
  | add_comm (x y) : Equal (.add x y) (.add y x)
  | add_assoc (x y z) : Equal (.add (.add x y) z) (.add x (.add y z))
  | add_zero (x) : Equal (.add x (.lit 0)) x
  | like (p q x) : Equal (.add (.mul (.lit p) x) (.mul (.lit q) x)) (.mul (.lit (p + q)) x)
  | zero_mul (x) : Equal (.mul (.lit 0) x) (.lit 0)
  | sub (x y) : Equal (.sub x y) (.add x (.mul (.lit (-1)) y))
  | neg (x) : Equal (.neg x) (.mul (.lit (-1)) x)
  -- a literal scale goes into a sum
  | scale_add (q x y) : Equal (.mul (.lit q) (.add x y)) (.add (.mul (.lit q) x) (.mul (.lit q) y))
  -- `multiply` and `maximum` have no order and no nesting, and `1` is neutral to `multiply`
  | mul_comm (x y) : Equal (.mul x y) (.mul y x)
  | mul_assoc (x y z) : Equal (.mul (.mul x y) z) (.mul x (.mul y z))
  | one_mul (x) : Equal (.mul (.lit 1) x) x
  | max_comm (x y) : Equal (.max x y) (.max y x)
  | max_assoc (x y z) : Equal (.max (.max x y) z) (.max x (.max y z))
  -- `maximum` holds an operand once
  | max_self (x) : Equal (.max x x) x
  -- a quotient by a number with an exact reciprocal is the product by it
  | div_exact (x) {q} : ExactReciprocal q → Equal (.div x (.lit q)) (.mul (.lit q⁻¹) x)
  -- a value is finite, so zero over it is zero
  | zero_div (y) : Equal (.div (.lit 0) y) (.lit 0)
  -- an operation on literals is its value
  | add_lit (p q) : Equal (.add (.lit p) (.lit q)) (.lit (p + q))
  | mul_lit (p q) : Equal (.mul (.lit p) (.lit q)) (.lit (p * q))
  | max_lit (p q) : Equal (.max (.lit p) (.lit q)) (.lit (Max.max p q))
  | div_lit (p q) : q ≠ 0 → Equal (.div (.lit p) (.lit q)) (.lit (p / q))
  | call_lit (f p q) : f.value p = some q → Equal (.call f (.lit p)) (.lit q)

/-! ### Trees

A term in its one spelling is a tree. An operation of a tree holds all its operands at once, and like operands stand
together in a *group*: copies of one computation that differ only in their integers. So the tree of
`A[0]*B[0] + A[1]*B[1] + 2*C[3]` is a sum of two groups, one of two products and one of a cell. -/

/-- An operation of a tree. A sum has a coefficient for each group, and a constant. -/
inductive Head
  | sum (coefficients : List ℚ) (constant : ℚ)
  | product
  | maximum
  | divide
  | call (f : Function)
  deriving DecidableEq, Repr

/-- A term as a tree. Every operand of a product, a maximum, a quotient or a function is a sum, if only of one operand
taken once. No operand of a sum is a sum. A literal is the sum of no operand. -/
inductive Tree
  | cell (buffer : Buffer) (place : List ℤ)
  | apply (head : Head) (groups : List (List Tree))
  deriving Repr

mutual

private def Tree.decEq : (s t : Tree) → Decidable (s = t)
  | .cell b p, .cell c q => decidable_of_iff (b = c ∧ p = q) (by simp)
  | .apply h l, .apply k m =>
      if e : h = k then
        match decEqGroups l m with
        | isTrue f => isTrue (by rw [e, f])
        | isFalse f => isFalse (by simp [f])
      else isFalse (by simp [e])
  | .cell .., .apply .. | .apply .., .cell .. => isFalse (by simp)

private def decEqGroups : (l m : List (List Tree)) → Decidable (l = m)
  | [], [] => isTrue rfl
  | s :: l, t :: m =>
      match decEqGroup s t, decEqGroups l m with
      | isTrue e, isTrue f => isTrue (by rw [e, f])
      | isFalse e, _ => isFalse (by simp [e])
      | _, isFalse f => isFalse (by simp [f])
  | [], _ :: _ | _ :: _, [] => isFalse (by simp)

private def decEqGroup : (l m : List Tree) → Decidable (l = m)
  | [], [] => isTrue rfl
  | s :: l, t :: m =>
      match s.decEq t, decEqGroup l m with
      | isTrue e, isTrue f => isTrue (by rw [e, f])
      | isFalse e, _ => isFalse (by simp [e])
      | _, isFalse f => isFalse (by simp [f])
  | [], _ :: _ | _ :: _, [] => isFalse (by simp)

end

instance : DecidableEq Tree := Tree.decEq

def ratCode (q : ℚ) : List ℤ := [q.num, q.den]

def Head.code : Head → List ℤ
  | sum coefficients constant => 0 :: (coefficients.length : ℤ) :: coefficients.flatMap ratCode ++ ratCode constant
  | product => [1]
  | maximum => [2]
  | divide => [3]
  | call .exp => [4]
  | call .rsqrt => [5]
  | call .silu => [6]
  | call .sin => [7]
  | call .cos => [8]
  | call (.other n) => [9, n]

/-- The *kind* of a tree: all of it but its integers, as a list of numbers. Two trees of one kind are copies of one
computation. The integers are the places of the cells and how many operands each group has, so the kind of a group is
that of its first operand. -/
def Tree.kind : Tree → List ℤ
  | cell b place => [0, b, place.length]
  | apply h groups => 1 :: h.code ++ (groups.length : ℤ) :: ofGroups groups
where
  ofGroups : List (List Tree) → List ℤ
    | [] => []
    | g :: rest => ofFirst g ++ ofGroups rest
  ofFirst : List Tree → List ℤ
    | [] => []
    | t :: _ => t.kind

/-- The integers of a tree, in the order of its text. -/
def Tree.ints : Tree → List ℤ
  | cell _ place => place
  | apply _ groups => ofGroups groups
where
  ofGroups : List (List Tree) → List ℤ
    | [] => []
    | g :: rest => (g.length : ℤ) :: ofGroup g ++ ofGroups rest
  ofGroup : List Tree → List ℤ
    | [] => []
    | t :: rest => t.ints ++ ofGroup rest

/-- The whole tree as a list of numbers. Trees are ordered by their codes: by their kinds, then by their integers. -/
def Tree.code (t : Tree) : List ℤ := t.kind ++ t.ints

/-! ### The one spelling of a term -/

/-- Sorts by a code. -/
def sortBy {α : Type} (code : α → List ℤ) (l : List α) : List α := l.mergeSort fun a b => code a ≤ code b

/-- The literal `q`. -/
def Tree.lit (q : ℚ) : Tree := .apply (.sum [] q) []

/-- The literal a tree is, if it is one. -/
def Tree.literal? : Tree → Option ℚ
  | apply (.sum [] q) [] => some q
  | _ => none

/-- One operand as a sum. -/
def Tree.once (t : Tree) : Tree := .apply (.sum [1] 0) [[t]]

/-- The operand a sum is, where it is one operand taken once and nothing else. -/
def Tree.once? : Tree → Option Tree
  | apply (.sum [q] c) [[t]] => if q = 1 ∧ c = 0 then some t else none
  | _ => none

/-- Operands in order, the like ones together. -/
def grouped (operands : List Tree) : List (List Tree) := (sortBy Tree.code operands).splitBy fun s t => s.kind = t.kind

/-- The operands of a sum with their coefficients, and its constant. -/
def Tree.asSum : Tree → List (ℚ × Tree) × ℚ
  | apply (.sum coefficients constant) groups =>
      ((coefficients.zip groups).flatMap fun (q, g) => g.map (q, ·), constant)
  | t => ([(1, t)], 0)

/-- The sum of operands with coefficients and of a constant. Equal operands are one, and an operand with coefficient zero
is none. The groups stand in the order of their kinds, then of their coefficients. -/
def Tree.ofSum (terms : List (ℚ × Tree)) (constant : ℚ) : Tree :=
  let merged := (terms.map Prod.snd).dedup.map fun t => (((terms.filter (·.2 = t)).map Prod.fst).sum, t)
  let ordered := sortBy (fun (q, t) => t.kind ++ ratCode q ++ t.ints) (merged.filter (·.1 ≠ 0))
  let groups := ordered.splitBy fun (p, s) (q, t) => p = q ∧ s.kind = t.kind
  apply (.sum (groups.filterMap fun g => g.head?.map Prod.fst) constant) (groups.map (·.map Prod.snd))

def Tree.add (s t : Tree) : Tree := ofSum (s.asSum.1 ++ t.asSum.1) (s.asSum.2 + t.asSum.2)

def Tree.scale (q : ℚ) (t : Tree) : Tree := ofSum (t.asSum.1.map fun (p, u) => (q * p, u)) (q * t.asSum.2)

/-- The coefficient of the first operand of a sum. The order of the operands leaves their coefficients out, so scaling the
sum keeps the first one first. -/
def Tree.leading (t : Tree) : ℚ := ((sortBy (·.2.code) t.asSum.1).head?.map Prod.fst).getD 1

/-- A sum that is no literal as a scale and factors. The scale is its leading coefficient, so `2*x + 4*y` is `2` times
the one factor `x + 2*y`. -/
def Tree.asProduct (t : Tree) : ℚ × List Tree :=
  let factor := t.scale t.leading⁻¹
  match factor.once? with
  | some (apply .product groups) => (t.leading, groups.flatten)
  | _ => (t.leading, [factor])

def Tree.mul (s t : Tree) : Tree :=
  match s.literal?, t.literal? with
  | some q, _ => t.scale q
  | _, some q => s.scale q
  | none, none => (once (apply .product (grouped (s.asProduct.2 ++ t.asProduct.2)))).scale (s.asProduct.1 * t.asProduct.1)

/-- The operands a sum brings to a maximum. -/
def Tree.asMaximum (t : Tree) : List Tree :=
  match t.once? with
  | some (apply .maximum groups) => groups.flatten
  | _ => [t]

/-- The maximum of operands. Its literals are one operand, the largest, and equal operands are one. The maximum of one
operand is that operand. -/
def Tree.maximum (operands : List Tree) : Tree :=
  let others := (operands.filter (·.literal?.isNone)).dedup
  let kept := match operands.filterMap literal? with
    | [] => others
    | q :: rest => lit (rest.foldl max q) :: others
  match kept with
  | [t] => t
  | _ => once (apply .maximum (grouped kept))

/-- The literal `t` where `s` over it is computed, as a multiple of `s`: it is not zero, and `s` is a literal too or the
reciprocal is exact. -/
def Tree.divisor? (s t : Tree) : Option ℚ :=
  t.literal?.filter fun q => q ≠ 0 ∧ (s.literal?.isSome ∨ ExactReciprocal q)

def Tree.divide (s t : Tree) : Tree :=
  if s = lit 0 then lit 0 else
  match s.divisor? t with
  | some q => s.scale q⁻¹
  | none => once (apply .divide [[s], [t]])

def Tree.function (f : Function) (t : Tree) : Tree :=
  match t.literal?.bind f.value with
  | some q => lit q
  | none => once (apply (.call f) [[t]])

/-- The one spelling of a term. Two terms are equal by the laws exactly where their spellings are the same tree: that
is step 1 of the proof (`spell_iff`). -/
def spell : Term → Tree
  | .lit q => .lit q
  | .leaf c => .once (.cell c.buffer c.place)
  | .add x y => (spell x).add (spell y)
  | .sub x y => (spell x).add ((spell y).scale (-1))
  | .neg x => (spell x).scale (-1)
  | .mul x y => (spell x).mul (spell y)
  | .max x y => .maximum ((spell x).asMaximum ++ (spell y).asMaximum)
  | .div x y => (spell x).divide (spell y)
  | .call f x => (spell x).function f

/-! ### The table -/

/-- The entries of a table in the order of their cells. -/
def inOrder (entries : List (Cell × Term)) : List (Cell × Tree) :=
  sortBy (fun e => (e.1.buffer : ℤ) :: e.1.place) (entries.map fun (c, t) => (c, spell t))

/-- The meaning of a kernel: each output cell, in order, with the term it holds in its one spelling. A kernel that does
something not legal has the empty table. -/
def table (K : Kernel) : List (Cell × Tree) := inOrder (K.run.getD [])

/-- Two kernels compute the same thing: they are over the same buffers and have the same table. -/
def Equivalent (K L : Kernel) : Prop :=
  K.inputs = L.inputs ∧ K.outputs = L.outputs ∧ table K = table L

instance (K L : Kernel) : Decidable (Equivalent K L) := inferInstanceAs (Decidable (_ ∧ _ ∧ _))

end NormalForm
