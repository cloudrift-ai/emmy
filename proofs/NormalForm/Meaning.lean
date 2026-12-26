import NormalForm.Opset

/-!
# The meaning of a kernel

The meaning is a table: for each output cell, the expression of the input cells it holds. This file holds the laws
that make two terms equal, the one spelling of a term, and `table`.

The law table of the plan has seven rows. Three of them are about loops and indices, and running the kernel applies
them: a reduction is its operation over its trips, a reduction of one trip is that trip, and a quotient or a remainder
in an index is computed (`Kernel.run`). The other four are the constructors of `Equal`.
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
  -- an operation on literals is its value
  | add_lit (p q) : Equal (.add (.lit p) (.lit q)) (.lit (p + q))
  | mul_lit (p q) : Equal (.mul (.lit p) (.lit q)) (.lit (p * q))
  | max_lit (p q) : Equal (.max (.lit p) (.lit q)) (.lit (Max.max p q))
  | div_lit (p q) : q ≠ 0 → Equal (.div (.lit p) (.lit q)) (.lit (p / q))
  | call_lit (f p q) : f.value p = some q → Equal (.call f (.lit p)) (.lit q)

/-! ### Trees

A term in its one spelling is a tree whose operations hold all their operands at once: a sum is its coefficients, its
operands and its constant. The same type spells a value of a normal kernel, whose reductions stay folded (`Normal`).
The spelling of a term holds no `fold`. -/

/-- An operation of a tree. A literal is the sum of no operand. -/
inductive Head
  /-- The sum of the operands, each times its coefficient, and of a constant. -/
  | sum (coefficients : List ℚ) (constant : ℚ)
  | product
  | maximum
  | divide
  | call (f : Function)
  deriving DecidableEq, Repr

/-- A term as a tree. -/
inductive Tree
  | cell (buffer : Buffer) (place : List ℤ)
  | apply (head : Head) (operands : List Tree)
  /-- The reduction of `body` over the loops, from the outermost. Each loop has its number of trips and its *step*: how
  far one trip moves each integer of the body, in the order of `Tree.ints`. The body is the operand of the first trip
  of every loop. -/
  | fold (op : Reduction) (loops : List (ℤ × List ℤ)) (body : Tree)
  deriving Repr

mutual

private def Tree.decEq : (s t : Tree) → Decidable (s = t)
  | .cell b p, .cell c q => decidable_of_iff (b = c ∧ p = q) (by simp)
  | .apply h l, .apply k m =>
      if e : h = k then
        match decEqAll l m with
        | isTrue f => isTrue (by rw [e, f])
        | isFalse f => isFalse (by simp [f])
      else isFalse (by simp [e])
  | .fold o l s, .fold p m t =>
      if e : o = p ∧ l = m then
        match s.decEq t with
        | isTrue f => isTrue (by rw [e.1, e.2, f])
        | isFalse f => isFalse (by simp [f])
      else isFalse (by simp only [Tree.fold.injEq, not_and]; intro a b; exact absurd ⟨a, b⟩ e)
  | .cell .., .apply .. | .cell .., .fold .. | .apply .., .cell .. | .apply .., .fold .. | .fold .., .cell ..
  | .fold .., .apply .. => isFalse (by simp)

private def decEqAll : (l m : List Tree) → Decidable (l = m)
  | [], [] => isTrue rfl
  | s :: l, t :: m =>
      match s.decEq t, decEqAll l m with
      | isTrue e, isTrue f => isTrue (by rw [e, f])
      | isFalse e, _ => isFalse (by simp [e])
      | _, isFalse f => isFalse (by simp [f])
  | [], _ :: _ | _ :: _, [] => isFalse (by simp)

end

instance : DecidableEq Tree := Tree.decEq

/-- The literal `q`. -/
def Tree.lit (q : ℚ) : Tree := .apply (.sum [] q) []

/-- The integers of a tree, in the order of its text: the places of its cells and the trips of its reductions. -/
def Tree.ints : Tree → List ℤ
  | cell _ place => place
  | apply _ operands => operands.flatMap ints
  | fold _ loops body => loops.map Prod.fst ++ body.ints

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

def Reduction.code : Reduction → ℤ
  | add => 0
  | maximum => 1

/-- The *kind* of a tree: all of it but its integers, as a list of numbers. Two trees of one kind are copies of one
computation, and two trees of one kind with the same integers are one tree. -/
def Tree.kind : Tree → List ℤ
  | cell b place => [0, b, place.length]
  | apply h operands => 1 :: h.code ++ (operands.length : ℤ) :: operands.flatMap kind
  | fold op loops body =>
      2 :: op.code :: (loops.length : ℤ) :: loops.flatMap (fun l => (l.2.length : ℤ) :: l.2) ++ body.kind

/-- The whole tree as a list of numbers. Trees are ordered by their codes, so by their kinds first. -/
def Tree.code (t : Tree) : List ℤ := t.kind ++ t.ints

/-! ### The one spelling of a term -/

/-- Sorts by a code. -/
def sortBy {α : Type} (code : α → List ℤ) (l : List α) : List α := l.mergeSort fun a b => code a ≤ code b

/-- A tree as a sum: its operands with their coefficients, and its constant. -/
def Tree.asSum : Tree → List (ℚ × Tree) × ℚ
  | apply (.sum coefficients constant) operands => (coefficients.zip operands, constant)
  | t => ([(1, t)], 0)

/-- The sum of operands with coefficients and a constant. One operand taken once, with no constant, is that operand. -/
def Tree.ofSum (terms : List (ℚ × Tree)) (constant : ℚ) : Tree :=
  match terms with
  | [(q, t)] => if q = 1 ∧ constant = 0 then t else apply (.sum [q] constant) [t]
  | _ => apply (.sum (terms.map Prod.fst) constant) (terms.map Prod.snd)

/-- Adds one operand to a sum in order: it joins the like operand, and a coefficient of zero drops the operand. -/
def insertTerm (q : ℚ) (t : Tree) : List (ℚ × Tree) → List (ℚ × Tree)
  | [] => [(q, t)]
  | (p, s) :: rest =>
      if t.code = s.code then if p + q = 0 then rest else (p + q, s) :: rest
      else if t.code < s.code then (q, t) :: (p, s) :: rest
      else (p, s) :: insertTerm q t rest

def Tree.add (s t : Tree) : Tree :=
  let (terms, c) := s.asSum
  let (more, d) := t.asSum
  ofSum (terms.foldr (fun (q, t) sum => insertTerm q t sum) more) (c + d)

def Tree.scale (q : ℚ) (t : Tree) : Tree :=
  if q = 0 then lit 0 else
  let (terms, c) := t.asSum
  ofSum (terms.map fun (p, t) => (q * p, t)) (q * c)

/-- A tree that is no literal as a scale and factors. The scale of a sum is the coefficient of its first operand, so
`2 * x + 4 * y` is `2` times the one factor `x + 2 * y`. -/
def Tree.asProduct (t : Tree) : ℚ × List Tree :=
  let q := (t.asSum.1.head?.map Prod.fst).getD 1
  match t.scale q⁻¹ with
  | apply .product factors => (q, factors)
  | factor => (q, [factor])

/-- The literal a tree is, if it is one. -/
def Tree.literal? : Tree → Option ℚ
  | apply (.sum [] q) [] => some q
  | _ => none

def Tree.mul (s t : Tree) : Tree :=
  match s.literal?, t.literal? with
  | some q, _ => t.scale q
  | _, some q => s.scale q
  | none, none =>
      let (p, factors) := s.asProduct
      let (q, more) := t.asProduct
      scale (p * q) (apply .product (sortBy code (factors ++ more)))

/-- The operands a tree brings to a maximum. -/
def Tree.asMaximum : Tree → List Tree
  | apply .maximum operands => operands
  | t => [t]

/-- The maximum of operands: its literals are one operand, the largest. -/
def Tree.max (s t : Tree) : Tree :=
  let operands := s.asMaximum ++ t.asMaximum
  let literal := match operands.filterMap literal? with
    | [] => []
    | q :: rest => [lit (rest.foldl Max.max q)]
  match operands.filter (fun t => t.literal?.isNone) ++ literal with
  | [one] => one
  | several => apply .maximum (sortBy code several)

def Tree.divide (s t : Tree) : Tree :=
  match s.literal?, t.literal? with
  | some p, some q => if q = 0 then apply .divide [s, t] else lit (p / q)
  | _, _ => apply .divide [s, t]

def Tree.function (f : Function) (t : Tree) : Tree :=
  match t.literal?.bind f.value with
  | some q => lit q
  | none => apply (.call f) [t]

/-- The one spelling of a term. Two terms are equal by the laws exactly where their spellings are the same tree: that
is step 1 of the proof (`spell_iff`). -/
def spell : Term → Tree
  | .lit q => .lit q
  | .leaf c => .cell c.buffer c.place
  | .add x y => (spell x).add (spell y)
  | .sub x y => (spell x).add ((spell y).scale (-1))
  | .neg x => (spell x).scale (-1)
  | .mul x y => (spell x).mul (spell y)
  | .max x y => (spell x).max (spell y)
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
