import Mathlib.Tactic.MkIffOfInductiveProp
import NormalForm.Meaning

/-!
# What "normal" means

`IsNormal` holds the six conditions, each a definition of its own and each a check that runs. None says how the form is
reached.

The conditions read a kernel *written out*: each name replaced by the value it holds. A value is a tree (`Tree`) whose
reductions stay folded. Its integers are those of the first trip of every loop around it, and beside the tree stands
how far one trip of each loop moves each integer. So a value is one computation and its places, as in the plan.
-/

namespace NormalForm

/-! ### Places and boxes -/

/-- The place `k` trips further. -/
def move (place : List ℤ) (k : ℤ) (step : List ℤ) : List ℤ := List.zipWith (fun x s => x + k * s) place step

/-- Loops from the outermost, each with its number of trips and its step: how far one trip moves each integer. -/
abbrev Box := List (ℕ × List ℤ)

/-- The places of a box in the order its loops walk them, from the place of the first trip. -/
def Box.places (base : List ℤ) : Box → List (List ℤ)
  | [] => [base]
  | (n, step) :: rest => (List.range n).flatMap fun (k : ℕ) => places (move base k step) rest

/-- How far the last trip of every loop is from the first. -/
def Box.reach (width : ℕ) : Box → List ℤ
  | [] => List.replicate width 0
  | (n, step) :: rest => move (reach width rest) (n - 1) step

/-- The loops walk the places upwards, compared integer by integer: one trip of a loop goes further than all the loops
inside it together. -/
def Box.Increasing : Box → Prop
  | [] => True
  | (_, step) :: rest => reach step.length rest < step ∧ Increasing rest

/-- No two neighbours are one loop. They are where every integer reads them only together, as `4 * a + b` with `b` over
four trips. -/
def Box.Apart : Box → Prop
  | (_, step) :: (n, inner) :: rest => step ≠ inner.map ((n : ℤ) * ·) ∧ Apart ((n, inner) :: rest)
  | _ => True

/-- The loops a box of places has in a normal kernel. -/
structure Box.Tight (b : Box) : Prop where
  trips : ∀ l ∈ b, 2 ≤ l.1
  increasing : b.Increasing
  apart : b.Apart

instance Box.decIncreasing : (b : Box) → Decidable b.Increasing
  | [] => isTrue trivial
  | (_, step) :: rest => @instDecidableAnd _ _ (inferInstanceAs (Decidable (reach step.length rest < step)))
      (decIncreasing rest)

instance Box.decApart : (b : Box) → Decidable b.Apart
  | [] | [_] => isTrue trivial
  | (_, step) :: (n, inner) :: rest =>
      @instDecidableAnd _ _ (inferInstanceAs (Decidable (step ≠ inner.map ((n : ℤ) * ·)))) (decApart ((n, inner) :: rest))

instance (b : Box) : Decidable b.Tight :=
  decidable_of_iff ((∀ l ∈ b, 2 ≤ l.1) ∧ b.Increasing ∧ b.Apart)
    ⟨fun ⟨x, y, z⟩ => ⟨x, y, z⟩, fun ⟨x, y, z⟩ => ⟨x, y, z⟩⟩

/-- Every way to write `n` as a product of numbers from two up, in every order. -/
def cuts (n : ℕ) : List (List ℕ) :=
  go n n
where
  go : ℕ → ℕ → List (List ℕ)
    | 0, _ => []
    | fuel + 1, n =>
        if n ≤ 1 then [[]] else
        (List.range (n + 1)).flatMap fun d => if 2 ≤ d ∧ n % d = 0 then (go fuel (n / d)).map (d :: ·) else []

/-- The loops of the given trips that could walk the rows: the step of a loop is what its second trip is from its first.
-/
def boxOf (rows : List (List ℤ)) : List ℕ → Box
  | [] => []
  | n :: rest => (n, move (rows.getD rest.prod []) (-1) (rows.getD 0 [])) :: boxOf rows rest

/-- The rows, two or more, are the places of some box. -/
def FillsBox (rows : List (List ℤ)) : Prop :=
  let sorted := sortBy id rows
  2 ≤ rows.length ∧ rows.Nodup ∧ ∃ ns ∈ cuts rows.length, (boxOf sorted ns).places (sorted.getD 0 []) = sorted

instance (rows : List (List ℤ)) : Decidable (FillsBox rows) := inferInstanceAs (Decidable (_ ∧ _ ∧ _))

/-! ### A kernel written out -/

/-- An index that is a sum of the loops around it: its integer at the first trip of each, and its step along each, from
the outermost. -/
structure Affine where
  first : ℤ
  steps : List ℤ
  deriving DecidableEq, Repr

/-- The sum an index is of the loops around it. `none` for a quotient or a remainder. -/
def Index.affine (axes : List Name) : Index → Option Affine
  | lit n => some ⟨n, axes.map fun _ => 0⟩
  | axis a => if axes.contains a then some ⟨0, axes.map fun b => if a = b then 1 else 0⟩ else none
  | add i j => do let (x, y) := (← i.affine axes, ← j.affine axes); some ⟨x.first + y.first, move x.steps 1 y.steps⟩
  | sub i j => do let (x, y) := (← i.affine axes, ← j.affine axes); some ⟨x.first - y.first, move x.steps (-1) y.steps⟩
  | mul n i => do let x ← i.affine axes; some ⟨n * x.first, x.steps.map (n * ·)⟩
  | div _ _ | mod _ _ => none

/-- The one text of a sum of loops: from the outermost, a coefficient of one left out, the constant last. -/
def Affine.text (axes : List Name) (x : Affine) : Index :=
  let term (n : ℤ) (a : Name) : Index := if n = 1 then .axis a else .mul n (.axis a)
  match (x.steps.zip axes).filter (·.1 ≠ 0) with
  | [] => .lit x.first
  | (n, a) :: rest =>
      let sum := rest.foldl (init := term n a) fun e (n, a) =>
        if n < 0 then .sub e (term (-n) a) else .add e (term n a)
      if x.first = 0 then sum else if x.first < 0 then .sub sum (.lit (-x.first)) else .add sum (.lit x.first)

/-- A loop around a statement, and the trips it takes: a sum of the loops outside it. -/
structure Around where
  axis : Name
  extent : ℕ
  trips : Affine
  deriving DecidableEq, Repr

/-- A value, as a function of the loops around it: its tree at the first trip of each, and how far one trip of each, from
the outermost, moves each integer of the tree. -/
structure Value where
  tree : Tree
  steps : List (List ℤ)
  deriving DecidableEq, Repr

/-- How far one trip of the loop at depth `l` moves the integers. A loop the value does not stand in moves none. -/
def Value.step (v : Value) (l : ℕ) : List ℤ := v.steps.getD l (v.tree.ints.map fun _ => 0)

/-- The value as a list of numbers: its kind first, then its integers, then its steps. -/
def Value.code (v : Value) : List ℤ := v.tree.code ++ v.steps.flatten

/-- A definition of the kernel written out. -/
structure Definition where
  name : Name
  /-- The loops around the place the value is read at. A reduction is read outside the loops it folds. -/
  around : List Around
  /-- The loops a reduction folds. -/
  over : List Around := []
  value : Value
  /-- The operation of an assignment and its operands. -/
  head : Option Head := none
  operands : List Value := []
  /-- The names it reads. -/
  reads : List Name := []
  deriving Repr

/-- One store of the kernel written out, with all the loops around it. -/
structure Nest where
  around : List Around
  buffer : Buffer
  place : List Affine
  value : Value
  reads : List Name
  deriving Repr

/-- The kernel written out: its definitions and its stores, in the order of the text. -/
structure Written where
  definitions : List Definition
  nests : List Nest
  deriving Repr

/-! The text of one operation. An operation stands over names and literals. -/

/-- A sum read as coefficients of names, and a constant. -/
def Expr.asSum : Expr Name → Option (List (ℚ × Name) × ℚ)
  | lit q => some ([], q)
  | leaf v => some ([(1, v)], 0)
  | mul (lit q) (leaf v) => some ([(q, v)], 0)
  | add x y => do let ((s, c), (t, d)) := (← x.asSum, ← y.asSum); some (s ++ t, c + d)
  | sub x y => do let ((s, c), (t, d)) := (← x.asSum, ← y.asSum); some (s ++ t.map (fun (q, v) => (-q, v)), c - d)
  | _ => none

/-- The one text of a sum: a coefficient of one left out, a negative one subtracted, the constant last. -/
def sumText (terms : List (ℚ × Name)) (constant : ℚ) : Expr Name :=
  let term (q : ℚ) (v : Name) : Expr Name := if q = 1 then .leaf v else .mul (.lit q) (.leaf v)
  match terms with
  | [] => .lit constant
  | (q, v) :: rest =>
      let sum := rest.foldl (init := term q v) fun e (q, v) =>
        if q < 0 then .sub e (term (-q) v) else .add e (term q v)
      if constant = 0 then sum else if constant < 0 then .sub sum (.lit (-constant)) else .add sum (.lit constant)

/-- A name or a literal. -/
def Expr.isOperand : Expr Name → Bool
  | lit _ | leaf _ => true
  | _ => false

def Expr.factors : Expr Name → List (Expr Name)
  | mul x y => x.factors ++ y.factors
  | e => [e]

def Expr.largestOf : Expr Name → List (Expr Name)
  | max x y => x.largestOf ++ y.largestOf
  | e => [e]

/-- The operation an expression is, with its operands. `none` where it is more than one operation, or not in the one
text of it: a product and a maximum list all their operands from the left. -/
def Expr.operation (e : Expr Name) : Option (Head × List (Expr Name)) :=
  let listed (h : Head) (join : Expr Name → Expr Name → Expr Name) (operands : List (Expr Name)) :=
    if operands.all Expr.isOperand ∧ some e = operands.tail.foldl (fun x y => x.map (join · y)) operands.head? then
      some (h, operands)
    else none
  let sum := do
    let (terms, constant) ← e.asSum
    if e = sumText terms constant then
      some (Head.sum (terms.map Prod.fst) constant, terms.map fun t => leaf t.2)
    else none
  match e with
  | mul (lit _) _ => sum
  | mul _ _ => listed .product mul e.factors
  | max _ _ => listed .maximum max e.largestOf
  | div x y => if x.isOperand ∧ y.isOperand then some (.divide, [x, y]) else none
  | call f x => if x.isOperand then some (.call f, [x]) else none
  | _ => sum

/-- The value of a name or a literal, `depth` loops deep. -/
def operandValue (definitions : List Definition) (depth : ℕ) : Expr Name → Option Value
  | .lit q => some ⟨.lit q, List.replicate depth []⟩
  | .leaf v => do
      let d ← definitions.find? (·.name = v)
      some ⟨d.value.tree, (List.range depth).map d.value.step⟩
  | _ => none

/-- An operation of operands that stand `depth` loops deep. -/
def Value.ofOperands (h : Head) (operands : List Value) (depth : ℕ) : Value :=
  ⟨.apply h (operands.map tree), (List.range depth).map fun l => operands.flatMap (·.step l)⟩

/-- The reduction of a value over the loops `over`, `depth` loops deep. -/
def Value.ofFold (op : Reduction) (over : List Around) (v : Value) (depth : ℕ) : Value :=
  ⟨.fold op (over.zipIdx.map fun (l, i) => (l.trips.first, v.step (depth + i))) v.tree,
    (List.range depth).map fun l => over.map (·.trips.steps.getD l 0) ++ v.step l⟩

/-- The names a list of expressions reads. -/
def namesOf (es : List (Expr Name)) : List Name := es.filterMap fun | .leaf v => some v | _ => none

/-- An index in its one text, as the sum it is. -/
def readIndex (around : List Around) (i : Index) : Option Affine := do
  let axes := around.map Around.axis
  let x ← i.affine axes
  if i = x.text axes then some x else none

mutual

/-- Writes a statement out. `around` is the loops around it from the outermost, and `definitions` all ahead of it.
`none` where an index is no sum of loops, or an index or an operation is not in its one text. -/
def Stmt.written (around : List Around) (definitions : List Definition) : Stmt → Option Written
  | .loop a extent range body => do
      let trips ← match range with
        | none => some ⟨extent, around.map fun _ => 0⟩
        | some e => do
            let x ← readIndex around e
            -- a range that does not change is no range
            if x.steps.all (· = 0) then none else some x
      writtenAll (around ++ [⟨a, extent, trips⟩]) definitions body
  | .load v b index => do
      let place ← index.mapM (readIndex around)
      let value : Value :=
        ⟨.cell b (place.map Affine.first), (List.range around.length).map fun l => place.map (·.steps.getD l 0)⟩
      some ⟨[{ name := v, around, value }], []⟩
  | .assign v e => do
      let (head, operands) ← e.operation
      let values ← operands.mapM (operandValue definitions around.length)
      some ⟨[{ name := v, around, value := .ofOperands head values around.length, head := some head, operands := values,
               reads := namesOf operands }], []⟩
  | .accum v op e over => do
      let depth := around.length - over.length
      let folded := around.drop depth
      let .leaf u := e | none
      let value ← operandValue definitions around.length e
      -- the loops of one reduction have ranges that end at sums of the loops outside it
      if folded.any (fun l => (l.trips.steps.drop depth).any (· ≠ 0)) then none else
      some ⟨[{ name := v, around := around.take depth, over := folded, value := .ofFold op folded value depth,
               reads := [u] }], []⟩
  | .write b index e => do
      let place ← index.mapM (readIndex around)
      some ⟨[], [⟨around, b, place, ← operandValue definitions around.length e, namesOf [e]⟩]⟩

def writtenAll (around : List Around) (definitions : List Definition) : List Stmt → Option Written
  | [] => some ⟨[], []⟩
  | s :: rest => do
      let one ← s.written around definitions
      let more ← writtenAll around (definitions ++ one.definitions) rest
      some ⟨one.definitions ++ more.definitions, one.nests ++ more.nests⟩

end

/-- The kernel written out. -/
def Kernel.written (K : Kernel) : Option Written := writtenAll [] [] K.body

/-- The integer at a trip of each loop. -/
def Affine.at_ (x : Affine) (p : List ℤ) : ℤ := x.first + (List.zipWith (· * ·) p x.steps).sum

/-- Every trip of the loops around, each as a list of coordinates from the outermost. -/
def points (around : List Around) : List (List ℤ) :=
  around.foldl (init := [[]]) fun ps l =>
    ps.flatMap fun p => (List.range (l.trips.at_ p).toNat).map fun (t : ℕ) => p ++ [(t : ℤ)]

/-! ### 1. Expressions have their canonical spelling -/

/-- An operation over its operands is in its one spelling. No operand joins the operation, no literal can be computed,
and a scale stands outside a product. -/
def Head.spelled : Head → List Tree → Bool
  | .sum coefficients constant, operands =>
      -- a sum of sums is one sum; one operand taken once is no sum
      coefficients ≠ [] ∧ 0 ∉ coefficients ∧ (operands.all fun t => !(t matches .apply (.sum ..) _)) ∧
        ¬ (coefficients = [1] ∧ constant = 0)
  | .product, operands =>
      -- a factor that is a sum has the coefficient one on its first operand: any other scale stands on the product
      2 ≤ operands.length ∧ operands.all fun
        | .apply .product _ => false
        | .apply (.sum coefficients _) _ => coefficients.head? = some 1
        | _ => true
  | .maximum, operands =>
      2 ≤ operands.length ∧ (operands.all fun t => !(t matches .apply .maximum _)) ∧
        (operands.filterMap Tree.literal?).length ≤ 1
  | .divide, operands =>
      match operands.map Tree.literal? with
        | [some _, some q] => q = 0
        | _ => true
  | .call f, operands => operands.all fun t => (t.literal?.bind f.value).isNone

/-- The reduction that folds the operands of an operation. `multiply` has none. -/
def Head.reduction? : Head → Option Reduction
  | .sum .. => some .add
  | .maximum => some .maximum
  | _ => none

/-- A reduction folds one operand of its operation: a sum folds no sum, so no literal factor either, and a maximum no
maximum. Any other tree passes. -/
def Tree.foldSpelled : Tree → Bool
  | .fold _ _ (.apply (.sum [] _) _) => false
  | .fold .add _ (.apply (.sum ..) _) | .fold .add _ (.fold .add ..) => false
  | .fold .maximum _ (.apply .maximum _) | .fold .maximum _ (.fold .maximum ..) => false
  | _ => true

/-- **Condition 1.** Every definition is one operation in its one spelling. That each statement holds one operation, in
the one text of it, is what `Kernel.written` reads. -/
@[mk_iff]
structure Spelled (w : Written) : Prop where
  operation : ∀ d ∈ w.definitions, ∀ h ∈ d.head, h.spelled (d.operands.map Value.tree)
  /-- A sum merges like operands. -/
  merged : ∀ d ∈ w.definitions, (d.head.bind Head.reduction?) = some .add → d.operands.Nodup
  reduction : ∀ d ∈ w.definitions, d.value.tree.foldSpelled

instance (w : Written) : Decidable (Spelled w) := decidable_of_iff _ (spelled_iff w).symm

/-! ### 2. Every value is computed once, at the shallowest scope that can hold it -/

/-- **Condition 2.** -/
@[mk_iff]
structure ComputedOnce (w : Written) : Prop where
  /-- Every value is read. -/
  read : ∀ d ∈ w.definitions, d.name ∈ w.definitions.flatMap (·.reads) ++ w.nests.flatMap (·.reads)
  /-- It reads the innermost loop around it, so no shallower scope can hold it. -/
  shallowest : ∀ d ∈ w.definitions, d.around ≠ [] → ∃ s ∈ d.value.step (d.around.length - 1), s ≠ 0
  /-- No two definitions in one scope have one value. -/
  once : (w.definitions.map fun d => (d.around.map Around.axis, d.value)).Nodup

instance (w : Written) : Decidable (ComputedOnce w) := decidable_of_iff _ (computedOnce_iff w).symm

/-! ### 3. Like operands that fill a box are one reduction -/

/-- The kind of an operand to a reduction by `op`: that of what it folds, where it is such a reduction itself. -/
def Tree.kindIn (op : Reduction) : Tree → List ℤ
  | .fold o loops body => if o = op then body.kind else (Tree.fold o loops body).kind
  | t => t.kind

/-- The kind of an operand to an operation. -/
def Head.kindOf (h : Head) (t : Tree) : List ℤ :=
  match h.reduction? with
  | some op => t.kindIn op
  | none => t.kind

def Tree.foldsBy (op : Reduction) : Tree → Bool
  | .fold o _ _ => o = op
  | _ => false

/-- The operands are the places of a box: the loops around them move them all alike, and their integers are its places.
-/
def ValuesFillBox (vs : List Value) : Prop :=
  (∀ v ∈ vs, ∀ u ∈ vs, v.steps = u.steps) ∧ FillsBox (vs.map (·.tree.ints))

instance (vs : List Value) : Decidable (ValuesFillBox vs) := inferInstanceAs (Decidable (_ ∧ _))

/-- Like operands of one operation: one alone, or operands that are no reduction and fill no box. -/
def LikeOperands (op : Reduction) (vs : List Value) : Prop :=
  vs.length = 1 ∨ ((∀ v ∈ vs, v.tree.foldsBy op = false) ∧ ¬ ValuesFillBox vs)

instance (op : Reduction) (vs : List Value) : Decidable (LikeOperands op vs) := inferInstanceAs (Decidable (_ ∨ _))

/-- The operands of an operation with their coefficients. -/
def Definition.scaled (d : Definition) : List (ℚ × Value) :=
  match d.head with
  | some (.sum coefficients _) => coefficients.zip d.operands
  | _ => d.operands.map fun v => (1, v)

/-- The loops a reduction folds at a trip of each loop around it, without those that take one trip there. -/
def Definition.boxAt (d : Definition) (p : List ℤ) : Box :=
  match d.value.tree with
  | .fold _ loops _ =>
      ((d.over.zip loops).map fun (l, _, step) => ((l.trips.at_ p).toNat, step)).filter (·.1 ≠ 1)
  | _ => []

/-- **Condition 3.** -/
@[mk_iff]
structure Reduced (w : Written) : Prop where
  /-- The operands of one kind and one coefficient are one reduction where they fill a box, and stay operands where they
  do not. -/
  like : ∀ d ∈ w.definitions, ∀ h ∈ d.head, ∀ op ∈ h.reduction?, ∀ x ∈ d.scaled,
    LikeOperands op ((d.scaled.filter fun y => y.1 = x.1 ∧ h.kindOf y.2.tree = h.kindOf x.2.tree).map Prod.snd)
  /-- A reduction folds the fewest loops, at every trip of the loops around it. -/
  fewest : ∀ d ∈ w.definitions, ∀ p ∈ points d.around, (d.boxAt p).Tight
  /-- At one trip of the loops around it, every loop it folds takes two trips or more. -/
  taken : ∀ d ∈ w.definitions, ∃ p ∈ points d.around, (d.boxAt p).length = d.over.length
  /-- The extent of a loop is the most trips it takes. -/
  extent : ∀ d ∈ w.definitions, ∀ l ∈ d.over, ∃ p ∈ points d.around, l.trips.at_ p = l.extent

instance (w : Written) : Decidable (Reduced w) := decidable_of_iff _ (reduced_iff w).symm

/-! ### 4. Output cells that fill a box are one nest -/

/-- The integers of a store at the first trip of its loops: the cell it stores, then those of the value. -/
def Nest.base (n : Nest) : List ℤ := n.place.map Affine.first ++ n.value.tree.ints

/-- The loops of a store. -/
def Nest.box (n : Nest) : Box :=
  n.around.zipIdx.map fun (l, i) => (l.extent, n.place.map (·.steps.getD i 0) ++ n.value.step i)

/-- One row for each cell of a store: the cell, then the integers of what it holds. -/
def Nest.rows (n : Nest) : List (List ℤ) := n.box.places n.base

/-- The term of a tree with the integers `ints`: every reduction is its operation over its trips. -/
def Tree.termAt : Tree → List ℤ → Term
  | cell b _, ints => .leaf ⟨b, ints⟩
  | apply h operands, ints =>
      let terms := go operands ints
      match h, terms with
      | .sum coefficients constant, _ =>
          (coefficients.zip terms).foldl (fun e (q, t) => .add e (.mul (.lit q) t)) (.lit constant)
      | .product, t :: rest => rest.foldl .mul t
      | .maximum, t :: rest => rest.foldl .max t
      | .divide, [s, t] => .div s t
      | .call f, [t] => .call f t
      | _, _ => .lit 0
  | fold op loops body, ints =>
      let trips := ints.take loops.length
      let box : Box := (trips.zip loops).map fun (n, _, step) => (n.toNat, step)
      match (box.places (ints.drop loops.length)).map body.termAt with
      | t :: rest => rest.foldl op.apply t
      | [] => .lit 0
where
  go : List Tree → List ℤ → List Term
    | [], _ => []
    | t :: rest, ints => t.termAt (ints.take t.ints.length) :: go rest (ints.drop t.ints.length)

/-- Whether a tree with the integers `ints` can stand in a normal kernel: its loads are inside the buffers, each loop
takes a trip, and each reduction folds the fewest loops. -/
def Tree.legalAt (inputs : List (Buffer × List ℕ)) : Tree → List ℤ → Bool
  | cell b _, ints => (inputs.lookup b).any (inside · ints)
  | apply _ operands, ints => go operands ints
  | fold _ loops body, ints =>
      let trips := ints.take loops.length
      let box : Box := (trips.zip loops).map fun (n, _, step) => (n.toNat, step)
      trips.all (1 ≤ ·) && decide (Box.Tight (box.filter (·.1 ≠ 1))) &&
        (box.places (ints.drop loops.length)).all (body.legalAt inputs)
where
  go : List Tree → List ℤ → Bool
    | [], _ => true
    | t :: rest, ints => t.legalAt inputs (ints.take t.ints.length) && go rest (ints.drop t.ints.length)

/-- The entries of the table that rows of a store give. -/
def Nest.entries (n : Nest) (rows : List (List ℤ)) : List (Cell × Term) :=
  rows.map fun row => (⟨n.buffer, row.take n.place.length⟩, n.value.tree.termAt (row.drop n.place.length))

/-- The rows of `m` more trips of loop `j` of a store, ahead of its first trip or behind its last. -/
def Nest.further (n : Nest) (j m : ℕ) (ahead : Bool) : List (List ℤ) :=
  match n.box[j]? with
  | none => []
  | some (trips, step) =>
      Box.places (move n.base (if ahead then -m else trips) step) (n.box.set j (m, step))

/-- One store goes on where another ends: some more trips of one of its loops store what `other` stores. So the two are
one store. Under a range the first row is such a store: its reductions take one trip, and stand unfolded. -/
def Nest.GoesOn (inputs : List (Buffer × List ℕ)) (n other : Nest) : Prop :=
  n.buffer = other.buffer ∧ ∃ j ∈ List.range n.box.length, ∃ m ∈ List.range (other.rows.length + 1),
    ∃ ahead ∈ [true, false],
      let rows := n.further j m ahead
      rows.length = other.rows.length ∧
      Box.Increasing (n.box.modify j fun (trips, step) => (trips + m, step)) ∧
      (∀ row ∈ rows, n.value.tree.legalAt inputs (row.drop n.place.length)) ∧
      inOrder (n.entries rows) = inOrder (other.entries other.rows)

instance (inputs : List (Buffer × List ℕ)) (n other : Nest) : Decidable (n.GoesOn inputs other) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- Two stores hold copies of one computation: one buffer, and values of one kind. -/
def Nest.alike (n other : Nest) : Bool := n.buffer = other.buffer ∧ n.value.tree.kind = other.value.tree.kind

/-- **Condition 4.** That no index holds a quotient is what `Kernel.written` reads. -/
@[mk_iff]
structure Nested (inputs : List (Buffer × List ℕ)) (w : Written) : Prop where
  /-- The cells that hold copies of one computation are one nest where they fill a box, and each a store of its own under
  no loop where they do not. -/
  like : ∀ n ∈ w.nests, (w.nests.filter n.alike).length = 1 ∨
    ((∀ m ∈ w.nests.filter n.alike, m.around = []) ∧ ¬ FillsBox ((w.nests.filter n.alike).map Nest.base))
  /-- A nest has the fewest loops, and walks its cells upwards. -/
  fewest : ∀ n ∈ w.nests, n.box.Tight
  /-- No nest goes on where another ends. -/
  apart : ∀ i ∈ List.range w.nests.length, ∀ j ∈ List.range w.nests.length, i ≠ j →
    ∀ n ∈ w.nests[i]?, ∀ m ∈ w.nests[j]?, ¬ n.GoesOn inputs m

instance (inputs : List (Buffer × List ℕ)) (w : Written) : Decidable (Nested inputs w) := decidable_of_iff _ (nested_iff inputs w).symm

/-! ### 5. Nests share every loop they can -/

/-- The statements of the kernel or of one loop, and the names of the loops around them from the outermost. -/
structure Scope where
  axes : List Name
  statements : List Stmt

mutual

/-- Every scope in a statement that stands under the loops `axes`. -/
def Stmt.scopes (axes : List Name) : Stmt → List Scope
  | .loop a _ _ body => ⟨axes ++ [a], body⟩ :: scopesAll (axes ++ [a]) body
  | _ => []

def scopesAll (axes : List Name) : List Stmt → List Scope
  | [] => []
  | s :: rest => s.scopes axes ++ scopesAll axes rest

end

/-- Every scope of a kernel. -/
def Kernel.scopes (K : Kernel) : List Scope := ⟨[], K.body⟩ :: scopesAll [] K.body

/-- The extent of a loop that stores. -/
def Stmt.storeExtent? : Stmt → Option ℕ
  | .loop _ extent _ body => if storesAny body then some extent else none
  | _ => none

mutual

/-- The reductions in a statement that fold the loop `a`. -/
def Stmt.folding (a : Name) : Stmt → List Name
  | .loop _ _ _ body => foldingAll a body
  | .accum v _ _ over => if over.contains a then [v] else []
  | _ => []

def foldingAll (a : Name) : List Stmt → List Name
  | [] => []
  | s :: rest => s.folding a ++ foldingAll a rest

end

/-- A loop that stores folds nothing, and one that does not store folds something. -/
def Stmt.storesOrFolds : Stmt → Bool
  | .loop a _ _ body => storesAny body = (foldingAll a body).isEmpty
  | _ => true

/-- The names a value is computed from, at any depth. -/
def Written.below (w : Written) (v : Name) : List Name :=
  let all := w.definitions.foldl (init := []) fun (known : List (Name × List Name)) d =>
    (d.name, d.reads ++ d.reads.flatMap fun u => (known.lookup u).getD []) :: known
  (all.lookup v).getD []

/-- Reductions of one scope that share a loop, and the *walk* of that loop: its extent, and its trips as a sum of the
loops around it. Loops of one walk are over one range. -/
structure Shared where
  walk : List ℤ
  reductions : List Name
  deriving DecidableEq, Repr

/-- The reduce loops of a scope. -/
def sharedLoops (w : Written) (scope : List Stmt) : List Shared :=
  scope.filterMap fun
    | .loop a extent _ body => do
        let v ← (foldingAll a body).head?
        let l ← (w.definitions.find? (·.name = v)).bind fun d => d.over.find? (·.axis = a)
        some ⟨(extent : ℤ) :: l.trips.first :: l.trips.steps, foldingAll a body⟩
    | _ => none

/-- How many loops of a walk the longest chain that ends in `s` holds. In a chain each loop has a reduction that the
next one reads. A chain is no longer than `fuel`. -/
def chain (w : Written) (walk : List ℤ) (all : List Shared) : ℕ → Shared → ℕ
  | 0, _ => 0
  | fuel + 1, s =>
      let ahead := all.filter fun r => r ≠ s ∧ s.reductions.any fun v => r.reductions.any (w.below v).contains
      (if s.walk = walk then 1 else 0) + ((ahead.map (chain w walk all fuel)).foldl Max.max 0)

/-- The reduce loops of one scope are shared as far as they can be. The walks are taken from the least. For each, the
loops of the lesser walks stand as they are, and every other reduction as a loop of its own. The place of a reduction
is then the number of loops of its walk on the longest chain that ends in it. Two reductions of a walk stand in one loop
exactly where they have one place. -/
def ReductionsShared (w : Written) (loops : List Shared) : Prop :=
  ∀ s ∈ loops,
    let apart := loops.flatMap fun r => if r.walk < s.walk then [r] else r.reductions.map fun v => ⟨r.walk, [v]⟩
    let place (v : Name) := chain w s.walk apart apart.length ⟨s.walk, [v]⟩
    ∀ r ∈ loops, r.walk = s.walk → ∀ v ∈ s.reductions, ∀ u ∈ r.reductions, (r = s ↔ place u = place v)

instance (w : Written) (loops : List Shared) : Decidable (ReductionsShared w loops) :=
  inferInstanceAs (Decidable (∀ s ∈ loops, _))

/-- **Condition 5.** -/
@[mk_iff]
structure LoopsShared (K : Kernel) (w : Written) : Prop where
  /-- Two nests share their loops from the outermost as long as those have one extent: beside a loop that stores stands
  no other of its extent. -/
  stores : ∀ scope ∈ K.scopes, (scope.statements.filterMap Stmt.storeExtent?).Nodup
  /-- A loop stores or folds, and not both. -/
  pure : ∀ scope ∈ K.scopes, ∀ s ∈ scope.statements, s.storesOrFolds
  /-- Reductions side by side over one range are one loop. -/
  reductions : ∀ scope ∈ K.scopes, ReductionsShared w (sharedLoops w scope.statements)

instance (K : Kernel) (w : Written) : Decidable (LoopsShared K w) := decidable_of_iff _ (loopsShared_iff K w).symm

/-! ### 6. Statements and names follow the canonical order -/

mutual

/-- The names a statement reads that it does not define. -/
def Stmt.reads : Stmt → List Name
  | .loop _ _ _ body => (readsAll body).filter fun v => !(valuesAll body).contains v
  | .assign _ e | .accum _ _ e _ => names e
  | .write _ _ e => names e
  | .load .. => []
where
  names : Expr Name → List Name
    | .leaf v => [v]
    | .lit _ => []
    | .neg x | .call _ x => names x
    | .add x y | .sub x y | .mul x y | .max x y | .div x y => names x ++ names y

def readsAll : List Stmt → List Name
  | [] => []
  | s :: rest => s.reads ++ readsAll rest

end

/-- What orders a statement among those of its scope, as a list of numbers. It reads no name. First stand the values, by
their codes; then the reduce loops, by the reductions they hold; then the updates of reductions, by what those come to;
then the stores, by their cells; then the loops that store, by their extents. -/
def Stmt.key (w : Written) (axes : List Name) : Stmt → List ℤ
  | .load v _ _ | .assign v _ => 0 :: code v
  | .loop a extent _ body =>
      if storesAny body then [4, extent] else 1 :: (sortBy id ((foldingAll a body).map code)).flatten
  | .accum v _ _ _ => 2 :: code v
  | .write b index _ => 3 :: b :: (index.filterMap (Index.affine axes)).flatMap fun x => x.first :: x.steps
where
  code (v : Name) : List ℤ := ((w.definitions.find? (·.name = v)).map (·.value.code)).getD []

/-- Each statement is the least of those that could stand in its place: of the statements from there on that read
nothing defined from there on. -/
def InKeyOrder (w : Written) (axes : List Name) : List Stmt → Prop
  | [] => True
  | s :: rest =>
      (∀ t ∈ rest, (∀ v ∈ t.reads, ∀ r ∈ s :: rest, v ∉ r.values) → s.key w axes ≤ t.key w axes) ∧
        InKeyOrder w axes rest

instance decInKeyOrder (w : Written) (axes : List Name) : (l : List Stmt) → Decidable (InKeyOrder w axes l)
  | [] => isTrue trivial
  | _ :: rest => @instDecidableAnd _ _ (inferInstanceAs (Decidable (∀ t ∈ rest, _ → _))) (decInKeyOrder w axes rest)

/-- An operation whose operands have no order. -/
def Head.unordered : Head → Bool
  | .sum .. | .product | .maximum => true
  | .divide | .call _ => false

/-- **Condition 6.** -/
@[mk_iff]
structure Ordered (K : Kernel) (w : Written) : Prop where
  /-- Loops are named by their place in the text, and so are values. -/
  axes : axesAll K.body = List.range (axesAll K.body).length
  values : valuesAll K.body = List.range (valuesAll K.body).length
  /-- The operands of a sum, a product and a maximum stand in the order of their codes. -/
  operands : ∀ d ∈ w.definitions, ∀ h ∈ d.head, h.unordered → (d.operands.map Value.code).Pairwise (· ≤ ·)
  statements : ∀ scope ∈ K.scopes, InKeyOrder w scope.axes scope.statements

instance (K : Kernel) (w : Written) : Decidable (Ordered K w) := decidable_of_iff _ (ordered_iff K w).symm

/-! ### A normal kernel -/

/-- A kernel is normal when it can be written out and the six conditions hold. -/
def IsNormal (K : Kernel) : Prop :=
  ∃ w ∈ K.written, Spelled w ∧ ComputedOnce w ∧ Reduced w ∧ Nested K.inputs w ∧ LoopsShared K w ∧ Ordered K w

instance (K : Kernel) : Decidable (IsNormal K) :=
  inferInstanceAs (Decidable (∃ w ∈ K.written, _))

/-! ### Regular kernels

The six conditions alone do not fix a kernel: `Examples` holds pairs of normal kernels with one table. In each pair, two
parts that are copies of one computation change places, or a loop has too few rows to say what reads it. A kernel with
none of that is *regular*. `Examples` holds a whole attention that is. -/

/-- The integers of a value at a trip of each loop. -/
def Value.intsAt (v : Value) (p : List ℤ) : List ℤ :=
  p.zipIdx.foldl (fun ints (k, l) => move ints k (v.step l)) v.tree.ints

/-- With the integers `ints`, every loop a tree folds takes two trips or more. So no reduction is just its operand. -/
def Tree.fullAt : Tree → List ℤ → Bool
  | cell .., _ => true
  | apply _ operands, ints => go operands ints
  | fold _ loops body, ints =>
      let trips := ints.take loops.length
      let box : Box := (trips.zip loops).map fun (n, _, step) => (n.toNat, step)
      trips.all (2 ≤ ·) && (box.places (ints.drop loops.length)).all body.fullAt
where
  go : List Tree → List ℤ → Bool
    | [], _ => true
    | t :: rest, ints => t.fullAt (ints.take t.ints.length) && go rest (ints.drop t.ints.length)

/-- Whether every reduction a store reads takes two trips or more at a trip of the loops around the store. -/
def Nest.fullAt (n : Nest) (p : List ℤ) : Bool := n.value.tree.fullAt (n.value.intsAt p)

/-- Whether a reduction of the kernel has a range. -/
def Written.ranged (w : Written) : Bool :=
  w.definitions.any fun d => d.over.any fun l => l.trips.steps.any (· ≠ 0)

/-- No two parts of the kernel that could change places are copies of one computation, and enough rows show what every
integer reads. -/
@[mk_iff]
structure RegularWritten (w : Written) : Prop where
  /-- Two operands of a sum, a product or a maximum are of two kinds. A product may take one value twice. -/
  operands : ∀ d ∈ w.definitions, ∀ h ∈ d.head, h.unordered → d.operands.Pairwise fun u v =>
    h.kindOf u.tree ≠ h.kindOf v.tree ∨ (h = .product ∧ u = v)
  /-- Two stores of one buffer hold values of two kinds, in a kernel with no range. -/
  stores : w.nests.Pairwise fun n m => n.buffer = m.buffer → n.value.tree.kind ≠ m.value.tree.kind ∧ w.ranged = false
  /-- Every reduction takes two trips or more in every row, or in every row but the first of one loop, of three trips or
  more. The causal mask is the second case. -/
  rows : ∀ n ∈ w.nests, (∀ p ∈ points n.around, n.fullAt p) ∨
    ∃ j ∈ List.range n.around.length, (∃ l ∈ n.around[j]?, 3 ≤ l.extent) ∧
      ∀ p ∈ points n.around, p.getD j 0 ≠ 0 → n.fullAt p

instance (w : Written) : Decidable (RegularWritten w) := decidable_of_iff _ (regularWritten_iff w).symm

/-- See above. -/
def Regular (K : Kernel) : Prop := ∃ w ∈ K.written, RegularWritten w

instance (K : Kernel) : Decidable (Regular K) := inferInstanceAs (Decidable (∃ w ∈ K.written, _))

end NormalForm
