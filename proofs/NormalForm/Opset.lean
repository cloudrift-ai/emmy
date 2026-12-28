import Mathlib.Data.Rat.Sqrt

/-!
# The kernels in scope

A kernel is a Loop IR body: a list of statements over buffers of fixed sizes. This file holds the statements, the
expressions, how a kernel runs, and what makes one well formed.

A kernel runs on symbols. A load gives the input cell itself, and an operation gives the expression it is, so every
output cell ends up holding one expression of the input cells: a `Term`.

Names are numbers. The names of loops, of values and of buffers are three separate sets.
-/

namespace NormalForm

/-- The name of a loop or of a value. -/
abbrev Name := ℕ

/-- The name of a buffer. -/
abbrev Buffer := ℕ

/-- One cell of a buffer. -/
structure Cell where
  buffer : Buffer
  place : List ℤ
  deriving DecidableEq, Repr

/-! ### Expressions -/

/-- An integer read off the loops: where a load reads, where a store writes, where a range ends. -/
inductive Index
  | lit (n : ℤ)
  | axis (a : Name)
  | add (i j : Index)
  | sub (i j : Index)
  /-- The product by an integer literal, which may be negative. -/
  | mul (n : ℤ) (i : Index)
  /-- The quotient by a positive literal, rounded down. -/
  | div (i : Index) (n : ℕ)
  /-- The remainder by a positive literal. -/
  | mod (i : Index) (n : ℕ)
  /-- The smaller of two indices, and the larger: a clamp. -/
  | min (i j : Index)
  | max (i j : Index)
  deriving DecidableEq, Repr

/-- The opaque operations, each of one operand. -/
inductive Function
  | exp | rsqrt | silu | sin | cos
  /-- Any other function, by its number. The laws know nothing of it, not even its value on a literal. -/
  | other (name : ℕ)
  deriving DecidableEq, Repr

/-- An expression over leaves: over names in a statement, over input cells in the meaning of a kernel. -/
inductive Expr (α : Type)
  | lit (q : ℚ)
  | leaf (a : α)
  | add (x y : Expr α)
  | sub (x y : Expr α)
  | neg (x : Expr α)
  | mul (x y : Expr α)
  | max (x y : Expr α)
  | div (x y : Expr α)
  | call (f : Function) (x : Expr α)
  deriving DecidableEq, Repr

/-- What an output cell holds: an expression of the input cells. -/
abbrev Term := Expr Cell

/-! ### Statements -/

/-- The operations a reduction folds by. -/
inductive Reduction
  | add | maximum
  deriving DecidableEq, Repr

/-- The statements. A loop over a whole axis and a loop with a range are the two cases of `loop`, and a `Let` of a literal
is the `assign` of one. -/
inductive Stmt
  /-- `for a in 0..extent:`, or `for a in 0..range of extent:` -/
  | loop (axis : Name) (extent : ℕ) (range : Option Index) (body : List Stmt)
  /-- `v = load B[index]` -/
  | load (value : Name) (buffer : Buffer) (index : List Index)
  /-- `v = e` -/
  | assign (value : Name) (e : Expr Name)
  /-- `v = i <= j ? x : y`. The test reads loops and literals, never a buffer. -/
  | choose (value : Name) (i j : Index) (x y : Expr Name)
  /-- `v <- op(v, e) over a, b`, the loops it folds from the outermost -/
  | accum (value : Name) (op : Reduction) (e : Expr Name) (over : List Name)
  /-- `B[index] = e` -/
  | write (buffer : Buffer) (index : List Index) (e : Expr Name)
  deriving Repr

/-- A kernel: its input and output buffers with their sizes, and its body. -/
structure Kernel where
  inputs : List (Buffer × List ℕ)
  outputs : List (Buffer × List ℕ)
  body : List Stmt
  deriving Repr

/-! ### How a kernel runs -/

/-- The index at the given trip of each loop. `none` where it names no loop around it or divides by zero. -/
def Index.eval (at_ : List (Name × ℤ)) : Index → Option ℤ
  | lit n => some n
  | axis a => at_.lookup a
  | add i j => return (← i.eval at_) + (← j.eval at_)
  | sub i j => return (← i.eval at_) - (← j.eval at_)
  | mul n i => return n * (← i.eval at_)
  | div i n => do if n = 0 then none else return (← i.eval at_) / (n : ℤ)
  | mod i n => do if n = 0 then none else return (← i.eval at_) % (n : ℤ)
  | min i j => return Min.min (← i.eval at_) (← j.eval at_)
  | max i j => return Max.max (← i.eval at_) (← j.eval at_)

/-- The expression of a statement with each leaf replaced by what `f` gives for it. -/
def Expr.subst {α β : Type} (f : α → Option (Expr β)) : Expr α → Option (Expr β)
  | lit q => some (lit q)
  | leaf a => f a
  | add x y => return add (← x.subst f) (← y.subst f)
  | sub x y => return sub (← x.subst f) (← y.subst f)
  | neg x => return neg (← x.subst f)
  | mul x y => return mul (← x.subst f) (← y.subst f)
  | max x y => return max (← x.subst f) (← y.subst f)
  | div x y => return div (← x.subst f) (← y.subst f)
  | call g x => return call g (← x.subst f)

/-- What a name holds while the kernel runs. `over` is the loops a reduction folds, and empty for any other value. -/
structure Held where
  name : Name
  term : Term
  over : List Name

/-- The term a name holds. A reduction is read only after the loops it folds. -/
def read (at_ : List (Name × ℤ)) (held : List Held) (v : Name) : Option Term := do
  let h ← held.find? (·.name = v)
  if h.over.any (fun a => (at_.lookup a).isSome) then none else some h.term

/-- Whether `place` is a cell of a buffer of the given sizes. -/
def inside (sizes : List ℕ) (place : List ℤ) : Bool :=
  place.length = sizes.length && (place.zip sizes).all fun (i, n) => 0 ≤ i && i < n

/-- The cell of one of the `buffers` that an index names. `none` where it is outside the buffer. -/
def cellAt (buffers : List (Buffer × List ℕ)) (at_ : List (Name × ℤ)) (b : Buffer) (index : List Index) :
    Option Cell := do
  let place ← index.mapM (Index.eval at_)
  if inside (← buffers.lookup b) place then some ⟨b, place⟩ else none

/-- One more trip of a reduction. -/
def Reduction.apply : Reduction → Term → Term → Term
  | add => Expr.add
  | maximum => Expr.max

/-- What a kernel starts a reduction by `maximum` from: `-1e30`, as the `f64` nearest to it. A kernel that spells `-1e30`
holds the same number. -/
def maximumStart : ℚ := -1000000000000000019884624838656

/-- The first trip of a reduction. A sum starts from zero, which adds nothing. What a maximum starts from is one of its
operands. -/
def Reduction.start : Reduction → Term → Term
  | add, t => t
  | maximum, t => .max (.lit maximumStart) t

/-- A reduction takes one more operand. -/
def accumulate (held : List Held) (v : Name) (op : Reduction) (over : List Name) (t : Term) : List Held :=
  if held.any (·.name = v) then
    held.map fun h => if h.name = v then { h with term := op.apply h.term t } else h
  else ⟨v, op.start t, over⟩ :: held

mutual

/-- Runs one statement at the given trip of each loop around it, the innermost first. Gives what the names hold after
it and the cells it stores. `none` where the statement is not legal there. -/
def Stmt.run (K : Kernel) (at_ : List (Name × ℤ)) (held : List Held) : Stmt → Option (List Held × List (Cell × Term))
  | .loop a extent range body => do
      let trips ← match range with
        | none => some (extent : ℤ)
        | some e => e.eval at_
      -- every loop takes a trip, and a range stays in its axis
      if trips < 1 ∨ (extent : ℤ) < trips then none else
      (List.range trips.toNat).foldlM (init := (held, [])) fun (before, stored) (t : ℕ) => do
        let (after, more) ← runAll K ((a, (t : ℤ)) :: at_) before body
        -- a trip hands on the names it was given and the reductions that fold this loop
        some (after.filter fun h => h.over.contains a || before.any (·.name = h.name), stored ++ more)
  | .load v b index => do
      let cell ← cellAt K.inputs at_ b index
      some (⟨v, .leaf cell, []⟩ :: held, [])
  | .assign v e => do some (⟨v, ← e.subst (read at_ held), []⟩ :: held, [])
  | .choose v i j x y => do
      -- every name of both arms holds a value, and what is held is the arm taken
      let (first, second) := (← i.eval at_, ← j.eval at_)
      let (x, y) := (← x.subst (read at_ held), ← y.subst (read at_ held))
      some (⟨v, if first ≤ second then x else y, []⟩ :: held, [])
  | .accum v op e over => do
      -- the loops it folds are the innermost ones around it
      if over = [] ∨ (at_.map Prod.fst).take over.length ≠ over.reverse then none else
      some (accumulate held v op over (← e.subst (read at_ held)), [])
  | .write b index e => do
      let cell ← cellAt K.outputs at_ b index
      some (held, [(cell, ← e.subst (read at_ held))])

/-- Runs statements one after the other. -/
def runAll (K : Kernel) (at_ : List (Name × ℤ)) (held : List Held) :
    List Stmt → Option (List Held × List (Cell × Term))
  | [] => some (held, [])
  | s :: rest => do
      let (after, stored) ← s.run K at_ held
      let (last, more) ← runAll K at_ after rest
      some (last, stored ++ more)

end

/-- Every cell the kernel stores, with the term it stores there. `none` where the kernel does something not legal. -/
def Kernel.run (K : Kernel) : Option (List (Cell × Term)) := (runAll K [] [] K.body).map Prod.snd

/-! ### Well-formed kernels -/

mutual

/-- The names of the loops of a statement, itself included, in the order of the text. -/
def Stmt.axes : Stmt → List Name
  | .loop a _ _ body => a :: axesAll body
  | _ => []

def axesAll : List Stmt → List Name
  | [] => []
  | s :: rest => s.axes ++ axesAll rest

end

mutual

/-- The names of the values a statement defines, those inside it included, in the order of the text. -/
def Stmt.values : Stmt → List Name
  | .loop _ _ _ body => valuesAll body
  | .load v _ _ | .assign v _ | .choose v _ _ _ _ | .accum v _ _ _ => [v]
  | .write _ _ _ => []

def valuesAll : List Stmt → List Name
  | [] => []
  | s :: rest => s.values ++ valuesAll rest

end

mutual

/-- Whether a statement stores, at any depth. -/
def Stmt.stores : Stmt → Bool
  | .loop _ _ _ body => storesAny body
  | .write _ _ _ => true
  | _ => false

def storesAny : List Stmt → Bool
  | [] => false
  | s :: rest => s.stores || storesAny rest

end

mutual

/-- A range is of a reduction: a loop with a range holds no store. -/
def Stmt.rangesFold : Stmt → Bool
  | .loop _ _ range body => (range.isNone || !storesAny body) && rangesFoldAll body
  | _ => true

def rangesFoldAll : List Stmt → Bool
  | [] => true
  | s :: rest => s.rangesFold && rangesFoldAll rest

end

/-- Every place of a buffer of the given sizes. -/
def placesOf : List ℕ → List (List ℤ)
  | [] => [[]]
  | n :: rest => (List.range n).flatMap fun (i : ℕ) => (placesOf rest).map ((i : ℤ) :: ·)

/-- The cells of the output buffers. -/
def Kernel.outputCells (K : Kernel) : List Cell :=
  K.outputs.flatMap fun (b, sizes) => (placesOf sizes).map (Cell.mk b)

/-- A kernel in scope. -/
structure Kernel.WellFormed (K : Kernel) : Prop where
  /-- A buffer is an input or an output, and stated once. -/
  buffers : ((K.inputs ++ K.outputs).map Prod.fst).Nodup
  /-- Every loop has its own name. -/
  axes : (axesAll K.body).Nodup
  /-- Every value has its own name, so it is defined by one statement. -/
  values : (valuesAll K.body).Nodup
  /-- A range is of a reduction. -/
  ranges : rangesFoldAll K.body = true
  /-- The kernel runs: names are read where they hold a value, loads and stores are inside their buffers, every loop
  takes a trip, and a reduction folds the innermost loops around it. Every output cell is stored, and stored once. -/
  runs : ∃ stored ∈ K.run, (stored.map Prod.fst).Perm K.outputCells

instance (K : Kernel) : Decidable K.WellFormed :=
  decidable_of_iff
    (((K.inputs ++ K.outputs).map Prod.fst).Nodup ∧ (axesAll K.body).Nodup ∧ (valuesAll K.body).Nodup ∧
      rangesFoldAll K.body = true ∧ ∃ stored ∈ K.run, (stored.map Prod.fst).Perm K.outputCells)
    ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩, fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩⟩

end NormalForm
