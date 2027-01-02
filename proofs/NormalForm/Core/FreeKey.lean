import NormalForm.Core.FreeTrips
import NormalForm.Core.HashExamples

/-!
# The key with every trip free, computed

`Core/FreeTrips` says that one key is one value, for keys that are exact. Here is the key as a program has it, a hash, and a small reader
that makes the value from the statements of a kernel. The pairs of `Core/KernelsJson` and `Core/ValuesJson` are answered with it. The reader
refuses what it can not say: a load of a buffer that the kernel stores at another place, and a buffer with two stores.
-/
namespace NormalForm.Core.FreeTrips
open Hash

/-! ### The hash -/

def _root_.NormalForm.Index.closed : Index → Bool
  | .lit _ => true | .axis _ => false | .mul _ i | .div i _ | .mod i _ => i.closed
  | .add i j | .sub i j | .min i j | .max i j => i.closed && j.closed
/-- An index where each name has a random number for its trip. What is no sum of trips is a number made of its operands. -/
def _root_.NormalForm.Index.free (e : List (ℕ × ℤ)) (i : Index) : ℤ :=
  if i.closed then (i.eval []).getD 0 else match i with
  | .lit n => n | .axis a => (e.lookup a).getD 0
  | .add i j => i.free e + j.free e | .sub i j => i.free e - j.free e | .mul n i => n * i.free e
  | .min i j => mix 901 [i.free e, j.free e] | .max i j => mix 902 [i.free e, j.free e]
  | .div i n => mix 903 [i.free e, n] | .mod i n => let i := i.free e; i - n * mix 903 [i, n]
/-- The trip of the loop with this number. -/
def trip (number : ℕ) : ℤ := mix 907 [number]
/-- **The key of a value,** where the trips around it are `e`. The number of a loop is how deep the loops in it go, so it is another one
than that of any loop around it, as `Body.Right` asks. The names of a recurrence get theirs in the same way. No name of a loop is read. -/
def Body.hash (label : ℕ → ℚ) (e : List (ℕ × ℤ)) : Body Index → Word
  | .lit q => q • 1
  | .number i => if i.closed then (i.free e : ℚ) • 1 else word 904 [i.free e]
  | .load b p => (model label).load ⟨b, p.map (·.free e)⟩
  | .add x y => x.hash label e + y.hash label e
  | .mul x y => (model).times (x.hash label e) (y.hash label e)
  | .max x y => (model).join (x.hash label e) (y.hash label e)
  | .div x y => (model).over (x.hash label e) (y.hash label e)
  | .call f x => (model).call f (x.hash label e)
  | .choose t x y =>
    let (v, w) := (x.hash label e, y.hash label e)
    if t.closed then if 0 < t.free e then v else w else if v = w then v else word 905 ((t.free e : ℚ) :: list v ++ list w)
  | .fold op n a x => word 906 ((match op with | .all .add => 0 | .all .maximum => 1 | .running => 2) :: (n.free e : ℚ) :: (x.depth : ℚ) ::
      list (x.hash label ((a, trip x.depth) :: e)))
  | .before p => word 908 (p.map (·.free e))
  | .recurrence l x y p =>
    let depth := Max.max x.depth y.depth; let inside := l.zipIdx.map (fun (a, n) => (a, mix 910 [depth, n])) ++ e
    word 909 ((depth : ℚ) :: list (x.hash label inside) ++ list (y.hash label inside) ++ p.map (·.free e : Index → ℚ))

/-! ### The reader -/

/-- A store in the loops around it, the innermost first, each with its range. -/
structure Put where
  loops : List (Name × Index)
  buffer : Buffer
  place : List Index
  value : Body Index
/-- What the names hold, and what is stored so far. -/
abbrev Reading := List (Name × Body Index) × List Put

/-- An expression, where `leaf` says what each leaf is. -/
def ofExpr {α : Type} (leaf : α → Option (Body Index)) : Expr α → Option (Body Index)
  | .lit q => some (.lit q)
  | .leaf v => leaf v
  | .add x y => return .add (← ofExpr leaf x) (← ofExpr leaf y)
  | .sub x y => return .add (← ofExpr leaf x) (.mul (.lit (-1)) (← ofExpr leaf y))
  | .neg x => return .mul (.lit (-1)) (← ofExpr leaf x)
  | .mul x y => return .mul (← ofExpr leaf x) (← ofExpr leaf y)
  | .max x y => return .max (← ofExpr leaf x) (← ofExpr leaf y)
  | .div x y => return .div (← ofExpr leaf x) (← ofExpr leaf y)
  | .call f x => return .call f (← ofExpr leaf x)

mutual
/-- Every place that is stored, with the loops around it. -/
def places (loops : List Name) : Stmt → List (List Name × Buffer × List Index)
  | .loop a _ _ body => placesAll (a :: loops) body | .write b p _ => [(loops, b, p)] | _ => []
def placesAll (loops : List Name) : List Stmt → List (List Name × Buffer × List Index)
  | [] => [] | s :: rest => places loops s ++ placesAll loops rest
end
mutual
def readOne (all : List (List Name × Buffer × List Index)) (loops : List (Name × Index)) (r : Reading) : Stmt → Option Reading
  | .loop a extent range body => readAll all ((a, range.getD (.lit extent)) :: loops) r body
  | .load v b p => match r.2.find? (·.buffer = b) with
    -- what the store left there, if it is at this place in this trip
    | some s => if s.place = p ∧ s.loops.map (·.1) = loops.map (·.1) then some ((v, s.value) :: r.1, r.2) else none
    -- what came in, if no trip of a loop around both stores it first
    | none => if all.all fun s => s.2.1 ≠ b ∨ s.2.2 = p ∨ s.1.all fun a => !(loops.map (·.1)).contains a then
        some ((v, .load b p) :: r.1, r.2) else none
  | .assign v x => return ((v, ← ofExpr (r.1.lookup ·) x) :: r.1, r.2)
  | .choose v i j x y => return ((v, .choose (.sub (.add j 1) i) (← ofExpr (r.1.lookup ·) x) (← ofExpr (r.1.lookup ·) y)) :: r.1, r.2)
  | .accum v op x over => do
    let one := (loops.filter fun l => over.contains l.1).foldl (fun x l => .fold (.all op) l.2 l.1 x) (← ofExpr (r.1.lookup ·) x)
    let two : Body Index → Body Index → Body Index := match op with | .add => .add | .maximum => .max
    -- a second update of one name goes on from the first
    return ((v, match r.1.lookup v, op with
      | some old, _ => two old one | none, .add => one | none, .maximum => .max (.lit maximumStart) one) :: r.1, r.2)
  | .write b p x => if r.2.any (·.buffer = b) then none else return (r.1, ⟨loops, b, p, ← ofExpr (r.1.lookup ·) x⟩ :: r.2)
def readAll (all : List (List Name × Buffer × List Index)) (loops : List (Name × Index)) (r : Reading) : List Stmt → Option Reading
  | [] => some r
  | s :: rest => do readAll all loops (← readOne all loops r s) rest
end
/-- **The key of a store.** A loop that is a coordinate of the cell has the number of that coordinate. Any other has the number of its
place. -/
def Put.hash (label : ℕ → ℚ) (s : Put) : ℤ :=
  let number (l : Name × Index) (depth : ℕ) : ℕ := if s.place.contains (.axis l.1) then 100 + s.place.idxOf (.axis l.1) else 200 + depth
  let numbered := s.loops.reverse.zipIdx.map fun (l, n) => (l, number l n)
  let e := numbered.map fun (l, n) => (l.1, trip n)
  mix 600 (label s.buffer :: s.place.map (·.free e : Index → ℚ) ++ list (s.value.hash label e) ++
    [(numbered.map fun (l, n) => (mix 601 [n, l.2.free e] : ℚ)).sum])
/-- **The key of a kernel:** those of its stores, with no order. There is none where the reader refuses. -/
def keyOf (K : Kernel) : Option ((ℕ → ℚ) → List ℤ) :=
  (readAll (placesAll [] K.body) [] ([], []) K.body).map fun r label => (r.2.map (·.hash label)).mergeSort

end NormalForm.Core.FreeTrips
