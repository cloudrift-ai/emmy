import NormalForm.Normal

/-!
# The normal form, computed

`rebuild` gives the normal form of a well-formed kernel from its table. No statement rests on it: `Examples` runs it and
checks with `NormalOf` that what it gives is a normal form. It is the choice-free construction the existence proof makes.
-/

namespace NormalForm

/-- The spelling of a list of integers, one for each trip. From trip `x - 1` to `x`, the part `x / d` goes up by one
exactly where `d` divides `x`. -/
def solve (values : List ℤ) : Affine where
  constant := values.headD 0
  multiples := ((values.tail.zip values).zipIdx).foldl (init := []) fun b ((next, value), i) =>
    b ++ [next - value - (b.mapIdx fun j c => if (i + 1) % (j + 1) = 0 then c else 0).sum]

/-- The spellings of a list of places, one for each trip. -/
def solvePlace (places : List (List ℤ)) : List Affine :=
  (places.headD []).mapIdx fun i _ => solve (places.map (·.getD i 0))

def Tree.place : Tree → List ℤ
  | cell _ place => place
  | apply .. => []

def Tree.groups : Tree → List (List Tree)
  | cell .. => []
  | apply _ groups => groups

instance : Inhabited Value := ⟨.cell 0 []⟩

/-- The expression of trees of one kind, one for each trip. -/
partial def solveValue (trees : List Tree) : Value :=
  match trees.headD (.lit 0) with
  | .cell b _ => .cell b (solvePlace (trees.map Tree.place))
  | .apply h groups => .apply h (groups.mapIdx fun i _ =>
      let operands := trees.map fun t => t.groups.getD i []
      (solve ((operands.map fun g => (g.length : ℤ)).scanl (· + ·) 0), solveValue operands.flatten))

/-- The normal form of a well-formed kernel. -/
def rebuild (K : Kernel) : NormalKernel where
  inputs := K.inputs
  outputs := K.outputs
  nests := (sortBy id ((table K).map computationOf).dedup).map fun c =>
    let entries := (table K).filter (computationOf · = c)
    ⟨(c.headD 0).toNat, entries.length, solvePlace (entries.map (·.1.place)), solveValue (entries.map (·.2))⟩

end NormalForm
