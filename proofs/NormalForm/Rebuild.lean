import NormalForm.Normal

/-!
# The normal form, computed

`rebuild` gives the normal form of a kernel in scope from its table. No statement rests on it: `Examples` runs it and
checks with `NormalOf` that what it gives is a normal form. It is the choice-free construction the existence proof makes.
-/

namespace NormalForm

/-- The multiples `[b₁, b₂, …]` of the quotients that give the values `f 0`, …, `f (n - 1)`, up to their constant. From
trip `x - 1` to `x`, the part `x / d` goes up by one exactly where `d` divides `x`. -/
def solve (n : ℕ) (f : ℕ → ℤ) : List ℤ :=
  (List.range (n - 1)).foldl (init := []) fun b i =>
    let known := (b.mapIdx fun j c => if (i + 1) % (j + 1) = 0 then c else 0).sum
    b ++ [f (i + 1) - f i - known]

/-- The spelling of an integer that separates. The part of a loop is read where the loops around it let it take all its
trips and the loops inside it are at their first. -/
def solveIndex (extents : List ℕ) (points : List (List ℕ)) (f : List ℕ → ℤ) : Affine where
  constant := f (extents.map fun _ => 0)
  parts := extents.mapIdx fun l n =>
    let last := (points.find? fun p => p[l]? = some (n - 1) ∧ (p.drop (l + 1)).all (· = 0)).getD []
    solve n fun k => f (last.set l k)

def Tree.place : Tree → List ℤ
  | cell _ place => place
  | apply .. => []

def Tree.groups : Tree → List (List Tree)
  | cell .. => []
  | apply _ groups => groups

instance : Inhabited Value := ⟨.cell 0 []⟩

partial def solveValue (extents : List ℕ) (points : List (List ℕ)) (family : List ℕ → Tree) : Value :=
  match family (extents.map fun _ => 0) with
  | .cell b place => .cell b (place.mapIdx fun i _ => solveIndex extents points fun p => (family p).place.getD i 0)
  | .apply h groups => .apply h (groups.mapIdx fun i _ =>
      let group (p : List ℕ) := (family p).groups.getD i []
      let count (p : List ℕ) := (group p).length
      let extent := (points.map count).foldl max 0
      (extent, solveIndex extents points fun p => count p,
        solveValue (extents ++ [extent]) (extend points count) fun q => (group q.dropLast).getD (q.getLastD 0) (.lit 0)))

/-- The normal form of a kernel in scope. -/
def rebuild (K : Kernel) : NormalKernel where
  inputs := K.inputs
  outputs := K.outputs
  nests :=
    let computation (e : Cell × Tree) := (e.1.buffer, e.2.kind)
    let nests := ((table K).map computation).dedup.map fun c =>
      let entries := (table K).filter (computation · = c)
      let places := entries.map fun e => e.1.place.map Int.toNat
      -- the entries are in order, so the first cell is the corner and the last is the one across from it
      let corner := places.headD []
      let sizes := List.zipWith (fun last first => last + 1 - first) (places.getLastD []) corner
      ⟨c.1, corner, sizes, solveValue sizes (box sizes) fun p => (entries.lookup (cellOf c.1 corner p)).getD (.lit 0)⟩
    nests.mergeSort fun n m => n.buffer :: n.corner ≤ m.buffer :: m.corner

end NormalForm
