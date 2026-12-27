import NormalForm.Core.NestedFinds
import NormalForm.Examples.Notation

/-!
# Kernels in their nested form

Each `#guard` runs when the project builds. `A`, `B` and `O` are the buffers 0, 1 and 2, and the loops are `i`, `j`, `k`
from the outside in. An operand that is alone has no loop.
-/

namespace NormalForm.Core.Examples

open NormalForm.Examples Stmt

/-! ### A nest as text -/

def loop (n : ℕ) : String := ["i", "j", "k", "l", "m"].getD n s!"x{n}"

variable {n : ℕ}

def text : {n : ℕ} → Sum n → String
  | 0, (c : ℤ) => toString c
  | n + 1, (e, c) =>
    let e := text e
    let term := if c = 1 then loop n else s!"{c}{loop n}"
    if c = 0 then e else if e = "0" then term else s!"{e}+{term}"

def textClamp (c : Clamp n) : String :=
  let below := match c.high with
    | some t => s!"min({text c.sum}, {text t})"
    | none => text c.sum
  match c.low with
  | some t => s!"max({text t}, {below})"
  | none => below

mutual
def textBody (names : List String) : {n : ℕ} → Body n → String
  | _, .cell b place => s!"{names.getD b "?"}[{", ".intercalate (place.map textClamp)}]"
  | _, .apply (.sum multiples c) groups => " + ".intercalate <| (((textGroups names "sum" groups).zip multiples).map fun (t, m) =>
      if m = 1 then t else s!"{m}*{t}") ++ if c = 0 ∧ multiples ≠ [] then [] else [toString c]
  | _, .apply _ groups => "*".intercalate (textGroups names "product" groups)
def textGroups (names : List String) (op : String) : {n : ℕ} → Groups n → List String
  | _, .none => []
  | _, .more l rest => textLoops names op l :: textGroups names op rest
def textLoops (names : List String) (op : String) : {n : ℕ} → Loops n → String
  | _, .one b => textBody names b
  | n, .loop c l => s!"{op} {loop n} in 0..{textClamp c}: {textLoops names op l}"
end

def around : {n : ℕ} → Ends n → String
  | 0, _ => ""
  | n + 1, (outer, s, t) => s!"{around outer}for {loop n} in {textClamp s}..{textClamp t}: "

def textStored (names : List String) (N : Stored) : String :=
  let place := (List.range N.loops).map loop
  s!"{around N.nest}{names.getD N.buffer "?"}[{", ".intercalate (place.drop N.extra)}] = {textBody names N.body}"

/-- The nested form of a kernel. -/
def form (K : Kernel) (ways : List Way := [plain, boxed]) : Option (List String) :=
  ((nested ways).read (NormalForm.table K)).map (·.map (textStored ["A", "B", "O"]))

/-! ### Kernels -/

/-- A kernel of one nest that stores `O` from `A` and `B`. -/
def kernel (A B O : List ℕ) (body : List Stmt) : Kernel := ⟨[(0, A), (1, B)], [(2, O)], body⟩

/-- A box, as the one loop of the proved form writes it: `for t in 0..6: O[t / 3, t - 3 * (t / 3)] = A[...]`. -/
def box := kernel [2, 3] [] [2, 3] [.loop 0 6 none [load 0 0 [.div (a 0) 3, .mod (a 0) 3], write 2 [.div (a 0) 3, .mod (a 0) 3] (v 0)]]
#guard form box = some ["for i in 0..2: for j in 0..3: O[i, j] = A[i, j]"]

/-- `O[i] = sum over j in 0..range of A[i, j] * B[2 * j + 1]`. -/
def product (range : Index) := kernel [4, 4] [8] [4] [.loop 0 4 none [
  .loop 1 4 (some range) [load 0 0 [a 0, a 1], load 1 1 [(2 : ℤ) * a 1 + 1], accum 2 .add (v 0 * v 1) [1]], write 2 [a 0] (v 2)]]
#guard form (product 4) = some ["for i in 0..4: O[i] = sum j in 0..4: A[i, j]*B[1+2j]"]
-- a triangle: the range reads the loop around it, and no quotient is left
#guard form (product (a 0 + 1)) = some ["for i in 0..4: O[i] = sum j in 0..1+i: A[i, j]*B[1+2j]"]

/-- `A` at an offset from the store. -/
def offset := kernel [6] [3] [4] [.loop 0 4 none [.loop 1 3 none [load 0 0 [a 0 + a 1], load 1 1 [a 1],
  accum 2 .add (v 0 * v 1) [1]], write 2 [a 0] (v 2)]]
#guard form offset = some ["for i in 0..4: O[i] = sum j in 0..3: A[i+j]*B[j]"]

/-- `O[0] = sum over i in 0..I and k in 0..4 of A[m * i + n * k] * B[k]`, or without `B`. -/
def both (I : ℕ) (m n : ℤ) (B : Bool) := kernel [16] [4] [1] [.loop 0 I none [.loop 1 4 none [load 0 0 [m * a 0 + n * a 1],
  load 1 1 [a 1], accum 2 .add (if B then v 0 * v 1 else v 0) [0, 1]]], write 2 [0] (v 2)]
-- `A` does not tell the two loops apart one coordinate at a time, and the sides of the box do
#guard form (both 3 1 1 true) = some ["for i in 0..1: O[i] = sum j in 0..4: sum k in 0..3: A[j+k]*B[j]"]
#guard form (both 3 1 1 true) [plain] = none
#guard form (both 2 4 1 true) = some ["for i in 0..1: O[i] = sum j in 0..2: sum k in 0..4: A[4j+k]*B[k]"]
#guard form (both 2 4 1 false) = some ["for i in 0..1: O[i] = sum j in 0..8: A[j]"]

/-- The loop of `sum j in 0..1+i: A[i, j]` is of the class that `nested_finds` asks for: of the two coordinates the first is
the same all along it, and the second has one value for each trip. -/
example : (Loops.loop (n := 1) { sum := ((1 : ℤ), (1 : ℤ)) }
      (.one (.cell 0 [{ sum := (((0 : ℤ), 1), 0) }, { sum := (((0 : ℤ), 0), 1) }]))).ReadBy plain
    ((Finset.range 4).image fun i : ℕ => ((), (i : ℤ))) :=
  ⟨by decide +kernel, 2, by decide +kernel, .inl ⟨by decide +kernel, .inr ⟨_, _, rfl, by decide +kernel, .inl ⟨_, rfl⟩⟩⟩⟩

/-! ### Spellings of `O[i, j] = A[j, i]` -/

def straight := kernel [4, 3] [] [3, 4] [.loop 0 3 none [.loop 1 4 none [load 0 0 [a 1, a 0], write 2 [a 0, a 1] (v 0)]]]
def interchanged := kernel [4, 3] [] [3, 4] [.loop 0 4 none [.loop 1 3 none [load 0 0 [a 0, a 1], write 2 [a 1, a 0] (v 0)]]]
def backwards := kernel [4, 3] [] [3, 4] [.loop 0 3 none [.loop 1 4 none [load 0 0 [3 - a 1, a 0], write 2 [a 0, 3 - a 1] (v 0)]]]
def inParts := kernel [4, 3] [] [3, 4] [.loop 0 3 none [.loop 1 1 none [load 0 0 [a 1, a 0], write 2 [a 0, a 1] (v 0)]],
  .loop 2 3 none [.loop 3 3 none [load 1 0 [a 3 + 1, a 2], write 2 [a 2, a 3 + 1] (v 1)]]]
#guard ∀ K ∈ [straight, interchanged, backwards, inParts], K.WellFormed ∧
  form K = some ["for i in 0..3: for j in 0..4: O[i, j] = A[j, i]"]

/-! ### The directions of a box are no Hermite form -/

-- Two directions, though the whole numbers have one: the sides say which cells there are, and not only where they lie.
#guard (readBox ({0, 2, 3, 5} : Finset ℤ)).2 = [(2, 2), (3, 2)]

/-! ### Refusals -/

/-- `O[i] = low <= i % m ? A[i] : B[i]`. The cells that hold `A` and those that hold `B` are two computations. -/
def gaps (size m low : ℕ) := kernel [size] [size] [size] [.loop 0 size none [load 0 0 [a 0], load 1 1 [a 0],
  choose 2 (.lit low) (.mod (a 0) m) (v 0) (v 1), write 2 [a 0] (v 2)]]
-- every other cell is a box with a step, and the last loop is the one trip `j = 2 * i`
#guard form (gaps 6 2 1) = some
  ["for i in 0..3: for j in 1+2i..2+2i: O[j] = A[1+2i]", "for i in 0..3: for j in 2i..1+2i: O[j] = B[2i]"]
-- **a gap:** `B` is in the cells 0, 1, 3, 4 and 6, and no loops with sums as ranges pass just these
#guard (gaps 7 3 2).WellFormed ∧ form (gaps 7 3 2) = none

/-- `A[i] + A[3 - i]`: the two loads change places half way, since a sum has no order. -/
def crossing := kernel [4] [] [4] [.loop 0 4 none [load 0 0 [a 0], load 1 0 [3 - a 0], write 2 [a 0] (v 0 + v 1)]]
#guard crossing.WellFormed ∧ form crossing = none

end NormalForm.Core.Examples
