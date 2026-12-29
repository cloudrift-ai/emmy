import NormalForm.Core.HashLoadsExamples
import NormalForm.Core.Walk

/-!
# Kernels found by a fingerprint and told apart by the walk
-/

namespace NormalForm.Core.Walk
open Hash

def nests (K : Kernel) : List Stored := ((nested [plain, boxed, clamps]).read (NormalForm.table K)).getD []
def every (_ _ : Node) : Bool := true
/-- The matchings of the names of two kernels, or of two values, that make the first the second. -/
def matchings (near : Node → Node → Bool) (s t : Node) : List Names :=
  ((walk near s t []).filter (·.2 = 1)).map fun u => u.1.mergeSort fun a b => a.1 ≤ b.1
def found (K L : Kernel) (near := every) : List Names := matchings near (graph (nests K)) (graph (nests L))

/-- Two trips are kept of each loop of a sum, and two at each end where the range is a number. Of a store the cells at the corners are. -/
def two : Text → Point → List Point
  | .count n c, ⟨m, x⟩ => if h : m = n then (keep 2 (isNumber c) (c.at (h ▸ x)).toNat).map fun a : ℕ => ⟨n + 1, (h ▸ x : Trip n).more a⟩ else []
  | .nest n e, _ => (e.list.filter fun x => ofBox (e.list.map (·.list)) x.list).map (⟨n, ·⟩)
  | _, x => [x]
/-- The shrunk fingerprint of a node, with one name for all buffers. -/
def sign (s : Node) (x : Point := ⟨0, ()⟩) : List (List ℚ) := (gives (model fun _ => 0) never two s x).map list
def key (K : Kernel) := sign (graph (nests K))

/-! ### Names -/

/-- `O[i] = a[i] * b[i] + c[i]` over 4 cells, in two spellings. -/
def scaled (a b c : Buffer) (other : Bool) : Kernel := kernel ((List.range 6).map (·, [4])) [(6, [4])] do
  loop 4 fun i => do
    let (x, y, z) := (← load a [i], ← load b [i], ← load c [i]); emit (.write 6 [i] (if other then z + y * x else x * y + z))
-- `A[i] * W[i] + B[i]` and `Q[i] + P[i] * R[i]`: the product has no order, so both of its matchings are right.
#guard found (scaled 0 1 2 false) (scaled 3 5 4 true) = [[(0, 3), (1, 5), (2, 4), (6, 6)], [(0, 5), (1, 3), (2, 4), (6, 6)]]
#guard key (scaled 0 1 2 false) = key (scaled 3 5 4 true)

/-- `O[i, j]` is `A[i, j]` less the maximum of the row `i` or of the row `j`. -/
def lessTop (first : Bool) : Kernel := kernel [(0, [4, 4])] [(6, [4, 4])] do
  loop 4 fun i => loop 4 fun j => do
    let top ← reduce .maximum 4 fun k => load 0 [if first then i else j, k]
    emit (.write 6 [i, j] ((← load 0 [i, j]) - top))
-- **A coordinate is itself, and not "some coordinate":** `A[i, k]` and `A[j, k]` are two loads, where both stand
-- in the same loops.
#guard found (lessTop true) (lessTop false) = [] ∧ found (lessTop true) (lessTop true) ≠ []

def triangles := pairs [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
def renamedHexagon := pairs [(3, 0), (0, 4), (4, 1), (1, 5), (5, 2), (2, 3)]
-- **Under one name for all buffers the hexagon and the two triangles are one,** and the walk says no.
#guard key hexagon = key triangles ∧ found hexagon triangles = []
-- Under other names it says yes. The hexagon has 12 symmetries, so there are 12 matchings, and this is one.
#guard (found hexagon renamedHexagon).length = 12 ∧ [(0, 3), (1, 0), (2, 4), (3, 1), (4, 5), (5, 2), (6, 6)] ∈ found hexagon renamedHexagon
/-- **A multiple goes through a product.** Which operand of a sum gives the scale depends on the names. -/
def factor (a b : Buffer) (other : Bool) : Kernel := kernel ((List.range 3).map (·, [1])) [(6, [1])] do loop 1 fun i => do
  let (x, y, z) := (← load a [i], ← load b [i], ← load 2 [i]); emit (.write 6 [i] (if other then z * (2 * y + x) else (x + 2 * y) * z))
#guard found (factor 0 1 false) (factor 1 0 true) = [[(0, 1), (1, 0), (2, 2), (6, 6)]]

/-- Operands with one fingerprint, or with one up to a multiple. -/
def guide (multiple : Bool) (s t : Node) : Bool :=
  let one (s : Node) := (sign s ⟨1, ((), 0)⟩).map fun l => l.map (· / if multiple then (l.find? (· ≠ 0)).getD 1 else 1)
  one s = one t
-- **A guide loses nothing** where it is one for alike operands. One that is not up to a multiple is none, and misses the factor.
#guard found hexagon renamedHexagon (guide true) = found hexagon renamedHexagon
#guard [true, false].map (fun m => (found (factor 0 1 false) (factor 1 0 true) (guide m)).length) = [1, 0]

/-! ### Collisions -/

-- **A clamp that turns in the middle.** One shrunk fingerprint, and the walk tells them apart.
#guard few (middle 4) = few (middle 5) ∧ key (middle 4) = key (middle 5) ∧ found (middle 4) (middle 5) = [] ∧ found (middle 4) (middle 4) ≠ []
/-- `sum of X[i] * exp(X[i] * Y[max(0, min(i - k, 3))])` for two values of `k` in one kernel: two sums over 12 trips. -/
def twoSums (k k' : ℕ) : Kernel := kernel [(0, [12]), (1, [12])] [(3, [1]), (4, [1])] do loop 1 fun o => do
  for (b, k) in [(3, k), (4, k')] do
    emit (.write b [o] (← reduce .add 12 fun i => do return (← load 0 [i]) * (← load 1 [.max 0 (.min (.sub i (.lit k)) 3)])))
def bodies (K : Kernel) : List Node := (nests K).map fun N => ofBody N.body
-- **Inside one kernel** a fingerprint proposes one subroutine for two values, and the walk refuses it where they differ at a trip between.
#guard ((bodies (twoSums 4 5)).map (sign · ⟨1, ((), 0)⟩)).dedup.length = 1
#guard matchings every ((bodies (twoSums 4 5)).getD 0 (.cell 0 .here)) ((bodies (twoSums 4 5)).getD 1 (.cell 0 .here)) = []
#guard matchings every ((bodies (twoSums 4 4)).getD 0 (.cell 0 .here)) ((bodies (twoSums 4 4)).getD 1 (.cell 0 .here)) = [[(0, 0), (1, 1)]]

-- **A table of kernels.** Two bodies stand under one key, twice. Each kernel finds its own, and one that is not stored finds none.
def text (D : List Stored) : List String := D.map (Examples.textStored ["A", "B", "C", "D", "E", "F", "G"])
def look (K : Kernel) : Option (List String) :=
  (lookup (fun D => sign (graph D)) every ([middle 4, middle 5, hexagon, triangles].map nests) (nests K)).map text
#guard look (middle 5) = some (text (nests (middle 5))) ∧ look renamedHexagon = some (text (nests hexagon)) ∧ look (middle 3) = none

/-- The keys that kernels get, one after the other, from an empty store. The text of a body stands for an exact hash of it. -/
def keys (l : List Kernel) : List (List (List ℚ) × List String) :=
  (l.foldl (fun (s : List _ × List (List Stored)) K =>
    let r := enter (fun D => sign (graph D)) text every s.2 (nests K); (s.1 ++ [r.1], r.2)) ([], [])).1
-- Two kernels with one fingerprint have two keys, and a kernel that comes again has the one it had.
#guard let k := keys [middle 4, middle 5, middle 4]; k[0]! ≠ k[1]! ∧ k[0]!.1 = k[1]!.1 ∧ k[0]! = k[2]!
-- **A key is not computed from the kernel alone.** Two spellings have one key in each store, that of the spelling that came first. So two
-- stores that met them in the other order have two keys for them, with one fingerprint.
#guard let (K, L) := (scaled 0 1 2 false, scaled 3 5 4 true); let (k, l) := (keys [K, L], keys [L, K])
  k[0]! = k[1]! ∧ l[0]! = l[1]! ∧ k[0]! ≠ l[0]! ∧ k[0]!.1 = l[0]!.1

/-! ### What a yes covers -/

-- **The declared sizes are in no graph.** `O[i] = X[i, 0]` with `X` 8 or 16 wide: the walk says yes, and the cells lie apart in memory.
def wide' (n : ℕ) : Kernel := kernel [(0, [4, n])] [(1, [4])] do loop 4 fun i => do emit (.write 1 [i] (← load 0 [i, 0]))
#guard found (wide' 8) (wide' 16) = [[(0, 0), (1, 1)]] ∧ (wide' 8).inputs ≠ (wide' 16).inputs
/-- The maximum of two cells, as a reduction with its start, or written out with the start `q` or none. -/
def most (q : Option ℚ) : Kernel := long do
  let m := Expr.max (← load 0 [0]) (← load 0 [1]); return match q with | some q => .max (.lit q) m | none => m
def reduced : Kernel := long (reduce .maximum 2 fun i => load 0 [i])
-- **The start of a maximum is an operand,** so the walk compares it.
#guard [some maximumStart, some (2 * maximumStart), none].map (fun q => (found reduced (most q)).length) = [1, 0, 0]
/-- The matchings of two kernels that load what they store, by their written-out tables. -/
def foundIn (K L : Kernel) : List Names :=
  let read K := graph (((nested [plain, boxed, clamps]).read (tab K)).getD []); matchings every (read K) (read L)
/-- `B[i] + X[i]` stored in `B`, or in `C`. -/
def place (b : Buffer) : Kernel := kernel [(0, [4]), (1, [4])] [(b, [4])] do loop 4 fun i => do
  emit (.write b [i] ((← load 1 [i]) + (← load 0 [i])))
-- **An order that is in the meaning is in the table,** so the walk compares it. And no update in place is one into another buffer.
#guard [(first false, first false), (first true, first true), (first false, first true), (place 1, place 1), (place 1, place 2),
  (place 2, place 1)].map (fun (K, L) => (foundIn K L).length) = [1, 1, 0, 1, 0, 0]

-- **The loops have to be in one form.** This reader takes the loops of a sum in an order that the names decide. So here it reads two
-- nests for one computation, and the walk misses it.
def crosswise (a b : Buffer) : Kernel := kernel [(0, [3, 3]), (1, [3, 3])] [(3, [1])] do loop 1 fun o => do
  emit (.write 3 [o] (← reduce .add 3 fun i => reduce .add 2 fun j => do return (← load a [i, j]) * (← load b [j, i])))
#guard NormalForm.table (renameKernel (fun b => if b = 0 then 1 else if b = 1 then 0 else b) (crosswise 0 1)) =
  NormalForm.table (crosswise 1 0) ∧ found (crosswise 0 1) (crosswise 1 0) = []

end NormalForm.Core.Walk
