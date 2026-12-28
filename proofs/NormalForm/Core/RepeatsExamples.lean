import NormalForm.Core.NamesExamples
import NormalForm.Core.Repeats
import NormalForm.Core.WalkExamples

/-!
# Kernels with repeated work, and the bodies that are written for them
-/

namespace NormalForm.Core.Repeats
open Hash Walk

/-- `P[i]` and `Q[i]` over 4 trips, from the inputs `A` to `D` of 4 cells each. -/
def pair (m : Index → M (Expr Name × Expr Name)) : Kernel :=
  kernel ((List.range 4).map (·, [4])) [(4, [4]), (5, [4])] do loop 4 fun i => do
    let (p, q) ← m i; emit (.write 4 [i] p); emit (.write 5 [i] q)
def exp (x : Expr Name) : Expr Name := .call .exp x
def sin (x : Expr Name) : Expr Name := .call .sin x
/-- The fingerprint of the values of a kind, with the numbers of the buffers as they are. Their order does not count. -/
def mark (l : List Tree) : ℤ := (l.map fun t => mix 700 (list (model.hash (Statement.term t)))).sum
def bodyOf (K : Kernel) (by_ : List Tree → ℤ := mark) : NormalForm.Core.Form := body by_ [plain, boxed, clamps] (NormalForm.table K)
/-- The names of a body. The calls are not in the text. -/
def names (K : Kernel) : List String := (bodyOf K).names.map (Examples.textStored ["A", "B", "C", "D", "P", "Q", "N", "R", "S", "T"])
def cells (K : Kernel) : List String := (bodyOf K).cells.map (Examples.textStored ["A", "B", "C", "D", "P", "Q", "N", "R", "S", "T"])
/-- It says the table, computes nothing twice but multiples, and has no name that is used once. -/
def small (K : Kernel) : Bool := let F := bodyOf K; let all := F.table.flatMap fun e => places e.2
  F.says.map (fun e => (e.1, spell (Statement.term e.2))) = NormalForm.table K ∧ Once [] (all.filter fun t => works t ∧ works (core t)) ∧
    Twice ((F.names.flatMap Stored.entries).map Prod.fst) all
/-- One body, and the walk says yes. -/
def one (K L : Kernel) : Bool := small K ∧ names K = names L ∧ matchings every (nestsOf (bodyOf K)) (nestsOf (bodyOf L)) ≠ []
/-- How often the value of a hash is used, by the hashes alone, against by the values. -/
def counted (K : Kernel) : Bool := let T := NormalForm.table K; let hash (t : Tree) := list (model.hash (Statement.term t))
  (uses T).all fun s => (uses T).count s = ((uses T).map hash).count (hash s)

/-! ### Three kinds, one rule -/

-- **Twice in one trip,** spelled `(a + b) * 2` and `b + a`. The other kernel computes it once and reads it twice.
def doubled := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp ((a + b) * 2) * sin (b + a), 0)
def doubled' := pair fun i => do let v ← give (.assign · ((← load 1 [i]) + (← load 0 [i]))); return (sin v * exp (v + v), 0)
#guard names doubled = ["for i in 0..4: N[i] = A[i] + B[i]"] ∧ one doubled doubled' ∧ counted doubled
-- **By a loop that it does not read,** and in two cells.
#guard one Examples.inBoth Examples.ahead ∧ counted Examples.inBoth
def inCells := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (a + b), exp (b + a))
#guard names inCells = ["for i in 0..4: N[i] = A[i] + B[i]"] ∧ small inCells ∧ counted inCells
-- The names are those of `NestedNames` on its kernels. Sums that the loaded cells do not tell apart have none.
#guard [Examples.inBoth, Examples.copied, Examples.running, Examples.inCalls id, Examples.partOf].all fun K =>
  some (Examples.names (bodyOf K)) = Examples.named K
-- **No name:** a load, a number, and the factor of `v * v`, which is one operand.
#guard names (pair fun i => do let a ← load 0 [i]; return (a * exp a, 3 * a + 3)) = []
#guard let used (f : Expr Name → Expr Name → Expr Name) := pair fun i => do let v := (← load 0 [i]) + (← load 1 [i]); return (exp (f v v), 0)
  [(· * ·), fun v w => v * sin w].map (names <| used ·) = [[], ["for i in 0..4: N[i] = A[i] + B[i]"]] ∧ small (used (· * ·)) ∧
    (Examples.named (used (· * ·))).map (·.length) = some 2

-- **The order of the names.** `a * b` and `c + d` read no other name, so they are a set: with every fingerprint turned to its negative they
-- change places. The exponential of `c + d` reads one, and stands behind both.
def three := pair fun i => do
  let (a, b, c, d) := (← load 0 [i], ← load 1 [i], ← load 2 [i], ← load 3 [i])
  return (exp (c + d) * sin (a * b) + exp (a * b), sin (c + d) + sin (exp (c + d) * 3))
#guard let text N := Examples.textStored ["A", "B", "C", "D", "P", "Q", "N", "R", "S"] N
  let order by_ := (bodyOf three by_).names.map fun N => ["A[i]*B[i]", "C[i] + D[i]"].findIdx ((text N).endsWith ·)
  let (up, down) := (order mark, order fun l => -mark l)
  small three ∧ up ≠ down ∧ [up, down].all (· ∈ [[0, 1, 2], [1, 0, 2]])

/-! ### A sum and its multiple -/

def both (f g : Expr Name → Expr Name → Expr Name) : Kernel := pair fun i => do
  let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (f a b), sin (g a b))
-- The first operand gets the multiple 1. A minus is a multiple, and a number in the sum goes along.
#guard [(both (· + ·) fun a b => 2 * a + b * 2), both (· - ·) fun a b => b - a, both (fun a _ => a + 1) fun a _ => 2 * a + 2].all small
#guard (names (both (· - ·) fun a b => b - a), cells (both (· - ·) fun a b => b - a)) =
  (["for i in 0..4: N[i] = A[i] + -1*B[i]"], ["for i in 0..4: P[i] = N[i]", "for i in 0..4: Q[i] = -1*N[i]"])
#guard names (both (fun a _ => a + 1) fun a _ => 2 * a + 2) = ["for i in 0..4: N[i] = A[i] + 1"]
-- **A multiple of a load is no work,** so `2 * a` has no name. And a name can hold a multiple that no float has.
#guard names (both (fun a _ => 2 * a) fun a _ => a * 2) = []
#guard names (both (fun a b => 3 * a + b) fun a b => 6 * a + 2 * b) = ["for i in 0..4: N[i] = A[i] + 1/3*B[i]"]
-- **It can split a loop:** `exp(A[i] - A[3 - i])` is `-1` times itself turned around, so half of the trips load the other half.
#guard cells (pair fun i => do return (exp ((← load 0 [i]) - (← load 0 [.sub 3 i])), 0)) =
  ["for i in 2..4: P[i] = -1*N[i]", "for i in 0..2: P[i] = N[3+-1i]", "for i in 0..4: Q[i] = 0"]

/-! ### A loop that two sums share -/

def looped (f : Expr Name → Expr Name → Expr Name)
    (loop : Buffer → M (Expr Name) := fun b => reduce .add 4 fun j => load b [j]) := pair fun i => do
  let s ← loop 2; return (exp (f s (← load 0 [i])), sin (f s (← load 1 [i])))
-- **It runs twice:** its trips are operands of each sum. As the factor of a product it is a value, and has a name.
#guard names (looped (· + ·)) = [] ∧ small (looped (· + ·)) ∧
  cells (looped (· + ·)) = ["for i in 0..4: P[i] = A[i] + sum j in 0..4: C[j]", "for i in 0..4: Q[i] = B[i] + sum j in 0..4: C[j]"]
#guard names (looped (· * ·)) = ["N[] = sum i in 0..4: C[i]"] ∧ small (looped (· * ·))
-- **The same for a maximum and a product:** no name where a longer one reads the loop, and one where a sum does. The opset has no product
-- over a loop, so its factors are written out, and the reader finds the loop.
def largest (b : Buffer) : M (Expr Name) := reduce .maximum 4 fun j => load b [j]
def factors (b : Buffer) : M (Expr Name) := [0, 1, 2, 3].foldlM (fun s (j : ℕ) => do return s * (← load b [.lit j])) 1
#guard small (looped .max largest) ∧ names (looped .max largest) = [] ∧ (names (looped (· + ·) largest)).length = 1
#guard small (looped (· * ·) factors) ∧ names (looped (· * ·) factors) = [] ∧ (names (looped (· + ·) factors)).length = 1
#guard !small (pair fun i => do return (exp ((← factors 0) * (← load 0 [i])), 0))
-- **And it can be lost:** in `A[i] - mean of A` the load `A[i]` is also a trip of the loop. That trip leaves a gap, and there is no nest.
#guard let K := pair fun i => do
    let s ← reduce .add 4 fun j => load 0 [j]; return (exp ((← load 0 [i]) - s * .lit (1 / 4)), 0)
  !small K ∧ Examples.form K = none

/-! ### Not the values that a text computes on its way -/

/-- A term and all that its text computes. -/
def onTheWay : Term → List Term
  | .lit q => [.lit q]
  | .leaf c => [.leaf c]
  | .neg x => .neg x :: onTheWay x
  | .call f x => .call f x :: onTheWay x
  | .add x y => .add x y :: (onTheWay x ++ onTheWay y)
  | .sub x y => .sub x y :: (onTheWay x ++ onTheWay y)
  | .mul x y => .mul x y :: (onTheWay x ++ onTheWay y)
  | .max x y => .max x y :: (onTheWay x ++ onTheWay y)
  | .div x y => .div x y :: (onTheWay x ++ onTheWay y)
def has (t s : Term) : Bool := (onTheWay t).any fun u => Hash.one u s
-- **A miss:** `(2 * x) * y` is `2 * (x * y)`, and computes `x * y` nowhere. **By the text:** `x + y` is in one grouping of a sum.
#guard let (x, y, z) : Term × Term × Term := (.leaf ⟨0, [0]⟩, .leaf ⟨1, [0]⟩, .leaf ⟨2, [0]⟩)
  !has (.mul (.mul (.lit 2) x) y) (.mul x y) ∧ has (.add (.add x y) z) (.add x y) ∧ !has (.add x (.add y z)) (.add x y)
-- The table has the first repeat, and not the second, which is a part of a sum.
def scaledProduct := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp ((2 * a) * b), sin (a * b))
#guard names scaledProduct = ["for i in 0..4: N[i] = A[i]*B[i]"] ∧ small scaledProduct
-- **Two parts that overlap** are the one tie: `a + b` and `b + c` in `a + b + c`. A part has no name, so there is nothing to pick.
#guard names (pair fun i => do let (a, b, c) := (← load 0 [i], ← load 1 [i], ← load 2 [i])
                               return (exp (a + b) + exp (b + c), a + b + c)) = []

/-! ### The walk -/
-- **Arguments.** `softmax(A)` and `softmax(B)`: the sums are one subroutine, called with `A`, and with `B` for `A`.
instance : Inhabited Node := ⟨.cell 0 .here⟩
def softmaxes := kernel [(0, [4]), (1, [4])] [(4, [4]), (5, [4])] do
  for (a, p) in [(0, 4), (1, 5)] do loop 4 fun i => do
    emit (.write p [i] (.div (exp (← load a [i])) (← reduce .add 4 fun k => return exp (← load a [k]))))
#guard let b := bodies softmaxes; sign (b[0]!) ⟨1, ((), 0)⟩ = sign (b[1]!) ⟨1, ((), 0)⟩ ∧ matchings every b[0]! b[1]! = [[(0, 1)]]
-- **Lost:** `a * 2` and `a + a`, each as its text has it. One fingerprint, and the walk has no law that adds like operands. Written
-- from the table they are one value. So a value is written by its operands after the laws, and never as it was first met.
#guard let a := Node.cell 0 (.place 1 [{ sum := ((0 : ℤ), (1 : ℤ)) }]); let sum l := Node.apply .sum 0 (l.map (.many · .here a))
  sign (sum [2]) ⟨1, ((), 0)⟩ = sign (sum [1, 1]) ⟨1, ((), 0)⟩ ∧ matchings every (sum [2]) (sum [1, 1]) = []
-- **Under other names it is not one body.** The coordinates of a name follow its first load, and the numbers of the buffers say which is
-- first. So with `A` and `B` renamed the name is written with its loops the other way round, and the walk misses it.
def outer (a b : Buffer) := kernel [(0, [2]), (1, [2])] [(5, [2, 2])] do loop 2 fun i => loop 2 fun j => do
  let (x, y) := (← load a [i], ← load b [j]); emit (.write 5 [i, j] (exp (x * y) * sin (x * y) * exp x))
#guard [outer 0 1, outer 1 0].map (fun K => ((bodyOf K).cells.map (Examples.textStored ["A", "B", "C", "D", "P", "Q", "N", "R"]))) =
  [["for i in 0..2: for j in 0..2: Q[i, j] = N[i]*R[i, j]*R[i, j]"], ["for i in 0..2: for j in 0..2: Q[i, j] = N[i]*R[j, i]*R[j, i]"]]
#guard NormalForm.table (renameKernel (Equiv.swap 0 1) (outer 0 1)) = NormalForm.table (outer 1 0) ∧ small (outer 0 1) ∧
  matchings every (nestsOf (bodyOf (outer 0 1))) (nestsOf (bodyOf (outer 1 0))) = []

/-! ### Two members of a set with one fingerprint -/

/-- One cell from the first cells of `n` inputs. The label of each input, made in rounds as for the key. -/
def cell (n : ℕ) (m : (Buffer → Expr Name) → Expr Name) : Kernel := kernel ((List.range n).map (·, [1])) [(n, [1])] do
  loop 1 fun i => do let l ← (List.range n).mapM (load · [i]); emit (.write n [i] (m (l.getD · 0)))
def labels (n : ℕ) (K : Kernel) : List ℚ := ((refine K (n + 1) ((List.range (n + 1)).map (·, 0))).take n).map (·.2)
/-- A text with its names in the order of their first use. All that differs between two orders of tied members is the names. -/
def firstUse (l : List Buffer) : List ℕ := l.map (l.eraseDups.idxOf ·)
-- **Swapped by a symmetry, and still two texts:** `exp(A) * exp(B) + sin(A) * sin(B)`. Each of the products settles its tie alone.
def twice := cell 2 fun a => exp (a 0) * exp (a 1) + sin (a 0) * sin (a 1)
#guard (labels 2 twice).dedup.length = 1 ∧ NormalForm.table (renameKernel (Equiv.swap 0 1) twice) = NormalForm.table twice ∧
  firstUse [0, 1, 0, 1] ≠ firstUse [0, 1, 1, 0]
-- **No symmetry at all:** the products along a triangle and a square. All inputs have one label, and each symmetry keeps the triangle.
def edges : List (Buffer × Buffer) := [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)]
#guard (labels 7 (cell 7 fun a => (edges.map fun e => a e.1 * a e.2).sum)).dedup.length = 1 ∧ (List.range 7).permutations.all fun g =>
  (edges.all fun e => let (a, b) := (g.getD e.1 0, g.getD e.2 0); (a, b) ∈ edges ∨ (b, a) ∈ edges) → g.getD 0 0 < 3
#guard let text l := firstUse (l.flatMap fun (e : Buffer × Buffer) => [e.1, e.2]); text edges ≠ text (edges.rotate 3)

/-! ### What one run sees -/

-- **A test on a loaded value.** `exp(t ? a : b)` and `exp(a)` are one value in the run where `t` holds, and two in the other.
def row (t : Bool) := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (← pick t (a + 1) b), sin (exp (a + 1)))
#guard names (row true) = ["for i in 0..4: N[i] = A[i] + 1"] ∧ names (row false) = []

/-- Over 12 trips the pairs of trips at which a value repeats, all of them, and those among the two first and two last. -/
def repeated (v : ℤ → Term) : List (ℕ × ℕ) × List (ℕ × ℕ) :=
  let among (l : List ℕ) := (l ×ˢ l).filter fun (i, j) => i < j ∧ Hash.one (v i) (v j)
  (among (List.range 12), among (keep 2 true 12))
-- **Seen at no end:** `A[min(i, 5)] * B[max(i, 7)]` is one value at the trips 5 to 7.
#guard repeated (fun i => .mul (.leaf ⟨0, [min i 5]⟩) (.leaf ⟨1, [max i 7]⟩)) = ([(5, 6), (5, 7), (6, 7)], [])
-- **Seen at both ends, and wrong between:** `exp(A[max(0, min(i - 4, 3))])` does not move at either end.
#guard let r := repeated fun i => .call .exp (.leaf ⟨0, [max 0 (min (i - 4) 3)]⟩); r.2 = [(0, 1), (10, 11)] ∧ (4, 5) ∉ r.1
-- **What the check must not share.** Two values are one at the trips that were kept, so a check at those trips lets one stand for the other.
#guard let v (k i : ℤ) : Term := .call .exp (.leaf ⟨0, [max 0 (min (i - k) 3)]⟩); let same (i : ℕ) := Hash.one (v 4 i) (v 5 i)
  (keep 2 true 12).all same ∧ !(List.range 12).all same

end NormalForm.Core.Repeats
