import NormalForm.Core.NestedExamples
import NormalForm.Core.Repeats
import NormalForm.Core.WalkExamples

/-!
# Kernels with repeated work
-/

namespace NormalForm.Core.Repeats
open Hash Walk

/-- `P[i]` and `Q[i]` over 4 trips, from the inputs `A` to `D` of 4 cells each. -/
def pair (m : Index → M (Expr Name × Expr Name)) : Kernel :=
  kernel ((List.range 4).map (·, [4])) [(4, [4]), (5, [4])] do loop 4 fun i => do
    let (p, q) ← m i; emit (.write 4 [i] p); emit (.write 5 [i] q)
def exp (x : Expr Name) : Expr Name := .call .exp x
def sin (x : Expr Name) : Expr Name := .call .sin x
/-- How many values of the table are used twice or more. -/
def twice (K : Kernel) : ℕ := let T := NormalForm.table K; (distinct T).countP fun s => 2 ≤ (uses T).count s
/-- How often the value of a hash is used, by the hashes alone, against by the values. -/
def counted (K : Kernel) : Bool := let T := NormalForm.table K; let hash (t : Tree) := list (model.hash (Statement.term t))
  (uses T).all fun s => (uses T).count s = ((uses T).map hash).count (hash s)

/-! ### Three kinds of repeat, one count -/

-- **Twice in one trip,** spelled `(a + b) * 2` and `b + a`. The other kernel computes it once and reads it twice.
def doubled := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp ((a + b) * 2) * sin (b + a), 0)
def doubled' := pair fun i => do let v ← give (.assign · ((← load 1 [i]) + (← load 0 [i]))); return (sin v * exp (v + v), 0)
#guard twice doubled = 4 ∧ counted doubled ∧ NormalForm.table doubled = NormalForm.table doubled'
-- **By a loop that it does not read,** and in two cells.
section
open NormalForm.Examples Stmt Core.Examples
/-- `O[i, j] = (A[i] + B[i]) * A[j]`: the sum is computed in both loops, or ahead of the inner one. -/
def inBoth := kernel [3] [3] [3, 3] [.loop 0 3 none [.loop 1 3 none [load 0 0 [a 0], load 1 1 [a 0], load 2 0 [a 1],
  write 2 [a 0, a 1] ((v 0 + v 1) * v 2)]]]
def ahead := kernel [3] [3] [3, 3] [.loop 0 3 none [load 0 0 [a 0], load 1 1 [a 0], assign 3 (v 1 + v 0),
  .loop 1 3 none [load 2 0 [a 1], write 2 [a 0, a 1] (v 2 * v 3)]]]
end
#guard twice inBoth = 3 ∧ counted inBoth ∧ NormalForm.table inBoth = NormalForm.table ahead
def inCells := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (a + b), exp (b + a))
#guard twice inCells = 4 ∧ counted inCells
-- **No repeat:** a load, a number, and the factor of `v * v`, which is one operand.
#guard twice (pair fun i => do let a ← load 0 [i]; return (a * exp a, 3 * a + 3)) = 0
#guard let used (f : Expr Name → Expr Name → Expr Name) := pair fun i => do let v := (← load 0 [i]) + (← load 1 [i]); return (exp (f v v), 0)
  [(· * ·), fun v w => v * sin w].map (twice <| used ·) = [0, 4]

/-! ### A sum and its multiple -/

def both (f g : Expr Name → Expr Name → Expr Name) : Kernel := pair fun i => do
  let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (f a b), sin (g a b))
-- They are one value. A minus is a multiple, and a number in the sum goes along.
#guard [both (· + ·) fun a b => 2 * a + b * 2, both (· - ·) fun a b => b - a, both (fun a _ => a + 1) fun a _ => 2 * a + 2,
  both (fun a b => 3 * a + b) fun a b => 6 * a + 2 * b].all (twice · = 4)
-- **A multiple of a load is no work,** and `2 * a + 1` is no multiple of `a + 1`.
#guard [both (fun a _ => 2 * a) fun a _ => a * 2, both (fun a _ => a + 1) fun a _ => 2 * a + 1].all (twice · = 0)
-- **It can repeat across trips:** `exp(A[i] - A[3 - i])` is `-1` times itself turned around, so four trips have two values.
#guard twice (pair fun i => do return (exp ((← load 0 [i]) - (← load 0 [.sub 3 i])), 0)) = 2

/-! ### A loop that two sums share -/

def looped (f : Expr Name → Expr Name → Expr Name) := pair fun i => do
  let s ← reduce .add 4 fun j => load 2 [j]; return (exp (f s (← load 0 [i])), sin (f s (← load 1 [i])))
-- **In a sum it is no value of the table:** its trips are operands of each sum. As the factor of a product it is one.
#guard twice (looped (· + ·)) = 0 ∧ twice (looped (· * ·)) = 1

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
#guard twice scaledProduct = 4
-- **Two parts that overlap:** `a + b` and `b + c` in `a + b + c`. A part of a sum is no value of the table.
#guard twice (pair fun i => do let (a, b, c) := (← load 0 [i], ← load 1 [i], ← load 2 [i])
                               return (exp (a + b) + exp (b + c), a + b + c)) = 0

/-! ### The walk -/
-- **Arguments.** `softmax(A)` and `softmax(B)`: the sums are one subroutine, called with `A`, and with `B` for `A`.
instance : Inhabited Node := ⟨.cell 0 .here⟩
def softmaxes := kernel [(0, [4]), (1, [4])] [(4, [4]), (5, [4])] do
  for (a, p) in [(0, 4), (1, 5)] do loop 4 fun i => do
    emit (.write p [i] (.div (exp (← load a [i])) (← reduce .add 4 fun k => return exp (← load a [k]))))
#guard let b := bodies softmaxes; sign (b[0]!) ⟨1, ((), 0)⟩ = sign (b[1]!) ⟨1, ((), 0)⟩ ∧ matchings every b[0]! b[1]! = [[(0, 1)]]
-- **Lost:** `a * 2` and `a + a`, each as its text has it. One fingerprint, and the walk has no law that adds like operands. In
-- the table they are one value.
#guard let a := Node.cell 0 (.place 1 [{ sum := ((0 : ℤ), (1 : ℤ)) }]); let sum l := Node.apply .sum 0 (l.map (.many · .here a))
  sign (sum [2]) ⟨1, ((), 0)⟩ = sign (sum [1, 1]) ⟨1, ((), 0)⟩ ∧ matchings every (sum [2]) (sum [1, 1]) = []

/-! ### Two members of a set with one fingerprint -/

/-- One cell from the first cells of `n` inputs. The label of each input, made in rounds as for the key. -/
def cell (n : ℕ) (m : (Buffer → Expr Name) → Expr Name) : Kernel := kernel ((List.range n).map (·, [1])) [(n, [1])] do
  loop 1 fun i => do let l ← (List.range n).mapM (load · [i]); emit (.write n [i] (m (l.getD · 0)))
def labels (n : ℕ) (K : Kernel) : List ℚ := ((refine K (n + 1) ((List.range (n + 1)).map (·, 0))).take n).map (·.2)
/-- A text with its names in the order of their first use. All that differs between two orders of tied members is the names. -/
def firstUse (l : List Buffer) : List ℕ := l.map (l.eraseDups.idxOf ·)
-- **Swapped by a symmetry, and still two texts:** `exp(A) * exp(B) + sin(A) * sin(B)`. Each of the products settles its tie alone.
def mixed := cell 2 fun a => exp (a 0) * exp (a 1) + sin (a 0) * sin (a 1)
#guard (labels 2 mixed).dedup.length = 1 ∧ NormalForm.table (renameKernel (Equiv.swap 0 1) mixed) = NormalForm.table mixed ∧
  firstUse [0, 1, 0, 1] ≠ firstUse [0, 1, 1, 0]
-- **No symmetry at all:** the products along a triangle and a square. All inputs have one label, and each symmetry keeps the triangle.
def edges : List (Buffer × Buffer) := [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)]
#guard (labels 7 (cell 7 fun a => (edges.map fun e => a e.1 * a e.2).sum)).dedup.length = 1 ∧ (List.range 7).permutations.all fun g =>
  (edges.all fun e => let (a, b) := (g.getD e.1 0, g.getD e.2 0); (a, b) ∈ edges ∨ (b, a) ∈ edges) → g.getD 0 0 < 3
#guard let text l := firstUse (l.flatMap fun (e : Buffer × Buffer) => [e.1, e.2]); text edges ≠ text (edges.rotate 3)

/-! ### What one run sees -/

-- **A test on a loaded value.** `exp(t ? a : b)` and `exp(a)` are one value in the run where `t` holds, and two in the other.
def row (t : Bool) := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (← pick t (a + 1) b), sin (exp (a + 1)))
#guard twice (row true) = 4 ∧ twice (row false) = 0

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
