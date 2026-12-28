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
def bodyOf (K : Kernel) : NormalForm.Core.Form := body [plain, boxed, clamps] (NormalForm.table K)
/-- The names of a body. The calls are not in the text. -/
def names (K : Kernel) : List String := (bodyOf K).names.map (Examples.textStored ["A", "B", "C", "D", "P", "Q", "N", "R", "S", "T"])
/-- It says the table, and computes nothing twice. -/
def small (K : Kernel) : Bool := (bodyOf K).says = NormalForm.table K ∧ (bodyOf K).Small []
/-- One body, and the walk says yes. -/
def one (K L : Kernel) : Bool := small K ∧ names K = names L ∧ matchings every (nestsOf (bodyOf K)) (nestsOf (bodyOf L)) ≠ []
/-- How often the value of a hash is used, by the hashes alone, against by the values. -/
def counted (K : Kernel) : Bool := let T := NormalForm.table K; let hash (t : Tree) := list (model.hash (Statement.term t))
  (uses T).all fun s => (uses T).count s = ((uses T).map hash).count (hash s)

/-! ### Three kinds, one rule -/

-- **Twice in one trip,** spelled `a * 2` and `a + a`. The other kernel computes it once and reads it twice.
def doubled := pair fun i => do let a ← load 0 [i]; return (exp (a * 2) * sin (a + a), 0)
def doubled' := pair fun i => do let v ← give (.assign · (2 * (← load 0 [i]))); return (sin v * exp v, 0)
#guard names doubled = ["for i in 0..4: N[i] = 2*A[i]"] ∧ one doubled doubled' ∧ counted doubled
-- **By a loop that it does not read,** and in two cells.
#guard one Examples.inBoth Examples.ahead ∧ counted Examples.inBoth
def inCells := pair fun i => do let (a, b) := (← load 0 [i], ← load 1 [i]); return (exp (a + b), exp (b + a))
#guard names inCells = ["for i in 0..4: N[i] = A[i] + B[i]"] ∧ small inCells ∧ counted inCells
-- The names are those of `NestedNames` on its kernels. Sums that the loaded cells do not tell apart have none.
#guard [Examples.inBoth, Examples.copied, Examples.running, Examples.inCalls id, Examples.partOf].all fun K =>
  some (Examples.names (bodyOf K)) = Examples.named K
-- **No name:** a load, a number, and the factor of `v * v`, which is one operand.
#guard names (pair fun i => do let a ← load 0 [i]; return (a * exp a, 3 * a + 3)) = []
#guard names (pair fun i => do let v := (← load 0 [i]) + (← load 1 [i]); return (exp (v * v), 0)) = []
#guard names (pair fun i => do let v := (← load 0 [i]) + (← load 1 [i]); return (exp (v * sin v), 0)) ≠ []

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
def x : Term := .leaf ⟨0, [0]⟩
def y : Term := .leaf ⟨1, [0]⟩
def z : Term := .leaf ⟨2, [0]⟩
-- **A miss:** `(2 * x) * y` is `2 * (x * y)`, and computes `x * y` nowhere. **By the text:** `x + y` is in one grouping of a sum.
#guard !has (.mul (.mul (.lit 2) x) y) (.mul x y) ∧ has (.add (.add x y) z) (.add x y) ∧ !has (.add x (.add y z)) (.add x y)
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
-- from the table they are one, above. So a value is written by its operands after the laws, and never as it was first met.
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
