import NormalForm.Core.HashTestsExamples
import NormalForm.Core.WalkChoices
import NormalForm.Core.WalkExamples

/-!
# Choices compared by the walk, and written as one body
-/

namespace NormalForm.Core.Walk.Choices
open Hash (Compare drawn)

/-! ### Values -/

instance : Inhabited Node := ⟨.cell 0 .here⟩
instance (n : ℕ) : OfNat Node n := ⟨.apply .sum n []⟩
instance : Add Node := ⟨fun x y => .apply .sum 0 [x, y]⟩
instance : Mul Node := ⟨fun x y => .apply .product 0 [x, y]⟩
def top (x y : Node) : Node := .apply .maximum 0 [x, y]
def exp (x : Node) : Node := .apply (.call .exp) 0 [x]
def cell (b : Buffer) : Node := .cell b .here
def x := cell 0  def y := cell 1  def z := cell 2  def a := cell 3  def b := cell 4  def c := cell 5  def d := cell 6
/-- `x < y ? yes : no` and `y <= x ? yes : no` on numbers with a fraction. -/
def less (x y yes no : Node) : Node := choice false .less x y yes no
def most (x y yes no : Node) : Node := choice false .most x y yes no

/-- **Who says that two operands are one:** the walk, with every buffer matched to itself. -/
def equal (s t : Node) : Bool := (walk every s t []).any fun u => u.2 = 1 ∧ u.1.all fun p => p.1 = p.2
example : ∀ s t, equal s t → Alike id 1 s t := fun s t h => by
  obtain ⟨⟨m, r⟩, found, h⟩ := List.any_eq_true.1 h
  simp only [Bool.decide_and, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨rfl, h⟩ := h
  exact (walk_sound _ _ _ _ found).2.2.2 id h
/-- The laws of a settled arm, as far as the examples need them: a sum in a sum is one sum, a product in a product one product, `1 * x`
is `x` and `0 * x` is `0`. -/
def tidy : Node → Node
  | .cell b p => .cell b p
  | .many q r s => .many q r (tidy s)
  | .apply op c l =>
    let l := l.map tidy
    match op with
    | .sum => let parts := l.map fun s => match s with | .apply .sum c l => (c, l) | s => (0, [s])
      let c := c + (parts.map (·.1)).sum
      match parts.flatMap (·.2) with | [s] => if c = 0 then s else .apply .sum c [s] | l => .apply .sum c l
    | .product => match (l.flatMap fun s => match s with | .apply .product _ l => l | s => [s]).filter fun s => !equal s 1 with
      | [s] => s
      | l => if l.any (equal · 0) then 0 else .apply .product 0 l
    | op => .apply op c l
def body (ts : List Ask) (s : Node) : Node := written equal id tidy 9 ts (tidy s)
/-- The body of `s` is `e`. -/
def writes (ts : List Ask) (s e : Node) : Bool := equal (body ts s) (tidy e)
/-- One value in each of 12 runs, by its hash. -/
def agree (s t : Node) : Bool := ((List.range 12).map drawn).all fun R =>
  let hash s := (Hash.list (val (pair R) R.answer two s ⟨0, ()⟩).1); hash s = hash t
/-- Two spellings: their bodies are one for the walk, and each body says what its value says. -/
def one (ts : List Ask) (s t : Node) : Bool := equal (body ts s) (body ts t) && agree (body ts s) s && agree (body ts t) t
def t : Ask := ⟨false, .less, z, 1⟩
def u : Ask := ⟨false, .less, y, 1⟩

/-! ### The walk -/

-- **A function of two parameters:** its parameters are loads, and each name is matched to itself. `x - y` with the two exchanged is another
-- function, and `x * y` is the same one. With names that are free the walk says yes to both.
def minus (x y : Node) : Node := .apply .sum 0 [x, .many (-1) .here y]
def fixed (s t : Node) : Bool := (own s.loads, 1) ∈ walk every s t (own s.loads)
#guard !fixed (minus x y) (minus y x) ∧ fixed (x * y) (y * x) ∧ matchings every (minus x y) (minus y x) = [[(0, 1), (1, 0)]]
/-- `s` with an operand for each load, by the number of its buffer. -/
def on (s : Node) (l : List Node) : Node := s.fill fun b _ => l.getD b 0
-- **A function with its operands put in:** parameters 0 and 1, over `x` and `y` or in the other order. The order of the parameters says nothing.
#guard let (p, q) := (cell 0, cell 1)
  fixed (on (minus p q) [x, y]) (on (minus q p) [y, x]) ∧ !fixed (on (minus p q) [x, y]) (on (minus q p) [x, y]) ∧
  !fixed (on (minus p q) [x, y]) (on (minus p q) [y, x])
-- Two parameters of one operand are one value. No matching of the parameters one for one finds that.
#guard let (p, q) := (cell 0, cell 1)
  fixed (on (p * exp q) [x, x]) (on (p * exp p) [x]) ∧ matchings every (p * exp q) (p * exp p) = []
-- **A sum in a sum is no sum of three for the walk.** Who hands it the values joins the two first, where their types are one.
#guard !fixed ((x + y) + z) ((z + y) + x) ∧ fixed (tidy ((x + y) + z)) (tidy ((z + y) + x))
-- The names of a choice are matched like the names of an operation: both sides, then both arms, each in its place.
#guard matchings every (less x y a b) (less a b x y) = [[(0, 3), (1, 4), (3, 0), (4, 1)]]
-- Inside a side or an arm a sum has no order.
#guard equal (less (x + y) 1 a (b * c)) (less (y + x) 1 a (c * b))
-- **Strict.** Another comparison, other arms, or a whole number in place of another number make another node.
#guard !equal (less x y a b) (most x y a b) ∧ !equal (less x y a b) (less x y b a) ∧ !equal (less x y a b) (choice true .less x y a b)
-- `x < y ? a : b` and `y <= x ? b : a` differ at a NaN.
#guard !equal (less x y a b) (most y x b a) ∧ !agree (less x y a b) (most y x b a)
-- `x == y` is `y == x`. The arms keep their places, and so do the sides of `x < y`.
def same (x y yes no : Node) : Node := choice false .equal x y yes no
#guard equal (same x y a b) (same y x a b) ∧ equal (same (x + y) 1 a b) (same 1 (y + x) a b)
#guard !equal (same x y a b) (same y x b a) ∧ !equal (same x y a b) (same a y x b) ∧ !equal (less x y a b) (less y x a b)
-- It has no groups: `(x == y) == z` and `x == (y == z)` are two, each with a test as the value 1 or 0.
#guard !equal (same (same x y 1 0) z a b) (same x (same y z 1 0) a b) ∧ !agree (same (same x y 1 0) z a b) (same x (same y z 1 0) a b)
-- Both orders are tried, so a name can settle which one it is.
#guard matchings every (same x y a a) (same y x a a) = [[(0, 1), (1, 0), (3, 3)], [(0, 0), (1, 1), (3, 3)]]
-- **A collision that no number of runs ends.** `x == 1000 ? a : b` and `b` have one fingerprint, and the walk says no.
#guard agree (choice true .equal x (.apply .sum 1000 []) a b) b ∧ !equal (choice true .equal x (.apply .sum 1000 []) a b) b

/-! ### The step -/

-- `t ? x + 1 : y + 1` is `(t ? x : y) + 1`, and `t ? x + 1 : x` is `x + (t ? 1 : 0)`.
#guard writes [t] (t.choose (x + 1) (y + 1)) (t.choose x y + 1) ∧ writes [t] (t.choose (x + y + 1) (y + x)) (x + y + t.choose 1 0)
-- Where one arm is no sum, the sum is not in every row, and the choice stands.
#guard writes [t] (t.choose (x + 1) x) (t.choose (x + 1) x)
-- One operand stays inside, or several. With nothing in common the choice stands around the operation.
#guard writes [t] (t.choose (a * x * y) (b * x)) (x * t.choose (a * y) b) ∧ writes [t] (t.choose (a + b) (c + d)) (t.choose (a + b) (c + d))
#guard writes [t] (t.choose (top x a) (top b x)) (top x (t.choose a b))
-- From the outside in: `t ? exp(x + a) : exp(x + b)`.
#guard writes [t] (t.choose (exp (x + a)) (exp (b + x))) (exp (x + t.choose a b))

/-! ### One body -/

-- **Where a choice stands says nothing.**
#guard one [t] (t.choose (x + 1) (y + 1)) (t.choose x y + 1)
#guard one [t] (exp (t.choose a c) + exp (t.choose b d)) (t.choose (exp a + exp b) (exp c + exp d))
#guard one [t] (t.choose x y * t.choose a b) (t.choose (x * a) (y * b))
#guard one [t] (x + (y + t.choose a b)) (t.choose (y + (x + a)) ((x + y) + b))
-- Two tests that do not read each other, in either order of nesting. Both spellings use one order of the tests.
#guard one [t, u] (t.choose (u.choose a b) (u.choose c d)) (u.choose (t.choose a c) (t.choose b d))
#guard one [t, u] (t.choose (u.choose a b) c) (u.choose (t.choose a c) (t.choose b c))
-- Taking the tests out does not leave the operands of a sum multiplied out: each choice is back at its own operand.
#guard writes [t, u] (t.choose a b + u.choose c d) (t.choose a b + u.choose c d)
-- A choice with equal arms is its arm, and a test under itself is settled.
#guard one [t] (t.choose (x + y) (y + x)) (x + y) ∧ one [t] (t.choose (t.choose a b) c) (t.choose a c)
/-- An expression, or a value with choices, as a graph. It reads the operations of `Core/HashTestsExamples`. -/
def ofExpr {α : Type} (f : α → Node) : Expr α → Node
  | .lit q => .apply .sum q [] | .leaf v => f v | .add s t => ofExpr f s + ofExpr f t | .mul s t => ofExpr f s * ofExpr f t
  | .sub s t => ofExpr f s + .apply .product (-1) [ofExpr f t] | .max s t => top (ofExpr f s) (ofExpr f t)
  | .call g s => .apply (.call g) 0 [ofExpr f s]
  | _ => cell 99
/-- The load that `at_` is: at the place 0. -/
def first (b : Buffer) : Node := .cell b (.place 0 [{ sum := (0 : ℤ) }])
def ofGated : Hash.Gated → Node
  | .plain t => ofExpr (fun l => first l.buffer) t
  | .apply e parts => ofExpr (fun i => ofGated (parts i)) e
  | .choose w is x y a b => choice w is (ofGated x) (ofGated y) (ofGated a) (ofGated b)
/-- The graph says what the value says, in each of 12 runs. So an operation that is not read above does not pass. -/
def faithful (s : Hash.Gated) : Bool := ((List.range 12).map drawn).all fun R =>
  Hash.list (val (pair R) R.answer two (ofGated s) ⟨0, ()⟩).1 = Hash.list (R.value s).1
-- **The second hash needs this step ahead of it.** The pairs that it would tell apart are one body each: a factor that both arms share goes
-- outside, and a test under itself is settled.
#guard Hash.oneWritten.all fun (_, s, s') => faithful s ∧ faithful s' ∧ one [⟨true, .less, first 0, .apply .sum 100 []⟩] (ofGated s) (ofGated s')
-- The other order of two stores under opposite tests. With "not `x < 100`" read as `100 <= x` they stay two.
#guard let t : Ask := ⟨true, .less, first 0, .apply .sum 100 []⟩; let u : Ask := ⟨true, .most, .apply .sum 100 [], first 0⟩
  let (a, b, c) := (first 3, first 4, first 5)
  one [t] (t.choose a (t.choose c b)) (t.choose a b) ∧ !one [t, u] (u.choose b (t.choose a c)) (t.choose a b)
-- **Kernels that another key joins** are two, whatever their buffers and outputs are called.
#guard (Hash.joinedBySet ++ Hash.joinedOtherwise).all fun (_, K, L) => let kernel (K : List Hash.Gated) := Node.apply .kernel 0 (K.map ofGated)
  (K ++ L).all faithful ∧ matchings every (kernel K) (kernel K) ≠ [] ∧ matchings every (kernel K) (kernel L) = []
-- Without `a * b` the first pair is one kernel, with two names changed.
#guard let kernel (b z : Hash.Gated) := Node.apply .kernel 0 (([Hash.p Hash.a b, Hash.q Hash.c z] : List Hash.Gated).map ofGated)
  matchings every (kernel Hash.b Hash.z) (kernel Hash.z Hash.b) ≠ []
-- **A comparison as a value,** and **a store under a test,** which keeps what the cell held.
#guard one [t] (t.choose 1 0 * a) (t.choose a 0) ∧ writes [t] (t.choose (c + a) c) (t.choose (c + a) c)

/-! ### Two bodies, for the log -/

-- **A row that cannot be:** `x < 1` without `x < 2`. The step does not know, and writes two bodies. With whole numbers all runs agree.
def low (n : ℕ) : Ask := ⟨true, .less, x, .apply .sum n []⟩
def nested := (low 1).choose a ((low 2).choose b c)
def nested' := (low 2).choose ((low 1).choose a b) c
#guard agree nested nested' ∧ !one [low 1, low 2] nested nested' ∧ !one [low 2, low 1] nested nested'
-- **A test that always holds** is a test: `1 < 2 ? a : b` against `a`.
#guard let s : Ask := ⟨true, .less, 1, 2⟩; agree (s.choose a b) a ∧ !one [s] (s.choose a b) a
-- **Two orders of the tests** are two bodies, so the order is the writer's to fix.
#guard let s := t.choose (u.choose a b) (u.choose c d); !equal (body [t, u] s) (body [u, t] s)
-- **A choice inside a loop** is left there: a test may read the trip. `sum of (t ? X[i] : Y[i])` against `t ? sum of X[i] : sum of Y[i]`.
def total (s : Node) : Node := .apply .sum 0 [.many 1 (.count 0 { sum := (4 : ℤ) }) s]
def trip (b : Buffer) : Node := .cell b (.place 1 [{ sum := ((0 : ℤ), (1 : ℤ)) }])
#guard let (s, s') := (total (t.choose (trip 3) (trip 4)), t.choose (total (trip 3)) (total (trip 4))); agree s s' ∧ !one [t] s s'
-- **A test that reads a choice.** It is found where the tests in the list are spelled as they stand after the one inside is settled.
def after (s : Node) : Ask := ⟨false, .less, s, 1⟩
#guard [[t, after (t.choose x y)], [t, after x, after y]].map (fun ts => one ts ((after (t.choose x y)).choose a b)
  (t.choose ((after x).choose a b) ((after y).choose a b))) = [true, true]
end NormalForm.Core.Walk.Choices
