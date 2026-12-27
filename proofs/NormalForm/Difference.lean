import Mathlib.Algebra.Order.Monoid.Unbundled.WithTop
import Mathlib.Algebra.Order.Ring.Int
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Int.Range

/-!
# Comparisons of two loop coordinates and a number

What the statements about such comparisons speak of: a system of them and its solutions, the tightest bounds it implies,
the tests made of them, and a nest whose ranges read the loops around it. The last part says what is proved, and
`Tightest` proves it. Nothing in the kernels or in their normal form reads this file.

The variables are numbered `0..n + 1`. Variable 0 is not a coordinate: it stands for nought. So a bound on one coordinate
is a comparison like any other, `x a - x 0 <= c` or `x 0 - x a <= c`, and the proofs have one case where they would have
three. The coordinates are the variables from 1 on.
-/

namespace NormalForm

variable {n : ℕ}

/-! ### Systems and their solutions -/

/-- The difference constraint `x left - x right <= bound`, which is `x left <= x right + bound`. -/
structure Difference (n : ℕ) where
  left : Fin (n + 1)
  right : Fin (n + 1)
  bound : ℤ

def Difference.Holds (d : Difference n) (x : Fin (n + 1) → ℤ) : Prop := x d.left - x d.right ≤ d.bound

/-- The constraint that holds exactly where `d` does not: the values are whole, so `not a <= b` is `b <= a - 1`. -/
def Difference.negated (d : Difference n) : Difference n := ⟨d.right, d.left, -d.bound - 1⟩

/-- A conjunction of constraints. -/
abbrev System (n : ℕ) := List (Difference n)

/-- An assignment of integers to the coordinates that satisfies every constraint. Variable 0 is nought. -/
def System.Solves (S : System n) (x : Fin (n + 1) → ℤ) : Prop := x 0 = 0 ∧ ∀ d ∈ S, d.Holds x

def System.Solvable (S : System n) : Prop := ∃ x, S.Solves x

/-- `x a - x b <= c` holds at every solution. -/
def System.Implies (S : System n) (a b : Fin (n + 1)) (c : ℤ) : Prop := ∀ x, S.Solves x → x a - x b ≤ c

/-- Both have the same solutions. -/
def System.Same (S T : System n) : Prop := ∀ x, S.Solves x ↔ T.Solves x

/-- What adding constraints up derives: `S.Derives a b c` says that a chain of constraints of `S` leads from `a` to `b`,
each starting at the variable where the one before ends, and that their bounds add up to `c`. Added up, they say
`x a - x b <= c`. A chain from `a` to `a` is a cycle. -/
inductive System.Derives (S : System n) : Fin (n + 1) → Fin (n + 1) → ℤ → Prop
  | nil (a : Fin (n + 1)) : S.Derives a a 0
  | cons {d : Difference n} {b : Fin (n + 1)} {c : ℤ} : d ∈ S → S.Derives d.right b c → S.Derives d.left b (d.bound + c)

/-! ### The tightest bounds -/

/-- A bound on `x a - x b` for every ordered pair, where `⊤` is no bound. -/
abbrev Bounds (n : ℕ) := Fin (n + 1) → Fin (n + 1) → WithTop ℤ

/-- The bounds as they are written: the least one given for each pair, and 0 for a variable and itself. -/
def System.written : System n → Bounds n
  | [] => fun a b => if a = b then 0 else ⊤
  | d :: S => fun a b => if d.left = a ∧ d.right = b then min d.bound (System.written S a b) else System.written S a b

/-- One step of tightening: a bound from `a` to `k` and one from `k` to `b` add up to one from `a` to `b`. -/
def Bounds.through (B : Bounds n) (k : Fin (n + 1)) : Bounds n := fun a b => min (B a b) (B a k + B k b)

/-- **The closure:** the bounds as written, tightened through each variable once. These are the lengths of shortest
paths, as Floyd and Warshall compute them. -/
def System.closure (S : System n) : Bounds n := (List.finRange (n + 1)).foldl Bounds.through S.written

/-- **The normal form** of the set of solutions: the closure, and `none` where there is no solution. A variable less
itself has a bound below 0 exactly in that case. -/
def System.normal (S : System n) : Option (Bounds n) := if ∀ a, 0 ≤ S.closure a a then some S.closure else none

/-! ### Tests -/

/-- A test made of comparisons of two variables and a number. -/
inductive DifferenceTest (n : ℕ)
  | le (d : Difference n)
  | not (t : DifferenceTest n)
  | and (t u : DifferenceTest n)
  | or (t u : DifferenceTest n)

namespace DifferenceTest

def eval (x : Fin (n + 1) → ℤ) : DifferenceTest n → Bool
  | le d => x d.left - x d.right ≤ d.bound
  | not t => !t.eval x
  | and t u => t.eval x && u.eval x
  | or t u => t.eval x || u.eval x

/-- The systems one of which holds exactly where the test is `value`: a disjunction of conjunctions. -/
def cases : DifferenceTest n → (value : Bool) → List (System n)
  | le d, true => [[d]]
  | le d, false => [[d.negated]]
  | not t, value => t.cases !value
  | and t u, true => (t.cases true).flatMap fun S => (u.cases true).map (S ++ ·)
  | and t u, false => t.cases false ++ u.cases false
  | or t u, true => t.cases true ++ u.cases true
  | or t u, false => (t.cases false).flatMap fun S => (u.cases false).map (S ++ ·)

/-- The test is `value` at every solution of the domain. -/
def Is (t : DifferenceTest n) (value : Bool) (domain : System n) : Prop := ∀ x, domain.Solves x → t.eval x = value

end DifferenceTest

/-! ### Nests -/

/-- The loop `for x coordinate in x first.1 + first.2 .. x stop.1 + stop.2`, whose range may read a loop around it. A range
from a number reads variable 0. -/
structure DifferenceLoop (n : ℕ) where
  coordinate : Fin (n + 1)
  first : Fin (n + 1) × ℤ
  stop : Fin (n + 1) × ℤ

/-- The two constraints a loop puts on its coordinate. -/
def DifferenceLoop.range (l : DifferenceLoop n) : System n :=
  [⟨l.first.1, l.coordinate, -l.first.2⟩, ⟨l.coordinate, l.stop.1, l.stop.2 - 1⟩]

/-- The points a nest passes, in order, the outermost loop first. `x` holds the coordinates of the loops around it. -/
def pointsFrom (x : Fin (n + 1) → ℤ) : List (DifferenceLoop n) → List (Fin (n + 1) → ℤ)
  | [] => [x]
  | l :: inner => (Int.range (x l.first.1 + l.first.2) (x l.stop.1 + l.stop.2)).flatMap fun v =>
      pointsFrom (Function.update x l.coordinate v) inner

/-- No loop sets variable 0 or the variable of a loop around it, and none reads its own variable or that of a loop
inside it. -/
def Nested : List (DifferenceLoop n) → Prop
  | [] => True
  | l :: inner => l.coordinate ≠ 0 ∧ (∀ m ∈ inner, m.coordinate ≠ l.coordinate) ∧
      (∀ m ∈ l :: inner, l.first.1 ≠ m.coordinate ∧ l.stop.1 ≠ m.coordinate) ∧ Nested inner

/-! ## What is proved -/

namespace Statement

/-! ### Comparisons of two loop coordinates and a number

A `System` is a conjunction of constraints `x a - x b <= c` over integers, where variable 0 stands for nought. -/

/-- **When a system has a solution:** exactly when no cycle of its constraints has a negative sum. A cycle with the sum
`c` says `x a - x a <= c`. -/
def solvable_iff : Prop :=
  ∀ (n : ℕ) (S : System n), S.Solvable ↔ ¬ ∃ a, ∃ c < 0, S.Derives a a c

/-- The closure finds such a cycle: a system has a solution exactly when tightening leaves no variable with a negative
bound on itself. -/
def solvable_computed : Prop := ∀ (n : ℕ) (S : System n), S.Solvable ↔ ∀ a, 0 ≤ S.closure a a

/-- **Adding constraints up is complete.** Where there is a solution, a bound is implied exactly when a chain of
constraints gives it or a tighter one. -/
def derives_complete : Prop :=
  ∀ (n : ℕ) (S : System n), S.Solvable → ∀ a b c, S.Implies a b c ↔ ∃ d ≤ c, S.Derives a b d

/-- The solutions are the assignments within the closure, for every system. -/
def closure_bounds : Prop :=
  ∀ (n : ℕ) (S : System n) (x : Fin (n + 1) → ℤ),
    S.Solves x ↔ x 0 = 0 ∧ ∀ a b, ((x a - x b : ℤ) : WithTop ℤ) ≤ S.closure a b

/-- **No bound of the closure can be tightened.** Some solution reaches it, and where there is no bound the solutions go
past every number. -/
def closure_reached : Prop :=
  ∀ (n : ℕ) (S : System n), S.Solvable → ∀ a b,
    (∀ c : ℤ, S.closure a b = c → ∃ x, S.Solves x ∧ x a - x b = c) ∧
      (S.closure a b = ⊤ → ∀ c : ℤ, ∃ x, S.Solves x ∧ c < x a - x b)

/-- **The closure decides what a system implies.** A system with no solution implies everything. -/
def implies_iff : Prop :=
  ∀ (n : ℕ) (S : System n) (a b : Fin (n + 1)) (c : ℤ), S.Implies a b c ↔ (S.Solvable → S.closure a b ≤ c)

/-- **The closure is a normal form of the set of solutions.** Two systems that each have a solution have the same
solutions exactly when their closures are the same. -/
def closure_unique : Prop :=
  ∀ (n : ℕ) (S T : System n), S.Solvable → T.Solvable → (S.Same T ↔ S.closure = T.closure)

/-- With `none` as the form of a system that has no solution, this holds of all systems. -/
def solutions_unique : Prop :=
  ∀ (n : ℕ) (S T : System n), (S.Same T ↔ S.normal = T.normal) ∧ (S.normal = none ↔ ¬ S.Solvable)

/-- **A test is a disjunction of systems.** It is true exactly where one of `cases true` holds, and false exactly where
one of `cases false` does. -/
def test_cases : Prop :=
  ∀ (n : ℕ) (t : DifferenceTest n) (value : Bool) (x : Fin (n + 1) → ℤ),
    t.eval x = value ↔ ∃ S ∈ t.cases value, ∀ d ∈ S, d.Holds x

/-- **Deciding a test on a domain.** It has one value at every solution of the domain exactly when no system for the
other value has a solution together with the domain. -/
def test_decided : Prop :=
  ∀ (n : ℕ) (t : DifferenceTest n) (value : Bool) (domain : System n),
    t.Is value domain ↔ ∀ S ∈ t.cases !value, ¬ System.Solvable (S ++ domain)

/-- Where it is neither true all over the domain nor false all over it, it is true at some solution and false at another.
Both can be said only of a domain with no point. -/
def test_mixed : Prop :=
  ∀ (n : ℕ) (t : DifferenceTest n) (domain : System n),
    (¬ t.Is true domain ∧ ¬ t.Is false domain ↔
      (∃ x, domain.Solves x ∧ t.eval x = true) ∧ ∃ x, domain.Solves x ∧ t.eval x = false) ∧
    (t.Is true domain ∧ t.Is false domain ↔ ¬ domain.Solvable)

/-- **The points of a nest are the solutions of its ranges,** also where a range reads the loops around it. The nest sets
every coordinate. -/
def nest_points : Prop :=
  ∀ (n : ℕ) (loops : List (DifferenceLoop n)), Nested loops → (∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) →
    ∀ x, x ∈ pointsFrom 0 loops ↔ System.Solves (loops.flatMap DifferenceLoop.range) x

/-- So two nests over the same coordinates pass the same points exactly when their ranges have one normal form, whichever
loop is outside. -/
def nest_unique : Prop :=
  ∀ (n : ℕ) (loops others : List (DifferenceLoop n)), Nested loops → Nested others →
    (∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) → (∀ a, a ≠ 0 → ∃ l ∈ others, l.coordinate = a) →
      ((∀ x, x ∈ pointsFrom 0 loops ↔ x ∈ pointsFrom 0 others) ↔
        System.normal (loops.flatMap DifferenceLoop.range) = System.normal (others.flatMap DifferenceLoop.range))

end Statement

end NormalForm
