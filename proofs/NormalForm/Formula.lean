import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.PNat.Defs
import NormalForm.Opset

/-!
# Integer expressions of one loop variable

What the statements about one loop variable speak of: the expressions, the shape every one of them has, and their normal
form. The last part says what is proved, and `Straight` proves it. Nothing in the kernels or in their normal form reads
this file.
-/

namespace NormalForm

/-! ### The expressions -/

mutual

/-- An integer expression of one loop variable. It has every operation of an `Index`, and a choice besides, which an
`Index` does not have. -/
inductive Formula
  | lit (n : ℤ)
  /-- The loop variable. -/
  | var
  | add (a b : Formula)
  | sub (a b : Formula)
  /-- The product by an integer literal, which may be negative. -/
  | mul (n : ℤ) (a : Formula)
  /-- The quotient by a positive literal, rounded down. -/
  | div (a : Formula) (n : ℕ+)
  /-- The remainder by a positive literal. -/
  | mod (a : Formula) (n : ℕ+)
  | min (a b : Formula)
  | max (a b : Formula)
  /-- `t ? a : b` -/
  | choose (t : Test) (a b : Formula)

/-- A test on one loop variable. -/
inductive Test
  /-- `a <= b` -/
  | le (a b : Formula)
  | not (t : Test)
  | and (t u : Test)
  | or (t u : Test)

end

mutual

/-- The integer at the trip `x`. -/
def Formula.eval (x : ℕ) : Formula → ℤ
  | .lit n => n
  | .var => x
  | .add a b => a.eval x + b.eval x
  | .sub a b => a.eval x - b.eval x
  | .mul n a => n * a.eval x
  | .div a n => a.eval x / (n : ℕ)
  | .mod a n => a.eval x % (n : ℕ)
  | .min a b => Min.min (a.eval x) (b.eval x)
  | .max a b => Max.max (a.eval x) (b.eval x)
  | .choose t a b => if t.eval x then a.eval x else b.eval x

/-- Whether the test holds at the trip `x`. -/
def Test.eval (x : ℕ) : Test → Bool
  | .le a b => a.eval x ≤ b.eval x
  | .not t => !t.eval x
  | .and t u => t.eval x && u.eval x
  | .or t u => t.eval x || u.eval x

end

/-- Two expressions are equal as functions: at every trip, with no size given. -/
def Formula.Same (a b : Formula) : Prop := ∀ x, a.eval x = b.eval x

/-- The test holds at every trip. -/
def Test.Always (t : Test) : Prop := ∀ x, t.eval x = true

/-! ### The shape -/

/-- From `past` on, `f` is a straight line on each residue class modulo `period`: two steps of one period add the same.
The slope may differ from class to class. -/
structure Straight (f : ℕ → ℤ) (past period : ℕ) : Prop where
  pos : 0 < period
  step : ∀ x ≥ past, f (x + 2 * period) - f (x + period) = f (x + period) - f x

/-- From `past` on, `p` is the same all along each residue class modulo `period`. -/
structure Repeats {α : Type} (p : ℕ → α) (past period : ℕ) : Prop where
  pos : 0 < period
  step : ∀ x ≥ past, p (x + period) = p x

/-- A threshold and a period. -/
structure Shape where
  past : ℕ
  period : ℕ
  deriving DecidableEq, Repr

/-- A shape for two functions together, from one for each. -/
def Shape.join (s t : Shape) : Shape := ⟨max s.past t.past, s.period.lcm t.period⟩

/-- For a function `g` of this shape: from where on the sign of `g` is the same all along each class. A line that starts
at `v` and rises or falls by `s` a period is past zero after `|v| / |s| + 1` periods. The class that takes longest
decides. -/
def Shape.settle (s : Shape) (g : ℕ → ℤ) : Shape :=
  ⟨s.past + s.period * (Finset.range s.period).sup fun i =>
    (g (s.past + i)).natAbs / (g (s.past + i + s.period) - g (s.past + i)).natAbs + 1, s.period⟩

mutual

/-- A threshold and a period for the expression (`formula_straight`). They need not be the least. -/
def Formula.shape : Formula → Shape
  | .lit _ | .var => ⟨0, 1⟩
  | .add a b | .sub a b => a.shape.join b.shape
  | .mul _ a => a.shape
  | .div a n | .mod a n => ⟨a.shape.past, a.shape.period * n⟩
  | .min a b | .max a b => (a.shape.join b.shape).settle fun x => a.eval x - b.eval x
  | .choose t a b => t.shape.join (a.shape.join b.shape)

/-- A threshold and a period for the test (`test_repeats`). -/
def Test.shape : Test → Shape
  | .le a b => (a.shape.join b.shape).settle fun x => a.eval x - b.eval x
  | .not t => t.shape
  | .and t u | .or t u => t.shape.join u.shape

end

/-- So many first values decide whether two functions of these shapes are equal (`agree_everywhere`). -/
def Shape.enough (s t : Shape) : ℕ := (s.join t).past + 2 * (s.join t).period

/-! ### The normal form -/

/-- A normal form: a threshold, a period, and the first `past + 2 * period` values. These are the values ahead of the
threshold and two on each class, which fix its line. -/
structure Form where
  past : ℕ
  period : ℕ
  values : List ℤ
  deriving DecidableEq, Repr

/-- `F` is the normal form of `f`: the least period that works from some threshold on, the least threshold for that
period, and the values. The expression that `f` came from is not in it, and no size of a loop is. -/
structure FormOf (f : ℕ → ℤ) (F : Form) : Prop where
  straight : Straight f F.past F.period
  period_least : ∀ past period, Straight f past period → F.period ≤ period
  past_least : ∀ past, Straight f past F.period → F.past ≤ past
  values : F.values = (List.range (F.past + 2 * F.period)).map f

/-- The value a form gives at `x`: a stored one ahead of the threshold, and past it the line of the class of `x`. -/
def Form.at_ (F : Form) (x : ℕ) : ℤ :=
  if x < F.past then F.values.getD x 0
  else
    let first := F.past + (x - F.past) % F.period
    let v := F.values.getD first 0
    v + ((x - F.past) / F.period : ℕ) * (F.values.getD (first + F.period) 0 - v)

/-- Whether the expression is straight from `past` with this period, decided by its first values (`Straight.by_values`). -/
def Formula.isStraight (e : Formula) (past period : ℕ) : Bool :=
  0 < period ∧ ∀ x < Max.max past e.shape.past + 2 * e.shape.period, past ≤ x →
    e.eval (x + 2 * period) - e.eval (x + period) = e.eval (x + period) - e.eval x

/-- The first number below `n` with `p`, and `n` where there is none. -/
def firstBelow (n : ℕ) (p : ℕ → Bool) : ℕ := ((List.range n).find? p).getD n

/-- The normal form, computed (`form_computed`): try each smaller period, and then each smaller threshold. -/
def Formula.form (e : Formula) : Form :=
  let period := firstBelow e.shape.period fun period => e.isStraight e.shape.past period
  let past := firstBelow e.shape.past fun past => e.isStraight past period
  ⟨past, period, (List.range (past + 2 * period)).map e.eval⟩

/-! ### What bounds the period and the threshold -/

mutual

/-- The product of every number the expression divides by, in its tests as well. -/
def Formula.divisors : Formula → ℕ
  | .lit _ | .var => 1
  | .add a b | .sub a b | .min a b | .max a b => a.divisors * b.divisors
  | .mul _ a => a.divisors
  | .div a n | .mod a n => a.divisors * n
  | .choose t a b => t.divisors * (a.divisors * b.divisors)

def Test.divisors : Test → ℕ
  | .le a b => a.divisors * b.divisors
  | .not t => t.divisors
  | .and t u | .or t u => t.divisors * u.divisors

end

/-- Whether the expression compares: it holds a choice, a least or a greatest. -/
def Formula.compares : Formula → Bool
  | .lit _ | .var => false
  | .add a b | .sub a b => a.compares || b.compares
  | .mul _ a | .div a _ | .mod a _ => a.compares
  | .min _ _ | .max _ _ | .choose _ _ _ => true

/-! ## What is proved -/

namespace Statement

/-! ### An integer expression of one loop variable has one normal form

A `Formula` is an expression of one loop variable, and no size of the loop is given. -/

/-- An index that reads no loop but `a`, and divides by no zero, is an expression of that loop's variable. So all of this
holds of such an index. The converse fails: an index has no choice in it. -/
def index_is_formula : Prop :=
  ∀ (a : Name) (i : Index), (i.eval [(a, 0)]).isSome → ∃ e : Formula, ∀ x : ℕ, i.eval [(a, x)] = some (e.eval x)

/-- **The shape.** From a threshold on, every expression is a straight line on each residue class of a period. Both
numbers are computed from the expression. -/
def formula_straight : Prop := ∀ e : Formula, Straight e.eval e.shape.past e.shape.period

/-- From a threshold on, every test is the same all along each residue class of a period. -/
def test_repeats : Prop := ∀ t : Test, Repeats t.eval t.shape.past t.shape.period

/-- **A bounded number of values decides equality.** Two functions of this shape that agree at each `x` below the greater
threshold and two common periods agree everywhere. -/
def agree_everywhere : Prop :=
  ∀ (f g : ℕ → ℤ) (s t : Shape), Straight f s.past s.period → Straight g t.past t.period →
    (∀ x < s.enough t, f x = g x) → ∀ x, f x = g x

/-- So two expressions are equal exactly when their first values are. On a range `0..n` the first values are enough as
well, where the range is longer than that. -/
def formula_by_values : Prop :=
  ∀ a b : Formula, (a.Same b ↔ ∀ x < a.shape.enough b.shape, a.eval x = b.eval x) ∧
    ∀ n, (∀ x < n, a.eval x = b.eval x) ↔ ∀ x < min n (a.shape.enough b.shape), a.eval x = b.eval x

/-- A test needs the values below the threshold and one period. -/
def test_by_values : Prop :=
  ∀ (t : Test) (holds : Bool), ((∀ x, t.eval x = holds) ↔ ∀ x < t.shape.past + t.shape.period, t.eval x = holds) ∧
    ∀ n, (∀ x < n, t.eval x = holds) ↔ ∀ x < min n (t.shape.past + t.shape.period), t.eval x = holds

/-- **Every expression has exactly one normal form.** -/
def form_exists : Prop := ∀ e : Formula, ∃! F : Form, FormOf e.eval F

/-- **Two expressions are equal exactly when their normal forms are the same.** -/
def form_unique : Prop :=
  ∀ (a b : Formula) (F G : Form), FormOf a.eval F → FormOf b.eval G → (a.Same b ↔ F = G)

/-- `Formula.form` computes it. -/
def form_computed : Prop := ∀ e : Formula, FormOf e.eval e.form

/-- **What the two numbers of a form are.** A function is straight from `past` with `period` exactly when `past` is at or
beyond the threshold of its form and `period` is a multiple of the period of its form. So every period that works from
some threshold works from the least one. -/
def form_shapes : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F →
    ∀ past period, Straight f past period ↔ 0 < period ∧ F.past ≤ past ∧ F.period ∣ period

/-- A form gives the value of its function at every `x`. -/
def form_says : Prop := ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ x, F.at_ x = f x

/-- **On a range.** Two expressions are equal on `0..n` exactly when their forms give the same values below `n`. Where `n`
is at least the greater threshold and two common periods, that is when the forms are the same. The forms are those of the
expressions with no size, so they are the same for every `n`. On a shorter range two different forms can agree. -/
def form_on_range : Prop :=
  ∀ (a b : Formula) (F G : Form), FormOf a.eval F → FormOf b.eval G → ∀ n,
    ((∀ x < n, a.eval x = b.eval x) ↔ ∀ x < n, F.at_ x = G.at_ x) ∧
      (Shape.enough ⟨F.past, F.period⟩ ⟨G.past, G.period⟩ ≤ n → ((∀ x < n, a.eval x = b.eval x) ↔ F = G))

/-- What bounds the period and the threshold: the period divides the product of the divisors, the threshold is at most
the one computed from the expression, and it is zero where the expression compares nothing. -/
def form_bounds : Prop :=
  ∀ (e : Formula) (F : Form), FormOf e.eval F →
    F.period ∣ e.divisors ∧ F.past ≤ e.shape.past ∧ (e.compares = false → F.past = 0)

/-- The normal form of a number, of the variable, of a quotient and a remainder of the variable, and of a clamp. -/
def form_lit : Prop := ∀ c : ℤ, FormOf (Formula.lit c).eval ⟨0, 1, [c, c]⟩

def form_var : Prop := FormOf Formula.var.eval ⟨0, 1, [0, 1]⟩

def form_div : Prop :=
  ∀ d : ℕ+, FormOf (Formula.var.div d).eval ⟨0, d, (List.range (2 * d)).map fun x : ℕ => (x : ℤ) / (d : ℕ)⟩

def form_mod : Prop :=
  ∀ d : ℕ+, FormOf (Formula.var.mod d).eval ⟨0, d, (List.range (2 * d)).map fun x : ℕ => (x : ℤ) % (d : ℕ)⟩

/-- `max(x - c, 0)` stores a zero for each step ahead of its threshold: `c + 2` values. -/
def form_clamp : Prop :=
  ∀ c : ℕ, FormOf (((Formula.var.sub (.lit c)).max (.lit 0))).eval ⟨c, 1, List.replicate (c + 1) 0 ++ [1]⟩

end Statement

end NormalForm
