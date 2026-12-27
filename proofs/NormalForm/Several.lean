import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Pi
import NormalForm.Range

/-!
# Integer expressions of several loop variables

What the statements about several loop variables speak of: the expressions, the functions that are a sum of one part for
each variable, their normal form, and the grid of points that decides an equality. The last part says what is proved, and
`Split` proves it. As with one variable, nothing in the kernels or in their normal form reads this file.

The variables are numbered, and a point `x : Fin n → ℕ` gives each its value. `Function.update x i t` is the point `x`
with `t` for the variable `i`, and `Pi.single i t` is the point with `t` for `i` and zero for every other.
-/

namespace NormalForm

variable {n : ℕ}

/-! ### The expressions -/

mutual

/-- An integer expression of `n` loop variables: a `Formula` with a numbered variable. -/
inductive MultiFormula (n : ℕ)
  | lit (c : ℤ)
  | var (i : Fin n)
  | add (a b : MultiFormula n)
  | sub (a b : MultiFormula n)
  | mul (c : ℤ) (a : MultiFormula n)
  | div (a : MultiFormula n) (d : ℕ+)
  | mod (a : MultiFormula n) (d : ℕ+)
  | min (a b : MultiFormula n)
  | max (a b : MultiFormula n)
  /-- `t ? a : b` -/
  | choose (t : MultiTest n) (a b : MultiFormula n)

/-- A test on `n` loop variables. -/
inductive MultiTest (n : ℕ)
  /-- `a <= b` -/
  | le (a b : MultiFormula n)
  | not (t : MultiTest n)
  | and (t u : MultiTest n)
  | or (t u : MultiTest n)

end

mutual

/-- The integer at the point `x`. -/
def MultiFormula.eval (x : Fin n → ℕ) : MultiFormula n → ℤ
  | .lit c => c
  | .var i => x i
  | .add a b => a.eval x + b.eval x
  | .sub a b => a.eval x - b.eval x
  | .mul c a => c * a.eval x
  | .div a d => a.eval x / (d : ℕ)
  | .mod a d => a.eval x % (d : ℕ)
  | .min a b => Min.min (a.eval x) (b.eval x)
  | .max a b => Max.max (a.eval x) (b.eval x)
  | .choose t a b => if t.eval x then a.eval x else b.eval x

/-- Whether the test holds at the point `x`. -/
def MultiTest.eval (x : Fin n → ℕ) : MultiTest n → Bool
  | .le a b => a.eval x ≤ b.eval x
  | .not t => !t.eval x
  | .and t u => t.eval x && u.eval x
  | .or t u => t.eval x || u.eval x

end

/-- Two expressions are equal at every point. -/
def MultiFormula.Same (a b : MultiFormula n) : Prop := ∀ x, a.eval x = b.eval x

mutual

/-- The expression as one of the variable `i` alone: every other variable is the number `x` gives it. -/
def MultiFormula.along (i : Fin n) (x : Fin n → ℕ) : MultiFormula n → Formula
  | .lit c => .lit c
  | .var j => if j = i then .var else .lit (x j)
  | .add a b => .add (a.along i x) (b.along i x)
  | .sub a b => .sub (a.along i x) (b.along i x)
  | .mul c a => .mul c (a.along i x)
  | .div a d => .div (a.along i x) d
  | .mod a d => .mod (a.along i x) d
  | .min a b => .min (a.along i x) (b.along i x)
  | .max a b => .max (a.along i x) (b.along i x)
  | .choose t a b => .choose (t.along i x) (a.along i x) (b.along i x)

def MultiTest.along (i : Fin n) (x : Fin n → ℕ) : MultiTest n → Test
  | .le a b => .le (a.along i x) (b.along i x)
  | .not t => .not (t.along i x)
  | .and t u => .and (t.along i x) (u.along i x)
  | .or t u => .or (t.along i x) (u.along i x)

end

/-! ### A sum of one part for each variable -/

/-- `f` is the number `c` plus, for each variable, a function of that variable alone that is zero at zero. -/
structure SplitsAs (f : (Fin n → ℕ) → ℤ) (c : ℤ) (p : Fin n → ℕ → ℤ) : Prop where
  zero : ∀ i, p i 0 = 0
  sum : ∀ x, f x = c + ∑ i, p i (x i)

/-- `f` splits: it is a sum of one part for each variable. -/
def Splits (f : (Fin n → ℕ) → ℤ) : Prop := ∃ c p, SplitsAs f c p

/-- What `f` adds to its value at the origin when the variable `i` alone goes to `t`. Where `f` splits this is its part
(`split_unique`). -/
def part (f : (Fin n → ℕ) → ℤ) (i : Fin n) (t : ℕ) : ℤ := f (Pi.single i t) - f 0

/-- A normal form of a function that splits: its number, and the form of each part. -/
structure SplitForm (n : ℕ) where
  constant : ℤ
  parts : Fin n → Form
  deriving DecidableEq

/-- `S` is the normal form of `f`. -/
def SplitFormOf (f : (Fin n → ℕ) → ℤ) (S : SplitForm n) : Prop :=
  ∃ p, SplitsAs f S.constant p ∧ ∀ i, FormOf (p i) (S.parts i)

/-- The part of the variable `i`, as an expression of one variable. -/
def MultiFormula.part (e : MultiFormula n) (i : Fin n) : Formula := (e.along i 0).sub (.lit (e.eval 0))

/-- The normal form of an expression that splits, computed (`split_form_computed`). -/
def MultiFormula.splitForm (e : MultiFormula n) : SplitForm n := ⟨e.eval 0, fun i => (e.part i).form⟩

/-! ### The grid -/

mutual

/-- The variables written in the expression, in its tests as well. -/
def MultiFormula.reads : MultiFormula n → Finset (Fin n)
  | .lit _ => ∅
  | .var i => {i}
  | .add a b | .sub a b | .min a b | .max a b => a.reads ∪ b.reads
  | .mul _ a | .div a _ | .mod a _ => a.reads
  | .choose t a b => t.reads ∪ (a.reads ∪ b.reads)

def MultiTest.reads : MultiTest n → Finset (Fin n)
  | .le a b => a.reads ∪ b.reads
  | .not t => t.reads
  | .and t u | .or t u => t.reads ∪ u.reads

end

mutual

/-- Whether some comparison mixes variables: its two sides together read two or more. A least and a greatest compare. -/
def MultiFormula.mixes : MultiFormula n → Bool
  | .lit _ | .var _ => false
  | .add a b | .sub a b => a.mixes || b.mixes
  | .mul _ a | .div a _ | .mod a _ => a.mixes
  | .min a b | .max a b => 1 < (a.reads ∪ b.reads).card || (a.mixes || b.mixes)
  | .choose t a b => t.mixes || (a.mixes || b.mixes)

def MultiTest.mixes : MultiTest n → Bool
  | .le a b => 1 < (a.reads ∪ b.reads).card || (a.mixes || b.mixes)
  | .not t => t.mixes
  | .and t u | .or t u => t.mixes || u.mixes

end

/-- `f` is straight in each variable, from one threshold with one period, whatever the values of the others. -/
def StraightIn (f : (Fin n → ℕ) → ℤ) (s : Fin n → Shape) : Prop :=
  ∀ i x, Straight (fun t => f (Function.update x i t)) (s i).past (s i).period

/-- A threshold and a period in the variable `i`: those of the expression with zero for every other variable. Where no
comparison mixes variables they serve whatever the others are (`multi_straight`). -/
def MultiFormula.shape (e : MultiFormula n) (i : Fin n) : Shape := (e.along i 0).shape

/-- So many first values of the variable `i` decide whether two expressions are equal (`same_by_axes`, `same_by_grid`). -/
def MultiFormula.enough (a b : MultiFormula n) (i : Fin n) : ℕ := (a.shape i).enough (b.shape i)

/-- So many first values of the variable `i` decide whether an expression splits (`splits_by_grid`). -/
def MultiFormula.grid (e : MultiFormula n) (i : Fin n) : ℕ := (e.shape i).past + 2 * (e.shape i).period

/-- A claim about every point of a box is decided by trying them all. -/
instance decidableBox : {n : ℕ} → (r : Fin n → ℕ) → (P : (Fin n → ℕ) → Prop) → [DecidablePred P] →
    Decidable (∀ x, (∀ i, x i < r i) → P x)
  | 0, _, P, _ => decidable_of_iff (P 0) ⟨fun h x _ => Subsingleton.elim 0 x ▸ h, fun h => h 0 fun i => i.elim0⟩
  | _ + 1, r, P, _ =>
    have := fun t => decidableBox (fun i => r i.succ) fun y => P (Fin.cons t y)
    decidable_of_iff (∀ t < r 0, ∀ y, (∀ i, y i < r i.succ) → P (Fin.cons t y))
      ⟨fun h x hx => Fin.cons_self_tail x ▸ h (x 0) (hx 0) (Fin.tail x) fun i => hx i.succ,
        fun h _ ht _ hy => h _ (Fin.cases ht hy)⟩

/-! ### On a box -/

/-- On the box of the ranges `0..r i`, `f` is the number `c` plus a part for each variable that is zero at zero. -/
structure SplitsOnAs (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) (c : ℤ) (p : Fin n → ℕ → ℤ) : Prop where
  zero : ∀ i, p i 0 = 0
  sum : ∀ x, (∀ i, x i < r i) → f x = c + ∑ i, p i (x i)

/-- `f` splits on the box. -/
def SplitsOn (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) : Prop := ∃ c p, SplitsOnAs f r c p

/-- `S` is the normal form of `f` on the box: the number, and the form of each part on its range. -/
def SplitFormOn (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) (S : SplitForm n) : Prop :=
  ∃ p, SplitsOnAs f r S.constant p ∧ ∀ i, FormOn (p i) (r i) (S.parts i)

/-- The normal form on the box of a function that splits there, computed (`box_form_computed`). -/
def splitFormOn (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) : SplitForm n := ⟨f 0, fun i => formOn (part f i) (r i)⟩

/-! ## What is proved -/

namespace Statement

/-! ### An integer expression of several loop variables that is a sum of one part for each has one normal form

A statement about any function `f` of a point holds of every `MultiFormula`, with a mixed comparison or without. -/

/-- With every variable but one a number, an expression is one of one variable. So all of the above holds of it. -/
def along_eval : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n) (i : Fin n) (x : Fin n → ℕ) (t : ℕ),
    (e.along i x).eval t = e.eval (Function.update x i t)

/-- **The parts are fixed.** The number is the value at the origin, and the part of a variable is read off its axis. -/
def split_unique : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (c : ℤ) (p : Fin n → ℕ → ℤ), SplitsAs f c p → c = f 0 ∧ p = part f

/-- The part of a variable is an expression of one variable, so it has a form. -/
def part_eval : Prop := ∀ (n : ℕ) (e : MultiFormula n) (i : Fin n), (e.part i).eval = part e.eval i

/-- So a function splits exactly when it is the sum of what it adds along each axis. -/
def splits_iff : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ), Splits f ↔ ∀ x, f x = f 0 + ∑ i, part f i (x i)

/-- **An expression that splits has exactly one normal form,** and one that does not split has none. -/
def split_form_exists : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n), (Splits e.eval → ∃! S, SplitFormOf e.eval S) ∧
    (¬ Splits e.eval → ∀ S, ¬ SplitFormOf e.eval S)

/-- `MultiFormula.splitForm` computes it. -/
def split_form_computed : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n), Splits e.eval → SplitFormOf e.eval e.splitForm

/-- **Two functions that split are equal exactly when their normal forms are the same.** -/
def split_form_unique : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ) (S T : SplitForm n), SplitFormOf f S → SplitFormOf g T →
    ((∀ x, f x = g x) ↔ S = T)

/-- **Two functions that split are equal exactly when they agree on the axes,** the points with one variable at most that
is not zero. -/
def split_by_axes : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ), Splits f → Splits g →
    ((∀ x, f x = g x) ↔ f 0 = g 0 ∧ ∀ i t, f (Pi.single i t) = g (Pi.single i t))

/-- For two expressions a bounded number of values on each axis is enough: the sum of the bounds, not their product. -/
def same_by_axes : Prop :=
  ∀ (n : ℕ) (a b : MultiFormula n), Splits a.eval → Splits b.eval →
    (a.Same b ↔ a.eval 0 = b.eval 0 ∧ ∀ i, ∀ t < a.enough b i, a.eval (Pi.single i t) = b.eval (Pi.single i t))

/-! ### Equality on a grid, where no comparison mixes variables -/

/-- **The shape in each variable.** Where no comparison mixes variables, an expression is straight in each variable from
one threshold with one period, whatever the values of the others. Both numbers are computed from the expression. -/
def multi_straight : Prop := ∀ (n : ℕ) (e : MultiFormula n), e.mixes = false → StraightIn e.eval e.shape

/-- **A grid of values fixes a function of this shape.** -/
def grid_fixes : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ) (s t : Fin n → Shape), StraightIn f s → StraightIn g t →
    (∀ x, (∀ i, x i < (s i).enough (t i)) → f x = g x) → ∀ x, f x = g x

/-- **So two expressions are equal exactly when they agree on a grid.** On a box of ranges the points of the grid inside
the box are enough. -/
def same_by_grid : Prop :=
  ∀ (n : ℕ) (a b : MultiFormula n), a.mixes = false → b.mixes = false →
    (a.Same b ↔ ∀ x, (∀ i, x i < a.enough b i) → a.eval x = b.eval x) ∧
      ∀ r : Fin n → ℕ, (∀ x, (∀ i, x i < r i) → a.eval x = b.eval x) ↔
        ∀ x, (∀ i, x i < min (r i) (a.enough b i)) → a.eval x = b.eval x

/-- **An expression splits exactly when it splits on its grid,** which is a box, so `box_splits_iff` decides it. -/
def splits_by_grid : Prop :=
  ∀ (n : ℕ) (e : MultiFormula n), e.mixes = false → (Splits e.eval ↔ SplitsOn e.eval e.grid)

/-- **The limit.** `min(i, j)` mixes two variables. In neither variable does one threshold and one period serve every
value of the other, and it does not split. -/
def min_mixes : Prop :=
  let e : MultiFormula 2 := .min (.var 0) (.var 1)
  e.mixes = true ∧ (∀ i past period, ¬ ∀ x, Straight (fun t => e.eval (Function.update x i t)) past period) ∧
    ¬ Splits e.eval

/-! ### On a box of ranges

The variable `i` has the range `0..r i`. -/

/-- The parts are fixed on the box, where it has a point. -/
def box_split_unique : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) (c : ℤ) (p : Fin n → ℕ → ℤ), (∀ i, 0 < r i) →
    SplitsOnAs f r c p → c = f 0 ∧ ∀ i, ∀ t < r i, p i t = part f i t

/-- Whether a function splits on a box is a question about its values there. -/
def box_splits_iff : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ),
    SplitsOn f r ↔ ∀ x, (∀ i, x i < r i) → f x = f 0 + ∑ i, part f i (x i)

/-- **A function that splits on a box with a point has exactly one normal form there,** and one that does not split there
has none. -/
def box_form_exists : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ), (∀ i, 0 < r i) →
    (SplitsOn f r → ∃! S, SplitFormOn f r S) ∧ (¬ SplitsOn f r → ∀ S, ¬ SplitFormOn f r S)

/-- `splitFormOn` computes it. -/
def box_form_computed : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ), (∀ i, 0 < r i) → SplitsOn f r →
    SplitFormOn f r (splitFormOn f r)

/-- **Two functions that split on a box agree on it exactly when their normal forms there are the same.** -/
def box_form_unique : Prop :=
  ∀ (n : ℕ) (f g : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) (S T : SplitForm n), SplitFormOn f r S → SplitFormOn g r T →
    ((∀ x, (∀ i, x i < r i) → f x = g x) ↔ S = T)

/-- **It settles at the form with no size,** once each range has twice as many places as the form of its part stores
values. -/
def box_form_settles : Prop :=
  ∀ (n : ℕ) (f : (Fin n → ℕ) → ℤ) (S : SplitForm n), SplitFormOf f S →
    ∀ r : Fin n → ℕ, (∀ i, 2 * (S.parts i).values.length ≤ r i) → SplitFormOn f r S

end Statement

end NormalForm
