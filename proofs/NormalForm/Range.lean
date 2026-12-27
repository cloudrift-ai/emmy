import NormalForm.Formula

/-!
# The normal form of an integer function on a fixed range

What the statements about a range `0..n` speak of. A `Form` is a threshold, a period and the first values, as in
`Formula`. There it is the form of a function at every `x`, and here of a function on `0..n` alone. The last part says what
is proved, and `OnRange` proves it.
-/

namespace NormalForm

/-- `F` fits `f` on `0..n`: it stores values of `f` at places of the range alone, and gives the value of `f` at every
place of the range. A form that stores a value past the range is not fixed by `f` on the range, so it does not fit. -/
structure Form.Fits (F : Form) (f : ℕ → ℤ) (n : ℕ) : Prop where
  pos : 0 < F.period
  inside : F.past + 2 * F.period ≤ n
  values : F.values = (List.range (F.past + 2 * F.period)).map f
  gives : ∀ x < n, F.at_ x = f x

/-- `F` is the shortest form that fits `f` on `0..n`: the one with the fewest stored values, and of those the one with
the least period. -/
structure Form.Shortest (F : Form) (f : ℕ → ℤ) (n : ℕ) : Prop where
  fits : F.Fits f n
  fewest : ∀ G : Form, G.Fits f n → F.values.length ≤ G.values.length
  period_least : ∀ G : Form, G.Fits f n → G.values.length = F.values.length → F.period ≤ G.period

/-- The form of a constant. -/
def Form.constant (c : ℤ) : Form := ⟨0, 1, [c, c]⟩

/-- `F` is the normal form of `f` on `0..n`: the shortest form that fits. A form stores two values or more, so none fits a
range of one place, and there it is the constant. A range of no place has no form. -/
def FormOn (f : ℕ → ℤ) (n : ℕ) (F : Form) : Prop := (n = 1 ∧ F = .constant (f 0)) ∨ F.Shortest f n

instance (F : Form) (f : ℕ → ℤ) (n : ℕ) : Decidable (F.Fits f n) :=
  decidable_of_iff (0 < F.period ∧ F.past + 2 * F.period ≤ n ∧
      F.values = (List.range (F.past + 2 * F.period)).map f ∧ ∀ x < n, F.at_ x = f x)
    ⟨fun ⟨pos, inside, values, gives⟩ => ⟨pos, inside, values, gives⟩, fun h => ⟨h.pos, h.inside, h.values, h.gives⟩⟩

/-- The form with the first `count` values of `f` and this period. -/
def Form.storing (f : ℕ → ℤ) (count period : ℕ) : Form := ⟨count - 2 * period, period, (List.range count).map f⟩

/-- The normal form on `0..n`, computed (`range_computed`): try each number of stored values, and then each period. -/
def formOn (f : ℕ → ℤ) (n : ℕ) : Form :=
  if n ≤ 1 then .constant (f 0) else
    let fits count period : Bool := 2 * period ≤ count ∧ (Form.storing f count period).Fits f n
    let count := firstBelow n fun count => (List.range count).any (fits count)
    .storing f count (firstBelow count (fits count))

/-- A test as an integer function: 1 where it holds, and 0 where it does not. -/
def asInteger (p : ℕ → Bool) (x : ℕ) : ℤ := if p x then 1 else 0

/-! ## What is proved -/

namespace Statement

/-! ### An integer function on a fixed range has one normal form

The range is `0..n`. A statement about any function `f` holds of every `Formula`. The form with no size is the one of
`FormOf`. -/

/-- **Every function has exactly one normal form on every range** of one place or more, and none on the empty range. -/
def range_exists : Prop := ∀ f : ℕ → ℤ, (∀ F, ¬ FormOn f 0 F) ∧ ∀ n > 0, ∃! F, FormOn f n F

/-- `formOn` computes it. -/
def range_computed : Prop := ∀ (f : ℕ → ℤ), ∀ n > 0, FormOn f n (formOn f n)

/-- **Two functions are equal on a range exactly when their normal forms on it are the same.** So the form on a range is
fixed by the values there. -/
def range_unique : Prop :=
  ∀ (f g : ℕ → ℤ) (n : ℕ) (F G : Form), FormOn f n F → FormOn g n G → ((∀ x < n, f x = g x) ↔ F = G)

/-- The form on a range gives the value of its function at every place of the range. -/
def range_says : Prop := ∀ (f : ℕ → ℤ) (n : ℕ) (F : Form), FormOn f n F → ∀ x < n, F.at_ x = f x

/-- The form with no size fits as soon as the range holds its stored values. The form on a range never stores more than it
does, on any range. -/
def range_shorter : Prop :=
  ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ n, (F.values.length ≤ n → F.Fits f n) ∧
    ∀ G, FormOn f n G → G.values.length ≤ F.values.length

/-- **It settles at the form with no size,** on every range of twice as many places as that form stores values. -/
def range_settles : Prop := ∀ (f : ℕ → ℤ) (F : Form), FormOf f F → ∀ n ≥ 2 * F.values.length, FormOn f n F

/-- `min(x, c)` has the form of `x` exactly on the ranges of two places or more where it never bites. -/
def range_clamp : Prop :=
  ∀ c n : ℕ, FormOn (Formula.var.min (.lit c)).eval n ⟨0, 1, [0, 1]⟩ ↔ 2 ≤ n ∧ n ≤ c + 1

/-- A choice whose test holds all over the range has the form of its first arm there. -/
def range_choice : Prop :=
  ∀ (t : Test) (a b : Formula) (n : ℕ), (∀ x < n, t.eval x = true) →
    ∀ F, FormOn (Formula.choose t a b).eval n F ↔ FormOn a.eval n F

/-- The form on a longer range stores as many values or more. -/
def range_grows : Prop :=
  ∀ (f : ℕ → ℤ) (n m : ℕ) (F G : Form), FormOn f n F → FormOn f m G → n ≤ m → F.values.length ≤ G.values.length

/-- With one more place the form stays exactly when it gives the value there. -/
def range_next : Prop := ∀ (f : ℕ → ℤ) (n : ℕ) (F : Form), FormOn f n F → (FormOn f (n + 1) F ↔ F.at_ n = f n)

/-- A test is a function to 0 and 1, so all of this holds of it. Two tests are equal on a range exactly when their forms
there are the same, and a test holds all over the range exactly when its form there is the constant 1. -/
def range_test : Prop :=
  ∀ (p : ℕ → Bool) (n : ℕ) (F : Form), FormOn (asInteger p) n F → ((∀ x < n, p x = true) ↔ F = .constant 1) ∧
    ∀ (q : ℕ → Bool) (G : Form), FormOn (asInteger q) n G → ((∀ x < n, p x = q x) ↔ F = G)

end Statement

end NormalForm
