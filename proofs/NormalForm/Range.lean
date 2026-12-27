import NormalForm.Formula

/-!
# The normal form of an integer function on a fixed range

What the statements about a range `0..n` speak of. A `Form` is a threshold, a period and the first values, as in
`Formula`. There it is the form of a function at every `x`, and here of a function on `0..n` alone. `Statements` says what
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

end NormalForm
