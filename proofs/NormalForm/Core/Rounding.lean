import Mathlib.Algebra.Order.Field.Power
import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Algebra.Order.Round
import Mathlib.Data.Int.Log
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import NormalForm.Opset

/-!
# How far a computed value is from the exact one

The expressions of the proofs, with the rounding at a type as an operation of its own. Every other operation is exact, so two
ways to compute one value differ only in where they round. An expression has a size, which is its value with every minus made
a plus, and a growth, which counts its roundings. One rule bounds the error: `(growth - 1) * size`.
-/
namespace NormalForm.Core.Rounding

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- **A rounding at a type.** `unit` is half a unit in the last place of 1, `small` the smallest normal number, and `top` the
largest number. A type that flushes to zero has a larger `small`. -/
structure Precision (K : Type) [Field K] [LinearOrder K] where
  apply : K → K
  (unit small top : K)
  unit_nonneg : 0 ≤ unit
  small_nonneg : 0 ≤ small
  near x : |x| ≤ top → |apply x - x| ≤ unit * (|x| + small)

/-- How a function is computed: what comes out, its relative error, and how fast the exact function changes near the operand.
Nothing is known of the three here. `Fits` asks that they are right. -/
structure Computed (K : Type) where
  apply : K → K
  (error slope : K)

/-- An expression with its roundings. -/
inductive Rounded (K : Type) [Field K] [LinearOrder K] (α : Type)
  | lit (q : ℚ)
  | leaf (a : α)
  | add (x y : Rounded K α)
  | sub (x y : Rounded K α)
  | neg (x : Rounded K α)
  | mul (x y : Rounded K α)
  | max (x y : Rounded K α)
  | div (x y : Rounded K α)
  | call (f : Function) (c : Computed K) (x : Rounded K α)
  | round (t : Precision K) (x : Rounded K α)

namespace Rounded
variable {α : Type} (F : Function → K → K) (v : α → K)

/-- The value with no rounding, from the exact functions and the values of the leaves. -/
def exact : Rounded K α → K
  | lit q => q
  | leaf a => v a
  | add x y => x.exact + y.exact
  | sub x y => x.exact - y.exact
  | neg x => -x.exact
  | mul x y => x.exact * y.exact
  | max x y => Max.max x.exact y.exact
  | div x y => x.exact / y.exact
  | call f _ x => F f x.exact
  | round _ x => x.exact

/-- The value as it is computed. -/
def computed : Rounded K α → K
  | lit q => q
  | leaf a => v a
  | add x y => x.computed + y.computed
  | sub x y => x.computed - y.computed
  | neg x => -x.computed
  | mul x y => x.computed * y.computed
  | max x y => Max.max x.computed y.computed
  | div x y => x.computed / y.computed
  | call _ c x => c.apply x.computed
  | round t x => t.apply x.computed

/-- **The size:** the value with every minus made a plus. A quotient is over the square of its exact divisor, so its size is large
where the divisor is what a sum left over. -/
def size : Rounded K α → K
  | lit q => |(q : K)|
  | leaf a => |v a|
  | add x y | sub x y => x.size + y.size
  | neg x => x.size
  | mul x y => x.size * y.size
  | max x y => Max.max x.size y.size
  | div x y => x.size * y.size / (y.exact F v) ^ 2
  | call f c x => |F f (x.exact F v)| + c.slope * x.size
  | round t x => x.size + t.small

/-- **The growth:** a factor `1 + unit` for each rounding on the way. It reads no input. -/
def growth : Rounded K α → K
  | lit _ | leaf _ => 1
  | add x y | sub x y | max x y => Max.max x.growth y.growth
  | neg x => x.growth
  | mul x y => x.growth * y.growth
  | div x y => x.growth * y.growth ^ 2
  | call _ c x => x.growth * (1 + c.error)
  | round t x => x.growth * (1 + t.unit)

/-- **What is asked of the inputs.** No value passes the top of its type. A divisor is not nought, and is off by at most half of
itself. A function has the error and the slope stated for it, wherever its computed operand may be. -/
def Fits : Rounded K α → Prop
  | lit _ | leaf _ => True
  | add x y | sub x y | mul x y | max x y => x.Fits ∧ y.Fits
  | neg x => x.Fits
  | div x y => x.Fits ∧ y.Fits ∧ y.exact F v ≠ 0 ∧ 2 * ((y.growth - 1) * y.size F v) ≤ |y.exact F v|
  | call f c x => x.Fits ∧ 0 ≤ c.error ∧ 0 ≤ c.slope ∧ ∀ y, |y - x.exact F v| ≤ (x.growth - 1) * x.size F v →
      |F f y - F f (x.exact F v)| ≤ c.slope * |y - x.exact F v| ∧ |c.apply y - F f y| ≤ c.error * |F f y|
  | round t x => x.Fits ∧ x.growth * x.size F v ≤ t.top

end Rounded

/-! ### One step of the rule for each operation -/

/-- `y` is computed for `x`, with growth `g` and size `m`. -/
structure Close (y x g m : K) : Prop where
  growth : 1 ≤ g
  size : |x| ≤ m
  near : |y - x| ≤ (g - 1) * m

namespace Close
variable {y x g m y' x' g' m' : K}

theorem nonneg (h : Close y x g m) : 0 ≤ m := (abs_nonneg _).trans h.size
theorem computed_le (h : Close y x g m) : |y| ≤ g * m := by
  linarith [abs_sub_abs_le_abs_sub y x, h.near, h.size]
theorem same (x : K) : Close x x 1 |x| := ⟨le_rfl, le_rfl, by simp⟩
omit [IsStrictOrderedRing K] in
theorem neg (h : Close y x g m) : Close (-y) (-x) g m :=
  ⟨h.growth, by simpa using h.size, by rw [neg_sub_neg, abs_sub_comm]; exact h.near⟩
/-- A larger growth is a bound too. -/
theorem more (h : Close y x g m) (k : g ≤ g') : Close y x g' m :=
  ⟨h.growth.trans k, h.size, h.near.trans (by have := h.nonneg; gcongr)⟩

theorem add (h : Close y x g m) (k : Close y' x' g' m') : Close (y + y') (x + x') (max g g') (m + m') := by
  have h := h.more (le_max_left g g'); have k := k.more (le_max_right g g')
  refine ⟨h.growth, (abs_add_le _ _).trans (add_le_add h.size k.size), ?_⟩
  rw [add_sub_add_comm, mul_add]; exact (abs_add_le _ _).trans (add_le_add h.near k.near)

theorem sub (h : Close y x g m) (k : Close y' x' g' m') : Close (y - y') (x - x') (max g g') (m + m') := by
  simpa only [sub_eq_add_neg] using h.add k.neg

theorem max (h : Close y x g m) (k : Close y' x' g' m') : Close (max y y') (max x x') (max g g') (max m m') := by
  have h := h.more (le_max_left g g'); have k := k.more (le_max_right g g')
  have pos := sub_nonneg.2 h.growth
  refine ⟨h.growth, abs_max_le_max_abs_abs.trans (max_le_max h.size k.size), (abs_max_sub_max_le_max _ _ _ _).trans ?_⟩
  exact max_le (h.near.trans (by gcongr; exact le_max_left ..)) (k.near.trans (by gcongr; exact le_max_right ..))

theorem mul (h : Close y x g m) (k : Close y' x' g' m') : Close (y * y') (x * x') (g * g') (m * m') := by
  have := h.nonneg; have := k.nonneg; have := sub_nonneg.2 h.growth
  refine ⟨one_le_mul_of_one_le_of_one_le h.growth k.growth, by rw [abs_mul]; gcongr; exacts [h.size, k.size], ?_⟩
  calc |y * y' - x * x'| = |(y - x) * y' + x * (y' - x')| := by ring_nf
    _ ≤ |y - x| * |y'| + |x| * |y' - x'| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
    _ ≤ (g - 1) * m * (g' * m') + m * ((g' - 1) * m') := by
        gcongr; exacts [h.near, k.computed_le, h.size, k.near]
    _ = _ := by ring

/-- A quotient. The divisor is off by at most half of itself. -/
theorem div (h : Close y x g m) (k : Close y' x' g' m') (ne : x' ≠ 0) (half : 2 * ((g' - 1) * m') ≤ |x'|) :
    Close (y / y') (x / x') (g * g' ^ 2) (m * m' / x' ^ 2) := by
  have := h.nonneg; have := k.nonneg; have gp := sub_nonneg.2 h.growth; have kp := sub_nonneg.2 k.growth
  have px : 0 < |x'| := abs_pos.2 ne
  have far : |x'| - (g' - 1) * m' ≤ |y'| := by linarith [abs_sub_abs_le_abs_sub x' y', k.near, abs_sub_comm x' y']
  have py : 0 < |y'| := by linarith
  refine ⟨one_le_mul_of_one_le_of_one_le h.growth (one_le_pow₀ k.growth), ?_, ?_⟩
  · rw [abs_div, div_le_div_iff₀ px (by positivity), ← sq_abs x', pow_two, ← mul_assoc]
    gcongr; exacts [h.size, k.size]
  have top : |y * x' - y' * x| ≤ (g - 1) * m * |x'| + m * ((g' - 1) * m') := by
    calc |y * x' - y' * x| = |(y - x) * x' - x * (y' - x')| := by ring_nf
      _ ≤ |y - x| * |x'| + |x| * |y' - x'| := by rw [← abs_mul, ← abs_mul]; exact abs_sub _ _
      _ ≤ _ := by gcongr; exacts [h.near, h.size, k.near]
  rw [div_sub_div _ _ (abs_pos.1 py) ne, abs_div, abs_mul, div_le_iff₀ (by positivity), ← sq_abs x']
  refine top.trans (le_of_mul_le_mul_right ?_ px)
  have : (g * g' ^ 2 - 1) * (m * m' / |x'| ^ 2) * (|y'| * |x'|) * |x'| = (g * g' ^ 2 - 1) * (m * m') * |y'| := by field_simp
  rw [this]
  have wide := k.size
  generalize |x'| = X at *; generalize |y'| = Y at *
  have grown : (g - 1) * X + 2 * ((g' - 1) * m') * g ≤ (g * g' ^ 2 - 1) * m' := by
    have : 0 ≤ (g - 1) * (m' - X) := mul_nonneg gp (by linarith)
    have : 0 ≤ g * (g' - 1) ^ 2 * m' := by have := h.growth; positivity
    linarith
  have : 0 ≤ (g' - 1) * m' := by positivity
  calc ((g - 1) * m * X + m * ((g' - 1) * m')) * X
      ≤ m * (((g - 1) * X + 2 * ((g' - 1) * m') * g) * (X - (g' - 1) * m')) := by
        have : 0 ≤ m * (g * ((g' - 1) * m') * (X - 2 * ((g' - 1) * m'))) := by have := h.growth; have := sub_nonneg.2 half; positivity
        linarith
    _ ≤ m * ((g * g' ^ 2 - 1) * m' * Y) := by
        have : 0 ≤ (g * g' ^ 2 - 1) * m' := grown.trans' (by have := h.growth; positivity)
        gcongr; linarith
    _ = _ := by ring

/-- A function with a relative error and a slope. -/
theorem call {f c : K → K} {e l : K} (h : Close y x g m) (pe : 0 ≤ e) (pl : 0 ≤ l) (slope : |f y - f x| ≤ l * |y - x|)
    (error : |c y - f y| ≤ e * |f y|) : Close (c y) (f x) (g * (1 + e)) (|f x| + l * m) := by
  have := h.nonneg; have := h.growth
  have moved : |f y - f x| ≤ l * ((g - 1) * m) := slope.trans (by gcongr; exact h.near)
  refine ⟨one_le_mul_of_one_le_of_one_le h.growth (by linarith), by linarith [mul_nonneg pl h.nonneg], ?_⟩
  have large : |f y| ≤ |f x| + l * ((g - 1) * m) := by linarith [abs_sub_abs_le_abs_sub (f y) (f x)]
  have total : |c y - f x| ≤ e * (|f x| + l * ((g - 1) * m)) + l * ((g - 1) * m) :=
    (abs_sub_le _ (f y) _).trans (add_le_add (error.trans (by gcongr)) moved)
  have : 0 ≤ (g - 1) * (1 + e) * |f x| := by have := abs_nonneg (f x); have := sub_nonneg.2 h.growth; positivity
  have : 0 ≤ e * (l * m) := by positivity
  nlinarith

theorem round (t : Precision K) (h : Close y x g m) (top : g * m ≤ t.top) :
    Close (t.apply y) x (g * (1 + t.unit)) (m + t.small) := by
  have := h.nonneg; have := h.growth; have pu := t.unit_nonneg; have ps := t.small_nonneg
  refine ⟨one_le_mul_of_one_le_of_one_le h.growth (by linarith), by linarith [h.size], ?_⟩
  have step : |t.apply y - y| ≤ t.unit * (g * m + t.small) :=
    (t.near y (h.computed_le.trans top)).trans (by gcongr; exact h.computed_le)
  have : 0 ≤ (g - 1) * (1 + t.unit) * t.small := by have := sub_nonneg.2 h.growth; positivity
  linarith [abs_sub_le (t.apply y) y x, h.near]

end Close

/-! ### The rule -/

namespace Rounded
variable {α : Type} (F : Function → K → K) (v : α → K)

theorem close (e : Rounded K α) (h : e.Fits F v) : Close (e.computed v) (e.exact F v) e.growth (e.size F v) := by
  induction e with
  | lit | leaf => exact .same _
  | add _ _ hx hy => exact (hx h.1).add (hy h.2)
  | sub _ _ hx hy => exact (hx h.1).sub (hy h.2)
  | neg _ hx => exact (hx h).neg
  | mul _ _ hx hy => exact (hx h.1).mul (hy h.2)
  | max _ _ hx hy => exact (hx h.1).max (hy h.2)
  | div _ _ hx hy => exact (hx h.1).div (hy h.2.1) h.2.2.1 h.2.2.2
  | call f c x hx =>
    have near := h.2.2.2 _ (hx h.1).near
    exact (hx h.1).call h.2.1 h.2.2.1 near.1 near.2
  | round t _ hx => exact (hx h.1).round t h.2

/-- **The bound on the error of an expression.** -/
def error (e : Rounded K α) : K := (e.growth - 1) * e.size F v

/-- **The rule.** The computed value is within the bound of the exact one. -/
theorem computed_near (e : Rounded K α) (h : e.Fits F v) : |e.computed v - e.exact F v| ≤ e.error F v := (e.close F v h).near

/-- **What a rewriting costs:** two ways to compute one value differ by at most the two bounds added. -/
theorem rewriting (s t : Rounded K α) (hs : s.Fits F v) (ht : t.Fits F v) (same : s.exact F v = t.exact F v) :
    |s.computed v - t.computed v| ≤ s.error F v + t.error F v := by
  have h := s.computed_near F v hs; have k := t.computed_near F v ht
  rw [← same, abs_sub_comm] at k; exact (abs_sub_le _ (s.exact F v) _).trans (add_le_add h k)

/-- **The bound relative to the result,** where the size is at most `k` times the result. That is an assumption on the inputs: it
fails where a sum cancels. -/
theorem relative (e : Rounded K α) (h : e.Fits F v) {k : K} (cancel : e.size F v ≤ k * |e.exact F v|) :
    |e.computed v - e.exact F v| ≤ (e.growth - 1) * k * |e.exact F v| := by
  have := sub_nonneg.2 (e.close F v h).growth
  rw [mul_assoc]; exact (e.computed_near F v h).trans (by unfold error; gcongr)

end Rounded

/-! ### The types of a card -/

/-- To the nearest number with `bits` binary digits, whose exponent is not below `low`. -/
def nearest (bits : ℕ) (low : ℤ) (x : ℚ) : ℚ :=
  let step : ℚ := 2 ^ (max (Int.log 2 |x|) low - bits + 1)
  round (x / step) * step

/-- **The assumption on a rounding holds** for the numbers with `bits` digits, the small ones with fewer digits among them. -/
def binary (bits : ℕ) (low : ℤ) (top : ℚ) : Precision ℚ where
  apply := nearest bits low
  unit := 2 ^ (-bits : ℤ)
  small := 2 ^ low
  top := top
  unit_nonneg := by positivity
  small_nonneg := by positivity
  near x _ := by
    obtain rfl | ne := eq_or_ne x 0
    · have : (0 : ℚ) ≤ 2 ^ low := by positivity
      simpa [nearest] using this
    set e := max (Int.log 2 |x|) low
    have step : (0 : ℚ) < 2 ^ (e - bits + 1) := by positivity
    have half : |nearest bits low x - x| ≤ 1 / 2 * 2 ^ (e - bits + 1) := by
      have : nearest bits low x - x = -(x / 2 ^ (e - bits + 1) - _root_.round (x / 2 ^ (e - bits + 1))) * 2 ^ (e - bits + 1) := by
        rw [neg_sub, sub_mul, div_mul_cancel₀ _ step.ne']; rfl
      rw [this, abs_mul, abs_neg, abs_of_pos step]; gcongr; exact abs_sub_round _
    have large : (2 : ℚ) ^ e ≤ |x| + 2 ^ low := by
      have := Int.zpow_log_le_self (b := 2) (by norm_num) (abs_pos.2 ne)
      obtain h | h : e = _ ∨ e = _ := max_choice _ _ <;> rw [h]
      · exact this.trans (le_add_of_nonneg_right (by positivity))
      · exact le_add_of_nonneg_left (abs_nonneg x)
    calc _ ≤ _ := half
      _ = 2 ^ (-bits : ℤ) * 2 ^ e := by rw [← zpow_add₀ two_ne_zero, zpow_add_one₀ two_ne_zero, neg_add_eq_sub]; ring
      _ ≤ _ := by gcongr

def f32 : Precision ℚ := binary 24 (-126) ((2 - 2 ^ (-23 : ℤ)) * 2 ^ 127)
def f16 : Precision ℚ := binary 11 (-14) 65504
def bf16 : Precision ℚ := binary 8 (-126) ((2 - 2 ^ (-7 : ℤ)) * 2 ^ 127)

end NormalForm.Core.Rounding
