import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import NormalForm.Core.RoundingSoftmax
import NormalForm.Core.RoundingTypes

/-!
# The strict theory on numbers

That its assumptions can hold: the real functions agree with the laws, and a type of a card rounds to the nearest number. Then a
bound for each rewriting of the pass that has one of its own, and a choice that is exact at one input and not at another.
-/
namespace NormalForm.Core.Rounding.StrictExamples

/-! ### The assumptions hold -/

/-- The real functions. One with no law is nought here. -/
noncomputable def real : Function → ℝ → ℝ
  | .exp => Real.exp
  | .cos => Real.cos
  | .sin => Real.sin
  | .silu => fun x => x / (1 + Real.exp (-x))
  | .rsqrt => fun x => (√x)⁻¹
  | .other _ => 0

example : Agrees real := by
  intro f p q h
  cases f <;> simp only [Function.value, Option.ite_none_right_eq_some, Option.some.injEq, reduceCtorEq] at h
  case rsqrt =>
    obtain ⟨⟨-, sq⟩, rfl⟩ := h
    have pos : (0 : ℝ) ≤ Rat.sqrt p := by exact_mod_cast Rat.sqrt_nonneg p
    have : (p : ℝ) = Rat.sqrt p * Rat.sqrt p := by exact_mod_cast sq.symm
    simp only [real, this, Real.sqrt_mul_self pos]; push_cast; rfl
  all_goals obtain ⟨rfl, rfl⟩ := h; simp [real]

/-- A type that holds the whole numbers rounds as the theory asks, with a tie away from nought. -/
def wholes : Precision ℚ where
  apply x := if 0 ≤ x then round x else -round (-x)
  unit := 1 / 2
  small := 1
  top := 1000
  unit_nonneg := by norm_num
  small_nonneg := zero_le_one
  near x _ := by
    have a := abs_sub_round x; have b := abs_sub_round (-x); have := abs_nonneg x
    split_ifs
    · rw [abs_sub_comm]; linarith
    · rw [← neg_add', abs_neg, add_comm, ← abs_neg, neg_add']; linarith

example : wholes.Nearest where
  best x y := by
    have a := round_le x; have b := round_le (-x)
    have flip (n : ℤ) : |(n : ℚ) - x| = |x - n| ∧ |-(n : ℚ) - x| = |-x - n| := ⟨abs_sub_comm _ _, by congr 1; ring⟩
    have out (z : ℚ) : ∃ n : ℤ, wholes.apply z = n := by
      unfold wholes; dsimp only; split_ifs; exacts [⟨_, rfl⟩, ⟨-round (-z), by push_cast; rfl⟩]
    obtain ⟨n, hn⟩ := out y
    rw [hn, (flip n).1]; unfold wholes; dsimp only; split_ifs
    · rw [(flip _).1]; exact a n
    · rw [(flip _).2]; refine (b (-n)).trans (le_of_eq ?_); rw [← abs_neg]; push_cast; congr 1; ring
  odd x := by
    unfold wholes; dsimp only
    rcases lt_trichotomy x 0 with h | rfl | h
    · rw [ite_eq_left (by linarith), ite_eq_right (by linarith), neg_neg]
    · simp
    · rw [ite_eq_right (by linarith), ite_eq_left h.le, neg_neg]

/-! ### More that costs nothing: both sides have the same roundings, or none -/

example (x y : ℚ) : max x (min x y) = x := max_eq_left (min_le_left x y)
example (x low high : ℚ) (h : low ≤ high) : max low (min x high) = min (max low x) high := by rw [max_min_distrib_left, max_eq_right h]
example (x : ℚ) : |x * x| = x * x ∧ |(|x|)| = |x| ∧ |x| * |x| = x * x := ⟨abs_mul_self x, abs_abs x, abs_mul_abs_self x⟩
example (x : ℚ) : ⌊(⌊x⌋ : ℚ)⌋ = ⌊x⌋ := Int.floor_intCast _

/-! ### Rewritings of the pass, and the roundings of both sides

Each pair is equal by the laws, so `laws_cost` bounds it. The growths add up to the units in the table. -/

abbrev E := Rounded ℚ Cell
def a : E := .leaf ⟨0, [0]⟩
def b : E := .leaf ⟨0, [1]⟩
def c : E := .leaf ⟨0, [2]⟩
/-- One operation at `f32`. -/
def r : E → E := .round f32
def q (x : ℚ) : E := r (.lit x)
/-- `n` roundings at `f32`. -/
def units (n : ℕ) : ℚ := (1 + 2 ^ (-24 : ℤ)) ^ n

def costs (s t : E) (m n : ℕ) : Bool := spell s.erase = spell t.erase ∧ s.growth = units m ∧ t.growth = units n

#guard costs (r (.sub (r (.add a b)) b)) a 2 0
-- A literal that `f32` has is not rounded: 3, 10 and 1/4.
#guard costs (r (.add (r (.mul (.lit 3) b)) (r (.mul (.lit 3) c)))) (r (.mul (.lit 3) (r (.add b c)))) 2 2
#guard costs (r (.mul (r (.mul a (q (1 / 10)))) (.lit 10))) a 3 0
#guard costs (r (.add (r (.mul a b)) c)) (r (.add (.mul a b) c)) 2 1
#guard costs (r (.div a (.lit 4))) (r (.mul a (.lit (1 / 4)))) 1 1
/-- `x * 0.1 * 10` as `x`, for any `x` in range. -/
def there : E := r (.mul (r (.mul a (q (1 / 10)))) (.lit 10))
example (F : Function → ℚ → ℚ) (agrees : Agrees F) (v : Cell → ℚ) (h : there.Fits F v) :
    |there.computed v - v ⟨0, [0]⟩| ≤ there.error F v := by
  have := laws_cost agrees v there a ((Ops.equal_iff _ _).2 (by decide +kernel)) h trivial
  simpa [Rounded.error, a, Rounded.growth, Rounded.computed] using this

/-! ### `(a * b).sum()` at `f16`: products rounded by a scalar kernel, and exact on a tensor core -/

def rounded (i : ℕ × ℕ) : Rounded ℚ ℕ := .round f16 (.mul (.leaf i.1) (.leaf i.2))
def kept (i : ℕ × ℕ) : Rounded ℚ ℕ := .mul (.leaf i.1) (.leaf i.2)
/-- The two differ by one unit of `f16` more than two sums at `f32` do. -/
example (o o' : Grouping (ℕ × ℕ)) (perm : o.leaves.Perm o'.leaves) (F : Function → ℚ → ℚ) (v : ℕ → ℚ)
    (h : (o.sum f32 rounded).Fits F v) (h' : (o'.sum f32 kept).Fits F v) :=
  Grouping.groupings_cost f32 F v rounded f32 kept o o' perm (fun _ => rfl) h h' (g := 1 + f16.unit) (g' := 1)
    (by decide +kernel) zero_le_one (fun _ => by simp [rounded, Rounded.growth]) (fun _ => by simp [kept, Rounded.growth])
/-- A product past the top of `f16` is refused. -/
example : ¬ (rounded (0, 0)).Fits (fun _ x => x) (fun _ => 300) := by
  simp only [rounded, Rounded.Fits, true_and]; decide +kernel

/-! ### A factor moved out of a sum -/

/-- Attention: `(w * v) / d` in each term, with `d` at leaf 0, and `/ d` behind the sum. -/
def divided (i : ℕ × ℕ) : Rounded ℚ ℕ := .round f32 (.div (weighted i) (.leaf 0))
where weighted (i : ℕ × ℕ) : Rounded ℚ ℕ := .round f32 (.mul (.leaf i.1) (.leaf i.2))
example (o o' : Grouping (ℕ × ℕ)) (perm : o.leaves.Perm o'.leaves) (F : Function → ℚ → ℚ) (v : ℕ → ℚ)
    (h : (o.sum f32 divided).Fits F v) (h' : (Grouping.scaled f32 0 true (o'.sum f32 divided.weighted)).Fits F v) :=
  Grouping.factor_cost f32 F v divided f32 divided.weighted 0 true o o' perm
    (fun _ => by simp [divided, Grouping.scale, Rounded.exact, div_eq_mul_inv]) h h' (g := (1 + f32.unit) ^ 2) (g' := 1 + f32.unit)
    (by decide +kernel) (by decide +kernel) (fun _ => by simp [divided, divided.weighted, Rounded.growth, sq])
    (fun _ => by simp [divided.weighted, Rounded.growth])
-- The laws have it for a literal multiple, and not for a loaded factor or a divisor.
#guard spell (r (.add (r (.mul a c)) (r (.mul b c)))).erase ≠ spell (r (.mul (r (.add a b)) c)).erase
#guard spell (r (.add (r (.div a (.lit 3))) (r (.div b (.lit 3))))).erase ≠ spell (r (.div (r (.add a b)) (.lit 3))).erase

/-! ### A choice by a computed number: no bound, and exact where the margin holds -/

/-- `x / 41` and `x * (1 / 41)`. At 41 the floors are 1 and 0, and the exact value is on the edge, so no error is below the margin. -/
def over : Rounded ℚ ℕ := .round f32 (.div (.leaf 0) (.lit 41))
def times : Rounded ℚ ℕ := .round f32 (.mul (.leaf 0) (.round f32 (.lit (1 / 41))))
example : ⌊over.computed fun _ => 41⌋ = 1 ∧ ⌊times.computed fun _ => 41⌋ = 0 := by decide +kernel
/-- At 60 the margin holds, and the floors are one. -/
example : ⌊times.computed fun _ => 60⌋ = 1 := by decide +kernel
example (n : ℤ) : times.error (fun _ x => x) (fun _ => 60) < |times.exact (fun _ x => x) (fun _ => 60) - n| := by
  have small : times.error (fun _ x => x) (fun _ => 60) < 1 / 41 := by decide +kernel
  refine small.trans_le ?_
  have : times.exact (fun _ x => x) (fun _ => (60 : ℚ)) = 60 / 41 := by simp [times, Rounded.exact]; norm_num
  rw [this, show (60 / 41 : ℚ) - n = ((60 - 41 * n : ℤ) : ℚ) / 41 by push_cast; ring, abs_div, abs_of_pos (by norm_num : (0 : ℚ) < 41)]
  have : 1 ≤ |60 - 41 * n| := Int.one_le_abs (by omega)
  gcongr; exact_mod_cast this

end NormalForm.Core.Rounding.StrictExamples
