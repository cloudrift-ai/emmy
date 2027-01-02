import Mathlib.Algebra.Order.Floor.Ring
import NormalForm.Core.OpsLaws
import NormalForm.Core.Rounding

/-!
# The strict theory: what a rewriting costs with FAST_MATH off

What the laws of the proofs call equal has one exact value, so by the one rule it differs, as computed, by at most the errors of
both sides. `laws_cost` says this for every rewriting by the laws. Then the cases with a better answer: the rewritings that cost
nothing, because a rounding to the nearest number goes through them, and a sum grouped another way. The last part is a
choice by a computed number, which has no bound: it says when such a choice is the exact one.
-/
namespace NormalForm.Core.Rounding

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-! ### Every law -/

/-- The value of an expression with no rounding in it. -/
def value {α : Type} (F : Function → K → K) (v : α → K) : Expr α → K
  | .lit q => q
  | .leaf a => v a
  | .add x y => value F v x + value F v y
  | .sub x y => value F v x - value F v y
  | .neg x => -value F v x
  | .mul x y => value F v x * value F v y
  | .max x y => Max.max (value F v x) (value F v y)
  | .div x y => value F v x / value F v y
  | .call f x => F f (value F v x)

/-- The expression with its roundings taken away. -/
def Rounded.erase {α : Type} : Rounded K α → Expr α
  | lit q => .lit q
  | leaf a => .leaf a
  | add x y => .add x.erase y.erase
  | sub x y => .sub x.erase y.erase
  | neg x => .neg x.erase
  | mul x y => .mul x.erase y.erase
  | max x y => .max x.erase y.erase
  | div x y => .div x.erase y.erase
  | call f _ x => .call f x.erase
  | round _ x => x.erase

omit [IsStrictOrderedRing K] in
theorem erase_value {α : Type} (F : Function → K → K) (v : α → K) (e : Rounded K α) : value F v e.erase = e.exact F v := by
  induction e <;> simp_all [Rounded.erase, value, Rounded.exact]

/-- What the laws take of a function: its value on a literal, where the laws compute it. -/
def Agrees (F : Function → K → K) : Prop := ∀ (f : Function) (p q : ℚ), f.value p = some q → F f p = q

/-- **The laws keep the exact value.** -/
theorem equal_value {F : Function → K → K} (agrees : Agrees F) (v : Cell → K) {s t : Term} (h : Equal s t) :
    value F v s = value F v t := by
  induction h with
  | refl => rfl
  | symm _ h => exact h.symm
  | trans _ _ h k => exact h.trans k
  | add _ _ h k | mul _ _ h k | max _ _ h k | div _ _ h k => simp only [value, h, k]
  | call _ _ h => simp only [value, h]
  | max_comm => exact max_comm _ _
  | max_assoc => exact max_assoc _ _ _
  | max_self => exact max_self _
  | call_lit f p q h => exact agrees f p q h
  | max_lit => simp only [value, Rat.cast_max]
  | div_exact | div_lit => simp only [value]; push_cast; ring
  | _ => simp only [value]; push_cast; ring

/-- **What a rewriting by the laws costs.** Two expressions that the laws call equal, each with roundings placed in any way, differ
as computed by at most both errors added. A literal that the type lacks is a rounding too. -/
theorem laws_cost {F : Function → K → K} (agrees : Agrees F) (v : Cell → K) (s t : Rounded K Cell) (h : Equal s.erase t.erase)
    (hs : s.Fits F v) (ht : t.Fits F v) : |s.computed v - t.computed v| ≤ s.error F v + t.error F v :=
  s.rewriting F v t hs ht (by rw [← erase_value, ← erase_value, equal_value agrees v h])

/-- The same for the whole table of operations. -/
theorem table_cost {F : Function → K → K} (agrees : Agrees F) (v : Cell → K) (s t : Rounded K Cell) {a b : Ops.Extended}
    (h : Ops.Same a b) (sa : s.erase = Ops.expand a) (tb : t.erase = Ops.expand b) (hs : s.Fits F v) (ht : t.Fits F v) :
    |s.computed v - t.computed v| ≤ s.error F v + t.error F v :=
  laws_cost agrees v s t (by rw [sa, tb]; exact Ops.equal_of_same h) hs ht

/-! ### The rewritings that cost nothing -/

/-- **To the nearest number of the type,** and a tie goes the same way on both sides of nought. This is asked of the card. -/
structure Precision.Nearest (t : Precision K) : Prop where
  best x y : |t.apply x - x| ≤ |t.apply y - x|
  odd x : t.apply (-x) = -t.apply x

namespace Precision.Nearest
variable {t : Precision K} (h : t.Nearest) (a b c : K)
include h

/-- A number of the type stays. -/
theorem keeps : t.apply (t.apply a) = t.apply a := by
  have := h.best (t.apply a) a
  rwa [sub_self, abs_zero, abs_nonpos_iff, sub_eq_zero] at this

theorem mono : Monotone t.apply := by
  intro x y le
  by_contra! lt
  have hx := h.best x y; have hy := h.best y x
  obtain rfl | ne := eq_or_ne x y
  · exact lt.false
  have := lt_of_le_of_ne le ne
  rcases abs_cases (t.apply x - x) with p | p <;> rcases abs_cases (t.apply y - x) with q | q <;>
    rcases abs_cases (t.apply y - y) with r | r <;> rcases abs_cases (t.apply x - y) with s | s <;> linarith

theorem nought : t.apply 0 = 0 := by have := h.odd 0; rw [neg_zero] at this; linarith
theorem max : t.apply (max a b) = max (t.apply a) (t.apply b) := h.mono.map_max
theorem min : t.apply (min a b) = min (t.apply a) (t.apply b) := h.mono.map_min
theorem abs : t.apply |a| = |t.apply a| := by simp only [abs_eq_max_neg, h.max, h.odd]
omit [IsStrictOrderedRing K] in
/-- `-a / b` and `-(a / b)`. -/
theorem neg_div : t.apply (-a / b) = -t.apply (a / b) := by rw [_root_.neg_div, h.odd]
/-- `max(a, b) * q` and `max(a * q, b * q)`, for `q` not below nought. -/
theorem scale_max (hc : 0 ≤ c) : t.apply (Max.max a b * c) = Max.max (t.apply (a * c)) (t.apply (b * c)) := by
  rw [max_mul_of_nonneg _ _ hc, h.max]
/-- `max(a, b) + c` and `max(a + c, b + c)`. -/
theorem shift_max : t.apply (Max.max a b + c) = Max.max (t.apply (a + c)) (t.apply (b + c)) := by rw [← max_add_add_right, h.max]
/-- `a - min(a, 0)` and `relu(a)`, for a number of the type. -/
theorem relu : t.apply (t.apply a - Min.min (t.apply a) 0) = Max.max (t.apply a) 0 := by
  obtain le | le := le_total (t.apply a) 0
  · rw [min_eq_left le, max_eq_right le, sub_self, h.nought]
  · rw [min_eq_right le, max_eq_left le, sub_zero, h.keeps]
/-- `a - b < 0` and `a < b`, where only nought rounds to nought. It does not hold where small numbers are flushed. -/
theorem less (kept : t.apply (a - b) = 0 → a - b = 0) : t.apply (a - b) < 0 ↔ a < b := by
  constructor
  · intro lt; by_contra! le
    have := h.mono (sub_nonneg.2 le); rw [h.nought] at this; exact lt.not_ge this
  · intro lt
    have := h.mono (sub_nonpos.2 lt.le); rw [h.nought] at this
    exact lt_of_le_of_ne this fun e => lt.ne (sub_eq_zero.1 (kept e))

end Precision.Nearest

/-! ### A sum grouped another way -/

/-- A way to group a sum. A loop is a chain, and a reduction in parallel is any other tree. -/
inductive Grouping (α : Type)
  | one (a : α)
  | two (l r : Grouping α)

namespace Grouping
variable {α β : Type}

def leaves : Grouping α → List α
  | one a => [a]
  | two l r => l.leaves ++ r.leaves
def depth : Grouping α → ℕ
  | one _ => 0
  | two l r => max l.depth r.depth + 1
/-- The sum grouped so, with a rounding at each step. -/
def sum (t : Precision K) (f : α → Rounded K β) : Grouping α → Rounded K β
  | one a => f a
  | two l r => .round t (.add (l.sum t f) (r.sum t f))

variable (t : Precision K) (F : Function → K → K) (v : β → K) (f : α → Rounded K β)

omit [IsStrictOrderedRing K] in
theorem sum_exact (o : Grouping α) : (o.sum t f).exact F v = (o.leaves.map fun a => (f a).exact F v).sum := by
  induction o <;> simp_all [sum, leaves, Rounded.exact]

theorem sum_growth {g : K} (pos : 0 ≤ g) (o : Grouping α) (h : ∀ a, (f a).growth ≤ g) :
    (o.sum t f).growth ≤ g * (1 + t.unit) ^ o.depth := by
  have one : 1 ≤ 1 + t.unit := le_add_of_nonneg_right t.unit_nonneg
  induction o with
  | one a => simpa [sum, depth] using h a
  | two l r hl hr =>
    rw [sum, Rounded.growth, Rounded.growth, depth, pow_succ, ← mul_assoc]
    gcongr
    exact max_le (hl.trans (by gcongr; exact le_max_left ..)) (hr.trans (by gcongr; exact le_max_right ..))

omit [IsStrictOrderedRing K] in
/-- The size is that of the terms, however it is grouped. -/
theorem sum_size (o : Grouping α) :
    (o.sum t f).size F v = (o.leaves.map fun a => (f a).size F v).sum + (o.leaves.length - 1) * t.small := by
  induction o with
  | one a => simp [sum, leaves]
  | two l r hl hr => simp only [sum, Rounded.size, leaves, List.map_append, List.sum_append, List.length_append, hl, hr]; push_cast; ring

/-- **A sum grouped in two ways.** The terms may be rounded in two ways too, if they have one exact value. Each side is off by its depth in
roundings of the size of the terms, whatever the result is. -/
theorem groupings_cost (t' : Precision K) (f' : α → Rounded K β) (o o' : Grouping α) (perm : o.leaves.Perm o'.leaves)
    (same : ∀ a, (f a).exact F v = (f' a).exact F v) (h : (o.sum t f).Fits F v) (h' : (o'.sum t' f').Fits F v)
    {g g' : K} (hg : 0 ≤ g) (hg' : 0 ≤ g') (grown : ∀ a, (f a).growth ≤ g) (grown' : ∀ a, (f' a).growth ≤ g') :
    |(o.sum t f).computed v - (o'.sum t' f').computed v| ≤
      (g * (1 + t.unit) ^ o.depth - 1) * ((o.leaves.map fun a => (f a).size F v).sum + (o.leaves.length - 1) * t.small) +
      (g' * (1 + t'.unit) ^ o'.depth - 1) * ((o'.leaves.map fun a => (f' a).size F v).sum + (o'.leaves.length - 1) * t'.small) := by
  refine (Rounded.rewriting F v _ _ h h' ?_).trans (add_le_add ?_ ?_)
  · rw [sum_exact, sum_exact, (perm.map _).sum_eq]; simp only [same]
  · rw [← sum_size]; exact mul_le_mul_of_nonneg_right (sub_le_sub_right (sum_growth t f hg o grown) 1) (Rounded.close F v _ h).nonneg
  · rw [← sum_size]; exact mul_le_mul_of_nonneg_right (sub_le_sub_right (sum_growth t' f' hg' o' grown') 1) (Rounded.close F v _ h').nonneg

/-- A product with `c`, or a quotient by it, rounded once. `c` is a leaf: both sides of a rewriting read one computed number. -/
def scaled (t : Precision K) (c : β) (divides : Bool) (x : Rounded K β) : Rounded K β :=
  .round t (if divides then .div x (.leaf c) else .mul x (.leaf c))
/-- The number that `scaled` multiplies with. -/
def scale (v : β → K) (c : β) (divides : Bool) : K := if divides then (v c)⁻¹ else v c

/-- **A factor moved out of a sum,** a multiple or a divisor that is one number for all terms. `f` has it in each term, wherever it stands
there, and `f'` is the terms without it. It is one rounding behind the sum. The laws have this
only for a literal multiple. -/
theorem factor_cost (t' : Precision K) (f' : α → Rounded K β) (c : β) (divides : Bool) (o o' : Grouping α)
    (perm : o.leaves.Perm o'.leaves) (same : ∀ a, (f a).exact F v = (f' a).exact F v * scale v c divides)
    (h : (o.sum t f).Fits F v) (h' : (scaled t' c divides (o'.sum t' f')).Fits F v)
    {g g' : K} (hg : 0 ≤ g) (hg' : 0 ≤ g') (grown : ∀ a, (f a).growth ≤ g) (grown' : ∀ a, (f' a).growth ≤ g') :
    |(o.sum t f).computed v - (scaled t' c divides (o'.sum t' f')).computed v| ≤
      (g * (1 + t.unit) ^ o.depth - 1) * ((o.leaves.map fun a => (f a).size F v).sum + (o.leaves.length - 1) * t.small) +
      (g' * (1 + t'.unit) ^ (o'.depth + 1) - 1) *
        (((o'.leaves.map fun a => (f' a).size F v).sum + (o'.leaves.length - 1) * t'.small) * |scale v c divides| + t'.small) := by
  have exact_ : (scaled t' c divides (o'.sum t' f')).exact F v = (o'.sum t' f').exact F v * scale v c divides := by
    cases divides <;> simp [scaled, scale, Rounded.exact, div_eq_mul_inv]
  have size_ : (scaled t' c divides (o'.sum t' f')).size F v = (o'.sum t' f').size F v * |scale v c divides| + t'.small := by
    cases divides
    · simp [scaled, scale, Rounded.size]
    · have : |v c| / v c ^ 2 = |v c|⁻¹ := by rw [← sq_abs, sq, ← div_div]; rcases eq_or_ne |v c| 0 with z | z <;> simp [z]
      simp [scaled, scale, Rounded.size, Rounded.exact, mul_div_assoc, abs_inv, this]
  have growth_ : (scaled t' c divides (o'.sum t' f')).growth = (o'.sum t' f').growth * (1 + t'.unit) := by
    cases divides <;> simp [scaled, Rounded.growth]
  have one : 0 ≤ 1 + t'.unit := by linarith [t'.unit_nonneg]
  refine (Rounded.rewriting F v _ _ h h' ?_).trans (add_le_add ?_ ?_)
  · rw [exact_, sum_exact, sum_exact, (perm.map _).sum_eq, ← List.sum_map_mul_right]; simp only [same]
  · rw [← sum_size]; exact mul_le_mul_of_nonneg_right (sub_le_sub_right (sum_growth t f hg o grown) 1) (Rounded.close F v _ h).nonneg
  · rw [← sum_size, ← size_]
    refine mul_le_mul_of_nonneg_right (sub_le_sub_right ?_ 1) (Rounded.close F v _ h').nonneg
    rw [growth_, pow_succ, ← mul_assoc]; exact mul_le_mul_of_nonneg_right (sum_growth t' f' hg' o' grown') one

end Grouping

/-! ### When a choice by a computed number is the exact one -/

/-- **A comparison** of two computed numbers is the exact one, where the two differ by more than both errors. -/
theorem Rounded.decides {α : Type} (F : Function → K → K) (v : α → K) (s t : Rounded K α) (hs : s.Fits F v) (ht : t.Fits F v)
    (margin : s.error F v + t.error F v < |s.exact F v - t.exact F v|) :
    s.computed v < t.computed v ↔ s.exact F v < t.exact F v := by
  have h := abs_le.1 (s.computed_near F v hs); have k := abs_le.1 (t.computed_near F v ht)
  rcases abs_cases (s.exact F v - t.exact F v) with p | p <;> constructor <;> intro <;> linarith

/-- **A floor** of a computed number is the exact one, where no whole number is within the error. -/
theorem Rounded.floors [FloorRing K] {α : Type} (F : Function → K → K) (v : α → K) (e : Rounded K α) (h : e.Fits F v)
    (margin : ∀ n : ℤ, e.error F v < |e.exact F v - n|) : ⌊e.computed v⌋ = ⌊e.exact F v⌋ := by
  have near := abs_le.1 (e.computed_near F v h)
  have low := margin ⌊e.exact F v⌋; have high := margin (⌊e.exact F v⌋ + 1)
  have := Int.floor_le (e.exact F v); have := Int.lt_floor_add_one (e.exact F v)
  rw [abs_of_nonneg (by linarith)] at low; push_cast at high; rw [abs_of_neg (by linarith)] at high
  exact Int.floor_eq_iff.2 ⟨by linarith, by linarith⟩

end NormalForm.Core.Rounding
