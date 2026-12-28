import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import NormalForm.Core.RoundingStrict

/-!
# A softmax in one pass

The compiler folds a maximum and the sums of `exp(score - maximum) * value` together. A state is the maximum so far and a sum. To
join two states, each sum is scaled by `exp` of how far its maximum is below the new one. Here the states are joined in any grouping,
as a loop or a reduction in parallel does.
The sum of the weights is the one with every value 1.
-/
namespace NormalForm.Core.Rounding.Softmax
open Grouping

/-- A score and its value. -/
abbrev Item := ℝ × ℝ

/-- The largest score. A maximum does not round. -/
def top : Grouping Item → ℝ
  | one i => i.1
  | two l r => max (top l) (top r)

variable (t : Precision ℝ) (E : ℝ → ℝ)

/-- What one side gives to the joined sum, as it is computed: `E` is the computed `exp`. -/
def scaled (sum old new : ℝ) : ℝ := t.apply (sum * E (t.apply (old - new)))
/-- The sum, as it is computed. -/
def streamed : Grouping Item → ℝ
  | one i => i.2
  | two l r => t.apply (scaled t E (streamed l) (top l) (max (top l) (top r)) + scaled t E (streamed r) (top r) (max (top l) (top r)))

/-- The exact sum in two passes: `exp(c * (score - m)) * w(value)` over the items. With `c = 1` and `w` the identity it is the sum that
the softmax asks for. -/
noncomputable def total (c : ℝ) (w : ℝ → ℝ) (m : ℝ) (o : Grouping Item) : ℝ := (o.leaves.map fun i => w i.2 * Real.exp (c * (i.1 - m))).sum

/-- One rounding is relative: nothing falls below the smallest normal number. -/
def Relative (x : ℝ) : Prop := |t.apply x - x| ≤ t.unit * |x|
/-- What is asked of one side: its three roundings are relative, and `exp` has the relative error `e`. -/
def Side (e sum old new : ℝ) : Prop := Relative t (old - new) ∧ Relative t (sum * E (t.apply (old - new))) ∧
  |E (t.apply (old - new)) - Real.exp (t.apply (old - new))| ≤ e * Real.exp (t.apply (old - new))
def Fits (e : ℝ) : Grouping Item → Prop
  | one _ => True
  | two l r => Fits e l ∧ Fits e r ∧ Side t E e (streamed t E l) (top l) (max (top l) (top r)) ∧
      Side t E e (streamed t E r) (top r) (max (top l) (top r)) ∧
      Relative t (scaled t E (streamed t E l) (top l) (max (top l) (top r)) + scaled t E (streamed t E r) (top r) (max (top l) (top r)))

variable {t E}

/-! `Within y x q p`: `y` is computed for `x`, whose size is `p`, and `q` is the size with the errors in it. -/
structure Within (y x q p : ℝ) : Prop where
  size : |x| ≤ p
  near : |y - x| ≤ q - p

namespace Within
variable {y x q p y' x' q' p' : ℝ}
theorem computed_le (h : Within y x q p) : |y| ≤ q := by linarith [abs_sub_abs_le_abs_sub y x, h.near, h.size]
theorem more (h : Within y x q p) (le : q ≤ q') : Within y x q' p := ⟨h.size, h.near.trans (by linarith)⟩
theorem add (h : Within y x q p) (k : Within y' x' q' p') : Within (y + y') (x + x') (q + q') (p + p') :=
  ⟨(abs_add_le _ _).trans (add_le_add h.size k.size), by
    rw [add_sub_add_comm]; exact (abs_add_le _ _).trans (by linarith [h.near, k.near])⟩
theorem mul (h : Within y x q p) (k : Within y' x' q' p') : Within (y * y') (x * x') (q * q') (p * p') := by
  have := (abs_nonneg _).trans h.size; have := (abs_nonneg _).trans h.near
  refine ⟨by rw [abs_mul]; gcongr; exacts [h.size, k.size], ?_⟩
  calc |y * y' - x * x'| = |(y - x) * y' + x * (y' - x')| := by ring_nf
    _ ≤ |y - x| * |y'| + |x| * |y' - x'| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
    _ ≤ (q - p) * q' + p * (q' - p') := by gcongr; exacts [h.near, k.computed_le, h.size, k.near]
    _ = _ := by ring
theorem round (h : Within y x q p) (r : Relative t y) : Within (t.apply y) x ((1 + t.unit) * q) p :=
  ⟨h.size, by
    have : t.unit * |y| ≤ t.unit * q := mul_le_mul_of_nonneg_left h.computed_le t.unit_nonneg
    linarith [abs_sub_le (t.apply y) y x, r.trans this, h.near]⟩
end Within

/-- The computed factor of one side. The rounded distance is off by `unit` of itself, so `exp` of it is at most `exp` of a distance
that is shorter by that share. -/
theorem factor {e old new sum : ℝ} (pe : 0 ≤ e) (le : old ≤ new) (h : Side t E e sum old new) :
    Within (E (t.apply (old - new))) (Real.exp (old - new)) ((1 + e) * Real.exp ((1 - t.unit) * (old - new))) (Real.exp (old - new)) := by
  obtain ⟨r, -, s⟩ := h
  set d := old - new; set d' := t.apply d
  have neg : d ≤ 0 := sub_nonpos.2 le
  rw [Relative, abs_of_nonpos neg] at r
  have r := abs_le.1 r
  refine ⟨(abs_of_pos (Real.exp_pos _)).le, ?_⟩
  have up : Real.exp d' ≤ Real.exp ((1 - t.unit) * d) := Real.exp_le_exp.2 (by linarith)
  have wide : |Real.exp d' - Real.exp d| ≤ Real.exp ((1 - t.unit) * d) - Real.exp d := by
    rw [abs_le]; refine ⟨?_, by linarith⟩
    -- `exp` is convex: it falls by less below `d` than it rises above it
    have low : Real.exp ((1 + t.unit) * d) ≤ Real.exp d' := Real.exp_le_exp.2 (by linarith)
    have : 2 * Real.exp d ≤ Real.exp ((1 - t.unit) * d) + Real.exp ((1 + t.unit) * d) := by
      have p : Real.exp ((1 - t.unit) * d) = Real.exp d * Real.exp (-(t.unit * d)) := by rw [← Real.exp_add]; ring_nf
      have q : Real.exp ((1 + t.unit) * d) = Real.exp d * Real.exp (t.unit * d) := by rw [← Real.exp_add]; ring_nf
      have := Real.add_one_le_exp (-(t.unit * d)); have := Real.add_one_le_exp (t.unit * d)
      rw [p, q, ← mul_add, mul_comm]; exact mul_le_mul_of_nonneg_left (by linarith) (Real.exp_pos d).le
    linarith
  have := mul_le_mul_of_nonneg_left up pe
  linarith [abs_sub_le (E d') (Real.exp d') (Real.exp d)]

/-- Moving a sum to a new maximum. -/
theorem total_move (c : ℝ) (w : ℝ → ℝ) (m m' : ℝ) (o : Grouping Item) :
    total c w m o * Real.exp (c * (m - m')) = total c w m' o := by
  rw [total, total, ← List.sum_map_mul_right]
  congr 2; funext i; rw [mul_assoc, ← Real.exp_add]; ring_nf

theorem total_two (c : ℝ) (w : ℝ → ℝ) (m : ℝ) (l r : Grouping Item) : total c w m (two l r) = total c w m l + total c w m r := by
  simp [total, leaves]

theorem total_nonneg (c m : ℝ) (o : Grouping Item) : 0 ≤ total c abs m o :=
  List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨i, -, rfl⟩; positivity)

/-- **The sum in one pass, however it is grouped.** It is off from the exact sum in two passes by at most what this takes: a factor
`(1 + e) * (1 + unit) ^ 2` for each level, and every score nearer to the maximum by the share `unit` of its distance. -/
theorem streamed_near {e : ℝ} (pe : 0 ≤ e) (o : Grouping Item) (h : Fits t E e o) :
    Within (streamed t E o) (total 1 id (top o) o) (((1 + e) * (1 + t.unit) ^ 2) ^ o.depth * total (1 - t.unit) abs (top o) o)
      (total 1 abs (top o) o) := by
  have pu := t.unit_nonneg
  have large : 1 ≤ (1 + e) * (1 + t.unit) ^ 2 := one_le_mul_of_one_le_of_one_le (by linarith) (one_le_pow₀ (by linarith))
  induction o with
  | one i => constructor <;> simp [streamed, total, leaves, top, depth]
  | two l r hl hr =>
    obtain ⟨fl, fr, sl, sr, last⟩ := h
    have side (s : Grouping Item) (k : ℕ) (le : top s ≤ max (top l) (top r)) (dk : s.depth ≤ k)
        (hs : Side t E e (streamed t E s) (top s) (max (top l) (top r)))
        (ih : Within (streamed t E s) (total 1 id (top s) s) (((1 + e) * (1 + t.unit) ^ 2) ^ s.depth * total (1 - t.unit) abs (top s) s)
          (total 1 abs (top s) s)) :
        Within (scaled t E (streamed t E s) (top s) (max (top l) (top r))) (total 1 id (max (top l) (top r)) s)
          ((1 + t.unit) * (1 + e) * (((1 + e) * (1 + t.unit) ^ 2) ^ k * total (1 - t.unit) abs (max (top l) (top r)) s))
          (total 1 abs (max (top l) (top r)) s) := by
      have step := ((ih.mul (factor pe le hs)).round hs.2.1)
      have m1 (w : ℝ → ℝ) := total_move 1 w (top s) (max (top l) (top r)) s
      simp only [one_mul] at m1
      rw [m1, m1] at step
      refine step.more ?_
      have := total_nonneg (1 - t.unit) (max (top l) (top r)) s
      calc _ = (1 + t.unit) * (1 + e) * (((1 + e) * (1 + t.unit) ^ 2) ^ s.depth *
            (total (1 - t.unit) abs (top s) s * Real.exp ((1 - t.unit) * (top s - max (top l) (top r))))) := by ring
        _ ≤ _ := by rw [total_move]; gcongr
    have L := side l _ (le_max_left ..) (le_max_left l.depth r.depth) sl (hl fl)
    have R := side r _ (le_max_right ..) (le_max_right l.depth r.depth) sr (hr fr)
    have all := (L.add R).round last
    simp only [top, total_two, streamed, depth]
    exact all.more (le_of_eq (by ring))

/-- Moving every score nearer by the share `unit` adds at most `unit` for each: `exp` is convex. -/
theorem total_near (small : t.unit ≤ 1) (m : ℝ) (o : Grouping Item) :
    total (1 - t.unit) abs m o ≤ total 1 abs m o + t.unit * (o.leaves.map fun i => |i.2|).sum := by
  unfold total
  rw [← List.sum_map_mul_left, ← List.sum_map_add]
  refine List.sum_le_sum fun i _ => ?_
  have := convexOn_exp.2 (Set.mem_univ (i.1 - m)) (Set.mem_univ 0) (sub_nonneg.2 small) t.unit_nonneg (by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, Real.exp_zero, mul_one] at this
  rw [one_mul]
  nlinarith [mul_le_mul_of_nonneg_left this (abs_nonneg i.2),
    mul_nonneg t.unit_nonneg (mul_nonneg (abs_nonneg i.2) (Real.exp_pos (i.1 - m)).le)]

theorem top_mem (o : Grouping Item) : ∃ i ∈ o.leaves, i.1 = top o := by
  induction o with
  | one i => simp [leaves, top]
  | two l r hl hr =>
    obtain ⟨i, hi, ei⟩ := hl; obtain ⟨j, hj, ej⟩ := hr
    rcases max_choice (top l) (top r) with h | h
    · exact ⟨i, List.mem_append_left _ hi, by rw [ei, top, h]⟩
    · exact ⟨j, List.mem_append_right _ hj, by rw [ej, top, h]⟩

/-- **The sum of the weights, relative to itself:** a factor for each level, and one `unit` for each score, whatever the scores are. -/
theorem weights_near {e : ℝ} (pe : 0 ≤ e) (small : t.unit ≤ 1) (o : Grouping Item) (h : Fits t E e o) (ones : ∀ i ∈ o.leaves, i.2 = 1) :
    |streamed t E o - total 1 id (top o) o| ≤
      (((1 + e) * (1 + t.unit) ^ 2) ^ o.depth * (1 + o.leaves.length * t.unit) - 1) * total 1 id (top o) o := by
  have pu := t.unit_nonneg
  obtain ⟨i, hi, ei⟩ := top_mem o
  have eq : total 1 abs (top o) o = total 1 id (top o) o := by
    unfold total; congr 1; exact List.map_congr_left fun j hj => by simp [ones j hj]
  have count : (o.leaves.map fun i => |i.2|).sum = o.leaves.length := by
    rw [List.map_congr_left (g := fun _ => (1 : ℝ)) fun j hj => by simp [ones j hj]]; simp
  have least : 1 ≤ total 1 abs (top o) o := by
    refine le_trans ?_ (List.single_le_sum (by simp only [List.mem_map]; rintro _ ⟨i, -, rfl⟩; positivity) _ (List.mem_map_of_mem hi))
    simp [ones i hi, ei]
  have near := (streamed_near pe o h).near
  have all := total_near small (top o) o
  rw [count] at all; rw [eq] at near all least
  have : t.unit * o.leaves.length ≤ t.unit * o.leaves.length * total 1 id (top o) o := le_mul_of_one_le_right (by positivity) least
  have := mul_le_mul_of_nonneg_left (all.trans (add_le_add_right this _)) (by positivity : 0 ≤ ((1 + e) * (1 + t.unit) ^ 2) ^ o.depth)
  linarith

end NormalForm.Core.Rounding.Softmax
