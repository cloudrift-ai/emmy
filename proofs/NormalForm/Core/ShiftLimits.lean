import Mathlib.LinearAlgebra.Dimension.Constructions
import NormalForm.Core.Shift

/-!
# Where the construction stops

A distance `|x - c|` has no shift law with finitely many members. For the mean of the distances to the mean more is true: any state at all
that does it tells all the items, up to their order.
-/
namespace NormalForm.Core.Shift

/-- **A function has a law exactly where it is a sum of products,** one factor of the item and one of `c`: `F x c = a c (b x)`, with as many
products as `V` has dimensions. For `V` of a finite dimension that is a finite sum. The law that the second half builds moves nothing: for
a square it is plain sums of `x` and `x²`, which are right and lose every digit as floats. -/
theorem law_iff_products {K Item C V : Type} [Semiring K] [AddCommMonoid V] [Module K V] [Nonempty C] (F : Item → C → K) :
    (∃ (L : Law K Item C V) (read : C → V →ₗ[K] K), ∀ x c, F x c = read c (L.family x c)) ↔
      ∃ (b : Item → V) (a : C → V →ₗ[K] K), ∀ x c, F x c = a c (b x) := by
  constructor
  · rintro ⟨L, read, h⟩
    obtain ⟨c₀⟩ := ‹Nonempty C›
    exact ⟨(L.family · c₀), fun c => (read c).comp (L.move c₀ c), fun x c => by simp [h, L.moved]⟩
  · rintro ⟨b, a, h⟩
    exact ⟨⟨fun x _ => b x, fun _ _ => .id, by simp, by simp, by simp⟩, a, h⟩

section
variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- **A distance has a bend at its item and at no other place.** So the distances from every `c` tell which items there are. -/
theorem bend (l : List K) (a : K) : ∃ ε > 0, ∀ x ∈ l, |x - (a - ε)| + |x - (a + ε)| - 2 * |x - a| = if x = a then 2 * ε else 0 := by
  have ⟨ε, pos, far⟩ : ∃ ε > 0, ∀ x ∈ l, x ≠ a → ε ≤ |x - a| := by
    induction l with
    | nil => exact ⟨1, one_pos, by simp⟩
    | cons y l h =>
      obtain ⟨ε, pos, far⟩ := h
      by_cases e : y = a
      · exact ⟨ε, pos, fun x hx ne => (List.mem_cons.1 hx).elim (fun h => absurd (h.trans e) ne) (far x · ne)⟩
      · refine ⟨min ε |y - a|, lt_min pos (abs_pos.2 (sub_ne_zero.2 e)), fun x hx ne => ?_⟩
        rcases List.mem_cons.1 hx with rfl | hx
        · exact min_le_right _ _
        · exact (min_le_left _ _).trans (far x hx ne)
  refine ⟨ε, pos, fun x hx => ?_⟩
  split
  · next e => subst e; simp [abs_of_pos pos]; ring
  · next ne =>
    have := far x hx ne
    rcases le_total 0 (x - a) with h | h
    · rw [abs_of_nonneg h] at this ⊢
      rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; ring
    · rw [abs_of_nonpos h] at this ⊢
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; ring

/-- **`|x - c|` has no law with finitely many members.** -/
theorem no_law {V : Type} [AddCommGroup V] [Module K V] [FiniteDimensional K V] :
    ¬∃ (L : Law K K K V) (read : K → V →ₗ[K] K), ∀ x c, |x - c| = read c (L.family x c) := by
  rw [law_iff_products fun x c : K => |x - c|]
  rintro ⟨b, a, h⟩
  let n := Module.finrank K V + 1
  have tied : ¬LinearIndependent K fun i : Fin n => b (i : ℕ) := fun h => by simpa [n] using h.fintype_card_le_finrank
  obtain ⟨g, zero, i, ne⟩ := Fintype.not_linearIndependent_iff.1 tied
  have all (c : K) : ∑ j : Fin n, g j * |((j : ℕ) : K) - c| = 0 := by
    simpa [map_sum, ← h] using congrArg (a c) zero
  obtain ⟨ε, pos, e⟩ := bend (List.ofFn fun j : Fin n => ((j : ℕ) : K)) (i : ℕ)
  have key : ∑ j : Fin n, g j * (if ((j : ℕ) : K) = (i : ℕ) then 2 * ε else 0) = 0 := by
    have := congrArg₂ (· - ·) (congrArg₂ (· + ·) (all ((i : ℕ) - ε)) (all ((i : ℕ) + ε))) (congrArg (2 * ·) (all (i : ℕ)))
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, add_zero, mul_zero, sub_zero] at this
    refine Eq.trans ?_ this
    exact Finset.sum_congr rfl fun j _ => by have := e _ (List.mem_ofFn.2 ⟨j, rfl⟩); rw [← this]; ring
  have : g i * (2 * ε) = 0 := by simpa [Fin.val_inj] using key
  exact ne ((mul_eq_zero.1 this).resolve_right (by positivity))

/-- The mean of a list, and the sum of the distances to it: the two loops of a mean absolute deviation. -/
def middle (l : List K) : K := l.sum / l.length
def spread (l : List K) : K := (l.map fun x => |x - middle l|).sum

/-- **Every state of a mean absolute deviation tells all the items, up to their order.** Take any state that is brought from one item to the
next, and that the answer is read from. Where it is the same for two lists, the lists have the same items. -/
theorem no_state {S : Type} (state : List K → S) (step : S → K → S) (steps : ∀ l x, state (l ++ [x]) = step (state l) x)
    (answer : S → K × K) (answers : ∀ l, answer (state l) = (middle l, spread l)) {l r : List K} (h : state l = state r) : l.Perm r := by
  have next (x : K) : middle (l ++ [x]) = middle (r ++ [x]) ∧ spread (l ++ [x]) = spread (r ++ [x]) := by
    have := answers (l ++ [x]); rw [steps, h, ← steps, answers] at this
    exact ⟨(congrArg Prod.fst this).symm, (congrArg Prod.snd this).symm⟩
  have pos (l : List K) : (0 : K) < l.length + 1 := by positivity
  have mid (l : List K) (x : K) : middle (l ++ [x]) = (l.sum + x) / (l.length + 1) := by simp [middle]
  have m0 := (next 0).1; have m1 := (next 1).1
  rw [mid, mid, div_eq_div_iff (pos l).ne' (pos r).ne'] at m0 m1
  have len : (l.length : K) = r.length := by linarith
  have sum : l.sum = r.sum := by rw [len] at m0; simpa using mul_right_cancel₀ (pos r).ne' m0
  -- One more item brings the mean anywhere.
  have all (c : K) : (l.map fun x => |x - c|).sum = (r.map fun x => |x - c|).sum := by
    have s := (next (c * (l.length + 1) - l.sum)).2
    have hl : middle (l ++ [c * (l.length + 1) - l.sum]) = c := by rw [mid]; field_simp [(pos l).ne']; ring
    rw [spread, spread, ← (next _).1, hl] at s
    simpa using s
  refine List.perm_iff_count.2 fun a => ?_
  obtain ⟨ε, pos, e⟩ := bend (l ++ r) a
  have count (t : List K) (sub : ∀ x ∈ t, x ∈ l ++ r) : (t.map fun x => |x - (a - ε)|).sum + (t.map fun x => |x - (a + ε)|).sum
      - 2 * (t.map fun x => |x - a|).sum = 2 * ε * t.count a := by
    induction t with
    | nil => simp
    | cons x t ih =>
      have hx := e x (sub x (by simp)); have ih := ih fun y hy => sub y (by simp [hy])
      simp only [List.map_cons, List.sum_cons, List.count_cons, beq_iff_eq]
      split_ifs at hx ⊢ <;> push_cast <;> linarith
  have hl := count l fun x hx => by simp [hx]
  rw [all, all, all, count r fun x hx => by simp [hx]] at hl
  exact_mod_cast mul_left_cancel₀ (by positivity : 2 * ε ≠ 0) hl.symm

end

end NormalForm.Core.Shift
