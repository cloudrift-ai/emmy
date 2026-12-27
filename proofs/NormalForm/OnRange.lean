import NormalForm.Range
import NormalForm.Straight

/-!
# An integer function on a fixed range has one normal form

Whether a form fits is read off the values on the range, and some form always fits, so a shortest one is there. That it
settles rests on one fact: a form that fits a long range is a shape of the function at every `x`.
-/

namespace NormalForm

variable {f g : ℕ → ℤ} {n m : ℕ} {F G : Form}

/-! ### What fits -/

theorem Form.Fits.length (h : F.Fits f n) : F.values.length = F.past + 2 * F.period := by simp [h.values]

theorem FormOf.length (h : FormOf f F) : F.values.length = F.past + 2 * F.period := by simp [h.values]

/-- What a form gives is straight from its threshold with its period. -/
theorem straight_at (pos : 0 < F.period) : Straight F.at_ F.past F.period := by
  refine ⟨pos, fun x hx => ?_⟩
  have next (k : ℕ) : x + k * F.period - F.past = x - F.past + k * F.period := by omega
  have h1 := next 1
  rw [one_mul] at h1
  simp only [Form.at_, next, h1, show ¬ x < F.past by omega, show ¬ x + F.period < F.past by omega,
    show ¬ x + 2 * F.period < F.past by omega, ite_false, Nat.add_mod_right, Nat.add_mul_mod_self_right,
    Nat.add_div_right _ pos, Nat.add_mul_div_right _ _ pos]
  push_cast
  ring

/-- Only the values on the range count. -/
theorem Form.Fits.congr (h : F.Fits f n) (same : ∀ x < n, f x = g x) : F.Fits g n where
  pos := h.pos
  inside := h.inside
  values := h.values.trans (List.map_congr_left fun x hx => same x (by have := h.inside; simp at hx; omega))
  gives x hx := (h.gives x hx).trans (same x hx)

theorem Form.Shortest.congr (h : F.Shortest f n) (same : ∀ x < n, f x = g x) : F.Shortest g n :=
  have back (G : Form) (hG : G.Fits g n) : G.Fits f n := hG.congr fun x hx => (same x hx).symm
  ⟨h.fits.congr same, fun G hG => h.fewest G (back G hG), fun G hG => h.period_least G (back G hG)⟩

/-! ### The normal form on a range -/

theorem Form.Fits.two_le (h : F.Fits f n) : 2 ≤ F.values.length := by have := h.pos; rw [h.length]; omega

theorem Form.Fits.length_le (h : F.Fits f n) : F.values.length ≤ n := h.length ▸ h.inside

theorem FormOn.shortest (h : FormOn f n F) (hn : n ≠ 1) : F.Shortest f n := h.resolve_left fun h => hn h.1

theorem FormOn.congr (h : FormOn f n F) (same : ∀ x < n, f x = g x) : FormOn g n F := by
  rcases h with ⟨rfl, rfl⟩ | h
  · exact .inl ⟨rfl, by rw [same 0 one_pos]⟩
  · exact .inr (h.congr same)

theorem range_says : Statement.range_says := by
  rintro f n F (⟨rfl, rfl⟩ | h) x hx
  · obtain rfl : x = 0 := by omega
    simp [Form.constant, Form.at_]
  · exact h.fits.gives x hx

/-! ### Beside the form with no size -/

theorem FormOf.fits (hF : FormOf f F) (hn : F.values.length ≤ n) : F.Fits f n :=
  ⟨hF.straight.pos, hF.length ▸ hn, hF.values, fun x _ => form_says f F hF x⟩

/-- A form on a range stores two values or more, and no more than the range has places where it has two. -/
theorem FormOn.length (h : FormOn f n F) : 2 ≤ F.values.length ∧ F.values.length ≤ max n 2 := by
  rcases h with ⟨rfl, rfl⟩ | h
  · simp [Form.constant]
  · exact ⟨h.fits.two_le, le_max_of_le_left h.fits.length_le⟩

theorem range_shorter : Statement.range_shorter := by
  refine fun f F hF n => ⟨hF.fits, fun G hG => ?_⟩
  have pos := hF.straight.pos
  have size := hF.length
  rcases le_total F.values.length n with short | long
  · exact (hG.shortest (by omega)).fewest F (hF.fits short)
  · have := hG.length
    omega

/-- **A form that fits a long range is a shape of the function at every `x`.** Two steps of its period differ by nothing
over two periods of the function, and that difference is straight itself. -/
theorem Form.Fits.straight (hG : G.Fits f n) (hF : FormOf f F)
    (long : max G.past F.past + 2 * F.period + 2 * G.period ≤ n) : Straight f G.past G.period :=
  hF.straight.by_values hG.pos fun x hx le => by
    rw [← hG.gives x (by omega), ← hG.gives (x + G.period) (by omega), ← hG.gives (x + 2 * G.period) (by omega)]
    exact (straight_at hG.pos).step x le

theorem range_settles : Statement.range_settles := by
  intro f F hF n hn
  have size := hF.length
  have above (G : Form) (hG : G.Fits f n) (le : G.values.length ≤ F.values.length) :
      F.past ≤ G.past ∧ F.period ≤ G.period := by
    have := hG.length
    have ⟨pos, past, period⟩ := (form_shapes f F hF _ _).1 (hG.straight hF (by omega))
    exact ⟨past, Nat.le_of_dvd pos period⟩
  refine .inr ⟨hF.fits (by omega), fun G hG => ?_, fun G hG same => (above G hG same.le).2⟩
  by_contra lt
  have := above G hG (by omega)
  have := hG.length
  omega

/-! ### Clamps, choices and tests -/

theorem range_clamp : Statement.range_clamp := by
  intro c n
  have eval (x : ℕ) : (Formula.var.min (.lit c)).eval x = min (x : ℤ) c := rfl
  constructor
  · intro h
    have two : 2 ≤ n := by
      rcases h with ⟨-, h⟩ | h
      · simp [Form.constant, eval] at h
      · exact h.fits.two_le.trans h.fits.length_le
    refine ⟨two, ?_⟩
    have last := range_says _ _ _ h (n - 1) (by omega)
    rw [form_says _ _ form_var, eval] at last
    simp only [Formula.eval] at last
    omega
  · intro ⟨two, short⟩
    have fits : (⟨0, 1, [0, 1]⟩ : Form).Fits Formula.var.eval n := form_var.fits two
    refine FormOn.congr (f := Formula.var.eval) (.inr ⟨fits, fun G hG => hG.two_le, fun G hG _ => hG.pos⟩) fun x hx => ?_
    rw [eval]
    simp only [Formula.eval]
    omega

end NormalForm
