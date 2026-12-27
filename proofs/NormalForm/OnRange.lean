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

/-- A form gives back each value it stores. -/
theorem at_stored (pos : 0 < F.period) (values : F.values = (List.range (F.past + 2 * F.period)).map f) {x : ℕ}
    (hx : x < F.past + 2 * F.period) : F.at_ x = f x := by
  have stored {y : ℕ} (hy : y < F.past + 2 * F.period) : F.values.getD y 0 = f y := by simp [values, List.getD, hy]
  unfold Form.at_
  split
  · exact stored hx
  · rcases lt_or_ge (x - F.past) F.period with lt | ge
    · simpa [Nat.mod_eq_of_lt lt, Nat.div_eq_of_lt lt, show F.past + (x - F.past) = x by omega] using stored hx
    · obtain ⟨y, hy⟩ := Nat.exists_eq_add_of_le' ge
      have lt : y < F.period := by omega
      have here : F.past + y + F.period = x := by omega
      simpa [hy, Nat.mod_eq_of_lt lt, Nat.div_eq_of_lt lt, pos, here] using stored hx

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

/-- A form that fits a range fits a shorter one that holds its stored values. -/
theorem Form.Fits.shorten (h : F.Fits f m) (le : n ≤ m) (inside : F.values.length ≤ n) : F.Fits f n :=
  ⟨h.pos, h.length ▸ inside, h.values, fun x hx => h.gives x (by omega)⟩

/-- The two last values are a line, so a form that stores all of the range fits. -/
theorem fits_all (h : 2 ≤ n) : (Form.storing f n 1).Fits f n := by
  have size : n - 2 * 1 + 2 * 1 = n := by omega
  have values : (Form.storing f n 1).values = (List.range (n - 2 * 1 + 2 * 1)).map f := by rw [size]; rfl
  exact ⟨one_pos, size.le, values, fun x hx => at_stored one_pos values (by simpa [Form.storing, size] using hx)⟩

/-- A form that fits is given by how many values it stores and its period. -/
theorem Form.Fits.eq_storing (h : F.Fits f n) : F = .storing f F.values.length F.period := by
  have := h.values
  rw [h.length]
  obtain ⟨past, period, values⟩ := F
  simp_all [Form.storing]

theorem Form.Shortest.unique (hF : F.Shortest f n) (hG : G.Shortest f n) : F = G := by
  have count := (hF.fewest G hG.fits).antisymm (hG.fewest F hF.fits)
  have period := (hF.period_least G hG.fits count.symm).antisymm (hG.period_least F hF.fits count)
  rw [hF.fits.eq_storing, hG.fits.eq_storing, count, period]

/-! ### The normal form on a range -/

theorem Form.Fits.two_le (h : F.Fits f n) : 2 ≤ F.values.length := by have := h.pos; rw [h.length]; omega

theorem Form.Fits.length_le (h : F.Fits f n) : F.values.length ≤ n := h.length ▸ h.inside

theorem FormOn.shortest (h : FormOn f n F) (hn : n ≠ 1) : F.Shortest f n := h.resolve_left fun h => hn h.1

theorem FormOn.congr (h : FormOn f n F) (same : ∀ x < n, f x = g x) : FormOn g n F := by
  rcases h with ⟨rfl, rfl⟩ | h
  · exact .inl ⟨rfl, by rw [same 0 one_pos]⟩
  · exact .inr (h.congr same)

theorem FormOn.unique (hF : FormOn f n F) (hG : FormOn f n G) : F = G := by
  by_cases hn : n = 1
  · have none {H : Form} (h : H.Shortest f n) : False := by have := h.fits.two_le; have := h.fits.length_le; omega
    exact (hF.resolve_right none).2.trans (hG.resolve_right none).2.symm
  · exact (hF.shortest hn).unique (hG.shortest hn)

theorem range_says : Statement.range_says := by
  rintro f n F (⟨rfl, rfl⟩ | h) x hx
  · obtain rfl : x = 0 := by omega
    simp [Form.constant, Form.at_]
  · exact h.fits.gives x hx

theorem range_unique : Statement.range_unique := fun f g n F G hF hG =>
  ⟨fun same => (hF.congr same).unique hG, fun eq x hx => by
    rw [← range_says f n F hF x hx, eq, range_says g n G hG x hx]⟩

/-- Where some number up to `n` has `p`, the search finds the least that does. -/
theorem firstBelow_finds {p : ℕ → Bool} {k : ℕ} (hk : p k) (le : k ≤ n) :
    p (firstBelow n p) ∧ ∀ m, p m → firstBelow n p ≤ m := by
  rcases le.eq_or_lt with rfl | lt
  · exact firstBelow_least hk
  · unfold firstBelow
    cases found : (List.range n).find? p with
    | none => exact absurd hk (List.find?_eq_none.1 found k (List.mem_range.2 lt))
    | some i =>
      obtain ⟨hi, -, before⟩ := List.find?_range_eq_some.1 found
      exact ⟨hi, fun m hm => not_lt.1 fun lt => by simpa [hm] using before m lt⟩

theorem range_computed : Statement.range_computed := by
  intro f n hn
  unfold formOn
  split
  · exact .inl ⟨by omega, rfl⟩
  · right
    let fits (count period : ℕ) : Bool := 2 * period ≤ count ∧ (Form.storing f count period).Fits f n
    let count := firstBelow n fun count => (List.range count).any (fits count)
    change (Form.storing f count (firstBelow count (fits count))).Shortest f n
    have fits_iff (c p : ℕ) : fits c p ↔ 2 * p ≤ c ∧ (Form.storing f c p).Fits f n := by simp [fits]
    have any_iff (c : ℕ) : (List.range c).any (fits c) ↔ ∃ p < c, fits c p := by simp
    have all : (List.range n).any (fits n) :=
      (any_iff n).2 ⟨1, by omega, (fits_iff ..).2 ⟨by omega, fits_all (by omega)⟩⟩
    obtain ⟨found, fewest⟩ := firstBelow_least (p := fun c => (List.range c).any (fits c)) all
    obtain ⟨p, lt, hp⟩ := (any_iff _).1 found
    obtain ⟨found, least⟩ := firstBelow_finds hp lt.le
    have of_fits {G : Form} (hG : G.Fits f n) : fits G.values.length G.period :=
      (fits_iff ..).2 ⟨by rw [hG.length]; omega, hG.eq_storing ▸ hG⟩
    have length (c p : ℕ) : (Form.storing f c p).values.length = c := by simp [Form.storing]
    refine ⟨((fits_iff ..).1 found).2, fun G hG => ?_, fun G hG same => ?_⟩
    · rw [length]
      have := hG.pos
      have := hG.length
      exact fewest _ ((any_iff _).2 ⟨G.period, by omega, of_fits hG⟩)
    · have := of_fits hG
      rw [same, length] at this
      exact least _ this

theorem range_exists : Statement.range_exists := fun f =>
  ⟨fun F h => by
      have h := (h.shortest (by omega)).fits
      have := h.two_le
      have := h.length_le
      omega,
    fun n hn => ⟨formOn f n, range_computed f n hn, fun _ h => h.unique (range_computed f n hn)⟩⟩

/-! ### Beside the form with no size -/

theorem FormOf.fits (hF : FormOf f F) (hn : F.values.length ≤ n) : F.Fits f n :=
  ⟨hF.straight.pos, hF.length ▸ hn, hF.values, fun x _ => form_says f F hF x⟩

/-- A form on a range stores two values or more, and no more than the range has places where it has two. -/
theorem FormOn.length (h : FormOn f n F) : 2 ≤ F.values.length ∧ F.values.length ≤ max n 2 := by
  rcases h with ⟨rfl, rfl⟩ | h
  · simp [Form.constant]
  · exact ⟨h.fits.two_le, le_max_of_le_left h.fits.length_le⟩

theorem range_grows : Statement.range_grows := by
  intro f n m F G hF hG le
  rcases hF with ⟨rfl, rfl⟩ | hF
  · exact hG.length.1
  · have := hF.fits.two_le
    have := hF.fits.length_le
    have hG := hG.shortest (by omega)
    rcases le_total G.values.length n with short | long
    · exact hF.fewest G (hG.fits.shorten le short)
    · omega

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

theorem range_next : Statement.range_next := by
  intro f n F hF
  refine ⟨fun h => range_says f _ F h n (by omega), fun next => .inr ?_⟩
  have gives (x : ℕ) (hx : x < n + 1) : F.at_ x = f x := by
    rcases Nat.lt_succ_iff_lt_or_eq.1 hx with lt | rfl
    exacts [range_says f n F hF x lt, next]
  rcases hF with ⟨rfl, rfl⟩ | hF
  · have one : f 0 = f 1 := by simpa [Form.constant, Form.at_] using next
    refine ⟨⟨one_pos, le_rfl, by simp [Form.constant, List.range_succ, ← one], gives⟩, fun G hG => hG.two_le,
      fun G hG _ => hG.pos⟩
  · have fits : F.Fits f (n + 1) := ⟨hF.fits.pos, hF.fits.inside.trans n.le_succ, hF.fits.values, gives⟩
    have back {G : Form} (hG : G.Fits f (n + 1)) (le : G.values.length ≤ F.values.length) : G.Fits f n :=
      hG.shorten n.le_succ (le.trans hF.fits.length_le)
    refine ⟨fits, fun G hG => ?_, fun G hG same => hF.period_least G (back hG same.le) same⟩
    by_contra lt
    exact lt (hF.fewest G (back hG (not_le.1 lt).le))

/-! ### Clamps, choices and tests -/

theorem range_choice : Statement.range_choice := fun t a b n h _ =>
  have same (x : ℕ) (hx : x < n) : (Formula.choose t a b).eval x = a.eval x := by simp [Formula.eval, h x hx]
  ⟨fun hF => hF.congr same, fun hF => hF.congr fun x hx => (same x hx).symm⟩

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

theorem range_test : Statement.range_test := by
  intro p n F hF
  have same (q : ℕ → Bool) (x : ℕ) : asInteger p x = asInteger q x ↔ p x = q x := by
    unfold asInteger; cases p x <;> cases q x <;> simp
  have equal (q : ℕ → Bool) (G : Form) (hG : FormOn (asInteger q) n G) : (∀ x < n, p x = q x) ↔ F = G := by
    simpa only [same] using range_unique _ _ n F G hF hG
  refine ⟨?_, equal⟩
  have n0 : n ≠ 0 := by rintro rfl; exact (range_exists _).1 F hF
  refine equal (fun _ => true) (.constant 1) ?_
  by_cases hn : n = 1
  · exact .inl ⟨hn, rfl⟩
  · exact .inr ⟨(form_lit 1).fits (show 2 ≤ n by omega), fun G hG => hG.two_le, fun G hG _ => hG.pos⟩

end NormalForm
