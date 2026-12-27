import NormalForm.Digits
import NormalForm.Split

/-!
# A function of one loop variable in its digits

A straight function with no threshold is its lines, read in the digits of its period. An expression that compares nothing
adds the same number over each period, by recursion on it. Two steps that stay below a bound give their greatest common
divisor, so splitting the table of the trailing digit again ends at one table, whatever the order.
-/

namespace NormalForm

variable {f g : ℕ → ℤ} {L M N m k : ℕ} {s t : ℤ} {F : Form}

/-! ### A line for each value of the trailing digit -/

theorem digit_lines : Statement.digit_lines := by
  refine fun f L => ⟨fun h => ⟨h.pos, fun q r _ => ?_⟩, fun h => ⟨h.pos, fun x _ => ?_⟩⟩
  · rw [show L * q + r = r + q * L by ring, h.many (Nat.zero_le _), Nat.add_comm L r]
  · have line (q : ℕ) := h.line q _ (Nat.mod_lt x h.pos)
    have here := Nat.div_add_mod x L
    generalize x / L = q at *
    generalize x % L = r at *
    subst here
    rw [show L * q + r + 2 * L = L * (q + 2) + r by ring, show L * q + r + L = L * (q + 1) + r by ring, line, line, line]
    push_cast
    ring

theorem digit_lines_at : Statement.digit_lines_at := fun f L h x => by
  rw [← h.line _ _ (Nat.mod_lt x h.pos), Nat.div_add_mod]

/-! ### One slope -/

theorem OneSlope.many (h : OneSlope f L s) (x k : ℕ) : f (x + k * L) = f x + k * s := by
  induction k with
  | zero => simp
  | succ k ih => rw [show x + (k + 1) * L = x + k * L + L by ring, h.step, ih]; push_cast; ring

theorem OneSlope.wider (h : OneSlope f L s) (hL : L ∣ M) (hM : 0 < M) : OneSlope f M ((M / L : ℕ) * s) :=
  ⟨hM, fun x => by rw [← h.many, Nat.div_mul_cancel hL]⟩

theorem OneSlope.straight (h : OneSlope f L s) : Straight f 0 L :=
  ⟨h.pos, fun x _ => by rw [two_mul, ← Nat.add_assoc, h.step, h.step]; ring⟩

theorem digit_table : Statement.digit_table := by
  refine fun f L s => ⟨fun h => ⟨h.pos, fun x => ?_⟩, fun ⟨pos, h⟩ => ⟨pos, fun x => ?_⟩⟩
  · conv_lhs => rw [← Nat.mod_add_div' x L, h.many]
    ring
  · rw [h, h x, Nat.add_div_right x pos, Nat.add_mod_right]
    push_cast
    ring

theorem digit_slopes : Statement.digit_slopes := by
  refine fun f L s => ⟨fun h => ⟨(digit_lines f L).1 h.straight, fun r _ => by rw [Nat.add_comm, h.step]; ring⟩,
    fun ⟨h, same⟩ => (digit_table f L s).2 ⟨h.pos, fun x => ?_⟩⟩
  rw [digit_lines_at f L h x, same _ (Nat.mod_lt x h.pos)]
  ring

/-- Over `n` periods the function adds `n` times its slope, so the quotient by `n` adds the slope. -/
theorem OneSlope.div (h : OneSlope f L s) (n : ℕ+) : OneSlope (fun x => f x / (n : ℕ)) (L * n) s :=
  ⟨Nat.mul_pos h.pos n.pos, fun x => by
    simp only [Nat.mul_comm L, h.many]
    exact Int.add_mul_ediv_left _ _ (by simp)⟩

theorem formula_slope : Statement.formula_slope := by
  intro e
  induction e using Formula.rec (motive_2 := fun _ => True) with
  | lit => exact fun _ => ⟨one_pos, fun _ => by simp [Formula.eval, Formula.slope]⟩
  | var => exact fun _ => ⟨one_pos, fun _ => by simp [Formula.eval, Formula.slope, Formula.shape]⟩
  | add a b ha hb | sub a b ha hb =>
    intro h
    simp only [Formula.compares, Bool.or_eq_false_iff] at h
    have pos := Nat.lcm_pos (ha h.1).pos (hb h.2).pos
    have ha := (ha h.1).wider (Nat.dvd_lcm_left ..) pos
    have hb := (hb h.2).wider (Nat.dvd_lcm_right ..) pos
    exact ⟨pos, fun x => by
      simp only [Formula.eval, Formula.slope, Formula.shape, Shape.join, ha.step, hb.step]; ring⟩
  | mul n a ha => exact fun h => ⟨(ha h).pos, fun x => by
      simp only [Formula.eval, Formula.slope, Formula.shape, (ha h).step]; ring⟩
  | div a n ha => exact fun h => (ha h).div n
  | mod a n ha => exact fun h => ⟨((ha h).div n).pos, fun x => by
      have := ((ha h).div n).step x
      have all := (ha h).many x n
      rw [Nat.mul_comm] at all
      simp only [Formula.eval, Formula.slope, Formula.shape, Int.emod_def]
      rw [this, all]
      ring⟩
  | min | max | choose => intro h; cases h
  | _ => trivial

/-! ### The least split -/

theorem digit_least : Statement.digit_least := fun f F hF L => by
  rw [← digit_lines, form_shapes f F hF, Nat.le_zero]

theorem digit_least_slope : Statement.digit_least_slope := by
  refine fun f F hF L s => ⟨fun h => ?_, fun ⟨pos, hL, s', h, e⟩ => e ▸ h.wider hL pos⟩
  obtain ⟨-, hT, hL⟩ := (form_shapes f F hF 0 L).1 h.straight
  have least : Straight f 0 F.period := Nat.le_zero.1 hT ▸ hF.straight
  obtain ⟨k, rfl⟩ := hL
  have hk : (k : ℤ) ≠ 0 := by have := h.pos; rintro e; simp_all
  -- `k` steps of the least period add `s` from everywhere, so one step adds the same from everywhere.
  have all (x : ℕ) : k * (f (x + F.period) - f x) = s := by
    have := least.many (Nat.zero_le x) k
    rw [Nat.mul_comm k, h.step] at this
    linarith
  refine ⟨h.pos, Nat.dvd_mul_right .., f (0 + F.period) - f 0, ⟨least.pos, fun x => ?_⟩, ?_⟩
  · have := mul_left_cancel₀ hk ((all x).trans (all 0).symm)
    linarith
  · rw [Nat.mul_div_cancel_left _ least.pos, all]

theorem form_line : Statement.form_line := fun c s =>
  ⟨⟨one_pos, fun x _ => by push_cast; ring⟩, fun _ _ h => h.pos, fun _ _ => Nat.zero_le _, by simp [List.range_succ]⟩

theorem digit_none : Statement.digit_none := by
  refine fun f F hF => ⟨fun ⟨c, s, h⟩ => ?_, fun ⟨past, period⟩ => ⟨f 0, f 1 - f 0, fun x => ?_⟩⟩
  · obtain rfl : f = fun x : ℕ => c + s * x := funext h
    simp [hF.unique (form_line c s)]
  · have := (past ▸ period ▸ hF.straight : Straight f 0 1).many le_rfl x
    simp only [mul_one, Nat.zero_add] at this
    rw [this]
    ring

/-! ### On a range -/

/-- The digits are fixed by the number. -/
theorem toDigits_fromDigits {d : Fin 2 → ℕ} (h : d 1 < L) : toDigits L (fromDigits L d) = d := by
  have pos : 0 < L := by omega
  refine funext (Fin.forall_fin_two.2 ⟨?_, ?_⟩)
  · simp [toDigits, fromDigits, Nat.mul_add_div pos, Nat.div_eq_of_lt h]
  · simp [toDigits, fromDigits, Nat.mod_eq_of_lt h]

theorem fromDigits_toDigits (L x : ℕ) : fromDigits L (toDigits L x) = x := by
  simp [toDigits, fromDigits, Nat.div_add_mod]

theorem digit_short : Statement.digit_short := by
  intro L m k hk
  have trailing {d} (h : d ∈ shortLast L m k) : d 1 < L := by rcases h with h | h <;> omega
  refine ⟨fun d h => ?_, fun d h d' h' same => ?_, fun x hx => ⟨toDigits L x, ?_, fromDigits_toDigits L x⟩⟩
  · rcases h with ⟨h0, h1⟩ | ⟨h0, h1⟩
    · have := Nat.mul_le_mul_left L (Nat.succ_le_of_lt h0)
      simp only [fromDigits, Set.mem_Iio, Nat.mul_succ] at *
      omega
    · simp only [fromDigits, Set.mem_Iio, h0]
      omega
  · rw [← toDigits_fromDigits (trailing h), same, toDigits_fromDigits (trailing h')]
  · have hx : x < L * m + k := hx
    have pos : 0 < L := Nat.pos_of_ne_zero (by rintro rfl; omega)
    have here := Nat.div_add_mod x L
    have small := Nat.mod_lt x pos
    rcases lt_trichotomy (x / L) m with lt | eq | gt
    · exact .inl ⟨lt, small⟩
    · exact .inr ⟨eq, show x % L < k by rw [eq] at here; omega⟩
    · have := Nat.mul_le_mul_left L (Nat.succ_le_of_lt gt)
      rw [Nat.mul_succ] at this
      omega

theorem shortLast_zero (L m : ℕ) : shortLast L m 0 = tripsOf ![m, L] := by
  ext d
  simp [shortLast, tripsOf, Fin.forall_fin_two]

theorem digit_box : Statement.digit_box := fun L m =>
  ⟨shortLast_zero L m ▸ digit_short L m 0 (Nat.zero_le L), fun _ h => toDigits_fromDigits (h 1),
    fun x _ => fromDigits_toDigits L x⟩

theorem digit_no_box : Statement.digit_no_box := by
  refine fun L m k hk => ⟨fun ⟨r, h⟩ => ?_, ?_⟩
  · by_contra both
    -- The last place of the first block and the first place of the last one are there, and the corner over both is not.
    have mem (q p : ℕ) : (q < m ∧ p < L) ∨ (q = m ∧ p < k) ↔ q < r 0 ∧ p < r 1 := by
      simpa [shortLast, tripsOf, Fin.forall_fin_two] using Set.ext_iff.1 h ![q, p]
    have first := (mem 0 (L - 1)).1 (.inl (by omega))
    have last := (mem m 0).1 (.inr (by omega))
    have := (mem m (L - 1)).2 ⟨last.1, first.2⟩
    omega
  · rintro (rfl | rfl)
    · refine ⟨![1, k], ?_⟩
      ext d
      simp [shortLast, tripsOf, Fin.forall_fin_two]
    · exact ⟨_, shortLast_zero L m⟩

theorem digit_parts : Statement.digit_parts := fun f L s h m =>
  ⟨Fin.forall_fin_two.2 ⟨by simp, by simp⟩, fun d _ => by
    simp only [fromDigits, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [show L * d 0 + d 1 = d 1 + d 0 * L by ring, h.many]
    ring⟩

theorem digit_splits : Statement.digit_splits := by
  refine fun f L h m hm => ⟨fun ⟨c, p, hp⟩ => ⟨p 0 1 - p 0 0, ?_⟩, fun ⟨s, hs⟩ => ⟨_, _, digit_parts f L s hs m⟩⟩
  refine (digit_slopes f L _).2 ⟨h, fun r hr => ?_⟩
  have at_ (q : ℕ) (hq : q < m) := hp.sum ![q, r] (Fin.forall_fin_two.2 ⟨hq, hr⟩)
  have h0 := at_ 0 (by omega)
  have h1 := at_ 1 (by omega)
  simp [fromDigits, Fin.sum_univ_two] at h0 h1
  rw [h0, h1]
  ring

/-! ### The limits -/

theorem digit_choice : Statement.digit_choice := by
  unfold Statement.digit_choice
  intro e
  have eval (x : ℕ) : e.eval x = if x % 2 = 0 then (x : ℤ) else 0 := by
    change (if decide ((x : ℤ) % 2 ≤ 0) = true then (x : ℤ) else 0) = _
    exact if_congr (by rw [decide_eq_true_eq]; omega) rfl rfl
  have lines : LineByClass e.eval 2 := ⟨two_pos, fun q r hr => by
    simp only [eval]
    obtain rfl | rfl : r = 0 ∨ r = 1 := by omega
    all_goals simp [Nat.add_mod, mul_comm]⟩
  have two (L s) : ¬ OneSlope e.eval L s := fun h => by
    have pos := h.pos
    have even := h.many 0 2
    have odd := h.many 1 2
    simp only [eval, show (0 + 2 * L) % 2 = 0 by omega, show (1 + 2 * L) % 2 = 1 by omega] at even odd
    simp at even odd
    omega
  exact ⟨lines, two, fun m hm h => two _ _ ((digit_splits _ _ lines m hm).1 h).choose_spec⟩

theorem digit_threshold : Statement.digit_threshold := fun c hc L h =>
  hc.ne' ((digit_least _ _ (form_clamp c) L).1 h).2.1

theorem digit_shift : Statement.digit_shift := by
  intro d c hc x
  have pos := d.pos
  have here := Nat.div_add_mod x d
  have small := Nat.mod_lt x pos
  have whole : ((Formula.var.add (.lit c)).div d).eval x = ((x % d + c + d * (x / d) : ℕ) / d : ℕ) := by
    rw [show x % d + c + d * (x / d) = x + c by omega]
    simp [Formula.eval]
  rw [whole, Nat.add_mul_div_left _ _ pos]
  split
  · rw [Nat.div_eq_of_lt (by omega)]; simp
  · rw [Nat.div_eq_of_lt_le (k := 1) (by omega) (by omega)]; push_cast; ring

/-! ### Digits inside digits -/

theorem digit_chain : Statement.digit_chain := by
  intro f k L s h pos x
  induction k with
  | zero => simp
  | succ k ih =>
    have split := h k k.lt_succ_self
    rw [ih fun j hj => h j (hj.trans k.lt_succ_self), Finset.sum_range_succ, add_assoc]
    congr 1
    -- Below `L k`, take `n` steps of `L (k + 1)` from the last digit.
    have hLk : 0 < L k := by have := split.smaller; omega
    have many (n r : ℕ) (hn : r + n * L (k + 1) < L k) : f (r + n * L (k + 1)) = s k * n + f r := by
      induction n with
      | zero => simp
      | succ n ihn =>
        rw [Nat.succ_mul, ← Nat.add_assoc] at hn ⊢
        rw [split.step _ hn, ihn (by omega)]
        push_cast
        ring
    have here := Nat.mod_add_div' (x % L k) (L (k + 1))
    have := many (x % L k / L (k + 1)) (x % L k % L (k + 1)) (by rw [here]; exact Nat.mod_lt _ hLk)
    rwa [here, Nat.mod_mod_of_dvd _ split.divides] at this

/-- **Two steps below a bound give their greatest common divisor,** where the bound holds them both. The longer less the
shorter is a step below a smaller bound, and the shorter one carries the result back up. -/
theorem steps_gcd (size : ℕ) : ∀ {p q n : ℕ} {s t : ℤ}, p + q ≤ size → 0 < p → 0 < q → p + q ≤ n →
    (∀ x, x + p < n → f (x + p) = f x + s) → (∀ x, x + q < n → f (x + q) = f x + t) →
      ∃ u, ∀ x, x + p.gcd q < n → f (x + p.gcd q) = f x + u := by
  induction size with
  | zero => intros; omega
  | succ size ih =>
    intro p q n s t hsize hp hq hn hs ht
    wlog le : p ≤ q generalizing p q s t
    · rw [Nat.gcd_comm]
      exact this (by omega) hq hp (by omega) ht hs (by omega)
    rcases le.eq_or_lt with rfl | lt
    · exact ⟨s, by simpa using hs⟩
    obtain ⟨u, hu⟩ := ih (p := p) (q := q - p) (n := n - p) (s := s) (t := t - s) (by omega) hp (by omega) (by omega)
      (fun x hx => hs x (by omega)) fun x hx => by
        have h1 := hs (x + (q - p)) (by omega)
        rw [show x + (q - p) + p = x + q by omega, ht x (by omega)] at h1
        linarith
    rw [Nat.gcd_sub_self_right le] at hu
    refine ⟨u, fun x hx => ?_⟩
    by_cases low : x + p.gcd q < n - p
    · exact hu x low
    · have small : p.gcd q ≤ q - p := Nat.le_of_dvd (by omega) (Nat.dvd_sub (Nat.gcd_dvd_right ..) (Nat.gcd_dvd_left ..))
      obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le' (show p ≤ x by omega)
      have h1 := hs (y + p.gcd q) (by omega)
      rw [Nat.add_right_comm] at h1
      rw [h1, hs y (by omega), hu y (by omega)]
      ring

/-- A step that divides `M` splits the table below `M`, or is `M`. -/
theorem splits_or_same (hN : N ∣ M) (hM : 0 < M) (h : ∀ x, x + N < M → f (x + N) = f x + s) :
    Relation.ReflGen (fun L M => ∃ s, SplitsTable f L M s) M N := by
  rcases (Nat.le_of_dvd hM hN).eq_or_lt with rfl | lt
  exacts [.refl, .single ⟨s, hN, lt, h⟩]

/-- Two ways to split one table can be brought together again. -/
theorem splits_join (hM : ∃ s, SplitsTable f L M s) (hN : ∃ s, SplitsTable f L N s) :
    ∃ G, Relation.ReflGen (fun L M => ∃ s, SplitsTable f L M s) M G ∧ SplitsDownTo f N G := by
  obtain ⟨s, hM⟩ := hM
  obtain ⟨t, hN⟩ := hN
  have half {K : ℕ} (hK : K ∣ L) (lt : K < L) : 0 < K ∧ 2 * K ≤ L := by
    obtain ⟨c, rfl⟩ := hK
    have : 2 ≤ c := by
      rcases c with _ | _ | c <;> [simp at lt; simp at lt; omega]
    exact ⟨Nat.pos_of_ne_zero (by rintro rfl; simp at lt), by nlinarith⟩
  have := half hM.divides hM.smaller
  have := half hN.divides hN.smaller
  obtain ⟨u, hu⟩ := steps_gcd _ le_rfl (by omega) (by omega) (show M + N ≤ L by omega) hM.step hN.step
  exact ⟨M.gcd N, splits_or_same (Nat.gcd_dvd_left ..) (by omega) fun x hx => hu x (hx.trans hM.smaller),
    (splits_or_same (Nat.gcd_dvd_right ..) (by omega) fun x hx => hu x (hx.trans hN.smaller)).to_reflTransGen⟩

/-- A table that does not split goes down to itself alone. -/
theorem LastTable.stays (h : LastTable f M) (hN : SplitsDownTo f M N) : N = M := by
  rcases hN.cases_head with rfl | ⟨K, ⟨s, hK⟩, -⟩
  exacts [rfl, (h K s hK).elim]

/-- Two ends of one table are one. -/
theorem end_unique (hM : SplitsDownTo f L M) (hN : SplitsDownTo f L N) (lastM : LastTable f M) (lastN : LastTable f N) :
    N = M := by
  obtain ⟨G, hMG, hNG⟩ := Relation.church_rosser (fun _ _ _ => splits_join) hM hN
  rw [← lastM.stays hMG, lastN.stays hNG]

theorem end_exists (f : ℕ → ℤ) (L : ℕ) : ∃ M, SplitsDownTo f L M ∧ LastTable f M := by
  induction L using Nat.strong_induction_on with
  | _ L ih =>
    by_cases last : LastTable f L
    · exact ⟨L, .refl, last⟩
    · simp only [LastTable, not_forall, not_not] at last
      obtain ⟨K, s, hK⟩ := last
      obtain ⟨M, down, last⟩ := ih K hK.smaller
      exact ⟨M, .head ⟨s, hK⟩ down, last⟩

theorem digit_last : Statement.digit_last := by
  rintro f ⟨L, s, hL⟩
  obtain ⟨M, down, last⟩ := end_exists f L
  refine ⟨M, last, fun K t hK => ?_⟩
  -- From `L` and from `K` the table goes down to that of their greatest common divisor.
  obtain ⟨u, hu⟩ := steps_gcd _ le_rfl hL.pos hK.pos (le_refl (L + K)) (fun x _ => hL.step x) fun x _ => hK.step x
  have fromL : SplitsDownTo f L (L.gcd K) :=
    (splits_or_same (Nat.gcd_dvd_left ..) hL.pos fun x hx => hu x (by omega)).to_reflTransGen
  have fromK : SplitsDownTo f K (L.gcd K) :=
    (splits_or_same (Nat.gcd_dvd_right ..) hK.pos fun x hx => hu x (by omega)).to_reflTransGen
  obtain ⟨N, downN, lastN⟩ := end_exists f (L.gcd K)
  obtain rfl := end_unique down (fromL.trans downN) last lastN
  exact ⟨fromK.trans downN, fun N' h' last' => end_unique (fromK.trans downN) h' last last'⟩

/-- Whether a table splits is a question about its values. -/
instance (f : ℕ → ℤ) (L M : ℕ) (s : ℤ) : Decidable (SplitsTable f L M s) :=
  decidable_of_iff (M ∣ L ∧ M < L ∧ ∀ x < L, x + M < L → f (x + M) = f x + s)
    ⟨fun ⟨divides, smaller, step⟩ => ⟨divides, smaller, fun x hx => step x (by omega) hx⟩,
      fun h => ⟨h.divides, h.smaller, fun x _ => h.step x⟩⟩

/-- The slope can only be what the step from 0 adds. -/
instance (f : ℕ → ℤ) (L : ℕ) : Decidable (LastTable f L) :=
  decidable_of_iff (∀ M < L, ¬ SplitsTable f L M (f M - f 0)) ⟨fun h M s hs => by
    have := hs.step 0 (by have := hs.smaller; omega)
    rw [Nat.zero_add] at this
    exact h M hs.smaller (by rwa [this, add_sub_cancel_left]), fun h M _ => h M _⟩

end NormalForm
