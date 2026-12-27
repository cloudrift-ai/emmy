import NormalForm.Pieces

/-!
# How many pieces an expression has

A comparison of two lines changes once at most along a range. So an expression whose comparisons all compare lines is a
line between the places where one of them changes. A piece of the coarsest cut that is not the last one passes such a
place, and no two pieces pass the same.
-/

namespace NormalForm

variable {k m : ℕ}

/-- None of the places `S` is inside the `l` numbers from `t` on. A place is the first number after a change. -/
def Clear (S : Finset ℕ) (t l : ℕ) : Prop := ∀ s ∈ S, ¬ (t < s ∧ s < t + l)

theorem Clear.left {S T : Finset ℕ} {t l : ℕ} (h : Clear (S ∪ T) t l) : Clear S t l :=
  fun s hs => h s (Finset.mem_union_left _ hs)

theorem Clear.right {S T : Finset ℕ} {t l : ℕ} (h : Clear (S ∪ T) t l) : Clear T t l :=
  fun s hs => h s (Finset.mem_union_right _ hs)

/-- Each longest piece but the last passes a place of its own. -/
theorem Longest.length_le {F : ℕ → Point m} {S : Finset ℕ} (line : ∀ t l, Clear S t l → LineOn F t l) {n : ℕ} :
    ∀ {ls : List ℕ} {t : ℕ}, Longest F t n ls → ls.length ≤ (S.filter (t < ·)).card + 1
  | [], _, _ => Nat.zero_le _
  | [_], _, _ => Nat.succ_le_succ (Nat.zero_le _)
  | l :: g :: gs, t, h => by
    obtain ⟨pos, -, stop, rest⟩ := longest_cons.1 h
    have sum := rest.sum
    have pos' := (longest_cons.1 rest).1
    rw [List.sum_cons] at sum
    have off := mt (line t (l + 1)) (stop (by omega))
    simp only [Clear, not_forall, not_not] at off
    obtain ⟨s, hs, lt, le⟩ := off
    refine Nat.succ_le_succ ((rest.length_le line).trans (Finset.card_lt_card ⟨fun x hx => ?_, fun sub => ?_⟩))
    · rw [Finset.mem_filter] at hx ⊢
      exact ⟨hx.1, by omega⟩
    · have := (Finset.mem_filter.1 (sub (Finset.mem_filter.2 ⟨hs, lt⟩))).2
      omega

/-! ### One comparison of lines -/

/-- What holds from some number on, once it holds, changes at one place at most. -/
theorem one_turn (p : ℕ → Prop) (up : ∀ x y, x ≤ y → p x → p y) : ∃ s, ∀ t l, Clear {s} t l → ∀ u < l, p (t + u) ↔ p t := by
  classical
  by_cases h : ∃ x, p x
  · refine ⟨Nat.find h, fun t l clear u hu => ⟨fun hp => ?_, up _ _ (Nat.le_add_right ..)⟩⟩
    have := clear _ (Finset.mem_singleton_self _)
    have := Nat.find_min' h hp
    exact up _ _ (by omega) (Nat.find_spec h)
  · exact ⟨0, fun t l _ u _ => ⟨fun hp => absurd ⟨_, hp⟩ h, fun hp => absurd ⟨_, hp⟩ h⟩⟩

/-- An expression that compares nothing and has no quotient and no remainder is one line. -/
theorem one_line : ∀ e : Formula, e.plain = true → e.compares = false →
    e.comparisons = 0 ∧ ∃ a b : ℤ, ∀ x, e.eval x = a * x + b
  | .lit n, _, _ => ⟨rfl, 0, n, fun x => by simp [Formula.eval]⟩
  | .var, _, _ => ⟨rfl, 1, 0, fun x => by simp [Formula.eval]⟩
  | .add e f, h, h' => by
    simp only [Formula.plain, Formula.compares, Bool.and_eq_true, Bool.or_eq_false_iff] at h h'
    obtain ⟨z, a, b, he⟩ := one_line e h.1 h'.1
    obtain ⟨z', a', b', hf⟩ := one_line f h.2 h'.2
    exact ⟨by simp [Formula.comparisons, z, z'], a + a', b + b', fun x => by rw [Formula.eval, he, hf]; ring⟩
  | .sub e f, h, h' => by
    simp only [Formula.plain, Formula.compares, Bool.and_eq_true, Bool.or_eq_false_iff] at h h'
    obtain ⟨z, a, b, he⟩ := one_line e h.1 h'.1
    obtain ⟨z', a', b', hf⟩ := one_line f h.2 h'.2
    exact ⟨by simp [Formula.comparisons, z, z'], a - a', b - b', fun x => by rw [Formula.eval, he, hf]; ring⟩
  | .mul n e, h, h' => by
    obtain ⟨z, a, b, he⟩ := one_line e h h'
    exact ⟨z, n * a, n * b, fun x => by rw [Formula.eval, he]; ring⟩
  | .div _ _, h, _ | .mod _ _, h, _ => by simp [Formula.plain] at h
  | .min _ _, _, h | .max _ _, _, h | .choose _ _ _, _, h => by simp [Formula.compares] at h

/-- A comparison of two lines changes at one place at most. -/
theorem compare_lines {e f : Formula} (he : ∃ a b : ℤ, ∀ x, e.eval x = a * x + b)
    (hf : ∃ a b : ℤ, ∀ x, f.eval x = a * x + b) :
    ∃ s, ∀ t l, Clear {s} t l → ∀ u < l, e.eval (t + u) ≤ f.eval (t + u) ↔ e.eval t ≤ f.eval t := by
  obtain ⟨a, b, he⟩ := he
  obtain ⟨a', b', hf⟩ := hf
  simp only [he, hf]
  obtain le | le := le_total a a'
  · refine one_turn (fun x => a * (x : ℤ) + b ≤ a' * x + b') fun x y hxy h => ?_
    have : (x : ℤ) ≤ y := by exact_mod_cast hxy
    nlinarith
  · obtain ⟨s, h⟩ := one_turn (fun x => a' * (x : ℤ) + b' < a * x + b) fun x y hxy h => by
      have : (x : ℤ) ≤ y := by exact_mod_cast hxy
      nlinarith
    exact ⟨s, fun t l clear u hu => not_iff_not.1 (by simpa only [not_le] using h t l clear u hu)⟩

/-! ### The places where an expression turns -/

/-- `f` is a line on the `l` numbers from `t` on. -/
def LineAt (f : ℕ → ℤ) (t l : ℕ) : Prop := ∃ a : ℤ, ∀ u < l, f (t + u) = f t + u * a

theorem lineAt_of {f : ℕ → ℤ} (h : ∃ a b : ℤ, ∀ x, f x = a * x + b) (t l : ℕ) : LineAt f t l := by
  obtain ⟨a, b, h⟩ := h
  exact ⟨a, fun u _ => by rw [h, h]; push_cast; ring⟩

/-- A choice is a line where its test does not change and both arms are lines. -/
theorem lineAt_choose {p : ℕ → Prop} [DecidablePred p] {f g : ℕ → ℤ} {t l : ℕ} (hp : ∀ u < l, p (t + u) ↔ p t)
    (hf : LineAt f t l) (hg : LineAt g t l) : LineAt (fun x => if p x then f x else g x) t l := by
  by_cases h : p t
  · obtain ⟨a, hf⟩ := hf
    exact ⟨a, fun u hu => by simp only [hp u hu, h, ite_true, hf u hu]⟩
  · obtain ⟨a, hg⟩ := hg
    exact ⟨a, fun u hu => by simp only [hp u hu, h, ite_false, hg u hu]⟩

mutual

theorem formula_turns : ∀ e : Formula, e.plain = true →
    ∃ S : Finset ℕ, S.card ≤ e.comparisons ∧ ∀ t l, Clear S t l → LineAt e.eval t l
  | .lit n, h | .var, h => ⟨∅, Nat.zero_le _, fun t l _ => lineAt_of (one_line _ h rfl).2 t l⟩
  | .add e f, h => by
    simp only [Formula.plain, Bool.and_eq_true] at h
    obtain ⟨S, hS, line⟩ := formula_turns e h.1
    obtain ⟨T, hT, line'⟩ := formula_turns f h.2
    refine ⟨S ∪ T, (Finset.card_union_le S T).trans (Nat.add_le_add hS hT), fun t l clear => ?_⟩
    obtain ⟨a, ha⟩ := line t l clear.left
    obtain ⟨b, hb⟩ := line' t l clear.right
    exact ⟨a + b, fun u hu => by simp only [Formula.eval, ha u hu, hb u hu]; ring⟩
  | .sub e f, h => by
    simp only [Formula.plain, Bool.and_eq_true] at h
    obtain ⟨S, hS, line⟩ := formula_turns e h.1
    obtain ⟨T, hT, line'⟩ := formula_turns f h.2
    refine ⟨S ∪ T, (Finset.card_union_le S T).trans (Nat.add_le_add hS hT), fun t l clear => ?_⟩
    obtain ⟨a, ha⟩ := line t l clear.left
    obtain ⟨b, hb⟩ := line' t l clear.right
    exact ⟨a - b, fun u hu => by simp only [Formula.eval, ha u hu, hb u hu]; ring⟩
  | .mul n e, h => by
    obtain ⟨S, hS, line⟩ := formula_turns e h
    refine ⟨S, hS, fun t l clear => ?_⟩
    obtain ⟨a, ha⟩ := line t l clear
    exact ⟨n * a, fun u hu => by simp only [Formula.eval, ha u hu]; ring⟩
  | .div _ _, h | .mod _ _, h => by simp [Formula.plain] at h
  | .min e f, h => by
    simp only [Formula.plain, Bool.and_eq_true, Bool.not_eq_true'] at h
    obtain ⟨⟨⟨he, hf⟩, he'⟩, hf'⟩ := h
    have he := (one_line e he he').2
    have hf := (one_line f hf hf').2
    obtain ⟨s, hs⟩ := compare_lines he hf
    refine ⟨{s}, by simp [Formula.comparisons], fun t l clear => ?_⟩
    have := lineAt_choose (p := fun x => e.eval x ≤ f.eval x) (hs t l clear) (lineAt_of he t l) (lineAt_of hf t l)
    simpa only [LineAt, Formula.eval, min_def] using this
  | .max e f, h => by
    simp only [Formula.plain, Bool.and_eq_true, Bool.not_eq_true'] at h
    obtain ⟨⟨⟨he, hf⟩, he'⟩, hf'⟩ := h
    have he := (one_line e he he').2
    have hf := (one_line f hf hf').2
    obtain ⟨s, hs⟩ := compare_lines he hf
    refine ⟨{s}, by simp [Formula.comparisons], fun t l clear => ?_⟩
    have := lineAt_choose (p := fun x => e.eval x ≤ f.eval x) (hs t l clear) (lineAt_of hf t l) (lineAt_of he t l)
    simpa only [LineAt, Formula.eval, max_def] using this
  | .choose p e f, h => by
    simp only [Formula.plain, Bool.and_eq_true] at h
    obtain ⟨R, hR, same⟩ := test_turns p h.1.1
    obtain ⟨S, hS, line⟩ := formula_turns e h.1.2
    obtain ⟨T, hT, line'⟩ := formula_turns f h.2
    refine ⟨R ∪ (S ∪ T), (Finset.card_union_le ..).trans
      (Nat.add_le_add hR ((Finset.card_union_le S T).trans (Nat.add_le_add hS hT))), fun t l clear => ?_⟩
    have := lineAt_choose (p := fun x => p.eval x = true) (fun u hu => by rw [same t l clear.left u hu])
      (line t l clear.right.left) (line' t l clear.right.right)
    simpa only [LineAt, Formula.eval] using this

theorem test_turns : ∀ p : Test, p.plain = true →
    ∃ S : Finset ℕ, S.card ≤ p.comparisons ∧ ∀ t l, Clear S t l → ∀ u < l, p.eval (t + u) = p.eval t
  | .le e f, h => by
    simp only [Test.plain, Bool.and_eq_true, Bool.not_eq_true'] at h
    obtain ⟨⟨⟨he, hf⟩, he'⟩, hf'⟩ := h
    obtain ⟨s, hs⟩ := compare_lines (one_line e he he').2 (one_line f hf hf').2
    exact ⟨{s}, by simp [Test.comparisons], fun t l clear u hu => by simp only [Test.eval, hs t l clear u hu]⟩
  | .not p, h => by
    obtain ⟨S, hS, same⟩ := test_turns p h
    exact ⟨S, hS, fun t l clear u hu => by rw [Test.eval, Test.eval, same t l clear u hu]⟩
  | .and p q, h | .or p q, h => by
    simp only [Test.plain, Bool.and_eq_true] at h
    obtain ⟨S, hS, same⟩ := test_turns p h.1
    obtain ⟨T, hT, same'⟩ := test_turns q h.2
    exact ⟨S ∪ T, (Finset.card_union_le S T).trans (Nat.add_le_add hS hT), fun t l clear u hu => by
      rw [Test.eval, Test.eval, same t l clear.left u hu, same' t l clear.right u hu]⟩

end

theorem pieces_of_expressions : Statement.pieces_of_expressions := by
  intro k m f i n plain
  choose S hS line using fun e => formula_turns (f i e) (plain e)
  refine ((longest_coarsest _ n).length_le (S := Finset.univ.biUnion S) fun t l clear => ?_).trans
    (Nat.succ_le_succ ((Finset.card_filter_le _ _).trans (Finset.card_biUnion_le.trans (Finset.sum_le_sum fun e _ => hS e))))
  choose a ha using fun e => line e t l fun s hs => clear s (Finset.mem_biUnion.2 ⟨e, Finset.mem_univ e, hs⟩)
  exact ⟨toLex a, fun u hu => funext fun e => ha e u hu⟩

theorem threshold_pieces : Statement.threshold_pieces := by
  intro n few
  have one (e : Formula) (plain : e.plain = true) (h : e.comparisons ≤ 1) : few e := by
    have := pieces_of_expressions 1 1 (fun _ _ => e) 0 n fun _ => plain
    simp only [Finset.univ_unique, Finset.sum_const, Finset.card_singleton, one_smul] at this
    exact this.trans (Nat.succ_le_succ h)
  refine ⟨fun c => one _ rfl le_rfl, fun c => one _ rfl le_rfl, fun a b c d => one _ rfl le_rfl, fun s t a b h => ?_⟩
  simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true] at h
  obtain ⟨⟨hs, hs'⟩, ⟨ht, ht'⟩, ⟨ha, ha'⟩, hb, hb'⟩ := h
  refine one _ (by simp [Formula.plain, Test.plain, *]) ?_
  simp [Formula.comparisons, Test.comparisons, (one_line s hs hs').1, (one_line t ht ht').1, (one_line a ha ha').1,
    (one_line b hb hb').1]

end NormalForm
