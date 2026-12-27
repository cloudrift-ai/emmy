import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FinCases
import NormalForm.Flat
import NormalForm.OneToOne

/-!
# A flat sum of parts that fit is its parts

What is said of the parts of a flat sum rests on one cut (`flat_split`): the sum is the weight of `j` times the flat sum of the parts
up to `j`, plus the flat sum of the parts after `j`, which is at least 0 and below that weight.
-/

namespace NormalForm

variable {ι κ κ' : Type} {m n : ℕ}

/-! ### Which trips pass equal arguments -/

theorem together_work : Statement.together_work := fun _ _ _ _ _ _ h =>
  ⟨fun ⟨x, hx, x', hx', ne, same⟩ => ⟨x, hx, x', hx', ne, (h x hx x' hx').1 same⟩,
    fun ⟨x, hx, x', hx', ne, same⟩ => ⟨x, hx, x', hx', ne, (h x hx x' hx').2 same⟩⟩

theorem together_beside : Statement.together_beside := fun _ _ _ _ _ _ _ _ _ _ hg hh x hx x' hx' => by
  simpa only [Sum.forall, Sum.elim_inl, Sum.elim_inr] using and_congr (hg x hx x' hx') (hh x hx x' hx')

theorem together_values : Statement.together_values := fun _ _ _ _ _ h x hx x' hx' =>
  forall_congr' fun k => by rw [h k x hx, h k x' hx']

theorem together_computed : Statement.together_computed := by
  rintro ι κ κ' trips g g' ⟨there, ht⟩ ⟨back, hb⟩ x hx x' hx'
  simp only [← funext_iff]
  exact ⟨fun h => by rw [← ht x hx, ← ht x' hx', h], fun h => by rw [← hb x hx, ← hb x' hx', h]⟩

/-! ### The cut of a flat sum -/

@[to_additive]
theorem prod_two {M : Type} [CommMonoid M] (f : Fin m → M) (j : Fin m) :
    ∏ i, f i = (∏ i, upTo j f i) * ∏ i, after j f i := by
  have key (q : ℕ) (h : j + 1 + q = m) :
      ∏ i, f i = (∏ i : Fin (j + 1), f (i.castLE j.2)) * ∏ i : Fin q, f ⟨j + 1 + i, by omega⟩ := by
    obtain ⟨j, hj⟩ := j
    dsimp only at h
    subst h
    exact Fin.prod_univ_add f
  exact key _ (Nat.add_sub_of_le j.2)

theorem flatWeight_succ (r : Fin (m + 1) → ℕ) (i : Fin m) : flatWeight r i.succ = flatWeight (fun i => r i.succ) i :=
  Fin.prod_Ioi_succ r i

theorem flatWeight_zero (r : Fin (m + 1) → ℕ) : (flatWeight r 0 : ℤ) = ∏ i : Fin m, (r i.succ : ℤ) := by simp [flatWeight]

/-- A flat sum of parts that are all in their ranges is below the product of the ranges. -/
theorem flat_below : ∀ {m : ℕ} (r : Fin m → ℕ) (y : Fin m → ℤ), (∀ i, 0 ≤ y i ∧ y i < r i) →
    0 ≤ flatSum r y ∧ flatSum r y < ∏ i, (r i : ℤ)
  | 0, _, _, _ => by simp [flatSum]
  | _ + 1, r, y, inside => by
    obtain ⟨low, high⟩ := flat_below (fun i => r i.succ) (fun i => y i.succ) fun i => inside i.succ
    obtain ⟨least, most⟩ := inside 0
    rw [flatSum] at low high ⊢
    rw [Fin.sum_univ_succ, Fin.prod_univ_succ, flatWeight_zero]
    simp only [flatWeight_succ]
    constructor <;> nlinarith

theorem flatWeight_eq (r : Fin m → ℕ) (i : Fin m) : flatWeight r i = ∏ k, if i < k then r k else 1 := by
  rw [← Finset.prod_filter]
  exact Finset.prod_congr (by ext; simp) fun _ _ => rfl

theorem weight_cut (r : Fin m → ℕ) (j : Fin m) : flatWeight r j = ∏ i, after j r i := by
  rw [flatWeight_eq, prod_two _ j, Finset.prod_eq_one, one_mul]
  · exact Finset.prod_congr rfl fun i _ => ite_eq_left (Fin.lt_def.2 (by simp only; omega))
  · exact fun i _ => ite_eq_right (by simp only [Fin.lt_def, Fin.val_castLE]; omega)

theorem flat_weights : Statement.flat_weights := by
  refine fun m r j => ⟨fun i => ?_, fun i => ?_⟩
  · have low := prod_two (fun k => if i.castLE j.2 < k then r k else 1) j
    rw [← flatWeight_eq] at low
    rw [upTo, low, weight_cut r j, flatWeight_eq]
    refine congrArg _ (Finset.prod_congr rfl fun k _ => (ite_eq_left ?_).symm)
    simp only [Fin.lt_def, Fin.val_castLE]
    omega
  · have high := prod_two (fun k => if (⟨j + 1 + i, by omega⟩ : Fin m) < k then r k else 1) j
    rw [← flatWeight_eq] at high
    rw [after, high, Finset.prod_eq_one (f := upTo j _), one_mul, flatWeight_eq]
    · exact Finset.prod_congr rfl fun k _ => by simp only [after, Fin.mk_lt_mk, add_lt_add_iff_left, Fin.val_fin_lt]
    · refine fun k _ => ite_eq_right ?_
      simp only [Fin.lt_def, Fin.val_castLE]
      omega

theorem flat_split (r : Fin m → ℕ) (y : Fin m → ℤ) (j : Fin m) :
    flatSum r y = flatWeight r j * flatSum (upTo j r) (upTo j y) + flatSum (after j r) (after j y) := by
  obtain ⟨low, high⟩ := flat_weights m r j
  rw [flatSum, sum_two _ j, flatSum, flatSum, Finset.mul_sum]
  refine congrArg₂ _ (Finset.sum_congr rfl fun i _ => ?_) (Finset.sum_congr rfl fun i _ => ?_)
  · have := low i
    simp only [upTo] at this ⊢
    rw [← this]
    push_cast
    ring
  · rw [high i]; rfl

theorem fits_upTo {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) : Fits (upTo j r) (upTo j y) :=
  fun i hi => h (i.castLE j.2) hi

theorem inside_after {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) (i) :
    0 ≤ after j y i ∧ after j y i < after j r i := h _ (by simp only; omega)

theorem rest_below {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) :
    0 ≤ flatSum (after j r) (after j y) ∧ flatSum (after j r) (after j y) < flatWeight r j := by
  rw [weight_cut]
  push_cast
  exact flat_below _ _ (inside_after h j)

/-! ### Quotients and remainders -/

theorem flat_ends {r : Fin m → ℕ} {y : Fin m → ℤ} (h : Fits r y) (j : Fin m) :
    flatSum r y / flatWeight r j = flatSum (upTo j r) (upTo j y) ∧
      flatSum r y % flatWeight r j = flatSum (after j r) (after j y) :=
  have ⟨low, high⟩ := rest_below h j
  (Int.ediv_emod_unique (low.trans_lt high)).2 ⟨by rw [flat_split r y j, add_comm], low, high⟩

theorem flat_quotient : Statement.flat_quotient := fun _ _ _ j h => ⟨(flat_ends h j).1, fits_upTo h j⟩

theorem flat_remainder : Statement.flat_remainder := fun _ _ _ j h =>
  ⟨(flat_ends h j).2, fun i _ => inside_after h j i⟩

/-- The last weight is 1, and every other holds the last range. -/
theorem flat_last (r : Fin (m + 1) → ℕ) (y : Fin (m + 1) → ℤ) :
    ∃ q, flatSum r y = y (Fin.last m) + r (Fin.last m) * q := by
  have dvd : (r (Fin.last m) : ℤ) ∣ ∑ i : Fin m, (flatWeight r i.castSucc : ℤ) * y i.castSucc :=
    Finset.dvd_sum fun i _ => Dvd.dvd.mul_right
      (Int.natCast_dvd_natCast.2 (Finset.dvd_prod_of_mem r (Finset.mem_Ioi.2 (Fin.castSucc_lt_last i)))) _
  obtain ⟨q, hq⟩ := dvd
  refine ⟨q, ?_⟩
  have one : flatWeight r (Fin.last m) = 1 := by simp [flatWeight, ← Fin.top_eq_last]
  rw [flatSum, Fin.sum_univ_castSucc, hq, one]
  push_cast
  ring

theorem flat_digit : Statement.flat_digit := fun m r y j h low high => by
  rw [(flat_quotient m r y j h).1]
  obtain ⟨q, hq⟩ := flat_last (upTo j r) (upTo j y)
  rw [hq]
  exact (Int.add_mul_emod_self_left ..).trans (Int.emod_eq_of_lt low high)

theorem quotient_of_sum : Statement.quotient_of_sum := fun D a b h =>
  ⟨by rw [add_comm, Int.add_mul_ediv_left _ _ h.ne', add_comm], by rw [add_comm, Int.add_mul_emod_self_left]⟩

/-! ### A flat sum is its parts -/

theorem flat_two : Statement.flat_two := fun D a b a' b' low high low' high' => by
  refine ⟨fun e => ?_, fun ⟨ha, hb⟩ => by rw [ha, hb]⟩
  have pos := low.trans_lt high
  obtain ⟨q, s⟩ := quotient_of_sum D a b pos
  obtain ⟨q', s'⟩ := quotient_of_sum D a' b' pos
  rw [e, q', Int.ediv_eq_zero_of_lt low high, Int.ediv_eq_zero_of_lt low' high'] at q
  rw [e, s', Int.emod_eq_of_lt low high, Int.emod_eq_of_lt low' high'] at s
  exact ⟨by simpa using q.symm, s.symm⟩

theorem flat_parts : Statement.flat_parts := fun m r c y y' h h' => by
  refine ⟨fun e j => ?_, fun e => by rw [funext e]⟩
  have e := add_left_cancel e
  by_cases hj : 0 < (j : ℕ)
  · rw [← flat_digit m r y j h (h j hj).1 (h j hj).2, e, flat_digit m r y' j h' (h' j hj).1 (h' j hj).2]
  · have first (z : Fin m → ℤ) : flatSum (upTo j r) (upTo j z) = z j := by
      obtain ⟨_ | j, hm⟩ := j
      · simp [flatSum, flatWeight, upTo]
        rfl
      · simp at hj
    rw [← first y, ← (flat_quotient m r y j h).1, e, (flat_quotient m r y' j h').1, first y']

theorem work_flat_index : Statement.work_flat_index := by
  rintro κ n r g k b hk ⟨x, hx, x', hx', ne, same⟩
  have fits {z : Fin n → ℕ} (hz : z ∈ tripsOf r) : Fits r fun i => z i := fun i _ => ⟨by simp, by simpa using hz i⟩
  refine ne (funext fun i => Int.ofNat_inj.1 ((flat_parts n r b _ _ (fits hx) (fits hx')).1 ?_ i))
  exact (hk x hx).symm.trans ((same k).trans (hk x' hx'))

theorem flat_two_together : Statement.flat_two_together := fun ι trips D c p q h x hx x' hx' => by
  simpa [Fin.forall_fin_two] using flat_two D (p x) (q x) (p x') (q x') (h x hx).1 (h x hx).2 (h x' hx').1 (h x' hx').2

theorem flat_together : Statement.flat_together := fun ι trips m r c p h x hx x' hx' => by
  simpa using flat_parts m r c (fun j => p j x) (fun j => p j x') (h x hx) (h x' hx')

theorem work_by_parts : Statement.work_by_parts := fun ι κ trips g m r c p h =>
  together_work _ _ _ _ _ _ fun x hx x' hx' => by
    rw [Sigma.forall]
    refine forall_congr' fun k => ?_
    rw [(h k x hx).2, (h k x' hx').2]
    exact flat_parts _ _ _ _ _ (h k x hx).1 (h k x' hx').1

theorem work_parts_by_coordinates : Statement.work_parts_by_coordinates := fun ι κ range g m r c of f h =>
  (work_by_parts ι κ _ g m r c (fun k j x => f k j (x (of k j))) h).trans
    (work_by_coordinates ι _ (fun part : (k : κ) × Fin (m k) => of part.1 part.2) range fun part => f part.1 part.2)

/-! ### A number and its digits -/

theorem number_together : Statement.number_together := fun ι κ trips g N f h one x hx x' hx' => by
  have : (∀ k, g k x = g k x') ↔ N x = N x' := by
    rw [forall_congr' fun k => by rw [h k x hx, h k x' hx']]
    exact ⟨fun e => one ⟨x, hx, rfl⟩ ⟨x', hx', rfl⟩ (funext e), fun e k => by rw [e]⟩
  simpa using this

theorem quotient_together : Statement.quotient_together := fun ι trips N D =>
  number_together ι _ trips _ N ![fun v => v / D, fun v => v % D] (fun k x _ => by fin_cases k <;> rfl)
    fun v _ w _ e => by
      have q : v / D = w / D := congrFun e 0
      have s : v % D = w % D := congrFun e 1
      rw [← Int.mul_ediv_add_emod v D, q, s, Int.mul_ediv_add_emod]

/-- What is below the product of the ranges is the flat sum of the digits, each with its remainder taken. -/
theorem digits_below : ∀ {m : ℕ} (r : Fin m → ℕ) (N : ℤ),
    flatSum r (fun j => N / flatWeight r j % r j) = N % ∏ j, (r j : ℤ)
  | 0, _, _ => by simp [flatSum]
  | m + 1, r, N => by
    have rest := digits_below (fun j => r j.succ) N
    rw [flatSum] at rest ⊢
    rw [Fin.sum_univ_succ, Fin.prod_univ_succ, flatWeight_zero]
    simp only [flatWeight_succ, rest]
    have pos : (0 : ℤ) ≤ ∏ i : Fin m, (r i.succ : ℤ) := Finset.prod_nonneg fun _ _ => Int.natCast_nonneg _
    generalize ∏ i : Fin m, (r i.succ : ℤ) = P at *
    have a := Int.mul_ediv_add_emod N P
    have b := Int.mul_ediv_add_emod (N / P) (r 0)
    have c := Int.mul_ediv_add_emod N (r 0 * P)
    rw [mul_comm (r 0 : ℤ) P, ← Int.ediv_ediv_of_nonneg pos] at c
    rw [mul_comm (r 0 : ℤ) P]
    linear_combination P * b + a - c

theorem digits_sum : Statement.digits_sum := fun m r N pos => by
  refine ⟨fun j hj => ?_, ?_⟩
  · have := Int.natCast_pos.2 (pos j)
    rw [digit, ite_eq_right hj.ne']
    exact ⟨Int.emod_nonneg _ this.ne', Int.emod_lt_of_pos _ this⟩
  · have rest := digits_below (fun j => r j.succ) N
    rw [flatSum] at rest ⊢
    rw [Fin.sum_univ_succ]
    simp only [digit, Fin.val_zero, Fin.val_succ, Nat.succ_ne_zero, ite_true, ite_false, flatWeight_succ, rest, flatWeight_zero]
    exact Int.mul_ediv_add_emod ..

theorem digits_together : Statement.digits_together := fun ι trips N m r pos x _ x' _ => by
  have e := flat_parts _ r 0 _ _ (digits_sum m r (N x) pos).1 (digits_sum m r (N x') pos).1
  rw [(digits_sum m r (N x) pos).2, (digits_sum m r (N x') pos).2] at e
  simpa using e.symm

/-! ### On expressions -/

theorem bounds_hold : Statement.bounds_hold := by
  intro n range e x hx
  induction e using MultiFormula.rec (motive_2 := fun _ => True) with
  | lit c => exact ⟨le_rfl, le_rfl⟩
  | var i => have := hx i; simp only [MultiFormula.bounds, MultiFormula.eval]; omega
  | add a b ha hb => simp only [MultiFormula.bounds, MultiFormula.eval]; omega
  | sub a b ha hb => simp only [MultiFormula.bounds, MultiFormula.eval]; omega
  | mul c a ha =>
    simp only [MultiFormula.bounds, MultiFormula.eval]
    split
    · exact ⟨mul_le_mul_of_nonneg_left ha.1 ‹_›, mul_le_mul_of_nonneg_left ha.2 ‹_›⟩
    · exact ⟨mul_le_mul_of_nonpos_left ha.2 (by omega), mul_le_mul_of_nonpos_left ha.1 (by omega)⟩
  | div a d ha =>
    have pos : (0 : ℤ) < (d : ℕ) := Int.natCast_pos.2 d.pos
    exact ⟨Int.ediv_le_ediv pos ha.1, Int.ediv_le_ediv pos ha.2⟩
  | mod a d _ =>
    have pos : (0 : ℤ) < (d : ℕ) := Int.natCast_pos.2 d.pos
    exact ⟨Int.emod_nonneg _ pos.ne', Int.le_sub_one_of_lt (Int.emod_lt_of_pos _ pos)⟩
  | min a b ha hb => simp only [MultiFormula.bounds, MultiFormula.eval]; omega
  | max a b ha hb => simp only [MultiFormula.bounds, MultiFormula.eval]; omega
  | choose t a b _ ha hb => simp only [MultiFormula.bounds, MultiFormula.eval]; split <;> omega
  | _ => trivial

theorem flat_eval (c : ℤ) (r : Fin m → ℕ) (p : Fin m → MultiFormula n) (x : Fin n → ℕ) :
    (MultiFormula.flat c r p).eval x = c + flatSum r fun j => (p j).eval x := by
  have key (l : List (Fin m)) : (l.foldr (fun j e => MultiFormula.add (.mul (flatWeight r j) (p j)) e) (.lit c)).eval x =
      c + (l.map fun j => (flatWeight r j : ℤ) * (p j).eval x).sum := by
    induction l with
    | nil => simp [MultiFormula.eval]
    | cons j l ih => simp only [List.foldr_cons, MultiFormula.eval, ih, List.map_cons, List.sum_cons]; ring
  rw [MultiFormula.flat, key, flatSum, ← List.ofFn_eq_map, List.sum_ofFn]

theorem written_together : Statement.written_together := fun n m range c r p check => by
  simp only [flat_eval]
  refine flat_together _ _ m r c (fun j x => (p j).eval x) fun x hx j hj => ?_
  have ⟨low, high⟩ := of_decide_eq_true check j hj
  have ⟨least, most⟩ := bounds_hold n range (p j) x hx
  exact ⟨low.trans least, most.trans_lt high⟩

end NormalForm
