import NormalForm.OneBox
import NormalForm.Tightest

/-!
# Sibling loops whose ranges read the loop around them

Two facts carry the file. The rows where a line is at least 1 are a range (`mem_rows`), which gives the rows of a part
that have a trip, its count, and whether two parts meet. And a sum of multiples of the two coordinates is greatest at a
corner (`corner_most`), which gives the ends of a part, whether it is inside another, and most of what the marks need.
-/

namespace NormalForm

open Finset

variable {n m : ℕ}

/-! ### Rows -/

theorem mem_withInner {outer : Finset (Fin n → ℤ)} {lo hi : (Fin n → ℤ) → ℤ} {x : Fin (n + 1) → ℤ} :
    x ∈ withInner outer lo hi ↔
      Fin.init x ∈ outer ∧ lo (Fin.init x) ≤ x (Fin.last n) ∧ x (Fin.last n) < hi (Fin.init x) := by
  simp only [withInner, mem_biUnion, mem_image, mem_Ico]
  constructor
  · rintro ⟨y, hy, j, hj, rfl⟩
    simpa using ⟨hy, hj⟩
  · exact fun ⟨h, hj⟩ => ⟨_, h, _, hj, Fin.snoc_init_self x⟩

theorem mem_rows (e : Line) (r : ℤ × ℤ) (i : ℤ) :
    ((e.rows r).1 ≤ i ∧ i < (e.rows r).2) ↔ (r.1 ≤ i ∧ i < r.2) ∧ 1 ≤ e.at i := by
  unfold Line.rows Line.at
  split_ifs with pos neg one
  · have : -((e.plus - 1) / e.times) ≤ i ↔ 1 ≤ e.times * i + e.plus := by
      rw [neg_le, Int.le_ediv_iff_mul_le pos]
      constructor <;> intro h <;> linarith [mul_comm i e.times]
    simp only [max_le_iff, this]
    tauto
  · have : i < (e.plus - 1) / -e.times + 1 ↔ 1 ≤ e.times * i + e.plus := by
      rw [Int.lt_add_one_iff, Int.le_ediv_iff_mul_le (by omega)]
      constructor <;> intro h <;> linarith [mul_comm i e.times]
    simp only [lt_min_iff, this]
    tauto
  · rw [show e.times = 0 by omega]
    simp [one]
  · rw [show e.times = 0 by omega]
    simp only [zero_mul, zero_add, one, and_false, iff_false]
    omega

theorem less_at (e f : Line) (i : ℤ) : (e.less f).at i = e.at i - f.at i := by
  simp only [Line.less, Line.at]; ring

namespace Stairs

theorem mem_trips {S : Stairs} {x : Fin 2 → ℤ} : x ∈ S.trips ↔ S.Has x := by
  rw [trips, mem_withInner, mem_tripBox]
  simp [Has, Fin.init, Fin.last]

theorem in_rows {S : Stairs} {i : ℤ} :
    (S.rows.1 ≤ i ∧ i < S.rows.2) ↔ S.first ≤ i ∧ i < S.past ∧ S.start.at i < S.stop.at i := by
  rw [rows, mem_rows, length, less_at]; omega

theorem meets_iff (S T : Stairs) : ¬ Disjoint S.trips T.trips ↔ S.Meets T := by
  have key : S.Meets T ↔ ∃ i, ((((((max S.first T.first ≤ i ∧ i < min S.past T.past) ∧ 1 ≤ S.length.at i) ∧
      1 ≤ T.length.at i) ∧ 1 ≤ (S.stop.less T.start).at i) ∧ 1 ≤ (T.stop.less S.start).at i)) := by
    have some (r : ℤ × ℤ) : r.1 < r.2 ↔ ∃ i, r.1 ≤ i ∧ i < r.2 :=
      ⟨fun h => ⟨_, le_rfl, h⟩, fun ⟨i, h⟩ => h.1.trans_lt h.2⟩
    simp only [Meets, some, mem_rows]
  simp only [key, length, less_at, not_disjoint_iff, mem_trips, Has]
  constructor
  · rintro ⟨x, h⟩
    exact ⟨x 0, by omega⟩
  · rintro ⟨i, h⟩
    exact ⟨![i, max (S.start.at i) (T.start.at i)], by simp only [Matrix.cons_val_zero, Matrix.cons_val_one]; omega⟩

/-! ### Corners -/

theorem mem_row {S : Stairs} {i : ℤ} {x : Fin 2 → ℤ} : x ∈ S.row i ↔
    (S.first ≤ i ∧ i < S.past ∧ S.start.at i < S.stop.at i) ∧ (x = ![i, S.start.at i] ∨ x = ![i, S.stop.at i - 1]) := by
  unfold row; split_ifs with h <;> simp [h]

theorem row_has {S : Stairs} {i : ℤ} {x : Fin 2 → ℤ} (h : x ∈ S.row i) : S.Has x := by
  obtain ⟨h, rfl | rfl⟩ := mem_row.1 h <;> simp only [Has, Matrix.cons_val_zero, Matrix.cons_val_one] <;> omega

theorem corner_has {S : Stairs} {x : Fin 2 → ℤ} (h : x ∈ S.corners) : S.Has x :=
  (List.mem_append.1 h).elim row_has row_has

theorem zsmul_anti {G : Type} [AddCommGroup G] [LinearOrder G] [IsOrderedAddMonoid G] {g : G} (h : g ≤ 0) {i j : ℤ}
    (le : i ≤ j) : j • g ≤ i • g := by
  simpa only [smul_neg, neg_le_neg_iff] using zsmul_le_zsmul_left (neg_nonneg.2 h) le

/-- A sum of multiples of the two coordinates is greatest at a corner. -/
theorem corner_most {G : Type} [AddCommGroup G] [LinearOrder G] [IsOrderedAddMonoid G] (A B : G) {S : Stairs}
    {x : Fin 2 → ℤ} (h : S.Has x) : ∃ q ∈ S.corners, x 0 • A + x 1 • B ≤ q 0 • A + q 1 • B := by
  have inside := in_rows.2 ⟨h.1.1, h.1.2, h.2.1.trans_lt h.2.2⟩
  have lo := in_rows.1 (show S.rows.1 ≤ S.rows.1 ∧ S.rows.1 < S.rows.2 by omega)
  have hi := in_rows.1 (show S.rows.1 ≤ S.rows.2 - 1 ∧ S.rows.2 - 1 < S.rows.2 by omega)
  obtain ⟨t, c, side, le⟩ : ∃ t c : ℤ, (∀ i, S.first ≤ i ∧ i < S.past ∧ S.start.at i < S.stop.at i →
      ![i, t * i + c] ∈ S.row i) ∧ x 1 • B ≤ (t * x 0 + c) • B := by
    rcases le_total 0 B with pos | neg
    · exact ⟨S.stop.times, S.stop.plus - 1, fun i hi => mem_row.2 ⟨hi, .inr (by simp [Line.at, add_sub_assoc])⟩,
        zsmul_le_zsmul_left pos (by have := h.2.2; simp only [Line.at] at this; omega)⟩
    · refine ⟨S.start.times, S.start.plus, fun i hi => mem_row.2 ⟨hi, .inl rfl⟩, ?_⟩
      exact zsmul_anti neg (show S.start.times * x 0 + S.start.plus ≤ x 1 from h.2.1)
  have spread (i : ℤ) : i • A + (t * i + c) • B = i • (A + t • B) + c • B := by
    rw [add_smul, smul_add, smul_smul, mul_comm t i, add_assoc]
  have ends (i : ℤ) (h : x 0 • (A + t • B) ≤ i • (A + t • B)) :
      x 0 • A + x 1 • B ≤ i • A + (t * i + c) • B :=
    (add_le_add_right le _).trans (by rw [spread, spread]; exact add_le_add_left h _)
  rcases le_total 0 (A + t • B) with pos | neg
  · exact ⟨_, List.mem_append_right _ (side _ hi), by simpa using ends (S.rows.2 - 1) (zsmul_le_zsmul_left pos (by omega))⟩
  · refine ⟨_, List.mem_append_left _ (side _ lo), by
      simpa using ends S.rows.1 (zsmul_anti neg inside.1)⟩

/-- So a part whose corners are in another is inside it. -/
theorem has_of_corners {S W : Stairs} (h : ∀ q ∈ S.corners, W.Has q) {x : Fin 2 → ℤ} (hx : S.Has x) : W.Has x := by
  obtain ⟨p, hp, le⟩ := corner_most (-1 : ℤ) 0 hx
  obtain ⟨q, hq, le'⟩ := corner_most (1 : ℤ) 0 hx
  obtain ⟨r, hr, le''⟩ := corner_most W.start.times (-1) hx
  obtain ⟨s, hs, le'''⟩ := corner_most (-W.stop.times) 1 hx
  have hp := h p hp
  have hq := h q hq
  have hr := h r hr
  have hs := h s hs
  simp only [Has, Line.at, smul_eq_mul] at *
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith [mul_comm W.start.times (x 0), mul_comm W.start.times (r 0),
    mul_comm W.stop.times (x 0), mul_comm W.stop.times (s 0)]

theorem ends_same {C T : Finset (Fin n → ℤ)} {i : Fin n} (sub : C ⊆ T) (lo : ∀ x ∈ T, ∃ q ∈ C, q i ≤ x i)
    (hi : ∀ x ∈ T, ∃ q ∈ C, x i ≤ q i) : NormalForm.lowest C i = NormalForm.lowest T i ∧
      NormalForm.past C i = NormalForm.past T i := by
  rcases T.eq_empty_or_nonempty with rfl | some
  · rw [subset_empty.1 sub]; exact ⟨rfl, rfl⟩
  · obtain ⟨y, hy⟩ := some
    obtain ⟨z, hz, -⟩ := lo y hy
    have hC : C.Nonempty := ⟨z, hz⟩
    have hT : T.Nonempty := ⟨y, hy⟩
    rw [first_eq hC, first_eq hT, past_eq hC, past_eq hT]
    refine ⟨le_antisymm (le_inf' _ _ fun x hx => ?_) (inf'_mono _ sub hC),
      congrArg (· + 1) (le_antisymm (sup'_mono _ sub hC) (sup'_le _ _ fun x hx => ?_))⟩
    · obtain ⟨q, hq, le⟩ := lo x hx
      exact (inf'_le _ hq).trans le
    · obtain ⟨q, hq, le⟩ := hi x hx
      exact le.trans (le_sup' (· i) hq)

theorem mem_all {parts : List Stairs} {x : Fin 2 → ℤ} : x ∈ together (parts.map trips) ↔ ∃ S ∈ parts, S.Has x := by
  simp [mem_together, mem_trips]

/-- The ends of all the parts are those of their corners. -/
theorem corners_ends (parts : List Stairs) (i : Fin 2) :
    NormalForm.lowest (cornersOf parts) i = NormalForm.lowest (together (parts.map trips)) i ∧
      NormalForm.past (cornersOf parts) i = NormalForm.past (together (parts.map trips)) i := by
  have far (A B : ℤ) {x : Fin 2 → ℤ} (hx : x ∈ together (parts.map trips)) :
      ∃ q ∈ cornersOf parts, x 0 • A + x 1 • B ≤ q 0 • A + q 1 • B := by
    obtain ⟨S, hS, hx⟩ := mem_all.1 hx
    obtain ⟨q, hq, le⟩ := corner_most A B hx
    exact ⟨q, by simpa [cornersOf] using ⟨S, hS, hq⟩, le⟩
  refine ends_same (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · simp only [cornersOf, List.mem_toFinset, List.mem_flatMap] at hx
    obtain ⟨S, hS, hx⟩ := hx
    exact mem_all.2 ⟨S, hS, corner_has hx⟩
  · fin_cases i
    · obtain ⟨q, hq, le⟩ := far (-1) 0 hx
      exact ⟨q, hq, by simpa using le⟩
    · obtain ⟨q, hq, le⟩ := far 0 (-1) hx
      exact ⟨q, hq, by simpa using le⟩
  · fin_cases i
    · obtain ⟨q, hq, le⟩ := far 1 0 hx
      exact ⟨q, hq, by simpa using le⟩
    · obtain ⟨q, hq, le⟩ := far 0 1 hx
      exact ⟨q, hq, by simpa using le⟩

/-- The ends of a row in all the parts. -/
theorem row_ends (parts : List Stairs) (i : ℤ) :
    NormalForm.lowest (rowOf parts i) 1 = NormalForm.lowest ((together (parts.map trips)).filter (· 0 = i)) 1 ∧
      NormalForm.past (rowOf parts i) 1 = NormalForm.past ((together (parts.map trips)).filter (· 0 = i)) 1 := by
  have mem {q : Fin 2 → ℤ} : q ∈ rowOf parts i ↔ ∃ S ∈ parts, q ∈ S.row i := by simp [rowOf]
  refine ends_same (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · obtain ⟨S, hS, hx⟩ := mem.1 hx
    refine mem_filter.2 ⟨mem_all.2 ⟨S, hS, row_has hx⟩, ?_⟩
    obtain ⟨-, rfl | rfl⟩ := mem_row.1 hx <;> rfl
  all_goals
    obtain ⟨hy, rfl⟩ := mem_filter.1 hx
    obtain ⟨S, hS, hx⟩ := mem_all.1 hy
    have some : S.first ≤ x 0 ∧ x 0 < S.past ∧ S.start.at (x 0) < S.stop.at (x 0) :=
      ⟨hx.1.1, hx.1.2, hx.2.1.trans_lt hx.2.2⟩
  · exact ⟨_, mem.2 ⟨S, hS, mem_row.2 ⟨some, .inl rfl⟩⟩, hx.2.1⟩
  · exact ⟨_, mem.2 ⟨S, hS, mem_row.2 ⟨some, .inr rfl⟩⟩, Int.le_sub_one_of_lt hx.2.2⟩

/-! ### The count -/

theorem sum_line (e : Line) (a : ℤ) : ∀ k : ℕ, ∑ i ∈ Ico a (a + k), e.at i =
    e.times * ((a + (a + k) - 1) * (a + k - a) / 2) + e.plus * (a + k - a) := by
  have twice : ∀ k : ℕ, (∑ i ∈ Ico a (a + k), i) * 2 = (a + (a + k) - 1) * (a + k - a) := fun k => by
    induction k with
    | zero => simp
    | succ k ih =>
      have : Ico a (a + (k + 1 : ℕ)) = insert (a + (k : ℤ)) (Ico a (a + k)) := by
        ext i; simp only [mem_insert, mem_Ico]; omega
      rw [this, sum_insert (by simp), add_mul, ih]
      push_cast
      ring
  intro k
  rw [← twice k, Int.mul_ediv_cancel _ two_ne_zero]
  simp only [Line.at, sum_add_distrib, sum_const, Int.card_Ico, nsmul_eq_mul]
  rw [← mul_sum, show a + (k : ℤ) - a = k by ring, Int.toNat_natCast, mul_comm e.plus]

/-- A box of one coordinate is a range. -/
theorem sum_box_one (a b : ℤ) (f : ℤ → ℕ) : ∑ x ∈ tripBox ![a] ![b], f (x 0) = ∑ i ∈ Ico a b, f i :=
  sum_nbij' (· 0) (fun i => ![i]) (fun x hx => by simpa [mem_tripBox] using hx) (fun i hi => by simpa [mem_tripBox] using hi)
    (fun x _ => funext (Fin.forall_fin_one.2 rfl)) (fun _ _ => rfl) fun _ _ => rfl

theorem card_trips (S : Stairs) : S.trips.card = ∑ i ∈ Ico S.first S.past, (S.length.at i).toNat := by
  rw [trips, (inner_count _ _ _ _).1, ← sum_box_one S.first S.past fun i => (S.length.at i).toNat]
  simp only [length, less_at]

theorem count_eq (S : Stairs) : S.count = S.trips.card := by
  have within : ∑ i ∈ Ico S.rows.1 S.rows.2, (S.length.at i).toNat = S.trips.card := by
    rw [card_trips]
    refine sum_subset (fun i hi => ?_) fun i hi out => ?_
    · have := in_rows.1 (mem_Ico.1 hi)
      exact mem_Ico.2 ⟨this.1, this.2.1⟩
    · rw [mem_Ico, in_rows] at out
      rw [mem_Ico] at hi
      rw [length, less_at]
      omega
  rw [← within]
  simp only [count]
  split_ifs with some
  · obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.2 some.le)
    have hk : S.rows.2 = S.rows.1 + k := by omega
    rw [hk, ← sum_line, ← hk, ← Int.toNat_natCast (∑ i ∈ _, _), Nat.cast_sum]
    refine congrArg _ (sum_congr rfl fun i hi => (Int.toNat_of_nonneg ?_).symm)
    have := in_rows.1 (mem_Ico.1 hi)
    rw [length, less_at]
    omega
  · rw [Ico_eq_empty some, sum_empty]

/-! ### The ends -/

theorem first_is {T : Finset (Fin n → ℤ)} {i : Fin n} {v : ℤ} (mem : ∃ x ∈ T, x i = v) (low : ∀ x ∈ T, v ≤ x i) :
    NormalForm.lowest T i = v := by
  obtain ⟨x, hx, rfl⟩ := mem
  rw [first_eq ⟨x, hx⟩]
  exact le_antisymm (inf'_le _ hx) (le_inf' _ _ low)

theorem past_is {T : Finset (Fin n → ℤ)} {i : Fin n} {v : ℤ} (mem : ∃ x ∈ T, x i + 1 = v) (high : ∀ x ∈ T, x i < v) :
    NormalForm.past T i = v := by
  obtain ⟨x, hx, rfl⟩ := mem
  rw [past_eq ⟨x, hx⟩]
  exact congrArg (· + 1) (le_antisymm (sup'_le _ _ fun y hy => Int.lt_add_one_iff.1 (high y hy)) (le_sup' (· i) hx))

theorem rows_iff (S : Stairs) (i : ℤ) : (S.rows.1 ≤ i ∧ i < S.rows.2) ↔ ∃ x ∈ S.trips, x 0 = i := by
  rw [in_rows]
  constructor
  · exact fun h => ⟨![i, S.start.at i], mem_trips.2 (row_has (mem_row.2 ⟨h, .inl rfl⟩)), rfl⟩
  · rintro ⟨x, hx, rfl⟩
    have := mem_trips.1 hx
    exact ⟨this.1.1, this.1.2, this.2.1.trans_lt this.2.2⟩

theorem start_mem {S : Stairs} {i : ℤ} (h : S.rows.1 ≤ i ∧ i < S.rows.2) : ![i, S.start.at i] ∈ S.trips :=
  mem_trips.2 (row_has (mem_row.2 ⟨in_rows.1 h, .inl rfl⟩))

theorem stop_mem {S : Stairs} {i : ℤ} (h : S.rows.1 ≤ i ∧ i < S.rows.2) : ![i, S.stop.at i - 1] ∈ S.trips :=
  mem_trips.2 (row_has (mem_row.2 ⟨in_rows.1 h, .inr rfl⟩))

theorem no_rows {S : Stairs} (none : ¬ S.rows.1 < S.rows.2) : S.trips = ∅ := eq_empty_of_forall_notMem fun x hx => by
  have := (rows_iff S _).2 ⟨x, hx, rfl⟩
  omega

theorem empty_ends (i : Fin n) : NormalForm.lowest ∅ i = 0 ∧ NormalForm.past ∅ i = 0 := by
  simp [NormalForm.lowest, NormalForm.past]

/-- The first and the last row with a trip. -/
theorem outer_ends {S : Stairs} (some : S.rows.1 < S.rows.2) :
    NormalForm.lowest S.trips 0 = S.rows.1 ∧ NormalForm.past S.trips 0 = S.rows.2 :=
  ⟨first_is ⟨_, start_mem ⟨le_rfl, some⟩, rfl⟩ fun x hx => ((rows_iff S _).2 ⟨x, hx, rfl⟩).1,
    past_is ⟨_, start_mem ⟨Int.le_sub_one_of_lt some, sub_one_lt _⟩, sub_add_cancel _ _⟩
      fun x hx => ((rows_iff S _).2 ⟨x, hx, rfl⟩).2⟩

theorem inner_ends {S : Stairs} (some : S.rows.1 < S.rows.2) :
    NormalForm.lowest S.trips 1 = min (S.start.at S.rows.1) (S.start.at (S.rows.2 - 1)) ∧
      NormalForm.past S.trips 1 = max (S.stop.at S.rows.1) (S.stop.at (S.rows.2 - 1)) := by
  have lo : S.rows.1 ≤ S.rows.1 ∧ S.rows.1 < S.rows.2 := ⟨le_rfl, some⟩
  have hi : S.rows.1 ≤ S.rows.2 - 1 ∧ S.rows.2 - 1 < S.rows.2 := by omega
  have far {q : Fin 2 → ℤ} (hq : q ∈ S.corners) : min (S.start.at S.rows.1) (S.start.at (S.rows.2 - 1)) ≤ q 1 ∧
      q 1 < max (S.stop.at S.rows.1) (S.stop.at (S.rows.2 - 1)) := by
    have := in_rows.1 lo
    have := in_rows.1 hi
    rcases List.mem_append.1 hq with hq | hq <;> obtain ⟨-, rfl | rfl⟩ := mem_row.1 hq <;>
      simp only [Matrix.cons_val_one, Matrix.cons_val_fin_one] <;> omega
  constructor
  · refine first_is ?_ fun x hx => ?_
    · rcases min_choice (S.start.at S.rows.1) (S.start.at (S.rows.2 - 1)) with h | h <;> rw [h]
      exacts [⟨_, start_mem lo, rfl⟩, ⟨_, start_mem hi, rfl⟩]
    · obtain ⟨q, hq, le⟩ := corner_most (0 : ℤ) (-1) (mem_trips.1 hx)
      exact (far hq).1.trans (by simpa using le)
  · refine past_is ?_ fun x hx => ?_
    · rcases max_choice (S.stop.at S.rows.1) (S.stop.at (S.rows.2 - 1)) with h | h <;> rw [h]
      exacts [⟨_, stop_mem lo, sub_add_cancel _ _⟩, ⟨_, stop_mem hi, sub_add_cancel _ _⟩]
    · obtain ⟨q, hq, le⟩ := corner_most (0 : ℤ) 1 (mem_trips.1 hx)
      exact lt_of_le_of_lt (by simpa using le) (far hq).2

/-- A line that is not below nought at both ends of a range is not below it in between. -/
theorem line_between {e : Line} {a b i : ℤ} (lo : 0 ≤ e.at a) (hi : 0 ≤ e.at b) (ha : a ≤ i) (hb : i ≤ b) :
    0 ≤ e.at i := by
  unfold Line.at at *
  rcases le_total 0 e.times with h | h <;> nlinarith

theorem never_cross {S : Stairs} (some : S.first < S.past) :
    (∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) ↔
      S.start.at S.first ≤ S.stop.at S.first ∧ S.start.at (S.past - 1) ≤ S.stop.at (S.past - 1) := by
  refine ⟨fun h => ⟨h _ le_rfl some, h _ (by omega) (by omega)⟩, fun ⟨lo, hi⟩ i ha hb => ?_⟩
  have := line_between (e := S.stop.less S.start) (a := S.first) (b := S.past - 1) (i := i)
    (by rw [less_at]; omega) (by rw [less_at]; omega) ha (by omega)
  rw [less_at] at this
  omega

theorem count_whole {S : Stairs} (le : S.first ≤ S.past)
    (h : ∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i) : (S.trips.card : ℤ) =
      S.length.times * ((S.first + S.past - 1) * (S.past - S.first) / 2) + S.length.plus * (S.past - S.first) := by
  obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.2 le)
  have hk : S.past = S.first + k := by omega
  rw [card_trips, Nat.cast_sum, hk, ← sum_line, ← hk]
  refine sum_congr rfl fun i hi => Int.toNat_of_nonneg ?_
  have := h i (mem_Ico.1 hi).1 (mem_Ico.1 hi).2
  rw [length, less_at]
  omega

/-! ### The one part -/

theorem pairwise_iff {parts : List Stairs} :
    parts.Pairwise (fun S T => ¬ S.Meets T) ↔ (parts.map trips).Pairwise Disjoint := by
  simp only [List.pairwise_map, ← meets_iff, not_not]

theorem sum_count (parts : List Stairs) : (parts.map count).sum = countOf (parts.map trips) := by
  simp only [countOf, List.map_map]
  exact congrArg _ (List.map_congr_left fun S _ => count_eq S)

/-- What `around` reads in a row of parts that together are `W`. -/
theorem row_of_whole {parts : List Stairs} {W : Stairs} (h : W.trips = together (parts.map trips)) {i : ℤ}
    (hi : W.rows.1 ≤ i ∧ i < W.rows.2) : NormalForm.lowest (rowOf parts i) 1 = W.start.at i ∧
      NormalForm.past (rowOf parts i) 1 = W.stop.at i := by
  rw [(row_ends parts i).1, (row_ends parts i).2, ← h]
  constructor
  · refine first_is ⟨_, mem_filter.2 ⟨start_mem hi, rfl⟩, rfl⟩ fun x hx => ?_
    obtain ⟨hy, rfl⟩ := mem_filter.1 hx
    exact (mem_trips.1 hy).2.1
  · refine past_is ⟨_, mem_filter.2 ⟨stop_mem hi, rfl⟩, sub_add_cancel _ _⟩ fun x hx => ?_
    obtain ⟨hy, rfl⟩ := mem_filter.1 hx
    exact (mem_trips.1 hy).2.2

theorem through_at (i v w j : ℤ) : (Line.through i v w).at j = (w - v) * (j - i) + v := by
  simp only [Line.through, Line.at]; ring

/-- The rule finds the part that they are together, whenever there is one. -/
theorem around_whole {parts : List Stairs} {W : Stairs} (h : W.trips = together (parts.map trips)) :
    (around parts).trips = W.trips := by
  have outer (i : Fin 2) := corners_ends parts i
  rw [← h] at outer
  by_cases some : W.rows.1 < W.rows.2
  · obtain ⟨a, b⟩ := outer_ends some
    have lo := row_of_whole h ⟨le_rfl, some⟩
    ext x
    rw [mem_trips, mem_trips]
    simp only [Has, around, (outer 0).1, (outer 0).2, a, b, through_at, lo.1, lo.2]
    have inside : ((W.first ≤ x 0 ∧ x 0 < W.past) ∧ W.start.at (x 0) ≤ x 1 ∧ x 1 < W.stop.at (x 0)) ↔
        (W.rows.1 ≤ x 0 ∧ x 0 < W.rows.2) ∧ W.start.at (x 0) ≤ x 1 ∧ x 1 < W.stop.at (x 0) := by
      rw [in_rows]; omega
    rw [inside]
    refine and_congr_right fun hx => ?_
    have same (e : Line) : (e.at (if W.rows.1 + 1 < W.rows.2 then W.rows.1 + 1 else W.rows.1) - e.at W.rows.1) *
        (x 0 - W.rows.1) + e.at W.rows.1 = e.at (x 0) := by
      split_ifs with two
      · simp only [Line.at]; ring
      · rw [show x 0 = W.rows.1 by omega]; ring
    have next := row_of_whole h (i := if W.rows.1 + 1 < W.rows.2 then W.rows.1 + 1 else W.rows.1)
      (by split_ifs <;> omega)
    rw [next.1, next.2, same, same]
  · rw [no_rows some] at outer ⊢
    have a := (outer 0).1.trans (empty_ends 0).1
    have b := (outer 0).2.trans (empty_ends 0).2
    refine eq_empty_of_forall_notMem fun x hx => ?_
    have := (mem_trips.1 hx).1
    simp only [around, a, b] at this
    omega

theorem fill_iff_whole (parts : List Stairs) : Fill parts ↔
    (parts.map trips).Pairwise Disjoint ∧ ∃ W : Stairs, W.trips = together (parts.map trips) := by
  simp only [Fill, pairwise_iff]
  refine and_congr_right fun apart => ⟨fun ⟨inside, count⟩ => ⟨around parts, ?_⟩, fun ⟨W, h⟩ => ?_⟩
  · refine (cover_count _ _ _ (fun part hp => ?_) apart ?_).symm
    · obtain ⟨S, hS, rfl⟩ := List.mem_map.1 hp
      exact fun x hx => mem_trips.2 (has_of_corners (fun q hq => inside q (List.mem_flatMap.2 ⟨S, hS, hq⟩))
        (mem_trips.1 hx))
    · rw [← sum_count, count, count_eq]
  · have whole := around_whole h
    refine ⟨fun x hx => ?_, ?_⟩
    · obtain ⟨S, hS, hx⟩ := List.mem_flatMap.1 hx
      rw [← mem_trips, whole, h]
      exact mem_all.2 ⟨S, hS, corner_has hx⟩
    · rw [sum_count, count_eq, whole, h]
      exact ((cover_count_apart _ _ _ rfl).2.2 apart)

theorem fill_is {parts : List Stairs} (h : Fill parts) : (around parts).trips = together (parts.map trips) := by
  obtain ⟨-, W, hW⟩ := (fill_iff_whole parts).1 h
  rw [around_whole hW, hW]

/-! ### Together a box -/

theorem box_counts (parts : List Stairs) : FillCover (parts.map trips) ↔
    parts.Pairwise (fun S T => ¬ S.Meets T) ∧ (parts.map count).sum =
      ∏ i, (NormalForm.past (cornersOf parts) i - NormalForm.lowest (cornersOf parts) i).toNat := by
  simp only [FillCover, pairwise_iff, sum_count, cover, trip_box_count _ _ _, (corners_ends parts _).1,
    (corners_ends parts _).2]

theorem box_trips (lo hi : Fin 2 → ℤ) :
    (Stairs.mk (lo 0) (hi 0) ⟨0, lo 1⟩ ⟨0, hi 1⟩).trips = tripBox lo hi := by
  ext x
  simp [mem_trips, Has, mem_tripBox, Fin.forall_fin_two, Line.at]

theorem box_fill (parts : List Stairs) : FillCover (parts.map trips) ↔
    Fill parts ∧ (around parts).start.times = 0 ∧ (around parts).stop.times = 0 := by
  constructor
  · intro fill
    have whole := (fill_iff fill.1).2 fill.2
    obtain ⟨W, h, flat⟩ : ∃ W : Stairs, W.trips = together (parts.map trips) ∧ ∀ i j,
        W.start.at i = W.start.at j ∧ W.stop.at i = W.stop.at j :=
      ⟨_, (box_trips _ _).trans whole.symm, by simp [Line.at]⟩
    refine ⟨(fill_iff_whole parts).2 ⟨fill.1, W, h⟩, ?_⟩
    simp only [around, Line.through, sub_eq_zero]
    split_ifs with two
    · rw [(corners_ends parts 0).1, (corners_ends parts 0).2, ← h] at two
      rw [(corners_ends parts 0).1, ← h]
      have some : W.rows.1 < W.rows.2 := by
        by_contra none
        rw [no_rows none, (empty_ends 0).1, (empty_ends 0).2] at two
        omega
      rw [(outer_ends some).1, (outer_ends some).2] at two
      rw [(outer_ends some).1, (row_of_whole h ⟨le_rfl, some⟩).1, (row_of_whole h ⟨le_rfl, some⟩).2,
        (row_of_whole h (i := W.rows.1 + 1) (by omega)).1, (row_of_whole h (i := W.rows.1 + 1) (by omega)).2]
      exact flat _ _
    · exact ⟨rfl, rfl⟩
  · rintro ⟨fill, lo, hi⟩
    have apart := pairwise_iff.1 fill.1
    refine ⟨apart, (fill_iff apart).1 ?_⟩
    have whole := fill_is fill
    have flat : (around parts).trips = tripBox ![(around parts).first, (around parts).start.plus]
        ![(around parts).past, (around parts).stop.plus] := by
      rw [← box_trips]
      ext x
      simp [mem_trips, Has, Line.at, lo, hi]
    rw [cover_only _ _ _ _ (whole.symm.trans flat), ← flat, whole]

/-! ### Two parts that are one -/

theorem end_to_end {S T : Stairs} (meet : S.past = T.first) (start : S.start = T.start) (stop : S.stop = T.stop)
    (hS : S.first ≤ S.past) (hT : T.first ≤ T.past) :
    S.trips ∪ T.trips = (Stairs.mk S.first T.past S.start S.stop).trips := by
  ext x
  simp only [mem_union, mem_trips, Has, ← start, ← stop]
  omega

theorem side_by_side {S T : Stairs} (first : S.first = T.first) (past : S.past = T.past) (meet : S.stop = T.start)
    (hS : ∀ i, S.first ≤ i → i < S.past → S.start.at i ≤ S.stop.at i)
    (hT : ∀ i, T.first ≤ i → i < T.past → T.start.at i ≤ T.stop.at i) :
    S.trips ∪ T.trips = (Stairs.mk S.first S.past S.start T.stop).trips := by
  ext x
  have := hS (x 0)
  have := hT (x 0)
  simp only [mem_union, mem_trips, Has, ← first, ← past, ← meet] at *
  omega

/-! ### Comparisons of two coordinates -/

theorem from_zero {x : Fin (n + 1) → ℤ} : ∀ (loops : List (DifferenceLoop n)) (y : Fin (n + 1) → ℤ), y 0 = 0 →
    Nested loops → x ∈ pointsFrom y loops → x 0 = 0
  | [], y, h, _, hx => by rw [List.mem_singleton.1 hx, h]
  | l :: inner, y, h, nested, hx => by
    obtain ⟨v, -, hx⟩ := List.mem_flatMap.1 hx
    exact from_zero inner _ (by rw [Function.update_of_ne nested.1.symm, h]) nested.2.2.2 hx

theorem nests_meet {loops others : List (DifferenceLoop n)} (h : Nested loops) (h' : Nested others)
    (all : ∀ a, a ≠ 0 → ∃ l ∈ loops, l.coordinate = a) (all' : ∀ a, a ≠ 0 → ∃ l ∈ others, l.coordinate = a) :
    (∃ x, x ∈ pointsFrom 0 loops ∧ x ∈ pointsFrom 0 others) ↔
      ∀ a, 0 ≤ System.closure ((loops ++ others).flatMap DifferenceLoop.range) a a := by
  rw [← solvable_computed]
  refine exists_congr fun x => ?_
  rw [nest_points _ _ h all, nest_points _ _ h' all']
  simp only [System.Solves, List.flatMap_append, List.forall_mem_append]
  tauto

theorem loops_trips {S : Stairs} (lo : S.start.times = 0 ∨ S.start.times = 1)
    (hi : S.stop.times = 0 ∨ S.stop.times = 1) : Nested S.loops ∧ (∀ a, a ≠ 0 → ∃ l ∈ S.loops, l.coordinate = a) ∧
      ∀ x, x ∈ S.trips ↔ (Fin.cons 0 x : Fin 3 → ℤ) ∈ pointsFrom 0 S.loops := by
  have nested : Nested S.loops := by
    rcases lo with lo | lo <;> rcases hi with hi | hi <;> simp [loops, Nested, lo, hi]
  have all : ∀ a, a ≠ 0 → ∃ l ∈ S.loops, l.coordinate = a := by simp [loops, Fin.forall_fin_succ]
  refine ⟨nested, all, fun x => ?_⟩
  rw [nest_points _ _ nested all, mem_trips]
  have one : (Fin.cons 0 x : Fin 3 → ℤ) 1 = x 0 := rfl
  have two : (Fin.cons 0 x : Fin 3 → ℤ) 2 = x 1 := rfl
  rcases lo with lo | lo <;> rcases hi with hi | hi <;>
    simp [loops, System.Solves, DifferenceLoop.range, Difference.Holds, Has, Line.at, lo, hi, one, two] <;> omega

theorem meets_comparisons {S T : Stairs}
    (times : ∀ e ∈ [S.start, S.stop, T.start, T.stop], e.times = 0 ∨ e.times = 1) :
    S.Meets T ↔ ∀ a, 0 ≤ System.closure ((S.loops ++ T.loops).flatMap DifferenceLoop.range) a a := by
  simp only [List.forall_mem_cons] at times
  obtain ⟨a, a', b, b', -⟩ := times
  obtain ⟨nested, all, same⟩ := loops_trips a a'
  obtain ⟨nested', all', same'⟩ := loops_trips b b'
  rw [← meets_iff, not_disjoint_iff, ← nests_meet nested nested' all all']
  simp only [same, same']
  refine ⟨fun ⟨x, h⟩ => ⟨_, h⟩, fun ⟨x, h⟩ => ⟨Fin.tail x, ?_⟩⟩
  have : (Fin.cons 0 (Fin.tail x) : Fin 3 → ℤ) = x := by
    rw [← from_zero _ _ rfl nested h.1, Fin.cons_self_tail]
  rwa [this]

end Stairs

/-! ### The cover row by row -/

theorem mem_rowAt {U : Finset (Fin (n + 1) → ℤ)} {x : Fin n → ℤ} {y : Fin (n + 1) → ℤ} :
    y ∈ rowAt U x ↔ y ∈ U ∧ Fin.init y = x := mem_filter

theorem mem_outer {U : Finset (Fin (n + 1) → ℤ)} {x : Fin n → ℤ} : x ∈ outerTrips U ↔ (rowAt U x).Nonempty := by
  simp [outerTrips, Finset.Nonempty, mem_rowAt]

theorem in_ends {S : Finset (Fin n → ℤ)} {x : Fin n → ℤ} (h : x ∈ S) (i : Fin n) : lowest S i ≤ x i ∧ x i < past S i :=
  mem_tripBox.1 (subset_ends S h) i

theorem subset_row_cover (parts : List (Finset (Fin (n + 1) → ℤ))) : together parts ⊆ rowCover parts := fun x hx =>
  have hx : x ∈ rowAt (together parts) (Fin.init x) := mem_rowAt.2 ⟨hx, rfl⟩
  mem_withInner.2 ⟨mem_outer.2 ⟨x, hx⟩, in_ends hx _⟩

/-- In a row that has a trip, the ends are inside those of the whole. -/
theorem row_cover_subset (parts : List (Finset (Fin (n + 1) → ℤ))) : rowCover parts ⊆ cover parts := fun x hx => by
  obtain ⟨some, lo, hi⟩ := mem_withInner.1 hx
  have some := mem_outer.1 some
  refine mem_tripBox.2 (Fin.lastCases ?_ fun i => ?_)
  · have := ends_le some ((filter_subset _ _).trans (subset_ends (together parts))) (Fin.last n)
    omega
  · obtain ⟨y, hy⟩ := some
    obtain ⟨hy, same⟩ := mem_rowAt.1 hy
    have := in_ends hy i.castSucc
    rwa [show y i.castSucc = x i.castSucc from congrFun same i] at this

theorem row_cover_of {parts : List (Finset (Fin (n + 1) → ℤ))} {outer : Finset (Fin n → ℤ)} {lo hi : (Fin n → ℤ) → ℤ}
    (h : together parts = withInner outer lo hi) : rowCover parts = together parts := by
  refine Subset.antisymm (fun x hx => ?_) (subset_row_cover parts)
  obtain ⟨some, le, lt⟩ := mem_withInner.1 hx
  have some := mem_outer.1 some
  rw [first_eq some] at le
  rw [past_eq some] at lt
  -- the least and the greatest trip of the row are trips of the nest, and so is what is between them
  obtain ⟨y, hy, least⟩ := exists_mem_eq_inf' some (· (Fin.last n))
  obtain ⟨z, hz, most⟩ := exists_mem_eq_sup' some (· (Fin.last n))
  rw [least] at le
  rw [most] at lt
  obtain ⟨hy, sy⟩ := mem_rowAt.1 hy
  obtain ⟨hz, sz⟩ := mem_rowAt.1 hz
  rw [h, mem_withInner] at hy hz ⊢
  rw [sy] at hy
  rw [sz] at hz
  exact ⟨hy.1, by omega, by omega⟩

theorem row_cover_line (parts : List (Finset (Fin 2 → ℤ))) : (∃ W : Stairs, W.trips = rowCover parts) ↔
    ∃ W : Stairs, outerTrips (together parts) = tripBox ![W.first] ![W.past] ∧ ∀ x ∈ outerTrips (together parts),
      lowest (rowAt (together parts) x) 1 = W.start.at (x 0) ∧ past (rowAt (together parts) x) 1 = W.stop.at (x 0) := by
  constructor
  · rintro ⟨W, h⟩
    have row {x : Fin 1 → ℤ} : x ∈ outerTrips (together parts) ↔ W.rows.1 ≤ x 0 ∧ x 0 < W.rows.2 := by
      rw [Stairs.rows_iff, h]
      constructor
      · intro hx
        obtain ⟨y, hy⟩ := mem_outer.1 hx
        obtain ⟨mem, rfl⟩ := mem_rowAt.1 hy
        exact ⟨y, subset_row_cover parts mem, rfl⟩
      · rintro ⟨y, hy, same⟩
        have : Fin.init y = x := funext (Fin.forall_fin_one.2 same)
        exact this ▸ (mem_withInner.1 hy).1
    refine ⟨⟨W.rows.1, W.rows.2, W.start, W.stop⟩, ?_, fun x hx => ?_⟩
    · ext x
      simp [row, mem_tripBox]
    · have inside := row.1 hx
      have some := mem_outer.1 hx
      have lo := (mem_withInner.1 (h ▸ Stairs.start_mem inside)).2.1
      have hi := (mem_withInner.1 (h ▸ Stairs.stop_mem inside)).2.2
      have this (i : ℤ) : (Fin.init ![x 0, i] : Fin 1 → ℤ) = x := funext (Fin.forall_fin_one.2 rfl)
      rw [this] at lo hi
      have within : ∀ y ∈ rowAt (together parts) x, W.start.at (x 0) ≤ y 1 ∧ y 1 < W.stop.at (x 0) := fun y hy => by
        obtain ⟨mem, rfl⟩ := mem_rowAt.1 hy
        exact (Stairs.mem_trips.1 (h ▸ subset_row_cover parts mem)).2
      constructor
      · refine le_antisymm lo ?_
        rw [first_eq some]
        exact le_inf' _ _ fun y hy => (within y hy).1
      · refine le_antisymm ?_ (Int.le_of_sub_one_lt hi)
        rw [past_eq some]
        obtain ⟨z, hz, most⟩ := exists_mem_eq_sup' some (· 1)
        rw [most]
        exact (within z hz).2
  · rintro ⟨W, outer, ends⟩
    refine ⟨W, ?_⟩
    ext x
    rw [Stairs.trips, rowCover, mem_withInner, mem_withInner, ← outer]
    refine and_congr_right fun hx => ?_
    rw [← (ends _ hx).1, ← (ends _ hx).2]
    rfl

/-! ### The marks -/

namespace Stairs

theorem mem_marks {S : Stairs} {x : Fin 2 → ℤ} : x ∈ S.marks ↔
    (∃ i ∈ [S.rows.1, S.rows.1 + 1, S.rows.2 - 2, S.rows.2 - 1], x ∈ S.row i) ∨
      ∃ i ∈ [S.wide.1, S.wide.2 - 1], S.wide.1 < S.wide.2 ∧ (x = ![i, S.start.at i + 1] ∨ x = ![i, S.stop.at i - 2]) := by
  simp only [marks, List.mem_append]
  split_ifs with h <;> simp [h, or_assoc]

theorem in_wide {S : Stairs} {i : ℤ} :
    (S.wide.1 ≤ i ∧ i < S.wide.2) ↔ S.first ≤ i ∧ i < S.past ∧ S.start.at i + 1 < S.stop.at i := by
  have : (Line.mk S.length.times (S.length.plus - 1)).at i = S.stop.at i - S.start.at i - 1 := by
    rw [← less_at]; simp only [Line.at, length]; ring
  rw [wide, mem_rows, this]; omega

theorem mark_has {S : Stairs} {x : Fin 2 → ℤ} (h : x ∈ S.marks) : S.Has x := by
  obtain ⟨i, -, h⟩ | ⟨i, hi, some, h⟩ := mem_marks.1 h
  · exact row_has h
  · have : S.wide.1 ≤ i ∧ i < S.wide.2 := by simp at hi; omega
    have := in_wide.1 this
    obtain rfl | rfl := h <;> simp only [Has, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one] <;> omega

theorem corner_mark {S : Stairs} {x : Fin 2 → ℤ} (h : x ∈ S.corners) : x ∈ S.marks :=
  mem_marks.2 (.inl ((List.mem_append.1 h).elim (fun h => ⟨_, by simp, h⟩) fun h => ⟨_, by simp, h⟩))

/-- The cell of a trip, as a number plus multiples of the two columns. -/
theorem cell_two (P : Place 2 m) (x : Fin 2 → ℤ) : P.cell x = P.corner + (x 0 • P.column 0 + x 1 • P.column 1) := by
  rw [Place.cell, Fin.sum_univ_two]

/-- A walk from a corner: `k` rows along `D`, and `t` trips along `B`. If the corner, the next row and the next
trip of some row on the way are all inside `K` past `c`, then so is the end of the walk. -/
theorem walk (K : Submodule ℤ (Point m)) {c s D B : Point m} {k t w : ℤ} (hk : 0 ≤ k) (ht : 0 ≤ t)
    (hw : 1 ≤ t → 0 ≤ w ∧ w ≤ k) (out : s + k • D + t • B - c ∉ K) :
    s - c ∉ K ∨ (1 ≤ k ∧ s + D - c ∉ K) ∨ 1 ≤ t ∧ s + w • D + B - c ∉ K := by
  by_contra all
  push Not at all
  obtain ⟨corner, row, trip⟩ := all
  have many (j : ℤ) (hj : 0 ≤ j) (le : j ≤ k) : j • D ∈ K := by
    rcases eq_or_lt_of_le hj with rfl | pos
    · simp
    · have := K.sub_mem (row (by omega)) corner
      exact K.smul_mem _ (by convert this using 1; abel)
  have along : t • B ∈ K := by
    rcases eq_or_lt_of_le ht with rfl | pos
    · simp
    · have := K.sub_mem (K.sub_mem (trip (by omega)) corner) (many w (hw (by omega)).1 (hw (by omega)).2)
      exact K.smul_mem _ (by convert this using 1; abel)
  refine out ?_
  convert K.add_mem (K.add_mem corner (many k hk le_rfl)) along using 1
  abel

/-- The marks have a cell outside `K` past `c` that is no greater than a given one. The four cases are the corners. -/
theorem mark_outside (P : Place 2 m) {S : Stairs} (K : Submodule ℤ (Point m)) (c : Point m) {x : Fin 2 → ℤ}
    (h : S.Has x) (out : P.cell x - c ∉ K) : ∃ q ∈ S.marks, P.cell q - c ∉ K ∧ P.cell q ≤ P.cell x := by
  have inside := in_rows.2 ⟨h.1.1, h.1.2, h.2.1.trans_lt h.2.2⟩
  have row {i : ℤ} (hi : i ∈ [S.rows.1, S.rows.1 + 1, S.rows.2 - 2, S.rows.2 - 1]) (h' : S.rows.1 ≤ i ∧ i < S.rows.2) :
      ![i, S.start.at i] ∈ S.marks ∧ ![i, S.stop.at i - 1] ∈ S.marks :=
    ⟨mem_marks.2 (.inl ⟨i, hi, mem_row.2 ⟨in_rows.1 h', .inl rfl⟩⟩),
      mem_marks.2 (.inl ⟨i, hi, mem_row.2 ⟨in_rows.1 h', .inr rfl⟩⟩)⟩
  -- the side of the row that the least trip is on, and the step along the row from there
  obtain ⟨e, σ, unit, up, along, side, next⟩ : ∃ (e : Line) (σ : ℤ), (σ = 1 ∨ σ = -1) ∧ 0 ≤ σ • P.column 1 ∧
      0 ≤ σ * (x 1 - e.at (x 0)) ∧
      (∀ i ∈ [S.rows.1, S.rows.1 + 1, S.rows.2 - 2, S.rows.2 - 1], S.rows.1 ≤ i ∧ i < S.rows.2 →
        ![i, e.at i] ∈ S.marks) ∧
      (1 ≤ σ * (x 1 - e.at (x 0)) → (S.wide.1 ≤ x 0 ∧ x 0 < S.wide.2) ∧
        ∀ i ∈ [S.wide.1, S.wide.2 - 1], ![i, e.at i + σ] ∈ S.marks) := by
    have := h.2
    rcases le_total 0 (P.column 1) with pos | neg
    · refine ⟨S.start, 1, .inl rfl, by simpa using pos, by omega, fun i hi h' => (row hi h').1, fun far => ?_⟩
      have wide := in_wide.2 ⟨h.1.1, h.1.2, by omega⟩
      exact ⟨wide, fun i hi => mem_marks.2 (.inr ⟨i, hi, wide.1.trans_lt wide.2, .inl rfl⟩)⟩
    · have same (i : ℤ) : (Line.mk S.stop.times (S.stop.plus - 1)).at i = S.stop.at i - 1 := by
        simp only [Line.at]; ring
      refine ⟨⟨S.stop.times, S.stop.plus - 1⟩, -1, .inr rfl, by simpa using neg, by rw [same]; omega,
        fun i hi h' => same i ▸ (row hi h').2, fun far => ?_⟩
      rw [same] at far
      have wide := in_wide.2 ⟨h.1.1, h.1.2, by omega⟩
      refine ⟨wide, fun i hi => mem_marks.2 (.inr ⟨i, hi, wide.1.trans_lt wide.2, .inr ?_⟩)⟩
      rw [same, show S.stop.at i - 1 + -1 = S.stop.at i - 2 by ring]
  -- the end of the rows that it is on, and the step from row to row there
  obtain ⟨a, τ, w, unit', up', out', far, near, last, two⟩ : ∃ a τ w : ℤ, (τ = 1 ∨ τ = -1) ∧
      0 ≤ τ • (P.column 0 + e.times • P.column 1) ∧ 0 ≤ τ * (x 0 - a) ∧
      ![a, e.at a] ∈ S.marks ∧ (1 ≤ τ * (x 0 - a) → ![a + τ, e.at (a + τ)] ∈ S.marks) ∧
      w ∈ [S.wide.1, S.wide.2 - 1] ∧ (1 ≤ σ * (x 1 - e.at (x 0)) → 0 ≤ τ * (w - a) ∧ τ * (w - a) ≤ τ * (x 0 - a)) := by
    have wide_in (i : ℤ) (hi : S.wide.1 ≤ i ∧ i < S.wide.2) : S.rows.1 ≤ i ∧ i < S.rows.2 := by
      have := in_wide.1 hi
      exact in_rows.2 ⟨this.1, this.2.1, by omega⟩
    rcases le_total 0 (P.column 0 + e.times • P.column 1) with pos | neg
    · refine ⟨S.rows.1, 1, S.wide.1, .inl rfl, by simpa using pos, by omega, side _ (by simp) (by omega),
        fun far => side _ (by simp) (by omega), by simp, fun far => ?_⟩
      have := (next far).1
      have := wide_in S.wide.1 (by omega)
      omega
    · refine ⟨S.rows.2 - 1, -1, S.wide.2 - 1, .inr rfl, by rw [neg_one_zsmul]; exact neg_nonneg.2 neg, by omega, side _ (by simp) (by omega),
        fun far => side _ (by simp; omega) (by omega), by simp, fun far => ?_⟩
      have := (next far).1
      have := wide_in (S.wide.2 - 1) (by omega)
      omega
  -- the cells along the walk
  have spell (i t : ℤ) : P.cell ![i, e.at i + σ * t] =
      P.cell ![a, e.at a] + (τ * (i - a)) • (τ • (P.column 0 + e.times • P.column 1)) + t • (σ • P.column 1) := by
    simp only [cell_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, Line.at]
    rcases unit' with rfl | rfl <;> module
  have whole := spell (x 0) (σ * (x 1 - e.at (x 0)))
  rw [show e.at (x 0) + σ * (σ * (x 1 - e.at (x 0))) = x 1 by rcases unit with rfl | rfl <;> ring,
    show ![x 0, x 1] = x from (List.ofFn_inj.1 rfl)] at whole
  have grow {k k' t t' : ℤ} (hk : k ≤ k') (ht : t ≤ t') : P.cell ![a, e.at a] +
      k • (τ • (P.column 0 + e.times • P.column 1)) + t • (σ • P.column 1) ≤ P.cell ![a, e.at a] +
        k' • (τ • (P.column 0 + e.times • P.column 1)) + t' • (σ • P.column 1) :=
    add_le_add (add_le_add_right (zsmul_le_zsmul_left up' hk) _) (zsmul_le_zsmul_left up ht)
  rw [whole] at out ⊢
  rcases walk K out' along two out with out | ⟨some, out⟩ | ⟨some, out⟩
  · exact ⟨_, far, out, by simpa using grow out' along⟩
  · have cell := spell (a + τ) 0
    rw [show τ * (a + τ - a) = 1 by rcases unit' with rfl | rfl <;> ring, mul_zero, add_zero, one_smul, zero_smul,
      add_zero] at cell
    exact ⟨_, near some, by rwa [cell], by rw [cell]; simpa using grow some along⟩
  · have cell := spell w 1
    rw [mul_one, one_smul] at cell
    exact ⟨_, (next some).2 w last, by rwa [cell], by rw [cell]; simpa using grow (two some).2 some⟩

theorem marks_enough (P : Place 2 m) (S : Stairs) {cells : List (Point m)}
    (h : ∀ p, p ∈ cells ↔ p ∈ S.trips.image P.cell) : Enough (S.marks.map P.cell) cells := by
  have get {p} (hp : p ∈ cells) : ∃ x, S.Has x ∧ P.cell x = p := by
    simpa only [h, mem_image, mem_trips] using hp
  refine ⟨fun q hq => ?_, fun p hp => ?_, fun K c p hp out => ?_, fun f p hp => ?_⟩
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hq
    exact (h _).2 (mem_image_of_mem _ (mem_trips.2 (mark_has hx)))
  all_goals obtain ⟨x, hx, rfl⟩ := get hp
  · obtain ⟨q, hq, le⟩ := corner_most (-P.column 0) (-P.column 1) hx
    refine ⟨_, List.mem_map_of_mem (corner_mark hq), ?_⟩
    rw [cell_two, cell_two]
    simp only [zsmul_neg, ← neg_add, neg_le_neg_iff] at le
    exact add_le_add_right le _
  · obtain ⟨q, hq, h⟩ := mark_outside P K c hx out
    exact ⟨_, List.mem_map_of_mem hq, h⟩
  · obtain ⟨q, hq, le⟩ := corner_most (f (P.column 0)) (f (P.column 1)) hx
    refine ⟨_, List.mem_map_of_mem (corner_mark hq), ?_⟩
    rw [cell_two, cell_two]
    simpa only [map_add, map_zsmul, add_le_add_iff_left] using le

end Stairs
/-! ### Several maps -/

theorem Enough.of_same {marks cells cells' : List (Point m)} (h : Enough marks cells)
    (same : ∀ p, p ∈ cells' ↔ p ∈ cells) : Enough marks cells' :=
  ⟨fun q hq => (same q).2 (h.sub q hq), fun p hp => h.least p ((same p).1 hp),
    fun K c p hp => h.outside K c p ((same p).1 hp), fun f p hp => h.greatest f p ((same p).1 hp)⟩

theorem marks_enough_too {boxes : List (Box m)} {parts : List (Place 2 m × Stairs)} {cells : List (Point m)}
    (proper : ∀ b ∈ boxes, b.Proper) (all : ∀ p, p ∈ cells ↔ p ∈ together (cellsOf boxes parts)) :
    Enough (marksOf boxes parts) cells := by
  refine Enough.of_same ((marks_enough_all proper).append (.flatMap (cells := fun a => (a.2.trips.image a.1.cell).toList)
    fun a _ => Stairs.marks_enough a.1 a.2 fun p => mem_toList)) fun p => ?_
  rw [all, mem_together]
  simp [cellsOf, or_and_right, exists_or]

/-! ### The statements -/

theorem stairs_rows : Statement.stairs_rows := Stairs.rows_iff

theorem stairs_ends : Statement.stairs_ends := fun _ some =>
  ⟨funext (Fin.forall_fin_two.2 ⟨(Stairs.outer_ends some).1, (Stairs.inner_ends some).1⟩),
    funext (Fin.forall_fin_two.2 ⟨(Stairs.outer_ends some).2, (Stairs.inner_ends some).2⟩)⟩

theorem stairs_count : Statement.stairs_count := fun S => S.count_eq.symm

theorem stairs_never_cross : Statement.stairs_never_cross := fun _ some =>
  ⟨Stairs.never_cross some, Stairs.count_whole some.le⟩

theorem stairs_meet : Statement.stairs_meet := Stairs.meets_iff

theorem nests_meet : Statement.nests_meet := fun _ _ _ => Stairs.nests_meet

theorem stairs_loops : Statement.stairs_loops := fun _ h => Stairs.loops_trips (h _ (by simp)) (h _ (by simp))

theorem stairs_comparisons : Statement.stairs_comparisons := fun _ _ => Stairs.meets_comparisons

theorem stairs_box : Statement.stairs_box := Stairs.box_counts

theorem stairs_fill : Statement.stairs_fill := Stairs.fill_iff_whole

theorem stairs_around : Statement.stairs_around := fun _ _ h => (Stairs.around_whole h).trans h

theorem stairs_fill_box : Statement.stairs_fill_box := Stairs.box_fill

theorem stairs_join : Statement.stairs_join := fun _ _ => ⟨Stairs.end_to_end, Stairs.side_by_side⟩

theorem row_cover_around : Statement.row_cover_around := fun _ parts =>
  ⟨fun _ h => (together_subset.1 (subset_row_cover parts)) _ h, row_cover_subset parts⟩

theorem row_cover_count : Statement.row_cover_count := fun _ parts apart =>
  ⟨fun h => ((cover_count_apart _ _ _ h).2.2 apart),
    cover_count _ _ _ (fun _ h => (together_subset.1 (subset_row_cover parts)) _ h) apart⟩

theorem row_cover_only : Statement.row_cover_only := fun _ _ _ _ _ => row_cover_of

theorem row_cover_stairs : Statement.row_cover_stairs := row_cover_line

theorem shared_loops : Statement.shared_loops := fun _ _ _ _ shared parts some => by
  constructor
  · ext x
    simp only [mem_together, List.mem_map, exists_exists_and_eq_and, mem_product]
    exact ⟨fun ⟨S, hS, h, h'⟩ => ⟨h, S, hS, h'⟩, fun ⟨h, S, hS, h'⟩ => ⟨S, hS, h, h'⟩⟩
  · rw [List.pairwise_map]
    refine List.Pairwise.iff fun {S T} => ?_
    rw [disjoint_product, or_iff_right (by simpa using some.ne_empty)]

theorem stairs_marks : Statement.stairs_marks := fun _ _ _ _ proper all =>
  ⟨(marks_enough_too proper all).nest, (marks_enough_too proper all).reaches (nest_found _).independent⟩

theorem stairs_one_nest : Statement.stairs_one_nest := fun m boxes parts proper ind apart => by
  have count : (together (cellsOf boxes parts)).toList.length =
      (boxes.map Box.count).sum + (parts.map (·.2.count)).sum := by
    rw [length_toList, ← (cover_count_apart _ _ _ rfl).2.2 apart, countOf, cellsOf, List.map_append, List.sum_append,
      List.map_map, List.map_map]
    refine congrArg₂ _ (congrArg _ (List.map_congr_left fun b hb => ?_)) (congrArg _ (List.map_congr_left fun a ha => ?_))
    · obtain ⟨once, length⟩ := box_count m b (proper b hb)
      exact (List.toFinset_card_of_nodup once).trans length
    · exact (card_image_of_injective _ (cell_injective (ind a ha))).trans a.2.count_eq.symm
  have := (marks_enough_too proper fun p => mem_toList).decides (nodup_toList (together (cellsOf boxes parts)))
  rw [count] at this
  simp only [mem_toList] at this
  exact this

end NormalForm
