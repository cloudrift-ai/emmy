import NormalForm.SameCells

/-!
# How a reader is tied to its writer

The writer's trip at the reader's trip 0 gives `c`, and one step along each loop of the reader gives a column of `M`. The
writer stores a cell at one trip alone, so its trip at every other trip of the reader is the sum of these. The ends of a
whole-number sum over a box follow factor by factor.
-/

namespace NormalForm

variable {n k m : ℕ}

open Place

theorem sum_ends : Statement.sum_ends := by
  intro k a r pos
  refine ⟨fun j => ?_, fun j => ?_, fun y hy => ⟨Finset.sum_le_sum fun j _ => ?_, Finset.sum_le_sum fun j _ => ?_⟩⟩
  · have := pos j
    unfold lowTrip
    split <;> omega
  · have := pos j
    unfold highTrip
    split <;> omega
  all_goals
    obtain ⟨h0, h1⟩ := hy j
    first | unfold lowTrip | unfold highTrip
    split <;> nlinarith

/-! ### The tie -/

/-- The cell at a sum of trips, for a trip of the writer that is a whole-number sum of `y`. -/
theorem cell_writerTrip (W : Place n m) (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (y : Fin k → ℤ) :
    W.cell (writerTrip M c y) = W.cell c + ∑ j, y j • ∑ i, M i j • W.column i := by
  have : ∑ i, (∑ j, M i j * y j) • W.column i = ∑ j, y j • ∑ i, M i j • W.column i := by
    simp only [Finset.sum_smul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact (Finset.sum_congr rfl fun i _ => by rw [mul_comm, mul_smul]).trans (Finset.sum_zsmul ..)
  simp only [cell, writerTrip, add_smul, Finset.sum_add_distrib, this]
  abel

/-- The trip with one step along the loop `j`. -/
theorem step_trip {R : Place k m} (pos : ∀ j, 0 < R.range j) {j : Fin k} (h : 2 ≤ R.range j) :
    Pi.single j 1 ∈ R.trips := mem_trips.2 fun l => by
  by_cases e : l = j
  · subst e
    simp only [Pi.single_eq_same]
    omega
  · simpa [e] using pos l

theorem writerTrip_zero (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) : writerTrip M c 0 = c := by
  funext i; simp [writerTrip]

theorem writerTrip_step (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (i : Fin n) (j : Fin k) :
    writerTrip M c (Pi.single j 1) i = M i j + c i := by simp [writerTrip, Pi.single_apply]

theorem cell_step (R : Place k m) (j : Fin k) : R.cell (Pi.single j 1) = R.corner + R.column j := by
  simp [cell, Pi.single_apply, ite_smul]

theorem cell_zero (R : Place k m) : R.cell 0 = R.corner := by simp [cell]

theorem tie_exists : Statement.tie_exists := by
  intro n k m W R hW pos
  refine ⟨fun loads => ?_, fun ⟨M, c, h⟩ y hy => mem_cells.2 ⟨_, h y hy⟩⟩
  have trip (y : Fin k → ℤ) : ∃ x, y ∈ R.trips → x ∈ W.trips ∧ W.cell x = R.cell y := by
    by_cases hy : y ∈ R.trips
    · exact (mem_cells.1 (loads y hy)).imp fun _ h _ => h
    · exact ⟨0, fun h => absurd h hy⟩
  choose at_ h using trip
  have h0 := h 0 (zero_trip pos)
  let M (i : Fin n) (j : Fin k) : ℤ := if 2 ≤ R.range j then at_ (Pi.single j 1) i - at_ 0 i else 0
  -- a column of the reader is the sum of the writer's columns that `M` says
  have column {j} (hj : 2 ≤ R.range j) : ∑ i, M i j • W.column i = R.column j := by
    have h1 := (h _ (step_trip pos hj)).2
    have h2 := h0.2
    rw [cell_step] at h1
    rw [cell_zero] at h2
    simp only [M, hj, ite_true, sub_smul, Finset.sum_sub_distrib]
    rw [cell, ← h2, cell, add_assoc] at h1
    exact sub_eq_iff_eq_add'.2 (add_left_cancel h1)
  refine ⟨M, at_ 0, fun y hy => ?_⟩
  have same : W.cell (writerTrip M (at_ 0) y) = R.cell y := by
    rw [cell_writerTrip, h0.2, cell_zero, cell]
    refine congrArg _ (Finset.sum_congr rfl fun j _ => ?_)
    by_cases hj : 2 ≤ R.range j
    · rw [column hj]
    · rw [trip_zero hy hj, zero_smul, zero_smul]
  -- the writer stores the cell at one trip, and that is this one
  have : writerTrip M (at_ 0) y = at_ y := by
    refine fixed_by_sum hW (fun i hi => ?_) (add_left_cancel (same.trans (h y hy).2.symm))
    have short {x} (hx : x ∈ W.trips) : x i = 0 := trip_zero hx (by omega)
    rw [short (h y hy).1, writerTrip, short h0.1, add_zero]
    refine Finset.sum_eq_zero fun j _ => ?_
    simp only [M]
    split
    · next hj => rw [short (h _ (step_trip pos hj)).1, short h0.1, sub_zero, zero_mul]
    · exact zero_mul _
  exact ⟨this ▸ (h y hy).1, same⟩

theorem tie_unique : Statement.tie_unique := by
  intro n k m W R hW pos M c M' c' h h'
  have same {y} (hy : y ∈ R.trips) : writerTrip M c y = writerTrip M' c' y :=
    place_injective n m W hW (h y hy).1 (h' y hy).1 ((h y hy).2.trans (h' y hy).2.symm)
  have hc : c = c' := by simpa only [writerTrip_zero] using same (zero_trip pos)
  refine ⟨hc, fun i j hj => ?_⟩
  have := congrFun (same (step_trip pos hj)) i
  rw [writerTrip_step, writerTrip_step, hc] at this
  exact add_right_cancel this

/-- The equations say that the writer's cell at `M y + c` is the one the reader loads at `y`. -/
theorem solves_cell {W : Place n m} {R : Place k m} {M c} (h : W.Solves R M c) {y : Fin k → ℤ} (hy : y ∈ R.trips) :
    W.cell (writerTrip M c y) = R.cell y := by
  rw [cell_writerTrip, h.1, cell]
  refine congrArg _ (Finset.sum_congr rfl fun j _ => ?_)
  by_cases hj : 2 ≤ R.range j
  · rw [h.2.1 j hj]
  · rw [trip_zero hy hj, zero_smul, zero_smul]

theorem tie_check : Statement.tie_check := by
  intro n k m W R M c pos
  have ends (i : Fin n) := sum_ends k (M i) R.range pos
  constructor
  · intro h
    have corner := h 0 (zero_trip pos)
    rw [writerTrip_zero, cell_zero] at corner
    refine ⟨⟨corner.2, fun j hj => ?_, fun i hi => ?_⟩, fun i => ⟨?_, ?_⟩⟩
    · have := (h _ (step_trip pos hj)).2
      rw [cell_writerTrip, corner.2, cell_step] at this
      simpa [Pi.single_apply, ite_smul] using add_left_cancel this
    · have hc : c i = 0 := trip_zero corner.1 (by omega)
      refine ⟨hc, fun j hj => ?_⟩
      have := trip_zero (h _ (step_trip pos hj)).1 (i := i) (by omega)
      rwa [writerTrip_step, hc, add_zero] at this
    · exact (mem_trips.1 (h _ (mem_trips.2 (ends i).1)).1 i).1
    · exact (mem_trips.1 (h _ (mem_trips.2 (ends i).2.1)).1 i).2
  · rintro ⟨solves, inside⟩ y hy
    refine ⟨mem_trips.2 fun i => ?_, solves_cell solves hy⟩
    obtain ⟨low, high⟩ := (ends i).2.2 y (mem_trips.1 hy)
    have := inside i
    simp only [writerTrip] at this ⊢
    omega

theorem tie_solved : Statement.tie_solved := by
  intro n k m W R hW M c M' c' ⟨h1, h2, h3⟩ ⟨h1', h2', h3'⟩
  refine ⟨fixed_by_sum hW (fun i hi => ?_) (add_left_cancel (h1.trans h1'.symm)), fun i j hj => ?_⟩
  · rw [(h3 i hi).1, (h3' i hi).1]
  · refine congrFun (fixed_by_sum hW (x := fun i => M i j) (y := fun i => M' i j) (fun i hi => ?_)
      ((h2 j hj).trans (h2' j hj).symm)) i
    rw [(h3 i hi).2 j hj, (h3' i hi).2 j hj]

/-! ### Sharing loops -/

theorem same_loop : Statement.same_loop := by
  intro n k m R M c i j a pos
  constructor
  · intro h
    have hc : c i = a := by simpa [writerTrip] using h 0 (zero_trip pos)
    refine ⟨hc, fun l hl => ?_⟩
    have := h _ (step_trip pos hl)
    rw [writerTrip_step, hc] at this
    rw [add_right_cancel this, Pi.single_apply]
    simp only [eq_comm]
  · rintro ⟨hc, row⟩ y hy
    have term (l : Fin k) : M i l * y l = if l = j then y l else 0 := by
      by_cases hl : 2 ≤ R.range l
      · rw [row l hl, ite_mul, one_mul, zero_mul]
      · simp [trip_zero hy hl]
    simp [writerTrip, hc, term]

theorem tie_dependences : Statement.tie_dependences := by
  intro n k m W R M c hW h s
  simp only [dependences, List.mem_map, Finset.mem_toList, Finset.mem_filter, Finset.mem_product, Prod.exists]
  constructor
  · rintro ⟨x, y, ⟨⟨hx, hy⟩, e⟩, rfl⟩
    -- the writer stores the cell at `x`, and a loop of one trip is at 0 in both
    obtain rfl : x = writerTrip M c y := by
      refine fixed_by_sum hW (fun i hi => ?_) (add_left_cancel (e.trans (solves_cell h hy).symm))
      rw [trip_zero hx (by omega), writerTrip, (h.2.2 i hi).1, add_zero]
      refine (Finset.sum_eq_zero fun j _ => ?_).symm
      by_cases hj : 2 ≤ R.range j
      · rw [(h.2.2 i hi).2 j hj, zero_mul]
      · rw [trip_zero hy hj, mul_zero]
    exact ⟨y, hy, hx, rfl⟩
  · rintro ⟨y, hy, hx, rfl⟩
    exact ⟨_, y, ⟨⟨hx, hy⟩, solves_cell h hy⟩, rfl⟩

/-- Lists that are no greater entry by entry, over the first `d`, are in order there. -/
theorem take_le : ∀ (d : ℕ) (x y : Trip) (hx : d ≤ x.length) (hy : d ≤ y.length),
    (∀ (i : ℕ) (hi : i < d), x[i] ≤ y[i]) → x.take d ≤ y.take d
  | 0, _, _, _, _, _ => by simp
  | d + 1, [], _, hx, _, _ => by simp at hx
  | d + 1, _, [], _, hy, _ => by simp at hy
  | d + 1, a :: x, b :: y, hx, hy, h => by
    rw [List.take_succ_cons, List.take_succ_cons]
    have rest := take_le d x y (by simpa using hx) (by simpa using hy) fun i hi => h (i + 1) (by omega)
    exact not_lt.1 fun lt => (List.cons_lt_cons_iff.1 lt).elim (h 0 (by omega) : a ≤ b).not_gt fun lt => rest.not_gt lt.2

theorem share_back : Statement.share_back := by
  intro n k m W R M c hW h d hn hk back s hs
  obtain ⟨y, hy, -, rfl⟩ := (tie_dependences n k m W R M c hW h s).1 hs
  refine take_le d _ _ (by simpa using hn) (by simpa using hk) fun i hi => ?_
  obtain ⟨a, ha, e⟩ := back ⟨i, hi⟩
  have := e y hy
  simp only [Fin.castLE_mk] at this
  simp only [List.getElem_ofFn, this]
  omega

theorem share_ahead : Statement.share_ahead := by
  rintro n k m W R M c hW h ⟨y, hy, hx⟩ ⟨a, ha, e⟩ legal
  have := legal _ ((tie_dependences _ _ m W R M c hW h _).2 ⟨y, hy, hx, rfl⟩)
  simp only [List.ofFn_succ, List.take_succ_cons, List.take_zero, e y hy] at this
  exact this.not_gt (List.cons_lt_cons_iff.2 (.inl (lt_add_of_pos_right _ ha)))

end NormalForm
