import NormalForm.OneToOne
import NormalForm.Pieces
import NormalForm.Tied

/-!
# Repeated work, ties and shared loops of a bent place, piece by piece

A trip of the whole is a trip of one piece with the same cell (`bent_trips`), so what is asked of all trips, or of two of
them, is asked of the pieces. A tie to a piece counts the trips from the first one of the piece, and `ownStart` writes it
in the coordinates of the whole.
-/

namespace NormalForm

variable {n k m : ℕ}

open Place

/-- A trip of the whole, as a trip of its piece. -/
theorem in_piece {B : Bent n m} {cut : Fin n → List ℕ} (h : B.Cut cut) {x : Fin n → ℤ} (hx : x ∈ B.trips) :
    ∃ p ∈ piecesOf cut, x - first p ∈ (B.piece p).trips ∧ (B.piece p).cell (x - first p) = B.cell x := by
  obtain ⟨p, ⟨hp, hp'⟩, -⟩ := (bent_trips n m B cut h).1 x hx
  exact ⟨p, hp, hp', by rw [← ((bent_trips n m B cut h).2 p hp _ hp').2, sub_add_cancel]⟩

/-! ### Repeated work -/

/-- Repeated work of a cell, on trips of whole numbers. -/
theorem repeats_iff {r : Fin n → ℕ} {cell : (Fin n → ℤ) → Point m} : WorkRepeats (tripsOf r) (entries cell) ↔
    ∃ x y : Fin n → ℤ, (∀ i, 0 ≤ x i ∧ x i < r i) ∧ (∀ i, 0 ≤ y i ∧ y i < r i) ∧ x ≠ y ∧ cell x = cell y := by
  constructor
  · rintro ⟨x, hx, y, hy, ne, same⟩
    exact ⟨fun i => x i, fun i => y i, fun i => ⟨Int.natCast_nonneg _, Int.ofNat_lt.2 (hx i)⟩,
      fun i => ⟨Int.natCast_nonneg _, Int.ofNat_lt.2 (hy i)⟩, fun e => ne (funext fun i => Int.ofNat_inj.1 (congrFun e i)),
      funext same⟩
  · rintro ⟨x, y, hx, hy, ne, same⟩
    have cast {z : Fin n → ℤ} (hz : ∀ i, 0 ≤ z i ∧ z i < r i) : (fun i => ((z i).toNat : ℤ)) = z :=
      funext fun i => Int.toNat_of_nonneg (hz i).1
    refine ⟨fun i => (x i).toNat, fun i => ?_, fun i => (y i).toNat, fun i => ?_, fun e => ne ?_, fun e => ?_⟩
    · have := hx i; dsimp only; omega
    · have := hy i; dsimp only; omega
    · rw [← cast hx, ← cast hy]
      exact funext fun i => congrArg Nat.cast (congrFun e i)
    · simp only [entries, cast hx, cast hy, same]

instance (r : Fin n → ℕ) (cell : (Fin n → ℤ) → Point m) : Decidable (WorkRepeats (tripsOf r) (entries cell)) :=
  let trips := Fintype.piFinset fun i => Finset.Ico 0 (r i : ℤ)
  decidable_of_iff (∃ x ∈ trips, ∃ y ∈ trips, x ≠ y ∧ cell x = cell y) <| by
    simp only [repeats_iff, trips, Fintype.mem_piFinset, Finset.mem_Ico]
    exact ⟨fun ⟨x, hx, y, hy, h⟩ => ⟨x, y, hx, hy, h⟩, fun ⟨x, y, hx, hy, h⟩ => ⟨x, hx, y, hy, h⟩⟩

theorem bent_repeats : Statement.bent_repeats := by
  intro n m B cut h
  have back := (bent_trips n m B cut h).2
  simp only [repeats_iff]
  constructor
  · rintro ⟨x, y, hx, hy, ne, same⟩
    obtain ⟨p, hp, hx', ex⟩ := in_piece h (mem_bent.2 hx)
    obtain ⟨q, hq, hy', ey⟩ := in_piece h (mem_bent.2 hy)
    by_cases e : p = q
    · subst e
      exact .inl ⟨p, hp, _, _, mem_trips.1 hx', mem_trips.1 hy', fun e => ne (sub_left_injective e), by rw [ex, ey, same]⟩
    · exact .inr ⟨p, hp, q, hq, e, Finset.not_disjoint_iff.2 ⟨_, mem_cells.2 ⟨_, hx', ex⟩, mem_cells.2 ⟨_, hy', by
        rw [ey, same]⟩⟩⟩
  · rintro (⟨p, hp, x, y, hx, hy, ne, same⟩ | ⟨p, hp, q, hq, ne, meet⟩)
    · obtain ⟨hx', ex⟩ := back p hp x (mem_trips.2 hx)
      obtain ⟨hy', ey⟩ := back p hp y (mem_trips.2 hy)
      exact ⟨_, _, mem_bent.1 hx', mem_bent.1 hy', fun e => ne (add_right_cancel e), by rw [ex, ey, same]⟩
    · obtain ⟨c, hc, hc'⟩ := Finset.not_disjoint_iff.1 meet
      obtain ⟨x, hx, ex⟩ := mem_cells.1 hc
      obtain ⟨y, hy, ey⟩ := mem_cells.1 hc'
      obtain ⟨hx', ex'⟩ := back p hp x hx
      obtain ⟨hy', ey'⟩ := back q hq y hy
      refine ⟨_, _, mem_bent.1 hx', mem_bent.1 hy', fun e => ne ?_, by rw [ex', ey', ex, ey]⟩
      refine ((bent_trips n m B cut h).1 _ hx').unique ⟨hp, by rwa [add_sub_cancel_right]⟩ ⟨hq, ?_⟩
      rwa [e, add_sub_cancel_right]

/-- An entry of a sum of points. -/
theorem entry_sum (d : Fin n → ℤ) (v : Fin n → Point m) (e : Fin m) :
    ofLex (∑ i, d i • v i) e = ∑ i, d i * ofLex (v i) e :=
  (Finset.sum_apply e Finset.univ fun i => ofLex (d i • v i)).trans rfl

theorem place_repeats : Statement.place_repeats := by
  intro n m P
  have := work_of_sums (Fin n) (Fin m) P.range (ofLex P.corner) fun e i => ofLex (P.column i) e
  have args : entries P.cell = fun e x => ofLex P.corner e + ∑ i, ofLex (P.column i) e * (x i : ℤ) := by
    funext e x
    refine congrArg (ofLex P.corner e + ·) ((entry_sum _ _ e).trans ?_)
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [args, this]
  refine exists_congr fun d => and_congr_right fun _ => and_congr_right fun _ => ?_
  constructor
  · exact fun h => funext fun e => (entry_sum d _ e).trans ((Finset.sum_congr rfl fun i _ => mul_comm _ _).trans (h e))
  · exact fun h e => (Finset.sum_congr rfl fun i _ => mul_comm _ _).trans ((entry_sum d _ e).symm.trans (congrFun h e))

/-- The cell with the loop `j` apart. -/
theorem cell_apart (P : Place n m) (j : Fin n) (x : Fin n → ℤ) :
    P.cell x = P.corner + x j • P.column j + ∑ i ∈ Finset.univ.erase j, x i • P.column i := by
  rw [cell, ← Finset.add_sum_erase _ _ (Finset.mem_univ j), add_assoc]

theorem pieces_meet : Statement.pieces_meet := by
  intro n m P Q j same
  have others (y : Fin n → ℤ) : ∑ i ∈ Finset.univ.erase j, y i • Q.column i = ∑ i ∈ Finset.univ.erase j, y i • P.column i :=
    Finset.sum_congr rfl fun i hi => by rw [(same i (Finset.ne_of_mem_erase hi)).2]
  have step {d : Fin n → ℤ} (hd : d j = 0) : ∑ i, d i • P.column i = ∑ i ∈ Finset.univ.erase j, d i • P.column i := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), hd, zero_smul, zero_add]
  rw [Finset.not_disjoint_iff]
  constructor
  · rintro ⟨c, hc, hc'⟩
    obtain ⟨x, hx, rfl⟩ := mem_cells.1 hc
    obtain ⟨y, hy, e⟩ := mem_cells.1 hc'
    have hx := mem_trips.1 hx
    have hy := mem_trips.1 hy
    refine ⟨(x j).toNat, by have := hx j; omega, (y j).toNat, by have := hy j; omega,
      fun i => if i = j then 0 else x i - y i, by simp, fun i hi => ?_, ?_⟩
    · have := hx i
      have := hy i
      rw [← (same i hi).1] at this
      simp only [hi, ite_false, abs_lt]
      omega
    · rw [step (by simp), Int.toNat_of_nonneg (hx j).1, Int.toNat_of_nonneg (hy j).1]
      rw [Finset.sum_congr rfl fun i hi => by rw [ite_eq_right (Finset.ne_of_mem_erase hi), sub_smul], Finset.sum_sub_distrib]
      rw [cell_apart P j, cell_apart Q j, others] at e
      rw [← add_sub_assoc, ← e, add_sub_cancel_right]
  · rintro ⟨u, hu, v, hv, d, hd, short, e⟩
    refine ⟨P.cell fun i => if i = j then u else (d i).toNat, mem_cells.2 ⟨_, mem_trips.2 fun i => ?_, rfl⟩,
      mem_cells.2 ⟨fun i => if i = j then v else (-d i).toNat, mem_trips.2 fun i => ?_, ?_⟩⟩
    · by_cases hi : i = j
      · subst hi; simpa using hu
      · have := abs_lt.1 (short i hi)
        simp only [hi, ite_false]
        omega
    · by_cases hi : i = j
      · subst hi; simpa using hv
      · have := abs_lt.1 (short i hi)
        rw [(same i hi).1] at this
        simp only [hi, ite_false]
        omega
    · rw [cell_apart P j, cell_apart Q j, others]
      simp only [ite_true]
      rw [← e, step hd, add_assoc _ (∑ i ∈ _, _), ← Finset.sum_add_distrib]
      refine congrArg _ (Finset.sum_congr rfl fun i hi => ?_)
      simp only [Finset.ne_of_mem_erase hi, ite_false]
      rw [← add_smul]
      congr 1
      omega

theorem pieces_meet_alone : Statement.pieces_meet_alone := by
  intro n m P Q j same pos alone
  rw [pieces_meet n m P Q j same]
  refine exists_congr fun u => and_congr_right fun _ => exists_congr fun v => and_congr_right fun _ => ?_
  constructor
  · rintro ⟨d, hd, -, e⟩
    funext l
    obtain none | ⟨h1, h2, h3⟩ := alone l
    · have := congrFun e l
      have zero : ofLex (∑ i, d i • P.column i) l = 0 := by
        rw [entry_sum]
        refine Finset.sum_eq_zero fun i _ => ?_
        by_cases hi : i = j
        · rw [hi, hd, zero_mul]
        · exact mul_eq_zero_of_right _ (none i hi)
      exact ((add_zero _).symm.trans (congrArg _ zero.symm)).trans this
    · change P.corner l + u * P.column j l = Q.corner l + v * Q.column j l
      rw [h1, h2, h3, mul_zero, mul_zero]
  · exact fun e => ⟨0, rfl, fun i hi => by simpa using pos i hi, by simpa using e⟩

/-! ### The tie -/

theorem bent_tie : Statement.bent_tie := by
  intro n k m W R cut hW h
  have tie {p} (hp : p ∈ piecesOf cut) := tie_exists n k m W (R.piece p) hW fun j => piece_pos (h j).pos (mem_pieces.1 hp j)
  constructor
  · intro loads p hp
    refine (tie hp).1 fun y hy => ?_
    obtain ⟨hy', e⟩ := (bent_trips k m R cut h).2 p hp y hy
    exact e ▸ loads _ hy'
  · intro ties y hy
    obtain ⟨p, hp, hy', e⟩ := in_piece h hy
    exact e ▸ (tie hp).2 (ties p hp) _ hy'

/-- The tie of a piece, at a trip in the coordinates of the whole. -/
theorem writerTrip_own (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (p : Fin k → ℕ × ℕ) (y : Fin k → ℤ) :
    writerTrip M (ownStart M c p) y = writerTrip M c (y - first p) := by
  funext i
  simp only [writerTrip, ownStart, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  ring

theorem bent_tie_trip : Statement.bent_tie_trip := by
  intro n k m W R cut hW h p hp M c tied y hy
  obtain ⟨inside, e⟩ := tied _ hy
  have := ((bent_trips k m R cut h).2 p hp _ hy).2
  rw [sub_add_cancel] at this
  rw [writerTrip_own, this]
  exact ⟨inside, fun x hx => ⟨fun e' => place_injective n m W hW hx inside (e'.trans e.symm), fun e' => e' ▸ e⟩⟩

/-! ### Dependences and shared loops -/

theorem mem_dependences {W : Place n m} {R : Place k m} {s : Trip × Trip} : s ∈ W.dependences R ↔
    ∃ x ∈ W.trips, ∃ y ∈ R.trips, W.cell x = R.cell y ∧ s = (List.ofFn x, List.ofFn y) := by
  simp only [Place.dependences, List.mem_map, Finset.mem_toList, Finset.mem_filter, Finset.mem_product, Prod.exists]
  exact ⟨fun ⟨x, y, ⟨⟨hx, hy⟩, e⟩, h⟩ => ⟨x, hx, y, hy, e, h.symm⟩, fun ⟨x, hx, y, hy, e, h⟩ => ⟨x, y, ⟨⟨hx, hy⟩, e⟩, h.symm⟩⟩

theorem zip_first (y : Fin k → ℤ) (p : Fin k → ℕ × ℕ) :
    List.zipWith (· + ·) (List.ofFn y) (List.ofFn (first p)) = List.ofFn (y + first p) :=
  List.ext_getElem (by simp) (by simp)

theorem mem_pieceDependences {W : Place n m} {R : Bent k m} {p : Fin k → ℕ × ℕ} {s : Trip × Trip} :
    s ∈ Bent.pieceDependences W R p ↔ ∃ x ∈ W.trips, ∃ y, y - first p ∈ (R.piece p).trips ∧
      W.cell x = (R.piece p).cell (y - first p) ∧ s = (List.ofFn x, List.ofFn y) := by
  simp only [Bent.pieceDependences, List.mem_map, mem_dependences]
  constructor
  · rintro ⟨_, ⟨x, hx, y, hy, e, rfl⟩, rfl⟩
    exact ⟨x, hx, y + first p, by rwa [add_sub_cancel_right], by rwa [add_sub_cancel_right], by rw [← zip_first]⟩
  · rintro ⟨x, hx, y, hy, e, rfl⟩
    exact ⟨_, ⟨x, hx, _, hy, e, rfl⟩, by rw [zip_first, sub_add_cancel]⟩

theorem bent_dependences : Statement.bent_dependences := by
  intro n k m W R cut h s
  simp only [mem_pieceDependences]
  simp only [Bent.dependences, List.mem_map, Finset.mem_toList, Finset.mem_filter, Finset.mem_product, Prod.exists]
  constructor
  · rintro ⟨x, y, ⟨⟨hx, hy⟩, e⟩, rfl⟩
    obtain ⟨p, hp, hy', e'⟩ := in_piece h hy
    exact ⟨p, hp, x, hx, y, hy', e.trans e'.symm, rfl⟩
  · rintro ⟨p, hp, x, hx, y, hy, e, rfl⟩
    obtain ⟨hy', e'⟩ := (bent_trips k m R cut h).2 p hp _ hy
    rw [sub_add_cancel] at hy' e'
    exact ⟨x, y, ⟨⟨hx, hy'⟩, e.trans e'.symm⟩, rfl⟩

theorem bent_share : Statement.bent_share := by
  intro n k m W R cut h d
  simp only [LegalToShare, bent_dependences n k m W R cut h]
  exact ⟨fun legal p hp s hs => legal s ⟨p, hp, hs⟩, fun legal s ⟨p, hp, hs⟩ => legal p hp s hs⟩

theorem piece_dependences : Statement.piece_dependences := by
  intro n k m W R p M c hW solves s
  simp only [Bent.pieceDependences, List.mem_map, tie_dependences n k m W (R.piece p) M c hW solves]
  constructor
  · rintro ⟨_, ⟨y, hy, hx, rfl⟩, rfl⟩
    exact ⟨y + first p, by rwa [add_sub_cancel_right], by rwa [writerTrip_own, add_sub_cancel_right], by
      rw [writerTrip_own, add_sub_cancel_right, ← zip_first]⟩
  · rintro ⟨y, hy, hx, rfl⟩
    rw [writerTrip_own] at hx ⊢
    exact ⟨_, ⟨_, hy, hx, rfl⟩, by rw [zip_first, sub_add_cancel]⟩

theorem piece_share_back : Statement.piece_share_back := by
  intro n k m W R p M c hW solves d hn hk back s hs
  obtain ⟨y, hy, -, rfl⟩ := (piece_dependences n k m W R p M c hW solves s).1 hs
  refine take_le d _ _ (by simpa using hn) (by simpa using hk) fun i hi => ?_
  obtain ⟨a, ha, e⟩ := back ⟨i, hi⟩
  have := e y hy
  simp only [Fin.castLE_mk] at this
  simp only [List.getElem_ofFn, this]
  omega

theorem bent_share_ahead : Statement.bent_share_ahead := by
  intro n k m W R cut hW h p hp M c solves y hy hx ahead legal
  have := legal _ ((bent_dependences _ _ m W R cut h _).2
    ⟨p, hp, (piece_dependences _ _ m W R p M c hW solves _).2 ⟨y, hy, hx, rfl⟩⟩)
  simp only [List.ofFn_succ, List.take_succ_cons, List.take_zero] at this
  exact this.not_gt (List.cons_lt_cons_iff.2 (.inl ahead))

end NormalForm
