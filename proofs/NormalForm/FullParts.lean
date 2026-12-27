import NormalForm.Emptied
import NormalForm.Levels

/-!
# A nest with empty ranges, cut into full nests

Both cuts are proved one loop at a time. A guard splits the trips of the outer loops into those where the first end counts
and the others, and each of the two is a guard again (`keep_parts`). A range that has a trip is a guard on the loops around
it (`cut_parts`). The one nest is fixed by the trips, because all that it is computed from is read at trips (`around_same`).
-/

namespace NormalForm

open Finset

variable {n : ℕ}

namespace WholeSum

theorem add_at (e f : WholeSum n) (x : Fin n → ℤ) : (e.add f).at x = e.at x + f.at x := by
  simp only [WholeSum.at, add, add_mul, sum_add_distrib]; ring

theorem opposite_at (e : WholeSum n) (x : Fin n → ℤ) : e.opposite.at x = 1 - e.at x := by
  simp only [WholeSum.at, opposite, neg_mul, sum_neg_distrib]; ring

end WholeSum

namespace Loops

/-! ### A guard -/

/-- Lists of nests under one loop each: apart where the outer nests are, or where the ranges say so. -/
theorem map_apart {outer : List (Loops n)} (apart : (outer.map trips).Pairwise Disjoint) (s t : WholeSum n) :
    ((outer.map (inside · s t)).map trips).Pairwise Disjoint := by
  rw [List.pairwise_map] at apart
  simp only [List.pairwise_map]
  refine apart.imp fun h => disjoint_left.2 fun x hx hy => ?_
  exact disjoint_left.1 h (mem_withInner.1 hx).1 (mem_withInner.1 hy).1

theorem mem_map_inside {outer : List (Loops n)} {s t : WholeSum n} {x : Fin (n + 1) → ℤ} :
    x ∈ together ((outer.map (inside · s t)).map trips) ↔
      Fin.init x ∈ together (outer.map trips) ∧ s.at (Fin.init x) ≤ x (Fin.last n) ∧ x (Fin.last n) < t.at (Fin.init x) := by
  simp only [mem_all, List.mem_map, exists_exists_and_eq_and, trips, mem_withInner]
  exact ⟨fun ⟨P, hP, h, r⟩ => ⟨⟨P, hP, h⟩, r⟩, fun ⟨⟨P, hP, h⟩, r⟩ => ⟨P, hP, h, r⟩⟩

theorem keep_parts : ∀ {n : ℕ} (L : Loops n) (e : WholeSum n), L.CanKeep e →
    ((L.keep e).map trips).Pairwise Disjoint ∧
      ∀ x, x ∈ together ((L.keep e).map trips) ↔ x ∈ L.trips ∧ 1 ≤ e.at x
  | 0, none, e, _ => by
    have (x : Fin 0 → ℤ) : e.at x = e.plus := by simp [WholeSum.at]
    by_cases h : 1 ≤ e.plus <;> simp [keep, h, this]
  | 1, inside none s t, e, _ => by
    refine ⟨by simp [keep], fun x => ?_⟩
    have row := mem_rows ⟨e.last, e.plus⟩ (s.plus, t.plus) (x 0)
    have ends (f : WholeSum 0) (y) : f.at y = f.plus := by simp [WholeSum.at]
    have line : e.at x = e.last * x 0 + e.plus := by simp [WholeSum.at, WholeSum.last]
    simp only [mem_all, keep, List.mem_singleton, exists_eq_left, trips, mem_withInner, ends, line]
    have none : Fin.init x ∈ ({![]} : Finset (Fin 0 → ℤ)) := by simp [Subsingleton.elim (Fin.init x) ![]]
    simp only [none, true_and]
    exact row
  | n + 2, inside L s t, e, h => by
    have ih (p) (hp : p ∈ narrowed s t e) := keep_parts L p.1 (h.2 p hp)
    have one (p) (hp : p ∈ narrowed s t e) (x : Fin (n + 2) → ℤ) :
        x ∈ together (((L.keep p.1).map (inside · p.2.1 p.2.2)).map trips) ↔ (Fin.init x ∈ L.trips ∧ 1 ≤ p.1.at (Fin.init x)) ∧
          p.2.1.at (Fin.init x) ≤ x (Fin.last _) ∧ x (Fin.last _) < p.2.2.at (Fin.init x) := by
      rw [mem_map_inside, (ih p hp).2]
    have all (x : Fin (n + 2) → ℤ) : x ∈ together (((inside L s t).keep e).map trips) ↔ ∃ p ∈ narrowed s t e,
        x ∈ together (((L.keep p.1).map (inside · p.2.1 p.2.2)).map trips) := by
      simp only [mem_all, keep, List.mem_flatMap, start, stop, outer]
      exact ⟨fun ⟨P, ⟨p, hp, h⟩, hx⟩ => ⟨p, hp, P, h, hx⟩, fun ⟨p, hp, P, h, hx⟩ => ⟨P, ⟨p, hp, h⟩, hx⟩⟩
    constructor
    · simp only [keep, List.map_flatMap, start, stop, outer]
      refine List.pairwise_flatMap.2 ⟨fun p hp => map_apart (ih p hp).1 _ _, ?_⟩
      have two {a b : WholeSum (n + 1) × WholeSum (n + 1) × WholeSum (n + 1)} (ha : a ∈ narrowed s t e)
          (hb : b ∈ narrowed s t e) (h : b.1 = a.1.opposite) :
          ∀ A ∈ ((L.keep a.1).map (inside · a.2.1 a.2.2)).map trips,
            ∀ B ∈ ((L.keep b.1).map (inside · b.2.1 b.2.2)).map trips, Disjoint A B := fun A hA B hB =>
        disjoint_left.2 fun x hx hy => by
          have hx := ((one a ha x).1 (mem_together.2 ⟨A, hA, hx⟩)).1.2
          have hy := ((one b hb x).1 (mem_together.2 ⟨B, hB, hy⟩)).1.2
          rw [h, WholeSum.opposite_at] at hy
          omega
      revert two
      unfold narrowed
      split_ifs
      · simp
      · exact fun two => List.pairwise_pair.2 (two (by simp) (by simp) rfl)
      · exact fun two => List.pairwise_pair.2 (two (by simp) (by simp) rfl)
    · intro x
      rw [all, trips, mem_withInner, WholeSum.at_split e x]
      rw [show (∃ p ∈ narrowed s t e, _) ↔ ∃ p ∈ narrowed s t e, _ from
        exists_congr fun p => and_congr_right fun hp => one p hp x]
      obtain zero | one | neg := h.1
      · simp only [narrowed, zero, ite_true, List.mem_singleton, exists_eq_left]
        constructor <;> rintro ⟨⟨a, b⟩, c⟩ <;> refine ⟨⟨a, ?_⟩, ?_⟩ <;> first | assumption | omega
      · simp only [narrowed, one, one_ne_zero, ite_false, ite_true, List.mem_cons, List.not_mem_nil, or_false,
          exists_eq_or_imp, exists_eq_left, WholeSum.opposite_at, WholeSum.add_at]
        by_cases mem : Fin.init x ∈ L.trips <;> simp only [mem, true_and, false_and, or_false]
        omega
      · simp only [narrowed, neg, neg_eq_zero, one_ne_zero, ite_false, List.mem_cons, List.not_mem_nil, or_false,
          exists_eq_or_imp, exists_eq_left, WholeSum.opposite_at, WholeSum.add_at, show (-1 : ℤ) ≠ 1 by decide]
        by_cases mem : Fin.init x ∈ L.trips <;> simp only [mem, true_and, false_and, or_false]
        omega

theorem keep_length : ∀ {n : ℕ} (L : Loops (n + 1)) (e : WholeSum (n + 1)), (L.keep e).length ≤ 2 ^ n
  | 0, _, _ => by simp [keep]
  | n + 1, L, e => by
    have two : (narrowed L.start L.stop e).length ≤ 2 := by unfold narrowed; split_ifs <;> simp
    rw [keep, List.length_flatMap]
    refine (List.sum_le_length_nsmul _ (2 ^ n) ?_).trans ?_
    · simp only [List.forall_mem_map, List.length_map]
      exact fun p _ => keep_length L.outer p.1
    · rw [List.length_map, smul_eq_mul, pow_succ']
      exact Nat.mul_le_mul_right _ two

/-! ### The cut -/

theorem Full.some {L : Loops n} (full : L.Full) : L.trips.Nonempty := ⟨_, (far_most full ⟨0, 0⟩).1⟩

theorem mem_flat {parts : List (Loops n)} {f : Loops n → List (Loops n)}
    (h : ∀ P ∈ parts, together ((f P).map trips) = P.trips) : together ((parts.flatMap f).map trips) =
      together (parts.map trips) := by
  ext x
  simp only [mem_all, List.mem_flatMap]
  constructor
  · rintro ⟨Q, ⟨P, hP, hQ⟩, hx⟩
    exact ⟨P, hP, h P hP ▸ mem_all.2 ⟨Q, hQ, hx⟩⟩
  · rintro ⟨P, hP, hx⟩
    obtain ⟨Q, hQ, hx⟩ := mem_all.1 ((h P hP).symm ▸ hx)
    exact ⟨Q, ⟨P, hP, hQ⟩, hx⟩

theorem flat_apart {parts : List (Loops n)} {f : Loops n → List (Loops n)}
    (h : ∀ P ∈ parts, ((f P).map trips).Pairwise Disjoint ∧ together ((f P).map trips) = P.trips)
    (apart : (parts.map trips).Pairwise Disjoint) : ((parts.flatMap f).map trips).Pairwise Disjoint := by
  rw [List.map_flatMap]
  refine List.pairwise_flatMap.2 ⟨fun P hP => (h P hP).1, ?_⟩
  refine (List.pairwise_map.1 apart).imp_of_mem fun hP hQ h' A hA B hB => h'.mono ?_ ?_
  · exact fun x hx => (h _ hP).2 ▸ mem_together.2 ⟨A, hA, hx⟩
  · exact fun x hx => (h _ hQ).2 ▸ mem_together.2 ⟨B, hB, hx⟩

theorem cut_parts : ∀ {n : ℕ} (L : Loops n), L.CanCut → (∀ W ∈ L.cut, W.Full) ∧
    (L.cut.map trips).Pairwise Disjoint ∧ together (L.cut.map trips) = L.trips
  | 0, none, _ => by simp [cut, Full, Long]
  | n + 1, inside L s t, h => by
    obtain ⟨apart, kept⟩ := keep_parts L (t.less s) h.1
    have ih (M) (hM : M ∈ L.keep (t.less s)) := cut_parts M (h.2 M hM)
    have whole := mem_flat fun M hM => (ih M hM).2.2
    refine ⟨?_, map_apart (flat_apart (fun M hM => (ih M hM).2) apart) s t, ?_⟩
    · simp only [cut, List.forall_mem_map, List.mem_flatMap]
      rintro W ⟨M, hM, hW⟩
      refine ⟨(ih M hM).1 W hW, fun x hx => ?_⟩
      have := ((kept x).1 (whole ▸ mem_all.2 ⟨W, List.mem_flatMap.2 ⟨M, hM, hW⟩, hx⟩)).2
      rw [WholeSum.less_at] at this
      simp only [start, stop]
      omega
    · ext x
      rw [cut, mem_map_inside]
      simp only [outer, start, stop]
      rw [whole, kept, trips, mem_withInner, WholeSum.less_at]
      constructor
      · exact fun ⟨a, b⟩ => ⟨a.1, b⟩
      · exact fun ⟨a, b⟩ => ⟨⟨a, by omega⟩, b⟩

theorem cut_none {L : Loops n} (h : L.CanCut) : L.cut = [] ↔ L.trips = ∅ := by
  obtain ⟨full, -, whole⟩ := cut_parts L h
  constructor
  · intro none
    rw [← whole, none]; simp
  · intro none
    refine List.eq_nil_iff_forall_not_mem.2 fun W hW => ?_
    obtain ⟨x, hx⟩ := (full W hW).some
    have := whole ▸ mem_all.2 ⟨W, hW, hx⟩
    simp [none] at this

theorem cut_length : ∀ {n : ℕ} (L : Loops n), L.cut.length ≤ 2 ^ (n - 1).choose 2
  | 0, _ => by simp [cut]
  | 1, L => by
    simp only [cut, keep]
    split_ifs <;> simp
  | n + 2, L => by
    rw [cut, List.length_map, List.length_flatMap]
    refine (List.sum_le_length_nsmul _ (2 ^ n.choose 2) ?_).trans ?_
    · simp only [List.forall_mem_map]
      exact fun M _ => cut_length M
    · rw [List.length_map, smul_eq_mul, show n + 2 - 1 = n + 1 from rfl, Nat.choose_succ_succ' n 1, Nat.choose_one_right,
        pow_add]
      exact Nat.mul_le_mul_right _ (keep_length L.outer _)

/-- Two loops need no condition, and are one full part or none. -/
theorem cut_two (L : Loops 2) : L.CanCut ∧ (L.trips = ∅ ∧ L.cut = [] ∨
    ∃ W : Loops 2, L.cut = [W] ∧ W.Full ∧ W.trips = L.trips) := by
  have can : L.CanCut := ⟨trivial, fun _ _ => ⟨trivial, fun _ _ => trivial⟩⟩
  refine ⟨can, ?_⟩
  obtain ⟨full, -, whole⟩ := cut_parts L can
  have := cut_length L
  match h : L.cut with
  | [] => exact .inl ⟨(cut_none can).1 h, rfl⟩
  | [W] =>
    rw [h] at full whole
    exact .inr ⟨W, rfl, full W (by simp), by simpa using whole⟩
  | _ :: _ :: _ => simp [h] at this

/-- Three loops need it of one multiple. -/
theorem cut_three (L : Loops 3) : L.CanCut ↔ (L.stop.less L.start).last = 0 ∨ (L.stop.less L.start).last = 1 ∨
    (L.stop.less L.start).last = -1 :=
  ⟨fun h => h.1.1, fun h => ⟨⟨h, fun _ _ => trivial⟩, fun M _ => (cut_two M).1⟩⟩

/-! ### The whole rule -/

theorem fill_cuts {parts : List (Loops n)} (can : ∀ P ∈ parts, P.CanCut) (apart : (parts.map trips).Pairwise Disjoint) :
    Fill (parts.flatMap cut) ↔ ∃ W : Loops n, W.Full ∧ W.trips = together (parts.map trips) := by
  have cuts (P) (hP : P ∈ parts) := cut_parts P (can P hP)
  rw [← mem_flat fun P hP => (cuts P hP).2.2]
  exact fill_whole (fun W hW => by
    obtain ⟨P, hP, hW⟩ := List.mem_flatMap.1 hW
    exact (cuts P hP).1 W hW) (flat_apart (fun P hP => (cuts P hP).2) apart)

theorem join_whole {parts : List (Loops n)} (can : ∀ P ∈ parts, P.CanCut) {W : Loops n} (full : W.Full)
    (h : W.trips = together (parts.map trips)) : (join parts).Full ∧ (join parts).trips = together (parts.map trips) := by
  have cuts (P) (hP : P ∈ parts) := cut_parts P (can P hP)
  rw [← h]
  refine around_whole (fun W hW => ?_) full (h.trans (mem_flat fun P hP => (cuts P hP).2.2).symm)
  obtain ⟨P, hP, hW⟩ := List.mem_flatMap.1 hW
  exact (cuts P hP).1 W hW

theorem joined_apart {parts : List (Loops (n + 1))} (h : Joined parts) : (parts.map trips).Pairwise Disjoint :=
  List.pairwise_map.2 (h.1.imp apart_of)

/-! ### One answer -/

theorem fit_congr : ∀ {n : ℕ} {L : Loops n}, L.Full → ∀ {f g : (Fin n → ℤ) → ℤ}, (∀ x ∈ L.trips, f x = g x) →
    L.fit f = L.fit g
  | _, none, _, _, _, h => by simp [fit, h ![] (by simp [trips])]
  | n + 1, inside L s t, full, f, g, h => by
    have mem := (far_most full.1 (t.less s)).1
    have long := full.long mem
    have at_start (y) (hy : y ∈ L.trips) : f (Fin.snoc y (s.at y)) = g (Fin.snoc y (s.at y)) :=
      h _ (snoc_mem.2 ⟨hy, le_rfl, full.long hy⟩)
    have step : (if s.at (L.far (t.less s)) + 1 < t.at (L.far (t.less s)) then
        f (Fin.snoc (L.far (t.less s)) (s.at (L.far (t.less s)) + 1)) -
          f (Fin.snoc (L.far (t.less s)) (s.at (L.far (t.less s)))) else 0) =
        if s.at (L.far (t.less s)) + 1 < t.at (L.far (t.less s)) then
          g (Fin.snoc (L.far (t.less s)) (s.at (L.far (t.less s)) + 1)) -
            g (Fin.snoc (L.far (t.less s)) (s.at (L.far (t.less s)))) else 0 := by
      split_ifs with two
      · rw [at_start _ mem, h _ (snoc_mem.2 ⟨mem, by omega, two⟩)]
      · rfl
    simp only [fit]
    rw [step, fit_congr full.1 (g := fun y => g (Fin.snoc y (s.at y)) - _ * s.at y) fun y hy => by rw [at_start y hy]]

/-- **The one nest is fixed by the trips.** -/
theorem around_same : ∀ {n : ℕ} {parts others : List (Loops n)}, (∀ P ∈ parts, P.Full) → (∀ P ∈ others, P.Full) →
    ∀ {W : Loops n}, W.Full → W.trips = together (parts.map trips) → W.trips = together (others.map trips) →
      around parts = around others
  | 0, _, _, _, _, _, _, _, _ => rfl
  | n + 1, parts, others, full, full', inside W s t, fullW, h, h' => by
    have down {ps : List (Loops (n + 1))} (f : ∀ P ∈ ps, P.Full) : ∀ P ∈ ps.map outer, P.Full :=
      List.forall_mem_map.2 fun P hP => (f P hP).outer
    have same := around_same (down full) (down full') fullW.1 (outer_whole full fullW h) (outer_whole full' fullW h')
    obtain ⟨fullA, trips⟩ := around_whole (down full) fullW.1 (outer_whole full fullW h)
    simp only [around]
    rw [← same, fit_congr fullA (f := leastStart parts) fun x hx => (ends_whole full fullW h (trips ▸ hx)).1.trans
        (ends_whole full' fullW h' (trips ▸ hx)).1.symm,
      fit_congr fullA (f := greatestStop parts) fun x hx => (ends_whole full fullW h (trips ▸ hx)).2.trans
        (ends_whole full' fullW h' (trips ▸ hx)).2.symm]

/-! ### What the rules compute is decided -/

instance decidableCanKeep : {n : ℕ} → (L : Loops n) → (e : WholeSum n) → Decidable (L.CanKeep e)
  | 0, _, _ => isTrue trivial
  | 1, _, _ => isTrue trivial
  | _ + 2, L, _ =>
      haveI := decidableCanKeep L.outer
      inferInstanceAs (Decidable (_ ∧ _))

instance decidableCanCut : {n : ℕ} → (L : Loops n) → Decidable L.CanCut
  | 0, _ => isTrue trivial
  | n + 1, _ =>
      haveI := decidableCanCut (n := n)
      inferInstanceAs (Decidable (_ ∧ _))

instance (parts : List (Loops (n + 1))) : Decidable (Joined parts) := inferInstanceAs (Decidable (_ ∧ _))

end Loops

/-! ### The statements -/

theorem loops_keep : Statement.loops_keep := fun _ => Loops.keep_parts

theorem loops_keep_length : Statement.loops_keep_length := fun _ => Loops.keep_length

theorem loops_cut : Statement.loops_cut := fun _ => Loops.cut_parts

theorem loops_cut_none : Statement.loops_cut_none := fun _ _ => Loops.cut_none

theorem loops_cut_length : Statement.loops_cut_length := fun _ => Loops.cut_length

theorem loops_cut_two : Statement.loops_cut_two := Loops.cut_two

theorem loops_cut_three : Statement.loops_cut_three := Loops.cut_three

theorem loops_fill_cuts : Statement.loops_fill_cuts := fun _ _ => Loops.fill_cuts

theorem loops_joined : Statement.loops_joined := fun _ _ can h => by
  have apart := Loops.joined_apart h
  obtain ⟨W, full, whole⟩ := (Loops.fill_cuts can apart).1 h.2
  exact ⟨apart, Loops.join_whole can full whole⟩

theorem loops_join : Statement.loops_join := fun _ _ can plain => by
  constructor
  · exact fun h => ⟨Loops.joined_apart h, (Loops.fill_cuts can (Loops.joined_apart h)).1 h.2⟩
  · rintro ⟨apart, whole⟩
    refine ⟨(plain.and (List.pairwise_map.1 apart)).imp fun h meets => ?_, (Loops.fill_cuts can apart).2 whole⟩
    exact (Loops.meets_iff h.1).2 meets h.2

theorem loops_join_same : Statement.loops_join_same := fun n parts others W can can' full h h' => by
  have cuts {ps : List (Loops n)} (can : ∀ P ∈ ps, P.CanCut) : (∀ P ∈ ps.flatMap Loops.cut, P.Full) ∧
      together ((ps.flatMap Loops.cut).map Loops.trips) = together (ps.map Loops.trips) :=
    ⟨fun W hW => by
      obtain ⟨P, hP, hW⟩ := List.mem_flatMap.1 hW
      exact (Loops.cut_parts P (can P hP)).1 W hW, Loops.mem_flat fun P hP => (Loops.cut_parts P (can P hP)).2.2⟩
  exact Loops.around_same (cuts can).1 (cuts can').1 full (h.trans (cuts can).2.symm) (h'.trans (cuts can').2.symm)

theorem loops_form : Statement.loops_form := fun n L M full full' => by
  have own {P : Loops n} (full : P.Full) : (Loops.around [P]).trips = P.trips :=
    (Loops.around_whole (by simpa using full) full (by simp)).2
  constructor
  · intro h
    exact Loops.around_same (by simpa using full) (by simpa using full') full (by simp) (by simp [h])
  · intro h
    rw [← own full, h, own full']

end NormalForm
