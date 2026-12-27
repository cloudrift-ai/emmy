import Mathlib.Data.Fintype.EquivFin
import NormalForm.Facts

/-!
# When two places read the same cells

The cells of a place are the points of its box, and a box has one set of edges. So two places with the same cells have
the same columns, up to the order of the loops and the end each is walked from. That is the renaming, and the corners
have to agree because a finite set of points is not itself moved.
-/

namespace NormalForm

variable {n k m : ℕ}

namespace Place

theorem mem_trips {P : Place n m} {x : Fin n → ℤ} : x ∈ P.trips ↔ ∀ i, 0 ≤ x i ∧ x i < P.range i := by
  simp [trips]

theorem mem_cells {P : Place n m} {p : Point m} : p ∈ P.cells ↔ ∃ x ∈ P.trips, P.cell x = p := by simp [cells]

/-- A coordinate of a loop with one trip is 0. -/
theorem trip_zero {P : Place n m} {x : Fin n → ℤ} (hx : x ∈ P.trips) {i : Fin n} (h : ¬ 2 ≤ P.range i) : x i = 0 := by
  have := mem_trips.1 hx i
  omega

theorem zero_trip {P : Place n m} (h : ∀ i, 0 < P.range i) : (0 : Fin n → ℤ) ∈ P.trips :=
  mem_trips.2 fun i => ⟨le_rfl, by simpa using h i⟩

/-- The loops with two trips or more. -/
def long (P : Place n m) : List (Fin n) := (List.finRange n).filter fun i => 2 ≤ P.range i

theorem mem_long {P : Place n m} {i : Fin n} : i ∈ P.long ↔ 2 ≤ P.range i := by simp [long]

theorem long_nodup (P : Place n m) : P.long.Nodup := (List.nodup_finRange n).filter _

end Place

/-- A point of a box whose sides are listed by `L`: a coordinate for each `i` of `L`, and 0 for the others. -/
theorem mem_sides {d : Point m} (v : Fin n → Point m) (r : Fin n → ℕ) : ∀ {L : List (Fin n)} {p : Point m}, L.Nodup →
    (Mem p d (L.map fun i => (v i, r i)) ↔
      ∃ x : Fin n → ℤ, (∀ i ∈ L, 0 ≤ x i ∧ x i < r i) ∧ (∀ i ∉ L, x i = 0) ∧ d + ∑ i, x i • v i = p)
  | [], p, _ => by
    simp only [List.map_nil, mem_nil, List.not_mem_nil, false_imp_iff, implies_true, not_false_eq_true, true_imp_iff,
      true_and]
    exact ⟨fun h => ⟨0, by simp, by simp [h]⟩, fun ⟨x, h, e⟩ => by simpa [h] using e.symm⟩
  | j :: L, p, nodup => by
    obtain ⟨hj, nodup⟩ := List.nodup_cons.1 nodup
    have moved (x : Fin n → ℤ) (a : ℤ) (h : x j = 0) :
        ∑ i, Function.update x j a i • v i = ∑ i, x i • v i + a • v j := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j),
        ← Finset.add_sum_erase _ (fun i => x i • v i) (Finset.mem_univ j)]
      rw [Finset.sum_congr rfl fun i hi => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]]
      simp [h, add_comm]
    simp only [List.map_cons, mem_cons, mem_sides v r nodup]
    constructor
    · rintro ⟨a, ha, x, h1, h2, e⟩
      refine ⟨Function.update x j a, fun i hi => ?_, fun i hi => ?_, ?_⟩
      · by_cases h : i = j
        · subst h; simp [ha]
        · simpa [h] using h1 i ((List.mem_cons.1 hi).resolve_left h)
      · rw [List.mem_cons, not_or] at hi
        simpa [hi.1] using h2 i hi.2
      · rw [moved x a (h2 j hj), ← add_assoc, e, sub_add_cancel]
    · rintro ⟨x, h1, h2, e⟩
      have hx := h1 j List.mem_cons_self
      refine ⟨(x j).toNat, by omega, Function.update x j 0, fun i hi => ?_, fun i hi => ?_, ?_⟩
      · rw [Function.update_of_ne (ne_of_mem_of_not_mem hi hj)]
        exact h1 i (List.mem_cons_of_mem _ hi)
      · by_cases h : i = j
        · subst h; simp
        · simpa [h] using h2 i (by simp [h, hi])
      · have := moved (Function.update x j 0) (x j) (by simp)
        rw [Function.update_idem, Function.update_eq_self] at this
        rw [Int.toNat_of_nonneg hx.1, ← e, this]
        abel

theorem place_box : Statement.place_box := by
  intro n m P pos p
  refine Place.mem_cells.trans (.trans ?_ (mem_sides P.column P.range P.long_nodup).symm)
  refine exists_congr fun x => ?_
  rw [Place.mem_trips, ← and_assoc]
  refine and_congr_left fun _ => ⟨fun h => ⟨fun i _ => h i, fun i hi => ?_⟩, fun h i => ?_⟩
  · exact Place.trip_zero (Place.mem_trips.2 h) (Place.mem_long.not.1 hi)
  · by_cases hi : i ∈ P.long
    · exact h.1 i hi
    · simpa [h.2 i hi] using pos i

theorem place_proper : Statement.place_proper := by
  intro n m P
  refine and_congr_right fun _ => ?_
  have extents : ∀ s ∈ P.box.sides, 2 ≤ s.2 := by simp [Place.box]
  have len : (P.long.map fun i => (P.column i, P.range i)).length = P.long.length := List.length_map _
  let e : Fin P.box.sides.length ≃ {i // 2 ≤ P.range i} :=
    (finCongr len).trans ((P.long_nodup.getEquiv _).trans (Equiv.subtypeEquivRight fun _ => Place.mem_long))
  refine (and_iff_left extents).trans (linearIndependent_equiv' e (funext fun i => ?_))
  change P.column (P.long.get (Fin.cast len i)) = (P.long.map fun i => (P.column i, P.range i))[i.1].1
  rw [List.getElem_map]
  rfl

/-- A loop of one trip adds nothing to the cell. -/
theorem sum_long (P : Place n m) {x : Fin n → ℤ} (h : ∀ i, ¬ 2 ≤ P.range i → x i = 0) :
    ∑ i, x i • P.column i = ∑ i : {i // 2 ≤ P.range i}, x i • P.column i := by
  rw [← Finset.sum_filter_of_ne (p := fun i => 2 ≤ P.range i) fun i _ ne => by
    by_contra hi
    exact ne (by rw [h i hi, zero_smul])]
  exact Finset.sum_subtype _ (by simp) _

/-- What a proper place adds up from different whole numbers is different, where the loops of one trip agree. -/
theorem fixed_by_sum {P : Place n m} (hP : P.Proper) {x y : Fin n → ℤ} (short : ∀ i, P.range i = 1 → x i = y i)
    (same : ∑ i, x i • P.column i = ∑ i, y i • P.column i) : x = y := by
  have ind := Fintype.linearIndependent_iff.1 ((place_proper n m P).1 hP).2 fun i => x i - y i
  have zero (i) (hi : ¬ 2 ≤ P.range i) : x i - y i = 0 := sub_eq_zero.2 (short i (by have := hP.1 i; omega))
  have sum : ∑ i : {i // 2 ≤ P.range i}, (x i - y i) • P.column i = 0 := by
    rw [← sum_long P (x := fun i => x i - y i) zero]
    simp only [sub_smul, Finset.sum_sub_distrib, same, sub_self]
  funext i
  by_cases hi : 2 ≤ P.range i
  · exact sub_eq_zero.1 (ind sum ⟨i, hi⟩)
  · exact sub_eq_zero.1 (zero i hi)

theorem place_injective : Statement.place_injective := fun n m P hP x hx y hy same =>
  fixed_by_sum hP (fun i hi => by
    rw [Place.trip_zero hx (i := i) (by omega), Place.trip_zero hy (i := i) (by omega)]) (add_left_cancel same)

/-! ### The canonical spelling, computed -/

theorem side_forwards (s : Point m × ℕ) : (if s.1 < 0 then (-s.1, s.2) else s) = Box.forwards s := by
  split
  · next h => rw [Box.forwards, abs_of_neg h]
  · next h => rw [Box.forwards, abs_of_nonneg (not_lt.1 h)]

/-- Turning the edges below zero moves the corner by each of them, walked to its end. -/
theorem mem_spelled {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, Mem p d s ↔
    Mem p (d + (s.map fun s => if s.1 < 0 then ((s.2 : ℤ) - 1) • s.1 else 0).sum) (s.map Box.forwards)
  | [], p => by simp
  | (v, n) :: s, p => by
    simp only [List.map_cons, List.sum_cons, ← side_forwards (v, n)]
    split
    · rw [mem_turn, ← add_assoc]
      simp only [mem_cons, mem_spelled (s := s)]
    · simp only [zero_add, mem_cons, mem_spelled (s := s)]

theorem spelling_sides (b : Box m) : b.spelling.sides.Perm (b.sides.map Box.forwards) := by
  simp only [Box.spelling, side_forwards]
  exact List.perm_insertionSort _ _

theorem box_spelling : Statement.box_spelling := by
  rintro m ⟨d, s⟩ ⟨is, hs⟩
  have perm := spelling_sides ⟨d, s⟩
  have it := (Independent.forwards is).perm perm.symm
  have side {x} (hx : x ∈ (Box.mk d s).spelling.sides) : ∃ y ∈ s, Box.forwards y = x :=
    List.mem_map.1 (perm.mem_iff.1 hx)
  have sorted : (Box.mk d s).spelling.sides.Pairwise fun x y => x.1 ≤ y.1 :=
    haveI : Std.Total fun x y : Point m × ℕ => x.1 ≤ y.1 := ⟨fun x y => le_total x.1 y.1⟩
    haveI : IsTrans (Point m × ℕ) fun x y => x.1 ≤ y.1 := ⟨fun _ _ _ => le_trans⟩
    List.pairwise_insertionSort _ _
  refine ⟨⟨it, fun x hx => ?_⟩, ⟨fun x hx => ?_, ?_⟩, fun p => mem_spelled.trans (mem_perm perm.symm)⟩
  · obtain ⟨y, hy, rfl⟩ := side hx
    exact hs y hy
  · obtain ⟨y, hy, rfl⟩ := side hx
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hy
    exact abs_pos.2 (LinearIndependent.ne_zero (⟨i, hi⟩ : Fin s.length) is)
  · exact (sorted.and (List.pairwise_map.1 (independent_iff.1 it).1)).imp fun h => lt_of_le_of_ne h.1 h.2

theorem same_points {P : Place n m} {Q : Place k m} (hP : P.Proper) (hQ : Q.Proper) :
    P.cells = Q.cells ↔ P.box.SamePoints Q.box := by
  simp only [Finset.ext_iff, place_box _ _ P hP.1, place_box _ _ Q hQ.1, Box.SamePoints]

theorem same_cells : Statement.same_cells := by
  intro n k m P Q hP hQ
  obtain ⟨p1, c1, s1⟩ := box_spelling _ _ hP.2
  obtain ⟨p2, c2, s2⟩ := box_spelling _ _ hQ.2
  rw [same_points hP hQ]
  exact ⟨fun h => box_unique _ _ _ p1 p2 c1 c2 fun p => (s1 p).symm.trans ((h p).trans (s2 p)),
    fun h p => (s1 p).trans (h ▸ (s2 p).symm)⟩

/-! ### The link between the trips -/

/-- A finite set of points, not empty, that is moved into itself is not moved. -/
theorem not_moved {S : Finset (Point m)} (hS : S.Nonempty) {z : Point m} (h : ∀ p ∈ S, p + z ∈ S) : z = 0 := by
  have sum : ∑ p ∈ S, (p + z) = ∑ p ∈ S, p := by
    have : S.map (addRightEmbedding z) = S :=
      Finset.eq_of_subset_of_card_le (fun q hq => by
        obtain ⟨p, hp, rfl⟩ := Finset.mem_map.1 hq
        exact h p hp) (by simp)
    conv_rhs => rw [← this]
    simp
  rw [Finset.sum_add_distrib, Finset.sum_const, add_eq_left] at sum
  exact (smul_eq_zero.1 sum).resolve_left (Finset.card_pos.2 hS).ne'

/-- The side of a loop, with its edge above zero. -/
noncomputable def side (P : Place n m) (i : {i // 2 ≤ P.range i}) : Point m × ℕ := Box.forwards (P.column i, P.range i)

theorem side_injective {P : Place n m} (hP : P.Proper) : Function.Injective (side P) := by
  intro i j h
  by_contra ne
  have ne' : j.1 ≠ i.1 := fun e => ne (Subtype.ext e.symm)
  have off (a b : ℤ) (l) (hl : P.range l = 1) :
      (Pi.single i.1 a + Pi.single j.1 b : Fin n → ℤ) l = (0 : Fin n → ℤ) l := by
    have hi : l ≠ i.1 := fun e => by have := i.2; rw [← e] at this; omega
    have hj : l ≠ j.1 := fun e => by have := j.2; rw [← e] at this; omega
    simp [hi, hj]
  have no (b : ℤ) (zero : P.column i + b • P.column j = 0) : False := by
    have := congrFun (fixed_by_sum hP (off 1 b) (by
      simpa [add_smul, Finset.sum_add_distrib, Pi.single_apply, ite_smul] using zero)) i.1
    simp [ne'.symm] at this
  obtain h | h := abs_eq_abs.1 (Prod.mk.inj h).1
  · exact no (-1) (by simp only at h; rw [h]; simp)
  · exact no 1 (by simp only at h; rw [h]; simp)

theorem mem_place_sides {P : Place n m} {s : Point m × ℕ} : s ∈ Set.range (side P) ↔ s ∈ P.box.sides.map Box.forwards := by
  simp [side, Place.box, Box.forwards]

/-- The renaming: loop `σ i` is the one with the side of loop `i`. -/
theorem same_sides {P : Place n m} {Q : Place k m} (hP : P.Proper) (hQ : Q.Proper) (h : P.cells = Q.cells) :
    ∃ σ : {i // 2 ≤ P.range i} ≃ {j // 2 ≤ Q.range j}, ∀ i, side Q (σ i) = side P i := by
  have same : Set.range (side P) = Set.range (side Q) := Set.ext fun s => by
    rw [mem_place_sides, mem_place_sides]
    exact (box_sides _ _ _ hP.2 hQ.2 ((same_points hP hQ).1 h)).mem_iff
  exact ⟨(Equiv.ofInjective _ (side_injective hP)).trans
    ((Equiv.subtypeEquivRight fun s => Set.ext_iff.1 same s).trans (Equiv.ofInjective _ (side_injective hQ)).symm),
    fun i => by simp [Equiv.apply_ofInjective_symm (side_injective hQ)]⟩

theorem same_cells_link : Statement.same_cells_link := by
  intro n k m P Q hP hQ h
  obtain ⟨σ, hσ⟩ := same_sides hP hQ h
  have ranges (i) : Q.range (σ i) = P.range i := (Prod.mk.inj (hσ i)).2
  let reversed (i : {i // 2 ≤ P.range i}) : Bool := decide (Q.column (σ i) ≠ P.column i)
  have columns (i) : Q.column (σ i) = if reversed i then -P.column i else P.column i := by
    by_cases e : Q.column (σ i) = P.column i
    · simp [reversed, e]
    · simpa [reversed, e] using (abs_eq_abs.1 (Prod.mk.inj (hσ i)).1).resolve_left e
  -- the trip that the columns say
  let turn (x : Fin n → ℤ) (i : {i // 2 ≤ P.range i}) : ℤ := if reversed i then P.range i - 1 - x i else x i
  let other (x : Fin n → ℤ) (j : Fin k) : ℤ := if hj : 2 ≤ Q.range j then turn x (σ.symm ⟨j, hj⟩) else 0
  have other_σ (x) (i) : other x (σ i) = turn x i := by simp [other, (σ i).2]
  have inside {x} (hx : x ∈ P.trips) : other x ∈ Q.trips := Place.mem_trips.2 fun j => by
    by_cases hj : 2 ≤ Q.range j
    · obtain ⟨i, hi⟩ := σ.surjective ⟨j, hj⟩
      obtain rfl : (σ i).1 = j := congrArg Subtype.val hi
      have := Place.mem_trips.1 hx i
      rw [other_σ, ranges]
      simp only [turn]
      split <;> omega
    · simpa [other, hj] using hQ.1 j
  -- it moves every cell by one step, and so by none
  let z : Point m := Q.corner - P.corner +
    ∑ i : {i // 2 ≤ P.range i}, if reversed i then (1 - (P.range i : ℤ)) • P.column i else 0
  have moved {x} (hx : x ∈ P.trips) : Q.cell (other x) = P.cell x + z := by
    have term (i) : other x (σ i) • Q.column (σ i) =
        x i • P.column i + if reversed i then (1 - (P.range i : ℤ)) • P.column i else 0 := by
      rw [other_σ, columns]
      simp only [turn]
      split <;> module
    rw [Place.cell, Place.cell, sum_long P fun i hi => Place.trip_zero hx hi,
      sum_long Q fun i hi => Place.trip_zero (inside hx) hi, ← Equiv.sum_comp σ, Finset.sum_congr rfl fun i _ => term i,
      Finset.sum_add_distrib]
    simp only [z]
    abel
  have stay : z = 0 := not_moved (S := P.cells) ⟨_, Place.mem_cells.2 ⟨0, Place.zero_trip hP.1, rfl⟩⟩ fun p hp => by
    obtain ⟨x, hx, rfl⟩ := Place.mem_cells.1 hp
    exact h ▸ Place.mem_cells.2 ⟨_, inside hx, moved hx⟩
  have keeps (x : P.trips) : Q.cell (other x) = P.cell x := by rw [moved x.2, stay, add_zero]
  let f (x : P.trips) : Q.trips := ⟨other x, inside x.2⟩
  have only (g : P.trips → Q.trips) (hg : ∀ x, Q.cell (g x) = P.cell x) : g = f := funext fun x =>
    Subtype.ext (place_injective k m Q hQ (g x).2 (f x).2 ((hg x).trans (keeps x).symm))
  have bijective : Function.Bijective f := by
    refine ⟨fun x y e => Subtype.ext (place_injective n m P hP x.2 y.2 ?_), fun y => ?_⟩
    · rw [← keeps x, ← keeps y]
      exact congrArg (fun y : Q.trips => Q.cell y) e
    · obtain ⟨x, hx, e⟩ := Place.mem_cells.1 (h ▸ Place.mem_cells.2 ⟨y, y.2, rfl⟩ : Q.cell y ∈ P.cells)
      exact ⟨⟨x, hx⟩, Subtype.ext (place_injective k m Q hQ (inside hx) y.2 ((keeps ⟨x, hx⟩).trans e))⟩
  exact ⟨Equiv.ofBijective f bijective, keeps, only, σ, reversed, fun i => ⟨ranges i, columns i, fun x => other_σ x i⟩⟩

/-! ### As often -/

theorem count_reads (P : Place n m) (p : Point m) : P.reads.count p = Fintype.card {x : P.trips // P.cell x = p} := by
  rw [Place.reads, Multiset.count_map, Fintype.card_subtype, ← Finset.filter_val, Finset.card_val,
    ← Finset.card_map (Function.Embedding.subtype _)]
  congr 1
  ext x
  simp [eq_comm, and_comm]

theorem same_reads : Statement.same_reads := by
  intro n k m P Q
  simp only [Multiset.ext, count_reads]
  exact ⟨fun h => ⟨Equiv.ofFiberEquiv fun p => Fintype.equivOfCardEq (h p), fun x =>
    Equiv.ofFiberEquiv_map (f := fun x : P.trips => P.cell x) (g := fun y : Q.trips => Q.cell y) _ x⟩,
    fun ⟨e, he⟩ p => Fintype.card_congr (e.subtypeEquiv fun x => by rw [he])⟩

theorem reads_times : Statement.reads_times := by
  intro n m P pos proper
  have inside {x} (hx : x ∈ P.once.trips) : x ∈ P.trips := Place.mem_trips.2 fun i => by
    have := Place.mem_trips.1 hx i
    have := pos i
    simp only [Place.once] at *
    split at * <;> omega
  -- the trip with the loops of zero columns at 0
  let still (x : Fin n → ℤ) (i : Fin n) : ℤ := if P.column i = 0 then 0 else x i
  have still_in {x} (hx : x ∈ P.trips) : still x ∈ P.once.trips := Place.mem_trips.2 fun i => by
    have := Place.mem_trips.1 hx i
    simp only [Place.once, still]
    split <;> omega
  have still_cell (x) : P.once.cell (still x) = P.cell x :=
    congrArg (P.corner + ·) (Finset.sum_congr rfl fun i _ => by
      by_cases h : P.column i = 0 <;> simp [Place.once, still, h])
  have cells : P.cells = P.once.cells := Finset.ext fun p => by
    simp only [Place.mem_cells]
    exact ⟨fun ⟨x, hx, e⟩ => ⟨_, still_in hx, (still_cell x).trans e⟩, fun ⟨x, hx, e⟩ => ⟨x, inside hx, e⟩⟩
  refine ⟨cells, fun p hp => ?_⟩
  obtain ⟨y, hy, rfl⟩ := Place.mem_cells.1 (cells ▸ hp)
  -- a trip reads the cell of `y` exactly when it is `y` but for those loops
  have fiber : P.trips.filter (fun x => P.once.cell y = P.cell x) =
      Fintype.piFinset fun i => if P.column i = 0 then Finset.Ico 0 (P.range i : ℤ) else {y i} := by
    have y0 (i) (h : P.column i = 0) : y i = 0 := Place.trip_zero hy (by simp [Place.once, h])
    ext x
    rw [Finset.mem_filter, Fintype.mem_piFinset]
    constructor
    · rintro ⟨hx, e⟩ i
      split
      · simpa using Place.mem_trips.1 hx i
      · next hi =>
        have := congrFun (place_injective n m P.once proper (still_in hx) hy ((still_cell x).trans e.symm)) i
        simpa [still, hi] using this
    · intro h
      refine ⟨Place.mem_trips.2 fun i => ?_, ?_⟩
      · have := h i
        split at this
        · simpa using this
        · rw [Finset.mem_singleton.1 this]
          exact Place.mem_trips.1 (inside hy) i
      · rw [← still_cell x]
        refine congrArg P.once.cell (funext fun i => ?_)
        have := h i
        by_cases hi : P.column i = 0
        · simp [still, hi, y0]
        · simpa [still, hi, eq_comm] using this
  rw [Place.reads, Multiset.count_map, ← Finset.filter_val, Finset.card_val, fiber, Fintype.card_piFinset, Place.times,
    Finset.prod_filter]
  exact Finset.prod_congr rfl fun i _ => by split <;> simp

theorem same_reads_times : Statement.same_reads_times := by
  intro n k m P Q hP hQ pP pQ
  obtain ⟨cP, tP⟩ := reads_times n m P hP pP
  obtain ⟨cQ, tQ⟩ := reads_times k m Q hQ pQ
  have mem {n} (P : Place n m) (p) : p ∈ P.reads ↔ p ∈ P.cells := by simp [Place.reads, Place.cells]
  have some : P.cell 0 ∈ P.cells := Place.mem_cells.2 ⟨0, Place.zero_trip hP, rfl⟩
  rw [← cP, ← cQ]
  constructor
  · intro h
    have cells : P.cells = Q.cells := Finset.ext fun p => by rw [← mem, ← mem, h]
    exact ⟨cells, by rw [← tP _ some, h, tQ _ (cells ▸ some)]⟩
  · rintro ⟨cells, times⟩
    ext p
    by_cases hp : p ∈ P.cells
    · rw [tP p hp, tQ p (cells ▸ hp), times]
    · rw [Multiset.count_eq_zero.2 ((mem P p).not.2 hp), Multiset.count_eq_zero.2 ((mem Q p).not.2 (cells ▸ hp))]

end NormalForm
