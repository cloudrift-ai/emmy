import NormalForm.Bent
import NormalForm.SameCells

/-!
# A place with a threshold in a coordinate is its pieces

Where a function is a line on two pieces it is a line on every part of them, so a cut that takes the longest piece from
the left is never behind another cut. A trip lies in one piece in each coordinate, and the cell adds up coordinate by
coordinate, so everything here is about one coordinate at a time.
-/

namespace NormalForm

variable {n k m : ℕ} {F G : ℕ → Point m}

/-! ### Lines -/

theorem lineOn_iff {t l : ℕ} : LineOn F t l ↔ ∀ u < l, F (t + u) = F t + (u : ℤ) • slope F t l := by
  refine ⟨fun ⟨s, h⟩ u hu => ?_, fun h => ⟨_, h⟩⟩
  rw [h u hu]
  by_cases hl : 2 ≤ l
  · have := h 1 (by omega)
    simp only [slope, hl, ite_true, this]
    simp
  · obtain rfl : u = 0 := by omega
    simp

instance (F : ℕ → Point m) (t l : ℕ) : Decidable (LineOn F t l) := decidable_of_iff _ lineOn_iff.symm

instance (F : ℕ → Point m) (n : ℕ) (lengths : List ℕ) : Decidable (InLines F n lengths) :=
  decidable_of_iff ((∀ l ∈ lengths, 0 < l) ∧ lengths.sum = n ∧ ∀ p ∈ piecesFrom 0 lengths, LineOn F p.1 p.2)
    ⟨fun ⟨pos, sum, line⟩ => ⟨pos, sum, line⟩, fun h => ⟨h.pos, h.sum, h.line⟩⟩

instance (B : Bent n m) (cut : Fin n → List ℕ) : Decidable (B.Cut cut) := inferInstanceAs (Decidable (∀ _, InLines ..))

theorem short_line : Statement.short_line := by
  refine fun m F t l hl => ⟨F (t + 1) - F t, fun u hu => ?_⟩
  obtain rfl | rfl : u = 0 ∨ u = 1 := by omega
  all_goals simp

/-- A function that is a line on a piece is one on every part of it. -/
theorem LineOn.part {t l t' l' : ℕ} (h : LineOn F t l) (ht : t ≤ t') (hl : t' + l' ≤ t + l) : LineOn F t' l' := by
  obtain ⟨s, h⟩ := h
  refine ⟨s, fun u hu => ?_⟩
  have h1 := h (t' - t + u) (by omega)
  have h2 := h (t' - t) (by omega)
  rw [show t + (t' - t + u) = t' + u by omega] at h1
  rw [show t + (t' - t) = t' by omega] at h2
  rw [h1, h2]
  push_cast
  rw [add_smul, add_assoc]

/-- Whether the piece can take the next number. -/
theorem lineOn_succ {t l : ℕ} (pos : 0 < l) (h : LineOn F t l) :
    l = 1 ∨ F (t + l) = F t + (l : ℤ) • slope F t l ↔ LineOn F t (l + 1) := by
  constructor
  · rintro (rfl | e)
    · exact short_line _ _ _ _ le_rfl
    · refine ⟨slope F t l, fun u hu => ?_⟩
      obtain rfl | hu : u = l ∨ u < l := by omega
      · exact e
      · exact lineOn_iff.1 h u hu
  · intro h
    refine or_iff_not_imp_left.2 fun ne => ?_
    have := lineOn_iff.1 h l (by omega)
    rwa [show slope F t (l + 1) = slope F t l by simp [slope, show 2 ≤ l by omega, show 2 ≤ l + 1 by omega]] at this

/-! ### The coarsest cut -/

/-- The lengths cut `t..n` into lines, and no piece can take the next number. -/
structure Longest (F : ℕ → Point m) (t n : ℕ) (lengths : List ℕ) : Prop where
  pos : ∀ l ∈ lengths, 0 < l
  sum : t + lengths.sum = n
  line : ∀ p ∈ piecesFrom t lengths, LineOn F p.1 p.2
  stop : ∀ p ∈ piecesFrom t lengths, p.1 + p.2 < n → ¬ LineOn F p.1 (p.2 + 1)

theorem longest_cons {t n l : ℕ} {ls : List ℕ} : Longest F t n (l :: ls) ↔
    0 < l ∧ LineOn F t l ∧ (t + l < n → ¬ LineOn F t (l + 1)) ∧ Longest F (t + l) n ls := by
  constructor
  · rintro ⟨pos, sum, line, stop⟩
    simp only [piecesFrom, List.forall_mem_cons, List.sum_cons] at pos sum line stop
    exact ⟨pos.1, line.1, stop.1, pos.2, by omega, line.2, stop.2⟩
  · rintro ⟨h1, h2, h3, pos, sum, line, stop⟩
    refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [piecesFrom, List.forall_mem_cons, List.sum_cons]
    exacts [⟨h1, pos⟩, by omega, ⟨h2, line⟩, ⟨h3, stop⟩]

theorem longest_nil {t n : ℕ} : Longest F t n [] ↔ t = n :=
  ⟨fun h => by simpa using h.sum, fun h => ⟨by simp, by simpa using h, by simp [piecesFrom], by simp [piecesFrom]⟩⟩

theorem longest_grow : ∀ (left t l : ℕ), 0 < l → LineOn F t l → Longest F t (t + l + left) (coarsest.grow F t l left)
  | 0, t, l, pos, h => longest_cons.2 ⟨pos, h, fun h => by omega, longest_nil.2 rfl⟩
  | left + 1, t, l, pos, h => by
    rw [coarsest.grow]
    split
    · next yes =>
      have h := (lineOn_succ pos h).1 yes
      simpa only [Nat.add_assoc, Nat.add_comm 1] using longest_grow left t (l + 1) (by omega) h
    · next no =>
      refine longest_cons.2 ⟨pos, h, fun _ => mt (lineOn_succ pos h).2 no, ?_⟩
      simpa only [Nat.add_assoc, Nat.add_comm 1] using
        longest_grow left (t + l) 1 one_pos (short_line _ _ _ _ one_le_two)

theorem longest_coarsest (F : ℕ → Point m) : ∀ n, Longest F 0 n (coarsest F n)
  | 0 => longest_nil.2 rfl
  | n + 1 => by simpa [Nat.add_comm, coarsest] using longest_grow n 0 1 one_pos (short_line m F _ _ one_le_two)

theorem Longest.unique : ∀ {ls gs : List ℕ} {t n : ℕ}, Longest F t n ls → Longest F t n gs → ls = gs
  | [], [], _, _, _, _ => rfl
  | [], g :: gs, t, n, h, h' => by
    have := longest_nil.1 h
    have := h'.sum
    have := (longest_cons.1 h').1
    simp only [List.sum_cons] at *
    omega
  | l :: ls, [], t, n, h, h' => by
    have := longest_nil.1 h'
    have := h.sum
    have := (longest_cons.1 h).1
    simp only [List.sum_cons] at *
    omega
  | l :: ls, g :: gs, t, n, h, h' => by
    have s := h.sum
    have s' := h'.sum
    obtain ⟨-, line, stop, rest⟩ := longest_cons.1 h
    obtain ⟨-, line', stop', rest'⟩ := longest_cons.1 h'
    simp only [List.sum_cons] at s s'
    obtain rfl : l = g := by
      by_contra ne
      obtain lt | lt := Nat.lt_or_gt_of_ne ne
      · exact stop (by omega) (line'.part le_rfl (by omega))
      · exact stop' (by omega) (line.part le_rfl (by omega))
    rw [rest.unique rest']

theorem coarsest_inLines (F : ℕ → Point m) (n : ℕ) : InLines F n (coarsest F n) :=
  let h := longest_coarsest F n
  ⟨h.pos, by simpa using h.sum, h.line⟩

theorem coarsest_cut (B : Bent n m) : B.Cut B.coarsest := fun _ => coarsest_inLines _ _

theorem coarsest_unique : Statement.coarsest_unique := by
  intro m F n lengths
  constructor
  · rintro rfl
    exact ⟨coarsest_inLines F n, (longest_coarsest F n).stop⟩
  · rintro ⟨h, stop⟩
    exact Longest.unique ⟨h.pos, by simpa using h.sum, h.line, stop⟩ (longest_coarsest F n)

/-- The longest pieces from `t'` on are no more than the pieces of any cut from `t` on, where `t` is not past `t'`. -/
theorem Longest.fewest {n : ℕ} : ∀ {ls gs : List ℕ} {t t' : ℕ}, t ≤ t' → t + ls.sum = n →
    (∀ p ∈ piecesFrom t ls, LineOn F p.1 p.2) → Longest F t' n gs → gs.length ≤ ls.length
  | _, [], _, _, _, _, _, _ => Nat.zero_le _
  | [], g :: gs, t, t', le, sum, _, h => by
    have := h.sum
    have := (longest_cons.1 h).1
    simp only [List.sum_cons, List.sum_nil] at *
    omega
  | l :: ls, g :: gs, t, t', le, sum, line, h => by
    have s := h.sum
    obtain ⟨-, -, stop, rest⟩ := longest_cons.1 h
    simp only [piecesFrom, List.forall_mem_cons, List.sum_cons] at line sum s
    refine Nat.succ_le_succ (fewest (t := t + l) (t' := t' + g) ?_ (by omega) line.2 rest)
    by_contra lt
    exact stop (by omega) (line.1.part le (by omega))

theorem coarsest_fewest : Statement.coarsest_fewest := fun m F n _ h =>
  (longest_coarsest F n).fewest le_rfl (by simpa using h.sum) h.line

theorem coarsest_line : Statement.coarsest_line := by
  intro m F n pos
  rw [eq_comm, coarsest_unique]
  constructor
  · exact fun h => h.1.line (0, n) (by simp [piecesFrom])
  · exact fun h => ⟨⟨by simpa, by simp, by simpa [piecesFrom]⟩, by simp [piecesFrom]⟩

/-! ### The pieces of a range -/

theorem piece_inside : ∀ {ls : List ℕ} {t : ℕ} {p : ℕ × ℕ}, p ∈ piecesFrom t ls → t ≤ p.1 ∧ p.1 + p.2 ≤ t + ls.sum
  | [], _, _, h => by simp [piecesFrom] at h
  | l :: ls, t, p, h => by
    rw [List.sum_cons]
    obtain rfl | h := List.mem_cons.1 h
    · exact ⟨le_rfl, by dsimp only; omega⟩
    · have := piece_inside h
      omega

/-- Every number of the range lies in one piece. -/
theorem piece_of : ∀ {ls : List ℕ} {t u : ℕ}, t ≤ u → u < t + ls.sum →
    ∃! p, p ∈ piecesFrom t ls ∧ p.1 ≤ u ∧ u < p.1 + p.2
  | [], t, u, h, h' => by simp at h'; omega
  | l :: ls, t, u, h, h' => by
    rw [List.sum_cons] at h'
    by_cases hu : u < t + l
    · refine ⟨(t, l), ⟨List.mem_cons_self, h, hu⟩, fun p ⟨hp, h1, h2⟩ => ?_⟩
      refine (List.mem_cons.1 hp).resolve_right fun hp => ?_
      have := piece_inside hp
      omega
    · obtain ⟨p, ⟨hp, hu'⟩, one⟩ := piece_of (ls := ls) (t := t + l) (u := u) (by omega) (by omega)
      refine ⟨p, ⟨List.mem_cons_of_mem _ hp, hu'⟩, fun q ⟨hq, hq'⟩ => one q ⟨?_, hq'⟩⟩
      refine (List.mem_cons.1 hq).resolve_left ?_
      rintro rfl
      exact hu hq'.2

theorem piecesFrom_length : ∀ (ls : List ℕ) (t : ℕ), (piecesFrom t ls).length = ls.length
  | [], _ => rfl
  | l :: ls, t => congrArg Nat.succ (piecesFrom_length ls (t + l))

theorem piece_pos : ∀ {ls : List ℕ} {t : ℕ} {p : ℕ × ℕ}, (∀ l ∈ ls, 0 < l) → p ∈ piecesFrom t ls → 0 < p.2
  | l :: ls, t, p, pos, h => by
    rw [List.forall_mem_cons] at pos
    obtain rfl | h := List.mem_cons.1 h
    exacts [pos.1, piece_pos pos.2 h]

theorem piecesFrom_nodup : ∀ {ls : List ℕ} {t : ℕ}, (∀ l ∈ ls, 0 < l) → (piecesFrom t ls).Nodup
  | [], _, _ => List.nodup_nil
  | l :: ls, t, pos => by
    rw [List.forall_mem_cons] at pos
    refine List.nodup_cons.2 ⟨fun h => ?_, piecesFrom_nodup pos.2⟩
    have := (piece_inside h).1
    dsimp only at this
    omega

/-! ### The pieces of a place -/

theorem mem_pieces {cut : Fin n → List ℕ} {p : Fin n → ℕ × ℕ} : p ∈ piecesOf cut ↔ ∀ i, p i ∈ piecesFrom 0 (cut i) := by
  simp [piecesOf]

theorem mem_bent {B : Bent n m} {x : Fin n → ℤ} : x ∈ B.trips ↔ ∀ i, 0 ≤ x i ∧ x i < B.range i := by simp [Bent.trips]

/-- The numbers of a coordinate that a trip of the piece `p` passes in the whole. -/
theorem mem_piece {B : Bent n m} {p : Fin n → ℕ × ℕ} {x : Fin n → ℤ} :
    x - first p ∈ (B.piece p).trips ↔ ∀ i, (p i).1 ≤ x i ∧ x i < (p i).1 + (p i).2 := by
  simp only [Place.mem_trips, first, Bent.piece, Pi.sub_apply]
  exact forall_congr' fun i => by omega

theorem pieces_number : Statement.pieces_number := by
  intro n m B cut h
  rw [piecesOf, Fintype.card_piFinset]
  exact Finset.prod_congr rfl fun i _ => by
    rw [List.toFinset_card_of_nodup (piecesFrom_nodup (h i).pos), piecesFrom_length]

theorem bent_trips : Statement.bent_trips := by
  intro n m B cut h
  constructor
  · intro x hx
    have hx := mem_bent.1 hx
    have one (i) := piece_of (ls := cut i) (t := 0) (u := (x i).toNat) (Nat.zero_le _) (by
      have := hx i; have := (h i).sum; omega)
    choose p hp unique using one
    refine ⟨p, ⟨mem_pieces.2 fun i => (hp i).1, mem_piece.2 fun i => ?_⟩, fun q ⟨hq, hq'⟩ => funext fun i => ?_⟩
    · have := (hp i).2; have := hx i; omega
    · refine unique i (q i) ⟨mem_pieces.1 hq i, ?_⟩
      have := mem_piece.1 hq' i; omega
  · intro p hp y hy
    have hy := Place.mem_trips.1 hy
    constructor
    · refine mem_bent.2 fun i => ?_
      have := hy i
      have := piece_inside (mem_pieces.1 hp i)
      have := (h i).sum
      simp only [Bent.piece, first, Pi.add_apply] at *
      omega
    · simp only [Bent.cell, Bent.piece, Place.cell, add_assoc, ← Finset.sum_add_distrib]
      refine congrArg _ (Finset.sum_congr rfl fun i _ => ?_)
      obtain ⟨h0, h1⟩ : 0 ≤ y i ∧ y i < (p i).2 := hy i
      have := lineOn_iff.1 ((h i).line _ (mem_pieces.1 hp i)) (y i).toNat (by omega)
      rw [Int.toNat_of_nonneg h0] at this
      simp only [first, Pi.add_apply, Int.toNat_natCast]
      rw [show (y i + ((p i).1 : ℤ)).toNat = (p i).1 + (y i).toNat by omega, this]

/-- The trips are those of the pieces, one after the other. -/
theorem trips_split {B : Bent n m} {cut : Fin n → List ℕ} (h : B.Cut cut) :
    B.reads = ∑ p ∈ piecesOf cut, (B.piece p).reads := by
  have split : B.trips = (piecesOf cut).biUnion fun p => (B.piece p).trips.map (addRightEmbedding (first p)) := by
    ext x
    simp only [Finset.mem_biUnion, Finset.mem_map, addRightEmbedding_apply]
    constructor
    · intro hx
      obtain ⟨p, ⟨hp, hp'⟩, -⟩ := (bent_trips n m B cut h).1 x hx
      exact ⟨p, hp, _, hp', sub_add_cancel ..⟩
    · rintro ⟨p, hp, y, hy, rfl⟩
      exact ((bent_trips n m B cut h).2 p hp y hy).1
  have apart : ((piecesOf cut : Finset _) : Set (Fin n → ℕ × ℕ)).PairwiseDisjoint
      fun p => (B.piece p).trips.map (addRightEmbedding (first p)) := by
    intro p hp q hq ne
    refine Finset.disjoint_left.2 fun x hx hx' => ne ?_
    simp only [Finset.mem_map, addRightEmbedding_apply] at hx hx'
    obtain ⟨y, hy, rfl⟩ := hx
    obtain ⟨z, hz, e⟩ := hx'
    refine ((bent_trips n m B cut h).1 _ ((bent_trips n m B cut h).2 p hp y hy).1).unique ⟨hp, ?_⟩ ⟨hq, ?_⟩
    · rwa [add_sub_cancel_right]
    · rwa [← e, add_sub_cancel_right]
  rw [Bent.reads, split, ← Finset.disjiUnion_eq_biUnion _ _ apart, Finset.disjiUnion_val, Multiset.map_bind,
    Finset.sum, Multiset.bind, Multiset.join]
  refine congrArg _ (Multiset.map_congr rfl fun p hp => ?_)
  rw [Finset.map_val, Multiset.map_map]
  exact Multiset.map_congr rfl fun y hy => ((bent_trips n m B cut h).2 p hp y hy).2

theorem bent_reads : Statement.bent_reads := fun _ _ _ _ h => trips_split h

theorem mem_bent_cells {B : Bent n m} {c : Point m} : c ∈ B.cells ↔ ∃ x ∈ B.trips, B.cell x = c := by
  simp [Bent.cells]

theorem bent_cells : Statement.bent_cells := by
  intro n m B cut h
  ext c
  simp only [mem_bent_cells, Finset.mem_biUnion, Place.mem_cells]
  constructor
  · rintro ⟨x, hx, rfl⟩
    obtain ⟨p, ⟨hp, hp'⟩, -⟩ := (bent_trips n m B cut h).1 x hx
    exact ⟨p, hp, _, hp', by rw [← ((bent_trips n m B cut h).2 p hp _ hp').2, sub_add_cancel]⟩
  · rintro ⟨p, hp, y, hy, rfl⟩
    exact ⟨_, (bent_trips n m B cut h).2 p hp y hy⟩

/-! ### The cut is fixed by the place -/

/-- Functions whose values below `n` differ by one number are lines on the same pieces, with the same steps. -/
theorem lineOn_moved {n : ℕ} {z : Point m} (h : ∀ t < n, G t = F t + z) {t l : ℕ} (le : t + l ≤ n) :
    LineOn F t l → LineOn G t l := fun ⟨s, line⟩ => ⟨s, fun u hu => by
  rw [h _ (by omega), h _ (by omega), line u hu]
  abel⟩

theorem slope_moved {n : ℕ} {z : Point m} (h : ∀ t < n, G t = F t + z) {t l : ℕ} (le : t + l ≤ n) :
    slope F t l = slope G t l := by
  unfold slope
  split
  · rw [h _ (by omega), h _ (by omega), add_sub_add_right_eq_sub]
  · rfl

theorem coarsest_moved {n : ℕ} {z : Point m} (h : ∀ t < n, G t = F t + z) : coarsest F n = coarsest G n := by
  have back : ∀ t < n, F t = G t + -z := fun t ht => by rw [h t ht, add_neg_cancel_right]
  have long := longest_coarsest F n
  have sum := long.sum
  refine Longest.unique ⟨long.pos, sum, fun p hp => ?_, fun p hp lt line => ?_⟩ (longest_coarsest G n)
  · have := piece_inside hp
    exact lineOn_moved h (by omega) (long.line p hp)
  · exact long.stop p hp lt (lineOn_moved back (by omega) line)

theorem coarsest_values : Statement.coarsest_values := fun _ _ _ _ h => coarsest_moved (z := 0) fun t ht => by
  rw [h t ht, add_zero]

theorem coarsest_fixed : Statement.coarsest_fixed := by
  intro n m B C pos range same
  -- with the other coordinates at 0, the parts of `i` in the two places differ by one number
  have moved (i : Fin n) : ∀ t < B.range i, C.part i t = B.part i t + (C.part i 0 - B.part i 0) := by
    intro t ht
    have at_ (t : ℕ) (ht : t < B.range i) := same (Pi.single i t) (mem_bent.2 fun l => by
      by_cases e : l = i
      · subst e; simpa using ht
      · simpa [e] using pos l)
    have cell (D : Bent n m) (t : ℕ) : D.cell (Pi.single i t) =
        D.corner + (D.part i t + ∑ l ∈ Finset.univ.erase i, D.part l 0) := by
      rw [Bent.cell, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      simp only [Pi.single_eq_same, Int.toNat_natCast]
      rw [Finset.sum_congr rfl fun l hl => by rw [Pi.single_eq_of_ne (Finset.ne_of_mem_erase hl), Int.toNat_zero]]
    have h1 := at_ t ht
    have h0 := at_ 0 (pos i)
    rw [cell, cell] at h1 h0
    have : C.part i t - B.part i t = C.part i 0 - B.part i 0 := by
      have e1 : C.part i t - B.part i t = B.corner - C.corner +
          (∑ l ∈ Finset.univ.erase i, B.part l 0 - ∑ l ∈ Finset.univ.erase i, C.part l 0) := by
        rw [← sub_eq_zero] at h1 ⊢; rw [← neg_eq_zero, ← h1]; abel
      have e0 : C.part i 0 - B.part i 0 = B.corner - C.corner +
          (∑ l ∈ Finset.univ.erase i, B.part l 0 - ∑ l ∈ Finset.univ.erase i, C.part l 0) := by
        rw [← sub_eq_zero] at h0 ⊢; rw [← neg_eq_zero, ← h0]; abel
      rw [e1, e0]
    rw [← this, add_sub_cancel]
  refine ⟨funext fun i => ?_, fun cut h p hp => ?_⟩
  · rw [Bent.coarsest, Bent.coarsest, ← range]
    exact coarsest_moved (moved i)
  · have inside (i) := piece_inside (mem_pieces.1 hp i)
    have start : first p ∈ B.trips := by
      refine mem_bent.2 fun i => ?_
      have := inside i
      have := piece_pos (h i).pos (mem_pieces.1 hp i)
      have := (h i).sum
      simp only [first]
      omega
    have columns (i) : slope (B.part i) (p i).1 (p i).2 = slope (C.part i) (p i).1 (p i).2 :=
      slope_moved (moved i) (by have := inside i; have := (h i).sum; omega)
    simp only [Bent.piece, same _ start, columns]

theorem place_one_piece : Statement.place_one_piece := by
  intro n m P pos
  refine ⟨rfl, fun x hx => ?_, funext fun i => ?_⟩
  · refine congrArg _ (Finset.sum_congr rfl fun i _ => ?_)
    have := Place.mem_trips.1 hx i
    simp only [Place.asBent, Int.toNat_of_nonneg this.1]
  · exact (coarsest_line _ _ _ (pos i)).2 ⟨P.column i, fun u _ => by simp [Place.asBent]⟩

end NormalForm
