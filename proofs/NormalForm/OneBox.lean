import NormalForm.OneLoop
import NormalForm.OnePlace

/-!
# The box that a set of cells must be

One lemma carries the directions (`corner_or_edge`): a point of a box that is outside some whole-number sums takes an edge
that is outside them at least once, so it is no less than the corner plus that edge. For the box of all cells this says
that each edge is found in turn. For a part it says that its corner and one step along each edge are enough. The extents
rest on a second lemma of the same kind (`far_end`): a sum over a box is greatest at one of its far ends.
-/

namespace NormalForm

variable {k m : ℕ}

/-! ### When a step leads out -/

theorem independent_list {s : List (Point m × ℕ)} : Independent s ↔ LinearIndependent ℤ (s.map (·.1)).get :=
  (linearIndependent_equiv' (finCongr (List.length_map (as := s) (·.1))) (funext fun i => by simp)).symm

theorem independent_get {V : List (Point m)} : LinearIndependent ℤ V.get ↔ Independent (V.map (·, 2)) := by
  rw [independent_list, List.map_map]
  exact iff_of_eq (by rw [show ((·.1) ∘ (·, 2) : Point m → Point m) = id from rfl, List.map_id])

theorem gram_det (V : Fin k → Point m) : LinearIndependent ℤ V ↔ (gram V).det ≠ 0 := independent_det V

/-- The steps of which a multiple is a whole-number sum of `V`. -/
def reached (V : List (Point m)) : Submodule ℤ (Point m) where
  carrier := {w | ∃ c : ℤ, c ≠ 0 ∧ c • w ∈ Submodule.span ℤ {v | v ∈ V}}
  zero_mem' := ⟨1, one_ne_zero, by simp⟩
  add_mem' := by
    rintro v w ⟨a, ha, hv⟩ ⟨b, hb, hw⟩
    refine ⟨a * b, mul_ne_zero ha hb, ?_⟩
    convert Submodule.add_mem _ (Submodule.smul_mem _ b hv) (Submodule.smul_mem _ a hw) using 1
    module
  smul_mem' := by
    rintro a w ⟨c, hc, hw⟩
    exact ⟨c, hc, by rw [smul_comm]; exact Submodule.smul_mem _ _ hw⟩

theorem span_reached {V : List (Point m)} {w : Point m} (h : w ∈ Submodule.span ℤ {v | v ∈ V}) : w ∈ reached V :=
  ⟨1, one_ne_zero, by rwa [one_smul]⟩

theorem edges_two (V : List (Point m)) : edges (V.map (·, 2)) = {v | v ∈ V} := by
  ext v
  simp [edges]

theorem leads_out_cons {V : List (Point m)} {w : Point m} : LeadsOut V w ↔ LinearIndependent ℤ (w :: V).get :=
  (gram_det _).symm

theorem leads_out : Statement.leads_out := fun _ V w h => by
  rw [leads_out_cons, independent_get, List.map_cons, independent_cons, edges_two]
  exact and_iff_right (independent_get.1 h)

theorem leads_out_iff {V : List (Point m)} (h : LinearIndependent ℤ V.get) {w : Point m} :
    LeadsOut V w ↔ w ∉ reached V := by
  rw [leads_out _ V w h]
  exact ⟨fun h ⟨c, hc, hw⟩ => hc (h c hw), fun h c hw => by_contra fun hc => h ⟨c, hc, hw⟩⟩

/-- Directions with one more that leads out are independent. -/
theorem independent_snoc {V : List (Point m)} {w : Point m} (h : LeadsOut V w) :
    LinearIndependent ℤ (V ++ [w]).get := by
  rw [leads_out_cons, independent_get] at h
  exact independent_get.2 (h.perm ((List.perm_append_singleton w V).symm.map _))

/-! ### The least cell of a box outside -/

/-- **A point of a box outside some whole-number sums is no less than the corner plus an edge outside them.** -/
theorem corner_or_edge (K : Submodule ℤ (Point m)) {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m},
    (∀ x ∈ s, 0 < x.1) → Mem p d s → p - d ∈ K ∨ ∃ x ∈ s, x.1 ∉ K ∧ d + x.1 ≤ p
  | [], p, _, h => .inl (by simp [mem_nil.1 h])
  | (v, n) :: s, p, pos, h => by
    obtain ⟨a, _, h⟩ := mem_cons.1 h
    have hv : 0 < v := pos _ List.mem_cons_self
    have pos' := fun x hx => pos x (List.mem_cons_of_mem _ hx)
    have back : p - (a : ℤ) • v ≤ p := sub_le_self _ (zsmul_nonneg hv.le (by omega))
    by_cases out : v ∉ K ∧ 1 ≤ a
    · refine .inr ⟨_, List.mem_cons_self, out.1, ?_⟩
      have h1 : v ≤ (a : ℤ) • v := by simpa using zsmul_le_zsmul_left hv.le (by omega : (1 : ℤ) ≤ a)
      simpa using add_le_add (corner_le pos' h) h1
    · refine (corner_or_edge K pos' h).imp (fun h => ?_) fun ⟨x, hx, h, le⟩ =>
        ⟨x, List.mem_cons_of_mem _ hx, h, le.trans back⟩
      have : (a : ℤ) • v ∈ K := by
        by_cases hv : v ∈ K
        · exact Submodule.smul_mem _ _ hv
        · obtain rfl : a = 0 := by
            by_contra ne
            exact out ⟨hv, by omega⟩
          simp
      convert Submodule.add_mem _ h this using 1
      abel

theorem box_least_outside : Statement.box_least_outside := fun _ b proper canonical c K => by
  have shift (p) (h : b.corner - c ∈ K) : p - c ∈ K ↔ p - b.corner ∈ K := by
    rw [← sub_add_sub_cancel p b.corner c, Submodule.add_mem_iff_left K h]
  refine ⟨fun h => ⟨⟨mem_corner proper.2, h⟩, fun p hp => corner_le canonical.1 hp.1⟩, fun h => ⟨fun x hx out least => ?_,
    fun all => Set.eq_empty_iff_forall_notMem.2 fun p ⟨hp, hK⟩ => ?_⟩⟩
  · refine ⟨⟨mem_edge proper.2 hx, by rwa [shift _ h, add_sub_cancel_left]⟩, fun p ⟨hp, hK⟩ => ?_⟩
    rw [shift _ h] at hK
    obtain ⟨y, hy, out, le⟩ := (corner_or_edge K canonical.1 hp).resolve_left hK
    exact (add_le_add_right (least y hy out) _).trans le
  · rw [shift _ h] at hK
    obtain ⟨y, hy, out, _⟩ := (corner_or_edge K canonical.1 hp).resolve_left hK
    exact out (all y hy)

/-- In rising order, an edge is outside the sums of those before it, and no later one is less. -/
theorem least_later {d : Point m} {s t : List (Point m × ℕ)} {x : Point m × ℕ}
    (two : ∀ y ∈ s ++ x :: t, 2 ≤ y.2) (canonical : (Box.mk d (s ++ x :: t)).Canonical) {K : Submodule ℤ (Point m)}
    (inside : ∀ y ∈ s, y.1 ∈ K) (out : x.1 ∉ K) :
    IsLeast {p | Mem p d (s ++ x :: t) ∧ p - d ∉ K} (d + x.1) := by
  refine ⟨⟨mem_edge two (by simp), by rwa [add_sub_cancel_left]⟩, fun p ⟨hp, hK⟩ => ?_⟩
  obtain ⟨y, hy, out, le⟩ := (corner_or_edge K canonical.1 hp).resolve_left hK
  refine (add_le_add_right ?_ _).trans le
  obtain hy | hy := List.mem_append.1 hy
  · exact absurd (inside y hy) out
  · obtain rfl | hy := List.mem_cons.1 hy
    · exact le_rfl
    · exact ((List.pairwise_cons.1 (List.pairwise_append.1 canonical.2).2.1).1 y hy).le

/-- The first edges and one later edge are independent. -/
theorem later_out {s t : List (Point m × ℕ)} {x : Point m × ℕ} (h : Independent (s ++ x :: t)) :
    LeadsOut (s.map (·.1)) x.1 := by
  have h := h.perm List.perm_middle
  change (gram (List.map (·.1) (x :: s)).get).det ≠ 0
  rw [← gram_det, ← independent_list]
  rw [independent_iff] at h ⊢
  have sub : (x :: s).Sublist (x :: (s ++ t)) := (List.sublist_append_left s t).cons_cons x
  exact ⟨h.1.sublist (sub.map _), h.2.mono fun _ hv => (sub.map _).subset hv⟩

theorem first_independent {s t : List (Point m × ℕ)} (h : Independent (s ++ t)) :
    LinearIndependent ℤ (s.map (·.1)).get := by
  rw [← independent_list]
  rw [independent_iff] at h ⊢
  have sub := List.sublist_append_left s t
  exact ⟨h.1.sublist (sub.map _), h.2.mono fun _ hv => (sub.map _).subset hv⟩

theorem next_edge : Statement.next_edge := by
  rintro _ ⟨d, _⟩ proper canonical s t x rfl
  refine least_later proper.2 canonical (fun y hy => Submodule.subset_span (List.mem_map_of_mem hy)) fun h => ?_
  have := (leads_out _ _ _ (first_independent proper.1)).1 (later_out proper.1) 1 (by simpa using h)
  omega

/-! ### The directions of a box -/

theorem argmin_least {l : List (Point m)} {p : Point m} (h : l.argmin id = some p) : IsLeast {q | q ∈ l} p :=
  ⟨List.argmin_mem h, fun _ hq => not_lt.1 (List.not_lt_of_mem_argmin hq h)⟩

theorem argmin_some {l : List (Point m)} {p : Point m} (h : IsLeast {q | q ∈ l} p) : l.argmin id = some p := by
  obtain e | ⟨q, e⟩ := Option.eq_none_or_eq_some (l.argmin id)
  · exact absurd (List.argmin_eq_none.1 e ▸ h.1) List.not_mem_nil
  · rw [e, (argmin_least e).unique h]

/-- Independent vectors of `m` entries are `m` at most. -/
theorem length_le {V : List (Point m)} (h : LinearIndependent ℤ V.get) : V.length ≤ m := by
  have h : LinearIndependent ℤ (fun i => ofLex (V.get i) : Fin V.length → Fin m → ℤ) := h
  simpa using h.fintype_card_le_finrank

theorem directions_box {cells : List (Point m)} {d : Point m} (t : List (Point m × ℕ)) :
    ∀ (s : List (Point m × ℕ)) (more : ℕ), t.length ≤ more → Independent (s ++ t) → (∀ y ∈ s ++ t, 2 ≤ y.2) →
      (Box.mk d (s ++ t)).Canonical → (∀ p, p ∈ cells ↔ Mem p d (s ++ t)) →
        directions cells d more (s.map (·.1)) = (s ++ t).map (·.1) := by
  induction t with
  | nil =>
    intro s more _ ind _ _ same
    rw [List.append_nil] at ind ⊢
    have none : (cells.filter fun p => LeadsOut (s.map (·.1)) (p - d)) = [] := by
      refine List.filter_eq_nil_iff.2 fun p hp => ?_
      rw [decide_eq_true_eq, leads_out_iff (independent_list.1 ind), not_not]
      exact span_reached (mem_span (List.append_nil s ▸ (same p).1 hp))
    cases more with
    | zero => rfl
    | succ more => rw [directions, none]; rfl
  | cons x t ih =>
    intro s more long ind two canonical same
    obtain ⟨more, rfl⟩ : ∃ k, more = k + 1 := ⟨more - 1, by simp only [List.length_cons] at long; omega⟩
    have first_ind := first_independent ind
    have inside : ∀ y ∈ s, y.1 ∈ reached (s.map (·.1)) := fun y hy =>
      span_reached (Submodule.subset_span (List.mem_map_of_mem hy))
    have least := least_later two canonical inside ((leads_out_iff first_ind).1 (later_out ind))
    have first : (cells.filter fun p => LeadsOut (s.map (·.1)) (p - d)).argmin id = some (d + x.1) := by
      refine argmin_some ?_
      have : {q | q ∈ cells.filter fun p => LeadsOut (s.map (·.1)) (p - d)} =
          {p | Mem p d (s ++ x :: t) ∧ p - d ∉ reached (s.map (·.1))} := Set.ext fun p => by
        rw [Set.mem_ofPred_eq, List.mem_filter, decide_eq_true_eq, same, leads_out_iff first_ind]
        rfl
      rwa [this]
    have e : s ++ x :: t = (s ++ [x]) ++ t := by simp
    rw [e] at ind two canonical same ⊢
    have := ih (s ++ [x]) more (by simpa using long) ind two canonical same
    rw [List.map_append, List.map_singleton] at this
    rw [directions, first, ← this]
    exact congrArg (fun w => directions cells d more (_ ++ [w])) (add_sub_cancel_left d x.1)

/-- The corner and the directions for the cells of a box in canonical spelling. -/
theorem found_box {cells : List (Point m)} {b : Box m} (proper : b.Proper) (canonical : b.Canonical)
    (same : ∀ p, p ∈ cells ↔ p ∈ b.points) :
    leastCell cells = b.corner ∧ directions cells b.corner m [] = b.sides.map (·.1) := by
  constructor
  · rw [leastCell, argmin_some (p := b.corner)]
    · rfl
    · exact ⟨(same _).2 (mem_corner proper.2), fun p hp => corner_le canonical.1 ((same p).1 hp)⟩
  · have := length_le (independent_list.1 proper.1)
    exact directions_box b.sides [] m (by simpa using this) proper.1 proper.2 canonical same

theorem directions_of_box : Statement.directions_of_box := fun m b proper =>
  have ⟨p, c, same⟩ := box_spelling m b proper
  found_box p c same

/-! ### The multiples that a cell takes -/

/-- The multiple of `V i`, before the division by the determinant. It adds up over sums. -/
def taken (V : Fin k → Point m) (i : Fin k) : Point m →+ ℤ :=
  AddMonoidHom.mk' (fun w => Matrix.vecMul (Matrix.mulVec (Matrix.of fun i => ofLex (V i)) (ofLex w)) (gram V).adjugate i)
    fun v w => by rw [ofLex_add, Matrix.mulVec_add, Matrix.add_vecMul]; rfl

theorem multiples_eq (V : Fin k → Point m) (w : Point m) (i : Fin k) :
    multiples V w i = taken V i w / (gram V).det := rfl

theorem taken_sum (V : Fin k → Point m) (x : Fin k → ℤ) (i : Fin k) :
    taken V i (∑ j, x j • V j) = (gram V).det * x i := by
  have rows : ofLex (∑ j, x j • V j) = Matrix.vecMul x (Matrix.of fun i => ofLex (V i)) := by
    rw [Matrix.vecMul_eq_sum]
    rfl
  change Matrix.vecMul (Matrix.mulVec (Matrix.of fun i => ofLex (V i)) (ofLex (∑ j, x j • V j))) (gram V).adjugate i = _
  rw [rows, ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul, Matrix.vecMul_vecMul, ← Matrix.mul_assoc]
  change Matrix.vecMul x (gram V * (gram V).adjugate) i = _
  rw [Matrix.mul_adjugate, Matrix.vecMul_smul, Matrix.vecMul_one]
  rfl

/-- Of independent vectors, the multiples are the ones the sum was made with. -/
theorem multiples_sum {V : Fin k → Point m} (h : LinearIndependent ℤ V) (x : Fin k → ℤ) :
    multiples V (∑ j, x j • V j) = x := funext fun i => by
  rw [multiples_eq, taken_sum, Int.mul_ediv_cancel_left _ ((gram_det V).1 h)]

theorem multiples_zero {V : Fin k → Point m} (h : LinearIndependent ℤ V) : multiples V 0 = 0 := by
  simpa using multiples_sum h 0

/-! ### The nest along independent directions -/

theorem greatest {α : Type} (f : α → ℕ) : ∀ l : List α, (∀ a ∈ l, f a ≤ (l.map f).foldr max 0) ∧
    ((l.map f).foldr max 0 = 0 ∨ ∃ a ∈ l, (l.map f).foldr max 0 = f a)
  | [] => by simp
  | b :: l => by
    obtain ⟨le, at_⟩ := greatest f l
    simp only [List.map_cons, List.foldr_cons]
    refine ⟨fun a ha => ?_, ?_⟩
    · obtain rfl | ha := List.mem_cons.1 ha
      · exact le_max_left _ _
      · exact (le a ha).trans (le_max_right _ _)
    · obtain h | h := le_total (f b) ((l.map f).foldr max 0)
      · rw [max_eq_right h]
        exact at_.imp_right fun ⟨a, ha, e⟩ => ⟨a, List.mem_cons_of_mem _ ha, e⟩
      · rw [max_eq_left h]
        exact .inr ⟨b, List.mem_cons_self, rfl⟩

/-- A multiple that a cell takes is below the range, and the last of the range is taken where it is not the first. -/
theorem along_range (cells : List (Point m)) (c : Point m) (V : List (Point m)) (i : Fin V.length) :
    (∀ p ∈ cells, multiples V.get (p - c) i < (nestAlong cells c V).range i) ∧
      ((nestAlong cells c V).range i = 1 ∨
        ∃ p ∈ cells, (nestAlong cells c V).range i = multiples V.get (p - c) i + 1) := by
  obtain ⟨le, at_⟩ := greatest (fun p => (multiples V.get (p - c) i).toNat) cells
  simp only [nestAlong]
  refine ⟨fun p hp => ?_, ?_⟩
  · have := le p hp
    omega
  · obtain e | ⟨p, hp, e⟩ := at_
    · exact .inl (by rw [e])
    · by_cases h : 0 ≤ multiples V.get (p - c) i
      · exact .inr ⟨p, hp, by rw [e]; push_cast; omega⟩
      · exact .inl (by rw [e]; omega)

theorem reaches_iff {P : Place k m} (h : LinearIndependent ℤ P.column) (p : Point m) : P.Reaches p ↔ p ∈ P.cells := by
  refine ⟨fun ⟨hx, e⟩ => Place.mem_cells.2 ⟨_, Place.mem_trips.2 hx, e⟩, fun hp => ?_⟩
  obtain ⟨x, hx, rfl⟩ := Place.mem_cells.1 hp
  have : multiples P.column (P.cell x - P.corner) = x := by rw [Place.cell, add_sub_cancel_left, multiples_sum h]
  rw [Place.Reaches, this]
  exact ⟨Place.mem_trips.1 hx, rfl⟩

/-- What holds of the directions found so far. -/
structure Found (cells : List (Point m)) (c : Point m) (V : List (Point m)) : Prop where
  independent : LinearIndependent ℤ V.get
  steps : ∀ v ∈ V, c + v ∈ cells ∧ 0 < v
  sorted : V.Pairwise (· < ·)
  before : ∀ v ∈ V, ∀ p ∈ cells, LeadsOut V (p - c) → c + v < p

theorem Found.next {cells : List (Point m)} {c : Point m} (low : ∀ p ∈ cells, c ≤ p) {V : List (Point m)}
    (h : Found cells c V) {q : Point m} (hq : (cells.filter fun p => LeadsOut V (p - c)).argmin id = some q) :
    Found cells c (V ++ [q - c]) := by
  obtain ⟨mem, least⟩ := argmin_least hq
  have mem := List.mem_filter.1 mem
  have out : LeadsOut V (q - c) := by simpa using mem.2
  have ind := independent_snoc out
  have own (v) (hv : v ∈ V ++ [q - c]) : v ∈ reached (V ++ [q - c]) := span_reached (Submodule.subset_span hv)
  refine ⟨ind, fun v hv => ?_, List.pairwise_append.2 ⟨h.sorted, by simp, fun v hv w hw => ?_⟩, fun v hv p hp hout => ?_⟩
  · obtain hv | hv := List.mem_append.1 hv
    · exact h.steps v hv
    · obtain rfl := List.mem_singleton.1 hv
      refine ⟨by simpa using mem.1, sub_pos.2 (lt_of_le_of_ne (low q mem.1) ?_)⟩
      rintro rfl
      exact (leads_out_iff h.independent).1 out (by simp)
  · obtain rfl := List.mem_singleton.1 hw
    exact lt_sub_iff_add_lt'.2 (h.before v hv q mem.1 out)
  · have old : LeadsOut V (p - c) := by
      rw [leads_out_iff ind] at hout
      rw [leads_out_iff h.independent]
      exact fun ⟨a, ha, h⟩ => hout ⟨a, ha, Submodule.span_mono (fun _ hv => List.mem_append_left _ hv) h⟩
    obtain hv | hv := List.mem_append.1 hv
    · exact h.before v hv p hp old
    · obtain rfl := List.mem_singleton.1 hv
      rw [add_sub_cancel]
      refine lt_of_le_of_ne (least (List.mem_filter.2 ⟨hp, by simpa using old⟩)) ?_
      rintro rfl
      exact (leads_out_iff ind).1 hout (own _ (by simp))

theorem found {cells : List (Point m)} {c : Point m} (low : ∀ p ∈ cells, c ≤ p) : ∀ (more : ℕ) (V : List (Point m)),
    Found cells c V → Found cells c (directions cells c more V)
  | 0, _, h => h
  | more + 1, V, h => by
    rw [directions]
    split
    · exact h
    · next q hq => exact found low more _ (h.next low hq)

theorem leastCell_le {cells : List (Point m)} : ∀ p ∈ cells, leastCell cells ≤ p := fun p hp => by
  obtain e | ⟨q, e⟩ := Option.eq_none_or_eq_some (cells.argmin id)
  · exact absurd (List.argmin_eq_none.1 e ▸ hp) List.not_mem_nil
  · rw [leastCell, e]
    exact (argmin_least e).2 hp

theorem leastCell_mem {cells : List (Point m)} (h : cells ≠ []) : leastCell cells ∈ cells := by
  obtain ⟨q, e⟩ := Option.ne_none_iff_exists'.1 (mt List.argmin_eq_none.1 h : cells.argmin id ≠ none)
  rw [leastCell, e]
  exact (argmin_least e).1

theorem nest_found (cells : List (Point m)) :
    Found cells (leastCell cells) (directions cells (leastCell cells) m []) :=
  found leastCell_le _ _ ⟨haveI : IsEmpty (Fin ([] : List (Point m)).length) := Fin.isEmpty
    linearIndependent_empty_type, by simp, .nil, by simp⟩

/-- Each direction is a step to a cell, so each range is two or more. -/
theorem Found.two {cells : List (Point m)} {c : Point m} {V : List (Point m)} (h : Found cells c V) (i : Fin V.length) :
    2 ≤ (nestAlong cells c V).range i := by
  have := (along_range cells c V i).1 _ (h.steps _ (V.get_mem i)).1
  have one : V.get i = ∑ j, (Pi.single i 1 : Fin V.length → ℤ) j • V.get j := by simp [Pi.single_apply, ite_smul]
  rw [add_sub_cancel_left, one, multiples_sum h.independent, Pi.single_eq_same] at this
  omega

theorem Found.edges {cells : List (Point m)} {c : Point m} {V : List (Point m)} (h : Found cells c V) :
    (nestAlong cells c V).box.sides.map (·.1) = V := by
  rw [Place.box, List.filter_eq_self.2 fun i _ => decide_eq_true (h.two i), List.map_map]
  exact List.map_get_finRange V

theorem nest_proper : Statement.nest_proper := fun m cells => by
  have h := nest_found cells
  have edges := h.edges
  refine ⟨(place_proper _ _ _).2 ⟨fun i => two_pos.trans_le (h.two i), ?_⟩, fun s hs => ?_, ?_⟩
  · exact h.independent.comp _ Subtype.val_injective
  · exact (h.steps s.1 (edges ▸ List.mem_map_of_mem hs)).2
  · exact List.pairwise_map.1 (edges.symm ▸ h.sorted)

theorem nest_reaches : Statement.nest_reaches := fun _ cells => reaches_iff (nest_found cells).independent

/-! ### One candidate decides -/

/-- The points of a box by the multiples of its edges. -/
theorem mem_multiples (d : Point m) (s : List (Point m × ℕ)) :
    ∃ n : Fin (s.map (·.1)).length → ℕ, ∀ p, Mem p d s ↔ ∃ x : Fin (s.map (·.1)).length → ℤ,
      (∀ i, 0 ≤ x i ∧ x i < n i) ∧ d + ∑ i, x i • (s.map (·.1)).get i = p := by
  have len := List.length_map (as := s) (·.1)
  let n (i : Fin (s.map (·.1)).length) : ℕ := (s.get (i.cast len)).2
  have e : (List.finRange (s.map (·.1)).length).map (fun i => ((s.map (·.1)).get i, n i)) = s :=
    List.ext_getElem (by simp) fun i _ _ => by simp [n]
  refine ⟨n, fun p => ?_⟩
  conv_lhs => rw [← e]
  simp [mem_sides _ n (List.nodup_finRange _)]

/-- Along the edges of a box, the nest has the cells of the box. -/
theorem along_box {cells : List (Point m)} {b : Box m} (proper : b.Proper) (same : ∀ p, p ∈ cells ↔ p ∈ b.points)
    (p : Point m) : p ∈ (nestAlong cells b.corner (b.sides.map (·.1))).cells ↔ p ∈ cells := by
  obtain ⟨n, points⟩ := mem_multiples b.corner b.sides
  have ind := independent_list.1 proper.1
  have at_ (x) : multiples (b.sides.map (·.1)).get (b.corner + ∑ i, x i • (b.sides.map (·.1)).get i - b.corner) = x := by
    rw [add_sub_cancel_left, multiples_sum ind]
  have corner := (points _).1 (mem_corner proper.2)
  rw [same, Place.mem_cells]
  refine Iff.trans ?_ (points p).symm
  constructor
  · rintro ⟨x, hx, e⟩
    refine ⟨x, fun i => ⟨(Place.mem_trips.1 hx i).1, ?_⟩, e⟩
    have hx := (Place.mem_trips.1 hx i).2
    obtain one | ⟨q, hq, last⟩ := (along_range cells b.corner _ i).2
    · obtain ⟨y, hy, _⟩ := corner
      have := hy i
      omega
    · obtain ⟨y, hy, rfl⟩ := (points q).1 ((same q).1 hq)
      rw [at_] at last
      have := hy i
      omega
  · rintro ⟨x, hx, e⟩
    refine ⟨x, Place.mem_trips.2 fun i => ⟨(hx i).1, ?_⟩, e⟩
    have := (along_range cells b.corner (b.sides.map (·.1)) i).1 _ ((same _).2 ((points _).2 ⟨x, hx, rfl⟩))
    rwa [at_] at this

theorem nest_box (cells : List (Point m)) (p : Point m) : p ∈ (nestOf cells).box.points ↔ p ∈ (nestOf cells).cells :=
  (place_box _ _ _ (nest_proper m cells).1.1 p).symm

theorem nest_finds_cells {cells : List (Point m)} {b : Box m} (proper : b.Proper)
    (same : ∀ p, p ∈ b.points ↔ p ∈ cells) (p : Point m) : p ∈ (nestOf cells).cells ↔ p ∈ cells := by
  obtain ⟨p', c', s'⟩ := box_spelling m b proper
  have same' : ∀ p, p ∈ cells ↔ p ∈ b.spelling.points := fun p => (same p).symm.trans (s' p)
  obtain ⟨hc, hv⟩ := found_box p' c' same'
  rw [nestOf, hc, hv]
  exact along_box p' same' p

theorem nest_finds : Statement.nest_finds := fun m cells b proper same => by
  obtain ⟨p', c', s'⟩ := box_spelling m b proper
  have h := nest_proper m cells
  exact box_unique m _ _ h.1.2 p' h.2 c' fun p =>
    (nest_box cells p).trans ((nest_finds_cells proper same p).trans ((same p).symm.trans (s' p)))

theorem nest_decides : Statement.nest_decides := fun m cells =>
  ⟨fun ⟨_, proper, same⟩ => nest_finds_cells proper same,
    fun h => ⟨_, (nest_proper m cells).1.2, fun p => (nest_box cells p).trans (h p)⟩⟩

/-- A proper place has as many cells as trips. -/
theorem card_cells {P : Place k m} (h : P.Proper) : P.cells.card = ∏ i, P.range i := by
  rw [Place.cells, Finset.card_image_of_injOn (place_injective _ _ P h)]
  simp [Place.trips]

theorem nest_count : Statement.nest_count := fun m cells once inside => by
  have sub : cells.toFinset ⊆ (nestOf cells).cells := fun p hp =>
    (nest_reaches m cells p).1 (inside p (List.mem_toFinset.1 hp))
  rw [← card_cells (nest_proper m cells).1, ← List.toFinset_card_of_nodup once]
  constructor
  · exact fun h => congrArg _ (Finset.ext fun p => by rw [List.mem_toFinset, h])
  · intro h p
    rw [← Finset.eq_of_subset_of_card_le sub h.ge, List.mem_toFinset]

/-! ### The parts as trips of the nest -/

theorem nest_fill_cover : Statement.nest_fill_cover := by
  intro m cells parts some union inside P trips
  have ind : LinearIndependent ℤ P.column := (nest_found cells).independent
  have back (p) (hp : p ∈ cells) : P.cell (multiples P.column (p - P.corner)) = p := (inside p hp).2
  have part (S) (hS : S ∈ parts) : (S.image fun p => multiples P.column (p - P.corner)).image P.cell = S := by
    rw [Finset.image_image]
    exact (Finset.image_congr fun p hp => back p ((union p).2 ⟨S, hS, hp⟩)).trans Finset.image_id
  have trip {x} : x ∈ together trips ↔ ∃ p ∈ cells, multiples P.column (p - P.corner) = x := by
    simp only [mem_together, trips, List.mem_map, exists_exists_and_eq_and, Finset.mem_image, union]
    exact ⟨fun ⟨S, hS, p, hp, e⟩ => ⟨p, ⟨S, hS, hp⟩, e⟩, fun ⟨p, ⟨S, hS, hp⟩, e⟩ => ⟨S, hS, p, hp, e⟩⟩
  have box : P.trips = tripBox 0 fun i => (P.range i : ℤ) := rfl
  -- the corner is a cell, so the cover starts at nought, and the last of each range is taken
  have corner : 0 ∈ together trips := trip.2 ⟨_, leastCell_mem some, 
    (congrArg (multiples P.column) (sub_self P.corner)).trans (multiples_zero ind)⟩
  have sub : together trips ⊆ P.trips := fun x hx => by
    obtain ⟨p, hp, rfl⟩ := trip.1 hx
    exact Place.mem_trips.2 (inside p hp).1
  have ends (i) : first (together trips) i = 0 ∧ past (together trips) i = P.range i := by
    have le := ends_le ⟨0, corner⟩ (box ▸ sub) i
    have zero := mem_tripBox.1 (subset_ends _ corner) i
    simp only [Pi.zero_apply] at le zero
    refine ⟨by omega, ?_⟩
    obtain one | ⟨p, hp, last⟩ := (along_range cells _ _ i).2
    · change P.range i = 1 at one
      omega
    · have := mem_tripBox.1 (subset_ends _ (trip.2 ⟨p, hp, rfl⟩)) i
      change (P.range i : ℤ) = multiples P.column (p - P.corner) i + 1 at last
      omega
  have low : first (together trips) = 0 := funext fun i => (ends i).1
  have high : past (together trips) = fun i => (P.range i : ℤ) := funext fun i => (ends i).2
  have covered : cover trips = P.trips := by rw [cover, low, high, box]
  refine ⟨?_, covered, ?_, ?_⟩
  · rw [List.map_map]
    exact (List.map_congr_left part).trans (List.map_id _)
  · change Place.mk _ (P.cell (first (together trips))) P.column = P
    simp only [low, high, Pi.zero_apply, sub_zero, Int.toNat_natCast]
    rw [show P.cell 0 = P.corner by simp [Place.cell]]
  · have apart : trips.Pairwise Disjoint ↔ parts.Pairwise Disjoint := by
      rw [List.pairwise_map]
      refine List.Pairwise.iff_of_mem fun {S T} hS hT => ?_
      conv_rhs => rw [← part S hS, ← part T hT]
      exact (Finset.disjoint_image (cell_injective ind)).symm
    rw [FillCover, apart]
    refine and_congr_right fun h => ?_
    rw [← fill_iff (apart.2 h), covered]
    have reach (p) (hp : p ∈ cells) : p ∈ P.cells := (nest_reaches _ cells p).1 (inside p hp)
    constructor
    · refine fun all p => ⟨fun hp => ?_, reach p⟩
      obtain ⟨x, hx, rfl⟩ := Place.mem_cells.1 hp
      obtain ⟨q, hq, rfl⟩ := trip.1 (all ▸ hx)
      rwa [back q hq]
    · refine fun all => sub.antisymm fun x hx => trip.2 ⟨P.cell x, (all _).1 (Place.mem_cells.2 ⟨x, hx, rfl⟩), ?_⟩
      exact (congrArg (multiples P.column) (add_sub_cancel_left P.corner _)).trans (multiples_sum ind x)

/-! ### Fewer cells with the same nest -/

/-- `marks` are some of the `cells`, enough to find the least of them outside anything, and the greatest of any sum. -/
structure Enough (marks cells : List (Point m)) : Prop where
  sub : ∀ q ∈ marks, q ∈ cells
  least : ∀ p ∈ cells, ∃ q ∈ marks, q ≤ p
  outside : ∀ (K : Submodule ℤ (Point m)) (c : Point m), ∀ p ∈ cells, p - c ∉ K → ∃ q ∈ marks, q - c ∉ K ∧ q ≤ p
  greatest : ∀ f : Point m →+ ℤ, ∀ p ∈ cells, ∃ q ∈ marks, f p ≤ f q

theorem argmin_enough {l l' : List (Point m)} (sub : ∀ q ∈ l, q ∈ l') (least : ∀ p ∈ l', ∃ q ∈ l, q ≤ p) :
    l.argmin id = l'.argmin id := by
  obtain e | ⟨p, e⟩ := Option.eq_none_or_eq_some (l'.argmin id)
  · rw [e, List.argmin_eq_none]
    exact List.eq_nil_iff_forall_not_mem.2 fun q hq => List.not_mem_nil (List.argmin_eq_none.1 e ▸ sub q hq)
  · obtain ⟨hp, low⟩ := argmin_least e
    obtain ⟨q, hq, le⟩ := least p hp
    obtain rfl := le_antisymm le (low (sub q hq))
    exact (argmin_some ⟨hq, fun r hr => low (sub r hr)⟩).trans e.symm

theorem Enough.directions {marks cells : List (Point m)} (h : Enough marks cells) (c : Point m) :
    ∀ (more : ℕ) (V : List (Point m)), LinearIndependent ℤ V.get →
      directions marks c more V = directions cells c more V
  | 0, _, _ => rfl
  | more + 1, V, ind => by
    have same : (marks.filter fun p => LeadsOut V (p - c)).argmin id =
        (cells.filter fun p => LeadsOut V (p - c)).argmin id := by
      refine argmin_enough (fun q hq => ?_) fun p hp => ?_
      · exact List.mem_filter.2 ⟨h.sub q (List.mem_filter.1 hq).1, (List.mem_filter.1 hq).2⟩
      · obtain ⟨hp, out⟩ := List.mem_filter.1 hp
        obtain ⟨q, hq, out, le⟩ := h.outside (reached V) c p hp ((leads_out_iff ind).1 (by simpa using out))
        exact ⟨q, List.mem_filter.2 ⟨hq, by simpa using (leads_out_iff ind).2 out⟩, le⟩
    rw [NormalForm.directions, NormalForm.directions, same]
    split
    · rfl
    · next q hq =>
      have out := (List.mem_filter.1 (List.argmin_mem hq)).2
      exact h.directions c more _ (independent_snoc (by simpa using out))

theorem div_mono {a b d : ℤ} (h : d * a ≤ d * b) : a / d ≤ b / d := by
  obtain neg | rfl | pos := lt_trichotomy d 0
  · have := Int.ediv_le_ediv (neg_pos.2 neg) (show b ≤ a by nlinarith)
    simpa only [Int.ediv_neg, neg_le_neg_iff] using this
  · simp
  · exact Int.ediv_le_ediv pos (le_of_mul_le_mul_left h pos)

theorem Enough.range {marks cells : List (Point m)} (h : Enough marks cells) (c : Point m) (V : List (Point m)) :
    nestAlong marks c V = nestAlong cells c V := by
  have ranges : (nestAlong marks c V).range = (nestAlong cells c V).range := funext fun i => by
    have low := along_range marks c V i
    have high := along_range cells c V i
    refine le_antisymm ?_ ?_
    · obtain one | ⟨q, hq, e⟩ := low.2
      · rw [one]; exact Nat.le_add_left 1 _
      · have := high.1 q (h.sub q hq)
        omega
    · obtain one | ⟨p, hp, e⟩ := high.2
      · rw [one]; exact Nat.le_add_left 1 _
      · obtain ⟨q, hq, le⟩ := h.greatest ((gram V.get).det • taken V.get i) p hp
        simp only [AddMonoidHom.smul_apply, smul_eq_mul] at le
        have : multiples V.get (p - c) i ≤ multiples V.get (q - c) i := by
          rw [multiples_eq, multiples_eq]
          refine div_mono ?_
          rw [map_sub, map_sub, mul_sub, mul_sub]
          omega
        have := low.1 q hq
        omega
  change Place.mk (nestAlong marks c V).range c V.get = _
  rw [ranges]
  rfl

theorem Enough.nest {marks cells : List (Point m)} (h : Enough marks cells) :
    (⟨_, nestOf marks⟩ : Σ k, Place k m) = ⟨_, nestOf cells⟩ := by
  have corner : leastCell marks = leastCell cells := congrArg (Option.getD · 0) (argmin_enough h.sub h.least)
  rw [nestOf, nestOf, corner, h.directions _ m [] (haveI : IsEmpty (Fin ([] : List (Point m)).length) := Fin.isEmpty
    linearIndependent_empty_type), h.range]

/-- What is true of the nest of the marks is true of the nest of the cells. -/
theorem Enough.transfer {marks cells : List (Point m)} (h : Enough marks cells) (holds : ∀ k, Place k m → Prop) :
    holds _ (nestOf marks) ↔ holds _ (nestOf cells) :=
  iff_of_eq (congrArg (fun P : Σ k, Place k m => holds P.1 P.2) h.nest)

theorem nest_of_set : Statement.nest_of_set := fun _ _ _ same => Enough.nest
  ⟨fun q => (same q).1, fun p hp => ⟨p, (same p).2 hp, le_rfl⟩, fun _ _ p hp out => ⟨p, (same p).2 hp, out, le_rfl⟩,
    fun _ p hp => ⟨p, (same p).2 hp, le_rfl⟩⟩

/-! ### The marks of a part -/

/-- The far ends of the edges with all their sums are points of the box. -/
theorem far_mem {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, (∀ x ∈ s, 2 ≤ x.2) →
    Mem p d (s.map fun x => (((x.2 : ℤ) - 1) • x.1, 2)) → Mem p d s
  | [], _, _, h => h
  | (v, n) :: s, p, two, h => by
    obtain ⟨a, ha, h⟩ := mem_cons.1 h
    have hn : 2 ≤ n := two _ List.mem_cons_self
    refine mem_cons.2 ⟨a * (n - 1), ?_, far_mem (fun x hx => two x (List.mem_cons_of_mem _ hx)) ?_⟩
    · obtain rfl | rfl : a = 0 ∨ a = 1 := by omega
      all_goals omega
    · convert h using 2
      rw [smul_smul]
      push_cast [show 1 ≤ n by omega]
      rfl

/-- **A sum over a box is greatest at one of its far ends.** -/
theorem far_end (f : Point m →+ ℤ) {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, Mem p d s →
    ∃ q, Mem q d (s.map fun x => (((x.2 : ℤ) - 1) • x.1, 2)) ∧ f p ≤ f q
  | [], p, h => ⟨p, h, le_rfl⟩
  | (v, n) :: s, p, h => by
    obtain ⟨a, ha, h⟩ := mem_cons.1 h
    obtain ⟨q, hq, le⟩ := far_end f h
    rw [map_sub, map_zsmul, smul_eq_mul] at le
    obtain down | up := le_total (f v) 0
    · exact ⟨q, mem_cons.2 ⟨0, by omega, by simpa using hq⟩, by nlinarith⟩
    · refine ⟨q + ((n : ℤ) - 1) • v, mem_cons.2 ⟨1, by omega, by simpa using hq⟩, ?_⟩
      rw [map_add, map_zsmul, smul_eq_mul]
      nlinarith

theorem mem_marks {b : Box m} {q : Point m} : q ∈ b.marks ↔ (∃ x ∈ b.spelling.sides, b.spelling.corner + x.1 = q) ∨
    Mem q b.spelling.corner (b.spelling.sides.map fun x => (((x.2 : ℤ) - 1) • x.1, 2)) := by
  rw [Box.marks, List.mem_append, List.mem_map]
  rfl

theorem corner_mark (b : Box m) : b.spelling.corner ∈ b.marks :=
  mem_marks.2 (.inr (mem_corner fun x hx => by
    obtain ⟨y, _, rfl⟩ := List.mem_map.1 hx
    exact le_rfl))

theorem marks_enough_one {b : Box m} (proper : b.Proper) : Enough b.marks b.points := by
  obtain ⟨p', c', same⟩ := box_spelling m b proper
  refine ⟨fun q hq => (same q).2 ?_, fun p hp => ⟨_, corner_mark b, corner_le c'.1 ((same p).1 hp)⟩,
    fun K c p hp out => ?_, fun f p hp => ?_⟩
  · obtain ⟨x, hx, rfl⟩ | h := mem_marks.1 hq
    · exact mem_edge p'.2 hx
    · exact far_mem p'.2 h
  · have hp := (same p).1 hp
    by_cases h : b.spelling.corner - c ∈ K
    · have far : p - b.spelling.corner ∉ K := fun h' => out (by simpa using Submodule.add_mem _ h' h)
      obtain ⟨x, hx, out, le⟩ := (corner_or_edge K c'.1 hp).resolve_left far
      refine ⟨_, mem_marks.2 (.inl ⟨x, hx, rfl⟩), fun h' => out ?_, le⟩
      simpa [add_sub_right_comm] using Submodule.sub_mem _ h' h
    · exact ⟨_, corner_mark b, h, corner_le c'.1 hp⟩
  · obtain ⟨q, hq, le⟩ := far_end f ((same p).1 hp)
    exact ⟨q, mem_marks.2 (.inr hq), le⟩

theorem marks_enough_all {parts : List (Box m)} (proper : ∀ b ∈ parts, b.Proper) :
    Enough (parts.flatMap Box.marks) (parts.flatMap Box.points) := by
  have each := fun b hb => marks_enough_one (proper b hb)
  refine ⟨fun q hq => ?_, fun p hp => ?_, fun K c p hp out => ?_, fun f p hp => ?_⟩
  · obtain ⟨b, hb, hq⟩ := List.mem_flatMap.1 hq
    exact List.mem_flatMap.2 ⟨b, hb, (each b hb).sub q hq⟩
  all_goals obtain ⟨b, hb, hp⟩ := List.mem_flatMap.1 hp
  · obtain ⟨q, hq, h⟩ := (each b hb).least p hp
    exact ⟨q, List.mem_flatMap.2 ⟨b, hb, hq⟩, h⟩
  · obtain ⟨q, hq, h⟩ := (each b hb).outside K c p hp out
    exact ⟨q, List.mem_flatMap.2 ⟨b, hb, hq⟩, h⟩
  · obtain ⟨q, hq, h⟩ := (each b hb).greatest f p hp
    exact ⟨q, List.mem_flatMap.2 ⟨b, hb, hq⟩, h⟩

/-- A nest that reaches the marks of a part reaches its cells. The corner and one step along each edge are whole-number
sums of the directions, so every cell is one, and its multiples are least and greatest at far ends. -/
theorem reaches_part {b : Box m} (proper : b.Proper) {P : Place k m} (ind : LinearIndependent ℤ P.column)
    (marks : ∀ q ∈ b.marks, P.Reaches q) : ∀ p ∈ b.points, P.Reaches p := by
  intro p hp
  obtain ⟨p', c', same⟩ := box_spelling m b proper
  have hp := (same p).1 hp
  let K := Submodule.span ℤ (Set.range P.column)
  have sum {q} (h : P.Reaches q) : q - P.corner = ∑ i, multiples P.column (q - P.corner) i • P.column i := by
    rw [sub_eq_iff_eq_add']
    exact h.2.symm
  have inK {q} (h : P.Reaches q) : q - P.corner ∈ K := by
    rw [sum h]
    exact Submodule.sum_mem _ fun i _ => Submodule.smul_mem _ _ (Submodule.subset_span ⟨i, rfl⟩)
  have corner := inK (marks _ (corner_mark b))
  have whole : p - P.corner ∈ K := by
    rw [← sub_add_sub_cancel p b.spelling.corner]
    refine Submodule.add_mem _ (Submodule.span_le.2 ?_ (mem_span hp)) corner
    intro v hv
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hv
    have := Submodule.sub_mem _ (inK (marks _ (mem_marks.2 (.inl ⟨x, hx, rfl⟩)))) corner
    simpa using this
  obtain ⟨x, hx⟩ := (Submodule.mem_span_range_iff_exists_fun ℤ).1 whole
  have is : multiples P.column (p - P.corner) = x := by rw [← hx, multiples_sum ind]
  have det := (gram_det P.column).1 ind
  -- a mark whose multiple is no less, and one whose multiple is no more
  have between (u : ℤ) (i) : ∃ q ∈ b.marks, u * x i ≤ u * multiples P.column (q - P.corner) i := by
    obtain ⟨q, hq, le⟩ := far_end ((u * (gram P.column).det) • taken P.column i) hp
    have hq := mem_marks.2 (.inr hq)
    refine ⟨q, hq, ?_⟩
    have at_p : taken P.column i p = (gram P.column).det * x i + taken P.column i P.corner := by
      rw [← taken_sum, hx, map_sub, sub_add_cancel]
    have at_q : taken P.column i q =
        (gram P.column).det * multiples P.column (q - P.corner) i + taken P.column i P.corner := by
      rw [← taken_sum, ← sum (marks q hq), map_sub, sub_add_cancel]
    simp only [AddMonoidHom.smul_apply, smul_eq_mul, at_p, at_q] at le
    have pos : 0 < (gram P.column).det * (gram P.column).det := mul_self_pos.2 det
    refine le_of_mul_le_mul_left (a := (gram P.column).det * (gram P.column).det) ?_ pos
    linarith
  refine ⟨fun i => ?_, ?_⟩
  · rw [is]
    obtain ⟨q, hq, le⟩ := between 1 i
    obtain ⟨r, hr, ge⟩ := between (-1) i
    have := (marks q hq).1 i
    have := (marks r hr).1 i
    omega
  · rw [is, Place.cell, hx, add_sub_cancel]

theorem reaches_marks {parts : List (Box m)} (proper : ∀ b ∈ parts, b.Proper) {P : Place k m}
    (ind : LinearIndependent ℤ P.column) :
    (∀ p ∈ parts.flatMap Box.marks, P.Reaches p) ↔ ∀ p ∈ parts.flatMap Box.points, P.Reaches p := by
  refine ⟨fun h p hp => ?_, fun h p hp => h p ((marks_enough_all proper).sub p hp)⟩
  obtain ⟨b, hb, hp⟩ := List.mem_flatMap.1 hp
  exact reaches_part (proper b hb) ind (fun q hq => h q (List.mem_flatMap.2 ⟨b, hb, hq⟩)) p hp

theorem marks_enough : Statement.marks_enough := fun _ _ proper =>
  ⟨(marks_enough_all proper).nest, reaches_marks proper (nest_found _).independent⟩

/-! ### Parts that are together a box -/

theorem box_count : Statement.box_count := by
  rintro m ⟨d, s⟩ ⟨ind, -⟩
  replace ind : Independent s := ind
  have count : ∀ s : List (Point m × ℕ), (Box.points.from_ d s).length = (s.map (·.2)).prod := fun s => by
    induction s with
    | nil => rfl
    | cons x s ih => simp [Box.points.from_, ih]
  refine ⟨?_, count s⟩
  change (Box.points.from_ d s).Nodup
  induction s with
  | nil => simp [Box.points.from_]
  | cons x s ih =>
    obtain ⟨v, n⟩ := x
    refine List.nodup_flatMap.2 ⟨fun a _ => (ih ind.tail).map (add_left_injective _), List.nodup_range.imp ?_⟩
    intro a a' ne p hp hp'
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hp
    obtain ⟨q', hq', e⟩ := List.mem_map.1 hp'
    have step : q + ((a : ℤ) - a') • v = q' := by rw [sub_smul, add_sub, ← e, add_sub_cancel_right]
    have := ind.apart (d := d) hq (by rw [step]; exact hq')
    omega

/-- The rule asks the same of the nest of all cells. -/
theorem rule_iff {parts : List (Box m)} (proper : ∀ b ∈ parts, b.Proper) : AreOneNest parts ↔
    (∀ p ∈ parts.flatMap Box.points, (nestOf (parts.flatMap Box.points)).Reaches p) ∧
      (parts.map Box.count).sum = ∏ i, (nestOf (parts.flatMap Box.points)).range i := by
  have marks : AreOneNest parts ↔ (∀ p ∈ parts.flatMap Box.points, (nestOfParts parts).Reaches p) ∧
      (parts.map Box.count).sum = ∏ i, (nestOfParts parts).range i :=
    and_congr_left' (reaches_marks proper (nest_found _).independent)
  exact marks.trans ((marks_enough_all proper).transfer fun k P =>
    (∀ p ∈ parts.flatMap Box.points, P.Reaches p) ∧ (parts.map Box.count).sum = ∏ i, P.range i)

theorem one_nest : Statement.one_nest := fun m parts proper apart => by
  have once : (parts.flatMap Box.points).Nodup :=
    List.nodup_flatMap.2 ⟨fun b hb => (box_count m b (proper b hb)).1, apart.imp fun h p hp hp' => h p hp hp'⟩
  have length : (parts.flatMap Box.points).length = (parts.map Box.count).sum := by
    rw [List.length_flatMap]
    exact congrArg _ (List.map_congr_left fun b hb => (box_count m b (proper b hb)).2)
  have made (w : Box m) : w.MadeOf parts ↔ ∀ p, p ∈ w.points ↔ p ∈ parts.flatMap Box.points := by
    rw [Box.MadeOf, and_iff_left apart]
    simp only [List.mem_flatMap]
  rw [rule_iff proper, ← length]
  refine (exists_congr fun w => and_congr_right' (made w)).trans ((nest_decides m _).trans ⟨fun h => ?_, fun h => ?_⟩)
  · have inside := fun p hp => (nest_reaches m _ p).2 ((h p).2 hp)
    exact ⟨inside, (nest_count m _ once inside).1 h⟩
  · exact (nest_count m _ once h.1).2 h.2

theorem one_nest_is : Statement.one_nest_is := fun m parts w proper whole made => by
  rw [← nest_finds m (parts.flatMap Box.points) w whole fun p => by rw [made.1, List.mem_flatMap]]
  exact congrArg (fun P : Σ k, Place k m => P.2.box) (marks_enough_all proper).nest

end NormalForm
