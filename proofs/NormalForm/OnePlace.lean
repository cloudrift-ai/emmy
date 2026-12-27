import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.RingTheory.Localization.Module
import NormalForm.SameCells

/-!
# When two places are one place

The ways two boxes make one are a count along one edge: the steps along it are divided between the parts. That there is no
other way is read off the faces of the box. Take a linear function that is zero on one edge and not on the others. Its
least points in a box are a row along that edge. In the two boxes together they are that row too, unless the step
between the corners goes along the edge. So where the step goes along no edge, the box of both has all the edges of one,
and is no larger. Where it goes along one, the question is about two rows of integers.
-/

namespace NormalForm

variable {m : ℕ}

/-! ### The ways -/

theorem independent_vector {v : Point m} {n : ℕ} {s : List (Point m × ℕ)} : Independent ((v, n) :: s) ↔
    LinearIndependent ℤ (Fin.cons v fun i : Fin s.length => s[i].1 : Fin (s.length + 1) → Point m) :=
  iff_of_eq (congrArg (fun f => LinearIndependent ℤ f) (funext fun i => Fin.cases rfl (fun _ => rfl) i))

theorem independent_cons {v : Point m} {n : ℕ} {s : List (Point m × ℕ)} :
    Independent ((v, n) :: s) ↔ Independent s ∧ ∀ c : ℤ, c • v ∈ Submodule.span ℤ (edges s) → c = 0 := by
  refine ⟨fun h => ⟨h.tail, fun c hc => h.head hc⟩, fun ⟨hs, h⟩ => ?_⟩
  have range : Set.range (fun i : Fin s.length => s[i].1) = edges s := by
    ext w
    simp [edges, List.mem_iff_getElem, Fin.exists_iff]
  refine independent_vector.2 (LinearIndependent.finCons' v _ hs fun c y hy e => h c ?_)
  rw [eq_neg_of_add_eq_zero_left e]
  exact range ▸ Submodule.neg_mem _ hy

/-- The parts divide the steps along the edge `v`: part `i` takes the steps `a` with `takes i a`. -/
theorem made_row {b v : Point m} {N k : ℕ} {s : List (Point m × ℕ)} (hi : Independent ((v, N) :: s))
    (part : ℕ → Box m) (takes : ℕ → ℕ → Prop)
    (points : ∀ i < k, ∀ p, p ∈ (part i).points ↔ ∃ a : ℕ, takes i a ∧ Mem (p - (a : ℤ) • v) b s)
    (all : ∀ a, a < N ↔ ∃ i < k, takes i a) (once : ∀ i < k, ∀ j < k, ∀ a, takes i a → takes j a → i = j) :
    (Box.mk b ((v, N) :: s)).MadeOf ((List.range k).map part) := by
  refine ⟨fun p => mem_cons.trans ?_, List.pairwise_map.2 ?_⟩
  · simp only [List.mem_map, List.mem_range, exists_exists_and_eq_and, all]
    constructor
    · rintro ⟨a, ⟨i, hi, ha⟩, h⟩
      exact ⟨i, hi, (points i hi p).2 ⟨a, ha, h⟩⟩
    · rintro ⟨i, hi, h⟩
      obtain ⟨a, ha, h⟩ := (points i hi p).1 h
      exact ⟨a, ⟨i, hi, ha⟩, h⟩
  · refine List.nodup_range.imp_of_mem fun {i j} hi' hj' ne p h h' => ne ?_
    rw [List.mem_range] at hi' hj'
    obtain ⟨a, ha, h⟩ := (points i hi' p).1 h
    obtain ⟨a', ha', h'⟩ := (points j hj' p).1 h'
    have := hi.apart (c := a - a') h (by convert h' using 1; module)
    obtain rfl : a = a' := by omega
    exact once i hi' j hj' a ha ha'

theorem proper_cons {b c v w : Point m} {n k : ℕ} {s : List (Point m × ℕ)} (h : (Box.mk b ((v, n) :: s)).Proper)
    (hk : 2 ≤ k) (hw : Independent ((v, n) :: s) → Independent ((w, k) :: s)) :
    (Box.mk c ((w, k) :: s)).Proper :=
  ⟨hw h.1, fun x hx => (List.mem_cons.1 hx).elim (fun e => e ▸ hk) fun hx => h.2 x (List.mem_cons_of_mem _ hx)⟩

theorem extent {v : Point m} {n k : ℕ} {s : List (Point m × ℕ)} (h : Independent ((v, n) :: s)) :
    Independent ((v, k) :: s) := independent_cons.2 (independent_cons.1 h)

theorem first_extent {b v : Point m} {n : ℕ} {s : List (Point m × ℕ)} (h : (Box.mk b ((v, n) :: s)).Proper) : 2 ≤ n :=
  h.2 _ List.mem_cons_self

theorem box_order : Statement.box_order := by
  intro m b s t h
  exact ⟨fun p => mem_perm h, ⟨fun hs => ⟨Independent.perm h hs.1, fun x hx => hs.2 x (h.mem_iff.2 hx)⟩,
    fun ht => ⟨Independent.perm h.symm ht.1, fun x hx => ht.2 x (h.mem_iff.1 hx)⟩⟩⟩

theorem box_end_to_end : Statement.box_end_to_end := by
  intro m b v n k s h
  have two := first_extent h
  refine ⟨proper_cons h (by omega) extent, ?_⟩
  refine made_row (k := 2) (extent h.1) (fun i => if i = 0 then ⟨b, (v, n) :: s⟩ else ⟨b + (n : ℤ) • v, (v, k) :: s⟩)
    (fun i a => if i = 0 then a < n else n ≤ a ∧ a < n + k) (fun i hi p => ?_) (fun a => ?_) fun i hi j hj a => ?_
  · obtain rfl | rfl : i = 0 ∨ i = 1 := by omega
    · exact mem_cons
    · refine Iff.trans (b := ∃ a < k, Mem (p - (a : ℤ) • v - (n : ℤ) • v) b s) ?_ ?_
      · exact (mem_cons (d := b + (n : ℤ) • v)).trans (by simp only [mem_move])
      constructor
      · rintro ⟨a, ha, h⟩
        exact ⟨n + a, by simp [ha], by convert h using 1; push_cast; module⟩
      · rintro ⟨a, ha, h⟩
        simp only [one_ne_zero, ite_false] at ha
        refine ⟨a - n, by omega, ?_⟩
        convert h using 1
        rw [Nat.cast_sub ha.1]
        module
  · constructor
    · intro ha
      by_cases hn : a < n
      · exact ⟨0, by simp, by simpa⟩
      · exact ⟨1, by simp, by simpa using ⟨by omega, ha⟩⟩
    · rintro ⟨i, _, h⟩
      split at h <;> omega
  · split <;> split <;> omega

theorem box_row_new : Statement.box_row_new := by
  intro m b t k s h
  refine made_row h.1 _ (fun i a => a = i) (fun i _ p => ?_) (fun a => by simp) fun i _ j _ a hi hj => hi.symm.trans hj
  exact mem_move.symm.trans (by simp)

theorem box_new_side : Statement.box_new_side := by
  intro m b c s hs
  refine ⟨⟨fun h => independent_vector.1 h.1, fun h => ⟨independent_vector.2 h, ?_⟩⟩, fun h => ?_⟩
  · exact fun x hx => (List.mem_cons.1 hx).elim (fun e => by rw [e]) (hs.2 x)
  · simpa [List.range_succ] using box_row_new m b (c - b) 2 s h

theorem box_row_end : Statement.box_row_end := by
  intro m b v n k s hk h
  have two := first_extent h
  refine ⟨proper_cons h (by nlinarith) extent, ?_⟩
  refine made_row (extent h.1) _ (fun i a => ∃ a' < n, a = i * n + a') (fun i _ p => mem_cons.trans ?_) (fun a => ?_)
    fun i _ j _ a => ?_
  · simp only [← mem_move]
    constructor
    · rintro ⟨a, ha, h⟩
      exact ⟨i * n + a, ⟨a, ha, rfl⟩, by convert h using 1; push_cast; module⟩
    · rintro ⟨_, ⟨a, ha, rfl⟩, h⟩
      exact ⟨a, ha, by convert h using 1; push_cast; module⟩
  · constructor
    · intro ha
      exact ⟨a / n, Nat.div_lt_of_lt_mul (by rwa [mul_comm]), a % n, Nat.mod_lt _ (by omega), (Nat.div_add_mod' a n).symm⟩
    · rintro ⟨i, hi, a', ha', rfl⟩
      nlinarith
  · rintro ⟨x, hx, rfl⟩ ⟨y, hy, e⟩
    have hi := congrArg (· / n) e
    simpa [Nat.mul_add_div, Nat.add_div, Nat.div_eq_of_lt, hx, hy, mul_comm, show 0 < n by omega,
      Nat.mul_add_div (show 0 < n by omega)] using hi

theorem box_interleaved : Statement.box_interleaved := by
  intro m b h n s hp
  have two := first_extent hp
  have half (i : Independent (((2 : ℤ) • h, n) :: s)) : Independent ((h, 2 * n) :: s) := by
    rw [independent_cons] at i ⊢
    exact ⟨i.1, fun c hc => i.2 c (by rw [smul_comm]; exact Submodule.smul_mem _ _ hc)⟩
  refine ⟨proper_cons hp (by omega) half, ?_⟩
  refine made_row (k := 2) (half hp.1)
    (fun i => if i = 0 then ⟨b, ((2 : ℤ) • h, n) :: s⟩ else ⟨b + h, ((2 : ℤ) • h, n) :: s⟩)
    (fun i a => ∃ a' < n, a = 2 * a' + i) (fun i hi p => ?_) (fun a => ?_) fun i hi j hj a => ?_
  · obtain rfl | rfl : i = 0 ∨ i = 1 := by omega
    · refine (mem_cons (d := b)).trans ⟨fun ⟨a, ha, h⟩ => ⟨_, ⟨a, ha, rfl⟩, ?_⟩, ?_⟩
      · convert h using 1; push_cast; module
      · rintro ⟨_, ⟨a, ha, rfl⟩, h⟩
        exact ⟨a, ha, by convert h using 1; push_cast; module⟩
    · refine (mem_cons (d := b + h)).trans ⟨fun ⟨a, ha, h⟩ => ⟨_, ⟨a, ha, rfl⟩, ?_⟩, ?_⟩
      · convert mem_move.2 h using 1; push_cast; module
      · rintro ⟨_, ⟨a, ha, rfl⟩, h⟩
        exact ⟨a, ha, mem_move.1 (by convert h using 1; push_cast; module)⟩
  · exact ⟨fun ha => ⟨a % 2, by omega, a / 2, by omega, by omega⟩, fun ⟨i, hi, a', ha', e⟩ => by omega⟩
  · rintro ⟨x, hx, rfl⟩ ⟨y, hy, e⟩
    omega

/-! ### Linear functions on the edges -/

/-- Independent edges can be given any values by a linear function. -/
theorem dual {s : List (Point m × ℕ)} (hs : Independent s) (f : Point m → ℚ) :
    ∃ φ : Point m →+ ℚ, ∀ x ∈ s, φ x.1 = f x.1 := by
  let ι : Point m →ₗ[ℤ] (Fin m → ℚ) :=
    (AddMonoidHom.mk' (fun (p : Point m) i => ((ofLex p) i : ℚ)) fun p q => funext fun i => Int.cast_add (p i) (q i)).toIntLinearMap
  have inj : Function.Injective ι := fun p q h => funext fun i => Int.cast_injective (α := ℚ) (congrFun h i)
  have over : LinearIndependent ℚ (fun i : Fin s.length => ι s[i].1) :=
    (LinearIndependent.iff_fractionRing ℤ ℚ).1 (hs.map' ι (LinearMap.ker_eq_bot.2 inj))
  obtain ⟨g, hg⟩ := ((Module.Basis.span over).constr ℚ fun i => f s[i].1).exists_extend
  refine ⟨(g.restrictScalars ℤ ∘ₗ ι).toAddMonoidHom, fun x hx => ?_⟩
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
  have := LinearMap.congr_fun hg (Module.Basis.span over ⟨i, hi⟩)
  rw [Module.Basis.constr_basis] at this
  simpa [Module.Basis.span_apply] using this

/-- **A face.** The points of a box where a linear function is least are the box of the edges on which it is zero. -/
theorem face (φ : Point m →+ ℚ) : ∀ (s : List (Point m × ℕ)) (b : Point m), (∀ x ∈ s, 2 ≤ x.2) →
    ∃ (b' : Point m) (c : ℚ), (∀ p, Mem p b s → c ≤ φ p) ∧
      ∀ p, Mem p b' (s.filter fun x => φ x.1 = 0) ↔ Mem p b s ∧ φ p = c
  | [], b, _ => ⟨b, φ b, fun p h => by rw [mem_nil.1 h], fun p => by
      simp only [List.filter_nil, mem_nil]
      exact ⟨fun h => ⟨h, by rw [h]⟩, And.left⟩⟩
  | (v, n) :: s, b, h => by
    have hn : 2 ≤ n := h _ List.mem_cons_self
    have ih := fun b => face φ s b fun x hx => h x (List.mem_cons_of_mem _ hx)
    -- the edge `v` walked from the end where the function is less
    have up (v b : Point m) (hv : 0 < φ v) : ∃ (b' : Point m) (c : ℚ), (∀ p, Mem p b ((v, n) :: s) → c ≤ φ p) ∧
        ∀ p, Mem p b' (s.filter fun x => φ x.1 = 0) ↔ Mem p b ((v, n) :: s) ∧ φ p = c := by
      obtain ⟨b', c, low, at_⟩ := ih b
      refine ⟨b', c, fun p hp => ?_, fun p => (at_ p).trans ⟨fun ⟨h, e⟩ => ⟨mem_cons.2 ⟨0, by omega, by simpa using h⟩, e⟩,
        fun ⟨h, e⟩ => ?_⟩⟩
      · obtain ⟨a, _, hp⟩ := mem_cons.1 hp
        have := low _ hp
        rw [map_sub, map_zsmul, zsmul_eq_mul] at this
        have : (0 : ℚ) ≤ ((a : ℤ) : ℚ) * φ v := mul_nonneg (by positivity) hv.le
        linarith
      · obtain ⟨a, _, hp⟩ := mem_cons.1 h
        have := low _ hp
        rw [map_sub, map_zsmul, zsmul_eq_mul, e] at this
        obtain rfl : a = 0 := by
          by_contra ne
          have : (0 : ℚ) < ((a : ℤ) : ℚ) * φ v := mul_pos (by positivity) hv
          linarith
        exact ⟨by simpa using hp, e⟩
    obtain hv | hv | hv := lt_trichotomy (φ v) 0
    · obtain ⟨b', c, low, at_⟩ := up (-v) (b + ((n : ℤ) - 1) • v) (by simpa using hv)
      refine ⟨b', c, fun p hp => low p (mem_turn.1 hp), fun p => ?_⟩
      rw [mem_turn, List.filter_cons_of_neg (by simpa using hv.ne)]
      exact at_ p
    · obtain ⟨b', c, low, at_⟩ := ih b
      have flat (p : Point m) (a : ℕ) : φ (p - (a : ℤ) • v) = φ p := by
        rw [map_sub, map_zsmul, hv, smul_zero, sub_zero]
      refine ⟨b', c, fun p hp => ?_, fun p => ?_⟩
      · obtain ⟨a, _, hp⟩ := mem_cons.1 hp
        exact flat p a ▸ low _ hp
      · rw [List.filter_cons_of_pos (by simpa using hv)]
        simp only [mem_cons, at_, flat]
        exact ⟨fun ⟨a, ha, h, e⟩ => ⟨⟨a, ha, h⟩, e⟩, fun ⟨⟨a, ha, h⟩, e⟩ => ⟨a, ha, h, e⟩⟩
    · rw [List.filter_cons_of_neg (by simpa using hv.ne')]
      exact up v b hv

/-! ### Only these -/

/-- Two rows of `n` whole numbers with the step `g`, the second `h` after the first, are together the numbers `0..M` only
where `h` is a multiple of `g` no longer than a row, or half of `g`. -/
theorem two_rows {n M : ℕ} (hn : 2 ≤ n) {g h x : ℤ} (hg : g ≠ 0)
    (rows : ∀ z : ℤ, (0 ≤ z ∧ z < M) ↔ ∃ a : ℤ, (0 ≤ a ∧ a < n) ∧ (z = x + g * a ∨ z = x + h + g * a)) :
    (∃ j : ℤ, |j| ≤ n ∧ h = j * g) ∨ 2 * h = g ∨ 2 * -h = g := by
  -- it is enough to look at rows that go up, the second not ahead of the first
  have main : ∀ {g h x : ℤ}, 0 < g → 0 ≤ h →
      (∀ z : ℤ, (0 ≤ z ∧ z < M) ↔ ∃ a : ℤ, (0 ≤ a ∧ a < n) ∧ (z = x + g * a ∨ z = x + h + g * a)) →
      (∃ j : ℤ, |j| ≤ n ∧ h = j * g) ∨ 2 * h = g := by
    intro g h x hg hh rows
    have hx := (rows x).2 ⟨0, by omega, by simp⟩
    obtain rfl : x = 0 := by
      obtain ⟨a, ⟨ha, _⟩, e⟩ := (rows 0).1 (by omega)
      have := mul_nonneg hg.le ha
      omega
    simp only [zero_add] at rows
    have hgM := (rows g).2 ⟨1, by omega, by simp⟩
    have hhM := (rows h).2 ⟨0, by omega, by simp⟩
    obtain rfl | h0 := hh.eq_or_lt
    · exact .inl ⟨0, by simp, by simp⟩
    obtain rfl | g2 : g = 1 ∨ 2 ≤ g := by omega
    · refine .inl ⟨h, ?_, by simp⟩
      rw [abs_of_pos h0]
      by_contra far
      obtain ⟨a, ha, e⟩ := (rows n).1 (by omega)
      omega
    · -- 1 is in the second row, so `h` is 1, and then 2 is in the first
      have off (a : ℤ) (b : ℤ) (hb : 0 < b) (hbg : b < g) : b ≠ g * a := fun e => by
        have := Int.emod_eq_of_lt hb.le hbg
        rw [e, Int.mul_emod_right] at this
        omega
      obtain ⟨a, ⟨ha, _⟩, e⟩ := (rows 1).1 (by omega)
      have := mul_nonneg hg.le ha
      obtain rfl : h = 1 := by
        have := off a 1 (by omega) (by omega)
        omega
      right
      by_contra ne
      obtain ⟨a, ⟨ha, _⟩, e⟩ := (rows 2).1 (by omega)
      have := off a 2 (by omega) (by omega)
      have := off a 1 (by omega) (by omega)
      omega
  have up : ∀ {g h x : ℤ}, 0 < g →
      (∀ z : ℤ, (0 ≤ z ∧ z < M) ↔ ∃ a : ℤ, (0 ≤ a ∧ a < n) ∧ (z = x + g * a ∨ z = x + h + g * a)) →
      (∃ j : ℤ, |j| ≤ n ∧ h = j * g) ∨ 2 * h = g ∨ 2 * -h = g := by
    intro g h x hg rows
    obtain hh | hh := le_total 0 h
    · exact (main hg hh rows).imp_right .inl
    · obtain ⟨j, hj, e⟩ | e := main (h := -h) (x := x + h) hg (by omega) fun z => (rows z).trans
        (exists_congr fun a => and_congr_right fun _ => by rw [or_comm, add_neg_cancel_right])
      · exact .inl ⟨-j, by rwa [abs_neg], by linarith⟩
      · exact .inr (.inr e)
  obtain neg | pos := lt_or_gt_of_ne hg
  · obtain ⟨j, hj, e⟩ | e | e := up (g := -g) (h := h) (x := x + g * (n - 1)) (by omega) fun z => (rows z).trans
      ⟨fun ⟨a, ha, e⟩ => ⟨n - 1 - a, by omega, e.imp (fun e => by rw [e]; ring) fun e => by rw [e]; ring⟩,
        fun ⟨a, ha, e⟩ => ⟨n - 1 - a, by omega, e.imp (fun e => by rw [e]; ring) fun e => by rw [e]; ring⟩⟩
    · exact .inl ⟨-j, by rwa [abs_neg], by linarith⟩
    · exact .inr (.inr (by omega))
    · exact .inr (.inl (by omega))
  · exact up pos rows

/-- The point one step along an edge from the corner. -/
theorem mem_edge {d : Point m} {s : List (Point m × ℕ)} (h : ∀ x ∈ s, 2 ≤ x.2) {x} (hx : x ∈ s) : Mem (d + x.1) d s :=
  have perm := List.perm_cons_erase hx
  (mem_perm perm).2 (mem_step fun y hy => h y (perm.mem_iff.2 hy))

theorem edge_mem {s : List (Point m × ℕ)} {x} (hx : x ∈ s) : x.1 ∈ edges s := List.mem_map_of_mem hx

/-- Two sides of one box with one edge are one side. -/
theorem side_eq {s : List (Point m × ℕ)} (hs : Independent s) {x y} (hx : x ∈ s) (hy : y ∈ s) (h : x.1 = y.1) :
    x = y := List.inj_on_of_nodup_map (independent_iff.1 hs).1 hx hy h

/-- The faces of a box and of the two boxes together, where the function does not grow less along the step `d`. -/
theorem two_faces {b e d : Point m} {s t : List (Point m × ℕ)} (hs : ∀ x ∈ s, 2 ≤ x.2) (ht : ∀ x ∈ t, 2 ≤ x.2)
    (both : ∀ p, Mem p e t ↔ Mem p b s ∨ Mem (p - d) b s) (φ : Point m →+ ℚ) (hd : 0 ≤ φ d) :
    ∃ b' e', ∀ p, Mem p e' (t.filter fun x => φ x.1 = 0) ↔
      Mem p b' (s.filter fun x => φ x.1 = 0) ∨ φ d = 0 ∧ Mem (p - d) b' (s.filter fun x => φ x.1 = 0) := by
  obtain ⟨b', c, low, at_⟩ := face φ s b hs
  obtain ⟨e', c', low', at_'⟩ := face φ t e ht
  have hb := (at_ b').1 (mem_corner fun x hx => hs x (List.mem_of_mem_filter hx))
  have he := (at_' e').1 (mem_corner fun x hx => ht x (List.mem_of_mem_filter hx))
  obtain rfl : c = c' := by
    refine le_antisymm ?_ (hb.2 ▸ low' _ ((both _).2 (.inl hb.1)))
    rw [← he.2]
    obtain h | h := (both _).1 he.1
    · exact low _ h
    · have := low _ h
      rw [map_sub] at this
      linarith
  refine ⟨b', e', fun p => ?_⟩
  rw [at_', at_, at_, both, map_sub]
  constructor
  · rintro ⟨h | h, e⟩
    · exact .inl ⟨h, e⟩
    · have := low _ h
      rw [map_sub] at this
      have zero : φ d = 0 := by linarith
      exact .inr ⟨zero, h, by linarith⟩
  · rintro (⟨h, e⟩ | ⟨zero, h, e⟩)
    · exact ⟨.inl h, e⟩
    · exact ⟨.inr h, by linarith⟩

theorem Independent.filter {s : List (Point m × ℕ)} (hs : Independent s) (keep : Point m × ℕ → Bool) :
    Independent (s.filter keep) := by
  rw [independent_iff] at hs ⊢
  exact ⟨hs.1.sublist (List.filter_sublist.map _),
    hs.2.mono fun _ hv => (List.filter_sublist.map _).subset hv⟩

/-- Where the step goes along another edge of the first box as well, a side of it is a side of the box of both. -/
theorem side_stays {b e d : Point m} {s t : List (Point m × ℕ)} (is : Independent s) (it : Independent t)
    (hs : ∀ x ∈ s, 2 ≤ x.2) (ht : ∀ x ∈ t, 2 ≤ x.2) (both : ∀ p, Mem p e t ↔ Mem p b s ∨ Mem (p - d) b s)
    {k : ℤ} (span : k • d ∈ Submodule.span ℤ (edges s)) {x : Point m × ℕ} (hx : x ∈ s)
    (off : ∀ a : ℤ, k • d ≠ a • x.1) : Box.forwards x ∈ t.map Box.forwards := by
  classical
  -- a function that is zero on this edge, and not on the step
  obtain ⟨φ, zero, hd⟩ : ∃ φ : Point m →+ ℚ, φ x.1 = 0 ∧ φ d ≠ 0 := by
    have finite : edges s = ((s.map (·.1)).toFinset : Set (Point m)) := by ext; simp [edges]
    rw [finite, Submodule.mem_span_finset] at span
    obtain ⟨g, -, sum⟩ := span
    obtain ⟨y, hy, ne, gy⟩ : ∃ y ∈ (s.map (·.1)).toFinset, y ≠ x.1 ∧ g y ≠ 0 := by
      by_contra none
      push Not at none
      refine off (g x.1) (sum.symm.trans (Finset.sum_eq_single_of_mem _ (by simpa using ⟨x.2, hx⟩) fun y hy ne => ?_))
      rw [none y hy ne, zero_smul]
    obtain ⟨φ, hφ⟩ := dual is fun z => if z = y then 1 else 0
    refine ⟨φ, by simp [hφ x hx, ne.symm], fun hd => gy ?_⟩
    have := congrArg φ sum
    rw [map_sum, map_zsmul, hd, smul_zero, Finset.sum_eq_single_of_mem y hy] at this
    · obtain ⟨w, hw, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 hy)
      rw [map_zsmul, hφ w hw] at this
      simpa using this
    · intro z hz zy
      obtain ⟨w, hw, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 hz)
      rw [map_zsmul, hφ w hw]
      simp [zy]
  -- and one that grows along the step, so that the faces are one
  obtain ⟨φ, zero, hd⟩ : ∃ φ : Point m →+ ℚ, φ x.1 = 0 ∧ 0 < φ d := by
    obtain h | h := lt_or_gt_of_ne hd
    · exact ⟨-φ, by simp [zero], by simpa using h⟩
    · exact ⟨φ, zero, h⟩
  obtain ⟨b', e', same⟩ := two_faces hs ht both φ hd.le
  have sides := box_sides m ⟨b', _⟩ ⟨e', _⟩ ⟨is.filter fun x => φ x.1 = 0, fun y hy => hs y (List.mem_of_mem_filter hy)⟩
    ⟨it.filter fun x => φ x.1 = 0, fun y hy => ht y (List.mem_of_mem_filter hy)⟩
    fun p => (by simpa [hd.ne'] using (same p).symm : Mem p b' _ ↔ Mem p e' _)
  exact (List.filter_sublist.map _).subset
    (sides.mem_iff.1 (List.mem_map_of_mem (List.mem_filter.2 ⟨hx, by simpa using zero⟩)))

/-- Where every side of the first box is a side of the box of both, there is no step. -/
theorem all_stay {b e d : Point m} {s t : List (Point m × ℕ)} (is : Independent s) (it : Independent t)
    (hs : ∀ x ∈ s, 2 ≤ x.2) (ht : ∀ x ∈ t, 2 ≤ x.2) (both : ∀ p, Mem p e t ↔ Mem p b s ∨ Mem (p - d) b s)
    {k : ℤ} (hk : k ≠ 0) (span : k • d ∈ Submodule.span ℤ (edges s))
    (stay : ∀ x ∈ s, Box.forwards x ∈ t.map Box.forwards) : d = 0 := by
  classical
  have is' := Independent.forwards is
  have it' := Independent.forwards it
  -- the box of both has no other side: a function zero on all edges of the first box is the same at all its points
  have back : ∀ y ∈ t.map Box.forwards, y ∈ s.map Box.forwards := by
    intro y hy
    by_contra new
    obtain ⟨φ, hφ⟩ := dual it' fun z => if z = y.1 then 1 else 0
    have zero : ∀ v ∈ Submodule.span ℤ (edges s), φ v = 0 := fun v hv => by
      induction hv using Submodule.span_induction with
      | mem v hv =>
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hv
        have : φ (Box.forwards x).1 = 0 := by
          rw [hφ _ (stay x hx), ite_eq_right fun e => new ?_]
          exact side_eq it' (stay x hx) hy e ▸ List.mem_map_of_mem hx
        obtain h | h := abs_choice x.1
        · simpa [Box.forwards, h] using this
        · simpa [Box.forwards, h] using this
      | zero => exact map_zero φ
      | add _ _ _ _ h h' => rw [map_add, h, h', add_zero]
      | smul a _ _ h => rw [map_zsmul, h, smul_zero]
    have hd : φ d = 0 := by
      have := zero _ span
      rw [map_zsmul, zsmul_eq_mul] at this
      exact (mul_eq_zero.1 this).resolve_left (by exact_mod_cast hk)
    have flat {p} (hp : Mem p e t) : φ p = φ b := by
      obtain h | h := (both p).1 hp
      · simpa [sub_eq_zero] using zero _ (mem_span h)
      · simpa [sub_eq_zero, hd] using zero _ (mem_span h)
    obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
    have h1 := hφ _ hy
    have h2 : φ z.1 = 0 := by simpa [flat (mem_corner ht)] using flat (mem_edge ht hz)
    obtain h | h := abs_choice z.1 <;> simp [Box.forwards, h, h2] at h1
  have perm : (t.map Box.forwards).Perm (s.map Box.forwards) :=
    (List.perm_ext_iff_of_nodup (List.Nodup.of_map _ (independent_iff.1 it').1)
      (List.Nodup.of_map _ (independent_iff.1 is').1)).2 fun y =>
        ⟨back y, fun hy => by obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy; exact stay x hx⟩
  -- so it is the first box moved, and a finite set is not moved into itself
  obtain ⟨b', hb⟩ := mem_forwards b s
  obtain ⟨e', he⟩ := mem_forwards e t
  have moved (p) : Mem p e t ↔ Mem (p - (e' - b')) b s := by
    rw [he, mem_perm perm, hb, mem_move, add_sub_cancel]
  let S : Finset (Point m) := (Box.mk b s).cells
  have mem {p} : p ∈ S ↔ Mem p b s := List.mem_toFinset
  have some : S.Nonempty := ⟨b, mem.2 (mem_corner hs)⟩
  have stop : e' - b' = 0 := neg_eq_zero.1 (not_moved some fun p hp => mem.2 (by
    rw [← sub_eq_add_neg]
    exact (moved p).1 ((both p).2 (.inl (mem.1 hp)))))
  refine not_moved some fun p hp => mem.2 ?_
  have := (moved (p + d)).1 ((both _).2 (.inr (by simpa using mem.1 hp)))
  rwa [stop, sub_zero] at this

/-- Where the step goes along the first edge, the question is about two rows of whole numbers. -/
theorem along {b e d v : Point m} {n : ℕ} {s t : List (Point m × ℕ)} (is : Independent ((v, n) :: s))
    (it : Independent t) (hs : ∀ x ∈ (v, n) :: s, 2 ≤ x.2) (ht : ∀ x ∈ t, 2 ≤ x.2)
    (both : ∀ p, Mem p e t ↔ Mem p b ((v, n) :: s) ∨ Mem (p - d) b ((v, n) :: s))
    {k a : ℤ} (hk : k ≠ 0) (step : k • d = a • v) :
    (∃ j : ℤ, |j| ≤ n ∧ d = j • v) ∨ (2 : ℤ) • d = v ∨ (2 : ℤ) • -d = v := by
  classical
  have hn : 2 ≤ n := hs _ List.mem_cons_self
  obtain ⟨φ, hφ⟩ := dual is fun z => if z = v then 0 else 1
  have hv : φ v = 0 := by simpa using hφ _ List.mem_cons_self
  have hd : φ d = 0 := by
    have := congrArg φ step
    rw [map_zsmul, map_zsmul, hv, smul_zero, zsmul_eq_mul] at this
    exact (mul_eq_zero.1 this).resolve_left (by exact_mod_cast hk)
  have only : ((v, n) :: s).filter (fun x => φ x.1 = 0) = [(v, n)] := by
    rw [List.filter_cons_of_pos (by simpa using hv), List.filter_eq_nil_iff.2]
    intro x hx
    have ne : x.1 ≠ v := fun e => (List.nodup_cons.1 (independent_iff.1 is).1).1 (by
      rw [← e]
      exact edge_mem hx)
    simp [hφ x (List.mem_cons_of_mem _ hx), ne]
  obtain ⟨b', e', same⟩ := two_faces hs ht both φ hd.ge
  rw [only] at same
  have ir := it.filter fun x => φ x.1 = 0
  have hr : ∀ x ∈ t.filter fun x => φ x.1 = 0, 2 ≤ x.2 := fun x hx => ht x (List.mem_of_mem_filter hx)
  generalize t.filter (fun x => φ x.1 = 0) = r at same ir hr
  have row {p} : Mem p b' [(v, n)] ↔ ∃ a : ℕ, a < n ∧ p = b' + (a : ℤ) • v := by
    simp only [mem_cons, mem_nil, sub_eq_iff_eq_add]
  simp only [row, hd, true_and] at same
  -- every edge of this face is a multiple of `v`, but for the factor `k`
  have line {p} (hp : Mem p e' r) : ∃ l : ℤ, k • (p - b') = l • v := by
    obtain ⟨a', _, rfl⟩ | ⟨a', _, h⟩ := (same p).1 hp
    · exact ⟨k * a', by rw [add_sub_cancel_left, mul_smul]⟩
    · refine ⟨k * a' + a, ?_⟩
      rw [sub_eq_iff_eq_add.1 h, add_smul, mul_smul, ← step]
      module
  have edge {x} (hx : x ∈ r) : ∃ l : ℤ, k • x.1 = l • v := by
    obtain ⟨l, h⟩ := line (mem_edge hr hx)
    obtain ⟨l', h'⟩ := line (mem_corner hr)
    exact ⟨l - l', by rw [sub_smul, ← h, ← h']; module⟩
  -- so it has one edge
  obtain ⟨w, M, rfl⟩ : ∃ w M, r = [(w, M)] := by
    match r, ir, edge with
    | [], _, _ =>
      have h0 := mem_nil.1 ((same b').2 (.inl ⟨0, by omega, by simp⟩))
      have h1 := mem_nil.1 ((same (b' + v)).2 (.inl ⟨1, by omega, by simp⟩))
      rw [h0, add_eq_left] at h1
      exact absurd h1 (LinearIndependent.ne_zero (⟨0, by simp⟩ : Fin ((v, n) :: s).length) is)
    | [(w, M)], _, _ => exact ⟨w, M, rfl⟩
    | x :: y :: _, ir, edge =>
      obtain ⟨l, hl⟩ := edge (x := x) (by simp)
      obtain ⟨l', hl'⟩ := edge (x := y) (by simp)
      have hx : k * l' = 0 := ir.head (by
        have : (k * l') • x.1 = (l * k) • y.1 := by
          rw [mul_comm k, mul_smul, hl, mul_smul, hl', smul_comm]
        rw [this]
        exact Submodule.smul_mem _ _ (Submodule.subset_span (edge_mem (by simp))))
      rw [(mul_eq_zero.1 hx).resolve_left hk, zero_smul] at hl'
      exact absurd ((smul_eq_zero.1 hl').resolve_left hk)
        (LinearIndependent.ne_zero (⟨1, by simp⟩ : Fin (x :: y :: _).length) ir)
  have w0 : w ≠ 0 := LinearIndependent.ne_zero (⟨0, by simp⟩ : Fin [(w, M)].length) ir
  have cancel {i j : ℤ} (h : i • w = j • w) : i = j := smul_left_injective ℤ w0 h
  have row' {p} : Mem p e' [(w, M)] ↔ ∃ a : ℕ, a < M ∧ p = e' + (a : ℤ) • w := by
    simp only [mem_cons, mem_nil, sub_eq_iff_eq_add]
  -- the corner, the edge and the step as whole multiples of that edge
  obtain ⟨x, _, hx⟩ := row'.1 ((same b').2 (.inl ⟨0, by omega, by simp⟩))
  obtain ⟨y, _, hy⟩ := row'.1 ((same (b' + v)).2 (.inl ⟨1, by omega, by simp⟩))
  obtain ⟨z, _, hz⟩ := row'.1 ((same (b' + d)).2 (.inr ⟨0, by omega, by simp⟩))
  obtain ⟨g, rfl⟩ : ∃ g : ℤ, v = g • w := ⟨y - x, by
    rw [sub_smul, ← sub_eq_iff_eq_add'.2 hy, ← sub_eq_iff_eq_add'.2 hx]; abel⟩
  obtain ⟨h, rfl⟩ : ∃ h : ℤ, d = h • w := ⟨z - x, by
    rw [sub_smul, ← sub_eq_iff_eq_add'.2 hz, ← sub_eq_iff_eq_add'.2 hx]; abel⟩
  have g0 : g ≠ 0 := by
    rintro rfl
    exact LinearIndependent.ne_zero (⟨0, by simp⟩ : Fin ((_, n) :: s).length) is (zero_smul ℤ w)
  obtain ⟨j, hj, e⟩ | e | e := two_rows hn (M := M) (g := g) (h := h) (x := x) g0 fun i => by
    have eq (i j : ℤ) : i • w = j • w ↔ i = j := ⟨cancel, fun h => by rw [h]⟩
    have h0 (a : ℕ) : e' + i • w = e' + (a : ℤ) • w ↔ i = a := by rw [add_right_inj, eq]
    have h1 (a : ℕ) : e' + i • w = e' + (x : ℤ) • w + (a : ℤ) • g • w ↔ i = x + g * a := by
      rw [← eq, show (x + g * a) • w = (x : ℤ) • w + (a : ℤ) • g • w by module, add_assoc, add_right_inj]
    have h2 (a : ℕ) : e' + i • w - h • w = e' + (x : ℤ) • w + (a : ℤ) • g • w ↔ i = x + h + g * a := by
      rw [← eq, show (x + h + g * a) • w = (x : ℤ) • w + (a : ℤ) • g • w + h • w by module, sub_eq_iff_eq_add, add_assoc,
        add_assoc, add_right_inj, ← add_assoc]
    have := same (e' + i • w)
    simp only [row', hx, h0, h1, h2] at this
    constructor
    · rintro ⟨i0, iM⟩
      obtain ⟨a, ha, e⟩ | ⟨a, ha, e⟩ := this.1 ⟨i.toNat, by omega, by omega⟩
      · exact ⟨a, by omega, .inl e⟩
      · exact ⟨a, by omega, .inr e⟩
    · rintro ⟨a, ha, e⟩
      obtain ⟨a, rfl⟩ := Int.eq_ofNat_of_zero_le ha.1
      obtain ⟨_, _, _⟩ := this.2 (e.imp (fun e => ⟨a, by omega, e⟩) fun e => ⟨a, by omega, e⟩)
      omega
  · exact .inl ⟨j, hj, by rw [e, mul_smul]⟩
  · exact .inr (.inl (by rw [← mul_smul, e]))
  · exact .inr (.inr (by rw [← neg_smul, ← mul_smul, e]))

theorem made_of_two {w x y : Box m} : w.MadeOf [x, y] ↔
    (∀ p, p ∈ w.points ↔ p ∈ x.points ∨ p ∈ y.points) ∧ ∀ p ∈ x.points, p ∉ y.points := by simp [Box.MadeOf]

theorem made_swap {w x y : Box m} (h : w.MadeOf [x, y]) : w.MadeOf [y, x] := by
  rw [made_of_two] at h ⊢
  exact ⟨fun p => (h.1 p).trans or_comm, fun p hy hx => h.2 p hx hy⟩

/-- Two boxes that overlap along an edge, or touch. -/
theorem overlap {b v : Point m} {n j : ℕ} {s : List (Point m × ℕ)} (hj : j ≤ n) (p : Point m) :
    Mem p b ((v, n + j) :: s) ↔ Mem p b ((v, n) :: s) ∨ Mem p (b + (j : ℤ) • v) ((v, n) :: s) := by
  rw [← mem_move]
  simp only [mem_cons]
  constructor
  · rintro ⟨a, ha, h⟩
    by_cases an : a < n
    · exact .inl ⟨a, an, h⟩
    · refine .inr ⟨a - j, by omega, ?_⟩
      convert h using 1
      rw [Nat.cast_sub (by omega)]
      module
  · rintro (⟨a, ha, h⟩ | ⟨a, ha, h⟩)
    · exact ⟨a, by omega, h⟩
    · exact ⟨a + j, by omega, by convert h using 1; push_cast; module⟩

/-- The three ways a step along one edge gives a proper box, from the box whose corner comes first. -/
theorem one_of_two {b c : Point m} {s : List (Point m × ℕ)} (hs : (Box.mk b s).Proper) {x : Point m × ℕ} (hx : x ∈ s) :
    (∀ j : ℕ, j ≤ x.2 → c - b = (j : ℤ) • x.1 →
      ∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ (Box.mk b s).points ∨ p ∈ (Box.mk c s).points) ∧
    (c - b = (x.2 : ℤ) • x.1 ∨ (2 : ℤ) • (c - b) = x.1 → ∃ w : Box m, w.Proper ∧ w.MadeOf [⟨b, s⟩, ⟨c, s⟩]) := by
  obtain ⟨v, n⟩ := x
  have perm := List.perm_cons_erase hx
  have first := (box_order m b _ _ perm).2.1 hs
  have points (b) : ∀ p, p ∈ (Box.mk b s).points ↔ p ∈ (Box.mk b ((v, n) :: s.erase (v, n))).points :=
    (box_order m b _ _ perm).1
  have two := first_extent first
  refine ⟨fun j hj e => ⟨⟨b, (v, n + j) :: s.erase (v, n)⟩, proper_cons first (by omega) extent, fun p => ?_⟩, fun e => ?_⟩
  · rw [points, points, eq_add_of_sub_eq' e]
    exact overlap hj p
  · obtain e | e := e
    · obtain ⟨proper, made⟩ := box_end_to_end m b v n n _ first
      refine ⟨_, proper, ?_⟩
      rw [made_of_two] at made ⊢
      simpa only [points, eq_add_of_sub_eq' e] using made
    · dsimp only at e
      subst e
      obtain ⟨proper, made⟩ := box_interleaved m b (c - b) n _ first
      refine ⟨_, proper, ?_⟩
      rw [made_of_two] at made ⊢
      simpa only [points, add_sub_cancel] using made

theorem box_only_union : Statement.box_only_union := by
  intro m b c s hs
  constructor
  · rintro ⟨⟨e, t⟩, ⟨it, ht⟩, union⟩
    refine or_iff_not_imp_left.2 fun ne => or_iff_not_imp_left.2 fun old => ?_
    have both (p) : Mem p e t ↔ Mem p b s ∨ Mem (p - (c - b)) b s := by
      rw [mem_move, add_sub_cancel]
      exact union p
    obtain ⟨k, span, hk⟩ : ∃ k : ℤ, k • (c - b) ∈ Submodule.span ℤ (edges s) ∧ k ≠ 0 := by
      by_contra none
      push Not at none
      exact old ⟨independent_cons.2 ⟨hs.1, none⟩, fun x hx => (List.mem_cons.1 hx).elim (fun e => by rw [e]) (hs.2 x)⟩
    by_cases on : ∃ x ∈ s, ∃ a : ℤ, k • (c - b) = a • x.1
    · obtain ⟨⟨v, n⟩, hx, a, step⟩ := on
      have perm := List.perm_cons_erase hx
      have := along (Independent.perm perm hs.1) it (fun x h => hs.2 x (perm.mem_iff.2 h)) ht
        (fun p => by rw [both, mem_perm perm, mem_perm perm]) hk step
      rw [neg_sub] at this
      exact ⟨_, hx, this⟩
    · push Not at on
      exact absurd (sub_eq_zero.1 (all_stay hs.1 it hs.2 ht both hk span fun x hx =>
        side_stays hs.1 it hs.2 ht both span hx (on x hx))).symm ne
  · have swap (h : ∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ (Box.mk c s).points ∨ p ∈ (Box.mk b s).points) :
        ∃ w : Box m, w.Proper ∧ ∀ p, p ∈ w.points ↔ p ∈ (Box.mk b s).points ∨ p ∈ (Box.mk c s).points :=
      h.imp fun w h => ⟨h.1, fun p => (h.2 p).trans or_comm⟩
    have hs' : (Box.mk c s).Proper := hs
    rintro (rfl | new | ⟨x, hx, ⟨j, hj, e⟩ | e | e⟩)
    · exact ⟨_, hs, by simp⟩
    · exact ⟨_, new, (made_of_two.1 ((box_new_side m b c s hs).2 new)).1⟩
    · obtain ⟨j, rfl | rfl⟩ := j.eq_nat_or_neg
      · exact (one_of_two hs hx).1 j (by simpa using hj) e
      · exact swap ((one_of_two hs' hx).1 j (by simpa using hj) (by rw [← neg_sub, e, neg_smul, neg_neg]))
    · exact ((one_of_two hs hx).2 (.inr e)).imp fun w h => ⟨h.1, (made_of_two.1 h.2).1⟩
    · exact swap (((one_of_two hs' hx).2 (.inr e)).imp fun w h => ⟨h.1, (made_of_two.1 h.2).1⟩)

theorem box_only : Statement.box_only := by
  intro m b c s hs
  have hs' : (Box.mk c s).Proper := hs
  constructor
  · rintro ⟨w, hw, made⟩
    obtain ⟨union, apart⟩ := made_of_two.1 made
    -- a step along an edge that is shorter than its extent leaves a point in both
    have far {b c : Point m} (apart : ∀ p, Mem p b s → ¬ Mem p c s) {x} (hx : x ∈ s) {j : ℕ}
        (e : c - b = (j : ℤ) • x.1) : x.2 ≤ j := by
      by_contra near
      refine apart c ?_ (mem_corner hs.2)
      have perm := List.perm_cons_erase hx
      refine (mem_perm perm).2 (mem_cons.2 ⟨j, not_le.1 near, ?_⟩)
      rw [← e, sub_sub_cancel]
      exact mem_corner fun y hy => hs.2 y (List.mem_of_mem_erase hy)
    obtain rfl | new | ⟨x, hx, ⟨j, hj, e⟩ | e | e⟩ := (box_only_union m b c s hs).1 ⟨w, hw, union⟩
    · exact absurd (mem_corner hs.2) (apart b (mem_corner hs.2))
    · exact .inl new
    · right
      refine ⟨x, hx, ?_⟩
      obtain ⟨j, rfl | rfl⟩ := j.eq_nat_or_neg
      · have := far apart hx e
        rw [Nat.abs_cast] at hj
        exact .inl (by rw [e]; congr 1; omega)
      · have e' : b - c = (j : ℤ) • x.1 := by rw [← neg_sub, e, neg_smul, neg_neg]
        have := far (fun p h h' => apart p h' h) hx e'
        rw [abs_neg, Nat.abs_cast] at hj
        exact .inr (.inl (by rw [e']; congr 1; omega))
    · exact .inr ⟨x, hx, .inr (.inr (.inl e))⟩
    · exact .inr ⟨x, hx, .inr (.inr (.inr e))⟩
  · have swap (h : ∃ w : Box m, w.Proper ∧ w.MadeOf [⟨c, s⟩, ⟨b, s⟩]) : ∃ w : Box m, w.Proper ∧ w.MadeOf [⟨b, s⟩, ⟨c, s⟩] :=
      h.imp fun w h => ⟨h.1, made_swap h.2⟩
    rintro (new | ⟨x, hx, e | e | e | e⟩)
    · exact ⟨_, new, (box_new_side m b c s hs).2 new⟩
    · exact (one_of_two hs hx).2 (.inl e)
    · exact swap ((one_of_two hs' hx).2 (.inl e))
    · exact (one_of_two hs hx).2 (.inr e)
    · exact swap ((one_of_two hs' hx).2 (.inr e))

end NormalForm
