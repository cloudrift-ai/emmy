import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
import NormalForm.Statements

/-!
# A box has one set of edges

The corner is the least point of the box. The next point after it is the corner plus the least edge `v`. The points `p`
with `p - v` not in the box are the box of the other edges, so they fix those. The extent of `v` is how many steps along
it stay in the box.
-/

namespace NormalForm

variable {m : ℕ}

/-- `p` is a point of the box with the corner `d` and the sides `s`. -/
def Mem (p d : Point m) (s : List (Point m × ℕ)) : Prop := p ∈ Box.points.from_ d s

/-- The edges are independent. -/
def Independent (s : List (Point m × ℕ)) : Prop := LinearIndependent ℤ fun i : Fin s.length => s[i].1

/-- The edges, as a set. -/
def edges (s : List (Point m × ℕ)) : Set (Point m) := {v | v ∈ s.map (·.1)}

theorem mem_nil {p d : Point m} : Mem p d [] ↔ p = d := by simp [Mem, Box.points.from_]

theorem mem_cons {p d v : Point m} {n : ℕ} {s} :
    Mem p d ((v, n) :: s) ↔ ∃ a : ℕ, a < n ∧ Mem (p - (a : ℤ) • v) d s := by
  simp only [Mem, Box.points.from_, List.mem_flatMap, List.mem_range, List.mem_map]
  exact exists_congr fun a => and_congr_right fun _ =>
    ⟨fun ⟨q, hq, h⟩ => by rwa [← h, add_sub_cancel_right], fun h => ⟨_, h, sub_add_cancel _ _⟩⟩

/-- The corner is a point of the box. -/
theorem mem_corner {d : Point m} : ∀ {s : List (Point m × ℕ)}, (∀ t ∈ s, 2 ≤ t.2) → Mem d d s
  | [], _ => mem_nil.2 rfl
  | (_, _) :: _, h => mem_cons.2 ⟨0, by have := h _ List.mem_cons_self; simp only at this; omega, by
      simpa using mem_corner fun t ht => h t (List.mem_cons_of_mem _ ht)⟩

/-! ### Independent edges -/

theorem independent_iff {s : List (Point m × ℕ)} :
    Independent s ↔ (s.map (·.1)).Nodup ∧ LinearIndepOn ℤ id (edges s) := by
  have key : Independent s ↔ LinearIndependent ℤ (s.map (·.1)).get := by
    exact (linearIndependent_equiv' (finCongr (List.length_map (as := s) (·.1))) (funext fun i => by simp)).symm
  have range : Set.range (s.map (·.1)).get = edges s := Set.range_list_get _
  rw [key, List.nodup_iff_injective_get, ← range]
  exact ⟨fun h => ⟨h.injective, (linearIndepOn_id_range_iff h.injective).2 h⟩,
    fun h => (linearIndepOn_id_range_iff h.1).1 h.2⟩

theorem Independent.perm {s t : List (Point m × ℕ)} (h : s.Perm t) (hs : Independent s) : Independent t := by
  have hp := h.map (·.1)
  have : edges s = edges t := Set.ext fun _ => hp.mem_iff
  rw [independent_iff] at hs ⊢
  exact ⟨hp.nodup_iff.1 hs.1, this ▸ hs.2⟩

theorem Independent.tail {x : Point m × ℕ} {s} (h : Independent (x :: s)) : Independent s :=
  LinearIndependent.comp h Fin.succ (Fin.succ_injective _)

/-- No multiple of the first edge but zero is a combination of the others. -/
theorem Independent.head {x : Point m × ℕ} {s} (h : Independent (x :: s)) {c : ℤ}
    (hc : c • x.1 ∈ Submodule.span ℤ (edges s)) : c = 0 := by
  refine linearIndependent_iff_eq_zero_of_smul_mem_span.1 h (0 : Fin (s.length + 1)) c
    (Submodule.span_mono ?_ hc)
  rintro v hv
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hv
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
  exact ⟨Fin.succ ⟨i, hi⟩, by simp, rfl⟩

/-- Two points of a box differ by a combination of its edges. -/
theorem mem_span {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, Mem p d s →
    p - d ∈ Submodule.span ℤ (edges s)
  | [], p, h => by simp [mem_nil.1 h]
  | (v, n) :: s, p, h => by
    obtain ⟨a, _, h⟩ := mem_cons.1 h
    have h1 := Submodule.span_mono (R := ℤ) (t := edges ((v, n) :: s)) (fun _ hx => List.mem_cons_of_mem _ hx)
      (mem_span h)
    have h2 := Submodule.smul_mem _ (a : ℤ) (Submodule.subset_span (R := ℤ) (s := edges ((v, n) :: s)) (a := v)
      List.mem_cons_self)
    simpa [sub_add_eq_add_sub] using Submodule.add_mem _ h1 h2

/-- Two points of the box of the other edges are no multiple of the first edge apart. -/
theorem Independent.apart {d p v : Point m} {n : ℕ} {s} (h : Independent ((v, n) :: s)) {c : ℤ}
    (hp : Mem p d s) (hq : Mem (p + c • v) d s) : c = 0 :=
  h.head (by convert Submodule.sub_mem _ (mem_span hq) (mem_span hp) using 1; abel)

/-! ### One spelling -/

/-- Where every edge is `v` or more, a point is the corner or lies `v` or more after it. -/
theorem least {d v : Point m} (hv : 0 < v) : ∀ {s : List (Point m × ℕ)} {p : Point m}, (∀ t ∈ s, v ≤ t.1) →
    Mem p d s → p = d ∨ d + v ≤ p
  | [], p, _, h => .inl (mem_nil.1 h)
  | (w, n) :: s, p, hs, h => by
    obtain ⟨a, _, h⟩ := mem_cons.1 h
    have hw : v ≤ w := hs _ List.mem_cons_self
    have ih := least hv (fun t ht => hs t (List.mem_cons_of_mem _ ht)) h
    obtain rfl | ha := Nat.eq_zero_or_pos a
    · simpa using ih
    · have h1 : d ≤ p - (a : ℤ) • w := ih.elim (·.ge) (le_trans (le_add_of_nonneg_right hv.le))
      have h2 : v ≤ (a : ℤ) • w := hw.trans (by
        simpa using zsmul_le_zsmul_left (hv.le.trans hw) (by omega : (1 : ℤ) ≤ a))
      exact .inr (by simpa using add_le_add h1 h2)

/-- The first edge is the least step from the corner, so it is at most any other step. -/
theorem first_le {d v w : Point m} {n : ℕ} {s} (hs : ∀ t ∈ s, v < t.1) (hv : 0 < v) (hw : 0 < w)
    (h : Mem (d + w) d ((v, n) :: s)) : v ≤ w := by
  have := least hv (fun t ht => (List.mem_cons.1 ht).elim (fun e => e ▸ le_rfl) fun ht => (hs t ht).le) h
  simpa [hw.ne'] using this

/-- The second point along the first edge. -/
theorem mem_step {d v : Point m} {n : ℕ} {s} (h : ∀ t ∈ (v, n) :: s, 2 ≤ t.2) : Mem (d + v) d ((v, n) :: s) :=
  mem_cons.2 ⟨1, h _ List.mem_cons_self, by simpa using mem_corner fun t ht => h t (List.mem_cons_of_mem _ ht)⟩

/-- The box of the other edges is the points with no point one step before. -/
theorem mem_rest {d p v : Point m} {n : ℕ} {s} (hi : Independent ((v, n) :: s)) (hn : 0 < n) :
    Mem p d s ↔ Mem p d ((v, n) :: s) ∧ ¬ Mem (p - v) d ((v, n) :: s) := by
  constructor
  · refine fun h => ⟨mem_cons.2 ⟨0, hn, by simpa using h⟩, fun h' => ?_⟩
    obtain ⟨a, _, h'⟩ := mem_cons.1 h'
    have := hi.apart (c := -(a + 1)) h (by convert h' using 1; module)
    omega
  · rintro ⟨h, h'⟩
    obtain ⟨a, ha, h⟩ := mem_cons.1 h
    obtain _ | a := a
    · simpa using h
    · exact absurd (mem_cons.2 ⟨a, by omega, by convert h using 1; push_cast; module⟩) h'

/-- The extent is how many steps along the first edge stay in the box. -/
theorem mem_along {d v : Point m} {n : ℕ} {s} (hi : Independent ((v, n) :: s)) (hs : ∀ t ∈ s, 2 ≤ t.2) (a : ℕ) :
    Mem (d + (a : ℤ) • v) d ((v, n) :: s) ↔ a < n := by
  rw [mem_cons]
  constructor
  · rintro ⟨b, hb, h⟩
    have := hi.apart (c := a - b) (mem_corner hs) (by convert h using 1; module)
    omega
  · exact fun ha => ⟨a, ha, by simpa using mem_corner hs⟩

/-- By induction: the first edges are one, then their extents, and then the boxes of the other edges. -/
theorem sides_unique {d : Point m} : ∀ {s t : List (Point m × ℕ)}, Independent s → Independent t →
    (∀ x ∈ s, 2 ≤ x.2) → (∀ x ∈ t, 2 ≤ x.2) → (∀ x ∈ s, 0 < x.1) → (∀ x ∈ t, 0 < x.1) →
    s.Pairwise (·.1 < ·.1) → t.Pairwise (·.1 < ·.1) → (∀ p, Mem p d s ↔ Mem p d t) → s = t
  | [], [], _, _, _, _, _, _, _, _, _ => rfl
  | [], (v, n) :: t, _, _, _, ht, _, pt, _, _, h => by
    have := mem_nil.1 ((h _).2 (mem_step ht))
    exact absurd (by simpa using this) (pt _ List.mem_cons_self).ne'
  | (v, n) :: s, [], _, _, hs, _, ps, _, _, _, h => by
    have := mem_nil.1 ((h _).1 (mem_step hs))
    exact absurd (by simpa using this) (ps _ List.mem_cons_self).ne'
  | (v, n) :: s, (w, k) :: t, is, it, hs, ht, ps, pt, os, ot, h => by
    have os := List.pairwise_cons.1 os
    have ot := List.pairwise_cons.1 ot
    have hv : 0 < v := ps _ List.mem_cons_self
    have hw : 0 < w := pt _ List.mem_cons_self
    obtain rfl : v = w := le_antisymm (first_le os.1 hv hw ((h _).2 (mem_step ht)))
      (first_le ot.1 hw hv ((h _).1 (mem_step hs)))
    have hn : 2 ≤ n := hs _ List.mem_cons_self
    have hk : 2 ≤ k := ht _ List.mem_cons_self
    have hs' := fun x hx => hs x (List.mem_cons_of_mem _ hx)
    have ht' := fun x hx => ht x (List.mem_cons_of_mem _ hx)
    obtain rfl : n = k := by
      have := fun a => (mem_along is hs' a).symm.trans ((h _).trans (mem_along it ht' a))
      have h1 := this n
      have h2 := this k
      omega
    have := sides_unique is.tail it.tail hs' ht' (fun x hx => ps x (List.mem_cons_of_mem _ hx))
      (fun x hx => pt x (List.mem_cons_of_mem _ hx)) os.2 ot.2
      (fun p => by rw [mem_rest is (by omega), mem_rest it (by omega), h, h])
    rw [this]

/-- The corner is the least point. -/
theorem corner_le {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, (∀ x ∈ s, 0 < x.1) → Mem p d s → d ≤ p
  | [], p, _, h => (mem_nil.1 h).ge
  | (v, n) :: s, p, hs, h => by
    obtain ⟨a, _, h⟩ := mem_cons.1 h
    exact (corner_le (fun x hx => hs x (List.mem_cons_of_mem _ hx)) h).trans
      (sub_le_self _ (zsmul_nonneg (hs _ List.mem_cons_self).le (by omega)))

theorem box_unique : Statement.box_unique := by
  rintro m ⟨d, s⟩ ⟨e, t⟩ ⟨is, hs⟩ ⟨it, ht⟩ ⟨ps, os⟩ ⟨pt, ot⟩ h
  obtain rfl : d = e := le_antisymm (corner_le ps ((h _).2 (mem_corner ht))) (corner_le pt ((h _).1 (mem_corner hs)))
  exact congrArg _ (sides_unique is it hs ht ps pt os ot h)

/-! ### Every box has one -/

/-- The points of a box do not depend on the order of its sides. -/
theorem mem_perm {d : Point m} {s t : List (Point m × ℕ)} (h : s.Perm t) : ∀ {p}, Mem p d s ↔ Mem p d t := by
  induction h with
  | nil => exact Iff.rfl
  | cons x _ ih => obtain ⟨v, n⟩ := x; simp only [mem_cons, ih, implies_true]
  | swap x y s =>
    obtain ⟨v, n⟩ := x
    obtain ⟨w, k⟩ := y
    intro p
    simp only [mem_cons]
    constructor <;> rintro ⟨a, ha, b, hb, h⟩ <;> exact ⟨b, hb, a, ha, by rwa [sub_right_comm]⟩
  | trans _ _ h1 h2 => exact h1.trans h2

/-- A box moved by `v`. -/
theorem mem_move {d v : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, Mem (p - v) d s ↔ Mem p (d + v) s
  | [], p => by rw [mem_nil, mem_nil, sub_eq_iff_eq_add]
  | (w, n) :: s, p => by simp only [mem_cons, ← mem_move (s := s), sub_right_comm]

/-- An edge walked from its other end. -/
theorem mem_turn {d p v : Point m} {n : ℕ} {s} :
    Mem p d ((v, n) :: s) ↔ Mem p (d + ((n : ℤ) - 1) • v) ((-v, n) :: s) := by
  simp only [mem_cons, ← mem_move]
  constructor <;> rintro ⟨a, ha, h⟩ <;> refine ⟨n - 1 - a, by omega, ?_⟩ <;> convert h using 1 <;>
    rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)] <;> push_cast <;> module

/-- A box is the same from its far corner: a point `p` has the point `c - p` across the middle. -/
theorem across (d : Point m) : ∀ s : List (Point m × ℕ), ∃ c, ∀ p, Mem p d s → Mem (c - p) d s
  | [] => ⟨d + d, fun p h => mem_nil.2 (by rw [mem_nil.1 h, add_sub_cancel_right])⟩
  | (v, n) :: s => by
    obtain ⟨c, hc⟩ := across d s
    refine ⟨c + ((n : ℤ) - 1) • v, fun p h => ?_⟩
    obtain ⟨a, ha, h⟩ := mem_cons.1 h
    refine mem_cons.2 ⟨n - 1 - a, by omega, ?_⟩
    convert hc _ h using 1
    rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)]
    push_cast
    module

/-- Every edge walked from the end that puts it above zero, with the corner that goes with that. -/
theorem mem_forwards : ∀ (d : Point m) (s : List (Point m × ℕ)), ∃ e, ∀ p, Mem p d s ↔ Mem p e (s.map Box.forwards)
  | d, [] => ⟨d, fun _ => Iff.rfl⟩
  | d, (v, n) :: s => by
    have (v : Point m) (d) : ∃ e, ∀ p, Mem p d ((v, n) :: s) ↔ Mem p e ((v, n) :: s.map Box.forwards) := by
      obtain ⟨e, he⟩ := mem_forwards d s
      exact ⟨e, fun p => by simp only [mem_cons, he]⟩
    obtain h | h := abs_choice v
    · simpa only [List.map_cons, Box.forwards, h] using this v d
    · simpa only [List.map_cons, Box.forwards, h, mem_turn (v := v)] using this (-v) _

theorem Independent.forwards {s : List (Point m × ℕ)} (h : Independent s) : Independent (s.map Box.forwards) := by
  have sign (v : Point m) : ∃ u : ℤˣ, |v| = u • v :=
    (abs_choice v).elim (fun h => ⟨1, by simp [h]⟩) fun h => ⟨-1, by simp [h]⟩
  choose u hu using sign
  rw [Independent, ← linearIndependent_equiv (finCongr (List.length_map (as := s) Box.forwards).symm)]
  convert LinearIndependent.units_smul h fun i => u s[i].1 using 1
  funext i
  simp [Box.forwards, hu]

theorem box_exists : Statement.box_exists := by
  rintro m ⟨d, s⟩ ⟨is, hs⟩
  obtain ⟨e, he⟩ := mem_forwards d s
  let t := (s.map Box.forwards).mergeSort fun x y => decide (x.1 ≤ y.1)
  have perm : t.Perm (s.map Box.forwards) := List.mergeSort_perm _ _
  have it : Independent t := (Independent.forwards is).perm perm.symm
  have sorted : t.Pairwise fun x y => x.1 ≤ y.1 := by
    simpa using List.pairwise_mergeSort (le := fun x y : Point m × ℕ => decide (x.1 ≤ y.1))
      (fun _ _ _ => by simpa only [decide_eq_true_eq] using le_trans)
      (fun x y => by simpa only [Bool.or_eq_true, decide_eq_true_eq] using le_total x.1 y.1) (s.map Box.forwards)
  have side {x} (hx : x ∈ t) : ∃ y ∈ s, Box.forwards y = x := List.mem_map.1 (perm.mem_iff.1 hx)
  refine ⟨⟨e, t⟩, ⟨it, fun x hx => ?_⟩, ⟨fun x hx => ?_, ?_⟩, fun p => (he p).trans (mem_perm perm.symm), perm⟩
  · obtain ⟨y, hy, rfl⟩ := side hx
    exact hs y hy
  · obtain ⟨y, hy, rfl⟩ := side hx
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hy
    exact abs_pos.2 (LinearIndependent.ne_zero (⟨i, hi⟩ : Fin s.length) is)
  · exact (sorted.and (List.pairwise_map.1 (independent_iff.1 it).1)).imp fun h => lt_of_le_of_ne h.1 h.2

/-! ### Deciding it on examples

No theorem rests on this part. -/

/-- The box is a spelling of these points. -/
def Box.Spells (b : Box m) (cells : List (Point m)) : Prop := b.Proper ∧ ∀ p, p ∈ b.points ↔ p ∈ cells

instance : DecidableEq (Point m) := inferInstanceAs (DecidableEq (Fin m → ℤ))

instance : DecidableLT (Point m) := fun x y =>
  inferInstanceAs (Decidable (∃ i : Fin m, (∀ j : Fin m, j < i → ofLex x j = ofLex y j) ∧ ofLex x i < ofLex y i))

/-- The edges are independent exactly when the determinant of their products with one another is not zero. -/
theorem independent_iff_det {s : List (Point m × ℕ)} :
    Independent s ↔ (Matrix.of fun i j : Fin s.length => ∑ k, s[i].1 k * s[j].1 k).det ≠ 0 := by
  let A : Matrix (Fin s.length) (Fin m) ℤ := Matrix.of fun i => s[i].1
  change LinearIndependent ℤ A.row ↔ (A * A.transpose).det ≠ 0
  have same (c : Fin s.length → ℤ) : Matrix.vecMul c (A * A.transpose) = 0 ↔ Matrix.vecMul c A = 0 := by
    refine ⟨fun h => ?_, fun h => by rw [← Matrix.vecMul_vecMul, h, Matrix.zero_vecMul]⟩
    rw [← dotProduct_self_eq_zero, ← Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul,
      h, dotProduct_zero]
  rw [← Matrix.vecMul_injective_iff, ne_eq, ← Matrix.exists_vecMul_eq_zero_iff, ← Matrix.coe_vecMulLinear,
    injective_iff_map_eq_zero]
  simp only [Matrix.vecMulLinear_apply, same]
  grind

instance (b : Box m) : Decidable b.Proper :=
  decidable_of_iff _ (and_congr_left' (independent_iff_det (s := b.sides)).symm)

instance (b : Box m) : Decidable b.Canonical := inferInstanceAs (Decidable (_ ∧ _))

instance (b : Box m) (cells : List (Point m)) : Decidable (b.Spells cells) :=
  decidable_of_iff (b.Proper ∧ b.points ⊆ cells ∧ cells ⊆ b.points)
    (and_congr_right' ⟨fun h _ => ⟨@h.1 _, @h.2 _⟩, fun h => ⟨fun _ => (h _).1, fun _ => (h _).2⟩⟩)

end NormalForm
