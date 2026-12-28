import Mathlib.Algebra.BigOperators.Fin
import Mathlib.LinearAlgebra.Matrix.DotProduct
import NormalForm.Core.HashLoads
import NormalForm.Core.HashNests
import NormalForm.Core.Solve

/-!
# The cells that a fingerprint keeps, from their shape

A set of cells has no first cell and no direction, but it has corners, however anyone walks it. So the cells that are kept are
the corners of what a kernel stores in a buffer, with their neighbours. No loop is in this, so no loop has to be in one form.
-/

namespace NormalForm.Core.Corners

open Finset Hash
attribute [-instance] List.LE' List.instLinearOrder

variable {n m : ℕ} {S : Finset (Fin n → ℤ)}

/-! ### The sample -/

open Classical in
/-- **The corners of a set of cells.** Each is the only cell where some sum of whole multiples of the coordinates is least. -/
noncomputable def corners (S : Finset (Fin n → ℤ)) : Finset (Fin n → ℤ) :=
  {c ∈ S | ∃ w : Fin n → ℤ, ∀ p ∈ S, p ≠ c → w ⬝ᵥ c < w ⬝ᵥ p}
/-- The cells of `S` no more than one step from one of `C`, in every coordinate. -/
def around (C S : Finset (Fin n → ℤ)) : Finset (Fin n → ℤ) := {p ∈ S | ∃ c ∈ C, ∀ k, |p k - c k| ≤ 1}
/-- **The cells that are kept.** -/
noncomputable def kept (S : Finset (Fin n → ℤ)) : Finset (Fin n → ℤ) := around (corners S) S

lemma mem_corners {c : Fin n → ℤ} : c ∈ corners S ↔ c ∈ S ∧ ∃ w : Fin n → ℤ, ∀ p ∈ S, p ≠ c → w ⬝ᵥ c < w ⬝ᵥ p := by simp [corners]
lemma corners_sub : corners S ⊆ S := fun _ h => (mem_corners.1 h).1
/-- Every corner is kept. -/
lemma corners_kept : corners S ⊆ kept S := fun c h => mem_filter.2 ⟨corners_sub h, c, h, by simp⟩

/-- **Every sum of the coordinates is least at a corner.** So a set that has a cell has a corner: of the cells where the sum is
least, the one farthest from zero. -/
theorem corner_below (w : Fin n → ℤ) {p : Fin n → ℤ} (hp : p ∈ S) : ∃ c ∈ corners S, w ⬝ᵥ c ≤ w ⬝ᵥ p := by
  obtain ⟨q, hq, least⟩ := S.exists_min_image (w ⬝ᵥ ·) ⟨p, hp⟩
  obtain ⟨c, hc, far⟩ := {x ∈ S | w ⬝ᵥ x = w ⬝ᵥ q}.exists_max_image (fun x => x ⬝ᵥ x) ⟨q, by simp [hq]⟩
  obtain ⟨hS, eq⟩ := mem_filter.1 hc
  refine ⟨c, mem_corners.2 ⟨hS, (1 + ∑ x ∈ S, |c ⬝ᵥ x - c ⬝ᵥ c|) • w - c, fun x hx ne => ?_⟩, eq.trans_le (least p hp)⟩
  have big := single_le_sum (f := fun x => |c ⬝ᵥ x - c ⬝ᵥ c|) (fun _ _ => abs_nonneg _) hx
  have := le_abs_self (c ⬝ᵥ x - c ⬝ᵥ c)
  simp only [sub_dotProduct, smul_dotProduct, smul_eq_mul]
  rcases (least x hx).lt_or_eq with lt | e
  · have : w ⬝ᵥ c + 1 ≤ w ⬝ᵥ x := by omega
    nlinarith [sum_nonneg fun x (_ : x ∈ S) => abs_nonneg (c ⬝ᵥ x - c ⬝ᵥ c)]
  · have near := far x (mem_filter.2 ⟨hx, e.symm⟩)
    have pos : 0 < (x - c) ⬝ᵥ (x - c) := (sum_nonneg fun _ _ => mul_self_nonneg _).lt_of_ne' (mt dotProduct_self_eq_zero.1 (sub_ne_zero.2 ne))
    simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm x c] at pos
    rw [eq, ← e]; linarith

/-- **No sum is missed.** Two indices that are whole-number sums and agree at the corners agree at every cell. So a stride or an
offset that differs is seen, also where a corner has no neighbour in the set. -/
theorem corners_tell {v w : Fin n → ℤ} {a b : ℤ} (h : ∀ c ∈ corners S, v ⬝ᵥ c + a = w ⬝ᵥ c + b) :
    ∀ p ∈ S, v ⬝ᵥ p + a = w ⬝ᵥ p + b := fun p hp => by
  obtain ⟨c, hc, le⟩ := corner_below (v - w) hp
  obtain ⟨d, hd, ge⟩ := corner_below (w - v) hp
  simp only [sub_dotProduct] at le ge
  linarith [h c hc, h d hd]

/-- **Coordinates in another order, turned round or moved** take the kept cells along. -/
theorem kept_moves (order : Equiv.Perm (Fin n)) (sign : Fin n → ℤˣ) (by_ : Fin n → ℤ) :
    let f (p : Fin n → ℤ) (k : Fin n) : ℤ := sign k * p (order k) + by_ k
    corners (S.image f) = (corners S).image f ∧ kept (S.image f) = (kept S).image f := by
  intro f
  have square k : (sign k : ℤ) * sign k = 1 := by rcases Int.units_eq_one_or (sign k) with h | h <;> simp [h]
  have back (v : Fin n → ℤ) p : (fun k => sign k * v (order k)) ⬝ᵥ f p = v ⬝ᵥ p + (fun k => sign k * v (order k)) ⬝ᵥ by_ := by
    simp only [dotProduct, f, ← Equiv.sum_comp order fun k => v k * p k, ← sum_add_distrib]
    exact sum_congr rfl fun k _ => by linear_combination v (order k) * p (order k) * square k
  have inj : f.Injective := fun p q e => funext fun k => by simpa [f] using congrFun e (order.symm k)
  have all : corners (S.image f) = (corners S).image f := by
    ext c
    simp only [mem_corners, mem_image]
    constructor
    · rintro ⟨⟨c, hc, rfl⟩, w, hw⟩
      obtain ⟨v, rfl⟩ : ∃ v : Fin n → ℤ, w = fun k => sign k * v (order k) :=
        ⟨fun k => sign (order.symm k) * w (order.symm k), by funext k; simp [← mul_assoc, square]⟩
      refine ⟨c, ⟨hc, v, fun p hp ne => ?_⟩, rfl⟩
      have := hw _ ⟨p, hp, rfl⟩ (inj.ne ne)
      rw [back, back] at this; linarith
    · rintro ⟨c, ⟨hc, v, hv⟩, rfl⟩
      refine ⟨⟨c, hc, rfl⟩, fun k => sign k * v (order k), ?_⟩
      rintro _ ⟨p, hp, rfl⟩ ne
      rw [back, back]; linarith [hv p hp fun e => ne (e ▸ rfl)]
  have close p c : (∀ k, |f p k - f c k| ≤ 1) ↔ ∀ k, |p k - c k| ≤ 1 := by
    rw [← order.forall_congr_right (q := fun k => |p k - c k| ≤ 1)]
    refine forall_congr' fun k => ?_
    rcases Int.units_eq_one_or (sign k) with h | h <;> simp [f, h]; rw [← abs_neg]; ring_nf
  exact ⟨all, by rw [kept, all, around, filter_image, kept, around]; simp [close]⟩

/-! ### What a program computes -/

/-- **The corners from fewer cells.** The set is given in parts, and `C i` holds the corners of part `i` and cells of it. Then the
corners of all those are the corners of the set. So parts of one loop are not fused, but they are taken together. -/
theorem corners_of_parts {ι : Type} {P : Finset ι} {S C : ι → Finset (Fin n → ℤ)} (h : ∀ i ∈ P, corners (S i) ⊆ C i ∧ C i ⊆ S i) :
    corners (P.biUnion C) = corners (P.biUnion S) := by
  have sub : P.biUnion C ⊆ P.biUnion S := biUnion_mono fun i hi => (h i hi).2
  have all : corners (P.biUnion S) ⊆ P.biUnion C := fun c hc => by
    obtain ⟨hS, w, hw⟩ := mem_corners.1 hc
    obtain ⟨i, hi, hc⟩ := mem_biUnion.1 hS
    exact mem_biUnion.2 ⟨i, hi, (h i hi).1 (mem_corners.2 ⟨hc, w, fun p hp => hw p (mem_biUnion.2 ⟨i, hi, hp⟩)⟩)⟩
  ext c
  constructor <;> intro hc <;> obtain ⟨mem, w, hw⟩ := mem_corners.1 hc
  · obtain ⟨d, hd, le⟩ := corner_below w (sub mem)
    by_cases e : d = c; exacts [e ▸ hd, absurd (hw d (all hd) e) (by omega)]
  · exact mem_corners.2 ⟨all hc, w, fun p hp => hw p (sub hp)⟩

/-- One loop more, at its first or its last trip. -/
def atEnd {α : Type} [DecidableEq α] (V : Finset α) (s t : α → ℤ) : Finset (α × ℤ) := V.biUnion fun x => {(x, s x), (x, t x - 1)}
/-- The trips where every loop is at its first or its last. -/
def ends : {n : ℕ} → Nest n → Finset (Trip n)
  | 0, _ => {()}
  | _ + 1, (outer, s, t) => atEnd (ends outer) s.at t.at
private lemma mem_atEnd {α : Type} [DecidableEq α] {V : Finset α} {s t : α → ℤ} {x : α} {j : ℤ} :
    (x, j) ∈ atEnd V s t ↔ x ∈ V ∧ (j = s x ∨ j = t x - 1) := by
  simp only [atEnd, mem_biUnion, mem_insert, mem_singleton, Prod.mk.injEq]
  exact ⟨fun ⟨_, h, k⟩ => by rcases k with ⟨rfl, k⟩ | ⟨rfl, k⟩ <;> simp [h, k], fun ⟨h, k⟩ => ⟨x, h, by simpa⟩⟩

private lemma ends_least : ∀ {n : ℕ} (N : Nest n) (v : Sum n), ∀ x ∈ N.trips, ∃ e ∈ ends N, v.at e ≤ v.at x
  | 0, _, _, _, _ => ⟨(), mem_singleton.2 rfl, le_rfl⟩
  | n + 1, (outer, s, t), (v, a), (x, j), h => by
    obtain ⟨hx, lo, hi⟩ := mem_inside.1 h
    rcases le_total 0 a with ha | ha
    · obtain ⟨e, he, le⟩ := ends_least outer (v.plus s a) x hx
      refine ⟨(e, s.at e), mem_atEnd.2 ⟨he, .inl rfl⟩, ?_⟩
      simp only [plus_at, Sum.at] at le ⊢; nlinarith
    · obtain ⟨e, he, le⟩ := ends_least outer (v.plus t a) x hx
      refine ⟨(e, t.at e - 1), mem_atEnd.2 ⟨he, .inr rfl⟩, ?_⟩
      simp only [plus_at, Sum.at] at le ⊢; nlinarith

private lemma ends_only : ∀ {n : ℕ} (N : Nest n), Full N → ∀ e ∈ ends N, e ∈ N.trips ∧ ∃ v : Sum n, ∀ x ∈ N.trips, x ≠ e → v.at e < v.at x
  | 0, _, _, _, _ => ⟨mem_singleton.2 rfl, Sum.num 0 0, fun _ _ ne => absurd rfl ne⟩
  | n + 1, (outer, s, t), ⟨full, some_⟩, (e, i), h => by
    obtain ⟨he, h⟩ := mem_atEnd.1 h
    obtain ⟨mem, v, hv⟩ := ends_only outer full e he
    have pos := some_ e mem
    rcases h with rfl | rfl
    on_goal 1 => refine ⟨mem_inside.2 ⟨mem, le_rfl, pos⟩, (v.plus s (-1), 1), ?_⟩
    on_goal 2 => refine ⟨mem_inside.2 ⟨mem, by omega, by omega⟩, (v.plus t 1, -1), ?_⟩
    all_goals
      rintro ⟨x, j⟩ hx ne
      obtain ⟨hx, lo, hi⟩ := mem_inside.1 hx
      simp only [Sum.at, plus_at]
      by_cases same : x = e
      · subst same
        have : j ≠ _ := fun h => ne (Prod.ext rfl h)
        omega
      · have := hv x hx same
        omega

private lemma sum_dot (at_ : Fin m → Sum n) (w : Fin m → ℤ) : ∃ v : Sum n, ∀ x, v.at x = w ⬝ᵥ fun k => (at_ k).at x := by
  induction m with
  | zero => exact ⟨.num n 0, fun x => by simp [num_at, dotProduct]⟩
  | succ m ih =>
    obtain ⟨v, hv⟩ := ih (fun k => at_ k.succ) fun k => w k.succ
    exact ⟨v.plus (at_ 0) (w 0), fun x => by rw [plus_at, hv]; simp [dotProduct, Fin.sum_univ_succ, add_comm]⟩

/-- **The corners from the ends of the loops,** with no trip listed. Coordinate `k` of the store is the sum `at_ k` of the loops, and
the ends of the loops are sums. Every corner is stored where each loop is at its first or last trip. Where the loops can be solved
from the coordinates, up to a multiple, each such cell is a corner. -/
theorem nest_corners (N : Nest n) (full : Full N) (at_ : Fin m → Sum n) :
    let cell (x : Trip n) (k : Fin m) := (at_ k).at x
    (corners (N.trips.image cell) ⊆ (ends N).image cell ∧ (ends N).image cell ⊆ N.trips.image cell) ∧
      ((∀ v : Sum n, ∃ D > 0, ∃ (w : Fin m → ℤ) (c : ℤ), ∀ x, D * v.at x = w ⬝ᵥ cell x + c) →
        corners (N.trips.image cell) = (ends N).image cell) := by
  intro cell
  have sub : corners (N.trips.image cell) ⊆ (ends N).image cell := fun c hc => by
    obtain ⟨mem, w, hw⟩ := mem_corners.1 hc
    obtain ⟨x, hx, rfl⟩ := mem_image.1 mem
    obtain ⟨v, hv⟩ := sum_dot at_ w
    obtain ⟨e, he, le⟩ := ends_least N v x hx
    refine mem_image.2 ⟨e, he, by_contra fun ne => ?_⟩
    have := hw _ (mem_image_of_mem cell (ends_only N full e he).1) ne
    rw [hv, hv] at le; exact absurd this (not_lt.2 le)
  refine ⟨⟨sub, image_subset_image fun e he => (ends_only N full e he).1⟩, fun solved => sub.antisymm fun c hc => ?_⟩
  obtain ⟨e, he, rfl⟩ := mem_image.1 hc
  obtain ⟨mem, v, hv⟩ := ends_only N full e he
  obtain ⟨D, pos, w, c, hw⟩ := solved v
  refine mem_corners.2 ⟨mem_image_of_mem _ mem, w, fun p hp ne => ?_⟩
  obtain ⟨x, hx, rfl⟩ := mem_image.1 hp; have := mul_lt_mul_of_pos_left (hv x hx fun h => ne (h ▸ rfl)) pos
  rw [hw, hw] at this; linarith

end NormalForm.Core.Corners
