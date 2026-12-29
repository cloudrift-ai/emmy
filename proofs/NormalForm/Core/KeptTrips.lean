import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Combinatorics.Pigeonhole
import Mathlib.Data.Int.Interval
import Mathlib.Tactic.LinearCombination
import NormalForm.Core.TestSets

/-!
# How many trips to keep, chosen from the body

A trip of a sum often computes a product: a number that depends on the trip, as `a * (a - 1)`, times loads. `trips_tell`: any `k` trips
tell such products apart where, for each buffer, the loads of it and the degree of the number together stay below `k`. So a loop need not
be refused for its loads or for its trip in the value: it keeps more trips, and the key has their number.
-/

namespace NormalForm.Core.KeptTrips
open Finset Polynomial

/-! ### How many trips tell the loads of one buffer apart

A product or a sum does not say in which order its operands come. So at each kept trip the loads of two terms can be paired in another
way. Here a trip of one kernel is compared with the same trip of the other, which a fingerprint gets by hashing each trip with its place. -/

variable {n : ℕ}
/-- The place of a load, as a sum: where it starts, and its step from trip to trip. -/
abbrev Line (n : ℕ) := (Fin n → ℤ) × (Fin n → ℤ)
def Line.at (l : Line n) (t : ℤ) : Fin n → ℤ := fun k => l.1 k + l.2 k * t

theorem line_of_two {l m : Line n} {s t : ℤ} (ne : s ≠ t) (hs : l.at s = m.at s) (ht : l.at t = m.at t) : l = m := by
  have step k : l.2 k = m.2 k := by
    have a := congrFun hs k; have b := congrFun ht k; simp only [Line.at] at a b
    have : (l.2 k - m.2 k) * (s - t) = 0 := by linear_combination a - b
    rcases mul_eq_zero.1 this with h | h <;> [omega; exact absurd (by omega) ne]
  refine Prod.ext (funext fun k => ?_) (funext step)
  have a := congrFun hs k; simp only [Line.at, step k] at a; omega

/-- **Operands without an order.** Each operand is told by more trips than its size. Two lists of operands that agree, in some
order, at more trips than the sizes of one list add up to are the same list. A load has size one; an operand may be such a list again. -/
theorem operands_told {A V : Type*} (at' : ℤ → A → V) (size : A → ℕ) (T : Finset ℤ) (F G : Multiset A)
    (told : ∀ a ∈ F, ∀ b ∈ G, ∀ S ⊆ T, size b < #S → (∀ t ∈ S, at' t a = at' t b) → a = b)
    (few : (G.map size).sum < #T) (h : ∀ t ∈ T, F.map (at' t) = G.map (at' t)) : F = G := by
  classical
  induction F using Multiset.induction generalizing G with
  | empty =>
    obtain ⟨t, ht⟩ := card_pos.1 (by omega : 0 < #T)
    simpa [eq_comm] using h t ht
  | cons l F ih =>
    have hit : ∀ t ∈ T, ∃ m ∈ G, at' t m = at' t l := fun t ht => Multiset.mem_map.1 (h t ht ▸ by simp)
    have : Nonempty A := ⟨l⟩
    choose! f hf eq using hit
    have maps : ∀ t ∈ T, f t ∈ G.toFinset := fun t ht => by simpa using hf t ht
    have small : ∑ b ∈ G.toFinset, size b ≤ (G.map size).sum := by
      rw [Finset.sum_multiset_map_count]
      exact Finset.sum_le_sum fun b hb => by
        have := Multiset.count_pos.2 (Multiset.mem_toFinset.1 hb); simpa using Nat.le_mul_of_pos_left _ this
    obtain ⟨b, hb, more⟩ := Finset.exists_lt_of_sum_lt (lt_of_le_of_lt small (card_eq_sum_card_fiberwise maps ▸ few))
    have hb := Multiset.mem_toFinset.1 hb
    have same : l = b := told l (by simp) b hb _ (filter_subset _ _) more fun t ht => by
      obtain ⟨inT, is⟩ := mem_filter.1 ht; exact is ▸ (eq t inT).symm
    obtain ⟨G, rfl⟩ := Multiset.exists_cons_of_mem (same ▸ hb)
    rw [ih G (fun a ha b hb => told a (by simp [ha]) b (by simp [hb])) (by simp at few; omega) fun t ht => by simpa using h t ht]

/-- **More trips than loads.** Two terms load one buffer, their loads agree in some order at each kept trip, and there are more kept trips
than loads. Then the terms load the same at every trip. So the first two and the last two trips tell up to three loads. -/
theorem more_trips_than_loads (T : Finset ℤ) (F G : Multiset (Line n)) (few : G.card < #T)
    (h : ∀ t ∈ T, F.map (·.at t) = G.map (·.at t)) : F = G := by
  refine operands_told (fun t l => l.at t) (fun _ => 1) T F G (fun a _ b _ S _ more eq => ?_) (by simpa using few) h
  obtain ⟨s, hs, t, ht, ne⟩ := one_lt_card.1 more
  exact line_of_two ne (eq s hs) (eq t ht)

/-- **An operation on operations,** as `(X[i] + X[j]) * (X[k] + X[l])`. The loads are counted over all of it. -/
theorem nested_told (T : Finset ℤ) (F G : Multiset (Multiset (Line n))) (few : (G.map Multiset.card).sum < #T)
    (h : ∀ t ∈ T, F.map (Multiset.map (·.at t)) = G.map (Multiset.map (·.at t))) : F = G :=
  operands_told (fun t => Multiset.map (·.at t)) Multiset.card T F G (fun a _ b _ S _ more eq => more_trips_than_loads S a b more eq) few h

/-- **Loads that move by one step.** Two trips tell two such terms, however many loads they have. -/
theorem one_step_told (F G : Multiset (Line n)) (p q : Fin n → ℤ) (hF : ∀ l ∈ F, l.2 = p) (hG : ∀ l ∈ G, l.2 = q) {s t : ℤ} (ne : s ≠ t)
    (hs : F.map (·.at s) = G.map (·.at s)) (ht : F.map (·.at t) = G.map (·.at t)) : F = G := by
  have form (H : Multiset (Line n)) (r : Fin n → ℤ) (hH : ∀ l ∈ H, l.2 = r) (t : ℤ) : H.map (·.at t) = (H.map Prod.fst).map (· + fun k => r k * t) := by
    rw [Multiset.map_map]; exact Multiset.map_congr rfl fun l hl => by simp only [Function.comp, ← hH l hl]; rfl
  have card : F.card = G.card := by simpa using congrArg Multiset.card hs
  rcases F.empty_or_exists_mem with rfl | ⟨l, hl⟩
  · exact (Multiset.card_eq_zero.1 (by simpa using card.symm)).symm
  have total k (t : ℤ) (H : Multiset (Line n)) (r) (hH : ∀ l ∈ H, l.2 = r) : ((H.map (·.at t)).map (· k)).sum = (H.map (·.1 k)).sum + H.card * (r k * t) := by
    rw [form H r hH, Multiset.map_map, Multiset.map_map]; simp [Function.comp_def, Multiset.sum_map_add]
  have pq : p = q := funext fun k => by
    have a := total k s F p hF; have b := total k t F p hF; rw [hs, total k s G q hG] at a; rw [ht, total k t G q hG] at b
    have pos : (F.card : ℤ) ≠ 0 := by exact_mod_cast (Multiset.card_pos_iff_exists_mem.2 ⟨l, hl⟩).ne'
    rw [← card] at a b
    have : (F.card : ℤ) * ((p k - q k) * (s - t)) = 0 := by linear_combination b - a
    rcases mul_eq_zero.1 ((mul_eq_zero.1 this).resolve_left pos) with h | h <;> [omega; exact absurd (by omega) ne]
  subst pq
  rw [form F p hF, form G p hG] at hs
  have first := Multiset.map_injective (add_left_injective _) hs
  have back (H : Multiset (Line n)) (hH : ∀ l ∈ H, l.2 = p) : (H.map Prod.fst).map (·, p) = H := by
    rw [Multiset.map_map]; conv_rhs => rw [← Multiset.map_id H]
    exact Multiset.map_congr rfl fun l hl => Prod.ext rfl (hH l hl).symm
  rw [← back F hF, first, back G hG]

/-! ### Products of a number and loads -/

/-- A number that depends on the trip, times loads of each buffer. -/
structure Product (n : ℕ) where
  number : ℚ[X]
  loads : ℕ → Multiset (Line n)

/-- The number at a trip. -/
noncomputable def on (p : ℚ[X]) (t : ℤ) : ℚ := p.eval (t : ℚ)

/-- What it is at a trip: the number, and the cells that are loaded. Nothing times the loads is nothing. -/
noncomputable def Product.at (P : Product n) (t : ℤ) : ℚ × (ℕ → Multiset (Fin n → ℤ)) :=
  (on P.number t, if on P.number t = 0 then 0 else fun b => (P.loads b).map (·.at t))

/-- Where the number is not nothing: at all kept trips but as many as its degree. -/
theorem some_left (T : Finset ℤ) {p : ℚ[X]} (ne : p ≠ 0) : #T ≤ #{t ∈ T | on p t ≠ 0} + p.natDegree := by
  have none : #{t ∈ T | on p t = 0} ≤ p.natDegree := by
    refine (card_le_card_of_injOn (fun t : ℤ => (t : ℚ)) (fun t ht => ?_) Int.cast_injective.injOn).trans
      ((Multiset.toFinset_card_le _).trans (card_roots' p))
    simpa [on, ne] using (mem_filter.1 ht).2
  have := card_filter_add_card_filter_not (s := T) (fun t => on p t = 0)
  simp only [ne_eq] at *
  omega

theorem same_number {T : Finset ℤ} {p q : ℚ[X]} (hp : p.natDegree < #T) (hq : q.natDegree < #T)
    (h : ∀ t ∈ T, on p t = on q t) : p = q := by
  by_contra ne
  have := some_left T (sub_ne_zero.2 ne)
  rw [filter_false_of_mem fun t ht => by simpa [on, sub_eq_zero] using h t ht, card_empty, zero_add] at this
  exact absurd (natDegree_sub_le p q) (by omega)

/-- Alike at the kept trips, two products are one where the loads are told by the trips at which the number is not nothing. -/
theorem one_product {T : Finset ℤ} {P Q : Product n} (hP : P.number.natDegree < #T) (hQ : Q.number.natDegree < #T)
    (same : Set.EqOn P.at Q.at T) (tell : ∀ b, ∀ R : Finset ℤ, #T ≤ #R + P.number.natDegree →
      (∀ t ∈ R, (P.loads b).map (·.at t) = (Q.loads b).map (·.at t)) → P.loads b = Q.loads b) : P.at = Q.at := by
  obtain ⟨p, F⟩ := P; obtain ⟨q, G⟩ := Q
  obtain rfl : p = q := same_number hP hQ fun t ht => congrArg Prod.fst (same ht)
  by_cases ne : p = 0
  · funext t; simp [Product.at, on, ne]
  rw [show F = G from funext fun b => tell b _ (some_left T ne) fun t ht => by
    obtain ⟨ht, ne⟩ := mem_filter.1 ht; simpa [Product.at, ne] using congrFun (congrArg Prod.snd (same ht)) b]

/-- **Loads and degree.** The products whose loads of one buffer, with the degree of the number, are fewer than the kept trips. -/
theorem trips_tell (T : Finset ℤ) (S : Set ℤ) :
    Tells (T : Set ℤ) S {f | ∃ P : Product n, (∀ b, (P.loads b).card + P.number.natDegree < #T) ∧ f = P.at} := by
  rintro _ ⟨P, hP, rfl⟩ _ ⟨Q, hQ, rfl⟩ same t -
  have deg := same_number (T := T) (by have := hP 0; omega) (by have := hQ 0; omega) fun t ht => congrArg Prod.fst (same ht)
  exact congrFun (one_product (by have := hP 0; omega) (by have := hQ 0; omega) same fun b R hR => more_trips_than_loads R _ _
    (by have := hQ b; rw [← deg] at this; omega)) t

/-- **Loads that move by one step,** in each buffer. Two trips more than the degree tell them, however many they are. -/
theorem steps_tell (T : Finset ℤ) (S : Set ℤ) :
    Tells (T : Set ℤ) S {f | ∃ P : Product n, P.number.natDegree + 1 < #T ∧ (∀ b, ∃ s, ∀ l ∈ P.loads b, l.2 = s) ∧ f = P.at} := by
  rintro _ ⟨P, hp, hF, rfl⟩ _ ⟨Q, hq, hG, rfl⟩ same t -
  refine congrFun (one_product (by omega) (by omega) same fun b R hR at_ => ?_) t
  obtain ⟨s, hs, t', ht, st⟩ := one_lt_card.1 (by omega : 1 < #R)
  obtain ⟨u, hu⟩ := hF b
  obtain ⟨v, hv⟩ := hG b
  exact one_step_told _ _ u v hu hv st (at_ s hs) (at_ t' ht)

/-- **A key with the number of kept trips in it.** `c.1` is the count of a stretch and `c.2` how many of its trips are kept, wherever they
are. Two such keys are one exactly where the counts are, and the products are one at every trip. -/
theorem kept_key {H : Type*} {keep : ℕ × ℕ → Finset ℤ} {hash : ℤ → ℚ × (ℕ → Multiset (Fin n → ℤ)) → H}
    (apart : ∀ t, Function.Injective (hash t)) {c d : ℕ × ℕ} {P Q : Product n}
    (keeps : ∀ c, c.2 ≤ c.1 → #(keep c) = c.2 ∧ keep c ⊆ Ico 0 (c.1 : ℤ))
    (hP : c.2 ≤ c.1 ∧ ∀ b, (P.loads b).card + P.number.natDegree < c.2)
    (hQ : d.2 ≤ d.1 ∧ ∀ b, (Q.loads b).card + Q.number.natDegree < d.2) :
    key id (fun c => (keep c : Set ℤ)) hash ⟨c, P.at⟩ = key id (fun c => (keep c : Set ℤ)) hash ⟨d, Q.at⟩ ↔
      c = d ∧ Set.EqOn P.at Q.at (Set.Ico 0 (c.1 : ℤ)) :=
  one_key (allowed := {c : ℕ × ℕ | c.2 ≤ c.1}) (S := fun c : ℕ × ℕ => Set.Ico 0 (c.1 : ℤ))
    (C := fun c : ℕ × ℕ => {f | ∃ P : Product n, (∀ b, (P.loads b).card + P.number.natDegree < c.2) ∧ f = P.at})
    (fun _ _ _ _ same _ => same) (fun c hc => by simpa only [(keeps c hc).1] using trips_tell (n := n) (keep c) _)
    (fun c hc t ht => by simpa using (keeps c hc).2 ht) (fun _ _ _ _ _ _ t _ same => apart t same)
    ⟨hP.1, P, hP.2, rfl⟩ ⟨hQ.1, Q, hQ.2, rfl⟩

end NormalForm.Core.KeptTrips
