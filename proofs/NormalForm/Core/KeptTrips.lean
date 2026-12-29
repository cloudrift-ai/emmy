import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Int.Interval
import NormalForm.Core.Loads
import NormalForm.Core.TestSets

/-!
# How many trips to keep, chosen from the body

A trip of a sum often computes a product: a number that depends on the trip, as `a * (a - 1)`, times loads. `trips_tell`: any `k` trips
tell such products apart where, for each buffer, the loads of it and the degree of the number together stay below `k`. So a loop need not
be refused for its loads or for its trip in the value: it keeps more trips, and the key has their number.
-/

namespace NormalForm.Core.KeptTrips
open Finset Loads Polynomial

variable {n : ℕ}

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
