import Mathlib.Data.Set.Card
import NormalForm.Core.FreeTrips

/-!
# One run for each outcome of the tests on trips

A key can answer the tests on trips ahead of its run, and run the body once for each way that they come out together at some trip. In such a run
each trip is free, so it stands for all the trips with that outcome. `outcomes_decide` says that this is enough, and `outcomes_key` what the key has
to hold: each value it met with the set of trips where it met it. A test that is not answered stays a symbol, so any choice of tests will do.
-/
namespace NormalForm.Core.FreeTrips
open Hash
open _root_.Function (update)
open NormalForm.Terms (Meaning)
open scoped Classical

variable {I : Type} [Countable I] (F : Formulas I) {x y : Body I} {ν μ : ℕ → ℕ} {S : Set Trips}

/-- Answers for some of the tests: the test holds, it does not, or it is left as it is. -/
abbrev Answers (I : Type) := I → Option Bool
/-- They are right at the trips `e`. -/
def Answers.At (s : Answers I) (e : Trips) : Prop := ∀ t b, s t = some b → (0 < F.at_ t e ↔ b = true)
/-- The body with the answers put in. Inside a loop those tests are left that read its trip, and inside a recurrence all of them. -/
noncomputable def Body.settle (s : Answers I) : Body I → Body I
  | .add x y => .add (x.settle s) (y.settle s)
  | .mul x y => .mul (x.settle s) (y.settle s)
  | .max x y => .max (x.settle s) (y.settle s)
  | .div x y => .div (x.settle s) (y.settle s)
  | .call f x => .call f (x.settle s)
  | .choose t x y => match s t with
    | some true => x.settle s
    | some false => y.settle s
    | none => .choose t (x.settle s) (y.settle s)
  | .fold op n a x => .fold op n a (x.settle fun t => if a ∈ F.reads t then none else s t)
  | x => x

omit [Countable I] in
theorem at_update {t : I} {a : ℕ} (h : a ∉ F.reads t) (e : Trips) (k : ℤ) : F.at_ t (update e a k) = F.at_ t e :=
  (F.right (ν := id) (e := e) fun b hb => by simp [show b ≠ a from fun h' => h (h' ▸ hb)]).symm.trans (F.right (ν := id) fun _ _ => rfl)

omit [Countable I] in
/-- Right answers change no value. -/
theorem settle_value (x : Body I) (r : State) : ∀ {s : Answers I} {e : Trips}, s.At F e → (x.settle F s).run F r e = x.run F r e := by
  induction x with intro s e h
  | lit | number | load | before | recurrence => rfl
  | add x y hx hy | mul x y hx hy | max x y hx hy | div x y hx hy => simp only [Body.settle, Body.run, hx h, hy h]
  | call f x hx => simp only [Body.settle, Body.run, hx h]
  | choose t x y hx hy =>
    have := h t
    rcases hs : s t with _ | _ | _ <;> simp_all [Body.settle]
  | fold op n a x hx =>
    simp only [Body.settle, Body.run]
    refine congrArg (op.value _) (funext fun k => hx fun t b ht => ?_)
    by_cases ha : a ∈ F.reads t
    · simp [ha] at ht
    · rw [at_update F ha]; exact h t b (by simpa [ha] using ht)
omit [Countable I] in
theorem settle_reads (x : Body I) : ∀ s, (x.settle F s).reads F ⊆ x.reads F := by
  induction x with intro s
  | lit | number | load | before | recurrence => exact subset_rfl
  | add x y hx hy | mul x y hx hy | max x y hx hy | div x y hx hy => exact Set.union_subset_union (hx s) (hy s)
  | call f x hx => exact hx s
  | choose t x y hx hy =>
    have hx := hx s; have hy := hy s
    rcases hs : s t with _ | _ | _ <;> simp only [Body.settle, hs, Body.reads]
    · exact Set.union_subset_union subset_rfl (Set.union_subset_union hx hy)
    · exact fun a ha => .inr (.inr (hy ha))
    · exact fun a ha => .inr (.inl (hx ha))
  | fold op n a x hx => exact Set.union_subset_union subset_rfl (Set.sdiff_subset_sdiff_left (hx _))
omit [Countable I] in
theorem settle_right (x : Body I) : ∀ s, x.Right F ν → (x.settle F s).Right F ν := by
  induction x with intro s h
  | lit | number | load | before | recurrence => exact h
  | add x y hx hy | mul x y hx hy | max x y hx hy | div x y hx hy => exact ⟨hx s h.1, hy s h.2⟩
  | call f x hx => exact hx s h
  | choose t x y hx hy =>
    rcases hs : s t with _ | _ | _ <;> simp only [Body.settle, hs]
    exacts [⟨hx s h.1, hy s h.2⟩, hy s h.2, hx s h.1]
  | fold op n a x hx => exact ⟨hx _ h.1, fun b hb => h.2 b (settle_reads F x _ hb)⟩

/-- **One run for each outcome is enough.** `s e` and `t e` are the answers at the trips `e`, for each kernel its own tests. There are only so many
answers, and one run serves all the trips that have them. If at each trip of the box `S` the two runs that serve it gave one value, the two bodies
are one at each trip of `S`. The two may have other tests, and as many as they like. -/
theorem outcomes_decide {s t : Trips → Answers I} (hs : ∀ e ∈ S, (s e).At F e) (ht : ∀ e ∈ S, (t e).At F e)
    (hx : x.Right F ν) (hy : y.Right F μ) (nx : ∀ a ∈ x.reads F, ν a = a) (ny : ∀ a ∈ y.reads F, μ a = a)
    (same : ∀ e ∈ S, (x.settle F (s e)).key F ν = (y.settle F (t e)).key F μ) : ∀ e ∈ S, x.value F e = y.value F e := fun e he => by
  rw [Body.value, Body.value, ← settle_value F x _ (hs e he), ← settle_value F y _ (ht e he)]
  exact free_key F (settle_right F x _ hx) (settle_right F y _ hy) (same e he) (fun a ha => by rw [nx a (settle_reads F x _ ha)])
    fun a ha => by rw [ny a (settle_reads F y _ ha)]

/-- **What the key holds:** each value that a run gave, with the trips where it did. Two outcomes with one value are one entry, so a test that
changes nothing leaves no trace. The values alone will not do: `a < 18` and `a < 19` have the same two. -/
def outcomesKey {X V : Type*} (S : Set X) (run : X → V) : Set (V × Set X) := (fun e => (run e, {f ∈ S | run f = run e})) '' S
theorem outcomes_key {X V : Type*} {S : Set X} {p q : X → V} : outcomesKey S p = outcomesKey S q ↔ ∀ e ∈ S, p e = q e := by
  refine ⟨fun one e he => ?_, fun h => Set.image_congr fun e he => Prod.ext (h e he) (Set.ext fun f => and_congr_right fun hf => by
    rw [h e he, h f hf])⟩
  have mem : (p e, {f ∈ S | p f = p e}) ∈ outcomesKey S q := one ▸ ⟨e, he, rfl⟩
  obtain ⟨f, hf, eq⟩ := mem
  obtain ⟨val, trips⟩ := Prod.mk.inj eq
  have : e ∈ {g ∈ S | q g = q f} := trips ▸ ⟨he, rfl⟩
  exact val.symm.trans this.2.symm

/-- **A loop may be cut** in its first `m` trips and the rest. -/
theorem loop_cut (op : Reduction) (f : ℕ → Meaning) (m n : ℕ) : total op ((Multiset.range (m + n)).map f) =
    match op with
    | .add => total .add ((Multiset.range m).map f) + total .add ((Multiset.range n).map fun k => f (m + k))
    | .maximum => (total .maximum ((Multiset.range m).map f)).max (total .maximum ((Multiset.range n).map fun k => f (m + k))) := by
  rw [Multiset.range_add]
  cases op
  · simp [total]
  · simp only [total, Multiset.map_add, Multiset.map_map]
    conv_lhs => rw [← Meaning.max_self (.mk (.lit maximumStart))]
    exact Multiset.fold_add _ _ _ _ _

/-! ### How many outcomes -/

/-- **Tests on one trip add up:** `t` of them have at most `t + 1` outcomes, and not `2 ^ t`. `x == c` counts as two, `x < c` and `x < c + 1`. -/
theorem outcomes_add_up {t : ℕ} (c : Fin t → ℤ) : (Set.range fun x : ℤ => Finset.univ.filter fun i => x < c i).ncard ≤ t + 1 := by
  refine (Set.ncard_le_ncard_of_injOn Finset.card (t := ↑(Finset.range (t + 1))) ?_ ?_).trans (by rw [Set.ncard_coe_finset, Finset.card_range])
  · rintro _ ⟨x, rfl⟩
    simpa [Nat.lt_succ_iff] using Finset.card_le_univ (α := Fin t) _
  · rintro _ ⟨x, rfl⟩ _ ⟨y, rfl⟩ same
    rcases le_total x y with h | h
    · exact (Finset.eq_of_subset_of_card_le (fun i => by simpa using fun hi => h.trans_lt hi) same.le).symm
    · exact Finset.eq_of_subset_of_card_le (fun i => by simpa using fun hi => h.trans_lt hi) same.ge

/-- **No trip of the loop will do for the free one.** At each trip `k` some two indices meet that are not one. -/
theorem no_trip_is_free (k : ℤ) : ∃ f g : ℤ → ℤ, (∀ a, f a = a) ∧ (∀ a, g a = 2 * a - k) ∧ f k = g k ∧ ∀ a ≠ k, f a ≠ g a :=
  ⟨_, _, fun _ => rfl, fun _ => rfl, by ring, fun a h => by simp only [ne_eq]; omega⟩
/-- **Nor will one loop at a time.** Here two values differ only where both loops are off their first outcome. -/
theorem one_at_a_time : ∃ f g : ℤ × ℤ → Bool, f ≠ g ∧ ∀ a b, a < 3 ∨ b < 3 → f (a, b) = g (a, b) :=
  ⟨fun t => decide (3 ≤ t.1 ∧ 3 ≤ t.2), fun _ => false, fun h => by simpa using congrFun h (3, 3), fun a b h => by simp; omega⟩

end NormalForm.Core.FreeTrips
