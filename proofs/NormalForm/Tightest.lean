import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Order
import NormalForm.Difference

/-!
# Comparisons of two loop coordinates and a number

Tightening through each variable once leaves bounds that are closed: the bound from `a` to `b` is at most the sum of those
from `a` to `k` and from `k` to `b`. Closed bounds have a solution that takes any value they allow for one difference:
give two variables that difference, then the others one at a time. Each has a value left, since its greatest lower bound
is at most its least upper bound, and both are whole. Everything else follows from this.
-/

namespace NormalForm

variable {n : ℕ} {S T : System n} {B : Bounds n} {x : Fin (n + 1) → ℤ} {a b k : Fin (n + 1)} {c : ℤ}

/-! ### Tightening keeps the solutions, and derives every bound -/

/-- The assignment is within the bounds. -/
def Bounds.Hold (B : Bounds n) (x : Fin (n + 1) → ℤ) : Prop := ∀ a b, ((x a - x b : ℤ) : WithTop ℤ) ≤ B a b

theorem hold_written : S.written.Hold x ↔ ∀ d ∈ S, d.Holds x := by
  induction S with
  | nil =>
    simp only [Bounds.Hold, System.written, List.not_mem_nil, false_imp_iff, implies_true, iff_true]
    intro a b
    split
    · simp_all
    · exact le_top
  | cons d S ih =>
    rw [List.forall_mem_cons, ← ih]
    simp only [Bounds.Hold, System.written]
    refine ⟨fun h => ⟨?_, fun a b => (h a b).trans ?_⟩, fun ⟨hd, h⟩ a b => ?_⟩
    · have := h d.left d.right
      rw [ite_eq_left ⟨rfl, rfl⟩] at this
      exact WithTop.coe_le_coe.1 (this.trans (min_le_left _ _))
    · split
      exacts [min_le_right _ _, le_rfl]
    · split
      · rename_i eq
        obtain ⟨rfl, rfl⟩ := eq
        exact le_min (WithTop.coe_le_coe.2 hd) (h _ _)
      · exact h a b

theorem hold_through : (B.through k).Hold x ↔ B.Hold x := by
  refine ⟨fun h a b => (h a b).trans (min_le_left _ _), fun h a b => le_min (h a b) ?_⟩
  have := add_le_add (h a k) (h k b)
  rwa [← WithTop.coe_add, sub_add_sub_cancel] at this

theorem hold_closure : S.closure.Hold x ↔ ∀ d ∈ S, d.Holds x := by
  rw [← hold_written, System.closure]
  generalize S.written = B
  induction List.finRange (n + 1) generalizing B with
  | nil => rfl
  | cons k ks ih => rw [List.foldl_cons, ih, hold_through]

theorem closure_bounds : Statement.closure_bounds := fun _ _ _ => and_congr_right fun _ => hold_closure.symm

theorem System.Derives.append (h : S.Derives a k c) {d : ℤ} (h' : S.Derives k b d) : S.Derives a b (c + d) := by
  induction h with
  | nil => rwa [zero_add]
  | cons mem _ ih => rw [add_assoc]; exact .cons mem (ih h')

theorem System.Derives.sound (h : S.Derives a b c) (hx : S.Solves x) : x a - x b ≤ c := by
  induction h with
  | nil => simp
  | cons mem _ ih => have := hx.2 _ mem; unfold Difference.Holds at this; omega

theorem derives_written : ∀ {S : System n} {a b : Fin (n + 1)} {c : ℤ}, S.written a b = c → S.Derives a b c
  | [], a, b, c, h => by
    simp only [System.written] at h
    split at h
    · rename_i eq
      obtain rfl : 0 = c := WithTop.coe_injective h
      exact eq ▸ .nil a
    · simp at h
  | d :: S, a, b, c, h => by
    have more {a b : Fin (n + 1)} {c : ℤ} (h : System.Derives S a b c) : System.Derives (d :: S) a b c := by
      induction h with
      | nil => exact .nil _
      | cons mem _ ih => exact .cons (List.mem_cons_of_mem _ mem) ih
    simp only [System.written] at h
    split at h
    · rename_i eq
      obtain ⟨rfl, rfl⟩ := eq
      rcases min_choice (d.bound : WithTop ℤ) (System.written S d.left d.right) with m | m <;> rw [m] at h
      · obtain rfl := WithTop.coe_injective h
        simpa using System.Derives.cons (S := d :: S) List.mem_cons_self (.nil d.right)
      · exact more (derives_written h)
    · exact more (derives_written h)

theorem derives_closure : ∀ {a b c}, S.closure a b = (c : ℤ) → S.Derives a b c := by
  suffices ∀ (ks : List (Fin (n + 1))) (B : Bounds n), (∀ a b (c : ℤ), B a b = c → S.Derives a b c) →
      ∀ a b (c : ℤ), ks.foldl Bounds.through B a b = c → S.Derives a b c from
    fun {a b c} => this _ _ (fun _ _ _ => derives_written) a b c
  intro ks
  induction ks with
  | nil => exact fun B h => h
  | cons k ks ih =>
    refine fun B h => ih _ fun a b c eq => ?_
    rcases min_choice (B a b) (B a k + B k b) with m | m <;> rw [Bounds.through, m] at eq
    · exact h _ _ _ eq
    · obtain ⟨p, q, hp, hq, rfl⟩ := WithTop.add_eq_coe.1 eq
      exact (h _ _ _ hp.symm).append (h _ _ _ hq.symm)

/-! ### Tightening once through each variable is enough -/

/-- No bound is above the sum of the two through `k`. -/
def Bounds.ClosedAt (B : Bounds n) (k : Fin (n + 1)) : Prop := ∀ a b, B a b ≤ B a k + B k b

/-- Tightening through `j` closes the bounds at `j` and leaves them closed where they were. -/
theorem closed_through {j : Fin (n + 1)} (diagonal : 0 ≤ B j j) (h : k = j ∨ B.ClosedAt k) :
    (B.through j).ClosedAt k := by
  intro a b
  have drop (u v : WithTop ℤ) : u + v ≤ u + B j j + v := by
    simpa using add_le_add_left (add_le_add_right diagonal u) v
  rcases h with rfl | h
  · refine (min_le_right _ _).trans (add_le_add (le_min le_rfl ?_) (le_min le_rfl ?_))
    · simpa using add_le_add_right diagonal (B a k)
    · simpa using add_le_add_left diagonal (B k b)
  · rcases min_choice (B a k) (B a j + B j k) with m | m <;> rcases min_choice (B k b) (B k j + B j b) with m' | m' <;>
      simp only [Bounds.through, m, m']
    · exact (min_le_left _ _).trans (h a b)
    · refine (min_le_right _ _).trans ?_
      rw [← add_assoc]
      exact add_le_add_left (h a j) _
    · refine (min_le_right _ _).trans ?_
      rw [add_assoc]
      exact add_le_add_right (h j b) _
    · refine (min_le_right _ _).trans ((drop _ _).trans ?_)
      calc B a j + B j j + B j b ≤ B a j + (B j k + B k j) + B j b :=
            add_le_add_left (add_le_add_right (h j j) _) _
        _ = B a j + B j k + (B k j + B j b) := by simp only [add_assoc]

theorem closed_foldl : ∀ (ks : List (Fin (n + 1))) (B : Bounds n), (∀ a, 0 ≤ ks.foldl Bounds.through B a a) →
    (∀ a b, ks.foldl Bounds.through B a b ≤ B a b) ∧
      ∀ k, k ∈ ks ∨ B.ClosedAt k → (ks.foldl Bounds.through B).ClosedAt k
  | [], B, _ => ⟨fun _ _ => le_rfl, fun k h => h.resolve_left List.not_mem_nil⟩
  | j :: ks, B, diagonal => by
    obtain ⟨le, closed⟩ := closed_foldl ks (B.through j) diagonal
    have le (a b) := (le a b).trans (min_le_left (B a b) (B a j + B j b))
    refine ⟨le, fun k h => closed k ?_⟩
    rw [List.mem_cons, or_assoc] at h
    have now := closed_through (k := k) ((diagonal j).trans (le j j))
    tauto

theorem closure_closed (diagonal : ∀ a, 0 ≤ S.closure a a) (k : Fin (n + 1)) : S.closure.ClosedAt k :=
  (closed_foldl _ _ diagonal).2 k (.inl (List.mem_finRange k))

theorem closure_self (diagonal : ∀ a, 0 ≤ S.closure a a) (a : Fin (n + 1)) : S.closure a a = 0 := by
  refine (((closed_foldl _ _ diagonal).1 a a).trans ?_).antisymm (diagonal a)
  clear diagonal
  induction S with
  | nil => simp [System.written]
  | cons d S ih => simp only [System.written]; split; exacts [(min_le_right _ _).trans ih, ih]

/-! ### Closed bounds have solutions -/

/-- **One variable more.** A whole number lies above every lower bound and below every upper bound, where each lower bound
is at most each upper bound. -/
theorem exists_between (s : Finset (Fin (n + 1))) (x : Fin (n + 1) → ℤ) (P Q : Fin (n + 1) → WithTop ℤ)
    (h : ∀ a ∈ s, ∀ b ∈ s, ((x a - x b : ℤ) : WithTop ℤ) ≤ P a + Q b) :
    ∃ v : ℤ, ∀ a ∈ s, ((x a - v : ℤ) : WithTop ℤ) ≤ P a ∧ ((v - x a : ℤ) : WithTop ℤ) ≤ Q a := by
  let lower := (s.filter (P · ≠ ⊤)).image fun a => x a - (P a).untopD 0
  let upper := (s.filter (Q · ≠ ⊤)).image fun a => x a + (Q a).untopD 0
  have ordered : ∀ l ∈ lower, ∀ u ∈ upper, l ≤ u := by
    simp only [lower, upper, Finset.forall_mem_image, Finset.mem_filter]
    rintro a ⟨ha, hP⟩ b ⟨hb, hQ⟩
    have := h a ha b hb
    obtain ⟨p, hp⟩ := WithTop.ne_top_iff_exists.1 hP
    obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.1 hQ
    rw [← hp, ← hq, ← WithTop.coe_add, WithTop.coe_le_coe] at this
    simp only [← hp, ← hq, WithTop.untopD_coe]
    omega
  obtain ⟨v, above, below⟩ : ∃ v, (∀ l ∈ lower, l ≤ v) ∧ ∀ u ∈ upper, v ≤ u := by
    rcases lower.eq_empty_or_nonempty with empty | some
    · obtain ⟨v, hv⟩ := upper.exists_ge
      exact ⟨v, by simp [empty], hv⟩
    · exact ⟨lower.max' some, fun l => lower.le_max' l, ordered _ (lower.max'_mem some)⟩
  simp only [lower, upper, Finset.forall_mem_image, Finset.mem_filter] at above below
  refine ⟨v, fun a ha => ⟨?_, ?_⟩⟩
  · by_cases hP : P a = ⊤
    · simp [hP]
    · have := above ⟨ha, hP⟩
      obtain ⟨p, hp⟩ := WithTop.ne_top_iff_exists.1 hP
      rw [← hp, WithTop.untopD_coe] at this
      rw [← hp, WithTop.coe_le_coe]
      omega
  · by_cases hQ : Q a = ⊤
    · simp [hQ]
    · have := below ⟨ha, hQ⟩
      obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.1 hQ
      rw [← hq, WithTop.untopD_coe] at this
      rw [← hq, WithTop.coe_le_coe]
      omega

/-- Values within closed bounds for some variables extend to all of them. -/
theorem extend (diagonal : ∀ a, 0 ≤ B a a) (closed : ∀ k, B.ClosedAt k) (s : Finset (Fin (n + 1)))
    (h : ∀ a ∈ s, ∀ b ∈ s, ((x a - x b : ℤ) : WithTop ℤ) ≤ B a b) : ∃ y, (∀ a ∈ s, y a = x a) ∧ B.Hold y := by
  suffices ∀ t : Finset (Fin (n + 1)), ∃ y : Fin (n + 1) → ℤ, (∀ a ∈ s, y a = x a) ∧
      ∀ a ∈ s ∪ t, ∀ b ∈ s ∪ t, ((y a - y b : ℤ) : WithTop ℤ) ≤ B a b by
    obtain ⟨y, same, hy⟩ := this .univ
    exact ⟨y, same, fun a b => hy a (by simp) b (by simp)⟩
  intro t
  induction t using Finset.induction_on with
  | empty => exact ⟨x, fun _ _ => rfl, by simpa using h⟩
  | insert k t _ ih =>
    obtain ⟨y, same, hy⟩ := ih
    rw [Finset.union_insert]
    by_cases hk : k ∈ s ∪ t
    · exact ⟨y, same, by rwa [Finset.insert_eq_of_mem hk]⟩
    obtain ⟨v, hv⟩ := exists_between (s ∪ t) y (B · k) (B k) fun a ha b hb => (hy a ha b hb).trans (closed k a b)
    have other {a} (ha : a ∈ s ∪ t) : Function.update y k v a = y a :=
      Function.update_of_ne (by rintro rfl; exact hk ha) _ _
    refine ⟨Function.update y k v, fun a ha => (other (Finset.mem_union_left _ ha)).trans (same a ha), ?_⟩
    simp only [Finset.forall_mem_insert, Function.update_self, sub_self]
    refine ⟨⟨diagonal k, fun b hb => ?_⟩, fun a ha => ⟨?_, fun b hb => ?_⟩⟩
    · rw [other hb]; exact (hv b hb).2
    · rw [other ha]; exact (hv a ha).1
    · rw [other ha, other hb]; exact hy a ha b hb

/-- **Every difference the closure allows is taken by a solution.** -/
theorem takes (diagonal : ∀ a, 0 ≤ S.closure a a) (same : a = b → c = 0) (above : c ≤ S.closure a b)
    (below : ((-c : ℤ) : WithTop ℤ) ≤ S.closure b a) : ∃ x, S.Solves x ∧ x a - x b = c := by
  have start : ∀ i ∈ ({a, b} : Finset _), ∀ j ∈ ({a, b} : Finset _),
      ((Function.update (0 : Fin (n + 1) → ℤ) a c i - Function.update (0 : Fin (n + 1) → ℤ) a c j : ℤ) : WithTop ℤ) ≤
        S.closure i j := by
    by_cases eq : a = b
    · subst eq
      simp only [Finset.mem_insert, Finset.mem_singleton, or_self, forall_eq, sub_self]
      exact diagonal a
    · simp only [Finset.forall_mem_insert, Finset.mem_singleton, forall_eq, Function.update_self, sub_self,
        Function.update_of_ne (Ne.symm eq), Pi.zero_apply, sub_zero, zero_sub]
      exact ⟨⟨diagonal a, above⟩, below, diagonal b⟩
  obtain ⟨y, agrees, hy⟩ := extend diagonal (closure_closed diagonal) _ start
  refine ⟨fun i => y i - y 0, ⟨sub_self _, hold_closure.1 fun i j => ?_⟩, ?_⟩
  · simpa using hy i j
  · have ha := agrees a (by simp)
    have hb := agrees b (by simp)
    by_cases eq : a = b
    · simp [eq, same eq]
    · simp_all [Function.update_of_ne (Ne.symm eq)]

/-! ### Solutions and implied bounds -/

theorem solvable_computed : Statement.solvable_computed := fun _ S =>
  ⟨fun ⟨x, hx⟩ a => by simpa using hold_closure.2 hx.2 a a, fun diagonal =>
    have ⟨x, hx, _⟩ := takes (a := 0) (b := 0) (c := 0) diagonal (fun _ => rfl) (diagonal 0) (diagonal 0)
    ⟨x, hx⟩⟩

theorem solvable_iff : Statement.solvable_iff := by
  refine fun n S => ⟨fun ⟨x, hx⟩ ⟨a, c, neg, h⟩ => ?_, fun h => (solvable_computed n S).2 fun a => ?_⟩
  · have := h.sound hx
    omega
  · by_contra neg
    obtain ⟨c, hc⟩ := WithTop.ne_top_iff_exists.1 (not_le.1 neg).ne_top
    rw [← hc, ← WithTop.coe_zero, WithTop.coe_le_coe, not_le] at neg
    exact h ⟨a, c, neg, derives_closure hc.symm⟩

theorem closure_reached : Statement.closure_reached := by
  intro n S solvable a b
  have diagonal := (solvable_computed n S).1 solvable
  constructor
  · intro c hc
    refine takes diagonal ?_ hc.ge ?_
    · rintro rfl
      exact WithTop.coe_injective (hc.symm.trans (closure_self diagonal a))
    · have cycle := (diagonal a).trans (closure_closed diagonal b a a)
      rw [hc] at cycle
      cases h : S.closure b a with
      | top => exact le_top
      | coe d =>
        rw [h, ← WithTop.coe_add, ← WithTop.coe_zero, WithTop.coe_le_coe] at cycle
        rw [WithTop.coe_le_coe]
        omega
  · intro free c
    obtain ⟨x, hx, eq⟩ := takes (a := a) (b := b) (c := max (c + 1) (-(S.closure b a).untopD 0)) diagonal
      (by rintro rfl; simp [closure_self diagonal] at free) (free ▸ le_top) (by
        cases h : S.closure b a with
        | top => exact le_top
        | coe d => rw [WithTop.coe_le_coe, WithTop.untopD_coe]; omega)
    exact ⟨x, hx, by omega⟩

theorem implies_iff : Statement.implies_iff := by
  refine fun n S a b c => ⟨fun h solvable => ?_, fun h x hx => ?_⟩
  · obtain ⟨reached, free⟩ := closure_reached n S solvable a b
    cases eq : S.closure a b with
    | top =>
      obtain ⟨x, hx, lt⟩ := free eq c
      exact absurd (h x hx) (not_le.2 lt)
    | coe d =>
      obtain ⟨x, hx, rfl⟩ := reached d eq
      exact WithTop.coe_le_coe.2 (h x hx)
  · exact WithTop.coe_le_coe.1 ((hold_closure.2 hx.2 a b).trans (h ⟨x, hx⟩))

theorem derives_complete : Statement.derives_complete := by
  refine fun n S solvable a b c => ⟨fun h => ?_, fun ⟨d, le, h⟩ x hx => (h.sound hx).trans le⟩
  obtain ⟨d, eq, le⟩ := WithTop.le_coe_iff.1 ((implies_iff n S a b c).1 h solvable)
  exact ⟨d, le, derives_closure eq⟩

/-! ### The normal form -/

theorem closure_unique : Statement.closure_unique := by
  refine fun n S T hS hT => ⟨fun same => ?_, fun eq x => by rw [closure_bounds, closure_bounds, eq]⟩
  have le {S T : System n} (hS : S.Solvable) (hT : T.Solvable) (same : S.Same T) (a b) :
      S.closure a b ≤ T.closure a b := by
    cases eq : T.closure a b with
    | top => exact le_top
    | coe c => exact (implies_iff n S a b c).1 (fun x hx => (implies_iff n T a b c).2 (fun _ => eq.le) x ((same x).1 hx)) hS
  funext a b
  exact (le hS hT same a b).antisymm (le hT hS (fun x => (same x).symm) a b)

theorem solutions_unique : Statement.solutions_unique := by
  intro n S T
  have none_iff (S : System n) : S.normal = none ↔ ¬ S.Solvable := by simp [System.normal, solvable_computed n S]
  refine ⟨?_, none_iff S⟩
  by_cases hS : S.Solvable <;> by_cases hT : T.Solvable
  · rw [closure_unique n S T hS hT, System.normal, System.normal, ite_eq_left ((solvable_computed n S).1 hS),
      ite_eq_left ((solvable_computed n T).1 hT), Option.some_inj]
  · rw [(none_iff T).2 hT, none_iff]
    exact iff_of_false (fun same => hT (hS.imp fun x => (same x).1)) (not_not.2 hS)
  · rw [(none_iff S).2 hS, eq_comm, none_iff]
    exact iff_of_false (fun same => hS (hT.imp fun x => (same x).2)) (not_not.2 hT)
  · rw [(none_iff S).2 hS, (none_iff T).2 hT]
    exact iff_of_true (fun x => iff_of_false (fun h => hS ⟨x, h⟩) fun h => hT ⟨x, h⟩) rfl

instance System.decidableSolvable (S : System n) : Decidable S.Solvable := decidable_of_iff _ (solvable_computed n S).symm
instance System.decidableImplies (S : System n) (a b : Fin (n + 1)) (c : ℤ) : Decidable (S.Implies a b c) :=
  decidable_of_iff _ (implies_iff n S a b c).symm
instance System.decidableSame (S T : System n) : Decidable (S.Same T) := decidable_of_iff _ (solutions_unique n S T).1.symm

/-! ### Tests -/

theorem test_cases : Statement.test_cases := by
  intro n t value x
  have both (A B : List (System n)) : (∃ S ∈ A.flatMap fun S => B.map (S ++ ·), ∀ d ∈ S, d.Holds x) ↔
      (∃ S ∈ A, ∀ d ∈ S, d.Holds x) ∧ ∃ S ∈ B, ∀ d ∈ S, d.Holds x := by
    simp only [List.mem_flatMap, List.mem_map]
    constructor
    · rintro ⟨_, ⟨S, hS, T, hT, rfl⟩, h⟩
      rw [List.forall_mem_append] at h
      exact ⟨⟨S, hS, h.1⟩, T, hT, h.2⟩
    · rintro ⟨⟨S, hS, h⟩, T, hT, h'⟩
      exact ⟨_, ⟨S, hS, T, hT, rfl⟩, List.forall_mem_append.2 ⟨h, h'⟩⟩
  have either (A B : List (System n)) : (∃ S ∈ A ++ B, ∀ d ∈ S, d.Holds x) ↔
      (∃ S ∈ A, ∀ d ∈ S, d.Holds x) ∨ ∃ S ∈ B, ∀ d ∈ S, d.Holds x := by
    simp only [List.mem_append, or_and_right, exists_or]
  induction t generalizing value with
  | le d =>
    cases value
    · simp only [DifferenceTest.eval, DifferenceTest.cases, List.mem_singleton, exists_eq_left, forall_eq,
        Difference.Holds, Difference.negated, decide_eq_false_iff_not]
      omega
    · simp [DifferenceTest.eval, DifferenceTest.cases, Difference.Holds]
  | not t ih => exact Iff.trans (by simp [DifferenceTest.eval]) (ih !value)
  | and t u iht ihu =>
    cases value
    · exact Iff.trans (by simp only [DifferenceTest.eval, Bool.and_eq_false_iff])
        ((or_congr (iht false) (ihu false)).trans (either _ _).symm)
    · exact Iff.trans (by simp [DifferenceTest.eval]) ((and_congr (iht true) (ihu true)).trans (both _ _).symm)
  | or t u iht ihu =>
    cases value
    · exact Iff.trans (by simp [DifferenceTest.eval]) ((and_congr (iht false) (ihu false)).trans (both _ _).symm)
    · exact Iff.trans (by simp [DifferenceTest.eval]) ((or_congr (iht true) (ihu true)).trans (either _ _).symm)

theorem test_decided : Statement.test_decided := by
  intro n t value domain
  have other (x) : ¬ t.eval x = value ↔ t.eval x = !value := by cases t.eval x <;> cases value <;> simp
  constructor
  · rintro h S hS ⟨x, zero, hx⟩
    rw [List.forall_mem_append] at hx
    exact (other x).2 ((test_cases n t _ x).2 ⟨S, hS, hx.1⟩) (h x ⟨zero, hx.2⟩)
  · intro h x hx
    by_contra ne
    obtain ⟨S, hS, holds⟩ := (test_cases n t _ x).1 ((other x).1 ne)
    exact h S hS ⟨x, hx.1, List.forall_mem_append.2 ⟨holds, hx.2⟩⟩

instance DifferenceTest.decidableIs (t : DifferenceTest n) (value : Bool) (domain : System n) :
    Decidable (t.Is value domain) :=
  decidable_of_iff _ (test_decided n t value domain).symm

theorem test_mixed : Statement.test_mixed := by
  intro n t domain
  simp only [DifferenceTest.Is, System.Solvable, not_forall, Bool.not_eq_true, Bool.not_eq_false, exists_prop]
  refine ⟨and_comm, fun ⟨h, h'⟩ ⟨x, hx⟩ => ?_, fun h => ⟨fun x hx => (h ⟨x, hx⟩).elim, fun x hx => (h ⟨x, hx⟩).elim⟩⟩
  simpa [h x hx] using h' x hx

/-! ### Nests -/

/-- The points from `x` on keep the coordinates no loop sets, and lie in every range. -/
theorem mem_pointsFrom : ∀ {loops : List (DifferenceLoop n)} {x y : Fin (n + 1) → ℤ}, Nested loops →
    (y ∈ pointsFrom x loops ↔
      (∀ a, (∀ l ∈ loops, l.coordinate ≠ a) → y a = x a) ∧ ∀ d ∈ loops.flatMap DifferenceLoop.range, d.Holds y)
  | [], x, y, _ => by simp [pointsFrom, funext_iff]
  | l :: inner, x, y, ⟨_, apart, reads, nested⟩ => by
    have range : (∀ d ∈ l.range, d.Holds y) ↔
        y l.first.1 + l.first.2 ≤ y l.coordinate ∧ y l.coordinate < y l.stop.1 + l.stop.2 := by
      simp only [DifferenceLoop.range, List.forall_mem_cons, Difference.Holds, List.not_mem_nil, false_imp_iff,
        implies_true, and_true]
      omega
    -- No loop inside sets what this one reads, so its range is the same at `x` and at `y`.
    have around {a} (own : l.coordinate ≠ a) (ha : ∀ m ∈ inner, m.coordinate ≠ a) : ∀ m ∈ l :: inner, m.coordinate ≠ a :=
      List.forall_mem_cons.2 ⟨own, ha⟩
    have first := around (reads l List.mem_cons_self).1.symm fun m hm => (reads m (List.mem_cons_of_mem _ hm)).1.symm
    have stop := around (reads l List.mem_cons_self).2.symm fun m hm => (reads m (List.mem_cons_of_mem _ hm)).2.symm
    rw [List.flatMap_cons, List.forall_mem_append, range, pointsFrom, List.mem_flatMap]
    simp only [Int.mem_range_iff, mem_pointsFrom nested]
    constructor
    · rintro ⟨v, bounds, same, holds⟩
      have own : y l.coordinate = v := by rw [same _ apart, Function.update_self]
      have same (a) (ha : ∀ m ∈ l :: inner, m.coordinate ≠ a) : y a = x a := by
        rw [List.forall_mem_cons] at ha
        rw [same a ha.2, Function.update_of_ne ha.1.symm]
      exact ⟨same, by rwa [same _ first, same _ stop, own], holds⟩
    · rintro ⟨same, bounds, holds⟩
      rw [same _ first, same _ stop] at bounds
      refine ⟨_, bounds, fun a ha => ?_, holds⟩
      by_cases eq : a = l.coordinate
      · rw [eq, Function.update_self]
      · rw [Function.update_of_ne eq, same a (around (Ne.symm eq) ha)]

theorem Nested.ne_zero : ∀ {loops : List (DifferenceLoop n)}, Nested loops → ∀ l ∈ loops, l.coordinate ≠ 0
  | [], _ => by simp
  | _ :: _, ⟨own, _, _, nested⟩ => List.forall_mem_cons.2 ⟨own, nested.ne_zero⟩

theorem nest_points : Statement.nest_points := by
  intro n loops nested all x
  rw [mem_pointsFrom nested]
  refine and_congr_left fun _ => ⟨fun h => h 0 nested.ne_zero, fun zero a ha => ?_⟩
  by_cases eq : a = 0
  · rw [eq, zero, Pi.zero_apply]
  · obtain ⟨l, hl, set⟩ := all a eq
    exact absurd set (ha l hl)

theorem nest_unique : Statement.nest_unique := by
  intro n loops others nested nested' all all'
  simp only [nest_points n _ nested all, nest_points n _ nested' all']
  exact (solutions_unique n _ _).1

end NormalForm
