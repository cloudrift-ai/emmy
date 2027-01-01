import NormalForm.Core.FreeKernel
import NormalForm.Core.OtherTrip

/-!
# A value where its range and its tests hold

`O[i] = i == 1 ? X[i] : 0` reads `X[1]`, and over nine trips `7 < i` is `i == 8`. With every trip free a key holds the formulas as they are
written, so it has two texts for each. Two laws bring them together, and both are one statement: **a value may be written in any way that is
right where it is read** (`Alike`), that is inside the ranges of the loops around it and under the tests around it.

- `pinned`, `pinned_times`, `pinned_choice`: under a test that holds one trip at one number, that trip is that number, in all that the test picks between.
- `one_test`, `other_test`: a test is told by the trips that it holds on. `range_end` is the case that a key meets, and `spelled_once` has one spelling for each set of trips that a test against a number has.
- `alike_choose`, `alike_fold`, `alike_between`, `alike_recurrence` take such a value through the kernel, and `alike_key` to the key.
- `put_right`: the numbers of the loops stay right, if what is put in reads no name that shares its number with a loop. A number reads none.

Nothing here asks for a count of trips, and a named size is a name as any other, so each holds at every size.
-/
namespace NormalForm.Core.FreeTrips
open _root_.Function (update)
open NormalForm.Terms (Meaning)

section Alike
variable {I : Type} (F : Formulas I)

/-- **Two values are one wherever they are read.** `C` are the trips at which they are, and `P` the places of the recurrence around that are in its
range. What that recurrence holds elsewhere may differ. -/
def Alike (P : List ℤ → Prop) (C : Set Trips) (x y : Body I) : Prop :=
  ∀ s s' : State, (∀ q, P q → s q = s' q) → ∀ e ∈ C, x.run F s e = y.run F s' e

variable {F} {P : List ℤ → Prop} {C : Set Trips}
theorem Alike.value {x y : Body I} (h : Alike F P C x y) {e : Trips} (he : e ∈ C) : x.value F e = y.value F e := h 0 0 (fun _ _ => rfl) e he
theorem Alike.trans {x y z : Body I} (h : Alike F P C x y) (k : Alike F P C y z) : Alike F P C x z :=
  fun s s' same e he => (h s s' same e he).trans (k s' s' (fun _ _ => rfl) e he)

/-- A load may have any index that is the same number there, -/
theorem alike_load (b : ℕ) {p q : List I} (one : ∀ e ∈ C, p.map (F.at_ · e) = q.map (F.at_ · e)) : Alike F P C (.load b p) (.load b q) :=
  fun _ _ _ e he => congrArg (fun l => Hash.symbols.load ⟨b, l⟩) (one e he)
/-- and so may a step of the recurrence that is read, at a place in the range. -/
theorem alike_before {p q : List I} (one : ∀ e ∈ C, p.map (F.at_ · e) = q.map (F.at_ · e)) (inside : ∀ e ∈ C, P (p.map (F.at_ · e))) :
    Alike F P C (.before p) (.before q) :=
  fun _ s' same e he => (same _ (inside e he)).trans (congrArg s' (one e he))
/-- An operation has one value where its operands have. -/
theorem alike_two {x y v w : Body I} (h : Alike F P C x v) (k : Alike F P C y w) :
    Alike F P C (.add x y) (.add v w) ∧ Alike F P C (.mul x y) (.mul v w) ∧ Alike F P C (.max x y) (.max v w) ∧ Alike F P C (.div x y) (.div v w) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro s s' same e he <;> simp only [Body.run, h s s' same e he, k s s' same e he]
theorem alike_call (f : _root_.NormalForm.Function) {x y : Body I} (h : Alike F P C x y) : Alike F P C (.call f x) (.call f y) :=
  fun s s' same e he => congrArg (Hash.symbols.call f) (h s s' same e he)

/-- **Each arm is read where the test picks it,** and the test may be any that picks the same. -/
theorem alike_choose {t u : I} {x y v w : Body I} (one : ∀ e ∈ C, 0 < F.at_ t e ↔ 0 < F.at_ u e)
    (yes : Alike F P {e ∈ C | 0 < F.at_ t e} x v) (no : Alike F P {e ∈ C | ¬0 < F.at_ t e} y w) : Alike F P C (.choose t x y) (.choose u v w) := by
  intro s s' same e he
  simp only [Body.run, ← one e he]
  split
  exacts [yes s s' same e ⟨he, ‹_›⟩, no s s' same e ⟨he, ‹_›⟩]

/-- **The body of a loop is read at its trips.** -/
theorem alike_fold (op : _root_.NormalForm.Reduction) {n m : I} {a : ℕ} {x y : Body I} (count : ∀ e ∈ C, F.at_ n e = F.at_ m e)
    (one : Alike F P {f | ∃ e ∈ C, ∃ k, 0 ≤ k ∧ k < F.at_ n e ∧ f = update e a k} x y) :
    Alike F P C (.fold (.all op) n a x) (.fold (.all op) m a y) := by
  intro s s' same e he
  simp only [Body.run, Fold.value, ← count e he]
  refine congrArg (total op) (Multiset.map_congr rfl fun k hk => one s s' same _ ⟨e, he, k, by omega, ?_, rfl⟩)
  rw [Multiset.mem_range] at hk; omega
/-- **And so it is in the difference of two running sums,** the loop from `m` to `n` as a key has it. The body is run at every trip there, also at
those the loop never takes, and they fall out. -/
theorem alike_between {n m : I} {a : ℕ} {x y : Body I} (up : ∀ e ∈ C, F.at_ m e ≤ F.at_ n e)
    (one : Alike F P {f | ∃ e ∈ C, ∃ k, F.at_ m e ≤ k ∧ k < F.at_ n e ∧ f = update e a k} x y) {s s' : State} (same : ∀ q, P q → s q = s' q)
    {e : Trips} (he : e ∈ C) :
    (Body.fold .running n a x).run F s e - (Body.fold .running m a x).run F s e =
      (Body.fold .running n a y).run F s' e - (Body.fold .running m a y).run F s' e :=
  only_inside (up e he) fun k low high => one s s' same _ ⟨e, he, k, low, high, rfl⟩
/-- **A recurrence is read inside its range `Q`,** by the kernel and by its own step. Its seed and its step may be written in a way that is right
there alone. -/
theorem alike_recurrence {Q : List ℤ → Prop} {l : List ℕ} {x y v w : Body I} {p q : List I}
    (place : ∀ e ∈ C, p.map (F.at_ · e) = q.map (F.at_ · e)) (inside : ∀ e ∈ C, Q (p.map (F.at_ · e)))
    (seed : Alike F P {f | ∃ e ∈ C, ∃ r, Q r ∧ f = bound l r e} x v)
    (step : Alike F Q {f | ∃ e ∈ C, ∃ r, Q r ∧ 0 ≤ r.headD 0 ∧ f = bound l r e} y w) :
    Alike F P C (.recurrence l x y p) (.recurrence l v w q) := by
  intro s s' same e he
  simp only [Body.run, ← place e he]
  exact walk_inside (P := Q) (fun r hr => seed s s' same _ ⟨e, he, r, hr, rfl⟩)
    (fun u u' one r hr low => step u u' one (bound l r e) ⟨e, he, r, hr, low, rfl⟩) _ (inside e he)
end Alike

/-! ### A test that holds a trip at one number -/

section Pinned
variable {I : Type} {F : Formulas I} (P : Puts F)

/-- **Under a test that holds the trip `a` at `q`, `a` is `q`.** -/
theorem pinned {t q : I} {a : ℕ} {x y : Body I} (free : x.Open (F := F) a q) {e : Trips} (only : 0 < F.at_ t e → e a = F.at_ q e) (s : State) :
    (Body.choose t x y).run F s e = (Body.choose t (x.put P a q) y).run F s e := by
  simp only [Body.run]
  split
  · rw [put_value P a q x s e free, ← only ‹_›, Function.update_eq_self]
  · rfl

/-- A test as a value: 1 where it holds, else 0. -/
def Body.flag (one none t : I) : Body I := .choose t (.number one) (.number none)
/-- What the first value is more than the second. -/
def Body.less (x y : Body I) : Body I := .add x (.mul (.lit (-1)) y)
private theorem times_lit (q : ℚ) (m : Meaning) : Hash.symbols.times (q • 1) m = q • m :=
  (Hash.symbols.times_scale q Hash.symbols.one m).trans (congrArg (q • ·) (Hash.symbols.times_one m))
/-- **What is multiplied by such a test may be read at the number,** each factor of it, and the other tests among them. -/
theorem pinned_times {one none t q : I} {a : ℕ} {x : Body I} (is : ∀ e, F.at_ one e = 1 ∧ F.at_ none e = 0) (free : x.Open (F := F) a q)
    {e : Trips} (only : 0 < F.at_ t e → e a = F.at_ q e) (s : State) :
    (Body.mul (.flag one none t) x).run F s e = (Body.mul (.flag one none t) (x.put P a q)).run F s e := by
  simp only [Body.run, Body.flag, put_value P a q x s e free]
  split
  · rw [← only ‹_›, Function.update_eq_self]
  · rw [(is e).2, Int.cast_zero, times_lit, times_lit, zero_smul, zero_smul]
/-- **A choice as a key has it** is `y + flag * (x - y)`, **and the trip is the number in the whole difference:** in what the other arm gives too. To
put it in the first arm alone is right as well, and misses that `i == 1 ? X[1] : X[i]` is `X[i]`. -/
theorem pinned_choice {one none t q : I} {a : ℕ} {x y : Body I} (is : ∀ e, F.at_ one e = 1 ∧ F.at_ none e = 0)
    (free : (x.less y).Open (F := F) a q) {e : Trips} (only : 0 < F.at_ t e → e a = F.at_ q e) (s : State) :
    (Body.choose t x y).run F s e = (Body.add y (.mul (.flag one none t) ((x.less y).put P a q))).run F s e := by
  have sum : (Body.choose t x y).run F s e = (Body.add y (.mul (.flag one none t) (x.less y))).run F s e := by
    simp only [Body.run, Body.flag, Body.less]
    split <;> simp only [(is e).1, (is e).2, Int.cast_one, Int.cast_zero, times_lit] <;> module
  exact sum.trans (congrArg (y.run F s e + ·) (pinned_times P is free only s))

/-- What a body reads with `q` put in. -/
theorem put_reads {a : ℕ} {q : I} (one : ∀ p, F.reads (P.put a q p) ⊆ F.reads p ∪ F.reads q) (x : Body I) :
    (x.put P a q).reads F ⊆ x.reads F ∪ F.reads q := by
  have many {p : List I} {b : ℕ} (h : ∃ i ∈ p.map (P.put a q), b ∈ F.reads i) : (∃ i ∈ p, b ∈ F.reads i) ∨ b ∈ F.reads q := by
    obtain ⟨_, h, hb⟩ := h
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 h
    exact (one i hb).imp (fun h => ⟨i, hi, h⟩) id
  induction x with intro b hb
  | lit => exact hb.elim
  | number p => exact one p hb
  | load _ p | before p => exact many hb
  | add x y hx hy | mul x y hx hy | max x y hx hy | div x y hx hy =>
    rcases hb with h | h
    exacts [(hx h).imp .inl id, (hy h).imp .inr id]
  | call _ x hx => exact hx hb
  | choose t x y hx hy =>
    rcases hb with h | h | h
    exacts [(one t h).imp .inl id, (hx h).imp (.inr ∘ .inl) id, (hy h).imp (.inr ∘ .inr) id]
  | fold _ n c x hx =>
    rcases hb with h | ⟨h, ne⟩
    · exact (one n h).imp .inl id
    · split at h
      exacts [.inl (.inr ⟨h, ne⟩), (hx h).imp (fun h => .inr ⟨h, ne⟩) id]
  | recurrence l x y p hx hy =>
    rcases hb with h | ⟨h, ne⟩
    · exact (many h).imp .inl id
    · by_cases hl : a ∈ l
      · simp only [hl, ite_true] at h; exact .inl (.inr ⟨h, ne⟩)
      · simp only [hl, ite_false] at h
        rcases h with h | h
        exacts [(hx h).imp (fun h => .inr ⟨.inl h, ne⟩) id, (hy h).imp (fun h => .inr ⟨.inr h, ne⟩) id]

/-- **The numbers of the loops stay right,** if no loop shares its number with a name that `q` reads. A number reads no name, and a named size has a
number that no loop takes. So the finished key of an arm may be read at the pinned trip, with no loop numbered again. -/
theorem put_right {a : ℕ} {q : I} (one : ∀ p, F.reads (P.put a q p) ⊆ F.reads p ∪ F.reads q) {ν : ℕ → ℕ}
    (own : ∀ b ∈ F.reads q, ∀ c, b ≠ c → ν b ≠ ν c) (x : Body I) : x.Right F ν → (x.put P a q).Right F ν := by
  have all {b c : ℕ} {x : Body I} (ok : b ∈ x.reads F → b ≠ c → ν b ≠ ν c) (hb : b ∈ (x.put P a q).reads F) (ne : b ≠ c) : ν b ≠ ν c :=
    (put_reads P one x hb).elim (ok · ne) (own b · c ne)
  induction x with intro h
  | lit | number | load | before => trivial
  | add x y hx hy | mul x y hx hy | max x y hx hy | div x y hx hy | choose t x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | call _ x hx => exact hx h
  | fold _ n c x hx =>
    simp only [Body.put]
    split
    exacts [h, ⟨hx h.1, fun b => all (h.2 b)⟩]
  | recurrence l x y p hx hy =>
    by_cases hl : a ∈ l
    · simp only [Body.put, hl, ite_true]; exact h
    · simp only [Body.put, hl, ite_false]
      exact ⟨⟨hx h.1.1, hy h.1.2⟩, fun c hc b hb => hb.elim (all fun hb => h.2 c hc b (.inl hb)) (all fun hb => h.2 c hc b (.inr hb))⟩
end Pinned

/-! ### A test is the trips that it holds on -/

/-- **Two tests that hold on the same trips are one test there.** Nothing is asked of any other trip, so a key has to know the range. -/
theorem one_test {I : Type} {F : Formulas I} {C : Set Trips} {t u : I} (one : ∀ e ∈ C, 0 < F.at_ t e ↔ 0 < F.at_ u e) (x y : Body I) (s : State) :
    ∀ e ∈ C, (Body.choose t x y).run F s e = (Body.choose u x y).run F s e :=
  fun e he => by simp only [Body.run, one e he]

/-- And one that holds where the other does not is the other with the arms swapped. -/
theorem other_test {I : Type} {F : Formulas I} {C : Set Trips} {t u : I} (one : ∀ e ∈ C, 0 < F.at_ t e ↔ ¬0 < F.at_ u e) (x y : Body I) (s : State) :
    ∀ e ∈ C, (Body.choose t x y).run F s e = (Body.choose u y x).run F s e :=
  fun e he => by simp only [Body.run, one e he, ite_not]
/-- **A test that turns at the end of its range asks for one number.** `x` is any whole number of trips, coordinates and sizes: no more than 0, or no
less than -1. Where it is both, either will do. -/
theorem range_end (x : ℤ) : (x ≤ 0 → (x < 0 ↔ ¬x = 0)) ∧ (-1 ≤ x → (x < 0 ↔ x + 1 = 0)) := by omega

/-- A test of a trip against a number, or that it is never so. -/
inductive TripTest
  | never
  | less (c : ℤ)
  | is (c : ℤ)
  deriving DecidableEq
/-- Where it holds. -/
def TripTest.holds : TripTest → ℤ → Prop
  | .never, _ => False
  | .less c, i => i < c
  | .is c, i => i = c
/-- A test, or with `true` its opposite: the choice with its arms swapped. -/
abbrev Side := Bool × TripTest
def Side.holds (t : Side) (i : ℤ) : Prop := if t.1 then ¬t.2.holds i else t.2.holds i
/-- **The one spelling** over the trips from `a` up to `b`: a test that holds on the first trip alone, or on all but the last, is the test for
that trip. -/
def TripTest.spell (a b : ℤ) : TripTest → Side
  | .never => (false, .never)
  | .less c => if c ≤ a then (false, .never) else if b ≤ c then (true, .never) else if c = a + 1 then (false, .is a)
      else if c = b - 1 then (true, .is c) else (false, .less c)
  | .is c => if a ≤ c ∧ c < b then (false, .is c) else (false, .never)
def Side.spell (a b : ℤ) (t : Side) : Side := (t.1 ^^ (t.2.spell a b).1, (t.2.spell a b).2)

/-- It holds on the same trips, whatever the range is. An empty one too, and one whose ends are named sizes. -/
theorem spell_holds (a b : ℤ) (t : Side) {i : ℤ} (low : a ≤ i) (high : i < b) : (t.spell a b).holds i ↔ t.holds i := by
  have one (t : TripTest) : (t.spell a b).holds i ↔ t.holds i := by
    cases t with
    | never => rfl
    | less c => simp only [TripTest.spell]; split_ifs <;> simp [Side.holds, TripTest.holds] <;> omega
    | is c => simp only [TripTest.spell]; split_ifs <;> simp [Side.holds, TripTest.holds]; omega
  have := one t.2
  obtain ⟨o, t⟩ := t
  unfold Side.spell
  generalize t.spell a b = v at this ⊢
  obtain ⟨o', v⟩ := v
  cases o <;> cases o' <;> simp_all [Side.holds, ← this]
/-- A test as `spell` leaves it. -/
private def Spelled (a b : ℤ) : TripTest → Prop
  | .never => True
  | .less c => a + 1 < c ∧ c + 1 < b
  | .is c => a ≤ c ∧ c < b
private theorem spelled (a b : ℤ) (t : TripTest) : Spelled a b (t.spell a b).2 := by
  cases t with
  | never => trivial
  | less c | is c => simp only [TripTest.spell]; split_ifs <;> simp only [Spelled] <;> omega
/-- Two of them that hold on the same trips are one, and none is the opposite of another. -/
private theorem spelled_apart {a b : ℤ} (three : a + 3 ≤ b) {t u : TripTest} (ht : Spelled a b t) (hu : Spelled a b u) :
    ((∀ i, a ≤ i → i < b → (t.holds i ↔ u.holds i)) → t = u) ∧ ¬∀ i, a ≤ i → i < b → (t.holds i ↔ ¬u.holds i) := by
  cases t with
  | never => cases u with
    | never => exact ⟨fun _ => rfl, fun h => by simpa [TripTest.holds] using h a le_rfl (by omega)⟩
    | less d | is d =>
      simp only [Spelled, TripTest.holds, false_iff, not_not] at *
      exact ⟨fun h => by have := h a; have := h d; omega, fun h => by have := h a; have := h (a + 1); have := h (b - 1); omega⟩
  | less c | is c =>
    cases u with
    | never =>
      simp only [Spelled, TripTest.holds, iff_false, not_false_eq_true, iff_true] at *
      exact ⟨fun h => by have := h a; have := h c; omega, fun h => by have := h a; have := h (a + 1); have := h (b - 1); omega⟩
    | less d | is d =>
      simp only [Spelled, TripTest.holds, TripTest.less.injEq, TripTest.is.injEq, reduceCtorEq] at *
      exact ⟨fun h => by have := h a; have := h (a + 1); have := h c; have := h d; omega,
        fun h => by have := h a; have := h (a + 1); have := h (a + 2); have := h (b - 1); have := h c; have := h d; omega⟩
/-- **One spelling, one set of trips, and the other way,** from three trips on. Over two trips `i == 0` and `i != 1` are one test with two spellings. -/
theorem spelled_once {a b : ℤ} (three : a + 3 ≤ b) (t u : Side) : t.spell a b = u.spell a b ↔ ∀ i, a ≤ i → i < b → (t.holds i ↔ u.holds i) := by
  refine ⟨fun h i low high => by rw [← spell_holds a b t low high, h, spell_holds a b u low high], fun h => ?_⟩
  have h i low high := (spell_holds a b t low high).trans ((h i low high).trans (spell_holds a b u low high).symm)
  have ht : Spelled a b (t.spell a b).2 := spelled a b t.2
  have hu : Spelled a b (u.spell a b).2 := spelled a b u.2
  generalize t.spell a b = v at h ht ⊢
  generalize u.spell a b = w at h hu ⊢
  obtain ⟨o, v⟩ := v
  obtain ⟨o', w⟩ := w
  have ⟨one, two⟩ := spelled_apart three ht hu
  cases o <;> cases o' <;> simp only [Side.holds, ite_true, ite_false, Bool.false_eq_true, not_iff_not] at h
  · exact congrArg _ (one h)
  · exact (two h).elim
  · exact (two fun i low high => by have := h i low high; tauto).elim
  · exact congrArg _ (one h)
example : TripTest.spell 0 2 (.is 0) = (false, .is 0) ∧ Side.spell 0 2 (true, .is 1) = (true, .is 1) := by decide

/-! ### The key -/

section Kernel
variable {I S : Type} [Countable I] (F : Formulas I)

/-- Where a stored value is read: at the cells of its box, at the sizes that are allowed. -/
def box (size : Trips → S → ℕ) (sizes : Set Trips) (n : List S) : Set Trips :=
  {f | ∃ e ∈ sizes, ∃ p : List ℤ, List.Forall₂ (fun (i : ℤ) (n : S) => 0 ≤ i ∧ i < size e n) p n ∧ f = fun a => p.getD a (e a)}
/-- `L` is `K` with each stored value written another way, right in its box. -/
def Written (size : Trips → S → ℕ) (sizes : Set Trips) (K L : List (Stored I S)) : Prop :=
  List.Forall₂ (fun s t => s.buffer = t.buffer ∧ s.sizes = t.sizes ∧ Alike F (fun _ => False) (box size sizes s.sizes) s.value t.value) K L
omit [Countable I] in
/-- Then it stores what `K` stores. -/
theorem written_cells {size : Trips → S → ℕ} {sizes : Set Trips} {K L : List (Stored I S)} (h : Written F size sizes K L) {e : Trips} (he : e ∈ sizes) :
    cells F (size e) e K = cells F (size e) e L := by
  induction h with
  | nil => rfl
  | @cons s t K L one _ ih =>
    obtain ⟨b, n, v⟩ := one
    have split (s : Stored I S) (K : List (Stored I S)) : cells F (size e) e (s :: K) = cells F (size e) e [s] ∪ cells F (size e) e K := by
      ext c; simp [cells, or_and_right, exists_or]
    rw [split, split t, ih]
    congr 1; ext c
    simp only [cells, List.mem_singleton, exists_eq_left, Set.mem_ofPred_eq, ← n, ← b]
    exact exists_congr fun p => and_congr_right fun hp => by rw [v.value ⟨e, he, p, hp, rfl⟩]
/-- **One key behind the laws, one kernel.** Each kernel is written its own way, with trips pinned and tests spelled by the ranges, and the key is
taken of what is written. Then the second kernel is the first with its buffers renamed, at every size that is allowed. -/
theorem alike_key {size : Trips → S → ℕ} {sizes : Set Trips} {K K' L L' : List (Stored I S)} (hK : Written F size sizes K K')
    (hL : Written F size sizes L L') {ν μ : ℕ → ℕ} {g h : Equiv.Perm ℕ} (rK : Ruled F ν K') (rL : Ruled F μ L')
    (one : kernelKey F g ν K' = kernelKey F h μ L') {e : Trips} (he : e ∈ sizes) :
    onto (g.trans h.symm) '' cells F (size e) e K = cells F (size e) e L := by
  rw [written_cells F hK he, written_cells F hL he]
  exact free_kernel F rK rL one (size e) e
end Kernel

end NormalForm.Core.FreeTrips
