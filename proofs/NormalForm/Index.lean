import Mathlib.Data.List.Lex
import Mathlib.NumberTheory.ArithmeticFunction.Moebius
import NormalForm.Statements

/-!
# Step 2. An integer has one spelling

The proofs of step 2 of `Statements`. From trip `v` to trip `v + 1` of one loop, the others the same, the part `x / d`
goes up by one exactly where `d` divides `v + 1`. So the step an integer takes there is the sum of its multiples over the
divisors of `v + 1`, and Möbius inversion gives the multiples from the steps (`Affine.solve`).
-/

namespace NormalForm

open Statement (cut Full)
open scoped ArithmeticFunction.Moebius

-- the trip of a loop stays spelled as in the definitions
attribute [-simp] List.getD_eq_getElem?_getD

/-! ### The points -/

theorem cut_self {x : List ℕ} {i : ℕ} (h : i < x.length) (v : ℕ) : (cut x i v).getD i 0 = v := by
  simp [cut, List.getD_eq_getElem?_getD, h.le]

theorem cut_other {x : List ℕ} {i j : ℕ} (hi : i < x.length) (h : j ≠ i) (v w : ℕ) :
    (cut x i v).getD j 0 = (cut x i w).getD j 0 := by
  simp only [cut, List.getD_eq_getElem?_getD, List.getElem?_append]
  split
  · rfl
  · rename_i hj
    simp only [List.length_take] at hj ⊢
    obtain ⟨m, hm⟩ : ∃ m, j - min i x.length = m + 1 := ⟨j - min i x.length - 1, by omega⟩
    simp [hm]

theorem full_line : Statement.full_line := fun trips pos => by
  refine ⟨one_pos, by simp [line]; omega, ?_, by simp [line], ?_⟩
  · exact List.nodup_range.map fun _ _ h => by simpa using h
  · simp only [line, List.mem_map, List.mem_range]
    rintro _ ⟨t, ht, rfl⟩ i hi v hv
    obtain rfl : i = 0 := by omega
    exact ⟨v, by simp [List.getD_eq_getElem?_getD] at hv; omega, by simp [cut]⟩

theorem mem_within {points : List (List ℕ)} {count : List ℕ → ℕ} {y : List ℕ} :
    y ∈ within points count ↔ ∃ x ∈ points, ∃ k < count x, x ++ [k] = y := by
  simp [within]

theorem full_within : Statement.full_within := fun n points count full pos => by
  refine ⟨by omega, ?_, ?_, ?_, ?_⟩
  · obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ full.some
    exact List.ne_nil_of_mem (mem_within.2 ⟨x, hx, 0, pos x hx, rfl⟩)
  · refine List.nodup_flatMap.2 ⟨fun x _ => List.nodup_range.map fun _ _ h => by simpa using h, ?_⟩
    refine full.nodup.imp fun ne y hy hy' => ne ?_
    simp only [List.mem_map] at hy hy'
    obtain ⟨_, _, rfl⟩ := hy
    obtain ⟨_, _, h⟩ := hy'
    exact (List.append_inj' h rfl).1.symm
  · intro y hy
    obtain ⟨x, hx, k, _, rfl⟩ := mem_within.1 hy
    simp [full.length x hx]
  · intro y hy i hi v hv
    obtain ⟨x, hx, k, hk, rfl⟩ := mem_within.1 hy
    have len := full.length x hx
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · -- a loop around this one: the point ends in its first trip
      have hv : v ≤ x.getD i 0 := by simpa [List.getD_eq_getElem?_getD, List.getElem?_append_left (len ▸ hi)] using hv
      refine mem_within.2 ⟨_, full.cut x hx i hi v hv, 0, pos _ (full.cut x hx i hi v hv), ?_⟩
      have : x.length + 1 - i - 1 = x.length - i - 1 + 1 := by omega
      simp [cut, List.take_append_of_le_length (len ▸ hi.le), this, List.replicate_succ']
    · -- this loop
      have hv : v ≤ k := by simpa [List.getD_eq_getElem?_getD, ← len] using hv
      exact mem_within.2 ⟨x, hx, v, by omega, by simp [cut, ← len]⟩

theorem getD_pos {n : ℕ} {points : List (List ℕ)} (full : Full n points) {x : List ℕ} (hx : x ∈ points) {i v : ℕ}
    (pos : 0 < v) (h : v ≤ x.getD i 0) : i < n := by
  by_contra ge
  have := full.length x hx
  simp [List.getD_eq_getElem?_getD, show x.length ≤ i by omega] at h
  omega

theorem getD_zeros (n i : ℕ) : (List.replicate n 0).getD i 0 = 0 := by
  by_cases h : i < n <;> simp [List.getD_eq_getElem?_getD, h]

/-- The first point of all. -/
theorem zero_mem {n : ℕ} {points : List (List ℕ)} (full : Full n points) : List.replicate n 0 ∈ points := by
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ full.some
  have := full.cut x hx 0 full.pos 0 (Nat.zero_le _)
  have n1 : n = n - 1 + 1 := by have := full.pos; omega
  rw [n1, List.replicate_succ]
  simpa [cut, full.length x hx] using this

/-! ### The multiples of a sum of parts -/

/-- The multiple of `x / d`, where `x` is the trip of loop `i`. -/
def Affine.multiple (a : Affine) (i d : ℕ) : ℤ :=
  (a.parts.map fun p => if p.trip = i ∧ p.divisor = d then p.multiple else 0).sum

/-- The parts that read loop `i`, at its trip `v`. -/
def Affine.reads (a : Affine) (i v : ℕ) : ℤ :=
  (a.parts.map fun p => if p.trip = i then p.multiple * ((v / p.divisor : ℕ) : ℤ) else 0).sum

/-- From one trip to the next, a sum goes up by its multiples over the divisors of that trip. -/
theorem reads_succ {a : Affine} (pos : ∀ p ∈ a.parts, 0 < p.divisor) (i v : ℕ) :
    a.reads i (v + 1) = a.reads i v + ∑ d ∈ (v + 1).divisors, a.multiple i d := by
  obtain ⟨c, parts⟩ := a
  simp only [Affine.reads, Affine.multiple] at pos ⊢
  induction parts with
  | nil => simp
  | cons p parts ih =>
    rw [List.forall_mem_cons] at pos
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih pos.2]
    have one : (∑ d ∈ (v + 1).divisors, if p.trip = i ∧ p.divisor = d then p.multiple else 0) =
        if p.trip = i ∧ p.divisor ∣ v + 1 then p.multiple else 0 := by
      by_cases h : p.trip = i <;> simp [h, Finset.sum_ite_eq, Nat.mem_divisors]
    rw [one, Nat.succ_div]
    by_cases h : p.trip = i <;> by_cases h' : p.divisor ∣ v + 1 <;> simp [h, h'] <;> ring

theorem reads_zero (a : Affine) (i : ℕ) : a.reads i 0 = 0 := by
  simp [Affine.reads]

/-- A sum of parts is a constant and one function of each trip. -/
theorem at_eq {a : Affine} {n : ℕ} (trips : ∀ p ∈ a.parts, p.trip < n) (x : List ℕ) :
    a.at_ x = a.constant + ∑ i ∈ Finset.range n, a.reads i (x.getD i 0) := by
  obtain ⟨c, parts⟩ := a
  simp only [Affine.at_, Affine.reads, add_right_inj] at trips ⊢
  induction parts with
  | nil => simp
  | cons p parts ih =>
    rw [List.forall_mem_cons] at trips
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ← ih trips.2]
    simp [Finset.sum_ite_eq, trips.1]

/-- Between two points that differ in one trip, only the function of that trip changes. -/
theorem sum_cut (g : ℕ → ℕ → ℤ) {n i : ℕ} (hi : i < n) {x : List ℕ} (len : x.length = n) (v w : ℕ) :
    (∑ j ∈ Finset.range n, g j ((cut x i w).getD j 0)) - ∑ j ∈ Finset.range n, g j ((cut x i v).getD j 0) =
      g i w - g i v := by
  rw [← Finset.sum_sub_distrib, Finset.sum_eq_single i]
  · rw [cut_self (by omega), cut_self (by omega)]
  · intro j _ ne
    rw [cut_other (by omega) ne w v, sub_self]
  · intro h; exact absurd (Finset.mem_range.2 hi) h

/-! ### Solving for the multiples -/

/-- The step the integer `f` takes to trip `v` of loop `i`, at the first point that has that trip. -/
def step (points : List (List ℕ)) (f : List ℕ → ℤ) (i v : ℕ) : ℤ :=
  match points.find? fun x => v ≤ x.getD i 0 with
  | some x => f (cut x i v) - f (cut x i (v - 1))
  | none => 0

/-- The multiple of `x / d` those steps ask for. -/
def solveMultiple (points : List (List ℕ)) (f : List ℕ → ℤ) (i d : ℕ) : ℤ :=
  ∑ e ∈ d.divisorsAntidiagonal, μ e.1 * step points f i e.2

/-- The largest trip of loop `i`. -/
def last (points : List (List ℕ)) (i : ℕ) : ℕ := (points.map (·.getD i 0)).foldr max 0

/-- The short spelling of `f`, where it has one. -/
def Affine.solve (points : List (List ℕ)) (f : List ℕ → ℤ) : Affine where
  constant := f (List.replicate (points.headD []).length 0)
  parts := (List.range (points.headD []).length).flatMap fun i =>
    ((List.range (last points i)).map fun d => ⟨i, d + 1, solveMultiple points f i (d + 1)⟩).filter (·.multiple ≠ 0)

theorem le_last {points : List (List ℕ)} {i v : ℕ} (pos : 0 < v) :
    v ≤ last points i ↔ ∃ x ∈ points, v ≤ x.getD i 0 := by
  induction points with
  | nil => simp [last]; omega
  | cons x points ih => simpa [last] using or_congr_right ih

theorem head_length {n : ℕ} {points : List (List ℕ)} (full : Full n points) : (points.headD []).length = n := by
  obtain ⟨x, rest, rfl⟩ := List.exists_cons_of_ne_nil full.some
  exact full.length x List.mem_cons_self

/-- What the parts of a solution are. -/
theorem mem_solve {n : ℕ} {points : List (List ℕ)} (full : Full n points) {f : List ℕ → ℤ} {p : Part} :
    p ∈ (Affine.solve points f).parts ↔ p.multiple ≠ 0 ∧ 0 < p.divisor ∧ (∃ x ∈ points, p.divisor ≤ x.getD p.trip 0) ∧
      p.multiple = solveMultiple points f p.trip p.divisor := by
  simp only [Affine.solve, head_length full, List.mem_flatMap, List.mem_range, List.mem_filter, List.mem_map,
    decide_eq_true_eq]
  constructor
  · rintro ⟨i, hi, ⟨d, hd, rfl⟩, ne⟩
    exact ⟨ne, by simp, (le_last (by simp)).1 hd, rfl⟩
  · rintro ⟨ne, pos, ⟨x, hx, le⟩, eq⟩
    refine ⟨p.trip, getD_pos full hx pos le, ⟨p.divisor - 1, ?_, ?_⟩, ne⟩
    · have := (le_last pos).2 ⟨x, hx, le⟩; omega
    · obtain ⟨i, d, m⟩ := p
      simp only at pos eq ⊢
      rw [Nat.sub_add_cancel pos, eq]

theorem solve_fits {n : ℕ} {points : List (List ℕ)} (full : Full n points) (f : List ℕ → ℤ) :
    (Affine.solve points f).Fits points := by
  refine ⟨?_, fun p hp => by have := (mem_solve full).1 hp; exact ⟨this.1, this.2.1, this.2.2.1⟩⟩
  refine List.pairwise_flatMap.2 ⟨fun i _ => .filter _ (List.pairwise_map.2 ?_), ?_⟩
  · exact List.pairwise_lt_range.imp fun h => .inr ⟨rfl, by simpa using h⟩
  · refine List.pairwise_lt_range.imp fun lt p hp q hq => .inl ?_
    simp only [List.mem_filter, List.mem_map] at hp hq
    obtain ⟨⟨_, _, rfl⟩, _⟩ := hp
    obtain ⟨⟨_, _, rfl⟩, _⟩ := hq
    exact lt

/-- A part is the only one with its trip and its divisor. -/
theorem multiple_eq {points : List (List ℕ)} {a : Affine} (fits : a.Fits points) {p : Part} (hp : p ∈ a.parts) :
    a.multiple p.trip p.divisor = p.multiple := by
  obtain ⟨c, parts⟩ := a
  have sorted := fits.1
  simp only [Affine.multiple] at sorted hp ⊢
  clear fits
  induction parts with
  | nil => simp at hp
  | cons q parts ih =>
    rw [List.pairwise_cons] at sorted
    rcases List.mem_cons.1 hp with rfl | hp
    · have none : (parts.map fun r => if r.trip = p.trip ∧ r.divisor = p.divisor then r.multiple else 0) =
          parts.map fun _ => 0 := List.map_congr_left fun r hr => by
        have := sorted.1 r hr
        rw [ite_eq_right (by omega)]
      simp [none]
    · have := sorted.1 p hp
      rw [List.map_cons, List.sum_cons, ite_eq_right (by omega), ih hp sorted.2, zero_add]

/-- Where a multiple is not zero, there is a part. -/
theorem exists_part {a : Affine} {i d : ℕ} (h : a.multiple i d ≠ 0) : ∃ p ∈ a.parts, p.trip = i ∧ p.divisor = d := by
  by_contra none
  push Not at none
  refine h ?_
  rw [Affine.multiple, List.map_congr_left (g := fun _ => 0) fun p hp => ite_eq_right fun h => none p hp h.1 h.2]
  simp

theorem Affine.Fits.trip_lt {n : ℕ} {points : List (List ℕ)} (full : Full n points) {a : Affine} (fits : a.Fits points) :
    ∀ p ∈ a.parts, p.trip < n := fun p hp => by
  obtain ⟨_, pos, x, hx, le⟩ := fits.2 p hp
  exact getD_pos full hx pos le

/-- The step a sum of parts takes to a trip is that of its function of the trip, at every point. -/
theorem step_eq {n : ℕ} {points : List (List ℕ)} (full : Full n points) {f : List ℕ → ℤ} {c : ℤ} {g : ℕ → ℕ → ℤ}
    (eq : ∀ x ∈ points, f x = c + ∑ i ∈ Finset.range n, g i (x.getD i 0)) {i v : ℕ}
    (h : ∃ x ∈ points, v + 1 ≤ x.getD i 0) : step points f i (v + 1) = g i (v + 1) - g i v := by
  obtain ⟨x, found⟩ : ∃ x, points.find? (fun x => v + 1 ≤ x.getD i 0) = some x := by
    rw [← Option.isSome_iff_exists, List.find?_isSome]
    simpa using h
  have hx := List.mem_of_find?_eq_some found
  have le : v + 1 ≤ x.getD i 0 := by simpa using List.find?_some found
  have hi := getD_pos full hx (Nat.succ_pos v) le
  rw [step, found]
  simp only [Nat.add_sub_cancel]
  rw [eq _ (full.cut x hx i hi _ le), eq _ (full.cut x hx i hi v (by omega)), add_sub_add_left_eq_sub,
    sum_cut g hi (full.length x hx)]

/-- The multiples of a sum over the divisors of each trip are its steps exactly where they are those solved for. -/
theorem multiples_iff {points : List (List ℕ)} {f : List ℕ → ℤ} {i : ℕ} (m : ℕ → ℤ) :
    (∀ v, (∃ x ∈ points, v + 1 ≤ x.getD i 0) → ∑ d ∈ (v + 1).divisors, m d = step points f i (v + 1)) ↔
      ∀ d, 0 < d → (∃ x ∈ points, d ≤ x.getD i 0) → solveMultiple points f i d = m d := by
  have := ArithmeticFunction.sum_eq_iff_sum_mul_moebius_eq_on (R := ℤ) (f := m) (g := step points f i)
    {v | 0 < v ∧ ∃ x ∈ points, v ≤ x.getD i 0} fun d v dvd ⟨pos, x, hx, le⟩ =>
      ⟨Nat.pos_of_dvd_of_pos dvd pos, x, hx, (Nat.le_of_dvd pos dvd).trans le⟩
  constructor
  · intro h d pos some
    refine this.1 (fun v pos ⟨_, some⟩ => ?_) d pos ⟨pos, some⟩
    obtain ⟨v, rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
    exact h v some
  · intro h v some
    exact this.2 (fun d pos ⟨_, some⟩ => h d pos some) (v + 1) v.succ_pos ⟨v.succ_pos, some⟩

/-- **A short spelling is the solution.** So there is one at most, and solving finds it. -/
theorem solve_eq {n : ℕ} {points : List (List ℕ)} (full : Full n points) {f : List ℕ → ℤ} {a : Affine}
    (fits : a.Fits points) (eq : ∀ x ∈ points, a.at_ x = f x) : Affine.solve points f = a := by
  have trips := fits.trip_lt full
  have pos : ∀ p ∈ a.parts, 0 < p.divisor := fun p hp => (fits.2 p hp).2.1
  have eq' : ∀ x ∈ points, f x = a.constant + ∑ i ∈ Finset.range n, a.reads i (x.getD i 0) := fun x hx => by
    rw [← eq x hx, at_eq trips]
  have solved : ∀ i d, 0 < d → (∃ x ∈ points, d ≤ x.getD i 0) → solveMultiple points f i d = a.multiple i d := fun i =>
    (multiples_iff (a.multiple i)).1 fun v some => by rw [step_eq full eq' some, reads_succ pos]; ring
  have parts : (Affine.solve points f).parts = a.parts := by
    have nodup : ∀ {b : Affine}, b.Fits points → b.parts.Nodup := fun h => h.1.imp fun lt e => by subst e; omega
    refine List.Perm.eq_of_pairwise (fun p q _ _ h h' => by omega) (solve_fits full f).1 fits.1
      ((List.perm_ext_iff_of_nodup (nodup (solve_fits full f)) (nodup fits)).2 fun p => ?_)
    rw [mem_solve full]
    constructor
    · rintro ⟨ne, pos, some, e⟩
      rw [solved _ _ pos some] at e
      obtain ⟨q, hq, trip, divisor⟩ := exists_part (e ▸ ne)
      rw [← trip, ← divisor, multiple_eq fits hq] at e
      obtain ⟨_, _, _⟩ := p
      obtain ⟨_, _, _⟩ := q
      simp_all
    · intro hp
      obtain ⟨ne, pos, some⟩ := fits.2 p hp
      exact ⟨ne, pos, some, by rw [solved _ _ pos some, multiple_eq fits hp]⟩
  have constant : (Affine.solve points f).constant = a.constant := by
    simp only [Affine.solve, head_length full]
    rw [← eq _ (zero_mem full), at_eq trips]
    simp [reads_zero, getD_zeros]
  exact Affine.mk.injEq .. ▸ (⟨constant, parts⟩ : _ ∧ _)

theorem affine_unique : Statement.affine_unique := fun _ _ _ _ full ha hb h =>
  (solve_eq full ha h).symm.trans (solve_eq full hb fun _ _ => rfl)

/-- So whether an integer has a short spelling can be run. -/
theorem short_iff {n : ℕ} {points : List (List ℕ)} (full : Full n points) {f : List ℕ → ℤ} :
    (∃ a : Affine, a.Fits points ∧ ∀ x ∈ points, a.at_ x = f x) ↔ ∀ x ∈ points, (Affine.solve points f).at_ x = f x :=
  ⟨fun ⟨_, fits, eq⟩ => solve_eq full fits eq ▸ eq, fun eq => ⟨_, solve_fits full f, eq⟩⟩

theorem affine_exists : Statement.affine_exists := fun n points g full => by
  let f (x : List ℕ) : ℤ := ∑ i ∈ Finset.range n, g i (x.getD i 0)
  have fits := solve_fits full f
  have pos : ∀ p ∈ (Affine.solve points f).parts, 0 < p.divisor := fun p hp => (fits.2 p hp).2.1
  have solved : ∀ i d, 0 < d → (∃ x ∈ points, d ≤ x.getD i 0) →
      solveMultiple points f i d = (Affine.solve points f).multiple i d := fun i d pos some => by
    by_cases zero : solveMultiple points f i d = 0
    · by_contra ne
      obtain ⟨p, hp, rfl, rfl⟩ := exists_part (zero ▸ ne : (0 : ℤ) ≠ _).symm
      exact ((mem_solve full).1 hp).1 (((mem_solve full).1 hp).2.2.2.trans zero)
    · exact (multiple_eq fits ((mem_solve full (p := ⟨i, d, _⟩)).2 ⟨zero, pos, some, rfl⟩)).symm
  -- the parts that read a loop are its function, up to what that is at the first trip
  have reads : ∀ i v, (v = 0 ∨ ∃ x ∈ points, v ≤ x.getD i 0) → (Affine.solve points f).reads i v = g i v - g i 0 :=
    fun i v h => by
      induction v with
      | zero => simp [reads_zero]
      | succ v ih =>
        obtain ⟨x, hx, le⟩ := h.resolve_left v.succ_ne_zero
        rw [reads_succ pos, ih (.inr ⟨x, hx, by omega⟩),
          (multiples_iff _).2 (solved i) v ⟨x, hx, le⟩, step_eq full (c := 0) (g := g) (by simp [f]) ⟨x, hx, le⟩]
        ring
  refine ⟨_, fits, fun x hx => ?_⟩
  rw [at_eq (fits.trip_lt full), Finset.sum_congr rfl fun i _ => reads i _ (.inr ⟨x, hx, le_rfl⟩), Finset.sum_sub_distrib]
  simp [Affine.solve, f, getD_zeros]

/-- Every function of one trip is a sum of parts. -/
theorem line_exists {trips : ℕ} (pos : 0 < trips) (f : ℕ → ℤ) :
    ∃ a : Affine, a.Fits (line trips) ∧ ∀ t < trips, a.at_ [t] = f t := by
  obtain ⟨a, fits, eq⟩ := affine_exists 1 (line trips) (fun _ => f) (full_line trips pos)
  exact ⟨a, fits, fun t ht => by simpa [List.getD_eq_getElem?_getD] using eq [t] (List.mem_map_of_mem (List.mem_range.2 ht))⟩

theorem integer_unique : Statement.integer_unique := fun n points f full => by
  have pos := List.length_pos_iff.2 full.some
  have at_position : ∀ {a b : Affine}, (∀ x ∈ points, a.at_ [points.idxOf x] = b.at_ [points.idxOf x]) →
      ∀ x ∈ line points.length, a.at_ x = b.at_ x := fun h x hx => by
    simp only [line, List.mem_map, List.mem_range] at hx
    obtain ⟨t, ht, rfl⟩ := hx
    simpa [full.nodup.idxOf_getElem t ht] using h points[t] (List.getElem_mem ht)
  by_cases short : ∃ b : Affine, b.Fits points ∧ ∀ x ∈ points, b.at_ x = f x
  · obtain ⟨b, fits, eq⟩ := short
    refine ⟨.short b, ⟨fits, eq⟩, ?_⟩
    rintro (a | a) ⟨ha, h⟩
    · rw [affine_unique n points a b full ha fits fun x hx => (h x hx).trans (eq x hx).symm]
    · exact absurd ⟨b, fits, fun x hx => (eq x hx).trans (h x hx).symm⟩ ha.2
  · obtain ⟨b, fits, eq⟩ := line_exists pos fun t => f (points.getD t [])
    have eq : ∀ x ∈ points, b.at_ [points.idxOf x] = f x := fun x hx => by
      have lt := List.idxOf_lt_length_iff.2 hx
      simp [eq _ lt, List.getD_eq_getElem?_getD, lt]
    refine ⟨.long b, ⟨⟨fits, fun ⟨a, ha, h⟩ => short ⟨a, ha, fun x hx => (h x hx).trans (eq x hx)⟩⟩, eq⟩, ?_⟩
    rintro (a | a) ⟨ha, h⟩
    · exact absurd ⟨a, ha, h⟩ short
    · rw [affine_unique 1 _ a b (full_line _ pos) ha.1 fits
        (at_position fun x hx => (h x hx).trans (eq x hx).symm)]

/-! ### Every spelling is an index of the opset -/

theorem index_in_opset : Statement.index_in_opset := by
  rintro points ⟨c, parts⟩ trips at_ x fits hx
  have pos : ∀ p ∈ parts, 0 < p.divisor := fun p hp => (fits.2 p hp).2.1
  clear fits
  induction parts using List.reverseRecOn with
  | nil => simp [Affine.index, Affine.at_, Index.eval]
  | append_singleton parts p ih =>
    have ih := ih fun q hq => pos q (by simp [hq])
    have := pos p (by simp)
    simp only [Affine.index, Affine.at_] at ih ⊢
    simp [Index.eval, ih, hx, add_assoc, this.ne']

theorem position_in_opset : Statement.position_in_opset := fun n points count full => by
  obtain ⟨ahead, fits, eq⟩ := line_exists (List.length_pos_iff.2 full.some)
    fun t => ((within (points.take t) count).length : ℤ)
  refine ⟨ahead, fits, fun x hx k hk => ?_⟩
  have lt := List.idxOf_lt_length_iff.2 hx
  rw [eq _ lt]
  have split : points = points.take (points.idxOf x) ++ x :: points.drop (points.idxOf x + 1) := by
    conv_lhs => rw [← List.take_append_drop (points.idxOf x) points, List.drop_eq_getElem_cons lt, List.getElem_idxOf]
  generalize points.take (points.idxOf x) = before at split ⊢
  generalize points.drop (points.idxOf x + 1) = after at split
  have nodup := full.nodup
  rw [split] at nodup ⊢
  have notin : x ++ [k] ∉ within before count := fun h => by
    obtain ⟨y, hy, l, _, e⟩ := mem_within.1 h
    obtain rfl := (List.append_inj' e rfl).1
    exact (List.nodup_append.1 nodup).2.2 y hy y List.mem_cons_self rfl
  have row : ((List.range (count x)).map fun k => x ++ [k]).idxOf (x ++ [k]) = k := by
    have := (List.nodup_range.map (f := fun k => x ++ [k]) fun _ _ h => by simpa using h).idxOf_getElem k (by simpa using hk)
    simpa using this
  rw [show within (before ++ x :: after) count = within before count ++
      ((List.range (count x)).map (fun k => x ++ [k]) ++ within after count) by simp [within],
    List.idxOf_append_of_notMem notin, List.idxOf_append_of_mem (by simpa using hk), row]
  push_cast; ring

end NormalForm
