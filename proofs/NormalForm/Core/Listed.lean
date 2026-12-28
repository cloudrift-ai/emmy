import NormalForm.Core.HashNests
import NormalForm.Core.Steps

/-!
# The nest that the steps reach is the one read off the table

The reader of `Nested` lists every trip. The steps of `Steps` never do. They meet because some nests are read back **as they
stand** (`settled_read`), so they are the only ones for their table. Which steps were taken, and in what order, does not matter.
-/

namespace NormalForm.Core

open Finset

attribute [-instance] List.LE' List.instLinearOrder

variable {n : ℕ}

/-! ### A sum is read back as it is written -/

/-- The sum reads a loop only where that loop takes two trips in a row somewhere. A loop that takes one trip has one value, and
its value is written in its place. -/
def Sum.Plain : {n : ℕ} → Finset (Trip n) → Sum n → Prop
  | 0, _, _ => True
  | _ + 1, U, (e, a) => e.Plain (outer U) ∧ (a = 0 ∨ ∃ x j, (x, j) ∈ U ∧ (x, j + 1) ∈ U)

lemma step_back {α : Type} [DecidableEq α] {U : Finset (α × ℤ)} {f : α × ℤ → ℤ} {a : ℤ}
    (h : ∀ x j, (x, j) ∈ U → (x, j + 1) ∈ U → f (x, j + 1) - f (x, j) = a)
    (two : a = 0 ∨ ∃ x j, (x, j) ∈ U ∧ (x, j + 1) ∈ U) : step U f = a := by
  unfold step
  dsimp only
  split_ifs with some
  · exact (inf'_congr some rfl fun p hp => h _ _ (mem_filter.1 hp).1 (mem_filter.1 hp).2).trans (inf'_const some a)
  · exact (two.resolve_right fun ⟨x, j, h1, h2⟩ => some ⟨(x, j), mem_filter.2 ⟨h1, h2⟩⟩).symm

/-- **One writing for a sum.** What is read off the values of such a sum is the sum itself. -/
lemma readSum_back : ∀ {n : ℕ} {U : Finset (Trip n)} {f : Trip n → ℤ} {s : Sum n}, U.Nonempty → s.Plain U →
    (∀ x ∈ U, f x = s.at x) → readSum n U f = s
  | 0, _, _, _, ⟨x, hx⟩, _, h => h x hx
  | n + 1, U, f, (e, a), ⟨(y, i), hy⟩, ⟨plain, two⟩, h => by
    have slope : step U f = a := step_back (fun x j h1 h2 => by rw [h _ h1, h _ h2]; simp only [Sum.at]; ring) two
    have out : (outer U).Nonempty := ⟨y, mem_outer.2 ⟨i, mem_row.2 hy⟩⟩
    refine Prod.ext (readSum_back out plain fun x hx => ?_) slope
    simp only [slope, h _ (low_mem hx), Sum.at]
    ring

lemma solve_back {most : ℕ} {U : Finset (Trip n)} {f : Trip n → ℤ} {s : Sum n} (some : U.Nonempty) (plain : s.Plain U)
    (h : ∀ x ∈ U, f x = s.at x) : solve most U f = s := by
  rw [solve, readSum_back some plain h]
  exact ite_eq_right fun no => no.2 fun x hx => (h x hx).symm

/-- An end, a count or an index that is such a sum. -/
def Clamp.Plain (U : Finset (Trip n)) (c : Clamp n) : Prop := ∃ s : Sum n, c = s ∧ s.Plain U

/-- Each range is written with such sums, and is never empty where it is reached. -/
def Ends.Plain : {n : ℕ} → Ends n → Prop
  | 0, _ => True
  | _ + 1, (outer, s, t) => outer.Plain ∧ s.Plain outer.trips ∧ t.Plain outer.trips ∧ ∀ x ∈ outer.trips, s.at x < t.at x

/-- **One writing for a nest.** Its ranges are read off its trips as they stand. -/
lemma readEnds_back {most : ℕ} : ∀ {n : ℕ} {E : Ends n}, E.Plain → E.trips.Nonempty ∧ readEnds most n E.trips = E
  | 0, _, _ => ⟨⟨(), mem_singleton_self _⟩, rfl⟩
  | n + 1, (E, _, _), ⟨plain, ⟨s, rfl, hs⟩, ⟨t, rfl, ht⟩, full⟩ => by
    obtain ⟨some, same⟩ := readEnds_back (most := most) plain
    obtain ⟨_, out, ends⟩ := inside_rows E.trips s.at t.at
    replace out := out.trans (filter_true_of_mem full)
    obtain ⟨x, hx⟩ := some
    refine ⟨⟨(x, s.at x), mem_inside.2 ⟨hx, le_rfl, full x hx⟩⟩, ?_⟩
    change (readEnds most n (outer (inside E.trips s.at t.at)), solve most (outer (inside E.trips s.at t.at)) _,
      solve most (outer (inside E.trips s.at t.at)) _) = _
    rw [out] at ends ⊢
    exact Prod.ext same (Prod.ext (solve_back ⟨x, hx⟩ hs fun x hx => (ends x hx).1) (solve_back ⟨x, hx⟩ ht fun x hx => (ends x hx).2))

/-! ### An expression is read back as it is written -/

mutual

/-- Every index and every count is such a sum. -/
def Body.Plain : {n : ℕ} → Body n → Finset (Trip n) → Prop
  | _, .cell _ place, V => ∀ c ∈ place, c.Plain V
  | _, .apply _ groups, V => groups.Plain V

def Groups.Plain : {n : ℕ} → Groups n → Finset (Trip n) → Prop
  | _, .none, _ => True
  | _, .more l rest, V => l.Plain V ∧ rest.Plain V

def Loops.Plain : {n : ℕ} → Loops n → Finset (Trip n) → Prop
  | _, .one b, V => b.Plain V
  | _, .loop c l, V => c.Plain V ∧ l.Plain (inside V (fun _ => 0) c.at)

end

variable {α : Type} {most : ℕ} {xs : List (Trip n)}

lemma readAt_back {x₀ : Trip n} (h₀ : x₀ ∈ xs) {s : Sum n} (plain : s.Plain xs.toFinset) {f : Trip n → ℤ}
    (h : ∀ x ∈ xs, f x = s.at x) : readAt most (xs.map fun x => (x, f x)) = s := by
  have trips : points (xs.map fun x => (x, f x)) = xs.toFinset := by simp [points, Function.comp_def]
  rw [readAt, trips]
  refine solve_back ⟨x₀, List.mem_toFinset.2 h₀⟩ plain fun x hx => .trans ?_ (h x (List.mem_toFinset.1 hx))
  obtain ⟨y, e⟩ := Option.isSome_iff_exists.1 (List.find?_isSome (p := (· = x)).2 ⟨x, List.mem_toFinset.1 hx, by simp⟩)
  have : y = x := by simpa using List.find?_some e
  simp [List.find?_map, e, this]

/-- `read` gives back `b` itself, where `t` is one of its trees. -/
def Whole (t : Tree) (read : ∀ {m}, List (Trip m × Tree) → Body m) (b : Body n) : Prop :=
  ∀ xs : List (Trip n), b.Good [plain] xs.toFinset → b.Plain xs.toFinset → (∃ x ∈ xs, b.at x = t) →
    read (xs.map fun x => (x, b.at x)) = b

lemma readLoops_back {t : Tree} {read : ∀ {m}, List (Trip m × Tree) → Body m} : ∀ (m : ℕ) {n : ℕ}
    {l : Loops n} {key : Trip n → Tree → List ℤ} {xs : List (Trip n)}, l.Good [plain] xs.toFinset → l.Plain xs.toFinset →
    Told m key l xs.toFinset → l.All (Whole t read) → (∃ x ∈ xs, t ∈ l.at x) →
    readLoops most read m (xs.map fun x => (x, (l.at x).map fun s => (key x s, s))) = l
  | 0, n, l, key, xs, good, plain, told, back, ⟨x₀, h₀, ht⟩ => by
    obtain ⟨b, rfl⟩ | ⟨c, b, rfl⟩ := told
    · rw [readLoops, level_one (h := fun x => (key x (b.at x), b.at x)) (by simp [Loops.at])]
      simp only [List.map_map, Function.comp_def]
      exact congrArg Loops.one (back xs good plain ⟨x₀, h₀, by simpa [Loops.at, eq_comm] using ht⟩)
    · obtain ⟨pos, two, good⟩ := good
      obtain ⟨⟨_, ⟨⟩, hc⟩, plain⟩ := plain
      simp only [List.mem_toFinset] at pos two
      rw [readLoops, level_loop (c := c) (h := fun y => (key y.1 (b.at y), b.at y))
        (fun x _ => by simp only [Loops.at, List.map_flatMap, List.map_singleton]; exact List.flatMap_pure_eq_map _ _) two]
      obtain ⟨y₀, hy₀, ht⟩ := mem_loop h₀ ht
      simp only [List.map_map, Function.comp_def]
      rw [readAt_back h₀ hc fun x hx => Int.toNat_of_nonneg (pos x hx).le]
      exact congrArg (Loops.loop _ <| Loops.one ·) (back _ (below_set xs c ▸ good) (below_set xs c ▸ plain)
        ⟨y₀, hy₀, by simpa [Loops.at, eq_comm] using ht⟩)
  | m + 1, n, l, key, xs, good, plain, told, back, ⟨x₀, h₀, ht⟩ => by
    rw [readLoops, List.map_map]
    obtain ⟨same, told⟩ | ⟨c, l, rfl, apart, told⟩ := told
    · refine (level_one (g := fun x => runs ((l.at x).map fun s => (key x s, s))) (h := fun x => (l.at x).map fun s => ((key x s).tail, s))
        fun x hx => runs_one (loops_some good x (List.mem_toFinset.2 hx)) (same x (List.mem_toFinset.2 hx))).trans ?_
      exact readLoops_back m good plain told back ⟨x₀, h₀, ht⟩
    · obtain ⟨pos, two, inner⟩ := good
      obtain ⟨⟨_, ⟨⟩, hc⟩, plain⟩ := plain
      simp only [List.mem_toFinset] at pos two
      refine (level_loop (c := c) (g := fun x => runs (((Loops.loop c l).at x).map fun s => (key x s, s)))
        (h := fun y => (l.at y).map fun s => ((key y.1 s).tail, s)) (fun x hx => ?_) two).trans ?_
      · have hx := List.mem_toFinset.2 hx
        exact runs_many (fun a ha => loops_some inner (x.more a) (mem_more.2 ⟨hx, by omega, by omega⟩)) (apart x hx)
      · rw [readAt_back h₀ hc fun x hx => Int.toNat_of_nonneg (pos x hx).le]
        exact congrArg _ (readLoops_back m (below_set xs c ▸ inner) (below_set xs c ▸ plain) (below_set xs c ▸ told) back (mem_loop h₀ ht))

lemma firstRight_head {ι β : Type} {ways : List ι} {w : ι} {guess : ι → β} {right : β → Prop} [DecidablePred right] {none_ : β}
    (h : right (guess w)) : firstRight (w :: ways) guess right none_ = guess w := by simp [firstRight, h]

variable {more : List Way}

mutual

lemma body_back : ∀ {n : ℕ} (b : Body n) (t : Tree), Whole t (readBody (plain :: more) t) b
  | _, .cell b place, _, xs, _, sums, ⟨x₀, h₀, rfl⟩ => by
    simp only [Body.at, readBody, List.length_map, List.map_map, Function.comp_def, Tree.place]
    refine congrArg _ (List.ext_getElem (by simp) fun i hi _ => ?_)
    have hi : i < place.length := by simpa using hi
    obtain ⟨s, e, hs⟩ := sums place[i] (List.getElem_mem hi)
    simpa [e] using readAt_back h₀ hs (f := fun x => (place.map (·.at x)).getD i 0) (by simp [hi, e])
  | _, .apply head groups, _, xs, good, sums, ⟨x₀, h₀, rfl⟩ => by
    simp only [Body.at, readBody, List.map_map, Function.comp_def, Tree.groups]
    rw [groups_back groups xs good sums x₀ h₀]

lemma groups_back : ∀ {n : ℕ} (groups : Groups n) (xs : List (Trip n)), groups.Good [plain] xs.toFinset →
    groups.Plain xs.toFinset → ∀ x₀ ∈ xs, readGroups (plain :: more) (groups.at x₀) (xs.map fun x => (x, groups.at x)) = groups
  | _, .none, _, _, _, _, _ => by simp [Groups.at, readGroups]
  | _, .more l rest, xs, good, sums, x₀, h₀ => by
    obtain ⟨good, ⟨w, hw, reads⟩, others⟩ := good
    obtain rfl := List.mem_singleton.1 hw
    simp only [Groups.at, readGroups, List.map_map, Function.comp_def, List.headD_cons, List.tail_cons]
    rw [groups_back rest xs others sums.2 x₀ h₀]
    refine congrArg (Groups.more · _) ?_
    have some := loops_some good x₀ (List.mem_toFinset.2 h₀)
    obtain ⟨t, ts, first⟩ := List.exists_cons_of_ne_nil (l := sortBy Tree.code (l.at x₀))
      fun e => some (by simpa [e] using (Terms.sortBy_perm Tree.code (l.at x₀)).symm)
    have ht : t ∈ l.at x₀ := (Terms.sortBy_perm Tree.code (l.at x₀)).mem_iff.1 (first ▸ List.mem_cons_self)
    have family : (xs.map fun x => (x, sortBy Tree.code (l.at x))).map (fun p => (p.1, plain.keyed p.2)) =
        xs.map fun x => (x, (l.at x).map fun s => (plain.key (sortBy Tree.code (l.at x)) s, s)) := by
      rw [List.map_map]
      exact List.map_congr_left fun x hx => Prod.ext rfl (keyed_eq reads (List.mem_toFinset.2 hx))
    obtain ⟨_, m, len, told⟩ := reads
    have columns : (((xs.map fun x => (x, (l.at x).map fun s => (plain.key (sortBy Tree.code (l.at x)) s, s))).head?.bind
        (·.2.head?)).map (·.1.length)).getD 0 = m := by
      obtain ⟨y, ys, rfl⟩ := List.exists_cons_of_ne_nil (List.ne_nil_of_mem h₀)
      obtain ⟨s, ss, e⟩ := List.exists_cons_of_ne_nil (loops_some good y (by simp))
      simpa [e] using len y (by simp) s (by simp [e])
    have guess : _ = l := readLoops_back (most := 1) m good sums.1 told (loops_back l t) ⟨x₀, h₀, ht⟩
    rw [first, readGroup]
    refine (firstRight_head ?_).trans (by dsimp only; rw [family, columns]; exact guess)
    dsimp only
    rw [family, columns]
    exact (congrArg (fun l' : Loops _ => ∀ p ∈ xs.map fun x => (x, sortBy Tree.code (l.at x)), sortBy Tree.code (l'.at p.1) = p.2) guess).mpr (by simp)

lemma loops_back : ∀ {n : ℕ} (l : Loops n) (t : Tree), l.All (Whole t (readBody (plain :: more) t))
  | _, .one b, t => body_back b t
  | _, .loop _ l, t => loops_back l t

end

/-! ### The nests of a kernel -/

/-- **A settled nest.** Its store is at the loop variables themselves. Its ranges are never empty, every number in it is a
sum that reads no loop of one trip, and the loads tell the loops of each sum apart, one after the other, and rise along them.
Each of these is a question about numbers at every trip. -/
structure Stored.Settled (N : Stored) : Prop where
  cells : N.extra = 0
  ranges : N.nest.Plain
  told : N.body.Good [plain] N.nest.trips
  sums : N.body.Plain N.nest.trips

lemma list_length : ∀ {n : ℕ} (x : Trip n), x.list.length = n
  | 0, _ => rfl
  | _ + 1, (x, _) => (List.length_append ..).trans (by rw [list_length x]; rfl)

lemma of_list_back : ∀ {n : ℕ} (x : Trip n), Trip.of n x.list = x
  | 0, _ => rfl
  | n + 1, (x, j) => by
    have cut : ∀ {m : ℕ} (k l : List ℤ), m ≤ k.length → Trip.of m (k ++ l) = Trip.of m k := fun {m} => by
      induction m with
      | zero => exact fun _ _ _ => rfl
      | succ m ih => exact fun k l h => by simp [Trip.of, ih k l (by omega), List.getElem?_append_left (show m < k.length by omega)]
    refine Prod.ext ((cut _ _ (list_length x).ge).trans (of_list_back x)) ?_
    simp [Trip.of, Trip.list, Trip.more, List.getD, list_length x]

/-- **A settled nest is read back as it stands.** -/
theorem settled_back {N : Stored} (h : N.Settled) {p : List (Cell × Tree)} (perm : N.entries.Perm p) :
    readStored (plain :: more) p = N := by
  obtain ⟨b, _, n, E, B⟩ := N
  obtain ⟨rfl, ranges, told, sums⟩ := h
  dsimp only at ranges told sums
  have ⟨⟨x, hx⟩, same⟩ := readEnds_back (most := 1) ranges
  have entry e (he : e ∈ p) : ∃ x, e = (⟨b, x.list⟩, B.at x) := by
    obtain ⟨x, _, rfl⟩ := List.mem_map.1 (perm.mem_iff.2 he)
    exact ⟨x, rfl⟩
  obtain ⟨e₀, p', rfl⟩ := List.exists_cons_of_ne_nil
    (List.ne_nil_of_mem (perm.mem_iff.1 (List.mem_map_of_mem (((nest_list E).2 x).2 hx))))
  obtain ⟨x₀, rfl⟩ := entry e₀ (by simp)
  set p := ((⟨b, x₀.list⟩, B.at x₀) : Cell × Tree) :: p' with hp
  have place e (he : e ∈ p) : ⟨⟨b, (tripOf plain p n e).list⟩, B.at (tripOf plain p n e)⟩ = e := by
    obtain ⟨x, rfl⟩ := entry e he
    simp only [tripOf, plain, List.nil_append, of_list_back]
  have trips : (p.map (tripOf plain p n)).toFinset = E.trips := by
    ext x
    rw [List.mem_toFinset, ← (nest_list E).2, List.mem_map]
    constructor
    · rintro ⟨e, he, rfl⟩
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 (perm.mem_iff.2 he)
      simpa [tripOf, plain, Stored.entry, of_list_back] using hx
    · exact fun hx => ⟨_, perm.mem_iff.1 (List.mem_map_of_mem hx), by simp [tripOf, plain, Stored.entry, of_list_back]⟩
  have guess : nestOf (plain :: more) plain p 0 n = ⟨b, 0, n, E, B⟩ := by
    have family : p.map (fun e => (tripOf plain p n e, e.2)) = (p.map (tripOf plain p n)).map fun x => (x, B.at x) := by
      rw [List.map_map]
      exact List.map_congr_left fun e he => Prod.ext rfl (congrArg Prod.snd (place e he)).symm
    have body := body_back (more := more) B (B.at x₀) (p.map (tripOf plain p n)) (trips ▸ told) (trips ▸ sums)
      ⟨x₀, List.mem_map.2 ⟨_, List.mem_cons_self, by simp [tripOf, plain, of_list_back]⟩, rfl⟩
    simp only [nestOf, trips, family]
    simp only [hp, List.head?_cons, Option.map_some, Option.getD_some] at body ⊢
    exact congrArg₂ (Stored.mk b 0 n) same body
  have first : (fun w : Way => nestOf (plain :: more) w p (w (p.map (·.1.place)) x₀.list).length
      ((w (p.map (·.1.place)) x₀.list).length + x₀.list.length)) plain = ⟨b, 0, n, E, B⟩ := by
    change nestOf (plain :: more) plain p 0 (0 + x₀.list.length) = _
    rw [zero_add, list_length, guess]
  exact (firstRight_head (right := fun N : Stored => N.entries.Perm p) ((congrArg (·.entries.Perm p) first).mpr perm)).trans first

/-- **Any steps that end in settled nests end in the listed ones.** `kept` is what the steps keep. `one` is what fusion is for:
one nest for each computation of the table. -/
theorem settled_read {T : List (Cell × Tree)} {D : List Stored}
    (one : List.Forall₂ (fun N p => N.Settled ∧ N.entries.Perm p) D (parts T)) (kept : said D = T) :
    (nested (plain :: more)).read T = some D := by
  have same : (parts T).map (readStored (plain :: more)) = D := by
    rw [← List.forall₂_eq_eq_eq, List.forall₂_map_left_iff]
    exact one.flip.imp fun _ _ h => settled_back h.1 h.2
  exact (Reader.first_one (mean := said) (guess := fun T => (parts T).map (readStored (plain :: more))) (by rw [same, kept])).trans
    (congrArg some same)

end NormalForm.Core
