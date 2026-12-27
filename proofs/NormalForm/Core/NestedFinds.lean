import NormalForm.Core.Nested
import NormalForm.Terms

/-!
# When a table is read as nests

A reader that checks its guess is right by itself. Here is when it finds something. The condition is on the table: *some*
nests say it in which the loads tell the loops apart, one after the other. The kernel that was written need not be those
nests, since the reader never sees it.
-/

namespace NormalForm.Core

-- the order of codes is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

variable {n : ℕ} {α : Type}

/-! ### The class -/

/-- **The loads tell the loops apart.** `key` gives the coordinates of an operand. Each of them, in turn, is the same for
all operands at a trip, or has one value for each trip of the next loop. What no coordinate reads is one loop at most. -/
def Told : ℕ → {n : ℕ} → (Trip n → Tree → List ℤ) → Loops n → Finset (Trip n) → Prop
  | 0, n, _, l, _ => (∃ b, l = .one b) ∨ ∃ (c : Sum n) (b : _), l = .loop c (.one b)
  | m + 1, n, key, l, V =>
    ((∀ x ∈ V, ∀ s ∈ l.at x, ∀ t ∈ l.at x, (key x s).headD 0 = (key x t).headD 0) ∧
        Told m (fun x s => (key x s).tail) l V) ∨
      ∃ (c : Sum n) (l' : _), l = .loop c l' ∧
        (∀ x ∈ V, ∀ a < (c.at x).toNat, ∀ b < (c.at x).toNat, ∀ s ∈ l'.at (x.more a), ∀ t ∈ l'.at (x.more b),
          (key x s).headD 0 = (key x t).headD 0 ↔ a = b) ∧
        Told m (fun y : Trip (n + 1) => fun s => (key y.1 s).tail) l' (inside V (fun _ => 0) c.at)

/-- The coordinates that a way gives the operands at a trip tell the loops apart, and rise along them. -/
def Loops.ReadBy (l : Loops n) (w : Way) (V : Finset (Trip n)) : Prop :=
  let key x := w.key (sortBy Tree.code (l.at x))
  (∀ x ∈ V, (l.at x).Pairwise (key x · ≤ key x ·) ∧ ∀ s ∈ l.at x, ∀ t ∈ l.at x, key x s = key x t → s = t) ∧
    ∃ m, (∀ x ∈ V, ∀ s ∈ l.at x, (key x s).length = m) ∧ Told m key l V

mutual

/-- At the trips `V` every reduction takes a trip, no loop takes one alone at all of them, and a way reads its loops. -/
def Body.Good (ways : List Way) : {n : ℕ} → Body n → Finset (Trip n) → Prop
  | n, .cell _ place, _ => ∀ c ∈ place, ∃ s : Sum n, c = s
  | _, .apply _ groups, V => groups.Good ways V

def Groups.Good (ways : List Way) : {n : ℕ} → Groups n → Finset (Trip n) → Prop
  | _, .none, _ => True
  | _, .more l rest, V => l.Good ways V ∧ (∃ w ∈ ways, l.ReadBy w V) ∧ rest.Good ways V

def Loops.Good (ways : List Way) : {n : ℕ} → Loops n → Finset (Trip n) → Prop
  | _, .one b, V => b.Good ways V
  | _, .loop c l, V => (∀ x ∈ V, 0 < c.at x) ∧ (∃ x ∈ V, 1 < c.at x) ∧ l.Good ways (inside V (fun _ => 0) c.at)

end

/-- The cells of one computation are a nest in their own coordinates, or in those of a way, and one expression that is
read gives their terms. -/
def ReadsAs (ways : List Way) (p : List (Cell × Tree)) : Prop :=
  ∃ w ∈ ways, ∃ extra n, (∀ e ∈ p, (w (p.map (·.1.place)) e.1.place).length = extra ∧ extra + e.1.place.length = n) ∧
    Level n (p.map (tripOf w p n)).toFinset ∧
      ∃ B : Body n, B.Good ways (p.map (tripOf w p n)).toFinset ∧ ∀ e ∈ p, B.at (tripOf w p n e) = e.2

/-! ### One sum, one loop -/

lemma mem_more {V : Finset (Trip n)} {s t : Trip n → ℤ} {x : Trip n} {j : ℤ} :
    Membership.mem (γ := Finset (Trip (n + 1))) (inside V s t) (x.more j) ↔ x ∈ V ∧ s x ≤ j ∧ j < t x := mem_inside

/-- A sum on trips that are a nest is read as a sum with the same values there. -/
lemma readAt_finds {most : ℕ} {xs : List (Trip n)} (h : Level n xs.toFinset) (g : Sum n) {f : Trip n → ℤ}
    (e : ∀ x ∈ xs, f x = g.at x) :
    ∀ x ∈ xs, (readAt most (xs.map fun x => (x, f x))).at x = f x := fun x hx => by
  have at_ : ∀ x ∈ xs, (((xs.map fun x => (x, f x)).find? (·.1 = x)).map Prod.snd).getD 0 = f x := fun x hx => by
    obtain ⟨y, e⟩ := Option.isSome_iff_exists.1 (List.find?_isSome (p := (· = x)).2 ⟨x, hx, by simp⟩)
    have : y = x := by simpa using List.find?_some e
    simp [List.find?_map, e, this]
  have trips : points (xs.map fun x => (x, f x)) = xs.toFinset := by simp [points, Function.comp_def]
  rw [readAt, trips, solve_finds most h g (fun x hx => ?_) x (List.mem_toFinset.2 hx), at_ x hx]
  exact (at_ x (List.mem_toFinset.1 hx)).trans (e x (List.mem_toFinset.1 hx))

/-- The trips of one loop more. -/
def below (xs : List (Trip n)) (c : Sum n) : List (Trip (n + 1)) :=
  xs.flatMap fun x => (List.range (c.at x).toNat).map fun a : ℕ => x.more a

lemma below_set (xs : List (Trip n)) (c : Sum n) : (below xs c).toFinset = inside xs.toFinset (fun _ => 0) c.at := by
  ext ⟨x, j⟩
  change x.more j ∈ _ ↔ x.more j ∈ _
  simp only [mem_more, List.mem_toFinset, below, List.mem_flatMap, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨_, hx, a, ha, e⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj e
    exact ⟨hx, by omega, by omega⟩
  · exact fun ⟨hx, h0, h1⟩ => ⟨x, hx, j.toNat, by omega, by rw [Int.toNat_of_nonneg h0]⟩

/-- A loop from 0 inside a nest is a nest when its count is a whole-number sum. -/
lemma level_inside {V : Finset (Trip n)} {t : Trip n → ℤ} (pos : ∀ x ∈ V, 0 < t x) :
    Level (n + 1) (inside V (fun _ => 0) t) ↔ Level n V ∧ ∃ e : Sum n, ∀ x ∈ V, t x = e.at x := by
  have ⟨rows, out, ends⟩ := inside_rows V (fun _ => 0) t
  have out : outer (inside V (fun _ => 0) t) = V := out.trans (Finset.filter_eq_self.2 pos)
  rw [out] at ends
  obtain ⟨zero, hz⟩ := Sum.add_mul (readSum n V t) (readSum n V t) (-1)
  exact ⟨fun ⟨h, _, _, e, _, he⟩ => ⟨out ▸ h, e, fun x hx => (ends x hx).2.symm.trans (he (out.symm ▸ hx))⟩,
    fun ⟨h, e, he⟩ => ⟨out.symm ▸ h, rows, zero, e, fun x hx => (ends x (out ▸ hx)).1.trans (by rw [hz]; ring),
      fun x hx => (ends x (out ▸ hx)).2.trans (he x (out ▸ hx))⟩⟩

variable {most : ℕ} {xs : List (Trip n)} {next : ∀ {m}, List (Trip m × α) → Loops m}

lemma level_one {g : Trip n → List α} {h : Trip n → α} (one : ∀ x ∈ xs, g x = [h x]) :
    level most (xs.map fun x => (x, g x)) next = next (xs.map fun x => (x, h x)) := by
  rw [level, ite_eq_left (by simpa using fun x hx => by simp [one x hx]), List.flatMap_map]
  exact congrArg next ((List.flatMap_congr fun x hx => by simp [one x hx]).trans (List.flatMap_pure_eq_map (fun x => (x, h x)) xs))

lemma level_loop {c : Sum n} {g : Trip n → List α} {h : Trip (n + 1) → α}
    (all : ∀ x ∈ xs, g x = (List.range (c.at x).toNat).map fun a : ℕ => h (x.more a)) (two : ∃ x ∈ xs, 1 < c.at x) :
    level most (xs.map fun x => (x, g x)) next =
      .loop (readAt most (xs.map fun x => (x, ((c.at x).toNat : ℤ)))) (next ((below xs c).map fun y => (y, h y))) := by
  obtain ⟨x, hx, lt⟩ := two
  have len x (hx : x ∈ xs) : (g x).length = (c.at x).toNat := by simp [all x hx]
  rw [level, ite_eq_right fun one => by
    have := one _ (List.mem_map_of_mem hx)
    dsimp only at this
    rw [len x hx] at this
    omega]
  congr 2
  · rw [List.map_map]
    exact List.map_congr_left fun x hx => by simp [len x hx]
  · rw [opened, below, List.flatMap_map, List.map_flatMap]
    exact List.flatMap_congr fun x hx => List.ext_getElem (by simp [len x hx]) fun i _ _ => by simp [all x hx]

/-- A loop whose range and whose operands are read right is right. -/
lemma loop_at {c : Sum n} {l l' : Loops (n + 1)} (h : Level n xs.toFinset) (pos : ∀ x ∈ xs, 0 < c.at x)
    (same : ∀ y ∈ below xs c, l'.at y = l.at y) {x : Trip n} (hx : x ∈ xs) :
    (Loops.loop (readAt most (xs.map fun x => (x, ((c.at x).toNat : ℤ)))) l').at x = (Loops.loop c l).at x := by
  have count := readAt_finds (most := most) h c (f := fun x => ((c.at x).toNat : ℤ)) (fun x hx => Int.toNat_of_nonneg (pos x hx).le) x hx
  simp only [Loops.at, count, Int.toNat_natCast]
  exact List.flatMap_congr fun a ha => same _ (List.mem_flatMap.2 ⟨x, hx, List.mem_map_of_mem ha⟩)

/-! ### The loops of a reduction -/

lemma runs_many {N : ℕ} {l : ℕ → List Tree} {k : Tree → List ℤ} (some : ∀ a < N, l a ≠ [])
    (told : ∀ a < N, ∀ b < N, ∀ s ∈ l a, ∀ t ∈ l b, (k s).headD 0 = (k t).headD 0 ↔ a = b) :
    runs (((List.range N).flatMap l).map fun s => (k s, s)) = (List.range N).map fun a => (l a).map fun s => ((k s).tail, s) := by
  have : ((List.range N).flatMap l).map (fun s => (k s, s)) = ((List.range N).map fun a => (l a).map fun s => (k s, s)).flatten := by
    rw [List.map_flatMap, List.flatMap_def]
  rw [runs, this, List.splitBy_flatten]
  · simp
  · simpa using fun a ha => some a ha
  · simp only [List.mem_map, List.mem_range]
    rintro _ ⟨a, ha, rfl⟩
    exact (List.pairwise_map.2 (List.pairwise_of_forall_mem_list fun s hs t ht => by
      simpa using (told a ha a ha s hs t ht).2 rfl)).isChain
  · rw [List.isChain_map]
    refine List.isChain_iff_getElem.2 fun i hi => ?_
    simp only [List.length_range] at hi
    simp only [List.getElem_range]
    refine ⟨by simpa using some i (by omega), by simpa using some (i + 1) hi, ?_⟩
    simp only [List.getLast_map, List.head_map, decide_eq_false_iff_not]
    exact fun e => by have := (told i (by omega) (i + 1) hi _ (List.getLast_mem _) _ (List.head_mem _)).1 e; omega

lemma runs_one {l : List Tree} (some : l ≠ []) {k : Tree → List ℤ} (same : ∀ s ∈ l, ∀ t ∈ l, (k s).headD 0 = (k t).headD 0) :
    runs (l.map fun s => (k s, s)) = [l.map fun s => ((k s).tail, s)] := by
  simpa using runs_many (N := 1) (l := fun _ => l) (fun _ _ => some) fun a ha b hb s hs t ht =>
    ⟨fun _ => by omega, fun _ => same s hs t ht⟩

lemma firstRight_finds {ι β : Type} {ways : List ι} {guess : ι → β} {right : β → Prop} [DecidablePred right] {none_ : β}
    {w : ι} (hw : w ∈ ways) (h : right (guess w)) : right (firstRight ways guess right none_) := by
  rw [firstRight]
  cases e : ways.findSome? _ with
  | none => simpa [h] using List.findSome?_eq_none_iff.1 e w hw
  | some g =>
    obtain ⟨_, _, e⟩ := List.exists_of_findSome?_eq_some e
    obtain ⟨right, e⟩ := Option.ite_none_right_eq_some.1 e
    exact Option.some_inj.1 e ▸ right

/-- What `P` says of the operand inside all loops. -/
def Loops.All (P : ∀ {n}, Body n → Prop) : {n : ℕ} → Loops n → Prop
  | _, .one b => P b
  | _, .loop _ l => l.All P

/-- `read` gives back the family of `b`, where `t` is one of its trees. -/
def Back (ways : List Way) (t : Tree) (read : ∀ {m}, List (Trip m × Tree) → Body m) (b : Body n) : Prop :=
  ∀ xs : List (Trip n), Level n xs.toFinset → b.Good ways xs.toFinset → (∃ x ∈ xs, b.at x = t) →
    ∀ x ∈ xs, (read (xs.map fun x => (x, b.at x))).at x = b.at x

variable {ways : List Way}

lemma loops_some : ∀ {n : ℕ} {l : Loops n} {V : Finset (Trip n)}, l.Good ways V → ∀ x ∈ V, l.at x ≠ []
  | _, .one _, _, _, _, _ => by simp [Loops.at]
  | _, .loop c l, V, good, x, hx => fun e => by
    obtain ⟨pos, _, good⟩ := good
    have := pos x hx
    exact loops_some good (x.more (0 : ℕ)) (mem_more.2 ⟨hx, le_rfl, by simpa using this⟩)
      (List.flatMap_eq_nil_iff.1 e 0 (List.mem_range.2 (by omega)))

lemma mem_loop {c : Sum n} {l : Loops (n + 1)} {x : Trip n} (hx : x ∈ xs) {t : Tree} (ht : t ∈ (Loops.loop c l).at x) :
    ∃ y ∈ below xs c, t ∈ l.at y := by
  obtain ⟨a, ha, ht⟩ := List.mem_flatMap.1 ht
  exact ⟨_, List.mem_flatMap.2 ⟨x, hx, List.mem_map_of_mem ha⟩, ht⟩

/-- **Loops that the loads tell apart are read.** -/
lemma readLoops_finds {t : Tree} {read : ∀ {m}, List (Trip m × Tree) → Body m} : ∀ (m : ℕ) {n : ℕ} {l : Loops n}
    {key : Trip n → Tree → List ℤ} {xs : List (Trip n)}, Level n xs.toFinset → l.Good ways xs.toFinset →
    Told m key l xs.toFinset → l.All (Back ways t read) → (∃ x ∈ xs, t ∈ l.at x) →
    ∀ x ∈ xs, (readLoops most read m (xs.map fun x => (x, (l.at x).map fun s => (key x s, s)))).at x = l.at x
  | 0, n, l, key, xs, h, good, told, back, ⟨x₀, h₀, ht⟩, x, hx => by
    obtain ⟨b, rfl⟩ | ⟨c, b, rfl⟩ := told
    · rw [readLoops, level_one (h := fun x => (key x (b.at x), b.at x)) (by simp [Loops.at])]
      simp only [List.map_map, Function.comp_def, Loops.at]
      rw [back xs h good ⟨x₀, h₀, by simpa [Loops.at, eq_comm] using ht⟩ x hx]
    · obtain ⟨pos, two, good⟩ := good
      simp only [List.mem_toFinset] at pos two
      rw [readLoops, level_loop (c := c) (h := fun y => (key y.1 (b.at y), b.at y))
        (fun x _ => by simp only [Loops.at, List.map_flatMap, List.map_singleton]; exact List.flatMap_pure_eq_map _ _) two]
      refine loop_at h pos (fun y hy => ?_) hx
      obtain ⟨y₀, hy₀, ht⟩ := mem_loop h₀ ht
      simp only [List.map_map, Function.comp_def, Loops.at]
      rw [back _ (below_set xs c ▸ (level_inside (t := c.at) (by simpa using pos)).2 ⟨h, c, fun _ _ => rfl⟩) (below_set xs c ▸ good)
        ⟨y₀, hy₀, by simpa [Loops.at, eq_comm] using ht⟩ y hy]
  | m + 1, n, l, key, xs, h, good, told, back, ⟨x₀, h₀, ht⟩, x, hx => by
    rw [readLoops, List.map_map]
    obtain ⟨same, told⟩ | ⟨c, l, rfl, apart, told⟩ := told
    · refine Eq.trans (congrArg (fun L => Loops.at L x) (level_one
        (g := fun x => runs ((l.at x).map fun s => (key x s, s))) (h := fun x => (l.at x).map fun s => ((key x s).tail, s))
        fun x hx => runs_one (loops_some good x (List.mem_toFinset.2 hx)) (same x (List.mem_toFinset.2 hx)))) ?_
      exact readLoops_finds m h good told back ⟨x₀, h₀, ht⟩ x hx
    · obtain ⟨pos, two, inner⟩ := good
      simp only [List.mem_toFinset] at pos two
      refine Eq.trans (congrArg (fun L => Loops.at L x) (level_loop (c := c)
        (g := fun x => runs (((Loops.loop c l).at x).map fun s => (key x s, s)))
        (h := fun y => (l.at y).map fun s => ((key y.1 s).tail, s)) (fun x hx => ?_) two)) ?_
      · have hx := List.mem_toFinset.2 hx
        exact runs_many (fun a ha => loops_some inner (x.more a) (mem_more.2 ⟨hx, by omega, by omega⟩))
          (apart x hx)
      · exact loop_at h pos (readLoops_finds m
          (below_set xs c ▸ (level_inside (t := c.at) (by simpa using pos)).2 ⟨h, c, fun _ _ => rfl⟩) (below_set xs c ▸ inner)
          (below_set xs c ▸ told) back (mem_loop h₀ ht)) hx

/-- In the order of its coordinates a reduction is written as its loops pass it. -/
lemma keyed_eq {l : Loops n} {w : Way} {V : Finset (Trip n)} (h : l.ReadBy w V) {x : Trip n} (hx : x ∈ V) :
    w.keyed (sortBy Tree.code (l.at x)) = (l.at x).map fun s => (w.key (sortBy Tree.code (l.at x)) s, s) := by
  have ⟨rise, one⟩ := h.1 x hx
  have perm := Terms.sortBy_perm Tree.code (l.at x)
  refine Terms.sortBy_unique (perm.symm.map _) (List.pairwise_map.2 rise) ?_
  simp only [List.mem_map]
  rintro _ ⟨s, hs, rfl⟩ _ ⟨t, ht, rfl⟩ e
  rw [one s (perm.mem_iff.1 hs) t (perm.mem_iff.1 ht) e]

mutual

/-- **An expression whose reductions are read is read.** -/
theorem body_finds : ∀ {n : ℕ} (b : Body n) (t : Tree), Back ways t (readBody ways t) b
  | _, .cell b place, _, xs, h, sums, ⟨x₀, _, rfl⟩, x, hx => by
    simp only [Body.at, readBody, List.length_map, List.map_map, Function.comp_def, Tree.place]
    refine congrArg _ (List.ext_getElem (by simp) fun i hi _ => ?_)
    have hi : i < place.length := by simpa using hi
    obtain ⟨s, e⟩ := sums place[i] (List.getElem_mem hi)
    have := readAt_finds (most := (ways.map (·.index)).foldr max 1) h s (f := fun x => (place.map (·.at x)).getD i 0)
      (by simp [hi, e]) x hx
    simpa [hi] using this
  | _, .apply head groups, _, xs, h, good, ⟨x₀, h₀, rfl⟩, x, hx => by
    simp only [Body.at, readBody, List.map_map, Function.comp_def, Tree.groups]
    rw [groups_finds groups xs h good x₀ h₀ x hx]

theorem groups_finds : ∀ {n : ℕ} (groups : Groups n) (xs : List (Trip n)), Level n xs.toFinset → groups.Good ways xs.toFinset →
    ∀ x₀ ∈ xs, ∀ x ∈ xs, (readGroups ways (groups.at x₀) (xs.map fun x => (x, groups.at x))).at x = groups.at x
  | _, .none, _, _, _, _, _, _, _ => by simp [Groups.at, readGroups]
  | _, .more l rest, xs, h, good, x₀, h₀, x, hx => by
    obtain ⟨good, ⟨w, hw, reads⟩, more⟩ := good
    simp only [Groups.at, readGroups, List.map_map, Function.comp_def, List.headD_cons, List.tail_cons]
    rw [groups_finds rest xs h more x₀ h₀ x hx]
    refine congrArg (· :: _) ?_
    have some := loops_some good x₀ (List.mem_toFinset.2 h₀)
    obtain ⟨t, ts, first⟩ := List.exists_cons_of_ne_nil (l := sortBy Tree.code (l.at x₀))
      fun e => some (by simpa [e] using (Terms.sortBy_perm Tree.code (l.at x₀)).symm)
    have ht : t ∈ l.at x₀ := (Terms.sortBy_perm Tree.code (l.at x₀)).mem_iff.1 (first ▸ List.mem_cons_self)
    rw [first, readGroup]
    refine (firstRight_finds (right := fun l' : Loops _ => ∀ p ∈ xs.map fun x => (x, sortBy Tree.code (l.at x)),
      sortBy Tree.code (l'.at p.1) = p.2) hw fun p hp => ?_) _ (List.mem_map_of_mem hx)
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hp
    obtain ⟨order, m, len, told⟩ := reads
    have family : (xs.map fun x => (x, sortBy Tree.code (l.at x))).map (fun p => (p.1, w.keyed p.2)) =
        xs.map fun x => (x, (l.at x).map fun s => (w.key (sortBy Tree.code (l.at x)) s, s)) := by
      rw [List.map_map]
      exact List.map_congr_left fun x hx => Prod.ext rfl (keyed_eq ⟨order, m, len, told⟩ (List.mem_toFinset.2 hx))
    have columns : (((xs.map fun x => (x, (l.at x).map fun s => (w.key (sortBy Tree.code (l.at x)) s, s))).head?.bind
        (·.2.head?)).map (·.1.length)).getD 0 = m := by
      obtain ⟨y, ys, rfl⟩ := List.exists_cons_of_ne_nil (List.ne_nil_of_mem hx)
      obtain ⟨s, ss, e⟩ := List.exists_cons_of_ne_nil (loops_some good y (by simp))
      have := len y (by simp) s (by simp [e])
      simpa [e] using this
    dsimp only
    rw [family, columns, readLoops_finds m h good told (loops_finds l t) ⟨x₀, h₀, ht⟩ x hx]

theorem loops_finds : ∀ {n : ℕ} (l : Loops n) (t : Tree), l.All (Back ways t (readBody ways t))
  | _, .one b, t => body_finds b t
  | _, .loop _ l, t => loops_finds l t

end

/-! ### The table -/

lemma of_list {k : List ℤ} (h : k.length = n) : (Trip.of n k).list = k := by
  have values : ∀ n, (Trip.of n k).list = (List.range n).map (k.getD · 0) := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.range_succ, List.map_append, ← ih]; rfl
  exact (values n).trans (List.ext_getElem (by simp [h]) fun i _ hi => by simp [hi])

lemma nest_list : ∀ {n : ℕ} (N : Ends n), N.list.Nodup ∧ ∀ x, x ∈ N.list ↔ x ∈ N.trips
  | 0, _ => ⟨List.nodup_singleton _, fun _ => List.mem_singleton.trans Finset.mem_singleton.symm⟩
  | n + 1, (outer, s, t) => by
    obtain ⟨once, mem⟩ := nest_list outer
    refine ⟨List.nodup_flatMap.2 ⟨fun x _ => List.nodup_range.map fun a b e => ?_, once.imp fun ne => ?_⟩, fun (x, j) => ?_⟩
    · have := (Prod.mk.inj e).2
      omega
    · simp only [Function.onFun, List.disjoint_left, List.mem_map]
      rintro _ ⟨a, _, rfl⟩ ⟨b, _, e⟩
      exact ne (Prod.mk.inj e).1.symm
    · refine Iff.trans ?_ mem_inside.symm
      change x.more j ∈ List.flatMap _ _ ↔ _
      simp only [List.mem_flatMap, List.mem_map, List.mem_range, ← mem]
      constructor
      · rintro ⟨_, hx, a, ha, e⟩
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj e
        exact ⟨hx, by omega, by omega⟩
      · exact fun ⟨hx, h0, h1⟩ => ⟨x, hx, (j - s.at x).toNat, by omega, congrArg x.more (by omega)⟩

/-- Cells of one computation that are such a nest are read. -/
lemma readStored_finds {p : List (Cell × Tree)} (once : p.Nodup) (buffer : ∀ d ∈ p, ∀ e ∈ p, d.1.buffer = e.1.buffer)
    {e₀ : Cell × Tree} (h₀ : p.head? = some e₀) (h : ReadsAs ways p) : (readStored ways p).entries.Perm p := by
  obtain ⟨w, hw, extra, n, len, nest, B, good, terms⟩ := h
  have mem := List.mem_of_mem_head? h₀
  have family : p.map (fun e => (tripOf w p n e, e.2)) = (p.map (tripOf w p n)).map fun x => (x, B.at x) := by
    rw [List.map_map]
    exact List.map_congr_left fun e he => Prod.ext rfl (terms e he).symm
  have body : readBody ways ((p.head?.map (·.2)).getD (.lit 0)) (p.map fun e => (tripOf w p n e, e.2)) =
      readBody ways e₀.2 ((p.map (tripOf w p n)).map fun x => (x, B.at x)) := by
    simp only [h₀, family, Option.map_some, Option.getD_some]
  -- each trip gives back its cell and its term
  have back : p.map ((nestOf ways w p extra n).entry ∘ tripOf w p n) = p := (List.map_congr_left fun e he => by
    obtain ⟨extra, all⟩ := len e he
    refine Prod.ext (cell_ext (.trans (by simp [Stored.entry, nestOf, h₀]) (buffer e₀ mem e he)) ?_)
      ((congrArg (Body.at · _) body).trans <| (body_finds B _ _ nest good ⟨_, List.mem_map_of_mem mem, terms e₀ mem⟩ _
        (List.mem_map_of_mem he)).trans (terms e he))
    simp only [Function.comp_apply, Stored.entry, nestOf, tripOf]
    rw [of_list (by rw [List.length_append, extra, all]), List.drop_left' extra, id]).trans p.map_id
  have right : (nestOf ways w p extra n).entries.Perm p := by
    have ⟨apart, mem⟩ := nest_list (nestOf ways w p extra n).nest
    refine (((List.perm_ext_iff_of_nodup apart (.of_map (nestOf ways w p extra n).entry
      ((congrArg List.Nodup (List.map_map.trans back)).mpr once))).2 fun x => ?_).map _).trans
      (.of_eq (List.map_map.trans back))
    exact (mem x).trans (.trans (iff_of_eq (congrArg (x ∈ ·) (readEnds_finds _ nest))) List.mem_toFinset)
  obtain ⟨hx, hn⟩ := len e₀ mem
  exact firstRight_finds (right := fun N : Stored => N.entries.Perm p) hw
    (by simpa only [h₀, Option.map_some, Option.getD_some, hx, hn] using right)

/-- **Finds.** A kernel has a nested form where the cells of each of its computations are such a nest. By `Reader.one_form`
every kernel with the same table has the same one, however it was written. -/
theorem nested_finds {K : Kernel} (wf : K.WellFormed) (h : ∀ p ∈ parts (NormalForm.table K), ReadsAs ways p) :
    ((nested ways).read (NormalForm.table K)).isSome := by
  have cells : ((NormalForm.table K).map Prod.fst).Nodup := (table_cells wf).1.nodup_iff.2 (outputCells_nodup wf)
  have all : ((parts (NormalForm.table K)).flatMap id).Perm (NormalForm.table K) := by
    rw [parts, List.flatMap_map]
    exact ((Terms.sortBy_perm id _).flatMap_right _).trans (parts_perm cells.of_map computationOf)
  have perm : (NormalForm.table K).Perm (((parts (NormalForm.table K)).map (readStored ways)).flatMap Stored.entries) := by
    rw [List.flatMap_map]
    refine all.symm.trans (List.Perm.flatMap_left _ fun p hp => ?_).symm
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hp
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 (List.mem_dedup.1 ((Terms.sortBy_perm id _).mem_iff.1 hc))
    have mem : e ∈ (NormalForm.table K).filter (computationOf · = computationOf e) := List.mem_filter.2 ⟨he, by simp⟩
    refine readStored_finds (cells.of_map.filter _) (fun d hd e he => ?_) (List.head?_eq_some_head (List.ne_nil_of_mem mem)) (h _ hp)
    have := (of_decide_eq_true (List.mem_filter.1 hd).2).trans (of_decide_eq_true (List.mem_filter.1 he).2).symm
    simpa using (List.cons.inj this).1
  refine Reader.first_finds.2 ⟨_, List.mem_singleton_self _, Terms.sortBy_unique perm (Terms.sortBy_sorted _ _) ?_⟩
  refine fun a ha b hb e => List.inj_on_of_nodup_map cells (perm.mem_iff.2 ha) (perm.mem_iff.2 hb) (cell_ext ?_ ?_) <;>
    simp_all

/-- **What is read is compact.** The index of each store is the loop variables themselves, where no way put one ahead, and
each load index and each range is a whole-number sum of the loops around it, or a clamp of such sums where a way allows
one: `Stored` holds nothing else. -/
theorem nested_says {T : List (Cell × Tree)} {D : List Stored} (h : (nested ways).read T = some D) :
    ∀ e ∈ T, ∃ N ∈ D, ∃ x ∈ N.nest.trips, e.2 = N.body.at x ∧ (N.extra = 0 → e.1 = ⟨N.buffer, x.list⟩) := fun e he => by
  rw [← (nested ways).sound h] at he
  obtain ⟨N, hN, he⟩ := List.mem_flatMap.1 ((Terms.sortBy_perm _ _).mem_iff.1 he)
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 he
  exact ⟨N, hN, x, ((nest_list _).2 x).1 hx, rfl, fun none => by simp [Stored.entry, none]⟩

end NormalForm.Core
