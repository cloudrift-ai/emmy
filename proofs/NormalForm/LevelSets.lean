import Mathlib.Data.Finset.Dedup
import NormalForm.ShareLevels

/-!
# In what order the statements of a body stand: a level is a set

`ShareLevels` gives each statement of a body a level, and no order to two on one level. The form gives them none either: a body
is its levels in order, and a level is a *set* of statements, each a store or a loop with such a body. Two forms are equal when
their levels are equal as sets. This takes the place of an order for the statements.

A reduction is a store of its running value, a cell for each trip. A load of the trip before reads the cell of that trip.
-/

namespace NormalForm

variable {κ ν α C V : Type}

/-- **The form.** It is kept as the set of its stores: each with the loops around it from the outermost, every loop with its
level, and then the level of the store itself. `level_by_level` reads it as levels of sets. -/
abbrev LevelSets (κ α : Type) := Finset (List (κ × ℕ) × ℕ × α)

/-- What is inside the loop `k` on the level `n`. -/
def LevelSets.inside [DecidableEq κ] [DecidableEq α] (F : LevelSets κ α) (k : κ) (n : ℕ) : LevelSets κ α :=
  (F.filter (·.1.head? = some (k, n))).image fun e => (e.1.tail, e.2)

/-- The form of a text, which gives each loop and each store with its level. -/
def Body.form [DecidableEq κ] [DecidableEq α] (F : Body (κ × ℕ) (ℕ × α)) : LevelSets κ α := F.nests.toFinset

/-- A store at one trip of each loop around it: the loops with their levels and trips, the level of the store, and it. -/
abbrev Step (κ α : Type) := List (κ × ℕ × ℤ) × ℕ × α

/-- The nest `a` at the trips `t`, by the levels of `ShareLevels`. -/
def Nests.step (K : Nests κ ν) (level : ℕ → ν → ℕ) (a : ν) (t : ℕ → ℤ) : Step κ ν :=
  ((K.loops a).mapIdx fun d k => (k, level d a, t d), level (K.loops a).length a, a)

/-- The level of the statement that holds the step inside `d` loops. -/
def Step.levelAt (x : Step κ α) (d : ℕ) : ℕ := (x.1[d]?.map (·.2.1)).getD x.2.1

/-- **The levels in order.** The step `x` is ahead of `y` where, inside `d` loops and trips that they share, its statement is
on a lower level, or both are in one loop and its trip is the earlier one. -/
def Step.Ahead (x y : Step κ α) : Prop := ∃ d, (∀ e < d, e < x.1.length ∧ x.1[e]? = y.1[e]?) ∧
  (x.levelAt d < y.levelAt d ∨ ∃ k l s t, x.1[d]? = some (k, l, s) ∧ y.1[d]? = some (k, l, t) ∧ s < t)

/-- **A level in any order.** A run has each step of the form once, and none behind one it is ahead of. No two store one cell. -/
def LevelSets.Runs (F : LevelSets κ α) (trips : Step κ α → Prop) (cell : Step κ α → C) (steps : List (Step κ α)) : Prop :=
  (∀ x, x ∈ steps ↔ (x.1.map fun c => (c.1, c.2.1), x.2) ∈ F ∧ trips x) ∧ (steps.map cell).Nodup ∧
    steps.Pairwise fun x y => ¬ y.Ahead x

/-- The table after a run. Each step stores its value, computed from the table as it is by then. -/
def run {σ : Type} [DecidableEq C] (cell : σ → C) (value : σ → (C → V) → V) (steps : List σ) (T : C → V) : C → V :=
  steps.foldl (fun T x => Function.update T (cell x) (value x T)) T

/-! ## What is proved -/

namespace Statement

/-- **A form is its levels, each a set:** equal forms have on each level the same stores and, in each loop, equal forms. -/
def level_by_level : Prop :=
  ∀ (κ α : Type) [DecidableEq κ] [DecidableEq α] (F G : LevelSets κ α), F = G ↔ ∀ n,
    (∀ a, ([], n, a) ∈ F ↔ ([], n, a) ∈ G) ∧ ∀ k, F.inside k n = G.inside k n

/-- **One form with no order chosen.** Take two texts that share every loop, with no empty loop and no store there twice. They
are one up to the order of their statements exactly when their forms are equal. -/
def listed_once : Prop :=
  ∀ (κ α : Type) [DecidableEq κ] [DecidableEq α] (F G : Body (κ × ℕ) (ℕ × α)), F.Shared → G.Shared → F.NoEmptyLoop →
    G.NoEmptyLoop → F.nests.Nodup → G.nests.Nodup → (F.form = G.form ↔ F.Reordered G)

/-- **Every load is behind its store,** by the levels of `ShareLevels`: the step that stores a cell is ahead of each that
loads it. `s` and `t` are the trips of the two, and the load compares them. -/
def loads_behind : Prop :=
  ∀ (κ ν : Type) (K : Nests κ ν) (level : ℕ → ν → ℕ), K.Written level → ∀ l ∈ K.loads, ∀ s t : ℕ → ℤ,
    (∀ d, K.SameLoop d l.reader l.writer → l.trip.getD d .eq = compare (s d) (t d)) →
      (K.step level l.writer s).Ahead (K.step level l.reader t)

/-- **Every order of a level says the same.** All runs compute one table, where each load is behind its store. -/
def any_order : Prop :=
  ∀ (κ α C V : Type) [DecidableEq C] (F : LevelSets κ α) (trips : Step κ α → Prop) (cell : Step κ α → C)
    (loads : Step κ α → C → Prop) (value : Step κ α → (C → V) → V),
    (∀ x T U, (∀ c, loads x c → T c = U c) → value x T = value x U) → ∀ steps again,
      F.Runs trips cell steps → F.Runs trips cell again → (∀ x ∈ steps, ∀ y ∈ steps, loads y (cell x) → x.Ahead y) →
        run cell value steps = run cell value again

end Statement

/-! ## The proofs -/

theorem level_by_level : Statement.level_by_level := fun κ α _ _ F G => by
  refine ⟨fun h => by simp [h], fun h => Finset.ext ?_⟩
  have mem (F : LevelSets κ α) k n p (e : ℕ × α) : (p, e) ∈ F.inside k n ↔ ((k, n) :: p, e) ∈ F := by
    refine Finset.mem_image.trans ⟨?_, fun m => ⟨_, Finset.mem_filter.2 ⟨m, rfl⟩, rfl⟩⟩
    rintro ⟨⟨_ | ⟨c, q⟩, e⟩, h, eq⟩ <;> simp_all
  rintro ⟨_ | ⟨⟨k, n⟩, p⟩, m, a⟩
  · exact (h m).1 a
  · rw [← mem, ← mem, (h n).2 k]

theorem listed_once : Statement.listed_once := fun _ _ _ _ F G s s' e e' n n' =>
  Iff.trans ⟨List.perm_of_nodup_nodup_toFinset_eq n n', List.toFinset_eq_of_perm _ _⟩ (shared_unique _ _ F G s s' e e')

theorem loads_behind : Statement.loads_behind := fun κ ν K level h l hl s t trips => by
  obtain ⟨d, same, trip, last⟩ := levels_legal _ _ K level h l hl
  have at_ {a : ν} (t : ℕ → ℤ) (hd : d ≤ (K.loops a).length) : (K.step level a t).levelAt d = level d a := by
    rcases hd.lt_or_eq with lt | rfl <;> simp [Nests.step, Step.levelAt, *]
  have both {e} (h : K.SameLoop e l.reader l.writer) : e < (K.loops l.writer).length :=
    (List.getElem?_eq_some_iff.1 (h.2.symm.trans (List.getElem?_eq_getElem h.1))).1
  refine ⟨d, fun e he => ⟨by simpa [Nests.step] using both (same e he).1, ?_⟩, last.imp (fun lt => ?_) fun ⟨more, lt⟩ => ?_⟩
  · have := trips e (same e he).1
    rw [trip e he, eq_comm, compare_eq_iff_eq] at this
    simp [Nests.step, (same e he).1.2, (same e he).2, this]
  · rwa [at_ s (not_lt.1 fun no => (both (same _ no).1).false), at_ t (not_lt.1 fun no => (same _ no).1.1.false)]
  · have here := more d d.lt_succ_self
    rw [trips d here.1, compare_lt_iff_lt] at lt
    exact ⟨(K.loops l.reader)[d]'here.1.1, level d l.reader, s d, t d,
      by simp [Nests.step, ← here.1.2, here.2, here.1.1], by simp [Nests.step, here.1.1], lt⟩

section Run
variable {σ : Type} [DecidableEq C] {cell : σ → C} {value : σ → (C → V) → V} {loads : σ → C → Prop}

theorem run_off {c : C} : ∀ {L : List σ} (T : C → V), c ∉ L.map cell → run cell value L T c = T c
  | [], _, _ => rfl
  | _ :: L, _, h => (run_off (L := L) _ (List.not_mem_of_not_mem_cons h)).trans
    (Function.update_of_ne (List.ne_of_not_mem_cons h) _ _)

variable (reads : ∀ x T U, (∀ c, loads x c → T c = U c) → value x T = value x U)
include reads

/-- **The table of a run solves the equations of its steps:** each cell holds the value that its step has in that table. -/
theorem run_solves : ∀ {L : List σ} (T : C → V), (L.map cell).Nodup →
    (∀ x L', x :: L' <:+ L → ∀ c, loads x c → c ∉ (x :: L').map cell) →
      ∀ x ∈ L, run cell value L T (cell x) = value x (run cell value L T)
  | y :: L, T, once, behind, x, hx => by
    rcases List.mem_cons.1 hx with rfl | hx
    · exact (run_off (L := L) _ (List.nodup_cons.1 once).1).trans ((Function.update_self ..).trans
        (reads _ _ _ fun c hc => (run_off (L := x :: L) T (behind x L List.suffix_rfl c hc)).symm))
    · exact run_solves (L := L) _ (List.nodup_cons.1 once).2 (fun x L' h => behind x L' (h.trans (List.suffix_cons ..))) x hx

/-- The equations have one solution. -/
theorem solves_once {T U : C → V} : ∀ {L : List σ}, (∀ x L', x :: L' <:+ L → ∀ c, loads x c → c ∉ (x :: L').map cell) →
    (∀ c ∉ L.map cell, T c = U c) → (∀ x ∈ L, T (cell x) = value x T) → (∀ x ∈ L, U (cell x) = value x U) → T = U
  | [], _, off, _, _ => funext fun c => off c (by simp)
  | y :: L, behind, off, hT, hU => by
    have here : T (cell y) = U (cell y) := by
      rw [hT y List.mem_cons_self, hU y List.mem_cons_self, reads _ _ _ fun c hc => off c (behind y L List.suffix_rfl c hc)]
    refine solves_once (L := L) (fun x L' h => behind x L' (h.trans (List.suffix_cons ..))) (fun c hc => ?_)
      (fun x hx => hT x (List.mem_cons_of_mem _ hx)) fun x hx => hU x (List.mem_cons_of_mem _ hx)
    by_cases e : c = cell y
    exacts [e ▸ here, off c (by simp [e, hc])]

end Run

theorem any_order : Statement.any_order := by
  intro κ α C V _ F trips cell loads value reads L M ⟨hL, onceL, orderL⟩ ⟨hM, onceM, orderM⟩ ahead
  have mem x : x ∈ M ↔ x ∈ L := (hM x).trans (hL x).symm
  have cells c : c ∈ M.map cell ↔ c ∈ L.map cell := by simp only [List.mem_map, mem]
  have behind {N : List (Step κ α)} (sub : ∀ x ∈ N, x ∈ L) (order : N.Pairwise fun x y => ¬ y.Ahead x) x N'
      (h : x :: N' <:+ N) c (hc : loads x c) : c ∉ (x :: N').map cell := fun mem => by
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 mem
    have before := ahead y (sub y (h.subset hy)) x (sub x (h.subset List.mem_cons_self)) hc
    rcases List.mem_cons.1 hy with rfl | hy
    · obtain ⟨d, _, lt | ⟨_, _, _, _, a, b, lt⟩⟩ := before
      exacts [lt.false, by simp_all]
    · exact (List.pairwise_cons.1 (order.sublist h.sublist)).1 y hy before
  refine funext fun T => solves_once reads (behind (fun _ => id) orderL) (fun c hc => ?_)
    (run_solves reads T onceL (behind (fun _ => id) orderL)) fun x hx =>
      run_solves reads T onceM (behind (fun x => (mem x).1) orderM) x ((mem x).2 hx)
  rw [run_off T hc, run_off T ((cells c).not.2 hc)]

end NormalForm
