import Mathlib.Data.Set.Card
import Mathlib.Order.PiLex
import Mathlib.Order.WellFoundedSet
import NormalForm.Merge

/-!
# Which nests share a loop: the level rule

`Share` shares the loops with one key. Here the key is the loop and a *level*. A load never lowers the level, one that
forbids sharing raises it, and each nest has the least level its loads allow, so it shares as early as it may.

Decided before: the order of the loops in a nest, which loops are the same, and how a stored cell is read. Read as a
cell, it is a load here. Read as its value, it is none, and the reader has the loads of that value.
-/

namespace NormalForm

/-- The levels respect the loads. `loads y x`: the nest `y` loads what `x` stores. `apart y x`: such a load forbids the
two to share. -/
def Respects {ν : Type} (loads apart : ν → ν → Prop) (level : ν → ℕ) : Prop :=
  (∀ y x, loads y x → level x ≤ level y) ∧ ∀ y x, apart y x → level x < level y

/-- The nest `reader` loads a cell that the nest `writer` stores. `trip` compares the writer's trip with the reader's,
loop by loop from the outermost: `.lt` is earlier, `.gt` later, and past its end all are the same. A load that meets
several of these is there once for each. -/
structure Load (ν : Type) where
  reader : ν
  writer : ν
  trip : List Ordering

/-- The reader and the writer are in the same trip of each of the `d` outermost loops. -/
def Load.Same {ν : Type} (l : Load ν) (d : ℕ) : Prop := ∀ e < d, l.trip.getD e .eq = .eq

/-- What the rule reads of a kernel: the loops of each nest, and the loads of what the kernel stores. -/
structure Nests (κ ν : Type) where
  loops : ν → List κ
  loads : List (Load ν)

namespace Nests

variable {κ ν : Type} (K : Nests κ ν)

/-- Both nests have a loop at depth `d`, and it is the same loop. -/
def SameLoop (d : ℕ) (a b : ν) : Prop := d < (K.loops a).length ∧ (K.loops a)[d]? = (K.loops b)[d]?

/-- Two nests share their `d` outermost loops: at each of these depths they have the same loop and the same level.
`level d` has the levels of the statements that stand in one body, inside `d` shared loops. -/
def Together (level : ℕ → ν → ℕ) (d : ℕ) (a b : ν) : Prop := ∀ e < d, K.SameLoop e a b ∧ level e a = level e b

/-- The loads that count inside `d` shared loops: between two nests that share them, in one trip of them. -/
def LoadsAt (level : ℕ → ν → ℕ) (d : ℕ) (y x : ν) : Prop :=
  K.Together level d y x ∧ ∃ l ∈ K.loads, l.reader = y ∧ l.writer = x ∧ l.Same d

/-- Those of them that forbid to share the next loop too: there the writer's trip is the later one, or it is not one
loop of both. The second is needed: where `B` loads `A`, `C` loads `B`, and only `B` has another loop, `B` has to stand
between `A` and `C`. A store that stands in the body itself has no next loop, and shares none. -/
def ApartAt (level : ℕ → ν → ℕ) (d : ℕ) (y x : ν) : Prop := K.Together level d y x ∧
  ∃ l ∈ K.loads, l.reader = y ∧ l.writer = x ∧ l.Same d ∧ (l.trip.getD d .eq = .gt ∨ ¬ K.SameLoop d y x)

/-- The levels that respect the loads inside `d` loops, where `level` says what is shared outside. -/
def At (level : ℕ → ν → ℕ) (d : ℕ) : Set (ν → ℕ) := {p | Respects (K.LoadsAt level d) (K.ApartAt level d) p}

/-- **A way to write the kernel,** each nest whole, in which each load finds its cell stored. `place d a` is where the
statement that holds the nest `a` stands in its body, inside `d` loops. Two nests in one statement share its loop. -/
def Written (place : ℕ → ν → ℕ) : Prop := ∀ d, place d ∈ K.At place d

/-- **The level rule,** from the outermost loop inwards: at each depth the least levels that respect the loads between
nests that already share the loops outside. -/
def Rule (level : ℕ → ν → ℕ) : Prop := ∀ d, IsLeast (K.At level d) (level d)

/-- The loops of a nest, each with the level of the nest there: the keys by which `Share` shares them. -/
def path (level : ℕ → ν → ℕ) (a : ν) : List (κ × ℕ) := (K.loops a).mapIdx fun d k => (k, level d a)

end Nests

/-! ## What is proved -/

namespace Statement

/-- **When there are levels.** Among finitely many nests these are one: some levels respect the loads; no cycle of loads
passes through one that forbids sharing; there are least levels, and only one choice of them. -/
def levels_exist : Prop :=
  ∀ (ν : Type) [Finite ν] (loads apart : ν → ν → Prop), (∀ y x, apart y x → loads y x) →
    ((∃ p, Respects loads apart p) ↔ ∀ y x, apart y x → ¬ Relation.ReflTransGen loads x y) ∧
    ((∃ p, Respects loads apart p) ↔ ∃! level, IsLeast {p | Respects loads apart p} level)

/-- **Nothing stands between two nests of one level:** no way along loads from one to the other passes through a load
that forbids sharing. -/
def levels_between : Prop :=
  ∀ (ν : Type) (loads apart : ν → ν → Prop) (level : ν → ℕ), Respects loads apart level →
    ∀ y b a x, Relation.ReflTransGen loads y b → apart b a → Relation.ReflTransGen loads a x → level y ≠ level x

/-- **The rule has one result, inner loops included,** for exactly the kernels that can be written at all, whatever they
share as they are written. -/
def levels_by_depth : Prop :=
  ∀ (κ ν : Type) [Finite ν] (K : Nests κ ν), (∃ place, K.Written place) ↔ ∃! level, K.Rule level

/-- **Every load is behind its store.** In a written kernel, and so by the rule, each load has a depth where the two
nests share all loops outside, in one trip of them. There the writer's statement is the earlier one, or they share this
loop too and the writer's trip of it is the earlier one. -/
def levels_legal : Prop :=
  ∀ (κ ν : Type) (K : Nests κ ν) (level : ℕ → ν → ℕ), K.Written level → ∀ l ∈ K.loads,
    ∃ d, K.Together level d l.reader l.writer ∧ l.Same d ∧ (level d l.writer < level d l.reader ∨
      K.Together level (d + 1) l.reader l.writer ∧ l.trip.getD d .eq = .lt)

/-- **The levels fix the shared body.** Two nests share `d` loops exactly when their paths begin with the same `d` keys.
So in whichever order the nests are given, sharing by these keys gives one body, up to the order of its statements. That
order is by level: of two statements on one level, neither loads in the same trip what the other stores. -/
def levels_shared : Prop :=
  ∀ (κ ν : Type) (K : Nests κ ν) (level : ℕ → ν → ℕ),
    (∀ d a b, d ≤ (K.loops a).length →
      (K.Together level d a b ↔ (K.path level a).take d = (K.path level b).take d)) ∧
    ∀ (given again : List ν) (F G : Body (κ × ℕ) ν), given.Perm again → F.Shared → G.Shared → F.NoEmptyLoop →
      G.NoEmptyLoop → F.nests.Perm (given.map fun a => (K.path level a, a)) →
        G.nests.Perm (again.map fun a => (K.path level a, a)) → F.Reordered G

end Statement

/-! ## The proofs -/

open Relation

theorem respects_way {ν β : Type} [Preorder β] {loads : ν → ν → Prop} {f : ν → β} (h : ∀ y x, loads y x → f x ≤ f y)
    {y x : ν} (way : ReflTransGen loads y x) : f x ≤ f y := by
  induction way with
  | refl => exact le_rfl
  | tail _ l ih => exact (h _ _ l).trans ih

theorem levels_between : Statement.levels_between := fun _ _ _ _ h _ _ _ _ yb ba ax =>
  (((respects_way h.1 ax).trans_lt (h.2 _ _ ba)).trans_le (respects_way h.1 yb)).ne'

theorem exists_least {ν : Type} [Finite ν] {loads apart : ν → ν → Prop} (h : ∃ p, Respects loads apart p) :
    ∃ p, IsLeast {p | Respects loads apart p} p := by
  obtain ⟨p, hp, least⟩ := exists_minimal_of_wellFoundedLT _ h
  refine ⟨p, hp, fun q hq a => (least (y := p ⊓ q) ⟨fun y x l => ?_, fun y x l => ?_⟩ inf_le_left a).trans inf_le_right⟩
  exacts [inf_le_inf (hp.1 y x l) (hq.1 y x l), min_lt_min (hp.2 y x l) (hq.2 y x l)]

/-- With no cycle through a load that forbids sharing, count the nests that such a load puts ahead. -/
theorem respects_of_no_cycle {ν : Type} [Finite ν] {loads apart : ν → ν → Prop}
    (sub : ∀ y x, apart y x → loads y x) (h : ∀ y x, apart y x → ¬ ReflTransGen loads x y) :
    ∃ p, Respects loads apart p := by
  let ahead (y : ν) : Set ν := {z | ∃ u v, ReflTransGen loads y u ∧ apart u v ∧ ReflTransGen loads v z}
  have mono (y x) (l : loads y x) : ahead x ⊆ ahead y := fun z ⟨u, v, a, b, c⟩ => ⟨u, v, .head l a, b, c⟩
  refine ⟨fun y => (ahead y).ncard, fun y x l => Set.ncard_le_ncard (mono y x l), fun y x l => ?_⟩
  refine Set.ncard_lt_ncard ⟨mono y x (sub y x l), fun back => ?_⟩
  obtain ⟨u, v, a, b, c⟩ := back ⟨y, x, .refl, l, .refl⟩
  exact h u v b (c.trans a)

theorem levels_exist : Statement.levels_exist := fun _ _ _ _ sub =>
  ⟨⟨fun ⟨p, hp⟩ y x l way => levels_between _ _ _ p hp y y x y .refl l way rfl, respects_of_no_cycle sub⟩,
    fun h => (exists_least h).imp fun _ hp => ⟨hp, fun _ h' => h'.unique hp⟩, fun ⟨p, hp, _⟩ => ⟨p, hp.1⟩⟩

namespace Nests

variable {κ ν : Type} {K : Nests κ ν}

theorem together_succ {p : ℕ → ν → ℕ} {d : ℕ} {a b : ν} :
    K.Together p (d + 1) a b ↔ K.Together p d a b ∧ K.SameLoop d a b ∧ p d a = p d b := Nat.forall_lt_succ_right

/-- Follow a load inwards. Its two nests stay together, in one trip, until the load finds its cell stored. -/
theorem Written.walk {p : ℕ → ν → ℕ} (h : K.Written p) {l : Load ν} (hl : l ∈ K.loads) : ∀ d,
    (∃ e < d, K.Together p e l.reader l.writer ∧ l.Same e ∧ (p e l.writer < p e l.reader ∨
      K.Together p (e + 1) l.reader l.writer ∧ l.trip.getD e .eq = .lt)) ∨
    K.Together p d l.reader l.writer ∧ l.Same d
  | 0 => .inr ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | d + 1 => by
    refine (h.walk hl d).elim (fun ⟨e, he, r⟩ => .inl ⟨e, by omega, r⟩) fun ⟨t, s⟩ => ?_
    rcases ((h d).1 _ _ ⟨t, l, hl, rfl, rfl, s⟩).lt_or_eq with lt | eq
    · exact .inl ⟨d, by omega, t, s, .inl lt⟩
    have no := not_or.1 fun o => ((h d).2 _ _ ⟨t, l, hl, rfl, rfl, s, o⟩).ne eq
    have t' := together_succ.2 ⟨t, not_not.1 no.2, eq.symm⟩
    cases trip : l.trip.getD d .eq
    · exact .inl ⟨d, by omega, t, s, .inr ⟨t', trip⟩⟩
    · exact .inr ⟨t', Nat.forall_lt_succ_right.2 ⟨s, trip⟩⟩
    · exact absurd trip no.1

/-- Whatever is shared by `level`, the loads at one depth of a written kernel have no cycle through one that forbids
sharing: the places down to that depth, compared in lexicographic order, never fall along a load. -/
theorem Written.respects [Finite ν] {p : ℕ → ν → ℕ} (h : K.Written p) (level : ℕ → ν → ℕ) (d : ℕ) :
    ∃ q, q ∈ K.At level d := by
  let f (a : ν) : Lex (ℕ → ℕ) := toLex fun e => if e ≤ d then p e a else 0
  have less {l : Load ν} {e} (he : e ≤ d) (t : K.Together p e l.reader l.writer) (lt : p e l.writer < p e l.reader) :
      f l.writer < f l.reader := ⟨e, fun j hj => by simp [f, (t j hj).2], by simpa [f, he] using lt⟩
  have key {l} (hl : l ∈ K.loads) (s : l.Same d) :
      f l.writer < f l.reader ∨ K.Together p d l.reader l.writer ∧ p d l.writer = p d l.reader := by
    rcases h.walk hl d with ⟨e, he, t, _, r⟩ | ⟨t, _⟩
    · exact .inl (less he.le t (r.resolve_right fun r => nomatch (s e he).symm.trans r.2))
    · exact ((h d).1 _ _ ⟨t, l, hl, rfl, rfl, s⟩).lt_or_eq.imp (less le_rfl t) (⟨t, ·⟩)
  have down (y x) : K.LoadsAt level d y x → f x ≤ f y := by
    rintro ⟨_, l, hl, rfl, rfl, s⟩
    refine (key hl s).elim le_of_lt fun ⟨t, eq⟩ => le_of_eq (congrArg toLex (funext fun e => ?_))
    rcases lt_trichotomy e d with he | rfl | he
    exacts [by simp [(t e he).2], by simp [eq], by simp [he.not_ge]]
  refine respects_of_no_cycle (fun y x ⟨t, l, hl, r, w, s, _⟩ => ⟨t, l, hl, r, w, s⟩) ?_
  rintro _ _ ⟨_, l, hl, rfl, rfl, s, no⟩ way
  exact ((key hl s).resolve_right fun ⟨t, eq⟩ => ((h d).2 _ _ ⟨t, l, hl, rfl, rfl, s, no⟩).ne eq).not_ge
    (respects_way down way)

/-- At each depth the rule reads the levels outside it, and no others. -/
theorem at_congr {p q : ℕ → ν → ℕ} {d : ℕ} (h : ∀ e < d, p e = q e) : K.At p d = K.At q d := by
  have : K.Together p d = K.Together q d := funext₂ fun a b => propext (forall₂_congr fun e he => by rw [h e he])
  unfold At LoadsAt ApartAt; rw [this]

/-- The levels of the rule, one depth after the other. -/
noncomputable def levels (K : Nests κ ν) (d : ℕ) : ν → ℕ :=
  Classical.epsilon (IsLeast (K.At (fun e => if _ : e < d then levels K e else 0) d))

end Nests

theorem levels_by_depth : Statement.levels_by_depth := fun κ ν _ K => by
  refine ⟨fun ⟨p, h⟩ => ?_, fun ⟨p, h, _⟩ => ⟨p, fun d => (h d).1⟩⟩
  have rule : K.Rule K.levels := fun d => by
    rw [Nests.levels, Nests.at_congr (q := fun e => if _ : e < d then K.levels e else 0) fun e he => by simp [he]]
    exact Classical.epsilon_spec (exists_least (h.respects _ d))
  refine ⟨_, rule, fun q hq => funext fun d => ?_⟩
  induction d using Nat.strong_induction_on with
  | _ d ih => exact (hq d).unique (Nests.at_congr ih ▸ rule d)

theorem levels_legal : Statement.levels_legal := fun _ _ K _ h l hl =>
  (h.walk hl ((K.loops l.reader).length + 1)).elim (fun ⟨e, _, r⟩ => ⟨e, r⟩)
    fun ⟨t, _⟩ => absurd (t _ (Nat.lt_succ_self _)).1.1 (lt_irrefl _)

theorem levels_shared : Statement.levels_shared := by
  refine fun κ ν K level => ⟨fun d a b hd => ?_, fun _ _ F G perm s s' e e' n n' =>
    (shared_unique _ _ F G s s' e e').1 (n.trans ((perm.map _).trans n'.symm))⟩
  have (l l' : List (κ × ℕ)) : l.take d = l'.take d ↔ ∀ e < d, l[e]? = l'[e]? := by
    rw [List.ext_getElem?_iff]
    exact forall_congr' fun e => by by_cases he : e < d <;> simp [he]
  refine Iff.trans (forall₂_congr fun e he => ?_) (this _ _).symm
  rcases h : (K.loops b)[e]? with _ | k <;> simp [Nests.path, Nests.SameLoop, he.trans_le hd, h]

end NormalForm
