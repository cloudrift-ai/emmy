import Mathlib.Data.List.SplitBy
import Mathlib.LinearAlgebra.Finsupp.LinearCombination
import NormalForm.Statements

/-!
# Step 1. A term has one spelling

The proofs of step 1 of `Statements`. The four theorems are at the end. Each part before them says what one operation of
a tree is, apart from how it is spelled:

- A tree is its code: kinds and integers say where they end (`code_injective`). So operands have one order and one
  grouping (`split_of_runs`).
- A sum is the coefficient of each operand, and a constant (`tree_ext`). Adding and scaling are those of coefficients.
- A sum is also a scale times factors, and multiplying joins the factors (`mul_factors`).
- A maximum is its largest literal and its other operands, each once, and a maximum inside it is its operands (`maximum_flat`).

With these every law of `Equal` is a law of numbers or of lists (`spell_congr`). For the other direction, terms up to
the laws are a space over the rationals (`Meaning`), where a tree says what its operands say, added or multiplied.
-/

namespace NormalForm.Terms

open List

-- the order of codes is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

/-! ### Sorting and runs -/

/-- Sorting moves operands and loses none. -/
theorem sortBy_perm {α : Type} (code : α → List ℤ) (l : List α) : (sortBy code l).Perm l := mergeSort_perm _ _

/-- A sorted list is in order. -/
theorem sortBy_sorted {α : Type} (code : α → List ℤ) (l : List α) :
    (sortBy code l).Pairwise fun a b => code a ≤ code b := by
  have := pairwise_mergeSort (le := fun a b => decide (code a ≤ code b))
    (by simpa using fun a b c => List.le_trans) (by simpa using fun a b => List.le_total _ _) l
  simpa [sortBy] using this

/-- Where a code tells the elements apart, a list has one order. -/
theorem sortBy_unique {α : Type} {code : α → List ℤ} {l m : List α} (perm : m.Perm l)
    (sorted : m.Pairwise fun a b => code a ≤ code b) (inj : ∀ a ∈ l, ∀ b ∈ l, code a = code b → a = b) :
    sortBy code l = m :=
  Perm.eq_of_pairwise
    (fun a b ha hb h k => inj a ((sortBy_perm _ _).mem_iff.1 ha) b (perm.mem_iff.1 hb) (List.le_antisymm h k))
    (sortBy_sorted _ _) sorted ((sortBy_perm _ _).trans perm.symm)

/-- What follows a list does not change its order against another, where neither starts with the other. -/
theorem append_lt_append {p q : List ℤ} (x y : List ℤ) (lt : p < q) (apart : ∀ r, p ++ r ≠ q) : p ++ x < q ++ y := by
  induction p generalizing q with
  | nil => exact absurd rfl (apart q)
  | cons a p ih =>
    cases q with
    | nil => exact absurd lt (not_lt_nil _)
    | cons b q =>
      rw [cons_lt_cons_iff] at lt
      simp only [cons_append, cons_lt_cons_iff]
      rcases lt with lt | ⟨rfl, lt⟩
      · exact .inl lt
      · exact .inr ⟨rfl, ih lt fun r h => apart r (by simp [h])⟩

/-- No key of the list runs on into another: a key says where it ends. -/
def SelfEnding {α : Type} (key : α → List ℤ) (l : List α) : Prop :=
  ∀ a ∈ l, ∀ b ∈ l, ∀ x y, key a ++ x = key b ++ y → key a = key b

/-- Two elements with two keys stand in the order of their keys, whatever follows the keys. -/
theorem SelfEnding.lt_iff {α : Type} {key rest : α → List ℤ} {l : List α} (ends : SelfEnding key l) {a b : α}
    (ha : a ∈ l) (hb : b ∈ l) (ne : key a ≠ key b) : key a ++ rest a ≤ key b ++ rest b ↔ key a < key b := by
  have one : ∀ {a b}, a ∈ l → b ∈ l → key a ≠ key b → key a < key b → key a ++ rest a < key b ++ rest b :=
    fun ha hb ne lt => append_lt_append _ _ lt fun r h => ne (ends _ ha _ hb r [] (by simpa using h))
  constructor
  · intro le
    by_contra lt
    exact ne (List.le_antisymm (List.not_lt.1 fun gt => List.not_lt.2 le (one hb ha ne.symm gt)) (List.not_lt.1 lt))
  · exact fun lt => List.le_of_lt (one ha hb ne lt)

/-- Groups that are the runs of a sorted list: a group holds one key, in order, and the keys of the groups grow. -/
structure Runs {α : Type} (key rest : α → List ℤ) (groups : List (List α)) : Prop where
  full : ∀ g ∈ groups, g ≠ [] ∧ g.Pairwise fun a b => key a = key b ∧ rest a ≤ rest b
  order : groups.Pairwise fun g l => ∀ a ∈ g, ∀ b ∈ l, key a < key b

/-- Splitting a sorted list by its keys gives its runs. -/
theorem runs_of_split {α : Type} {key rest : α → List ℤ} {l : List α} (ends : SelfEnding key l)
    {r : α → α → Bool} (hr : ∀ a b, r a b = true ↔ key a = key b) :
    Runs key rest ((sortBy (fun a => key a ++ rest a) l).splitBy r) := by
  set s := sortBy (fun a => key a ++ rest a) l
  have sorted : (s.splitBy r).flatten.Pairwise fun a b => key a ++ rest a ≤ key b ++ rest b := by
    rw [flatten_splitBy]; exact sortBy_sorted _ _
  have mem : ∀ g ∈ s.splitBy r, ∀ a ∈ g, a ∈ l := fun g hg a ha =>
    (sortBy_perm _ _).mem_iff.1 (flatten_splitBy r s ▸ mem_flatten.2 ⟨g, hg, ha⟩)
  obtain ⟨inside, across⟩ := pairwise_flatten.1 sorted
  have full : ∀ g ∈ s.splitBy r, g ≠ [] ∧ g.Pairwise fun a b => key a = key b := by
    refine fun g hg => ⟨ne_nil_of_mem_splitBy hg, ?_⟩
    have : Trans (fun a b => key a = key b) (fun a b => key a = key b) (fun a b => key a = key b) := ⟨Eq.trans⟩
    exact isChain_iff_pairwise.1 ((isChain_of_mem_splitBy hg).imp fun a b h => (hr a b).1 h)
  have same : ∀ g ∈ s.splitBy r, ∀ a ∈ g, ∀ b ∈ g, key a = key b := by
    intro g hg a ha b hb
    have : Std.Symm fun a b => key a = key b := ⟨fun _ _ => Eq.symm⟩
    exact (full g hg).2.forall_of_forall (R := fun a b => key a = key b) (fun _ _ => rfl) ha hb
  refine ⟨fun g hg => ⟨(full g hg).1, ((full g hg).2.and (inside g hg)).imp ?_⟩, ?_⟩
  · rintro a b ⟨e, le⟩
    refine ⟨e, List.not_lt.1 fun lt => List.not_lt.2 le ?_⟩
    rw [e]; exact append_left_lt lt
  · let R := fun g l : List α => l ≠ [] ∧ ∀ a ∈ g, ∀ b ∈ l, key a < key b
    have : Trans R R R := ⟨fun {g m n} h k => ⟨k.1, fun a ha b hb => by
      obtain ⟨c, hc⟩ := exists_mem_of_ne_nil _ h.1
      exact List.lt_trans (h.2 a ha c hc) (k.2 c hc b hb)⟩⟩
    refine Pairwise.imp (fun h => h.2) (isChain_iff_pairwise (R := R).1 ?_)
    have next := isChain_getLast_head_splitBy r s
    rw [isChain_iff_getElem] at next ⊢
    intro i hi
    obtain ⟨hg, hl, no⟩ := next i hi
    refine ⟨hl, fun a ha b hb => ?_⟩
    have mg := getElem_mem (l := s.splitBy r) (n := i) (by omega)
    have ml := getElem_mem hi
    rw [same _ mg a ha _ (getLast_mem hg), same _ ml b hb _ (head_mem hl)]
    refine (ends.lt_iff (rest := rest) (mem _ mg _ (getLast_mem hg)) (mem _ ml _ (head_mem hl)) ?_).1 ?_
    · intro e
      rw [(hr _ _).2 e] at no
      exact absurd no (by simp)
    · exact pairwise_iff_getElem.1 across i (i + 1) (by omega) hi (by omega) _ (getLast_mem hg) _ (head_mem hl)

/-- A list is the runs of one list of groups only. -/
theorem split_of_runs {α : Type} {key rest : α → List ℤ} {l : List α} {groups : List (List α)}
    (ends : SelfEnding key l) (inj : ∀ a ∈ l, ∀ b ∈ l, key a ++ rest a = key b ++ rest b → a = b)
    {r : α → α → Bool} (hr : ∀ a b, r a b = true ↔ key a = key b) (runs : Runs key rest groups)
    (perm : groups.flatten.Perm l) : (sortBy (fun a => key a ++ rest a) l).splitBy r = groups := by
  have mem : ∀ g ∈ groups, ∀ a ∈ g, a ∈ l := fun g hg a ha => perm.mem_iff.1 (mem_flatten.2 ⟨g, hg, ha⟩)
  have sorted : groups.flatten.Pairwise fun a b => key a ++ rest a ≤ key b ++ rest b := by
    refine pairwise_flatten.2 ⟨fun g hg => (runs.full g hg).2.imp ?_, runs.order.imp_of_mem ?_⟩
    · rintro a b ⟨e, le⟩
      rw [e]; exact append_left_le le
    · intro g l hg hl h a ha b hb
      exact (ends.lt_iff (mem _ hg a ha) (mem _ hl b hb) fun e => List.lt_irrefl _ (e ▸ h a ha b hb)).2 (h a ha b hb)
  rw [sortBy_unique perm sorted inj]
  refine splitBy_flatten (fun h => (runs.full _ h).1 rfl)
    (fun g hg => ((runs.full g hg).2.imp fun h => (hr _ _).2 h.1).isChain) ?_
  refine Pairwise.isChain (runs.order.imp_of_mem fun hg hl h => ⟨(runs.full _ hg).1, (runs.full _ hl).1, ?_⟩)
  rw [Bool.eq_false_iff, Ne, hr]
  exact fun e => List.lt_irrefl _ (e ▸ h _ (getLast_mem _) _ (head_mem _))

/-! ### The code of a tree -/

/-- What holds of cells, and of an operation when it holds of its operands, holds of every tree. -/
theorem Tree.induct {P : Tree → Prop} (cell : ∀ b place, P (.cell b place))
    (apply : ∀ h groups, (∀ g ∈ groups, ∀ t ∈ g, P t) → P (.apply h groups)) : ∀ t, P t
  | .cell b place => cell b place
  | .apply h groups => apply h groups fun _ _ t _ => Tree.induct cell apply t
termination_by t => sizeOf t
decreasing_by
  have := sizeOf_lt_of_mem ‹_ ∈ groups›
  have := sizeOf_lt_of_mem ‹t ∈ _›
  simp only [Tree.apply.sizeOf_spec]
  omega

/-- An operation is in the one spelling when its head is and its operands are. -/
theorem spelled_apply {h : Head} {groups : List (List Tree)} :
    Spelled (.apply h groups) ↔ SpelledHead h groups ∧ ∀ g ∈ groups, ∀ t ∈ g, Spelled t := by
  have one : ∀ g, Spelled.ofGroup g ↔ ∀ t ∈ g, Spelled t := by
    intro g; induction g <;> simp_all [Spelled.ofGroup]
  have all : ∀ gs, Spelled.ofGroups gs ↔ ∀ g ∈ gs, ∀ t ∈ g, Spelled t := by
    intro gs; induction gs <;> simp_all [Spelled.ofGroups]
  rw [Spelled, all]

/-- The code of a number says where it ends. -/
theorem ratCode_append {p q : ℚ} {x y : List ℤ} (h : ratCode p ++ x = ratCode q ++ y) : p = q ∧ x = y := by
  simp only [ratCode, cons_append, nil_append, cons.injEq, Nat.cast_inj] at h
  exact ⟨Rat.ext h.1 h.2.1, h.2.2⟩

/-- So does the code of an operation. -/
theorem Head.code_append {h k : Head} {x y : List ℤ} (e : h.code ++ x = k.code ++ y) : h = k ∧ x = y := by
  have rats : ∀ (l m : List ℚ) {x y : List ℤ}, l.length = m.length →
      l.flatMap ratCode ++ x = m.flatMap ratCode ++ y → l = m ∧ x = y := by
    intro l
    induction l with
    | nil => intro m x y n e; cases m <;> simp_all
    | cons p l ih =>
      intro m x y n e
      cases m with
      | nil => simp at n
      | cons q m =>
        simp only [flatMap_cons, append_assoc] at e
        obtain ⟨rfl, e₁⟩ := ratCode_append e
        obtain ⟨rfl, e₂⟩ := ih m (by simpa using n) e₁
        exact ⟨rfl, e₂⟩
  rcases h with ⟨l, c⟩ | _ | _ | _ | (_ | _ | _ | _ | _) <;> rcases k with ⟨m, d⟩ | _ | _ | _ | (_ | _ | _ | _ | _) <;>
    simp [Head.code] at e ⊢ <;> try exact e
  obtain ⟨n, e⟩ := e
  obtain ⟨rfl, e₁⟩ := rats l m n e
  obtain ⟨rfl, e₂⟩ := ratCode_append e₁
  exact ⟨⟨rfl, rfl⟩, e₂⟩

/-- A kind says where it ends. -/
theorem kind_append (s : Tree) : Spelled s → ∀ t, Spelled t → ∀ x y, s.kind ++ x = t.kind ++ y →
    s.kind = t.kind ∧ x = y := by
  induction s using Tree.induct with
  | cell b place =>
    rintro - (⟨c, l⟩ | ⟨k, l⟩) ht x y e
    · simpa [Tree.kind, and_assoc] using e
    · simp [Tree.kind] at e
  | apply h groups ih =>
    rintro hs (⟨c, l⟩ | ⟨k, l⟩) ht x y e
    · simp [Tree.kind] at e
    have all : ∀ gs ls : List (List Tree), gs.length = ls.length →
        (∀ g ∈ gs, g ≠ [] ∧ ∀ s ∈ g, ∀ t, Spelled t → ∀ x y, s.kind ++ x = t.kind ++ y → s.kind = t.kind ∧ x = y) →
        (∀ g ∈ ls, g ≠ [] ∧ ∀ t ∈ g, Spelled t) → Tree.kind.ofGroups gs ++ x = Tree.kind.ofGroups ls ++ y →
        Tree.kind.ofGroups gs = Tree.kind.ofGroups ls ∧ x = y := by
      intro gs
      induction gs with
      | nil =>
        intro ls n _ _ e
        rcases ls with _ | _
        · exact ⟨rfl, e⟩
        · simp at n
      | cons g gs more =>
        intro ls n hg hl e
        rcases ls with _ | ⟨l, ls⟩
        · simp at n
        rw [forall_mem_cons] at hg hl
        obtain ⟨s, g, rfl⟩ := exists_cons_of_ne_nil hg.1.1
        obtain ⟨t, l, rfl⟩ := exists_cons_of_ne_nil hl.1.1
        simp only [Tree.kind.ofGroups, Tree.kind.ofFirst, append_assoc] at e ⊢
        obtain ⟨e₁, e⟩ := hg.1.2 s mem_cons_self t (hl.1.2 t mem_cons_self) _ _ e
        obtain ⟨e₂, e⟩ := more ls (by simpa using n) hg.2 hl.2 e
        exact ⟨by rw [e₁, e₂], e⟩
    rw [spelled_apply] at hs ht
    simp only [Tree.kind, cons_append, append_assoc, cons.injEq, true_and] at e ⊢
    obtain ⟨rfl, e'⟩ := Head.code_append e
    simp only [cons.injEq, Nat.cast_inj] at e'
    obtain ⟨e₁, rfl⟩ := all groups l e'.1 (fun g hg => ⟨(hs.1.1 g hg).1, fun s h => ih g hg s h (hs.2 g hg s h)⟩)
      (fun g hg => ⟨(ht.1.1 g hg).1, ht.2 g hg⟩) e'.2
    rw [e'.1, e₁]
    exact ⟨rfl, rfl⟩

/-- Among trees of one kind the integers of a tree tell which it is, and say where they end. -/
theorem ints_append (s : Tree) : Spelled s → ∀ t, Spelled t → s.kind = t.kind → ∀ x y, s.ints ++ x = t.ints ++ y →
    s = t ∧ x = y := by
  induction s using Tree.induct with
  | cell b place =>
    rintro - (⟨c, l⟩ | ⟨k, l⟩) ht kind x y e
    · simp only [Tree.kind, cons.injEq, Nat.cast_inj, true_and, and_true] at kind
      obtain ⟨e₁, rfl⟩ := append_inj (s₁ := place) (s₂ := l) e kind.2
      exact ⟨by rw [kind.1, e₁], rfl⟩
    · simp [Tree.kind] at kind
  | apply h groups ih =>
    rintro hs (⟨c, l⟩ | ⟨k, l⟩) ht kind x y e
    · simp [Tree.kind] at kind
    -- one group: its operands are all of the kind of the first
    have one : ∀ (kind : List ℤ) (g l : List Tree) {x y}, g.length = l.length → (∀ s ∈ g, s.kind = kind) →
        (∀ t ∈ l, t.kind = kind ∧ Spelled t) →
        (∀ s ∈ g, ∀ t, Spelled t → s.kind = t.kind → ∀ x y, s.ints ++ x = t.ints ++ y → s = t ∧ x = y) →
        Tree.ints.ofGroup g ++ x = Tree.ints.ofGroup l ++ y → g = l ∧ x = y := by
      intro kind g
      induction g with
      | nil =>
        intro l x y n _ _ _ e
        rcases l with _ | _
        · exact ⟨rfl, e⟩
        · simp at n
      | cons s g more =>
        intro l x y n hs ht step e
        rcases l with _ | ⟨t, l⟩
        · simp at n
        rw [forall_mem_cons] at hs ht step
        simp only [Tree.ints.ofGroup, append_assoc] at e
        obtain ⟨rfl, e₁⟩ := step.1 t ht.1.2 (hs.1.trans ht.1.1.symm) _ _ e
        obtain ⟨rfl, e₂⟩ := more l (by simpa using n) hs.2 ht.2 step.2 e₁
        exact ⟨rfl, e₂⟩
    have all : ∀ gs ls : List (List Tree), gs.length = ls.length →
        (∀ g ∈ gs, g ≠ [] ∧ (g.Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code) ∧ ∀ s ∈ g, Spelled s ∧
          ∀ t, Spelled t → s.kind = t.kind → ∀ x y, s.ints ++ x = t.ints ++ y → s = t ∧ x = y) →
        (∀ g ∈ ls, g ≠ [] ∧ (g.Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code) ∧ ∀ t ∈ g, Spelled t) →
        Tree.kind.ofGroups gs = Tree.kind.ofGroups ls →
        Tree.ints.ofGroups gs ++ x = Tree.ints.ofGroups ls ++ y → gs = ls ∧ x = y := by
      intro gs
      induction gs with
      | nil =>
        intro ls n _ _ _ e
        rcases ls with _ | _
        · exact ⟨rfl, e⟩
        · simp at n
      | cons g gs more =>
        intro ls n hg hl kind e
        rcases ls with _ | ⟨l, ls⟩
        · simp at n
        rw [forall_mem_cons] at hg hl
        obtain ⟨⟨ng, pg, hg⟩, hgs⟩ := hg
        obtain ⟨⟨nl, pl, hl⟩, hls⟩ := hl
        obtain ⟨s, g, rfl⟩ := exists_cons_of_ne_nil ng
        obtain ⟨t, l, rfl⟩ := exists_cons_of_ne_nil nl
        obtain ⟨e₁, kind⟩ := kind_append s (hg s mem_cons_self).1 t (hl t mem_cons_self) _ _ kind
        simp only [Tree.ints.ofGroups, cons_append, append_assoc, cons.injEq, Nat.cast_inj] at e
        rw [pairwise_cons] at pg pl
        obtain ⟨e₂, e₃⟩ := one t.kind (s :: g) (t :: l) e.1
          (by simpa [e₁] using fun a ha => (pg.1 a ha).1.symm.trans e₁)
          (by simpa using ⟨hl t mem_cons_self, fun a ha => ⟨(pl.1 a ha).1.symm, hl a (mem_cons_of_mem _ ha)⟩⟩)
          (fun a ha => (hg a ha).2) e.2
        obtain ⟨rfl, e₄⟩ := more ls (by simpa using n) hgs hls kind e₃
        exact ⟨by rw [e₂], e₄⟩
    rw [spelled_apply] at hs ht
    simp only [Tree.kind, cons.injEq, true_and, cons_append] at kind
    obtain ⟨rfl, kind'⟩ := Head.code_append kind
    simp only [cons.injEq, Nat.cast_inj] at kind'
    obtain ⟨rfl, e'⟩ := all groups l kind'.1
      (fun g hg => ⟨(hs.1.1 g hg).1, (hs.1.1 g hg).2, fun s h => ⟨hs.2 g hg s h, ih g hg s h (hs.2 g hg s h)⟩⟩)
      (fun g hg => ⟨(ht.1.1 g hg).1, (ht.1.1 g hg).2, ht.2 g hg⟩) kind'.2 e
    exact ⟨rfl, e'⟩

/-- Two trees in the one spelling with one code are one tree. -/
theorem code_injective {s t : Tree} (hs : Spelled s) (ht : Spelled t) (e : s.code = t.code) : s = t := by
  obtain ⟨kind, e⟩ := kind_append s hs t ht _ _ e
  exact (ints_append s hs t ht kind [] [] (by simpa using e)).1

/-- Every operand of a group has the kind of the first. -/
theorem ofFirst_eq {g : List Tree} (hg : g.Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code) {t : Tree}
    (ht : t ∈ g) : Tree.kind.ofFirst g = t.kind := by
  rcases g with _ | ⟨s, g⟩
  · simp at ht
  · rcases mem_cons.1 ht with rfl | ht
    · rfl
    · exact ((pairwise_cons.1 hg).1 t ht).1

/-! ### A sum is its coefficients and its constant -/

/-- A sum in the one spelling. Every spelling of a term is one. -/
def IsSpelling (t : Tree) : Prop := t.isSum ∧ Spelled t

/-- What may stand in a sum: trees in the one spelling that are no sum. -/
def Operands (l : List (ℚ × Tree)) : Prop := ∀ p ∈ l, Spelled p.2 ∧ p.2.isSum = false

/-- The coefficient of each tree in a list of operands, like ones added up. -/
noncomputable def coef (l : List (ℚ × Tree)) : Tree →₀ ℚ := (l.map fun p => Finsupp.single p.2 p.1).sum

/-- The coefficients of the operands of a tree. -/
noncomputable def _root_.NormalForm.Tree.linear (t : Tree) : Tree →₀ ℚ := coef t.asSum.1

/-- No operand has no coefficient. -/
@[simp] theorem coef_nil : coef [] = 0 := rfl

/-- One operand adds its coefficient. -/
@[simp] theorem coef_cons (p : ℚ × Tree) (l : List (ℚ × Tree)) :
    coef (p :: l) = Finsupp.single p.2 p.1 + coef l := by simp [coef]

/-- Two lists of operands add up. -/
@[simp] theorem coef_append (l m : List (ℚ × Tree)) : coef (l ++ m) = coef l + coef m := by simp [coef]

/-- Operands in another order have the same coefficients. -/
theorem coef_perm {l m : List (ℚ × Tree)} (h : l.Perm m) : coef l = coef m := (h.map _).sum_eq

/-- Scaling the operands scales their coefficients. -/
theorem coef_scale (q : ℚ) (l : List (ℚ × Tree)) : coef (l.map fun (p, u) => (q * p, u)) = q • coef l := by
  induction l <;> simp_all

/-- The coefficient of one tree is the sum over the places where it stands. -/
theorem coef_apply (l : List (ℚ × Tree)) (t : Tree) : coef l t = ((l.filter (·.2 = t)).map Prod.fst).sum := by
  induction l with
  | nil => rfl
  | cons p l ih => by_cases h : p.2 = t <;> simp [h, ih]

/-- Operands that stand once each, with no coefficient zero. -/
def Simple (l : List (ℚ × Tree)) : Prop := (l.map Prod.snd).Nodup ∧ ∀ p ∈ l, p.1 ≠ 0

/-- In a simple list the coefficients are those written. -/
theorem Simple.mem_iff {l : List (ℚ × Tree)} (h : Simple l) (p : ℚ × Tree) : p ∈ l ↔ coef l p.2 = p.1 ∧ p.1 ≠ 0 := by
  obtain ⟨q, t⟩ := p
  obtain ⟨nodup, nonzero⟩ := h
  have absent : ∀ m : List (ℚ × Tree), t ∉ m.map Prod.snd → coef m t = 0 := by
    intro m; induction m <;> simp_all
  induction l with
  | nil => simp [eq_comm]
  | cons p l ih =>
    obtain ⟨p, s⟩ := p
    simp only [map_cons, nodup_cons, forall_mem_cons] at nodup nonzero
    by_cases e : s = t
    · subst e
      have no : (q, s) ∉ l := fun h => nodup.1 (mem_map.2 ⟨_, h, rfl⟩)
      simp only [mem_cons, no, or_false, Prod.mk.injEq, and_true, coef_cons, add_apply,
        Finsupp.single_eq_same, absent l nodup.1, add_zero]
      exact ⟨fun h => ⟨h.symm, h ▸ nonzero.1⟩, fun h => h.1.symm⟩
    · simp [Ne.symm e, ih nodup.2 nonzero.2]

/-- Simple lists with the same coefficients hold the same operands. -/
theorem Simple.perm {l m : List (ℚ × Tree)} (hl : Simple l) (hm : Simple m) (e : coef l = coef m) : l.Perm m := by
  refine (perm_ext_iff_of_nodup (Nodup.of_map _ hl.1) (Nodup.of_map _ hm.1)).2 fun p => ?_
  rw [hl.mem_iff, hm.mem_iff, e]

/-- The operands `Tree.ofSum` keeps: equal ones added up, and those with coefficient zero left out. -/
def kept (l : List (ℚ × Tree)) : List (ℚ × Tree) :=
  ((l.map Prod.snd).dedup.map fun t => (((l.filter (·.2 = t)).map Prod.fst).sum, t)).filter (·.1 ≠ 0)

/-- What is kept stands once, with a coefficient. -/
theorem kept_simple (l : List (ℚ × Tree)) : Simple (kept l) := by
  refine ⟨?_, fun p hp => by simpa using (mem_filter.1 hp).2⟩
  refine Nodup.sublist (filter_sublist.map _) ?_
  rw [map_map]
  exact (map_id (l.map Prod.snd).dedup).symm ▸ nodup_dedup _

/-- Adding up equal operands changes no coefficient. -/
theorem coef_kept (l : List (ℚ × Tree)) : coef (kept l) = coef l := by
  have drop : ∀ m : List (ℚ × Tree), coef (m.filter (·.1 ≠ 0)) = coef m := by
    intro m
    induction m with
    | nil => rfl
    | cons p m ih => by_cases h : p.1 = 0 <;> simp_all
  rw [kept, drop]
  ext t
  rw [coef_apply, coef_apply, filter_map, map_map]
  have : (l.map Prod.snd).dedup.filter (fun u => decide (u = t)) = if t ∈ l.map Prod.snd then [t] else [] := by
    have := filter_beq (l := (l.map Prod.snd).dedup) t
    rw [count_dedup] at this
    simp only [_root_.beq_eq_decide] at this
    rw [this]; split <;> simp
  simp only [Function.comp_def, this]
  split
  · simp
  · rename_i h
    have : l.filter (fun p => decide (p.2 = t)) = [] := by
      rw [filter_eq_nil_iff]
      exact fun p hp e => h (mem_map.2 ⟨p, hp, by simpa using e⟩)
    simp [this]

/-- What is kept was there. -/
theorem kept_operands {l : List (ℚ × Tree)} (h : Operands l) : Operands (kept l) := by
  intro p hp
  obtain ⟨t, ht, rfl⟩ := mem_map.1 (mem_filter.1 hp).1
  obtain ⟨q, hq, rfl⟩ := mem_map.1 (mem_dedup.1 ht)
  exact h q hq

/-- Operands of a sum are grouped by their kinds and coefficients, and stand in the order of their integers. -/
def sumKey (p : ℚ × Tree) : List ℤ := p.2.kind ++ ratCode p.1

/-- What orders the operands of one group. -/
def sumRest (p : ℚ × Tree) : List ℤ := p.2.ints

/-- The key of an operand of a sum says where it ends, and what it is made of. -/
theorem sumKey_append {p q : ℚ × Tree} (hp : Spelled p.2) (hq : Spelled q.2) {x y : List ℤ}
    (e : sumKey p ++ x = sumKey q ++ y) : p.2.kind = q.2.kind ∧ p.1 = q.1 ∧ x = y := by
  simp only [sumKey, append_assoc] at e
  obtain ⟨kind, e⟩ := kind_append _ hp _ hq _ _ e
  exact ⟨kind, ratCode_append e⟩

/-- No key of an operand of a sum runs on into another. -/
theorem sumKey_ends {l : List (ℚ × Tree)} (h : Operands l) : SelfEnding sumKey l := by
  intro p hp q hq x y e
  obtain ⟨kind, e, -⟩ := sumKey_append (h p hp).1 (h q hq).1 e
  rw [sumKey, sumKey, kind, e]

/-- The key and the integers of an operand of a sum tell which it is. -/
theorem sumKey_injective {l : List (ℚ × Tree)} (h : Operands l) :
    ∀ p ∈ l, ∀ q ∈ l, sumKey p ++ sumRest p = sumKey q ++ sumRest q → p = q := by
  intro p hp q hq e
  obtain ⟨kind, e₁, e₂⟩ := sumKey_append (h p hp).1 (h q hq).1 e
  exact Prod.ext e₁ (ints_append _ (h p hp).1 _ (h q hq).1 kind [] [] (by simpa [sumRest] using e₂)).1

/-- Whether two operands stand in one group of a sum. -/
def sameGroup (p q : ℚ × Tree) : Bool := p.1 = q.1 ∧ p.2.kind = q.2.kind

/-- Two operands stand in one group exactly when they have one key. -/
theorem sameGroup_iff (p q : ℚ × Tree) : sameGroup p q = true ↔ sumKey p = sumKey q := by
  simp only [sameGroup, sumKey, decide_eq_true_eq]
  constructor
  · rintro ⟨e, kind⟩; rw [e, kind]
  · intro e
    have := append_inj' e (by simp [ratCode])
    exact ⟨(ratCode_append (x := []) (y := []) (by simpa using this.2)).1, this.1⟩

/-- The groups of `Tree.ofSum`, each operand with its coefficient. -/
def sumGroups (l : List (ℚ × Tree)) : List (List (ℚ × Tree)) :=
  (sortBy (fun p => sumKey p ++ sumRest p) (kept l)).splitBy sameGroup

/-- The coefficient of a group. -/
def groupCoef (g : List (ℚ × Tree)) : ℚ := (g.head?.map Prod.fst).getD 0

/-- A sum from its groups. -/
def sumOf (groups : List (List (ℚ × Tree))) (constant : ℚ) : Tree :=
  .apply (.sum (groups.map groupCoef) constant) (groups.map (·.map Prod.snd))

/-- `Tree.ofSum` is the sum of its groups. -/
theorem ofSum_eq (l : List (ℚ × Tree)) (c : ℚ) : Tree.ofSum l c = sumOf (sumGroups l) c := by
  have heads : ∀ gs : List (List (ℚ × Tree)), [] ∉ gs →
      gs.filterMap (fun g => g.head?.map Prod.fst) = gs.map groupCoef := by
    intro gs
    induction gs with
    | nil => intro; rfl
    | cons g gs ih =>
      intro h
      rw [mem_cons, not_or] at h
      obtain ⟨p, g, rfl⟩ := exists_cons_of_ne_nil (Ne.symm h.1)
      simp [groupCoef, ih h.2]
  rw [sumOf, ← heads (sumGroups l) (nil_notMem_splitBy _ _)]
  rfl

/-- The operands of a sum are those of its groups. -/
theorem asSum_sumOf {groups : List (List (ℚ × Tree))} (runs : Runs sumKey sumRest groups)
    (c : ℚ) : (sumOf groups c).asSum = (groups.flatten, c) := by
  have one : ∀ g ∈ groups, (g.map Prod.snd).map (groupCoef g, ·) = g := by
    intro g hg
    have := (runs.full g hg).2
    rw [map_map]
    refine (map_congr_left fun p hp => ?_).trans (map_id g)
    rcases g with _ | ⟨q, g⟩
    · simp at hp
    · rcases mem_cons.1 hp with rfl | hp'
      · rfl
      · have := (sameGroup_iff q p).2 ((pairwise_cons.1 this).1 p hp').1
        simp only [sameGroup, decide_eq_true_eq] at this
        exact Prod.ext this.1 rfl
  simp only [sumOf, Tree.asSum, zip_map', flatMap_map]
  rw [flatMap_def, map_congr_left one, map_id']

/-- The groups of a sum are runs. -/
theorem sumGroups_runs {l : List (ℚ × Tree)} (h : Operands l) : Runs sumKey sumRest (sumGroups l) :=
  runs_of_split (sumKey_ends (kept_operands h)) sameGroup_iff

/-- The groups of a sum hold what is kept. -/
theorem sumGroups_perm (l : List (ℚ × Tree)) : (sumGroups l).flatten.Perm (kept l) := by
  rw [sumGroups, flatten_splitBy]; exact sortBy_perm _ _

/-- Operands in another order are operands. -/
theorem Operands.perm {l m : List (ℚ × Tree)} (h : Operands l) (p : m.Perm l) : Operands m :=
  fun a ha => h a (p.mem_iff.1 ha)

/-- The operands of a sum that was built are those of its groups. -/
theorem asSum_ofSum {l : List (ℚ × Tree)} (h : Operands l) (c : ℚ) :
    (Tree.ofSum l c).asSum = ((sumGroups l).flatten, c) := by
  rw [ofSum_eq, asSum_sumOf (sumGroups_runs h)]

/-- The sum of operands has their coefficients. -/
theorem linear_ofSum {l : List (ℚ × Tree)} (h : Operands l) (c : ℚ) : (Tree.ofSum l c).linear = coef l := by
  rw [Tree.linear, asSum_ofSum h, coef_perm (sumGroups_perm l), coef_kept]

/-- The sum of operands has their constant. -/
theorem const_ofSum {l : List (ℚ × Tree)} (h : Operands l) (c : ℚ) : (Tree.ofSum l c).asSum.2 = c := by
  rw [asSum_ofSum h]

/-- A sum of operands is in the one spelling. -/
theorem ofSum_spelling {l : List (ℚ × Tree)} (h : Operands l) (c : ℚ) : IsSpelling (Tree.ofSum l c) := by
  rw [ofSum_eq]
  refine ⟨rfl, ?_⟩
  have runs := sumGroups_runs h
  have perm := sumGroups_perm l
  have ops : Operands (sumGroups l).flatten := (kept_operands h).perm perm
  have simple := kept_simple l
  have ops' : ∀ g ∈ sumGroups l, ∀ p ∈ g, Spelled p.2 ∧ p.2.isSum = false := fun g hg p hp =>
    ops p (mem_flatten.2 ⟨g, hg, hp⟩)
  have key : ∀ g ∈ sumGroups l, ∀ p ∈ g, ∀ q ∈ g, sumKey p = sumKey q → p.2.kind = q.2.kind ∧ p.1 = q.1 :=
    fun g hg p hp q hq e => by
      obtain ⟨a, b, -⟩ := sumKey_append (x := []) (y := []) (ops' g hg p hp).1 (ops' g hg q hq).1 (by simpa using e)
      exact ⟨a, b⟩
  have inside : ∀ g ∈ sumGroups l, (g.map Prod.snd).Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code := by
    intro g hg
    refine pairwise_map.2 ((runs.full g hg).2.imp_of_mem fun {p q} hp hq h => ?_)
    have kind := (key g hg p hp q hq h.1).1
    refine ⟨kind, ?_⟩
    rw [Tree.code, Tree.code, kind]
    exact append_left_le h.2
  have flat : ((sumGroups l).map (·.map Prod.snd)).flatten = (sumGroups l).flatten.map Prod.snd := map_flatten.symm
  -- the key of a group is that of each of its operands
  have first : ∀ g ∈ sumGroups l, ∃ p ∈ g, sumKey p = Tree.kind.ofFirst (g.map Prod.snd) ++ ratCode (groupCoef g) := by
    intro g hg
    obtain ⟨p, g, rfl⟩ := exists_cons_of_ne_nil (runs.full g hg).1
    exact ⟨p, mem_cons_self, rfl⟩
  refine spelled_apply.2 ⟨⟨?_, by simp, ?_, ?_, ?_, ?_⟩, ?_⟩
  · rw [forall_mem_map]
    exact fun g hg => ⟨by simpa using (runs.full g hg).1, inside g hg⟩
  · intro h0
    obtain ⟨g, hg, e⟩ := mem_map.1 h0
    obtain ⟨p, g, rfl⟩ := exists_cons_of_ne_nil (runs.full g hg).1
    exact simple.2 p (perm.mem_iff.1 (mem_flatten.2 ⟨_, hg, mem_cons_self⟩)) e
  · rw [flat]
    exact ((perm.map _).nodup_iff).2 simple.1
  · rw [flat, forall_mem_map]
    exact fun p hp => (ops p hp).2
  · rw [zip_map', pairwise_map]
    refine runs.order.imp_of_mem fun {g l} hg hl h => ?_
    obtain ⟨p, hp, e⟩ := first g hg
    obtain ⟨q, hq, e'⟩ := first l hl
    change Tree.kind.ofFirst _ ++ ratCode _ < Tree.kind.ofFirst _ ++ ratCode _
    rw [← e, ← e']
    exact h p hp q hq
  · rw [forall_mem_map]
    intro g hg
    rw [forall_mem_map]
    exact fun p hp => (ops' g hg p hp).1

/-- The operands of a tree in the one spelling may stand in a sum. -/
theorem asSum_operands {t : Tree} (h : Spelled t) : Operands t.asSum.1 := by
  have self : t.isSum = false → Operands [(1, t)] := fun no p hp => by
    rw [mem_singleton.1 hp]; exact ⟨h, no⟩
  rcases t with _ | ⟨_ | _ | _ | _ | _, groups⟩
  · exact self rfl
  · obtain ⟨⟨-, -, -, -, no, -⟩, spelled⟩ := spelled_apply.1 h
    intro p hp
    obtain ⟨⟨q, g⟩, hg, hp⟩ := mem_flatMap.1 hp
    obtain ⟨t, ht, rfl⟩ := mem_map.1 hp
    exact ⟨spelled g (of_mem_zip hg).2 t ht, no t (mem_flatten.2 ⟨g, (of_mem_zip hg).2, ht⟩)⟩
  all_goals exact self rfl

/-- The groups of a sum in the one spelling, and what is known of them. -/
theorem sum_groups {t : Tree} (h : IsSpelling t) :
    ∃ groups c, t = sumOf groups c ∧ Runs sumKey sumRest groups ∧ Simple groups.flatten := by
  obtain ⟨sum, h⟩ := h
  rcases t with _ | ⟨⟨cs, c⟩ | _ | _ | _ | _, gs⟩ <;> simp [Tree.isSum] at sum
  obtain ⟨⟨full, len, zero, nodup, -, order⟩, spelled⟩ := spelled_apply.1 h
  have ne : ∀ g ∈ gs, g ≠ [] := fun g hg => (full g hg).1
  refine ⟨(cs.zip gs).map fun p => p.2.map (p.1, ·), c, ?_, ⟨?_, ?_⟩, ?_, ?_⟩
  · have e₁ : (cs.zip gs).map (fun p => groupCoef (p.2.map (p.1, ·))) = cs := by
      refine (map_congr_left fun p hp => ?_).trans (map_fst_zip len.le)
      obtain ⟨t, g, e⟩ := exists_cons_of_ne_nil (ne p.2 (of_mem_zip hp).2)
      rw [e]; rfl
    have e₂ : (cs.zip gs).map (fun p => (p.2.map (p.1, ·)).map Prod.snd) = gs := by
      refine (map_congr_left fun p _ => ?_).trans (map_snd_zip len.ge)
      rw [map_map]; exact map_id _
    rw [sumOf, map_map, map_map]
    exact congrArg₂ (fun a b => Tree.apply (.sum a c) b) e₁.symm e₂.symm
  · rw [forall_mem_map]
    intro p hp
    obtain ⟨ne, pw⟩ := full p.2 (of_mem_zip hp).2
    refine ⟨by simpa using ne, pairwise_map.2 (pw.imp fun {s t} h => ?_)⟩
    refine ⟨by rw [sumKey, sumKey, h.1], List.not_lt.1 fun lt => List.not_lt.2 h.2 ?_⟩
    rw [Tree.code, Tree.code, h.1]
    exact append_left_lt lt
  · refine pairwise_map.2 (order.imp_of_mem fun {p q} hp hq h a ha b hb => ?_)
    obtain ⟨s, hs, rfl⟩ := mem_map.1 ha
    obtain ⟨t, ht, rfl⟩ := mem_map.1 hb
    change Tree.kind.ofFirst _ ++ ratCode _ < Tree.kind.ofFirst _ ++ ratCode _ at h
    rw [ofFirst_eq (full _ (of_mem_zip hp).2).2 hs, ofFirst_eq (full _ (of_mem_zip hq).2).2 ht] at h
    exact h
  · have : (((cs.zip gs).map fun p => p.2.map (p.1, ·)).flatten).map Prod.snd = gs.flatten := by
      rw [map_flatten, map_map]
      refine congrArg flatten ((map_congr_left fun p _ => ?_).trans (map_snd_zip len.ge))
      exact (map_map ..).trans (map_id _)
    rw [this]; exact nodup
  · intro p hp e
    obtain ⟨g, hg, hp⟩ := mem_flatten.1 hp
    obtain ⟨q, hq, rfl⟩ := mem_map.1 hg
    obtain ⟨t, -, rfl⟩ := mem_map.1 hp
    exact zero (e ▸ (of_mem_zip hq).1)

/-- Only one sum in the one spelling has given coefficients and a given constant. -/
theorem ofSum_unique {t : Tree} (h : IsSpelling t) {l : List (ℚ × Tree)} (hl : Operands l) {c : ℚ}
    (e : coef l = t.linear) (e' : c = t.asSum.2) : Tree.ofSum l c = t := by
  have ops := asSum_operands h.2
  obtain ⟨groups, c', rfl, runs, simple⟩ := sum_groups h
  rw [asSum_sumOf runs] at e' ops
  rw [Tree.linear, asSum_sumOf runs] at e
  subst e'
  have perm := simple.perm (kept_simple l) (by rw [coef_kept, e])
  rw [ofSum_eq, sumGroups, split_of_runs (sumKey_ends (kept_operands hl)) (sumKey_injective (kept_operands hl))
    sameGroup_iff runs perm]

/-- **Two sums in the one spelling with the same coefficients and the same constant are one tree.** -/
theorem tree_ext {s t : Tree} (hs : IsSpelling s) (ht : IsSpelling t) (e : s.linear = t.linear)
    (e' : s.asSum.2 = t.asSum.2) : s = t :=
  (ofSum_unique hs (asSum_operands hs.2) rfl rfl).symm.trans (ofSum_unique ht (asSum_operands hs.2) e e')

/-! ### Sums and multiples -/

/-- A literal is the sum of no operand. -/
theorem lit_eq (q : ℚ) : Tree.lit q = Tree.ofSum [] q := by simp [Tree.ofSum, Tree.lit, sortBy]

/-- A literal is in the one spelling. -/
theorem lit_spelling (q : ℚ) : IsSpelling (.lit q) := lit_eq q ▸ ofSum_spelling (l := []) (by simp [Operands]) q

/-- A literal has no coefficient. -/
@[simp] theorem linear_lit (q : ℚ) : (Tree.lit q).linear = 0 := rfl

/-- A literal is its constant. -/
@[simp] theorem const_lit (q : ℚ) : (Tree.lit q).asSum.2 = q := rfl

/-- Two lists of operands are one list of operands. -/
theorem operands_append {l m : List (ℚ × Tree)} (hl : Operands l) (hm : Operands m) : Operands (l ++ m) :=
  fun p hp => (mem_append.1 hp).elim (hl p) (hm p)

/-- Scaled operands are operands. -/
theorem operands_scale {l : List (ℚ × Tree)} (h : Operands l) (q : ℚ) : Operands (l.map fun (p, u) => (q * p, u)) := by
  intro p hp
  obtain ⟨r, hr, rfl⟩ := mem_map.1 hp
  exact h r hr

section
variable {s t u : Tree}

/-- An added sum is in the one spelling. -/
theorem add_spelling (hs : IsSpelling s) (ht : IsSpelling t) : IsSpelling (s.add t) :=
  ofSum_spelling (operands_append (asSum_operands hs.2) (asSum_operands ht.2)) _

/-- Adding adds the coefficients. -/
theorem linear_add (hs : IsSpelling s) (ht : IsSpelling t) : (s.add t).linear = s.linear + t.linear :=
  (linear_ofSum (operands_append (asSum_operands hs.2) (asSum_operands ht.2)) _).trans (coef_append _ _)

/-- Adding adds the constants. -/
theorem const_add (hs : IsSpelling s) (ht : IsSpelling t) : (s.add t).asSum.2 = s.asSum.2 + t.asSum.2 :=
  const_ofSum (operands_append (asSum_operands hs.2) (asSum_operands ht.2)) _

/-- A scaled sum is in the one spelling. -/
theorem scale_spelling (q : ℚ) (ht : IsSpelling t) : IsSpelling (t.scale q) :=
  ofSum_spelling (operands_scale (asSum_operands ht.2) q) _

/-- Scaling scales the coefficients. -/
theorem linear_scale (q : ℚ) (ht : IsSpelling t) : (t.scale q).linear = q • t.linear :=
  (linear_ofSum (operands_scale (asSum_operands ht.2) q) _).trans (coef_scale _ _)

/-- Scaling scales the constant. -/
theorem const_scale (q : ℚ) (ht : IsSpelling t) : (t.scale q).asSum.2 = q * t.asSum.2 :=
  const_ofSum (operands_scale (asSum_operands ht.2) q) _

/-- One operand taken once is a sum of one operand. -/
theorem once_eq (t : Tree) : t.once = Tree.ofSum [(1, t)] 0 := by
  simp [Tree.ofSum, Tree.once, sortBy, splitBy, splitBy.loop]

/-- One operand alone may stand in a sum. -/
theorem once_operands (ht : Spelled t) (no : t.isSum = false) : Operands [((1 : ℚ), t)] := by
  intro p hp; rw [mem_singleton.1 hp]; exact ⟨ht, no⟩

/-- One operand taken once is in the one spelling. -/
theorem once_spelling (ht : Spelled t) (no : t.isSum = false) : IsSpelling t.once :=
  once_eq t ▸ ofSum_spelling (once_operands ht no) 0

/-- One operand taken once has the coefficient `1`. -/
@[simp] theorem linear_once (t : Tree) : t.once.linear = Finsupp.single t 1 := by
  simp [Tree.linear, Tree.once, Tree.asSum]

/-- One operand taken once has no constant. -/
@[simp] theorem const_once (t : Tree) : t.once.asSum.2 = 0 := rfl

/-- Scaling twice multiplies the scales. -/
theorem scale_scale (p q : ℚ) (ht : IsSpelling t) : (t.scale q).scale p = t.scale (p * q) := by
  have h := scale_spelling q ht
  refine tree_ext (scale_spelling p h) (scale_spelling _ ht) ?_ ?_
  · rw [linear_scale p h, linear_scale q ht, linear_scale _ ht, smul_smul]
  · rw [const_scale p h, const_scale q ht, const_scale _ ht, mul_assoc]

/-- Scaling by `1` changes nothing. -/
theorem one_scale (ht : IsSpelling t) : t.scale 1 = t := by
  refine tree_ext (scale_spelling 1 ht) ht ?_ ?_
  · rw [linear_scale 1 ht, one_smul]
  · rw [const_scale 1 ht, one_mul]

/-- Scaling by `0` leaves the literal `0`. -/
theorem zero_scale (ht : IsSpelling t) : t.scale 0 = .lit 0 := by
  refine tree_ext (scale_spelling 0 ht) (lit_spelling 0) ?_ ?_
  · rw [linear_scale 0 ht, zero_smul, linear_lit]
  · rw [const_scale 0 ht, zero_mul, const_lit]

/-- A scaled literal is the product. -/
theorem scale_lit (p q : ℚ) : (Tree.lit q).scale p = .lit (p * q) := (lit_eq _).symm

end

/-! ### Literals, single operands and the leading coefficient -/

/-- A literal is read back. -/
@[simp] theorem literal?_lit (q : ℚ) : (Tree.lit q).literal? = some q := rfl

/-- A tree that reads as a literal is one. -/
theorem eq_lit {t : Tree} {q : ℚ} (h : t.literal? = some q) : t = .lit q := by
  unfold Tree.literal? at h
  split at h
  · rw [Tree.lit, Option.some.inj h]
  · simp at h

/-- A sum is a literal exactly when it has no operand. -/
theorem literal?_eq_none {t : Tree} (h : IsSpelling t) : t.literal? = none ↔ t.linear ≠ 0 := by
  constructor
  · intro none zero
    have : t = .lit t.asSum.2 := tree_ext h (lit_spelling _) (by simp [zero]) rfl
    rw [this] at none
    simp at none
  · intro ne
    rw [Option.eq_none_iff_forall_ne_some]
    exact fun q e => ne (by rw [eq_lit e, linear_lit])

/-- The one operand is read back. -/
@[simp] theorem once?_once (t : Tree) : t.once.once? = some t := by simp [Tree.once, Tree.once?]

/-- A tree that reads as one operand is that operand taken once. -/
theorem eq_once {t u : Tree} (h : t.once? = some u) : t = u.once := by
  unfold Tree.once? at h
  split at h
  · split at h
    · rename_i e
      rw [Tree.once, e.1, e.2, Option.some.inj h]
    · simp at h
  · simp at h

/-- One operand is no literal. -/
theorem literal?_once (t : Tree) : t.once.literal? = none := rfl

/-- The one operand of a sum in the one spelling is in it too. -/
theorem spelled_of_once {t : Tree} (h : IsSpelling t.once) : Spelled t ∧ t.isSum = false :=
  asSum_operands h.2 (1, t) (by simp [Tree.once, Tree.asSum])

/-- The operands of a sum in the one spelling are simple. -/
theorem asSum_simple {t : Tree} (h : IsSpelling t) : Simple t.asSum.1 := by
  obtain ⟨groups, c, rfl, runs, simple⟩ := sum_groups h
  rw [asSum_sumOf runs]; exact simple

/-- A tree with a coefficient that is not zero is an operand. -/
theorem mem_asSum {t : Tree} (h : IsSpelling t) {u : Tree} (ne : t.linear u ≠ 0) : (t.linear u, u) ∈ t.asSum.1 :=
  ((asSum_simple h).mem_iff _).2 ⟨rfl, ne⟩

/-- The leading coefficient is that of the operand with the first code. -/
theorem exists_leading {t : Tree} (h : IsSpelling t) (no : t.literal? = none) :
    ∃ u, t.linear u ≠ 0 ∧ t.leading = t.linear u ∧ ∀ v, t.linear v ≠ 0 → u.code ≤ v.code := by
  have perm := sortBy_perm (fun p : ℚ × Tree => p.2.code) t.asSum.1
  have sorted := sortBy_sorted (fun p : ℚ × Tree => p.2.code) t.asSum.1
  rcases e : sortBy (fun p : ℚ × Tree => p.2.code) t.asSum.1 with _ | ⟨p, l⟩
  · rw [e] at perm
    exact absurd (by rw [Tree.linear, perm.symm.eq_nil, coef_nil]) ((literal?_eq_none h).1 no)
  · rw [e] at perm sorted
    have hp := ((asSum_simple h).mem_iff p).1 (perm.mem_iff.1 mem_cons_self)
    refine ⟨p.2, by rw [Tree.linear, hp.1]; exact hp.2, by rw [Tree.leading, e, Tree.linear, hp.1]; rfl, fun v ne => ?_⟩
    rcases mem_cons.1 (perm.mem_iff.2 (mem_asSum h ne)) with e | hv
    · rw [← e]; exact List.le_refl _
    · exact (pairwise_cons.1 sorted).1 _ hv

/-- The leading coefficient is not zero. -/
theorem leading_ne_zero {t : Tree} (h : IsSpelling t) (no : t.literal? = none) : t.leading ≠ 0 := by
  obtain ⟨u, ne, e, -⟩ := exists_leading h no
  rw [e]; exact ne

section
variable {t : Tree} {a : ℚ}

/-- A multiple of a sum with operands has operands. -/
theorem literal?_scale (h : IsSpelling t) (no : t.literal? = none) (ha : a ≠ 0) : (t.scale a).literal? = none := by
  rw [literal?_eq_none (scale_spelling a h), linear_scale a h]
  exact smul_ne_zero ha ((literal?_eq_none h).1 no)

/-- Scaling keeps the first operand first. -/
theorem leading_scale (h : IsSpelling t) (no : t.literal? = none) (ha : a ≠ 0) :
    (t.scale a).leading = a * t.leading := by
  have h' := scale_spelling a h
  obtain ⟨u, ne, e, first⟩ := exists_leading h no
  obtain ⟨v, ne', e', first'⟩ := exists_leading h' (literal?_scale h no ha)
  simp only [linear_scale a h, smul_apply, smul_eq_mul, mul_ne_zero_iff, ne_eq, ha, not_false_eq_true,
    true_and] at ne' e' first'
  have : u = v := code_injective (asSum_operands h.2 _ (mem_asSum h ne)).1 (asSum_operands h.2 _ (mem_asSum h ne')).1
    (List.le_antisymm (first v ne') (first' u ne))
  rw [e', e, this]

/-- One operand taken once has the leading coefficient `1`. -/
theorem leading_once (h : IsSpelling t.once) : t.once.leading = 1 := by
  obtain ⟨u, ne, e, -⟩ := exists_leading h (literal?_once t)
  rw [linear_once] at ne e
  rw [e]
  by_cases h : u = t
  · simp [h]
  · exact absurd (Finsupp.single_eq_of_ne h) ne

end

/-! ### Groups of like operands -/

/-- What the one spelling asks of groups that stand by their kinds alone. -/
theorem runs_iff {groups : List (List Tree)} : Runs Tree.kind Tree.ints groups ↔
    (∀ g ∈ groups, g ≠ [] ∧ g.Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code) ∧
      groups.Pairwise fun g l => Tree.kind.ofFirst g < Tree.kind.ofFirst l := by
  have same : ∀ s t : Tree, (s.kind = t.kind ∧ s.ints ≤ t.ints) ↔ (s.kind = t.kind ∧ s.code ≤ t.code) := by
    refine fun s t => and_congr_right fun e => ?_
    rw [Tree.code, Tree.code, e]
    exact ⟨append_left_le, fun le => List.not_lt.1 fun lt => List.not_lt.2 le (append_left_lt lt)⟩
  constructor
  · intro runs
    have full : ∀ g ∈ groups, g ≠ [] ∧ g.Pairwise fun s t => s.kind = t.kind ∧ s.code ≤ t.code := by
      simpa only [same] using runs.full
    refine ⟨full, runs.order.imp_of_mem fun {g l} hg hl h => ?_⟩
    obtain ⟨s, hs⟩ := exists_mem_of_ne_nil _ (full g hg).1
    obtain ⟨t, ht⟩ := exists_mem_of_ne_nil _ (full l hl).1
    rw [ofFirst_eq (full g hg).2 hs, ofFirst_eq (full l hl).2 ht]
    exact h s hs t ht
  · rintro ⟨full, order⟩
    refine ⟨by simpa only [same] using full, order.imp_of_mem fun {g l} hg hl h s hs t ht => ?_⟩
    rwa [← ofFirst_eq (full g hg).2 hs, ← ofFirst_eq (full l hl).2 ht]

/-- Grouping moves operands and loses none. -/
theorem grouped_perm (l : List Tree) : (grouped l).flatten.Perm l := by
  rw [grouped, flatten_splitBy]; exact sortBy_perm _ _

/-- No kind runs on into another. -/
theorem kind_ends {l : List Tree} (h : ∀ t ∈ l, Spelled t) : SelfEnding Tree.kind l :=
  fun s hs t ht x y e => (kind_append s (h s hs) t (h t ht) x y e).1

/-- Grouped operands are runs. -/
theorem grouped_runs {l : List Tree} (h : ∀ t ∈ l, Spelled t) : Runs Tree.kind Tree.ints (grouped l) :=
  runs_of_split (kind_ends h) (by simp)

/-- Operands have one grouping. -/
theorem grouped_unique {l : List Tree} {groups : List (List Tree)} (h : ∀ t ∈ l, Spelled t)
    (runs : Runs Tree.kind Tree.ints groups) (perm : groups.flatten.Perm l) : grouped l = groups :=
  split_of_runs (kind_ends h) (fun s hs t ht => code_injective (h s hs) (h t ht)) (by simp) runs perm

/-- Operands in another order have the same grouping. -/
theorem grouped_congr {l m : List Tree} (h : ∀ t ∈ l, Spelled t) (perm : l.Perm m) : grouped l = grouped m :=
  grouped_unique h (grouped_runs fun t ht => h t (perm.mem_iff.2 ht)) ((grouped_perm m).trans perm.symm)

/-! ### Products

A sum is a scale times factors. Multiplying multiplies the scales and joins the factors. -/

/-- The factors a sum with leading coefficient `1` is made of. -/
def _root_.NormalForm.Tree.factors (t : Tree) : List Tree :=
  match t.once? with
  | some (Tree.apply .product groups) => groups.flatten
  | _ => [t]

/-- The factors of a sum are those it has once its leading coefficient is `1`. -/
theorem asProduct_eq (t : Tree) : t.asProduct = (t.leading, (t.scale t.leading⁻¹).factors) := by
  unfold Tree.asProduct Tree.factors
  dsimp only
  split <;> simp_all

/-- What may stand in a product: a sum that is no literal, no product and no multiple. -/
def IsFactor (t : Tree) : Prop := IsSpelling t ∧ t.literal? = none ∧ t.asProduct = (1, [t])

/-- The product of factors. -/
def ofFactors : List Tree → Tree
  | [] => .lit 1
  | [t] => t
  | l => .once (.apply .product (grouped l))

/-- Two factors or more are one product. -/
theorem ofFactors_many {l : List Tree} (h : 2 ≤ l.length) : ofFactors l = .once (.apply .product (grouped l)) := by
  match l with
  | [] | [_] => simp at h
  | _ :: _ :: _ => rfl

/-- A product of factors is in the one spelling. -/
theorem product_spelled {l : List Tree} (h : ∀ t ∈ l, IsFactor t) (two : 2 ≤ l.length) :
    Spelled (.apply .product (grouped l)) := by
  have perm := grouped_perm l
  have runs := runs_iff.1 (grouped_runs fun t ht => (h t ht).1.2)
  have all : ∀ t ∈ (grouped l).flatten, IsFactor t := fun t ht => h t (perm.mem_iff.1 ht)
  exact spelled_apply.2 ⟨⟨runs.1, perm.length_eq ▸ two, runs.2, fun t ht => ⟨(all t ht).1.1, (all t ht).2⟩⟩,
    fun g hg t ht => (all t (mem_flatten.2 ⟨g, hg, ht⟩)).1.2⟩

/-- So is a product of any number of factors, as a sum. -/
theorem ofFactors_spelling {l : List Tree} (h : ∀ t ∈ l, IsFactor t) : IsSpelling (ofFactors l) := by
  match l with
  | [] => exact lit_spelling 1
  | [t] => exact (h t mem_cons_self).1
  | s :: t :: l => exact once_spelling (product_spelled h (by simp)) rfl

/-- The order of the factors does not matter. -/
theorem ofFactors_perm {l m : List Tree} (h : ∀ t ∈ l, IsFactor t) (perm : l.Perm m) : ofFactors l = ofFactors m := by
  by_cases two : 2 ≤ l.length
  · rw [ofFactors_many two, ofFactors_many (perm.length_eq ▸ two), grouped_congr (fun t ht => (h t ht).1.2) perm]
  · match l with
    | [] => rw [perm.symm.eq_nil]
    | [t] => rw [perm.symm.eq_singleton]
    | _ :: _ :: _ => simp at two

/-- The product of factors is a sum with those factors and the scale `1`. -/
theorem asProduct_ofFactors {l : List Tree} (h : ∀ t ∈ l, IsFactor t) (ne : l ≠ []) :
    (ofFactors l).literal? = none ∧ (ofFactors l).leading = 1 ∧
      ((ofFactors l).scale (ofFactors l).leading⁻¹).factors.Perm l := by
  have good := ofFactors_spelling h
  match l with
  | [] => exact absurd rfl ne
  | [t] =>
    obtain ⟨-, no, e⟩ := h t mem_cons_self
    rw [asProduct_eq, Prod.mk.injEq] at e
    exact ⟨no, e.1, by rw [ofFactors, e.2]⟩
  | s :: t :: l =>
    have one := leading_once good
    refine ⟨rfl, one, ?_⟩
    rw [ofFactors_many (by simp)] at good ⊢
    rw [leading_once good, inv_one, one_scale good, Tree.factors, once?_once]
    exact grouped_perm _

/-- Every sum in the one spelling is a scale times factors. A literal has none. -/
theorem exists_factors {t : Tree} (h : IsSpelling t) :
    ∃ a l, (∀ f ∈ l, IsFactor f) ∧ t = (ofFactors l).scale a := by
  rcases no : t.literal? with _ | q
  swap
  · exact ⟨q, [], by simp, by rw [eq_lit no, ofFactors, scale_lit, mul_one]⟩
  have ne := leading_ne_zero h no
  have hf := scale_spelling t.leading⁻¹ h
  have nof := literal?_scale h no (inv_ne_zero ne)
  have lead : (t.scale t.leading⁻¹).leading = 1 := by rw [leading_scale h no (inv_ne_zero ne), inv_mul_cancel₀ ne]
  have back : t = (t.scale t.leading⁻¹).scale t.leading := by rw [scale_scale _ _ h, mul_inv_cancel₀ ne, one_scale h]
  generalize t.scale t.leading⁻¹ = f at hf nof lead back
  by_cases product : ∃ groups, f.once? = some (.apply .product groups)
  · obtain ⟨groups, e⟩ := product
    rw [eq_once e] at hf back
    obtain ⟨head, spelled⟩ := spelled_apply.1 (spelled_of_once hf).1
    obtain ⟨full, two, order, factor⟩ := head
    have all : ∀ f ∈ groups.flatten, IsFactor f := fun f hf => by
      obtain ⟨g, hg, hf'⟩ := mem_flatten.1 hf
      exact ⟨⟨(factor f hf).1, spelled g hg f hf'⟩, (factor f hf).2⟩
    refine ⟨t.leading, groups.flatten, all, ?_⟩
    rw [ofFactors_many two, grouped_unique (fun t ht => (all t ht).1.2) (runs_iff.2 ⟨full, order⟩) (Perm.refl _)]
    exact back
  · refine ⟨t.leading, [f], ?_, back⟩
    rw [forall_mem_singleton]
    refine ⟨hf, nof, ?_⟩
    rw [asProduct_eq, lead, inv_one, one_scale hf, Tree.factors]
    split
    · exact absurd ⟨_, ‹_›⟩ product
    · rfl

/-- **Multiplying multiplies the scales and joins the factors.** -/
theorem mul_factors {l m : List Tree} (hl : ∀ f ∈ l, IsFactor f) (hm : ∀ f ∈ m, IsFactor f) (a b : ℚ) :
    ((ofFactors l).scale a).mul ((ofFactors m).scale b) = (ofFactors (l ++ m)).scale (a * b) := by
  have gl := ofFactors_spelling hl
  have gm := ofFactors_spelling hm
  have hlm : ∀ f ∈ l ++ m, IsFactor f := fun f hf => (mem_append.1 hf).elim (hl f) (hm f)
  have glm := ofFactors_spelling hlm
  have left : ∀ (s t : Tree) (q : ℚ), s.literal? = some q → s.mul t = t.scale q := fun s t q e => by
    simp [Tree.mul, e]
  have right : ∀ (s t : Tree) (q : ℚ), s.literal? = none → t.literal? = some q → s.mul t = s.scale q :=
    fun s t q e e' => by simp [Tree.mul, e, e']
  -- a literal on the left
  by_cases ha : a = 0
  · rw [ha, zero_scale gl, left _ _ 0 rfl, scale_scale _ _ gm, zero_mul, zero_scale gm, zero_scale glm]
  rcases eq_or_ne l [] with rfl | nl
  · rw [ofFactors, scale_lit, left _ _ (a * 1) rfl, scale_scale _ _ gm, mul_one, nil_append]
  obtain ⟨no, lead, perm⟩ := asProduct_ofFactors hl nl
  have no' := literal?_scale gl no ha
  -- a literal on the right
  by_cases hb : b = 0
  · rw [hb, zero_scale gm, right _ _ 0 no' rfl, scale_scale _ _ gl, zero_mul, mul_zero, zero_scale gl, zero_scale glm]
  rcases eq_or_ne m [] with rfl | nm
  · rw [ofFactors, scale_lit, right _ _ (b * 1) no' rfl, scale_scale _ _ gl, mul_one, append_nil, mul_comm]
  obtain ⟨no₂, lead₂, perm₂⟩ := asProduct_ofFactors hm nm
  have no₂' := literal?_scale gm no₂ hb
  -- none
  have parts : ∀ {t : Tree} {a : ℚ}, IsSpelling t → t.literal? = none → a ≠ 0 →
      (t.scale a).asProduct = (a * t.leading, (t.scale t.leading⁻¹).factors) := by
    intro t a h no ha
    rw [asProduct_eq, leading_scale h no ha, scale_scale _ _ h, mul_inv_rev, mul_assoc, inv_mul_cancel₀ ha, mul_one]
  have two : 2 ≤ (l ++ m).length := by
    have := length_pos_iff.2 nl
    have := length_pos_iff.2 nm
    rw [length_append]; omega
  simp only [Tree.mul, no', no₂']
  rw [parts gl no ha, parts gm no₂ hb, lead, lead₂, mul_one, mul_one, ofFactors_many two,
    grouped_congr (fun t ht => (hlm t ht).1.2) (perm.append perm₂).symm, lead, lead₂]

/-! ### Maximums

A maximum is its largest literal and its other operands. -/

/-- The literals among the operands of a maximum. -/
def literals (l : List Tree) : List ℚ := l.filterMap Tree.literal?

/-- The operands of a maximum that are no literal. -/
def others (l : List Tree) : List Tree := l.filter (·.literal?.isNone)

/-- The operands a maximum keeps: the largest literal, if there is one, and the others, each once. -/
def topOperands (l : List Tree) : List Tree := (literals l).max?.toList.map .lit ++ (others l).dedup

/-- The maximum of operands that are kept. -/
def ofOperands : List Tree → Tree
  | [t] => t
  | l => .once (.apply .maximum (grouped l))

/-- Two operands or more are one maximum. -/
theorem ofOperands_many {l : List Tree} (h : 2 ≤ l.length) : ofOperands l = .once (.apply .maximum (grouped l)) := by
  match l with
  | [] | [_] => simp at h
  | _ :: _ :: _ => rfl

/-- The order of the operands does not matter. -/
theorem ofOperands_perm {l m : List Tree} (h : ∀ t ∈ l, Spelled t) (perm : l.Perm m) : ofOperands l = ofOperands m := by
  match l with
  | [] => rw [perm.symm.eq_nil]
  | [t] => rw [perm.symm.eq_singleton]
  | _ :: _ :: _ => rw [ofOperands_many (by simp), ofOperands_many (perm.length_eq ▸ by simp), grouped_congr h perm]

/-- What may stand in a maximum: a sum that is no maximum. -/
def InMaximum (t : Tree) : Prop := IsSpelling t ∧ t.asMaximum = [t]

/-- A maximum is that of the operands it keeps. -/
theorem maximum_eq (l : List Tree) : Tree.maximum l = ofOperands (topOperands l) := by
  unfold Tree.maximum topOperands literals others
  dsimp only
  generalize (l.filter (·.literal?.isNone)).dedup = o
  rcases l.filterMap Tree.literal? with _ | ⟨q, rest⟩ <;> rcases o with _ | ⟨t, _ | ⟨u, o⟩⟩ <;>
    simp [max?_cons', ofOperands, -max?_cons]

/-- The largest literal asks only which literals there are. -/
theorem max?_congr {l m : List ℚ} (h : ∀ q, q ∈ l ↔ q ∈ m) : l.max? = m.max? := by
  have half : ∀ {l m : List ℚ}, (∀ q, q ∈ l ↔ q ∈ m) → ∀ q, l.max? = some q → m.max? = some q := by
    intro l m h q e
    rw [max?_eq_some_iff] at e ⊢
    exact ⟨(h q).1 e.1, fun b hb => e.2 b ((h b).2 hb)⟩
  exact Option.ext fun q => ⟨half h q, half (fun q => (h q).symm) q⟩

/-- The largest literal of two lists asks only for the largest of the first. -/
theorem max?_append_congr {l l' : List ℚ} (m : List ℚ) (h : l.max? = l'.max?) : (l ++ m).max? = (l' ++ m).max? := by
  rcases l with _ | ⟨p, l⟩ <;> rcases l' with _ | ⟨q, l'⟩ <;> simp_all [max?_cons', foldl_append, -max?_cons]

/-- The operands kept have one spelling where all have. -/
theorem topOperands_spelled {l : List Tree} (h : ∀ t ∈ l, Spelled t) : ∀ t ∈ topOperands l, Spelled t := by
  intro t ht
  rcases mem_append.1 ht with ht | ht
  · obtain ⟨q, -, rfl⟩ := mem_map.1 ht; exact (lit_spelling q).2
  · exact h t (mem_filter.1 (mem_dedup.1 ht)).1

/-- A maximum asks only for the largest literal and which others there are. -/
theorem maximum_congr {l m : List Tree} (h : ∀ t ∈ l, Spelled t) (lits : (literals l).max? = (literals m).max?)
    (rest : ∀ t, t ∈ others l ↔ t ∈ others m) : Tree.maximum l = Tree.maximum m := by
  rw [maximum_eq, maximum_eq]
  refine ofOperands_perm (topOperands_spelled h) ?_
  rw [topOperands, topOperands, lits]
  refine Perm.append_left _ ((perm_ext_iff_of_nodup (nodup_dedup _) (nodup_dedup _)).2 fun t => ?_)
  rw [mem_dedup, mem_dedup, rest]

/-- A maximum asks only which operands there are: not for their order, nor how often one stands. -/
theorem maximum_same {l m : List Tree} (h : ∀ t ∈ l, Spelled t) (same : ∀ t, t ∈ l ↔ t ∈ m) :
    Tree.maximum l = Tree.maximum m :=
  maximum_congr h (max?_congr fun q => by simp only [literals, mem_filterMap, same])
    fun t => by simp only [others, mem_filter, same]

/-- The order of the operands of a maximum does not matter. -/
theorem maximum_perm {l m : List Tree} (h : ∀ t ∈ l, Spelled t) (perm : l.Perm m) :
    Tree.maximum l = Tree.maximum m := maximum_same h fun _ => perm.mem_iff

/-- A literal may stand in a maximum. -/
theorem lit_inMaximum (q : ℚ) : InMaximum (.lit q) := ⟨lit_spelling q, rfl⟩

/-- The operands kept may stand in a maximum. -/
theorem topOperands_inMaximum {l : List Tree} (h : ∀ t ∈ l, InMaximum t) : ∀ t ∈ topOperands l, InMaximum t := by
  intro t ht
  rcases mem_append.1 ht with ht | ht
  · obtain ⟨q, -, rfl⟩ := mem_map.1 ht; exact lit_inMaximum q
  · exact h t (mem_filter.1 (mem_dedup.1 ht)).1

/-- The operands kept have the same largest literal and the same others. -/
theorem topOperands_parts (l : List Tree) :
    literals (topOperands l) = (literals l).max?.toList ∧ others (topOperands l) = (others l).dedup := by
  have e₁ : ∀ o : Option ℚ, literals (o.toList.map .lit) = o.toList := by rintro (_ | q) <;> rfl
  have e₂ : ∀ o : Option ℚ, others (o.toList.map .lit) = [] := by rintro (_ | q) <;> rfl
  have none : ∀ t ∈ (others l).dedup, t.literal? = none := fun t ht => by
    simpa using (mem_filter.1 (mem_dedup.1 ht)).2
  constructor
  · rw [topOperands, literals, filterMap_append]
    exact (congrArg₂ _ (e₁ _) (filterMap_eq_nil_iff.2 none)).trans (append_nil _)
  · rw [topOperands, others, filter_append]
    refine (congrArg₂ _ (e₂ _) ?_).trans (nil_append _)
    exact filter_eq_self.2 fun t ht => by simp [none t ht]

/-- No operand is kept twice. -/
theorem topOperands_nodup (l : List Tree) : (topOperands l).Nodup := by
  refine nodup_append.2 ⟨by rcases (literals l).max? with _ | q <;> simp, nodup_dedup _, ?_⟩
  rintro s hs t ht rfl
  obtain ⟨q, -, rfl⟩ := mem_map.1 hs
  simpa using (mem_filter.1 (mem_dedup.1 ht)).2

/-- The operands a maximum brings to another are those it keeps. -/
theorem asMaximum_maximum {l : List Tree} (h : ∀ t ∈ l, InMaximum t) :
    (Tree.maximum l).asMaximum.Perm (topOperands l) := by
  have top := topOperands_inMaximum h
  rw [maximum_eq]
  match topOperands l, top with
  | [], _ => simp [ofOperands, grouped, sortBy, Tree.asMaximum]
  | [t], top => rw [ofOperands, (top t mem_cons_self).2]
  | s :: t :: k, _ =>
    rw [ofOperands_many (by simp), Tree.asMaximum, once?_once]
    exact grouped_perm _

/-- **A maximum inside a maximum is its operands.** -/
theorem maximum_flat {l m : List Tree} (hl : ∀ t ∈ l, InMaximum t) (hm : ∀ t ∈ m, InMaximum t) :
    Tree.maximum ((Tree.maximum l).asMaximum ++ m) = Tree.maximum (l ++ m) := by
  have perm := asMaximum_maximum hl
  have ok : ∀ t ∈ (Tree.maximum l).asMaximum ++ m, Spelled t := fun t ht =>
    (mem_append.1 ht).elim (fun ht => (topOperands_inMaximum hl t (perm.mem_iff.1 ht)).1.2) fun ht => (hm t ht).1.2
  rw [maximum_perm ok (perm.append_right m)]
  obtain ⟨lits, rest⟩ := topOperands_parts l
  refine maximum_congr (fun t ht => ok t ((perm.append_right m).mem_iff.2 ht)) ?_ ?_
  · rw [literals, literals, filterMap_append, filterMap_append]
    refine max?_append_congr _ ?_
    change (literals (topOperands l)).max? = (literals l).max?
    rw [lits]
    rcases (literals l).max? with _ | q <;> rfl
  · intro t
    rw [others, others, filter_append, filter_append, mem_append, mem_append]
    change (t ∈ others (topOperands l) ∨ _) ↔ _
    rw [rest, mem_dedup]; rfl

/-- The maximum of at least one operand is in the one spelling. -/
theorem maximum_spelling {l : List Tree} (h : ∀ t ∈ l, InMaximum t) (ne : l ≠ []) : IsSpelling (Tree.maximum l) := by
  have top := topOperands_inMaximum h
  have lits : (literals (topOperands l)).length ≤ 1 := by
    rw [(topOperands_parts l).1]; rcases (literals l).max? with _ | q <;> simp
  have nodup := topOperands_nodup l
  have some_ : topOperands l ≠ [] := by
    intro none
    obtain ⟨t, ht⟩ := exists_mem_of_ne_nil _ ne
    obtain ⟨lit, rest⟩ := append_eq_nil_iff.1 none
    rcases e : t.literal? with _ | q
    · have : t ∈ (others l).dedup := mem_dedup.2 (mem_filter.2 ⟨ht, by simp [e]⟩)
      simp [rest] at this
    · have : q ∈ literals l := mem_filterMap.2 ⟨t, ht, e⟩
      rcases e' : (literals l).max? with _ | p
      · rw [max?_eq_none_iff] at e'; simp [e'] at this
      · simp [e'] at lit
  rw [maximum_eq]
  generalize topOperands l = k at top lits nodup some_
  match k with
  | [] => exact absurd rfl some_
  | [t] => exact (top t mem_cons_self).1
  | s :: t :: k =>
    rw [ofOperands_many (by simp)]
    have perm := grouped_perm (s :: t :: k)
    have runs := runs_iff.1 (grouped_runs fun t ht => (top t ht).1.2)
    have all : ∀ u ∈ (grouped (s :: t :: k)).flatten, InMaximum u := fun u hu => top u (perm.mem_iff.1 hu)
    exact once_spelling (spelled_apply.2 ⟨⟨runs.1, perm.length_eq ▸ by simp, runs.2, perm.nodup_iff.2 nodup,
      fun t ht => ⟨(all t ht).1.1, (all t ht).2⟩, (perm.filterMap _).length_eq ▸ lits⟩,
      fun g hg t ht => (all t (mem_flatten.2 ⟨g, hg, ht⟩)).1.2⟩) rfl

/-- The literals and the others are all the operands. -/
theorem literals_others (l : List Tree) : ((literals l).map Tree.lit ++ others l).Perm l := by
  unfold literals others
  induction l with
  | nil => rfl
  | cons t l ih =>
    rcases e : t.literal? with _ | q
    · simp only [filterMap_cons, filter_cons, e, Option.isNone_none, ite_true]
      exact perm_middle.trans (ih.cons _)
    · simp only [filterMap_cons, filter_cons, e, Option.isNone_some, map_cons, cons_append]
      exact eq_lit e ▸ ih.cons _

/-- The operands of a maximum in the one spelling are all kept. -/
theorem maximum_flatten {groups : List (List Tree)} (h : Spelled (.apply .maximum groups)) :
    Tree.maximum groups.flatten = .once (.apply .maximum groups) := by
  obtain ⟨⟨full, two, order, nodup, -, one⟩, inside⟩ := spelled_apply.1 h
  have spelled : ∀ t ∈ groups.flatten, Spelled t := fun t ht => by
    obtain ⟨g, hg, ht⟩ := mem_flatten.1 ht
    exact inside g hg t ht
  have keep : (topOperands groups.flatten).Perm groups.flatten := by
    refine Perm.trans ?_ (literals_others groups.flatten)
    have once : (others groups.flatten).dedup = others groups.flatten := (nodup.filter _).dedup
    rw [topOperands, once]
    refine Perm.append_right _ (Perm.of_eq (congrArg _ ?_))
    change (literals groups.flatten).length ≤ 1 at one
    match literals groups.flatten, one with
    | [], _ => rfl
    | [q], _ => rfl
  rw [maximum_eq, ofOperands_many (keep.length_eq ▸ two),
    grouped_unique (fun t ht => spelled t (keep.mem_iff.1 ht)) (runs_iff.2 ⟨full, order⟩) keep.symm]

/-- A sum brings at least one operand to a maximum, and none is a maximum. -/
theorem asMaximum_operands {t : Tree} (h : IsSpelling t) : t.asMaximum ≠ [] ∧ ∀ u ∈ t.asMaximum, InMaximum u := by
  by_cases maximum : ∃ groups, t.once? = some (.apply .maximum groups)
  · obtain ⟨groups, e⟩ := maximum
    rw [eq_once e] at h
    obtain ⟨⟨-, two, -, -, all, -⟩, spelled⟩ := spelled_apply.1 (spelled_of_once h).1
    have e' : t.asMaximum = groups.flatten := by simp [Tree.asMaximum, e]
    rw [e']
    refine ⟨by rintro none; simp [none] at two, fun u hu => ?_⟩
    obtain ⟨g, hg, hu'⟩ := mem_flatten.1 hu
    exact ⟨⟨(all u hu).1, spelled g hg u hu'⟩, (all u hu).2⟩
  · have e : t.asMaximum = [t] := by
      unfold Tree.asMaximum
      split
      · exact absurd ⟨_, ‹_›⟩ maximum
      · rfl
    rw [e]
    exact ⟨by simp, fun u hu => by rw [mem_singleton.1 hu]; exact ⟨h, e⟩⟩

/-- A sum is the maximum of what it brings to one. -/
theorem maximum_asMaximum {t : Tree} (h : IsSpelling t) : Tree.maximum t.asMaximum = t := by
  unfold Tree.asMaximum
  split
  · rename_i groups e
    rw [eq_once e] at h
    rw [maximum_flatten (spelled_of_once h).1, eq_once e]
  · rcases e : t.literal? with _ | q
    · simp [Tree.maximum, e]
    · rw [eq_lit e]; rfl

/-! ### Quotients and functions -/

/-- A divisor that is computed is a literal, and not zero. -/
theorem eq_divisor {s t : Tree} {q : ℚ} (h : s.divisor? t = some q) : t = .lit q ∧ q ≠ 0 ∧
    (s.literal?.isSome ∨ ExactReciprocal q) := by
  obtain ⟨e, holds⟩ := Option.filter_eq_some_iff.1 h
  exact ⟨eq_lit e, by simpa using holds⟩

/-- An exact reciprocal is of a number that is not zero. -/
theorem exact_ne_zero {q : ℚ} (h : ExactReciprocal q) : q ≠ 0 := by
  rintro rfl
  obtain ⟨k, -, h⟩ := h
  have := pow_ne_zero k (two_ne_zero : (2 : ℚ) ≠ 0)
  simp_all

/-- A quotient that is computed is a multiple. -/
theorem divide_lit {s : Tree} {q : ℚ} (ne : q ≠ 0) (h : s.literal?.isSome ∨ ExactReciprocal q) :
    s.divide (.lit q) = s.scale q⁻¹ := by
  have e : s.divisor? (.lit q) = some q := Option.filter_eq_some_iff.2 ⟨rfl, by simpa using ⟨ne, h⟩⟩
  rw [Tree.divide, e]
  split
  · rename_i zero; rw [zero, scale_lit, mul_zero]
  · rfl

/-- A quotient is in the one spelling. -/
theorem divide_spelling {s t : Tree} (hs : IsSpelling s) (ht : IsSpelling t) : IsSpelling (s.divide t) := by
  unfold Tree.divide
  split
  · exact lit_spelling 0
  · rename_i ne
    split
    · exact scale_spelling _ hs
    · rename_i no
      exact once_spelling (spelled_apply.2 ⟨⟨by simp, hs.1, ht.1, ne, no⟩, by simpa using ⟨hs.2, ht.2⟩⟩) rfl

/-- A function of a sum is in the one spelling. -/
theorem function_spelling (f : Function) {t : Tree} (ht : IsSpelling t) : IsSpelling (t.function f) := by
  unfold Tree.function
  split
  · exact lit_spelling _
  · rename_i no
    exact once_spelling (spelled_apply.2 ⟨⟨by simp, ht.1, no⟩, by simpa using ht.2⟩) rfl

/-- A product is in the one spelling. -/
theorem mul_spelling {s t : Tree} (hs : IsSpelling s) (ht : IsSpelling t) : IsSpelling (s.mul t) := by
  obtain ⟨a, l, hl, rfl⟩ := exists_factors hs
  obtain ⟨b, m, hm, rfl⟩ := exists_factors ht
  rw [mul_factors hl hm]
  exact scale_spelling _ (ofFactors_spelling fun f hf => (mem_append.1 hf).elim (hl f) (hm f))

/-- The spelling of a term is a sum in the one spelling. -/
theorem spell_spelling (t : Term) : IsSpelling (spell t) := by
  induction t with
  | lit q => exact lit_spelling q
  | leaf c => exact once_spelling (by simp [Spelled]) rfl
  | add _ _ hx hy => exact add_spelling hx hy
  | sub _ _ hx hy => exact add_spelling hx (scale_spelling _ hy)
  | neg _ hx => exact scale_spelling _ hx
  | mul _ _ hx hy => exact mul_spelling hx hy
  | max _ _ hx hy =>
    have x := asMaximum_operands hx
    exact maximum_spelling (fun t ht => (mem_append.1 ht).elim (x.2 t) ((asMaximum_operands hy).2 t)) (by simp [x.1])
  | div _ _ hx hy => exact divide_spelling hx hy
  | call f _ hx => exact function_spelling f hx


/-! ### Terms up to the laws

Terms with equal ones taken as one. The laws make them a space over the rationals with a commutative product, so a sum
or a product of a tree is one of Mathlib's, and its order does not matter. -/

/-- Equality by the laws, as an equivalence. -/
def equalSetoid : Setoid Term := ⟨Equal, .refl, .symm, .trans⟩

/-- A term up to the laws. -/
def Meaning : Type := Quotient equalSetoid

namespace Meaning

/-- The term, up to the laws. -/
def mk (t : Term) : Meaning := Quotient.mk _ t

/-- Two terms are one up to the laws exactly when the laws make them equal. -/
theorem mk_eq {s t : Term} : mk s = mk t ↔ Equal s t := Quotient.eq

instance : Add Meaning := ⟨Quotient.map₂ .add fun _ _ h _ _ k => .add h k⟩
instance : Mul Meaning := ⟨Quotient.map₂ .mul fun _ _ h _ _ k => .mul h k⟩
instance : Zero Meaning := ⟨mk (.lit 0)⟩
instance : One Meaning := ⟨mk (.lit 1)⟩
instance : Neg Meaning := ⟨fun x => mk (.lit (-1)) * x⟩
instance : SMul ℚ Meaning := ⟨fun q x => mk (.lit q) * x⟩

/-- The maximum of two terms. -/
def max : Meaning → Meaning → Meaning := Quotient.map₂ .max fun _ _ h _ _ k => .max h k

instance : CommMonoid Meaning where
  mul_assoc := by rintro ⟨x⟩ ⟨y⟩ ⟨z⟩; exact mk_eq.2 (.mul_assoc x y z)
  mul_comm := by rintro ⟨x⟩ ⟨y⟩; exact mk_eq.2 (.mul_comm x y)
  one_mul := by rintro ⟨x⟩; exact mk_eq.2 (.one_mul x)
  mul_one := by rintro ⟨x⟩; exact mk_eq.2 (.trans (.mul_comm _ _) (.one_mul x))

-- four laws, in the shape the two instances below ask for
private theorem zero_mul' : ∀ x : Meaning, mk (.lit 0) * x = 0 := by rintro ⟨x⟩; exact mk_eq.2 (.zero_mul x)

private theorem like' (p q : ℚ) : ∀ x : Meaning, mk (.lit p) * x + mk (.lit q) * x = mk (.lit (p + q)) * x := by
  rintro ⟨x⟩; exact mk_eq.2 (.like p q x)

private theorem add_zero' : ∀ x : Meaning, x + 0 = x := by rintro ⟨x⟩; exact mk_eq.2 (.add_zero x)

private theorem add_comm' : ∀ x y : Meaning, x + y = y + x := by rintro ⟨x⟩ ⟨y⟩; exact mk_eq.2 (.add_comm x y)

instance : AddCommGroup Meaning where
  add_assoc := by rintro ⟨x⟩ ⟨y⟩ ⟨z⟩; exact mk_eq.2 (.add_assoc x y z)
  add_comm := add_comm'
  add_zero := add_zero'
  zero_add x := (add_comm' 0 x).trans (add_zero' x)
  neg_add_cancel x := by
    have := like' (-1) 1 x
    rw [show mk (.lit 1) * x = x from one_mul x, neg_add_cancel, zero_mul'] at this
    exact this
  nsmul := nsmulRec
  zsmul := zsmulRec

instance : Module ℚ Meaning where
  one_smul := one_mul
  mul_smul p q x := by
    change mk _ * x = mk _ * (mk _ * x)
    rw [← mul_assoc]; exact congrArg (· * x) (mk_eq.2 (.symm (.mul_lit p q)))
  smul_zero q := mk_eq.2 (by simpa using Equal.mul_lit q 0)
  smul_add q := by rintro ⟨x⟩ ⟨y⟩; exact mk_eq.2 (.scale_add q x y)
  add_smul p q x := (like' p q x).symm
  zero_smul := zero_mul'

/-- A multiple is the product by a literal. -/
theorem smul_eq (q : ℚ) (x : Meaning) : q • x = mk (.lit q) * x := rfl

/-- A multiple of a literal is the product. -/
theorem smul_lit (p q : ℚ) : p • mk (.lit q) = mk (.lit (p * q)) := mk_eq.2 (.mul_lit p q)

/-- The literal of a sum is the sum of the literals. -/
theorem lit_add (p q : ℚ) : mk (.lit (p + q)) = mk (.lit p) + mk (.lit q) := mk_eq.2 (.symm (.add_lit p q))

/-- A maximum has no order. -/
theorem max_comm : ∀ x y : Meaning, max x y = max y x := by rintro ⟨x⟩ ⟨y⟩; exact mk_eq.2 (.max_comm x y)

/-- A maximum has no nesting. -/
theorem max_assoc : ∀ x y z : Meaning, max (max x y) z = max x (max y z) := by
  rintro ⟨x⟩ ⟨y⟩ ⟨z⟩; exact mk_eq.2 (.max_assoc x y z)

/-- A maximum holds an operand once. -/
theorem max_self : ∀ x : Meaning, max x x = x := by rintro ⟨x⟩; exact mk_eq.2 (.max_self x)

/-- The maximum of a list. -/
def top : List Meaning → Meaning
  | [] => 0
  | x :: l => l.foldl max x

/-- One more operand from the left. -/
theorem foldl_max (x y : Meaning) (l : List Meaning) : l.foldl max (max x y) = max x (l.foldl max y) := by
  induction l generalizing y with
  | nil => rfl
  | cons z l ih => rw [foldl_cons, foldl_cons, max_assoc, ih]

/-- The maximum of two lists is the maximum of theirs. -/
theorem top_append {l m : List Meaning} (hl : l ≠ []) (hm : m ≠ []) : top (l ++ m) = max (top l) (top m) := by
  obtain ⟨x, l, rfl⟩ := exists_cons_of_ne_nil hl
  obtain ⟨y, m, rfl⟩ := exists_cons_of_ne_nil hm
  simp only [top, cons_append, foldl_append, foldl_cons]
  rw [foldl_max]

/-- One more operand that is there already changes nothing. -/
theorem max_top {x : Meaning} {l : List Meaning} (h : x ∈ l) : max x (top l) = top l := by
  induction l with
  | nil => simp at h
  | cons y l ih =>
    rcases eq_or_ne l [] with rfl | ne
    · rw [mem_singleton.1 h]; exact max_self y
    rw [show top (y :: l) = max y (top l) from top_append (l := [y]) (by simp) ne]
    rcases mem_cons.1 h with rfl | h
    · rw [← max_assoc, max_self]
    · rw [← max_assoc, max_comm x, max_assoc, ih h]

/-- Neither does an operand that is there twice. -/
theorem top_dedup (f : Tree → Meaning) (l : List Tree) : top (l.dedup.map f) = top (l.map f) := by
  induction l with
  | nil => rfl
  | cons t l ih =>
    by_cases h : t ∈ l
    · rw [dedup_cons_of_mem h, ih, map_cons]
      have ne : l.map f ≠ [] := by simpa using ne_nil_of_mem h
      rw [show top (f t :: l.map f) = max (f t) (top (l.map f)) from top_append (l := [f t]) (by simp) ne]
      exact (max_top (mem_map_of_mem h)).symm
    · rw [dedup_cons_of_notMem h, map_cons, map_cons]
      rcases eq_or_ne l [] with rfl | ne
      · rfl
      rw [show top (f t :: l.dedup.map f) = _ from top_append (l := [f t]) (by simp) (by simpa using ne), ih]
      exact (top_append (l := [f t]) (by simp) (by simpa using ne)).symm

/-- The order of a list does not change its maximum. -/
theorem top_perm {l m : List Meaning} (h : l.Perm m) : top l = top m := by
  have : RightCommutative max := ⟨fun x y z => by rw [max_assoc, max_comm y, ← max_assoc]⟩
  induction h with
  | nil => rfl
  | cons x h _ => exact h.foldl_eq _
  | swap x y l => simp only [top, foldl_cons]; rw [max_comm]
  | trans _ _ h k => exact h.trans k

/-- The maximum of literals is the largest. -/
theorem top_literals (q : ℚ) (l : List ℚ) :
    top ((q :: l).map fun q => mk (.lit q)) = mk (.lit (l.foldl Max.max q)) := by
  rw [map_cons, top]
  induction l generalizing q with
  | nil => rfl
  | cons p l ih =>
    rw [map_cons, foldl_cons, foldl_cons, show max (mk (.lit q)) (mk (.lit p)) = mk (.lit (Max.max q p)) from
      mk_eq.2 (.max_lit q p), ih]

end Meaning

open Meaning

/-! ### What a tree says -/

/-- The term of a tree, up to the laws. -/
def meaning (t : Tree) : Meaning := mk (Statement.term t)

/-- The terms of the groups are those of their operands. -/
theorem term_ofGroups (groups : List (List Tree)) :
    Statement.term.ofGroups groups = groups.map (·.map Statement.term) := by
  have one : ∀ g, Statement.term.ofGroup g = g.map Statement.term := by
    intro g; induction g <;> simp_all [Statement.term.ofGroup]
  induction groups <;> simp_all [Statement.term.ofGroups]

/-- The term of a sum adds up its operands. -/
theorem term_sum (cs : List ℚ) (c : ℚ) (groups : List (List Tree)) :
    Statement.term (.apply (.sum cs c) groups) =
      ((Tree.apply (.sum cs c) groups).asSum.1.map fun p => .mul (.lit p.1) (Statement.term p.2)).foldl .add
        (.lit c) := by
  simp only [Statement.term, term_ofGroups, Tree.asSum, zip_map_right, flatMap_map, map_flatMap, map_map,
    Prod.map, id, Function.comp_def]

/-- A tree says the sum of its operands. -/
theorem meaning_eq (t : Tree) : meaning t = mk (.lit t.asSum.2) + Finsupp.linearCombination ℚ meaning t.linear := by
  have fold : ∀ (l : List (ℚ × Tree)) (x : Term),
      mk ((l.map fun p => .mul (.lit p.1) (Statement.term p.2)).foldl .add x) =
        mk x + Finsupp.linearCombination ℚ meaning (coef l) := by
    intro l
    induction l with
    | nil => intro x; simp
    | cons p l ih =>
      intro x
      rw [map_cons, foldl_cons, ih, coef_cons, map_add, Finsupp.linearCombination_single, ← add_assoc]
      rfl
  have self : meaning t = mk (.lit 0) + Finsupp.linearCombination ℚ meaning (coef [(1, t)]) := by
    simp only [coef_cons, coef_nil, add_zero, Finsupp.linearCombination_single, one_smul]
    exact (zero_add _).symm
  rcases t with _ | ⟨⟨cs, c⟩ | _ | _ | _ | _, groups⟩
  · exact self
  · rw [meaning, term_sum, fold]; rfl
  all_goals exact self

/-- One operand taken once says that operand. -/
theorem meaning_once (t : Tree) : meaning t.once = meaning t := by
  rw [meaning_eq t.once, linear_once, const_once, Finsupp.linearCombination_single, one_smul]
  exact zero_add _

/-- Adding trees adds what they say. -/
theorem meaning_add {s t : Tree} (hs : IsSpelling s) (ht : IsSpelling t) :
    meaning (s.add t) = meaning s + meaning t := by
  rw [meaning_eq (s.add t), linear_add hs ht, const_add hs ht, meaning_eq s, meaning_eq t, map_add, lit_add,
    add_add_add_comm]

/-- Scaling a tree scales what it says. -/
theorem meaning_scale (q : ℚ) {t : Tree} (ht : IsSpelling t) : meaning (t.scale q) = q • meaning t := by
  rw [meaning_eq (t.scale q), linear_scale q ht, const_scale q ht, meaning_eq t, map_smul, smul_add, smul_lit]

/-- A product says the product of its factors. -/
theorem meaning_product (groups : List (List Tree)) :
    meaning (.apply .product groups) = (groups.flatten.map meaning).prod := by
  have fold : ∀ (l : List Tree) (x : Term), mk ((l.map Statement.term).foldl .mul x) = mk x * (l.map meaning).prod := by
    intro l
    induction l with
    | nil => intro x; exact (mul_one _).symm
    | cons t l ih => intro x; rw [map_cons, foldl_cons, ih, map_cons, prod_cons, ← mul_assoc]; rfl
  simp only [meaning, Statement.term, term_ofGroups]
  rw [← map_flatten, fold]
  exact one_mul _

/-- So does a product of any number of factors. -/
theorem meaning_ofFactors (l : List Tree) : meaning (ofFactors l) = (l.map meaning).prod := by
  match l with
  | [] => rfl
  | [t] => simp [ofFactors]
  | s :: t :: l =>
    rw [ofFactors_many (by simp), meaning_once, meaning_product]
    exact ((grouped_perm _).map _).prod_eq

/-- Multiplying trees multiplies what they say. -/
theorem meaning_mul {s t : Tree} (hs : IsSpelling s) (ht : IsSpelling t) :
    meaning (s.mul t) = meaning s * meaning t := by
  obtain ⟨a, l, hl, rfl⟩ := exists_factors hs
  obtain ⟨b, m, hm, rfl⟩ := exists_factors ht
  have hlm : ∀ f ∈ l ++ m, IsFactor f := fun f hf => (mem_append.1 hf).elim (hl f) (hm f)
  rw [mul_factors hl hm, meaning_scale _ (ofFactors_spelling hlm), meaning_scale _ (ofFactors_spelling hl),
    meaning_scale _ (ofFactors_spelling hm), meaning_ofFactors, meaning_ofFactors,
    meaning_ofFactors, map_append, prod_append]
  simp only [smul_eq]
  rw [mul_mul_mul_comm]
  exact congrArg (· * _) (smul_lit a b).symm

/-- A maximum says the maximum of its operands. -/
theorem meaning_top (groups : List (List Tree)) :
    meaning (.apply .maximum groups) = top (groups.flatten.map meaning) := by
  have fold : ∀ (l : List Tree) (x : Term), mk ((l.map Statement.term).foldl .max x) =
      (l.map meaning).foldl Meaning.max (mk x) := by
    intro l
    induction l with
    | nil => intro x; rfl
    | cons t l ih => intro x; exact ih _
  simp only [meaning, Statement.term, term_ofGroups]
  rw [← map_flatten]
  rcases groups.flatten with _ | ⟨t, l⟩
  · rfl
  · exact fold l _

/-- The maximum of operands says their maximum. -/
theorem meaning_maximum (l : List Tree) : meaning (Tree.maximum l) = top (l.map meaning) := by
  -- the literals are the largest one, and an operand counts once
  have large : top ((topOperands l).map meaning) = top (l.map meaning) := by
    rw [← top_perm ((literals_others l).map meaning), topOperands, map_append, map_append]
    rcases literals l with _ | ⟨q, m⟩
    · exact top_dedup _ _
    · have one : top (([m.foldl Max.max q].map Tree.lit).map meaning) = top (((q :: m).map Tree.lit).map meaning) := by
        rw [map_map, map_map]
        exact (top_literals _ []).trans (top_literals q m).symm
      rw [max?_cons', Option.toList_some]
      rcases eq_or_ne (others l) [] with e | ne
      · rw [e]; simpa using one
      · rw [top_append (by simp) (by simpa using ne), top_append (by simp) (by simpa using ne), one, top_dedup]
  rw [maximum_eq, ← large]
  match topOperands l with
  | [] =>
    change meaning (Tree.once _) = _
    rw [meaning_once, meaning_top]; simp [grouped, sortBy]
  | [t] => rfl
  | s :: t :: k =>
    rw [ofOperands_many (by simp), meaning_once, meaning_top]
    exact top_perm ((grouped_perm _).map _)

/-- What a sum brings to a maximum has that sum for its maximum. -/
theorem top_asMaximum {t : Tree} (h : IsSpelling t) : top (t.asMaximum.map meaning) = meaning t := by
  rw [← meaning_maximum, maximum_asMaximum h]

/-- The spelling of a term says that term, up to the laws. -/
theorem meaning_spell (t : Term) : meaning (spell t) = mk t := by
  induction t with
  | lit q => rfl
  | leaf c => exact meaning_once _
  | add x y hx hy => rw [spell, meaning_add (spell_spelling x) (spell_spelling y), hx, hy]; rfl
  | sub x y hx hy =>
    rw [spell, meaning_add (spell_spelling x) (scale_spelling _ (spell_spelling y)),
      meaning_scale _ (spell_spelling y), hx, hy]
    exact (mk_eq.2 (.sub x y)).symm
  | neg x hx => rw [spell, meaning_scale _ (spell_spelling x), hx]; exact (mk_eq.2 (.neg x)).symm
  | mul x y hx hy => rw [spell, meaning_mul (spell_spelling x) (spell_spelling y), hx, hy]; rfl
  | max x y hx hy =>
    have nx := (asMaximum_operands (spell_spelling x)).1
    have ny := (asMaximum_operands (spell_spelling y)).1
    rw [spell, meaning_maximum, map_append, top_append (by simpa using nx) (by simpa using ny),
      top_asMaximum (spell_spelling x), top_asMaximum (spell_spelling y), hx, hy]
    rfl
  | div x y hx hy =>
    have eq := mk_eq.1 hy
    rw [spell, Tree.divide]
    split
    · rename_i zero
      rw [zero] at hx
      exact mk_eq.2 (.trans (.symm (.zero_div y)) (.div (mk_eq.1 hx) (.refl y)))
    split
    · rename_i q e
      obtain ⟨e, ne, exact_⟩ := eq_divisor e
      rw [e] at hy
      rw [meaning_scale _ (spell_spelling x), hx]
      refine mk_eq.2 (.trans ?_ (.div (.refl x) (mk_eq.1 hy)))
      rcases exact_ with lit | exact_
      · obtain ⟨p, e⟩ := Option.isSome_iff_exists.1 lit
        rw [eq_lit e] at hx
        have px : Equal (.lit p) x := mk_eq.1 hx
        refine .trans (.mul (.refl _) (.symm px)) (.trans ?_ (.div px (.refl _)))
        exact .trans (.mul_lit _ _) (by rw [← div_eq_inv_mul]; exact .symm (.div_lit p q ne))
      · exact .symm (.div_exact x exact_)
    · rw [meaning_once]
      exact mk_eq.2 (.div (mk_eq.1 hx) (mk_eq.1 hy))
  | call f x hx =>
    rw [spell, Tree.function]
    split
    · rename_i q e
      obtain ⟨p, e, value⟩ := Option.bind_eq_some_iff.1 e
      rw [eq_lit e] at hx
      exact mk_eq.2 (.trans (.symm (.call_lit f p q value)) (.call f (mk_eq.1 hx)))
    · rw [meaning_once]
      exact mk_eq.2 (.call f (mk_eq.1 hx))


/-! ### A tree in the one spelling is the spelling of its term -/

/-- A tree as a sum: itself, or itself taken once. -/
def _root_.NormalForm.Tree.asOperand (t : Tree) : Tree := if t.isSum then t else t.once

/-- The spelling of a sum of multiples adds up their coefficients. -/
theorem spell_sum (l : List (ℚ × Tree)) (h : ∀ p ∈ l, Spelled p.2 ∧ p.2.isSum = false ∧
    spell (Statement.term p.2) = p.2.once) (x : Term) :
    let sum := spell ((l.map fun p => .mul (.lit p.1) (Statement.term p.2)).foldl .add x)
    sum.linear = (spell x).linear + coef l ∧ sum.asSum.2 = (spell x).asSum.2 := by
  induction l generalizing x with
  | nil => simp
  | cons p l ih =>
    obtain ⟨⟨spelled, no, e⟩, h⟩ := forall_mem_cons.1 h
    have once := once_spelling spelled no
    have mul : spell (.mul (.lit p.1) (Statement.term p.2)) = p.2.once.scale p.1 := by
      rw [spell, spell, e]; simp [Tree.mul]
    have := ih h (.add x (.mul (.lit p.1) (Statement.term p.2)))
    rw [spell, mul] at this
    have good := scale_spelling p.1 once
    rw [linear_add (spell_spelling x) good, const_add (spell_spelling x) good, linear_scale _ once,
      const_scale _ once, linear_once, const_once, mul_zero, add_zero, Finsupp.smul_single, smul_eq_mul, mul_one,
      add_assoc, ← coef_cons] at this
    exact this

/-- The spelling of a product of factors is the product of the factors. -/
theorem spell_product (l m : List Tree) (hl : ∀ f ∈ l, IsFactor f) (hm : ∀ f ∈ m, IsFactor f)
    (h : ∀ f ∈ m, spell (Statement.term f) = f) (x : Term) (hx : spell x = ofFactors l) :
    spell ((m.map Statement.term).foldl .mul x) = ofFactors (l ++ m) := by
  induction m generalizing l x with
  | nil => simpa using hx
  | cons f m ih =>
    rw [forall_mem_cons] at hm h
    have one := mul_factors hl (m := [f]) (by simpa using hm.1) 1 1
    have hlf : ∀ g ∈ l ++ [f], IsFactor g := fun g hg =>
      (mem_append.1 hg).elim (hl g) fun hg => mem_singleton.1 hg ▸ hm.1
    rw [one_scale (ofFactors_spelling hl), one_mul, one_scale (ofFactors_spelling hlf)] at one
    have := ih (l ++ [f]) hlf hm.2 h.2 (.mul x (Statement.term f)) (by
      rw [spell, hx, h.1]; simpa [ofFactors, one_scale hm.1.1] using one)
    simpa using this

/-- The spelling of a maximum of operands is the maximum of the operands. -/
theorem spell_maximum (l m : List Tree) (hl : ∀ t ∈ l, InMaximum t) (hm : ∀ t ∈ m, InMaximum t)
    (h : ∀ t ∈ m, spell (Statement.term t) = t) (x : Term) (hx : spell x = Tree.maximum l) :
    spell ((m.map Statement.term).foldl .max x) = Tree.maximum (l ++ m) := by
  induction m generalizing l x with
  | nil => simpa using hx
  | cons t m ih =>
    rw [forall_mem_cons] at hm h
    have hlt : ∀ u ∈ l ++ [t], InMaximum u := fun u hu =>
      (mem_append.1 hu).elim (hl u) fun hu => mem_singleton.1 hu ▸ hm.1
    have := ih (l ++ [t]) hlt hm.2 h.2 (.max x (Statement.term t)) (by
      rw [spell, hx, h.1, hm.1.2, maximum_flat hl (by simpa using hm.1)])
    simpa using this

/-- The spelling of the term of a tree is that tree, as a sum. -/
theorem spell_term (t : Tree) : Spelled t → spell (Statement.term t) = t.asOperand := by
  induction t using Tree.induct with
  | cell b place => intro; rfl
  | apply h groups ih =>
    intro spelled
    obtain ⟨head, inside⟩ := spelled_apply.1 spelled
    replace ih : ∀ t ∈ groups.flatten, spell (Statement.term t) = t.asOperand := fun t ht => by
      obtain ⟨g, hg, ht⟩ := mem_flatten.1 ht
      exact ih g hg t ht (inside g hg t ht)
    replace inside : ∀ t ∈ groups.flatten, Spelled t := fun t ht => by
      obtain ⟨g, hg, ht⟩ := mem_flatten.1 ht
      exact inside g hg t ht
    -- an operand that is a sum is its own spelling
    have sums : (∀ t ∈ groups.flatten, t.isSum) → ∀ t ∈ groups.flatten, spell (Statement.term t) = t :=
      fun sum t ht => by rw [ih t ht, Tree.asOperand, ite_eq_left (sum t ht)]
    rcases h with ⟨cs, c⟩ | _ | _ | _ | f
    · have good : IsSpelling (.apply (.sum cs c) groups) := ⟨rfl, spelled⟩
      have ops := asSum_operands spelled
      have mem : ∀ p ∈ (Tree.apply (.sum cs c) groups).asSum.1, p.2 ∈ groups.flatten := by
        intro p hp
        obtain ⟨⟨q, g⟩, hg, hp⟩ := mem_flatMap.1 hp
        obtain ⟨t, ht, rfl⟩ := mem_map.1 hp
        exact mem_flatten.2 ⟨g, (of_mem_zip hg).2, ht⟩
      obtain ⟨linear, const⟩ := spell_sum (Tree.apply (.sum cs c) groups).asSum.1
        (fun p hp => ⟨(ops p hp).1, (ops p hp).2, by
          rw [ih p.2 (mem p hp), Tree.asOperand, ite_eq_right (by simp [(ops p hp).2])]⟩) (.lit c)
      rw [← term_sum] at linear const
      exact tree_ext (spell_spelling _) good (linear.trans (zero_add _)) const
    · obtain ⟨full, two, order, factor⟩ := head
      have all : ∀ f ∈ groups.flatten, IsFactor f := fun f hf => ⟨⟨(factor f hf).1, inside f hf⟩, (factor f hf).2⟩
      have := spell_product [] groups.flatten (by simp) all (sums fun t ht => (factor t ht).1) (.lit 1) rfl
      rw [nil_append, ofFactors_many two, grouped_unique inside (runs_iff.2 ⟨full, order⟩) (Perm.refl _)] at this
      simp only [Statement.term, term_ofGroups, ← map_flatten]
      exact this
    · obtain ⟨-, two, -, -, operand, -⟩ := head
      have all : ∀ t ∈ groups.flatten, InMaximum t := fun t ht => ⟨⟨(operand t ht).1, inside t ht⟩, (operand t ht).2⟩
      have own := sums fun t ht => (operand t ht).1
      simp only [Statement.term, term_ofGroups, ← map_flatten]
      change _ = Tree.once _
      rw [← maximum_flatten spelled]
      generalize groups.flatten = l at all own two
      obtain ⟨s, l, rfl⟩ := exists_cons_of_ne_nil (by rintro rfl; simp at two : l ≠ [])
      rw [forall_mem_cons] at all own
      exact spell_maximum [s] l (by simpa using all.1) all.2 own.2 (Statement.term s)
        (by rw [own.1, ← all.1.2, maximum_asMaximum all.1.1])
    · obtain ⟨-, head⟩ := head
      dsimp only at head
      split at head
      · rename_i s t
        have own := sums (by simpa using ⟨head.1, head.2.1⟩)
        simp only [flatten_cons, flatten_nil, append_nil, cons_append, nil_append, forall_mem_cons] at own
        change (spell (Statement.term s)).divide (spell (Statement.term t)) = Tree.once _
        rw [own.1, own.2.1, Tree.divide, ite_eq_right head.2.2.1, head.2.2.2]
      · exact head.elim
    · obtain ⟨-, head⟩ := head
      dsimp only at head
      split at head
      · rename_i t
        have own := sums (by simpa using head.1) t (by simp)
        change (spell (Statement.term t)).function f = Tree.once _
        rw [own, Tree.function, head.2]
      · exact head.elim

/-! ### The laws keep the spelling -/

/-- Joining the products of three sums: the scales multiply and the factors are together. -/
theorem mul_assoc_tree {s t u : Tree} (hs : IsSpelling s) (ht : IsSpelling t) (hu : IsSpelling u) :
    (s.mul t).mul u = s.mul (t.mul u) := by
  obtain ⟨a, l, hl, rfl⟩ := exists_factors hs
  obtain ⟨b, m, hm, rfl⟩ := exists_factors ht
  obtain ⟨c, n, hn, rfl⟩ := exists_factors hu
  have join : ∀ {l m : List Tree}, (∀ f ∈ l, IsFactor f) → (∀ f ∈ m, IsFactor f) → ∀ f ∈ l ++ m, IsFactor f :=
    fun hl hm f hf => (mem_append.1 hf).elim (hl f) (hm f)
  rw [mul_factors hl hm, mul_factors hm hn, mul_factors (join hl hm) hn, mul_factors hl (join hm hn), append_assoc,
    mul_assoc]

/-- Multiplying does not ask for the order. -/
theorem mul_comm_tree {s t : Tree} (hs : IsSpelling s) (ht : IsSpelling t) : s.mul t = t.mul s := by
  obtain ⟨a, l, hl, rfl⟩ := exists_factors hs
  obtain ⟨b, m, hm, rfl⟩ := exists_factors ht
  rw [mul_factors hl hm, mul_factors hm hl, mul_comm b a,
    ofFactors_perm (fun f hf => (mem_append.1 hf).elim (hl f) (hm f)) perm_append_comm]

/-- A product by a literal is a multiple. -/
theorem lit_mul (q : ℚ) (t : Tree) : (Tree.lit q).mul t = t.scale q := by simp [Tree.mul]

/-- Terms equal by the laws have one spelling. -/
theorem spell_congr {s t : Term} (h : Equal s t) : spell s = spell t := by
  have good := spell_spelling
  have ops : ∀ x : Term, ∀ t ∈ (spell x).asMaximum, InMaximum t := fun x => (asMaximum_operands (good x)).2
  have ok : ∀ x y : Term, ∀ t ∈ (spell x).asMaximum ++ (spell y).asMaximum, InMaximum t := fun x y t ht =>
    (mem_append.1 ht).elim (ops x t) (ops y t)
  -- two sums are one when their coefficients and constants are
  have sum : ∀ {s t : Tree}, IsSpelling s → IsSpelling t → s.linear = t.linear → s.asSum.2 = t.asSum.2 →
      s = t := tree_ext
  induction h with
  | refl => rfl
  | symm _ ih => exact ih.symm
  | trans _ _ h k => exact h.trans k
  | add _ _ h k | mul _ _ h k | max _ _ h k | div _ _ h k => rw [spell, spell, h, k]
  | call _ _ h => rw [spell, spell, h]
  | add_comm x y =>
    refine sum (good _) (good _) ?_ ?_ <;> simp only [spell]
    · rw [linear_add (good x) (good y), linear_add (good y) (good x), add_comm]
    · rw [const_add (good x) (good y), const_add (good y) (good x), add_comm]
  | add_assoc x y z =>
    have xy := add_spelling (good x) (good y)
    have yz := add_spelling (good y) (good z)
    refine sum (good _) (good _) ?_ ?_ <;> simp only [spell]
    · rw [linear_add xy (good z), linear_add (good x) yz, linear_add (good x) (good y), linear_add (good y) (good z),
        add_assoc]
    · rw [const_add xy (good z), const_add (good x) yz, const_add (good x) (good y), const_add (good y) (good z),
        add_assoc]
  | add_zero x =>
    refine sum (good _) (good _) ?_ ?_ <;> simp only [spell]
    · rw [linear_add (good x) (lit_spelling 0), linear_lit, add_zero]
    · rw [const_add (good x) (lit_spelling 0), const_lit, add_zero]
  | like p q x =>
    have hp := scale_spelling p (good x)
    have hq := scale_spelling q (good x)
    refine sum (good _) (good _) ?_ ?_ <;> simp only [spell, lit_mul]
    · rw [linear_add hp hq, linear_scale p (good x), linear_scale q (good x), linear_scale _ (good x), add_smul]
    · rw [const_add hp hq, const_scale p (good x), const_scale q (good x), const_scale _ (good x), add_mul]
  | zero_mul x => simp only [spell, lit_mul]; exact zero_scale (good x)
  | sub x y => simp only [spell, lit_mul]
  | neg x => simp only [spell, lit_mul]
  | scale_add q x y =>
    have hx := scale_spelling q (good x)
    have hy := scale_spelling q (good y)
    have xy := add_spelling (good x) (good y)
    refine sum (good _) (good _) ?_ ?_ <;> simp only [spell, lit_mul]
    · rw [linear_scale q xy, linear_add (good x) (good y), linear_add hx hy, linear_scale q (good x),
        linear_scale q (good y), smul_add]
    · rw [const_scale q xy, const_add (good x) (good y), const_add hx hy, const_scale q (good x),
        const_scale q (good y), mul_add]
  | mul_comm x y => exact mul_comm_tree (good x) (good y)
  | mul_assoc x y z => exact mul_assoc_tree (good x) (good y) (good z)
  | one_mul x => simp only [spell, lit_mul]; exact one_scale (good x)
  | max_comm x y => exact maximum_perm (fun t ht => (ok x y t ht).1.2) perm_append_comm
  | max_assoc x y z =>
    simp only [spell]
    rw [maximum_flat (ok x y) (ops z), append_assoc]
    have yz : ∀ t ∈ (Tree.maximum ((spell y).asMaximum ++ (spell z).asMaximum)).asMaximum, InMaximum t :=
      ops (.max y z)
    rw [maximum_perm (l := (spell x).asMaximum ++ (Tree.maximum _).asMaximum)
      (fun t ht => ((mem_append.1 ht).elim (ops x t) (yz t)).1.2) perm_append_comm, maximum_flat (ok y z) (ops x)]
    exact maximum_perm (fun t ht => ((mem_append.1 ht).elim (ops x t) (ok y z t)).1.2) perm_append_comm
  | max_self x =>
    simp only [spell]
    rw [maximum_same (fun t ht => (ok x x t ht).1.2) (m := (spell x).asMaximum) (by simp), maximum_asMaximum (good x)]
  | div_exact x h =>
    simp only [spell, lit_mul]
    exact divide_lit (exact_ne_zero h) (.inr h)
  | zero_div y => simp [spell, Tree.divide]
  | add_lit p q =>
    refine sum (good _) (good _) ?_ ?_ <;> simp only [spell]
    · rw [linear_add (lit_spelling p) (lit_spelling q)]; simp
    · rw [const_add (lit_spelling p) (lit_spelling q)]; simp
  | mul_lit p q => simp only [spell, lit_mul]; exact scale_lit p q
  | max_lit => rfl
  | div_lit p q ne =>
    simp only [spell]
    rw [divide_lit ne (.inl rfl), scale_lit, div_eq_inv_mul]
  | call_lit f p q e => simp [spell, Tree.function, e]

end Terms

/-! ### The four theorems -/

theorem spell_spelled : Statement.spell_spelled := Terms.spell_spelling

theorem spell_says : Statement.spell_says := fun t => Terms.Meaning.mk_eq.1 (Terms.meaning_spell t)

theorem spelled_fixed : Statement.spelled_fixed := fun t sum h => by
  rw [Terms.spell_term t h, Tree.asOperand, ite_eq_left sum]

theorem spell_iff : Statement.spell_iff := fun s t =>
  ⟨Terms.spell_congr, fun e => .trans (.symm (spell_says s)) (e ▸ spell_says t)⟩

end NormalForm
