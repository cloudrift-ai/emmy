import NormalForm.Core.Nested

/-!
# Naming what is computed more than once

A named value is a nest that stores a buffer of its own, and a use of it is a load of that buffer. A load of a name says
the term that the name stands for. So names are in the description only, and what a form with names says is still the table.

**What is named** is a function of the table. The kinds of its terms are taken from the longest to the shortest, so a term
comes before all that is inside it. A term that stands at two places or more in what is written by then is named: its places
become loads, and it is written once more, as what the name holds. So a term inside a named term is counted once there.
-/

namespace NormalForm.Core

/-! ### Terms and their places -/

mutual

/-- The tree with each part that `f` gives another for replaced, from the outside in. Operands stay in their one order. -/
def put (f : Tree → Option Tree) : Tree → Tree
  | .cell b place => (f (.cell b place)).getD (.cell b place)
  | .apply h groups => match f (.apply h groups) with
    | some t => t
    | none => .apply h (putGroups f groups)

def putGroups (f : Tree → Option Tree) : List (List Tree) → List (List Tree)
  | [] => []
  | g :: rest => sortBy Tree.code (putAll f g) :: putGroups f rest

def putAll (f : Tree → Option Tree) : List Tree → List Tree
  | [] => []
  | t :: rest => put f t :: putAll f rest

end

mutual

/-- The tree and all the trees in it, one for each place. -/
def places : Tree → List Tree
  | .cell b place => [.cell b place]
  | .apply h groups => .apply h groups :: placesGroups groups

def placesGroups : List (List Tree) → List Tree
  | [] => []
  | g :: rest => placesAll g ++ placesGroups rest

def placesAll : List Tree → List Tree
  | [] => []
  | t :: rest => places t ++ placesAll rest

end

/-- It computes something: it is no load, no number, and not one operand taken once, which is that operand. -/
def works (t : Tree) : Bool := match t with
  | .cell .. => false
  | t => t.literal?.isNone && t.once?.isNone

/-- Cells with their terms. -/
abbrev Cells := List (Cell × Tree)

/-- All that the terms of a table compute, one for each place. -/
def work (T : Cells) : List Tree := (T.flatMap fun e => places e.2).filter works

/-! ### The rule -/

/-- The coordinates that tell tuples apart: each one that those before it do not settle. -/
def coordinates (ks : List (List ℤ)) : List ℕ :=
  (List.range (ks.headD []).length).foldl (fun kept i =>
    if ∀ k ∈ ks, ∀ l ∈ ks, (∀ j ∈ kept, k.getD j 0 = l.getD j 0) → k.getD i 0 = l.getD i 0 then kept else kept ++ [i]) []

/-- A table with names: what each name holds, the shortest terms first, and the cells of the table. -/
structure Names where
  named : List Cells
  cells : Cells
  refused : List (List ℤ)

variable (ways : List Way) (whole : Bool)

/-- Names the terms of one kind that stand at two places or more, or all of that kind where one does. -/
def Names.step (N : Names) (kind : List ℤ) : Names :=
  let all := (work (N.named.flatten ++ N.cells)).filter (·.kind = kind)
  let twice := all.dedup.filter (2 ≤ all.count ·)
  let members := if whole ∧ twice ≠ [] then all.dedup else twice
  let buffer := 1 + ((N.named.flatten ++ N.cells).flatMap fun e => e.1.buffer :: (places e.2).map fun
    | .cell b _ => b
    | _ => 0).foldr max 0
  let kept := coordinates (members.map Tree.key)
  let cell (t : Tree) : Cell := ⟨buffer, kept.map (t.key.getD · 0)⟩
  let load (t : Tree) : Option Tree := if t ∈ members then some (.cell buffer (cell t).place) else none
  let cut (T : Cells) : Cells := T.map fun e => (e.1, put load e.2)
  let blank : Cells := members.map fun t => (cell t, .lit 0)
  let next : Names := ⟨members.map (fun t => (cell t, t)) :: N.named.map cut, cut N.cells, N.refused⟩
  if members = [] then N
  -- the cells of the name are a nest, and operands that were alike still are
  else if (readStored ways blank).entries.Perm blank ∧ ∀ t ∈ work (next.named.flatten ++ next.cells), ∀ g ∈ t.groups,
      ∀ s ∈ g, s.kind = (g.headD s).kind then next
  else { N with refused := kind :: N.refused }

/-- The rule: every kind of term once, the longest first. -/
def naming (T : Cells) : Names :=
  (sortBy (fun kind => -(kind.length : ℤ) :: kind) ((work T).map Tree.kind).dedup).foldl (Names.step ways whole) ⟨[], T, []⟩

/-! ### The description and its reader -/

/-- Nests that store names, each ahead of its uses, and nests that store the cells of the table. -/
structure Form where
  names : List Stored
  cells : List Stored

/-- A load of a name says what the name holds. -/
def holds (T : Cells) : Tree → Option Tree
  | .cell b place => (T.find? (·.1 = ⟨b, place⟩)).map Prod.snd
  | _ => none

/-- The cells of the names with the terms they stand for: each may load the names ahead of it. -/
def values (names : List Stored) : Cells :=
  names.foldl (fun held N => held ++ N.entries.map fun e => (e.1, put (holds held) e.2)) []

/-- A table with the loads of names written out. Without names it is as it stands. -/
def written : List Stored → Cells → Cells
  | [], T => T
  | names, T => let held := values names; T.map fun e => (e.1, put (holds held) e.2)

/-- What the form says: the table. -/
def Form.says (F : Form) : Cells := written F.names (said F.cells)

/-- Everything that the nests store, names too. -/
def Form.table (F : Form) : Cells := (F.names ++ F.cells).flatMap Stored.entries

/-- What is computed, one for each place, with names written out. -/
def Form.work (F : Form) : List Tree :=
  (written F.names (F.table.flatMap fun e => ((places e.2).filter works).map (e.1, ·))).map Prod.snd

/-- Each of these is there once, but for the kinds in `but`. -/
def Once (but : List (List ℤ)) (ts : List Tree) : Prop := ∀ t ∈ ts, 2 ≤ ts.count t → t.kind ∈ but

/-- All of these loads are at two places or more in `ts`. -/
def Twice (cells : List Cell) (ts : List Tree) : Prop := ∀ c ∈ cells, 2 ≤ ts.count (.cell c.buffer c.place)

/-- Nothing is computed at two places, but for the kinds in `but`, and every cell of a name is loaded at two or more. -/
def Form.Small (but : List (List ℤ)) (F : Form) : Prop :=
  Once but F.work ∧ Twice ((F.names.flatMap Stored.entries).map Prod.fst) (F.table.flatMap fun e => places e.2)

instance (but : List (List ℤ)) (ts : List Tree) : Decidable (Once but ts) := inferInstanceAs (Decidable (∀ _ ∈ _, _ → _))
instance (cells : List Cell) (ts : List Tree) : Decidable (Twice cells ts) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (but : List (List ℤ)) (F : Form) : Decidable (F.Small but) := inferInstanceAs (Decidable (_ ∧ _))

/-- The nests of a table with names. -/
def Names.form (N : Names) : Form :=
  ⟨N.named.flatMap fun T => (parts T).map (readStored ways), (parts N.cells).map (readStored ways)⟩

/-- **The nested form with names.** Where it does not say the table, or is not small, the form without names is taken. -/
def withNames : Reader Form.says := .first _ fun T =>
  let N := naming ways false T
  if (N.form ways).says = T ∧ (N.form ways).Small N.refused then [N.form ways] else [⟨[], (parts T).map (readStored ways)⟩]

variable {ways} {T : Cells}

/-- **What a form with names computes, it computes once.** No term but a load or a number is computed at two places, unless
its kind was refused, and nothing that is used at one place has a name. -/
theorem names_once {F : Form} (h : (withNames ways).read T = some F) (some : F.names ≠ []) :
    F.Small (naming ways false T).refused := by
  have mem := List.mem_of_find?_eq_some h
  dsimp only at mem
  split_ifs at mem with small
  · exact List.mem_singleton.1 mem ▸ small.2
  · exact absurd (congrArg Form.names (List.mem_singleton.1 mem)) some

lemma naming_cells : (naming ways false T).named ≠ [] ∨ (naming ways false T).cells = T := by
  refine List.foldlRecOn _ _ (motive := fun N : Names => N.named ≠ [] ∨ N.cells = T) (.inr rfl) fun N h kind _ => ?_
  unfold Names.step
  extract_lets
  split_ifs
  exacts [h, .inl (List.cons_ne_nil _ _), h]

/-- **No form is lost.** Where there is a nested form there is one with names, and it is the same where nothing is named. -/
theorem names_keep {D : List Stored} (h : (nested ways).read T = some D) :
    ∃ F, (withNames ways).read T = some F ∧ ((naming ways false T).named = [] → F = ⟨[], D⟩) := by
  have right := (nested ways).sound h
  simp only [nested, Reader.first] at h
  have hD := List.mem_singleton.1 (List.mem_of_find?_eq_some h)
  have plain : Form.says ⟨[], (parts T).map (readStored ways)⟩ = T := hD ▸ right
  dsimp only [withNames, Reader.first]
  split_ifs with small
  · exact ⟨_, List.find?_cons_of_pos (decide_eq_true small.1), fun none => by
      simp [Names.form, none, naming_cells.resolve_left (not_not.2 none), hD]⟩
  · exact ⟨_, List.find?_cons_of_pos (decide_eq_true plain), fun _ => by rw [hD]⟩

end NormalForm.Core
