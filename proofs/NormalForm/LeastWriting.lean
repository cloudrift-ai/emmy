import Mathlib.Algebra.Group.Action.Basic
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Data.Fintype.Perm
import Mathlib.Order.Prod.Lex.Basic
import NormalForm.LevelSets

/-!
# Is this the same kernel under other names: the least writing

A trace names the buffers of a kernel by the numbers below `n`, in the order in which it met them. So a *renaming* is a
permutation of these numbers, and `g • x` is the form `x` with the name `a` changed to `g a`. A key is right when two forms
have the same one exactly when one is the other renamed.

**The key is the least writing over all renamings.** Then "exactly when" holds for any finite group that acts on anything that
can be written down, whatever a form is and however the least is found.
-/

namespace NormalForm

variable {G X W L B : Type} [Group G] [MulAction G X] [LinearOrder W]

/-- **The key.** `write` writes a form down, and `search x` are the renamings that are tried. -/
def leastWriting (write : X → W) (search : X → Finset G) (x : X) : WithTop W :=
  ((search x).image fun g => write (g • x)).min

/-- The search reads no name: a renamed form is searched by the same renamings, each after the one that is there. -/
def ReadsNoName (search : X → Finset G) : Prop :=
  (∀ x, (search x).Nonempty) ∧ ∀ x (g h : G), g ∈ search (h • x) ↔ g * h ∈ search x

/-- The renamings that give the lesser number to the lesser label. -/
def byLabel {n : ℕ} [LinearOrder L] (label : X → Fin n → L) (x : X) : Finset (Equiv.Perm (Fin n)) :=
  {g | ∀ a b, label x a < label x b → g a < g b}

variable {κ α : Type} [DecidableEq κ] [DecidableEq α]

/-- To rename a form is to rename in each of its stores. -/
instance [MulAction G α] : MulAction G (LevelSets κ α) where
  smul g F := F.image fun e => (e.1, e.2.1, g • e.2.2)
  one_smul F := by change F.image _ = F; simp
  mul_smul g h F := by change F.image _ = (F.image _).image _; simp [Finset.image_image, Function.comp_def, mul_smul]

/-- A form is written with its stores in the order of their own writings. -/
def LevelSets.write [LinearOrder κ] (write : α → W) (F : LevelSets κ α) : List (List (κ ×ₗ ℕ) ×ₗ ℕ ×ₗ W) :=
  (F.image fun e => toLex (e.1.map toLex, toLex (e.2.1, write e.2.2))).sort

/-! ## What is proved -/

namespace Statement

/-- **The key is right:** two forms have one key exactly when one is the other renamed. With `search` all renamings nothing is
asked of it. -/
def key_right : Prop :=
  ∀ (G X W : Type) [Group G] [Fintype G] [MulAction G X] [LinearOrder W] (write : X → W), write.Injective →
    ReadsNoName (fun _ : X => (Finset.univ : Finset G)) ∧ ∀ search : X → Finset G, ReadsNoName search →
      ∀ x y, leastWriting write search x = leastWriting write search y ↔ ∃ g : G, g • x = y

/-- **What refining may be trusted for.** All names start with one label, and each round labels them again from those they have.
Where one round follows a renaming, so do all: with `g • x = x`, one that keeps the form keeps the labels. So the search may
be held to the renamings in the order of the labels. Where these tell every two names apart, that is one renaming. -/
def labels_right : Prop :=
  ∀ (X L : Type) (n : ℕ) [MulAction (Equiv.Perm (Fin n)) X] [LinearOrder L] (round : X → (Fin n → L) → Fin n → L) (start : L),
    (∀ x l (g : Equiv.Perm (Fin n)) a, round (g • x) (l ∘ g.symm) (g a) = round x l a) → ∀ rounds,
      let label x := (round x)^[rounds] fun _ => start
      (∀ x (g : Equiv.Perm (Fin n)) a, label (g • x) (g a) = label x a) ∧ ReadsNoName (byLabel label) ∧
        ∀ x, (label x).Injective → (byLabel label x).card = 1

/-- **A tie is a symmetry, and harmless.** `call x env` is what the buffers hold after a call, where they held `env` before. The
key form `g • x` is called with the buffer `a` in the place `g a`, outputs too, and each result is read from the place of its
buffer. That gives what `x` gives. Where `g` and `h` both give the least writing, either may be used, and `h⁻¹ * g` keeps `x`. -/
def ties_harmless : Prop :=
  ∀ (X W B : Type) (n : ℕ) [MulAction (Equiv.Perm (Fin n)) X] (write : X → W) (call : X → (Fin n → B) → Fin n → B),
    write.Injective → (∀ x env (g : Equiv.Perm (Fin n)), call (g • x) (env ∘ g.symm) = call x env ∘ g.symm) →
    ∀ x (g h : Equiv.Perm (Fin n)), write (g • x) = write (h • x) →
      (h⁻¹ * g) • x = x ∧ ∀ env, call (g • x) (env ∘ g.symm) ∘ g = call x env ∧ call (g • x) (env ∘ h.symm) ∘ h = call x env

end Statement

/-! ## The proofs -/

theorem LevelSets.write_injective {κ α : Type} [LinearOrder κ] [DecidableEq α] {write : α → W} (h : write.Injective) :
    (LevelSets.write (κ := κ) write).Injective := fun F H e => by
  refine Finset.image_injective ?_ (by simpa [LevelSets.write] using congrArg List.toFinset e)
  rintro ⟨p, n, a⟩ ⟨q, m, b⟩ e
  simpa [h.eq_iff, (List.map_injective_iff.2 toLex.injective).eq_iff] using e

theorem key_right : Statement.key_right := fun G X W _ _ _ _ write inj => by
  refine ⟨⟨fun _ => Finset.univ_nonempty, by simp⟩, fun search ⟨any, same⟩ x y => ⟨fun e => ?_, ?_⟩⟩
  · obtain ⟨w, hw⟩ := Finset.min_of_nonempty ((any x).image fun g => write (g • x))
    obtain ⟨g, _, hg⟩ := Finset.mem_image.1 (Finset.mem_of_min hw)
    obtain ⟨h, _, hh⟩ := Finset.mem_image.1 (Finset.mem_of_min (e.symm.trans hw))
    exact ⟨h⁻¹ * g, by rw [mul_smul, inj (hg.trans hh.symm), inv_smul_smul]⟩
  · rintro ⟨h, rfl⟩
    refine congrArg Finset.min (Finset.ext fun w => ?_)
    simp only [Finset.mem_image, same]
    exact ⟨fun ⟨g, hg, e⟩ => ⟨g * h⁻¹, by simpa using hg, by simpa [mul_smul] using e⟩,
      fun ⟨g, hg, e⟩ => ⟨g * h, hg, by simpa [mul_smul] using e⟩⟩

theorem labels_right : Statement.labels_right := fun X L n _ _ round start one rounds => by
  intro label
  have follows x (g : Equiv.Perm (Fin n)) a : label (g • x) (g a) = label x a := by
    have : ∀ k, (round (g • x))^[k] (fun _ => start) = (round x)^[k] (fun _ => start) ∘ g.symm := fun k => by
      induction k with
      | zero => rfl
      | succ k ih =>
        rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih]
        exact funext fun b => by simpa using one x _ g (g.symm b)
    simp [label, this]
  have any x : (byLabel label x).Nonempty := by
    refine ⟨(Tuple.sort (label x))⁻¹, Finset.mem_filter.2 ⟨Finset.mem_univ _, fun a b lt => not_le.1 fun le => ?_⟩⟩
    exact lt.not_ge (by simpa using Tuple.monotone_sort (label x) le)
  refine ⟨follows, ⟨any, fun x g h => ?_⟩, fun x inj => ?_⟩
  · simp only [byLabel, Finset.mem_filter, Finset.mem_univ, true_and, Equiv.Perm.mul_apply]
    exact ⟨fun k a b lt => k _ _ (by simpa [follows x h] using lt), fun k a b lt => by
      simpa using k (h⁻¹ a) (h⁻¹ b) (by simpa [← follows x h] using lt)⟩
  · refine le_antisymm (Finset.card_le_one.2 fun g hg h hh => ?_) (Finset.card_pos.2 (any x))
    have mono {g h : Equiv.Perm (Fin n)} (hg : g ∈ byLabel label x) (hh : h ∈ byLabel label x) : StrictMono (h ∘ g.symm) :=
      fun a b lt => (Finset.mem_filter.1 hh).2 _ _ (lt_of_not_ge fun ge => ge.lt_or_eq.elim
        (fun l => lt.not_gt (by simpa using (Finset.mem_filter.1 hg).2 _ _ l)) fun e => lt.ne' (by simpa using inj e))
    have := ((mono hg hh).range_inj_of_wellFoundedLT (mono hg hg)).1 (by simp [Set.range_comp])
    exact Equiv.ext fun a => by simpa using (congrFun this (g a)).symm

theorem ties_harmless : Statement.ties_harmless := fun X W B n _ write call inj names x g h e => by
  have e := inj e
  exact ⟨by rw [mul_smul, e, inv_smul_smul], fun env => ⟨by simp [names, Function.comp_assoc], by
    rw [e, names]; simp [Function.comp_assoc]⟩⟩

end NormalForm
