import Mathlib.Data.ENat.Lattice
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-!
# The fewest loops of a nest, found scope by scope

A writer chooses which statements of a scope share a loop. `Core/AnyNest` proves that no choice that fits is wrong. This file is about the
choice with the fewest loops.

A *scope* is what stands in one loop body, or outside of all loops. To open it is to say which loops stand in it, and what scope each of
them holds. The loops of a nest are then one for each loop that is opened, and those inside of it. What one loop holds does not read how
another was opened, so the fewest loops of a scope come from the fewest of the scopes inside of it: `search` asks each of them once, and it
is right (`fewest`). Two loops that can be one are never better apart (`joined`), so a search may pass over a nest that leaves two such.

**What it asks for:** the ways to open a scope are a list, and it holds every way that fits. That is the caller's to see to: a sum put in a
loop that it does not read is one more way, and a list without it has a least of its own. A loop that is opened leaves less to open.
Loops are all that is counted, not how often one runs, nor what is computed again in it.
-/
namespace NormalForm.Core.FewestLoops

variable {S : Type} (opens : S → List (List S))

/-- **Loops that hold these scopes can be written with `n` loops in all:** each is one, and those of one way to open what it holds. -/
inductive Loops : List S → ℕ → Prop
  | none : Loops [] 0
  | loop {s inside rest n m} : inside ∈ opens s → Loops inside n → Loops rest m → Loops (s :: rest) (1 + n + m)

/-- A scope can be written with `n` loops. -/
def Nest (s : S) (n : ℕ) : Prop := ∃ inside ∈ opens s, Loops opens inside n

/-- **The search:** of all ways to open a scope, the least of one loop and the fewest inside of it, added up. `⊤` where there is no way. It
goes `depth` loops deep. -/
noncomputable def search : ℕ → S → ℕ∞
  | 0, _ => ⊤
  | depth + 1, s => ⨅ inside ∈ opens s, (inside.map fun t => 1 + search depth t).sum

variable {opens}

theorem Loops.append {a b : List S} {n m : ℕ} (x : Loops opens a n) (y : Loops opens b m) : Loops opens (a ++ b) (n + m) := by
  induction x with
  | none => simpa using y
  | loop h i _ _ r => simpa [Nat.add_assoc] using Loops.loop h i r

/-- **The search finds the fewest loops,** where each loop that is opened leaves a scope with less to open (`deep`): no nest of the scope
has fewer, and if there is a nest there is one with as many as the search says. -/
theorem fewest (deep : S → ℕ) (less : ∀ s, ∀ inside ∈ opens s, ∀ t ∈ inside, deep t < deep s) {depth : ℕ} {s : S} (h : deep s < depth) :
    (∀ n, Nest opens s n → search opens depth s ≤ n) ∧ ∀ n : ℕ, search opens depth s = n → Nest opens s n := by
  induction depth generalizing s with
  | zero => omega
  | succ depth ih =>
    have inner {l : List S} (hl : ∀ t ∈ l, deep t < depth) :
        (∀ n, Loops opens l n → (l.map fun t => 1 + search opens depth t).sum ≤ n) ∧
          ∀ n : ℕ, (l.map fun t => 1 + search opens depth t).sum = n → Loops opens l n := by
      induction l with
      | nil => exact ⟨fun n _ => by simp, fun n e => by
          have : n = 0 := by simpa using e.symm
          exact this ▸ .none⟩
      | cons t l il =>
        have ht := ih (hl t (by simp)); have hl := il fun u hu => hl u (by simp [hu])
        refine ⟨?_, fun n e => ?_⟩
        · rintro _ (_ | ⟨o, i, r⟩)
          simp only [List.map_cons, List.sum_cons, Nat.cast_add, Nat.cast_one]
          exact add_le_add (add_le_add le_rfl (ht.1 _ ⟨_, o, i⟩)) (hl.1 _ r)
        · simp only [List.map_cons, List.sum_cons] at e
          obtain ⟨a, b, ea, eb, rfl⟩ := WithTop.add_eq_coe.1 e
          obtain ⟨c, d, ec, ed, rfl⟩ := WithTop.add_eq_coe.1 ea.symm
          obtain ⟨g, o, i⟩ := ht.2 d ed.symm
          have : c = 1 := WithTop.coe_injective ec
          exact this ▸ .loop o i (hl.2 b eb.symm)
    have small {l} (hl : l ∈ opens s) : ∀ t ∈ l, deep t < depth := fun t ht => by have := less s l hl t ht; omega
    refine ⟨fun n ⟨l, hl, x⟩ => (iInf₂_le l hl).trans ((inner (small hl)).1 n x), fun n e => ?_⟩
    have some : ∃ l ∈ opens s, (l.map fun t => 1 + search opens depth t).sum ≤ n := by
      by_contra no; push Not at no
      have : ((n + 1 : ℕ) : ℕ∞) ≤ search opens (depth + 1) s := le_iInf₂ fun l hl => by
        have := no l hl; simpa using Order.add_one_le_of_lt this
      rw [e] at this; exact absurd (by exact_mod_cast this : n + 1 ≤ n) (by omega)
    obtain ⟨l, hl, le⟩ := some
    exact ⟨l, hl, (inner (small hl)).2 n (le_antisymm le (e ▸ iInf₂_le l hl))⟩

/-- **Two loops that can be one are never better apart.** Let `both` hold what two scopes hold, so that it may be opened as the two are,
side by side. Then one loop with `both` in it has a nest with fewer loops than any two loops with the two scopes. -/
theorem joined {s t both : S} (side : ∀ a ∈ opens s, ∀ b ∈ opens t, a ++ b ∈ opens both) {rest : List S} {n : ℕ}
    (apart : Loops opens (s :: t :: rest) n) : ∃ m < n, Loops opens (both :: rest) m := by
  obtain _ | ⟨o, i, _ | ⟨p, j, r⟩⟩ := apart
  exact ⟨_, by omega, .loop (side _ o _ p) (i.append j) r⟩

end NormalForm.Core.FewestLoops
