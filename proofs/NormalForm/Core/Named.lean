import NormalForm.Core.Box
import NormalForm.Core.Nest
import NormalForm.Core.Partition
import NormalForm.Core.Parts
import NormalForm.Facts
import NormalForm.OneToOne

/-!
# Old results from the small theory

A trial. The first three statements are the old ones, word for word, and their proofs go through `NormalForm.Core`. The
last is not: the small theory has the question of `stairs_fill` and not its formula.
-/

namespace NormalForm.Core

open Finset

/-! ### `box_unique`, and so `box_sides` -/

lemma mem_old {m : ℕ} {d : Point m} : ∀ {s : List (Point m × ℕ)} {p : Point m}, Mem p d s ↔ p ∈ cells d s
  | [], p => by simp [mem_nil, cells]
  | (v, n) :: s, p => by simp only [NormalForm.mem_cons, mem_cells, mem_old (s := s)]

lemma good_old {m : ℕ} : ∀ {s : List (Point m × ℕ)}, Independent s → (∀ x ∈ s, 2 ≤ x.2) → (∀ x ∈ s, 0 < x.1) →
    s.Pairwise (·.1 < ·.1) → Good s
  | [], _, _, _, _ => trivial
  | (v, n) :: s, ind, two, pos, rising => by
    have ⟨after, rising⟩ := List.pairwise_cons.1 rising
    exact ⟨pos _ List.mem_cons_self, two _ List.mem_cons_self, after,
      fun p hp k hq => ind.apart (mem_old.2 hp) (mem_old.2 hq),
      good_old ind.tail (fun x h => two x (List.mem_cons_of_mem _ h)) (fun x h => pos x (List.mem_cons_of_mem _ h)) rising⟩

theorem old_box_unique : Statement.box_unique := fun m b c pb pc cb cc same => by
  have good {b : Box m} (proper : b.Proper) (canonical : b.Canonical) : Good b.sides :=
    good_old (s := b.sides) proper.1 proper.2 canonical.1 canonical.2
  have e : (b.corner, b.sides) = (c.corner, c.sides) := box_one (good pb cb) (good pc cc)
    (Finset.ext fun p => (mem_old (d := b.corner)).symm.trans ((same p).trans (mem_old (d := c.corner))))
  cases b; cases c; simp_all

/-- That every box has a canonical spelling is not in the small theory: `box_exists` stays as it is. -/
example : Statement.box_sides := fun m b c hb hc same => by
  obtain ⟨b', pb, cb, sb, eb⟩ := box_exists m b hb
  obtain ⟨c', pc, cc, sc, ec⟩ := box_exists m c hc
  obtain rfl := old_box_unique m b' c' pb pc cb cc fun p => (sb p).symm.trans ((same p).trans (sc p))
  exact eb.symm.trans ec

/-! ### `work_by_groups` -/

example : Statement.work_by_groups := by
  intro ι κ γ _ group of r g reads
  let S (c : γ) : Set ({i // group i = c} → ℕ) := tripsOf fun i => r i
  let f (c : γ) (y : {i // group i = c} → ℕ) (k : {k // of k = c}) : ℤ := inGroup group c (g k) y
  by_cases pos : ∀ i, 0 < r i
  · have split := injOn_pi (S := S) ⟨fun c i => 0, fun c _ i => pos i⟩ f
    rw [and_iff_right pos, workRepeats_iff, not_iff_comm, not_exists]
    simp only [workRepeats_iff, not_not]
    refine split.symm.trans ⟨fun h x hx y hy same => ?_, fun h x hx y hy same => ?_⟩
    · have := h (x₁ := fun c i => x i) (fun c _ i => hx i) (x₂ := fun c i => y i) (fun c _ i => hy i)
        (funext fun c => funext fun ⟨k, hk⟩ => by
          have at_ (z : ι → ℕ) : inGroup group c (g k) (fun i => z i) = g k z :=
            reads k _ _ fun j hj => dite_eq_left (hj.trans hk)
          exact (at_ x).trans ((congrFun same k).trans (at_ y).symm))
      exact funext fun i => congrFun (congrFun this (group i)) ⟨i, rfl⟩
    · have := h (x₁ := fun i => x (group i) ⟨i, rfl⟩) (fun i => hx _ trivial ⟨i, rfl⟩)
        (x₂ := fun i => y (group i) ⟨i, rfl⟩) (fun i => hy _ trivial ⟨i, rfl⟩) (funext fun k => by
          have at_ (z : ∀ c, {i // group i = c} → ℕ) : g k (fun i => z (group i) ⟨i, rfl⟩) = f (of k) (z (of k)) ⟨k, rfl⟩ :=
            reads k _ _ fun j (hj : group j = of k) => by
              have (c) (h : group j = c) : z (group j) ⟨j, rfl⟩ = z c ⟨j, h⟩ := by subst h; rfl
              rw [dite_eq_left hj, this _ hj]
          exact (at_ x).trans ((congrFun (congrFun same (of k)) ⟨k, rfl⟩).trans (at_ y).symm))
      funext c ⟨i, hi⟩
      subst hi
      exact congrFun this i
  · refine iff_of_false (fun ⟨x, hx, _⟩ => pos fun i => (hx i).pos) fun h => pos h.1

/-! ### `stairs_fill`: the question, for any number of loops, and not its formula -/

example {ι : Type} (n : ℕ) (parts : Finset ι) (part : ι → Finset (Trip n)) (h : Level n (parts.biUnion part)) :
    (∀ i ∈ parts, part i \ (readNest n (parts.biUnion part)).trips = ∅) ∧
      (readNest n (parts.biUnion part)).trips \ parts.biUnion part = ∅ :=
  (judged rfl).1 (Option.isSome_iff_exists.2 ⟨_, nest_finds h⟩)

end NormalForm.Core
