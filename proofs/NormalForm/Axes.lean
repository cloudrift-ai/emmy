import Mathlib.Data.Set.Lattice.Indexed

/-!
# The common cut of an axis

A store that reads an axis in digits cuts it into blocks. This says when the blocks of several stores have one cut in common.
-/

namespace NormalForm

/-- The blocks of `d` numbers in `0..n` stand inside the blocks of `e`, or those of `e` inside those of `d`. -/
def BlocksNest (n d e : ℕ) : Prop :=
  (∀ x < n, ∀ y < n, x / d = y / d → x / e = y / e) ∨ ∀ x < n, ∀ y < n, x / e = y / e → x / d = y / d

/-! ## What is proved -/

namespace Statement

/-- **The common cut of an axis.** Each store cuts the range `0..n` into whole blocks of some sizes. A cut that has the blocks
of every store exists exactly when of any two sizes one divides the other. The least one is all the sizes together. -/
def cuts_common : Prop :=
  ∀ (n : ℕ) (σ : Type) (cut : σ → Set ℕ), 0 < n → (∀ s, ∀ d ∈ cut s, d ∣ n) →
    let common := {C : Set ℕ | (∀ s, cut s ⊆ C) ∧ ∀ d ∈ C, ∀ e ∈ C, BlocksNest n d e}
    (common.Nonempty ↔ ∀ d ∈ ⋃ s, cut s, ∀ e ∈ ⋃ s, cut s, d ∣ e ∨ e ∣ d) ∧
    (common.Nonempty → IsLeast common (⋃ s, cut s))

end Statement

/-! ## The proofs -/

theorem cuts_common : Statement.cuts_common := fun n σ cut hn whole => by
  have nest {d e : ℕ} (hd : d ∣ n) (he : e ∣ n) : (∀ x < n, ∀ y < n, x / d = y / d → x / e = y / e) ↔ d ∣ e := by
    have := Nat.pos_of_dvd_of_pos hd hn
    have := Nat.pos_of_dvd_of_pos he hn
    refine ⟨fun h => ?_, fun ⟨k, hk⟩ x _ y _ same => by rw [hk, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, same]⟩
    rcases (Nat.le_of_dvd hn he).eq_or_lt with rfl | lt
    · exact hd
    by_contra no
    have step := h (e - 1) (by omega) e lt (by
      have := Nat.succ_div_of_not_dvd (a := e - 1) (b := d) (by rwa [Nat.sub_add_cancel (by omega)])
      rw [Nat.sub_add_cancel (by omega)] at this
      exact this.symm)
    rw [Nat.div_self (by omega), Nat.div_eq_of_lt (by omega)] at step
    omega
  have all {d} (hd : d ∈ ⋃ s, cut s) : d ∣ n := by obtain ⟨s, hs⟩ := Set.mem_iUnion.1 hd; exact whole s d hs
  intro common
  have iff : common.Nonempty ↔ ∀ d ∈ ⋃ s, cut s, ∀ e ∈ ⋃ s, cut s, d ∣ e ∨ e ∣ d := by
    refine ⟨fun ⟨C, sub, h⟩ d hd e he => ?_, fun h => ⟨_, Set.subset_iUnion cut, fun d hd e he => ?_⟩⟩
    · have := h d (Set.iUnion_subset sub hd) e (Set.iUnion_subset sub he)
      exact this.imp (nest (all hd) (all he)).1 (nest (all he) (all hd)).1
    · exact (h d hd e he).imp (nest (all hd) (all he)).2 (nest (all he) (all hd)).2
  exact ⟨iff, fun some => ⟨⟨Set.subset_iUnion cut, fun d hd e he =>
    (iff.1 some d hd e he).imp (nest (all hd) (all he)).2 (nest (all he) (all hd)).2⟩, fun _ h => Set.iUnion_subset h.1⟩⟩

end NormalForm
