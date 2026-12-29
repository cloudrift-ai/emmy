import NormalForm.Core.Corners

/-!
# A fingerprint on the cells at the corners

The cells that are kept are a function of the set of stored cells, and so of the table. Here is that function for a kernel, that no
loop order is in it, and what it keeps of a box.
-/

namespace NormalForm.Core.Corners

open Finset Hash
attribute [-instance] List.LE' List.instLinearOrder

variable {n : ℕ} {α κ : Type} [DecidableEq κ]

/-- A list of `n` whole numbers as a cell. -/
def spot (n : ℕ) (l : List ℤ) : Fin n → ℤ := fun k => l.getD k 0
/-- The places of all that is of one kind with `a`. -/
def shape (kind : α → κ) (key : α → List ℤ) (l : List α) (a : α) : Finset (Fin (key a).length → ℤ) :=
  ((l.filter fun b => kind b = kind a ∧ (key b).length = (key a).length).map fun b => spot _ (key b)).toFinset
/-- **What is kept of a list,** where each thing has a kind and a place. For stored cells these are the buffer and the index. For the
operands of a sum they are nothing, and the integers of all the cells that the operand loads (`Tree.key`). -/
noncomputable def sample (kind : α → κ) (key : α → List ℤ) (l : List α) : List α :=
  l.filter fun a => spot _ (key a) ∈ kept (shape kind key l a)

/-- **The order of the list is not read.** So a sum keeps the same operands whatever loops it is written with. -/
theorem sample_perm (kind : α → κ) (key : α → List ℤ) {l l' : List α} (h : l.Perm l') :
    (sample kind key l).Perm (sample kind key l') := by
  have same a : shape kind key l a = shape kind key l' a := List.toFinset_eq_of_perm _ _ ((h.filter _).map _)
  unfold sample; simp only [same]; exact h.filter _

/-! ### Kernels -/

variable {V W : Type} [AddCommGroup V] [Module ℚ V] [AddCommMonoid W] (A : Model V) (place : Cell → V → W)

/-- The stored cells that are kept. -/
noncomputable def cellsKept (L : Linked) : Linked := sample (·.1.buffer) (·.1.place) L
/-- The choice of the shrunk fingerprint: a cell is kept if it is at a corner of what its buffer stores. -/
noncomputable def atCorners (T : List (Cell × Tree)) (c : Cell) : Bool := c ∈ (sample (·.1.buffer) (·.1.place) T).map Prod.fst
/-- **The fingerprint on the kept cells.** The hash of each is asked for, and a load of a stored cell asks for the hash of that cell,
kept or not. By `demand` this is the hash of the term of the cell. -/
noncomputable def asked (L : Linked) : W := ((cellsKept L).map fun e => place e.1 (A.solve L L.length e.1)).sum

private lemma lookup_perm {β : Type} {l l' : List (Cell × β)} (h : l.Perm l') (one : (l.map Prod.fst).Nodup) (c : Cell) :
    l.lookup c = l'.lookup c := by
  induction h with
  | nil => rfl
  | cons x _ ih => obtain ⟨x, _⟩ := x; simp only [List.lookup_cons, ih (List.nodup_cons.1 one).2]
  | swap x y l =>
    simp only [List.map_cons, List.nodup_cons, List.mem_cons, not_or] at one
    obtain ⟨x, _⟩ := x; obtain ⟨y, _⟩ := y
    simp only [List.lookup_cons]
    cases hx : c == x <;> cases hy : c == y <;> try rfl
    exact absurd ((beq_iff_eq.1 hy).symm.trans (beq_iff_eq.1 hx)) one.1.1
  | trans h _ ih ih' => exact (ih one).trans (ih' ((h.map _).nodup_iff.1 one))

/-- **No loop order is needed.** Take two kernels whose cells have, in any order, terms equal by the laws, each load with its mark. They
keep the same cells and have one fingerprint on them, whatever `C` is read in the written order. Nothing is asked of the loops. -/
theorem no_order {T U : Linked} (one : (T.map Prod.fst).Nodup)
    (same : (T.map fun e => (e.1, spell e.2)).Perm (U.map fun e => (e.1, spell e.2))) (C : Cell → Bool) :
    let L (T : Linked) := link C (T.map fun e => (e.1, Statement.term (spell e.2)))
    (cellsKept (L T)).Perm (cellsKept (L U)) ∧ asked A place (L T) = asked A place (L U) := by
  intro L
  have clean := same.map fun e => (e.1, Statement.term e.2)
  simp only [List.map_map, Function.comp_def] at clean
  have perm : (L T).Perm (L U) := by simp only [L, link, (clean.map Prod.fst).mem_iff]; exact clean.map _
  have value : ∀ n, A.solve (L T) n = A.solve (L U) n := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => funext c; rw [Model.solve, Model.solve, ih, lookup_perm perm (by simpa [L, link, Function.comp_def] using one)]
  have cells := sample_perm (fun e : Cell × Term => e.1.buffer) (·.1.place) perm
  exact ⟨cells, by rw [asked, asked, value, perm.length_eq]; exact (cells.map _).sum_eq⟩

/-! ### On a box -/

/-- **Of a box the first two and the last two cells along each coordinate are kept.** So on a box this is what the first two and the last
two trips of each loop store, where the loops are the coordinates of the store. -/
theorem kept_main {s t : Fin n → ℤ} (some_ : ∀ k, s k < t k) {S : Finset (Fin n → ℤ)} (box : ∀ p, p ∈ S ↔ ∀ k, s k ≤ p k ∧ p k < t k)
    (p : Fin n → ℤ) : p ∈ kept S ↔ ∀ k, (s k ≤ p k ∧ p k < t k) ∧ (p k < s k + 2 ∨ t k ≤ p k + 2) := by
  have at_ c : c ∈ corners S ↔ ∀ k, c k = s k ∨ c k = t k - 1 := by
    rw [mem_corners, box]
    constructor
    · rintro ⟨hc, w, hw⟩ k
      by_contra no
      have step (d : ℤ) (hd : d = 1 ∨ d = -1) : 0 < w k * d := by
        have := hw (c + Pi.single k d) ((box _).2 fun i => by
          have := hc i; by_cases e : i = k
          · subst e; simp only [Pi.add_apply, Pi.single_eq_same]; omega
          · simpa [e] using this) (by simp; omega)
        simpa [dotProduct_add] using this
      linarith [step 1 (.inl rfl), step (-1) (.inr rfl)]
    · intro h
      refine ⟨fun k => by have := h k; have := some_ k; omega, fun k => if c k = s k then 1 else -1, fun p hp ne => ?_⟩
      have hp := (box p).1 hp
      obtain ⟨k, hk⟩ := Function.ne_iff.1 ne
      refine sum_lt_sum (fun k _ => ?_) ⟨k, mem_univ k, ?_⟩ <;> have := h k <;> have := hp k <;> dsimp only <;> split_ifs <;> omega
  rw [kept, around, mem_filter, box]
  constructor
  · rintro ⟨hp, c, hc, near⟩ k
    have := (at_ c).1 hc k; have := abs_le.1 (near k)
    exact ⟨hp k, by omega⟩
  · refine fun h => ⟨fun k => (h k).1, fun k => if p k < s k + 2 then s k else t k - 1, (at_ _).2 fun k => by split_ifs <;> simp, fun k => ?_⟩
    have := h k; dsimp only; split_ifs <;> rw [abs_le] <;> omega

end NormalForm.Core.Corners
