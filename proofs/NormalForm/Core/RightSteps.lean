import NormalForm.Core.AnyOrder
import NormalForm.Core.HashLoads

/-!
# A body that is reached by right steps computes the table of the kernel

A writer changes a kernel step by step. Each step is right where one question is answered yes: is each old term what the new one means,
by the laws? If all steps are, the last body computes the table of the kernel. Nothing is run and nothing is compared. So where the
questions are answered for every size, the body is right at every size.
-/

namespace NormalForm.Core.Hash

/-- **A right step.** A part of a term is a pair: how it is written, and what it means. The two are one, or it is written as a load of a
cell that the new body stores with that meaning. By the laws the old term is what the new one means. The new body may store more. -/
def Step (T U : Linked) : Prop := ∀ e ∈ T, ∃ w : Expr (Term × Term), (e.1, fill Prod.fst w) ∈ U ∧ Equal e.2 (fill Prod.snd w) ∧
  ∀ p ∈ leaves w, p.1 = p.2 ∨ ∃ c, p.1 = .leaf (back c) ∧ (c, p.2) ∈ U

variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V)

private theorem came_or_back (l : Cell) : let c : Cell := ⟨((l.buffer : ℕ) / 2 : ℕ), l.place⟩; came c = l ∨ back c = l := by
  obtain ⟨b, p⟩ := l; simp only [came, back, Cell.mk.injEq, and_true]; exact (by omega : ∀ n : ℕ, 2 * (n / 2) = n ∨ 2 * (n / 2) + 1 = n) b

/-- Values that fit the new body fit the old one. -/
private theorem step_solves {T U : Linked} (h : Step T U) {σ : Cell → V} (hσ : A.Solves U σ) : A.Solves T σ := fun e he => by
  obtain ⟨w, hw, eq, parts⟩ := h e he
  rw [hσ _ hw, (A.linked σ).one_hash eq]
  have load (c : Cell) : (A.linked σ).hash (.leaf (back c)) = σ c := by
    simp [Model.hash, Model.eval, Model.linked, back, Nat.add_div]
  have each p (hp : p ∈ leaves w) : (A.linked σ).hash p.1 = (A.linked σ).hash p.2 := by
    rcases parts p hp with e | ⟨c, e, hc⟩
    · rw [e]
    · rw [e, load, hσ _ hc]
  unfold Model.hash at each ⊢
  rw [Model.eval_fill, Model.eval_fill]
  exact Model.eval_leaves _ each

/-- What a machine stores for a statement, from what the cells hold by then. -/
def store (e : Cell × Term) (held : Cell → V) : V := A.eval (fun l => held ⟨((l.buffer : ℕ) / 2 : ℕ), l.place⟩) e.2

/-- **The body computes the table of the kernel.** `K` is the kernel, in which no cell depends on itself, and right steps lead from it to the
body `B`. In `B` no cell is stored twice, every load of a stored cell is behind the store, and no load asks for what a cell held before
its store. Then `B`, run in its order, leaves in each cell of `K` the value it has there. It holds in every model. With `symbols` for
the model, one value is one computation. No step asks how many trips there are, so at every size the same questions are asked. -/
theorem steps_right {K B : Linked} (reached : Relation.ReflTransGen Step K B) {rank : Cell → ℕ} (down : Model.Down K rank)
    (once : (B.map Prod.fst).Nodup) (behind : Behind Prod.fst (fun e c => back c ∈ leaves e.2) B)
    (old : ∀ e ∈ B, ∀ c, came c ∈ leaves e.2 → c ∉ B.map Prod.fst) {τ : Cell → V} (hτ : A.Solves K τ) :
    ∀ e ∈ K, run Prod.fst (store A) B A.load e.1 = τ e.1 := by
  let σ := run Prod.fst (store A) B A.load
  -- The run fits the equations of the body.
  have fits : A.Solves B σ := fun e he => by
    have run_ := run_solves (cell := Prod.fst) (value := store A) (loads := fun e c => came c ∈ leaves e.2 ∨ back c ∈ leaves e.2)
      (fun x T U h => A.eval_leaves fun l hl => h _ (by
        rcases came_or_back l with e | e
        · exact .inl (by rw [e]; exact hl)
        · exact .inr (by rw [e]; exact hl))) A.load once
      (fun x later suf c hc => hc.elim (fun hc mem => old x (suf.subset List.mem_cons_self) c hc ((suf.map _).subset mem))
        fun hc => behind x later suf c hc) e he
    refine run_.trans ?_
    rw [A.linked_hash]
    refine A.eval_leaves fun l hl => ?_
    by_cases even : (l.buffer : ℕ) % 2 = 0
    · simp only [Model.linked, even, ite_true]
      exact run_off _ (old e he _ (by
        rcases came_or_back l with e | e
        · rw [e]; exact hl
        · exact absurd even ((by omega : ∀ n : ℕ, 2 * (n / 2) + 1 = n → ¬n % 2 = 0) _ (congrArg Cell.buffer e))))
    · simp only [Model.linked, even, ite_false]; rfl
  -- So it fits those of every body before it, back to the kernel, which have one solution.
  have back_ : A.Solves K σ := by
    clear down hτ
    induction reached using Relation.ReflTransGen.head_induction_on with
    | refl => exact fits
    | head h _ ih => exact step_solves A h ih
  exact A.one_value (fun e he => ⟨e.2, he, .refl _⟩) down back_ hτ

/-- **At every size `n`:** `for i in 0..n: O[i] = exp(A[0]) * X[i]`, and the body in which `exp(A[0])` has a name. Buffers: `A`, `X`, `O`, and
`N` for the name. One step reaches it, whatever `n` is. -/
example (n : ℕ) (f : Function) :
    let value : Term := .call f (.leaf (came ⟨0, [0]⟩))
    let x (i : ℕ) : Term := .leaf (came ⟨1, [(i : ℤ)]⟩)
    Step ((List.range n).map fun i : ℕ => (⟨2, [(i : ℤ)]⟩, .mul value (x i)))
      ((⟨3, [0]⟩, value) :: (List.range n).map fun i : ℕ => (⟨2, [(i : ℤ)]⟩, .mul (.leaf (back ⟨3, [0]⟩)) (x i))) := by
  intro value x e he
  obtain ⟨i, hi, rfl⟩ := List.mem_map.1 he
  refine ⟨.mul (.leaf (.leaf (back ⟨3, [0]⟩), value)) (.leaf (x i, x i)), .tail _ (List.mem_map.2 ⟨i, hi, rfl⟩), .refl _, ?_⟩
  simp [leaves]

end NormalForm.Core.Hash
