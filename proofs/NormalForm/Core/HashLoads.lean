import NormalForm.Core.HashLimits

/-!
# A kernel that loads a buffer it stores

A load of a cell that the kernel stores is one of two things: what the cell held as the kernel came in, or what the kernel stores
there. A reading says which. Here are two of them. What is proved holds for both.
-/

namespace NormalForm.Core.Hash

/-- A load of what a cell held before the kernel ran. The buffer of a leaf says which of the two is read. -/
def came (c : Cell) : Cell := ⟨(2 * c.buffer : ℕ), c.place⟩
/-- A load of what the kernel stores in the cell. -/
def back (c : Cell) : Cell := ⟨(2 * c.buffer + 1 : ℕ), c.place⟩

/-- A table with links: each stored cell with its term, whose leaves are `came c` and `back c`. -/
abbrev Linked := List (Cell × Term)

/-- **By value:** a load of a cell that the kernel stores anywhere is a load of the stored value. -/
def byValue (K : Kernel) : Option Linked := K.run.map fun T =>
  T.map fun e => (e.1, map (fun c => if c ∈ T.map Prod.fst then back c else came c) e.2)

mutual
/-- `Stmt.run`, where a load knows what is stored ahead of it. -/
def inTurn (read : List Cell → Cell → Cell) (K : Kernel) (at_ : List (Name × ℤ)) (p : List Held × Linked) : Stmt → Option (List Held × Linked)
  | .loop a extent range body => (range.elim (some (extent : ℤ)) (Index.eval at_)).bind fun trips =>
      if trips < 1 ∨ (extent : ℤ) < trips then none else
      (List.range trips.toNat).foldlM (init := p) fun p (t : ℕ) => (inTurns read K ((a, (t : ℤ)) :: at_) p body).map fun q =>
        (q.1.filter fun h => h.over.contains a || p.1.any (·.name = h.name), q.2)
  | .load v b index => (cellAt K.inputs at_ b index).map fun c => (⟨v, .leaf (read (p.2.map Prod.fst) c), []⟩ :: p.1, p.2)
  | s => (s.run K at_ p.1).map fun q => (q.1, p.2 ++ q.2)
def inTurns (read : List Cell → Cell → Cell) (K : Kernel) (at_ : List (Name × ℤ)) (p : List Held × Linked) : List Stmt → Option (List Held × Linked)
  | [] => some p
  | s :: rest => (inTurn read K at_ p s).bind fun p => inTurns read K at_ p rest
end

/-- **In order:** a load of a cell reads the stored value where the store ran ahead of it, and otherwise what came in. -/
def inOrderOf (K : Kernel) : Option Linked :=
  (inTurns (fun stored c => if c ∈ stored then back c else came c) K [] ([], []) K.body).map Prod.snd

mutual
private theorem inTurn_run (K : Kernel) (at_ : List (Name × ℤ)) (p : List Held × Linked) : ∀ s : Stmt,
    inTurn (fun _ c => c) K at_ p s = (s.run K at_ p.1).map fun q => (q.1, p.2 ++ q.2)
  | .loop a extent range body => by
    have all : ∀ (ts : List ℕ) (q : List Held × Linked), ts.foldlM (init := (q.1, p.2 ++ q.2)) (fun p (t : ℕ) =>
        (inTurns (fun _ c => c) K ((a, (t : ℤ)) :: at_) p body).map fun q =>
          (q.1.filter fun h : Held => h.over.contains a || p.1.any (·.name = h.name), q.2)) =
        (ts.foldlM (init := q) fun p (t : ℕ) => (runAll K ((a, (t : ℤ)) :: at_) p.1 body).bind fun q =>
          some (q.1.filter fun h : Held => h.over.contains a || p.1.any (·.name = h.name), p.2 ++ q.2)).map
            fun q => (q.1, p.2 ++ q.2) := by
      refine fun ts => ts.rec (fun _ => rfl) fun t ts ih q => ?_
      simp only [List.foldlM_cons, inTurns_run K _ _ body]
      cases runAll K ((a, (t : ℤ)) :: at_) q.1 body; · rfl
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, ← ih, List.append_assoc, inTurns_run K _ _ body]
    have start : p = (p.1, p.2 ++ []) := by simp
    rcases range with _ | e <;> simp only [inTurn, Stmt.run, Option.elim, Option.bind_eq_bind, Option.bind_some]
    on_goal 2 => cases Index.eval at_ e; · rfl
    all_goals (try simp only [Option.bind_some]); split; · rfl
    all_goals conv_lhs => rw [start]
    all_goals exact all _ (p.1, [])
  | .load v b index => by simp [inTurn, Stmt.run]; cases cellAt K.inputs at_ b index <;> simp
  | .assign .. | .choose .. | .accum .. | .write .. => rfl
private theorem inTurns_run (K : Kernel) (at_ : List (Name × ℤ)) (p : List Held × Linked) : ∀ l : List Stmt,
    inTurns (fun _ c => c) K at_ p l = (runAll K at_ p.1 l).map fun q => (q.1, p.2 ++ q.2)
  | [] => by simp [inTurns, runAll]
  | s :: rest => by
    rw [inTurns, inTurn_run K at_ p s, runAll]
    cases s.run K at_ p.1 with
    | none => rfl
    | some q => simp only [Option.map_some, Option.bind_some, inTurns_run K at_ _ rest]; cases h : runAll K at_ q.1 rest <;> simp [h]
end

/-- **This is how a kernel runs.** Where a load does not ask what is stored, it is `Kernel.run`. -/
theorem turns_run (K : Kernel) : (inTurns (fun _ c => c) K [] ([], []) K.body).map Prod.snd = K.run := by
  rw [inTurns_run, Kernel.run]; cases runAll K [] [] K.body <;> simp

namespace Model
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V)

/-- The model in which a load of a stored cell stands for the value `σ` gives that cell. It has all the laws, whatever `σ` is. -/
def linked (σ : Cell → V) : Model V :=
  { A with load := fun c => if (c.buffer : ℕ) % 2 = 0 then A.load ⟨((c.buffer : ℕ) / 2 : ℕ), c.place⟩ else σ ⟨((c.buffer : ℕ) / 2 : ℕ), c.place⟩ }

/-- The values of the stored cells, after `n` rounds. -/
def solve (T : Linked) : ℕ → Cell → V
  | 0, _ => 0
  | n + 1, c => ((T.lookup c).map (A.linked (solve T n)).hash).getD 0

/-- `σ` gives every stored cell the value of its term, with `σ` for the loads of stored cells. -/
def Solves (T : Linked) (σ : Cell → V) : Prop := ∀ e ∈ T, σ e.1 = (A.linked σ).hash e.2

private theorem eval_leaves {α : Type} {f g : α → V} : ∀ {t : Expr α}, (∀ c ∈ leaves t, f c = g c) → A.eval f t = A.eval g t := by
  intro t; induction t <;> simp_all [leaves, eval, or_imp, forall_and]
private theorem linked_leaves {σ τ : Cell → V} {t : Term} (h : ∀ c, back c ∈ leaves t → σ c = τ c) : (A.linked σ).hash t = (A.linked τ).hash t := by
  have ops (σ : Cell → V) (t : Term) : (A.linked σ).hash t = A.eval (A.linked σ).load t := by
    unfold hash; generalize (A.linked σ).load = f; induction t <;> simp_all [eval] <;> rfl
  rw [ops, ops]
  refine A.eval_leaves fun c hc => ?_
  obtain ⟨b, p⟩ := c
  by_cases even : (b : ℕ) % 2 = 0
  · simp only [linked, even, ite_true]
  · have odd : ∀ n : ℕ, ¬n % 2 = 0 → 2 * (n / 2) + 1 = n := by omega
    simp only [linked, even, ite_false]
    exact h _ (by rw [back]; simpa only [odd b even] using hc)

/-- No cell depends on itself: every link goes to a stored cell with a lower rank. -/
def Down (T : Linked) (rank : Cell → ℕ) : Prop := ∀ e ∈ T, ∀ c, back c ∈ leaves e.2 → c ∈ T.map Prod.fst ∧ rank c < rank e.1

/-- **Such a table has values,** and so many rounds find them. -/
theorem solve_solves {T : Linked} (one : (T.map Prod.fst).Nodup) {rank : Cell → ℕ} (down : Down T rank)
    {n : ℕ} (enough : ∀ e ∈ T, rank e.1 < n) : A.Solves T (A.solve T n) := by
  have at_ {e : Cell × Term} (he : e ∈ T) (n : ℕ) : A.solve T (n + 1) e.1 = (A.linked (A.solve T n)).hash e.2 := by
    rw [solve, show T.lookup e.1 = some e.2 from ?_]; · rfl
    obtain ⟨u, hu⟩ := Option.isSome_iff_exists.1 (List.lookup_isSome_iff.2 ⟨e, he, beq_self_eq_true e.1⟩)
    obtain ⟨l, r, eq, -⟩ := List.lookup_eq_some_iff.1 hu
    rw [hu, congrArg Prod.snd (List.inj_on_of_nodup_map one he (show (e.1, u) ∈ T by simp [eq]) rfl)]
  have still : ∀ n, ∀ e ∈ T, rank e.1 < n → A.solve T (n + 1) e.1 = A.solve T n e.1 := by
    intro n
    induction n with
    | zero => intro _ _ h; omega
    | succ n ih =>
      intro e he h
      rw [at_ he, at_ he]
      refine A.linked_leaves fun c hc => ?_
      obtain ⟨mem, lt⟩ := down e he c hc
      obtain ⟨d, hd, rfl⟩ := List.mem_map.1 mem
      exact ih d hd (by omega)
  exact fun e he => (still n e he (enough e he)).symm.trans (at_ he n)

/-- **The laws, with loads of stored cells.** Take two tables with the same cells, whose terms are equal by the laws with a load of a stored
cell as a load like any other. All cells have one value in both. So only which of the two a load reads is in the meaning, and no order. -/
theorem one_value {T U : Linked} (same : ∀ e ∈ T, ∃ u, (e.1, u) ∈ U ∧ Equal e.2 u) {rank : Cell → ℕ} (down : Down T rank)
    {σ τ : Cell → V} (hσ : A.Solves T σ) (hτ : A.Solves U τ) : ∀ e ∈ T, σ e.1 = τ e.1 := by
  suffices h : ∀ n, ∀ e ∈ T, rank e.1 < n → σ e.1 = τ e.1 from fun e he => h _ e he (Nat.lt_succ_self _)
  intro n
  induction n with
  | zero => intro _ _ h; omega
  | succ n ih =>
    intro e he h
    obtain ⟨u, hu, eq⟩ := same e he
    rw [hσ e he, hτ _ hu, ← (A.linked τ).one_hash eq]
    refine A.linked_leaves fun c hc => ?_
    obtain ⟨mem, lt⟩ := down e he c hc
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 mem
    exact ih d hd (by omega)

end Model
end NormalForm.Core.Hash
