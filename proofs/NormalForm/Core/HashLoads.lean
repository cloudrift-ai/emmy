import NormalForm.Core.HashLimits

/-!
# A kernel that loads a buffer it stores

A load of a cell that the kernel stores is one of two things: what the cell held as the kernel came in, or what the kernel stores
there. The rule says which. Then the cells have terms, and no order is left.
-/

namespace NormalForm.Core.Hash

/-- A load of what a cell held before the kernel ran. The buffer of a leaf says which of the two is read. -/
def came (c : Cell) : Cell := ⟨(2 * c.buffer : ℕ), c.place⟩
/-- A load of what the kernel stores in the cell. -/
def back (c : Cell) : Cell := ⟨(2 * c.buffer + 1 : ℕ), c.place⟩

/-- A table with links: each stored cell with its term, whose leaves are `came c` and `back c`. -/
abbrev Linked := List (Cell × Term)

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

/-- **The marks of a kernel:** its stored cells in the order it is written, where `back c` is a load of a cell whose store ran ahead of the
load, and `came c` any other. No term is computed for them, only indices. -/
def marks (K : Kernel) : Option Linked :=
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

/-! ### The rule -/

/-- The term of `a` loads the stored cell `b`, wherever the store of `b` stands. -/
def Loads (T : Linked) (a b : Cell) : Prop := b ∈ T.map Prod.fst ∧ ∃ t, (a, t) ∈ T ∧ (came b ∈ leaves t ∨ back b ∈ leaves t)

/-- A cell on a cycle of such loads, or one that leads to a cycle. **The rule** reads these cells in the written order. -/
def Endless (T : Linked) (c : Cell) : Prop := ∃ d, Relation.ReflTransGen (Loads T) c d ∧ Relation.TransGen (Loads T) d d

/-- **The rule.** A load of a stored cell reads the stored value. A cell in `C` is read as its mark says: what came in, where its store has
not run. The rule has in `C` the cells that are `Endless`. With no cell in `C` it is "by value", and with all it is "in order". -/
def link (C : Cell → Bool) (T : Linked) : Linked := T.map fun e => (e.1, map (fun l =>
  let c : Cell := ⟨((l.buffer : ℕ) / 2 : ℕ), l.place⟩; if (l.buffer : ℕ) % 2 = 0 ∧ c ∈ T.map Prod.fst ∧ C c = false then back c else l) e.2)

/-- The term with `f c` for a load of what is stored in `c`. -/
def put (f : Cell → Term) : Term → Term
  | .lit q => .lit q
  | .leaf l => let c : Cell := ⟨((l.buffer : ℕ) / 2 : ℕ), l.place⟩; if (l.buffer : ℕ) % 2 = 0 then .leaf c else f c
  | .add x y => .add (put f x) (put f y)
  | .sub x y => .sub (put f x) (put f y)
  | .neg x => .neg (put f x)
  | .mul x y => .mul (put f x) (put f y)
  | .max x y => .max (put f x) (put f y)
  | .div x y => .div (put f x) (put f y)
  | .call g x => .call g (put f x)

/-- **The term of a cell,** with every link written out, up to `n` deep. -/
def through (T : Linked) : ℕ → Cell → Term
  | 0, _ => .lit 0
  | n + 1, c => ((T.lookup c).map (put (through T n))).getD (.lit 0)

/-- Every mark is of a store that ran ahead. -/
def Ahead (T : Linked) : Prop := ∀ e ∈ T, ∀ c, back c ∈ leaves e.2 → c ∈ T.map Prod.fst ∧ (T.map Prod.fst).idxOf c < (T.map Prod.fst).idxOf e.1

private theorem put_leaves {f g : Cell → Term} {t : Term} (h : ∀ c, back c ∈ leaves t → f c = g c) : put f t = put g t := by
  induction t with
  | leaf l =>
    obtain ⟨b, p⟩ := l
    by_cases even : (b : ℕ) % 2 = 0
    · simp only [put, even, ite_true]
    · have odd : ∀ n : ℕ, ¬n % 2 = 0 → 2 * (n / 2) + 1 = n := by omega
      simp only [put, even, ite_false]
      exact h _ (by rw [back]; simp [odd b even, leaves])
  | _ => simp_all [put, leaves]
private theorem leaves_map {f : Cell → Cell} {t : Term} {l : Cell} : l ∈ leaves (map f t) ↔ ∃ k ∈ leaves t, f k = l := by
  induction t <;> simp_all [map, leaves, or_and_right, exists_or, eq_comm]

private theorem look {T : Linked} (one : (T.map Prod.fst).Nodup) {c : Cell} {t : Term} : T.lookup c = some t ↔ (c, t) ∈ T := by
  constructor
  · intro h; obtain ⟨l, r, eq, -⟩ := List.lookup_eq_some_iff.1 h; simp [eq]
  · intro h
    obtain ⟨u, hu⟩ := Option.isSome_iff_exists.1 (List.lookup_isSome_iff.2 ⟨_, h, beq_self_eq_true c⟩)
    obtain ⟨l, r, eq, -⟩ := List.lookup_eq_some_iff.1 hu
    have := congrArg Prod.snd (List.inj_on_of_nodup_map one h (show (c, u) ∈ T by simp [eq]) rfl)
    exact hu.trans (congrArg some this.symm)
private theorem keys (C : Cell → Bool) (T : Linked) : (link C T).map Prod.fst = T.map Prod.fst := by simp [link, Function.comp_def]
private theorem back_inj {b c : Cell} (h : back b = back c) : b = c := by
  obtain ⟨b, p⟩ := b; obtain ⟨c, q⟩ := c
  simp only [back, Cell.mk.injEq] at h ⊢; exact ⟨by have := h.1; change (2 * b + 1 : ℕ) = 2 * c + 1 at this; exact Nat.mul_left_cancel two_pos (Nat.succ_inj.1 this), h.2⟩

/-- **The rule is legal, and evaluation on demand gives the terms.** Let `C` hold every cell on a cycle, as the rule has it. Then the terms with their
links written out are there: each is its own term with those of the cells it loads. And a hash that asks for the hash of a stored cell
where it meets a link is the hash of that term. -/
theorem demand {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) {T : Linked} (one : (T.map Prod.fst).Nodup) (ahead : Ahead T)
    {C : Cell → Bool} (all : ∀ c, Relation.TransGen (Loads T) c c → C c) :
    let L := link C T
    (∀ e ∈ L, through L L.length e.1 = put (through L L.length) e.2) ∧ ∀ n c, A.hash (through L n c) = A.solve L n c := by
  classical
  intro L
  let E (a b : Cell) : Prop := ∃ e ∈ L, e.1 = a ∧ back b ∈ leaves e.2
  have edge {a b} (h : E a b) : Loads T a b ∧ (C b = false ∨ (T.map Prod.fst).idxOf b < (T.map Prod.fst).idxOf a) := by
    obtain ⟨_, he, rfl, hb⟩ := h
    obtain ⟨e, mem, rfl⟩ := List.mem_map.1 he
    obtain ⟨⟨k, p⟩, hk, eq⟩ := leaves_map.1 hb
    dsimp only at eq
    split_ifs at eq with h
    · obtain rfl := back_inj eq
      refine ⟨⟨h.2.1, e.2, mem, .inl ?_⟩, .inl h.2.2⟩
      have even : ∀ n : ℕ, n % 2 = 0 → 2 * (n / 2) = n := by omega
      simpa [came, even k h.1] using hk
    · rw [eq] at hk; exact ⟨⟨(ahead e mem b hk).1, e.2, mem, .inr hk⟩, .inr (ahead e mem b hk).2⟩
  -- On a cycle every cell is in `C`, so every link goes back in the order of the kernel.
  have down {a b} (h : Relation.TransGen E a b) : Relation.ReflTransGen (Loads T) b a →
      (T.map Prod.fst).idxOf b < (T.map Prod.fst).idxOf a := by
    induction h using Relation.TransGen.head_induction_on with
    | single h => exact fun r => (edge h).2.resolve_left (by simp [all _ (Relation.TransGen.tail' r (edge h).1)])
    | @head a x h t ih =>
      intro r
      have t' : Relation.ReflTransGen (Loads T) x b := Relation.TransGen.to_reflTransGen (Relation.TransGen.mono (fun _ _ h => (edge h).1) _ _ t)
      exact (ih (r.tail (edge h).1)).trans ((edge h).2.resolve_left (by simp [all _ (Relation.TransGen.tail' (t'.trans r) (edge h).1)]))
  have no c (h : Relation.TransGen E c c) : False := lt_irrefl _ (down h .refl)
  let rank (c : Cell) := ((T.map Prod.fst).toFinset.filter (Relation.TransGen E c)).card
  have less {a b} (h : E a b) : rank b < rank a := Finset.card_lt_card <| (Finset.ssubset_iff_of_subset fun x hx => by
    simp only [Finset.mem_filter] at hx ⊢; exact ⟨hx.1, .head h hx.2⟩).2
      ⟨b, Finset.mem_filter.2 ⟨List.mem_toFinset.2 (edge h).1.1, .single h⟩, fun hb => no b (Finset.mem_filter.1 hb).2⟩
  have few : ∀ e ∈ L, rank e.1 < L.length := fun e he => by
    have mem : e.1 ∈ T.map Prod.fst := keys C T ▸ List.mem_map_of_mem he
    calc rank e.1 < (T.map Prod.fst).toFinset.card := Finset.card_lt_card (Finset.filter_ssubset.2 ⟨_, List.mem_toFinset.2 mem, no _⟩)
      _ = L.length := by rw [List.toFinset_card_of_nodup one, List.length_map]; simp [L, link]
  have one' : (L.map Prod.fst).Nodup := by rw [keys]; exact one
  have at_ {e} (he : e ∈ L) (n : ℕ) : through L (n + 1) e.1 = put (through L n) e.2 := by rw [through, (look one').2 he]; rfl
  have still : ∀ n, ∀ e ∈ L, rank e.1 < n → through L (n + 1) e.1 = through L n e.1 := by
    intro n
    induction n with
    | zero => intro _ _ h; omega
    | succ n ih =>
      intro e he h
      rw [at_ he, at_ he]
      refine put_leaves fun c hc => ?_
      have hE : E e.1 c := ⟨e, he, rfl, hc⟩
      obtain ⟨d, hd, rfl⟩ := List.mem_map.1 (keys C T ▸ (edge hE).1.1 : c ∈ L.map Prod.fst)
      exact ih d hd (by have := less hE; omega)
  refine ⟨fun e he => (still _ e he (few e he)).symm.trans (at_ he _), fun n => ?_⟩
  induction n with
  | zero => intro c; simp [through, Model.solve, Model.hash, Model.eval]
  | succ n ih =>
    intro c
    rw [through, Model.solve]
    cases L.lookup c with
    | none => simp [Model.hash, Model.eval]
    | some t =>
      simp only [Option.map_some, Option.getD_some]
      unfold Model.hash
      induction t with
      | leaf l => simp only [put, Model.eval, Model.linked]; split <;> [rfl; exact ih _]
      | _ => simp_all [put, Model.eval, Model.linked]

/-- Cells that each load another of them are endless. -/
private theorem endless_of {T : Linked} {S : Cell → Prop} (next : ∀ a, S a → ∃ b, Loads T a b ∧ S b) : ∀ c, S c → Endless T c := by
  classical
  let rank (c : Cell) := ((T.map Prod.fst).toFinset.filter (Relation.TransGen (Loads T) c)).card
  suffices h : ∀ n c, rank c < n → S c → Endless T c from fun c => h _ c (Nat.lt_succ_self _)
  intro n
  induction n with
  | zero => intro _ h; omega
  | succ n ih =>
    intro c h hc
    obtain ⟨d, hd, sd⟩ := next c hc
    by_cases cyc : Relation.TransGen (Loads T) d d
    · exact ⟨d, .single hd, cyc⟩
    have less : rank d < rank c := Finset.card_lt_card <| (Finset.ssubset_iff_of_subset fun x hx => by
      simp only [Finset.mem_filter] at hx ⊢; exact ⟨hx.1, .head hd hx.2⟩).2
        ⟨d, Finset.mem_filter.2 ⟨List.mem_toFinset.2 hd.1, .single hd⟩, fun h => cyc (Finset.mem_filter.1 h).2⟩
    obtain ⟨x, path, cyc⟩ := ih d (by omega) sd
    exact ⟨x, path.head hd, cyc⟩
private theorem endless_next {T : Linked} {c : Cell} (h : Endless T c) : ∃ b, Loads T c b ∧ Endless T b := by
  obtain ⟨d, path, cyc⟩ := h
  rcases path.cases_head with rfl | ⟨b, hb, path⟩
  · obtain ⟨b, hb, path⟩ := Relation.TransGen.head'_iff.1 cyc; exact ⟨b, hb, c, path, cyc⟩
  · exact ⟨b, hb, d, path, cyc⟩

/-- **A value loaded back or passed on:** the same cells are read in order. In `T` the term of `e` loads `d`, and in `U` it has the term of
`d` in that place. So `e` loads there what `d` loads, unless the laws cancel it, which `into` and `kept` rule out. -/
theorem passed_on {T U : Linked} {d e : Cell} (ne : d ≠ e) (back : Loads T e d) (other : ∀ a ≠ e, ∀ b, Loads U a b ↔ Loads T a b)
    (kept : ∀ b, Loads T e b → b = d ∨ Loads U e b) (into : ∀ b, Loads T d b → Loads U e b)
    (only : ∀ b, Loads U e b → Loads T e b ∨ Loads T d b) (c : Cell) : Endless T c ↔ Endless U c := by
  constructor
  · refine endless_of (S := Endless T) (fun a ha => ?_) c
    obtain ⟨b, hb, end_⟩ := endless_next ha
    by_cases h : a = e
    · subst h
      rcases kept b hb with rfl | hb
      · obtain ⟨x, hx, end_⟩ := endless_next end_; exact ⟨x, into x hx, end_⟩
      · exact ⟨b, hb, end_⟩
    · exact ⟨b, (other a h b).2 hb, end_⟩
  · refine endless_of (S := Endless U) (fun a ha => ?_) c
    obtain ⟨b, hb, end_⟩ := endless_next ha
    by_cases h : a = e
    · subst h
      rcases only b hb with hb | hb
      · exact ⟨b, hb, end_⟩
      · obtain ⟨x, path, cyc⟩ := end_; exact ⟨d, back, x, path.head ((other d ne b).2 hb), cyc⟩
    · exact ⟨b, (other a h b).1 hb, end_⟩

/-- **The table of a kernel under the rule.** The laws come first, so a load that they cancel is none. No link is left, so it is a table of
the main proof. -/
def written (C : Cell → Bool) (T : Linked) : List (Cell × Tree) :=
  let L := link C (T.map fun e => (e.1, Statement.term (spell e.2)))
  inOrder (L.map fun e => (e.1, through L L.length e.1))

/-- **Once the marks are there, no order is left.** Take two kernels whose cells have, in any order, terms equal by the laws, with a mark as
part of its load. The same cells depend on themselves, and the two have one table. So whatever reads the table is one for both: a full
fingerprint, one of a few trips however they are picked, and a nested form. -/
theorem one_table {T U : Linked} (one : (T.map Prod.fst).Nodup)
    (same : (T.map fun e => (e.1, spell e.2)).Perm (U.map fun e => (e.1, spell e.2))) :
    let clean (T : Linked) := T.map fun e => (e.1, Statement.term (spell e.2))
    Loads (clean T) = Loads (clean U) ∧ ∀ C, written C T = written C U := by
  intro clean
  have perm : (clean T).Perm (clean U) := by simpa [clean, Function.comp_def] using same.map fun e => (e.1, Statement.term e.2)
  have cells c := (perm.map Prod.fst).mem_iff (a := c)
  refine ⟨by ext a b; simp only [Loads, cells, perm.mem_iff], fun C => ?_⟩
  have one : ((clean T).map Prod.fst).Nodup := by simpa [clean, Function.comp_def] using one
  have linked : (link C (clean T)).Perm (link C (clean U)) := by unfold link; simp only [cells]; exact perm.map _
  have look' c : (link C (clean T)).lookup c = (link C (clean U)).lookup c := Option.ext fun t => by
    rw [look (by rwa [keys]), look (by rw [keys]; exact (perm.map _).nodup_iff.1 one), linked.mem_iff]
  have same : ∀ n, through (link C (clean T)) n = through (link C (clean U)) n := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => funext c; rw [through, through, ih, look']
  have all := (linked.map fun e => (e.1, through (link C (clean T)) (link C (clean T)).length e.1)).map fun e : Cell × Term => (e.1, spell e.2)
  conv_rhs at all => rw [same, linked.length_eq]
  refine Terms.sortBy_unique ((Terms.sortBy_perm _ _).trans all.symm) (Terms.sortBy_sorted _ _) fun a ha b hb e => ?_
  refine List.inj_on_of_nodup_map (f := Prod.fst) (by simpa [Function.comp_def] using (keys C (clean T)).symm ▸ one) ha hb ?_
  have e := List.cons.inj e
  obtain ⟨⟨_, _⟩, _⟩ := a; obtain ⟨⟨_, _⟩, _⟩ := b
  simpa using e

end NormalForm.Core.Hash
