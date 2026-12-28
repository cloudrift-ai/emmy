import Mathlib.Tactic.Module
import NormalForm.Main
import NormalForm.Straight

/-!
# A hash of what a kernel computes, with no form taken

Every load gets a value, every operation is replaced by one on such values, and the kernel is run. Nothing is sorted or merged.
What makes it right is that the operations here have the laws of the proofs.
-/

namespace NormalForm.Core.Hash
open NormalForm.Terms (Meaning)

/-- **What the operations need:** the laws. Values can be added and multiplied by a rational number, so a sum is a linear
combination, and the literal `q` is `q • one`. The loads are any values. -/
structure Model (V : Type) [AddCommGroup V] [Module ℚ V] where
  load : Cell → V
  one : V
  (times join over : V → V → V)
  call : Function → V → V
  times_comm x y : times x y = times y x
  times_assoc x y z : times (times x y) z = times x (times y z)
  times_scale (q : ℚ) x y : times (q • x) y = q • times x y
  times_one x : times one x = x
  join_comm x y : join x y = join y x
  join_assoc x y z : join (join x y) z = join x (join y z)
  join_self x : join x x = x
  join_lit (p q : ℚ) : join (p • one) (q • one) = max p q • one
  over_exact x {q : ℚ} : ExactReciprocal q → over x (q • one) = q⁻¹ • x
  over_lit (p q : ℚ) : q ≠ 0 → over (p • one) (q • one) = (p / q) • one
  zero_over y : over 0 y = 0
  call_lit f (p q : ℚ) : f.value p = some q → call f (p • one) = q • one

namespace Model
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V)
/-- The value of an expression, from the values of its leaves. -/
def eval {α : Type} (f : α → V) : Expr α → V
  | .lit q => q • A.one
  | .leaf a => f a
  | .add x y => eval f x + eval f y
  | .sub x y => eval f x - eval f y
  | .neg x => -eval f x
  | .mul x y => A.times (eval f x) (eval f y)
  | .max x y => A.join (eval f x) (eval f y)
  | .div x y => A.over (eval f x) (eval f y)
  | .call g x => A.call g (eval f x)
/-- **The hash of a term.** -/
def hash : Term → V := A.eval A.load

end Model
/-- The expression with a term for each leaf. -/
def fill {α β : Type} (f : α → Expr β) : Expr α → Expr β
  | .lit q => .lit q
  | .leaf a => f a
  | .add x y => .add (fill f x) (fill f y)
  | .sub x y => .sub (fill f x) (fill f y)
  | .neg x => .neg (fill f x)
  | .mul x y => .mul (fill f x) (fill f y)
  | .max x y => .max (fill f x) (fill f y)
  | .div x y => .div (fill f x) (fill f y)
  | .call g x => .call g (fill f x)
/-- The value of a filled expression, from the values of what was filled in. -/
theorem Model.eval_fill {V α β : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (f : β → V) (g : α → Expr β) (e : Expr α) :
    A.eval f (fill g e) = A.eval (fun a => A.eval f (g a)) e := by induction e <;> simp_all [fill, Model.eval]

namespace Model
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V)
/-- **The laws.** Two terms that the laws call equal have one hash, in every model. -/
theorem one_hash {s t : Term} (h : Equal s t) : A.hash s = A.hash t := by
  have scale (q : ℚ) x : A.times (q • A.one) x = q • x := by rw [A.times_scale, A.times_one]
  unfold hash
  induction h with
  | refl => rfl
  | symm _ h => exact h.symm
  | trans _ _ h k => exact h.trans k
  | add _ _ h k | mul _ _ h k | max _ _ h k | div _ _ h k => simp only [eval, h, k]
  | call _ _ h => simp only [eval, h]
  | mul_comm => exact A.times_comm ..
  | mul_assoc => exact A.times_assoc ..
  | max_comm => exact A.join_comm ..
  | max_assoc => exact A.join_assoc ..
  | max_self => exact A.join_self _
  | max_lit => exact A.join_lit ..
  | div_exact _ h => exact (A.over_exact _ h).trans (scale ..).symm
  | div_lit _ _ h => exact A.over_lit _ _ h
  | zero_div y => simp [eval, A.zero_over]
  | call_lit _ _ _ h => exact A.call_lit _ _ _ h
  | _ => simp only [eval, scale]; module

/-- What a name holds while the kernel runs, as `Held`: the name, its hash, and the loops it folds. -/
abbrev Slot (V : Type) := Name × V × List Name
/-- The hash of an expression over the names that hold one. -/
def expr (at_ : List (Name × ℤ)) (held : List (Slot V)) (e : Expr Name) : Option V :=
  (e.subst fun v => (held.find? (·.1 = v)).bind fun h =>
    if h.2.2.any (fun a => (at_.lookup a).isSome) then none else some (.leaf h.2.1)).map (A.eval id)

mutual
/-- One statement, as `Stmt.run` runs it. No term is built. -/
def step (K : Kernel) (at_ : List (Name × ℤ)) (held : List (Slot V)) : Stmt → Option (List (Slot V) × List (Cell × V))
  | .loop a extent range body => (range.elim (some (extent : ℤ)) (Index.eval at_)).bind fun trips =>
      if trips < 1 ∨ (extent : ℤ) < trips then none else
      (List.range trips.toNat).foldlM (init := (held, [])) fun p (t : ℕ) => (steps K ((a, (t : ℤ)) :: at_) p.1 body).bind fun q =>
        some (q.1.filter fun h => h.2.2.contains a || p.1.any (·.1 = h.1), p.2 ++ q.2)
  | .load v b index => do some ((v, A.load (← cellAt K.inputs at_ b index), []) :: held, [])
  | .assign v e => do some ((v, ← A.expr at_ held e, []) :: held, [])
  | .choose v i j x y => do
      let (i, j, x, y) := (← i.eval at_, ← j.eval at_, ← A.expr at_ held x, ← A.expr at_ held y)
      some ((v, if i ≤ j then x else y, []) :: held, [])
  | .accum v op e over => do
      let (join, first) := match op with | .add => ((· + ·), id) | .maximum => (A.join, A.join (maximumStart • A.one))
      if over = [] ∨ (at_.map Prod.fst).take over.length ≠ over.reverse then none else
      let x ← A.expr at_ held e
      if held.any (·.1 = v) then some (held.map fun h => if h.1 = v then (h.1, join h.2.1 x, h.2.2) else h, [])
      else some ((v, first x, over) :: held, [])
  | .write b index e => do some (held, [(← cellAt K.outputs at_ b index, ← A.expr at_ held e)])
def steps (K : Kernel) (at_ : List (Name × ℤ)) (held : List (Slot V)) : List Stmt → Option (List (Slot V) × List (Cell × V))
  | [] => some (held, [])
  | s :: rest => (step K at_ held s).bind fun p => (steps K at_ p.1 rest).map fun q => (q.1, p.2 ++ q.2)
end

/-- **Every stored cell with its hash.** -/
def run (K : Kernel) : Option (List (Cell × V)) := (A.steps K [] [] K.body).map Prod.snd
def slot (h : Held) : Slot V := (h.name, A.hash h.term, h.over)
def cells (l : List (Cell × Term)) : List (Cell × V) := l.map fun e => (e.1, A.hash e.2)
def both (p : List Held × List (Cell × Term)) : List (Slot V) × List (Cell × V) := (p.1.map A.slot, A.cells p.2)

private theorem expr_hash (at_ : List (Name × ℤ)) (held : List Held) (e : Expr Name) :
    A.expr at_ (held.map A.slot) e = (e.subst (read at_ held)).map A.hash := by
  unfold expr
  induction e with
  | lit => rfl
  | leaf v =>
    have find : (held.map A.slot).find? (·.1 = v) = (held.find? (·.name = v)).map A.slot := by rw [List.find?_map]; rfl
    simp only [Expr.subst, find, read]
    cases held.find? (·.name = v); · rfl
    simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, slot]; split <;> rfl
  | neg x h | call _ x h => revert h; simp only [Expr.subst]; cases Expr.subst _ x <;> cases Expr.subst _ x <;> simp +contextual [eval, hash]
  | _ x y h k =>
    revert h k; simp only [Expr.subst]
    cases Expr.subst _ x <;> cases Expr.subst _ x <;> cases Expr.subst _ y <;> cases Expr.subst _ y <;> simp +contextual [eval, hash]

mutual
private theorem step_hash (K : Kernel) (at_ : List (Name × ℤ)) (held : List Held) :
    ∀ s : Stmt, A.step K at_ (held.map A.slot) s = (s.run K at_ held).map A.both
  | .loop a extent range body => by
    have all : ∀ (ts : List ℕ) (p : List Held × List (Cell × Term)), ts.foldlM (init := A.both p) (fun p (t : ℕ) =>
        (A.steps K ((a, (t : ℤ)) :: at_) p.1 body).bind fun q =>
          some (q.1.filter fun h : Slot V => h.2.2.contains a || p.1.any (·.1 = h.1), p.2 ++ q.2)) =
        (ts.foldlM (init := p) fun p (t : ℕ) => (runAll K ((a, (t : ℤ)) :: at_) p.1 body).bind fun q =>
          some (q.1.filter fun h : Held => h.over.contains a || p.1.any (·.name = h.name), p.2 ++ q.2)).map A.both := by
      refine fun ts => ts.rec (fun _ => rfl) fun t ts ih p => ?_
      simp only [List.foldlM_cons, both, steps_hash K _ p.1 body]
      cases runAll K ((a, (t : ℤ)) :: at_) p.1 body; · rfl
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, ← ih, both]
      simp [cells, List.filter_map, Function.comp_def, slot, List.any_map]; rfl
    rcases range with _ | e <;> simp only [step, Stmt.run, Option.elim, Option.bind_eq_bind, Option.bind_some]
    on_goal 2 => cases Index.eval at_ e; · rfl
    all_goals (try simp only [Option.bind_some]); split; exacts [rfl, all _ (held, [])]
  | .load v b index => by rw [step, Stmt.run]; cases cellAt K.inputs at_ b index <;> rfl
  | .assign v e => by rw [step, Stmt.run, expr_hash]; cases e.subst (read at_ held) <;> rfl
  | .choose v i j x y => by
    rw [step, Stmt.run, expr_hash, expr_hash]
    cases i.eval at_ <;> cases j.eval at_ <;> cases x.subst (read at_ held) <;> cases y.subst (read at_ held) <;> try rfl
    simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, both, List.map_cons, slot]; split <;> rfl
  | .accum v op e over => by
    have any : (held.map A.slot).any (·.1 = v) = held.any (·.name = v) := by rw [List.any_map]; rfl
    simp only [step, Stmt.run, expr_hash, any, accumulate]
    split; · rfl
    cases e.subst (read at_ held); · rfl
    simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, both]
    split
    · simp only [List.map_map, cells, List.map_nil]
      refine congrArg (fun l => some (l, [])) (List.map_congr_left fun h _ => ?_)
      cases op <;> by_cases e : h.name = v <;> simp [slot, e, Reduction.apply, hash, eval]
    · cases op <;> rfl
  | .write b index e => by
    rw [step, Stmt.run, expr_hash]; cases cellAt K.outputs at_ b index <;> cases e.subst (read at_ held) <;> rfl
private theorem steps_hash (K : Kernel) (at_ : List (Name × ℤ)) (held : List Held) :
    ∀ l : List Stmt, A.steps K at_ (held.map A.slot) l = (runAll K at_ held l).map A.both
  | [] => rfl
  | s :: rest => by
    rw [steps, runAll, step_hash K at_ held s]
    rcases s.run K at_ held with _ | p; · rfl
    simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, both, steps_hash K at_ p.1 rest]
    cases runAll K at_ p.1 rest <;> simp [both, cells]
end

/-- **Running a kernel on hashes gives the hashes of the terms it stores.** So a term is never written out. -/
theorem run_hash (K : Kernel) : A.run K = K.run.map A.cells := by
  rw [run, Kernel.run, ← List.map_nil (f := A.slot), A.steps_hash]; cases runAll K [] [] K.body <;> rfl

/-- **The fingerprint of a kernel:** one value for each stored cell, made of the cell and its hash, and all of them added. -/
def fingerprint {W : Type} [AddCommMonoid W] (place : Cell → V → W) (K : Kernel) : W :=
  (((A.run K).getD []).map fun e => place e.1 e.2).sum

/-- **One table, one fingerprint,** in every model. A table holds no loops, no order of statements and no temporaries. A choice on
loaded values is taken row by row: a row resolves the tests, which gives a kernel of the opset, and this holds in each row. -/
theorem same_fingerprint {W : Type} [AddCommMonoid W] (place : Cell → V → W) {K L : Kernel} (h : table K = table L) :
    A.fingerprint place K = A.fingerprint place L := by
  have read K : A.fingerprint place K = ((table K).map fun e => place e.1 (A.hash (Statement.term e.2))).sum := by
    rw [table, inOrder, ((Terms.sortBy_perm _ _).map _).sum_eq, fingerprint, run_hash]
    cases K.run <;> simp [cells, Function.comp_def, A.one_hash (spell_says _)]
  rw [read, h, ← read]

end Model
private theorem smul_one (q : ℚ) : q • (1 : Meaning) = .mk (.lit q) := mul_one (Meaning.mk (.lit q))

/-- **The model of symbols.** A value is a term up to the laws, a load is itself, and an operation is itself. -/
def symbols : Model Meaning where
  load c := .mk (.leaf c)
  one := 1
  times := (· * ·)
  join := .max
  over := Quotient.map₂ .div fun _ _ h _ _ k => .div h k
  call f := Quotient.map (.call f) fun _ _ h => .call f h
  times_comm := mul_comm
  times_assoc := mul_assoc
  times_scale q := mul_assoc (Meaning.mk (.lit q))
  times_one := one_mul
  join_comm := Meaning.max_comm
  join_assoc := Meaning.max_assoc
  join_self := Meaning.max_self
  join_lit p q := by simp only [smul_one]; exact Meaning.mk_eq.2 (.max_lit p q)
  over_exact := by rintro ⟨x⟩ q h; rw [smul_one]; exact Meaning.mk_eq.2 (.div_exact x h)
  over_lit p q h := by simp only [smul_one]; exact Meaning.mk_eq.2 (.div_lit p q h)
  zero_over := by rintro ⟨y⟩; exact Meaning.mk_eq.2 (.zero_div y)
  call_lit f p q h := by simp only [smul_one]; exact Meaning.mk_eq.2 (.call_lit f p q h)

/-- **With symbols the hash is the normal form again:** equal exactly where the laws say so. -/
theorem symbols_exact (s t : Term) : symbols.hash s = symbols.hash t ↔ Equal s t := by
  have self (t : Term) : symbols.hash t = .mk t := by
    unfold Model.hash
    induction t with
    | lit q => exact smul_one q
    | leaf => rfl
    | sub x y h k => rw [Model.eval, h, k]; exact (Meaning.mk_eq.2 (.sub x y)).symm
    | neg x h => rw [Model.eval, h]; exact (Meaning.mk_eq.2 (.neg x)).symm
    | call _ _ h => rw [Model.eval, h]; rfl
    | _ _ _ h k => rw [Model.eval, h, k]; rfl
  rw [self, self, Meaning.mk_eq]

/-- **The fingerprint of symbols is the meaning of a kernel:** one for two kernels over the same buffers exactly when they have one
normal form. So all models together tell apart what the laws tell apart. -/
theorem fingerprint_exact {K L : Kernel} {F G : NormalKernel} (hK : K.WellFormed) (hL : L.WellFormed)
    (inputs : K.inputs = L.inputs) (outputs : K.outputs = L.outputs) (hF : NormalOf K F) (hG : NormalOf L G) :
    let sign := symbols.fingerprint fun c v => ({(c, v)} : Multiset (Cell × Meaning)); sign K = sign L ↔ F = G := by
  refine ⟨fun e => (uniqueness_by_laws K L F G hK hL inputs outputs hF hG).1 fun k hk l hl c x y hx hy => ?_,
    fun e => symbols.same_fingerprint _ (((uniqueness K L F G hF hG).2 e).2.2)⟩
  simp only [Model.fingerprint, Model.run_hash, Option.mem_def.1 hk, Option.mem_def.1 hl, Option.map_some, Option.getD_some,
    ← Multiset.sum_coe, ← Multiset.map_coe] at e
  have mem := (Multiset.coe_eq_coe.1 ((Multiset.sum_map_singleton _).symm.trans (e.trans (Multiset.sum_map_singleton _)))).mem_iff.1
    (List.mem_map_of_mem (f := fun e => (e.1, symbols.hash e.2)) hx)
  obtain ⟨⟨⟨c', y'⟩, hy', e⟩, m, hm, cells⟩ := And.intro (List.mem_map.1 mem) hL.runs
  obtain ⟨⟨rfl, same⟩, rfl⟩ := And.intro (Prod.mk.inj e) (Option.mem_unique hl hm)
  obtain ⟨-, rfl⟩ := Prod.mk.inj (List.inj_on_of_nodup_map (cells.nodup_iff.2 (outputCells_nodup hL)) hy' hy rfl)
  exact ((symbols_exact _ _).1 same).symm

/-- **A named size.** No finite set of sizes is enough for all kernels: `N` and `min(N, M)` agree up to `M`. For two kernels whose
numbers are lines from some size on, the sizes below `B` are. `mean` says what a kernel is, from the numbers in its description,
and `f N` and `g N` are those numbers at the size `N`. From the size `m` on, kernels that say the same have the same numbers. -/
theorem enough_sizes {ι T : Type} (mean : (ι → ℤ) → T) {f g : ℕ → ι → ℤ} {s t : ι → Shape} {m B : ℕ}
    (hf : ∀ i, Straight (f · i) (s i).past (s i).period) (hg : ∀ i, Straight (g · i) (t i).past (t i).period)
    (pos : 1 ≤ m) (one : ∀ N ≥ m, mean (f N) = mean (g N) → f N = g N)
    (enough : ∀ i, max m ((s i).join (t i)).past + 2 * ((s i).join (t i)).period ≤ B)
    (same : ∀ N ≥ 1, N < B → mean (f N) = mean (g N)) : ∀ N ≥ 1, mean (f N) = mean (g N) := by
  refine fun N hN => if lt : N < B then same N hN lt else congrArg mean (funext fun i =>
    ((hf i).both (hg i)).1.agree (U := m) ((hf i).both (hg i)).2 (fun x hx hm =>
      congrFun (one x hm (same x (pos.trans hm) (hx.trans_le (enough i)))) i) N (by have := enough i; omega))

end NormalForm.Core.Hash
