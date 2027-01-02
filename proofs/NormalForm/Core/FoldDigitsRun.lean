import Mathlib.Data.List.Nodup
import NormalForm.Opset

/-!
# A loop in two digits, in a kernel of the opset

`Core/FoldDigits` says that a fold that runs on across two loops is the fold over one. Here is the same of a kernel as it runs. The loop `k` over `m * n`
trips becomes a loop `b` over `m` around a loop `r` over `n`. Each index reads `n * b + r` for `k`, and a reduction that folds `k` folds `b, r`, so it is
never started again (`Stmt.digits`).

**The two kernels do the same at each step** (`digits_run`): they store the same cells with the same *terms*, in the same order. A term is what was
computed, operation by operation and ahead of any law. So nothing is reassociated, and no type is asked. It holds for the loop `k` anywhere in a kernel,
inside other loops and around them, with stores and any number of reductions in it, and for every `m` and `n`.

What the opset does not have is a reduction that is read while it runs. For that there is `digits_run_on`.
-/
namespace NormalForm.Core.FoldDigits
open NormalForm

/-- The names of the loop and of its two digits, and how many trips the digits have. -/
structure Cut where
  k : Name
  b : Name
  r : Name
  m : ℕ
  n : ℕ
variable (c : Cut)

/-- `n * b + r` in the place of `k`. -/
def _root_.NormalForm.Index.digits : Index → Index
  | .lit z => .lit z
  | .axis a => if a = c.k then .add (.mul c.n (.axis c.b)) (.axis c.r) else .axis a
  | .add i j => .add i.digits j.digits
  | .sub i j => .sub i.digits j.digits
  | .mul z i => .mul z i.digits
  | .div i z => .div i.digits z
  | .mod i z => .mod i.digits z
  | .min i j => .min i.digits j.digits
  | .max i j => .max i.digits j.digits
/-- One loop of a list, as its digits. -/
def one (a : Name) : List Name := if a = c.k then [c.b, c.r] else [a]
/-- The loops that a reduction folds. -/
def over (l : List Name) : List Name := l.flatMap (one c)
mutual
/-- **The loop `k` in its digits.** -/
def _root_.NormalForm.Stmt.digits : Stmt → Stmt
  | .loop a e range body => if a = c.k then .loop c.b c.m none [.loop c.r c.n none (digitsAll body)] else
      .loop a e (range.map (Index.digits c)) (digitsAll body)
  | .load v B i => .load v B (i.map (Index.digits c))
  | .assign v e => .assign v e
  | .choose v i j x y => .choose v (i.digits c) (j.digits c) x y
  | .accum v op e l => .accum v op e (over c l)
  | .write B i e => .write B (i.map (Index.digits c)) e
def digitsAll : List Stmt → List Stmt
  | [] => []
  | s :: rest => s.digits :: digitsAll rest
end

/-- An index does not read the names of the digits. -/
def _root_.NormalForm.Index.Free : Index → Prop
  | .lit _ => True
  | .axis a => a ≠ c.b ∧ a ≠ c.r
  | .add i j | .sub i j | .min i j | .max i j => i.Free ∧ j.Free
  | .mul _ i | .div i _ | .mod i _ => i.Free
mutual
/-- **What is asked of a kernel.** The names of the digits are new, and the loop `k` has `m * n` trips and no range. -/
def _root_.NormalForm.Stmt.Free : Stmt → Prop
  | .loop a e range body => (if a = c.k then e = c.m * c.n ∧ range = none else a ≠ c.b ∧ a ≠ c.r ∧ ∀ i ∈ range, i.Free c) ∧ FreeAll body
  | .load _ _ i | .write _ i _ => ∀ j ∈ i, Index.Free c j
  | .assign _ _ => True
  | .choose _ i j _ _ => i.Free c ∧ j.Free c
  | .accum _ _ _ l => c.b ∉ l ∧ c.r ∉ l
def FreeAll : List Stmt → Prop
  | [] => True
  | s :: rest => s.Free ∧ FreeAll rest
end

/-- The trips of the loops around a statement, and the same with the loop `k` in its digits. -/
structure Sees (at_ at' : List (Name × ℤ)) : Prop where
  names : at'.map Prod.fst = (at_.map Prod.fst).flatMap fun a => if a = c.k then [c.r, c.b] else [a]
  new : c.b ∉ at_.map Prod.fst ∧ c.r ∉ at_.map Prod.fst
  other : ∀ a, a ≠ c.k → a ≠ c.b → a ≠ c.r → at'.lookup a = at_.lookup a
  cut : at_.lookup c.k = do some ((c.n : ℤ) * (← at'.lookup c.b) + (← at'.lookup c.r))

variable {c} {at_ at' : List (Name × ℤ)}
theorem eval_digits (h : Sees c at_ at') : ∀ i : Index, i.Free c → (i.digits c).eval at' = i.eval at_
  | .lit _, _ => rfl
  | .axis a, f => by
    by_cases e : a = c.k
    · subst e
      simp only [Index.digits, ite_true, Index.eval, h.cut]
      cases at'.lookup c.b <;> cases at'.lookup c.r <;> rfl
    · simp [Index.digits, e, Index.eval, h.other a e f.1 f.2]
  | .add i j, f | .sub i j, f | .min i j, f | .max i j, f => by simp only [Index.digits, Index.eval, eval_digits h i f.1, eval_digits h j f.2]
  | .mul _ i, f | .div i _, f | .mod i _, f => by simp only [Index.digits, Index.eval, eval_digits h i f]

theorem places_digits (h : Sees c at_ at') : ∀ l : List Index, (∀ j ∈ l, j.Free c) → (l.map (Index.digits c)).mapM (Index.eval at') = l.mapM (Index.eval at_)
  | [], _ => rfl
  | i :: l, f => by
    simp only [List.map_cons, List.mapM_cons, eval_digits h i (f i (by simp)), places_digits h l fun j hj => f j (by simp [hj])]

theorem mem_over {l : List Name} {a : Name} (hb : a ≠ c.b) (hr : a ≠ c.r) (hk : a ≠ c.k) : a ∈ over c l ↔ a ∈ l := by
  simp only [over, List.mem_flatMap, one]
  constructor
  · rintro ⟨x, hx, hm⟩; split at hm <;> simp_all
  · exact fun h => ⟨a, h, by simp [hk]⟩
theorem digit_over {l : List Name} (h : c.b ∉ l ∧ c.r ∉ l) : (c.b ∈ over c l ↔ c.k ∈ l) ∧ (c.r ∈ over c l ↔ c.k ∈ l) := by
  simp only [over, List.mem_flatMap, one]
  refine ⟨⟨?_, fun h => ⟨c.k, h, by simp⟩⟩, ⟨?_, fun h => ⟨c.k, h, by simp⟩⟩⟩ <;>
  · rintro ⟨x, hx, hm⟩
    by_cases e : x = c.k
    · exact e ▸ hx
    · simp only [e, ite_false, List.mem_singleton] at hm
      subst hm; first | exact absurd hx h.1 | exact absurd hx h.2

theorem lookup_some {l : List (Name × ℤ)} {a : Name} : (l.lookup a).isSome ↔ a ∈ l.map Prod.fst := by
  induction l with
  | nil => simp
  | cons p l ih =>
    obtain ⟨x, v⟩ := p
    by_cases h : a = x
    · subst h; simp [List.lookup]
    · simp [List.lookup, beq_eq_false_iff_ne.2 h, ih, h]
/-- A reduction can be read at the one place where it can at the other. -/
theorem any_over (h : Sees c at_ at') {l : List Name} (f : c.b ∉ l ∧ c.r ∉ l) :
    (over c l).any (fun a => (at'.lookup a).isSome) = l.any fun a => (at_.lookup a).isSome := by
  have mem (a : Name) : a ∈ at'.map Prod.fst ↔ ∃ x ∈ at_.map Prod.fst, a ∈ (if x = c.k then [c.r, c.b] else [x]) := by rw [h.names, List.mem_flatMap]
  rw [Bool.eq_iff_iff]
  simp only [List.any_eq_true, lookup_some, mem]
  constructor
  · rintro ⟨a, ha, x, hx, hm⟩
    by_cases e : x = c.k
    · subst e
      have : c.k ∈ l := by
        simp only [ite_true, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl
        exacts [(digit_over f).2.1 ha, (digit_over f).1.1 ha]
      exact ⟨c.k, this, hx⟩
    · simp only [e, ite_false, List.mem_singleton] at hm
      subst hm
      exact ⟨a, (mem_over (fun h' => h.new.1 (h' ▸ hx)) (fun h' => h.new.2 (h' ▸ hx)) e).1 ha, hx⟩
  · rintro ⟨a, ha, hx⟩
    by_cases e : a = c.k
    · subst e; exact ⟨c.b, (digit_over f).1.2 ha, c.k, hx, by simp⟩
    · exact ⟨a, (mem_over (fun h' => f.1 (h' ▸ ha)) (fun h' => f.2 (h' ▸ ha)) e).2 ha, a, hx, by simp [e]⟩

/-- The innermost loops are the innermost loops. -/
theorem innermost (h : Sees c at_ at') {l : List Name} (f : c.b ∉ l ∧ c.r ∉ l) :
    (over c l = [] ∨ (at'.map Prod.fst).take (over c l).length ≠ (over c l).reverse) ↔ (l = [] ∨ (at_.map Prod.fst).take l.length ≠ l.reverse) := by
  have nil : over c l = [] ↔ l = [] := by
    cases l with
    | nil => simp [over]
    | cons a l => by_cases e : a = c.k <;> simp [over, one, e]
  have back : (over c l).reverse = l.reverse.flatMap fun a => if a = c.k then [c.r, c.b] else [a] := by
    rw [over, List.reverse_flatMap]
    exact List.flatMap_congr fun a _ => by by_cases e : a = c.k <;> simp [one, e]
  have pre : ∀ p N : List Name, (c.b ∉ p ∧ c.r ∉ p) → (c.b ∉ N ∧ c.r ∉ N) →
      ((p.flatMap fun a => if a = c.k then [c.r, c.b] else [a]) <+: (N.flatMap fun a => if a = c.k then [c.r, c.b] else [a]) ↔ p <+: N) := by
    intro p
    induction p with
    | nil => simp
    | cons a p ih =>
      intro N fp fN
      cases N with
      | nil => by_cases e : a = c.k <;> simp [e]
      | cons x N =>
        simp only [List.mem_cons, not_or] at fp fN
        have ih := ih N ⟨fp.1.2, fp.2.2⟩ ⟨fN.1.2, fN.2.2⟩
        by_cases ea : a = c.k <;> by_cases ex : x = c.k
        · simp [ea, ex, List.cons_prefix_cons, ih]
        · have : c.r ≠ x := fN.2.1
          have ne : c.k ≠ x := Ne.symm ex
          simp [ea, ex, List.cons_prefix_cons, this, ne]
        · have : a ≠ c.r := Ne.symm fp.2.1
          simp [ea, ex, List.cons_prefix_cons, this]
        · simp [ea, ex, List.cons_prefix_cons, ih]
  have same (N p : List Name) : N.take p.length = p ↔ p <+: N := ⟨fun h => h ▸ List.take_prefix _ _, fun h => (List.prefix_iff_eq_take.1 h).symm⟩
  have len : (over c l).length = (over c l).reverse.length := by simp
  have len' : l.length = l.reverse.length := by simp
  refine or_congr nil (not_congr ?_)
  rw [len, same, len', same, back, h.names]
  exact pre _ _ (by simpa using f) h.new

/-! ### What is held -/

variable (c) in
/-- What a name holds, with the loops it folds in digits. -/
def held (h : Held) : Held := { h with over := over c h.over }
variable (c) in
/-- No reduction that is held folds a loop with the name of a digit. -/
def New (H : List Held) : Prop := ∀ h ∈ H, c.b ∉ h.over ∧ c.r ∉ h.over
theorem read_held (h : Sees c at_ at') {H : List Held} (f : New c H) (v : Name) : read at' (H.map (held c)) v = read at_ H v := by
  have : (H.map (held c)).find? (·.name = v) = (H.find? (·.name = v)).map (held c) := by rw [List.find?_map]; rfl
  simp only [read, this]
  cases e : H.find? (·.name = v) with
  | none => rfl
  | some x =>
    have := any_over h (f x (List.mem_of_find?_eq_some e))
    simp only [held, Option.map_some, Option.bind_eq_bind, Option.bind_some, this]
theorem subst_held (h : Sees c at_ at') {H : List Held} (f : New c H) (e : Expr Name) :
    e.subst (read at' (H.map (held c))) = e.subst (read at_ H) := by rw [funext (read_held h f)]
theorem any_name (H : List Held) (v : Name) : (H.map (held c)).any (fun h => decide (h.name = v)) = H.any fun h => decide (h.name = v) := by
  rw [List.any_map]; rfl
theorem accumulate_held (H : List Held) (v : Name) (op : Reduction) (l : List Name) (t : Term) :
    accumulate (H.map (held c)) v op (over c l) t = (accumulate H v op l t).map (held c) := by
  unfold accumulate
  rw [any_name]
  split
  · simp only [List.map_map]
    refine List.map_congr_left fun h _ => ?_
    by_cases e : h.name = v <;> simp [held, e]
  · rfl

mutual
/-- The names that a statement gives a value, each with the loops that it folds. -/
def defs : Stmt → List (Name × List Name)
  | .loop _ _ _ body => defsAll body
  | .load v _ _ | .assign v _ | .choose v _ _ _ _ => [(v, [])]
  | .accum v _ _ l => [(v, l)]
  | .write _ _ _ => []
def defsAll : List Stmt → List (Name × List Name)
  | [] => []
  | s :: rest => defs s ++ defsAll rest
end
mutual
theorem defs_names : ∀ s : Stmt, (defs s).map Prod.fst = s.values
  | .loop _ _ _ body => by simp only [defs, Stmt.values, defsAll_names body]
  | .load _ _ _ | .assign _ _ | .choose _ _ _ _ _ | .accum _ _ _ _ | .write _ _ _ => rfl
theorem defsAll_names : ∀ l : List Stmt, (defsAll l).map Prod.fst = valuesAll l
  | [] => rfl
  | s :: rest => by simp only [defsAll, valuesAll, List.map_append, defs_names s, defsAll_names rest]
end
mutual
theorem defs_free : ∀ s : Stmt, s.Free c → ∀ p ∈ defs s, c.b ∉ p.2 ∧ c.r ∉ p.2
  | .loop _ _ _ body, f => defsAll_free body f.2
  | .load _ _ _, _ | .assign _ _, _ | .choose _ _ _ _ _, _ => by simp [defs]
  | .accum _ _ _ _, f => by simp only [defs, List.mem_singleton]; rintro p rfl; exact f
  | .write _ _ _, _ => by simp [defs]
theorem defsAll_free : ∀ l : List Stmt, FreeAll c l → ∀ p ∈ defsAll l, c.b ∉ p.2 ∧ c.r ∉ p.2
  | [], _ => by simp [defsAll]
  | s :: rest, f => by
    intro p hp
    rcases List.mem_append.1 hp with h | h
    exacts [defs_free s f.1 p h, defsAll_free rest f.2 p h]
end

/-! ### Trips one after the other -/
section
variable {α β γ : Type}
/-- Two loops that do one thing at each trip, where the one is seen through `φ`. `P` holds all along. -/
theorem trips_seen {f : β → α → Option β} {f' : γ → α → Option γ} (φ : β → γ) (P : β → Prop) : ∀ (l : List α) (x : β), P x →
    (∀ x, P x → ∀ t ∈ l, f' (φ x) t = (f x t).map φ ∧ ∀ y, f x t = some y → P y) →
      l.foldlM f' (φ x) = (l.foldlM f x).map φ ∧ ∀ y, l.foldlM f x = some y → P y
  | [], x, hx, _ => by simp [hx]
  | t :: l, x, hx, h => by
    obtain ⟨e, keeps⟩ := h x hx t (by simp)
    simp only [List.foldlM_cons, e]
    cases hf : f x t with
    | none => simp
    | some y => simpa using trips_seen φ P l y (keeps y hf) fun x hx t ht => h x hx t (by simp [ht])
/-- The trips of a loop, in blocks. -/
theorem trips_in_blocks (f : β → ℕ → Option β) (n : ℕ) : ∀ (m : ℕ) (x : β),
    (List.range (m * n)).foldlM f x = (List.range m).foldlM (fun x b => (List.range n).foldlM (fun x r => f x (n * b + r)) x) x
  | 0, x => by simp
  | m + 1, x => by
    rw [add_mul, one_mul, List.range_add, List.foldlM_append, trips_in_blocks f n m x, List.range_succ, List.foldlM_append]
    refine congrArg _ (funext fun x => ?_)
    simp [List.foldlM_map, mul_comm]
end

/-! ### The run -/

/-- One trip of a loop, with what the trips ahead of it left. -/
def trip (K : Kernel) (at_ : List (Name × ℤ)) (body : List Stmt) (a : Name) (x : List Held × List (Cell × Term)) (t : ℕ) :
    Option (List Held × List (Cell × Term)) := do
  let (after, more) ← runAll K ((a, (t : ℤ)) :: at_) x.1 body
  some (after.filter fun h => h.over.contains a || x.1.any (·.name = h.name), x.2 ++ more)
/-- How many trips a loop takes. -/
def ends (at_ : List (Name × ℤ)) (e : ℕ) : Option Index → Option ℤ
  | none => some e
  | some i => i.eval at_
theorem run_loop (K : Kernel) (at_ : List (Name × ℤ)) (H : List Held) (a : Name) (e : ℕ) (range : Option Index) (body : List Stmt) :
    (Stmt.loop a e range body).run K at_ H = ((ends at_ e range).bind fun trips =>
      if trips < 1 ∨ (e : ℤ) < trips then none else (List.range trips.toNat).foldlM (trip K at_ body a) (H, [])) := by
  cases range <;> simp only [Stmt.run] <;> rfl
/-- What was stored ahead stands ahead. -/
theorem stored_ahead (K : Kernel) (at_ : List (Name × ℤ)) (body : List Stmt) (a : Name) (g : ℕ → ℕ) (l : List ℕ) (H : List Held)
    (st : List (Cell × Term)) : l.foldlM (fun x t => trip K at_ body a x (g t)) (H, st) =
      (l.foldlM (fun x t => trip K at_ body a x (g t)) (H, [])).map fun y => (y.1, st ++ y.2) := by
  have := (trips_seen (f := fun x t => trip K at_ body a x (g t)) (f' := fun x t => trip K at_ body a x (g t))
    (fun y : List Held × List (Cell × Term) => (y.1, st ++ y.2)) (fun _ => True) l (H, []) trivial fun x _ t _ => ⟨?_, fun _ _ => trivial⟩).1
  · simpa using this
  · simp only [trip]
    cases runAll K ((a, (g t : ℤ)) :: at_) x.1 body <;> simp

def pair (h : Held) : Name × List Name := (h.name, h.over)
mutual
/-- All that is held behind a statement was held ahead of it, or is a value of the statement. -/
theorem run_defs (K : Kernel) : ∀ (s : Stmt) (at_ : List (Name × ℤ)) (H : List Held) (x), s.run K at_ H = some x →
    ∀ h ∈ x.1, pair h ∈ H.map pair ∨ pair h ∈ defs s
  | .loop a e range body, at_, H, x, run => by
    rw [run_loop] at run
    obtain ⟨trips, _, run⟩ := Option.bind_eq_some_iff.1 run
    split at run
    · cases run
    · refine (trips_seen (f := trip K at_ body a) (f' := trip K at_ body a) id (fun y => ∀ h ∈ y.1, pair h ∈ H.map pair ∨ pair h ∈ defsAll body) _ (H, [])
        (fun h hh => .inl (List.mem_map_of_mem hh)) fun y hy t _ => ⟨by simp, fun z hz h hh => ?_⟩).2 x run
      simp only [trip, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hz
      obtain ⟨⟨after, more⟩, ha, rfl⟩ := hz
      rcases runAll_defs K body _ _ _ ha h (List.mem_filter.1 hh).1 with hp | hp
      · obtain ⟨h', hm, e⟩ := List.mem_map.1 hp
        exact e ▸ hy h' hm
      · exact .inr hp
  | .load v B i, at_, H, x, run => by
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at run
    obtain ⟨_, _, rfl⟩ := run
    rintro h (_ | ⟨_, hh⟩)
    exacts [.inr (by simp [defs, pair]), .inl (List.mem_map_of_mem hh)]
  | .assign v e, at_, H, x, run => by
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at run
    obtain ⟨_, _, rfl⟩ := run
    rintro h (_ | ⟨_, hh⟩)
    exacts [.inr (by simp [defs, pair]), .inl (List.mem_map_of_mem hh)]
  | .choose v i j y z, at_, H, x, run => by
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at run
    obtain ⟨_, _, _, _, _, _, _, _, rfl⟩ := run
    rintro h (_ | ⟨_, hh⟩)
    exacts [.inr (by simp [defs, pair]), .inl (List.mem_map_of_mem hh)]
  | .accum v op e l, at_, H, x, run => by
    simp only [Stmt.run] at run
    split at run
    · cases run
    · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at run
      obtain ⟨t, _, rfl⟩ := run
      intro h hh
      simp only [accumulate] at hh
      split at hh
      · obtain ⟨h', hm, rfl⟩ := List.mem_map.1 hh
        refine .inl (List.mem_map.2 ⟨h', hm, ?_⟩)
        split <;> rfl
      · rcases List.mem_cons.1 hh with rfl | hh
        exacts [.inr (by simp [defs, pair]), .inl (List.mem_map_of_mem hh)]
  | .write B i e, at_, H, x, run => by
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at run
    obtain ⟨_, _, _, _, rfl⟩ := run
    exact fun h hh => .inl (List.mem_map_of_mem hh)
theorem runAll_defs (K : Kernel) : ∀ (l : List Stmt) (at_ : List (Name × ℤ)) (H : List Held) (x), runAll K at_ H l = some x →
    ∀ h ∈ x.1, pair h ∈ H.map pair ∨ pair h ∈ defsAll l
  | [], at_, H, x, run => by
    simp only [runAll, Option.some.injEq] at run
    subst run
    exact fun h hh => .inl (List.mem_map_of_mem hh)
  | s :: rest, at_, H, x, run => by
    simp only [runAll, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at run
    obtain ⟨⟨after, _⟩, ha, ⟨last, _⟩, hl, rfl⟩ := run
    intro h hh
    rcases runAll_defs K rest _ _ _ hl h hh with hp | hp
    · obtain ⟨h', hm, e⟩ := List.mem_map.1 hp
      rw [← e]
      exact (run_defs K s _ _ _ ha h' hm).imp_right (List.mem_append_left _)
    · exact .inr (List.mem_append_right _ hp)
end

theorem new_after {K : Kernel} {l : List Stmt} (f : FreeAll c l) {H : List Held} (hH : New c H) {x} (run : runAll K at_ H l = some x) : New c x.1 := fun h hh => by
  rcases runAll_defs K l _ _ _ run h hh with hp | hp
  · obtain ⟨h', hm, e⟩ := List.mem_map.1 hp
    have : h'.over = h.over := congrArg Prod.snd e
    exact this ▸ hH h' hm
  · exact defsAll_free l f _ hp
theorem new_one {K : Kernel} {s : Stmt} (f : s.Free c) {H : List Held} (hH : New c H) {x} (run : s.run K at_ H = some x) : New c x.1 := fun h hh => by
  rcases run_defs K s _ _ _ run h hh with hp | hp
  · obtain ⟨h', hm, e⟩ := List.mem_map.1 hp
    have : h'.over = h.over := congrArg Prod.snd e
    exact this ▸ hH h' hm
  · exact defs_free s f _ hp

theorem Sees.inside (h : Sees c at_ at') {a : Name} (hk : a ≠ c.k) (hb : a ≠ c.b) (hr : a ≠ c.r) (t : ℤ) : Sees c ((a, t) :: at_) ((a, t) :: at') where
  names := by simp [h.names, hk]
  new := by simpa [Ne.symm hb, Ne.symm hr] using h.new
  other x xk xb xr := by
    by_cases e : x = a
    · subst e; simp [List.lookup]
    · simp [List.lookup, beq_eq_false_iff_ne.2 e, h.other x xk xb xr]
  cut := by
    simp only [List.lookup, beq_eq_false_iff_ne.2 (Ne.symm hk), beq_eq_false_iff_ne.2 (Ne.symm hb), beq_eq_false_iff_ne.2 (Ne.symm hr)]
    exact h.cut
/-- Inside the loop `k`, its trip is that of the two digits. -/
theorem Sees.digits (h : Sees c at_ at') (kb : c.k ≠ c.b) (kr : c.k ≠ c.r) (br : c.b ≠ c.r) (x y : ℤ) :
    Sees c ((c.k, c.n * x + y) :: at_) ((c.r, y) :: (c.b, x) :: at') where
  names := by simp [h.names]
  new := by simpa [Ne.symm kb, Ne.symm kr] using h.new
  other a ak ab ar := by
    simp [List.lookup, beq_eq_false_iff_ne.2 ak, beq_eq_false_iff_ne.2 ab, beq_eq_false_iff_ne.2 ar, h.other a ak ab ar]
  cut := by simp [List.lookup, beq_eq_false_iff_ne.2 br]

/-- What a trip hands on is the same, seen through the digits. -/
theorem handed_on {A B : List Held} (hA : New c A) {a a' : Name} (same : ∀ l : List Name, c.b ∉ l ∧ c.r ∉ l → (a' ∈ over c l ↔ a ∈ l)) :
    ((A.map (held c)).filter fun h => h.over.contains a' || (B.map (held c)).any (·.name = h.name)) =
      (A.filter fun h => h.over.contains a || B.any (·.name = h.name)).map (held c) := by
  rw [List.filter_map]
  refine congrArg _ (List.filter_congr fun h hh => ?_)
  have : (over c h.over).contains a' = h.over.contains a := by
    rw [Bool.eq_iff_iff, List.contains_iff_mem, List.contains_iff_mem]; exact same _ (hA h hh)
  simp only [Function.comp_apply, any_name]
  simp only [held, this]
  rfl

/-- The two runs, where the second is seen through the digits. -/
abbrev seen (x : List Held × List (Cell × Term)) : List Held × List (Cell × Term) := (x.1.map (held c), x.2)

mutual
/-- **One statement and its digits do the same.** -/
theorem stmt_run {K K' : Kernel} (ins : K'.inputs = K.inputs) (outs : K'.outputs = K.outputs) (kb : c.k ≠ c.b) (kr : c.k ≠ c.r) (br : c.b ≠ c.r) :
    ∀ (s : Stmt) (at_ at' : List (Name × ℤ)) (H : List Held), s.Free c → s.values.Nodup → Sees c at_ at' → New c H →
      (s.digits c).run K' at' (H.map (held c)) = (s.run K at_ H).map (seen (c := c))
  | .load v B i, at_, at', H, f, _, h, hH => by
    simp only [Stmt.digits, Stmt.run, cellAt, ins, places_digits h i f]
    cases i.mapM (Index.eval at_) with
    | none => rfl
    | some p => cases K.inputs.lookup B with
      | none => rfl
      | some z => by_cases e : inside z p <;> simp [e, seen, held, over]
  | .assign v e, at_, at', H, _, _, h, hH => by
    simp only [Stmt.digits, Stmt.run, subst_held h hH]
    cases e.subst (read at_ H) <;> simp [seen, held, over]
  | .choose v i j x y, at_, at', H, f, _, h, hH => by
    simp only [Stmt.digits, Stmt.run, subst_held h hH, eval_digits h i f.1, eval_digits h j f.2]
    cases i.eval at_ <;> cases j.eval at_ <;> cases x.subst (read at_ H) <;> cases y.subst (read at_ H) <;> simp [seen, held, over]
  | .accum v op e l, at_, at', H, f, _, h, hH => by
    simp only [Stmt.digits, Stmt.run, subst_held h hH]
    by_cases legal : l = [] ∨ (at_.map Prod.fst).take l.length ≠ l.reverse
    · rw [ite_eq_left ((innermost h f).2 legal), ite_eq_left legal]; rfl
    · rw [ite_eq_right (mt (innermost h f).1 legal), ite_eq_right legal]
      cases e.subst (read at_ H) <;> simp [seen, accumulate_held]
  | .write B i e, at_, at', H, f, _, h, hH => by
    simp only [Stmt.digits, Stmt.run, cellAt, outs, places_digits h i f, subst_held h hH]
    cases i.mapM (Index.eval at_) with
    | none => rfl
    | some p => cases K.outputs.lookup B with
      | none => rfl
      | some z => by_cases e' : inside z p <;> cases e.subst (read at_ H) <;> simp [e', seen]
  | .loop a e range body, at_, at', H, f, once, h, hH => by
    obtain ⟨names, fb⟩ := f
    by_cases ak : a = c.k
    · -- the loop that is cut
      subst ak
      simp only [ite_true] at names
      obtain ⟨rfl, rfl⟩ := names
      simp only [Stmt.digits, ite_true, run_loop, ends]
      -- one inner trip is one trip of the loop
      have inner (b : ℕ) (x : List Held × List (Cell × Term)) (hx : New c x.1) (r : ℕ) :
          trip K' ((c.b, (b : ℤ)) :: at') (digitsAll c body) c.r (seen (c := c) x) r = (trip K at_ body c.k x (c.n * b + r)).map (seen (c := c)) ∧
            ∀ y, trip K at_ body c.k x (c.n * b + r) = some y → New c y.1 := by
        have run := all_run ins outs kb kr br body _ _ x.1 fb once (h.digits kb kr br b r) hx
        simp only [trip] at run ⊢
        rw [run]
        push_cast
        cases e : runAll K ((c.k, (c.n * b + r : ℤ)) :: at_) x.1 body with
        | none => simp
        | some y =>
          have hy : New c y.1 := new_after fb hx e
          simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, handed_on (B := x.1) hy fun l fl => (digit_over fl).2, true_and, Option.some.injEq]
          rintro _ rfl g hg
          exact hy g (List.mem_filter.1 hg).1
      let block (x : List Held × List (Cell × Term)) (b : ℕ) := (List.range c.n).foldlM (fun x r => trip K at_ body c.k x (c.n * b + r)) x
      -- what a block leaves was held ahead of it, or folds the loop
      have kept (x y : List Held × List (Cell × Term)) (b : ℕ) (run : block x b = some y) :
          ∀ g ∈ y.1, (x.1.any fun h => decide (h.name = g.name)) = true ∨ (c.k ∈ g.over ∧ pair g ∈ defsAll body) := by
        refine (trips_seen (f := fun x r => trip K at_ body c.k x (c.n * b + r)) (f' := fun x r => trip K at_ body c.k x (c.n * b + r)) id
          (fun y => ∀ g ∈ y.1, (x.1.any fun h => decide (h.name = g.name)) = true ∨ (c.k ∈ g.over ∧ pair g ∈ defsAll body)) _ x
          (fun g hg => .inl (List.any_eq_true.2 ⟨g, hg, by simp⟩)) fun z hz t _ => ⟨by simp, fun w hw g hg => ?_⟩).2 y run
        simp only [trip, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hw
        obtain ⟨⟨after, more⟩, ha, rfl⟩ := hw
        obtain ⟨mem, keep⟩ := List.mem_filter.1 hg
        rcases runAll_defs K body _ _ _ ha g mem with hp | hp
        · obtain ⟨g', hm, e⟩ := List.mem_map.1 hp
          have en : g'.name = g.name := congrArg Prod.fst e
          have eo : g'.over = g.over := congrArg Prod.snd e
          simpa only [e, en, eo] using hz g' hm
        · by_cases k : c.k ∈ g.over
          · exact .inr ⟨k, hp⟩
          · simp only [Bool.or_eq_true, List.contains_iff_mem, k, false_or, List.any_eq_true, decide_eq_true_eq] at keep
            obtain ⟨g', hm, en⟩ := keep
            rcases hz g' hm with hx | ⟨k', hp'⟩
            · exact .inl (by simpa only [en] using hx)
            · have nodup : ((defsAll body).map Prod.fst).Nodup := by rw [defsAll_names]; exact once
              have : pair g' = pair g := List.inj_on_of_nodup_map nodup hp' hp en
              have eo : g'.over = g.over := congrArg Prod.snd this
              exact absurd (eo ▸ k') k
      -- one outer trip is one block
      have outer (x : List Held × List (Cell × Term)) (hx : New c x.1) (b : ℕ) (many : ¬((c.n : ℤ) < 1)) :
          trip K' at' [.loop c.r c.n none (digitsAll c body)] c.b (seen (c := c) x) b = (block x b).map (seen (c := c)) ∧
            ∀ y, block x b = some y → New c y.1 := by
        have run := trips_seen (f := fun x r => trip K at_ body c.k x (c.n * b + r)) (f' := trip K' ((c.b, (b : ℤ)) :: at') (digitsAll c body) c.r)
          (seen (c := c)) (fun y => New c y.1) (List.range c.n) (x.1, []) hx fun x hx r _ => inner b x hx r
        have ahead := stored_ahead K at_ body c.k (c.n * b + ·) (List.range c.n) x.1 x.2
        have whole : block x b = _ := ahead
        simp only [trip, runAll, run_loop, ends, Option.bind_some, many, lt_self_iff_false, or_self, ite_false, Int.toNat_natCast]
        rw [whole, show (List.map (held c) x.1, ([] : List (Cell × Term))) = seen (c := c) (x.1, []) from rfl, run.1]
        cases e : (List.range c.n).foldlM (fun x r => trip K at_ body c.k x (c.n * b + r)) (x.1, []) with
        | none => simp
        | some y =>
          have hy := run.2 y e
          have all := kept (x.1, []) y b e
          simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, List.append_nil, seen, Option.some.injEq]
          rw [handed_on (B := x.1) hy fun l fl => (digit_over fl).1, List.filter_eq_self.2 fun g hg => ?_]
          · exact ⟨rfl, fun _ hz => hz ▸ hy⟩
          · simpa only [Bool.or_eq_true, List.contains_iff_mem, or_comm] using (all g hg).imp_right And.left
      simp only [Option.bind_some, lt_self_iff_false, or_false, Int.toNat_natCast]
      by_cases many : (c.n : ℤ) < 1
      · -- no trip at all: neither is legal
        have zero : c.n = 0 := by omega
        have no : ((c.m * c.n : ℕ) : ℤ) < 1 := by simp [zero]
        simp only [no, ite_true, Option.map_none]
        split
        · rfl
        · rename_i m
          obtain ⟨m', hm⟩ : ∃ m', c.m = m' + 1 := ⟨c.m - 1, by omega⟩
          simp [hm, List.range_succ_eq_map, trip, runAll, run_loop, ends, many]
      · by_cases some_ : (c.m : ℤ) < 1
        · have zero : c.m = 0 := by omega
          simp [zero]
        · have pos : ¬((c.m * c.n : ℕ) : ℤ) < 1 := by
            have : 0 < c.m * c.n := Nat.mul_pos (by omega) (by omega)
            exact not_lt.2 (by exact_mod_cast this)
          rw [ite_eq_right some_, ite_eq_right pos, trips_in_blocks]
          exact (trips_seen (f := block) (seen (c := c)) (fun y => New c y.1) (List.range c.m) (H, []) hH fun x hx b _ => outer x hx b many).1
    · -- another loop
      simp only [ak, ite_false] at names
      obtain ⟨ab, ar, fr⟩ := names
      have same : ends at' e (range.map (Index.digits c)) = ends at_ e range := by
        cases range with
        | none => rfl
        | some i => exact eval_digits h i (fr i rfl)
      simp only [Stmt.digits, ak, ite_false, run_loop, same]
      cases ends at_ e range with
      | none => rfl
      | some trips =>
        simp only [Option.bind_some]
        split
        · rfl
        · refine (trips_seen (seen (c := c)) (fun y => New c y.1) (List.range trips.toNat) (H, []) hH fun x hx t _ => ?_).1
          have run := all_run ins outs kb kr br body _ _ x.1 fb once (h.inside ak ab ar t) hx
          simp only [trip] at run ⊢
          rw [run]
          cases e : runAll K ((a, (t : ℤ)) :: at_) x.1 body with
          | none => simp
          | some y =>
            have hy : New c y.1 := new_after fb hx e
            simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, handed_on (B := x.1) hy fun l _ => mem_over ab ar ak, true_and, Option.some.injEq]
            rintro _ rfl g hg
            exact hy g (List.mem_filter.1 hg).1
theorem all_run {K K' : Kernel} (ins : K'.inputs = K.inputs) (outs : K'.outputs = K.outputs) (kb : c.k ≠ c.b) (kr : c.k ≠ c.r) (br : c.b ≠ c.r) :
    ∀ (l : List Stmt) (at_ at' : List (Name × ℤ)) (H : List Held), FreeAll c l → (valuesAll l).Nodup → Sees c at_ at' → New c H →
      runAll K' at' (H.map (held c)) (digitsAll c l) = (runAll K at_ H l).map (seen (c := c))
  | [], _, _, _, _, _, _, _ => rfl
  | s :: rest, at_, at', H, f, once, h, hH => by
    have once := List.nodup_append.1 once
    simp only [digitsAll, runAll]
    rw [stmt_run ins outs kb kr br s at_ at' H f.1 once.1 h hH]
    cases e : s.run K at_ H with
    | none => rfl
    | some x =>
      have := all_run ins outs kb kr br rest at_ at' x.1 f.2 once.2.1 h (new_one f.1 hH e)
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, seen] at this ⊢
      rw [this]
      cases runAll K at_ x.1 rest <;> rfl
end

variable (c) in
/-- A kernel with the loop `k` in its digits. -/
def _root_.NormalForm.Kernel.digits (K : Kernel) : Kernel := { K with body := digitsAll c K.body }
/-- **A loop and the nest of its digits do the same.** Every cell is stored with the same term, in the same order. So a reduction whose state runs on across
the two loops is the reduction over the one. -/
theorem digits_run {K : Kernel} (distinct : c.k ≠ c.b ∧ c.k ≠ c.r ∧ c.b ≠ c.r) (free : FreeAll c K.body) (once : (valuesAll K.body).Nodup) :
    (K.digits c).run = K.run := by
  have outside : Sees c [] [] := ⟨rfl, by simp, fun _ _ _ _ => rfl, rfl⟩
  have := all_run (K := K) (K' := K.digits c) rfl rfl distinct.1 distinct.2.1 distinct.2.2 K.body [] [] [] free once outside (by simp [New])
  simp only [Kernel.run, Kernel.digits, List.map_nil] at this ⊢
  rw [this]
  cases runAll K [] [] K.body <;> rfl

/-! ### A kernel -/

/-- `out[i] = p / q`, where `p` is the sum of `x[i, k] * scale[i, k / 3]` over 6 trips and `q` that of `x[i, k]`, in one loop. -/
def both : Kernel where
  inputs := [(0, [2, 6]), (1, [2, 2])]
  outputs := [(2, [2])]
  body := [.loop 0 2 none [.loop 1 6 none [.load 10 0 [.axis 0, .axis 1], .load 11 1 [.axis 0, .div (.axis 1) 3],
    .accum 12 .add (.mul (.leaf 10) (.leaf 11)) [1], .accum 13 .add (.leaf 10) [1]], .write 2 [.axis 0] (.div (.leaf 12) (.leaf 13))]]
/-- In 2 blocks of 3: the loops 2 and 3 for the loop 1. Both sums run on through the nest. -/
def blocks : Cut := ⟨1, 2, 3, 2, 3⟩
example : (both.digits blocks).run = both.run :=
  digits_run (by decide) (by simp [both, blocks, FreeAll, Stmt.Free, Index.Free]) (by decide)
#guard both.WellFormed ∧ (both.digits blocks).WellFormed
/-- Started again in each block, the sum is no longer there behind the nest: a reduction folds all loops that it runs on through. -/
def again : Kernel := { both with body := [.loop 0 2 none [.loop 2 2 none [.loop 3 3 none [.load 10 0 [.axis 0, .add (.mul 3 (.axis 2)) (.axis 3)],
  .accum 13 .add (.leaf 10) [3]]], .write 2 [.axis 0] (.leaf 13)]] }
#guard again.run.isNone
end NormalForm.Core.FoldDigits
