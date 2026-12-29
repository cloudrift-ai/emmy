import NormalForm.Core.WrittenChoices

/-!
# The body of all rows, without listing them

`written` lists a row for every answer to every test. Here is the same body from smaller parts. A test that a value does not read is
skipped. An operation whose operands the laws keep apart in every row is written once, and each operand is written alone.
-/

namespace NormalForm.Core.Graph

/-- A sum, a product or a maximum: its operands are a set. -/
def Op.set (op : Op) : Bool := op = .sum ∨ op = .product ∨ op = .maximum
/-- No choice. A test is settled for the whole value, and not in an operand. -/
def Op.plain : Op → Bool | .choose .. => false | _ => true
/-- Nothing in a sum is `0`, and in a product `1`. -/
def nothing (op : Op) : Node → Bool | .apply o c [] => o = op ∧ c = 0 ∧ op ≠ .maximum | _ => false
/-- The operands as they are written: a set without what is nothing in it, in its order. -/
def operands (sort : List Node → List Node) (op : Op) (l : List Node) : List Node :=
  if op.set then sort (l.filter (!nothing op ·)) else l

section
variable (same : Node → Node → Bool) (sort : List Node → List Node) (tidy : Node → Node)

/-- **The laws keep these operands apart.** With the tests settled one after the other, the operation stays, with each operand settled on
its own. A set has two operands or more in each row, and no test is read by two of them. -/
def Apart : List Ask → Op → ℚ → List Node → Prop
  | [], op, _, l => op.plain ∧ (∀ s ∈ l, s.single) ∧ operands sort op l = l ∧ (op.set → 2 ≤ l.length)
  | t :: ts, op, c, l => op.plain ∧ (∀ s ∈ l, s.single) ∧
    (∀ v, ∃ m, tidy (t.set same v (.apply op c l)) = .apply op c m ∧ Apart ts op c m ∧
      if op.set then m.Perm ((l.map fun s => tidy (t.set same v s)).filter (!nothing op ·))
      else m = l.map fun s => tidy (t.set same v s)) ∧
    (op.set → ∃ x z, l.Perm (x :: z) ∧ ∀ s ∈ z, tidy (t.set same true s) = tidy (t.set same false s))

/-- The laws leave a multiple where it is: with the tests settled one after the other, it stands around the same operand. -/
def Passes : List Ask → ℚ → Node → Prop
  | [], _, _ => True
  | t :: ts, q, s => s.single ∧ ∀ v, tidy (.many q .here (t.set same v s)) = .many q .here (tidy (t.set same v s)) ∧
      Passes ts q (tidy (t.set same v s))

/-- Write what stands in a value on its own, where that may be. Else join, and only then. -/
def inside (passes : ℚ → Node → Bool) (apart : Op → ℚ → List Node → Bool) (down : Node → Node) (joined : Unit → Node) :
    Node → Node
  | .apply op c l => if apart op c l then .apply op c (operands sort op (l.map down)) else joined ()
  | .many q .here s => if passes q s then .many q .here (down s) else joined ()
  | _ => joined ()
/-- **The method.** Skip a test that is not read. Write what stands inside on its own where the laws allow it. Else settle one test, and
join. -/
def quick (reads : Ask → Node → Bool) (passes : List Ask → ℚ → Node → Bool)
    (apart : List Ask → Op → ℚ → List Node → Bool) : ℕ → List Ask → Node → Node
  | _, [], s => s
  | n, t :: ts, s =>
    let joined := fun _ : Unit => join same sort t n (quick reads passes apart n ts (tidy (t.set same true s)))
      (quick reads passes apart n ts (tidy (t.set same false s)))
    match n with
    | n + 2 => if !reads t s then quick reads passes apart (n + 2) ts s else
      inside sort (passes (t :: ts)) (apart (t :: ts)) (fun s => quick reads passes apart (n + 1) (t :: ts) s) joined s
    | _ => joined ()
  termination_by n ts => (n, ts.length)

variable {same sort tidy} (eq : ∀ s t, same s t ↔ s = t) (perm : ∀ l, (sort l).Perm l) (one : ∀ l m, l.Perm m → sort l = sort m)

include eq in
private theorem join_self (t : Ask) (n : ℕ) (s : Node) : join same sort t (n + 1) s s = s := by unfold join; simp [(eq s s).2 rfl]
private theorem join_single (t : Ask) : ∀ (n : ℕ) (a b : Node), a.single → b.single → (join same sort t n a b).single
  | 0, _, _, _, _ => rfl
  | n + 1, a, b, ha, hb => by
    unfold join; dsimp only
    split; · exact ha
    split
    · split
      · next h => simp [Node.single, join_single t n _ _ h.2.1 h.2.2]
      · rfl
    · (repeat' split) <;> rfl
    · rfl
include eq perm in
/-- Two values that differ are never written as nothing. -/
private theorem join_some (t : Ask) {op : Op} (set : op.set) (n : ℕ) {a b : Node} (ne : a ≠ b) :
    nothing op (join same sort t (n + 1) a b) = false := by
  unfold join; dsimp only
  rw [ite_eq_right (mt (eq a b).1 ne)]
  split
  · split <;> rfl
  · rename_i o c l o' d m
    split; · rfl
    generalize (if c = d then c else 0) = e
    split
    · split; swap; · rfl
      cases h : sort _ with
      | cons => rfl
      | nil => have := congrArg List.length h; rw [(perm _).length_eq] at this; simp at this
    · next no =>
      split; swap; · rfl
      cases List.zipWith _ l m with
      | cons => rfl
      | nil => simp only [nothing, decide_eq_false_iff_not]; rintro ⟨rfl, -⟩; simp [Op.set, no] at set
  · rfl

include eq in
/-- What two sets share, and what is left of each: nothing is left in both. -/
private theorem common_eq (l m : List Node) : ((common same l m).1 ++ (common same l m).2.1).Perm l ∧
    ((common same l m).1 ++ (common same l m).2.2).Perm m ∧ ∀ s ∈ (common same l m).2.1, s ∉ (common same l m).2.2 := by
  classical
  have split_ (l m) := common_says (same := same) Eq (fun _ => rfl) (fun s t => (eq s t).1) l m
  have two (l m) : ((common same l m).1 ++ (common same l m).2.2).Perm m := by
    obtain ⟨-, m', p, h⟩ := split_ l m; rw [List.forall₂_eq_eq_eq] at h; exact h ▸ p
  refine ⟨(split_ l m).1, two l m, ?_⟩
  induction l generalizing m with
  | nil => simp [common]
  | cons s l ih =>
    unfold common; split
    · exact ih _
    · next no =>
      refine List.forall_mem_cons.2 ⟨fun h => ?_, ih m⟩
      obtain ⟨q, hq⟩ := picks_finds (List.perm_cons_erase ((two l m).mem_iff.1 (List.mem_append_right _ h))).symm
      exact List.find?_eq_none.1 no _ hq.1 ((eq s s).2 rfl)

private theorem nothing_max (s : Node) : nothing .maximum s = false := by unfold nothing; split <;> simp

include eq one in
private theorem join_set (t : Ask) (n : ℕ) {op : Op} (c : ℚ) (set : op.set) {x y : Node} (ne : x ≠ y) (hx : x.single) (hy : y.single)
    {l m z : List Node} (hl : l.Perm ([x].filter (!nothing op ·) ++ z)) (hm : m.Perm ([y].filter (!nothing op ·) ++ z)) 
    (some_ : z ≠ []) :
    join same sort t (n + 1) (.apply op c l) (.apply op c m) = .apply op c (sort (join same sort t n x y :: z)) := by
  obtain ⟨hk, hk', apart⟩ := common_eq eq l m
  generalize e : common same l m = k at *
  have lift_ (v : Node) {r : List Node} (h : r.Perm ([v].filter (!nothing op ·))) : r = [v].filter (!nothing op ·) := by
    revert h; rw [List.filter_singleton]; cases nothing op v; exacts [List.perm_singleton.1, List.perm_nil.1]
  have sets : k.1.Perm z ∧ k.2.1 = [x].filter (!nothing op ·) ∧ k.2.2 = [y].filter (!nothing op ·) := by
    classical
    have h1 := List.perm_iff_count.1 (hk.trans hl); have h2 := List.perm_iff_count.1 (hk'.trans hm)
    have small (u v : Node) : ([v].filter (!nothing op ·)).count u ≤ if u = v then 1 else 0 := by
      refine (List.filter_sublist.count_le u).trans ?_; rw [List.count_singleton]; split <;> split <;> simp_all
    have all (u) : k.1.count u = z.count u ∧ k.2.1.count u = ([x].filter (!nothing op ·)).count u ∧
        k.2.2.count u = ([y].filter (!nothing op ·)).count u := by
      have a := h1 u; have b := h2 u; have p := small u x; have q := small u y; simp only [List.count_append] at a b
      have none_ : k.2.1.count u = 0 ∨ k.2.2.count u = 0 := by
        by_cases h : u ∈ k.2.1; exacts [.inr (List.count_eq_zero.2 (apart u h)), .inl (List.count_eq_zero.2 h)]
      split at p <;> split at q <;> first | omega | exact absurd (‹u = x›.symm.trans ‹u = y›) ne
    exact ⟨List.perm_iff_count.2 fun u => (all u).1, lift_ x (List.perm_iff_count.2 fun u => (all u).2.1),
      lift_ y (List.perm_iff_count.2 fun u => (all u).2.2)⟩
  obtain ⟨hz, e1, e2⟩ := sets
  have alone (u : Node) (hu : u.single) : rest op 0 ([u].filter (!nothing op ·)) = u := by
    rw [List.filter_singleton]; cases h : nothing op u
    · exact ite_eq_left ⟨rfl, hu⟩
    · unfold nothing at h; split at h
      · obtain ⟨rfl, rfl, -⟩ := of_decide_eq_true h; rfl
      · cases h
  have diff : ¬same (.apply op c l) (.apply op c m) := by
    rw [eq]; rintro h; obtain rfl := (Node.apply.inj h).2.2
    have := congrArg (rest op 0) (lift_ y ((List.perm_append_right_iff z).1 (hl.symm.trans hm)))
    rw [alone x hx, alone y hy] at this; exact ne this
  have some' : k.1 ≠ [] := fun h => some_ (List.nil_perm.1 (h ▸ hz))
  rw [join]; dsimp only
  rw [ite_eq_right diff, ite_eq_right (by simp), ite_eq_left (by simpa [Op.set] using set), e, ite_eq_left rfl, ite_eq_left, e1,
    e2, sub_self, alone x hx, alone y hy, one _ (join same sort t n x y :: z) (List.perm_append_comm.trans (hz.cons _))]
  refine ⟨.inl some', fun h => ?_⟩
  subst h; rw [e1, e2, List.filter_singleton, List.filter_singleton, nothing_max, nothing_max]
  exact ⟨by simpa using hx, by simpa using hy⟩

variable (zero : ∀ (t : Ask) (v : Bool) (op : Op), op.set → tidy (t.set same v (.apply op 0 [])) = .apply op 0 [])
  (keeps : ∀ s, s.single → (tidy s).single)
include keeps in
private theorem written_single (n : ℕ) : ∀ (ts : List Ask) (s : Node), s.single → (written same sort tidy n ts s).single
  | [], _, h => h
  | t :: ts, s, h => join_single t n _ _ (written_single n ts _ (keeps _ ((set_single t _ s).trans h)))
      (written_single n ts _ (keeps _ ((set_single t _ s).trans h)))
include eq zero in
private theorem written_nothing (n : ℕ) {op : Op} (set : op.set) : ∀ (ts : List Ask) (s : Node), nothing op s →
    nothing op (written same sort tidy (n + 1) ts s)
  | [], _, h => h
  | t :: ts, s, h => by
    have : ∀ v, tidy (t.set same v s) = s := fun v => by
      unfold nothing at h; split at h
      · obtain ⟨rfl, rfl, -⟩ := of_decide_eq_true h; exact zero t v _ set
      · cases h
    unfold written; rw [this, this, join_self eq]; exact written_nothing n set ts s h
include eq keeps in
private theorem written_passes (n : ℕ) (q : ℚ) : ∀ (ts : List Ask) (s : Node), Passes same tidy ts q s →
    written same sort tidy (n + 2) ts (.many q .here s) = .many q .here (written same sort tidy (n + 1) ts s)
  | [], _, _ => rfl
  | t :: ts, s, ⟨one', h⟩ => by
    have row v : tidy (t.set same v (.many q .here s)) = .many q .here (tidy (t.set same v s)) := by rw [Ask.set, ite_eq_left rfl, (h v).1]
    have single v := written_single (same := same) (sort := sort) keeps (n + 1) ts _
      (keeps _ ((set_single (same := same) t v s).trans one'))
    unfold written; rw [row, row, written_passes n q ts _ (h true).2, written_passes n q ts _ (h false).2]
    change _ = Node.many q .here (join same sort t (n + 1) _ _)
    by_cases ne : written same sort tidy (n + 1) ts (tidy (t.set same true s)) =
        written same sort tidy (n + 1) ts (tidy (t.set same false s))
    · rw [ne, join_self eq, join_self eq]
    · rw [join]; dsimp only; rw [ite_eq_right (by rw [eq]; simpa using ne), ite_eq_left ⟨rfl, single true, single false⟩]
include eq perm one zero keeps in
/-- **Each operand on its own,** where the laws keep them apart: that is what is written from all rows. -/
private theorem written_apart (n : ℕ) (op : Op) (c : ℚ) : ∀ (ts : List Ask) (l : List Node), Apart same sort tidy ts op c l →
    let l' := operands sort op (l.map (written same sort tidy (n + 1) ts))
    written same sort tidy (n + 2) ts (.apply op c l) = .apply op c l' ∧ (op.set → 2 ≤ l'.length)
  | [], l, ⟨_, _, tidy_, two⟩ => by simpa [written, tidy_] using two
  | t :: ts, l, ⟨plain, singles, rows, alone⟩ => by
    choose m row apart how using rows
    have ih v := written_apart n op c ts (m v) (apart v)
    let f v s := written same sort tidy (n + 1) ts (tidy (t.set same v s))
    have line : l.map (written same sort tidy (n + 1) (t :: ts)) = l.map fun s => join same sort t (n + 1) (f true s) (f false s) := rfl
    unfold written; dsimp only; simp only [row, (ih _).1]
    by_cases set : op.set
    · obtain ⟨x, z, hl, still⟩ := alone set
      have ops (l) : operands sort op l = sort (l.filter (!nothing op ·)) := by simp [operands, set]
      let Z := (z.map (f true)).filter (!nothing op ·)
      have cut (g : Node → Node) (h : z.map g = z.map (f true)) :
          ((l.map g).filter (!nothing op ·)).Perm ([g x].filter (!nothing op ·) ++ Z) := by
        refine ((hl.map g).filter _).trans (.of_eq ?_)
        rw [List.map_cons, h, ← List.singleton_append, List.filter_append]
      have same_ (v) : z.map (f v) = z.map (f true) := by
        cases v; exacts [List.map_congr_left fun s hs => by simp only [f, still s hs], rfl]
      have row_ (v) : (((m v).map (written same sort tidy (n + 1) ts)).filter (!nothing op ·)).Perm
          ([f v x].filter (!nothing op ·) ++ Z) := by
        have := how v; rw [ite_eq_left set] at this
        refine ((this.map _).filter _).trans (.trans (.of_eq ?_) (cut (f v) (same_ v)))
        generalize l = k; induction k with
        | nil => rfl
        | cons s k ih =>
          cases h : nothing op (tidy (t.set same v s))
          · simp only [List.map_cons, List.filter_cons, h, Bool.not_false, ite_true, ih]; rfl
          · simp only [List.map_cons, List.filter_cons, h, Bool.not_true, Bool.false_eq_true, ite_false, ih, f,
              written_nothing eq zero n set ts _ h]
      have two v := (ih v).2 set
      simp only [ops, (perm _).length_eq, (row_ _).length_eq, List.length_append] at two
      have most (y : Node) : ([y].filter (!nothing op ·)).length ≤ 1 := List.length_filter_le _ [y]
      have some_ : Z ≠ [] := fun h => by have := two true; have := most (f true x); rw [h] at *; simp at *; omega
      let J s := join same sort t (n + 1) (f true s) (f false s)
      have goal := cut J (List.map_congr_left fun s hs => by simp only [J, f, still s hs, join_self eq])
      rw [line]; simp only [ops, (perm _).length_eq]
      by_cases ne : f true x = f false x
      · have Jx : J x = f true x := by simp only [J, ← ne, join_self eq]
        rw [Jx] at goal
        rw [one _ _ (row_ true), one _ _ (row_ false), ← ne, join_self eq, one _ _ goal, goal.length_eq, List.length_append]
        exact ⟨rfl, fun _ => two true⟩
      · have single v : (f v x).single :=
          written_single keeps _ _ _ (keeps _ ((set_single t v x).trans (singles x (hl.mem_iff.2 (by simp)))))
        have Jx : [J x].filter (!nothing op ·) = [J x] := by simp [J, join_some eq perm t set n ne]
        rw [Jx] at goal
        rw [join_set eq one t (n + 1) c set ne (single true) (single false) ((perm _).trans (row_ true))
            ((perm _).trans (row_ false)) some_,
          one _ _ goal, goal.length_eq]
        refine ⟨rfl, fun _ => ?_⟩
        have := List.length_pos_iff.2 some_; simp only [List.length_append, List.length_singleton]; omega
    · have ops (l) : operands sort op l = l := by simp [operands, set]
      have rows v : (m v).map (written same sort tidy (n + 1) ts) = l.map (f v) := by
        have := how v; rw [ite_eq_right set] at this; rw [this, List.map_map]; rfl
      simp only [ops, rows]
      refine ⟨?_, fun h => absurd h set⟩
      rw [line]
      by_cases ne : l.map (f true) = l.map (f false)
      · rw [← ne, join_self eq]
        exact congrArg _ (List.map_congr_left fun s hs => by rw [← List.map_inj_left.1 ne s hs, join_self eq])
      · have all v : (l.map (f v)).all (·.single) := by
          simp only [List.all_map, List.all_eq_true]
          exact fun s hs => written_single keeps _ _ _ (keeps _ ((set_single t v s).trans (singles s hs)))
        rw [join]; dsimp only
        rw [ite_eq_right (by rw [eq]; simpa using ne), ite_eq_right (by simp), ite_eq_right (by simpa [Op.set] using set),
          ite_eq_left ⟨(by cases op <;> first | rfl | exact absurd plain (by simp [Op.plain])), rfl, by simp, all true, all false⟩,
          List.zipWith_map, List.zipWith_self]

include eq perm one zero keeps in
/-- **The method writes the body of all rows.** What it asks: `same` is one text, `sort` gives a set one order, `tidy` keeps nothing and
keeps one operand one, `reads` says no only where settling the test changes nothing, and `apart` says yes only where the laws keep apart. -/
theorem quick_right {reads : Ask → Node → Bool} {passes : List Ask → ℚ → Node → Bool}
    {apart : List Ask → Op → ℚ → List Node → Bool}
    (skips : ∀ t s, reads t s = false → ∀ v, tidy (t.set same v s) = s)
    (through : ∀ ts q s, passes ts q s → Passes same tidy ts q s)
    (sure : ∀ ts op c l, apart ts op c l → Apart same sort tidy ts op c l) :
    ∀ (n : ℕ) (ts : List Ask) (s : Node), quick same sort tidy reads passes apart n ts s = written same sort tidy n ts s
  | _, [], s => by rw [quick, written]
  | 0, t :: ts, s | 1, t :: ts, s => by
    rw [quick]; · rw [quick_right skips through sure _ ts, quick_right skips through sure _ ts]; rfl
    · nofun
  | n + 2, t :: ts, s => by
    rw [quick]; dsimp only
    simp only [fun s => quick_right skips through sure (n + 2) ts s, fun s => quick_right skips through sure (n + 1) (t :: ts) s]
    split
    · next h => rw [written]; simp only [skips t s (by simpa using h), join_self eq]
    unfold inside; split
    · split; swap; · rfl
      next h => exact (written_apart eq perm one zero keeps n _ _ _ _ (sure _ _ _ _ h)).1.symm
    · split; swap; · rfl
      next h => exact (written_passes eq keeps n _ _ _ (through _ _ _ h)).symm
    · rfl
  termination_by n ts => (n, ts.length)
end
end NormalForm.Core.Graph
