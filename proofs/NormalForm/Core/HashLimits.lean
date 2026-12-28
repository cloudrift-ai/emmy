import Mathlib.Data.Fintype.Powerset
import NormalForm.Core.Hash
import NormalForm.LeastWriting

/-!
# How far a fingerprint carries

Whether smaller sizes are enough, that the names of the buffers do not move it, and what a maximum has to hold.
-/

namespace NormalForm.Core.Hash
open NormalForm.Terms (Meaning)

/-! ### Sizes: a term with a fixed number of operands -/

/-- A term whose loads have indices of one variable: a trip of a loop, or a size. -/
abbrev Along := Expr (Buffer × List Formula)
def cellOf (x : ℕ) (l : Buffer × List Formula) : Cell := ⟨l.1, l.2.map (·.eval x)⟩
def map {α β : Type} (f : α → β) : Expr α → Expr β
  | .lit q => .lit q
  | .leaf a => .leaf (f a)
  | .add x y => .add (map f x) (map f y)
  | .sub x y => .sub (map f x) (map f y)
  | .neg x => .neg (map f x)
  | .mul x y => .mul (map f x) (map f y)
  | .max x y => .max (map f x) (map f y)
  | .div x y => .div (map f x) (map f y)
  | .call g x => .call g (map f x)
def leaves {α : Type} : Expr α → List α
  | .lit _ => []
  | .leaf a => [a]
  | .neg x | .call _ x => leaves x
  | .add x y | .sub x y | .mul x y | .max x y | .div x y => leaves x ++ leaves y
/-- The test `a = b`. -/
def tie (a b : Formula) : Test := .and (.le a b) (.le b a)

private theorem map_map {α β γ : Type} (f : β → γ) (g : α → β) (h : α → γ) (t : Expr α)
    (same : ∀ a ∈ leaves t, f (g a) = h a) : map f (map g t) = map h t := by
  induction t <;> simp_all [map, leaves]

/-- Equal terms stay equal when their cells are put in the place of others. -/
private theorem equal_map {s t : Term} (f : Cell → Cell) (h : Equal s t) : Equal (map f s) (map f t) := by
  let A : Model Meaning := { symbols with load := fun c => .mk (.leaf (f c)) }
  have self (t : Term) : A.hash t = symbols.hash (map f t) := by
    unfold Model.hash
    induction t <;> simp_all [map, Model.eval, A]; rfl
  exact (symbols_exact _ _).1 (by rw [← self, ← self]; exact A.one_hash h)

/-- **Where the number of operands is fixed, a bound can be read off the numbers.** Take a threshold and a period that serve
every test `a = b` of two of the indices. Two terms that are equal below their sum are equal everywhere. -/
theorem enough_trips (s t : Along) {past period : ℕ} (pos : 0 < period)
    (shape : ∀ l ∈ leaves s ++ leaves t, ∀ m ∈ leaves s ++ leaves t, ∀ a ∈ l.2, ∀ b ∈ m.2,
      (tie a b).shape.past ≤ past ∧ (tie a b).shape.period ∣ period)
    (same : ∀ x < past + period, Equal (map (cellOf x) s) (map (cellOf x) t)) (x : ℕ) :
    Equal (map (cellOf x) s) (map (cellOf x) t) := by
  classical
  by_cases lt : x < past + period
  · exact same x lt
  -- `y` is the trip below the bound in the class of `x`: two loads that read one cell there read one at `x`.
  let y := past + (x - past) % period
  have hy : y < past + period := Nat.add_lt_add_left (Nat.mod_lt _ pos) _
  have hx : x = y + (x - past) / period * period := by
    have := Nat.mod_add_div (x - past) period; rw [mul_comm] at this; omega
  have cells : ∀ l ∈ leaves s ++ leaves t, ∀ m ∈ leaves s ++ leaves t, cellOf y l = cellOf y m → cellOf x l = cellOf x m := by
    intro l hl m hm e
    obtain ⟨e, places⟩ := Cell.mk.inj e
    refine congrArg₂ Cell.mk e ?_
    have len : l.2.length = m.2.length := by simpa using congrArg List.length places
    refine List.ext_getElem (by simpa using len) fun i hi hi' => ?_
    simp only [List.length_map] at hi hi'
    have at_y : (l.2[i]).eval y = (m.2[i]).eval y := by simpa [hi, hi'] using congrArg (·[i]?) places
    have ⟨p, q⟩ := shape l hl m hm _ (List.getElem_mem hi) _ (List.getElem_mem hi')
    have := ((test_repeats (tie l.2[i] m.2[i])).wider p q pos).many (x := y) (Nat.le_add_right ..) ((x - past) / period)
    rw [← hx] at this
    simp only [tie, Test.eval, at_y, le_refl, decide_true, Bool.and_self, Bool.and_eq_true, decide_eq_true_eq] at this
    simpa using le_antisymm this.1 this.2
  let f (c : Cell) : Cell := if h : ∃ l ∈ leaves s ++ leaves t, cellOf y l = c then cellOf x h.choose else c
  have move : ∀ l ∈ leaves s ++ leaves t, f (cellOf y l) = cellOf x l := fun l hl => by
    have h : ∃ m ∈ leaves s ++ leaves t, cellOf y m = cellOf y l := ⟨l, hl, rfl⟩
    simp only [f, dite_eq_left h]
    exact cells _ h.choose_spec.1 _ hl h.choose_spec.2
  rw [← map_map f (cellOf y) _ s fun l hl => move l (List.mem_append_left _ hl),
    ← map_map f (cellOf y) _ t fun l hl => move l (List.mem_append_right _ hl)]
  exact equal_map f (same y hy)

/-! ### Sizes: a sum that counts -/

/-- One more operand `exp(n * X[0])`. A nested sum of one cell has such an `n`: it counts its trips. -/
def also (m : Term) (n : ℤ) : Term := .max m (.call .exp (.mul (.lit n) (.leaf ⟨0, [0]⟩)))
/-- The maximum of `exp(n * X[0])` over a list of numbers. -/
def most (l : List ℤ) : Term := l.foldl also (.lit maximumStart)

/-- A model with plain numbers, in which `exp` of anything but a number is zero. -/
private def plain : Model (ℚ × ℚ) where
  load _ := (0, 1)
  one := 1
  times := (· * ·)
  join := (· ⊔ ·)
  over := (· / ·)
  call f v := if v.1 = v.2 then (f.value v.1).getD 0 • 1 else 0
  times_comm := mul_comm
  times_assoc := mul_assoc
  times_scale := smul_mul_assoc
  times_one := one_mul
  join_comm := sup_comm
  join_assoc := sup_assoc
  join_self := sup_idem
  join_lit p q := by ext <;> simp [Prod.smul_def]
  over_exact x q _ := by ext <;> simp [div_eq_inv_mul]
  over_lit p q _ := by ext <;> simp
  zero_over y := by ext <;> simp
  call_lit f p q h := by simp [h]

/-- **Where a sum counts, no bound can be computed.** `l` is what a whole-number polynomial gives on the trips below `N`, and the
other list is every number up to `M` but zero. The two maxima are equal exactly where the polynomial has no root there. -/
theorem no_bound (M : ℕ) (l : List ℤ) (small : ∀ n ∈ l, n.natAbs ≤ M) :
    let others := (List.range M).flatMap fun t : ℕ => [(t + 1 : ℤ), -(t + 1 : ℤ)]
    Equal (most (others ++ l)) (most others) ↔ 0 ∉ l := by
  intro others
  have mem n : n ∈ others ↔ n ≠ 0 ∧ n.natAbs ≤ M := by
    simp only [others, List.mem_flatMap, List.mem_range, List.mem_cons, List.not_mem_nil, or_false]
    exact ⟨by rintro ⟨t, h, rfl | rfl⟩ <;> omega, fun h => ⟨n.natAbs - 1, by omega, by omega⟩⟩
  constructor
  · -- With a root `exp(0)` is an operand, and that is 1. In `plain` every other one is 0.
    intro h zero
    have h := congrArg Prod.fst (plain.one_hash h)
    have low (l : List ℤ) (hl : 0 ∉ l) (m : Term) (hm : (plain.hash m).1 ≤ 0) :
        (plain.hash (l.foldl also m)).1 ≤ 0 := by
      induction l generalizing m with
      | nil => exact hm
      | cons n l ih =>
        have n0 : n ≠ 0 := fun e => hl (by simp [e])
        exact ih (fun h => hl (by simp [h])) _ (sup_le hm (by simp [Model.eval, plain, (Int.cast_ne_zero.2 n0 : (n : ℚ) ≠ 0).symm]))
    have up (l : List ℤ) (m : Term) (hm : 0 ∈ l ∨ 1 ≤ (plain.hash m).1) :
        1 ≤ (plain.hash (l.foldl also m)).1 := by
      induction l generalizing m with
      | nil => simpa using hm
      | cons n l ih =>
        refine ih _ ?_
        rcases hm with hm | hm; swap; · exact .inr (le_sup_of_le_left hm)
        rcases List.mem_cons.1 hm with rfl | hm; swap; · exact .inl hm
        exact .inr (le_sup_of_le_right (by simp [Model.eval, plain, Function.value]))
    have := up (others ++ l) (.lit maximumStart) (.inl (by simp [zero]))
    have := low others (by simp [mem]) (.lit maximumStart) (by simp [Model.hash, Model.eval, plain, maximumStart])
    unfold most at h; linarith
  · intro zero
    have keep (l : List ℤ) (n : ℤ) (m : Term) (hm : n ∈ l ∨ Equal (also m n) m) :
        Equal (also (l.foldl also m) n) (l.foldl also m) := by
      induction l generalizing m with
      | nil => simpa using hm
      | cons k l ih =>
        refine ih _ ?_
        have two : Equal (also (also m n) n) (also m n) := .trans (.max_assoc ..) (.max (.refl _) (.max_self _))
        rcases hm with hm | hm; · rcases List.mem_cons.1 hm with rfl | hm; exacts [.inr two, .inl hm]
        exact .inr (.trans (.max_assoc ..) (.trans (.max (.refl _) (.max_comm ..)) (.trans (.symm (.max_assoc ..)) (.max hm (.refl _)))))
    have drop (l : List ℤ) (m : Term) (h : ∀ n ∈ l, Equal (also m n) m) :
        Equal (l.foldl also m) m := by
      suffices ∀ k, Equal k m → Equal (l.foldl also k) m from this m (.refl m)
      induction l with
      | nil => exact fun _ h => h
      | cons n l ih => exact fun k e => ih (fun n hn => h n (by simp [hn])) _ (.trans (.max e (.refl _)) (h n (by simp)))
    rw [most, List.foldl_append]
    exact drop l _ fun n hn => keep _ n _ (.inl ((mem n).2 ⟨fun e => zero (e ▸ hn), small n hn⟩))

/-! ### A size that is a number -/

/-- **No table of smaller numbers serves every kernel.** A loop of `n + 1` is one of `n` and one trip, and a loop of `a * b` is
`a` by `b`. A replacement that keeps both is none. -/
theorem no_shrink (f : ℕ → ℕ) (split : ∀ n, f (n + 1) = f n + 1) (digits : ∀ a b, f (a * b) = f a * f b) (n : ℕ) : f n = n := by
  have zero : f 0 = 0 := by
    have a := split 0; have b := digits 0 0; have c := digits 1 0
    simp only [mul_zero, zero_add] at a b c; rw [a] at c; nlinarith
  induction n with
  | zero => exact zero
  | succ n h => rw [split, h]

/-! ### Names -/

/-- **The names of the buffers do not move the fingerprint.** `sign x l` is the fingerprint of `x` with the seeds `l`, and
`follows` says that it follows a renaming. The label of a buffer is the fingerprint with it marked, `rounds` times over. The key
is the least fingerprint over the numberings in the order of the labels. A renaming that keeps `x` gives one fingerprint in every
numbering, so a tie needs no care. Where the fingerprint tells apart all that differs, so does the key, up to names. -/
theorem names_free {X S W : Type} {n : ℕ} [MulAction (Equiv.Perm (Fin n)) X] [LinearOrder S] [LinearOrder W]
    (sign : X → (Fin n → S) → W) (follows : ∀ x l (g : Equiv.Perm (Fin n)), sign (g • x) (l ∘ g.symm) = sign x l)
    (mark : S → Bool → S) (seed : W → S) (number : Fin n → S) (start : S) (rounds : ℕ) :
    let label x := (fun (l : Fin n → S) a => seed (sign x fun b => mark (l b) (b = a)))^[rounds] fun _ => start
    let key := leastWriting (sign · number) (byLabel label)
    (∀ x (g : Equiv.Perm (Fin n)), key (g • x) = key x) ∧
      (∀ x (g a : Equiv.Perm (Fin n)), g • x = x → sign ((a * g) • x) number = sign (a • x) number) ∧
      ((sign · number).Injective → ∀ x y, key x = key y ↔ ∃ g : Equiv.Perm (Fin n), g • x = y) := by
  intro label key
  have names : ReadsNoName (byLabel label) := (labels_right X S n (fun x l a => seed (sign x fun b => mark (l b) (b = a))) start
    (fun x l g a => congrArg seed (by
      rw [← follows x _ g]; exact congrArg _ (funext fun b => by simp [Equiv.symm_apply_eq]))) rounds).2.1
  refine ⟨fun x g => congrArg Finset.min (Finset.ext fun w => ?_), fun x g a h => by rw [mul_smul, h], fun inj =>
    (key_right (Equiv.Perm (Fin n)) X W (sign · number) inj).2 _ names⟩
  simp only [Finset.mem_image, names.2]
  exact ⟨fun ⟨a, ha, e⟩ => ⟨a * g, ha, by rwa [mul_smul]⟩, fun ⟨a, ha, e⟩ => ⟨a * g⁻¹, by simpa, by simpa [mul_smul] using e⟩⟩

mutual
/-- A statement with its buffers renamed. -/
def renamed (g : Buffer → Buffer) : Stmt → Stmt
  | .loop a n range body => .loop a n range (renamedAll g body)
  | .load v b i => .load v (g b) i
  | .write b i e => .write (g b) i e
  | .assign v e => .assign v e
  | .choose v i j x y => .choose v i j x y
  | .accum v op e over => .accum v op e over
def renamedAll (g : Buffer → Buffer) : List Stmt → List Stmt
  | [] => []
  | s :: l => renamed g s :: renamedAll g l
end
def renameKernel (g : Buffer → Buffer) (K : Kernel) : Kernel :=
  ⟨K.inputs.map fun b => (g b.1, b.2), K.outputs.map fun b => (g b.1, b.2), renamedAll g K.body⟩

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) {g : Buffer → Buffer} (K : Kernel)
/-- The cell under the new name. -/
private theorem cellAt_renamed (inj : g.Injective) (l : List (Buffer × List ℕ)) (at_ : List (Name × ℤ)) (b : Buffer) (i : List Index) :
    cellAt (l.map fun b => (g b.1, b.2)) at_ (g b) i = (cellAt l at_ b i).map fun c => ⟨g c.buffer, c.place⟩ := by
  have : (l.map fun b => (g b.1, b.2)).lookup (g b) = l.lookup b := by
    induction l with
    | nil => rfl
    | cons e l ih => simp only [List.map_cons, List.lookup, ih, beq_eq_beq.2 inj.eq_iff]
  simp only [cellAt, this]
  cases i.mapM (Index.eval at_) <;> cases l.lookup b <;> try rfl
  simp only [Option.bind_eq_bind, Option.bind_some]; split <;> rfl

/-- The model whose load of a cell is that of the renamed one. -/
private def seeded (g : Buffer → Buffer) : Model V := { A with load := fun c => A.load ⟨g c.buffer, c.place⟩ }
private def moved (g : Buffer → Buffer) (l : List (Cell × V)) : List (Cell × V) := l.map fun e => (⟨g e.1.buffer, e.1.place⟩, e.2)
private theorem expr_seeded (at_ : List (Name × ℤ)) (held : List (Model.Slot V)) (e : Expr Name) :
    (seeded A g).expr at_ held e = A.expr at_ held e := by
  have (e : Expr V) : (seeded A g).eval id e = A.eval id e := by induction e <;> simp_all [Model.eval, seeded]
  exact congrArg (Option.map · _) (funext this)

mutual
private theorem step_renamed (inj : g.Injective) (at_ : List (Name × ℤ)) (held : List (Model.Slot V)) : ∀ s : Stmt,
    A.step (renameKernel g K) at_ held (renamed g s) = ((seeded A g).step K at_ held s).map (Prod.map id (moved g))
  | .loop a extent range body => by
    have all : ∀ (ts : List ℕ) (p : List (Model.Slot V) × List (Cell × V)), ts.foldlM (init := Prod.map id (moved g) p)
        (fun p (t : ℕ) => (A.steps (renameKernel g K) ((a, (t : ℤ)) :: at_) p.1 (renamedAll g body)).bind fun q =>
          some (q.1.filter fun h => h.2.2.contains a || p.1.any (·.1 = h.1), p.2 ++ q.2)) =
        (ts.foldlM (init := p) fun p (t : ℕ) => ((seeded A g).steps K ((a, (t : ℤ)) :: at_) p.1 body).bind fun q =>
          some (q.1.filter fun h => h.2.2.contains a || p.1.any (·.1 = h.1), p.2 ++ q.2)).map (Prod.map id (moved g)) := by
      refine fun ts => ts.rec (fun _ => rfl) fun t ts ih p => ?_
      simp only [List.foldlM_cons, Prod.map_fst, Prod.map_snd, id, steps_renamed inj _ p.1 body]
      cases (seeded A g).steps K ((a, (t : ℤ)) :: at_) p.1 body; · rfl
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, ← ih]
      simp [moved]
    rw [renamed, Model.step, Model.step]
    cases range.elim (some (extent : ℤ)) (Index.eval at_); · rfl
    simp only [Option.bind_some]; split; exacts [rfl, all _ (held, [])]
  | .load v b i => by
    rw [renamed, Model.step, Model.step, renameKernel, cellAt_renamed inj]; cases cellAt K.inputs at_ b i <;> rfl
  | .write b i e => by
    rw [renamed, Model.step, Model.step, renameKernel, cellAt_renamed inj, expr_seeded]
    cases cellAt K.outputs at_ b i <;> cases A.expr at_ held e <;> rfl
  | .assign v e => by rw [renamed, Model.step, Model.step, expr_seeded]; cases A.expr at_ held e <;> rfl
  | .choose v i j x y => by
    rw [renamed, Model.step, Model.step, expr_seeded, expr_seeded]
    cases i.eval at_ <;> cases j.eval at_ <;> cases A.expr at_ held x <;> cases A.expr at_ held y <;> rfl
  | .accum v op e over => by
    simp only [renamed, Model.step, expr_seeded]
    split; · rfl
    cases A.expr at_ held e; · rfl
    simp only [Option.bind_eq_bind, Option.bind_some]; split <;> cases op <;> rfl
private theorem steps_renamed (inj : g.Injective) (at_ : List (Name × ℤ)) (held : List (Model.Slot V)) : ∀ l : List Stmt,
    A.steps (renameKernel g K) at_ held (renamedAll g l) = ((seeded A g).steps K at_ held l).map (Prod.map id (moved g))
  | [] => rfl
  | s :: rest => by
    rw [renamedAll, Model.steps, Model.steps, step_renamed inj at_ held s]
    rcases (seeded A g).step K at_ held s with _ | p; · rfl
    simp only [Option.map_some, Option.bind_some, Prod.map_fst, id, steps_renamed inj at_ p.1 rest]
    cases (seeded A g).steps K at_ p.1 rest <;> simp [moved]
end

/-- **A fingerprint follows a renaming,** so `follows` holds for kernels: the renamed kernel gives, with the seed of a buffer under
its new name, what the kernel gave. A seed is what the loads and `place` make of a buffer. -/
theorem fingerprint_renamed {W : Type} [AddCommMonoid W] (place : Cell → V → W) (inj : g.Injective) :
    A.fingerprint place (renameKernel g K) =
      ({ A with load := fun c => A.load ⟨g c.buffer, c.place⟩ } : Model V).fingerprint (fun c => place ⟨g c.buffer, c.place⟩) K := by
  change _ = (seeded A g).fingerprint _ K
  rw [Model.fingerprint, Model.run, show (renameKernel g K).body = renamedAll g K.body from rfl, steps_renamed A K inj,
    Model.fingerprint, Model.run]
  cases (seeded A g).steps K [] [] K.body <;> simp [moved, Function.comp_def]
end

/-! ### A maximum -/

/-- **A value of fixed size cannot hold a maximum.** Whatever the maximum is, over `n` values one of them can be left out where there
are fewer than `2 ^ n` values in all. -/
theorem forgets {V : Type} [Fintype V] [SemilatticeSup V] [OrderBot V] {n : ℕ} (few : Fintype.card V < 2 ^ n) (v : Fin n → V) :
    ∃ i, (Finset.univ.erase i).sup v = Finset.univ.sup v := by
  classical
  obtain ⟨S, T, ne, e⟩ := Fintype.exists_ne_map_eq_of_card_lt (fun S : Finset (Fin n) => S.sup v) (by simpa using few)
  wlog h : ∃ i ∈ S, i ∉ T generalizing S T
  · push Not at h
    refine this T S ne.symm e.symm ?_
    by_contra k; push Not at k; exact ne (Finset.Subset.antisymm h k)
  obtain ⟨i, hi, no⟩ := h
  refine ⟨i, le_antisymm (Finset.sup_mono (Finset.erase_subset ..)) (Finset.sup_le fun j _ => ?_)⟩
  by_cases ji : j = i
  · subst ji
    exact (Finset.le_sup hi).trans (e.le.trans (Finset.sup_mono fun k hk => by simp; rintro rfl; exact no hk))
  · exact Finset.le_sup (by simp [ji])

/-- **A maximum that keeps its operands.** `known` gives the operands of a value: those it was made of where it is a maximum, else
itself, with the literals apart as one number. `pack` makes the value of a set of operands. The laws hold where `known` reads back
what `pack` was given. Such a table is filled as the maxima are taken. -/
theorem sets_lawful {V : Type} [AddCommGroup V] [Module ℚ V] [DecidableEq V] (A : Model V)
    (known : V → Finset V × WithBot ℚ) (pack : Finset V × WithBot ℚ → V) (literal : ∀ q : ℚ, known (q • A.one) = (∅, ↑q))
    (single : ∀ x, pack (known x) = x) (back : ∀ x y, known (pack (known x ⊔ known y)) = known x ⊔ known y) :
    ∃ B : Model V, B.join = (fun x y => pack (known x ⊔ known y)) ∧ B.times = A.times ∧ B.over = A.over ∧ B.call = A.call ∧
      B.load = A.load :=
  ⟨{ A with
      join := fun x y => pack (known x ⊔ known y)
      join_comm := fun x y => by rw [sup_comm]
      join_assoc := fun x y z => by rw [back, back, sup_assoc]
      join_self := fun x => by rw [sup_idem, single]
      join_lit := fun p q => by
        rw [literal, literal, ← single (max p q • A.one), literal]; simp }, rfl, rfl, rfl, rfl, rfl⟩

end NormalForm.Core.Hash
