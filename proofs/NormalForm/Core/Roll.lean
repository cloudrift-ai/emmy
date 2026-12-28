import NormalForm.Core.HashLoads
import NormalForm.Core.Repeats

/-!
# Copies that walk are one loop

**Copies** are one computation written out several times, with one whole number in it that counts the copies. They are the trips of one loop:
trip `t` is the body with `t` put in wherever the coordinate stands. That can be an index, which then moves by a fixed stride, the extent of
a loop inside, a test on a coordinate, or a whole-number argument. The copies can be statements, operands of one collection, or a *chain*,
where each reads the result of the one before. The roll reads the body as it is written. It lists no trip, and finds no loop in a table.
-/

namespace NormalForm.Core.Roll
open Hash Walk
open NormalForm.Statement (term)
open private map_map from NormalForm.Core.HashLimits

attribute [-instance] List.LE' List.instLinearOrder

variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) {ι α : Type}

private theorem eval_map {α β : Type} (f : β → V) (g : α → β) (t : Expr α) : A.eval f (map g t) = A.eval (f ∘ g) t := by
  induction t <;> simp_all [map, fill, Model.eval]
private theorem eval_congr {α : Type} {f g : α → V} {t : Expr α} (h : ∀ a ∈ leaves t, f a = g a) : A.eval f t = A.eval g t := by
  induction t <;> simp_all [leaves, Model.eval, or_imp, forall_and]

/-! ### Copies -/

/-- The cell of a walk at trip `t`: it starts at `c`, and moves by one stride from trip to trip. What does not move has the stride 0. -/
def walked (c : Cell) (stride : List ℤ) (t : ℤ) : Cell := ⟨c.buffer, List.zipWith (fun p d => p + t * d) c.place stride⟩

/-- **Copies are the trips of one loop body.** `a t` is the body of the loop with `t` put in, and `b t` is copy `t` as written. Each load is
one of an argument, and `view t` says which cell that is. The walk matches the two, and returns the arguments. They are asked one thing
(`walks`): each is at the cell that the loop has for it at trip `t`. For an argument that moves, `at_ t` is `walked · · t`. Where `t` stands
in the arguments alone, every `a t` is the first copy. -/
theorem copies {k n : ℕ} {near : Node → Node → Bool} {a b : ℕ → Body k} {m : ℕ → Walk.Names} {g : ℕ → Buffer → Buffer}
    (one : ∀ t < n, (m t, 1) ∈ walk near (ofBody (a t)) (ofBody (b t)) []) (of : ∀ t < n, (m t).Of (g t))
    {view : ℕ → Cell → Cell} {at_ : ℕ → α → Cell} (arg : Cell → α) (x : Trip k)
    (walks : ∀ t < n, ∀ c ∈ leaves (term ((a t).at x)), view t ⟨g t c.buffer, c.place⟩ = at_ t (arg c)) :
    ∀ t < n, Equal (map (view t) (term ((b t).at x))) (map (at_ t) (map arg (term ((a t).at x)))) := by
  intro t ht
  have := equal_map (view t) ((spell_iff _ _).2 (Repeats.call_right (V := Terms.Meaning) (one t ht) (of t ht) x).2)
  rw [map_map _ _ (fun c => at_ t (arg c)) _ (walks t ht)] at this
  rw [map_map _ _ (fun c => at_ t (arg c)) _ fun _ _ => rfl]
  exact this.symm

/-- `for t in ts: for x in cells t: store t x = step t x`, where trip `t` loads the cells `at_ t`. Every part may depend on the trip. -/
def loop (cells : ℕ → List ι) (store : ℕ → ι → Cell) (at_ : ℕ → α → Cell) (step : ℕ → ι → Expr α) (ts : List ℕ) : Linked :=
  ts.flatMap fun t => (cells t).map fun x => (store t x, map (at_ t) (step t x))

/-- **Copies as statements.** `T` has the stores `copy t x`, in any order and between any others. With the loop in their place the table is
the same, whichever cells are read in order. Nothing is asked of how `cells` and `step` depend on the trip. A copy can load what an earlier
one stores: that load is an argument like any other. -/
theorem stores {T rest : Linked} {cells : ℕ → List ι} {store : ℕ → ι → Cell} {at_ : ℕ → α → Cell} {step : ℕ → ι → Expr α} {n : ℕ}
    {copy : ℕ → ι → Term} (as_ : T.Perm (((List.range n).flatMap fun t => (cells t).map fun x => (store t x, copy t x)) ++ rest))
    (once : (T.map Prod.fst).Nodup) (same : ∀ t < n, ∀ x ∈ cells t, Equal (copy t x) (map (at_ t) (step t x))) :
    ∀ C, Hash.written C T = Hash.written C (loop cells store at_ step (List.range n) ++ rest) := by
  refine (one_table once ((as_.map _).trans (.of_eq ?_))).2
  simp only [loop, List.map_append, List.map_flatMap, List.map_map]
  congr 1
  refine List.flatMap_congr fun t ht => List.map_congr_left fun x hx => ?_
  simp only [Function.comp, (spell_iff _ _).1 (same t (List.mem_range.1 ht) x hx)]

/-! ### Copies in one collection -/

/-- The operation of a collection, for two values. -/
def two : Head → V → V → V | .product => A.times | .maximum => A.join | _ => (· + ·)
/-- The operations whose operands are a collection. -/
def Collects : Head → Prop | .sum .. | .product | .maximum => True | _ => False

private theorem two_laws (h : Head) : Std.Associative (two A h) ∧ Std.Commutative (two A h) := by
  cases h <;> exact ⟨⟨by first | exact A.times_assoc | exact A.join_assoc | exact add_assoc⟩,
    ⟨by first | exact A.times_comm | exact A.join_comm | exact add_comm⟩⟩
private theorem fold_cons {h : Head} (c : Collects h) (a : V) (l : List V) : fold A h (a :: l) = l.foldl (two A h) a := by
  cases h with
  | sum => simp only [fold, two]; exact List.sum_eq_foldl.trans (by simp)
  | product => simp [fold, two, A.times_one]
  | maximum => rfl
  | _ => exact c.elim
private theorem fold_perm {h : Head} (c : Collects h) {l m : List V} (p : l.Perm m) : fold A h l = fold A h m := by
  have := two_laws A h
  have comm := this.1; have assoc := this.2
  induction p with
  | nil => rfl
  | cons a p => rw [fold_cons A c, fold_cons A c]; exact p.foldl_eq' (fun x _ y _ z => by rw [comm.assoc, assoc.comm x y, ← comm.assoc]) a
  | swap a b l => rw [fold_cons A c, fold_cons A c, List.foldl_cons, List.foldl_cons, assoc.comm]
  | trans _ _ h k => exact h.trans k

/-- **Copies as operands.** `l` has the operands `copy t`, in any order and between any others. With the loop over them as one operand the
collection has the same value. The operation is a sum, a product or a maximum. -/
theorem operands {h : Head} (c : Collects h) {l rest : List V} {n : ℕ} (some_ : 0 < n) {copy : ℕ → Term} {at_ : ℕ → α → Cell} {step : ℕ → Expr α}
    (as_ : l.Perm ((List.range n).map (fun t => A.hash (copy t)) ++ rest)) (same : ∀ t < n, Equal (copy t) (map (at_ t) (step t))) :
    fold A h l = fold A h (fold A h ((List.range n).map fun t => A.hash (map (at_ t) (step t))) :: rest) := by
  have trips : (List.range n).map (fun t => A.hash (copy t)) = (List.range n).map fun t => A.hash (map (at_ t) (step t)) :=
    List.map_congr_left fun t ht => A.one_hash (same t (List.mem_range.1 ht))
  rw [fold_perm A c as_, trips]
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero some_.ne'
  rw [List.range_succ_eq_map, List.map_cons, List.cons_append, fold_cons A c, fold_cons A c, fold_cons A c, List.foldl_append]

/-! ### Copies in a chain -/

/-- What a step loads: the state at `x`, as the step before left it, or a cell that walks. -/
inductive Arg (ι : Type)
  | state (x : ι)
  | walk (first : Cell) (stride : List ℤ)
/-- What step `t` loads, where the state after `t` steps is in the cells `S t`. -/
def Arg.at (S : ℕ → ι → Cell) (t : ℕ) : Arg ι → Cell
  | .state x => back (S t x)
  | .walk c d => walked c d t

/-- **The rolled chain:** `S[0, x] = seed x`, and `for t in ts: S[t + 1, x] = step t x`, which loads `S[t, ·]`. It is a loop as in `stores`.
Cell 0 is the seed, and there is a cell for every step. The state after `t` steps has the cells of `cells t`. -/
def rows (S : ℕ → ι → Cell) (cells : ℕ → List ι) (seed : ι → Term) (step : ℕ → ι → Expr (Arg ι)) (ts : List ℕ) : Linked :=
  (cells 0).map (fun x => (S 0 x, seed x)) ++ loop (fun t => cells (t + 1)) (fun t => S (t + 1)) (Arg.at S) step ts

/-- **A state that is not loaded yet.** Where each step loads the result of the one before, the chain is a case of `stores`. In a flat prefix
sum no step does, and the loop has loads that the kernel had not. So here the values are asked: `σ` has those of the kernel as written,
with that of each step in its cell of `S`. If the seed is the first, each is the step of the one before, and the `rest` is as it was, the
rolled body has these values. -/
theorem rolled {S : ℕ → ι → Cell} {cells : ℕ → List ι} {seed : ι → Term} {step : ℕ → ι → Expr (Arg ι)} {n : ℕ} {rest : Linked} {σ τ : Cell → V}
    (start : ∀ x ∈ cells 0, σ (S 0 x) = (A.linked σ).hash (seed x))
    (follows : ∀ t < n, ∀ x ∈ cells (t + 1), σ (S (t + 1) x) = (A.linked σ).hash (map (Arg.at S t) (step t x)))
    (others : A.Solves rest σ) {rank : Cell → ℕ} (down : Model.Down (rows S cells seed step (List.range n) ++ rest) rank)
    (hτ : A.Solves (rows S cells seed step (List.range n) ++ rest) τ) :
    ∀ e ∈ rows S cells seed step (List.range n) ++ rest, τ e.1 = σ e.1 := by
  refine A.one_value (fun e he => ⟨e.2, he, .refl _⟩) down hτ fun e he => ?_
  simp only [rows, loop, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_range] at he
  rcases he with (⟨x, hx, rfl⟩ | ⟨t, ht, x, hx, rfl⟩) | he
  exacts [start x hx, follows t ht x hx, others e he]

/-! ### Prefix sums -/

/-- **A collection that grows is a state.** `C'` has the operands of `C`, each under `φ`, and those of `D`. Then its value is the step
`s ↦ φ s + D` of that of `C`. The operation is a sum, a product or a maximum. `φ` goes through it: nothing at all, or in a sum a multiple.
What a collection starts from is one of its operands. -/
theorem collected {h : Head} (c : Collects h) {φ : V → V} (through : ∀ x y, φ (two A h x y) = two A h (φ x) (φ y)) {C D C' : List V}
    (some_ : C ≠ [] ∧ D ≠ []) (more : C'.Perm (C.map φ ++ D)) : fold A h C' = two A h (φ (fold A h C)) (fold A h D) := by
  obtain ⟨⟨a, C, rfl⟩, b, D, rfl⟩ := And.intro (List.exists_cons_of_ne_nil some_.1) (List.exists_cons_of_ne_nil some_.2)
  have assoc := (two_laws A h).1
  rw [fold_perm A c more, List.map_cons, List.cons_append, fold_cons A c, fold_cons A c, fold_cons A c, List.foldl_append, List.foldl_cons,
    List.foldl_assoc]
  congr 2
  clear more some_
  induction C generalizing a with
  | nil => rfl
  | cons x C ih => rw [List.map_cons, List.foldl_cons, List.foldl_cons, ← through, ih]

/-- Two texts put together by the operation. -/
def text : Head → Expr (Arg ι) → Expr (Arg ι) → Expr (Arg ι) | .product => .mul | .maximum => .max | _ => .add

/-- **Prefix sums:** `c[0] = seed`, and `c[t + 1] = c[t] + x[t]`. At every size cell `t` is the whole collection: the seed with the first
`t` operands. The same for a product and a maximum. -/
theorem running {h : Head} (c : Collects h) {S : ℕ → Unit → Cell} {seed : Term} {x : Cell} {stride : List ℤ} {n : ℕ} {τ : Cell → V}
    (hτ : A.Solves (rows S (fun _ => [()]) (fun _ => seed) (fun _ _ => text h (.leaf (.state ())) (.leaf (.walk x stride))) (List.range n)) τ) :
    ∀ t ≤ n, τ (S t ()) = fold A h ((A.linked τ).hash seed :: (List.range t).map fun i : ℕ => (A.linked τ).load (walked x stride i)) := by
  intro t
  induction t with
  | zero => exact fun _ => (hτ (S 0 (), seed) (by simp [rows])).trans (by rw [fold_cons A c]; rfl)
  | succ t ih =>
    intro ht
    have held : (A.linked τ).load (back (S t ())) = τ (S t ()) := by
      have (b : ℕ) : (2 * b + 1) / 2 = b := by omega
      simp [Model.linked, back, this]
    refine (hτ (S (t + 1) (), _) (List.mem_append_right _ (List.mem_flatMap.2 ⟨t, List.mem_range.2 ht, List.mem_map_of_mem (by simp)⟩))).trans ?_
    rw [collected A c (φ := id) (C := (A.linked τ).hash seed :: (List.range t).map fun i : ℕ => (A.linked τ).load (walked x stride i))
      (D := [(A.linked τ).load (walked x stride t)]) (fun _ _ => rfl) (by simp) (by simp [List.range_succ]), id,
      ← ih (Nat.le_of_succ_le ht), fold_cons A c, ← held]
    cases h <;> rfl

/-! ### One step at a time, or several -/

/-- What an argument holds at step `t`. -/
def hold (load : Cell → V) (s : ι → V) (t : ℕ) : Arg ι → V
  | .state x => s x
  | .walk c d => load (walked c d t)
/-- **A loop that carries a value.** It is what a recurrence of the frontend says, and what the rolled body stores. -/
def run (load : Cell → V) (step : ℕ → ι → Expr (Arg ι)) (first : ι → V) : ℕ → ι → V
  | 0 => first
  | t + 1 => fun x => A.eval (hold load (run load step first t) t) (step t x)

/-- `j` steps written into one another, as the text of step `t` of a loop that takes `k` at a time. -/
def several (k : ℕ) (step : ℕ → ι → Expr (Arg ι)) (t : ℕ) : ℕ → ι → Expr (Arg ι)
  | 0, x => .leaf (.state x)
  | j + 1, x => fill (fun | .state y => several k step t j y | .walk c d => .leaf (.walk (walked c d j) (d.map (k * ·)))) (step (k * t + j) x)

/-- **One chain.** Whatever follows step by step is what the loop carries. And `k` steps at a time give every `k`-th value of the
chain of single steps, with `k` times the strides. So both are written from one table, and only a pick tells them apart. -/
theorem together (load : Cell → V) (step : ℕ → ι → Expr (Arg ι)) :
    (∀ (s : ℕ → ι → V) (n : ℕ), (∀ t < n, ∀ x, s (t + 1) x = A.eval (hold load (s t) t) (step t x)) →
      ∀ t ≤ n, s t = run A load step (s 0) t) ∧
    ∀ (first : ι → V) (k t : ℕ), run A load (fun t => several k step t k) first t = run A load step first (k * t) := by
  constructor
  · intro s n h t
    induction t with
    | zero => exact fun _ => rfl
    | succ t ih => exact fun ht => funext fun x => by rw [h t ht, ih (Nat.le_of_succ_le ht)]; rfl
  intro first k t
  induction t with
  | zero => rfl
  | succ t ih =>
    have inner : ∀ j x, A.eval (hold load (run A load step first (k * t)) t) (several k step t j x) = run A load step first (k * t + j) x := by
      intro j
      induction j with
      | zero => exact fun _ => rfl
      | succ j ih =>
        intro x
        rw [several, A.eval_fill, ← add_assoc, run]
        refine eval_congr A fun a _ => ?_
        cases a with
        | state y => exact ih y
        | walk c d =>
          simp only [Model.eval, hold, walked]
          congr 2
          refine List.ext_getElem (by simp) fun i _ _ => ?_
          simp only [List.getElem_zipWith, List.getElem_map]
          push_cast; ring
    funext x
    rw [run, ih]; exact inner k x

/-- **The pick:** the least `seed`, then the most `steps`, and then the least code. Operands have no order and so no seed: there `seed` is 0
for all. -/
def pick {C : Type} (seed steps : C → ℕ) (code : C → List ℤ) (found : List C) : Option C :=
  (sortBy (fun c => (seed c : ℤ) :: -(steps c : ℤ) :: code c) found).head?
/-- **It is a function of what a table has,** in whatever order that is found. Any other one has a later seed, or the same seed and fewer
steps, or as many and no less code. So a chain that takes several steps at a time is not picked where the one of single steps is found from
its seed. -/
theorem pick_one {C : Type} {seed steps : C → ℕ} {code : C → List ℤ} {found found' : List C} (same : found.Perm found')
    (apart : ∀ c ∈ found, ∀ d ∈ found, code c = code d → c = d) : pick seed steps code found = pick seed steps code found' ∧
      ∀ c ∈ pick seed steps code found, ∀ d ∈ found,
        seed c < seed d ∨ seed c = seed d ∧ (steps d < steps c ∨ steps d = steps c ∧ code c ≤ code d) := by
  refine ⟨congrArg List.head? (Repeats.one_text.1 same fun c hc d hd _ e => apart c hc d hd (List.cons.inj e).2), fun c hc d hd => ?_⟩
  have sorted := Terms.sortBy_sorted (fun c => (seed c : ℤ) :: -(steps c : ℤ) :: code c) found
  obtain ⟨l, hl⟩ := List.head?_eq_some_iff.1 hc
  have mem := (Terms.sortBy_perm (fun c => (seed c : ℤ) :: -(steps c : ℤ) :: code c) found).mem_iff.2 hd
  rw [hl] at sorted mem
  rcases List.mem_cons.1 mem with rfl | mem
  · exact .inr ⟨rfl, .inr ⟨rfl, List.le_refl _⟩⟩
  · have := (List.pairwise_cons.1 sorted).1 d mem
    by_contra less
    refine List.not_lt.2 this (List.cons_lt_cons_iff.2 ?_)
    rcases lt_trichotomy (seed c) (seed d) with h | h | h
    · exact absurd (.inl h) less
    · refine .inr ⟨by rw [h], List.cons_lt_cons_iff.2 ?_⟩
      rcases lt_trichotomy (steps c) (steps d) with k | k | k
      · exact .inl (by omega)
      · exact .inr ⟨by rw [k], List.not_le.1 fun le => less (.inr ⟨h, .inr ⟨k.symm, le⟩⟩)⟩
      · exact absurd (.inr ⟨h, .inl k⟩) less
    · exact .inl (by omega)

/-! ### Where a chain is cut

The copies of a chain stand in a row, and `roll i k` says that the `k` copies from copy `i` on are the trips of one loop. A **cover** cuts the
row into *pieces*: a loop of two copies or more, or one copy written out. Each cover is right in value (`stores`), so one has to be picked. -/

/-- `l` has the lengths of the pieces from copy `i` on. -/
def Cover (roll : ℕ → ℕ → Bool) : ℕ → List ℕ → Prop
  | _, [] => True
  | i, k :: l => 0 < k ∧ (k = 1 ∨ roll i k) ∧ Cover roll (i + k) l
/-- All covers of `n` copies from copy `i` on. -/
def covers (roll : ℕ → ℕ → Bool) (i : ℕ) : ℕ → List (List ℕ)
  | 0 => [[]]
  | n + 1 => (List.range (n + 1)).flatMap fun k =>
      if k = 0 ∨ roll i (k + 1) then (covers roll (i + k + 1) (n - k)).map ((k + 1) :: ·) else []
termination_by n => n
theorem mem_covers {roll : ℕ → ℕ → Bool} {i n : ℕ} {l : List ℕ} : l ∈ covers roll i n ↔ Cover roll i l ∧ l.sum = n := by
  induction n using Nat.strong_induction_on generalizing i l with | _ n ih => ?_
  match n, l with
  | 0, [] => simp [covers, Cover]
  | 0, k :: l => simp only [covers, Cover, List.mem_singleton, List.sum_cons, reduceCtorEq, false_iff]; omega
  | n + 1, [] => simp [covers]
  | n + 1, k :: l =>
    have rest (j : ℕ) := ih (n - j) (by omega) (i := i + j + 1) (l := l)
    simp only [covers, List.mem_flatMap, List.mem_range, List.mem_ite_nil_right, List.mem_map, List.cons.injEq, Cover, List.sum_cons]
    constructor
    · rintro ⟨j, hj, h, _, m, rfl, rfl⟩
      obtain ⟨c, s⟩ := (rest j).1 m
      exact ⟨⟨by omega, h.imp (by omega) id, c⟩, by omega⟩
    · rintro ⟨⟨pos, h, c⟩, s⟩
      obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
      exact ⟨k, by omega, h.imp (by omega) id, l, (rest k).2 ⟨c, by omega⟩, rfl, rfl⟩

/-- The copies of a cover that are written out. -/
def alone (l : List ℕ) : ℕ := l.count 1
/-- The lengths of the pieces, so that the longer one comes first. -/
def lengths (l : List ℕ) : List ℤ := l.map fun k : ℕ => -(k : ℤ)
/-- **The pick of a cover:** the fewest pieces, then the fewest loops, which is the most copies written out, and then the longest pieces from
the left on. A loop is longer than one copy, so of two covers the one whose loop has the smaller seed comes first, and then the one whose loop
has more steps. -/
def picked (roll : ℕ → ℕ → Bool) (i n : ℕ) : Option (List ℕ) := pick List.length alone lengths (covers roll i n)
private theorem lengths_inj : Function.Injective lengths := List.map_injective_iff.2 fun a b h => by simpa using h
/-- **It is one cover, and a function of `roll` alone.** It is a use of `pick_one`, with the pieces for the seed. -/
theorem picked_one (roll : ℕ → ℕ → Bool) (i n : ℕ) : ∃ c, picked roll i n = some c ∧ Cover roll i c ∧ c.sum = n ∧
    ∀ d, Cover roll i d → d.sum = n → c.length < d.length ∨ c.length = d.length ∧
      (alone d < alone c ∨ alone d = alone c ∧ lengths c ≤ lengths d) := by
  have ones n : ∀ i, Cover roll i (List.replicate n 1) := by
    induction n with
    | zero => exact fun _ => trivial
    | succ n ih => exact fun i => ⟨one_pos, .inl rfl, ih _⟩
  have perm := Terms.sortBy_perm (fun c => (c.length : ℤ) :: -(alone c : ℤ) :: lengths c) (covers roll i n)
  obtain ⟨c, l, h⟩ := List.exists_cons_of_ne_nil (List.ne_nil_of_mem (perm.mem_iff.2 (mem_covers.2 ⟨ones n i, by simp⟩)))
  have hc : picked roll i n = some c := by rw [picked, pick, h]; rfl
  have mem := mem_covers.1 (perm.mem_iff.1 (h ▸ List.mem_cons_self))
  exact ⟨c, hc, mem.1, mem.2, fun d hd s =>
    (pick_one (.refl _) fun _ _ _ _ e => lengths_inj e).2 c (Option.mem_def.2 hc) d (mem_covers.2 ⟨hd, s⟩)⟩
/-- **Behind its first piece the pick is the pick of the rest.** So a program finds it from the last copy back: for each start it tries every
first piece, with the pick that it has for the rest. -/
theorem picked_rest {roll : ℕ → ℕ → Bool} {i n k : ℕ} {l : List ℕ} (h : picked roll i n = some (k :: l)) :
    picked roll (i + k) (n - k) = some l := by
  obtain ⟨c, hc, cover, sum, least⟩ := picked_one roll i n
  obtain rfl := Option.some_inj.1 (hc.symm.trans h)
  obtain ⟨m, hm, cover', sum', least'⟩ := picked_one roll (i + k) (n - k)
  rw [List.sum_cons] at sum
  have one := least (k :: m) ⟨cover.1, cover.2.1, cover'⟩ (by rw [List.sum_cons]; omega)
  have two := least' l cover.2.2 (by omega)
  simp only [alone, lengths, List.length_cons, List.count_cons, List.map_cons, List.cons_le_cons_iff, lt_irrefl, true_and, false_or] at one two
  rw [hm, lengths_inj (List.le_antisymm (two.resolve_left (by omega) |>.2.resolve_left (by omega)).2
    (one.resolve_left (by omega) |>.2.resolve_left (by omega)).2)]

/-- Whole numbers that move by one stride each from copy to copy, over the `k` copies from `i` on. -/
def Even (at_ : ℕ → ι → ℤ) (i k : ℕ) : Prop := ∃ d : ι → ℤ, ∀ t < k, ∀ x, at_ (i + t) x = at_ i x + t * d x
/-- **What rolls, rolls in part.** So each part of a loop could be a loop. -/
theorem Even.part {at_ : ℕ → ι → ℤ} {i k : ℕ} (h : Even at_ i k) {a b : ℕ} (le : a + b ≤ k) : Even at_ (i + a) b := by
  obtain ⟨d, h⟩ := h
  refine ⟨d, fun t ht x => ?_⟩
  rw [add_assoc, h _ (by omega) x, h a (by omega) x]
  push_cast; ring

/-- A cover that takes the longest loop at each place, from the left on. -/
def Longest (roll : ℕ → ℕ → Bool) : ℕ → List ℕ → Prop
  | _, [] => True
  | i, k :: l => (∀ m, k < m → m ≤ k + l.sum → roll i m = false) ∧ Longest roll (i + k) l
/-- **One pass from the left finds how few pieces there can be.** It need not find the pick: of the covers with as many pieces another one can
have fewer loops. It uses that each part of what rolls does. A step of several copies has parts that do not, and then this fails. -/
theorem one_pass {roll : ℕ → ℕ → Bool} (part : ∀ i k a b, roll i k → a + b ≤ k → roll (i + a) b) {g c : List ℕ}
    (hg : Cover roll 0 g) (longest : Longest roll 0 g) (hc : Cover roll 0 c) (same : g.sum = c.sum) : g.length ≤ c.length := by
  -- `c` starts no later than `g`, and both end at one place
  suffices ∀ (c g : List ℕ) (i j : ℕ), j ≤ i → Cover roll i g → Longest roll i g → Cover roll j c → i + g.sum = j + c.sum →
      g.length ≤ c.length from this c g 0 0 le_rfl hg longest hc (by omega)
  intro c
  induction c with
  | nil =>
    rintro (_ | ⟨m, g⟩) i j le hg - - same
    · exact le_rfl
    · have := hg.1
      simp only [List.sum_cons, List.sum_nil] at same
      omega
  | cons k c ih =>
    rintro (_ | ⟨m, g⟩) i j le hg longest hc same
    · exact Nat.zero_le _
    simp only [List.sum_cons] at same
    refine Nat.succ_le_succ (ih g (i + m) (j + k) ?_ hg.2.2 longest.2 hc.2.2 (by omega))
    by_contra past
    have pos := hg.1
    have run := part j k (i - j) (j + k - i) (hc.2.1.resolve_left (by omega)) (by omega)
    rw [Nat.add_sub_cancel' le, longest.1 _ (by omega) (by omega)] at run
    cases run

/-! ### A few steps -/

variable {W : Type} [AddCommMonoid W]

/-- **The fingerprint of a few steps.** Every load of a stored cell has the value `stand` of that cell. The seed is run, and then the first
`few` steps and the last. The number of steps goes in with `mark`. -/
def short (few : ℕ) (mark : ℕ → V → V) (place : Cell → V → W) (stand : Cell → V) (S : ℕ → ι → Cell) (cells : ℕ → List ι) (seed : ι → Term)
    (step : ℕ → ι → Expr (Arg ι)) (n : ℕ) : W :=
  ((rows S cells seed step (keep few true n)).map fun e => place e.1 (mark n ((A.linked stand).hash e.2))).sum

/-- **What "in one form" has to mean.** The state has the same cells and as many steps. By the laws the seed is the same, and so is each step
that is kept, *with the load of the state as a load like any other*. Then two spellings have one short fingerprint, whatever stands in. -/
theorem few_steps (few : ℕ) (mark : ℕ → V → V) (place : Cell → V → W) (stand : Cell → V) {S : ℕ → ι → Cell} {cells : ℕ → List ι}
    {seed seed' : ι → Term} {step step' : ℕ → ι → Expr (Arg ι)} {n : ℕ} (start : ∀ x ∈ cells 0, Equal (seed x) (seed' x))
    (same : ∀ t ∈ keep few true n, ∀ x ∈ cells (t + 1), Equal (map (Arg.at S t) (step t x)) (map (Arg.at S t) (step' t x))) :
    short A few mark place stand S cells seed step n = short A few mark place stand S cells seed' step' n := by
  simp only [short, rows, loop, List.map_append, List.map_flatMap, List.map_map]
  congr 2
  · exact List.map_congr_left fun x hx => by simp only [Function.comp, (A.linked stand).one_hash (start x hx)]
  · refine List.flatMap_congr fun t ht => List.map_congr_left fun x hx => ?_
    simp only [Function.comp, (A.linked stand).one_hash (same t ht x hx)]

end NormalForm.Core.Roll
