import NormalForm.Core.HashLoads
import NormalForm.Core.Repeats

/-!
# A chain of steps is one loop with a state

A chain is a row of values, each one step applied to the value before. Written as one loop it stores the value of every step in a
buffer, the *state*, and each cell loads the one before. By value such a load is the term of that cell. So the work is in what has to be
asked of the kernel as written, and no trip is listed.
-/

namespace NormalForm.Core.Roll
open Hash Walk
open NormalForm.Statement (term)

attribute [-instance] List.LE' List.instLinearOrder

variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) {ι : Type}

/-! ### The rolled body -/

/-- What a step loads: the state at `x`, as the step before left it, or a cell that moves by one stride from step to step. A cell that
does not move has the stride 0. -/
inductive Arg (ι : Type)
  | state (x : ι)
  | walk (first : Cell) (stride : List ℤ)
/-- The cell of a walk at step `t`. -/
def walked (c : Cell) (stride : List ℤ) (t : ℤ) : Cell := ⟨c.buffer, List.zipWith (fun p d => p + t * d) c.place stride⟩
/-- What step `t` loads, where the state after `t` steps is in the cells `S t`. -/
def Arg.at (S : ℕ → ι → Cell) (t : ℕ) : Arg ι → Cell
  | .state x => back (S t x)
  | .walk c d => walked c d t

/-- **The rolled body:** `S[0, x] = seed x`, and `for t in 0..n: S[t + 1, x] = step x`, which loads `S[t, ·]`. The trips are those of `ts`.
Cell 0 is the seed, and there is a cell for every step. -/
def rows (S : ℕ → ι → Cell) (cells : List ι) (seed : ι → Term) (step : ι → Expr (Arg ι)) (ts : List ℕ) : Linked :=
  cells.map (fun x => (S 0 x, seed x)) ++ ts.flatMap fun t => cells.map fun x => (S (t + 1) x, map (Arg.at S t) (step x))

/-- **The roll keeps the table.** `σ` has the values of the kernel as written, with that of each step in its cell of `S`. Three facts are
asked of them: the seed is the first, each is the step of the one before, and the `rest` is as it was. Then the rolled body has these
values, whatever the number of steps. A reader of any step loads its cell. -/
theorem rolled {S : ℕ → ι → Cell} {cells : List ι} {seed : ι → Term} {step : ι → Expr (Arg ι)} {n : ℕ} {rest : Linked} {σ τ : Cell → V}
    (start : ∀ x ∈ cells, σ (S 0 x) = (A.linked σ).hash (seed x))
    (follows : ∀ t < n, ∀ x ∈ cells, σ (S (t + 1) x) = (A.linked σ).hash (map (Arg.at S t) (step x)))
    (others : A.Solves rest σ) {rank : Cell → ℕ} (down : Model.Down (rows S cells seed step (List.range n) ++ rest) rank)
    (hτ : A.Solves (rows S cells seed step (List.range n) ++ rest) τ) :
    ∀ e ∈ rows S cells seed step (List.range n) ++ rest, τ e.1 = σ e.1 := by
  refine A.one_value (fun e he => ⟨e.2, he, .refl _⟩) down hτ fun e he => ?_
  simp only [rows, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_range] at he
  rcases he with (⟨x, hx, rfl⟩ | ⟨t, ht, x, hx, rfl⟩) | he
  exacts [start x hx, follows t ht x hx, others e he]

/-! ### The steps are calls of one subroutine -/

private theorem eval_map {α β : Type} (f : β → V) (g : α → β) (t : Expr α) : A.eval f (map g t) = A.eval (f ∘ g) t := by
  induction t <;> simp_all [map, Model.eval]
private theorem eval_congr {α : Type} {f g : α → V} {t : Expr α} (h : ∀ a ∈ leaves t, f a = g a) : A.eval f t = A.eval g t := by
  induction t <;> simp_all [leaves, Model.eval, or_imp, forall_and]

private theorem eval_load {α : Type} (load : Cell → V) (f : α → V) (t : Expr α) : Model.eval { A with load } f t = A.eval f t := by
  induction t <;> simp_all [Model.eval]

/-- **The walk gives the step.** `b t` is step `t` as written, where each of its loads is one of an argument, and `hold t` is what the
arguments hold. The walk matches each step with the first. The arguments it returns are asked one thing (`passes`): each holds the
state after `t` steps, or walks by a stride of its own. Then step `t` is the step that is read off the first one. -/
theorem calls {k n : ℕ} {near : Node → Node → Bool} {b : ℕ → Body k} {m : ℕ → Walk.Names} {g : ℕ → Buffer → Buffer}
    (one : ∀ t < n, (m t, 1) ∈ walk near (ofBody (b 0)) (ofBody (b t)) []) (of : ∀ t < n, (m t).Of (g t))
    {S : ℕ → ι → Cell} {σ : Cell → V} {hold : ℕ → Cell → V} (arg : Cell → Arg ι) (x : Trip k)
    (passes : ∀ t < n, ∀ c ∈ leaves (term ((b 0).at x)), hold t ⟨g t c.buffer, c.place⟩ = (A.linked σ).load ((arg c).at S t)) :
    ∀ t < n, Model.hash { A with load := hold t } (term ((b t).at x)) =
      (A.linked σ).hash (map (Arg.at S t) (map arg (term ((b 0).at x)))) := by
  intro t ht
  rw [← (Repeats.call_right (one t ht) (of t ht) x).1, Model.hash, Model.hash, eval_map, eval_map]
  exact (eval_load A _ _ _).trans ((eval_congr A (passes t ht)).trans (eval_load A _ _ _).symm)

/-! ### Prefix sums -/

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
    (hτ : A.Solves (rows S [()] (fun _ => seed) (fun _ => text h (.leaf (.state ())) (.leaf (.walk x stride))) (List.range n)) τ) :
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
def run (load : Cell → V) (step : ι → Expr (Arg ι)) (first : ι → V) : ℕ → ι → V
  | 0 => first
  | t + 1 => fun x => A.eval (hold load (run load step first t) t) (step x)
/-- A text for each leaf. -/
def plug {α β : Type} (f : α → Expr β) : Expr α → Expr β
  | .lit q => .lit q
  | .leaf a => f a
  | .add x y => .add (plug f x) (plug f y)
  | .sub x y => .sub (plug f x) (plug f y)
  | .neg x => .neg (plug f x)
  | .mul x y => .mul (plug f x) (plug f y)
  | .max x y => .max (plug f x) (plug f y)
  | .div x y => .div (plug f x) (plug f y)
  | .call g x => .call g (plug f x)
/-- `j` steps written into one another, as the text of a step of a loop that takes `k` at a time. -/
def several (k : ℕ) (step : ι → Expr (Arg ι)) : ℕ → ι → Expr (Arg ι)
  | 0, x => .leaf (.state x)
  | j + 1, x => plug (fun | .state y => several k step j y | .walk c d => .leaf (.walk (walked c d j) (d.map (k * ·)))) (step x)

/-- **One chain.** Whatever follows step by step is what the loop carries. And `k` steps at a time give every `k`-th value of the
chain of single steps, with `k` times the strides. So both are written from one table, and only a pick tells them apart. -/
theorem together (load : Cell → V) (step : ι → Expr (Arg ι)) :
    (∀ (s : ℕ → ι → V) (n : ℕ), (∀ t < n, ∀ x, s (t + 1) x = A.eval (hold load (s t) t) (step x)) →
      ∀ t ≤ n, s t = run A load step (s 0) t) ∧
    ∀ (first : ι → V) (k t : ℕ), run A load (several k step k) first t = run A load step first (k * t) := by
  constructor
  · intro s n h t
    induction t with
    | zero => exact fun _ => rfl
    | succ t ih => exact fun ht => funext fun x => by rw [h t ht, ih (Nat.le_of_succ_le ht)]; rfl
  intro first k t
  induction t with
  | zero => rfl
  | succ t ih =>
    have plugged {α β : Type} (f : β → V) (g : α → Expr β) (u : Expr α) : A.eval f (plug g u) = A.eval (fun a => A.eval f (g a)) u := by
      induction u <;> simp_all [plug, Model.eval]
    have inner : ∀ j x, A.eval (hold load (run A load step first (k * t)) t) (several k step j x) = run A load step first (k * t + j) x := by
      intro j
      induction j with
      | zero => exact fun _ => rfl
      | succ j ih =>
        intro x
        rw [several, plugged, ← add_assoc, run]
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

/-- **The pick:** the most steps, then the smallest seed, and then the least code. -/
def pick {C : Type} (steps seed : C → ℕ) (code : C → List ℤ) (found : List C) : Option C :=
  (sortBy (fun c => -(steps c : ℤ) :: (seed c : ℤ) :: code c) found).head?
/-- **It is a function of the chains that a table has,** in whatever order they are found. No other one has more steps. -/
theorem pick_one {C : Type} {steps seed : C → ℕ} {code : C → List ℤ} {found found' : List C} (same : found.Perm found')
    (apart : ∀ c ∈ found, ∀ d ∈ found, code c = code d → c = d) : pick steps seed code found = pick steps seed code found' ∧
      ∀ c ∈ pick steps seed code found, ∀ d ∈ found, steps d ≤ steps c := by
  refine ⟨congrArg List.head? ((Repeats.one_text).1 same fun c hc d hd e => apart c hc d hd (by simp_all)), fun c hc d hd => ?_⟩
  have sorted := Terms.sortBy_sorted (fun c => -(steps c : ℤ) :: (seed c : ℤ) :: code c) found
  obtain ⟨l, hl⟩ := List.head?_eq_some_iff.1 hc
  have mem := (Terms.sortBy_perm (fun c => -(steps c : ℤ) :: (seed c : ℤ) :: code c) found).mem_iff.2 hd
  rw [hl] at sorted mem
  rcases List.mem_cons.1 mem with rfl | mem
  · exact le_rfl
  · have := (List.pairwise_cons.1 sorted).1 d mem
    by_contra less
    exact List.not_lt.2 this (List.cons_lt_cons_iff.2 (.inl (by omega)))

/-! ### A few steps -/

variable {W : Type} [AddCommMonoid W]

/-- **The fingerprint of a few steps.** Every load of a stored cell has the value `stand` of that cell. The seed is run, and then the first
`few` steps and the last. The number of steps goes in with `mark`. -/
def short (few : ℕ) (mark : ℕ → V → V) (place : Cell → V → W) (stand : Cell → V) (S : ℕ → ι → Cell) (cells : List ι) (seed : ι → Term)
    (step : ι → Expr (Arg ι)) (n : ℕ) : W :=
  ((rows S cells seed step (keep few true n)).map fun e => place e.1 (mark n ((A.linked stand).hash e.2))).sum

/-- **What "in one form" has to mean.** The state has the same cells and as many steps. By the laws the seed is the same, and so is each step
that is kept, *with the load of the state as a load like any other*. Then two spellings have one short fingerprint, whatever stands in. -/
theorem few_steps (few : ℕ) (mark : ℕ → V → V) (place : Cell → V → W) (stand : Cell → V) {S : ℕ → ι → Cell} {cells : List ι}
    {seed seed' : ι → Term} {step step' : ι → Expr (Arg ι)} {n : ℕ} (start : ∀ x ∈ cells, Equal (seed x) (seed' x))
    (same : ∀ t ∈ keep few true n, ∀ x ∈ cells, Equal (map (Arg.at S t) (step x)) (map (Arg.at S t) (step' x))) :
    short A few mark place stand S cells seed step n = short A few mark place stand S cells seed' step' n := by
  simp only [short, rows, List.map_append, List.map_flatMap, List.map_map]
  congr 2
  · exact List.map_congr_left fun x hx => by simp only [Function.comp, (A.linked stand).one_hash (start x hx)]
  · refine List.flatMap_congr fun t ht => List.map_congr_left fun x hx => ?_
    simp only [Function.comp, (A.linked stand).one_hash (same t ht x hx)]

end NormalForm.Core.Roll
