import Mathlib.Data.Fin.VecNotation
import NormalForm.Core.Hash

/-!
# A sampled loop inside a sampled loop

A *stretch* is a run of trips on which every test answers one way. Of a long one only the first two and the last two trips are hashed, each
with its place, and the loop around it is sampled again. `one_key_one_value`: that is enough, to any depth, where all loads of a buffer move
by one step from trip to trip and nothing else reads the trip (`Code.Moved`). No load is counted.

Such a trip is the trip before it, moved. Two loops that agree at two trips differ by a step that leaves a finite value as it is, and such a
step moves no cell that is read (`Rigid`). The key of a stretch moves as its trips do, so the loop around it is no other case.
-/
namespace NormalForm.Core.SampledLoops
open Hash
open NormalForm.Terms (Meaning)

/-- A step for each buffer, in each of its coordinates. -/
abbrev Step (n : ℕ) := ℕ → Fin n → ℤ
variable {n : ℕ}

/-- If a multiple of a step leaves a value as it is, the step does. -/
def Rigid (n : ℕ) (V : Type) [AddAction (Step n) V] : Prop := ∀ (v : V) (d : Step n) (z : ℤ), z ≠ 0 → (z • d) +ᵥ v = v → d +ᵥ v = v

theorem still {V : Type} [AddAction (Step n) V] {v : V} {d : Step n} (h : d +ᵥ v = v) (z : ℤ) : (z • d) +ᵥ v = v :=
  AddSubgroup.zsmul_mem (AddAction.stabilizer (Step n) v) h z

/-- **Two trips are enough** for values that move by one step each. -/
theorem two_trips {V : Type} [AddAction (Step n) V] (r : Rigid n V) {v w : V} {s t : Step n} {a b : ℤ} (ne : a ≠ b)
    (ha : (a • s) +ᵥ v = (a • t) +ᵥ w) (hb : (b • s) +ᵥ v = (b • t) +ᵥ w) (c : ℤ) : (c • s) +ᵥ v = (c • t) +ᵥ w := by
  have back (z : ℤ) (h : (z • s) +ᵥ v = (z • t) +ᵥ w) : (z • (s - t)) +ᵥ v = w := by
    rw [show z • (s - t) = -(z • t) + z • s by module, add_vadd, h, neg_vadd_vadd]
  have fixed := r v (s - t) (a - b) (sub_ne_zero.2 ne) (by
    rw [show (a - b) • (s - t) = -(b • (s - t)) + a • (s - t) by module, add_vadd, back a ha, ← back b hb, neg_vadd_vadd])
  have : v = w := by rw [← back a ha, still fixed]
  subst this
  rw [show c • s = c • t + c • (s - t) by module, add_vadd, still fixed]

/-! ### Cells, and the hash of a term -/

/-- A cell of a buffer. A step moves it by what it has for the buffer. -/
structure At (n : ℕ) where
  buffer : ℕ
  place : Fin n → ℤ
theorem At.same {c d : At n} (h : c.buffer = d.buffer) (h' : c.place = d.place) : c = d := by cases c; cases d; simp_all
instance : AddAction (Step n) (At n) where
  vadd d c := ⟨c.buffer, d c.buffer + c.place⟩
  zero_vadd _ := At.same rfl (zero_add _)
  add_vadd _ _ _ := At.same rfl (add_assoc ..)
theorem rigid_cell : Rigid n (At n) := fun c d z hz h => by
  have h : z • d c.buffer + c.place = c.place := congrArg At.place h
  have : d c.buffer = 0 := (smul_eq_zero.1 (add_eq_right.1 h)).resolve_left hz
  exact At.same rfl (show d c.buffer + c.place = c.place by rw [this, zero_add])

variable {W V : Type}
def rename (f : W → V) : Expr W → Expr V := fill fun a => .leaf (f a)
def leaves : Expr W → List W
  | .lit _ => [] | .leaf a => [a] | .neg x | .call _ x => leaves x
  | .add x y | .sub x y | .mul x y | .max x y | .div x y => leaves x ++ leaves y
theorem rename_rename {U : Type} (f : W → V) (g : V → U) (t : Expr W) : rename g (rename f t) = rename (g ∘ f) t := by
  induction t <;> simp_all [rename, fill]
theorem rename_id : (t : Expr W) → rename id t = t := fun t => by unfold rename; induction t <;> simp_all [fill]
theorem rename_congr {f g : W → V} {t : Expr W} (h : ∀ a ∈ leaves t, f a = g a) : rename f t = rename g t := by
  induction t <;> simp_all [rename, fill, leaves, or_imp, forall_and]
instance [AddAction (Step n) W] : AddAction (Step n) (Expr W) where
  vadd d := rename (d +ᵥ ·)
  zero_vadd _ := (rename_congr fun a _ => zero_vadd (Step n) a).trans (rename_id _)
  add_vadd d e _ := ((rename_rename ..).trans (rename_congr fun a _ => (add_vadd d e a).symm)).symm
theorem moved_term [AddAction (Step n) W] (d : Step n) (t : Expr W) : d +ᵥ t = rename (d +ᵥ ·) t := rfl

/-- One hash, in every model and for all values of the leaves. -/
def same (V : Type) : Setoid (Expr V) where
  r s t := ∀ (X : Type) [AddCommGroup X] [Module ℚ X] (A : Model X) (f : V → X), A.eval f s = A.eval f t
  iseqv := ⟨fun _ _ _ _ _ _ => rfl, fun h X _ _ A f => (h X A f).symm, fun h k X _ _ A f => (h X A f).trans (k X A f)⟩
/-- **The hash of a term, up to a collision:** what all models together tell of it. A leaf is a cell, or the key of a loop. -/
def Hashed (V : Type) : Type := Quotient (same V)
def Hashed.mk (t : Expr V) : Hashed V := Quotient.mk (same V) t
theorem eval_rename {X : Type} [AddCommGroup X] [Module ℚ X] (A : Model X) (f : V → X) (g : W → V) (t : Expr W) :
    A.eval f (rename g t) = A.eval (f ∘ g) t := A.eval_fill f _ t
/-- The laws read no leaf, so equal hashes stay equal where leaves are renamed. -/
def Hashed.rename (g : W → V) : Hashed W → Hashed V :=
  Quotient.map (SampledLoops.rename g) fun s t h X _ _ A f => by rw [eval_rename, eval_rename]; exact h X A _
instance [AddAction (Step n) V] : AddAction (Step n) (Hashed V) where
  vadd d := Hashed.rename (d +ᵥ ·)
  zero_vadd := by rintro ⟨t⟩; exact congrArg Hashed.mk (zero_vadd (Step n) t)
  add_vadd d e := by rintro ⟨t⟩; exact congrArg Hashed.mk (add_vadd d e t)

/-- **What a term asks of its leaves is all that is needed.** A step moves some leaves of the term. Moved often enough, they are away from
all leaves of the term, and the hash is what it was. So they can be renamed to anything, as to where one step takes them. -/
theorem Rigid.hashed [AddAction (Step n) V] (r : Rigid n V) : Rigid n (Hashed V) := by
  classical
  rintro ⟨t⟩ d z hz h
  have h : (z • d) +ᵥ Hashed.mk t = Hashed.mk t := h
  have away : ∃ k : ℤ, ∀ v ∈ leaves t, d +ᵥ v ≠ v → (k • z • d) +ᵥ v ∉ leaves t := by
    have few : (⋃ v ∈ leaves t, ⋃ w ∈ leaves t, {k : ℤ | d +ᵥ v ≠ v ∧ (k • z • d) +ᵥ v = w}).Finite := by
      refine (leaves t).finite_toSet.biUnion fun v _ => (leaves t).finite_toSet.biUnion fun w _ => Set.Subsingleton.finite ?_
      rintro i ⟨ne, hi⟩ j ⟨-, hj⟩
      by_contra ij
      refine ne (r v d ((i - j) * z) (mul_ne_zero (sub_ne_zero.2 ij) hz) ?_)
      rw [show ((i - j) * z) • d = -(j • z • d) + i • z • d by module, add_vadd, hi, ← hj, neg_vadd_vadd]
    obtain ⟨k, hk⟩ := few.exists_notMem
    exact ⟨k, fun v hv ne mem => hk (by simp only [Set.mem_iUnion]; exact ⟨v, hv, _, mem, ne, rfl⟩)⟩
  obtain ⟨k, hk⟩ := away
  let g (v : V) := if v ∈ leaves t then v else (d - k • z • d) +ᵥ v
  have e := congrArg (Hashed.rename g) (still h k)
  have left : Hashed.rename g ((k • z • d) +ᵥ Hashed.mk t) = d +ᵥ Hashed.mk t := by
    refine congrArg Hashed.mk ((rename_rename ..).trans (rename_congr fun v hv => ?_))
    by_cases fix : d +ᵥ v = v
    · simp only [Function.comp, g, still (still fix z) k, hv, ite_true, fix]
    · simp only [Function.comp, g, hk v hv fix, ite_false]; rw [← add_vadd, sub_add_cancel]
  have right : Hashed.rename g (Hashed.mk t) = Hashed.mk t :=
    congrArg Hashed.mk ((rename_congr fun v hv => by simp [g, hv]).trans (rename_id t))
  exact left.symm.trans (e.trans right)

/-! ### Keys that tell values -/

/-- **A key that tells a value,** where both sides are as the method asks, and that moves as what it is taken of. -/
structure Told [AddAction (Step n) W] [AddAction (Step n) V] (key : W → V) (asked : W → Prop) (value : W → Meaning) : Prop where
  rigid : Rigid n V
  moves : ∀ (d : Step n) x, key (d +ᵥ x) = d +ᵥ key x
  tells : ∀ x y, asked x → asked y → key x = key y → value x = value y
variable [AddAction (Step n) W] [AddAction (Step n) V] {κ : W → V} {ok : W → Prop} {τ : W → Meaning}

/-- The key of a term is its hash, with the keys of its leaves for them. -/
def termKey (κ : W → V) (t : Expr W) : Hashed V := .mk (rename κ t)
theorem Told.term (h : Told (n := n) κ ok τ) :
    Told (n := n) (termKey κ) (fun t => ∀ a ∈ leaves t, ok a) (symbols.eval τ) where
  rigid := h.rigid.hashed
  moves d t := congrArg Hashed.mk (by
    rw [moved_term, rename_rename]; exact (rename_congr fun a _ => h.moves d a).trans (rename_rename κ (d +ᵥ ·) t).symm)
  tells s t hs ht e := by
    classical
    have e := Quotient.exact e Meaning symbols fun v => if h : ∃ a, ok a ∧ κ a = v then τ h.choose else 0
    have out {u : Expr W} (hu : ∀ a ∈ leaves u, ok a) : symbols.eval (fun v => if h : ∃ a, ok a ∧ κ a = v then τ h.choose else 0)
        (rename κ u) = symbols.eval τ u := by
      rw [eval_rename]
      have (a) (ha : ok a) : (if h : ∃ b, ok b ∧ κ b = κ a then τ h.choose else 0) = τ a := by
        have some_ : ∃ b, ok b ∧ κ b = κ a := ⟨a, ha, rfl⟩
        rw [dite_eq_left some_]; exact h.tells _ _ some_.choose_spec.1 ha some_.choose_spec.2
      clear e hs ht
      induction u <;> simp_all [Model.eval, leaves, or_imp, forall_and]
    rwa [out hs, out ht] at e

/-! ### A stretch of a loop -/

/-- A stretch that is sampled: how its trips are folded, how many there are, and what each computes. -/
structure Stretch (W : Type) where
  op : Reduction
  count : ℕ
  trip : ℕ → W
instance : AddAction (Step n) (Stretch W) where
  vadd d S := ⟨S.op, S.count, fun k => d +ᵥ S.trip k⟩
  zero_vadd S := congrArg (Stretch.mk S.op S.count) (funext fun _ => zero_vadd ..)
  add_vadd _ _ S := congrArg (Stretch.mk S.op S.count) (funext fun _ => add_vadd ..)
/-- What is kept of it, apart from the kept trips: nothing in it moves. -/
structure Kept (V : Type) where
  op : Reduction
  count : ℕ
  trips : Multiset (Fin 4 → V)
instance : AddAction (Step n) (Kept V) where
  vadd d K := ⟨K.op, K.count, K.trips.map fun f k => d +ᵥ f k⟩
  zero_vadd K := congrArg (Kept.mk K.op K.count) (by simp)
  add_vadd d e K := congrArg (Kept.mk K.op K.count) (by
    change _ = Multiset.map _ (Multiset.map _ _); simp [add_vadd])

/-- The trips that are kept: the first two and the last two. -/
def places (count : ℕ) : Fin 4 → ℕ := ![0, 1, count - 2, count - 1]
/-- **The key of a stretch:** the operation, the count, and the kept trips in their places from the first trip, and again in their places from
the last. Which of the two is which is not in the key. -/
def Stretch.key (κ : W → V) (S : Stretch W) : Kept V :=
  ⟨S.op, S.count, {fun k => κ (S.trip (places S.count k)), fun k => κ (S.trip (S.count - 1 - places S.count k))}⟩
/-- **Each trip is the first one, moved:** so many times by one step. -/
def Stretch.OneStep (n : ℕ) [AddAction (Step n) W] (S : Stretch W) : Prop := ∃ s : Step n, ∀ k < S.count, S.trip k = ((k : ℤ) • s) +ᵥ S.trip 0

instance : Std.Commutative Meaning.max := ⟨Meaning.max_comm⟩
instance : Std.Associative Meaning.max := ⟨Meaning.max_assoc⟩
/-- All trips folded. A maximum starts from its least number. -/
def total : Reduction → Multiset Meaning → Meaning
  | .add, l => l.sum
  | .maximum, l => l.fold Meaning.max (.mk (.lit maximumStart))
/-- What the stretch computes, from every trip. -/
def Stretch.value (τ : W → Meaning) (S : Stretch W) : Meaning := total S.op ((Multiset.range S.count).map fun k => τ (S.trip k))

theorem reflected (m : ℕ) : (Multiset.range m).map (fun a => m - 1 - a) = Multiset.range m := by
  have := Finset.image_val_of_injOn (s := Finset.range m) (f := fun a => m - 1 - a) (fun a ha b hb e => by simp at *; omega)
  change (Finset.range m).val.map _ = (Finset.range m).val
  rw [← this]; congr 1; ext a; simp only [Finset.mem_image, Finset.mem_range]
  exact ⟨fun ⟨b, hb, e⟩ => by omega, fun ha => ⟨m - 1 - a, by omega, by omega⟩⟩

theorem Rigid.kept (r : Rigid n V) : Rigid n (Kept V) := by
  classical
  rintro ⟨op, m, l⟩ d z hz h
  have h : l.map (fun f k => (z • d) +ᵥ f k) = l := congrArg Kept.trips h
  refine congrArg (Kept.mk op m) ((Multiset.map_congr rfl fun f hf => ?_).trans l.map_id')
  have stays (i : ℕ) : (fun k => ((i : ℤ) • z • d) +ᵥ f k) ∈ l := by
    induction i with
    | zero => simpa using hf
    | succ i ih =>
      rw [← h]; refine Multiset.mem_map.2 ⟨_, ih, funext fun k => ?_⟩
      rw [← add_vadd]; congr 1; push_cast; module
  obtain ⟨i, j, ne, e⟩ := Finite.exists_ne_map_eq_of_infinite fun i : ℕ => (⟨_, Multiset.mem_toFinset.2 (stays i)⟩ : l.toFinset)
  refine funext fun k => r _ d ((i - j) * z) (mul_ne_zero (by omega) hz) ?_
  have e : ((i : ℤ) • z • d) +ᵥ f k = ((j : ℤ) • z • d) +ᵥ f k := congrFun (congrArg Subtype.val e) k
  rw [show (((i : ℤ) - j) * z) • d = -((j : ℤ) • z • d) + (i : ℤ) • z • d by module, add_vadd, e, neg_vadd_vadd]

/-- **A sampled stretch.** Its key tells what all its trips give, where each trip has a key that tells it and is the first one, moved. -/
theorem Told.stretch (h : Told (n := n) κ ok τ) :
    Told (n := n) (Stretch.key κ) (fun S => S.OneStep n ∧ ∀ k < S.count, ok (S.trip k)) (Stretch.value τ) where
  rigid := h.rigid.kept
  moves d S := congrArg (Kept.mk S.op S.count)
    (congrArg₂ (fun f g => f ::ₘ {g}) (funext fun _ => h.moves d _) (funext fun _ => h.moves d _))
  tells S T hS hT e := by
    obtain ⟨op, m, v⟩ := S
    obtain ⟨op', m', w⟩ := T
    obtain ⟨⟨s, hs⟩, askS⟩ := hS
    obtain ⟨⟨t, ht⟩, askT⟩ := hT
    obtain rfl : op = op' := congrArg Kept.op e
    obtain rfl : m = m' := congrArg Kept.count e
    have e := congrArg Kept.trips e
    dsimp only [Stretch.key] at *
    -- one stretch as it is, or turned: `u` are the trips of the other one in that order
    have ends {u : ℕ → W} {q : Step n} (hu : ∀ k < m, u k = ((k : ℤ) • q) +ᵥ u 0) (askU : ∀ k < m, ok (u k))
        (c : ∀ k, κ (v (places m k)) = κ (u (places m k))) : ∀ k < m, τ (v k) = τ (u k) := fun k hk => by
      refine h.tells _ _ (askS k hk) (askU k hk) ?_
      rcases Nat.eq_zero_or_pos k with rfl | pos; · exact c 0
      have one : 1 < m := by omega
      have at0 := c 0; have at1 := c 1
      simp only [places, Matrix.cons_val_zero, Matrix.cons_val_one] at at0 at1
      rw [hs 1 one, hu 1 one, h.moves, h.moves] at at1
      rw [hs k hk, hu k hk, h.moves, h.moves]
      exact two_trips h.rigid zero_ne_one (by simpa using at0) (by simpa using at1) k
    have either := Multiset.mem_cons_self (fun k => κ (v (places m k))) {fun k => κ (v (m - 1 - places m k))}
    rw [← Multiset.insert_eq_cons, e] at either
    simp only [Multiset.insert_eq_cons, Multiset.mem_cons, Multiset.mem_singleton] at either
    refine congrArg (total op) ?_
    rcases either.imp congrFun congrFun with c | c
    · exact Multiset.map_congr rfl fun k hk => ends ht askT c k (Multiset.mem_range.1 hk)
    · conv_rhs => rw [← reflected, Multiset.map_map]
      refine Multiset.map_congr rfl fun k hk => ends (u := fun k => w (m - 1 - k)) (q := -t) (fun k hk => ?_) (fun k hk => askT _ (by omega)) c k
        (Multiset.mem_range.1 hk)
      rw [ht (m - 1 - k) (by omega), ht (m - 1 - 0) (by omega), ← add_vadd]
      congr 1
      rw [show ((m - 1 - k : ℕ) : ℤ) = m - 1 - k by omega, show ((m - 1 - 0 : ℕ) : ℤ) = m - 1 by omega]; module

/-! ### Loops in loops, to any depth -/

/-- What a term has at its leaves: with no sampled loop inside, cells. With one more, stretches of such terms too. -/
structure Level (n : ℕ) where
  (Leaf Key : Type)
  [leaf : AddAction (Step n) Leaf]
  [keys : AddAction (Step n) Key]
  cell : At n → Leaf
  key : Leaf → Key
  asked : Leaf → Prop
  value : Leaf → Meaning
  told : Told (n := n) key asked value
  cell_moves (d : Step n) c : cell (d +ᵥ c) = d +ᵥ cell c
  cell_asked c : asked (cell c)
  cell_value c : value (cell c) = symbols.load ⟨c.buffer, .ofFn c.place⟩
attribute [instance] Level.leaf Level.keys

instance {X Y : Type} [AddAction (Step n) X] [AddAction (Step n) Y] : AddAction (Step n) (X ⊕ Y) where
  vadd d := Sum.map (d +ᵥ ·) (d +ᵥ ·)
  zero_vadd := by rintro (x | x) <;> exact congrArg _ (zero_vadd ..)
  add_vadd d e := by rintro (x | x) <;> exact congrArg _ (add_vadd ..)
theorem Told.either {W' V' : Type} [AddAction (Step n) W'] [AddAction (Step n) V'] {κ' : W' → V'} {ok' : W' → Prop} {τ' : W' → Meaning}
    (h : Told (n := n) κ ok τ) (h' : Told (n := n) κ' ok' τ') :
    Told (n := n) (Sum.map κ κ') (Sum.elim ok ok') (Sum.elim τ τ') where
  rigid := by rintro (v | v) d z hz e; exacts [congrArg _ (h.rigid v d z hz (Sum.inl_injective e)), congrArg _ (h'.rigid v d z hz (Sum.inr_injective e))]
  moves d := by rintro (x | x); exacts [congrArg _ (h.moves d x), congrArg _ (h'.moves d x)]
  tells := by
    rintro (x | x) (y | y) hx hy e
    exacts [h.tells _ _ hx hy (Sum.inl_injective e), (Sum.inl_ne_inr e).elim, (Sum.inr_ne_inl e).elim, h'.tells _ _ hx hy (Sum.inr_injective e)]

def cells (n : ℕ) : Level n where
  Leaf := At n
  Key := At n
  cell := id
  key := id
  asked _ := True
  value c := symbols.load ⟨c.buffer, .ofFn c.place⟩
  told := ⟨rigid_cell, fun _ _ => rfl, fun _ _ _ _ e => congrArg (fun c : At n => symbols.load ⟨c.buffer, .ofFn c.place⟩) e⟩
  cell_moves _ _ := rfl
  cell_asked _ := trivial
  cell_value _ := rfl
def Level.inside (L : Level n) : Level n where
  Leaf := L.Leaf ⊕ Stretch (Expr L.Leaf)
  Key := L.Key ⊕ Kept (Hashed L.Key)
  cell c := .inl (L.cell c)
  key := _
  asked := _
  value := _
  told := L.told.either L.told.term.stretch
  cell_moves d c := congrArg Sum.inl (L.cell_moves d c)
  cell_asked := L.cell_asked
  cell_value := L.cell_value
/-- With loops sampled inside each other so many times. -/
def level (n : ℕ) : ℕ → Level n | 0 => cells n | d + 1 => (level n d).inside

/-! ### A body as it is written -/

/-- The trips of the loops around, the innermost first. -/
abbrev Trips := List ℤ
/-- A body with loops. `d` says how many loops that keep a few trips are inside each other. An index, a number, a test and a range are any
functions of the trips around. A loop is written once for each of its stretches, and their folds are joined by the operation. -/
inductive Code (n : ℕ) : ℕ → Type
  | lit {d} (q : ℚ) : Code n d
  | number {d} (x : Trips → ℚ) : Code n d
  | load {d} (buffer : ℕ) (place : Trips → Fin n → ℤ) : Code n d
  | add {d} (x y : Code n d) : Code n d
  | mul {d} (x y : Code n d) : Code n d
  | max {d} (x y : Code n d) : Code n d
  | div {d} (x y : Code n d) : Code n d
  | call {d} (f : Function) (x : Code n d) : Code n d
  | choose {d} (test : Trips → Bool) (yes no : Code n d) : Code n d
  | whole {d} (op : Reduction) (start : Trips → ℤ) (count : Trips → ℕ) (body : Code n d) : Code n d
  | sampled {d} (op : Reduction) (start : Trips → ℤ) (count : Trips → ℕ) (body : Code n d) : Code n (d + 1)
namespace Code
variable {d : ℕ}

/-- **What it computes,** each loop over all its trips. -/
def value : {d : ℕ} → Code n d → Trips → Meaning
  | _, .lit q, _ => symbols.eval symbols.load (.lit q)
  | _, .number x, e => symbols.eval symbols.load (.lit (x e))
  | _, .load b p, e => symbols.load ⟨b, .ofFn (p e)⟩
  | _, .add x y, e => x.value e + y.value e
  | _, .mul x y, e => symbols.times (x.value e) (y.value e)
  | _, .max x y, e => symbols.join (x.value e) (y.value e)
  | _, .div x y, e => symbols.over (x.value e) (y.value e)
  | _, .call f x, e => symbols.call f (x.value e)
  | _, .choose t x y, e => if t e then x.value e else y.value e
  | _, .whole op start count x, e | _, .sampled op start count x, e =>
    total op ((Multiset.range (count e)).map fun k : ℕ => x.value ((start e + k) :: e))

/-- **Moved.** From the trips `e` to the trips `f` of the loops around, every load of a buffer moves by the one step that `s` has for the buffer.
**A load that stands still counts:** its step is nought, so beside one that moves it is not let in. Nothing else reads the change: no number, no test and no count of trips. An arm that is not taken is not asked. A loop inside is asked
at each trip, by its place from the start, so its range may slide if its loads still move by the step. -/
def Moved (s : Step n) : {d : ℕ} → Code n d → Trips → Trips → Prop
  | _, .lit _, _, _ => True
  | _, .number x, e, f => x f = x e
  | _, .load b p, e, f => p f = s b + p e
  | _, .add x y, e, f | _, .mul x y, e, f | _, .max x y, e, f | _, .div x y, e, f => x.Moved s e f ∧ y.Moved s e f
  | _, .call _ x, e, f => x.Moved s e f
  | _, .choose t x y, e, f => t f = t e ∧ if t e then x.Moved s e f else y.Moved s e f
  | _, .whole _ start count x, e, f | _, .sampled _ start count x, e, f =>
    count f = count e ∧ ∀ k : ℕ, k < count e → x.Moved s ((start e + k) :: e) ((start f + k) :: f)
/-- **What the method asks:** each sampled loop has one step for each buffer, from each of its trips to the next. A loop that runs whole is asked
nothing for itself. -/
def Asked : {d : ℕ} → Code n d → Trips → Prop
  | _, .lit _, _ | _, .number _, _ | _, .load .., _ => True
  | _, .add x y, e | _, .mul x y, e | _, .max x y, e | _, .div x y, e => x.Asked e ∧ y.Asked e
  | _, .call _ x, e => x.Asked e
  | _, .choose t x y, e => if t e then x.Asked e else y.Asked e
  | _, .whole _ start count x, e => ∀ k : ℕ, k < count e → x.Asked ((start e + k) :: e)
  | _, .sampled _ start count x, e => (∃ s : Step n, ∀ k : ℕ, k + 1 < count e → x.Moved s ((start e + k) :: e) ((start e + (k + 1 : ℕ)) :: e)) ∧
      ∀ k : ℕ, k < count e → x.Asked ((start e + k) :: e)

/-- A loop that runs whole, written out. -/
def written {W : Type} : Reduction → List (Expr W) → Expr W
  | .add, l => l.foldr .add (.lit 0)
  | .maximum, l => l.foldr .max (.lit maximumStart)
/-- The body at a trip: a term, whose leaves are the cells that are loaded and the loops that are sampled. -/
def at_ : {d : ℕ} → Code n d → Trips → Expr (level n d).Leaf
  | _, .lit q, _ => .lit q
  | _, .number x, e => .lit (x e)
  | d, .load b p, e => .leaf ((level n d).cell ⟨b, p e⟩)
  | _, .add x y, e => .add (x.at_ e) (y.at_ e)
  | _, .mul x y, e => .mul (x.at_ e) (y.at_ e)
  | _, .max x y, e => .max (x.at_ e) (y.at_ e)
  | _, .div x y, e => .div (x.at_ e) (y.at_ e)
  | _, .call f x, e => .call f (x.at_ e)
  | _, .choose t x y, e => if t e then x.at_ e else y.at_ e
  | _, .whole op start count x, e => written op ((List.range (count e)).map fun k : ℕ => x.at_ ((start e + k) :: e))
  | _, .sampled op start count x, e => .leaf (.inr ⟨op, count e, fun k : ℕ => if k < count e then x.at_ ((start e + k) :: e) else .lit 0⟩)
/-- **The key:** the hash of the body, where a sampled loop is a leaf with the key of its stretch. -/
def key (c : Code n d) (e : Trips) : Hashed (level n d).Key := termKey (level n d).key (c.at_ e)

theorem at_moved (s : Step n) : ∀ {d} (c : Code n d) {e f : Trips}, c.Moved s e f → c.at_ f = s +ᵥ c.at_ e
  | _, .lit _, _, _, _ => rfl
  | _, .number _, _, _, h => congrArg Expr.lit h
  | d, .load b p, e, f, h => congrArg Expr.leaf (((congrArg (fun i => (level n d).cell ⟨b, i⟩) (show p f = s b + p e from h))).trans ((level n d).cell_moves s ⟨b, p e⟩))
  | _, .add x y, _, _, h => congrArg₂ Expr.add (x.at_moved s h.1) (y.at_moved s h.2)
  | _, .mul x y, _, _, h => congrArg₂ Expr.mul (x.at_moved s h.1) (y.at_moved s h.2)
  | _, .max x y, _, _, h => congrArg₂ Expr.max (x.at_moved s h.1) (y.at_moved s h.2)
  | _, .div x y, _, _, h => congrArg₂ Expr.div (x.at_moved s h.1) (y.at_moved s h.2)
  | _, .call g x, _, _, h => congrArg (Expr.call g) (x.at_moved s h)
  | _, .choose t x y, e, f, h => by
    obtain ⟨same, h⟩ := h
    simp only [at_, same]
    split <;> rename_i c <;> simp only [c, ite_true, Bool.false_eq_true, ite_false] at h
    exacts [x.at_moved s h, y.at_moved s h]
  | _, .whole op start count x, e, f, h => by
    have all (l : List ℕ) (hl : ∀ k ∈ l, k < count e) : written op (l.map fun k : ℕ => x.at_ ((start f + k) :: f)) =
        s +ᵥ written op (l.map fun k : ℕ => x.at_ ((start e + k) :: e)) := by
      cases op <;> induction l with
      | nil => rfl
      | cons k l ih =>
        have := x.at_moved s (h.2 k (hl k (by simp)))
        have ih := ih fun k hk => hl k (by simp [hk])
        simp only [List.map_cons, written, List.foldr_cons] at ih ⊢
        rw [this, ih]; rfl
    simp only [at_, h.1]; exact all _ fun k hk => List.mem_range.1 hk
  | _, .sampled op start count x, e, f, h => by
    simp only [at_, h.1]
    refine congrArg (fun g => Expr.leaf (Sum.inr (Stretch.mk op (count e) g))) (funext fun k => ?_)
    by_cases hk : k < count e
    · simp only [hk, ite_true]; exact x.at_moved s (h.2 k hk)
    · simp only [hk, ite_false]; rfl

/-- Moved from each trip to the next, each trip is the first one, moved. -/
theorem at_trips {s : Step n} (c : Code n d) {e : ℕ → Trips} {m : ℕ} (one : ∀ k, k + 1 < m → c.Moved s (e k) (e (k + 1))) :
    ∀ k < m, c.at_ (e k) = ((k : ℤ) • s) +ᵥ c.at_ (e 0) := fun k hk => by
  induction k with
  | zero => simp
  | succ k ih => rw [c.at_moved s (one k hk), ih (by omega), ← add_vadd]; congr 1; push_cast; module

theorem at_asked : ∀ {d} (c : Code n d) {e : Trips}, c.Asked e → ∀ a ∈ leaves (c.at_ e), (level n d).asked a
  | _, .lit _, _, _ | _, .number _, _, _ => by simp [at_, leaves]
  | d, .load .., _, _ => by simpa [at_, leaves] using (level n d).cell_asked _
  | _, .add x y, _, h | _, .mul x y, _, h | _, .max x y, _, h | _, .div x y, _, h => by
    simp only [at_, leaves, List.mem_append]; exact fun a ha => ha.elim (x.at_asked h.1 a) (y.at_asked h.2 a)
  | _, .call _ x, _, h => x.at_asked h
  | _, .choose t x y, e, h => by
    simp only [at_, Asked] at *
    split <;> rename_i c <;> simp only [c, ite_true, Bool.false_eq_true, ite_false] at h
    exacts [x.at_asked h, y.at_asked h]
  | _, .whole op start count x, e, h => by
    have all (l : List ℕ) (hl : ∀ k ∈ l, k < count e) : ∀ a ∈ leaves (written op (l.map fun k : ℕ => x.at_ ((start e + k) :: e))), (level n _).asked a := by
      cases op <;> induction l with
      | nil => simp [written, leaves]
      | cons k l ih =>
        have := x.at_asked (h k (hl k (by simp)))
        have ih := ih fun k hk => hl k (by simp [hk])
        simp only [List.map_cons, written, List.foldr_cons, leaves, List.mem_append] at ih ⊢
        exact fun a ha => ha.elim (this a) (ih a)
    exact all _ fun k hk => List.mem_range.1 hk
  | _, .sampled op start count x, e, h => by
    obtain ⟨⟨s, one⟩, h⟩ := h
    simp only [at_, leaves]
    rintro _ (_ | ⟨_, ⟨⟩⟩)
    refine ⟨⟨s, fun k hk => ?_⟩, fun k hk => ?_⟩ <;> dsimp only at hk ⊢
    · simp only [hk, ite_true, show 0 < count e by omega]; exact x.at_trips (e := fun k => (start e + k) :: e) one k hk
    · simp only [hk, ite_true]; exact x.at_asked (h k hk)

theorem at_value : ∀ {d} (c : Code n d) (e : Trips), symbols.eval (level n d).value (c.at_ e) = c.value e
  | _, .lit _, _ | _, .number _, _ => rfl
  | d, .load .., _ => (level n d).cell_value _
  | _, .add x y, e => congrArg₂ _ (x.at_value e) (y.at_value e)
  | _, .mul x y, e => congrArg₂ _ (x.at_value e) (y.at_value e)
  | _, .max x y, e => congrArg₂ _ (x.at_value e) (y.at_value e)
  | _, .div x y, e => congrArg₂ _ (x.at_value e) (y.at_value e)
  | _, .call f x, e => congrArg _ (x.at_value e)
  | _, .choose t x y, e => by simp only [at_, value]; split; exacts [x.at_value e, y.at_value e]
  | _, .whole op start count x, e => by
    have all (l : List ℕ) : symbols.eval (level n _).value (written op (l.map fun k : ℕ => x.at_ ((start e + k) :: e))) =
        total op (Multiset.map (fun k : ℕ => x.value ((start e + k) :: e)) l) := by
      cases op <;> induction l with
      | nil => first | exact zero_smul ℚ _ | exact mul_one (Meaning.mk _)
      | cons k l ih =>
        simp only [List.map_cons, written, List.foldr_cons, Model.eval, x.at_value] at ih ⊢
        rw [ih, ← Multiset.cons_coe, Multiset.map_cons]
        first | exact (Multiset.sum_cons ..).symm | exact (Multiset.fold_cons_left ..).symm
    exact all _
  | _, .sampled op start count x, e => congrArg (total op) (Multiset.map_congr rfl fun k hk => by
      have hk : k < count e := Multiset.mem_range.1 hk
      simp only [hk, ite_true]; exact x.at_value _)

/-- **One key, one value.** Two bodies, with loops sampled inside each other to any depth, that are both as the method asks. If their keys are
one, they compute one value up to the laws, over all trips. -/
theorem one_key_one_value (x y : Code n d) {e f : Trips} (hx : x.Asked e) (hy : y.Asked f) (same : x.key e = y.key f) : x.value e = y.value f := by
  rw [← x.at_value, ← y.at_value]
  exact (level n d).told.term.tells _ _ (x.at_asked hx) (y.at_asked hy) same

/-- **A loop around a store,** or any loop whose trips are hashed each by itself: where the keys are one at its first two trips, they are one at
all. For a store in several loops this is taken for one loop after the other, so two cells along each loop are enough. -/
theorem keys_along (x y : Code n d) {s t : Step n} {e f : ℕ → Trips} {m : ℕ} (hx : ∀ k, k + 1 < m → x.Moved s (e k) (e (k + 1)))
    (hy : ∀ k, k + 1 < m → y.Moved t (f k) (f (k + 1))) (same : ∀ k < 2, k < m → x.key (e k) = y.key (f k)) : ∀ k < m, x.key (e k) = y.key (f k) := by
  have told := (level n d).told.term
  have moved (k) (hk : k < m) : x.key (e k) = ((k : ℤ) • s) +ᵥ x.key (e 0) ∧ y.key (f k) = ((k : ℤ) • t) +ᵥ y.key (f 0) :=
    ⟨(congrArg _ (x.at_trips hx k hk)).trans (told.moves ..), (congrArg _ (y.at_trips hy k hk)).trans (told.moves ..)⟩
  intro k hk
  rcases Nat.lt_or_ge k 2 with small | big; · exact same k small hk
  have at1 := same 1 (by omega) (by omega)
  rw [(moved 1 (by omega)).1, (moved 1 (by omega)).2] at at1
  rw [(moved k hk).1, (moved k hk).2]
  exact two_trips told.rigid zero_ne_one (by simpa using same 0 (by omega) (by omega)) at1 k

/-- **A store in two loops,** as a matrix product: `O[i, j]` with loops inside. The keys at `i` and `j` below 2 tell every cell. -/
theorem stored (x y : Code n d) {m m' : ℕ} {s s' t t' : Step n}
    (hx : ∀ i j : ℕ, (i + 1 < m → x.Moved s [↑j, ↑i] [↑j, ↑(i + 1)]) ∧ (j + 1 < m' → x.Moved s' [↑j, ↑i] [↑(j + 1), ↑i]) ∧ x.Asked [↑j, ↑i])
    (hy : ∀ i j : ℕ, (i + 1 < m → y.Moved t [↑j, ↑i] [↑j, ↑(i + 1)]) ∧ (j + 1 < m' → y.Moved t' [↑j, ↑i] [↑(j + 1), ↑i]) ∧ y.Asked [↑j, ↑i])
    (same : ∀ i < 2, ∀ j < 2, i < m → j < m' → x.key [(j : ℤ), (i : ℤ)] = y.key [(j : ℤ), (i : ℤ)]) :
    ∀ i < m, ∀ j < m', x.value [(j : ℤ), (i : ℤ)] = y.value [(j : ℤ), (i : ℤ)] := fun i hi j hj => by
  refine one_key_one_value x y (hx i j).2.2 (hy i j).2.2 ?_
  refine keys_along x y (e := fun j => [(j : ℤ), (i : ℤ)]) (f := fun j => [(j : ℤ), (i : ℤ)]) (fun j => (hx i j).2.1) (fun j => (hy i j).2.1) (fun j two hj => ?_) j hj
  exact keys_along x y (e := fun i => [(j : ℤ), (i : ℤ)]) (f := fun i => [(j : ℤ), (i : ℤ)]) (fun i => (hx i j).1) (fun i => (hy i j).1)
    (fun i two' hi => same i two' j two hi hj) i hi

end Code
end NormalForm.Core.SampledLoops
