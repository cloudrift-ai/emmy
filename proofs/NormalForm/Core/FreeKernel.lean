import NormalForm.Core.FreeTrips

/-!
# One key, one kernel

`free_key` is about one value inside a kernel. Here the key is that of a whole kernel, up to the names of its buffers, as a fingerprint is. A
buffer goes into it as a label. **If the labels of each kernel are all different, one key is one kernel** (`free_kernel`): the cells of the one are
the cells of the other with the buffers renamed. `Core/FreeTripsExamples` has a pair with one label for two buffers, and one key.

A named size is free in the key too. It is a name that no loop binds, as a coordinate is. So each statement here holds at every size.
-/
namespace NormalForm.Core.FreeTrips
open Hash
open _root_.Function (update comp_apply update_of_ne)
open NormalForm.Terms (Meaning)

/-- A cell of the same place in the buffer `g` says. -/
def renamed (g : ℕ → ℕ) (c : Cell) : Cell := ⟨g c.buffer, c.place⟩
private theorem eval_renamed (g : ℕ → ℕ) (t : Term) :
    symbols.hash (map (renamed g) t) = Model.hash { symbols with load := symbols.load ∘ renamed g } t := by
  refine (symbols.eval_fill symbols.load _ t).trans ?_
  unfold Model.hash; induction t <;> simp_all [Model.eval]
/-- A value with its buffers renamed. -/
def under (g : ℕ → ℕ) : Meaning → Meaning := Quotient.map (map (renamed g)) fun s t h =>
  (symbols_exact _ _).1 (by rw [eval_renamed, eval_renamed]; exact Model.one_hash _ h)
theorem under_under (g h : ℕ → ℕ) : ∀ m, under h (under g m) = under (h ∘ g) m := by
  rintro ⟨t⟩; exact congrArg Meaning.mk (map_map _ _ _ _ fun _ _ => rfl)
theorem under_id : ∀ m, under id m = m := by rintro ⟨t⟩; exact congrArg Meaning.mk (map_id t)

variable {I : Type} [Countable I] (F : Formulas I)
/-- A body with its buffers renamed. -/
def Body.named (g : ℕ → ℕ) : Body I → Body I
  | .lit q => .lit q
  | .number p => .number p
  | .load b p => .load (g b) p
  | .add x y => .add (x.named g) (y.named g)
  | .mul x y => .mul (x.named g) (y.named g)
  | .max x y => .max (x.named g) (y.named g)
  | .div x y => .div (x.named g) (y.named g)
  | .call f x => .call f (x.named g)
  | .choose t x y => .choose t (x.named g) (y.named g)
  | .fold op n a x => .fold op n a (x.named g)
  | .before p => .before p
  | .recurrence l x y p => .recurrence l (x.named g) (y.named g) p

omit [Countable I] in
theorem named_reads (g : ℕ → ℕ) (x : Body I) : (x.named g).reads F = x.reads F := by
  induction x <;> simp_all [Body.named, Body.reads]
omit [Countable I] in
theorem named_right (g ν : ℕ → ℕ) (x : Body I) : (x.named g).Right F ν ↔ x.Right F ν := by
  induction x <;> simp_all [Body.named, Body.Right, named_reads]
private theorem under_walk (g : ℕ → ℕ) {seed seed' : State} {step step' : State → State} (start : ∀ p, seed' p = under g (seed p))
    (one : ∀ s p, step' (under g ∘ s) p = under g (step s p)) (p : List ℤ) : walk seed' step' p = under g (walk seed step p) := by
  have all : ∀ n p, walkFor seed' step' n p = under g (walkFor seed step n p) := by
    intro n
    induction n with
    | zero => exact start
    | succ n ih =>
      intro p
      simp only [walkFor]
      split
      · exact start p
      · rw [← one]
        refine congrArg (step' · p) (funext fun q => ?_)
        simp only [comp_apply]; split
        exacts [ih q, rfl]
  exact all _ p
omit [Countable I] in
theorem named_run (g : ℕ → ℕ) (x : Body I) : ∀ s e, (x.named g).run F (under g ∘ s) e = under g (x.run F s e) := by
  have two (o : Meaning → Meaning → Meaning) (h : ∀ x y, under g (o x y) = o (under g x) (under g y)) {x y v w : Meaning}
      (a : v = under g x) (b : w = under g y) : o v w = under g (o x y) := by rw [h, a, b]
  have lit (q : ℚ) : under g (q • 1) = q • 1 := rfl
  have add : ∀ x y, under g (x + y) = under g x + under g y := by rintro ⟨x⟩ ⟨y⟩; rfl
  have all (op : Reduction) (l : Multiset Meaning) : under g (total op l) = total op (l.map (under g)) := by
    have max : ∀ x y, under g (Meaning.max x y) = Meaning.max (under g x) (under g y) := by rintro ⟨x⟩ ⟨y⟩; rfl
    cases op <;> exact Multiset.induction_on l rfl fun a l ih => by simp_all [total]
  induction x with intro s e
  | lit q => exact (lit q).symm
  | number p => exact (lit _).symm
  | load b p => rfl
  | add x y hx hy => exact two (· + ·) (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx s e) (hy s e)
  | mul x y hx hy => exact two symbols.times (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx s e) (hy s e)
  | max x y hx hy => exact two symbols.join (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx s e) (hy s e)
  | div x y hx hy => exact two symbols.over (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx s e) (hy s e)
  | call f x hx =>
    have hom : ∀ m, under g (symbols.call f m) = symbols.call f (under g m) := by rintro ⟨x⟩; rfl
    exact (congrArg (symbols.call f) (hx s e)).trans (hom _).symm
  | choose t x y hx hy => simp only [Body.named, Body.run]; split <;> simp_all
  | fold op n a x hx =>
    simp only [Body.named, Body.run, hx]
    cases op with
    | all op => simp only [Fold.value, all, Multiset.map_map, Function.comp_def]
    | running => exact (runningSum_map (AddMonoidHom.mk' (under g) add) _ _).symm
  | before p => rfl
  | recurrence l x y p hx hy => exact under_walk g (fun q => hx s _) (fun s q => hy s _) _
omit [Countable I] in
theorem named_value (g : ℕ → ℕ) (x : Body I) (e : Trips) : (x.named g).value F e = under g (x.value F e) := named_run F g x 0 e

/-- What one nest stores: the buffer, how many cells it has along each coordinate, and the value at a cell. The coordinates are the names `0`,
`1` and so on. A size is in `S`: a number, or a formula of names that no loop binds, as a named size is. -/
structure Stored (I S : Type) where
  buffer : ℕ
  sizes : List S
  value : Body I
variable {S : Type}
/-- **What a kernel computes:** each cell that is stored, with its value. `e` has the numbers of the named sizes, and `size` those of the formulas. -/
def cells (size : S → ℕ) (e : Trips) (K : List (Stored I S)) : Set (Cell × Meaning) :=
  {c | ∃ s ∈ K, ∃ p : List ℤ, List.Forall₂ (fun (i : ℤ) (n : S) => 0 ≤ i ∧ i < size n) p s.sizes ∧
    c = (⟨s.buffer, p⟩, s.value.value F fun a => p.getD a (e a))}
/-- **The key of a kernel.** Each buffer goes into it as its label, and each stored value as its key with every trip free. No order of the stores
is in it. -/
noncomputable def kernelKey (label ν : ℕ → ℕ) (K : List (Stored I S)) : Set (ℕ × List S × Meaning) :=
  {k | ∃ s ∈ K, k = (label s.buffer, s.sizes, (s.value.named label).key F ν)}
/-- The rule for free trips holds in each stored value, and a coordinate or a named size keeps its name for a number. -/
def Ruled (ν : ℕ → ℕ) (K : List (Stored I S)) : Prop := ∀ s ∈ K, s.value.Right F ν ∧ ∀ a ∈ s.value.reads F, ν a = a
/-- Cells and what they hold, with the buffers renamed. -/
def onto (g : ℕ → ℕ) (c : Cell × Meaning) : Cell × Meaning := (renamed g c.1, under g c.2)

variable {ν μ : ℕ → ℕ} {K L : List (Stored I S)}
/-- With any labels, one key says that the two kernels are one *once each buffer is called by its label*. That is all it says where two buffers
share a label. It says so *at every size.* A test on a size, a clamp and a quotient are in the key as they are written. So no list of sizes is
asked, and two spellings of one of them can have two keys. -/
theorem free_labelled {g h : ℕ → ℕ} (hK : Ruled F ν K) (hL : Ruled F μ L) (one : kernelKey F g ν K = kernelKey F h μ L)
    (size : S → ℕ) (e : Trips) : onto g '' cells F size e K = onto h '' cells F size e L := by
  have part {g h ν μ : ℕ → ℕ} {K L : List (Stored I S)} (hK : Ruled F ν K) (hL : Ruled F μ L)
      (one : kernelKey F g ν K ⊆ kernelKey F h μ L) :
      onto g '' cells F size e K ⊆ onto h '' cells F size e L := by
    rintro _ ⟨_, ⟨s, hs, p, hp, rfl⟩, rfl⟩
    obtain ⟨t, ht, e⟩ := one ⟨s, hs, rfl⟩
    simp only [Prod.mk.injEq] at e
    obtain ⟨b, z, k⟩ := e
    refine ⟨_, ⟨t, ht, p, z ▸ hp, rfl⟩, ?_⟩
    simp only [onto, renamed, b, Prod.mk.injEq, true_and, ← named_value]
    exact (free_key F ((named_right F ..).2 (hK s hs).1) ((named_right F ..).2 (hL t ht).1) k
      (fun a ha => by rw [(hK s hs).2 a (named_reads F g _ ▸ ha)]) fun a ha => by rw [(hL t ht).2 a (named_reads F h _ ▸ ha)]).symm
  exact (part hK hL one.subset).antisymm (part hL hK one.superset)

private theorem onto_onto (g h : ℕ → ℕ) (C : Set (Cell × Meaning)) : onto h '' (onto g '' C) = onto (h ∘ g) '' C := by
  rw [Set.image_image]; exact Set.image_congr fun c _ => Prod.ext rfl (under_under g h c.2)
private theorem onto_id (C : Set (Cell × Meaning)) : onto id '' C = C := by
  rw [show onto id = id from funext fun c => Prod.ext rfl (under_id c.2), Set.image_id]

/-- **A dead buffer:** any other may stand in its place, and the kernel computes what it did, at every size. `X` in `X[i] - X[i]` is one. -/
def Dead (K : List (Stored I S)) (b : ℕ) : Prop := ∀ size e c, onto (update id b c) '' cells F size e K = cells F size e K
/-- **How to find one.** Give the buffer another label. If the key stays the same it is dead, *as long as the labels of all buffers differ,* both
before and after. With one label for two buffers a live one can look dead. -/
theorem dead_told {g : ℕ → ℕ} {b n : ℕ} (hK : Ruled F ν K) (one : g.Injective) (two : (update g b n).Injective) (new : g b ≠ n)
    (same : kernelKey F g ν K = kernelKey F (update g b n) ν K) : Dead F K b := fun size e c => by
  have old : ∀ a, update g b n a ≠ g b := fun a h => by
    rcases eq_or_ne a b with rfl | ne
    · exact new (by simpa using h.symm)
    · exact ne (one (by simpa [ne] using h))
  -- takes each new label back to its buffer, and the label that `b` had to `c`
  let r := update (Function.invFun (update g b n)) (g b) c
  have back : r ∘ update g b n = id := funext fun a => by simp only [r, comp_apply, update_of_ne (old a)]; exact Function.leftInverse_invFun two a
  have there : r ∘ g = update id b c := funext fun a => by
    rcases eq_or_ne a b with rfl | ne
    · simp [r]
    · simpa [r, one.ne ne, ne] using congrFun back a
  have := congrArg (onto r '' ·) (free_labelled F hK hK same size e)
  simpa only [onto_onto, back, there, onto_id] using this
omit [Countable I] in
private theorem dead_all (size : S → ℕ) (e : Trips) (X : Finset ℕ) :
    (∀ b ∈ X, Dead F K b) → ∀ f : ℕ → ℕ, (∀ b ∉ X, f b = b) → onto f '' cells F size e K = cells F size e K := by
  induction X using Finset.induction_on with
  | empty => intro _ f h; rw [show f = id from funext fun b => h b (by simp)]; exact onto_id _
  | insert b X hb ih =>
    intro dead f h
    -- `f` and the same with `b` left alone differ at `b`, and that is told by a buffer `c` that both leave alone
    obtain ⟨c, hc⟩ := Infinite.exists_notMem_finset (insert b X)
    have ne : c ≠ b := fun e => hc (by simp [e])
    have less := ih (fun a ha => dead a (by simp [ha])) (update f b b) fun a ha => by
      rcases eq_or_ne a b with rfl | e
      · simp
      · simpa [e] using h a (by simp [e, ha])
    have at_ := dead b (by simp) size e c
    rw [← at_, onto_onto] at less ⊢
    rw [← less]
    congr 2; funext a
    rcases eq_or_ne a b with rfl | e <;> simp [*]

/-- **One key, one kernel, if the labels of all live buffers differ,** and which buffer is which. `X` are buffers of the second kernel that are dead,
and they may have any labels. `r` takes the label of each other buffer back to it. So the second kernel is the first with each buffer replaced by the
one that has its label. A stored kernel that has the key is compiled so. With the kernels changed over it is the way back, for the live buffers of
the first.

It asks nothing of how the labels were found. Where a search over the orders of tied buffers has several that give one key, each of them will do. -/
theorem free_match {g h r : ℕ → ℕ} {X : Finset ℕ} (hK : Ruled F ν K) (hL : Ruled F μ L) (one : kernelKey F g ν K = kernelKey F h μ L)
    (dead : ∀ b ∈ X, Dead F L b) (back : ∀ b ∉ X, r (h b) = b) (size : S → ℕ) (e : Trips) :
    onto (r ∘ g) '' cells F size e K = cells F size e L := by
  have := congrArg (onto r '' ·) (free_labelled F hK hL one size e)
  simp only [onto_onto] at this
  exact this.trans (dead_all F size e X dead _ back)

/-- **One key, one kernel, if all labels differ.** `g` and `h` are the labels of the two kernels, and each is one to one: no two buffers of a kernel
have one label, be they loaded or stored. Then the second kernel is the first with each buffer renamed to the one that has its label. There is no
condition on where the labels come from. Where two buffers tie, a search over their orders gives each a number of its own, and those are such
labels again. Stopped ahead of that, with one label for two buffers, a key only proposes (`free_labelled`).

A key here is exact, where a program has a hash of it. -/
theorem free_kernel {g h : Equiv.Perm ℕ} (hK : Ruled F ν K) (hL : Ruled F μ L) (one : kernelKey F g ν K = kernelKey F h μ L)
    (size : S → ℕ) (e : Trips) : onto (g.trans h.symm) '' cells F size e K = cells F size e L :=
  free_match F (X := ∅) (g := g) (h := h) (r := h.symm) hK hL one (by simp) (fun b _ => h.symm_apply_apply b) size e

end NormalForm.Core.FreeTrips
