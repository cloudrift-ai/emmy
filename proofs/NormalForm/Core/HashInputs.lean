import NormalForm.Core.HashLimits
import NormalForm.Core.HashNests
import NormalForm.Core.HashTests

/-!
# One run is one input

A run picks a number for each named size and for each whole number that is loaded. Under them the kernel is one with plain sizes and
plain indices, and all that is known of those holds.
-/

namespace NormalForm.Core.Hash

variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V)

/-- **Kernels that are one at every input have one fingerprint in every run,** on all cells and on a few. `K i` is the kernel at the
input `i`: with its sizes, and with its loaded whole numbers, put in as numbers. Nothing is asked of the picked input. -/
theorem one_input {I W : Type} [AddCommMonoid W] {K L : I → Kernel} (same : ∀ i, NormalForm.table (K i) = NormalForm.table (L i))
    (few : ℕ) (mark : List (List ℤ) → V → V) (place : Cell → V → W) (ways : List Way)
    (chosen : List (Cell × Tree) → Cell → Bool) (runs : List I) :
    runs.map (fun i => A.fingerprint place (K i)) = runs.map (fun i => A.fingerprint place (L i)) ∧
      runs.map (fun i => shrunk A few mark place ways chosen (NormalForm.table (K i))) =
        runs.map fun i => shrunk A few mark place ways chosen (NormalForm.table (L i)) :=
  ⟨List.map_congr_left fun i _ => A.same_fingerprint place (same i), List.map_congr_left fun i _ => by rw [same i]⟩

/-! ### Whole numbers -/

/-- A term over whole numbers that are loaded, with sums, products and maxima. -/
def Whole (loaded : Cell → Prop) : Term → Prop
  | .lit _ => True
  | .leaf c => loaded c
  | .add x y | .sub x y | .mul x y | .max x y => Whole loaded x ∧ Whole loaded y
  | .neg x => Whole loaded x
  | .div _ _ | .call _ _ => False

/-- **A whole number may be computed or hashed:** where a loaded one hashes as the literal of its number, so does all that is made of
them. The number is the one that the tests on it see. -/
theorem whole_hash {s : Cell → ℤ} {loaded : Cell → Prop} (h : ∀ c, loaded c → A.load c = (s c : ℚ) • A.one) :
    ∀ t : Term, Whole loaded t → A.hash t = (exact s).hash t • A.one
  | .lit _, _ => by simp [Model.hash, Model.eval, exact]
  | .leaf c, w => h c w
  | .add x y, w => by
    have := whole_hash h x w.1; have := whole_hash h y w.2; simp_all [Model.hash, Model.eval, add_smul]
  | .sub x y, w => by
    have := whole_hash h x w.1; have := whole_hash h y w.2; simp_all [Model.hash, Model.eval, sub_smul]
  | .neg x, w => by have := whole_hash h x w; simp_all [Model.hash, Model.eval]
  | .mul x y, w => by
    have := whole_hash h x w.1; have := whole_hash h y w.2
    simp_all [Model.hash, Model.eval, A.times_scale, A.times_one, smul_smul, exact]
  | .max x y, w => by
    have := whole_hash h x w.1; have := whole_hash h y w.2; simp_all [Model.hash, Model.eval, A.join_lit, exact]

/-- A load at a computed place, or a whole number that goes into a term. The names in an index are loops, sizes and loaded values. -/
abbrev Read := (Buffer × List Index) ⊕ Index
/-- What it is at an input: a cell, or a literal. -/
def Read.at (input : List (Name × ℤ)) : Read → Option Term
  | .inl (b, place) => (place.mapM (Index.eval input)).map fun p => .leaf ⟨b, p⟩
  | .inr i => (i.eval input).map fun n => .lit n

/-- **When two indices are the same:** they are equal at every input that is allowed. How they are written says nothing. `ok` holds what is
known of the numbers: the range of a loop, a size from 1 on, a type. -/
def SameIndex (ok : List (Name × ℤ) → Prop) (i j : Index) : Prop := ∀ input, ok input → i.eval input = j.eval input
def SameRead (ok : List (Name × ℤ) → Prop) : Read → Read → Prop
  | .inl (b, l), .inl (c, m) => b = c ∧ List.Forall₂ (SameIndex ok) l m
  | .inr i, .inr j => SameIndex ok i j
  | _, _ => False

variable {ok : List (Name × ℤ) → Prop}

/-- **Reads with the same indices may stand for each other** anywhere in a term: at every input it is the same term. -/
theorem same_index {f : Read → Read} (h : ∀ r, SameRead ok r (f r)) (e : Expr Read) {input : List (Name × ℤ)} (allowed : ok input) :
    (map f e).subst (Read.at input) = e.subst (Read.at input) := by
  have places {l m : List Index} (h : List.Forall₂ (SameIndex ok) l m) :
      l.mapM (Index.eval input) = m.mapM (Index.eval input) := by
    induction h with
    | nil => rfl
    | cons a _ ih => rw [List.mapM_cons, List.mapM_cons, a input allowed, ih]
  have one (r : Read) : Read.at input (f r) = Read.at input r := by
    have h := h r
    rcases r with ⟨b, l⟩ | i <;> rcases e : f _ with ⟨c, m⟩ | j <;> simp only [e, SameRead] at h <;> simp only [Read.at]
    · rw [places h.2, h.1]
    · rw [h input allowed]
  induction e with
  | leaf r => exact one r
  | _ => simp_all [map, fill, Expr.subst]

/-- **What holds for digits,** two divisors at once included, and for a sum that wraps: it may wrap at any step. -/
theorem digits_same (i j : Index) {a b : ℕ} (ha : 0 < a) (hb : 0 < b) : SameIndex ok (.div i 1) i ∧ SameIndex ok (.mod i 1) (.sub i i) ∧
    SameIndex ok (.add (.mul a (.div i a)) (.mod i a)) i ∧ SameIndex ok (.div (.div i a) b) (.div i (a * b)) ∧
    SameIndex ok (.div (.mod i (a * b)) a) (.mod (.div i a) b) ∧ SameIndex ok (.mod (.add (.mod i a) j) a) (.mod (.add i j) a) := by
  have := ha.ne'; have := hb.ne'
  refine ⟨fun n _ => ?_, fun n _ => ?_, fun n _ => ?_, fun n _ => ?_, fun n _ => ?_, fun n _ => ?_⟩ <;>
    cases e : i.eval n <;> simp_all [Index.eval]
  · exact Int.mul_ediv_add_emod _ _
  · exact Int.ediv_ediv_of_nonneg (by omega)
  · rw [Int.emod_def, Int.emod_def, Int.ediv_ediv_of_nonneg (by omega), mul_assoc, Int.sub_mul_ediv_left _ _ (by omega)]
  · cases j.eval n <;> simp

/-! ### Names -/

/-- A kernel that reads numbers: `s b place` is a loaded whole number, and a named size is one with no place. -/
abbrev Family := (Buffer → List ℤ → ℤ) → Kernel
/-- Buffers and sizes renamed at once. -/
def Family.renamed (g : Equiv.Perm Buffer) (K : Family) : Family := fun s => renameKernel g (K (s ∘ g))

/-- **A run follows a renaming of buffers and sizes together,** where each number and each hash is made of a label and the place in it.
So `follows` in `names_free` holds with one set of names for both, and the key reads no name of either. -/
theorem input_renamed {S W : Type} [AddCommMonoid W] (K : Family) (g : Equiv.Perm Buffer) (label : Buffer → S)
    (number : S → List ℤ → ℤ) (load : S → List ℤ → V) (place : S → List ℤ → V → W) :
    let run (K : Family) (l : Buffer → S) :=
      ({ A with load := fun c => load (l c.buffer) c.place } : Model V).fingerprint (fun c => place (l c.buffer) c.place)
        (K fun b => number (l b))
    run (K.renamed g) (label ∘ g.symm) = run K label := by
  intro run
  simp only [run, Family.renamed, fingerprint_renamed _ _ _ g.injective, Function.comp_def, Equiv.symm_apply_apply]

/-! ### What a run can miss -/

/-- **The chance of a miss.** Of all ways to draw `k` numbers, those where two functions agree each time are the `k`-th power of the
numbers where they agree. So each draw multiplies the chance by the share of such numbers. -/
theorem miss {D R : Type} [Fintype D] [DecidableEq D] [DecidableEq R] (f g : D → R) (k : ℕ) :
    Fintype.card {d : Fin k → D // ∀ i, f (d i) = g (d i)} = Fintype.card {n : D // f n = g n} ^ k := by
  rw [Fintype.card_congr (Equiv.subtypePiEquivPi (p := fun _ n => f n = g n)), Fintype.card_fun, Fintype.card_fin]

/-- **One large size is as good as every larger one,** for the cells that two indices name. How large is read off their numbers:
above what `far` gives for both, and above the difference of what stands beside the size. -/
theorem one_size {names : List (Name × Line)} {i j : Index} {p q : Line} {m k N M : ℕ} (hi : far names i = some (p, m))
    (hj : far names j = some (q, k)) (hN : max (max m k) (cross p q + 1) ≤ N) (hM : N ≤ M) :
    let at_ (N : ℕ) := names.map fun e => (e.1, e.2.at (N : ℤ))
    i.eval (at_ N) = j.eval (at_ N) ↔ i.eval (at_ M) = j.eval (at_ M) :=
  (one_cell hi hj hN).2.trans (one_cell hi hj (hN.trans hM)).2.symm

/-- **Prime sizes keep products of sizes apart.** Take a different prime for each size. Two products of sizes, each with a multiple below
all of the primes, are one number only where they are one product. -/
theorem prime_sizes {σ : Type} [Fintype σ] {p : σ → ℕ} (prime : ∀ i, (p i).Prime) (inj : p.Injective) {c d : ℕ}
    (hc : 0 < c ∧ ∀ i, c < p i) (hd : 0 < d ∧ ∀ i, d < p i) (e f : σ → ℕ) :
    c * ∏ i, p i ^ e i = d * ∏ i, p i ^ f i ↔ c = d ∧ e = f := by
  classical
  have some_ (e : σ → ℕ) : ∏ i, p i ^ e i ≠ 0 := Finset.prod_ne_zero_iff.2 fun i _ => pow_ne_zero _ (prime i).ne_zero
  have times {c : ℕ} (hc : 0 < c ∧ ∀ i, c < p i) (e : σ → ℕ) (j : σ) : (c * ∏ i, p i ^ e i).factorization (p j) = e j := by
    rw [Nat.factorization_mul hc.1.ne' (some_ e), Nat.factorization_prod fun i _ => pow_ne_zero _ (prime i).ne_zero]
    simp [Nat.factorization_eq_zero_of_lt (hc.2 j), (prime _).factorization, Finsupp.single_apply, inj.eq_iff]
  refine ⟨fun h => ?_, fun ⟨a, b⟩ => a ▸ b ▸ rfl⟩
  have same : e = f := funext fun j => by rw [← times hc e j, h, times hd f j]
  subst same
  exact ⟨Nat.eq_of_mul_eq_mul_right (Nat.pos_of_ne_zero (some_ e)) h, rfl⟩

end NormalForm.Core.Hash
