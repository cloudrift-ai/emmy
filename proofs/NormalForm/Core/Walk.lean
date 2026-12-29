import Mathlib.Data.List.Permutation
import NormalForm.Core.HashLimits
import NormalForm.Core.HashTests
import NormalForm.Core.NestedFinds

/-!
# Two kernels compared by a walk

A fingerprint proposes and a walk decides. The walk goes through two kernels at once, from what they store, and matches the names of
their buffers on the way. Their loops are in their one form, so a range and an index are compared as they are written.
-/

namespace NormalForm.Core.Walk
open Hash (Model symbols seeded)
open NormalForm.Statement (term)
open Terms (Meaning)

/-! ### A kernel as a graph -/

deriving instance DecidableEq for Clamp
instance : ∀ n, DecidableEq (Ends n)
  | 0 => inferInstanceAs (DecidableEq Unit)
  | n + 1 => haveI := instDecidableEqEnds n; inferInstanceAs (DecidableEq (Ends n × Clamp n × Clamp n))

/-- What is compared as it is written: nothing, the index of a load, the range of a loop, the loops around a store, its index. -/
inductive Text
  | here
  | place (n : ℕ) (l : List (Clamp n))
  | count (n : ℕ) (c : Clamp n)
  | nest (n : ℕ) (e : Ends n)
  | own (n extra : ℕ)
  deriving DecidableEq
abbrev Point := Σ n, Trip n
/-- The trips that a text adds to a trip of the loops around it. -/
def Text.trips : Text → Point → List Point
  | .count n c, ⟨m, x⟩ => if h : m = n then (List.range (c.at (h ▸ x)).toNat).map fun a : ℕ => ⟨n + 1, (h ▸ x : Trip n).more a⟩ else []
  | .nest n e, _ => e.list.map (⟨n, ·⟩)
  | _, x => [x]
def Text.at : Text → Point → List ℤ
  | .place n l, ⟨m, x⟩ => if h : m = n then l.map (·.at (h ▸ x)) else []
  | .own _ extra, ⟨_, x⟩ => x.list.drop extra
  | _, _ => []

/-- `choose` has four operands: the two sides of its comparison, and its two arms. `Core/WalkChoices` says what it means. -/
inductive Op | sum | product | maximum | divide | call (f : Function) | store | kernel | choose (whole : Bool) (is : Hash.Compare)
  deriving DecidableEq
/-- Commutative and associative: the operands are one collection, with no order. -/
def Op.free : Op → Bool | .sum | .product | .maximum | .kernel => true | _ => false
/-- **How many of the first operands have no order,** of `n`: all of a collection, and the two sides of `==`, which is commutative and
not associative. -/
def Op.loose (op : Op) (n : ℕ) : ℕ := if op.free then n else match op with | .choose _ .equal => 2 | _ => 0
/-- The same operands, but for the order of the first `n`. -/
def Fits {α : Type} (n : ℕ) (l m : List α) : Prop := (l.take n).Perm (m.take n) ∧ l.drop n = m.drop n
namespace Fits
variable {α β : Type} {n : ℕ} {k l m : List α}
theorem perm (h : Fits n l m) : l.Perm m := by
  rw [← List.take_append_drop n l, ← List.take_append_drop n m, h.2]; exact h.1.append_right _
theorem refl (l : List α) : Fits n l l := ⟨.refl _, rfl⟩
theorem symm (h : Fits n l m) : Fits n m l := ⟨h.1.symm, h.2.symm⟩
theorem trans (h : Fits n k l) (h' : Fits n l m) : Fits n k m := ⟨h.1.trans h'.1, h.2.trans h'.2⟩
theorem map (f : α → β) (h : Fits n l m) : Fits n (l.map f) (m.map f) := by
  simpa only [Fits, ← List.map_take, ← List.map_drop, h.2, and_true] using h.1.map f
theorem all : Fits m.length l m ↔ l.Perm m := ⟨perm, fun p => by
  rwa [Fits, List.take_of_length_le p.length_eq.le, List.take_length, List.drop_eq_nil_of_le p.length_eq.le, List.drop_length,
    and_iff_left rfl]⟩
/-- The first `n` in another order, and the rest. -/
theorem first (h : l.Perm (m.take n)) : (l ++ m.drop n).take n = l ∧ (l ++ m.drop n).drop n = m.drop n := by
  have len := h.length_eq; rw [List.length_take] at len
  rcases Nat.le_total n m.length with le | le
  · have : l.length = n := by omega
    subst this; simp
  · rw [List.drop_eq_nil_of_le le, List.append_nil]
    exact ⟨List.take_of_length_le (by omega), List.drop_eq_nil_of_le (by omega)⟩
end Fits

/-- A node holds its operands as a list. `many q r s` is `q` times `s` at each trip of `r`: like operands of one node. -/
inductive Node
  | cell (buffer : Buffer) (place : Text)
  | apply (op : Op) (constant : ℚ) (operands : List Node)
  | many (multiple : ℚ) (range : Text) (operand : Node)
/-- One operand and no loop. -/
def Node.single : Node → Bool | .many _ r s => r = .here && s.single | _ => true

mutual
def ofBody : {n : ℕ} → Body n → Node
  | n, .cell b l => .cell b (.place n l)
  | _, .apply (.sum multiples c) g => .apply .sum c (ofGroups 0 multiples g)
  | _, .apply .product g => .apply .product 0 (ofGroups 1 [] g)
  | _, .apply .maximum g => .apply .maximum 0 (ofGroups 1 [] g)
  | _, .apply .divide g => .apply .divide 0 (ofGroups 1 [] g)
  | _, .apply (.call f) g => .apply (.call f) 0 (ofGroups 1 [] g)
def ofGroups (other : ℚ) : {n : ℕ} → List ℚ → Groups n → List Node
  | _, _, .none => []
  | _, q, .more l rest => ofLoops (q.headD other) l :: ofGroups other q.tail rest
def ofLoops (q : ℚ) : {n : ℕ} → Loops n → Node
  | _, .one b => .many q .here (ofBody b)
  | n, .loop c l => .many 1 (.count n c) (ofLoops q l)
end
def ofStored (N : Stored) : Node :=
  .many 1 (.nest N.loops N.nest) (.apply .store 0 [.cell N.buffer (.own N.loops N.extra), ofBody N.body])
/-- **The graph of a kernel:** its stores, in no order. -/
def graph (D : List Stored) : Node := .apply .kernel 0 (D.map ofStored)

/-! ### What a graph says -/

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (ask : Bool → Hash.Compare → V → V → Bool) (trips : Text → Point → List Point)

/-- The maximum of values. -/
def joinAll : List V → V | [] => 0 | a :: l => l.foldl A.join a
/-- An operation on the values of its operands. A choice is nothing here: `take` answers it. -/
def combine (op : Op) (c : ℚ) (l : List (List V)) : V := match op with
  | .sum | .kernel => l.flatten.sum + c • A.one
  | .product => l.flatten.foldl A.times A.one
  | .maximum => joinAll A l.flatten
  | .divide | .store => if l.map List.length = [1, 1] then A.over ((l.map List.sum).getD 0 0) ((l.map List.sum).getD 1 0) else 0
  | .call f => if l.map List.length = [1] then A.call f ((l.map List.sum).getD 0 0) else 0
  | .choose .. => 0
/-- An operation, or one of the two arms. -/
def take (op : Op) (c : ℚ) (l : List (List V)) : V := match op, l.map List.sum with
  | .choose w is, [x, y, a, b] => if ask w is x y then a else b
  | _, _ => combine A op c l
/-- The values of an operand at a trip, one for each trip of its own loops, with each test answered where it is met. With fewer
`trips` it is a shrunk fingerprint. -/
def gives : Node → Point → List V
  | .cell b p, x => [A.load ⟨b, p.at x⟩]
  | .apply op c l, x => [take A ask op c (l.map (gives · x))]
  | .many q r s, x => (trips r x).flatMap fun y => (gives s y).map (q • ·)
/-- The value of a node that has one. -/
def val (s : Node) (x : Point) : V := (gives A ask trips s x).sum
end

/-! ### Alike -/

/-- `x == y` and `y == x` have one answer. -/
def Fair {V : Type} (ask : Bool → Hash.Compare → V → V → Bool) : Prop := ∀ w u v, ask w .equal u v = ask w .equal v u

/-- By what multiple the left node is the right one, from the multiples of its operands, or none. A sum has one multiple. That of a
product is the product over its factors, since the laws take a number out of a factor. -/
def ratio (op : Op) (c d : ℚ) (k : List (ℚ × Node × Node)) : Option ℚ := match op with
  | .sum => let r := (k.head?.map (·.1)).getD (if c = d then 1 else c / d); if c = r * d ∧ ∀ t ∈ k, t.1 = r then some r else none
  | .product => if c = d ∧ ∀ t ∈ k, t.1 = 1 ∨ t.2.1.single then some (k.map (·.1)).prod else none
  | _ => if c = d ∧ ∀ t ∈ k, t.1 = 1 then some 1 else none

/-- **Alike:** with its buffers renamed by `g`, the left graph is `r` times the right one, but for the order of operands that have none. -/
inductive Alike (g : Buffer → Buffer) : ℚ → Node → Node → Prop
  | cell (b p) : Alike g 1 (.cell b p) (.cell (g b) p)
  | many {q p u r s t} : p ≠ 0 → Alike g u s t → Alike g (q * u / p) (.many q r s) (.many p r t)
  | apply {op c d r} (k : List (ℚ × Node × Node)) {l} : (∀ t ∈ k, Alike g t.1 t.2.1 t.2.2) → ratio op c d k = some r →
      Fits (op.loose l.length) (k.map (·.2.2)) l → Alike g r (.apply op c (k.map (·.2.1))) (.apply op d l)

/-! ### The walk -/

abbrev Names := List (Buffer × Buffer)
/-- Two buffers are matched, or were matched already. No buffer is in two matches. -/
def meet (m : Names) (b c : Buffer) : Option Names :=
  if (b, c) ∈ m then some m else if b ∉ m.map (·.1) ∧ c ∉ m.map (·.2) then some ((b, c) :: m) else none
def picks : List Node → List (Node × List Node)
  | [] => []
  | t :: l => (t, l) :: (picks l).map fun p => (p.1, t :: p.2)
/-- The operands to pair with the next one: any of the first `n`, and at least the first. -/
def choices (n : ℕ) (l : List Node) : List (Node × List Node) :=
  (picks (l.take (max n 1))).map fun p => (p.1, p.2 ++ l.drop (max n 1))

mutual
/-- **The walk:** all matchings of the names, each with its multiple. It searches over the pairs of operands that `near` lets through,
and over nothing else. The names follow from the pairs. -/
def walk (near : Node → Node → Bool) : Node → Node → Names → List (Names × ℚ)
  | .cell b p, .cell c q, m => if p = q then (meet m b c).toList.map (·, 1) else []
  | .apply op c l, .apply op' d l', m =>
      if op = op' then (walkAll near l (op.loose l'.length) l' m).filterMap fun p => (ratio op c d p.2).map (p.1, ·) else []
  | .many q r s, .many p r' t, m => if r = r' ∧ p ≠ 0 then (walk near s t m).map fun u => (u.1, q * u.2 / p) else []
  | _, _, _ => []
def walkAll (near : Node → Node → Bool) : List Node → ℕ → List Node → Names → List (Names × List (ℚ × Node × Node))
  | [], _, l', m => if l'.isEmpty then [(m, [])] else []
  | s :: l, n, l', m => ((choices n l').filter fun p => near s p.1).flatMap fun p => (walk near s p.1 m).flatMap fun u =>
      (walkAll near l (n - 1) p.2 u.1).map fun v => (v.1, (u.2, s, p.1) :: v.2)
end

/-! ### What the walk says is right -/

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (ask : Bool → Hash.Compare → V → V → Bool) (trips : Text → Point → List Point)

private theorem times_perm {l m : List V} (h : l.Perm m) : l.foldl A.times A.one = m.foldl A.times A.one :=
  have : RightCommutative A.times := ⟨fun a b c => by rw [A.times_assoc, A.times_comm b, ← A.times_assoc]⟩
  h.foldl_eq _
theorem times_append (l m : List V) :
    (l ++ m).foldl A.times A.one = A.times (l.foldl A.times A.one) (m.foldl A.times A.one) := by
  rw [List.foldl_append]
  generalize l.foldl A.times A.one = a
  induction m using List.reverseRecOn with
  | nil => rw [List.foldl_nil, List.foldl_nil, A.times_comm, A.times_one]
  | append_singleton m b ih => simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, ih, A.times_assoc]
theorem join_perm {l m : List V} (h : l.Perm m) : joinAll A l = joinAll A m := by
  have : RightCommutative A.join := ⟨fun a b c => by rw [A.join_assoc, A.join_comm b, ← A.join_assoc]⟩
  induction h with
  | nil => rfl
  | cons a h _ => exact h.foldl_eq _
  | swap a b l => simp only [joinAll, List.foldl_cons, A.join_comm]
  | trans _ _ h k => exact h.trans k

theorem combine_congr (op : Op) (c : ℚ) {l m : List (List V)} (h : List.Forall₂ List.Perm l m) :
    combine A op c l = combine A op c m := by
  have flat : l.flatten.Perm m.flatten := by
    induction h with
    | nil => rfl
    | cons h _ ih => simpa using h.append ih
  have size : l.map List.length = m.map List.length := by
    clear flat; induction h with
    | nil => rfl
    | cons h _ ih => simp [h.length_eq, ih]
  have sums : l.map List.sum = m.map List.sum := by
    clear flat size; induction h with
    | nil => rfl
    | cons h _ ih => simp [h.sum_eq, ih]
  cases op <;> simp only [combine, size, sums, flat.sum_eq, times_perm A flat]
  exact join_perm A flat
theorem combine_free {op : Op} (free : op.free) (c : ℚ) {l m : List (List V)} (h : l.Perm m) :
    combine A op c l = combine A op c m := by
  cases op <;> simp only [Op.free, Bool.false_eq_true] at free <;> simp only [combine, h.flatten.sum_eq, times_perm A h.flatten]
  exact join_perm A h.flatten

/-- **One operation on operands that match.** `u` and `v` give the values of the two operands of a pair. -/
theorem combine_alike {op : Op} {c d r : ℚ} (k : List (ℚ × Node × Node)) (u v : ℚ × Node × Node → List V)
    (one : ∀ t ∈ k, t.2.1.single → (u t).length = 1) (ih : ∀ t ∈ k, (u t).Perm ((v t).map (t.1 • ·))) (fit : ratio op c d k = some r) :
    combine A op c (k.map u) = r • combine A op d (k.map v) := by
  have plain (h : c = d ∧ ∀ t ∈ k, t.1 = 1) : combine A op c (k.map u) =
      (1 : ℚ) • combine A op d (k.map v) := by
    rw [one_smul, h.1]
    refine combine_congr A op d (List.forall₂_map_left_iff.2 (List.forall₂_map_right_iff.2 (List.forall₂_same.2 fun t ht => ?_)))
    simpa [h.2 t ht] using ih t ht
  have others (no : op ≠ .sum) (no' : op ≠ .product) : combine A op c (k.map u) =
      r • combine A op d (k.map v) := by
    have : (if c = d ∧ ∀ t ∈ k, t.1 = 1 then some (1 : ℚ) else none) = some r := by cases op <;> first | contradiction | exact fit
    split at this <;> cases this; exact plain ‹_›
  cases op
  case sum =>
    have h : c = r * d ∧ ∀ t ∈ k, t.1 = r := by
      simp only [ratio] at fit; generalize (k.head?.map (·.1)).getD _ = q at fit
      split at fit <;> cases fit; assumption
    obtain ⟨e, h⟩ := h
    simp only [combine, smul_add, smul_smul, ← e]
    refine congrArg (· + _) ?_
    clear one e fit plain others
    induction k with
    | nil => simp
    | cons t k more =>
      have := (ih t (by simp)).sum_eq
      rw [h t (by simp), ← List.smul_sum] at this
      simp only [List.map_cons, List.flatten_cons, List.sum_append, smul_add, this]
      exact congrArg _ (more (fun t ht => ih t (by simp [ht])) fun t ht => h t (by simp [ht]))
  case product =>
    simp only [ratio] at fit; split at fit <;> cases fit
    rename_i h; obtain ⟨-, h⟩ := h
    simp only [combine]
    clear plain others
    induction k with
    | nil => simp
    | cons t k more =>
      have rest := more (fun t ht => one t (by simp [ht])) (fun t ht => ih t (by simp [ht])) fun t ht => h t (by simp [ht])
      have first : (u t).foldl A.times A.one = t.1 • (v t).foldl A.times A.one := by
        have now := ih t (by simp)
        rcases h t (by simp) with e | e
        · rw [times_perm A now, e]; simp
        · have len := one t (by simp) e
          obtain ⟨w, hv⟩ := List.length_eq_one_iff.1 ((List.length_map _).symm.trans (now.length_eq.symm.trans len))
          rw [times_perm A now, hv]; simp [A.times_one]
      simp only [List.map_cons, List.flatten_cons, times_append, List.prod_cons] at rest ⊢
      rw [first, rest, A.times_scale, A.times_comm, A.times_scale, smul_smul, A.times_comm]
  all_goals exact others (by simp) (by simp)

variable {A ask trips} in
theorem gives_one (here : ∀ x, trips .here x = [x]) : ∀ s : Node, s.single → ∀ x, gives A ask trips s x = [val A ask trips s x]
  | .cell .., _, _ | .apply .., _, _ => by simp [gives, val]
  | .many q r s, h, x => by
    simp only [Node.single, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [val, gives, h.1, here, List.flatMap_singleton, gives_one here s h.2]; simp
theorem take_congr (op : Op) (c : ℚ) {l m : List (List V)} (h : List.Forall₂ List.Perm l m) :
    take A ask op c l = take A ask op c m := by
  have : l.map List.sum = m.map List.sum := by induction h with | nil => rfl | cons h _ ih => simp [h.sum_eq, ih]
  unfold take; rw [this, combine_congr A op c h]

/-- Operands without an order may change places. -/
theorem take_fits (even : Fair ask) {op : Op} (c : ℚ) {l m : List Node} (f : Node → List V)
    (h : Fits (op.loose m.length) l m) : take A ask op c (l.map f) = take A ask op c (m.map f) := by
  unfold Op.loose at h; split at h
  · next free =>
    have := combine_free A free c ((Fits.all.1 h).map f)
    cases op <;> simp_all [take, Op.free]
  · split at h
    · next w _ =>
      obtain ⟨p, d⟩ := h
      rcases l with _ | ⟨x, _ | ⟨y, l⟩⟩ <;> rcases m with _ | ⟨x', _ | ⟨y', m⟩⟩ <;> simp at p d <;> subst_vars <;> try rfl
      rcases List.perm_pair.1 p with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rfl
      · rcases m with _ | ⟨a, _ | ⟨b, _ | _⟩⟩ <;> simp [take, combine, even w (f x).sum]
    · rw [show l = m by simpa [Fits] using h]

/-- **Alike graphs with choices say the same,** whatever answers the tests, if it is fair. -/
theorem alike_gives (even : Fair ask) (here : ∀ x, trips .here x = [x]) {g : Buffer → Buffer} {r : ℚ} {s t : Node} (h : Alike g r s t) :
    ∀ x, (gives (Hash.seeded A g) ask trips s x).Perm ((gives A ask trips t x).map (r • ·)) := by
  induction h with
  | cell b p => intro x; simp [gives, Hash.seeded]
  | @many q p u R s t ne _ ih =>
    intro x
    simp only [gives, List.map_flatMap, List.map_map]
    refine List.Perm.flatMap_left _ fun y _ => ((ih y).map _).trans (.of_eq ?_)
    rw [List.map_map]; refine List.map_congr_left fun v _ => ?_
    simp only [Function.comp, smul_smul]; rw [div_mul_cancel₀ _ ne]
  | @apply op c d r k l al fit order ih =>
    intro x
    simp only [gives, List.map_cons, List.map_nil, List.map_map]
    refine .of_eq (congrArg (fun v => [v]) ?_)
    have left (l) : take (Hash.seeded A g) ask op c l = take A ask op c l := by cases op <;> simp only [take] <;> (try split) <;> rfl
    rw [left]
    rw [← take_fits A ask even d (gives A ask trips · x) order, List.map_map]
    by_cases st : ∃ w is, op = .choose w is
    · obtain ⟨w, is, rfl⟩ := st
      simp only [ratio] at fit; split at fit <;> cases fit
      rename_i h; rw [one_smul, h.1]
      refine take_congr A ask _ d (List.forall₂_map_left_iff.2 (List.forall₂_map_right_iff.2 (List.forall₂_same.2 fun t ht => ?_)))
      simpa [h.2 t ht] using ih t ht x
    · have plain (c) (l : List (List V)) : take A ask op c l = combine A op c l := by
        unfold take; split <;> [exact absurd ⟨_, _, rfl⟩ st; rfl]
      rw [plain, plain]
      exact combine_alike A k _ _ (fun t _ e => by simp [gives_one here _ e]) (fun t ht => ih t ht x) fit

end

/-! ### The walk is right -/

/-- `g` names the buffers as the matching does. -/
def Names.Of (m : Names) (g : Buffer → Buffer) : Prop := ∀ p ∈ m, g p.1 = p.2
/-- No buffer is matched twice. -/
def Names.One (m : Names) : Prop := (m.map (·.1)).Nodup ∧ (m.map (·.2)).Nodup

private theorem meet_sound {m m' : Names} {b c : Buffer} (h : meet m b c = some m') :
    m ⊆ m' ∧ (m.One → m'.One) ∧ (b, c) ∈ m' := by
  unfold meet at h
  split at h
  · cases h; exact ⟨List.Subset.refl _, id, ‹_›⟩
  · split at h <;> cases h
    exact ⟨List.subset_cons_self _ _, fun one => ⟨List.nodup_cons.2 ⟨‹_ ∧ _›.1, one.1⟩, List.nodup_cons.2 ⟨‹_ ∧ _›.2, one.2⟩⟩, by simp⟩
theorem picks_perm : ∀ {l : List Node} {p}, p ∈ picks l → (p.1 :: p.2).Perm l
  | t :: l, p, h => by
    rcases List.mem_cons.1 h with rfl | h; · rfl
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 h
    exact (List.Perm.swap ..).trans ((picks_perm hq).cons t)
theorem picks_finds {t : Node} : ∀ {l l' : List Node}, (t :: l).Perm l' → ∃ rest, (t, rest) ∈ picks l' ∧ l.Perm rest := fun {l l'} h => by
  obtain ⟨a, b, rfl⟩ := List.append_of_mem (h.mem_iff.1 List.mem_cons_self)
  refine ⟨a ++ b, ?_, (h.trans List.perm_middle).cons_inv⟩
  clear h; induction a <;> simp_all [picks]

/-- One of the first `n + 1` is taken: the first `n` of what is left are the others. -/
private theorem left_over {t : Node} {l p : List Node} {n : ℕ} (h : (t :: p).Perm (l.take (n + 1))) :
    (p ++ l.drop (n + 1)).take n = p ∧ (p ++ l.drop (n + 1)).drop n = l.drop (n + 1) := by simpa using Fits.first h
private theorem choices_fit {t : Node} {r l q : List Node} {n : ℕ} (h : (t, q) ∈ choices n l) (f : Fits (n - 1) r q) : Fits n (t :: r) l := by
  obtain ⟨⟨_, p⟩, hp, e⟩ := List.mem_map.1 h; cases e
  have perm := picks_perm hp
  rcases n with _ | n
  · rcases l with _ | ⟨x, l⟩ <;> simp_all [picks, Fits]
  · simp only [Nat.le_add_left, max_eq_left, Nat.add_sub_cancel] at perm f
    obtain ⟨one, two⟩ := left_over perm
    exact ⟨((f.1.trans (.of_eq one)).cons _).trans perm, f.2.trans two⟩
private theorem choices_find {t : Node} {r l : List Node} {n : ℕ} (f : Fits n (t :: r) l) : ∃ q, (t, q) ∈ choices n l ∧ Fits (n - 1) r q := by
  rcases n with _ | n
  · have : t :: r = l := by simpa [Fits] using f
    subst this; exact ⟨r, by simp [choices, picks], by simp [Fits]⟩
  · obtain ⟨p, hp, perm⟩ := picks_finds (by simpa using f.1)
    obtain ⟨one, two⟩ := left_over (picks_perm hp)
    exact ⟨p ++ l.drop (n + 1), List.mem_map.2 ⟨_, by simpa using hp, by simp⟩, by simpa [Fits, one, two] using ⟨perm, f.2⟩⟩

variable {near : Node → Node → Bool}

mutual
/-- **Sound.** Whatever `near` is, a matching that is found makes the graphs alike. It keeps the matches that were there, and matches no
buffer twice. -/
theorem walk_sound : ∀ (s t : Node) (m : Names), ∀ u ∈ walk near s t m,
    m ⊆ u.1 ∧ (m.One → u.1.One) ∧ ∀ g, u.1.Of g → Alike g u.2 s t
  | .cell b p, t, m, u, h => by
    cases t <;> simp only [walk, List.not_mem_nil] at h
    split at h <;> simp only [List.not_mem_nil, List.mem_map, Option.mem_toList] at h
    obtain ⟨m', h, rfl⟩ := h; subst_vars
    obtain ⟨sub, one, mem⟩ := meet_sound h
    exact ⟨sub, one, fun g of => by have e : g b = _ := of _ mem; subst e; exact .cell ..⟩
  | .many q r s, t, m, u, h => by
    cases t <;> simp only [walk, List.not_mem_nil] at h
    split at h <;> simp only [List.not_mem_nil, List.mem_map] at h
    obtain ⟨v, h, rfl⟩ := h
    obtain ⟨rfl, ne⟩ := ‹_ ∧ _›
    obtain ⟨sub, one, al⟩ := walk_sound s _ m v h
    exact ⟨sub, one, fun g of => .many ne (al g of)⟩
  | .apply op c l, t, m, u, h => by
    cases t <;> simp only [walk, List.not_mem_nil] at h
    split at h <;> simp only [List.not_mem_nil, List.mem_filterMap, Option.map_eq_some_iff] at h
    obtain ⟨v, h, r, fit, rfl⟩ := h; subst_vars
    obtain ⟨sub, one, left, order, al⟩ := walkAll_sound l _ _ m v h
    exact ⟨sub, one, fun g of => left ▸ .apply v.2 (al g of) fit order⟩
private theorem walkAll_sound : ∀ (l : List Node) (n : ℕ) (l' : List Node) (m : Names), ∀ u ∈ walkAll near l n l' m,
    m ⊆ u.1 ∧ (m.One → u.1.One) ∧ u.2.map (·.2.1) = l ∧ Fits n (u.2.map (·.2.2)) l' ∧
      ∀ g, u.1.Of g → ∀ t ∈ u.2, Alike g t.1 t.2.1 t.2.2
  | [], n, l', m, u, h => by
    cases l' <;> simp [walkAll] at h
    subst h; simp [Fits]
  | s :: l, n, l', m, u, h => by
    simp only [walkAll, List.mem_flatMap, List.mem_map, List.mem_filter] at h
    obtain ⟨⟨t, rest⟩, ⟨pick, -⟩, v, hv, w, hw, rfl⟩ := h
    obtain ⟨sub, one, al⟩ := walk_sound s t m v hv
    obtain ⟨sub', one', left, order, al'⟩ := walkAll_sound l (n - 1) rest v.1 w hw
    refine ⟨sub.trans sub', one' ∘ one, by simp [left], choices_fit pick order,
      fun g of => List.forall_mem_cons.2 ⟨al g fun p hp => of p (sub' hp), al' g of⟩⟩
end

/-- **Complete, whatever guides it.** If the graphs are alike under a renaming, the walk finds a part of that renaming. `near` may be any
question on two operands whose answer is yes for alike ones. So a fingerprint, sampled or not, loses no matching. -/
theorem walk_complete {g : Buffer → Buffer} (inj : g.Injective) (yes : ∀ r s t, Alike g r s t → near s t) {r s t}
    (h : Alike g r s t) : ∀ m : Names, m.Of g → ∃ m' : Names, (m', r) ∈ walk near s t m ∧ m'.Of g := by
  induction h with
  | cell b p =>
    intro m of
    by_cases mem : (b, g b) ∈ m
    · exact ⟨m, by simp [walk, meet, mem], of⟩
    · refine ⟨(b, g b) :: m, ?_, fun p hp => by rcases List.mem_cons.1 hp with rfl | hp; exacts [rfl, of p hp]⟩
      have no : b ∉ m.map (·.1) ∧ g b ∉ m.map (·.2) := by
        constructor <;> intro h <;> obtain ⟨⟨x, y⟩, hp, e⟩ := List.mem_map.1 h <;> have := of _ hp <;> simp only at e this <;>
          [skip; have := inj (this.trans e)] <;> subst_vars <;> exact mem hp
      simp only [walk, ite_true, meet, mem, no, not_false_eq_true, and_self, ite_false]; simp
  | many ne _ ih => intro m of; obtain ⟨m', h, of'⟩ := ih m of; exact ⟨m', by simp only [walk, ne, ne_eq, not_false_eq_true, and_self, ite_true]; exact List.mem_map.2 ⟨_, h, rfl⟩, of'⟩
  | @apply op c d r k l al fit order ih =>
    intro m of
    suffices ∃ m' : Names, (m', k) ∈ walkAll near (k.map (·.2.1)) (op.loose l.length) l m ∧ m'.Of g by
      obtain ⟨m', h, of'⟩ := this
      exact ⟨m', by simp only [walk, ite_true]; exact List.mem_filterMap.2 ⟨_, h, by rw [fit]; rfl⟩, of'⟩
    clear fit
    generalize op.loose l.length = n at order ⊢
    induction k generalizing l m n with
    | nil => exact ⟨m, by simp [walkAll, List.nil_perm.1 order.perm], of⟩
    | cons t k more =>
      obtain ⟨rest, pick, order'⟩ := choices_find order
      obtain ⟨m₁, h₁, of₁⟩ := ih t (by simp) m of
      obtain ⟨m₂, h₂, of₂⟩ := more (fun t ht => al t (by simp [ht])) (fun t ht => ih t (by simp [ht])) m₁ of₁ _ order'
      refine ⟨m₂, ?_, of₂⟩
      simp only [List.map_cons, walkAll, List.mem_flatMap, List.mem_map, List.mem_filter]
      exact ⟨(t.2.2, rest), ⟨pick, yes _ _ _ (al t (by simp))⟩, (m₁, t.1), h₁, (m₂, k), h₂, rfl⟩

/-! ### Every name matched to itself -/

/-- The buffers that a graph loads. -/
def Node.loads : Node → List Buffer | .cell b _ => [b] | .many _ _ s => s.loads | .apply _ _ l => l.flatMap loads
/-- The names of `l`, each matched to itself. -/
def own (l : List Buffer) : Names := l.dedup.map fun b => (b, b)
private theorem own_one (l : List Buffer) : (own l).One := by simp [own, Names.One, Function.comp_def, List.nodup_dedup]
private theorem meet_own {l : List Buffer} {b c : Buffer} {m : Names} (mem : b ∈ l) (h : meet (own l) b c = some m) : m = own l := by
  have : b ∈ (own l).map (·.1) := by simpa [own] using mem
  unfold meet at h; split at h
  · exact (Option.some.inj h).symm
  · simp [this] at h
mutual
private theorem walk_own {l : List Buffer} : ∀ (s t : Node), s.loads ⊆ l → ∀ u ∈ walk near s t (own l), u.1 = own l
  | .cell b p, t, sub, u, h => by
    cases t <;> simp only [walk, List.not_mem_nil] at h
    split at h <;> simp only [List.not_mem_nil, List.mem_map, Option.mem_toList] at h
    obtain ⟨m, h, rfl⟩ := h; exact meet_own (sub (by simp [Node.loads])) h
  | .many q r s, t, sub, u, h => by
    cases t <;> simp only [walk, List.not_mem_nil] at h
    split at h <;> simp only [List.not_mem_nil, List.mem_map] at h
    obtain ⟨v, h, rfl⟩ := h; exact walk_own s _ (by simpa [Node.loads] using sub) v h
  | .apply op c k, t, sub, u, h => by
    cases t <;> simp only [walk, List.not_mem_nil] at h
    split at h <;> simp only [List.not_mem_nil, List.mem_filterMap, Option.map_eq_some_iff] at h
    obtain ⟨v, h, r, -, rfl⟩ := h; exact walkAll_own k _ _ (by simpa [Node.loads] using sub) v h
private theorem walkAll_own {l : List Buffer} : ∀ (k : List Node) (n : ℕ) (k' : List Node), k.flatMap Node.loads ⊆ l →
    ∀ u ∈ walkAll near k n k' (own l), u.1 = own l
  | [], n, k', _, u, h => by cases k' <;> simp [walkAll] at h; simp [h]
  | s :: k, n, k', sub, u, h => by
    simp only [walkAll, List.mem_flatMap, List.mem_map] at h
    obtain ⟨p, -, v, hv, w, hw, rfl⟩ := h
    rw [List.flatMap_cons, List.append_subset] at sub
    rw [walk_own s p.1 sub.1 v hv] at hw; exact walkAll_own k _ _ sub.2 w hw
end
/-- **With every name matched to itself from the start,** the walk says yes exactly where the graphs are alike with each name as it is. No
other rule is needed for names that are fixed, as the parameters of a function are. -/
theorem walk_fixed {l : List Buffer} (yes : ∀ r s t, Alike id r s t → near s t) {s t : Node} (sub : s.loads ⊆ l) (r : ℚ) :
    (own l, r) ∈ walk near s t (own l) ↔ Alike id r s t := by
  have of : (own l).Of id := by simp [own, Names.Of]
  refine ⟨fun h => (walk_sound _ _ _ _ h).2.2 id of, fun h => ?_⟩
  obtain ⟨m, found, -⟩ := walk_complete Function.injective_id yes h _ of
  exact walk_own s t sub _ found ▸ found
/-- So a yes is right for every argument. -/
theorem fixed_right {V : Type} [AddCommGroup V] [Module ℚ V] {l : List Buffer} {s t : Node} (found : (own l, 1) ∈ walk near s t (own l))
    (A : Model V) {ask} (even : Fair ask) {trips} (here : ∀ x, trips .here x = [x]) (x : Point) :
    (gives A ask trips s x).Perm (gives A ask trips t x) := by
  have := alike_gives A ask trips even here ((walk_sound _ _ _ _ found).2.2 id (by simp [own, Names.Of])) x
  simp only [one_smul, List.map_id'] at this; exact this

/-! ### Compared by parts -/

/-- The graph with another graph in the place of each load: a function with its operands put in. -/
def Node.fill (F : Buffer → Text → Node) : Node → Node
  | .cell b p => F b p | .many q r s => .many q r (s.fill F) | .apply op c l => .apply op c (l.map (fill F))
private theorem single_fill {F : Buffer → Text → Node} (one : ∀ b p, (F b p).single) : ∀ s : Node, s.single → (s.fill F).single
  | .cell b p, _ => by simpa [Node.fill] using one b p
  | .many q r s, h => by simp only [Node.single, Node.fill, Bool.and_eq_true] at h ⊢; exact ⟨h.1, single_fill one s h.2⟩
  | .apply .., _ => by simp [Node.fill, Node.single]
private theorem fill_alike {F G : Buffer → Text → Node} {g h : Buffer → Buffer} (one : ∀ b p, (F b p).single) {r : ℚ} {s t : Node}
    (al : Alike g r s t) : (∀ b ∈ s.loads, ∀ p, Alike h 1 (F b p) (G (g b) p)) → Alike h r (s.fill F) (t.fill G) := by
  induction al with
  | cell b p => intro link; simpa [Node.fill] using link b (by simp [Node.loads]) p
  | many ne _ ih => intro link; simp only [Node.fill]; exact .many ne (ih (by simpa [Node.loads] using link))
  | @apply op c d r k l al fit order ih =>
    intro link
    have := Alike.apply (g := h) (op := op) (c := c) (d := d) (r := r) (k.map fun t => (t.1, t.2.1.fill F, t.2.2.fill G))
      (l := l.map (·.fill G)) (List.forall_mem_map.2 fun t ht => ih t ht fun b hb => link b (by
        simp only [Node.loads, List.mem_flatMap, List.mem_map]; exact ⟨_, ⟨t, ht, rfl⟩, hb⟩)) (by
        rw [← fit]; cases op <;> simp only [ratio, List.head?_map, Option.map_map, Function.comp_def, List.map_map, List.forall_mem_map]
        simp only [ratio] at fit; split at fit <;> cases fit
        next ok => rw [ite_eq_left ok, ite_eq_left ⟨ok.1, fun t ht => (ok.2 t ht).imp_right (single_fill one _)⟩]) (by
        simpa [Function.comp_def] using order.map (·.fill G))
    simpa [Node.fill, Function.comp_def] using this
/-- **Compared by parts is compared whole.** The walk matches two functions, from any start, and each load is given an operand that is alike
the operand of its partner. Then the functions with their operands put in are alike. An operand is one value. -/
theorem parts_right {F G : Buffer → Text → Node} {h : Buffer → Buffer} (one : ∀ b p, (F b p).single) {s t : Node} {m m' : Names} {r : ℚ}
    (found : (m', r) ∈ walk near s t m) {g : Buffer → Buffer} (of : m'.Of g)
    (link : ∀ b ∈ s.loads, ∀ p, Alike h 1 (F b p) (G (g b) p)) : Alike h r (s.fill F) (t.fill G) :=
  fill_alike one ((walk_sound _ _ _ _ found).2.2 g of) link

/-! ### Kernels -/

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (ask : Bool → Hash.Compare → V → V → Bool)

/-- The values of groups of trees, each group with its multiple. -/
private def spread (other : ℚ) : List ℚ → List (List Tree) → List (List V)
  | _, [] => []
  | q, l :: rest => l.map (fun t => q.headD other • A.hash (term t)) :: spread other q.tail rest
private theorem spread_one (l : List (List Tree)) : spread A 1 [] l = l.map (·.map fun t => A.hash (term t)) := by
  induction l <;> simp_all [spread]

mutual
/-- At a trip the graph of an expression says what its term says. -/
private theorem body_values : ∀ {n : ℕ} (b : Body n) (x : Trip n), gives A ask Text.trips (ofBody b) ⟨n, x⟩ = [A.hash (term (b.at x))]
  | _, .cell b l, x => by simp [ofBody, gives, Text.at, Body.at, term, Model.hash, Model.eval]
  | _, .apply h g, x => by
    have flat (l : List (List Tree)) : (l.map (·.map term)).flatten.map A.hash = (l.map (·.map fun t => A.hash (term t))).flatten := by
      simp [List.map_flatten, Function.comp_def]
    rcases h with ⟨q, c⟩ | _ | _ | _ | f <;> simp only [ofBody, gives, take, Body.at] <;> congr 1
    · rw [combine_congr A _ _ (groups_values 0 q g x), combine, term, Terms.term_ofGroups]
      have fold (l : List Term) (a : Term) : A.hash (l.foldl .add a) = (l.map A.hash).sum + A.hash a := by
        induction l generalizing a with
        | nil => simp
        | cons t l ih => rw [List.foldl_cons, ih, List.map_cons, List.sum_cons]; simp only [Model.hash, Model.eval]; abel
      rw [fold]
      refine congrArg (· + _) ?_
      generalize g.at x = l
      induction l generalizing q with
      | nil => simp [spread]
      | cons a l ih =>
        cases q with
        | nil => simpa [spread] using ih []
        | cons q qs => simp [spread, ih qs, Function.comp_def, Model.hash, Model.eval, A.times_scale, A.times_one]
    · rw [combine_congr A _ _ (groups_values 1 [] g x), spread_one, combine, term, Terms.term_ofGroups, ← flat]
      have fold (l : List Term) (a : Term) : A.hash (l.foldl .mul a) = (l.map A.hash).foldl A.times (A.hash a) := by
        induction l generalizing a with
        | nil => rfl
        | cons t l ih => rw [List.foldl_cons, ih]; rfl
      rw [fold]; simp [Model.hash, Model.eval]
    · rw [combine_congr A _ _ (groups_values 1 [] g x), spread_one, combine, term, Terms.term_ofGroups, ← flat]
      have fold (l : List Term) (a : Term) : A.hash (l.foldl .max a) = (l.map A.hash).foldl A.join (A.hash a) := by
        induction l generalizing a with
        | nil => rfl
        | cons t l ih => rw [List.foldl_cons, ih]; rfl
      cases ((g.at x).map (·.map term)).flatten with
      | nil => simp [joinAll, Model.hash, Model.eval]
      | cons t l => exact (fold l t).symm
    · rw [combine_congr A _ _ (groups_values 1 [] g x), spread_one, combine, term, Terms.term_ofGroups]
      rcases g.at x with _ | ⟨_ | ⟨a, _ | _⟩, _ | ⟨_ | ⟨b, _ | _⟩, _ | _⟩⟩ <;> simp [Model.hash, Model.eval]
    · rw [combine_congr A _ _ (groups_values 1 [] g x), spread_one, combine, term, Terms.term_ofGroups]
      rcases g.at x with _ | ⟨_ | ⟨a, _ | _⟩, _ | _⟩ <;> simp [Model.hash, Model.eval]
private theorem groups_values (other : ℚ) : ∀ {n : ℕ} (q : List ℚ) (g : Groups n) (x : Trip n),
    List.Forall₂ List.Perm ((ofGroups other q g).map (gives A ask Text.trips · ⟨n, x⟩)) (spread A other q (g.at x))
  | _, _, .none, _ => .nil
  | _, q, .more l rest, x => .cons (by dsimp only; rw [loops_values]; exact ((Terms.sortBy_perm _ _).map _).symm) (groups_values other q.tail rest x)
private theorem loops_values : ∀ {n : ℕ} (q : ℚ) (l : Loops n) (x : Trip n),
    gives A ask Text.trips (ofLoops q l) ⟨n, x⟩ = (l.at x).map fun t => q • A.hash (term t)
  | _, q, .one b, x => by simp [ofLoops, gives, Text.trips, Loops.at, body_values b x]
  | n, q, .loop c l, x => by simp [ofLoops, gives, Text.trips, Loops.at, List.flatMap_map, List.map_flatMap, loops_values q l]
end

/-- No test holds: the answer for a graph that has none. -/
def never (_ : Bool) (_ : Hash.Compare) (_ _ : V) : Bool := false
/-- What a store says: each cell with its value. -/
private def stores : Node → List (Cell × V)
  | .many _ r (.apply _ _ [.cell b p, s]) => (r.trips ⟨0, ()⟩).flatMap fun y => (gives A never Text.trips s y).map (⟨b, p.at y⟩, ·)
  | _ => []
private theorem stores_entries (N : Stored) : stores A (ofStored N) = N.entries.map fun e => (e.1, A.hash (term e.2)) := by
  simp [stores, ofStored, Text.trips, Text.at, Stored.entries, Stored.entry, body_values, List.flatMap_map, Function.comp_def]
  exact List.map_eq_flatMap.symm
private theorem stores_alike {g : Buffer → Buffer} {N : Stored} {t : Node} (h : Alike g 1 (ofStored N) t) :
    ((stores (seeded A g) (ofStored N)).map fun e => (⟨g e.1.buffer, e.1.place⟩, e.2)).Perm (stores A t) := by
  generalize e : ofStored N = s at h
  generalize (1 : ℚ) = r at h
  cases h with
  | cell => cases e
  | apply => cases e
  | @many q p u r s t ne h =>
    obtain ⟨rfl, rfl, e'⟩ := Node.many.inj e
    clear e
    cases h with
    | cell => cases e'
    | many => cases e'
    | @apply op c d r k l al fit order =>
      obtain ⟨rfl, rfl, e⟩ := Node.apply.inj e'
      simp only [ratio] at fit; split at fit <;> cases fit
      rename_i ones
      obtain rfl : k.map (·.2.2) = l := by simpa [Op.loose, Op.free, Fits] using order
      rcases k with _ | ⟨⟨u, a, a'⟩, _ | ⟨⟨v, b, b'⟩, _ | ⟨t, k⟩⟩⟩ <;> simp at e
      · obtain ⟨rfl, rfl⟩ := e
        have hb := al (v, ofBody N.body, b') (by simp only [List.mem_cons, true_or, or_true])
        have hv : v = 1 := ones.2 (v, ofBody N.body, b') (by simp only [List.mem_cons, true_or, or_true])
        have ha := al _ List.mem_cons_self
        simp only at ha hb; subst hv
        cases ha
        simp only [stores, List.map_cons, List.map_nil, List.map_flatMap, List.map_map]
        exact .flatMap_left _ fun y _ => by
          simpa [Function.comp_def, Text.at] using
            (alike_gives A never Text.trips (fun _ _ _ => rfl) (fun _ => rfl) hb y).map fun v => ((⟨g N.buffer, Text.at (.own N.loops N.extra) y⟩ : Cell), v)

/-- **A renaming for a matching** that matches no buffer twice. -/
private theorem names_one : ∀ {m : Names}, m.One → ∃ g : Equiv.Perm Buffer, m.Of g
  | [], _ => ⟨1, by simp [Names.Of]⟩
  | (b, c) :: m, one => by
    obtain ⟨no, keys⟩ := List.nodup_cons.1 one.1
    obtain ⟨no', names⟩ := List.nodup_cons.1 one.2
    obtain ⟨g, of⟩ := names_one ⟨keys, names⟩
    refine ⟨g.trans (Equiv.swap (g b) c), List.forall_mem_cons.2 ⟨by simp, fun p hp => ?_⟩⟩
    refine (congrArg _ (of p hp)).trans (Equiv.swap_apply_of_ne_of_ne (fun e => ?_) fun e => ?_)
    · exact no (List.mem_map.2 ⟨p, hp, g.injective ((of p hp).trans e)⟩)
    · exact no' (List.mem_map.2 ⟨p, hp, e⟩)

/-- **A yes is right for bodies with names.** The first body stores what the second does, whatever value each load has. So values of the
names that fit the second fit the first. -/
theorem named_right {near : Node → Node → Bool} {D E : List Stored} {m : Names} (found : (m, 1) ∈ walk near (graph D) (graph E) [])
    {g : Buffer → Buffer} (of : m.Of g) (A : Model V) :
    ((D.flatMap Stored.entries).map fun e => ((⟨g e.1.buffer, e.1.place⟩ : Cell), (seeded A g).hash (term e.2))).Perm
      ((E.flatMap Stored.entries).map fun e => (e.1, A.hash (term e.2))) := by
  have al := (walk_sound _ _ _ _ found).2.2 g of
  generalize e : graph D = s at al
  generalize e' : graph E = t at al
  generalize (1 : ℚ) = r at al
  cases al with
  | cell => cases e
  | many => cases e
  | @apply op c d r k l al fit order =>
    obtain ⟨rfl, rfl, left⟩ := Node.apply.inj e
    obtain ⟨-, rfl, right⟩ := Node.apply.inj e'
    simp only [ratio] at fit; split at fit <;> cases fit
    rename_i ones
    have order := order.perm
    have flat (B : Model V) (D : List Stored) : (D.flatMap Stored.entries).map (fun e => (e.1, B.hash (term e.2))) =
        (D.map ofStored).flatMap (stores B) := by simp [List.map_flatMap, List.flatMap_map, stores_entries]
    have : (D.flatMap Stored.entries).map (fun e => ((⟨g e.1.buffer, e.1.place⟩ : Cell), (seeded A g).hash (term e.2))) =
        (D.map ofStored).flatMap fun s => (stores (seeded A g) s).map fun e => (⟨g e.1.buffer, e.1.place⟩, e.2) := by
      simp [List.map_flatMap, List.flatMap_map, stores_entries, Function.comp_def]
    rw [this, flat, left, right]
    refine .trans ?_ (order.flatMap_right _)
    rw [List.flatMap_map, List.flatMap_map]
    refine .flatMap_left _ fun t ht => ?_
    obtain ⟨N, -, hN⟩ := List.mem_map.1 (left ▸ List.mem_map_of_mem ht : t.2.1 ∈ D.map ofStored)
    have := al t ht
    rw [ones.2 t ht, ← hN] at this
    simpa [← hN] using stores_alike A this

private theorem fingerprint_table {W : Type} [AddCommMonoid W] (place : Cell → V → W) (K : Kernel) :
    A.fingerprint place K = ((table K).map fun e => place e.1 (A.hash (term e.2))).sum := by
  rw [table, inOrder, ((Terms.sortBy_perm _ _).map _).sum_eq, Model.fingerprint, A.run_hash]
  cases K.run <;> simp [Model.cells, Function.comp_def, A.one_hash (spell_says _)]

/-- **A matching makes two kernels one.** `K` and `L` are read as nests, and the walk finds a matching of the two graphs. Then there is
a renaming that does what the matching says, and `K` under any such renaming has the table of `L`. No fingerprint is assumed right. -/
theorem kernels_same {near : Node → Node → Bool} {ways : List Way} {K L : Kernel} {D E : List Stored} {m : Names} (wf : L.WellFormed)
    (hK : (nested ways).read (table K) = some D) (hL : (nested ways).read (table L) = some E)
    (found : (m, 1) ∈ walk near (graph D) (graph E) []) :
    (∃ g : Buffer → Buffer, g.Injective ∧ m.Of g) ∧
      ∀ g : Buffer → Buffer, g.Injective → m.Of g → table (Hash.renameKernel g K) = table L := by
  obtain ⟨-, one, al⟩ := walk_sound _ _ _ _ found
  refine ⟨let ⟨g, of⟩ := names_one (one ⟨.nil, .nil⟩); ⟨g, g.injective, of⟩, fun g inj of => ?_⟩
  have al := al g of
  let told (B : Model Meaning) (h : Buffer → Buffer) (T : List (Cell × Tree)) := T.map fun e => ((⟨h e.1.buffer, e.1.place⟩ : Cell), B.hash (term e.2))
  -- What the nests store is what the tables hold.
  have read {T : List (Cell × Tree)} {D : List Stored} (h : (nested ways).read T = some D) (B : Model Meaning) (g : Buffer → Buffer) :
      (told B g T).Perm (D.flatMap fun N => (stores B (ofStored N)).map fun e => (⟨g e.1.buffer, e.1.place⟩, e.2)) := by
    rw [← (nested ways).sound h]
    refine ((Terms.sortBy_perm _ _).map _).trans (.of_eq ?_)
    simp only [List.map_flatMap, stores_entries, List.map_map, Function.comp_def]
  have flat (B : Model Meaning) (g : Buffer → Buffer) (D : List Stored) :
      (D.flatMap fun N => (stores B (ofStored N)).map fun e => ((⟨g e.1.buffer, e.1.place⟩ : Cell), e.2)) =
        (D.flatMap Stored.entries).map fun e => (⟨g e.1.buffer, e.1.place⟩, B.hash (term e.2)) := by
    simp only [List.map_flatMap, stores_entries, List.map_map, Function.comp_def]
  have nests := named_right found of symbols
  have both : ((table (Hash.renameKernel g K)).map fun e => (e.1, symbols.hash (term e.2))).Perm
      ((table L).map fun e => (e.1, symbols.hash (term e.2))) := by
    have one := Hash.fingerprint_renamed symbols K (fun c v => ({(c, v)} : Multiset (Cell × Meaning))) inj
    rw [fingerprint_table, fingerprint_table] at one
    have bag {T : List (Cell × Tree)} (f : Cell × Tree → Cell × Meaning) : (T.map fun e => ({f e} : Multiset _)).sum = ↑(T.map f) := by
      induction T with
      | nil => rfl
      | cons e T ih => rw [List.map_cons, List.sum_cons, ih]; rfl
    exact (Multiset.coe_eq_coe.1 ((bag _).symm.trans (one.trans (bag _)))).trans
      ((read hK (seeded symbols g) g).trans (.trans (.of_eq (flat ..)) (nests.trans (.trans (.of_eq (flat symbols id E).symm) (read hL symbols id).symm))))
  -- A table is a function of its cells and what they mean.
  have : Nonempty Term := ⟨.lit 0⟩
  let back (e : Cell × Meaning) : Cell × Tree := (e.1, spell (Function.invFun symbols.hash e.2))
  have spelled (K : Kernel) : (table K).map (fun e => back (e.1, symbols.hash (term e.2))) = table K := by
    refine (List.map_congr_left fun e he => ?_).trans (List.map_id _)
    obtain ⟨e', -, rfl⟩ := List.mem_map.1 ((Terms.sortBy_perm _ _).mem_iff.1 he)
    have := Terms.spell_congr ((Hash.symbols_exact _ _).1 (Function.invFun_eq (f := symbols.hash) ⟨term (spell e'.2), rfl⟩))
    exact congrArg _ (this.trans (spelled_fixed _ (spell_spelled _).1 (spell_spelled _).2))
  have perm := both.map back
  simp only [List.map_map, Function.comp_def, spelled] at perm
  refine List.Perm.eq_of_pairwise (fun a b ha hb h h' => ?_) (Terms.sortBy_sorted _ _) (Terms.sortBy_sorted _ _) perm
  have e := List.cons.inj (List.le_antisymm h h')
  exact List.inj_on_of_nodup_map ((table_cells wf).1.nodup_iff.2 (outputCells_nodup wf)) (perm.mem_iff.1 ha) hb
    (cell_ext (by simpa using e.1) e.2)
end

/-! ### A table of kernels -/

/-- One is the other renamed, and their loops are in one form. -/
def Same (D E : List Stored) : Prop := ∃ g : Buffer → Buffer, g.Injective ∧ Alike g 1 (graph D) (graph E)

private theorem align {β γ : Type} (f : β → γ) {l : List γ} {k : List β} (h : (k.map f).Perm l) : ∃ k' : List β, k'.Perm k ∧ k'.map f = l := by
  generalize e : k.map f = l' at h
  induction h generalizing k with
  | nil => exact ⟨[], by simp_all⟩
  | cons a _ ih => obtain ⟨b, k, rfl, rfl, rfl⟩ := List.map_eq_cons_iff.1 e; obtain ⟨k', p, rfl⟩ := ih rfl; exact ⟨b :: k', p.cons b, rfl⟩
  | swap a b l =>
    obtain ⟨x, k, rfl, rfl, e'⟩ := List.map_eq_cons_iff.1 e; obtain ⟨y, k, rfl, rfl, rfl⟩ := List.map_eq_cons_iff.1 e'
    exact ⟨y :: x :: k, .swap .., rfl⟩
  | trans _ _ ih ih' => obtain ⟨k₁, p, e₁⟩ := ih e; obtain ⟨k₂, p', e₂⟩ := ih' e₁; exact ⟨k₂, p'.trans p, e₂⟩
private theorem align_op {n : ℕ} {k : List (ℚ × Node × Node)} {l : List Node} {f : ℚ × Node × Node → Node} (h : Fits n (k.map f) l) :
    ∃ k' : List (ℚ × Node × Node), Fits n k' k ∧ k'.map f = l := by
  obtain ⟨k', p, e⟩ := align f (k := k.take n) (l := l.take n) (by rw [List.map_take]; exact h.1)
  obtain ⟨one, two⟩ := Fits.first p
  refine ⟨k' ++ k.drop n, ⟨by rwa [one], two⟩, ?_⟩
  rw [List.map_append, e, List.map_drop, h.2, List.take_append_drop]
private theorem ratio_iff {op : Op} {c d r : ℚ} {k : List (ℚ × Node × Node)} : ratio op c d k = some r ↔
    if op = .sum then c = r * d ∧ (∀ t ∈ k, t.1 = r) ∧ (k = [] → r = if c = d then 1 else c / d)
    else if op = .product then c = d ∧ (∀ t ∈ k, t.1 = 1 ∨ t.2.1.single) ∧ (k.map (·.1)).prod = r
    else c = d ∧ (∀ t ∈ k, t.1 = 1) ∧ r = 1 := by
  cases op <;> simp only [ratio, reduceCtorEq, ite_true, ite_false, Option.ite_none_right_eq_some, Option.some.injEq, and_assoc] <;>
    try exact ⟨fun ⟨a, b, c⟩ => ⟨a, b, c.symm⟩, fun ⟨a, b, c⟩ => ⟨a, b, c.symm⟩⟩
  cases k with
  | nil =>
    simp only [List.head?_nil, Option.map_none, Option.getD_none, List.not_mem_nil, false_implies, implies_true, true_and, forall_const]
    exact ⟨fun ⟨a, b⟩ => ⟨b ▸ a, b.symm⟩, fun ⟨a, b⟩ => ⟨b ▸ a, b.symm⟩⟩
  | cons t k =>
    simp only [List.head?_cons, Option.map_some, Option.getD_some, reduceCtorEq, false_implies, and_true]
    exact ⟨fun ⟨a, b, e⟩ => e ▸ ⟨a, b⟩, fun ⟨a, b⟩ => by rw [b t (by simp)]; exact ⟨a, b, rfl⟩⟩
private theorem ratio_perm {op : Op} {c d : ℚ} {k k' : List (ℚ × Node × Node)} (h : k'.Perm k) {r} (fit : ratio op c d k = some r) :
    ratio op c d k' = some r := by
  rw [ratio_iff] at fit ⊢
  simpa only [h.mem_iff, (h.map _).prod_eq, show k' = [] ↔ k = [] from by rw [← List.length_eq_zero_iff, h.length_eq, List.length_eq_zero_iff]] using fit
private theorem single_alike {g r s t} (h : Alike g r s t) : s.single = t.single := by
  induction h <;> simp_all [Node.single]

private theorem alike_symm {g : Equiv.Perm Buffer} {r s t} (h : Alike g r s t) : r ≠ 0 → Alike g.symm r⁻¹ t s := by
  induction h with
  | cell b p => intro _; simpa using Alike.cell (g := g.symm) (g b) p
  | @many q p u R s t ne _ ih =>
    intro no
    have hq : q ≠ 0 := by rintro rfl; simp at no
    have hu : u ≠ 0 := by rintro rfl; simp at no
    rw [show (q * u / p)⁻¹ = p * u⁻¹ / q by rw [inv_div, div_eq_mul_inv, mul_inv]; ring]
    exact .many hq (ih hu)
  | @apply op c d r k l al fit order ih =>
    intro no
    obtain ⟨k', fits, rfl⟩ := align_op order
    have perm := fits.perm
    have al t (h : t ∈ k') := al t (perm.mem_iff.1 h)
    have ih t (h : t ∈ k') := ih t (perm.mem_iff.1 h)
    have fit := ratio_iff.1 (ratio_perm perm fit)
    have nonzero : ∀ t ∈ k', t.1 ≠ 0 := by
      intro t ht zero
      split at fit
      · exact no ((fit.2.1 t ht).symm.trans zero)
      · split at fit
        · exact no (fit.2.2 ▸ List.prod_eq_zero (zero ▸ List.mem_map_of_mem ht))
        · exact one_ne_zero ((fit.2.1 t ht).symm.trans zero)
    let k₂ := k'.map fun t => (t.1⁻¹, t.2.2, t.2.1)
    have := Alike.apply (g := g.symm) (op := op) (c := d) (d := c) (r := r⁻¹) (l := k.map (·.2.1)) k₂ (by
        simp only [k₂, List.forall_mem_map]; exact fun t ht => ih t ht (nonzero t ht)) ?_ ?_
    · simpa [k₂, Function.comp_def] using this
    · rw [ratio_iff]
      split at fit
      · rw [ite_eq_left ‹_›]
        obtain ⟨e, all, empty⟩ := fit
        refine ⟨by rw [e, inv_mul_cancel_left₀ no], by simp only [k₂, List.forall_mem_map]; exact fun t ht => by rw [all t ht], fun h => ?_⟩
        have := empty (by simpa [k₂] using h)
        rw [this]; split
        · rw [ite_eq_left (Eq.symm ‹_›), inv_one]
        · rw [ite_eq_right (Ne.symm ‹_›), inv_div]
      · rw [ite_eq_right ‹_›]
        split at fit
        · rw [ite_eq_left ‹_›]
          refine ⟨fit.1.symm, ?_, ?_⟩
          · simp only [k₂, List.forall_mem_map]
            exact fun t ht => (fit.2.1 t ht).imp (by simp +contextual) fun h => single_alike (al t ht) ▸ h
          · rw [← fit.2.2, List.prod_inv]; simp [k₂, Function.comp_def]
        · rw [ite_eq_right ‹_›]
          exact ⟨fit.1.symm, by simp only [k₂, List.forall_mem_map]; exact fun t ht => by rw [fit.2.1 t ht, inv_one], by rw [fit.2.2, inv_one]⟩
    · simpa [k₂, Function.comp_def, perm.length_eq] using fits.map (·.2.1)
private theorem joined : ∀ (k k' : List (ℚ × Node × Node)), k'.map (·.2.1) = k.map (·.2.2) → ∃ j : List (ℚ × Node × Node),
    j.map (·.2.1) = k.map (·.2.1) ∧ j.map (·.2.2) = k'.map (·.2.2) ∧ (j.map (·.1)).prod = (k.map (·.1)).prod * (k'.map (·.1)).prod ∧
      (j = [] → k = [] ∧ k' = []) ∧ ∀ t ∈ j, ∃ a ∈ k, ∃ b ∈ k', b.2.1 = a.2.2 ∧ t = (a.1 * b.1, a.2.1, b.2.2)
  | [], k', h => ⟨[], by simp_all⟩
  | a :: k, k', h => by
    obtain ⟨b, k', rfl, e, h⟩ := List.map_eq_cons_iff.1 h
    obtain ⟨j, left, right, prod, -, all⟩ := joined k k' h
    refine ⟨(a.1 * b.1, a.2.1, b.2.2) :: j, by simp [left], by simp [right], by simp [prod, mul_mul_mul_comm], by simp, ?_⟩
    refine List.forall_mem_cons.2 ⟨⟨a, by simp, b, by simp, e, rfl⟩, fun t ht => ?_⟩
    obtain ⟨a, ha, b, hb, e⟩ := all t ht
    exact ⟨a, by simp [ha], b, by simp [hb], e⟩
private theorem alike_trans {g h : Buffer → Buffer} {r s t} (a : Alike g r s t) : ∀ {r' u}, Alike h r' t u → Alike (h ∘ g) (r * r') s u := by
  induction a with
  | cell b p => intro _ _ a; cases a; simpa using Alike.cell (g := h ∘ g) b p
  | @many q p u R s t ne _ ih =>
    intro _ _ a
    cases a with
    | @many _ p' u' _ _ t' ne' a =>
      rw [show q * u / p * (p * u' / p') = q * (u * u') / p' by
        rw [div_mul_div_comm, mul_left_comm, mul_comm p p', mul_assoc q, mul_comm p', mul_div_mul_left _ _ ne]]
      exact .many ne' (ih a)
  | @apply op c d r k l al fit order ih =>
    intro r' u a
    generalize e : Node.apply op d l = m at a
    cases a with
    | cell => cases e
    | many => cases e
    | @apply _ _ f _ k' l' al' fit' order' =>
      obtain ⟨rfl, rfl, rfl⟩ := Node.apply.inj e
      obtain ⟨k₂, fits, eq⟩ := align_op order.symm
      have perm := fits.perm
      obtain ⟨j, left, right, prod, empty, all⟩ := joined k k₂ eq
      have fit := ratio_iff.1 fit
      have fit' := ratio_iff.1 (ratio_perm perm fit')
      rw [← left]
      refine .apply j (fun t ht => ?_) (ratio_iff.2 ?_) ?_
      · obtain ⟨a, ha, b, hb, e, rfl⟩ := all t ht
        exact ih a ha (e ▸ al' b (perm.mem_iff.1 hb))
      · split at fit
        · rw [ite_eq_left ‹_›] at fit' ⊢
          refine ⟨by rw [fit.1, fit'.1, mul_assoc], fun t ht => ?_, fun h => ?_⟩
          · obtain ⟨a, ha, b, hb, -, rfl⟩ := all t ht; rw [← fit.2.1 a ha, ← fit'.2.1 b hb]
          · have one := fit.2.2 (empty h).1; have two := fit'.2.2 (empty h).2
            have x := fit.1; have y := fit'.1
            by_cases cd : c = d
            · rw [ite_eq_left cd] at one; rw [one, one_mul, two, cd]
            by_cases df : d = f
            · rw [ite_eq_left df] at two; rw [two, mul_one, one, df]
            have d0 : d ≠ 0 := fun zero => cd (by rw [x, zero, mul_zero])
            have f0 : f ≠ 0 := fun zero => df (by rw [y, zero, mul_zero])
            rw [one, two, ite_eq_right cd, ite_eq_right df, div_mul_div_cancel₀ d0]
            split
            · rw [‹c = f›, div_self f0]
            · rfl
        · rw [ite_eq_right ‹_›] at fit' ⊢
          split at fit
          · rw [ite_eq_left ‹_›] at fit' ⊢
            refine ⟨fit.1.trans fit'.1, fun t ht => ?_, by rw [prod, fit.2.2, fit'.2.2]⟩
            obtain ⟨a, ha, b, hb, e, rfl⟩ := all t ht
            rcases fit.2.1 a ha with x | x
            · rcases fit'.2.1 b hb with y | y
              · exact .inl (by rw [x, y, one_mul])
              · exact .inr (by rw [single_alike (al a ha), ← e]; exact y)
            · exact .inr x
          · rw [ite_eq_right ‹_›] at fit' ⊢
            refine ⟨fit.1.trans fit'.1, fun t ht => ?_, by rw [fit.2.2, fit'.2.2, one_mul]⟩
            obtain ⟨a, ha, b, hb, -, rfl⟩ := all t ht; rw [fit.2.1 a ha, fit'.2.1 b hb, one_mul]
      · rw [right]
        exact .trans (by simpa [← order'.perm.length_eq] using fits.map (·.2.2)) order'

/-- The renaming can be one that has an inverse: a walk matches the buffers that are there, and others need no name. -/
private theorem same_symm {D E : List Stored} : Same D E → Same E D := fun ⟨_, inj, h⟩ => by
  obtain ⟨m, h, -⟩ := walk_complete (near := fun _ _ => true) inj (by simp) h [] (by simp [Names.Of])
  obtain ⟨-, one, al⟩ := walk_sound _ _ _ _ h
  obtain ⟨g, of⟩ := names_one (one ⟨.nil, .nil⟩)
  exact ⟨g.symm, g.symm.injective, by simpa using alike_symm (al g of) one_ne_zero⟩
private theorem same_trans {D E F : List Stored} : Same D E → Same E F → Same D F := fun ⟨_, i, a⟩ ⟨_, j, b⟩ =>
  ⟨_, j.comp i, by simpa using alike_trans a b⟩

/-- **The lookup:** the bodies under the key of `D`, and the walk against each. -/
def lookup {W : Type} [DecidableEq W] (key : List Stored → W) (near : Node → Node → Bool) (T : List (List Stored)) (D : List Stored) :=
  (T.filter (key · = key D)).find? fun E => (walk near (graph D) (graph E) []).any (·.2 = 1)

/-- **A key where no load reads a name** is one for kernels that are the same, on whatever trips are kept. -/
theorem key_same {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) {ask : Bool → Hash.Compare → V → V → Bool} (even : Fair ask)
    (trips : Text → Point → List Point) (here : ∀ x, trips .here x = [x]) (nameless : ∀ b c p, A.load ⟨b, p⟩ = A.load ⟨c, p⟩) {D E : List Stored} (h : Same D E) (x : Point) :
    gives A ask trips (graph D) x = gives A ask trips (graph E) x := by
  obtain ⟨g, -, al⟩ := h
  have : Hash.seeded A g = A := by unfold Hash.seeded; congr; exact funext fun c => nameless _ _ _
  have := this ▸ alike_gives A ask trips even here al x
  simpa [graph, gives, take] using this

/-- **A lookup finds a stored kernel exactly where one that is the same is stored,** and what it finds is the same. The key has to be one for
kernels that are the same, and may be one for others too. -/
theorem lookup_right {W : Type} [DecidableEq W] {key : List Stored → W} {near : Node → Node → Bool}
    (one : ∀ D E, Same D E → key E = key D) (yes : ∀ g r s t, Alike g r s t → near s t) (T : List (List Stored)) (D : List Stored) :
    (∀ E, lookup key near T D = some E → E ∈ T ∧ Same D E) ∧
      ((lookup key near T D).isSome ↔ ∃ E ∈ T, Same D E) := by
  have right E : (walk near (graph D) (graph E) []).any (·.2 = 1) ↔ Same D E := by
    simp only [List.any_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨m, r⟩, h, rfl⟩
      obtain ⟨-, one, al⟩ := walk_sound _ _ _ _ h
      obtain ⟨g, of⟩ := names_one (one ⟨.nil, .nil⟩)
      exact ⟨g, g.injective, al g of⟩
    · rintro ⟨g, inj, al⟩
      obtain ⟨m, h, -⟩ := walk_complete inj (yes g) al [] (by simp [Names.Of])
      exact ⟨_, h, rfl⟩
  constructor
  · intro E h
    exact ⟨(List.mem_filter.1 (List.mem_of_find?_eq_some h)).1, (right E).1 (by simpa using List.find?_some h)⟩
  · rw [lookup, List.find?_isSome]
    constructor
    · rintro ⟨E, hE, h⟩; exact ⟨E, (List.mem_filter.1 hE).1, (right E).1 h⟩
    · rintro ⟨E, hE, h⟩; exact ⟨E, List.mem_filter.2 ⟨hE, by simpa using one D E h⟩, (right E).2 h⟩

/-- **The key of a kernel** in the store `T`, and the store with it: that of the stored body that is the same, or a new entry. A key is a
fingerprint and an exact hash of the stored body, not of the kernel that was looked up. -/
def enter {W X : Type} [DecidableEq W] (key : List Stored → W) (exact : List Stored → X) (near : Node → Node → Bool) (T : List (List Stored))
    (D : List Stored) : (W × X) × List (List Stored) :=
  match lookup key near T D with
  | some E => ((key E, exact E), T)
  | none => ((key D, exact D), T ++ [D])

/-- **The keys of a store.** Where no two of its bodies are the same: a kernel that is the same as a stored one gets the key of that one,
and nothing is stored. Any other kernel is stored under its own key. Again no two bodies are the same, and two of them have one key only
if they are one body. -/
theorem enter_right {W X : Type} [DecidableEq W] {key : List Stored → W} {exact : List Stored → X} {near : Node → Node → Bool}
    (one : ∀ D E, Same D E → key E = key D) (yes : ∀ g r s t, Alike g r s t → near s t) (inj : exact.Injective)
    {T : List (List Stored)} (apart : T.Pairwise fun E F => ¬ Same E F) (D : List Stored) :
    (∀ E ∈ T, Same D E → enter key exact near T D = ((key E, exact E), T)) ∧
      ((∀ E ∈ T, ¬ Same D E) → enter key exact near T D = ((key D, exact D), T ++ [D])) ∧
      (enter key exact near T D).2.Pairwise (fun E F => ¬ Same E F) ∧
      ∀ E F, (key E, exact E) = (key F, exact F) → E = F := by
  obtain ⟨sound, finds⟩ := lookup_right one yes T D
  have none_ (no : ∀ E ∈ T, ¬ Same D E) : lookup key near T D = none :=
    Option.not_isSome_iff_eq_none.1 fun h => let ⟨E, hE, h⟩ := finds.1 h; no E hE h
  refine ⟨fun E hE h => ?_, fun no => by rw [enter, none_ no], ?_, fun E F h => inj (Prod.mk.inj h).2⟩
  · obtain ⟨F, hF⟩ := Option.isSome_iff_exists.1 (finds.2 ⟨E, hE, h⟩)
    obtain ⟨mem, h'⟩ := sound F hF
    have : Std.Symm fun E F => ¬ Same E F := ⟨fun _ _ no h => no (same_symm h)⟩
    have : E = F := by_contra fun ne => apart.forall hE mem ne (same_trans (same_symm h) h')
    rw [enter, hF, this]
  · unfold enter
    split
    · exact apart
    · next no =>
      refine List.pairwise_append.2 ⟨apart, List.pairwise_singleton .., fun E hE F hF h => ?_⟩
      obtain rfl := List.mem_singleton.1 hF
      exact absurd (finds.2 ⟨E, hE, same_symm h⟩) (by simp [no])

end NormalForm.Core.Walk
