import NormalForm.Core.HashLimits
import NormalForm.Core.NestedFinds

/-!
# Two kernels compared by a walk

A fingerprint proposes and a walk decides. The walk goes through two kernels at once, from what they store, and matches the names of
their buffers on the way. Their loops are in their one form, so a range and an index are compared as they are written.
-/

namespace NormalForm.Core.Walk
open Hash (Model symbols)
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

inductive Op | sum | product | maximum | divide | call (f : Function) | store | kernel
  deriving DecidableEq
/-- The operands have no order. -/
def Op.free : Op → Bool | .sum | .product | .maximum | .kernel => true | _ => false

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
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (trips : Text → Point → List Point)

/-- The maximum of values. -/
def joinAll : List V → V | [] => 0 | a :: l => l.foldl A.join a
/-- An operation on the values of its operands. -/
def combine (op : Op) (c : ℚ) (l : List (List V)) : V := match op with
  | .sum | .kernel => l.flatten.sum + c • A.one
  | .product => l.flatten.foldl A.times A.one
  | .maximum => joinAll A l.flatten
  | .divide | .store => if l.map List.length = [1, 1] then A.over ((l.map List.sum).getD 0 0) ((l.map List.sum).getD 1 0) else 0
  | .call f => if l.map List.length = [1] then A.call f ((l.map List.sum).getD 0 0) else 0
mutual
/-- The values of an operand at a trip, one for each trip of its own loops. With fewer `trips` it is a shrunk fingerprint. -/
def values : Node → Point → List V
  | .cell b p, x => [A.load ⟨b, p.at x⟩]
  | .apply op c l, x => [combine A op c (allValues l x)]
  | .many q r s, x => (trips r x).flatMap fun y => (values s y).map (q • ·)
def allValues : List Node → Point → List (List V)
  | [], _ => []
  | s :: l, x => values s x :: allValues l x
end
end

/-! ### Alike -/

/-- By what multiple the left node is the right one, from the multiples of its operands, or none. A sum has one multiple. That of a
product is the product over its factors, since the laws take a number out of a factor. -/
def ratio (op : Op) (c d : ℚ) (k : List (ℚ × Node × Node)) : Option ℚ := match op with
  | .sum => let r := (k.head?.map (·.1)).getD (if c = d then 1 else c / d); if c = r * d ∧ ∀ t ∈ k, t.1 = r then some r else none
  | .product => if c = d ∧ ∀ t ∈ k, t.1 = 1 ∨ t.2.1.single then some (k.map (·.1)).prod else none
  | _ => if c = d ∧ ∀ t ∈ k, t.1 = 1 then some 1 else none

/-- **Alike:** with its buffers renamed by `g`, the left graph is `r` times the right one, but for the order of operands. -/
inductive Alike (g : Buffer → Buffer) : ℚ → Node → Node → Prop
  | cell (b p) : Alike g 1 (.cell b p) (.cell (g b) p)
  | many {q p u r s t} : p ≠ 0 → Alike g u s t → Alike g (q * u / p) (.many q r s) (.many p r t)
  | apply {op c d r} (k : List (ℚ × Node × Node)) {l} : (∀ t ∈ k, Alike g t.1 t.2.1 t.2.2) → ratio op c d k = some r →
      (if op.free then (k.map (·.2.2)).Perm l else k.map (·.2.2) = l) → Alike g r (.apply op c (k.map (·.2.1))) (.apply op d l)

/-! ### The walk -/

abbrev Names := List (Buffer × Buffer)
/-- Two buffers are matched, or were matched already. No buffer is in two matches. -/
def meet (m : Names) (b c : Buffer) : Option Names :=
  if (b, c) ∈ m then some m else if b ∉ m.map (·.1) ∧ c ∉ m.map (·.2) then some ((b, c) :: m) else none
def picks : List Node → List (Node × List Node)
  | [] => []
  | t :: l => (t, l) :: (picks l).map fun p => (p.1, t :: p.2)
/-- The operands to pair with the next one: any where they have no order, else the first. -/
def choices (free : Bool) (l : List Node) : List (Node × List Node) := if free then picks l else (picks l).take 1

mutual
/-- **The walk:** all matchings of the names, each with its multiple. It searches over the pairs of operands that `near` lets through,
and over nothing else. The names follow from the pairs. -/
def walk (near : Node → Node → Bool) : Node → Node → Names → List (Names × ℚ)
  | .cell b p, .cell c q, m => if p = q then (meet m b c).toList.map (·, 1) else []
  | .apply op c l, .apply op' d l', m =>
      if op = op' then (walkAll near l op.free l' m).filterMap fun p => (ratio op c d p.2).map (p.1, ·) else []
  | .many q r s, .many p r' t, m => if r = r' ∧ p ≠ 0 then (walk near s t m).map fun u => (u.1, q * u.2 / p) else []
  | _, _, _ => []
def walkAll (near : Node → Node → Bool) : List Node → Bool → List Node → Names → List (Names × List (ℚ × Node × Node))
  | [], _, l', m => if l'.isEmpty then [(m, [])] else []
  | s :: l, free, l', m => ((choices free l').filter fun p => near s p.1).flatMap fun p => (walk near s p.1 m).flatMap fun u =>
      (walkAll near l free p.2 u.1).map fun v => (v.1, (u.2, s, p.1) :: v.2)
end

/-! ### What the walk says is right -/

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (trips : Text → Point → List Point)

/-- The model in which a buffer is loaded under its new name. -/
def named (g : Buffer → Buffer) : Model V := { A with load := fun c => A.load ⟨g c.buffer, c.place⟩ }

private theorem times_perm {l m : List V} (h : l.Perm m) : l.foldl A.times A.one = m.foldl A.times A.one :=
  have : RightCommutative A.times := ⟨fun a b c => by rw [A.times_assoc, A.times_comm b, ← A.times_assoc]⟩
  h.foldl_eq _
private theorem times_append (l m : List V) :
    (l ++ m).foldl A.times A.one = A.times (l.foldl A.times A.one) (m.foldl A.times A.one) := by
  rw [List.foldl_append]
  generalize l.foldl A.times A.one = a
  induction m using List.reverseRecOn with
  | nil => rw [List.foldl_nil, List.foldl_nil, A.times_comm, A.times_one]
  | append_singleton m b ih => simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, ih, A.times_assoc]
private theorem join_perm {l m : List V} (h : l.Perm m) : joinAll A l = joinAll A m := by
  have : RightCommutative A.join := ⟨fun a b c => by rw [A.join_assoc, A.join_comm b, ← A.join_assoc]⟩
  induction h with
  | nil => rfl
  | cons a h _ => exact h.foldl_eq _
  | swap a b l => simp only [joinAll, List.foldl_cons, A.join_comm]
  | trans _ _ h k => exact h.trans k

private theorem combine_congr (op : Op) (c : ℚ) {l m : List (List V)} (h : List.Forall₂ List.Perm l m) :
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
private theorem combine_free {op : Op} (free : op.free) (c : ℚ) {l m : List (List V)} (h : l.Perm m) :
    combine A op c l = combine A op c m := by
  cases op <;> simp only [Op.free, Bool.false_eq_true] at free <;> simp only [combine, h.flatten.sum_eq, times_perm A h.flatten]
  exact join_perm A h.flatten

private theorem allValues_map (l : List Node) (x : Point) : allValues A trips l x = l.map (values A trips · x) := by
  induction l <;> simp_all [allValues]

private theorem single_length (here : ∀ x, trips .here x = [x]) : ∀ s : Node, s.single → ∀ x, (values A trips s x).length = 1
  | .cell .., _, _ | .apply .., _, _ => by simp [values]
  | .many q r s, h, x => by
    simp only [Node.single, Bool.and_eq_true, decide_eq_true_eq] at h
    simp [values, h.1, here, single_length here s h.2]

/-- **Alike graphs say the same,** in every model and on whatever trips are kept. So two alike kernels have one fingerprint, shrunk or
not, where a load reads no name. -/
theorem alike_values (here : ∀ x, trips .here x = [x]) {g : Buffer → Buffer} {r : ℚ} {s t : Node} (h : Alike g r s t) :
    ∀ x, (values (named A g) trips s x).Perm ((values A trips t x).map (r • ·)) := by
  induction h with
  | cell b p => intro x; simp [values, named]
  | @many q p u R s t ne _ ih =>
    intro x
    simp only [values, List.map_flatMap, List.map_map]
    refine List.Perm.flatMap_left _ fun y _ => ((ih y).map _).trans (.of_eq ?_)
    rw [List.map_map]; refine List.map_congr_left fun v _ => ?_
    simp only [Function.comp, smul_smul]; rw [div_mul_cancel₀ _ ne]
  | @apply op c d r k l al fit order ih =>
    intro x
    simp only [values, List.map_cons, List.map_nil, allValues_map, List.map_map]
    refine .of_eq (congrArg (fun v => [v]) ?_)
    have right : combine A op d (l.map (values A trips · x)) = combine A op d (k.map fun t => values A trips t.2.2 x) := by
      split at order
      · next free => exact (combine_free A free d (by simpa [Function.comp_def] using order.map (values A trips · x))).symm
      · rw [← order, List.map_map]; rfl
    have left (c : ℚ) (l) : combine (named A g) op c l = combine A op c l := by cases op <;> rfl
    rw [right, left]
    have plain (h : c = d ∧ ∀ t ∈ k, t.1 = 1) : combine A op c (k.map ((values (named A g) trips · x) ∘ (·.2.1))) =
        (1 : ℚ) • combine A op d (k.map fun t => values A trips t.2.2 x) := by
      rw [one_smul, h.1]
      refine combine_congr A op d (List.forall₂_map_left_iff.2 (List.forall₂_map_right_iff.2 (List.forall₂_same.2 fun t ht => ?_)))
      simpa [h.2 t ht] using ih t ht x
    have others (no : op ≠ .sum) (no' : op ≠ .product) : combine A op c (k.map ((values (named A g) trips · x) ∘ (·.2.1))) =
        r • combine A op d (k.map fun t => values A trips t.2.2 x) := by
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
      clear al e fit order right plain others
      induction k with
      | nil => simp
      | cons t k more =>
        have := (ih t (by simp) x).sum_eq
        rw [h t (by simp), ← List.smul_sum] at this
        simp only [List.map_cons, List.flatten_cons, List.sum_append, smul_add, Function.comp, this]
        exact congrArg _ (more (fun t ht => ih t (by simp [ht])) fun t ht => h t (by simp [ht]))
    case product =>
      simp only [ratio] at fit; split at fit <;> cases fit
      rename_i h; obtain ⟨-, h⟩ := h
      simp only [combine]
      clear al order right plain others
      induction k with
      | nil => simp
      | cons t k more =>
        have rest := more (fun t ht => ih t (by simp [ht])) fun t ht => h t (by simp [ht])
        have first : (values (named A g) trips t.2.1 x).foldl A.times A.one = t.1 • (values A trips t.2.2 x).foldl A.times A.one := by
          have now := ih t (by simp) x
          rcases h t (by simp) with e | e
          · rw [times_perm A now, e]; simp
          · have len := single_length (named A g) trips here _ e x
            obtain ⟨v, hv⟩ := List.length_eq_one_iff.1 ((List.length_map _).symm.trans (now.length_eq.symm.trans len))
            rw [times_perm A now, hv]; simp [A.times_one]
        simp only [List.map_cons, List.flatten_cons, times_append, List.prod_cons, Function.comp_def] at rest ⊢
        rw [first, rest, A.times_scale, A.times_comm, A.times_scale, smul_smul, A.times_comm]
    all_goals exact others (by simp) (by simp)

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
private theorem picks_perm : ∀ {l : List Node} {p}, p ∈ picks l → (p.1 :: p.2).Perm l
  | t :: l, p, h => by
    rcases List.mem_cons.1 h with rfl | h; · rfl
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 h
    exact (List.Perm.swap ..).trans ((picks_perm hq).cons t)
private theorem picks_finds {t : Node} : ∀ {l l' : List Node}, (t :: l).Perm l' → ∃ rest, (t, rest) ∈ picks l' ∧ l.Perm rest := fun {l l'} h => by
  obtain ⟨a, b, rfl⟩ := List.append_of_mem (h.mem_iff.1 List.mem_cons_self)
  refine ⟨a ++ b, ?_, (h.trans List.perm_middle).cons_inv⟩
  clear h; induction a <;> simp_all [picks]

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
private theorem walkAll_sound : ∀ (l : List Node) (free : Bool) (l' : List Node) (m : Names), ∀ u ∈ walkAll near l free l' m,
    m ⊆ u.1 ∧ (m.One → u.1.One) ∧ u.2.map (·.2.1) = l ∧ (if free then (u.2.map (·.2.2)).Perm l' else u.2.map (·.2.2) = l') ∧
      ∀ g, u.1.Of g → ∀ t ∈ u.2, Alike g t.1 t.2.1 t.2.2
  | [], free, l', m, u, h => by
    cases l' <;> simp [walkAll] at h
    subst h; simp
  | s :: l, free, l', m, u, h => by
    simp only [walkAll, List.mem_flatMap, List.mem_map, List.mem_filter] at h
    obtain ⟨⟨t, rest⟩, ⟨pick, -⟩, v, hv, w, hw, rfl⟩ := h
    obtain ⟨sub, one, al⟩ := walk_sound s t m v hv
    obtain ⟨sub', one', left, order, al'⟩ := walkAll_sound l free rest v.1 w hw
    refine ⟨sub.trans sub', one' ∘ one, by simp [left], ?_, fun g of => List.forall_mem_cons.2 ⟨al g fun p hp => of p (sub' hp), al' g of⟩⟩
    cases free
    · cases l' <;> simp_all [choices, picks]
    · exact (List.Perm.cons t order).trans (picks_perm pick)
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
    suffices ∃ m' : Names, (m', k) ∈ walkAll near (k.map (·.2.1)) op.free l m ∧ m'.Of g by
      obtain ⟨m', h, of'⟩ := this
      exact ⟨m', by simp only [walk, ite_true]; exact List.mem_filterMap.2 ⟨_, h, by rw [fit]; rfl⟩, of'⟩
    clear fit
    generalize op.free = free at order ⊢
    induction k generalizing l m with
    | nil => exact ⟨m, by cases free <;> simp_all [walkAll], of⟩
    | cons t k more =>
      obtain ⟨rest, pick, order'⟩ : ∃ rest, (t.2.2, rest) ∈ choices free l ∧
          (if free then (k.map (·.2.2)).Perm rest else k.map (·.2.2) = rest) := by
        cases free
        · exact ⟨_, by simp only [Bool.false_eq_true, ite_false] at order; subst order; simp [choices, picks], rfl⟩
        · exact picks_finds order
      obtain ⟨m₁, h₁, of₁⟩ := ih t (by simp) m of
      obtain ⟨m₂, h₂, of₂⟩ := more (fun t ht => al t (by simp [ht])) (fun t ht => ih t (by simp [ht])) m₁ of₁ order'
      refine ⟨m₂, ?_, of₂⟩
      simp only [List.map_cons, walkAll, List.mem_flatMap, List.mem_map, List.mem_filter]
      exact ⟨(t.2.2, rest), ⟨pick, yes _ _ _ (al t (by simp))⟩, (m₁, t.1), h₁, (m₂, k), h₂, rfl⟩

/-! ### Kernels -/

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V)

/-- The values of groups of trees, each group with its multiple. -/
private def spread (other : ℚ) : List ℚ → List (List Tree) → List (List V)
  | _, [] => []
  | q, l :: rest => l.map (fun t => q.headD other • A.hash (term t)) :: spread other q.tail rest
private theorem spread_one (l : List (List Tree)) : spread A 1 [] l = l.map (·.map fun t => A.hash (term t)) := by
  induction l <;> simp_all [spread]

mutual
/-- At a trip the graph of an expression says what its term says. -/
private theorem body_values : ∀ {n : ℕ} (b : Body n) (x : Trip n), values A Text.trips (ofBody b) ⟨n, x⟩ = [A.hash (term (b.at x))]
  | _, .cell b l, x => by simp [ofBody, values, Text.at, Body.at, term, Model.hash, Model.eval]
  | _, .apply h g, x => by
    have flat (l : List (List Tree)) : (l.map (·.map term)).flatten.map A.hash = (l.map (·.map fun t => A.hash (term t))).flatten := by
      simp [List.map_flatten, Function.comp_def]
    rcases h with ⟨q, c⟩ | _ | _ | _ | f <;> simp only [ofBody, values, Body.at] <;> congr 1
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
    List.Forall₂ List.Perm (allValues A Text.trips (ofGroups other q g) ⟨n, x⟩) (spread A other q (g.at x))
  | _, _, .none, _ => .nil
  | _, q, .more l rest, x => .cons (by rw [loops_values]; exact ((Terms.sortBy_perm _ _).map _).symm) (groups_values other q.tail rest x)
private theorem loops_values : ∀ {n : ℕ} (q : ℚ) (l : Loops n) (x : Trip n),
    values A Text.trips (ofLoops q l) ⟨n, x⟩ = (l.at x).map fun t => q • A.hash (term t)
  | _, q, .one b, x => by simp [ofLoops, values, Text.trips, Loops.at, body_values b x]
  | n, q, .loop c l, x => by simp [ofLoops, values, Text.trips, Loops.at, List.flatMap_map, List.map_flatMap, loops_values q l]
end

/-- What a store says: each cell with its value. -/
private def stores : Node → List (Cell × V)
  | .many _ r (.apply _ _ [.cell b p, s]) => (r.trips ⟨0, ()⟩).flatMap fun y => (values A Text.trips s y).map (⟨b, p.at y⟩, ·)
  | _ => []
private theorem stores_entries (N : Stored) : stores A (ofStored N) = N.entries.map fun e => (e.1, A.hash (term e.2)) := by
  simp [stores, ofStored, Text.trips, Text.at, Stored.entries, Stored.entry, body_values, List.flatMap_map, Function.comp_def]
  exact List.map_eq_flatMap.symm
private theorem stores_alike {g : Buffer → Buffer} {N : Stored} {t : Node} (h : Alike g 1 (ofStored N) t) :
    ((stores (named A g) (ofStored N)).map fun e => (⟨g e.1.buffer, e.1.place⟩, e.2)).Perm (stores A t) := by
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
      simp only [Op.free, Bool.false_eq_true, ite_false] at order
      subst order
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
            (alike_values A Text.trips (fun _ => rfl) hb y).map fun v => ((⟨g N.buffer, Text.at (.own N.loops N.extra) y⟩ : Cell), v)

/-- **A renaming for a matching** that matches no buffer twice. A buffer that has no match gets a number past all others. -/
private theorem names_one {m : Names} (one : m.One) : ∃ g : Buffer → Buffer, g.Injective ∧ m.Of g := by
  let top : ℕ := (m.map (·.2)).sum
  have low {b c : ℕ} (h : m.lookup b = some c) : (b, c) ∈ m ∧ c ≤ top := by
    obtain ⟨l, r, rfl, -⟩ := List.lookup_eq_some_iff.1 h
    exact ⟨by simp, List.single_le_sum (fun _ _ => Nat.zero_le _) _ (by simp)⟩
  refine ⟨fun b => (m.lookup b).getD (b + 1 + top : ℕ), fun b b' h => ?_, fun p hp => ?_⟩
  · cases e : m.lookup b <;> cases e' : m.lookup b' <;> simp only [e, e', Option.getD_none, Option.getD_some] at h
    · exact Nat.add_right_cancel (Nat.add_right_cancel h)
    · exact absurd (low e').2 (by rw [← h]; exact Nat.not_le.2 (by omega))
    · exact absurd (low e).2 (by rw [h]; exact Nat.not_le.2 (by omega))
    · subst h; exact congrArg Prod.fst (List.inj_on_of_nodup_map one.2 (low e).1 (low e').1 rfl)
  · cases e : m.lookup p.1 with
    | none => exact absurd (List.lookup_eq_none_iff.1 e p hp) (by simp)
    | some c =>
      simp only [e, Option.getD_some]
      exact congrArg Prod.snd (List.inj_on_of_nodup_map one.1 (low e).1 hp rfl)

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
  refine ⟨names_one (one ⟨.nil, .nil⟩), fun g inj of => ?_⟩
  have al := al g of
  let told (B : Model Meaning) (h : Buffer → Buffer) (T : List (Cell × Tree)) := T.map fun e => ((⟨h e.1.buffer, e.1.place⟩ : Cell), B.hash (term e.2))
  -- What the nests store is what the tables hold.
  have read {T : List (Cell × Tree)} {D : List Stored} (h : (nested ways).read T = some D) (B : Model Meaning) (g : Buffer → Buffer) :
      (told B g T).Perm (D.flatMap fun N => (stores B (ofStored N)).map fun e => (⟨g e.1.buffer, e.1.place⟩, e.2)) := by
    rw [← (nested ways).sound h]
    refine ((Terms.sortBy_perm _ _).map _).trans (.of_eq ?_)
    simp only [List.map_flatMap, stores_entries, List.map_map, Function.comp_def]
  have nests : (D.flatMap fun N => (stores (named symbols g) (ofStored N)).map fun e => ((⟨g e.1.buffer, e.1.place⟩ : Cell), e.2)).Perm
      (E.flatMap fun N => (stores symbols (ofStored N)).map fun e => (⟨e.1.buffer, e.1.place⟩, e.2)) := by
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
      simp only [Op.free, ite_true] at order
      rw [← List.flatMap_map (f := ofStored) (l := D) (g := fun s => (stores (named symbols g) s).map _),
        ← List.flatMap_map (f := ofStored) (l := E) (g := fun s => (stores symbols s).map _), left, right]
      refine .trans ?_ (order.flatMap_right _)
      rw [List.flatMap_map, List.flatMap_map]
      refine .flatMap_left _ fun t ht => ?_
      obtain ⟨N, -, hN⟩ := List.mem_map.1 (left ▸ List.mem_map_of_mem ht : t.2.1 ∈ D.map ofStored)
      have := al t ht
      rw [ones.2 t ht, ← hN] at this
      simpa [← hN] using stores_alike symbols this
  have both : ((table (Hash.renameKernel g K)).map fun e => (e.1, symbols.hash (term e.2))).Perm
      ((table L).map fun e => (e.1, symbols.hash (term e.2))) := by
    have one := Hash.fingerprint_renamed symbols K (fun c v => ({(c, v)} : Multiset (Cell × Meaning))) inj
    rw [fingerprint_table, fingerprint_table] at one
    have bag {T : List (Cell × Tree)} (f : Cell × Tree → Cell × Meaning) : (T.map fun e => ({f e} : Multiset _)).sum = ↑(T.map f) := by
      induction T with
      | nil => rfl
      | cons e T ih => rw [List.map_cons, List.sum_cons, ih]; rfl
    exact (Multiset.coe_eq_coe.1 ((bag _).symm.trans (one.trans (bag _)))).trans
      ((read hK (named symbols g) g).trans (nests.trans (read hL symbols id).symm))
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
/-- **The lookup:** the bodies under the key of `D`, and the walk against each. -/
def lookup {W : Type} [DecidableEq W] (key : List Stored → W) (near : Node → Node → Bool) (T : List (List Stored)) (D : List Stored) :=
  (T.filter (key · = key D)).find? fun E => (walk near (graph D) (graph E) []).any (·.2 = 1)

/-- **A key where no load reads a name** is one for kernels that are the same, on whatever trips are kept. -/
theorem key_same {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (trips : Text → Point → List Point)
    (here : ∀ x, trips .here x = [x]) (nameless : ∀ b c p, A.load ⟨b, p⟩ = A.load ⟨c, p⟩) {D E : List Stored} (h : Same D E) (x : Point) :
    values A trips (graph D) x = values A trips (graph E) x := by
  obtain ⟨g, -, al⟩ := h
  have : named A g = A := by unfold named; congr; exact funext fun c => nameless _ _ _
  have := this ▸ alike_values A trips here al x
  simpa [graph, values] using this

/-- **A lookup finds a stored kernel exactly where one that is the same is stored,** and what it finds is the same. The key has to be one for
kernels that are the same, and may be one for others too. -/
theorem lookup_right {W : Type} [DecidableEq W] {key : List Stored → W} {near : Node → Node → Bool}
    (one : ∀ D E, Same D E → key E = key D) (yes : ∀ g r s t, Alike g r s t → near s t) (T : List (List Stored)) (D : List Stored) :
    (∀ E, lookup key near T D = some E → E ∈ T ∧ Same D E) ∧ ((lookup key near T D).isSome ↔ ∃ E ∈ T, Same D E) := by
  have right E : (walk near (graph D) (graph E) []).any (·.2 = 1) ↔ Same D E := by
    simp only [List.any_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨m, r⟩, h, rfl⟩
      obtain ⟨-, one, al⟩ := walk_sound _ _ _ _ h
      obtain ⟨g, inj, of⟩ := names_one (one ⟨.nil, .nil⟩)
      exact ⟨g, inj, al g of⟩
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

end NormalForm.Core.Walk
