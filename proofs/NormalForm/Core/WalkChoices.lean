import NormalForm.Core.HashTests
import NormalForm.Core.Walk

/-!
# A choice on a loaded value, in the walk and in a written body

A graph of `Core/Walk` holds a choice as it stands: a node with the two sides of its test and its two arms, in order. The walk is the one
that is there. New is what such a node says in a run, and the step that writes an operation outside of a choice, on the graph of a value.
-/

namespace NormalForm.Core.Walk
open Hash (Model Compare Run)

/-! ### What a graph with choices says -/

/-- `x is y ? yes : no` -/
def choice (whole : Bool) (is : Compare) (x y yes no : Node) : Node := .apply (.choose whole is) 0 [x, y, yes, no]
/-- The hash and the number of a value side by side are a model. -/
def pair {V : Type} [AddCommGroup V] [Module ℚ V] (R : Run V) : Model (V × ℚ) :=
  let A := R.hashes; let B := Hash.exact R.whole; let both {a b : V × ℚ} (h : a.1 = b.1) (h' : a.2 = b.2) : a = b := Prod.ext h h'
  { load := fun c => (A.load c, B.load c), one := (A.one, B.one), times := fun x y => (A.times x.1 y.1, B.times x.2 y.2)
    join := fun x y => (A.join x.1 y.1, B.join x.2 y.2), over := fun x y => (A.over x.1 y.1, B.over x.2 y.2)
    call := fun f x => (A.call f x.1, B.call f x.2)
    times_comm := fun _ _ => both (A.times_comm ..) (B.times_comm ..)
    times_assoc := fun _ _ _ => both (A.times_assoc ..) (B.times_assoc ..)
    times_scale := fun _ _ _ => both (A.times_scale ..) (B.times_scale ..), times_one := fun _ => both (A.times_one _) (B.times_one _)
    join_comm := fun _ _ => both (A.join_comm ..) (B.join_comm ..)
    join_assoc := fun _ _ _ => both (A.join_assoc ..) (B.join_assoc ..), join_self := fun _ => both (A.join_self _) (B.join_self _)
    join_lit := fun _ _ => both (A.join_lit ..) (B.join_lit ..), over_exact := fun _ _ h => both (A.over_exact _ h) (B.over_exact _ h)
    over_lit := fun _ _ h => both (A.over_lit _ _ h) (B.over_lit _ _ h), zero_over := fun _ => both (A.zero_over _) (B.zero_over _)
    call_lit := fun _ _ _ h => both (A.call_lit _ _ _ h) (B.call_lit _ _ _ h) }

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (ask : Bool → Compare → V → V → Bool) (trips : Text → Point → List Point)

/-- An operation, or one of the two arms. -/
def take (op : Op) (c : ℚ) (l : List (List V)) : V := match op, l.map List.sum with
  | .choose w is, [x, y, a, b] => if ask w is x y then a else b
  | _, _ => combine A op c l
/-- `values`, with each test answered where it is met. -/
def gives : Node → Point → List V
  | .cell b p, x => [A.load ⟨b, p.at x⟩]
  | .apply op c l, x => [take A ask op c (l.map (gives · x))]
  | .many q r s, x => (trips r x).flatMap fun y => (gives s y).map (q • ·)
/-- The value of a node that has one. -/
def val (s : Node) (x : Point) : V := (gives A ask trips s x).sum

variable {A ask trips} in
private theorem gives_one (here : ∀ x, trips .here x = [x]) : ∀ s : Node, s.single → ∀ x, gives A ask trips s x = [val A ask trips s x]
  | .cell .., _, _ | .apply .., _, _ => by simp [gives, val]
  | .many q r s, h, x => by
    simp only [Node.single, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [val, gives, h.1, here, List.flatMap_singleton, gives_one here s h.2]; simp
private theorem take_congr (op : Op) (c : ℚ) {l m : List (List V)} (h : List.Forall₂ List.Perm l m) :
    take A ask op c l = take A ask op c m := by
  have : l.map List.sum = m.map List.sum := by induction h with | nil => rfl | cons h _ ih => simp [h.sum_eq, ih]
  unfold take; rw [this, combine_congr A op c h]

/-- **Alike graphs with choices say the same,** whatever answers the tests. -/
theorem alike_gives (here : ∀ x, trips .here x = [x]) {g : Buffer → Buffer} {r : ℚ} {s t : Node} (h : Alike g r s t) :
    ∀ x, (gives (named A g) ask trips s x).Perm ((gives A ask trips t x).map (r • ·)) := by
  induction h with
  | cell b p => intro x; simp [gives, named]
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
    have left (l) : take (named A g) ask op c l = take A ask op c l := by cases op <;> simp only [take] <;> (try split) <;> rfl
    rw [left]
    by_cases st : ∃ w is, op = .choose w is
    · obtain ⟨w, is, rfl⟩ := st
      simp only [Op.free, Bool.false_eq_true, ite_false] at order; subst order
      simp only [ratio] at fit; split at fit <;> cases fit
      rename_i h; rw [one_smul, h.1, List.map_map]
      refine take_congr A ask _ d (List.forall₂_map_left_iff.2 (List.forall₂_map_right_iff.2 (List.forall₂_same.2 fun t ht => ?_)))
      simpa [h.2 t ht] using ih t ht x
    · have plain (c) (l : List (List V)) : take A ask op c l = combine A op c l := by
        unfold take; split <;> [exact absurd ⟨_, _, rfl⟩ st; rfl]
      have right : combine A op d (l.map (gives A ask trips · x)) = combine A op d (k.map fun t => gives A ask trips t.2.2 x) := by
        split at order
        · next free => exact (combine_free A free d (by simpa [Function.comp_def] using order.map (gives A ask trips · x))).symm
        · rw [← order, List.map_map]; rfl
      rw [plain, plain, right]
      exact combine_alike A k _ _ (fun t _ e => by simp [gives_one here _ e]) (fun t ht => ih t ht x) fit
end

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (R : Run V) (trips : Text → Point → List Point)

/-- The run in which a buffer is loaded under its new name. -/
def renamedRun (g : Buffer → Buffer) : Run V :=
  { R with hashes := named R.hashes g, whole := fun c => R.whole ⟨g c.buffer, c.place⟩ }

/-- **A match of two graphs with choices is right in every run.** Each run is a possible row (`one_row`). With symbols for the hashes, one
hash is one computation, so the two are equal in every such row. And a choice in a graph says what `Gated.choose` says. -/
theorem walk_choices (here : ∀ x, trips .here x = [x]) :
    (∀ {near : Node → Node → Bool} {s t : Node} {m : Names}, (m, 1) ∈ walk near s t [] → ∀ {g : Buffer → Buffer}, m.Of g → ∀ x,
      (gives (pair (renamedRun R g)) R.answer trips s x).Perm (gives (pair R) R.answer trips t x)) ∧
    ∀ (w is) (s : Fin 4 → Node) (t : Fin 4 → Hash.Gated) (x), (∀ i, R.value (t i) = val (pair R) R.answer trips (s i) x) →
      gives (pair R) R.answer trips (choice w is (s 0) (s 1) (s 2) (s 3)) x = [R.value (.choose w is (t 0) (t 1) (t 2) (t 3))] := by
  refine ⟨fun found g of x => ?_, fun w is s t x h => ?_⟩
  · have := alike_gives (pair R) R.answer trips here ((walk_sound _ _ _ _ found).2.2 g of) x
    simp only [one_smul, List.map_id'] at this; exact this
  · simp only [choice, gives, take, List.map_cons, List.map_nil, Run.value, h]; rfl
end

/-! ### The step that writes an operation outside of a choice -/

/-- A test: a comparison, of whole numbers or of others, and its two sides. -/
structure Ask where
  (whole : Bool) (is : Compare) (left right : Node)
/-- The test with its two arms. -/
def Ask.choose (t : Ask) (a b : Node) : Node := choice t.whole t.is t.left t.right a b
variable (same : Node → Node → Bool) (sort : List Node → List Node)

/-- The operands that two collections share, as the first has them, and what is left of each. -/
def common : List Node → List Node → List Node × List Node × List Node
  | [], m => ([], [], m)
  | s :: l, m => match (picks m).find? fun p => same s p.1 with
    | some p => let r := common l p.2; (s :: r.1, r.2)
    | none => let r := common l m; (r.1, s :: r.2.1, r.2.2)
/-- What is left of a collection. One operand is that operand. -/
def rest (op : Op) (c : ℚ) : List Node → Node
  | [x] => if c = 0 ∧ x.single then x else .apply op c [x]
  | l => .apply op c l
/-- Two choices are one operation where their tests are one. -/
def oneTest : Op → List Node → List Node → Bool
  | .choose .., x :: y :: _, x' :: y' :: _ => same x x' && same y y' | .choose .., _, _ => false | _, _, _ => true
/-- **Two arms written as one value,** from the outside in. An operation that both have is written once, and the step goes on in
its operands. Of two collections the shared operands are written once, and it goes on in what is left. Else the choice stands.
`sort` puts a set in its order. -/
def join (t : Ask) : ℕ → Node → Node → Node
  | 0, a, b => t.choose a b
  | n + 1, a, b =>
    let stands := t.choose a b
    if same a b then a else match a, b with
    | .many q .here a, .many p .here b => if q = p ∧ a.single ∧ b.single then .many q .here (join t n a b) else stands
    | .apply op c l, .apply op' d m =>
      if op ≠ op' then stands
      else if op = .sum ∨ op = .product ∨ op = .maximum then
        let k := common same l m; let e := if c = d then c else 0
        if (k.1 ≠ [] ∨ e ≠ 0) ∧ (op = .maximum → k.2.1.any (·.single) ∧ k.2.2.any (·.single)) then
          .apply op e (sort (k.1 ++ [join t n (rest op (c - e) k.2.1) (rest op (d - e) k.2.2)]))
        else stands
      else if oneTest same op l m ∧ c = d ∧ l.length = m.length ∧ l.all (·.single) ∧ m.all (·.single) then .apply op c (List.zipWith (join t n) l m)
      else stands
    | _, _ => stands

/-- The arm to take, of a choice with this very test. -/
def Ask.arm (t : Ask) (v : Bool) : Op → List Node → List Node → Option Node
  | .choose w is, [x, y, _, _], [_, _, a, b] =>
    if w = t.whole ∧ is = t.is ∧ same x t.left ∧ same y t.right ∧ a.single ∧ b.single then some (if v then a else b) else none
  | _, _, _ => none
/-- The value with the test settled. A choice inside a loop asks its test at each trip, so it is left as it is. -/
def Ask.set (t : Ask) (v : Bool) : Node → Node
  | .cell b p => .cell b p
  | .many q r s => if r = .here then .many q r (t.set v s) else .many q r s
  | .apply op c l => let l' := l.map (t.set v ·); (t.arm same v op l l').getD (.apply op c l')

/-- **The step taken to its end:** settle the tests one after the other, and join the arms on the way back. `tidy` does the laws in a
settled arm: a sum in a sum is one sum, 0 times a value is 0, and a collection has its order. -/
def written (tidy : Node → Node) (n : ℕ) : List Ask → Node → Node
  | [], s => s
  | t :: ts, s => join same sort t n (written tidy n ts (tidy (t.set same true s))) (written tidy n ts (tidy (t.set same false s)))
/-- The value in one row: every test settled. -/
def settled (tidy : Node → Node) : List (Ask × Bool) → Node → Node
  | [], s => s
  | (t, v) :: r, s => settled tidy r (tidy (t.set same v s))

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (ask : Bool → Compare → V → V → Bool) (trips : Text → Point → List Point)
local notation "G" => gives A ask trips
local notation "W" => val A ask trips
/-- The answer to the test at a trip. -/
def Ask.holds (t : Ask) (x : Point) : Bool := ask t.whole t.is (W t.left x) (W t.right x)

variable {same sort} (perm : ∀ l, (sort l).Perm l) (here : ∀ x, trips .here x = [x]) (right : ∀ s t, same s t → Alike id 1 s t) (t : Ask) (x : Point)
include here
include right in
private theorem same_gives {s t : Node} (h : same s t) : (G s x).Perm (G t x) := by
  have := alike_gives A ask trips here (right s t h) x
  simp only [one_smul, List.map_id'] at this; exact this

omit here in
theorem common_says (P : Node → Node → Prop) (refl : ∀ s, P s s) (h : ∀ s t, same s t → P s t) : ∀ l m : List Node,
    ((common same l m).1 ++ (common same l m).2.1).Perm l ∧
      ∃ m', m'.Perm m ∧ List.Forall₂ P ((common same l m).1 ++ (common same l m).2.2) m'
  | [], m => ⟨.refl _, m, .refl _, List.forall₂_same.2 fun s _ => refl s⟩
  | s :: l, m => by
    unfold common; split
    · next p found =>
      obtain ⟨one, m', perm, two⟩ := common_says P refl h l p.2
      exact ⟨one.cons s, p.1 :: m', (perm.cons _).trans (picks_perm (List.mem_of_find?_eq_some found)),
        .cons (h _ _ (by simpa using List.find?_some found)) two⟩
    · obtain ⟨one, two⟩ := common_says P refl h l m
      exact ⟨List.perm_middle.trans (one.cons s), two⟩

/-- A collection is the shared operands and what is left. -/
private theorem take_rest {op : Op} (free : op = .sum ∨ op = .product ∨ op = .maximum) (c e : ℚ)
    (k l : List Node) (some_ : op = .maximum → l.any (·.single)) :
    take A ask op c ((k ++ l).map (G · x)) = take A ask op e (k.map (G · x) ++ [[W (rest op (c - e) l) x]]) := by
  have value : W (rest op (c - e) l) x = take A ask op (c - e) (l.map (G · x)) := by
    unfold rest; split <;> [split; skip] <;> try (simp [val, gives]; done)
    next s h =>
    rw [h.1, List.map_singleton, gives_one here s h.2]
    rcases free with rfl | rfl | rfl <;> simp [take, combine, joinAll, A.times_one]
  have times (l : List V) (a : V) : l.foldl A.times a = A.times a (l.foldl A.times A.one) := by
    have := times_append A [a] l; simpa [A.times_one] using this
  rw [value]; rcases free with rfl | rfl | rfl <;> simp only [take, combine, List.map_append, List.flatten_append, List.flatten_singleton]
  · simp only [List.sum_append, List.sum_singleton, sub_smul]; abel
  · rw [times_append, List.foldl_append]; rfl
  · obtain ⟨s, hs, one⟩ := List.any_eq_true.1 (some_ rfl)
    have ne : (l.map (G · x)).flatten ≠ [] := by
      simp only [ne_eq, List.flatten_eq_nil_iff, List.mem_map, not_forall]
      exact ⟨_, ⟨s, hs, rfl⟩, by rw [gives_one here s one]; simp⟩
    generalize (l.map (G · x)).flatten = u at ne ⊢
    have assoc (u : List V) (a b : V) : u.foldl A.join (A.join a b) = A.join a (u.foldl A.join b) := by
      induction u generalizing b with | nil => rfl | cons c u ih => simp only [List.foldl_cons, A.join_assoc, ih]
    rcases u with _ | ⟨b, u⟩; · exact absurd rfl ne
    cases (k.map (G · x)).flatten with
    | nil => simp [joinAll]
    | cons a w => simp [joinAll, List.foldl_append, assoc]

include right perm
/-- **The step keeps the meaning,** in every model and with whatever answers: the written value is the arm that the test takes. -/
theorem join_says : ∀ (n : ℕ) (a b : Node), a.single → b.single →
    (join same sort t n a b).single ∧ W (join same sort t n a b) x = if t.holds A ask trips x then W a x else W b x := by
  have stands (a b : Node) : (t.choose a b).single ∧
      W (t.choose a b) x = if t.holds A ask trips x then W a x else W b x :=
    ⟨rfl, by simp only [val, Ask.choose, choice, gives, take, List.map_cons, List.map_nil, List.sum_singleton]; rfl⟩
  intro n; induction n with
  | zero => exact fun a b _ _ => stands a b
  | succ n ih =>
    intro a b ha hb
    unfold join; dsimp only
    split
    · next h => exact ⟨ha, by rw [show W a x = W b x from (same_gives A ask trips here right x h).sum_eq, ite_self]⟩
    split
    · next q a p b _ =>
      split
      · next h =>
        obtain ⟨rfl, one, two⟩ := h
        obtain ⟨s, e⟩ := ih a b one two
        have out (s : Node) : W (.many q .here s) x = q • W s x := by simp [val, gives, here, ← List.smul_sum]
        exact ⟨by simp [Node.single, s], by rw [out, out, out, e]; split <;> rfl⟩
      · exact stands ..
    · next op c l op' d m _ =>
      split; · exact stands ..
      next eq =>
      obtain rfl : op = op' := not_not.1 eq
      have top (c l) : W (.apply op c l) x = take A ask op c (l.map (G · x)) := by simp [val, gives]
      generalize (if c = d then c else 0) = e
      split
      · next free =>
        split
        · next h =>
          refine ⟨rfl, ?_⟩
          obtain ⟨one, m', back, two⟩ := common_says (same := same) (fun s t => (G s x).Perm (G t x)) (fun _ => .refl _)
            (fun s t e => same_gives A ask trips here right x e) l m
          generalize common same l m = k at *
          have sr (c l) : (rest op c l).single := by unfold rest; split <;> [split; skip] <;> simp_all [Node.single]
          obtain ⟨s, arms⟩ := ih _ _ (sr (c - e) k.2.1) (sr (d - e) k.2.2)
          have flat (c l) : take A ask op c l = combine A op c l := by rcases free with rfl | rfl | rfl <;> rfl
          have move (c) {l m : List Node} (p : l.Perm m) : take A ask op c (l.map (G · x)) = take A ask op c (m.map (G · x)) := by
            rw [flat, flat]; exact combine_free A (by rcases free with rfl | rfl | rfl <;> rfl) c (p.map _)
          rw [top, top, top, move e (perm _), List.map_append, List.map_singleton, gives_one here _ s, arms, ← move c one, ← move d back,
            ← take_congr A ask op d (List.forall₂_map_left_iff.2 (List.forall₂_map_right_iff.2 two)),
            take_rest A ask trips here x free c _ _ _ fun o => (h.2 o).1, take_rest A ask trips here x free d _ _ _ fun o => (h.2 o).2]
          split <;> rfl
        · exact stands ..
      · split
        · next h =>
          refine ⟨rfl, ?_⟩
          obtain ⟨-, rfl, len, one, two⟩ := h
          rw [top, top, top]
          have (l m : List Node) (len : l.length = m.length) (one : l.all (·.single)) (two : m.all (·.single)) :
              (List.zipWith (join same sort t n) l m).map (G · x) = if t.holds A ask trips x then l.map (G · x) else m.map (G · x) := by
            induction l generalizing m with
            | nil => cases m <;> simp_all
            | cons a l more =>
              rcases m with _ | ⟨b, m⟩; · simp at len
              simp only [List.all_cons, Bool.and_eq_true] at one two
              obtain ⟨s, e⟩ := ih a b one.1 two.1
              simp only [List.zipWith_cons_cons, List.map_cons, more m (by simpa using len) one.2 two.2, gives_one here _ s, e,
                gives_one here a one.1, gives_one here b two.1]
              split <;> rfl
          rw [this l m len one two]; split <;> rfl
        · exact stands ..
    · exact stands ..

omit here right perm in
theorem set_single (t : Ask) (v : Bool) : ∀ s : Node, (t.set same v s).single = s.single
  | .cell .. => by rw [Ask.set]
  | .many q r s => by rw [Ask.set]; split <;> simp [Node.single, set_single t v s]
  | .apply op c l => by
    rw [Ask.set]; dsimp only; generalize l.map (t.set same v ·) = l'; cases e : t.arm same v op l l' with
    | none => rfl
    | some u => unfold Ask.arm at e; split at e <;> [split at e; skip] <;> cases e; cases v <;> simp_all [Node.single]
omit perm in
private theorem set_says : ∀ s : Node, G (t.set same (t.holds A ask trips x) s) x = G s x
  | .cell b p => by rw [Ask.set]
  | .many q r s => by
    rw [Ask.set]; split
    · next h => subst h; simp [gives, here, set_says s]
    · rfl
  | .apply op c l => by
    have all : (l.map (t.set same (t.holds A ask trips x) ·)).map (G · x) = l.map (G · x) := by
      rw [List.map_map]; exact List.map_congr_left fun s _ => set_says s
    rw [Ask.set]; dsimp only
    generalize l.map (t.set same _ ·) = l' at all ⊢
    cases e : t.arm same (t.holds A ask trips x) op l l' with
    | none => simp only [Option.getD_none, gives, all]
    | some u =>
      unfold Ask.arm at e; split at e <;> [skip; cases e]
      split at e <;> cases e
      next p q _ _ _ _ a b h =>
      obtain ⟨rfl, rfl, sx, sy, one, two⟩ := h
      simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at all
      have hx := (same_gives A ask trips here right x sx).sum_eq; have hy := (same_gives A ask trips here right x sy).sum_eq
      have test : t.holds A ask trips x = ask t.whole t.is (G p x).sum (G q x).sum := by rw [hx, hy]; rfl
      simp only [Option.getD_some, gives, take, List.map_cons, List.map_nil, ← test, ← all.2.2.1, ← all.2.2.2]
      split <;> simp [gives_one here _ one, gives_one here _ two]

/-- **What is written says what the value says,** in every model, at every trip and with whatever answers. `tidy` has to keep both. -/
theorem written_says {tidy : Node → Node} (keeps : ∀ s, s.single → (tidy s).single ∧ W (tidy s) x = W s x) (n : ℕ) :
    ∀ (ts : List Ask) (s : Node), s.single → (written same sort tidy n ts s).single ∧
      W (written same sort tidy n ts s) x = W s x
  | [], s, one => ⟨one, rfl⟩
  | t :: ts, s, one => by
    have k v := keeps (t.set same v s) ((set_single t v s).trans one)
    have ih v := written_says keeps n ts _ (k v).1
    obtain ⟨one', e⟩ := join_says A ask trips perm here right t x n _ _ (ih true).1 (ih false).1
    refine ⟨one', e.trans ?_⟩
    have arm (v) (h : t.holds A ask trips x = v) : W (written same sort tidy n ts (tidy (t.set same v s))) x = W s x := by
      rw [(ih v).2, (k v).2, val, ← h, set_says A ask trips here right t x s]; rfl
    split
    exacts [arm _ ‹_›, arm _ (Bool.eq_false_iff.2 ‹_›)]
end

variable {same sort} in
/-- **One body.** Two values that are written alike in every row are written alike, wherever their choices stood. -/
theorem one_written {tidy : Node → Node} {n : ℕ} : ∀ {ts : List Ask} {s u : Node},
    (∀ r : List (Ask × Bool), r.map (·.1) = ts → settled same tidy r s = settled same tidy r u) →
    written same sort tidy n ts s = written same sort tidy n ts u
  | [], s, u, h => h [] rfl
  | t :: ts, s, u, h => by
    unfold written
    rw [one_written fun r e => h ((t, true) :: r) (by simp [e]), one_written fun r e => h ((t, false) :: r) (by simp [e])]
end NormalForm.Core.Walk
