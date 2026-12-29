import Mathlib.Data.Fin.VecNotation
import NormalForm.Core.Hash

/-!
# A fingerprint of a kernel with tests on loaded values

One **run** gives every load two things: a hash, and a whole number where a test on whole numbers reads it. Both follow the
computation. So every test in the run has a truth value, and the run takes one side of each choice. Below it is proved that the
truth values of a run are always possible together, and that kernels which are one computation agree in every run.
-/

namespace NormalForm.Core.Hash

inductive Compare | less | most | equal
  deriving DecidableEq
/-- `x < y`, `x <= y`, `x == y` on exact numbers. `x > y` is read as `y < x`, and `x != y` as `x == y` with the sides swapped. -/
def Compare.on : Compare → ℚ → ℚ → Bool
  | .less, x, y => x < y
  | .most, x, y => x ≤ y
  | .equal, x, y => x = y

/-- A term in which a test on what it computes picks a side. -/
inductive Gated
  | plain (t : Term)
  /-- An expression over parts that are such terms. -/
  | apply {n : ℕ} (e : Expr (Fin n)) (parts : Fin n → Gated)
  /-- `x is y ? yes : no`. With `whole` both sides are computed from whole numbers alone. -/
  | choose (whole : Bool) (is : Compare) (x y yes no : Gated)

/-- **A row:** the truth value of every test, by what stands on its two sides. -/
abbrev Truth := Bool → Compare → Term → Term → Bool

/-- What the term is in a row: a term of the opset. The sides of a test may hold tests of their own. -/
def Gated.at (r : Truth) : Gated → Term
  | .plain t => t
  | .apply e parts => fill (fun i => (parts i).at r) e
  | .choose w is x y a b => if r w is (x.at r) (y.at r) then a.at r else b.at r

/-- **Plain numbers have the laws.** So a computed value has one number however it is spelled. Nothing is rounded. -/
def exact (s : Cell → ℤ) : Model ℚ :=
  { load c := s c, one := 1, times := (· * ·), join := max, over := (· / ·), call f x := (f.value x).getD 0
    times_comm := mul_comm, times_assoc := mul_assoc, times_scale q x y := by simp [mul_assoc], times_one := one_mul
    join_comm := max_comm, join_assoc := max_assoc, join_self := max_self, join_lit p q := by simp
    over_exact x q _ := by simp [div_eq_inv_mul], over_lit p q _ := by simp, zero_over := zero_div
    call_lit f p q h := by simp [h] }

/-- **Which rows are possible.** The tests on whole numbers are those of one choice of the loads, among the ones that `may` be:
a mask is 0 or 1. Of other tests it is known that equal sides give one answer, and that `x == y` is `y == x`. Not that `x < y`
fails where `y <= x` holds: with a NaN both fail. -/
def Possible (may : (Cell → ℤ) → Prop) (r : Truth) : Prop :=
  (∃ s, may s ∧ ∀ is a b, r true is a b = is.on ((exact s).hash a) ((exact s).hash b)) ∧
    (∀ is a a' b b', Equal a a' → Equal b b' → r false is a b = r false is a' b') ∧
    ∀ a b, r false .equal a b = r false .equal b a

variable {V : Type} [AddCommGroup V] [Module ℚ V]

/-- What one run draws: the hashes, the whole numbers, and any function that answers the other tests from two hashes. -/
structure Run (V : Type) [AddCommGroup V] [Module ℚ V] where
  hashes : Model V
  whole : Cell → ℤ
  other : Compare → V → V → Bool
  swap u v : other .equal u v = other .equal v u

namespace Run
variable (R : Run V)

/-- The answer to a test, from the hash and the number of each side. -/
def answer (w : Bool) (is : Compare) (x y : V × ℚ) : Bool := if w then is.on x.2 y.2 else R.other is x.1 y.1
/-- **What the run computes:** the hash and the number of every value, side by side. -/
def value : Gated → V × ℚ
  | .plain t => (R.hashes.hash t, (exact R.whole).hash t)
  | .apply e parts => (R.hashes.eval (fun i => (value (parts i)).1) e, (exact R.whole).eval (fun i => (value (parts i)).2) e)
  | .choose w is x y a b => if R.answer w is (value x) (value y) then value a else value b
/-- The row of the run. -/
def row : Truth := fun w is a b => R.answer w is (value R (.plain a)) (value R (.plain b))

/-- **One run is one row,** and it is a possible one. What the run computes is what the kernel without tests of that row gives. -/
theorem one_row {may : (Cell → ℤ) → Prop} (h : may R.whole) : Possible may R.row ∧
    ∀ t : Gated, R.value t = (R.hashes.hash (t.at R.row), (exact R.whole).hash (t.at R.row)) := by
  refine ⟨⟨⟨R.whole, h, fun _ _ _ => rfl⟩, fun is a a' b b' ha hb => ?_, fun a b => R.swap ..⟩, fun t => ?_⟩
  · simp [row, answer, value, R.hashes.one_hash ha, R.hashes.one_hash hb]
  induction t with
  | plain => rfl
  | apply e parts ih => simp only [value, Gated.at, Model.hash, Model.eval_fill] at ih ⊢; simp only [ih]
  | choose w is x y a b hx hy ha hb =>
    have : R.answer w is (R.value x) (R.value y) = R.row w is (x.at R.row) (y.at R.row) := by rw [hx, hy]; rfl
    rw [value, this, Gated.at]; split <;> assumption

variable {W : Type} [AddCommMonoid W] (place : Cell → V → W)
/-- The fingerprint of one run. `T` says what each output cell holds. -/
def print (cells : List Cell) (T : Cell → Gated) : W := (cells.map fun c => place c (R.value (T c)).1).sum
end Run

variable {W : Type} [AddCommMonoid W]

/-- **One computation, one fingerprint.** Two kernels that the laws call equal in every possible row agree in every run. The laws of
a choice are among these: they hold row by row. The fingerprint of a kernel is the list of its runs, and the runs are drawn once
for all kernels. -/
theorem runs_same {may : (Cell → ℤ) → Prop} (runs : List (Run V)) (h : ∀ R ∈ runs, may R.whole) (place : Cell → V → W)
    (cells : List Cell) {T U : Cell → Gated} (same : ∀ r, Possible may r → ∀ c ∈ cells, Equal ((T c).at r) ((U c).at r)) :
    runs.map (·.print place cells T) = runs.map (·.print place cells U) :=
  List.map_congr_left fun R hR => congrArg List.sum <| List.map_congr_left fun c hc => by
    obtain ⟨possible, eq⟩ := R.one_row (h R hR)
    simp only [eq, R.hashes.one_hash (same _ possible c hc)]

/-- **No number of runs is enough for every kernel.** For any list of runs there is a number `n` that no run gives to the cell `c`.
`c < n ? a : b` and `a` agree in all of them, and are two computations: in a row where `c` is `n` the first is `b`. -/
theorem runs_miss (runs : List (Run V)) {a b c : Cell} (ab : a ≠ b) (cb : c ≠ b) : ∃ n : ℤ,
    let t : Gated := .choose true .less (.plain (.leaf c)) (.plain (.lit n)) (.plain (.leaf a)) (.plain (.leaf b))
    (∀ R ∈ runs, R.value t = R.value (.plain (.leaf a))) ∧
      ∃ r, Possible (fun _ => True) r ∧ ¬ Equal (t.at r) (.leaf a) := by
  obtain ⟨n, hn⟩ : ∃ n : ℤ, ∀ R ∈ runs, R.whole c < n := by
    induction runs with
    | nil => exact ⟨0, by simp⟩
    | cons R l ih => obtain ⟨n, h⟩ := ih; exact ⟨max n (R.whole c + 1), by simp +contextual [h]⟩
  refine ⟨n, fun R hR => ?_, ?_⟩
  · simp [Run.value, Run.answer, Compare.on, exact, Model.hash, Model.eval, hn R hR]
  · let s d := if d = b then n + 1 else n
    refine ⟨fun w is a b => if w then is.on ((exact s).hash a) ((exact s).hash b) else false,
      ⟨⟨s, trivial, by simp⟩, by simp, by simp⟩, fun h => ?_⟩
    have := (exact s).one_hash h
    simp [Gated.at, Compare.on, exact, Model.hash, Model.eval, s, ab, cb] at this

/-! ### A hash that takes no side -/

/-- `m ? a : b` as a sum: `b`, and what `a` is more where `m` is 1. -/
def Model.pick (A : Model V) (m a b : V) : V := b + A.times m (a - b)

/-- **The second hash.** No test is answered: `holds` makes a value of the comparison and the second hashes of its two sides, which stands
for 1 or 0. A choice is the sum above. For whole numbers `x <= y` is not a value of its own: it is the choice on `y < x`, arms swapped. -/
def Gated.second (A : Model V) (holds : Bool → Compare → V → V → V) : Gated → V
  | .plain t => A.hash t
  | .apply e parts => A.eval (fun i => (parts i).second A holds) e
  | .choose true .most x y a b => A.pick (holds true .less (y.second A holds) (x.second A holds)) (b.second A holds) (a.second A holds)
  | .choose w is x y a b => A.pick (holds w is (x.second A holds) (y.second A holds)) (a.second A holds) (b.second A holds)

/-- A row that answers by value, possible or not: equal sides have one answer, `x == y` is `y == x`, and for whole numbers `x <= y` is the
opposite of `y < x`. Not for others: with a NaN both fail. -/
def Truth.Fair (r : Truth) : Prop :=
  (∀ w is a a' b b', Equal a a' → Equal b b' → r w is a b = r w is a' b') ∧ (∀ w a b, r w .equal a b = r w .equal b a) ∧
    ∀ a b, r true .most a b = !r true .less b a

theorem Possible.fair {may : (Cell → ℤ) → Prop} {r : Truth} (h : Possible may r) : r.Fair := by
  obtain ⟨⟨s, -, whole⟩, other, swap⟩ := h
  refine ⟨fun w is a a' b b' ha hb => ?_, fun w a b => ?_, fun a b => by simp [whole, Compare.on, ← not_lt]⟩ <;> cases w
  exacts [other _ _ _ _ _ ha hb, by rw [whole, whole, (exact s).one_hash ha, (exact s).one_hash hb], swap a b,
    by simp only [whole, Compare.on, eq_comm]]

/-- At 1 the sum is the first arm, and at 0 the second. So **a value that is 1 or 0 is a flag as it stands,** and no other number is. -/
theorem Model.pick_says (A : Model V) (a b : V) : A.pick A.one a b = a ∧ A.pick 0 a b = b := by
  have : A.times 0 (a - b) = 0 := by simpa using A.times_scale 0 0 (a - b)
  simp [pick, A.times_one, this]

/-- **One second hash, one computation, whatever the tests answer.** With symbols for the values and any `holds` that does not see the order
of `x == y`: two terms with one second hash are equal by the laws in every fair row. So no arm goes unseen, and no draw of numbers is part
of it. The rows that are possible are fair, and so is the row of each run: a value in a run says nothing that this does not. -/
theorem both_arms {s t : Gated} (one : ∀ holds, (∀ w x y, holds w .equal x y = holds w .equal y x) →
    s.second symbols holds = t.second symbols holds) {r : Truth} (fair : r.Fair) : Equal (s.at r) (t.at r) := by
  classical
  let yes w is (x y : Terms.Meaning) : Prop := ∃ p q, symbols.hash p = x ∧ symbols.hash q = y ∧ r w is p q
  have swap w x y : yes w .equal x y ↔ yes w .equal y x := by
    constructor <;> exact fun ⟨p, q, hp, hq, h⟩ => ⟨q, p, hq, hp, fair.2.1 w p q ▸ h⟩
  have answer w is p q : yes w is (symbols.hash p) (symbols.hash q) ↔ r w is p q := by
    refine ⟨fun ⟨p', q', hp, hq, h⟩ => ?_, fun h => ⟨_, _, rfl, rfl, h⟩⟩
    rwa [fair.1 w is _ _ _ _ ((symbols_exact ..).1 hp) ((symbols_exact ..).1 hq)] at h
  have at_row (u : Gated) : u.second symbols (fun w is x y => if yes w is x y then symbols.one else 0) = symbols.hash (u.at r) := by
    induction u with
    | plain => rfl
    | apply e parts ih => simp only [Gated.second, Gated.at, Model.hash, Model.eval_fill] at ih ⊢; simp only [ih]
    | choose w is x y a b hx hy ha hb =>
      cases w <;> cases is <;> simp only [Gated.second, Gated.at, hx, hy, ha, hb, answer, fair.2.2]
      all_goals cases r _ _ _ _ <;> simp [symbols.pick_says]
  exact (symbols_exact ..).1 (by rw [← at_row, ← at_row, one _ fun w x y => by simp only [swap w x y]])

/-! ### A test as a value, and a store under a test -/

def Gated.times (x y : Gated) : Gated := .apply (.mul (.leaf 0) (.leaf 1)) ![x, y]
/-- **A comparison as a value** is the choice between 1 and 0. -/
def flag (w : Bool) (is : Compare) (x y : Gated) : Gated := .choose w is x y (.plain (.lit 1)) (.plain (.lit 0))
/-- A flag, or any whole number, as a test: `g != 0 ? yes : no`. -/
def Gated.when (g yes no : Gated) : Gated := .choose true .equal g (.plain (.lit 0)) no yes

/-- **The two readings agree.** A flag times a value is the value or 0, and a flag that is tested is the comparison itself. Two
tests that must both hold are the product of their flags. -/
theorem flag_says {may : (Cell → ℤ) → Prop} {r : Truth} (h : Possible may r) (w v : Bool) (is js : Compare) (x y x' y' a b : Gated) :
    Equal (((flag w is x y).times a).at r) ((Gated.choose w is x y a (.plain (.lit 0))).at r) ∧
      ((flag w is x y).when a b).at r = (Gated.choose w is x y a b).at r ∧
      (((flag w is x y).times (flag v js x' y')).when a b).at r = (Gated.choose w is x y (.choose v js x' y' a b) b).at r := by
  obtain ⟨⟨s, -, h⟩, -⟩ := h
  refine ⟨?_, ?_, ?_⟩ <;> simp only [Gated.when, Gated.times, flag, Gated.at, fill, Matrix.cons_val_zero, Matrix.cons_val_one]
  · split; exacts [.one_mul _, .zero_mul _]
  all_goals simp only [h]; split_ifs <;> simp_all [Compare.on, exact, Model.hash, Model.eval]

/-- **What a cell holds after stores under tests:** each store in turn, over what the buffer held ahead of the kernel. -/
def held (old : Gated) (stores : List (Gated × Gated)) : Gated := stores.foldl (fun before (g, v) => g.when v before) old

/-- **In a row the cell holds the store whose test holds, and what it held ahead where none does.** So a run skips a block whose test
fails. Where no row has two stores that hold, their order says nothing. -/
theorem held_says (r : Truth) (old : Gated) (l : List (Gated × Gated)) :
    let on := l.filter fun p => !r true .equal (p.1.at r) (.lit 0)
    (held old l).at r = (on.getLast?.map (·.2.at r)).getD (old.at r) ∧
      (on.length ≤ 1 → ∀ m, l.Perm m → (held old m).at r = (held old l).at r) := by
  have all (l : List (Gated × Gated)) : (held old l).at r =
      (((l.filter fun p => !r true .equal (p.1.at r) (.lit 0)).getLast?.map (·.2.at r)).getD (old.at r)) := by
    induction l using List.reverseRecOn with
    | nil => rfl
    | append_singleton l p ih =>
      have : held old (l ++ [p]) = p.1.when p.2 (held old l) := by simp [held]
      rw [this, Gated.when, Gated.at, List.filter_append]
      by_cases e : r true .equal (p.1.at r) (.lit 0) = true <;> simp [Gated.at, e, ih]
  refine ⟨all l, fun one m perm => ?_⟩
  have := perm.filter fun p => !r true .equal (p.1.at r) (.lit 0); rw [all, all]; generalize l.filter _ = u, m.filter _ = v at this one ⊢
  rcases u with _ | ⟨p, _ | _⟩; exacts [by rw [this.nil_eq], by rw [List.singleton_perm.1 this], by simp at one]

/-! ### An index with a named size in it -/

/-- `a * N + b`, for the named size `N`. -/
abbrev Line := ℤ × ℤ
def Line.at (p : Line) (N : ℤ) : ℤ := p.1 * N + p.2
/-- `p` is at most `q` at every large size. -/
def Line.below (p q : Line) : Bool := p.1 < q.1 ∨ p.1 = q.1 ∧ p.2 ≤ q.2
def both (f : Line → Line → Line) (from_ : Line → Line → ℕ) (x y : Option (Line × ℕ)) : Option (Line × ℕ) :=
  x.bind fun x => y.bind fun y => some (f x.1 y.1, max (max x.2 y.2) (from_ x.1 y.1))
/-- Two lines do not cross above this size. -/
def cross (p q : Line) : ℕ := (p.2 - q.2).natAbs

/-- **The one writing of an index:** its line, and a size from which on it is that line. `names` has the line of each loop at the trip
that runs, and of the size itself. None for a quotient or a remainder that is no line. -/
def far (names : List (Name × Line)) : Index → Option (Line × ℕ)
  | .lit n => some ((0, n), 0)
  | .axis a => (names.lookup a).map (·, 0)
  | .add i j => both (· + ·) 0 (far names i) (far names j)
  | .sub i j => both (· - ·) 0 (far names i) (far names j)
  | .mul n i => (far names i).map fun x => (n • x.1, x.2)
  | .div i n => (far names i).bind fun x => if n ≠ 0 ∧ (n : ℤ) ∣ x.1.1 then some ((x.1.1 / n, x.1.2 / n), x.2) else none
  | .mod i n => (far names i).bind fun x => if n ≠ 0 ∧ (n : ℤ) ∣ x.1.1 then some ((0, x.1.2 % n), x.2) else none
  | .min i j => both (fun p q => if p.below q then p else q) cross (far names i) (far names j)
  | .max i j => both (fun p q => if p.below q then q else p) cross (far names i) (far names j)

/-- The trips that run, of a range between two lines: all of a few, and else the first few and the last few. None where the range
runs empty at large sizes. -/
def ends (few : ℕ) (start past : Line) : Option (List Line) :=
  let m := past - start
  let first n := (List.range n).map fun k : ℕ => start + ((0, k) : Line)
  if m.1 < 0 ∨ m.1 = 0 ∧ m.2 < 1 then none
  else if m.1 = 0 ∧ m.2 ≤ 2 * few then some (first m.2.toNat)
  else some (first few ++ (List.range few).reverse.map fun k : ℕ => past - ((0, k + 1) : Line))

private theorem far_says {names : List (Name × Line)} {i : Index} : ∀ {p : Line} {m : ℕ}, far names i = some (p, m) →
    ∀ N ≥ m, i.eval (names.map fun e => (e.1, e.2.at (N : ℤ))) = some (p.at N) := by
  have two {f g x y} {p : Line} {m : ℕ} (h : both f g x y = some (p, m)) :
      ∃ a k b l, x = some (a, k) ∧ y = some (b, l) ∧ f a b = p ∧ max (max k l) (g a b) = m := by
    rcases x with _ | ⟨a, k⟩ <;> rcases y with _ | ⟨b, l⟩ <;> simp_all [both]
  have below {p q : Line} {N : ℕ} (h : cross p q ≤ N) : if p.below q then p.at N ≤ q.at N else q.at N ≤ p.at N := by
    obtain ⟨a, b⟩ := p; obtain ⟨c, d⟩ := q
    have h : -(N : ℤ) ≤ b - d ∧ b - d ≤ N := by unfold cross at h; dsimp only at h; omega
    simp only [Line.below, Line.at, decide_eq_true_eq] at *
    split <;> rename_i e
    · rcases e with e | ⟨rfl, e⟩ <;> nlinarith
    · push Not at e; rcases e.1.lt_or_eq with l | rfl; exacts [by nlinarith, by linarith [e.2 rfl]]
  induction i with
  | lit n => rintro p m h N -; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.1 h); simp [Index.eval, Line.at]
  | axis a =>
    rintro p m h N -
    have (l : List (Name × Line)) : (l.map fun e => (e.1, e.2.at (N : ℤ))).lookup a = (l.lookup a).map (·.at N) := by
      induction l with
      | nil => rfl
      | cons e l ih => obtain ⟨b, v⟩ := e; simp only [List.lookup_cons, List.map_cons, ih]; cases a == b <;> rfl
    obtain ⟨q, look, e⟩ := Option.map_eq_some_iff.1 h
    rw [Index.eval, this, look, ← (Prod.mk.inj e).1]; rfl
  | mul n i ih =>
    intro p m h N hN
    obtain ⟨⟨a, k⟩, part, e⟩ := Option.map_eq_some_iff.1 h; cases e
    rw [Index.eval, ih part N hN]; simp [Line.at]; ring
  | div i n ih | mod i n ih =>
    intro p m h N hN
    obtain ⟨⟨a, k⟩, part, e⟩ := Option.bind_eq_some_iff.1 h
    split at e <;> cases e
    next c =>
      obtain ⟨c0, d, hd⟩ := c; change a.1 = _ at hd
      rw [Index.eval, ih part N hN]; simp [c0, Line.at, hd, mul_assoc, Int.add_ediv_of_dvd_left]
  | add i j hi hj | sub i j hi hj | min i j hi hj | max i j hi hj =>
    intro p m h N hN
    obtain ⟨a, k, b, l, h1, h2, rfl, rfl⟩ := two h
    rw [Index.eval, hi h1 N (by omega), hj h2 N (by omega)]
    first
      | have := below (p := a) (q := b) (N := N) (by omega); split at this <;> simp_all
      | simp [Line.at]; ring

/-- **Two loads are one cell exactly when their lines are one,** at every size from a computed one on. Else they are two cells at every
such size, and not only at some. -/
theorem one_cell {names : List (Name × Line)} {i j : Index} {p q : Line} {m k N : ℕ} (hi : far names i = some (p, m))
    (hj : far names j = some (q, k)) (h : max (max m k) (cross p q + 1) ≤ N) :
    let at_ := names.map fun e => (e.1, e.2.at (N : ℤ))
    i.eval at_ = some (p.at N) ∧ (i.eval at_ = j.eval at_ ↔ p = q) := by
  dsimp only; rw [far_says hi N (by omega), far_says hj N (by omega)]
  refine ⟨rfl, fun e => ?_, fun e => e ▸ rfl⟩
  obtain ⟨a, b⟩ := p; obtain ⟨c, d⟩ := q
  have h : -(N : ℤ) < b - d ∧ b - d < N := by unfold cross at h; dsimp only at h; omega
  simp only [Line.at, Option.some_inj] at e
  rcases lt_trichotomy a c with l | rfl | l; exacts [by nlinarith, Prod.ext rfl (by simpa using e), by nlinarith]

end NormalForm.Core.Hash
