import NormalForm.Core.Reader

/-!
# A choice on a loaded value

`M[i] > 0 ? X[i] : Y[i]` has a test that no size resolves, so the choice stays in the value. Here such a test is a **token**:
an opaque truth value with a number. A **row** gives every token a truth value, and what a term with choices says is its
**table**: for each row a term with no choice in it. No law speaks of a test. "The same test" is the same token, and the laws
of a choice are facts about a function. Tokens can be related, as `I[i] < n` and `I[i] < n + 1` are. So the table has only the
rows that are possible. Which ones these are is given here: it is a question for the decision procedure.
-/

namespace NormalForm.Core.Tokens

inductive Kind
  /-- A load or a number. It has no operands. -/
  | leaf (name : String)
  | op (head : String)
  /-- A collection of operands. With none it is 0. -/
  | sum
  deriving DecidableEq

/-- A term with no choice. -/
inductive Plain | node (kind : Kind) (args : List Plain)
inductive Term
  | plain (p : Plain)
  | node (kind : Kind) (args : List Term)
  /-- `token ? yes : no` -/
  | choose (token : ℕ) (yes no : Term)

mutual
private def Plain.decEq : (p q : Plain) → Decidable (p = q)
  | .node k l, .node h m => haveI := decEqAll l m; decidable_of_iff (k = h ∧ l = m) (by simp)
private def decEqAll : (l m : List Plain) → Decidable (l = m)
  | [], [] => isTrue rfl
  | p :: l, q :: m => haveI := p.decEq q; haveI := decEqAll l m; decidable_of_iff (p = q ∧ l = m) (by simp)
  | [], _ :: _ | _ :: _, [] => isFalse (by simp)
end
instance : DecidableEq Plain := Plain.decEq

def Kind.text : Kind → List String → String
  | .leaf n, _ => n
  | .op h, args => h ++ "(" ++ ", ".intercalate args ++ ")"
  | .sum, args => if args = [] then "0" else "(" ++ " + ".intercalate args ++ ")"
def Plain.text : Plain → String | .node k args => k.text (args.map text)
/-- The term and every term in it. -/
def Plain.parts : Plain → List Plain | .node k args => .node k args :: args.flatMap parts

def Plain.kind : Plain → Kind | .node k _ => k
def Plain.args : Plain → List Plain | .node _ args => args
def Plain.operands (p : Plain) : List Plain := if p.kind = .sum then p.args else [p]

/-- The node over these operands. A sum gives its operands to a sum around it, a sum of one operand is that operand, and the
operands of a sum stand in the order of their texts. -/
def Plain.make (k : Kind) (ps : List Plain) : Plain :=
  if k = .sum then match (ps.flatMap Plain.operands).mergeSort fun p q => p.text ≤ q.text with
    | [p] => p
    | l => .node .sum l
  else .node k ps

/-- The truth value of each token. -/
abbrev Row := List Bool
def Row.on (r : Row) (c : ℕ) : Bool := r.getD c false
/-- What the term is in a row. -/
def Term.at (r : Row) : Term → Plain
  | .plain p => p
  | .node k args => .make k (args.map (Term.at r))
  | .choose c a b => if r.on c then a.at r else b.at r
/-- **What a term says:** its table over the rows that are possible. -/
def table (R : List Row) (t : Term) : List Plain := R.map t.at

/-! ### The laws of a choice -/

variable (R : List Row) (c d : ℕ) (a b e : Term)

/-- Two equal rows are one row, a token is asked once, and two tokens may be asked in either order. -/
theorem choice_laws (a' b' : Term) : table R (.choose c a a) = table R a ∧
    table R (.choose c (.choose c a b) e) = table R (.choose c a e) ∧
    table R (.choose c a (.choose c b e)) = table R (.choose c a e) ∧
    table R (.choose c (.choose d a b) (.choose d a' b')) = table R (.choose d (.choose c a a') (.choose c b b')) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> refine List.map_congr_left fun r _ => ?_ <;> simp only [Term.at] <;> grind

/-- An operation on a choice is the choice of the operations. -/
theorem choice_out (k : Kind) (l m : List Term) : table R (.node k (l ++ .choose c a b :: m)) =
    table R (.choose c (.node k (l ++ a :: m)) (.node k (l ++ b :: m))) := by
  refine List.map_congr_left fun r _ => ?_; simp only [Term.at, List.map_append, List.map_cons]; split <;> rfl

/-! ### Writing a table -/

/-- When an operation that is in every row is written once, with the choices in its arguments. -/
inductive Place
  /-- Always. And two sums are taken operand by operand. -/
  | inward
  /-- When no token matters to two arguments. So a choice is at the least node that holds all its token changes. -/
  | least
  /-- Then, and also when no row is a part of the row with one token turned. Such a pair is a step that may be skipped,
  `t ? f(S, x) : S`, and its choice stays outside `f`. -/
  | step
  deriving DecidableEq
variable (way : Place) (cs : List ℕ) (R : List Row) (T : Row → Plain)

/-- The pairs of possible rows that differ in `c` alone, the one where it holds first. -/
def pairs (c : ℕ) : List (Row × Row) :=
  (R ×ˢ R).filter fun (r, s) => r.on c && !s.on c && cs.all fun d => d == c || r.on d == s.on d

def matters (c : ℕ) : Bool := (pairs cs R c).any fun (r, s) => T r ≠ T s
/-- One operation. Its arguments have their places, and the operands of a sum have none. -/
def like (p q : Plain) : Bool := p.kind ≠ .sum ∧ p.kind = q.kind ∧ p.args.length = q.args.length
def Plain.arg (p : Plain) (i : ℕ) : Plain := p.args.getD i p

/-- Turning a token changes this very node, and not only something in it. Of two sums an operand in both is out first. -/
def here (p q : Plain) : Bool :=
  p ≠ q ∧ if like p q
    then if way = .least then 2 ≤ ((List.range p.args.length).filter fun i => p.arg i ≠ q.arg i).length
      else p ∈ q.parts ∨ q ∈ p.parts
    else p.operands.bagInter q.operands = []

/-- The token to choose on first: one that changes this node in every row, else one that does in some row, else any. Of
several it is the last. -/
def pick : Option ℕ :=
  let split := cs.reverse.filter fun c => R.any (·.on c) ∧ R.any (!·.on c)
  let changes c := (pairs cs R c).map fun p => here way (T p.1) (T p.2)
  (split.find? fun c => (changes c).all id) <|> (split.find? fun c => (changes c).any id) <|> split.head?
/-- A choice on `c`, or one side of it where that says every row. -/
def choice (c : ℕ) (a b : Term) : Term := ([a, b].find? fun t => ∀ r ∈ R, t.at r = T r).getD (.choose c a b)

/-- **Outward:** one table at the top. Every token is asked in turn until the rows left are equal. -/
def outward : List ℕ → List Row → Term
  | [], R => .plain (T (R.headD []))
  | c :: cs, R =>
    if ∀ r ∈ R, T r = T (R.headD []) then .plain (T (R.headD []))
    else choice R T c (outward cs (R.filter (·.on c))) (outward cs (R.filter (!·.on c)))

/-- The operands that `T` has in all rows that agree with `r` on the tokens `g`. -/
def shared (g : List ℕ) (r : Row) : List Plain :=
  (R.filter fun s => ∀ c ∈ g, s.on c = r.on c).foldl (fun l s => l.bagInter (T s).operands) (T r).operands
/-- Two tokens do not add up: what one of them changes depends on the other. -/
def linked (c d : ℕ) : Bool := (pairs cs R c).any fun (r, s) => (pairs cs R c).any fun (u, v) =>
  (r, u) ∈ pairs cs R d ∧ .make .sum [T r, T v] ≠ Plain.make .sum [T s, T u]
/-- The tokens of a sum in groups, such that the sum is one part for each group. -/
def groups : List (List ℕ) :=
  ((cs.filter fun c => matters cs R T c).map fun c =>
    cs.foldl (fun g _ => cs.filter fun d => d ∈ g ∨ g.any (linked cs R T d)) [c]).dedup
/-- How a sum may be cut: what is in every row, and parts that read tokens of their own. -/
def cuts : List (List Plain × List (Row → List Plain)) :=
  let common := shared R T [] (R.headD [])
  let rest r := (T r).operands.diff common
  let each := (List.range ((R.map (rest · |>.length)).foldl max 0)).map fun i r => (rest r)[i]?.toList
  let parts := (groups cs R T).map fun g r => (shared R T g r).diff common
  (if way = .inward then [each, parts, [rest]] else [parts, [rest]]).map (common, ·)

/-- **The writing** of a table: an operation of every row where `way` says so, a sum in parts, and else a choice. -/
def write : ℕ → List Row → (Row → Plain) → Term
  | 0, R, T => outward T cs R
  | n + 1, R, T =>
    let p := T (R.headD [])
    let args := List.range p.args.length
    if ∀ r ∈ R, T r = p then .plain p
    else if (∀ r ∈ R, like p (T r)) ∧
        (way = .inward ∨ (∀ c ∈ cs, (args.filter fun i => matters cs R (fun r => (T r).arg i) c).length ≤ 1) ∨
          way = .step ∧ ∀ c ∈ cs, ∀ p ∈ pairs cs R c, ¬ here way (T p.1) (T p.2)) then
      .node p.kind (args.map fun i => write n R fun r => (T r).arg i)
    else match (cuts way cs R T).find? fun (common, parts) => (common ≠ [] ∨ 2 ≤ parts.length) ∧
        ∀ r ∈ R, T r = .make .sum (common ++ parts.map fun part => .make .sum (part r)) with
    | some (common, parts) => .node .sum (common.map .plain ++ parts.map fun part => write n R fun r => .make .sum (part r))
    | none => match pick way cs R T with
      | some c => choice R T c (write n (R.filter (·.on c)) T) (write n (R.filter (!·.on c)) T)
      | none => outward T cs R

/-! ### The form -/

/-- The tokens tell the possible rows apart. -/
def Told (cs : List ℕ) (R : List Row) : Prop := ∀ r ∈ R, ∀ s ∈ R, (∀ c ∈ cs, r.on c = s.on c) → r = s

private theorem choice_says {R : List Row} {T : Row → Plain} {c : ℕ} {a b : Term}
    (ha : ∀ r ∈ R.filter (·.on c), a.at r = T r) (hb : ∀ r ∈ R.filter (!·.on c), b.at r = T r) :
    ∀ r ∈ R, (choice R T c a b).at r = T r := by
  intro r hr; unfold choice
  cases h : [a, b].find? fun t => decide (∀ r ∈ R, t.at r = T r) with
  | some t => exact of_decide_eq_true (p := ∀ r ∈ R, t.at r = T r) (List.find?_some h :) r hr
  | none => by_cases on : r.on c <;> simp_all [Term.at]

private theorem outward_says {T : Row → Plain} : ∀ {cs : List ℕ} {R : List Row},
    (∀ r ∈ R, ∀ s ∈ R, (∀ c ∈ cs, r.on c = s.on c) → T r = T s) → ∀ r ∈ R, (outward T cs R).at r = T r
  | [], s :: R, told, r, hr => by simpa [outward, Term.at] using told s (by simp) r hr (by simp)
  | c :: cs, R, told, r, hr => by
    unfold outward; split
    · next h => rw [Term.at, h r hr]
    · refine choice_says ?_ ?_ r hr <;>
        exact outward_says fun r hr s hs e => told r (List.mem_filter.1 hr).1 s (List.mem_filter.1 hs).1 (by simp_all)

/-- **What is written says the table,** in each of the three ways. -/
theorem write_says {way : Place} {cs : List ℕ} : ∀ {n : ℕ} {R : List Row} {T : Row → Plain}, Told cs R →
    ∀ r ∈ R, (write way cs n R T).at r = T r
  | 0, R, T, told => outward_says fun r hr s hs e => congrArg T (told r hr s hs e)
  | n + 1, R, T, told => by
    intro r hr
    have out := outward_says (T := T) fun r hr s hs e => congrArg T (told r hr s hs e)
    have less q : Told cs (R.filter q) := fun r hr s hs => told r (List.mem_filter.1 hr).1 s (List.mem_filter.1 hs).1
    unfold write; dsimp only; split
    · next h => rw [Term.at, h r hr]
    split
    · next h =>
      obtain ⟨no, kind, length⟩ := of_decide_eq_true (h.1 r hr)
      rw [Term.at, Plain.make, ite_eq_right no, kind, List.map_map, length]
      cases e : T r with
      | node k args =>
        refine congrArg _ (List.ext_getElem (by simp [Plain.args]) fun i hi hj => ?_)
        simp [write_says told r hr, e, Plain.arg, Plain.args, hj]
    split
    · next h =>
      have h := of_decide_eq_true (List.find?_some h :)
      rw [h.2 r hr, Term.at, List.map_append, List.map_map, List.map_map]
      congr 2
      · exact List.map_id'' (fun _ => by simp [Term.at]) _
      · exact List.map_congr_left fun part _ => write_says told r hr
    · split
      · exact choice_says (write_says (less _)) (write_says (less _)) r hr
      · exact out r hr

/-- Each step of `write` takes a token or a part of a text away. -/
def guess (x : List Plain) : Term :=
  write way cs (cs.length + (x.map (·.text.length)).sum) R fun r => ((R.zip x).lookup r).getD (.node .sum [])
/-- **The form**, as a reader of tables. -/
def form : Reader (table R) := .first (table R) fun x => [guess way cs R x]

/-- **One form.** Every term has one. It says what the term says, and another term has it exactly when it says the same. -/
theorem one_form {way : Place} {cs : List ℕ} {R : List Row} (told : Told cs R) (t : Term) :
    ∃ d, (form way cs R).read (table R t) = some d ∧ table R d = table R t ∧
      ∀ u, (form way cs R).read (table R u) = some d ↔ table R u = table R t := by
  have look : ∀ r ∈ R, ((R.zip (table R t)).lookup r).getD (.node .sum []) = t.at r := by
    clear told
    induction R with
    | nil => simp
    | cons s R ih => intro r hr; by_cases e : r = s <;> simp_all [table, List.lookup_cons, beq_false_of_ne]
  have right := Reader.first_one (mean := table R) (guess := guess way cs R) (x := table R t)
    (List.map_congr_left fun r hr => (write_says told r hr).trans (look r hr))
  exact ⟨_, right, (form way cs R).sound right, fun u => ((form way cs R).one_form right).trans eq_comm⟩

/-! ### A named size, a name, and one token for one test -/

/-- A named size is a value with no trip in it, and each test on it is a token. The tests give a size its row. -/
def sizeRow (tests : List (ℕ → Bool)) (N : ℕ) : Row := tests.map (· N)

/-- **Right at every size from 1 on is right in every possible row.** A row is a family: `N` is still in `d` and in `T`. -/
theorem every_size (tests : List (ℕ → Bool)) (d : ℕ → Term) (T : ℕ → Plain) :
    (∀ N ≥ 1, (d N).at (sizeRow tests N) = T N) ↔ ∀ r, ∀ N ≥ 1, sizeRow tests N = r → (d N).at r = T N :=
  ⟨fun h _ N one e => e ▸ h N one, fun h N one => h _ N one rfl⟩

def Plain.loads (p : Plain) : List String := p.parts.filterMap fun | .node (.leaf n) _ => some n | _ => none

/-- A value that is computed once, in every row, and a term that uses it. -/
structure Named where
  value : Term
  body : Term → Term
/-- A description with a name is right when it says what `t` says, and loads nothing in a row where `t` does not. -/
def Named.right (R : List Row) (t : Term) (d : Named) : Bool :=
  table R (d.body d.value) = table R t ∧ ∀ r ∈ R, ∀ x ∈ (d.value.at r).loads ++ ((d.body (.node (.leaf "name") [])).at r).loads,
    x = "name" ∨ x ∈ (t.at r).loads

/-- The token of `a < b` for whole-number sums, each a number and the multiples of the unknowns, and whether it is turned. All
goes to one side, `0 < b - a`. The multiples are divided by what divides them all, and the number is rounded up. The first
multiple is made positive, since `0 < d` fails where `0 < 1 - d` holds. So a test and its opposite are one token. -/
def token (a b : ℤ × List ℤ) : (ℤ × List ℤ) × Bool :=
  let k := List.zipWith (· - ·) b.2 a.2
  let g : ℤ := k.foldr (fun x g => Int.gcd x g) 0
  let d := (-((a.1 - b.1) / g), k.map (· / g))
  if (d.2.find? (· ≠ 0)).any (· < 0) then ((1 - d.1, d.2.map (-·)), true) else (d, false)

end NormalForm.Core.Tokens
