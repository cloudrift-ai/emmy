import NormalForm.Core.Hash

/-!
# Fingerprints with numbers

A model whose values are 32 rational numbers, and kernels run in it. All that is random comes from `mix`.
-/

namespace NormalForm.Core.Hash

abbrev Two (α : Type) := α × α
abbrev Wide := Two (Two (Two (Two ℚ)))
/-- The first half is scrambled by the second. -/
abbrev Word := Two Wide
instance : DecidableEq Wide := inferInstance
def Wide.list : Wide → List ℚ := let two {α} (f : α → List ℚ) (x : Two α) := f x.1 ++ f x.2; two (two (two (two ([·]))))
/-- The first number that differs from the one ahead of all, as the difference. A literal has none, and a multiple goes through. -/
def lead (l : List ℚ) : ℚ := ((l.map (· - l.headD 0)).find? (· ≠ 0)).getD 0

private theorem lead_scale {q : ℚ} (h : q ≠ 0) (l : List ℚ) : lead (l.map (q * ·)) = q * lead l := by
  have head : (l.map (q * ·)).headD 0 = q * l.headD 0 := by cases l <;> simp
  have : (l.map (q * ·)).map (· - q * l.headD 0) = (l.map (· - l.headD 0)).map (q * ·) := by simp [mul_sub]
  rw [lead, head, this, List.find?_map, lead]; simp only [Function.comp_def, ne_eq, mul_eq_zero, h, false_or]
  cases (l.map (· - l.headD 0)).find? (¬ · = 0) <;> simp

/-- **A scramble that can be undone:** any function of the second half is added to the first, and nothing for a literal. -/
def scramble (s : List ℚ → Wide) : Word ≃ Word :=
  ⟨fun v => (v.1 + lead v.2.list • s v.2.list, v.2), fun v => (v.1 - lead v.2.list • s v.2.list, v.2), fun v => by simp, fun v => by simp⟩

/-- **Lawful for every choice of its functions.** A product is the plain one seen through a scramble, and so is a maximum. For a
product the scramble reads ratios, so a multiple goes through it. A literal is read back, where the laws compute with it. -/
def numbers (load : Cell → Word) (s t : List ℚ → Wide) (over : Word → Word → Word)
    (call : Function → Word → Word) : Model Word :=
  let m := scramble fun l => s (l.map (· / lead l))
  let j := scramble t
  let literal (v : Word) := if v = v.1.1.1.1.1 • 1 then some v.1.1.1.1.1 else none
  have lit (q : ℚ) : literal (q • 1) = some q := by simp [literal]
  have one (s : List ℚ → Wide) (q : ℚ) : scramble s (q • 1) = q • 1 := by
    simp [scramble, show lead (q • (1 : Wide)).list = 0 by simp [lead, Wide.list]]; rfl
  { load, one := 1
    times x y := m.symm (m x * m y)
    join x y := j.symm (j x ⊔ j y)
    over x y := if x = 0 then 0 else
      ((literal y).filter fun q => q ≠ 0 ∧ ((literal x).isSome ∨ ExactReciprocal q)).elim (over x y) (·⁻¹ • x)
    call f x := (((literal x).bind f.value).map (· • 1)).getD (call f x)
    times_comm x y := by rw [mul_comm]
    times_assoc x y z := by simp [mul_assoc]
    times_scale q x y := by
      have scale (q : ℚ) x : m (q • x) = q • m x := by
        rcases eq_or_ne q 0 with rfl | h; · simpa using one _ 0
        have list : (q • x.2).list = x.2.list.map (q * ·) := rfl
        simp [m, scramble, list, lead_scale h, Function.comp_def, mul_div_mul_left _ _ h, smul_smul]
      rw [scale, m.symm_apply_eq, scale, m.apply_symm_apply, smul_mul_assoc]
    times_one x := by simp [show m 1 = 1 by simpa using one _ 1]
    join_comm x y := by rw [sup_comm]
    join_assoc x y z := by simp [sup_assoc]
    join_self x := by simp
    join_lit p q := by rw [one, one, j.symm_apply_eq, one]; simp [Prod.ext_iff]
    over_exact x q h := by by_cases x0 : x = 0 <;> simp [x0, lit, h, Terms.exact_ne_zero h, Option.filter_some]
    over_lit p q h := by by_cases p0 : p = 0 <;> simp [p0, lit, h, smul_smul, div_eq_inv_mul, Option.filter_some]
    zero_over y := by simp
    call_lit f p q h := by simp [lit, h] }

/-- A number of up to 38 digits, with either sign: were all above `-1e30`, that start of a maximum would never be seen. -/
def mix (seed : ℕ) (l : List ℚ) : ℤ :=
  let p : ℤ := 2 ^ 127 - 1
  l.foldl (fun h x => ((h + x.num) ^ 5 % p + 7 * x.den) ^ 5 % p) ((seed + 11) ^ 25) - 2 ^ 126
def wide (seed : ℕ) (l : List ℚ) : Wide :=
  let one := mix seed l; let a n : ℚ := mix n [one]
  let b n := (a n, a (n + 1)); let c n := (b n, b (n + 2)); let d n := (c n, c (n + 4)); (d 0, d 8)
def list (v : Word) : List ℚ := v.1.list ++ v.2.list
def word (seed : ℕ) (l : List ℚ) : Word := (wide seed l, wide (seed + 1) l)
/-- A load is made of the role of its buffer and of its cell. -/
def model (role : Buffer → ℚ := (↑)) : Model Word :=
  numbers (fun c => word 100 (role c.buffer :: c.place.map Int.cast)) (wide 200) (fun l => (l.map abs).sum ^ 2 • wide 300 l)
    (fun x y => word 400 (list x ++ list y))
    fun f x => word (match f with | .exp => 500 | .rsqrt => 510 | .silu => 520 | .sin => 530 | .cos => 540 | .other n => 1000 + n) (list x)
def fp (K : Kernel) (role : Buffer → ℚ := (↑)) : ℚ :=
  (model role).fingerprint (fun c v => (mix 600 (role c.buffer :: c.place.map Int.cast ++ list v) : ℚ)) K

def one (s t : Term) : Bool := list (model.hash s) = list (model.hash t)
/-- What the laws have. -/
def has (x : Term) : List Bool := [one (.sub x x) (.lit 0), one (.mul (.lit 0) x) (.lit 0), one (.mul (.lit 1) x) x,
  one (.div x (.lit 4)) (.mul (.lit (1 / 4)) x)]
/-- What they do not have: distribution, a quotient by 3 or by a value as a product, and a maximum without its start. -/
def lack (x y z : Term) : List Bool := [one (.mul x (.add y z)) (.add (.mul x y) (.mul x z)), one (.div x (.lit 3)) (.mul x (.lit (1 / 3))),
  one (.div x y) (.mul x (.div (.lit 1) y)), one (.max (.lit maximumStart) x) x]
/-- **What a value of fixed size gets wrong:** a maximum in the order of numbers can forget an operand, here `y`. -/
def wrong (x y : Term) : Bool := one (.max y (.max (.mul y y) (.mul x y))) (.max (.mul y y) (.mul x y))
#guard let x := .leaf ⟨0, [0]⟩; let y := .leaf ⟨1, [0]⟩; (has x).all id && (lack x y (.leaf ⟨2, [0]⟩)).all (!·) && wrong x y
/-- The same with a maximum that keeps its operands: `known` is a table with the maximum `m` of `y * y` and `x * y` in it. -/
def kept (y yy xy : Word) : Bool :=
  let pack (s : Finset Word) : Word := if s.card = 1 then s.sum id else word 900 [s.sum fun l => (mix 901 (list l) : ℚ)]
  let m := pack {yy, xy}; let known l := if l = m then {yy, xy} else {l}
  pack (known y ∪ known m) ≠ m ∧ pack (known yy ∪ known m) = m
#guard let h := model.hash; let x := .leaf ⟨0, [0]⟩; let y := .leaf ⟨1, [0]⟩; kept (h y) (h (.mul y y)) (h (.mul x y))

abbrev M := StateM (ℕ × List Stmt)
def fresh : M ℕ := modifyGet fun (n, l) => (n, n + 1, l)
def emit (s : Stmt) : M Unit := modify fun (n, l) => (n, l ++ [s])
def give (v : ℕ → Stmt) : M (Expr Name) := do let n ← fresh; emit (v n); return .leaf n
def load (b : Buffer) (i : List Index) : M (Expr Name) := give (.load · b i)
def loop {α : Type} (n : ℕ) (body : Index → M α) (range : Option Index := none) : M α := do
  let a ← fresh; let (k, l) ← get; let (r, k, inner) := (body (.axis a)).run (k, [])
  set (k, l ++ [Stmt.loop a n range inner]); return r
def reduce (op : Reduction) (n : ℕ) (body : Index → M (Expr Name)) (range : Option Index := none) : M (Expr Name) := do
  let v ← fresh; let a := (← get).1; loop n (fun i => do emit (.accum v op (← body i) [a])) range; return .leaf v
def kernel (inputs outputs : List (Buffer × List ℕ)) (m : M Unit) : Kernel := ⟨inputs, outputs, (m.run (0, [])).2.2⟩
/-- Both run, and they have one fingerprint, or two. -/
def same (K L : Kernel) : Bool := K.WellFormed ∧ L.WellFormed ∧ fp K = fp L
def apart (K L : Kernel) : Bool := K.WellFormed ∧ L.WellFormed ∧ fp K ≠ fp L
instance (n : ℕ) : OfNat Index n := ⟨.lit n⟩
instance (n : ℕ) : OfNat (Expr Name) n := ⟨.lit n⟩
instance : Add (Expr Name) := ⟨.add⟩
instance : Mul (Expr Name) := ⟨.mul⟩
/-- `O[a, b]` from `K[a, b]` over 2 by 4. -/
def grid (m : M Unit) : Kernel := kernel [(0, [2, 4])] [(1, [2, 4])] m
def twice (a b : Index) : M Unit := do emit (.write 1 [a, b] ((← load 0 [a, b]) * 2))
-- `2 * K[a, b]`, the loops the other way round, one split in two, and one walked backwards.
#guard [loop 2 fun a => loop 4 fun b => do emit (.write 1 [a, b] (2 * (← load 0 [a, b]))), loop 4 fun b => loop 2 fun a => twice a b,
  loop 2 fun a => do loop 1 (fun b => twice a b); loop 3 fun b => twice a (.add b 1),
  loop 2 fun a => loop 4 fun b => twice a (.sub 3 b)].all fun m => same (grid (loop 2 fun a => loop 4 fun b => twice a b)) (grid m)

/-- `O[0]` from the first cells of `X`, `Y` and `Z`. -/
def scalar (f : Expr Name → Expr Name → Expr Name → M (Expr Name)) : Kernel :=
  kernel [(0, [8]), (1, [8]), (2, [8])] [(3, [1])] do loop 1 fun i => do
    let x ← load 0 [0]; let y ← load 1 [0]; let z ← load 2 [0]; emit (.write 3 [i] (← f x y z))
#guard apart (scalar fun x y z => return x * (y + z)) (scalar fun x y z => return x * y + x * z)
#guard apart (scalar fun x _ _ => return .div x 3) (scalar fun x _ _ => return x * .div 1 3)

/-- **Choices on loaded values:** a kernel for each row, and the same in every row of `n` tests that is possible. -/
def inRows (n : ℕ) (possible : (ℕ → Bool) → Bool) (K L : (ℕ → Bool) → Kernel) : Bool :=
  (List.range (2 ^ n)).all fun r => possible r.testBit → same (K r.testBit) (L r.testBit)
def pick (t : Bool) (x y : Expr Name) : M (Expr Name) := give (.choose · (if t then 0 else 1) 0 x y)
#guard inRows 1 (fun _ => true) (fun t => scalar fun x y _ => pick (t 0) (x + 1) (y + 1))
  fun t => scalar fun x y _ => return (← pick (t 0) x y) + 1
-- Four gated steps `s = t ? exp(s * X[i]) : s`, nested, and as one table: in each row the steps that are on.
def gated (s : Expr Name) (i : ℕ) : M (Expr Name) := return .call .exp (s * (← load 0 [.lit i]))
#guard inRows 4 (fun _ => true) (fun t => scalar fun _ y _ => [0, 1, 2, 3].foldlM (fun s i => do pick (t i) (← gated s i) s) y)
  fun t => scalar fun _ y _ => ([0, 1, 2, 3].filter t).foldlM gated y
-- With `t 0` the test `I[0] < n` and `t 1` the test `I[0] < n + 1`, no row has the first alone. Counted in, it splits one computation.
#guard [fun t : ℕ → Bool => !t 0 || t 1, fun _ => true].map (fun possible => inRows 2 possible
  (fun t => scalar fun x y z => do pick (t 0) x (← pick (t 1) y z))
  fun t => scalar fun x y z => do pick (t 1) (← pick (t 0) x y) z) = [true, false]

/-- The buffers whose label another one has too. -/
def tied (l : List (Buffer × ℚ)) : List (Buffer × ℚ) := l.filter fun e => 2 ≤ (l.map (·.2)).count e.2
/-- **Other names.** The new label of a tied buffer is its label and the fingerprint with it marked, until no more are told apart. -/
def refine (K : Kernel) : ℕ → List (Buffer × ℚ) → List (Buffer × ℚ)
  | 0, l => l
  | n + 1, l => let next := l.map fun (b, q) => if (b, q) ∈ tied l then
        (b, (mix 750 [q, fp K fun c => mix 700 [(l.lookup c).getD 0, if c = b then 1 else 0]] : ℚ)) else (b, q)
    if (next.map (·.2)).dedup.length = (l.map (·.2)).dedup.length then l else refine K n next
/-- The least fingerprint. Of the first buffers that tie, each in turn gets a label of its own. -/
def least (K : Kernel) : ℕ → List (Buffer × ℚ) → ℚ
  | 0, l => fp K fun c => (l.lookup c).getD 0
  | n + 1, l => let l := refine K l.length l; match ((tied l).map (·.2)).min? with
    | none => fp K fun c => (l.lookup c).getD 0
    | some r => (((l.filter (·.2 = r)).map fun (b, _) =>
        least K n (l.map fun (c, q) => (c, if c = b then mix 800 [q] else q))).min?).getD 0
/-- Does a mark of `b` move the fingerprint? -/
def moves (K : Kernel) (l : List (Buffer × ℚ)) (b : Buffer) : Bool :=
  let run m := fp K fun c => mix 700 [(l.lookup c).getD 0, if c = b then m else 0]; run 1 ≠ run 0
/-- The first label: whether the buffer is stored, and its shape. -/
def declared (K : Kernel) : List (Buffer × ℚ) :=
  let of (s : ℕ) := List.map fun (e : Buffer × List ℕ) => (e.1, (mix 850 (s :: e.2.map Nat.cast) : ℚ)); of 0 K.inputs ++ of 1 K.outputs
/-- A dead buffer is left out, or a live one could tie with it. All labels differ when that is asked. -/
def key (K : Kernel) : ℚ := let l := (declared K).filter fun e => moves K ((declared K).map fun (b, _) => (b, b)) e.1; least K l.length l
/-- `O[0] = sum of A[0] * B[0]` over pairs of the inputs 0 to 5. -/
def pairs (l : List (Buffer × Buffer)) : Kernel := kernel ((List.range 6).map (·, [1])) [(6, [1])] do
  loop 1 fun i => do emit (.write 6 [i] (← l.foldlM (fun s (a, b) => do return s + (← load a [i]) * (← load b [i])) 0))
def hexagon := pairs [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
#guard key hexagon = key (pairs [(3, 0), (0, 4), (4, 1), (1, 5), (5, 2), (2, 3)])
#guard key hexagon ≠ key (pairs [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
/-- `O[0]` from one cell of each of four inputs. -/
def four (f : Expr Name → Expr Name → Expr Name → Expr Name → Expr Name) : Kernel :=
  kernel ((List.range 4).map (·, [1])) [(4, [1])] do loop 1 fun i => do
    emit (.write 4 [i] (f (← load 0 [i]) (← load 1 [i]) (← load 2 [i]) (← load 3 [i])))
/-- `P = exp(A)` and `Q = sin(B)`, from two statements of one trip, in either order. -/
def two (p q : Buffer) (late : Bool := false) : Kernel := kernel [(0, [1]), (1, [1])] [(2, [1]), (3, [1])] do loop 1 fun i =>
  let l := [do emit (.write p [i] (.call .exp (← load 0 [i]))), do emit (.write q [i] (.call .sin (← load 1 [i])))]
  for m in (if late then l.reverse else l) do m
#guard same (two 2 3) (two 2 3 true) ∧ apart (two 2 3) (two 3 2) ∧ key (two 2 3) = key (two 3 2)
-- **With equal labels a live buffer looks dead.** In `(A - B) * (C - D)` no mark of one buffer moves the fingerprint.
#guard let K := four fun a b c d => (.sub a b) * (.sub c d); let l := declared K
  (K.inputs.all fun e => !moves K l e.1) ∧ key K ≠ key (four fun _ _ _ _ => 0) ∧ key K = key (four fun a b c d => (.sub d a) * (.sub c b))
-- A load that cancels changes no key. Without `moves` in `key` it does: `A` ties with `B`, and gets another label.
#guard let K := four fun a _ _ _ => a * 2; let L := four fun a b _ _ => (.sub b b) + 2 * a
  key K = key L ∧ key K = key (four fun _ _ c _ => c + c) ∧ least K 4 ((declared K).filter (·.1 ∈ [0, 4])) ≠ least L 4 (declared L)

-- **A named size.** The sums of the first `N` and of the first `max(N, 3)` cells differ at the sizes 1 and 2 alone.
def upTo (N : ℕ) : Kernel := scalar fun _ _ _ => reduce .add 8 (fun i => load 0 [i]) (some (.lit N))
#guard ([1, 2, 3, 4, 5, 6, 7, 8].filter fun N => apart (upTo N) (upTo (max N 3))) = [1, 2]

/-- **A size with no bound.** The maximum of `exp(n * X[0])` over `n = a * a - d * b * b - 1`, for `a` and `b` from 1 to `N`, and over
every `n` that is not zero, up to a size. The other kernel has the second part alone. -/
def root (d N : ℕ) (both : Bool) : Kernel := scalar fun x _ _ => do
  let area (e : Expr Name) (a b : Index) (n m : ℕ) := reduce .add n (fun _ => reduce .add m (fun _ => return e) (some (.add b 1))) (some (.add a 1))
  let large (n m : ℕ) f := reduce .maximum n fun a => reduce .maximum m fun b => return .call .exp (← f a b)
  let every (sign : Expr Name → Expr Name) := large N ((d + 1) * N) fun a b => do
    return sign (.sub ((← area x (.lit (N - 1)) b N ((d + 1) * N)) + x) (← reduce .add N (fun _ => return x) (some (.add a 1))))
  let others : Expr Name := .max (← every id) (← every .neg)
  if both then return .max others (← large N N fun a b => do
    return .sub (.sub (← area x a a N N) (← area (.lit d * x) b b N N)) x) else return others
-- `a * a = 2 * b * b + 1` has its first root at 3 and 2. With 61 for 2 the first is 1766319049 and 226153980.
#guard [1, 2, 3].map (fun N => decide (table (root 2 N true) = table (root 2 N false))) = [true, true, false]
#guard (root 2 3 true).WellFormed ∧ 1766319049 ^ 2 = 61 * 226153980 ^ 2 + 1
-- **A number is not a size.** `X[min(i, 5)]` is `X[i]` over 4 trips and not over 8. A loop of 4 is 2 by 2, and one of 3 is not.
def copy (n : ℕ) (m : (Index → Index → M Unit) → M Unit) : Kernel :=
  kernel [(0, [8])] [(1, [n])] (m fun i j => do emit (.write 1 [i] (← load 0 [j])))
#guard [4, 8].map (fun n => same (copy n fun f => loop n fun i => f i i) (copy n fun f => loop n fun i => f i (.min i 5))) = [true, false]
#guard [4, 3].map (fun n => same (copy n fun f => loop n fun i => f i i) (copy n fun f => loop 2 fun i => loop 2 fun j =>
  f (.add (.mul 2 i) j) (.add (.mul 2 i) j))) = [true, false]

/-- **One transformer decoder layer.** The other spelling swaps operands, and has the causal mask as a test over whole loops. -/
def layer (T D P H : ℕ) (other : Bool) : Kernel := kernel [(0, [T, D]), (1, [D]), (2, [D, P]), (3, [D, P]), (4, [D, P]), (5, [P, D]),
    (6, [D]), (7, [D, H]), (8, [H, D])] [(9, [T, D])] do
  let times (x y : Expr Name) := if other then y * x else x * y
  let rms f := do
    let s ← reduce .add D fun c => do let x ← f c; return x * x
    give (.assign · (.call .rsqrt (.div s (.lit D) + .lit (1 / 100000))))
  let proj r w p := do
    let n ← rms fun c => load 0 [r, c]
    reduce .add D fun c => return times (times ((← load 0 [r, c]) * n) (← load 1 [c])) (← load w [c, p])
  let causal (i : Index) op (none : ℚ) (f : Index → M (Expr Name)) :=
    if other then reduce op T fun j => do give (.choose · j i (← f j) (.lit none)) else reduce op T f (some (.add i 1))
  loop T fun i => do
    let score j := return .lit (7 / 10) * (← reduce .add P fun p => return times (← proj i 2 p) (← proj j 3 p))
    let m ← causal i .maximum maximumStart score
    let e j := return .call .exp (.sub (← score j) m); let t ← causal i .add 0 e
    let hidden c := do
      let o ← reduce .add P fun d => do
        return times (← causal i .add 0 fun j => return times (.div (← e j) t) (← proj j 4 d)) (← load 5 [d, c])
      let x ← load 0 [i, c]; return if other then o + x else x + o
    let n ← rms hidden; loop D fun c => do
      let z ← reduce .add H fun k => do
        let a ← reduce .add D fun c => return times (times ((← hidden c) * n) (← load 6 [c])) (← load 7 [c, k])
        return times (.call .silu a) (← load 8 [k, c])
      emit (.write 9 [i, c] ((← hidden c) + z))
#guard same (layer 2 2 1 1 false) (layer 2 2 1 1 true)

end NormalForm.Core.Hash
