import NormalForm.Core.Hash
import NormalForm.Core.NestedFinds
import NormalForm.Core.Sizes

/-!
# A fingerprint of a few trips of each loop

A loop that is read off the cells it loads or stores has the same trips however the kernel was written. So a rule that keeps some
of its trips keeps the same operands. The range goes into the hash as it is written in the nest.
-/

namespace NormalForm.Core.Hash
open NormalForm.Statement (term)

variable {n : ℕ}

/-! ### What is kept -/

/-- The multiples and the numbers of a clamp: the range as it is written. -/
def text (c : Clamp n) : List (List ℤ) := [(c.low.map Sum.code).getD [], c.sum.code, (c.high.map Sum.code).getD []]
/-- It reads no loop and no named size. -/
def isNumber (c : Clamp n) : Bool := c.low.isNone && c.high.isNone && c.sum.code.dropLast.all (· = 0)
/-- Of `m` trips the first few, and the last few where the range is a number. -/
def keep (few : ℕ) (number : Bool) (m : ℕ) : List ℕ := (List.range m).filter fun a => a < few || (number && m ≤ a + few)

/-- The operands of a reduction that are kept at a trip. -/
def keptOperands (few : ℕ) : {n : ℕ} → Loops n → Trip n → List Tree
  | _, .one b, x => [b.at x]
  | _, .loop c l, x => (keep few (isNumber c) (c.at x).toNat).flatMap fun a : ℕ => keptOperands few l (x.more a)
/-- The trips of the loops around a store that are kept. -/
def keptTrips (few : ℕ) : {n : ℕ} → Ends n → List (Trip n)
  | 0, _ => [()]
  | _ + 1, (outer, s, t) => (keptTrips few outer).flatMap fun x =>
      (keep few (isNumber s && isNumber t) (t.at x - s.at x).toNat).map fun a : ℕ => x.more (s.at x + a)
def textEnds : {n : ℕ} → Ends n → List (List ℤ)
  | 0, _ => []
  | _ + 1, (outer, s, t) => textEnds outer ++ text s ++ text t

/-- **What is kept are operands and cells of the table,** in their order. -/
theorem kept_operands (few : ℕ) : (∀ {n : ℕ} (l : Loops n) (x : Trip n), (keptOperands few l x).Sublist (l.at x)) ∧
    ∀ N : Stored, ((keptTrips few N.nest).map N.entry).Sublist N.entries := by
  have flat {α β : Type} {f g : α → List β} {l m : List α} (h : l.Sublist m) (k : ∀ a, (f a).Sublist (g a)) :
      (l.flatMap f).Sublist (m.flatMap g) := by
    induction h with
    | slnil => exact .slnil
    | cons a _ ih => exact ih.trans (List.sublist_append_right ..)
    | cons_cons a _ ih => exact (k a).append ih
  refine ⟨fun l x => ?_, fun N => .map _ ?_⟩
  · induction l using Loops.rec (motive_1 := fun _ _ => True) (motive_2 := fun _ _ => True) with
    | one b => rw [keptOperands, Loops.at]
    | loop c l ih => rw [keptOperands, Loops.at]; exact flat List.filter_sublist fun a => ih _
    | _ => trivial
  · have (n : ℕ) (E : Ends n) : (keptTrips few E).Sublist E.list := by
      induction n with
      | zero => exact .refl _
      | succ n ih => exact flat (ih E.1) fun x => List.filter_sublist.map _
    exact this _ _

/-! ### The run on what is kept -/

variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (few : ℕ) (mark : List (List ℤ) → V → V)

/-- Like operands, put together by the operation. -/
def fold : Head → List V → V
  | .product, l => l.foldl A.times A.one
  | .maximum, a :: l => l.foldl A.join a
  | _, l => l.sum
/-- The groups, put together. -/
def combine : Head → List V → V
  | .sum multiples c, l => (List.zipWith (· • ·) multiples l).sum + c • A.one
  | .divide, [x, y] => A.over x y
  | .call f, [x] => A.call f x
  | h, l => fold A h l

mutual
/-- The value of an expression at a trip, from the trips that are kept. `mark` puts a range into a value. -/
def value : {n : ℕ} → Body n → Trip n → V
  | _, .cell b place, x => A.load ⟨b, place.map (·.at x)⟩
  | _, .apply h groups, x => combine A h (values h groups x)
def values (h : Head) : {n : ℕ} → Groups n → Trip n → List V
  | _, .none, _ => []
  | _, .more l rest, x => looped h l x :: values h rest x
def looped (h : Head) : {n : ℕ} → Loops n → Trip n → V
  | _, .one b, x => value b x
  | _, .loop c l, x => mark (text c) (fold A h ((keep few (isNumber c) (c.at x).toNat).map fun a : ℕ => looped h l (x.more a)))
end

variable {W : Type} [AddCommMonoid W] (place : Cell → V → W) (ways : List Way)

/-- **The shrunk fingerprint of a table.** The cells of each computation are read as a nest, and a few trips of each loop run. Where
no nest is read, every cell runs whole. -/
def shrunk (T : List (Cell × Tree)) : W := ((parts T).map fun p =>
  let N := readStored ways p
  if N.entries.Perm p then
    ((keptTrips few N.nest).map fun x => place (N.entry x).1 (mark (textEnds N.nest) (value A few mark N.body x))).sum
  else (p.map fun e => place e.1 (A.hash (term e.2))).sum).sum

/-- **Two kernels with one table have one shrunk fingerprint,** and the same parts of both are refused. Nothing of a kernel is read
but its table. That is all there is to prove, and the work is in the reader. -/
theorem shrunk_same {K L : Kernel} (h : NormalForm.table K = NormalForm.table L) :
    shrunk A few mark place ways (NormalForm.table K) = shrunk A few mark place ways (NormalForm.table L) ∧
      (parts (NormalForm.table K)).filter (fun p => ¬ (readStored ways p).entries.Perm p) =
        (parts (NormalForm.table L)).filter fun p => ¬ (readStored ways p).entries.Perm p := by rw [h]; exact ⟨rfl, rfl⟩

omit [AddCommMonoid W] in
/-- **The same for any reader,** with `every` for what it refuses. With `everySize` the description has a named size in it, and is one
for all sizes. So `print` may read the size as a name, and no number is put in its place. -/
theorem read_same {M D : Type} {mean : D → M} (r : Reader mean) (print : D → W) (every : M → W) {x y : M} (h : x = y) :
    (r.read x).elim (every x) print = (r.read y).elim (every y) print := by rw [h]

/-! ### What it misses, and what does not need it -/

/-- **A nest that was read needs no trip at all.** Two tables are one exactly where their nests are one, as they are written. -/
theorem nest_exact {T U : List (Cell × Tree)} {D E : List Stored} (hT : (nested ways).read T = some D)
    (hU : (nested ways).read U = some E) : T = U ↔ D = E :=
  ⟨fun h => Option.some_inj.1 (hT.symm.trans (h ▸ hU)), fun h => ((nested ways).sound hT).symm.trans (h ▸ (nested ways).sound hU)⟩

/-- The first few trips of each loop. -/
def firstTrips (few : ℕ) : {n : ℕ} → Nest n → Finset (Trip n)
  | 0, _ => {()}
  | _ + 1, (outer, s, t) => inside (firstTrips few outer) s.at fun x => min (t.at x) (s.at x + few)
/-- Every loop takes a trip, wherever it is reached. -/
def Full : {n : ℕ} → Nest n → Prop
  | 0, _ => True
  | _ + 1, (outer, s, t) => Full outer ∧ ∀ x ∈ outer.trips, s.at x < t.at x

/-- **Two trips of each loop miss no whole-number sum.** Two indices that are equal there are equal at every trip. A clamp is no
sum, and can turn at a trip that is not kept. -/
theorem two_trips : ∀ {n : ℕ} (N : Nest n), Full N → ∀ f g : Sum n, (∀ x ∈ firstTrips 2 N, f.at x = g.at x) →
    ∀ x ∈ N.trips, f.at x = g.at x
  | 0, _, _, _, _, h => h
  | n + 1, (outer, s, t), ⟨full, some_⟩, (f, a), (g, b), h => by
    have sub : ∀ {n : ℕ} (N : Nest n), firstTrips 2 N ⊆ N.trips := fun N => by
      induction ‹ℕ› with
      | zero => exact subset_rfl
      | succ n ih =>
        rintro ⟨x, j⟩ hx
        obtain ⟨hx, lo, hi⟩ := mem_inside.1 hx
        exact mem_inside.2 ⟨ih _ hx, lo, by omega⟩
    -- Where the loop starts the two are equal, as sums of the loops around it.
    obtain ⟨f', hf⟩ := Sum.add_mul f s a
    obtain ⟨g', hg⟩ := Sum.add_mul g s b
    have start := two_trips outer full f' g' fun x hx => by
      have := h (x, s.at x) (mem_inside.2 ⟨hx, le_rfl, by have := some_ x (sub _ hx); omega⟩)
      simpa [hf, hg, Sum.at] using this
    rintro ⟨x, j⟩ hx
    obtain ⟨hx, lo, hi⟩ := mem_inside.1 hx
    have := start x hx
    rw [hf, hg] at this
    change f.at x + a * j = g.at x + b * j
    by_cases two : ∃ y ∈ firstTrips 2 outer, s.at y + 1 < t.at y
    · -- A row with two trips gives the multiple.
      obtain ⟨y, hy, lt⟩ := two
      have at_y := h (y, s.at y + 1) (mem_inside.2 ⟨hy, by omega, by omega⟩)
      have := start y (sub _ hy)
      rw [hf, hg] at this
      change f.at y + a * (s.at y + 1) = g.at y + b * (s.at y + 1) at at_y
      have : a = b := by linarith
      subst this; linarith
    · -- Else the loop takes one trip in each row that is kept, and so in every row.
      push Not at two
      obtain ⟨u, hu⟩ := Sum.add_mul t s (-1)
      obtain ⟨o, ho⟩ : ∃ o : Sum n, ∀ x, o.at x = 1 := by
        have : ∀ n, ∃ o : Sum n, ∀ x, o.at x = 1 := fun n => by
          induction n with
          | zero => exact ⟨(1 : ℤ), fun _ => rfl⟩
          | succ n ih => obtain ⟨o, ho⟩ := ih; exact ⟨(o, 0), fun (x, j) => by simp [Sum.at, ho]⟩
        exact this n
      have := two_trips outer full u o (fun y hy => by
        rw [hu, ho]; have := two y hy; have := some_ y (sub _ hy); omega) x hx
      rw [hu, ho] at this
      obtain rfl : j = s.at x := by omega
      linarith

/-! ### Only the loops have to be one -/

/-- A value with a name, as a kernel computes it: `buffer[x] = op over a of body x a`, on the trips that are kept. -/
structure Layer where
  buffer : Buffer
  loops : ℕ
  cells : List (Trip loops)
  op : Head
  range : List (List ℤ)
  trips : Trip loops → List ℤ
  body : Trip loops → ℤ → Term

/-- One layer more: `env` is what every cell holds, inputs and names alike. -/
def Layer.run (l : Layer) (env : Cell → V) : Cell → V :=
  l.cells.foldl (fun held x => Function.update held ⟨l.buffer, x.list⟩
    (mark l.range (fold A l.op ((l.trips x).map fun a => A.eval env (l.body x a))))) env

/-- **What stands inside a trip may be spelled in any way.** Two kernels with the same loops, one after the other, whose bodies are
equal by the laws at the trips that are kept, leave the same in every cell. So for a run only the loops have to be brought to
one form, and not the operands in them. -/
theorem loops_only {K L : List Layer} (h : List.Forall₂ (fun k l => ∃ other, l = { k with body := other } ∧
      ∀ x ∈ k.cells, ∀ a ∈ k.trips x, Equal (k.body x a) (other x a)) K L) (env : Cell → V) :
    K.foldl (fun env l => l.run A mark env) env = L.foldl (fun env l => l.run A mark env) env := by
  induction h generalizing env with
  | nil => rfl
  | @cons k l K L h _ ih =>
    obtain ⟨other, rfl, same⟩ := h
    have : k.run A mark env = ({ k with body := other } : Layer).run A mark env := by
      refine List.foldl_ext _ _ _ fun held x hx => ?_
      refine congrArg (fun v => Function.update held _ (mark _ (fold A _ v))) (List.map_congr_left fun a ha => ?_)
      let B : Model V := { A with load := env }
      have eq (t : Term) : A.eval env t = B.hash t := by unfold Model.hash; induction t <;> simp_all [Model.eval, B]
      rw [eq, eq]; exact B.one_hash (same x hx a ha)
    rw [List.foldl_cons, List.foldl_cons, this, ih]

end NormalForm.Core.Hash
