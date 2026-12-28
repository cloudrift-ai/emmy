import NormalForm.Core.Listed

/-!
# The loops around a store, solved from its index

The smallest class for which the settled nest is computed with no trip listed. Coordinate `i` of the store is the loop `i`,
taken once, up or down, and any sum of the loops around it. Such an index can be solved for its loops, one after the other
(`Turns.back`), and the solution stands in for them in the ranges and in the body. Two writings of one kernel in the class
get one nest (`solved_back`).
-/

namespace NormalForm.Core

open Finset

attribute [-instance] List.LE' List.instLinearOrder

variable {n : ℕ}

/-- `e + c * s`. -/
def Sum.plus : {n : ℕ} → Sum n → Sum n → ℤ → Sum n
  | 0, (e : ℤ), (s : ℤ), c => (e + c * s : ℤ)
  | _ + 1, (e, a), (s, b), c => (e.plus s c, a + c * b)

def Sum.num : (n : ℕ) → ℤ → Sum n
  | 0, c => c
  | n + 1, c => (Sum.num n c, 0)

/-- For each loop a coordinate: a sum of the loops around it, and the loop itself, up or down. -/
def Turns : ℕ → Type
  | 0 => Unit
  | n + 1 => Turns n × Sum n × Bool

def Turns.at : {n : ℕ} → Turns n → Trip n → Trip n
  | 0, _, x => x
  | _ + 1, (T, r, up), (x, j) => (T.at x, r.at x + if up then j else -j)

/-- The sum `s` with the coordinates of `T` put in for its loops. -/
def Sum.after : {n : ℕ} → Sum n → Turns n → Sum n
  | 0, c, _ => c
  | _ + 1, (e, a), (T, r, up) => ((e.after T).plus r a, if up then a else -a)

/-- The loops as sums of the coordinates. It is an index of the same kind. -/
def Turns.back : {n : ℕ} → Turns n → Turns n
  | 0, _ => ()
  | _ + 1, (T, r, up) => let r := r.after T.back; (T.back, if up then r.plus r (-2) else r, up)

/-- The ranges of the coordinates. -/
def Turns.solve : {n : ℕ} → Turns n → Nest n → Ends n
  | 0, _, _ => ()
  | n + 1, (T, r, up), (W, s, t) =>
    let (r, s, t) := (r.after T.back, s.after T.back, t.after T.back)
    (T.solve W, if up then r.plus s 1 else (r.plus t (-1)).plus (.num n 1) 1,
      if up then r.plus t 1 else (r.plus s (-1)).plus (.num n 1) 1)

lemma plus_at : ∀ {n : ℕ} (e s : Sum n) (c : ℤ) (x : Trip n), (e.plus s c).at x = e.at x + c * s.at x
  | 0, _, _, _, _ => rfl
  | _ + 1, (e, a), (s, b), c, (x, j) => by simp only [Sum.plus, Sum.at, plus_at e s]; ring

lemma num_at : ∀ {n : ℕ} (c : ℤ) (x : Trip n), (Sum.num n c).at x = c
  | 0, _, _ => rfl
  | _ + 1, c, (x, j) => by simp [Sum.num, Sum.at, num_at c x]

lemma sum_after : ∀ {n : ℕ} (s : Sum n) (T : Turns n) (x : Trip n), (s.after T).at x = s.at (T.at x)
  | 0, _, _, _ => rfl
  | _ + 1, (e, a), (T, r, up), (x, j) => by
    simp only [Sum.after, Turns.at, Sum.at, plus_at, sum_after e T]
    cases up <;> simp <;> ring

/-- **The index is solved:** the way back is one, on both sides and at every number. -/
lemma back_at : ∀ {n : ℕ} (T : Turns n) (x : Trip n), T.back.at (T.at x) = x ∧ T.at (T.back.at x) = x
  | 0, _, _ => ⟨rfl, rfl⟩
  | _ + 1, (T, r, up), (x, j) => by
    have ⟨h, h'⟩ := back_at T x
    constructor <;> cases up <;> simp only [Turns.at, Turns.back, h, h'] <;> refine Prod.ext rfl ?_ <;>
      simp [plus_at, sum_after, h] <;> ring

/-- **The ranges are solved too.** A coordinate is in them exactly where its loops are in theirs. -/
lemma solve_trips : ∀ {n : ℕ} (T : Turns n) (W : Nest n) (x : Trip n), x ∈ (T.solve W).trips ↔ T.back.at x ∈ W.trips
  | 0, _, _, _ => Iff.rfl
  | _ + 1, (T, r, up), (W, s, t), (x, j) => by
    refine mem_inside.trans ((and_congr (solve_trips T W x) ?_).trans mem_inside.symm)
    cases up <;> simp [plus_at, num_at, sum_after] <;> omega

/-! ### A store as it is written, and its nest -/

/-- `for x in nest: buffer[index x] = body`. -/
structure Written where
  (buffer : Buffer) (loops : ℕ)
  (nest : Nest loops) (index : Turns loops) (body : Body loops)

/-- What it stores, in no order. -/
def Written.cells (W : Written) : Multiset (Cell × Tree) := W.nest.trips.val.map fun x => (⟨W.buffer, (W.index.at x).list⟩, W.body.at x)

/-- **The nest of a store,** its ranges from its index alone. `B` is the body with the solution put in for the loops. -/
def Written.solved (W : Written) (B : Body W.loops) : Stored := ⟨W.buffer, 0, W.loops, W.index.solve W.nest, B⟩

/-- **Solving keeps what is stored.** The body at a coordinate is the old body at the loops that write it. -/
theorem solved_keeps (W : Written) {B : Body W.loops} (put : ∀ x, B.at x = W.body.at (W.index.back.at x)) :
    ((W.solved B).entries : Multiset (Cell × Tree)) = W.cells := by
  have ⟨once, mem⟩ := nest_list (W.solved B).nest
  have h : Asked {()} (fun _ => W.nest.trips) (W.solved B).nest.trips fun _ => W.index.at :=
    .one (back := W.index.back.at) (fun x hx => (solve_trips ..).2 ((back_at W.index x).1.symm ▸ hx))
      (fun y hy => (solve_trips ..).1 hy) (fun x _ => (back_at W.index x).1) fun y _ => (back_at W.index y).2
  have := step_keeps h (e := fun _ x => ((⟨W.buffer, (W.index.at x).list⟩ : Cell), W.body.at x)) (e' := (W.solved B).entry)
    fun _ _ x _ => by simp [Stored.entry, Written.solved, put, (back_at W.index x).1]
  rw [Stored.entries, ← Multiset.map_coe, (Multiset.Nodup.ext (Multiset.coe_nodup.2 once) (Finset.nodup _)).2 mem, this, sum_singleton]
  rfl

/-- **The computed nest is the listed one.** `p` is the part of the table that the store writes. Where the computed nest is
settled, the reader that lists every trip gives the same. So two writings of one part get one nest, and `settled_read` says it
of whole kernels. -/
theorem solved_back {W : Written} {B : Body W.loops} {more : List Way} {p : List (Cell × Tree)} (settled : (W.solved B).Settled)
    (put : ∀ x, B.at x = W.body.at (W.index.back.at x)) (all : W.cells = p) : readStored (plain :: more) p = W.solved B :=
  settled_back settled (Multiset.coe_eq_coe.1 ((solved_keeps W put).trans all))

/-- `for i in 0..4: for j in i..4: O[i, j - i]`, a triangle stored from its diagonal. The inner range is `0..4 - c0`. -/
example : Turns.solve (n := 2) (((), (0 : ℤ), true), ((0 : ℤ), (-1 : ℤ)), true) (((), (0 : ℤ), (4 : ℤ)), ((0 : ℤ), (1 : ℤ)), ((4 : ℤ), (0 : ℤ))) =
    (((), (⟨none, (0 : ℤ), none⟩ : Clamp 0), (⟨none, (4 : ℤ), none⟩ : Clamp 0)),
      (⟨none, ((0 : ℤ), (0 : ℤ)), none⟩ : Clamp 1), (⟨none, ((4 : ℤ), (-1 : ℤ)), none⟩ : Clamp 1)) := rfl

end NormalForm.Core
