import NormalForm.Core.HashLimits

/-!
# Which coordinates of a kernel are tied, read off its table

`Axes` takes as given what ties two coordinates. Here a tie is read off the table alone: each stored cell with its term. A
statement is a stored buffer, with the values that got a name, and a loop of a reduction as a store of its running value.
-/

namespace NormalForm

open Relation Core.Hash

/-- Each stored cell with its term. A coordinate is a buffer and a place in its cells. -/
abbrev Entries := List (Cell × Term)
abbrev Coordinate := Buffer × ℕ

/-- However the term is written, it loads the cell. -/
def Needs (t : Term) (c : Cell) : Prop := ∀ s, Equal t s → c ∈ leaves s

/-- The term of the stored cell `c` needs a cell that has `u` at the coordinate `y`. -/
def Reads (T : Entries) (c : Cell) (y : Coordinate) (u : ℤ) : Prop :=
  ∃ t, (c, t) ∈ T ∧ ∃ d, Needs t d ∧ d.buffer = y.1 ∧ d.place[y.2]? = some u

/-- `u` is a trip of the coordinate `x` of a stored buffer, at the cell `c`. -/
def At (T : Entries) (x : Coordinate) (u : ℤ) (c : Cell) : Prop := c ∈ T.map Prod.fst ∧ c.buffer = x.1 ∧ c.place[x.2]? = some u

/-- **A tie.** Each cell of the stored buffer loads the other buffer at its own trip `u` of `x`. And that load moves with `x`: some
cell at `u` loads there, and with another trip in the place of `u` it no longer does. -/
def Tie (T : Entries) (x y : Coordinate) : Prop := (∃ u c, At T x u c) ∧ ∀ u c, At T x u c → Reads T c y u ∧
  ∃ d v, At T x u d ∧ At T x v ⟨d.buffer, d.place.set x.2 v⟩ ∧ ¬ Reads T ⟨d.buffer, d.place.set x.2 v⟩ y u

/-- The stored buffers with a coordinate on the axis of `x`. -/
def over (T : Entries) (x : Coordinate) : Set Buffer := {b | ∃ q, (∃ u c, At T (b, q) u c) ∧ EqvGen (Tie T) x (b, q)}

/-- Two coordinates of one stored buffer are on one axis, so they cannot both be one loop of it. -/
def Flagged (T : Entries) (b : Buffer) : Prop :=
  ∃ q r, q ≠ r ∧ (∃ u c, At T (b, q) u c) ∧ (∃ u c, At T (b, r) u c) ∧ EqvGen (Tie T) (b, q) (b, r)

/-- The cell with its buffer renamed. -/
def under (name : Equiv.Perm Buffer) (c : Cell) : Cell := ⟨name c.buffer, c.place⟩

/-- Each entry of `T` is one of `U` under the other names, up to the laws. -/
def Within (name : Equiv.Perm Buffer) (T U : Entries) : Prop := ∀ e ∈ T, ∃ u, (under name e.1, u) ∈ U ∧ Equal u (map (under name) e.2)

/-- **The axes are of the meaning.** Two kernels whose tables are one, up to the laws and the names of buffers, have the same
ties, the same axes, over each the same stored buffers, and the same flags. -/
def Statement.ties_meaning : Prop := ∀ (T U : Entries) (name : Equiv.Perm Buffer), Within name T U → Within name.symm U T →
  let put (x : Coordinate) : Coordinate := (name x.1, x.2)
  (∀ x y, Tie T x y ↔ Tie U (put x) (put y)) ∧ (∀ x y, EqvGen (Tie T) x y ↔ EqvGen (Tie U) (put x) (put y)) ∧
    (∀ x, over U (put x) = name '' over T x) ∧ ∀ b, Flagged T b ↔ Flagged U (name b)

theorem equal_under (f : Cell → Cell) {s t : Term} (h : Equal s t) : Equal (map f s) (map f t) := by
  let A : Model Terms.Meaning := { symbols with load := fun c => .mk (.leaf (f c)) }
  have self (t : Term) : A.hash t = symbols.hash (map f t) := by unfold Model.hash; induction t <;> simp_all [map, Model.eval, A]; rfl
  exact (symbols_exact _ _).1 (by rw [← self, ← self]; exact A.one_hash h)

theorem map_under (name : Equiv.Perm Buffer) (t : Term) : map (under name) (map (under name.symm) t) = t := by induction t <;> simp_all [map, under]

theorem mem_under {f : Cell → Cell} {c : Cell} : ∀ {t : Term}, c ∈ leaves t → f c ∈ leaves (map f t) := by intro t; induction t <;> simp_all [map, leaves] <;> tauto

theorem ties_meaning : Statement.ties_meaning := fun T U name there back => by
  have cell {T U name} (h : Within name T U) {x u c} (a : At T x u c) : At U (name x.1, x.2) u (under name c) := by
    obtain ⟨m, b, p⟩ := a; obtain ⟨e, he, rfl⟩ := List.mem_map.1 m; obtain ⟨t, ht, _⟩ := h e he
    exact ⟨List.mem_map_of_mem ht, congrArg name b, p⟩
  have reads {T U name} (h : Within name T U) {c x u} (r : Reads T c x u) : Reads U (under name c) (name x.1, x.2) u := by
    obtain ⟨t, ht, d, need, b, p⟩ := r; obtain ⟨t', ht', eq⟩ := h _ ht
    refine ⟨t', ht', under name d, fun s hs => ?_, congrArg name b, p⟩
    have := need _ ((map_under name.symm t ▸ equal_under (under name.symm) (eq.symm.trans hs) :))
    simpa [map_under] using mem_under (f := under name) this
  have tie {T U name} (h : Within name T U) (h' : Within name.symm U T) {x y} (t : Tie T x y) : Tie U (name x.1, x.2) (name y.1, y.2) := by
    obtain ⟨⟨u, c, a⟩, own⟩ := t
    refine ⟨⟨u, _, cell h a⟩, fun u c a => ?_⟩
    obtain ⟨r, d, v, a, a', no⟩ := own u (under name.symm c) (by simpa using cell h' a)
    exact ⟨by simpa [under] using reads h r, under name d, v, cell h a, cell h a', fun r => no (by simpa [under] using reads h' r)⟩
  have axis {T U name} (h : Within name T U) (h' : Within name.symm U T) {x y} (t : EqvGen (Tie T) x y) :
      EqvGen (Tie U) (name x.1, x.2) (name y.1, y.2) := by
    induction t; exacts [.rel _ _ (tie h h' ‹_›), .refl _, .symm _ _ ‹_›, .trans _ _ _ ‹_› ‹_›]
  have axes x y : EqvGen (Tie T) x y ↔ EqvGen (Tie U) (name x.1, x.2) (name y.1, y.2) :=
    ⟨axis there back, fun t => by simpa using axis back there t⟩
  have own x : (∃ u c, At T x u c) ↔ ∃ u c, At U (name x.1, x.2) u c :=
    ⟨fun ⟨u, c, a⟩ => ⟨u, _, cell there a⟩, fun ⟨u, c, a⟩ => ⟨u, _, by simpa using cell back a⟩⟩
  refine ⟨fun x y => ⟨tie there back, fun t => by simpa using tie back there t⟩, axes, fun x => Set.ext fun b => ?_, fun b => ?_⟩
  · rw [← name.apply_symm_apply b, name.injective.mem_set_image]
    exact exists_congr fun q => (and_congr (own (_, q)) (axes x (_, q))).symm
  · exact exists₂_congr fun q r => and_congr_right' (and_congr (own (b, q)) (and_congr (own (b, r)) (axes (b, q) (b, r))))

end NormalForm
