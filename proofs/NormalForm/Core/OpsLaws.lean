import NormalForm.Core.Ops

/-!
# The laws of the table are the laws of the core

`Same` says when two extended expressions are equal by the table alone: each operation is what it is read as, each column
is a law, and the few laws between two operations of the core. It names no expansion. The theorem is that it is the same as
equality in the core after expanding. So the spelling of the core decides it, and the table adds no law and lacks none.
-/
namespace NormalForm.Core.Ops
open Statement
open Hash (fill)

/-- A reading over extended expressions, written with the operations of the table. -/
def write {α : Type} (f : α → Extended) : Expr α → Extended
  | .lit q => .lit q
  | .leaf i => f i
  | .add a b => .two .add (write f a) (write f b)
  | .sub a b => .two .sub (write f a) (write f b)
  | .neg a => .one .neg (write f a)
  | .mul a b => .two .mul (write f a) (write f b)
  | .max a b => .two .max (write f a) (write f b)
  | .div a b => .two .div (write f a) (write f b)
  | .call g a => .one (.call g) (write f a)

/-- A term of the core as an extended expression. -/
def back : Term → Extended := write .cell

/-- **Equal by the table.** -/
inductive Same : Extended → Extended → Prop
  | refl (x) : Same x x
  | symm {x y} : Same x y → Same y x
  | trans {x y z} : Same x y → Same y z → Same x z
  | one (o) {x x'} : Same x x' → Same (.one o x) (.one o x')
  | two (o) {x x' y y'} : Same x x' → Same y y' → Same (.two o x y) (.two o x' y')
  | three (o) {x x' y y' z z'} : Same x x' → Same y y' → Same z z' → Same (.three o x y z) (.three o x' y' z')
  -- an operation is what it is read as
  | reads_one (o x) : Same (.one o x) (write (operands x (.lit 0) (.lit 0) (.lit o.held)) o.read)
  | reads_two (o x y) : Same (.two o x y) (write (operands x y (.lit 0) (.lit o.held)) o.read)
  | reads_three (o x y z) : Same (.three o x y z) (write (operands x y z (.lit o.held)) o.read)
  -- the columns
  | commutes {o : Op} (x y) : o.commutative → Same (.two o x y) (.two o y x)
  | associates {o : Op} (x y z) : o.associative → Same (.two o (.two o x y) z) (.two o x (.two o y z))
  | repeats {o : Op} (x) : o.idempotent → Same (.two o x x) x
  | drops {o : Op} {q} (x) : o.neutral = some q → Same (.two o x (.lit q)) x
  -- the laws between two operations
  | like (p q x) : Same (.two .add (.two .mul (.lit p) x) (.two .mul (.lit q) x)) (.two .mul (.lit (p + q)) x)
  | zero_mul (x) : Same (.two .mul (.lit 0) x) (.lit 0)
  | scale_add (q x y) : Same (.two .mul (.lit q) (.two .add x y)) (.two .add (.two .mul (.lit q) x) (.two .mul (.lit q) y))
  | div_exact (x) {q} : ExactReciprocal q → Same (.two .div x (.lit q)) (.two .mul (.lit q⁻¹) x)
  | zero_div (y) : Same (.two .div (.lit 0) y) (.lit 0)
  -- an operation on literals is its value
  | add_lit (p q) : Same (.two .add (.lit p) (.lit q)) (.lit (p + q))
  | mul_lit (p q) : Same (.two .mul (.lit p) (.lit q)) (.lit (p * q))
  | max_lit (p q) : Same (.two .max (.lit p) (.lit q)) (.lit (Max.max p q))
  | div_lit (p q) : q ≠ 0 → Same (.two .div (.lit p) (.lit q)) (.lit (p / q))
  | call_lit (f p q) : f.value p = some q → Same (.one (.call f) (.lit p)) (.lit q)

/-! ### What is proved -/

theorem operands_congr {α : Type} {R : α → α → Prop} {a b c d a' b' c' : α} (h : R a a') (k : R b b') (l : R c c') (r : R d d) :
    ∀ i, R (operands a b c d i) (operands a' b' c' d i)
  | 0 => h | 1 => k | 2 => l | _ + 3 => r

theorem operands_map {α β : Type} (f : α → β) (a b c d : α) : (fun i => f (operands a b c d i)) = operands (f a) (f b) (f c) (f d) := by
  funext i; rcases i with _ | _ | _ | _ <;> rfl

theorem fill_congr {f g : ℕ → Term} (h : ∀ i, Equal (f i) (g i)) (t : Reading) : Equal (fill f t) (fill g t) := by
  induction t with
  | lit => exact .refl _
  | leaf i => exact h i
  | add _ _ a b => exact .add a b
  | sub _ _ a b => exact .trans (.sub _ _) (.trans (.add a (.mul (.refl _) b)) (.symm (.sub _ _)))
  | neg _ a => exact .trans (.neg _) (.trans (.mul (.refl _) a) (.symm (.neg _)))
  | mul _ _ a b => exact .mul a b
  | max _ _ a b => exact .max a b
  | div _ _ a b => exact .div a b
  | call _ _ a => exact .call _ a

theorem write_congr {f g : ℕ → Extended} (h : ∀ i, Same (f i) (g i)) (t : Reading) : Same (write f t) (write g t) := by
  induction t with
  | lit => exact .refl _
  | leaf i => exact h i
  | add _ _ a b | sub _ _ a b | mul _ _ a b | max _ _ a b | div _ _ a b => exact .two _ a b
  | neg _ a | call _ _ a => exact .one _ a

theorem back_fill (f : ℕ → Term) (t : Reading) : back (fill f t) = write (fun i => back (f i)) t := by
  induction t <;> simp_all [fill, back, write]

theorem expand_write {α : Type} (f : α → Extended) (t : Expr α) : Equal (expand (write f t)) (fill (fun i => expand (f i)) t) := by
  induction t with
  | lit | leaf => exact .refl _
  | add _ _ a b => exact .add a b
  | sub _ _ a b => exact .trans (.add a (.mul (.refl _) b)) (.symm (.sub _ _))
  | neg _ a => exact .trans (.mul (.refl _) a) (.symm (.neg _))
  | mul _ _ a b => exact .mul a b
  | max _ _ a b => exact .max a b
  | div _ _ a b => exact .div a b
  | call _ _ a => exact .call _ a

theorem fill_write (a b c d : Extended) (t : Reading) :
    Equal (fill (operands (expand a) (expand b) (expand c) (expand d)) t) (expand (write (operands a b c d) t)) := by
  simpa only [operands_map] using (expand_write (operands a b c d) t).symm

theorem expand_back (t : Term) : Equal (expand (back t)) t := by
  have same : fill .leaf t = t := by induction t <;> simp_all [fill]
  simpa only [back, expand, same] using expand_write .cell t

/-- **The table expresses every operation in the core:** an expression is, by the table, its own expansion. -/
theorem same_back (t : Extended) : Same t (back (expand t)) := by
  induction t with
  | lit | cell => exact .refl _
  | one o a h => exact .trans (.reads_one o a) (by
      rw [expand, back_fill, operands_map]; exact write_congr (operands_congr h (.refl _) (.refl _) (.refl _)) _)
  | two o a b h k => exact .trans (.reads_two o a b) (by
      rw [expand, back_fill, operands_map]; exact write_congr (operands_congr h k (.refl _) (.refl _)) _)
  | three o a b c h k l => exact .trans (.reads_three o a b c) (by
      rw [expand, back_fill, operands_map]; exact write_congr (operands_congr h k l (.refl _)) _)

/-- The table has every law of the core. -/
theorem same_of_equal {s t : Term} (h : Equal s t) : Same (back s) (back t) := by
  induction h with
  | refl => exact .refl _
  | symm _ h => exact .symm h
  | trans _ _ h k => exact .trans h k
  | add _ _ h k | mul _ _ h k | max _ _ h k | div _ _ h k => exact .two _ h k
  | call f _ h => exact .one _ h
  | add_comm | mul_comm | max_comm => exact .commutes _ _ rfl
  | add_assoc | mul_assoc | max_assoc => exact .associates _ _ _ rfl
  | add_zero => exact .drops _ rfl
  | one_mul x => exact .trans (.commutes _ _ rfl) (.drops _ rfl)
  | max_self => exact .repeats _ rfl
  | like => exact .like ..
  | zero_mul => exact .zero_mul _
  | sub => exact .reads_two ..
  | neg => exact .reads_one ..
  | scale_add => exact .scale_add ..
  | div_exact _ h => exact .div_exact _ h
  | zero_div => exact .zero_div _
  | add_lit => exact .add_lit ..
  | mul_lit => exact .mul_lit ..
  | max_lit => exact .max_lit ..
  | div_lit _ _ h => exact .div_lit _ _ h
  | call_lit _ _ _ h => exact .call_lit _ _ _ h

/-- The core has every law of the table. -/
theorem equal_of_same {a b : Extended} (h : Same a b) : Equal (expand a) (expand b) := by
  induction h with
  | refl => exact .refl _
  | symm _ h => exact .symm h
  | trans _ _ h k => exact .trans h k
  | one o _ h => exact fill_congr (operands_congr h (.refl _) (.refl _) (.refl _)) _
  | two o _ _ h k => exact fill_congr (operands_congr h k (.refl _) (.refl _)) _
  | three o _ _ _ h k l => exact fill_congr (operands_congr h k l (.refl _)) _
  | reads_one o a => exact fill_write a (.lit 0) (.lit 0) (.lit o.held) o.read
  | reads_two o a b => exact fill_write a b (.lit 0) (.lit o.held) o.read
  | reads_three o a b c => exact fill_write a b c (.lit o.held) o.read
  | commutes _ _ h => exact Ops.commutes h _ _
  | associates _ _ _ h => exact Ops.associates h _ _ _
  | repeats _ h => exact Ops.repeats h _
  | drops _ h => exact Ops.drops h _
  | like => exact .like ..
  | zero_mul => exact .zero_mul _
  | scale_add => exact .scale_add ..
  | div_exact _ h => exact .div_exact _ h
  | zero_div => exact .zero_div _
  | add_lit => exact .add_lit ..
  | mul_lit => exact .mul_lit ..
  | max_lit => exact .max_lit ..
  | div_lit _ _ h => exact .div_lit _ _ h
  | call_lit _ _ _ h => exact .call_lit _ _ _ h

/-- **Two extended expressions are equal by the table exactly where their expansions are equal in the core.** -/
theorem same_equal (a b : Extended) : Same a b ↔ Equal (expand a) (expand b) :=
  ⟨equal_of_same, fun h => .trans (same_back a) (.trans (same_of_equal h) (.symm (same_back b)))⟩

/-- **For the core itself nothing changes:** the table makes no two of its terms equal that were not. -/
theorem same_core (s t : Term) : Same (back s) (back t) ↔ Equal s t :=
  ⟨fun h => .trans (.symm (expand_back s)) (.trans (equal_of_same h) (expand_back t)), same_of_equal⟩

/-- **So the spelling of the core decides it:** they are equal exactly where their expansions are spelled as one tree. -/
theorem same_iff (a b : Extended) : Same a b ↔ spell (expand a) = spell (expand b) := (same_equal a b).trans (equal_iff _ _)

instance (a b : Extended) : Decidable (Same a b) := decidable_of_iff _ (same_iff a b).symm

end NormalForm.Core.Ops
