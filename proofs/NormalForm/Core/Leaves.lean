import NormalForm.Opset

/-!
# The leaves of an expression

What stands at them, other expressions put in for them, and other names for them.
-/
namespace NormalForm.Core.Hash

variable {α β γ : Type}

/-- The expression with another one for each leaf. -/
def fill (f : α → Expr β) : Expr α → Expr β
  | .lit q => .lit q
  | .leaf a => f a
  | .add x y => .add (fill f x) (fill f y)
  | .sub x y => .sub (fill f x) (fill f y)
  | .neg x => .neg (fill f x)
  | .mul x y => .mul (fill f x) (fill f y)
  | .max x y => .max (fill f x) (fill f y)
  | .div x y => .div (fill f x) (fill f y)
  | .call g x => .call g (fill f x)
/-- Another name for each leaf. -/
abbrev map (f : α → β) : Expr α → Expr β := fill fun a => .leaf (f a)
def leaves : Expr α → List α
  | .lit _ => []
  | .leaf a => [a]
  | .neg x | .call _ x => leaves x
  | .add x y | .sub x y | .mul x y | .max x y | .div x y => leaves x ++ leaves y

theorem map_id (t : Expr α) : map id t = t := by induction t <;> simp_all [map, fill]
theorem map_congr {f g : α → β} {t : Expr α} (h : ∀ a ∈ leaves t, f a = g a) : map f t = map g t := by
  induction t <;> simp_all [map, fill, leaves, or_imp, forall_and]
theorem map_map (f : β → γ) (g : α → β) (h : α → γ) (t : Expr α) (same : ∀ a ∈ leaves t, f (g a) = h a) :
    map f (map g t) = map h t := by
  induction t <;> simp_all [map, fill, leaves]

end NormalForm.Core.Hash
