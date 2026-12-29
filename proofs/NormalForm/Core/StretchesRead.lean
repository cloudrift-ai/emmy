import NormalForm.Core.StretchesJson

/-!
# The text of a pair, read back

`proofs/stretches.json` holds text, and Lean computes a pair from the kernel that the text was written from. `read` goes the other way, from
the text alone. The build fails here where it does not give the kernel back. It reads only what `Written.code` writes.
-/
namespace NormalForm.Core.Stretches

/-- The words of a line: a name, a number with or without a part behind the point, or a sign. -/
partial def words : List Char → List String
  | [] => []
  | ' ' :: l => words l
  | '.' :: '.' :: l => ".." :: words l
  | '<' :: '-' :: l => "<-" :: words l
  | '=' :: '=' :: l => "==" :: words l
  | c :: l =>
    if c.isDigit then
      let (n, l) := (c :: l).span Char.isDigit
      match l with
      | '.' :: d :: rest => if d.isDigit then let (m, l) := (d :: rest).span Char.isDigit; String.ofList (n ++ '.' :: m) :: words l else String.ofList n :: words l
      | _ => String.ofList n :: words l
    else if c.isAlpha then let (n, l) := (c :: l).span Char.isAlphanum; String.ofList n :: words l
    else c.toString :: words l

/-- The names in force, each with its value. -/
abbrev Names := List (String × Body)

def natural (w : String) : Option Num := w.toNat?.map fun n => .lit n
def constant (w : String) : Option Body := match w.splitOn "." with
  | [_] => (natural w).map .number
  | [n, m] => do return .lit ((← (n ++ m).toNat?) / 10 ^ m.length)
  | _ => none
/-- Two whole numbers under a sign are one whole number. -/
def joined (sign : String) (x y : Body) : Option Body := match sign, x, y with
  | "+", .number x, .number y => some (.number (.add x y))
  | "-", .number x, .number y => some (.number (.sub x y))
  | "*", .number x, .number y => some (.number (.mul x y))
  | "/", .number x, .number (.lit k) => some (.number (.over x k.toNat))
  | "%", .number x, .number (.lit k) => some (.number (.rest x k.toNat))
  | "+", x, y => some (.add x y)
  | "*", x, y => some (.mul x y)
  | _, _, _ => none

mutual
/-- A value whose signs all bind at `least` or closer. -/
partial def value (names : Names) (least : ℕ) (l : List String) : Option (Body × List String) := do
  let (x, l) ← single names l
  more names least x l
partial def more (names : Names) (least : ℕ) (x : Body) : List String → Option (Body × List String)
  | [] => some (x, [])
  | sign :: l => match [("+", 5), ("-", 5), ("*", 6), ("/", 6), ("%", 6)].lookup sign with
    | some at_ => if at_ < least then some (x, sign :: l) else do
      let (y, l) ← value names (at_ + 1) l
      more names least (← joined sign x y) l
    | none => some (x, sign :: l)
partial def single (names : Names) : List String → Option (Body × List String)
  | "(" :: l => do
    let (x, ")" :: l) ← value names 0 l | none
    return (x, l)
  | w :: "(" :: l => do
    let (.number x, "," :: l) ← value names 0 l | none
    let (.number y, ")" :: l) ← value names 0 l | none
    if w = "min" then return (.number (.min x y), l) else if w = "max" then return (.number (.max x y), l) else none
  | w :: l => do return (← names.lookup w <|> constant w, l)
  | [] => none
end

def whole (names : Names) (l : List String) : Option (Num × List String) := do
  let (.number x, l) ← value names 0 l | none
  return (x, l)
/-- The place of a cell, up to the closing bracket. -/
partial def place (names : Names) (l : List String) : Option (List Num × List String) := do
  let (x, l) ← whole names l
  match l with
  | "]" :: l => return ([x], l)
  | "," :: l => do let (p, l) ← place names l; return (x :: p, l)
  | _ => none

/-- What is read so far: the loops that are closed, the one that is open, what the loop inside it adds, and the cell that is stored. -/
structure Reading where
  names : Names := []
  loops : List Loop := []
  head : Option Loop := none
  /-- The loop inside is open. -/
  deep : Bool := false
  added : Option Body := none
  out : List Num := []

/-- `total <- add(total, …) over loop`: the words of what is added. -/
def adds (total loop : String) (l : List String) : Option (List String) :=
  let (first, l) := l.splitAt 6
  let (middle, last) := l.splitAt (l.length - 3)
  if first = [total, "<-", "add", "(", total, ","] ∧ last = [")", "over", loop] then some middle else none

/-- One line, and the two behind it where it is a choice. -/
def Reading.step (s : Reading) (l : List String) (behind : List (List String)) : Option Reading := do
  let all (l : List String) : Option Body := match value s.names 0 l with | some (x, []) => some x | _ => none
  let named (x : String) (v : Body) : Option Reading := if (s.names.lookup x).isSome then none else some { s with names := (x, v) :: s.names }
  let close (x : Body) (out : List Num := []) : Option Reading := do return { loops := s.loops ++ [{ ← s.head with body := x }], out }
  match s.head, l with
  | none, "for" :: a :: "in" :: l =>
    let (.lit start, ".." :: l) ← whole [] l | none
    let (.lit stop, l) ← whole [] l | none
    if l ≠ (if s.loops.isEmpty then [":"] else ["seed", "=", "false", ":"]) then none
    return { s with head := some ⟨start, stop, .lit 0, 1, 0⟩, names := [(a, .number .a)] }
  | some head, "for" :: "b" :: "in" :: l =>
    let (low, ".." :: l) ← whole s.names l | none
    let (high, [":"]) ← whole s.names l | none
    let inner ← match low, high with
      | .lit 0, .lit n => some n
      | low, .add low' (.lit n) => if low = low' then some n else none
      | _, _ => none
    return { s with head := some { head with inner := inner.toNat, low }, names := ("b", .number .b) :: s.names, deep := true }
  | some _, "O" :: "[" :: l => do
    let (p, "=" :: l) ← place s.names l | none
    close (← all l) p
  | some _, "t" :: _ => do return { s with added := some (← all (← adds "t" "b" l)), deep := false }
  | some head, "s" :: _ => do
    let (a, _) ← s.names.find? (·.2 = .number .a)
    let l ← adds "s" a l
    match s.added with
    | some x => if l = ["t"] then close x else none
    | none => if head.inner = 1 then close (← all l) else none
  | some _, x :: "=" :: "load" :: buffer :: "[" :: l => do
    let (p, []) ← place s.names l | none
    named x (.load (← ["X", "Y", "Z", "V", "W"].findIdx? (· = buffer)) p)
  | some _, x :: "=" :: "call" :: "g" :: "[" :: "X" :: "]" :: "(" :: l => do
    let (p, [")"]) ← whole s.names l | none
    named x (.call p)
  | some _, [x, "=", "select", ":"] => do
    let [y :: "when" :: test, [z, "when", "true"]] := behind | none
    let (p, sign :: l) ← whole s.names test | none
    let (q, []) ← whole s.names l | none
    if sign ≠ "<" ∧ sign ≠ "==" then none
    named x (.choose (sign = "==") p q (← all [y]) (← all [z]))
  | some _, x :: "=" :: l => do named x (← all l)
  | _, _ => none

/-- The lines of a kernel, each with the spaces ahead of it. -/
def Reading.run (s : Reading) : List (ℕ × List String) → Option Written
  | [(0, [])] => if s.head.isNone ∧ s.out ≠ [] then some ⟨s.loops, s.out⟩ else none
  | [(0, ["O", "[", "0", "]", "=", "s"]), (0, [])] => if s.head.isNone ∧ s.out = [] then some ⟨s.loops, []⟩ else none
  | (n, l) :: rest => do
    let depth := if s.head.isNone then 0 else if s.deep then 4 else 2
    if n ≠ depth then none
    match l, rest with
    | [_, "=", "select", ":"], (m, x) :: (m', y) :: rest => if m = depth + 2 ∧ m' = depth + 2 then (← s.step l [x, y]).run rest else none
    | _, rest => (← s.step l []).run rest
  | [] => none

/-- **The kernel of a text,** where the text is one that `Written.code` writes. -/
def read (text : String) : Option Written := do
  let sub := "sub g(i in 0..1000) -> x:\n  x = load X[i]\n"
  let calls := text.startsWith sub
  let lines := (if calls then text.toList.drop sub.length else text.toList).splitOn '\n'
  let K ← ({} : Reading).run (lines.map fun l => ((l.takeWhile (· = ' ')).length, words l))
  if K.loops.any (·.body.calls) = calls then some K else none

-- **Each text of the file is the kernel that its row was computed from.**
#guard (apart ++ nested ++ saidNo ++ counted ++ together ++ lost).all fun (_, K, L) => read K.code = some K ∧ read L.code = some L
-- A range that is written without its start is another kernel.
#guard (saidNo.drop 6).all fun (_, K, _) => K.code.contains "for b in a..a + " ∧
  ((read (K.code.replace "for b in a..a + " "for b in 0..")).map fun K' => decide (K' = K)) = some false

end NormalForm.Core.Stretches
