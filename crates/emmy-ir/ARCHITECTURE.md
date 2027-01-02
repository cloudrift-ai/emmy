# The statement and expression vocabulary

`emmy-ir` implements what `emmy/compiler/ir/stmt` and `emmy/compiler/ir/expression.py` export: the expression types and
their text, the statement types, `Body`, the body text, the statement protocol, value numbering, identity and body
normalization. Pure Rust, no Python in it, so `cargo test -p emmy-ir` runs it alone, and the tests of the normalization
steps sit beside the steps there. The extension beside it, `emmy-ir-py`, is the `emmy.emmy_ir` module those two Python
packages re-export from (and `ir/pure`, from the `emmy-pure` crate beside this one, which holds the pure terms over this
vocabulary: `crates/emmy-pure/ARCHITECTURE.md`); `make setup` builds it into the package like the runtime extension. It
exports the entry points of normalization and the steps a pass calls on its own, which
`tests/architecture/test_layering.py` lists (`_STEPS`), and no other step; the lambda normalization among them
(`normalize_lambda_body`) is `fragment_order`, then `canonical_values`. Design: `ir/ARCHITECTURE.md` owns what a
statement, a body and a body's normalization ARE; this file says how the crate holds them.

## Layout

The modules stand in a tower: each imports only the ones below it (`field`, `statement` and `body` aside, which define
each other's types), from the interned names and the expression tree at the bottom, through the operation table, the
dtypes, the axes, the field types, the statement declarations and `Body`, the protocol, the text, the ordering
constraints and the value numbering, to `normalize/` (the entry points and the readers, one module per reader),
`identity.rs` (the exact identity) and `fingerprint/` (the key). Every file imports what it uses by name; no child
module takes its parent's imports.

## Data

- A name is an interned symbol (`name.rs`); a tuple of names, expressions or axes an `Arc<[…]>`; an expression an
  `Arc<Node>` (its tree with its height); a body an `Arc<BodyData>`. A rebuild that changes nothing returns the object
  it was given, so every walk tells a change by pointer and a Python wrapper can hand back the same object.
- **Names** (`name.rs`): a name is its text, kept once in one process-wide table that never frees (`Name::new`,
  `From<&str>`), so equality and hashing compare the pointer, a copy is a word and `Deref<Target = str>` costs nothing;
  a name orders by its text, as the canonical order sorts names and as every digest spells them (`Key::Str` holds a name
  and feeds its text bytes), so an interned name moves no identity. Only names are interned: a text that is digest
  material and not a name (a body's text, a statement's spelling, an axis header) is a `Key::Text`, which hashes the
  same bytes and is kept by no table.
- **Expressions** (`expr/`): seven expression types declared once in the `with_exprs!` macro (the variant, its Python
  class and its fields), which generates the `enum Expr`, the walks every expression type answers through its fields
  (children, height, the rebuilds) and, in the extension, the classes with a getter per field. An operation over its
  operands is one node, `Apply(ElementwiseOp, args)`, whether the table knows the operation or only a renderer does,
  and whether the text spells it as an operator or a call is the printer's concern; Python sees an operator over two
  operands as `BinaryExpression` (`op`, `left`, `right`) and every other application as `FunctionCallExpression`
  (`name`, `args`), two views over the one node. The printer and the
  reader (exact inverses, the text being the one wire and structural form), substitution, renaming, the simplifier under
  a `SimplifyCtx` of ranges and symbolic bounds, the range analysis, the affine form. The range of a select is the
  hull of its branches, each under the side of its test it is read on (`SimplifyCtx::assuming`), so a clamp stays
  under its bound and the simplifier decides a test of a clamp in the kernel written out as it does once the clamp
  is a subroutine's parameter. The hull is sound and can be loose, which the simplifier may read and a workspace's
  extent may not: `exact_range` takes a select case by case. A test of whole-number sums that the ranges do not
  decide one comparison at a time is decided all the same (`presburger::decided`): comparisons joined by `&&` and
  `||`, over sums of coordinates, quotients and remainders by a number, leasts, greatests and choices. It is read as
  constraints and the Omega test says whether whole numbers satisfy them, at a cost the ranges do not grow. So the
  simplifier folds a test that always holds, a choice that is one of its sides wherever the other is taken, and a
  least or a greatest one side of which is never past the other. The integer polyhedron asks the same decision
  whether a point is left and what its constraints imply, and a select asks it which of its branches are reached
  where the tests ahead failed: nothing else decides a test. Its own test holds it to a listing: random tests of
  such sums at sizes small enough to ask at every point, where what it tells is what the list of values tells. A
  literal keeps Python's number
  model (`Num`: int, float or bool, equal by value) because a stored kernel's text spells it that way, and is typed by a
  `LitType`. Integer rewrites are checked: a product that would overflow declines the rewrite rather than fold wrong.
  The two kinds of scalar arithmetic the IR has are the two expression classes (`ExprClass`), each a predicate over the
  operation table that every node of an expression must satisfy, one inside the other: `Value` admits every operation
  (the table's, and a spelling only a renderer knows) over any operand (SSA names, axes, GPU built-ins, literals of any
  type, select, cast, a buffer's flat index), and `Index` is its restriction to integer arithmetic over integer operands
  (the affine operations, division and remainder, minimum and maximum, the comparisons and logical operators, the
  bitwise operators and shifts). Every expression field declares the class it admits beside its
  roles (`index: Exprs [EXPRESSION | READS] : Index`, a record's fields their own), a field has a class exactly when it
  plays `EXPRESSION`, and construction refuses a value outside it, naming the field. The text spells an operator by
  its infix, a negation as the prefix `-x` (over a literal it stays the call `negative(3.0)`, which the reader would
  otherwise take as a signed number), every other operation as a call; a name that is a word of the reader's grammar
  (`load`, `for`, `step`, …) is written between backticks wherever it stands, on a statement line or inside an
  expression, so the reserved words are the expression layer's.
- **Statement types** (`statement.rs`): every statement type is a struct declared once in the `with_statement_types!`
  macro — its fields, each with a type, the roles it plays (`DEFINES`, `READS`, `EXPRESSION`, `AXIS`, `BODY`, `STMTS`,
  `TERM`, `RECORD`, …) and a default — and the Python extension generates its classes from the same list.
  `define_statement_types!` turns the list into the structs, the `enum Statement`, the `enum StatementType` (one variant
  per statement type, with its name, layer and fields; what `Statement::ty()` returns and what a body's type queries and
  the reader take) and, per statement type, the role-driven walks (`visit`, `rewrite`, the header fields the text
  prints). Roles are a `Roles` set and a statement type's flags a `StatementFlags` set, two types that cannot be
  mistaken for one another. `KW_ONLY`, a constructor property, is declared beside a field's roles and lands in the
  field's `kw_only`, not in the set. A statement type is a block when a field of it plays `BODY`. The accessors every
  statement type has (`op`, `dtype`, `name`) are the `Field` trait's: a field type that is one answers, every other
  field's default is none. A test pins the digest of the declaration list, the names and field orders every stored text
  spells.
- **Fields** (`field.rs`): one trait, `Field`, every field type implements: how it is visited and rewritten by role,
  spelled on a declared statement type's header and read back by its `FieldType`. A record (`SelectBranch`,
  `FragmentArg`) is declared in the same list with a layer of its own, a struct whose own fields play roles and a
  `Field` of the statement type that holds it. Every closed set of spellings the crate branches on is an enum declared
  with `closed_set!` (one text per variant, `Display` and `FromStr` over them, a test pinning every text, since each is
  a stored spelling or identity material): the dtypes (`DType`, `dtype.rs`, with the promotion rule; the extension
  exports the set as `DTYPES` and a Python test holds it equal to the `DataType` registry), the literal types
  (`LitType`), the GPU built-ins (`expr::Builtin`), the expression types (`ExprType`, generated from the one expression
  list; the digest spells a node by it), the digest's other tags (`numbering::Tag`) and a fragment's layout and role
  (`fragment::Layout`, `fragment::Role`, which the lane-to-element table is keyed on). A cast's target is `CastTarget`:
  a literal type the simplifier folds through, or any other C type the renderer spells. A value the crate only carries
  stays a name: a slab's swizzle, a tile's raster orientation. An elementwise operation is
  `ElementwiseOp::Known(Operation)` or `ElementwiseOp::Other(name)`, a spelling only a renderer knows; the dtype
  promotion reads an `Other` as an operation with no property, so an fp8 or fp4 conversion promotes its operands as one
  with no integer form. A spelling that means a known operation (`ALIASES`: `sum` for `add`, `amax` and `max` for
  `maximum`, a right shift's two names) is that operation from construction on, on both sides of the extension, so a
  fold spelled `max` selects as `maximum` does. The known operations are one declaration (`operations!` in
  `elementwise.rs`): each variant with its spelling and its properties, which generates the enum, its
  `Display`/`FromStr` pair and the table `OPS` the enum indexes, one `OperationInfo` row per operation (where it lives —
  in the values of a loop kernel, in an index alone, or below Loop IR — commutative, associative, the neutral element,
  integer arithmetic, whether it copies or selects its operand, its affine role, its host evaluator, its infix spelling
  and precedence). An approximate instruction is an operation of its own, named after the exact one (`exp_fast`,
  `divide_fast`, `sqrt_fast`, …): the same function and the same host value, a faster instruction with a documented
  error on a device. Every reader of an operation's nature (the affine fold, the alias reads of placement and the ties,
  the dtype promotion, the Python tables) reads a property; none matches a name. The neutral element is the real one
  (`-inf` for a maximum) and `seed` is what a kernel initializes with, the bounded stand-in `±1e30`. A string of any of
  these sets exists where the text is read or written, at the Python boundary, and nowhere else.
- **Axes** (`axis.rs`): `Axis` (name, `Dim`, window), equal by name and extent as the Python class is; the window is
  provenance. `Range` is where an axis walks, a start and an exclusive end, with the few questions every reader asks
  of one: its trips where it fixes them, the interval the axis stays in, and the simplification context inside the
  loop. A `Loop` holds its range as a field and a `Fold` as a stored part. A `Loop` may also state a `step`, how far
  its axis moves each trip: a kernel loop takes one where the threads of a block stride through an axis, and a Loop IR
  body states none. The Python `Axis`, `Dim`, `DataType` and `ElementwiseImpl` objects stay Python classes: a
  statement holds a name (or an axis's parts) and the extension makes the object on first read.

## Protocol and body

`protocol/` writes the statement protocol once over the roles: `deps`, `defines`, the buffers, `expressions`,
`bound_axes` / `binds_axes`, `nested` / `with_bodies`, `try_map_expressions` / `with_expressions`, `rename_buffers`
(one `Renaming` per body, so a subroutine two calls share is renamed once; the body's renaming and `coalesce` live
here too), and `rewrite` behind
`rename` (α, through binders) and `substitute` (β, hygienic: a mapping a statement's own binder shadows is dropped for
its subtree). The three members no role gives are stated by statement type there: an `Accum`'s reduced axes follow a
splitting substitution, and a `Let` and a `Call` read buffers inside an expression or through a subroutine. A loop
that stops early stops at a value bound ahead of it (a `Let`), which its `end` and the statements of its body read
like any name; the loop implies no name of its own. A statement type that checks itself is flagged `CHECKED` and does
so over its own
fields (`validate`); `Statement::check` dispatches on the flag, and `finished` runs it for every constructor: the checks
Python's `__post_init__` made.

`body.rs` is `Body`: the statements, a content hash, and every def-use reading computed once on first use and kept
with the body (`definitions`, `defined`, `free`, `buffers`, `defined_states`, `escaping_states`, `local_defs`,
`free_ssa`, `axis_names`, `ssa_uses`, the filters by statement type), plus the walks (`try_map`, `try_map_stmts`,
`walk`; `map` and `map_stmts` are the same walks with an error type that has no values, and the extension calls the
fallible ones with a Python function and `PyErr`), `backward_cone`, `pruned` and the topological order, which ranks by
any ordered priority. `rebuilt` returns the body itself when a step hands back its own statements, so a step that
changed nothing keeps the readings. `StmtRef` names a statement by the body that holds it and its position, which is
what the numbering and a Python-side cache key on. `Subroutine` is the shared reduction body a `Call` names, compared
by object.

## Text

`text/` prints and reads the body text `ir/ARCHITECTURE.md` specifies: a clause per shared statement type, the generic
`StatementType(field=value, …):` form over the declaration for every other statement type, subroutines ahead of their
callers. The reader is a `Parser` over the expression tokenizer with the statement punctuation added. An error names its
line.

## Numbering, identity, normalization

`numbering/values.rs` is the value numbering (`value_numbers`), and `block.rs` the number of a body and of one of its
statements. It orders the statements of a pure fragment (`fragment_order`) and says whether two subroutines are one.
Statements are keyed by their position in the body they sit in (a `StmtRef`), so a body that holds one statement object
twice numbers it twice and nothing is copied first; digest
material is a `Key` tree hashed with BLAKE3 (`Number`, 128 bits), and every order is by `Key`'s total order. A value
carries its parameters to every statement that reads it, so a `Param` is shared, not copied, and keeps a fingerprint;
inside a key it hashes, compares and orders as the key it holds.

**The order reads no size.** Identity is a hash of everything a value is, sizes included; an order is never by a hash.
Two keys compare by their shape first, which is all they are with every literal left blank (an extent, an offset, a
multiple, a constant: `Key::Literal`), and then by those literals, as numbers, in the order the shape holds them. A
`Number` keeps the key it was made of and is compared by it, and passes over what two numbers share by the hash of the
key or of its shape. So the same program at another size has its statements, operands, parameters and loops in the
same order. A call is numbered by what its subroutine computes, never by its name, which is a hash. One case stays open
by nature: two things of one shape where a size is compared with a constant of the program.

The operands of a commutative operation that share a number take the order whose layout key is least under a
bounded search: every order is tried while the groups allow at most 7! of them, generated in place, and a larger
operation takes the order built position by position: canonical and independent of the input order like the full
search's, but not always its minimum.

Two things are taken of a body and they are apart. What it is written as is its normalization, and no particular body is
owed for a kernel. What it is told by is its key, which reads the body and writes none.

**What a body is written as** (`normalize/plain.rs`; `normalize_body` and `written_out` are one step). Three things are
owed: the body stores what the kernel stores, it is a function of its input, and every load stands behind the store of
its cell. The steps are few, and each is right by itself:

- *Named.* Each name is read as the one value it means (`distinct_names`): a value stands ahead of what reads it, and a
  binding that hides another one takes a name of its own. A read takes the binding before it, or the first one where
  none is before it. The key reads a body the same way.
- *Rolled.* A chain of values that are one step taken again is one recurrence (below).
- *Expanded.* Each call of a plain value is the body of its subroutine at the call's arguments. A recurrence's call
  stays, since its steps are a loop, and so does a value of its steps.
- *One trip.* A loop of extent one is its body at that trip.
- *Simplified.* Every expression is simplified under the ranges around it, and a choice is told which of its branches
  are reached. A choice that loses a branch of a wider type is read through a value of the type it had.

No loop is joined, turned or reordered, no statement moves, no sum is put in its affine form, and no repeated value is
named. So two spellings may be two bodies.

**The roll** (`normalize/roll.rs`). Fusion joins an unrolled recurrence as subroutines that call each other. A link is
a state written with what stands between it and the state before expanded, so that it calls that state and, beside it,
only what is computed of none, or of the value the chain starts from: every row of a substitution may read a row of
its matrix. A state may be a value the kernel stores: the last one often is. A run of links is a recurrence where they
are one body with one whole number in it: their texts are the same once every name is replaced by the order it is
first met in and every whole number on a coordinate by a hole, and the numbers of each hole move by one stride. An
index with no number beside its terms has the number zero. The step is that body, the seed the state ahead of the run,
and a call of the k-th link a call at step k.

A link may also call older values beside that state: every row of a substitution may read a row of the matrix it
starts from, and a chunk of the keys may have the shape of the state by chance. Such links are asked for only where no
other chain is left, and only where the chain would compute a state more than once. The state before is then the
nearest subroutine of the same parameters. Links of one text read the same older values, since a text names what its
link reads that is older than the state before.

The ends of a run are often written another way: the first row of a triangle is one cell and has no loop. Such a link
belongs to the run where the step at its place is the same kernel, told by the key. The key does not tell which cells
a kernel reads, and a load runs where a test throws its value away too, so the step is taken there only if it reads no
cell outside those its neighbour or the link itself reads. A first step that reads a buffer where the others read the
state starts the recurrence from that buffer. So a chain starts at the same link whatever its ends look like.

A run inside the step of another is rolled first. The recurrences it leaves, one in each outer step, are then merged
into one with the outer step among its cells, and the outer steps are one body again. A value a step computes beside
its state that something outside the steps reads is a subroutine of its own, a value of the step. A reader behind the
last step, or one at the first, may compute that value from the state the steps leave or start from: it calls the
value too, which then has one place more than the recurrence has steps.

Which runs are rolled follows from what they compute. A run is a recurrence where writing it out would compute a state
more than once: a step reads the state before twice or at a cell that is not its own, or something beside the next
step reads a state. Any other run is the operations it is, a sum of four terms among them, and is rolled only where
the body does not end written out.

**Copies under a test.** The outputs of a chain's steps, stacked, are a choice that takes one copy at each trip of a
loop. Where the copies are one body with a whole number that moves by one stride (`normalize/stacked.rs`), they are
that body at the trip, and the choice goes. The first copy may read what a recurrence starts from where the others
read its state: that is the recurrence a step ahead of its first, as everywhere. Each trip must have a copy of its
own, so a choice between blocks of a flat coordinate stays, and so does one where a copy is another computation. It
takes copies away and adds no work.

**A bound on writing out.** A body written out may hold 256 statements (`WRITTEN_OUT_RATIO`) for each statement of the
kernel and of the subroutines it reaches, a long place a subroutine is called at counting as statements too. Past it the
body is an error, since a chain read at two cells doubles at every link and would not end.

**The readings beside it.** `steps_written_out` computes the values of a recurrence's steps where they are read.
`stored_subroutine` gives the value a loop stores as a subroutine of its cell, where each entry of the cell is a loop or
a number. `reductions_outlined` (`normalize/outline.rs`) is the kernel a cut reads: each reduction, and each value that
reads fewer coordinates than its reader or goes into two computations, a call of a subroutine over what its body reads.
What the other parameters tell is no parameter: two query heads that share a key head read it as half their own number,
so a score is over the query heads and not over the key heads beside them, and a column tells the block of columns a
scale is read for. A value is over the cells its reader loads and not over a wider box: read at a head and at the key
columns of that head's group, it is over the heads and one group's columns, also where the reader has head and column in
one loop. A subroutine is named by a hash of its text (`normalize/subroutines.rs`), so two spellings of one value are
two subroutines. What it defines is named by the order it is first met in: a process holds one object for one content,
and the names of the first body it met would make every later kernel follow what the process lowered before. One content
at two expected sizes of a symbolic axis is two objects, for the same reason: a kernel reads its features, and the sizes
its rows are stored at, off the axes. Two subroutines that are one value over the same cells, as a value of a
recurrence's step and the same value behind the steps, are one (`normalize/one_value.rs`): the text of the value written
out, its parameters named in the order it reads them, says so. A value over some of the cells of another one stays a cut
of its own, and `parts_of` says which cells they are: the whole value's text with the part's cell in the place of its
parameters, simplified under the ranges of the part, is the part's text, and the cell lies inside the whole. A cut that
stores the whole value reads the part there. `loops_in_their_digits` returns the body as it is. None of them is a step
of the body a kernel is written as, and no identity reads one.

**The exact identity** (`identity.rs`) is a hash of the body's text with every name replaced by the order it is first
met in, without the size hints and with the type of each buffer. A name a subroutine defines is numbered within that
subroutine. Two bodies of one computation in two spellings have two.

**The index of a load, as its uses have it** (`normalize/masks.rs`, entry point `read_where_used`). A step under a mask
reads a state at `mask ? i : 0`. The body keeps the choice; a schedule asks which cells are read, so it takes the body
with each load of a buffer the body stores at `i`, wherever every use of the value stands under the mask. The uses of a
value are the choices between it and a store, each with the tests it stands under, and the decision of whole-number sums
(`expr/presburger`) says which side of the index's choice they take. The index must be a cell of the buffer at every
trip, since the load still runs where nothing uses it. A test on a loop a fold runs over says nothing of what the fold
read at an earlier trip. A choice loses the sides no use of it takes in the same way.

**The loops of a kernel, shared** (`normalize/levels.rs`, entry point `loops_shared`). Fusion stands the nests of a
kernel side by side, and a schedule reads what the loops hold: the grid is the loops around every output, and two folds
over one range are one fold with two states. This reading makes every loop one with another that may be one with it.
Legality is the only test: the second loop reads no total of the first, no cell changes hands between a later trip of
the first and an earlier trip of the second where one of them stores it, and what stands between the two goes ahead of
both or behind both. The decision of whole-number tests answers for the cells, and what it does not tell is not joined.
Loops that move along one coordinate of one buffer are taken together first, those of a fold by the cells it loads, and
then loops that are only as long. A loop inside a nest is brought outside it only to be shared, with the values ahead of
it computed again inside it; a later cut removes work that adds. So of either kind a loop that stands outside no fold
ahead of it in its nest is taken first, then the one that most nests have, then the one met first. Of several loops it
may equally stand with, a loop takes one of its own kind, a store with stores and a fold with folds. A value, a fold
included, stands outside every loop it does not read (`once::work_moved_out`), so a norm sums each row once. One of
coordinates and constants alone costs nothing where it is read and stays there: the lift finds a mask's test, and what a
prefix is stored through, with what they are made of. It leaves a loop only as a copy, with a value that reads it. A
load stays in a loop that may take no trip, and a named size is not known to be one or more: nothing refuses an empty
input. The two steps are taken in turn until neither changes the body. Then a loop may be the blocks of a longer one
(`normalize/blocks.rs`): where one store takes a row by 32 blocks and another by the 256 values in them, and the second
reads its block at `x / 8`, the longer loop is a loop over the blocks around one over the places in a block, and the
outer is the loop of the first store. What is computed once a block then leaves the loop of the places. It is done only
to share a loop, only by a number the loop divides its trip by, and only between stores: the loops of a fold are one
axis to a schedule. The two nests walk one buffer at one coordinate: at the whole of it in the one and at its block and its place in the other, or both at the block. The parts of a loop are made one loop first (`normalize/parts.rs`): where the polyhedron that covers
them (`normalize/cover.rs`) has as many points as they have together and no two overlap, all of them or none. It is no
step of normalization, and the key of the body it returns is meant to be the key of the one it took. The Tile lift calls
it. The body it returns stores the same cells with the same values and reads each name where it is bound, or it answers
an error; its tests hold drawn kernels to a run in the order written.

**A key is the text of what a kernel stores** (`fingerprint/symbol.rs`). The kernel is run once with a symbol in place
of every value, and each symbol has one form, held exactly. A value is a literal and terms with rational coefficients. A
term is a product of sorted factors, and a product of sums stays one factor, since a value that rounds gives another
number when it is multiplied out. A whole number of an index does not round, so there a product is multiplied out. What
no law reads is an atom: a trip, a size, a load at a place, a quotient, a maximum of a set, an operation on its
operands, a fold. Every part is held once in a table, so two values are one where their numbers in the table are one,
and a hash only settles an order. A coefficient is a pair of machine words, or a long number where it does not fit
(`fingerprint/ratio.rs`): a literal is a float, and is held as the number it is.

**A key keeps every trip free** (`fingerprint/free.rs`). A symbol stands in place of the trip of a loop, and the body
runs once at it. While a loop is read its trip takes the next number behind those of the loops open around it, so no two
trips that one value may read are one symbol. A test that the ranges do not settle is a value of its operands, and so is
every choice, so a run takes no side and no test cuts a loop. A loop that only folds is run once for each set of values
its names hold, whatever its names are: a kernel written out holds one sum at every place that reads it. A load of a
buffer the kernel stores is refused.

**A fold is one however its loop is written** (`fingerprint/fold.rs`). A sum goes to each term by itself, and a term
that the trip does not move is taken as often as there are trips. For the others there are three rules, each a law about
values that writes no body:

- *Shifted and turned.* The trip is counted so that a place of the term reads it bare and forward. Where several places
  offer a way to count, the least value decides. A place inside a digit offers one only where no other does.
- *Cut.* A sum from `a` to `b` is `S(b) - S(a)`, with `S(n)` the sum of the first `n` trips. Two maxima whose ranges
  meet are one, and a fold that its own loop reads goes on where the state before it stopped. All three need as many
  trips as the count says: where a loop may have an end ahead of its start, it is told by its first trip and its count.

- *Cut at a test.* A sum over a range of numbers whose term asks a test of the trip and numbers alone is cut where the
  test turns, so a choice by the trip is the loops of its answers. Only the products that a test changes are cut. A part
  of up to 8 trips is written out, as a loop of that length is.

The loop then takes its last number, one more than the largest of the loops in the term that read its trip. Two loops
changed over with each other keep two keys: a match lost, and never two kernels joined.

**What a loop leaves in a fold is told by the folds it is computed from** (`fingerprint/free.rs`, `groups_of`). A loop
whose folds read each other is run for each fold with the group of that fold, as a loop is run for each store: the fold,
then the folds that the statements it is computed from fold, as they are written. Only those statements are run, and the
fold takes what its own group leaves in it. So one loop of two sums that both read a running maximum, and a loop for
each sum with the maximum again, are one kernel, which is what the cut's reading writes. A fold whose group is itself,
and reads nothing it folds, is a plain fold of the loop, rounded as one; an update that goes on from another name starts
from it at every trip and is none. A loop that goes on from an earlier one starts each fold of a group from what that
group left in it, where the folds then go on, so a loop cut in two is one loop for a fold if the folds it reads go on. A
step that does not read the trip goes on wherever the second part starts. The order the other folds of a group are
written in is still part of the key: a match lost for a group of three or more. A loop that stores and reads what it
folds takes all its folds together, as does one where a statement of a group reads a fold outside it.

**A choice is told by its answers** (`fingerprint/symbol.rs`). A test is one or nought, so a product with one is what
each answer makes of it, exact at every type, and `f * (x - y)` is `f * x - f * y`. A choice and the opposite choice are
one then, and so is a choice in a choice whichever is asked first. Which side a test is held from follows a hash of what
moves in it, so a test in a term offers a way to count the loop from both sides, and of two tests of one line that a
product holds only the stronger one stays.

**The type goes into an operation.** An operation is computed at `f16` where its operands and its value are, and at
`f32` everywhere else. A chain of products or of sums at `f16` is one collection in any order, and it is another value
than the chain at `f32` converted behind it: the text has a word for each. Nothing is computed at `bf16`, so a chain
there has a conversion at every step. A sum over a loop that states no type holds `f32` whatever its terms are, and one
that is converted at every trip is refused.

**A slice of an axis marks the kernel.** A loop's window says nothing of a value. But a kernel that is one block of a
split over workgroups is offered no second split, so each store of the text says which slices the loops of the kernel
walk: the extent of the axis, and whether a split made it. It is the kernel that is marked and no loop of it, since two
loops may be one.

**Short loops are run whole.** A loop of up to 8 trips (`WHOLE`) is run trip by trip, however many copies of a statement
that makes. So loops of 2 and 4 trips go the way of one of 8, and a sum written out is the sum of its loop.

**When a comparison is settled.** What is known of the difference of its two sides is a sum of symbols, each with
a least and a most, and bounds of the whole. It is settled where an end of that settles it, or where one does with the
trips put at the ends of their ranges, the innermost first. Bounds of the whole that were known with a trip in it are
dropped when the trip is replaced. Everything else, a range that may be empty included, leaves the test open.

**A test that turns at the end of its range asks for that end** (`negative` in `fingerprint/free.rs`). Where the
difference of the two sides is at most nought at every trip, it is below nought wherever it is not nought, and where
it is at least minus one it is below nought where it is minus one. So `7 < i` over nine rows is `i == 8`, and every
spelling of the last row or the first is one. This holds inside the range only: a recurrence read past its end is
refused as before.

**A row that a test pins is read at its number** (`read_at_pins` in `fingerprint/fold.rs`). Under `i == 1` the row `i`
is the row 1, so in all that the test is multiplied with the number stands for the coordinate. It is done once, over
the value a store leaves, and for the coordinates of a stored cell alone. A loop's own trip has another rule, the cut
of its fold where a test turns, and the two would work against each other. The number reads no trip: `i == j` does not
put one coordinate for the other, since that may join two kernels that are two. One key does not say that two kernels
read the same cells: `X[3]` at every row reads past the end of two rows, and `X[i]` under `i == 3` never does. A
reader that takes the code of one for the other has to ask that by itself. `Core/TestedTrips` in the proofs has both
laws.

**What a run remembers and shares.** A value of a step is remembered under the recurrences being run. A loop with the
name of one around it takes a name of its own first (`nest::own_names`). A name that a trip binds by a value and that
the loop folds is refused. A fold starts from what its first update says. A loop whose fold is started again or gone on
with by a loop within is not split in digits, and one whose fold is started again is a state that each trip carries.

**A recurrence is told by what holds in the ranges of its places.** The text does not say the ranges: inside them the
value at a place is the same whatever they are. A read that may lie outside them is refused, since a test in the step is
settled by them.

**Two stores may meet unless a coordinate tells them apart at every trip.** Beside a loop that moves the cell through
no sum, as a loaded place does, only two starts that are plain numbers do. Such a loop is refused where no coordinate of
the cell reads its trip: every trip stores it.

**A run over every cell is on numbers, and is what the key is held to** (`fingerprint/every.rs`,
`fingerprint/model.rs`). It shares the reading of the statements with the key and none of its values: four numbers
modulo a prime stand for each value, with the same laws. A whole number from `9 * 10^15` on, spelled or computed, is
refused: what is known of the ends of a trip or a size is held in numbers that stop there. The prime is no `2^61 - 1`,
where `2^61` is one and a float equals itself times `2^61`.

**The search** (`fingerprint/search.rs`) draws small kernels in several families, each kernel beside others one choice
apart, and holds two with one key to one answer. Three judges give it: the run over every cell, a run on small whole
numbers in the order written, and a run of sums and products on real numbers at their types. `KEY_SEARCH` and
`KEY_SEARCH_SEEDS` make it longer.

**What a loop is read as follows from each fold and each store by itself.** Ahead of the digits a loop is taken apart by
how the things it does read its trip: a store, or the folds that read each other, with the values they need. Those that
divide it by the same numbers stay in one loop, and a fold its own steps read is one alone. So a sum that reads the trip
by its digits does not cut the loop for a store beside it, and a kernel keeps its key when its loops are shared. A value
that several loops need is copied only where they read the trip in different ways.

**A loop of one trip is its body at that trip**, whatever it stores and folds: it stores a cell once though no index
reads its trip, it is no digit of a cell, and it takes no number. So a kernel with such a loop has the key of the kernel
without it. A loop of more trips that no index reads stores a cell more than once and is refused, and so are two loops
at one coordinate whose ranges overlap, such as `O[256 * a + b]` with `b` in `0..1024`.

**A spelled infinity is a literal** (`fingerprint/symbol.rs`, `fingerprint/model.rs`). A maximum, a minimum and a sum
take it as the card does: `maximum(x, -inf)` is `x` and `x + -inf` is `-inf`. It stands for a number past every other
one, so a law that holds at every number holds of it, but where an operation has no limit: an infinity less an infinity,
or nought times one. Each value says which infinities it may be, and an operation that may have no limit is refused by
name. An operation with no law takes no infinity, but for a test and the exponential of one below every number. Such a
body is read as it stands and not in its digits, since to simplify it takes `z - z` for nought.

**A loop that may start below nought is refused.** A range lies within the trips of its axis, and every reader takes a
trip for no less than nought. The least the start can be, by what is known of the trips and the sizes it reads, has to
be nought or more. A start nothing is known of, as a loaded one, may be less.

**A quotient of two whole numbers is a float where a statement or a fold computes a value**, whatever it reads, as the
promotion rule types it (`types.rs`): `i / 3` is a third at `i` 1, and `i // 3` is nought. `//` is whole everywhere. In
an index, a bound, a cast, a `let` and a test, one that is itself a value too, the types of its sides decide: `/` of two
whole numbers is the whole quotient, whether they are a coordinate, a size or loaded, and with a float it is the float
one. A choice has the type of both its arms, whichever is taken: between two whole numbers it is one, and beside a float
it is a float. The simplifier holds to the same line (`normalize/simplify.rs`): it folds no `/` of a value as a whole
quotient, it writes a whole one `//` there, and a value whose `/` folds away says its type. A kernel that divides a
value by a trip that may be nought is refused.

**A named size is a symbol too.** All that is known of it is that it is one or more, so a test, a clamp or a quotient is
settled only where every size settles it, and is a value of its operands everywhere else. One search labels the buffers
and the sizes, and a kernel may have any number of sizes. A quotient or a remainder by a whole number that its bounds do
not show to be other than nought is refused: as a value of its operands it could fall out of a sum or a product, and a
kernel that divides by nought at some size would have the key of one that does not.

**The table of sizes is a test and no part of a key** (`fingerprint/sizes.rs`). `fingerprint::at_row` runs a kernel with
its sizes at the numbers of one row, which settle every test on them. Two kernels with one key have to agree in all
sixteen rows, their buffers and sizes matched by the key: `tests/proofs.rs` asks that of the pairs of the proofs and of
random kernels. A pair that does not agree is a fault of the settling by bounds, or one kernel whose row leaves a test
open in one spelling, since the trips of a row are free too; the runs over every cell at the small sizes are exact.

**A key reads the body in its digits** (`fingerprint/nest.rs`). A loop whose trip is read as `trip / n` and `trip % n`
is written as the nest of those digits first, so the loop and the nest have one key. `Kernel::read` is the one place
that does it, and every way to ask for a key starts there. A body with no such reading is taken as it stands. The two
mix, since each is a body that stores what the kernel stores.

**A nest that a fold runs on across is the loop it stands for.** Ahead of the digits, a loop that holds one inner loop
which does not start its folds again is read as one loop over the trips of both: its trip divided by the trips of the
inner loop stands for the outer trip, and the rest of that for the inner one. The trips come in the order they had, so
the folds apply their operations in the same order and nothing is grouped anew. Both spellings are then one body before
a digit is cut, whatever the number of blocks. The nest is taken only where both loops run from nought and neither is a
slice, each fold of the inner loop is one over both, and what stands beside the inner loop is a value that reads no
fold: a value of the state at the start of a block is another one than at the trip. A deeper nest is joined from the
innermost loop out. The proofs hold this for a model of the key (`proofs/ARCHITECTURE.md`, a fold across the digits of
a loop).

**The operations a key reads** (`fingerprint/run.rs`) are those with a law: a sum, a difference, a sign, a product, a
quotient, a maximum, a minimum, an absolute value, the three operations on whole numbers that divide, the tests and a
choice. Every other one is a symbol of its operands. A value of Loop IR holds no second name and no composite, so the
key has no reading of one.

**A key decides whether two kernels are one, and gives the matching** (`fingerprint::labelled`, `fingerprint/order.rs`).
Two kernels with one text are one kernel with its buffers and named sizes renamed. A hash of 128 bits of the text finds
a kernel in a store, and the texts decide. A buffer stands in the text under its number in an order that follows no
name. Each buffer and each size has a colour, at first its declared type and whether it is stored. The colours spread
through the values and back until no more buffers come apart. Those still tied are tried, each first once, and the least
text is the key. `labelled` returns the text, the number of each buffer and the sizes in their order: a buffer of one
kernel is the buffer of the other under the same number, and a size is the size at the same place. A size that no stored
cell depends on stands behind the others, and such a buffer has no number, since the key says nothing of it. Where a
kernel stays itself under a renaming, several orders give the least text, and any of them does. A kernel of many buffers
that nothing tells apart is refused after 1,500 readings, which is room for sixteen of them. A kernel the key refuses is
told from no other and matched to none.

**One requirement on a body: every load stands behind the store of its cell** (`normalize/behind.rs`). A load of a
cell the kernel stores reads what the kernel stores there. Run in the order written, that holds where the store of
the cell is a step ahead of the load, a step being one trip of one statement; then the kernel by value and the
kernel as it runs are one. The written-out form asks the decision of whole-number tests for each load and each
store of one buffer, and refuses by name a kernel that fails. It mends none: no loop is turned and no statement
is moved. So whoever makes a body puts it in order. An update in place meets the requirement as it stands: its
load reads what came in, in the same step as its store. A loop of one trip is still written as that trip, which
mends nothing: the kind of a kernel and the cuts it is offered are read off its loops, and a batch of one is no
loop to them.

## Kernel IR bodies

A kernel body takes the optimizing steps at construction (`optimize_body`, `normalize/once.rs`), round by round until
one changes nothing. Every expression is simplified. Two statements that are the same on the same values, with nothing
between them that could change what they read, are one value. So are two loops that only compute, such as a row's sum
in each cell of a tile, and two folds a loop starts and takes the same steps of. A value is moved out of a loop that
repeats it, a condition its test decides is the side it takes, two conditions under one test that stand next to each
other are one, and a value nothing reads is dropped. Statements are compared exactly and in the written order, since in
a launched kernel that order is the meaning. No law is used, no loops are joined and no operands are reordered. A name
that repeats takes a number where it would keep a value from being shared or moved. No identity reads a kernel body.

A built-in has a range: what the hardware allows (`Builtin::hardware_range`), narrowed by the launch a statement
states. A `Grid` states its own (`launch_ranges` in the protocol: `thread_idx.x` below the CTA's threads, `block_idx.x`
below its CTAs), and the simplifier reads it for the `Grid`'s decode and its body, so a decode of the flat thread id
splits into the CTA's and the thread's digits, and a built-in the launch pins to one value is that value. Loop IR
holds no built-in, so no identity moves.

`fragment.rs` holds the lane-to-element table of the tensor-core fragments, the one statement of which elements of a
tile each lane of a warp holds in which register. `fragment_table(layout, role, dtype)` gives one row: the lane
coordinates the row reads (a name and an expression over the lane, `fragment::LANE`, and the coordinates before it),
per register and element the row and column offset in the tile as expressions over those coordinates, the XOR masks
of a per-row reduce, and for a register of block scales the lanes that supply it under the instruction's two
selectors (`SCALE_SELECTOR_A`, `SCALE_SELECTOR_B`). `paired_accumulator_table` is the accumulator of Volta's paired
tile. A `RegFragment` holds as many registers as its row (`RegFragment::registers`); no statement carries a count.
The PTX compiler expands every fragment statement per lane from these rows. A test checks that every element of a
tile is held once (twice by Volta's operands).

`input.rs` is the check a code generator's input passes (`check_input`): typed in full (`types.rs`), one flat index
per access outside the accesses their dimensions define, no loop asking for unrolling, and every fragment statement
naming a layout and a role the table has.

## Memos

A `memo::Memo` keeps values a process computed, bounded by the weight its entries hold between them. The decision
procedure and the exact ranges of expressions each keep their answers in one, and `memo::clear_all` empties both. A body
keeps whether every scope of it is in dependency order (`is_sorted`, `mark_sorted`), so the dependency sort leaves such
a body alone. The extension's wrapper tables (a body's statement wrappers, a subroutine's, a term's and a recipe's one
Python object) are not bounded, since a live object keeps its one wrapper. A purge of their dead entries walks the whole
table, so the next one waits for as many inserts as the last left entries alive, never fewer than 1,024. The extension's
`clear_memos` empties the memos and purges the wrapper tables; the test suite calls it after every test.

## Errors

A function that can refuse returns `Result<T, Error>`; the `Error` variants map one to one onto the Python exceptions
the extension raises (`ValueError`, `TypeError`, `KeyError`, `ZeroDivisionError`, `NotImplementedError`,
`RecursionError`, and `NotTold` of the extension's own). STYLE.md (Rust) asks for no `unwrap` or `expect`
in library code. A few are left, most on an invariant that holds by construction; elsewhere such an invariant is a total
function (`rebuild_bodies`, `map_children`), digest material falls back to a debug form where a name has no text, and
the canonical order's keys carry the error up. An expression carries the height of its tree; the reader and the one base
of every Python expression object refuse one higher than 256 levels (`RecursionError`), whatever built it, rather than
let a later walk overflow the stack, and a chain of expressions drops level by level. An error met while a Python value
converts keeps its own type across the boundary, with the statement type and field ahead of its message.