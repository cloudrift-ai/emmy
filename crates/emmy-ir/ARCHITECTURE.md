# The statement and expression vocabulary

`emmy-ir` implements what `emmy/compiler/ir/stmt` and `emmy/compiler/ir/expression.py` export: the expression types
and their text, the statement types, `Body`, the body text, the statement protocol, value numbering,
identity and body normalization. Pure Rust, no Python in it, so `cargo test -p emmy-ir` runs it alone, and the tests
of the normalization steps sit beside the steps there. The extension beside it, `emmy-ir-py`, is the `emmy.emmy_ir`
module those two Python packages re-export from (and `ir/pure`, from the `emmy-pure` crate beside this one, which
holds the pure terms over this vocabulary: `crates/emmy-pure/ARCHITECTURE.md`); `make setup` builds it into the package
like the runtime extension.
It exports the entry points of the normal form and the steps a pass calls on its own, which
`tests/architecture/test_layering.py` lists (`_STEPS`), and no other step; the lambda normalization among them
(`normalize_lambda_body`) is `fragment_order`, then `canonical_values`. Design: `ir/ARCHITECTURE.md` owns what a
statement, a body and the normal form ARE; this file says how the crate holds them.

## Layout

The modules stand in a tower: each imports only the ones below it (`field`, `statement` and `body` aside, which define
each other's types), from the interned names and the expression tree at the bottom, through the operation table, the
dtypes, the axes, the field types, the statement declarations and `Body`, the protocol, the text, the ordering
constraints and the value numbering, to `normalize/` (the driver `normalize_body` and the steps, one module per step)
and `identity.rs`. Every file imports what it uses by name; no child module takes its parent's imports.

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
  `FragmentArg`) is declared in the same list with a layer of its own, a struct whose own fields play roles and a `Field` of the statement type that holds
  it. Every closed set of spellings the crate branches on is an enum declared with `closed_set!` (one text per
  variant, `Display` and `FromStr` over them, a test pinning every text, since each is a stored spelling or identity
  material): the dtypes (`DType`, `dtype.rs`, with the promotion rule; the extension exports the set as `DTYPES` and a
  Python test holds it equal to the `DataType` registry), the literal types (`LitType`), the GPU built-ins
  (`expr::Builtin`), the expression types (`ExprType`, generated from the one expression list; the digest spells a
  node by it), the digest's other tags (`numbering::Tag`) and a fragment's layout and role (`fragment::Layout`,
  `fragment::Role`, which the lane-to-element table is keyed on). A cast's target is `CastTarget`: a literal type the
  simplifier folds through, or any other C type the renderer spells. A value the crate only carries stays a name: a
  slab's swizzle, a tile's raster orientation. An elementwise operation is `ElementwiseOp::Known(Operation)` or
  `ElementwiseOp::Other(name)`, a spelling only a renderer knows; the dtype promotion reads an `Other` as an operation
  with no property, so an fp8 or fp4 conversion promotes its operands as one with no integer form. A spelling that
  means a known operation (`ALIASES`: `max` and `min` for `maximum` and `minimum`, a right shift's two names) is that
  operation from construction on, on both sides of the extension, so a fold spelled `max` selects as `maximum` does.
  The known
  operations are one declaration (`operations!` in `elementwise.rs`): each variant with its spelling and its
  properties, which generates the enum, its `Display`/`FromStr` pair and the table `OPS` the enum indexes, one
  `OperationInfo` row per operation
  (commutative, associative, the neutral element, the cluster representative, integer arithmetic, whether it copies or
  selects its operand, its affine role, its host evaluator, its infix spelling and precedence, and for a composite
  function its definition in primitive operations, which `Operation::definition` gives over an operand and kernel
  lowering writes into a body). An approximate instruction is an operation of its own, named after the exact one
  (`exp_fast`, `divide_fast`, `sqrt_fast`, …): the same function and the same host value, a faster instruction with a
  documented error on a device. Every reader of an operation's nature (the affine fold, the alias reads of placement
  and the ties, the dtype promotion, the clustered identity, the Python tables) reads a property; none matches a name.
  The neutral element is the real one (`-inf` for a maximum) and `seed` is what a kernel initializes with, the bounded
  stand-in `±1e30`. A string of any of these sets exists where the text is read or written, at the Python boundary,
  and nowhere else.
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

`numbering/values.rs` is the value numbering (`value_numbers`). `block.rs` is a body read from outside, by what it
stores: `block_number`, what one coordinate is to a body (`role`), and `Apart`, a block with its integers listed beside
the number, which no kernel identity reads. `same.rs` holds the keys two bodies are compared by, each a function of
one body alone, kept on the body: what it computes (`Told`), that with its integers left out (`Skeleton`), and what a
kernel is whatever its buffers are called (`Identity`). `advance.rs` reads blocks of one `Skeleton` as one computation
at several places: the table of what each integer is at each (`Holes`), which the roll reads along a chain of steps
(`prove`) and the rule for what is a subroutine over the values of a body. The proof tells a place by its expression
node, so it first gives every place a node of its own (`Statement::copy_expressions`, which keeps an equal expression
as another object). `digest.rs` is the use-keyed buffer roles and the identity, which is the number of what the kernel
stores under those roles, the buffers that use ties in the order the kernel has its least number under (`Tied::least`);
`congruence.rs` the congruent carried states (`congruent_states`), read off the numbering, which knows a state by what
its update computes.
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
operation (an unrolled window sum over eight or more shifted reads, which the full search never finished) takes the
order built position by position: canonical and independent of the input order like the full search's, but not always
its minimum. `identity.rs` memoizes the identity per body and per coloring. `normalize/` holds the steps and the
driver `normalize_body`; the canonical order, placement and the merge of congruent states read the numbering. A
commutative node's two sides enter the digest in content order (an operand's whole value, its number with its
parameters), keyed twice: once to learn the order on state rolled back, once in it, so a parameter or buffer first met
inside the node takes the index the content gives it. Two loads of one buffer that tie on rank order the normal form by
their names, and the identity stays the same whatever the buffers are called. Updates of one accumulator that commute
with nothing reading it between them (`order::commuting_runs`) are a set in the same way: each is numbered on the value
ahead of them, the value behind them is every update's value in the order of what each computes, and a read behind them
reads every one.

The normal form is two layers (`normalize/mod.rs`), which the IR `ARCHITECTURE.md` specifies. `written_out` is the
first: a chain of subroutines that are one step rolled into a recurrence, every call but a recurrence's expanded,
and the normal form of the operations taken (`operations`, which is private). `normalize_body` is both. An identity
is the key of the normal form written out (`canonicalize_identity`): of the computation, so a body and its normal form
have one, whatever subroutines either names, and in whatever order a call lists buffers its subroutine reads alike. Each layer runs its rounds to their end (`until_final`). A round has settled where it gives
back the body it was given, though a step of it took the body apart and placement put it back.

**The roll** (`normalize/skeleton.rs`, behind `roll_chains`) reads the subroutines a body reaches. Whether one
is a state, and of which chain, is read as it stands with its integers left out, so no step is written out to
be compared. Only the steps of the run that is taken have their calls written in, under the bound the expansion
has, counted ahead. Questions at the edge of a walk are asked of the normal form: the proved step, put at a place,
against the state there. The cells of the subroutines stand in one order along a chain first (`cells_in_one_order`),
since the order of a subroutine's parameters is read off its own content and the states of one chain have different
ones. `normalize/cells.rs` gives a recurrence the cells its reads leave, at the head of the operations.

**The expansion** (`normalize/calls.rs`, `expand_calls`) puts a subroutine's body in place of the call, at its
arguments, under names of its own, each statement at the outermost loop around the call that binds what it reads,
a read of memory no further out than a loop that may take no trip. A subroutine is expanded once per demand: a second
call at the same arguments, simplified under the loops around it, reads the value of the first for as long as the scope
that holds it is open, since a layer reads one producer along many paths. A nest that would grow past 256 statements
for each statement the body has is refused: a chain of subroutines each read at several cells, which only a recurrence
holds. The bound is one nest's, since the nests beside it are work of their own. Placement and the merges of sibling
loops then share what two expanded bodies have in common.

**Sibling loops** (`normalize/siblings.rs`). Two steps. The stores of a buffer are read as the rule reads values
(`Sites`, `by_value`), each with the entries of its cell among what it reads: those that are one computation are one
nest (`nests_that_go_on`) where they fill their cover, whatever parts the loop was given in. The cover is read off the
stores with no search (`normalize/cover.rs`): the steps their own loops take, each as fine as the parts of one line
stand apart, the box the starts of those lines form, and the ranges from the least and the greatest the parts reach.
The count judges it, the trips of the cover against the trips of the stores, and the stores are one nest all together
or not at all. A loop over a part of its axis, between two numbers, is a part like any other. Sibling nests share
their loops pair by pair (`nests_over_shared_loops`), and there what is one
computation at two places is the `solver` module's to say: which loops are one (`sharing`), and whether the two may
run in step (`in_step`). A
loop of reductions alone is a nest of its one loop, and shares it with another that walks alike and that it does not
wait on, so there is no merge of reduce loops beside this. A nest that reads its own stores back shares no loop.

**Three readings beside the normal form** (`normalize/stores.rs`, `names.rs`, `levels.rs`). No step of the normal
form calls them. Each takes the kernel written out and says one thing of it from what it stores and computes, so
that how the kernel was written decides nothing, and each is paired with the same thing read off a normal form, to
be compared kernel by kernel.

- `nests_of_stores` gives, for each buffer, its nests: a loop for each coordinate of the buffer, the range of each
  read level by level, over the coordinates ahead of it. A store's index is solved for the loops around it
  (`solve`), coordinate by coordinate: one loop taken once, the digits of one number, or several loops taken once
  each, which are one coordinate over their sum. What a cell holds is the store's value written at the cell, in the
  form of its operations, and stores of one buffer that hold one such value and stand in a row along one coordinate
  are one nest. A coordinate a load divides by a number is read in those digits.
- `names_of_values` gives the values that stand at two places, each over the ranges of its coordinates. A value
  two statements read is `shared`. A value a reader takes across the trips of a loop, because the reader's own
  coordinates give a loop the value's leave open, is a `name`. A reader that is read once and not named passes its
  places on, and the update of a reduction stands where its total does. The coordinates are what the value reads
  of its loops, each entry of an index as the sum of loops in it, and a coordinate's range is that of the cells
  loaded: `X[2 * i + 3]` stands at every second cell from the third. Every value of one kind is a cell of one name.
  A kind is told with the numbers of its indexes apart, so values that differ by those numbers alone are one name
  over one coordinate more, where the numbers step by one amount; where they do not, the cells are no nest and the
  kind is given no name. `subroutines_of_form` is the pair: a normal form's subroutines, less the one a store
  writes at its own cell.
- `loops_of_stores` gives which stores share which loop, as a tree. A nest takes its loops in the one order of the
  kernel's axes, and not in the order of its buffer's coordinates: an axis is a class of coordinates the indexes
  tie, cut in the digits a load reads it in, and loops no index ties are one axis where they take the same range;
  an axis stands outside another where every nest that has the second has the first, and else by the lesser
  coordinate of a buffer in the order of the buffers' roles. Nests share a loop where it is the same loop on one
  level, outermost first, and the level of a nest is the least its loads allow: one higher than a nest whose cell it
  loads from a later trip. `loops_of_form` is the pair: a normal form's loops in their digits.

What a reading does not tell it says, with the reason: a store under a test, an index that is no sum of its loops,
a coordinate the loops leave gaps in, a range that follows a loop the row does not name, a store a loop repeats at
one cell.

**The rule** (`normalize/repeated.rs`) puts the values of one computation in groups, each the values that are
one subroutine (`by_value`), and asks each group whether it is repeated work. A value is read as a `Site` of
`normalize/outline.rs`: its cone with what it reads of the coordinates outside taken out of it whole. An integer of
coordinates is a place where it reads the outside alone, and what it adds of the outside to the cone's own loops is a
place, coordinates and number together: an entry of an index, an argument of a call, a side of a choice. A test of two
integers is how far apart they are, one place. The range of a loop, a constant, the test of a branch and a factor of a
product hold no place, and what they read of the outside is an argument. A reading is of the cone alone and is kept
for the process. The values alike once their places and integers are left out are one group, and the table of what
each passes goes to the `solver` module, which gives the parameters: the set of arguments and digits with the smallest
box. Two operands of a value that are alike have no order of their own, and each value has them read in the order that
leaves the table the fewest parameters (`paired`). The digits
are the ones a loop is cut into (`normalize/digits.rs`). A group is made once, as the reading gave it, and nothing is
matched again when the subroutine is built (`outline_matched`). The groups are made in the order of the value that
reads the others first, and a value goes into the subroutine of the value that reads it. A value that goes into more
than one computation is made ahead of them (`read_beside`): two subroutines read it, or one and the body, and made
behind them it would be written out in each, one computation at two places. A value that goes into one subroutine
alone is a part of it, and what reads the part reads the whole. The body is read again after a round that made one.
Repeated work is work: a load is none, and a choice among loads is none but where a store writes it. The
kernel's own repeated work is named first, under the loops of the kernel as they stand; what a store writes is made a
subroutine after it, around calls of that work, so a value a loop of the kernel repeats is not written into it.

Beside the rule stands the kernel the cut reads, with every reduction a call as its reader takes it
(`reductions_outlined`), and the first layer of the making, `value_subroutine`, the value over the bare coordinates it
reads. `expand_step_values` writes out the values of a step and leaves every other call, and `expand_stored_values` does
so for what each store writes: the two are the kernel the cut reads (`steps_written_out`), and the second alone the
kernel fusion's join takes (`stored_values_in_place`). `normalize/subroutines.rs` holds the canonical form of a
subroutine and the one object per content and buffer binding; a body's text does not say which of its subroutines are
canonical, so `canonical_contents` and `with_contents` carry that beside the text where a body is pickled. Every step is
the crate's because the normal form runs it: no knob, pin or evidence reaches it.

## Kernel IR bodies

The normal form is two kinds of step. The optimizing steps remove work: the exact simplifications, every value
computed once and placed at the shallowest scope that holds its operands, congruent states merged, unread values
dropped (a statement kept whatever reads it, like a cross-thread combine, reads every name it updates in place). A
kernel body's also put a condition its test decides in the place of the side it takes, and join the conditions side by
side that test the same thing (a register tile's row of guarded stores) into one. The canonical
steps make equal bodies one body: sibling reduce loops over one axis merged into one loop, the
sibling order, the operand order its ranks spell, and the sequential names. An identity reads a Loop IR body, so
the normal form of the operations (`operations`) takes both. No identity reads a kernel body, so a
`KernelOp` takes the optimizing steps alone, through `optimize_body`, at construction: its statements stand in the order
and under the names the pass
that built them wrote, and its loops stay the loops its schedule wrote, which is what a listing shows and what the
CUDA compiler schedules. The merge is the step that shows the difference: four rows' reduce loops are one body in Loop
IR and four loops in a kernel. One join of loops is an optimizing step (`join_loops_of_one_walk`): loops of one walk
where neither waits on the other and both load a cell are one loop, which loads the cell once. It is the removal of a
load two walks of one range repeat, so loops that load nothing in common stay apart; whether they should run as one
loop is a schedule question. It places the loops of one walk by their chain of dependences (`places`, `merged_at`).
Motion can put two bindings of
one name in one scope, so the optimizing steps start from `distinct_names`: the first binder of a spelling keeps it, a
later one takes it with a number, sibling loops over one axis keep the one name, and storage a statement updates in
place keeps its name whether or not a statement in scope declares it.

The crate names no kernel statement type for any of it. The numbering, the ordering constraints and placement read a
kernel statement through the protocol like any other, so a name a statement defines at each of several positions is a
value apart, a name it reads and defines again (storage it updates in place) is read as the value it held where the
read stands, a state a loop updates is read inside the loop as the step before (whichever scope around the loop
updates it too, as a cooperative fold's combine does), and a block holding an ordered protocol (a barrier) stays where
it is. A read of storage the body writes carries the version it reads and the barrier
it stands behind, since another thread's write of the storage lands at a barrier; a read of storage nothing in the
body writes holds one value throughout, so it is shared and placed across a barrier.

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

What a process remembers across bodies is six `memo::Memo`s: the normal forms, two of the forms of the operations,
the written-out forms and the optimized forms (a `memo::Forms` each, in the normalization driver) and the identities
(`identities` in `identity.rs`). The forms of the operations are kept by the body given and by that body under sequential
names, since every step past the renaming reads those names alone and the rule for what is a subroutine meets one kernel
under many. Each is bounded by the weight its entries hold between them: an entry weighs the statements of the bodies
it holds, `BODY_MEMO_WEIGHT` between them, since a whole-layer body is thousands of statements and a bound by entry
count let a process that lowers many goldens hold gigabytes of normal forms. The caches are `quick_cache`'s: evicting
by its one policy (S3-FIFO), sharded so no lock is held across a computation, and one asker computes a missing value
while a second asker of the same key waits for it (no normalization step recurses into `normalize_body`). A memo's
key is the body's exact form, `body::MemoKey`: equal when the statements are and so is everything body equality
leaves out, every axis's hint and window, every expression's literals and every number a field holds by their bits
(a signed zero keys apart from zero, every NaN alike, as the digest keys them), with a hash computed once and kept
with the body by one walk of the subtree; no key is a printed text. A body also keeps the one normal form it was given
(`normal_form`, `remember_normal_form`, `is_normal`, `mark_normal` in `body.rs`), so a body normalized twice costs
one lookup and a protocol rewrite that keeps a normal form says so through that API. A normal form also enters its
memo under its own form, since it is its own normal form: a body built again equal to one, which passes do often,
reads it back instead of taking a round to learn it is final. It keeps, the same way, whether every scope of it is
in dependency order (`is_sorted`, `mark_sorted`): the dependency sort's result and the canonical order's are, so the
sort leaves such a body alone without working out its constraints. The extension's wrapper tables (a body's statement
wrappers, a subroutine's, a term's and a recipe's one Python object) are not bounded, since a live object keeps its one
wrapper. A purge of their dead entries walks the whole table, so the next one waits for as many inserts as the last
left entries alive, never fewer than 1,024: an insert costs a constant share of the walks. (A purge due whenever the
size was a multiple of 1,024 walked the table on every insert that reused a dead object's address, which a body made
and dropped in a loop does every time: building one body took milliseconds once a few hundred thousand were alive.)
`memo::clear_all` empties the six memos, and the extension's `clear_memos` does that and purges the wrapper tables
of what only the memos kept alive. Nothing but time is lost, and only where a body comes back: the test suite calls
it after every test, since a memo filled to its bound keeps its bodies and their statement wrappers in the worker to
the end of the session. Because a normal form is kept under itself, the process that made a form cannot say whether
it is final: the memo answers without normalizing anything. So every check that a form is final reads it back from
its text with every memo emptied first, as a process that has normalized nothing: `testing::afresh` in the crate,
`tests.compiler.helpers.afresh` in the Python tests.

The canonical order decides what the digest leaves open, and the lift of a body into terms reads that order: sibling
regions are addressed by position in every recorded cut decision, and a product's operand order is its orientation
where neither operand owns an output axis. One rule stands ahead of the value among the siblings a scope may place
either way: the stores stand last, which the lift needs. The operands of a commutative operation stand in the order of
the names the canonical order gave them: the accumulators, then the loads, then the computed values. The siblings then
go by value, one numbering after the other, each in full:
by role first, so two loads that differ in an integer of their index (`x[i]` beside `y[i + 1]`) stand in the order of
their indices whatever their buffers are called. Changing a rule moves identities: a restamp decision.
The order permutes and names, and the operand order inside a value reads the ranks the order gives.

Every sum computes at one type. An operation reads its operands at their own types, so a sum of bytes inside a sum of
another type wraps at the byte's width before it meets the rest: `0.5 - 2 * x` and `0.5 * (x - y)` of bytes are not
`0.5 - 2.0 * x` and `0.5 * x - 0.5 * y`. Before the operations take any sum apart, such a sum is a value of its own
(`sums_at_one_type`), as the join of two statements already keeps it; what a statement's own sum computes at is what
`computes` says. A sum then spells its terms so that every operation computes at the sum's type. Where its first term
is a narrow term (a whole number of another type than the sum) negated alone, or its first two are narrow, it opens
with what gives it its type: a float offset (`0.5 - x`, `0.5 + y - x`), else a term at the sum's type (`z + x + y`). In
an integer sum of a wider type, a narrow term added more than once is added that many times, since an integer literal
gives a product no type and `2 * x` of a byte wraps. A spelling that does not know the sum's type takes every term of
a sum a float literal feeds as narrow. A sum with no narrow term keeps its order, and an index stays `-a0 + 7`.

The order reads what each
statement computes, and no step ahead of it reads the order. So the normal form of the operations (`operations`) runs
those steps until one whole round leaves the body alone, and takes the order once, of the body they leave. For the
order to be one, a number must not read what the order decides: the numbering keys a
chain of one associative commutative operation as one node over every term (`Chains::Flat`), so the two associations
the term order can give a sum number alike; the exact identity is keyed the same way. The clustered identity keeps the
chain (`Chains::Kept`): it spells every FMA-class tree as a chain of one representative, and the shape of that chain is
what tells `a * b - c` from `a * c - b` when the buffers are typed.

## Errors

A function that can refuse returns `Result<T, Error>`; the `Error` variants map one to one onto the Python exceptions
the extension raises (`ValueError`, `TypeError`, `KeyError`, `ZeroDivisionError`, `NotImplementedError`,
`RecursionError`). STYLE.md (Rust) asks for no `unwrap` or `expect` in library code. A few are left, most on an invariant
that holds by construction; elsewhere such an invariant is a total function (`rebuild_bodies`, `map_children`), digest
material falls back to a debug form where a name has no text, and the canonical order's keys carry the error up. An
expression carries the height of its tree; the reader and the one base of every Python expression object refuse one
higher than 256 levels (`RecursionError`), whatever built it, rather than let a later walk overflow the stack, and a
chain of expressions drops level by level. An error met while a Python value converts keeps its own type across the
boundary, with the statement type and field ahead of its message.
