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
constraints and the value numbering, to `normalize/` (the driver `normalize_body` and the steps, one module per step,
every tie-break in `ties.rs`) and `identity.rs`. Every file imports what it uses by name; no child module takes its
parent's imports.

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
  extent may not: the outline takes the cells of a select one by one. A literal keeps Python's number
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
`StatementType(field=value, …):` form over the declaration for every other statement type, a call's sources between
its brackets, subroutines ahead of their
callers. The reader is a `Parser` over the expression tokenizer with the statement punctuation added. An error names its
line.

## Numbering, identity, normalization

`numbering/values.rs` is the value numbering (`value_numbers`); `block.rs` a body read from outside, by what it stores:
`block_number`, one statement by what it gives (`Numbering::statement`), one value of a body (`value_in`), what one
coordinate is to a body (`role`), every read and store of a body (`touches`), what those hold at each position of each
buffer's index (`places`: each entry in the one spelling of a sum, with its range, and `reach`, how far they go between
them), an index by the roles of its coordinates (`Form`), and `Apart`, a block with its coordinate integers listed
beside the number, which no kernel identity reads.
`digest.rs` is the use-keyed buffer roles and the identity, which is the block number of the kernel under those roles,
the buffers that use ties in the order the kernel has its least number under (`Tied::least`);
`congruence.rs` the congruent carried states (`congruent_states`), read off the numbering, which knows a state by what
its update computes; `advance.rs` the proof that bodies are one step taken again and again (`prove`), over `Apart`.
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
driver `normalize_body`; `canonical_order`, `place_values` and `merge_congruent_states` are the steps that read the
numbering, and the order ranks a product's operands through the statement objects it permuted. A commutative node's
two sides enter the digest in content order (an operand's whole value, its number with its parameters), keyed twice:
once to learn the order on state rolled back, once in it, so a parameter or buffer first met inside the node takes the
index the content gives it. Two loads of one buffer that tie on rank order the normal form by their names, and the
identity stays the same whatever the buffers are called. Updates of one accumulator that commute with nothing reading it between them
(`order::commuting_runs`) are a set in the same way: each is numbered on the value ahead of them, the value behind them
is every update's value in the order of what each computes, and a read behind them reads every one.

The normal form is two layers (`normalize/mod.rs`), which the IR `ARCHITECTURE.md` specifies: `written_out`, a chain of
values that are one step rolled into a recurrence, every call but a recurrence's expanded, the normal form of the
operations taken (`operations`, which is private) and the copies of one computation merged, and the rule for what is a
subroutine (`normalize/repeated.rs`), read off that; `normalize_body` is both, with a chain among the values the rule
names or among the statements (`roll_statements`) rolled, the copies among those values merged, and the rule read
again. The rule names values and respells none, so the kept form written out is the
kernel the rule read. The operations layer keeps that true by its order: each round places its values, so equal values
are one, and only then reads what a value is read under (`simplify_under_demand`). A value written once per reader, as
a subroutine expanded at two calls writes it, would otherwise take each reader's spelling and stay two values. A round
has settled where it gives back the body it was given, though a step of it took the body apart and placement put it
back.

`normalize/roll.rs` is the roll (`roll_chains`): the values of the body as given, the chains among those alike but
for their integers, each step written out between two states and held to the step proof, and the recurrence written
with every read of a state a call of it at its step. The chains stand in the order of their content, and a chain is
asked for its reading in that order. The state the proved steps start from is a step too where it is their body at
its place (`placed`, which the select merge reads an edge branch by). A select of two branches, the second taken
when the first is not, is spelled `where` where its test reads values and what only one branch reads holds no load,
recurrence read or call (`plain_selects_as_wheres`): the one spelling of a choice between two plain values. A select
that guards a load stays a select, since a `where` reads both sides everywhere, and so does one that tests a
coordinate. A chain may start from the state another
recurrence holds at one step, and the two roll into one text whichever rolls first. A read of that state is carried
across by the cells of more than one value (`across`): either side may stand over a cell of one value the other
does not have. A first state is asked whether it is the step from the neutral value of its operation
(`neutral_start`). A chain no cell reads twice, and one whose steps read the state before at the cell they store alone,
is left. `windows_of_one` runs ahead: values that are each a choice between the one before, moved on, and rows of their
own are windows of one sequence. The roll returns why it left each chain, which the error of a chain that cannot be
written out carries.

`normalize/copies.rs` is what the two other families of the step proof share: the branches of a select
(`normalize/selects.rs`) and the terms of a sum (`normalize/sums.rs`). A statement under loops is a `Site`. Its copies
are cut out of the body as kernels (`slice`), read with what two of them share as buffers (`Apart`, which knows a
shared value by its content), and the one body
they are is written back at the site (`Site::with`). `merge_given_copies` runs the two rules on the body as the join
gives it, between the roll and the writing out, and `merge_copies` on the body written out. Both ask who reads a copy
of the whole kernel, so the operations, which take one body at a time, merge none. Two bodies are one kernel only where
no total of either starts from an infinity at a loop of no trip: a value is assumed finite, so the folds take `0 * x`
for `0`, which the start of a maximum is not. A range stands for a guard only where every total under it reads its
start as the guarded value.

`normalize/cells.rs` drops a recurrence's cell of one value (`drop_single_cells`), right after the roll: the
parameter, its argument in every call and in every read a step back, and the cell of the seed. A recurrence is not
written out, so one the lowering wrote would keep the cell and one the roll formed never had it.

`normalize/calls.rs` expands a call (`expand_calls`): the subroutine's body in place of the call, at its arguments,
under names of its own, each statement at the outermost loop around the call that binds what it reads, a read of memory
no further out than a loop that may take no trip. A subroutine is expanded once per demand: a second call at the same
arguments, simplified under the loops around it, reads the value of the first for as long as the scope that holds it is
open, since a layer reads one producer along many paths. A nest that would grow past 256 statements for each statement
the body has is refused: a chain of subroutines each read at several cells, which only a recurrence holds. The bound is
one nest's, since the nests beside it are work of their own. Placement and the merges of sibling loops then share what
two expanded bodies have in common. The merge of reduce loops (`normalize/siblings.rs`) takes those of a scope one walk
at a time (extent, range and step), parts a loop whose reductions stand at places of their own (`reductions_apart`; a
total two statements update is one reduction, with what each update reads, and a loop or a test inside the loop that
folds a total keeps the loop whole, since what a statement folds counts at any depth) and makes the loops at one place
of their chain of dependences one loop. `normalize/ranges.rs` gives each reduction its direction and its place with
every one of a loop that turns or walks a range in a loop of its own, and hands the body back as it was where none
moves. So the place of a reduction does not wait on which others the source wrote in its loop, and neither does the rule
for what is a subroutine, which reads it there: a minimum read at `k % 2` counts its trips from 0 beside a sum read at
`k`, which stands at `i..5`. One whose reads all go down over a range a guard bounds, at the smallest or largest of
sides, turns over its axis (`turned`): its range stands mirrored in the axis, so no read carries the range's bounds, and
a convolution from its newest tap is the one from its oldest. Any other turns over its range. It then moves to the
places it reads only where every one is proved inside its axis (`placed`), as one whose reads all go up does, wherever a
round left it; where that place leaves its axis it stays as it was given, so the copies of one loop at several places
stay one copy. Where its reads stand apart it starts at 0, so where the range was given decides nothing; a range a guard
bounds keeps one read at its place, so the guard stays out of every read. One that reads both ways counts its trips from
0 and turns over them. Its way is read off the statements that run: a read inside a loop that takes no trip reads
nothing, so it says nothing of the way. A loop around such a one, where that one's range reads its axis, is decided
first, with the loops inside read both ways; only a tie decides those inside under each of its ways. It also gives a
guarded reduction the range its guard leaves (`guards_as_ranges`). The merge of nests (`normalize/nests.rs`) is the step
between two runs of the operations: it takes what each store computes as a nest of its own and puts the nests back over
the loops they share, `cut` giving each coordinate its digits, `Shared` saying which coordinates are one, and `Tree`
which nests stand in one loop. A nest is compared by its reductions each in its own loop and direction, since the loop
they stand in holds other nests' too; each part keeps the place of the statement it was taken from.

`normalize/demand.rs` gathers what every value is read under from the whole body first, its readers in the scopes below
among them (`Facts`: a polyhedron beside the tests that are no constraint), and simplifies after. An index or a range
takes what its guard says only where it then reads no cell the source does not: each cell it reads lies between two the
given read is proved to take, position by position, and a range moves only where its loop takes a trip or reads no
memory, and every read of memory inside it stays between two of the given walk. A cell is proved taken by a point where
the read runs (`taken_at`): every choice in a test or an index split into its cases, each coordinate in its range, a
stepped walk at its steps, and an integer point the polyhedron proves by exact eliminations
(`IntegerPolyhedron::has_point`). A test is decided where the polyhedron, with the range of each coordinate the test
reads, implies or refutes it, so `0 == j` and `1 == j` under `0 == j + k` are decided alike. A subroutine's parameter
proves nothing, since no caller is known to read every cell of its box. A read of memory runs whoever reads its value,
so the whole numbers its place is computed from are read wherever the read runs (`placed`), and a moved walk's places
are read through the whole numbers its loop computes. `selects.rs` reads a branch beside the facts the tests ahead of it
leave, and makes two branches that bind one value one where the points their tests hold are one polyhedron
(`IntegerPolyhedron::union`) and every branch between them binds that value too or holds none of the later one's points:
a diagonal and the cells below it, a band in two parts, pieces of a square in any order. This reads the branches of a
select alone; two loops or two totals over ranges that are one range stay two, and so does a range that is one only as
more than two pieces taken at once. A bound has one spelling because `Constraint::scaled` divides it by the factor its
coefficients share.

`normalize/repeated.rs` is the rule: the values of the written-out body in groups, each the values that are one
subroutine, and each group asked whether it is repeated work (`repeated`). A group that is the subroutine of a repeated
one over other buffers is a call of it too. Beside the rule stands the kernel the cut reads, with every reduction a call
as its reader takes it (`reductions_outlined`). `normalize/outline.rs` makes a value a subroutine, in two layers as
well: `value_subroutine`, the value over the bare coordinates it reads, and `outline_values`, the canonical subroutines
of values read at other places. `normalize/arguments.rs` says what the arguments of one value are made of: the digits of
the coordinates they read and the parameters those are (`made_of`); and what the calls of one subroutine read of a
parameter between them, its box (`boxed`). The rule asks the values of one type, over loops of the same extents, which
is a call of which; a value no other one shares that with gets no site. Two values are one subroutine where one is a
call of the other (`Site::call`, `by_value`). A value's number over its arguments is taken once: two values of one
number are asked where the one is the other from their arguments, position by position (`solved`), and the call is
proved where the arguments agree there, with no normal form (`Site::numbered`). Where the numbers differ,
`normalize/mapping.rs` reads where one is the other off their accesses, a buffer both
read with itself and the others with one another in the order the two first read them (`bound`), each index entry of
the one set equal to the other's an equation over the integers, solved for the parameters of the one: the one digit of
each, which keeps its step, or the parameter whole where its step tells it from no other one: it is the finest of every
argument that reads it, or the arguments give the parameters beside it (`Site::finest`, `Site::given`). An
entry is a sum of names (`Sums`): every sum it divides by a constant gets a quotient and a remainder of its own with the
one equation `sum == c * q + r`, an equation whose parameter stays below a multiple is read as that pair the other way,
and two entries that hold a choice say what their values say, each against the same of the other, and what their
tests compare. The pair is written
once there (`pair`, with the value the remainders start from): the digits of a value's arguments are the names `Sums`
makes of their divisions, taken where they cut a coordinate into whole digits, and the box of a parameter is the pair of
what its calls pass, the remainders from where the widest gap between them ends (`start`). The kernels that store the
two over the other's parameters, the buffers of the one renamed, then have one normal form. While the rule groups, a
buffer goes with another, the state of a recurrence like one the kernel is given, so values over other buffers that
are one subroutine bound to each are one group, where the two stand over one box (`Site::stands_over`); when the
outline makes the subroutines, each buffer goes with itself.
Each pair is asked once. Values of one number that are calls of one another are one value at their places: the first
of them is the one tried as the value called, and a value that is no call of another answers for every value it is
one with. A call of a more general value whose box would read past what the calls read between them is none
(`within`). A value that stands under a condition, that is an accumulation
a later loop goes on folding, that reads an accumulator while it runs or that reads a recurrence a step back by `Recur`
is no subroutine. `normalize/in_place.rs` gives the rule the one body it reads: each recurrence and its seed as the nest
that stores them, a read of a recurrence a load of that nest's buffer. Read back, a subroutine the rule made is bound
at each of its calls (`Subroutine::bound`): a state it reads as a buffer is the state of the step that holds the call,
or that of its recurrence, so one a step reaches that reads the step's state is a value of the step.
`expand_step_values` writes those out again and leaves every other call, which
is the kernel the cut reads (`steps_written_out`). `normalize/subroutines.rs` holds the canonical form of a subroutine
and the one object per content and binding. What a subroutine is bound to is its sources (`Subroutine::sources` in
`body.rs`): its buffers, and the states it reads and does not own, each that of a recurrence or the one of the step
that holds the call. The form and the name are taken with a stand-in buffer loaded wherever it reads such a state,
the load saying the type a recurrence returns as a load says its buffer's, and the subroutine is that form bound back
(`Subroutine::rebound`): so one definition bound to two states, or to a state and a buffer, is one subroutine, and its
form is the same over a state and over what stands for it. Any other binding of a state gives a subroutine whose
canonical form is still to take. Inside a subroutine a call names no recurrence: `Subroutine::new` reads one that
does as the call of its target bound to it. A body's text does not say which of its subroutines are canonical, so
`canonical_contents` and `with_contents` carry that beside the text where a body is pickled. Every step is the crate's
because the normal form runs it: no knob, pin or evidence reaches it. Under the numbering with integers apart the order
reads an integer taken apart as one mark first, whatever it is, so the copies of one step lay their sides alike; the
integer added to a choice between coordinates (`c ? i : 0`) or to a loaded value (`k + 1`) is taken apart as an affine
form's is. The proof tells a place by its expression node, so it first gives every place a node of its own
(`Statement::copy_expressions`, which keeps an equal expression as another object).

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
IR, and as one kernel loop four times the size they ran at half the speed on an A100. Motion can put two bindings of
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

What a process remembers across bodies is seven `memo::Memo`s: the normal forms, three of the forms of the operations,
the written-out forms and the optimized forms (a `memo::Forms` each, in the normalization driver) and the identities
(`identities` in `identity.rs`). The forms of the operations are kept by the body given, by that body under sequential
names, since every step past the renaming reads those names alone and the rule for what is a subroutine meets one kernel
under many, and over the loops its nests share. Each is bounded by the weight its entries hold between them: an entry
weighs the statements of the bodies it holds, `BODY_MEMO_WEIGHT` between them, since a whole-layer body is thousands of
statements and a bound by entry count let a process that lowers many goldens hold gigabytes of normal forms. The caches
are `quick_cache`'s: evicting by its one policy (S3-FIFO), sharded so no lock is held across a computation, and one asker
computes a missing value while a second asker of the same key waits for it (no normalization step recurses into
`normalize_body`). A memo's key is the body's exact form, `body::MemoKey`: equal when the statements are and so is
everything body equality leaves out, every axis's hint and window, every expression's literals and every number a field
holds by their bits (a signed zero keys apart from zero, every NaN alike, as the digest keys them), with a hash computed
once and kept with the body by one walk of the subtree; no key is a printed text. A body also keeps the one normal form
it was given (`normal_form`, `remember_normal_form`, `is_normal`, `mark_normal` in `body.rs`), so a body normalized
twice costs one lookup and a protocol rewrite that keeps a normal form says so through that API. A normal form also
enters its memo under its own form, since it is its own normal form: a body built again equal to one, which passes do
often, reads it back instead of taking a round to learn it is final. It keeps, the same way, whether every scope of it
is in dependency order (`is_sorted`, `mark_sorted`): the dependency sort's result and the canonical order's are, so the
sort leaves such a body alone without working out its constraints. The extension's wrapper tables (a body's statement
wrappers, a subroutine's, a term's and a recipe's one Python object) are not bounded, since a live object keeps its one
wrapper. A purge of their dead entries walks the whole table, so the next one waits for as many inserts as the last left
entries alive, never fewer than 1,024: an insert costs a constant share of the walks. (A purge due whenever the size was
a multiple of 1,024 walked the table on every insert that reused a dead object's address, which a body made and dropped
in a loop does every time: building one body took milliseconds once a few hundred thousand were alive.)
`memo::clear_all` empties the seven memos, and the extension's `clear_memos` does that and purges the wrapper tables of
what only the memos kept alive. Nothing but time is lost, and only where a body comes back: the test suite calls it
after every test, since a memo filled to its bound keeps its bodies and their statement wrappers in the worker to the
end of the session. Because a normal form is kept under itself, the process that made a form cannot say whether it is
final: the memo answers without normalizing anything. So every check that a form is final reads it back from its text
with every memo emptied first, as a process that has normalized nothing: `testing::afresh` in the crate,
`tests.compiler.helpers.afresh` in the Python tests.

The canonical order decides what the digest leaves open, and the lift of a body into terms reads that order: sibling
regions are addressed by position in every recorded cut decision, and a product's operand order is its orientation
where neither operand owns an output axis. `normalize/ties.rs` states the two rules that stand ahead of the value, each
with its reason: among siblings a scope may place either way, the blocks that store nothing, then the values, then the
stores; among the operands of a commutative operation, the accumulators, then the loads and the copies that widen them,
then the computed values with the deeper cone first. Then both go by value, one numbering after the other, each in full:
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
`RecursionError`). Library code holds no `unwrap` or `expect` (STYLE.md, Rust): a lock that may be poisoned is reopened,
an invariant that holds by construction is a total function (`rebuild_bodies`, `map_children`), and digest material
falls back to a debug form where a name has no text, and the canonical order's keys carry the error up. An expression
carries the height of its tree; the reader and the one base of every Python expression object refuse one higher than 256
levels (`RecursionError`), whatever built it, rather than let a later walk overflow the stack, and a chain of
expressions drops level by level. An error met while a Python value converts keeps its own type across the boundary,
with the statement type and field ahead of its message.