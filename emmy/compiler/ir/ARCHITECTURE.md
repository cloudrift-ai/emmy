# IR Dialects

Per-dialect op definitions. A `Graph` (`compiler/graph.py`) hosts nodes
from every dialect; the population shifts as passes run. For the
top-level layer/pass picture see `compiler/ARCHITECTURE.md`.

## Dialects at a glance

| Dialect           | When populated                  | Ops                                                                                                   |
|-------------------|---------------------------------|-------------------------------------------------------------------------------------------------------|
| `base`            | always                          | `Op` (base), `InputOp`, `ConstantOp`                                                                  |
| `frontend/ir`     | after tracing / loader spelling | `LinearOp`, `MatmulOp`, `SdpaOp`, `MeanOp`, layout ops                             |
| `tensor/ir`       | after decomposition             | `ElementwiseOp`, `ReduceOp`, `ScanOp`, `GatherOp`, `ScatterOp`, `IndexMapOp`                          |
| `loop/ir`         | after fusion                    | `LoopOp` + body types (`Load`, `Assign`, `Accum`, `Write`, `Select`, `Loop`, `Axis`)                  |
| `tile/ir`         | after `tile/schedule`           | `TileOp` holding the structural root `op`, output specifications, placement, workers, knobs, a typed classic schedule, and its materialization |
| `kernel/ir`       | after `lowering/kernel`         | `KernelOp` + hardware stmts (`Tile`, `Smem`, `Sync`, `TreeHalve`)                                     |
| `cuda/ir`         | after `lowering/cuda`           | `CudaOp` (the kernel's PTX)                                                                           |

## Pure terms vs statements

Two vocabularies, and exactly one direction between them.

A **statement** (`ir/stmt/`) occupies a position in an instruction stream: it has an order, a
scope, and — for a carrier — a seed the enclosing scope has to declare. A **pure term**
(`ir/pure/`) denotes a value: it binds names, carries an algebra, substitutes and compares up to
α-renaming, and has no position at all. `Lambda`, the `Fold` term and the twist recipes (`ir/pure/twist.py` — a
twisted monoid as data, which `Fold.fuse` fuses a reduce and the reduce it reads into) all live on the term side.
The terms are the `emmy-pure` crate's (`crates/emmy-pure/ARCHITECTURE.md`): Python holds a handle and asks whole
questions — a reading, a rewrite, the recipe matching, the tree normalization, the lowering — and never walks a term
node by node across the boundary. The recipe definitions stay in Python, as data.

**A pure class is never a `Statement` subclass and never occupies a statement position.** When a term
has to reach the instruction stream it is RENDERED into statements at the point of use — never
spliced in as one. `Fold.merge(other)` is the shape of that: the cross-partition state⊕state
combine IS the fold's stored `combine` applied with its second operand naming the partial being
merged, and it becomes `Assign` rescale temps plus one `Accum` per state component wherever the
lowering needs statements (the REG-tree merge, the cooperative tail, the cross-CTA finalize loop);
the serial step is the same derivation at the injected singleton. There is no `StateMerge` type: the term is the
`Lambda` the fold already stores,
and a rendering function is not a statement type.

The invariant is what stops facts from acquiring a second home. A term that renders itself needs
no private spelling of anything the statements already carry:

- the neutral elements come from `Accum.op.identity` through the ONE identity placement
  (`Loop`'s render), so no `identities` field rides on the term and no
  `Init` seed is emitted beside it;
- the rescale temps arrive as ordinary `Assign`s, so the generic SSA rename, liveness and read
  counters see them with no special `deps()` channel to keep complete.

While that combine travelled as one opaque renderable stmt it needed both, and both were subtly
wrong: its temps were invisible to `rename_ssa_sequential` (patched by a uniquifying overlay in the
rewrite handler) and its seed was a second placement path that `_lift` stripped. The flash
cross-CTA finalize was numerically wrong as a result, and became correct when the combine started
arriving as ordinary statements.

**Derived reads memoize on the immutable term; pickling carries only the stored params.** A term's
expensive derived reads — a fold's readings, its canonical form, its step, the normalize fixpoint, a lambda's
canonical form — are memoized on the crate's term, so a structural copy that keeps a subtree keeps its answers and a
walk over a large fused tree stays linear instead of re-deriving every subtree per ancestor. Transport pickles the
stored params only: every memo recomputes on the far side. A memo holds only values derivable from the term — never
decisions, never mutable policy.

The `structural.instance_memo` tables are a holdout predating that rule, not a second sanctioned
form. STYLE.md forbids the undeclared memo slot they stash into; new derived reads take a declared
member, and the remaining table (the path spellings) is to be converted to one.

**Tile IR stores terms, not statements.** `TileOp` holds the `Fold` term; the typed classic
schedule, materialization, output specifications, and knobs belong to `TileOp`, not the term. So `Fold` lives in
`ir/pure` and is not a `Statement`.

**Lambda construction binds every read and orders definitions before uses.** Both checks use the scope-aware
`Body.free` reading, including coordinates in predicates and indices. `Lambda.closing` appends unbound reads as
parameters; direct construction rejects them. Canonical ordering uses the same dependencies, so a predicate cannot
move before its definition. The narrower `Body.ssa_uses` query follows statement `deps()` and does not include every
expression read.

Coordinate substitution through a `Fold` preserves its iteration and operand-binding parameter prefix. An environment
parameter replaced by an expression leaves that tail only if the replacements no longer read it. Existing coordinates
keep their order; `Lambda.closing` adds newly introduced free coordinates only for expression substitutions. Pure
renaming preserves the established tail. A nested reduction keeps its own binder; substitution cannot capture it.

## Classic schedule model

The [schedule package](schedule/ARCHITECTURE.md) separates schedule-wide interfaces and reusable choices from concrete
implementations. `schedule/classic/` owns the semantic model for the ordinary grid/CTA/warp/thread/register schedule.
The problem compatibility composes against is the unscheduled `TileOp` itself, paired with a target.
The `TileOp` assigns one stable integer node id to each Fold identity and one `(consumer, operand)` edge site to every
consumer operand position, so a shared producer is scheduled once while each use receives an independent transport
choice. It also derives each node site's projection or reduction view, and each contraction's schedule-independent
`ContractionFacts`, from the Fold alone; target facts cannot affect whether a site is a projection, reduction, or
contraction-capable reduction, nor what its K axis, cone seam, producer, or fragment need are. `ClassicScheduleContext` composes compatibility
over those sites and the separately projected node and edge domains.

`Schedule` is the immutable, generic binding of kernel, node, and edge choices. Direct work, flat raster, untiled
nodes, serial reductions, and direct edges are explicit values rather than missing fields. Choice values never carry
site identities, paths, target facts, encodings, or materialization results: `Tile` is axis-free and `Stage` contains
no slab names or resolved K chunk. The wire codec is injective: empty `TILE` means only per-cell, while a parallel
unit-register thread tile spells `f1`; `WORK` never changes the meaning of an empty node choice.
`ClassicMaterialization` separately maps accepted sites to `PlacedTile`
geometry and `ResolvedStage` transport facts. Construction enforces the value types; completeness, site scope,
node-sum agreement, worker inventory and thread limits, producer-band/TMA agreement, raster eligibility, target
choice availability, and current per-contraction transport agreement need the problem and are enforced by
`ClassicScheduleContext`. Every enumeration and decode leaf crosses that complete-schedule boundary exactly
once before search or lowering can observe it. A validated leaf retains its canonical codec row; inspection and
materialization reuse that row and typed schedule instead of repeating the compatibility walk. Encoding an arbitrary
schedule remains a validating public boundary.

Graph reconstruction is the staged exception forced by the wire dependency: a private codec step parses typed schedule
values and checks their canonical spelling, those values identify the separately encoded materialization sites, and
constructing the complete `TileOp` then performs the one context validation. Parsing alone is never an acceptance
boundary.

A schedule problem is factored into sites, one per node and the kernel site last; each site projects its factor from
static offers and the knob row, never from another selected choice. Their Cartesian product is the definition of the
candidate space. For unscheduled Fold program `p`, target `t` and row, Algorithm 1 is exactly:

    D(p, t, row) = K × ∏ N(node) × ∏ E(edge)
    Algorithm 1(p, t, row) = {a ∈ D(p, t, row) | extend(c + p + t, a) succeeds}

The one `ClassicScheduleContext` is the immutable `c + p + t` prefix. It owns compatibility state only and composes
each node and its incident edges, followed by the kernel factor, through `extend`; the row it never sees, because a
site the row names offers the row's value alone. The generic enumerator never imports classic scheduling. The context
retains derived physical-axis and fragment-seam facts outside the choice values. Domain membership uses the sites'
immutable indexes; local support is derived only after the context has selected one node and its incident edge
values, so a row that names a site does not construct the rest of the relation. Production may prune only prefixes
whose `c + p + t` state proves they have no completion.
The literal reference enumerator remains the oracle. Bounded-product checks and traversal-order tests require every
traversal order to produce the same complete set; the lowering implementation must satisfy that product contract.

A composed step — flash's `Σ Q·K` ahead of its `Σ_j P·V`, split-K's sliced contraction — used to be
the argument for `Statement`-hood: it has to appear at a POSITION in the emitted step stream. It does not
need to be a statement to get there. The tree already carries it: a composed node is an entry in
`operands`, and its position is produced by the derivation — `Fold.lower` places every term of the
tree at the shallowest scope binding its free coordinates, operands ahead of the term that reads
them. A loop-invariant scale `Load` ahead of attention's score contraction is that rule at work, not
a special case: it reads no coordinate the reduce loop binds, so it lands ahead of the loop even
though the cone that reads it rides inside. The only place terms become statements is `Fold.lower()`.

`Fold` answers no part of the statement protocol. Its `rewrite()` is the term's own entry, spelled like the
statement's so one caller renames or substitutes either vocabulary, but a body refuses a term and no statement walk
reaches one; no render function is registered for `Fold`. Impure computation stays in Loop IR until total lift; there
is no impure `Lambda` construction path.

**`nested()` is the STATEMENT protocol, and it deliberately does not reach a Fold's operand edges**
— it yields the lift body, and nothing at all for a contraction, whose algebra is meant to read as
edges rather than body deps. Every walk built on it (`Body.iter`, and so `Body.loads` /
`Body.writes`) therefore answers for a fully flattened stream only. The STORED tree is not one:
its operand edges are terms, and a statement walk over a lift body alone silently under-reports
everything beneath them.
Ask `loaded_buffers` instead whenever the answer must cover what a consumer of the STORED tree will
reach — the kernel materializer walks that tree, so anything deciding a node's graph inputs has to
see what it sees. Asking the lowered view there is what let a cut declare fewer inputs than the
kernel it produced went on to read.

## Invariants by stage

- **Frontend → tensor** (after `decomposition`): `LinearOp`, `MatmulOp`,
  `SdpaOp`, `MeanOp`, and the layout ops are gone. Only
  `ElementwiseOp`, `ReduceOp`, `IndexMapOp`, scan/gather/scatter, plus
  boundaries survive. (The broadcast-explicit invariant for
  `ElementwiseOp` inputs lives in `compiler/ARCHITECTURE.md`.)
- **Tensor → loop** (after `fusion`): only `LoopOp` + boundaries.
  Tensor-IR ops survive only *inside* `LoopOp.body` as the operation nodes of
  `Assign` values and as `Accum.op` (`ElementwiseOp` only — `ReduceOp` is not a valid body
  op; reductions are `Accum` statements inside a reduce `Loop`). `LoopOp` construction orders a free-loop chain by
  the row-major coordinate depth in its boundary writes; axis spelling is only the fallback when output storage does
  not totally order the chain. The resulting geometry, rather than source names, reaches Tile IR placement.
- **Loop → tile** (after the `tile/` passes): `LoopOp` nodes are replaced by
  `TileOp` holding the structural-IR root `op` directly (`tile/ir` — one `Fold` kind), structural
  placement, one accepted site-indexed `Schedule`, and separate `ClassicMaterialization`
  facts. A kernel's structure is read from each node's derived classification, not a Python kernel
  type. `010_lift` lifts the `Fold` tree (the loop nest reconstructed on demand; a `Loop` carries no
  annotation, it folds iff its body carries an `Accum`; the algebra is the term's own
  `lift` / `(init, combine)`) with an UNMAPPED `Placement`;
  The tile schedule maps the free axes onto the grid and decides the reduce `Reduce` via the single
  `REDUCE` codec knob (`g<n>` cta / `coop` (its width in `WORK`) / `r<n>` reg; the
  decision hierarchy = env pin > the deploy evidence hierarchy, and nothing
  else — there is no default partition). The knob is ephemeral — resolved here
  into the typed schedule's `Reduce`; the combine stays the `Fold` node's stored program. Any static
  `PLANAR` / `TWISTED` reduce is cooperation-eligible (degenerate
  `sum`/`max`/`mean` AND twisted online-softmax, scalar AND
  full-row outputs), and the schedule enumerates the serial fold beside every
  band the reduce extent can feed, whatever the grid measures. The one exception is a split's finalize, whose merge axis
  windows its whole parent: one partial per split per cell, serial only — its parallelism is the cells.
- **Tile → kernel** (after `lowering/kernel`): `TileOp` materialized to
  `KernelOp` whose body is a `Tile` (the thread-grid decode) over the
  lowered op tree. A cooperative `Reduce` lowers the reduce as a
  `Loop` with a `step` (lane-strided fold) + the derived algebra-generic
  cross-thread combine (`_factor.emit_combine`, reading the fold node's
  stored combine → `WarpShuffle` /
  `Smem`+`Sync`+`TreeHalve`, multi-component for a twisted fold) +
  the projection (a full-row output sweep distributed across the coop
  lanes, a scalar output guarded to lane 0); the `Tile` gains the coop
  lane axis and `block_threads = coop`. A **symbolic reduce axis**
  (dynamic `seq_len`) is supported — the strided `Loop`'s `< seq_len`
  bound is the runtime-extent mask (idle lanes fold the identity; no
  ceil-div / clamp) and the `Dim` name is threaded as a runtime `int`
  arg. Cross-CTA reduction splits are structural choices in `030_cut`. A symbolic FREE axis
  (dynamic grid), strided rows, and the tensor-core `warp_tile` are reserved future tiers.
- **Kernel → PTX** (after `lowering/cuda`): `KernelOp` replaced by `CudaOp` carrying the kernel's PTX, from the
  Kernel IR to PTX compiler (`kernel/ptx.py`, the Python entry of the `emmy-ptx` crate). A statement or an operation
  it has no rule for is an error.
- **Every buffer index spells every dim of its buffer**, `0` at a size-one dim, until it is flattened: one function,
  `address.flat_index`, sums the coordinates row-major over the buffer's shape (symbolic sizes included, each
  coordinate widened to 64 bits where the buffer can pass the 32-bit range) and refuses any other count, since
  without strides the coordinates cannot be summed into an address. A single coordinate is an already-flat address.
  A `Load`, a `Write` and a `CpAsyncCopy` take their flat index before anything prints them: a kernel body in
  `lowering/cuda` (`008_flat_indices`, after which the body's optimization simplifies the index under the launch's
  ranges), a Loop IR body where the runner renders it. The code generators take such an index as it is given. The
  PTX compiler still flattens for the statements that keep one index per dimension: a paged access, a `Write`
  under a Volta slab layout, the lane form of a `CpAsyncCopy`, the fragment statements and `TmaLoad`.

Multi-output ABI order always comes from `Node.buffer_names()`: matcher population reorders a body-carrying op's
input/output maps to the graph ports after body normalization, Loop execution returns outputs in that order,
`010_lift` copies every port onto Tile IR, and Kernel/CUDA lowering renders every `OutputSpec` and output pointer.
Independent body placement may reorder sibling writes without changing the ABI.

`Op.source` is the rewrite-chain predecessor — the engine's
`_apply_one` stamps it on every 1:1 in-place rebind, so a fully
lowered `CudaOp` carries the full chain back to its originating
`LoopOp` (`cuda.source.source.source`) without any rule needing to
pass it explicitly. The base-class field is keyword-only and
`compare=False`, so subclass positional construction and equality
keep working unchanged. `source` is excluded from
`Graph.structural_key` and from the variant key (`identity_key(with_io=True, with_knobs=True)`) — kernels rendered
along different lowering paths still dedup in the tuning cache.

**A statement is immutable data** — every concrete Loop-IR / Tile-IR / Kernel-IR statement (`Loop`, `Cond`, leaves,
`Tile`, `Smem`, `Sync`, `CpAsyncCopy`, `TmaDescriptor`, …) has named read-only fields, compares by content and is
hashable. To "edit" one, take a copy with `stmt.replace(field=value)`; nothing outside `ir/stmt/` calls
`dataclasses.replace` on a statement or lists its fields. A statement
type states its fields to the text reader and the structural form only. A pass that generalizes whole statements
reads each field by the name `fields_of` gives and rebuilds through `replace`, so it needs no dataclass behind the
statement type. Ops, by contrast, are frozen and
unhashable — rewrites replace the op and rebind its graph node. Op fields stored inside statements (`Accum.op`) must be
lightweight value objects (`ElementwiseImpl`, not `ElementwiseOp`) so the surrounding statement stays hashable.

## The statement module's interface

`ir/stmt/` is the vocabulary all three IRs share, so the rest of the compiler uses it through one package and nothing
else: no submodule path, no private name. The package exports the statement types, `Body` and `OutputSpec`,
`canonicalize_identity`, a few functions over statements (`free_names`, `exposed_defines`, `ordering_constraints`,
`dtype_promote`, `check_types`, `check_input`), the text form (`pretty_body`, `parse_body`), the entry points of
normalization and the steps a caller may run on its own (`_STEPS` in `tests/architecture/test_layering.py` lists them),
the two statement types fusion's body assembly in `ir/loop/` builds a region with (`Call`, `Subroutine`), and the names
of a statement type's fields (`fields_of`). The statement types, `Body`, the protocol, the text, the value numbering and
the normalization are implemented in Rust — the `emmy-ir` crate, reached through the `emmy.emmy_ir` extension
(`crates/emmy-ir/ARCHITECTURE.md`) — and the package is the glue over them: `__init__.py` re-exports the names, and
`glue.py` writes the few members that take a Python function and keep its results (`rename` by a function, `rewrite`
under a `Sigma`, `Body.fold`, the identity with its typed roles); `Body.map` and `map_expressions` call their function
from Rust. The package imports expressions, axes, the sigma and the wire form: no op, tensor, graph, backend or
pipeline. `tests/architecture/test_layering.py` pins the export list and both directions.

**The statement protocol** is what a statement type owes, all of it methods on the statement type. No statement type
writes them: the shared statement types are declared (below), and a layer adds a statement type of its own by declaring
it, and nothing else:

| Group | Members |
| --- | --- |
| Traits | `pure` |
| Reads and writes | `deps`, `defines`, `external_reads`, `external_writes`, `local_decls`, `bound_axes`, `binds_axes` |
| Structure | `nested` with `with_bodies`; `expressions` with `map_expressions` |
| Rebuilding | `_rewrite` (behind `rewrite`, `rename` and `substitute`), `rename_buffers`, `replace` |
| Display and storage | the text, a statement type of another layer through its declaration; a body's text is its wire form |

Each reading member has a rebuilding half: `with_bodies` takes what `nested` returned, and `map_expressions` applies a
function to each expression `expressions` lists, in that order. `bound_axes` are the axes a statement binds and
`binds_axes` the names it brings into scope, which are those axes' names and any other name it hoists. `rewrite` is the
one entry for renaming and substitution; it drops the substitutions a statement's own binder shadows and hands the rest
to the statement type's `_rewrite`. `tests/compiler/ir/stmt/test_protocol.py` checks that every statement type in every
layer states the protocol, and the rebuilding halves on an example of each shared statement type and each Kernel IR
statement type.

**A declared statement type** is a statement type stated as data: a struct in the crate's one declaration list
(`with_statement_types!`) whose fields carry a type and the roles that say what the field is to the rest of the
compiler. The roles are names the statement defines, reads, updates in place or binds for its own use; buffers it reads,
writes or declares kernel-local; expressions; axes it binds and names that follow them; a child body; statements it
carries; the body of a pure term; and records whose own fields play roles. A field with no role is plain data. The crate
writes every protocol member from the roles once, and the extension generates the Python class of every statement type
from the same list, so a declared statement type writes none and no statement type is ever written as a Python class:
what it reads is its `reads` and `updates` fields, a rename maps every name field and every expression, a buffer rename
maps the buffer fields, and so on. Two roles hold statements that are not a child body. Carried statements (`stmts`: the
cells a `RegStore` stores with it, the combine of a `TreeHalve`) are part of the statement: they are rewritten with it
and their buffers, expressions and free reads are its own, a name one of them defines or the statement binds being
hidden. A term (`term`: a `RegStore`'s epilogue) keeps its statements' names private: a rename reaches only the
coordinates its expressions read. An expression field that is also a `reads` field is read through: the names its
expressions mention are names the statement reads (a `Load`'s index, a `Select`'s predicates, a `Cond`'s condition). A
number where an expression is expected is plain data (a constant stride).

The shared statement types and the Kernel IR statement types are all declared, in one list. A statement type whose
member the roles cannot give is a missing role, not a hand-written member; the shared statement types state three, which
`test_protocol.py` pins: an `Accum`'s reduced axes follow a substitution that splits an axis, and a `Let` and a `Call`
read buffers their fields do not name (inside an expression, through the subroutine).

Behaviour that is not on this list lives outside the module as a function over statements. The Loop IR runner's
host C++ is the main case: `ir/loop/render.py` holds the render context, the index flattening and one render
function per shared statement type, dispatched on the statement's type. A Kernel IR statement has no host
rendering; its code is the PTX compiler's.

**`Body`** is an immutable sequence of statements, built from any iterable. A slice or a sum of bodies is a `Body`;
two bodies with equal statements are equal and hash alike; a statement placed in a body is the same object every
time it is read, which passes rely on when they key side tables by statement; it survives the wire form and
pickling. It is not a `tuple` and equals none: of a sequence it has a length, iteration, indexing and slicing, and a
field that holds one defaults to a `Body`. Its identity reads an axis's window, which equality leaves out: two bodies
may be equal and key apart. Its executable normal form is cached on that `Body`; the memos shared across bodies (the
normal forms, the identities) are keyed by the body's exact form, which reads the windows, hints and the bits of every
number, never by equality or by text.
Callers use its walks (`iter`, `map`, `fold`, `iter_of_type`,
`loads`, `writes`, `carries`, `accums`, `loops`), its def-use readings (`definitions`, `ssa_uses`, `axis_names`,
`axis_dependencies`, `backward_cone`, `pruned`, `defined`, `free`), its buffers (`buffers`), its orders
(`topological_order`, `coalesce`), `rename_buffers`, and its identity (`identity`, `structural_key`).

A name question is asked of a scope, so a body answers it once and keeps the answer: `defined` is every name a
statement of it defines at any depth, `free` every name it reads from outside — SSA reads and coordinates — less what
it defines or binds, `buffers` the external buffers it reads and writes, kernel-local declarations left out, and
`pruned(roots)` the body cut to what the roots need, nested bodies cut too. A name the body defines anywhere is not
free, wherever it is read. One statement's answers, `free_names` and `exposed_defines`, are built from its nested
bodies' kept answers, so asking costs the statement's own fields, not a walk of its subtree.

**A body has one text**, which is also its wire form. `str(body)` is it and `parse_body` reads it back to an equal
body, so the text says
everything a statement holds and nothing derived from it: a field at its default is left out, an axis carries its
window and a symbolic extent its hint. One statement is one line, a block's statements sit indented two spaces under
its header, and expressions are in their own text:

```
let f32 v0 = 0.125
for a0 in 0..4:
  for a1 in 0..seq~128:
    in0 = load x[a0, a1]
    v1 = 2*in0 - v0 + 1
    acc0 <- add(acc0, v1) over a1
  y[a0] = acc0
```

A subroutine a call names is defined once, ahead of the statements, and the call spells the buffers it binds. Since
subroutines compare by object, what a text read back keeps is which calls share one. The text does not say that a
subroutine is the canonical form of its content, so a pickle carries that beside the text: a body, a statement or a
subroutine a worker process hands back calls the canonical objects again, the ones a kernel formed in this process
calls. A reader that tells two calls of one subroutine by the object (the cut, grouping the stores that share a value)
then reads a copied kernel as it reads the kernel it was copied from.

The printer and the reader sit side by side in one file of the crate, one clause per shared statement type, and its
documentation is the grammar. A statement type of another layer (the Kernel IR's thirty) prints and reads through its
declaration: its class name, the fields not at their default as `field=value` in parentheses, and one indented block per
field that holds statements — `Smem(name=s_x, extents=(64, 64), dtype=f16)`, `Tile(axes=(a0 in 0..64),
block_threads=128):` over its body. Each value is spelled by its type and read by the field's declared type, so a layer
that adds a statement type adds no printer and no reader. The crate's text tests hold both directions over one example
of every statement type, and `tests/compiler/ir/stmt/test_text.py` over every corpus kernel and the Kernel IR of six
corpus lowerings.

The tests under `tests/compiler/ir/stmt/` state what goes into the module and what comes out, and hold for any
implementation of it. The normal form is held under `tests/compiler/forms/`, as data: the forms that were decided, the
bodies that must settle, the kernels held to their values, the kernels that are one, the Kernel IR bodies the optimizing
steps read and the expressions the crate simplifies (see its `ARCHITECTURE.md`). The crate keeps the tests no such case
can hold: one step's own result, an error, the memo (`cargo test -p emmy-ir`). The extension exports the driver and the
steps a pass calls, no other.

## `base.py`

Cross-cutting root. Imported by every dialect, imports nothing from
them.

| Symbol          | Role                                                                           |
|-----------------|--------------------------------------------------------------------------------|
| `Op`            | Base class. Subclasses implement `infer_output_shape` and `forward` (numpy).   |
| `InputOp`       | Sentinel: graph input tensor. Value supplied by the executor.                  |
| `ConstantOp`    | Sentinel: weights / scalar constants. Scalars carry `value`; tensors carry `source_path` / `source_shape` / `source_dtype` (the safetensors / `nn.Module` address) plus `load_ops` — a chain of frontend ops applied at bind time by the loader. `source_parts` is the multi-source alternative: `(path, shape)` pairs the loader reads and concatenates along axis 0 before running the chain. `source_graph` is the N-source bind record (`032_fold_constant_subgraphs`' collapsed static cone): a mini-graph whose external leaves name source paths and whose scalar leaves carry values — the loader binds/evaluates it through the NumPy backend, then runs the chain. Exactly one of `source_path` / `source_parts` / `source_graph` is set on a loadable constant. |
| `_keepdim_axis` | Shape helper shared by `ReduceOp` (tensor) and `MeanOp` (frontend).            |

## `expression.py`

Shared expression sublanguage used by every IR layer: `Load.index`,
`Write.index`, `SelectBranch.select`, `IndexMapOp.coord_map`,
`Loop.range`/`step`, `Cond.cond`, etc. Imports nothing from
other IR files.

An expression has one text, `str(expression)`, and `parse` reads it back to an equal expression: C-like, parenthesized
only where precedence needs it (`a5 / 128 * 128 + a6`). The same text is the expression on the wire, in every listing
and in every error message, so there is no second printer to keep in agreement. A name that is no identifier, or that
the reader would take for something else (`true`, a GPU built-in), is written between backticks. Text that holds
expressions among other things is read by a subclass of `Parser`, which takes each expression where it stands.

| Symbol                                                                       | Role                                                                     |
|------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| `Var`, `Literal`, `BinaryExpression`, `Builtin`, `FunctionCallExpression`, `TernaryExpression`, `CastExpression`, `FlatIndex` | Expression nodes, implemented in the `emmy-ir` crate and exported here. An operation over its operands is one node in the crate; `BinaryExpression` (an operator over two operands: `op`, `left`, `right`) and `FunctionCallExpression` (`name`, `args`) are the two views Python takes of it. Each has `eval(env) → value/ndarray`, `substitute(mapping)`, `free_vars()`, plus the generic tree walks `subterms()` / `children()` / `rebuild(fn)`, and the Python operators build them. `FlatIndex` is a buffer coordinate's row-major offset, flattened against the buffer's shape at render time; it only appears in a kernel body. |
| `Expression`                                                                       | The base class. Its text is its wire form and its structural form; `repr` is the constructor form the graph's dict form reads back. |
| `PLACEHOLDER_PREFIX`, `placeholder`                                          | Convention for output-coord placeholders in coord maps.                  |
| `affine_terms`, `affine_sum`, `affine_node`                                  | The crate's one affine form: a value's `(coefficient, operand)` terms, offset and whether a float literal fed it, the sum they spell, and whether a node is one of the form (a sum, a difference, a negation, a literal scale or a quotient by a literal). Every reader that takes a sum apart uses these; none carries a list of operation names. |
| `IntegerPolyhedron`                                                          | The one reading of a condition: the integer points a conjunction of affine comparisons over loop coordinates holds at, built a constraint at a time (GLOSSARY). The normal form spells a condition from it, and every step or pass that asks what a condition says (a range, a pinned coordinate, whether a test follows or cannot hold) asks it; none matches a spelling. |
| `QuasiAffine`                                                                | The one reading of an integer expression with a quotient or a remainder by a number: whole multiples of names, of floored quotients of such sums, and of what it does not read into (GLOSSARY). A remainder is the sum less its quotient, so two spellings of one index read alike. The simplifier writes every such quotient, remainder and sum as this reading spells it, and decides a test by its range; the solver of a subroutine's parameters reads what each place passes as such a sum, over the digit names it cuts a coordinate into, and it and the cut of a loop into its digits ask this reading which numbers a coordinate is divided by; the form of an index (`IndexForm`) is such a sum, one choice between two, or a sum kept between numbers, a clamp. Python reads it as `ir.expression.QuasiAffine`: the alignment proof of a copy, the split-store reader, the step of a flat address along an axis and the Tile lift's divisors of a coordinate ask it. |
| `promoted_dtype`                                                             | The dtype a value computes at: the table's promotion of its named operands, node by node; a literal contributes none. The rule is the crate's (`types.rs`), which the merge of a sum's terms asks too. |
| `assigned_dtype`                                                             | The dtype an assignment that says none computes at: `promoted_dtype`, but f32 for an f16 square or power. The compiler stamps it and the normal form reads it. |
| `folded_dtype`                                                               | The dtype a fold by an operation (its name) holds: a max or a min its values' own, any other the widest of their kind (i64 for an integer, f32 for a float). The compiler stamps it, the cut types a reduction's workspace by it, and the normal form reads it. |

## `frontend/ir.py`

Ops captured directly from PyTorch. Every one has a decomposition rule
under `pipeline/passes/frontend/decomposition/`; after that pass none of these
remain.

| Group         | Ops                                                                                                      |
|---------------|----------------------------------------------------------------------------------------------------------|
| Layout-only   | `TransposeOp`, `ReshapeOp`, `SliceOp`, `CatOp`, `UnsqueezeOp` — rewrite to `IndexMapOp`.                 |
| Compound math | `LinearOp`, `MatmulOp`, `SdpaOp`, normalization/reduction ops — rewrite to elementwise + reduce chains. |
| Convolutions  | `Conv1dOp`, `Conv2dOp`, `ConvTranspose1dOp` — im2col maps contracted by one `MatmulOp`, or shifted taps.   |

`CatOp` takes any number of tensors: each becomes one `IndexMapOp` source, selected below its end on the cat axis.
Dense `conv1d` and `conv2d` build one im2col map and one GEMM; depthwise `conv1d` sums shifted taps instead.
`conv_transpose1d` lowers in polyphase form: output `q * stride + r` takes phase `r` of a stride-1 convolution over
`K / stride` taps, so one GEMM with `C_out * stride` rows does exactly its multiply-adds and an index map interleaves
the phases. Zero insertion would multiply by zero `stride - 1` times out of `stride`. The tracer captures only these
forms and rejects groups and dilation it cannot lower. A conv2d or conv3d whose kernel covers its whole input — a
vision patch embedding — is captured as the linear layer over flattened patches it computes.

## `tensor/ir.py`

Minimal IR fusion consumes. `IndexMapOp` is the unified layout-only op;
it replaces the frontend layout ops via `coord_map` expressions.

| Symbol                               | Role                                                           |
|--------------------------------------|----------------------------------------------------------------|
| `ElementwiseOp`                      | Per-element scalar function (`add`/`mul`/`where`/`exp`/`sin`/`cos`/…); unary `pad` is the frontend's exact zero-width identity. |
| `CastOp`, `BitcastOp`                | Numeric conversion and same-width bit reinterpretation.       |
| `RangeOp`                            | One-dimensional integer sequence, static or of a symbolic length. |
| `ReduceOp`                           | Collapse one axis via associative binary op, over the whole axis or the `range` of it the op states. |
| `ScanOp`                             | Cumulative variant of reduce.                                  |
| `GatherOp`, `ScatterOp`              | Data-dependent reads / writes.                                 |
| `IndexMapOp` + `IndexSource`         | Unified layout-only op over `Expression`.                            |

`RangeOp`, `CastOp`, and `BitcastOp` are generic value operations, not checkpoint-format operations. Their current
consumer is static reconstruction algebra, so `032_fold_constant_subgraphs` removes them before Loop lifting. A
future runtime consumer may add ordinary lifting for the same semantics without changing checkpoint ingestion.

Op metadata (arity / `commutative` / `associative` / `identity` /
`has_identity` / `selecting` / `semiring_product`) lives on `ElementwiseImpl` in
`ir/elementwise.py` — the single source of truth shared across elementwise,
reduce, scan, and accumulator use sites. The algebraic traits are what
reassociation gates (split-K, cooperative tree-combine) query instead of matching
op names. The per-op trait *properties* (`op.semiring_product` — is this op a `⊗`
in some semiring) and the binary method `⊗.distributes_over(⊕)` (does this product
distribute over that reduce — the `_SEMIRING` table, only `(+, ×)` today) live on
`ElementwiseImpl`; the module's op-name-free **role queries** the planner /
atom-cell matchers ask round them out: `reduce_canon` (alias →
base combine, `sum` → `add` …) and the `_REDUCE_SPELLING` registry
(`reduce_spelling`) — the single op-keyed table
behind the four sites that used to switch on the reduce op name (`Accum`'s render's
`+=` / `*=` / `fmax` / `fmin`, `kernel/ir._binary_combine_expression`, and
`ReduceOp.forward` / `ScanOp.forward`'s numpy reductions). `op.selecting` (the
max/min family) drives the init-placement dtype choice. `op.decodes` names the storage
dtype an op is the decode cast for (the f8 family today) — the trait the tile binding
arm's factor hoist queries instead of matching op names.
Non-ufunc scalar functions whose arity cannot be read from NumPy declare it in the same module; ternary `where` is
the current example. Its condition and both value operands are explicitly broadcast before the elementwise node.

## `loop/`

One `LoopOp` = one GPU kernel described as an SSA program over named
iteration axes. Free vs reduce is inferred from body structure — a
`Loop` is a reduce Loop iff its body holds a carrier, an `Accum`. `is_reduce` (and axis threading
and the other carrier-agnostic checks) test exactly that — the carrier is a plain `Statement` with the
reduce-surface methods, no shared base class. `Accum` exposes `associative` / `commutative` /
`has_identity` traits, forwarded to its scalar `op`. A reduce `Loop` carries no annotation — it
folds iff its body carries an `Accum` — and NO algebra payload (the fold's ⊕ lives on the `Fold` node's
stored `combine`). Commutativity
is unused — split/reorder legality is a future cooperative-tier concern, recorded
structurally when it returns.

A recurrence's state is NOT a fold: it is a subroutine with a seed. A fold's meaning is its op: ⊕ is a monoid, so its
steps may run in any order, its seed is the op's identity, and the carrier is one scalar inside the loops over the
cells. A carried state is the opposite on each count: its steps run in order, its step is any computation, its seed is
named, and it has cells — a delta rule's step reads OTHER cells of its own state (`k @ S`), which needs the loop over
the steps OUTSIDE the cells and the state kept across them. A recurrence spells that as a `Subroutine` whose first
parameter is the step and the rest the cell, and whose body reads itself one step back with `Recur` (`v = recur(p0 - 1,
k, p2)`), at any cell; its `seed` is a subroutine over the cells, the value before the first step (`sub S(...) -> v seed
T[b]:`, the buffers the seed reads), or one number (`seed 0.0`): the normal form writes a seed that is a literal and
nothing else in place, and a read before the first step binds the number. A `Recur` names no target, so a subroutine never holds itself. The body around it
reads the recurrence at a step with a `Call` like any subroutine. A recurrence's own body holds every operation
(`recurrence` in `loop/assembly` writes it from a body that stores the state at its step and reads it one step back).
Several states are one recurrence each, and a recurrence may be called from inside the step of another: its state starts
from its seed at every call. A fused kernel holds every recurrence of its region: one a reader calls at any step, one
called from another's step or seed, a seed a producer computes (`recurrences` lists them in dependency order). The Tile
lift holds them all (`pipeline/passes/ARCHITECTURE.md`).

Every reader that needs the state as memory reads the recurrence's storing kernel (`stored_in_place`, which reads
every other subroutine written out): the one writer of a subroutine's storing kernel, `cut_subroutines`, run in place,
stores the recurrence's value at its step and cell into a buffer the subroutine names, and a `Recur` becomes a load of
that buffer one step back. The step is the buffer's first coordinate. The cells follow in the order the kernel's walk
reaches them (`walk_orders`, the layout every stored value has: each argument of the call by the innermost loop it
reads, the slower ahead), which is no order of the recurrence's parameters: where a cell stands in a state's store is
a layout, and a layout follows the kernel that reads the value. The seed is handed out over the cells in that same
order, and every reader finds a cell by what the step does with it, never by its place. The steps of every recurrence
are one nest of their own, the step outermost and the cells inside it, and every call of it reads the state there, a
call at the step's own coordinates too. So the steps never stand inside a loop over cells they mix. The nests are
given in no order (`storing_nests`): the normal form places each behind what it reads (`stores_ahead_of_loads`, below)
and gives the steps of a state the loop its readers share. A read of the cell its scope has just stored is the value
stored there. The seed comes back beside the body. A kernel that runs the steps itself stores the seed in the state's
own buffer, in a slot ahead of the first step (`seeded`, over the nests as `storing_nests` hands them out): a step
loads the slot at its own coordinate and stores the next one, which is how the host runner and the lift read such a
kernel.
The Tile lift keeps that form for every kernel. Where the loop of the step is outermost and reads the state one step
back, the classic schedule may launch the kernel once a step instead, along a serial axis
(`ir/tile/ARCHITECTURE.md`): the term is then one step, and the state a buffer in global memory or register fragments.
Kept in one launch, the state is in global or shared memory.

**A loop may walk a range.** A `Loop` states where its axis walks when that is not all of it: a start and an exclusive
end (`axis::Range`), each an integer of the coordinates around the loop and the symbolic dims. Its text is
`for a4 in 0..a0 + 2 of 62:`. The values lie inside `0..extent`, so the extent stays the bound every index is analysed
under, and the range says how many trips the loop takes. A condition on a coordinate is a select in a body or a range on
a loop. A select decides what a cell computes and every trip evaluates it. A range says which trips there are. Three
writers state ranges: the cross-CTA split (each block of the stream), the roll (a loop that grows with the step) and the
attention decomposition (the keys a row folds). The normal form simplifies a range under the loops around it, and gives
a reduction that folds nothing outside a bound on its axis the range that bound leaves (`guards_as_ranges`). A range that
leaves its axis one value reads that value as a number. The `Fold` term
keeps the range of the axis it binds as a stored part, the lift and `Fold.lower` carry it, and the Loop IR runner and
the CPU code generator walk it. The classic schedule and the kernel lowering read the kernel through `TileOp.scheduled`,
in which every term keeps its range and a kernel tier reads it (`ir/tile/ARCHITECTURE.md`). A loop may also state a
`step`, how far its axis moves each trip: a kernel loop takes one where the threads of a block stride through an axis,
and a Loop IR body states none.

**The algebra is in the term, not a tag.** There is no stored / derived `AlgebraKind` and no op-tree node zoo. The
stored tile IR has exactly **ONE node kind**, `Fold` — `reduce(⊕) ∘ map(f)` in the λ-foldMap spelling:

- an OPTIONAL iteration `axis` (`None` = the zero-axis node) — a NAME, derived: the lift's first param when there is a
  combine. A term carries no extent at all: the coordinates it reads are the lift's trailing params, and the extent
  and window of every axis, bound or read, live in the kernel's AXIS TABLE, `TileOp.axes` (the free axes, each
  reduce axis, a split's slice and partition, a sweep). `Fold.lower` takes the table whole — a reduce loop reads its
  axis from it, and only the closed program opens the free coordinates' loops — and every kernel-side reader asks
  `Sched.axis_of` rather than the term. So a term is its function, whatever domain it is evaluated on; a sum over
  128 and one over 256 are one term under two tables, like a slab under two M.
- a pure `lift` `Lambda` `λ(k, v₁…vₙ) → S` — the element's SINGLETON state (ι is spelled in the lift;
  softmax's is `(x, 1)`);
- the monoid's flat `(init, combine)` fields — ONE program, whose results ARE the fold's accumulator names;
- a symmetric tuple of `operands` — the CLOSED inputs, each an edge, bound POSITIONALLY to the lift params. The
  params are the term's OWN names (`Fold.bindings` pairs each with its edge and component); nothing above an edge
  reads how the edge spells its results until the term is rendered — `Fold.applied` is the lift with the binding
  applied, and `step` / `lower` / the projection-region reader emit that form, so a lowered body reads producer
  names throughout while a rewrite that swaps an operand touches no name at all.

**`Map` and `Contraction` are DERIVED READINGS, not stored kinds.** Each is a reading of the stored params:
`axis is None` for the projection, `as_contraction()` (a `ContractionView`, or `None`) for the bilinear one, beside
`as_slab()` and `as_reduction()`. A reading cannot be constructed, subclassed or annotated, which is the point —
there is no type to dispatch on and no second place for a fact to live.

- A ZERO-AXIS fold is what `Map` was: no iteration and no monoid, its `lift` IS the per-cell projection. So
  softmax's normalize and RMSNorm's are one kind composed at two depths.
- The BILINEAR shape — operands `(b₀, a, b₁…)` under a `multiply` lift with a componentwise-additive
  combine — is what `Contraction` was, exposing `a` / `channels` / `b_trans` off `operands`. The roles and the
  orientation are read off the first channel's streamed edge and serve every channel, so a fold whose channels
  read different B spaces, or the same one the other way round (a Gated DeltaNet gate's per-head `X[h, d, k]`
  beside its `W[k, h]` projections), is no contraction and lowers through the generic path. The `⊗` and the
  additive fold `Accum` appear in the DERIVED `Fold.loop`, never as stored loop syntax.
- Every ROLE derives from arity (`Fold.role`, never stored): `FREE` with no axis, `TWISTED` off the combine's
  claiming family, `CONTRACTION` off the bilinear reading alone, `PLANAR` otherwise. `ops.head` reaches the node
  through the projection wrapper. Scheduling reads these facts directly from the Fold tree; `Fold.lower()` is
  reserved for callers that consume Loop IR.
- A SCAN is a fold with a per-step `observe` — a pure `λ(axis, *state)` run after each combine whose fresh results
  only boundary output writes consume. Its schedule preserves every prefix: a serial fold, or a cooperative warp
  prefix scan at a root without a provider chain. Register partials and cross-CTA splits remain unavailable.

`Fold.lower(bound, stores)` flattens the term to the loop nest: a plain loop for every free coordinate the caller left
unbound, outermost the one the most terms share, the reduce loop of each term innermost, every term placed at the
shallowest scope binding its free coordinates, and each boundary store right after the term defining its value. A term
read under a loop it does not depend on is defined again there, and its stores stay at its own scope: a cell is stored
once, and a term lifted from a kernel lowers back to the loops of that kernel. A value of the tree a term or a store
reads by name, such as the expert a gathered row belongs to, counts as the coordinates of the term that defines it,
since no loop binds a value. A term's coordinates there are those its own
step reads, directly or through the operands it reads: an operand it only carries to a store — a multi-output root's
per-page and per-slot results beside a count — takes its own loop beside the others, never one nested in another's.
Loops carry NO algebra and no annotation, so the derived nest depends only on what is stored, which is what makes
every identity of the term a digest of its lowered body — there is no separate term hasher. The `TileOp`'s body
identity is the canonical digest of the nest `lower()` derives (the body is the term's normal form); the variant key
(`identity_key(with_io=True, with_knobs=True)`) folds the schedule-free body identity with the knobs; and the deploy
join key (the deploy identity (`identity_key(with_io=True)`), over `TileOp.loop_body`) types the roles the body reads
its buffers through, so term re-spellings and cluster-sibling ops that lower alike share schedule evidence. A read
walk STOPS at a statement whose **`deps_deep` flag** is set (a protocol flag the crate keeps beside `pure`, unset by
default; `Call` sets it): its `deps()` already answers for the whole subtree, scope-correctly, so the walk does not
re-walk `nested()`, whose flat namespace cannot see the subroutine's own params.

A reduce is a contraction not by "two loads" but by the genuine algebra — the lift ⊗
**distributes over** the fold ⊕ (`multiply` over `add`; *not* `add` over `add`, a sum of two
operands) and exposes two distinct free-axis operand roles (`x[m, k]·x[m, k]` is a squared reduce,
not a contraction). Tile IR canonicalization constructs that form from a flat Fold when the
semiring and operand roles prove it; the mma atom tier reads the resulting Fold operands.

**The `Algebra` bundle is retired** — the stored term keeps exactly ONE spelling of ⊕, the
`Fold` node's flat `(init, combine)` pair, and everything else derives where it is consumed.
`Lambda.componentwise` builds a plain fold's combine and `Lambda.components` reads the shape back off any
stored combine (the componentwise op vector, or `None` for a twisted program — no family annotation); the `Fold`
rewrite handler renames the combine through `Lambda.rename` in lockstep with the body, and `Fold.canonical`
renumbers the combine's own names (its second operand, its temps) after the term's, so how a fold spelled its
accumulators never reaches the form. The state⊕state combine's one statement realization is the term's
own `Fold.merge(other)`, of which `Fold.step` is the instance at the injected singleton; the kernel
materializer reads the algebra through `Fold.as_reduction()` (the `ReductionView`: states, the
second operand's names, the terms, the componentwise op vector or `None` for a twisted combine) and
`merge` for cross-thread partitions. A *degenerate* fold is a plain `sum`/`max`/`mean` reduce; a
*twisted* one is online-softmax; a contraction's algebra is the degenerate algebra of its additive
fold.

The neutral element IS stored, as `Fold.init` — a monoid is `(S, ⊕, e)`, and a term that kept only
`combine` would be storing a semigroup while calling it a monoid. What is NOT stored is any
emitter's use of it: a degenerate fold dissolves into its `Accum`s and takes each fold's seed from
its `op.identity`, and a twisted fold's merge derives its own (`Fold.merge` spells the combine as
`Accum`s, never reading the stored `init`'s `−inf`). So `init` is algebra the term owes
its own definition, not a value the lowering path consults — which is why removing it would change every
`structural_key` and, with it, every variant key (`identity_key(with_io=True, with_knobs=True)`) used by tune DB
measurement replay and the cubin cache, in exchange for a field nothing reads.

**The twisted combine — a recipe, never hand-authored on a term.** Transport of structure: a monoid `(·, e)`
conjugated by a bijection ψ gives the twisted combine `x ⊕ y = ψ(ψ⁻¹(x) · ψ⁻¹(y))`, associative because the base
monoid is. A **recipe** (`ir/pure/twist.py`) states exactly that — the base's componentwise ⊕ per state, its
per-element lift, ψ and ψ⁻¹ — and beside the definition stores what conjugation does not give stably: one pattern per
channel (the per-element map a dependent reduce's lift must spell, over ROLES — `exp(s − g)` for a denominator,
`exp(s − g)·v` for an expectation, `(s − g/N)²` for Welford's deviation, where `N` is the literal static extent of
the fold and nothing else: normalization spells the division as the product by `1/N` where that is exact, so one
pattern matches a traced mean of any width, and a load or any other number declines), what each state is at the
singleton (`1`, `v`, `0`), any state the two-pass form never had (Welford's count and running mean), and the fused ⊕
in its stable spelling: two lambdas over roles for an open channel count (softmax's pivot advance and the one-sided
scale each channel takes to the advanced pivot, the two sides then joined by the channels' shared ⊕ — one recipe for
softmax and flash attention alike) or one lambda over every state pair (Welford's fixed carrier
`(sum, count, mean, M2)`). `Recipe.program(states)` instantiates either over a fold's state names by renaming, and
the definition certifies the data: the program is the conjugate of the base on random states, the seeds are the base
identities under ψ⁻¹, the injections are the lift seen through ψ, and the seed merged with itself is the seed
(cooperating threads past a short extent hold it, so Welford's merge keeps its divisor at one or more).
`Fold.fuse(recipe)`
fuses a reduce onto the reduce it reads, found among its operands, and the fused fold stores the recipe in its
`twist` field so the stable ⊕ derives rather than being baked in: the pivot's state is the lift param bound to it,
the score is the sub-cone of the lift equal to the pivot's own per-element map, through each projection's components.
Operand values compare by their lowered statement identities and buffer roles under the actual coordinate scopes;
the candidate's stream coordinate is substituted by the pivot's before comparison. Captured-coordinate parameter order
does not change the value, while a different buffer or index does. What remains, in role order, must equal a channel's
pattern by canonical form. A click gives the role-to-name map and the recipe instantiates itself by renaming; no recipe
names a term's variables. Online softmax and flash attention are one recipe: the expectation channel joins by the same
call, the pivot then being the fused fold. A shared dependent reached again through another score cone reuses its
carried state only when its channel, seed and injected value agree under the actual operand bindings. Conflicting
definitions of one state name are an error. **Example** — the online-softmax carrier: state `(m, d)`, partial
`(score, 1)`, identity `(−inf, 0)`, merge `m_new=max(m,s); d=d·exp(m−m_new)+exp(s−m_new); m=m_new`.

**The λ-foldMap primitives** (`ir/pure/lam.py`) — the finished algebra vocabulary the tile IR
stores against (see the tile-lowering ARCHITECTURE for the storage story). `Lambda(params, body, results)` is the ONE
binder kind over the reused stmt vocabulary — a `Body` of PURE stmts only (ANF ≙ a let-chain), validated at
construction via the **`Statement.pure` trait** (declared on the `Statement` interface, conservative `False` default;
`Load`/`Assign`/`Select` and the structural `Fold` node opt in; `Accum`/`Write`/`Init`/`Loop`
never do — no
isinstance whitelist), with results-defined checked there too and α-invariance by canonical renumbering
(`Lambda.canonical` — free names never renumbered). A term is closed over its coordinates by construction — values
arrive through operand edges, and only the enclosing iteration axes are read from outside — so `Fold.canonical`
(and `Lambda.canonical` for a lambda) is the one cross-scope equivalence the Tile canonical forms and the lowering
passes (cone sharing, twisted-pair recognition, seam value clustering) all consult.
`Lambda.__post_init__` installs the
normal form's body order (the crate's `fragment_order`: the canonical order's ranking with the names kept, a read of
a parameter ahead of the body's rebinding of it reading the parameter, a body whose statements wait on each other an
error) and commutative argument order, so these context-independent storage invariants do not
belong to `Fold`, `TileOp`, or the structural-key path. Contraction operand roles live on Fold edges, so sorting a
commutative product's arguments does not change them. Formation is strict: a kernel's writes ride
`TileOp.output_specs`, and synthesized split-reduce loops remain Loop IR until the new kernel re-enters total lift. A
result
may be a bare
`float` literal — ι is spelled in the lift (softmax's singleton
is `(x, 1)`). The monoid is the `(init, base)` pair stored directly on the `Fold` beside the optional `twist`
recipe (the `Monoid` wrapper class dissolved at 1r) — `base : S × S → S` a pure `Lambda`, always the componentwise ⊕
that `Lambda.componentwise` builds, whose results carry the fold's REAL accumulator names. The ⊕ the fold folds with
is DERIVED from that pair (`Fold.combine` — `base` itself when `twist` is `None`, the recipe's stable conjugate
`psi(psi_inv(x) base psi_inv(y))` otherwise), and the serial streaming step is derived from it in turn (combine
specialized at the singleton), so there is one stored spelling of the algebra and update-vs-combine consistency holds
by construction. A `Fold` carries NO
precision: accumulator dtype is a KERNEL-IR fact, stamped on the lowered `Accum` by the Init-placement pass, and a
reduce `Loop` arriving with a typed `Accum` is not canonical input to total lift. A twisted monoid's combine is the
recipe's program, reached by NAMING the recipe the fold instantiates rather than by restating it; the fusion that
names it recognizes the pair by canonical form (`Fold.fuse`), never by a stored family name;
`tests/compiler/ir/pure/test_twist.py` pins its associativity on random states.

### `loop/ir.py` — LoopOp types

| Symbol                       | Role                                                                                                              |
|------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `Axis`                       | Named iteration variable (`name`, `extent`). Defined in `ir/axis.py`, re-exported here. Carries an optional `window` (`Window` — the `parent` axis this one is a slice of, and whether the slice is a cross-CTA `partition`): the ONE windowing concept, and never a range — a reduce states the range it walks on its own loop or fold, and a kernel loop its own range and step, derived where it opens; `source_axis` is the derived compat read (`window.parent`). Excluded from equality / hashing. |
| `LoopOp`                     | One kernel. Stored field: `body` (nested `Loop` tree). Computed: `axes`, `loads`, `accums`.                       |
| `Load`                       | Body-form external read: `name = load(input)[index...]`. `input` matches the producing graph node's id.           |
| `Assign`                     | The one scalar definition: `name = value`, `value` one operation over names and literals (`exp(x)`, `2 * x - y`: an affine region is one node), with an optional `dtype`. |
| `Accum`                      | Reduce accumulator: `name = op(name, value)` inside a reduce `Loop`. Initialized to its op's identity. ``axes`` lists the reduction axis names — propagated through Sigma renames (including σ-splits via `Expression.free_vars()`); the escape-analysis helper derives cross-thread cooperativity from ``axes ∩ enclosing ThreadTile.axes``. |
| `Recur`                      | A recurrence's read of itself at `args`: `name = recur(args)`, the step first. Before the first step it reads the recurrence's seed at the cell, at every step before the first: a source with more than one starting value would need a seed per step back, which the roll would have to carry. The roll writes reads one step back alone. It names no target: the subroutine whose body holds it. |
| `Init`                       | Explicit `<dtype> name = identity;` seed at this scope (`name` + scalar `identity` + `dtype`). Used for a carried state's seed (one per component), emitted above the streaming `Loop`. Scope-bound (never hoisted); shadows a deeper same-named `Accum` init. |
| `Let`                        | Pure binding of one `Expression` to a name: a scalar literal (the twisted carrier's injected `1`), a precomputed integer index, a `FlatIndex` offset. Scoped like an `Assign`; legal inside a stored `Lambda`. |
| `Write`                      | Write an SSA value to output at `index`.                                                                          |
| `Select` + `SelectBranch`    | Coord-predicated binding (replaces the old Mux).                                                                  |
| `Loop`                       | Iteration block: `axis` + nested `body`, the `range` the axis walks when that is not `0..extent`, and the `step` it takes when that is not one (a kernel's lane-strided or chunked loop). `seed` says that it starts every sum its body holds, beside itself; one with `seed=false` goes on with a sum that started further out. |
| `Cond`                       | If/else block over an `Expression` predicate.                                                                           |
| `Statement`                       | Base class — every body statement subclasses it. Leaves and control-flow nodes live in `ir/stmt/`.               |

Body walkers: `iter_body(body)` (pre-order; powers `for s in loop_op`),
`map_body(body, fn)` (transformer), `Statement.rewrite(rename_ssa, sigma)`
(per-stmt copy with SSA rename + Expression substitution),
`str(stmt)` (the statement's text, the lines kernel dumps show; block stmts
recurse via `pretty_body`).

Host scalar rendering goes through `op_to_expression` in `ir/loop/render.py`. It spells primitive operations only:
a composite function (`sigmoid`, `relu`, `square`, `reciprocal`) is its definition in the operations' table
(`Expression.definition`), which kernel lowering writes into a kernel body (`125_spell_composites`) and the code
generators read for the statements that keep one operation (`FragmentApply`, a carried program). An approximate
instruction is an operation a kernel body names (`exp_fast`, `divide_fast`, `reciprocal_fast`, `sqrt_fast`,
`log_fast`, …, picked by `130_approximate_math`): the PTX compiler writes the hardware's approximate instruction,
with `.ftz` when the kernel flushes to zero, and the host reference computes it exactly. `bitwise_not` is the
integer complement of an integer and the logical not of a truth value; a mask held as a float keeps the zero-test
(`mask == 0`).

No code generator decides a type. A body reaches it typed in full by `ir/types.py`, the one place the conversion rules
live, over the crate's promotion rule (`promoted_dtype`). `stamp_types` gives each `Load` and `Write` its dtype by
promotion, each `Accum` the type its fold holds (`folded_dtype`: a max or a min its values' own, any other fold the
widest of their kind, i64 for an integer and f32 for a float, as torch sums), and each `Assign` by the crate's rule
for an assignment (`assigned_dtype`): the promotion, but f32 for an f16 square or power, which the normal form reads as
well. A call has the type of the value its subroutine returns (`Subroutine.dtype`), a recurrence the promotion of its
seed and its step. A buffer of a value holds the type its source gives it (`Subroutine.held_dtype`): the same reading,
with an f16 square and a sum of f16 values at f16, as a tensor of them is, and a load that says no type at its
buffer's. The cut types its workspaces by it.
`explicit_conversions` then makes every operation take its operands at the dtype it computes at: natively at f16 where
the target has the operation there (`target.native_f16_ops`) and every operand is f16, as integers where the operation
has an integer meaning and every operand is a whole number (the crate's `dtype::promote`: a maximum, an abs, a bitwise
not, a truth value in a sum, a quotient or a remainder rounded either way; a true division and a float literal make it a
float one; an integer rounded is the integer itself, and the normal form folds the rounding away), else in f32 with the
result converted once. Integer algebra declared a wider integer computes at that width; declared a narrower one, or a
bitwise not, it computes at its operands' type and converts, as torch does. A value read at another dtype gets a
definition of its own, `name = (dtype)source`, a `CastExpression` whose target is the dtype's name; a `Write`, an
`Accum` and the branches of a `Select` read names already at their dtype, so `Write.value_dtype` is also the buffer's
element type. A comparison defines a truth value (`bool`): declared another dtype, a mask kept as a number, it is
converted once. A literal operand is spelled at its operation's dtype. A name the body only reads (an axis, a symbolic
size, a thread coordinate) is an integer. The nodes of one affine region compute at one dtype and stay one definition;
a sum of whole numbers inside a sum of another type is a definition of its own from the start of normalization.
The normal form joins a definition into its reader's region only where both compute at one type and no two
whole-number terms of another type than the sum would meet in it: two such terms, or one negated ahead of every added
one, compute at their own type, and a byte wraps. `check_types` (the crate's `types` module, exported by the statement package) is the same property as
a check that names the first statement leaving a type or a conversion out. A `FragmentLoad` says the element type of its
source and of its fragment, and a `RegFragment` its own. A `RegStore` epilogue is a body of its own, typed by
`epilogue_conversions` over the f32 elements of its accumulators (a float load widened to f32 by a conversion, a select
at f32) and checked like any. Two kinds of statement are exempt until they are typed too, and the check lists them: the
cross-thread combine programs (`TreeHalve`, `WarpShuffle`, `WarpBroadcast`), and a `FragmentApply` operand's conversion
to f32, which the PTX compiler types where it compiles it, because its operands are register elements only the compiler
names; a combine takes the type its states are held at. An index `Let` with no dtype is an integer whose width the
compiler takes from its expression. `check_input` (the crate's `input` module) is what `lowering/cuda` asks of every
kernel before it compiles one: `check_types`, one flat index on every `Load`, `Write` and `CpAsyncCopy` that its
dimensions do not define, no loop left asking for unrolling, and a layout and a role the lane-to-element table has on
every fragment statement.

A choice gives back one of its values unchanged, so it has their type: a `Select`, a `?:` and a `where` take the
common dtype of their values, and type propagation gives their consumers that same dtype. A test gives a choice no
type, and is read as a truth value at whatever dtype holds it, never converted; a `where`'s test that is no name is a
truth value of its own. A `where` of two f16 values is f16 under any test, and computes there natively. Selecting
between two FP16 values must preserve the rounding of a subsequent FP16 product; promoting the selection to FP32
would silently change the computation.

A typed `Let` also declares its value's dtype. Operand-edge and cone-statistic readers preserve that declaration,
including when a static scalar load becomes a literal binding. An untyped binding remains unknown; the readers do
not infer a storage dtype from the Python literal. Cuts and schedules consume these facts without changing policy.
Fragment epilogues retain these bindings through the PTX compiler, including their coordinate substitution and
storage dtype. An atomic split's projection may use a binding independent of the carried state;
binding a state-dependent expression does not by itself prove that the projection distributes over addition.

Dependence cones: `Body.backward_cone(roots)` builds a `Cone` —
the subset of the body's immediate stmts closed under SSA dependence (a wrapper joins as a unit; internally-bound
axes excluded), plus `external_reads`, the names read from outside (axis vars and enclosing/sibling scopes alike).
Construction never fails: unresolved names are data, and chaining scope levels means seeding the next level's
`backward_cone` with the previous one's `external_reads`. This is
the shared substrate behind the rules that slice cones (the demoted-operand producer cut in
`tile/cut/030_cut`) — eligibility judgments stay in the rules, per
`pipeline/passes/ARCHITECTURE.md`.

The splicer folds the def-use graph counting the accumulators on each value's path. External
buffer depths let composition carry the result across producer/consumer boundaries without expanding either body.
Counting accumulators gives a sufficient independence proof for early reduction sharing: equal-depth reductions
cannot read each other's finalized result. The splicer supplies graph edges and keeps coordinate substitution local.

`Body.coalesce` assembles repeated shared SSA definitions once and joins adjacent independent reduction loops with
identical headers. Fold lowering and computed-operand assembly use this same operation. Its input is shared value
cones, not arbitrary repeated accumulator updates. Effects retain their order and multiplicity and stop reuse across
them; a read of a finalized reduction keeps the corresponding loops separate. Two lowerings of one shared fold need
not be equal statements — one cone edge lowers the fold alone, another fuses it with a sibling fold into one pass — so
the first declaration also wins per accumulator: a later seeded reduce loop drops the folds of accumulators the scope
already declared and keeps only what its other accumulators read.
Fold lowering also remembers each term placed at each scope before visiting its operands, so a shared term and its
boundary stores are emitted once instead of relying on statement cleanup to remove duplicate effects.

`backward_cone` resolves reads by NAME over a body it assumes is SSA, so it is only sound where one name has one
def. `Lambda.cone` is the caller that cannot assume it: a stored combine takes its states in as params and writes
them back on the way out to spell its results (`Recipe.program`), so a read of the INCOMING state would resolve
forward to the write-back. A param names itself, and `cone` keeps it that way by hiding the re-bindings from the
walk. Any other caller that cones a non-SSA body owes itself the same reading.

`rewrite` has two distinct rename channels that must stay disjoint:
`rename_ssa` carries **SSA-name** renames, `sigma` carries **axis**
substitutions. `Load`/`Write` index expressions apply *both*
(`sigma.apply(e).rename(rename)`) so an indirect
(gather) index Var gets renamed exactly once. Putting the same name in
both maps renames it twice — and if the two passes form a chain (e.g.
`x → in5` and a pre-existing `in5 → in26`) the double application
collapses it transitively, silently wiring a gather to the wrong row.

`rewrite` is also **not scope-aware**: it descends into every nested body and maps a stmt's own bindings as well as
its reads, while `Assign` / `Load` / `Select` names bound inside a `Loop` / `Cond` body are scoped to that body. The
two are safe together only for a whole-subtree renumbering (`rename_ssa_sequential`). When the rename instead comes
from *dropping* a binding — load dedup, CSE — an inner scope that merely re-uses the dropped name's spelling is a
different variable, and renaming it both redeclares the survivor inside the scope and rewires the inner arithmetic to
the outer value. The crate's `rename_free(stmt, alias)` is the hygienic form: it prunes the alias of whatever each child
scope re-binds before descending. It rewrites the wrapper with empty child bodies, then visits each child once;
rewriting the full subtree first would repeat and discard work at every enclosing level.
If an alias's destination is shadowed, the local binding is renamed before substitution to prevent capture.
`Body.local_defs` distinguishes bindings at this scope from definitions in deeper scopes; a deeper shadow must not
hide an available enclosing value. Copy elimination and CSE both use the hygienic rewrite.
`normalize.place_values` threads its own per-scope availability. σ has the same hazard with axis names, which collide
across a tree by design (a cone statistic's axis may spell the same as the enclosing contraction's):
`fold.subst_free(stmt, sigma)` is σ's hygienic form — it stops at
a `Loop` / reducing `Fold` binder that re-binds a substituted name, and is what the smem compute fill substitutes
cell coordinates through.

### Body normalization — `emmy-ir`'s `normalize/`

Normalization is a canonical form, not a pipeline pass. It runs the same on every body, at construction and inside
every identity digest, and answers to no knob, pin or evidence; nothing under `ir/` imports the pipeline that holds
them. Every function in the module runs inside `normalize_body`. A body → body transform that something decides — a
knob the search sets, a pin, a pass stage — is a pipeline pass and lives in the pass file owning that decision, even
when another pass could reuse it from here. A pass may call a normalization step; normalization never calls a pass.
`tests/architecture/test_layering.py` holds the module to the entry points and steps it lists (`_STEPS`), to no
transform that no normalization step calls, and `ir/` to no pipeline import.

`BodyOp.__post_init__`, the base `LoopOp` and `KernelOp` share, gives the body its form. A `LoopOp` takes
`normalize_body`, so every constructed `LoopOp` (including intermediate fusion results) is canonicalized before
validation. A `KernelOp` takes `optimize_body`, the optimizing steps of the normal form without its canonical order
and names: no identity reads a kernel body, and its listing keeps the order and the names its passes wrote.

**The normal form is two layers.** The first is the written-out form: a chain of subroutines that are one step taken
again and again rolled into one recurrence (the roll, below), every call but a recurrence's expanded (`expand_calls`),
then the normal form of the operations: every exact simplification, every value once at the shallowest scope that can
hold it, sibling reduce loops over one range merged, the nests of the stores over the loops they share, the canonical
order and names. Every value says its type at the head of the operations, every step keeps or says the type of what it
writes, and the types the operands give are dropped as the last step of all, so no step reads a type another dropped. A
whole number a choice picks at another type is converted ahead of the choice, so the branch is at the choice's type. A
sum or a scale of f16 values said to be wider computes at f32: its f16 operands are converted ahead of it, and an f16
operation inside it is a value of its own, so no spelling of the sum computes a part of it at f16.

The second layer is the rule for what is a subroutine, which reads the first and makes each value that is repeated work
a subroutine. It goes in rounds. A round first writes each nest of the kernel's own loops as one loop
(`nests_as_one_loop`, below), so the rule reads the kernel as it will stand. Then it takes the first of these steps
that has something to do, writes the body out again and starts over:
- a chain among the statements, whose states no subroutine names, is rolled, ahead of the rule: the rule makes each
  state a subroutine, and the roll of those starts where two steps stand alike, past a first step from the neutral
  value;
- the repeated work is named, and a chain among the values the rule named is rolled;
- copies among those values are folded (below).

When none has, the body with its subroutines is the normal form. `normalize_body` is both layers; `written_out` is the
first alone. The form is read off the computation: the subroutines a body was given are written out before the rule
reads it, so they decide nothing, and one kernel has one form whatever it was joined from. The rule names values and
never respells one, so a kernel written out and formed again is the kernel it was.

So one computation has one form however its source spells it. `tests/compiler/passes/test_one_form_per_computation.py`
asks it of the ways to write a causal convolution with a carried history and a causal attention, and
`tests/compiler/forms/test_answers.py` runs small random kernels as given and in their normal form and asks for one
answer: the same values, an infinity the same infinity, no read further than the given kernel's loops reach, and a form
that is its own normal form. The rule is not met everywhere: a guard the range step leaves alone (`guards_as_ranges`,
below) and the range it says are two forms of one kernel. One thing is left as it is written. An operation over other
buffers stays written once for each, since one name for both would be a call of code no loop repeats.

**The roll: a chain of values that are one step is one recurrence.** A Python loop leaves the tracer unrolled: the
value step `j` computes reads the value step `j - 1` computed. Joined, each is a subroutine that calls the one before,
and written out the chain doubles at every link a step reads at more than one cell. So the roll is the first step of
the written-out form, and reads the body as it is given. A body may also be given with its repeated work named nowhere,
so the second layer rolls the chains among the values the rule names, then those among the statements. The written-out
form alone does not: the lift takes it of kernels whose states it has put in buffers, and they gain no recurrence by it.
- **The states** of a chain are subroutines over cells alike, each reaching the one before. They are of one kind: each
  is one computation as it stands, its integers left out and its calls of values over cells like its own read as loads
  of one buffer. So the products and the sums of `x = a * x + b` are two chains, and the one of more steps is rolled.
  Where two values of one step are of one kind the chain takes both, and its steps come round again every few: each
  place in the round is then a chain of its own. A value the body stores is a state like the others
  (`stored_subroutine`), so a chain ends in the store that holds its last state.
- **A step** is what lies between two states: the kernel that stores the later one, its reads of the earlier one loads
  of one buffer. What the earlier state reaches too stands outside the step.
- **The proof** (`numbering::prove`): steps are one walk where they are one computation once their integers are left out
  and every integer moves by one amount from each step to the next. The length of a loop is such an integer, so a walk
  whose loop grows by a trip a step is one recurrence, its loop over a range of the step. Steps that read other buffers
  are other computations, the layers of a model each with its weights, and are no chain. The steps are compared with
  their calls left as calls, since the numbering sees through a call. Only those of the run that is taken are written
  in, and the walk is proved again of them as written. A chain that is not one step advanced is left alone: a
  recurrence rolled wrongly is a wrong answer.
- **An edge step** holds another text, since the normal form simplified it at its own integers: a loop of one trip is
  its body, a test one value passes is an equality. So a state beside the proved steps is a step too where the proved
  step, put at its place and in normal form, is that state in normal form.
- **The start.** The state a run starts from is a step too where the proved step at the place before is that state,
  with what the walk starts from where the step reads the state before: a value over cells alike that it reaches, a
  buffer it loads, or the neutral value of the operation that takes the state. So a running sum whose first state is
  its first row is the running sum from zero, and two states from a fill are two steps. Otherwise that state is the seed. It may be the state another recurrence
  holds at one step.
- **What is no walk.** A step that computes nothing, only choosing among values or copying one. One function applied
  again and again to a cell (`x * x * x`), where no integer moves and a step reads the state before at its own cell
  alone. And, among the statements, partial products or sums of one associative operation that nothing else reads: they
  are the terms of one operation.
- **The order.** The run inside the step of another is taken first, and of two that stand alike the one of more steps.
  A recurrence inside a step has the outer step as a cell, after its own, and its seed is the value the outer step
  starts it from.
- **Among the statements** a state is a value no subroutine names. Each value is read with the other values of its type
  and loops as loads, and the ones that are then one computation are made subroutines in a row, which the roll takes as
  any chain (`chain_among_the_statements`).
- **The cells of a recurrence** are what its reads leave of the parameters it was written with. A cell of one value is
  no parameter. Two cells the step and the seed read only together, as `4 * a + b` with `b` over four values, are one.
  The cells stand in the order of what each is to the step, then to the seed, so the order of the model's dimensions
  decides nothing. A body that holds a value of a step keeps the cells it was given. No reader takes a cell by its
  place: the storing kernel lays a state out as the kernel walks it, and the passes that keep a state find the batch,
  the row and the column by what the step does with each cell.

**The parts of a sum are one reduction** (`sums_in_parts`). The terms of one sum that are one computation at places in a
row are one reduction over all of them, whatever parts they were given in: two reductions added, a reduction and the
trips beside it, or every trip written out. It is to a sum what `nests_that_go_on` is to a buffer, and asks the same
comparison: a term is read with all it computes, as the kernel that stores it alone. It reads the kernel written out,
ahead of the rule for what is a subroutine, which would put a sum that a loop repeats in a subroutine.
- A reduction goes on where its next trips, or the one ahead of its first, are another term. Trips are a walk by the
  proof the roll of a recurrence takes, all the terms of one computation or none, in the order of their integers.
- Terms taken another number of times are parts of no one reduction, and a term something else reads stays. One value
  several times is no walk, and neither are sums of another number of terms each.
- A maximum and a minimum go on the same way. Values no reduction folded yet stay as written: a loop would start them
  from a number the kernel does not hold.

**Copies: a short loop the trace unrolled is one loop again** (`copies_folded`). Once the rule has named its repeated
work, the copies are loads of one buffer or calls of one subroutine whose arguments each move by one whole number from
a copy to the next. They are read of the kernel and of each subroutine it reaches that is no recurrence, its
parameters the coordinates it stands under: what a store writes is a subroutine, and the sum or the select that reads
a kernel's copies stands in it.
- Calls that one sum alone reads, a step apart from the first to the last, are one reduction over the steps: four taps
  of a convolution are a sum over the taps. Copies a product reads stay calls.
  Two taps can be one value only once it is named, as where one of them reads past the history.
- A select whose tests name every value of one coordinate once, each branch the load or the call a step on, is that load
  or call at the coordinate. One branch of calls may be spelled another way: it is the call at its place where
  the two are one kernel written out. The first trip of an unrolled loop reads what its state starts from, which is the
  call of that recurrence at the step before its first.

**A subroutine is a value that is repeated work.** A `Subroutine` is a read-only value with explicit coordinate
parameters and captured input buffers; a symbolic dim an index names is no coordinate, so the definition reads it free,
as it reads a buffer. Repeated work is:
- a recurrence, with its seed, which stay what they are;
- a value that stands at two places of one computation, or goes into two of the computations made of the kernel: its own
  nest is one, and each subroutine is one. How many statements read a value is not asked: what one computation holds, it
  computes once. A copy passes its readers on to what it copies. A conversion that loses nothing is a copy. One that
  rounds to a narrower type computes: a square rounded to `bf16` is the rounded square to every reader, a sum rounded to
  `f16` the rounded sum, and that is the seam's value;
- a value a loop repeats that placement cannot move out of that loop. The value does not read the loop and reads one
  further in, or it takes fewer values than the loops it reads have trips: a key head read at half the query head, or
  one number that is the sum of two coordinates. Where every reader of the value is repeated with it, the repeated work
  is the reader's. A value that loads a buffer the kernel stores is repeated by no loop.

A load, a constant and a copy compute nothing and are never a subroutine. A value that others compute on their way goes
into their subroutine, unless it is repeated work of its own: then it is made one first, and they call it.

**Each computation is read on its own, then what two of them share.** The kernel's own nest is one computation, and so
is each subroutine it reaches. In the step of a recurrence the cells are loops around every value, which repeat a value
that does not read them; the parameters of any other subroutine are places its calls name, and repeat nothing. Once
each has been read, a value two of them hold, each at a place of its own, is one subroutine both call
(`values_of_two_called`). For that a step is read as the others spell it, its reads of the state a step back calls of
the recurrence.

**A value of a step** is a subroutine that reads a recurrence a step back (`Recur`) and has no seed
(`Subroutine.open`). The recurrence's step calls it with no recurrence named, and a call from outside the step names
the recurrence (`Call.recur`, spelled `call v[...](...) recur S[...]`). Written out it reads the recurrence as its
caller does: in the step its reads are the step's own, and where its call names the recurrence they are calls of it. The
chunked gated delta rule holds one: the value each chunk computes beside its state, which the state's step and the output
both read. No cut takes a value of a step, so the cut reads the kernel with each computed where it is read
(`steps_written_out`), and so does the storing kernel of a recurrence (`stored_in_place`). That reading has what each
store writes in place too: the subroutine of a stored value is the rule's last layer, and a seam is read under the
loops of the kernel. Fusion's join takes each loop so (`stored_values_in_place`). A kernel may keep one
instead (`kept_kernel` in the cut's module; the passes `ARCHITECTURE.md` says which values a kernel keeps): the value is
stored once a step into a buffer the kernel owns, at the head of the loop that is the step of its recurrence and over
the cells no loop around that one binds, taking a cell its calls read at any other, and every call of it, the one in
the recurrence's step too, loads the buffer.
That kernel stores and loads one buffer within a step. The normal form puts the store ahead of the loads, and the
term's lowering keeps the loops that store in the order of the kernel's stores, which is the order of the kernel the
term was lifted from (`Fold.lower`).

**How a value is made a subroutine** (`normalize/outline.rs`). The subroutine is the value with everything it
reads, down to the loads and to the calls of other subroutines. A value is a subroutine only where it is a value of
its coordinates: not under a condition, not an accumulator another statement reads while it runs or a later loop goes
on folding, not a value that reads such an accumulator as far as its loop has run, and not one that reads a
recurrence a step back outside that recurrence's step.
- **One computation at several places.** Two values are one computation where they number alike once their integers are
  left out, the comparison the roll makes of two steps. Each expression a value reads of the coordinates outside it is
  an argument, whole, with one spelling as a sum. Every place it loads a buffer at is an argument too, and so is an
  integer that is not the same at every value. So a row read at `7` and the row at any coordinate are one subroutine
  called at two places, and rows 1 and 2 of a buffer are too.
- **A value the normal form simplified at one integer.** At token 2 a window's test is an equality and a sum with zero
  is its other term, so no reading of the two as they stand tells the window at any token. A value that reads every
  coordinate another reads but one is asked for at the integers that coordinate takes: the other put there is it where
  the normal form tells the two alike.
- **The parameters are the smallest box** (the `solver` module). What each value passes for each argument is a table,
  a row a value and a column an argument, each value's coordinates read in their digits, so an entry is a sum and holds
  no quotient. The parameters are chosen among the arguments and their digits, each digit also less the number a value
  adds to it. Every argument has to be one expression of them, the same at every value, which over the whole box stays
  among the cells the values read. Of the sets that do, the one whose box holds the fewest cells is taken, then the one
  of fewer parameters. So rows at `i + 8` and `i + 16` beside the row `i` are the row and a number, and a flat index of
  rows and columns is one parameter until something reads its row. A box may hold cells no call is at. A cut, and a
  kernel that keeps a value, stores a subroutine over its whole box and clamps a load that can leave its buffer there
  (the passes `ARCHITECTURE.md`).
- **Either way round.** Where a value stays what it is with the arguments of two loads of one buffer changed over, as
  the two operands of a product do, each place is read the way that leaves the fewest parameters.
- **Values over other buffers** are calls of one subroutine, each bound to its buffers, where they stand over one box.
  They are repeated work between them only where the value folds: a reduction over two weights is two readings of one,
  an operation on two other buffers is another operation. Where one of them is repeated work of its own, the others
  call its subroutine.
- **The order of the parameters is their roles'.** An argument's role is the number of the value with that argument
  singled out and every buffer left unnamed. The order the kernel states them in follows where its statements stand,
  which differs between two places. Roles are compared by what they hold, never by a hash. Arguments of one role stand
  by what each stands over, the smaller extent first. The parameters stand in the order the arguments read them.
- **The body is the normal form of one scope.** Every parameter is bound around the whole body, so the body is the
  normal form of the one scope that binds them all. It is read off the subroutine's storing kernel, where placement
  holds a value in the loop of the last parameter it reads; taken as it stands there, which values stood together
  would follow the parameters' order, and two reductions over one range would be one loop under one order and two
  under another.
- **The name is the number's** (`s_<12 hex>`, the first digits of the number of what the subroutine computes, seed
  included), and one content is one object. The number reads no size hint and no load's type, so neither does the name.

Making a subroutine is two layers, as the normal form is. `value_subroutine` is the first alone: the value over the
bare coordinates it reads, with no canonical parameters and no name. Fusion's join takes that layer, since the normal
form writes its subroutines out at once and naming each loop of a region costs the region's normal form again. So does
the forming of a recurrence from its storing kernel: the step is the value the kernel stores (`stored_subroutine`).

**A reader that needs every operation reads the kernel written out** (`written_out`). It is no switch on the normal
form: the reader takes the form one layer earlier. The expansion puts the subroutine's body in place of the call, at the
call's arguments, under names of its own. Each statement of the body stands at the outermost loop around the call that
binds every coordinate it reads, and no further out than a condition; a read of memory stays in a loop not proved to
take a trip, where it would read a cell no trip reads. A subroutine is expanded once per demand: a second
call at the same arguments reads the value of the first, since a layer reads one producer along many paths. The
arguments are simplified first, so an index through a few reshapes does not double at each level. The rest of the
sharing is the normal form's: placement keeps one of every equal value, the merge of sibling nests gives the stores one
set of loops, and the merge of sibling reduce loops makes independent reductions that walk one range one loop. A loop
that stores while it folds is the nest of its store, and no part of that merge: a reduction beside the store that the
store does not read leaves it. Two projections against one operand are then one reduction with two accumulators, which
is the loop the Tile lift forms one fold from. So the lift reads a kernel written out, and so do the host runner and the
structural features. A `LoopOp` read so is a `WrittenOut`: the same kernel, whose body is formed written out, so a
reader that rewrites it gets a kernel written out back. Its one loop is read in its digits once, where the kernel
is taken written out, and not again when a reader replaces the body: the lift joins two of those loops into one free
axis, and the join stands. No graph node and no stored file holds one. A statement keeps
the place it has among the others: a call that stands after a store reads the buffer as the store left it. A call of a
recurrence stays (its steps are a loop), and the calls its body and its seed hold are expanded.

**Identity.** A Tile kernel is lifted from the written-out body, so its term holds no call but a recurrence's, and its
identity, the key of measured evidence, is the lowering of that term: the rule moves no Tile kernel's identity. A
Loop kernel's identity reads its body written out as well (`LoopOp._body_identity`): what stays a subroutine is no
part of what a kernel computes, so a Loop kernel and the tile lifted from it key off one content, and the wire of a
kernel formed from no loop op, which is a loop op over its derived body, has the identity of the tile it was written
from. Where a body that keeps calls is numbered, for the order and the names of its own normal form, a call of a
canonical subroutine is spelled by the subroutine's name, the first digits of its number. A recurrence is spelled out,
which is what a written-out kernel's identity reads.

A chain of subroutines each read at cells no other path reaches is as many subroutines as it has links, and written
out it doubles a link. Such a chain is a recurrence the roll did not find. The expansion counts what it writes of each
nest and stops at 256 statements for each statement of the kernel and its subroutines, with an error that says so: no
budget writes the chain out, and the answer is the roll, never a smaller region.

- `topological_sort` — stable Kahn reorder so SSA defs precede their uses
  within each body (fixes splicer-produced use-before-def).
- `drop_size_one_free_axes` — a free loop that takes one trip is what it does there. One over `i..i + 1` takes one too.
  A loop that starts its reductions starts the ones a loop inside it goes on with, so with the loop of one trip gone
  the first loop inside that folds such a reduction starts it. Where one loop would start one reduction and go on with
  another, the loop of one trip stays.
- `one_value_over_a_loop` — a sum of one value over the trips of a loop is that many times the value, as the sum
  written out is: a loop of 3 trips that adds `x` is `3.0 * x`. It holds at `f32`, where the loop states a number of
  trips and nothing reads the total while it runs. Beside other reductions only that sum leaves the loop. A loop that
  ends at a coordinate, and a maximum, stay.
- `loops_walked_forwards` — a loop whose trips wait on no other is walked forwards. Its trips are a set where no trip
  reads what another stored and what it folds over its axis is folded by an operation that takes its operands in any
  order, read by nothing while it runs. Where every store that reads the coordinate reads it taken away
  (`O[n - 1 - i]`), the loop is read from the other end: the first trip and the last change places, over a range too.
  A loop that stores nothing at its coordinate goes by its loads, where every one reads it taken away. A loop some
  loads read one way and some the other has no direction of its own, so its buffers say: the buffer of the least role
  in the kernel whose loads all read the coordinate one way reads it forwards. The role is read of the kernel with
  every load of the loop reading forwards, which is the same kernel from either end; read of the kernel as it stands
  a role follows the direction, and each end keeps itself. Buffers the kernel cannot tell apart stand by their names:
  they change places with the direction, and the two are one kernel under other names. By the names alone it gave one
  kernel two identities. A loop of several reductions that stays so is asked again as a loop for each: the direction
  one is read in says nothing of another's.
- `loops_from_their_first_trip` — such a loop starts at its first trip. Where everything that reads the coordinate
  reads it in one other order of its values, the loop reads the coordinate itself. Such an order is the coordinate
  taken a number of times that shares no factor with the extent, and a number added, round the extent:
  `X[(k + 1) % n]` starts at another trip, and `X[(n - k) % n]` does so backwards.
- `drop_size_one_reduce_axes` — a reduction over one trip is its single monoid update, whatever else its loop holds that
  computes values: a reduction inside it stays the reduction it is, over its own axes. This includes
  decode-softmax values that fusion hoists into the enclosing scope; copy-alias elimination then removes the identity
  update before total reduction lifting.
- `free_loops_in_storage_order` — the free loops of one nest stand in row-major output storage order: the loop of the
  coordinate the stores carry last is the innermost, of two that one coordinate reads, `4 * a + b`, the one it takes
  by the lesser number, and a loop no store carries stands outside those. Loops the stores do not tell apart stand by
  what each is to the nest: the number of the nest with that loop singled out, first with no buffer named, then the
  loop's extent, then with the buffers named. So the order the nest was given in decides nothing. What stands between
  two free loops and computes values alone is no part of the order. A loop along which a nest reads its own store back
  is the steps of a state the nest carries: they run in order, outside the other loops. A nest with two such loops, or
  that reads the state at the step it stores, keeps its order. A cross-CTA partition coordinate occupies the
  workspace's leading index, so the same rule keeps it outside the axes it partitions without a naming convention.
- `nests_that_go_on` — the stores of one buffer that are one computation at places in a row are one loop over all of
  them, whatever parts they were given in: two loops, a loop and a trip beside it, one loop with a store for each part,
  or every trip written out. A part is one store with all it computes, wherever in the scopes around it a value stands,
  and two parts are compared by the normal form each has alone. A loop goes on where its next trips, or the one ahead
  of its first, are the other part. Trips are a walk by the proof the roll of a recurrence takes, where they store
  cells side by side. Two trips of one computation are a walk whichever way each index moves, unless a number a
  coordinate is multiplied or divided by moves too. Parts that leave a hole stay apart. A nest that reads its own store back is the steps of a state:
  it goes on whole, behind the steps it reads. The step stands ahead of the sharing of loops, and runs again once the
  values have taken their form. Parts that are alike only once what they compute is a subroutine are joined last, and
  the kernel is then read again.
- `nests_over_shared_loops` — sibling nests that store share the loops that are one loop of both. The shared loops
  stand outermost, and each nest keeps its other loops inside.
  - **Which loops are one** is read off the buffers the nests touch: two loops where both nests touch one buffer at one
    position by the same expression of them, first where one stores what the other loads. The states of a recurrence are
    such a buffer, so a loop over the rows of a state is no loop over its columns. The loops left pair by extent, in
    storage order. Where one nest reads by one loop the cells the other reads by two of its own (`X[h]` beside
    `X[3 * a + b]`), the loop is cut into those two.
  - **What is legal.** Each loads what the other stores only once it is stored. The shared loops say when that is, from
    the outermost: the cell of an earlier trip is stored, the cell of a later one is not, and the cell of the same trip
    is where the statement that stores it stands ahead. Each nest may wait on the other inside a trip, so the
    statements of the shared scope are ordered one by one: each behind those of its own nest it stood behind, and
    behind the one of the other nest that stores what it loads. Where two would each stand behind the other, the loops
    inside are shared first: a state's steps and a value of a step, under the heads both have, then stand in one loop of
    the steps. Where that orders them no better, the nests stay two. The two may store one buffer, each cells of its own: the seed of a state and its steps.
  - **The steps of a state** run in order. A loop along which a nest reads its own store only at the cell it stores
    stands at any depth, so the heads of a state stand outside its steps. A nest that calls a subroutine on its own
    store says no such loop. The other loops of the nest keep their order among themselves. Two nests that cannot
    share every loop they pair share the ones that stand at any depth in both.
  - **The order.** Of two nests the one that computes the lesser thing by the numbering's order leads, and the shared
    loops stand in its order. So where a nest stands in the body decides nothing.
- **A kernel stores each cell once, and a load of a buffer the kernel stores reads what the kernel stores there.** So a
  body is a set of definitions, and the order of its text says nothing: a statement stands behind the ones of its scope
  that store what it loads (`stores_ahead_of_loads`), ahead of every step that reads the order. Two stores of one
  buffer write other cells, so in the canonical order neither waits on the other, and to the numbering the stores of a
  buffer are a set: a store's number reads no store ahead of it, and a load reads all of them. Where two stores may
  store one cell, at some trips of the loops of each, the one given last stands behind the other and stores that cell
  last: one test of whole-number sums over the two sets of trips, each loop inside the range it states.

- `simplify_body` and `inline_literals` — an operation whose operands are all literals folds to the value it computes
  at the type it computes at (a sum of integers wraps at 64 bits, a true division reads its operands at f32), the
  operations over what it folds to in the same pass, and an `Assign` whose value is a literal becomes a `Let` of it
  at the statement's own dtype, so a rounding the program performed still happens where it did and nothing computes past
  it, and a constant of a whole type is the value the type holds (300 in a byte is 44); an untyped integer constant
  stays untyped (the integer `0` of `x - x`), a float one is f32. `inline_literals`
  spells a `Let` of a float literal at the default precision, or of an integer literal with no declared width, into the
  expressions that read it, and the `Let` goes once nothing reads it; a `Let` at another precision stays a binding. With
  `x - x → 0` from the affine fold, the one-key softmax weight `exp(s - s) / exp(s - s)` is the literal `1.0` and the
  product by it is `1.0 * v`. A reduction that folds nothing but the neutral value of its operation is that value, where
  the loop that folds it starts it, and zero over a value is zero: both are read as literals in the same pass, so a
  chain of them settles at any length.
- A select is one list of branches, read in order: the first whose test holds is the value. `selects_read_through` puts
  the branches of a choice another branch binds in that branch's place, each under both tests, and spells out in a test
  the integers of coordinates it names. The simplification writes the list back (`decided`). It reads a test where the
  tests ahead of it failed: a branch whose test never holds there is gone, one whose test always holds ends the list,
  and neighbours that bind one value are one branch. A select left with one value is that value
  (`fold_trivial_selects`).
- `fold_literal_wheres` — a `where` whose test is a literal, in place or by a `Let`, is the operand it takes, as a
  ternary of a literal test is its branch: `where(false, -inf, x)` is `x`. A mask leaves one where a test above it
  decides every cell, the lower triangle of a decay masked through its exponential.
- `fold_neutral_operands` — an operation on its neutral value is its other operand, and the larger of a value and
  itself is the value: `0.0 + x`, `1.0 * x`, `max(-inf, x)`, `max(x, x)`. The type stays what it is. A fused kernel's
  loads say their buffer's type (`loop/fusion/020_type_loads`), so the sum of a loaded `i64` position and an `i64` zero
  is the position. A value whose type nothing says keeps its operation, and so does one the constant gives its width.
- `drop_computed_types` — an assignment states a type where its value is converted to it, and nowhere else: a type the
  operands give the value already says nothing, and a kernel that states it was another kernel than one that does not.
  A literal's binding always states its own. A kernel body keeps every type stated, since its readers look there.
- **The values a kernel computes are finite** (`Infinities`). A sum of one and an infinity the kernel spells is that
  infinity. The infinity is the literal: one a buffer holds is a load like any other. A value that goes on from an
  infinity is not taken to be finite, and two infinities of opposite signs are no number. An infinity times a sum stays
  one product: multiplied out, its terms could be infinities of opposite signs. The cost is that a score that overflows
  may give another wrong answer than the source does, and that a NaN may be hidden.
- `signs_outwards` — the sign of a factor is the sign of its product, and the sign of what a sum folds the sign of the
  sum, out to the sum of terms that takes it in. Rounding is symmetric, so both are exact but for the sign of a zero.
  A number that what a sum folds is taken by stands behind the sum the same way, where both are `f32`: the sum of
  `2.0 * x` is twice the sum of `x`, up to the rounding of the product. And the terms of a reduction are of one kind:
  a sum that folds a sum of terms, `q + q * k`, is a sum for each term, added behind the loop. A term that is the
  total of another reduction stays in its sum, since the loops of a total are one nest.
- `chains_in_one_order` — a product, a maximum or a minimum of several values is written one way. `(a * b) * c` and
  `a * (b * c)` are one computation up to the rounding of a product, as two associations of a sum are. The form reads
  such a chain as its operands, whoever named a part of it and whoever else reads that part, and writes them from the
  left in one order: the operands a loop further out holds first, then by what each computes, with no buffer named and
  then with the buffers named. A buffer is told by its role in the kernel, read of the kernel with every chain one
  operation over its operands: read of the nest a chain was given in, the order followed that nest, and one product
  had two forms in turn. The numbers of a product are one number ahead of it (`0.5 * x * (2.0 * w)` is
  `x * w`), and a maximum holds a value once. A part stays a value where the chain cannot read through it: it computes
  at another type, or it reads a reduction as far as its loop has run. A product is read so at `f32` alone, since a
  narrower one computes its squares at another type. The price: where an intermediate product leaves the type's
  range, two nestings differ by more than rounding.
- `whole_numbers_with_a_point` — a whole number beside a float value is written as a float: `2 * x` of a float `x` is
  `2.0 * x`. A literal gives an operation no type where another operand has one, so the two are one computation.
  Beside whole operands alone they differ (`0.5 * code` is a float), and a number stays as it was written.
- `drop_unread_values` — a pure statement whose values nothing reads is dropped, and a loop or branch left with
  no statement goes with it: the work reached no output. The one-key softmax weight leaves its whole score behind
  this way, the dot product that fed it and the loop that summed it included: a dropped value leaves its operands
  unread in turn, and one call drops the whole chain. A body that stores nothing is a fragment whose values are all
  its reader's, so nothing is dropped from it.
- `one_operation_per_definition` — every definition is one operation over names and literals: a nested node of an
  `Assign`'s value that is no name, literal or node of the value's own affine region (a comparison, a select, a cast,
  any operation) is a definition of its own ahead of its reader, and an `Accum` sums a name or a literal. An affine
  region is one node, as a sum is one operation: `canonicalize_expressions` spells every expression in affine form —
  like terms summed, zero terms dropped, the constant last, in the coefficient domain of its field's class (an index
  folds integer literals alone and keeps a quotient a term, a value folds any literal and a division by a float literal
  whose reciprocal is exact, a power of two, into the product by it) — and this step writes an affine definition into
  the affine reader that reads it, so `x + x`, `2 * x` and `t = 3 * x; s = t + x; o = s - x` are one body, `x / 2.0` and
  `0.5 * x` another, and `x - x` is `0`. The affine form reassociates a sum, which every reduce schedule does already.
  It decides no rounding a knob owns: `x / 3.0` stays a division, since whether it becomes a product by a rounded
  reciprocal is the division knob's choice. The readers of the normal form (the tile lift, the kernel passes, the code
  generators) read one operation per statement; the host renderer spells a nested value as temps of its own. In a Loop
  IR body a sum is written into every sum that reads it, however many read it: how many statements read a value depends
  on how the source was spelled, so no such count reaches the form, and a chain of named temps and one tree are one
  body. The definition stays for the readers that are no sum, and goes where none is left. Two facts of the computation
  keep a sum a value for a reader: the two compute at different types, or a statement the reader depends on updates a
  total the sum read. A reader written behind such an update is joined where it reads none of it: the statement that
  holds it moves up to the definition with what it depends on, so where the text wrote it decides nothing, and a reader
  of the updated total keeps the definition. The reader may stand in a scope under the definition's: a sum is one region
  wherever its terms stand. Which scope holds a term follows from the loops around the value, so a sum joined in one
  scope alone was spelled one way where a loop held two of its terms outside and another way where all stood together,
  and the rule for what is a subroutine, which reads values as they are spelled, made the one computation two
  subroutines. The price is one addition a cell where a part of a sum stood outside a loop and one sum alone reads it.
  What two sums share is a value again. Once the rounds of the form have settled, `common_parts` makes a value of each
  part two sums hold: the terms, the constant among them, at the same multiples, where they compute something (an
  addition, or a product by a literal). A part every term of which is added is also the part of a sum that takes every
  one of them away, and that sum takes the value away, so no value is a negated sum. The largest parts go first. A sum
  that holds two parts of one size that share a term reads neither: which of the two it would read is no fact of the
  computation. A part that is the whole of a sum is read as that sum; any other is a new value, where two sums at least
  read it. A sum reads a part only where writing the part through again gives the sum back, so the types decide as they
  do there and the form is final. The step always runs, with no size, cost or count test, and it stands after the rounds
  since it is the inverse of the writing through. It leaves three things unshared, and each costs an addition or a
  product where it occurs: a part held at another multiple (`2 * (a + b)` beside `a + b`), a difference beside its
  opposite (`x - m` beside `m - x`), and the parts of a sum that overlap. A kernel's scopes are its schedule and it
  states its types, so in a Kernel IR body (`optimize_body`) a sum joins its reader in its own scope alone, and only
  where exactly one statement reads it; no part becomes a value there, since a new value would state no type.
- `implied_guards_dropped` — an entry of a load's index, or of a `recur`'s arguments, is read without a test that every
  reader of the value stands under a select branch for, where the plain entry is proved inside what is read.
- `guards_as_ranges` — a reduction that folds its neutral value wherever a bound on its axis fails runs over the trips
  the bound leaves: a sum of a row masked to its first columns is a sum over a range of the columns. It is one reduction
  alone in its loop, read after its last trip, whose choice has two branches, the neutral value last, under a test that
  is bounds on the loop's own axis and nothing else. Any other guard stays the choice it is. What nothing is follows
  from the operation: zero for a sum, minus infinity for a maximum. A range may be empty, and the reduction is then its
  neutral value.
- `nests_as_one_loop` — a nest of free loops is one loop, and a read of one of its loops alone is a quotient or a
  remainder of it: a loop of 2 around a loop of 4 is a loop of 8, read at `h / 4` and at `h % 4`. The digits of the
  one loop stand in storage order: the last coordinate of the stored buffer runs fastest, and a reduction, which
  stores nothing, takes the order of its loads. So the loops are read in their digits first, a loop that is one
  already too: one that walks the digits of its store in another order, `O[h % 2, h / 2]`, is written as the one that
  walks its cells in a row, and `X[2 * (h % 12) + h / 12]` in a sum is `X[h]`. Digits nothing reads apart are one
  digit. Where two stores carry two digits each in its own order, storage has none for them: the two are joined first
  where an index reads them together as one coordinate, `3 * a + b` with `b` over three values, in the order the read
  says, and else stand by what each is to the nest, as free loops do. Whether names are read together as one number is
  asked of the solver: the sum is one argument at one place, and they are one number where it gives them one
  parameter. A nest that reads its own store back keeps its loops, and so does a loop over a window: the window says
  the loop walks a part of another axis, which a split's piece is known by, and one loop of the nest could not say it.
  The loops one reduction folds over, nested to any
  depth, are joined in the same way, and a value computed between two of them goes in with the inner one. An inner
  loop with a total of its own is one of them where the outer loop folds that total by the same operation at the same
  type and nothing else reads it: a sum of sums is one sum. Where a statement of the nest reads the running total, or
  stores, the trips keep their order. It runs ahead of the rule in each round of the second layer: the rule reads a
  quotient of a coordinate as its digit wherever it stands, so it finds the same subroutines in the nests and in the
  one loop, and reads the kernel once. It runs on what the rule leaves too, where that holds a nest: a store under a
  loop a reduction folds over is no free nest until the rule names the reduction, and is one loop then, as it is
  where the kernel was given with the store in a loop apart. A loop the rule leaves as one loop is not read again
  there. So an identity is read off the normal form written out, where the loops stand in their digits.
- `loops_in_their_digits` — that one loop read as the nest its reads name: a loop read through a quotient or a
  remainder by a number is the loops of its digits, the most significant outermost, and every read of it is a sum of
  them. It is a reading and no step of the normal form. A reader that places a kernel by its loops takes it: the
  kernel written out, as the Tile lift, the reference and the CPU backend take it, stands in those loops, the join
  reads a kernel of a region in them to say which cells its store covers, and the seams of a lifted kernel are read
  off the normal form in them.
- `state_step` and `seeded_loads` — what a step does with the state it carries: the cells it changes, each as a test and
  the value stored, and the loads of the state that still find its seed. They are readings and no step of the normal
  form, for a pass that asks what a step does. A branch keeps its cells where it loads the cell it stores, one step
  back, wherever it is taken. That is asked of the decision of whole-number tests, so the number of branches, a copy of
  a value and the spelling of an index say nothing. They read a state launched once a step, and one whose first slot
  holds the seed. A question the decision leaves open is raised as `NotTold`, never taken as a no.
- `depends` — how each value of a run of statements depends on a state: free of it, linear in it, affine, or zero. A
  value is taken apart as `a * state + b`, and those four are which of the two parts it has. One that is no such sum (a
  product of two reads, a maximum, a conversion to a whole number) is left out of the answer. It is one reading, in the
  crate's `depends` module, and `Fold.affine` is the same reading over a term.
- A condition takes the spelling of its integer polyhedron (GLOSSARY), as a sum takes its affine form:
  `canonicalize_expressions` collects the comparisons of loop coordinates a condition joins with `&&` a constraint at a
  time and spells them back. Two bounds on one sum are the tighter, two that meet are the equality they are (`i < s + 3
  && s + 2 <= i` is `s + 2 == i`), and two that leave no point are the literal `0`. Each constraint has one spelling,
  read as a constraint on its innermost coordinate: an inclusive start (`s + 2 <= i`), an exclusive end (`i < s + 3`),
  or an equality with that coordinate on the right, the constant on the other side. No part of the shape reads the
  constant, so one test at another offset is the same test with another integer: the copies of an unrolled step have one
  number once their integers are left out (`numbering::Apart`), which is how the roll finds them. The price is one
  addition where an end has no offset (`j <= i` is `j < i + 1`). The equalities stand first, then the bounds, by the
  coordinates they name from the outermost; a test that is no constraint follows, once, by rank. A coordinate is an axis
  a loop binds, or a parameter of a subroutine, which the subroutine's result is stored at. An integer of coordinates
  that is no sum of them (a clamp, a remainder, an index's quotient) stands in a constraint as a coordinate does, bound
  inside the innermost coordinate it reads: `clamp + 1 < 4` is `clamp < 3`, as `p + 1 < 4` is `p < 3`. So a test has one
  spelling whether it compares a coordinate or what a subroutine's parameter stands for, and a kernel written out again
  keeps its tests. A comparison that reads any other name is no constraint and stays as it was written: a loaded value
  may be a float, and `y <= k && k < y + 1` holds at `k = y + 0.5`; a symbolic size is an integer no loop binds, and is
  not read as a coordinate yet. The spelling is one per set of constraints, not per set of points: a bound that follows
  from two others on different sums stays, and a bound is not rewritten through an equality beside it. A bound is
  divided by what its coefficients share, its constant rounded down: `2 * i < 7` is `i < 4`. A choice of two reads the
  end of a range and never the start of the rest (`3 <= i ? b : a` is `i < 3 ? a : b`), and the one value of a range
  ahead of the others. Every question a step or a pass has of a condition is asked of the polyhedron and never of the
  spelling: the range a test leaves a coordinate, the row a step's test pins to the step, whether a test follows from
  the tests around it. The spelling is a Loop IR body's, where it is part of the identity. A kernel body keeps the tests
  its passes wrote, as it keeps its loops: no identity reads it, and a test spelled another way is other code under a
  schedule that was measured.
- the seed reading — a read of a recurrence at a cell no earlier step defined is a call of its seed. It runs on the
  recurrence's storing kernel when the recurrence's subroutine is made canonical. A step that keeps the state as it
  stands wherever its test fails, and whose test pins one coordinate of the cell to the step, defines one row a step;
  a read at a row no earlier step reached is a call of the seed. So is a read at the step before the first, wherever a
  call names that step as a number. A forward substitution reads its coefficients from the row it is about to define,
  so they are no part of its state and the step is affine in what is. Which copy of the value a kernel reads is where
  its bytes come from, and that is a lowering's to say: a kernel that keeps its state in shared memory serves such a
  read from the state it holds (`lowering/materialize/010_materialize`).
- `merge_sibling_reduce_loops` — the reduce loops of one scope that walk alike (one extent, one range, one step, and
  both start their sums or both go on with them) are one loop wherever none waits on another. A scope is read one walk
  at a time, in an order of the walks that compares their shapes first and their sizes last: two walks of one shape
  stand by their sizes. Each loop of the walk stands at its place: how many loops of the walk the longest chain of
  dependences that ends in it holds, through any statement (`ordering_constraints`: names, a buffer's version,
  accumulator and carried state, protocols). The loops at one place are one loop, whatever they load, and count as one
  for the next walk. So the result does not depend on the order the statements were written in, and a second reading
  changes nothing. A loop whose reductions stand at places of their own is a loop for each first, so a reduction stands
  where what it reads lets it, whichever loop held it. Softmax's sum reads its maximum and stands at the second place,
  so the two loops stay two, each with an axis of its own: an axis name says nothing about a loop beside it. The two
  matmuls of `silu(x@Wg) * (x@Wu)` stand at one place, and so do the statistics of two inputs. What a loop waits on
  moves above the merged loop. Two bodies that bind one name for two values, as copies of one computation do, get names
  of their own first. A parent merge exposes the child reductions to the same rule, so parents go before children. The
  merge removes the second traversal, normalization then the duplicate loads, and the lowering passes stage both weight
  tensors alike.
- `place_values` — every pure value once, at the shallowest loop scope on its consumers' path that binds its
  coordinates and holds its operands. Values are told apart by number (the value numbering below): the same function
  of the same coordinate expressions is one value whatever it is called, so a second computation a scope can already
  see reads the first, a copy aliases its source, and a block without an effect moves with everything it still
  holds. An effect is the write of a buffer at any depth (a store, an async copy or a TMA load into shared memory, a
  fragment's store), an ordered protocol, or an update of a state that starts ahead of the block (`updates_ahead`): a
  sum folded in a branch or in a loop that does not seed. A loop that seeds starts every sum its body holds. The order
  reads the same answer: a read ahead of such a block reads the state before it. This one step is loop-invariant motion,
  load and expression dedup, copy-alias elimination and common-branch motion: a value both branches of a condition
  compute moves ahead of the condition, a branch alone never speculates.
  A read of a buffer or carried state the body writes carries the version it read — the writes before it on its path,
  with a loop's write counted on the back edge and a branch's not — so it never merges with a read of another version
  nor moves above the write that made its own, and everything computed from it inherits the version. For a sum the
  version is what it held where the loop was entered and the step of every loop that updates it, in from the loop that
  starts it, so a read in the loop is the sum up to that step and a read behind the loop the whole sum. Each branch of
  a condition starts from the version ahead of the condition. Stores,
  seeds and carried updates stay where they are, an ordered execution protocol holds everything after it
  behind it, and a binding rebound later represents no other value. A reduction is placed as a value is: a loop
  that folds several (sibling reduce loops over one range are one loop) moves no further than the one that reads
  most, so each of the others leaves it for the shallowest scope that binds what it reads, in a loop of its own
  under names of its own, with the reductions it reads while they run. A read of memory, or a block that holds one,
  leaves no loop not proved to take a trip, where it would read a cell no trip reads. The loop keeps one reduction
  at the least, and one a second loop folds too. Division keeps its own rounding even when its denominator is
  invariant; reciprocal multiplication is not a normalization. Names are distinct across scopes when it
  runs, as the sequential renaming leaves them.
- `merge_congruent_states` — two accumulators whose seeds agree and whose updates compute one value once the states are
  assumed equal hold one value at every step, and are one state. The numbering knows a state by what its update
  computes (below), so such states have one number, and `congruent_states` reads the groups off it: candidates are
  accumulators updated directly in a seeded loop, each defined by one statement, and a group is the candidates of one
  statement type, operation, dtype and scope whose updates have one number. Groups never come from names. Placement
  reads the same numbering, so it merges the cones the members compute: the twin pivots and denominators of two
  online softmaxes over one row become one pair. A member then goes when nothing reads it in its own scope but its
  update, its reads after the loop reading the member that stays: the one the loop reads while it runs, or else the
  first. Two seeded reductions of one value, each read only after the loop, are the simplest case. Two recurrences that
  compute one value need no step of their own: a subroutine is named by its content, seed included, so they are one
  subroutine, and their calls one value.
- `rename_ssa_sequential` — `Load` names become `in0, in1, …`, accumulator state becomes `acc0, …`, and every other
  definition becomes `v0, v1, …`, in lexical definition order. Names stay globally unique while each nested body tracks
  its own binders, so sibling scopes may reuse the same source spelling without collapsing. Scalar accumulators bind
  beside their own reduction loop, without exporting a nested loop's private state into its ancestors. Conditions and
  unseeded loops preserve the state they update, including an explicit enclosing seed. Axis renames reach conditions,
  reduction metadata, and a `Window`'s parent as well as indices; a reduction's axis tuple is canonicalized as a set.
  SSA values travel only through the rename channel, never `sigma`, so indirect indices cannot be renamed twice. The
  order reads a scope lexically: two bindings of one name, which motion can produce, keep their source order and a read
  binds the one before it (or the first, where none precedes: a scope is order-free); an accumulator is read where it
  stands — ahead of its update the step before, behind it the updated value — so the online softmax's rescale reads the
  old maximum beside the new one. A scope whose bindings and reads wait on each other has no reading, and normalization
  refuses it.
- The driver repeats whole rounds until one leaves the body alone, and refuses a body that does not settle: every
  fixed point of the module runs to its end (`until_final`), the bound of 256 rounds there for a step that undoes
  another's work alone. Inside a round, the steps that feed each other run to their own fixed point where they sit: a
  value placed outside its loop can expose a sibling merge, two reads placement made one can leave a predicate constant,
  and a merge exposes values to place, so the merge, the expression simplification and placement run until the first two
  leave a placed body alone. The split into one operation a definition feeds the steps ahead of it — a definition it
  makes can be placed, and a region it joins can leave a value unread — so a split that changed the body starts the
  round again. The order permutes and names, and no step ahead of it reads it, so it is taken of the body the rounds
  leave. A test holds the forms to the same rule: the normal form of every kernel the repository goldens' programs lower
  to, and of every kernel the realization corpus stores, is one normalization leaves alone
  (`tests/compiler/forms/test_normal_form_is_final.py`), so a stored kernel never reads back as another.
- Legal motion and merging expose availability; equality alone never moves a value across a scope or an effect. This
  is scoped placement, not general partial redundancy elimination: separately executed sibling scopes and equality
  through mutable loop-carried state may remain, and loads are invalidated by writes to any element of their buffer.
  Affine integer expressions over bound loop coordinates have a unique coefficient form in lexical axis order. A
  quotient or a remainder of integers by a number, and a sum that holds one, is what its quasi-affine sum reads it as
  (`QuasiAffine`, GLOSSARY), whatever the sign of what is divided, since a quotient of integers floors: the whole
  multiples of the divisor leave it (for `k` in `0..4`, `(5 - k) / 2` is `(k + 1) / 2 - k + 2`), a quotient chain is
  one quotient, `/` and `//` share that spelling, and a quotient beside what it leaves is the remainder (`x - 8 * (x /
  8)` is `x % 8`). A value beside its own quotient stands as it was given, the fewest operations, and a test of the
  two is decided by its digits. A quotient or a remainder the ranges leave one value is that value, and the remainder
  beside such a quotient is the value less a constant: `i % 4` is `i - 4` where a test says `i` is past the first
  block of two. The rules hold over integers alone. A name with no range may be a float, so a sum over one only puts a
  quotient back together with what it leaves (`(f / Q) * Q + f % Q` is `f`, the fold the free-axis re-fusion and the
  alignment proof of a copy read an address by), and no quotient is taken apart. A quotient of coordinates is an integer in a test as it is in an index: `5 / 3 == j` is
  `1 == j`, and `i / 2 < k` where `i` is 1 is `0 < k`. In an assigned value `/` is the true division: `1 / 2` there is
  0.5. Unsupported expressions compare structurally after these rewrites.
- The canonical order comes from the value numbering. Within a scope, blocks without a side effect come first, then
  values, then every store, alone or in a block; ties break by the value — a leaf by its number and its coordinates
  spelled by binding depth, a block by what is stored or folded in it — with every buffer spelled by the role the body
  gives it
  (`values.roles`: the rank of its cell of use), so renaming buffers moves nothing unless it renames two the body cannot
  tell apart, which then order by name. Two values compare by their shape, every size, offset, multiple and constant
  left blank, and by those numbers only where the shapes tie, so a kernel at two sizes is in one order
  (`test_a_kernel_has_the_same_form_at_two_sizes`). Dependency and effect constraints
  (`order.ordering_constraints`) bound the order; a heap-based Kahn sort takes the least-priority ready statement.
  Updates of one accumulator by one commutative and associative combine, each term of the accumulator's type, with no
  read of the running value between them, bound nothing among themselves: an update beside a loop that holds another
  stands after that loop, whichever was written first. To the value numbering such updates are a set, as a commutative
  operation's operands are: each is numbered on the value ahead of them and the value behind them is all of theirs, so
  two that only their buffers tell apart (two leaf updates of one loop over two buffers) order by those buffers.
  Names are then given sequentially, a commutative operation lists its operands by value and then by those names, and
  a final axis unification restores shared reduction dimensions without merging dependent loops. The order is final
  on its own output because nothing it sorts by reads what it decides: a statement's shape and a block's spelled
  subtree read a sum's coefficients sorted and the block's children already ordered, and no number reads a name or
  the order of a sum's terms. The affine form lists the terms it adds ahead of those it subtracts, each by the order
  above.

### Value numbering — `emmy-ir`'s `numbering/values.rs`

A statement's number is its statement type and payload (op, dtype, resource) over its operands' numbers, with every
maximal coordinate-only index expression a parameter numbered by first appearance across the statement and its operands
and spelled by the depth of the loop that binds it. A statement is thereby a function of coordinate expressions: a
weight read at `(h / 384) * 128 + d` in one nest and at a grid axis in another number alike, as do the same cone inlined
under two consumers. A reduce binds the parameters that mention its axis, retains their bound index expressions in its
number, and keeps the free coordinates those parameters read. Offsets and strides still distinguish reduced walks.
Commutative operands order by number, and operands tied on number by the layout and then the parameter order their
arrangement gives, so neither the source order nor the spelling reaches a number. A sum is numbered as one node over its
affine form — its offset, and each term's coefficient beside the term's number, ordered like commutative operands — so
`a - b` and `-b + a` number alike and the order the normal form gives a sum's terms never reaches a number. A carried
state an operation reads ahead of its update — the previous step's value — is numbered by what its update computes,
at the step the read stands at, and by its name where its loop does not start it from the operation's identity. An update
may read another state so, or its own: the body is numbered again under what the states were found to be, twice for
each state, which is as often as it takes to tell two bodies of that many states apart. Only a name free in the body
is spelled. The same number applied to the same coordinate expressions in one scope is one instance — what
placement computes once.

A body is also read from outside, by what it stores (`numbering/block.rs`). `block_number` is one number of a body's
stores, each by what it computes and the coordinate expressions it is stored at, with the buffers spelled as the caller
says: by name where two bodies are to read the same buffers, by place where the buffers are parameters, by nothing where
any buffer will do. A subroutine's number is that of the body that stores its result at its parameters. `role` is what
one coordinate is to a body: the number with that coordinate one and another standing for every other. `Apart` is the
reading with the integer of every affine coordinate expression taken apart: an index `a + 64` is the form `a`, shared as
a parameter is, and the integer 64, a parameter of its own at every place one is written; a loop's static extent is a
parameter of the loop. An offset inside a reduction then never reaches a number, and the integers are listed beside the
number in an order the number fixes. A digit of a coordinate (`i % 8`, `i / 8`) is a term the integer added to it is
taken apart from, as a choice between coordinates is, so a copy that reads at `i % 8` and one at `i % 8 + 8` have one
number. No kernel identity reads this mode.

Bodies of one number with their integers left out are one computation at several places, and what each integer is at each
of them is one table (`numbering/advance.rs`). Both finders of repeated work read it. The roll reads it along a chain of
steps (`prove`): they are one step where every integer moves by one amount from each to the next, and the step at any
place is the first with each integer at its place (`Proved::at`). That place is a step number, or a coordinate
expression that reads one, such as the axis of the loop that walks, and there a reduction that grows with the step walks
a range of it. The rule for what is a subroutine reads it over the values of a body: an integer that is not the same at
every value is an argument, and each value passes its own. Two steps that read other buffers, or hold another number of
statements, are told apart as they stand, before anything is numbered.

### Structural identity — `emmy-ir`'s `identity.rs`

`Body.identity()` takes the normal form of the operations and keys what it stores (`numbering::digest`):
each store by the number of what it computes and the coordinate expressions it is stored at, the stores sorted, and a
body that stores nothing by every value it computes. A read of a buffer the body has stored to names what was stored, so
the order of effects is in the numbers of the stores, and neither spelling nor where a statement stands reaches the key.
A kernel is keyed as every other body is compared (`numbering::block_number`): a subroutine, a step of a recurrence and
a carried state are the same reading with the buffers spelled another way. Clear external argument names remain on
executable bodies; the key is digest material. A Loop op's identity reads its normal form written out, so each nest of
its loops is one loop there; the operations' normal form alone joins no loop.

- External buffers and carried states are keyed by use, never by spelling: colored by type
  (`identity_key(with_io=True)`) and by everything downstream of them, refined until the cells stop splitting. Those
  in one cell are tied, and take the order the kernel has its least number under: each is ranked next in turn, the
  cells are refined again, and the search goes on from there (the canonical labeling of a graph, by individualization
  and refinement). Of the tied, only those the kernel numbers least with are followed, and one whose first full order
  has the number of an order found before is a buffer followed before, under another name. So a kernel has one
  identity however its buffers are named, whether or not two tied buffers can change places. The search has no bound:
  no stored kernel takes more than two full orders, and a kernel made to defeat the refinement takes many. The ranks
  are the roles `b0, b1, …`: two kernels whose typed argument lists read alike in declaration order but assign the
  types to different roles key apart, and declaring the same roles in another order keys the same. The identity
  material names which buffer fills each role (`Op.canonical_buffers`), which is how the kernel cache rebinds a hit.
  The type a load says is its buffer's fact, which the role holds: no load is keyed by it, and neither is a
  subroutine's name or a call, so a kernel whose loads say their types is the kernel whose loads do not.
- Optional operation clustering replaces each elementwise operation with its compute-unit representative before
  numbering. It is the only operation rewrite owned by identity; all executable canonicalization stays in
  `normalize_body`.

The exact and compute-unit-clustered forms are cached on each immutable `Body`. Two bodies that differ only by SSA or
axis names, argument spelling and discovery order, dependency-valid statement order, or equivalent commutative and
affine expression spelling therefore share a structural key. Use it when deduplicating candidate bodies in search.

### `ir/expression.py` — Expression simplification

`simplify` (called inside `normalize_body`). Generic bottom-up Expression rewriter:
constant folding, algebraic identities, range-based comparison folding
(`(k0 > 2047 ? 2047 : k0) < 0 ? 0 : k0` → `k0`). `SimplifyCtx`/`Interval`
track integer ranges from axis extents (`axis.extend_simplify_ctx` pushes
each loop axis into the ctx). `SimplifyCtx.bounds` additionally tracks a
*symbolic* exclusive upper bound per var (`i < seq_len`) so a modulo by a
non-literal divisor folds — `i % seq_len → i` when `i`'s loop extent is
`seq_len` (`mod_below_divisor`). This collapses the delinearized seq
coordinate `((i*stride + feat) / stride) % seq_len` that compose-indexmaps
emits back to `i`, the symbolic-shape counterpart of what the quasi-affine sum
does for a literal divisor (a static `seq_len` already constant-folds it).
Symbolic-extent axes get `[0, sentinel]` ranges (non-negativity for the inner
`(i*c + …)//c → i` div fold) instead of being dropped.

**A range says where it is exact.** `Expression::range` is conservative: the hull of what the parts can take.
`Expression::exact_range` is that range where both ends are values the expression takes, and nothing where it cannot
tell. Arithmetic is exact for a name that takes its range (no symbolic size bounds it, and the expression does not
also read a coordinate that bounds it), a quotient by an integer, a remainder whose operand stays between two
multiples of the divisor, a product of parts that share no name, and a sum or a difference whose parts reach their
ends together (they share no name, or move one way with each name they share). A select, and a remainder
whose operand crosses a multiple, is read case by case: the range of one name is split in halves until each part
decides the test, stays between two multiples, or is one value. Each part is a box of the ranges, so the hull of the
parts is exact where each part is. No count bounds the cases: a test of two names costs a case for each value of one.
`range` of an expression that holds a select is its exact range where the cases tell it, so a subroutine's parameter
that stands for a clamp ranges over what the clamp takes, and a kernel written out again is the kernel it was.

The quasi-affine sum reads through a division standing in the way of a remainder (a
quotient of a quotient is one quotient), and takes the whole multiples of a divisor
out of a sum. Together those separate a sub-byte-packed operand address: an NVFP4
weight spells `((row·K + k)/2) % (K/2)`, holding the row axis inside a division, and
the reading puts the row outside the quotient where a consumer asking "does this index still mention
the row outside a div/mod" can see it. The free-axis re-fusion every kernel forms through
is that consumer, and its answer decides whether a packed matmul binds a
contraction at all.

### `loop/splicer.py` — LoopOp merger

The machinery `pipeline/passes/loop/fusion/010_merge_loop_ops.py` calls to splice a DAG of `LoopOp` nodes.

`splice_graph` resolves each internal Load through `Graph.producer(buffer)`, so primary and secondary output buffers
use the same path. Every graph output supplies an explicit `(loop tag, Write.output)` root. The single-sink
convenience form still derives the unique terminal loop and selects all its Writes. Every `NotSupported` carries a
reason string, logged at DEBUG by `splice_loops` — `compile -vv` shows which pattern a rejected edge hit.

**A region is joined, not written out** (`joined` in `loop/assembly.py`). The value each loop of the region stores is a
subroutine over the coordinates it reads, and a load of a buffer another loop of the region stores is a call of it at
the cell the load names, in the loop's own statements and in the subroutines it holds (a recurrence's step and seed).
Each root loop stands in the body as it is, its values spelled apart from the other loops', and the roots share the
free loops they agree on, so what two of them read at one cell is one value there. Fusion writes nothing out at a
read: the kernel's normal form says which subroutines stay. The Loop IR listing and a persisted kernel print that form:
`sub name(buffers, coordinates):` ahead of the statements, and one-line calls.

The normal form cuts no loop where an index bends. A choice, a minimum or a maximum of coordinates in an index stays
in the index, so a padded read is one loop with its clamp, a kernel stores a buffer from one loop, and the join reads
one store a buffer (`stored_value`). Cutting a loop by region is a schedule's to choose.

A loop's store is read in the digits its reads name. Where a load cuts the loop at places the cells of the store do
not stand on (rows of fifteen read into rows of 256), the store's entries are no digits of those, and the join reads
the loop as it stands, where the entries are its digits.

Body analysis and the join are fusion's body assembly (`loop/assembly.py`). It consumes bodies and splice edges, and
uses the statement module through its exported interface. The splicer chooses graph regions and wraps the joined body
in a validated `LoopOp`. Every legal fusion region is still built whole.

**One walk maps the subroutines a body reaches** (`Body.map_reached`, in the crate). It gives each of them, through
calls and seeds, to a function once, after the ones it reads and reading what became of them. So the join, the types a
region's loads take, a bound size and the cut's codes each say what they change in one scope's statements, and a body
or a subroutine nothing changed in stays the object it was. `Body.reached` lists them in that order.

Before the join, `splice_graph` finds output equivalence clusters: single-owner copy chains ending
at a terminal graph output, with the same dtype and element count and an exact symbolic proof that the source and
destination coordinates are related by a reshape and axis permutation. Equal element count alone is insufficient;
slices, broadcasts, and conversions remain ordinary edges. The proof compares each source coordinate with one
mixed-radix digit of the destination's dense flat address, then composes those inverse layouts across the chain. The
splicer retargets the computed source's `Write` through that inverse and removes the copy roots from the join.
This preserves the producer's loop geometry through terminal reshape/transpose chains without enumerating the output
domain. A leading dimension both shapes share as the same symbol (the token axis of a serving prefill program) has
no dense flat address to digitize; the proof strips it, proves the static trailing shapes, and the retarget carries
the source's leading index through unchanged. Without that the symbolic prefill twin kept its reshape copies as
ordinary edges, and the fused half took a different form from its static twins — projections recomputed under
every per-column statistic.

The normal form does not do this in the rule's stead. `out[8 * h + m]` over `h` and `m`, and `out[r]` over `r` with
reads at `r / 8` and `r % 8`, are one computation over two iteration spaces, and normalization chooses between them
only where another nest of the kernel reads the coordinate in parts. Cutting every such coordinate would split the rows
of each product over a weight packed in blocks; joining every such pair would hide a batch inside the rows. Inside a
region the loop that reads the copy gives it its loops. A copy at a graph output has no reader, so the rule gives it
the loops of the kernel that computes it. (A permutation needs no rule: the store's order is the normal form's.)

A `Write` that observes an `Accum` inside that accumulator's own reduce scope is an ordered prefix output. The join
refuses that shape whether it is the merged root or a producer edge: no merged body keeps its order, and every prefix
value would become the final reduction. No Loop pass writes it: a running sum is a recurrence over its own axis, its
step the sum one step back plus the element (`025_lower_scan`), which the join calls as any recurrence. Only the Tile
lift writes the observed form, for a running sum the kernel calls at its own steps alone (`running_sums`).

Before splicing, `loop/lowering/090_spell_store_rounding` turns a public store that narrows an `Accum` into an ordinary
typed `copy` statement. It reads the kernel written out: the kernel's own store reads a call of the subroutine of what
it stores, and written out a reduction that is stored stands as its accumulator. A decomposition may route that accumulator through one transient, shape-only buffer before a
pass-through LoopOp writes the public buffer; that direct load retains the accumulator's implicit f32 dtype, so the
same rule spells its public conversion. An actual `Assign` computation over private reduction state remains untyped:
normalization and softmax therefore retain f32 internal state rather than narrowing it at an inferred projection edge.
`splice_graph` then preserves the explicit conversion through its ordinary statement path and reconstructs no dtype
boundary from source provenance or graph topology.

Writing a region out is bounded as a ratio (`expand_calls`, in the crate): a body written out may hold 256 statements
for each statement of the kernel and of the subroutines it reaches. A subroutine read at several cells is written out
once per cell, and a chain of such subroutines doubles a link, a recurrence left unrolled, DeepSeek-V4's 20-iteration
Sinkhorn chain being the live case. Such a region is written out at no budget, and the first statement past the bound
raises, which the join reports as `UnfusableStmt`. Fusion never catches it: its regions are decided before any is
joined, so a region that multiplies is a recurrence the roll did not find, a compiler bug to fix, not a region to
shrink: shrinking made the kernel set depend on the order the producers were visited in. This is a termination
bound, not a fusion-quality gate: placement still owns every cut on a merge that CAN be built.

`Sigma` computes canonical expression text once for each initial substitution. Derived substitutions created by
`extend` and `restrict` retain the applicable canonical entries from their parent, so dependency placement neither
reformats deep coordinate trees nor retains duplicate canonical strings.

### `loop/runner.py` — C++ JIT executor

`execute_loop_op_cpp(loop, input_arrays, out_shapes)` types the LoopOp body in full (`ir/types.py`, with no operation
native at f16: the reference computes every float in f32), renders it to a C++ source string and JIT-compiles
it in-process via cppyy / Cling (cached by the rendered source), then calls it with raw pointers to the input and every
output array. One output returns an array; multiple outputs return a tuple in the operation's graph-populated ABI
order. Each Write's own scope determines its output shape, so independent sibling nests may reuse axis names with
different extents. This powers `LoopOp.forward`, so post-fusion graphs run through the default `Backend.run` topo-walk
like any pre-fusion graph. A fold starts from its operation's identity as its type holds it (`ElementwiseImpl.seed`): an
integer type holds no infinity and no stand-in for one, so an integer maximum starts from the type's lowest value and a
minimum from its highest, as a scan's seed and the PTX compiler's integer states do.

## `tile/`

Tile IR stores the complete inner loop nest as one tree of `Fold` terms. The Loop IR boundary peels the outer parallel
axes, converts every reduction from its explicit `Accum` statements, and leaves each nested reduction in the same
position inside its parent lambda. A root zero-axis Fold holds the per-cell statement sequence. An output loop's
per-cell projection becomes a zero-axis term evaluated over the sweep axis — a sibling operand of the root — and its
writes live in `TileOp.output_specs` as sweep specs.

A nonzero-axis Fold exposes its combine result names through `Fold.defines()`, so later sibling statements and outer
folds may consume its result without hoisting it to an operand edge. `Fold.loop` mechanically lowers the tree back to
the corresponding nested Loop IR.

The total-lift invariant is that no raw inner `Loop` survives. A bilinear term orients itself at formation, its
shared argument in the contraction's canonical A slot; `TileOp.__post_init__` then applies the tree-wide
canonicalization — an identity projection dissolves into its operand, and same-value cones become one shared object. Scoped lambda equivalence is an analysis over the
canonical Folds. A separate pre-scheduling rewrite fuses every reduce that reads a reduce into the twisted carrier a
recipe recognizes — `(maximum, denominator, expectations…)` for the exp family — hoisting the factors constant along
the axis (attention's `1/l`) out of the fold first; softmax and masked or unmasked SDPA are arity variants of one
recipe, not separate matchers. Placement and cross-CTA split are structural phases before site construction. Classic scheduling
classifies the resulting Fold tree, assigns each node once and every consumer operand edge independently, then stores
one complete typed schedule on `TileOp.schedule`. Unsupported shapes remain unmapped; scheduling never annotates or
rewrites the Fold tree.

See [`tile/ARCHITECTURE.md`](tile/ARCHITECTURE.md) for the exact storage and boundary contract.

## `kernel/`

### `kernel/ir.py` — fully-scheduled kernel form

Reuses `Tile` + leaf stmts from Tile IR; adds hardware primitives
materialized from scheduling decisions. `KernelOp` carries the body
directly (no separate AST class).

A Kernel IR statement type is data: a declared statement type (see the statement module's interface), stated in the
crate's declaration list beside the shared statement types and imported here as a class. The statement type holds fields
with their roles, how it prints and at most a constructor check; what rendering or the CUDA lowering asks of a statement
beyond that (a grid's size, a fragment's register count, a store's element addresses) is a function over the statement,
beside the statement type's render function, never a member attached to the class. Every field has a type from one
closed set — strings, numbers, booleans, expressions, axes, dtypes, elementwise ops, bodies, statements, records of such
fields (`FragmentArg`, one operand of a `FragmentApply`), and tuples and optionals of those — which is the set the
crate's `Field` trait is implemented for. A fragment layout is therefore named, not held: the statement stores the
atom's layout name and its role, and whatever needs the geometry reads that row of the crate's lane-to-element table
(`fragment_table`: the lane coordinates, each element's row and column offset as an expression over them, the
row-reduce masks). The table also counts a fragment's registers, so no statement and no atom carries a count.
`tests/architecture/test_layering.py` guards the members.

| Symbol             | Role                                                              |
|--------------------|-------------------------------------------------------------------|
| `KernelOp`         | Graph-op wrapper around a `Tile`-rooted body. One per kernel.     |
| `Grid`             | A `Tile` with its decode spelled out, which the CUDA stage turns it into (`decode_tile`): it binds the same axes, each to an expression over `thread_idx.x` and `block_idx.x`, launches `ceil(∏extents / block_threads)` CTAs of `block_threads + aux_threads` threads, and masks the cells past the count with a `Cond` in its body where the launch overshoots. A thread's lane and warp, where the body reads them, are a `Let` each at the top of its body. It states its launch's ranges of the built-ins, which the simplifier reads for its decode and its body. |
| `Smem`             | Shared array allocation (name + dtype + extents + optional `align`). Swizzled TMA operand slabs align to their full swizzle atom (`8 × swizzle_width` B: B128→1024, B64→512, B32→256) — the coordinate-only `ldmatrix` XOR only reproduces the hardware's absolute-address swizzle when the base zeroes the swizzle's source-address bits; non-swizzled TMA keeps 128 B, fp16 16 B. `pack_smem` (the shared pool packer used by `smem_bytes` and the renderer) pads each buffer to `max(sizeof(dtype), align)` so the static-vs-dynamic gate and the launch-time dynamic-pool size agree. |
| `Let` (a `stmt/` leaf) | Pure binding of one expression to an SSA name: a scalar literal, an integer index bound once outside a nested hot loop, or a flattened buffer coordinate (`FlatIndex`) reused across a copy's trips. |
| `Sync`             | Thread barrier: CTA-wide `bar.sync 0`, warp-scope `bar.warp.sync`, or a named `bar.sync` over a thread subset inside a warp-specialized branch. |
| `TreeHalve`        | Cross-thread tree reduction over a smem buffer. With `lane` set the buffer holds one partial per warp, and warp 0 folds it in registers behind one barrier. |
| `WarpShuffle`      | Lane butterfly reduction or inclusive prefix scan over an aligned lane group. |
| `WarpBroadcast`    | Broadcast the last lane's scan state within each aligned lane group. |
| `RegFragment`      | Declaration of one fragment, the registers each lane of a warp holds for an operand or an accumulator: its role (`a`, `b`, `c`, or `sfa` / `sfb` for a lane's register of block scales), its element dtype and its layout. The register count is its row of the lane-to-element table: 4/2/4 for the m16n8k16 A/B/C at 16-bit operands and a float accumulator (2 for packed halves; bytes pack four a register, so the k32 and k64 operands are 4/2 too), 2/2 for Volta's A/B and 8 floats or 4 packed registers for its C, because one instruction realizes four PTX cells arranged as one logical 16×16 tile. An accumulator is zero at its declaration. The opaque `nvcuda::wmma` nodes remain retired. |
| `LdmatrixLoad`     | `ldmatrix.sync.aligned.m8n8.x{2,4}[.trans].shared.b16`: one operand fragment, or two B fragments side by side (`pair_frag`, set by `096_pair_ldmatrix_loads`), read from a shared slab of 16-bit elements by one instruction. Each lane addresses one row of eight elements at the tile base plus its own offset, through the slab's `swizzle`; `ldm` is the slab's row stride. `role`, `b_trans` (an N-major slab, which is the product's column-major B) and `pair_frag` pick the form: `x4` for A, `x2.trans` for B, `x2` for a transposed B, `x4` or `x4.trans` for a pair. |
| `FragmentLoad`     | One operand fragment gathered element by element, where `ldmatrix` does not apply: each lane reads the elements its row of the lane-to-element table gives it, converts each from `src_dtype` to `dtype` and packs them. From global memory, `clamp` holds the lanes past a masked M or N bound on the last element in range and `k_zero` zero-fills the K elements past theirs; `ldm` is the source's row stride, `None` for the extent of its last dimension. From a staged slab (`staged`): a slab of bytes, which `ldmatrix` has no form for below sm_100a, and every slab under Volta's layout, since SM70 has no `ldmatrix`. A materialized canonical-B Volta tile with even M/N fragment counts stores its slabs under the paired crosswise-A and B-congruous layouts (`slab_layout`), and each 128-bit load drains two logical fragments (`pair_frag`). A slab of bytes with a `scale_buffer` holds a weight stored as bytes with one scale per K block in that companion slab — PACKED PAIRS (an NVFP4 weight: one byte, two K elements, decoded through the value table) or fp8 bytes (one element each, converted by the hardware cvt and multiplied by an f32 scale before the round to the fragment). `b_trans=True` marks a `[N, K]` source. The PTX compiler expands it per lane from the table. |
| `MmaSyncPtx`       | The PTX instruction for either `mma.sync.aligned.m8n8k4.row.{col,row}.{f32,f16}.f16.f16.{f32,f16}` on the Volta fragment layout or the established `mma.sync.aligned.m16n8k16.row.col.{f32,f16}.{f16,bf16}.{f16,bf16}.{f32,f16}` family. Paired B-congruous loads select row/row; the other Volta paths retain row/col. The BLOCK-SCALED fp4 form (`m16n8k64`, `kind::mxf4nvf4`) additionally carries `sfa_frag` / `sfb_frag`: both multiplicands are packed e2m1 pairs and the instruction applies one ue4m3 scale per 16 K elements itself, so the call passes those two scale registers where the others repeat the accumulator. Its data fragments reuse the fp8 byte loaders — the k64 4-bit lane map is the k32 8-bit one, over a row of K/2 bytes — leaving only the scale loaders new. It assembles only for the arch-suffixed consumer-Blackwell target, which the PTX compiler writes as the module's target. |
| `WgmmaDescriptor`  | The 64-bit shared-memory matrix descriptor a `wgmma` operand is read through: start address, leading and stride byte offsets and the swizzle mode, built from the slab address the same swizzled TMA or cp.async fill deposited. |
| `WgmmaMma`         | One `wgmma.mma_async.sync.aligned.m64nNk16` cell over N/8 of the per-warp 16×8 C fragments (instruction register d[4j+k] is fragment j, register k); A from a descriptor or a 4-register fragment, B always from a descriptor; the transpose bits are immediates of the instruction. |
| `WgmmaFence` / `WgmmaCommit` / `WgmmaWait` | The asynchronous discipline around a chunk of `WgmmaMma` cells: fence before the first cell after the accumulators were touched, commit after the chunk, wait before any accumulator read and before the ring slot is released. |
| `FragmentPromote`  | Fold a packed f16-accumulate C fragment into its f32 shadow fragment and rezero it (PTX `cvt.f32.f16` + add per element, with warp shuffles on Volta to align its distinct f16 and f32 C layouts) — the chunked-accumulation promote pairing the f16-acc `MmaSyncPtx`. The mma chain accumulates in f16 at full rate; each K chunk (the staged bk slab, every `_F16ACC_STEPS` gmem-direct atom steps) folds into the f32 shadow, bounding the f16 rounding to one chunk while the store/epilogue read f32. |
| `FragmentApply`    | The one pointwise node over a C fragment. Each argument resides in another fragment, a per-row register pair, a cell-uniform scalar, a predicate over the element's absolute coordinates (`COORD`), or a global-memory load template at those coordinates (`GMEM`). A coordinate mask is a `where` over a `COORD` predicate, one for each bound of a carrier's range — the element outside the range takes the carrier's finite identity, avoiding `-inf - -inf` in a chunk wholly outside it; an additive bias is an `add` of a `GMEM` operand. The atom's fragment-layout descriptor supplies the element count and row mapping, so the same leaf serves m16n8k16 and Volta m8n8k4. |
| `FragmentRowReduce` | Fold one warp's C fragments along the atom's N direction, per ROW: in-lane columns combine first, then the layout's `shfl.sync.bfly` masks combine the column-group lanes. The resulting register pair is what a `FragmentApply` broadcasts as a `ROW` operand. The chunk tier's pivot and summed channel partials are exactly this, which is why the tier needs the chunk inside one warp column. |
| `FragmentRepack`   | Convert C fragments into a 16-bit operand in registers. The m16n8k16 f16 B form exchanges packed column pairs across the warp; the A form uses the existing lane layout. m16n8k16 consumes two adjacent fragments; Volta m8n8k4 selects a four-column A slice or four-row B slice from one logical 16×16 C fragment with warp shuffles of packed FP16 pairs. |
| `RegStore`         | Layout-aware per-lane epilogue store: four C elements for m16n8k16 or eight elements covering the four Volta output quadrants for m8n8k4. A paired Volta tile derives the matching interleaved 32×32 accumulator map from its cell position; it is not a schedule field. Adjacent elements leave as one packed pair when N is contiguous, including under an M-only tail guard; an N guard or strided physical orientation keeps scalar stores. Stores f32 directly or downconverts to f16. An optional epilogue is a pure term over the projection tail's own `Load` / `Assign` / `Select` stmts, stored as its body with the names bound to the store's fragments and the name of the stored value; it is evaluated at each element's own coordinates. The type pass types it over f32 params: a floating load widens to f32 by a conversion of its own, while an integer load keeps its type so shifts and bitwise operations on packed codes stay integer operations. `run` holds the next three N-adjacent cells of a 16-bit `wgmma` output: the quad's lanes exchange packed column pairs so each lane stores one cell's eight columns of a row as one 16-byte store (`097_widen_fragment_stores`). |
| Shared from `tile` | `Tile` (launch geometry); from `ir/stmt/`: `Loop`, `Load`, `Assign`, `Accum`, `Init`, `Let`, `Write`, `Select`, `Cond`, `ZeroPrologue`. |

A fragment load reads the elements of a register in one access where they stand in memory in a row, as the register
holds them, and the address is provably aligned; otherwise it gathers them one by one. The PTX compiler decides this
from the statement alone. No schedule field or model-specific choice is involved.

## `cuda/ir.py`

| Symbol    | Role                                                                        |
|-----------|-----------------------------------------------------------------------------|
| `CudaOp`  | Graph-op carrying `kernel_source`, `kernel_name`, `arg_order`, `grid`, `block`, `smem_bytes`, `zero_outputs`, `comment`. Produced by `pipeline/passes/lowering/cuda` (compiles the `KernelOp` body to PTX). |

## Graph as the single program form

There is no separate program type. A `Graph` is the execution plan:
node ids are buffer names, `node.output.shape` is the buffer shape,
`graph.topological_order()` is the launch order, and
`graph.inputs` / `graph.outputs` / `ConstantOp` membership gives each
buffer its role (input / output / constant / scratch).
