# Tile IR — a complete Fold tree

`LoopOp → TileOp` first performs a structural lift. The boundary peels the outer parallel loop chain into
`Placement.free`, then converts every remaining reduction loop into a `Fold`, recording every axis the nest bound —
free, reduce, sweep — in the kernel's axis table, `TileOp.axes`: a term names its axes and the kernel holds their
extents and windows (`TileOp.axis_of`, `Sched.axis_of`), so a split registers its slice and partition there and
`Fold.lower` takes the table whole. The kernel OWNS that table, complete by construction: `TileOp.__post_init__`
adds the placement's free axes and refuses a term binding a reduce axis, or a store carrying a sweep, the table has no
extent for — a piece that drops a traced axis fails where it is built, never later under a reader. It also
canonicalizes the complete Fold tree before the separate algebraic rewrite and scheduling passes.

The invariant is simple: **a lifted Tile IR kernel contains no raw inner `Loop`**. A reduction nested in another
reduction occupies the same statement position in the parent fold's `lift.body`, so source order and SSA scope are
preserved. A non-reduction loop is an output sweep: its per-cell projection becomes a zero-axis term evaluated over the
sweep axis, and each of its writes a sweep `OutputSpec` owned by the `TileOp`. Any other surviving loop is a formation
error.

## Fold storage

`Fold` stores `reduce(⊕) ∘ map(f)` directly:

| field | meaning |
| --- | --- |
| `axis` | reduction axis; `None` for the root pointwise projection |
| `lift` | pure per-element `Lambda`; nested reductions occupy their original structural position here |
| `init` / `combine` | componentwise monoid read mechanically from the loop's `Accum` statements |
| `operands` | explicit materialized or computed inputs used by later transforms |
| `observe` | optional per-step observer — the scan spelling: a pure `λ(k, state…)` evaluated after each combine |

`Fold.defines()` exposes the fold results to its containing lambda. This is what lets later statements in an SDPA
cell read the maximum, denominator, or nested QK result without extracting or relocating any subtree.

`Fold.lower` is the inverse spelling used by materialization. The term itself carries no placement or schedule.

A stored `combine` is read, never annotated: `Lambda.components()` says whether it is componentwise (a planar fold —
one `Accum` per state) or twisted (a recipe's program, `ir/pure/twist.py`), and `Fold.merge` realizes either as the
cross-partition merge statements.

A fold with an `observe` is a **scan**: the observer binds `(axis, *state)` positionally, its results are fresh names
only kernel-boundary `OutputSpec` writes consume, and the streamed store reconstitutes inside the reduce loop after
the observer stmts (`observed_result_names` + the `observed=` reconstitution arm). An observed fold makes the stream
order-visible. A root without a provider chain offers a cooperative warp prefix scan beside the serial plan;
register partials, transposed bands, cross-CTA splits and a contraction's tile remain unavailable.

A recurrence's steps are a loop of the kernel that holds it. The loop runs in order, because the kernel loads there what
it stored at the round before (`Loop.reads_back`), and the state is one of the kernel's **own buffers**
(`TileOp.own_buffers`: the buffers it stores and loads again, a value it keeps among them), whose first slot holds the
seed. Nothing in the term says "state": a store and a load of the buffer, a slot apart, do. The nests the kernel holds
side by side, each recurrence's beside the ones that read it, are one loop over a batch they share where there is one,
and that batch is a grid axis (`loops_shared`, over the nests of the storing kernel).

**A schedule reads a state where a step uses it.** A step under a mask reads its operands at a clamp (`mask ? b : 0`),
and the written kernel keeps the clamp: it holds the index inside the buffer where the mask fails, and what is read
there is used by nothing. A schedule asks which cells a block reads, so it takes the kernel lifted again with each state
read as its uses have it (`_fromloop.states_where_used`): at the side of a clamp the mask takes, and from the seed where
no step has changed the cell. An index loses its clamp only where it stays inside the buffer at every trip, used or not.
It is a form of the kernel, like the term of one step below: its source is the kernel, and no identity reads it.

Launched once a step, a kernel whose outermost loop is the steps of its states, each read one step back, is lifted as
the term of one step (`_row.one_step`), which **carries a state** from launch to launch (`TileOp.carries`). That term is
ONE STEP, an ordinary term, and the loop that carries the state is its serial axis (`Placement.serial`), outermost: the
steps run in order. It is a realization of the kernel the schedule offers, never a node's op. The lift reads the
recurrence's storing kernel (`stored_in_place`, `ir/ARCHITECTURE.md`): the state is a buffer the kernel keeps for
itself, its store at the step and the cell rides among the kernel's stores (`TileOp.states` names the ones that are,
each with its seed), and the step reads it through slabs like any other: a load of the state one step back, at any cell,
so a contraction over the previous state (`Σ_k W[i,k] · S[c - 1,k,j]`) is an ordinary nested fold whose B is that slab.
Nothing in the term says "state": the kernel's stores do. A per-step output is a store like any other, and the closed
program opens the serial loop around the step, which is the loop of steps the storing kernel holds. A parallel loop the
source spelled around the carrying one runs one recurrence per trip, so its coordinate joins the state's cell and the
steps still stand outermost. A size-one dim, which normalization pins to `0` in every index over the state, holds no
cell: the lift drops that coordinate from the state's update and from every read of it, so a state's cell is its axes
alone, and the step's affine reading and the split across the sequence count a read's coordinates against them.

**A state's cells are read by what the step does with each, never by where a cell stands in the state's store**
(`TileOp.state_roles`, the one rule in `state.state_cells`). The order of a store's coordinates is a layout, and a
layout follows the kernel that reads the value. A cell is *mixed* where some read of the state a step back stands at
another coordinate (a product folds over it, a walk reads another row). Every other cell is the state's *own*: every
live read stands at the cell's own coordinate, on every path that consumes it. Among the own cells a *row* is one a
product takes from the state alone, since its other operand does not read it: the product is the state's matrix
against that operand's, with that cell its rows. The rest is the *batch*, the cells the step repeats over. Register
storage takes its column, its row and its batch from these roles, shared storage its batch, the split across the
sequence the cell its probe packs along (the row), and the composition of a row walk its column (the cell the
coefficient of its sum does not read, the same rule on the walk's own statements). A step that treats two own cells
alike, one map for every row of a batch, names no one row. Nothing guesses it from the place: such a state takes no
register storage and no split.

A kernel that holds a recurrence takes the cuts of any kernel at the seams whose cone reads no state (`030_cut`), and
a state has one kernel-set decision of its own, the **split across the sequence** (`REDUCE@s_<hex>=g<n>k[<p>]`,
bare where the step has no reduction of its own; offered by `030_cut` through `_split.realize_carry_split`). It needs
the step AFFINE in the state and column-wise (`Fold.affine`, asked of the step with the state's name, cells, next
value and row: every load of the state keeps the cell's own coordinate at every position but one, and the map does
not vary with the row), because then a part's steps compose as an affine map `S ← A·S + b`. A step that is not
affine (one that multiplies two reads of its state) offers nothing and stays one kernel. The next value is classed
where the step computes it, whether or not the term passes it on, and a value the reading does not find is not
affine: nothing is known of it. So does a walk whose stores the parts cannot write side by side.

The split is up to five kinds of kernel, each lifted from Loop IR like the walk:

1. **The parts' maps.** A part of several steps is probed: two walks of the part from known seeds, zero giving `b` and
   the identity packed along the kept cells giving `A` beside it, with no symbolic knowledge of the step. A part of ONE
   step is read off the step itself, with no walk: a contraction over the previous state collapses to its one term at
   the map's column, nothing where its range leaves the column out, and from zero it is nothing; any other read of the
   state is the identity's own entry. A step that is zero from zero has no offset at any level, and its maps are their
   matrices alone.
2. **Pairs** (`<p>` of them). Affine maps compose, and the composition is a matrix product:
   `(A₁, b₁) ∘ (A₀, b₀) = (A₁·A₀, A₁·b₀ + b₁)`. Each composition is a kernel for the matrices and one for the
   offsets over half the maps of the level below, each an ordinary reduction over the column the two maps meet at,
   with a fork and a row of its own. An odd map out passes through. This is cyclic reduction.
3. **The prefix** carries the state across the maps of the top level and stores each one's start. One map left
   (`p = ⌈log₂ n⌉`) applies to the seed in a kernel that carries nothing.
4. **A fill-in** per composition gives the maps of the level below their starts: the even ones their pair's
   start, the odd ones that start through the even map.
5. **The walk** runs every part from its start, one part per batch cell. A part of one step carries nothing: the
   step reads its start where it read the state.

The fork offers the catalog's widths with no composition, and one step a part at every depth of composition:
there the maps cost no probe, and how far composing pays against walking what is left is the pieces' to price.

What the walk stores decides where the split ends. Stores indexed by the step are written by the walk, each part
its own cells. A walk whose one store is the state itself, each step over the last one's, ends at the prefix: the
prefix stores the final state, and the split mints no start, fill-in or walk, since parts side by side would race
on that store.

The maps are dense, `mixed × mixed` per kept cell, so a composition is a full matrix product whatever structure
the step's own matrix had. That decides where the split pays. A step that is itself a dense product gains: its
walk does the same products one after another. A step that changes one row of its state is the identity plus a
rank-one term, the dense form does not keep that, and its walk is cheaper than any composition of dense maps.

A recurrence is always lifted as a loop of the term whose state is a buffer of the kernel's own, the seed in slot 0
and each step's state in the slot after it. The classic schedule offers that kernel on its terms
(`_row.schedule_terms`): the kernel itself, its steps run inside one launch with each buffer of its own in global or
in shared memory, and, where its steps are its outermost loop and every step reads its state one step back, the kernel
launched once a step along its **serial axis** (`Placement.serial`, `_row.launched`): the term of one step, each slab
over the state a load of the state's buffer at the slot the launch before stored, the seed at the first, and the
state's update a store of the next slot; a store that does not read the step is made by the last launch alone.
Register storage takes that term too, and realizes the loop inside each CTA when the state rows are independent. Each
term is a realization of the kernel, not another kernel: the kernel keeps the lifted tile's identity, the one its fork
and its golden rows name. A size-one dim the Loop IR spelled `0` in the state's cell stays a dim of the buffer, as the
seed tensor keeps it. Every reader of a kernel's schedule sites takes the term through one more step,
`TileOp.scheduled`: a block of a split walks from zero, and every term keeps its range, stated of its axis as a tier
walks it. The schedule is enumerated on that form and the kernel lowering takes it. A tier reads a range itself: a
scalar walk and a cooperative reduce as their loop's bounds, the chunk tier as the chunks it walks and the mask of the
block a bound cuts. A tile folds a rectangle of every position, so a contraction that walks a range is no tile site
unless the chunk tier folds it (`TileOp.contracts`). `Fold.block_start` is the one place that says which coordinate
moves a block; the lowering's nest order and the tile's shared coordinates (`batch_axes`) ask it. Re-lifting a stored
kernel reuses the ports it already owns. A buffer of the kernel's own that shared memory or registers hold leaves the
node during materialization, and externally read snapshots remain global outputs. The domain and choices are described
in [`ir/schedule/ARCHITECTURE.md`](../schedule/ARCHITECTURE.md).

## Total lift

`pipeline/passes/tile/_fromloop.py` implements the only loop conversion. The lift reads a Loop kernel written out
(`written_out`, `ir/ARCHITECTURE.md`) and then with every loop shared that may be (`loops_shared`,
`crates/emmy-ir/ARCHITECTURE.md`). Fusion stands the nests of a region side by side, and which loops they share is
settled there, by legality alone: the grid is the loops around every output, and two projections against one operand are
one loop with two accumulators and so one fold with two states. A value stands outside the loops it does not read there,
so the grid of a norm is its rows. The body is read so again once its free axes are canonical: a loop over every cell of
a matrix is its rows and its columns by then, and a sum of a row leaves the columns. A shared loop may still repeat a
sum its neighbour needs once: the sums of two norms with other rows and one count of columns are computed again for each
column, when the loop over the columns moves outside both. The cut reads the kernel as it was, so it offers each sum,
and each piece computes it once. A kernel with a recurrence joins its nests once its states are buffers
(`assembly.over_shared_loops`). Reductions that share a loop and have nothing in common come apart again as terms. The
term holds no call. A fold over several loops is first the fold over the flat coordinate of their product
(`one_loop_a_fold`), so a `Fold` that reduces has one axis. And a store of a fold's loop that reads no running state is
a map over that loop, which the lift reads as a loop beside the fold (`stores_beside_folds`): the exact identity does
not say which loops a fold and a store share, so the two spellings are one term and are offered one schedule space. A
store that reads the state stays with its fold (a scan). The stores of a loop that loads back what it stored a round
before are a chain of steps: they stay in one loop, and the fold leaves it only where neither loads a buffer the other
stores. On that body the conversion is:

1. recursively lift nested reductions in place;
2. remove the current loop's `Accum` statements from its step body;
3. build the `lift`, `init`, and `combine` directly from those accumulators;
4. a per-step `Write` over the carried state (the shape `running_sums` reads a running sum's recurrence back to) peels
   into an observer — the fold gains `observe` with fresh `<state>__obs` results, and the store, rewritten to read the
   observed name, rides the stream position after the node, where output-spec extraction claims it as an ordinary
   boundary write;
5. the loop of a recurrence's step, in its storing kernel, is peeled with the parallel loops as the kernel's serial
   axis where the kernel is the steps of its states and nothing else: its body lifts as any step does, each store into
   the state a store the boundary extracts beside the writes, each load of the state a slab. Every other loop of steps
   stays a loop of the term, an output loop whose rounds run in order. Whether a recurrence is cut out into the kernel
   of its own steps is the placement fork's choice (`030_cut`), not the lift's.

There is no SDPA matching, byte-identity recognition gate, softmax pairing, fused view, or raw-loop fallback at this
boundary. Unsupported non-canonical Loop IR fails loudly. Kernel placement is a later fork over this complete tree.

## Canonicalization

`Lambda.__post_init__` owns context-independent construction normalization: every pure body receives the canonical
statement order (`fragment_order`) and commutative `Assign` arguments are sorted before it reaches a Fold. Structural
identity therefore reads the stored order directly. Contraction canonicalization first orders product arguments by
geometry, then places the one argument shared by every product in the Fold's shared operand slot. For a
broadcast-batched product whose batch axis occurs in only one operand, the placement's trailing output pair still
supplies that geometry. If its geometric first operand reads the reduction axis non-contiguously and the other
materialized operand reads it contiguously, the commutative product puts the contiguous operand in the shared A slot;
placement then derives the corresponding physical M/N orientation from the operand axes. Physical M/N orientation
remains a placement fact rather than part of the Fold algebra. Where an operand owns several free axes, the smallest
known output stride chooses its tiled axis. A weight read straight from global memory reaches its fragment through one
leading dimension, so when its reduction axis is strided its column is first an axis it is unit-stride along, then the
smallest output stride. Undetermined layouts retain the trailing placement order. Stored schedules retain the same input
and output tensors as the unscheduled Tile so reconstruction makes the same choice. A score contraction inside a chunked
carrier inherits that consumer's placed M axis and uses the stream axis as N. Batch axes may follow the row in the
free-axis order; their position does not change the nested contraction's geometry.

The bilinear form is CANONICAL BY CONSTRUCTION: formation (`tile/_fromloop`) turns every load of a reduce
step over coordinates into a slab operand (a data-dependent gather, a row picked by a loaded index,
stays a statement of its cone: the value it indexes is not an axis) and, when the step is a semiring step — every
accumulated value one `⊗` of two distinct names, all products sharing the `⊗`, and `⊗` distributing over the one
commutative-monoid `⊕` — hoists each product argument the step computes into a zero-axis operand cone, so the lift is
the products alone and `as_contraction()` is a reading of the stored term. Overlapping argument cones become one
multi-result operand edge so shared computation remains single; a step that is not a semiring step (a square `x × x`,
a member no product reads) lifts as it came and reads as a planar fold. `normalize.py` keeps only the tree-wide rule
that needs the whole tree: hash-consing alpha-equal cones back onto one object, so a value the frontend inlined twice
is one edge again.

A term is CLOSED: its values arrive through its operand edges, and the only names its lift reads from outside are the
iteration axes its ancestors bind. That is a fact of construction, not of a rewrite — the lift makes a statement a
term reads into that term's operand — so normalization has no capture to drain, the placement fork offers a cone as a
seam wherever it is closed at the axes of every occurrence, and kernel lowering emits a term's operands ahead of the
statements that read them. A computed operand (the RMSNorm'd, RoPE'd K vector) is materializable once per key rather
than recomputed per query row because it is such a closed cone.

An operand result component NO READER READS is dropped, and the edge's body cut to what its surviving results need.
A reader is a consuming lift or a kernel-boundary store, so a sweep's per-cell projection keeps what its `Write` names
even though no lift binds it. The dead components are rewrite residue: the twisted fusion re-seats a carrier's channels
and mints `_unread<i>` for a slot its reader stopped binding, and an epilogue cone beside it keeps exposing a scale that
was live when it was formed and went dead when the folds fused. Independent planar states narrow their injection,
identity and componentwise combine together. Twisted and observed states remain whole because their components may
be coupled. `Fold.read_components` propagates demand through narrowed lifts and unions every shared term's readers.
Both lowering and placement cuts use that result. Narrowing separately for each reader would emit overlapping
carriers that declare the same accumulator twice. Operands that no retained result or boundary store reads disappear
as well.

An identity projection dissolves into its operand, or flattens its operand list into a consuming projection. A
pass-through can make two occurrences of the same computation compare unequal, and the object sharing below relies
on alpha-equivalent cones converging to one canonical shape. Independent states over different free coordinates
separate; statistics sharing the same coordinates remain together.

Normalization ends by restoring OBJECT SHARING: same-value cones — alpha-equal with identical captures and exposed
result names, so a copy differing only in internal binder spelling still qualifies — collapse onto one Fold object
(the last pass of `Fold.normalized`), so a value fusion inlined into several consumption sites — attention's softmax
statistics, read by the weight cone and by the epilogue — is one node again. This is an invariant, not an
optimization: seam grouping and cut realization key on object identity, so severed sharing silently turns one value
into per-site recompute that no schedule can undo (the class PR #679 measured at three orders of magnitude). A
recompute observed across kernels is therefore ALWAYS a Tile-level sharing or seam-offer defect — fix it here or in
the placement fork; a Loop IR fusion or emission workaround sees one kernel at a time and is the wrong altitude by
construction. Copies that differ in captured axis names cannot share an object and stay with value clustering; copies
that differ in exposed result names stay distinct because unifying them would rename their consumers. A copy that a
term computes inside its own lift has no edge at all: value clustering finds it by the same value forms, and a cut of
the value replaces those statements with a read of its workspace.

The kernel's SHARED output sweep — an axis on every store's sweep path — is promoted into the Tile's free-axis
placement on either of two grounds, and both answer one question: what would the grid replicate. A nested contraction
operand reading the axis is the first — the coordinate is that contraction's output coordinate, so the tiles do that
work per cell whatever the placement says, and a statistic evaluated ahead of the sweep beside them is cheap against
it. Every reduce in the term reading the axis is the second: each cell folds its own, so binding the axis replicates
none of them. A term with NO reduce satisfies that second ground vacuously, and then it promotes only where the
placement launches one block — no free axis, or only static extent-one ones (a decode row) — and whatever it does, its
shared sweep is then the only axis the launch could spread over. Where the placement already has an axis, a bare
elementwise sweep stays a sweep: the kernel materializer distributes exactly that across a worker inventory, and
binding it here would decide for the schedule that measured the alternative
(`cases/reduce/rms-norm-cut-sweep-work.json`, 885.9 us walked in one thread against 4.2 us split across 512). The
complement is what the reduce clause protects: a reduce that does NOT read the axis is the row's statistic, evaluated
once for the whole sweep, and binding the sweep would recompute it per output element, which is why softmax's maximum
and rms-norm's sum of squares keep their loops.

A sibling output nest's axis is never promoted, however many contractions read it: the other nests do not ride it, so
promoting it would evaluate them once per cell — DeepSeek-V4 post4096's residual root holds four sibling nests, and
promoting all seven of their axes made its grid their product, 2^56 cells, which no launch can cover. A contraction
under a sibling nest stays under its sweep loop, where `Fold.lower` places it like any term reading the axis, and the
placement fork cuts it out at its own free coordinates. Promotion expands the enclosing-axis context, so construction
normalizes the Fold tree once more under that final scope; one construction and a reconstruction therefore expose the
same closed operand edges and placement seams. The invariant also applies when a schedule row constructs or reloads an
already-mapped Tile: promotion extends the grid in lockstep with the free axes, so per-cell replication never mistakes
the swept coordinate for an SSA name.

A STATIC UNIT axis binds on neither ground and is promoted anyway: it spreads the launch over one cell, so it
replicates nothing whatever the term does, and it is the geometry a contraction's `(m, n)` pair is read off — sweeping
one drops an elided matrix row and with it the fragment tier.

That rule is `promoted_sweep`, and construction is its one caller, so every kernel takes it, a cut's piece too. Where
a kernel's stores ride axes with no axis in common, nothing promotes and the whole kernel keeps
its one-axis grid, yet each store taken alone may promote its own — the NVFP4 encode, whose packed codes ride the
feature axis and whose block scales ride one sixteenth of it. That is what cutting an output region gains
(`tile/_subroutine.py`). The full-projection cut reads the refusal from the other side: a reduce this rule will
not bind past is one that cut hands its own kernel, after which the piece reads a single stored value and its sweep
binds. And a cut's PRODUCER piece is lifted from its own body like any kernel, so the rule decides its grid: a free
axis per workspace dimension would bind the sweep a row statistic is invariant in and re-fold that statistic once per
output cell.

Root ownership is asked twice, in two shapes, and the answers differ. `refused_roots` names the contraction roots the
binder will not bind together, and the schedule projection refuses a prefix that schedules a second of them (an
output tile, or a cooperative or ILP reduce).
Both the split scheduler's `head` and `kernel_roots` skip slab providers while peeling a projection, as the kernel
binder does. A captured scalar can be the first operand without becoming the kernel's reducing root.
`owns_outputs_it_cannot_bind` asks what the full-projection cut is offered on: every output has one producing branch,
and some branch is not about a single reduce — it reads several, or none. Both are needed. A projection whose outputs
do not partition at all still refuses roots, and a projection the binder found one root in refuses none here yet is
exactly what that cut takes apart. Neither reader changes the binder's own rule.

**Storage-decode factors hoist to the epilogue.** A product argument whose cone is a STORAGE DECODE
(`ElementwiseImpl.decodes` — the trait, never an op-name list) times factors constant along the fold
axis is not left as a computed cone. Formation splits it: the decode is absorbed by the raw slab's storage
dtype, since every consumer converts a bits-carrier element by dtype, and the invariant factors commute out
onto the accumulator: `Sum_k a*(s*w) = s*Sum_k a*w`, the same reassociation category as split-K. A packed 4-bit code
times its block's scale is a decode too. The block's scale varies along the fold axis and stays, the tensor's goes out,
and the fold reads the product in units of `packing.PACKED_UNIT`: f16 holds every such value exactly, so two packed
operands are f16 whatever the model computes in, and one packed operand keeps the type of the product it is in. The
format rounds the product of its two scales to f16 once; that rounding goes away with the scale, so the tile is exact
for the stored numbers and not for the kernel as written. The rule is side-generic, so a W8A8 cell binds BOTH operands raw and composes the two scales into one epilogue
chain; with several channels a shared operand's factor is applied to each accumulator. The epilogue is a
zero-axis term over the fold and the factors' slabs, exposing the accumulator's original name; a bare
decode absorbs with no epilogue at all.

This is what makes quantized weights reach the tensor cores at storage width. Without it the residue is
a computed cone, and a computed cone can feed no native fp8 atom at all — those atoms require a
materialized f8 `a` — so the whole `mma_m16n8k32_*` family becomes unreachable and a W8A16 weight
routes through the smem compute fill instead of the gmem-direct converting fragment load. The decode
gate is deliberate: an ordinary floating-point factor chain keeps its cone, so this never reassociates
arithmetic that was not already a dequantization.

**What the planar fallback costs.** Declining to factor a stat-free cone is not a neutral fallback — it demotes the
cell to a scalar fold, which cost the gemma-4 M=256 post twin **144 ms against a 4.3 ms bound**. A cone-internal load
is `(m, k)`-indexed like the shared operand, so a positional reading rather than a geometric one once bound gemma's
GeGLU combine as `gate @ W` and silently dropped both the gelu and the up projection; on the B side the same positional
reading dropped the fp8 decode cone's scale out of the kernel entirely. Both are silent — the numerics stay plausible
and only the measurement moves. Treat a contraction that canonicalizes to PLANAR as a coverage bug to investigate, not
as a supported slow path.

A node's own canonical forms are formation's (`Fold.__post_init__` orients a bilinear term A-first — two slabs by the
earlier row each reads alone (`a8` before `a10`: loops are numbered), a coordinate the compiler minted such as a key
split's partition sorting by its name without the leading underscore, so a sliced operand keeps its unsliced
orientation; `Lambda` orders its body); `TileOp.__post_init__` applies the tree-wide ones and the legacy
output-sweep-to-free-axis adjustment whenever a contraction operand reads the kernel's shared output sweep. The
contraction may be the root compute node or a later site in the Fold tree; in either case the coordinate belongs in
kernel placement rather than a post-compute output loop.
A specification's `sweep` is the output loop NEST the store rode in the source, as an outermost-first axis path — the
one fact extraction destroys, since a write's index names its coordinates but not the order its loops nested in.
Consecutive output specifications over one path reconstitute one loop nest, sibling sweeps sibling loops, and a
prefix two paths share is one source loop, opened once by the last group carrying it (DeepSeek-V4 post4096's gate
stream nests two write-only sweeps beside the outer store; the softmax pair rides a two-deep write-only nest). The
extraction round-trip gate is byte-identity: a stream is representable only when reconstitution reproduces it exactly.
The lift guarantees that by forming each sweep's per-cell projection as a term of its level before extraction sees the
stream, so an output loop reaches the boundary holding only its stores and nested output loops, at their source
positions. A write whose stored value is captured from the enclosing scope unchanged (`o[j] = acc`, broadcasting an
already-reduced accumulator) needs no term: nothing is evaluated over `j`, and its sweep spec alone binds the axis.

A sweep axis is never bound at kernel scope: the term opens it itself (`Fold.lower` with the sweep left unbound), and
the sweep store follows the term defining its value inside that loop. A non-contraction fold that reads a sweep axis
(attention's `Σ_k P·V` per output column, DeepSeek-V4 post16's per-column sum) is still an operand edge of the
projection: its slabs read the sweep axis, so the placement rule puts its loop inside the sweep loop, while a
sibling evaluated over the grid axes alone stays ahead of it. Sibling loops that store stand in the order of the
kernel's output specifications, which is the order the lifted kernel stores in: a loop that stores a buffer the
kernel keeps stays ahead of the loops that load it. A read is a read wherever it stands: a statement that reads a
fold's edge reads what the edge loads, so a value over a state's last step stays behind the state's stores (a
piece that computes a head's RMS factor from the state it also stores). Two sibling sweeps are two coordinates: a loop that
reuses an enclosing or sibling sweep's name is renamed ahead of the lift, and so is a loop that holds the name of a loop
of another extent anywhere in the kernel (`loops_apart`). Fusion stands the nests of a region side by side, and a loop's
name is its nest's own there; a term reads a coordinate by its name alone, and the axis table holds one extent for it.
Two loops of one extent in two nests keep one name: the coordinate their stores may share. The
kernel binder's serial arm hands the stores to the term the same way, so the emitted kernel places them exactly as
the identity's `loop_body` does; only a projection stream spelled without the term (the peeled root's tail, a cut
piece) still wraps the trailing run reading the axis into one loop. That loop holds the run's statements that read
its axis and their dependence cone with its stores; a sibling's statements in the run, another sweep's or a store
with no sweep, follow the loop instead of nesting inside it. A contraction reading the kernel's shared output sweep
never meets this rule, because post-init promotes that sweep into a real free axis right after normalization; one
reading a sibling nest's axis is placed by it like any other fold.

A fold FED by the body — one whose subtree captures a name a plain body member defines — is likewise never hoisted,
no matter what kind: a projection evaluates its operands before its scalar body, so the capture would read a value
that does not exist yet. The `closed` gate reads only the fold's own lift and cannot see a nested capture; the
composed placement cut builds exactly this shape (the consumer piece's workspace loads and rsqrt chain feed the
retained reduce — DeepSeek-V4 post4096's two-cut piece was the live case, every capture an undefined identifier at
the code generator).

A matrix row that Loop IR elided because its static extent is one remains algebraic information, and the total lift
restores it in TWO ways, and which one applies is decided by what the term can support.

The lift BINDS it (`tile/_row.py`) when an operand has a unit dimension to bind into: the coordinate goes
back into the indices that read it, so the row is an axis an operand carries and not merely one the placement lists.
A contraction that owns no free axis is what asks for it — everything such a term reads it shares with the operand it
multiplies, and a B that moves with its row is no slab per tile (`contracts`), so the family would otherwise fall to
the per-cell tier. A candidate is kept only when the BOUND axis is itself a contraction's left axis; asking merely
whether some contraction gained one accepts a binding that handed the row to the other side, because a contraction
reorients.

Post-init ANNOUNCES it (`_implicit_unit_row`) when the stores prove a leading zero prefix and dense columns. Several
free coordinates may partition the columns into groups; the matrix pair remains the unit row and the last column.
The row is then unbound — no operand reads it — which gives the placement a fragment geometry without giving any contraction
a left axis. That is the weaker statement, and it is the only one available where there is nothing to bind: a matvec
whose A is a bare vector. The binding yields to it, firing only where the placement carries no extent-one free axis.

Post-init places a unit coordinate beside the trailing varying coordinate when every kernel output root is a
contraction with one empty operand role and that same trailing coordinate in the other role. The physical matrix
pair assigns the unit coordinate to the missing role: M for a vector on the left, N for a vector on the right.
This orientation is a placement fact; it never swaps computed operands or their dependency-carrying bodies. The roots
are read through zero-axis output projections, so a multi-channel carrier and independent output roots follow the
same rule. A rank-one projection must have one free
column that every boundary store writes directly or through a dense row-major reshape; a cut piece without explicit
boundary stores also qualifies. With several free axes, an unshared vector qualifies when those axes are exactly the
contraction's nonempty operand role. The earlier coordinates stay as groups, and every grouped or scattered store keeps
its original index. In a per-batch matvec, both operands may instead read the other output coordinates; those shared
coordinates stay on the grid as batch coordinates. B can change between batches because each batch owns an independent
fragment. `contracts` tests the shared coordinates in the placed matrix pair, so B still cannot change across rows
within one fragment. A mapped grid gains the same unit axis beside its trailing column; reconstructing the tile adds
no further axis. This placement-only coordinate changes neither the computation nor its exact identity.

These rules are general: none recognizes a model or operation family.

The placed matrix pair must still separate the operand roles. A grouped matvec may have two free weight axes but
no row axis on its vector. A unit row supplies the missing matrix coordinate while the grouping axes remain batch
coordinates. The unit axis is harmless because only its zero coordinate executes.

Factoring preserves the pure cone's statement order. If a scalar projection between two nested Folds feeds the later
Fold, the earlier Fold and scalar become a nested source projection; both Folds are never flattened ahead of that
scalar. The stored Fold tree therefore lowers to the same dependency order as the canonical Loop IR input.

Scoped lambda equivalence uses that normalized order. It therefore ignores SSA spelling and harmless interleaving
without weakening buffer or axis identity. The emit-side same-score legality query uses this same mechanism rather
than maintaining a second cone canonicalizer.

`lift_kernel` in `pipeline/passes/tile/_row.py` is the total-lift entry, which the pass and every cut piece take. It
calls `_fromloop.lift_loop_op`, which peels the outer free axes, invokes the conversion, separates output
specifications, checks the no-inner-loop invariant, and creates one zero-axis root `Fold` over the lifted cell.

## Algebraic rewrite

`pipeline/passes/tile/lift/020_twisted.py` runs after construction canonicalization and before scheduling. It
tries every twist recipe (`ir/pure/twist.py`) on every reduce that reads a reduce as an operand — the shape the lift
gives a two-pass softmax — and rewrites the tree's operands onto each fold `Fold.fuse` returns, to a fixpoint. Pure
softmax is the arity-two case; SDPA adds expectation components, which join by the same call once the `1/l` factor
constant along the axis has hoisted out of the fold. Two folds fuse where they walk the same range of the axis, and
the carrier keeps it: a causal attention's three reductions all walk the keys at or before the row. The
pass has no operation-family matcher: a recipe clicks by canonical form, or it does not.

The rewrite consumes the canonical Fold tree. It reuses the registered monoid generator, invariant-factor splitting,
and scoped score equivalence both for sibling maximum/additive folds and for the equivalent canonical composition in
which contraction normalization has placed those statistics inside a computed normalized-exponential operand.
Normalization factors remain in the projection epilogue, while a directly loaded expectation value becomes a Fold
operand.

The fused fold stores its contribution in STABLE coordinates — the carrier's own state space. Its `lift` is the
recipe's authored injection at the singleton, where the pivot IS the score and softmax's `exp(s)·v` has already
simplified to `v`; its `init` is that carrier's seed; and the recipe, bound to this term's roles, is its `twist`. So
softmax's carrier spells `(score, 1, value)` and no term anywhere holds an `exp` of an unshifted score. The stable ⊕
(`Fold.combine`) derives from the recipe, and `Fold.injected` is the lift itself: the term stores what the step folds.

The base monoid rides beside it as a HELPER — `base` is its componentwise ⊕, and ψ comes from the recipe. `Fold.based`
is the reading they exist for: `psi_inv` applied to the stored lift, restoring `(s, exp s, exp(s)·v)` so a matcher can
see the expectation channel as a bare product. Bilinearity lives in base coordinates and nowhere else, because ψ
divides the product away at the singleton. That reading is RECOGNITION ONLY — the base form denotes `Sum exp(score)`
and overflows — so `bilinear_channels` and `as_contraction` ask for it and nothing emits it. ψ⁻¹ is written over the
recipe's full carrier and is restricted to the channels a term actually holds, since a half-fused carrier is the
ordinary case during the rewrite's own fixpoint.

Nothing is minted to make that reading work. A is what `operands[0]` SUPPLIES, not what it exposes: the left factor
may be a component of that edge or a value derived from those components, A's free coordinates, and kernel-uniform
values. A coordinate mask over A preserves the contraction; dependence on a coordinate exclusive to B does not.

### One reading for "a tier folds this whole"

`TileOp.contracts` — `Fold.tiles_whole` plus the one-slab-per-tile reading of the coordinates the pair shares —
decides whether a node is a TILE site, which schedule domain it takes, what transport catalog its edges get, and
whether it holds a fragment at a seam (`contraction_facts` is populated for exactly those sites); `tiles_whole` alone
decides whether a root has a chain. A B slab that changes with the row it is contracted against folds whole and is
still no tile site: an mma B fragment is one `B[k, n]` for every row, and a catalog read off `tiles_whole` alone
placed such a site on the grid's trailing pair and emitted B's address with the unsplit row axis. Two shapes fold
whole. A PLANAR carrier qualifies when every carried state is a bilinear channel — the tile's accumulators ARE the
carrier. A TWISTED one qualifies through `Fold.chunked`: the recipe names a pattern for
every state past the pivot, supplies `advance` / `scale` (the stable ⊕ at an open channel count, which is what a
per-chunk merge needs), and leaves exactly one bilinear channel, so every other state rides as a per-row scalar and
the one accumulator is the expectation. Neither reading mentions attention or softmax: a recipe that folded nothing
but products passes the first, and one shaped like softmax passes the second.

A carrier that qualifies as NEITHER, because its channels multiply different operand pairs, is not a tile site and
does not stay one term: normalization hands it back as one fold per state under a projection re-exposing the state
tuple (`Fold.per_state`). Two matmuls loop fusion put in one nest fold whole one at a time and not together — a tile
holds one A fragment against a B slab per channel — and the mma tier the pair is refused is the one each of them
alone already has. An independent bilinear state can also separate from a plain reduction on the same coordinates.
The fused shared-A form and a carrier of plain statistics on one domain stay whole.

## Kernel identity

Every "are these two kernels the same?" question is answered by ONE function — `Op.identity_key` (`ir/base.py`), a
lattice over the canonical Loop-IR body with one flag per additional fact (`with_io`, `with_knobs`). `TileOp`'s
contribution is `loop_body` — the complete schedule-free Loop-IR body the kernel executes, derived from the term: the
closed program `Fold.lower` spells with nothing bound and the boundary stores handed in, where the term binds every free
coordinate with its own loops and places each store after the term defining its value, so the extents, the store program
and a cut child's typed seam `Load` are all in the body and the source nest's spelling of its parallel loops
(`place.free`) never reaches it — and the private `_body_identity` override that digests it. There is no separate term
hasher: a term has no key of its own, and the `TileOp` keys on the term's lowered body (the term is pure algebra). The
named lattice points are spelled at call sites: the deploy identity (`with_io=True` — the durable join key) and the
variant key (`with_io=True, with_knobs=True` — the search tree and measurement stores). There is no schedule-space key
on the interface: the enumeration's `pool_id` stamp is minted at its one site in `tile/schedule/040_schedule` (the
variant key + hints + pins + sample identity) — a stamp for the greedy decision memo and the budgeted descent seed, not
a cache key: nothing stores pools.

Identity has one flavor: `identity_key` names the exact kernel. Measured evidence joins a kernel by that exact identity
with its io (`wire.kernel_identity`, the identity of the tile its schedule fork was offered). A kernel the store has no
row of is asked for by its key, which finds it in another spelling (`pipeline/ARCHITECTURE.md`).

The design lesson the interface encodes: a fact a schedule reads must be in the body or the typed
buffer roles, never re-derived beside a caller. The pool digest once shipped without per-axis extents,
so two matmuls with transposed M/N — equal terms, equal `S_ext_*` summaries — shared one pool
entry over spaces of 57442 and 8280 candidates; buffer shapes and the output specifications were
once missing too, so a `(128, 128)` output and a `(4, 32, 128)` one over the same iteration space
collided — the split form spells its coordinate as a dim pair the fragment store can address only
under a divisibility rule, and a golden measured on the flat kernel joined a kernel that could not
realize its row. Both facts now live in the completed loop body and its typed buffer roles.

Static extent products used as structural features saturate at the largest finite float. Feature extraction therefore
stays bounded even for a deeply nested symbolic-model fixture whose exact integer product is too large to convert,
while retaining exact values throughout the ordinary extent range.

## TileOp and scheduling

`TileOp` owns facts deliberately excluded from the Fold tree: placement, an accepted `Schedule`, its separate
materialization, knobs, and output specifications. The semantic schedule contains choices only;
site-indexed placed tile geometry and resolved transport sizes are lowering facts and cannot enter a row identity.
`ops.Sched` is a read-only lowering view over those typed fields. There is no keyed slice map, per-node schedule
field, compatibility adapter, alias codec, or dual reader.

A scheduled `TileOp` must carry both its schedule and materialization, and the materialization validates itself
against the schedule. A classic materialization contains exactly the contraction sites whose accepted tiles require
placed geometry and exactly the edges whose accepted transport is non-direct. Every placed tile must equal the
geometry derived from the structural placement and its axis-free choice; every resolved stage must retain its edge's
choice. Construction rejects missing, extra, mismatched, or partly attached facts.

`ir/schedule/classic/` owns the semantic contract for the ordinary grid/CTA/warp/thread/register schedule:

- `ClassicScheduleContext` composes the unscheduled `TileOp` and its target. The `TileOp` itself is the site index:
  one stable integer id per Fold identity, one distinct `(consumer id, operand position)` tuple per edge (including
  multiple uses of one producer), each site's view, and each contraction's `ContractionFacts`.
- Reusable schedule views classify one Fold without target input. A contraction records consumer-relative operand
  positions; it does not mint alternate nodes or edge identities. The derivations memoize on the Fold ROOT, so every
  `TileOp` over one term shares them; the `TileOp` properties are accessors, not a second cache.
- `path.sites` is a reading of that same walk, adding the departures that reach each site,
  `(kind departed, operand taken)` per hop. Those departures and the kind arrived at are the route a schedule key names
  the site by where its family has several. The codec owns spelling, resolution and ambiguity, not traversal. A
  placement key names no node: a seam is a subroutine of the kernel's outlined body, spelled by the key of its value
  (`PLACE@v_<12 hex>`), or by its own name where the value has no key (`PLACE@s_<12 hex>`).
- `KernelSchedule`, `ProjectionSchedule` / `ReductionSchedule`, and `EdgeSchedule` contain choices only. They do not
  cache paths, classifications, shapes, placed geometry, resolved shared-memory sizes, or codec spellings.
- `ClassicScheduleContext` derives local support after selecting a node and its incident edges. `extend` composes it
  through worker inventory, physical-axis and fragment agreements, then composes the kernel factor through target
  limits, raster eligibility, and restriction. It returns a new immutable context or raises `ScheduleRefused`; a
  terminal context contains the generic typed `Schedule`.
- The production walk keeps its catalogs private. Every leaf is accepted by the context before search can observe it;
  an encoded dictionary is never a semantic leaf.
- Kernel, node, and edge domains are projected independently. Enumeration is the compatible subset of their Cartesian
  product, so changing traversal order may change work but can never change membership. The compatibility relations
  are the kernel binder's own facts read at the offer — worker inventory, physical-axis geometry, fragment seams, and
  root ownership (a projection whose outputs do not partition by root carries at most one scheduled root) — so a
  row the binder would refuse is never enumerated.
- `ClassicScheduleCodec` is the sole wire boundary. Kernel keys are bare `WORK` / `RASTER`. A node family is bare when
  it has one applicable site and carries the site's name only when ambiguous. `STAGE` is
  one value per consumer node, and one more at the state's content (`STAGE@s_<hex>`) for the storage of a carried
  state, and
  follows the same rule; register storage spells its geometry as the `TILE` of that route. A site with one legal value
  spells no key (`ir/schedule/ARCHITECTURE.md`). Decode requires the full key set of the sites with more than one value
  and rejects aliases, missing direct values, unknown keys, and semantically refused schedules.

Structural choices are deliberately outside this algebra. A cut or split changes the kernel set first; every fresh
kernel then constructs a fresh problem and fresh sites. Search ranks encoded accepted leaves and materialization
consumes the typed schedule, so neither layer defines schedule membership.

The single `tile/cut/030_cut` pass reaches a fixpoint over kernel-set alternatives before scheduling: placement,
transposed-constant layout, then cross-CTA reduction splitting. `PLACE` names a subroutine of the kernel's outlined
body — the kernel's body with each reduction it reads once made a subroutine too, so every seam is a call — or one of
its output regions. The fused sibling keeps the kernel whole; a cut sibling rewrites the outlined body before the lift:
one piece computes the subroutine and writes it to a workspace over its parameters, and every call of it becomes an
ordinary `Load`. Producer and consumer are fresh unmapped `TileOp`s, each lifted from its own body. Unpinned cuts
re-enter placement before scheduling; any pinned cut carries the consumed placement decision on both pieces and
proceeds to reduction splitting. The rule neither recognizes operation families nor filters legal cuts by
profitability.

`LAYOUT@weight` offers the folded transpose and the constant's source storage when every read of that weight has two
indices. The source arm replaces the constant input and reverses those load indices, then forms a fresh kernel; a
group of weights with equal reads can change together. The folded arm records that its layout was decided, so the
fixpoint moves on. The source arm's fresh identity gets its own measured schedule row, and the route records which
layout produced it. Neither choice changes the maximal Fold region.

A kernel carries no pins of its own. Pins live in the environment (the hand-pin path), and a measured row reaches a
kernel only as evidence at its forks: every piece a cut or split mints, and every source-layout variant, is a
brand-new kernel that inherits nothing
from the kernel it replaced and is decided from the rows of its own identity.

A computed edge injected into a twisted expectation is already the operand of the derived contraction that appears
when placement materializes it. Its workspace therefore uses the consumer's public store dtype, not the producer's
f32 reduction-carrier dtype; otherwise the materialized B slab would make every f16 tensor-core atom ineligible.

The operand cones of a block-scaled packed pair are the one exception: they are not seams. That reading is a property
of the cone, and it is what the packed-pair cell binds on — its codes and its block scale are already loads, and the
cone only decodes them, so materializing it stores the decoded values and leaves the consumer with neither. Nothing
reaches memory that was not there before, and every occurrence the seam stands for loses the cell. The contraction's
own seam stays offered, which is the cut that gives a piece the output-axis pair a fragment needs.

Scheduling sees only the rewritten stored Fold tree. Every Fold has one node site; the scheduler does not suppress a
child because its parent may realize it. A derived unit-axis
contraction inherits its enclosing Fold's reduction domain through the parent/child scheduling interface, while its
output tile remains at the child site. Local catalogs compose lazily through one worker inventory and equal geometry
on any shared physical axes. The same rule combines independent roots, including roots whose algebraic M/N readings
reverse the same physical axes. A shape with no legal row remains unmapped, and scheduling never replaces or
annotates the Fold tree.

A consumer holding a node learns its own address through `Sched.site_of` — one identity-keyed lookup against the
problem's site index. A family outside that node's schedule sum reads as "family doesn't apply"; a node outside the
problem raises `UnknownSiteError`. An identity miss is never the silent direct path.
