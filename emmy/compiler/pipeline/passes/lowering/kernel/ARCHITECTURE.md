# Kernel lowering — `TileOp` → `KernelOp`

This stage turns a scheduled `TileOp` into a `KernelOp` (a thread-bound CUDA-IR body), then runs a short chain of
Kernel-IR peepholes over it. It is two passes. `lowering/materialize` holds the rules that can splice: `010_materialize`
(a kernel whose ports nothing reads leaves it through a fragment that drops them) and `030_stamp_types`. A splice restarts its pass's scan, and every rule after it would visit each kernel again, a rewrite that
skipped a kernel early then rewriting the body a later rule left. `lowering/kernel` holds the rewrites, and no rule
splices there, so its scan runs once: each rule visits each kernel once, in order. The CUDA lowering (`lowering/cuda`) compiles the `KernelOp` to PTX afterwards, after one
rule of its own: `007_decode_grid` turns the `Tile` into a `Grid` whose axes hold their decode as
expressions over `thread_idx.x` and `block_idx.x` (`decode_tile`), its tail guard a `Cond` where the launch does not
cover the cells exactly. The `Grid` states its launch's ranges of the built-ins, so the optimization the op takes at
construction reads a block axis off `blockIdx.x` alone and a thread axis off `threadIdx.x` alone, and an emitter has
no decode of its own to spell. A thread's lane and warp are decoded the same way: a body that reads `lane` or `warp`
(the cross-warp combine does) gets a `Let` of each at the top of the `Grid`, `thread_idx.x % 32` and `thread_idx.x /
32`, so they are values under the launch's ranges and no emitter declares them. The rule runs after the ones that
read the `Tile` (the kernel cache, the zero-init delegation), so `--ir kernel` and the diagnostics see the `Tile`.

`008_flat_indices` follows it: every `Load`, `Write` and `CpAsyncCopy` takes one flat element index into its buffer
(`address.flat_index`: row-major over the buffer's shape, symbolic sizes included, each coordinate widened to 64 bits
where the buffer can pass the 32-bit range), and a `FlatIndex` a staging pass left in a value becomes that arithmetic
too. The body's optimization then simplifies the index under the ranges in scope, so `(128 * a0_b + 64 * a0_u) * 132
+ a2` reaches the code generator as `16896 * a0_b + 8448 * a0_u + a2`, which takes it as given. The pass
stands here, past every kernel pass, for two reasons. The kernel passes read the coordinates: the vector passes prove
alignment over them and the staging passes tile them. And which buffers are paged is a fact of the graph, which a
kernel taken from the kernel cache does not know: an access of a paged buffer keeps one index per dimension, since
its index along the paged axis picks the page, and so does whatever else its dimensions define — a
`Write` under a Volta slab layout, the shared-memory side of a `CpAsyncCopy` that carries a lane offset, the fragment
statements (`LdmatrixLoad`, `FragmentLoad`, `BlockScaleLoad`, a `FragmentApply`'s gathered operand, `RegStore` and
the loads of its epilogue) and `TmaLoad`. `010_lower_kernelop` then checks the body (`check_input`): typed in full,
one flat index per access outside those, no loop asking for unrolling, and every fragment statement naming a row of
the lane-to-element table.

The PTX compiler then computes every index division and remainder by a constant over a non-negative dividend as a
shift, a mask or a multiply-high: the Kernel IR keeps `/` and `%`, which the simplifier reads.

## `010_materialize` — bind the schedule to threads (and expand the contraction)

`010_materialize` is a thin wrapper: after the split-survivor assert it makes **one** call to
`_factor.factorize(tile, root)`, the entry to the recursive emitter, and builds the `KernelOp` from the finished body.
Operand cones splice INDEPENDENTLY, so two sibling cones reading one shared broadcast constant
each carry their own copy of its `buf[0]` `Load`, under the same SSA name and at the same address, and a cone that
derives a value from one carries its own copy of the `Assign`. The body's optimization (below) is what makes that one
declaration: a name bound twice reads lexically, the two bindings are one value, and the value is held once. A name
bound to two DIFFERENT values keeps both, under two names.

When a projection recomputes only some outputs of an already bound reduction, its smaller loop is a distinct
statement. Its exported accumulators receive distinct names through the same positional renaming used for other
rebound values. Whole-loop equality alone cannot detect this partial overlap.

The finished body then answers the complementary question, `_unbound_names`: does it read anything its launch never
supplies? A well-formed kernel reads its own buffers, the symbolic extents passed beside them and the thread
coordinates the grid decode binds (`lane` / `warp`), and nothing else — every other name is bound by a statement or
an enclosing axis, which is what `free_names` subtracts. What survives is a value some emission referred to under a spelling nothing defines: a
per-cell rename whose shared coordinates missed an axis, a staged fill whose σ left a tile axis free, a workspace read
a boundary store was not re-spelled for. Each of those used to surface as an undefined identifier deep in a
generated kernel, charged to whichever candidate the bench happened to be running. Asserting it
here names the kernel and the value instead, in the pass that built them.

The reverse fault is an output the kernel declares and no statement writes: a store the emission lost (a scatter fused
beside a store over another sweep). Nothing downstream notices — the kernel compiles and leaves the buffer unwritten —
so the materializer declines the row as a rejecting skip, like `UnbindableProjection`. The greedy retry moves to the
next row, and when no row keeps the store, the `LoweringError` names the kernel and the output. A register
materialization returns before this check: its state port has no store by design, and `_drop_private_ports` removes it.

For a register materialization, `010_materialize` calls `resident_walk` (`_registers.py`) instead of `factorize`: it
emits the term of one step (`_row.one_step` of the kernel the row realizes) as register fragments. The ordered axis becomes a `Loop` inside the CTA,
enclosed by FP32 state declarations. Equal fragment
expressions share results. The schedule proves row ownership before lowering; the emitter uses the atom's
geometry with existing `FragmentApply`, `MmaSyncPtx`, `FragmentPromote`, and `RegStore` nodes. `FragmentRepack`
supplies C→A and C→B conversion, with every warp lane participating. Loads clamp padded coordinates, stores guard
them, and partial operands are zero-masked before MMA. Loads and packs stay beside their consuming MMA to limit
register lifetimes. Materialized B operands reuse `FragmentLoad` and its address analysis when they have unit
stride; computed or strided operands use C-fragment gather and repack. FP16 promotion is shared with classic
schedules, and Volta repacking shuffles packed FP16 pairs to reduce the shuffle count.

The materializer removes the private global carry port with a graph splice, preserving the schedule and source
attribution. External state readers retain a stored output. All output evaluation precedes carry updates. The
resulting kernel has no serial launch axis; the classic path below retains ordered launches.

`factorize` builds the ambient `Ctx` and dispatches `tile.op` through `_factorize`, which peels projecting zero-axis
`Fold`s and binds each leaf via the ONE root-binding pipeline (`_factor._bind`) — its form is read off the node's
SCHEDULE (which axes are tiled), never a kernel kind, and
it seals through the one `grid_tile` finalizer (the article's "schedule separate from combine" thesis — the op tree +
`ir/tile` `Fold.lower` are shared across kinds; only the partition changes). Its arms are points of one
`(output-tiling) × (reduce-folding)` space:

- **OUTPUT-tiled** (a contraction — warp / register tile) — a `Fold` whose canonical algebra has a bilinear reading.
  Tile canonicalization establishes this shape before scheduling. When it is present,
  `_bind` only **synthesizes its bare grid-`Write`** (needs `root.output`, so it can't ride the node) and
  **expands** it through the shared tiling layer (below); the leaf type selects the codegen
  (mma / scalar). A contraction without an applicable output tile takes the ordinary Fold path. The schedule only
  places the algebra and declines with `LoweringError` when there is no `(m, n)` grid pair to place onto. The pair it
  binds is not always the grid's trailing two — merged sibling linears carry two output widths on one grid — so every
  grid axis the pair leaves unbound rides `lead_axes`, and nothing may read the grid's shape for that answer.
- **REDUCE-tiled** (`_tile_reduce_axis`, a `PLANAR` / `TWISTED` reduce — or a non-output-tiled `CONTRACTION` — whose
  `Reduce` cooperates / register-folds) — the reduce axis is tiled instead: `coop` lanes across the CTA's threads
  (its unit level) and `reg` ILP chains across per-thread accumulators (its register level), then a REG-tree fold, the
  cross-thread combine (`emit_combine`), and the projection. It reads the reduce straight off the `Fold` node (no
  `lower`-then-refind) and takes its per-cell body from the term (`Fold.lower`); the output stays one cell per
  thread (the 1×1 `atomize`, the grid riding `lead_axes` untiled).
- **Degenerate** — nothing tiled: one thread per output cell (`op.lower()` + an output-store glue).

### One emitter: the term's lowering

A transposed cooperative reduction derives its output grid and reduction partition from the schedule's output lane
count. `coop-t` uses 32 output lanes; `coop-t/n8` uses eight. The shared-memory combine groups by that same count, and
the last output block clamps reads and guards stores when the extent does not divide into complete output groups.
Serial providers are evaluated under each output lane's coordinates. A transposed root cannot share its band with a
partitioned provider. Demand predicates independent of the output lane may guard the entire collective; lane-varying
predicates never bypass its barriers. The shared-memory tree retains the ordinary band's reduction order.

An observed root uses a warp prefix scan when its schedule cooperates. Each lane injects one consecutive value,
shuffle-up rounds retain the inclusive prefixes, and the previous group's final state is merged before the observer
writes. Padded lanes inject the monoid identity and discard their stores. The last lane broadcasts the group's state
before the next chunk. Provider chains and register partials retain the serial scan.

One recursion binds, and nothing walks the tree for statements. The **root** recursion `_factorize(op, ctx, tail,
out_val)` binds a node to the grid: a zero-axis `Fold` recurses through its operand roots (projection → `tail`), and
each leaf binds via the one `_bind` pipeline. The per-cell Loop IR of any node — the degenerate fold's whole body, the
reduce binder's loop, a sibling operand emitted ahead of the root — is `Fold.lower()`, the term's ONE lowering
spelling, so a **nested** contraction (a composed fold's inner contraction) is reached as a node of that term and a
scalar-nested (block=1) body is byte-identical to what identity digests. `Ctx` is the ambient cell environment (the
grid axes, operand `inputs`, `stage`, output buffer); `Handle` (`_wire`) is the produced value a parent wires to,
`name` + `residence` (a scalar register value). The **tensor-core seam** is the view arm in `_bind` — an
output-warp-tiled contraction (an mma `Tile`) emits through the register-tile pipeline + the accumulator→operand
fragment recast there, where the rebuild extends `Handle` with the mma fragment descriptor `(mma_role, shape, dtype)`
and `Ctx` grows the warp binding + the inbound `wires`.

A cut's workspace reaches the reading term as a slab operand and lowers like any other, so cut and fused trees use
the same parent emission path.

The output-tiled arm travels as **`(node, tile)`** — the stored `Fold` (bilinear reading) and its PLACED `Tile`
slice. There is no fused view object in `_bind` / `_atom`: `_factor._bind` dispatches on "`op.as_contraction()` with
a TILE slice over a grid with an `(m, n)` pair" and threads the two on; the slice arrives ALREADY PLACED from
`Sched.tile_of`, which binds the caller's `(m, n)` through `Tile.at`. It is
binding-driven for both atoms, with **no per-atom subclass**, and cleanly
splits the **placement/schedule the slice owns** (its `axes` and the `Side`
geometry derived from them — the tiled CELL and nothing outside it, so the kernel's leading batch axes stay the
grid's fact and reach the per-cell rename from `_factor` as its own `lead`) from the **algebra the node owns** (what to
contract: the reduce `axis`, the shared `a` operand edge plus the product `channels` `(b_i, acc_i)` — every edge a gmem
`Load` (materialized) or the computed node itself, stored inline (the fused cone); a projection is NEVER a contraction
field, its one home is the wrapping zero-axis `Fold.lift`. The edges share ONE type. Canonicalization places the
argument shared across channels in `a`; `Sched.tile_of` then orients algebraic M toward the physical output axis that
edge references and N toward the other axis. Either side may be computed and use the synchronous compute fill)
from the **schedule** (the `Tile` slice carrying the leaf `atom` — a tensor-core `AtomKind` / the scalar
`ScalarAtom`, `ir/atom.py` — plus the unit/register widths + K-chunk). The per-CTA geometry (the `(m, n)` `Side` pair —
tile width / mask / block+unit var names — plus `launch_threads`) is **derived on the slice**, from its widths × its
own `axes` (`@property`). Keeping the schedule a single swappable
slice is what lets the same operand/`acc` params be tiled by a *different* `Tile`.

A symbolic / non-divisible tail is **clamp-to-identity** (the masked overhang folds a no-op or guards its store); the
dynamic-grid tier ceil-divides the launch and threads the runtime extent as an `int seq_len` arg. A plain fold's
overhang folds each accumulation's identity. A softmax carrier's clamps the score to its pivot's identity, which its
monoid absorbs. Welford's counts every element it reads and absorbs none, so its overhang is masked as a plain fold's.

### The one factorizer

Both binding arms refuse a row that selects what they would drop. The serial arm lowers its whole subtree per cell,
so it refuses a contraction tile anywhere in it, its root's included. The output-tiled arm evaluates its cone per cell
in the fill, so it refuses a tile below its root except the chunked carrier's score, which the tensor-core tier folds.
Either arm refuses a `STAGE` below its root, since only the root's transport is read. The schedule offer applies the
same rules (`TileOp.nested_tiles`), so an enumerated row should not reach these refusals, and a pin that names such a
tile is refused at the offer with the rule's reason. The binder keeps the checks for the cases the offer does not
see: a root whose row tiles it but that still lowers serially here (its tile has no placed `(m, n)` axes, or the grid
has fewer than two axes), a `TILE` at that root itself, and a root the binder peels to under that schedule that
differs from the one `ops.kernel_roots` reads from the term. The greedy's rejected-row path then retries another
schedule.

`_factor.factorize(tile, root)` is the **entry** every `TileOp` root lowers through: it builds the ambient `Ctx` and
binds a wholly serial tree directly, so shared carriers are lowered together. A schedule that tiles an output or
partitions a reduction dispatches into `_factorize(op, ctx, tail, out_val)`. `_factorize` walks the node tree — a
zero-axis `Fold` with an operand recurses (its projection body and sibling operands lower into the `tail`, where a
sibling that reads a tiled root's result reads the cell's), and each leaf binds to the grid via the **ONE**
root-binding pipeline, `_bind` — a single pipeline that reads WHICH AXES the schedule tiles off the node
and seals through the one `grid_tile` finalizer. A tiled contraction tiles its OUTPUT `(m, n)` axes (register / warp
cells; the reduce K serial per cell); a cooperating `Fold` tiles its REDUCE axis instead (`_tile_reduce_axis` —
BLOCK `coop` lanes at the unit level, REG `reg` ILP chains at the register level, the algebra merge — the fold's
own `merge` — closing the fold; a lane loop whose per-lane trip count is short unrolls, so its loads are in flight
together rather than one global-load latency per trip, and the cross-warp combine folds the per-warp partials with
warp 0's butterfly behind one barrier),
its per-cell reduce loop taken from the node's own lowering; an UNTILED root whose cones close over other reduces
(its CHAIN MEMBERS, `ops.chain_members`: reached through zero-axis operand edges and the axis-invariant reduce
operands members hoist ahead of their loops) binds through the chain arm (`_factor._bind`) when a member
carries a partition — a contraction reaches this arm too whenever nothing tiles its output, which is where a fused
norm-linear's own row statistic stops being evaluated once per thread — every partitioned member's hoisted loop and
the root's own stride around ONE lane axis in body order, the segments between them per cell on every lane, and a
transposed root accepts serial providers but cannot share a band with a partitioned member. Each ILP copy suffixes
only its per-copy SSA temps
(`__r{r}`)
— the shared iteration coordinates, **including any nested contraction's own reduce-axis var** (whose `for`
declaration `copy_cell` does not rename), stay shared, so each copy re-declares its own nested
loop under the one name, while a name the replicated TAIL defines that is spelled like one of the term's carried
states is renamed apart first (`_unshadowed`): both would take the same cell suffix and land on that cell's
accumulator, two declarations of one name in one scope, and a tail that recomputes the carrier's own fold has
exactly that shape (a cone that reads one fold through two edges lowers it twice as EQUAL statements instead, which
`Body.coalesce` keeps the first while assembling the lowering and the seam, before any replication);
anything else tiles nothing and folds one thread per
output cell (the degenerate `op.lower()` + `with_store`) — except a kernel whose ONLY work is a free output sweep,
which distributes that sweep across its `WORK` threads through the same `_lane_close` a cooperating reduce uses for
its projection: each lane owns a strided slice and writes its own cells, so there is no combine and no store guard.
Whatever tier shares a kernel's statements out over the threads of a block, a statement that reads a buffer of the
kernel's own in global memory that an earlier one wrote reads cells other threads wrote, so materialize puts a
`Sync` ahead of it (`with_barriers`, the rule the one-cell spread uses): a kernel that runs a recurrence may store
its state in one sweep and load it in the next. Which buffers those are is one count over the Kernel IR
(`_siblings.own_buffers`), which the Sync cleanup, the shared-memory storage and the launch's live ranges read too.
The rule fences the statements at the top of the tile, and inside a loop whose rounds run in order (`in_order`). Every
thread runs every round of such a loop, the loops inside it are shared out, and a barrier ends each round. Two loops
are such: the steps of a state, and a loop around those steps where a round loads the state at a position another
round stored and the lift could not move the loop inside the steps (a value the loop defines beside the steps and
reads after them, or a step that reads its state two steps back). No such loop is an axis of the grid: the lift's peel
reads the same rule, since the blocks of a grid run at once and nothing orders them. A store and a load of one buffer
inside any other statement are the tier's own to order, and so are the barriers of a shared-memory slab.
That third path is what a placement cut needs — it leaves the reduction in one piece and a bare elementwise map in
the other, and without it that map runs one thread per row with the sweep serial inside (an RTX 5090 measured 885.9
us against 4.2 us for the same kernel once the sweep is distributed). There is **no** separate "scalar tier"
branch, and no per-kind emitter: which axis is tiled is schedule data, not a kernel identity. The projection sink and the store value
(`out_val`, the root node's produced `Handle`) are threaded down the recursion, so `with_store` is node-agnostic. The
kernel-boundary `TileOp.output_specs` are reconstituted at the zero-axis Fold peel — an output-tiled root's region
being its epilogue term over it —
(a STREAMED store — one whose values are an observed fold's observer results — rides the recursion down to the leaf
instead and splices into the reduce loop after the observer stmts), so everything below the peel — the sinks,
cooperative loop distribution, and split realizers — consumes the identical statement stream that entered total
lift. An output sweep whose axis the peeled root's cone reads cannot wrap at the peel (the root binds outside the
projection, so no wrap position encloses it): the serial fold binds the projection UNPEELED so the sweep loop wraps
operand and projection together, and a cooperative / ILP row — whose lanes the sweep would be distributed across —
declines via `UnbindableProjection` (`RuleSkipped(reject=True)` at the pass boundary; the greedy retries the next
row). The other `UnbindableProjection` — a multi-root binding of a projection whose outputs do not partition by root
(`ops.projection_regions`) — is a term fact the schedule context reads at the offer, so no enumerated row schedules a
second root there and the decline is a bug, not a retry.

A tile over a sweep, a contraction whose output rides a sweep the grid does not bind (`Sched.swept`), takes the same four tiling levels and
the same `grid_tile` as the tiled arm (`_tiled_cell`), inside the scalar lowering of its kernel (`_swept_tiles`). The
block level is walked by loops of the block and the thread axes are read off the thread's position in the sweep's lane,
the threads past the tile idle while it runs (a tile that stages its operands needs every thread at its barriers, so
it takes the block's whole WORK). The tile stands where the scalar lowering placed its region's sweep, inside the loop
whose rounds run in order, so the barriers `with_barriers` places between the rounds' statements fence it like any other. A sweep loop
the region shares with other outputs is split into runs of its body in order, the tile's run and a run of each other
part: sweep iterations are independent, so each run keeps only its own stores and what they read. A sweep beside the
tile's own two that the lane shares out over the threads (two heads in a block) is walked in order for the tile, since
its cells are those threads. Each tile's fragments and slabs take names of their own, so two tiles in one kernel share none,
its slabs declared ahead of the loops that walk it.
The
recursion, the binder, the reduce-axis tiling, and the shared-row staging apply live in `_factor.py`; the four tiling
levels every tier seals through are `_tiling.py`, which knows a `Side` pair, integer counts and three callables — no
node kinds, no algebra, no `Ctx`. That is the decide/realize seam: the tile schedule picks the plan, `_tiling` is
where a plan becomes bound `Axis` objects. **There is no
kind-specific path — no attention special case.** SDPA lowers as ordinary contraction-shaped `Fold`s plus the
online-softmax `TWISTED` reduce, each factorizing through this one recursion like any other contraction or monoid
fold — **never** a bespoke emitter, which would be a divergent codegen path the mandate forbids. A zero-axis projection
may contain several independent tiled roots. Their projection cones are disjoint, so each root uses `_bind` unchanged;
the resulting regions merge only when their physical grid axes and worker inventories agree. Fragment names carry a
root-local prefix, while identical shared-memory declarations are reused between the sequential regions.

When the scheduler tiles contractions directly inside an exp-family Fold, `_bind` applies only the distributive
codegen reading needed by the existing contraction factorization. With two children, the first supplies score
fragments and the normalized weight becomes the computed A edge of the second. With only the derived expectation
child, the enclosing Fold supplies the materialized score and its sweep axis becomes the contraction K. The stored
Fold tree is unchanged, and `reduce_codegen` plus the generic contraction or Fold sink remain the one MMA realization
path for ordinary contractions, SDPA, and softmax followed by a value contraction.

**The contraction factorization — two atoms.** `_bind`'s output-tiled arm is atom-generic — there is no per-atom
variant, and **no per-atom geometry object**. It expands any contraction-shaped `Fold` by tiling a **leaf atom**
four ways through
the tiling layer (**`_tiling.py`**):
`grid_tile(unit_tile(register_tile(atomize(...))))` — **GRID** block / **UNIT** / **REGISTER** / **ATOM**. The tiling
geometry (the `(m, n)` `Side` pair — `tile` / `mask` / `block` / `unit` per axis — plus `block_threads` / `lanes`) is
**derived on the contraction reading** (`@property`, from the `tile` schedule × the output axes); the two sides
thread through the tiling levels + the codegen callables as one `(m, n)` pair. `factorize` reads it straight off `c`
and hands
`grid_tile` the codegen in two halves: `_atom.reduce_codegen` — the reusable, **sink-agnostic** `(state_decls,
reduce_region)` (operand fragments + the K-loop) — and a per-cell **sink** `store`. The
default is the matmul `_atom.store_sink`; `factorize(c, store=…)` swaps it. The K-loop itself is **one driver** on the
strategy base (`_AtomOps.reduce`), deciding nothing: the **scheduler-resolved** `Stage` picks its form — gmem-direct
(`None`) through the shared `_contract_kloop` `read → ⊗ → fold` spine, or staged through the shared `_staged`
fill→drain skeleton — and the atom contributes only leaves, never a loop. The same resolved stage reaches the default
sink so a paired Volta operand layout and its accumulator map remain one coupled lowering choice. Per-atom diff:

- **mma** (`_MmaOps`) — atom `(16, 8, 16)`, `lanes == 32`. The UNIT is a **warp**; its leaves emit `RegFragment` /
  a fragment load (`LdmatrixLoad` for a staged 16-bit slab, else `FragmentLoad`) / `MmaSyncPtx` / `RegStore` and
  leave the atom-lane offset to the PTX compiler, which expands each fragment per lane. `RegStore` derives both
  algebraic M/N strides from the full physical output address, including composite coordinate coefficients:
  contiguous N keeps packed stores, while a reversed physical orientation
  uses scalar strided stores. On Volta, each adjacent accumulator pair stays packed under an M-only tail guard; an N
  guard still splits the pair. Complete paired Volta tiles derive the interleaved 32×32 accumulator map that matches
  their operand layouts. A multi-channel root partitions its projection by output dependence and emits one store sink
  per output.
- **scalar** (`_ScalarOps`) — atom `(1, 1, 1)`, `lanes == 1`. The UNIT is a **single thread** (so there is no `_lane`
  axis); its leaves are plain `Load`s + an fma cell, the projection `tail` replicated per register cell with its
  operand loads deduped (the arithmetic-intensity reuse). One A read per register ROW and one B read per COLUMN is a
  property of the OPERAND, not of the tier: a computed edge whose cone reads the OTHER output axis (an A broadcast
  over n — the o_proj shape `out[m, n] = Σ_k B[n, k] · A[m, k, n]`) holds a different value in every cell of its row,
  so it is read once per register CELL instead, σ-bound to both coordinates. Sharing it would both fold the wrong
  value into every column past the first and leave the sibling coordinate free — the kernel binds only the split
  `_b` / `_u` vars, so the per-copy rename would emit an identifier nothing defines.

Each atom is a strategy class in **`_atom.py`** supplying `state` / `store` plus the descriptor reads the shared
`reduce` consumes — `gmem_leaves` (the four gmem-direct leaf constructors), `staged_drain` (the slab-reading leaf),
`slab_elem` (the slab element dtype) — with `_atom_ops` the dispatch + `reduce_codegen` / `store_sink` the seam
`_factor` calls: the new-atom seam. Staging eligibility + sizing are **not** an atom method: they resolved
scheduler-side into the stamped `Stage` (see Operand staging below).

The **unit** is the atom's parallel thread footprint (`atom.lanes`) — so the tensor-core warp tile and the scalar
parallel thread-tile are the *same* level, differing only in `lanes`; `block_threads = units · lanes`. `grid_tile` also
carries any leading (batch) grid axes and supports a 1-D (m-absent) output. (The store-glue helpers `with_store` /
`has_write`, shared by the constructor and the thread-binding tiers, live in `_factor.py`.)

## Operand staging — the warp-tier smem pipeline (`STAGE` codec → `Stage`)

The warp (mma) tier stages its reused gmem operands through an smem slab, driven off the node's `STAGE` codec →
`schedule.Stage`. The CHUNK tier stages the two it streams along its carrier axis — the value it folds against and its
score's KEY, both B-shaped slabs of `bk_elems` key rows, the key's columns spanning the score's whole contraction so
one chunk covers it in a single pass (`chunk_key_stage` states the reading once; the resolver sizes the ring with it
and the emission builds the slabs off it). At a SINGLE slot they are two operand groups of the skeleton — the score
is the segment that drains the key's slab and the expectation the one that drains the value's — so each group's
fill, wait and release derive from its own live range: the key refills right after the score, under the softmax and
the expectation, and the value after the expectation, under the next score (FlashAttention-2's single-slab
schedule; a TMA group parity-waits its own barrier, `_mbar_k` / `_mbar_v`). One group live across the whole body
filled and waited with nothing to overlap, which is why the single-slot rows ran 56-100 us at head width 256 against
the ring's 39. A deeper ring prefetches both at the top of the body whatever the grouping, so there they stay ONE
group: a second would only add its own release barrier between the score and the softmax on every chunk.
The score's own fragments are never copied: they repack in registers out of
the chunk's C fragments, or come off a stored probability tile at the fragment lane map, and that shape has no key at
all — the value then stages alone. The QUERY is not staged either, for the opposite reason: its index never carries the
carrier's key, so it is loop-INVARIANT and rides hoisted registers instead, one A fragment per score-K step read once
ahead of the chunk loop. A warp-group score reads descriptors only, so there the query is copied once into a slab of its
own ahead of the loop; a tile that overhangs the query rows clamps that fill onto the last valid row, as every slab
does for an outer stream its chunk does not divide, and the store guard discards the rows. A stored score has no query
and fills none. Depth is the ordinary budget clamp, so a ring deeper than one prefetches the next chunk's key
and value ACROSS the softmax between this chunk's fill and drain — the longest overlap this tier has to offer, on a
STATIC extent. Its key extent may be SYMBOLIC, which every other staged operand refuses: a
K-major value rows its slab by key and runs its copy chunks along the head dim, so the extent enters neither the chunk
width nor the gmem row stride and the last chunk simply overhangs. It keeps the single-buffer ring: a prefetch slot on
top of that tail hangs the kernel and poisons the context, undiagnosed, so the resolver refuses the depth rather than
offering a row that fails at the card. Both ends of the tail itself are already disciplined —
the fill clamps the overhanging key row onto the last valid one (a TMA box zero-fills instead) and the drain's
boundary mask has put those keys at the pivot identity — so a serving-shaped attention kernel, whose key
extent IS the KV cache length, stages like any other. On an RTX 5090 that is 2.5x on the `attention.hd64.softmax_v`
golden target (28.7 us gmem-direct against 11.4 us at `d1/smem-tma`). A TRANSPOSED value keeps the static demand: its
gmem rows stride by the extent. On the FUSED kernel `F.scaled_dot_product_attention` traces to, the key slab, the
deeper ring and the hoisted query together are 1.75x at the published FlashAttention-2 geometry — (1, 8, 4096, 64) on
an RTX 5090, 422 us at 1.77x eager against 241 us at 1.03x. Every staged path runs **one** liveness-scheduled K-loop
skeleton, `pipelined_kloop` in
**`_stage.py`**: the loop body arrives as ordered segments tagged with the slab names each READS, every staged
operand-group is a `(transport, depth)` pair, and the fill / wait / barrier placement is DERIVED from each group's
live range (`[first reader, last reader]` over the segments) — wait before the first reader, a CTA barrier past the
last, `depth >= 2` prefetching chunk `i+ring-1` at the top of the body, whole-body `depth == 1` filling the current
chunk (the single-buffer degenerate), and a `depth == 1` group live in a PROPER sub-interval refilling chunk `i+1` at
its kill point so the copy overlaps every segment outside the live range. A transport whose fill is SPLIT also offers a
**deposit**, placed past its last reader and just ahead of that barrier — the copy's second half, landing the registers
its fill issued. Offering one IS the seam: nothing else marks such a group. cp.async `wait_group(N)` counts are a
static pass over the placed schedule (the commits younger than a group's fill at its wait point); the prologue primes
exactly the fills the pre-loop iterations would have issued. `staged_kloop` is the whole-body single-group entry
(the matmul tier's classic `fill → commit → wait → drain → Sync` phases fall out of the derivation). Behind it, a
`Transport` strategy: `SyncTransport` (the `smem` fill — a producer cone evaluated per thread into its slab, its
materialized peers copied underneath it, closed by one CTA barrier; `copy_sync` swaps those peer copies from
`cp.async` to the blocking vector load/store on a target without it, which is also how a fully materialized term
stages on sm_70, and `staged` splits that copy across the drain), `CpAsyncTransport`
(fill → commit → wait-group), and `TmaTransport` (an `arrive.expect_tx` + box copy gated by a **per-slot mbarrier
array**, so `depth` is a free knob for TMA too). The three producers —
structurally different primitives — sit behind one `fill`/`commit`/`wait` seam, and
**one atom-agnostic driver** (`_atom._staged`) builds the operand pair + the transport for either atom; the atom
supplies only the slab drain leaf via `_AtomOps.staged_drain` (the shared inner fragment drain
`_staged_inner_atom_loop` — `ldmatrix` on modern atoms, paired wide loads or a cooperative gather on Volta — or the
scalar `_scalar_drain`, or the warp-group drain `_wgmma_drain` on a `wgmma` atom: no operand fragments, one
matrix descriptor per operand and step of the atom's K, one `WgmmaMma` per group of N/8 accumulator cells, the chunk
closed by a commit and a wait so the ring slot may be released (under `STAGE` `/p2` the wait leaves that group running,
and the ring's refill moves past the next chunk's barrier, one chunk later: `_in_flight_kloop`, and the release is one
chunk late on the producer band too; the last chunk is written out behind the loop and closed by the wait for all
groups, since ptxas waits for all in every round where the loop chooses between the two waits, and can move the
epilogue's accumulator reads above a wait that stands apart from its products: `_last_round`); the four warps of a group
emit the same descriptors, addressing the slot's 64-row block `64·(warp/4)`, and the hardware hands warp `i` rows
`16i..16i+15` of it, which is the m16n8 row the epilogue expects at `f1`. The descriptor geometry follows the slab: a
K-major slab (A, or a transposed B) has one 128-byte swizzle row per tile row, so core groups are 1 KiB apart; an
N-contiguous B, which the FP8 cell does not take, is MN-major (`trans_b`) and **atom-major** (`Operand.atoms`,
`_MmaOps.b_atoms`): the N tile's 64-element swizzle atoms stack along the slab rows, each its own `bk` K rows, so the
slab's row is one swizzle row under the plain B128 both transports already spell, core groups are eight rows (1 KiB)
apart and the next atom `bk·128` bytes down,
which is the descriptor's MN-major canonical layout at any N tile. The TMA fill deposits one `(bk, atom)` box per
atom; the cp.async and compute fills write the same slab through `_atom_major`, the `(row, col)` map composed
under theirs. A row-major deposit wider than one atom is not that layout — measured on the H100, every such tile
was wrong wholesale — which is why the slab is reshaped rather than the descriptor re-strided). A
fill's σ binds **every** tiled output axis, not just the operand's own: the tile
axis at `tile_base + cell` (masked axes clamp in-bounds) and the SIBLING axis at its block base — a slab is
CTA-shared across the sibling, so a sibling var can only survive as a value-dead occurrence: a flat-index reshape
residue on a merged / reshaped weight row, or, in a packed weight's block-scale fill, a per-tensor scale a placement
cut moved into a workspace the consuming kernel indexes by its outer free axes. Left unbound either would emit the
unsplit axis name the kernel no longer defines. The same binding covers the gmem-direct fragment read of an
**unstaged** operand (`_MmaOps.read_row` / `read_col`), where the invariance is the warp's rather than the CTA's: an A
fragment serves every cell of its register row, so its address is n-invariant in value, and a split-K partition that
placed its `ksplit` coordinate on n is the syntactic occurrence that survives. The staging **decision** does not live
here at all: the
`ResolvedStage` in `ClassicMaterialization` arrives **already resolved** by the scheduler (transport eligibility, the
slab names, K-chunk `bk_elems`, and depth clamps). A direct edge has an explicit direct `Stage` choice and no resolved
materialization. The `state` builder (which slots the operand fragments) and shared `reduce` (which emits the loop)
apply the resolved facts verbatim. The `Stage` choice names the intermediate storage and its fill mechanism — `smem`
(the synchronous thread fill), `smem-async` (cp.async), `smem-tma` (TMA); an EMPTY `STAGE` is no intermediate at all
(gmem→register on a materialized operand, register-to-register on a computed one) — and spells two buffering levels:
`d<depth>` is the gmem→smem ring — **chunks in flight**, whatever holds them: registers on the blocking copy, the
commit group on cp.async, the mbarrier-phased box on TMA;
`p<reg_depth>` is the smem→register double-buffer (the fragment-load ping-pong over the inner atom-K steps; a
`wgmma` drain loads no fragments, so there it counts the MMA groups in flight, above). The two
are independent, and so is the transport, so `stage_moves` offers their PRODUCT rather than a hand-picked list —
`Stage.available_on` drops what the card cannot issue, the resolvers cap what a shape cannot size, and measured
evidence ranks the rest. Staging is a
**pure perf transform** — an ineligible kernel (masked N, or a symbolic / non-divisible K on a BYTE-COPIED
operand, whose chunk runs along K; a transposed B stages N-major on every transport since the serving-layout work)
silently falls back to gmem-direct, and a staged kernel is
**bit-identical** to its gmem-direct baseline. A cp.async copy of an A-slab row past a masked M edge keeps its
clamped address but copies zero bytes and zero-fills (`CpAsyncCopy.valid`): clamped reads all landed on the edge's
last row, and a 96-row A100 tile over 512 rows spent 23 µs on a 16 µs GEMM contending for it.
A synchronous `smem` ring uses the same slot rotation, and overlaps the
drain the only way a target without `cp.async` can: the blocking copy SPLITS across it. The fill issues the prefetch
chunk's global loads into registers, the resident chunk drains, and the deposit stores those registers into the
prefetch slot — one barrier per chunk, since the slot it writes was freed two chunks back. The split is
all-or-nothing per transport and needs every per-chunk slab to stripe evenly over the CTA (its staged values live in
unrolled registers); a slab that does not keeps the one-phase fill, and the ring caps at `SPLIT_COPY_DEPTH` slots
because exactly one chunk is ever in flight in registers. Measured on a V100, the split turned `d2/smem` from a small
loss against no ring at all (474 vs 468 us on a 512x4096x4096 projection) into 306 us — and into a loss on a
512x4096x28672 one, whose 896 CTAs already hide the latency and whose doubled slab costs occupancy. Which deploys is
evidence's call per shape, which is the point: before the split, `depth >= 2` was a pessimization everywhere on that
card. `/p<n>` remains the independent smem→register fragment pipeline. The Volta m8n8k4 atom enables the synchronous
fill for materialized and computed f16 A/B edges. Its compute fill stages at depth 1 only: the fill's depth-2 ring is a
B prefetch that assumes cp.async, and on a V100 it returned silently wrong answers on nine of sixteen measured warp
grids and fragments of a GPTQ decode cone, each correct at depth 1. For a materialized tile with even M/N
register-fragment counts, lowering derives CUTLASS's own layouts together: crosswise for A, and for B the congruous
layout when it is N-contiguous (the MMA then using row/row B) or crosswise again when it is TRANSPOSED, whose slab is
K-contiguous exactly like A's — it reads that same storage back through a lane map taking its column half from lane
bit 3 where A takes its row half from bit 2, which is the column role the accumulator map already assumes. Either way
one 128-bit shared load drains each adjacent fragment pair and the store uses the coupled interleaved 32×32
accumulator map. Before the transposed B joined, it fell back to a plain row-major slab whose 64-byte row put sixteen
rows on two bank pairs: on a V100 prefill query projection that was 2.1M conflict replays out of 3.1M shared-load
wavefronts, about 21 µs of a 35 µs gap to Inductor. This
is the SM70 default lowering, not a schedule-codec choice. For deep K slabs, the blocking copy also binds each lane's
affine global-copy bases and K stride, plus the paired shared-store layout bases, once outside the K loop. Shallow
slabs retain inline address calculation; the extra live indices cost more than they save there. Computed operands,
transposed B, and an odd fragment count retain the cooperative gather path. Newer instruction families stay
disabled. The
**`smem-tma`** transport
additionally requires **sm_90+**
(Hopper/Blackwell): below it (the schedule's TMA gate, mirroring the frontend TMA-fold gate) the `d*/smem-tma*` moves
are never offered and a `smem-tma` pin refuses — Ada/Ampere have no
`cp.async.bulk.tensor` and ptxas has no `sm_89a` target, so a TMA kernel there would fail to assemble. Unpinned, the
schedule fork enumerates the resolver-gated stage grid (`ir/schedule/catalog.stage_moves`) alongside the tile / reduce
moves;
an `EMMY_STAGE` pin stays authoritative. A warp tile's TMA stage also takes an N that ends inside the tile,
along the box's rows (a transposed B, or a weight read in its source layout) and along its columns alike. Past N a box
holds zeros, or other columns of the weight where N is one block of them, and only the mask of the stores keeps them
out. Nothing else reads them: a product under a reduction over N takes no transport of its own.
A cp.async stage takes such an N when B is N-major, where a copied row past N clamps to the last one as a masked M row
does. Along a K-major B's rows a copy past N would read the next
row, so there it keeps direct loads. A Qwen3.5 vision MLP's fc1 (N = 4304, no tile divides it) had no staged schedule
before, and keeps a cp.async one once its weight is paged, which TMA cannot read.

**Slab addresses.** A swizzled slab's element index is permuted by an XOR of its own row bits into its 16-byte
chunk bits, and that XOR is linear over bit-disjoint parts: `swz(a | b) = swz(a) ^ swz(b)`. Every staged address is
such a sum — a tile base the IR spells (a fragment's row block and K step, a copy stripe's base row, a ring slot's
row offset) plus the lane's own offset the PTX compiler adds — and a base whose row is a multiple of the lane's row span
and whose column clears the lane's column bits shares no bit with it. So the drain reads
`(swz(lane) ^ swz(col)) + row·ldm` and an evenly striped cp.async fill, unrolled per stripe, writes
`swz(lane) + base`: the lane's swizzle is one hoisted per-lane value, the column's a constant
the compiler folds, the row an immediate of the load. Re-applying the swizzle to every load's whole index had the kernel
recompute the XOR from `threadIdx` per load — a fifth of an attention chunk's instructions on the A100, and the spills
that came with holding the results. A base the reading cannot prove keeps the whole-index form.

**Computed operands and nested Folds.** Every computed edge remains a schedule site. Scalar rows evaluate a pure
producer in registers. Warp rows place a producer in a synchronous shared-memory slab, evaluated per cell in the
fill; a contraction nested there is a serial loop and takes no `TILE` or `STAGE` of its own (only the chunk tier's
score does, see "The one factorizer"). Each fill thread writes a run of up to 16 B of cells, and the run's reads of
one gmem operand along K merge into one vector load only where `copies_aligned` proves every run starts on that
width, the proof every vector copy takes (the schedule `ARCHITECTURE.md`). A 260-wide bf16 row puts every odd row
8 B off, so its reads stay per cell. Materialized peers keep using the ordinary vectorized copy transports. These are
residence choices over the same Fold tree; the scheduler and materializer do not recognize operation families.

**A carrier the tiers cannot fold WHOLE is no tile site.** `Fold.tiles_whole` asks whether the tile's accumulators can
BE the carrier: for a planar one, that every carried state is a bilinear channel; for a twisted one, that the recipe
lets a tier fold it one staged chunk at a time (`Fold.chunked`), since the stored `lift` is not what a step may fold
there — for a twist it is the BASE contribution and denotes `Sum exp(score)`, and nothing may see through psi.

What each tier then does with those states is its own business. The chunk tier holds one accumulator — the expectation
— and gives every other state per-row registers. The SCALAR tier replicates the term's own step per cell (`Fold.step`),
so each cell owns a copy of every state and the tier needs no residence rule at all; what it has no place for is an
operand past the streamed one that varies over the tile, and the projection offers no scalar plan then.

That one reading decides four things together: whether `TileOp.contracts` offers a TILE site, whether the node takes
the contraction or the reduction schedule domain, whether its edges get a transport catalog, and whether a root has a
chain. Refusing at the enumeration rather than at the binder is deliberate — an offered row nothing realizes costs the
greedy one blocklist retry per rank, and there are more ranked rows than the retry budget, so a pinned P·V shape wedged
with an unlowered `TileOp` instead of falling back.

The tensor-core form of a twisted carrier is the CHUNK tier (`_atom._FlashOps`), and the emitter it needs is not the
one this tree used to carry — see "What may not come back" below. Its chunk's score is CONTRACTED into C fragments when
a nested contraction supplies it and GATHERED into them when the carrier's own A edge is already the stored tile
(softmax@V, whose probabilities arrive as an input): a role-`c` `RegFragment` declares zero and a `GMEM`-adding `FragmentApply` reads
gmem at the fragment's own lane map, so one of those per fragment IS the fragment, and everything above it — the row
reduce, the channel patterns, the repack — reads the same C fragments either way.

Where the edge is not a bindable contraction (or the atom has no modeled C layout) it stays per-cell: spliced into the
fill's cell and evaluated inline from lowered loop IR, a scalar dot per slab cell. Geometry: exact cover on N only. A
masked / symbolic **M** clamp-reads (the A / stat-prologue σ ride `clamp_to`; the overhang store is discarded by
the `RegStore` guard). A symbolic **K** rides the fill's own **K MASK** — the same clamp-to-identity discipline on the
contraction axis: the cone's reads clamp in-bounds and every slab lane whose k index reaches past the runtime extent
stores the additive fold identity 0 (`_atom._k_masked`; the bilinear reading pins ⊕ = add, so a zero operand folds to
nothing and the drain still reads whole chunks), while a canonical materialized peer clamps its overhanging slab ROW
so its `cp.async` chunk stays contiguous. The K-MAJOR orientations keep the refusal, and the reason names why: a
materialized A and a transposed B both stage K as the slab's contiguous inner dim, so their copy chunk runs ALONG K
and clamping only its start still copies past the extent. A **multi-channel product node** (the gate/up MLP edge — N
`(b, acc)` channels over one shared A edge, either a computed cone or a materialized load; `_AtomOps.channels` reads
them off the node) fills one B slab per channel, drains N mma chains off the ONE ldmatrix'd A fragment into
per-channel C fragments (`_fold_frag`), and the projection (SwiGLU) combines the channels per element in the store's
epilogue (`extra_frags`). Epilogue loads substitute the cell base plus each lane's row and column offsets
inside their source index expressions, so block-scale quotients and split quotient/remainder coordinates retain
their arithmetic.
Materialized A copies into the same single A slab; computed A evaluates into it. A
computed A always takes the synchronous compute fill, as anywhere else, while its stored B slabs copy beside it with
cp.async (`smem`) or TMA box copies (`smem-tma`, depths 1 and 2, with or without `/p2`); a materialized A stages
through whichever transport the card offers, each depositing the same `1 + N` slabs — so the gate/up GEMM rings on
cp.async and reaches the TMA box copy, and with it wgmma. Only the gmem-direct MMA leaf stays single-channel, because it folds one B
straight out of registers. The block-scaled fp4 cell carries N channels the same way, staging `2 + 2N` slabs over the
one shared A pair, and names each channel's block-scale fragment per channel just as its data fragment is. Its
slabs ring on either copy transport. Under TMA each stored buffer is its own descriptor, and a box ends at the
buffer's K dim: an activation's scales carry a trailing unit dim, which as the box's inner dim would be one byte wide.

**A gmem fragment's leading dimension is read off the operand's ADDRESS.** A loader reaches its operand through one
leading dimension: one coordinate steps by 1, the other by `ldm`. Which DIM an index spells a coordinate in does not say
that. A frontend reshape can pack the reduction coordinate and the operand's own output coordinate into ONE dim —
`hidden[stream * 4096 + channel]`, DeepSeek-V4's hyper-connection mixing over one 16384-wide row — and the dim-position
reading then names the tensor's trailing extent as `ldm` and calls the operand N-major because its last dim holds the
reduction axis. Both are wrong, the fragment reads the wrong elements, and nothing raises. `_direct_operand` takes both
from the operand's FLAT address — each dim's addends scaled by that dim's element stride and simplified — so a reshape
that splits one coordinate across dims (`x[m / 2, (m % 2) * 128 + k]`) still reads as the `128·m + k` it sums to. A
split piece, read through the masked form, reaches a symbolic stream through a clamp onto its last position
(`address.clamp_to`), which is no stride: the loader reads the leading dimension off the position itself and bounds its
lanes by the clamp's extent, so the overhang zero-fills instead of stepping by the buffer's trailing extent. The flash
tier's gmem reads take theirs the same way — the hoisted query fragments and the unstaged key and value: a query stored
`[seq, head, dim]` strides its rows by every head's dim, and read at its trailing extent the Qwen3-0.6B layer's flash
piece disagreed with eager on 487k of 524k outputs. Wherever the dims separate the two coordinates this says exactly
what the dim positions said. Neither coordinate unit-stride raises rather than emitting an address the loader cannot
express, and so does a leading dimension that walks backwards (`w[n - 1 - j, k]`), since a fragment's rows run
forward: the register path then packs the operand from its own block; a symbolic extent leaves the strides of every
earlier dim unknown and keeps the dim-position reading. The staged transports have their own contracts: a TMA box
is a rectangle in the descriptor's coordinates, so an operand
whose trailing dims do not each hold one tile coordinate affinely declines it (the packed byte-slab stage asks the same
of A: a width-1 product reading its activation as a bare vector has no rows a box can address, so it keeps cp.async). A
box deposits one gmem row per slab row, so an operand that does not read its tile axis declines it too wherever the tile
holds more than one cell of that axis: it is one row every cell shares, the keys of the row a walk's step takes whatever
row a thread stores, and a box of more rows would deposit the rows after it. The copies that address each slab cell
broadcast the row and keep the operand. A cp.async or blocking fill copies A in chunks along K, so an A whose K is not
the gmem inner dim declines those. A stored B whose K and N coordinates both have non-unit element strides instead uses
the existing synchronous operand fill to gather each cell. Copy coverage, dtype checks, shared-memory accounting and TMA
descriptor selection all use that same transport decision; a contiguous copy cannot represent the gather.

**A copy's name is no name of the kernel.** Lowering copies a statement for each register cell (`__t{i}_{j}`, `__ar`,
`__bc`), chain (`__r`), column (`__v`), unrolled round (`__u`) and cell of a vector fill (`__w`) by a suffix on the
names it defines. `__c<n>` is the suffix of a value of a subroutine written out (the crate's `normalize/plain.rs`), so
no copy ends in it: two values of one type under one name would be a wrong value that nothing refuses.

**The copies of a loop that load one cell are one loop** (`_unroll.side_by_side`). A copied body can hold a loop: the
product of query and key under a softmax, which each row of the tile computes for itself, or the row a sweep's every
column sums over. Where the copies of such a loop walk one range and load a cell in common, whoever copies the body writes
one loop that holds every copy's statements, so the thread walks the range once and loads the cell once. Copies that each
load the position their loop ends at walk one range: what two copies compute alike is one value. Every place that
copies does so: the operand reads and the stores of a register tile, the chains and the columns of a reduce, a vector fill
and the unroll. Copies that load no cell in common keep a loop each, since one loop would remove no work, and so do the
copies of a loop that runs at most 64 trips, those of the loops inside it counted: it is written out in full and then
walks nothing. Copies of which one may read what another stores or folds stay one after the other. The optimizer joins
no loops (`crates/emmy-ir/ARCHITECTURE.md`).

**The register tile lifts a computed cone's prologue out of the K-loop.** The gmem-direct spine
(`_contract_kloop`) takes each operand read as `(hoisted, per-step)`: the cone's row-invariant prologue is a value of
the ROW, so it rides ahead of the loop, one evaluation per register row. Inside it, a fused norm→linear re-derived the
row's whole statistic once per contraction step — a 26x4 tile over K = 16384 evaluating a 16384-wide reduce 26 * 16384
times where 26 would do, 284 ms against 419 us on a V100 for the same schedule. Only a READ splits this way; the fold
step accumulates, so it stays in the step whatever it reads, and an mma leaf always indexes the K coordinate, so its
hoisted half is empty. The split is taken on the read's STATEMENTS (`_hoist_k_invariant`), not on the seam's edges:
the seam states the same thing but answers for the staged fill, which bridges the prologue's results through smem
rows and so drops a prologue nothing bridges. A register tile evaluates the cone whole, so it needs a partition —
under the edge split, symbolic-seq SDPA lowered a kernel reading twelve names it never bound.

**A bridged seam value keeps its own dtype.** A computed operand's cone splits at its K seam into a row-invariant
prologue and a per-cell body. Only external cell reads load bridged results; locally defined values are not reloaded.
The smem rows declare each bridged value's dtype (`cone_stat_dtypes`, typed the way `edge_dtypes`
types an edge's results; a name whose statement type carries no dtype keeps the float default). Declaring every row
`float` decides the CELL's arithmetic too: a value that crosses as an integer — a pack's shift amount, a nibble
mask — returns as f32, and the bit operations reading it have no f32 spelling at all, so the kernel fails to compile
rather than computing something wrong. The cell's read of a row is typed where it is created, for the same reason:
an integer row reads back as its integer, a float row at the cell's f32.

**The prologue's statistic is summed cooperatively, and its fold is found by the seam's own order.** A warp's 32
lanes stride the statistic's reduce and close it with the fold's shuffle butterfly (`sync_stat_fill`); without the
fold the prologue falls back to one serial row per thread. `cone_stat` finds that fold by walking the cone's
row-invariant edges in operand order, the order the seam lowers them in, and skipping every edge that varies with the
contraction axis. It may not read the first operand alone: formation orders a cone's edges its own way, and a fused
norm→linear cone is two gmem reads followed by the norm. Reading position zero cost the Gemma 4 norm → gate/up →
GeGLU prefill kernel 1.6x (7.7 to 12.6 ms at 4096 tokens on an RTX 5090) with nothing failing.

**A statistic over a K group is bridged per chunk.** A reduce edge that varies with K only through one block guard
— the maximum a grouped activation scale takes over each 128-wide K group — is neither row-invariant nor worth a
per-cell evaluation, which would re-read the whole group for every slab cell. The seam splits it off as its `chunk`
part: its rows are declared once with the prologue's, and the A operand's fill (`SyncOperand.before`) refills them at
the head of every chunk from the chunk's base K, one warp per row, before the cells read them back. That is the
group's value only when the chunk sits inside one group, so `resolve_fill_stage` refuses a chunk that does not tile
the block.

**Staged fp8 (1-byte) operand slabs.** A storage-dtype (fp8) operand stages as a RAW BYTE slab — each `Operand` sized at
its OWN element width (the mixed-dtype seam the scalar tier already had), the cp.async fill running 16 B 16-element
chunks. ldmatrix is b16-only below sm_100a, so the drain is a **cooperative byte gather** instead (a staged
`FragmentLoad`): the gmem fragment loaders' lane→element map pointed at the slab — under a 16-bit atom (W8A16, the fp8-B
mul-hoist form) converting per element, with the transposed-B slab's contiguous (k, k+1) pair loading as ONE fp8x2 and
converting with one hardware `cvt.rn.f16x2.e4m3x2`; under the fp8 k32 atoms (W8A8)
repacking raw bytes, contiguous-K lanes as single u32 loads. Staged is BIT-identical to gmem-direct (same
converts, same K order). Byte slabs are NONE-swizzle by construction (the ldmatrix XOR is b16-indexed); the cp.async
byte slab instead pads each row by `_stage.BYTE_SLAB_PAD` (16 B — keeps every chunk 16 B-aligned and takes the drain
from 4-way bank conflicts to ≤ 2-way per the lane→bank oracle), and a TMA byte slab (the U8 `CUtensorMap`) deposits
dense and eats the measured conflicts. The FP8 `wgmma` cell loads no fragment: its descriptor reads 128-byte swizzle
rows, so its byte slabs take B128 on either transport and no pad, as a slab of halves does. It ends the unit's sum every
`_WGMMA_PART_STEPS` steps of K and adds it to the f32 fragments, the promote of the f16-accumulate cell (the schedule
`ARCHITECTURE.md` says why). Legality (`resolve_warp_stage`'s byte arm): 16-divisible inner spans (and, canonical-B, a
16-divisible gmem row stride N); the multi-channel sync compute-fill and the scalar resolver still decline 1-byte
elements. The chunk tier stages an FP8 key-value cache the same way, its key and its value both, on cp.async only
(`chunk_slab_dtype`): an f16 cell converts the key's (k, k+1) pairs with one fp8x2 convert, and a bf16 cell's key and
every K-major value element convert one by one. A warp-group score cannot read that key, since its descriptor converts
nothing (`_wgmma_slab_refusal`). Like every vector copy a stage makes, each 16 B copy must start on its own width in
gmem (`vector_copies_aligned`, the schedule `ARCHITECTURE.md`), so a key or value sliced one byte into a padded row
reads gmem-direct. Read gmem-direct, the cache cost one byte load per element — about 1,150 loads a thread per 64-key
chunk at head width 256, each holding a register until it converts — and every attention fold sat at 255 registers with
spills. Staged, the 27B one-row decode piece at 131,072 cached tokens runs 431 us against 845 on an RTX 4080, about 87%
of the card's bandwidth.

**A stored operand of another dtype (the converting fill).** A copy transport moves bytes, so a stored operand that
holds another dtype than its slab's rides the compute fill as a computed one does: the fill evaluates its load cell
by cell and the typed store into the slab converts it. A stored A of another dtype asks for the fill
(`staging.converting_a`), and under the fill a stored B of another dtype is converted the same way
(`staging.copied_b`). That is what lets a bf16 atom take a product of two f32 operands: both slabs are filled with the
operands rounded to bf16 and drained by `ldmatrix`. A stored B alone does not ask for the fill: beside a stored A of
the atom's dtype it keeps its converting load from global memory. A slab of bytes is no such case, since its fragment
loads convert it.

**Staged f32 operand slabs (the TF32 atoms).** An f32 operand stages as a slab of f32 and drains through the same
staged `FragmentLoad`, one 32-bit element to a fragment register, as the f32 it is. The product rounds its operands
itself, in its PTX lowering (`cvt.rna.tf32.f32`): the instruction drops the low mantissa bits, which leaves every
product a little small. The split atom (`mma_m16n8k8_tf32x3_f32`) is the same statement under another token: the
lowering also rounds what each rounding left and multiplies `hi*lo + lo*hi + hi*hi`, summed for one step from zero
and added to the accumulator with a float add, because the instruction truncates as it accumulates.
`ldmatrix` takes no slab of f32, so the slab is NONE-swizzle like a byte slab and takes no pad.

**Staged packed-pair (NVFP4) weights — the byte slab plus a block-scale slab.** A packed weight is a COMPUTED B, so
the general reading above already covers it: the compute fill evaluates its decode cone per slab cell. That reading
moves 16-bit values through global memory, which is the whole point of a 4-bit format thrown away. The specialized
reading keeps it. `ir.schedule.packing.match_packed_b_node` recognizes the node (the ONE question the offer, the
resolver and the materializer all ask, so they cannot drift apart). `_atom._packed_operands` stages one shared A
slab and one raw bits slab plus one compute-filled scale slab per weight channel: three slabs for one channel,
five for a gate/up pair. Every channel shares one block extent and the number of K elements per stored byte; the
matcher declines channels that disagree, and the stage budget counts every channel's slabs. Each channel selects
the result its product multiplies, even when channels share one producer edge. Materialized A and the weight bytes
copy asynchronously; the scales use `SyncTransport`. The bits slab is half the K width of a
16-bit one (one byte is two K elements) and is addressed canonically — row `n`, byte column `k / 2` over the
checkpoint's `[N, K/2]` buffer —
rather than through the cone's flattened reshape arithmetic, which says the same thing in a form no fill can chunk.
The scale slab is `tile_n × bk_elems/block` and single-buffer: its fill is compute, which runs on the drain's own
threads, so ringing it buys no overlap. Evaluating the scale cone at ONE k per block instead of at every k is
exactly the block-invariance the matcher proved.

The drain is one fragment load reading both slabs (`FragmentLoad.scale_buffer`): per fragment element pair it reads
one byte, decodes both 4-bit codes, multiplies each by the block's scale in f32 and rounds once into the fragment. The
mma B fragment's own lane map is what makes the byte read whole: a lane's two adjacent K positions ARE a stored pair.
The fragment dtype is f16 or bf16, since every e2m1 value is exact in both (the format's largest magnitude is 6 and
its finest step 0.5, so one mantissa bit carries it). Legality (`resolve_warp_stage`'s packed arm) scopes the stage to
what the PTX compiler's rule is written for — a copy transport, an N-major weight of 16-value blocks under an f16 or
bf16 atom whose K step is that same 16, an A already at the atom's dtype, and the byte row's 16-divisibility for the
same chunking reason the fp8 slab has. Everything outside the scope declines and keeps the general reading.

**Block-scaled fp8 weights use the same slabs per channel.** The reading also takes a single fp8 byte per element:
a stored fp8 load whose own decode cast feeds the multiply by a block-guarded factor (`PackedKBlockB.per_byte == 1`). The bits slab is
then the full K width in bytes, and the scale slab holds f32 — the dtype the fill multiplies the decoded value in
before its round to the fragment — with one column per block the chunk spans; a 128-wide block holds whole atom
steps and tiles every legal chunk or is tiled by it, so each drain step reads one scale. A split's slice that
lies inside one block reads the scale by the partition alone, one block of the slice's length. Its loader
(`emmy_mma_load_b_smem_trans_f8s_<dtype>`) converts a lane's `(k, k+1)` byte pair with one hardware cvt, multiplies
both by the f32 scale and rounds once — the compute fill's arithmetic, so the two are bit-identical.

Both copy transports carry it, differing in one thing: a cp.async fill pads the byte rows (`BYTE_SLAB_PAD`, for the
drain's bank spread) while a TMA box deposits DENSE, so its slab is unpadded and its drain reads the narrower row
stride — the same split the fp8 byte slab makes, and the budget sizes each accordingly. TMA adds the hardware's own
demands: every box dim within 256, and 16 B-aligned inner spans and gmem row strides per operand at its own width.
The two also compose differently with the scale fill. cp.async rides INSIDE the `sync` producer as an asynchronous
peer, because both are issued by the same threads under one CTA barrier. A TMA copy is armed on an mbarrier by one
elected thread and waited on by parity, which no compute fill folds into — so the packed TMA form is TWO operand
groups over one drain segment (`pipelined_kloop` already schedules a list of them): the box copies ring at the
stage's depth, the compute-filled scale slab stays single-buffer. A computed activation beside TMA-copied f16 weights
is the same two groups, with the activation slab as the compute-filled one. Neither takes a producer band: the band
splits a single TMA group across warps, and the compute fill has no such split.

Uniform TMA fills cross from generic shared-memory accesses to the asynchronous proxy. Before arming the transaction,
`mbarrier_arrive_expect_tx` emits `fence.proxy.async.shared::cta`, making barrier initialization visible and ordering
prior shared-memory accesses before the copy. The CTA barriers at each slab's last reader still order the readers
before the elected thread refills it; a CTA barrier alone does not cross the proxy boundary.

**Warp specialization (the producer band → `TileOp.workers`; rows spell it as `WORK`'s `+p<n>` suffix, which is also
how it is pinned).** A resolved `WarpSpec` splits the SAME staged phases across two
warp bands instead of software-pipelining them in-warp (`_producer_band_kloop` — the workers arm of `staged_kloop`,
TMA transport only per the scheduler's legality): the **producer** band rides at the TAIL of the thread block
(`blockDim = block_threads + 32·aux_warps`; the `Tile` decode wraps `threadIdx.x % block_threads`, so the compute
warps' cell decode is untouched, an aux thread gets correct BLOCK coords for the tile origin, and the transport's
`linear_tid == 0` election lands on exactly the band's first thread — the TMA fill is reused verbatim). Its elected
thread primes the ring, then per chunk parity-waits the consumers' slot release (`_mbar_empty`, one u64 per slot,
count 1) and arms + box-copies the prefetch chunk. The **compute** band parity-waits the data mbarrier, drains
(ldmatrix + mma), closes on a named `bar.sync` (a CTA-wide `__syncthreads()` is UB on the divergent role branch) and
ONE elected thread releases the slot — `mbarrier_arrive`'s `fence.proxy.async` orders the band's GENERIC slab reads
before the producer's next ASYNC box copy into the slot (without it the refill overtakes in-flight reads; silent
corruption under scheduling pressure). `SetMaxNReg` redistributes registers between the bands when the raised total
fits the 64K regfile and both bands are whole warp groups (it is a warp-group instruction; a `+p1` producer beside two
consumer groups hung the H100). Stores are guarded to the compute band (`grid_tile`), and the launch/`__launch_bounds__`
account for the aux band (`Tile.aux_threads`). Accuracy-gated, not bit-identical — the split changes scheduling.

The **scalar** contraction tier stages too, under the same `STAGE` codec, through the **same** `_staged` driver — the
scheduler's scalar stage resolver sizes the slab (the depth-aware fit-to-smem K-chunk `bk_elems`, not a codec field;
the depth steps down when no chunk fits) and its `staged_drain` is the plain-`Load` inner loop (`_scalar_drain`,
reading the ring slot via the same slot-row seam as the mma drain). `depth >= 2` is the scalar gmem→smem prefetch
ring — the identical `staged_kloop` cp.async / TMA-mbarrier phases the warp tier runs; only `p<n>` (the
smem→register double-buffer) stays warp-only (an `ldmatrix` transform). The nested outer-slab / inner-drain
accumulator lifetime is handled by seeding the per-cell accumulators once in `_ScalarOps.state` (outside the outer
loop) and marking the inner drain `Loop(seed=False)` so it folds without re-declaring. A masked **M** is supported
(the drain indexes the slab by LOCAL tile coords, so an overhanging row reads in-slab and its store is guarded); a
masked **N** is supported for a transposed B, whose N-major slab copies complete K chunks. A copied K-major B with
masked N and a plainly transposed A retain direct loads. TMA cannot transpose a physical `(K, M)` box into an
`(M, K)` slab; issuing it poisons the CUDA context. Unstaged is byte-identical gmem-direct.

A planar whole contraction with computed operands uses the synchronous depth-one compute fill. The scalar drain
shares A across its independent product channels, with one B slab per channel. A and B keep their own element dtypes;
the resolver includes every slab and statistic row in its budget. An operand varying along the other output axis
retains direct loads. A copied operand needs a proven unit global stride; an unknown stride uses compute fill.
For copied row-major A and N-major B, a 128-byte shared-memory row pitch gains a 16-byte pad to spread its rows across
banks while preserving vector alignment. TMA boxes stay dense. Fill, drain and the resolver use the same padding.

**Split-K composes with staging.** A split partial is a fresh kernel whose own schedule fork resolves a `STAGE`
spec against the SLICED view (the `kslice` extent + the `ksplit`-offset operand indices), so the partial kernel's
K-loop stages its slice through the same pipeline (the TMA box origin is the operand's own index evaluated at the
tile base — an offset operand lands the box at absolute coordinates).

## Fold carriers lower at their scheduled residence

A planar carrier the atom tiers cannot fold whole uses the common reduce-axis tiling (`_tile_reduce_axis` —
cooperative lanes, register ILP, or serial). A TWISTED carrier the recipe folds chunk by chunk (`Fold.chunked`) takes
an atom tier of its own instead, `_atom._FlashOps`.

### The chunk tier

The tier folds the RECIPE's patterns per chunk, not the stored lift — that lift is the SINGLETON's contribution
(`(score, 1, value)` for softmax), which is the right thing for a serial step and says nothing about a chunk. The
chunk is `TILE`'s own K width, which is also what the stage resolver derives `bk_elems` as — one number, two
readers, so a `STAGE` at this site names the transport and never a second block. Per chunk it emits the score,
reduces it per row into the chunk's pivot, and runs the recipe's `advance` on the carrier's pivot against it — the
advanced pivot and the carrier's factor for the move, per row. Every channel's `pattern` is instantiated at the
ADVANCED pivot, so the chunk's contribution already stands where the carrier moves to and takes no factor of its own
(a side at the merged pivot is scaled by the identity — transport of structure, not a softmax fact). The carrier is
then scaled by its factor (the recipe's `scale`, once per chunk) and the chunk joins it through each channel's base
⊕: a channel that is no product folds its row reduce into its per-row register, and the bilinear one's `mma.sync`
accumulates straight into the expectation's fragment. That is FlashAttention-2's loop, derived: no chunk-local
accumulator, no per-element rescale of the chunk, which on the A100 was 64 registers and a third of the chunk's
float instructions.

Three things make it small. The SCORE is the nested contraction the tree already carries as a site of its own, and
the fragment seam already ties the two together — the score's N tile must equal the consumer's chunk, one warp column
wide (`_fragment_agreements`), which is exactly FlashAttention's shape — so the enumeration needed no rule of its own
and the tier realizes the agreement rather than assuming it. The chunk contains at least one complete logical C
fragment, which lets the WEIGHT reach the expectation's `mma.sync` through `FragmentRepack`, in registers, with no
shared-memory round trip. And `_residence` evaluates a recipe pattern, merge, and projection
epilogue at whatever residence each value has — a C fragment, the per-lane registers a row rides in, or cell-uniform
— so none is written for one atom family; the atom's fragment-layout descriptor supplies the element, row, and
shuffle geometry.

Two of the tier's registers are held ACROSS the chunk loop rather than per chunk. The QUERY fragments are one: their
gmem index never carries the carrier's key, so reading them inside the loop re-issued the same loads once per chunk
(64 times on a 4096-key stream). They ride hoisted instead, one A fragment per score-K step, which is why those steps
go straight-line — a rolled loop has nowhere to keep them. The
CARRIER is the other, and it is f32 whatever the expectation's cell accumulates in: on the reduced-accumulate cell the
expectation's `mma.sync` targets a packed f16 fragment and one `FragmentPromote` per chunk folds it here, so the mma
chain runs at the consumer-die full rate while the running sum stays f32. While the row's partials fit the thread's
registers every key step drains the whole register row and one promote sweep ends the chunk, the order that measures
faster (14.8 us against 16.6 at head width 128 on an RTX 5090). Past the envelope the chunk drains one column pair
through all its steps and promotes it at once, so two partials are live instead of the row; the pair is what one
paired ldmatrix fills, so the load pairing survives. The width comes from the schedule's `chunk_partial_columns`, the
same rule the offer's register budget counts with. The score keeps that atom's f32 sibling
either way — its C fragments are what the pivot, the denominator and every channel's pattern are read off.

A projection that reads no per-row carrier state is the ordinary sink's (a placement cut materializes the
denominator, and the tail is then a per-cell chain like any other). A carried state stored WHOLE — a cross-CTA
split's partial writing the pivot and the denominator to its workspace beside the expectation — broadcasts its
row pair into a fragment and takes the same fragment store, which is what lets the key-range split
(`REDUCE@map.1/twist=g<n>k`, FlashAttention-2's split-KV) keep the chunk tier for its partial: decode's few query
rows then spread over `n` times the CTAs, and the finalize folds the per-cell states through the recipe's merge.

A term that walks a RANGE reaches the lowering with the range on it (`TileOp.scheduled`), and a tier reads the range
itself. A causal or a sliding-window attention states the keys a row folds as its carrier's range: `_outside` turns
it into one comparison for each bound, where the carrier folds nothing — `row < key` past the causal end, `key < row
− W + 1` ahead of a window's start — and the chunk tier reads those twice: for the chunks every row of the CTA skips
(`_key_bounds`), and as one coordinate-masking `FragmentApply` per bound on each score fragment, the fill the
pivot's identity. A scalar walk reads a range, a carrier's or a plain fold's, as its loop's bounds and masks
nothing: the reduce loop the term lowers to states the range, and the kernel's one loop statement carries it to the
PTX compiler. A cooperative reduce reads it the same way: each lane takes every `coop`-th position from its own
start past the range's start to the range's end, an ILP copy past the end is masked as a ragged tail always was
(`_register_copies`), and a prefix scan covers the range in lane groups. A transposed band walks the range at the
cell each lane owns, and takes one column on a fold whose range reads an output axis; a range over the serial axes
alone, a rolled recurrence's step, is one range for every cell and keeps the columns. A tile folds a rectangle of
every position, so no tile is offered on a term that walks a range beside the chunk tier's carrier
(`TileOp.contracts`, `_chunk_refusal`), and a register-held recurrence refuses a product that walks one.

The score's own PREFIX — the carrier's lift cut to its score role — reads no coordinate. Its LEAVES are read once
ahead of the chunk loop, so an operand that feeds one needs no gmem address at all, and only the pivot source and the
streamed value are ever asked for a slab. A mask a PROGRAM wrote over the coordinates never reaches it: native's
causal attention spells `key − row <= position` as a comparison and a `where` added to the score, the position
loaded from memory, and the form every tier takes reads that mask as the carrier's range (`keys_ranged` in
`ir/schedule/mask.py`, called by `TileOp.scheduled`). It folds the `Let` aliases of the coordinates into the
predicate, and the whole numbers computed from what one walk holds still (`position + 0`), takes the bound the
predicate states of the key (`0 .. min(window, row + position + 1)`), and drops the mask's statements from the lift;
the position stays an operand's value, which the range reads and the lowering places ahead of the loop. A fill above
`-1e4`, or a predicate that scales the key, is not read: that mask stays
arithmetic in the lift, and the chunk tier's gate refuses a prefix that still reads a coordinate. A key split's
piece binds the absolute key as an expression over its partition coordinate, uniform per CTA like the batch axes and
the symbolic extents (`cell_uniform`), so its range carries the partition. The range's bounds are also read ONCE,
ahead of the loop, for what they say about whole chunks (`_key_bounds`); on a split piece the bound carries the
partition, so each slice stops at the block end plus the position minus its own base. A bound that divides the row
(native's verify step, whose rows fold a group of query heads) bounds no stream: it masks per element alone. A range
whose outside reads `key > row + c` (or `>=`) with `c ≥ 0` leaves out every key from the CTA's block end onward for
every row the CTA holds, so the chunk loop stops there; one whose outside reads `key < row − c` (or `<=`) leaves out
every key before the CTA's block base for every row, so the loop starts on the chunk that key falls in. They become the
skeleton's `k_first` / `k_end`, CTA-uniform in the grid var alone, bit-identical because a masked chunk folds the carrier
identity exactly — and derived here, stored nowhere. The skeleton binds `k_end` as one value ahead of the chunk loop
(a `Let`); the loop stops at it and the prefetch clamps read it, so the bound is evaluated once and the body's normal
form carries it like any value. The carrier's range is the bound's one source: a row-dependent bound is a relation
between two axes that only becomes a chunk range once widened to the CTA's rows.
A causal stream gets about half its work back that way, a banded one its band — on a launch of more CTAs than the
card has SMs. A launch that fits in one wave takes as long as its longest CTA whatever the others skip, and the
dynamic trip count alone cost 9% at the 128-CTA head-width-256 shape, so `_factor` marks it (`launch_ctas` against
`Context.sm_count`; the CTA-per-SM half of the test is ptxas's to know, so fewer CTAs than SMs is the conservative
reading) and the tier keeps a stream bounded at ONE end whole there; bounded at both, every CTA shortens and the
bounds stay. A mask that could take a row's own key — a lead that stops a block before its last row, a lag that starts
it after its first — keeps the whole stream and the per-element mask alone. The per-element mask itself still runs on
every chunk: confining it to the chunks that can hold a masked element (the FA-2 guard, the mask's predicate at the
chunk's and the block's extreme coordinates) measured no difference on an A100 40GB at 256 to 8192 keys, so it is not
carried. Without those readings a
masked carrier fell to the scalar tier whole.

### What may not come back

The tree once carried a second emitter for attention: a carrier whose term held one operand per carried component,
every one folding the same explicit block, with the block loop bound to the staged K loop. It was removed with the
blocking rewrite that produced that shape, and with it `FragmentSelect`, `FragmentLoad`, the parallel store-side
fragment-layout map, and `staged_kloop`'s lead segment. The current residence evaluator and small per-atom layout
descriptor belong to the one chunk tier and its leaves; they do not interpret a second term shape.

Do not restore any of it. The carrier's term holds one axis and one lift whose per-channel cones say which state is
bilinear (`Fold.bilinear_channels`), and an emitter that wants a block takes it from the `TILE` schedule — never from
a second reduce axis carved into the term. A design that reintroduces per-component operands, a
block axis, or a width derived from an extent is reintroducing the thing that took the attention schedule space from
10^9 to 10^17 and made every kernel identity turn on a form rule nothing measured. `FragmentRowReduce` came back with
the chunk tier — a per-row fold over one warp's C fragments is what a chunk pivot IS — but it came back as a leaf the
tier emits, not as an interpreter of a term.

The Fold move is never re-decided during materialization. `ReduceStage.combine` is the placement-keyed selector:
within-warp uses `SHFL`, within-block uses a `SHFL` plus shared-memory tree, and cross-CTA uses `ATOMIC` or `KERNEL`
(a multi-component carrier is kernel-finalize only). Scalar materialization consumes it through `emit_combine`, while
the structural `tile/030_cut` fork realizes the graph-level partition.

**Shared-row staging (`_tile_reduce_axis`) — the reduce tier's `sync` transport.** The fused norm→linear prologue is a
cooperative reduce: an input row folded by the cooperative reduce AND re-read per output column of a contraction tail (a
free-axis `Loop` over an inner reduce). Like the contraction tiers, it is **`Stage`-driven**: the scheduler
(the shared-row stage detection, narrow so a plain softmax sum or a bare reduction is untouched) detects that one row
and stamps a depth-1 `sync` `Stage` whose `smem` names it — a derived schedule field, never a knob.
`_tile_reduce_axis` only *applies* it: the row is filled cooperatively via `_stage.sync_row_fill` — the **same
`_stage.py` fill module** the warp tier's
cp.async / TMA fills live in, indexed off the same linear-tid / thread-count seam — and both readers are rewritten to
the slab (`_restage_loads`). So every staging decision rides a `Stage` on the schedule and every transport (`sync` 1-D
row · cp.async / TMA 2-D slab) lowers through one module. A contraction operand `Stage` never sets `smem`, which is how
the two apply paths stay distinct on a coop-K contraction.

## Shared carried state

`010_materialize` realizes the shared storage a row's `STAGE=d1/smem` asks for. A recurrence is always a loop of
the term whose state is a buffer of the kernel's own, so the kernel already runs its steps inside one launch: a buffer
whose key says `d1/smem` moves into a 16-byte aligned shared buffer of the block, the positions the
block coordinates fill dropped from every index (`_held`), and its global port goes. The other buffers stay in global
memory. Each row of a shared buffer is one column longer than the state's: threads that load rows apart then meet on
no bank, where a power-of-two row would put them all on one. The schedule offers the value
only where one block owns every cell of the buffer with its readers and shared memory has room for it
(`_row.schedule_terms`), so the lowering chooses nothing. It declines a row the kernel has no room for once its staged
operands stand beside the buffers. The node then stays a `TileOp`, so no kernel is built that keeps a buffer elsewhere
than its row says. The barriers that already stand between a store of an own
buffer and its loads stand as they are, and a state is held in the slots the lowering keeps it in. The scheduled
reduction and its combine order remain unchanged. This changes kernel lowering, not Loop or Tile canonicalization, so
the kernel keeps its identity. Requested snapshots and externally read ports remain global outputs. Evidence picks
between shared and global storage, and between one launch and a launch a step; ownership, supported geometry and the
card's shared-memory limit decide only legality.

A store that does not read the step is the state a recurrence ends with: every step would write the same cells, and
only the last step's are read. Launched once a step, the kernel makes that store at the last launch alone
(`_fromloop.ported`).

## Kernel-IR peepholes

**A kernel body is optimized at construction.** `KernelOp` runs `optimize_body` on its body, in the base it shares with
`LoopOp`. Expressions are simplified, two statements that are the same on the same values are one value, a value leaves
the loop that repeats it, and what nothing reads is dropped, until a round changes nothing
(`crates/emmy-ir/ARCHITECTURE.md`). Statements are compared exactly and in the written order, and no operands are
reordered. A body keeps the order its passes wrote, since no identity reads one. What makes an optimizing step sound for
hardware statements is their declarations: a statement that updates storage in place says so (a cross-thread combine's
states, a fragment an `mma` accumulates into), a statement that writes a buffer says so (an async copy and a TMA load
write their slab), a barrier is ordered against every sibling, and a read of storage the body writes carries the version
it reads and the barrier it stands behind, while a read of storage the body never writes is one value throughout and is
shared across a barrier. An effect a statement does not declare is a wrong kernel: the slab of an async copy that did
not declare its write read as never written, and its drain left the chunk loop.

Three consequences shape every pass here:

- **A pass does not decide where a pure value stands.** Placement moves one to the shallowest scope that holds its
  operands; every other statement stays where the pass put it. An emitter whose place for a pure value was a measured
  choice makes it structure: a staged copy carried across the chunk loop's back edge has no statement that spreads its
  packed vector into names (where that stood decided how long the elements stayed live); its names are the vector's
  lanes, and each read takes its lane where it stands.
- **A name means what a statement binds it to, never what it is spelled like.** A name keeps its spelling until a
  second binder shares it, so a name another name implies (a loop's `<axis>_end`) is bound by a statement instead.
- **A pass that fuses statements reads the scope's ordering constraints, not positions.** The two halves of a load
  pair can stand apart with a moved value between them, and a vector's elements in any order. `Siblings` (`_siblings.py`)
  holds one scope's statements with their constraints: a set of statements can become one when no other statement
  must stand between two of them, and the fused scope is written back in an order that keeps every constraint.
  Load pairing and the vector loads and stores are built on it.

Vector loads and stores share one alignment proof over the complete flattened address. Every variable coefficient
and the constant base must be divisible by the vector width, and subsequent elements must be consecutive. An aligned
last coordinate alone is insufficient when an outer row has an odd stride. Unknown multidimensional layouts retain
scalar operations; split coordinates may still vectorize when simplification reconstructs an aligned flat address.
A strided loop's variable counts as a multiple of the alignment its start and step share, so a `coop/v<n>` lane that
starts at `lane * n` reads its run as one vector even though the variable's own coefficient is one. A subterm of
the flat address that is not a sum, difference or product (a gathered selector's sign wrap, a cast, a quotient)
counts as one unknown integer per distinct subterm, so a routed expert's selector-indexed weight run still proves.

`030_stamp_types` resolves element dtypes, including the common branch type of a `Select` used by later statements; its
rules are `stamp_types` in `ir/types.py`. A cross-thread combine is built before its state has a dtype, so it runs at
f32 unless its program names one; once the stamps give its states one integer dtype, the combine and its shared slabs
take that dtype, since an integer rounds past 2**24 through f32. It runs early because the passes after it read the
stamps and match one-operation values over the names the lowering wrote. `120_explicit_conversions` runs after them and
completes the types (`explicit_conversions`, same module): each operation computes at one dtype, every conversion is a
definition of its own, and a write stores a value of its buffer's element type. A `RegStore` epilogue is typed the same
way (`epilogue_conversions`), over the f32 elements of its accumulators: a float load is widened to f32 by a conversion
of its own and a select is f32, as the epilogue always computed. A conversion between a load and its reader would hide
the pattern the vector passes, the shared carry and the load reuse look for, which is why it is not part of `030`. The
body's optimization then computes each conversion once, at the shallowest scope that holds its source. `lowering/cuda`
checks the result (`check_input`, which holds `check_types`) on every kernel before it compiles one.

`117_unroll_loops` makes a loop in the body a loop in the code. A lowering site that wants a loop unrolled flags the
statement (`unroll`): the scalar tier's inner reduce up to 64 trips, a lane loop up to 16, the tensor-core chunk and
K loops at any length. `EMMY_UNROLL` is the budget those sites read: pinned, it replaces every site's cap, and `0`
flags nothing. The pass spends the flag. A flagged loop of at most 64 trips becomes one copy of its body per trip, the
axis bound to its value in each, a carrier the loop seeded seeded once ahead of the copies and each name the body
defines given a copy of its own; a trip only some threads run (a lane loop over a row its lanes do not divide) keeps
the loop's bound as the guard of its copy, and a guard the trip's value decides is dropped. A longer loop stays a loop
that runs up to 32 copies of its body per trip, and says it is `unrolled`. The two numbers are target facts
calibrated on NVIDIA's compilers: a 64-trip scalar reduce written out in full, a 128-trip tensor-core K loop as 32
copies per trip (all 128 copies are four times the machine code). A flagged loop with no static bound on its trips
(a symbolic extent, an early stop) stays as it is. A loop that takes copies of an inner loop's folds seeds its own
folds as a statement ahead of itself, since a loop seeds the folds standing in its body. The unroll itself is one
function, `_unroll.unroll_where`, which `047` calls for its short lane loops. The copies of
a loop inside the body are one loop where they load a cell in common (above). The body's optimization then folds each
copy's index and computes once what two copies share. It runs
after the passes that match loops and the statements in them, and before `120`: a copy reads its axis as a literal,
and a literal is typed by the operation that reads it. After it no statement carries the flag, which `lowering/cuda`
checks (`check_input`) beside the types.

`118_unroll_by_size` decides the copies of every loop no site flagged, so the code generator writes loops as they
are. Its rule and numbers are target facts (`emmy.compiler.target`), calibrated on cicc's PTX and ptxas's machine code
for `sm_120` across trip counts and body sizes. A body's size is the work of one trip: one per memory access, fold,
selection and branch, one more for an access whose address changes from trip to trip, and one per operation whose
value changes, a math function counting its instructions (`exp` 14, `log` 28, `sin` 88, `pow` 113, in the form `130`
will pick under the live precision decisions). A serial `Loop` of `N` static trips is written out in full when
`N·(size + 2) ≤ 480`, else steps `C` trips at a time, `C` the largest power of two dividing `N` with
`C·(size + 2) ≤ 199` (an odd `N` stays); a stepping loop left with at most four trips of at most 128 work each is
written out in full (`fused/norm-weight-linear-f16-computed-b`: kept rolled, its eight sibling loops each waited on
its own chain of fused multiply-adds). A loop over a symbolic extent takes `C` copies, the largest of 16, 8, 4, 2
with `C·(size + 7) ≤ 228` and none past a size of 89: a loop stepping `C` trips while that many are left, then the
trips left in blocks of `C/2`, `C/4`, … copies, each under its bit of the count, the last three trips a loop of one
copy when `C` is 16 (`_unroll._runtime`). A loop that copies share stands for as many loops
(`loops`) and has the limits of each: its size is divided by their number. Without this a walk shared by eight copies
was too big to unroll, and its rounds no longer shared the byte and the block scale that neighbours of a packed row
have in common. Only bodies of target-neutral statements are sized; a loop with a barrier,
an asynchronous copy, a shuffle or a fragment statement stays, as do strided loops over a static extent below 24
trips. How many copies a loop takes is a decision, and it moves under the `UNROLL` knob with `117`'s two limits.
Every loop the unroll passes leave stepping several trips says it is `unrolled`, and the PTX compiler marks it
`.pragma "nounroll"`: unmarked, ptxas writes such compact loops out in full (`qwen3emb/sdpa-s32`: 11,344 machine
instructions unmarked, 2,216 marked). A loop no unroll pass takes stays unmarked, and ptxas still decides its copies.
A loop already `unrolled` is taken no further, which keeps the pass idempotent.

`119_vectorize_copies` runs the two widenings of `050` and `080` again (`_vector.vectorize_loads`,
`_vector.vectorize_stores`, under the same decisions): the copies of a read along the axis are consecutive elements,
which cicc merged after it unrolled. A loop stepping `C` trips states its step, so the alignment proof holds on its
copies as on any strided loop; a remainder copy's offset is the launch's and stays scalar.

Register-partial merges use the same accumulator policy as streaming updates: selecting folds retain the input dtype,
while accumulating folds promote to f32. A merge reassigns the existing carrier and cannot change its declaration.
Integer algebra is always restamped from its typed operands, repairing a
stale float stamp that a structurally cloned, previously untyped body can carry. `050_vectorize_loads` /
`080_vectorize_stores` /
`095_interleave_loads` pack/reorder memory ops; `096_pair_ldmatrix_loads` fuses adjacent staged fragment loads. A run
of f32 elements moves as one access of two or four registers, and a run of f16 or bf16 elements as one 4-, 8- or
16-byte access (two or four halves, or 32-bit words that hold eight). A
`coop/v<n>` lane's run of fp8 weight bytes or packed e2m1 pairs reads as one 2-, 4-, 8- or 16-byte word (width 16
is tried for 1-byte dtypes only), each fp8 byte converting straight to f16 and each pair byte indexing the pair
table; a run that divides the reduce extent carries no bounds mask (the
modulo a mask spells blocks every vector load); and before grouping, a load index `(Y + r) / d` whose `Y` is a
non-negative multiple of a `g` dividing `d`, with `0 < r < g`, reads `Y / d`, so every element of a lane's run reads a
block-scaled weight's scale at the run's own index and the code loads it once (V100 width-1 fp8 down projection: 181 →
127 µs). On
modern atoms, two B `x2` loads become one `x4` (plain for N-adjacent transposed B, transposed for col-adjacent canonical
B). On Volta, adjacent A or B fragments under the derived crosswise/congruous layouts become one 128-bit shared load.
Copy fills and computed operand fills use these same coupled layouts and accumulator mapping.
The transform halves the staged drain's LSU instructions and is bit-identical; equal modern swizzle modes remain
pairable because their per-lane address XOR commutes with the paired lane map. A ring drain's row carries its slot term
and its fragment offset in one `+` chain, so the pair's row distance is read off the literals of the whole chain;
`097_widen_fragment_stores` stores four N-adjacent fragment cells of a `wgmma` kernel as one 16-byte row per lane
(`RegStore.run`): each cell's epilogue runs as before, then the lanes exchange packed column pairs with the next lane
and with the one after it, so lane `t` holds cell `t`'s eight columns — a quarter of the stores, every sector whole (on
the H100 the four-byte stores cost the Qwen3-0.6B s512 layer about 3.5 µs); non-atomic, unswizzled cells with no bound
on their columns only, a row past a bound of the rows not stored, and a destination that is not 16-bit keeps the four
ordinary stores;
`110_drop_redundant_syncs` collapses the defensive `Sync`s the
cooperative / shared-row templates emit (body-level only — a slab `Smem` decl flags `smem_seen`, so a load-bearing
prologue `Sync` is correctly retained; `with_bodies` preserves the cooperative tile's `block_threads`). A `Sync`
that stands after a store of one of the kernel's own buffers in global memory and ahead of a load of it is kept
too: it fences a cell another thread stored, which no shared-memory statement announces.
`112_fence_wgmma_slabs` puts a `ProxyFence` ahead of every barrier that publishes a slab a `wgmma` reads and the block's
threads filled, by a store or by `cp.async`: `wgmma` reads through the asynchronous proxy, and a CTA barrier orders
accesses of one proxy alone. The fence stands past the wait for the copies, one a round for all slabs filled in it. A
slab TMA alone fills takes none. The pass reads the statements, so it covers every loop shape and an operand computed
beside a TMA copy, and it refuses a product with no barrier past a fill it reads, or no wait past a copy.
A kernel with no grid axis is one cell. Its free loops are output sweeps like any kernel's: the sweep width
(`WORK=t<n>`, `ir/schedule/ARCHITECTURE.md`) shares them over a block's threads, every thread runs the rest and stores
the same scalar, and the materializer's barrier stands ahead of a statement reading a buffer another thread wrote. With
no sweep width the cell runs on one thread; the width is a schedule value the evidence picks, never a fixed spread.

`045_merge_select_loads` and `047_reuse_lane_loads` keep a cooperative row's reads to one per cell. A concatenation
lowers to a coordinate `Select` whose branches read the same buffers at different offsets, each clamped in range; when
the two branches' private chains are one computation up to their load indices (and at most one unary op on top of one
branch — RoPE's rotate-half negation), `045` emits the chain once with each load at `cond ? index_a : index_b`, the
branches' own clamps folded against `cond`. An effect between the two chains, a carried load, or a predicate or index
defined after the chains start refuses the merge. `047` then unrolls every lane-strided loop of at most eight trips (a
cooperative reduce's fold and its full-row projection: a 128-wide row at 32 lanes is four). The body's optimization
folds each trip's index against the lane ranges and keeps one load of each cell of a buffer the kernel never writes, on
either side of the combine's barrier, so the projection reads the values the fold loaded and a partner read resolves to
another trip of the same lane. Both are structural and carry no knob: they change no schedule and no identity, only the
emitted body. Every kernel buffer an input of the launch is read through the non-coherent path (`ld.global.nc`): a
launch's output never shares memory with its inputs.

`090_guard_reductions` propagates coordinate demand backward through pure scalar expressions and selects. A scalar
reduction whose result is read only under an enclosing-coordinate predicate becomes a zero-trip loop elsewhere. So
does one whose every term is its identity there: each term of a product over a padded operand is a select against
zero, and outside what was padded the whole sum is zero. Its identity seed stays outside the loop. Stores, synchronization, warp operations and predicates depending on values
computed later cannot be guarded this way.

This pass also supplies the coordinate-demand transform for transposed cooperative reductions. They guard their
collectives only with predicates independent of the swept output coordinate. Seeds, prologues and stores remain
outside the collective guard.

Memory and reduction peepholes (the vector widenings, the reduction guards, the load interleave, the fragment-load
pairing) always run and decide nothing a row records. Each skips a kernel it would not change.

`040_split_invariant_divides` replaces floating division by an axis-invariant divisor with a reciprocal and a multiply
when the division knob `FAST_DIV` is on (it follows `FAST_MATH`); the body's optimization moves the reciprocal out of
the loops it does not vary with. It runs after dtype stamping, preserves floating dtypes, and leaves integer or varying
division and explicit round-to-nearest f32 division alone. The latter protects FP4 encoding boundaries even under the
default fast-math regime. Structural body normalization stays independent of arithmetic policy.

`083_share_rescale_exponential` computes an online softmax's two rescale factors with one exponential. The recipe's
advance (`SOFTMAX.advance`) gives each side of a pivot pair `exp` of its distance below `gn = maximum(g, g_o)`; one
distance is `0`, so one exponential of the other gives both factors, and a select gives the factor of a side whose
pivot is not finite (`-inf` gives `0`, NaN gives NaN). Every factor keeps the bits the two exponentials compute,
whichever exponential and flush mode the kernel takes, so the rewrite is exact. It runs where the exponential is the
accurate one, which it saves for two compares and four selects; under `FAST_EXP` the exponential is one `MUFU` and
one multiply, fewer instructions than the selects, so the pair keeps both. It reaches the per-element folds, the
register and split merges, and a cooperative combine's merge. The recipe keeps
both exponentials: it is Loop IR, which every attention kernel's identity reads.

`130_approximate_math`, the last kernel pass, picks every approximate instruction a kernel runs. An approximate
instruction is an operation of the body, named after the exact one (`exp_fast`, `divide_fast`, `reciprocal_fast`,
`sqrt_fast`, `log_fast`, `sin_fast`, `cos_fast`, `tanh_fast`, `pow_fast`); no compiler flag picks one. Each class
follows its own decision: `FAST_EXP` the exponential, `FAST_DIV` division and the reciprocal (a division of one is the
reciprocal instruction), `FAST_SQRT` the square root, and `FAST_MATH` with `FAST_EXP` the functions no knob names
(logarithm, sine, cosine, power, and the hyperbolic tangent from sm_75 on). The reciprocal square root has one
instruction, the approximate one, in every regime, so it has no second form.

An approximate instruction is an f32 instruction. An operation is picked where it computes in f32 and stays as it is
where it computes natively in f16 or over integers, which is why the pass runs after `120` has typed the body. Two
operations are picked at a half too, and the type rules then compute them in f32 and round back: the exponential, by its
knob's own rule, and the hyperbolic tangent, whose native form (CUDA's `htanh`) is the f32 function on the converted
value. The pass walks the four places an operation sits: an `Assign` of the body, a cooperative combine's merge
(`WarpShuffle` / `TreeHalve` `combine_states`), a `FragmentApply`'s operation with its unary tail, and an `Assign` of a
`RegStore` epilogue, the stores grouped with it included, typed like one of the body. The one of a division of one may
be a constant the body names, as in the text of a `sigmoid`. It records `FAST_EXP` on the kernel for idempotence. Host
evaluation computes every approximate form as the exact operation.

A `FragmentApply` compiles to one operation per fragment register, at each element's own row and column (the ROW
operand the register's row of the pair).
