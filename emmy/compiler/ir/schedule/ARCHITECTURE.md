# Schedule model

`Schedule` is the generic immutable kernel × node × edge schedule. Node sites are non-negative integers and edge
sites are `(consumer node id, operand position)` tuples; a schedule contains no problem, target, path spelling, or
lowering facts. A concrete schedule family may carry derived lowering facts in a separate materialization type.

A schedule enumeration has two terms, and the interface names both. A `ScheduleProblem` is the problem and the
target factored into `Site`s — one per node in composition order, the kernel site last — beside the knob row it was
built with. A site offers the values it may take on its own, with no other site in view, as its own factors; the
interface names no option product, because a product object is the one thing every eager table is built from. That
is the SOURCE of every candidate. A site the row names offers the row's value alone, parsed and checked with the
same per-choice rules a catalog value passes through; a site the row leaves free offers its catalog. Nothing
downstream generates a candidate, so nothing has to filter one away.

`ScheduleContext` is the immutable compatibility prefix `c`: what earlier sites decided. It owns the compatibility
between sites and nothing else. Its defining operations are a lazy frontier and composition:

    for pick in context.extensions():
        next = context.extend(pick)

Every context prefix and extension is a `Schedule[KernelT, NodeT, EdgeT]`; a non-`None` kernel marks completion.
`extensions` yields the next site's options that compose with the prefix; `extend` composes one and returns a context
containing the composed facts, leaving the original unchanged, or raises `ScheduleRefused`. `random_step(rng)` is
the third operation, one option `extensions` would yield, already composed, or `None`: the step of a random descent.
It costs what it touches: the default materializes the frontier and extends one pick, which is right only where the
frontier is small by construction (the cut pass's structural choices), and a
family whose frontier is a product of factors draws factor by factor, deriving only what the draw reaches and never a
site's product.
`extend` is also the validation boundary for a complete classic schedule supplied directly by a pinned golden, even
when that assignment was not emitted by `extensions`. The generic `schedule(context)` recursively composes those lazy
frontiers and yields only complete schedules. Recursion is the generic Algorithm 1 traversal; consumers do not write a
family-specific visitor or feed contexts back themselves. The driver knows no concrete family, pipeline fork type,
site order, or enumeration slice. `narrowed(row)` is the one way a row enters after construction: an EMPTY prefix over
the same problem with the row installed, which is what a descent that already holds a row asks for before expanding
anything. Strict narrowing marks only the supplied codec keys as exact; inherited peer-kernel pins keep their ordinary
tolerant reading. A row narrows WITHIN the live hand pins and never lifts one: where an evidence row and an
environment pin name the same site with different values the site keeps the pin's, no leaf equals the row, and the
descent that followed the row re-decides. A recorded receipt of the same kernel used to win that disagreement, so an
`EMMY_KNOBS` fast-math pin silently deployed the standard receipt. The pipeline's generic schedule-fork adapter
preserves the same contexts as deferred search branches without adding compatibility logic.

Classic sites additionally expose their independent factors — a node site's `nodes` and `edges`, the kernel site's
`kernels` — and `ClassicProblem.bound` reports the size of their product without building it. There is no product
OBJECT: the sites are the factors, so a type holding a copy of them would be a second answer to one question. Tests
build the literal product themselves, and a bounded test hands the sites hand-written factors by subclassing them
(`tests/compiler/helpers.literal_classic_context`), which is the only way to offer a site values it did not project:

    D(p, t, row) = K × ∏ N(node) × ∏ E(edge)      # what the sites offer, under the row
    Algorithm 1(p, t, row) = {a ∈ D(p, t, row) | extend(c + p + t, a) succeeds}

`ClassicScheduleContext` evaluates the compatibility term; the problem's sites ARE the domain term. Its frontier may
omit a pick when `c + p + t` proves that no completion exists, but repeated generic expansion must enumerate exactly
the accepted set in every node traversal order. A row never changes the compatibility relation and is not inspected
by the generic traversal: it changes what a site offers, and only there.

Reusable leaf choices such as `Work`, `Tile`, `Reduce`, `Stage`, and `Raster` contain neither sites nor target facts.
The `TileOp` **is** the site index — there is no second object over the same term. Whether a bilinear site takes
`TILE` and `STAGE` at all (`contracts`) is the tile's question, since it needs the kernel's extents: a pair whose
role-less side shares a coordinate with the other side qualifies only while that coordinate partitions the reduction
(it composes with the reduction index) or the role-bearing side's reads are value-dead in it (a merged weight's
reshape residue); a B that changes with the row it is contracted against is no slab per tile. It derives stable
node ids,
operand-edge sites, each site's projection or reduction view, and each contraction's schedule-independent
`ContractionFacts` — its effective K axis, computed-A cone seam, nested producer, and fragment need. The seam
(`cone_seam`) splits the cone's edges at the K axis into a row-invariant prologue, a per-chunk statistic (a reduce
that reads K only through one block guard, such as a grouped activation scale's maximum) and a per-cell body. Only
external reads cross these parts; a value defined inside the consuming body is not bridged. Equal folds shared by
the edges of one part lower once through `Body.coalesce`: attention's output and row sum do not redeclare the same
states in a replicated fill, and two row-invariant edges over one norm statistic do not fold it twice in the stat
prologue.
`ir/schedule/views` supplies the vocabulary (`node_view`, `Projection`, `Reduction`, `Contraction`,
`ContractionFacts`) and the one derivation that is not a projection of the site table, `contraction_facts`; the tile
layer reads through them. The composition context publishes the schedule-facing API (`node`, `site`, `operand`,
`producer`, `incident_edges`, the key spellings) and does not re-export the kernel's structural members under second
names. A contraction view belongs to a node site and expresses its operand roles as edge positions, and is not
another Fold node. A concrete codec alone translates integer and tuple sites to wire spellings.

The node list is the one walk, `ir/tile/path.sites`, deduplicated by object identity. That walk yields a `Site` per node
— the term, the axes in scope, the departures that reach it — so the schedule's integer ids and the cut pass's scopes
are all readings of one traversal and cannot drift. Operands are visited in stored order, which formation orients (a
contraction's A first). The departures are the site's route, which spells a site of an ambiguous family
(`TILE@map.1/inner`).

**Every derivation memoizes on the ROOT, not on the wrapper**: several `TileOp`s exist over one term across a
lowering, and a cache on the wrapper silently re-derives per wrapper. `schedule_nodes`, `schedule_views` and
`contraction_facts` all key their memo on the Fold root, and the `TileOp` properties are accessors over it.

## Classic schedule

The classic family is the `classic/` package, one role per module: `schedule` (the choice types, the sites' wire
spellings and keys), `refusals` (every per-choice legality rule), `sites` (the source),
`context` (the join), `codec` (the wire boundary) and `materialize` (the lowering boundary). Imports flow in that
order and nothing in the package imports the tile package at module level, which is what lets `ir/tile/ops` read
the choice types and key spellings through the package. [`classic/ARCHITECTURE.md`](classic/ARCHITECTURE.md) holds
this family against the best known hand-written kernels: which a row reproduces, which it beats, and where the space
has a gap.

`ClassicProblem` (`classic/sites`) is `p + t` and the row: the unscheduled TileOp, its target, and the knob row
whose values its sites offer where it names them. `ClassicScheduleContext` is the immutable `c + p + t` prefix over
that problem. Everything a schedule choice cannot change is derived from the tile and the target and memoized on the
term it derives from — a contraction's `ContractionFacts` on the Fold root (`TileOp.contractions`), the packed operand
readings, the placement and the three site relations the binder dictates (`shared_roots`, `chain_pairs`,
`nested_tiles`) on the TileOp, and a site's catalog and a node choice's supports on the problem, in one table every
problem narrowed from it shares. Nothing in the table reads the row, the precision policy or the paged buffers: a
narrower policy takes the catalog's plans of its own atoms, and a paged buffer drops transports from it. So a site has
one catalog a compile: the schedule fork narrows the problem the kernel's walk holds, and a draw narrows the fork's to
every golden row of its card. The compatibility rules —
worker inventory, physical-axis agreement, fragment seams, the shared-root, chain and nested-tile rules — are stated
in `refusals` beside the
per-choice ones, as one function of a pick and a RELATION: what a prefix has decided that those rules read (the
inventory it claimed, its axis and fragment agreements, and the decided nodes only where a rule reads them — every
one while no inventory is claimed, all of them at a shared root, a chain member or either end of a nested tile).
The context carries that
relation and composes it; the kernel-level rules (raster eligibility, resource limits, the producer band) stay with
it. A node site holds one record per node choice with the facts that are the tile's alone — the inventory it
claims, its placed geometry and axis agreements, the seam claims that read no transport — and, derived only when
asked, the choice's supports: the choice paired with each transport its own catalog offers (`stage_candidates`)
that resolves (the stage resolver, the plan and budget refusals). The site's edge catalog is the union over its
choices, so a row can name any of them, but a choice never takes a transport another choice brought: the 8-deep
ring is wgmma's alone, and an mma tile that drew it made a leaf the row-narrowed descent could not rebuild. A
transport that takes an operand's base address never feeds a paged one (`ClassicProblem.paged`, the graph's
`cuda.paged_buffers` hint): TMA encodes the address on the host, and cp.async's per-thread addresses cannot
resolve a page per element, so a buffer of several pages loses both. A prefix filters the site's choices by those
tile-level facts, one
filter per relation kept on the site, so prefixes that decided different nodes but agree on the facts read one
answer; on the kernels measured that filter alone finds every dead prefix. The supports of the choices it admits
are then filtered by the one claim a support completes, its transport's K slab at an ordinary seam. `extensions`
reads that whole frontier; `random_step` never does — it draws an admitted choice, keeps it as often as it has
admitted supports and takes one of those, so the draw is uniform over the frontier's (choice, transport) pairs while a
descent derives supports only for the choices it touched; a choice with none leaves the draw. It composes the drawn
support without `extend`'s re-check, which would repeat the admission the draw just made. In a large kernel only a
handful of sites have a choice. A site with one support, every value off and nothing claimed, is settled
(`ClassicNodeSite.settled`): no rule refuses it and none reads it later, so a walk and a draw decide all settled sites up
to the next choice in one step (`ClassicProblem.settled_run`), and a relation holds only the decided nodes a rule can
read. The generator moves as if each were drawn alone, so a seed names the same rows. A hand-pinned transport no choice
resolves raises with the rule's message the first time a prefix reads the site. Kernel picks form the final frontier: the kernel site's catalog is what the node sites'
choices imply, so it is the last site. The fragment-seam relation has no pipeline-side copy.

A pointwise map's site reads a catalog of its own (`map_tile_moves`): the per-cell form and the register strips that
hand one thread 2, 3, 4 or 8 contiguous inner-axis elements, each offered when it divides a static inner extent. It
is not the scalar-contraction ladder, which stops at 4 because a contraction's strip also carries accumulators; a map
holds none, and sharing the ladder once dropped the 8-wide strip a recorded QK-norm row deploys.

A cooperative reduce's inventory is `t<coop>`: one CTA of `coop` threads per output cell. Where `coop` is at most a
warp, the combine is a lane butterfly that stays inside the cell's lanes, so the kernel site also offers the packed
inventory `t<coop>x<cells>` (`packed_works`), a 128-thread CTA holding several cells; the flat thread decode already
hands consecutive cells to consecutive lane groups. `REDUCE=coop` reads its width off the inventory's first unit.
Packing needs every operand read straight from gmem: a staged row is one CTA-wide slab per cell. A node prefix spells
`t<coop>` and the packed leaf grows it at an `x` boundary, which `Fork.admits` accepts for `WORK`.

The native block-scaled FP4 stage copies codes and scales in complete K-contiguous rows. A runtime activation
row extent is legal for cp.async: the shared-memory fill clamps both copies to the last valid row, and output
stores mask padded rows. The row count does not change a copy's K-inner stride or alignment. TMA requires a static
row extent because its box transport does not use that clamp. Runtime row counts must be positive. With a static
unit N, the shared-memory fill clamps every padded row to the sole input row, and the output stores mask the padded
columns. This masked N is legal for cp.async: padding never changes a K-contiguous copy's address or alignment.
Other masked N extents and masked TMA boxes remain unsupported for this stage, though an ordinary warp tile's TMA
and cp.async stages take a masked N when B is N-major (its box rows past N read as zeros, its copied rows clamp).
K and the code/scale spans must still satisfy the stage's divisibility and 16-byte copy alignment rules; the ring
may finish after any whole K tile, including a partial cycle of its depth.

Classic domain projection, move catalogs, packed-operand readings, staging resolution, materialization, and
compatibility all live in `ir/schedule`. The sites are the only source of choices; pipeline search neither defines
nor filters them. `ir/schedule` may import other IR modules but never the pipeline layer. The pipeline retains only
knob/pin reads (folded into the row), pool identity, sampling, and the generic lazy-Fork adapter.

A warp tile's widths are powers of two register columns, and beside them the widths that fit the output's blocks to
the card (`catalog.fitted_columns`). A card of C SMs runs a kernel's blocks in whole passes, so its busiest SM computes
as many blocks as there are passes. For each number of passes the narrowest block that still fits leaves that SM the
least work, and such a width is offered where no wider one leaves it less: 176 columns for a 512 x 8192 output on 188
SMs, in blocks of 128 rows, and none on 128 SMs, where 256 fill the card. A width is a whole number of loads: one
shared-memory load fills two register columns (`COLUMNS_PER_LOAD`), so an odd count pays for a column it does not
compute, and a `wgmma` tile grows by its instruction. The `wgmma` instructions of 96, 160 and 224 columns are offered
at those widths alone, where one fits: 96 for a 512 x 3072 output on the H100's 132 SMs. They do not read a B with N
along its rows, a stack of swizzle atoms of 64 columns (`_wgmma_width_refusal`). The rule reads the output's sizes (a
symbolic one at its hint) and the card's SM count, so another card or another size is offered other widths. A row may
name any width the fragment budgets hold.

A 1-byte scalar A (either FP8 format, `u8`, `bool`) paired with a 16-bit B rides the shared-memory compute fill. The
fill stages its bytes as they are stored, and the `mma.sync` fragment loads convert each one to the atom's 16-bit type,
as they already do for a 1-byte B. A `wgmma` descriptor and Volta's paired layouts would read that slab as 16-bit
values, so those atoms refuse such an A, and a `wgmma` atom such a B. Two 1-byte operands of one dtype keep their
byte-atom choices. The new schedules sit beside the scalar ones, and evidence chooses among them.

Fragment epilogue legality checks lowered work outside roots the binder can compute together, including boundary stores.
A grid's free axes are already bound during that check, including a unit row that only an output store reads.
A sibling reduction or a contraction whose output cannot be partitioned remains work the epilogue must execute. Its
loop excludes tensor-core atoms before ranking, avoiding repeated materialization refusals.

A reduction domain is projected from node and kernel facts alone, so the shapes the kernel factorizer cannot bind are
decided once, at the offer, and never dropped from a priced row later. The partition catalog is offered on the reduce
nodes the binder builds the kernel around — the roots it peels from the root projection (`ops.kernel_roots`: a tiled
contraction's root, every one of them for a multi-output kernel, else the first operand) and the folds those roots'
cones close over (`ops.chain_members`, which the binder's chain arm strides around one shared lane axis). A reduce
NESTED under one of those lowers serially inside its reader, so it carries the serial fold only, as does a node whose
reduce, or a projection the binder peels it out from under, reads a boundary store's output sweep. A sweep the grid
does not bind is a loop of the block, and a contraction whose output rides it takes the grid tile there, walked by
that loop (`Sched.swept`), a tile over a sweep: its cells are
the block's threads, inside the loop of steps where the kernel runs its recurrences itself. Each side tiles the one
sweep coordinate of its own operand (`Sched.mn_of`): one sweep axis, or several that every index entry of the operand
reading any of them reads as the digits of one coordinate (`address.digits_of`: each once, the lowest at a multiple of
one, each next at the product of the extents below it). The tile takes such a coordinate as one axis over the product of
the extents, and the binder rewrites the tile's own cell with each digit read off it, which the bounds fold back to the
coordinate in the operand's index. A side with no coordinate takes no tile. Every other sweep of the region, a batch
both operands index or a sweep beside the two, is a coordinate the tile's cells share: the binder lays the tile where
the outer side's loop stood and writes each such loop inside it around the tile, in order. The tile binds its own
region, never the kernel's root, so the shared-root rule does not count it, and it is offered only where that region
stores its cells once (`ops.swept_projection`, the binder's own reading): a region that loads what it stores carries a
state's steps inside the sweep, where a tile walked outside them would never see them. One tile writes the region's
stores, and every other product of the region is folded inside its cells, so of two products in one region the context
offers one a tile. There is one tile and two things it can be laid over: the kernel's `WORK=w<m>x<n>` is the warp grid
of the grid tile and of every tile over the sweep,
read the same way, `TILE` is spelled the same, and the scalar sweeps share those threads. Its cells are the block's
threads, so a kernel with no `WORK`, which shares out no sweep, takes none. Its K loop runs once a block of it and once
a round, and a ring feeds it as it feeds the grid tile, with one difference. A ring's last chunk prefetches a copy
nothing reads, which a grid tile's single K loop never waits for. Over a sweep the next round fills the same slots at
once, so the binder waits for a cp.async copy left in flight at the end of each round. A TMA copy arrives on a barrier
the next round initializes again, so TMA feeds a tile over a sweep in one slot. TMA reads no buffer the kernel stores
itself at any site: the box copy reads in the async proxy, and nothing fences the generic stores ahead of it. An
observed root without a provider chain also offers cooperative widths up to one warp, with no register partials or
transposition: the materializer retains every inclusive prefix. A scan over a product takes no tile: a tile folds
its cells' partials apart, and the store of the running sum reads every round. Whether a fill takes a root's cone over is the
SCHEDULE's answer and not the term's, so a contraction a tier could fold whole still offers its own row statistic the
member catalog: the untiled tiers bind it as a fold beside the root, and reading the tier off the term left a
cooperative reduce evaluating a 16384-wide statistic once per thread. The contraction per-cell tier reads that same
projection, so a contraction inherits those readings rather than restating them. A deferred split's finalizer is another
root fold: it offers the same legal serial, register-partial and cooperative choices over its workspace states. Their
cost is measured; the number of partial states does not restrict the legal domain.

Three binder facts are relations between sites rather than node domains, so they compose in `extend` beside the worker
and physical-axis agreements. The binder builds a kernel around several scheduled roots only where the projection
partitions its outputs by root (`ops.projection_regions` — each store reads exactly one root's region); where it does
not, one root is the kernel's root and every other reduce lowers serially, so the context refuses a second scheduled
root among those roots — an output tile, or a cooperative or ILP reduce, since `TILE` and `REDUCE` both select the
root the binder builds around. The row that tiled both — a gate/up projection whose one output reads both channels —
used to be offered, ranked first, and refused at materialize; the row that cooperated on both — DeepSeek V4's
`k_div_35_reduce` — was accepted while the binder honoured neither, so its measurement belonged to the serial kernel.
And a chain binds only in the binder's
untiled arm, so the context refuses a partitioned chain member beside an output-tiled root: there the fill evaluates
the cone per cell, statistic included, and the member's partition would realize as nothing — an unreproducible pin
rather than a refusal. And the binder lowers a `TILE` below a reduce only inside a kernel root it output-tiles (a
node the binder builds the kernel around, `ops.kernel_roots`), that is, lowers through the tier that tiles its
`(m, n)` output — and even there only where that tier folds the nested site: the chunked carrier's score, under the
tensor-core tier. Any other root lowers its subtree serially, an output-tiled one evaluates any other nested site per
cell in its fill, and a reduce the binder does not build around (a norm statistic beside the root that recomputes the
root's product) is lowered serially whole; each would drop the tile. So a site below a reduce that does not fold it
offers the untiled plan alone (`nested_tiles` records which pairs fold), and a folded score takes a tile only while its
root takes a tensor-core one, checked at whichever site of the pair is decided second. The NVFP4 scale — the maximum over each 16-element NVFP4 scale group of the gate/up
contraction's output — used to be offered such rows, the prior ranked one tiled variant after another first, and the
greedy compile spent a whole resolve (one pipeline pass over the whole program under the current blocklist) on each
refusal at materialize until its retry budget ran out. The rows that tiled a contraction nested under an output-tiled
root were accepted and built without the tile, so their measurements belonged to another schedule (the Qwen3.8 NVFP4
gdn16 recurrence piece stamped two nested tiles and a TMA stage, and ran serial per-cell loops).

A site below a reduce takes no `STAGE` either (`nested_sites`): the binder reads a transport only at the root it
builds around, and the chunk tier stages its score's operands through the carrier's own. A score's stage used to be
offered, and every value built the same kernel. That also exempts a warp-group score from the rule that a `wgmma`
tile needs a shared-memory stage: its descriptors read the carrier's slabs.

A site with one legal value spells no key. What a site offers is its own catalog on the kernel's card, never the
composed space: the kernel, its states and the card with no row, read under the widest precision policy
(`sites.site_offers`), so the offer depends on neither a pin nor `FAST_MATH`. A key is spelled where its offer has more
than one value (`schedule.unspelled` is the one place that rule is read). The walk of a kernel's decisions holds each
term's problem and its sites' offers per card (`_row.kernel_offers`), joined over the kernel's terms; the schedule fork,
the codec, the restamp and the featurizer all read it there, and none of them builds a problem of its own. The codec writes a row without its one-value keys and reads
one back with them; a row that names a one-value site at another value (a row-only atom a pin names) keeps the key.
Under a narrower policy a site that spells a key may be left one value: that is by design, since the key says what the
site offers on the card, not what one regime leaves of it. The featurizer reads each site of the walk at the value the
schedule takes there, the row's or the site's one value, so a feature is a function of the schedule, whatever keys the
codec spells.

Every value a site offers is one the kernel builder reads, so two rows of one kernel never spell one schedule twice.
Where the builder reads only part of a value, the offer keeps one spelling of it and refuses the rest:

- A chunk score's tile spells the score's own cell at an f32 accumulator and, on an `mma.sync` cell, no K chunk
  (`chunk_score_tile`, checked at the fragment seam): the tier runs the score at f32 on the carrier's cell, or on a
  warp-group score's own instruction, and covers its whole contraction in one pass.
- An output-sweep width (`output_sweep_works`) beside a reduce the binder builds around: the binder spreads a sweep
  across `WORK` threads only on its unpartitioned arm, and a register fold claims no inventory, so the width beside it
  went unread. A map's register strip keeps the arm.
- A grouped `RASTER` on a tile with one block along the side it groups (`gm` the M blocks, `gn` the N blocks): the
  block decode renders the flat order, so a support offers an orientation only where its placed tile spans that side
  in more than one block.
- A ring deeper than its stream (`shallowest_stage`): a static K loop keeps `min(depth, chunks)` slots, one below two
  chunks, so the offer keeps the shallowest depth the builder builds alike — the same slab width (the scalar resolver
  narrows its chunk to honor a depth) and, on the chunk tier, the same answer to whether the ring is a single slot.

`ClassicScheduleCodec.canonical` maps a row spelled before such a rule to the row the offer spells for the kernel it
builds; `golden restamp` applies it to every stored row.

A CHUNKED carrier's seam is stricter than an ordinary consumer's. The ordinary need tolerates an untiled producer;
this one is built on the fragment, since the chunk's score IS the producer's tile — so the producer must be
warp-tiled at the same atom, one warp column wide, with the chunk as its N tile and the same register rows
(`_fragment_agreements`). That equation is FlashAttention's own shape, and stating it here is what keeps the tier
from being offered a row its emission would have to ignore. The chunk is the consumer `TILE` atom's K width, not a
staging slab, and must contain a complete logical C fragment so its score can repack into the paired contraction's A
operand. Coordinate masks remain eligible only when their complementary branches form an additive cell mask, whose
predicate reads the score's coordinates and uniform values (a position loaded from memory) and nothing else.

The tier also demands the score's own contraction extent be STATIC: the chunk covers it in one pass and holds a query
fragment per atom-K step, so a symbolic extent there has no step count to hold them at. And the ATOM it names is the
EXPECTATION's — the score keeps that atom's f32 sibling (`wide_accumulate`), so the reduced-accumulate cell can run
the expectation's mma chain at the consumer-die full rate without moving the softmax's running max and denominator off
f32; the chunk partial promotes into the f32 carrier once per chunk, which is the promote cadence. The streamed
value selects the multiplicand dtype — except a 1-byte one, which takes the 16-bit families, since the weight
repacks from f32 registers into a 16-bit fragment whatever the value stores and the value converts per element in
its fragment load: gmem-direct, or on cp.async from a byte slab (`chunk_slab_dtype`); the score's wider accumulator
does not select a different atom family. How many
register columns of those partials are live at once is one rule the offer and the emitter both ask
(`chunk_partial_columns`): the whole row while the thread's register envelope holds it, else one column pair. At head
width 256 the row is 32 fragments, and with every partial live beside the carrier and the hoisted query the thread
needs 260 registers against 255; the register budget counts the pair there, so the reduced-accumulate expectation is
offered.

The tier's other refusals (`_chunk_refusal`) are the same kind of statement, and two of them are about the score's own
PREFIX — the carrier's lift cut to its score role, which is where an SDPA mask lands. Only what reaches a fragment
loader needs a gmem address: whatever supplies the pivot, and the streamed value. The prefix's remaining leaves are
read once ahead of the chunk loop, so a mask's fill / zero constants may be a computed pair with no slab at all, and
its statements may include a `Select` on the score fragment's OWN coordinates, which the emitter evaluates per element.
Both were blanket refusals, and either one sent a masked attention target to the scalar tier whole. An operand with
no free axis is uniform, as it always was, and so is a leaf that holds nothing but loads indexed by no coordinate and
values computed from them, the carrier's own coordinates and literals (`Fold.uniform_leaf`): the coordinates fold
into the mask's predicate and the rest is read once. That
is how a mask the loop lowering hoisted over the row axis — the row alias beside the position, or the position
times a constant where the rows fold a group of query heads — keeps the carrier bilinear and the chunk tier offered. An alias is any `Let` over the coordinates and the cell-uniform names, so a key
split's piece, whose sliced lift binds the absolute key as the partition times the slice length plus the slice
coordinate, folds that expression into its predicate. The cell-uniform names (`cell_uniform`) are what the carrier's
uniform leaves expose, the coordinates the launch fixes per CTA — the contraction's batch axes and a key split's
partition — and the symbolic extents, read off the kernel's axis table so the gate and the emission agree.

A `wgmma` atom is a 16×8 warp sub-cell like `mma_m16n8k16`, but its instruction is issued by four M-adjacent warps over
64 rows and N columns, so `_wgmma_refusal` narrows the row it can hold: a `w<4k>x1` warp grid (the unit decode is
N-fastest, so contiguous warp ids stack along M), one fragment row per warp (`f1x<C>`, a second row would sit 64 rows
down) with `C` a multiple of N/8 (whole instructions along N), a `k4` chunk (one 128-byte swizzle row per descriptor)
and a shared-memory stage on every operand (the instruction reads descriptors, never fragments). The unpinned catalog
drops such rows; a pin raises with the rule's message, and the tile check runs before the stage check so that message
wins. A `wgmma` also holds its whole accumulator in registers at once, so it cannot spill: `_wgmma_register_refusal`
refuses a row whose accumulators, plus the registers a lane keeps beside them (descriptors, addresses, ring counters),
exceed the per-thread register envelope its CTA size leaves — ptxas would refuse that kernel.

The FP8 `wgmma` cell folds 32 elements of K, the same 32 bytes, and its instruction has no transpose bit, so
`_atom_refusal` offers it only where B is stored along K. Its unit keeps about 14 bits of a running sum and cuts toward
zero, whatever register it writes (`AtomKind.sums_in_parts`), so its sum ends every 64 terms, twice a chunk, and is
added to an f32 accumulator beside it, as the f16-accumulate cell's is once a chunk. On an H100, 64 is the longest sum
that kept every output of a 5,120-term product within the strict check. That takes twice the accumulator registers, and
no group stays in flight across a chunk (`STAGE` `/p2` is not offered).

`stage_moves` offers the `STAGE` product of transport, ring depth and register depth. A node's stage filter keeps the
8-deep ring to `wgmma` tiles, the only ones it has paid on; elsewhere it would only multiply the candidates every
compile prices.

The synchronous fill checks copied-operand cover when constructing its slabs, including materialized multi-channel
contractions. A copied N-contiguous slab needs complete N tiles: clamping a vector's start to the last scalar breaks
alignment and crosses the row. A transposed B copies along K and can clamp whole outer N rows. Dividing tiles remain
available on the same fused contraction.

A vector copy (cp.async or the blocking vector load) moves `copy_width` elements from where the slab's load index puts
them, so its gmem address must start on that width. Every stage resolver that offers one for a stored operand proves it
first (`vector_copies_aligned`): the operand's whole flat address, with the copy axis at any copy start, must be a
provable multiple of the width. A slice's offset, a row stride off the grid, or a copy axis split across dims at a pitch
off it leaves a term the proof cannot clear, and the resolver declines the copy; a dense reshape's quotient and
remainder recombine and pass. The warp tier's plain, packed and block-scaled stages, the scalar tier and the compute
fill ask it, and so do the chunk tier's key and value and the query a warp-group score copies (a query off the grid
keeps the `mma.sync` score). A TMA box takes element coordinates and needs no such proof of its address. It needs one of
its start: a swizzled box wider than a swizzle atom (128 bytes) is copied as whole atoms, so the box of every operand
must start at a provable multiple of an atom along its inner dim (`swizzled_box`). A weight read from column 8 on would
otherwise be copied from column 0, a wrong product that nothing refuses. A box is a whole rectangle too, so an operand's
coordinate moves one element a step along each dim (`_tma_operand_box`): one read at every other row has no box.

`TileOp.stage_edges` offers a transport at every operand of every contracting site, a chunked carrier's included — which
tier then puts which operand on a slab is the tier's own business. A chunked site's `Stage` does not spell its chunk
(the resolver derives `bk_elems` from `Tile.bk`), and one transport covers BOTH operands the carrier streams —
`chunk_key_stage` says whether the score's key joins the value on the ring, and the resolver sizes the ring at both.

A row — a hand pin from the environment, a golden row a descent follows — reaches a site as the value it names,
never as a filter over a catalog. A site the row names by its exact codec key parses the value and checks it with
the same per-choice rules its catalog passes through (the atom, chunk and plan refusals, the catalog's own grid and
budgets, membership in the reduction and transport catalogs), so a row can select a value the catalog would have
offered and never manufacture one. A named value the site cannot take empties the site and the kernel enumerates no
row — the loud direction; under `validate_pins=False`, the reading a row published across the peer kernels of a
multi-kernel target takes, the site keeps its catalog instead. A warp-group tile its grid cannot feed, a transport
the card cannot run, a hand-pinned transport no support resolves, and a `TILE` pin naming a site (`TILE@<route>`)
the site does not offer raise with the rule's own message (`loud_pins`). So do pins that keep more of the kernel's own
buffers in shared memory than a block has room for (`STAGE@s_<hex>=d1/smem`), or name one beside a `WORK` that shares
out no sweep, in a piece of a cut too, since the key names a buffer by its content. The descent's `with_row` turns that off: a stale row is answered by an empty site and the
caller re-decides. Strict complete-row decode does not take that tolerant catalog fallback: once parsing or an intrinsic
check fails, the empty site is returned without walking the catalog.

A kernel-scoped hand pin remains partial: every named value must realize, while unnamed families retain their
catalogs. Exact replay applies to the supplied keys of a complete row followed from evidence, not to an ordinary
hand pin merely because it names one kernel. Omitting `WORK` from a reduction pin therefore leaves worker selection
open; an impossible named worker or reduction still refuses.

A bare pin on a kernel that spells its family per site is a DISJUNCTION over those sites: one carries the value and
every other is OFF. That is the reading `knob.realizes` gives a bare key, for the evidence pick and the pin gate alike,
so a row measured under a bare pin reads back the same way it was pinned. Each such site therefore offers the pin's
value beside OFF, and the completed schedule is asked which site carried it (`unrealized_bare_pin`) — the one place
in the enumeration where a pin is decided across sites rather than at one. Reading it as a conjunction instead makes
it unsatisfiable on exactly the kernels that need it most: attention spells `TILE` at its score contraction and at
its chunked value channel, and no schedule carries one mma tile at both. On a kernel with a state and an operand
site, a bare `STAGE` pin says the same: one of them carries the value and every other keeps its value OFF, a state's
OFF being direct, in one launch. A value only a state takes (`d1/reg`, `serial`) can only be carried there.

The precision policy (one flag of the problem per atom gate, `space.ATOM_GATES`) filters the CATALOG: an
f16-accumulate, FP8 or TF32 atom is offered unpinned only where the compile allowed it. The TF32 atoms are the cells of
a product whose operands are all f32; an f32 operand beside a 16-bit one keeps the 16-bit cell that converts it. A
product of f32 operands is offered the bf16 atoms too, every operand rounded to bf16 in the compute fill, and the gate
of that offer speaks for a node, where the others speak for an atom. The priors' reading of tensor-core eligibility
counts none of the cells of a product of f32 operands. A hand pin naming such a tile is an authored, legal choice and
bypasses the policy; a row a descent follows (`with_row` — measured evidence) does not, so an FP16-accumulate row
recorded or measured in the standard lane cannot deploy there. Likewise a transposed raster (`gn4`, `gn8`) is never the catalog's own offer and is taken only
where a row names it. The split TF32 atom is taken the same way (`AtomKind.row_only`): it trades no precision, so no
gate speaks for it and a followed row deploys it in either lane, and the priors cannot tell it from the TF32 atom, so
no enumeration offers it.

`ClassicScheduleCodec` is the concrete strict wire boundary. Its public encode and decode operations validate through
one `ClassicScheduleContext`; private syntax-only parsing and encoding let graph reconstruction attach materialization
before the `TileOp` constructor performs that same validation once. It owns canonical complete-row and prefix-delta
encoding for `WORK`, `TILE`, `REDUCE`, `STAGE`, and `RASTER`. There is no codec base class: a second schedule family
should demonstrate any shared codec contract before one is extracted.

A complete classic hand pin is decoded through that same codec before the compatibility frontier is traversed.
Pins addressing a peer kernel's sites do not prevent direct decoding. A refused row keeps the ordinary peer fallback.

Transposed cooperative reductions use 32 output lanes by default. Volta's catalog also offers `coop-t/n8`: eight
output lanes, with the remaining threads partitioning the reduction. `/v<n>` still names adjacent columns per lane.
On an ordinary `coop` band, `/v<n>` names the adjacent reduce elements a lane reads per step, so a contiguous operand
reads as one vector; the lane strides by `coop · n`. A prefix scan does not take it: the scan keeps one inclusive
state per lane. The catalog offers every plain band's runs (`COOP_RUNS`), and the prior reads the run
(`D_reduce_run`), so a band and its runs rank apart.
Both layouts use the same reduction choice, codec and materializer. The worker count is divisible by the output lane
count.

The structural cut phase runs before any schedule is composed. The single `030_cut` pass reaches a fixpoint over two
ordered domains: seam placement first, then cross-CTA reduction splitting. Every successful choice and
fresh piece re-enters the same rule. `030_cut` presents its restricted structural frontier through a schedule context;
`040_schedule` supplies a `ClassicScheduleContext`. Both passes use the same generic `schedule` traversal.

## Storage of a carried state

`STAGE` names where a site keeps a value it reads more than once: an operand reused along an axis, or a buffer of
the kernel's own (a state's slots, a kept value). A kernel with such buffers has one more `STAGE` site for each, at
its content (`s_<hex>`: the recurrence a state stores, the nest that stores a kept value; `TileOp.state_routes`,
`classic_state_keys`), never bare and never a position, so one state is spelled one way whatever storage it takes and
whatever its buffers are named. The kernel is offered on its terms
(`_row.schedule_terms`), and the storage says which. On the kernel itself its steps run inside one launch, and each
buffer takes a storage of its own: direct keeps it in global memory, and `d1/smem` in the shared memory of the block
that owns it, at the cells one block holds (`own_shared_shapes`: the positions a free axis fills, alone or as the
digits of one coordinate, the same in every store and load, dropped). The schedule offers a buffer `d1/smem` where one
block owns those cells with their readers and they fit alone, a state in the fewest slots it needs
(`in_fewest_slots`). It offers no row whose buffers do not fit together (`KernelSchedule.held`, one sum of their bytes),
and walks the choices of buffers one at a time, since `n` buffers have `2^n` of them. Where the kernel's steps are its outermost loop and each reads its
state one step back, the kernel launched once a step is the other term (`_row.launched`): `serial` keeps the state in
a global buffer, one launch per step, and `d1/reg` keeps it in registers, one slot without prefetch. Both are values
over that term, and so is the split across the sequence (`REDUCE@s_<hex>`). A sweep width (`WORK=t<n>`) is offered to a
kernel where some store has a sweep, or that runs its states itself (`output_sweep_works`): the threads of a block share
out each sweep, and every lane runs the rest and stores the same value where a store has none (a scalar beside a sweep,
a state's seed). A single-cell kernel is offered it the same way; with no width it runs on one thread.

The `reg` transport names stored register intermediates. Reuse can span consumers or loop iterations; recurrence
is not part of the transport's meaning. The current implementation supports this transport through the ordered
matrix-loop schedule below; other schedules do not yet offer it.

Register storage is a choice of the classic kernel site, not a schedule model of its own. It is offered for a static
ordered loop with one matrix state, pointwise operations, and additive
matrix contractions, read off the kernel's step and its state's update (`TileOp.resident_state`). Which cell of the
state is the column and which the warp-owned row is what the step does with each, wherever the cell stands in the
state's store: the column is the cell the step mixes, the one a product folds over, and the row is the cell a product
takes from the state alone. Every other cell is the batch. The row spells the register geometry as the `TILE` of the
state's route
(`classic_state_tile_keys`) and leaves every site of the step off, since the loop runs inside the CTA and the step
is not scheduled apart. The structural reading proves that each warp's rows are independent through every
contraction, that every load of the state takes the previous step at the warp's own rows, and that output matrices
share the same batch coordinates. Other recurrences retain the classic schedule, which realizes the carrying loop
as one launch per step over a state buffer. A zero-axis root derived from a step keeps the time coordinate as a
trailing lambda parameter whenever its body still reads it. Unit batch coordinates are omitted only from ownership
matching, after checking their external extents; the stored output indices remain unchanged. Both storages
restore omitted unit coordinates against the seed tensor's bound shape before computing its address.

`WORK=w<M>x1` assigns independent groups of sixteen value rows to warps. `TILE` names an FP16 atom with both
C→A and C→B repacking support and `f1x<N>`, where `N` covers all state columns. The atom registry supplies
the fragment geometry: eight columns for m16n8k16, sixteen for Volta m8n8k4. `STAGE@<state>=d1/reg` gives the carried
state one register slot across steps; there is no shared-memory ring or operand prefetch. Equal loads, pointwise
operations, and products share FP32 register results within a step. Operand conversions stay beside each MMA
to shorten their live ranges. All reads finish before the carried slot is updated.

The catalog offers FP32 accumulation and FP16 partial accumulation under `F16_MMA_F32_ACC` (also enabled by
`FAST_MATH`). Both convert matrix operands to FP16 and keep the carried state in FP32. Under `TF32_MMA` it also
offers the TF32 atom, whose operands are the state's FP32 fragments as they are, moved between lanes
(`AtomKind.resident_operands`); a row may name its split, which keeps the recurrence as close to the exact one as FP32
arithmetic does. For FP16 accumulation,
`TILE`'s K chunk is the promotion interval in atom steps: `k4` promotes and clears the partial accumulator every
64 products on m16n8k16 or 16 on Volta m8n8k4, including a shorter final chunk. An explicit tile row can select
the arithmetic directly. Register pressure and numerical error depend on the shape and inputs.

## The CPU schedule

On a context whose backend is `cpu` (`Context.for_cpu`), `040_schedule` offers the CPU family (`ir/schedule/cpu.py`)
in place of the classic and register ones: the same problem, site, codec and lazy enumeration interfaces, one kernel
site, and knobs of its own — no CUDA knob takes a CPU meaning, so CUDA evidence and priors never see a CPU decision.
Its rows are filed under the CPU's context in the tune DB and picked as CUDA rows are; with no CPU prior, a fork
nothing measured takes the catalog's first leaf. A choice joins the family only once a measurement shows each of its
values winning somewhere.

`CPU_TILE=<rows>x<columns>` is a projection's register tile, read by the CPU code generator: the output cells one
pass of the reduce loop accumulates together. A kernel with two free loops and a reduction offers every tile whose
accumulators (the kernel's running sums times the tile's cells) fit half the vector registers, largest and squarest
first; any other kernel offers `1x1`. A measured row narrows the problem within the hand pins and never over them, as
`ClassicProblem.with_row` does. The materialized tile keeps its loop body; the schedule rides beside it.
