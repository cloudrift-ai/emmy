# Pass-authoring invariants

Rules that apply to EVERY pass in this tree (`frontend/`, `loop/`, `lowering/`). Per-dialect details live in
[`../ARCHITECTURE.md`](../ARCHITECTURE.md) (pass order, knob table, fork semantics). The **tile-lowering** phase
(`tile/`) is the canonical instance of the invariant below — a **purely algebraic moveset, no
specializations**: it dispatches on the fold's derived readings (`axis is None` / `as_contraction()` for the
schedule walk; a loop is a reduce iff its body carries an accumulator), never on a named shape
(matmul / pointwise / attention) —
SDPA is plain contractions plus the online-softmax `TWISTED` fold (a twisted monoid is a monoid), selected
structurally, not a distinct kind.

## Performance is never a pass decision

**Passes enumerate under legality. Ranking belongs to evidence and to the fitted prior — and to nothing else.**
Every semantically legal alternative is exposed as a fork option, an enumerated row, or a knob value, and the
choice among them is made in exactly two places, neither of which is a pass:

- a **deployed model** answers every choice from measured evidence — one index holding the box-local tune-DB
  rows a local `run --bench` produced and the golden rows in scope, every one a
  recording of something that ran;
- everything else answers through the deploy evidence hierarchy, whose last learned step is the fitted prior — on
  a fresh machine, the offline model. Unmeasured-deploy quality is the prior's responsibility, and the way to
  improve it is to fit it better or to measure the shape; a compile that would rather fail than guess runs under
  strict evidence and raises on a kernel nothing measured.

Legality is the ONLY thing a pass may narrow by. A candidate is dropped because this term cannot realize it — the
dtype the atom binds, a K-step that must divide a static extent, an smem budget, an epilogue the emitter cannot
express — and for no other reason. Everything a hardware profitability argument would say belongs on the evidence
side of that line.

Concretely:

- An enumeration never drops, caps, or truncates legal rows because some were measured slow somewhere. A ladder in
  `ir/schedule/catalog.py` is a domain, not a preference history; a row set is a function of the term and its legality
  alone, never of a hardware profitability fact.
- **No hand-written ordering, default, or filter may exist to improve an unmeasured pick.** Enumeration produces a
  SET, and the position a row lands in is an implementation detail of whatever loop built it — never a policy,
  never an assertion, never a thing to preserve across a refactor. There is no "conservative option-0", no family
  whose leading value is its safe default, and no leaf withheld because nothing could price it.
- **A bad unmeasured pick is an accepted outcome.** With no golden, no measurement and no useful prior, a compile
  takes whatever the walk emitted first; that kernel may be far off the best one the space contains. It is not a
  regression and not a reason to reintroduce a rule. The path back to a good kernel is a measurement: a benched
  golden row or a `run --bench` row is evidence the hierarchy deploys, and a hand pin (`--ab`, `EMMY_KNOBS`) is how a
  row is measured in the first place.
- A pass refusal states a semantic reason (correctness, SSA/region ownership, a resource impossibility) or a
  boundedness reason. Schedule spaces are recursive and lazy, so a large legal Cartesian product is not itself a
  refusal reason. "Measured slower",
  "occupancy", "register pressure", and "profitability" are never refusal reasons; they are the evidence's and the
  prior's vocabulary, and a fix for a slow configuration is new evidence — a record run and a refreshed golden file —
  never a new compile-time condition.
- A rewrite motivated by performance is a fork with the un-rewritten form as a sibling, so evidence can decide.
  Hiding a sibling is forbidden, and so is arranging the siblings so one of them wins by default. A rewrite that is
  exact on every input and removes work without adding any decides nothing and runs always: index simplification,
  common subexpression elimination, dead code removal, merging congruent states, strength reduction. One that trades
  registers, code size or rounding is a fork: moving a value out of a loop (it lengthens a live range), unrolling,
  prefetching, an approximate instruction, contraction into an FMA.
- A misdeploy is debugged as an evidence problem: a missing or stale golden row, an unfitted prior, or a gap in the
  feature/key vocabulary that makes two different candidates indistinguishable. Fix the evidence path; do not fence
  the compiler.

This boundary is a review judgment, not a scripted check: when a change wants to refuse, cap, reorder, or default
for speed, move the decision to a fork plus evidence instead. The same rule governs the PROSE — a rationale for a
deleted gate is a template for its return, so it is deleted with the code rather than left behind as history.

## A knob lives in its pass

The transform a knob, a pin or an evidence row decides lives in the pass that reads that decision, and nowhere else.
Body normalization (the `emmy-ir` crate's `normalize` module, `normalize_body`) is the opposite kind of code: what every
Loop IR body goes through at construction, which can answer to nothing the pipeline chooses, and `ir/` imports no
pipeline module. A pass may call a normalization step as a mechanical helper; moving a pass's transform into the
normalization module so another pass can reuse it inverts that direction and leaves a transform no normalization step
runs (`040_split_invariant_divides` owns the loop-invariant hoist it applies to a kernel body). The IR `ARCHITECTURE.md`
owns the normalization contract; `tests/architecture/test_layering.py` guards both sides.

## Quantization is not a concept past the decomposition band

A quantized checkpoint is spelled as generic in-graph algebra at BIRTH (`loader.quant`, immediately post-trace).
The scheme may choose different generic algebra, but it may not mint a scheme-specific op. The generic
`frontend/decomposition/032_fold_constant_subgraphs` rule collapses static computation cones into a bind-time
`ConstantOp` (`source_graph`) before Loop IR. It deliberately leaves storage-decode cones expanded so compressed
device storage is preserved, and leaves layout-only cones to the target-specific `050`/`060` load-layout policy.

The boundary is structural, not a naming guideline. Lowering, shared statement and tile dialects, backends, and search
may contain canonical dtypes, generic ops, and graph algebra. They may NEVER contain a checkpoint format's custom op,
statement, helper, pass branch, schedule feature, environment gate, comment, or name. A new format belongs in the
loader and its birth-time speller must emit only generic algebra. `tests/architecture/test_layering.py` scans every
post-decomposition Python source file for known format names.

## The tile scheduler: one stored tree

`010_lift` lifts a Loop IR body node by node. A term's body gives every definition one operation (an affine region, one
sum, is one node) and an accumulation a name or a literal to sum (the lift names the literal), which is the granularity
of the tile IR's nodes, so a body and its chain spelling lift to the same Fold tree and the cones, the edges between
them and the seams `030_cut` offers do not depend on how a program was spelled (`test_total_lift.py` pins it).
`010_lift` reads a kernel's recurrences from its storing kernel, and holds every kernel fusion makes: a recurrence
inside the step of another, one a reader calls at a step of its choice, one that feeds another, a seed a producer
computes. It runs every recurrence itself (`peeled_steps`): each state's steps are a loop of the term, ordered because
the kernel loads there what it stored at the round before (`Loop.reads_back`), and the state a buffer of the kernel's
own whose first slot holds the seed (`seeded`), so a step loads the slot at its own coordinate and stores the next one.
The buffer has a slot for the seed and for every step in the term, its identity, the host runner and the CPU's kernel: a
kernel stores each cell once. Launching such a kernel once a step is a schedule term of it, offered where one outermost
loop is the steps of every state and nothing reads a state at another step than the one before (`_row.launched`, which
the IR `ARCHITECTURE.md` describes). Kernel IR keeps the fewest slots the steps allow (`in_fewest_slots`, which reads
that off the term where it is lowered and where shared memory is sized for it). A state whose step loads no slot but its
own and the one it stores, and which is read after the steps at the last step alone, needs two: each step stores over
the slot two steps back. It needs one where, besides, no load of a step reads a cell that step changes, its own cell
included: threads that run the same round twice then store the same values over what no one reads again. The step stores
the cells it changes and copies none. A forward substitution is one: step `k` stores row `k + 1` and reads the rows up
to `k`. A step that reads a neighbour's cell of the same step keeps two. Nothing chooses the slots: it is no knob. Such
a buffer, and a value the kernel keeps, is one of the kernel's own buffers (`TileOp.own_buffers`): the node owns it as a
port and its launch keeps it live. The nests such a kernel holds share every loop they may (`loops_shared`, once each
stands behind the stores it reads). A nest that walks a state shares its outermost loops in its own order, the steps
among them. Every grid axis of the kernel is bound around the whole term: a round of it holds every nest, in order. A
loop may stand around the steps while a step reads its state at another position of it, such as column 0 from every
column, which is an earlier round of each. The lift moves it inside them (`steps_outside`), where every load inside it
of a buffer it stores is at the store's position along it, or of the state one step back, or of the seed stored ahead of
the steps in the state's first slot, which no step stores. Each step then runs its columns side by side, and they wait
on each other once a step. The statements beside the steps take a loop of their own each, the seed's ahead of them;
where a value one of them defines is read in another, the loop stays, and runs its rounds in order. It is the one place
the lift moves a loop inside another that the kernel as it was given has outside it: both orders are readings of the
same body, and which one a kernel runs is a matter of barriers, which Loop IR does not have.

A kernel runs the steps of a recurrence in a nest of their own, and the nest merge puts that nest into the loop its
readers share where there is one (the output of a chunk loop reads the state the chunk before left). The loop may run
more steps than the state has, since nothing reads the last ones; the step is then taken at the state's last step again,
so it reads nothing the recurrence does not, and stores a state nothing reads. A recurrence inside a step carries the
outer step among its cells.

A recurrence is a seam (`PLACE@s_<12 hex>`, the recurrence's name) unless the kernel is the kernel of its steps already
(`own_steps`), and so is a seed the kernel computes: whether one is cut is the placement fork's, by evidence.
Cut out, the recurrence is the kernel of its own steps, which stores every step, or the last alone where nothing reads
another; the rest reads the stored steps back, and the seed before the first. Its workspaces take the cut's one layout
rule below, laid out as the kernel that reads them walks them, and a state and its seed are stored at their own type. A
piece's step holds what it reads of the kernel's other values in place, as fusion wrote it, and `030_cut` offers each of
them back. A chain that starts from the state of another recurrence is a recurrence in the kernel that holds both, so a
cut leaves no chain to roll. An inner recurrence that reads the outer state does not roll. A running sum is a recurrence
over its own axis (`025_lower_scan`), so it fuses as any other; the lift reads one the kernel calls only at its own
steps back as an ordered reduction (`running_sums`), the scan it has always scheduled. It keeps two kinds a recurrence:
one another recurrence reads, and one whose loop stores more than the running state, which is no scan's observer: a
scan's observer reads the state alone. Where the state lives is the row's `STAGE` at the state's content
(`STAGE@s_<hex>`), a site of the same schedule, and so is each other buffer of the kernel's own. The kernel in one
launch keeps each in global memory, or in each block's shared memory where a block holds its cells and they fit. Where
the loop of the step is outermost and reads the state one step back, the schedule also offers the kernel launched once a
step: global storage over a port of the state, or register storage, which realizes the steps inside a CTA when every
state read stays within its warp's rows.

`020_twisted` first applies the general exp-family Fold rewrite described at the boundary below. The single `030_cut`
pass runs to a fixpoint over three ordered domains: the placement of the kernel's subroutines, the layout of a
transposed weight, and the cross-CTA reduce split. A selected cut or split replaces the kernel with fresh unmapped
pieces, and every piece re-enters the three domains.

**What a seam is.** A seam is a subroutine of the kernel, or a reduction it folds: a value over cells that one kernel
can store and the rest read. The lifted tile keeps the Loop kernel it was lifted from (`TileOp.loop`), and the cut is
a rewrite of that kernel's body, before the lift (`tile/_subroutine.py`). The seams are read off the kernel's form in
one place, with no search:
- **Each value that is repeated work**: one that reads fewer coordinates than its reader, so that it is computed again
  at each of the others (a row's norm at every cell of the row), and one that goes into two computations. A key head's
  value read by two query heads is a subroutine over the key heads, called at half the query head's index, and its
  workspace is stored once per key head. One projection read at several columns is one subroutine over its own columns,
  called at each. A Loop kernel names no such value: the cut makes it a subroutine where it reads the kernel
  (`outlined`), and one entry of the crate gives them all as calls (`reductions_outlined`).
- **Each reduction**, one inside another included. A reduction read once is no repeated work, and it is a seam all the
  same: the boundary between two kernels. It is the value its reader takes: where a rounding is the reduction's one
  reader, the seam is the rounded reduction, so a reduction and its rounding are never two seams over the same cells.

**A part is read from the stored whole.** A value can be some of the cells of another one: the rows of the keys in a
projection of queries, keys and values. Where the two are one text over what they read, they are one subroutine already.
A weight with a scale for each block of rows is read at a row and at the block of that row, so its parts are values, and
cuts, of their own. Each stays a cut, and a kernel may take either alone. A decision that stores the whole one reads the
part from its workspace, whether it names the part too or not (`parts_of`): no kernel set computes those cells twice.

`outlined` gives the body with every seam a call, and `cuttable_seams` lists them: the cut offers exactly those. A value
the kernel decodes from codes it computed itself (a quantized FP8 activation) is a call of the subroutine of the codes,
so the codes are the seam and every reader decodes them. The outlined body is the cut's own working body and is not
normalized, which would write the reductions back.

**A stored decision finds its seam.** A decision read from the DB joins on the Tile kernel's exact identity, or, where
the DB has no row of that identity, on the kernel's key (`SearchDB.same_as`). Seams are named by the keys of their
values, so the kernel a decision was recorded on and the kernel it is read for offer the same cuts under the same names,
whatever their buffers are called and however their bodies are written.

Every subroutine is a seam (`cuttable_seams`) but five kinds: one with no parameter that folds nothing is a scalar the
kernel computes in passing (a one-row kernel's statistic has no parameter either, and is a seam stored in one cell); one
that only loads copies global memory; a recurrence and its seed are seams only as the paragraph above on recurrences
says; a pointwise value the kernel only stores is the value of an output,
which a cut would store and copy; and one the kernel only copies to its outputs is the kernel itself: every store
writes it at the coordinates it is computed at, or at the one coordinate they are the digits of, and converts it at
most by storing it. That last cut is no decision, and a stored decision whose piece is its parent would price itself
without end, which the tune DB refuses to store. Where the kernel does more with the value (f32 sums that one statement
rounds and another reads) the piece is another kernel and the seam stays offered.

A seam is spelled by the key of its value, `PLACE@v_<12 hex>` (`value_name` of `_cut_name.py`, the one place that
makes the name). The value is taken as a kernel that stores it, one cell for each value of its coordinates, and the
first digits of that kernel's key (the crate's `fingerprint::labelled`) are the name. A cut leaves that kernel, so the
name of a cut and the key of its piece say one thing. The name follows no buffer's name, no order of statements and no
subroutine of the kernel, so every body of one computation offers its cuts under one set of names, and a change in how
another part of the kernel is written moves none.

The parameters of a subroutine are a spelling too. So the kernel is taken over the coordinates the value reads: an
axis of one cell is none, a parameter read by quotients and remainders is the digits those name, and two that are read
in `n * a + b` alone are one. Their order is the key's as well: the key puts the named sizes of a kernel in an order
that follows no name, so the value is keyed once with a size in the place of each coordinate, beside a mark of how
long each is. The type of the buffer the value is stored in is no part of the name. A recurrence whose last step alone
a cut stores is named by that step.

Values of one name that read different buffers take `.<n>`, numbered by the labels of those buffers in the kernel's
own key. Two subroutines that compute one value of the same buffers in two spellings are numbered by their text, the
one place where a spelling decides a name.

A value with no key keeps the name of its subroutine, `PLACE@s_<12 hex>`, which is its text's: a value of a step, or
one that holds what the key refuses. No key gives a name that starts so.

A stored decision is named from its pieces (`arm_of_pieces` of `_piece_arm.py`): each value a piece stores, with what
it reads of another piece put in its place, has the name the parent's fork gives the cut of it. A stored kernel that
several decisions mint has the buffer names of one, so a buffer the decision does not know is tried as what another
piece stores. Of several alike values of the parent the right one leaves pieces of the stored pieces' keys.

**The cut** (`realize`) leaves one piece per subroutine: the subroutine under a loop over its parameters, storing its
value in a workspace. Every call of it becomes a load of the workspace at the call's arguments, in the rest of the
kernel, in the other subroutines and in the other pieces. The piece stores the value over its whole box, which may hold
cells none of its calls is at: three rows of nine blocks hold the row before the first block, four rows of eight over a
flat index of 31 cells hold a cell past it, a value called at `(m, m)` and `(j, i)` is at six of its sixteen cells, and
a sum called under a loop over `0..i + 1` spans its argument over the loop's whole extent, three rows before the buffer.
At such a cell an index may leave its buffer, so the piece clamps each entry of a load's index into its buffer where the
loops around can take it out (`clamped` of `ir/loop/assembly`), and a read of a recurrence into the recurrence's cells.
An entry stays as it is where the ranges of the coordinates keep it inside, or the bounds the loops put on them do (a
symbolic extent, a range that starts at another coordinate), or where it reads no coordinate: a number, a size, or a
value a buffer holds, which the kernel reads as it finds it. A cell no call reads then holds what loads inside the
buffers give, and nothing reads it. A piece with nothing to clamp keeps its body and its identity. A clamped index is a
select, which no TMA copy stages: a clamped operand of a product is offered its other schedules, but no TMA move. A
piece that reads another's workspace follows the node that writes it. The workspace spans the subroutine's parameters,
each standing by how slowly its argument moves along the walk of the kernel that reads it, the slower ahead, so the
workspace is laid out as that kernel walks it, whatever order the parameters stand in. That is one key (`walk_orders` of
`ir/loop/assembly`, which a carried state's store takes too). Between loops it is the innermost loop around the first
call that the argument reads. Inside one loop it is the block of positions the argument is constant on: `i / 64` moves
once in 64 steps of `i` and `i % 64` at every one, so a row's quotient stands ahead of its remainder, which is also the
order the reader's walk of the row is contiguous in. An argument under a mask stands where the values it selects stand,
and inside a subroutine a parameter is read as the argument its caller binds to it. An argument that reads no loop, a
constant, moves slower than any and stands first. Arguments that move alike keep the order of their parameters. A call
may stand in the body, in a subroutine or in a recurrence's seed. It also keeps the size-one axes the kernel's placement
holds (the row the lift binds back, a matvec's unit row) at their place among the placement's axes, so a piece that
computes what a program's kernel computes stores it in that kernel's shape and is that kernel. A sum of products whose
parameters only index its loads is laid out in the contraction's own coordinates and keeps none. A reduction's workspace
holds the f32 carrier, an i64 one for integers. Any other value is stored at the dtype it is computed at, the way the
lift types a term's results, so a later output encode cannot choose an earlier value's type. A reduction its reader
rounds is such a value: the piece rounds it once and stores the narrower dtype, and a 16-bit workspace is one a warp
atom's copy transports can stage. Each piece is a Loop kernel like any other, written out at construction, so a further
cut is the same rewrite of its own body; it is lifted once, from its own body, through the same entry as `010_lift`, and
its sites are the ones that body earns. A recurrence the kernel carries stays a recurrence in the rest: a subroutine its
step calls is cut like any other, and the step reads the workspace.

A structural arm carries the redirect of the kernel's buffers onto its fragment's outputs as data
(`DeferredFork.output`), set where the arm is enumerated and applied to the match by the engine when the arm is
spliced: an arm built on a forked worker returns only its fragment, so nothing its builder did to a local match
reaches the parent, and nothing has to.

The lift lays the grid out as the kernel's stores lay out the output, whatever order its parallel loops came in: any
order of them computes the same, and the exact identity follows the grid (`_storage_order` of `_fromloop.py`). The last
two axes are the rows and the columns of a contraction's fragment, one of each side, so the grid of a contraction ends
with the innermost axis that each side owns (`product_sides`), and every other axis stands outside them: a batch, or the
heads of an output `[tokens, heads, columns]`, whose heads and columns are both the weight's. An axis no store walks one
position at a time stands outside too: a split's partition, a head stored flat beside its columns. The operand that owns
the earliest axis of the grid is the contraction's A. Where one side owns no axis, the operands stay in the order they
are read in. A kernel with no contraction has no fragment, and its grid follows its first store alone: last coordinate
fastest, the larger stride slower within one coordinate, an axis the store does not name (a scatter's row) slowest. Its
threads write consecutive addresses, and a piece benched alone from its stored body runs the grid its program runs.

**An output region is the second kind of seam.** A kernel can hand some of its outputs to a piece of their own, with
what only they read: no workspace is written. Outputs belong to one region where their stores share a statement
outside a call, or call the same pointwise subroutine, directly or through another pointwise one, or reach the same
recurrence, through any reduction: each piece would run every step of it again. Any other reduction or scalar two
stores call does not join them: each piece computes it, or a cut beside the regions stores it for both. A region is
spelled `PLACE@store.b<n>`, `b<n>` being its first output in the kernel's key (`region_name`), and a kernel with one
region offers none. The number follows no buffer name and no store order: a cut piece's outputs are workspaces named
after its parent, so one piece reached from two targets stores them in another order from each, and one name has to
mean one cut on both. A kernel with no key numbers its regions by the roles its exact identity names
(`canonical_buffers`), `PLACE@store.<n>`, which no kernel with a key offers. The regions belong to the decision
(`region_seams`): cut beside subroutines, they are the regions of the body once those subroutines are stored, so
storing a value two stores share can separate their outputs. Of exactly two regions, cutting either leaves the same
two pieces, so the pass offers one arm, the first region's. A piece's grid follows `TileOp`'s `promoted_sweep`;
separating stores whose axes differ can expose the `(m, n)` pair that a contraction's schedule needs. A piece stored
over a buffer another kernel writes (`Tensor.alias`) keeps that buffer as an input, though its body never loads it:
the edge is what orders the piece after the buffer's producer and keeps the producer read.

A JOINED cut hands one piece a subroutine's workspace and an output region of the same kernel (`join_pairs`). The region
is one the kernel has once the subroutine is stored. It is offered where the region does not call the subroutine and
both call a third seam: joined, one kernel computes that value for both. The two are cut as their single arms cut them,
then spliced through the Loop IR splicer and lifted as one piece, which writes the workspace and the region's outputs.
In the GDN decode recurrence the producer of the recurrence output `o` and the new-state region share the correction the
update subtracts, and both read the state: joined, one kernel reads the state, writes the new state and computes `o`.
The pin and the route key name both halves joined by `+`, `PLACE@<value>+store.b<n>=cut`, and a decision of several
seams lists it beside its other keys. The single cuts of each half stay arms beside it. Nothing here forms the chunked prefill
recurrence as one kernel.

A projection that owns more outputs than it can bind also offers the full-projection cut (`full_projection_seams`) as
one decision: every reduction that sums products, every reduction computed once ahead of a sweep, and the output regions
left once those are stored. A reduction each cell of a sweep folds for itself stays in the region that reads it. It is on
the ballot by what the kernel computes, not by what was measured: such a kernel builds around one reduce and lowers every
other inside the projection, one cell at a time, and this is the one decision under which each reduction it cannot bind
is the root of a kernel of its own. It is not every seam cut: a seam it leaves fused is one no reduction of the
projection needs moved. `arm` realizes it as it realizes any decision of several seams, called with its seams. A joined
pair is one seam, one key, so its arm is a single-seam arm like any other.

`kernel_seams` is the one list of a kernel's seams, each with the values its key takes, by one rule: a seam takes `cut`
where a piece can compute its value ahead of the readers, and `keep` where no piece can and the kernel can store the
value once for them. A subroutine, an output region and a joined pair take `fuse` and `cut`; a value of a step, and in a
kernel that runs its recurrences itself a value that reads one, take `fuse` and `keep`. A value that calls a recurrence
is a seam like any other: its piece is a launch of its own that runs what it reads, the recurrence included (a head's
RMS factor over a decay's last state, which a loop over the head's groups computes again for each group). Where the
kernel can also keep it, it takes all three. A decision is a map of
seams to values, and `arm` realizes any one of them: it cuts what the decision cuts, then the piece that holds a kept
value keeps it. The unpinned fork offers the fused kernel, one arm per seam and value, and the full-projection cut, in
the order `kernel_seams` lists them. Any other decision is no arm of the ballot: a pin, a recorded route or the policy
asks `arm` for it, and nothing registers it anywhere. A measured one is still picked with no pin: its routing row and
its pieces' rows price it at the fork (`_route_candidates`). A pin leaves its own arm alone on the ballot, and no
measured decision joins it. A cut leaves only pieces, each a new kernel of its own name, which the pins that name its
parent's seams never address. A bare `PLACE=fuse` reads on every kernel, the pieces among them: beside named cuts it
means those cuts and no other. `cut` and `keep` name their seam, so a bare `PLACE=cut` or `PLACE=keep`, and a kernel pin
`PLACE@k_<hash>=cut` with no seam, are refused by name.
Unpinned recursive placement converges in practice — pieces collapse onto shared identities as the kernel shrinks —
rather than being cut off by any count or depth guard.
Scoped `PLACE@<seam>=cut` pins are authoritative and COMPOSE: every pin that names a seam of one kernel joins a single
realization — one producer per subroutine, one piece per region, a producer reading another's workspace where its
subroutine calls that one (a normalized K value calls the K-norm statistic cut beside it) — and the kernel consumes
that placement restriction, while each piece takes its own fork (see `030_cut` under "Kernel boundaries after maximal
fusion"). A producer nothing reads is dropped before any piece is fused or joined, so the decision mints what its
other seams mint; a buffer no launch reads is one the backend refuses. Workspace producers that read the same
workspaces are then spliced into one kernel by the ordinary fusion splicer. The reader stays outside that region,
preserving the selected workspace edge. The fused producer re-enters the cut pass, where an output region can separate
it again. Input argument order and prior cross-CTA split receipts survive. Packed storage retains its required
boundary.
A value no kernel of its own can compute ahead of the steps it reads has one arm beside fuse, `keep` (`realize_kept`): a value of a step, and, in a kernel that runs its recurrences itself, a value that reads one. One
kernel replaces the parent, with the value stored once (a value of a step once a step) in a buffer of its own and
every reader loading it; values kept together are stored in the order they call each other, ahead of what reads them.
The buffer holds the value over its box, each load and each read of a recurrence clamped inside, as a piece does.
Where `keep` is legal is read off the kernel, not tried (`_can_keep`): the buffer has a type, a value of a step is
stored at a step the body holds (`stepped_at`), and one block owns each cell of the buffer with every reader of it —
each grid loop a call of the value reads, every call takes bare at one parameter. The kernel `keep` leaves has its
placement decided: no cut of a kernel that loads what it stores is offered. The same holds for such a
kernel read from a file, where its body says so (`_stores_its_own`). One decision may keep a value beside a cut;
a cut of what the value reads changes the value, so no piece holds it and the decision is refused. What a cut value may
read is nothing kept (`reads_kept`): a kept buffer is the kernel's own, which no other kernel reads, so a decision that
keeps a value and cuts one that reads it names nothing. `arm` builds no arm for it and a pin of it is refused with that
reason.
Every cut piece, split partial and finalize is a kernel of its own name, `k_` and the first 12 hex digits
of its exact identity (`pipeline/ARCHITECTURE.md`), and a KERNEL pin `FAMILY@k_<hash>` names every kernel of that
name, matched by equality (`knob.kernel_pin`, `knob.pinned_kernel`). A `PLACE` kernel pin may name a seam of that
kernel after a slash: `PLACE@k_3f2a1b9c04de/v_5f848d94b6da=cut` cuts only kernels of that name, and the other children
take their own forks. A kernel with kernel pins of its own reads
only those; a plain `PLACE@<seam>` applies only to kernels no cut minted, which carry no `cut.piece` node hint, and a
plain `PLACE=fuse` to every kernel. To pin a piece anywhere down a chain of cuts, pin it by its own name, read off a dump or a first compile.
A kernel pin no kernel resolves is rejected by the realized-pin audit. A scoped pin whose seam is none of a kernel's
addresses another kernel of the graph: a seam's key is its value's. It says nothing about this kernel, which
takes its own fork as with no pin. Newly fused producers and pieces of unpinned cuts can
expose smaller seams before scheduling. The environment is the pass's one pin source (`knob.family_pins`); a measured
route row never becomes a pin — the deploy's evidence pick takes one of the pass's own offered arms with it
(`pins.spelled_arm`): the ballot's arm where the row is one, else `arm` of the row's decision, every `PLACE` seam whose
value is not `fuse` (`pins.decided`). A row whose keys are not all seams of the kernel decides nothing: a row is one
decision of its kernel. Every piece the arm mints is a brand-new kernel whose own forks consult its own rows, and every
fresh piece remains open for its own placement decision, including a child of a cut of several seams. Deploy consults that
piece's evidence; restamp follows the stored route path on the fresh pieces and fuses where the path has no later cut.
An old child identity never decides whether the fresh child may expose another fork.

Once placement is consumed, a weight whose constant ends in a rank-two transpose offers its folded layout beside the
source storage layout, with its loads addressed through the source shape. Weights with equal read expressions can
choose the source layout together. The source arm forms a fresh kernel so its schedule row cannot be mistaken for the
folded arm's row. Only after those choices does the pass offer the unsplit tree beside every cross-CTA reduce split
the head Fold admits.
`040_schedule` is the classic schedule boundary. The model under `ir/schedule` factors a kernel into sites — one
per node, the kernel site last — and each site projects its own catalog: direct, plain-reduction, scalar-contraction,
precision-gated tensor-core, materialized-operand copy, computed-operand and multi-channel smem compute-fill, and
kernel-global raster choices. `ClassicScheduleContext` alone composes their compatibility. The pass folds the
environment's pins into one knob row (`pin_row`), narrows the `ClassicProblem` of each of the kernel's terms to it (the
walk's, `_row.kernel_offers`, so a site has one catalog a compile), mints the search-pool identity, and offers the enumeration as ONE unexpanded lazy Fork root: nothing is enumerated until a consumer expands
the root, or narrows it to a row first. A cross-CTA split piece with several contraction schedule sites uses the same
boundary. A split piece's partition receipt consumes the GRID stage before the row is built, so its `REDUCE` value
reaches the sites without the `g<n>` half; neither the sites nor the Algorithm 1 traversal reads that structural
choice. A plain reduction projects serial, cooperative and ILP choices independently from its node, while the kernel
site projects the union of the node sites' worker inventories; the compatibility relation is the only join between
them. A scalar contraction projects its complete output-tile catalog as one node factor, materializes placed geometry
only after selection, and uses physical-axis claims to make independently projected sites agree. A tensor-core node
factor is projected from the contraction's semiring, typed operands, target atom availability, fragment addressing,
and the same output-tile catalog; no selected edge or kernel choice participates in that projection. The kernel
raster factor is projected separately from grid facts. The compatibility relation admits a grouped choice only
beside a tiled contraction. Every 2-D contraction grid offers direct and `gm8`, a symbolic one too (its grouped decode
renders the extents as runtime expressions); the transposed `gn4` and `gn8` are taken only where a row names them. The
stage factor is projected once per consumer site from target-filtered transport choices. After `c` has selected one
node and its incident edge values, the context derives their local support without putting slab sizes into either
public factor; compatibility therefore rejects mixed transport choices, and selected non-direct edges are resolved
again only during materialization. The production traversal follows compatible prefixes. When `c + p + t` can prove
that a prefix has no completion, the context may reject it without constructing later support. Bounded tests compare
the complete set against the literal node × edge × kernel product.

The fixed completion contract is that structural rewrites finish before site construction, every leaf is a complete
typed `Schedule`, only the search boundary encodes exact node and consumer scopes, and only materialization derives
placed geometry and resolved transport facts. A row changes what a site offers and nothing else: it never overrides
target, shape, addressing, or compatibility constraints. A partial row containing scoped keys is inert on a kernel
where all of those keys are foreign; its bare kernel values travel with it instead of accidentally restricting every
cut piece. A hand pin reaches every piece of a cut at once, so a piece — a kernel a cut left, which carries the
`cut.piece` node hint (`_subroutine.PIECE`) — takes the values it can and keeps its catalog where it cannot; the
post-compile pin check still asks that some kernel realized the pin.

**The cross-CTA split is a kernel-set decision, not a schedule row.** A split kernel does not run — its cost is the
Σ over the partial and finalize it produces — so the cross-CTA domain is the second slice of `030_cut`, BEFORE
any schedule is composed. The
rewrite consumes only the stored Fold algebra: the fold keeps its body and its reads and walks the range of one
block, `length * block .. length * (block + 1)`, inside the range it walked before (`ir/tile/split.py`). Each piece
re-enters the scan as a fresh kernel that decides its own row. The block axis is a free axis of the partial, and the
axis the fold binds keeps its name and its extent, with a partition window as the receipt of the split.
A stream whose length is symbolic (an attention window) splits into blocks of `⌈K/w⌉` positions, and the last block
ends where the stream does. A tier reads a block through the scheduled form (`Fold.scheduled`): the walk leaves
from the block's start and takes the block's length, a load clamps onto the stream's last position, and the term
keeps what the stream leaves of the block as its range, which the tier reads as it reads any range. A carried or
observed fold is not split over a symbolic stream. The lift reads the absolute key unclamped (only a load needs
the clamp), so a causal mask compares the key its loads read, and the chunk tier's stream bounds land per block:
the block end plus the position minus the block's start, and a block past the diagonal folds nothing.
A fold with an operand that reduces its own axis (a softmax's row maximum or a contraction's RMS statistic) is therefore
offered no split, and a pin that names one raises the refusal instead of slicing. A piece is the region
term rebound over the partial or the finalize fold: the projection keeps its epilogue and its other operands whole,
and only the fold it is about is swapped, the finalize's reading its states from the workspace. The partial and the
finalize are kernels of their own names: a kernel pin on the split kernel decides the split and reaches neither piece,
which a pin on its own name addresses. The split is CONSUMED by the kernel that realizes it — the sliced axis's
partition `Window` is the receipt, kernel-scoped — so the pieces skip the fork, and the walk's pin path strips a
`REDUCE` pin's `g<n>[a|k]` half on a kernel that carries the receipt (`g2k/coop` on a piece is `coop`); a realized
split's independent projection SIBLING has no sliced axis, so it carries the consumed-split receipt as the
`split_consumed` flag instead — one pinned split is one split, however the regions partition. The atomic arm's
refusals (one additive state, a distributive projection, an output that rounds once) sit beside the offer in
`tile/_split.py`; the walk's own catalog carries no `GRID` stage at all.

A kernel that holds a recurrence takes the same fork across its steps (GLOSSARY, "Carried state"), and it has two
realizations of one decision. Where one matrix acts on every kept cell (`Fold.affine`), the parts' maps are dense: a
probe or the step itself gives them, and a prefix carries the state across them. Where a step defines one row of the
state from the rows above and writes the cells left of that row's diagonal, no one matrix does; a part's map differs
from the identity on the rows it wrote, so the steps compose as those rows (`tile/_compose_walk.py`), one step a part to
every depth, and no piece carries a state. The rows below also read the cells a step leaves, which hold the seed: what
they take from those is added to what a row starts from, unless the kernel's own seed is zero. Which cells a step
changes, and which loads still find the seed, is asked of the step (`state_step`), never read off how its choice is
written. Both read the step and nothing else, both spell the arm `g<n>k<p>` on the state's site, and evidence decides
between the arm and the walk whole. A `REDUCE` pin that asks for a split where the step is neither raises why, or what
the step does not say (`NotTold`). A kernel that keeps a value offers neither: a part of its steps would load the kept
value from a buffer that only the whole kernel stores, and what stands there may be computed from the state, which the
load does not show.

**A one-option fork is still a fork.** Every pass returns its decision as a fork even when nothing competes — the
lone unsplit arm, a pinned `PLACE` fuse, a fully forced schedule walk — and the engine records a one-option fork as
a decision, so a fully pinned kernel's row is keyed into the trace and the evidence exactly like a contested one.

**Enumeration is Algorithm 1 from the introduction: the compatible subset of what the sites offer.** Each site
projects its factor from static problem facts and the row, never from another selected choice. For one unscheduled
Fold program `p`, target `t` and row, there is exactly one candidate set and one result:

    D(p, t, row) = K × ∏ N(node) × ∏ E(edge)
    Algorithm 1(p, t, row) = {a ∈ D(p, t, row) | c.accepts(a) ∧ accepts(p, t, a)}

There is no production-specific product and no second notion of membership. The generic visitor carries `c + p + t`
intact and never imports classic scheduling. The context may reject a prefix only when its combined state proves that
no completion can satisfy the same relation; it must still enumerate exactly Algorithm 1, so traversal order can
change only evaluation cost. Every leaf crosses the complete compatibility relation once at the strict codec boundary,
then carries that accepted typed schedule and canonical row through search and materialization. Downstream reads
never repeat the compatibility walk. Bounded spaces are exhaustively compared with the literal Cartesian reference.
That compatibility pruning matters because on flash attention the unconstrained product is 8.9e6 against 13,280
compatible rows, and on an EXL3 coded linear 5.3e12 against 19,407,312 — and a row that names every site makes D a
single point, so a replay of a recorded row is one path through that relation.

The cut phase is the outer enumeration. `030_cut` reaches a fixpoint over fused/cut placement choices, transposed
constant layouts, then unsplit/split reduction choices and emits those pass-native structural forks directly.
`040_schedule` follows and supplies `ClassicScheduleContext` to the generic driver for Algorithm 1(c, p, t). A
structural realization creates
ordinary fresh kernels, so any later placement or split decision is discovered by the same pass rather than by a
classic-context refusal.

**Legality is not a separate layer.** A candidate a node cannot realize is one its option list does not contain.
Constraints that are a function of the MOVE live in the catalogs that generate it (the scalar tile space is generated
under the CTA thread budget, so no member can exceed it; the stage catalog filters its copy transports through
`Stage.available_on`, so a target without TMA never sees a TMA move — the atom registry's own shape); constraints that
are a function of the NODE are facts the context reads while composing a pick — the warp tier's eligible atoms are
read once per node from its algebra, operand dtypes, and the gmem addressing its fragment loaders and fragment store
must reach. Fragment-seam and paired-register refusals live only in `ClassicScheduleContext`.
`ir/schedule/staging.py` holds the three stage RESOLVERS (whose legal answer is a size) plus the compute fill's source
facts. The context alone decides whether the resolved fact composes. Nothing may narrow for
SPEED — a slow candidate is a fork the evidence decides, never a row withheld. A cooperative band wider than its axis
remains in the independent domain because idle lanes are legal; a row may select it without constructing a new
value.

**A row is the source, never a filter.** `WORK`, `TILE`, `REDUCE`, `STAGE`, and `RASTER` values — a hand pin from
the environment, a golden row a descent follows — reach a site as the value it names, parsed and checked with the
same per-choice rules its catalog passes through. A row can select a value the catalog would have offered and cannot
manufacture a worker inventory, tile, transport, or raster value the catalog withheld; a named value the site cannot
take empties the site, so the kernel enumerates no row. Precision gates filter the catalog of unpinned enumeration and
an authored tile bypasses them. A bare pin on a kernel that spells its family at several sites names one of them and
leaves the others OFF; the completed schedule is asked which site carried it. Under union probing
(`validate_pins=False`), a kernel that cannot take a value keeps its catalog so a sibling kernel may carry it. Once
the parameter set contains scoped schedule pins, its bare kernel values travel with that partial row: they reach a
kernel where at least one scoped key resolves and are inert on kernels where every scoped key is foreign.

**The context IS the fork tree state.** The generic schedule-fork adapter holds the immutable context and row prefix;
nothing below a branch exists until it expands. Classic contributes only row encoding and leaf materialization. Direct
iteration uses the same generic recursive `schedule(context)` traversal. `WORK` is stamped when a site claims an
inventory, which the next context refuses to change; traversal order never changes the Cartesian reference set.

**Operand staging is resolved at option construction.** A contraction's option selects an axis- and size-free `Stage`
choice. The resolvers (`ir/schedule/staging.py`) answer with a separate `ResolvedStage` containing the slab names, resolved
`bk_elems` chunk, and deepest ring the per-site smem budget (`ctx.max_dynamic_smem`) affords. An over-budget row is
never offered rather than failing at materialization, while row identity reads only `ResolvedStage.choice`. Three
transport families: the copy transports
(the synchronous copy on atoms that stage that way, cp.async, TMA — gmem-direct `None` is their ever-present sibling),
the fp8 byte slabs (a 1-byte operand staged as raw bytes and converted at the drain — the same `d<n>` fork family, no
new knob), and the smem compute fill, which is MANDATORY for a computed operand or a materialized A the atom cannot
bind (only the fill's typed slab store converts — byte transports move raw bits), so there it has no gmem-direct
sibling and a `STAGE` pin can only choose its depth. A MULTI-CHANNEL product — the gate/up pair, one A shared across
several weights — is the other form with no gmem-direct sibling, because that leaf folds a single B out of registers;
but it is not confined to the fill. Every staging transport deposits one A slab beside one B per channel, which is the
operand list the fill already built and the one drain already reads, so the copy transports are offered beside it and a
multi-channel GEMM reaches cp.async and TMA — and therefore wgmma — like any other. This requirement belongs to warp
choices; the scalar contraction tier evaluates every channel serially and keeps direct edges. A NESTED-reduce B edge
(the streamed
computed-B decode cone) rides the same mandatory multi-channel fill — the fill evaluates every non-materialized B
channel into its slab, nested reduce included — while a nested A, or a nested B on a single-channel node, keeps the
refusal: no transport realizes a nested scheduling site without a fill mandated to evaluate it. ONE computed operand
has byte-transport siblings beside the fill: a byte-slab weight cone — packed 4-bit pairs, or fp8 bytes under a
K-block scale — whose bytes copy verbatim as a raw byte slab while only its block scales are compute-filled, so
`resolve_warp_stage` answers for it
and the cp.async and TMA rows sit beside the fill's depths as fork siblings. Which reading applies is a fact about
the NODE, not about the transport a pin names. The byte-slab reading takes any channel arity over one A: a
gate/up edge over two packed weights stages one bits slab and one scale slab per channel, all channels sharing
one block extent and one bytes-per-element (a node whose channels disagree keeps the generic reading). A shape the
byte slab declines keeps the generic reading, which computes the same values through the fill. Where BOTH operands
are packed over one block extent the native fp4 mma cell multiplies those values as stored and applies their raw
block scales itself: that node's atom is read off the pair rather than off the A edge's leaf dtype, and its stored
slabs copy verbatim — only
an activation whose values this kernel computes takes a fill underneath them. That reading takes ANY channel arity:
the shared A stages once and each product channel adds its own codes and block-scale slab (`2 + 2N` in all), so a
fused gate⊗up MLP edge is the two-channel case of the same cell rather than a shape it declines. The fp8 (k32)
gmem-direct tier rides the same two-layer policy as the f16-accumulate family: precision-gated for the catalog
(`FP8_MMA` / the `FAST_MATH` umbrella), bindable by a pin regardless; its sm_89 hardware floor lives in the atom
registry's target filter, which no pin overrides.

The fill's `d1/smem` and `d2/smem` choices are projected independently onto every operand edge. Direct transport may
still occur in those public edge factors because a scalar node choice supports it; compatibility alone rejects a
direct or mixed edge choice beside a warp node choice that needs the fill. Fill sizing uses the contraction's
effective reduction axis. A derived unit-marker contraction therefore inherits its enclosing Fold's K axis and
carried-state seam as immutable node facts; the synthetic unit axis never controls the K chunk or mask. An untiled
choice claims neither physical-axis geometry nor a fill, so it composes with a tiled sibling without inventing an
axis disagreement.

**The fragment seam is a compatibility decision.** A fragment edge joins a consumer contraction to the one contraction
producing its computed fragment operand — nested in its A cone, or a sibling in the enclosing fold's derived step
(flash's PV reading the score). The walk decides the two at different steps, so each endpoint's option stakes a seam
entry the context reconciles whichever side arrives second: an untiled nested producer can be evaluated elementwise
into the consumer's synchronous slab, but an untiled sibling-step result cannot be replayed outside its carrier stream.
A TILED producer produces fragments, so it composes only with a warp consumer over an smem compute fill whose atom
family matches and whose slab chunk the producer's single-unit N tile fills exactly. The paired producer/consumer
register bound is NOT cross-site — the producer's
fragment block is a function of the consumer's own stage — so it filters at option construction.

**The producer band is inventory a stage can drive.** `+p<n>` rides `WORK`: an option whose resolved stage is TMA also
offers band variants (the band arms the box-copy mbarrier ring; cp.async's wait-group is issuing-thread-scoped and a
compute fill has no async load half), budgeted against the CTA thread limit. A `+p` pin that no option can drive
composes with nothing and the term stays unmapped — the band is part of the inventory, not a row key.

The band splits the CTA into warps that only fetch and warps that only compute, which is why the NVFP4 byte slab
above refuses it even under TMA, and refuses it as a LEGALITY: that slab's own TMA lowering returns the plain staged
K-loop rather than the band-splitting one, so it takes no warp inventory and the two halves are never separated —
while the CTA still widens to hold a band, because the thread budget is set from the inventory alone. The extra warps
then reach the compute body, where the box copy elects its arming thread on a wrapping linear thread id: thread 0 and
the band's first thread both match, so one mbarrier takes two arrivals against an arrival count of one and its phase
parity desynchronizes. That is a hang, not a slow kernel. The native fp4 mma cell needs no rule of its own: its
TMA stage lowers through `staged_kloop`, which hands a band to the band-splitting K-loop.

**The per-cell contraction tier partitions its K like a plain fold.** A contraction is a monoid with a ⊗ lift, so the
untiled tile candidate composes with the same `coop_reduce_moves` catalog the plain folds offer — the cooperative
bands, the ILP register chains, the transposed band — under a static K (the scalar contraction emitters carry no
masked-K band), while a tiled output contracts K serially per register cell and takes only the serial fold. A
cooperative band claims the kernel's inventory as the `t<coop>` thread inventory (`derive_inventory`), which is how
the private partial schedule reconciles it with every other site. A cooperative / ILP `REDUCE` pin reaches only
the exact per-cell node site; a tiled plan offers nothing under it, while a serial choice remains valid for every tile.

**The pointwise register strip is a `TILE` value materialized as a term variant.** The pure pointwise ROOT cell is the
one zero-axis `TILE` site (`path.family_sites`); the `map_tile_moves` ladder offers `f<r>` beside the flat per-cell
tile wherever `r` divides the static inner free extent (a masked overhang is refused because the slid last cell is no
longer a provably aligned affine base, which defeats the load/store vectorizers the strip exists to feed — measured),
and a row whose root `TILE` names a width unrolls the cell into `r` grouped loads · computes · writes at
materialization — a different term, hence a different structural identity and the variant key
(`identity_key(with_io=True, with_knobs=True)`).

**`RASTER` leads the walk as its own fork level.** The CTA launch-order codec is kernel-global with nothing for
the partial schedule to reconcile, so it is decided once per kernel, ahead of the sites: each candidate value is one
branch whose row prefix carries it and whose subtree is the whole site walk, and a kernel offering one value collapses
the level
exactly as any other one-option level does — the honest parallel to `WORK` *leading* the walk. Contraction-scoped
and static-grid only — a symbolic (masked-tile) grid renders through the dynamic decode path, which does not carry
the swizzle, so the flat `""` is the one honest value there and a live pin drops with the other choice-layer drops.
The row spells the codec value; the kernel materializer's grid_tile seal applies it where the 2-D `(m, n)` block
grid exists.

Because a site's options are a function of static problem facts and the row alone, a node that projects an empty
factor does so under every context. Otherwise Algorithm 1 owns emptiness: a row may name a value no site can take,
and compatibility may reject every cross-factor combination. Both outcomes produce no schedule leaf; neither one changes
a factor or falls back to an unrelated row. A term with no schedule remains unmapped for the scalar materialization
path.

A row is the kernel's WHOLE identity, so a family the walk decided nowhere is spelled at its declared OFF rather than
left absent — otherwise two rows of one kernel would carry different family vocabularies and the evidence hierarchy
would not join them. A schedule row also ALWAYS spells the kernel-global `WORK` (the leaf writes it unconditionally,
empty when nothing claimed an inventory), and a structural arm's knob delta — a cut, the cross-CTA split's `g`-half
or its unsplit receipt — never does: that is the one stated marker consumers use to tell a complete schedule row
from a kernel-set decision (`search/ranking` filters on it). Whether tensor cores were on offer is no part of a row:
the featurizer asks the scheduling problem when it featurizes a schedule row (`Featurizer.warp_eligible`, the
`S_warp_eligible` column). The answer is read off the sites' own atoms, not off the rows, so a pin naming the scalar
tier cannot erase "tensor cores were on offer here" from the rows it does enumerate.

**The session kernel cache.** Greedy lowering of one kernel is a function — the tile its kernel-set decisions start
from in, lowered `KernelOp` out — and `pipeline/kernel_cache.py` memoizes it at its boundary: `tile/cut/010` fetches a
materialized lowering (io rebound through `Statement.rename_buffers`) ahead of the cut, and `lowering/kernel/001`
harvests every single-kernel lowering under that tile before the kernel rewrites, which are one walk each and so run
on a hit as on a fresh kernel, and above the per-graph negotiations (zero-init delegation, code generation) that
deliberately sit below the boundary. The tile is the hit's `source`, so a hit's name and code are a fresh lowering's,
and each piece a cut leaves is cached as a kernel of its own. Caller-owned on `Context.kernel_cache`
(nothing installs it by default), greedy-only (tune strips it, pricing probes strip it), a split's origin poisons its
key.

**The domains and pool identity.** Each `schedule()` call projects fixed independent domains from `p` and `t`, builds
one immutable `c`, then evaluates Algorithm 1(c, p, t). `Fork.pool_id` stamps the deploy identity, target, ordered
free-axis extents, exact codec vocabulary, schedule-parameter fingerprint, and split receipt; it keys the greedy
decision memo without weakening any enumeration input, and it seeds a budgeted pool's draw. The fingerprint
(`knob.schedule_pin_fingerprint`) spells the pins as the enumeration reads them: the schedule-family pins as set,
and the precision gates by effect — a gate `precision_pin` resolves ON, nothing for one OFF. Unset gates follow the
enabled `FAST_MATH` default. Equivalent effective gates enumerate the same rows, share one stamp, and draw the same
subset regardless of how their pins are spelled. Sampled lazy enumeration remains
behind the explicit classic reconstruction boundary.

**A schedule ranks one kernel; a kernel set is decided before it.** A schedule fork picks one alternative and its cost
is that alternative's latency. A cut — and a cross-CTA split — changes which kernels exist, which is why each is a
separate structural decision with a separate rule (`policy/greedy.greedy_decide`: a measured arm, priced as the sum
of its pieces' rows, else the placement prior over the kernels each arm leaves) rather than something the per-row
prior can rank. No arm is scheduled to decide it; each piece is scheduled afterwards, at its own fork.

The scheduler does not classify, pair, bind, fuse, demote, or otherwise derive an alternate compute tree.

## No shape-specific pattern matching

A pass must not dispatch on enumerated shapes ("if this is the gated-MLP body do X, if it is the QK^T body do Y").
Each named shape that needs handling is evidence of a missing GENERAL rule; find the per-element formulation that
makes the old and new shapes degenerate cases of one code path. Shape dispatch compounds: every new model
architecture would add a sibling branch to every pass it touches — the combinatorial explosion of compiler
complexity this invariant exists to prevent. It also breeds divergent incidental behavior (per-branch dtype or
layout rules that drift apart) and silently narrows coverage to the shapes someone happened to name.

How to comply:

- **Write the rule per element, not per shape.** Total lift converts every reduction from its own `Accum` statements;
  nested reductions remain nested `Fold` statements regardless of which frontend operation produced them.
- **Gate in the negative.** Enumerating admissible shapes is shape matching by another name. Walk the body and
  report the first thing the transform *fundamentally cannot do* (an epilogue folds unless it has an ineligible op or
  dependency) — the eligible set then grows with the code generator instead of with a hand-maintained list.
- **Bail conservatively on well-formedness, never on shape identity.** `return None` / `RuleSkipped` for a body
  the rule doesn't fully understand is fine; the conditions must be structural properties (escaping values,
  symbolic extents, mixed dtypes), not "is this the X kernel".
- **Phrase dataflow conditions over cones, don't hand-roll the walk.** `Body.backward_cone` is the shared slicing
  substrate: a rule asks for a cone and judges its *properties* (members, external reads, escapes) — construction
  never fails, so every bail stays a rule-side condition. See the dependence-cones section of
  `compiler/ir/ARCHITECTURE.md`.
- **When generalizing an existing rule, normalize its incidental divergences** (one dtype rule, one index rule)
  and name the behavioral deltas explicitly in the commit — don't preserve two behaviors behind one entry point.

Lowering a multi-source `IndexMapOp` preserves predicate dtype: an explicit source predicate is substituted unchanged,
and an unconditional fallback is a boolean `Literal(True, "bool")`. The rendered CUDA condition remains `1`, while
Loop IR persistence and vectorized reference evaluation retain the boolean type required by `Select`.

Before fusion, `090_spell_store_rounding` turns a public narrowing reduction store into a typed `copy` value. A
decomposition may place one transient, shape-only buffer between the accumulator and its public pass-through store;
that direct private copy inherits the same accumulator dtype. Actual computation over private reduction state remains
untyped, so normalization and softmax keep their f32 state until their own public result store. Fusion and placement
then preserve the typed `copy` as an ordinary statement rather than reconstructing a boundary from graph topology.
The frontend's index-map composition can delete the public buffer a decomposition's transient reduce stood behind (a
linear's result under its reshape, composed into the consumer's operand map). When the consumer's own result is
transient too, the transient buffer is then the value's only storage, so it becomes public and its rounding is spelled
like any other; a composition whose consumer writes a public buffer keeps its spelling.

Constants are bound into the body before fusion too, where every op is a kernel and every read of a constant is a
load at an index. `095_bind_constants` replaces a load the body can state exactly with a typed `Let`. The value then
belongs to the Loop body and its exact identity, and the unused input leaves the kernel ABI. This is an exact
representation of an immutable compile-time value, not a schedule choice, and it answers to no knob.

- A load from a static scalar (`ConstantOp.value`) becomes its literal. An FP32, FP16 or BF16 one is the storage-rounded
  value: an infinity where the traced value is past the type's range (a `-1e9` mask fill at FP16), the type's quiet NaN
  for a NaN, and signed zero remains distinct through normalization, fusion and identity. The `Let` carries the storage
  type. The binding stays where it is, because a literal alone computes at its reader's type; the PTX compiler loads
  that binding as the 16 bits of its format, and the CPU backend and the host runner hold it at FP32, which holds every
  value of both formats. An integer or a boolean one is the value its storage holds, where the traced value is that
  integer and fits the type. FP64 and the 8-bit float types retain their loads.
- A load from a generated constant (a source-free bind record) becomes an expression of the index it is read at,
  where the constant's values are one: one value, an integer sequence along one axis (`start + step * i`), equal
  blocks of one (`i / block`), or a mask that compares two coordinates. A loaded `[0, 4, 8, ...]` hides what
  `4 * coordinate` shows, and the integer polyhedron reads a comparison of loaded values as no constraint. The
  form is read from the values, not from the operations that computed them, and it is kept only where it gives
  every value. It costs no more than the load, so a table of real computation stays a buffer. Integers and
  booleans only, and a float stored as its bits (BF16, FP8) is no integer.

Runtime inputs, externally bound constants and checkpoint sources always retain their loads: a checkpoint tensor's
values are bound at load, and one program serves other weights. A static `RangeOp` needs no rule of its own:
`032_fold_constant_subgraphs` folds it into a generated constant, and its loads are stated here as any other's, so
an index or a mask built from a static `arange` is a function of the loop coordinates. A symbolic one is a loop
storing its coordinate. No width is chosen for any of these integers: the kernel lowering sizes each integer
operation from the range of its values.

FP16/BF16 matmul decomposition declares its product at FP32 before reduction. Widening only the accumulator loses
precision or overflows at each half-precision multiply, even when the dot product is representable. The explicit
product dtype survives loop lowering and fusion, so scalar and tensor-core schedules implement the same wide product.

SiLU widens FP16/BF16 inputs to FP32, computes `x / (1 + exp(-x))`, and narrows once to the output dtype. Replacing
division with multiplication by a separately rounded reciprocal can change the final FP16 result. LayerNorm widens
its FP16/BF16 input, weight and bias the same way and narrows once, as torch's does: a mean and variance held in BF16
round every row's statistics, and the normalized values with them.

Loop fusion is maximal and schedule-blind: every structurally legal merge is taken to fixpoint before lowering
considers a kernel boundary. Fusion never asks whether the merged body is recognized, schedulable by an optimized
tier, or faster than its parts. Nested reductions and multi-statistic compounds are therefore not fusion gates. A
downstream failure to recognize or schedule a maximally fused body is a lowering coverage gap; it must not be
repaired by retaining an early graph boundary.

Only semantic splice boundaries remain: internal nodes must be owned, every escape must be an explicit live output,
the splicer must preserve semantics, a region stops at a PACKED buffer it computes, and a kernel stored over a buffer
(`Tensor.alias`) shares no region with a loop computing from that buffer's old cells. Fusion does not estimate
arithmetic work and has no lowering-dependent exception.

The last is memory order. A merged kernel's threads store and load in no order fusion can see, so a kernel that both
stores a buffer's cells and computes from its old ones could overwrite a cell another thread has yet to read — a
recurrent state whose next value reads a whole column of the old one. `_clashes` pairs the store with every loop
reading the buffer, or a value computed from it, short of what reads the store's own result; no region holds a pair.
The next value is then computed into scratch by a kernel before the store, and the store copies it.

Packed here means the storage sense — `logical_elems > 1`, two e2m1 codes to the byte — not a concatenated
projection. Such a dtype states that a tensor's stored last-axis extent is half its logical one, and only a tensor
carries that relation. The splice deletes the tensor. The codes then survive as an `Assign` at the packed dtype, a
value with no extent, and a consumer's index names half a byte rather than one whole element. The merged body answers
that by carrying the graph's own pack arithmetic into the consumer, deriving the whole byte at every logical index and
reading one half of it.

The splice also goes ONE WAY, and that is what makes this a refusal rather than a maximal merge evidence may cut back.
Fusion may go maximal because `030_cut` offers each subroutine back. A cut stores the value its subroutine computes,
which here is the decoded element rather than the codes. Nothing offers the codes back. The merged form is not the
widest of several siblings; it is the only one left.

Consumer count decides nothing. One consumer or three reach the same shape: the quantize is a kernel of its own and
the codes sit in memory. The buffer's readers begin another region, with everything downstream of them, so no region
has a hole — a hole would make the merged node depend on a node that depends on it.

A loop whose every reader sits in one other region joins it. A cut materializes every buffer crossing it, so a loop
read only from the far side buys nothing where it is: its value is stored once and read once, and it is stored at
whatever shape it happens to have. The quantized activation's scale is the case that shows why this matters. Its
per-consumer reconstruction multiplies the block scale by the per-tensor one, rounds the product to f16 and broadcasts
it across the block; left on the producer's side, that broadcast is what the boundary stores — one value per logical
element where its source held one per block. Released, the reconstruction sits beside its matmul and the boundary falls
on the raw block scales instead, which is the narrower buffer and the one a consumer can index block-wise. The loop
writing the packed buffer itself never leaves, since that buffer is the boundary the refusal exists to place.

That is a boundary-placement rule, not a lowering-driven exception. It asks only which side a value's readers are on,
and it is what lets a contraction see a packed operand's two scale levels — the raw per-block byte and the k-invariant
per-tensor factor — as separate loads, the shape `ir/schedule/packing.py` reads and the block-scaled tensor-core cell
requires. Materializing the fused product instead does not merely cost bytes; it erases the block structure from the
consumer's index, and a reading that cannot prove k-block invariance declines.

There is one fusion pass and one fixpoint, and the graph decides every region before any is merged
(`010_merge_loop_ops.regions`). No region holds an op that is not a loop, and nothing else is left out: a kernel that
holds a recurrence is a member of its region like any other, and so is a running sum, a recurrence over its own axis.
Two loops share a region when the same nodes that are no loops — and the same packed producers — lie upstream of both
and a chain of loop edges joins them; equal upstream boundaries are what keep a region convex, so the merged kernel
never depends on a node that depends on it. Equal boundaries alone part two loops of which only one reads past such a
node, though nothing lies between them, so two regions a loop edge joins then merge whenever the union stays convex —
every node on a path between its members joins it too — and no member reads past a stop of its own (`_joined`). A
path there is one of the graph of regions: it enters a region at one loop and may leave it from another, so two
regions never come to read each other while each is convex among the nodes alone. Two unions can each be legal and
not both (two chains, each ending in a buffer the other's store is written over): the edges are taken in the order of
the graph, and the union met second is refused. Then any two regions no path of the graph of regions joins, in either
direction, merge, short of two that clash, whatever lies before either: their union is convex, and neither kernel
needs the other's outputs. The pairs are taken in the order of the graph's first loop of each, and one pass is the
fixpoint, since a merge only adds paths and members and a pair it refuses stays refused. Nothing narrows the pairs: a
common input would be a relation the graph states, but two kernels that read none are as legal a merge. Loops that
only sit side by side — a router's two fills, two state write-backs, projections of one stored
activation — are then one kernel, and `030_cut` offers each output region back. Regions of different extents share no
outer loop, so the kernel lifted whole is one thread block that sweeps each output in turn; evidence decides between
that and the cut. One rewrite joins one region: non-reconvergent consumers become output ports of one multi-output
`LoopOp`, and a value several ports read is one subroutine each of them calls. The partition is a function of the
graph alone, so the kernel set is the same whatever order the producers are visited in — what a walk that grew a
region from each producer and shrank it on a refusal could not promise. A region is whole when it is decided, the
side-by-side groups read off the graph of regions and not off joined kernels, so each is joined once from the loops
the lowering wrote and no join takes a kernel a join made: a region joined in two stages can take another form than the
same region joined at once. A region the join cannot build is an error (`ir/ARCHITECTURE.md`, the bound on writing a
region out), never a smaller region. That maximal result is final: no later placement rule cuts it apart.

**A fused kernel's loads say their types** (`020_type_loads`). What a kernel still loads after fusion is storage another
kernel or the program wrote, at its tensor's type, and the rule writes that type on the load, in the kernel's body and
in the subroutines it keeps. The body then says how wide each value is, and the key reads the type of an operation off
its operands. A load that already says another type than its buffer's is an error. A kernel's identity and the names of
its recurrences read the text of its body, so the lift (`010_lift`) does the same for a program that enters the pipeline
there, a stored kernel or Loop IR text: a stored kernel whose loads say nothing is the kernel a fresh lowering types. A
pass that builds a load later (a split's map) writes no type on it; `030_stamp_types` gives it one in Kernel IR.

**Measured evidence this rule is spending.** Dropping the work-growth cap and the merge-ordering pass is a deliberate
trade: both existed because of a measurement, and neither measurement has been retaken. A merge that splices a compute
producer into a still-open contraction product lands that product in gmem; on a 1-layer Qwen3-0.6B trunk at seq 512 the
losing order planned a **6.006 GiB** scratch slab against **0.026 GiB** for the other, and at batch 4 it pushed a buffer
past 2^31 elements. Separately, removing fusion's memory bound outright produced a **194x** scratch blowup and a device
fault. Maximal fusion is claimed to make both unreachable because the scratch is never materialized at a kernel
boundary the placement fork can no longer introduce — that claim is what the scratch-plan assertions must hold, and it
is the first thing to check when a trunk compile reports an implausible workspace.

Shape-only graph outputs participate through output equivalence clusters, not a separate fusion rule. A cluster is a
single-owner chain of same-dtype copies with one terminal live output and an exact proof that source and destination
coordinates are related by reshape and axis permutation. The proof matches source coordinates to mixed-radix digits
of the destination's dense flat address; equal element count without that bijection does not qualify. The splicer
composes each inverse layout into the computed source's `Write`, preserving the producer's loop structure through a
terminal flatten or transpose instead of reconstructing the reduction at div/mod-indexed copy loads. The proof cost
scales with tensor rank and expression size rather than output size.

**Split axes re-fuse where a kernel forms (`lift_kernel`).** A reshape fused into a contraction splits one of the
kernel's output axes into a nest of two (an attention projection's `view(batch, seq, heads, head_dim)` carves N into
heads × head_dim), leaving the operand loads addressing the original axis through a composite index (`wt[k, h*D + d]`).
Downstream that split is an eligibility lockout, not a slowdown: contraction binding reads the trailing free-axis pair
as `(m, n)`, so the split kernel binds the wrong row, the weight load carries a third grid axis, and the warp/mma tiers
are never enumerated — no search budget can reach a schedule family that does not exist. The canonicalization re-fuses a
free pair via the bijective reindexing `p → f/Q, q → f%Q` (semantics-preserving unconditionally) and keeps the result
only when every access folds clean: operand composites collapse to the bare fused axis (the `(f/Q)·Q + f%Q → f`
recomposition fold in `Expression.simplify`), and a store spelling the pair as separate buffer dims keeps the honest
split-store spelling — `[…, f/Q, f%Q]` when the buffer's row-major flatten folds it back to an affine address, or the
permuted `[…, f/Q, …, f%Q]` of a transposed output. The pair need not be adjacent: free loops are parallel, so the
perfectly-nested free loops between them (the `transpose(1, 2)` every attention projection fuses after its view puts
`seq` between `heads` and `head_dim`) interchange outward and the fused axis takes the inner loop's place. A body keeps
the order it was written in, so the higher digit may stand inside the lower one; that pair is tried once no pair in the
order of its digits is left. Any surviving residue elsewhere (an axis addressed alone, a predicate over the pair)
declines the pair and the nest stands. A store that reverses the quotient/remainder order also stays split because
output-storage order is canonical. Split and unsplit spellings of one contraction thereby converge to ONE canonical nest
— one kernel identity, one shape key, one golden family.

**A fold over several loops is a fold over one (`one_loop_a_fold`).** A fold may run over the loops of the digits of one
coordinate, one fold over all of them. The lift reads the digits back as the one coordinate, by the same reindexing, and
here always: the digits take each value of the coordinate once, in order, so it is the same
reduction. A term's reduce has one axis, and what its site offers does not depend on where the coordinate was cut. An
index that reads every digit reads the coordinate; one that reads a part of them reads its quotient or remainder, which
the loaders address as any blocked read. The loop of a high digit may hold other reductions or stores too. Each takes a
loop of its own, with what it reads, since the rounds of the product are not theirs.

The inverse case is normalized first: an operand pair reading one static free coordinate through both `i/H` and
`i%H` receives separate quotient and remainder loops when H divides the extent. This recovers distinct row and head
axes for contraction binding. Their separate operand reads prevent the fusion rule from undoing the split.

It runs inside `lift_kernel`, the one function every kernel forms through: the lift of a fused region, and the
re-form of every piece a cut or a split mints. Every question the lift asks, the size-one output row it binds back for
a contraction that owns no free axis included, reads the buffer shapes it is given, so a bare nest a cut is forming
and a program's loop op answer alike. A piece is therefore the kernel its own stored program forms, which is
what lets a row measured on the piece alone file under the identity the layer compile looks up. It is not a Loop
pass: a cut piece never re-enters the Loop passes (fusion there would merge the cut back), and a per-kernel form
belongs to formation, not to the graph-level passes that decide which kernels exist. It waits for fusion's fixpoint
(canonicalizing a producer that still awaits a merge could re-spell the very indices the splicer composes through)
and is not inside `normalize_body`, which has no buffer shapes (the store-side stride check needs them) and fires on
every Op construction, scheduled Tile-IR bodies included, where re-fusing axes would fight the scheduler.

The consumers that had assumed "one output axis per buffer dim" were generalized with it, all on one
reading — an axis's unit step moves its INNERMOST carrying dim (the `%` dim of a split pair): the lift's
output-ordering positions an axis at that dim (under the permuted store the quotient dim sits outside another
axis entirely, and positioning there would make the fused axis the row and the stride-`Q` axis the column);
the mma `RegStore` derives physical M/N strides from unit steps in the complete output index, including coefficients
that pack a row and head into one tensor dimension; an epilogue load's role moves only its own dim;
and `080_vectorize_stores` re-reads a run its per-dim matching declines by the row-major flat address when a
div/mod residue is present, so a row-major split store keeps its vectorized transactions (the permuted one
stores scalar on the scalar tiers — exact, unvectorized). The warp tier's fragment store evaluates the cell
base once per atom and adds `col` / `row · ldm` across it, so a split pair is mma-addressable only when the
row-major flatten recomposes it, or when the `%` dim is the innermost carrier (contiguous for `n`) with `Q` a
multiple of the atom extent — an aligned atom never straddles a `Q` boundary. That is `split_addressable`, the
per-axis address predicate beside `split_pair` in the shared addressing module, asked over the projection tail by the
scheduler's `_split_store_refusal`: a node whose store fails it binds no warp atom, and a pin naming one raises the
refusal; the scalar tiers, which evaluate every element's index, are always exact.

## Total lift at the Loop IR → Tile IR boundary

Loop fusion reaches its maximal fixed point before Tile IR. It consults neither recognizers nor schedule support and
has no placement-workspace fence.

The Tile IR boundary is one structural operation, on the kernel read with its subroutines written out (`written_out`:
each call expanded) and every loop shared that may be (`loops_shared`, which is what makes sibling reductions over one
range one loop):

1. peel the outer parallel loop chain into the unmapped placement;
2. recursively replace every remaining reduction `Loop` with a `Fold`, in the same statement position;
3. move every `Write`, including nested writes, to `TileOp.output_specs`; preserve the values those writes read,
   lifting each output loop's per-cell projection as a zero-axis term evaluated over that axis;
4. reject any raw inner loop that remains;
5. rely on each `Lambda.__post_init__` to canonicalize its local pure body;
6. let `TileOp.__post_init__` factor maximal pure product-operand cones into canonical contractions, orient each
   contraction's shared argument, merge overlapping cones into multi-result edges, and apply the closed-child rules
   over the complete tree.

Output sweeps retain only their effects after their live scalar dependencies move into operand terms. Pure members
with no remaining reader are discarded, even when no new result needs lifting. A root projection whose outputs all
come from independent operands likewise keeps no dead body that could force their separate domains into one nest.
An index-map producer that is itself a graph output remains live after composition into another consumer.

When a contraction in the lifted tree owns no free axis and the placement carries no extent-one axis already, `_row`
binds a size-one output coordinate back as an extent-one axis and lifts again, keeping the result only if the BOUND
axis is a contraction's left axis. Where there is nothing to bind into, post-init's `_implicit_unit_row` announces an
unbound row instead. A piece re-formed from its loop nest (a cut or split piece) has no buffer shapes to prove that
row from, so it keeps the row the minted piece announced: without it, a split matvec's partial tiles the partition
coordinate as its row, and every partition past the first reads the first one's slice of B. This is output-boundary
evidence, not a schedule view or shape matcher, and it widens the catalog rather than choosing inside it: the per-cell
choices stay beside the fragment ones the bound row makes reachable. Decode attention is the standing case — one query
row per head, whose score would otherwise be re-contracted once per output channel.

Which loops the regions of a kernel share is answered by `loops_shared`, by legality alone
(`crates/emmy-ir/ARCHITECTURE.md`), and a value stands outside every loop it does not read. So the grid and the sweeps
of the lift follow from what the regions read and store. Every lifted kernel is then checked for scope: a statement that
reads a name nothing ahead of it binds is an error that names it, and never a refusal a cut or a restamp may pass over.
In the GDN decode recurrence on an `[H, K, V]` state, the output `o[h, v]` and the new state both read `S[h, ·, v]`, so
they share `h` and `v` and the state store sweeps `k`. An output over `(h // 3, h % 3, v)` is a nest over the two digits
of `h`, which reads `S[3 * a + b, ·, v]`, so the state's loop over `h` is cut into the same two and shared.

A piece is first formed from its closed nest, where `Fold.lower` picks the loop order and the grid follows it. The lift
orients a single-product contraction with a computed operand by that order: two slabs orient by layout, while a computed
operand keeps whichever order the nest spelled. A cut W4A16 projection over `x + 1` would then put the weight decode in
A, where the byte-slab staging, which reads the packed weight as B, does not apply. So a piece holding such a
contraction is lowered a second time, inside one loop per grid axis, and lifted again. The loops of that chain stand in
the order of the piece's grid. The second pass lowers the terms the first pass formed, so a gate/up twin merged there
stays one term. A lowering with no axes bound would not do: it hoists grid-invariant loads above the grid loops. Other
pieces keep the first pass's form, and so does a piece whose second nest the lift cannot take whole (a native fp4
split-K partial). A reordered piece takes the new grid order even where its A stays, so a recorded schedule of such a
piece can name another block order than the one it was measured with and needs a new measurement.

`_fromloop.fold_from_loop` reads each componentwise monoid directly from the loop's `Accum` statements. It does not
classify a shape, extract a contraction, pair softmax statistics, hoist a nested reduction, or validate a reconstructed
loop. Nested reductions are ordinary `Fold` statements in the parent lambda, so source order and SSA scope survive
without a placement or value-cut analysis.

`020_twisted` is a separate algebraic rewrite over the canonical tree. It fuses every reduce that reads a reduce into
the twisted monoid a recipe recognizes (`Fold.fuse` — the pivot's state is the operand binding, the score the sub-cone
alpha-equal to the pivot's own map, the rest a channel's pattern by canonical form), hoisting factors constant along the
axis out of the fold first. The pair is two states, not two loops: the lift shares a loop wherever that is legal, so
either of the two may sit beside a state the recipe has no part for, which then keeps a fold of its own. Every other
fold that is the pivot's value (`Fold.same_of`) reads the carrier. The fused fold stores the recipe's authored INJECTION
as its lift — the singleton in the carrier's own coordinates — and names the recipe in its `twist`, so the stable ⊕
derives from it and the base contribution is a derived reading (`Fold.based`) that only a matcher asks for. Nothing is
hoisted to make attention's expectation channel read bilinear: A is what `operands[0]` supplies, so the weight may stay
a value the reading derives. Softmax, SDPA, and causal SDPA differ only in carrier arity and score/value lambdas; there
is no operation-family matcher. Nor is there an attention emitter: a carrier the recipe folds chunk by chunk
(`Fold.chunked`) is a TILE site like any other, and the tier that folds it reads the recipe's patterns and its stable ⊕,
never a named shape. `040_schedule` enumerates the complete rewritten tree. Direct contraction children and independent
roots use the same physical-axis compatibility join, even when roots reverse their algebraic M/N readings. A derived
contraction uses the enclosing Fold domain through the same parent/child interface. Materialization binds accepted
choices to placed geometry and resolved transport facts; unsupported forms remain unmapped.

### An unrolled recurrence

A chunked recurrence — a gated delta rule's inter-chunk state `S_c = f_c(S_{c−1})`, read per chunk by the chunk's
outputs — reaches the tracer as a Python loop and leaves it unrolled. Fused whole, chunk `j`'s consumer holds the
chain `f_j(f_{j−1}(… f_1(0)))` as its own operand cone, so the state is re-derived per prefix and chunk `j` costs
`O(j)`. No cut repairs that — a cut materializes within one target, and chunk `j+1`'s target recomputes what chunk
`j`'s stored.

Fusion does nothing about it: the merge rule joins the region whole, each loop's stored value a subroutine over the
cells it stores and each read of another loop a call (`assembly.joined`). The chain is then a chain of subroutines, each
calling the one before, and normalization writes it as one recurrence: the roll (`crates/emmy-ir/ARCHITECTURE.md` owns
it). The kernel that holds the recurrence is the region's one kernel, with its producers and its readers. A state
nothing reads but the next step (a triangular inverse's row substitutions, a Sinkhorn iteration) is read at its last
step alone. A value a step computes beside its state that the rest of the kernel reads is one subroutine, a value of the
step.

What the roll leaves, the join writes out whole, up to the bound on writing a region out. A chain that is no
recurrence and cannot be written out is an error, never a smaller region.

**A region across a stored edge.** A kernel may store the states of a recurrence (a running sum as the lowering
writes it), and its neighbours read and feed those stores.
The region holds them all, and the join reads each stored edge as what it computes: a reader of a state's stored
steps is a call of the recurrence at that step, or at its last where the store kept the last alone; a
buffer a recurrence's step or seed reads from a member is the member's value, inline in the step; a recurrence that
feeds another is called from the other's step. The merged kernel holds every recurrence of the region and no store of
a state. Storing is `030_cut`'s fork, decided by evidence: which recurrences become kernels of their own steps, and
which of a step's other values are stored. A kernel that would run a recurrence in one block, with no grid, is an
ordinary arm of that fork, as every other kernel is. A step that holds its producer inline
recomputes a value that reads no state once per cell of the state
until a cut stores it, so a fused arm of such a kernel is slow by construction and the seams are what make it fast.

## Kernel boundaries after maximal fusion

Maximal Loop fusion remains canonical. Tile lowering may expose three kinds of graph-fragment siblings without changing
that canonical input:

- **`030_cut`** offers the maximal fused kernel and every seam of its Loop body, each as its own arm (see the placement
  discussion above). A cut writes one workspace per subroutine and replaces every call of it with a load: each kernel is
  written from the parent's body as one body of the stores it makes. A value that is another one read at other
  coordinates (RoPE's rotate-half channels beside the plain projection) is a call of that one and stores nothing: it
  reads the other's workspace at the address it computes, so each weight is read once. A channel that reads a coordinate
  only as `i // d` where another reads it plainly (GQA's k beside q) is a subroutine of its own, computed once per group
  of `d`. What makes a subroutine a seam is what it computes and reads; operation family, expected speed, row order, and
  search-space size are not asked. A kernel that holds a recurrence offers the subroutines that read no state: such a
  value is the same at whichever step reads it, so its kernel computes every step's cells ahead, the step among the
  workspace's coordinates where the value reads it, and the kernel that keeps the state reads them back. A value that
  reads the state runs inside the step and is no seam. A workspace spans its subroutine's parameters, laid out by the
  cut's one layout rule (above), and nothing else. A pointwise subroutine's workspace keeps the dtype the value is
  computed at, including any explicit rounding in the producer. A downstream output encode cannot choose that earlier
  operand's precision: a BF16 operand feeding an FP8 output remains BF16 at the cut. A choice between values of one type
  passes one of them on, so its workspace has that type; a choice of several types has their promotion. An operand
  decoded from codes the kernel itself quantized is stored as its codes, at the storage dtype, and each reader decodes
  them; a packed dtype's codes are not (the packed buffer discussion above). A reduction's workspace holds the f32
  carrier (i64 for integers). Where a rounding is its one reader (the spelled store rounding above) the seam is the
  rounded reduction: the piece stores the converted dtype and each reader loads it as it is, so the edge stays a slab
  the copy transports and the chunk tier's streamed value accept. The new producer and consumer are fresh unmapped
  TileOps, so further legal cuts and schedules use the same ordinary passes. Cross-CTA partial workspaces order their
  free axes by output storage layout. An unpinned cut may expose more cut choices. A pinned cut decides the one fork its
  pins name: each piece it mints is a new kernel, marked with the `cut.piece` node hint, that no pin names unless a
  kernel pin on its name does, so a piece no pin addresses takes the fork an unpinned compile's piece takes — evidence,
  the prior, or a strict refusal. A pin that decided a piece too would leave its own seams never measured, and a piece
  fused with no fork asked can be one thread block that recomputes its whole cone per cell. If the parent already
  carries a cross-CTA split receipt, every placement piece inherits it, so a later cut cannot make the same split
  pending again. A piece minted by a structural apply stays in the ordinary pass sequence; no schedule-specific visitor
  discovers or realizes another placement decision.

- **A transposed constant may keep source storage.** The folded transpose and source layout are separate arms after
  placement. The source arm replaces the constant input and reverses each two-dimensional read, then forms a fresh
  kernel. The replacement constant keeps its original binding name and source metadata. Equal read expressions permit
  a joint source arm for several weights. A measured row on each resulting kernel prices the choice; no shape or
  expected-speed rule decides it. The cut pass offers a layout fork per kernel; the first kernel to decide fixes the
  layout for the program, so the arm is priced over the program: the rows of every reader the decision settles, each
  as the kernel that layout leaves it, all-or-nothing (`layout_readers`, `reader_kernel`). A reader whose placement
  is still open meets its cut fork first, as it stands, and its pieces take the settled layout at their own forks: the
  compile never forms it whole in the arm's layout, so a cut recorded on it as it stands prices the arm for it too.
  Every other reader is then
  offered that layout only, and a reader the cut pass no longer offers a
  layout fork (a kernel the pass no longer decides at all — the rule's own gate, `takes_kernel_set_decision`, is the
  offer's first test — one that carries a state, a read other than through 2-D indices) keeps it folded, because
  serving holds one device copy per layout, and outranks a settled layout. A reader is a kernel that loads the
  weight, so a cut's sibling piece binds only what its re-formed tree reads: a weight it listed without loading held
  the weight folded against every settled layout. Across programs that share a weight's
  copy, a compile under `settled_layouts` offers a settled weight in its layout only, and equal reads settled source
  together as their one joint arm, the decision they were taken as; the golden replay compiles a recorded route under
  the layouts the route recorded the same way. Unlike a `LAYOUT` pin, it constrains a fork only where one arises. `fork_less_reads` names the weights some kernel reads with no layout fork; a family of
  programs settles those folded before any of them decides.

- **The cross-CTA reduce split is structural.** Splitting the reduce axis across CTAs into a partial and finalize
  changes which kernels exist, so `030_cut` offers it after stored-edge placement and transposed-constant layout,
  before any schedule is enumerated.
  Each fresh piece then enters the ordinary schedule pass with the partition receipt described below.

**Every split piece is a new kernel.** The rewrite consumes the scheduled kernel and returns fresh unmapped Tile IR
for the partial and, when required, the finalize. The partial keeps the same `Fold(init, combine)` over an axis
slice; the finalize identity-lifts stored state tuples through that same monoid. This is one carrier-independent
path for additive and exp-family folds. Each piece has an identity of its own and chooses its own schedule.
The finalize merges one stored state per split per cell and offers the ordinary legal reduction schedules, including
serial, register-partial and cooperative folds. Evidence decides whether distributing those partials pays.
The finalize tolerates a bare `WORK`, `RASTER` or `REDUCE` pin its own domain cannot take: it may name the partial's
row, so the finalize keeps its catalog instead of refusing every row. The post-compile pin check still asks that
some kernel realized the pin. The partial and every other kernel keep the refusal.

A selected cross-CTA split is recorded structurally by an axis `Window`. The scheduler refuses to repartition an
axis that is already a slice, including partition axes nested inside the complete Fold tree. The one-kernel atomic arm
also splices a graph so it restarts the ordinary pass scan with the consumed schedule removed.

Both forms keep their uncut or unsplit sibling addressable. Evidence chooses among them; neither greedy policy nor
schedule enumeration may hide a legal kernel set.

The atom spec is subtyped by kind (`ir/atom.py`: `AtomKind` is the fixed mma cell selected by name; `ScalarAtom`
is the plain scalar fma cell). The kernel binder reads any lifted fold, so a nested
contraction reached through a composed edge binds through the same path — a tier is a node gaining a `Tile`, never a new
path.

An atom's logical cell and PTX instruction shape are separate. The Volta `mma_m8n8k4_f16_f32` atom is one logical
16×16×4 warp cell because one instruction performs four independent 8×8×4 operations; its fragment layout maps those
groups onto four output quadrants and carries 2/2/8 A/B/C registers per lane. SM70 has no `ldmatrix`, so the same
cooperative m8n8k4 lane map gathers fragments from shared memory, and every staged operand — a copied one and the
materialized peers of a compute fill alike — moves through the blocking vector copy (`sync_copy_staging`: ordinary
vector global loads and shared stores fill the existing slab ring). The atom takes a COMPUTED edge like any other:
the compute fill writes the plain row-major slab the cooperative gather already reads, so a fused producer cone —
and a materialized `a` whose dtype the atom cannot bind, through the converting fill — reaches the tier here exactly
as it does on the newer families. The generic staged-loop scheduler still owns `d<n>` slot rotation and `/p<n>`
register-fragment pipelining; blocking copies make deeper shared rings correct but do not promise copy/compute
overlap. The chunk tier also repacks a Volta C fragment into each four-column A slice with warp shuffles, so paired
attention contractions stay on tensor cores; the scheduler admits only chunks that contain a complete logical C
fragment. Target capability predicates select this family below SM80 and the established `m16n8k16` families on
SM80 and newer; an incompatible atom or copy-transport pin fails instead of lowering through instructions the target
cannot execute.

**The f16-accumulate atom sibling** (`mma_m16n8k16_f16_f16`, C→f16 — atom names follow
`mma_<shape>_<ab_dtype>_<acc_dtype>`, the compressed PTX/CUTLASS D.A.B.C order, with no acc-unspecified alias): on
the consumer GeForce dies (sm_86/89/120)
f32-accumulate HMMA runs at HALF the f16-accumulate rate, so this atom keeps the whole mma chain on the full-rate f16
accumulator and the lowering promote-folds the packed f16 partials into f32 shadow fragments per K chunk
(`FragmentPromote` — the staged bk slab is the cadence; gmem-direct promotes every `_atom._F16ACC_STEPS` steps plus a
final fold). Precision-gated enumeration — an explicit `EMMY_F16_MMA_F32_ACC=1` admits it on
any target where the atom is statically available, while the `EMMY_FAST_MATH` umbrella admits it on the consumer-die
ccs only. The policy filters the catalog; an authored `TILE` row bypasses it.
The realized fork is identified by the `TILE`
codec's atom token and priced by the `MMA_acc_bits` feature; f16 only (mma.sync has no bf16-accumulate form).

**The move catalog** (`ir/schedule/catalog.py`) supplies the static choices projected into the classic domains.
`scalar_tile_moves()` is the union of three fixed scalar tile products: pure register tiles, a one-dimensional N-thread
ladder, and two-dimensional thread tiles × per-thread register tiles (`block_threads ≤ 1024`), with the per-cell
`""` tile as one more member. The normal cooperative-reduction catalog is likewise the fixed cooperative-width × ILP
product. The scheduler projects these alongside the warp and transport catalogs. Every accepted leaf is a complete
`Schedule` with exact integer node ids and `(consumer, operand)` edge tuples. A row selects from those exact
catalogs without changing them.
The producer band is a fixed kernel-domain factor (`""`, `+p1`, `+p2`; since step 7 a resolved band is spelled in
`WORK`, never a per-row `WSPEC` key). Compatibility accepts a nonzero member only on a warp row over resolved **TMA**
transport without a cross-CTA split and within the thread budget; a row can select a member but cannot add
another width. A computed-operand contraction enumerates scalar register-tile rows: the scalar atom evaluates the
cone once per operand row or column and reuses it across the sibling register cells. Independent product channels
share the A operand on that tier too. A planar whole contraction also offers synchronous staging at depth one when
each computed operand depends only on its own output coordinate. It also enumerates its warp rows with the mandatory
resolved `sync` compute-fill
stage at BOTH depths
(`d1` + the asymmetric B-only prefetch ring `d2` as fork siblings — the M=512 occupancy loss inverts at decode M,
so the depth is measured per shape), crossed with the shared `RASTER` launch-order candidates (its B stripes
re-stream per M-tile row, exactly the grouped order's L2 reuse — `gn8` measured −8% on the gemma gate_up fused
edge, 5090). The **redundant-statistic split-K** form is no longer a schedule row: the structural
`030_cut` pass
slices the contraction across CTAs BEFORE any schedule is composed, each block a range of the reduce axis,
while a statistic over a distinct axis stays full-row in every partition (each recomputes it, which is
cheap on the small-free decode shapes and is left to evidence to price), and the wrapping zero-axis fold's
projection folds into the deferred finalize. Multi-channel (gate/up) nodes split too: the sliced contraction
carries the true N-component identity-family carrier (one additive state per channel), the partial stores each
channel's raw state to its `ws[comp, ksplit, *cell]` slice — no ⊗-combine in
the partial — and the deferred finalize folds every component before applying the combine projection once.
Multi-channel scalar staging keeps one slab per streamed channel and sizes them at their own operand dtype.
`TILE` values reach each site through the exact codec spelling: an explicit `TILE@<route>`
names one site when sites need different values, while the canonical bare spelling names one site among those that
support its value. A value no applicable site can take leaves no schedule rather than changing a factor. Staging
additionally
requires the staged BUFFER dtypes to match the atom's operand dtypes — a slab fill byte-copies and cannot
convert; gmem-direct fragment loads convert
per element and keep the warp tier either way. To keep that gate from silently disabling staging on real models,
traced dtype CASTS are first-class: a dtype-changing view splits into a source-shaped elementwise `copy` + a pure
map at the frontend (`optimization/005_split_cast_from_indexmap`). Which
side of a cast a fused region lands on is fusion's ordinary outcome; a mixed-dtype A that misses a wanted tier is a
schedule-domain coverage question, answered by extending the domain and re-tuning, never by a pass pre-deciding the
fusion direction.
Two catalog invariants hold: every recorded golden's `WORK`/`TILE`/`STAGE`/`REDUCE` stays a **member** of the
enumerated grids (the permanence test in `tests/compiler/test_golden_configs.py`, site-aware since the step-7
re-spell — membership means the replayed pin resolves to a slice the catalog hands out; a space edit can never
silently orphan a golden into unreachability again, the sixth sweep's `.s512` regression class; the scalar reg grid
carries the golden-informed deep-FM points `f2x6..f2x14`, `f4x6..f4x26` for exactly this reason), and a cross-CTA
split deploy records a schedule identity per **piece**: each is a new kernel that reached its own fork, so each
carries the row it chose. (The engine merges knobs forward on 1:1 rebinds only. The split's earlier fix was to
stamp the pre-split row onto the partial by hand, which made the A/B table readable at the cost of attributing one
kernel's decision to another; minting the pieces unmapped removes both the stamp and the misattribution.)
