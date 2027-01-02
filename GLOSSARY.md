# Glossary

This file defines the project-specific and technical language used in the Emmy course and docs. The definitions
describe how a term is used in Emmy; they are not meant to replace a full textbook definition.

## Machine learning and model serving

- **Large language model (LLM)** — A program trained on a large amount of text to predict or generate language. In
  this course, an LLM is mainly a chain of tensor operations that must run on a GPU.
- **Model** — A collection of mathematical operations and learned numbers called weights. The operations describe
  what to compute; the weights contain information learned during training.
- **Weight** — A number learned during model training. A real model contains millions or billions of weights,
  usually stored in tensors.
- **Tensor** — A rectangular collection of numbers. A scalar is a zero-dimensional tensor, a list is one-dimensional,
  a table is two-dimensional, and higher-dimensional tensors can represent batches, tokens, or model features.
- **Shape** — The size of every tensor dimension. A tensor with shape `(2, 8, 16)` has 2 groups, 8 rows per group,
  and 16 values per row. The meaning of each dimension depends on the operation.
- **Dtype (data type)** — The format used to store each tensor value, such as 32-bit floating point (`float32`) or
  16-bit floating point (`float16`). Smaller formats use less memory and can be faster but may lose precision.
- **NVFP4** — NVIDIA's 4-bit float weight format: e2m1 values (1 sign / 2 exponent / 1 mantissa bit, no inf/nan
  codes) packed two per byte, each block of 16 values sharing an fp8 e4m3 scale, plus one f32 per-tensor scale.
  Checkpoints are published with TensorRT Model Optimizer ("modelopt") or llm-compressor. Blackwell tensor cores
  multiply e2m1 natively; older cards decode to 16-bit first.
- **Inference** — Using an already-trained model to produce an answer. It is different from training, which changes
  the weights.
- **Token** — A small piece of text represented by an integer. A tokenizer converts text into tokens before an LLM
  processes it.
- **Embedding** — A list of numbers representing the meaning or features of an input. Similar inputs often have
  nearby embeddings.
- **Batch** — Several inputs processed together. Batching often makes better use of a GPU.
- **vLLM** — An external model-serving system. It owns the HTTP API, request scheduling, tokenization, batching, and
  other serving work. Emmy can plug compiled model operations into that system.
- **Transformer** — The neural-network architecture used by most modern LLMs. It processes token representations
  through repeated layers containing attention and other tensor operations.
- **KV cache (key/value cache)** — GPU memory that stores attention information for tokens a model has already
  processed. Reusing it avoids recalculating the entire earlier sequence during text generation. A paged KV cache
  manages this memory in fixed-size pieces.
- **Request memory** — The one device allocation native serving makes at load for every request's KV cache and
  recurrent state. Each admitted request takes a **region** of it, zeroed, and gives it back when it ends; programs
  reach a region through page tables the host writes before each step.
- **State block** — The part of a region that holds one copy of every recurrent state buffer (a Gated DeltaNet
  layer's state and convolution history). A step reads the current block and writes the next state into the block
  after it, so no step copies state.
- **Hugging Face** — An ecosystem for publishing and loading models, datasets, and related tools. Emmy can trace
  compatible models loaded through Hugging Face libraries.
- **Mixture of experts (MoE)** — A transformer variant whose feed-forward block holds many independent "expert"
  networks; a small router picks a few experts per token (token-choice top-k) and their outputs are combined by the
  router's weights. Only the chosen experts run, so compute per token is a fraction of the weight count.
- **MoE third seam** — How Emmy serves an MoE layer: the compiled post-attention program stops at the post-attention
  norm, the router and the weighted combine run in plain torch, and each chosen expert runs one shared compiled
  expert program that receives that expert's weight slices as inputs. "Third" because the generative serving loop
  already alternates compiled programs with torch at two places (RoPE and paged attention).

## Compiler concepts

- **Compiler** — A program that translates code from one form into another. Emmy translates PyTorch model operations
  into CUDA code.
- **Operation (op)** — One unit of computation, such as add, matrix multiplication, softmax, or RMSNorm.
- **Affine form** — The canonical spelling of a sum: like terms merged, zero terms dropped, the terms ordered from the
  largest coefficient to the smallest (`a - b`, never `-b + a`), a whole-number coefficient or offset spelled as the
  integer when no float literal fed the sum (`x + x` is `2 * x`; once a float literal fed it, every literal the sum
  spells is a float: `2.0 * x`, `x - 8.0`, `2.0 * x + 2.0 * y` for `x + x + 2.0 * y`, and a sum that would spell none
  keeps `1.0 * x`, since the literal is what makes an operation over integer operands a float one), the offset last
  (`2 * x - y + 0.5`). Its coefficient domain is the expression class of the field: an `Index` folds integer literals
  alone and keeps every quotient a term, since integer division floors; a `Value` folds any literal and a quotient by a
  float literal into its reciprocal scale. The body of a pure term is spelled this way. A Loop IR body keeps a sum as it
  was written, and the kernel's key reads two spellings of one sum alike. An **affine region** is the part of an
  expression the form covers: the sum with its differences, negations and literal scales, down to the names, literals
  and other operations it reads, which is one node of the Tile IR.
- **Integer polyhedron** — The integer points a conjunction of affine comparisons over loop coordinates holds at
  (`i < s + 3 && s + 2 <= i && j < i`), and the type that holds such a condition (`IntegerPolyhedron`, beside the affine
  form in the `emmy-ir` crate and in `ir.expression`). It is built a constraint at a time, each scaled to its smallest
  integer coefficients where that is exact and held once: a tighter bound takes the place of the looser, a bound that
  meets the opposite one makes the equality they are, and a contradiction leaves no point. A coordinate is an axis a
  loop binds; a comparison that reads a loaded value is no constraint, since the value may be a float. A pass asks it
  what a condition says (the range of a coordinate, what a coordinate is pinned to, whether another comparison follows
  or cannot hold) and never reads how the condition is spelled. It answers exactly or not at all, and a test that is not
  affine in the coordinates is no part of it.
- **Quasi-affine sum** — An integer expression read as whole multiples of names and of quotients by a number, and the
  type that holds one (`QuasiAffine`, beside the affine form in the `emmy-ir` crate and in `ir.expression`). Integer
  division floors, so a remainder is the sum less its quotient taken the divisor's times and is no term of its own:
  `x % 8` is `x - 8 * (x / 8)`, and a digit of a coordinate, `(x / 4) % 2`, is the quotient by 4 less twice the
  quotient by 8. A quotient is read down to one form by what holds of every integer, and one the ranges hold in one
  block of its divisor is a number, so `(8 * a + b) / 8` is `a` for `b` in `0..8`. Two expressions that read alike
  are equal at every value; two that read apart may be equal still. The form of an index is such a sum, or one choice
  between two, and the simplifier spells every quotient and remainder of integers by a number as this sum writes it.
- **Graph** — A representation of a program as nodes connected by data-flow edges. A node usually represents an
  operation; an edge means that one operation uses a value produced by another.
- **Node** — One item in a graph. In Emmy, it stores an operation, the names of the input buffers it reads (usually
  the producing node's ID), one or more output tensors, and optional hints.
- **Twin** — One width version of a serving program, traced so a golden can record and audit it: a serving
  wrapper's program (a GDN layer's state program, an attention layer's pre or post program) at M=1, the decode
  bucket, the prefill bucket, or symbolic (any width), or a native generation program at the width it is compiled at
  (`greedy1-native`, `gdn16-native`). A wrapper's twins bind the same checkpoint tensors and share one device copy of
  each.
- **Folded / source layout** — The two ways a kernel can read a transposed weight: through the transposed copy the
  loader stores (`<w>`, folded) or from the checkpoint's own layout with its reads reversed (`<w>__source`, source).
- **Multi-output node (MIMO)** — One graph node or kernel that writes several output buffers. Independent terminal
  branches may fuse into one MIMO kernel while retaining one output port per observable value.
- **Seam** — A place a kernel can be cut: a subroutine of the kernel, or a reduction it folds. The cut makes the
  subroutines where it reads the kernel: each reduction, with its rounding where a rounding is all that reads it, and
  each value that is repeated work (a value that goes into two computations, or one a loop repeats and placement cannot
  move out). A recurrence is one already. The seams are read off that reading of the kernel, with no search. A piece
  stores the subroutine's value in a workspace that every call then loads. A seam is spelled by the key of its value,
  `PLACE@v_<12 hex>`, taken as the kernel that stores it, so it moves with no spelling of the kernel; a value with no
  key by its subroutine's name, `PLACE@s_<12 hex>`. An output region is the other kind (see Output-owning cut). A value
  no piece can compute ahead of the steps it reads — a value of a step, or a value that reads a recurrence the kernel
  runs itself — is a seam with one arm, `keep`: the kernel itself computes it once (a value of a step once a step) into
  a buffer of its own, which every reader loads. It is offered where one block owns each cell of that buffer with every
  reader of it.
- **Piece** — A kernel a kernel-set decision leaves in place of the kernel it was taken on: a cut's piece computes a
  seam's value or an output region, a split's a partial or its finalize. Each is a brand-new kernel (see Structural
  fork), with its own name and its own forks.
- **Workspace** — The buffer a cut's piece stores a subroutine's value in, over the subroutine's parameters, laid out
  as the kernel that reads it walks it. Every call of the subroutine becomes a load of the workspace at the call's
  arguments.
- **Output-owning cut** — A placement cut whose piece writes some of the kernel's OWN output buffers rather than a
  workspace: the cut of an output region, spelled `PLACE@store.b<n>`. Outputs whose stores share a statement, a
  pointwise value or a recurrence are one region. Offered including when the pieces use the same grid.
  It can separate fused sibling producers again; each piece may also bind a store's sweep axis that the fused
  kernel could not bind across all its stores.
- **Full-projection cut** — A composed placement decision selecting each contraction, each reduce evaluated once
  ahead of an output sweep (the row's statistic), and each output region, using seams the placement fork already
  offers.
  Its workspace producers can fuse again and separate through output-owning cuts.
  Offered where every output has one producing branch and some
  branch is not about a single reduce: the compiler then builds the kernel around one reduce and runs the rest
  serially inside it, where none reaches a tensor-core tier, while no axis rides every store's sweep path, so the
  launch has nothing to spread over either.
- **Joined cut** — A placement cut whose one piece both produces a workspace value and writes an output-owning
  region of the same kernel. Offered when the region does not call the subroutine and both call a third seam;
  spelled by one key naming both, `PLACE@<value>+store.b<n>=cut`. The GDN decode recurrence reads its state in
  one kernel this way.
- **Output equivalence cluster** — A single-owner chain of same-dtype copies that preserves every element's flat
  address while changing only shape. With one terminal live output, the splicer may retarget the computed source's
  `Write` across the cluster instead of reconstructing its computation at the copies' loads.
- **Intermediate representation (IR)** — A compiler's internal description of a program. Emmy uses several IR
  stages. Early stages resemble PyTorch; later stages explicitly describe loops, GPU threads, memory, and CUDA
  source.
- **Dialect** — The vocabulary allowed in one IR stage. For example, Tensor IR uses tensor primitives, while Kernel
  IR uses hardware-oriented statements.
- **Frontend / backend** — The frontend reads and represents the source program, such as PyTorch operations. The
  backend turns a lower-level representation into executable code for a target such as CUDA.
- **Pass** — One ordered compiler phase. A pass searches for known patterns and rewrites them into a form suitable
  for the next phase.
- **Body normalization** — What every Loop IR body goes through at construction. It gives the **kernel written out**: a
  chain of values that are one step taken again and again rolled into one recurrence (the **roll**), every subroutine
  call but a recurrence's expanded, a loop of one trip written as that trip, and every expression simplified. Loops,
  statements and sums stay as they were written, so two spellings of one computation may be two bodies; the kernel's key
  is what says they are one kernel. A kernel that loads a cell ahead of its store is refused. Normalization answers to
  no knob, pin or evidence; a transform that something decides is a pass, not a normalization step.
- **Body optimization** — The steps a Kernel IR body takes at construction (`optimize_body`), each of which removes
  work: the exact simplifications, every value computed once, a value moved out of the loops that repeat it, unread
  values dropped. The body keeps the loops and the order its passes wrote, since no identity reads it. Like
  normalization, it answers to no knob, pin or evidence.
- **Subroutine** — A value of a Loop IR body over coordinate parameters, defined once and read by a call at the cells it
  needs. A recurrence is one with a seed (see Carried state). A Loop kernel keeps its recurrences and what their steps
  call; fusion's join and the cut write any other value as one while they work (see Seam). Its name is a hash of its
  text (`s_<12 hex>`), so two spellings of one value have two names.
- **Storing kernel** — The kernel that stores a subroutine's value: its body under loops over its parameters, with one
  store of its result at those parameters. Its key is the name of a cut at the value (see Seam).
- **Box** — The cells a subroutine's parameters range over: one extent for each parameter. The cut gives a subroutine a
  box that holds every cell a call of it reads, so a box may hold cells no call is at.
- **Skeleton** — What a block of Loop IR computes once its integers are left out: the integer each coordinate expression
  adds, and the static extent of each loop. Two blocks of one skeleton may be one step at two places, and their integers
  say how far apart: what the roll of a recurrence compares.
- **Statement type** — The type a Loop IR statement belongs to: `Loop`, `Load`, `Accum`, … They are declared in one
  list in the `emmy-ir` crate, each shared or of the Kernel IR; each is a Rust struct and a Python class of the same
  name. A statement is one instance of its type in a body.
- **Expression class** — Which of the two kinds of scalar arithmetic an expression field admits: `Index`, integer
  arithmetic over integer operands (an index, an extent, a guard), or `Value`, every operation over any operand (the
  value an `Assign` or an `Accum` computes, a condition). Every expression field of a statement type declares one, and
  construction refuses an expression outside it.
- **Rewrite rule** — A small compiler transformation. It recognizes a pattern, such as RMSNorm, and replaces it with
  equivalent lower-level operations.
- **Pipeline** — An ordered sequence of compiler passes. The output of one stage becomes the input to the next.
- **Decomposition** — Breaking a complex operation into simpler operations. Emmy decomposes recognizable PyTorch
  operations into a small set of tensor primitives.
- **Primitive** — A basic operation used as a building block, such as elementwise arithmetic, reduction, or index
  mapping.
- **Elementwise operation** — An operation independently applied to corresponding tensor elements, such as adding
  two tensors.
- **Reduction** — Combining many values into fewer values, such as summing a row or finding its maximum.
- **Chunk** — The slice of a reduction axis one loop trip folds. An ordinary staged contraction derives it from the
  resolved `STAGE` K width. The twisted carrier's tensor-core tier instead uses the `TILE` atom's K width and has no
  `STAGE` choice. It is schedule data, so it never appears in a term: the tier folds the recipe's pivot and channel
  partials, then performs one merge through the stable ⊕ per chunk instead of per element.
- **Scan (prefix reduction)** — A reduction that also stores its running state at every step, such as `cumsum`. In
  Emmy a scan is a Fold with an **observer**: a pure per-step function over the carried state whose results only
  kernel-boundary output writes consume. A serial scan preserves every prefix directly. A cooperative warp scan
  preserves the same prefixes by combining consecutive lane groups and carrying each group's final state forward.
- **Serial axis / lagged read** — The realization of a recurrence launched once a step: a `Placement.serial` axis is
  launched once per coordinate, in order, the coordinate a runtime `int` in the body, and each launch reads the state's
  buffer at the slot the launch before stored (the seed at the first) and stores the next slot. The state lives in the
  buffer, so the step is any `Fold`. It is one of the terms the schedule offers a kernel whose steps are its outermost
  loop (`_row.launched`), spelled `STAGE@s_<hex>=serial` at the state's content; the kernel itself is always the loop
  of its term.
- **Range** — Where a loop's axis walks when that is not all of it: a start and an exclusive end over the coordinates
  around the loop and the symbolic dims (`for a4 in 0..a0 + 2 of 62:`). The values lie inside `0..extent`, so the extent
  stays the bound every index is analysed under. The simplifier decides the comparisons the range implies. The key reads
  a sum over a range and the same sum under a test of the trip alike where the bounds are numbers. A `Fold` keeps the
  range of the axis it binds. A kernel tier covers an axis from zero to a number of trips, so the schedule and the
  kernel lowering read a range as the **masked form** of the kernel: the walk from zero with each folded value selected
  against its seed past the end (`TileOp.masked`).
- **Carried state** — A recurrence's state. In Loop IR a recurrence is a subroutine with a seed: its first parameter is
  the step and the rest the cell, its body reads itself one step back (`recur(step - 1, cell)`, at any cell), and its
  seed, a subroutine over the cells or one number (`seed 0.0`), is the value before the first step. The body around
  it calls it at a step. Its steps are ordered and its step is any computation, so it has no op. A **value of a step**
  is a subroutine that reads the recurrence a step back and has no seed: the step calls it, and a call from outside
  the step names the recurrence (`call v[...](...) recur S[...]`). It is what a step computes beside its state that
  the rest of the kernel reads. No cut takes it: the cut reads the kernel with it computed where it is read. The
  kernel may keep it instead
  (`PLACE@s_<12 hex>=keep`, see Seam). A recurrence's storing kernel stores the state into a buffer
  whose first coordinate is the step, outside the loops over its cells, and reads that buffer one step back. In Tile IR
  every kernel runs its states' steps itself: the steps a loop of its term, the state one of its own buffers, whose
  first slot holds the seed. Where that loop is outermost and reads the state one step back, the schedule may launch
  the kernel once a step instead (see Serial axis). A step may call another recurrence,
  started from its seed at every call. Cutting a recurrence out into the kernel of its own steps is a choice of the
  placement fork, but for a kernel that would run it in one block, with no grid, which the lift cuts. A step affine in
  the state splits **across the sequence** (`REDUCE=g<n>k`, at the state's key `REDUCE@s_<hex>`
  where the step has a reduction of its own): a probe reads each part's affine map off two walks from known seeds, a
  prefix carries the state across the parts, and the walk runs every part from its start. A part of one step reads its
  map off the step with no probe. The parts' maps can first be composed pairwise, each composition a matrix product
  kernel over half the maps (`g<n>k<p>`, `p` compositions). A step that defines one row of the state from the rows above
  (a forward substitution) is such a map with no one matrix for every kept cell, since it writes the cells left of its
  row's diagonal. Its split composes the steps as the rows they wrote, one step a part to every depth
  (`g<steps>k<depth>`): no probe, no prefix, and no kernel that carries a state.
- **Own buffer** — A buffer a kernel stores and loads again, which no other kernel reads (`TileOp.own_buffers`): a
  state it carries from launch to launch, a state whose steps it runs itself, or a value it keeps.
- **Componentwise / twisted combine** — The two shapes a stored fold combine takes: one independent ⊕ per state (a
  planar fold — sum, max — built by `Lambda.componentwise` and read back by `Lambda.components`), or a componentwise
  monoid conjugated by a bijection (a twist) such as the exp/LSE family behind online softmax, stated by a twist
  recipe. Read off the program, never annotated.
- **Broadcasting** — Reusing a smaller tensor across a larger shape. For example, one weight per column can be
  reused for every row.
- **Index map** — A description of how output coordinates correspond to input coordinates. Emmy uses index maps for
  broadcasting, transposing, slicing, and reshaping.
- **Tracing** — Observing a PyTorch program with example inputs to capture the operations and data flow that it
  performs.
- **Lowering** — Moving from a high-level representation to a more detailed, machine-oriented one while preserving
  the program's meaning. Lowering Tensor IR to Loop IR gives each tensor primitive an explicit loop nest; fusion then
  merges loop nests where their structure permits it.
- **Total lift** — The loop→tile boundary: one mechanical conversion that turns every inner reduction loop into a
  Fold tree, turns each local output loop's projection into a zero-axis term evaluated over its sweep axis, peels outer
  parallel loops into placement, and
  separates output specifications. Unsupported non-canonical Loop IR fails formation; Tile IR has no raw-loop escape.
- **Classification** — Reading a Fold tree's stored algebra to derive a contraction or other scheduling-relevant
  structure. Context-independent Lambda normalization and contraction canonicalization happen during Tile IR
  formation; separate algebraic rewrites recover families such as online softmax. A rule that cannot classify a
  Fold leaves its plain reduction reading unchanged.
- **Runtime** — The code and state involved while a compiled program is executing. Emmy's CUDA runtime allocates
  buffers, resolves dynamic sizes, and launches kernels.
- **Fusion** — Combining operations so that one GPU kernel performs work that would otherwise require several
  kernels. Emmy fuses every structurally legal region before placement considers cuts; only correctness may retain an
  earlier kernel boundary, and a region the join cannot build is an error, never a smaller region.
- **Static shape** — A tensor shape known when compiling, such as exactly 512 tokens.
- **Dynamic or symbolic shape** — A shape containing a named value, such as `seq_len`, whose actual size is supplied
  when the program runs.
- **Provenance** — Metadata that records where generated code came from. It helps connect a final CUDA kernel back
  to the original model operation when debugging.
- **Metadata** — Information about program data rather than the data itself, such as a tensor's shape, a kernel's
  original operation, or the number of threads needed for launch.
- **Stamp** — To write a value onto a graph node or an operation as metadata that later stages can read: a tuning
  choice a fork decided. Nothing computed from an operation is stamped onto it. A kernel's name is `k_` and the first
  12 hex digits of its exact identity, computed wherever it is read, so every kernel of one identity has one name and
  the name says nothing about the operations it realizes. A kernel's *stamps* (the `S_*` features: statement and
  operation counts, loop extents, operand dtypes) keep the word but are computed from the kernel's body wherever they
  are read.
- **Mutable / immutable** — A mutable object can be changed after creation. An immutable object cannot; code creates
  a replacement instead. Emmy's graph is mutable, while many nested compiler statements are immutable.
- **Closure** — The property that a term is closed over its enclosing iteration axes: it reads only those axes,
  never a data value, since values arrive through operand edges (`Fold` formation states it). Alpha-equivalent terms
  over equal axes denote one value; over different axes they are one function with distinct values.
- **Route** — The spelling a scoped schedule key addresses a node of the fold tree by: from the root, each departure
  names the node stood on and the 1-based stored operand taken (`map.1`), and the last segment names the kind of the
  node arrived at — `TILE@map.1/twist.1/inner`. Kinds are the term's derived
  readings (`map`, `reduce`, `inner`, `twist`, `scan`); a bare family name is sugar for its one site. A carried
  state is addressed by its content instead, since no node is the state: `s_<hex>`, the name of the buffer the kernel
  was lifted with, where a row spells its storage (`STAGE@s_<hex>`). A kernel that runs its states' steps itself gives
  each of its own buffers one.
- **Twist recipe** — A twisted monoid stated as data (`ir/pure/twist.py`): a componentwise base monoid with its
  per-element lift, conjugated by a bijection ψ (transport of structure — associativity is inherited), beside which
  the recipe stores what conjugation does not give stably: one pattern per channel (the per-element map a dependent
  reduce's lift must spell, over roles), what each state is at the singleton, any state the two-pass form never had
  (Welford's count and running mean), and the fused ⊕ program in its stable spelling — two lambdas over roles for an
  open channel count (softmax's pivot advance and the one-sided scale to the advanced pivot, the channels joining
  by their shared ⊕) or one lambda over every state pair. The
  definition certifies the data. `Fold.twist(recipe)` finds the pivot among the term's operands and matches by
  position and canonical form, never by a term's names.
- **Structural identity / structural key** — A hash of a program's structure that follows no cosmetic name. It lets Emmy
  recognize a compiler candidate it has met.
- **Exact identity** — What names a kernel: a hash of its body's text, each name replaced by the order it is first met
  in, with the types and shapes of its buffers. A named size is in it and its hint is not. Two spellings of one kernel
  have two identities.
- **Key (of a kernel)** — What says that two kernels are one: the text of what a kernel stores, each value written on
  symbols with every loop trip and every named size left free, and a hash of that text to find it by. It follows no
  name, no order of statements and no way a loop is written that it has a law for. It also says which buffer and which
  size of one kernel is which of the other. The code calls it a fingerprint. A kernel it cannot tell is refused by name
  and matched to none.
- **Idempotent rule** — A rule that does not keep changing its own output when applied again. Compiler rewrite rules
  need this property because a pipeline may revisit earlier rules.
- **JIT compilation (just-in-time compilation)** — Compiling code during program execution, shortly before it is
  needed.

## GPU and CUDA concepts

- **GPU (graphics processing unit)** — Hardware designed to run many similar calculations in parallel. GPUs were
  developed for graphics and are now widely used for machine learning.
- **CUDA** — NVIDIA's platform and programming model for running general-purpose code on NVIDIA GPUs.
- **Kernel** — A function executed on the GPU by many parallel workers. In this course, "kernel" means a GPU
  function, not an operating-system kernel.
- **Thread** — One GPU worker executing a kernel. Threads are organized into blocks.
- **Block / cooperative thread array (CTA)** — A group of GPU threads that can cooperate using fast shared memory
  and synchronization.
- **Warp** — A small group of GPU threads — 32 on current NVIDIA hardware — that execute instructions together. An
  AMD card calls it a wave, of 64 threads on the Instinct cards.
- **Grid** — All thread blocks launched for one kernel call.
- **Shared memory** — Fast memory shared by threads in one block. It is limited in size and must be managed
  explicitly. An AMD card calls it local memory.
- **Global memory** — The GPU's large main memory. It has much higher capacity than shared memory but is generally
  slower to access.
- **Register** — Very fast storage private to one GPU thread.
- **Tile** — A small rectangular piece of a larger tensor computation. GPU programs process tiles so data can fit in
  fast memory and be shared by nearby threads.
- **Tile over a sweep** — The tile of a contraction whose output rides a store's sweep axis that the grid does not
  bind, a loop of the block (`Sched.swept`), such as a product inside the steps of a kernel that runs its recurrences
  itself. It is the grid tile, spelled the same (`TILE`) and laid over the sweep instead of the grid: each side tiles
  the one sweep coordinate of its own operand, the block's threads are its cells, and loops of the block walk its
  blocks where the sweep stood. A coordinate is one sweep axis, or several the operand reads as its digits. The
  kernel's `WORK` is its warp grid as it is the grid tile's.
- **Schedule** — The plan for executing correct mathematics on hardware: tile sizes, thread assignments, memory
  movement, and synchronization. Different schedules can compute the same answer at very different speeds.
- **Staging** — Moving a piece of data into faster memory before computing with it, often from GPU global memory to
  shared memory.
- **Synchronization** — Making workers wait until a required event or memory update is complete. It prevents threads
  from reading data before other threads have finished producing it.
- **Contraction** — A multiply-and-combine operation over one or more dimensions. Matrix multiplication is the most
  familiar example.
- **Carrier** — The temporary state maintained by a reduction and the rule for combining partial states. A sum's
  carrier can be one accumulated number; stable softmax needs several related values.
- **Tensor core** — Specialized GPU hardware for performing small matrix operations efficiently.
- **nvcc / NVRTC** — Two NVIDIA CUDA C++ compilers. Emmy uses neither: it writes PTX itself.
- **PTX** — NVIDIA's assembly language for GPU kernels: typed instructions over virtual registers. The `emmy-ptx`
  crate, the Kernel IR to PTX compiler, writes every kernel's code in it; it is the stage `emmy compile --ir ptx`
  prints.
- **ptxas** — NVIDIA's PTX assembler, part of the CUDA toolkit. It turns PTX text into the machine code a card runs
  (a cubin), and does register allocation, instruction scheduling and loop unrolling on the way. It is the one
  toolkit binary Emmy runs.
- **CUDA graph capture** — Recording a sequence of GPU launches so the sequence can be replayed with less CPU
  overhead.
- **Paged buffer** — A buffer reached through a page table instead of one base address: cut along one axis every
  `page` elements, each page wherever the runtime put it. A host program declares which buffers are paged, along which
  axis, at what page and with how many device slots; a kernel resolves each access's page from its index along that
  axis, and the compiler reads off the same index which pages a launch touches.
- **Pager** — The runtime owner of every paged buffer's pages and page tables, one per device: the device slots, the
  pinned host memory and the disk a page can live in, and the moves between them. A buffer's first pages may be
  **resident**: they stay in device memory for good, in no slot, with no host copy, and only the rest move. Nothing the
  compiler knows changes when a page moves, so where a page lives never enters a kernel's identity, schedule or
  evidence.
- **Paging program** — The Emmy programs that run ahead of the launches reading a paged buffer — the decisions, the
  table update and the copy, compiled once with every size symbolic so one set serves every paged buffer: given the
  list of pages those launches touch, they copy each miss into the least recently used slot not on the list, swap the
  page table entries, and leave in host memory what no slot can hold.
- **DLPack** — A standard for sharing tensor memory between libraries without copying the values through CPU memory.

## Deployment and benchmarking

- **CLI (command-line interface)** — The commands and options used from a terminal, such as `emmy compile`.
- **YAML** — A human-readable configuration format. Emmy recipes are written in YAML.
- **Recipe** — A version-controlled plan describing what model or command to run, how to deploy it, which hardware
  and benchmark settings to use, and which variants to compare. Commands such as `emmy deploy` and `emmy bench`
  consume recipes; a recipe does not execute by itself.
- **Heat score** — A 0-100 model-discovery priority based on current community attention, Hugging Face momentum, and
  supporting serving evidence. It orders onboarding work; it is not a measured model-quality or performance score.
- **Variant** — One concrete combination of recipe settings. A matrix can expand one recipe into many variants.
- **Matrix** — A recipe section that describes several values to test. `cross` creates every combination; `zip`
  pairs values by position.
- **Experiment row** — One executed variant of an experiment recipe.
- **Experiment record** — The typed, versioned YAML record for one experiment row. It contains timestamps, status,
  row identity and matrix parameters, Git revision and dirty flag, execution lifecycle, and generic system
  information. It never contains interpreted or parsed experiment measurements.
- **Raw experiment results** — Logs and declared measurement files preserved in an ignored timestamped local run
  directory. Each exact GPU platform's last run is committed as an LFS-backed
  `results_<gpu-short>x<gpu-count>.tar.gz`, including its system-only experiment records, not as a second structured
  result format or top-level record copy.
- **Benchmark** — A controlled measurement of speed, latency, throughput, or resource use.
- **Latency** — The time needed to complete one operation or request. Lower latency is faster.
- **Full-context latency** — The time one non-streaming request takes when its prompt and output together fill a
  deployment's context length: a prompt of `context_length - 512` tokens and 512 generated tokens, sent one at a
  time. A recipe stores the slowest of three in whole seconds (`engine.llm.full_context_latency_s`), at most the 290
  seconds a deployed request has before Relay abandons it; onboarding halves a context until its request fits. The
  catalog exports it per deployment, and Relay reads it as the reference for its non-streaming request timeout.
- **Throughput** — The amount of work completed per unit of time, such as requests per second. Higher throughput is
  better.
- **VM (virtual machine)** — A computer created by software, often rented from a cloud provider. A GPU VM includes
  one or more GPUs.
- **Provisioning** — Obtaining and preparing a machine. This may include creating a cloud VM, installing software,
  and returning connection details.
- **Deployment** — Placing and starting the application on a machine that is already available.
- **Docker container** — An isolated package containing an application and its dependencies.
- **Docker Compose** — A configuration format and tool for defining and starting several related containers.
- **Smoke test** — A quick check that the deployed service starts and can answer a basic request before expensive
  benchmarks begin.
- **Control plane** — The code that coordinates work — choosing machines, starting services, and collecting
  results — rather than performing the model computation itself.

## Search and tuning

- **Autotuning** — Trying several valid GPU schedules, measuring them, and keeping evidence about which ones are
  fast.
- **Fork** — The point where a rewrite rule returns several correct alternatives instead of one result, because which
  is fastest depends on the hardware and shapes. Each alternative is identified by the knob values it pins. An
  ordinary fork chooses settings within one kernel (tile size, staging, …); these are the forks the prior decides —
  it ranks the options directly whenever no measurement already answers the choice.
- **Structural fork** — A fork whose alternatives change which kernels exist — for example, keeping operations fused
  in one kernel versus splitting them apart. Ranking these by the prior's per-candidate score would be meaningless,
  because an alternative that becomes several kernels has no single schedule to score. A structural fork's arms —
  a cut, a split, a weight layout — are ranked by the placement prior, from the kernels each arm leaves, and no arm
  is scheduled to decide it; with no placement prior the first arm keeps the kernel as it is. Recorded measurements
  take precedence wherever they exist. None of the alternatives is withheld to keep the set of kernels unchanged. Every kernel such an alternative produces is a **brand-new kernel**: it inherits nothing from
  the kernel it replaced — not the tile, not the staging, not the identity that measurements are filed under — and
  chooses its own settings from scratch, exactly like any newly lifted kernel. Nothing
  downstream can tell the two apart.
- **Knob** — A named tuning choice, such as a tile size or memory-staging strategy.
- **Pin** — A forced tuning choice. A hand pin comes from the environment (`EMMY_STAGE=d2/smem-async`, `EMMY_KNOBS`,
  `emmy run --ab`) and is how a row is measured rather than chosen: a pinned benchmark measures the forced configuration
  rather than the one the compiler would have picked. A pin is bare (`TILE`, every kernel), scoped to a site
  (`TILE@map.1/inner`) or a seam (`PLACE@v_5f848d94b6da`), or scoped to a kernel by its name (`TILE@k_3f2a1b9c04de`,
  every kernel of that name; a `PLACE` kernel pin may add a seam after a slash). A kernel never carries pins of its own:
  a measured row reaches it only as evidence at its forks.
- **Schedule key** — The name a schedule choice is stored under when one kernel contains more than one step that takes
  the same kind of choice. Written plain, `TILE` refers to the kernel's main step. Where a kernel has several — the
  fused norm→linear kernel folds both its statistic and its contraction — the name carries a suffix identifying the
  step, as in the statistic's `REDUCE@<axis>` beside the contraction's bare `REDUCE`. The shortest name that is
  unambiguous is the one golden files, the tuning database and hand-set pins all
  use. A plain name PINNED on a kernel that has several such steps asks for one of them: one step carries the value
  and every other declines the choice. That is what a row measured under a plain pin recorded, so it is what the
  enumeration, the restamp and the evidence pick all read it as. (In the code, these names are produced by
  walking the kernel's stored Fold tree.)
- **Realize** — A recorded configuration *realizes* when the compiler, at the point where it makes that choice, offers
  a candidate matching the recording. A configuration that realizes nowhere cannot be deployed, however good the
  measurement stored with it.
- **Regime** — The settings a measurement was taken under, or that a compile is running under: the precision
  decisions (whether fast-math approximations are enabled, and each independent override) and whether the cache was
  evicted before each launch. Measurements taken in different regimes are not interchangeable, which is why tuning
  measures in the regime it deploys into.
- **Candidate** — One complete set of choices that the compiler could use.
- **Greedy selection** — Choosing the candidate that currently appears best without exploring alternatives during
  normal compilation.
- **Prior** — In Emmy, a ranker that estimates which choice will be fast before the current candidate is measured.
  Two are fitted ahead of time (by `emmy fit`, each on the golden dataset of its space) and ship with the repo: the
  schedule prior ranks a kernel's schedule rows, the placement prior ranks a structural fork's arms. Either answers
  only where no measurement decides.
- **Trainer** — The object that turns a dataset into a fitted model. It holds the settings of a fit — which features
  to use, how many trees of what depth, which loss to minimize — and producing a model leaves those settings
  unchanged, so the same trainer can be used many times and answers the same way each time. Emmy's offline-prior
  trainer is `CatBoostTrainer`, which produces a `CatBoostModel` (a ranker built from decision trees).
- **Candidate pool** — Every way one kernel could be scheduled. The members all compute the same result and differ
  only in speed, so they are the alternatives a tuning choice picks between. Ranking is always asked *within* a
  pool — the model puts one pool's candidates in order, and the question is where a good one landed. Candidates
  from two different pools are not comparable, because they are different kernels. A pool may hold more than one
  verified answer: a shape recorded twice, or under two names, contributes several.
- **Golden file** (*golden*) — A card's measurements in the tune DB's shape: the kernels it measured (``kernels``:
  each kernel's Loop IR, plus, for a target, the traced program it was lowered from and the sizes that
  specialized it), the kernel-set decisions taken on them (``routing``) and the measured rows (``rows``), beside the
  traced programs. It holds inputs only — no kernel name, no identity; rows and decisions point at a kernel by its
  position in the file — and a compile imports its rows under each kernel's exact identity, which the import computes
  from the stored Loop IR. `--golden PATH` names the file a command reads instead of the repository's.
- **Row** — One ``perf`` row of a golden: the kernel (by its position in the file's kernel list), the sizes its
  symbolic dims were benched at, the input regime (``pins``), the schedule row (``knobs``) and the measurement. Its
  ``name`` is a label a command selects it by (`--realization NAME`). A row with no measurement is a proposal, not
  evidence; one with no schedule is a target that has only been traced.
- **Wire** — The JSON-safe data an object is stored as, in a golden file or a tune DB row: a program, a kernel, an
  expression, a dim. Every IR class writes and reads its own wire through one mixin and one walker
  (`emmy/compiler/wire.py`), and a golden file is the wire of the classes that declare it.
- **Working golden file** — A mutable local golden used to exchange traced targets, unmeasured rows and proposed
  knob rows, and to hold what `run --bench --record` / `--record-greedy` measured. Its measured rows are evidence
  when a command names the file with `--golden PATH`.
- **Canonical golden file** — A reviewed per-GPU golden file. Model goldens live at
  `recipes/<model>/golden/<gpu-slug>_<compute-cap>.json`; hardware goldens, including programs derived from models,
  live under `emmy/compiler/pipeline/search/golden/records/`. Measured rows supply deploy evidence; a restamp can
  leave unmeasured proposals awaiting a record run. The record writers refuse a canonical path, so a re-record works on
  a copy. An ordinary compile reads the files for its live card. A model golden is a repository golden — compile
  evidence, prior training data, held to the fresh lowering by the default suite — only while its recipe is
  `maintained`; any other recipe's golden is evidence only where a command names it.
- **Restamp** — The rewrite of a golden onto the fresh lowering of its own programs (`emmy golden restamp`): every
  kernel takes the body a fresh lowering gives it, every decision is taken again on the fresh parent (a cut recorded
  under a key the fresh parent does not offer is re-spelled at the seams that mint its stored pieces, or pieces that
  read and write what the stored ones did where a piece was re-keyed too), a row whose kernel was re-keyed — the stored
  body and the fresh one compute different exact identities — keeps its schedule and loses its measurement, a kernel no
  fresh kernel writes is dropped with its rows. A golden the restamp leaves unchanged is current; `emmy golden check`
  and the suite ask exactly that. Given a PTX baseline (`--ptx-baseline`, written by `emmy golden realize --ptx` before
  the change), the restamp decides each time by the code: a row keeps its measurement exactly when its kernel compiles
  to the same bytes. Its schedule keys follow the sites they named in the baseline.
- **Evidence** — A compatible recorded measurement used to select between candidates: a tune database row — a
  `run --bench` writes its rows there, and a golden file's rows are imported there before a compile picks. A row is
  evidence for the kernel whose exact identity it is keyed by, and for the same kernel in another spelling, which its
  key finds. All are read by one rule.
- **Routing row** (*route row*, in older text) — The tune database's record of one kernel-set decision: the kernel it
  was offered on, the arm — its `PLACE` or `LAYOUT` keys, or a `REDUCE` value carrying a cross-CTA `g<n>` half — and
  the pieces it minted, one row per piece. A golden stores the same rows, pointing at kernels by their position in the
  file. At that kernel's fork the decision is priced as the sum of its pieces' measured rows, which outranks the
  placement prior's ranking; a decision no piece's row prices is off the measured ballot, and the pieces the arm mints
  are decided from rows of their own (see *Routing table*).
- **Routing table** — The tune database table that links a parent kernel and one decision taken on it to the kernels
  the decision minted, one row per piece. It says which pieces a route leads to, and the decision's price on a card
  is the sum of the pieces' fastest measurements there — every piece measured, or the decision is unpriced. Where a
  golden took a decision — the card, the regime and the sizes — is the `taken` table beside it, written on import and
  read by the placement dataset.
- **Strict evidence** — A compile mode (`--strict-evidence`, `EMMY_STRICT_EVIDENCE`) in which a fork no measured row
  decides is an error naming the kernel, instead of a prediction the prior makes.
- **Dataset DB** — A database with the tuning database's tables in a file of its own — the file
  every `emmy db` command names (`_data/dataset.db` in the examples), never the tuning database a compile reads —
  filled by `emmy db import` from the golden files and tuning databases, and exported by `emmy db export` as the dataset the measurement-data readers (`emmy eval prior`, `emmy fit`) read. No compile reads either,
  so what is imported into it can never change a deploy.
- **Dataset** — The training data as a directory (`_data/schedule` and `_data/placement` in the examples): a
  `manifest.json` carrying each candidate pool's identity, labels, feature names and the export's provenance, beside
  one matrix file per pool. A dataset holds one space — the schedule rows of each golden kernel, or the arms of each
  structural fork — and its manifest names it. `emmy db export` writes it from the dataset DB; `emmy fit` and `emmy
  eval prior` read it and nothing else.
- **Candidate file** — A few measured schedules that are not the best known one, for each group a hardware golden
  holds (one kernel, at one set of sizes, in one input regime): 3 where the kernel's schedule space is small, up to 10
  where it is large, spread across their latency. It is written in the golden file format and carries its hardware
  golden's traced programs, kernels and decisions, so it is checked against a fresh lowering, restamped and pruned as
  a golden is (`emmy candidates {check,restamp,realize}`). It is never a golden: a golden's row is the best known for
  its kernel, a candidate is not, and no compile reads a candidate file as evidence. One file per hardware golden,
  under `search/candidates/records/`; `emmy candidates build` fills it from the tuning database the card's tunes
  wrote.
- **Deploy evidence hierarchy** — The fixed order in which an ordinary compile answers a tuning choice: measured
  evidence first — the tune database's rows, the golden rows in scope imported among them, the fastest compatible
  row winning — then the prior's prediction, and last the rule's own first option. A structural
  fork follows the same order over routing rows priced from their pieces, the placement prior standing in for the
  schedule prior.
- **Regret** — What choosing by prediction costs, as a ratio to the best measured option: 1.00 means the choice was
  the fastest one available, 1.40 that it runs forty percent slower than something that was there. Reported over a
  set of candidates that were all actually measured, since the comparison needs the true best.
- **Rank correlation** — How closely a model's ordering of candidates follows the measured one, on a scale from
  +1 (identical order) through 0 (no relationship). It judges a whole set, where regret judges only the top of it.
- **Golden rank** — Where a recorded golden configuration lands in the model's ordering of the candidates it
  competed against. A screen rather than a measure of speed: it says the model found a good configuration late,
  never how much slower the one it preferred actually runs.
- **CatBoost** — The machine-learning library behind `CatBoostTrainer`, the offline-prior trainer.
- **SQLite** — A small database stored in one local file. Emmy uses it to persist tuning measurements.

## Common mathematical terms

- **Matrix multiplication (matmul)** — An operation that combines rows of one matrix with columns of another. It is
  one of the most important computations in machine learning.
- **RMSNorm (root mean square normalization)** — An operation that rescales each row according to the root mean
  square of its values. It helps keep values at a stable scale inside many language models.
- **Softmax** — An operation that converts a list of scores into positive values that sum to one. Models use it to
  turn scores into relative weights or probabilities.
- **Attention** — A mechanism that lets each token combine information from other tokens. It uses matrix
  multiplication and softmax as major building blocks.
- **Associative operation** — An operation for which grouping does not change the mathematical result, such as
  `(a + b) + c = a + (b + c)`. Associativity lets a reduction be split across parallel workers. Floating-point
  rounding means the bit-level result can still differ slightly.
- **Numerical precision** — How accurately a number format represents real values. Faster or smaller data types can
  introduce more rounding error.
