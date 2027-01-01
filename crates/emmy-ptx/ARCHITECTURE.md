# The Kernel IR to PTX compiler

`emmy-ptx` translates one kernel, a Kernel IR body with its interface, into PTX text that ptxas assembles. It is the
only code generator: a statement, an operation or a target instruction it has no rule for is an error. It reads the
statements of the `emmy-ir` crate as they are, so nothing is serialized on the way.

For an AMD card it writes the same kernel as LLVM IR, which AMD's `llc` assembles ([AMD cards](#amd-cards)). The
rules are the same ones: only the printer differs. No backend runs that code yet.

**It decides nothing.** Every choice is in the Kernel IR before it runs: the schedule, the unrolled copies, the
approximate operations, the staging. Two whole-kernel precision decisions, multiply-add fusion and flush to zero, and
whether the launch is one wave reach it as input. ptxas keeps register allocation, instruction scheduling and the
unrolling of small loops.

The crate covers scalar, cooperative and tensor-core kernels: the grid, loops, conditions, loads, stores, casts, the
elementwise operations and the math functions kernels hold; shared memory, barriers, shuffles, the tree reduction,
vector access, atomic adds, async copies and slab layouts; fragments, `ldmatrix`, `mma.sync`, the fragment statements,
block scales, and Hopper's `wgmma`, tensor copy, `mbarrier` and register limit; paged buffers.

## Layering

```
lowering/cuda/010_lower_kernelop ─▶ emmy/compiler/ir/kernel/ptx.py ─▶ emmy.emmy_ir.compile_ptx ─▶ emmy-ptx
                                                                                                   │
            emmy-ir: statements, range analysis, lane-to-element tables ◀──────────────────────────┘
backend/cuda/ptxas.py: assembles the text, keys the cubin on it
```

The crate depends on `emmy-ir` alone: its statements, the range analysis body optimization uses, and the
lane-to-element table of the fragments (`fragment::fragment_table`). Python reaches it through the extension; nothing in
it knows the pipeline, the search or the backend.

## Entry points

- `compile(kernel, target, precision)` returns the kernel's code and whether the kernel waits on the grid ahead. It
  is the crate's one function: the instruction list, its builder, printers and verifier are the crate's own, and the
  rule tests (`src/tests/`) read the list through the crate-private `lower`. The `Target` is an NVIDIA card by
  compute capability, whose code is PTX, or an AMD card by processor, whose code is LLVM IR.
- An error is one of two kinds. `Error::NotImplemented` says the compiler has no rule yet for a statement, an
  operation or a target's instruction: the kernel is well formed, and the compiler is what is missing. Any other error
  refuses the kernel, with the statement's text: an input the compiler does not take, or the verifier's finding,
  which is a bug of the compiler or of the pass that wrote the kernel.
- `Kernel` is the entry name, the body and the `Interface`: the parameters in the launch's argument order, each
  buffer with the alignment the launch gives it, the shared-memory pool, and whether the launch is one wave.
  `Interface` and `Param` mirror the Python `ir/kernel/interface.py`, which computes them; the lowering says a launch
  is one wave where its grid is static and has no more blocks than the card has multiprocessors, and passes that to
  `compile_ptx` beside the precision decisions. The thread bound is the body's grid's (its block's threads and its
  producer band), and the module's target is arch-specific where one of its instructions is of that set alone.
- The `emmy.emmy_ir` extension exports `compile_ptx`, which returns the PTX text and whether the kernel waits on the
  grid launched ahead of it (the launch may then be a programmatic dependent launch), so a body crosses from Python as
  the crate's own value. It names the card by `sm=` or by `gfx=`; the pipeline passes `sm=` alone. An error of the first kind is a `NotImplementedError`, every other one a `ValueError`.
  `emmy/compiler/ir/kernel/ptx.py` is the Python entry the lowering calls.

## What the compiler expects of a body

The body is typed and flat. Every value-defining statement carries its dtype, every conversion is a cast in the body,
and a `Load` or a `Write` holds one element index into its buffer. No statement carries a request: a loop flagged
`unroll` is refused, since unrolling is a kernel pass. A loop that says `unrolled` holds copies that pass already
wrote, and stays a loop in the code. The compiler checks what it reads and refuses with the statement's text: a value
with no dtype, an operand of another type than its reader, an index of several coordinates, a store into an input.
Integers are the one exception to "every conversion is a cast": their width and signedness are the compiler's. Two
statements still reach it with no dtype, the cooperative combine's `maximum` and an index `let` the chunk bounds
write; each computes at its operands' type. A literal takes its reader's type.

A comparison defines a `bool`. An 8-bit float and a byte of two e2m1 codes stand in the low byte of a 32-bit register,
and no arithmetic reads them. A fragment is a local buffer of registers: `RegFragment` declares it, the tensor-core statements read and define its
registers in place, and a `Load` or a `Write` that names it reaches one register by a constant index. A name some
statement updates in place (a shuffle's state, a staged copy's registers) is found before lowering starts and is a state
from where it is defined.

## The instruction list

A kernel between the rules and the printer is a `Module`: the directives, the parameter and shared declarations, the
register count of each bank, and one flat list of instructions, labels and comments. An instruction is an opcode, the
type it computes at, a rounding mode, the flush-to-zero flag, the registers it defines, its operands and an optional
predicate guard. Opcodes, types, rounding modes, state spaces and modifiers are enums; no instruction is a string
before `print`. Register banks follow PTX: predicate, 16-bit, 32-bit, 64-bit and f32. The printer names the module's
symbols by position (`<entry>_param_<n>`, `<entry>_shared_<n>`), so no Kernel IR name has to be a PTX identifier, and
writes each statement's first line as a comment above its instructions.

## The builder

Every instruction reaches the list through the `Builder`.

- **Registers.** One per Kernel IR name; ptxas allocates the real ones. A state is a register defined again where it
  steps, so there are no phi nodes.
- **Structure.** The builder is the only writer of labels and branches. A loop's test stands at the bottom; a loop
  whose first trip is not known to run has a second test ahead of it.
- **The value table.** Each open scope keeps the pure instructions it wrote, so a value the compiler makes twice is
  made once. A scope's table is dropped when the scope closes. The table matters even where ptxas would merge the
  copies, because ptxas decides its unrolling from the size of the PTX it is given. It shares only what the compiler
  itself makes (address parts, widenings, constants, a lane's offset in a tile); it never moves a Kernel IR value or a
  load.
- **Values a loop does not change.** A pure integer value the compiler makes whose operands are all defined outside
  the loops around it is computed ahead of the outermost of them. A condition is never left and a float value never
  moves: the body's optimization placed every value the kernel names.
- **Facts.** The builder keeps, per register, a number its value is a multiple of and, for an address, the bytes it is
  aligned to, starting at what a `Param` or a `Smem` states. Ranges are not kept per register: they come from the
  `emmy-ir` range analysis on the expression being lowered, under the same context body optimization uses.

## The verifier

`verify` runs at the end of every `lower`, for what ptxas does not check. It requires every register an instruction
reads to be defined on every path from the entry (a definition under a guard counts for no path), every label a branch
names to be bound once, and an alignment fact behind every access of several elements: a vector load or store, both
addresses of an async copy, each row `ldmatrix` reads and the destination of a tensor copy. A register read undefined
assembles without complaint and can give a right answer at one optimization level and a wrong one at another.

## Rules

- **Loops.** A loop whose trip count is the same for every thread is a counter from zero to that count, the shape ptxas
  unrolls. A loop walks its range by its step; one that starts at a thread's own value steps its axis itself, and one that runs at most one trip is
  the condition that its start is below its end. The accumulators a loop folds are seeded ahead of it. A loop that
  says `unrolled` carries `.pragma "nounroll"`, so ptxas keeps it as it is. A short stepping loop is written out by
  the kernel lowering (`118_unroll_by_size`); a loop no unroll pass took stays unmarked, and ptxas decides its copies.
- **Integers.** An expression is computed at the narrowest of `i32`, `u32` and `i64` that holds its range. A sum, a
  product or a bitwise operation runs at the type its own range needs; a division, a shift right, a minimum or a
  comparison at the first type that holds both operands unchanged. A byte and a 16-bit integer are held extended in a
  32-bit register and computed there, and a value of one keeps its low bits where it is defined, so it wraps as torch
  has it. A loaded byte, an 8-bit float's or a pair of codes' included, is known to be 0 to 255. A value has the range
  of its expression only where its declared type holds every value of it, and otherwise the range of the type: the
  negation of a coordinate, held in a `u32`, is any `u32`. A value that may wrap keeps the factors of its expression
  that are powers of two alone. An index wrapped from below zero (`i < 0 ? i + n : i`) whose value is never below zero
  is that value.
- **Truth values.** A truth value is a predicate. Its not, and its and, or and xor with another, are predicate
  instructions; so are a product or a minimum of two (their and) and a sum or a maximum of two (their or), as torch
  computes them.
- **Division.** Integer `/` and `%` floor; `trunc_divide` and `fmod` round toward zero, as the divide and the remainder
  instructions do, and are the floor ones where neither side can be negative. By a power of two they are a shift and a
  mask; by another constant under a 32-bit dividend, a multiply-high and a shift; else the divide instruction, unsigned
  where neither side can be negative (a grid value, a size, and their sums and products are not), and a 64-bit one
  branches to the 32-bit instruction when both operands fit, as cicc does.
- **Addresses.** A flat index is split into its terms and its constant. Each term is scaled to bytes, widened and added
  to the base in 64 bits; the constant is the address's offset. The terms are added in the order the kernel binds the
  names they read, so what a loop does not move comes ahead of it. The name of a loop decides nothing: ptxas schedules
  the loads of a kernel by this order, and one matrix product ran 20% slower under another. A term of a loop's axis
  reads a 64-bit copy of the counter stepped beside it; in a loop marked for ptxas to keep, a multiple of the counter
  stepped by the term's bytes. Addresses into shared memory are 32-bit.
- **Floats.** Every instruction that rounds carries `.rn`, so ptxas fuses nothing on its own, and every f32 instruction
  that takes it carries `.ftz` when the flush-to-zero decision is on. `fma` is written where the body says `fma`, and,
  with the fusion decision on, for an f32 product read once by an add, a subtract or an accumulate in its own body. A
  half product is never fused: each half operation rounds, as eager's do.
- **Half precision.** `f16` add, subtract, multiply, fused multiply-add, negation, absolute value, minimum and maximum
  run natively; any other `f16` operation computes in f32 and rounds once. `bf16` is converted, never computed in.
- **The module.** A kernel waits for the grid launched ahead of it (`griddepcontrol.wait`) before anything else, on the
  targets that have the instruction. A load of a buffer the kernel never writes goes past the coherent cache
  (`ld.global.nc`).
- **Shared memory.** A `Smem` is an array of bytes aligned to its elements or to what the statement asks for; where the
  interface gives a pool, one external array and a buffer is its offset in it. A buffer's address is read from its
  symbol and never taken as zero.
- **Memory access.** A `Load` of several names or a `Write` of several values is one access of 4, 8 or 16 bytes. An
  atomic `Write` is one `atom.add`. A `CpAsyncCopy` is one `cp.async`, writing zeros where `valid` fails. A shared slab
  can be stored under a swizzle (`B128`, `B64`, `B32`: 16-byte chunks exchanged over the flat index) or one of Volta's
  two layouts (`fragment::volta_slab_index` in `emmy-ir`). The crosswise layout repeats every 32 rows, so a term of
  the row that is a multiple of 32, the half of the slab a trip of the loop fills, is added after the layout, and the
  layout of the rest is computed once ahead of the loop.

## Math

A math function is a sequence of f32 instructions written through the builder. Every instruction that rounds carries
`.rn`, a fused multiply-add stands only where the sequence writes one, and no sequence reads the fusion decision; the
flush-to-zero decision reaches every instruction that takes the modifier. A half computes its function in f32 and
converts once. Only the functions kernels hold are written: `exp`, `log`, `tanh`, `erf`, `rsqrt` (the hardware
instruction), `sin`, `cos` and `pow`; `sqrt` and `divide` are one correctly rounded instruction each, and a division of
one is the reciprocal instruction. A math function outside this list is an error that names it.

Each sequence is held to the bound NVIDIA's CUDA math documentation states for the same single-precision function,
with the special values the CUDA function gives; `test_math.py` measures that on a card. The polynomial coefficients
are minimax fits made for these sequences; the crate's tests check each table against the function on the host.

An approximate operation is one hardware instruction, on its operand as it stands or scaled. One table in the math
module holds them, a row for each `_fast` operation the operations table of `emmy-ir` declares:

| Operation | Instructions |
| --- | --- |
| `exp_fast` | `ex2.approx(x * log2(e))` |
| `log_fast` | `lg2.approx(x) * ln(2)` |
| `pow_fast` | `ex2.approx(y * lg2.approx(x))` |
| `sin_fast`, `cos_fast` | `sin.approx`, `cos.approx` |
| `tanh_fast` | `tanh.approx`, from `sm_75` |
| `divide_fast`, `reciprocal_fast` | `div.approx`, `rcp.approx` |
| `sqrt_fast` | `sqrt.approx` |

Each flushes to zero when the kernel's decision says (`tanh.approx` has no such form).

## Cooperation between threads

- **The combine program.** `WarpShuffle` and `TreeHalve` carry a program of statements over their state names; it goes
  through the same statement rules.
- **Shuffles.** A shuffle moves 32 bits, so a 64-bit integer state crosses as its two halves, and a narrower integer
  as the register that holds it. A butterfly halves its stride; a prefix doubles it and steps the state under a
  predicate guard, so the warp does not split.
- **The tree reduction.** Where each thread has a slot of its own, a halving step is a condition over the low half and
  a barrier. Where the lanes of a warp share a slot, the block's first lanes take one slot each and fold them by a
  butterfly under the mask of exactly those lanes, so no slot is read by one lane and written by another. A state
  held at another type than its slab is converted at the read: an integer state takes a float slab's value truncated
  toward zero, as a C assignment does.
- **What is decided of a block's threads.** An integer or bool register whose value is an expression over the thread
  index alone is evaluated for every thread of a block. From that the lowering knows which threads may reach a
  statement, which have left the kernel, and whether a loop runs a trip count that differs between threads.
- **Barriers.** `Sync` is `bar.sync`, or `bar.warp.sync`. A barrier of the whole block is refused where a thread still
  in the kernel is decided not to reach it, or in a loop of differing trips. A named barrier is refused when its count
  is not the threads decided to reach it, or not whole warps.

## Tensor cores

- **Fragments.** A fragment of n registers is n registers of the instruction list, each a state. An accumulator starts
  at zero; an operand holds nothing until a statement loads it, so the verifier refuses a product that reads one no
  path loaded.
- **`ldmatrix`.** Each lane gives the address of one row of eight halves in a shared slab; the lane's offset is an
  integer expression over the thread index, computed once a kernel.
- **`mma.sync`.** One instruction a statement:

  | Tile | Operands | Accumulator | Registers A, B, C | Target, PTX |
  | --- | --- | --- | --- | --- |
  | m8n8k4, B by columns or by rows | `f16` | `f32` or `f16` | 2, 2, 8 or 4 | `sm_70`, 6.4 |
  | m16n8k16 | `f16` | `f32` or `f16` | 4, 2, 4 or 2 | `sm_80`, 7.0 |
  | m16n8k16 | `bf16` | `f32` | 4, 2, 4 | `sm_80`, 7.0 |
  | m16n8k32 | `e4m3` or `e5m2` | `f32` | 4, 2, 4 | `sm_89`, 8.4 |
  | m16n8k64, block-scaled | `e2m1` | `f32` | 4, 2, 4, a scale register a side | `sm_120a`, 8.7 |

  On a card with the block-scaled form (`sm_120a`), the m16n8k32 product is written through it with a scale of one
  on each side. The sum is the same bit for bit, and the plain form accumulates at half the rate there: 52 against
  103 billion instructions a second on an RTX 5090.

- **The fragment statements.** `FragmentLoad`, `RegStore`, `FragmentApply` and `FragmentRowReduce` are each one
  expansion over their row of the lane-to-element table: per register and element the table gives the element's row
  and column in the tile, and the rule adds them to the statement's own index. No rule holds a lane map of its own.
  Elements a register holds as they stand in memory, proven aligned, are one access; a clamp or a guard is a predicate
  on each load, never a branch. A slab of codes beside a slab of block scales decodes each byte, multiplies it by its
  block's scale in f32 and rounds once. A `RegStore` with a run of four cells is one 16-byte store a row and lane: the
  lanes of a row trade their column pairs by shuffles first. `BlockScaleLoad` gives a lane the four scales of its row or column as one
  register.
- **The promote and the repacks.** An accumulator of halves is folded into its accumulator of floats and zeroed. An
  accumulator of floats becomes an operand of the next product without leaving registers.

## Hopper

`WgmmaDescriptor` is the 64-bit shared-memory matrix descriptor; the rule refuses a slab with no 16-byte alignment
proven. `WgmmaMma` is one `wgmma.mma_async`; the fence, the commit and the wait are one instruction each. A tensor
descriptor is built by the host and passed as a pointer parameter; `TmaDescriptor` declares it and writes nothing, and
`TmaLoad` is one `cp.async.bulk.tensor` against a barrier. An `mbarrier` is 64 bits of a shared array; an arrival
stands behind `fence.proxy.async`, which `ProxyFence` writes alone. `SetMaxNReg` is one `setmaxnreg`.

## Targets

The module's `.maxntid` is the grid's thread bound: without it ptxas keeps registers for 1,024 threads. A launch
of one wave adds `.minnctapersm 1`, so ptxas does not size the kernel's registers for more blocks on a multiprocessor
than the launch places there. Where ptxas then spills, the backend assembles the module again without it.

The module's `.target` is the card's compute capability, with the `a` suffix when one of its instructions is of the
arch-specific instruction set alone (the `arch-specific only` rows below); ptxas assembles the text for the target it
names. Its `.version` is the target's own (7.8 below `sm_100`, 8.7 from there), raised by
each instruction that needs a later one. Every rule that writes an instruction not every card has states what it
needs, and refuses a target that lacks it with a message naming both. The cards are what ptxas of CUDA 13.0 takes:

| Instruction | Cards | PTX |
| --- | --- | --- |
| `ldmatrix` | `sm_75` and later | 6.5 |
| `cvt` to `f16x2` or `bf16x2` | `sm_80` and later | 7.0 |
| `mma.sync`, by form | the table above | |
| `mbarrier.init` | `sm_80` and later | 7.0 |
| `mbarrier.try_wait` | `sm_90` and later | 7.8 |
| `fence.proxy.async`, `mbarrier.arrive.expect_tx` | `sm_90` and later | 8.0 |
| `cp.async.bulk.tensor` into `.shared::cta` | `sm_90` and later | 8.6 |
| `setmaxnreg` | `sm_90a` and later, arch-specific only | 8.0 |
| `wgmma` | `sm_90a` alone: refused on `sm_100a` and `sm_120a` | 8.0 |

## AMD cards

AMD publishes no counterpart of PTX. The lowest form its toolkit (ROCm) takes that still has unlimited registers is
LLVM IR for the `amdgcn` target: ROCm's `llc` allocates the registers and writes the machine code, as ptxas does. So
`Target::Gfx` (`gfx942` is the MI300X, `gfx950` the MI350X) runs the same lowering and prints the instruction list
with a second printer. The text is all the crate makes: no LLVM library is linked.

- **What the rules see.** An AMD card has no compute capability, so it reads as one below every NVIDIA card's. A rule
  that asks the target for an instruction (`ldmatrix`, `mma.sync`, an async copy, the Hopper instructions) refuses
  it by name, the wait on the grid ahead is not written, and `bf16` is converted with integer instructions, as on a
  card older than `sm_80`.
- **Registers.** The list is not in SSA form: a state is a register defined again. Every register is a stack slot
  (`alloca`), read with `load` and defined with `store`, so the printer stays one instruction at a time. `opt
  -passes=mem2reg` turns the slots into values before `llc` runs. That pass is the only one of LLVM's optimizer the
  code goes through; it decides nothing about a loop or a float.
- **Structure.** A label opens a block the one before falls into. A guarded branch forks to the block after it, and
  any other guarded instruction is a branch around it.
- **Types.** A register holds bits of its bank's width, as in PTX: a half is 16 bits and a double 64, converted at the
  instruction that computes with them. An address is an integer, 64 bits in global memory and 32 in a block's shared
  memory (AMD's local memory), made a pointer at the access.
- **Floats.** No float instruction carries a flag, so `llc` neither fuses nor reorders, which is what `.rn` on every
  PTX instruction says. Flush to zero is the kernel's attribute. The one multiply-add rounded down that the
  exponential writes is computed in doubles with the sum's rounding error beside it, since LLVM IR has no mode for it.
- **The module.** One `amdgpu_kernel` entry; a buffer is a pointer of global memory with the launch's alignment, a
  shared buffer an array of local memory, the launch-sized pool an external one. A thread's and a block's index are
  intrinsics; a block's extent and the grid's are read from the dispatch packet.

Each instruction of the generic half maps to one LLVM instruction or intrinsic. Where PTX defines what LLVM IR leaves
undefined, the printer writes PTX's answer:

| Instruction list | LLVM IR |
| --- | --- |
| a conversion from a float to an integer | the rounding of its mode, then `llvm.fptosi.sat` or `llvm.fptoui.sat` |
| a shift by a register | the shift under the width, zero (or the sign) past it |
| a float minimum or maximum | `llvm.minnum`, `llvm.maxnum`: the operand that is a number where the other is a NaN |
| `rsqrt` | `llvm.amdgcn.rsq`, AMD's instruction |
| a barrier of the whole block | `llvm.amdgcn.s.barrier` |

An integer division by zero is not among them: PTX defines its result and LLVM IR does not.

The printer refuses, as `Error::NotImplemented` with the instruction's PTX text and the target, what only an NVIDIA
card has and no rule asked for: a shuffle and the lane mask, a barrier of a warp, a named barrier, and the `.approx`
instructions behind the `_fast` operations. So an AMD kernel today is a scalar one, or one that cooperates through
shared memory and barriers.

## In the pipeline

`lowering/cuda/010_lower_kernelop` generates each kernel's code here, and any refusal is an error. The CUDA backend
`ARCHITECTURE.md` says how the PTX is assembled and what is keyed on it.

A paged buffer is bound as a table of its pages (`Param.page`). One page that holds the whole buffer is read from the
table once and is the buffer's base; otherwise every access reads its page's address from the table and addresses the
remainder inside that page, one element at a time. The e2m1 pair table an NVFP4 weight decodes through is named by the
interface (`Param.pair_table`), and a load of it computes its value from the index and reads nothing: the row is the
weight's byte, a code is that byte as it stands or shifted by four, and a half is the code's bits times one exact half
multiply, which the card runs two at a time. An f32 is the same in f32.

## Tests

`cargo test -p emmy-ptx` runs without a GPU. The rule tests build bodies from the text form, compare the instruction
list, and assemble the printed kernel with ptxas at `-O0` and `-O3` wherever ptxas is on the path. Each of those
kernels is also lowered for `gfx942`: its LLVM IR is assembled by `opt` and `llc` at both levels wherever they are on
the path, and a refusal must be of the first kind. No test runs AMD code: none of it has been on a card. `tests/compiler/ptx/`
launches compiled kernels on a card, each assembled at ptxas's default level and at `-O0`, and compares them with
NumPy bit for bit, except an atomic sum of arbitrary floats. The tensor-core tests write each fragment layout by hand,
as the PTX reference documents it, with small integers as operands so a product is exact. `test_corpus.py` compiles
every realization corpus case without a card and assembles it for the case's declared capability. The math functions
are held to their documented bounds over a sample by default, and over every f32 bit pattern under `pytest -m sweep`.
