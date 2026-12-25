# Native cached generation

Python prepares a standalone generation artifact for a dense Qwen3 or Qwen3.5 text model with 16-bit or FP8 weights,
or a Qwen3.5-MoE one with 16-bit or FP8 weights, its routed experts on the device or paged from host memory; a Qwen3.5
vision-language checkpoint's artifact can also answer images (below). The
artifact holds the weights, projection inputs, a KV cache for its full-attention layers and carried state for its Gated
DeltaNet layers. It runs in one model dtype, FP16 or BF16: the checkpoint's, as the vLLM plugin serves it (below).
The output head retains FP32 logits through sampling so 16-bit rounding cannot create a false maximum tie.
The Rust runtime submits the exported launches and retains the KV cache. Compiled GPU reductions select greedy
tokens; positive-temperature sampling runs on the CPU. No Python model operation runs after preparation. The
experimental native HTTP adapter serves up to `--max-num-seqs` requests at once (one by default); this is not a
performance replacement for vLLM. The existing serving integration remains the default.

## Preparation

`prepare.export_model` traces the vLLM plugin's own programs for the trunk (below) and native's glue around them. It
uses the compiler's plan-template cache to reuse identical layer structure. The compiled plans are joined into one
ordinary static plan for each width: seams refer to the same named allocation, and internal names are scoped by layer.
Kernels join by name; one whose name a different source already holds takes a suffix from its own source, as the
paging splice does. There is no new compiler or runtime alias format. Unsupported symbolic and descriptor arguments
are rejected. Cache buffers use the persistent output role, without joining the public logits/token output list.
Custom launches identify their writes so Python scratch allocation preserves the same dependencies as native
execution.

The trunk is the plugin's: each decoder layer's programs are its serving twins (`emmy/serving/ARCHITECTURE.md`), traced
from the same wrappers at the widths the plugin runs them at, with the residual stream in the model dtype, so the recipe
golden's rows for them are native's rows too. A decode step runs the attention halves at the width the plugin runs one
token at (its decode bucket, `EMMY_GEN_DECODE_BUCKET`, when `EMMY_GEN_M1_TIER` is off, else one row), a Gated DeltaNet
layer at one row, as the plugin splits a step into its GDN widths, and a routed layer's experts through the plugin's
one-row fixed-slot program; a prefill chunk runs all of them at the plugin's chunk, `EMMY_GEN_PREFILL_BUCKET`. Native's
own programs run at the step's rows and read and write the leading rows of a wider seam: a decode step's embedding
writes the first row of a decode-bucket-wide hidden buffer, and the rows past it are padding, which the plugin's
programs compute row by row and nothing reads, as the plugin pads one token into its decode bucket. Each of the plugin's
wrappers compiles its programs in one layout scope (`twins.LayoutScope`), decode first, so a weight takes one layout and
one device copy for both programs, as the plugin builds a wrapper's twins narrowest first.

The glue between the projections is compiled too, from small traced modules in `prepare.py`. The host uploads the
tokens a step embeds with its position: the prompt's while it lasts, then the previous step's selection, which the
plugin's gather (`gen_runner.embed_gather_graph`) embeds. The rotary module rotates q and k at this position and
scatters k and v into the cache at that position, and attention runs causal grouped-query attention over the cache's
leading window with every position past this one masked. Both read the position from device memory, including the
cache write, whose rows land at an index computed from the `position` input rather than a host symbol, so a token step
is one launch sequence at every position of a window and replays as one graph. Nothing the device runs is
hand-written: the step ends at the FP32 logits and the greedy token, a compiled reduction over them, and the runtime
samples on the host only at positive temperature (below), so the same export serves any device the compiler targets.
Attention keeps its dot products, scores and softmax in FP32, which avoids losing near-tied scores at large
magnitudes. A decode or verify step attends per key-value head: a decode step's scores are `[1, kv_heads, group,
window]` and its output `[1, kv_heads, group, head_dim]`, the bytes of `[1, heads * head_dim]`. A kernel's axes follow
its output's storage order, so the group is the axis the chunk tier folds as its rows, the group's query heads share
one read of their key-value head's cache, and a split across the window combines the slices' partial states. A verify
step folds its rows beside the group: the rotary program hands its query out per key-value head, `[kv_heads, rows,
group, head_dim]`, the scores are `[kv_heads, rows * group, window]`, and an unfold program puts the output back in
the rows' order for the layer's `post`. The mask compares the key with the folded row's own row, the folded index
over the group's size, a quotient with a literal divisor. Every row then shares the one read of the cache; with an
axis of their own the rows went to the grid and each read the cache again, 487 against 205 µs for three rows and one at
131,072 cached tokens on the RTX 5090. A prefill chunk attends per query head, the chunk's rows the fold's
rows, and each query head reads its key-value head's cache. The value expectation reads the FP32 probabilities as the
softmax computes them and accumulates in FP32; only the output is rounded to the model dtype. Rounding the probabilities
to the model dtype first, as attention in the model dtype does, put a divide and a cast between the exponent and the
value product, which is not the expectation the softmax twist recognizes, so the text attention could never fold chunk
by chunk on tensor cores the way the tower's does; a tensor-core schedule rounds the unnormalized weights to its
multiplicand dtype itself, as FlashAttention does. The causal mask compares the key against the row and the position,
both indices coordinates in the kernel, so the compiler reads it as the range of the keys a row folds, a bound
over the score's coordinates and one loaded value, which every kernel tier walks; an FP8 cache's values convert in
the fold's fragment loads. Rotary constants come from the checkpoint's own module in FP32. Rotation also uses FP32
intermediates and rounds only the query/key outputs to the model dtype. The final norm is a program of its own, ahead of the head. The existing standalone exporter
bundles all binaries and weight bytes, each constant read from its source as the pack writes it, so the exporting
process never holds the trunk; a constant decode and prefill share is one file, which the runtime reads once and lends
to prefill, and it reads a pack's files one at a time as it uploads them. Generation metadata lives
in the pack key and has its own version. The manifest also records, per program, the kernels whose evidence its
compiles read and the digest of the golden rows they reach, as the plugin's pack does (`emmy/serving/ARCHITECTURE.md`);
nothing checks them, since an existing native pack is served as named.

The model dtype is what `load_model` builds the model in: `--dtype` (`auto` by default), where `auto` takes BF16 for a
checkpoint whose config declares it and FP16 otherwise, the rule vLLM's own `auto` follows, so a BF16 checkpoint runs
the dtype the plugin serves it in and its kernels can be the plugin's. Every 16-bit activation, cache, history and
unquantized weight of the step takes it, a BF16 one stored as its 16-bit pattern; the FP32 logits and the greedy
token do not change with it.

The token-embedding table pages under the plugin's budget, `EMMY_GEN_EMBED_GPU`: below its page count (256 rows a page)
it is a buffer the pager holds in that many device slots, its pages in pinned host memory, and at zero slots every row
is read in place over the link; otherwise it is a constant of the step. A paged table's gather is then the plugin's
`embed-sym` twin, given the step's rows. A checkpoint that keeps its output head coded
(NVFP4, untied) runs it as the plugin does, through the head program over its codes (`coded_head.head_graph`, the
`head-sym` twin) at one row, with its FP32 logits, its constants bound from the checkpoint's stored tensors. The head
is spelled as the trunk's linears are: W4A4 where the checkpoint stores `lm_head.input_scale`, as NVIDIA's Qwen3.8-27B
does, which offers it the e2m1 tensor-core tile at sm_120. The weight-only head it replaced read its codes once per row
(1.86 ms for a verify step's three rows against 0.62 ms for one on the RTX 5090), and a static three-row program of it
was offered only bf16 tiles that decode the codes per tile (1.68 ms at best).

A Qwen3.5 text decoder is found with `find_text_decoder`, since those checkpoints wrap it beside a vision tower, which
only a pack with images holds ("Images", below). Its full-attention layers add two things to the Qwen3 path: the rotary
module rotates only the leading part of each head (the family's partial rotary embedding), and the attention split
carries the fused output gate as a fourth `pre` output and third `post` input. Its Gated DeltaNet layers run whole,
through the plugin's program, which reads the FP32 recurrent state and the convolution history in the model dtype and
writes the next ones apart from them, since some of its kernels read the old state after another wrote the new one. It
reads them from the request's current state block and writes the next ones into the block after it ("Execution and
state"), as the plugin reads and writes a request's state block. The pack key maps each of these buffers to the one its
next value goes to, under `state` (below).

A Qwen3.5-MoE decoder has routed experts and a gated shared expert in every layer, behind either mixer. Each layer's
E-stacked expert weights are two buffers of the step (`layer{i}.w_gate_up`, `layer{i}.w_down`). Preparation reads
the vLLM plugin's budget, `EMMY_GEN_EXPERTS_GPU`: how many experts per layer the device holds. With no budget, or
one at or above the expert count, the weights are constants of the step and nothing is paged; below it they are
paged (below). A MoE layer's section of the step is four programs in sequence, every one static:

1. The mixer is the attention split's MoE `post` or the GDN program's routed form, the plugin's. It writes the
   residual with the shared expert folded in (`layer{i}.h`) and the normalized rows the experts read (`layer{i}.xn`).
2. The router writes each row's scores (`layer{i}.scores`, `rows × k`) and picks (`layer{i}.sel`, `rows × k` int64; one
   row's are `k`), as Transformers' softmax top-k router computes them: the gate's linear in the model dtype, the
   softmax in FP32, then the top `k`. Each expert's rank is counted in one reduction over the row's other experts: one
   outranks it with a larger logit, or an equal one and a lower ID, so a tie goes to the lowest ID. The logits order the
   experts as their probabilities do and are compared as stored; a probability one kernel recomputes in two places can
   differ in its last bit, and a tie it breaks would rank two experts alike. Every expert ranked below `k` is then
   scattered to its rank, its probability beside it. The picked scores are normalized and rounded to the model dtype. A
   logit that is not finite outranks every expert `k` times over, so such a row ranks none in its top `k` and picks the
   last expert in every slot: the gather below stays inside the stack, its logits come out nonfinite and the request
   fails there, as greedy selection fails any nonfinite step.
3. The fixed-slot program of the vLLM plugin (`ExpertFFN.slots`) gathers each row's `k` experts from the stacked
   weights by its picks and writes their outputs (`layer{i}.partials`, `rows × k × hidden`; one row's are
   `k × hidden`). A decode step runs the plugin's own one-row program, one of its twins. A narrow prefill chunk runs
   the same form over all its rows at once, the products batched over the rows as well as the picks, so a chunk's
   experts are one program, not one per row. That form reads one expert's weights per pick, rows × `k` of them. A
   chunk wide enough that its picks outnumber the blocks below runs the grouped form instead, which reads each expert
   it reaches once: a `group` program sorts the picks into blocks of one expert each (a block holds twice the mean
   picks per expert; each expert takes as many blocks as its picks fill, `owner` names each block's expert and `place`
   each pick's slot), and the grouped expert program runs every block over its expert's weights, writing one output
   per place. On Qwen3.6 that is 64, 256 and 1,024 rows. The combine reads each pick's output by its place: in one
   program, fusion would compose the place gather with the block reads and fold the blocks back into reads per pick.
4. The combine multiplies each row's scores by its partials and adds the result to the residual, in the model dtype,
   as the plugin's fixed-slot combine does, and writes the layer's output.

Past its mixer, a MoE layer therefore runs three programs per step.

A quantized MoE checkpoint's routed experts never load with its twin (below); they stay on the meta device. The export
reads them from the shards a layer at a time, as the loader stacks them for the plugin (`checkpoint_experts`). An FP8
layer's experts are their e4m3 codes on the uint8 carrier beside their FP32 block scales, so the step holds four expert
inputs per layer (`layer{i}.w_gate_up`, `layer{i}.w_down` and a `_scale` for each). The fixed-slot program spells the
codes as the plugin's does: the decode and the scale multiply are in the graph, and the device holds the codes. Each
program reads a layer's experts as it compiles that layer, and the pack reads them once more as it writes their pages,
so below the budget the host holds one layer's experts at a time. At or above it the experts are constants of
each program, so the host holds them in every program's bytes until the pack is written.

Below the budget, each expert input, codes and scales alike, is an input of the step paged along its expert axis, one
expert per page, under the plugin's split of the budget (`config.gen_expert_slots`): the picks one decode launch lists
are its device slots (one token's, or with a drafter a verify step's rows' together), in decode and prefill alike, and
the rest of the budget is resident experts, the layer's first ones. The backend
splices each fixed-slot launch's inspector and the paging programs ahead of it, so they are ordinary launches of the
step and a captured graph records them. The pager's tables, slots and clock enter the step as inputs named after the
buffer (`layer{i}.w_gate_up__table` … `__slots`), and the copy reads the pages through the buffer's `__view`. Every
row's launch in decode and prefill moves pages through the same tables, so the slots are one cache per buffer. The pack
keeps the expert bytes once, page after page, under its `pages` index, with the count of resident ones. The runtime
reads each file's resident pages straight onto the device and the rest straight into pinned, mapped host memory,
declares both to the pager with the page count, page size, slots and resident count, and lends the pager's tables to
both programs as they load (runtime `ARCHITECTURE.md`, "Cached generation"). The host therefore holds only the experts
off the device, once, and the device holds the resident experts and the slots once; the trunk, the KV cache and the
Gated DeltaNet state stay where they are. A narrow prefill chunk may list
more experts than the slots hold, and reads the misses past them in place over the link.

**A grouped chunk stages its experts.** It reaches nearly every expert, so its programs declare no slots for the
expert inputs and run no paging program. The runtime copies every expert of a layer off the device, whole, ahead of
the launch that reads it, with the copy engine on a stream of its own while the launches of the layer before run
(runtime `ARCHITECTURE.md`, "Staged pages"). The list of copies is fixed, so a captured graph records it; nothing
waits for the router. A layer's two expert launches read one weight each and the staging memory holds two launches'
weights, one layer's experts off the device, which come out of the budget's resident ones
(`config.gen_expert_stage`). A chunk leaves the slots as decode left them. A budget with no room for the staging
memory keeps the grouped chunks on the slots, reading the misses in place.
A golden's traced program does not keep the paging, and a paged operand takes no TMA schedule, so a tune or record of
a paged expert twin names its four inputs (`emmy run --golden ... --paged w_gate_up --paged w_down --paged
w_gate_up_scale --paged w_down_scale`); rows timed without it are schedules the export never offers. The budget is fixed at preparation: a reused pack keeps the slots and resident experts
it was prepared with. A layer's expert buffers share one page list, and its two expert launches read one selection,
so the layer takes one paging run for both: an inspector per launch, 12 launches of decisions and state update, then
a page table update and a copy per buffer (3 each). A paged layer adds 20 launches per step with 16-bit experts and 26
with FP8 ones, decode and prefill chunk alike, where a run per launch added 38 and 50.

The hermetic tiny Qwen3.5-MoE GPU test has two full-attention layers. It checks every logit against Transformers' and
its greedy tokens, through sequential and chunked prefill, capture and reset, at three budgets: every expert, four of
eight (two slots and two resident experts), and one (below the two picks, so the second is read in place from host
memory). Its experts are wide, about 100 MB in all, so they dominate the worker's memory: after load its heap holds
less than half of them, and its peak resident set stays within half of them of its resident set, so the load neither
kept nor passed through a second copy. No test in the suite runs a Gated DeltaNet MoE layer on a card: without
evidence its kernels take minutes to compile, and the same gate with one GDN and one attention layer takes about ten
minutes on an RTX 5090 (it passed by hand on 2026-10-22, with every expert on the card and with two of eight). Its
programs are the plugin's instead, which a CPU test holds wire for wire to the twins the plugin's serving config
traces, for a Gated DeltaNet model with and without routed experts. An FP8 variant of the attention gate reads a
dynamic block-FP8 checkpoint whose experts are stored one module per expert, as Qwen publishes them; every logit and
greedy token matches the dequantized model with every expert on the card and with four of eight, about three minutes
each, and from a BF16 checkpoint with four of eight, whose logits it matches within one BF16 rounding of the
reference's (8e-3).

A quantized checkpoint loads through the serving runner's checkpoint-sourced lane (`load_model`). Its twin is built
from the config with the trunk's coded linears left as placeholders and its routed experts unread; each program's
trace is re-addressed to the checkpoint's keys, the loader's spellers put the decode algebra in the graph, and the
constants bind from the shards. An FP8 trunk therefore stays at its stored size, weight-only under 16-bit activations,
and nothing past the loader knows the format. Transformers' quantizer never runs: a module that still carries its
checkpoint's quantization declaration is rejected.

Preparation rejects other model families, sliding attention, non-default rotary schemes, training mode, and parameters
that are not all FP16 or all BF16, or not on the CPU. Context capacity defaults to the checkpoint's window
(`max_position_embeddings`) and must fit both it and native's 262,144-token limit. Compiler evidence uses the existing
golden and strict-evidence controls; an export from a golden file (`--golden`) runs in the precision regime its rows
were recorded in, as the plugin's boot does, since a row is evidence only there, and refuses an environment pin at
another value. A successfully exported artifact has not, by itself, established numerical correctness or fast
schedules.

## Execution and state

The prompt stays on the host; each step uploads the tokens it embeds. Prefill processes the prompt in fixed-width
chunks, defaulting to the plugin's prefill chunk (`EMMY_GEN_PREFILL_BUCKET`), else 16 rows, with a chunk program at each
narrower width the plugin runs, its own chunk under a wider `--prefill-size` and the decode width, for the tail the
wider ones no longer fill. Each layer writes the chunk's keys
and values at their absolute positions before attention reads each query's causal prefix; a row past the prompt's last
token embeds the previous selection, computes alongside the others and writes cache rows that decode overwrites when it
reaches them, so a chunk is dispatched only where all of its rows fit the context and the decode program covers the
rest. A chunk runs every layer whole and the final norm, then the output head and greedy selection over its last
normalized row: the chunk whose last row is the prompt's last token yields the first generated token, and every other
chunk's goes unread, since one static program serves both. A prompt that no chunk ends, its last chunk padded past it
included, runs its final token through the one-token decode program, head included. Later decode steps embed the
previous step's token, which the runtime read back from the program or sampled from its logits, and uploads with the
position scalar. Only the chunk that ends the prompt downloads anything: its token, or at positive temperature its
row's logits.

The cache is one K and one V buffer per attention layer, token-major (`[context, kv_heads, head_dim]`), in the request's
region of the request memory (below). It holds the model dtype, or FP8 e4m3 under `--kv-cache-dtype fp8` (a recipe names
it in `SERVE_EXTRA_ARGS`, which the plugin's boot reads too); an FP8 store has no scale and saturates to e4m3's largest
finite value, as vLLM's does. The rotary program writes a chunk of each at `position` and names the whole cache, since a
scatter into a windowed buffer leaves its store no grid. The attention program reads only the cache's leading
`cache_tokens` positions, a symbolic size the runtime sets per step to the positions read, rounded up to 4,096 (runtime
`ARCHITECTURE.md`, "Cached generation"), so a step's attention costs what its window holds rather than the whole
context. Its programs compile with the window symbolic, once per range of windows (`WINDOW_RANGES`): a short range from
the runtime's smallest window and a long one, each priced at one window, its hint, where its golden rows bench and its
pick is made. A kernel's identity has no sizes, so both ranges' programs lower to one kernel with rows at two bindings,
and a long window's split is measured where it runs instead of at the short one; a pick reads only the rows at its own
window. A bench puts a program's rows last in the window it is priced at (`position` is the window less the rows), since
a causal chunk reads keys only up to its rows. The long range's twins are named apart (`attend64-long-native`). The
runtime runs a step's range's program (runtime `ARCHITECTURE.md`). The long range starts at 16,384, where on the RTX
5090 its picks stop losing to the short range's in the 27B's verify step. A page (`export_model(page_tokens=…)`, `emmy
generate --page-tokens`) shorter than the context gives each cache buffer a table of several pages, all inside the
request's region; the default page spans the context. A smaller page changes only the addressing, never the tokens
generated. Decode owns the shared inputs, the request memory and the constants. Prefill loads with the same inputs and
constants lent through the runtime's region interface, reaches the same request memory through tables of its own, and
retains a separate scratch slab; scratch is packed by liveness within each program. The borrower drops before the owner.
The embedding and tied output-head copies within decode remain separate.

**The request memory** holds every request's cache and state, one allocation made at load; each admitted request takes
a region of it, zeroed, and gives it back when it ends (runtime `ARCHITECTURE.md`, "Cached generation"). The pack key
names the cache buffers (`cache`) and the state buffers (`state`), and every program reaches them through one-page
tables the host writes with the step's inputs, so no program allocates them and a captured graph serves every region.
The cache is paged along its positions with the context as its bound, so its symbolic window still counts as one page
and keeps cp.async. A Gated DeltaNet layer's state and history are pages of one row: the program reads the request's
current block and writes the next state into the block after it, a verify step each row's into a block of its own, and
the host makes the block after the last accepted row current. A request owns two blocks, or `K + 2` while it drafts,
and no copy carries state between steps. The region is zeroed at admission, cache and blocks: its memory may hold
another request's FP32 state, whose bytes can read as FP8 NaN, and attention's mask is additive.

A prefill chunk may hold rows past the prompt's end, which decode repairs by overwriting their cache rows. The
state has no such repair — those rows would be folded into the request — so an artifact that declares state takes a
chunk only where every row is a prompt token, at the widest chunk that fits, and the one-token program covers the rest:
a prompt of whole chunks costs exactly its chunks, and without the narrower chunk a 255-token prompt ran its last 63
tokens as 63 steps.

**Batched steps.** An export may add a batched step at each of a few widths (`batch_widths`, 8 and 16 by the design;
`batch<width>` in the pack, `batch_sizes` in its key): one token for each of up to that many admitted requests, one row
a request, each at its own position (`position` is one word a row) over its own region and blocks. The runtime runs a
step of several requests at the narrowest width that holds them, and a step of one request is the decode step itself.
The rows past the step's requests are padding: they embed token zero at position zero and read and write a reserved
region of one position and one block, which nothing reads back. The trunk's attention halves run at the narrowest
width the pack already runs them at that holds the rows (the decode width or a chunk's), padded as the plugin pads, so
they add no programs. The rest is the batched step's own, each a native twin named after its width and `-batch`
(`attend8-batch-native`): each Gated DeltaNet layer over the batch, each row reading its request's current block and
writing the next, in the layouts of the plugin's program, so the pack binds its weights once; the rotary program,
which stores each row's key and value into its row's page of the cache, `[rows, context, kv_heads, head_dim]`, at the
row's position; attention over those pages, grouped as a decode step's; the final norm, the head and greedy selection
at every row; and with routed experts the router, the expert program and the combine at every row. One launch reads a
page a row, so attention reads the cache gmem-direct, with no cp.async. The step's window is its widest row's, so a
shorter request's region can end inside it: each row reads its key and value at its key index clamped to its own
position, and the mask drops the clamped keys, so no read leaves what the row wrote. Without the clamp a short request
beside one past the window step read its own state blocks as cache and its row came out nonfinite. A batched router
also takes the step's count of requests and gives every padded row the first row's experts, a request's, so padding
adds no copies. Its routed experts either page through decode's slots, reading the misses past them in place
over the link, or stage as a grouped chunk does, at the widths the export names (`staged_widths`), which the card's
measurements choose. A batched row embeds a text token, the prompt's while it lasts or the request's last selection:
in a pack with images it takes its M-RoPE position alone, and an image request's prompt runs to its end alone. The
worker's `generation_batch` runs one step of the requests it names.

**Batched verify steps.** In a pack with a drafter each batch width is a batched verify step instead (`verify<width>`):
`B (K + 1)` rows, each request's `K + 1` rows after the one before's, each request from its own position (`position` is
one word a request) over its own region and blocks. The trunk's attention halves run at the narrowest width the pack
holds that takes the rows, as a batched step's do (the 27B's 64 rows for 24 and 48; Qwen3.6's 64). The export leaves
out, with a warning, a width whose rows no trunk width holds: at two drafts the default 16-row trunk holds none, and
such a pack takes each request's verify step on its own. Its own programs are native twins named after their rows and
`-verify` (`attend24-verify-native`): each Gated DeltaNet layer over the batch, through the plugin's program that keeps
the state after each row with the requests as its batch, each row's state written into a block of its request's, the
requests' first rows first; rotary, which stores each request's rows into its page at its positions and hands the query
out per request and key-value head; attention, which folds each request's rows with their groups over its own page as a
verify step does, its keys clamped to the request's last row, and an unfold per request; the final norm, head and greedy
selection at every row; accept and pick per request; and the drafter: its first step over every row, its later steps one
row a request in a batched step's form. It also takes the token after each row (`next_tokens`), which the drafter's
first step embeds: a prompt token for a request whose row is still in its prompt, else -1, which the row's own pick
takes. A routed layer's router takes the step's requests (`count`) and gives every row of a padded request the first
row's experts; its experts stage at the widths in `staged_widths`, as a batched step's do. A request at temperature zero
from its prompt's last token on drafts as in a verify step; any other request, one that samples or one whose row is
still in its prompt, fills its first row and pads the rest, which write its cache past its position, as rejected rows
do, and their states into the reserved block. It advances one position as a decode step does, keeps two blocks, and its
region also holds a verify step's reach. The reserved region holds that reach too. One mixed step reads the weights
once. A request whose reach no longer fits its region takes its own step, a decode step. A pack with a drafter loaded
with it off (`--no-draft`) has no batched step.

Each program has its own graph capture, recorded without executing a warmup. Replaying the graph advances the model
exactly once,
including when capture is first enabled during decode. All addresses remain stable across positions and requests.
Each step synchronizes at the CPU observation boundary. EOS or the output budget stops further submissions. A
request whose prompt plus output budget exceeds capacity is rejected. Greedy decoding is the default; requests may
select temperature, top-p, and an unsigned 64-bit seed.

The existing supervised native worker supplies hard deadlines and process retirement. Each worker operation has a
120-second default deadline; `generate --timeout SECONDS` can extend it for long requests. It never retries
a failed request. `client.generate_tokens` sends binary token files to that worker; the complete generation loop
runs in Rust.
The diagnostic step remains single-token by default. Its `prefill: true` option follows normal chunk dispatch and
returns the advanced position; only the chunk that ends the prompt returns a token and its logits.

## Images

A pack prepared with images (`export_model(vision=CHECKPOINT)`; `emmy serve --native --limit-mm-per-prompt
'{"image":1,"video":0}'`) also holds a Qwen3.5 / Qwen3.8 checkpoint's vision tower, and its steps take an image's
rows in place of the image tokens' embeddings, at M-RoPE positions. A request carries one image at most; video is out.

The tower is one program per image width, `tower256` and `tower1024` (`vision_tower.IMAGE_TOKEN_BUCKETS`), each
running one image whose patch rows the host pads to the width (`vision.tower_programs`). It computes the position rows
(the learned position grid read at each patch's four interpolation corners and weighted, which vLLM's tower computes
beside its blocks), the patch embedding, every block's `pre`, attention and `post`, and the merger, which writes the
image's rows into `images`: a buffer decode owns, the tower programs borrow and both token programs read. The patch
embedding, `pre`, `post` and merger are the plugin's tower twins, traced through the same `traced_widths` the plugin's
tower builds them with, narrowest width first in one layout scope per piece, so the recipe golden's tower rows are
native's; a CPU test holds them to the twins wire for wire. Two programs are native's own. The position rows are one.
The other is each block's attention, the piece vLLM runs between `pre` and `post`: q and k rotated in FP32 by each
patch's row and column positions through the rotary tables vLLM's tower keeps (rounded to the model dtype), then
attention over the image's own patches in the model dtype. A padding patch's key is masked through one more score
dimension, where every query holds one and a padding key a large negative value, and the score's head is zero-padded
to whole 16-wide steps: the mask is a term of the score's own contraction, so the expectation folds chunk by chunk on
tensor cores, FlashAttention's shape, which a mask compared against the loaded patch count takes as well since the
text attention's mask against its loaded position does. The recipe golden records that route (the rotated query and
key cut).

Below `EMMY_GEN_VISION_GPU` blocks each block's projection weights are one page of a pool per weight, as the plugin's
tower pages them (serving `ARCHITECTURE.md`, "The vision tower, and `EMMY_GEN_VISION_GPU`"). The pools are pager
buffers of the tower programs with their pages in the pack. Ahead of a host block's launches each program runs the
pager's step over the page list it holds for that block, so the block's pages move into the slots on the stream;
each block reads its weight as a paged constant whose page table is the block's entry of its pool's table, which the
pack key's `vision.pools` names and the runtime binds. The narrower program borrows every constant its file shares
with the widest.

The token programs take two more step inputs: each row's M-RoPE position (`mrope`, `[rows, 3]`, temporal, height,
width) and the image row it takes (`image_rows`, -1 for none). A merge program after the embedding gather puts an
image token's row of `images` in place of its embedding, in decode as in prefill, since a prompt's tail runs one token
at a time through decode. The rotary program reads each rotary column's table at its axis' position, the axes
interleaved as transformers recomposes them (`vision.mrope_axes`); a text row's three positions are one, so its
rotation is the plain one's, bit for bit. A pack without images keeps the plain rotary and neither input. The HTTP
adapter prepares the image and every prompt token's M-RoPE position (`crates/emmy-server/ARCHITECTURE.md`, "Images").

## Speculative decoding

A checkpoint with a multi-token-prediction head drafts with it when preparation is asked to (`--speculative-config
'{"method":"mtp","num_speculative_tokens":K}'`, vLLM's spelling; `export_model(drafter=...)`). `load_drafter` loads the
head as the vLLM plugin's `create_mtp` does: its layer and final norm fill a one-layer decoder of the target's
architecture from `mtp.layers.0.` and `mtp.norm.` through the shard loader, so a coded head keeps its codes and a MoE
head's experts are read a layer at a time, and the prologue `fc(cat(norm(embed), norm(hidden)))` reads `mtp.fc` and its
two norms. The pack then holds a third program, `verify`, over `K + 1` rows: the token a step continues from and the `K`
drafts. Its trunk is the plugin's verify step: the attention halves at the decode width, which the rows must fit, and
each Gated DeltaNet layer through the plugin's program that keeps the state and history after every row (the
`gdn<K+1>rows` twin). Native's rotary, attention, final norm, head and greedy selection run at `K + 1` rows. Then:

1. An accept program counts the leading drafts the target's greedy choice confirms: draft `j` stands when the
   target's pick at every row before it is the draft that follows. A draft that matches by chance is the greedy token
   all the same, which is why the first verify step after the prompt can draft zeros.
2. Each Gated DeltaNet layer has written the state and history after each row into a block of its own, and the block
   after the last accepted row becomes current, as the plugin reads the state block of a request's last accepted
   token.
3. The drafter's first step runs over all `K + 1` rows at the step's position: each row's next token is the target's
   pick there and its hidden row the target's normalized one, so its cache takes every row the target confirmed. A pick
   program takes its normalized row after the last accepted row; the head and greedy selection give the first draft.
   Each later step runs one row, one position further past the last accepted row (positions the accept program
   computes), from the previous draft and the previous step's normalized row.

Nothing of the decision returns to the host before the step ends: the host reads the `K + 1` picks, the accepted count
and the `K` drafts, generates the picks through the last accepted row, advances the position past it and uploads the
next step's tokens. A rejected row's cache entries lie past the new position, so the next step overwrites them before
attention reads them; the drafter's are rewritten the same way.

The drafter keeps its own cache (`mtp.keys`, `mtp.values`), read to the same window as the target's. Its cache must hold
the prompt's positions when the first verify step drafts, so with a drafter the decode and prefill programs write it
too: each takes a `next_tokens` input, the token after each of its rows, which the host uploads from the prompt, and
runs the prologue, the layer's `pre` and the rotary store over its rows, from the step's normalized rows. Past the
prompt decode takes token zero, whose cache row a later step rewrites, and a chunk its own greedy pick (-1 on the wire,
which its program replaces), so the chunk that ends the prompt writes its last row from the first generated token, as a
verify step's drafter takes the target's picks. Each pass of the drafter's layer is spliced under a prefix of its own,
its constants named after the layer (`mtp.pre`, `mtp.prologue`), so the passes in one program and the programs of one
pack bind the head's weights once. The prologue is traced static at each pass's rows, a native twin (`prologue1-native`,
`prologue3-native`, `prologue64-native`) in one layout scope: the plugin's any-width program is measured at its hint of
hundreds of rows, and its schedule left a one- or three-row pass to a few CTAs, 0.5 ms for a 0.1 GB weight.

The runtime takes a verify step at temperature zero from the prompt's last token on, or from the token after it where a
chunk ended the prompt, wherever its reach fits the context: the target's rows and the drafter's later steps write up to
`2K - 1` positions past the step's. Every other step decodes one token: a positive temperature, the end of the context,
and a pack loaded with its drafter off (`emmy-server --no-draft`, the worker's `load_generation` with `draft: false`),
which still writes the drafter's cache from the decode program but never reads it.

With images the verify program takes its rows' M-RoPE positions (`mrope`) and no image rows: its rows are text past the
prompt, whose three positions move together, so the pick program also gives the drafter's later steps theirs, past the
last accepted row's. The drafter rotates at the target's M-RoPE positions and embeds an image token as its token, never
the image's row, as the plugin's drafter does.

## Sampling contract

Generation artifact version 19 ends the decode step and every prefill chunk at the FP32 logits and the greedy token, a
chunk's of its last row, adds the prefill width, with a separate prefill program when that width exceeds one, names the
cache buffers and the buffers a step carries with the ones their next values go to, which the request memory holds,
reads the pages of every buffer the pager holds from the pack, reads the cache to the `cache_tokens` window through each
range of windows' attention, for a pack with images names its tower (`vision`: its widths, the image token and the
geometry the host writes the tower's inputs at, and its pools), names the tokens a verify program drafts (`drafts`, zero
without one), and names the batched steps' widths (`batch_sizes`), batched verify steps where it drafts. Every program's
inputs are the position and the tokens it embeds, with a drafter the decode and prefill programs' also the token after
each, and with images each row's M-RoPE position and image row (a verify step's only its rows' positions); the decode
program's outputs are the logits and the lowest token ID among their maxima, which a compiled reduction selects on the
device, a prefill program's its last row's, and the verify program's the logits and picks of its rows, the accepted
count and each draft (`draft1` ...). At temperature zero the runtime downloads that token alone; at positive temperature
it downloads the logits — one vocabulary-sized FP32 transfer per generated token, none for a chunk that generates none —
and samples on the host. The head keeps its scores in FP32, so 16-bit rounding cannot create a false maximum tie. Older
generation artifacts must be exported again; the underlying execution plan adds only the range an attention launch runs
in (`size_range`). Temperature must be finite and nonnegative, and top-p must lie in `(0, 1]`. Nonfinite logits fail the
request. Top-k is unsupported.

Greedy selection is a traced module the compiler lowers with the reductions it has: the peak of the logits, then the
largest negated token ID among the tokens at the peak, so ties resolve to the lowest ID. A nonfinite logit leaves no
token at the peak, the result is the vocabulary size, and the runtime rejects it. The output head multiplies 16-bit
normalized activations and weights with FP32 output, preserving score ordering without a wider weight copy.

For positive temperature, the host computes float64 exponential weights, orders the tokens by descending FP32 logit
and ascending token ID (signed zeros compare equal), and retains the smallest prefix of that order reaching top-p. It
then samples that set in token-ID order with the seeded draw. This is a sort of the vocabulary per generated token; a
batched step samples its rows on as many threads as the process may run at once (its affinity and container quota, not
the machine's cores), each row from its own request's seed and token index, so a row's token does not depend on its
neighbours, the thread count or the order the threads finish.

A SplitMix64 counter combines the request seed and generated-token index. Prefill does not consume random draws.
Resetting a request resets the counter, and captured and uncaptured execution select the same tokens for identical
logits and controls. Reproducibility does not imply matching NumPy or PyTorch RNG sequences, or identical completions
across different compiled artifacts and hardware.

## Commands and qualification

Build and install the matching worker before using these commands; command startup never invokes Cargo:

```bash
emmy generate Qwen/Qwen3-0.6B --revision REVISION --export-native /tmp/qwen-native --context-length 256
emmy generate Qwen/Qwen3-0.6B --revision REVISION --native-pack /tmp/qwen-native --prompt 'Hello' --max-new-tokens 16
emmy generate Qwen/Qwen3-0.6B --revision REVISION --native-pack /tmp/qwen-native --prompt 'Hello' --capture \
  --temperature 0.7 --top-p 0.9 --seed 42
```

`generate --export-native` and native serving preparation accept `--prefill-size N`; one selects sequential prefill.
A width above the plugin's chunk keeps that chunk as a tail width, and each quarter of the width that stays above
the plugin's chunk too (1,024 keeps 256 and 64): carried Gated DeltaNet state forbids padding a chunk past the prompt,
so the tail runs narrower. A recipe's serving config names the width (`SERVE_NATIVE_PREFILL`), so the golden holds
the trunk's twins and native's own programs at every width it keeps.
The width is capped at the context capacity and stored in the artifact; it cannot change when loading an existing pack.
Use the same checkpoint/tokenizer revision for preparation and text generation. The runtime artifact accepts and returns
token IDs. Native serving preparation additionally bundles the same
checkpoint tokenizer and chat template; the HTTP adapter owns text processing.

The hermetic tiny-Qwen3 GPU test checks every logit at `rtol=atol=1e-3`, greedy tokens, request reset, context bounds,
EOS, zero output budget, graph replay, first capture during decode, and full/partial prefill chunks across resets. The
drafting gate gives a tiny Qwen3.5 a head that drafts the target's own pick again, so a repeating target accepts every
draft, and checks transformers' greedy tokens drafted and not, captured or not, through chunked prefill; its Gated
DeltaNet case needs the lane golden's evidence, which is the RTX 5090's: on the RTX 4080 its tiny verify step runs its
recurrence in one thread block, past the worker's deadline. The request memory's test admits a request into a region
another request held and checks its solo tokens, which fails with the zeroing removed, steps requests side by side in
regions of their own, captured and not, and checks that retiring them all gives the memory back as one free run. These
tests hide Python and ptxas from the native child's PATH after export. The same exported binaries also run through the
Python API; logits must be bit-identical at every checked step. Independent NumPy checks cover rotary rounding and
causal attention through cache position 4,096, including a shorter request after the largest one.

Opt-in checkpoint qualification accepts a local `--native-checkpoint` and matching FP16 `--native-artifact` (`--dtype
float16` for a BF16 checkpoint) with capacity at least 4,096. Sequential and chunked dispatch are checked separately;
chunked dispatch exposes logits only after prefill completes and during decode. FP16 eager and FP32 eager references
consume the same prefixes and FP16-rounded weights, with TF32 and reduced-precision reductions disabled. Each native
logit vector must stay within 2% relative L2 error and 0.02 total variation from the FP32 distribution. Sequential
execution keeps the whole-prompt RMS limit: twice the FP16 reference RMS, with one FP16 epsilon as a floor. Chunked
execution exposes a shorter output window. Its RMS must meet that bound or be no worse than sequential native execution
on those same positions and teacher-forced prefixes. The paired baseline is recorded separately; this is an additional
regression check, not a claim that a tail-only RMS is the original whole-prompt metric. Native argmax must match one
reference; agreement between the two requires an exact match. Pointwise differences remain recorded. These experimental
budgets do not establish bitwise model equivalence or identical future completions when the references disagree.

The [numerical investigation](../../../experiments/Qwen3-0.6B/native_generation/RESULTS.md) records the fixed rotary
rounding defect, failed exploratory criteria, held-out qualification, and limits. The original artifact passed
through 256 checkpoint positions. The
[follow-up](../../../experiments/Qwen3-0.6B/native_generation/SAMPLING_CONTEXT.md) executes
seventeen cases across 10,585 positions, including two 4,096-position prompts, within the unchanged error budgets.
FP32 attention, rotary intermediates, and residual accumulation close the earlier numerical failures. Independent
attention qualification also covers the full 4,096-position capacity.
The [output-precision investigation](../../../experiments/Qwen3-0.6B/native_accuracy/RESULTS.md) records the FP16
head-output tie and its FP32 repair, with the same checkpoint error limits.
The output-precision artifact passed nineteen sequential and nineteen chunked checkpoint cases, plus the HTTP
lifecycle check. Those results precede the compiled embedding, rotary, attention, greedy reduction, and paged cache
introduced in PR #871; they do not qualify the combined implementation. The
[paged-cache report](../../../experiments/Qwen3-0.6B/paged_cache/RESULTS.md) records earlier V100 smoke results and
stale schedule coverage, not a full-checkpoint qualification of the merged path.

The serving foundation is implemented: standalone execution, cached generation, request reset, CUDA graph replay,
and the [native HTTP adapter](../../../crates/emmy-server/ARCHITECTURE.md), on one GPU. Per-request regions, their
reclamation, continuous batching and batched verify steps are built ("Concurrent requests: the design" below); shared
chunk and verify steps and prefix reuse are not. The
[manual-schedule comparison](../../../experiments/Qwen3-0.6B/native_manual_schedules/RESULTS.md),
[greedy comparison](../../../experiments/Qwen3-0.6B/native_greedy/RESULTS.md), and
[prefill comparison](../../../experiments/Qwen3-0.6B/native_prefill/RESULTS.md) retain their revision-specific evidence.
Performance and production concurrency are separate qualifications; these reports establish no general native
serving advantage over stock vLLM.

The first FP8 export, Qwen3.8-27B-FP8 on one H100 (context 256, prefill 16, `EMMY_POOL_DRAW=2048`), produced a 53 GB
pack whose trunk is e4m3 codes, replayed launch by launch and answered greedy prompts coherently through the native
worker. What it established ends there; the gaps, in the order they should close:

- **No parity against the Transformers reference.** The checkpoint qualification above needs a 4,096-token artifact
  and a checkpoint `from_pretrained` loads in FP16, neither of which an FP8 checkpoint gives; the native logits of the
  27B export were compared with nothing but their own replay.
- **Not timed.** `emmy generate --native-pack` logs the time per token, and `--json` keeps each token's time; the
  27B export has not been run with it.
- **The native HTTP server has not served it.** `emmy serve --native --native-pack DIR` reads the tokenizer, the
  chat template and `serving.json` that `launch.prepare` bundles, which `generate --export-native` does not write.
- **The Gated DeltaNet gate lowers through the generic path.** Its fold multiplies `W[k, h]` projections and a
  per-head `X[h, d, k]` by one row; those channels read different B spaces, so it is no contraction and takes no
  tensor-core tile. A per-channel orientation would give it one back.
- **Compiling is slow and mostly unmeasured.** The decode GDN kernel alone took ~20 minutes on the H100 and the
  whole export ~80 minutes: the layer fuses into one kernel offering dozens of cut seams, and the placement
  decision builds every arm to rank it, down a chain of such decisions (the schedule draw is seconds). The
  pricing shortcuts and the parallel arm build cut the dev-box compile of that kernel from 327 s to 115 s; the
  export has not been re-timed. The H100 hardware golden holds 24 rows, so nearly every pick is the prior's. A
  record run on the card is what turns those picks into evidence.

The first FP8 MoE export, Qwen3.6-35B-A3B-FP8 on one RTX 5090 (context 4,096, 128 of 256 experts per layer on the
card), ran on the dev box on 2026-10-23 and again on a rented x16 host on 2026-10-24, once the trunk was the plugin's.
It compiles from the recipe golden alone under strict evidence in 17 minutes, and the exporting process peaks at 6.7
GB of host memory. The pack is 34 GB, 31 GB of it pages; loaded, the worker pins the 16 GiB of experts off the device
(8 slots and 120 resident experts per layer then; a drafted pack now keeps 24 and 104) and loads the rest onto the
device, so it fits a 23 GB host. The recipe golden's rows were recorded with fast math off, so the export runs in that regime, as the plugin's boot does. The
trunk's programs are the plugin's at its decode bucket (4) and chunk, and read their rows. The recipe's serving env
sets `SERVE_NATIVE=1`, so native's own programs (carry, router, combine, rotary, attention, final norm, head
and greedy selection, and the plugin's `embed-sym` gather) are twins too (`emmy/serving/ARCHITECTURE.md`), and the
golden holds a measured kernel set for each of them at one row and at the 64-row chunk; `emmy eval golden` deploys
every native twin from the file's rows. Most are the prior's picks, measured; a few took a cut or a split a pinned
measurement found faster: the router's gate linear and softmax statistics (7.5 ms in one block), attention's scores
(31 ms with one block per head), and greedy selection's peak and a 128-way split over the logits (29 ms in one block).
The chunk's fixed-slot expert program had no row then, so that export prefilled one token a step (the full window
below records one). The prefill attention piece that read the paged cache was recorded with asynchronous copies, since
no TMA descriptor may read a page. The pager's own kernels are the
only ones the strict export compiles without a row: they are compiled at `paging.HINTS` whatever the geometry, where
the card's hardware golden holds their rows. At 256 pages the decision kernel that counted misses pairwise built a
single one-CTA schedule, so no row could change it; a running count replaced it.

On the dev box, served over HTTP with the pager warm across requests, as the plugin's server is, native decoded the
same four raw prompts at 46 ms a token against the plugin's 51 ms on the same box (`vllm bench serve`, one request at
a time, 64 tokens each). Both runtimes move the same bytes: from the 16th output token on, the page copies carry a
median 96 MB a step over the PCIe 5.0 x1 link, 29 ms, for each of them, so on this box the gate is bound by the link.
Besides the copies, native's GPU work is 15.8 ms a step against the plugin's 17.9: the pager's table programs take 7.8
ms in both, where the decision kernel runs on one CTA (about 34 us for each of the 160 paged launches), and the rest
is 7.9 ms against 10.1. The same bytes would take about 2 ms on an x16 link. Greedy decode matches the plugin's 64
tokens on two of the prompts; the others take the plugin's second choice at tokens 49 and 2, where native's own top
two are 0.17 and 0.06 nats apart and the plugin's 0.38 and 0.13. The first token comes after about 0.7 s. One `emmy
generate` process starts with a cold pager, so its first steps copy most of the experts they route to and its time per
token over 64 tokens is about 62 ms.

On the x16 host the worker loads in 83 s after the export (the pack read from disk), and the next server is ready in
40 s. Over HTTP it decodes the four raw prompts at 20.0 to 20.3 ms a token over 64 tokens and 19.7 over 256, with the
first token after 0.23 to 0.25 s; the plugin's boot at its decode bucket 4 on the same host measured 20.2 and 19.7
earlier that day. Six of nine prompts give the earlier export's tokens; the others leave them at tokens 49, 13 and 23,
where that export's token is native's second choice, 0.02, 0.34 and 0.19 apart in the logits. A 1,000-token prompt,
one token a step, gets its first token after 19.0 s.

NVIDIA's Qwen3.8-27B-NVFP4 on one rented x16 RTX 5090 (2026-10-24: context 4,096, decode bucket 16 with the M=1 tier
off, the 64-row chunk, fast math as the recipe's server runs) is the first coded-W4A4 export. Its trunk is the
plugin's twins over the codes the loader spells, the coded head its `head-sym` program, and the embedding table pages
at zero slots (`SERVE_EMBED_GPU=0`), gathered by its `embed-sym` program. Native's own twins are carry,
rotary, attention, final norm and greedy selection at one row and at 64; greedy selection takes the Qwen3.6 recipe's
split (8.3 us; the prior's one-block pick takes 24 ms) and attention the scores cut (39 us a layer at one row, 1.2 ms
at 64, from 249 us and 15.6 ms before the cache stored values by head dimension). The strict export from the recipe
golden alone takes 16 minutes, and the exporting process peaks at 5.1 GB. The pack is 19 GB: 17 GB of bindings, 2,024
of the prefill program's 2,392 being decode's files, and the table's 2.4 GB of pages. The worker loads in 15 s, its
peak resident set 3.3 GB of host memory, 2.5 GB of it the pinned table, and holds 18.3 GB on the device; the server is
ready in 16 s. Over HTTP it decodes the four probe prompts at 17.9 ms a token against 17.8 for the plugin's text-only
boot in the same session, with the first token after 207 ms against 161. Greedy decode gives the plugin's 64 tokens on
one prompt and leaves them at tokens 29, 20 and 50 on the others, where the plugin's own top two are 0.68, 0.98 and
0.23 nats apart and native's 0.19, 0.28 and 0.40. Teacher-forced on the plugin's 256 tokens, native's log-probability
of each is within 0.002 nats of the plugin's at the median and 0.54 at the 99th percentile, and its pick differs at 7
positions, at each of which the plugin's own token has a log-probability of -0.32 to -1.05. The trunk is the same
programs; what differs is what native runs instead of vLLM: attention over its cache in FP32, rotary and greedy
selection. A chunk of a model with carried Gated DeltaNet state holds only prompt tokens, so these prompts of 8 to 13
tokens, shorter than the narrowest chunk, prefill one token a step, and the first token waits for each.

Both recipes serve the full window too (2026-10-24, same host): `--kv-cache-dtype fp8` at the checkpoint's 262,144
tokens, prefilled in the plugin's 64-row chunks from their recipe goldens under strict evidence, and a full-window
passkey prompt returns its key on each within 32 GiB of the device; the 4,096-token gates are unchanged. Qwen3.6's
64-row expert program reads paged weights at the recipe's 128 slots, where the gate-up piece is offered no tensor-core
tile and the down projection stages through shared memory without TMA; the twin a golden stores carries no paging and
offers TMA, so its rows are recorded at the schedules the paged export offers. Long prompts reach their first token
later than the plugin's on both models: NVIDIA's 64-row attention writes its scores and probabilities over the window
and its value expectation runs far below bandwidth, and a Qwen3.6 chunk routes to more non-resident experts than the
device slots hold, so its expert kernels read their pages over the link.

## Concurrent requests: the design

The owner approved this design on 2026-12-15. The request memory, its regions, their zeroing, the state blocks, the
batched decode and verify steps are built ("Execution and state"), and so is the scheduler (below); shared chunk and
verify steps are not. This section is the
design the batching work follows, written first so the programs, the pack and the goldens move once. Every
single-request program keeps its kernels and its rows. What changes under them is where a request's cache and state
live.

**The request memory.** The device memory that today holds the window's cache, the drafter's cache, the Gated DeltaNet
state and a verify step's per-row states becomes one allocation, made at load. An admitted request takes one *region* of
it, sized at admission: its positions (prompt, output budget and a verify step's reach of `2K`), rounded up to the
window step of 4,096, times the bytes a position takes in every attention layer and the drafter, and then its state
blocks (below). The regions are host bookkeeping, first fit over the free runs and coalesced on return, so one request
can still take the whole window, and positions and state trade memory as they do in vLLM's cache for hybrid models.
Rounding to the window step keeps a single-request step inside its own region, since the runtime rounds the positions a
step reads up to 4,096 and a region is never shorter; a batched step's rows bound their own reads (below). A region is
zeroed at admission, cache and blocks alike: its memory may have held another request's FP32 state, about one byte in
200 of which reads as an FP8 NaN, and attention's mask is additive, so one NaN key past a row's position makes the row
NaN, as does a NaN value under a zero weight. Today the cache only ever holds saturated values, which is why a single
request needs no clearing. Zeroing a 7,680-token region of the 27B moves 272 MiB, about 0.2 ms, and the whole window
about 6 ms (estimated at 1.5 TB/s). At `--max-num-seqs 1` the allocation is today's footprint with a drafter, the window
and one drafting request's blocks, so the single-request cells keep their memory at rest. Above one it takes device
memory up to `--gpu-memory-utilization` after the programs load, vLLM's flag with vLLM's meaning, and the server refuses
to start if that cannot hold the window and one request's blocks.

The sizes, from the checkpoints' configs (FP8 cache, a drafter at `K = 2`):

| | Qwen3.8-27B | Qwen3.6-35B-A3B |
| --- | --- | --- |
| cache a position: attention layers, then the drafter's layer | 16 x 2 KiB + 2 KiB = 34 KiB | 10 x 1 KiB + 1 KiB = 11 KiB |
| the 262,144-position window | 8.5 GiB | 2.75 GiB |
| one state block: FP32 state and 16-bit history of every GDN layer | 48 x (3 MiB + 80 KiB) = 148 MiB | 30 x (2 MiB + 64 KiB) = 62 MiB |
| a request's blocks, undrafted / drafting | 2 = 296 MiB / 4 = 591 MiB | 2 = 124 MiB / 4 = 248 MiB |

**One page per request.** Every program reaches a request's cache and state through one-page tables, the paged buffer
the compiler already has: the kernel takes the page's base once in its preamble and addresses it flat, so a
single-request launch keeps every transport it has over the flat buffer except TMA. Neither golden has an attention row
that stages the cache through TMA; 12 of the 27B's 47 attention rows and 15 of Qwen3.6's 51 use cp.async, which one page
keeps for the cache and several pages would take from it. A kernel's identity holds no paging, so nothing re-keys. One
compiler change is needed: a symbolic extent never counts as one page today, so the windowed cache would lose cp.async;
its paging declaration carries the bound the runtime caps the window at, the context, and a page that holds the bound
counts as one. The state's extent is static and needs no change, but a GDN kernel that stages the old state through TMA
loses that schedule; 10 of the 27B's 25 GDN rows and one of Qwen3.6's 5 use TMA for some operand, and lowering with the
state paged says which of them read the state through it. The host writes every table entry with the step's inputs (a
few hundred entries a row on the 27B), so nothing in a kernel or a captured graph changes with the request.

**State blocks, and no carry.** Each Gated DeltaNet program reads the state and history from one block and writes the
next ones into another, and between steps the host says which block is current. A request owns a block more than the
rows of its widest step: two undrafted, `K + 2` with a drafter. A verify step writes each row's state into a block of
its own, and the block after the last accepted row becomes current, which is vLLM's layout with one block more. The
programs already write the next state apart from the one they read, so no kernel changes. The carry programs and their
copy go away, single-request steps included, and so do the per-row states a verify step keeps in scratch today. A
request's zeroed region gives its first current block the zero state. One block and a carry copy would save a block of
memory per undrafted request at the cost of copying every state each step: about 9 GiB of traffic, near 5 ms, per 32-row
step on the 27B (estimated).

**A step is one of two kinds,** chosen by the scheduler between steps:

1. *A prefill chunk of one request,* through today's chunk programs at today's widths, its tables pointed at that
   request's region and blocks.
2. *A batched step:* one row for each of up to `B` requests, each row its own request, token and position. A row is a
   decoding request's next token, or a token of a prompt's tail that no chunk takes, which today runs as a step of its
   own. A step of one row is today's decode or verify step, unchanged. A wider one runs at the narrowest batch width
   that holds its requests; the padded requests past them use a reserved scratch region and block, nothing reads their
   outputs, and a nonfinite padded row fails nothing. Its window is its widest row's, and a graph is captured per width
   and window, as one is per window today.

With a drafter, a batched step is a verify step: every request takes `K + 1` rows. A request at positive temperature
drafts nothing, so it fills its first row and pads the rest; its padded rows write its region's cache past its position,
as rejected rows do, and their states into the reserved block, so it still owns two blocks. The host samples from its
first row and the accept count is zero for it. One mixed step reads the weights once a turn; a separate one-row step for
the sampling requests would read them twice, about 20 ms more a turn on the 27B, against `K` padded rows a sampling
request, about 0.3 ms (estimated).

**Batch widths** are fixed at preparation, as the chunk widths are: 8 and 16 to start, beside today's one-row and verify
programs. A padded request costs about what a real one does, and by the memory table at most 15 drafting requests run at
once on the 27B and about 10 on Qwen3.6, so 16 holds every drafting batch either model can run, and a width of 32 would
compute 17 padded requests a step at the bar's 32 (on the 27B about 20 ms a token at 256 tokens, against 15.2). Width
16's 48 verify rows also fit the 64-row `pre` and `post`, where 32's 96 would not. A width of 32 is added only if
milestone 21 or 23 measures a need for undrafted requests, of which about 27 fit on the 27B at 256 tokens and about 18
on Qwen3.6. Each width is a set of programs and golden rows. Per width:

- *The trunk's attention `pre` and `post` are reused:* they are row-wise, and run at the narrowest width the pack
  already holds that fits the rows (16 or 64 rows on the 27B, 4 or 64 on Qwen3.6), padded as the plugin pads. The
  embedding gather is the plugin's any-width program. No new rows.
- *A Gated DeltaNet layer over `B` requests is new,* one native program per width: the layer whole, as the plugin's
  program is, each row reading and writing its own blocks. The plugin has no such program: at concurrency it runs its
  layer once per request, which reads the layer's weights once per request.
- *Rotary and attention over `B` regions are new:* each row has its own position and its own cache page, the cache seen
  as `[rows, context, kv_heads, head_dim]` with one row a page. One launch reads `B` pages, so it is offered no
  cp.async: gmem-direct reads, until the PTX compiler resolves a page once per CTA where each CTA holds one row. The
  same holds for the batched GDN state reads. That compiler change is made only if milestone 21 measures these reads as
  the gap. A launch per row of today's one-row program keeps cp.async but costs `B` launches a layer, and is not
  pursued. The step's window is its widest row's, so a shorter request's region can end before it: the rest of the
  window is the next region, another request's blocks or past the allocation. The program therefore clamps each row's
  key and value index to the row's own position, a step input it already takes for the mask; every read stays in rows
  that row wrote, whatever the schedule, and the mask drops the clamped keys. A schedule that skips key blocks past a
  row's position spends nothing there; one that does not re-reads the row's last block, so a short request pays the
  longest one's loop. Batching only rows whose regions cover the window would instead split every mixed-length step in
  two and read the weights twice.
- *Native's row-wise programs at `B` rows are new:* final norm, head, greedy selection, and on Qwen3.6 the router, the
  expert program and the combine.

**Qwen3.6's experts.** A batched verify launch lists `k` picks a row, 192 at width 8 and 384 at 16, against a budget of
128 experts a layer. Padded rows route like real ones, so their picks would add copies; the router gives a row past the
step's count the layer's first `k` experts, which are resident. The slots and resident experts follow today's rule, the
largest list a paging launch names, capped by the budget. A width whose step reaches more experts than the slots hold
should stage, as a wide chunk does: every expert off the device copied in bulk, 57 GB/s on the copy engine, against the
pager's copies, which are kernels that read host memory at 10 to 19 GB/s. Two measurements bound a step's copies: 7 ms
in today's one-request verify step, and 345 ms when a step stages, 156 experts a layer. Where each width falls is
measured in milestone 21 and fixed in the pack, as the chunks' staging is. The slots, the pager and the staging memory
stay one set: chunks and batched steps run one after another, and a chunk leaves the slots as the last batched step left
them. A step that stages costs its copies whatever it computes, so on Qwen3.6 a prefill chunk and a wide batched step
each cost about 0.35 s.

**Device memory at 8 and 32 requests.** The allocation's size is arithmetic; the headroom is measured. Requests take 256
output tokens and draft, as the protocol does.

| | Qwen3.8-27B | Qwen3.6-35B-A3B |
| --- | --- | --- |
| at rest, one request (measured) | 28.2 GiB | 31.4 GiB |
| stock at 8 and 32 requests (measured peak, another session) | 30.6 GiB | 29.8 / 29.9 GiB |
| the allocation at one request | 8.5 + 0.6 = 9.1 GiB | 2.75 + 0.25 = 3.0 GiB |
| at stock's memory | 9.1 + 2.4 = 11.5 GiB | 1.5 GiB short before any request is added |
| a request, 256 / 7,680-token prompt | 136 + 591 = 727 / 272 + 591 = 863 MiB | 44 + 248 = 292 / 88 + 248 = 336 MiB |
| 8 requests, 256 / 7,680 | 5.7 / 6.7 GiB: fits | 2.3 / 2.6 GiB: fits the allocation, not stock's memory |
| 32 requests, 256 / 7,680 | 22.7 / 27.0 GiB: 15 / 13 run at once | 9.1 / 10.5 GiB: about 10 / 9 run at once |

On the 27B, 8 drafting requests fit only because state and positions share one allocation: as a separate pool beside the
window, 8 requests' blocks (4.6 GiB) would not fit under stock's memory. On Qwen3.6 the allocation is not the limit: the
card is already full, and 1.5 GiB above stock's columns at concurrency before any request is added. Each expert a layer
taken off the card frees about 127 MiB. Each program also keeps a scratch slab of its own today, although the programs
run one at a time; one slab for all of them would free memory on both models, by an amount not yet measured.

**The scheduler** lives in `emmy-server`, between steps. It accepts up to `--max-num-seqs` requests and answers busy
above that, as it does above one today. Of the accepted ones, as many run as the request memory holds, admitted in
arrival order; a request that does not fit waits, and the requests behind it wait too, so none starves. Each turn it
runs either one prefill chunk, for the oldest running request with a whole chunk of prompt left, or one batched step for
every other running request, alternating while both kinds wait. A request streams its tokens as its rows return, and
retires at its end of sequence, its budget or its client's disconnect, which frees its region and blocks. The runtime's
`Generator` splits accordingly: what is one per pack (programs, pager, tables, the request memory) stays, and what is
one per request today (position, prompt, the last selection, drafts, sampling counter, image rows, its region and
current block) becomes a request record the scheduler hands to each step. A pack with images runs one image request's
prompt, its tail included, to its end before the next tower runs, since the tower writes one image's rows.

*Built (milestone 22).* The scheduler is the server's worker thread (the
[HTTP adapter](../../../crates/emmy-server/ARCHITECTURE.md) says how it admits and streams). A request's own step is a
prefill chunk where one fits, or any step of a prompt that carries an image: such a prompt runs to its end alone, as
the batched programs embed text tokens only, and the runtime frees the tower's rows at the prompt's end, not at
retirement, so the next image is admitted then. Three cases the design left open are settled as follows. A batched turn
over more running requests than the widest batched program holds runs one batched step a group of that width, in
arrival order; a group of one is that request's own step, today's decode or verify step. A generator that drafts batches
verify steps (milestone 24, "Batched verify steps" above), drafting and sampling requests in one step. A batched step
samples its positive-temperature rows on several host cores (milestone 23, "Sampling contract"). At `--max-num-seqs 1`
the server makes the calls it made before, and the request memory is one region of the whole context.

**Selection, sampling and the drafter.** Greedy selection runs on the device at `B` rows and the host reads `B` tokens.
At positive temperature the host downloads each such row's logits, 32 MB for 32 rows, and sorts the rows on its cores in
parallel (built, milestone 23); a compiled sampler beside greedy selection, fed each row's draw from the host's counter,
comes only if milestone 23's gate on the RTX 5090 measures the host as the bottleneck. A batched verify step runs `B (K + 1)` rows, the attention folding
each request's rows beside its group as the single-request verify step does; the accept and pick programs work per
request, and the drafter's later steps run one row a request at its own position. By the estimates below drafting pays
at concurrency on both models, so the batched verify step is the expected form, not a fallback.

**Cost, by estimate.** Nothing here is measured at concurrency. The protocol's cells run 4 x concurrency requests at 256
prompt tokens and 2 x concurrency at 7,680, 256 output tokens each, the concurrency in flight; the bar holds per-request
TPOT and total output tokens a second. The estimate steps the scheduler above through each cell: one prompt prefills at
a time, a request is admitted only when its region fits, so a waiting one does not prefill, and a chunk and a batched
step alternate while both wait. On the 27B a prompt costs its measured first token, 0.044 s at 256 tokens and 1.42 s at
7,680 (2026-11-19), in chunks of 256 rows. A drafted step of one request is about 20 ms (8.02 ms a token at 2.52 tokens
a step), and each further request of the width, padded or not, adds about 0.85 ms: 0.15 ms a row (from the 256-row
chunk) and 0.4 ms of state traffic. That is 26 ms at width 8 and 33 ms at 16, about 4 ms more at 7,680 tokens. On
Qwen3.6 a prompt costs 0.351 s and 3.15 s (2026-12-14); a step at width 16 stages, about 0.35 s, and the step at width
8, `S`, is unmeasured, between a one-request verify step (about 23 ms) and a staged one. At 32 requests 15 / 13 run at
once on the 27B and 10 / 9 on Qwen3.6, by the memory table.

| estimate, against the bar | 27B, 8 | 27B, 32 | Qwen3.6, 8 | Qwen3.6, 32 |
| --- | --- | --- | --- | --- |
| TPOT, 256 tokens | 11.4 / 13.8 ms, met | 15.2 / 15.2 ms, at the bar | met if `S` <= 0.18 s | 146 / 117.9 ms, missed |
| output, 256 tokens | 673 / 504, met | 930 / 713, met | met if `S` <= 0.2 s | 68 / 95.9, missed |
| TPOT, 7,680 tokens | 28.1 / 29.0 ms, at the bar | 30.1 / 36.3 ms, met | met if `S` <= 0.2 s | 168 / 195.8 ms, met |
| output, 7,680 tokens | 104 / 184, missed | 109 / 187, missed | met if `S` <= 0.2 s | 46 / 39.9, met |

Width 32 in place of 16 would cost the 27B's 32-request cells at 256 tokens their bar: 20.3 ms and 706 a second. Two
things make the misses. While a prompt prefills, every chunk is followed by a step of the running requests, however few
they are, so a 7,680-token cell runs about as many steps as chunks. And no schedule passes 256 output tokens a prompt
over its prefill, 180 a second on the 27B at 1.42 s. The levers, each a rough gain:

- *A chunk's rows sharing a step with the running requests' verify rows,* one program a layer over both, so a layer's
  weights and Qwen3.6's staged experts are read once for both. The running requests then cost their rows alone, about
  0.85 ms a request of the width on the 27B, instead of a step of their own. The 27B's 7,680-token cells go to about 20
  ms and 142 a second at 8 requests, 21 ms and 153 at 32: TPOT met, output still missed. Qwen3.6's 8-request 7,680-token
  cells are then met up to `S` = 0.35 s. Little gain at 256 tokens, where a prompt is one chunk.
- *A faster 27B prefill.* With shared steps, the 7,680-token output cells need a first token near 1.0 s (185 and 205 a
  second), 30% under 1.42 s; milestone 9 measured 1.32 s on another card. The chunk is mostly its Gated DeltaNet layers,
  which the subroutine-form kernel work is changing; its effect on the chunk is not measured.
- *More Qwen3.6 requests running,* memory moved off its experts, and staging only the experts not resident (128 a layer,
  not 156, a step of about 0.28 s): all 32 running with shared steps give about 126 ms and 235 a second at 256 tokens,
  output met and TPOT still 7% over.

So the 27B's eight cells are met by estimate with shared steps and a first token near 1.0 s at 7,680 tokens, and the
prefill is the larger gap. Qwen3.6's 8-request cells turn on a step nobody has measured, its 32-request 7,680-token
cells are met because requests past the memory wait rather than prefill, and its 32-request TPOT at 256 tokens misses
with every lever.

**A chunk's rows sharing a step with verify rows** are in scope, after the scheduler: the 27B needs them at 7,680
tokens, and Qwen3.6 needs them there if `S` is above 0.2 s. They add programs, one per chunk width and batch width, and
change nothing below them: the request memory, the one-page tables and the state blocks already serve rows of several
requests in one step.

**What stays out:** prefix reuse, preemption, moving a waiting request's region to host memory, and more than one image
a prompt.

**Gates,** each on the recipe's card: one request through a region gives today's tokens and log-probabilities, bit for
bit, and today's memory at rest, also in a region that held another request's state; an admit-and-retire sequence
returns device memory to its baseline; the full window still serves at concurrency one; and the single-request cells do
not move. A batched step runs other kernels than the solo run, with another order of reduction, so a batch is held to
agreement, not identity: teacher-forced on its solo run's tokens, each request's log-probabilities within a bound, and a
generated token differs only where the solo run's top two are within that bound. The batches mix prompt lengths, so a
short request runs beside a long one, which the bar's uniform cells never do. The bound is set by the owner from
milestone 21's measurement of how far a batched step parts from the solo run, before milestones 21, 22 and 24 gate on
it: 0.01 nats at the median and 0.1 at the 99th percentile was proposed, and may be too tight, since native against the
plugin on the 27B parts by 0.002 at the median and 0.54 at the 99th.

## Native HTTP launcher

`emmy serve MODEL --runner generate --native` prepares the artifact in a fresh temporary directory and executes a
prebuilt `emmy-server`. Preparation uses the checkpoint's weights in the model dtype, or coded for a quantized
checkpoint, at the requested revision, with the existing golden and strict compiler-evidence controls. `--native-pack
DIR` reuses an already prepared serving bundle; its recorded model, revision, and context must match. `--export DIR`
prepares the bundle into a new directory and exits without serving, which is how a recipe's native lane bakes its
image ([emmy-native](../../../docker/emmy-native/ARCHITECTURE.md)); `emmy deploy local --engine native` then serves that
image's pack with no compile. A bundle that
answers images also holds the checkpoint's image processor config, its largest image bounded by the tower's widest
program. Preparation-only
evidence flags are rejected when reusing a bundle.

Native options are `--host`, `--port`, `--revision`, `--max-model-len`, `--page-tokens`, `--dtype`,
`--kv-cache-dtype` (`auto` or `fp8`), `--limit-mm-per-prompt` (vLLM's spelling; at most one image and no video, and
a preparation option like the dtypes), `--speculative-config` (an MTP head's draft count), and `--native-pack`, plus
the existing Emmy preparation, dry-run, and benchmark controls. Context defaults to the checkpoint's window, up to
262,144 tokens, and a reused pack serves its own; the page size defaults to one page spanning it and, like the dtypes,
the draft count and the compiler evidence flags, applies to preparation, not to a reused pack. `--native`
requires `--runner generate`, rejects `--stock`, and rejects unsupported engine arguments. vLLM forwarding stays
unchanged without `--native`. Dry-run prints preparation settings and the native command without downloading,
compiling, or starting a process.

`--max-num-seqs`, `--gpu-memory-utilization` and `--kv-cache-memory-bytes` pass to the server ("The scheduler", above).
Above one request the prepared pack holds the batched steps at 8 and 16, verify steps when it drafts. `--bench` uses the
existing vLLM benchmark client, its concurrency `--max-num-seqs` by default; a higher one measures overload and receives
busy responses. The client is an optional dependency; normal native serving does not import vLLM. Install the matching
binaries from `make native-dist` before launching. See the [HTTP adapter
contract](../../../crates/emmy-server/ARCHITECTURE.md) for API fields, cancellation, readiness, and tests.
