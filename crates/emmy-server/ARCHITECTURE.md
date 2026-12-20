# Native text server

`emmy-server` is a thin Axum adapter over `emmy-runtime`. One dedicated thread loads and owns the CUDA generator,
checkpoint tokenizer, and template. HTTP tasks only validate JSON, acquire admission, and transport bounded output.
The runtime has no HTTP dependency. Python prepares artifacts and launches the executable; it does not execute model
operations during requests. vLLM remains the default serving engine.

## Frontend and text reuse

The selected adapter uses Axum 0.8, Hugging Face tokenizers 0.22, and MiniJinja 2 with Python-method compatibility.
The full Dynamo frontend owns distributed discovery and execution services. Its standalone frontend crates separate
protocol, renderer, and tokenizer components, but their demonstration handler does not supply local GPU ownership,
admission, or cancellation. async-openai supplies client types rather than these server behaviors. A narrow Serde
request type also rejects unsupported options instead of accepting a larger protocol whose semantics are absent.

Direct tokenizers and MiniJinja reuse the underlying text mechanisms without the standalone frontend's additional model
parsers, hub clients, caches, and protocol families. The selected server resolved 155 unique dependency-tree entries and
produced an approximately 11 MiB release executable on Linux x86-64 before images; with the image decoders (`image`),
`base64` and an HTTP client for image URLs (`ureq`, rustls) it resolves 186 normal-dependency entries and the executable
is about 15 MiB; the first local release build took 10.4 seconds with an already populated dependency cache. This is not
a clean-build timing or a measured comparison with Dynamo. The dependency scope, rather than an unmeasured build-speed
claim, determines the choice. See the [recorded reuse
investigation](../../experiments/Qwen3-0.6B/native_baseline/INVESTIGATION.md).

Preparation bundles `tokenizer.json` and the checkpoint's actual `chat_template.jinja`. MiniJinja renders it with
`enable_thinking=false` and `add_generation_prompt=true`; no hand-written Qwen prompt format or fallback tokenizer
exists. Checkpoint tests compare rendered text and token IDs against Transformers for multilingual input, whitespace,
special tokens, and multi-turn assistant history. Incremental decoding retains incomplete Unicode bytes. Final decode
flushes incomplete output consistently with the checkpoint decoder, including genuine replacement characters.
The text module owns each response's incremental decoder, token count, EOS and stop handling, and final flush. The
worker validates the prepared prompt's context budget, starts generation, and drives GPU steps and bounded output.

## API contract

The handler validates and admits requests, submits worker jobs, and waits for prompt preparation. A completion owns
the response metadata and formats either SSE events or collected JSON; the streaming body owns the output receiver.

The API exposes `/health`, `/v1/models`, `/v1/completions`, and `/v1/chat/completions`. Completions accept one text
prompt; chat accepts system, user, and assistant messages, their content text or OpenAI parts, text and, for a pack that
answers images, one image ("Images", below). Requests select the exact served model ID. Streaming uses SSE with a final
`[DONE]`; non-streaming returns the corresponding completion object. Output limits default to 128 tokens, temperature to
zero, top-p to one, and seed to zero. Seeds are unsigned 64-bit integers. Prompt plus output budget must fit the
configured context (`--max-model-len`, the pack's context by default); the server rejects overflow instead of silently
truncating. A request body may hold 64 MiB, room for a prompt of the whole 262,144-token window.

A pack with a drafter generates several tokens in a verify step at temperature zero; the output budget takes the
leading ones, and `--no-draft` serves the same pack one token a step.

Stop accepts up to four nonempty strings, each at most 256 UTF-8 bytes. The decoder retains any suffix that could
complete a stop string, so stops split across tokens never leak into output. Usage counts actual token IDs, including
EOS or tokens consumed to complete a stop. Finish reasons are `stop` and `length`; zero output budget yields `length`.
Streaming usage is emitted when `stream_options.include_usage` is true. Neutral benchmark-client fields
`repetition_penalty=1` and `logprobs=null` are accepted; non-neutral values and all unknown fields are rejected. The
benchmark client may select `ignore_eos=true` for fixed output lengths; output/context limits and stop strings still
apply. Tools, video, more than one image, batching, log probabilities, and additional sampling controls are outside this
API subset.

## Images

A pack whose key names a vision tower answers a chat message's image part (`{"type": "image_url", "image_url": {"url":
...}}`, beside text parts), one image per request: a base64 `data:` URL or an http(s) URL, PNG, JPEG or WebP, read in
the worker thread (`vision.rs`). The checkpoint's processor config, which preparation bundles as
`preprocessor_config.json` with its largest image bounded by the tower's widest program, sets the rules, and vLLM's
processor is the reference for each: a transparent pixel lands on white; the image is resized (Catmull-Rom, the bicubic
filter transformers' resize uses) to the nearest height and width on whole merge blocks inside the pixel bounds
(transformers' `smart_resize`, Python's rounding); every channel normalized as `(value - mean) / std` over raw 0-255
values in FP32, transformers' fused rescale, then rounded to BF16; and the patches cut in merge-block order, each frame
of a patch the same pixels. Beside the patch rows the adapter writes the tower's grid-derived inputs, padded to the
narrowest width that holds the image: each patch's four position-grid corners and their weights in BF16 (vLLM's tower
interpolation, its FP32 fractions over a grid scaled to span the table), its rotary row and column, and the patch count.
The chat template renders the image placeholder; the adapter grows it into one image token per merged patch and gives
every prompt token its M-RoPE position as vLLM numbers them, text tokens in order, an image's tokens at its start plus
their merged row and column, the text after it from past the image's widest side. A pack with no tower refuses an image.
The worker logs each image's processing and tower time. Unit tests hold `smart_resize` to transformers' answers, the
patch order, the interpolation and the positions to hand cases; on the two probe images of the plan's milestones and a
resized transparent one, the token IDs, patch rows (bit for bit), corners, rotary rows and M-RoPE positions equal
transformers' processor's.

## Admission, scheduling, cancellation, and failures

`--max-num-seqs` (one by default) owned semaphore permits bound the accepted requests; one travels with each worker job,
and a request above them receives HTTP 429. The worker thread is the scheduler of the [native
design](../../emmy/serving/native/ARCHITECTURE.md) ("Concurrent requests"). A thread of its own prepares each arrived
prompt in arrival order and reports it started, so a slow preparation, an image URL's download (30 s at most), holds
back only the requests after it, never a running one. The scheduler admits waiting requests in arrival order while the
request memory holds the oldest one's region, so a request never passes an older one; a request leaves the queue only
once admitted. Each turn it runs the oldest running request's own step (a prefill chunk, a step of a prompt with an
image, or a step whose verify reach no longer fits the request's region), or one batched turn of every other running
request, batched verify steps where the pack drafts, alternating while both wait. At one request this is the single
request's chunks, then its decode or verify steps.

The request memory is one region of the whole context at `--max-num-seqs 1`, today's footprint, and
`--kv-cache-memory-bytes` is refused there. Above one it is what `--gpu-memory-utilization` (0.9 by default) of the
device leaves after the programs load, the fraction this instance's own (other processes' memory is not counted), or
`--kv-cache-memory-bytes`, both vLLM's flags with vLLM's meaning; the server refuses to start if that cannot hold the
window and one request's state blocks.

The output channel holds eight events. A request whose channel is full holds its next outputs and sits out the turns
until its client reads, so a slow client stops its own GPU work, not the others'. Dropping either a streaming body or a
non-streaming handler closes the receiver. The worker checks that signal before each turn: a cancelled request is
retired, its region freed, and only then is its admission released. A finished request's region is freed at once, and
its admission when its last outputs are sent. No unbounded request queue or background drain defeats backpressure.

The generator synchronizes each step at its CPU observation boundary. Execution or decoding failures make readiness
false, release device state while admission is still held, report an error, and retire the execution thread. There is
no automatic retry or context recreation. A failed or panicking worker requires process restart. Invalid requests
fail before GPU submission and do not retire a healthy runtime.

A failure ends every running and waiting request with the same error, each sent once its channel has room, so a
client that does not read holds back no other's.

Readiness remains false during load. SIGINT or SIGTERM makes it false, cancels active generation, drains HTTP tasks,
and joins the execution thread. A 30-second shutdown deadline retires the process if GPU completion or transport
cannot finish. This does not promise recovery from a hung GPU inside the same process.

## Build and validation

`make native-dist` packages `emmy-server` and `emmy-runtime-worker` from the same locked workspace build in one
platform-specific archive named with the source revision. Install both in the launcher's PATH. Server startup never
invokes Cargo. A compatible NVIDIA driver is required; a prepared artifact needs neither Python nor ptxas on PATH.

Cargo tests cover HTTP validation, SSE, usage, failure visibility, admission, bounded output, disconnect behavior, and
the scheduler's choice of turn. The GPU tests of batched steps (`tests/serving/native/test_batch_gpu.py`) also run the
real server on tiny surrogates at 8 and 32 requests ("Concurrent requests" in the native design records what they
check).
Opt-in Python tests accept `--native-checkpoint` for tokenizer/template parity and `--native-artifact` for HTTP GPU
qualification. The latter starts the real server with Python and ptxas absent from PATH and checks seeded replay,
streaming parity, stop strings, limits, busy responses, cancellation recovery, and clean shutdown. These functionality
checks establish neither a serving speedup nor production throughput.
