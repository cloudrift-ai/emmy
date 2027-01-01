# Qwen4-35B-A3B NVFP4 on one RTX 5090

`nvidia/Qwen4-35B-A3B-NVFP4` (revision `8e5a3e908c39c939720386f56dccabdcc4da79d1`) served text-only by stock vLLM on one
NVIDIA GeForce RTX 5090 (sm_120, 32 GB). The model fits the card with every expert on it. Measured 2026-12-16 at
repository revision `384e8b60c`, driver 580.159.03; the raw run is
`experiments/Qwen4-35B-A3B-NVFP4/serving/results_rtx5090x1.tar.gz`, and the experiment report has every row.

## Deployment

| Item | Value |
| --- | --- |
| Image | `vllm/vllm-openai@sha256:dcf6956985060928409ca5a818d8de1a0e40a3c907231ed7ebab1806f15e31e2` (nightly of 2026-12-15) |
| Shape | one GPU, text only, context 262,144, 16 concurrent requests |
| Speculative decoding | multi-token prediction (MTP), three draft tokens |
| On the card | 22.1 GiB of text weights and 1.8 GiB for MTP |
| On disk | the 19.1 GiB n-gram table, read as needed |
| Key/value pool | 429,126 tokens |
| Full-context latency | 55 s (`full_context_latency_s`), against the 290 s a deployed request has |

## Performance

Real text, client on the host:

| Workload | Result |
| --- | ---: |
| One request, mt-bench questions | 253 output tok/s |
| Four requests, mt-bench questions | 599 output tok/s |
| First token, new 32K prompt | 6 s |
| First token, new 235K prompt | 29 s |

Random prompts, 4,096 tokens in and out, from the archived run: 347 to 386 output tok/s at concurrency 1 (median TTFT
0.8 to 1.1 s, TPOT 2.1 to 2.5 ms), 942 at 4 and 1,395 at 8, with no failed request. Random prompts overstate MTP on this
model, so plan with the real-text numbers.

The full-context lane sent three requests of 261,632 prompt tokens and 512 generated tokens: 54.68, 42.37 and 43.09 s.

## MTP or more context

The MTP layer takes memory the key/value cache could use. Without it the same card serves a 524,288 context (slowest
full-context request 124 s).

| | With MTP (recipe) | Without |
| --- | ---: | ---: |
| Context | 262,144 | 524,288 |
| One request, real questions | 253 tok/s | 180 tok/s |
| 8 requests, random prompts | 1,395 tok/s | 935 tok/s |
| 64 short requests, random prompts | 1,063 tok/s | 1,781 tok/s |

Remove `--speculative-config` and set the context to 524,288 for long context or many concurrent requests. The native
1,048,576 context does not fit: it needs 6.04 GiB of key/value cache and 5.62 GiB are available.

## Validated

- Short answers, reasoning in its own response field, and two structured tool calls from one request.
- Three codes hidden in book text were found at every length up to 235K tokens.
- GSM8K, 5-shot chat with thinking off: 0.945 on all 1,319 questions. On the first 400 questions, 0.963 against
  0.953 for the FP8 checkpoint, a difference of 4 questions and within noise.

## Emmy

Ineligible in this checkout, so the recipe carries `emmy-blocked`. The card passes the first gate. The second fails:
the Transformers version this repository pins (5.19) does not know the `qwen4_moe` architecture, so the model cannot
be traced. With Transformers 5.27.1 in a separate environment, 12 programs (experts, router and residual paths) trace
and lower for sm_120. That is the whole set Emmy compiles for this family: vLLM's own layers run the two attention types
and the n-gram layer, as they do for Qwen3.8-Flash-Next. The remaining blocker is the serving path. Emmy hosts those
layers from the 1Cat fork of vLLM, and this checkpoint needs upstream vLLM 0.35, whose layers pack their weights
differently and are called differently.

A test on this card on 2026-12-18, with those differences worked around outside the repository, had Emmy serve the
checkpoint from the nightly image: a plain answer, a reasoning answer, a tool call and a 29K-token prompt were all
right. With no measured schedule for the card it gave 41 tok/s for one user and 77 tok/s for four, against 180 tok/s
for stock vLLM without MTP on other prompts. MTP does not trace for this family. No golden is committed. To unblock
it: move Emmy's hosted layers to upstream vLLM 0.35 and Transformers 5.26 or later, support the image's Python 3.14,
then record a golden on the card.

A golden for this card is committed at `golden/rtx5090_sm120.json`, recorded on 2026-12-19 at the serving shape in
`serving-rtx5090.env`: 13 targets, 138 kernels and 100 measured rows in the standard lane, each target checked against
eager PyTorch and timed beside `torch.compile`. With it as the only evidence, under strict evidence, the same test
server gave 141 tok/s for one user (41 before), 83 tok/s for four, and 6.4 s to the first token of the 29K-token prompt
(65 s before). Nine targets are level with `torch.compile` or faster. Four are behind:

| Target | Emmy | `torch.compile` | Why |
| --- | --- | --- | --- |
| post, 512 rows (dynamic) | 761 us | 101 us | its tune ran out of host memory (23.5 GiB) three times |
| post, 1,024 rows | 235 us | 164 us | tuned once |
| query and key | 22 us | 7 us | upstream vLLM runs this step itself, so the program is not used on this image |
| expert and pre, 512 rows (dynamic) | 31.5 and 46 us | 27 and 42 us | close |

The rows are not promoted into the card's hardware golden, so the priors do not train on them, and there is no
fast-math lane. Four users gain little because the decode step is captured for one row only.

The expert-slots target (13 us, against 21 us for `torch.compile`) is recorded from a bench of two warm-ups and five
iterations. Eager PyTorch takes 23.5 ms on that twin, and the bench runs each peer backend once per batched launch, so
a bench of the default length passes its wall budget once the tuned kernels are fast enough to be batched by hundreds.

## Reproduce

```bash
emmy deploy ssh --recipe recipes/Qwen4-35B-A3B-NVFP4 --ssh USER@HOST:PORT
emmy bench experiments/Qwen4-35B-A3B-NVFP4/serving --ssh USER@HOST:PORT     # the full grid, about 95 minutes
```

## Limits

- **Image.** It is a nightly build. Official support arrives in vLLM 0.36.0, which was not released at the time.
- **Driver.** The image asks for a CUDA 13.2 driver and the host has 13.0. The recipe turns that check off with
  `NVIDIA_DISABLE_REQUIRE`. Text serving works this way.
- **Images are untested.** vLLM documents a 595 or newer driver for the vision encoder, so the recipe does not load it.
- **Disk.** Prefill of new text depends on disk speed and on RAM free for caching the n-gram table.
- One run per row on one host with 23.5 GiB of RAM.
