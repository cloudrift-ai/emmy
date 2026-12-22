# Qwen4-35B-A3B FP8 on one RTX 5090

`Qwen/Qwen4-35B-A3B-FP8` (revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`) served text-only by stock vLLM on one
NVIDIA GeForce RTX 5090 (sm_120, 32 GB), with 9.5 GiB of experts in host memory. It works, at about a quarter of the
single-request speed of `recipes/Qwen4-35B-A3B-NVFP4`. Prefer that recipe on this card unless the FP8 weights are
required. Measured 2026-12-16 at repository revision `384e8b60c`, driver 580.159.03; the raw run is
`experiments/Qwen4-35B-A3B-FP8/serving/results_rtx5090x1.tar.gz`, and the experiment report has every row.

## Deployment

| Item | Value |
| --- | --- |
| Image | `vllm/vllm-openai@sha256:dcf6956985060928409ca5a818d8de1a0e40a3c907231ed7ebab1806f15e31e2` (nightly of 2026-12-15) |
| Shape | one GPU, text only, context 262,144, 4 concurrent requests |
| In host memory | 9.5 GiB of experts, pinned; the GPU reads the routed ones over PCIe |
| On disk | the 19.1 GiB n-gram table, read as needed |
| Key/value pool | 342,955 tokens |
| Full-context latency | 141 s (`full_context_latency_s`), against the 290 s a deployed request has |

## Performance

Client on the host:

| Workload | FP8 | NVFP4 recipe |
| --- | ---: | ---: |
| One request, mt-bench questions | 59 output tok/s | 253 output tok/s |
| Four requests, mt-bench questions | 79 output tok/s | 599 output tok/s |
| First token, new 32K prompt of book text | 14 s | 6 s |
| First token, new 235K prompt of book text | 90 s | 29 s |

Random prompts, 4,096 tokens in and out, from the archived run: 58 to 59 output tok/s at concurrency 1 (median TTFT 1.3
to 2.3 s, TPOT 16.6 to 16.8 ms) and 91 at 4, with no failed request. PCIe is the limit: each token reads about 300 MB of
experts from host memory.

The full-context lane sent three requests of 261,632 prompt tokens and 512 generated tokens: 140.43, 137.99 and
135.47 s.

## Validated

- Short answers, reasoning in its own response field, and two structured tool calls from one request.
- Three codes hidden in book text were found at every length up to 235K tokens.
- GSM8K, first 400 questions, 5-shot chat with thinking off: 0.953, against 0.963 for the NVFP4
  checkpoint, a difference of 4 questions and within noise.

## Emmy

Ineligible in this checkout, so the recipe carries `emmy-blocked`. The card passes the first gate. The second fails:
the Transformers version this repository pins (5.19) does not know the `qwen4_moe` architecture, so the model cannot
be traced. With Transformers 5.27.1 in a separate environment, the same 12 programs trace and lower for sm_120 as for
the NVFP4 checkpoint, with the experts in their stored FP8 layout. Emmy did not serve this checkpoint; the report of
the NVFP4 recipe records a test that served that one and what remains blocked. No golden is committed.

## Reproduce

```bash
emmy deploy ssh --recipe recipes/Qwen4-35B-A3B-FP8 --ssh USER@HOST:PORT
emmy bench experiments/Qwen4-35B-A3B-FP8/serving --ssh USER@HOST:PORT     # the full grid, about 70 minutes
```

## Limits

- **Host.** It needs about 16 GiB of free RAM, and its speed depends on the PCIe link, which is 5.0 x8 here.
- **Image.** It is a nightly build. Official support arrives in vLLM 0.36.0, which was not released at the time.
- **Driver.** The image asks for a CUDA 13.2 driver and the host has 13.0. The recipe turns that check off with
  `NVIDIA_DISABLE_REQUIRE`. Text serving works this way.
- **Images are untested.** vLLM documents a 595 or newer driver for the vision encoder, so the recipe does not load it.
- One run per row on one host with 23.5 GiB of RAM.
