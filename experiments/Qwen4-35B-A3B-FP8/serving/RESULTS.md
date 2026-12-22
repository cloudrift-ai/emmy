# Qwen4-35B-A3B FP8 serving on one RTX 5090

Stock vLLM serving of `Qwen/Qwen4-35B-A3B-FP8` on one RTX 5090. The weights do not fit the card. The question: how fast
is the model with part of its experts in host memory? The recipe this experiment qualifies is
`recipes/Qwen4-35B-A3B-FP8`.

## NVIDIA GeForce RTX 5090 x1

Run started 2026-12-16T04:27:14Z at repository revision `384e8b60c`: one RTX 5090 (sm_120, 32,607 MiB, driver
580.159.03, PCIe 5.0 x8), Ryzen 7 9700X with 3 CPUs visible, 23.5 GiB of RAM, no swap, Ubuntu 24.04.1. Image
`vllm/vllm-openai@sha256:dcf69569…` (nightly of 2026-12-15, vLLM 0.35.0rc1.dev1031). Archive
`results_rtx5090x1.tar.gz`, root member `2026-12-16_04-27-14/`. All 7 rows succeeded, with no failed request.

### Protocol

Every row serves revision `96ea0a85` text-only and redeploys the engine. Prompts are random tokens, temperature 0,
ignored EOS, seed 0, two warm-up requests, one repeat unless stated, client on the same host. Context 262,144, cap 4,
no multi-token prediction (MTP), 9.5 GiB of experts in pinned host memory. Random prompts make prefill look slower than
it is, because nearly every token pair needs a new row of the n-gram table from disk; book text was measured
separately (below).

### Throughput

| Prompt / output | Concurrency | Prompts | Output tok/s | Median TTFT | P99 TTFT | Median TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 / 4,096 | 1 | 3, three repeats | 57.8, 58.8, 58.5 | 2.27, 1.35, 2.11 s | 2.88 s | 16.6 to 16.8 ms |
| 4,096 / 4,096 | 4 | 12 | 90.9 | 5.97 s | 7.68 s | 41.5 ms |
| 8,192 / 256 | 4 | 20 | 40.1 | 7.64 s | 15.50 s | 71.5 ms |
| 1,000 / 1,000 | 4 | 20 | 91.3 | 2.21 s | 2.56 s | 41.3 ms |
| 32,768 / 64 | 1 | 4 | | 15.70 s | 16.24 s | 16.6 ms |
| 131,072 / 64 | 1 | 3 | | 59.60 s | 60.88 s | 16.8 ms |

Four requests give 1.6 times the throughput of one, at 2.5 times the time per token. The limit is PCIe: by the
checkpoint's sizes, each generated token reads about 300 MB of experts from host memory, and concurrent requests route
to different experts.

### Full-context latency

Three non-streaming requests of 261,632 prompt tokens and 512 generated tokens, one at a time with no warm-up, under a
290 s timeout: 140.43, 137.99 and 135.47 s. The recipe carries 141 s. No context was rejected by the 290 s rule.

### Fit and settings

Exploration before the run, one deployment each:

| Change | Result |
| --- | --- |
| 9 GiB offload requested | does not start at 262,144: 1.51 GiB of key/value cache available, 1.59 needed |
| **9.25 GiB requested (9.5 placed)** | serves: the recipe; 342,955 tokens of key/value cache |
| 10 GiB requested (10.25 placed) | serves; 457,273 tokens; 53 tok/s on one real question stream |
| 11 GiB, 8,192-token prefill chunk | no faster |
| 11.5 GiB, MTP | about 3% faster on real questions, so MTP stays off |

The recipe sets the Triton backend for the experts. vLLM's automatic choice on this card re-rounds the FP8 scales; an
open vLLM pull request (#73825) reports lower GSM8K accuracy from it. That comparison was not repeated here.

### Checks outside the harness

Run on the recipe's configuration; they are not in the archive.

- **Real questions** (mt-bench): 58.6 output tok/s at concurrency 1 (median TPOT 16.7 ms) and 79.0 at 4.
- **Book text**: novels with three codes hidden in each prompt, first with text not sent before, then the same prompt
  again. All codes were found in all 20 requests, including four 8K prompts at once.

| Prompt tokens | First token, new text | Same prompt again |
| ---: | ---: | ---: |
| 7.8K, 9.1K | 4.2, 4.3 s | 2.4, 2.9 s |
| 31K, 32K | 13.7, 14.2 s | 9.4, 9.7 s |
| 116K, 118K | 46.4, 46.3 s | 45.6, 46.1 s |
| 235K, 235K | 90.1, 88.1 s | 72.7, 83.5 s |

- **Accuracy**: GSM8K, first 400 questions, 5-shot chat, thinking off, temperature 0, 512-token limit: 0.953, against
  0.963 for the NVFP4 checkpoint on the same questions, a difference of 4 questions and within noise. A first
  attempt is discarded: the client's 600 s limit cut off 37 questions.
- **Capabilities**: a correct short answer, reasoning in its own field, and two structured tool calls from one request.

### Limits

One run per row and one host. More than four requests were tried only in exploration, where 16 shared about 100 tok/s.
The speed depends on the PCIe link, which is x8 here.
