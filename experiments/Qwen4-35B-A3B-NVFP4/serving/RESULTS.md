# Qwen4-35B-A3B NVFP4 serving on one RTX 5090

Stock vLLM serving of `nvidia/Qwen4-35B-A3B-NVFP4` on one RTX 5090. The question: does the model fit the card with
every expert on it, and is the remaining memory better spent on multi-token prediction (MTP) or on context? The recipe
this experiment qualifies is `recipes/Qwen4-35B-A3B-NVFP4`.

## NVIDIA GeForce RTX 5090 x1

Run started 2026-12-16T02:54:52Z at repository revision `384e8b60c`: one RTX 5090 (sm_120, 32,607 MiB, driver
580.159.03, PCIe 5.0 x8), Ryzen 7 9700X with 3 CPUs visible, 23.5 GiB of RAM, no swap, Ubuntu 24.04.1. Image
`vllm/vllm-openai@sha256:dcf69569…` (nightly of 2026-12-15, vLLM 0.35.0rc1.dev1031). Archive
`results_rtx5090x1.tar.gz`, root member `2026-12-16_02-54-52/`. All 16 rows succeeded, with no failed request.

### Protocol

Every row serves revision `8e5a3e90` text-only and redeploys the engine. Prompts are random tokens, temperature 0,
ignored EOS, seed 0, two warm-up requests, one repeat unless stated, client on the same host. The primary lane is the
recipe: MTP with three draft tokens, context 262,144, cap 16. The comparison lane has no MTP and twice the context.

Random prompts distort two results on this model, in opposite directions:

- **MTP looks faster than it is.** The model falls into repetitive output that is easy to predict: 71 to 79% of draft
  tokens are accepted on the single-stream row, against 42% on real questions.
- **Prefill looks slower than it is.** Nearly every random token pair needs a new row of the n-gram table from disk.

Real questions and book text were therefore measured separately (below).

### Throughput

| Prompt / output | Concurrency | Prompts | Lane | Output tok/s | Median TTFT | P99 TTFT | Median TPOT |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 / 4,096 | 1 | 8, three repeats | MTP | 347, 386, 379 | 1.12, 0.81, 0.87 s | 1.15 s | 2.1 to 2.5 ms |
| | | | no MTP | 179, 181, 181 | 1.07, 0.77, 0.81 s | 1.12 s | 5.3 ms |
| 4,096 / 4,096 | 4 | 32 | MTP | 942 | 0.96 s | 3.45 s | 3.7 ms |
| | | | no MTP | 569 | 2.14 s | 3.89 s | 6.4 ms |
| 4,096 / 4,096 | 8 | 64 | MTP | 1,395 | 0.89 s | 7.65 s | 4.9 ms |
| | | | no MTP | 935 | 2.46 s | 7.46 s | 7.8 ms |
| 8,192 / 256 | 4 | 20 | MTP | 140 | 1.90 s | 6.83 s | 18.4 ms |
| | | | no MTP | 135 | 3.85 s | 6.56 s | 13.7 ms |
| 1,000 / 1,000 | 16 | 80 | MTP | 1,348 | 5.26 s | 8.90 s | 5.5 ms |
| | | | no MTP | 1,289 | 1.98 s | 3.90 s | 10.3 ms |
| 256 / 256 | 64 (cap 64) | 320 | MTP | 1,063 | 13.68 s | 15.08 s | 5.7 ms |
| | | | no MTP | 1,781 | 2.33 s | 9.03 s | 20.9 ms |
| 32,768 / 64 | 1 | 4 | MTP | | 7.81 s | 8.42 s | 3.8 ms |
| 131,072 / 64 | 1 | 3 | MTP | | 11.65 s | 15.54 s | 4.0 ms |

MTP wins up to eight requests. At 16 the two lanes match on throughput, and the MTP lane's first token is later: its
cache holds 429,126 tokens against 960,854, so requests queue. At 64 the lane without MTP is 1.7 times faster.

### Full-context latency

Three non-streaming requests, one at a time with no warm-up, 512 generated tokens each, under a 290 s timeout.

| Lane | Prompt | Requests | Slowest, rounded up |
| --- | ---: | --- | ---: |
| MTP, context 262,144 | 261,632 | 54.68, 42.37, 43.09 s | 55 s |
| no MTP, context 524,288 | 523,776 | 123.85, 95.84, 80.55 s | 124 s |

The first request is the slowest because the host has cached the least of the n-gram table. No context was rejected
by the 290 s rule.

### Fit

| Configuration | Key/value pool | Outcome |
| --- | --- | --- |
| no MTP, context 1,048,576 | 5.62 GiB available, 6.04 needed | does not start; engine estimates 975,744 at most |
| MTP, context 524,288 | 3.16 GiB available, 3.61 needed | does not start; engine estimates 452,608 at most |
| no MTP, context 524,288 | 960,854 tokens | serves: the comparison lane |
| MTP, context 262,144 | 429,126 tokens | serves: the recipe |

### Checks outside the harness

Run on the recipe's configuration; they are not in the archive.

- **Real questions** (mt-bench): 253 output tok/s at concurrency 1 (median TPOT 3.5 ms, 42% of drafts accepted) and 599
  at 4. An earlier deployment without MTP gave 180 and 527.
- **Book text**: novels with three codes hidden in each prompt, first with text not sent before, then the same prompt
  again. All codes were found in all 20 requests, including four 8K prompts at once.

| Prompt tokens | First token, new text | Same prompt again |
| ---: | ---: | ---: |
| 7.8K, 9.1K | 1.7, 1.9 s | 0.4, 0.5 s |
| 31K, 32K | 5.9, 6.3 s | 1.6, 1.6 s |
| 116K, 118K | 17.5, 15.5 s | 6.1, 6.3 s |
| 235K, 235K | 28.7, 28.4 s | 23.4, 13.9 s |

  Prefix caching is off, so the gain on the second pass comes from n-gram rows the host already read from disk.
- **Accuracy**: GSM8K, 5-shot chat, thinking off, temperature 0, 512-token limit: 0.945 on all 1,319 questions and
  0.963 on the first 400, the subset the FP8 checkpoint was scored on (0.953).
- **Capabilities**: a correct short answer, reasoning in its own field, and two structured tool calls from one request.

### Limits

One run per row and one host. Prefill depends on the disk and on how much RAM is free to cache the n-gram table.
