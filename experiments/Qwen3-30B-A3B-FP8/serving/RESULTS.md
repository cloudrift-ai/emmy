# Qwen3-30B-A3B-FP8 serving

The question: what does stock vLLM serve on one card for `Qwen/Qwen3-30B-A3B-FP8` at its native context, and which
concurrency should the recipe pin? The protocol is the consumer onboarding matrix plus the full-context latency lane
(`recipe.yaml`): random-token prompts, seed 0, temperature 0, EOS ignored, no prefix-cache reuse, two warm-ups.

## 1 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition

Run `20261201T052314Z`, 2026-12-01, all 6 rows `succeeded`, no failed request. Archive: `results_pro6000x1.tar.gz`,
root member `2026-12-01_05-23-14/`, one `*.experiment.yaml`, `*.benchmark.log` and `*.server.log` per row.

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-30B-A3B-FP8@d206ba732169f29bb77fbf80fc2c4b81d4d30782`, FP8 e4m3 weights, dynamic activations |
| GPU | 1 x RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB, driver 580.159.03 |
| Host | Ubuntu 24.04.1, kernel 6.8.0-134, 7 vCPU (Ryzen 9 9950X), 70 GiB RAM, Docker 29.6.1 |
| Engine | vLLM 0.32.0, `vllm/vllm-openai:v0.32.0`, FlashAttention, DeepGEMM FP8 MoE backend |
| Serving shape | TP1, context 40,960, `gpu_memory_utilization` 0.9, qwen3 reasoning parser, hermes tool parser |
| Memory | weights 29.28 GiB; BF16 key/value pool 55.05 GiB = 601,264 tokens, 14.68 full-context requests |

| Input / output tokens | Concurrency | Requests | Output tok/s | Median TTFT | P99 TTFT | Median TPOT | P99 TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 / 4,096 | 1 | 8 x 3 repeats | 170.8-171.2 | 106-109 ms | 109-111 ms | 5.82-5.83 ms | 5.82-5.83 ms |
| 4,096 / 4,096 | 4 | 32 | 399.5 | 354 ms | 408 ms | 9.94 ms | 10.28 ms |
| 4,096 / 4,096 | 8 | 64 | 625.8 | 586 ms | 802 ms | 12.87 ms | 13.25 ms |
| 8,192 / 256 | 4 | 20 | 283.8 | 731 ms | 966 ms | 11.15 ms | 13.63 ms |
| 256 / 256 | 64 | 320 | 2,963.1 | 210 ms | 346 ms | 20.92 ms | 22.07 ms |

The three single-stream repeats agree to 0.5 tok/s, so that row is a stable reference. The other rows ran once and
are exploratory points. TTFT above concurrency 1 is end-to-end and includes admission, not prefill alone.

Full-context latency lane: three non-streaming requests, one at a time, 40,448 prompt tokens and 512 generated
tokens each, took 7.10 s, 7.14 s and 7.17 s. The slowest rounds up to 8 s, far inside the 290 s a deployed request
has, so the native context stands and no smaller context was tried.

Conclusion. Throughput grows from 171 to 626 output tok/s between 1 and 8 streams of long generations while each
stream keeps about 78 tok/s, and the pool holds 14.7 full-window requests, so the recipe pins 8 concurrent requests,
the same shape as the BF16 recipe. The 64-stream row saturates short turns near 2,960 output tok/s at 48 tok/s per
stream; it needs the admission limit raised to 64 and is not the pinned shape.

Against the BF16 checkpoint on the same card and protocol (`experiments/Qwen3-30B-A3B/serving`, one run each, so
directional above concurrency 1): 171 against 148 output tok/s at one stream, 626 against 543 at eight, 2,963
against 2,103 at 64 short turns, and twice the key/value pool. No accuracy comparison between the two was run.

Limitations. Stock vLLM only: no Emmy lane ran on this card. One run per multi-stream row. The benchmark ran on the
node itself (`emmy bench --local`), client and server sharing 7 vCPUs. The key/value cache stayed BF16; an FP8 cache was not
tried.

Reproduce the selected lane:

```bash
emmy bench experiments/Qwen3-30B-A3B-FP8/serving --filter benchmark.max_concurrency=8
```

## 1 x NVIDIA GeForce RTX 5090

The question here: can the card serve the checkpoint at all with part of the experts in host memory, and how fast?

Run `20261201T230338Z`, 2026-12-01, 3 rows `succeeded`, the full-context row `failed`. Archive:
`results_rtx5090x1.tar.gz`, root member `2026-12-01_23-03-38/`, one `*.experiment.yaml`, `*.benchmark.log` and
`*.server.log` per row.

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-30B-A3B-FP8@d206ba732169f29bb77fbf80fc2c4b81d4d30782` |
| GPU | 1 x RTX 5090, 32,607 MiB, driver 580.159.03 |
| Host | Ubuntu 24.04.1, kernel 6.8.0-134, 3 vCPU, 23 GiB RAM, Docker 29.6.1 |
| Engine | vLLM 0.25.1 + Emmy plugin, image `emmy-local/vllm-emmy:0.25.1-995e30b33`, built on the node, unpublished |
| Serving shape | context 40,960, 1 request at a time, 64 of 128 experts per layer on the card, 64-token prefill steps, decode width 4 |
| Memory | 14.1 GiB on the card after load; key/value pool 11.83 GiB = 129,184 tokens, 3.15 full-context requests |

| Input / output tokens | Requests | Output tok/s | Median TTFT | P99 TTFT | Median TPOT | P99 TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 / 256 | 10 | 37.4 | 2.99 s | 3.14 s | 14.60 ms | 23.55 ms |
| 4,096 / 1,024 | 4 | 19.3 | 43.9 s | 46.5 s | 9.84 ms | 13.89 ms |
| 8,192 / 256 | 4 | 3.0 | 83.8 s | 92.8 s | 10.40 ms | 10.69 ms |

Full-context latency lane: failed. The first request of 40,448 prompt tokens ran past the 290 s limit. At the
measured prefill rate it needs about 7 minutes. Half the window (20,480) would take about 3.6 minutes by the same
rate; that was not run.

Conclusion. The card serves the checkpoint with half the experts paged. Decode is about 100 tok/s on a long
generation and 68 tok/s on short turns, against 171 tok/s for stock vLLM on the PRO 6000. Prefill is 86 to 98 prompt
tokens per second at every prompt length, which makes TTFT the whole cost of a long prompt and rules out the native
window. The golden's 64-row layer programs total under 0.1 ms per layer, about 5 ms for 48 layers, while a 64-token
step takes about 0.65 s, so kernel time is not the cause. The likely cause is expert paging: 64 tokens with 8
experts each can route to more experts than the 64 on the card in every layer. No profile was taken, so this is a
reading of the numbers, not a measurement.

Stock vLLM 0.32.0 on the same node, before the Emmy lane. It has weight offload, and none of three settings served:

| Setting | Result |
| --- | --- |
| `--cpu-offload-gb 15 --cpu-offload-params experts` | Host out-of-memory kill at about 20.6 GiB of shared memory |
| `--cpu-offload-gb 10 --cpu-offload-params experts.w2_weight` | 29.28 GiB still on the card; key/value budget -1.9 GiB; start refused |
| `--offload-backend prefetch --offload-group-size 2 --offload-num-in-group 1 --offload-params experts` | Host out-of-memory kill at about 20.9 GiB of shared memory |

These are failures of this 23 GiB host, not proof that stock offload cannot work with more RAM.

Limitations. One run, one request at a time, 4 to 10 requests per row. Boot took 6 to 29 minutes per row with the
compiled programs already cached. The host has 23 GiB of RAM, with about 2 GiB free while serving. The server ran
without the reasoning and tool parsers, and those probes were not run. The golden's expert rows time unpaged weights.
vLLM here is 0.25.1, not the 0.32.0 of the PRO 6000 rows, so the two cards' numbers are directional.

```bash
emmy bench experiments/Qwen3-30B-A3B-FP8/serving --filter 'deploy.gpu=*5090*'
```
