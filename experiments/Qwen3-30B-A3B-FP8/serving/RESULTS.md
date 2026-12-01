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

Limitations. Stock vLLM only: no Emmy lane ran. One run per multi-stream row. The benchmark ran on the node itself
(`emmy bench --local`), client and server sharing 7 vCPUs. The key/value cache stayed BF16; an FP8 cache was not
tried.

Reproduce the selected lane:

```bash
emmy bench experiments/Qwen3-30B-A3B-FP8/serving --filter benchmark.max_concurrency=8
```
