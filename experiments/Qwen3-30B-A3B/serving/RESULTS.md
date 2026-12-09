# Qwen3-30B-A3B serving

The question: what does stock vLLM serve on one card for `Qwen/Qwen3-30B-A3B` at its native context, and which
concurrency should the recipe pin? The protocol is the consumer onboarding matrix plus the full-context latency lane
(`recipe.yaml`): random-token prompts, seed 0, temperature 0, EOS ignored, no prefix-cache reuse, two warm-ups.

## 1 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition

Run `20261130T231033Z`, 2026-11-30, all 6 rows `succeeded`, no failed request. Archive: `results_pro6000x1.tar.gz`,
root member `2026-11-30_23-10-33/`, one `*.experiment.yaml`, `*.benchmark.log` and `*.server.log` per row.

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-30B-A3B@ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, BF16 |
| GPU | 1 x RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB, driver 580.159.03 |
| Host | Ubuntu 24.04.1, kernel 6.8.0-134, 7 vCPU (Ryzen 9 9950X), 70 GiB RAM, Docker 29.6.1 |
| Engine | vLLM 0.32.0, `vllm/vllm-openai:v0.32.0`, FlashAttention, FlashInfer CUTLASS MoE backend |
| Serving shape | TP1, context 40,960, `gpu_memory_utilization` 0.9, qwen3 reasoning parser, hermes tool parser |
| Memory | weights 56.88 GiB; key/value pool 27.5 GiB = 300,320 tokens, 7.33 full-context requests |

| Input / output tokens | Concurrency | Requests | Output tok/s | Median TTFT | P99 TTFT | Median TPOT | P99 TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 / 4,096 | 1 | 8 x 3 repeats | 148.3-148.4 | 145-147 ms | 148-160 ms | 6.70-6.71 ms | 6.71 ms |
| 4,096 / 4,096 | 4 | 32 | 339.0 | 462 ms | 547 ms | 11.63 ms | 12.82 ms |
| 4,096 / 4,096 | 8 | 64 | 543.0 | 779 ms | 1,045 ms | 14.80 ms | 16.12 ms |
| 8,192 / 256 | 4 | 20 | 242.1 | 917 ms | 1,222 ms | 12.70 ms | 16.50 ms |
| 256 / 256 | 64 | 320 | 2,102.6 | 310 ms | 480 ms | 29.63 ms | 31.24 ms |

The three single-stream repeats agree to 0.1 tok/s, so that row is a stable reference. The other rows ran once and
are exploratory points. TTFT above concurrency 1 is end-to-end and includes admission, not prefill alone.

Full-context latency lane: three non-streaming requests, one at a time, 40,448 prompt tokens and 512 generated
tokens each, took 7.74 s, 7.75 s and 7.77 s. The slowest rounds up to 8 s, far inside the 290 s a deployed request
has, so the native context stands and no smaller context was tried.

Conclusion. Throughput grows from 148 to 543 output tok/s between 1 and 8 streams of long generations while each
stream keeps about 68 tok/s, and the pool holds 7.3 full-window requests, so the recipe pins 8 concurrent requests.
The 64-stream row shows the card saturates short turns near 2,100 output tok/s at 34 tok/s per stream; it needs the
admission limit raised to 64 and is not the pinned shape.

Limitations. Stock vLLM only: no Emmy lane ran, so this is not a comparison. One run per multi-stream row. Eight
requests that each fill the whole window exceed the pool (7.33), so the eighth would wait or be preempted; the
measured 8-stream row used 8,192 tokens per request. The benchmark ran on the node itself (`emmy bench --local`),
client and server sharing 7 vCPUs.

Reproduce the selected lane:

```bash
emmy bench experiments/Qwen3-30B-A3B/serving --filter benchmark.max_concurrency=8
```
