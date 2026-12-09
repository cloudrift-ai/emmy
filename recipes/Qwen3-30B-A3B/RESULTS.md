# Qwen3-30B-A3B

Onboarded 2026-11-30 on main at `ffe623b2e`, model revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.

The checkpoint is a BF16 Mixture of Experts model: 48 layers, 128 experts per layer with 8 routed per token, 30.53B
total parameters and about 3B active. Weights are 61.1 GB (30.53B x 2 bytes) and the 1.3x minimum-serving estimate is
79.4 GB. Its native window is 40,960 tokens. It thinks by default and emits Hermes-style JSON tool calls.

The goldens were refreshed on 2026-12-07 on main at `7d9bb167e`, after the cut rewrite (#1511) changed the cut pieces
of the pre-attention programs. The static-width pre-attention programs got faster. The any-width pre-attention program
got slower on both cards, so its whole-program row is left unmeasured: nothing slower was recorded. Until that program
is recorded, the strict serving audit (`emmy eval golden`) fails on it and a strict boot has no evidence for it.

## 1 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition

Fit: 79.4 GB against 97,887 MiB. The recipe serves stock vLLM 0.32.0 (`vllm/vllm-openai:v0.32.0`), TP1, context
40,960, `gpu_memory_utilization` 0.9, 8 concurrent requests, driver 580.159.03.

| Gate | Result |
| --- | --- |
| Load and health | Pass: 56.88 GiB of weights, 300,320-token key/value pool (7.33 full-window requests) |
| Coherent chat | Pass: `391` for 17 x 23; `Paris` with thinking disabled |
| Reasoning field | Pass: 690 reasoning tokens in the reasoning field, the answer alone in the content |
| Tool calling | Pass: structured `get_weather({"city": "Paris"})`, finish reason `tool_calls` |
| Full context | Pass: a code hidden in a 40,345-token prompt was recalled exactly in 3.4 s |
| Modality | Text only; the checkpoint has no other input |

Selected lane, from run `20261130T231033Z` of `experiments/Qwen3-30B-A3B/serving`: 64 requests of 4,096 input and
4,096 output tokens at concurrency 8, temperature 0, EOS ignored, two warm-ups.

| Metric | Result |
| --- | ---: |
| Successful / failed requests | 64 / 0 |
| Benchmark duration | 482.8 s |
| Output token throughput | 543.0 tok/s |
| Median / P99 TTFT | 779 ms / 1,045 ms |
| Median / P99 TPOT | 14.80 ms / 16.12 ms |

One stream alone reaches 148.3 output tok/s at 6.7 ms per token (three repeats within 0.1 tok/s); four streams reach
339 tok/s. Eight was chosen because throughput still grows and each stream keeps about 68 tok/s, and the pool holds
7.3 full-window requests.

Full-context latency lane: three non-streaming requests of 40,448 prompt tokens and 512 generated tokens took 7.74 s,
7.75 s and 7.77 s. The recipe carries 8 s. No larger context exists to reject: 40,960 is the native window.

```bash
emmy bench experiments/Qwen3-30B-A3B/serving --filter benchmark.max_concurrency=8
```

### Compiler golden

`golden/rtxpro6000_ws_sm120.json`, traced from `serving-rtxpro6000-ws.env`: 9 programs, 8 of them measured. The layers
are homogeneous, so the pre-attention, post-attention and routed-expert programs at their decode width (16 rows), at
any width (bound to 512 rows), and the expert slot programs stand for all 48 layers. Every target passes the
correctness check against eager PyTorch; 6 kernels were tuned (100 schedules each).

| Target | Emmy | `torch.compile` | Ratio |
| --- | ---: | ---: | ---: |
| Pre-attention, any width | 72.6 us, not recorded | 56 us | 1.30x slower |
| Routed expert, any width | 25.7 us | 22.8 us | 1.13x slower |
| Post-attention, any width | 35.4 us | 33.8 us | 1.05x slower |
| Expert slots | 17.2 us | 16.7 us | 1.03x |
| Routed expert, 256 rows | 15.6 us | 16.2 us | 0.96x |
| Routed expert, 16 rows | 6.8 us | 8.4 us | 0.81x |
| Pre-attention, 16 rows | 14.3 us | 17.9 us | 0.80x |
| Routed expert, 1 row | 4.5 us | 5.6 us | 0.80x |
| Post-attention, 16 rows | 8.5 us | 11.3 us | 0.75x |

Three targets miss the on-par bar, all at any width. The any-width pre-attention program was 66.7 us before the cut
rewrite: its norm piece now reads the matmul piece's output strided, and 100 tuned schedules per piece did not recover
it. The 16-row pre-attention program went from 18.2 us to 14.3 us and the expert slot program from 19.6 us to 17.2 us.

### Emmy serving

Not qualified in this run, and not blocked. The card's compute capability is accepted, the architecture traces
through the serving-twin path, and the BF16 checkpoint needs no quantized loader. The golden lacks one row (above).
The serving gate (`emmy serve --runner generate` on the checkpoint), the fast-math comparison and the serving image
were not run, and image publication was not authorized.

## 1 x NVIDIA GeForce RTX 5090

Failed gate: fit. 79.4 GB to serve, 61.1 GB of weights alone, against 32,607 MiB. Nothing was deployed. A quantized
repository (`Qwen/Qwen3-30B-A3B-GPTQ-Int4`) would fit and is a different checkpoint.

The compiler golden is recorded all the same: `golden/rtx5090_sm120.json`, traced from `serving-rtx5090.env`, the same
9 programs, 8 of them measured, every target correct against eager PyTorch, 4 kernels tuned. The strict serving audit
was not run for this file after the refresh: the card's host cannot load the BF16 checkpoint.

| Target | Emmy | `torch.compile` | Ratio |
| --- | ---: | ---: | ---: |
| Pre-attention, any width | 102.6 us, not recorded | 79.9 us | 1.28x slower |
| Post-attention, any width | 56.1 us | 55.5 us | 1.01x |
| Routed expert, any width | 38.0 us | 37.8 us | 1.01x |
| Routed expert, 16 rows | 8.3 us | 8.6 us | 0.96x |
| Routed expert, 256 rows | 20.2 us | 21.1 us | 0.95x |
| Expert slots | 16.3 us | 18.5 us | 0.88x |
| Routed expert, 1 row | 4.6 us | 5.4 us | 0.86x |
| Pre-attention, 16 rows | 15.7 us | 21.0 us | 0.75x |
| Post-attention, 16 rows | 8.7 us | 13.0 us | 0.67x |

One target misses the bar: the any-width pre-attention program, 91.4 us before the cut rewrite. The 16-row
pre-attention program went from 19.6 us to 15.7 us. Tuning took the expert slot program from 2.1x slower to faster and
the 256-row expert program from 1.4x slower to on par.

## Limitations

- The goldens hold the standard-precision lane only; no fast-math rows were recorded.
- The goldens' rows are not in the cards' hardware goldens, so the priors have not learned them.
- Multi-stream serving rows ran once each.
