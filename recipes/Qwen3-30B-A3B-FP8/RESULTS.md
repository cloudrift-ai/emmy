# Qwen3-30B-A3B-FP8

Onboarded 2026-12-01 on main at `ffe623b2e`, model revision `d206ba732169f29bb77fbf80fc2c4b81d4d30782`.

The official FP8 repository of `Qwen/Qwen3-30B-A3B`: 48 layers, 128 experts per layer with 8 routed per token, 30.53B
total parameters and about 3B active. 29.90B parameters are FP8 e4m3 with dynamic activations; the router gates, the
norms and the output head (0.64B) stay unquantized. Weights are 30.2 GiB and the 1.3x minimum-serving estimate is
about 42 GB. Its native window is 40,960 tokens. It thinks by default and emits Hermes-style JSON tool calls.

## 1 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition

Fit: 42 GB against 97,887 MiB. The recipe serves stock vLLM 0.32.0 (`vllm/vllm-openai:v0.32.0`), TP1, context
40,960, `gpu_memory_utilization` 0.9, 8 concurrent requests, a BF16 key/value cache, driver 580.159.03. vLLM picks
its DeepGEMM FP8 expert backend.

| Gate | Result |
| --- | --- |
| Load and health | Pass: 29.28 GiB of weights, 601,264-token key/value pool (14.68 full-window requests) |
| Coherent chat | Pass: `391` for 17 x 23; `Paris` with thinking disabled |
| Reasoning field | Pass: 896 reasoning tokens in the reasoning field, the answer alone in the content |
| Tool calling | Pass: structured `get_weather({"city": "Paris"})`, finish reason `tool_calls` |
| Full context | Pass: a code hidden in a 40,345-token prompt was recalled exactly in 2.9 s |
| Modality | Text only; the checkpoint has no other input |

Selected lane, from run `20261201T052314Z` of `experiments/Qwen3-30B-A3B-FP8/serving`: 64 requests of 4,096 input
and 4,096 output tokens at concurrency 8, temperature 0, EOS ignored, two warm-ups.

| Metric | Result |
| --- | ---: |
| Successful / failed requests | 64 / 0 |
| Benchmark duration | 418.9 s |
| Output token throughput | 625.8 tok/s |
| Median / P99 TTFT | 586 ms / 802 ms |
| Median / P99 TPOT | 12.87 ms / 13.25 ms |

One stream alone reaches 171 output tok/s at 5.8 ms per token (three repeats within 0.5 tok/s); four streams reach
400 tok/s. Eight was chosen because throughput still grows and each stream keeps about 78 tok/s.

Full-context latency lane: three non-streaming requests of 40,448 prompt tokens and 512 generated tokens took 7.10 s,
7.14 s and 7.17 s. The recipe carries 8 s. No larger context exists to reject: 40,960 is the native window.

```bash
emmy bench experiments/Qwen3-30B-A3B-FP8/serving --filter benchmark.max_concurrency=8
```

### Compiler golden

`golden/rtxpro6000_ws_sm120.json`, traced from `serving-rtxpro6000-ws.env`: 9 programs, complete coverage, the FP8
weights kept coded in every program. The layers are homogeneous, so the pre-attention, post-attention and
routed-expert programs at their decode width (16 rows), at any width (bound to 512 rows), and the expert slot
programs stand for all 48 layers. Every target passes the correctness check against eager PyTorch; 9 kernels were
tuned (100 schedules each).

| Target | Emmy | `torch.compile` | Ratio |
| --- | ---: | ---: | ---: |
| Routed expert, any width | 33.9 us | 27.8 us | 1.22x slower |
| Pre-attention, 16 rows | 30.8 us | 28.3 us | 1.09x slower |
| Pre-attention, any width | 66.1 us | 64.1 us | 1.03x |
| Post-attention, any width | 39.9 us | 39.0 us | 1.02x |
| Routed expert, 256 rows | 18.4 us | 20.8 us | 0.88x |
| Expert slots | 14.0 us | 16.1 us | 0.87x |
| Post-attention, 16 rows | 14.2 us | 19.7 us | 0.72x |
| Routed expert, 1 row | 4.6 us | 7.0 us | 0.66x |
| Routed expert, 16 rows | 7.8 us | 12.7 us | 0.61x |

Two targets miss the on-par bar. Before tuning the any-width expert program was 23x slower and the any-width
pre-attention program 9x, each from one kernel the schedule prior placed at 500 to 660 us; tuning replaced both.
The remaining gaps are missing measurements; more tuning is the next step.

### Emmy serving

Not qualified in this run, and not blocked. The card's compute capability is accepted, the architecture traces
through the serving-twin path with the FP8 weights coded, and the golden is complete. The serving gate
(`emmy serve --runner generate` on the checkpoint), the fast-math comparison and the serving image were not run,
and image publication was not authorized.

## 1 x NVIDIA GeForce RTX 5090

Failed gate: fit. About 42 GB to serve against 32,607 MiB; the 30.2 GiB of weights alone leave under 2 GiB for the
key/value cache and the runtime. Nothing was deployed. Emmy serving with part of each layer's experts paged from
host memory, as `recipes/Qwen3.6-35B-A3B-FP8` does on this card, was not tried.

The compiler golden is recorded all the same: `golden/rtx5090_sm120.json`, traced from `serving-rtx5090.env`, the same
9 programs, complete coverage, every target correct against eager PyTorch, 7 kernels tuned.

| Target | Emmy | `torch.compile` | Ratio |
| --- | ---: | ---: | ---: |
| Pre-attention, any width | 94.9 us | 91.7 us | 1.03x |
| Routed expert, any width | 43.6 us | 42.7 us | 1.02x |
| Routed expert, 256 rows | 26.2 us | 26.3 us | 1.00x |
| Post-attention, any width | 61.4 us | 62.9 us | 0.98x |
| Expert slots | 15.4 us | 17.6 us | 0.88x |
| Routed expert, 1 row | 4.8 us | 6.0 us | 0.80x |
| Post-attention, 16 rows | 14.3 us | 20.1 us | 0.71x |
| Routed expert, 16 rows | 8.0 us | 13.9 us | 0.58x |
| Pre-attention, 16 rows | 19.6 us | 34.1 us | 0.57x |

Every target is on par with `torch.compile` or faster. Before tuning five were 15% to 52% slower.

## Limitations

- The goldens hold the standard-precision lane only; no fast-math rows were recorded.
- The goldens' rows stay in these model goldens: they are not in the cards' hardware goldens, so the priors have not
  learned them.
- Multi-stream serving rows ran once each, and no accuracy comparison against the BF16 checkpoint was run.
