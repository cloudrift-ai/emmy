# Qwen3-30B-A3B-FP8

Onboarded 2026-12-01 on main at `ffe623b2e`, model revision `d206ba732169f29bb77fbf80fc2c4b81d4d30782`.

The official FP8 repository of `Qwen/Qwen3-30B-A3B`: 48 layers, 128 experts per layer with 8 routed per token, 30.53B
total parameters and about 3B active. 29.90B parameters are FP8 e4m3 with dynamic activations; the router gates, the
norms and the output head (0.64B) stay unquantized. Weights are 30.2 GiB and the 1.3x minimum-serving estimate is
about 42 GB. Its native window is 40,960 tokens. It thinks by default and emits Hermes-style JSON tool calls.

The goldens were refreshed on 2026-12-07 on main at `7d9bb167e`, after the cut rewrite (#1511) changed the cut pieces
of the pre-attention programs. The static-width pre-attention programs got faster. The any-width pre-attention program
got slower on both cards, so its whole-program row is left unmeasured: nothing slower was recorded. Until that program
is recorded, the strict serving audit (`emmy eval golden`) fails on it and a strict boot has no evidence for it.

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

`golden/rtxpro6000_ws_sm120.json`, traced from `serving-rtxpro6000-ws.env`: 9 programs, 8 of them measured, the FP8
weights kept coded in every program. The layers are homogeneous, so the pre-attention, post-attention and
routed-expert programs at their decode width (16 rows), at any width (bound to 512 rows), and the expert slot
programs stand for all 48 layers. Every target passes the correctness check against eager PyTorch; 9 kernels were
tuned (100 schedules each).

| Target | Emmy | `torch.compile` | Ratio |
| --- | ---: | ---: | ---: |
| Routed expert, any width | 33.9 us | 27.8 us | 1.22x slower |
| Pre-attention, any width | 74.4 us, not recorded | 65 us | 1.14x slower |
| Post-attention, any width | 39.9 us | 39.0 us | 1.02x |
| Routed expert, 256 rows | 18.4 us | 20.8 us | 0.88x |
| Expert slots | 14.0 us | 16.1 us | 0.87x |
| Post-attention, 16 rows | 14.2 us | 19.7 us | 0.72x |
| Pre-attention, 16 rows | 19.9 us | 29.3 us | 0.68x |
| Routed expert, 1 row | 4.6 us | 7.0 us | 0.66x |
| Routed expert, 16 rows | 7.8 us | 12.7 us | 0.61x |

Two targets miss the on-par bar, both at any width. The any-width pre-attention program was 66.1 us before the cut
rewrite; one of its piece rows also got slower (2.9 us to 3.5 us after tuning) and is left unmeasured. The 16-row
pre-attention program went from 30.8 us to 19.9 us. Before the first tuning the any-width expert program was 23x
slower and the any-width pre-attention program 9x, each from one kernel the schedule prior placed at 500 to 660 us.

### Emmy serving

Not qualified in this run, and not blocked. The card's compute capability is accepted, the architecture traces
through the serving-twin path with the FP8 weights coded. The golden lacks one program's row (above). The serving gate
(`emmy serve --runner generate` on the checkpoint), the fast-math comparison and the serving image were not run,
and image publication was not authorized.

## 1 x NVIDIA GeForce RTX 5090

Not qualified: no recipe row. About 42 GB to serve against 32,607 MiB; the 30.2 GiB of weights alone leave under
2 GiB for the key/value cache and the runtime, and the experts are 29 GiB of them. The checkpoint does serve on this
card through the vLLM + Emmy plugin lane with 64 of each layer's 128 experts on the card and the rest paged from
pinned host memory. The full window does not answer inside 290 s there, and the serving image is unpublished.

| Gate | Result |
| --- | --- |
| Stock vLLM 0.32.0, all weights on the card | Fail: fit |
| Stock vLLM 0.32.0, weight offload (three settings) | Fail on this 23 GiB host: two host out-of-memory kills, one refused start |
| Emmy plugin lane, load and health | Pass: 14.1 GiB on the card after load, 129,184-token key/value pool (3.15 full windows) |
| Emmy plugin lane, coherent chat | Pass: `Paris` with thinking disabled |
| Emmy plugin lane, full context | Fail: 40,448 prompt tokens ran past 290 s; prefill measures about 95 tok/s |
| Tool calling, reasoning field | Not run on the plugin lane |

Run `20261201T230338Z` of `experiments/Qwen3-30B-A3B-FP8/serving`, one request at a time, temperature 0, EOS
ignored, one warm-up:

| Input / output tokens | Requests | Output tok/s | Median TTFT | Median TPOT |
| ---: | ---: | ---: | ---: | ---: |
| 256 / 256 | 10 | 37.4 | 2.99 s | 14.60 ms |
| 4,096 / 1,024 | 4 | 19.3 | 43.9 s | 9.84 ms |
| 8,192 / 256 | 4 | 3.0 | 83.8 s | 10.40 ms |

Decode is usable: about 100 tok/s once a generation is under way, 68 tok/s on short turns. Prefill is the gap: 86 to
98 prompt tokens per second at every length, against the PRO 6000's 40,448 tokens in about 4 s. The recorded 64-row
layer programs total under 0.1 ms per layer, so the kernels do not explain 0.65 s per 64-token step; the time is
most likely expert paging, since a 64-token step can route to more experts than the 64 on the card. That was not
profiled. The experiment report has the stock vLLM offload attempts and the limitations.

```bash
emmy bench experiments/Qwen3-30B-A3B-FP8/serving --filter 'deploy.gpu=*5090*'
```

### Compiler golden

`golden/rtx5090_sm120.json`, traced from `serving-rtx5090.env`, the paged serving shape: 12 programs, 11 of them
measured, the FP8 weights kept coded. The pre-attention, post-attention and routed-expert programs at the decode
width (4 rows), the prefill width (64 rows) and any width, the routed expert at 1 and 256 rows, and the expert slot
program stand for all 48 layers. Every target passes the correctness check against eager PyTorch.

| Target | Emmy | `torch.compile` | Ratio |
| --- | ---: | ---: | ---: |
| Pre-attention, any width | 99.5 us, not recorded | 93 us | 1.07x slower |
| Routed expert, any width | 43.8 us | 43.1 us | 1.02x |
| Routed expert, 256 rows | 26.3 us | 26.3 us | 1.00x |
| Post-attention, any width | 61.4 us | 62.6 us | 0.98x |
| Expert slots | 15.2 us | 17.7 us | 0.86x |
| Post-attention, 64 rows | 23.2 us | 28.4 us | 0.82x |
| Routed expert, 1 row | 4.7 us | 5.8 us | 0.82x |
| Pre-attention, 64 rows | 30.3 us | 38.3 us | 0.79x |
| Pre-attention, 4 rows | 22.9 us | 35.3 us | 0.65x |
| Post-attention, 4 rows | 13.0 us | 20.4 us | 0.64x |
| Routed expert, 64 rows | 11.1 us | 18.2 us | 0.61x |
| Routed expert, 4 rows | 8.6 us | 15.3 us | 0.56x |

One target misses the on-par bar: the any-width pre-attention program, 95.7 us before the cut rewrite. The 64-row
pre-attention program went from 42.1 us to 30.3 us. The rows time experts whose weights are all on the card; no row
times a paged expert. The serving run above predates the refresh.

## Limitations

- The goldens hold the standard-precision lane only; no fast-math rows were recorded.
- The goldens' rows stay in these model goldens: they are not in the cards' hardware goldens, so the priors have not
  learned them.
- Multi-stream serving rows ran once each, and no accuracy comparison against the BF16 checkpoint was run.
- The RTX 5090 lane ran on a locally built image (`emmy-local/vllm-emmy:0.25.1-995e30b33`, vLLM 0.25.1); none was
  published. Native Emmy serving does not accept this architecture (`qwen3_moe`) yet.
