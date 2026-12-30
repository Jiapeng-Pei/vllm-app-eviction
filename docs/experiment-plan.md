# Experiment plan

Written and committed before any benchmark run on the GPU. Replay results on the CPU already existed.
Scenarios, parameters and algorithms do not change after the first run because of its results. If a bug
is fixed, all affected runs are repeated and the README says so.

## Setup
- RTX 4070 SUPER 12 GB, WSL2, vLLM 0.36.0, block size 64, at most 16 running requests, prompts up to 10240 tokens.
- GPU KV cache fixed at 24576 tokens (2818572288 bytes). CPU pool of 32768 or 49152 tokens. One token takes 114688 bytes in both models.
- Load: vLLM's own `benchmarks/multi_turn/benchmark_serving_multi_turn.py`, unmodified, 4 clients, 24 active conversations, no conversation ids.
- `default24` is the official `generate_multi_turn.json`. `conv72` changes only `num_conversations` to 72. `random72` adds `--conversation-sampling random`.
- Each run: wait for an idle GPU, start a new server, send 3 short unrelated requests, read `/metrics`, run the load, read `/metrics`, stop the server.
- One option differs from vLLM's defaults beyond the list above: `--gpu-memory-utilization 0.72`. It only affects the memory check at startup, which fails at the default when a desktop also uses the GPU. The KV cache size is set explicitly.

## Runs
Seeds 0, 1, 2. The order of the policies rotates with the seed. If time runs out, later stages are cut.

| Stage | Model | Load | CPU tokens | Policies | Runs |
|---|---|---|---|---|---|
| 0, smoke test | Qwen3-0.6B | default24 | 32768 | lru, app | 2 (seed 0) |
| 1 | Qwen3-1.7B | default24 | 32768 | none, lru, arc, app, lhd, rr | 18 |
| 2 | Qwen3-1.7B | conv72 | 32768 | none, lru, arc, app, lhd, rr | 18 |
| 3 | Qwen3-1.7B | conv72 | 49152 | lru, arc, app, lhd | 12 |
| 4 | Qwen3-1.7B | random72 | 32768, 49152 | lru, arc, app | 18 |
| 5 | Qwen3-0.6B | conv72 | 32768 | lru, arc, app | 9 |

A pool of 65536 tokens needs more shared memory than this machine offers, so only the replay covers it.
There APP recomputes more than LRU, which the README must report.

The smoke test must show: no failed request, external prefix cache hits, evictions from the CPU pool, and the
custom policy in the log. Otherwise nothing else starts. No run starts later than 6 hours after the first.
A failed run is repeated once, then recorded as failed.

## Metrics
- Time to first token (mean, p50, p90, p99), time per output token, requests per second.
- Share of prompt tokens from the GPU cache, from the CPU pool, and computed. Preemptions.
- Each run is compared with LRU at the same seed. Reported: median and range over the three seeds. Three seeds do not support claims of statistical significance.

## Expected from the replay
Median of three seeds, prompt tokens computed per request:

| Load | CPU tokens | none | lru | arc | rr | lhd | app |
|---|---|---|---|---|---|---|---|
| default24 | 32768 | 1641 | 1378 | 896 | 1072 | 632 | 688 |
| conv72 | 32768 | 1872 | 1802 | 1659 | 1530 | 986 | 1163 |
| conv72 | 49152 | 1872 | 1120 | 913 | 962 | 616 | 744 |
| random72 | 32768 | 1180 | 926 | 936 | 948 | 892 | 873 |
| random72 | 49152 | 1180 | 602 | 644 | 697 | 613 | 607 |

LHD is expected to beat APP under round-robin load, and APP to gain little over LRU under random load.

## Checks
- GPU hit rates should be close between policies. The ranking on the GPU should match the replay. Differences get explained.
- If a policy computes fewer tokens but its time to first token does not drop, that gets explained.
- The load generator stops when the first client runs out of conversations, so policies can serve slightly different sets of requests. Request counts are reported, and time to first token is also compared on the requests that both runs served.
- Runs with failed requests, or with less than 300 MiB of free GPU memory after the load, are flagged.

## Known limits
- The ARC in vLLM 0.36.0 puts a chunk that returns from a ghost list into T1, not T2. A [fix](https://github.com/vllm-project/vllm/pull/78393) was merged on 2026-12-29. The baseline is the released version.
- One GPU, small models, synthetic conversations, closed-loop clients.
