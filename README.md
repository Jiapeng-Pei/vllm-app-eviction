# vllm-app-eviction

An eviction policy for vLLM's CPU KV offload pool, loaded as a plugin without changes to vLLM.
Unofficial implementation of APP (Ling et al., [arXiv:2612.16206](https://arxiv.org/abs/2612.16206)). Not affiliated with the authors.

## Results

When conversations take turns, APP recomputes 35% to 51% fewer prompt tokens than LRU, and mean time to first token is 10% to 16% lower.
LHD, an older policy, did as well or better wherever it ran. APP is no faster than LRU when conversations return at random. On this machine, not offloading at all was faster still, in both setups where it was measured.

Mean time to first token relative to LRU at the same seed, lower is better. Median of 3 seeds, range in brackets.

| Model, load, CPU pool | Tokens computed per request, LRU → APP | APP | ARC | RR-Evict | LHD | No offload |
|---|---|---|---|---|---|---|
| 1.7B, `default24`, 32,768 | 1,370 → 675 | 0.87 [0.79, 0.89] | 0.84 [0.84, 0.88] | 0.95 [0.90, 0.98] | 0.80 [0.79, 0.85] | 0.75 [0.74, 0.81] |
| 1.7B, `conv72`, 32,768 | 1,807 → 1,132 | 0.84 [0.83, 0.87] | 0.96 [0.89, 0.99] | 0.93 [0.93, 0.94] | 0.81 [0.81, 0.83] | 0.74 [0.73, 0.74] |
| 1.7B, `conv72`, 49,152 | 1,135 → 734 | 0.90 [0.90, 0.91] | 0.93 [0.93, 0.96] | not run | 0.87 [0.86, 0.89] | not run |
| 0.6B, `conv72`, 32,768 | 1,802 → 1,111 | 0.89 [0.88, 0.92] | 1.01 [0.92, 1.01] | not run | not run | not run |
| 1.7B, `random72`, 32,768 | 892 → 843 | 1.01 [0.97, 1.05] | 1.04 [1.02, 1.06] | not run | not run | not run |
| 1.7B, `random72`, 49,152 | 553 → 567 | 1.04 [1.02, 1.05] | 1.04 [0.95, 1.05] | not run | not run | not run |

![Each policy relative to LRU](results/gpu.png)

Hardware: one RTX 4070 SUPER (12 GB) under WSL2. vLLM 0.36.0, GPU KV cache of 24,576 tokens, block size 64.
Load: vLLM's own multi-turn benchmark, unmodified, with 4 clients and 24 active conversations. In `default24` and `conv72`, 24 and 72 conversations take turns. In `random72` the next one is picked at random.
All 75 runs finished without a failed request. Three seeds show a range, not statistical significance.

## Usage

Needs Linux, Python 3.10 or newer and an NVIDIA GPU. `torch.compile` may need the Python headers (`python3-dev`).

```bash
git clone https://github.com/Jiapeng-Pei/vllm-app-eviction && cd vllm-app-eviction
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[vllm,test,plots]'

vllm serve Qwen/Qwen3-1.7B --kv-transfer-config '{
  "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 3758096384,
    "eviction_policy": "APPCachePolicy",
    "cache_policy_module_path": "kv_eviction.app"}}'
```

Clients can send an `X-Session-ID` header. Without it, the policy infers the conversation from the prompt.
The same setting loads `LHDCachePolicy` from `kv_eviction.lhd` and `RREvictCachePolicy` from `kv_eviction.rr_evict`.

## How it works

1. Every block belongs to one conversation, is shared by several, or is obsolete because the conversation's prompt changed. Obsolete blocks go first.
2. A conversation loses blocks from its end, since a block is useless without those before it.
3. Each conversation gets a score: how far away its next request seems, divided by how much of that part of the prompt survived earlier turns. The highest score is evicted.
4. Three models guess the next request: the usual gap counted in requests, the usual gap in seconds, or plain recency.
5. Each model manages a simulated cache. The one with the best recent hits makes the real decisions.

## Differences from the paper

- Blocks of generated text are handled, conversations are inferred if the client sends no id, blocks in use are skipped, and at most 4,096 conversations are tracked.
- The paper runs APP in a Mooncake store shared by several servers. This runs in the CPU pool of one server. The other half of the paper, CoRE, is not implemented.

[docs/paper-mapping.md](docs/paper-mapping.md) compares each equation with the code.

## When it does not help

- **Cheap recomputation, slow transfers.** Without offloading, mean time to first token was 0.74 to 0.75 of LRU's, better than any policy. vLLM could not pin host memory under WSL, and copies ran at about 5 GB/s. In `conv72` with 32,768 tokens, APP cut the prefill from 163 to 106 ms, but requests waited 33 ms instead of 4 ms in the queue while blocks were loaded. Larger models and faster links were not tested.
- **Random order.** In `random72`, APP's mean time to first token was 1.01 and 1.04 of LRU's.
- **A large CPU pool.** In the replay of `conv72` with 65,536 tokens, APP recomputes 484 tokens per request and LRU 419. With 98,304 tokens LRU, LHD and APP are equal.
- **Real requests.** In the replay of Mooncake's traces, APP serves more than LRU from a CPU pool of 1M or 2M tokens, and about the same or less from larger ones. The table shows the share of prompt tokens served from the pool.

| Trace, policy | 1M tokens | 2M | 4M | 8M |
|---|---|---|---|---|
| conversation, LRU | 0.0% | 3.4% | 12.3% | 20.5% |
| conversation, APP | 1.8% | 5.6% | 11.6% | 19.7% |
| toolagent, LRU | 0.0% | 3.7% | 10.3% | 15.8% |
| toolagent, APP | 0.8% | 4.5% | 10.4% | 15.7% |

- **Compared with LHD.** This older policy did as well as APP or better wherever both ran.
- **Tail latency.** In `default24`, the 99th percentile of time to first token was 1.30 [0.80, 1.46] of LRU's.
- **Overhead.** The policy takes 1.3 ms (LRU 0.5 ms) per request at the 99th percentile with 16,384 blocks.

ARC is the version in vLLM 0.36.0. A [fix](https://github.com/vllm-project/vllm/pull/78393) for its ghost hits was merged later, so newer versions may do better.

## Limitations

- The GPU benchmark uses synthetic conversations, two small models and one GPU. Mooncake's real requests were only replayed, so they have hit rates but no latencies.
- Offloading may pay off elsewhere. On an A100 with pinned memory, [jaisurya27/kv-offload-eviction](https://github.com/jaisurya27/kv-offload-eviction) reports lower latency with offloading than without on tool-agent traffic.
- LHD, RR-Evict and the configuration without offloading did not run in every setup.
- The rule that infers conversations from prompts is ours and was only checked on synthetic load.
- Models with more than one KV cache group, such as hybrid models, are not supported.
- vLLM calls its plugin interface for eviction policies experimental. Only version 0.36.0 was tested.

[docs/decisions.md](docs/decisions.md) lists the choices made along the way.

## Reproduce

```bash
pytest -n 8                          # no GPU needed
python sim/replay.py                 # recorded prompts through vLLM's offloading manager, no GPU needed
python sim/replay.py --mooncake DIR  # conversation_trace.jsonl and toolagent_trace.jsonl from Mooncake's FAST25-release/traces
python sim/overhead.py

# GPU benchmark, about 3.5 hours
git clone --depth 1 --branch v0.36.0 https://github.com/vllm-project/vllm ../vllm
uv pip install -r ../vllm/benchmarks/multi_turn/requirements.txt
wget https://www.gutenberg.org/ebooks/1184.txt.utf-8 -O ../vllm/benchmarks/multi_turn/pg1184.txt
hf download Qwen/Qwen3-1.7B && hf download Qwen/Qwen3-0.6B
python bench/run.py --vllm-repo ../vllm     # skips runs already in results/gpu, use --out for another directory

python bench/summarize.py && python bench/plot.py
python bench/check_readme.py         # recomputes the numbers on this page
```

The replay counts tokens, not time. Its medians are within 11% of the GPU runs.
[docs/experiment-plan.md](docs/experiment-plan.md) was written before the GPU benchmark. Scenarios, parameters and algorithms did not change afterwards.

## Related work

- LHD: Beckmann et al., NSDI 2018. Reimplemented here as a baseline.
- RR-Evict (`rr`): [arXiv:2609.32278](https://arxiv.org/abs/2609.32278). Reimplemented here as a baseline.
- [jaisurya27/kv-offload-eviction](https://github.com/jaisurya27/kv-offload-eviction): LHD and DIP-KV on the same vLLM interface.
- [philippesic/wait-hint-kv](https://github.com/philippesic/wait-hint-kv): policies on the same interface that use wait hints from the client. It reports that ordering by expected return changes little.
- [vLLM PR 50422](https://github.com/vllm-project/vllm/pull/50422): a session-aware eviction policy, open at the time of writing.
- "When Fancy Eviction Fails", [arXiv:2609.28870](https://arxiv.org/abs/2609.28870): complex policies often do not beat LRU on real requests.

## License

Apache-2.0
