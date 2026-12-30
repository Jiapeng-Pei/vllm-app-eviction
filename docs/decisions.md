# Decisions
- **No 65536-token pool on the GPU.** `/dev/shm` has 7.8 GB, below the 9 GB the plan asks for. The replay still covers that size.
- **`rr` is plain RR-Evict**, Algorithm 1 of its paper. The draft's default added a learned "presumed finished" tier that the paper suggests but does not test. It is kept as `rr_tier` and only replayed.
- **Ages end at the latest arrival, not at the moment of eviction**, as the paper defines t and tau_t.
- **Answer blocks**: vLLM also stores blocks of generated text. They stay private if the next prompt contains them and become obsolete otherwise. Statistics use prompt blocks only.
- **At most 4096 sessions are tracked.** Beyond that the least recent one is forgotten and its blocks become obsolete.
- **LHD and RR-Evict learn from prompts only**, and no longer sort the whole prompt for every inserted chunk.
- **`--gpu-memory-utilization 0.72` for every run.** The first smoke test failed because vLLM's startup check wants 92% of the GPU free and the desktop uses some. The KV cache size is fixed separately. The value follows the 9156 MiB that were free before the benchmark. Runs wait until 8900 MiB are free.
- **The oracle ignores uses that the GPU cache will serve** and spares the current request's chunks. It is a near-optimal reference, not a strict bound.
- **The load generator's early stop stays on**, its default. Policies can therefore serve slightly different sets of requests, see the plan.
