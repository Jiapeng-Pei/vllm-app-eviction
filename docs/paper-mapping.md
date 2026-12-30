# From the paper to the code

Section 4 of Ling et al., [arXiv:2612.16206](https://arxiv.org/abs/2612.16206), against `kv_eviction/app.py`.

| Paper | Code | Same? |
|---|---|---|
| Private, shared and obsolete groups | `_arrive`, `_make_private`, `_make_obsolete`, `insert` | Yes, plus rules for answer blocks (1) |
| Eq. 5, score of a private tail | `_scores`, `_tail_scores` | Yes |
| Eq. 6, retention per slice of the prompt | `retained_fractions`, `_arrive` | Yes, with fractional slice borders |
| Eq. 7, score of the oldest shared block | `_candidates` | Yes |
| Eq. 8, moments of the return gaps | `Moments` | Yes |
| Priors without a gap sample | `_return_costs` | Yes. The paper gives no variance for them, the code uses 0 |
| Eq. 9, return cost of E0 and E2, and E1 | `return_cost`, `_return_costs` | Yes |
| Algorithm 1, Arrive | `_arrive` | Yes, but sessions are inferred if the client sends no id (2) |
| Algorithm 1, Complete, ShadowAllocate | `_complete`, `_shadow_allocate` | Yes. The paper describes the allocation in words only |
| Eq. 10, choice of the model | `_complete` | Yes, it applies from the next request |
| Algorithm 1, Victim | `evict`, `_candidates` | Yes, but blocks can be pinned (3) |
| Ties: older last request first | `_worst`, `_candidates` | Yes |

## Differences
1. **Answer blocks.** vLLM also stores blocks of generated text. They stay private if the next prompt contains them, otherwise they become obsolete. Statistics use prompt blocks only.
2. **Sessions without ids.** The paper gets a session id with each request. Here `X-Session-ID` is used if present. If not, the policy looks from the end of the prompt for the last block that is in some session's latest prompt. The request continues that session if at least half of that prompt is shared. This rule is ours.
3. **Pinned blocks.** vLLM forbids the eviction of blocks in use or protected. If a tail is pinned, its session is skipped, and blocks below pinned ones are used only when nothing else is left.
4. **Bounded metadata.** At most 4096 sessions are tracked. Beyond that the least recent one is forgotten and its blocks become obsolete.
5. **Another place.** The paper runs APP in the Mooncake store shared by several instances. This runs in the CPU pool of one vLLM server. CoRE, the other half of the paper, is not implemented.
6. **One KV cache group only.** Hybrid models raise `NotImplementedError`.
