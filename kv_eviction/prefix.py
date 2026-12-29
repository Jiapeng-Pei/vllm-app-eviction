"""Finds the chunk that precedes a chunk in its prompt."""
from vllm.v1.kv_offload.base import get_offload_group_idx


class PrefixLinks:
    """Remembers one request's links: get_prefix_keys() sorts the whole prompt, too slow per chunk."""

    def __init__(self):
        self.req_id, self.previous = None, {}

    def get(self, key, req_context):
        if req_context.get_offload_key_position(key) is None:
            return None
        if req_context.req_id != self.req_id or key not in self.previous:
            self.req_id, self.previous = req_context.req_id, {}
            last = {}    # per KV cache group
            for k in req_context.get_prefix_keys(None):
                group = get_offload_group_idx(k)
                self.previous[k] = last.get(group)
                last[group] = k
        return self.previous.get(key)
