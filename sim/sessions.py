"""How often APP's guess of the conversation is right, against the ids the client sent.

    python sim/sessions.py      # writes results/replay/sessions.csv
"""
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.v1.kv_offload.base import ReqContext    # noqa: E402

from kv_eviction.app import APPCachePolicy    # noqa: E402
from sim.replay import load    # noqa: E402


def score(path):
    requests, block = load(path)
    policy, latest = APPCachePolicy(512), {}    # client id -> the session its last request was given
    n = dict(first_turns=0, first_turns_right=0, later_turns=0, later_turns_right=0)
    for i, (keys, tokens, session, _) in enumerate(requests):
        ctx = ReqContext(req_id=str(i), num_prompt_tokens=tokens, _offload_key_positions={k: (j + 1) * block for j, k in enumerate(keys)})
        guess = policy._arrive(ctx).session
        policy.on_request_finished((), set(), set(), ctx)
        if session in latest:
            n["later_turns"] += 1
            n["later_turns_right"] += guess is latest[session]
        else:
            n["first_turns"] += 1
            n["first_turns_right"] += int(policy.count[guess.row] == 1)
        latest[session] = guess
    return n


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rows = [dict(trace=os.path.basename(p).split(".")[0], **score(p)) for p in sorted(glob.glob(os.path.join(root, "results/replay/requests/*.gz")))]
    with open(os.path.join(root, "results/replay/sessions.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
