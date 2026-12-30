"""Turn recorded prompts into block ids: python sim/compact.py recorded.jsonl out.jsonl.gz

Two prompts have the same id at a position exactly if they agree up to the end of that block.
"""
import gzip
import json
import sys

BLOCK = 64


def main(source, target):
    ids = {}
    with gzip.GzipFile(target, "wb", mtime=0) as out:
        for line in open(source):
            r = json.loads(line)
            prompt, blocks, parent = r["prompt"], [], -1
            for i in range(len(prompt) // BLOCK):
                parent = ids.setdefault((parent, tuple(prompt[i * BLOCK:(i + 1) * BLOCK])), len(ids))
                blocks.append(parent)
            out.write((json.dumps(dict(session=r["session"], tokens=len(prompt), blocks=blocks), separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    main(*sys.argv[1:])
