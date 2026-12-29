"""Answers like an OpenAI server, with text instead of a model, and records each prompt's token ids.

    python sim/record_server.py --model Qwen/Qwen3-1.7B --text pg1184.txt --port 8100 --out requests.jsonl

Each line has the prompt, the conversation id if the client sent one, and the arrival time.
"""
import argparse
import asyncio
import json
import random
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--delay", type=float, default=0.02, help="seconds per answer")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    words = open(args.text).read().split()
    rng = random.Random(args.seed)
    out = open(args.out, "w")
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "bench"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        prompt = tokenizer.encode(tokenizer.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        session = request.headers.get("x-session-id") or request.headers.get("x-conversation-id")
        out.write(json.dumps(dict(time=time.monotonic(), session=session, prompt=prompt)) + "\n")
        out.flush()
        start = rng.randrange(len(words) - 2000)
        n = body.get("max_tokens") or body.get("max_completion_tokens")
        answer = tokenizer.encode(" ".join(words[start:start + n]), add_special_tokens=False)[:n]

        async def stream():
            await asyncio.sleep(args.delay)
            for token in answer:
                text = tokenizer.decode([token])
                if text and "\ufffd" not in text:
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": text}}]}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    uvicorn.run(app, port=args.port, log_level="error")


if __name__ == "__main__":
    main()
