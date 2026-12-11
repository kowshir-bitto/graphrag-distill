"""Run base and distilled students on the test sets in every retrieval mode.

Assumes a vLLM server on :8011 serving the base model as 'base' and each LoRA
adapter under its own name. Also records sequential (batch-size 1) latency on
the first LATENCY_N questions.
"""
import asyncio
import sys

from common import DATASETS, STUDENT_URL, chat_many, read_jsonl, write_jsonl
from prompts import MODES, student_prompt

LATENCY_N = 100


async def run(model):
    for ds in DATASETS:
        rows = read_jsonl(f"data/{ds}_test_ctx.jsonl")
        out = []
        for mode in MODES:
            prompts = [student_prompt(r, mode) for r in rows]
            res = await chat_many(prompts, model, STUDENT_URL, max_tokens=300)
            lat = await chat_many(prompts[:LATENCY_N], model, STUDENT_URL, max_tokens=300, concurrency=1)
            for i, (r, (text, _)) in enumerate(zip(rows, res)):
                out.append({"id": r["id"], "mode": mode, "output": text, "gen_s": lat[i][1] if i < LATENCY_N else None})
        write_jsonl(f"results/predictions/{ds}_{model}_preds.jsonl", out)
        print(ds, model, "done", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        asyncio.run(run(m))
