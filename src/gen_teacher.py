"""Teacher outputs.

train: path-aware and plain-CoT rationales from the same GraphRAG context;
       keep questions where both are correct (F1 >= 0.5) -> distillation targets.
test:  teacher accuracy and latency in each retrieval mode (upper bound).
"""
import asyncio

from common import DATASETS, TEACHER_URL, chat_many, extract_answer, f1_score, read_jsonl, write_jsonl
from prompts import MODES, TEACHER_COT, TEACHER_EVAL, TEACHER_PATH, context_block

LATENCY_N = 100  # sequential (batch-size 1) latency subset, same as eval_student


async def train_targets():
    for ds in DATASETS:
        rows = read_jsonl(f"data/{ds}_train_ctx.jsonl")
        fill = lambda tpl: [tpl.format(ctx=context_block(r, "graph"), question=r["question"]) for r in rows]
        path_out = await chat_many(fill(TEACHER_PATH), "teacher", TEACHER_URL, max_tokens=300)
        cot_out = await chat_many(fill(TEACHER_COT), "teacher", TEACHER_URL, max_tokens=300)
        kept = []
        for r, (p, _), (c, _) in zip(rows, path_out, cot_out):
            pa, ca = extract_answer(p), extract_answer(c)
            if "Path:" in p and f1_score(pa, r["answer"]) >= 0.5 and f1_score(ca, r["answer"]) >= 0.5:
                kept.append({**r, "t_path": p.strip(), "t_cot": c.strip(), "t_answer": pa})
        write_jsonl(f"data/{ds}_train_targets.jsonl", kept)
        print(ds, "kept", len(kept), "/", len(rows), flush=True)


async def test_eval():
    for ds in DATASETS:
        rows = read_jsonl(f"data/{ds}_test_ctx.jsonl")
        out = []
        for mode in MODES:
            prompts = [TEACHER_EVAL.format(ctx=context_block(r, mode), question=r["question"]) for r in rows]
            res = await chat_many(prompts, "teacher", TEACHER_URL, max_tokens=300)
            lat = await chat_many(prompts[:LATENCY_N], "teacher", TEACHER_URL, max_tokens=300, concurrency=1)
            for i, (r, (text, _)) in enumerate(zip(rows, res)):
                out.append({"id": r["id"], "mode": mode, "output": text, "gen_s": lat[i][1] if i < LATENCY_N else None})
        write_jsonl(f"results/predictions/{ds}_teacher_preds.jsonl", out)
        print(ds, "teacher eval done", flush=True)


if __name__ == "__main__":
    asyncio.run(train_targets())
    asyncio.run(test_eval())
