"""Shared helpers: data IO, LLM client, answer metrics."""
import asyncio
import json
import re
import string
from collections import Counter

from openai import AsyncOpenAI

TEACHER_URL = "http://127.0.0.1:8010/v1"
STUDENT_URL = "http://127.0.0.1:8011/v1"
DATASETS = ["hotpot", "2wiki"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def chat_many(prompts, model, url, max_tokens=512, concurrency=64, temperature=0.0):
    """Send prompts concurrently; returns (text, seconds) per prompt, in order."""
    client = AsyncOpenAI(base_url=url, api_key="none", timeout=600)
    sem = asyncio.Semaphore(concurrency)
    loop = asyncio.get_event_loop()

    async def one(p):
        async with sem:
            t0 = loop.time()
            r = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": p}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return r.choices[0].message.content or "", loop.time() - t0

    try:
        return await asyncio.gather(*(one(p) for p in prompts))
    finally:
        await client.close()


# HotpotQA official answer normalisation
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        return float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def cover_em(pred, gold):
    """Accuracy robust to verbose answers: the normalised gold answer occurs in the prediction."""
    return float(normalize_answer(gold) in normalize_answer(pred))


def extract_answer(text):
    """Take the text after the last 'Answer:' line; fall back to the last line."""
    m = re.findall(r"Answer:\s*(.+)", text)
    ans = m[-1] if m else (text.strip().splitlines() or [""])[-1]
    return ans.strip().strip("*").strip().rstrip(".")
