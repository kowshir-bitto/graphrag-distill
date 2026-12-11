"""Extract (head, relation, tail) triples from every paragraph with the teacher LLM.

LightRAG-style indexing: one extraction call per paragraph; triples are cached per
(title, text) so paragraphs shared between questions are processed once.
"""
import asyncio
import hashlib
import os
import re
import sys

from common import DATASETS, TEACHER_URL, chat_many, read_jsonl, write_jsonl

PROMPT = """Extract factual knowledge triples from the passage below.
Write one triple per line in the form: head | relation | tail
Use short canonical entity names (full names, no pronouns). Use short lowercase relations (e.g. "directed by", "born in", "nationality").
Include dates, places, occupations and roles. Output only triples.

Title: {title}
Passage: {text}"""

LINE = re.compile(r"^\s*[-*\d.)]*\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*$")


def key(p):
    return hashlib.md5((p["title"] + "\n" + p["text"]).encode()).hexdigest()


def parse(text):
    out = []
    for line in text.splitlines():
        m = LINE.match(line)
        if m and all(len(x) < 120 for x in m.groups()):
            out.append(list(m.groups()))
    return out


async def main(limit=None):
    cache_path = "data/triples_cache.jsonl"
    cache = {r["key"]: r for r in read_jsonl(cache_path)} if os.path.exists(cache_path) else {}
    todo = {}
    for ds in DATASETS:
        for split in ["train", "test"]:
            for q in read_jsonl(f"data/{ds}_{split}.jsonl")[:limit]:
                for p in q["paragraphs"]:
                    k = key(p)
                    if k not in cache:
                        todo[k] = p
    print("paragraphs to extract:", len(todo), "cached:", len(cache))
    items = list(todo.items())
    for i in range(0, len(items), 2000):
        chunk = items[i : i + 2000]
        res = await chat_many([PROMPT.format(**p) for _, p in chunk], "teacher", TEACHER_URL, max_tokens=400, concurrency=96)
        for (k, p), (text, _) in zip(chunk, res):
            cache[k] = {"key": k, "title": p["title"], "triples": parse(text)}
        write_jsonl(cache_path, list(cache.values()))
        print("done", min(i + 2000, len(items)), "/", len(items), flush=True)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else None))
