"""Build fixed train/test subsets for HotpotQA (distractor) and 2WikiMultiHopQA."""
import json
import random
import sys

from datasets import load_dataset

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 600
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 400
SEED = 42

SOURCES = {
    "hotpot": ("hotpotqa/hotpot_qa", "distractor", "train", "validation"),
    "2wiki": ("framolfese/2WikiMultihopQA", None, "train", "validation"),
}


def convert(row):
    ctx = row["context"]
    paras = [
        {"title": t, "text": " ".join(s.strip() for s in sents)}
        for t, sents in zip(ctx["title"], ctx["sentences"])
    ]
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "paragraphs": paras,
        "support_titles": sorted(set(row["supporting_facts"]["title"])),
    }


def sample(ds, n, rng):
    idx = rng.sample(range(len(ds)), n)
    return [convert(ds[i]) for i in idx]


if __name__ == "__main__":
    for name, (path, cfg, tr, te) in SOURCES.items():
        rng = random.Random(SEED)
        for split, hf_split, n in [("train", tr, N_TRAIN), ("test", te, N_TEST)]:
            ds = load_dataset(path, cfg, split=hf_split) if cfg else load_dataset(path, split=hf_split)
            rows = sample(ds, n, rng)
            with open(f"data/{name}_{split}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(name, split, len(rows))
