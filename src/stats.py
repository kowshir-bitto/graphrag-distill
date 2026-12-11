"""Paired bootstrap tests on per-question accuracy (Cover-EM) for the key comparisons."""
import csv
import json

import numpy as np

from common import DATASETS, cover_em, extract_answer, read_jsonl

N_BOOT = 10000
COMPARISONS = [  # (system A, mode A, system B, mode B)
    ("answer", "graph", "path", "graph"),
    ("answer", "graph", "cot", "graph"),
    ("path", "graph", "cot", "graph"),
    ("base", "graph", "base", "rag"),
    ("answer", "graph", "answer", "rag"),
    ("path", "graph", "path", "rag"),
    ("cot", "graph", "cot", "rag"),
    ("teacher", "graph", "teacher", "rag"),
    ("answer", "graph", "teacher", "graph"),
    ("answer", "graph", "teacher", "rag"),
    ("answer", "graph", "base", "graph"),
]


def per_question_f1(ds, system):
    gold = {r["id"]: r["answer"] for r in read_jsonl(f"data/{ds}_test_ctx.jsonl")}
    out = {}
    for p in read_jsonl(f"results/predictions/{ds}_{system}_preds.jsonl"):
        out[(p["mode"], p["id"])] = cover_em(extract_answer(p["output"]), gold[p["id"]])
    return out, list(gold)


def paired_bootstrap(a, b, rng):
    d = np.array(a) - np.array(b)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # two-sided p: how often the resampled difference falls on the other side of zero
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return 100 * d.mean(), 100 * lo, 100 * hi, max(p, 1 / N_BOOT)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for ds in DATASETS:
        cache = {}
        for sa, ma, sb, mb in COMPARISONS:
            for s in (sa, sb):
                if s not in cache:
                    cache[s] = per_question_f1(ds, s)
            (fa, ids), (fb, _) = cache[sa], cache[sb]
            diff, lo, hi, p = paired_bootstrap([fa[(ma, i)] for i in ids], [fb[(mb, i)] for i in ids], rng)
            rows.append({"dataset": ds, "A": f"{sa}/{ma}", "B": f"{sb}/{mb}", "dAcc": diff, "ci": [lo, hi], "p": p})
            print(f"{ds:6s} {sa+'/'+ma:15s} vs {sb+'/'+mb:15s} dAcc {diff:+6.1f}  95% CI [{lo:+6.1f}, {hi:+6.1f}]  p={p:.4f}")
    json.dump(rows, open("results/significance.json", "w"), indent=1)
    with open("results/table_significance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "A", "B", "delta_Acc", "ci_low", "ci_high", "p_value"])
        for r in rows:
            w.writerow([r["dataset"], r["A"], r["B"], round(r["dAcc"], 2), round(r["ci"][0], 2), round(r["ci"][1], 2), round(r["p"], 4)])
