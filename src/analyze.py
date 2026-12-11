"""Metrics and CSV tables from results/predictions/*_preds.jsonl."""
import csv
import glob
import json
import re
from collections import defaultdict

import numpy as np

from common import DATASETS, cover_em, exact_match, extract_answer, f1_score, read_jsonl
from prompts import MODES
from retrieval import norm_entity

SYSTEMS = ["base", "answer", "cot", "path", "teacher"]
HOP = re.compile(r"\s*(<--\[(.+?)\]--|--\[(.+?)\]-->?)\s*")


def path_hops(text):
    hops = []
    chains = [c for line in re.findall(r"Path:\s*(.+)", text) for c in line.split(";")]
    for chain in chains:
        parts = HOP.split(chain)
        # split yields: ent, full, rel_back, rel_fwd, ent, ...
        ents = parts[0::4]
        for i in range(len(ents) - 1):
            hops.append((norm_entity(ents[i]), norm_entity(ents[i + 1])))
    return hops


def ent_match(a, b):
    return a == b or (len(a) > 3 and len(b) > 3 and (a in b or b in a))


def hop_supported(hop, edges):
    u, v = hop
    return any((ent_match(u, h) and ent_match(v, t)) or (ent_match(u, t) and ent_match(v, h)) for h, t, _ in edges)


def evaluate():
    res = {}
    for ds in DATASETS:
        ctx = {r["id"]: r for r in read_jsonl(f"data/{ds}_test_ctx.jsonl")}
        for f in glob.glob(f"results/predictions/{ds}_*_preds.jsonl"):
            sysname = f.split(f"{ds}_")[1].rsplit("_preds", 1)[0]
            by_mode = defaultdict(list)
            for p in read_jsonl(f):
                by_mode[p["mode"]].append(p)
            for mode, preds in by_mode.items():
                em, f1, acc, sup, tot, lat, types = [], [], [], 0, 0, [], defaultdict(list)
                for p in preds:
                    c = ctx[p["id"]]
                    a = extract_answer(p["output"])
                    em.append(exact_match(a, c["answer"]))
                    f1.append(f1_score(a, c["answer"]))
                    acc.append(cover_em(a, c["answer"]))
                    types[c["type"]].append(acc[-1])
                    hops = path_hops(p["output"])
                    tot += len(hops)
                    sup += sum(hop_supported(h, c["graph_edges"]) for h in hops)
                    if p["gen_s"] is not None:
                        t_ret = {"none": 0, "rag": c["t_rag"], "graph": c["t_rag"] + c["t_graph"]}[mode]
                        lat.append(p["gen_s"] + t_ret)
                res[(ds, sysname, mode)] = {
                    "EM": 100 * np.mean(em), "F1": 100 * np.mean(f1), "Acc": 100 * np.mean(acc),
                    "path_prec": 100 * sup / tot if tot else None, "hops": tot,
                    "latency": float(np.mean(lat)) if lat else None,
                    "by_type": {k: 100 * np.mean(v) for k, v in types.items()},
                }
    with open("results/metrics.json", "w") as fh:
        json.dump({"|".join(k): v for k, v in res.items()}, fh, indent=1)
    return res


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def r1(x):
    return "" if x is None else round(x, 1)


def main_table(res):
    rows = []
    for s in SYSTEMS:
        for m in MODES:
            row = [s, m]
            for ds in DATASETS:
                x = res[(ds, s, m)]
                row += [r1(x["Acc"]), r1(x["EM"]), r1(x["F1"]), r1(x["path_prec"])]
            row.append(round(np.mean([res[(ds, s, m)]["latency"] for ds in DATASETS]), 3))
            rows.append(row)
    header = ["system", "retrieval"] + [f"{ds}_{k}" for ds in DATASETS for k in ("Acc", "EM", "F1", "path_precision")] + ["latency_s"]
    write_csv("results/table_main.csv", header, rows)


def type_table(res):
    rows = []
    for ds in DATASETS:
        types = sorted(res[(ds, "base", "graph")]["by_type"])
        for t in types:
            rows.append([ds, t] + [r1(res[(ds, s, "graph")]["by_type"][t]) for s in SYSTEMS])
    write_csv("results/table_f1_by_question_type.csv", ["dataset", "type"] + [f"{s}_graphrag_Acc" for s in SYSTEMS], rows)


def retrieval_table():
    rows = []
    for ds in DATASETS:
        r = read_jsonl(f"data/{ds}_test_ctx.jsonl")
        kept = len(read_jsonl(f"data/{ds}_train_targets.jsonl"))
        rows.append([
            ds, len(r), kept,
            round(np.mean([len({e for ed in x["graph_edges"] for e in ed[:2]}) for x in r]), 1),
            round(np.mean([len(x["graph_edges"]) for x in r]), 1),
            round(np.mean([p.count("--[") for x in r for p in x["graph_paths"]]), 2),
            r1(100 * np.mean([any(x["answer"].lower() in p.lower() for p in x["graph_paths"]) for x in r])),
            r1(100 * np.mean([x["answer"].lower() in x["rag_ctx"].lower() for x in r])),
            round(1000 * np.mean([x["t_rag"] for x in r]), 1),
            round(1000 * np.mean([x["t_graph"] for x in r]), 1),
        ])
    write_csv("results/table_graph_retrieval_stats.csv",
              ["dataset", "test_questions", "train_targets_kept", "nodes", "edges", "path_hops",
               "answer_in_paths_pct", "answer_in_passages_pct", "rag_ms", "graph_ms"], rows)


if __name__ == "__main__":
    res = evaluate()
    main_table(res)
    type_table(res)
    retrieval_table()
    print("ok")
