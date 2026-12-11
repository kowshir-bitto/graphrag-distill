"""Vanilla dense RAG and graph-path retrieval over each question's paragraphs.

Writes data/{ds}_{split}_ctx.jsonl with both contexts, the retrieved paths, the
question graph's edges (for faithfulness scoring) and per-query retrieval time.
"""
import glob
import hashlib
import math
import re
import time

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

from common import DATASETS, read_jsonl, write_jsonl

EMB_PATH = glob.glob("/home/bitto/.cache/huggingface/hub/models--unsloth--bge-small-en-v1.5/snapshots/*/")[0]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RAG_TOP_K = 3
SEEDS, BEAM, MAX_HOPS, TOP_PATHS = 6, 24, 3, 6


def norm_entity(s):
    s = re.sub(r"\s*\(.*?\)\s*", " ", s.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def para_key(p):
    return hashlib.md5((p["title"] + "\n" + p["text"]).encode()).hexdigest()


def build_graph(q, cache):
    g = nx.MultiDiGraph()
    for p in q["paragraphs"]:
        for h, r, t in cache.get(para_key(p), {}).get("triples", []):
            hn, tn = norm_entity(h), norm_entity(t)
            if hn and tn and hn != tn and "|" not in t:
                g.add_node(hn, label=h)
                g.add_node(tn, label=t)
                g.add_edge(hn, tn, rel=r)
    return g


def fmt_path(g, hops):
    parts = [g.nodes[hops[0][0]]["label"]]
    for u, v, r, fwd in hops:
        parts.append(f"--[{r}]-->" if fwd else f"<--[{r}]--")
        parts.append(g.nodes[v]["label"])
    return " ".join(parts)


class Retriever:
    def __init__(self):
        self.emb = SentenceTransformer(EMB_PATH, device="cuda")

    def encode(self, texts, query=False):
        if query:
            texts = [QUERY_PREFIX + t for t in texts]
        return self.emb.encode(texts, normalize_embeddings=True, batch_size=128, show_progress_bar=False)

    def rag(self, q):
        qv = self.encode([q["question"]], query=True)[0]
        pv = self.encode([f'{p["title"]}: {p["text"]}' for p in q["paragraphs"]])
        top = np.argsort(-(pv @ qv))[:RAG_TOP_K]
        return "\n".join(f'[{i+1}] {q["paragraphs"][j]["title"]}: {q["paragraphs"][j]["text"]}' for i, j in enumerate(top))

    def graph_paths(self, q, g):
        if g.number_of_edges() == 0:
            return []
        qv = self.encode([q["question"]], query=True)[0]
        nodes = list(g.nodes)
        nsim = dict(zip(nodes, self.encode([g.nodes[n]["label"] for n in nodes]) @ qv))
        qn = norm_entity(q["question"])
        # seeds: entities mentioned verbatim in the question, then the most similar nodes
        mentioned = [n for n in nodes if len(n) > 3 and n in qn]
        ranked = list(dict.fromkeys(mentioned + sorted(nodes, key=lambda n: -nsim[n])))

        edges = [(u, v, d["rel"]) for u, v, d in g.edges(data=True)]
        esim = dict(zip(edges, self.encode([f"{g.nodes[u]['label']} {r} {g.nodes[v]['label']}" for u, v, r in edges]) @ qv))

        def neighbours(n):
            for u, v, r in edges:
                if u == n:
                    yield (u, v, r, True), esim[(u, v, r)]
                elif v == n:
                    yield (v, u, r, False), esim[(u, v, r)]

        # attribute values (only incoming edges, shared by several entities, e.g. "american")
        # may end a path but are not traversed through
        terminal = {n for n in nodes if g.out_degree(n) == 0 and g.in_degree(n) >= 2}
        # seeds: question entities first, attribute values last
        seeds = sorted(ranked, key=lambda n: n in terminal)[:SEEDS]

        def score(sims):
            return sum(sims) / math.sqrt(len(sims))

        beam = [([], [], s) for s in seeds]  # (hops, sims, current node)
        done = []
        for _ in range(MAX_HOPS):
            nxt = []
            for hops, sims, cur in beam:
                if hops and cur in terminal:
                    continue
                seen = {hops[0][0]} | {h[1] for h in hops} if hops else {cur}
                for hop, s in neighbours(cur):
                    if hop[1] not in seen:
                        nxt.append((hops + [hop], sims + [s], hop[1]))
            nxt.sort(key=lambda x: -score(x[1]))
            beam = nxt[:BEAM]
            done += beam
        done.sort(key=lambda x: -score(x[1]))
        out, used = [], set()
        for hops, _, _ in done:
            sig = frozenset((min(h[0], h[1]), max(h[0], h[1]), h[2]) for h in hops)
            # keep paths diverse: at most half of a path's edges may be shared with a chosen path
            if not any(len(sig & u) > len(sig) / 2 for u in used):
                used.add(sig)
                out.append(fmt_path(g, hops))
            if len(out) == TOP_PATHS:
                break
        return out


def main():
    cache = {r["key"]: r for r in read_jsonl("data/triples_cache.jsonl")}
    ret = Retriever()
    for ds in DATASETS:
        for split in ["train", "test"]:
            rows = []
            for q in read_jsonl(f"data/{ds}_{split}.jsonl"):
                t0 = time.perf_counter()
                rag_ctx = ret.rag(q)
                t1 = time.perf_counter()
                g = build_graph(q, cache)
                paths = ret.graph_paths(q, g)
                t2 = time.perf_counter()
                rows.append({
                    "id": q["id"], "question": q["question"], "answer": q["answer"], "type": q["type"],
                    "rag_ctx": rag_ctx, "graph_paths": paths,
                    "graph_edges": [[u, v, d["rel"]] for u, v, d in g.edges(data=True)],
                    "t_rag": t1 - t0, "t_graph": t2 - t1,
                })
            write_jsonl(f"data/{ds}_{split}_ctx.jsonl", rows)
            print(ds, split, len(rows), "mean paths", np.mean([len(r["graph_paths"]) for r in rows]), flush=True)


if __name__ == "__main__":
    main()
