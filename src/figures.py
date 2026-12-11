"""Paper figures from results/metrics.json and results/significance.json."""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({
    "font.family": "Nimbus Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": "#b9b8b2", "axes.linewidth": 0.6, "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#ecebe6", "#ffffff"

SYSTEMS = ["base", "answer", "cot", "path", "teacher"]
LABEL = {"base": "Student", "answer": "KD answer", "cot": "KD CoT", "path": "KD path", "teacher": "Teacher 26B"}
COLOR = {"base": "#2a78d6", "answer": "#eb6834", "cot": "#1baf7a", "path": "#eda100", "teacher": "#e87ba4"}
MARK = {"base": "o", "answer": "s", "cot": "^", "path": "D", "teacher": "P"}
MODES = ["none", "rag", "graph"]
MODE = {"none": "No retrieval", "rag": "Passage RAG", "graph": "GraphRAG"}
DS = {"hotpot": "HotpotQA", "2wiki": "2WikiMultiHopQA"}

M = {tuple(k.split("|")): v for k, v in json.load(open("results/metrics.json")).items()}
SIG = json.load(open("results/significance.json"))


def avg(sys, mode, key):
    return np.mean([M[(ds, sys, mode)][key] for ds in DS])


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def data_csv(name, header, rows):
    with open(f"results/{name}_data.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def save(fig, name):
    fig.savefig(f"results/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"results/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


LABEL_POS = {  # (dx, dy, ha) offsets for the GraphRAG point label
    "base": (-7, 0, "right"), "answer": (0, 8, "center"), "cot": (-7, 4, "right"),
    "path": (7, 0, "left"), "teacher": (0, 15, "center"),
}


def fig_acc_latency():
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for s in SYSTEMS:
        xs = [avg(s, m, "latency") for m in MODES]
        ys = [avg(s, m, "Acc") for m in MODES]
        ax.plot(xs, ys, color=COLOR[s], linewidth=1.0, alpha=0.45, zorder=2)
        for m, x, y in zip(MODES, xs, ys):
            filled = m == "graph"
            ax.scatter(x, y, s=30 if filled else 20, marker=MARK[s], zorder=3, linewidth=1.1,
                       facecolor=COLOR[s] if filled else SURF, edgecolor=COLOR[s])
        dx, dy, ha = LABEL_POS[s]
        ax.annotate(LABEL[s], (xs[2], ys[2]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=6.3, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(0.09, 16)
    ax.set_ylim(10, 70)
    ax.set_xlabel("Seconds per question (log)")
    ax.set_ylabel("Acc")
    clean(ax, grid="both")
    # mode key: hollow = without graph, filled = GraphRAG
    ax.scatter([], [], marker="o", facecolor=SURF, edgecolor=INK2, s=18, label="None / RAG")
    ax.scatter([], [], marker="o", facecolor=INK2, edgecolor=INK2, s=22, label="GraphRAG")
    ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    save(fig, "fig2_acc_latency")
    data_csv("fig2_acc_latency", ["system", "retrieval", "mean_Acc", "mean_latency_s"],
             [[s, m, round(avg(s, m, "Acc"), 2), round(avg(s, m, "latency"), 3)] for s in SYSTEMS for m in MODES])


def sig(ds, a, b):
    for r in SIG:
        if r["dataset"] == ds and r["A"] == a and r["B"] == b:
            return r
    return None


def fig_graph_gain():
    """Dumbbell: passage RAG -> GraphRAG, per system and dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
    ys = np.arange(len(SYSTEMS))[::-1]
    for ax, ds in zip(axes, DS):
        for y, s in zip(ys, SYSTEMS):
            r, g = M[(ds, s, "rag")]["Acc"], M[(ds, s, "graph")]["Acc"]
            ax.plot([r, g], [y, y], color=COLOR[s], linewidth=1.6, alpha=0.5, solid_capstyle="round")
            ax.scatter(r, y, s=22, facecolor=SURF, edgecolor=COLOR[s], linewidth=1.1, zorder=3)
            ax.scatter(g, y, s=26, facecolor=COLOR[s], edgecolor=COLOR[s], zorder=3)
            st = sig(ds, f"{s}/graph", f"{s}/rag")
            star = "*" if st and st["p"] < 0.05 else ""
            ax.text(max(r, g) + 2, y, f"{g - r:+.1f}{star}", va="center", fontsize=6, color=INK)
        ax.set_title(DS[ds], fontsize=7, color=INK, pad=3, loc="left")
        ax.set_xlim(25, 82)
        ax.set_xticks([30, 50, 70])
        clean(ax, grid="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([LABEL[s] for s in SYSTEMS])
    fig.text(0.99, 0.995, "○ passage RAG   ● GraphRAG   * p < 0.05", ha="right", va="bottom",
             fontsize=6, color=INK2)
    for ax in axes:
        ax.set_xlabel("Acc", fontsize=6.5)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig3_graph_gain")
    rows = []
    for ds in DS:
        for s in SYSTEMS:
            st = sig(ds, f"{s}/graph", f"{s}/rag")
            r, g = M[(ds, s, "rag")]["Acc"], M[(ds, s, "graph")]["Acc"]
            rows.append([ds, s, round(r, 2), round(g, 2), round(g - r, 2), round(st["p"], 4) if st else ""])
    data_csv("fig3_graph_gain", ["dataset", "system", "rag_Acc", "graphrag_Acc", "delta", "p_value"], rows)


def fig_faithfulness():
    fig, ax = plt.subplots(figsize=(3.45, 1.55))
    x = np.arange(len(MODES))
    w = 0.34
    for i, (ds, c) in enumerate(zip(DS, ["#2a78d6", "#eb6834"])):
        vals = [M[(ds, "path", m)]["path_prec"] for m in MODES]
        bars = ax.bar(x + (i - 0.5) * (w + 0.03), vals, w, color=c, label=DS[ds], zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([MODE[m] for m in MODES])
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel("Hops found in graph (%)")
    clean(ax)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=2, handlelength=1, borderaxespad=0)
    save(fig, "fig4_faithfulness")
    data_csv("fig4_faithfulness", ["dataset", "retrieval", "path_precision_pct", "hops"],
             [[ds, m, round(M[(ds, "path", m)]["path_prec"], 2), M[(ds, "path", m)]["hops"]] for ds in DS for m in MODES])


def fig_grid():
    """Supervision x retrieval F1 heatmaps (sequential blue)."""
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True)
    for ax, ds in zip(axes, DS):
        Z = np.array([[M[(ds, s, m)]["Acc"] for m in MODES] for s in SYSTEMS])
        ax.imshow(Z, cmap=cmap, vmin=10, vmax=72, aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                ax.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=6.3,
                        color="#ffffff" if Z[i, j] > 45 else INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["None", "RAG", "Graph"])
        ax.set_title(DS[ds], fontsize=7, color=INK, pad=3)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        # white gaps between cells
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SYSTEMS)), minor=True)
        ax.grid(which="minor", color=SURF, linewidth=1.5)
        ax.tick_params(which="minor", length=0)
    axes[0].set_yticks(range(len(SYSTEMS)))
    axes[0].set_yticklabels([LABEL[s] for s in SYSTEMS])
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig5_grid")
    data_csv("fig5_grid", ["dataset", "system", "retrieval", "Acc"],
             [[ds, s, m, round(M[(ds, s, m)]["Acc"], 2)] for ds in DS for s in SYSTEMS for m in MODES])


if __name__ == "__main__":
    fig_acc_latency()
    fig_graph_gain()
    fig_faithfulness()
    fig_grid()
    print("ok")
