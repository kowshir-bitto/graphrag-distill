"""Methodology diagram (two-column width): pipeline stages on top, inference flow below."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "Nimbus Roman", "pdf.fonttype": 42, "ps.fonttype": 42})
INK, INK2, LINE = "#111111", "#55544f", "#222222"
BLUE, LBLUE, ORANGE, RED, PANEL = "#2a78d6", "#8fbaf0", "#eb6834", "#c0392b", "#f4f4f2"

fig = plt.figure(figsize=(7.16, 3.4))
ax = fig.add_axes([0, 0, 1, 1])
W, H = 210, 99
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, w, h, fill="white", lw=0.9, r=2.2, ec=LINE, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=1))


def text(x, y, s, size=6.6, color=INK, style="normal", weight="normal", ha="center", rot=0):
    ax.text(x, y, s, fontsize=size, color=color, style=style, weight=weight, ha=ha, va="center",
            rotation=rot, zorder=5)


def arrow(x0, y0, x1, y1, color=LINE, ls="-", lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=color,
                                 linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=4))


def dashed(x0, x1, y):
    ax.plot([x0, x1], [y, y], color="#9a9993", linewidth=0.5, linestyle=(0, (2, 2)), zorder=2)


def nn_icon(cx, cy, s=1.0):
    layers = [(-6, [-4, 0, 4], BLUE), (0, [-6, -2, 2, 6], LBLUE), (6, [-3, 3], ORANGE)]
    pts = [[(cx + dx * s, cy + y * s) for y in ys] for dx, ys, _ in layers]
    for a, b in zip(pts, pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#b8c4d6", linewidth=0.35, zorder=2)
    for (_, _, c), ps in zip(layers, pts):
        for p in ps:
            ax.add_patch(Circle(p, 1.15 * s, facecolor=c, edgecolor="#1d3f73" if c != ORANGE else "#9c3f17",
                                linewidth=0.4, zorder=4))


def graph_icon(cx, cy, s=1.0, path=True):
    nodes = {"a": (-7, 3), "b": (-2, 6), "c": (-3, -2), "d": (3, 2), "e": (7, 6), "f": (6, -4), "g": (0, -7)}
    edges = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e"), ("d", "f"), ("c", "g"), ("g", "f")]
    hl = {("a", "c"), ("c", "d"), ("d", "e")} if path else set()
    for u, v in edges:
        (x0, y0), (x1, y1) = nodes[u], nodes[v]
        on = (u, v) in hl
        ax.plot([cx + x0 * s, cx + x1 * s], [cy + y0 * s, cy + y1 * s], color=ORANGE if on else "#9fb3cc",
                linewidth=1.1 if on else 0.6, zorder=3)
    on_path = {"a", "c", "d", "e"} if path else set()
    for k, (x, y) in nodes.items():
        ax.add_patch(Circle((cx + x * s, cy + y * s), 1.2 * s, facecolor=ORANGE if k in on_path else BLUE,
                            edgecolor="white", linewidth=0.5, zorder=4))


def doc_icon(cx, cy, s=1.0):
    for i, off in enumerate([2.4, 1.2, 0]):
        x, y = cx - 5 * s + off * s, cy - 6.5 * s + off * s
        ax.add_patch(Rectangle((x, y), 10 * s, 13 * s, facecolor="white", edgecolor=LINE, linewidth=0.6, zorder=3 + i))
    for j in range(5):
        y = cy + 3.5 * s - j * 2.4 * s
        ax.plot([cx - 3.2 * s, cx + (3.2 if j % 2 == 0 else 1.2) * s], [y, y], color="#9a9993", linewidth=0.6, zorder=6)


def bars_icon(cx, cy, s=1.0):
    for i, (h, c) in enumerate([(3, LBLUE), (5, LBLUE), (11, ORANGE), (6, LBLUE)]):
        ax.add_patch(Rectangle((cx + (i * 2.6 - 5) * s, cy - 6 * s), 2.0 * s, h * s, facecolor=c,
                               edgecolor="#1d3f73", linewidth=0.4, zorder=4))
    ax.plot([cx - 6 * s, cx + 6 * s], [cy - 6 * s, cy - 6 * s], color=LINE, linewidth=0.7, zorder=5)


def q_icon(cx, cy, s=1.0):
    ax.add_patch(Circle((cx, cy), 6.5 * s, facecolor="#e4eefb", edgecolor=BLUE, linewidth=0.9, zorder=3))
    text(cx, cy + 0.2, "?", size=13 * s, color=BLUE, weight="bold")


def answer_icon(cx, cy, s=1.0):
    ax.add_patch(FancyBboxPatch((cx - 7 * s, cy - 5 * s), 14 * s, 10 * s, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="white", edgecolor=LINE, linewidth=0.6, zorder=3))
    for j, (x0, x1, c) in enumerate([(-5, -1, ORANGE), (0, 5, ORANGE), (-5, 3, "#9a9993")]):
        y = cy + 2.2 * s - j * 2.6 * s
        ax.plot([cx + x0 * s, cx + x1 * s], [y, y], color=c, linewidth=1.0, zorder=4)
    ax.add_patch(FancyBboxPatch((cx - 5 * s, cy - 4.4 * s), 6 * s, 1.9 * s, boxstyle="round,pad=0,rounding_size=0.5",
                                facecolor=BLUE, edgecolor="none", zorder=4))


def check_icon(cx, cy, s=1.0):
    graph_icon(cx - 1.5 * s, cy, 0.62 * s)
    ax.add_patch(Circle((cx + 5 * s, cy - 4 * s), 3.1 * s, facecolor="#1baf7a", edgecolor="white", linewidth=0.6, zorder=6))
    ax.plot([cx + 3.6 * s, cx + 4.7 * s, cx + 6.6 * s], [cy - 4 * s, cy - 5.2 * s, cy - 2.6 * s],
            color="white", linewidth=1.0, zorder=7, solid_capstyle="round")


# ---------------- top: training pipeline ----------------
TOP_Y, TOP_H, HEAD_Y = 53, 34, 93
MID = TOP_Y + TOP_H / 2
cols = [  # x, w, header
    (2, 25, "Datasets"), (31, 31, "Graph Construction"), (66, 32, "Retrieval"),
    (102, 34, "Teacher Supervision"), (140, 30, "Distillation"), (174, 34, "Evaluation"),
]
for x, w, h in cols:
    text(x + w / 2, HEAD_Y, h, size=8.6)

# 1 datasets (no frame, like an input)
x, w, _ = cols[0]
doc_icon(x + w / 2, MID + 5, 1.05)
text(x + w / 2, MID - 9.5, "HotpotQA", size=6.8)
text(x + w / 2, MID - 13.5, "2WikiMultiHopQA", size=6.8)
text(x + w / 2, MID - 17.5, "(600 train / 400 test)", size=5.6, style="italic", color=INK2)

# 2 graph construction
x, w, _ = cols[1]
box(x, TOP_Y, w, TOP_H)
graph_icon(x + w / 2, TOP_Y + 25, 0.95, path=False)
text(x + w / 2, TOP_Y + 13.5, "LLM triple extraction", size=6.4)
text(x + w / 2, TOP_Y + 9.2, "(head | relation | tail)", size=5.6, style="italic", color=INK2)
text(x + w / 2, TOP_Y + 4.6, "Entity normalisation", size=6.4)

# 3 retrieval (two halves)
x, w, _ = cols[2]
box(x, TOP_Y, w, TOP_H)
text(x + w / 2, TOP_Y + 30, "Passage RAG", size=5.8, style="italic", color=INK2)
text(x + w / 2, TOP_Y + 25.6, "BGE-small, top-3", size=6.4)
dashed(x + 3, x + w - 3, TOP_Y + 21)
text(x + w / 2, TOP_Y + 17, "Graph paths", size=5.8, style="italic", color=INK2)
text(x + w / 2, TOP_Y + 12.6, "Seed entities", size=6.4)
text(x + w / 2, TOP_Y + 8.6, "Beam search, ≤3 hops", size=6.4)
text(x + w / 2, TOP_Y + 4.6, "Top-6 diverse paths", size=6.4)

# 4 teacher supervision: teacher icon + three vertical strips (one per target format)
x, w, _ = cols[3]
box(x, TOP_Y, w, TOP_H)
nn_icon(x + 8.5, TOP_Y + 21, 0.95)
text(x + 8.5, TOP_Y + 8.5, "Teacher", size=6.2)
text(x + 8.5, TOP_Y + 4.8, "26B MoE", size=5.6, style="italic", color=INK2)
for i, (lbl, hl) in enumerate([("Answer-only", False), ("Plain CoT", False), ("Graph path", True)]):
    sx = x + 17.5 + i * 5.3
    ax.add_patch(FancyBboxPatch((sx, TOP_Y + 3), 4.2, TOP_H - 6, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#fdeee6" if hl else "white", edgecolor=ORANGE if hl else LINE,
                                linewidth=0.8, zorder=3))
    text(sx + 2.1, TOP_Y + TOP_H / 2, lbl, size=5.9, rot=90, color=INK)

# 5 distillation (student, highlighted like the proposed model)
x, w, _ = cols[4]
box(x, TOP_Y, w, TOP_H)
nn_icon(x + w / 2, TOP_Y + 24.5, 0.8)
ax.add_patch(FancyBboxPatch((x + 3.5, TOP_Y + 10.3), w - 7, 5.6, boxstyle="round,pad=0,rounding_size=2.8",
                            facecolor="#fdeee6", edgecolor=ORANGE, linewidth=0.9, zorder=3))
text(x + w / 2, TOP_Y + 13.1, "Student 1.5B", size=7, weight="bold")
text(x + w / 2, TOP_Y + 6.6, "LoRA, r = 16", size=6.2)
text(x + w / 2, TOP_Y + 3.0, "× 3 contexts per question", size=5.4, style="italic", color=INK2)

# 6 evaluation (two-column metric grid like the reference)
x, w, _ = cols[5]
box(x, TOP_Y, w, TOP_H)
for i, (a, b) in enumerate([("EM", "F1"), ("Path precision", ""), ("Latency", "Speed-up")]):
    y = TOP_Y + 28.5 - i * 6.5
    if b:
        text(x + w * 0.3, y, a, size=6.4)
        text(x + w * 0.75, y, b, size=6.4)
    else:
        text(x + w / 2, y, a, size=6.4)
dashed(x + 3, x + w - 3, TOP_Y + 10)
text(x + w / 2, TOP_Y + 5.2, "Paired bootstrap", size=6.4)

# arrows between top stages
for (x0, w0, _), (x1, _, _) in zip(cols, cols[1:]):
    arrow(x0 + w0 + 0.6, MID, x1 - 0.6, MID)

# ---------------- bottom: inference panel ----------------
PY, PH = 2, 38
box(3, PY, W - 6, PH, fill=PANEL, lw=0.8, r=3)
text(7, PY + PH - 3.8, "Inference & Faithfulness", size=8.2, ha="left")

steps = [  # label, sublabel, icon
    ("Question", "(multi-hop)", q_icon),
    ("Context", "(none · RAG · graph)", lambda cx, cy, s: graph_icon(cx, cy, 0.75 * s)),
    ("Distilled Student", "(LoRA adapter)", lambda cx, cy, s: nn_icon(cx, cy, 0.78 * s)),
    ("Path + Answer", "(rationale)", answer_icon),
    ("Faithfulness", "(hops in graph?)", check_icon),
    ("Scores", "(EM · F1 · latency)", bars_icon),
]
n = len(steps)
bw, bh = 15, 15
xs = [12 + i * (W - 24 - bw) / (n - 1) for i in range(n)]
by = PY + 13
for (lbl, sub, icon), bx in zip(steps, xs):
    box(bx, by, bw, bh, fill="white", lw=0.8, r=2)
    icon(bx + bw / 2, by + bh / 2, 0.85)
    text(bx + bw / 2, by - 4.2, lbl, size=6.8)
    text(bx + bw / 2, by - 8.4, sub, size=5.6, style="italic", color=INK2)
for a, b in zip(xs, xs[1:]):
    arrow(a + bw + 0.6, by + bh / 2, b - 0.6, by + bh / 2)

# trained adapter: student -> inference student
sx = cols[4][0] + cols[4][1] / 2
tx = xs[2] + bw / 2
BLK, REDY = 47.5, 44.5
ax.plot([sx, sx], [TOP_Y - 0.4, BLK], color=LINE, linewidth=0.9, zorder=4)
ax.plot([sx, tx], [BLK, BLK], color=LINE, linewidth=0.9, zorder=4)
ax.plot([tx, tx], [REDY + 1.3, REDY - 1.3], color="white", linewidth=3.2, zorder=3.5)  # bridge over red link
arrow(tx, BLK, tx, by + bh + 0.6)
text(sx + 1.8, 50.3, "trained adapters", size=6, style="italic", color=INK2, ha="left")

# graph edges: construction -> faithfulness check (dashed red, like Grad-CAM link)
gx = cols[1][0] + cols[1][1] / 2
fx = xs[4] + bw / 2
ax.plot([gx, gx], [TOP_Y - 0.4, REDY], color=RED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
ax.plot([gx, fx], [REDY, REDY], color=RED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
ax.plot([fx, fx], [REDY, by + bh + 2], color=RED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
arrow(fx, by + bh + 2.2, fx, by + bh + 0.6, color=RED, lw=0.8)
text(gx + 1.8, 49, "graph edges", size=6, style="italic", color=RED, ha="left")

fig.savefig("results/fig1_method.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("results/fig1_method.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("ok")
