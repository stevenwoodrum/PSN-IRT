"""Figure-2-style grouped bars: final 2PL vs ordered 4PL (all metadata).

Reads only proposed_scores.csv in this folder (saved 3-seed results); no training.
Run from PSN-IRT:  python reports/proposed_4pl_20261108/build_figure.py
Same conventions as the checkpoint report's Figure 2: blue = held-out items
(whisker: SD over 3 training seeds), orange = unseen benchmarks (whisker: SD
across the 5 held-out benchmarks, each averaged over seeds), teal =
competition, marked "Not submitted" because neither model has a Codabench score.
"""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "psn-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
scores = pd.read_csv(OUT / "proposed_scores.csv")
MODELS = [("2pl_full", "2PL"), ("4pl_ordered_full", "4PL (c ≤ d)")]

rows = []
for model, label in MODELS:
    s = scores[(scores.model == model) & (scores.partition == "heldout") & (scores.scope == "all")]
    item = s[s.fold == "item_holdout"].equal_pair_Brier
    bench = s[s.fold != "item_holdout"].groupby("fold").equal_pair_Brier.mean()
    assert len(item) == 3 and len(bench) == 5, model
    rows.append(dict(model=model, label=label, item_mean=item.mean(), item_sd=item.std(ddof=1),
                     bench_mean=bench.mean(), bench_sd=bench.std(ddof=1), seeds=sorted(s.seed.unique())))
data = pd.DataFrame(rows)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(4.2, 3.6))
fig.subplots_adjust(left=.16, right=.97, bottom=.11, top=.79)
series = [("item_mean", "item_sd", "Held-out items", "#3268A8"),
          ("bench_mean", "bench_sd", "Unseen benchmarks", "#DA8A28"),
          (None, None, "Competition (Brier ALC)", "#16877E")]
width = .26
x = np.arange(len(data))
ax.set_axisbelow(True)
ax.grid(axis="y", color="#DEE3E8", linewidth=.6)
ax.axhline(.25, color="#4A5058", linestyle="--", linewidth=.9, zorder=3)
for j, (key, sd_key, name, color) in enumerate(series):
    for k, row in data.iterrows():
        pos = x[k] + (j - 1) * width
        if key is None:  # As in Figure 2's "Failed" slot: no hosted score exists.
            ax.text(pos, .018, "Not submitted", rotation=90, ha="center", va="bottom",
                    fontsize=6.8, color="#8E352D", weight="bold")
            continue
        ax.bar(pos, row[key], width=width * .94, color=color, zorder=2)
        ax.errorbar(pos, row[key], yerr=row[sd_key], fmt="none", ecolor="#303943",
                    elinewidth=.65, capsize=1.8, capthick=.65, zorder=4)
        ax.text(pos, row[key] + row[sd_key] + .008, f"{row[key]:.3f}", ha="center", fontsize=6.6)
ax.set_ylim(0, .45)
ax.set_yticks(np.arange(0, .451, .05))
ax.set_yticklabels([f"{v:.2f}" for v in np.arange(0, .451, .05)])
ax.tick_params(axis="y", labelsize=7, length=0)
ax.set_xticks(x, data.label, fontsize=8)
ax.tick_params(axis="x", length=0, pad=6)
ax.set_xlim(-.6, len(data) - .4)
ax.set_ylabel("Brier score (lower is better)", fontsize=7.5)
fig.text(.16, .975, "Approach 2: 2PL vs 4PL", fontsize=11, weight="bold", va="top")
fig.legend(handles=[Patch(facecolor=s[3], label=s[2]) for s in series]
           + [Line2D([0], [0], color="#4A5058", linestyle="--", linewidth=.9, label="Constant 0.5")],
           loc="upper left", bbox_to_anchor=(.145, .93), ncol=2, frameon=False, fontsize=7,
           handlelength=1.4, columnspacing=1.2)
fig.canvas.draw()
assert fig.legends[0].get_window_extent(fig.canvas.get_renderer()).x1 <= fig.bbox.width
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for text in fig.texts:
    box = text.get_window_extent(renderer)
    assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
fig.savefig(OUT / "final_2pl_vs_4pl.png", dpi=400, facecolor="white")
fig.savefig(OUT / "final_2pl_vs_4pl.pdf", facecolor="white")
plt.close(fig)
data.to_csv(OUT / "final_2pl_vs_4pl_data.csv", index=False)
print(data[["model", "item_mean", "item_sd", "bench_mean", "bench_sd"]].round(4).to_string(index=False))
