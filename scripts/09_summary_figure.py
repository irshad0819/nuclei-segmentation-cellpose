"""Summary figure: where each method's G2 count goes wrong, from the two tables
written by 05_g2_fates.py.

Above zero: G2 calls that are not real G2 nuclei (fake G2 added).
Below zero: real G2 nuclei that were not called G2 (real G2 lost).
The diamond is the net error: measured G2 cells minus real G2 cells.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import ROOT  # noqa: E402

fates = pd.read_csv(ROOT / "results" / "g2_fates_true_nuclei.csv", index_col=0)
calls = pd.read_csv(ROOT / "results" / "g2_fates_calls.csv", index_col=0)
methods = {"baseline": "Classical\nthreshold + watershed",
           "cellpose_pretrained": "Cellpose\ndefault settings",
           "cellpose_brightness": "Cellpose\nbrightness chosen\non validation"}

# Four causes, each with what it adds (+) and what it removes (-).
causes = {
    "Merged: 2+ nuclei glued into one": (
        calls.loc["2+ nuclei glued together"], fates.loc["glued to a neighbour"]),
    "DNA measured wrong (or cut by edge)": (
        calls.loc["a real nucleus measured too high"] + calls.loc["a nucleus cut by the image edge"],
        fates.loc["found, measured too low"] + fates.loc["found, measured too high"]
        + fates.loc["outline touches edge or too small"]),
    "Split: one nucleus cut in two": (0 * fates.loc["cut in two"], fates.loc["cut in two"]),
    "Missed: no object drawn": (0 * fates.loc["missed"], fates.loc["missed"]),
}
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed order, colour-blind checked
TEXT, MUTED = "#191919", "#666666"

fig, ax = plt.subplots(figsize=(9.6, 4.8))
x = range(len(methods))
up = pd.Series(0, index=list(methods))
down = pd.Series(0, index=list(methods))
for (name, (add, lose)), colour in zip(causes.items(), COLOURS):
    add, lose = add[list(methods)], lose[list(methods)]
    ax.bar(x, add, 0.5, bottom=up, color=colour, edgecolor="white", linewidth=2, label=name)
    ax.bar(x, -lose, 0.5, bottom=-down, color=colour, edgecolor="white", linewidth=2)
    up, down = up + add, down + lose

net = up - down
ax.scatter(x, net, marker="D", s=70, color=TEXT, zorder=3, edgecolor="white", linewidth=1.5,
           label="Net error (measured minus real G2)")
for i, m in enumerate(methods):
    ax.text(i + 0.3, net[m], f"net {net[m]:+d}", va="center", ha="left", fontsize=9,
            color=TEXT, fontweight="bold")
    ax.annotate(f"+{up[m]}", (i, up[m]), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.annotate(f"-{down[m]}", (i, -down[m]), xytext=(0, -4), textcoords="offset points",
                ha="center", va="top", fontsize=8.5, color=MUTED)

ax.axhline(0, color=TEXT, linewidth=0.8)
ax.set_xticks(list(x), list(methods.values()), fontsize=9)
ax.set_ylabel("G2 cells   (below 0: real G2 lost,  above 0: fake G2 added)", color=TEXT, fontsize=9)
ax.set_ylim(-down.max() * 1.25, up.max() * 1.25)
ax.set_xlim(-0.5, len(methods) - 0.1)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#999999")
ax.tick_params(colors=TEXT)
total = int(fates.loc["TOTAL real G2 nuclei"].iloc[0])
ax.set_title(f"Where the G2 count goes wrong (50 test images, {total} real G2 nuclei)",
             fontsize=11, color=TEXT, loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8.5)
fig.tight_layout()

out = ROOT / "results" / "figures" / "03_g2_error_sources.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", out)
print(pd.DataFrame({"added": up, "lost": down, "net": net}).to_string())
