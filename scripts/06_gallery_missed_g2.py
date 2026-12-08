"""Picture gallery: the real G2 nuclei that pretrained Cellpose missed, next to
real G2 nuclei it found and measured correctly, so a biologist can judge by eye
what the missed ones are (for example, cells in mitosis).

Orange = the human outline of the nucleus in the centre.
Blue   = every Cellpose outline in the crop.
Each crop has its own contrast so the DNA texture is visible; the caption
gives its real brightness and size relative to a typical nucleus in the same image.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import ROOT, load_image, load_truth, split_names  # noqa: E402
from measure import g2_fates, whole_nucleus_ids  # noqa: E402

METHOD = "cellpose_pretrained"
HALF = 32                 # crops are 64 x 64 pixels
COLS = 6
N_CORRECT = 12            # random sample of correctly found G2 nuclei to compare with
HUMAN, CELLPOSE = "#E69F00", "#56B4E9"   # orange / blue, colour-blind safe

nuclei = {"missed": [], "found, measured as G2": []}
for name in split_names("test"):
    image, truth = load_image(name), load_truth(name)
    pred = np.load(ROOT / "data" / "predictions" / METHOD / f"{name}.npy")
    result = g2_fates(image, truth, pred)
    if result is None:
        continue
    whole = whole_nucleus_ids(truth)
    peak = ndi.labeled_comprehension(image, truth, whole, lambda v: np.percentile(v, 99),
                                     float, 0)
    area = ndi.sum(np.ones_like(truth), truth, whole)
    typical_peak, typical_area = np.median(peak), np.median(area)
    for t, fate in result[2].items():
        if fate in nuclei:
            i = np.searchsorted(whole, t)
            nuclei[fate].append(dict(name=name, t=t, image=image, truth=truth, pred=pred,
                                     bright=peak[i] / typical_peak,
                                     size=area[i] / typical_area))

rng = np.random.default_rng(0)
correct = nuclei["found, measured as G2"]
correct = [correct[i] for i in sorted(rng.choice(len(correct), N_CORRECT, replace=False))]
groups = [(f"Missed by Cellpose ({len(nuclei['missed'])} real G2 nuclei, all shown)",
           sorted(nuclei["missed"], key=lambda n: -n["bright"])),
          (f"Found and measured correctly (random {N_CORRECT} of {len(nuclei['found, measured as G2'])})",
           correct)]


def crop(array, cy, cx):
    padded = np.pad(array, HALF, mode="constant")
    return padded[cy:cy + 2 * HALF, cx:cx + 2 * HALF]


rows = [int(np.ceil(len(g) / COLS)) for _, g in groups]
fig = plt.figure(figsize=(COLS * 1.6, sum(rows) * 1.85 + 1.4))
subfigs = fig.subfigures(len(groups), 1, height_ratios=rows)
for subfig, (title, group), n_rows in zip(subfigs, groups, rows):
    subfig.suptitle(title, fontsize=11, x=0.02, ha="left")
    axes = subfig.subplots(n_rows, COLS, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, n in zip(axes.ravel(), group):
        cy, cx = (int(round(c)) for c in ndi.center_of_mass(n["truth"] == n["t"]))
        img = crop(n["image"], cy, cx)
        ax.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=img.max())
        ax.contour(crop(n["truth"] == n["t"], cy, cx), levels=[0.5], colors=HUMAN,
                   linewidths=1.2)
        pred = crop(n["pred"], cy, cx)
        for p in np.unique(pred[pred > 0]):
            ax.contour(pred == p, levels=[0.5], colors=CELLPOSE, linewidths=0.8)
        ax.set_title(f"bright ×{n['bright']:.1f}  size ×{n['size']:.1f}\n{n['name'][8:15]}",
                     fontsize=7)
fig.text(0.02, 0.005, "Orange: human outline.  Blue: Cellpose outlines.  "
         "Contrast is set per crop; 'bright' and 'size' are relative to a typical "
         "nucleus in the same image.", fontsize=7.5)

out = ROOT / "results" / "figures" / "02_missed_g2_gallery.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out, "| missed:", len(nuclei["missed"]))
