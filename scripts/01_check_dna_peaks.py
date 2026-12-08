"""Go / no-go check: do the true nuclei show two DNA-content peaks (G1 and G2)?

DNA content of a nucleus = total Hoechst signal inside it, after subtracting
the image background. Each image is normalised by its own median nucleus, so
G1 should sit near 1x and G2 near 2x.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import ROOT, load_image, load_truth, split_names  # noqa: E402


def dna_content(image, labels):
    """Background-subtracted integrated intensity of every whole nucleus.

    Nuclei touching the image edge are skipped: part of them is outside the
    picture, so their DNA content would be underestimated.
    """
    far_from_nuclei = ~ndi.binary_dilation(labels > 0, iterations=10)
    background = np.median(image[far_from_nuclei])
    edge_ids = np.unique(np.concatenate(
        [labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ids = np.setdiff1d(np.arange(1, labels.max() + 1), edge_ids)
    # Tiny objects (median 19 px vs 626 px for a typical nucleus) are fragments
    # or debris, not whole nuclei, so they are left out of the DNA profile.
    area = ndi.sum(np.ones_like(labels), labels, ids)
    ids = ids[area >= MIN_AREA]
    return ndi.sum(image - background, labels, ids)


MIN_AREA = 100  # pixels; about 1/6 of a typical nucleus


values = []
for split in ("training", "validation", "test"):
    for name in split_names(split):
        labels = load_truth(name)
        if labels.max() < 20:  # too few nuclei to normalise reliably
            continue
        dna = dna_content(load_image(name), labels)
        values.append(dna / np.median(dna))
values = np.concatenate(values)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(values, bins=np.linspace(0, 3.5, 141), color="#4C72B0")
for x, text in ((1, "G1 (1x)"), (2, "G2 (2x)")):
    ax.axvline(x, color="k", ls="--", lw=0.8)
    ax.text(x, ax.get_ylim()[1] * 0.95, text, ha="center", va="top", fontsize=9,
            bbox=dict(fc="white", ec="none"))
ax.set_xlabel("DNA content (relative to the image's median nucleus)")
ax.set_ylabel("Number of nuclei")
ax.set_title(f"True nuclei, all 200 images (n = {len(values):,})")
fig.tight_layout()
out = ROOT / "results" / "figures" / "01_dna_peaks_check.png"
fig.savefig(out, dpi=150)

print(f"nuclei: {len(values):,}")
for lo, hi in ((0.7, 1.3), (1.3, 1.7), (1.7, 2.3), (2.3, 3.5)):
    print(f"  {lo:.1f}x-{hi:.1f}x: {np.mean((values >= lo) & (values < hi)):.1%}")
print(f"figure: {out}")
