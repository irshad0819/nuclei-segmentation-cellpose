"""Why does pretrained Cellpose miss dense, bright G2 nuclei? Switch suspects off one at a time.

Suspect 1, the quality check: Cellpose throws away objects whose predicted
           'flows' don't add up (flow_threshold=0.4). flow_threshold=0 turns it off.
Suspect 2, brightness scaling: Cellpose maps the 1st-99th percentile of each
           image to 0-1. Very bright nuclei end up far above 1, a range the
           network rarely saw in training. Mapping 1st-99.99th keeps them near 1.

This is a DIAGNOSIS on the test images, not tuning: any setting adopted later
must be chosen on the validation images, as in 03_cellpose_pretrained.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cellpose import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import ROOT, load_image, load_truth, split_names  # noqa: E402
from measure import accuracy, cell_cycle_summary, g2_fates  # noqa: E402

CONDITIONS = {
    "as before": {},
    "quality check off": dict(flow_threshold=0),
    "brightness to 99.99%": dict(normalize={"percentile": [1, 99.99]}),
    "both": dict(flow_threshold=0, normalize={"percentile": [1, 99.99]}),
}

test = split_names("test")
images = [load_image(n) for n in test]
truths = [load_truth(n) for n in test]

# The real G2 nuclei the saved pretrained run missed: (image index, true ID).
saved = [np.load(ROOT / "data" / "predictions" / "cellpose_pretrained" / f"{n}.npy")
         for n in test]
missed = [(i, t) for i in range(len(test))
          if (r := g2_fates(images[i], truths[i], saved[i]))
          for t, fate in r[2].items() if fate == "missed"]
print(f"{len(missed)} real G2 nuclei were missed in the saved run\n")

model = models.Cellpose(gpu=True, model_type="nuclei")
rows = []
for label, settings in CONDITIONS.items():
    masks, _, _, _ = model.eval(images, diameter=0, channels=[0, 0], **settings)
    ap = accuracy(truths, masks)
    results = [g2_fates(im, tr, m) for im, tr, m in zip(images, truths, masks)]
    now = pd.Series([results[i][2][t] for i, t in missed]).value_counts()
    cycle = [cell_cycle_summary(im, tr, m) for im, tr, m in zip(images, truths, masks)]
    cycle = [c for c in cycle if c]
    calls = sum(sum(r[1].values()) for r in results if r)
    real = sum(sum(r[0].values()) for r in results if r)
    rows.append({"condition": label,
                 "missed G2 recovered (of %d)" % len(missed): len(missed) - now.get("missed", 0),
                 "...now measured as G2": now.get("found, measured as G2", 0),
                 "AP@0.5": round(ap[:, 0].mean(), 3), "AP@0.9": round(ap[:, 2].mean(), 3),
                 "objects found": sum(c["n_objects"] for c in cycle),
                 "merges/image": round(np.mean([c["n_merges"] for c in cycle]), 2),
                 "G2 calls - real G2": calls - real})
    print(f"done: {label}")

table = pd.DataFrame(rows).set_index("condition")
table.to_csv(ROOT / "results" / "why_missed.csv")
print()
print(table.T.to_string())
