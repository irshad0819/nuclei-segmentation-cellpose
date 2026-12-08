"""Pretrained Cellpose with the brightness scaling chosen on the validation images.

07_why_missed.py found (on the test images, as a diagnosis) that the missed G2
nuclei come back when Cellpose maps the 1st-99.99th percentile of each image to
0-1 instead of its default 1st-99th. A setting found by looking at the test
images cannot be scored fairly on those same images, so here the upper
percentile is chosen the same way as the diameter in 03_cellpose_pretrained.py:
on the validation images, by AP@0.5. The test images are used once, at the end.
The diameter stays at the value chosen in 03 ("auto").
"""
import json
import sys
import time
from pathlib import Path

from cellpose import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import load_image, load_truth, split_names  # noqa: E402
from measure import accuracy, cell_cycle_summary  # noqa: E402
from report import evaluate, save_predictions  # noqa: E402

UPPER = (99.0, 99.5, 99.9, 99.99, 100.0)   # 99.0 is Cellpose's default

model = models.Cellpose(gpu=True, model_type="nuclei")
print("running on:", model.device)


def segment(images, upper):
    masks, _, _, _ = model.eval(images, diameter=0, channels=[0, 0],
                                normalize={"percentile": [1, upper]})
    return masks


# 1. Choose the upper percentile on the validation images (AP@0.5).
#    The G2 error is printed for information only; it is not used to choose.
val = split_names("validation")
val_images = [load_image(n) for n in val]
val_truth = [load_truth(n) for n in val]


def g2_percent(masks):
    cycle = [c for c in (cell_cycle_summary(im, tr, m)
                         for im, tr, m in zip(val_images, val_truth, masks)) if c]
    return 100 * sum(c["n_g2"] for c in cycle) / sum(c["n_objects"] for c in cycle)


print(f"true G2 on the validation images: {g2_percent(val_truth):.1f}%")
results = []
for upper in UPPER:
    start = time.time()
    masks = segment(val_images, upper)
    score = accuracy(val_truth, masks, (0.5,))[:, 0].mean()
    measured = g2_percent(masks)
    results.append((score, upper))
    print(f"  1-{upper:<6} percentile  AP@0.5={score:.3f}  measured G2={measured:.1f}%"
          f"  ({time.time() - start:.0f} s)")
best_score, upper = max(results)
print(f"best on validation: 1-{upper} percentile (AP@0.5={best_score:.3f})")

# 2. Run the chosen setting once on the test images and score them.
test = split_names("test")
preds = segment([load_image(n) for n in test], upper)
save_predictions("cellpose_brightness", test, preds)
_, summary = evaluate("cellpose_brightness", test, preds,
                      settings=dict(model="nuclei", diameter="auto",
                                    normalize_percentile=[1, upper]))
print(json.dumps(summary, indent=2))
