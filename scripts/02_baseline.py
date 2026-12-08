"""Classical baseline: tune on the validation images, then score on the test images.

The test images are used only once, at the end, so the score is fair.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline import segment_classical  # noqa: E402
from bbbc039 import load_image, load_truth, split_names  # noqa: E402
from measure import accuracy  # noqa: E402
from report import evaluate, save_predictions  # noqa: E402

# 1. Tune the two settings on the validation images (AP at IoU 0.5).
val = split_names("validation")
val_images = [load_image(n) for n in val]
val_truth = [load_truth(n) for n in val]
results = []
for sigma, min_distance in itertools.product((1.0, 2.0, 3.0), (5, 7, 9, 11, 13)):
    preds = [segment_classical(im, sigma, min_distance) for im in val_images]
    score = accuracy(val_truth, preds, (0.5,))[:, 0].mean()
    results.append((score, sigma, min_distance))
    print(f"  sigma={sigma}  min_distance={min_distance:2d}  AP@0.5={score:.3f}")
best_score, sigma, min_distance = max(results)
print(f"best on validation: sigma={sigma}, min_distance={min_distance} (AP@0.5={best_score:.3f})")

# 2. Run the chosen settings once on the test images and score them.
test = split_names("test")
preds = [segment_classical(load_image(n), sigma, min_distance) for n in test]
save_predictions("baseline", test, preds)
_, summary = evaluate("baseline", test, preds,
                      settings=dict(sigma=sigma, min_distance=min_distance))
print(json.dumps(summary, indent=2))
