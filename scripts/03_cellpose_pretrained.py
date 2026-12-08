"""Pretrained Cellpose ('nuclei' model, no training of our own).

Same fair rules as the baseline: the one setting a user is told to choose,
the nucleus diameter, is picked on the validation images. The test images
are used only once, at the end.
"""
import json
import sys
import time
from pathlib import Path

from cellpose import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import load_image, load_truth, split_names  # noqa: E402
from measure import accuracy  # noqa: E402
from report import evaluate, save_predictions  # noqa: E402

model = models.Cellpose(gpu=True, model_type="nuclei")
print("running on:", model.device)


def segment(images, diameter):
    """Diameter 0 means 'let Cellpose estimate the size of the nuclei itself'."""
    masks, _, _, _ = model.eval(images, diameter=diameter, channels=[0, 0])
    return masks


# 1. Choose the diameter on the validation images (AP at IoU 0.5).
#    Our nuclei are about 28 px across (median area 626 px); the model's own
#    default is 17 px, so we try "auto" and a range around the real size.
val = split_names("validation")
val_images = [load_image(n) for n in val]
val_truth = [load_truth(n) for n in val]
results = []
for diameter in (0, 17, 22, 27, 32):
    start = time.time()
    score = accuracy(val_truth, segment(val_images, diameter), (0.5,))[:, 0].mean()
    results.append((score, diameter))
    label = "auto" if diameter == 0 else f"{diameter} px"
    print(f"  diameter={label:6s}  AP@0.5={score:.3f}  ({time.time() - start:.0f} s)")
best_score, diameter = max(results)
print(f"best on validation: diameter={diameter or 'auto'} (AP@0.5={best_score:.3f})")

# 2. Run the chosen setting once on the test images and score them.
test = split_names("test")
preds = segment([load_image(n) for n in test], diameter)
save_predictions("cellpose_pretrained", test, preds)
_, summary = evaluate("cellpose_pretrained", test, preds,
                      settings=dict(model="nuclei", diameter=diameter or "auto"))
print(json.dumps(summary, indent=2))
