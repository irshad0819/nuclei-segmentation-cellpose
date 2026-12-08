"""Re-score every method's saved test predictions the same way, side by side.

Segmentation is not re-run: each method's masks were saved by its own script
(02_baseline.py, 03_cellpose_pretrained.py ...). This only re-measures them,
so a change to the scoring is applied to all methods equally.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import ROOT, split_names  # noqa: E402
from report import evaluate  # noqa: E402

METHODS = ["baseline", "cellpose_pretrained", "cellpose_brightness"]

test = split_names("test")
summaries = {}
for method in METHODS:
    folder = ROOT / "data" / "predictions" / method
    preds = [np.load(folder / f"{name}.npy") for name in test]
    old = ROOT / "results" / f"summary_{method}.json"
    settings = json.loads(old.read_text()).get("settings") if old.exists() else None
    _, summaries[method] = evaluate(method, test, preds, settings=settings)

table = pd.DataFrame(summaries).drop(index=["method", "settings"], errors="ignore")
table.to_csv(ROOT / "results" / "comparison.csv")
print(table.to_string())
