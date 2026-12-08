"""Score any method's predictions the same way and save the numbers."""
import json

import numpy as np
import pandas as pd

from bbbc039 import ROOT, load_image, load_truth
from measure import accuracy, cell_cycle_summary

THRESHOLDS = (0.5, 0.75, 0.9)


def evaluate(method, names, predictions, settings=None):
    """Per-image table + overall summary for one method on a set of images."""
    truths = [load_truth(n) for n in names]
    ap = accuracy(truths, predictions, THRESHOLDS)

    rows = []
    for i, name in enumerate(names):
        image = load_image(name)
        row = dict(image=name, **{f"AP@{t}": ap[i, j] for j, t in enumerate(THRESHOLDS)})
        method_cc = cell_cycle_summary(image, truths[i], predictions[i])
        true_cc = cell_cycle_summary(image, truths[i], truths[i])
        if method_cc and true_cc:
            row.update(method_cc)
            row.update({f"true_{k}": v for k, v in true_cc.items()})
        rows.append(row)
    table = pd.DataFrame(rows)

    cc = table.dropna(subset=["n_objects"])
    true_g2 = int(cc["true_n_g2"].sum())
    summary = {
        "method": method,
        "images": len(names),
        **{f"AP@{t}": round(float(table[f"AP@{t}"].mean()), 3) for t in THRESHOLDS},
        "merges_per_image": round(float(cc["n_merges"].mean()), 2),
        "splits_per_image": round(float(cc["n_splits"].mean()), 2),
        "true_G2_%": round(100 * true_g2 / cc["true_n_objects"].sum(), 1),
        "measured_G2_%": round(100 * cc["n_g2"].sum() / cc["n_objects"].sum(), 1),
        "G2_calls_that_are_merges_%": round(
            100 * cc["n_g2_merges"].sum() / max(cc["n_g2"].sum(), 1), 1),
        "true_G2_cells": true_g2,
        "fake_G2_added_by_merges": int(cc["n_g2_merges"].sum()),
        "real_G2_lost_to_splits": int(cc["n_true_g2_split"].sum()),
        "real_G2_lost_to_splits_%": round(
            100 * cc["n_true_g2_split"].sum() / max(true_g2, 1), 1),
    }
    if settings:
        summary["settings"] = settings

    out = ROOT / "results"
    table.to_csv(out / f"per_image_{method}.csv", index=False)
    (out / f"summary_{method}.json").write_text(json.dumps(summary, indent=2))
    return table, summary


def save_predictions(method, names, predictions):
    folder = ROOT / "data" / "predictions" / method
    folder.mkdir(parents=True, exist_ok=True)
    for name, pred in zip(names, predictions):
        np.save(folder / f"{name}.npy", pred.astype(np.int32))
