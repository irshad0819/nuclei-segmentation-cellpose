"""Where does each method's G2 count go wrong? Follow every real G2 nucleus.

Table 1: what happened to each real G2 nucleus (found and measured right,
         glued to a neighbour, cut in two, missed, or found but mis-measured).
Table 2: what each method's "G2 cells" actually are.
Measured G2 - true G2 = (total of table 2) - (total of table 1).
Uses each method's saved test predictions; nothing is re-segmented.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbbc039 import ROOT, load_image, load_truth, split_names  # noqa: E402
from measure import G2_CALL_KINDS, TRUE_G2_FATES, g2_fates  # noqa: E402

METHODS = ["baseline", "cellpose_pretrained", "cellpose_brightness"]

test = split_names("test")
images = {n: load_image(n) for n in test}
truths = {n: load_truth(n) for n in test}
fates = pd.DataFrame(0, index=TRUE_G2_FATES, columns=METHODS)
calls = pd.DataFrame(0, index=G2_CALL_KINDS, columns=METHODS)
for method in METHODS:
    folder = ROOT / "data" / "predictions" / method
    for name in test:
        result = g2_fates(images[name], truths[name], np.load(folder / f"{name}.npy"))
        if result is None:
            continue
        for k, v in result[0].items():
            fates.loc[k, method] += v
        for k, v in result[1].items():
            calls.loc[k, method] += v

fates.loc["TOTAL real G2 nuclei"] = fates.sum()
calls.loc["TOTAL G2 calls"] = calls.sum()
net = calls.loc["TOTAL G2 calls"] - fates.loc["TOTAL real G2 nuclei"]

print("1. What happened to each REAL G2 nucleus\n")
print(fates.to_string())
print("\n2. What each method's G2 CALLS actually are\n")
print(calls.to_string())
print("\nG2 calls minus real G2 nuclei:", net.to_dict())

out = ROOT / "results"
fates.to_csv(out / "g2_fates_true_nuclei.csv")
calls.to_csv(out / "g2_fates_calls.csv")
