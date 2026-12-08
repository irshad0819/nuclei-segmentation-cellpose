"""Download BBBC039 (Broad Bioimage Benchmark Collection, CC0) into data/raw/.

images/    200 Hoechst images of U2OS nuclei (16-bit TIFF, 12-bit values)
masks/     the matching human annotations (PNG)
metadata/  the official training / validation / test split

usage: python scripts/00_download_data.py [target folder, default data/raw]
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://data.broadinstitute.org/bbbc/BBBC039/"
PARTS = ("images", "masks", "metadata")

root = Path(__file__).resolve().parents[1]
target = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data" / "raw"
target.mkdir(parents=True, exist_ok=True)

for part in PARTS:
    if (target / part).is_dir() and any((target / part).iterdir()):
        print(f"{part}/ already there, skipped")
        continue
    archive = target / f"{part}.zip"
    print(f"downloading {part}.zip ...")
    urllib.request.urlretrieve(BASE + f"{part}.zip", archive)
    with zipfile.ZipFile(archive) as z:   # skip the Mac resource-fork folder
        z.extractall(target, [m for m in z.namelist() if not m.startswith("__MACOSX")])
    archive.unlink()

counts = {p: len(list((target / p).iterdir())) for p in PARTS}
print("files:", counts)
if counts["images"] != 200 or counts["masks"] != 200:
    sys.exit("expected 200 images and 200 masks")
