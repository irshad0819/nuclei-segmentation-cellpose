# Do nucleus segmentation errors create fake G2 cells?

When two touching G1 nuclei are segmented as one object, that object holds twice the DNA of a G1 cell, which is exactly what a G2 cell looks like. This project measures how much segmentation errors distort a cell-cycle (G1/G2) count from Hoechst-stained nuclei. It compares a classical pipeline with the pretrained Cellpose `nuclei` model on the public BBBC039 dataset, and follows every real G2 nucleus to see where it ends up.

**Main findings (50 held-out test images, 800 real G2 nuclei):**

- **Classical segmentation over-counts G2 by 34 cells.** 79 of its G2 calls (9.5%) are two nuclei merged into one.
- **Pretrained Cellpose with default settings under-counts G2 by 29 cells.** It merges far less, but it misses 18 real G2 nuclei entirely, and those are unusually bright.
- **Both methods report a G2 share close to the truth** (19.2% and 17.9% against a true 18.0%). The headline number looks right while the errors underneath cancel or point in opposite directions.
- **The cause of the missed nuclei is Cellpose's brightness scaling.** By default it maps the 1st-99th percentile of each image to 0-1, so the brightest nuclei land far outside the range the network expects. With the upper percentile chosen on the validation images (99.9), the net G2 error falls from -29 to -2. Missed G2 nuclei fall from 18 to 5, and detection accuracy improves at every overlap threshold.

![Where the G2 count goes wrong](results/figures/03_g2_error_sources.png)

## Data

[BBBC039](https://bbbc.broadinstitute.org/BBBC039) from the Broad Bioimage Benchmark Collection: 200 fluorescence images of U2OS cell nuclei (Hoechst stain) with about 23,000 nuclei annotated by hand, released under CC0. The official split is used unchanged: 100 training, 50 validation and 50 test images.

Before anything else, a go/no-go check confirmed that the hand-annotated nuclei show two DNA-content peaks, G1 near 1x and G2 near 2x the median nucleus (18,325 whole nuclei from all 200 images):

![DNA content of the true nuclei](results/figures/01_dna_peaks_check.png)

## Methods

**DNA content.** For each whole nucleus (not touching the image edge, at least 100 px), the total Hoechst signal minus the image background, divided by the median nucleus of the same image. G1 = 0.7x to 1.3x, G2 = 1.6x to 2.4x. The same measurement is applied to the true nuclei and to every method's output, so the only difference is the segmentation.

**Methods compared**

| Method | What it is | Setting chosen on the validation images |
|---|---|---|
| Classical | Gaussian smoothing, Otsu threshold, distance-transform watershed | smoothing sigma 1.0, seed distance 11 px |
| Cellpose, default | pretrained `nuclei` model, no training of my own | diameter: automatic |
| Cellpose, brightness chosen | the same model and diameter; upper normalisation percentile tuned | 1st-99.9th percentile (default is 1st-99th) |

Every setting was chosen on the validation images by AP@0.5, and each method was run on the test images once, at the end.

**Error accounting.** A predicted object owns a true nucleus if it covers more than half of it.
- An object owning two or more true nuclei is a **merge**.
- A true nucleus covered by two or more real-size pieces is a **split**.
- Every real G2 nucleus is then followed to one fate: found and measured as G2, glued to a neighbour, cut in two, missed, or found but measured too low or too high. Every G2 call is traced back to what it really is.
- Measured G2 minus true G2 equals the sum of G2 calls minus the sum of real G2 nuclei, so the error can be broken down exactly by cause.

Images are included or excluded based on the true nuclei only (at least 20 whole nuclei), so no method can drop the images it segments worst.

## Results

| Test set (50 images) | Classical | Cellpose, default | Cellpose, brightness chosen |
|---|---|---|---|
| AP@0.5 | 0.802 | 0.875 | **0.902** |
| AP@0.75 | 0.691 | 0.843 | **0.867** |
| AP@0.9 | 0.383 | 0.637 | **0.639** |
| Merged objects per image | 4.59 | **1.80** | 1.82 |
| Split nuclei per image | 1.18 | **0.37** | 0.41 |
| Measured G2 (true 18.0%) | 19.2% | 17.9% | **18.2%** |
| G2 calls that are merges | 9.5% | 2.1% | **1.9%** |
| G2 calls minus real G2 | +34 | -29 | **-2** |

Where the 800 real G2 nuclei went:

| Fate of each real G2 nucleus | Classical | Cellpose, default | Cellpose, brightness chosen |
|---|---|---|---|
| Found, measured as G2 | 707 | 736 | 760 |
| Found, measured too low | 14 | 31 | 19 |
| Found, measured too high | 4 | 0 | 3 |
| Glued to a neighbour | 52 | 9 | 9 |
| Cut in two | 22 | 4 | 2 |
| Missed (no object drawn) | 0 | 18 | 5 |
| Touches the edge or too small | 1 | 2 | 2 |

### What the default Cellpose run missed

The 18 G2 nuclei that default Cellpose missed were 2.4 times as bright as a typical nucleus in the same image, against 1.2 times for all G2 nuclei. Cellpose drew no object at all at those positions. The six brightest are small and compact, which may mean cells in mitosis, and several sit in crowded patches.

![Gallery of the missed G2 nuclei](results/figures/02_missed_g2_gallery.png)

To find the cause, `07_why_missed.py` switched suspects off one at a time on the test images, as a diagnosis rather than tuning:

| Change | Missed G2 recovered (of 18) | ...now measured as G2 | AP@0.5 | AP@0.9 | G2 calls minus real G2 |
|---|---|---|---|---|---|
| none (default) | 0 | 0 | 0.875 | 0.637 | -29 |
| flow quality check off | 12 | 7 | 0.864 | 0.613 | -13 |
| normalise to 1st-99.99th percentile | 18 | 17 | 0.898 | 0.608 | +3 |
| both | 18 | 17 | 0.897 | 0.599 | +3 |

Brightness scaling explains every missed nucleus; the quality check is only a symptom. Because this was found on the test images, the setting actually used was chosen fairly afterwards on the validation images (`08_cellpose_brightness.py`). Validation preferred 99.9 over 99.99, and that setting keeps AP@0.9 where the default was (0.639 against 0.637) instead of lowering it.

## What this means in practice

- A G2 percentage that matches the expected value is not evidence that the segmentation is right. Here, two methods with opposite errors both land within 1.2 percentage points of the truth.
- A merge-prone method over-counts G2; a method that drops bright nuclei under-counts it. The second kind of error is easy to miss, because a nucleus that was never segmented leaves no trace in the output.
- For pretrained Cellpose on images with a few very bright nuclei, check the normalisation percentile before trusting per-nucleus intensity measurements.

## Limitations

- **One dataset, one cell line.** BBBC039 is U2OS cells from a single chemical screen. The size of each effect will differ on other images.
- **The fix was inspired by the test images.** The percentile was chosen on validation images, but the idea to tune it came from inspecting test-set errors, so the improvement on the test set may be slightly optimistic.
- **Possible overlap with Cellpose's training data.** BBBC039 partly overlaps the 2018 Data Science Bowl set (BBBC038). I could not confirm which images the Cellpose `nuclei` model was trained on, so its scores here may be somewhat optimistic.
- **Simple G1/G2 gates.** The fixed gates (0.7x-1.3x and 1.6x-2.4x of the median nucleus) leave S-phase cells in neither class. That affects all methods equally, but the absolute G2 percentages depend on the gate.
- **No fine-tuning yet.** Cellpose was used as pretrained; training it on the 100 training images is the next step.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Cellpose uses the Apple GPU (MPS) or an NVIDIA GPU if present, and otherwise runs on the CPU (slower).

```bash
uv sync                                       # install the exact versions in uv.lock
uv run python scripts/00_download_data.py     # BBBC039 into data/raw/ (about 80 MB)
uv run python scripts/01_check_dna_peaks.py   # go/no-go: G1 and G2 peaks in the true nuclei
uv run python scripts/02_baseline.py          # classical method: tune on validation, score on test
uv run python scripts/03_cellpose_pretrained.py   # Cellpose, default normalisation
uv run python scripts/08_cellpose_brightness.py   # Cellpose, percentile chosen on validation
uv run python scripts/04_compare.py           # re-score all saved predictions side by side
uv run python scripts/05_g2_fates.py          # where every real G2 nucleus went
uv run python scripts/06_gallery_missed_g2.py # picture gallery of the missed G2 nuclei
uv run python scripts/07_why_missed.py        # diagnosis: switch suspects off one at a time
uv run python scripts/09_summary_figure.py    # the summary figure above
```

On an Apple M-series laptop, each Cellpose script takes a few minutes. Each method's masks are saved to `data/predictions/` (not in the repository), and `04` to `07` re-measure those saved masks without segmenting again.

## Repository layout

```
src/
  bbbc039.py     load images, human annotations and the official split
  baseline.py    classical segmentation (Otsu + watershed)
  measure.py     DNA content, accuracy, merges, splits and G2 fates
  report.py      score any method the same way and save the results
scripts/         numbered steps, run in order (see above)
results/
  comparison.csv            the main results table
  g2_fates_*.csv            where each real G2 nucleus and each G2 call went
  why_missed.csv            the diagnosis table
  per_image_*.csv, summary_*.json, log_*.txt
  figures/                  the three figures shown here
```

## References

- Caicedo JC, Roth J, Goodman A, et al. Evaluation of deep learning strategies for nucleus segmentation in fluorescence images. *Cytometry A* 2019;95(9):952-965. (Source of BBBC039.)
- Ljosa V, Sokolnicki KL, Carpenter AE. Annotated high-throughput microscopy image sets for validation. *Nature Methods* 2012;9:637.
- Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* 2021;18:100-106.

## Licence

Code: MIT (see `LICENSE`). Data: BBBC039 is CC0 and is downloaded from the Broad Institute, not stored here.
