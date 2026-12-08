"""Measurements shared by every method: DNA content, accuracy and merge errors."""
import numpy as np
from cellpose import metrics
from scipy import ndimage as ndi

MIN_AREA = 100          # pixels; smaller objects are fragments/debris, not nuclei
MIN_NUCLEI = 20         # images with fewer whole nuclei are skipped in DNA analysis
G1_GATE = (0.7, 1.3)    # DNA content relative to the image's median nucleus
G2_GATE = (1.6, 2.4)


def whole_nucleus_ids(labels):
    """IDs of objects that are not cut by the image edge and not tiny."""
    edge = np.unique(np.concatenate(
        [labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ids = np.setdiff1d(np.arange(1, labels.max() + 1), edge)
    area = ndi.sum(np.ones_like(labels), labels, ids)
    return ids[area >= MIN_AREA]


def dna_content(image, labels, min_nuclei=MIN_NUCLEI):
    """Relative DNA content of each whole object, as a scientist would measure it.

    Total Hoechst signal inside the object minus background, divided by the
    median object of the same image (so G1 sits near 1x, G2 near 2x).
    Returns (ids, relative_dna); empty arrays if the image has too few objects.
    """
    ids = whole_nucleus_ids(labels)
    if len(ids) < max(min_nuclei, 1):
        return ids[:0], np.zeros(0)
    background = np.median(image[~ndi.binary_dilation(labels > 0, iterations=10)])
    dna = ndi.sum(image - background, labels, ids)
    return ids, dna / np.median(dna)


def accuracy(truth_list, pred_list, thresholds=(0.5, 0.75, 0.9)):
    """Cellpose's standard score per image: matched / (matched + missed + extra).

    A predicted nucleus 'matches' a true one if their overlap (IoU) is at least
    the threshold. Returns an (n_images, n_thresholds) array.

    An image with no nuclei where the method also finds nothing gives 0 / 0;
    that is a perfect answer, so it scores 1 (one validation image is empty).
    """
    ap, _, _, _ = metrics.average_precision(truth_list, pred_list,
                                            threshold=list(thresholds))
    return np.nan_to_num(ap, nan=1.0)


def owner_of(truth, pred):
    """For each true nucleus, the predicted object covering more than half of it.

    Only one object can cover more than half, so the answer is unique.
    Returns an array indexed by true ID: the predicted ID, or 0 if none.
    """
    t, p = truth.ravel().astype(np.int64), pred.ravel().astype(np.int64)
    size = np.bincount(t, minlength=truth.max() + 1)
    both = (t > 0) & (p > 0)
    base = pred.max() + 1
    pairs, overlap = np.unique(t[both] * base + p[both], return_counts=True)
    tt, pp = np.divmod(pairs, base)
    owner = np.zeros(truth.max() + 1, dtype=int)
    most = overlap > 0.5 * size[tt]
    owner[tt[most]] = pp[most]
    return owner


def true_nuclei_inside(truth, pred):
    """For each predicted object, how many true nuclei it mostly contains.

    A true nucleus belongs to the predicted object that covers more than half
    of it. A predicted object containing 2 or more true nuclei is a MERGE.
    Returns an array indexed by predicted ID (index 0 unused).
    """
    count = np.bincount(owner_of(truth, pred), minlength=pred.max() + 1)
    count[0] = 0
    return count


def split_pieces(truth, pred):
    """For each true nucleus, how many real-size predicted pieces it was cut into.

    The mirror image of a merge: a predicted object belongs to the true nucleus
    that covers more than half of it. A true nucleus holding 2 or more pieces
    is a SPLIT. Pieces under MIN_AREA are ignored, because they are thrown away
    before DNA is measured and so cannot pose as a nucleus.
    Returns an array indexed by true ID (index 0 unused).
    """
    big = np.bincount(pred.ravel()) >= MIN_AREA
    big[0] = False
    pieces = np.where(big[pred], pred, 0)
    return true_nuclei_inside(pieces, truth)   # same rule, roles swapped


def cell_cycle_summary(image, truth, pred):
    """G1/G2 fractions measured from `pred`, plus the two errors that bias G2.

    Merges ADD fake G2 cells (two G1 nuclei glued together look like 2x DNA).
    Splits REMOVE real G2 cells (each half of a G2 nucleus looks like G1).

    Whether an image is used is decided by the TRUE nuclei only (at least
    MIN_NUCLEI whole ones), so every method is measured on the same images and
    no method can drop the images it segments worst.
    """
    true_ids, true_rel = dna_content(image, truth)
    if len(true_ids) == 0:
        return None
    ids, rel = dna_content(image, pred, min_nuclei=1)
    contains = true_nuclei_inside(truth, pred)[ids]
    in_g1 = (rel >= G1_GATE[0]) & (rel < G1_GATE[1])
    in_g2 = (rel >= G2_GATE[0]) & (rel < G2_GATE[1])

    cut = split_pieces(truth, pred)[true_ids] >= 2
    true_g2 = (true_rel >= G2_GATE[0]) & (true_rel < G2_GATE[1])
    return dict(n_objects=len(ids), n_g1=int(in_g1.sum()), n_g2=int(in_g2.sum()),
                n_g2_merges=int((in_g2 & (contains >= 2)).sum()),
                n_merges=int((contains >= 2).sum()),
                n_splits=int(cut.sum()),
                n_true_g2_split=int((true_g2 & cut).sum()))


# Names used in the two G2 "fate" tables, in display order.
TRUE_G2_FATES = ["found, measured as G2", "found, measured too low",
                 "found, measured too high", "glued to a neighbour", "cut in two",
                 "missed", "outline touches edge or too small"]
G2_CALL_KINDS = ["a real G2 nucleus", "a real nucleus measured too high",
                 "2+ nuclei glued together", "a piece or debris, no whole nucleus",
                 "a nucleus cut by the image edge"]


def g2_fates(image, truth, pred):
    """Follow every real G2 nucleus, and every G2 call, to see where G2 goes wrong.

    Returns (fates of the real G2 nuclei, kinds of the G2 calls) as two dicts of
    counts, plus a third dict {true nucleus ID: its fate} for looking at
    individual nuclei; or None if the image has too few true nuclei (same rule
    as cell_cycle_summary). measured G2 - true G2 = sum(calls) - sum(fates).
    """
    true_ids, true_rel = dna_content(image, truth)
    if len(true_ids) == 0:
        return None
    ids, rel = dna_content(image, pred, min_nuclei=1)
    measured = dict(zip(ids.tolist(), rel))
    true_dna = dict(zip(true_ids.tolist(), true_rel))

    def is_g2(x):
        return G2_GATE[0] <= x < G2_GATE[1]

    owner = owner_of(truth, pred)
    n_inside = true_nuclei_inside(truth, pred)
    pieces = split_pieces(truth, pred)

    fates = dict.fromkeys(TRUE_G2_FATES, 0)
    which = {}
    for t, r in true_dna.items():
        if not is_g2(r):
            continue
        p = owner[t]
        if pieces[t] >= 2:
            fate = "cut in two"
        elif p == 0:
            fate = "missed"
        elif n_inside[p] >= 2:
            fate = "glued to a neighbour"
        elif p not in measured:
            fate = "outline touches edge or too small"
        elif is_g2(measured[p]):
            fate = "found, measured as G2"
        elif measured[p] < G2_GATE[0]:
            fate = "found, measured too low"
        else:
            fate = "found, measured too high"
        fates[fate] += 1
        which[t] = fate

    owned_by = {int(p): t for t, p in enumerate(owner) if t > 0 and p > 0}
    calls = dict.fromkeys(G2_CALL_KINDS, 0)
    for p, r in measured.items():
        if not is_g2(r):
            continue
        if n_inside[p] >= 2:
            kind = "2+ nuclei glued together"
        elif n_inside[p] == 0:
            kind = "a piece or debris, no whole nucleus"
        elif owned_by[p] not in true_dna:
            kind = "a nucleus cut by the image edge"
        elif is_g2(true_dna[owned_by[p]]):
            kind = "a real G2 nucleus"
        else:
            kind = "a real nucleus measured too high"
        calls[kind] += 1
    return fates, calls, which
