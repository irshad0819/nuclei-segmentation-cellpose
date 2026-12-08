"""Load BBBC039 images, ground-truth nuclei and the official data splits.

The ground-truth PNGs store nuclei with a 3-colour code (values 1, 2, 3 in the
red channel) so that touching nuclei always have different values. To get one
label per nucleus, we find connected regions separately for each colour value.
"""
from pathlib import Path

import numpy as np
import tifffile
from skimage.io import imread
from skimage.measure import label

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def split_names(split):
    """Image names (without extension) for 'training', 'validation' or 'test'."""
    lines = (RAW / "metadata" / f"{split}.txt").read_text().split()
    return [Path(line).stem for line in lines]


def load_image(name):
    """The Hoechst (DNA) image as float32. Pixel values are 12-bit (0-4095)."""
    return tifffile.imread(RAW / "images" / f"{name}.tif").astype(np.float32)


def load_truth(name):
    """Ground-truth label image: 0 = background, 1..N = one integer per nucleus."""
    colour = imread(RAW / "masks" / f"{name}.png")[..., 0]
    labels = np.zeros(colour.shape, dtype=np.int32)
    next_id = 0
    for value in (1, 2, 3):
        regions = label(colour == value, connectivity=1)
        inside = regions > 0
        labels[inside] = regions[inside] + next_id
        next_id += regions.max()
    return labels
