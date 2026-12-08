"""Classical (pre-deep-learning) nucleus segmentation: Otsu threshold + watershed.

1. Smooth the image a little to reduce noise.
2. Otsu's method picks the brightness that best separates nuclei from background.
3. Touching nuclei form one blob, so we split blobs: the distance from each
   pixel to the blob edge is highest at nucleus centres. Each local peak becomes
   a seed, and watershed grows the seeds until they meet.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects
from skimage.segmentation import watershed


def segment_classical(image, sigma=2.0, min_distance=7):
    """Return a label image (0 = background, 1..N = nuclei)."""
    smooth = gaussian(image, sigma=sigma, preserve_range=True)
    mask = smooth > threshold_otsu(smooth)
    mask = remove_small_holes(remove_small_objects(mask, max_size=15), max_size=64)

    distance = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=min_distance,
                           labels=ndi.label(mask)[0], exclude_border=False)
    seeds = np.zeros(mask.shape, dtype=np.int32)
    seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return watershed(-distance, seeds, mask=mask).astype(np.int32)
