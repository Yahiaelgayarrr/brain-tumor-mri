"""Brain (head) mask of a processed image."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def brain_mask_from_processed(img: np.ndarray) -> np.ndarray:
    """Largest connected component (8-connectivity) of the hole-filled non-zero area of a processed, zeroed 256x256 image.

    Why: P2 sets the background to zero, so the non-zero pixels are the head. This matches the P4 G11 "brain area" (non-zero
    count; head and skull, not brain tissue only), with two additions needed for geometry: interior zero pixels are filled and
    detached specks are dropped, so they cannot move the centroid or stretch the width and height. It needs only the image,
    so it is computable at inference, where no ground truth exists.
    """
    if img.ndim != 2:
        raise ValueError(f"expected a 2D grey image, got shape {img.shape}")
    filled = ndimage.binary_fill_holes(img > 0)
    labels, n = ndimage.label(filled, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        raise ValueError("empty brain: the image has no non-zero pixel")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                                    # label 0 is the background
    return labels == sizes.argmax()
