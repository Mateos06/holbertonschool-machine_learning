#!/usr/bin/env python3
"""Calculate total intra-cluster variance."""

import numpy as np


def variance(X, C):
    """Return the sum of squared distances to the nearest centroid."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.size == 0:
        return None
    if not isinstance(C, np.ndarray) or C.ndim != 2 or C.size == 0:
        return None
    if X.shape[1] != C.shape[1]:
        return None
    if X.dtype.kind not in 'biuf' or C.dtype.kind not in 'biuf':
        return None
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(C)):
        return None

    distances = np.sum((X.astype(float)[:, None, :] - C) ** 2, axis=2)
    return np.sum(np.min(distances, axis=1))
