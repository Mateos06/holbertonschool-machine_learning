#!/usr/bin/env python3
"""Initialize centroids for K-means clustering."""

import numpy as np


def initialize(X, k):
    """Return k uniformly sampled centroids, or None for invalid input."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.size == 0:
        return None
    if X.dtype.kind not in 'biuf' or not np.all(np.isfinite(X)):
        return None
    if type(k) is not int or k <= 0:
        return None

    try:
        return np.random.uniform(
            low=X.min(axis=0), high=X.max(axis=0), size=(k, X.shape[1])
        )
    except (TypeError, ValueError, OverflowError):
        return None
