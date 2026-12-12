#!/usr/bin/env python3
"""Cluster a data set using K-means."""

import numpy as np


def kmeans(X, k, iterations=1000):
    """Return centroids and nearest-cluster labels, or (None, None)."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.size == 0:
        return None, None
    if X.dtype.kind not in 'biuf' or not np.all(np.isfinite(X)):
        return None, None
    if type(k) is not int or not 0 < k <= X.shape[0]:
        return None, None
    if type(iterations) is not int or iterations <= 0:
        return None, None

    low = X.min(axis=0)
    high = X.max(axis=0)
    C = np.random.uniform(low, high, (k, X.shape[1]))

    for _ in range(iterations):
        distances = np.sum((X[:, None, :] - C) ** 2, axis=2)
        clss = np.argmin(distances, axis=1)
        updated = C.copy()
        for cluster in range(k):
            points = X[clss == cluster]
            if points.shape[0] == 0:
                updated[cluster] = np.random.uniform(low, high, X.shape[1])
            else:
                updated[cluster] = points.mean(axis=0)
        if np.array_equal(C, updated):
            return C, clss
        C = updated

    distances = np.sum((X[:, None, :] - C) ** 2, axis=2)
    return C, np.argmin(distances, axis=1)
