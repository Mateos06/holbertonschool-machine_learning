#!/usr/bin/env python3
"""Maximization step for a Gaussian mixture."""

import numpy as np


def maximization(X, g):
    """Estimate weights, means and full covariances from responsibilities."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or not X.size:
        return None, None, None
    n, d = X.shape
    if (not isinstance(g, np.ndarray) or g.ndim != 2 or
            not g.size or g.shape[1] != n):
        return None, None, None
    if (X.dtype.kind not in 'iuf' or g.dtype.kind not in 'iuf' or
            not np.isfinite(X).all() or not np.isfinite(g).all() or
            not np.allclose(g.sum(axis=0), 1)):
        return None, None, None

    counts = g.sum(axis=1, dtype=float)
    if np.any(counts == 0):
        return None, None, None
    weights = g / counts[:, None]
    m = weights @ X
    S = np.empty((len(g), d, d))
    for i in range(len(g)):
        centered = X - m[i]
        S[i] = (centered.T * weights[i]) @ centered
    return counts / n, m, S
