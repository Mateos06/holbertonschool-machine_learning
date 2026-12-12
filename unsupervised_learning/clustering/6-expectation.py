#!/usr/bin/env python3
"""Expectation step for a Gaussian mixture."""

import numpy as np

pdf = __import__('5-pdf').pdf


def expectation(X, pi, m, S):
    """Return posterior component probabilities and total log likelihood."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or not X.size:
        return None, None
    if not isinstance(pi, np.ndarray) or pi.ndim != 1 or not pi.size:
        return None, None
    if (pi.dtype.kind not in 'iuf' or np.any(pi < 0) or
            not np.isclose(pi.sum(), 1)):
        return None, None
    n, d = X.shape
    k = pi.size
    if not isinstance(m, np.ndarray) or m.shape != (k, d):
        return None, None
    if not isinstance(S, np.ndarray) or S.shape != (k, d, d):
        return None, None

    joint = np.empty((k, n))
    for i in range(k):
        density = pdf(X, m[i], S[i])
        if density is None:
            return None, None
        joint[i] = pi[i] * density

    total = joint.sum(axis=0)
    if not np.isfinite(total).all() or np.any(total <= 0):
        return None, None
    return joint / total, np.log(total).sum()
