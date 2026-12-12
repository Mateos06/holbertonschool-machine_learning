#!/usr/bin/env python3
"""Compare K-means cluster counts using their intra-cluster variance."""

import numpy as np

kmeans = __import__('1-kmeans').kmeans
variance = __import__('2-variance').variance


def optimum_k(X, kmin=1, kmax=None, iterations=1000):
    """Return K-means results and variance reductions relative to kmin."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.size == 0:
        return None, None
    if X.dtype.kind not in 'biuf' or not np.all(np.isfinite(X)):
        return None, None
    if kmax is None:
        kmax = X.shape[0]
    if type(kmin) is not int or type(kmax) is not int:
        return None, None
    if not 0 < kmin < kmax <= X.shape[0]:
        return None, None
    if type(iterations) is not int or iterations <= 0:
        return None, None

    results = []
    d_vars = []
    baseline = None
    for k in range(kmin, kmax + 1):
        C, clss = kmeans(X, k, iterations)
        if C is None:
            return None, None
        var = variance(X, C)
        if var is None:
            return None, None
        if baseline is None:
            baseline = var
        results.append((C, clss))
        d_vars.append(baseline - var)
    return results, d_vars
