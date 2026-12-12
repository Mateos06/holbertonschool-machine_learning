#!/usr/bin/env python3
"""Multivariate Gaussian probability densities."""

import numpy as np


def pdf(X, m, S):
    """Evaluate a Gaussian with mean m and covariance S at each row of X."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or not X.size:
        return None
    d = X.shape[1]
    if not isinstance(m, np.ndarray) or m.shape != (d,):
        return None
    if not isinstance(S, np.ndarray) or S.shape != (d, d):
        return None
    if (X.dtype.kind not in 'iuf' or m.dtype.kind not in 'iuf' or
            S.dtype.kind not in 'iuf'):
        return None
    if (not np.isfinite(X).all() or not np.isfinite(m).all() or
            not np.isfinite(S).all() or not np.allclose(S, S.T)):
        return None

    try:
        factor = np.linalg.cholesky(S.astype(float, copy=False))
    except np.linalg.LinAlgError:
        return None

    centered = X.astype(float, copy=False) - m.astype(float, copy=False)
    normalized = np.linalg.solve(factor, centered.T)
    indices = np.arange(d)
    log_scale = np.log(factor[indices, indices]).sum()
    log_density = -0.5 * (d * np.log(2 * np.pi) +
                          np.sum(normalized ** 2, axis=0)) - log_scale
    return np.maximum(np.exp(log_density), 1e-300)
