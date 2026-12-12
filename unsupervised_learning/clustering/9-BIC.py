#!/usr/bin/env python3
"""Select a Gaussian mixture using the Bayesian information criterion."""

import numpy as np

expectation_maximization = __import__('8-EM').expectation_maximization


def BIC(X, kmin=1, kmax=None, iterations=1000, tol=1e-5, verbose=False):
    """Return the best component count, parameters and all scores in order."""
    failure = (None,) * 4
    if not isinstance(X, np.ndarray) or X.ndim != 2 or not X.size:
        return failure
    n, d = X.shape
    if kmax is None:
        kmax = n
    if type(kmin) is not int or type(kmax) is not int:
        return failure
    if not 1 <= kmin <= kmax <= n:
        return failure

    likelihoods = np.empty(kmax - kmin + 1)
    scores = np.empty_like(likelihoods)
    best_score = np.inf
    for i, k in enumerate(range(kmin, kmax + 1)):
        pi, m, S, _, likelihood = expectation_maximization(
            X, k, iterations, tol, verbose)
        if pi is None:
            return failure
        # Free weights, means and unique entries of symmetric covariances.
        p = k - 1 + k * d + k * d * (d + 1) // 2
        likelihoods[i] = likelihood
        scores[i] = p * np.log(n) - 2 * likelihood
        if scores[i] < best_score:
            best_score = scores[i]
            best_k = k
            best_result = (pi, m, S)
    return best_k, best_result, likelihoods, scores
