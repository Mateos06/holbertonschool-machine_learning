#!/usr/bin/env python3
"""Fit a Gaussian mixture using expectation-maximization."""

import numpy as np

initialize = __import__('4-initialize').initialize
expectation = __import__('6-expectation').expectation
maximization = __import__('7-maximization').maximization


def expectation_maximization(X, k, iterations=1000, tol=1e-5, verbose=False):
    """Return fitted parameters, posteriors and total log likelihood."""
    failure = (None,) * 5
    if type(iterations) is not int or iterations <= 0:
        return failure
    if type(tol) is not float or not np.isfinite(tol) or tol < 0:
        return failure
    if type(verbose) is not bool:
        return failure

    pi, m, S = initialize(X, k)
    if pi is None:
        return failure

    previous = None
    for step in range(iterations + 1):
        g, likelihood = expectation(X, pi, m, S)
        if g is None:
            return failure
        converged = previous is not None and abs(likelihood - previous) <= tol
        done = converged or step == iterations
        if verbose and (step % 10 == 0 or done):
            print("Log Likelihood after {} iterations: {}".format(
                step, round(likelihood, 5)))
        if done:
            return pi, m, S, g, likelihood

        previous = likelihood
        pi, m, S = maximization(X, g)
        if pi is None:
            return failure
        # A component supported by too few points can lose rank.
        eigenvalues = np.linalg.eigvalsh(S)
        smallest = eigenvalues[:, 0]
        scale = np.maximum(1, eigenvalues[:, -1])
        singular = smallest <= np.finfo(float).eps * scale * X.shape[1]
        if singular.any():
            shift = 1e-6 * scale[singular] - smallest[singular]
            S[singular] += shift[:, None, None] * np.eye(X.shape[1])
