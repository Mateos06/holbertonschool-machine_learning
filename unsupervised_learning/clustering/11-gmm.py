#!/usr/bin/env python3
"""Gaussian mixture clustering with scikit-learn."""

import sklearn.mixture


def gmm(X, k):
    """Return mixture parameters, predicted labels and BIC for k components."""
    model = sklearn.mixture.GaussianMixture(n_components=k).fit(X)
    return (model.weights_, model.means_, model.covariances_,
            model.predict(X), model.bic(X))
