#!/usr/bin/env python3
"""Standardize tabular data using Scikit-learn."""

from sklearn import preprocessing


def Standardize(X):
    """Return X with zero mean and unit variance for each feature.

    Args:
        X (numpy.ndarray): Data of shape (n_samples, n_features).

    Returns:
        numpy.ndarray: Standardized data with the same shape as X.
    """
    return preprocessing.StandardScaler().fit_transform(X)
