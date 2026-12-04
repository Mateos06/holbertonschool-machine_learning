#!/usr/bin/env python3
"""Perform principal component analysis using Scikit-learn."""

from sklearn import decomposition


def Apply_PCA(X, n_components, random_state):
    """Transform tabular data into principal component space.

    Args:
        X (numpy.ndarray): Data of shape (n_samples, n_features).
        n_components (int | float | None): Number of components, fraction
            of variance to preserve, or None to keep all components.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: Transformed data and the fitted PCA instance.
    """
    pca = decomposition.PCA(n_components=n_components,
                            random_state=random_state)
    X_pca = pca.fit_transform(X)
    return X_pca, pca
