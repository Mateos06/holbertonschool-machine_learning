#!/usr/bin/env python3
"""Evaluate K-Means clustering using inertia and silhouette scores."""

from sklearn import metrics
K_Means = __import__('2-k_means').K_Means


def optimal_k(X, max_clusters, random_state):
    """Evaluate cluster counts from 2 through max_clusters, inclusive.

    Args:
        X (numpy.ndarray): Data of shape (n_samples, n_features).
        max_clusters (int): Maximum number of clusters to evaluate.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: Lists of cluster counts, inertia values, and
            silhouette scores.
    """
    ks = list(range(2, max_clusters + 1))
    inertia_values = []
    silhouette_values = []

    for k in ks:
        model = K_Means(X, n_clusters=k, random_state=random_state)

        inertia_values.append(float(model.inertia_))

        silhouette_values.append(
            float(metrics.silhouette_score(X, model.labels_))
        )

    return ks, inertia_values, silhouette_values
