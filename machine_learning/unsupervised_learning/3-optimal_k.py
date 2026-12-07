#!/usr/bin/env python3
"""Evaluate K-Means clustering performance."""

from sklearn import metrics

K_Means = __import__('2-k_means').K_Means


def optimal_k(X, max_clusters, random_state):
    """Return cluster numbers, inertia values and silhouette scores."""
    ks = []
    inertias = []
    silhouettes = []

    for k in range(2, max_clusters + 1):
        model = K_Means(X, k, random_state)

        ks.append(k)
        inertias.append(float(model.inertia_))
        silhouettes.append(
            float(metrics.silhouette_score(X, model.labels_))
        )

    return ks, inertias, silhouettes
