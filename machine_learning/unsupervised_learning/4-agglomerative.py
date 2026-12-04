#!/usr/bin/env python3
"""Perform agglomerative clustering with optional PCA preprocessing."""

from sklearn import cluster
from sklearn import metrics

Apply_PCA = __import__('1-pca').Apply_PCA


def Agglomerative_Clustering(X, n_clusters, random_state, n_components,
                             use_pca_data=True):
    """Fit Ward clustering and evaluate it on the data used for fitting.

    Args:
        X (numpy.ndarray): Data of shape (n_samples, n_features).
        n_clusters (int): Number of clusters to find.
        random_state (int): Random seed used for PCA.
        n_components (int): Number of PCA components to keep.
        use_pca_data (bool): Whether to apply PCA before clustering.

    Returns:
        tuple: Fitted model, data used for fitting, and silhouette score
            (None for a single cluster).
    """
    X_used = X
    if use_pca_data:
        X_used, _ = Apply_PCA(X, n_components, random_state)

    model = cluster.AgglomerativeClustering(n_clusters=n_clusters,
                                            linkage='ward')
    model.fit(X_used)

    score = None
    if n_clusters > 1:
        score = float(metrics.silhouette_score(X_used, model.labels_))

    return model, X_used, score
