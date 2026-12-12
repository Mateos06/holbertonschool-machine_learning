#!/usr/bin/env python3
"""K-means clustering with scikit-learn."""

import sklearn.cluster


def kmeans(X, k):
    """Return fitted centroids and the cluster index of each observation."""
    model = sklearn.cluster.KMeans(n_clusters=k).fit(X)
    return model.cluster_centers_, model.labels_
