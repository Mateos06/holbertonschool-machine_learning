#!/usr/bin/env python3
"""Ward hierarchical clustering and dendrogram visualization."""

import scipy.cluster.hierarchy
import matplotlib.pyplot as plt


def agglomerative(X, dist):
    """Plot the Ward tree and return labels at the cophenetic distance cut."""
    tree = scipy.cluster.hierarchy.linkage(X, method='ward')
    labels = scipy.cluster.hierarchy.fcluster(tree, dist, criterion='distance')
    scipy.cluster.hierarchy.dendrogram(tree, color_threshold=dist)
    plt.show()
    return labels
