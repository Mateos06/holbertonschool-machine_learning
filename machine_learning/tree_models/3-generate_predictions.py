#!/usr/bin/env python3
"""Module for generating predictions from a tree-based classifier."""


def generate_predictions(clf, X):
    """Return predicted class labels for the input samples.

    Args:
        clf: A trained Scikit-learn classifier instance.
        X: Feature matrix as a NumPy array or pandas DataFrame.

    Returns:
        A NumPy array containing the predicted class labels.
    """
    return clf.predict(X)
