#!/usr/bin/env python3
"""Module for retrieving and ranking random forest feature importances."""


import numpy as np


def feature_importance(rf):
    """Return feature importances and indices sorted by ascending importance.

    Args:
        rf: A trained Scikit-learn RandomForestClassifier instance.

    Returns:
        A tuple (importances, indices) of NumPy arrays containing importance
        scores in feature order and indices from least to most important.
    """
    importances = rf.feature_importances_
    indices = np.argsort(importances)
    return importances, indices
