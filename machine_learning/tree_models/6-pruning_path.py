#!/usr/bin/env python3
"""Module for retrieving a decision tree's cost-complexity pruning path."""


def get_pruning_path(clf, X, y):
    """Return the effective pruning alphas and corresponding leaf impurities.

    Args:
        clf: A Scikit-learn DecisionTreeClassifier instance.
        X: Input features.
        y: Target labels.

    Returns:
        A tuple of NumPy arrays (ccp_alphas, impurities) containing the
        effective alpha values and total leaf impurity at each alpha.
    """
    path = clf.cost_complexity_pruning_path(X, y)
    return path.ccp_alphas, path.impurities
