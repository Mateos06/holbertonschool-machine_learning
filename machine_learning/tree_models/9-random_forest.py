#!/usr/bin/env python3
"""Module for creating a random forest classifier."""


from sklearn import ensemble


def random_forest(n_estimators, random_state):
    """Create and return a random forest classifier.

    Args:
        n_estimators: Number of trees in the forest.
        random_state: Seed used for reproducibility.

    Returns:
        An untrained Scikit-learn RandomForestClassifier instance.
    """
    model = ensemble.RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )
    return model
