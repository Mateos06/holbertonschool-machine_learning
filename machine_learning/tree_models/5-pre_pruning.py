#!/usr/bin/env python3
"""Module for tuning decision tree pre-pruning hyperparameters."""


from sklearn import model_selection


def prepruning(X, y, clf):
    """Find the best pre-pruning hyperparameters using grid search.

    Args:
        X: Input features.
        y: Target labels.
        clf: An untrained Scikit-learn DecisionTreeClassifier instance.

    Returns:
        A dictionary containing the best combination of hyperparameters.
    """
    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': range(2, 5),
        'min_samples_leaf': range(2, 5),
        'min_samples_split': range(2, 5)
    }
    search = model_selection.GridSearchCV(clf, param_grid)
    search.fit(X, y)
    return search.best_params_
