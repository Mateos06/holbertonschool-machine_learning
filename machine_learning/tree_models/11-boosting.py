#!/usr/bin/env python3
"""Module for creating boosting classifiers."""


from sklearn import ensemble
import xgboost as xgb
import lightgbm as lgb


def compare_boosting_classifiers(name, n_estimators, random_state):
    """Create an untrained classifier for the specified boosting algorithm.

    Args:
        name: 'adaboost', 'gradientboosting', 'xgboost', or 'lightgbm'.
        n_estimators: Number of boosting iterations.
        random_state: Seed used for reproducibility.

    Returns:
        An untrained instance of the selected boosting classifier.

    Raises:
        ValueError: If the model name is unknown.
    """
    if name == 'adaboost':
        return ensemble.AdaBoostClassifier(
            n_estimators=n_estimators,
            random_state=random_state
        )
    if name == 'gradientboosting':
        return ensemble.GradientBoostingClassifier(
            n_estimators=n_estimators,
            random_state=random_state
        )
    if name == 'xgboost':
        return xgb.XGBClassifier(
            n_estimators=n_estimators,
            random_state=random_state
        )
    if name == 'lightgbm':
        return lgb.LGBMClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            verbose=-1
        )
    raise ValueError(f"Unknown model name '{name}'")
