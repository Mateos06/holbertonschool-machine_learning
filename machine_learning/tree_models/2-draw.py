#!/usr/bin/env python3
"""Module for displaying a decision tree as readable text."""


from sklearn import tree


def draw(clf, feature_names, class_names):
    """Print the structure of a trained decision tree classifier.

    Args:
        clf: A trained Scikit-learn DecisionTreeClassifier instance.
        feature_names: Names of the input features, in column order.
        class_names: Target class names, in clf.classes_ order.

    Returns:
        None.
    """
    print(tree.export_text(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        max_depth=clf.get_depth()
    ))
