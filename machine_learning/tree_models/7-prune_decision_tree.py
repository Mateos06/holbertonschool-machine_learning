#!/usr/bin/env python3
"""Module for training and evaluating cost-complexity pruned trees."""


from sklearn import tree

train_tree = __import__('1-train').train_tree


def prune_and_evaluate_trees(X_train, y_train, X_test, y_test, ccp_alphas,
                             random_state, min_samples_leaf,
                             min_samples_split):
    """Train and score a decision tree for each pruning alpha.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Testing features.
        y_test: Testing labels.
        ccp_alphas: Pruning alpha values.
        random_state: Seed used for reproducibility.
        min_samples_leaf: Minimum samples required at a leaf node.
        min_samples_split: Minimum samples required to split a node.

    Returns:
        A tuple (clfs, train_scores, test_scores) containing lists of trained
        classifiers and their accuracy scores, in the order of ccp_alphas.
    """
    clfs = []
    train_scores = []
    test_scores = []

    for ccp_alpha in ccp_alphas:
        clf = tree.DecisionTreeClassifier(
            ccp_alpha=ccp_alpha,
            random_state=random_state,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split
        )
        train_tree(clf, X_train, y_train)
        clfs.append(clf)
        train_scores.append(clf.score(X_train, y_train))
        test_scores.append(clf.score(X_test, y_test))

    return clfs, train_scores, test_scores
