#!/usr/bin/env python3
"""Module for selecting the best cost-complexity pruning alpha."""


def get_best_alpha(clfs, train_scores, test_scores, ccp_alphas):
    """Select by highest test accuracy, smallest gap, then largest alpha.

    Args:
        clfs: Trained decision tree classifiers.
        train_scores: Training accuracy scores for the classifiers.
        test_scores: Testing accuracy scores for the classifiers.
        ccp_alphas: Pruning alpha values corresponding to the classifiers.

    Returns:
        A tuple (best_alpha, best_clf) containing the selected pruning alpha
        and its trained classifier. Accuracy gaps are absolute differences.
    """
    best_index = max(
        range(len(clfs)),
        key=lambda i: (
            test_scores[i],
            -abs(train_scores[i] - test_scores[i]),
            ccp_alphas[i]
        )
    )
    return ccp_alphas[best_index], clfs[best_index]
