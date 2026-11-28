#!/usr/bin/env python3
"""Module for evaluating classifier predictions."""


from sklearn import metrics


def evaluate(true_labels, predicted_labels, class_names):
    """Return a detailed classification report for the predictions.

    Args:
        true_labels: Ground truth labels.
        predicted_labels: Predicted labels.
        class_names: Class names corresponding to the label indices.

    Returns:
        A string containing precision, recall, F1-score, and support.
    """
    return metrics.classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names
    )
