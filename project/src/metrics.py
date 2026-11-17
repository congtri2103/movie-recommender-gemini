"""Metrics for explicit rating prediction and Top-K recommendations."""

import math


def rmse(actual, predicted) -> float:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must have equal, non-zero length")
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


def mae(actual, predicted) -> float:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must have equal, non-zero length")
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def precision_at_k(recommendations: list[int], relevant_items: set[int], k: int = 10) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top_k = recommendations[:k]
    if len(set(top_k)) != len(top_k):
        raise ValueError("recommendations must not contain duplicate items")
    return sum(item in relevant_items for item in top_k) / k
