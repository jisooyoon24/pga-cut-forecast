"""Classification trees using weighted Gini impurity and empirical leaf rates."""

from dataclasses import dataclass
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array

_IMPURITY_TOLERANCE = 1e-15


@dataclass(frozen=True)
class _Leaf:
    probabilities: NDArray[np.float64]


@dataclass(frozen=True)
class _Split:
    feature_index: int
    threshold: float
    left: _Leaf | Self
    right: _Leaf | Self


class GiniTreeClassifier(ClassifierMixin, BaseEstimator):
    """Fit a classification tree by greedily reducing weighted Gini impurity.

    Each split compares one numeric feature to a threshold, routing equality
    to the left. The search breaks ties by feature order, then by the smallest
    threshold. Each leaf predicts the training proportions of the classes.

    Parameters:
    max_depth : int, default=2
    - Maximum splits on a path from the root to a leaf.
    min_samples_leaf : int, default=1
    - Minimum number of training rows allowed in each child of a split.

    Attributes:
    classes_ : ndarray
    - Sorted class labels in the order of the columns in ``predict_proba``.
    n_features_in_ : int
    - Number of numeric features seen during fitting.
    tree_ : _Split or _Leaf
    -Fitted root node containing either a decision or leaf probabilities.
    """

    def __init__(self, *, max_depth: int = 2, min_samples_leaf: int = 1) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow a tree from finite numeric features and one class label per row."""
        for name in ("max_depth", "min_samples_leaf"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        array = check_array(features, dtype=np.float64)
        labels = check_array(targets, ensure_2d=False, dtype=None)
        if labels.shape != (len(array),):
            raise ValueError("targets must contain one class label per feature row")
        check_classification_targets(labels)
        classes, encoded = np.unique(labels, return_inverse=True)

        root = self._grow(array, encoded, len(classes), depth=0)
        self.classes_ = classes
        self.n_features_in_ = array.shape[1]
        self.tree_ = root
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return an array of class probabilities in ``classes_`` order."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before predict_proba")
        array = check_array(features, dtype=np.float64)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("prediction feature count differs from fitting")

        probabilities = np.empty((len(array), len(self.classes_)))
        for index, row in enumerate(array):
            node = self.tree_
            while isinstance(node, _Split):
                goes_left = row[node.feature_index] <= node.threshold
                node = node.left if goes_left else node.right
            probabilities[index] = node.probabilities
        return probabilities

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the most likely class, preferring the first class in a tie."""
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]

    def _grow(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.intp],
        n_classes: int,
        depth: int,
    ) -> _Split | _Leaf:
        counts = np.bincount(targets, minlength=n_classes)
        if (
            depth == self.max_depth
            or len(targets) < 2 * self.min_samples_leaf
            or np.count_nonzero(counts) == 1
        ):
            return _Leaf(counts / len(targets))

        split = _best_split(features, targets, counts, self.min_samples_leaf)
        if split is None:
            return _Leaf(counts / len(targets))

        feature, threshold = split
        left = features[:, feature] <= threshold
        return _Split(
            feature,
            threshold,
            self._grow(features[left], targets[left], n_classes, depth + 1),
            self._grow(features[~left], targets[~left], n_classes, depth + 1),
        )


def _best_split(
    features: NDArray[np.float64],
    targets: NDArray[np.intp],
    counts: NDArray[np.intp],
    min_samples_leaf: int,
) -> tuple[int, float] | None:
    best_impurity = float(_gini(counts[None, :])[0])
    best_split = None
    #position = the number of sorted rows that would go to the left
    positions = np.arange(min_samples_leaf, len(targets) - min_samples_leaf + 1)
    for feature in range(features.shape[1]):
        order = np.argsort(features[:, feature], kind="stable")
        values = features[order, feature]
        distinct = positions[values[positions - 1] < values[positions]]
        if distinct.size == 0:
            continue

        #prefix counts let us score all valid thresholds after sorting once
        indicators = targets[order, None] == np.arange(len(counts))
        left = np.cumsum(indicators, axis=0)[distinct - 1]
        right = counts - left
        weighted = (
            distinct * _gini(left) + (len(targets) - distinct) * _gini(right)
        ) / len(targets)
        lowest = weighted.min()
        if lowest >= best_impurity - _IMPURITY_TOLERANCE:
            continue

        best = np.flatnonzero(weighted <= lowest + _IMPURITY_TOLERANCE)[0]
        best_impurity = float(lowest)
        position = distinct[best]
        lower, upper = float(values[position - 1]), float(values[position])
        #midpoint can round up to the next observed value
        midpoint = lower / 2.0 + upper / 2.0
        threshold = midpoint if lower <= midpoint < upper else lower
        best_split = (feature, threshold)
    return best_split


def _gini(counts: NDArray[np.intp]) -> NDArray[np.float64]:
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    return 1.0 - np.square(probabilities).sum(axis=1)
