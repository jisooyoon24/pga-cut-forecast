"""Greedy classification and regression trees for numeric features."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array

_IMPURITY_TOLERANCE = 1e-15


@dataclass(frozen=True)
class _Leaf:
    probabilities: NDArray[np.float64]


@dataclass(frozen=True)
class _Split[Leaf]:
    feature_index: int
    threshold: float
    left: Leaf | Self
    right: Leaf | Self


@dataclass(frozen=True)
class _RegressionLeaf:
    mean: float


class GiniTreeClassifier(ClassifierMixin, BaseEstimator):
    """Fit a classification tree by greedily reducing weighted Gini impurity.

    Each split compares one numeric feature to a threshold, routing equality
    to the left. The search breaks ties by feature order, then by the smallest
    threshold. Each leaf predicts the training proportions of the classes.

    Parameters
    ----------
    max_depth : int, default=2
        Maximum splits on a path from the root to a leaf.
    min_samples_leaf : int, default=1
        Minimum number of training rows allowed in each child of a split.
    max_features : int or None, default=None
        Number of candidate features sampled independently at each split.
        None searches all features.
    random_state : int or None, default=None
        Seed for feature sampling. None uses a fresh random seed.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels in the order of the columns in ``predict_proba``.
    n_features_in_ : int
        Number of numeric features seen during fitting.
    tree_ : _Split or _Leaf
        Fitted root node containing either a decision or leaf probabilities.
    """

    def __init__(
        self,
        *,
        max_depth: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow a tree from finite numeric features and one class label per row."""
        _validate_growth_limits(self.max_depth, self.min_samples_leaf)

        array = check_array(features, dtype=np.float64)
        labels = check_array(targets, ensure_2d=False, dtype=None)
        if labels.shape != (len(array),):
            raise ValueError("targets must contain one class label per feature row")
        check_classification_targets(labels)
        classes, encoded = np.unique(labels, return_inverse=True)
        feature_count = _candidate_feature_count(self.max_features, array.shape[1])
        rng = _tree_rng(self.random_state)

        root = self._grow(array, encoded, len(classes), feature_count, rng, depth=0)
        self.classes_ = classes
        self.n_features_in_ = array.shape[1]
        self.tree_ = root
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return an array of class probabilities in ``classes_`` order."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before predict_proba")
        array = _prediction_features(features, self.n_features_in_)
        probabilities = np.empty((len(array), len(self.classes_)))
        for index, row in enumerate(array):
            probabilities[index] = _leaf_for_row(self.tree_, row).probabilities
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
        feature_count: int,
        rng: np.random.Generator,
        depth: int,
    ) -> _Split[_Leaf] | _Leaf:
        counts = np.bincount(targets, minlength=n_classes)
        if (
            depth == self.max_depth
            or len(targets) < 2 * self.min_samples_leaf
            or np.count_nonzero(counts) == 1
        ):
            return _Leaf(counts / len(targets))

        candidate_features = None
        if feature_count < features.shape[1]:
            chosen = rng.choice(features.shape[1], size=feature_count, replace=False)
            candidate_features = sorted(chosen.tolist())

        split = _best_gini_split(
            features, targets, counts, self.min_samples_leaf, candidate_features
        )
        if split is None:
            return _Leaf(counts / len(targets))

        feature, threshold = split
        left = features[:, feature] <= threshold
        child_depth = depth + 1
        return _Split(
            feature,
            threshold,
            self._grow(
                features[left],
                targets[left],
                n_classes,
                feature_count,
                rng,
                child_depth,
            ),
            self._grow(
                features[~left],
                targets[~left],
                n_classes,
                feature_count,
                rng,
                child_depth,
            ),
        )


class SquaredErrorTreeRegressor(RegressorMixin, BaseEstimator):
    """Predict continuous targets using a greedy squared-error tree.

    A split maximizes the reduction in the sum of squared errors around the
    child means. Ties use feature order, then the lower threshold. A feature
    value equal to the threshold goes left. A terminal node predicts the
    arithmetic mean of its training targets.

    Parameters
    ----------
    max_depth : int, default=2
        Maximum number of splits on any path from the root.
    min_samples_leaf : int, default=1
        Minimum number of training rows in either child of a split.

    Attributes
    ----------
    n_features_in_ : int
        Number of feature columns seen during fitting.
    tree_ : _Split or _RegressionLeaf
        Fitted root containing either a decision or a leaf mean.
    """

    def __init__(self, *, max_depth: int = 2, min_samples_leaf: int = 1) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the tree on a finite feature matrix and one target per row."""
        _validate_growth_limits(self.max_depth, self.min_samples_leaf)
        array = check_array(features, dtype=np.float64)
        values = check_array(targets, ensure_2d=False, dtype=np.float64)
        if values.shape != (len(array),):
            raise ValueError("targets must contain one value per feature row")

        self.tree_ = self._grow(array, values, depth=0)
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return one predicted target per feature row."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before predict")
        array = _prediction_features(features, self.n_features_in_)
        return np.array([_leaf_for_row(self.tree_, row).mean for row in array])

    def _grow(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        depth: int,
    ) -> _Split[_RegressionLeaf] | _RegressionLeaf:
        # A common scale preserves the split ranking and keeps sums finite.
        scale = float(np.max(np.abs(targets)))
        scaled = targets / scale if scale else targets
        average = float(scaled.mean())
        if (
            depth == self.max_depth
            or len(targets) < 2 * self.min_samples_leaf
            or np.all(targets == targets[0])
        ):
            return _RegressionLeaf(average * scale)

        split = _best_squared_error_split(
            features, scaled - average, self.min_samples_leaf
        )
        if split is None:
            return _RegressionLeaf(average * scale)

        feature, threshold = split
        left = features[:, feature] <= threshold
        return _Split(
            feature,
            threshold,
            self._grow(features[left], targets[left], depth + 1),
            self._grow(features[~left], targets[~left], depth + 1),
        )


def _validate_growth_limits(max_depth: int, min_samples_leaf: int) -> None:
    limits = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def _candidate_feature_count(max_features: int | None, n_features: int) -> int:
    if max_features is None:
        return n_features
    if (
        isinstance(max_features, bool)
        or not isinstance(max_features, Integral)
        or not 1 <= max_features <= n_features
    ):
        raise ValueError("max_features must be an integer from 1 to the feature count")
    return int(max_features)


def _tree_rng(random_state: int | None) -> np.random.Generator:
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer or None")
    return np.random.default_rng(random_state)


def _prediction_features(features: ArrayLike, n_features: int) -> NDArray[np.float64]:
    array = check_array(features, dtype=np.float64)
    if array.shape[1] != n_features:
        raise ValueError("prediction feature count differs from fitting")
    return array


def _leaf_for_row[Leaf](
    node: _Split[Leaf] | Leaf, row: NDArray[np.float64]
) -> Leaf:
    while isinstance(node, _Split):
        goes_left = row[node.feature_index] <= node.threshold
        node = node.left if goes_left else node.right
    return node


def _split_candidates(
    features: NDArray[np.float64],
    min_samples_leaf: int,
    candidate_features: Iterable[int] | None = None,
) -> Iterator[tuple[int, NDArray[np.intp], NDArray[np.intp]]]:
    #position= number of sorted rows that would go to the left
    positions = np.arange(min_samples_leaf, len(features) - min_samples_leaf + 1)
    indices = (
        range(features.shape[1]) if candidate_features is None else candidate_features
    )
    for feature in indices:
        order = np.argsort(features[:, feature], kind="stable")
        values = features[order, feature]
        distinct = positions[values[positions - 1] < values[positions]]
        if distinct.size > 0:
            yield feature, order, distinct


def _split_threshold(
    features: NDArray[np.float64], feature: int, order: NDArray[np.intp], position: int
) -> float:
    lower = float(features[order[position - 1], feature])
    upper = float(features[order[position], feature])
    #midpoint can round up to the next observed value
    midpoint = lower / 2.0 + upper / 2.0
    return midpoint if lower <= midpoint < upper else lower


def _best_gini_split(
    features: NDArray[np.float64],
    targets: NDArray[np.intp],
    counts: NDArray[np.intp],
    min_samples_leaf: int,
    candidate_features: Iterable[int] | None = None,
) -> tuple[int, float] | None:
    best_impurity = float(_gini(counts[None, :])[0])
    best_split = None
    candidates = _split_candidates(features, min_samples_leaf, candidate_features)
    for feature, order, distinct in candidates:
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
        threshold = _split_threshold(features, feature, order, int(distinct[best]))
        best_split = (feature, threshold)
    return best_split


def _best_squared_error_split(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    min_samples_leaf: int,
) -> tuple[int, float] | None:
    best_gain = 0.0
    best_split = None
    for feature, order, left_size in _split_candidates(features, min_samples_leaf):
        prefix = np.cumsum(targets[order])
        left_sum = prefix[left_size - 1]
        right_size = len(targets) - left_size
        right_sum = prefix[-1] - left_sum
        mean_difference = left_sum / left_size - right_sum / right_size
        #the between-child sum of squares equals the reduction in SSE
        gain = (left_size / len(targets)) * right_size * mean_difference**2
        highest = float(gain.max())
        if highest <= best_gain or np.isclose(highest, best_gain, rtol=1e-12, atol=0.0):
            continue
        best = np.flatnonzero(np.isclose(gain, highest, rtol=1e-12, atol=0.0))[0]
        best_gain = highest
        threshold = _split_threshold(features, feature, order, int(left_size[best]))
        best_split = (feature, threshold)
    return best_split


def _gini(counts: NDArray[np.intp]) -> NDArray[np.float64]:
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    return 1.0 - np.square(probabilities).sum(axis=1)
