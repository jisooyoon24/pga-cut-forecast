"""Bootstrap and aggregate the project's Gini classification trees."""

from math import isqrt
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array

from dsm_project.algorithms.student.trees import (
    GiniTreeClassifier,
    _candidate_feature_count,
    _prediction_features,
    _tree_rng,
    _validate_growth_limits,
)


class RandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Average class probabilities from bootstrap-trained Gini trees.

    Draw one training-sized sample with replacement per tree. At each split,
    its tree searches a fresh random subset of candidate features. Combine
    the trees' leaf probabilities in the full forest's class order.

    Parameters
    ----------
    n_estimators : int, default=64
        Number of classification trees.
    max_depth : int, default=2
        Maximum splits from root to leaf per tree.
    min_samples_leaf : int, default=1
        Minimum number of sampled rows allowed in each child of a split.
    max_features : int or None, default=None
        Features sampled per split. None uses the integer square root of the
        feature count.
    random_state : int or None, default=None
        Seed for bootstrap draws and tree seeds. None uses a fresh random seed.

    Attributes
    ----------
    estimators_ : tuple of GiniTreeClassifier
        Fitted trees using integer indices into ``classes_`` as labels.
    bootstrap_indices_ : tuple of ndarray
        Training row indices sampled by each tree, in estimator order.
    classes_ : ndarray
        Sorted class labels in probability-column order.
    n_features_in_ : int
        Number of numerical training features.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 64,
        max_depth: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit one Gini tree per training-sized bootstrap sample."""
        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, Integral)
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer")
        _validate_growth_limits(self.max_depth, self.min_samples_leaf)
        rng = _tree_rng(self.random_state)
        array = check_array(features, dtype=np.float64)
        labels = check_array(targets, dtype=None, ensure_2d=False)
        if labels.shape != (len(array),):
            raise ValueError("targets must contain one class label per feature row")
        check_classification_targets(labels)
        classes, encoded = np.unique(labels, return_inverse=True)
        feature_count = array.shape[1]
        requested = (
            isqrt(feature_count) if self.max_features is None else self.max_features
        )
        max_features = _candidate_feature_count(requested, feature_count)

        trees = []
        bootstrap_indices = []
        for _ in range(self.n_estimators):
            indices = rng.integers(len(array), size=len(array))
            seed = int(rng.integers(np.iinfo(np.int64).max))
            tree = GiniTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                random_state=seed,
            ).fit(array[indices], encoded[indices])
            trees.append(tree)
            bootstrap_indices.append(indices)

        self.estimators_ = tuple(trees)
        self.bootstrap_indices_ = tuple(bootstrap_indices)
        self.classes_ = classes
        self.n_features_in_ = feature_count
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the mean tree probabilities in ``classes_`` order."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict_proba")
        array = _prediction_features(features, self.n_features_in_)
        probabilities = np.zeros((len(array), len(self.classes_)))
        for tree in self.estimators_:
            #bootstrap draw can omit a class, which contributes zero.
            probabilities[:, tree.classes_] += tree.predict_proba(array)
        return probabilities / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the highest-probability class, using class order to break ties."""
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
