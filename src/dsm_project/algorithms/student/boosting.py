"""First-order gradient boosting for binary Bernoulli loss."""

from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.logistic import (
    _mean_bernoulli_loss,
    _sigmoid,
    _validated_binary_labels,
    _validated_features,
)
from dsm_project.algorithms.student.trees import (
    SquaredErrorTreeRegressor,
    _validate_growth_limits,
)


class LogisticGradientBoostingClassifier(ClassifierMixin, BaseEstimator):
    """Fit a sequence of regression trees to logistic pseudo-residuals.

    The initial logit is the log-odds of the observed positive-class rate.
    Each stage fits a tree to ``y - sigmoid(logits)`` and adds the shrunken
    tree prediction to the current logits. Targets must contain both
    classes, encoded as zero and one.

    Parameters
    ----------
    n_estimators : int, default=64
        Number of boosting stages.
    learning_rate : float, default=0.25
        Multiplier applied to each stage's logit correction, in (0, 1].
    max_depth : int, default=2
        Maximum number of splits along a path in an individual residual tree.
    min_samples_leaf : int, default=1
        Minimum number of training rows per child of a split.

    Attributes
    ----------
    initial_logit_ : float
        Fitted constant log-odds before the first tree.
    estimators_ : tuple of SquaredErrorTreeRegressor
        Regression trees fitted in boosting order.
    loss_history_ : ndarray of shape (n_estimators + 1,)
        Mean training Bernoulli loss before boosting and after each stage.
    learning_rate_ : float
        Shrinkage used by the fitted model.
    classes_ : ndarray of shape (2,)
        Class labels and probability-column order, zero then one.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 64,
        learning_rate: float = 0.25,
        max_depth: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit residual trees on the training rows and record training loss."""
        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, Integral)
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer")
        rate = self.learning_rate
        if isinstance(rate, bool) or not isinstance(rate, Real) or not 0 < rate <= 1:
            raise ValueError("learning_rate must be a real number in (0, 1]")
        _validate_growth_limits(self.max_depth, self.min_samples_leaf)
        array = _validated_features(features)
        labels = _validated_binary_labels(targets, len(array))

        class_rate = labels.mean()
        initial_logit = float(np.log(class_rate) - np.log1p(-class_rate))
        logits = np.full(len(array), initial_logit)
        losses = [_mean_bernoulli_loss(logits, labels)]
        trees = []
        for _ in range(self.n_estimators):
            #negative gradient of Bernoulli loss is observed minus predicted
            residuals = labels - _sigmoid(logits)
            tree = SquaredErrorTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(array, residuals)
            logits += rate * tree.predict(array)
            losses.append(_mean_bernoulli_loss(logits, labels))
            trees.append(tree)

        self.initial_logit_ = initial_logit
        self.estimators_ = tuple(trees)
        self.loss_history_ = np.asarray(losses)
        self.learning_rate_ = float(rate)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = array.shape[1]
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the initial logit plus the shrunken residual-tree corrections."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before prediction")
        array = _validated_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("prediction feature count differs from fitting")
        logits = np.full(len(array), self.initial_logit_)
        for tree in self.estimators_:
            logits += self.learning_rate_ * tree.predict(array)
        return logits

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return probabilities for labels zero and one in that order."""
        probability = _sigmoid(self.decision_function(features))
        return np.column_stack((1.0 - probability, probability))

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Predict class one at a probability of one half or higher."""
        return (self.decision_function(features) >= 0.0).astype(np.int64)
