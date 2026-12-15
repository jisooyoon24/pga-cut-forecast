"""Binary logistic regression with an explicit Bernoulli loss and gradient."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


class BatchLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Fit unregularized binary logistic regression by batch gradient descent.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Positive gradient-descent step size. Standardize features for fitting.
    max_iterations : int, default=2000
        Maximum number of gradient evaluations.
    tolerance : float, default=1e-8
        Stop when the Euclidean norm of the gradient reaches this threshold.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted weights for the affine log-odds.
    intercept_ : float
        Fitted log-odds for a row of zero-valued features.
    classes_ : ndarray of shape (2,)
        Probability column order, always zero then one.
    loss_history_ : ndarray
        Mean Bernoulli negative log-likelihood evaluated during fitting.
    n_features_in_ : int
        Number of features expected for prediction.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 2000,
        tolerance: float = 1e-8,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the affine logit to binary targets encoded as zero and one."""
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if (
            not isinstance(self.max_iterations, (int, np.integer))
            or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer")
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be nonnegative and finite")

        array = _validated_features(features)
        labels = _validated_binary_labels(targets, len(array))

        weights = np.zeros(array.shape[1])
        bias = 0.0
        losses: list[float] = []
        for _ in range(self.max_iterations):
            logits = array @ weights + bias
            if not np.isfinite(logits).all():
                raise ValueError(
                    "logits became non-finite. Scale features or lower the step size."
                )
            losses.append(_mean_bernoulli_loss(logits, labels))
            residual = _sigmoid(logits) - labels
            gradient = array.T @ residual / len(array)
            bias_gradient = float(residual.mean())
            if np.hypot(np.linalg.norm(gradient), bias_gradient) <= self.tolerance:
                break
            weights -= self.learning_rate * gradient
            bias -= self.learning_rate * bias_gradient

        self.coef_ = weights
        self.intercept_ = bias
        self.classes_ = np.array([0, 1])
        self.loss_history_ = np.asarray(losses)
        self.n_features_in_ = array.shape[1]
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return probabilities for zero and one in separate columns."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict_proba")
        array = _validated_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("prediction feature count differs from fitting")
        probability = _sigmoid(array @ self.coef_ + self.intercept_)
        return np.column_stack((1.0 - probability, probability))

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Predict class one when its probability is at least one half."""
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int64)


def _validated_features(features: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(features, dtype=float)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError("features must be a nonempty two-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError("feature values must be finite")
    return array


def _validated_binary_labels(targets: ArrayLike, n_rows: int) -> NDArray[np.float64]:
    labels = np.asarray(targets, dtype=float)
    if labels.shape != (n_rows,) or not np.array_equal(np.unique(labels), [0.0, 1.0]):
        raise ValueError("targets must have one binary label per row and both classes")
    return labels


def _mean_bernoulli_loss(
    logits: NDArray[np.float64], labels: NDArray[np.float64]
) -> float:
    #logaddexp evaluates the Bernoulli loss without exponentiating logits
    return float(np.logaddexp(0.0, (1.0 - 2.0 * labels) * logits).mean())


def _sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.exp(-np.logaddexp(0.0, -logits))
