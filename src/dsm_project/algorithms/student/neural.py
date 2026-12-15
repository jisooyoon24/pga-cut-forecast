"""A NumPy binary neural network with a single tanh hidden layer."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class _NetworkParameters:
    hidden_weights: NDArray[np.float64]
    hidden_bias: NDArray[np.float64]
    output_weights: NDArray[np.float64]
    output_bias: float


class SingleHiddenLayerClassifier(ClassifierMixin, BaseEstimator):
    """Fit a tanh hidden layer and a sigmoid output by batch gradient descent.

    The network learns from binary cross-entropy evaluated on the output
    logits. It initializes weights with Glorot-normal scaling and starts
    biases at zero. Targets must contain both classes, encoded as 0 and 1.

    Parameters
    ----------
    hidden_units : int, default=8
        Number of neurons in the hidden layer.
    learning_rate : float, default=0.1
        Positive full-batch gradient-descent step size.
    epochs : int, default=2000
        Number of updates over the entire training set.
    random_state : int or None, default=None
        Seed for the initial weights. None uses a fresh random seed.

    Attributes
    ----------
    parameters_ : _NetworkParameters
        Fitted weights and biases for the hidden and output layers.
    loss_history_ : ndarray of shape (epochs + 1,)
        Mean training cross-entropy before the first update and after each update.
    classes_ : ndarray of shape (2,)
        Probability-column order, zero then one.
    n_features_in_ : int
        Number of input features observed during fitting.
    """

    def __init__(
        self,
        *,
        hidden_units: int = 8,
        learning_rate: float = 0.1,
        epochs: int = 2000,
        random_state: int | None = None,
    ) -> None:
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit both layers using analytical gradients of the mean loss."""
        for name in ("hidden_units", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        rate = self.learning_rate
        if (
            isinstance(rate, bool)
            or not isinstance(rate, Real)
            or not np.isfinite(rate)
            or rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")
        seed = self.random_state
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")

        array = _validated_features(features)
        labels = _validated_binary_labels(targets, len(array))
        n_features = array.shape[1]
        rng = np.random.default_rng(seed)
        hidden_scale = np.sqrt(2.0 / (n_features + self.hidden_units))
        output_scale = np.sqrt(2.0 / (self.hidden_units + 1))
        parameters = _NetworkParameters(
            rng.normal(0.0, hidden_scale, (n_features, self.hidden_units)),
            np.zeros(self.hidden_units),
            rng.normal(0.0, output_scale, self.hidden_units),
            0.0,
        )
        losses = np.empty(self.epochs + 1)
        for epoch in range(self.epochs):
            losses[epoch], gradient = _loss_and_gradients(array, labels, parameters)
            parameters = _NetworkParameters(
                parameters.hidden_weights - rate * gradient.hidden_weights,
                parameters.hidden_bias - rate * gradient.hidden_bias,
                parameters.output_weights - rate * gradient.output_weights,
                parameters.output_bias - rate * gradient.output_bias,
            )
        _, logits = _forward(array, parameters)
        losses[-1] = _mean_bernoulli_loss(logits, labels)

        self.parameters_ = parameters
        self.loss_history_ = losses
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = n_features
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the fitted network's one-dimensional logit scores."""
        if not hasattr(self, "parameters_"):
            raise RuntimeError("fit must be called before prediction")
        array = _validated_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("prediction feature count differs from fitting")
        _, logits = _forward(array, self.parameters_)
        return logits

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return probabilities for classes zero and one in that order."""
        probabilities = _sigmoid(self.decision_function(features))
        return np.column_stack((1.0 - probabilities, probabilities))

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Predict class one at a probability of one half or higher."""
        return (self.decision_function(features) >= 0).astype(np.int64)


def _forward(
    features: NDArray[np.float64], parameters: _NetworkParameters
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    with np.errstate(over="ignore", invalid="ignore"):
        hidden_logits = features @ parameters.hidden_weights + parameters.hidden_bias
        hidden = np.tanh(hidden_logits)
        logits = hidden @ parameters.output_weights + parameters.output_bias
    if not np.isfinite(hidden_logits).all() or not np.isfinite(logits).all():
        raise ValueError(
            "Network scores became non-finite. Scale features or lower the step size."
        )
    return hidden, logits


def _loss_and_gradients(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    parameters: _NetworkParameters,
) -> tuple[float, _NetworkParameters]:
    hidden, logits = _forward(features, parameters)
    output_delta = (_sigmoid(logits) - targets) / len(targets)
    #output weights transmit the loss sensitivity back to each hidden unit.
    hidden_delta = output_delta[:, None] * parameters.output_weights * (1.0 - hidden**2)
    gradients = _NetworkParameters(
        features.T @ hidden_delta,
        hidden_delta.sum(axis=0),
        hidden.T @ output_delta,
        float(output_delta.sum()),
    )
    return _mean_bernoulli_loss(logits, targets), gradients
