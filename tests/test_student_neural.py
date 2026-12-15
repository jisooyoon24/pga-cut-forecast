"""Check the neural network's analytical gradients and inference contract."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.neural import (
    SingleHiddenLayerClassifier,
    _loss_and_gradients,
    _NetworkParameters,
)


def test_backpropagation_matches_central_differences_in_both_layers() -> None:
    features = np.array([[0.2, -0.7], [0.9, 0.3], [-0.8, 0.5], [-0.1, 0.6]])
    targets = np.array([0.0, 1.0, 1.0, 0.0])
    point = np.linspace(-0.4, 0.5, 13)

    def unpack(values: NDArray[np.float64]) -> _NetworkParameters:
        return _NetworkParameters(
            values[:6].reshape(2, 3), values[6:9], values[9:12], float(values[12])
        )

    def independent_loss(values: NDArray[np.float64]) -> float:
        w1, b1, w2, b2 = values[:6].reshape(2, 3), values[6:9], values[9:12], values[12]
        logits = np.tanh(features @ w1 + b1) @ w2 + b2
        return float(np.mean(np.logaddexp(0.0, logits) - targets * logits))

    loss, gradient = _loss_and_gradients(features, targets, unpack(point))
    analytical = np.concatenate(
        [
            gradient.hidden_weights.ravel(),
            gradient.hidden_bias,
            gradient.output_weights,
            [gradient.output_bias],
        ]
    )
    step = 1e-6
    numerical = [
        (independent_loss(point + shift) - independent_loss(point - shift)) / (2 * step)
        for shift in step * np.eye(len(point))
    ]

    assert loss == pytest.approx(independent_loss(point))
    np.testing.assert_allclose(analytical, numerical, atol=1e-8, rtol=1e-6)


def test_seeded_network_learns_a_nonlinear_xor_case() -> None:
    features = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
    targets = [0, 1, 1, 0]
    model = create_student_algorithm(
        "single_hidden_layer_classifier", random_state=438
    ).fit(features, targets)
    second = SingleHiddenLayerClassifier(random_state=438).fit(features, targets)

    assert model.loss_history_.shape == (2001,)
    assert model.loss_history_[-1] < 0.05
    assert model.loss_history_[-1] < model.loss_history_[0]
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (4, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(features), targets)
    np.testing.assert_array_equal(probabilities, second.predict_proba(features))
    np.testing.assert_array_equal(model.loss_history_, second.loss_history_)


@pytest.mark.parametrize(
    "parameters, field",
    [
        ({"hidden_units": 0}, "hidden_units"),
        ({"learning_rate": np.inf}, "learning_rate"),
        ({"epochs": 0}, "epochs"),
        ({"random_state": -1}, "random_state"),
    ],
)
def test_neural_network_rejects_invalid_settings(
    parameters: dict[str, int | float], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        SingleHiddenLayerClassifier(**parameters).fit([[0.0], [1.0]], [0, 1])


def test_neural_network_validates_state_labels_and_feature_count() -> None:
    model = SingleHiddenLayerClassifier(epochs=1, random_state=438)
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict_proba([[0.0]])
    with pytest.raises(ValueError, match="both classes"):
        model.fit([[0.0], [1.0]], [1, 1])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[0.0], [np.nan]], [0, 1])
    model.fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="feature count"):
        model.predict([[0.0, 1.0]])
