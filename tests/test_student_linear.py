"""Check closed-form least squares on exact and differential cases."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.linear import SVDLinearRegressor


def test_svd_ols_recovers_a_known_line_with_nonzero_training_means() -> None:
    #centered cross-product is 8 and the centered sum of squares is 2.
    model = create_student_algorithm("svd_linear_regression").fit(
        [[2.0], [3.0], [4.0]], [11.0, 15.0, 19.0]
    )
    np.testing.assert_allclose(model.coef_, [4.0])
    assert model.intercept_ == pytest.approx(3.0)
    assert model.rank_ == 1
    np.testing.assert_allclose(model.predict([[0.0], [5.0]]), [3.0, 23.0])


def test_svd_ols_splits_slope_between_identical_columns_and_ignores_constants() -> None:
    features = [[1.0, 1.0, 0.1], [2.0, 2.0, 0.1], [3.0, 3.0, 0.1]]
    model = SVDLinearRegressor().fit(features, [5.0, 8.0, 11.0])
    assert model.rank_ == 1
    np.testing.assert_allclose(model.coef_, [1.5, 1.5, 0.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(2.0)
    np.testing.assert_allclose(model.predict([[4.0, 4.0, 0.1]]), [14.0])


def test_svd_ols_matches_trusted_multifeature_least_squares() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(30, 3)) + [4.0, -2.0, 9.0]
    targets = 2.5 + features @ [0.8, -1.4, 2.0] + rng.normal(0.0, 0.2, len(features))
    query = [[5.0, -2.5, 8.0], [3.0, -3.0, 10.0]]
    model = SVDLinearRegressor().fit(features, targets)
    trusted = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(model.coef_, trusted.coef_)
    assert model.intercept_ == pytest.approx(trusted.intercept_)
    np.testing.assert_allclose(model.predict(query), trusted.predict(query))


def test_svd_ols_reports_invalid_state_and_inputs() -> None:
    model = SVDLinearRegressor()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="one value"):
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[0.0], [1.0]], [0.0, np.nan])
    with pytest.raises(ValueError, match="rcond"):
        SVDLinearRegressor(rcond=-0.1).fit([[0.0], [1.0]], [0.0, 1.0])
    model.fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="feature count"):
        model.predict([[0.0, 1.0]])


def test_svd_ols_reports_overflow_instead_of_returning_zero_slopes() -> None:
    with pytest.raises(ValueError, match="SVD"):
        SVDLinearRegressor().fit([[-1.4e308], [1.4e308]], [-1.0, 1.0])
