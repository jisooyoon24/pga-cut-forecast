"""Affine ordinary least squares using a centered singular value decomposition."""

from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array


class SVDLinearRegressor(RegressorMixin, BaseEstimator):
    """Fit an affine least-squares model using the pseudoinverse of centered X.

    Recover the intercept from the training means. If columns are
    linearly dependent, retain the minimum-norm slopes under the chosen
    singular-value tolerance.

    Parameters
    ----------
    rcond : float or None, default=None
        Discard singular values at or below this fraction of the largest.
        None uses machine epsilon times the larger training dimension.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted slopes in the input feature units.
    intercept_ : float
        Fitted response for a zero-valued feature row.
    rank_ : int
        Numerical rank of the centered training feature matrix.
    singular_values_ : ndarray
        Singular values of the centered training feature matrix.
    n_features_in_ : int
        Number of feature columns seen during fitting.
    """

    def __init__(self, *, rcond: float | None = None) -> None:
        self.rcond = rcond

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit least-squares slopes and intercept using finite training rows."""
        array = check_array(features, dtype=np.float64)
        values = np.asarray(targets, dtype=np.float64)
        if values.shape != (len(array),):
            raise ValueError("targets must contain one value per feature row")
        if not np.isfinite(values).all():
            raise ValueError("targets must be finite")

        relative_cutoff = self.rcond
        if relative_cutoff is None:
            relative_cutoff = np.finfo(array.dtype).eps * max(array.shape)
        elif (
            isinstance(relative_cutoff, bool)
            or not isinstance(relative_cutoff, Real)
            or not 0.0 <= relative_cutoff <= 1.0
        ):
            raise ValueError("rcond must be between zero and one, or None")

        design_mean = _column_means(array)
        target_mean = float(_column_means(values[:, None])[0])
        with np.errstate(over="ignore", invalid="ignore"):
            centered_design = array - design_mean
            centered_targets = values - target_mean
        if not (
            np.isfinite(centered_design).all() and np.isfinite(centered_targets).all()
        ):
            raise ValueError("Centering overflowed. Scale the training data.")

        try:
            left, singular_values, right = np.linalg.svd(
                centered_design, full_matrices=False
            )
        except np.linalg.LinAlgError as error:
            raise ValueError("SVD failed. Scale the training data.") from error
        if not np.isfinite(singular_values).all():
            raise ValueError("Least-squares SVD overflowed. Scale the training data.")
        retained = singular_values > relative_cutoff * singular_values[0]
        #svd 
        with np.errstate(over="ignore", invalid="ignore"):
            projected_targets = left[:, retained].T @ centered_targets
            slopes = right[retained].T @ (projected_targets / singular_values[retained])
            intercept = float(target_mean - design_mean @ slopes)
        if not (np.isfinite(slopes).all() and np.isfinite(intercept)):
            raise ValueError("Least-squares coefficients overflowed. Scale the data.")

        self.coef_ = slopes
        self.intercept_ = intercept
        self.rank_ = int(retained.sum())
        self.singular_values_ = singular_values
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return one continuous prediction per feature row."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        array = check_array(features, dtype=np.float64)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("prediction feature count differs from fitting")
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = array @ self.coef_ + self.intercept_
        if not np.isfinite(predictions).all():
            raise ValueError("Least-squares predictions overflowed.")
        return predictions


def _column_means(array: NDArray[np.float64]) -> NDArray[np.float64]:
    #preserving exact constants so rounding cannot create variation
    constant = (array == array[0]).all(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        means = array.mean(axis=0)
    means[constant] = array[0, constant]
    return means
