"""Centroid-based and density-based clustering for numerical features."""

from collections import deque
from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_array


class LloydKMeans(ClusterMixin, BaseEstimator):
    """Minimize within-cluster squared distances by alternating Lloyd updates.

    Each seeded restart draws distinct training profiles as initial centers.
    The run with the lowest inertia is retained. Distance ties use the lowest
    center index. Empty centers are reseeded to faraway training profiles.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of centers, at most the number of distinct training profiles.
    n_init : int, default=10
        Number of initialization attempts.
    max_iter : int, default=100
        Maximum Lloyd updates per attempt.
    tol : float, default=1e-4
        Stop when every center moves at most this Euclidean distance.
    random_state : int or None, default=None
        Seed used for the initialization draws.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Centers from the retained run.
    labels_ : ndarray of shape (n_samples,)
        Nearest-center labels at the end of the retained run.
    inertia_ : float
        Sum of squared distances to the assigned centers.
    n_iter_ : int
        Number of Lloyd updates in the retained run.
    n_features_in_ : int
        Number of input features used during fitting.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 3,
        n_init: int = 10,
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Fit the centers and retain the best restart."""
        for name in ("n_clusters", "n_init", "max_iter"):
            _positive_integer(getattr(self, name), name)
        if (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, Real)
            or not np.isfinite(self.tol)
            or self.tol < 0
        ):
            raise ValueError("tol must be finite and nonnegative")
        seed = self.random_state
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")
        array = check_array(features, dtype=np.float64)
        distinct = np.unique(array, axis=0)
        if self.n_clusters > len(distinct):
            raise ValueError("n_clusters exceeds the number of distinct feature rows")

        rng = np.random.default_rng(seed)
        starts = (
            rng.choice(len(distinct), self.n_clusters, replace=False)
            for _ in range(self.n_init)
        )
        runs = (self._run(array, distinct[indices]) for indices in starts)
        inertia, centers, labels, iterations = min(runs, key=lambda run: run[0])
        self.inertia_ = inertia
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.n_iter_ = iterations
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign each row to its closest fitted center."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict")
        array = check_array(features, dtype=np.float64)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from fitting")
        return _squared_distances(array, self.cluster_centers_).argmin(axis=1)

    def _run(
        self, features: NDArray[np.float64], centers: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64], NDArray[np.intp], int]:
        iterations = 0
        for _ in range(self.max_iter):
            iterations += 1
            distances = _squared_distances(features, centers)
            labels = distances.argmin(axis=1)
            counts = np.bincount(labels, minlength=self.n_clusters)
            filled = counts > 0
            updated = np.zeros_like(centers)
            np.add.at(updated, labels, features)
            updated[filled] /= counts[filled, None]
            if not filled.all():
                _reseed_empty_centers(features, updated, filled, distances.min(axis=1))
            max_shift = np.linalg.norm(updated - centers, axis=1).max()
            centers = updated
            if filled.all() and max_shift <= self.tol:
                break

        distances = _squared_distances(features, centers)
        labels = distances.argmin(axis=1)
        return float(distances.min(axis=1).sum()), centers, labels, iterations


class DBSCANClusterer(ClusterMixin, BaseEstimator):
    """Grow clusters from connected core points in a fixed Euclidean radius.

    The point itself counts toward its neighborhood size. A border point
    touching multiple clusters joins the first cluster reached in row order.

    Parameters
    ----------
    eps : float, default=0.5
        Positive inclusive neighborhood radius.
    min_samples : int, default=5
        Minimum population of a core point's neighborhood, including itself.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster IDs for fitted rows, with -1 for noise.
    core_sample_indices_ : ndarray
        Zero-based indices of the core observations.
    n_features_in_ : int
        Number of features used to define distances.
    """

    def __init__(self, *, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Find connected core neighborhoods and attach nearby border points."""
        if (
            isinstance(self.eps, bool)
            or not isinstance(self.eps, Real)
            or not np.isfinite(self.eps)
            or self.eps <= 0
        ):
            raise ValueError("eps must be positive and finite")
        _positive_integer(self.min_samples, "min_samples")
        array = check_array(features, dtype=np.float64)
        neighborhoods = np.sqrt(_squared_distances(array, array)) <= self.eps
        core = neighborhoods.sum(axis=1) >= self.min_samples
        labels = np.full(len(array), -1, dtype=np.intp)

        cluster = 0
        for seed in np.flatnonzero(core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            pending = deque([seed])
            while pending:
                new = neighborhoods[pending.popleft()] & (labels == -1)
                labels[new] = cluster
                #border points receive a label but do not expand the neighborhood
                pending.extend(np.flatnonzero(new & core))
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        self.n_features_in_ = array.shape[1]
        return self


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _squared_distances(
    features: NDArray[np.float64], references: NDArray[np.float64]
) -> NDArray[np.float64]:
    with np.errstate(over="ignore"):
        differences = features[:, None, :] - references[None, :, :]
        distances = np.einsum("ijk,ijk->ij", differences, differences)
    if not np.isfinite(distances).all():
        raise ValueError("Distances overflowed. Scale the features.")
    return distances


def _reseed_empty_centers(
    features: NDArray[np.float64],
    centers: NDArray[np.float64],
    filled: NDArray[np.bool_],
    distances: NDArray[np.float64],
) -> None:
    used = {tuple(center) for center in centers[filled]}
    candidates = np.argsort(-distances, kind="stable")
    unused_rows = (row for row in candidates if tuple(features[row]) not in used)
    for center_index in np.flatnonzero(~filled):
        candidate = features[next(unused_rows)]
        centers[center_index] = candidate
        used.add(tuple(candidate))
