"""Explore PGA opening round structure without fitting to cut outcomes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.data.round_one import ROUND_ONE_PROFILE_COLUMNS

KMEANS_CANDIDATES = (2, 3, 4)
PROFILE_CLUSTERS = 3
DBSCAN_RADII = (0.20, 0.35, 0.50)
PROFILE_RADIUS = 0.35
DBSCAN_MIN_SAMPLES = 5
SEED = 438
COMPONENT_NAMES = ["PC1", "PC2"]


@dataclass(frozen=True)
class RoundOneProfilesResult:
    """Fitted-space diagnostics, profile assignments, and post-fit summaries."""

    pca_variance: pd.DataFrame
    pca_loadings: pd.DataFrame
    pca_reconstruction: pd.DataFrame
    kmeans_scores: pd.DataFrame
    dbscan_scores: pd.DataFrame
    training_assignments: pd.DataFrame
    kmeans_summary: pd.DataFrame
    dbscan_summary: pd.DataFrame


def analyze_round_one_profiles(dataset: pd.DataFrame) -> RoundOneProfilesResult:
    """Fit profiles on training golfers and audit the resulting structure.

    Parameters
    ----------
    dataset : pandas.DataFrame
        Round 1 rows with chronological partitions and profile features.
        The optional cut outcome is used only in the final training summaries.

    Returns
    -------
    RoundOneProfilesResult
        PCA variance and reconstruction evidence, clustering sensitivity,
        training assignments, and cluster-level audit summaries.
    """
    train = dataset.loc[dataset["partition"].eq("train")]
    validation = dataset.loc[dataset["partition"].eq("validation")]
    if train.empty or validation.empty:
        raise ValueError("Training and validation must each contain Round 1 golfers.")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[ROUND_ONE_PROFILE_COLUMNS])
    validation_scaled = scaler.transform(validation[ROUND_ONE_PROFILE_COLUMNS])
    pca = create_student_algorithm("principal_component_projector", n_components=2)
    train_scores = pca.fit_transform(train_scaled)
    validation_scores = pca.transform(validation_scaled)
    variance = pd.DataFrame(
        {
            "explained_variance": pca.explained_variance_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
        },
        index=COMPONENT_NAMES,
    )
    loadings = pd.DataFrame(
        pca.components_.T, index=ROUND_ONE_PROFILE_COLUMNS, columns=COMPONENT_NAMES
    )
    reconstruction = pd.DataFrame(
        {
            "golfers": [len(train), len(validation)],
            "rmse_scaled": [
                _reconstruction_rmse(train_scaled, pca.inverse_transform(train_scores)),
                _reconstruction_rmse(
                    validation_scaled, pca.inverse_transform(validation_scores)
                ),
            ],
        },
        index=["train", "validation"],
    )

    kmeans_models = {}
    kmeans_rows = []
    for clusters in KMEANS_CANDIDATES:
        model = create_student_algorithm(
            "lloyd_kmeans", n_clusters=clusters, random_state=SEED
        ).fit(train_scores)
        alternate = create_student_algorithm(
            "lloyd_kmeans", n_clusters=clusters, random_state=SEED + 1
        ).fit(train_scores)
        label_count = len(np.unique(model.labels_))
        silhouette = (
            silhouette_score(train_scores, model.labels_)
            if 1 < label_count < len(train_scores)
            else np.nan
        )
        kmeans_models[clusters] = model
        kmeans_rows.append(
            {
                "k": clusters,
                "inertia": model.inertia_,
                "silhouette": silhouette,
                "seed_agreement_ari": adjusted_rand_score(
                    model.labels_, alternate.labels_
                ),
            }
        )

    density_models = {
        radius: create_student_algorithm(
            "dbscan", eps=radius, min_samples=DBSCAN_MIN_SAMPLES
        ).fit(train_scores)
        for radius in DBSCAN_RADII
    }
    density = density_models[PROFILE_RADIUS]
    dbscan_rows = [
        {
            "eps": radius,
            "clusters": np.unique(model.labels_[model.labels_ >= 0]).size,
            "noise_fraction": np.mean(model.labels_ == -1),
            "core_golfers": len(model.core_sample_indices_),
            "agreement_with_reference_ari": adjusted_rand_score(
                density.labels_, model.labels_
            ),
        }
        for radius, model in density_models.items()
    ]
    kmeans = kmeans_models[PROFILE_CLUSTERS]
    assignments = pd.DataFrame(train_scores, index=train.index, columns=COMPONENT_NAMES)
    assignments = assignments.assign(kmeans=kmeans.labels_, dbscan=density.labels_)

    kmeans_summary = _cluster_summary(train, kmeans.labels_)
    validation_labels = kmeans.predict(validation_scores)
    validation_counts = pd.Series(validation_labels).value_counts()
    validation_counts = validation_counts.rename("validation_golfers")
    kmeans_summary = kmeans_summary.join(validation_counts, how="outer")
    for name in ("training_golfers", "validation_golfers"):
        kmeans_summary[name] = kmeans_summary[name].fillna(0).astype(int)
    return RoundOneProfilesResult(
        variance,
        loadings,
        reconstruction,
        pd.DataFrame.from_records(kmeans_rows).set_index("k"),
        pd.DataFrame.from_records(dbscan_rows).set_index("eps"),
        assignments,
        kmeans_summary,
        _cluster_summary(train, density.labels_),
    )


def _reconstruction_rmse(
    original: NDArray[np.float64], reconstructed: NDArray[np.float64]
) -> float:
    return float(np.sqrt(np.mean((original - reconstructed) ** 2)))


def _cluster_summary(train: pd.DataFrame, labels: NDArray[np.intp]) -> pd.DataFrame:
    groups = train.assign(cluster=labels).groupby("cluster")
    summary = groups[ROUND_ONE_PROFILE_COLUMNS].mean()
    summary.insert(0, "training_golfers", groups.size())
    if "made_cut" in train:
        summary["golfer_outcomes"] = groups["made_cut"].count()
        summary["make_cut_rate"] = groups["made_cut"].mean()
    return summary
