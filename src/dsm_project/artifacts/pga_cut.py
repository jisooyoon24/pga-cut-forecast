"""Package the evaluated PGA cut forecast for local use."""

import hashlib
import json
import tomllib
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from dsm_project.artifacts.bundle import load_bundle, save_fitted_bundle
from dsm_project.data.pga_season import build_pga_cut_dataset
from dsm_project.experiments.pga_final import fit_final_cut

SOURCE_CHECKSUMS = {
    "holes_2025.csv": (
        "ee5260eaf5ddb8a40513f0e5def64776324748691fbd0ce8fb22d8b14fb8bf13"
    ),
    "leaderboards_2025.csv": (
        "23aff7773156cf90cf971d9cfe70216add0750528ec2cf81605889858c7839d0"
    ),
}


def package_pga_cut(
    root: Path, *, source_revision: str, source_tree_modified: bool
) -> Path:
    """Fit and verify the v1 local bundle from the frozen PGA evaluation.

    Parameters
    ----------
    root : Path
        Project root containing the sources, saved evaluation, and artifacts folder.
    source_revision : str
        Revision checked out when building the bundle.
    source_tree_modified : bool
        Whether relevant source or configuration differs from that revision.

    Returns
    -------
    Path
        Path to the verified private model bundle.

    Raises
    ------
    FileExistsError
        If the versioned bundle already exists.
    ValueError
        If data checksums or the frozen selection record disagree with the inputs.
    """
    output = root / "artifacts" / "pga-cut-v1"
    if output.exists():
        raise FileExistsError(f"Bundle already exists: {output}")

    plan_path = root / "configs" / "pga_final_selection.toml"
    manifest = root / "configs" / "pga_events.csv"
    validation_path = root / "docs" / "results" / "pga_validation_selection.json"
    metrics_path = root / "docs" / "results" / "pga_final_test_metrics.csv"
    plan = plan_path.read_bytes()
    selection = tomllib.loads(plan.decode("utf-8"))
    validation = json.loads(validation_path.read_bytes())
    identity = {
        "selection_sha256": hashlib.sha256(plan).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    if validation["identity"] != identity or validation["selection"] != selection:
        raise ValueError("The config and manifest must match the saved validation.")

    data = root / "data" / "local"
    for filename, expected in SOURCE_CHECKSUMS.items():
        with (data / filename).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"Checksum disagrees with the dataset card: {filename}"
                )

    # Use the same cut refit as final evaluation. Read only aggregate test evidence.
    development = build_pga_cut_dataset(data, manifest, include_test=False)
    leaderboard = pd.DataFrame(validation["leaderboard"])
    choice = selection["cut"]
    fitted = fit_final_cut(development, choice, leaderboard)
    metrics_bytes = metrics_path.read_bytes()
    metrics = pd.read_csv(BytesIO(metrics_bytes))
    cut_metrics = metrics.loc[metrics["task"].eq("cut")]
    combined = cut_metrics.loc[
        cut_metrics["event"].eq("Combined") & cut_metrics["model"].eq("Profile KNN")
    ]
    if len(combined) != 1 or combined.iloc[0]["primary_metric"] != "brier_score":
        raise ValueError("Expected one combined Profile KNN Brier score.")
    final = combined.iloc[0]
    metadata = {
        "model_name": choice["algorithm"],
        "model_version": "pga-cut-v1",
        "task_name": "pga_cut_probability",
        "positive_label": 1,
        "decision_threshold": fitted.threshold,
        "feature_names": list(fitted.features),
        "configuration": str(plan_path.relative_to(root)),
        "cut_configuration": choice,
        "source_revision": source_revision,
        "source_tree_modified": source_tree_modified,
        "train_rows": fitted.train_rows,
        "test_rows": int(final["rows"]),
        "metric_name": "brier_score",
        "metric_value": float(final["primary_score"]),
        "dataset": {
            "name": "PGA Tour 2025 Round 1 forecast dataset",
            "source": "ESPN-derived scorecards and leaderboards via golfastr",
            "license": "Public download, redistribution permission unverified",
            "observation_unit": "One golfer in one tournament",
            "sha256": SOURCE_CHECKSUMS,
            "development_events": development["tournament_name"].unique().tolist(),
        },
        "evaluation": {
            **identity,
            "final_metrics_sha256": hashlib.sha256(metrics_bytes).hexdigest(),
            "validation": leaderboard.loc[leaderboard["task"].eq("cut")]
            .iloc[0]
            .to_dict(),
            "final": cut_metrics.to_dict(orient="records"),
            "development_make_cut_rate": fitted.make_cut_rate,
        },
        "package_versions": {
            name: version(name)
            for name in (
                "dsm-final-project",
                "joblib",
                "numpy",
                "pandas",
                "scikit-learn",
            )
        },
    }

    # Publish the versioned directory only after a synthetic scorecard round trip.
    example = pd.DataFrame(
        [{"round1_to_par": 0, "birdies": 3, "bogeys_or_worse": 2}],
        columns=list(fitted.features),
    )
    expected = fitted.model.predict_proba(example)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        pending = save_fitted_bundle(fitted.model, metadata, Path(temporary) / "bundle")
        restored = load_bundle(pending)
        np.testing.assert_array_equal(
            restored.estimator.predict_proba(example), expected
        )
        pending.rename(output)
    return output
