"""Verify the private PGA artifact and the recorded evaluation boundary."""

import hashlib
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dsm_project.artifacts import load_bundle
from dsm_project.artifacts import pga_cut as packaging
from dsm_project.data.round_one import ROUND_ONE_PROFILE_COLUMNS
from dsm_project.experiments.pga_final import fit_final_cut
from dsm_project.service import create_app

REPO = Path(__file__).parents[1]
FEATURES = ROUND_ONE_PROFILE_COLUMNS


@pytest.fixture
def packaging_inputs(tmp_path, monkeypatch):
    for name in (
        "configs/pga_final_selection.toml",
        "configs/pga_events.csv",
        "docs/results/pga_validation_selection.json",
        "docs/results/pga_final_test_metrics.csv",
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(REPO / name, target)
    data = tmp_path / "data" / "local"
    data.mkdir(parents=True)
    source = data / "scorecards.csv"
    raw = b"synthetic test boundary\n"
    source.write_bytes(raw)
    monkeypatch.setattr(
        packaging, "SOURCE_CHECKSUMS", {source.name: hashlib.sha256(raw).hexdigest()}
    )
    scores = np.arange(20) - 10
    development = pd.DataFrame(
        {
            "partition": ["train"] * 16 + ["validation"] * 4,
            "tournament_name": ["Training event"] * 16 + ["Validation event"] * 4,
            "round1_to_par": scores,
            "birdies": scores % 3,
            "bogeys_or_worse": scores % 4,
            "made_cut": [1] * 12 + [0] * 8,
        }
    )

    def build_development(data_directory, events_path, *, include_test):
        assert data_directory == data
        assert events_path == tmp_path / "configs" / "pga_events.csv"
        assert include_test is False
        return development

    monkeypatch.setattr(packaging, "build_pga_cut_dataset", build_development)
    return tmp_path, development


def test_pga_bundle_preserves_probabilities_and_metadata(packaging_inputs):
    root, development = packaging_inputs
    path = packaging.package_pga_cut(
        root, source_revision="test-revision", source_tree_modified=False
    )
    restored = load_bundle(path)
    metadata = restored.metadata
    assert path == root / "artifacts" / "pga-cut-v1"
    assert metadata["feature_names"] == FEATURES
    assert metadata["source_revision"] == "test-revision"
    assert metadata["train_rows"] == 20
    assert metadata["test_rows"] == 293
    assert metadata["positive_label"] == 1
    assert metadata["metric_value"] == pytest.approx(0.1828501)

    choice = metadata["cut_configuration"]
    winner = pd.DataFrame([{"task": "cut", "model": choice["validation_model"]}])
    fitted = fit_final_cut(development, choice, winner)
    scorecards = pd.DataFrame([[-4, 5, 1], [4, 1, 6]], columns=FEATURES)
    np.testing.assert_array_equal(
        fitted.model.predict_proba(scorecards),
        restored.estimator.predict_proba(scorecards),
    )
    with pytest.raises(FileExistsError):
        packaging.package_pga_cut(
            root, source_revision="test-revision", source_tree_modified=False
        )


@pytest.mark.parametrize(
    "changed", ["configs/pga_events.csv", "data/local/scorecards.csv"]
)
def test_pga_bundle_rejects_changes_to_frozen_inputs(packaging_inputs, changed):
    root, _ = packaging_inputs
    path = root / changed
    path.write_bytes(path.read_bytes() + b"changed\n")
    with pytest.raises(ValueError, match="saved validation|dataset card"):
        packaging.package_pga_cut(
            root, source_revision="test-revision", source_tree_modified=False
        )
    assert not (root / "artifacts" / "pga-cut-v1").exists()


def test_pga_service_uses_the_bundle_positive_class(packaging_inputs):
    root, _ = packaging_inputs
    path = packaging.package_pga_cut(
        root, source_revision="test-revision", source_tree_modified=False
    )
    bundle = load_bundle(path)
    scorecard = {"birdies": 4, "bogeys_or_worse": 1, "round1_to_par": -3}
    frame = pd.DataFrame([scorecard], columns=bundle.metadata["feature_names"])
    positive_index = bundle.estimator.classes_.tolist().index(1)
    expected = bundle.estimator.predict_proba(frame)[0, positive_index]

    with TestClient(create_app(path)) as client:
        assert client.get("/health").json()["model_version"] == "pga-cut-v1"
        assert client.get("/model").json()["feature_names"] == FEATURES
        assert 'id="scorecard"' in client.get("/").text
        response = client.post("/predict", json=scorecard)
        assert response.status_code == 200
        prediction = response.json()
        assert prediction["request_id"]
        assert response.headers["X-Request-ID"] == prediction["request_id"]
        assert prediction["model_version"] == "pga-cut-v1"
        assert prediction["make_cut_probability"] == pytest.approx(expected)

        invalid_scorecards = (
            {**scorecard, "birdies": 18},
            {**scorecard, "bogeys_or_worse": -1},
            {**scorecard, "round1_to_par": -3.5},
            {**scorecard, "birdies": "4"},
            {**scorecard, "player_name": "Example"},
            {"round1_to_par": -3, "birdies": 4},
        )
        for invalid in invalid_scorecards:
            rejected = client.post("/predict", json=invalid)
            assert rejected.status_code == 422
            assert rejected.headers["X-Request-ID"]
        metrics = client.get("/metrics").json()
        assert metrics["artifact_version"] == "pga-cut-v1"
        assert metrics["prediction_requests"] == 7
        assert metrics["successful_predictions"] == 1
        assert metrics["validation_errors"] == 6
        assert metrics["server_errors"] == 0
        assert metrics["mean_latency_ms"] >= 0
