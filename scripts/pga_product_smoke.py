"""Exercise the PGA HTTP contract using a local or synthetic model bundle."""

import argparse
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SMOKE_VERSION = "pga-cut-smoke"
SCORECARD = {"round1_to_par": -3, "birdies": 4, "bogeys_or_worse": 1}


def build_smoke_bundle(output: Path) -> None:
    """Write a synthetic PGA bundle with a known 2/3 cut probability."""
    import pandas as pd
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from dsm_project.algorithms.student.neighbors import UniformKNNClassifier
    from dsm_project.artifacts.bundle import save_fitted_bundle
    from dsm_project.data.round_one import ROUND_ONE_PROFILE_COLUMNS
    from dsm_project.service.pga_cut import PGA_CUT_TASK

    features = ROUND_ONE_PROFILE_COLUMNS
    rows = pd.DataFrame([[-4, 5, 1], [-2, 4, 2], [2, 1, 3]], columns=features)
    model = make_pipeline(StandardScaler(), UniformKNNClassifier(n_neighbors=3))
    model.fit(rows, [1, 1, 0])
    save_fitted_bundle(
        model,
        {
            "model_name": "uniform_knn_classifier",
            "model_version": SMOKE_VERSION,
            "task_name": PGA_CUT_TASK,
            "feature_names": features,
            "positive_label": 1,
        },
        output,
    )


def check_service(base_url: str, model_version: str, expected: float | None) -> None:
    """Check the rendered page, health, and success and error API responses."""
    url = base_url.rstrip("/")
    with urlopen(url, timeout=5) as response:
        page = response.read().decode("utf-8")
    assert "PGA Cut Forecast" in page and 'id="scorecard"' in page

    with urlopen(f"{url}/health", timeout=5) as response:
        health = json.load(response)
    assert health["status"] == "ok" and health["model_version"] == model_version

    with urlopen(_prediction(url, SCORECARD), timeout=5) as response:
        prediction = json.load(response)
    probability = prediction["make_cut_probability"]
    assert prediction["model_version"] == model_version and prediction["request_id"]
    assert 0 <= probability <= 1
    if expected is not None:
        assert math.isclose(probability, expected, rel_tol=1e-8)

    try:
        with urlopen(_prediction(url, {**SCORECARD, "birdies": 18}), timeout=5):
            raise AssertionError("Expected the API to reject impossible hole counts.")
    except HTTPError as error:
        with error:
            assert error.code == 422
            assert "18 or fewer" in json.load(error)["detail"][0]["msg"]
    print(f"PGA HTTP smoke test passed. Sample cut probability: {probability:.2%}")


def _prediction(url: str, scorecard: dict[str, int]) -> Request:
    return Request(
        f"{url}/predict",
        data=json.dumps(scorecard).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )


def main() -> None:
    """Build the CI fixture or check an already running server."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write a synthetic PGA fixture")
    build.add_argument("output", type=Path)
    check = commands.add_parser("check", help="check a running PGA server")
    check.add_argument("url")
    check.add_argument("--model-version", default="pga-cut-v1")
    check.add_argument("--expected", type=float)
    args = parser.parse_args()
    if args.command == "build":
        build_smoke_bundle(args.output)
    else:
        check_service(args.url, args.model_version, args.expected)


if __name__ == "__main__":
    main()
