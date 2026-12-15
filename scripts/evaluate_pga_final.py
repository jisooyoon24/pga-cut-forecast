"""Record the John Deere leaderboard or evaluate fixed choices on the holdout."""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import pandas as pd

from dsm_project.data.pga_season import build_pga_round_two_dataset
from dsm_project.experiments.pga_final import (
    fit_final_forecasts,
    score_final_forecasts,
    validation_leaderboard,
)


def main() -> None:
    """Write aggregate evidence from the requested evaluation phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Use the saved choices to score the two reserved events.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "local"
    manifest = root / "configs" / "pga_events.csv"
    plan = root / "configs" / "pga_final_selection.toml"
    results = root / "docs" / "results"
    validation_path = results / "pga_validation_selection.json"
    final_path = results / "pga_final_test_metrics.csv"

    if args.final_test:
        if final_path.exists():
            parser.error(f"Final metrics already exist at {final_path}.")
        if not validation_path.exists():
            parser.error("Save the validation leaderboard before opening the holdout.")

    plan_bytes = plan.read_bytes()
    selection = tomllib.loads(plan_bytes.decode())
    identity = {
        "selection_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    development = build_pga_round_two_dataset(data, manifest)
    leaderboard = validation_leaderboard(development)
    if validation_path.exists():
        recorded = json.loads(validation_path.read_text(encoding="utf-8"))
        if recorded["identity"] != identity:
            parser.error(
                "The selection or manifest changed since validation was saved."
            )
        pd.testing.assert_frame_equal(
            leaderboard.reset_index(drop=True),
            pd.DataFrame.from_records(recorded["leaderboard"]),
            check_exact=False,
        )
    fitted = fit_final_forecasts(development, selection, leaderboard)
    if not args.final_test:
        if not validation_path.exists():
            results.mkdir(parents=True, exist_ok=True)
            with validation_path.open("x", encoding="utf-8") as output:
                json.dump(
                    {
                        "identity": identity,
                        "selection": selection,
                        "leaderboard": leaderboard.to_dict(orient="records"),
                    },
                    output,
                    indent=2,
                    allow_nan=False,
                )
                output.write("\n")
        print(leaderboard.to_string(index=False))
        return

    test = build_pga_round_two_dataset(data, manifest, partitions=("test",))
    metrics = score_final_forecasts(test, fitted)
    with final_path.open("x", encoding="utf-8") as output:
        metrics.to_csv(output, index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
