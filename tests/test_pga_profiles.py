"""Check fitting boundaries for the PGA profile study."""

from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.data import build_pga_cut_dataset
from dsm_project.experiments.pga_profiles import analyze_round_one_profiles

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "sony_open"


def test_profiles_keep_labels_for_audit_and_fit_only_on_training_features() -> None:
    data = pd.DataFrame(
        {
            "partition": ["train"] * 12 + ["validation"] * 2 + ["test"],
            "round1_to_par": [-6, -5, -7, -4, 0, -1, 1, 2, 5, 6, 7, 8, -5, 7, 10],
            "birdies": [7, 6, 7, 5, 2, 4, 3, 5, 1, 3, 2, 1, 7, 3, 0],
            "bogeys_or_worse": [1, 1, 0, 1, 2, 3, 4, 7, 6, 9, 9, 9, 2, 10, 10],
            "made_cut": [1.0] * 4 + [0.0] * 10 + [np.nan],
        }
    )
    initial = analyze_round_one_profiles(data)
    changed = data.copy()
    changed["made_cut"] = 1.0 - data["made_cut"]
    changed.loc[changed["partition"].ne("train"), "round1_to_par"] = 100.0
    rerun = analyze_round_one_profiles(changed)

    pd.testing.assert_frame_equal(
        initial.training_assignments, rerun.training_assignments
    )
    pd.testing.assert_frame_equal(initial.pca_loadings, rerun.pca_loadings)
    pd.testing.assert_frame_equal(initial.kmeans_scores, rerun.kmeans_scores)
    pd.testing.assert_frame_equal(initial.dbscan_scores, rerun.dbscan_scores)
    np.testing.assert_allclose(
        initial.kmeans_summary["make_cut_rate"] + rerun.kmeans_summary["make_cut_rate"],
        1.0,
    )
    golfers = initial.pca_reconstruction["golfers"].to_dict()
    assert golfers == {"train": 12, "validation": 2}
    assert initial.kmeans_summary["validation_golfers"].sum() == 2


def test_development_dataset_does_not_build_missing_final_test_scorecards(
    tmp_path: Path,
) -> None:
    for name in ("holes_2025.csv", "leaderboards_2025.csv"):
        sony = pd.read_csv(FIXTURE / name)
        pd.concat([sony, sony.assign(tournament_id=4321)]).to_csv(
            tmp_path / name, index=False
        )
    manifest = tmp_path / "events.csv"
    manifest.write_text(
        "tournament_id,tournament_name,event_date,cut_strokes,expected_made_cut,partition\n"
        "401703490,Training,2025-01-09,137,1,train\n"
        "4321,Validation,2025-02-06,137,1,validation\n"
        "9,Reserved,2025-09-11,137,1,test\n",
        encoding="utf-8",
    )

    result = build_pga_cut_dataset(tmp_path, manifest, include_test=False)
    assert result["tournament_id"].unique().tolist() == [401703490, 4321]
    assert len(result) == 6
    assert result["made_cut"].isna().sum() == 2
