"""Verify field-relative targets and the Round 2 forecast boundary."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.data import build_pga_round_two_dataset
from dsm_project.data.pga_season import ROUND_TWO_TARGET
from dsm_project.experiments.pga_round_two import evaluate_round_two_validation

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "sony_open"


def test_round_two_target_centers_completed_scores_within_each_event(
    tmp_path: Path,
) -> None:
    holes = pd.read_csv(FIXTURE / "holes_2025.csv")
    players = pd.read_csv(FIXTURE / "leaderboards_2025.csv")
    later_holes = holes.assign(tournament_id=4321)
    later_holes.loc[later_holes["round"].eq(2), "score"] += 1
    pd.concat([holes, later_holes]).to_csv(tmp_path / "holes_2025.csv", index=False)
    pd.concat([players, players.assign(tournament_id=4321)]).to_csv(
        tmp_path / "leaderboards_2025.csv", index=False
    )
    manifest = tmp_path / "events.csv"
    manifest.write_text(
        "tournament_id,tournament_name,event_date,cut_strokes,expected_made_cut,partition\n"
        "401703490,Training,2025-01-09,137,1,train\n"
        "4321,Validation,2025-02-06,155,1,validation\n"
        "9,Reserved,2025-09-11,137,1,test\n",
        encoding="utf-8",
    )

    #absent test tournament must not be read during development
    result = build_pga_round_two_dataset(tmp_path, manifest)
    assert result["tournament_id"].unique().tolist() == [401703490, 4321]
    for tournament_id, expected_round_two in ((401703490, [67, 68]), (4321, [85, 86])):
        event = result.loc[result["tournament_id"].eq(tournament_id)]
        event = event.set_index("player_id").sort_index()
        np.testing.assert_allclose(
            event["round2_strokes"], [*expected_round_two, np.nan]
        )
        np.testing.assert_allclose(event[ROUND_TWO_TARGET], [-0.5, 0.5, np.nan])


def test_round_two_experiment_fits_only_using_available_training_information() -> None:
    dataset = pd.DataFrame(
        {
            "tournament_id": [1, 1, 1, 1, 2, 2, 2, 3],
            "player_id": [1, 2, 3, 4, 1, 2, 3, 1],
            "partition": ["train"] * 4 + ["validation"] * 3 + ["test"],
            "round1_to_par": [-2, -1, 1, 2, -1, 1, 0, 2],
            "round2_strokes": [68, 69, 71, 72, 69, 71, np.nan, 73],
            ROUND_TWO_TARGET: [-2, -1, 1, 2, -1, 1, np.nan, 3],
        }
    )
    initial = evaluate_round_two_validation(dataset)
    dataset["round2_strokes"] = -1000.0
    dataset.loc[dataset["partition"].eq("test"), ROUND_TWO_TARGET] = 100.0
    rerun = evaluate_round_two_validation(dataset)

    assert initial.train_rows == 4
    assert initial.training_median == 0.0
    assert initial.predictions["player_id"].tolist() == [1, 2]
    mae = initial.metrics.set_index("model")["mae_strokes"]
    assert mae["Training median"] == 1
    assert mae["Linear regression"] == pytest.approx(0.0, abs=1e-6)
    pd.testing.assert_frame_equal(rerun.predictions, initial.predictions)
    pd.testing.assert_frame_equal(rerun.metrics, initial.metrics)
