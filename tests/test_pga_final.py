"""Verify the partition boundary and fixed baseline calculations."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.data.pga_season import ROUND_TWO_TARGET
from dsm_project.experiments.pga_final import fit_final_forecasts, score_final_forecasts


@pytest.fixture
def development() -> pd.DataFrame:
    score = np.arange(1, 21)
    return pd.DataFrame(
        {
            "partition": ["train"] * 16 + ["validation"] * 4,
            "round1_to_par": score,
            "birdies": score % 3,
            "bogeys_or_worse": score % 4,
            "made_cut": [0] * 10 + [1] * 10,
            ROUND_TWO_TARGET: 2 * score - 7,
        }
    )


@pytest.fixture
def selection() -> dict:
    path = Path(__file__).parents[1] / "configs" / "pga_final_selection.toml"
    return tomllib.loads(path.read_text())


@pytest.fixture
def leaderboard() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "task": ["cut", "round_two"],
            "model": ["KNN Round 1 profile (k=15)", "Linear regression"],
        }
    )


def test_final_scores_use_development_baselines(development, selection, leaderboard):
    fitted = fit_final_forecasts(development, selection, leaderboard)
    assert fitted.make_cut_rate == 0.5
    assert fitted.round_two_median == 14
    test = development.iloc[[0, 1, -2, -1]].assign(
        partition="test", tournament_name=["First", "First", "Second", "Second"]
    )
    scores = score_final_forecasts(test, fitted)
    assert scores.groupby("event")["rows"].unique().map(list).to_dict() == {
        "First": [2],
        "Second": [2],
        "Combined": [4],
    }
    assert scores.loc[
        scores["model"].eq("Development make-cut rate"), "primary_score"
    ].tolist() == [0.25, 0.25, 0.25]
    assert scores.loc[
        scores["model"].eq("SVD linear regression"), "primary_score"
    ].tolist() == pytest.approx([0, 0, 0], abs=1e-12)


def test_final_fit_requires_the_validation_winners(development, selection, leaderboard):
    with pytest.raises(ValueError, match="differs from the validation winner"):
        wrong_winner = leaderboard.assign(model="Unexpected")
        fit_final_forecasts(development, selection, wrong_winner)


def test_final_scoring_requires_a_separate_partition(
    development, selection, leaderboard
):
    mixed = development.copy()
    mixed.loc[0, "partition"] = "test"
    with pytest.raises(ValueError, match="tournament partitions"):
        fit_final_forecasts(mixed, selection, leaderboard)
    fitted = fit_final_forecasts(development, selection, leaderboard)
    with pytest.raises(ValueError, match="tournament partitions"):
        score_final_forecasts(mixed, fitted)
