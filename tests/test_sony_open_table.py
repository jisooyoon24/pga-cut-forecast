"""verifies Sony Open table with synthetic scores."""

import runpy
from pathlib import Path

import pandas as pd

from dsm_project.data import build_round_one_table

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "sony_open"


def test_sony_open_table_builds_round_one_features_and_cut_labels() -> None:
    """checks the cut boundary, withdrawal, and feature availability."""
    script = runpy.run_path(str(ROOT / "scripts" / "build_sony_open_table.py"))
    build_sony_open_table = script["build_sony_open_table"]

    table = build_sony_open_table(FIXTURE).set_index("player_id").sort_index()

    assert table.index.tolist() == [101, 102, 103]
    assert set(table.columns) == {
        "tournament_id",
        "player_name",
        "round1_strokes",
        "round1_to_par",
        "birdies",
        "bogeys_or_worse",
        "made_cut",
    }
    #identical opening rounds -> identical features across all outcomes
    assert table["round1_strokes"].tolist() == [70, 70, 70]
    assert table["round1_to_par"].tolist() == [-2, -2, -2]
    assert table["birdies"].tolist() == [3, 3, 3]
    assert table["bogeys_or_worse"].tolist() == [1, 1, 1]

    # checks 137 and 138 cut boundary, and withdrawal outcome
    expected_labels = pd.Series(
        [1, 0, pd.NA],
        index=pd.Index([101, 102, 103], name="player_id"),
        name="made_cut",
        dtype="Int64",
    )
    pd.testing.assert_series_equal(table["made_cut"], expected_labels)


def test_round_one_table_uses_the_requested_event_and_cut(tmp_path: Path) -> None:
    """Check event filtering and the cut line with repeated golfer IDs."""
    other_event_id = 4321
    for kind in ("holes", "leaderboards"):
        sony = pd.read_csv(FIXTURE / f"{kind}_2025.csv")
        other_event = sony.assign(tournament_id=other_event_id)
        season_data = pd.concat([sony, other_event], ignore_index=True)
        season_data.to_csv(tmp_path / f"{kind}_2026.csv", index=False)

    table = build_round_one_table(
        tmp_path, event_id=other_event_id, cut_strokes=138, season=2026
    ).set_index("player_id")

    assert table["tournament_id"].tolist() == [other_event_id] * 3
    # The golfer at 138 missed the Sony cut and makes this event's cut.
    assert table.loc[101, "made_cut"] == 1
    assert table.loc[102, "made_cut"] == 1
    assert pd.isna(table.loc[103, "made_cut"])
