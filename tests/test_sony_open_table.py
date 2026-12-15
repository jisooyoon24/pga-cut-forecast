"""Verify the Sony Open table with hand-calculated synthetic scores."""

import runpy
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "sony_open"


def test_sony_open_table_builds_round_one_features_and_cut_labels() -> None:
    """Check the cut boundary, withdrawal, and feature availability."""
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
    # Identical opening rounds produce identical features across all outcomes.
    assert table["round1_strokes"].tolist() == [70, 70, 70]
    assert table["round1_to_par"].tolist() == [-2, -2, -2]
    assert table["birdies"].tolist() == [3, 3, 3]
    assert table["bogeys_or_worse"].tolist() == [1, 1, 1]

    # Scores of 137 and 138 straddle the cut. An incomplete round has no label.
    expected_labels = pd.Series(
        [1, 0, pd.NA],
        index=pd.Index([101, 102, 103], name="player_id"),
        name="made_cut",
        dtype="Int64",
    )
    pd.testing.assert_series_equal(table["made_cut"], expected_labels)
