"""exports the 2025 Sony Open Round 1 modeling table."""

from pathlib import Path

import pandas as pd

from dsm_project.data import build_round_one_table

EVENT_ID = 401703490
CUT_STROKES = 137


def build_sony_open_table(data_directory: Path) -> pd.DataFrame:
    """Builds the Round 1 table using the Sony Open's official cut."""
    return build_round_one_table(
        data_directory, event_id=EVENT_ID, cut_strokes=CUT_STROKES
    )


def main() -> None:
    """writes the modeling table to the local data directory."""
    data_directory = Path(__file__).resolve().parents[1] / "data" / "local"
    table = build_sony_open_table(data_directory)
    output_path = data_directory / "sony_open_round1.csv"
    table.to_csv(output_path, index=False)
    print(f"Saved {len(table)} golfers to {output_path}")
    print(
        table["made_cut"]
        .value_counts(dropna=False)
        .rename(
            index={
                1: "Made the cut",
                0: "Missed the cut",
                pd.NA: "Incomplete Round 2",
            }
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
