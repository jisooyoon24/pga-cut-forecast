"""Assemble whole tournaments into chronological partitions."""

from pathlib import Path

import pandas as pd

from dsm_project.data.round_one import build_round_one_table

PARTITIONS = ("train", "validation", "test")
EVENT_COLUMNS = [
    "tournament_id",
    "tournament_name",
    "event_date",
    "cut_strokes",
    "expected_made_cut",
    "partition",
]


def build_pga_cut_dataset(data_directory: Path, events_path: Path) -> pd.DataFrame:
    """Build the configured Round 1 dataset and verify each official cut count.

    Parameters:
    data_directory : Path
    - Directory containing the season scorecard and leaderboard exports.
    events_path : Path
    - CSV of tournament IDs, dates, official cut lines, and split assignments.

    Returns:
    pandas.DataFrame
    - One row per golfer per tournament, with its date and split assignment.

    Raises:
    ValueError
    - If event IDs repeat, partitions overlap in time, or the cut counts 
    disagree with the event manifest.
    """
    events = pd.read_csv(events_path, usecols=EVENT_COLUMNS)
    if events.isna().any().any() or events["tournament_id"].duplicated().any():
        raise ValueError("Each tournament needs one complete event record.")
    events["event_date"] = pd.to_datetime(events["event_date"], format="%Y-%m-%d")
    if set(events["partition"]) != set(PARTITIONS):
        raise ValueError("The manifest must define train, validation, and test events.")
    dates = events.groupby("partition")["event_date"].agg(["min", "max"])
    dates = dates.reindex(PARTITIONS)
    if (dates["max"].to_numpy()[:-1] >= dates["min"].to_numpy()[1:]).any():
        raise ValueError("Train, validation, and test events must be chronological.")

    tables = []
    for event in events.sort_values("event_date").itertuples(index=False):
        table = build_round_one_table(
            data_directory,
            event_id=event.tournament_id,
            cut_strokes=event.cut_strokes,
            season=event.event_date.year,
        )
        if table["made_cut"].sum() != event.expected_made_cut:
            raise ValueError(
                f"Cut count disagrees with the manifest for {event.tournament_name}."
            )
        tables.append(
            table.assign(
                tournament_name=event.tournament_name,
                event_date=event.event_date,
                partition=event.partition,
            )
        )
    return pd.concat(tables, ignore_index=True)
