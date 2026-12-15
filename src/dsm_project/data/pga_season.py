"""Assemble whole tournaments into chronological partitions."""

from pathlib import Path

import pandas as pd

from dsm_project.data.round_one import build_round_one_table

PARTITIONS = ("train", "validation", "test")
ROUND_TWO_TARGET = "round2_vs_field"
EVENT_COLUMNS = [
    "tournament_id",
    "tournament_name",
    "event_date",
    "cut_strokes",
    "expected_made_cut",
    "partition",
]


def build_pga_cut_dataset(
    data_directory: Path, events_path: Path, *, include_test: bool = True
) -> pd.DataFrame:
    """Build the configured Round 1 dataset and verify each official cut count.

    Parameters
    ----------
    data_directory : Path
        Directory containing the season scorecard and leaderboard exports.
    events_path : Path
        CSV of tournament IDs, dates, official cut lines, and split assignments.
    include_test : bool, default=True
        Build final-test event rows as well as the training and validation rows.

    Returns
    -------
    pandas.DataFrame
        One row per golfer per tournament, with its date and split assignment.

    Raises
    ------
    ValueError
        If event IDs repeat, partitions overlap in time, or the cut counts
        disagree with the event manifest.
    """
    events = _load_ordered_events(events_path)
    if not include_test:
        events = events.loc[events["partition"].ne("test")]
    return _build_event_tables(data_directory, events)


def build_pga_round_two_dataset(
    data_directory: Path,
    events_path: Path,
    *,
    partitions: tuple[str, ...] = ("train", "validation"),
) -> pd.DataFrame:
    """Build the Round 2 regression table for the requested event partitions.

    Parameters
    ----------
    data_directory : Path
        Directory with the season scorecard and leaderboard exports.
    events_path : Path
        Manifest that defines whole-tournament chronological partitions.
    partitions : tuple of str, default=("train", "validation")
        Event partitions to build. Select only ``("test",)`` for final scoring.

    Returns
    -------
    pandas.DataFrame
        One row per Round 1 golfer. The regression target is the golfer's
        Round 2 strokes minus the same tournament's mean for completed Round
        2 scorecards. Incomplete rounds have a missing target.
    """
    if not partitions or not set(partitions).issubset(PARTITIONS):
        raise ValueError("Select at least one named tournament partition.")
    events = _load_ordered_events(events_path)
    selected = events.loc[events["partition"].isin(partitions)]
    table = _build_event_tables(data_directory, selected, include_round2_strokes=True)
    field_mean = table.groupby("tournament_id")["round2_strokes"].transform("mean")
    return table.assign(**{ROUND_TWO_TARGET: table["round2_strokes"] - field_mean})


def _load_ordered_events(events_path: Path) -> pd.DataFrame:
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
    return events.sort_values("event_date")


def _build_event_tables(
    data_directory: Path, events: pd.DataFrame, *, include_round2_strokes: bool = False
) -> pd.DataFrame:
    tables = []
    for event in events.itertuples(index=False):
        table = build_round_one_table(
            data_directory,
            event_id=event.tournament_id,
            cut_strokes=event.cut_strokes,
            season=event.event_date.year,
            include_round2_strokes=include_round2_strokes,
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
