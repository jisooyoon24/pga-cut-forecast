"""builds tournament-level modeling tables from PGA Tour scorecards."""

from pathlib import Path

import pandas as pd

HOLES_PER_ROUND = 18
JOIN_KEYS = ["tournament_id", "player_id"]
ROUND_ONE_PROFILE_COLUMNS = ["round1_to_par", "birdies", "bogeys_or_worse"]


def build_round_one_table(
    data_directory: Path,
    event_id: int,
    cut_strokes: int,
    *,
    season: int = 2025,
    include_round2_strokes: bool = False,
) -> pd.DataFrame:
    """Build one row per golfer with Round 1 features and a 36-hole cut label.

    Parameters:
    data_directory : Path
    - Directory containing the season's hole scores and leaderboard exports.
    event_id : int
    - ESPN tournament identifier shared by the two exports.
    cut_strokes : int
    - Official maximum total strokes to make the cut after two rounds.
    season : int, default=2025
    - Year in the names of the two source files.
    include_round2_strokes : bool, default=False
    - Keep the completed Round 2 stroke totals for constructing outcomes.

    Returns:
    pandas.DataFrame
    - Golfer identifiers, Round 1 features, and a nullable ``made_cut`` label.
    - Golfers who did not complete Round 2 have a missing label.

    Raises:
    ValueError
    - If the event is missing, the scorecards are invalid, or the Round 1
        scorecards and leaderboard cannot be matched one-to-one.
    """
    holes = pd.read_csv(
        data_directory / f"holes_{season}.csv",
        usecols=JOIN_KEYS + ["round", "hole", "par", "score"],
    )
    players = pd.read_csv(
        data_directory / f"leaderboards_{season}.csv",
        usecols=JOIN_KEYS + ["player_name"],
    )
    holes = holes.loc[holes["tournament_id"].eq(event_id) & holes["round"].isin([1, 2])]
    players = players.loc[players["tournament_id"].eq(event_id)]
    if holes.empty or players.empty:
        raise ValueError(f"Tournament {event_id} must be present in both source files.")
    if holes[JOIN_KEYS].isna().any().any() or players[JOIN_KEYS].isna().any().any():
        raise ValueError("A record is missing its golfer or tournament ID.")
    if holes.duplicated(JOIN_KEYS + ["round", "hole"]).any():
        raise ValueError("The scorecards contain duplicate holes.")
    if not holes["hole"].between(1, HOLES_PER_ROUND).all():
        raise ValueError("The scorecards contain invalid hole numbers.")

    #turn round 1 hole scores into features available at prediction time.
    round1 = holes.loc[holes["round"].eq(1)].copy()
    if round1[["score", "par"]].isna().any().any():
        raise ValueError("A Round 1 hole is missing its score or par.")
    round1["to_par"] = round1["score"] - round1["par"]
    round1["birdie"] = round1["to_par"].eq(-1)
    round1["bogey_or_worse"] = round1["to_par"].ge(1)

    features = round1.groupby(JOIN_KEYS, as_index=False).agg(
        holes_played=("hole", "size"),
        round1_strokes=("score", "sum"),
        round1_to_par=("to_par", "sum"),
        birdies=("birdie", "sum"),
        bogeys_or_worse=("bogey_or_worse", "sum"),
    )
    if not features["holes_played"].eq(HOLES_PER_ROUND).all():
        raise ValueError("Each golfer must have a complete Round 1 scorecard.")

    table = features.merge(
        players, on=JOIN_KEYS, how="outer", validate="one_to_one", indicator=True
    )
    if not table["_merge"].eq("both").all():
        raise ValueError("Round 1 scorecards and leaderboard golfers do not match.")

    #use only completed round 2 scorecards to determine the cut outcome
    round2 = (
        holes.loc[holes["round"].eq(2)]
        .groupby(JOIN_KEYS, as_index=False)
        .agg(
            holes_scored=("score", "count"),
            round2_strokes=("score", "sum"),
        )
    )
    completed_round2 = round2.loc[
        round2["holes_scored"].eq(HOLES_PER_ROUND), JOIN_KEYS + ["round2_strokes"]
    ]
    table = table.merge(
        completed_round2, on=JOIN_KEYS, how="left", validate="one_to_one"
    )
    total_strokes = table["round1_strokes"] + table["round2_strokes"]
    table["made_cut"] = (
        total_strokes.le(cut_strokes).astype("Int64").where(total_strokes.notna())
    )
    table = table.drop(columns=["holes_played", "_merge"])
    if include_round2_strokes:
        return table
    return table.drop(columns="round2_strokes")
