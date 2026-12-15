from pathlib import Path

import pandas as pd

EVENT_ID = 401703490
CUT_STROKES = 137  # Official 36-hole cut at the 2025 Sony Open.
HOLES_PER_ROUND = 18
JOIN_KEYS = ["tournament_id", "player_id"]


def build_sony_open_table(data_directory: Path) -> pd.DataFrame:
    """Build one row per golfer with Round 1 features and a cut label.

    Parameters
    ----------
    data_directory : Path
        Directory containing the 2025 hole scores and leaderboard exports.

    Returns
    -------
    pandas.DataFrame
        Round 1 features, golfer identifiers, and a nullable ``made_cut`` label.
        Golfers without a completed second round have a missing label.

    Raises
    ------
    ValueError
        If the event is missing, a Round 1 scorecard is incomplete, or source
        records cannot be joined one-to-one at the golfer level.
    """
    holes = pd.read_csv(
        data_directory / "holes_2025.csv",
        usecols=JOIN_KEYS + ["round", "hole", "par", "score"],
    )
    players = pd.read_csv(
        data_directory / "leaderboards_2025.csv",
        usecols=JOIN_KEYS + ["player_name"],
    )
    holes = holes.loc[holes["tournament_id"].eq(EVENT_ID) & holes["round"].isin([1, 2])]
    players = players.loc[players["tournament_id"].eq(EVENT_ID)]
    if holes.empty or players.empty:
        raise ValueError("The Sony Open must be present in both source files.")
    if holes[JOIN_KEYS].isna().any().any() or players[JOIN_KEYS].isna().any().any():
        raise ValueError("A Sony Open record is missing its golfer or tournament ID.")
    if holes.duplicated(JOIN_KEYS + ["round", "hole"]).any():
        raise ValueError("The Sony Open scorecards contain duplicate holes.")
    if not holes["hole"].between(1, HOLES_PER_ROUND).all():
        raise ValueError("The Sony Open scorecards contain invalid hole numbers.")

    # Turn Round 1 hole scores into model features.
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

    # Use Round 2 only to determine the cut outcome.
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
        total_strokes.le(CUT_STROKES).astype("Int64").where(total_strokes.notna())
    )
    return table.drop(columns=["holes_played", "_merge", "round2_strokes"])


def main() -> None:
    """Write the modeling table to the local data directory."""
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
