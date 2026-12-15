"""Build the PGA dataset and run the cut-prediction validation experiment."""

from argparse import ArgumentParser
from pathlib import Path

from dsm_project.data import build_pga_cut_dataset
from dsm_project.experiments.pga_cut import evaluate_cut_validation


def main() -> None:
    """Save the player-level table and validation evidence under data/local."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-neighbors", action="store_true", help="Compare the KNN candidates."
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "local"
    dataset = build_pga_cut_dataset(data, root / "configs" / "pga_events.csv")
    result = evaluate_cut_validation(dataset, compare_neighbors=args.compare_neighbors)

    dataset.to_csv(data / "pga_round1.csv", index=False)
    metrics_name = (
        "pga_knn_validation_metrics.csv"
        if args.compare_neighbors
        else "pga_cut_validation_metrics.csv"
    )
    result.metrics.to_csv(data / metrics_name, index=False)
    print(
        dataset.groupby("partition")["tournament_id"].agg(rows="size", events="nunique")
    )
    print(f"Training make-cut rate: {result.training_make_cut_rate:.3f}")
    print(result.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
