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
    parser.add_argument(
        "--compare-forest", action="store_true", help="Compare profile tree models."
    )
    parser.add_argument(
        "--compare-boosting", action="store_true", help="Compare both ensembles."
    )
    parser.add_argument(
        "--compare-neural-network",
        action="store_true",
        help="Compare the neural network with profile logistic regression.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "local"
    dataset = build_pga_cut_dataset(data, root / "configs" / "pga_events.csv")
    result = evaluate_cut_validation(
        dataset,
        compare_neighbors=args.compare_neighbors,
        compare_forest=args.compare_forest,
        compare_boosting=args.compare_boosting,
        compare_neural_network=args.compare_neural_network,
    )

    dataset.to_csv(data / "pga_round1.csv", index=False)
    if args.compare_neural_network:
        metrics_name = "pga_neural_network_validation_metrics.csv"
    elif args.compare_boosting:
        metrics_name = "pga_boosting_validation_metrics.csv"
    elif args.compare_forest:
        metrics_name = "pga_forest_validation_metrics.csv"
    elif args.compare_neighbors:
        metrics_name = "pga_knn_validation_metrics.csv"
    else:
        metrics_name = "pga_cut_validation_metrics.csv"
    result.metrics.to_csv(data / metrics_name, index=False)
    print(
        dataset.groupby("partition")["tournament_id"].agg(rows="size", events="nunique")
    )
    print(f"Training make-cut rate: {result.training_make_cut_rate:.3f}")
    print(result.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
