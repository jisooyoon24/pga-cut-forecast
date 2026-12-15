"""Build and evaluate the PGA Round 2 regression dataset."""

from pathlib import Path

from dsm_project.data import build_pga_round_two_dataset
from dsm_project.experiments.pga_round_two import evaluate_round_two_validation


def main() -> None:
    """Write the development table and validation metrics under data/local."""
    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "local"
    dataset = build_pga_round_two_dataset(data, root / "configs" / "pga_events.csv")
    result = evaluate_round_two_validation(dataset)
    dataset.to_csv(data / "pga_round2.csv", index=False)
    result.metrics.to_csv(data / "pga_round2_validation_metrics.csv", index=False)
    print(f"Training golfers with Round 2 outcomes: {result.train_rows}")
    print(f"Training median vs. field: {result.training_median:.3f} strokes")
    print(result.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
