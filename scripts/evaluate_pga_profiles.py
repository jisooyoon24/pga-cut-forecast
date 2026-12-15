"""Run the opening-round profile study and save aggregate evidence."""

from pathlib import Path

from dsm_project.data import build_pga_cut_dataset
from dsm_project.experiments.pga_profiles import analyze_round_one_profiles


def main() -> None:
    """Write PCA and clustering evidence under the project's local data directory."""
    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "local"
    dataset = build_pga_cut_dataset(
        data, root / "configs" / "pga_events.csv", include_test=False
    )
    result = analyze_round_one_profiles(dataset)
    for name, report in (
        ("pca_variance", result.pca_variance),
        ("pca_reconstruction", result.pca_reconstruction),
        ("kmeans", result.kmeans_scores),
        ("dbscan", result.dbscan_scores),
    ):
        report.to_csv(data / f"pga_profile_{name}.csv")
        print(report.round(4).to_string())


if __name__ == "__main__":
    main()
