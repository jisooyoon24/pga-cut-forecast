# PGA Cut Forecast

A tournament analyst can use this project to estimate which golfers will make
the 36-hole cut after Round 1. The browser app turns an opening-round scorecard
into a probability. Companion notebooks ask what the opening round can tell us
about Round 2 scoring and whether golfers form stable scoring-profile groups.

## Results

I trained on four 2025 events, selected models at the John Deere Classic, and
held out Wyndham and Procore for the final evaluation. Both held-out events
contributed to the pooled comparison of 293 eligible golfers.

| Task | Selected model | Held-out score | Simple baseline |
| --- | --- | ---: | ---: |
| Make the cut | KNN, 15 neighbors and three Round 1 features | 0.1829 Brier | 0.2500 Brier |
| Round 2 strokes relative to the field | SVD linear regression | 2.4607 strokes MAE | 2.4694 strokes MAE |

KNN improved on the historical cut rate at both test events, so it powers the
prototype. The linear model improved average error by only 0.009 strokes.
The historical median remains the practical Round 2 baseline. Two test events
from one season limit conclusions about new courses, fields, and weather.
[Final analysis](notebooks/08-final-pga-evaluation.ipynb) · [Model card](docs/MODEL_CARD.md)

## Setup and tests

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root,
install the locked environment, register the notebook kernel, and run the
checks. The automated tests use the repository's fixtures and aggregate
reports.

```bash
uv sync --locked
uv run --locked python scripts/setup_project.py
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
```

Download `holes_2025.csv` and `leaderboards_2025.csv` from the links in the
[dataset card](docs/DATASET_CARD.md) and place them under `data/local/`.
ESPN supplies the scores via golfastr; PGA Tour round reports verify cut
counts. Golfastr's software is MIT-licensed. Redistribution permission for the
underlying CSVs is unverified, so the season data and fitted KNN stay local.

## Run the app

Build the bundle once from the documented exports, then serve it locally.

```bash
uv run --locked python scripts/package_pga_cut.py
uv run --locked dsm-project serve --artifact artifacts/pga-cut-v1
```

At [127.0.0.1:8000](http://127.0.0.1:8000), enter a Round 1 score relative to
par, birdies, and bogeys or worse. Try −3, 4, and 1 to reproduce the sample
80% estimate. The package also exposes `/docs` for the API schema,
`/health` for readiness, `/model` for provenance, and `/metrics` for
process-local operational counts and latency.

With Docker running, stop the local server and run `docker compose up --build`.
Compose mounts the same bundle read-only. GitHub's container workflow uses a
synthetic test bundle to check the page, a known probability, and rejection of
an invalid scorecard. [Operations and incident exercise](docs/OPERATIONS.md)

## Applied notebooks

Open a notebook in VS Code or Jupyter, select the **DSM Project** kernel, and
restart and run all cells. The first seven investigations use the season CSVs.
The final report reads the saved aggregate evidence and runs from a fresh clone.

| Notebook | Student implementations used |
| --- | --- |
| [01. Round 1 cut forecast](notebooks/01-round-one-cut-forecast.ipynb) | Logistic regression and classification tree |
| [02. Round 2 scoring](notebooks/02-round-two-scoring.ipynb) | Linear regression and regression tree |
| [03. Nearest neighbors](notebooks/03-nearest-neighbors-cut-forecast.ipynb) | K-nearest neighbors |
| [04. Random forest](notebooks/04-random-forest-cut-forecast.ipynb) | Random forest and classification tree |
| [05. Gradient boosting](notebooks/05-gradient-boosting-cut-forecast.ipynb) | Gradient boosting and random forest |
| [06. Neural network](notebooks/06-neural-network-cut-forecast.ipynb) | Single-hidden-layer neural network and logistic regression |
| [07. Round 1 scoring profiles](notebooks/07-round-one-scoring-profiles.ipynb) | PCA, K-means, and DBSCAN |
| [08. Final PGA evaluation](notebooks/08-final-pga-evaluation.ipynb) | Saved evidence for the frozen KNN and SVD regression |

## Repository guide

- `src/dsm_project/algorithms/student/` contains the student estimators.
- `src/dsm_project/data/` validates scorecards and builds chronological
  tournament partitions. `experiments/` defines the model comparisons.
- `src/dsm_project/artifacts/` packages the chosen model. `service/` and
  `monitoring/` implement the app and operational evidence.
- `configs/` holds the event manifest and frozen selection. `docs/results/`
  contains the validation leaderboard and aggregate held-out metrics.
- `tests/` covers analytic cases, student and reference behavior, data
  boundaries, artifact reload, notebooks, and the API.

The project estimates outcomes for eligible golfers in PGA Tour events with a
36-hole cut and completed scorecards. The evidence is retrospective.
[Product contract](docs/PRODUCT_CONTRACT.md) · [Ownership](docs/TEAM_OWNERSHIP.md)
