# Course package provenance

## Reviewed dependency

| Item | Recorded version |
| --- | --- |
| PGA release | `v0.1.0` |
| PGA release commit | `9ee0f93a1330660d6d9c491ebcfc2d3af9d6a52d` |
| Course template as imported into this repository | `76a2931974f24c4ae768c03060abf5993993b1a3` |
| Git blob for the release's `uv.lock` | `a606cf0ce464fb2ad521e885b229ca340d177258` |

The release installs `dsm-final-project==0.1.0` from this repository and
imports it as `dsm_project`. The inherited course code lives in the initial
template commit above. The release lockfile contains no `rice-dsm` dependency.
[Release](https://github.com/jisooyoon24/pga-cut-forecast/releases/tag/v0.1.0) ·
[Dependency lockfile](../uv.lock)

Lecture 8 guided the service and artifact boundaries. Lecture 9 informed the
linear regression investigation, and Lecture 17 guided model selection and
held-out evaluation.
[Course notebooks](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Fall-2026/tree/5ab94ea24f4cf14a5cc0b4f9e9ab20aec1584f84/notebooks)

## Shared components used

- The template provided the estimator registry, the batch linear regression
  teaching exemplar, reference experiments, the model bundle format, FastAPI
  service scaffolding, JSON log formatter, and initial test and CI structure.
  The PGA Round 2 case study uses the local SVD least-squares estimator.
  [Registry](../src/dsm_project/algorithms/registry.py) ·
  [Teaching exemplar](../src/dsm_project/algorithms/linear.py)
- The release uses NumPy 2.5.4 for numerical operations, including SVD in linear
  regression and PCA, and pandas 3.1.0 for scorecard tables and metrics.
  Scikit-learn 1.9.1 provides estimator interfaces, array validation, pipelines,
  and standardization. It supplies Brier score, balanced accuracy, MAE, RMSE,
  silhouette, and adjusted Rand index where applicable, along with trusted
  estimators used in tests.
- Joblib 1.6.0 serializes the fitted pipeline. FastAPI 0.161.1, Pydantic 2.14.1,
  and Uvicorn 0.54.0 provide the API, request validation, and local serving.
  The PGA service adds artifact version, request ID, response status, and
  elapsed time to the inherited structured logging. [Operations](OPERATIONS.md)

## Local extensions

The PGA package adds scorecard ingestion, validation against official cut
counts, chronological tournament partitions, and the cut and Round 2 outcomes.
The local estimator directory contains SVD linear regression, logistic
regression, KNN, classification and regression trees, a random forest,
gradient boosting, a neural network, PCA, K-means, and DBSCAN. These
implementations are separate from the comparison estimators used in tests.

The PGA experiment modules connect those estimators to the Round 1 forecasting
and scoring-profile questions. The model bundle and browser form carry the
PGA feature order, cut outcome, development-only refit, and probability
contract. Those details belong to the PGA product.
[Local estimators](../src/dsm_project/algorithms/student/) ·
[Notebook mapping](../README.md#applied-notebooks) ·
[Product contract](PRODUCT_CONTRACT.md)

## Reproducibility statement

From a clean checkout of `v0.1.0`, run these commands to verify the source,
lockfile, and installed package and then run the tests.

```bash
git rev-parse 'v0.1.0^{commit}' 'v0.1.0:uv.lock'
uv sync --locked
uv run --locked python -c "from importlib.metadata import version; print(version('dsm-final-project'))"
uv run --locked python scripts/setup_project.py
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
```

The automated checks run with public or synthetic fixtures and aggregate
reports. The applied data notebooks and local KNN rebuild also use the season
CSVs documented in the [dataset card](DATASET_CARD.md). The exact model
selection and held-out evidence are recorded in the [model card](MODEL_CARD.md).
