# Product contract

## Users and decisions

A tournament analyst uses the probability of making the cut to decide which
golfers to follow in Round 2. The first experiment asks whether an opening
score relative to par improves upon assigning the same historical cut rate
to each golfer. The second asks whether opening score forecasts how many
strokes a golfer will take relative to the field in Round 2.

## Dataset suite

Each modeling row represents one golfer in one tournament. Inputs are the
2025 ESPN-derived hole scores and leaderboards hosted by golfastr. See the
[dataset card](DATASET_CARD.md) for source access, field definitions, and the
PGA Tour cut reports. Issue the forecast after the field finishes Round 1
and before Round 2 starts. Opening-round scores supply features, and the
official 36-hole cut supplies the classification target.

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | Forecast Round 2 strokes relative to the field | Yes | Uses a centered SVD to fit affine ordinary least squares | `notebooks/02-round-two-scoring.ipynb` |
| Logistic regression | Estimate probability of making the cut | Yes | Bernoulli target and a probability forecast | `notebooks/01-round-one-cut-forecast.ipynb` |
| Nearest neighbors | Make-the-cut classification | Yes | Compares neighborhoods formed from score alone with neighborhoods formed from score and hole outcomes | `notebooks/03-nearest-neighbors-cut-forecast.ipynb` |
| Classification tree | Make-the-cut classification | Yes | Estimates cut probabilities within score ranges learned from training tournaments | `notebooks/01-round-one-cut-forecast.ipynb` |
| Regression tree | Predict Round 2 scoring | Yes | Estimates mean Round 2 scores within learned Round 1 score bands | `notebooks/02-round-two-scoring.ipynb` |
| Random forest | Compare bootstrap aggregation against a single cut classifier | Yes | Tests whether averaging trees with randomly sampled split features improves cut probabilities | `notebooks/04-random-forest-cut-forecast.ipynb` |
| Gradient boosting | Compare additive corrections with random-forest averaging | Yes | Fits a sequence of regression trees to Bernoulli pseudo-residuals to estimate cut probabilities | `notebooks/05-gradient-boosting-cut-forecast.ipynb` |
| Neural network | Make-the-cut classification | Yes | Tests whether a nonlinear hidden layer improves cut probabilities over matched profile logistic regression | `notebooks/06-neural-network-cut-forecast.ipynb` |
| PCA | Summarize variation in opening-round profiles | Yes | Projects correlated Round 1 features and checks reconstruction on a later event | `notebooks/07-round-one-scoring-profiles.ipynb` |
| K-means | Explore compact opening-round profiles | Yes | Assigns golfers to nearby centers and checks agreement across seeds | `notebooks/07-round-one-scoring-profiles.ipynb` |
| DBSCAN | Explore dense profiles and unusual opening rounds | Yes | Audits how density clusters and noise change with the neighborhood radius | `notebooks/07-round-one-scoring-profiles.ipynb` |

## Evaluation contract

Keep whole tournaments together and order the splits by event date. Use
February–June events for fitting, the July John Deere Classic for validation,
and the Wyndham and Procore events for final testing after candidate selection.
Evaluate probabilities with Brier score and inspect balanced accuracy at a
0.5 threshold. Compare candidate forecasts with the training make-cut rate.
Inspect errors by Round 1 score. A single validation event limits evidence
about variation across tournaments.

For nearest neighbors, compare (k=15,45,90) using score alone and a
profile with Round 1 score, birdies, and bogeys or worse. Fit the profile
scaler on training golfers. Use validation Brier score to compare candidates
and retain all six KNN results.

Compare the random forest with a single Gini tree on the same three
opening-round features and with the same maximum depth and leaf-size limit.
The forest averages 64 bootstrap-trained trees and samples two candidate
features per split with seed 438.

Use the same three features to compare gradient boosting with the existing
profile ensembles. Boosting starts at the training make-cut log-odds and
uses 64 depth-two residual trees, a 20-golfer minimum in each child, and
shrinkage of 0.25.

Compare the neural network with logistic regression using the same three
features and training-only scaling. The network uses eight tanh hidden units
and a sigmoid output. Train with binary cross-entropy for 2,000 full-batch
updates, learning rate 0.1, and seed 438.

For regression, predict Round 2 strokes minus the mean of completed Round 2
scorecards in that event. Compute that mean only to define the outcome. Compare
the models with the training median using mean absolute error in strokes and
report root mean squared error to show the influence of larger misses.

For the profile study, set aside both final-test events before building the
development table. Fit a scaler and two PCA components using all training
golfers with Round 1 profiles. Fit K-means and DBSCAN in the resulting training
coordinates. Use John Deere to check reconstruction and nearest-center
assignment. Training cut outcomes enter only the final descriptive summaries.

For final evaluation, rank supervised candidates on John Deere, record the
choices and metrics, and refit on training plus validation. Score only the
fixed forecasts and baselines at Wyndham and Procore. The
[model card](MODEL_CARD.md) records the resulting prototype decision.

## System interfaces

Run `uv run --locked python scripts/evaluate_pga_cut.py` and
`uv run --locked python scripts/evaluate_pga_round_two.py` to write the local
modeling tables and validation metrics. Add `--compare-neighbors` to the cut
experiment to include KNN and write `data/local/pga_knn_validation_metrics.csv`.
Use `--compare-forest` to include the profile trees and write
`data/local/pga_forest_validation_metrics.csv`.
Use `--compare-boosting` to compare both ensembles and write
`data/local/pga_boosting_validation_metrics.csv`.
Use `--compare-neural-network` to compare the network against profile
logistic regression and write `data/local/pga_neural_network_validation_metrics.csv`.
Run `uv run --locked python scripts/evaluate_pga_profiles.py` for aggregate PCA
and clustering evidence in the same local directory.
Run `uv run --locked python scripts/evaluate_pga_final.py` to reproduce the
John Deere leaderboard. Its separate `--final-test` mode records the reserved
event scores and stops if a final report already exists. The
[final results notebook](../notebooks/08-final-pga-evaluation.ipynb) uses the
saved aggregate reports and runs without the season CSVs.
The PGA service loads `artifacts/pga-cut-v1` and shows a cut probability for
one completed 18-hole opening-round scorecard. The form and `POST /predict`
accept integer score-to-par from −72 to +72 and individual hole counts from
0 to 18. Birdies and bogeys or worse must total at most 18. The API returns
the probability for `made_cut=1` with a request ID and model version. Invalid
scorecards return HTTP 422 and the form shows the explanation.

## Responsible-use boundary

Use forecasts to support analyst review. The evidence is retrospective and
conditional on complete scorecards at the sampled events. Withdrawals stay
visible in the data audit and have blank outcome labels. Keep downloaded
scorecards and generated player-level tables in the ignored local data folder.
