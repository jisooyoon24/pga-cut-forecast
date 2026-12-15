# Product contract

## Users and decisions

A tournament analyst uses the probability of making the cut to decide which
golfers to follow in Round 2. The first experiment asks whether an opening
score relative to par improves upon assigning the same historical cut rate
to each golfer.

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
| Linear regression | Forecast Round 2 strokes relative to the field | Yes | Continuous target and a linear baseline | Planned |
| Logistic regression | Estimate probability of making the cut | Yes | Bernoulli target and a probability forecast | `notebooks/01-round-one-cut-forecast.ipynb` |
| Nearest neighbors | Make-the-cut classification | Yes | Estimates probabilities from similar opening-round profiles | Planned |
| Classification tree | Make-the-cut classification | Yes | Estimates cut probabilities within score ranges learned from training tournaments | `notebooks/01-round-one-cut-forecast.ipynb` |
| Regression tree | Predict Round 2 scoring | Yes | Estimates continuous scores within groups of similar opening rounds | Planned |
| Random forest and gradient boosting | Compare ensembles against single trees | Yes | Tests variance reduction and sequential residual fitting | Planned |
| Neural network | Make-the-cut classification | Yes | Tests whether nonlinear combinations of opening-round features improve forecasts | Planned |
| K-means and DBSCAN | Explore opening-round profiles | Yes | Tests centroid-based and density-based groupings | Planned |
| PCA | Summarize variation in opening-round profiles | Yes | Projects correlated features onto a smaller feature space | Planned |

## Evaluation contract

Keep whole tournaments together and order the splits by event date. Use
February–June events for fitting, the July John Deere Classic for validation,
and the Wyndham and Procore events for final testing after candidate selection.
Evaluate probabilities with Brier score and inspect balanced accuracy at a
0.5 threshold. Compare candidate forecasts with the training make-cut rate.
Inspect errors by Round 1 score. A single validation event limits evidence
about variation across tournaments.

## System interfaces

The current experiment runs with
`uv run --locked python scripts/evaluate_pga_cut.py` and writes the local
modeling table and validation metrics. The planned product will show the
golfer's opening score and cut probability through the template's service
once a model has been selected and packaged.

## Responsible-use boundary

Use forecasts to support analyst review. The evidence is retrospective and
conditional on complete scorecards at the sampled events. Withdrawals stay
visible in the data audit and have blank outcome labels. Keep downloaded
scorecards and generated player-level tables in the ignored local data folder.
