# PGA forecast model card

## Model identity and intended use

A tournament analyst can use the cut forecast to prioritize golfers to follow
after the field completes Round 1 and before Round 2 starts. The score forecast
estimates the golfer's Round 2 strokes relative to the mean of completed
scorecards in that event. The candidates are research models for PGA Tour
stroke-play events with a 36-hole cut and a forecast window between rounds.

- **Cut model** — Student `UniformKNNClassifier` with 15 equally weighted
  neighbors in standardized Round 1 score-to-par, birdies, and bogeys or worse.
- **Round 2 model** — Student `SVDLinearRegression` with an intercept and one
  feature, Round 1 score-to-par.
- **Reproducibility** — The [selection configuration](../configs/pga_final_selection.toml),
  [event manifest](../configs/pga_events.csv), and [validation record](results/pga_validation_selection.json)
  identify the refit. The [dataset card](DATASET_CARD.md) records the version
  and checksums of the two source exports.

## Training and selection

Fit the candidates on four 2025 tournaments from February to June. Choose the
lowest Brier score for cut forecasts and the lowest MAE for Round 2 forecasts
at the July John Deere Classic, with 153 eligible golfers for each task.
The cut candidate scored 0.1591 against 0.2526 for the training make-cut rate.
Linear regression scored 2.3199 strokes against 2.3227 for the training median.
The full leaderboard records the other candidates and secondary metrics.

Freeze the model choices and refit both models on the 729 eligible development
rows, including John Deere. Fit the KNN scaler on those same development rows.
Recompute the simple baselines from the pooled development rows. Cut balanced
accuracy uses a preselected 0.5 threshold.

## Final evaluation

Final scoring ran on December 15, 2026. Each row compares the selected forecast
with the appropriate baseline. Lower Brier score and MAE are better.

| 2025 event | Golfers | Cut Brier, KNN / rate | Round 2 MAE in strokes, SVD / median |
| --- | ---: | ---: | ---: |
| Wyndham Championship | 149 | 0.1813 / 0.2500 | 2.4130 / 2.4236 |
| Procore Championship | 144 | 0.1845 / 0.2500 | 2.5101 / 2.5168 |
| Combined | 293 | 0.1829 / 0.2500 | 2.4607 / 2.4694 |

Pooled balanced accuracy was 0.7101 for KNN and 0.5000 for the cut-rate
baseline. Pooled Round 2 RMSE was 3.0797 for SVD and 3.1083 for the median.
The [aggregate metrics](results/pga_final_test_metrics.csv) and
[results notebook](../notebooks/08-final-pga-evaluation.ipynb) show each
event separately alongside the pooled comparison.

## Decision and limitations

Advance profile KNN as the cut candidate for a prototype. Its Brier score
improved on the baseline at both events, by about 0.067 pooled. Retain the
median as the Round 2 baseline. The linear model improved pooled MAE by
0.009 strokes, which offers little practical gain for the analyst here.

The estimates apply to golfers who completed both rounds at two events in one
season. Golfers in an event share weather, course conditions, and a cut line.
The event-level scores describe variation between the two events. More events
are needed for reliable tournament-level uncertainty and probability
calibration checks. Weather shifts and unusual course conditions can change
the relationship between opening scores and later results. Evaluate the
unchanged cut forecast on another season before using it to drive decisions.

The model is available in the local analyst prototype. It stores training profiles and
labels, so any distribution of a fitted artifact requires a source-permission
review. Keep golfer-level data and any locally fitted artifacts private.

## Local artifact

With the two verified 2025 exports in `data/local/`, run
`uv run --locked python scripts/package_pga_cut.py` to build
`artifacts/pga-cut-v1/`. The bundle contains the student KNN estimator and
fitted scaler in `model.joblib`. Its `metadata.json` records the feature order,
positive label, decision threshold, source revision, software versions,
data checksums, frozen configuration, and aggregate evaluation evidence.

The command uses the same development-only refit as the final evaluation.
It verifies that loading the saved model gives the same probability for a
synthetic Round 1 scorecard before writing the versioned directory. The bundle
stays in the project's Git-ignored artifact directory.
