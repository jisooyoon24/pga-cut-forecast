# ADR 0001: Project scope

- **Status** — completed
- **Recorded** — 2026-12-15

## Context

A tournament analyst has a short window after Round 1 to decide which golfers
to follow in Round 2. An opening score gives some indication of who will make
the 36-hole cut. The hole-by-hole scorecard also tells us whether the golfer
made that total through steady scoring or a mix of birdies and bogeys.

The project uses ESPN 2025 PGA Tour scorecards and leaderboards from
golfastr. One observation is one golfer in one tournament.
Golfers in the same tournament share course and weather conditions, and some golfers appear at multiple tournaments.
[Dataset card](../DATASET_CARD.md)

## Decision

Build a local cut probability tool for PGA Tour stroke play events with a
36-hole cut. The analyst enters a golfer's completed Round 1 score relative
to par, number of birdies, and number of bogeys or worse. The browser forms and
`POST /predict` return the estimated probability of making the cut and the
model version. The official cut line and the golfer's completed 36-hole total
define the evaluation outcome after the forecast has been issued.
[Product contract](../PRODUCT_CONTRACT.md)

Compare supervised models using chronological tournament splits. Fit the
initial candidates on four events, select on the John Deere Classic, and
compare the fixed choices and simple baselines at Wyndham and Procore.
Use Brier score for cut probabilities and MAE in strokes for Round 2 scoring.
Ship the 15-neighbor KNN cut model. Keep Round 2 scoring and the PCA and
clustering studies in the teaching notebooks. [Model card](../MODEL_CARD.md)

## Alternatives considered

- **Build the study around the Sony Open alone.** The Sony Open helped verify
  the scorecard builder. Round 2 began before the full field completed
  Round 1, so it lacked the common forecast window the app assumes.
- **Use opening score alone.** It is a useful baseline and takes less input
  from the analyst. The three-feature KNN achieved a validation Brier score
  of 0.1591, compared with 0.1661 for the best score-only KNN at John Deere.
- **Add a Round 2 scoring forecast to the app.** Linear regression improved
  held-out MAE by about 0.009 strokes over the development median. That gain
  was too small to justify a second forecast in the watchlist tool.

## Consequences

The prototype gives the analyst a probability from three fields available
when the forecast is issued. Across 293 labeled golfer events at Wyndham
and Procore, its Brier score was 0.1829 against 0.2500 for the development
make-cut rate. Both test events came from one season, so performance at
other courses and under different field conditions remains uncertain.
[Final evaluation](../../notebooks/08-final-pga-evaluation.ipynb)

The early validation workflow assembled event labels locally before
filtering to training and validation for model fitting and ranking. Final
scoring used the saved John Deere selection. For a new evaluation, restrict
the development data builder to development events before constructing
labels for the reserved tournaments.
[Earlier validation script](../../scripts/evaluate_pga_cut.py) ·
[Final evaluation script](../../scripts/evaluate_pga_final.py)

Keep the downloaded CSVs and fitted KNN bundle local because redistribution
permission for the source data is unverified and KNN retains training
profiles. Revisit the model after an event-level check on a later season,
with attention to probability calibration and performance across courses.
