# PGA prototype operations

## Service objectives

The prototype supports a local analyst after the field completes Round 1.
A healthy instance serves one loaded cut artifact. The expected first check is
HTTP 200 at `/health` with the intended model version. A completed scorecard
should return a probability and request ID. An invalid scorecard should return
HTTP 422 with an explanation. Service availability is scoped to the local
session. Forecast quality is checked after the official cut is known.

## Logs and metrics

The service records UTC time, request ID, artifact version, HTTP status, and
elapsed milliseconds for each prediction request. Successful predictions
include the request ID in the response and in the `X-Request-ID` header.
Invalid scorecards also return the header. Logs contain operational metadata
only. Keep golfer-level inputs and outcomes in the authorized local data folder.

`GET /metrics` exposes process-local requests, successful predictions,
validation errors, server errors, and mean prediction latency in milliseconds.
Counters reset when the server restarts. For this prototype, take a snapshot
before a change and another after the HTTP smoke check.

| Signal | First response |
| --- | --- |
| Startup fails or health is unavailable | Check the artifact path and startup error. Confirm both bundle files exist and retry readiness. |
| A prediction returns a server error | Use its log time and artifact version to find the structured error. Check the bundle and package versions, then rerun the smoke test. |
| Validation errors repeat | Inspect the status and current UI or API schema. Reproduce with a synthetic scorecard and check that the form and API show the same constraints. |
| The usual smoke request becomes noticeably slower | Compare mean latency over the same set of synthetic requests using the same artifact and environment. |

The solo project owner monitors the local session and handles recovery.

## Deployment and rollback

Build the versioned bundle with `uv run --locked python scripts/package_pga_cut.py`
using the season files in the dataset card. Retain the clean checkout revision,
metadata, and model together. The bundle contains a fitted estimator that
retains training profiles. Mount the artifact read-only locally.

```bash
docker compose up --build
uv run --locked python scripts/pga_product_smoke.py check http://127.0.0.1:8000
```

For a local run outside Docker, start
`uv run --locked dsm-project serve --artifact artifacts/pga-cut-v1`.
If a candidate fails a smoke check, stop it and restart from the previous
verified checkout using its retained local bundle. With Compose, set
`PGA_ARTIFACT_PATH` to that bundle path and run `docker compose up --build`.
Verify both model identity and the API smoke path. Keep versions together
when the feature names, positive label, or package dependencies change.

## Incident exercise

On December 15, 2026, I started a local process with an intentionally missing
artifact directory. The process exited with `Incomplete model bundle` before
it could serve requests. A missing or misdirected mount would have the same
startup symptom.

I restarted with the verified `pga-cut-v1` directory. Health returned the
expected version, the sample Round 1 scorecard returned an 80% cut
probability, and an impossible scorecard returned HTTP 422. The metrics
snapshot showed two requests, one success, one validation error, and zero
server errors. Both structured log entries contained request IDs and
`pga-cut-v1`. The observed mean latency was 5.94 ms in this two-request
exercise. Check the artifact's readiness and the smoke case after each restart.

## Delayed quality

The outcome is available after Round 2. For a new tournament, preserve the
fixed forecasts in the authorized local data boundary, then join completed
36-hole outcomes by event and golfer identifiers once the PGA Tour publishes
the cut. Compare Brier score with the development-rate baseline per event.
Audit missing results, course conditions, and how predicted probabilities
align with observed frequencies. The held-out comparison provides a starting
reference of 0.1829 Brier against 0.2500 for the rate baseline over 293
eligible golfers. Keep accumulating whole-event evidence before using it
to change the model. [Dataset card](DATASET_CARD.md) · [Model card](MODEL_CARD.md)
