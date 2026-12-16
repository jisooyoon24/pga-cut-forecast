# Team ownership and integration

## Participant

- `jisooyoon24` — solo project owner. Owns project scope, data access and
  validation, notebook reports, algorithm evidence, reviews, and maintenance.

## Integration decisions

The project kept all golfers from one event in the same chronological
partition. PR #18 froze two approaches on John Deere and recorded only
aggregate test results for Wyndham and Procore. The held-out comparison
supported advancing KNN to the analyst prototype and retaining the median
as the practical Round 2 scoring baseline.

PR #19 packaged the fitted KNN and scaler for local use. The fit retains
training profiles, so the repository records the configuration and build
process and keeps the fitted model outside Git. The product container
uses a mounted bundle, with a synthetic bundle for automated checks.

## Maintenance

The owner reviews ingestion changes against official cut counts and the
dataset card, service changes against API and container checks, and model
changes against the documented fit and evaluation boundary. Operational
diagnosis follows the [operations runbook](OPERATIONS.md).
