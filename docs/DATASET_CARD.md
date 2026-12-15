# Dataset card

## Identity and provenance

- **Dataset name** — PGA Tour 2025 Round 1 forecast dataset.
- **Source owner** — ESPN supplies the scores and leaderboard. The PGA Tour
  provides official round reports for verification.
- **Retrieval method and date** — Downloaded two 2025 season CSVs from
  [golfastr's GitHub releases](https://github.com/array-carpenter/golfastr#hosted-data)
  on December 14, 2026. Both exports use ESPN tournament IDs.
- **License or access agreement** — Public download. Redistribution permission
  for the CSV data is unverified, so the files stay local.
- **Immutable version, checksum, or query** — Both SHA-256 checksums match
  the published releases.
  - [`holes_2025.csv`](https://github.com/array-carpenter/golfastr/releases/download/holes/holes_2025.csv)
    — `ee5260eaf5ddb8a40513f0e5def64776324748691fbd0ce8fb22d8b14fb8bf13`
  - [`leaderboards_2025.csv`](https://github.com/array-carpenter/golfastr/releases/download/leaderboards/leaderboards_2025.csv)
    — `23aff7773156cf90cf971d9cfe70216add0750528ec2cf81605889858c7839d0`

## Observation and sampling

- **What does one row represent?** One golfer who completed Round 1. Each raw
  scorecard row represents one hole played by one golfer in one round.
- **What population or process produced the rows?** Golfers with complete
  Round 1 scorecards at the selected 2025 PGA Tour events. Seven events are
  listed in the [event manifest](../configs/pga_events.csv). The Sony Open
  remains a development example for checking ingestion.
- **Which units repeat, interact, or depend on one another?** Golfers can enter
  multiple events. Golfers in the same event share course conditions and a cut
  line.
- **Which time, site, batch, subject, or spatial boundaries matter?** The
  Sony Open took place January 9–12, 2025 at Waialae Country Club. The Mexico
  Open took place February 20–23, 2025 at Vidanta Vallarta. Features use
  Round 1 scores and labels use results after Round 2. Keep whole tournaments
  together in chronological splits.

## Schema and measurement

| Column | Role and definition |
| --- | --- |
| `tournament_id`, `player_id` | ESPN identifiers used together to join scorecards to the leaderboard. |
| `player_name` | Display name from the leaderboard. |
| `round1_strokes` | Total strokes across the golfer's 18 opening-round holes. |
| `round1_to_par` | Opening-round strokes minus the sum of hole pars, in strokes. |
| `birdies` | Number of Round 1 holes played exactly one stroke under par. |
| `bogeys_or_worse` | Number of Round 1 holes played at least one stroke over par. |
| `made_cut` | `1` for a 36-hole total at or below the event's cut line, `0` for a higher total, and blank when Round 2 is incomplete. |
| `round2_strokes` | Total strokes across 18 completed Round 2 holes. Available only in the regression table and blank for incomplete rounds. |
| `round2_vs_field` | Regression target in strokes. Subtract the tournament's mean among completed Round 2 scorecards from the golfer's Round 2 total. Negative values are better than the field average. |
| `tournament_name`, `event_date`, `partition` | Event metadata for identification, chronological splitting, and evaluation. |

The feature columns use scores and pars from Round 1 only. Round 2 scores and
the official cut line determine the cut outcome. The same completed scorecards
supply the regression outcome, regardless of whether the golfer made the cut.
The realized Round 2 field average defines the regression target after the
round and is unavailable at forecast time. Incomplete rounds stay visible
in the audit and are excluded from supervised scoring.

| Event | ESPN ID | Cut strokes | Made | Missed | Incomplete Round 2 |
| --- | --- | --- | --- | --- | --- |
| [Sony Open](https://pgatourmedia.pgatourhq.com/static-assets/page/files/tours/2025/pgatour/sonyopeninhawaii/roundInfo/2025_Sony_Open_R2_Notes.pdf) | `401703490` | 137 | 76 | 65 | 2 |
| [Mexico Open](https://pgatourmedia.pgatourhq.com/static-assets/page/files/tours/2025/pgatour/mexicoopenatvidantaworld/roundInfo/R2_Notes.pdf) | `401703496` | 139 | 77 | 55 | 0 |

The [event manifest](../configs/pga_events.csv) links the PGA Tour's Round 1
and Round 2 reports for all seven modeling events. Round 1 reports document the
opening day leaderboard, and Round 2 reports document official cut lines and
counts. The builder reconciles the modeled count of made cuts to the official
count for every event.

## Evaluation partitions

| Partition | Tournaments | Players with cut outcomes |
| --- | --- | ---: |
| Training | Mexico Open, Cognizant Classic, Valero Texas Open, Rocket Classic | 576 |
| Validation | John Deere Classic | 153 |
| Final test | Wyndham Championship, Procore Championship | 293 |

All rows from a tournament share the same partition. The first experiment
uses the labeled training rows to fit, then evaluates on John Deere. The two
final-test tournaments are reserved for the model-selection milestone.

## Data access and privacy

The GitHub release assets are publicly downloadable. The MIT license published
by golfastr covers its software. Redistribution permission for the ESPN-derived
CSV data is unverified, so both source CSVs and the derived table stay in the
Git-ignored `data/local/` directory. The project will use constructed records
for its CI fixture.

Download the two files above into `data/local/`, then run
`uv run --locked python scripts/build_sony_open_table.py` from the repository
root to generate `data/local/sony_open_round1.csv`.

Use the same package function for the Mexico Open from the project environment.

```python
from pathlib import Path

from dsm_project.data import build_round_one_table

data = Path("data/local")
table = build_round_one_table(data, event_id=401703496, cut_strokes=139)
table.to_csv(data / "mexico_open_round1.csv", index=False)
```

Run `uv run --locked python scripts/evaluate_pga_cut.py` to build the modeling
table and reproduce the first validation comparison. It writes
`pga_round1.csv` and `pga_cut_validation_metrics.csv` under `data/local/`.

Run `uv run --locked python scripts/evaluate_pga_round_two.py` to build the
regression development table and reproduce its validation comparison. It
writes `pga_round2.csv` and `pga_round2_validation_metrics.csv` under
`data/local/`. The regression builder uses the four training events and John
Deere validation event. Wyndham and Procore are reserved for final evaluation.

## Representativeness and limitations

Use the Sony Open to verify ingestion and label construction. The PGA Tour's
[Round 1 notes](https://pgatourmedia.pgatourhq.com/static-assets/page/files/tours/2025/pgatour/sonyopeninhawaii/roundInfo/Completed%20R1%20Notes.pdf)
report that Round 2 began before the full field finished Round 1. Use events
with verified nonoverlapping rounds for evaluation of a field-wide forecast
issued before Round 2. Apply each event's own cut rule and reserve whole,
chronologically later tournaments for final evaluation.
