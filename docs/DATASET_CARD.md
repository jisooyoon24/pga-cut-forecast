# Dataset card

## Identity and provenance

- **Dataset name** — 2025 Sony Open in Hawaii.
- **Source owner** — ESPN supplies the scores and leaderboard. The PGA Tour
  provides official round reports for verification.
- **Retrieval method and date** — Downloaded two 2025 season CSVs from
  [golfastr's GitHub releases](https://github.com/array-carpenter/golfastr#hosted-data)
  on December 14, 2026. Filtered both to ESPN event ID `401703490`.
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
- **What population or process produced the rows?** The 143 golfers who
  completed Round 1 at the 2025 Sony Open.
- **Which units repeat, interact, or depend on one another?** Golfers can enter
  multiple events. Golfers in the same event share course conditions and a cut
  line.
- **Which time, site, batch, subject, or spatial boundaries matter?** This
  event took place January 9–12, 2025 at Waialae Country Club. Features use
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
| `made_cut` | `1` for a total of 137 strokes or fewer through 36 holes, `0` for a higher total, and blank when Round 2 is incomplete. |

The feature columns use scores and pars from Round 1 only. Round 2 scores and
the 36-hole cut line are used to build the target. The official
[Round 2 notes](https://pgatourmedia.pgatourhq.com/static-assets/page/files/tours/2025/pgatour/sonyopeninhawaii/roundInfo/2025_Sony_Open_R2_Notes.pdf)
document the 137-stroke cut and two withdrawals before Round 2. The table
contains 76 made cuts, 65 missed cuts, and two blank labels. Use completed
outcomes for supervised cut prediction.

## Data access and privacy

The GitHub release assets are publicly downloadable. The MIT license published
by golfastr covers its software. Redistribution permission for the ESPN-derived
CSV data is unverified, so both source CSVs and the derived table stay in the
Git-ignored `data/local/` directory. The project will use constructed records
for its CI fixture.

Download the two files above into `data/local/`, then run
`uv run --locked python scripts/build_sony_open_table.py` from the repository
root to generate `data/local/sony_open_round1.csv`.

## Representativeness and limitations

Use the Sony Open to verify ingestion and label construction. The PGA Tour's
[Round 1 notes](https://pgatourmedia.pgatourhq.com/static-assets/page/files/tours/2025/pgatour/sonyopeninhawaii/roundInfo/Completed%20R1%20Notes.pdf)
report that Round 2 began before the full field finished Round 1. Use events
with verified nonoverlapping rounds for evaluation of a field-wide forecast
issued before Round 2. Apply each event's own cut rule and reserve whole,
chronologically later tournaments for final evaluation.
