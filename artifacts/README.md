# Generated artifacts

Training commands write local model bundles beneath this directory. Generated
artifacts are ignored by Git because an artifact must be rebuilt or promoted
through a release workflow rather than silently committed from one laptop.

Each model bundle should include parameters, preprocessing, feature order,
task semantics, source revision, data identity, configuration, metrics, and
software versions.

For the local PGA cut prototype, run
`uv run --locked python scripts/package_pga_cut.py` with the documented
season files in `data/local/`. The command writes `pga-cut-v1/` and checks a
probability round trip. Details and data access are in the
[model card](../docs/MODEL_CARD.md) and [dataset card](../docs/DATASET_CARD.md).
