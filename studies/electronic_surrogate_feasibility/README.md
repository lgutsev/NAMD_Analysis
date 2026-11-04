# Electronic-surrogate feasibility study

Read [REPORT.md](REPORT.md) for results and the recommendation.

## Reproduce

Needs Python ≥ 3.10 with numpy, matplotlib (scipy and pandas are not required). The study imports the readers in
`../../src/namd_analysis/io`, so it does not need the package to be installed. The source data are read-only and live outside the repository.
`config.json` refers to them through `${ROOT}` placeholders. The absolute roots go in `paths.local.json`, which is
gitignored; copy `paths.local.example.json` to create it. Outputs carry the placeholders, never absolute paths.

```bash
cd studies/electronic_surrogate_feasibility
cp paths.local.example.json paths.local.json   # then edit the four roots
python run_feasibility.py --config config.json --out output --overwrite
python validate.py --out output
```

Both scripts together take about 6 seconds.

## Outputs (`output/`)

| file | content |
|---|---|
| inventory.csv | one row per system: paths, composition, settings, band assignment, what is missing |
| provenance.json | config, SHA-256 of every file read, frame-mapping convention, exclusions, estimator conventions |
| observables.csv | per frame: system, observable, EIGTXT row, CA-NAC dir, time, value |
| qc.csv | row counts, ordering, duplicate rows, jumps, drift, half-vs-half test |
| archive_duplicates.csv / archive_sensitivity.csv | Feb-6 export: byte and numerical comparison to the analyzed runs |
| summary_stats.csv / block_sem.csv | distributions, τ_int, N_eff, SEM, block-length sensitivity |
| contrasts.csv | Δmean ± SE, SD ratio and q05 shift with moving-block-bootstrap CIs |
| selected_snapshots.csv / split_checks.csv | selected frames, roles, temporal splits, guard verification |
| baseline_mean_predictor.csv / label_budget.csv / replicate_scenario.csv | surrogate baseline and label arithmetic |
| validation.json | raw spot check, reproduction check, synthetic estimator check, split check |
| figures/ | time series, histograms, ACF, block SEM |
