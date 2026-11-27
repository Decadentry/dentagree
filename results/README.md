# results

All files are written by `python experiments/run_all.py` (seeded; about 5 minutes on 2 CPU cores).

| file | content |
|---|---|
| crosscheck.json | max absolute difference from reference implementations (scikit-learn, statsmodels, krippendorff, pingouin, irrCAC) |
| paradox.json | 2x2 tables with 90% agreement at decreasing prevalence: kappa, AC1, PABAK, alpha |
| coverage.json | coverage of 95% bootstrap intervals (case / cluster / two-stage) and type I error of the paired test |
| design_power.json | CI width, coverage and detection rate for paired two-protocol designs (25 / 50 / 100 teeth) |
| demo_summary.json, demo_inter.csv, demo_compare.csv | analysis of the synthetic demo study |

All data are simulated. No patient or study data are included.
