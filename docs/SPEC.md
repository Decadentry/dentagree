# dentagree - specification (S1)

## Problem
Dental imaging reliability studies (for example the ex vivo CBCT study of third molars by Rezai, Matzen,
Kaaber and Schropp, Oral Surg Oral Med Oral Pathol Oral Radiol 2026, doi:10.1016/j.oooo.2026.08.014) rate
the same teeth with several observers, several imaging protocols (dose levels) and several devices, with
teeth nested in skulls or patients. Typical analyses report pairwise Cohen kappa per parameter, protocol and
device, then compare the tables by eye. Three gaps are common: (1) uncertainty is rarely reported per
coefficient, and when it is, intervals usually assume independent teeth; (2) protocols are compared
informally rather than with a paired test on the same teeth; (3) kappa is hard to read at skewed prevalence.

## What the source paper does (in our words)
25 impacted third molars from nine anonymised skulls, each scanned with high-, standard- and low-dose
protocols on three CBCT units; several observers rated anatomical landmarks and pathology; inter- and
intra-observer agreement were reported as kappa values; the authors concluded that reproducibility depended
more on the parameter and the observer than on dose or unit. Raw data and code are not public, so this tool
does not reproduce their numbers.

## What we add
- One long-format input for any number of observers, conditions (protocol x unit), sessions and parameters.
- Coefficients: Cohen kappa (unweighted, linear, quadratic), Fleiss kappa, Gwet AC1/AC2, Krippendorff alpha
  (nominal, ordinal, interval), percent agreement, PABAK, prevalence and bias indices, six ICC forms,
  Bland-Altman limits with confidence intervals.
- Cluster bootstrap (teeth resampled with their skull) for every coefficient, paired bootstrap comparison
  of agreement between two conditions on the same teeth, Holm adjustment.
- Design simulation: precision of kappa and power to detect a protocol difference for a given number of
  teeth, skulls, observers and prevalence.
- GRRAS-structured Markdown report; CLI; synthetic demo data.
- Validation: numerical cross-check against scikit-learn, statsmodels, krippendorff, pingouin and irrCAC.

## Data and licence
No patient data. Synthetic data only (generator in the package). Code MIT.

## Metrics / acceptance criteria
- Every coefficient matches a reference implementation to <= 1e-9 (or to the reference's rounding).
- Cluster bootstrap CIs reach near-nominal coverage in simulation where case bootstrap does not (reported
  honestly either way).
- Tests pass on Python 3.10-3.12 in CI; ruff clean; CLI errors give clear messages.

## Repo
Name: dentagree. One line: "Observer-agreement analysis for dental imaging studies: kappa, AC1, alpha, ICC,
cluster bootstrap, protocol comparison and GRRAS reports."
Topics: dental-ai, oral-health, dental-radiology, cbct, inter-rater-reliability, kappa, agreement,
reproducibility, bootstrap, research-software.
