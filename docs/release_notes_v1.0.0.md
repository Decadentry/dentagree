dentagree 1.0.0 - first public release.

Observer-agreement analysis for dental imaging studies with several observers, protocols and devices.

- Coefficients: Cohen and weighted kappa, Fleiss kappa, Gwet AC1/AC2, Krippendorff alpha, PABAK, prevalence and bias indices, six ICC forms, Bland-Altman limits.
- Two-stage (default), one-stage cluster and case bootstrap intervals; paired bootstrap comparison of protocols on the same teeth with Holm adjustment.
- Design simulation (`dentagree plan`), GRRAS-structured Markdown report, CLI, synthetic demo data.
- Validation: coefficients match scikit-learn, statsmodels, krippendorff and pingouin to <= 1.3e-15 and irrCAC to its 5-decimal rounding (results/crosscheck.json).
- Technical note attached (technical_note.pdf).

Motivated by the design of Rezai, Matzen, Kaaber and Schropp, Oral Surg Oral Med Oral Pathol Oral Radiol 2026 (doi:10.1016/j.oooo.2026.08.014). Independent implementation; the authors have not reviewed or endorsed it. Research and education use only; not a medical device.
