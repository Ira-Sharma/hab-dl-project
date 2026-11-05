# d3motr1x check-in: shared-Z distillation

Completed on 5 November 2026. The two current figure designs are:

1. `13_01_recoverability_summary.png` / `.pdf`: image-feature baselines and A–D ablations.
2. `13_02_case_studies.png` / `.pdf`: a loss, a middle case, and a gain, with RGB-derived pseudo-heatmaps.

PNG exports are 300 dpi; PDF text is embedded as TrueType. Original source-image resolution is preserved by the data and cannot be increased by figure export.

## Findings

- ResNet18 + ridge reproduces the earlier 9.06% reduction in pooled standardized climate MSE versus the climate mean, improving on all six training lakes.
- Curriculum D improves equal-lake standardized MSE over neural supervised A by 4.65%, with five of six lakes improving, averaged over five fixed seeds.
- D improves over A in four of five seeds; individual reductions range from -4.71% to +9.61%. This is exploratory, not evidence of statistical significance.
- Neither shared-Z alone nor reliability weighting establishes an improvement. Ridge remains the strongest evaluated model.
- The chart averages per-lake error ratios, while the preceding numerical results use pooled-month MSE or equal-lake MSE. These are deliberately labeled distinct summaries.
- No claim of segmentation, bloom detection, toxicity prediction, causal climate effects or verified methodological novelty follows from these experiments.

## Isolation and data provenance

Official validation (Okeechobee) and test (Clear Lake) were excluded from fitting, model selection and scoring. This run opened no validation/test source images and did not alter source datasets. The pre-existing frozen feature cache contains all official splits; only training rows were used. One averaged embedding and one climate target vector per lake-month prevents repeated-image pseudoreplication. Climate summaries are monthly reanalysis descriptors, not scene-specific measured weather or independent HAB labels.

All outer-fold transforms are fitted only on the other five training lakes. Reliability uses inner held-out-lake ridge errors, with preprocessing refitted in each inner fold. The neural teacher receives climate only on outer-training groups. Student inference requires image features only. No outer-lake hyperparameter tuning or early stopping was performed. Five fixed common seeds compare A/B/C/D with the same initialization and optimizer-step budget. Curriculum changes early sample exposure as well as ordering, so its contribution cannot be interpreted as ordering alone.

## Rerun on Windows

From PowerShell:

```powershell
& 'D:\Algal Bloom\d3motr1x\scripts\Run-SharedZ-Checkin.ps1'
```

To regenerate only the two figures from the saved predictions:

```powershell
& 'D:\Algal Bloom\d3motr1x\scripts\Run-SharedZ-Checkin.ps1' -FiguresOnly
```

The runner uses the existing `physiodecomp` environment and sets its numerical-library search paths for that process. Directly invoking its Python without these paths caused a native SciPy/LAPACK error (`0xc06d007f`). No package installation was needed.

## Verification and review

`15_verification.json` records successful replay of 120 held-out student predictions from checkpoints. Both original Experiment 10 encoders were refitted on every fold and all four baseline methods reproduced their saved scores. Inner reliability was independently recomputed for one outer fold. `14_fold_audit.json` records every fitting/scoring group; `14_run.json` records fixed settings, input hashes, Python and PyTorch versions.

`14_predictions.csv` contains native-unit predictions for every target, group, method and seed, plus standardized errors. `14_summary.csv` and `14_seed_summary.csv` contain aggregation and seed sensitivity. `13_selected_cases.csv` identifies exactly which examples appear in the second figure. `checkpoints/` contains fold-specific models and preprocessing; these trusted locally generated files are for reproducibility, not a final deployment model.

The previous Experiment 13 script and pre-existing figure exports are retained in `scripts/archive/original13/` and `results/archive/original13/`. Other earlier experiment files were preserved. New scripts and results have not been committed or pushed.

## Suggested check-in explanation

“Frozen image features recover some monthly environmental information across lakes: ridge reduces pooled error by 9.1%. We have now implemented the image–climate shared-Z teacher, image-only student, reliability weighting and curriculum. Curriculum improves the neural baseline modestly, but ridge remains strongest and results vary by seed. These heatmaps are RGB-derived pseudo-labels shown for context, so we are not claiming segmentation improvement.”

## Folder layout

Active scripts and the runner live in `d3motr1x/scripts/`. All current figures, tables, reports and experiment metadata live directly in `d3motr1x/results/`; model checkpoints remain in `results/checkpoints/`. Superseded files are preserved under the corresponding `archive/` folder. The work log and future runner transcripts live in `d3motr1x/logs/`. Historical log entries retain their original dates and context.
