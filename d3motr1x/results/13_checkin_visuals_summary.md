# Check-in evidence

ResNet18 ridge pooled error reduction vs mean: 9.06%.
D curriculum vs A supervised equal-lake MSE reduction: +4.65%; wins: 5/6.
Seed sensitivity: D improves over A in 4/5 seeds; reduction range -4.71% to +9.61%.
Shared-Z alone and reliability weighting do not establish an improvement. Ridge remains the strongest evaluated model.

## Reproducible protocol
- Six leave-one-training-lake-out folds, 71 lake-months, 28 monthly climate summaries.
- Frozen cached ResNet18; fit image scaling, PCA (8), target scaling inside outer fold.
- A: supervised image encoder/decoder. B: same student plus uniform shared-Z feature distillation.
- Teacher: image and climate encoders, common 4D Z and decoder, reconstruction plus alignment.
- Teacher sees climate only on training groups. No held-out climate enters student predictions.
- C: B plus sample weights from fully nested inner lake-OOF ridge image-to-climate errors.
- Reliability means training sample predictability, not calibrated confidence or OOF neural teacher accuracy.
- D: C plus high-reliability-first curriculum, 35% to 100% in first half of epochs.
- D has the same gradient-step budget but fewer early sample exposures; its effect includes both ordering and exposure.
- Fixed settings; no early stopping, tuning or selection using held-out lakes. Five common seeds.
- Seeds are optimization repetitions, not five independent datasets; six lakes limit inference.
- Climate descriptors are correlated. No 28-independent-target or causal interpretation.
- Existing feature cache includes other splits; only training rows enter this experiment. No test image opened.

## Score interpretation
- MSE averages squared residuals after standardizing each descriptor on that outer training fold.
- Pooled-month and equal-lake raw standardized MSE are in 14_summary.csv.
- Figure bars average per-lake ratios to the climate mean, so differ from pooled percentage change.
- Figure 2 uses outcome-stratified examples, not a random or representative sample.
- Within each selected group, prefer >=80% nonwhite/nonblack image coverage, then lowest reported cloud; fallback is maximum coverage. Coverage is a display heuristic, not a water mask.
- RGB-derived heatmaps are pseudo-targets without physical concentration units; no HAB/segmentation claim.

## Artifacts
- Exactly two figure designs, each exported as 300-dpi PNG and vector-text PDF.
- 14_predictions.csv: per-target native predictions/truth plus group errors for every seed.
- 14_fold_audit.json, 14_reliability.csv, 14_run.json and checkpoints provide the audit trail.

## Model scores (seed-averaged errors)

Unnamed: 0  pooled_month_MSE  equal_lake_MSE
  err_mean          2.154709        3.440728
 err_ridge          1.959451        3.215897
     err_A          2.389718        3.438670
     err_B          2.380782        3.452442
     err_C          2.454257        3.511911
     err_D          2.156337        3.278697
