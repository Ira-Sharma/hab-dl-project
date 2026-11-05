# Experiment 10 — Cross-lake climate recoverability (rgb-stats)

- CV: 6 leave-one-training-lake-out folds; 71 unique lake-months.
- Official validation and test lakes were excluded completely.
- Every transformation and regression refit inside each training fold.
- Target: 28 weather descriptors (not bloom or toxicity labels).
- MSE averages native units of different climate variables; compare models within this setup only.
- Image PCA=8; ridge alpha=100.0; shuffled controls=100.

## Mean CV error (lower is better)

| Baseline/model | MSE |
|---|---:|
| mean | 2.15471 |
| season | 2.16899 |
| image | 2.06181 |
| image_plus_season | 2.06431 |

- Descriptive fraction of shuffled runs outperforming actual image+season: 0.069.
- Interpret this fraction as a diagnostic only, NOT a valid cross-lake permutation p-value.
- A positive result would need robust performance against both seasonal and shuffled controls across lakes.
- If there is no improvement, image-to-climate recoverability is not supported under this design.
- No claim about HAB labels, reliable multimodal distillation, or curriculum learning follows from this test.
