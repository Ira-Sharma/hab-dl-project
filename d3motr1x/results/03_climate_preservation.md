# d3motr1x / 03 — Climate latent preservation (PCA)

- Aligned image rows: **1,709**
- Unique lake-month groups: **102** across **8** lakes
- Inputs: 28 monthly climate descriptors (4 variables × 7 statistics); excludes `n_obs`.
- Procedure: unique lake-month groups; scaler and PCA trained on seven lakes, evaluated on the eighth; repeated over eight held-out lakes.
- **Important:** This measures linear descriptor reconstruction, not preserved ecological information or improved HAB prediction.

## Descriptive PCA on all groups (not test performance)
- 90% training variance: **4** components
- 95% training variance: **6** components
- 99% training variance: **9** components

## Leave-one-lake-out pooled reconstruction MSE (standardized units)

| Components | Train MSE | Unseen lake MSE |
|---:|---:|---:|
| 0 | 1.0000 | 1.6579 |
| 1 | 0.6213 | 1.3336 |
| 2 | 0.3425 | 0.9715 |
| 3 | 0.1866 | 0.4922 |
| 4 | 0.0978 | 0.2536 |
| 6 | 0.0335 | 0.0998 |
| 8 | 0.0121 | 0.0265 |
| 12 | 0.0017 | 0.0059 |
| 16 | 0.0002 | 0.0007 |
| 20 | 0.0000 | 0.0001 |
| 24 | 0.0000 | 0.0000 |
| 28 | 0.0000 | 0.0000 |

## Limitations and next step
- Weather is monthly, replicated over scenes; independent units are lake-months.
- Cumulative training variance is not a measure of biological signal preservation.
- No downstream task labels are validated. Cross-modal/image distillation remains a hypothesis.
- Use these statistics to choose a climate latent dimension, then compare against original 28 descriptors on an independently validated task.
