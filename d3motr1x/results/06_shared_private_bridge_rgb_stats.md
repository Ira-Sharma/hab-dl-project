# Experiment 06 — Shared/private RGB–climate bridge (rgb-stats)

## Data and controls
- Training lake-month groups: **71**; validation groups: **18**; test groups: **13**.
- Image PCA: 16 components; shared CCA: 3; climate PCA for CCA: 6.
- Fixed ridge alpha=10.0; all scalers, PCA, CCA, regressions trained on training lakes ONLY.
- Group-level equal weighting; many satellite images share the SAME monthly climate features.
- Private space is the residual after decoding CCA shared scores back to image-PCA space. This is an operational linear decomposition, **not identified biological factors**.
- Locked test lake was NOT EVALUATED.

## Standardized climate reconstruction error (28 descriptors)

| Split | Model | Groups | MSE | Skill vs training-climate mean |
|---|---|---:|---:|---:|
| train | climatology | 71 | 1.0000 | +0.0000 |
| train | full_image | 71 | 0.2737 | +0.7263 |
| train | cca_shared | 71 | 0.3345 | +0.6655 |
| train | image_private_residual | 71 | 0.8136 | +0.1864 |
| validation | climatology | 18 | 0.4009 | +0.0000 |
| validation | full_image | 18 | 1.1516 | -1.8729 |
| validation | cca_shared | 18 | 1.0814 | -1.6977 |
| validation | image_private_residual | 18 | 0.4412 | -0.1005 |

## Interpretation safeguards
- Positive skill means improved climate-feature reconstruction over a frozen train-mean baseline; negative skill is worse.
- CCA can produce high in-sample correlations due to small training sample size; held-out lake skill is decisive.
- Shared/private is conditional on feature extractor and linear estimation, and not a formal independence decomposition.
- We **have not** measured discordance-gated distillation, curriculum gains or bloom mapping accuracy.
- Climate summaries cannot establish scene-level biological labels. Satellite thumbnails lack calibrated bands.
- Do not select parameters by looking repeatedly at test-lake performance.