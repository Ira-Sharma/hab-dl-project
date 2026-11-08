# Experiment 27–29: Taihu Lake-Only Baseline

## Objective

Test whether multispectral lake-interior imagery predicts a satellite chlorophyll reference, and whether shared/private representation learning, reliability-weighted distillation and curriculum improve an image-only neural student.

## Data and Evaluation

Training uses 2021–2023 (10,714 cell-month samples across 13 months). Evaluation uses 2024 (4,916 samples across five months). Samples are approximately 1 km cells, strictly drawn from water pixels inside a HydroLAKES shoreline with island holes excluded. All methods share the same samples and split. No random pixel split was used.

The target is a monthly CHL_NN satellite retrieval in log10 µg/L. Exact duplicate rows were removed; conflicting scene-coordinate groups were excluded rather than averaged. High-glint observations were excluded. Targets require at least two dates and four distinct positions per month-cell. Monthly spectral composites are not exact overpass matches.

ERA5 monthly temperature, precipitation, wind, shortwave radiation and surface pressure come from an explicitly specified ERA5 request via Open-Meteo. Climate is available to the teacher and auxiliary training branch; student predictions use S2 features only. Scaling and leave-year-out teacher confidence use training years only. Hyperparameters were fixed before evaluation; there is no early stopping or search on 2024.

The combined archive parquet was loaded and then filtered to development years; 2025 reference distributions had previously been inventoried during EDA. No 2025 reference row enters fitting or scoring, no 2025 image pixels are opened, and Clear Lake test data are not used. This is a development comparison, not a final test result.

## Results

| Method | Equal-month log10 MSE | Log10 MAE | MAE (µg/L) |
|---|---:|---:|---:|
| Spectral ridge | 0.02243 | 0.10452 | 2.964 |
| Curriculum student | 0.02462 | 0.10638 | 3.061 |
| Reliable distillation | 0.02536 | 0.10720 | 3.084 |
| Supervised student | 0.02556 | 0.10792 | 3.115 |
| Shared/private student | 0.02588 | 0.10843 | 3.139 |
| Image + climate teacher | 0.02832 | 0.11558 | 3.441 |
| NDCI ridge | 0.03064 | 0.13134 | 3.683 |
| Location + season | 0.03488 | 0.13870 | 3.920 |
| Training mean | 0.03918 | 0.14930 | 4.238 |
| Seasonal mean | 0.04492 | 0.15671 | 4.536 |
| Climate only | 0.04913 | 0.16179 | 4.723 |

Spectral ridge reduces log-MSE by 42.75% versus the training-mean predictor. The curriculum student reduces log-MSE by 3.66% versus the supervised neural student, with gains in 4/5 seeds and 4/5 evaluation months. It remains 9.78% worse than spectral ridge. Decomposition alone does not improve this comparison; the image+climate ridge teacher also underperforms image-only ridge.

The exploratory paired-month bootstrap interval for the curriculum gain is 0.92% to 6.61%. With only five dependent months, this is descriptive and cannot establish robust statistical significance or unseen-lake generalization. Seed variation is not independent dataset replication.

## Interpretation and Limits

The spectral baseline demonstrates usable cross-sensor chlorophyll-reference signal on this selected Taihu temporal cohort. The full neural pipeline gives a modest gain over its matched neural baseline, but does not outperform the simple spectral model. This supports further component testing, not confirmation of the complete hypothesis.

Satellite retrievals are not independent field chlorophyll measurements, toxin measurements, or bloom-presence labels. There is no validated detection threshold and no segmentation evaluation. The retrieval and S2 composites sample different dates within each month. Unequal coverage and quality filtering select a restricted cohort. Only 13 independent training months remain; climate effects can be confounded with seasonal/year conditions. Raw source WQSF and SCL layers are not retained in these derived tables/composites, so their original cloud and shadow screening cannot be independently re-audited here. Reliable versus uniform distillation has not been isolated in this first comparison. GAN augmentation was not run.

## Verification

Recomputed metrics from saved predictions; checked unique cell-month keys, disjoint month splits, identical evaluation cohorts, finite outputs and exclusion of 2025 from model samples. Read all nine TIFF band descriptions explicitly: B2, B3, B4, B5, B6, B7, B8, B11 and NDCI. The ninth band is not a scene-classification layer.

## Next Steps

1. Retain spectral ridge as the performance baseline.
2. Add independent field-matched chlorophyll labels and a second-lake evaluation with compatible sensors and quality controls.
3. Isolate uniform versus reliability-weighted distillation and add climate-shuffle controls before attributing any gain to privileged climate.
4. Freeze the final model and protocol before any reserved-year or Clear Lake test evaluation. Do not add GAN complexity until simpler components show repeatable benefit.

## Artifacts

Scripts 27–29; protocol and training configuration; dataset audit; month-level sample counts; training confidence; per-seed model checkpoints; saved evaluation predictions; monthly and seed metrics; verification JSON; exactly two figures, each in PNG and PDF.

## Sources

- HydroLAKES boundary mirror: https://services5.arcgis.com/caWDr9qv9f34KIAZ/ArcGIS/rest/services/HydroLAKES_Polygons/FeatureServer/0 (Hylak_id 148).
- HydroLAKES documentation: https://www.hydrosheds.org/products/hydrolakes
- ERA5 request and units are retained in Data/reference/taihu/taihu_era5_source.json; documentation: https://open-meteo.com/en/docs/historical-weather-api
- Satellite retrieval/filtering provenance: supplied DL.zip / DL/hab_data_pull.py (inspected, not executed).
