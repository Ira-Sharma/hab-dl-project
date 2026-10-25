# d3motr1x / 02 — Monthly climate reuse and split stress test

**Status:** Completed metadata-based split diagnostic; no model training.

## Dataset

- Complete image–climate observations: **1,709**
- Lakes with climate: **8**
- Unique lake × year × month groups: **102**
- Images per climate vector: median **15**, maximum **76**
- Each image within one lake-month shares the same 28-feature climate summary.

## Diagnostic: test observations repeating train climate

| Split | Train images | Test images | Same lake-month seen in training | Identical 28-feature vector in training |
|---|---:|---:|---:|---:|
| random image 80/20 | 1367 | 342 | 100.00% | 100.00% |
| lake-month disjoint ~80/20 | 1361 | 348 | 0.00% | 0.00% |
| unseen lake: clear | 1365 | 344 | 0.00% | 0.00% |

## Provisional geographic split (for subsequent experiments)

- **Train**: 1,191 images, 6 lakes — chaohu, dianchi, salton, taihu, utah, winnipeg
- **Validation**: 174 images, 1 lakes — okeechobee
- **Test**: 344 images, 1 lakes — clear

## Interpretation

- A naïve image-level random split gives **100.00%** exact climate-vector reuse across train/test. This is **not** a model accuracy score.
- Lake-month splitting removes repeated weather vectors; lake-separated validation/test evaluates transfer to unseen locations.
- Train/validation/test never share a lake in the provisional geographic split; verify location conflicts before finalizing.
- A small number of independent climate groups limits statistical confidence. Multiple images in one group are not independent climate observations.
- No images were loaded and no HAB outcome labels were evaluated; this experiment makes no biological or predictive-performance claim.

## Experimental next step

Pretrain image encoder → freeze/compare representations → add climate teacher → compare standard distillation, discordance-gated distillation, and gated curriculum. Fit scalers/encoders only to training lakes. Validate supervision independently before claiming HAB gains.

## Files

- `02_split_leakage_metrics.csv`: quantitative diagnostic
- `02_lake_split_manifest.csv`: locked 6/1/1 split
- `02_lolo_summary.csv`: leave-one-lake-out fold sizes
