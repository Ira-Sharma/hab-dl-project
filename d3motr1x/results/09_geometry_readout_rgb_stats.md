# 09 — Latent geometry and transfer diagnostics (rgb_stats)

## Scope
- 71 training lake-months, 18 unseen validation lake-months.
- The locked test lake is excluded from all figures and statistics.
- Inputs are the frozen image-PCA, CCA-shared, and image-private residual arrays from Experiment 06.
- Shared/private are operational linear scores, not proven independent generative factors.

## Relative geometric shift
| Space | Median unseen-lake to training-neighbor distance / training median |
|---|---:|
| raw | 1.713× |
| private | 1.823× |
| shared | 4.337× |

## Interpretation
- Figure A shows raw image, private residual, and CCA-shared representations in their respective original coordinates.
- Figures A raw and private share the same coordinate frame. Shared CCA does not; never interpret inter-panel point movements as literal trajectories.
- Figure B compares each validation group to training neighbors while accounting for training scales and feature dimensionality.
- Figure C displays correlations between shared image scores and four observed weather means on training versus held-out validation groups.
- These are descriptive geometry/shift diagnostics, not a validated distillation model and not biological HAB mapping.
- Do not infer better unseen-lake performance solely from latent clustering or correlation.

## Output files
- `plots/09_01_latent_atlas_*.png` and `.pdf`
- `plots/09_02_shift_fingerprint_*.png` and `.pdf`
- `plots/09_03_climate_fingerprint_*.png` and `.pdf`
- `09_representation_geometry_*.csv`
