# Methods

## Data and reference eligibility

The five study regions are Clear Lake (453 scenes), Dianchi (115), northern Lake Okeechobee (313), northern Taihu (127) and western Lake Erie (106). The common raster has nine stored bands. Model input positions are one-based (1, 2, 5, 6, 7, 8), corresponding to B2, B3, B6, B7, B8 and B11.

Eligible water requires SCL = 6, nonzero SCL, no 65535 nodata in any stored band, and positive B4 and B5. A one-pixel four-neighbour erosion excludes water edges; outside-raster pixels count as non-water. NDCI = (B5 − B4)/(B5 + B4); the main reference is NDCI ≥ 0.10. Ignored pixels never become negative training examples. Earlier dense 0.40 results are archival; subsequent ablations focus on 0.10.

## Frozen whole-scene splits

| Lake | Per-lake train / validation / test | Yearwise train / validation / test |
|---|---|---|
| Clear Lake | 320 / 68 / 65 | 260 / 90 / 103 |
| Dianchi | 82 / 18 / 15 | 74 / 20 / 21 |
| N. Okeechobee | 221 / 45 / 47 | 192 / 49 / 72 |
| N. Taihu | 89 / 20 / 18 | 69 / 23 / 35 |
| Western Erie | 75 / 16 / 15 | 62 / 19 / 25 |

Per-lake uses the saved calendar-month-grouped scene assignment within each lake. Yearwise trains on 2021–2023, validates on 2024 and tests on 2025. LOLO trains on four source lakes in 2021–2023, validates on those source lakes in 2024 and tests on the excluded lake in 2025. LOLO therefore combines geographic and temporal shift. No excluded-lake imagery contributes to training normalization, the spatial loss or validation in the reported LOLO experiment.

## Training-only preprocessing

Reflectance is divided by 10,000. Per-band means and standard deviations use up to 1,024 eligible training-water pixels per scene with normalization seed 42. Standardized inputs are clipped to [−8, 8]; nodata handling follows the saved implementation. The H3 scale is the median positive neighbouring spectral distance sampled from source training imagery only. No validation/test targets influence these estimates.

## Model and optimization

The network uses a ResNet-18 encoder and a U-Net decoder with skip concatenation, convolution and GroupNorm. Pretrained blue/green filters initialize the B2/B3 stem channels; the other four stem channels start at zero. Seed-specific initial states and training crop streams are matched across arms. The main budget is 16 epochs, eight 32 × 32 crops per training scene per epoch, batch size 32, AdamW at 3e-4. The earliest checkpoint attaining the maximum validation macro-F1 is selected. Full-scene inference uses a fixed probability threshold of 0.50.

## Losses

For retained labelled pixels M, the data term is masked BCE, optionally plus soft Dice loss:

`BCE(logits[M], y[M]) + 1 − (2 Σ p[M]y[M] + 1)/(Σ p[M] + Σ y[M] + 1)`.

H2 adds the mean absolute probability difference across horizontal/vertical neighbour pairs whose two pixels are usable. H3 weights each difference by `exp(−mean_channels((x_i−x_j)^2)/(2 sigma^2))` and divides by the sum of valid weights, clamped below at 1e-8. Total loss is the data term plus lambda times the spatial penalty. Baseline uses lambda = 0.

These are Ising/Potts-inspired spatial priors with discrete total-variation implementations. They do not enforce an advection–diffusion equation, nutrient dynamics, mass conservation or a measured thermodynamic temperature.

## Validation-selected configuration stages

Base loss is selected separately for each split/arm using equal-weight mean validation macro-F1 across lakes. The selected family is BCE+Dice for per-lake/yearwise and BCE for LOLO. The dense weight sweep considers 0, 0.1, 0.3, 1 and 3; lambda 0 is a shared baseline. Dense selections are per-lake H2/H3 = 0.3/0.1, yearwise = 0.3/0.3 and LOLO = 0.1/3.

A later validation screen selected the sparse condition and different weights: per-lake = 0.3/1 and yearwise = 1/1. Sparse LOLO transfers 0.1/3 from dense selection and remains exploratory. These stages must not be conflated; the transferred LOLO values are not established sparse optima.

## Sparse-label experiment

For each training scene, a filename-dependent random stream fixes the retained annotation mask. The 0.1% condition keeps approximately 0.001 of usable water labels, forcing at least one retained pixel per scene. Fractions are nested. The mask is fixed across methods and initialization seeds. Sparse crop centres are anchored on retained labels. The supervised data loss sees retained labels only; the spatial penalty sees all eligible water pairs within sampled training crops. Validation and test retain dense proxy labels.

The matched main comparisons use eight seeds: 1, 2, 3, 4, 5, 6, 8 and 9. Sparse LOLO includes five lakes × three arms × seed 1 = 15 runs. Two unmatched seed-2 records are preserved separately and excluded from balanced means.

## Metrics, uncertainty and statistical scope

Within a lake/run, full-scene TN/FP/FN/TP counts are pooled over usable pixels. Macro-F1 is the mean of the positive and negative class F1; bloom IoU is TP/(TP+FP+FN). Lake-level scores then receive equal weight, with seeds averaged within each lake. Boundary F1 uses a one-pixel four-neighbour tolerance and averages defined scenes. Extra flagged percentage is 100 FP / usable pixels.

Recorded confirmation statistics use their frozen comparison families. Primary pair-level sign-flip tests, seed-block sensitivity analyses and repeat-execution summaries answer different questions. Their reported results remain separate; correction families are not reduced after observing which jobs finished. The original sparse confidence intervals resample seeds then scenes within each lake; training-length intervals resample seeds. An eight-seed average is not a guarantee of robustness under repeated GPU execution.

Qualitative maps use matched scenes across arms. Their saved selection rules are documented in `figures/presentation/map_sources.json`; they do not constitute unbiased estimates of aggregate performance.
