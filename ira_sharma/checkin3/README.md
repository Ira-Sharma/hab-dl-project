# BloomWatch · Check-in 3
**Ira Sharma — Deep Learning Course Project**

[Written PDF report with all eight figures](BloomWatch_Checkin3_Report.pdf) · [Code and output upload guide](CODE_UPLOAD_GUIDE.md)

## 1. Five-region data exploration

We tested whether spatial training losses improve Sentinel-2 candidate bloom segmentation in familiar and unseen lake regions. The [five-lake Kaggle dataset](https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data) contains **1,114 Sentinel-2 scenes** on a **60 m grid**, acquired during **2021–2025**. The saved audit flagged no within-region duplicate acquisition dates, grid mismatches, or catalog mismatches.

| Available data | Contents and role |
|---|---|
| Reflectance | B2, B3, B4, B5, B6, B7, B8 and B11. Models use B2, B3, B6, B7, B8 and B11. B4 and B5 are reserved for the NDCI reference. |
| Scene Classification Layer (SCL) | Ninth GeoTIFF band, used to screen water during preprocessing; not fed to the model. |
| Scene metadata | Region, acquisition date and filename; used for the audit, split assignment and weather matching. |
| Matched ERA5 summaries | Temperature, dew point, wind, surface pressure and precipitation. Available for future experiments; the reported models use imagery only. |

Whole scenes were split before patch sampling. The familiar-region test uses new dates in regions seen in training. The unseen-region test uses 2025 imagery from regions excluded from both training and validation.

| Study region | Available | Train (2021–23) | Validation (2024) | Familiar test (2025) | Unseen test (2025) |
|---|---:|---:|---:|---:|---:|
| Clear Lake | 453 | 260 | 90 | 103 | — |
| Northern Okeechobee | 313 | 192 | 49 | 72 | — |
| Northern Taihu | 127 | 69 | 23 | 35 | — |
| Dianchi | 115 | — | — | — | 21 |
| Western Erie | 106 | — | — | — | 25 |
| **Total** | **1,114** | **521** | **162** | **210** | **46** |

The 175 pre-2025 scenes from Dianchi and western Erie were excluded, leaving **939 experimental scenes**. Clear Lake has over four times as many available observations as western Erie; scene counts are not bloom counts. See Figure 1 in the PDF for coverage by region and year.

## 2. Preprocessing and reference masks

1. Inspect matching RGB and SCL views.
2. Exclude missing data, keep SCL class 6 (water), and require positive B4 and B5 values.
3. Keep a water pixel only if its four immediate neighbors also pass the checks. This removes a one-pixel strip around the valid mask and can exclude mixed shoreline pixels.
4. Compute **NDCI = (B5 − B4) / (B5 + B4)**. On usable water, NDCI ≥ 0.40 is proxy positive and NDCI < 0.40 is proxy negative. Other pixels are ignored.

The saved mask codes are **0 = ignored**, **1 = other usable water**, and **2 = candidate bloom**. These are satellite-derived proxy labels, not field confirmations. Figure 2 shows RGB, SCL, NDCI and the reference mask for the same Clear Lake acquisition.

Only **3.0%** of usable training pixels were positive (1,500,389 of 49,764,013). **352 of 521 scenes** had less than 1% candidate coverage, including **63** with none. Figure 3 shows coverage through time and example crop windows.

## 3. Sampling and baseline selection

Training used **192 × 192** patches. Uniform sampling anchors a crop on any usable-water pixel. Candidate-centered sampling chooses a candidate anchor with probability **0.50** when positives exist and otherwise uses the uniform rule. The 50% setting controls anchor choice, not the fraction of positive pixels in a crop. Evaluation uses full scenes.

| Model | Sampler | Validation AP | Validation IoU at 0.50 |
|---|---|---:|---:|
| **U-Net** | **Candidate-centered** | **0.515** | 0.296 |
| Compact DeepLab | Candidate-centered | 0.486 | 0.204 |
| Compact DeepLab | Uniform | 0.477 | 0.263 |
| U-Net | Uniform | 0.450 | **0.303** |

We selected each checkpoint by 2024 validation AP and chose candidate-centered U-Net as the common baseline. It had the highest AP; uniform U-Net had slightly higher overlap at 0.50. See Figure 4.

## 4. Spatial hypotheses

**H1 — Do the labels cluster?** We compared observed horizontal and vertical neighbor disagreement with its expected value after shuffling labels over usable water while keeping the positive count fixed. All 163 training scenes with 1–99% candidate coverage showed less disagreement than expected under shuffling.

| Region | Eligible scenes | Median disagreement reduction |
|---|---:|---:|
| Clear Lake | 136 | 81.7% |
| Northern Okeechobee | 17 | 74.2% |
| Northern Taihu | 10 | 66.2% |

Figure 5 shows how identical positive counts can produce different spatial patterns.

**Baseline:** $L_0 = \mathrm{BCE}_{\mathrm{masked}} + L_{\mathrm{Dice}}$.

**H2 (plain):** $L_{\mathrm{H2}} = L_0 + \lambda\,\mathrm{mean}_{(i,j)\in E}|p_i-p_j|$.

**H3 (edge-aware):** $L_{\mathrm{H3}} = L_0 + \lambda\,\frac{\sum_{(i,j)\in E}w_{ij}|p_i-p_j|}{\sum_{(i,j)\in E}w_{ij}}$, where $w_{ij}=\exp(-d_{ij}^2/(2\sigma^2))$.

Here $E$ is the set of usable horizontal and vertical neighbor pairs; $p_i,p_j$ are predicted scores; $d_{ij}$ is the reflectance distance across the six model bands; and $\sigma$ is estimated from training data. Both losses used $\lambda=1$. H3 gives less weight to sharp spectral changes.

## 5. Results

AP measures how well scores rank candidate pixels across cutoffs. IoU measures predicted area overlap with the reference. Boundary F1 measures outline agreement within one pixel. IoU and Boundary F1 use a **model-score cutoff of 0.50**, separate from the **0.40 NDCI cutoff** used to create the reference.

In the original seed 42 run, H2 improved Dianchi IoU from **0.414 to 0.491**, and H3 improved northern Taihu Boundary F1 from **0.216 to 0.301**. In western Erie, H2 improved Boundary F1 from **0.195 to 0.240** while IoU fell slightly. Figure 6 compares all three models across the five regions.

For seeds **7, 21 and 42**, we subtracted the baseline score for the same seed, then averaged the differences. Test-group scores weight each region equally. Values are percentage-point changes.

| 2025 test group | Metric | H2 − baseline | H3 − baseline |
|---|---|---:|---:|
| Familiar regions | AP | −2.70 | −2.22 |
| Familiar regions | IoU | −0.66 | −0.77 |
| Familiar regions | Boundary F1 | −0.93 | −0.07 |
| Unseen regions | AP | −5.33 | −2.98 |
| Unseen regions | IoU | +0.10 | **+2.46** |
| Unseen regions | Boundary F1 | +1.11 | +1.74 |

H3 improved Dianchi IoU in all three runs: **+10.45, +4.21 and +1.75 points**. Western Erie was mixed. H3 improved overlap at 0.50 in all three runs on the unseen-region mean while lowering mean AP across cutoffs. The PDF places the mean-change bars and per-seed H3 diamond plot side by side (Figures 7–8).

![Mean IoU changes for H2 (orange) and H3 (green)](figures/mean_iou_change.png)

*Figure 7. Mean IoU change across three matched seeds. A positive value indicates improvement over the matched baseline.*

![H3 IoU change by seed, with diamonds marking means](figures/h3_iou_by_seed.png)

*Figure 8. Colored dots show individual seeds; diamonds show the means. The dotted line marks no change.*

## 6. Conclusions and next steps

The clearest repeatable gain was H3's Dianchi overlap. H2's mean unseen-region IoU gain was near zero, and neither loss improved mean IoU on the familiar 2025 regions. The study measures agreement with the NDCI proxy, only two regions were geographically held out, and excluded water pixels do not influence the metrics.

1. Compare weaker H2 and H3 penalty weights with the baseline and the current weight of 1.
2. Check prediction-cutoff sensitivity on 2024 validation and select a rule before evaluating on independent test data.
3. Compare imagery alone with imagery plus ERA5 summaries, keeping splits and reference labels fixed.

**Provenance:** `image_audit.csv`, `05_candidate_masks_by_date.csv`, `06_scene_splits.csv`, `10_architecture_comparison.csv`, `all-five-lakes-physics.ipynb`, `28_three_seed_summary.csv`, and `32_2025_iou_by_split_and_region.csv`.
