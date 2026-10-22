# d3motr1x / 01 — Cross-modal alignment

## Objective

Create **one row per consolidated satellite RGB image**, join its derived heatmap and the
**same lake × year × month** climate vector, and explicitly mark weak label provenance.
All existing source files remain untouched.

## Quantities

- RGB entries in heatmap catalog: **2,811**
- Rows in master manifest: **2,811**
- Physical RGB + heatmap pairs: **2,811**
- Fully aligned image + heatmap + 28-feature climate rows: **1,709**
- Distinct aligned lake × year × month groups: **102**
- Largest number of image rows sharing one monthly climate vector: **76**
- Climate source records: **1,152**
- Climate source duplicated site/month/variable rows: **0**
- Climate invalid rows: **0**
- Physical RGB files absent from heatmap catalog: **0**
- Physical heatmaps absent from heatmap catalog: **0**
- Issue flags (can be multiple per image): **2,598**

## Join definitions

- Visual pairing: `Source_Raw_Image` / `Filename` in the consolidated heatmap catalog.
- Site: verified satellite catalog, then original image catalog, filename prefix, derived catalogs.
- Date: verified satellite catalog, original image catalog, filename date, derived catalogs.
- Climate: **one monthly table per explicit lake coordinate**, with four variables × seven summary statistics.
- Scene-specific weather is **not** claimed. All scenes in the same lake/month share covariates.
- The main HAEDAT CSV assigns **regional historical event** metadata, not independently verified image labels.
- RGB-based heatmaps are deterministic **pseudo-targets**, not independently measured chlorophyll/toxins.
- When site/date sources conflict, the discrepancy is preserved in `01_alignment_issues.csv`.

### Climate join status

| Status | Images |
|---|---:|
| complete_28 | 1,709 |
| no_climate_site | 1,102 |

### Images by site

| Site | Images |
|---|---:|
| Lake Erie | 359 |
| Clear Lake | 344 |
| Baltic Sea | 341 |
| Salton Sea | 300 |
| Green Bay | 283 |
| Lake Chaohu | 274 |
| Utah Lake | 217 |
| Lake Taihu | 186 |
| Lake Okeechobee | 174 |
| Lake Winnipeg | 143 |
| Lake Maracaibo | 119 |
| Lake Dianchi | 71 |

### Fully aligned images by site

| Site | Aligned images |
|---|---:|
| Clear Lake | 344 |
| Salton Sea | 300 |
| Lake Chaohu | 274 |
| Utah Lake | 217 |
| Lake Taihu | 186 |
| Lake Okeechobee | 174 |
| Lake Winnipeg | 143 |
| Lake Dianchi | 71 |

### All image years

| Year | Images |
|---|---:|
| 2024 | 1,057 |
| 2023 | 925 |
| 2022 | 808 |
| 2021 | 21 |

### Fully aligned image years

| Year | Aligned images |
|---|---:|
| 2024 | 669 |
| 2023 | 567 |
| 2022 | 473 |

### Site provenance

| Source | Images |
|---|---:|
| verified_stac_catalog | 2,378 |
| original_image_catalog | 433 |

### Integrity flags

| Flag | Occurrences |
|---|---:|
| location_conflict | 1,496 |
| no_climate_site | 1,102 |

## Experimental eligibility

- **Available now:** image reconstruction, representation stability, cross-modal information analysis.
- **Not yet validated:** independent HAB presence, severity, species or toxin labels.
- **Do not** split individual patches or images randomly when testing geographic generalization.
- **Do not** use climate-disagreement as evidence of physical causality without proper time resolution.

## Outputs

- `01_multimodal_manifest.csv` — all image samples and 28 climate features.
- `01_alignment_issues.csv` — conflicting metadata / unmatched files / join problems.
- `01_alignment_summary.md` — this report.

## Next-session decision

Review flagged location/date conflicts and lock a **lake-separated split** before fitting
any decomposition, teacher, or student model. Supervised HAB evaluation still requires genuine labels.
