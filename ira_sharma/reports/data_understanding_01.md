# Data understanding 01 — repository audit

**Audit date:** 2026-10-23  
**Scope:** checked-in data inventory, Maan's reconnaissance/alignment EDA, and the scripts that generate heatmaps, HAEDAT metadata, and climate features. This review is read-only; it does not alter shared data.

## Executive finding

The repository has a useful multi-site collection of Sentinel-2-linked RGB thumbnails, but it does **not yet contain independent pixel-level HAB labels or calibrated multispectral image stacks**. The PNG “algae heatmaps” are computed from the paired RGB image, normalized separately for each image, and rendered with a color palette. They are derived visual proxies, not measured chlorophyll maps or ground-truth bloom masks.

That makes the present collection suitable for data-quality work, image reconstruction, representation learning, or a clearly labeled RGB-to-derived-index demonstration. It is not sufficient by itself to claim improved HAB segmentation, bloom severity estimation, or toxin prediction. The earlier SIT-FUSE/MODIS pilot remains a more defensible place to test spatial regularization because it has categorical daily HAB maps; it is a separate dataset and should not be mixed into this image collection without an explicit cross-sensor protocol.

## What is in the repository

| Asset | What it contains | What it can support now | Main limitation |
|---|---|---|---|
| `combined_raw_images/` | 2,811 paired 343×343 RGB JPEGs in the consolidated dataset | RGB representation, reconstruction, image-level study | JPEG/thumbnail imagery, no band cube or georeferenced pixel reflectance in the repository |
| `massive_hab_satellite_dataset/` | 2,811 PNG heatmaps paired by filename | Derived-index reproduction / proxy target analysis | Generated from the RGB input itself; not independent HAB labels |
| `verified_raw_images_2022_2024/` | 2,413 source RGB images and a source catalog with dates, locations, cloud cover, and thumbnail URLs | Provenance and scene selection after reconciliation | Catalog covers 2021–2024 (21 images are 2021); URL paths point to `thumbnail.jpg`, not a multispectral band stack |
| `haedat_raw.csv` | 14,111 historical event records | Event-level weak supervision after date, location, taxonomy, and distance validation | Not pixel masks; record coverage and reporting are uneven |
| `haedat_mapped_satellite_dataset.csv` | Metadata attached to 5,622 RGB/heatmap rows | Provenance clues only | Many fields are assigned by hotspot/profile; copied metadata is not per-image confirmation |
| `supplemental_inland_climate_2022_2024.csv` | 1,152 monthly rows: 8 sites × 36 months × 4 variables | Coarse monthly covariates for supported inland sites | Not scene-specific; 1,102 images have no climate join; source/model and variable names need verification |
| ICOADS folder | Raw archives are excluded from Git; the checked-in inland CSV is present | Possible later marine covariates if a specific subset is acquired and documented | No usable raw ICOADS time series is currently tracked in the repo |
| SIT-FUSE pilot from prior work | Aqua MODIS reflectance plus daily K. brevis map codes, separate from the 2,811 RGB collection | Independent-mask spatial-structure and Potts/Ising pilot | Different sensor, region, organism, grid and years; report separately |

The image counts and 1,709-row complete climate alignment are from the existing [reconnaissance](https://github.com/Ira-Sharma/hab-dl-project/blob/main/d3motr1x/results/00_dataset_map.md) and [alignment report](https://github.com/Ira-Sharma/hab-dl-project/blob/main/d3motr1x/results/01_alignment_summary.md). The repository also contains paper and project-document files; their claims should be checked against the actual scripts and metadata before being treated as validated facts.

## Review of Maan's EDA

### What it does well

- `00_data_recon.py` inventories the two data roots, file types, image dimensions, CSV schemas, and filename-matched RGB/heatmap pairs without modifying source files.
- `01_cross_modal_alignment.py` creates one row per image, makes the lake/month climate join explicit, and preserves metadata conflicts rather than silently overwriting them.
- The alignment report correctly warns that the heatmap is an RGB-derived pseudo-target, HAEDAT is regional historical evidence, climate is monthly, and random image splits are unsafe.
- The EDA reports 2,811 filename-matched RGB/heatmap pairs, 1,709 rows with all 28 climate features, 102 lake×month groups, and up to 76 images sharing one monthly climate vector.
- It reports 12 represented locations: Lake Erie (359), Clear Lake (344), Baltic Sea (341), Salton Sea (300), Green Bay (283), Lake Chaohu (274), Utah Lake (217), Lake Taihu (186), Lake Okeechobee (174), Lake Winnipeg (143), Lake Maracaibo (119), and Lake Dianchi (71).

### Additional issues found in source-code review

1. **Heatmap target leakage / circular supervision.** `scripts/generate_heatmaps_and_consolidate.py` computes `(2G−R−B)/(2G+R+B)` from each RGB input, rescales the 5th–98th percentiles separately within that image, then applies Turbo. A model trained RGB→this heatmap is learning a deterministic transform of its input, not independently observed algal abundance. Per-image normalization also removes cross-scene comparability of heatmap color/intensity.
2. **“ERA5” is not established by the scraper.** `scripts/scrape_era5_climate.py` calls the Open-Meteo Historical Weather API without selecting a model. Its API docs say post-2017 defaults use newer weather models unless ERA5/ERA5-Land is selected. The downloaded response metadata/model is not saved, so the table should be called Open-Meteo historical monthly summaries until provenance is repaired. See [Open-Meteo historical API docs](https://open-meteo.com/en/docs/historical-weather-api).
3. **Pressure variable name is misleading.** The scraper requests `surface_pressure`, then renames it `sea_level_pressure`. Keep it as surface pressure or explicitly request sea-level pressure and document units.
4. **Climate is highly repeated context.** The 28 climate features are four variables × seven monthly statistics, repeated for every image in the same lake/month (up to 76 rows). This creates pseudoreplication; split by site and date/month groups and report effective group counts, not only image counts.
5. **Metadata conflicts are material.** The EDA has 748 unique images with location conflicts (1,496 issue rows because a sample may have multiple flags); 1,102 images have no climate site match. Resolve provenance at the sample level before using location as input or assigning splits.
6. **HAEDAT mapping is not scene-level confirmation.** `scripts/update_haedat_mapped_csv.py` selects the nearest event to a fixed hotspot coordinate within 250 km; if none is nearby, it assigns a regional profile. It uses the nearest spatial record without requiring an event date match. The generated labels/species/toxins therefore cannot be interpreted as image-time ground truth.
7. **Docs/catalogs disagree.** The root README claims 100% climate synchronization and a different Lake Erie count; the EDA finds only 1,709/2,811 complete climate alignments and 359 Lake Erie images. The manifest has 21 images from 2021 despite its 2022–2024 naming. Use the row-level manifest after resolving conflicts as the source of truth.

The Sentinel-2 mission does provide calibrated multispectral bands at 10, 20, and 60 m, but that information is not present in these RGB JPEGs. A future spectral track needs the actual L2A band assets and their masks/metadata, not the RGB thumbnail. See [Copernicus Sentinel-2 product documentation](https://documentation.dataspace.copernicus.eu/Data/Sentinel2.html).

## Fit to the group problem

The shared question is about uncertainty-aware, transferable HAB mapping from incomplete satellite and environmental evidence. Current repository assets are a starting point for the **image and provenance pipeline**, but each group track has different label needs:

- **Diffusion + uncertainty (undergraduates):** can explore reconstruction or conditional generation on RGB and its derived index. For an uncertainty claim about real bloom maps, first obtain independent labels; otherwise uncertainty is only about the proxy transform.
- **Curriculum learning + progressive evidence (Alankar):** can stage learning from image-only/proxy evidence to validated event or spectral evidence, but only after target provenance and lake/date splits are frozen.
- **Physics-guided spatial structure + robustness (Ira):** needs independent spatial masks to test whether bloom boundaries are coherent and whether a Potts/Ising prior helps. The current generated heatmaps would make that test circular. Use SIT-FUSE as the pilot benchmark or acquire validated masks for one lake/sensor. Compare baseline, normalized binary Ising/Potts, edge-aware Potts, and TV/CRF with pixel and boundary metrics; tune regularization on validation only. Keep adversarial perturbations as a stretch after the spatial prior is validated.

## Recommended next steps

1. Freeze this inventory and correct the README claims after team agreement; do not rename or delete source assets yet.
2. Reconcile the 748 conflicted samples using the original STAC item IDs / tile IDs and retain a provenance column for every chosen value.
3. Identify which RGBs are duplicate/overlapping Sentinel tiles and group them by acquisition date, tile, and lake for leakage-safe splits.
4. Decide the course target: (a) weakly supervised image-level event detection with strict HAEDAT date/location windows, or (b) pixel segmentation on a dataset with independent masks. Do not treat derived heatmaps as truth.
5. For any spectral/NDCI work, retrieve Sentinel-2 L2A reflectance assets, cloud masks and water masks. Compute NDCI from calibrated red-edge/red reflectance, not RGB.
6. Rebuild environmental covariates with an explicit model (ERA5/ERA5-Land) and scene-relative temporal windows; save units, API parameters, timestamps and source metadata. Avoid treating monthly feature repeats as independent.
7. After target and data scope are settled, make the first reproducible split, baseline, and then controlled spatial-loss comparison.

## Files reviewed

- `d3motr1x/scripts/00_data_recon.py`
- `d3motr1x/scripts/01_cross_modal_alignment.py`
- `d3motr1x/results/00_dataset_map.md`
- `d3motr1x/results/01_alignment_summary.md`
- `d3motr1x/results/01_alignment_issues.csv`
- `d3motr1x/results/01_multimodal_manifest.csv`
- `d3motr1x/logs/Experiment_Log.md`
- `scripts/generate_heatmaps_and_consolidate.py`
- `scripts/update_haedat_mapped_csv.py`
- `scripts/scrape_era5_climate.py`
- `README.md`

This is a data-readiness audit, not a claim that all records or satellite source assets were independently re-downloaded and validated.
