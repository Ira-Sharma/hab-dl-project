# Clear Lake multimodal dataset, 2021–2025

Prepared by Ira Sharma for the group DL project. This folder contains the data-only downloader and instructions. Images and measurement tables are distributed separately through Google Drive.

## Download the shared data

**[Download the Clear Lake ZIP from Google Drive](https://drive.google.com/file/d/1h1xtTTYZyfA8j2HhaGDe0zX1uXRD58wp/view?usp=sharing)**

The archive is approximately 2.7 GB. Download and extract it once. The owner has enabled access for anyone with the link. Access and ZIP contents should be checked after download; this repository does not host or automatically download the archive.

Expected extracted package:

- `images/`: **60 GeoTIFFs**, one selected acquisition per month, January 2021–December 2025.
- `tables/image_context_60_dates.csv`: the main image/context table, including weather summaries and field-measurement availability counts.
- `tables/clear_lake_wqp_samples.csv`: original downloaded field records.
- `tables/field_samples_with_coordinates.csv`: original records with separate parsed values, coordinate information and checking columns.
- `tables/field_image_date_candidates.csv`: possible image/field date matches, not validated pixel-level pairs.
- `tables/field_parameters_and_units.csv`: field parameters, original units and record counts.
- `metadata/clear_lake_2021_2025_exports.json`: selected dates, filenames, scene identifiers, screening scores and export task IDs.
- `metadata/completion_report.json` and `metadata/errors.json`: retrieval coverage and errors.
- A copy of `ClearLake_pipeline.py` may also be included. Use the data-only version in this repository for current instructions.

Keep the extracted package outside Git, or place it in the ignored `data/` directory beneath this folder. Do not commit the ZIP or TIFFs. `git pull` retrieves code and documentation; the large dataset must be downloaded separately from Drive.

## What the data contains

| Component | Details | Interpretation |
|---|---|---|
| Sentinel-2 | 60 selected harmonized Level-2A surface-reflectance acquisitions; actual dates 17 January 2021–9 December 2025 | One observation per month, not monthly means or medians |
| Image grid | 1,167 rows × 955 columns; 20 m pixels; EPSG:32610; no-data value −9999 | Same grid for all 60 supplied images |
| Existing TIFF band order | B2, B3, B4, B5, B6, B7, B8, B11, SCL | Eight scaled reflectance bands plus scene classification |
| RGB | Red=B4, green=B3, blue=B2 | Derived from the spectral image, not another independent observation |
| NDCI | `(B5 - B4) / (B5 + B4)` | Derived index; not measured chlorophyll or a verified bloom label |
| Weather | ERA5 air temperature, dew point, 10 m wind components and speed, surface pressure, precipitation; antecedent 24 h and 7 d windows | Coarse regional atmospheric context, not 20 m weather or lake-water temperature |
| Field observations | Available WQP chlorophyll, phycocyanin and toxin measurements; original units and detection notes preserved | Different parameters, methods and units must not be pooled indiscriminately |
| Station/date information | Coordinates and candidates within ±2 calendar days | Spatial, time-of-day, sample-depth and method validation still required |

**The supplied nine-band TIFFs do not contain a separate NDCI band.** NDCI was calculated in the analysis notebook and can be recalculated from B4/B5 without another download. New image exports can optionally append NDCI as band 10; do not mix those with the existing nine-band layout without updating the reader.

The study rectangle is `[-122.94, 38.94, -122.72, 39.15]` in west/south/east/north order. It is a study extent, not an independently surveyed lake boundary.

## Completed retrieval checks

As reported from the completed Clear Lake run on 6 November 2026:

- 60 selected monthly images, with 12 in each year.
- Complete ERA5 windows for **60/60 image dates**.
- Coordinates available for **88 station identifiers** in the field table.
- **43/60 images** have chlorophyll date candidates at stations inside the export rectangle. This does not establish 43 validated satellite/field pairs.
- Zero errors reported by the enrichment run.
- Optional Sentinel-3 chlorophyll was **not provided** to that run and is **not part of this shared core package**.

The field input contained 3,932 records across several parameters and units. The number of usable, independent chlorophyll measurements is smaller. A fresh WQP query using the corrected study rectangle can return a different count from the existing group CSV.

## What the downloader does

1. Reuses an existing original WQP field CSV, or requests available 2021–2025 records in the study rectangle.
2. Groups Sentinel-2 tiles by acquisition (`DATATAKE_IDENTIFIER`) and mosaics only tiles belonging to that acquisition. All exported bands must be valid together.
3. Screens approximately at 60 m: at least **95% valid rectangle coverage** and **85% clear historical-water-reference coverage**. The JRC occurrence ≥50% reference is for screening, not bloom ground truth. SCL classes 0, 1, 3, 7, 8, 9, 10 and 11 are excluded from the clear score.
4. Among passing candidates, prioritises acquisitions within two calendar days of usable chlorophyll dates; otherwise ranks by clear-reference-water coverage and rectangle coverage. It does not simply select the globally clearest image regardless of field dates.
5. Exports raw study-area imagery, retaining land and SCL flags for later analysis. Spectral bands are multiplied by 0.0001; SCL is not scaled. The fixed 20 m grid uses Earth Engine's default nearest-neighbour resampling; no super-resolution is performed.
6. Writes selected-image metadata and task IDs. Drive exports are asynchronous; queued does not mean completed. Existing logged months are skipped; status checks do not resubmit failed or cancelled tasks.
7. Retrieves weather at the native ERA5 grid cell near the rectangle centre. Only hourly timestamps at or before the acquisition's preceding full UTC hour are used. Means, temperature extrema, precipitation sums and completeness flags are saved. Precipitation is water equivalent and may include snow.
8. Retrieves station metadata, interprets declared coordinate datums, preserves detection notes and produces date-candidate tables. Unknown/conflicting coordinate information is flagged. Unavailable field concentrations are not filled.
9. Optionally inspects an existing Sentinel-3 chlorophyll Parquet. It does not download new Sentinel-3 chlorophyll or OLCI radiance bands.

This script creates **data and matching tables only**. It does not generate bloom masks, run H1, create plots, train models or make forecasts.

## Run the downloader

Use Python in a virtual environment. Install the dependencies:

```bash
python -m pip install -r requirements.txt
earthengine authenticate
```

Use a Google Cloud project that is registered for Earth Engine and that your authenticated account is authorised to use. Replace `YOUR_PROJECT_ID`; do not assume access to another team member's project.

### Reuse the completed image selection and add/rebuild tables

For the shared package layout, create a separate working directory and copy the two required inputs into it:

```bash
mkdir -p work
cp /path/to/ClearLake_2021_2025_shared/metadata/clear_lake_2021_2025_exports.json work/
cp /path/to/ClearLake_2021_2025_shared/tables/clear_lake_wqp_samples.csv work/
python -u ClearLake_pipeline.py --stage enrich --input-dir work --project YOUR_PROJECT_ID
```

Outputs are written to `work/ClearLake_Additional_Tables/`. Successful requests are cached for resuming. Check `completion_report.json` and `errors.json` before treating outputs as complete.

### Start a fresh Clear Lake collection

```bash
python -u ClearLake_pipeline.py --stage all --input-dir work --project YOUR_PROJECT_ID
python -u ClearLake_pipeline.py --stage status --input-dir work --project YOUR_PROJECT_ID
```

Image exports appear in the Drive folder recorded in the JSON, normally `ClearLake_S2_2021_2025_Monthly`. The script does not download completed Drive TIFFs to the local computer. Missing months remain missing and are reported; a new run is not guaranteed to obtain 60 acceptable observations.

For a **fresh** image collection only, append NDCI during export with `--include-ndci`. Do not use that flag with the existing nine-band export log.

To inspect an optional existing satellite chlorophyll table:

```bash
python -u ClearLake_pipeline.py --stage enrich --input-dir work \
  --project YOUR_PROJECT_ID \
  --s3-parquet /path/to/clear_lake_s3_chl_pixels.parquet
```

## Analysis remains separate

Notebook checks verified band order, grid consistency, coverage and RGB appearance. Exploratory analysis then used conservative SCL-water pixels, a two-pixel water-boundary exclusion and a three-pixel buffer around flagged pixels. NDCI requires positive red/red-edge values and a non-negligible denominator. Candidate masks used **0.10, 0.20 and 0.30**, with no label smoothing, hole filling or removal of small positive regions.

Those domain exclusions can remove nearshore water and possible surface accumulations. The thresholds are exploratory, not validated Clear Lake bloom thresholds. The masks, notebook and H1 figures are not included in this raw-data package.

See [the preliminary results](../reports/clear_lake_preliminary_2026-11-06.md). Model-ready patches, training-only normalisation, frozen train/validation/test splits and independent field validation remain subsequent work.

## Other lakes

Run each lake separately with its own checked study extent, projection, quality settings and field-data source. This file is fixed to Clear Lake; changing its display name alone is not sufficient. Use the same selection protocol across lakes, while preserving their actual dates, missing observations and field-data limitations.

## Source documentation

- [Sentinel-2 harmonized surface reflectance](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- [Historical JRC surface-water reference](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater)
- [ERA5 hourly](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_HOURLY)
- [Water Quality Portal](https://www.waterqualitydata.us/)

The Drive link distributes the project package; it does not grant ownership of the underlying source datasets. Retain source attribution and consult their terms when redistributing or publishing.
