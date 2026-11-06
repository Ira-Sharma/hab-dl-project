# Independent field-reference feasibility and spectral collocation pilot

6 November 2026

## Objective and scope

Begin connecting satellite inputs to independently collected biological measurements. The immediate task is chlorophyll concentration at sampling locations, conditional on valid matching, rather than a claim of verified whole-lake bloom segmentation or harmfulness. Chlorophyll, phycocyanin and toxin measurements are distinct endpoints.

## Data obtained and independently checked

The Drive connector could access metadata but refused the 2,637,097,308-byte archive because of its 256 MB limit. Verified HTTP byte-range retrieval through the documented public download link obtained the small CSV/JSON reference files using approximately 242 KB of compressed network data. One 2022 development image required approximately 44.9 MB. The entire 2.64 GB package was not downloaded. ZIP CRC checks, exact byte ranges, archive inventory and SHA-256 fingerprints were recorded. Archived Python code was not executed.

The inventory lists 60 non-AppleDouble TIFF entries. The context table has 60 dates and 60 distinct datatake identifiers; all dates report complete 24-hour and seven-day weather windows. These weather-completeness fields were read, not independently reproduced against ERA5. Only one TIFF's pixels/header were inspected. Reference inputs and download provenance are stored under `ira_sharma/clear_lake/data/field_validation_pilot/`.

## Field evidence screen

The date-candidate table contains 585 chlorophyll rows over 45 image dates, including fluorescence units, missing concentrations or records that do not pass spatial/unit checks. This does not contradict the 43 usable-concentration candidate dates reported in Ira's notes.

Screening requires a positive finite concentration in ug/L (including spelling variant ug/l), no detection-condition note, available coordinates, and inclusion in the study rectangle. Declared PST/PDT offsets are converted to UTC without guessing unknown time zones. No concentration threshold defining a bloom is imposed.

| Screen | Records | Image dates | Stations |
|---|---:|---:|---:|
| Basic concentration/coordinate/rectangle checks | 477 | 43 | 50 |
| Above, within 24 hours of image acquisition | 346 | 39 | 49 |
| Above, within 48 hours of image acquisition | 442 | 43 | 50 |

The 24-hour rule is a preliminary operational screen, not a validated ecological matching window. Of its 346 records, 338 carry method identifier `Probe_C`; eight carry `00050`. These are not automatically equivalent to independently calibrated laboratory chlorophyll assays. RFU values were excluded rather than converted without a calibration. Sampling depth, calibration, coordinate uncertainty and method validity remain unresolved.

## Actual spectral-pixel pilot

Selected 11 July 2022 because it has the largest number of screened <=24-hour candidate records within the 2021–2023 development period. Selection did not use concentration magnitude, spectral agreement or model performance. No 2024/2025 image pixels were opened.

- TIFF header/array: 1,167 × 955 pixels, nine bands, EPSG:32610, 20 m pixels.
- The nine-band order follows the supplied package documentation; band semantic identity was not independently recalibrated.
- Converted WGS84 station coordinates into image CRS and located the containing pixels.
- Extracted the documented B4/B5 values, NDCI and SCL, plus a 3×3 water-pixel sensitivity summary.
- Ten records from ten stations fall within the raster and occur between approximately 4.23 hours before and 2.19 hours after the acquisition.
- Only three containing pixels pass the positive-reflectance and SCL-water (class 6) screen. Four others have SCL 4 and three have SCL 5.

| Station | Reported chlorophyll (ug/L) | NDCI at SCL-water pixel |
|---|---:|---:|
| CA_BVR-CLV7 | 30.660 | 0.1665 |
| CA_BVR-RODS | 2.120 | 0.0883 |
| CA_BVR-BVCL6 | 14.748 | 0.3328 |

These are three provisional collocations on one date, all using `Probe_C`. They are not three confirmed bloom labels. Non-water SCL at other stations could reflect shoreline mixing, station-coordinate limitations, classification error or another issue. Do not move stations to whichever neighbouring pixel produces better agreement. Independent water geometry and original station/source information are needed.

NDCI values are also recorded for non-water locations as diagnostics, but those locations are excluded from usable-water counts. No concentration regression, correlation-based conclusion, accuracy score or bloom threshold was fitted. The three water-screened points are insufficient to establish performance; their NDCI/concentration ordering is not uniformly consistent.

## Decision and immediate next work

Proceed with a **matched-point chlorophyll feasibility study** as a separate Clear Lake development track. Keep original climate-recoverability claims separate and resolve the original geographic holdout policy before combined-model evaluation.

1. Review station locations against independent lake geometry, original coordinate precision/datums, sampling depth and method/calibration documentation. Quantify exclusions rather than silently adjusting points.
2. After that review, inspect a few additional predetermined development dates, using the same spatial/time rules. Download only required acquisitions and cache them.
3. Count retained independent dates and stations. Multiple samples or neighbouring pixels from one acquisition are not independent scenes. Keep fluorescence, mass concentrations and toxin endpoints separate.
4. Freeze the task/split/metric protocol before fitting a simple spectral chlorophyll baseline. Full-period table availability has already been inspected; disclose this when choosing validation and final evaluation.
5. Only if the baseline is scientifically evaluable, compare image-only, climate-guided, decomposition and curriculum components. Pixel segmentation needs independent spatial reference evidence beyond point measurements.

## Reproducible artifacts

- `17_fetch_clear_lake_tables.py`: bounded partial retrieval and cached-file CRC verification; optional `--image-date` and `--output`.
- `18_screen_field_matches.py`: unit, detection, coordinate and UTC time screens. Inputs remain unchanged.
- `19_extract_field_pixel_pilot.py`: georeferenced point extraction; no model fit. Requires numpy, pandas, tifffile and pyproj. A task-local pyproj installation was used; no system Python configuration was changed.
- `18_chlorophyll_candidate_screen.csv` and `18_field_screen_summary.json`: explicit screening decisions and counts.
- `18_*_station_date_counts.csv`: availability summaries only; medians are not approved cross-method/depth training targets.
- `19_field_pixel_pilot.csv` and `19_pixel_pilot_summary.json`: all ten station diagnostics, not just the three passing points.

## Assessment

This work moves from climate-surrogate modelling to actual spectral/biological collocation. It establishes a feasible screening pipeline and identifies a material loss of matches after checking pixel water status. It does not yet establish that a bloom was present or that a prediction method detects blooms correctly. No new model training is justified until the station/method checks are resolved.
