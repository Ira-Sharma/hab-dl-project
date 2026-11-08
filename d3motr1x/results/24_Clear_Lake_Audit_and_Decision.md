# Clear Lake spectral audit and modelling decision

8 November 2026

## Objective

Assess the user-provided complete spectral ZIP and begin a defensible field-chlorophyll study before more complex modelling. This is a separate within-lake temporal track, not an evaluation of the original cross-lake test.

## What changed

The full local ZIP makes all 60 spectral acquisitions available. Its size and the three inspected reference-table hashes match the shared package used for the earlier one-image pilot. It is a complete local copy of that collection, not evidence of a newly reprocessed cloud-free product. Unlike the old RGB thumbnails, it supplies actual spectral bands and georeferencing.

## Audit results

- 60 TIFFs and 60 acquisition dates recorded in the archive/context inventory.
- Opened and CRC-checked every 2021–2024 image: 48 arrays, all 1,167 × 955 × 9 on the same 20 m EPSG:32610 grid.
- The supplied documented band layout is B2, B3, B4, B5, B6, B7, B8, B11 and SCL. Header structure does not independently establish sensor calibration or band semantics.
- The 12 images from 2025 remain unopened. No 2025 targets entered fitting or scoring. Previous full-period proxy exploration/availability inspection means the year cannot be called a pristine test without disclosure.
- 44/48 development rectangles contain at least some SCL cloud/shadow classes (3, 8, 9, 10). The mean flagged fraction across valid rectangle pixels is 0.6680%; the maximum is 15.15%. This is not cloud fraction over an independent lake polygon. Tiny fractions can be negligible; SCL can misclassify. It does not establish that all retained water pixels are contaminated or that quality selection failed.
- Stitching tiles within an acquisition improves coverage; it does not itself establish removal of clouds or shadows. Individual matching pixels still require masks.

## Reference matching

Before fitting any model, recorded a protocol requiring positive finite ug/L chlorophyll without detection notes, known sampling UTC, ±24 h matching, reported coordinates inside the rectangle, and a containing SCL-water pixel with finite bands and positive red/red-edge reflectance. No station was moved to a better-looking pixel. A wholly valid SCL-water 3×3 patch was assessed as a stricter screen, not selected for model performance.

- 178 development records pass initial time/unit/coordinate checks.
- 68 pass the containing-water-pixel screen across methods.
- Limiting to Probe_C yields 60 raw records. Eight additional water-screened records have method identifier 00050 and were not pooled without method validation.
- 11 rows exceed one record per station/date. They may be repeat measurements or separate sampling times; they are not automatically independent training labels. No concentration pooling was approved.

| Protocol partition | Raw Probe_C water-screened records | Unique station/date pairs | Image dates |
|---|---:|---:|---:|
| Train 2021–2023 | 21 | 20 | 13 |
| Validation 2024 | 39 | 29 | 7 |

Only one training date in 2023 has Probe_C water-screened records. Effective temporal diversity is limited. Station/date uniqueness does not prove independent measurement, accurate location, known depth or calibration.

## Modelling decision

The pre-audit feasibility gate required at least 30 training observations over 12 acquisition dates, plus 10 validation observations over four dates. The training observation count fails, even before unresolved depth/calibration and independent-water-geometry checks. Do not loosen the gate after seeing the counts to obtain a positive-looking score. The thresholds are pragmatic, not a universal sample-size rule or power analysis.

**No model was trained, no validation score computed, and no bloom-detection result claimed.** The planned next comparison remains date-balanced training mean, NDCI ridge, spectral ridge and spectral-plus-antecedent-weather ridge. Targets would be log1p probe chlorophyll; settings would be selected inside training years, not on 2024 outcomes. The stored ZIP alone does not validate probe measurements as laboratory assays or provide whole-lake biological masks.

## Targeted next step

1. Retrieve or review original station positions, water geometry, sampling depth and method/calibration records. Resolve repeated records by sample identity and timing rather than averaging indiscriminately.
2. Improve independent field coverage in the development years. The present collection selects only one image per month. Additional acceptable acquisitions near real sampling dates are a targeted route to more collocations; they must follow one fixed screening protocol and remain grouped by acquisition.
3. Rebuild the inclusion manifest, then reassess the recorded readiness gate. Do not use more image patches to inflate the count of field observations.
4. Once ready, run the simple chlorophyll baselines first. Add shared/private learning, climate distillation and curriculum as controlled comparisons only after this foundation is defensible. GAN remains deferred.

## Artifacts

scripts/23_clear_lake_development_audit.py and scripts/24_clear_lake_readiness_report.py reproduce this work. results/23_protocol.json records the pre-audit decisions; results/23_scene_quality.csv and results/23_field_pixel_candidates.csv contain observed checks. results/24_readiness_decision.json records the gate. results/24_repeated_station_date_records.csv preserves repeated samples for adjudication. results/24_clear_lake_readiness.png and .pdf communicate counts without suggesting predictive improvement. Source ZIP and reference files were not changed.
