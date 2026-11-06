# d3motr1x Experiment Logs

## 2026-10-22 

**Objective:** Establish the data foundation for information-preservation and discordance-aware distillation experiments.

### Completed
- Established GitHub repository and local workspace.
- Organized `scripts/`, `results/`, and `logs/`.
- Script 00: Complete dataset reconnaissance.
- Script 01: Cross-modal satellite–climate alignment.

### Results
- 2,811 RGB–heatmap pairs.
- 1,709 complete multimodal samples across 8 lakes.
- 102 distinct lake-month groups.
- 748 images with conflicting derived location metadata.
- 1,102 images without climate coverage.

### Findings
- Climate observations are monthly, not scene-specific.
- Heatmaps are RGB-derived, not independent biological labels.
- Supervised HAB targets remain unverified.

### Next
1. Resolve location metadata conflicts.
2. Establish lake-separated experimental splits.
3. Begin information-preservation and shared/private decomposition experiments.

**Status:** Session closed. No models trained.


# 25 October 2026 — d3motr1x Research Log

## Objective

Investigate whether image-derived representations can preserve and transfer environmental information across unseen lakes.

Focus: information preservation, shared/private decomposition, cross-modal transfer, discordance, and curriculum readiness.

## Experiments Completed

### 03 — Climate Latent Preservation

- Analyzed 28 climate descriptors across 102 unique lake-month groups from 8 lakes.
- PCA retained approximately 95% of variance using 6 components.
- Leave-one-lake-out reconstruction MSE at 6 components: 0.0998 (standardized units).
- Established that climate descriptors are highly compressible, although explained variance does not guarantee preservation of useful downstream information.

### 04 — Curriculum Readiness

- Constructed a group-respecting three-stage curriculum.
- Training: 1,191 images across 71 lake-month groups.
- Stage A: 473 images.
- Stage B: 394 images.
- Stage C: 324 images.
- Used reported cloud cover as a provisional difficulty proxy.
- No curriculum-based model training performed yet.

### 05 — Image Representation Extraction

Extracted features from all 1,709 aligned RGB images using:

- RGB statistics: 249-dimensional handcrafted features.
- ResNet18: 512-dimensional pretrained image embeddings.

Maintained lake-separated training, validation, and test assignments.

### 06 — Shared/Private Cross-Modal Bridge

Implemented PCA + CCA-guided shared/private decomposition and image-to-climate regression.

Validation MSE across 28 standardized climate descriptors:

| Model | RGB statistics | ResNet18 |
|---|---:|---:|
| Climatology | 0.4009 | 0.4009 |
| Full image | 1.1516 | 2.0147 |
| CCA shared | 1.0814 | 2.0303 |
| Private residual | 0.4412 | 0.4986 |

Finding:
- Training performance was substantially better than unseen-lake performance.
- ResNet18 did not improve cross-lake generalization.
- Learned shared information was not reliably transferable.

### 07 — Selective Discordance Proof of Concept

Tested whether image-space distance from training samples could identify validation groups where image-based climate predictions should be trusted.

Target: monthly mean air temperature.

- Climatology MSE: 5.0749.
- Ungated private-model MSE: 9.2663.
- Best exploratory gated MSE: 4.5064.
- Selected coverage: 3 of 18 validation groups (16.7%).

Important limitation:
The best coverage was selected using validation targets. Therefore, this is an exploratory diagnostic, not independent evidence that a learned gating mechanism generalizes.

### 08 — Scientific Visualization

Redesigned the experimental figures for research presentation.

Created:
- Representation-transfer atlas.
- Selective prediction risk–coverage plot.
- Chronological prediction comparison.

Improved figure structure, labeling, and visual consistency.

### 09 — Latent Representation Geometry

Compared cross-lake shifts in the original image space, private residual space, and shared CCA space.

Relative shift measurements:

| Representation | Relative cross-lake distance |
|---|---:|
| Original image | 1.71× |
| Private residual | 1.82× |
| Shared CCA | 4.34× |

Finding:
The CCA-shared representation exhibited substantially stronger cross-lake separation than the original image representation.

This suggests that the current shared-space transformation may amplify domain shift rather than suppress it.

These are descriptive representation-space diagnostics, not causal explanations of model failure.

## Central Research Finding

Cross-modal information can be captured and compressed, but successful in-sample alignment does not guarantee generalization to unseen domains.

The current decomposition appears sensitive to geographic distribution shift.

This motivates testing reliability-aware representation learning and selective knowledge transfer.

## Presentation

Updated the shared Canva presentation:

- Slide 9: revised literature review.
- Slide 19: information decomposition and representation analysis.
- Slide 20: cross-lake shift and generalization results.

## Current Limitations

- Only one held-out validation lake has been assessed for the bridge.
- Final test lake remains untouched.
- Independent scene-level HAB labels are not established.
- No trained multimodal teacher–image student distillation experiment yet.
- No demonstrated curriculum-learning improvement.
- Discordance-aware gating has not been independently validated.

## Next Research Direction

1. Diagnose the source of shared-space distribution shift.
2. Develop a reliability score using training data only.
3. Compare gated and ungated cross-modal information transfer.
4. Evaluate across multiple unseen-lake splits.
5. Introduce shared → private → discordant curriculum training once a suitable learning objective is defined.

## End-of-Day Assessment

Experiments 03–09 completed.

Established a reproducible representation-learning pipeline and identified a meaningful cross-domain transfer problem.

Current contribution: diagnostic evidence and methodological groundwork.

Next milestone: independently validated improvement through reliability-aware information transfer.


---

# 5 November 2026 — d3motr1x Research Log

## Objective

Evaluate whether pretrained image representations recover climate information across unseen lakes, and assess whether shared latent learning, reliability-weighted distillation, and curriculum learning improve image-only prediction.

Focus: cross-lake recoverability, controlled model comparisons, training-only reliability estimation, and reproducible evaluation.

## Experiments Completed

### 10 — Cross-Lake Climate Recoverability

Compared climate-mean, seasonal, and image-based regression models using six leave-one-training-lake-out folds.

- Evaluation unit: 71 distinct lake-month groups.
- Target: 28 monthly climate descriptors.
- Image representations: RGB statistics and frozen ResNet18 embeddings.
- Preprocessing and regression were fitted independently within each training fold.

Pooled MSE across lake-months, in fold-training-standardized climate units:

| Model | MSE |
|---|---:|
| Climate mean | 2.1547 |
| Season only | 2.1690 |
| RGB statistics + ridge | 2.0618 |
| ResNet18 + ridge | 1.9595 |

Finding:

ResNet18 + ridge reduced pooled error by 9.06% relative to the climate mean and achieved lower error on all six held-out training lakes. This supports recoverability of monthly environmental information under the evaluated protocol.

### 11 — Privileged Climate Distillation

Tested an image-only student trained with a teacher receiving image features and wind, pressure, and cloud descriptors. Temperature-derived predictors were excluded from the teacher inputs.

Target: monthly mean air temperature.

| Model | Pooled MSE (°C²) |
|---|---:|
| Climate mean | 50.9651 |
| Image-only student | 88.8685 |
| Distilled student | 153.0935 |
| Reliability-gated student | 123.3069 |

Finding:

Reliability gating reduced error relative to ungated distillation, but neither distilled model improved on the image-only student or climate-mean baseline.

### 12 — Latent Augmentation and Curriculum

Evaluated residual learning, Gaussian augmentation, GAN augmentation, and GAN augmentation with curriculum on the monthly temperature prediction task.

| Model | Pooled MSE (°C²) |
|---|---:|
| Climate mean | 50.9651 |
| Ridge regression | 55.6083 |
| Residual student | 131.6169 |
| Gaussian augmentation | 113.6872 |
| GAN augmentation | 145.8148 |
| GAN augmentation + curriculum | 102.3233 |

Finding:

Curriculum reduced error relative to GAN augmentation alone. However, the augmented models remained weaker than the simple baselines, providing no evidence that synthetic latent augmentation improved cross-lake generalization in this setting.

### 13 — Scientific Visualization

Prepared two figures for the project check-in:

- Cross-lake image-feature baselines and incremental shared-Z model comparisons.
- Image and paired pseudo-heatmap examples illustrating a loss, a middle case, and a gain.

Exported both figures as 300-dpi PNG and PDF files. Clarified metric definitions, aggregation methods, example-selection criteria, and pseudo-label provenance.

The heatmaps are deterministic RGB-derived transformations presented for visual context. They are not independent bloom labels or evidence of segmentation improvement.

### 14 — Shared-Z Reliability-Aware Curriculum Distillation

Implemented image and climate encoders with a common four-dimensional latent representation and reconstruction decoder. Transferred the learned representation to an image-only student.

Compared four incremental configurations:

- A: supervised image-only student.
- B: A with shared-Z feature distillation.
- C: B with reliability-weighted distillation.
- D: C with an easy-to-hard curriculum.

Reliability weights were derived from inner held-out-lake image-to-climate regression errors using outer-training data only. Each configuration used five fixed seeds and the same optimizer-step budget.

MSE in fold-training-standardized climate units, averaged over seeds:

| Model | Pooled lake-month MSE | Equal-lake MSE |
|---|---:|---:|
| Climate mean | 2.1547 | 3.4407 |
| ResNet18 + ridge | 1.9595 | 3.2159 |
| A — Supervised | 2.3897 | 3.4387 |
| B — Shared Z | 2.3808 | 3.4524 |
| C — Reliability weighting | 2.4543 | 3.5119 |
| D — Curriculum | 2.1563 | 3.2787 |

Finding:

Configuration D reduced equal-lake MSE by 4.65% relative to A, improving five of six lakes after averaging over seeds. Improvement occurred in four of five seeds; individual reductions ranged from −4.71% to +9.61%.

Shared-Z distillation alone and reliability weighting did not establish an improvement. ResNet18 + ridge remained the strongest evaluated model under both aggregation methods.

### 15 — Reproducibility Verification

Verified the saved predictions and evaluation boundaries.

- Reproduced all 120 student checkpoint evaluations across six lakes, five seeds, and four configurations.
- Recomputed both Experiment 10 image encoders and all four baseline methods across every fold, reproducing the saved scores.
- Independently recomputed nested reliability estimates for one outer fold.
- Checked that fitting and scoring groups were disjoint.
- Confirmed successful figure regeneration and checkpoint verification after project organization.

## Central Research Finding

Frozen image representations contain recoverable monthly climate information across lakes. A regularized ridge model currently transfers this information more effectively than the evaluated neural distillation models.

Curriculum learning provides a modest improvement over the supervised neural baseline, although the effect varies across seeds. The results support continued investigation of training strategy while retaining the simple regression model as the principal reference.

## Presentation

Prepared two check-in figures with consistent formatting and explicit scientific qualifications.

- Quantitative comparisons report the evaluation unit and aggregation method.
- Qualitative examples include both improvement and deterioration.
- RGB-derived heatmaps are clearly identified as pseudo-targets.

Organized scripts in `scripts/`, current experimental outputs in `results/`, and research logs and execution transcripts in `logs/`. Preserved superseded artifacts in archive subfolders and retained model checkpoints for reproducibility.

## Current Limitations

- Evaluation is based on six training lakes and 71 distinct lake-month groups.
- Official validation and test lakes were excluded from the present experiments; the final test lake remains reserved.
- Climate descriptors are monthly and correlated, rather than independent scene-level observations.
- Independent scene-level HAB labels are not established.
- Curriculum gains vary by seed and do not establish statistical significance.
- Curriculum changes early sample exposure as well as ordering; the effects have not been isolated.
- Reliability weights measure training-sample predictability, not calibrated model confidence.
- No segmentation, bloom detection, toxicity prediction, or causal climate effect has been demonstrated.

## Next Research Direction

1. Retain ResNet18 + ridge as the primary reference for subsequent experiments.
2. Assess whether the curriculum effect persists under a predefined evaluation protocol.
3. Separate curriculum ordering from differences in sample exposure.
4. Evaluate the contribution of shared-Z learning and reliability weighting through controlled ablations.
5. Establish independent biological or segmentation targets before making downstream HAB-performance claims.

## End-of-Day Assessment

Experiments 10–15 completed and documented.

Established reproducible cross-lake climate recoverability and implemented the proposed shared-Z distillation and curriculum pipeline.

Current contribution: a verified image-to-climate baseline, controlled evidence on the limitations of distillation and augmentation, and a preliminary curriculum improvement over a neural reference.

Next milestone: independently validated improvement over the strongest simple baseline, followed by evaluation against reliable downstream targets.

# 6 November 2026 — d3motr1x Data Readiness Review

## Objective

Assess data validity and experimental readiness by combining the legacy RGB/climate evidence with Ira Sharma's updated Clear Lake documentation before further modelling.

## Experiments Completed

### 16 — Data Readiness Audit

Reviewed source provenance, metadata conflicts, split consistency, original training-image integrity, cached features, and the readiness of the newer spectral dataset. No models were trained and no data were downloaded. Validation/test source images were not opened.

## Central Research Finding

Computational integrity is stronger than biological and geospatial validation. All 1,191 training images decoded, IDs and assigned split groups were consistent, and training features were finite. Location-conflict flags affect 483 training images across 38 lake-month groups; these require source-level adjudication. A padding heuristic flagged 217 images with less than 50% nonwhite/nonblack coverage, without establishing actual cloud or water quality. Legacy climate-model provenance and pressure naming remain unresolved.

## Current Limitations

- Independent pixel-level HAB labels remain unavailable in the audited legacy collection.
- New Clear Lake TIFFs were not present under Ira's local project folder; reported package counts and field candidates were not independently verified.
- Clear Lake's use for development conflicts with its original role as a reserved geographic test lake for a combined method.
- Readability, numerical integrity and reproducibility do not establish biological accuracy.

## Next Research Direction

1. Freeze the target, inference-time inputs and evaluation protocol.
2. Validate the newer spectral package and independent field matches.
3. Resolve or quarantine scene-provenance conflicts and document weather sources.
4. Freeze group-aware splits before baseline evaluation.
5. Test curriculum, decomposition and distillation separately only after readiness gates pass.

## End-of-Day Assessment

Completed a bounded, read-only audit and a staged action plan. Existing model scores remain exploratory. Further model development is deferred until data and evaluation prerequisites are established. Detailed evidence and acceptance criteria are recorded in results/16_Audit_and_Action_Plan.md, results/16_data_readiness_audit.json and results/16_training_image_audit.csv.

# 6 November 2026 — Independent Field-Reference Pilot

## Objective

Connect actual spectral observations to independent chlorophyll measurements and determine whether available candidate matches support an algae-related evaluation.

## Experiments Completed

### 17 — Selective Data Acquisition

Accessed the shared Clear Lake ZIP and retrieved reference tables by verified HTTP byte ranges, avoiding a full 2.64 GB download. Retrieved one 2022 development TIFF. Recorded CRC validation, file hashes and archive inventory. No archived code was executed.

### 18 — Field-Match Screening

Screened chlorophyll concentrations, units, detection notes, coordinates and declared UTC sampling times. Retained 346 candidate records over 39 image dates within 24 hours, subject to unresolved spatial and method validation. Of these, 338 use method identifier Probe_C and eight use 00050; calibration and sampling depth still require review.

### 19 — Spectral-Pixel Collocation

Selected 11 July 2022 using development-period match availability. Verified a nine-band, 20 m, EPSG:32610 image and extracted spectra at ten candidate station locations. Only three locations passed the containing-pixel SCL-water and positive-reflectance screen. Four others had SCL class 4 and three class 5. This identifies a material limitation of matching only by date and study rectangle.

## Central Research Finding

The package contains usable independent measurement candidates, but candidate counts substantially exceed currently screened pixel collocations. Spatial, temporal, methodological and depth checks are necessary before defining approved reference targets.

## Current Limitations

- Three provisional water-pixel collocations from one date do not validate bloom detection or chlorophyll prediction.
- The ten pilot records are probe-reported concentrations with calibration/depth review pending.
- SCL water classification is not independent surveyed lake geometry.
- No model, regression, accuracy score or bloom threshold was fitted.
- Only one TIFF was inspected; full-period table availability was reviewed and must be disclosed when choosing evaluation splits.

## Next Research Direction

1. Verify station positions against independent water geometry and original station metadata.
2. Review sampling depth, method identifiers and probe calibration.
3. Inspect additional predetermined development dates using the same rules.
4. Freeze a matched-point chlorophyll protocol and a defensible evaluation split before fitting a baseline.

## End-of-Day Assessment

Implemented an actual spectral-to-field screening pipeline. The present evidence supports a chlorophyll feasibility study, not a validated bloom detector. Detailed results, limitations and artifact descriptions are in results/20_Field_Validation_Pilot.md. Downloaded references are retained under ira_sharma/clear_lake/data/field_validation_pilot/; scripts and derived results follow the existing project organization.

## Presentation Update — Field-Validation Progress Figure

### Objective

Communicate the newly implemented connection between spectral observations and independent field-measurement candidates.

### Completed

- Script 21 generated one additional 16:9 presentation figure, exported as 300-dpi PNG and PDF.
- Plotted all ten pilot sampling locations on the actual 11 July 2022 RGB image, distinguishing three initial water-screen passes from seven locations requiring review.
- Included the three provisional chlorophyll/NDCI pairs, broader availability counts, and explicit method/calibration limitations.
- Visually inspected the final export for readability and layout. Counts are asserted against the saved pilot data; no additional model was fitted.

### Assessment

The figure documents progress in reference-data screening and spatial matching. It does not claim bloom-detection accuracy or independent validation of biological labels. Files: results/21_field_validation_progress.png and .pdf; reproducible renderer: scripts/21_field_validation_figure.py.

## Session Closure — 6 November 2026

### Completed

- Consolidated the data-readiness audit and staged action plan.
- Retrieved the Clear Lake reference tables and one development acquisition through bounded partial downloads.
- Implemented field-record screening and a ten-station spectral-pixel pilot; three locations passed the initial water-pixel screen.
- Prepared and visually reviewed the additional field-validation progress figure in PNG and PDF formats.
- Saved scripts, derived results, reference provenance and presentation artifacts in the established project folders.

### Current Status

The pipeline now connects actual spectral observations with independent chlorophyll-measurement candidates. The matches remain provisional: station location, independent water geometry, sampling depth and probe calibration require review. No bloom-detection accuracy or new model-training improvement is claimed. No 2024/2025 image pixels were opened during the field-validation pilot.

### Next Session

Review the pilot stations and measurement methods before inspecting additional predetermined development dates. Establish sufficient valid collocations and freeze the target and evaluation protocol before training a chlorophyll baseline or integrating decomposition, distillation and curriculum learning.

**Status:** Session closed. Current results and limitations documented; no further model runs initiated.

### Presentation figure refinement
Script 22 re-rendered saved Experiment 12 predictions with clearer method names, consistent lake colours in both panels, a separate legend and explicit climate-task qualifications. Exported results/22_gan_curriculum_presentation.png and .pdf. No model retraining or numerical result changes.

## Presentation Finalization — 6 November 2026

### Completed

Finalized the three appended Canva pages using the project's generated evidence figures: preliminary climate-recoverability comparisons (page 31), the field-validation pilot (page 32), and the relabelled GAN/curriculum comparison (page 33). Replaced the imported page-32 image with a direct asset upload and corrected inherited cropping on the GAN figure. Kept climate-surrogate and provisional field-match limitations visible. The qualitative RGB/pseudo-heatmap case study remains available as backup material.

### Verification and Status

Inspected all three final page previews and saved the approved Canva editing transaction. No experiments were retrained and no numeric results changed. Existing team pages were preserved. Session closed following presentation finalization.

### Appendix addition
Added the original illustrative climate-prediction case-study figure as Canva page 34 at the user's request. Preserved the existing three progress slides. Explicitly labelled the appendix as supporting context with unvalidated RGB proxies and unresolved provenance. No new modelling or result changes.
