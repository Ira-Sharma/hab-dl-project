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

## 7 November 2026 — Presentation Overview and Closing Summary

### Completed

Edited the existing shared Canva presentation directly. Inserted a concise progress overview at page 33 and a final summary with next steps at page 38, reusing the deck's existing table layout. The previous figure pages 33–36 now occupy pages 34–37 in their original order. No separate design, branch or deck copy was created.

### Content and Validation

The overview distinguishes preliminary climate recoverability, shared-Z/curriculum experiments, unsuccessful latent augmentation and provisional field matching. It identifies the curriculum percentage as equal-lake MSE relative to the supervised neural baseline. The closing page prioritizes field-method checks, source provenance and a fixed evaluation protocol before fitting a spectral chlorophyll baseline. Both pages retain the limitation that biological bloom performance remains unvalidated. Reviewed page previews for text fit and style, committed the edits, and read back the saved sequence.

## 8 November 2026 — Data Organization and Script Maintenance

### Objective

Establish a consistent local data layout and simplify file resolution before baseline modelling.

### Completed

- Organized 31 raw source files into Data/archives/, Data/sentinel3/chlorophyll_pixels/, Data/sentinel3/hotspots/, Data/field/wqp/ and Data/metadata/.
- Retained original filenames and archive contents. No numerical cleaning, dataset merging or source deletion was performed.
- Created Data/catalog.csv with relative paths, file sizes and SHA-256 fingerprints, and Data/README.md describing the layout.
- Updated Scripts 23 and 24 with project-relative default paths and command-line output options. Removed code comments and module commentary while retaining factual report content and required parsing logic.
- Preserved the original scripts under scripts/archive/before_data_organization_2026-11-08/.

### Validation

Verified the SHA-256 checksum and size of every relocated source file. Both scripts passed syntax inspection and their help commands completed successfully. No audit or model training was rerun during this maintenance step. The organization manifest is results/26_data_organization_manifest.json.

### Current Status

Data organization is complete. Scientific quality and reference-label limitations remain as recorded in the EDA. Baseline training remains pending.

## 8 November 2026 — Taihu Lake-Only Baseline and Component Comparison

### Objective

Establish a reproducible multispectral baseline against the newly supplied satellite chlorophyll reference and evaluate the proposed training components on a fixed temporal development split.

### Completed

- Prepared water-only Taihu samples using the HydroLAKES shoreline with island holes excluded. Verified all nine TIFF band descriptions, including the NDCI band.
- Removed exact reference duplicates, rejected conflicting scene-coordinate groups, excluded high-glint observations and required multiple dates and positions for each approximately 1 km cell-month target.
- Fixed 2021–2023 for training (10,714 cell-months, 13 months) and 2024 for evaluation (4,916 cell-months, five months). Retained the same evaluation cohort for every method.
- Retrieved explicitly specified ERA5 development-year weather and retained request provenance, returned coordinates and units.
- Trained simple controls and 20 neural models across five matched seeds: supervised, shared/private decomposition, reliability-weighted teacher distillation and curriculum. Students use imagery alone at inference; training confidence uses leave-year-out teacher errors from training years only.
- Produced two reviewed figures: method/month comparisons and lake-only RGB/reference/prediction maps. Saved scripts in scripts/, all derived artifacts in results/27_taihu_baseline/, and downloaded references separately in Data/reference/taihu/.

### Results

Spectral ridge achieved equal-month log10 MSE 0.02243, a 42.75% reduction relative to the training-mean predictor. The full curriculum student achieved 0.02462 versus 0.02556 for the supervised neural baseline, a 3.66% reduction with improvements in four of five seeds and four of five evaluation months. It remained 9.78% worse than spectral ridge. Decomposition alone did not improve the comparison; the image-plus-climate ridge teacher also underperformed image-only ridge.

### Validation

Recomputed reported metrics from saved predictions and checked unique cell-month keys, disjoint month splits, identical evaluation cohorts, finite predictions and source image fingerprints. Preprocessing, teacher confidence and normalization use training years only. Hyperparameters were fixed before scoring; no model selection or early stopping used 2024. A descriptive paired-month bootstrap is retained with an explicit five-month dependence caveat.

### Limitations and Current Status

This is a single-lake temporal development comparison against a satellite retrieval, not independent field validation, bloom detection or held-out-lake validation. The spatial cells are not independent temporal replicates. Monthly composites and reference dates are not simultaneous overpass pairs. Raw WQSF/SCL layers are unavailable for an independent audit of original cloud/shadow screening. Uniform versus reliability-weighted distillation has not yet been isolated. GAN augmentation was not run.

The combined reference parquet was loaded and then filtered; 2025 reference coverage had already been inventoried in the earlier EDA. No 2025 reference rows enter fitting or scoring, no 2025 image pixels were opened, and Clear Lake reserved test data were not used. The complete hypothesis remains unconfirmed: spectral signal is supported and the neural curriculum gain is modest, while simple ridge remains the strongest model.

### Next Session

Retain spectral ridge as the baseline. Prioritize independent field collocations and compatible second-lake evaluation. Add uniform-distillation and shuffled-climate controls before attributing benefits to reliability weighting or climate. Freeze the final protocol before accessing any reserved-year or Clear Lake test data.

**Status:** Baseline comparison completed and documented. No final-test or biological bloom-performance claim is made.

## 8 November 2026 — Robustness Diagnostic and Literature-Informed Session Closure

### Objective

Evaluate the proposed extended-fitting/posthoc-decomposition idea within a fixed budget, and refine the next experiment using methods from medical imaging.

### Completed

- Reproduced clean predictions from the existing spectral baseline and all four neural variants for three matched seeds.
- Evaluated predeclared coherent brightness and training-IQR-scaled spectral-noise perturbations on the same water-only 2024 development cohort. Shared identical perturbations and noise draws across methods.
- Trained three larger image-only networks for 3,000 fixed updates, recorded early/late errors, and compared training-only nuisance-subspace removal against original-head, full-latent refitted-head and random-subspace controls.
- Saved complete metrics, perturbation inputs, histories, checkpoints, verification artifacts and one reviewed diagnostic figure in results/30_robustness/. Saved Scripts 30 and 31 in scripts/.
- Reviewed primary literature on task-anchored cardiac decomposition (SDNet), uncertainty-aware mean teachers and weakly supervised pathology aggregation (CLAM). Recorded an application-specific, staged protocol in results/30_robustness/32_literature_refined_plan.md.

### Results

Against the same full-latent ridge-head control, nuisance removal lowered combined-stress prediction drift by 35.83% but increased combined-stress chlorophyll-reference MSE by 5.77%; clean MSE decreased by 5.91%. The nuisance-removed model did not consistently outperform its original neural prediction head. Stability alone therefore did not establish useful factor separation or improved prediction.

Longer fitting reduced training and development error in all three seeds. The selected budget did not demonstrate progressive overfitting, and no claim is made that decomposition rescued a memorizing model. These findings justify revising the experiment, rather than extending the same unconstrained projection approach.

### Validation and Limitations

Recomputed summary metrics from saved monthly records, verified identical cohort counts and perturbations, checked finite metrics and reproduced existing clean predictions. Verified the earlier baseline artifact hashes remained unchanged. Perturbation scales, normalization, latent bases and refitted heads used training years only.

The 2024 cohort has already been used for model comparisons; this is exploratory development stress testing. Perturbations act on aggregated spectral features and are not a calibrated cloud, atmospheric or sensor-error model. Treating the reference label as invariant is an assumption. Reducing latent sensitivity can remove task information, and synthetic changes can accidentally correct model bias. 2025 image/target fitting or scoring and Clear Lake reserved data were not accessed. Biological HAB detection and unseen-lake generalization remain unvalidated.

### Refined Next Experiment

Prioritize task-preserving teacher–student consistency, comparing supervised training, augmentation alone, uniform consistency and reliability-guided consistency separately. Check whether teacher uncertainty predicts held-out training-year error before using it as a weight. Include spectral ridge and ratio-invariant NDCI controls. Require justified nuisance transformations and joint clean/stressed accuracy gates before adding decomposition. Future decomposition must preserve chlorophyll prediction while learning known acquisition variation; spatial weak supervision is a later step when reference support and data coverage permit it.

The medicine-inspired protocol is proposed, not trained. It includes year-held-out decisions within the development training period, matched budgets, explicit advancement thresholds and a stop rule. Paper results from medical tasks are not treated as evidence of gains on this dataset.

### Check-In Status

The session adds a cleaned and audited spectral dataset, water-only chlorophyll-reference prediction, controlled component comparisons and a robustness diagnostic to the earlier climate-recoverability work. These are sufficient for a progress check-in with explicit limitations. Field validation, held-out-lake testing, isolated climate/reliability controls and confirmation of the complete project hypothesis remain outstanding. No additional presentation edits were made during this session.

**Status:** Session closed. Completed work, negative findings and a literature-informed next-experiment protocol are saved. Further training awaits the stated data and assumption checks.

## 8 November 2026 — Check-In Presentation Update Prepared

### Objective

Prepare a concise, evidence-based update for the existing Canva presentation, including a qualified assessment of the hypothesis.

### Completed

Recomputed baseline scores from saved evaluation predictions and confirmed agreement with the existing report. Prepared presentation-sized baseline/seed-comparison, water-only chlorophyll-reference maps and decomposition tradeoff figures. The five proposed pages cover hypothesis status, baseline results, lake-only maps, robustness limitations and a literature-informed next experiment. Preserved the deck's table style, colours and dimensions in the review previews. Local presentation integrity, layout and import checks passed; all five previews were visually reviewed.

### Claim Boundaries

The status slide supports spectral-reference signal and a modest full-pipeline gain over the supervised neural baseline. Climate/decomposition benefit remains unestablished, simple spectral ridge remains strongest on clean data, and field HAB detection/unseen-lake transfer remain unvalidated. Robustness figures explicitly show that lower drift coincided with higher combined-stress error. Literature-inspired models are labelled proposed rather than completed.

### Current Status

The existing Canva design has 39 pages. Five reviewed pages are prepared for append as pages 40–44; the three evidence figures are uploaded. The connector requires explicit approval of the previews and page operations before insertion and saving. No existing deck pages have been changed. Review artifacts and pending-operation details are in results/33_checkin_update/.

## 8 November 2026 — Presentation Saved and Session Closed

### Objective

Finalize the approved check-in update in the existing shared presentation and close the day's work with a complete experimental record.

### Completed

Appended the five reviewed slides directly to the existing Canva presentation as pages 40–44: current hypothesis evidence, lake-only baseline and curriculum results, water-only chlorophyll-reference maps, the decomposition robustness tradeoff, and the literature-informed next experiment with remaining validation requirements. Imported the exact reviewed slide file, including its source notes, rather than modifying existing team pages. The presentation now contains 44 pages.

### Validation

Confirmed that all original 39 page identifiers and their order were preserved. Read back the saved titles, table content, quantitative results, figure captions and source notes. The local five-slide review file passed integrity, layout and import validation, and every local preview was visually reviewed. Baseline chart values were independently recomputed from saved predictions; the maps and robustness comparison retain their existing verified inputs. No model was retrained during presentation finalization.

### Scientific Position

The slides support useful spectral information for the selected satellite chlorophyll-reference task and a modest full-pipeline improvement over the supervised neural baseline. They also retain the findings that simple spectral ridge is strongest on clean development data, climate/decomposition value is not established, and lower nuisance sensitivity did not imply better stressed prediction accuracy. Field HAB detection, harmfulness, segmentation accuracy and unseen-lake transfer remain unvalidated. The medicine-inspired next experiment is explicitly proposed, not completed. Reserved evaluation data were not accessed.

### Next Session

Follow the prerequisite checks and controlled comparisons in results/30_robustness/32_literature_refined_plan.md. Verify task-preserving acquisition variations and the relationship between teacher uncertainty and held-out error before initiating further training. Prioritize independent field references and a compatible second-lake evaluation.

**Status:** Session closed. Experiments, figures, presentation updates, limitations and next steps are saved in the established scripts, results and log folders.


---

# 12–21 November 2026 — Final Dataset and Check-In II

## Objective

Establish spectral recoverability, cross-modal information transfer and reliability-aware curriculum learning on the final five-lake dataset.

## Experiments Completed

### Dataset and Evaluation Protocol

- Transitioned from the preliminary RGB/climate dataset to the final multispectral dataset comprising 1,114 acquisitions across five lakes.
- Established geographically and temporally separated evaluation cohorts.

| Split | Acquisitions |
|---|---:|
| Training (2021–2023) | 521 |
| Validation (2024) | 162 |
| Seen lakes (2025) | 210 |
| Unseen lakes (2025) | 46 |
| Historical geographical holdout | 175 |

- Selected B2, B3, B6, B7, B8 and B11 as predictive inputs.
- Withheld B4 and B5 for continuous NDCI reference construction.
- Established water-only evaluation using SCL-based validity masks and NDCI ≥ 0.40 as a high-index proxy.

### Distillation and Curriculum Learning

Implemented image-only and weather-informed teachers, reliability-weighted knowledge transfer, shared representation learning and matched curriculum comparisons.

Unseen-lake MAE:

| Model | MAE |
|---|---:|
| Spectral Ridge | 0.09495 |
| Direct spectral MLP | 0.04819 |
| Image teacher — shuffled | 0.07077 |
| Image teacher — reliability-first | 0.06380 |
| Weather-eligible teacher — shuffled | 0.07110 |
| Weather-eligible teacher — reliability-first | 0.06252 |

Reliability-first training reduced unseen-lake error by 12.07% relative to shuffled training, with improvements across all five seeds. Teacher selection and weather retention did not demonstrate consistent independent benefits. Direct supervision remained the strongest continuous reconstruction reference.

### Spatial Residual Learning

- Implemented a dilated CNN residual around the frozen spectral MLP.
- Introduced hotspot-weighted continuous regression.
- Compared spatial learning against a capacity-comparable pointwise residual.
- Evaluated continuous reconstruction, high-index reconstruction and hotspot localization.
- Investigated spectral-band ablation, auxiliary NDCI supervision and selective prediction.

Preliminary results indicated that spatial context was more beneficial for high-index localization than overall reconstruction error.

## Central Research Finding

Spectral information supports continuous NDCI reconstruction across geographically excluded lakes. Curriculum ordering improves the evaluated distillation strategy, although knowledge distillation does not outperform direct supervision.

## Current Limitations

- Independent biological bloom labels remain unavailable.
- Weather-information retention is not established.
- Preliminary spatial findings require multi-seed replication.
- NDCI reconstruction and biological HAB detection remain distinct tasks.

## Next Research Direction

1. Quantify spectral redundancy and directional band recoverability.
2. Replicate spatial comparisons across multiple seeds.
3. Evaluate chronological weather information and unified architectures.
4. Investigate interpretable regression and transferable latent representations.

**Status:** Second check-in completed. Final dataset, evaluation protocol and principal architecture established.

---

# 22–26 November 2026 — Final Experimental Investigation

## Objective

Quantify the contribution, recoverability, interpretability and geographical transferability of spectral, spatial and environmental information through controlled architectural and statistical comparisons.

## Experiments Completed

### Spectral Information Decomposition

- Performed eight-band PCA and directional cross-band reconstruction.
- Established that three principal components retain 98.23% of training spectral variance.
- Compared indirect NDCI reconstruction through withheld-band estimation against direct index prediction.

| Method | Unseen MAE |
|---|---:|
| Single-band indirect reconstruction | 0.14445 |
| Six-band indirect reconstruction | 0.07075 |
| Direct spectral MLP | 0.04834 |

Spectral redundancy does not establish physical equivalence between bands or accurate reconstruction of derived spectral indices.

### Multi-Seed Spatial Benchmark

Evaluated the direct MLP, pointwise residual, spatial CNN, shuffled-context control and scratch U-Net across the geographical holdouts.

| Model | Unseen MAE | High-NDCI MAE | Hotspot IoU |
|---|---:|---:|---:|
| Direct MLP | 0.04819 | 0.08836 | 0.33038 |
| Pointwise residual | 0.04844 | 0.08631 | 0.32634 |
| Spatial CNN | 0.04781 | 0.08278 | 0.34436 |
| Shuffled context | 0.04806 | 0.08882 | 0.33358 |
| U-Net | 0.07415 | 0.12548 | 0.17993 |

The spatial CNN demonstrated improvements in high-index reconstruction and hotspot localization on unseen lakes. Paired acquisition-block intervals excluded zero for these improvements relative to the direct MLP. Historical holdout improvements were limited.

### Temporal and Unified Learning

- Evaluated 7-, 14- and 30-day weather histories using chronological GRU models.
- Compared historical means, recent weather summaries and shuffled temporal sequences.
- Implemented a unified architecture combining spectral, spatial, environmental and curriculum-based learning.
- Evaluated no-weather, mismatched-weather, shuffled-curriculum and randomized-map controls.

Weather history improved selected scene-level coverage estimates but did not consistently improve continuous reconstruction. The unified architecture failed to establish an advantage over the simpler spectral–spatial model.

### Spatial Continuity and Graph Learning

Implemented overlapping cosine-blended inference and an alternative edge-aware graph residual architecture.

Overlapping inference reduced tile-boundary excess by approximately 74% on unseen acquisitions and 72% on the historical holdout without retraining.

Graph message passing improved overall reconstruction relative to its matched pointwise control but did not consistently improve high-index reconstruction. The overlapping CNN was retained as the final architecture.

### Interpretable Regression

Constructed a matched regression dataset comprising 1,140,736 sampled pixels. Investigated spectral, spatial, seasonal and environmental predictors, followed by generalized, dynamic, nonlinear and probabilistic regression.

| Model | Unseen R² | Historical R² |
|---|---:|---:|
| Original linear Ridge | 0.518 | 0.626 |
| Dynamic Ridge | 0.387 | 0.561 |
| Nonlinear Ridge | 0.714 | 0.770 |
| Dynamic nonlinear Ridge | 0.666 | 0.728 |
| Direct MLP | 0.867 | 0.757 |

Nonlinear spectral interactions substantially improved geographical transfer. Context-dependent coefficients improved development fit but weakened transfer relative to fixed nonlinear regression.

Probabilistic modelling demonstrated geographical undercoverage, providing no consistent improvement in uncertainty calibration.

### Shared, Private and Discordant Decomposition

Constructed a 39-dimensional nonlinear image representation and applied weighted CCA to investigate shared environmental and image-derived information.

| Representation | Unseen R² |
|---|---:|
| Image latent Z | 0.551 |
| Z + shared | 0.607 |
| Z + private | 0.450 |
| Z + discordance | 0.513 |
| Z + all context | 0.558 |

Only one of three canonical pairs retained a strong correlation across both geographical holdouts. Shared information improved the latent regression reference, whereas private and discordant corrections weakened transfer. Dimensional compression and independent physical interpretation were not established.

## Central Research Finding

Predictive information is not uniformly transferable across geographical domains. Spectral relationships and nonlinear interactions provide the strongest reconstruction foundation, with spatial context contributing primarily to high-index localization and continuity. Environmental and latent extensions demonstrate conditional rather than universal utility.

---

# 26 November 2026 — Final Experimental and Presentation Closure

## Final Architecture

Retained a frozen spectral MLP with a trainable hotspot-weighted spatial residual and overlapping inference.

| Component | Specification |
|---|---|
| Spectral backbone | 6 → 64 → 64 → 1 |
| Frozen parameters | 4,673 |
| Trainable spatial parameters | 21,033 |
| Total parameters | 25,706 |
| Spatial dilation | 1, 2, 4 |
| Loss | Hotspot-weighted MSE |
| Optimizer | AdamW |
| Spatial learning rate | 0.0005 |
| Training epochs | 8 |
| Random seeds | 3 |
| Training patch | 64 × 64 |
| Inference core | 48 × 48 |
| Inference stride | 24 |

## Final Results

| Metric | Permuted map | Final CNN |
|---|---:|---:|
| Unseen MAE | 0.07284 | 0.04779 |
| Unseen high-NDCI MAE | 0.33375 | 0.08250 |
| Unseen hotspot IoU | 0.08006 | 0.34439 |
| Historical MAE | 0.08467 | 0.05562 |
| Historical high-NDCI MAE | 0.30782 | 0.06398 |
| Historical hotspot IoU | 0.01401 | 0.20903 |

The permuted-map reference was constructed by randomizing the unified model's predictions within each scene, preserving marginal prediction distributions while removing spatial alignment.

## Training Diagnostics and Reproducibility

- Consolidated recorded training objectives, validation trajectories and checkpoint-selection results.
- Retained individual seed results and paired acquisition-block uncertainty estimates.
- Prepared architecture diagrams, ablation comparisons, regression coefficients, latent-space diagnostics, reconstruction maps and spatial-continuity figures.
- Consolidated all final experiments in `Final_Algal_Bloom_Closure(6).ipynb`.

## Final Hypothesis Assessment

| Hypothesis | Assessment |
|---|---|
| Spectral information recoverability | Supported |
| Reliability-first curriculum | Conditionally supported |
| Distillation superiority | Not established |
| Spatial context contribution | Supported, with limited historical gains |
| Environmental information transfer | Inconsistent |
| Unified architecture superiority | Not established |
| Nonlinear information recovery | Supported |
| Compact transferable latent representation | Not established |
| Shared latent information transfer | Partially supported |
| Spatial continuity improvement | Supported |
| Uncertainty calibration improvement | Not established |

## Presentation

Finalized the shared Canva presentation with literature, methodology, architecture, loss function, training diagnostics, quantitative benchmarks, qualitative results, randomized controls, regression analysis, latent decomposition, limitations and methodological discussion.

## Remaining Limitations

- Independent biological validation remains unavailable.
- Geographical evaluation is restricted to two excluded lakes.
- Repeated holdout examination makes subsequent extensions exploratory.
- Physical and causal interpretations of regression coefficients and latent components remain unvalidated.
- Formal computational runtime benchmarking and guaranteed training convergence are not established.

## End-of-Project Assessment

The completed investigation establishes a controlled framework for examining information recoverability, computational interpretability and geographical transferability in multispectral NDCI reconstruction.

The principal contribution lies in identifying which sources of information improve predictive performance, which relationships remain transferable across geographical domains, and which architectural extensions fail to provide consistent benefits.

The final spectral–spatial architecture represents the empirical outcome of this investigation rather than a predetermined architectural hypothesis.

**Status:** Experimental investigation, final notebook, figures and presentation completed on 26 November 2026. All positive and negative findings consolidated.
