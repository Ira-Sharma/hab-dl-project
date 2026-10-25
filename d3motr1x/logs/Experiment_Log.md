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
