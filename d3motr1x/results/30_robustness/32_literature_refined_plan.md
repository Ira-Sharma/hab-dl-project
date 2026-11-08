# Literature-Informed Experiment Refinement

8 November 2026 — proposed protocol; no new training run initiated

## Decision

Prioritize task-preserving consistency learning with a reliability check before further decomposition. Use the medical-imaging literature as methodological inspiration, not as evidence that the same gains will transfer to water remote sensing. Continue the current chlorophyll-reference task until independent field labels support stronger claims.

The completed stress test reduced prediction drift by 35.83% after nuisance removal but increased combined-stress MSE by 5.77% against the same refitted-head control. The required objective is accurate, stable predictions together. Stability alone can be achieved by discarding useful information. Longer fitting did not cause increasing development error in the three fixed-budget runs, so the experiment did not establish the premise that an intentionally memorizing model could be rescued.

## Primary Literature and What Transfers

| Source | Finding in its own domain | Proposed application here | Important boundary |
|---|---|---|---|
| Chartsias et al., 2019, SDNet | Cardiac image representations separate spatial anatomy and modality characteristics, with supervision and auxiliary tasks anchoring the factors. | Learn a chlorophyll-predictive branch jointly with a nuisance branch; preserve target prediction during factorization. | Lake reflectance contains the biological signal. An intensity-changing factor cannot automatically be declared irrelevant or discarded. |
| Yu et al., 2019, uncertainty-aware mean teacher | A teacher–student segmentation framework uses uncertainty to guide consistency learning with limited annotations. | Require agreement under justified perturbations, with less influence from unreliable teacher targets. | Adaptation to continuous satellite chlorophyll is an inference, not a demonstrated result of this paper. Confident teachers can still be wrong; require a cross-fitted error check. |
| Lu et al., 2021, CLAM | Whole-slide pathology predictions can be learned from slide-level labels through weakly supervised patch aggregation. | A later spatial model could aggregate water-patch evidence to the support of a coarse chlorophyll label, instead of pretending every fine pixel has a measured label. | This would be a new regression adaptation. Attention or activation maps would remain explanations, not verified bloom boundaries. One station cannot label an entire lake; support and timing must match. |

Sources:

- Chartsias et al., *Disentangled representation learning in cardiac image analysis*, Medical Image Analysis 58:101535: https://pmc.ncbi.nlm.nih.gov/articles/PMC6815716/
- Yu et al., *Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation*, MICCAI 2019: https://arxiv.org/abs/1907.07034 ; original code: https://github.com/yulequan/UA-MT
- Lu et al., *Data-efficient and weakly supervised computational pathology on whole-slide images*, Nature Biomedical Engineering 5:555–570: https://www.nature.com/articles/s41551-020-00682-w

## Refined Question

Can reliability-guided consistency training reduce chlorophyll-reference error under justified acquisition variations, without sacrificing clean-data accuracy, compared with ordinary supervised augmentation?

This is narrower than claiming that decomposition learns biological factors or that climate must improve detection. Climate is deferred because the current image-plus-climate teacher did not beat the image-only ridge baseline. GAN work remains deferred.

## Stage 0 — Check the Assumptions Before Training

1. Keep the continuous satellite chlorophyll reference and the established water-only sample gates. Do not invent a bloom/no-bloom threshold.
2. Document the variation a proposed augmentation represents. Rotations/reflections jointly applied to a water patch and its masks preserve its aggregate spectral measurements; they do nothing to the present mean-feature model. Coherent reflectance gain preserves band ratios, but treating it as a label-preserving acquisition error still needs physical justification. Independent spectral perturbations can mimic biological changes and are not a default nuisance.
3. Use measured acquisition/quality information where available. The current S2 composite does not retain raw SCL; do not claim cloud robustness from synthetic feature noise. A synthetic-only test must remain labelled synthetic-only.
4. Include NDCI-only regression as a ratio-invariant control. If that simple model already meets the chosen robustness objective, additional teacher/decomposition machinery needs a stronger justification.
5. Check whether teacher disagreement predicts larger reference error using year-held-out predictions inside 2021–2023. If the relationship is absent or inconsistent, skip reliability weighting and record the failed prerequisite; confident agreement alone is not enough.

## Stage 1 — Smallest Controlled Comparison

Use the same compact prediction architecture, identical training data and matched update budgets. Compare one addition at a time:

1. Supervised image model.
2. Supervised image model with the selected augmentation.
3. The same augmentation plus an exponential-moving-average teacher and uniform consistency loss.
4. The same teacher with reliability-guided consistency, only if Stage 0 supports the confidence measure.

Also retain spectral ridge and NDCI-only ridge. A consistency model must beat the augmentation-only control to establish that its teacher contributes beyond data augmentation. All models use imagery at inference.

Proposed fixed pilot budget: seeds 11, 22 and 33; 600 updates; batch size 256; AdamW learning rate 0.001 and weight decay 0.001; teacher EMA decay 0.99; consistency coefficient ramped linearly from 0 to 0.1 over the first 200 updates. These are proposed starting values, not values selected using the stress-test outcomes. Final perturbation choices and reliability calibration must be recorded after the Stage 0 evidence and before fitting this pilot.

For confidence, first inspect a three-seed teacher ensemble's disagreement versus cross-fitted errors. Use only training-fold quantities to select any uncertainty threshold. Do not remove uncertain evaluation cases; report their errors separately while keeping the common full cohort.

## Split and Evaluation Rules

- Use leave-one-year-out development folds within 2021–2023 for method decisions; fit every scaler, teacher, uncertainty rule and nuisance model inside its fold. These folds are small and temporally dependent, so treat estimates as exploratory.
- Refit a chosen method on 2021–2023 only after the pilot gate. The already-used 2024 cohort is an exploratory comparison, not a new independent test.
- Do not access 2025 images/targets or Clear Lake reserved data for these decisions. Prior EDA exposure of 2025 reference distributions remains disclosed.
- Report equal-month clean log-MSE, equal-condition stressed log-MSE, output drift, per-month results and all matched seeds. A decrease in output drift alone is not success. Perturbations can accidentally correct model bias, so lower stressed error alone is also insufficient.
- Practical advancement gate, set before the pilot: at least 5% lower mean stressed MSE than augmentation-only, no more than 2% higher clean MSE, and the same direction of stressed benefit in at least two of three year folds and two of three matched seeds. This is a resource-allocation rule, not a significance test or guarantee of deployment safety.
- A model that passes the component gate still must be compared with spectral/NDCI ridge. If it cannot beat or offer a clearly stated tradeoff against these controls, stop architecture expansion.

## Stage 2 — Task-Preserving Decomposition Only After a Gate Pass

Train the predictive and nuisance factors jointly. Supervise the nuisance factor using known applied transformations or verified acquisition information; keep the predictive factor anchored to chlorophyll-reference regression and consistency. Test whether nuisance factors encode the known acquisition variation and whether removing them preserves clean predictive accuracy. Include a matched-capacity model without the factorization and a supervised-augmentation control.

Do not describe the factors as biological/anatomical analogues unless independent evidence supports that interpretation. Orthogonality, reconstruction, smooth maps or low nuisance sensitivity do not by themselves establish factor meaning.

## Stage 3 — Spatial Weak Supervision When Data Support It

Use water-only spectral patches grouped by the actual support of each reference measurement, with aggregation to its coarse label. Evaluate aggregated chlorophyll predictions first. Fine-resolution attention or candidate maps remain weakly supervised outputs. Independent field collocations or expert delineations are required to validate bloom detection, harmfulness or boundary accuracy. Keep any coastal SIT-FUSE benchmark separate from inland-lake claims.

## Check-In Status

Completed: data organization and audits, spectral water-only baseline, shared/private/distillation/curriculum comparisons, two baseline figures, extended-fitting/posthoc-nuisance stress diagnostic, reviewed diagnostic figure and experiment logs.

Proposed, not completed: medicine-inspired consistency pilot, task-preserving decomposition, spatial weak supervision, uniform-distillation/shuffled-climate controls, independent field HAB validation and unseen-lake evaluation. No claim that the complete original hypothesis has been confirmed.

Session can close with the existing results and this staged next-experiment protocol. No additional model runs are justified until the Stage 0 assumptions are checked.
