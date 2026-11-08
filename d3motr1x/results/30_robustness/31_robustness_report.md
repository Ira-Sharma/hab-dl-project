# Experiment 30–31: Extended Fitting and Nuisance Decomposition

## Objective

Test the proposed overfit-first/posthoc-decomposition idea without assuming that prolonged fitting must help or that removed factors are biological nuisances.

## Methods

Reproduced the existing spectral ridge and supervised/shared-private/distillation/curriculum students for seeds 11, 22 and 33. Used the same Taihu water-only cohort and five evaluation months. Perturbations were fixed before evaluation: coherent reflectance gain −10%/+10%, independent band noise at 1%/5% of training IQR, and combined +10% gain/5% noise. Three common noise draws were shared by all methods. Stored NDCI was adjusted only by the perturbation-induced change in the coarse red/red-edge ratio; it was not redefined at clean input.

Separately trained three larger image-only networks for 3,000 fixed updates with no weight decay. Recorded training loss every 300 updates and development performance at 600/3,000 updates without selecting an epoch from those scores. Froze the extended-fit encoder and used paired clean/perturbed training features to identify two latent directions with the largest response. Removed those directions and fitted a ridge head; controlled for head refitting using a full-latent ridge and for dimension reduction using random two-direction removal. This posthoc nuisance experiment is distinct from the prior shared/private climate model.

## Results

Nuisance removal changed clean MSE by -5.91%, combined-stress MSE by +5.77% and combined-stress prediction drift by -35.83% relative to the same full-latent ridge head. Thus reduced response to perturbation did not establish improved accuracy.

### Equal-month log10 MSE

| Method | Clean | Gain −10% | Gain +10% | Noise 1% IQR | Noise 5% IQR | Combined |
|---|---:|---:|---:|---:|---:|---:|
| A_supervised | 0.02554 | 0.02577 | 0.02582 | 0.02562 | 0.02687 | 0.02698 |
| B_shared_private | 0.02593 | 0.02577 | 0.02669 | 0.02602 | 0.02729 | 0.02788 |
| C_reliable_distillation | 0.02542 | 0.02522 | 0.02615 | 0.02550 | 0.02677 | 0.02733 |
| D_curriculum | 0.02464 | 0.02539 | 0.02460 | 0.02472 | 0.02597 | 0.02576 |
| Overfit_full_latent_ridge | 0.02719 | 0.02882 | 0.02631 | 0.02730 | 0.02929 | 0.02811 |
| Overfit_nuisance_removed | 0.02558 | 0.02596 | 0.02888 | 0.02566 | 0.02670 | 0.02973 |
| Overfit_original_head | 0.02473 | 0.02716 | 0.02269 | 0.02486 | 0.02697 | 0.02443 |
| Overfit_random_removed | 0.02820 | 0.02958 | 0.02754 | 0.02831 | 0.03023 | 0.02927 |
| Spectral_ridge | 0.02243 | 0.02023 | 0.02596 | 0.02253 | 0.02446 | 0.02786 |

Longer fitting improved both training and later-year error in all three seeds. Training error was substantially lower than development error, but the proposed fixed training budget did not produce worsening development performance with additional fitting. Therefore the run is an extended-fit diagnostic, not evidence that a deliberately memorized model was successfully rescued. None of the nuisance-removed models consistently beat its original neural prediction head.

## Validation and Limits

Confirmed original clean predictions, common evaluation cells and perturbations, finite metrics and five months per method/seed/condition/draw. Perturbation scales, normalization, nuisance bases and refitted heads use training years only. The saved inputs and fixed protocol support reproduction. 2025 and Clear Lake data were not accessed.

2024 has already been scored: these are exploratory development results, not new independent validation. Perturbations operate on aggregated features rather than raw images and are not a calibrated satellite noise, cloud or atmospheric model. Holding the chlorophyll reference fixed is an experimental assumption. Synthetic perturbations may accidentally reduce a model bias, so lower stressed error alone is not evidence of physical robustness. Removing sensitive latent directions can remove task signal. Spatial correlation and five evaluation months limit inference. No field HAB, toxicity, segmentation or unseen-lake result is established.

## Decision

Do not continue unconstrained overfit-and-project experiments. Retain the simple spectral baseline and the modest curriculum observation. Next experiments should preserve the prediction task while learning any nuisance separation, isolate augmentation/consistency benefits and require evidence that the chosen variation is a nuisance. See 32_literature_refined_plan.md for a proposed medicine-inspired protocol; it has not been trained.

## Artifacts

Fixed protocol, perturbation inputs, three model checkpoints, training histories, early/late diagnostics, complete monthly metrics, summary and verification JSON, one diagnostic figure in PNG/PDF, and the literature-informed next-experiment plan.
