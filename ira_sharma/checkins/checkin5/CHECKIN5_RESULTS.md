# BloomWatch Check-in 5: do spatial losses improve candidate-bloom maps?

*Ira's progress, Check-in 5. Figures: `figures/`. Tables (CSV): `tables/`. Notebook: `checkin5_presentation.ipynb` (CPU, rebuilds everything from `results_bundle/`).*

## At a glance

| Question | Answer |
|---|---|
| 1. Do the six input bands leak the NDCI label? | No. They rebuild NDCI with R² 0.61–0.84, below the 0.95 leakage line. All six bands are kept. |
| TA. Does the model learn, or ride on ImageNet weights? | It learns. Fine-tuned on 0.1% labels it beats the untrained network by +0.29 to +0.41 macro-F1. Shuffled labels cost 0.08–0.12. Label-free methods reach only 0.45–0.52. |
| 2. 32×32 or 64×64 crops? | 32×32, on every split and condition (64×64 is 0.03–0.11 lower). |
| 3–4. Best base loss with dense labels? | BCE+Dice on every split. L1, BCE and Dice are 0.02–0.06 lower. |
| 4. H2/H3 with dense labels (λ chosen on validation)? | Within noise everywhere. Best cell: LOLO · BCE · H2 +0.032 with 5/5 lakes improved, p 0.045 (Holm 0.540). |
| 6. Claude's sparse +0.023: does it replicate? | Not per-lake. Pooled over 4 replicates (22 seed-level runs), yearwise H2 is +0.017 (one-sided p 0.007). This is the one consistent direction. |
| Lake-level gains on seeds 1–3 | 0 of 10 confirmed on 8 fresh seeds (pre-registered). |
| 5. Epochs and seeds | 16 epochs (Check-in 4 protocol). Resolving a 0.02 effect needs about 6 seeds within a lake and about 10 on LOLO. |

**One-sentence story.** The network clearly learns bloom maps from very few labels, and BCE+Dice with 32×32 crops is the best recipe. On top of it, the spatial priors H2/H3 change macro-F1 by at most ±0.03. A lake-level gain disappears on fresh seeds, and only a small yearwise improvement (~+0.01–0.02) holds in the same direction across every replicate.

## 0. What was asked and how it was run

**Asked (professor):**
1. a band correlation and leakage check;
2. 32×32 vs 64×64 crops for H2/H3;
3. dense supervision on all three splits, with clear definitions;
4. H2/H3 vs L1, BCE and Dice, with loss and λ ablations;
5. the choice of epochs and seeds;
6. an exact replication of Claude's sparse-label result, compared with all base losses.

**Asked (TA):** does the model learn, or ride on pretrained weights? Try zero-shot, and ResNet-34 against ResNet-18.

**Protocol (unchanged from Check-in 4).**
- **Data:** 1,114 Sentinel-2 scenes, 2021–2025, 60 m. Six input bands: B2, B3, B6, B7, B8, B11.
- **Masks:** usable water is SCL 6. Reference: NDCI = (B5−B4)/(B5+B4) ≥ 0.10.
- **Model:** ResNet-18 U-Net, 32×32 crops (8 per scene, batch 32), 16 epochs.
- **Scoring:** best validation macro-F1 picks the epoch. Test macro-F1 is at cutoff 0.50.

| Lake | Clear Lake | Dianchi | N. Okeechobee | N. Taihu | Western Erie |
|---|---|---|---|---|---|
| Scenes | 453 | 115 | 313 | 127 | 106 |

| Split | Train | Validation | Test | Question |
|---|---|---|---|---|
| Per-lake | random scenes of the lake | random scenes | random scenes | Held-out scenes, same lake |
| Yearwise | 2021-2023, same lake | 2024, same lake | 2025, same lake | Earlier years to 2025 |
| LOLO | 2021-2023 of the other 4 lakes | 2024 of the other 4 lakes | held-out lake, 2025 | Four source lakes to a new lake |

- **Dense supervision:** every usable-water pixel of a training scene enters the data loss.
- **0.1% labels:** a fixed 0.1% of usable training pixels keep their label. Crops are centred on them; H2/H3 still see all usable water.
- **Validation and test** are always dense.

**Losses.**
- **Baseline:** L₀ = BCE + (1 − Dice) within a lake, BCE for LOLO. Check-in 5 also tests L1, BCE and Dice.
- **H2:** L₀ + λ · mean over neighbouring water pairs of |p_i − p_j|.
- **H3:** L₀ + λ · Σ w_ij |p_i − p_j| / Σ w_ij, with w_ij = exp(−d_ij²/2σ²) and d_ij the six-band reflectance difference.

**What is new in Check-in 5.**
- **Deterministic GPU arithmetic:** two identical runs are bitwise equal on the same GPU.
- **Paired comparisons:** each one is lake × seed against the same-seed Baseline of the same loss.
- **Decision rules fixed in advance:** every stage wrote its rule before training, and selection uses validation only.
- **Exact sign-flip tests, Holm-corrected** within each family.
- **Two pre-registered fresh-seed runs.**

**Every run behind this report:**

| Stage | Question | Item | Runs | Seeds | Hardware |
|---|---|---|---|---|---|
| ENCSEL | ResNet-18 vs ResNet-34 (dense) | TA | 90 | 1, 2, 3 | Kaggle 2xT4 + Plaksha HPC RTX |
| CROP | 32x32 vs 64x64 crops, dense + 0.1% | 2 | 360 | 1, 2, 3 | Kaggle 2xT4 |
| LOSS | Dense: 4 base losses, then H2/H3 λ grid | 3, 4 | 1260 | 1, 2, 3 | Plaksha HPC RTX |
| SPARSE_TA | Claude's 0.1% experiment x 4 losses + TA controls | 6, TA | 1095 | 0, 1, 2, 3 | Kaggle 2xT4 + Plaksha HPC RTX |
| CONFIRM | 10 lake cells, fresh seeds 4-11 (pre-registered) | 6 | 384 | 4, 5, 6, 7, 8, 9, 10, 11 | Kaggle 2xT4 + Plaksha HPC RTX |
| SEEDS | Original 0.1% hypothesis, fresh seeds 4-6 (pre-registered) | 6 | 111 | 4, 5, 6 | Kaggle 2xT4 |

Hardware: Kaggle 2×T4 and the Plaksha HPC (RTX A-series MIG slices). A comparison never mixes the two: see §6.

## 1. Item 1: band correlation and label leakage

**Why.** The label comes from B4 and B5. If an input band were almost a copy of them, the network could read the answer from its input.

**Rule, fixed before running:**
- A band leaks if, on its own, it explains ≥ 98% of B4 or B5 (linear R² on held-out 2025 pixels) in ≥ 3 lakes.
- The inputs as a whole leak if they rebuild NDCI with boosted-tree R² ≥ 0.95 in ≥ 3 lakes.

| Lake | Best single band -> B4 (R²) | Best single band -> B5 (R²) | NDCI from 6 inputs, linear R² | NDCI from 6 inputs, boosted-tree R² | Pixel-only classifier macro-F1 |
|---|---|---|---|---|---|
| Clear Lake | B2 0.91 | B6 0.92 | 0.455 | 0.730 | 0.877 |
| Dianchi | B2 0.85 | B3 0.86 | 0.483 | 0.696 | 0.843 |
| N. Okeechobee | B3 0.97 | B3 0.96 | 0.227 | 0.614 | 0.789 |
| N. Taihu | B3 0.74 | B6 0.81 | 0.704 | 0.786 | 0.852 |
| Western Erie | B3 0.86 | B6 0.83 | 0.359 | 0.837 | 0.760 |

![band check](figures/01_band_check.png)

**Result:**
- No band leaks. The closest single band is B3 → B4 in Okeechobee (R² 0.97).
- The six inputs rebuild NDCI with R² 0.61–0.84 (boosted trees) or 0.23–0.70 (linear).
- A pixel-only classifier reaches macro-F1 0.76–0.88, against 0.81–0.82 for the U-Net within a lake. The bands carry real NDCI information, which is physics, not a leak.
- **Decision:** all six bands are kept.

## 2. The TA's question: is the model learning, or riding on pretrained weights?

**Design** (0.1% labels, each split's loss, 3 seeds, all 15 folds):
- **No-label references** (true zero-shot): an all-bloom map, an all-water map, 2-cluster k-means and an Otsu threshold on the bands, and the untrained network at epoch 0.
- **Controls:** shuffled labels (positions kept, labels permuted), a frozen ImageNet encoder, and training from scratch.
- **Label-fraction curve:** from 0.01% labels up to dense.

| Model | Per-lake | Yearwise | LOLO |
|---|---|---|---|
| All-bloom map | 0.221 | 0.199 | 0.199 |
| All-water map | 0.388 | 0.405 | 0.405 |
| k-means (2 clusters), no labels | 0.446 | 0.462 | 0.448 |
| Otsu threshold, no labels | 0.521 | 0.478 | 0.478 |
| Untrained U-Net (epoch 0) | 0.401 | 0.408 | 0.407 |
| Shuffled labels, 0.1% | 0.696 | 0.710 | 0.600 |
| Frozen ImageNet encoder, 0.1% | 0.741 | 0.746 | 0.689 |
| From scratch, 0.1% | 0.822 | 0.807 | 0.664 |
| Fine-tuned, 0.1% labels | 0.811 | 0.788 | 0.696 |
| Frozen ImageNet encoder, dense | 0.783 | 0.790 | 0.695 |
| From scratch, dense | 0.822 | 0.832 | 0.672 |
| Fine-tuned, dense labels | 0.821 | 0.803 | 0.703 |

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| fine-tuned 0.1% - untrained (epoch 0) | LOLO | 15 | +0.289 | +0.328 | 3/3 | 4/5 | <0.001 | 0.010 |
| fine-tuned 0.1% - untrained (epoch 0) | Per-lake | 15 | +0.410 | +0.468 | 3/3 | 5/5 | <0.001 | 0.001 |
| fine-tuned 0.1% - untrained (epoch 0) | Yearwise | 15 | +0.380 | +0.390 | 3/3 | 5/5 | <0.001 | 0.001 |
| shuffled - real labels, 0.1% | LOLO | 15 | -0.096 | -0.149 | 0/3 | 1/5 | 0.008 | 0.084 |
| shuffled - real labels, 0.1% | Per-lake | 15 | -0.115 | -0.172 | 0/3 | 0/5 | <0.001 | 0.001 |
| shuffled - real labels, 0.1% | Yearwise | 15 | -0.079 | -0.120 | 0/3 | 1/5 | 0.003 | 0.040 |
| frozen encoder - fine-tuned, 0.1% | LOLO | 15 | -0.007 | -0.042 | 2/3 | 2/5 | 0.807 | 1.000 |
| frozen encoder - fine-tuned, 0.1% | Per-lake | 15 | -0.071 | -0.084 | 0/3 | 0/5 | 0.002 | 0.022 |
| frozen encoder - fine-tuned, 0.1% | Yearwise | 15 | -0.043 | -0.044 | 0/3 | 0/5 | <0.001 | 0.002 |
| from scratch - ImageNet, 0.1% | LOLO | 15 | -0.032 | -0.020 | 0/3 | 1/5 | 0.055 | 0.498 |
| from scratch - ImageNet, 0.1% | Per-lake | 15 | +0.010 | +0.012 | 3/3 | 2/5 | 0.230 | 1.000 |
| from scratch - ImageNet, 0.1% | Yearwise | 15 | +0.018 | +0.033 | 3/3 | 3/5 | 0.108 | 0.753 |
| frozen encoder - fine-tuned, dense | LOLO | 15 | -0.008 | -0.007 | 1/3 | 2/5 | 0.636 | 1.000 |
| frozen encoder - fine-tuned, dense | Per-lake | 15 | -0.038 | -0.035 | 0/3 | 1/5 | 0.077 | 0.617 |
| frozen encoder - fine-tuned, dense | Yearwise | 15 | -0.013 | -0.014 | 2/3 | 1/5 | 0.363 | 1.000 |
| from scratch - ImageNet, dense | LOLO | 15 | -0.031 | -0.019 | 0/3 | 1/5 | 0.111 | 0.753 |
| from scratch - ImageNet, dense | Per-lake | 15 | +0.001 | +0.010 | 2/3 | 3/5 | 0.940 | 1.000 |
| from scratch - ImageNet, dense | Yearwise | 15 | +0.029 | +0.040 | 3/3 | 3/5 | 0.020 | 0.201 |

![TA](figures/02_ta_controls.png)

![fraction](figures/03_label_fraction.png)

| Labels | Per-lake | Yearwise | LOLO |
|---|---|---|---|
| 0.01% | 0.705 | 0.703 | 0.657 |
| 0.1% | 0.811 | 0.788 | 0.696 |
| 1% | 0.785 | 0.804 | 0.680 |
| 10% | 0.821 | 0.811 | 0.681 |
| dense | 0.821 | 0.803 | 0.703 |

**ResNet-18 vs ResNet-34** (dense Baseline, 3 seeds; the rule fixed in advance was "R34 only if better on mean validation"):

| Split | Selection metric | R18 selection | R18 test | R18 seeds | R34 selection | R34 test | R34 seeds |
|---|---|---|---|---|---|---|---|
| Per-lake | validation | 0.822 | 0.821 | 3 | 0.825 | 0.829 | 3 |
| Yearwise | validation | 0.753 | 0.793 | 3 | 0.761 | 0.825 | 3 |
| LOLO | held-out-lake dev | 0.697 | 0.703 | 3 | 0.678 | 0.694 | 3 |

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| R34 - R18 | LOLO | 15 | -0.009 | -0.009 | 1/3 | 2/5 | 0.556 | 0.782 |
| R34 - R18 | Per-lake | 15 | +0.008 | +0.024 | 2/3 | 4/5 | 0.391 | 0.782 |
| R34 - R18 | Yearwise | 15 | +0.032 | +0.044 | 3/3 | 4/5 | 0.033 | 0.098 |

**Answer to the TA:**
- **The model learns from the labels.** Fine-tuned minus untrained is +0.29 to +0.41 macro-F1, and shuffled labels cost 0.08–0.12. Going from 0.01% to 0.1% labels gives the biggest jump; after that it plateaus.
- **ImageNet features alone are not enough.** A frozen encoder costs 0.04–0.07 within a lake.
- **ImageNet initialisation mainly helps transfer to a new lake.** Training from scratch costs 0.03 on LOLO and about 0 within a lake.
- **Zero-shot does not work.** Label-free methods score 0.45–0.52, against 0.70–0.81 with 0.1% labels.
- **A bigger encoder is not a clear win.** ResNet-34 is mixed and not significant, and about 40% slower, so ResNet-18 is kept.

## 3. Item 2: 32×32 vs 64×64 crops

**Design:**
- Pixel-matched: 64×64 with 2 crops per scene and batch 8, against 32×32 with 8 crops and batch 32.
- Arms: Baseline, H2 and H3 at the Check-in 4 λ.
- Dense and 0.1% labels, per-lake and yearwise, seeds 1–3.
- The crop size is chosen on validation macro-F1.

| Labels | Split | Arm | Val 32×32 | Val 64×64 | Test 32×32 | Test 64×64 |
|---|---|---|---|---|---|---|
| dense | Per-lake | Baseline | 0.822 | 0.780 | 0.821 | 0.773 |
| dense | Per-lake | H2 | 0.812 | 0.791 | 0.808 | 0.772 |
| dense | Per-lake | H3 | 0.818 | 0.792 | 0.823 | 0.781 |
| dense | Yearwise | Baseline | 0.754 | 0.725 | 0.804 | 0.753 |
| dense | Yearwise | H2 | 0.752 | 0.722 | 0.799 | 0.766 |
| dense | Yearwise | H3 | 0.753 | 0.719 | 0.810 | 0.745 |
| 0.1% | Per-lake | Baseline | 0.801 | 0.746 | 0.811 | 0.710 |
| 0.1% | Per-lake | H2 | 0.800 | 0.721 | 0.797 | 0.688 |
| 0.1% | Per-lake | H3 | 0.796 | 0.737 | 0.802 | 0.688 |
| 0.1% | Yearwise | Baseline | 0.739 | 0.678 | 0.788 | 0.684 |
| 0.1% | Yearwise | H2 | 0.735 | 0.685 | 0.791 | 0.713 |
| 0.1% | Yearwise | H3 | 0.737 | 0.682 | 0.795 | 0.723 |

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 64x64 - 32x32 · dense · Baseline | Per-lake | 15 | -0.047 | -0.071 | 0/3 | 1/5 | 0.005 | 0.028 |
| 64x64 - 32x32 · dense · Baseline | Yearwise | 15 | -0.051 | -0.045 | 1/3 | 1/5 | 0.054 | 0.161 |
| 64x64 - 32x32 · dense · H2 | Per-lake | 15 | -0.036 | -0.044 | 0/3 | 2/5 | 0.115 | 0.200 |
| 64x64 - 32x32 · dense · H2 | Yearwise | 15 | -0.033 | -0.042 | 1/3 | 0/5 | 0.100 | 0.200 |
| 64x64 - 32x32 · dense · H3 | Per-lake | 15 | -0.042 | -0.056 | 0/3 | 0/5 | 0.015 | 0.073 |
| 64x64 - 32x32 · dense · H3 | Yearwise | 15 | -0.065 | -0.067 | 0/3 | 0/5 | <0.001 | 0.002 |
| 64x64 - 32x32 · sparse0.001 · Baseline | Per-lake | 15 | -0.101 | -0.158 | 0/3 | 0/5 | 0.003 | 0.019 |
| 64x64 - 32x32 · sparse0.001 · Baseline | Yearwise | 15 | -0.104 | -0.092 | 0/3 | 0/5 | <0.001 | 0.003 |
| 64x64 - 32x32 · sparse0.001 · H2 | Per-lake | 15 | -0.109 | -0.130 | 0/3 | 0/5 | <0.001 | 0.005 |
| 64x64 - 32x32 · sparse0.001 · H2 | Yearwise | 15 | -0.078 | -0.079 | 0/3 | 1/5 | 0.002 | 0.012 |
| 64x64 - 32x32 · sparse0.001 · H3 | Per-lake | 15 | -0.114 | -0.143 | 0/3 | 0/5 | <0.001 | 0.008 |
| 64x64 - 32x32 · sparse0.001 · H3 | Yearwise | 15 | -0.071 | -0.071 | 0/3 | 1/5 | 0.019 | 0.076 |

![crop](figures/04_crop_size.png)

**Result:**
- 32×32 wins all 12 cells on validation (mean 0.775 vs 0.731) and on test.
- 64×64 is 0.03–0.07 lower with dense labels and 0.07–0.11 lower with 0.1% labels.
- 64×64 does not help H2/H3 either.
- **Likely reason:** with matched pixels, 64×64 sees 4× fewer independent crops per epoch and uses BatchNorm at batch 8.
- **Not tested:** 64×64 at batch 32 (4× the compute).
- **Decision:** 32×32 for every later stage.

## 4. Items 3 and 4: dense supervision. Base losses, then H2/H3 with a λ ablation

**Design:**
- **Part 1:** the Baseline with L1, BCE, Dice and BCE+Dice: 3 splits × 5 lakes × 3 seeds = 180 runs.
- **Part 2:** H2 and H3 at λ ∈ {0.1, 0.3, 1, 3}, with two losses per split (its own, plus the best other loss on validation): 720 runs.
- **λ\* selection:** on validation macro-F1, per split. For LOLO it is per fold, on the other folds' held-out-lake dev scenes, so the test lake is never used.

| Loss (Baseline) | Per-lake test | Yearwise test | LOLO test | Per-lake val | Yearwise val | LOLO val |
|---|---|---|---|---|---|---|
| L1 | 0.752 | 0.777 | 0.671 | 0.775 | 0.716 | 0.826 |
| BCE | 0.759 | 0.754 | 0.687 | 0.782 | 0.717 | 0.847 |
| Dice | 0.772 | 0.745 | 0.641 | 0.781 | 0.719 | 0.829 |
| BCE+Dice | 0.814 | 0.802 | 0.704 | 0.815 | 0.755 | 0.848 |

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| L1 - BCE+Dice | LOLO | 15 | -0.033 | -0.056 | 0/3 | 1/5 | 0.147 | 0.441 |
| L1 - BCE+Dice | Per-lake | 15 | -0.062 | -0.086 | 0/3 | 1/5 | 0.019 | 0.114 |
| L1 - BCE+Dice | Yearwise | 15 | -0.025 | -0.041 | 1/3 | 2/5 | 0.374 | 0.592 |
| BCE - BCE+Dice | LOLO | 15 | -0.017 | -0.027 | 1/3 | 2/5 | 0.296 | 0.592 |
| BCE - BCE+Dice | Per-lake | 15 | -0.055 | -0.083 | 0/3 | 1/5 | 0.064 | 0.256 |
| BCE - BCE+Dice | Yearwise | 15 | -0.049 | -0.069 | 0/3 | 1/5 | 0.037 | 0.184 |
| Dice - BCE+Dice | LOLO | 15 | -0.063 | -0.066 | 0/3 | 0/5 | 0.010 | 0.072 |
| Dice - BCE+Dice | Per-lake | 15 | -0.042 | -0.053 | 0/3 | 0/5 | 0.007 | 0.058 |
| Dice - BCE+Dice | Yearwise | 15 | -0.058 | -0.048 | 0/3 | 1/5 | <0.001 | 0.006 |

![losses](figures/05_base_losses.png)

**Base losses:**
- BCE+Dice is best on every split, on validation and test.
- Dice alone is the weakest on LOLO, and Dice − BCE+Dice survives Holm on yearwise.
- The losses carried into part 2 were per-lake BCE, yearwise Dice and LOLO BCE+Dice, each the best other loss on validation. L1 was never selected, so dense L1 + H2/H3 runs on the HPC.


**λ ablation: test H − Baseline, macro-F1** (★ = λ chosen on validation; for LOLO the most common choice across folds):

| Split | Loss | Arm | λ=0.1 | λ=0.3 | λ=1 | λ=3 |
|---|---|---|---|---|---|---|
| LOLO | BCE | H2 | +0.008 | +0.013 | +0.032 ★ | +0.009 |
| LOLO | BCE | H3 | -0.020 | +0.013 | -0.003 | +0.013 ★ |
| LOLO | BCE+Dice | H2 | -0.021 | +0.004 ★ | -0.014 | -0.014 |
| LOLO | BCE+Dice | H3 | -0.012 | +0.007 ★ | +0.003 | -0.006 |
| LOLO | L1 | H2 | +0.018 | -0.017 | +0.006 | -0.120 |
| LOLO | L1 | H3 | +0.018 | +0.029 | -0.006 | -0.054 |
| Per-lake | BCE | H2 | +0.003 ★ | +0.011 | -0.001 | -0.027 |
| Per-lake | BCE | H3 | -0.005 | +0.004 ★ | +0.001 | -0.008 |
| Per-lake | BCE+Dice | H2 | -0.009 ★ | -0.003 | -0.008 | -0.005 |
| Per-lake | BCE+Dice | H3 | +0.001 | -0.004 ★ | -0.033 | -0.013 |
| Per-lake | L1 | H2 | -0.009 | -0.006 | -0.022 | -0.153 |
| Per-lake | L1 | H3 | -0.006 | -0.017 | -0.018 | -0.052 |
| Yearwise | BCE+Dice | H2 | -0.002 | +0.004 ★ | -0.002 | -0.004 |
| Yearwise | BCE+Dice | H3 | -0.005 | -0.003 | -0.022 ★ | -0.024 |
| Yearwise | Dice | H2 | +0.003 ★ | -0.039 | -0.063 | -0.115 |
| Yearwise | Dice | H3 | -0.010 | -0.047 ★ | -0.060 | -0.100 |
| Yearwise | L1 | H2 | -0.011 | -0.010 | -0.029 | -0.103 |
| Yearwise | L1 | H3 | -0.016 | -0.012 | -0.031 | -0.063 |

![grid](figures/06_dense_lambda_grid.png)

**H2/H3 at the validation-chosen λ vs the same-loss Baseline:**

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| H2@λ* - Baseline · BCE | LOLO | 15 | +0.032 | +0.040 | 2/3 | 5/5 | 0.045 | 0.540 |
| H2@λ* - Baseline · BCE | Per-lake | 15 | +0.003 | +0.009 | 1/3 | 3/5 | 0.840 | 1.000 |
| H3@λ* - Baseline · BCE | LOLO | 15 | +0.007 | +0.015 | 2/3 | 2/5 | 0.613 | 1.000 |
| H3@λ* - Baseline · BCE | Per-lake | 15 | +0.004 | +0.008 | 2/3 | 4/5 | 0.748 | 1.000 |
| H2@λ* - Baseline · BCE+Dice | LOLO | 15 | +0.004 | +0.005 | 3/3 | 3/5 | 0.709 | 1.000 |
| H2@λ* - Baseline · BCE+Dice | Per-lake | 15 | -0.009 | +0.005 | 0/3 | 4/5 | 0.582 | 1.000 |
| H2@λ* - Baseline · BCE+Dice | Yearwise | 15 | +0.004 | +0.005 | 2/3 | 3/5 | 0.430 | 1.000 |
| H3@λ* - Baseline · BCE+Dice | LOLO | 15 | -0.011 | -0.015 | 2/3 | 1/5 | 0.580 | 1.000 |
| H3@λ* - Baseline · BCE+Dice | Per-lake | 15 | -0.004 | +0.006 | 1/3 | 3/5 | 0.831 | 1.000 |
| H3@λ* - Baseline · BCE+Dice | Yearwise | 15 | -0.022 | -0.018 | 1/3 | 0/5 | 0.159 | 1.000 |
| H2@λ* - Baseline · Dice | Yearwise | 15 | +0.003 | +0.014 | 2/3 | 3/5 | 0.798 | 1.000 |
| H3@λ* - Baseline · Dice | Yearwise | 15 | -0.047 | -0.014 | 0/3 | 2/5 | 0.158 | 1.000 |

![dense LOLO](figures/07_dense_lakes_leave_one_lake_out.png)

![dense per-lake](figures/07_dense_lakes_per_lake.png)

![dense yearwise](figures/07_dense_lakes_yearwise.png)

**Per-lake scores with dense labels** (each split's loss, H2/H3 at λ\*, 3 seeds):


*Per-lake · BCE+Dice*

| Macro-F1 / bloom IoU | Baseline | H2 | H3 |
|---|---|---|---|
| Clear Lake | 0.872 / 0.790 | 0.884 / 0.809 | 0.879 / 0.798 |
| Dianchi | 0.747 / 0.703 | 0.637 / 0.611 | 0.685 / 0.647 |
| N. Okeechobee | 0.831 / 0.624 | 0.832 / 0.622 | 0.823 / 0.612 |
| N. Taihu | 0.831 / 0.550 | 0.844 / 0.577 | 0.837 / 0.562 |
| Western Erie | 0.787 / 0.420 | 0.824 / 0.496 | 0.826 / 0.495 |

*Yearwise · BCE+Dice*

| Macro-F1 / bloom IoU | Baseline | H2 | H3 |
|---|---|---|---|
| Clear Lake | 0.889 / 0.787 | 0.890 / 0.786 | 0.887 / 0.784 |
| Dianchi | 0.817 / 0.749 | 0.845 / 0.789 | 0.790 / 0.771 |
| N. Okeechobee | 0.769 / 0.486 | 0.757 / 0.467 | 0.736 / 0.447 |
| N. Taihu | 0.790 / 0.459 | 0.799 / 0.473 | 0.751 / 0.410 |
| Western Erie | 0.747 / 0.340 | 0.743 / 0.333 | 0.736 / 0.322 |

*LOLO · BCE*

| Macro-F1 / bloom IoU | Baseline | H2 | H3 |
|---|---|---|---|
| Clear Lake | 0.795 / 0.687 | 0.848 / 0.731 | 0.836 / 0.719 |
| Dianchi | 0.856 / 0.811 | 0.894 / 0.866 | 0.849 / 0.809 |
| N. Okeechobee | 0.394 / 0.218 | 0.415 / 0.238 | 0.368 / 0.228 |
| N. Taihu | 0.736 / 0.382 | 0.740 / 0.392 | 0.735 / 0.376 |
| Western Erie | 0.655 / 0.198 | 0.702 / 0.268 | 0.685 / 0.239 |


**Result:**
- With dense labels, H2/H3 change macro-F1 by between −0.05 and +0.03, and nothing survives Holm.
- **Best dense result:** LOLO · BCE · H2 at λ = 1 (chosen on validation in all 5 folds) is **+0.032 macro-F1 and +0.040 IoU**.
  - All 5 held-out lakes improve; 2 of 3 seeds do.
  - p 0.045, Holm 0.540.
  - It fits the mechanism: a smoothness prior should help most when the model moves to a new lake. Treat it as a candidate.
- **Large λ hurts:** with Dice, λ = 3 costs 0.10–0.12.


### 4b. H2/H3 on top of L1 (HPC batch 3, Nov 26)

- Dense L1 + H2/H3 at λ ∈ {0.1, 0.3, 1, 3}: 3 splits × 5 lakes × seeds 1–3 = 360 runs.
- λ chosen on validation with the same `select_lambda` (LOLO nested).
- Each run is paired with the L1 Baseline of the same lake and seed on the same GPU type (1g.24gb or 2g.48gb).


**Every λ (H − L1 Baseline, macro-F1 pp):**

| arm | λ | Per-lake | Yearwise | LOLO |
|---|---|---|---|---|
| H2 | 0.1 | -0.4 | +0.0 | +1.5 |
| H2 | 0.3 | -0.1 | +0.1 | -2.0 |
| H2 | 1.0 | -1.7 | -1.7 | +0.2 |
| H2 | 3.0 | -14.8 | -9.2 | -13.3 |
| H3 | 0.1 | -0.1 | -0.5 | +0.9 |
| H3 | 0.3 | -1.2 | -0.1 | +2.0 |
| H3 | 1.0 | -1.3 | -1.9 | -1.5 |
| H3 | 3.0 | -4.7 | -5.1 | -6.3 |

**At the validation-chosen λ:**

| comparison | split | λ chosen | Δ macro-F1 | Δ IoU | seeds better | lakes better | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| L1 + H2 - L1 | LOLO | 0.1, 1 | -0.003 | -0.004 | 1/3 | 2/5 | 0.862 | 1.000 |
| L1 + H2 - L1 | Per-lake | 0.3 | -0.001 | -0.009 | 1/3 | 2/5 | 0.886 | 1.000 |
| L1 + H2 - L1 | Yearwise | 0.1 | +0.000 | +0.006 | 2/3 | 3/5 | 0.966 | 1.000 |
| L1 + H3 - L1 | LOLO | 0.1, 0.3 | +0.000 | +0.015 | 2/3 | 3/5 | 0.978 | 1.000 |
| L1 + H3 - L1 | Per-lake | 0.1 | -0.001 | +0.002 | 2/3 | 2/5 | 0.922 | 1.000 |
| L1 + H3 - L1 | Yearwise | 0.1 | -0.005 | -0.003 | 1/3 | 2/5 | 0.535 | 1.000 |

**Side by side (test macro-F1):**

| split | L1 | L1 + H2 | L1 + H3 | BCE+Dice |
|---|---|---|---|---|
| Per-lake | 0.752 | 0.751 | 0.751 | 0.814 |
| Yearwise | 0.777 | 0.778 | 0.772 | 0.802 |
| LOLO | 0.671 | 0.668 | 0.672 | 0.704 |

**Result:**
- At the validation-chosen λ, L1 + H2/H3 equals L1: changes −0.5 to 0.0 pp, all Holm p = 1.
- BCE+Dice without any prior beats L1 + H2/H3 by 2–7 pp: the base loss matters far more than the prior.
- λ = 3 costs 5–15 pp. The best grid value (LOLO H3 at λ 0.3, +2 pp) was not the validation choice.
- **GPU type:** 28 L1 Baselines rerun on 2g.48gb differ from their 1g.24gb runs by 0.016 macro-F1 on average (max 0.080); 9 rerun on a Kaggle T4 differ by 0.022 (max 0.114). Pairing within one GPU type was necessary.

## 5. Item 6: Claude's sparse-label experiment, replicated exactly, with every base loss

**Design:**
- Claude's REGIMES confirmation config: 0.1% labels, 16 epochs, R18, 32×32×8.
- λ as Claude used them: per-lake H2 0.3 / H3 1; yearwise 1 / 1; LOLO 0.1 / 3.
- The split's loss.
- **New:** deterministic GPU mode, all four base losses, and all three splits.
- **Seeds:** 1–3, plus fresh seeds 4–6 for the split's loss (pre-registered).

**H2/H3 − Baseline, each split's loss, seeds 1–6:**

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| H2 - Baseline | LOLO | 30 | -0.011 | -0.011 | 2/6 | 1/5 | 0.432 | 0.864 |
| H2 - Baseline | Per-lake | 25 | -0.011 | -0.013 | 1/5 | 0/5 | 0.015 | 0.073 |
| H2 - Baseline | Yearwise | 27 | +0.004 | +0.017 | 4/6 | 3/5 | 0.679 | 0.864 |
| H3 - Baseline | LOLO | 30 | -0.024 | -0.025 | 1/6 | 2/5 | 0.050 | 0.201 |
| H3 - Baseline | Per-lake | 25 | -0.023 | -0.039 | 0/5 | 0/5 | 0.012 | 0.073 |
| H3 - Baseline | Yearwise | 27 | +0.011 | +0.024 | 3/6 | 4/5 | 0.199 | 0.596 |


*Per-lake · BCE+Dice · per lake*

| Macro-F1 / bloom IoU | Baseline | H2 | H3 |
|---|---|---|---|
| Clear Lake | 0.874 / 0.793 | 0.869 / 0.785 | 0.871 / 0.790 |
| Dianchi | 0.680 / 0.674 | 0.665 / 0.680 | 0.657 / 0.639 |
| N. Okeechobee | 0.832 / 0.614 | 0.819 / 0.596 | 0.810 / 0.584 |
| N. Taihu | 0.815 / 0.513 | 0.808 / 0.499 | 0.801 / 0.483 |
| Western Erie | 0.829 / 0.501 | 0.815 / 0.471 | 0.778 / 0.404 |


![sparse per_lake](figures/08_sparse_lakes_per_lake.png)


*Yearwise · BCE+Dice · per lake*

| Macro-F1 / bloom IoU | Baseline | H2 | H3 |
|---|---|---|---|
| Clear Lake | 0.884 / 0.777 | 0.886 / 0.778 | 0.887 / 0.781 |
| Dianchi | 0.823 / 0.765 | 0.824 / 0.799 | 0.841 / 0.808 |
| N. Okeechobee | 0.748 / 0.460 | 0.745 / 0.451 | 0.738 / 0.450 |
| N. Taihu | 0.762 / 0.409 | 0.751 / 0.392 | 0.763 / 0.411 |
| Western Erie | 0.694 / 0.252 | 0.725 / 0.301 | 0.727 / 0.302 |


![sparse yearwise](figures/08_sparse_lakes_yearwise.png)


*LOLO · BCE · per lake*

| Macro-F1 / bloom IoU | Baseline | H2 | H3 |
|---|---|---|---|
| Clear Lake | 0.844 / 0.725 | 0.802 / 0.680 | 0.772 / 0.661 |
| Dianchi | 0.860 / 0.814 | 0.832 / 0.793 | 0.889 / 0.851 |
| N. Okeechobee | 0.380 / 0.215 | 0.403 / 0.238 | 0.384 / 0.225 |
| N. Taihu | 0.762 / 0.419 | 0.757 / 0.414 | 0.725 / 0.372 |
| Western Erie | 0.669 / 0.220 | 0.667 / 0.214 | 0.627 / 0.160 |


![sparse leave_one_lake_out](figures/08_sparse_lakes_leave_one_lake_out.png)


**Every base loss (seeds 1–3): H − Baseline with the same loss.** No cell survives Holm over the 24 (smallest Holm p 0.174).

| Loss | Per-lake H2 | Per-lake H3 | Yearwise H2 | Yearwise H3 | LOLO H2 | LOLO H3 |
|---|---|---|---|---|---|---|
| L1 | -0.007 (p 0.448) | -0.001 (p 0.921) | +0.028 (p 0.414) | +0.014 (p 0.718) | -0.019 (p 0.461) | -0.028 (p 0.253) |
| BCE | +0.009 (p 0.189) | +0.014 (p 0.220) | -0.010 (p 0.247) | -0.019 (p 0.136) | +0.001 (p 0.957) | -0.024 (p 0.239) |
| Dice | -0.011 (p 0.191) | -0.006 (p 0.517) | -0.015 (p 0.587) | -0.003 (p 0.914) | +0.027 (p 0.175) | +0.000 (p 0.997) |
| BCE+Dice | -0.014 (p 0.007) | -0.020 (p 0.048) | -0.005 (p 0.728) | -0.000 (p 0.965) | +0.006 (p 0.672) | -0.012 (p 0.520) |

![heatmap](figures/10_sparse_losses_heatmap.png)


**Against the plain L1 model** (0.1% labels, seeds 1–3). H2/H3 trained on BCE or BCE+Dice beat L1 by a wide margin. But BCE+Dice without H2/H3 beats L1 by about the same amount, so the gain comes from the loss:

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| H2 on L1 - L1 Baseline | LOLO | 15 | -0.019 | -0.024 | 1/3 | 1/5 | 0.461 | 1.000 |
| H2 on L1 - L1 Baseline | Per-lake | 15 | -0.007 | -0.017 | 1/3 | 2/5 | 0.448 | 1.000 |
| H2 on L1 - L1 Baseline | Yearwise | 15 | +0.028 | +0.017 | 2/3 | 3/5 | 0.414 | 1.000 |
| H3 on L1 - L1 Baseline | LOLO | 15 | -0.028 | -0.050 | 1/3 | 2/5 | 0.253 | 1.000 |
| H3 on L1 - L1 Baseline | Per-lake | 15 | -0.001 | -0.001 | 1/3 | 2/5 | 0.921 | 1.000 |
| H3 on L1 - L1 Baseline | Yearwise | 15 | +0.014 | +0.009 | 2/3 | 3/5 | 0.718 | 1.000 |
| Baseline on BCE - L1 Baseline | LOLO | 15 | +0.062 | +0.051 | 3/3 | 4/5 | 0.085 | 1.000 |
| Baseline on BCE - L1 Baseline | Per-lake | 15 | +0.038 | +0.057 | 3/3 | 5/5 | 0.014 | 0.369 |
| Baseline on BCE - L1 Baseline | Yearwise | 15 | +0.049 | +0.050 | 3/3 | 4/5 | 0.062 | 1.000 |
| H2 on BCE - L1 Baseline | LOLO | 15 | +0.063 | +0.050 | 3/3 | 4/5 | 0.049 | 1.000 |
| H2 on BCE - L1 Baseline | Per-lake | 15 | +0.047 | +0.068 | 3/3 | 5/5 | 0.003 | 0.079 |
| H2 on BCE - L1 Baseline | Yearwise | 15 | +0.039 | +0.039 | 2/3 | 4/5 | 0.135 | 1.000 |
| H3 on BCE - L1 Baseline | LOLO | 15 | +0.038 | +0.031 | 3/3 | 3/5 | 0.188 | 1.000 |
| H3 on BCE - L1 Baseline | Per-lake | 15 | +0.053 | +0.072 | 3/3 | 5/5 | 0.002 | 0.070 |
| H3 on BCE - L1 Baseline | Yearwise | 15 | +0.030 | +0.028 | 2/3 | 3/5 | 0.345 | 1.000 |
| Baseline on Dice - L1 Baseline | LOLO | 15 | -0.047 | -0.037 | 0/3 | 1/5 | 0.053 | 1.000 |
| Baseline on Dice - L1 Baseline | Per-lake | 15 | +0.054 | +0.120 | 3/3 | 4/5 | 0.157 | 1.000 |
| Baseline on Dice - L1 Baseline | Yearwise | 15 | +0.005 | +0.044 | 2/3 | 3/5 | 0.827 | 1.000 |
| H2 on Dice - L1 Baseline | LOLO | 15 | -0.020 | -0.023 | 1/3 | 1/5 | 0.318 | 1.000 |
| H2 on Dice - L1 Baseline | Per-lake | 15 | +0.044 | +0.105 | 3/3 | 4/5 | 0.243 | 1.000 |
| H2 on Dice - L1 Baseline | Yearwise | 15 | -0.009 | +0.047 | 2/3 | 3/5 | 0.841 | 1.000 |
| H3 on Dice - L1 Baseline | LOLO | 15 | -0.047 | -0.057 | 0/3 | 1/5 | 0.134 | 1.000 |
| H3 on Dice - L1 Baseline | Per-lake | 15 | +0.049 | +0.107 | 3/3 | 3/5 | 0.186 | 1.000 |
| H3 on Dice - L1 Baseline | Yearwise | 15 | +0.003 | +0.056 | 1/3 | 3/5 | 0.959 | 1.000 |
| Baseline on BCE+Dice - L1 Baseline | LOLO | 15 | +0.054 | +0.053 | 3/3 | 5/5 | 0.031 | 0.741 |
| Baseline on BCE+Dice - L1 Baseline | Per-lake | 15 | +0.112 | +0.174 | 3/3 | 5/5 | 0.001 | 0.043 |
| Baseline on BCE+Dice - L1 Baseline | Yearwise | 15 | +0.081 | +0.096 | 3/3 | 4/5 | 0.003 | 0.076 |
| H2 on BCE+Dice - L1 Baseline | LOLO | 15 | +0.060 | +0.046 | 3/3 | 3/5 | 0.066 | 1.000 |
| H2 on BCE+Dice - L1 Baseline | Per-lake | 15 | +0.098 | +0.153 | 3/3 | 5/5 | 0.002 | 0.055 |
| H2 on BCE+Dice - L1 Baseline | Yearwise | 15 | +0.076 | +0.095 | 3/3 | 4/5 | 0.024 | 0.589 |
| H3 on BCE+Dice - L1 Baseline | LOLO | 15 | +0.042 | +0.031 | 3/3 | 3/5 | 0.216 | 1.000 |
| H3 on BCE+Dice - L1 Baseline | Per-lake | 15 | +0.092 | +0.145 | 3/3 | 5/5 | <0.001 | 0.012 |
| H3 on BCE+Dice - L1 Baseline | Yearwise | 15 | +0.081 | +0.103 | 3/3 | 4/5 | 0.016 | 0.413 |

### Why Claude's +0.023 did not reproduce: four replicates of the same configuration

| split | method | Claude (Nov 20) | Ours, fresh seeds 4-6 | Ours, seeds 1-3 | Pilot rerun |
|---|---|---|---|---|---|
| LOLO | H2 | – | -0.023 | +0.001 | -0.020 |
| LOLO | H3 | – | -0.023 | -0.024 | +0.003 |
| Per-lake | H2 | +0.022 | -0.007 | -0.014 | -0.001 |
| Per-lake | H3 | +0.015 | -0.027 | -0.020 | -0.005 |
| Yearwise | H2 | +0.026 | +0.017 | -0.005 | +0.017 |
| Yearwise | H3 | +0.020 | +0.019 | -0.000 | +0.010 |

**Pooled over every replicate** (one value per replicate × seed):

| split | method | seed-runs | delta | positive | p_one_sided | p (Holm, 6) |
|---|---|---|---|---|---|---|
| LOLO | H2 | 7 | -0.012 | 2 | 0.805 | 1.000 |
| LOLO | H3 | 7 | -0.020 | 2 | 0.922 | 1.000 |
| Per-lake | H2 | 22 | +0.006 | 13 | 0.144 | 0.576 |
| Per-lake | H3 | 22 | -0.001 | 10 | 0.557 | 1.000 |
| Yearwise | H2 | 22 | +0.017 | 14 | 0.007 | 0.040 |
| Yearwise | H3 | 22 | +0.014 | 14 | 0.020 | 0.100 |

![replicates](figures/09_replicates.png)

**Why the replicates disagree.**
- **Claude's script was not deterministic.** The pilot reran its 240 runs with the same code, seeds and λ: per-run test macro-F1 differs by a median of 0.017 (max 0.31), and the best epoch matches in only 72 of 240.
- **Claude's Baseline was unusually low:** 0.782 against the pilot's 0.796. That alone explains most of the per-lake gain.
- **The GPU type matters.** 41 identical dense configs on a T4 and an RTX differ by SD 0.043 (max 0.16).
- **The result came out of a screen of 8 label regimes,** and 0.1% was the only positive one. The best cell of a screen shrinks when it is re-run.


![hardware](figures/12_hardware.png)

**Result:**
- **Per-lake gain:** not reproduced (pooled H2 +0.006).
- **LOLO:** negative.
- **Yearwise** is the one direction that every independent replicate except our seeds 1–3 shares: pooled H2 +0.017 (one-sided p 0.007; Holm over 6 = 0.040).
  - Without Claude's replicate, which produced the hypothesis: +0.012, p 0.08.
  - Replicates that share seeds are not fully independent, so these p-values are optimistic.

## 6. Pre-registered confirmation on fresh seeds

**Confirmation run** (`preregistration_confirm.json`):
- Of 160 lake-level cells on seeds 1–3, 17 were positive on all 3 seeds. Chance alone predicts about 20.
- The 10 strongest (+0.045 to +0.151) were rerun on 8 fresh seeds (4–11), each with its own Baseline, on one GPU type.
- **Test:** one-sided sign-flip, Holm over 10.

| Lake · split | Loss | Arm (λ) | Seeds 1–3 Δ | Fresh Δ (8 seeds) | Seeds + | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| N. Taihu · LOLO | Dice | H3 (3) | +0.145 | -0.042 | 3/8 | 0.770 | 1.000 |
| N. Taihu · LOLO | Dice | H2 (0.1) | +0.117 | -0.007 | 3/8 | 0.570 | 1.000 |
| Dianchi · Yearwise | L1 | H2 (1) | +0.151 | +0.009 | 5/8 | 0.438 | 1.000 |
| Dianchi · Per-lake | BCE | H3 (1) | +0.059 | -0.027 | 4/8 | 0.824 | 1.000 |
| Dianchi · Per-lake | BCE | H2 (0.3) | +0.051 | -0.026 | 2/8 | 0.957 | 1.000 |
| Dianchi · LOLO | BCE | H3 (3) | +0.055 | +0.005 | 4/8 | 0.152 | 1.000 |
| N. Okeechobee · LOLO | Dice | H3 (3) | +0.075 | +0.028 | 5/8 | 0.180 | 1.000 |
| N. Okeechobee · LOLO | BCE+Dice | H2 (0.1) | +0.052 | +0.020 | 3/8 | 0.242 | 1.000 |
| Western Erie · Yearwise | Dice | H2 (1) | +0.051 | +0.017 | 4/8 | 0.348 | 1.000 |
| Western Erie · Yearwise | BCE+Dice | H3 (1) | +0.045 | -0.010 | 2/8 | 0.758 | 1.000 |

![confirm](figures/11_confirmation.png)

**Result:** 0 of 10 confirmed. Every gain shrinks toward zero (regression to the mean); N. Taihu · Dice · H3 goes from +0.145 to −0.042. The lake-level "wins" on 3 seeds were chance.


**Seeds run** (`preregistration_seeds.json`):
- The original hypothesis on all three splits, fresh seeds 4–6.
- It stopped at its time limit after 111 of 135 runs; seed 6 is complete for LOLO only.
- **Test:** one-sided, Holm over 6.

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| H2 - Baseline | LOLO | 15 | -0.023 | -0.020 | 1/3 | 0/5 | 0.969 | 1.000 |
| H2 - Baseline | Per-lake | 10 | -0.007 | -0.001 | 1/2 | 1/5 | 0.797 | 1.000 |
| H2 - Baseline | Yearwise | 12 | +0.012 | +0.036 | 3/3 | 4/5 | 0.038 | 0.192 |
| H3 - Baseline | LOLO | 15 | -0.023 | -0.029 | 1/3 | 2/5 | 0.944 | 1.000 |
| H3 - Baseline | Per-lake | 10 | -0.027 | -0.055 | 0/2 | 1/5 | 0.927 | 1.000 |
| H3 - Baseline | Yearwise | 12 | +0.022 | +0.041 | 2/3 | 5/5 | 0.018 | 0.105 |

**Seeds 1–6 combined (secondary):**

| Comparison | Split | Pairs | Δ macro-F1 | Δ IoU | Seeds + | Lakes + | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| H2 - Baseline | LOLO | 30 | -0.011 | -0.011 | 2/6 | 1/5 | 0.785 | 1.000 |
| H2 - Baseline | Per-lake | 25 | -0.011 | -0.013 | 1/5 | 0/5 | 0.993 | 1.000 |
| H2 - Baseline | Yearwise | 27 | +0.004 | +0.017 | 4/6 | 3/5 | 0.340 | 1.000 |
| H3 - Baseline | LOLO | 30 | -0.024 | -0.025 | 1/6 | 2/5 | 0.975 | 1.000 |
| H3 - Baseline | Per-lake | 25 | -0.023 | -0.039 | 0/5 | 0/5 | 0.994 | 1.000 |
| H3 - Baseline | Yearwise | 27 | +0.011 | +0.024 | 3/6 | 4/5 | 0.099 | 0.593 |

**Result:** on the fresh seeds, yearwise is positive for H2 and H3 (uncorrected p 0.04 and 0.02; Holm 0.19 and 0.11). Per-lake and LOLO are negative. Combined, nothing is significant.


### 5b. The 10 confirmation cells at the other λ values (HPC batch 3, exploratory)

- The same 10 lake cells, seeds 4–11, at the three λ values not run in the confirmation; each with its own Baseline on the same GPU type. One-sided sign-flip, Holm over all cell × λ combinations.

| cell | λ | Δ (pp) | seeds | p | p (Holm) |
|---|---|---|---|---|---|
| N. Taihu · LOLO · Dice H3 | 0.1 | -5.5 | 8 | 0.938 | 1.000 |
| N. Taihu · LOLO · Dice H3 | 0.3 | +1.7 | 8 | 0.230 | 1.000 |
| N. Taihu · LOLO · Dice H3 | 1.0 | +1.0 | 8 | 0.234 | 1.000 |
| N. Taihu · LOLO · Dice H2 | 0.3 | -0.7 | 8 | 0.602 | 1.000 |
| N. Taihu · LOLO · Dice H2 | 1.0 | -4.1 | 8 | 0.766 | 1.000 |
| N. Taihu · LOLO · Dice H2 | 3.0 | -9.9 | 8 | 0.980 | 1.000 |
| Dianchi · Yearwise · L1 H2 | 0.1 | +0.6 | 8 | 0.465 | 1.000 |
| Dianchi · Yearwise · L1 H2 | 0.3 | +2.2 | 8 | 0.211 | 1.000 |
| Dianchi · Yearwise · L1 H2 | 3.0 | +1.2 | 8 | 0.371 | 1.000 |
| Dianchi · Per-lake · BCE H3 | 0.1 | +2.7 | 8 | 0.195 | 1.000 |
| Dianchi · Per-lake · BCE H3 | 0.3 | +1.5 | 8 | 0.371 | 1.000 |
| Dianchi · Per-lake · BCE H3 | 3.0 | -1.0 | 8 | 0.598 | 1.000 |
| Dianchi · Per-lake · BCE H2 | 0.1 | -0.5 | 8 | 0.570 | 1.000 |
| Dianchi · Per-lake · BCE H2 | 1.0 | +1.5 | 8 | 0.375 | 1.000 |
| Dianchi · Per-lake · BCE H2 | 3.0 | +0.7 | 8 | 0.418 | 1.000 |
| Dianchi · LOLO · BCE H3 | 0.1 | +0.7 | 8 | 0.441 | 1.000 |
| Dianchi · LOLO · BCE H3 | 0.3 | -1.8 | 8 | 0.605 | 1.000 |
| Dianchi · LOLO · BCE H3 | 1.0 | +1.0 | 8 | 0.344 | 1.000 |
| N. Okeechobee · LOLO · Dice H3 | 0.1 | -6.1 | 8 | 0.934 | 1.000 |
| N. Okeechobee · LOLO · Dice H3 | 0.3 | -1.1 | 8 | 0.652 | 1.000 |
| N. Okeechobee · LOLO · Dice H3 | 1.0 | -1.6 | 8 | 0.668 | 1.000 |
| N. Okeechobee · LOLO · BCE+Dice H2 | 0.3 | -1.8 | 8 | 0.848 | 1.000 |
| N. Okeechobee · LOLO · BCE+Dice H2 | 1.0 | -1.0 | 8 | 0.715 | 1.000 |
| N. Okeechobee · LOLO · BCE+Dice H2 | 3.0 | +0.9 | 8 | 0.316 | 1.000 |
| Western Erie · Yearwise · Dice H2 | 0.1 | +3.1 | 8 | 0.102 | 1.000 |
| Western Erie · Yearwise · Dice H2 | 0.3 | +0.9 | 8 | 0.340 | 1.000 |
| Western Erie · Yearwise · Dice H2 | 3.0 | +1.7 | 8 | 0.195 | 1.000 |
| Western Erie · Yearwise · BCE+Dice H3 | 0.1 | -1.9 | 8 | 0.852 | 1.000 |
| Western Erie · Yearwise · BCE+Dice H3 | 0.3 | -1.5 | 8 | 0.855 | 1.000 |
| Western Erie · Yearwise · BCE+Dice H3 | 3.0 | -5.9 | 8 | 0.957 | 1.000 |

**Result:** 15 of 30 cell × λ combinations are positive; the best is +3.1 pp, and the smallest Holm p is 1.00. A different λ does not rescue the single-lake gains.


![λ variants](figures_final/q6_lambda_variants.png)

## 7. Item 5: epochs and seeds

**Epochs: 16.**
- It matches Check-in 4 and Claude's sparse result, and it fitted the GPU budget for every stage (about 20 GPU-h on Kaggle, plus the HPC).
- Claude's 10-seed, 357-run epoch study shows the models are still improving at 16 epochs: +0.02–0.03 by 32 epochs within a lake, and LOLO is still rising at 32.
- The H2/H3 − Baseline differences do not grow with training.
- This is stated as a limitation.

**Seeds: 3 per stage, plus 3–8 fresh ones.**
- The paired differences have a seed-to-seed SD of about 0.03.
- The 95% half-width of H − Baseline drops to ±0.02 only at about 5–6 paired seeds within a lake and about 10 on LOLO.
- So 3 seeds can screen, but they cannot confirm a 0.02 effect. That is why the fresh-seed runs exist.

![epochs](figures/13_epochs_seeds.png)

| epoch | Per-lake | Yearwise | LOLO |
|---|---|---|---|
| 2 | 0.619 | 0.614 | 0.619 |
| 4 | 0.682 | 0.696 | 0.629 |
| 8 | 0.742 | 0.740 | 0.670 |
| 12 | 0.787 | 0.777 | 0.697 |
| 16 | 0.807 | 0.799 | 0.698 |
| 24 | 0.829 | 0.818 | 0.706 |
| 32 | 0.838 | 0.825 | 0.715 |
| 48 | 0.840 | 0.835 | – |
| 64 | 0.844 | 0.835 | – |

## 7b. Training curves and diagnostics: what is happening inside the runs

**What was saved.**
- Every run saved its per-epoch history:
  - data loss and the weighted spatial term (λ × penalty);
  - validation macro-F1 and IoU, and predicted bloom %;
  - **roughness**: the mean |p_i − p_j| of neighbouring validation probabilities. Lower means smoother maps.
- The per-scene test scores of every run were saved too.
- In all: 40,890 epoch rows from about 2,550 runs, and 115,844 scene scores (`results_bundle/diagnostics/`).

**How strong is the spatial prior?** Dense labels, final epoch, averaged over splits, lakes, seeds and losses:

| Arm | λ | Spatial term, % of loss | Roughness H / Baseline | Δ predicted bloom % |
|---|---|---|---|---|
| H2 | 0.1 | 0.14% | 0.97 | +0.4 pp |
| H2 | 0.3 | 0.38% | 0.95 | +1.8 pp |
| H2 | 1.0 | 0.95% | 0.85 | +1.7 pp |
| H2 | 3.0 | 1.71% | 0.62 | +3.7 pp |
| H3 | 0.1 | 0.11% | 0.98 | +0.7 pp |
| H3 | 0.3 | 0.30% | 0.97 | +1.2 pp |
| H3 | 1.0 | 0.75% | 0.90 | +1.5 pp |
| H3 | 3.0 | 1.50% | 0.75 | +2.3 pp |

![prior strength](figures/diagnostics/22_prior_strength.png)

![dense curves](figures/diagnostics/21_dense_arm_curves.png)

![sparse curves](figures/diagnostics/23_sparse_arm_curves.png)

**Reading:**
- The prior is a tiny part of the loss: about 0.1% at λ = 0.1 and under 2% even at λ = 3.
- At λ ≥ 1 it still makes the maps clearly smoother. Roughness falls by 15–40%, most of all on LOLO, where H2/H3 curves stay below the Baseline from the first epoch.
- Smoothing tends to **grow** the predicted bloom area (by up to +13 pp on yearwise at λ = 3). The extra area is partly false positives, so smoother maps are not more accurate maps.
- The data loss and validation F1 curves of Baseline, H2 and H3 lie on top of each other within the seed bands.


**When do runs peak?** Best validation epoch, out of 16:

| Labels | Split | Runs | Median best epoch | Runs peaking at epoch ≥ 14 |
|---|---|---|---|---|
| dense | LOLO | 345 | 12.0 | 43% |
| dense | Per-lake | 435 | 14.0 | 60% |
| dense | Yearwise | 435 | 13.0 | 45% |
| sparse0.001 | LOLO | 327 | 13.0 | 40% |
| sparse0.001 | Per-lake | 354 | 14.0 | 58% |
| sparse0.001 | Yearwise | 384 | 14.0 | 52% |

![best epoch](figures/diagnostics/25_best_epoch.png)


**Does validation predict test?** Correlation between the validation gain and the test gain of each H run over its Baseline (dense λ grid):

| Split | Paired runs | Correlation r |
|---|---|---|
| LOLO | 360 | 0.54 |
| Per-lake | 360 | 0.68 |
| Yearwise | 360 | 0.74 |

![val vs test](figures/diagnostics/26_val_vs_test.png)

**Reading:**
- On yearwise, validation (2024) tracks test (2025) well, r = 0.80. That is also the split where the sparse H2/H3 gain repeats.
- Per-lake (r = 0.29) and LOLO (r = 0.13) validation barely predict test. Choosing λ there is close to choosing blind, which explains why a validation-chosen λ rarely carries over.
- Most runs still improve at epoch 14–16, which agrees with Claude's epoch study.


![TA curves](figures/diagnostics/24_ta_curves.png)

![precision recall](figures/diagnostics/27_precision_recall_shift.png)

![bloom area](figures/diagnostics/28_bloom_area.png)

![scene spread](figures/diagnostics/29_scene_f1_by_lake.png)

![seed noise](figures/diagnostics/30_seed_noise.png)

![crop curves](figures/diagnostics/37_crop_curves.png)

**More reading:**
- **TA controls:** shuffled labels keep a higher training loss and validate 0.06–0.13 lower. A frozen encoder plateaus after a few epochs.
- **Precision and recall:** H2/H3 move them in no consistent direction across lakes. Each lake shifts its own way.
- **Bloom area:** with 0.1% labels the Baseline follows the reference bloom area within a lake. On LOLO it flags almost the entire lake in many N. Okeechobee scenes, the main LOLO failure. The priors do not fix it.
- **Scene spread:** per-scene macro-F1 within one lake spans about 0.2–0.9, far wider than any arm difference.
- **Seed noise:** the H − Baseline effect per lake is about the size of the Baseline's own seed-to-seed SD.
- **Crop size:** 64×64 crops learn more slowly and plateau lower.


**Every fold and seed** (thin lines are seeds, thick lines their mean):

- [dense training loss](figures/diagnostics/31_folds_dense_train_loss.png)
- [dense validation F1](figures/diagnostics/32_folds_dense_val_f1.png)
- [0.1% training loss](figures/diagnostics/33_folds_sparse_train_loss.png)
- [0.1% validation F1](figures/diagnostics/34_folds_sparse_val_f1.png)
- [base losses, validation F1](figures/diagnostics/35_folds_dense_losses_val_f1.png)
- [base losses, training loss](figures/diagnostics/36_folds_dense_losses_train_loss.png)


![all folds sparse val](figures/diagnostics/34_folds_sparse_val_f1.png)


## 8. Error maps for every lake

- **Scenes:** Reference / Baseline / H2 / H3 on Ira's Check-in 4 case scenes (3 per lake and split).
- **Coverage:** 0.1% and dense labels, all three splits.
- **Why a retraining is needed:** the experiment runs saved no model weights.
- **What the maps are:** one extra seed-1 retraining per arm with the same code (`errormaps.py`). They illustrate the error patterns; the tables above carry the evidence.

- Ran on the HPC (2g.48gb, deterministic), 90 runs. Shown: the most balanced case scene of each lake.


**Mean over the five lakes (seed-1 retraining):**

| condition | split | all test scenes F1 · Baseline | all test scenes F1 · H2 | all test scenes F1 · H3 | scene F1 · Baseline | scene F1 · H2 | scene F1 · H3 |
|---|---|---|---|---|---|---|---|
| dense | leave_one_lake_out | 0.69 | 0.696 | 0.675 | 0.572 | 0.577 | 0.59 |
| dense | per_lake | 0.817 | 0.831 | 0.82 | 0.742 | 0.696 | 0.617 |
| dense | yearwise | 0.815 | 0.81 | 0.816 | 0.615 | 0.585 | 0.658 |
| sparse0.001 | leave_one_lake_out | 0.684 | 0.716 | 0.703 | 0.588 | 0.535 | 0.626 |
| sparse0.001 | per_lake | 0.804 | 0.792 | 0.806 | 0.701 | 0.68 | 0.695 |
| sparse0.001 | yearwise | 0.805 | 0.751 | 0.79 | 0.599 | 0.659 | 0.647 |

**Reading.**
- **Dense LOLO:** N. Okeechobee is painted almost entirely as bloom by every arm, the LOLO failure seen in the bloom-area diagnostic; H2/H3 do not fix it. In Dianchi, H2/H3 remove the false shoreline bloom (scene F1 0.35 → 0.53/0.55). In Clear Lake, H2 turns missed bloom into extra bloom.
- **0.1% yearwise:** H2/H3 fill in blobs. That recovers missed bloom in Clear Lake and Taihu, but spreads bloom past the true edge in N. Okeechobee.
- **One scene is not the evidence:** on the shown yearwise scenes H2 scores 0.60 → 0.66, while over all test scenes of this single seed it is 0.81 → 0.75. The seed-averaged tables above carry the evidence; the maps show the kind of error.


![error maps dense per_lake](figures_final/errormap_dense_per_lake.png)


![error maps dense yearwise](figures_final/errormap_dense_yearwise.png)


![error maps dense leave_one_lake_out](figures_final/errormap_dense_leave_one_lake_out.png)


![error maps sparse0.001 per_lake](figures_final/errormap_sparse0.001_per_lake.png)


![error maps sparse0.001 yearwise](figures_final/errormap_sparse0.001_yearwise.png)


![error maps sparse0.001 leave_one_lake_out](figures_final/errormap_sparse0.001_leave_one_lake_out.png)

## 9. What we can conclude, and what comes next

**Findings.**
1. The model learns bloom maps from labels. 0.1% of pixels already gives 0.70–0.81 macro-F1, and zero-shot reaches only 0.45–0.52.
2. The best recipe is BCE+Dice, 32×32 crops and ResNet-18. A bigger encoder and bigger crops did not help.
3. H2/H3 are neutral overall:
   - every split, base loss, label regime and λ falls within about ±0.03 of the Baseline;
   - the two candidates are dense LOLO · BCE · H2 (+0.033, 5/5 lakes) and sparse yearwise H2 (+0.01–0.02 across replicates);
   - neither survives a strict correction;
   - H2/H3 on top of plain L1 change nothing (±0.5 pp), and another λ does not rescue the single-lake gains.
4. Lake-level gains on 3 seeds do not replicate. 0 of 10 were confirmed on fresh seeds.
5. Reproducibility:
   - GPU non-determinism and the GPU type each move single runs by more than the effects tested here;
   - deterministic mode makes a rerun exact only on the same GPU.

**Next.**
- Confirm dense LOLO · BCE · H2 on 8–10 fresh seeds.
- Train for 32 epochs.
- Test a 64×64 crop at batch 32.
- Validate against field measurements.

**Scope.** Everything here measures agreement with an NDCI ≥ 0.10 proxy, not field-confirmed blooms.

