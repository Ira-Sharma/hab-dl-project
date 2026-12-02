# BloomWatch: Multimodal Algal Bloom Mapping


BloomWatch explores how satellite imagery, spectral indicators, environmental context, and spatial priors can support mapping of bloom-like patterns in lakes and coastal waters. This repository brings together three complementary work tracks, project documentation, and experiment artifacts.

**Dataset:** [Five-lake Sentinel-2 dataset on Kaggle](https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data)

## Project tracks

### 1. Ira Sharma — physics-guided spatial priors (H1–H3)


This track tests whether local spatial structure can help a U-Net map NDCI-derived candidate-bloom pixels, especially when labels are sparse or the test lake is unseen.

- **Data:** 1,114 Sentinel-2 L2A scenes from five lakes, 2021–2025, on a 60 m grid. Inputs are B2, B3, B6, B7, B8 and B11. B4/B5 are used to construct the NDCI proxy label and are not supplied as model inputs.
- **H1:** Test whether candidate-bloom labels are more spatially coherent than shuffled labels.
- **H2:** Add an Ising/Potts-style neighbour agreement penalty to the baseline segmentation loss.
- **H3:** Weight neighbour agreement by spectral similarity so the regularizer relaxes around likely boundaries.
- **Model and evaluation:** U-Net with a ResNet-18 encoder; per-lake, yearwise and leave-one-lake-out splits; full-label and 0.1% sparse-label settings.
- **Current evidence:** H1 is supported by the track analysis. H2 shows a modest improvement in the 0.1%-label yearwise comparison. H3 has not shown a reliable improvement over H2. The track README reports a near-match between sparse-label and full-label baseline scores, but several conditions still have limited seed counts.

**Start here:** [ira_sharma/README.md](ira_sharma/README.md) and [ira_sharma/full_progress/README.md](ira_sharma/full_progress/README.md). The full-progress README links the step-by-step notebook, track-specific code, results, figures, manifests and reports.

### 2. d3motr1x — shared-Z distillation and curriculum experiments

This track studies whether an image representation can preserve useful monthly environmental information across lakes. It compares image-feature baselines with multimodal teacher/student and curriculum variants under lake-held-out evaluation.

- Image features are used by an image-only student; climate summaries serve as a training-time teacher target.
- The experiments include shared/private representation variants, reliability weighting, and curriculum schedules.
- **Current evidence:** ResNet18 features with ridge regression remain the strongest evaluated baseline. A curriculum variant modestly improves over a neural supervised comparison in some summaries, but the gains vary by seed and do not establish statistical significance.
- These results concern climate-summary recoverability and representation transfer. They do **not** establish bloom segmentation, HAB detection, toxicity prediction or causal climate effects.

**Start here:** [d3motr1x/results/README.md](d3motr1x/results/README.md), [d3motr1x/logs/Experiment_Log.md](d3motr1x/logs/Experiment_Log.md), and the track-specific scripts under [d3motr1x/scripts/](d3motr1x/scripts/).

### 3. Maan, Pahul & Manya — diffusion-based uncertainty and mask refinement

This track investigates whether a discrete diffusion model can refine a candidate bloom mask and represent uncertainty in the segmentation. The presentation describes a two-stage setup: a ResUNet produces a baseline mask, then a D3PM (Denoising Diffusion Probabilistic Model) refiner learns to remove controlled corruption from that mask.

- **Refiner task:** During training, selected pixels in a candidate mask are flipped or hidden. A denoiser predicts the reverse step, conditioned on the noisy mask and contextual inputs. The predicted mask is compared with the reference mask using a 50:50 cross-entropy and Dice loss, calculated on labelled pixels.
- **Context:** The refiner uses 32×32 patches. Its illustrated input has 13 channels: a three-state noisy mask (water, bloom or masked), seven spectral channels, two static channels and three previous bloom maps. Weather-enabled variants add seven-day weather context through FiLM-style conditioning.
- **Architecture comparison:** A residual U-Net denoiser is compared with a ViT/DiT-style denoiser. Each has a weather-conditioned and a no-weather variant. At inference, the baseline mask is noised and iteratively denoised; the presentation shows averaging four refinement runs to form the final map.
- **Evaluation setting:** The reported comparison uses an unseen-year 2025 test split and evaluates IoU on labelled pixels. These results are presentation-reported, exploratory results from one seed.
- **Reported result:** Without weather, the ViT refiner reaches IoU 0.677 and the ResUNet refiner 0.671, versus 0.664 for the ResUNet baseline. The weather-conditioned variants score 0.627 and 0.596, below the baseline. Weather improves the ViT result for Dianchi Lake, but lowers F1 on the other four lakes; the slides explicitly describe the weather hypothesis as not supported overall.
- **Interpretation and caveat:** Stochastic refinement motivates an uncertainty analysis, but the presented results do not establish calibrated uncertainty or consistent cross-lake benefit. The NDCI-derived mask is a spectral proxy target, not independent field-confirmed bloom or toxicity ground truth. Replication across seeds and calibration/uncertainty metrics would be needed to strengthen the claim.

The current repository has no clearly identified track-specific code/results folder for this team; the summary above reflects the project presentation and should not be read as a complete reproducibility package.

## Repository map

| Path | Contents |
|---|---|
| [ira_sharma/](ira_sharma/README.md) | Physics-guided segmentation track: check-ins, full-progress notebook, track-specific code, figures, results, manifests and logs |
| [d3motr1x/](d3motr1x/results/README.md) | Shared-Z distillation track: scripts, experiment logs, reports, figures, tables and validation artifacts |
| [PROJECT_MASTER_DOCUMENTATION.txt](PROJECT_MASTER_DOCUMENTATION.txt) | Long-form project background, data audit, literature notes and proposed research framework |
| [DL Project Papers.xlsx](DL%20Project%20Papers.xlsx) | Literature review catalog |
| [Harmful Algal Blooms Info Doc.docx](Harmful%20Algal%20Blooms%20Info%20Doc.docx) | Project background and biological context |

For detailed file-level instructions, use each track's README. The project master document is a broad historical reference; dated track reports and audit decisions document the more specific status and caveats of individual analyses.

## Reproducibility

The repository contains track-specific notebooks, scripts, manifests, saved results and figures. Re-running experiments may require the Kaggle dataset, additional source packages, a GPU, or track-specific Python dependencies. Before a run:

1. Read the README for the relevant track.
2. Obtain the dataset from its documented source and preserve the supplied file structure.
3. Use the checked-in manifests and documented split rules.
4. Record the environment, seed, configuration and output location.
5. Keep held-out lakes, years or dates out of model fitting and model selection.

The ira_sharma/full_progress notebook is the most direct walkthrough for the spatial-prior experiments. The d3motr1x/results/README.md documents its evaluation protocol, findings and rerun commands.

## Interpretation and limitations

- NDCI threshold masks are proxy labels; they do not independently verify bloom biology, species, toxins or harmfulness.
- Satellite colour and spectral response can also reflect clouds, atmospheric effects, turbidity, mixed shoreline pixels and other water constituents.
- Monthly climate descriptors are not scene-specific measurements and do not by themselves support causal or forecasting claims.
- Smooth or coherent masks are not necessarily more biologically accurate. Spatial and diffusion-based methods must be judged against suitable independent reference observations and the same held-out evaluation protocol.
- The three tracks investigate related but different questions. Results from one track should not be presented as validation of another.

## References and background

The paper catalog and master document collect the reviewed literature and source notes. Core methodological references discussed in the tracks include Ising (1925), Potts (1952), Geman & Geman (1984), Boykov & Jolly (2001), Krähenbühl & Koltun (2011), Mishra & Mishra (2012), Ronneberger et al. (2015), He et al. (2016), and the Sentinel-2 mission paper by Drusch et al. (2012).
