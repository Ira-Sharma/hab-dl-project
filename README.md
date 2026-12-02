# BloomWatch: Multimodal Algal Bloom Mapping

**Group 31 course project** · [Project presentation](https://www.youtube.com/watch?v=AV4kXYHcfwE)

BloomWatch explores how satellite imagery, spectral indicators, environmental context, biological observations, and spatial priors can support mapping of bloom-like patterns in lakes and coastal waters. The repository contains three complementary work tracks, their data and analysis artifacts, and project documentation.

> **Dataset:** [Five-lake Sentinel-2 dataset on Kaggle](https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data)

## Project tracks

### 1. Ira Sharma — physics-guided spatial priors (H1–H3)

This track tests whether local spatial structure can help a U-Net map NDCI-derived candidate-bloom pixels, especially when labels are sparse or the test lake is unseen.

- **Data:** 1,114 Sentinel-2 L2A scenes from five lakes, 2021–2025, on a 60 m grid. The inputs are B2, B3, B6, B7, B8 and B11; B4/B5 are used to construct the NDCI proxy label, not supplied as model inputs.
- **H1:** Test whether candidate-bloom labels are more spatially coherent than shuffled labels.
- **H2:** Add an Ising/Potts-style neighbour agreement penalty to the baseline segmentation loss.
- **H3:** Weight neighbour agreement by spectral similarity so the regularizer relaxes around likely boundaries.
- **Model and evaluation:** U-Net with a ResNet-18 encoder; per-lake, yearwise and leave-one-lake-out splits; full-label and 0.1% sparse-label settings.
- **Current evidence:** H1 is supported by the track analysis. H2 shows a modest improvement in the 0.1%-label yearwise comparison. H3 has not shown a reliable improvement over H2. The track README reports a near-match between sparse-label and full-label baseline scores, but several conditions still have limited seed counts.

**Start here:** [ira_sharma/README.md](ira_sharma/README.md) and [ira_sharma/full_progress/README.md](ira_sharma/full_progress/README.md). The latter links the step-by-step notebook, training code, results, figures, manifests and reports.

### 2. d3motr1x — shared-Z distillation and curriculum experiments

This track studies whether an image representation can preserve useful monthly environmental information across lakes. It compares image-feature baselines with multimodal teacher/student and curriculum variants under lake-held-out evaluation.

- Image features are used by an image-only student; climate summaries serve as a training-time teacher target.
- The experiments include shared/private representation variants, reliability weighting, and curriculum schedules.
- **Current evidence:** ResNet18 features with ridge regression remain the strongest evaluated baseline. A curriculum variant modestly improves over a neural supervised comparison in some summaries, but the gains vary by seed and do not establish statistical significance.
- These results concern climate-summary recoverability and representation transfer. They do **not** establish bloom segmentation, HAB detection, toxicity prediction or causal climate effects.

**Start here:** [d3motr1x/results/README.md](d3motr1x/results/README.md), [d3motr1x/logs/Experiment_Log.md](d3motr1x/logs/Experiment_Log.md), and the scripts under [d3motr1x/scripts/](d3motr1x/scripts/).

### 3. Group-level framework — project presentation

The presentation frames the shared project question as learning reliable bloom maps from incomplete and noisy satellite and environmental observations. Its broader methodological directions are physics-guided spatial structure/robustness, diffusion-based uncertainty, and information-preserving discordance-aware curriculum distillation.

The PDF describes a five-lake Sentinel-2 study with 1,114 scenes, eight spectral bands plus the scene classification layer, 60 m pixels, and ERA5 weather context. It defines candidate bloom pixels using

$$
\mathrm{NDCI}=\frac{B5-B4}{B5+B4}\geq 0.10.
$$

This is a spectral proxy label, not independent field-confirmed bloom or toxicity ground truth. The presentation is the source for the group-level framing; implementation status and empirical findings should be taken from the relevant track documentation above.

## Data and provenance

### Main five-lake dataset

The Kaggle collection linked above contains Sentinel-2 surface-reflectance scenes for Clear Lake, Dianchi, Northern Okeechobee, Northern Taihu and Western Erie. See the ira_sharma/full_progress documentation for the band list, split manifests, preprocessing, label construction and download notes.

### Other repository data

- biological_insitu_measurements.csv — biological and water-quality observations retained as a separate field-data resource. Chlorophyll, phycocyanin and toxin measurements are distinct endpoints; a record should not be treated as a matched pixel label without the documented spatial, temporal, method and quality checks.
- International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection/ — currently contains supplemental_inland_climate_2022_2024.csv. The directory name does not mean that this CSV is raw ICOADS data; track documentation describes the supplementary climate data and its limitations.
- multispectral_samples/ — small example composites and a multispectral sample tensor for visual inspection.
- .gitignore excludes bulk ICOADS-related directories and local/runtime files. Download large or restricted source packages from their documented sources rather than committing them.

The former Algae bloom dataset/ directory of bulk raw images, generated heatmaps and mapping files has been removed from the current repository tree. The five-lake Kaggle dataset remains available at the link above.

## Repository map

| Path | Contents |
|---|---|
| [ira_sharma/](ira_sharma/README.md) | Physics-guided segmentation track: check-ins, full-progress notebook, code, figures, results, manifests and logs |
| [d3motr1x/](d3motr1x/results/README.md) | Shared-Z distillation track: scripts, experiment logs, reports, figures, tables and validation artifacts |
| [PROJECT_MASTER_DOCUMENTATION.txt](PROJECT_MASTER_DOCUMENTATION.txt) | Long-form project background, data audit, literature notes and proposed research framework |
| [DL Project Papers.xlsx](DL%20Project%20Papers.xlsx) | Literature review catalog |
| [Harmful Algal Blooms Info Doc.docx](Harmful%20Algal%20Blooms%20Info%20Doc.docx) | Project background and biological context |
| [scripts/](scripts/) | Top-level data acquisition, preprocessing, audit and mapping utilities |
| [multispectral_samples/](multispectral_samples/) | Selected multispectral examples |
| [biological_insitu_measurements.csv](biological_insitu_measurements.csv) | Field measurement table |
| [International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection/](International%20Comprehensive%20Ocean-Atmosphere%20Data%20Set%20(ICOADS)%20-%20Climate%20Detection/) | Supplemental inland climate summary |

For detailed file-level instructions, use each track's README. The project master document is a broad historical reference; dated track reports and audit decisions document the more specific status and caveats of individual analyses.

## Reproducibility

The repository contains analysis notebooks, scripts, manifests, saved results and figures. Re-running experiments may require the Kaggle dataset, additional source packages, a GPU, or track-specific Python dependencies. Before a run:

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
- Smooth or coherent masks are not necessarily more biologically accurate. Spatial methods must be judged against suitable independent reference observations and the same held-out evaluation protocol.
- The three tracks investigate related but different questions. Results from one track should not be presented as validation of another.

## References and background

The repository's paper catalog and master document collect the reviewed literature and source notes. Core methodological references discussed in the tracks include Ising (1925), Potts (1952), Geman & Geman (1984), Boykov & Jolly (2001), Krähenbühl & Koltun (2011), Mishra & Mishra (2012), Ronneberger et al. (2015), He et al. (2016), and the Sentinel-2 mission paper by Drusch et al. (2012).
