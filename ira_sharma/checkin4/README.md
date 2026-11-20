# BloomWatch: spatial regularization under dense and sparse proxy supervision

This check-in records the final Sentinel-2 experiment sequence, executable task-specific code, frozen splits, numerical results and presentation figures. The scientific question is whether local spatial structure improves segmentation of NDCI-defined candidate bloom regions when supervision is dense or extremely sparse.

## Study scope

- Five lakes; 1,114 Sentinel-2 scenes from 2021–2025 at 60 m.
- Six reflectance inputs: B2, B3, B6, B7, B8 and B11. B4/B5 generate the reference and are excluded from inputs.
- Main reference: NDCI ≥ 0.10, on eligible eroded SCL-water pixels.
- ResNet-18 U-Net, matched initialization/crop sampling, 32 × 32 crops, AdamW, learning rate 3e-4, 16 epochs for the main comparisons.
- Baseline, H2 local total variation, and H3 spectral-contrast-weighted total variation.
- Per-lake, yearwise, and leave-one-lake-out (LOLO) protocols.

NDCI masks are spectral proxy targets. These results measure agreement with those targets; field-confirmed bloom detection, toxicity prediction and zero-label unsupervised learning have not been established.

## Reading order

1. [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md): complete sequence and decision log.
2. [METHODS.md](METHODS.md): masks, splits, losses, training and evaluation.
3. [RESULTS.md](RESULTS.md): selected configurations, numerical findings and limitations.
4. [REFERENCES.md](REFERENCES.md): slide-ready literature and physical interpretation.
5. [code/README.md](code/README.md): task-specific execution and analysis instructions.
6. [artifacts/README.md](artifacts/README.md): consolidated results and figure archive.

## Contents

| Folder | Contents |
|---|---|
| `code/` | Separate tasks for preprocessing, dense training, loss/weight ablations, training length, sparse splits, analysis and error maps |
| `configs/` | Explicit study configurations and retained selection/preregistration records |
| `manifests/` | All 15 immutable full-scene fold manifests |
| `results/` | Recorded numerical tables and reproducible descriptive summaries |
| `figures/` | Formal reporting charts and matched qualitative maps |
| `artifacts/` | Archive, checksum inventory and extraction instructions |

The confirmation study and repeat execution are retained as separate execution series. All completed matching seeds contribute; results are not assembled by choosing the better execution separately for each arm or lake. Repeated runs with the same seed are repeated executions, not additional unique initialization seeds.

## Main interpretation

Dense-supervision effects vary across lakes and splits. Sparse supervision produces promising lake-specific gains, especially for H2 in Dianchi, but the overall per-lake gain is sensitive to repeat execution. Sparse LOLO is a one-seed pilot. Mixed and negative results remain in the tables.

## Reproducibility status

The published modules extract the scientific operations from the executed implementation, with portable paths and separated tasks. Historical cell records are retained separately. The new modular queue was syntax-checked, source-parity checked and its CPU analysis was executed. It has not been newly GPU-trained during repository preparation. Raw image rasters, private credentials and model checkpoints are not included.
