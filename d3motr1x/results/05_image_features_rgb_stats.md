# 05 — Image-only feature extraction (rgb-stats)

- RGB images: **1,709** (train 1,191, validation 174, test 344).
- Embedding shape: **1709 × 249**.
- Source: original RGB previews. Generated heatmaps / HAEDAT pseudo-labels are never inputs.
- `rgb-stats` is handcrafted and untrained; `resnet18` is an ImageNet-pretrained frozen encoder.
- Plot is exploratory: PCA is fitted on training images only and is not evidence of HAB separability.
- File contains per-image features, with sample_id for exact joining to splits and weather.
- NEXT: run Script 06 to measure image→climate bridging and shared/private decomposition.
- No model of bloom severity or toxicity was fitted
