# Ira Sharma — data audit and physics-guided structure

This folder records my independent, reproducible work on the HAB project. The first milestone is to establish what the checked-in data can and cannot support before fitting a model.

## Current milestone

- [Data understanding and audit](reports/data_understanding_01.md)
- Raw shared data and Maan's analyses remain unchanged.
- The current RGB/heatmap collection is useful for image and representation experiments, but its heatmaps are RGB-derived pseudo-targets, not independent HAB labels. A genuine segmentation claim needs independent masks or validated observations.

## Planned sequence

1. Reconcile image, site, date, and source metadata.
2. Secure or construct defensible labels and document provenance.
3. Freeze site/date-held-out splits shared with the team.
4. Test spatial coherence, then compare baseline, Ising/Potts, and edge-aware alternatives against TV/CRF.
5. Add spectral and environmental consistency only when the required calibrated inputs and temporal matches are available.
6. Treat physically constrained adversarial robustness as a later extension.

I will use focused, reproducible milestone commits rather than commits that only increase the count.
