# Ira Sharma — data analysis and physics-guided structure

To establish what the checked-in data can and cannot support before fitting a model.

## Current study

- [Data understanding](reports/data_understanding_01.md)
- The current RGB/heatmap collection is useful for image and representation experiments, but its heatmaps are RGB-derived pseudo-targets, not independent HAB labels. A genuine segmentation claim needs independent masks or validated observations.

## Planned sequence

1. Reconcile image, site, date, and source metadata.
2. Secure or construct defensible labels and document provenance.
3. Freeze site/date-held-out splits shared with the team.
4. Test spatial coherence, then compare baseline, Ising/Potts, and edge-aware alternatives against TV/CRF.
5. Add spectral and environmental consistency only when the required calibrated inputs and temporal matches are available.
6. Treat physically constrained adversarial robustness as a later extension.

