# Ira Sharma — data analysis and physics-guided structure

To establish what the checked-in data can and cannot support before fitting a model.

## Check-in 1 — SIT-FUSE physics pilot

- [Physics-track notebook](checkin1/HAB_physicstrack.ipynb)
- [Data understanding](checkin1/reports/data_understanding_01.md)

## Check-in 2 — Clear Lake multimodal data — 2021–2025

- **[Dataset download, file guide and downloader instructions](checkin2/clear_lake/README.md)**
- **[Data-only Clear Lake downloader](checkin2/clear_lake/ClearLake_pipeline.py)**
- **[Preliminary H1 results and limitations](checkin2/reports/clear_lake_preliminary_2026-11-06.md)**

The shared package contains 60 monthly selected Sentinel-2 acquisitions, weather context and available field records. The large ZIP is on Drive; it is not stored in Git. NDCI masks remain exploratory proxy labels. The downloader contains no mask generation, hypothesis analysis or model training.

## Earlier RGB study

- [Data understanding](checkin1/reports/data_understanding_01.md)
- The current RGB/heatmap collection is useful for image and representation experiments, but its heatmaps are RGB-derived pseudo-targets, not independent HAB labels. A genuine segmentation claim needs independent masks or validated observations.

## Planned sequence

1. Reconcile image, site, date, and source metadata.
2. Secure or construct defensible labels and document provenance.
3. Freeze site/date-held-out splits shared with the team.
4. Test spatial coherence, then compare baseline, Ising/Potts, and edge-aware alternatives against TV/CRF.
5. Add spectral and environmental consistency only when the required calibrated inputs and temporal matches are available.
6. Treat physically constrained adversarial robustness as a later extension.


## Check-in 4 — five-lake spatial-loss study

[Experiment story, task-specific code, results and figures](checkin4/README.md)
