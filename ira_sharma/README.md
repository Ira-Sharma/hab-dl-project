# Ira Sharma — physics-guided spatial priors for algal-bloom mapping (H1–H3)

> **Final, complete version: [`full_progress/`](full_progress/README.md)** — the step-by-step notebook
> ([`BloomWatch_full_progress.ipynb`](full_progress/BloomWatch_full_progress.ipynb)), the training code, all result tables,
> every figure, the final slides and the report. Dataset:
> [kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data](https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data).
>
> Earlier check-ins are archived as they were presented in [`checkins/`](checkins/).

| Folder | Content |
|---|---|
| [`full_progress/`](full_progress/README.md) | Hypotheses, initial and final approach, results, code, figures, slides, report |
| [`checkins/checkin1/`](checkins/checkin1/) | SIT-FUSE / MODIS physics pilot (first H1 test) |
| [`checkins/checkin2/`](checkins/checkin2/) | Clear Lake Sentinel-2 data and preliminary H1 |
| [`checkins/checkin3/`](checkins/checkin3/) | Five-lake data and first workflow |
| [`checkins/checkin4/`](checkins/checkin4/README.md) | First H2/H3 training, loss and weight ablations, sparse-label pilot |
| [`checkins/checkin5/`](checkins/checkin5/README.md) | Controls, loss/λ ablations, many seeds |
| `logs/` | Experiment log |

---

## Earlier notes (from Check-ins 1–4)

To establish what the checked-in data can and cannot support before fitting a model.

## Check-in 1 — SIT-FUSE physics pilot

- [Physics-track notebook](checkins/checkin1/HAB_physicstrack.ipynb)
- [Data understanding](checkins/checkin1/reports/data_understanding_01.md)

## Check-in 2 — Clear Lake multimodal data — 2021–2025

- **[Dataset download, file guide and downloader instructions](checkins/checkin2/clear_lake/README.md)**
- **[Data-only Clear Lake downloader](checkins/checkin2/clear_lake/ClearLake_pipeline.py)**
- **[Preliminary H1 results and limitations](checkins/checkin2/reports/clear_lake_preliminary_2026-11-06.md)**

The shared package contains 60 monthly selected Sentinel-2 acquisitions, weather context and available field records. The large ZIP is on Drive; it is not stored in Git. NDCI masks remain exploratory proxy labels. The downloader contains no mask generation, hypothesis analysis or model training.

## Earlier RGB study

- [Data understanding](checkins/checkin1/reports/data_understanding_01.md)
- The current RGB/heatmap collection is useful for image and representation experiments, but its heatmaps are RGB-derived pseudo-targets, not independent HAB labels. A genuine segmentation claim needs independent masks or validated observations.

## Planned sequence

1. Reconcile image, site, date, and source metadata.
2. Secure or construct defensible labels and document provenance.
3. Freeze site/date-held-out splits shared with the team.
4. Test spatial coherence, then compare baseline, Ising/Potts, and edge-aware alternatives against TV/CRF.
5. Add spectral and environmental consistency only when the required calibrated inputs and temporal matches are available.
6. Treat physically constrained adversarial robustness as a later extension.


## Check-in 4 — five-lake spatial-loss study

[Experiment story, task-specific code, results and figures](checkins/checkin4/README.md)
