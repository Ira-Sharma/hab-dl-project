# Can neighbouring pixels help map algal blooms?
**Physics-guided spatial priors for Sentinel-2 bloom segmentation — full progress of the physics track (H1–H3)**

Ira Sharma · Deep Learning course project, Group 31

Algal blooms appear in satellite images as patches of water. This track maps candidate bloom pixels in five lakes from
Sentinel-2 and tests whether a statistical-physics prior, *“neighbouring pixels should agree”* (the Ising model),
improves a U-Net — with all labels, with only 0.1 % of the labels, and on a lake the model has never seen.

**Start here: [`BloomWatch_full_progress.ipynb`](BloomWatch_full_progress.ipynb)** — every step in order, with the code,
the figures and the numbers. Its outputs are saved, so it can be read on GitHub without running it.

**Dataset:** [kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data](https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data)
— 1,114 Sentinel-2 L2A scenes of five lakes (Clear Lake, Dianchi, N. Okeechobee, N. Taihu, W. Erie), 2021–2025,
bands B2–B8, B11 + scene classification layer on a 60 m grid.

---

## 1. Proposed main hypotheses

| | Hypothesis |
|---|---|
| **H1** | Bloom labels form patches: neighbouring 60 m pixels share a label far more often than chance. |
| **H2** | A loss that penalises different predictions on neighbouring water pixels improves the U-Net, most when labels are scarce. |
| **H3** | An edge-aware version, which smooths less where neighbouring pixels look different, keeps real bloom edges and beats H2. |

$E$ = horizontal and vertical pairs of usable water pixels, $p_i$ = predicted bloom probability, $d_{ij}$ = reflectance
difference over the six input bands, λ chosen on validation:

$$L_0 = \text{BCE} + (1-\text{Dice}) \quad (\text{BCE for leave-one-lake-out})$$

$$L_{\mathrm{H2}} = L_0 + \lambda \frac{1}{|E|}\sum_{(i,j)\in E}|p_i-p_j|, \qquad
L_{\mathrm{H3}} = L_0 + \lambda \frac{\sum_{E} w_{ij}|p_i-p_j|}{\sum_{E} w_{ij}},\quad w_{ij}=\exp\left(-\frac{d_{ij}^2}{2\sigma^2}\right)$$

H1 uses the neighbour disagreement $D$ = share of pairs in $E$ with different labels, real vs shuffled labels.

## 2. Initial thought about the approach

* From the literature: H1/H2 from the Ising (1925) and Potts (1952) models used as image priors (Geman & Geman 1984);
  H3 from edge-aware smoothing (total variation, graph cuts, dense CRFs); a physics-guided chlorophyll forecasting model
  with a soft physics loss as precedent; the NDCI label (Mishra & Mishra 2012).
* I first also proposed **H4 — robustness** to physically plausible adversarial perturbations. I dropped it: the data and
  labels are already noisy (proxy labels, thin cloud and haze, mixed 60 m shore pixels), so synthetic adversarial
  perturbations add little. I kept the time for H1–H3.
* First plan (Check-ins 1–4, [`../checkins/`](../checkins/)): H1 on MODIS reference maps, then Clear Lake; then H2/H3
  with all labels, λ = 1 and one seed. Those runs changed little and were within run-to-run noise.

## 3. Refined / final approach

* **Data:** 1,114 scenes, five lakes, 60 m. Label NDCI = (B5 − B4)/(B5 + B4) ≥ 0.10; B4 and B5 are never inputs
  (the six inputs rebuild NDCI only to R² 0.61–0.84, so no label leak).
* **Model:** U-Net with a ResNet-18 encoder (ImageNet blue/green filters for B2/B3), 32 × 32 crops (better than 64 × 64),
  16 epochs, best-validation epoch, cutoff 0.5. Controls show it learns from our labels, not just from ImageNet.
* **Splits:** per-lake (new scenes), yearwise (train 2021–23, validate 2024, test 2025), leave-one-lake-out (new lake).
* **0.1 % labels (new):** besides all labels, a fixed random 0.1 % of training pixels; the H2/H3 term uses every water pixel.
* **Fair comparison:** base loss and λ chosen on validation per case; results as paired change vs Baseline with 95 % CIs
  over up to 22 seed-runs (~3,900 training runs in total, Kaggle 2×T4 and Plaksha HPC).
* **New finding:** 0.1 % of labels is nearly as good as all of them — Baseline macro-F1 0.81 / 0.79 / 0.70 vs
  0.82 / 0.80 / 0.70 (per-lake / yearwise / LOLO).

## 4. Result

| Hypothesis | Support | Evidence |
|---|---|---|
| **H1** · labels form patches | **Supported** | 1.9 % vs 10.3 % neighbour disagreement (real vs 1,000 shuffles per scene); 1,111 / 1,112 scenes; every lake |
| **H2** · neighbour agreement | **Partly supported** | 0.1 % labels, yearwise: macro-F1 +1.7 [+0.3, +3.1] pp, IoU +1.7 [+0.2, +3.3] pp. All labels: not significant (LOLO +3.2 / +4.0 pp, promising, 3 seed-runs) |
| **H3** · edge-aware | **Not beyond H2** | 0.1 % labels, yearwise: macro-F1 +1.5 [+0.1, +2.8] pp, IoU +1.3 [−0.1, +2.8] pp (not significant); never better than H2 |
| **H4** · robustness | Not tested | Dropped: data and labels already noisy |
| **New:** 0.1 % labels | **Finding** | Baseline 0.81 / 0.79 / 0.70 with 0.1 % vs 0.82 / 0.80 / 0.70 with all labels |

![Summary of every H2 and H3 result](figures/summary_forest.png)

---

## Folder contents

| Path | What it is |
|---|---|
| `BloomWatch_full_progress.ipynb` | The step-by-step notebook (14 sections). Runs on CPU in about a minute; outputs saved. |
| `bloomwatch/experiment.py` | **The training code**, exactly as used for every run: data reading and NDCI labels, crops, 0.1 % masks, the U-Net, base losses, the H2/H3 spatial term, training loop, evaluation, and the stage definitions. |
| `bloomwatch/pooled.py` | Pools all runs, pairs each H2/H3 run with its same-seed Baseline, and computes the 95 % CIs. |
| `bloomwatch/figures.py` | Every figure (`python -m bloomwatch.figures` writes all of them to `figures/`). |
| `results/runs/` | `all_runs.csv` of every training stage (test and validation scores per lake, seed and arm). |
| `results/analysis/` | H1 per-scene tables (incl. 1,000 shuffles), leak check, learning controls, crop size, H3 edge weights. |
| `results/errormap_preds/` | Reference, Baseline, H2 and H3 predictions of the error-map test scenes. |
| `manifests/` | The frozen train / validation / test split of every lake and split, as used by the runs. |
| `figures/` | All figures of the final slides (regenerated by the notebook); `figures/static/` = hand-made diagrams. |
| `scripts/data_analysis/` | Analyses that read the raw Kaggle zip: H1 (`h1_five_lakes.py`, `h1_shuffles1000.py`), leak check, H3 edge weights. |
| `scripts/kaggle/`, `scripts/hpc/` | How the GPU runs were launched (Kaggle kernels, Slurm). |
| `scripts/build_notebook.py` | Rebuilds the notebook from source. |
| `docs/` | Final slides, the short track talk, the written report and the short summary. |

## How to run

```bash
cd ira_sharma/full_progress
pip install -r requirements.txt
jupyter notebook BloomWatch_full_progress.ipynb      # or: python -m bloomwatch.figures
```

Re-training needs a GPU and the Kaggle dataset; see section 14 of the notebook.

## Limitations

The label is an NDCI chlorophyll proxy, not a field-confirmed bloom or toxicity label. All-labels per-lake and LOLO have
3 seed-runs and 0.1 % LOLO 7 (to be completed to 22). 16 epochs (an earlier study showed +0.02–0.03 macro-F1 by
32 epochs). Trained model weights are not stored (every run is reproducible from the code, seeds and manifests).
