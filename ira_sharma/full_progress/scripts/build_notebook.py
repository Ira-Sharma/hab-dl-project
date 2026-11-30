"""Write BloomWatch_full_progress.ipynb (the step-by-step notebook of the full project).

  python scripts/build_notebook.py                     # from full_progress/
  jupyter nbconvert --to notebook --execute --inplace BloomWatch_full_progress.ipynb

The notebook runs on a CPU in about a minute: it reads only results/, manifests/ and the bloomwatch/ package.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)})


def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n').splitlines(keepends=True)})


KAGGLE = 'https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data'

# ===================================================================================================== intro
md(f"""
# Can neighbouring pixels help map algal blooms?
### Physics-guided spatial priors for Sentinel-2 bloom segmentation — full progress

**Ira Sharma** · Deep Learning course project, Group 31 · physics track (H1–H3)

Algal blooms appear in satellite images as **patches** of water. This track maps candidate bloom pixels in five lakes
from Sentinel-2 and tests whether a statistical-physics prior, *“neighbouring pixels should agree”* (the Ising model),
improves a U-Net — with all labels, with only **0.1 %** of the labels, and on a lake the model has never seen.

| | |
|---|---|
| **Dataset (Kaggle)** | [{KAGGLE.split('://')[1]}]({KAGGLE}) — 1,114 Sentinel-2 L2A scenes, five lakes, 2021–2025, 8 bands + SCL at 60 m |
| **Code** | `bloomwatch/experiment.py` (the exact training script of every run), `bloomwatch/pooled.py` (statistics), `bloomwatch/figures.py` (every figure) |
| **Results** | `results/` — run tables of ~3,900 training runs, analysis tables, error-map predictions |
| **Runs on** | CPU, about one minute. Training itself needs a GPU (Kaggle 2×T4 / Plaksha HPC); see the last section |

**Contents**
1. Hypotheses and the initial approach
2. Data and data analysis
3. Preprocessing
4. H1 — do bloom labels form patches?
5. Checks before training: label leakage
6. Model and losses (H2, H3), with a CPU demo
7. Is the model learning? Crop size
8. Splits, label budgets and a new finding (0.1 % of labels)
9. Choosing the base loss and λ
10. Results: H2 and H3 vs Baseline
11. Error maps
12. Why H3 did not beat H2
13. Summary: support for each hypothesis
14. Reproducing the training runs (GPU)
""")

code("""
import inspect, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

warnings.filterwarnings('ignore')
ROOT = Path.cwd() if (Path.cwd() / 'bloomwatch').is_dir() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
pd.set_option('display.precision', 3)

from bloomwatch import figures as FF      # loads every run table and computes the pooled statistics
from bloomwatch import pooled as P

def show(path, width=1100):
    display(Image(filename=str(path), width=width))

def source(fn):
    display(Markdown('```python\\n' + inspect.getsource(fn) + '\\n```'))

print('training runs loaded:', sum(len(v) for v in FF.D.values() if isinstance(v, pd.DataFrame)))
""")

# ===================================================================================================== 1
md(r"""
## 1. Hypotheses and the initial approach

### 1.1 Proposed main hypotheses

| | Hypothesis | Test |
|---|---|---|
| **H1** | Bloom labels form patches: neighbouring 60 m pixels share a label far more often than chance (like aligned spins in an Ising model). | Neighbour disagreement of the real labels vs the same labels randomly shuffled. |
| **H2** | A loss that penalises different predictions on neighbouring water pixels improves the U-Net, most when labels are scarce. | Baseline loss + λ · neighbour term; paired comparison with the Baseline. |
| **H3** | An edge-aware version, which smooths less where neighbouring pixels look different, keeps real bloom edges and beats H2. | Same, each neighbour pair weighted by its reflectance similarity. |

**Losses.** $E$ = horizontal and vertical pairs of usable water pixels, $p_i$ = predicted bloom probability,
$d_{ij}$ = reflectance difference of the two pixels over the six input bands.

$$L_0 = \text{BCE} + (1 - \text{Dice}) \quad(\text{plain BCE for leave-one-lake-out})$$

$$L_{\mathrm{H2}} = L_0 + \lambda\,\frac{1}{|E|}\sum_{(i,j)\in E} |p_i - p_j|$$

$$L_{\mathrm{H3}} = L_0 + \lambda\,\frac{\sum_{(i,j)\in E} w_{ij}\,|p_i - p_j|}{\sum_{(i,j)\in E} w_{ij}}, \qquad w_{ij} = \exp\!\left(-\frac{d_{ij}^2}{2\sigma^2}\right)$$

The neighbour term needs **no labels**, so it also acts on unlabelled water pixels — which is why it should help most
when labels are scarce. λ is chosen on validation.

H1 is measured with the neighbour disagreement

$$D = \frac{\#\{(i,j)\in E : y_i \ne y_j\}}{|E|}, \qquad \mathbb{E}[D_{\text{shuffled}}] = \frac{2k(n-k)}{n(n-1)}$$

for $n$ water pixels of which $k$ are bloom.

### 1.2 Initial thought about the approach (from the literature)

* **H1, H2** come from statistical physics: the Ising (1925) and Potts (1952) models, where neighbouring states prefer to
  agree, used as image priors by Geman & Geman (1984).
* **H3** comes from edge-aware smoothing: total variation (Rudin et al. 1992), graph cuts (Boykov & Jolly 2001) and dense
  CRFs (Krähenbühl & Koltun 2011), which smooth less across image edges.
* A physics-guided chlorophyll forecasting model (ConvLSTM with a soft advection–diffusion loss, ICLR 2026 submission)
  showed that a physical law can be added as a **soft loss term**; mine is a spatial one.
* The label is **NDCI ≥ 0.10** (Mishra & Mishra 2012), a chlorophyll proxy; point-supervision and core-set papers
  (Bearman et al. 2016; Tang et al. 2018; Sener & Savarese 2018) motivated training from very few labels.
* I first also proposed **H4 — robustness**: physically plausible adversarial perturbations to train a more robust model.
  I dropped it: the data are already noisy (proxy labels, thin cloud and haze, mixed 60 m shore pixels), so the model
  already trains on natural perturbations and synthetic adversarial ones add little. I kept the time for H1–H3.
* First plan (Check-ins 1–4, see `../checkins/`): H1 on MODIS reference maps, then on Clear Lake; then H2/H3 with all
  labels, λ = 1 and one seed. Those runs changed little and single-seed differences were within run-to-run noise,
  which led to the refined approach below (many seeds, validation-chosen loss and λ, controls, 0.1 % labels).
""")

# ===================================================================================================== 2
md(f"""
## 2. Data and data analysis

**Download:** [{KAGGLE}]({KAGGLE}) (`bloomwatch_full_data/images/<lake>/*.tif`).
Google Earth Engine export of Sentinel-2 surface reflectance (L2A): bands B2–B8, B11 and the scene classification
layer (SCL) on a 60 m grid. A scene is kept when it covers ≥ 95 % of the lake box and ≥ 85 % of the lake water is clear.
The split manifests used by every run are in `manifests/`.
""")
code("""
scenes = FF.scene_table()
lake_tab = scenes.groupby('lake').agg(scenes=('filename', 'size'), first=('date', 'min'), last=('date', 'max'),
                                      median_water_px=('usable', 'median'))
lake_tab[['first', 'last']] = lake_tab[['first', 'last']].apply(lambda c: c.dt.strftime('%Y-%m-%d'))
lake_tab['image (px)'] = ['390 × 319', '746 × 435', '555 × 614', '517 × 679', '704 × 712']
lake_tab.index = [FF.LAKE[l] for l in lake_tab.index]
lake_tab.loc['Total', 'scenes'] = lake_tab.scenes.sum()
display(lake_tab.astype(object).fillna(''))
show(FF.fig_lakes_rgb())
""")
md("""
### Data analysis: blooms follow a yearly cycle
Candidate-bloom share = share of usable water pixels with NDCI ≥ 0.10, one dot per scene; right: median by month.
""")
code("""
path, stats = FF.fig_seasonal()
show(path)
pd.DataFrame(stats).T
""")
md("""
* The bloom share is low in Jan–Mar and highest in Jul–Oct, every year in every lake; a single yearly sine wave explains
  a large part of the scene-to-scene variance (R² above).
* Lakes differ strongly (median bloom share from ~96 % in Dianchi to < 1 % in W. Erie).
* **Consequence:** every split trains and tests on full years (all seasons), and the main score is macro-F1, which weighs
  bloom and water equally because bloom can be rare or dominant.
""")

# ===================================================================================================== 3
md("""
## 3. Preprocessing

* **Water** = SCL code 6 with valid B4/B5, minus a 1-pixel shore ring (`usable`).
* **Label**: bloom if NDCI = (B5 − B4)/(B5 + B4) ≥ 0.10. **B4 and B5 are never model inputs**; the model sees
  B2, B3, B6, B7, B8, B11.
* **Training crops**: 8 random 32 × 32 px crops (1.9 km) per scene; with 0.1 % labels each crop is centred on a
  labelled pixel.
* **0.1 % labels**: a fixed random 0.1 % of each training scene's water pixels (same mask for every arm and seed).

The code below is the exact code used in every run (`bloomwatch/experiment.py`).
""")
code("""
import bloomwatch.experiment as E      # importing does not train anything
source(E.read_ndci)
source(E.sparse_labels)
""")
code("""
path, scene = FF.fig_preproc()
print('scene:', scene)
show(path)
pd.DataFrame({'Band': ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11'],
              'Name': ['Blue', 'Green', 'Red', 'Red edge 1', 'Red edge 2', 'Red edge 3', 'NIR', 'SWIR 1'],
              'Wavelength (nm)': [490, 560, 665, 705, 740, 783, 842, 1610],
              'Use': ['input', 'input', 'label only', 'label only', 'input', 'input', 'input', 'input']}).set_index('Band').T
""")

# ===================================================================================================== 4
md("""
## 4. H1 — do bloom labels form patches?

For every scene, the labels are shuffled **1,000 times** over the same water pixels (same number of bloom pixels) and
the median disagreement of the shuffles is compared with the real labels
(`scripts/data_analysis/h1_shuffles1000.py`, run on the full Kaggle data; its output is `results/analysis/h1_scenes_shuffles1000.csv`).
""")
code("""
path, (d_real, d_shuf, scene) = FF.fig_h1_shuffle()
print(f'{scene}: real labels {d_real:.1f}% of neighbour pairs disagree, one shuffle {d_shuf:.1f}%')
show(path, 800)
table, stats = FF.h1_shuffle_table()
print(stats)
table
""")
code("""
show(FF.fig_h1()[0], 700)
""")
md("""
**H1 is supported.** Real labels disagree ~5× less than shuffled ones on every lake (1.9 % vs 10.3 % over all scenes),
in 1,111 of 1,112 scenes with both classes, and in 1,110 scenes below *every one* of the 1,000 shuffles.
Labels form patches, so a neighbour prior is worth trying.
""")

# ===================================================================================================== 5
md("""
## 5. Checks before training: do the input bands leak the label?

NDCI is built from B4 and B5, which are removed from the inputs. Can the six remaining bands rebuild NDCI anyway?
Gradient boosting on held-out (2025) pixels (`scripts/data_analysis/leak_reference.py`):
""")
code("""
show(FF.fig_leak(), 850)
""")
md("""
The six inputs explain R² 0.61–0.84 of NDCI — well below a 0.95 leak line — while the real label bands B4 + B5 explain
0.91–0.99 (95 % scene-bootstrap CIs do not overlap). **No leak; all six bands are kept.**
""")

# ===================================================================================================== 6
md("""
## 6. Model and losses

U-Net with a ResNet-18 encoder (He et al. 2016; Ronneberger et al. 2015). ImageNet has only RGB, so only the blue and
green filters are reused (for B2, B3); B6, B7, B8, B11 start at zero and the decoder is random. 16 epochs; the epoch with
the best validation macro-F1 is kept; bloom if probability ≥ 0.5.
""")
code("""
show(ROOT / 'figures' / 'static' / 'architecture.png')
source(E.BloomUNet)
""")
code("""
source(E.bce_dice_loss)
source(E.bce_loss)
source(E.spatial_penalty)       # H2: edge_aware=False; H3: edge_aware=True
source(E.test_metrics)
""")
md("""
**CPU demo.** Build the model (random weights, so nothing is downloaded), run a forward pass on a batch of 32 × 32 crops,
and evaluate the H2 / H3 terms. Then the link between H1 and H2: the H2 term of a *perfect* prediction is exactly the
neighbour disagreement D of the label map, so it is small for the real (patchy) labels and large for shuffled ones.
""")
code("""
import torch
torch.manual_seed(0)
model = E.BloomUNet(pretrained=False).eval()
n_enc = sum(p.numel() for n, p in model.named_parameters() if n.startswith(('stem', 'enc')))
n_dec = sum(p.numel() for p in model.parameters()) - n_enc
print(f'encoder {n_enc/1e6:.1f} M parameters, decoder {n_dec/1e6:.1f} M')

x = torch.randn(4, 6, 32, 32)                          # 4 crops x 6 bands
usable = torch.ones(4, 32, 32, dtype=torch.bool)
with torch.no_grad():
    logits = model(x)
target = (torch.rand(4, 32, 32) > 0.5).float()
print('output', tuple(logits.shape),
      '| BCE+Dice', round(float(E.bce_dice_loss(logits, target, usable)), 3),
      '| H2 term', round(float(E.spatial_penalty(logits, x, usable, False, 1.0)), 4),
      '| H3 term', round(float(E.spatial_penalty(logits, x, usable, True, 0.5)), 4))

# H1 -> H2: the H2 term of a perfect prediction of the real vs the shuffled Clear Lake labels
a = np.load(ROOT / 'results/errormap_preds/dense/per_lake/clear_lake/case_assets.npz')
key = sorted({k.split('__')[0] for k in a.files})[0]
ref, use = a[f'{key}__ref'].astype(bool), a[f'{key}__usable'].astype(bool)
shuf = ref.copy(); vals = ref[use].copy(); np.random.default_rng(0).shuffle(vals); shuf[use] = vals
to_logits = lambda m: torch.tensor(np.where(m, 30.0, -30.0), dtype=torch.float32)[None]
u = torch.tensor(use)[None]
for name, m in (('real labels', ref), ('shuffled labels', shuf)):
    print(f'H2 term of a perfect prediction, {name}: {float(E.spatial_penalty(to_logits(m), None, u, False, 1.0)):.3f}')
""")

# ===================================================================================================== 7
md("""
## 7. Is the model learning from our labels? Which crop size?

Controls with 0.1 % labels: the pretrained U-Net *without* training (ImageNet encoder + random decoder), a frozen ImageNet
encoder (only the decoder learns), and full fine-tuning.
""")
code("""
path, rows = FF.fig_learning()
show(path, 950)
""")
md("""
* No training: 0.40–0.41 macro-F1 — the same as an all-water map.
* Frozen ImageNet encoder: 0.01–0.07 below fine-tuning.
* Fine-tuned: best in every split. **The model learns from our labels, not just from ImageNet.**
""")
code("""
show(FF.fig_crop(), 850)
""")
md("32 × 32 crops beat pixel-matched 64 × 64 crops in every setting (Baseline, seeds 1–3), so 32 × 32 is used everywhere.")

# ===================================================================================================== 8
md("""
## 8. Splits, label budgets and a new finding

| Split | Train | Validate | Test |
|---|---|---|---|
| Per-lake | random scenes | random scenes | random scenes |
| Yearwise | 2021–23 | 2024 | 2025 |
| LOLO (leave one lake out) | the 4 other lakes, 2021–23 | their 2024 scenes | the held-out lake, 2025 |

Validation and test scenes are always fully labelled. **Label budgets:** *all labels* (every usable water pixel of a
training scene) or *0.1 % labels* (≈ 6k–70k labelled pixels per fold). The label loss uses only the labelled pixels; the
H2/H3 term uses all water.
""")
code("""
rows = {}
for split in P.SPLITS:
    counts = pd.concat([pd.read_csv(f).split.value_counts() for f in sorted((ROOT / 'manifests' / split).glob('*/scene_split.csv'))], axis=1)
    tot = counts.sum(axis=1) if split != 'leave_one_lake_out' else counts.mean(axis=1)   # LOLO: mean over the 5 folds
    rows[FF.SPL[split]] = (100 * tot / tot.sum()).reindex(['train', 'validation', 'test']).round(1)
ratios = pd.DataFrame(rows).T
ratios['Train : Val : Test'] = ratios.astype(str).agg(' : '.join, axis=1)   # % of scenes
ratios
""")
code("""
path, out = FF.fig_coreset()
show(path, 650)
""")
md("""
**New finding — 0.1 % of labels is nearly enough.** The Baseline reaches 0.81 / 0.79 / 0.70 macro-F1 with 0.1 % of
labels vs 0.82 / 0.80 / 0.70 with all labels (per-lake / yearwise / LOLO). Neighbouring 60 m pixels repeat each other
(H1 seen from the training side), so a random 0.1 % acts like a core set.
""")

# ===================================================================================================== 9
md("""
## 9. Choosing the base loss and λ (validation only)

Validation macro-F1, mean ± SD over seeds 1–3 (LOLO: the held-out lake's 2021–24 scenes, never trained on).
""")
code("""
def fmt(v): return f'{v[0]:.3f} ± {v[1]:.3f}'
loss_rows = [{'case': f'{FF.COND[c]} · {FF.SPL[s]}', **{k: fmt(v) for k, v in vals.items()}, 'used': P.family(c, s)}
             for c, s, vals, best in FF.loss_table()]
display(pd.DataFrame(loss_rows).set_index('case'))
lam_rows = [{'case': f'{FF.SPL[s]} · {fam} + {m}', **{f'λ {k:g}': fmt(v) for k, v in vals.items()}, 'chosen λ': best}
            for s, m, fam, vals, best in FF.lambda_table()]
display(pd.DataFrame(lam_rows).set_index('case'))
print('0.1 % labels use the λ of the earlier sparse study:', P.SPARSE_LAM)
""")
md("""
BCE+Dice wins for per-lake and yearwise. For LOLO, BCE wins with 0.1 % labels and ties with all labels
(0.694 vs 0.696, far below the seed-to-seed spread), so LOLO uses BCE for both budgets.
""")

# ===================================================================================================== 10
md("""
## 10. Results: H2 and H3 vs the Baseline

Each **seed-run** trains Baseline, H2 and H3 with the same seed; its score is the five-lake average of test macro-F1 /
bloom IoU. The change is the paired difference H − Baseline per seed-run, with a 95 % Student-t CI over seed-runs;
**significant = the CI excludes 0**.
""")
code("""
source(P.t_ci)
pp = lambda v: '0.0' if abs(100 * v) < 0.05 else f'{100 * v:+.1f}'
rows = []
for c in FF.COND:
    for s in P.SPLITS:
        S, C = FF.SUM[(c, s)], FF.CI[(c, s)]
        r = {'case': f'{FF.COND[c]} · {FF.SPL[s]}', 'loss': P.family(c, s), 'seed-runs': S['avg']['Baseline']['n'],
             'Baseline F1 / IoU': f"{S['avg']['Baseline']['f1']:.3f} / {S['avg']['Baseline']['iou']:.3f}"}
        for m in ('H2', 'H3'):
            for k, name in (('f1', 'ΔF1'), ('iou', 'ΔIoU')):
                v = C[m][k]
                star = ' *' if v['lo'] > 0 or v['hi'] < 0 else ''
                r[f'{m} {name} (pp)'] = f"{pp(v['mean'])} [{pp(v['lo'])}, {pp(v['hi'])}]{star}"
        rows.append(r)
results = pd.DataFrame(rows).set_index('case')
results
""")
code("""
show(FF.fig_forest())
show(FF.fig_dots())
""")
code("""
LT = FF.lake_table()
per_lake = pd.DataFrame({f'{FF.COND[c]} · {FF.SPL[s]} · {m}':
                         {FF.LAKE.get(l, '5-lake average'): f"{LT[(c, s, m, l)]['mean']:+.1f}" +
                          (' ▲' if LT[(c, s, m, l)]['lo'] > 0 else ' ▼' if LT[(c, s, m, l)]['hi'] < 0 else '')
                          for l in FF.LAKES + ['avg']}
                         for c in FF.COND for s in P.SPLITS for m in ('H2', 'H3')})
per_lake.T   # change in test macro-F1 (pp); ▲/▼ = 95% CI excludes 0 (60 comparisons: descriptive)
""")
md("""
* **All labels:** no case is significant. All-labels LOLO has the largest mean gains (H2 +3.2 pp macro-F1, +4.0 pp IoU)
  but only 3 seed-runs, so its CI is wide: promising, not yet shown.
* **0.1 % labels, yearwise (22 seed-runs):** H2 +1.7 pp macro-F1 and +1.7 pp IoU, both significant; H3 +1.5 pp
  macro-F1 (significant), IoU not significant.
* The prior helps most where the Baseline is unstable (Dianchi with 0.1 % labels; W. Erie, where blooms are rare).
""")

# ===================================================================================================== 11
md("""
## 11. Error maps

One test scene per lake (seed 1): reference, Baseline and the better spatial arm for that lake, with the scene's
macro-F1 and bloom IoU. TP = bloom found, FP = false bloom, FN = missed bloom, TN = water correctly left clear.
Single scenes are illustrative only.
""")
code("""
show(FF.fig_errormaps('dense')[0])
show(FF.fig_errormaps('sparse0.001')[0])
""")

# ===================================================================================================== 12
md("""
## 12. Why H3 did not beat H2

H3's weight should be low on neighbour pairs that cross a real bloom edge and high inside patches
(`scripts/data_analysis/h3_edge_weights.py`):
""")
code("""
FF.h3_edge_table()
""")
md("""
* The edge weights drop at real label edges clearly only in Dianchi, N. Taihu and W. Erie.
* H3 also weakens smoothing *inside* patches, so it behaves like a weaker H2.
* Its edges come from the six input bands, while the label edge comes from B4/B5, which the model never sees.
* The spatial term is only 0.4–1.3 % of the total loss, so the maps change little.
""")

# ===================================================================================================== 13
md("""
## 13. Summary: support for each hypothesis

| Hypothesis | Support | Evidence |
|---|---|---|
| **H1** · labels form patches | **Supported** | 1.9 % vs 10.3 % neighbour disagreement (real vs 1,000 shuffles); 1,111 / 1,112 scenes; every lake |
| **H2** · neighbour agreement | **Partly supported** | 0.1 % labels, yearwise: macro-F1 +1.7 pp, IoU +1.7 pp (both significant). All labels: not significant (LOLO +3.2 / +4.0 pp, promising, 3 seed-runs) |
| **H3** · edge-aware | **Not beyond H2** | 0.1 % labels, yearwise: macro-F1 +1.5 pp (significant), IoU +1.3 pp (not). Same or below H2 in every case |
| **H4** · robustness | Not tested | Dropped: the data and labels are already noisy |
| **New:** 0.1 % labels | **Finding** | Baseline 0.81 / 0.79 / 0.70 with 0.1 % vs 0.82 / 0.80 / 0.70 with all labels |

**Take-away.** Bloom labels are spatially coherent; a neighbour-agreement prior helps when labels are scarce and the year
is new; the edge-aware version adds nothing beyond it; and a random 0.1 % of labels is nearly enough.

**Limitations / future work.** The label is an NDCI proxy, not a field-confirmed bloom; all-labels per-lake and LOLO have
3 seed-runs and 0.1 % LOLO 7 (to be completed to 22); 16 epochs (an earlier study showed +0.02–0.03 macro-F1 by
32 epochs); a dedicated 0.1 % λ grid and field chlorophyll-a validation remain.
""")

# ===================================================================================================== 14
md(f"""
## 14. Reproducing the training runs (GPU)

All runs use `bloomwatch/experiment.py` unchanged; a stage is chosen by header settings (`STAGE`, seeds, deadline …).

1. Download the [Kaggle dataset]({KAGGLE}) and the split manifests (`manifests/`).
2. **Kaggle (2×T4):** `python scripts/kaggle/make_kernels.py <stage>` writes a kernel folder (the experiment script with
   its settings prepended); push it with `kaggle kernels push -p scripts/kaggle/kernels/<stage>`.
3. **Slurm HPC:** `cd scripts/hpc && sbatch --job-name=<name> --time=04:00:00 job.sbatch <settings.json> <out-dir>`
   with `BLOOMWATCH_DATA` set to the unzipped dataset.
4. Each stage writes `stage_<NAME>_*/all_runs.csv`; copy them into `results/runs/` and re-run this notebook.

Every comparison pairs arms trained on the same GPU type. Runs per stage in `results/runs/`:
""")
code("""
names = {'loss': 'LOSS: all labels, base losses + λ grid', 'sparse': 'SPARSE_TA: 0.1 % labels + learning controls',
         'seeds': 'SEEDS: fresh seeds 4-6', 'claude': 'REGIMES: earlier 0.1 % study (Nov 20)', 'pilot': 'pilot rerun of REGIMES',
         'epochs': 'training-length study (16-epoch runs)', 'seeds22': 'SEEDS22: HPC top-up'}
pd.Series({names[k]: len(v) for k, v in FF.D.items() if isinstance(v, pd.DataFrame) and len(v)}, name='runs')
""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'cell-{i:02d}'
out = HERE / 'BloomWatch_full_progress.ipynb'
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print('wrote', out, len(cells), 'cells')
