"""BloomWatch improved H2/H3 experiments (NDCI >= 0.10).

Self-contained: runs on a Kaggle GPU kernel or locally (CUDA / Apple MPS / CPU).
Core definitions are ported verbatim from all-five-lakes-physics-checkin4.ipynb:
  cell 1  read_ndci (reference masks)          cell 8  crops, U-Net, initial state
  cell 9  masked_loss, validate_full_scenes    cell 35 test_metrics
  cell 40 estimate_spatial_scale, spatial_penalty
  cell 41 water_boundary, scene_boundary_f1    cell 58 perlake_fit (trainer)
  cell 61 b2_bce
New, all OFF by default (so defaults reproduce Ira's protocol):
  * lambda warm-up, * unlabeled target-lake crops for the spatial term only,
  * seed-specific initialization (same recipe as her seed 42),
  * validation-tuned probability cutoff (reported alongside the fixed 0.50),
  * scene-context input channels (pixel minus the scene's median SCL-water value, per band)
    for the reformulated arms CTX / H2ctx / H3ctx, H2/H3 priors unchanged at Ira's lambdas,
  * LOLO dev scenes (held-out lake 2021-2024, never trained on) scored after training,
  * BAND_SET: Ira's six bands (default) or one NDCI band added back (B4out / B5out).

Usage:  STAGE (and BAND_SET) are set by lines the launcher prepends ("STAGE = 'LOLO'"),
or by the environment variables BLOOMWATCH_STAGE / BLOOMWATCH_BAND_SET.
Stages: smoke, A, B (earlier experiments); LOLO, INDIST (scene context, Ira's bands);
BANDS (B4out / B5out sensitivity analysis).  BLOOMWATCH_SMOKE=1 runs a context stage
for one epoch on the locally available scenes.
"""
import copy
import gc
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

os.environ.setdefault('PYTORCH_NVML_BASED_CUDA_CHECK', '1')  # device checks via NVML: forked workers can use CUDA
# Check-in 5: deterministic GPU arithmetic (set before any CUDA/cuBLAS initialization).
DETERMINISTIC = bool(globals().get('DETERMINISTIC') or os.environ.get('BLOOMWATCH_DETERMINISTIC'))
DET_WARN_ONLY = bool(globals().get('DET_WARN_ONLY') or os.environ.get('BLOOMWATCH_DET_WARN_ONLY'))
if DETERMINISTIC:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, generate_binary_structure
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34

if DETERMINISTIC:  # forked workers inherit these process-wide settings
    torch.use_deterministic_algorithms(True, warn_only=DET_WARN_ONLY)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

STAGE = globals().get('STAGE') or os.environ.get('BLOOMWATCH_STAGE', 'smoke')
BAND_SET = globals().get('BAND_SET') or os.environ.get('BLOOMWATCH_BAND_SET', 'no_B4B5')
SMOKE = bool(globals().get('SMOKE') or os.environ.get('BLOOMWATCH_SMOKE'))
# Overnight stages (EPOCHS, REGIMES): set by the launcher's header lines or the environment.
SEEDS = list(globals().get('SEEDS') or [int(s) for s in os.environ.get('BLOOMWATCH_SEEDS', '42').split(',')])
DEADLINE_MIN = float(globals().get('DEADLINE_MIN') or os.environ.get('BLOOMWATCH_DEADLINE_MIN', 600))
RUN_TAG = globals().get('RUN_TAG') or os.environ.get('BLOOMWATCH_RUN_TAG', 'local')
WORKERS = int(globals().get('WORKERS') or os.environ.get('BLOOMWATCH_WORKERS', 0))  # 0: default_workers()
SCRIPT_SHA256 = globals().get('SCRIPT_SHA256', 'not set (local run)')
HARD_GRACE_MIN = 30  # bundles still running this long after the deadline are stopped
T0 = time.time()  # deadlines count from script start

# ---------------------------------------------------------------- configuration
ON_KAGGLE = Path('/kaggle/input').is_dir()
HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
if ON_KAGGLE:
    INPUT = Path('/kaggle/input')
    OUT = Path('/kaggle/working/bloomwatch_checkin5')
else:
    INPUT = Path(os.environ.get('BLOOMWATCH_DATA', Path.home() / 'BloomWatch_data' / 'sample'))
    OUT = Path(os.environ.get('BLOOMWATCH_OUT', HERE / 'runs_local'))
OUT.mkdir(parents=True, exist_ok=True)


def find_one(root, pattern):
    hits = sorted(root.rglob(pattern))
    assert hits, f'{pattern} not found under {root}'
    return hits[0]


SCENE_INDEX = find_one(INPUT, 'scene_index.csv')
IMAGES = SCENE_INDEX.parent / 'images'
MANIFESTS = (find_one(INPUT, 'manifests_root.txt').parent if ON_KAGGLE
             else HERE / 'kaggle_manifests')

DEVICE = torch.device(os.environ.get('BLOOMWATCH_DEVICE') or ('cuda' if torch.cuda.is_available()
                      else 'mps' if torch.backends.mps.is_available() else 'cpu'))
BAND_SETS = {'no_B4B5': (1, 2, 5, 6, 7, 8),  # B2, B3, B6, B7, B8, B11 (B4/B5 make the target)
             'B4out': (1, 2, 4, 5, 6, 7, 8),  # + B5: sensitivity analysis, one NDCI band is an input
             'B5out': (1, 2, 3, 5, 6, 7, 8)}  # + B4: sensitivity analysis, one NDCI band is an input
assert BAND_SETS['no_B4B5'] == (1, 2, 5, 6, 7, 8), "Ira's input bands"
_NAME_TO_POSITION = {'B2': 1, 'B3': 2, 'B4': 3, 'B5': 4, 'B6': 5, 'B7': 6, 'B8': 7, 'B11': 8}
if BAND_SET.startswith('no_B4B5-'):  # Check-in 5: Ira's bands minus the bands the band check flags, e.g. 'no_B4B5-B6'
    _dropped = {_NAME_TO_POSITION[name] for name in BAND_SET.split('-')[1:]}
    assert _dropped and _dropped <= set(BAND_SETS['no_B4B5']), f'Bad BAND_SET {BAND_SET!r}'
    BAND_SETS[BAND_SET] = tuple(b for b in BAND_SETS['no_B4B5'] if b not in _dropped)
assert BAND_SET in BAND_SETS, f'Unknown BAND_SET {BAND_SET!r}'
BAND_POSITIONS = BAND_SETS[BAND_SET]
N_BANDS = len(BAND_POSITIONS)
BAND_NAMES = {1: 'B2', 2: 'B3', 3: 'B4', 4: 'B5', 5: 'B6', 6: 'B7', 7: 'B8', 8: 'B11'}
PATCH_SIZE = 32
CROPS_PER_SCENE = 8
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
MODEL_PROB_CUTOFF = 0.50
CUTOFF_GRID = np.round(np.arange(0.30, 0.701, 0.05), 2)
NORM_SEED = 42  # normalization / sigma sampling stay fixed; only training randomness varies
LAKES = ['clear_lake', 'dianchi_lake', 'northern_lake_okeechobee', 'northern_taihu', 'western_lake_erie']
LOSS_FAMILY = {'leave_one_lake_out': 'BCE', 'per_lake': 'BCE+Dice', 'yearwise': 'BCE+Dice'}  # Batch 2
one_pixel = generate_binary_structure(2, 1)

# Scene-context stages (LOLO, INDIST, BANDS)
IRA_LAMBDA = {'leave_one_lake_out': {'H2': 0.1, 'H3': 3.0},  # Ira's Batch 2 validation-selected lambdas
              'per_lake': {'H2': 0.3, 'H3': 0.1}, 'yearwise': {'H2': 0.3, 'H3': 0.3}}
LOLO_H3_LAMBDAS = (3.0, 0.3)  # LOLO H3ctx: chosen per fold on the OTHER folds' dev scenes
METHODS = {  # method: (scene-context input channels, spatial prior, reflectance-guided prior)
    'Baseline': (False, False, False), 'H2': (False, True, False), 'H3': (False, True, True),
    'CTX': (True, False, False), 'H2ctx': (True, True, False), 'H3ctx': (True, True, True)}
SCREEN_SEED = 42
CONFIRM_SEEDS = {'LOLO': (7, 21, 1, 2026), 'INDIST': (7, 21, 1, 2026), 'BANDS': (7, 21)}
STAGE_SPLITS = {'LOLO': ('leave_one_lake_out',), 'INDIST': ('per_lake', 'yearwise'),
                'BANDS': ('leave_one_lake_out', 'per_lake', 'yearwise')}
SCORE_COLUMNS = ['split', 'lake', 'method', 'spatial_lambda', 'seed', 'val_macro_f1', 'dev_macro_f1']
CASES = {  # Ira's error-map scenes: results/batch2/<split>/<lake>/selected_cases.csv
    ('leave_one_lake_out', 'clear_lake'): ('ClearLake_pilot_60m_20250420_50277248.tif',
                                           'ClearLake_pilot_60m_20250702_5699e3a3.tif',
                                           'ClearLake_pilot_60m_20250925_b46b8628.tif'),
    ('leave_one_lake_out', 'dianchi_lake'): ('dianchi_S2_60m_20250326_9011ba35.tif',
                                             'dianchi_S2_60m_20250714_b21f7592.tif',
                                             'dianchi_S2_60m_20251206_93592afd.tif'),
    ('leave_one_lake_out', 'northern_lake_okeechobee'): ('okeechobee_S2_60m_20250206_db21602b.tif',
                                                         'okeechobee_S2_60m_20250308_03d77e34.tif',
                                                         'okeechobee_S2_60m_20250524_6daa8db8.tif'),
    ('leave_one_lake_out', 'northern_taihu'): ('taihu_S2_60m_20250815_54ed034a.tif',
                                               'taihu_S2_60m_20250904_0d9f4eb1.tif',
                                               'taihu_S2_60m_20251125_a6564f76.tif'),
    ('leave_one_lake_out', 'western_lake_erie'): ('erie_S2_60m_20250423_a8f979d0.tif',
                                                  'erie_S2_60m_20250902_8e566627.tif',
                                                  'erie_S2_60m_20251025_53e55ff8.tif'),
    ('per_lake', 'clear_lake'): ('ClearLake_pilot_60m_20231001_3c5d47cf.tif',
                                 'ClearLake_pilot_60m_20240806_4f0763ae.tif',
                                 'ClearLake_pilot_60m_20250620_87ce5785.tif'),
    ('per_lake', 'dianchi_lake'): ('dianchi_S2_60m_20240410_0623df62.tif', 'dianchi_S2_60m_20241216_d9dbf945.tif',
                                   'dianchi_S2_60m_20250805_9624b0d0.tif'),
    ('per_lake', 'northern_lake_okeechobee'): ('okeechobee_S2_60m_20230130_a5d692c3.tif',
                                               'okeechobee_S2_60m_20230311_f6d5f416.tif',
                                               'okeechobee_S2_60m_20231020_a3c4197a.tif'),
    ('per_lake', 'northern_taihu'): ('taihu_S2_60m_20231119_b4fbd0ce.tif', 'taihu_S2_60m_20250206_e912c636.tif',
                                     'taihu_S2_60m_20250706_5c3c52c2.tif'),
    ('per_lake', 'western_lake_erie'): ('erie_S2_60m_20210129_b0d1dcf9.tif', 'erie_S2_60m_20240915_fcbf01f6.tif',
                                        'erie_S2_60m_20250518_4505573b.tif'),
    ('yearwise', 'clear_lake'): ('ClearLake_pilot_60m_20250521_c5636d2a.tif',
                                 'ClearLake_pilot_60m_20250925_b46b8628.tif',
                                 'ClearLake_pilot_60m_20251202_80c4927b.tif'),
    ('yearwise', 'dianchi_lake'): ('dianchi_S2_60m_20250301_b7409c1a.tif', 'dianchi_S2_60m_20251024_1183a629.tif',
                                   'dianchi_S2_60m_20251216_66034c1b.tif'),
    ('yearwise', 'northern_lake_okeechobee'): ('okeechobee_S2_60m_20250419_2f4e02f8.tif',
                                               'okeechobee_S2_60m_20250914_ae4b9df6.tif',
                                               'okeechobee_S2_60m_20251220_d2e78efa.tif'),
    ('yearwise', 'northern_taihu'): ('taihu_S2_60m_20250820_4d394f8a.tif', 'taihu_S2_60m_20251009_d0511594.tif',
                                     'taihu_S2_60m_20251125_a6564f76.tif'),
    ('yearwise', 'western_lake_erie'): ('erie_S2_60m_20250423_a8f979d0.tif', 'erie_S2_60m_20250801_aa72c0d6.tif',
                                        'erie_S2_60m_20251020_339ff6ab.tif')}


_WORKER = {}  # inside a forked worker: its index (log prefix)


def log(*args):
    tag = (f'[w{_WORKER["index"]}]',) if 'index' in _WORKER else ()
    print(time.strftime('%H:%M:%S'), *tag, *args, flush=True)


# ---------------------------------------------------------------- reference masks (cell 1, verbatim logic)
def read_ndci(tiff_path):
    with rasterio.open(tiff_path) as src:
        if src.count != 9:
            raise ValueError(f'Expected 9 bands, found {src.count}: {tiff_path}')
        raw = src.read()
    red = raw[2].astype(np.float32)
    red_edge = raw[3].astype(np.float32)
    scl = raw[8]
    observed = (scl != 0) & (raw != 65535).all(axis=0)
    water = observed & (scl == 6) & (red > 0) & (red_edge > 0)
    p = np.pad(water, 1, constant_values=False)
    usable = water & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    ndci = np.full(water.shape, np.nan, dtype=np.float32)
    np.divide(red_edge - red, red_edge + red, out=ndci, where=usable)
    return ndci, usable, raw


SCENES = {}  # filename -> dict(image=uint16[N_BANDS,H,W], usable=bool[H,W], ref=bool[H,W], water_median)


def load_scene(lake, filename):
    if filename not in SCENES:
        ndci, usable, raw = read_ndci(IMAGES / lake / filename)
        image = raw[[b - 1 for b in BAND_POSITIONS]]
        # Scene context: per-band median over SCL-water pixels (no B4/B5-based screening).
        scl_water = (raw[8] == 6) & (raw != 65535).all(axis=0)
        median = np.median(image[:, scl_water], axis=1) if scl_water.any() else np.zeros(len(image))
        SCENES[filename] = dict(image=np.ascontiguousarray(image), usable=usable,
                                ref=usable & (ndci >= 0.10), water_median=median.astype(np.float32))
    return SCENES[filename]


def load_manifests():
    """All 15 saved fold manifests (Batch 3 scene_split.csv), keyed by (split, lake)."""
    # Located by search: uploaded archives may add a nesting level on Kaggle.
    folds = {}
    for path in sorted(MANIFESTS.rglob('scene_split.csv')):
        split, lake = path.parent.parent.name, path.parent.name
        if split in LOSS_FAMILY and lake in LAKES:
            assert (split, lake) not in folds, f'Duplicate manifest {path}'
            folds[(split, lake)] = pd.read_csv(path)
    return folds


def mask_gate(folds):
    """Regenerated masks must reproduce the saved per-scene pixel counts exactly."""
    rows = pd.concat(folds.values()).drop_duplicates('filename')
    available = {p.name for p in IMAGES.rglob('*.tif')}
    rows = rows.loc[rows.filename.isin(available)]
    bad = []
    for r in rows.itertuples(index=False):
        s = load_scene(r.lake, r.filename)
        if int(s['usable'].sum()) != r.usable_pixels or int(s['ref'].sum()) != r.positive_pixels_010:
            bad.append((r.filename, int(s['usable'].sum()), r.usable_pixels,
                        int(s['ref'].sum()), r.positive_pixels_010))
    log(f'Mask gate: {len(rows) - len(bad)}/{len(rows)} scenes match saved usable/positive counts')
    assert not bad, f'Mask mismatch (first 5): {bad[:5]}'
    return len(rows)


def dev_frame(folds, lake):
    """LOLO dev scenes: the held-out lake's 2021-2024 scenes (its yearwise train + validation rows).
    Labelled but never trained on in that fold; used for preregistered choices, never the 2025 test."""
    frame = folds[('yearwise', lake)]
    return frame.loc[frame.split.isin(['train', 'validation'])].drop_duplicates('filename')


def smoke_folds(folds):
    """LOCAL SMOKE ONLY: keep the locally available scenes and, where a split is empty, borrow one
    scene from another split so every code path runs. The numbers are meaningless."""
    available = {p.name for p in IMAGES.rglob('*.tif')}
    out = {}
    for key, frame in folds.items():
        frame = frame.loc[frame.filename.isin(available)].reset_index(drop=True)
        assert len(frame), f'No local scenes for {key}'
        for split in ['train', 'validation', 'test']:
            if not frame.split.eq(split).any():
                frame = pd.concat([frame, frame.iloc[[0]].assign(split=split)], ignore_index=True)
        out[key] = frame
    return out


# ---------------------------------------------------------------- simulated training conditions (REGIMES)
# Simulations, reported as such. Validation and test labels are always the real dense 60 m NDCI >= 0.10 masks.
CONDITIONS = {'dense': (None, None),  # Ira's data, unchanged
              'noise0.005': ('noise', 0.005), 'noise0.01': ('noise', 0.01),  # + Gaussian noise (reflectance)
              'sparse0.01': ('sparse', 0.01), 'sparse0.001': ('sparse', 0.001),  # labelled share of training pixels
              'coarse5': ('coarse', 5),  # training labels = 5 x 5-block majority (300 m from 60 m)
              'few0.2': ('few', 0.2),  # share of training scenes kept
              # Check-in 5 (label-fraction curve and label-shuffle control; same nested Bernoulli masks)
              'sparse0.0001': ('sparse', 0.0001), 'sparse0.1': ('sparse', 0.1),
              'shuffle0.001': ('shuffle', 0.001)}  # 0.1% labelled pixels, labels permuted among them
SIM_SEED = 20261120


def scene_rng(name, salt):
    """Fixed random stream per scene (or fold): part of the simulated data, identical for every seed and arm."""
    return np.random.default_rng([SIM_SEED, salt, int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')])


def noisy_image(image, filename, level):
    """Adds fixed Gaussian noise of `level` reflectance (x 10,000 DN) to every input band; no-data stays 65535.
    The NDCI labels come from B4/B5, which are not model inputs, so labels are unchanged."""
    z = scene_rng(filename, 1).standard_normal(image.shape, dtype=np.float32)
    out = np.clip(np.rint(image + np.float32(level * 10_000) * z), 0, 65534).astype(np.uint16)
    out[image == 65535] = 65535
    return out


def sparse_labels(usable, filename, fraction):
    """Fixed random share of usable pixels that keep their label; nested across fractions; at least one pixel."""
    u = scene_rng(filename, 2).random(usable.shape, dtype=np.float32)
    u[~usable] = 2.0
    labelled = u < fraction
    labelled.flat[np.argmin(u)] = True
    return labelled


def shuffled_labels(ref, labelled, filename):
    """Label-shuffle control (Check-in 5): the labelled pixels keep their positions and the scene keeps its number
    of positive labels, but which labelled pixels are bloom is randomly permuted (fixed per scene: salt 4, the same
    for every seed and arm). Unlabelled pixels never enter the data loss."""
    out = ref.copy()
    values = out[labelled]
    out[labelled] = values[scene_rng(filename, 4).permutation(values.size)]
    return out


def block_majority(ref, usable, k):
    """Coarse labels: each k x k block (from the raster origin) takes the majority label of its usable pixels
    (ties count as bloom); returned on usable pixels only."""
    h, w = ref.shape
    H, W = -(-h // k) * k, -(-w // k) * k
    pos, cnt = np.zeros((H, W), np.int32), np.zeros((H, W), np.int32)
    pos[:h, :w], cnt[:h, :w] = ref & usable, usable
    p = pos.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    c = cnt.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    block = (2 * p >= c) & (c > 0)
    return np.repeat(np.repeat(block, k, axis=0), k, axis=1)[:h, :w] & usable


def few_subset(frame, fraction, key):
    """Fixed random subset of training scenes: round(fraction x n), at least 4 (all when fewer), date order kept."""
    n = len(frame)
    k = min(n, max(4, int(round(fraction * n))))
    return frame.iloc[np.sort(scene_rng(key, 3).choice(n, k, replace=False))].reset_index(drop=True)


# ---------------------------------------------------------------- data (cell 8, verbatim logic)
class Fold:
    def __init__(self, split, lake, frame, target_pool=None, dev_frame=None, condition='dense'):
        self.split, self.lake, self.condition = split, lake, condition
        kind, level = CONDITIONS[condition]
        order = lambda f: f.sort_values(['date_utc', 'filename']).reset_index(drop=True)
        self.frames = {k: order(frame.loc[frame.split.eq(k)]) for k in ['train', 'validation', 'test']}
        if kind == 'few':
            self.frames['train'] = few_subset(self.frames['train'], level, f'{split}/{lake}')
        if dev_frame is not None:  # LOLO only: held-out lake 2021-2024, scored once after training
            assert not set(dev_frame.filename) & set(frame.filename), 'dev scenes overlap the fold'
            self.frames['dev'] = order(dev_frame)
        self.scenes = {k: [self._scene(r) for r in v.itertuples(index=False)] for k, v in self.frames.items()}
        if kind == 'noise':  # every scene: the noisy imagery is the data (normalization and sigma included)
            for s in [s for scenes in self.scenes.values() for s in scenes]:
                s['image'] = noisy_image(s['image'], s['filename'], level)
        for s in self.scenes['train']:
            s['anchors'] = np.flatnonzero(s['usable']).astype(np.int32)  # normalization samples: all usable
            if kind in ('sparse', 'shuffle'):  # loss on labelled pixels, crops centred on them; priors see all usable
                s['labelled'] = sparse_labels(s['usable'], s['filename'], level)
                s['crop_anchors'] = np.flatnonzero(s['labelled']).astype(np.int32)
                if kind == 'shuffle':  # new array: the shared scene cache keeps the real labels
                    s['ref'] = shuffled_labels(s['ref'], s['labelled'], s['filename'])
            elif kind == 'coarse':
                s['ref'] = block_majority(s['ref'], s['usable'], level)
        # Unlabeled target-lake imagery (2021-2023 only). Labels are never attached.
        self.target = []
        if target_pool is not None:
            assert pd.to_datetime(target_pool.date_utc).dt.year.le(2023).all()
            for r in order(target_pool).itertuples(index=False):
                s = load_scene(r.lake, r.filename)
                self.target.append(dict(image=s['image'], usable=s['usable'], water_median=s['water_median'],
                                        anchors=np.flatnonzero(s['usable']).astype(np.int32)))
        self.band_mean, self.band_std = self._normalization()
        self.sigma = self._spatial_scale()
        self.signature = hashlib.sha256(frame[['lake', 'filename', 'split']].sort_values(
            ['lake', 'filename']).to_csv(index=False).encode()).hexdigest()

    @staticmethod
    def _scene(r):
        s = load_scene(r.lake, r.filename)
        if not s['usable'].any():
            raise ValueError(f'Invalid image/mask pair: {r.filename}')
        return dict(s, lake=r.lake, filename=r.filename, date_utc=r.date_utc)

    def _normalization(self):
        rng = np.random.default_rng(NORM_SEED)
        samples = []
        for s in self.scenes['train']:
            ids = rng.choice(s['anchors'], min(1024, len(s['anchors'])), replace=False)
            samples.append(s['image'].reshape(len(BAND_POSITIONS), -1)[:, ids].astype(np.float32) / 10_000)
        sample = np.concatenate(samples, axis=1)
        return (sample.mean(axis=1).reshape(-1, 1, 1),
                sample.std(axis=1).clip(min=1e-6).reshape(-1, 1, 1))

    def normalize(self, raw, median=None):
        """Ira's per-band z-score. Given the scene's water median, also returns the context channels:
        pixel minus scene median on the same scale (zero at no-data pixels)."""
        x = (raw.astype(np.float32) / 10_000 - self.band_mean) / self.band_std
        nodata = (raw == 65535).any(axis=0)
        x[:, nodata] = 0
        x = np.clip(x, -8, 8)
        if median is None:
            return x
        m = np.asarray(median, np.float32).reshape(-1, 1, 1) / 10_000
        context = np.clip(x - np.clip((m - self.band_mean) / self.band_std, -8, 8), -8, 8)
        context[:, nodata] = 0
        return np.concatenate([x, context])

    def _spatial_scale(self):
        # estimate_spatial_scale (cell 40): training scenes only.
        ordered = self.frames['train']
        rng = np.random.default_rng(NORM_SEED)
        distances = []
        for indices in ordered.groupby('lake').indices.values():
            sample = indices[np.linspace(0, len(indices) - 1, min(24, len(indices)), dtype=int)]
            for i in sample:
                s = self.scenes['train'][i]
                x, usable = self.normalize(s['image']), s['usable']
                for a, b in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
                    eligible = np.flatnonzero(usable[a] & usable[b])
                    if not eligible.size:
                        continue
                    ids = rng.choice(eligible, min(128, eligible.size), replace=False)
                    xa = x[(slice(None), *a)].reshape(x.shape[0], -1)[:, ids]
                    xb = x[(slice(None), *b)].reshape(x.shape[0], -1)[:, ids]
                    d = np.sqrt(np.mean((xa - xb) ** 2, axis=0))
                    distances.append(d[np.isfinite(d) & (d > 0)])
        values = np.concatenate(distances) if distances else np.array([])
        assert values.size, 'No nonzero spectral distances in the training sample.'
        return max(float(np.median(values)), 1e-4)


class RandomWaterCrops(Dataset):
    """Cell 8 crops; `salt` separates the unlabeled target stream from the labeled one."""

    def __init__(self, fold, scenes, seed, epoch, labeled=True, salt=None, length=None, context=False,
                 patch=None, crops=None):
        self.fold, self.scenes, self.seed, self.epoch = fold, scenes, seed, epoch
        self.labeled, self.salt, self.context = labeled, salt, context
        self.patch = patch or PATCH_SIZE  # Check-in 5 crop-size ablation; defaults = Ira's 32 x 32, 8 per scene
        self.crops = crops or CROPS_PER_SCENE
        self.length = length or len(scenes) * self.crops

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.labeled:
            scene_id, _ = divmod(index, self.crops)
            rng = np.random.default_rng([self.seed, self.epoch, index])
        else:
            rng = np.random.default_rng([self.seed, self.epoch, index, self.salt])
            scene_id = int(rng.integers(len(self.scenes)))
        s = self.scenes[scene_id]
        usable = s['usable']
        h, w = usable.shape
        size = self.patch
        cy, cx = divmod(int(rng.choice(s.get('crop_anchors', s['anchors']))), w)
        y = int(np.clip(cy - size // 2, 0, h - size))
        x = int(np.clip(cx - size // 2, 0, w - size))
        sl = np.s_[y:y + size, x:x + size]
        target = s['ref'][sl].astype(np.float32) if self.labeled else np.zeros((size, size), np.float32)
        median = s['water_median'] if self.context else None
        labelled = s['labelled'][sl] if 'labelled' in s else usable[sl]  # loss mask (sparse labels only differ)
        return self.fold.normalize(s['image'][:, sl[0], sl[1]], median), target, usable[sl], labelled


# ---------------------------------------------------------------- model (cell 8, verbatim)
_RESIZE = {}


def _linear_resize_matrix(n_in, n_out, device, dtype):
    """(n_out, n_in) matrix of PyTorch's 1-D linear interpolation weights (align_corners=False), built by
    interpolating the identity on the CPU in float64. Bilinear = this matrix applied along H and along W."""
    key = (n_in, n_out, str(device), dtype)
    if key not in _RESIZE:
        eye = torch.eye(n_in, dtype=torch.float64)[None]  # channel c = unit impulse at position c
        weights = F.interpolate(eye, size=n_out, mode='linear', align_corners=False)[0]  # (n_in, n_out)
        _RESIZE[key] = weights.t().contiguous().to(device=device, dtype=dtype)
    return _RESIZE[key]


def resize_bilinear(x, size):
    """F.interpolate(x, size, 'bilinear', align_corners=False). With DETERMINISTIC (Check-in 5) the same
    interpolation is computed as two fixed matrix products, whose backward pass is deterministic on CUDA
    (upsample_bilinear2d's backward is not). Equal to F.interpolate up to float rounding (tested)."""
    if not DETERMINISTIC:
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    a_h = _linear_resize_matrix(x.shape[-2], int(size[0]), x.device, x.dtype)
    a_w = _linear_resize_matrix(x.shape[-1], int(size[1]), x.device, x.dtype)
    return torch.matmul(torch.matmul(a_h, x), a_w.t())


class UpBlock(nn.Module):
    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(incoming + skip, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = resize_bilinear(x, skip.shape[-2:])
        return self.conv(torch.cat((x, skip), dim=1))


ENCODERS = {'r18': (resnet18, ResNet18_Weights), 'r34': (resnet34, ResNet34_Weights)}  # same 64-512 widths


class BloomUNet(nn.Module):
    def __init__(self, pretrained, in_ch=6, encoder='r18'):
        super().__init__()
        self.in_ch, self.encoder = in_ch, encoder
        build, weights = ENCODERS[encoder]
        e = build(weights=weights.DEFAULT if pretrained else None)
        stem = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                stem.weight.zero_()
                stem.weight[:, 0].copy_(e.conv1.weight[:, 2])
                stem.weight[:, 1].copy_(e.conv1.weight[:, 1])
        self.stem = nn.Sequential(stem, e.bn1, e.relu)
        self.pool = e.maxpool
        self.enc1, self.enc2 = e.layer1, e.layer2
        self.enc3, self.enc4 = e.layer3, e.layer4
        self.up3 = UpBlock(512, 256, 128)
        self.up2 = UpBlock(128, 128, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.up0 = UpBlock(32, 64, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        s0 = self.stem(image)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.up3(self.enc4(s3), s3)
        z = self.up2(z, s2)
        z = self.up1(z, s1)
        z = self.up0(z, s0)
        return resize_bilinear(self.head(z), image.shape[-2:])[:, 0]


_INIT = {}


def initial_state(seed, in_ch=6, encoder='r18', pretrained=True):
    """Ira's recipe: torch.manual_seed(SEED); BloomUNet(pretrained=True).state_dict().
    Wider inputs reuse that exact state: the extra stem columns start at zero (only B2/B3, at input
    channels 0/1 in every layout, carry ImageNet filters), so initial predictions are unchanged.
    Check-in 5: encoder 'r34' (same recipe) and pretrained=False (from scratch: every weight random, drawn
    in the same order, so for a given seed the scratch and pretrained models share the decoder initialization).
    The default (r18, pretrained) keys and values are unchanged."""
    variant = () if (encoder, pretrained) == ('r18', True) else (encoder, pretrained)
    base, key = (seed, 6, *variant), (seed, in_ch, *variant)
    if base not in _INIT:
        torch.manual_seed(seed)
        _INIT[base] = copy.deepcopy(BloomUNet(pretrained=pretrained, encoder=encoder).state_dict())
    if key not in _INIT:
        state = copy.deepcopy(_INIT[base])
        w = state['stem.0.weight']
        assert not pretrained or not w[:, 2:].any(), "Ira's recipe: only the B2/B3 stem filters are nonzero"
        if not pretrained:  # from scratch: keep the random filters of the first in_ch channels (zeros beyond 6)
            extra = w.new_zeros(w.shape[0], max(0, in_ch - w.shape[1]), *w.shape[2:])
            state['stem.0.weight'] = torch.cat([w[:, :in_ch], extra], dim=1)
        elif in_ch == 2 * N_BANDS or BAND_POSITIONS[:2] == (1, 2):  # B2/B3 lead every earlier layout (unchanged)
            state['stem.0.weight'] = torch.cat([w[:, :2], w.new_zeros(w.shape[0], in_ch - 2, *w.shape[2:])], dim=1)
        else:  # Check-in 5 reduced band set without B2 or B3 leading: ImageNet filters go to B2/B3 wherever they are
            stem = w.new_zeros(w.shape[0], in_ch, *w.shape[2:])
            for band, source in ((1, 0), (2, 1)):  # B2 <- ImageNet blue (saved at 0), B3 <- green (saved at 1)
                if band in BAND_POSITIONS:
                    stem[:, BAND_POSITIONS.index(band)] = w[:, source]
            state['stem.0.weight'] = stem
        _INIT[key] = state
    return _INIT[key]


def check_init_identity(seed=SCREEN_SEED):
    """Largest initial-logit difference between this band set's layouts (with and without context
    channels) and Ira's 6-band model on the same bands (CPU, eval mode). Should be ~0."""
    x = torch.randn(2, 2 * N_BANDS, 32, 32, generator=torch.Generator().manual_seed(0))
    six = [BAND_POSITIONS.index(b) for b in BAND_SETS['no_B4B5']]
    outputs = {}
    with torch.no_grad():
        for in_ch, inputs in [(6, x[:, six]), (N_BANDS, x[:, :N_BANDS]), (2 * N_BANDS, x)]:
            model = BloomUNet(pretrained=False, in_ch=in_ch)
            model.load_state_dict(initial_state(seed, in_ch))
            outputs[in_ch] = model.eval()(inputs)
    return max(float((outputs[c] - outputs[6]).abs().max()) for c in (N_BANDS, 2 * N_BANDS))


# ---------------------------------------------------------------- losses (cells 9, 61, 40; verbatim)
def bce_dice_loss(logits, target, usable):
    logits, target = logits[usable], target[usable]
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return bce + (1 - dice)


def bce_loss(logits, target, usable):
    return F.binary_cross_entropy_with_logits(logits[usable], target[usable])


# Check-in 5 base losses. Every loss sees only the `usable` argument (= the labelled pixels under sparse labels).
def l1_loss(logits, target, usable):
    """Mean |sigmoid(logit) - label| over the labelled pixels."""
    return (logits[usable].sigmoid() - target[usable]).abs().mean()


def dice_loss(logits, target, usable):
    """1 - soft Dice over the labelled pixels (the Dice half of bce_dice_loss, same +1 smoothing)."""
    logits, target = logits[usable], target[usable]
    probability = logits.sigmoid()
    return 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)


BASE_LOSSES = {'L1': 'l1_loss', 'BCE': 'bce_loss', 'Dice': 'dice_loss', 'BCE+Dice': 'bce_dice_loss'}  # by name


def spatial_penalty(logits, inputs, usable, edge_aware, sigma):
    p = logits.sigmoid()
    numerator = logits.new_zeros(())
    denominator = logits.new_zeros(())
    for a, b in [(np.s_[:, :, :-1], np.s_[:, :, 1:]), (np.s_[:, :-1, :], np.s_[:, 1:, :])]:
        valid = usable[a] & usable[b]
        w = valid.to(p.dtype)
        if edge_aware:
            xa = inputs[(a[0], slice(None), *a[1:])]
            xb = inputs[(b[0], slice(None), *b[1:])]
            distance_sq = (xa - xb).square().mean(dim=1)
            w = w * torch.exp(-distance_sq / (2 * sigma ** 2))
        numerator = numerator + (w * (p[a] - p[b]).abs()).sum()
        denominator = denominator + w.sum()
    return numerator / denominator.clamp_min(1e-8)


# ---------------------------------------------------------------- evaluation (cells 9, 35, 41)
def test_metrics(tn, fp, fn, tp):
    bloom_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    water_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
    return {'macro_f1': (bloom_f1 + water_f1) / 2,
            'bloom_iou': tp / (tp + fp + fn) if tp + fp + fn else np.nan,
            'precision': tp / (tp + fp) if tp + fp else np.nan,
            'recall': tp / (tp + fn) if tp + fn else np.nan}


def water_boundary(mask, usable):
    edge = np.zeros_like(mask, dtype=bool)
    for a, b in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
        change = usable[a] & usable[b] & (mask[a] != mask[b])
        edge[a] |= change & mask[a]
        edge[b] |= change & mask[b]
    return edge


def scene_boundary_f1(pred, ref, usable):
    ref_edge = water_boundary(ref, usable)
    if not ref_edge.any():
        return np.nan
    pred_edge = water_boundary(pred, usable)
    if not pred_edge.any():
        return 0.0
    precision = binary_dilation(ref_edge, structure=one_pixel)[pred_edge].mean()
    recall = binary_dilation(pred_edge, structure=one_pixel)[ref_edge].mean()
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


@torch.inference_mode()
def scene_probabilities(model, fold, scene):
    model.eval()
    assert model.in_ch in (N_BANDS, 2 * N_BANDS), model.in_ch
    median = scene['water_median'] if model.in_ch == 2 * N_BANDS else None
    x = torch.from_numpy(fold.normalize(scene['image'], median)[None]).to(DEVICE)
    return model(x)[0].sigmoid().float().cpu().numpy()


def eval_items(fold, key, context):
    """Normalized inputs and masks of fold.scenes[key] on DEVICE, built once per fold (same values as
    scene_probabilities computes each time; the fold's evaluation scenes never change)."""
    cache = fold.__dict__.setdefault('eval_cache', {})
    if (key, context, str(DEVICE)) not in cache:
        cache[(key, context, str(DEVICE))] = [
            dict(scene=s, usable=torch.from_numpy(s['usable']).to(DEVICE), ref=torch.from_numpy(s['ref']).to(DEVICE),
                 x=torch.from_numpy(fold.normalize(s['image'], s['water_median'] if context else None)[None]).to(DEVICE))
            for s in fold.scenes[key]]
    return cache[(key, context, str(DEVICE))]


@torch.inference_mode()
def item_probabilities(model, item):
    model.eval()
    assert model.in_ch in (N_BANDS, 2 * N_BANDS), model.in_ch
    return model(item['x'])[0].sigmoid().float()


def roughness_terms(prob, usable):
    """Sum of |p_i - p_j| and the number of 4-neighbour pairs with both pixels usable (H2's unweighted term)."""
    total, pairs = prob.new_zeros(()), 0
    for a, b in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
        valid = usable[a] & usable[b]
        total = total + (prob[a] - prob[b]).abs()[valid].sum()
        pairs = pairs + valid.sum()
    return total, pairs


def validate_full_scenes(model, fold, cutoffs=(MODEL_PROB_CUTOFF,)):
    """Pooled validation counts at each cutoff (cell 9 logic; one forward pass per scene), plus the
    validation roughness: mean |p_i - p_j| over usable 4-neighbour pairs."""
    counts = torch.zeros((len(cutoffs), 4), dtype=torch.int64, device=DEVICE)
    rough, pairs = torch.zeros((), device=DEVICE), 0
    for item in eval_items(fold, 'validation', model.in_ch == 2 * N_BANDS):
        prob = item_probabilities(model, item)
        usable = item['usable']
        p, target = prob[usable], item['ref'][usable].long()
        for i, c in enumerate(cutoffs):
            counts[i] += torch.bincount(2 * target + (p >= c).long(), minlength=4)
        total, n_pairs = roughness_terms(prob, usable)
        rough, pairs = rough + total, pairs + n_pairs
    roughness = float(rough) / max(int(pairs), 1)
    out = []
    for tn, fp, fn, tp in counts.cpu().tolist():
        m = test_metrics(tn, fp, fn, tp)
        n = max(tn + fp + fn + tp, 1)
        out.append({'val_macro_f1': m['macro_f1'], 'val_bloom_iou': tp / max(tp + fp + fn, 1),
                    'val_predicted_positive_pct': 100 * (tp + fp) / n,
                    'val_reference_positive_pct': 100 * (tp + fn) / n, 'val_roughness': roughness})
    return out


def scene_counts(prob, item, cutoff):
    """(tn, fp, fn, tp) over usable pixels and the full-raster prediction mask at one cutoff."""
    pred = prob >= cutoff
    usable = item['usable']
    tn, fp, fn, tp = torch.bincount(2 * item['ref'][usable].long() + pred[usable].long(), minlength=4).tolist()
    return (tn, fp, fn, tp), pred


def test_full_scenes(model, fold, meta, cutoffs, key='test', keep=()):
    """Per-scene counts for fold.scenes[key]; probabilities of scenes named in `keep` come back as uint8."""
    rows, kept = [], {}
    for item in eval_items(fold, key, model.in_ch == 2 * N_BANDS):
        s = item['scene']
        prob = item_probabilities(model, item)
        if s['filename'] in keep:
            kept[s['filename']] = np.round(prob.cpu().numpy() * 255).astype(np.uint8)
        usable, ref = s['usable'], s['ref']
        for name, c in cutoffs.items():
            (tn, fp, fn, tp), pred = scene_counts(prob, item, c)
            pred = pred.cpu().numpy()
            n = tn + fp + fn + tp
            rows.append({**meta, 'cutoff_rule': name, 'prob_cutoff': c, 'filename': s['filename'],
                         'date_utc': s['date_utc'], 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                         **test_metrics(tn, fp, fn, tp),
                         'boundary_f1': scene_boundary_f1(pred, ref, usable),
                         'reference_pct': 100 * (tp + fn) / n, 'extra_flagged_pct': 100 * fp / n,
                         'predicted_positive_pct': 100 * (tp + fp) / n})
    return pd.DataFrame(rows), kept


def summarize(scenes):
    out = []
    for keys, g in scenes.groupby(['cutoff_rule', 'prob_cutoff']):
        tn, fp, fn, tp = [int(g[c].sum()) for c in ['tn', 'fp', 'fn', 'tp']]
        n = tn + fp + fn + tp
        out.append({'cutoff_rule': keys[0], 'prob_cutoff': keys[1], 'test_scenes': len(g),
                    **test_metrics(tn, fp, fn, tp), 'mean_boundary_f1': g.boundary_f1.mean(),
                    'boundary_scenes': int(g.boundary_f1.notna().sum()),
                    'reference_pct': 100 * (tp + fn) / n, 'extra_flagged_pct': 100 * fp / n,
                    'predicted_positive_pct': 100 * (tp + fp) / n})
    return out


# ---------------------------------------------------------------- trainer (cell 58 perlake_fit + options)
def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def checkpoint_counts(model, fold):
    """Per-scene counts at cutoff 0.50 for test (and LOLO dev) scenes; boundary F1 on test scenes only."""
    rows = []
    for key in [k for k in ('test', 'dev') if k in fold.scenes]:
        for item in eval_items(fold, key, model.in_ch == 2 * N_BANDS):
            s = item['scene']
            (tn, fp, fn, tp), pred = scene_counts(item_probabilities(model, item), item, MODEL_PROB_CUTOFF)
            boundary = scene_boundary_f1(pred.cpu().numpy(), s['ref'], s['usable']) if key == 'test' else np.nan
            rows.append(dict(scene_set=key, filename=s['filename'], tn=tn, fp=fp, fn=fn, tp=tp,
                             boundary_f1=boundary))
    return rows


ENCODER_BLOCKS = ('enc1', 'enc2', 'enc3', 'enc4')  # the ImageNet residual stages (frozen in the 'frozen' arm)


def train_mode(model, freeze=False):
    """model.train(); a frozen encoder also keeps its BatchNorm running statistics fixed."""
    model.train()
    if freeze:
        for name in ENCODER_BLOCKS:
            set_bn_eval(getattr(model, name))


def fit(fold, method, lam, seed, epochs=16, warmup=0, use_target=False, run_dir=None, checkpoints=(),
        loss=None, patch=None, crops=None, batch=None, encoder='r18', pretrained=True, freeze=False):
    """Ira's trainer. At each epoch E in `checkpoints`, scores two states on the test (and dev) scenes:
    'best_so_far' (best validation epoch up to E = what an E-epoch run returns) and 'current' (epoch E).
    Check-in 5 options (defaults reproduce the trainer above exactly): `loss` (L1, BCE, Dice, BCE+Dice; default
    the split's loss family), crop geometry `patch`/`crops`/`batch`, `encoder` (r18, r34), `pretrained`
    (False = from scratch), `freeze` (ImageNet residual stages enc1-enc4 frozen, BatchNorm statistics included;
    the 6-band stem adapter, whose B6-B11 filters have no ImageNet weights, and the decoder train), and
    epochs=0 (evaluation of the initial model only)."""
    context, has_prior, edge_aware = METHODS[method]
    prior = has_prior and lam > 0
    in_ch = 2 * N_BANDS if context else N_BANDS
    loss_fn = globals()[BASE_LOSSES[loss or LOSS_FAMILY[fold.split]]]  # resolved at call time (tests can spy)
    batch_size = batch or BATCH_SIZE
    torch.manual_seed(seed)
    model = BloomUNet(pretrained=False, in_ch=in_ch, encoder=encoder).to(DEVICE)
    model.load_state_dict(initial_state(seed, in_ch, encoder, pretrained))
    if freeze:
        for name in ENCODER_BLOCKS:
            getattr(model, name).requires_grad_(False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history, best_f1, best_state, best_epoch = [], -1.0, None, 0
    checkpoint_rows, scored, eval_model = [], {}, None  # scored: state epoch -> per-scene rows
    pin = DEVICE.type == 'cuda'
    if epochs == 0:  # Check-in 5: the initial model itself (pretrained encoder + random decoder), no training
        history.append({'epoch': 0, 'spatial_weight': 0.0, 'train_loss': np.nan, 'train_base_loss': np.nan,
                        'train_spatial_loss': np.nan, **validate_full_scenes(model, fold)[0], 'epoch_seconds': 0.0})
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        weight = lam * (min(1.0, epoch / warmup) if warmup else 1.0) if prior else 0.0
        labeled = RandomWaterCrops(fold, fold.scenes['train'], seed, epoch, context=context, patch=patch,
                                   crops=crops)
        loader = DataLoader(labeled, batch_size=batch_size, shuffle=True, pin_memory=pin, num_workers=0,
                            generator=torch.Generator().manual_seed(seed + epoch))
        if use_target:
            unlabeled = RandomWaterCrops(fold, fold.target, seed, epoch, labeled=False, salt=7919,
                                         length=len(labeled), context=context, patch=patch, crops=crops)
            target_iter = iter(DataLoader(unlabeled, batch_size=batch_size, shuffle=False,
                                          pin_memory=pin, num_workers=0))
        train_mode(model, freeze)
        totals = torch.zeros(3, device=DEVICE)
        for x, y, usable, labelled in loader:
            x, y, usable, labelled = [v.to(DEVICE, non_blocking=True) for v in (x, y, usable, labelled)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            base = loss_fn(logits, y, labelled)  # = usable unless labels are sparse
            if not prior:
                spatial = logits.sum() * 0
            else:  # priors (and H3's reflectance weights) see the absolute bands only, never context
                spatial = spatial_penalty(logits, x[:, :N_BANDS], usable, edge_aware, fold.sigma)
                if use_target:
                    xt, _, ut, _ = [v.to(DEVICE, non_blocking=True) for v in next(target_iter)]
                    # Target images influence training ONLY via the spatial term:
                    # BatchNorm uses/keeps source running statistics for this pass.
                    set_bn_eval(model)
                    spatial_t = spatial_penalty(model(xt), xt[:, :N_BANDS], ut, edge_aware, fold.sigma)
                    train_mode(model, freeze)
                    spatial = (spatial + spatial_t) / 2
                spatial = weight * spatial
            loss = base + spatial
            assert torch.isfinite(loss), 'Non-finite loss'
            loss.backward()
            optimizer.step()
            totals += torch.stack([loss.detach(), base.detach(), spatial.detach()])
        averages = (totals / len(loader)).cpu().tolist()
        row = {'epoch': epoch, 'spatial_weight': weight, 'train_loss': averages[0],
               'train_base_loss': averages[1], 'train_spatial_loss': averages[2],
               **validate_full_scenes(model, fold)[0], 'epoch_seconds': time.perf_counter() - started}
        history.append(row)
        if row['val_macro_f1'] > best_f1:  # earliest epoch wins exact ties
            best_f1, best_epoch = row['val_macro_f1'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in checkpoints:  # evaluation only: no RNG use, no parameter or BatchNorm-statistics change
            scored.setdefault(epoch, checkpoint_counts(model, fold))
            if best_epoch not in scored:
                eval_model = eval_model if eval_model is not None else copy.deepcopy(model)
                eval_model.load_state_dict(best_state)
                scored[best_epoch] = checkpoint_counts(eval_model, fold)
            for state, state_epoch in [('best_so_far', best_epoch), ('current', epoch)]:
                checkpoint_rows += [dict(checkpoint_epoch=epoch, state=state, state_epoch=state_epoch,
                                         state_val_macro_f1=history[state_epoch - 1]['val_macro_f1'], **r)
                                    for r in scored[state_epoch]]
    model.load_state_dict(best_state)
    history = pd.DataFrame(history)
    if run_dir is not None:
        history.to_csv(run_dir / 'history.csv', index=False)
        if checkpoint_rows:
            pd.DataFrame(checkpoint_rows).to_csv(run_dir / 'checkpoints.csv', index=False)
    return model, history


# ---------------------------------------------------------------- one configuration
C5_KEYS = ('loss', 'patch', 'crops', 'batch', 'encoder', 'pretrained', 'freeze')  # Check-in 5 options in cfg


def device_name():
    if DEVICE.type == 'cuda':
        return torch.cuda.get_device_name(DEVICE)
    return DEVICE.type


# ---------------------------------------------------------------- Check-in 5: label-free / trivial references
# No model and no labels: what can be scored without learning anything (the TA's "zero-shot" question).
REFERENCE_METHODS = ('AllWater', 'AllBloom', 'OtsuIndex', 'KMeans2')


def _band(image, name):
    return image[BAND_POSITIONS.index(_NAME_TO_POSITION[name])].astype(np.float64)


def label_free_index(image):
    """Red-edge vs green contrast from input bands only, (B6 - B3) / (B6 + B3): chlorophyll scum raises the
    red-edge/NIR plateau relative to green. A label-free heuristic, not a calibrated index (needs B3 and B6)."""
    b3, b6 = _band(image, 'B3'), _band(image, 'B6')
    with np.errstate(divide='ignore', invalid='ignore'):
        return (b6 - b3) / (b6 + b3)


def otsu_threshold(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(between))])


def kmeans2(features, index, iterations=25):
    """Deterministic 2-means; the cluster with the higher mean label-free index is called bloom."""
    centers = features[[int(np.argmin(index)), int(np.argmax(index))]].copy()
    for _ in range(iterations):
        assign = ((features[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
        for k in range(2):
            if (assign == k).any():
                centers[k] = features[assign == k].mean(0)
    bloom = int(np.argmax([index[assign == k].mean() if (assign == k).any() else -np.inf for k in range(2)]))
    return assign == bloom


def reference_prediction(fold, scene, method):
    usable = scene['usable']
    if method == 'AllWater':
        return np.zeros_like(usable)
    if method == 'AllBloom':
        return usable.copy()
    index = label_free_index(scene['image'])
    pred = np.zeros_like(usable)
    values = index[usable]
    ok = np.isfinite(values)
    if ok.sum() < 2:
        return pred
    if method == 'OtsuIndex':
        pred[usable] = np.nan_to_num(values, nan=-np.inf) > otsu_threshold(values[ok])
        return pred
    features = fold.normalize(scene['image'])[:, usable].T.astype(np.float64)  # z-scored input bands
    chosen = np.zeros(values.size, dtype=bool)
    chosen[ok] = kmeans2(features[ok], values[ok])
    pred[usable] = chosen
    return pred


def run_reference(fold, cfg, run_dir):
    """Scores a reference method on validation and test (same per-scene counts and summary schema as run_one)."""
    started = time.perf_counter()
    meta = dict(split=fold.split, lake=fold.lake, method=cfg['method'], spatial_lambda=0.0, warmup=0,
                use_target=False, seed=cfg['seed'], epochs=0, loss_family='none', ndci_cutoff=0.10,
                band_set=BAND_SET, input_channels=N_BANDS, **({'condition': cfg['condition']} if 'condition' in cfg
                                                              else {}))
    (run_dir / 'config.json').write_text(json.dumps({**meta, 'split_sha256': fold.signature, 'labels_used': False,
                                                      'input_bands': [BAND_NAMES[b] for b in BAND_POSITIONS]},
                                                     indent=2))

    def scene_rows(key):
        rows = []
        for s in fold.scenes[key]:
            pred, usable, ref = reference_prediction(fold, s, cfg['method']), s['usable'], s['ref']
            tn, fp, fn, tp = np.bincount(2 * ref[usable].astype(np.int64) + pred[usable].astype(np.int64),
                                         minlength=4).tolist()
            n = tn + fp + fn + tp
            rows.append({**meta, 'cutoff_rule': 'fixed_0.50', 'prob_cutoff': 0.5, 'filename': s['filename'],
                         'date_utc': s['date_utc'], 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                         **test_metrics(tn, fp, fn, tp), 'boundary_f1': scene_boundary_f1(pred, ref, usable),
                         'reference_pct': 100 * (tp + fn) / n, 'extra_flagged_pct': 100 * fp / n,
                         'predicted_positive_pct': 100 * (tp + fp) / n})
        return pd.DataFrame(rows)

    val = scene_rows('validation')
    tn, fp, fn, tp = [int(val[c].sum()) for c in ('tn', 'fp', 'fn', 'tp')]
    scenes = scene_rows('test')
    scenes.to_csv(run_dir / 'test_per_scene.csv', index=False)
    summary = {**meta, 'best_epoch': 0, 'val_macro_f1': test_metrics(tn, fp, fn, tp)['macro_f1'],
               'val_bloom_iou': tp / max(tp + fp + fn, 1), 'tuned_cutoff': 0.5, 'val_macro_f1_tuned': np.nan,
               'final_spatial_to_base': np.nan, 'run_minutes': 0.0, 'test': summarize(scenes)}
    if 'dev' in fold.scenes:
        dev = scene_rows('dev')
        dev.to_csv(run_dir / 'dev_per_scene.csv', index=False)
        summary['dev'] = summarize(dev)
    summary['run_minutes'] = (time.perf_counter() - started) / 60
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    log(f"DONE {run_name(fold.split, fold.lake, cfg)} (reference) · val F1 {summary['val_macro_f1']:.4f}")
    return summary


def c5_suffix(cfg):
    """Check-in 5 options in the run name; empty for every earlier configuration."""
    parts = []
    if 'loss' in cfg:
        parts.append('loss' + cfg['loss'].replace('+', 'plus'))
    if 'patch' in cfg:
        parts.append(f"p{cfg['patch']}c{cfg['crops']}b{cfg['batch']}")
    if 'encoder' in cfg:
        parts.append(cfg['encoder'] + ('' if cfg.get('pretrained', True) else 'scratch')
                     + ('frozen' if cfg.get('freeze') else ''))
    return ''.join('_' + p for p in parts)


def run_name(split, lake, cfg):
    name = (f"{split}/{lake}/{cfg['method']}_lam{cfg['lam']:g}"
            f"_wu{cfg['warmup']}_{'tgt' if cfg['use_target'] else 'src'}_seed{cfg['seed']}_ep{cfg['epochs']}"
            + c5_suffix(cfg))
    return f"{cfg['condition']}/{name}" if 'condition' in cfg else name


def job_done(root, split, lake, cfg):
    return (root / run_name(split, lake, cfg) / 'summary.json').is_file()


def run_one(fold, cfg, root):
    name = run_name(fold.split, fold.lake, cfg)
    run_dir = root / name
    done = run_dir / 'summary.json'
    if done.is_file():
        log('SKIP (done)', name)
        return json.loads(done.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg['method'] in REFERENCE_METHODS:  # Check-in 5 label-free / trivial references: no model, no training
        return run_reference(fold, cfg, run_dir)
    meta = dict(split=fold.split, lake=fold.lake, method=cfg['method'], spatial_lambda=cfg['lam'],
                warmup=cfg['warmup'], use_target=cfg['use_target'], seed=cfg['seed'], epochs=cfg['epochs'],
                loss_family=cfg.get('loss') or LOSS_FAMILY[fold.split], ndci_cutoff=0.10, band_set=BAND_SET,
                input_channels=2 * N_BANDS if METHODS[cfg['method']][0] else N_BANDS,
                **({'condition': cfg['condition']} if 'condition' in cfg else {}),
                **{k: cfg[k] for k in C5_KEYS if k in cfg})
    (run_dir / 'config.json').write_text(json.dumps({**meta, 'sigma': fold.sigma, 'split_sha256': fold.signature,
                                                      'input_bands': [BAND_NAMES[b] for b in BAND_POSITIONS],
                                                      'deterministic': DETERMINISTIC, 'device': device_name()},
                                                     indent=2))
    started = time.perf_counter()
    model, history = fit(fold, cfg['method'], cfg['lam'], cfg['seed'], cfg['epochs'], cfg['warmup'],
                         cfg['use_target'], run_dir, checkpoints=tuple(cfg.get('checkpoints', ())),
                         **{k: cfg[k] for k in C5_KEYS if k in cfg})
    best = history.loc[history.val_macro_f1.idxmax()]
    # Probability cutoff chosen on VALIDATION only (ties -> closest to 0.50).
    sweep = pd.DataFrame(validate_full_scenes(model, fold, tuple(CUTOFF_GRID))).assign(prob_cutoff=CUTOFF_GRID)
    sweep['dist'] = (sweep.prob_cutoff - 0.5).abs()
    tuned = sweep.sort_values(['val_macro_f1', 'dist'], ascending=[False, True]).iloc[0]
    sweep.drop(columns='dist').to_csv(run_dir / 'validation_cutoff_sweep.csv', index=False)
    cutoffs = {'fixed_0.50': 0.5, 'val_tuned': float(tuned.prob_cutoff)}
    keep = CASES.get((fold.split, fold.lake), ()) if cfg['seed'] == SCREEN_SEED else ()
    scenes, kept = test_full_scenes(model, fold, meta, cutoffs, keep=keep)
    scenes.to_csv(run_dir / 'test_per_scene.csv', index=False)
    if kept:  # error-map material for Ira's cases (uint8 probability x 255)
        np.savez_compressed(run_dir / 'case_probs.npz', **{k.removesuffix('.tif'): v for k, v in kept.items()})
    summary = {**meta, 'best_epoch': int(best.epoch), 'val_macro_f1': float(best.val_macro_f1),
               'val_bloom_iou': float(best.val_bloom_iou), 'tuned_cutoff': float(tuned.prob_cutoff),
               'val_macro_f1_tuned': float(tuned.val_macro_f1),
               'final_spatial_to_base': float(history.train_spatial_loss.iloc[-1]
                                              / max(history.train_base_loss.iloc[-1], 1e-12)),
               'run_minutes': (time.perf_counter() - started) / 60,
               'test': summarize(scenes)}
    if 'dev' in fold.scenes:  # LOLO dev scenes (held-out lake 2021-2024), same cutoffs
        dev_scenes, _ = test_full_scenes(model, fold, meta, cutoffs, key='dev')
        dev_scenes.to_csv(run_dir / 'dev_per_scene.csv', index=False)
        summary['dev'] = summarize(dev_scenes)
        summary['run_minutes'] = (time.perf_counter() - started) / 60
    done.write_text(json.dumps(summary, indent=2, default=float))
    log(f"DONE {name} · val F1 {summary['val_macro_f1']:.4f} @ep{summary['best_epoch']} · "
        f"cut {summary['tuned_cutoff']:.2f} · {summary['run_minutes']:.1f} min")
    del model
    gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return summary


def collect(root):
    rows = []
    for path in sorted(root.rglob('summary.json')):
        s = json.loads(path.read_text())
        dev = {d['cutoff_rule']: d for d in s.pop('dev', [])}
        for t in s.pop('test'):
            extra = {('dev_scenes' if k == 'test_scenes' else f'dev_{k}'): v
                     for k, v in dev.get(t['cutoff_rule'], {}).items() if k not in ('cutoff_rule', 'prob_cutoff')}
            rows.append({**s, **t, **extra})
    table = pd.DataFrame(rows)
    table.to_csv(root / 'all_runs.csv', index=False)
    return table


# ---------------------------------------------------------------- stage plans
def target_pool(folds, lake):
    """Unlabeled imagery for the held-out lake: its yearwise TRAIN scenes (2021-2023 only)."""
    pool = folds[('yearwise', lake)]
    return pool.loc[pool.split.eq('train'), ['lake', 'filename', 'date_utc']]


def plan(stage):
    """List of (split, lake, cfg). Written to preregistration.json before any training."""
    base = dict(method='Baseline', lam=0.0, warmup=0, use_target=False, seed=42, epochs=16)
    jobs = []
    if stage == 'smoke':
        for cfg in [base, dict(base, method='H3', lam=10.0, warmup=3, use_target=True)]:
            jobs.append(('leave_one_lake_out', 'western_lake_erie', dict(cfg, epochs=1)))
        return jobs
    if stage == 'A':
        for lake in LAKES:  # replication + LOLO screening (source-only and with unlabeled target)
            jobs.append(('leave_one_lake_out', lake, base))
            for method in ['H2', 'H3']:
                for lam in [10.0, 30.0]:
                    for use_target in [False, True]:
                        jobs.append(('leave_one_lake_out', lake,
                                     dict(base, method=method, lam=lam, warmup=3, use_target=use_target)))
        for split in ['per_lake', 'yearwise']:  # in-distribution screening, source-only
            for lake in LAKES:
                jobs.append((split, lake, base))
                for method in ['H2', 'H3']:
                    for lam in [10.0, 30.0]:
                        jobs.append((split, lake, dict(base, method=method, lam=lam, warmup=3)))
        return jobs
    if stage == 'B':
        selection = json.loads(find_one(MANIFESTS, 'stage_b_selection.json').read_text())
        for item in selection['configs']:
            for seed in item.get('seeds', [7, 21]):
                for lake in LAKES:
                    jobs.append((item['split'], lake, dict(item['cfg'], seed=seed)))
        return jobs
    raise ValueError(stage)


# ---------------------------------------------------------------- scene-context stages (LOLO, INDIST, BANDS)
CONTEXT_STAGES = ('LOLO', 'INDIST', 'BANDS')


def check_stage_band_set(stage):
    assert (stage == 'BANDS') == (BAND_SET != 'no_B4B5'), f'Stage {stage} cannot run with BAND_SET {BAND_SET}'


def arm_cfg(method, lam, seed):
    return dict(method=method, lam=float(lam), warmup=0, use_target=False, seed=seed, epochs=16)


def phase1_jobs(stage):
    """Screen (seed 42): Baseline, CTX (not in BANDS), H2ctx at Ira's lambda, H3ctx (LOLO: 3.0 and 0.3)."""
    jobs = []
    for split in STAGE_SPLITS[stage]:
        lam = IRA_LAMBDA[split]
        arms = [('Baseline', 0.0)] + ([('CTX', 0.0)] if stage != 'BANDS' else []) + [('H2ctx', lam['H2'])]
        arms += [('H3ctx', h3) for h3 in (LOLO_H3_LAMBDAS if split == 'leave_one_lake_out' else (lam['H3'],))]
        for lake in LAKES:
            jobs += [(split, lake, arm_cfg(method, l, SCREEN_SEED)) for method, l in arms]
    return jobs


def phase2_jobs(stage, selection):
    """Confirm: Baseline, H2ctx, H3ctx (selected lambda) for every fold of each protocol that proceeds."""
    jobs = []
    for split in STAGE_SPLITS[stage]:
        if not selection['proceed'][split]:
            continue
        for lake in LAKES:
            for seed in CONFIRM_SEEDS[stage]:
                for method, lam in [('Baseline', 0.0), ('H2ctx', IRA_LAMBDA[split]['H2']),
                                    ('H3ctx', selection['h3_lambda'][split][lake])]:
                    jobs.append((split, lake, arm_cfg(method, lam, seed)))
    return jobs


def phase1_scores(root):
    """Screen-run scores visible to selection: identifiers plus validation and dev macro-F1 only."""
    rows = []
    for path in sorted(root.rglob('summary.json')):
        s = json.loads(path.read_text())
        if s['seed'] != SCREEN_SEED:
            continue
        dev = {d['cutoff_rule']: d['macro_f1'] for d in s.get('dev', [])}
        rows.append(dict(split=s['split'], lake=s['lake'], method=s['method'], spatial_lambda=s['spatial_lambda'],
                         seed=s['seed'], val_macro_f1=s['val_macro_f1'], dev_macro_f1=dev.get('fixed_0.50', np.nan)))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def select_and_stop(stage, scores):
    """Preregistered phase-1 decisions. `scores` carries identifiers plus validation/dev macro-F1 only."""
    assert set(scores.columns) <= set(SCORE_COLUMNS), 'selection may only see validation/dev metrics'
    out = {'stage': stage, 'band_set': BAND_SET, 'h3_lambda': {}, 'proceed': {}, 'evidence': {}}
    for split in STAGE_SPLITS[stage]:
        screen = scores.loc[scores.split.eq(split) & scores.seed.eq(SCREEN_SEED)]
        metric = 'dev_macro_f1' if split == 'leave_one_lake_out' else 'val_macro_f1'
        lams = IRA_LAMBDA[split]

        def arm(method, lam=None):
            rows = screen.loc[screen.method.eq(method)]
            if lam is not None:
                rows = rows.loc[np.isclose(rows.spatial_lambda, lam)]
            values = rows.set_index('lake')[metric]
            assert values.index.is_unique and set(values.index) == set(LAKES) and values.notna().all(), \
                f'Incomplete screen: {split} {method} {lam}'
            return values.reindex(LAKES)

        evidence = {'metric': metric}
        if split == 'leave_one_lake_out':  # nested: fold T's lambda comes from the other four folds
            h3 = {lam: arm('H3ctx', lam) for lam in LOLO_H3_LAMBDAS}
            chosen, other_means = {}, {}
            for lake in LAKES:
                others = [other for other in LAKES if other != lake]
                means = {lam: float(v[others].mean()) for lam, v in h3.items()}
                best = max(means, key=means.get)
                chosen[lake] = lams['H3'] if np.isclose(means[lams['H3']], means[best]) else best
                other_means[lake] = {f'{lam:g}': m for lam, m in means.items()}
            evidence['h3_lambda_other_fold_means'] = other_means
            h3_selected = pd.Series({lake: h3[chosen[lake]][lake] for lake in LAKES})
        else:
            chosen = {lake: lams['H3'] for lake in LAKES}
            h3_selected = arm('H3ctx', lams['H3'])
        arms = {'Baseline': arm('Baseline'), 'H2ctx': arm('H2ctx', lams['H2']), 'H3ctx': h3_selected}
        if stage != 'BANDS':
            arms['CTX'] = arm('CTX')
        means = {name: float(v.mean()) for name, v in arms.items()}
        best_context = max(v for name, v in means.items() if name != 'Baseline')
        out['h3_lambda'][split] = chosen
        out['proceed'][split] = bool(stage == 'BANDS' or best_context > means['Baseline'])
        out['evidence'][split] = dict(evidence, five_lake_means=means,
                                      per_lake={name: {k: float(x) for k, x in v.items()} for name, v in arms.items()})
    return out


def preregistration(stage):
    check_stage_band_set(stage)
    confirmatory = BAND_SET == 'no_B4B5'
    phase1 = phase1_jobs(stage)
    stop = {'LOLO': 'Phase 2 runs only if at least one context arm (CTX, H2ctx, H3ctx at the selected lambda) beats '
                    'Baseline on the equal-weight 5-fold mean dev macro-F1 (seed 42, cutoff 0.50).',
            'INDIST': 'Per protocol (per_lake, yearwise): phase 2 runs only if at least one context arm (CTX, H2ctx, '
                      'H3ctx) beats Baseline on the equal-weight 5-lake mean best-epoch validation macro-F1 '
                      "(seed 42, cutoff 0.50), Ira's selection rule.",
            'BANDS': 'None (descriptive analysis): phase 2 always runs.'}[stage]
    return {
        'stage': stage, 'band_set': BAND_SET, 'input_bands': [BAND_NAMES[b] for b in BAND_POSITIONS],
        'kind': ('confirmatory: H2ctx and H3ctx vs Baseline' if confirmatory else
                 'descriptive sensitivity analysis - partial target-band leakage (one NDCI band is a model input) '
                 '- no confirmatory tests; never pooled with the main result'),
        'arms': {'Baseline': "Ira's U-Net and loss family; input = the band set",
                 'CTX': 'Baseline + scene-context channels, no prior (screen only: attribution)',
                 'H2ctx': "scene-context channels + Ira's H2 smoothness prior at her lambda",
                 'H3ctx': "scene-context channels + Ira's H3 reflectance-guided prior (her lambda; LOLO: 3.0 or 0.3 "
                          'chosen on dev)'},
        'context_definition': 'Per scene and band: median raw reflectance over SCL-water pixels (SCL == 6, valid in '
                              'all bands); B4/B5 values never used. Converted with the fold training normalization '
                              '(clip +-8); context = clip(z(pixel) - z(median), +-8), zero at no-data pixels. Input = '
                              '[bands, context]; H2/H3 penalties and H3 weights see the absolute bands only. Extra stem '
                              'weights start at zero, so initial predictions equal the Baseline.',
        'dev_set': 'LOLO only: the held-out lake 2021-2024 scenes (its yearwise train + validation rows; clear 350, '
                   'dianchi 94, okeechobee 241, taihu 92, erie 81), disjoint from the fold; scored once at the '
                   'validation-selected epoch; used only for the lambda choice and stop rule.',
        'ira_lambda': IRA_LAMBDA, 'lolo_h3_lambdas': list(LOLO_H3_LAMBDAS),
        'screen_seed': SCREEN_SEED, 'confirm_seeds': list(CONFIRM_SEEDS[stage]),
        'phase1_jobs': [[s, l, c] for s, l, c in phase1],
        'selection_rule': 'LOLO H3ctx lambda for held-out fold T: whichever of 3.0 (Ira) and 0.3 gives the higher '
                          'equal-weight mean dev macro-F1 (cutoff 0.50, seed 42) over the OTHER four folds; ties keep '
                          "3.0. per_lake/yearwise: Ira's lambdas, no selection. Selection reads validation/dev "
                          'macro-F1 only; test metrics are never read before both phases finish.',
        'stop_rule': stop,
        'phase2_rule': f'Seeds {list(CONFIRM_SEEDS[stage])}: Baseline, H2ctx (Ira lambda), H3ctx (selected lambda) '
                       'for every fold of each protocol that proceeds; the seed-42 screen runs are the first seed.',
        'primary_endpoint': ('Per protocol and arm: equal-weight mean over the 5 lakes of pooled test macro-F1 at '
                             'probability cutoff 0.50, averaged over seeds 42, 7, 21, 1, 2026; paired with the '
                             'same-seed Baseline.' if confirmatory else
                             'Descriptive: equal-weight 5-lake test macro-F1 at cutoff 0.50, mean +- SD over seeds '
                             '42, 7, 21, with bootstrap intervals.'),
        'tests': ('H2ctx vs Baseline and H3ctx vs Baseline: two-sided exact sign-flip permutation test of the mean '
                  'of the 25 paired lake x seed differences in test macro-F1 (cutoff 0.50). Holm within family: '
                  'LOLO (2 tests); in-distribution = per_lake + yearwise (4 tests). A protocol stopped at the screen '
                  'counts as p = 1. alpha 0.05. Secondary: paired t over the 5 seed means, hierarchical bootstrap '
                  '(seeds, then scenes), per-lake deltas, IoU/precision/recall/extra-flagged/boundary F1, '
                  'H3ctx - H2ctx, CTX attribution at seed 42.' if confirmatory else 'None.'),
        'cutoff_rule': 'Fixed 0.50 is primary; the per-run validation-tuned cutoff (0.30-0.70) is reported alongside.'}


def build_fold(folds, split, lake, condition='dense'):
    dev = dev_frame(folds, lake) if split == 'leave_one_lake_out' else None
    fold = Fold(split, lake, folds[(split, lake)], dev_frame=dev, condition=condition)
    log(f'FOLD {condition}/{split}/{lake}: train {len(fold.scenes["train"])} · val {len(fold.scenes["validation"])} '
        f'· test {len(fold.scenes["test"])} · dev {len(fold.scenes.get("dev", []))} · sigma {fold.sigma:.4f}')
    return fold


def run_jobs(jobs, folds, root, started):
    by_fold = {}
    for split, lake, cfg in jobs:
        by_fold.setdefault((split, lake), []).append(cfg)
    for (split, lake), cfgs in by_fold.items():
        fold = build_fold(folds, split, lake)
        for cfg in cfgs:
            run_one(fold, cfg, root)
        log(f'elapsed {(time.perf_counter() - started) / 60:.1f} min')


# ---------------------------------------------------------------- parallel runs (forked workers; overnight stages)
def bundle_jobs(jobs):
    """Bundles = all arms of one (split, lake, condition, seed), in first-seen order: a bundle shares one fold
    and keeps its paired arms together when a deadline stops the queue."""
    bundles = {}
    for split, lake, cfg in jobs:
        bundles.setdefault((split, lake, cfg.get('condition'), cfg['seed']), (split, lake, []))[2].append(cfg)
    return list(bundles.values())


def default_workers(cpus, gpus):
    """Training is CPU-bound: up to two workers per GPU, at most 4 and one per CPU; CPU only: 2."""
    return max(1, min(4, cpus, 2 * gpus) if gpus else min(2, cpus))


def _pool_worker(index, n_gpu, bundles, folds, root, deadline, counter, lock):
    """Forked worker: takes the next bundle until none are left or the deadline has passed."""
    global DEVICE
    torch.set_num_threads(1)
    if n_gpu:
        DEVICE = torch.device('cuda', index % n_gpu)
        torch.cuda.set_device(DEVICE)
    _WORKER['index'] = index
    log(f'worker on {DEVICE}' + (f' ({torch.cuda.get_device_name(DEVICE)})' if n_gpu else ''))
    started, runs, current = time.perf_counter(), 0, None
    while True:
        with lock:
            i = counter.value
            counter.value += 1
        if i >= len(bundles) or time.time() > deadline:
            break
        split, lake, cfgs = bundles[i]
        try:
            key = (split, lake, cfgs[0].get('condition'))
            if current is None or current[0] != key:
                current = None  # free the previous fold's evaluation cache first
                gc.collect()
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
                current = (key, build_fold(folds, split, lake, cfgs[0].get('condition', 'dense')))
        except Exception:
            log(f'FAILED fold {split}/{lake}\n{traceback.format_exc()}')
            continue
        for cfg in cfgs:
            try:
                run_one(current[1], cfg, root)
                runs += 1
            except Exception:
                log(f'FAILED {run_name(split, lake, cfg)}\n{traceback.format_exc()}')
    minutes = (time.perf_counter() - started) / 60
    log(f'worker exits: {runs} runs in {minutes:.1f} min ({runs / max(minutes, 1e-9):.2f} runs/min)')


def run_pool(jobs, folds, root, deadline, workers, hard_deadline=None):
    """One pass of forked workers over the unfinished jobs. The parent never initializes CUDA."""
    bundles = bundle_jobs([job for job in jobs if not job_done(root, *job)])
    if not bundles or time.time() > deadline:
        return []
    n_gpu = torch.cuda.device_count() if DEVICE.type == 'cuda' else 0
    ctx = mp.get_context('fork')
    counter, lock = ctx.Value('i', 0, lock=False), ctx.Lock()
    procs = [ctx.Process(target=_pool_worker, args=(i, n_gpu, bundles, folds, root, deadline, counter, lock),
                         daemon=True) for i in range(workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(None if hard_deadline is None else max(0.0, hard_deadline - time.time()))
    for p in procs:
        if p.is_alive():
            log(f'Hard deadline: stopping worker pid {p.pid}')
            p.terminate()
            p.join()
    return [p.exitcode for p in procs]


def run_parallel(jobs, folds, root, deadline, workers, hard_deadline=None):
    """Runs `jobs` on forked workers; no new bundle starts after `deadline` (time.time()). Runs missing after
    a worker died get one retry pass with half the workers. Finished runs (summary.json) are never redone."""
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    exit_codes = run_pool(jobs, folds, root, deadline, workers, hard_deadline)
    missing, retried = [job for job in jobs if not job_done(root, *job)], 0
    if missing and any(exit_codes) and time.time() < deadline:
        retried = len(missing)
        log(f'{retried} runs missing after worker exit codes {exit_codes}: retry pass')
        run_pool(missing, folds, root, deadline, max(1, workers // 2), hard_deadline)
        missing = [job for job in jobs if not job_done(root, *job)]
    minutes = (time.perf_counter() - started) / 60
    log(f'Pool: {len(jobs) - len(missing)}/{len(jobs)} runs done in {minutes:.1f} min with {workers} workers '
        f'(exit codes {exit_codes})')
    return dict(exit_codes=exit_codes, retried=retried, missing=missing)


def write_scene_medians(folds, root):
    rows = pd.concat(folds.values()).drop_duplicates('filename')
    available = {p.name for p in IMAGES.rglob('*.tif')}
    table = pd.DataFrame([dict(lake=r.lake, filename=r.filename, date_utc=r.date_utc,
                               **{f'median_{BAND_NAMES[b]}': float(v) for b, v in
                                  zip(BAND_POSITIONS, load_scene(r.lake, r.filename)['water_median'])})
                          for r in rows.itertuples(index=False) if r.filename in available])
    table.to_csv(root / 'scene_water_medians.csv', index=False)


def save_case_assets(folds, root):
    """Raw true colour (B4, B3, B2) and masks of the error-map scenes: display only, never a model input."""
    for (split, lake), names in CASES.items():
        frame = folds.get((split, lake))
        if frame is None:
            continue
        for name in sorted(set(names) & set(frame.loc[frame.split.eq('test'), 'filename'])):
            if not (IMAGES / lake / name).is_file():
                continue
            with rasterio.open(IMAGES / lake / name) as src:
                rgb = src.read([3, 2, 1])
            s = load_scene(lake, name)
            out = root / 'cases' / split / lake
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / name.replace('.tif', '.npz'), rgb=rgb, usable=s['usable'], ref=s['ref'])


def archive_stage(root):
    """One-file copy of the stage outputs (insurance against output-listing limits)."""
    return Path(shutil.make_archive(str(root), 'gztar', root_dir=root.parent, base_dir=root.name))


def main_context(folds):
    check_stage_band_set(STAGE)
    root = OUT / (f'stage_{STAGE}_{BAND_SET}' + ('_smoke' if SMOKE else ''))
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps(preregistration(STAGE), indent=2, sort_keys=True)
    (root / 'preregistration.json').write_text(text)
    log('Preregistration sha256', hashlib.sha256(text.encode()).hexdigest())
    if SMOKE:  # local code-path check only: borrowed scenes, one epoch, first test scene as the "case"
        folds = smoke_folds(folds)
        CASES.update({key: tuple(f.loc[f.split.eq('test'), 'filename'][:1]) for key, f in folds.items()})
    mask_gate(folds)
    worst = check_init_identity()
    log(f'Init identity: max |initial logit difference| across input layouts {worst:.2e}')
    assert worst < 1e-4, 'Wider input layouts must start from the Baseline predictions'
    write_scene_medians(folds, root)
    save_case_assets(folds, root)
    short = (lambda jobs: [(s, l, dict(c, epochs=1)) for s, l, c in jobs]) if SMOKE else (lambda jobs: jobs)
    started = time.perf_counter()
    jobs = short(phase1_jobs(STAGE))
    log(f'PHASE 1 (screen, seed {SCREEN_SEED}): {len(jobs)} runs')
    run_jobs(jobs, folds, root, started)
    selection = select_and_stop(STAGE, phase1_scores(root))
    (root / 'selection.json').write_text(json.dumps(selection, indent=2, sort_keys=True))
    archive_stage(root)
    log('SELECTION', json.dumps({k: selection[k] for k in ['proceed', 'h3_lambda']}))
    for split, ev in selection['evidence'].items():
        log(f'  {split} · {ev["metric"]} 5-lake means: '
            + ', '.join(f'{name} {v:.4f}' for name, v in ev['five_lake_means'].items()))
    jobs = short(phase2_jobs(STAGE, selection))
    log(f'PHASE 2 (confirm, seeds {list(CONFIRM_SEEDS[STAGE])}): {len(jobs)} runs')
    run_jobs(jobs, folds, root, started)
    table = collect(root)
    n_runs = table.drop_duplicates(['split', 'lake', 'method', 'spatial_lambda', 'seed']).shape[0]
    log(f'Archive {archive_stage(root)}')
    log(f'STAGE {STAGE} ({BAND_SET}) COMPLETE · {n_runs} runs · {(time.perf_counter() - started) / 60:.1f} min')


# ---------------------------------------------------------------- overnight stages (EPOCHS; REGIMES below)
EPOCHS_LENGTH = {'leave_one_lake_out': 32, 'per_lake': 64, 'yearwise': 64}
CHECKPOINTS = (2, 4, 8, 12, 16, 24, 32, 48, 64)
SEEN_AT_16 = [42, 7, 21]  # seeds whose 16-epoch results (Stages A/B) were seen before this study
OVERNIGHT_STAGES = ('EPOCHS', 'REGIMES')


def epochs_jobs(seeds):
    """Baseline, H2, H3 at Ira's lambdas and loss family, trained to EPOCHS_LENGTH with checkpoints.
    Seed-major; within a seed LOLO first (the longest bundles), then per_lake, yearwise; lakes in fixed order."""
    jobs = []
    for seed in seeds:
        for split in ['leave_one_lake_out', 'per_lake', 'yearwise']:
            n = EPOCHS_LENGTH[split]
            for lake in LAKES:
                for method in ['Baseline', 'H2', 'H3']:
                    lam = 0.0 if method == 'Baseline' else IRA_LAMBDA[split][method]
                    jobs.append((split, lake, dict(arm_cfg(method, lam, seed), epochs=n,
                                                   checkpoints=[e for e in CHECKPOINTS if e <= n])))
    return jobs


def epochs_preregistration(seeds):
    return {
        'stage': 'EPOCHS', 'run_tag': RUN_TAG, 'band_set': BAND_SET, 'seeds': list(seeds),
        'kind': "Ira's Batches 4-5, extended: training length (descriptive curves) and many seeds "
                '(two confirmatory families)',
        'arms': {'Baseline': "Ira's U-Net and loss family (LOLO BCE; per_lake/yearwise BCE+Dice), no prior",
                 'H2': "Ira's H2 smoothness prior at her Batch 2 lambda", 'H3': "Ira's H3 reflectance-guided prior "
                                                                             'at her Batch 2 lambda'},
        'ira_lambda': IRA_LAMBDA, 'epochs': EPOCHS_LENGTH, 'checkpoints': list(CHECKPOINTS),
        'checkpoint_states': "At epoch E: 'best_so_far' = best validation epoch up to E (earliest wins ties), exactly "
                             "what an E-epoch run returns (constant learning rate, no schedule); 'current' = the model "
                             'after epoch E (no early stopping). Test (and LOLO dev) per-scene counts at cutoff 0.50.',
        'order': 'Seed-major; within a seed LOLO, per_lake, yearwise; lakes in fixed order. A bundle = Baseline/H2/H3 '
                 'of one (protocol, lake, seed). No bundle starts after the deadline; a seed cut off by it counts '
                 'only through its complete (lake, seed) bundles.',
        'deadline_minutes': DEADLINE_MIN,
        'primary_endpoint': 'Per protocol and arm: equal-weight mean over lakes of pooled test macro-F1 (cutoff 0.50, '
                            'best_so_far state) at checkpoint E, averaged over seeds; paired with the same-seed '
                            'Baseline.',
        'already_seen': SEEN_AT_16,
        'tests': 'H2 vs Baseline and H3 vs Baseline per protocol: two-sided sign-flip test of the mean paired '
                 'lake x seed difference in test macro-F1 (exact up to 40 pairs, else Monte Carlo with 10^6 draws, '
                 'seed 20261120); Holm within family; alpha 0.05. Family "Batch 5" (6 tests): E = 16, seeds not in '
                 'already_seen. Family "long training" (6 tests): E = 64 (LOLO 32), all seeds. Only complete '
                 '(lake, seed) bundles count. Everything else (curves, best-so-far vs current, prior share of the '
                 'loss, roughness, per-lake results, seed spread) is descriptive.',
        'jobs': [[s, l, c] for s, l, c in epochs_jobs(seeds)]}


META_KEYS = ['split', 'lake', 'method', 'spatial_lambda', 'seed', 'epochs', 'condition', 'band_set']


def collect_checkpoints(root):
    """Pooled counts and metrics per run x checkpoint x state x scene set -> checkpoint_summary.csv."""
    frames = []
    for path in sorted(root.rglob('checkpoints.csv')):
        config = json.loads((path.parent / 'config.json').read_text())
        groups = pd.read_csv(path).groupby(['checkpoint_epoch', 'state', 'state_epoch', 'state_val_macro_f1',
                                            'scene_set'])
        pooled = groups[['tn', 'fp', 'fn', 'tp']].sum().reset_index()
        pooled['scenes'] = groups.size().values
        pooled['mean_boundary_f1'] = groups.boundary_f1.mean().values
        metrics = pd.DataFrame([test_metrics(*r) for r in pooled[['tn', 'fp', 'fn', 'tp']].itertuples(index=False)])
        frames.append(pd.concat([pooled, metrics], axis=1).assign(
            **{k: config.get(k, 'dense' if k == 'condition' else None) for k in META_KEYS},
            finished=(path.parent / 'summary.json').is_file()))
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    table.to_csv(root / 'checkpoint_summary.csv', index=False)
    return table


def log_environment():
    gpus = 'none'
    if shutil.which('nvidia-smi'):  # not torch.cuda: the parent must not initialize CUDA before forking
        gpus = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True).stdout.strip().replace('\n', ' | ')
    ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30
    log(f'Environment: {os.cpu_count()} CPUs · {ram:.1f} GiB RAM · GPUs: {gpus} · torch {torch.__version__} · '
        f'script sha256 {SCRIPT_SHA256}')


# ---------------------------------------------------------------- REGIMES: where do H2/H3 help? (simulations)
REGIME_SPLITS = ('per_lake', 'yearwise')
REGIME_EXTRA_LAMBDAS = (1.0, 3.0)
REGIME_SCREEN_SEEDS = (42, 7)
REGIME_CONFIRM_SEEDS = (1, 2, 3, 4, 5, 6, 8, 9)
REGIME_TOP = 4
REGIME_SCREEN_SHARE = 0.55  # no new screen bundle after this share of the deadline
REGIME_SCORE_COLUMNS = ['condition', 'split', 'lake', 'method', 'spatial_lambda', 'seed', 'val_macro_f1']
TIE = 1e-9  # validation differences at or below this count as ties


def regime_arms(split):
    """Baseline, then H2 and H3 at Ira's lambda, 1 and 3 (ascending)."""
    return [('Baseline', 0.0)] + [(method, lam) for method in ('H2', 'H3')
                                  for lam in sorted({IRA_LAMBDA[split][method], *REGIME_EXTRA_LAMBDAS})]


def regimes_screen_jobs():
    """Seed-major; within a seed condition, protocol, lake; 7 arms per (condition, protocol, lake, seed)."""
    return [(split, lake, dict(arm_cfg(method, lam, seed), condition=condition))
            for seed in REGIME_SCREEN_SEEDS for condition in CONDITIONS for split in REGIME_SPLITS
            for lake in LAKES for method, lam in regime_arms(split)]


def regime_scores(root):
    """Screen scores visible to selection: identifiers and best-epoch validation macro-F1 only."""
    rows = [json.loads(path.read_text()) for path in sorted(root.rglob('summary.json'))]
    return pd.DataFrame([{k: s[k] for k in REGIME_SCORE_COLUMNS} for s in rows if s['seed'] in REGIME_SCREEN_SEEDS],
                        columns=REGIME_SCORE_COLUMNS)


def regime_select(scores):
    """Preregistered screen decisions from validation macro-F1 only (rule text in regimes_preregistration)."""
    assert set(scores.columns) <= set(REGIME_SCORE_COLUMNS), 'selection may only see validation metrics'

    def rows(condition, split, seeds):
        return scores.loc[scores.condition.eq(condition) & scores.split.eq(split) & scores.seed.isin(seeds)]

    def complete(condition, split, seed):
        found = rows(condition, split, [seed]).drop_duplicates(['lake', 'method', 'spatial_lambda'])
        return len(found) == len(LAKES) * len(regime_arms(split))

    first, second = REGIME_SCREEN_SEEDS
    seeds = [first, second] if all(complete(c, s, second) for c in CONDITIONS for s in REGIME_SPLITS) else [first]
    out, ranked = {'screen_seeds': seeds, 'pairs': {}, 'proceed': []}, []
    for condition in CONDITIONS:
        for split in REGIME_SPLITS:
            key = f'{condition}/{split}'
            if not all(complete(condition, split, seed) for seed in seeds):
                out['pairs'][key] = {'screened': False}
                continue
            # equal-weight mean over lakes for each seed, then the mean over the counted seeds
            means = (rows(condition, split, seeds).groupby(['method', 'spatial_lambda', 'seed']).val_macro_f1.mean()
                     .groupby(['method', 'spatial_lambda']).mean())
            pair = {'screened': True, 'baseline': float(means.loc[('Baseline', 0.0)])}
            for method in ('H2', 'H3'):
                by_lam = {float(lam): float(v) for lam, v in means.loc[method].items()}
                best = max(by_lam.values())
                lam_star = min(lam for lam, v in by_lam.items() if v >= best - TIE)
                pair[method] = {'lambda': lam_star, 'mean': by_lam[lam_star],
                                'advantage': by_lam[lam_star] - pair['baseline'],
                                'by_lambda': {f'{lam:g}': v for lam, v in by_lam.items()}}
            pair['score'] = max(pair['H2']['advantage'], pair['H3']['advantage'])
            out['pairs'][key] = pair
            if pair['score'] > TIE:
                ranked.append((condition, split, pair))
    ranked.sort(key=lambda r: -r[2]['score'])  # stable: ties keep the condition / protocol order
    for condition, split, pair in ranked[:REGIME_TOP]:
        out['proceed'].append(dict(condition=condition, split=split,
                                   methods={m: pair[m]['lambda'] for m in ('H2', 'H3') if pair[m]['advantage'] > TIE}))
    return out


def regimes_confirm_jobs(selection, seeds=REGIME_CONFIRM_SEEDS):
    """Fresh seeds, seed-major across the selected pairs: Baseline plus each selected method at its lambda*."""
    jobs = []
    for seed in seeds:
        for item in selection['proceed']:
            arms = [('Baseline', 0.0)] + list(item['methods'].items())
            for lake in LAKES:
                jobs += [(item['split'], lake, dict(arm_cfg(m, lam, seed), condition=item['condition']))
                         for m, lam in arms]
    return jobs


def regimes_preregistration():
    return {
        'stage': 'REGIMES', 'run_tag': RUN_TAG, 'band_set': BAND_SET,
        'kind': 'simulation study: exploratory screen on validation, then confirmatory tests on fresh seeds. The '
                'simulated training conditions are labelled as simulations and never pooled with the main results.',
        'conditions': {
            'dense': "Ira's data unchanged (control)",
            'noise0.005, noise0.01': 'fixed Gaussian noise of 0.005 / 0.01 reflectance (50 / 100 DN) on the six '
                                     'input bands of every scene (train, validation, test); one fixed draw per scene, '
                                     'the same for every seed and arm (0.005 = half the 0.01 draw); no-data kept; '
                                     'labels unchanged (B4/B5 are not model inputs)',
            'sparse0.01, sparse0.001': 'training loss only on a fixed random 1% / 0.1% of the usable pixels of each '
                                       'training scene (nested; at least one pixel per scene); crops centred on '
                                       'labelled pixels; H2/H3 act on all usable pixels; normalization unchanged',
            'coarse5': 'training labels = majority of the usable 60 m labels in each 5 x 5 block (300 m), ties count '
                       'as bloom',
            'few0.2': 'a fixed random 20% of the training scenes (at least 4) per protocol and lake'},
        'evaluation': 'Validation (best epoch, selection) and test always use the real dense 60 m NDCI >= 0.10 masks '
                      '(a lab simplification for the sparse and coarse conditions; disclosed). In the noise conditions '
                      'validation and test inputs carry the same fixed noise.',
        'screen': {'splits': list(REGIME_SPLITS), 'arms': {s: regime_arms(s) for s in REGIME_SPLITS},
                   'seeds': list(REGIME_SCREEN_SEEDS), 'epochs': 16,
                   'loss_family': {s: LOSS_FAMILY[s] for s in REGIME_SPLITS},
                   'order': 'Seed-major; within a seed condition, protocol, lake; a bundle = the 7 arms of one '
                            '(condition, protocol, lake, seed).',
                   'cutoff': f'No new screen bundle after {REGIME_SCREEN_SHARE:.0%} of the deadline. Seed 7 counts only '
                             'if its screen is complete for every condition and protocol, otherwise seed 42 alone. '
                             'A (condition, protocol) without a complete screen for the counted seeds is not '
                             'screened.'},
        'selection_rule': "Per screened (condition, protocol) and method (H2, H3): lambda* = the lambda (Ira's, 1, 3) "
                          'with the highest equal-weight 5-lake mean of best-epoch validation macro-F1 (cutoff 0.50), '
                          f'averaged over the counted screen seeds; ties (within {TIE:g}) go to the smaller lambda. '
                          'Advantage A = that mean minus the Baseline mean. Pair score = max(A_H2, A_H3). The top '
                          f'{REGIME_TOP} pairs by score with score > {TIE:g} proceed (ties keep the condition / '
                          f'protocol order); each method with A > {TIE:g} is confirmed at its lambda*. Selection '
                          'reads validation macro-F1 only; test metrics are not read before both phases finish.',
        'stop_rule': f'No confirmation runs when no screened (condition, protocol) has a score above {TIE:g}.',
        'confirm': {'seeds': list(REGIME_CONFIRM_SEEDS), 'epochs': 16,
                    'arms': 'Baseline plus each method with a positive advantage, at its lambda*',
                    'order': 'Seed-major across the selected pairs; no new bundle after the deadline.'},
        'primary_endpoint': 'Per confirmed (condition, protocol, method): the mean over lakes x seeds of the paired '
                            'difference in pooled test macro-F1 (cutoff 0.50) against the same-seed Baseline.',
        'tests': 'Two-sided sign-flip test over the lake x seed paired differences (40 pairs with all 8 seeds; exact up '
                 'to 40 pairs, else Monte Carlo with 10^6 draws, seed 20261120); Holm across all confirmed tests (at '
                 'most 8); alpha 0.05. Completed (lake, seed) bundles only; at least 3 seeds, otherwise reported as '
                 'incomplete. Screen results are exploratory and never tested.',
        'mechanism_check': "Descriptive: the Baseline's amount vs placement error shares per condition (test, 0.50).",
        'deadline_minutes': DEADLINE_MIN,
        'screen_jobs': [[s, l, c] for s, l, c in regimes_screen_jobs()]}


def shorten(jobs):
    """SMOKE only (local code-path check): EPOCHS runs 2 epochs with checkpoints at both; REGIMES runs 1 epoch."""
    if not SMOKE:
        return jobs
    if STAGE == 'EPOCHS':
        return [(s, l, dict(c, epochs=2, checkpoints=[1, 2])) for s, l, c in jobs]
    return [(s, l, dict(c, epochs=1)) for s, l, c in jobs]


def main_overnight(folds):
    check_stage_band_set(STAGE)
    root = OUT / (f'stage_{STAGE}_{RUN_TAG}' + ('_smoke' if SMOKE else ''))
    root.mkdir(parents=True, exist_ok=True)
    deadline = T0 + 60 * DEADLINE_MIN
    hard_deadline = deadline + 60 * HARD_GRACE_MIN
    torch.set_num_threads(1)  # the parent only checks and coordinates: no CPU thread pool exists when it forks
    log_environment()
    try:
        prereg = epochs_preregistration(SEEDS) if STAGE == 'EPOCHS' else regimes_preregistration()
        text = json.dumps(prereg, indent=2, sort_keys=True)
        (root / 'preregistration.json').write_text(text)
        log('Preregistration sha256', hashlib.sha256(text.encode()).hexdigest())
        if SMOKE:
            folds = smoke_folds(folds)
        mask_gate(folds)
        worst = check_init_identity()
        log(f'Init identity: max |initial logit difference| across input layouts {worst:.2e}')
        assert worst < 1e-4, 'Wider input layouts must start from the Baseline predictions'
        n_gpu = torch.cuda.device_count() if DEVICE.type == 'cuda' else 0  # NVML count: no CUDA initialization
        workers = WORKERS or default_workers(os.cpu_count() or 1, n_gpu)
        if STAGE == 'EPOCHS':
            jobs = shorten(epochs_jobs(SEEDS))
            log(f'EPOCHS {RUN_TAG}: {len(jobs)} runs in {len(bundle_jobs(jobs))} bundles · seeds {SEEDS} · '
                f'{workers} workers on {n_gpu} GPUs · no new bundle after {DEADLINE_MIN:g} min')
            run_parallel(jobs, folds, root, deadline, workers, hard_deadline)
            return
        jobs = shorten(regimes_screen_jobs())
        log(f'REGIMES screen: {len(jobs)} runs in {len(bundle_jobs(jobs))} bundles · seeds {list(REGIME_SCREEN_SEEDS)} '
            f'· {workers} workers on {n_gpu} GPUs · no new bundle after {REGIME_SCREEN_SHARE * DEADLINE_MIN:g} min')
        run_parallel(jobs, folds, root, T0 + 60 * DEADLINE_MIN * REGIME_SCREEN_SHARE, workers, hard_deadline)
        selection = regime_select(regime_scores(root))
        (root / 'selection.json').write_text(json.dumps(selection, indent=2, sort_keys=True))
        log(f'SELECTION (screen seeds {selection["screen_seeds"]}): {json.dumps(selection["proceed"])}')
        for key, pair in selection['pairs'].items():
            if pair['screened']:
                log(f'  {key}: Baseline {pair["baseline"]:.4f} · ' + ' · '.join(
                    f'{m} lambda* {pair[m]["lambda"]:g} A {pair[m]["advantage"]:+.4f}' for m in ('H2', 'H3')))
            else:
                log(f'  {key}: not screened (incomplete)')
        archive_stage(root)
        confirm_seeds = REGIME_CONFIRM_SEEDS[:2] if SMOKE else REGIME_CONFIRM_SEEDS
        jobs = shorten(regimes_confirm_jobs(selection, confirm_seeds))
        log(f'REGIMES confirm: {len(jobs)} runs · seeds {list(confirm_seeds)} · no new bundle after '
            f'{DEADLINE_MIN:g} min')
        run_parallel(jobs, folds, root, deadline, workers, hard_deadline)
    finally:
        table = collect(root)
        collect_checkpoints(root)
        runs = len(table)  # one row per run and cutoff rule
        log(f'Archive {archive_stage(root)}')
        log(f'STAGE {STAGE} {RUN_TAG} COMPLETE · {runs // 2 if runs else 0} runs · '
            f'{(time.time() - T0) / 60:.1f} min since start')


# ================================================================ Check-in 5 pipeline (dependency-ordered stages)
# BANDINFO (CPU: leakage check, fixes the input bands) -> C5SMOKE (GPU gates, timing) -> ENCSEL (ResNet-18 vs 34)
# -> CROP (32x32 vs 64x64) -> in parallel: LOSS (dense: base loss, then H2/H3 lambda) and SPARSE_TA (Claude's
# sparse-label experiment with every base loss, then the TA controls). Each stage reads the previous decisions
# from its header lines (BAND_SET, C5_ENCODER, C5_PATCH/CROPS/BATCH, C5_EPOCHS); every decision rule is written to
# preregistration.json before training and reads validation (LOLO: held-out-lake dev) metrics only.
C5_STAGES = ('C5SMOKE', 'ENCSEL', 'CROP', 'LOSS', 'SPARSE_TA', 'C5RESUME')
# C5RESUME: finish a deadline-cut stage. C5_JOBS = explicit [split, lake, cfg] list (built locally with that stage's
# job builders minus its finished runs, in priority order); results go to stage_<C5_RESUME_OF>_resume.
C5_RESUME_OF = globals().get('C5_RESUME_OF')
C5_JOBS = list(globals().get('C5_JOBS') or ())
C5_SEEDS = list(globals().get('C5_SEEDS') or (1, 2, 3))
C5_EPOCHS = int(globals().get('C5_EPOCHS') or 16)
C5_CHECKPOINTS = (2, 4, 8, 12, 16, 20, 24)
C5_ENCODER = globals().get('C5_ENCODER') or 'r18'
C5_PATCH, C5_CROPS, C5_BATCH = (int(globals().get(k) or d) for k, d in
                                (('C5_PATCH', 32), ('C5_CROPS', 8), ('C5_BATCH', 32)))
C5_SHARE = float(globals().get('C5_SHARE') or 0.5)  # two-part stages: no new part-1 bundle after this deadline share
ALL_SPLITS = ('leave_one_lake_out', 'per_lake', 'yearwise')
INDIST_SPLITS = ('per_lake', 'yearwise')
BASE_LOSS_NAMES = ('L1', 'BCE', 'Dice', 'BCE+Dice')
LAMBDA_GRID = (0.1, 0.3, 1.0, 3.0)
CROP_GEOMETRIES = {'p32c8b32': (32, 8, 32), 'p64c2b8': (64, 2, 8)}  # 64x64 x 2 crops, batch 8: same pixels/step
CLAUDE_SPARSE_LAMBDA = {'per_lake': {'H2': 0.3, 'H3': 1.0}, 'yearwise': {'H2': 1.0, 'H3': 1.0},  # REGIMES confirm
                        'leave_one_lake_out': {'H2': 0.1, 'H3': 3.0}}  # LOLO: Ira's Batch 2/3 (the pilot's)
FRACTIONS = ('sparse0.0001', 'sparse0.01', 'sparse0.1')  # with sparse0.001 and dense: the label-fraction curve
C5_TIE = 1e-9


def c5_cfg(method, lam, seed, condition, loss, encoder=None, geometry=None, pretrained=True, freeze=False,
           epochs=None):
    patch, crops, batch = geometry or (C5_PATCH, C5_CROPS, C5_BATCH)
    cfg = dict(arm_cfg(method, lam, seed), epochs=C5_EPOCHS if epochs is None else epochs, condition=condition,
               loss=loss, patch=patch, crops=crops, batch=batch, encoder=encoder or C5_ENCODER)
    if not pretrained:
        cfg['pretrained'] = False
    if freeze:
        cfg['freeze'] = True
    cfg['checkpoints'] = [e for e in C5_CHECKPOINTS if e <= cfg['epochs']]
    return cfg


def reference_cfg(method, condition='dense'):
    return dict(method=method, lam=0.0, warmup=0, use_target=False, seed=0, epochs=0, condition=condition)


def encsel_jobs(seeds):
    """ResNet-18 vs ResNet-34 (both ImageNet, same recipe): dense Baseline, the split's loss family."""
    return [(split, lake, c5_cfg('Baseline', 0.0, seed, 'dense', LOSS_FAMILY[split], encoder=encoder))
            for seed in seeds for split in ALL_SPLITS for lake in LAKES for encoder in ('r18', 'r34')]


def crop_jobs(seeds):
    """32x32 x 8 crops (batch 32) vs 64x64 x 2 crops (batch 8, the same pixels per step and per epoch):
    Baseline / H2 / H3 at Ira's Batch-3 lambdas, dense and 0.1% labels, per_lake and yearwise."""
    jobs = []
    for seed in seeds:
        for condition in ('dense', 'sparse0.001'):
            for split in INDIST_SPLITS:
                for lake in LAKES:
                    for name, geometry in CROP_GEOMETRIES.items():
                        for method in ('Baseline', 'H2', 'H3'):
                            lam = 0.0 if method == 'Baseline' else IRA_LAMBDA[split][method]
                            jobs.append((split, lake, c5_cfg(method, lam, seed, condition, LOSS_FAMILY[split],
                                                             geometry=geometry)))
    return jobs


def loss_jobs_a(seeds):
    """Dense Baseline with each base loss."""
    return [(split, lake, c5_cfg('Baseline', 0.0, seed, 'dense', loss)) for seed in seeds for split in ALL_SPLITS
            for lake in LAKES for loss in BASE_LOSS_NAMES]


def loss_jobs_b(seeds, selection):
    """H2 / H3 at every grid lambda, with the split's loss family and the best other base loss."""
    jobs = []
    for seed in seeds:
        for split in ALL_SPLITS:
            for lake in LAKES:
                for loss in selection['losses'][split]:
                    jobs += [(split, lake, c5_cfg(method, lam, seed, 'dense', loss)) for method in ('H2', 'H3')
                             for lam in LAMBDA_GRID]
    return jobs


def sparse_jobs(seeds):
    """Claude's REGIMES sparse-label confirmation (0.1% labels, his lambdas), with every base loss, all splits."""
    jobs = []
    for seed in seeds:
        for split in ALL_SPLITS:
            for lake in LAKES:
                for loss in BASE_LOSS_NAMES:
                    for method in ('Baseline', 'H2', 'H3'):
                        lam = 0.0 if method == 'Baseline' else CLAUDE_SPARSE_LAMBDA[split][method]
                        jobs.append((split, lake, c5_cfg(method, lam, seed, 'sparse0.001', loss)))
    return jobs


def ta_jobs(seeds):
    """Is the model learning from the labels or riding on ImageNet weights? Label-free references (once), the
    initial model (epoch 0), from-scratch and frozen-encoder models, a label-shuffle control and the label-fraction
    curve. The fine-tuned references at 0.1% and dense come from SPARSE_TA part 1 and ENCSEL/LOSS (same config)."""
    jobs = [(split, lake, reference_cfg(m)) for split in ALL_SPLITS for lake in LAKES for m in REFERENCE_METHODS]
    for seed in seeds:
        for split in ALL_SPLITS:
            family = LOSS_FAMILY[split]
            for lake in LAKES:
                jobs += [(split, lake, c5_cfg('Baseline', 0.0, seed, 'dense', family, epochs=0)),
                         (split, lake, c5_cfg('Baseline', 0.0, seed, 'dense', family, pretrained=False, epochs=0))]
                for condition in ('sparse0.001', 'dense'):
                    jobs += [(split, lake, c5_cfg('Baseline', 0.0, seed, condition, family, pretrained=False)),
                             (split, lake, c5_cfg('Baseline', 0.0, seed, condition, family, freeze=True))]
                jobs.append((split, lake, c5_cfg('Baseline', 0.0, seed, 'shuffle0.001', family)))
                jobs += [(split, lake, c5_cfg('Baseline', 0.0, seed, condition, family))
                         for condition in (*FRACTIONS, 'dense')]  # 'dense' = the fine-tuned dense reference
    return jobs


def c5_scores(root):
    """Selection view of finished runs: identifiers plus best-epoch validation and LOLO dev macro-F1 only."""
    rows = []
    for path in sorted(root.rglob('summary.json')):
        s = json.loads(path.read_text())
        dev = {d['cutoff_rule']: d['macro_f1'] for d in s.get('dev', [])}
        rows.append(dict(split=s['split'], lake=s['lake'], method=s['method'], spatial_lambda=s['spatial_lambda'],
                         seed=s['seed'], condition=s.get('condition', 'dense'), loss=s['loss_family'],
                         encoder=s.get('encoder', 'r18'), geometry=f"p{s.get('patch', 32)}c{s.get('crops', 8)}"
                                                                   f"b{s.get('batch', 32)}",
                         pretrained=s.get('pretrained', True), freeze=s.get('freeze', False), epochs=s['epochs'],
                         val_macro_f1=s['val_macro_f1'], dev_macro_f1=dev.get('fixed_0.50', np.nan)))
    return pd.DataFrame(rows)


def split_metric(split):
    return 'dev_macro_f1' if split == 'leave_one_lake_out' else 'val_macro_f1'


def lake_seed_means(frame, split, by):
    """Equal-weight lake mean per seed, then mean over the seeds complete for every candidate in `by`."""
    metric = split_metric(split)
    rows = frame.loc[frame.split.eq(split)]
    counts = rows.groupby(['seed', *by]).lake.nunique().unstack(by)
    complete = counts.index[(counts == len(LAKES)).all(axis=1)] if len(counts) else []
    rows = rows.loc[rows.seed.isin(complete)]
    if rows.empty:
        return pd.Series(dtype=float), list(complete)
    return rows.groupby(['seed', *by])[metric].mean().groupby(by).mean(), [int(s) for s in complete]


def select_encoder(scores):
    """ResNet-34 replaces ResNet-18 only if its mean over the three protocols of the equal-weight 5-lake score
    (per_lake/yearwise: validation macro-F1; LOLO: held-out-lake dev macro-F1; averaged over complete seeds) is
    higher; ties keep ResNet-18 (smaller, the earlier model)."""
    out = {'per_split': {}, 'seeds': {}}
    for split in ALL_SPLITS:
        means, seeds = lake_seed_means(scores, split, ['encoder'])
        out['per_split'][split] = {k: float(v) for k, v in means.items()}
        out['seeds'][split] = seeds
    if not all({'r18', 'r34'} <= set(out['per_split'][s]) for s in ALL_SPLITS):
        out.update(encoder='r18', incomplete=True)  # fallback: keep ResNet-18
        return out
    overall = {e: float(np.mean([out['per_split'][s][e] for s in ALL_SPLITS])) for e in ('r18', 'r34')}
    out['overall'] = overall
    out['encoder'] = 'r34' if overall['r34'] > overall['r18'] + C5_TIE else 'r18'
    return out


def select_crop(scores):
    """The crop geometry with the higher mean validation macro-F1 over all arms (Baseline, H2, H3), both label
    conditions and both in-distribution protocols (equal-weight lakes, complete seeds). All arms count, so the
    choice cannot favour the regularisers over the Baseline. Ties keep 32 x 32."""
    out = {'per_cell': {}}
    cells = []
    for split in INDIST_SPLITS:
        for condition in ('dense', 'sparse0.001'):
            for method in ('Baseline', 'H2', 'H3'):
                part = scores.loc[scores.condition.eq(condition) & scores.method.eq(method)]
                means, seeds = lake_seed_means(part, split, ['geometry'])
                out['per_cell'][f'{split}/{condition}/{method}'] = dict(means={k: float(v) for k, v in means.items()},
                                                                       seeds=seeds)
                cells.append(means)
    table = pd.concat(cells, axis=1)
    if table.empty or 'p32c8b32' not in table.index or table.isna().any().any():
        out.update(geometry='p32c8b32', patch_crops_batch=CROP_GEOMETRIES['p32c8b32'], incomplete=True)
        return out
    overall = table.mean(axis=1).to_dict()
    h_only = pd.concat([c for key, c in zip(out['per_cell'], cells) if not key.endswith('Baseline')],
                       axis=1).mean(axis=1).to_dict()
    out['overall'], out['h2_h3_only (reported, not used)'] = overall, h_only
    best = max(overall, key=overall.get)
    out['geometry'] = best if overall[best] > overall['p32c8b32'] + C5_TIE else 'p32c8b32'
    out['patch_crops_batch'] = CROP_GEOMETRIES[out['geometry']]
    return out


def select_loss(scores):
    """Per protocol: the best of the base losses other than the protocol's loss family (Ira's), by the
    equal-weight 5-lake score (validation; LOLO: held-out-lake dev), complete seeds; ties keep the listed order."""
    out = {'losses': {}, 'means': {}}
    base = scores.loc[scores.method.eq('Baseline') & scores.condition.eq('dense')]
    for split in ALL_SPLITS:
        means, seeds = lake_seed_means(base, split, ['loss'])
        others = [loss for loss in BASE_LOSS_NAMES if loss != LOSS_FAMILY[split] and loss in means]
        if not others:  # fallback (no complete seed): the first listed alternative
            others = [loss for loss in BASE_LOSS_NAMES if loss != LOSS_FAMILY[split]][:1]
            means = {others[0]: np.nan}
            out.setdefault('incomplete', []).append(split)
        best = max(others, key=lambda loss: (means[loss], -others.index(loss)))
        out['losses'][split] = [LOSS_FAMILY[split], best]
        out['means'][split] = dict(means={k: float(v) for k, v in means.items()}, seeds=seeds)
    return out


def select_lambda(scores, losses):
    """Per protocol, loss and method: lambda* from LAMBDA_GRID by the equal-weight 5-lake score (validation macro-F1,
    complete seeds; ties -> smaller lambda). LOLO is nested: fold T's lambda maximizes the mean held-out-lake dev
    macro-F1 of the OTHER four folds, so no fold chooses on its own held-out lake."""
    out = {}
    for split in ALL_SPLITS:
        for loss in losses[split]:
            for method in ('H2', 'H3'):
                part = scores.loc[scores.method.eq(method) & scores.loss.eq(loss) & scores.condition.eq('dense')
                                  & scores.split.eq(split)]
                key = f'{split}/{loss}/{method}'
                if part.empty:  # e.g. a deadline stopped the stage before this arm ran
                    out[key] = dict(lambda_by_lake={}, missing=True)
                    continue
                if split != 'leave_one_lake_out':
                    means, seeds = lake_seed_means(part, split, ['spatial_lambda'])
                    if means.empty:
                        out[key] = dict(lambda_by_lake={}, missing=True)
                        continue
                    best = max(means.values)
                    lam = min(l for l, v in means.items() if v >= best - C5_TIE)
                    out[key] = dict(lambda_by_lake={lake: float(lam) for lake in LAKES}, seeds=seeds,
                                    means={f'{l:g}': float(v) for l, v in means.items()})
                    continue
                rows = part.loc[part.split.eq(split)]
                per = rows.groupby(['lake', 'spatial_lambda', 'seed']).dev_macro_f1.mean().groupby(
                    ['lake', 'spatial_lambda']).mean().unstack('spatial_lambda')
                chosen = {}
                for lake in LAKES:
                    others = per.drop(index=lake, errors='ignore').mean()
                    best = others.max()
                    chosen[lake] = float(min(l for l, v in others.items() if v >= best - C5_TIE))
                out[key] = dict(lambda_by_lake=chosen, nested=True)
    return out


def c5_preregistration():
    rules = {'ENCSEL': select_encoder.__doc__, 'CROP': select_crop.__doc__,
             'LOSS': {'part1': select_loss.__doc__, 'part2': select_lambda.__doc__},
             'SPARSE_TA': 'No selection. Part 1 = Claude REGIMES sparse confirmation (lambdas fixed in advance) with '
                          'every base loss; part 2 = TA controls (descriptive).',
             'C5SMOKE': 'Gates only.',
             'C5RESUME': f'Resume of {C5_RESUME_OF}: the runs its deadline cut, same configs, explicit list.'}
    return {'stage': STAGE, 'run_tag': RUN_TAG, 'band_set': BAND_SET,
            'input_bands': [BAND_NAMES[b] for b in BAND_POSITIONS], 'seeds': C5_SEEDS, 'epochs': C5_EPOCHS,
            'checkpoints': [e for e in C5_CHECKPOINTS if e <= C5_EPOCHS], 'encoder': C5_ENCODER,
            'crop': dict(patch=C5_PATCH, crops=C5_CROPS, batch=C5_BATCH), 'deterministic': DETERMINISTIC,
            'det_warn_only': DET_WARN_ONLY, 'loss_family': LOSS_FAMILY, 'ira_lambda': IRA_LAMBDA,
            'claude_sparse_lambda': CLAUDE_SPARSE_LAMBDA, 'lambda_grid': list(LAMBDA_GRID),
            'crop_geometries': CROP_GEOMETRIES, 'deadline_minutes': DEADLINE_MIN, 'part1_share': C5_SHARE,
            'rule': rules[STAGE],
            'evaluation': 'Validation (best epoch) and test always use the real dense NDCI >= 0.10 masks at cutoff '
                          '0.50; test metrics are never read by any rule. Seed-major order; no new bundle after the '
                          'deadline; a seed counts only through complete (lake, seed) bundles.',
            'primary_endpoint': 'Paired lake x seed difference in pooled test macro-F1 (cutoff 0.50) vs the same-seed, '
                                'same-loss Baseline; exact sign-flip test, Holm within each stage; descriptive '
                                'otherwise. With 3 seeds, differences below about 0.03 are not resolvable.',
            'jobs': {'ENCSEL': encsel_jobs, 'CROP': crop_jobs, 'LOSS': loss_jobs_a, 'SPARSE_TA': sparse_jobs,
                     'C5SMOKE': lambda seeds: [], 'C5RESUME': lambda seeds: C5_JOBS}[STAGE](C5_SEEDS)}


def c5_smoke(folds, root, workers):
    """GPU gates: deterministic reruns are identical, the matrix resize equals F.interpolate on the GPU, every new
    code path runs; 2-epoch timings per arm type to size the overnight kernels."""
    two = dict(epochs=2)
    same = ('per_lake', 'dianchi_lake', c5_cfg('H3', 1.0, 1, 'sparse0.001', 'BCE+Dice', **two))
    timing = []
    for split, lake in [('per_lake', 'clear_lake'), ('leave_one_lake_out', 'western_lake_erie')]:
        family = LOSS_FAMILY[split]
        timing += [(split, lake, c5_cfg('Baseline', 0.0, 1, 'dense', family, **two)),
                   (split, lake, c5_cfg('H3', 1.0, 1, 'sparse0.001', 'L1', **two)),
                   (split, lake, c5_cfg('H2', 0.3, 1, 'dense', 'Dice', **two)),
                   (split, lake, c5_cfg('Baseline', 0.0, 1, 'dense', family, encoder='r34', **two)),
                   (split, lake, c5_cfg('Baseline', 0.0, 1, 'dense', family, geometry=(64, 2, 8), **two)),
                   (split, lake, c5_cfg('Baseline', 0.0, 1, 'shuffle0.001', family, freeze=True, **two)),
                   (split, lake, c5_cfg('Baseline', 0.0, 1, 'sparse0.1', family, pretrained=False, **two)),
                   (split, lake, c5_cfg('Baseline', 0.0, 1, 'dense', family, epochs=0)),
                   *[(split, lake, reference_cfg(m)) for m in REFERENCE_METHODS]]
    deadline = time.time() + 3600
    for sub in ('rerun_a', 'rerun_b'):
        run_parallel([same], folds, root / sub, deadline, 1)
    a, b = (root / sub / run_name(*same) for sub in ('rerun_a', 'rerun_b'))
    def same(f):  # exact equality of every value except wall-clock timing
        x, y = (pd.read_csv(d / f).drop(columns=['epoch_seconds'], errors='ignore') for d in (a, b))
        return bool(x.equals(y))

    identical = {f: same(f) for f in ('history.csv', 'test_per_scene.csv', 'checkpoints.csv') if (a / f).is_file()}
    log(f'DETERMINISM identical files: {identical}')
    run_parallel(timing, folds, root / 'timing', deadline, workers)
    times = c5_scores(root / 'timing').assign(minutes=[json.loads(p.read_text())['run_minutes'] for p in
                                                        sorted((root / 'timing').rglob('summary.json'))])
    times.to_csv(root / 'timing.csv', index=False)
    log('TIMING (2 epochs unless epochs=0)\n' + times[['split', 'method', 'condition', 'loss', 'encoder', 'geometry',
                                                        'pretrained', 'freeze', 'epochs', 'minutes']].to_string())
    gpu = {}
    if torch.cuda.is_available():  # the parent has not initialized CUDA before the pools above (fork safety)
        x = torch.randn(2, 16, 37, 53, device='cuda', dtype=torch.float32)
        ref = F.interpolate(x, size=(75, 101), mode='bilinear', align_corners=False)
        gpu['resize_max_abs_diff'] = float((resize_bilinear(x, (75, 101)) - ref).abs().max()) if DETERMINISTIC else None
    report = dict(identical=identical, all_identical=bool(identical) and all(identical.values()), **gpu)
    (root / 'smoke_report.json').write_text(json.dumps(report, indent=2))
    log(f'SMOKE REPORT {json.dumps(report)}')


def main_c5(folds):
    stage_name = f'{C5_RESUME_OF}_resume' if STAGE == 'C5RESUME' else f'{STAGE}_{RUN_TAG}'
    root = OUT / (f'stage_{stage_name}' + ('_smoke' if SMOKE else ''))
    root.mkdir(parents=True, exist_ok=True)
    deadline = T0 + 60 * DEADLINE_MIN
    hard_deadline = deadline + 60 * HARD_GRACE_MIN
    torch.set_num_threads(1)
    log_environment()
    log(f'Check-in 5 · stage {STAGE} · bands {[BAND_NAMES[b] for b in BAND_POSITIONS]} · encoder {C5_ENCODER} · '
        f'crop {C5_PATCH}x{C5_PATCH} x{C5_CROPS} batch {C5_BATCH} · epochs {C5_EPOCHS} · seeds {C5_SEEDS} · '
        f'deterministic {DETERMINISTIC} (warn_only {DET_WARN_ONLY})')
    try:
        text = json.dumps(c5_preregistration(), indent=2, sort_keys=True, default=str)
        (root / 'preregistration.json').write_text(text)
        log('Preregistration sha256', hashlib.sha256(text.encode()).hexdigest())
        if SMOKE:
            folds = smoke_folds(folds)
        mask_gate(folds)
        if BAND_SET == 'no_B4B5':
            worst = check_init_identity()
            log(f'Init identity: max |initial logit difference| across input layouts {worst:.2e}')
            assert worst < 1e-4
        n_gpu = torch.cuda.device_count() if DEVICE.type == 'cuda' else 0
        workers = WORKERS or default_workers(os.cpu_count() or 1, n_gpu)
        short = (lambda jobs: [(s, l, dict(c, epochs=min(c['epochs'], 1), checkpoints=[1][:c['epochs']]))
                               for s, l, c in jobs]) if SMOKE else (lambda jobs: jobs)
        seeds = C5_SEEDS[:1] if SMOKE else C5_SEEDS
        part1_deadline = T0 + 60 * DEADLINE_MIN * C5_SHARE

        def run(jobs, until, label):
            log(f'{label}: {len(jobs)} runs in {len(bundle_jobs(jobs))} bundles · {workers} workers on {n_gpu} GPUs · '
                f'no new bundle after {(until - T0) / 60:.0f} min')
            return run_parallel(jobs, folds, root, until, workers, hard_deadline)

        if STAGE == 'C5SMOKE':
            c5_smoke(folds, root, workers)
        elif STAGE in ('ENCSEL', 'CROP'):
            run(short((encsel_jobs if STAGE == 'ENCSEL' else crop_jobs)(seeds)), deadline, STAGE)
            selection = (select_encoder if STAGE == 'ENCSEL' else select_crop)(c5_scores(root))
            (root / 'selection.json').write_text(json.dumps(selection, indent=2, sort_keys=True))
            log(f'SELECTION {json.dumps(selection)}')
        elif STAGE == 'LOSS':
            run(short(loss_jobs_a(seeds)), part1_deadline, 'LOSS part 1 (base losses)')
            losses = select_loss(c5_scores(root))
            (root / 'selection_losses.json').write_text(json.dumps(losses, indent=2, sort_keys=True))
            log(f'SELECTION losses {json.dumps(losses["losses"])}')
            archive_stage(root)
            run(short(loss_jobs_b(seeds, losses)), deadline, 'LOSS part 2 (H2/H3 lambda grid)')
            lambdas = select_lambda(c5_scores(root), losses['losses'])
            (root / 'selection_lambdas.json').write_text(json.dumps(lambdas, indent=2, sort_keys=True))
            log(f'SELECTION lambdas {json.dumps({k: v["lambda_by_lake"] for k, v in lambdas.items()})}')
        elif STAGE == 'SPARSE_TA':
            run(short(sparse_jobs(seeds)), part1_deadline, "SPARSE_TA part 1 (Claude's sparse experiment)")
            archive_stage(root)
            run(short(ta_jobs(seeds)), deadline, 'SPARSE_TA part 2 (TA controls)')
        elif STAGE == 'C5RESUME':
            run(short([(s, l, dict(c)) for s, l, c in C5_JOBS]), deadline, f'{C5_RESUME_OF} resume')
    finally:
        table = collect(root)
        collect_checkpoints(root)
        log(f'Archive {archive_stage(root)}')
        log(f'STAGE {STAGE} {RUN_TAG} COMPLETE · {len(table) // 2 if len(table) else 0} runs · '
            f'{(time.time() - T0) / 60:.1f} min since start')


# ---------------------------------------------------------------- BANDINFO: input-band leakage check (CPU)
NEAR_DUPLICATE_R2 = 0.98  # an input band that alone explains >= 98% of B4 or B5 is a stand-in for an NDCI band
RECONSTRUCT_R2 = 0.95  # inputs that reconstruct NDCI itself with R2 >= 0.95 make the label a near-function of them
LEAK_LAKES = 3  # ... in at least 3 of the 5 lakes
MAX_DROPPED = 2


def bandinfo_pixels(frame, rng):
    """1024 random usable pixels per scene: raw reflectance of all 8 bands, NDCI and the label."""
    rows = []
    for r in frame.itertuples(index=False):
        ndci, usable, raw = read_ndci(IMAGES / r.lake / r.filename)
        ids = np.flatnonzero(usable)
        ids = rng.choice(ids, min(1024, ids.size), replace=False)
        flat = raw.reshape(raw.shape[0], -1)[:, ids].astype(np.float64) / 10_000
        rows.append(pd.DataFrame({**{BAND_NAMES[b]: flat[b - 1] for b in range(1, 9)},
                                  'NDCI': ndci.reshape(-1)[ids], 'filename': r.filename}))
    return pd.concat(rows, ignore_index=True)


def main_bandinfo(folds):
    """Item 1: band correlations and leakage. Per lake, yearwise split (train 2021-23 fit, 2025 test scored)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import f1_score, r2_score
    root = OUT / (f'stage_BANDINFO_{RUN_TAG}' + ('_smoke' if SMOKE else ''))
    root.mkdir(parents=True, exist_ok=True)
    if SMOKE:  # local code-path check on the sample scenes only
        folds = smoke_folds(folds)
    inputs = [BAND_NAMES[b] for b in BAND_SETS['no_B4B5']]
    corr, dup, recon, clf = [], [], [], []
    for lake in LAKES:
        frame = folds[('yearwise', lake)]
        rng = np.random.default_rng(NORM_SEED)
        train = bandinfo_pixels(frame.loc[frame.split.eq('train')], rng)
        test = bandinfo_pixels(frame.loc[frame.split.eq('test')], rng)
        log(f'BANDINFO {lake}: {len(train)} train / {len(test)} test pixels')
        cols = [BAND_NAMES[b] for b in range(1, 9)] + ['NDCI']
        for method in ('pearson', 'spearman'):
            c = train[cols].corr(method=method)
            corr += [dict(lake=lake, method=method, a=a, b=b, r=float(c.loc[a, b])) for a in cols for b in cols]
        for band in inputs:
            for target in ('B4', 'B5'):
                fit = LinearRegression().fit(train[[band]], train[target])
                dup.append(dict(lake=lake, band=band, target=target,
                                test_r2=float(r2_score(test[target], fit.predict(test[[band]])))))
        y_train, y_test = train.NDCI >= 0.10, test.NDCI >= 0.10
        for dropped in [None] + inputs:
            used = [b for b in inputs if b != dropped]
            gbr = HistGradientBoostingRegressor(random_state=0).fit(train[used], train.NDCI)
            lin = LinearRegression().fit(train[used], train.NDCI)
            recon.append(dict(lake=lake, dropped=dropped or 'none', bands=','.join(used),
                              gbm_test_r2=float(r2_score(test.NDCI, gbr.predict(test[used]))),
                              linear_test_r2=float(r2_score(test.NDCI, lin.predict(test[used])))))
            if y_train.nunique() == 2:
                gbc = HistGradientBoostingClassifier(random_state=0).fit(train[used], y_train)
                clf.append(dict(lake=lake, dropped=dropped or 'none',
                                pixel_macro_f1=float(f1_score(y_test, gbc.predict(test[used]), average='macro')),
                                test_positive_pct=float(100 * y_test.mean())))
    corr, dup, recon, clf = (pd.DataFrame(x) for x in (corr, dup, recon, clf))
    for name, table in [('correlations', corr), ('near_duplicate', dup), ('ndci_reconstruction', recon),
                        ('pixel_classifier', clf)]:
        table.to_csv(root / f'bandinfo_{name}.csv', index=False)
    # Preregistered decision (rule text below, written with the result)
    flagged = []
    for band in inputs:
        lakes = dup.loc[dup.band.eq(band)].groupby('lake').test_r2.max()
        if (lakes >= NEAR_DUPLICATE_R2).sum() >= LEAK_LAKES:
            flagged.append((band, 'near-duplicate of B4/B5'))
    full = recon.loc[recon.dropped.eq('none')].set_index('lake').gbm_test_r2
    reconstructs = int((full >= RECONSTRUCT_R2).sum()) >= LEAK_LAKES
    if reconstructs:  # greedy: drop the input whose removal lowers the median-lake NDCI R2 most (single-drop table)
        drops = recon.loc[recon.dropped.ne('none')].groupby('dropped').gbm_test_r2.median().sort_values()
        for band in drops.index:
            if len(flagged) >= MAX_DROPPED:
                break
            if band not in [b for b, _ in flagged]:
                flagged.append((band, 'largest contributor to NDCI reconstruction'))
                break
    dropped = [b for b, _ in flagged][:MAX_DROPPED]
    band_set = 'no_B4B5' + ''.join(f'-{b}' for b in dropped)
    decision = dict(
        band_set=band_set, dropped=dropped, reasons=dict(flagged),
        full_input_ndci_gbm_test_r2=full.to_dict(), reconstructs_ndci=reconstructs,
        rule=(f'An input band leaks if, alone, it explains >= {NEAR_DUPLICATE_R2:.0%} of B4 or B5 (linear R2 on '
              f'held-out 2025 pixels) in >= {LEAK_LAKES}/5 lakes. In addition, if the six inputs reconstruct NDCI '
              f'itself (gradient-boosting R2 on held-out pixels) >= {RECONSTRUCT_R2} in >= {LEAK_LAKES}/5 lakes, the '
              f'input whose removal lowers that R2 most is dropped. At most {MAX_DROPPED} bands are dropped. '
              'High but sub-threshold correlation is expected physics (neighbouring bands), not leakage, and is '
              'reported descriptively.'))
    (root / 'band_selection.json').write_text(json.dumps(decision, indent=2, sort_keys=True))
    log(f'BAND DECISION {json.dumps(decision)}')
    log(f'Archive {archive_stage(root)}')


def main():
    log(f'Stage {STAGE} · bands {BAND_SET} {[BAND_NAMES[b] for b in BAND_POSITIONS]} on {DEVICE} · '
        f'data {SCENE_INDEX.parent} · manifests {MANIFESTS}')
    folds = load_manifests()
    assert len(folds) == 15 or STAGE == 'smoke', f'Expected 15 fold manifests, found {len(folds)}'
    if STAGE == 'BANDINFO':
        main_bandinfo(folds)
        return
    if STAGE in C5_STAGES:
        main_c5(folds)
        return
    if STAGE in OVERNIGHT_STAGES:
        main_overnight(folds)
        return
    if STAGE in CONTEXT_STAGES:
        main_context(folds)
        return
    jobs = plan(STAGE)
    root = OUT / f'stage_{STAGE}'
    root.mkdir(parents=True, exist_ok=True)
    prereg = {'stage': STAGE, 'jobs': [[s, l, c] for s, l, c in jobs],
              'selection_rule': 'Per split and method family: maximize equal-weight 5-lake mean of best-epoch '
                                'validation macro-F1 at cutoff 0.50; Baseline (lambda 0) is a candidate; ties '
                                'prefer weaker lambda, then source-only. Test metrics never used for selection.',
              'cutoff_rule': 'Per run, cutoff in 0.30..0.70 maximizing validation macro-F1; ties nearest 0.50.',
              'target_pool': 'LOLO only: held-out lake yearwise-train scenes (2021-2023), unlabeled; spatial '
                             'term only, BatchNorm statistics frozen for that pass.'}
    text = json.dumps(prereg, indent=2, sort_keys=True)
    (root / 'preregistration.json').write_text(text)
    log('Preregistration sha256', hashlib.sha256(text.encode()).hexdigest(), f'· {len(jobs)} runs')

    if STAGE == 'smoke':
        available = {p.name for p in IMAGES.rglob('*.tif')}
        folds = {k: v.loc[v.filename.isin(available)] for k, v in folds.items()}
    mask_gate(folds)

    started = time.perf_counter()
    by_fold = {}
    for split, lake, cfg in jobs:
        by_fold.setdefault((split, lake), []).append(cfg)
    for (split, lake), cfgs in by_fold.items():
        pool = target_pool(folds, lake) if split == 'leave_one_lake_out' and any(
            c['use_target'] for c in cfgs) else None
        if pool is not None and STAGE == 'smoke':
            pool = pool.loc[pool.filename.isin({p.name for p in IMAGES.rglob('*.tif')})]
        fold = Fold(split, lake, folds[(split, lake)], pool)
        log(f'FOLD {split}/{lake}: train {len(fold.scenes["train"])} · val {len(fold.scenes["validation"])} '
            f'· test {len(fold.scenes["test"])} · target-unlabeled {len(fold.target)} · sigma {fold.sigma:.4f}')
        for cfg in cfgs:
            run_one(fold, cfg, root)
        collect(root)
        log(f'elapsed {(time.perf_counter() - started) / 60:.1f} min')
    table = collect(root)
    log(f'STAGE {STAGE} COMPLETE · {table.drop_duplicates(["split", "lake", "method", "spatial_lambda", "use_target", "seed"]).shape[0]} runs')


if __name__ == '__main__':
    main()
