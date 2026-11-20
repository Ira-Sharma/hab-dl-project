"""Frozen scene splits, train-only normalization and matched crop sampling."""
import hashlib
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from .settings import *
from .reference_masks import *
SCENES={}

def load_scene(lake, filename):
    if filename not in SCENES:
        ndci, usable, raw = read_ndci(IMAGES / lake / filename)
        image = raw[[b - 1 for b in BAND_POSITIONS]]
        scl_water = (raw[8] == 6) & (raw != 65535).all(axis=0)
        median = np.median(image[:, scl_water], axis=1) if scl_water.any() else np.zeros(len(image))
        SCENES[filename] = dict(image=np.ascontiguousarray(image), usable=usable, ref=usable & (ndci >= 0.1), water_median=median.astype(np.float32))
    return SCENES[filename]

def load_manifests():
    folds = {}
    for path in sorted(MANIFESTS.rglob('scene_split.csv')):
        split, lake = (path.parent.parent.name, path.parent.name)
        if split in LOSS_FAMILY and lake in LAKES:
            assert (split, lake) not in folds, f'Duplicate manifest {path}'
            folds[split, lake] = pd.read_csv(path)
    return folds

def mask_gate(folds):
    rows = pd.concat(folds.values()).drop_duplicates('filename')
    available = {p.name for p in IMAGES.rglob('*.tif')}
    rows = rows.loc[rows.filename.isin(available)]
    bad = []
    for r in rows.itertuples(index=False):
        s = load_scene(r.lake, r.filename)
        if int(s['usable'].sum()) != r.usable_pixels or int(s['ref'].sum()) != r.positive_pixels_010:
            bad.append((r.filename, int(s['usable'].sum()), r.usable_pixels, int(s['ref'].sum()), r.positive_pixels_010))
    log(f'Mask gate: {len(rows) - len(bad)}/{len(rows)} scenes match saved usable/positive counts')
    assert not bad, f'Mask mismatch (first 5): {bad[:5]}'
    return len(rows)

class Fold:

    def __init__(self, split, lake, frame, target_pool=None, dev_frame=None, condition='dense'):
        self.split, self.lake, self.condition = (split, lake, condition)
        kind, level = CONDITIONS[condition]
        order = lambda f: f.sort_values(['date_utc', 'filename']).reset_index(drop=True)
        self.frames = {k: order(frame.loc[frame.split.eq(k)]) for k in ['train', 'validation', 'test']}
        if kind == 'few':
            self.frames['train'] = few_subset(self.frames['train'], level, f'{split}/{lake}')
        if dev_frame is not None:
            assert not set(dev_frame.filename) & set(frame.filename), 'dev scenes overlap the fold'
            self.frames['dev'] = order(dev_frame)
        self.scenes = {k: [self._scene(r) for r in v.itertuples(index=False)] for k, v in self.frames.items()}
        if kind == 'noise':
            for s in [s for scenes in self.scenes.values() for s in scenes]:
                s['image'] = noisy_image(s['image'], s['filename'], level)
        for s in self.scenes['train']:
            s['anchors'] = np.flatnonzero(s['usable']).astype(np.int32)
            if kind == 'sparse':
                s['labelled'] = sparse_labels(s['usable'], s['filename'], level)
                s['crop_anchors'] = np.flatnonzero(s['labelled']).astype(np.int32)
            elif kind == 'coarse':
                s['ref'] = block_majority(s['ref'], s['usable'], level)
        self.target = []
        if target_pool is not None:
            assert pd.to_datetime(target_pool.date_utc).dt.year.le(2023).all()
            for r in order(target_pool).itertuples(index=False):
                s = load_scene(r.lake, r.filename)
                self.target.append(dict(image=s['image'], usable=s['usable'], water_median=s['water_median'], anchors=np.flatnonzero(s['usable']).astype(np.int32)))
        self.band_mean, self.band_std = self._normalization()
        self.sigma = self._spatial_scale()
        self.signature = hashlib.sha256(frame[['lake', 'filename', 'split']].sort_values(['lake', 'filename']).to_csv(index=False).encode()).hexdigest()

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
            samples.append(s['image'].reshape(len(BAND_POSITIONS), -1)[:, ids].astype(np.float32) / 10000)
        sample = np.concatenate(samples, axis=1)
        return (sample.mean(axis=1).reshape(-1, 1, 1), sample.std(axis=1).clip(min=1e-06).reshape(-1, 1, 1))

    def normalize(self, raw, median=None):
        x = (raw.astype(np.float32) / 10000 - self.band_mean) / self.band_std
        nodata = (raw == 65535).any(axis=0)
        x[:, nodata] = 0
        x = np.clip(x, -8, 8)
        if median is None:
            return x
        m = np.asarray(median, np.float32).reshape(-1, 1, 1) / 10000
        context = np.clip(x - np.clip((m - self.band_mean) / self.band_std, -8, 8), -8, 8)
        context[:, nodata] = 0
        return np.concatenate([x, context])

    def _spatial_scale(self):
        ordered = self.frames['train']
        rng = np.random.default_rng(NORM_SEED)
        distances = []
        for indices in ordered.groupby('lake').indices.values():
            sample = indices[np.linspace(0, len(indices) - 1, min(24, len(indices)), dtype=int)]
            for i in sample:
                s = self.scenes['train'][i]
                x, usable = (self.normalize(s['image']), s['usable'])
                for a, b in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
                    eligible = np.flatnonzero(usable[a] & usable[b])
                    if not eligible.size:
                        continue
                    ids = rng.choice(eligible, min(128, eligible.size), replace=False)
                    xa = x[slice(None), *a].reshape(x.shape[0], -1)[:, ids]
                    xb = x[slice(None), *b].reshape(x.shape[0], -1)[:, ids]
                    d = np.sqrt(np.mean((xa - xb) ** 2, axis=0))
                    distances.append(d[np.isfinite(d) & (d > 0)])
        values = np.concatenate(distances) if distances else np.array([])
        assert values.size, 'No nonzero spectral distances in the training sample.'
        return max(float(np.median(values)), 0.0001)

class RandomWaterCrops(Dataset):

    def __init__(self, fold, scenes, seed, epoch, labeled=True, salt=None, length=None, context=False):
        self.fold, self.scenes, self.seed, self.epoch = (fold, scenes, seed, epoch)
        self.labeled, self.salt, self.context = (labeled, salt, context)
        self.length = length or len(scenes) * CROPS_PER_SCENE

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.labeled:
            scene_id, _ = divmod(index, CROPS_PER_SCENE)
            rng = np.random.default_rng([self.seed, self.epoch, index])
        else:
            rng = np.random.default_rng([self.seed, self.epoch, index, self.salt])
            scene_id = int(rng.integers(len(self.scenes)))
        s = self.scenes[scene_id]
        usable = s['usable']
        h, w = usable.shape
        cy, cx = divmod(int(rng.choice(s.get('crop_anchors', s['anchors']))), w)
        y = int(np.clip(cy - PATCH_SIZE // 2, 0, h - PATCH_SIZE))
        x = int(np.clip(cx - PATCH_SIZE // 2, 0, w - PATCH_SIZE))
        sl = np.s_[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
        target = s['ref'][sl].astype(np.float32) if self.labeled else np.zeros((PATCH_SIZE, PATCH_SIZE), np.float32)
        median = s['water_median'] if self.context else None
        labelled = s['labelled'][sl] if 'labelled' in s else usable[sl]
        return (self.fold.normalize(s['image'][:, sl[0], sl[1]], median), target, usable[sl], labelled)
