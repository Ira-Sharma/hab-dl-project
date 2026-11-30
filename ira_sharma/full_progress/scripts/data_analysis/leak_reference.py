"""Leak reference for the band check: what R2 / pixel F1 does a REAL leak give, on the same pixels?

Reproduces checkin5_experiment.main_bandinfo's pixel sample exactly (yearwise split, rng 42, 1024 usable
pixels per scene, train scenes then test scenes) by streaming the nested data zip once (no extraction).
Usage: leak_reference.py <outer zip> <manifest root> <out dir>
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, r2_score
from stream_unzip import stream_unzip

outer, mroot, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
LAKES = ['clear_lake', 'dianchi_lake', 'northern_lake_okeechobee', 'northern_taihu', 'western_lake_erie']
BANDS = {1: 'B2', 2: 'B3', 3: 'B4', 4: 'B5', 5: 'B6', 6: 'B7', 7: 'B8', 8: 'B11'}
SIX = ['B2', 'B3', 'B6', 'B7', 'B8', 'B11']


def read_ndci(src):  # copy of checkin5_experiment.read_ndci
    raw = src.read()
    assert src.count == 9
    red, red_edge, scl = raw[2].astype(np.float32), raw[3].astype(np.float32), raw[8]
    observed = (scl != 0) & (raw != 65535).all(axis=0)
    water = observed & (scl == 6) & (red > 0) & (red_edge > 0)
    p = np.pad(water, 1, constant_values=False)
    usable = water & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    ndci = np.full(water.shape, np.nan, dtype=np.float32)
    np.divide(red_edge - red, red_edge + red, out=ndci, where=usable)
    return ndci, usable, raw


# 1. pre-compute the sampled positions (same rng sequence as main_bandinfo) from the saved usable counts
plan = {}  # filename -> (lake, part, positions into flatnonzero(usable), expected usable count)
for lake in LAKES:
    f = pd.read_csv(mroot / 'yearwise' / lake / 'scene_split.csv')
    rng = np.random.default_rng(42)
    for part in ('train', 'test'):
        for r in f.loc[f.split.eq(part)].itertuples(index=False):
            n = int(r.usable_pixels)
            plan[r.filename] = (lake, part, rng.choice(n, min(1024, n), replace=False), n)
print(len(plan), 'scenes planned')

# 2. one streaming pass over outer zip -> images.zip -> tifs
rows, seen = [], 0
with zipfile.ZipFile(outer) as z, z.open('bloomwatch_full_data/images.zip') as inner:
    chunks = iter(lambda: inner.read(1 << 20), b'')
    for name, _, body in stream_unzip(chunks):
        name = name.decode()
        data = b''.join(body)
        fn = name.rsplit('/', 1)[-1]
        if fn not in plan:
            continue
        lake, part, pos, n = plan[fn]
        with MemoryFile(io.BytesIO(data)) as mf, mf.open() as src:
            ndci, usable, raw = read_ndci(src)
        ids = np.flatnonzero(usable)
        assert ids.size == n, (fn, ids.size, n)
        ids = ids[pos]
        flat = raw.reshape(raw.shape[0], -1)[:, ids].astype(np.float64) / 10_000
        rows.append(pd.DataFrame({**{BANDS[b]: flat[b - 1] for b in range(1, 9)}, 'NDCI': ndci.reshape(-1)[ids],
                                  'filename': fn, 'lake': lake, 'part': part}))
        seen += 1
assert seen == len(plan), (seen, len(plan))
px = pd.concat(rows, ignore_index=True)
px.to_csv(out / 'pixels.csv.gz', index=False)

# 3. same models as main_bandinfo, on input sets from "ours" to "a real leak"
SETS = {'six inputs (ours)': SIX, 'six + B4 (one label band leaked)': SIX + ['B4'],
        'six + B5 (one label band leaked)': SIX + ['B5'], 'B4 + B5 (the label bands)': ['B4', 'B5']}
res, boot = [], []
for lake in LAKES:
    d = px.loc[px.lake.eq(lake)]
    tr, te = d.loc[d.part.eq('train')], d.loc[d.part.eq('test')]
    ytr, yte = tr.NDCI >= 0.10, te.NDCI >= 0.10
    for name, cols in SETS.items():
        g = HistGradientBoostingRegressor(random_state=0).fit(tr[cols], tr.NDCI)
        pred = g.predict(te[cols])
        lin = LinearRegression().fit(tr[cols], tr.NDCI)
        c = HistGradientBoostingClassifier(random_state=0).fit(tr[cols], ytr)
        res.append(dict(lake=lake, inputs=name, gbm_test_r2=r2_score(te.NDCI, pred),
                        linear_test_r2=r2_score(te.NDCI, lin.predict(te[cols])),
                        pixel_macro_f1=f1_score(yte, c.predict(te[cols]), average='macro')))
        if name == 'six inputs (ours)':  # scene-cluster bootstrap of the test R2 (model fixed)
            scenes = te.filename.unique()
            by = {s: np.flatnonzero(te.filename.values == s) for s in scenes}
            rb = np.random.default_rng(0)
            vals = []
            for _ in range(1000):
                idx = np.concatenate([by[s] for s in rb.choice(scenes, scenes.size)])
                vals.append(r2_score(te.NDCI.values[idx], pred[idx]))
            boot.append(dict(lake=lake, r2_lo=np.percentile(vals, 2.5), r2_hi=np.percentile(vals, 97.5),
                             test_scenes=scenes.size))
res, boot = pd.DataFrame(res), pd.DataFrame(boot)
res.to_csv(out / 'leak_reference.csv', index=False)
boot.to_csv(out / 'six_band_r2_bootstrap.csv', index=False)
pd.set_option('display.width', 200)
print(res.pivot(index='lake', columns='inputs', values='gbm_test_r2').round(3))
print(res.pivot(index='lake', columns='inputs', values='pixel_macro_f1').round(3))
print(boot.round(3))
