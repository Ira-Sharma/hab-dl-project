"""H1 on all five lakes at the training label (NDCI >= 0.10): for every scene, observed neighbour disagreement D
(4-neighbour pairs of usable water pixels with different labels) vs the exact expectation after randomly shuffling the
same labels over the same usable pixels: E[D] = 2k(n-k) / (n(n-1)). Streams the nested data zip; nothing extracted.
Usage: h1_five_lakes.py <outer zip> <manifest root> <out csv>"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.io import MemoryFile
from stream_unzip import stream_unzip

outer, mroot, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
split = {}
for lake_dir in (mroot / 'yearwise').iterdir():
    f = pd.read_csv(lake_dir / 'scene_split.csv')
    split.update(dict(zip(f.filename, f.split)))


def read_ndci(src):  # copy of checkin5_experiment.read_ndci
    raw = src.read()
    red, red_edge, scl = raw[2].astype(np.float32), raw[3].astype(np.float32), raw[8]
    observed = (scl != 0) & (raw != 65535).all(axis=0)
    water = observed & (scl == 6) & (red > 0) & (red_edge > 0)
    p = np.pad(water, 1, constant_values=False)
    usable = water & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    ndci = np.full(water.shape, np.nan, dtype=np.float32)
    np.divide(red_edge - red, red_edge + red, out=ndci, where=usable)
    return ndci, usable


rows = []
with zipfile.ZipFile(outer) as z, z.open('bloomwatch_full_data/images.zip') as inner:
    for name, _, body in stream_unzip(iter(lambda: inner.read(1 << 20), b'')):
        name = name.decode()
        data = b''.join(body)
        if not name.endswith('.tif'):
            continue
        lake, fn = name.split('/')[-2], name.split('/')[-1]
        with MemoryFile(io.BytesIO(data)) as mf, mf.open() as src:
            ndci, usable = read_ndci(src)
        lab = ndci >= 0.10
        pairs = diff = 0
        for a, b, ua, ub in ((lab[:, :-1], lab[:, 1:], usable[:, :-1], usable[:, 1:]),
                             (lab[:-1, :], lab[1:, :], usable[:-1, :], usable[1:, :])):
            both = ua & ub
            pairs += int(both.sum()); diff += int((both & (a != b)).sum())
        n, k = int(usable.sum()), int((lab & usable).sum())
        sh_med = sh_min = sh_max = np.nan
        if pairs and 0 < k < n:
            idx = -np.ones(usable.shape, np.int64); idx[usable] = np.arange(n)
            ii, jj = [], []
            for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])):
                m = (a >= 0) & (b >= 0); ii.append(a[m]); jj.append(b[m])
            ii, jj = np.concatenate(ii), np.concatenate(jj)
            vals = lab[usable].copy(); rng = np.random.default_rng(len(rows)); ds = []
            for _ in range(1000):
                rng.shuffle(vals); ds.append(np.count_nonzero(vals[ii] != vals[jj]) / pairs)
            sh_med, sh_min, sh_max = float(np.median(ds)), float(np.min(ds)), float(np.max(ds))
        rows.append(dict(lake=lake, filename=fn, split=split.get(fn, ''), usable=n, bloom=k, pairs=pairs,
                         d_obs=diff / pairs if pairs else np.nan,
                         d_shuffled=2 * k * (n - k) / (n * (n - 1)) if n > 1 else np.nan,
                         sh1000_median=sh_med, sh1000_min=sh_min, sh1000_max=sh_max))
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
e = df.loc[(df.bloom > 0) & (df.bloom < df.usable) & df.pairs.gt(0)]
print(len(df), 'scenes;', len(e), 'with both classes;', int((e.d_obs < e.d_shuffled).sum()), 'have D_obs < D_shuffled;', int((e.d_obs < e.sh1000_min).sum()), 'below every one of 1,000 shuffles')
print(e.groupby('lake')[['d_obs', 'd_shuffled', 'sh1000_median']].median().round(4))
print('all', e[['d_obs', 'd_shuffled', 'sh1000_median']].median().round(4).to_dict())
