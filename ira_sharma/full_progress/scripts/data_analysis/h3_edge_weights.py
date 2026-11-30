"""Does H3 actually smooth less across real bloom edges? Yearwise fold per lake, as the model sees it:
per-band z-score with the lake's 2021-23 training statistics (six input bands), sigma = median neighbour distance on
training pairs (the experiment's rule), H3 weight w = exp(-mean_b (x_i - x_j)^2 / (2 sigma^2)).
On the 2025 test scenes: mean w for neighbour pairs ACROSS a bloom edge (labels differ, NDCI >= 0.10) vs pairs
INSIDE one class. If H3 preserved edges, edge pairs would get clearly lower weights.
Two streaming passes over the nested zip; nothing extracted. Usage: h3_edge_weights.py <outer zip> <manifests> <out csv>"""
import io
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.io import MemoryFile
from stream_unzip import stream_unzip

outer, mroot, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
IN = [0, 1, 4, 5, 6, 7]  # raw band index of B2, B3, B6, B7, B8, B11 (B4=2, B5=3 build the label)
split = {}
for d in (mroot / 'yearwise').iterdir():
    f = pd.read_csv(d / 'scene_split.csv'); split.update({(d.name, k): v for k, v in zip(f.filename, f.split)})


def scenes():
    with zipfile.ZipFile(outer) as z, z.open('bloomwatch_full_data/images.zip') as inner:
        for name, _, body in stream_unzip(iter(lambda: inner.read(1 << 20), b'')):
            name = name.decode(); data = b''.join(body)
            if not name.endswith('.tif'):
                continue
            lake, fn = name.split('/')[-2], name.split('/')[-1]
            part = split.get((lake, fn))
            if part not in ('train', 'test'):
                continue
            with MemoryFile(io.BytesIO(data)) as mf, mf.open() as src:
                raw = src.read()
            red, re_, scl = raw[2].astype(np.float32), raw[3].astype(np.float32), raw[8]
            water = (scl != 0) & (raw != 65535).all(axis=0) & (scl == 6) & (red > 0) & (re_ > 0)
            p = np.pad(water, 1, constant_values=False)
            usable = water & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            lab = np.zeros_like(usable)
            np.greater_equal((re_ - red) / np.where(usable, re_ + red, 1), 0.10, out=lab, where=usable)
            yield lake, part, raw[IN].astype(np.float64) / 10_000, usable, lab & usable


PAIRS = [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]
rng = np.random.default_rng(42)
# pass 1: per-lake training mean/std (exact, usable pixels) and a sample of raw neighbour pairs for sigma
acc = defaultdict(lambda: [0, 0.0, 0.0]); sample = defaultdict(list)
for lake, part, x, usable, lab in scenes():
    if part != 'train':
        continue
    v = x[:, usable]; a = acc[lake]; a[0] += v.shape[1]; a[1] = a[1] + v.sum(1); a[2] = a[2] + (v ** 2).sum(1)
    for sa, sb in PAIRS:
        ok = np.flatnonzero(usable[sa] & usable[sb])
        if ok.size:
            ids = rng.choice(ok, min(128, ok.size), replace=False)
            sample[lake].append((x[(slice(None), *sa)].reshape(6, -1)[:, ids], x[(slice(None), *sb)].reshape(6, -1)[:, ids]))
stats = {}
for lake, (n, s1, s2) in acc.items():
    mean = s1 / n; std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    z = lambda a: np.clip((a - mean[:, None]) / std[:, None], -8, 8)
    d = np.concatenate([np.sqrt(np.mean((z(a) - z(b)) ** 2, axis=0)) for a, b in sample[lake]])
    stats[lake] = (mean, std, float(np.median(d[d > 0])))
    print(lake, 'sigma', round(stats[lake][2], 4), flush=True)
# pass 2: 2025 test scenes, edge vs interior weights
rows = []
for lake, part, x, usable, lab in scenes():
    if part != 'test' or lake not in stats:
        continue
    mean, std, sigma = stats[lake]
    z = np.clip((x - mean[:, None, None]) / std[:, None, None], -8, 8)
    for sa, sb in PAIRS:
        ok = usable[sa] & usable[sb]
        if not ok.any():
            continue
        dsq = np.mean((z[(slice(None), *sa)] - z[(slice(None), *sb)]) ** 2, axis=0)[ok]
        w = np.exp(-dsq / (2 * sigma ** 2))
        edge = (lab[sa] != lab[sb])[ok]
        rows.append(dict(lake=lake, edge_pairs=int(edge.sum()), inside_pairs=int((~edge).sum()),
                         w_edge_sum=float(w[edge].sum()), w_inside_sum=float(w[~edge].sum()),
                         edge_below_half=int((w[edge] < 0.5).sum()), inside_below_half=int((w[~edge] < 0.5).sum())))
df = pd.DataFrame(rows).groupby('lake').sum()
df['mean_w_edge'] = df.w_edge_sum / df.edge_pairs; df['mean_w_inside'] = df.w_inside_sum / df.inside_pairs
df['pct_edge_w_below_half'] = 100 * df.edge_below_half / df.edge_pairs
df['pct_inside_w_below_half'] = 100 * df.inside_below_half / df.inside_pairs
df['sigma'] = [stats[l][2] for l in df.index]
df.to_csv(out)
print(df[['sigma', 'mean_w_edge', 'mean_w_inside', 'pct_edge_w_below_half', 'pct_inside_w_below_half', 'edge_pairs']].round(3))
