"""Reference eligibility and fixed training-label conditions."""
import hashlib
import numpy as np
import rasterio
from .settings import SIM_SEED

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
    return (ndci, usable, raw)

def scene_rng(name, salt):
    return np.random.default_rng([SIM_SEED, salt, int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')])

def sparse_labels(usable, filename, fraction):
    u = scene_rng(filename, 2).random(usable.shape, dtype=np.float32)
    u[~usable] = 2.0
    labelled = u < fraction
    labelled.flat[np.argmin(u)] = True
    return labelled

def noisy_image(image, filename, level):
    z = scene_rng(filename, 1).standard_normal(image.shape, dtype=np.float32)
    out = np.clip(np.rint(image + np.float32(level * 10000) * z), 0, 65534).astype(np.uint16)
    out[image == 65535] = 65535
    return out

def block_majority(ref, usable, k):
    h, w = ref.shape
    H, W = (-(-h // k) * k, -(-w // k) * k)
    pos, cnt = (np.zeros((H, W), np.int32), np.zeros((H, W), np.int32))
    pos[:h, :w], cnt[:h, :w] = (ref & usable, usable)
    p = pos.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    c = cnt.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    block = (2 * p >= c) & (c > 0)
    return np.repeat(np.repeat(block, k, axis=0), k, axis=1)[:h, :w] & usable

def few_subset(frame, fraction, key):
    n = len(frame)
    k = min(n, max(4, int(round(fraction * n))))
    return frame.iloc[np.sort(scene_rng(key, 3).choice(n, k, replace=False))].reset_index(drop=True)
