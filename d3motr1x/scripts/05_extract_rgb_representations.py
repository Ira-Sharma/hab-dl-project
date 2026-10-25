#!/usr/bin/env python3
"""d3motr1x / 05: extract image-only feature vectors from original RGB previews.

IMPORTANT: Heatmaps are NOT used: they are deterministic RGB transforms, not HAB labels.
This is feature extraction, not supervised bloom classification or end-to-end training.

Usage (from repository root, with this file in d3motr1x/scripts):
  python d3motr1x/scripts/05_extract_rgb_representations.py
  python d3motr1x/scripts/05_extract_rgb_representations.py --encoder resnet18 --batch-size 32

Default `rgb-stats` runs offline with numpy, Pillow, pandas, matplotlib.
Optional `resnet18` uses ImageNet pretrained weights (torch/torchvision, first use may download).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'd3motr1x' / 'results'


def rgb_statistics(im: Image.Image) -> tuple[np.ndarray, dict]:
    """Fixed 249-dimensional, interpretable, UNTRAINED RGB embedding."""
    im = ImageOps.exif_transpose(im).convert('RGB').resize((128, 128), Image.Resampling.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    pooled = a.reshape(8, 16, 8, 16, 3).mean(axis=(1, 3)).reshape(-1)  # 192
    hist = np.concatenate([np.histogram(a[:, :, c], bins=16, range=(0, 1))[0] / a.shape[0]**2
                           for c in range(3)]).astype(np.float32)  # 48
    moments = np.concatenate((a.mean(axis=(0, 1)), a.std(axis=(0, 1))))  # 6
    luma = (0.299*a[:, :, 0] + 0.587*a[:, :, 1] + 0.114*a[:, :, 2])
    edge = (np.abs(np.diff(luma, axis=0)).mean(), np.abs(np.diff(luma, axis=1)).mean())  # 2
    greenness = float(np.mean((2*a[:, :, 1]-a[:, :, 0]-a[:, :, 2]) /
                              (2*a[:, :, 1]+a[:, :, 0]+a[:, :, 2]+1e-6)))  # 1
    emb = np.concatenate([pooled, hist, moments, edge, [greenness]]).astype(np.float32)
    assert emb.shape == (249,)
    return emb, {'green_index': greenness, 'rgb_contrast': float(luma.std()),
                 'mean_luminance': float(luma.mean())}


def resolve_rgb(relative_or_absolute: str, root: Path) -> Path:
    p = Path(relative_or_absolute.replace('\\', '/'))
    return p if p.is_absolute() else root / p


def load_data(manifest: Path, splits: Path) -> pd.DataFrame:
    master = pd.read_csv(manifest, low_memory=False)
    sp = pd.read_csv(splits, low_memory=False)
    for label, frame in [('master', master), ('splits', sp)]:
        if frame.sample_id.duplicated().any():
            raise ValueError(f'Duplicate sample_id in {label}')
    df = sp[['sample_id', 'site', 'group_id', 'split']].merge(
        master[['sample_id', 'rgb_path', 'climate_join_status']], on='sample_id',
        how='left', validate='one_to_one')
    if df[['rgb_path', 'climate_join_status']].isna().any().any():
        raise ValueError('Split row missing from full aligned manifest')
    if not df.climate_join_status.eq('complete_28').all():
        raise ValueError('Split contains non-complete climate rows')
    if (df.groupby('site').split.nunique() > 1).any():
        raise ValueError('A lake crosses splits: aborting')
    if set(df.split) != {'train', 'validation', 'test'}:
        raise ValueError('Expected train/validation/test geographic split')
    return df.sort_values('sample_id', kind='stable').reset_index(drop=True)


def get_resnet(device: str):
    try:
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        from torchvision import transforms
    except Exception as ex:
        raise RuntimeError('ResNet18 requires working torch + torchvision; '
                           'use --encoder rgb-stats for offline baseline.') from ex
    try:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    except Exception as ex:
        raise RuntimeError('Could not load pretrained ResNet18 weights. First use may '
                           'need internet; rerun later or use --encoder rgb-stats.') from ex
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    pre = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, .456, .406], std=[.229, .224, .225])])
    return model, pre, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, default=RES/'01_multimodal_manifest.csv')
    p.add_argument('--splits', type=Path, default=RES/'02_lake_split_manifest.csv')
    p.add_argument('--output', type=Path, default=RES)
    p.add_argument('--image-root', type=Path, default=ROOT,
                   help='Directory containing the "Algae bloom dataset" folder')
    p.add_argument('--encoder', choices=['rgb-stats', 'resnet18'], default='rgb-stats')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('--batch-size must be positive')
    a.output.mkdir(parents=True, exist_ok=True)
    plots = a.output/'plots'; plots.mkdir(exist_ok=True)
    df = load_data(a.manifest, a.splits)
    paths = [resolve_rgb(x, a.image_root) for x in df.rgb_path]
    missing = [str(q) for q in paths if not q.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing RGB files. First examples:\n' +
                                '\n'.join(missing[:5]) +
                                '\nRun from the repository containing "Algae bloom dataset", '
                                'or set --image-root to its parent directory.')

    features, qcs = [], []
    if a.encoder == 'rgb-stats':
        for i, path in enumerate(paths, 1):
            with Image.open(path) as im:
                vec, qc = rgb_statistics(im)
            features.append(vec); qcs.append(qc)
            if i % 200 == 0 or i == len(paths): print(f'Extracted {i}/{len(paths)} RGB vectors')
    else:
        import torch
        dev = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
        if dev == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA explicitly selected, but it is unavailable')
        net, tfm, torch = get_resnet(dev)
        for start in range(0, len(paths), a.batch_size):
            batch_paths = paths[start:start+a.batch_size]
            image_tensors = []
            for path in batch_paths:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    image_tensors.append(tfm(im))
                    _, qc = rgb_statistics(im)
                    qcs.append(qc)
            with torch.inference_mode():
                vec = net(torch.stack(image_tensors).to(dev)).detach().cpu().numpy()
            features.extend(vec.astype(np.float32))
            print(f'Encoded {min(start+a.batch_size,len(paths))}/{len(paths)} RGB images', end='\r')
        print()
    features = np.asarray(features, dtype=np.float32)
    if not np.isfinite(features).all(): raise ValueError('Nonfinite embedding found')
    if np.max(features.std(axis=0)) <= 0: raise ValueError('All image embeddings constant')
    file = a.output/f'05_image_embeddings_{a.encoder.replace("-", "_")}.npz'
    np.savez_compressed(file,
                        sample_id=df.sample_id.to_numpy(dtype=str),
                        features=features, encoder=np.array(a.encoder))
    quality = df[['sample_id', 'site', 'group_id', 'split']].copy()
    for name in ['green_index', 'rgb_contrast', 'mean_luminance']:
        quality[name] = [q[name] for q in qcs]
    quality.to_csv(a.output/f'05_rgb_quality_{a.encoder.replace("-", "_")}.csv', index=False)
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    train = df.split.eq('train').to_numpy()
    sc = StandardScaler().fit(features[train])
    ft = sc.transform(features)
    ft = np.clip(ft, -20, 20)  # for illustrative PCA only, NOT saved embeddings
    pca = PCA(n_components=2, svd_solver='randomized', random_state=42).fit(ft[train])
    z = pca.transform(ft)
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    for split in ['train', 'validation', 'test']:
        mask = df.split.eq(split).to_numpy()
        ax.scatter(z[mask, 0], z[mask, 1], s=9, alpha=.48, label=f'{split} ({int(mask.sum())})')
    ax.set(xlabel='Image feature PC1', ylabel='Image feature PC2',
           title=f'Image-only features: {a.encoder} (PCA fitted on train lakes)')
    ax.legend(); fig.tight_layout()
    fig.savefig(plots/f'05_rgb_embedding_pca_{a.encoder.replace("-", "_")}.png', dpi=160)
    plt.close(fig)
    md = [f'# 05 — Image-only feature extraction ({a.encoder})', '',
          f'- RGB images: **{len(df):,}** (train {int(train.sum()):,}, validation {int((df.split=="validation").sum()):,}, test {int((df.split=="test").sum()):,}).',
          f'- Embedding shape: **{features.shape[0]} × {features.shape[1]}**.',
          '- Source: original RGB previews. Generated heatmaps / HAEDAT pseudo-labels are never inputs.',
          '- `rgb-stats` is handcrafted and untrained; `resnet18` is an ImageNet-pretrained frozen encoder.',
          '- Plot is exploratory: PCA is fitted on training images only and is not evidence of HAB separability.',
          '- File contains per-image features, with sample_id for exact joining to splits and weather.',
          '- NEXT: run Script 06 to measure image→climate bridging and shared/private decomposition.',
          '- No model of bloom severity or toxicity was fitted', '']
    (a.output/f'05_image_features_{a.encoder.replace("-", "_")}.md').write_text('\n'.join(md), encoding='utf-8')
    print(f'Saved {file} | features {features.shape}; encoder={a.encoder}')

if __name__ == '__main__': main()
