#!/usr/bin/env python3
"""Experiment 10 — Is monthly climate recoverable from images across unseen lakes?

Run (from D:\\Algal Bloom):
  python .\\d3motr1x\\scripts\\10_cross_lake_recoverability.py --encoder rgb-stats

Requires Scripts 01, 02, 05; consumes their CSV/NPZ outputs.
Evaluates ONLY training-split lakes through leave-one-lake-out cross-validation.
The separate validation and locked test lakes are never used to fit, select,
or score a model in this script.

A shuffle control destroys X↔Y correspondence *among training lake-months only*;
held-out lake targets remain unchanged. This is a diagnostic control rather than
an exact conditional permutation test. Small effective N = 71 lake-months.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PALETTE = {'blue': '#4C72B0', 'orange': '#DD8452', 'green': '#55A868',
           'red': '#C44E52', 'purple': '#8172B2', 'gray': '#8C8C8C'}


def load_groups(repo: Path, encoder: str):
    res = repo / 'd3motr1x' / 'results'
    master = pd.read_csv(res / '01_multimodal_manifest.csv', low_memory=False)
    split = pd.read_csv(res / '02_lake_split_manifest.csv', low_memory=False)
    tag = encoder.replace('-', '_')
    z = np.load(res / f'05_image_embeddings_{tag}.npz', allow_pickle=False)
    ids = z['sample_id'].astype(str)
    feats = z['features'].astype(float)
    if len(set(ids)) != len(ids) or not np.isfinite(feats).all():
        raise ValueError('Invalid image embedding cache')
    endings = ('_mean', '_std_dev', '_median', '_sextile_1', '_sextile_2', '_sextile_4', '_sextile_5')
    climate_cols = [c for c in master if c.startswith('climate_') and c.endswith(endings)]
    if len(climate_cols) != 28:
        raise ValueError(f'Expected 28 climate descriptors; found {len(climate_cols)}')
    for name, frame in [('manifest', master), ('split', split)]:
        if frame.sample_id.duplicated().any():
            raise ValueError(f'Duplicate sample IDs in {name}')
    join = split[['sample_id', 'group_id', 'site', 'split']].merge(
        master[['sample_id', 'climate_join_status'] + climate_cols],
        on='sample_id', how='left', validate='one_to_one')
    emb_ix = pd.DataFrame({'sample_id': ids, '_xrow': np.arange(len(ids))})
    join = join.merge(emb_ix, on='sample_id', how='left', validate='one_to_one')
    if join._xrow.isna().any() or len(join) != len(emb_ix):
        raise ValueError('Split, climate manifest, and image embeddings do not match')
    if not join.climate_join_status.eq('complete_28').all():
        raise ValueError('Incomplete climate rows in aligned data')
    if (join.groupby('site').split.nunique() > 1).any():
        raise ValueError('Lake occurs in multiple official splits')
    if (join.groupby('group_id').split.nunique() > 1).any():
        raise ValueError('Lake-month occurs in multiple official splits')
    if join[climate_cols].isna().any().any():
        raise ValueError('Missing climate descriptors')
    if set(join['split'].unique()) != {'train', 'validation', 'test'}:
        raise ValueError('Expect train/validation/test groups')
    # Strict isolation: discard validation/test rows BEFORE constructing CV data.
    join = join[join['split'] == 'train'].copy()
    if join.empty: raise ValueError('No training rows')
    if any((join.groupby('group_id')[c].nunique() > 1).any() for c in climate_cols):
        raise ValueError('Climate varies inside a repeated lake-month')
    groups, xm, ym = [], [], []
    for gid, g in join.groupby('group_id', sort=True):
        row = g.iloc[0]
        # Group-average image features; one contribution per independent climate record.
        xm.append(feats[g['_xrow'].astype(int).to_numpy()].mean(axis=0))
        ym.append(row[climate_cols].to_numpy(dtype=float))
        suffix = str(gid).rsplit('__', 1)[-1]
        try: month = int(suffix.rsplit('_', 1)[-1])
        except ValueError as e: raise ValueError(f'Cannot parse month from group_id {gid}') from e
        if not 1 <= month <= 12: raise ValueError(f'Invalid month in {gid}')
        groups.append({'group_id': gid, 'lake': str(row.site), 'month': month, 'n_images': len(g)})
    return pd.DataFrame(groups), np.asarray(xm), np.asarray(ym), climate_cols, res


def season(month):
    a = 2 * np.pi * (np.asarray(month) - 1) / 12
    return np.column_stack([np.sin(a), np.cos(a)])


def make_fold_features(Xtr, Xva, mon_tr, mon_va, n_pca):
    sx = StandardScaler().fit(Xtr)
    xa, xb = sx.transform(Xtr), sx.transform(Xva)
    dim = min(n_pca, len(Xtr)-1, Xtr.shape[1])
    pca = PCA(n_components=dim, svd_solver='full').fit(xa)
    ztr, zva = pca.transform(xa), pca.transform(xb)
    zstd = StandardScaler().fit(ztr)
    ztr, zva = zstd.transform(ztr), zstd.transform(zva)
    ttr, tva = season(mon_tr), season(mon_va)
    return {
        'image': (ztr, zva),
        'season': (ttr, tva),
        'image_plus_season': (np.column_stack([ztr, ttr]), np.column_stack([zva, tva]))
    }


def fold_predictions(features, Yfit, alpha):
    sy = StandardScaler().fit(Yfit)
    ya = sy.transform(Yfit)
    predictions = {'mean': np.repeat(np.mean(Yfit, axis=0)[None, :],
                                     len(next(iter(features.values()))[1]), axis=0)}
    for label, (a, b) in features.items():
        predictions[label] = sy.inverse_transform(Ridge(alpha=alpha).fit(a, ya).predict(b))
    return predictions


def squared_error(y, p):
    return np.mean((y-p)**2, axis=1)


def draw_figures(rows, nulls, res, tag):
    plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 11, 'axes.titlesize': 14,
                         'axes.titleweight': 'bold', 'savefig.dpi': 200})
    plots = res; plots.mkdir(exist_ok=True, parents=True)
    methods = ['mean', 'season', 'image', 'image_plus_season']
    labels = ['Climate mean', 'Season only', 'Image only', 'Image + season']
    colors = [PALETTE['gray'], PALETTE['orange'], PALETTE['blue'], PALETTE['purple']]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    values = [rows[f'err_{m}'].mean() for m in methods]
    bars = ax.bar(labels, values, color=colors, width=.63)
    for bar, v in zip(bars, values):
        ax.annotate(f'{v:.2f}', (bar.get_x()+bar.get_width()/2, v),
                    ha='center', va='bottom', xytext=(0,4), textcoords='offset points', fontsize=11)
    ax.set(ylabel='LOLO MSE (fold-training-standardized climate units)',
           title='Recoverability across unseen training lakes')
    ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(plots / f'10_01_model_comparison_{tag}.png'); plt.close(fig)

    lakes = sorted(rows.lake.unique())
    matrix = np.array([[rows.loc[rows.lake == lake, f'err_{m}'].mean()
                        for m in methods] for lake in lakes])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    im = ax.imshow(matrix, aspect='auto', cmap='YlGnBu')
    ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha='right')
    ax.set_yticks(np.arange(len(lakes)), [x.replace('_',' ').title() for x in lakes])
    for i in range(len(lakes)):
        for j in range(len(labels)):
            v = matrix[i,j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=9,
                    color='white' if v > .6 * matrix.max() else '#17232F')
    fig.colorbar(im, ax=ax, label='MSE (standardized units)')
    ax.set_title('Cross-lake performance varies by site')
    fig.tight_layout(); fig.savefig(plots / f'10_02_lake_heatmap_{tag}.png'); plt.close(fig)

    obs = rows['err_image_plus_season'].mean()
    shuffled = nulls.groupby('permutation')['mse_image_plus_season'].mean().to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.hist(shuffled, bins=min(24, max(5, int(np.sqrt(len(shuffled))))), color=PALETTE['purple'],
            edgecolor='white', alpha=.85)
    ax.axvline(obs, color=PALETTE['blue'], lw=2.4, label=f'Actual image + season: {obs:.2f}')
    ax.axvline(rows['err_season'].mean(), color=PALETTE['orange'], lw=2, ls='--',
               label='Season-only baseline')
    ax.set(xlabel='Cross-validated MSE', ylabel='Shuffled-label control runs',
           title='Negative control: shuffled monthly climate targets')
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(plots / f'10_03_shuffle_control_{tag}.png'); plt.close(fig)
    return plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', choices=['rgb-stats', 'resnet18'], default='rgb-stats')
    parser.add_argument('--pca-dim', type=int, default=8)
    parser.add_argument('--ridge-alpha', type=float, default=100.)
    parser.add_argument('--permutations', type=int, default=100)
    parser.add_argument('--seed', type=int, default=26010)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if args.pca_dim < 1 or args.ridge_alpha <= 0 or args.permutations < 5:
        parser.error('Require --pca-dim >= 1, --ridge-alpha > 0, --permutations >= 5')
    tag = args.encoder.replace('-', '_')
    groups, X, Y, columns, res = load_groups(args.repo, args.encoder)
    lakes = sorted(groups.lake.unique())
    if len(lakes) < 3: raise ValueError('Need at least three training lakes')
    print(f'LOLO: {len(lakes)} training lakes; {len(groups)} unique lake-month groups; {len(columns)} climate descriptors')
    records, permutations = [], []
    for lake in lakes:
        tr = (groups.lake.to_numpy() != lake)
        va = ~tr
        Xtr, Xva = X[tr], X[va]
        Ytr, Yva = Y[tr], Y[va]
        mtr, mva = groups.month.to_numpy()[tr], groups.month.to_numpy()[va]
        rng = np.random.default_rng(args.seed)
        fold_features = make_fold_features(Xtr, Xva, mtr, mva, args.pca_dim)
        preds = fold_predictions(fold_features, Ytr, args.ridge_alpha)
        score_scale = StandardScaler().fit(Ytr)
        Yva_z = score_scale.transform(Yva)
        preds_z = {name: score_scale.transform(value) for name, value in preds.items()}
        for k, row in enumerate(groups[va].itertuples(index=False)):
            out = {'group_id': row.group_id, 'lake': row.lake, 'month': row.month, 'n_images': row.n_images}
            for method, p in preds.items(): out[f'err_{method}'] = float(np.mean((Yva_z[k] - preds_z[method][k])**2))
            records.append(out)
        for i in range(args.permutations):
            # No labels from the held-out lake enter any fitting operation.
            perm_preds = fold_predictions(fold_features, Ytr[rng.permutation(len(Ytr))],
                                          args.ridge_alpha)
            permutations.append({'lake': lake, 'permutation': i,
                                 'mse_image_plus_season': float(squared_error(Yva_z, score_scale.transform(perm_preds['image_plus_season'])).mean()),
                                 'mse_image': float(squared_error(Yva_z, score_scale.transform(perm_preds['image'])).mean())})
        print(f'  {lake:<18} groups={int(va.sum()):2d}  mean={np.mean(squared_error(Yva_z,preds_z["mean"])):.2f}  '
              f'season={np.mean(squared_error(Yva_z,preds_z["season"])):.2f}  '
              f'image={np.mean(squared_error(Yva_z,preds_z["image"])):.2f}')
    rows = pd.DataFrame(records)
    nulls = pd.DataFrame(permutations)
    # Null summary: each null replicate includes all held-out lakes, never repeats same lake-month in that replicate.
    counts = rows.groupby('lake').size()
    nulls['heldout_groups'] = nulls['lake'].map(counts)
    null_pooled = nulls.groupby('permutation').apply(
        lambda d: pd.Series({m: np.average(d[m], weights=d['heldout_groups'])
                             for m in ['mse_image_plus_season','mse_image']}),
        include_groups=False)
    obs = rows['err_image_plus_season'].mean()
    # Descriptive one-sided fraction only; not a formally exchangeable p-value under lake shift.
    null_frac = (1 + int((null_pooled['mse_image_plus_season'] <= obs).sum())) / (args.permutations + 1)
    res.mkdir(exist_ok=True, parents=True)
    rows.to_csv(res / f'10_lolo_group_errors_{tag}.csv', index=False)
    nulls.to_csv(res / f'10_shuffle_controls_{tag}.csv', index=False)
    plots = draw_figures(rows, nulls, res, tag)
    lines = [f'# Experiment 10 — Cross-lake climate recoverability ({args.encoder})', '',
             f'- CV: {len(lakes)} leave-one-training-lake-out folds; {len(groups)} unique lake-months.',
             '- Official validation and test lakes were excluded completely.',
             '- Every transformation and regression refit inside each training fold.',
             '- Target: 28 weather descriptors (not bloom or toxicity labels).',
             '- MSE averages squared residuals in fold-training-standardized climate units; compare models within this setup only.',
             f'- Image PCA={args.pca_dim}; ridge alpha={args.ridge_alpha}; shuffled controls={args.permutations}.', '',
             '## Mean CV error (lower is better)', '',
             '| Baseline/model | MSE |', '|---|---:|']
    for method in ['mean','season','image','image_plus_season']:
        lines.append(f'| {method} | {rows[f"err_{method}"].mean():.5f} |')
    lines += ['', f'- Descriptive fraction of shuffled runs outperforming actual image+season: {null_frac:.3f}.',
              '- Interpret this fraction as a diagnostic only, NOT a valid cross-lake permutation p-value.',
              '- A positive result would need robust performance against both seasonal and shuffled controls across lakes.',
              '- If there is no improvement, image-to-climate recoverability is not supported under this design.',
              '- No claim about HAB labels, reliable multimodal distillation, or curriculum learning follows from this test.']
    (res / f'10_recoverability_{tag}.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Overall MSE:', {k: round(float(rows[f'err_{k}'].mean()),4) for k in ['mean','season','image','image_plus_season']})
    print('Shuffled diagnostic fraction:', f'{null_frac:.3f}')
    print('Report:', res / f'10_recoverability_{tag}.md')
    print('Plots:', plots)


if __name__ == '__main__':
    main()
