"""09 — Shared/private/discordant latent geometry from Experiment 06.

Visualizes ONLY train + validation lake-month groups. No refitting of CCA,
no test split access, no HAB-label assertions, no daily research logs.

Run from repository root:
    python d3motr1x/scripts/09_representation_geometry.py --encoder rgb-stats
    python d3motr1x/scripts/09_representation_geometry.py --encoder resnet18

Inputs (existing results):
    d3motr1x/results/06_shared_private_codes_<encoder_tag>.npz
    d3motr1x/results/01_multimodal_manifest.csv
Outputs (generated automatically in results):
    plots/09_01_latent_atlas_<tag>.png + .pdf
    plots/09_02_shift_fingerprint_<tag>.png + .pdf
    plots/09_03_climate_fingerprint_<tag>.png + .pdf
    09_representation_geometry_<tag>.csv
    09_geometry_readout_<tag>.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# Classic Seaborn deep, with restrained journal typography.
BLUE = '#4C72B0'
ORANGE = '#DD8452'
GREEN = '#55A868'
RED = '#C44E52'
PURPLE = '#8172B2'
BROWN = '#937860'
CYAN = '#64B5CD'
INK = '#243144'
MUTED = '#647286'
PALE = '#F4F6F9'
GRID = '#DEE4EC'
WHITE = '#FFFFFF'
COLORS = [BLUE, GREEN, PURPLE, CYAN, ORANGE, BROWN]
WEATHER = [
    ('Air temp', 'climate_air_temp_mean'),
    ('Wind', 'climate_wind_speed_mean'),
    ('Pressure', 'climate_sea_level_pressure_mean'),
    ('Cloudiness', 'climate_total_cloudiness_mean'),
]


def setup():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'axes.labelcolor': INK,
        'text.color': INK,
        'axes.edgecolor': GRID,
        'axes.facecolor': WHITE,
        'figure.facecolor': WHITE,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'savefig.facecolor': WHITE,
    })


def headline(fig, top, sub):
    fig.text(.048, .956, top, fontsize=18, weight='bold', color=INK, va='top')
    fig.text(.048, .907, sub, fontsize=10.2, color=MUTED, va='top')


def axes_style(ax, mode='both'):
    ax.set_axisbelow(True)
    ax.grid(axis=mode, color=GRID, linewidth=.8, alpha=.55)
    ax.tick_params(length=0, pad=6)


def panel(ax, letter, title):
    ax.set_title(f'{letter}  {title}', loc='left', pad=13, fontweight='bold')


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf']:
        kwargs = {'dpi': 230} if ext == 'png' else {}
        fig.savefig(path.with_suffix('.' + ext), bbox_inches='tight', **kwargs)
    plt.close(fig)
    print('  ' + str(path.with_suffix('.png')))


def load_data(results: Path, encoder: str):
    tag = encoder.replace('-', '_')
    path = results / f'06_shared_private_codes_{tag}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; run Experiment 06 for {encoder} first.')
    z = np.load(path, allow_pickle=False)
    required = {'group_id', 'split', 'image_pca', 'private', 'shared'}
    if not required.issubset(set(z.files)):
        raise ValueError('NPZ lacks required arrays: ' + str(required - set(z.files)))
    n = len(z['group_id'])
    if not all(len(z[k]) == n for k in required):
        raise ValueError('NPZ arrays disagree on group counts')
    if z['shared'].shape[1] < 2 or z['private'].shape[1] < 2 or z['image_pca'].shape[1] < 2:
        raise ValueError('Need at least two latent coordinates per representation')

    # Explicitly filter locked test BEFORE constructing any plotted statistics.
    mask = np.isin(z['split'].astype(str), ['train', 'validation'])
    df = pd.DataFrame({
        'group_id': z['group_id'][mask].astype(str),
        'split': z['split'][mask].astype(str),
        'site': [s.split('__')[0] for s in z['group_id'][mask].astype(str)],
    })
    arrays = {}
    for name, key in [('raw', 'image_pca'), ('private', 'private'), ('shared', 'shared')]:
        x = np.asarray(z[key][mask], dtype=np.float64)
        arrays[name] = x
        for k in range(x.shape[1]):
            df[f'{name}_{k+1}'] = x[:, k]

    manifest_file = results / '01_multimodal_manifest.csv'
    if not manifest_file.is_file():
        raise FileNotFoundError('Missing ' + str(manifest_file))
    use_cols = ['site', 'year', 'month'] + [c for _, c in WEATHER]
    m = pd.read_csv(manifest_file, usecols=use_cols)
    m = m.dropna(subset=[c for _, c in WEATHER]).copy()
    m['group_id'] = m.apply(lambda r: f"{r['site']}__{int(r['year'])}_{int(r['month']):02d}", axis=1)
    m = m.groupby('group_id', as_index=False)[[c for _, c in WEATHER]].first()
    if m.group_id.duplicated().any():
        raise ValueError('Duplicate climate join groups')
    df = df.merge(m, on='group_id', how='left', validate='one_to_one')
    missing = df[[c for _, c in WEATHER]].isna().any(axis=1)
    if missing.any():
        raise ValueError('Climate join missing groups: ' + str(df.loc[missing, 'group_id'].tolist()[:5]))
    return df, arrays, tag


def ellipse(ax, xyz, color=MUTED, n_std=1.5):
    if len(xyz) < 3:
        return
    cov = np.cov(xyz.T)
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1]
    vals, vecs = vals[idx], vecs[:, idx]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    shape = 2 * n_std * np.sqrt(np.maximum(vals, 0))
    p = Ellipse(xyz.mean(axis=0), width=shape[0], height=shape[1], angle=angle,
                fill=False, linestyle=(0, (4, 3)), linewidth=1.5, edgecolor=color,
                alpha=.75, zorder=2)
    ax.add_patch(p)


def fig_atlas(df, arrays, results, tag):
    sites = sorted(df.loc[df.split == 'train', 'site'].unique())
    cmap = {site: COLORS[i % len(COLORS)] for i, site in enumerate(sites)}
    fig, axx = plt.subplots(1, 3, figsize=(16.2, 6.4))
    fig.subplots_adjust(left=.049, right=.98, top=.75, bottom=.235, wspace=.28)
    headline(fig, '09 / A     LATENT GEOMETRY',
             f'Image features → shared/private decomposition  ·  {tag}  ·  train groups n={sum(df.split=="train")}  ·  unseen validation n={sum(df.split=="validation")}')
    names = [('raw', 'Image representation', 'Image PC 1', 'Image PC 2'),
             ('private', 'Private residual', 'Image PC 1 residual', 'Image PC 2 residual'),
             ('shared', 'Shared CCA code', 'Shared CCA 1', 'Shared CCA 2')]
    # Only raw and private live in a common basis; their axis limits MUST match.
    pair = np.concatenate([arrays['raw'][:, :2], arrays['private'][:, :2]])
    limits = []
    for j in (0, 1):
        lo, hi = pair[:, j].min(), pair[:, j].max()
        pad = .12 * max(hi-lo, 0.1)
        limits.append((lo-pad, hi+pad))
    for idx, (kind, name, xl, yl) in enumerate(names):
        ax = axx[idx]
        panel(ax, 'ABC'[idx], name)
        xname, yname = f'{kind}_1', f'{kind}_2'
        for site in sites:
            v = df[(df.site == site) & (df.split == 'train')]
            ax.scatter(v[xname], v[yname], s=40, color=cmap[site], alpha=.85,
                       edgecolors=WHITE, linewidths=.5, zorder=3)
        val = df[df.split == 'validation']
        ax.scatter(val[xname], val[yname], s=95, marker='D', color=RED,
                   edgecolors=WHITE, linewidths=.8, zorder=4)
        train_xy = df.loc[df.split == 'train', [xname, yname]].to_numpy()
        ellipse(ax, train_xy)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if idx < 2:
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
        axes_style(ax)
    legend = [Line2D([0], [0], marker='o', color='none', markerfacecolor=cmap[s],
                     markeredgecolor=WHITE, markersize=9, label=s.title()) for s in sites]
    legend += [Line2D([0], [0], marker='D', color='none', markerfacecolor=RED,
                      markeredgecolor=WHITE, markersize=9, label='Okeechobee · unseen')]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .105),
               ncol=7, frameon=False, fontsize=9.1, handletextpad=.25, columnspacing=1.3)
    fig.text(.049, .043,
             'Reading: raw and private axes share a coordinate system; shared CCA coordinates do not. '
             'Dashed ellipses show 1.5-SD train covariance, not decision boundaries.',
             fontsize=9.1, color=MUTED)
    save(fig, results / 'plots' / f'09_01_latent_atlas_{tag}')


def calc_distances(df, arrays):
    tr = df.split.to_numpy() == 'train'
    va = df.split.to_numpy() == 'validation'
    rows = []
    summary = []
    for space, X in arrays.items():
        train_x = X[tr]
        val_x = X[va]
        # Equalize component scales via training-only standard deviations.
        scale = np.maximum(train_x.std(axis=0), 1e-6)
        train_x = train_x / scale
        val_x = val_x / scale
        Dtr = cdist(train_x, train_x)
        np.fill_diagonal(Dtr, np.inf)
        Dva = cdist(val_x, train_x)
        k = min(5, len(train_x) - 1)
        dtr = np.sort(Dtr, axis=1)[:, :k].mean(axis=1) / np.sqrt(X.shape[1])
        dva = np.sort(Dva, axis=1)[:, :k].mean(axis=1) / np.sqrt(X.shape[1])
        anchor = np.median(dtr)
        for group_id, d in zip(df.loc[tr, 'group_id'], dtr):
            rows.append((group_id, 'train', space, float(d/anchor)))
        for group_id, d in zip(df.loc[va, 'group_id'], dva):
            rows.append((group_id, 'validation', space, float(d/anchor)))
        summary.append({'space':space, 'train_distance_median': float(np.median(dtr)),
                        'validation_distance_median': float(np.median(dva)),
                        'validation_to_train_median_ratio': float(np.median(dva) / anchor),
                        'n_train':len(dtr), 'n_validation':len(dva)})
    return pd.DataFrame(rows,columns=['group_id','split','space','normalized_knn_distance']),pd.DataFrame(summary)


def fig_shift(dist, summary, results, tag):
    fig, axes = plt.subplots(1, 3, figsize=(15.9, 6.1))
    fig.subplots_adjust(left=.055, right=.975, top=.75, bottom=.19, wspace=.3)
    headline(fig, '09 / B     CROSS-LAKE SHIFT FINGERPRINT',
             f'k=5 train-neighbor distance in each space  ·  standardized by train dimensions  ·  {tag}')
    rng = np.random.default_rng(25)
    for i, (space, display) in enumerate([('raw','Original image'),('private','Private residual'),('shared','Shared CCA')]):
        ax = axes[i]
        panel(ax,'ABC'[i],display)
        tr = dist[(dist.space==space) & (dist.split=='train')].normalized_knn_distance.to_numpy()
        va = dist[(dist.space==space) & (dist.split=='validation')].normalized_knn_distance.to_numpy()
        for ys, samples, c in [(1,tr,BLUE),(0,va,RED)]:
            yj = ys + rng.uniform(-.16, .16, len(samples))
            ax.scatter(samples, yj, s=30 if ys else 53, c=c, alpha=.65 if ys else .92,
                       edgecolors=WHITE, linewidths=.5, zorder=3)
            q25, q50, q75 = np.percentile(samples,[25,50,75])
            ax.plot([q25,q75],[ys,ys],color=INK,linewidth=5,solid_capstyle='round',zorder=4)
            ax.scatter([q50],[ys],marker='|',color=WHITE,s=160,linewidths=2.2,zorder=5)
        ax.axvline(1,color=MUTED,linestyle=(0,(3,3)),linewidth=1.2,alpha=.8)
        ax.set_yticks([0,1], ['Unseen lake','Training lakes'])
        ax.set_ylim(-.48,1.5)
        ax.set_xlabel('Nearest-train distance  /  train median')
        ax.set_xlim(left=0)
        ratio = float(summary.loc[summary.space==space,'validation_to_train_median_ratio'].iloc[0])
        ax.text(.98,.91, f'VALIDATION / TRAIN\n{ratio:.2f}×',
                transform=ax.transAxes, fontsize=10.5, color=RED, weight='bold',
                va='top', ha='right',
                bbox=dict(boxstyle='round,pad=.35',facecolor=WHITE,edgecolor='none',alpha=.94))
        axes_style(ax,'x')
    fig.text(.055, .07, 'Dots = independent lake-months; thick bars = IQR; white ticks = median. '
             'Distances are normalized within each representation, not directly comparable in original units.',
             fontsize=9.4, color=MUTED)
    save(fig, results/'plots'/f'09_02_shift_fingerprint_{tag}')


def safe_corr(a,b):
    if len(a) < 3 or np.std(a)<1e-9 or np.std(b)<1e-9:
        return np.nan
    return float(np.corrcoef(a,b)[0,1])


def fig_climate(df, results, tag):
    cmap = LinearSegmentedColormap.from_list('sns_blue_white_orange',[BLUE,'#FDFDFD',ORANGE])
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 7.0))
    fig.subplots_adjust(left=.073,right=.90,top=.73,bottom=.18,wspace=.33)
    headline(fig,'09 / C     THE CLIMATE FINGERPRINT',
             f'Image-derived shared CCA components × monthly weather descriptors  ·  {tag}')
    matrices = []
    for split in ['train','validation']:
        sub = df[df.split == split]
        corr = np.array([[safe_corr(sub[f'shared_{i}'].to_numpy(), sub[col].to_numpy())
                          for _, col in WEATHER] for i in range(1,4)])
        matrices.append(corr)
    for j,(ax, mat) in enumerate(zip(axes,matrices)):
        panel(ax,'AB'[j],f'{"Training" if j==0 else "Unseen Okeechobee"}  ·  n={sum(df.split == ("train" if j==0 else "validation"))}')
        im=ax.imshow(mat,vmin=-1,vmax=1,cmap=cmap,interpolation='nearest',aspect='auto')
        ax.set_xticks(np.arange(4),[label for label,_ in WEATHER],rotation=0)
        ax.set_yticks(np.arange(3),['Shared 1','Shared 2','Shared 3'])
        for (i,k),v in np.ndenumerate(mat):
            if np.isfinite(v):
                ax.text(k,i,f'{v:+.2f}',ha='center',va='center',fontsize=12,
                        weight='bold',color=WHITE if abs(v)>.65 else INK)
            else:
                ax.text(k,i,'n/a',ha='center',va='center',fontsize=10,color=MUTED)
        ax.set_xticks(np.arange(-.5,4,1),minor=True)
        ax.set_yticks(np.arange(-.5,3,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=3)
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    cbax=fig.add_axes([.925,.205,.018,.50])
    cb=fig.colorbar(im,cax=cbax)
    cb.set_label('Pearson correlation',color=INK)
    fig.text(.073,.065,'Correlation is descriptive, not independent information or causal signal. '
             'Unseen-lake sample is one location across 18 months; seasonality may drive associations.',
             fontsize=9.4,color=MUTED)
    save(fig,results/'plots'/f'09_03_climate_fingerprint_{tag}')
    return matrices


def make_readout(results, tag, df, summary, matrices):
    lines = [
        f'# 09 — Latent geometry and transfer diagnostics ({tag})',
        '',
        '## Scope',
        f'- {sum(df.split=="train")} training lake-months, {sum(df.split=="validation")} unseen validation lake-months.',
        '- The locked test lake is excluded from all figures and statistics.',
        '- Inputs are the frozen image-PCA, CCA-shared, and image-private residual arrays from Experiment 06.',
        '- Shared/private are operational linear scores, not proven independent generative factors.',
        '',
        '## Relative geometric shift',
        '| Space | Median unseen-lake to training-neighbor distance / training median |',
        '|---|---:|',
    ]
    for row in summary.itertuples(index=False):
        lines.append(f'| {row.space} | {row.validation_to_train_median_ratio:.3f}× |')
    lines += [
        '',
        '## Interpretation',
        '- Figure A shows raw image, private residual, and CCA-shared representations in their respective original coordinates.',
        '- Figures A raw and private share the same coordinate frame. Shared CCA does not; never interpret inter-panel point movements as literal trajectories.',
        '- Figure B compares each validation group to training neighbors while accounting for training scales and feature dimensionality.',
        '- Figure C displays correlations between shared image scores and four observed weather means on training versus held-out validation groups.',
        '- These are descriptive geometry/shift diagnostics, not a validated distillation model and not biological HAB mapping.',
        '- Do not infer better unseen-lake performance solely from latent clustering or correlation.',
        '',
        '## Output files',
        '- `plots/09_01_latent_atlas_*.png` and `.pdf`',
        '- `plots/09_02_shift_fingerprint_*.png` and `.pdf`',
        '- `plots/09_03_climate_fingerprint_*.png` and `.pdf`',
        '- `09_representation_geometry_*.csv`',
    ]
    (results / f'09_geometry_readout_{tag}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', choices=['rgb-stats','resnet18'],default='rgb-stats')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[2]
    results=repo/'d3motr1x'/'results'
    setup()
    df,arrays,tag=load_data(results,args.encoder)
    distances, summary=calc_distances(df,arrays)
    fig_atlas(df,arrays,results,tag)
    fig_shift(distances,summary,results,tag)
    matrices=fig_climate(df,results,tag)
    distances.to_csv(results/f'09_representation_geometry_{tag}.csv',index=False)
    summary.to_csv(results/f'09_geometry_shift_summary_{tag}.csv',index=False)
    make_readout(results,tag,df,summary,matrices)
    print(f'Encoder: {args.encoder} | train groups: {sum(df.split=="train")} | validation groups: {sum(df.split=="validation")}')
    print('Median unseen/training kNN distance ratios:')
    for row in summary.itertuples():
        print(f'  {row.space:8s}: {row.validation_to_train_median_ratio:.3f}x')
    print('Figures and readout saved in:',results)


if __name__=='__main__':
    main()
