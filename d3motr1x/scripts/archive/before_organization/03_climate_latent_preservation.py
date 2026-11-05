#!/usr/bin/env python3
"""Experiment 03: group-aware linear representation preservation for climate descriptors.

Source: 01_multimodal_manifest.csv. Read-only. Does NOT fit or evaluate a HAB predictor.
Each lake/year/month contributes once so repeated scene-level weather is not overweighted.
PCA/scaler are refit within each leave-one-lake-out fold; plots go to results/plots.
No automatic manual research logs.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / 'd3motr1x' / 'results' / '01_multimodal_manifest.csv'
OUT = ROOT / 'd3motr1x' / 'results'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--output', type=Path, default=OUT)
    args = p.parse_args()
    out = args.output; plots = out / 'plots'; plots.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    cols = [c for c in df if c.startswith('climate_') and c not in
            {'climate_lat','climate_lon','climate_join_status','climate_features_present','climate_grain'}
            and not c.endswith('_n_obs')]
    if len(cols) != 28:
        raise ValueError(f'Expected 28 climate descriptors excluding n_obs, found {len(cols)}: {cols}')
    scene = df.loc[df.climate_join_status.eq('complete_28')].copy()
    groups = scene[['site','year','month',*cols]].copy()
    # Detect inconsistent weather vectors before deduplicating same-site/month observations.
    diffs = groups.groupby(['site','year','month'], dropna=False)[cols].nunique(dropna=False).max(axis=1)
    if (diffs > 1).any():
        raise ValueError('Inconsistent climate vectors for one or more lake-month groups')
    groups = groups.drop_duplicates(['site','year','month']).sort_values(['site','year','month'])
    groups[cols] = groups[cols].apply(pd.to_numeric, errors='coerce')
    if groups[cols].isna().any().any():
        raise ValueError('Missing/non-numeric climate descriptors in aligned groups')
    sites = sorted(groups.site.unique())
    if len(sites) < 3: raise ValueError('Need at least 3 different sites')
    components = [0,1,2,3,4,6,8,12,16,20,24,28]
    folds = []
    for holdout in sites:
        train = groups[groups.site.ne(holdout)]
        test = groups[groups.site.eq(holdout)]
        scaler = StandardScaler().fit(train[cols].to_numpy(dtype=float))
        a = scaler.transform(train[cols].to_numpy(dtype=float))
        b = scaler.transform(test[cols].to_numpy(dtype=float))
        pca = PCA(svd_solver='full').fit(a)
        mu = pca.mean_
        for k in components:
            if k > pca.components_.shape[0]: continue
            if k == 0:
                rec_train = np.broadcast_to(mu, a.shape)
                rec_test = np.broadcast_to(mu, b.shape)
            else:
                rec_train = (a-mu) @ pca.components_[:k].T @ pca.components_[:k] + mu
                rec_test = (b-mu) @ pca.components_[:k].T @ pca.components_[:k] + mu
            folds.append({'held_out_lake': holdout, 'components': k,
                          'train_groups':len(train),'test_groups':len(test),
                          'train_standardized_mse':float(np.mean((a-rec_train)**2)),
                          'test_standardized_mse':float(np.mean((b-rec_test)**2))})
    metrics = pd.DataFrame(folds)
    metrics.to_csv(out/'03_climate_pca_lolo.csv',index=False)
    # All-group PCA is DESCRIPTIVE ONLY, not a supervised feature transformation.
    z = StandardScaler().fit_transform(groups[cols])
    desc_pca = PCA(svd_solver='full').fit(z)
    fractions = np.cumsum(desc_pca.explained_variance_ratio_)
    curve = pd.DataFrame({'components':np.arange(1,29),
                          'cumulative_training_variance':fractions})
    curve.to_csv(out/'03_pca_variance_curve.csv',index=False)
    rank = {cut: int(np.searchsorted(fractions,cut)+1) for cut in [0.90,0.95,0.99]}

    plt.figure(figsize=(7.2,4.5))
    plt.plot(curve.components,curve.cumulative_training_variance,marker='o',markersize=3)
    for cut in [.9,.95,.99]: plt.axhline(cut, linestyle='--',linewidth=.8,alpha=.6)
    plt.xlabel('Number of PCA components')
    plt.ylabel('Cumulative variance explained (group-level)')
    plt.title('Climate feature redundancy — descriptive PCA')
    plt.xticks([1,4,8,12,16,20,24,28]);plt.ylim(0,1.02);plt.grid(alpha=.2);plt.tight_layout()
    plt.savefig(plots/'03_pca_variance.png',dpi=175);plt.close()

    # Pooled mean is equal-weighted across lake-month groups, not across lakes.
    pooled = pd.DataFrame([
        {'components': int(k),
         'train_mse': np.average(d.train_standardized_mse, weights=d.train_groups),
         'heldout_mse': np.average(d.test_standardized_mse, weights=d.test_groups)}
        for k, d in metrics.groupby('components')
    ])
    pooled.to_csv(out/'03_pca_reconstruction_summary.csv',index=False)
    plt.figure(figsize=(7.2,4.5))
    plt.plot(pooled.components,pooled.train_mse,marker='o',label='Training lakes')
    plt.plot(pooled.components,pooled.heldout_mse,marker='s',label='Held-out lake')
    plt.xlabel('PCA components fitted on training lakes only')
    plt.ylabel('MSE in training-scaled feature units')
    plt.title('Climate reconstruction: leave-one-lake-out')
    plt.legend();plt.grid(alpha=.2);plt.tight_layout()
    plt.savefig(plots/'03_pca_lolo_reconstruction.png',dpi=175);plt.close()

    counts = scene.site.value_counts().sort_index()
    gp = groups.site.value_counts().reindex(counts.index)
    fig,ax=plt.subplots(figsize=(8.5,4.7))
    x=np.arange(len(counts));width=.4
    ax.bar(x-width/2,counts.values,width,label='Satellite image rows')
    ax.bar(x+width/2,gp.values,width,label='Independent lake-month vectors')
    ax.set_xticks(x,counts.index,rotation=35,ha='right')
    ax.set_ylabel('Count');ax.set_title('Repeated monthly climate vectors across scenes')
    ax.legend();fig.tight_layout();fig.savefig(plots/'03_monthly_repetition.png',dpi=175);plt.close(fig)

    with (out/'03_climate_preservation.md').open('w',encoding='utf-8') as f:
        f.write('# d3motr1x / 03 — Climate latent preservation (PCA)\n\n')
        f.write(f'- Aligned image rows: **{len(scene):,}**\n')
        f.write(f'- Unique lake-month groups: **{len(groups):,}** across **{len(sites)}** lakes\n')
        f.write('- Inputs: 28 monthly climate descriptors (4 variables × 7 statistics); excludes `n_obs`.\n')
        f.write('- Procedure: unique lake-month groups; scaler and PCA trained on seven lakes, evaluated on the eighth; repeated over eight held-out lakes.\n')
        f.write('- **Important:** This measures linear descriptor reconstruction, not preserved ecological information or improved HAB prediction.\n\n')
        f.write('## Descriptive PCA on all groups (not test performance)\n')
        for cut,n in rank.items(): f.write(f'- {int(cut*100)}% training variance: **{n}** components\n')
        f.write('\n## Leave-one-lake-out pooled reconstruction MSE (standardized units)\n\n')
        f.write('| Components | Train MSE | Unseen lake MSE |\n|---:|---:|---:|\n')
        for _,r in pooled.iterrows(): f.write(f'| {int(r.components)} | {r.train_mse:.4f} | {r.heldout_mse:.4f} |\n')
        f.write('\n## Limitations and next step\n')
        f.write('- Weather is monthly, replicated over scenes; independent units are lake-months.\n')
        f.write('- Cumulative training variance is not a measure of biological signal preservation.\n')
        f.write('- No downstream task labels are validated. Cross-modal/image distillation remains a hypothesis.\n')
        f.write('- Use these statistics to choose a climate latent dimension, then compare against original 28 descriptors on an independently validated task.\n')
    print(f'Groups: {len(groups)}; lakes: {len(sites)}; 95%-variance PCA dimension: {rank[.95]}')
    print('Results:',out/'03_climate_preservation.md')
    print('Plots:',plots/'03_pca_variance.png',plots/'03_pca_lolo_reconstruction.png',plots/'03_monthly_repetition.png',sep='\n  ')
    print('No research logs written.')

if __name__=='__main__': main()
