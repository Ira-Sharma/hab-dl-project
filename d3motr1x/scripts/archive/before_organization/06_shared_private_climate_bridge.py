#!/usr/bin/env python3
"""d3motr1x / 06: CCA-guided shared/private image→climate bridge.

Scientific scope: predict 28 monthly environmental descriptors using ONLY RGB-derived
embeddings. The target is matched monthly weather, NOT bloom / toxin / severity labels.
Training uses one equal-weighted sample per lake-month, avoiding artificial precision
from many scenes sharing an identical weather vector. Test lake is SEALED by default.

Requires result of Script 05, plus 01_multimodal_manifest.csv and 02_lake_split_manifest.csv.
Run from any working directory with this file located in d3motr1x/scripts/:
  python d3motr1x/scripts/06_shared_private_climate_bridge.py
  python d3motr1x/scripts/06_shared_private_climate_bridge.py --encoder resnet18
  python d3motr1x/scripts/06_shared_private_climate_bridge.py --include-test

Outputs CSV/PNG/MD/NPZ only under results. No research logs written.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'd3motr1x' / 'results'
FEATURE_ENDINGS = ('_mean', '_std_dev', '_median', '_sextile_1', '_sextile_2', '_sextile_4', '_sextile_5')


def load_groups(master_path: Path, split_path: Path, feature_path: Path):
    master = pd.read_csv(master_path, low_memory=False)
    sp = pd.read_csv(split_path, low_memory=False)
    emb = np.load(feature_path, allow_pickle=False)
    sample_ids = emb['sample_id'].astype(str)
    x = emb['features'].astype(np.float64)
    encoder = str(emb['encoder'].item())
    if x.ndim != 2 or x.shape[0] != len(sample_ids):
        raise ValueError('Feature file shape/IDs mismatch')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite image embeddings')
    if len(set(sample_ids)) != len(sample_ids): raise ValueError('Repeated sample_id in NPZ')
    for name, d in [('master', master), ('split', sp)]:
        if d.sample_id.duplicated().any(): raise ValueError(f'Duplicate sample_id in {name}')
    climate_cols = [c for c in master if c.startswith('climate_') and c.endswith(FEATURE_ENDINGS)]
    if len(climate_cols) != 28:
        raise ValueError(f'Expected 28 monthly climate descriptors; found {len(climate_cols)}')
    keep = sp[['sample_id', 'site', 'group_id', 'split']].merge(
        master[['sample_id', 'climate_join_status'] + climate_cols],
        on='sample_id', how='left', validate='one_to_one')
    feat = pd.DataFrame({'sample_id': sample_ids, '_xrow': np.arange(len(sample_ids))})
    df = keep.merge(feat, on='sample_id', how='left', validate='one_to_one')
    if df._xrow.isna().any() or len(df) != len(feat):
        raise ValueError('Feature cache and geographic split do not match; rerun Script 05')
    if not df.climate_join_status.eq('complete_28').all():
        raise ValueError('Split contains incomplete climate rows')
    if df[climate_cols].isna().any().any(): raise ValueError('NaN climate values')
    if (df.groupby('site').split.nunique() > 1).any():
        raise ValueError('Split leakage: same lake in multiple splits')
    if (df.groupby('group_id').split.nunique() > 1).any():
        raise ValueError('Split leakage: same lake-month in multiple splits')
    if set(df.split) != {'train','validation','test'}:
        raise ValueError('Expected train/validation/test split')
    for c in climate_cols:
        if (df.groupby('group_id')[c].nunique(dropna=False) > 1).any():
            raise ValueError(f'Inconsistent within-group climate feature: {c}')
    # Every lake-month contributes one observation; pooled image feature is group mean.
    df = df.sort_values('group_id', kind='stable').reset_index(drop=True)
    xr = x[df._xrow.astype(int).to_numpy()]
    groups, matrices = [], []
    for group_id, d in df.groupby('group_id', sort=True):
        ind = d.index.to_numpy()
        row = d.iloc[0]
        groups.append({'group_id':group_id, 'site':row.site, 'split':row.split,
                       'images':len(d), **{c:float(row[c]) for c in climate_cols}})
        matrices.append(xr[ind].mean(axis=0))
    gd = pd.DataFrame(groups)
    X = np.asarray(matrices, dtype=np.float64)
    Y = gd[climate_cols].to_numpy(np.float64)
    if not np.isfinite(Y).all(): raise ValueError('Nonfinite climate values')
    return gd, X, Y, climate_cols, encoder


def fit_bridge(X: np.ndarray, Y: np.ndarray, train_mask: np.ndarray,
               pca_dim: int, shared_dim: int, alpha: float):
    xtr = X[train_mask]; ytr = Y[train_mask]
    # Train-only fits: no held-out climate used for normalization or representation.
    xs = StandardScaler().fit(xtr)
    ys = StandardScaler().fit(ytr)
    xsc = xs.transform(X); ysc = ys.transform(Y)
    nx = min(pca_dim, len(xtr)-2, X.shape[1])
    if nx < 2: raise ValueError('Insufficient independent training groups for image PCA')
    ipca = PCA(n_components=nx, svd_solver='full').fit(xsc[train_mask])
    xp = ipca.transform(xsc)
    xps = StandardScaler().fit(xp[train_mask])
    xp = xps.transform(xp)
    ny = min(6, len(xtr)-2, Y.shape[1])
    cpca = PCA(n_components=ny, svd_solver='full').fit(ysc[train_mask])
    yc = cpca.transform(ysc)
    ycs = StandardScaler().fit(yc[train_mask])
    yc = ycs.transform(yc)
    ns = min(shared_dim, nx, ny, len(xtr)-2)
    if ns < 1: raise ValueError('No shared CCA component possible')
    cca = CCA(n_components=ns, scale=False, max_iter=2000, tol=1e-6).fit(xp[train_mask], yc[train_mask])
    shared = cca.transform(xp)
    # Predictable image-PCA component explained by CCA shared coordinates.
    idecoder = Ridge(alpha=alpha).fit(shared[train_mask], xp[train_mask])
    xshared_reconstructed = idecoder.predict(shared)
    private = xp - xshared_reconstructed
    models = {
        'climatology': None,
        'full_image': Ridge(alpha=alpha).fit(xp[train_mask], ysc[train_mask]),
        'cca_shared': Ridge(alpha=alpha).fit(shared[train_mask], ysc[train_mask]),
        'image_private_residual': Ridge(alpha=alpha).fit(private[train_mask], ysc[train_mask]),
    }
    # Fit/test in standardized TRAIN-scaled Y units. Zero means train-climate mean.
    predictions = {
        'climatology': np.zeros_like(ysc),
        'full_image': models['full_image'].predict(xp),
        'cca_shared': models['cca_shared'].predict(shared),
        'image_private_residual': models['image_private_residual'].predict(private),
    }
    corr = []
    for k in range(ns):
        for label, mask in [('train',train_mask),('validation',None)]:
            if mask is None: continue
            uu = shared[mask, k]
            vv = cca.transform(xp[mask], yc[mask])[1][:, k]
            cc = float(np.corrcoef(uu,vv)[0,1]) if len(uu)>2 and np.std(uu)>1e-12 and np.std(vv)>1e-12 else np.nan
            corr.append({'split':label,'component':k+1,'image_climate_canonical_corr':cc})
    return {'xs':xs,'ys':ys,'ipca':ipca,'xp':xp,'ysc':ysc,'shared':shared,
            'private':private,'xshared_reconstructed':xshared_reconstructed,
            'predictions':predictions,'cca':cca,'yc':yc,'corr':corr,
            'nx':nx,'ny':ny,'ns':ns}


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',type=Path,default=RES/'01_multimodal_manifest.csv')
    ap.add_argument('--splits',type=Path,default=RES/'02_lake_split_manifest.csv')
    ap.add_argument('--encoder',choices=['rgb-stats','resnet18'],default='rgb-stats')
    ap.add_argument('--features',type=Path,default=None)
    ap.add_argument('--output',type=Path,default=RES)
    ap.add_argument('--image-pc',type=int,default=16)
    ap.add_argument('--shared-dim',type=int,default=3)
    ap.add_argument('--alpha',type=float,default=10.0)
    ap.add_argument('--include-test',action='store_true',
                    help='Open locked test lake only after methodology is fixed; avoid iterating on test outcomes')
    a=ap.parse_args()
    if a.image_pc<2 or a.shared_dim<1 or a.alpha<=0:
        ap.error('--image-pc >= 2, --shared-dim >= 1, --alpha > 0 required')
    a.output.mkdir(parents=True,exist_ok=True)
    plots = a.output/'plots';plots.mkdir(exist_ok=True)
    feat=a.features or (a.output / f'05_image_embeddings_{a.encoder.replace("-", "_")}.npz')
    if not feat.is_file(): raise FileNotFoundError(f'{feat} missing. Run Script 05 first.')
    df, X, Y, cols, encoder=load_groups(a.manifest,a.splits,feat)
    if encoder != a.encoder:
        raise ValueError(f'Feature file encoder is {encoder}, --encoder says {a.encoder}')
    tr=df.split.eq('train').to_numpy()
    fit=fit_bridge(X,Y,tr,a.image_pc,a.shared_dim,a.alpha)
    eval_splits=['train','validation']+(['test'] if a.include_test else [])
    rows=[]
    for split in eval_splits:
        ids=df.split.eq(split).to_numpy()
        actual=fit['ysc'][ids]
        if not ids.sum(): raise ValueError(f'No groups in {split}')
        for name,pred in fit['predictions'].items():
            mse=float(np.mean((actual-pred[ids])**2))
            # Relative to frozen TRAIN-climatology baseline in same split.
            mean_mse=float(np.mean(actual**2))
            skill=float(1-mse/mean_mse) if mean_mse>1e-12 else np.nan
            rows.append({'split':split,'model':name,'groups':int(ids.sum()),
                         'images':int(df.loc[ids,'images'].sum()),
                         'mse_standardized':mse,'skill_vs_training_mean':skill})
    metrics=pd.DataFrame(rows)
    metrics.to_csv(a.output/f'06_climate_bridge_metrics_{a.encoder.replace("-", "_")}.csv',index=False)
    # Evaluate pooled independent groups ONLY. Validation site is completely unseen during fitting.
    fig,ax=plt.subplots(figsize=(10,5.4))
    names=['climatology','full_image','cca_shared','image_private_residual']
    for j,split in enumerate(eval_splits):
        subset=metrics.set_index(['split','model'])
        xx=np.arange(len(names))+(j-(len(eval_splits)-1)/2)*(.8/len(eval_splits))
        heights=[subset.loc[(split,n),'mse_standardized'] for n in names]
        ax.bar(xx,heights,width=.8/len(eval_splits),label=split)
    ax.set_xticks(np.arange(len(names)), ['Train climate\nmean','Full image\nfeatures','CCA shared\nfeatures','Private image\nresidual'])
    ax.set_ylabel('28-feature standardized MSE (lower is better)')
    ax.set_title(f'Image→monthly climate, equal-weighted lake-month groups ({encoder})')
    ax.legend();fig.tight_layout()
    fig.savefig(plots/f'06_bridge_model_comparison_{a.encoder.replace("-", "_")}.png',dpi=175)
    plt.close(fig)
    col='climate_air_temp_mean'
    j=cols.index(col)
    predictions = fit['predictions']
    outrows=[]
    for split in eval_splits:
        indices=np.flatnonzero(df.split.eq(split).to_numpy())
        for idx in indices:
            row={'split':split,'group_id':df.iloc[idx].group_id,'site':df.iloc[idx].site,
                 'images':int(df.iloc[idx].images), 'actual_air_temp_mean':float(Y[idx,j])}
            for name,pred in predictions.items():
                row[name+'_air_temp_pred']=float(fit['ys'].inverse_transform(pred[idx:idx+1])[0,j])
            outrows.append(row)
    pd.DataFrame(outrows).to_csv(a.output/f'06_monthly_temp_predictions_{a.encoder.replace("-", "_")}.csv',index=False)
    targets = ['validation']+(['test'] if a.include_test else [])
    fig, axes=plt.subplots(1,len(targets),figsize=(6.5*len(targets),5),squeeze=False)
    for ax,split in zip(axes[0],targets):
        q=np.flatnonzero(df.split.eq(split).to_numpy())
        ya=Y[q,j]
        for name,marker in [('full_image','o'),('cca_shared','s')]:
            yp=fit['ys'].inverse_transform(predictions[name][q])[:,j]
            ax.scatter(ya,yp,alpha=.8,s=35,marker=marker,label=name)
        if len(q):
            lo=float(min(ya.min(),*(fit['ys'].inverse_transform(predictions[n][q])[:,j].min() for n in ['full_image','cca_shared'])))
            hi=float(max(ya.max(),*(fit['ys'].inverse_transform(predictions[n][q])[:,j].max() for n in ['full_image','cca_shared'])))
            ax.plot([lo,hi],[lo,hi],ls='--',lw=1,c='grey')
        ax.set(xlabel='Observed monthly mean temperature',ylabel='Predicted monthly mean temperature',title=f'{split}: {len(q)} lake-months')
        ax.legend(fontsize=8)
    fig.suptitle(f'Unseen lake climate bridge ({encoder}); no HAB ground truth',fontsize=12)
    fig.tight_layout()
    fig.savefig(plots/f'06_monthly_temperature_bridge_{a.encoder.replace("-", "_")}.png',dpi=175)
    plt.close(fig)

    # CCA correlation is training association, not causal or guaranteed transfer.
    cc=[]
    for split in eval_splits:
        mask=df.split.eq(split).to_numpy()
        zimg,zclim=fit['cca'].transform(fit['xp'][mask],fit['yc'][mask])
        for k in range(fit['ns']):
            if len(zimg)>2 and np.std(zimg[:,k])>1e-10 and np.std(zclim[:,k])>1e-10:
                rho=float(np.corrcoef(zimg[:,k],zclim[:,k])[0,1])
            else: rho=np.nan
            cc.append({'split':split,'component':k+1,'group_count':int(mask.sum()),'corr':rho})
    ccdf=pd.DataFrame(cc)
    ccdf.to_csv(a.output/f'06_cca_alignment_{a.encoder.replace("-", "_")}.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    for split in eval_splits:
        q=ccdf[ccdf.split.eq(split)]
        ax.plot(q.component,q['corr'],marker='o',label=split)
    ax.axhline(0,c='grey',ls='--',lw=.8)
    ax.set(xlabel='Canonical component',ylabel='Within-split image/climate correlation',
           title='CCA alignment: fitted on training lake-months only')
    ax.set_xticks(range(1,fit['ns']+1));ax.set_ylim(-1.05,1.05)
    ax.legend();fig.tight_layout()
    fig.savefig(plots/f'06_cca_alignment_{a.encoder.replace("-", "_")}.png',dpi=175)
    plt.close(fig)
    np.savez_compressed(a.output/f'06_shared_private_codes_{a.encoder.replace("-", "_")}.npz',
                        group_id=df.group_id.to_numpy(str),split=df.split.to_numpy(str),
                        shared=fit['shared'].astype(np.float32),
                        private=fit['private'].astype(np.float32),
                        image_pca=fit['xp'].astype(np.float32))
    val=metrics.loc[metrics.split.eq('validation')].set_index('model')
    md=[f'# Experiment 06 — Shared/private RGB–climate bridge ({encoder})','',
        '## Data and controls',
        f'- Training lake-month groups: **{int(tr.sum())}**; validation groups: **{int(df.split.eq("validation").sum())}**; test groups: **{int(df.split.eq("test").sum())}**.',
        f'- Image PCA: {fit["nx"]} components; shared CCA: {fit["ns"]}; climate PCA for CCA: {fit["ny"]}.',
        f'- Fixed ridge alpha={a.alpha}; all scalers, PCA, CCA, regressions trained on training lakes ONLY.',
        '- Group-level equal weighting; many satellite images share the SAME monthly climate features.',
        '- Private space is the residual after decoding CCA shared scores back to image-PCA space. This is an operational linear decomposition, **not identified biological factors**.',
        f'- Locked test lake was {"EVALUATED (do not tune using it)" if a.include_test else "NOT EVALUATED"}.','',
        '## Standardized climate reconstruction error (28 descriptors)','',
        '| Split | Model | Groups | MSE | Skill vs training-climate mean |','|---|---|---:|---:|---:|']
    for row in metrics.itertuples():
        md.append(f'| {row.split} | {row.model} | {row.groups} | {row.mse_standardized:.4f} | {row.skill_vs_training_mean:+.4f} |')
    md += ['', '## Interpretation safeguards',
           '- Positive skill means improved climate-feature reconstruction over a frozen train-mean baseline; negative skill is worse.',
           '- CCA can produce high in-sample correlations due to small training sample size; held-out lake skill is decisive.',
           '- Shared/private is conditional on feature extractor and linear estimation, and not a formal independence decomposition.',
           '- We **have not** measured discordance-gated distillation, curriculum gains or bloom mapping accuracy.',
           '- Climate summaries cannot establish scene-level biological labels. Satellite thumbnails lack calibrated bands.',
           '- Do not select parameters by looking repeatedly at test-lake performance.',
           ]
    (a.output/f'06_shared_private_bridge_{a.encoder.replace("-", "_")}.md').write_text('\n'.join(md),encoding='utf-8')
    print(f'Encoder: {encoder}; training groups={int(tr.sum())}; validation groups={int(df.split.eq("validation").sum())}')
    for name in ['climatology','full_image','cca_shared','image_private_residual']:
        print(f'  VALIDATION {name:24s} MSE={val.loc[name,"mse_standardized"]:.4f}  skill={val.loc[name,"skill_vs_training_mean"]:+.4f}')
    print('Report:',a.output/f'06_shared_private_bridge_{a.encoder.replace("-", "_")}.md')

if __name__=='__main__':run()
