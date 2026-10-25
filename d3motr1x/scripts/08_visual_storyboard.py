"""08 — Publication-style, evidence-first figures for the d3motr1x check-in.

Inputs: Existing Experiment 06 outputs only. Does NOT retrain, alter splits,
inspect held-out test targets, or silently generate manuscript/log entries.

Run from repo root:
    python d3motr1x/scripts/08_visual_storyboard.py --encoder rgb-stats
    python d3motr1x/scripts/08_visual_storyboard.py --encoder resnet18

Output: Three independent, slide-ready figures (PNG 240 dpi + PDF vector)
under d3motr1x/results/plots/08_*. Requires numpy, pandas, matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# Based on Seaborn's classic "deep" palette.
BLUE = '#4C72B0'
ORANGE = '#DD8452'
GREEN = '#55A868'
RED = '#C44E52'
PURPLE = '#8172B2'
GRAY = '#8C8C8C'
CYAN = '#64B5CD'
INK = '#253041'
MUTED = '#67758A'
GRID = '#E6EAF0'
BG = '#FCFCFD'


def theme():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.edgecolor': GRID,
        'axes.facecolor': BG,
        'figure.facecolor': BG,
        'grid.color': GRID,
        'grid.linewidth': .8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'savefig.facecolor': BG,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })


def save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.png'), dpi=240, bbox_inches='tight')
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.with_suffix(".png")}')


def title(fig, headline, subhead):
    fig.text(.055, .967, headline, fontsize=20, fontweight='bold', ha='left', va='top', color=INK)
    fig.text(.055, .925, subhead, fontsize=10.5, ha='left', va='top', color=MUTED)


def style_axes(ax, axis='both'):
    ax.grid(True, axis=axis, alpha=.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=0, pad=6)


def panel(ax, letter, name):
    ax.set_title(f'{letter}   {name}', loc='left', fontweight='bold', pad=16, fontsize=11.5)


def data(repo, tag):
    base = repo / 'd3motr1x' / 'results'
    paths = {
        'pred': base / f'06_monthly_temp_predictions_{tag}.csv',
        'codes': base / f'06_shared_private_codes_{tag}.npz',
        'alignment': base / f'06_cca_alignment_{tag}.csv',
        'metrics': base / f'06_climate_bridge_metrics_{tag}.csv',
    }
    for name, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f'Need {p} ({name}). Please run Script 06 for {tag} first.')
    preds = pd.read_csv(paths['pred'])
    align = pd.read_csv(paths['alignment'])
    metrics = pd.read_csv(paths['metrics'])
    z = np.load(paths['codes'], allow_pickle=True)
    codes = pd.DataFrame({'group_id': z['group_id'].astype(str), 'split': z['split'].astype(str)})
    for i in range(z['image_pca'].shape[1]):
        codes[f'img_{i}'] = z['image_pca'][:, i]
    for i in range(z['shared'].shape[1]):
        codes[f'sh_{i}'] = z['shared'][:, i]
    for i in range(z['private'].shape[1]):
        codes[f'priv_{i}'] = z['private'][:, i]
    return base, preds, codes, align, metrics


def discordance(preds, codes):
    tr = codes[codes.split == 'train']
    va = codes[codes.split == 'validation'].copy()
    cc = [c for c in codes if c.startswith('img_')]
    d = cdist(va[cc].to_numpy(), tr[cc].to_numpy())
    va['image_discordance'] = np.sort(d, axis=1)[:, :5].mean(axis=1)
    va = va[['group_id', 'image_discordance']]
    out = preds[preds.split == 'validation'].merge(va, on='group_id', validate='one_to_one')
    if len(out) != 18:
        print(f'Note: {len(out)} validation groups (18 in original experiment).')
    return out


def risk_curve(val):
    v = val.sort_values('image_discordance').reset_index(drop=True)
    y = v['actual_air_temp_mean'].to_numpy()
    baseline = v['climatology_air_temp_pred'].to_numpy()
    private = v['image_private_residual_air_temp_pred'].to_numpy()
    original = float(np.mean((baseline-y)**2))
    rows = []
    for k in range(len(v)+1):
        combined = baseline.copy()
        combined[:k] = private[:k]
        rows.append((k, k/len(v), np.mean((combined-y)**2)))
    curve = pd.DataFrame(rows, columns=['selected_groups','coverage','mse'])
    k_star = int(curve.loc[curve.mse.idxmin(), 'selected_groups'])
    return v, curve, original, k_star


def fig_transfer(base, codes, align, metrics, tag):
    # Do not plot 'test' groups. Their evaluation is intentionally locked.
    subset = codes[codes.split.isin(['train','validation'])].copy()
    fig = plt.figure(figsize=(15.4, 6.6), constrained_layout=False)
    title(fig, '01   REPRESENTATION TRANSFER',
          f'{tag}  |  71 train lake-months  /  18 validation lake-months  |  locked test omitted')
    gs = fig.add_gridspec(1, 3, left=.055, right=.97, bottom=.16, top=.79, wspace=.34,
                          width_ratios=[1.08,.9,.95])
    ax1,ax2,ax3 = [fig.add_subplot(gs[0,i]) for i in range(3)]
    panel(ax1,'A','Where the latents live')
    train = subset[subset.split=='train']; val = subset[subset.split=='validation']
    ax1.scatter(train['img_0'], train['img_1'], s=46, c=BLUE, alpha=.72,
                edgecolor='white', linewidth=.6, label='Train · 71 groups',zorder=2)
    ax1.scatter(val['img_0'], val['img_1'], s=86, c=ORANGE, marker='D', alpha=.92,
                edgecolor='white', linewidth=.8, label='Validation · 18 groups',zorder=3)
    ax1.set_xlabel('Training-fitted image PCA · PC 1')
    ax1.set_ylabel('PC 2')
    style_axes(ax1)
    ax1.legend(loc='best', fontsize=8.5, frameon=True, facecolor='white', edgecolor=GRID)

    panel(ax2,'B','Canonical alignment')
    d = align[align.split.isin(['train','validation'])].pivot(index='component',columns='split',values='corr').sort_index()
    yy = np.arange(len(d),dtype=float)
    ax2.axvline(0, color=INK, linewidth=1, alpha=.6)
    for idx,(comp,row) in enumerate(d.iterrows()):
        ax2.plot([row.train,row.validation], [idx,idx], color=GRID,linewidth=4,zorder=1)
    ax2.scatter(d['train'].values,yy,s=80,color=BLUE,zorder=3,label='Train')
    ax2.scatter(d['validation'].values,yy,s=80,color=ORANGE,zorder=3,label='Validation')
    ax2.set_yticks(yy, [f'CCA {int(i)}' for i in d.index])
    ax2.set_xlim(-.36,1.08)
    ax2.set_xlabel('Image–climate canonical correlation')
    ax2.invert_yaxis()
    style_axes(ax2,axis='x')
    # Same BLUE=train and ORANGE=validation legend as panel A; omit duplicate.

    panel(ax3,'C','Does it reconstruct climate?')
    m = metrics[metrics.split=='validation'].copy()
    rename={'climatology':'Climatology','full_image':'Full image',
            'cca_shared':'Shared CCA','image_private_residual':'Private residual'}
    order=['climatology','image_private_residual','cca_shared','full_image']
    mm = m.set_index('model').loc[order]
    y = np.arange(len(mm))
    shades=[GREEN,PURPLE,BLUE,ORANGE]
    ax3.barh(y,mm['mse_standardized'],color=shades,height=.56,alpha=.93,zorder=3)
    for i,v in enumerate(mm['mse_standardized']):
        ax3.text(v+.035,i,f'{v:.3f}',va='center',fontsize=9,fontweight='bold')
    ax3.set_yticks(y,[rename[n] for n in order])
    ax3.set_xlabel('Validation MSE · standardized 28 climate fields')
    ax3.set_xlim(0,max(mm['mse_standardized'])*1.24)
    ax3.invert_yaxis()
    style_axes(ax3,axis='x')
    fig.text(.055,.065,'Reading: training-only CCA alignment does not imply cross-lake information transfer.',
             fontsize=10.5,color=RED,weight='bold')
    save(fig,base/'plots'/f'08_01_transfer_atlas_{tag}')


def fig_gate(base, val, tag):
    v,curve,clim,kstar = risk_curve(val)
    yy = v['actual_air_temp_mean'].to_numpy()
    base_pred = v['climatology_air_temp_pred'].to_numpy()
    priv = v['image_private_residual_air_temp_pred'].to_numpy()
    improved = (priv-yy)**2 - (base_pred-yy)**2
    # Negative values are improvements, NOT a success claim.
    n=len(v)
    x=np.arange(n)

    fig=plt.figure(figsize=(15.4,7.0))
    title(fig,'02   SELECTIVE TRANSFER — WHAT DOES THE GATE ACTUALLY DO?',
          f'{tag}  |  monthly mean air temperature  |  18 validation groups from one lake')
    gs=fig.add_gridspec(1,2,left=.063,right=.965,top=.79,bottom=.20,wspace=.28,width_ratios=[1.02,1.17])
    ax1=fig.add_subplot(gs[0,0]);ax2=fig.add_subplot(gs[0,1])
    panel(ax1,'A','Risk–coverage frontier')
    ax1.plot(curve.coverage*100,curve.mse,color=BLUE,lw=2.5,marker='o',ms=5.5,zorder=3)
    ax1.axhline(clim,color=ORANGE,linestyle='--',lw=1.8,label=f'Climatology  {clim:.2f}')
    b=curve.loc[curve.mse.idxmin()]
    ax1.scatter([100*b.coverage],[b.mse],color=RED,marker='D',s=100,zorder=5)
    ax1.annotate(f'Exploratory minimum\nMSE {b.mse:.2f}  |  {kstar}/{n} groups',
                 xy=(b.coverage*100,b.mse),xytext=(34,35),textcoords='offset points',
                 fontsize=9.5,color=INK,ha='left',
                 bbox=dict(boxstyle='round,pad=.45',fc='white',ec=GRID),
                 arrowprops=dict(arrowstyle='-',color=RED,lw=1.2))
    ax1.set_xlabel('Fraction of validation groups sent to private model (%)')
    ax1.set_ylabel('Mean squared error (°C²)')
    ax1.set_xlim(0,105)
    ax1.set_ylim(bottom=max(0,float(curve.mse.min())-.6))
    style_axes(ax1)
    ax1.legend(loc='upper left',frameon=False,fontsize=9)

    panel(ax2,'B','Which groups benefit?')
    cols=[GREEN if z<0 else RED for z in improved]
    ax2.bar(x,improved,color=cols,width=.75,zorder=3)
    ax2.axhline(0,color=INK,lw=1)
    if kstar>0:
        ax2.axvspan(-.48,kstar-.52,color=BLUE,alpha=.075,zorder=0)
    ax2.set_xticks(x,[g.split('__')[-1].replace('_','-') for g in v.group_id],rotation=67,ha='right',fontsize=8)
    ax2.set_ylabel('Error difference (image − baseline), °C²')
    ax2.set_xlabel('Lake-month groups ordered by image-space distance')
    ax2.text(.98,.96,'Green: image helps   •   Red: image harms',transform=ax2.transAxes,
             va='top',ha='right',fontsize=8.5,color=MUTED,
             bbox=dict(fc='white',ec='none',alpha=.92))
    style_axes(ax2,axis='y')
    fig.text(.063,.069,'IMPORTANT  |  The cutoff was selected using these validation labels; this is a diagnostic, not out-of-sample evidence.',
             fontsize=10.3,color=RED,weight='bold')
    save(fig,base/'plots'/f'08_02_gate_frontier_{tag}')


def fig_trace(base,val,tag):
    v,curve,clim,kstar=risk_curve(val)
    chosen=set(v.iloc[:kstar].group_id)
    d=val.copy().sort_values('group_id').reset_index(drop=True)
    d['date']=pd.to_datetime(d.group_id.str.extract(r'__(\d{4}_\d{2})')[0].str.replace('_','-',regex=False),format='%Y-%m')
    d=d.sort_values('date').reset_index(drop=True)
    d['chosen']=d.group_id.isin(chosen)
    gated=np.where(d.chosen,d.image_private_residual_air_temp_pred,d.climatology_air_temp_pred)
    fig=plt.figure(figsize=(15.4,6.9))
    title(fig,'03   SAME DATA, DIFFERENT PATHS',
          f'{tag}  |  chronological order; the fixed baseline and optional image-based corrections')
    gs=fig.add_gridspec(1,2,left=.06,right=.96,top=.79,bottom=.19,wspace=.25,width_ratios=[1.42,.87])
    ax1=fig.add_subplot(gs[0,0]);ax2=fig.add_subplot(gs[0,1])
    panel(ax1,'A','Monthly temperature • Okeechobee')
    # Actual and baseline temporal paths are legitimate; predictions appear as correction markers.
    for j, (_,grp) in enumerate(d.groupby(d.date.dt.year, sort=True)):
        ax1.plot(grp.date,grp.actual_air_temp_mean,color=INK,lw=2,marker='o',ms=6,
                 label='Observed monthly mean' if j == 0 else None)
    # Year gaps are not connected; no observations exist between the sampled seasons.
    ax1.plot(d.date,d.climatology_air_temp_pred,color=ORANGE,lw=2,linestyle='--',label='Frozen train climatology')
    selected=d.chosen.values
    ax1.scatter(d.loc[selected,'date'],np.asarray(gated)[selected],marker='D',s=95,
                color=BLUE,edgecolor='white',lw=1.2,zorder=5,label='Gated image correction')
    for idx,r in d[selected].iterrows():
        ax1.plot([r.date,r.date],[r.actual_air_temp_mean,gated[idx]],color=BLUE,lw=1.3,alpha=.65)
    ax1.set_ylabel('Monthly air temperature (°C)')
    ax1.set_xlabel('Acquisition month (chronological)')
    style_axes(ax1)
    ax1.legend(frameon=False,loc='upper left',fontsize=8.5)

    panel(ax2,'B','Error budgets')
    modes=['Climate mean','Private only','Gated · exploratory']
    y=d.actual_air_temp_mean.to_numpy(); b=d.climatology_air_temp_pred.to_numpy(); p=d.image_private_residual_air_temp_pred.to_numpy()
    mses=np.array([np.mean((y-b)**2),np.mean((y-p)**2),np.mean((y-gated)**2)])
    bars=ax2.barh(np.arange(3),mses,height=.55,color=[GREEN,PURPLE,BLUE],zorder=3)
    ax2.set_yticks(np.arange(3),modes)
    ax2.invert_yaxis();ax2.set_xlabel('Monthly temperature MSE (°C²)')
    ax2.set_xlim(0,max(mses)*1.29)
    for i,b in enumerate(bars):
        ax2.text(b.get_width()+.13,b.get_y()+b.get_height()/2,f'{mses[i]:.2f}',va='center',fontsize=10,weight='bold')
    style_axes(ax2,axis='x')
    fig.text(.06,.070,'Caution: the gated MSE is an in-validation optimum. A gate learned on training lakes must be tested on genuinely unseen lakes.',
             fontsize=10,color=RED,weight='bold')
    save(fig,base/'plots'/f'08_03_prediction_story_{tag}')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--encoder',choices=['rgb-stats','resnet18'],default='rgb-stats')
    args=ap.parse_args()
    tag=args.encoder.replace('-','_')
    repo=Path(__file__).resolve().parents[2]
    base,preds,codes,align,metrics=data(repo,tag)
    theme()
    print('Generating research figures:')
    fig_transfer(base,codes,align,metrics,tag)
    validation=discordance(preds,codes)
    fig_gate(base,validation,tag)
    fig_trace(base,validation,tag)

if __name__=='__main__':
    main()
