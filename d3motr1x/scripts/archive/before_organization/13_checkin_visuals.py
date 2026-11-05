"""Exactly two check-in figures. Run 14_shared_z_pipeline.py first.

Replaces the earlier, best-cases-only Experiment 13 renderer. Uses training-lake
OOF scores only. Heatmaps are RGB-derived pseudo-targets, never HAB truth.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

COLORS=['#87939C','#E0A458','#4283A6','#187E75']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
    'figure.facecolor':'white','axes.titleweight':'bold'})


def validated_errors(repo):
    r=repo/'d3motr1x/results'
    split=pd.read_csv(r/'02_lake_split_manifest.csv')
    assert split.sample_id.is_unique
    assert split.groupby('site').split.nunique().max()==1
    train=set(split.loc[split.split.eq('train'),'group_id'])
    rgb=pd.read_csv(r/'10_lolo_group_errors_rgb_stats.csv')
    res=pd.read_csv(r/'10_lolo_group_errors_resnet18.csv')
    for df in (rgb,res):
        assert df.group_id.is_unique and set(df.group_id)==train
    pair=rgb.merge(res,on=['group_id','lake','month','n_images'],suffixes=('_rgb','_res'),validate='one_to_one')
    np.testing.assert_allclose(pair.err_mean_rgb,pair.err_mean_res,rtol=1e-10)
    np.testing.assert_allclose(pair.err_season_rgb,pair.err_season_res,rtol=1e-10)
    return pair,split


def save(fig,base):
    fig.savefig(base.with_suffix('.png'),dpi=300,facecolor='white')
    fig.savefig(base.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)


def dotbars(ax,values,labels,colors):
    mean=values.mean(0)
    ax.bar(np.arange(len(labels)),mean,color=colors,width=.62,alpha=.85,zorder=2)
    for i in range(len(labels)):
        offsets=np.linspace(-.16,.16,len(values))
        ax.scatter(i+offsets,values[:,i],color='#293A45',s=23,alpha=.8,zorder=3)
        ax.text(i,mean[i]*.55,f'{mean[i]:.1f}%',ha='center',va='center',fontweight='bold')
    ax.axhline(100,color='#5F6B73',lw=1,ls='--',zorder=1)
    ax.set_xticks(np.arange(len(labels)),labels)
    ax.set_ylim(0,max(values.max()*1.16,mean.max()*1.3,115))
    ax.set_ylabel('Climate MSE / lake mean baseline (%)')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)


def figures(repo,out):
    pair,split=validated_errors(repo)
    pred=pd.read_csv(out/'14_predictions.csv')
    config=json.loads((out/'14_run.json').read_text())
    assert set(pred.group_id)==set(pair.group_id)
    assert not pred.duplicated(['group_id','seed']).any()
    assert pred.groupby('group_id').seed.nunique().eq(len(config['seeds'])).all()
    err=pred.groupby(['lake','group_id'])[[c for c in pred if c.startswith('err_')]].mean()
    lake=err.groupby('lake').mean()
    baseline=pair.groupby('lake')[['err_mean_res','err_season_res','err_image_rgb','err_image_res']].mean()
    assert set(lake.index)==set(baseline.index)
    np.testing.assert_allclose(lake.err_mean,baseline.loc[lake.index].err_mean_res,rtol=1e-8)
    np.testing.assert_allclose(lake.err_ridge,baseline.loc[lake.index].err_image_res,rtol=1e-8)
    fig,axes=plt.subplots(1,2,figsize=(13.8,6.8))
    fig.subplots_adjust(left=.075,right=.98,top=.75,bottom=.33,wspace=.30)
    b=baseline.div(baseline.err_mean_res,axis=0)*100
    dotbars(axes[0],b.to_numpy(),['Climate\nmean','Season\nonly','RGB\n+ ridge','ResNet18\n+ ridge'],COLORS)
    axes[0].set_title('A   Frozen image features recover climate',loc='left',pad=18)
    ab=lake[['err_A','err_B','err_C','err_D']].div(lake.err_mean,axis=0)*100
    dotbars(axes[1],ab.to_numpy(),['A\nSupervised','B\nShared Z','C\n+ reliability','D\n+ curriculum'],COLORS)
    axes[1].set_title('B   Does the proposed combination help?',loc='left',pad=18)
    gain=100*(1-pair.err_image_res.mean()/pair.err_mean_res.mean())
    delta=100*(1-lake.err_D.mean()/lake.err_A.mean())
    wins=int((lake.err_D<lake.err_A).sum())
    fig.suptitle('Cross-lake evidence: strong features, a harder distillation test',x=.075,y=.96,ha='left',fontsize=19,fontweight='bold')
    fig.text(.075,.865,f'Ridge improves on the climate mean in 6/6 lakes; curriculum improves on A in {wins}/6. Ridge remains strongest.',fontsize=11.5)
    fig.text(.075,.14,'Bars: equal-lake mean of error ratios. Dots: six held-out training lakes (seed-averaged for A–D).\n'
             f'71 lake-months · 28 climate descriptors · {len(config["seeds"])} fixed seeds · lower is better; 100% = climate mean.',fontsize=10.5,linespacing=1.6)
    fig.text(.075,.045,'All scaling, PCA, teacher learning and reliability estimates use the outer training fold only.\n'
             'Official validation and test lakes are excluded. Exploratory evidence; no segmentation or causal claim.',fontsize=10,color='#52616B',linespacing=1.5)
    save(fig,out/'13_01_recoverability_summary')

    # Deterministic outcome-stratified illustrations; explicitly NOT representative sampling.
    candidates=err.reset_index().merge(pair[['group_id','n_images']],on='group_id',validate='one_to_one')
    candidates['gain']=100*(1-candidates.err_D/candidates.err_A)
    chosen=[];used=set()
    for tag,q in [('Largest loss',0.),('Middle case',.5),('Largest gain',1.)]:
        pool=candidates.loc[~candidates.lake.isin(used)].sort_values(['gain','group_id'])
        row=pool.iloc[int(round(q*(len(pool)-1)))].copy()
        row['selection']=tag;chosen.append(row);used.add(row.lake)
    cases=pd.DataFrame(chosen)
    trainsp=split[split.split.eq('train')]
    master=pd.read_csv(repo/'d3motr1x/results/01_multimodal_manifest.csv')
    man=trainsp[['sample_id','group_id','site']].merge(master,on=['sample_id','site'],validate='one_to_one')
    man['cloud_rank']=pd.to_numeric(man.cloud_cover_pct,errors='coerce').fillna(9999)
    # Scene selection is independent of prediction error. Prefer a full footprint
    # over a low-cloud tile that is almost entirely missing/white padding.
    man=man[man.group_id.isin(cases.group_id)].copy()
    coverage=[]
    for path in man.rgb_path:
        path=Path(path.replace('\\','/'))
        if not path.is_absolute():path=repo/path
        with Image.open(path) as im:
            pixels=np.asarray(im.convert('RGB').resize((128,128)))
        coverage.append(float(np.mean(~((pixels>=245).all(2)|(pixels<=5).all(2)))))
    man['scene_coverage']=coverage
    man['sufficient_coverage']=man.scene_coverage.ge(.8)
    # Among sufficiently covered images use lowest cloud, otherwise largest coverage.
    man['coverage_rank']=np.where(man.sufficient_coverage,0.,-man.scene_coverage)
    reps=man.sort_values(['group_id','sufficient_coverage','coverage_rank','cloud_rank','sample_id'],
                        ascending=[True,False,True,True,True]).groupby('group_id').head(1)
    cases=cases.merge(reps,on=['group_id','lake'] if 'lake' in reps else 'group_id',validate='one_to_one',suffixes=('','_manifest'))
    assert set(cases.group_id)<=set(trainsp.group_id)
    cases.to_csv(out/'13_selected_cases.csv',index=False)
    fig=plt.figure(figsize=(13.8,9.5))
    gs=fig.add_gridspec(3,3,left=.065,right=.98,top=.84,bottom=.20,height_ratios=[1,1,.48],hspace=.08,wspace=.08)
    for i,row in enumerate(cases.itertuples(index=False)):
        for rr,col in [(0,'rgb_path'),(1,'heatmap_path')]:
            path=Path(getattr(row,col).replace('\\','/'))
            if not path.is_absolute():path=repo/path
            with Image.open(path) as im: image=np.asarray(im.convert('RGB'))
            ax=fig.add_subplot(gs[rr,i]);ax.imshow(image);ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if rr==0:ax.set_title(f'{row.selection}\n{row.lake.title()} · {row.group_id.split("__")[1].replace("_","-")}',fontsize=12,pad=9)
            if i==0:ax.set_ylabel('Satellite RGB' if rr==0 else 'RGB-derived pseudo-heatmap',fontsize=10)
        ax=fig.add_subplot(gs[2,i]);ax.axis('off')
        ax.text(.02,.93,f'A supervised: {row.err_A:.3f}   →   D curriculum: {row.err_D:.3f}\n'
            f'Error reduction: {row.gain:+.1f}% (28-descriptor MSE)\n'
            f'Monthly reanalysis air temperature: {row.climate_air_temp_mean:.1f} °C\n'
            f'{int(row.n_images)} scenes; scene chosen by coverage, then cloud',va='top',fontsize=9.7,linespacing=1.6)
    fig.suptitle('Image context for a loss, a middle case and a gain',x=.065,y=.97,ha='left',fontsize=19,fontweight='bold')
    fig.text(.065,.905,f'Held-out training-lake predictions · errors averaged over {len(config["seeds"])} runs · one scene illustrates each lake-month',fontsize=11)
    fig.text(.065,.105,'Pseudo-label caveat: heatmaps are deterministic transforms of RGB, not measured blooms, toxins or ground-truth masks.\n'
        'They provide visual context only. No segmentation model is evaluated, and no segmentation benefit is established.',fontsize=11,linespacing=1.6,color='#334B59')
    fig.text(.065,.035,'Selection is outcome-stratified: largest loss, middle remaining case, largest remaining gain, using distinct lakes.\n'
        'Errors are in outer-training-standardized climate units; they describe group predictions, not the displayed scene alone.',fontsize=10,color='#52616B',linespacing=1.5)
    save(fig,out/'13_02_case_studies')
    seed_summary=pred.groupby(['seed','lake'])[['err_A','err_B','err_C','err_D']].mean().groupby('seed').mean()
    seed_gain=100*(1-seed_summary.err_D/seed_summary.err_A)
    report=['# Check-in evidence','',f'ResNet18 ridge pooled error reduction vs mean: {gain:.2f}%.',
        f'D curriculum vs A supervised equal-lake MSE reduction: {delta:+.2f}%; wins: {wins}/6.',
        f'Seed sensitivity: D improves over A in {int((seed_gain>0).sum())}/{len(seed_gain)} seeds; reduction range {seed_gain.min():+.2f}% to {seed_gain.max():+.2f}%.',
        'Shared-Z alone and reliability weighting do not establish an improvement. Ridge remains the strongest evaluated model.',
        '', '## Reproducible protocol',
        '- Six leave-one-training-lake-out folds, 71 lake-months, 28 monthly climate summaries.',
        '- Frozen cached ResNet18; fit image scaling, PCA (8), target scaling inside outer fold.',
        '- A: supervised image encoder/decoder. B: same student plus uniform shared-Z feature distillation.',
        '- Teacher: image and climate encoders, common 4D Z and decoder, reconstruction plus alignment.',
        '- Teacher sees climate only on training groups. No held-out climate enters student predictions.',
        '- C: B plus sample weights from fully nested inner lake-OOF ridge image-to-climate errors.',
        '- Reliability means training sample predictability, not calibrated confidence or OOF neural teacher accuracy.',
        '- D: C plus high-reliability-first curriculum, 35% to 100% in first half of epochs.',
        '- D has the same gradient-step budget but fewer early sample exposures; its effect includes both ordering and exposure.',
        '- Fixed settings; no early stopping, tuning or selection using held-out lakes. Five common seeds.',
        '- Seeds are optimization repetitions, not five independent datasets; six lakes limit inference.',
        '- Climate descriptors are correlated. No 28-independent-target or causal interpretation.',
        '- Existing feature cache includes other splits; only training rows enter this experiment. No test image opened.',
        '', '## Score interpretation',
        '- MSE averages squared residuals after standardizing each descriptor on that outer training fold.',
        '- Pooled-month and equal-lake raw standardized MSE are in 14_summary.csv.',
        '- Figure bars average per-lake ratios to the climate mean, so differ from pooled percentage change.',
        '- Figure 2 uses outcome-stratified examples, not a random or representative sample.',
        '- Within each selected group, prefer >=80% nonwhite/nonblack image coverage, then lowest reported cloud; fallback is maximum coverage. Coverage is a display heuristic, not a water mask.',
        '- RGB-derived heatmaps are pseudo-targets without physical concentration units; no HAB/segmentation claim.',
        '', '## Artifacts',
        '- Exactly two figure designs, each exported as 300-dpi PNG and vector-text PDF.',
        '- 14_predictions.csv: per-target native predictions/truth plus group errors for every seed.',
        '- 14_fold_audit.json, 14_reliability.csv, 14_run.json and checkpoints provide the audit trail.',
        '', '## Model scores (seed-averaged errors)', '',pd.read_csv(out/'14_summary.csv').to_string(index=False)]
    (out/'13_checkin_visuals_summary.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report[:4]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--output',type=Path)
    a=p.parse_args();out=a.output or a.repo_root/'d3motr1x/results/checkin_shared_z'
    figures(a.repo_root,out)
