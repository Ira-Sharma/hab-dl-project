#!/usr/bin/env python3
"""Experiment 04: design a group-respecting, metadata-based curriculum candidate.

Read-only source datasets. Creates schedules and plots, NOT training results.
Training images are ranked at lake-month group level by reported scene cloud cover.
Validation/test lakes are never assigned training stages
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'd3motr1x' / 'results'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',type=Path,default=OUT/'01_multimodal_manifest.csv')
    ap.add_argument('--splits',type=Path,default=OUT/'02_lake_split_manifest.csv')
    ap.add_argument('--output',type=Path,default=OUT)
    a=ap.parse_args(); out=a.output;plots=out/'plots';plots.mkdir(parents=True,exist_ok=True)
    master=pd.read_csv(a.manifest)
    split=pd.read_csv(a.splits)
    if split.sample_id.duplicated().any(): raise ValueError('Duplicate IDs in split manifest')
    if master.sample_id.duplicated().any(): raise ValueError('Duplicate IDs in master manifest')
    d=master.merge(split[['sample_id','split']],on='sample_id',how='left',validate='one_to_one')
    d=d[d.climate_join_status.eq('complete_28')].copy()
    if d['split'].isna().any(): raise ValueError('Missing split assignment for aligned images')
    if d.groupby('site')['split'].nunique().gt(1).any(): raise ValueError('A lake occurs across splits; lake isolation broken')
    train=d[d.split.eq('train')].copy()
    if train.empty:raise ValueError('No training data')
    if train.cloud_cover_pct.isna().any():raise ValueError('Training rows have missing cloud metadata')
    keys=['site','year','month']
    gp=(train.groupby(keys,as_index=False).agg(
        images=('sample_id','size'),
        median_reported_cloud_pct=('cloud_cover_pct','median'),
        distinct_cloud_values=('cloud_cover_pct','nunique'),
        share_verified_stac=('cloud_cover_provenance', lambda x: float(x.eq('verified_stac_catalog_scene_property').mean()))
    ))
    # Group by lake, then order month groups by declared cloud estimate with deterministic ties.
    gp=gp.sort_values(['site','median_reported_cloud_pct','year','month']).copy()
    gp['rank_within_lake']=gp.groupby('site').cumcount()+1
    n=gp.groupby('site')['site'].transform('size')
    frac=(gp['rank_within_lake']-1)/n
    gp['stage']=np.select([frac < 1/3,frac < 2/3],[1,2],default=3)
    gp['group_id']=gp.site.astype(str)+'|'+gp.year.astype(int).astype(str)+'|'+gp.month.astype(int).astype(str).str.zfill(2)
    train['group_id']=train.site.astype(str)+'|'+train.year.astype(int).astype(str)+'|'+train.month.astype(int).astype(str).str.zfill(2)
    train=train.merge(gp[['group_id','stage','median_reported_cloud_pct']],on='group_id',how='left',validate='many_to_one')
    if train['stage'].isna().any():raise ValueError('Some training rows lack a stage')
    if train.groupby('group_id').stage.nunique().gt(1).any():raise ValueError('Training group assigned to >1 stage')
    final=d[['sample_id','site','year','month','split','cloud_cover_pct','cloud_cover_provenance','rgb_path','heatmap_path']].copy()
    final=final.merge(train[['sample_id','group_id','stage']],on='sample_id',how='left',validate='one_to_one')
    final['stage_label']=final['stage'].map({1.0:'A: low reported cloud',2.0:'B: intermediate',3.0:'C: high reported cloud'}).fillna('evaluation_only')
    final.to_csv(out/'04_proposed_curriculum_manifest.csv',index=False)
    gp.to_csv(out/'04_training_lake_month_stages.csv',index=False)
    
    tab=pd.crosstab(gp.site,gp.stage).reindex(columns=[1,2,3],fill_value=0)
    ax=tab.plot(kind='bar',stacked=True,figsize=(8,4.5))
    ax.set_title('Candidate curriculum: training lake-month groups by stage')
    ax.set_xlabel('Training lake');ax.set_ylabel('Lake-month groups')
    ax.legend(['A: lower cloud','B: intermediate','C: higher cloud'])
    plt.xticks(rotation=30,ha='right');plt.tight_layout()
    plt.savefig(plots/'04_curriculum_groups.png',dpi=175);plt.close()
    
    # Plot cumulative unique scene exposure across stages (not a validation score).
    uniq=train.groupby('stage').agg(image_rows=('sample_id','size'),
                                   lake_months=('group_id','nunique'),
                                   median_cloud=('cloud_cover_pct','median')).reindex([1,2,3])
    cum_images=uniq.image_rows.cumsum()
    fig,ax=plt.subplots(figsize=(7.2,4.4))
    ax.step([0,1,2,3],[0,*cum_images.values],where='post',marker='o')
    ax.set_xticks([0,1,2,3],['Start','A','B','C']);ax.set_ylim(bottom=0)
    ax.set_title('Proposed training exposure schedule (not trained)')
    ax.set_ylabel('Cumulative eligible training images')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(plots/'04_curriculum_exposure.png',dpi=175);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.2,4.4))
    dat=[train.loc[train.stage.eq(s),'cloud_cover_pct'].to_numpy() for s in [1,2,3]]
    ax.boxplot(dat,showfliers=False)
    ax.set_title('Reported cloud percentage by candidate curriculum stage')
    ax.set_ylabel('Cloud cover (%)');ax.set_xlabel('Group-ranked training stage')
    fig.tight_layout();fig.savefig(plots/'04_curriculum_cloud.png',dpi=175);plt.close(fig)
    
    with (out/'04_curriculum_readiness.md').open('w',encoding='utf-8') as f:
        f.write('# d3motr1x / 04 — Group-respecting curriculum prototype\n\n')
        f.write(f'- Fully aligned images: **{len(d):,}**\n')
        f.write(f'- Train: **{len(train):,}** images, **{len(gp)}** lake-month groups, **{train.site.nunique()}** lakes\n')
        for which in ['validation','test']:
            sub=d[d.split.eq(which)]
            f.write(f'- {which.capitalize()}: **{len(sub):,}** images, **{sub.site.nunique()}** held-out lakes\n')
        f.write('- Stage A/B/C: first, second and final approximate thirds of **training lake-month groups within each lake**, sorted by reported median cloud cover.\n')
        f.write('- **No models trained**. This is a difficulty-proxy and coverage diagnostic, not evidence of curriculum improvement.\n')
        f.write('- No image/scene from validation or test enters the training schedule.\n')
        f.write('- Reported cloud percentage is scene metadata, not a measured pixelwise cloud mask or biological difficulty.\n\n')
        f.write('## Stage counts (training)\n\n| Stage | Images | Independent lake-months | Median reported cloud (%) |\n|---|---:|---:|---:|\n')
        for s,r in uniq.iterrows():
            f.write(f'| {s} | {int(r.image_rows)} | {int(r.lake_months)} | {r.median_cloud:.2f} |\n')
        f.write('\n## Necessary controlled training comparisons\n')
        f.write('1. Random-order baseline with identical examples, epochs and augmentation.\n')
        f.write('2. Easy-to-hard curriculum; hard-to-easy reverse-order control.\n')
        f.write('3. Shared/private/discordant modality schedule ONLY after a task with credible labels exists.\n')
        f.write('4. Compare unseen-lake performance and failure cases with independent reference targets.\n')
    print('Aligned:',len(d),'Train:',len(train),'Train groups:',len(gp))
    print('Stage images:',uniq.image_rows.to_dict())
    print('Report:',out/'04_curriculum_readiness.md')

if __name__=='__main__':main()

