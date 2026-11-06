"""Read-only data readiness checks; no training, downloads, or test-image access."""
from pathlib import Path
import hashlib,json,platform
import numpy as np
import pandas as pd
from PIL import Image

root=Path('D:/Algal Bloom')
out=root/'d3motr1x/results'
master=pd.read_csv(out/'01_multimodal_manifest.csv',low_memory=False)
split=pd.read_csv(out/'02_lake_split_manifest.csv')
issues=pd.read_csv(out/'01_alignment_issues.csv')
print('Issue columns:',issues.columns.tolist(),flush=True)
train=split[split.split.eq('train')].merge(master.drop(columns=['rgb_path','heatmap_path','site','year','month']),on='sample_id',validate='one_to_one')
findings={'scope':'Local files only. All-split metadata checked; source image bytes read ONLY for official training IDs. No validation/test performance computed. No network or training.',
 'python':platform.python_version(),'manifest_rows':len(master),'split_rows':len(split),
 'duplicate_manifest_ids':int(master.sample_id.duplicated().sum()),
 'duplicate_split_ids':int(split.sample_id.duplicated().sum()),
 'sites_crossing_splits':int((split.groupby('site').split.nunique()>1).sum()),
 'groups_crossing_splits':int((split.groupby('group_id').split.nunique()>1).sum()),
 'split_sizes':split.groupby('split').agg(images=('sample_id','size'),groups=('group_id','nunique'),lakes=('site','nunique')).to_dict('index'),
 'train_site_provenance':train.site_provenance.value_counts().to_dict()}
kind=next(c for c in ['issue_type','issue','type'] if c in issues)
findings['issue_counts']=issues[kind].value_counts().to_dict()
flagged=set(issues.loc[issues[kind].eq('location_conflict'),'sample_id'])
findings['location_conflict_unique_images']=len(flagged)
findings['train_location_conflicts']=int(train.sample_id.isin(flagged).sum())
findings['train_conflict_groups']=int(train.loc[train.sample_id.isin(flagged),'group_id'].nunique())
cols=[c for c in master if c.startswith('climate_') and c.endswith(('_mean','_std_dev','_median','_sextile_1','_sextile_2','_sextile_4','_sextile_5'))]
y=train[cols].to_numpy(float)
findings['climate_target_count']=len(cols)
findings['train_nonfinite_climate_values']=int((~np.isfinite(y)).sum())
findings['groups_with_inconsistent_climate']=int((train.groupby('group_id')[cols].nunique().max(axis=1)>1).sum())
rows=[]
for row in train.itertuples(index=False):
    path=root/row.rgb_path
    r={'sample_id':row.sample_id,'group_id':row.group_id,'site':row.site,'location_conflict':row.sample_id in flagged}
    try:
        raw=path.read_bytes();r['sha256']=hashlib.sha256(raw).hexdigest()
        with Image.open(path) as im:
            im.load();r['width'],r['height']=im.size
            a=np.asarray(im.convert('RGB').resize((64,64)))
        r['valid_fraction']=float((~((a>=245).all(2)|(a<=5).all(2))).mean())
        r['status']='ok'
    except Exception as e:r['status']=type(e).__name__
    rows.append(r)
images=pd.DataFrame(rows);images.to_csv(out/'16_training_image_audit.csv',index=False)
findings['train_image_status']=images.status.value_counts().to_dict()
findings['train_images_under_50pct_nonpadding']=int(images.valid_fraction.lt(.5).sum())
findings['train_images_under_80pct_nonpadding']=int(images.valid_fraction.lt(.8).sum())
dupes=images.dropna(subset=['sha256']).groupby('sha256').agg(count=('sample_id','size'),groups=('group_id','nunique'),sites=('site','nunique'))
findings['exact_duplicate_train_hash_groups']=int(dupes['count'].gt(1).sum())
findings['exact_duplicate_hashes_across_train_sites']=int(dupes.sites.gt(1).sum())
findings['exact_duplicate_hashes_across_train_month_groups']=int(dupes.groups.gt(1).sum())
findings['limits']=['Coverage heuristic detects near-white/black padding only, not true cloud or water quality.',
 'No cross-split image hashing: held-out source images remain unopened.',
 'Byte-unique files can still overlap spatially, be reencoded duplicates, or contain wrong site/date metadata.',
 'Metadata conflicts are provenance warnings, not proof the selected source is wrong; source scene identifiers need adjudication.']
for tag in ['resnet18','rgb_stats']:
    z=np.load(out/f'05_image_embeddings_{tag}.npz',allow_pickle=False)
    ix={s:i for i,s in enumerate(z['sample_id'].astype(str))}
    selected=z['features'][[ix[s] for s in train.sample_id]]
    findings[f'{tag}_training_feature_shape']=list(selected.shape)
    findings[f'{tag}_training_nonfinite_features']=int((~np.isfinite(selected)).sum())
source=(root/'scripts/scrape_era5_climate.py').read_text(encoding='utf-8-sig')
findings['legacy_climate_explicit_model_parameter']='models=' in source or 'model=' in source
findings['legacy_surface_pressure_renamed_sea_level']="'surface_pressure': 'sea_level_pressure'" in source
data=root/'ira_sharma/clear_lake/data'
findings['ira_expected_data_directory_exists']=data.exists()
findings['ira_local_tiff_count']=len(list((root/'ira_sharma').rglob('*.tif')))+len(list((root/'ira_sharma').rglob('*.tiff')))
findings['input_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'01_multimodal_manifest.csv',out/'02_lake_split_manifest.csv',out/'01_alignment_issues.csv',root/'ira_sharma/reports/clear_lake_preliminary_2026-11-06.md']}
(out/'16_data_readiness_audit.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in findings.items() if k!='input_hashes'},indent=2),flush=True)
