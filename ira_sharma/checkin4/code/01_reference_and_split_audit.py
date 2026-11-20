"""Audit the frozen full-scene splits and optionally verify raster mask counts."""
import argparse,os,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root');p.add_argument('--verify-rasters',action='store_true');a=p.parse_args();counts=[]
 for f in sorted((ROOT/'manifests').rglob('scene_split.csv')):
  d=pd.read_csv(f);assert not d.filename.duplicated().any(),f
  assert set(d.split)=={'train','validation','test'},f
  split,lake=f.parent.parent.name,f.parent.name
  if split=='yearwise':
   years=pd.to_datetime(d.date_utc).dt.year
   assert years[d.split.eq('train')].le(2023).all() and years[d.split.eq('validation')].eq(2024).all() and years[d.split.eq('test')].eq(2025).all()
  if split=='leave_one_lake_out':assert not d.loc[d.split.ne('test'),'lake'].eq(lake).any()
  counts.append({'split':split,'lake':lake,**d.split.value_counts().to_dict()})
 assert len(counts)==15
 out=ROOT/'results/recomputed';out.mkdir(parents=True,exist_ok=True);pd.DataFrame(counts).to_csv(out/'split_counts.csv',index=False);print(pd.DataFrame(counts).to_string(index=False))
 if a.verify_rasters:
  if not a.data_root:p.error('--verify-rasters requires --data-root')
  os.environ['BLOOMWATCH_DATA']=a.data_root
  from src.data import load_manifests,mask_gate
  mask_gate(load_manifests())
if __name__=='__main__':main()
