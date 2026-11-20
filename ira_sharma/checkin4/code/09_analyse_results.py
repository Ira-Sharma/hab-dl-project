"""Rebuild validation selections and descriptive summaries without combining execution series."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
LAKES=['clear_lake','dianchi_lake','northern_lake_okeechobee','northern_taihu','western_lake_erie']
METHODS=['Baseline','H2','H3']

def complete_blocks(frame):
    keys=['split','condition','lake','seed']
    if frame.duplicated(keys+['method']).any():raise ValueError('Duplicate run identities')
    good=frame.groupby(keys).method.agg(lambda s:set(s)==set(METHODS))
    good=good[good].reset_index()[keys]
    return frame.merge(good,on=keys,validate='many_to_one')

def main():
    out=ROOT/'results/recomputed';out.mkdir(exist_ok=True,parents=True)
    loss=pd.read_csv(ROOT/'results/selected/loss_ablation_all_values.csv')
    chosen=loss.sort_values(['val_macro_f1','loss_family'],ascending=[False,True]).groupby(['split','method'],sort=False).head(1)
    chosen.to_csv(out/'chosen_loss_families.csv',index=False)
    weight=pd.read_csv(ROOT/'results/selected/weight_ablation_all_values.csv')
    rows=[]
    for split,g in weight.groupby('split'):
        for method in ['H2','H3']:
            candidates=g[g.method.isin([method,'Baseline'])].sort_values(['val_macro_f1','lambda'],ascending=[False,True])
            r=candidates.iloc[0].to_dict();r['selected_for']=method;rows.append(r)
    pd.DataFrame(rows).to_csv(out/'chosen_weights.csv',index=False)
    means=[];pairs=[]
    for series,file in [('confirmation','confirmation_runs_480.csv'),('repeat_execution','main_runs_255.csv')]:
        f=pd.read_csv(ROOT/'results'/series/file)
        if 'cutoff_rule' in f:f=f[f.cutoff_rule.eq('fixed_0.50')]
        f=complete_blocks(f)
        for (split,condition),g in f.groupby(['split','condition']):
            # Equal lake weight; seeds average within each lake first.
            lake=g.groupby(['lake','method'])[['macro_f1','bloom_iou']].mean().reset_index()
            for method,h in lake.groupby('method'):
                means.append(dict(series=series,split=split,condition=condition,method=method,lakes=h.lake.nunique(),seeds=g.seed.nunique(),macro_f1=h.macro_f1.mean(),bloom_iou=h.bloom_iou.mean()))
            base=g[g.method.eq('Baseline')][['lake','seed','macro_f1','bloom_iou']]
            matched=g[g.method.ne('Baseline')].merge(base,on=['lake','seed'],suffixes=('','_baseline'),validate='many_to_one')
            for _,r in matched.iterrows():pairs.append(dict(series=series,split=split,condition=condition,lake=r.lake,seed=int(r.seed),method=r.method,delta_f1_pp=100*(r.macro_f1-r.macro_f1_baseline),delta_iou_pp=100*(r.bloom_iou-r.bloom_iou_baseline)))
    pd.DataFrame(means).to_csv(out/'equal_lake_means.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'paired_effects.csv',index=False)
    print('Rebuilt validation selections and separately aggregated execution-series summaries.')
if __name__=='__main__':main()
