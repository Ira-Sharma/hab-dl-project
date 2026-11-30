"""Regenerate formal reporting plots from the supplied tables. No model inference."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];OUT=R/'figures/recomputed';OUT.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
COL={'Baseline':'#526174','H2':'#287CB9','H3':'#D77E35'}
NAMES={'per_lake':'Per-lake','yearwise':'Yearwise','leave_one_lake_out':'LOLO'}
L=['clear_lake','dianchi_lake','northern_lake_okeechobee','northern_taihu','western_lake_erie'];LN=['Clear Lake','Dianchi','N. Okeechobee','N. Taihu','Western Erie']
def save(fig,name):
 fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
for fname,kind in [('loss_ablation_all_values.csv','Loss'),('weight_ablation_all_values.csv','Weight')]:
 d=pd.read_csv(R/'results/selected'/fname)
 for sp,g in d.groupby('split'):
  labels=[f"{r.method} / {r.loss_family}" if kind=='Loss' else f"{r.method} / λ={r['lambda']:g}" for _,r in g.iterrows()]
  base=g[g.method.eq('Baseline')]
  if kind=='Loss':base=base[base.loss_family.eq('BCE+Dice')]
  vals=100*(g.macro_f1-float(base.iloc[0].macro_f1))
  fig,ax=plt.subplots(figsize=(10,6));ax.barh(range(len(g)),vals,color=[COL[m] for m in g.method]);ax.set_yticks(range(len(g)),labels);ax.invert_yaxis();ax.axvline(0,color='black',lw=1);ax.set_xlabel('Test macro-F1 change from shared reference (pp)');ax.set_title(f'{kind} ablation: {NAMES[sp]}')
  for i,v in enumerate(vals):ax.annotate(f'{v:+.2f}',(v,i),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center')
  ax.margins(x=.2);save(fig,f'{kind.lower()}_{sp}')
p=pd.read_csv(R/'results/recomputed/paired_effects.csv');p=p[p.condition.eq('sparse0.001')]
for (series,sp),g in p.groupby(['series','split']):
 fig,axes=plt.subplots(1,2,figsize=(13,4))
 for ax,metric,label in zip(axes,['delta_f1_pp','delta_iou_pp'],['Macro-F1 change (pp)','Bloom IoU change (pp)']):
  for j,m in enumerate(['H2','H3']):
   means=g[g.method.eq(m)].groupby('lake')[metric].mean().reindex(L)
   bars=ax.bar(np.arange(5)+(j-.5)*.32,means,.31,label=m,color=COL[m])
   for bar,v in zip(bars,means):ax.annotate(f'{v:+.1f}',(bar.get_x()+bar.get_width()/2,v),xytext=(0,3 if v>=0 else -3),textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
  ax.axhline(0,color='black',lw=1);ax.set_xticks(range(5),LN,rotation=15);ax.set_title(label);ax.margins(y=.25)
 axes[1].legend();fig.suptitle(f"{NAMES[sp]}: 0.1% training labels, {series.replace('_',' ')}");save(fig,f'sparse_{series}_{sp}')
d=pd.read_csv(R/'results/confirmation/epochs_curves.csv');d=d[d.state.eq('best_so_far')&d.scene_set.eq('test')]
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,sp in zip(axes,['leave_one_lake_out','per_lake','yearwise']):
 for m in ['Baseline','H2','H3']:
  g=d[d.split.eq(sp)&d.arm.eq(m)].sort_values('epoch');ax.plot(g.epoch,g.value,label=m,color=COL[m]);ax.fill_between(g.epoch,g.ci_lo,g.ci_hi,color=COL[m],alpha=.12)
 ax.set_title(NAMES[sp]);ax.set_xlabel('Training epochs');ax.set_ylabel('Test macro-F1')
axes[-1].legend();save(fig,'training_length')
print('Regenerated loss, weight, sparse-label and training-length figures.')
