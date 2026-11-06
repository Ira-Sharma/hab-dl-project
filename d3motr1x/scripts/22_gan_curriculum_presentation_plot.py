"""Presentation rendering of saved Experiment 12 predictions. No model training."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

OUT=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(OUT/'12_lolo_predictions_resnet18.csv')
methods=['ridge','residual','gaussian','gan','gan_curriculum']
labels=['Ridge\nreference','Residual\nstudent','Gaussian\nsamples','GAN\nsamples','GAN +\ncurriculum']
lake=d.groupby('lake')[[f'se_{m}' for m in methods]].mean()
assert len(lake)==6 and d.group_id.nunique()==71 and d.group_id.is_unique
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':15,'axes.titleweight':'bold',
 'axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white'})
fig,(a,b)=plt.subplots(1,2,figsize=(15.6,7.6),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.065,right=.98,top=.76,bottom=.27,wspace=.25)
palette=['#2878A0','#E09B2D','#37977C','#B34E62','#8A6CB2','#7E6A57']
xs=np.arange(5)
for (name,row),color in zip(lake.iterrows(),palette):
 a.plot(xs,[np.sqrt(row[f'se_{m}']) for m in methods],marker='o',ms=7,lw=2,color=color,label=name.title())
a.set_title('A   Prediction error by held-out lake',loc='left',pad=17)
a.set_ylabel('Temperature RMSE (°C)\nlower is better')
a.set_xticks(xs,labels,fontsize=11);a.grid(axis='y',alpha=.15)
for j,m in enumerate(methods):
 delta=(lake[f'se_{m}']-lake.se_ridge).to_numpy()
 b.scatter(j+np.linspace(-.13,.13,6),delta,c=palette,s=52,edgecolors='white',linewidth=.6,zorder=3)
 b.plot([j-.24,j+.24],[np.median(delta)]*2,color='#263D4A',lw=2.4,zorder=4)
b.axhline(0,color='#526675',ls='--',lw=1.1)
b.set_title('B   Change relative to ridge',loc='left',pad=17)
b.set_ylabel('Temperature MSE difference from ridge (°C²)\nbelow zero is better')
b.set_xticks(xs,labels,fontsize=11);b.grid(axis='y',alpha=.15)
fig.suptitle('Latent augmentation and curriculum',x=.065,y=.96,ha='left',fontsize=24,weight='bold',color='#15373F')
fig.text(.065,.885,'Monthly temperature prediction across six held-out training lakes, using 71 lake-month groups.',fontsize=13,color='#526675')
handles,labs=a.get_legend_handles_labels()
fig.legend(handles,labs,loc='lower center',bbox_to_anchor=(.52,.135),ncol=6,frameon=False,fontsize=11,title='Held-out lake (same colours in both panels)',title_fontsize=11)
fig.text(.065,.10,'Samples are generated image-feature vectors. Panel B: dots show lakes; dark marks show their median difference.',fontsize=11,color='#526675')
fig.text(.065,.045,'Preliminary climate-surrogate experiment. Scene and weather provenance issues remain unresolved. No bloom-detection performance is evaluated.',fontsize=11,color='#526675')
base=OUT/'22_gan_curriculum_presentation'
fig.savefig(base.with_suffix('.png'),dpi=300,facecolor='white')
fig.savefig(base.with_suffix('.pdf'),facecolor='white')
plt.close(fig)
print(base)
