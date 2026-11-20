"""Render matched error maps from saved probabilities and the original image references."""
from pathlib import Path
import argparse,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--probability-root',required=True);p.add_argument('--output-root',default='figures/error_maps');a=p.parse_args()
os.environ['BLOOMWATCH_DATA']=a.data_root
from src.reference_masks import read_ndci
colors=['#CBD5E1','#F5F9FC','#E34D28','#7041A6','#128571'];cmap=ListedColormap(colors)
root=Path(a.probability_root);out=Path(a.output_root);out.mkdir(parents=True,exist_ok=True)
# Expected layout: <split>/<lake>/seed_1/<method>/case_probs.npz (a missing seed directory is also accepted)., identically named scene keys.
for baseline in sorted(root.rglob('Baseline/case_probs.npz')):
 split,lake=baseline.relative_to(root).parts[:2];arrays={m:np.load(baseline.parents[1]/m/'case_probs.npz') for m in ['Baseline','H2','H3']}
 keys=sorted(set.intersection(*(set(z.files) for z in arrays.values())))
 for key in keys:
  images=list((Path(a.data_root)/'images'/lake).glob(key+'.tif'))
  if len(images)!=1:raise ValueError(f'Expected exactly one raster for {key}')
  ndci,u,_=read_ndci(images[0]);y=u&(ndci>=.10);fig,axes=plt.subplots(1,4,figsize=(13,4));ref=np.zeros(u.shape,np.uint8);ref[u]=1;ref[y]=4;axes[0].imshow(ref,cmap=cmap,vmin=0,vmax=4);axes[0].set_title('NDCI reference')
  for ax,m in zip(axes[1:],arrays):
   probability=arrays[m][key];probability=probability/255 if probability.dtype==np.uint8 else probability
   pred=probability>=.5;code=np.zeros(u.shape,np.uint8);code[u&~y&~pred]=1;code[u&~y&pred]=2;code[u&y&~pred]=3;code[u&y&pred]=4;ax.imshow(code,cmap=cmap,vmin=0,vmax=4);ax.set_title(m)
  for ax in axes:ax.axis('off')
  fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,['Ignored','True negative','False positive','False negative','True positive'])],loc='center right');fig.suptitle(f'{split} / {lake} / {key}');fig.tight_layout(rect=(0,0,.86,.92));fig.savefig(out/f'{split}_{lake}_{key}.png',dpi=200,bbox_inches='tight');plt.close(fig)
