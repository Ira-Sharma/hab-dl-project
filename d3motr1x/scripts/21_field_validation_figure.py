"""One presentation figure: observed field-to-pixel screening, not model accuracy."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path('D:/Algal Bloom')
OUT=ROOT/'d3motr1x/results'
image=ROOT/'ira_sharma/clear_lake/data/field_validation_pilot/preview/ClearLake_S2_20220711_90e7939b.tif'
d=pd.read_csv(OUT/'19_field_pixel_pilot.csv')
summary=json.loads((OUT/'18_field_screen_summary.json').read_text())
assert len(d)==10 and d.valid_water_pixel.sum()==3 and d.image_date.nunique()==1
with tifffile.TiffFile(image) as t:
 a=t.asarray()
 if a.shape[0]==9:a=np.moveaxis(a,0,-1)
 assert a.shape==(1167,955,9)
rgb=a[:,:,[2,1,0]].astype(float)
valid=np.isfinite(rgb).all(2)&(rgb!=-9999).all(2)
lo=np.percentile(rgb[valid],2,axis=0);hi=np.percentile(rgb[valid],98,axis=0)
rgb=np.clip((rgb-lo)/(hi-lo),0,1)**.8
rgb[~valid]=[.93,.95,.96]
navy='#15334A';teal='#007F86';amber='#C56D21';gray='#526775'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':navy,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(16,9),facecolor='white')
fig.text(.055,.945,'Connecting satellite observations to field measurements',fontsize=24,weight='bold')
fig.text(.055,.897,'New contribution: a reproducible check of measurement units, timing and sampling-location pixels',fontsize=14,color=gray)
ax=fig.add_axes([.045,.19,.405,.625]);ax.imshow(rgb,interpolation='nearest')
for passed,color,marker in [(False,amber,'X'),(True,teal,'o')]:
 s=d[d.valid_water_pixel.eq(passed)]
 ax.scatter(s.pixel_col,s.pixel_row,s=120,c=color,marker=marker,edgecolors='white',linewidths=1.7,zorder=4)
ax.set_xticks([]);ax.set_yticks([])
ax.set_title('Clear Lake · 11 July 2022',loc='left',fontsize=16,weight='bold',pad=12)
ax.set_xlabel('Sentinel-2 RGB · 20 m grid · display contrast stretched',fontsize=10,color=gray,labelpad=10)
for sp in ax.spines.values():sp.set_visible(False)
handles=[Line2D([],[],marker='o',linestyle='',markerfacecolor=teal,markeredgecolor='white',markersize=10,label='Passes initial water-pixel screen'),
 Line2D([],[],marker='X',linestyle='',markerfacecolor=amber,markeredgecolor='white',markersize=10,label='Non-water classification; review needed')]
ax.legend(handles=handles,loc='lower left',fontsize=9,facecolor='white',framealpha=.95,borderpad=.8)

fig.text(.49,.795,'A date match is only the first check',fontsize=19,weight='bold')
fig.text(.49,.75,'Pilot date selected by match availability in the development years.',fontsize=11,color=gray)
for x,n,label,c in [(.49,'10','candidate station matches',navy),(.66,'3','water-screened pixels',teal),(.83,'7','locations needing review',amber)]:
 fig.text(x,.64,n,fontsize=42,weight='bold',color=c)
 fig.text(x,.602,label,fontsize=10,color=gray)
fig.text(.49,.545,'All 10 samples were within 4.3 hours of the acquisition.',fontsize=12)
fig.text(.49,.507,'Only 3 had SCL-water classification and valid positive red/red-edge values.',fontsize=10.5,color=gray)
fig.text(.49,.441,'The three provisional water-pixel pairs',fontsize=15,weight='bold')
ta=fig.add_axes([.49,.245,.455,.165]);ta.axis('off')
water=d[d.valid_water_pixel].copy()
cells=[[r.MonitoringLocationIdentifier.replace('CA_BVR-',''),f'{r.mass_concentration_ug_L_if_convertible:.2f}',f'{r.ndci_at_station:.3f}'] for r in water.itertuples()]
table=ta.table(cellText=cells,colLabels=['Station','Reported chlorophyll (µg/L)','Pixel NDCI'],cellLoc='left',colLoc='left',bbox=[0,0,1,1],colWidths=[.22,.52,.26])
table.auto_set_font_size(False);table.set_fontsize(11)
for (r,c),cell in table.get_celld().items():
 cell.set_edgecolor('white');cell.set_facecolor('#EAF3F4' if r==0 else '#F4F7F9' if r%2 else 'white')
 cell.get_text().set_color(navy)
 if r==0:cell.get_text().set_weight('bold')
fig.text(.49,.205,'Probe-reported concentrations; calibration and sampling depth remain to be checked.',fontsize=10,color=gray)
fig.text(.055,.12,f'Wider availability: {summary["screens"]["24h"]["rows"]} screened records across {summary["screens"]["24h"]["image_dates"]} dates (±24 h); pixel checks completed for this date only.',fontsize=12,weight='bold')
fig.text(.055,.075,'Screening progress, not bloom-detection accuracy: three provisional pairs on one date do not establish prediction performance.',fontsize=11,color=gray)
fig.text(.055,.043,'SCL = satellite scene classification. Independent water geometry, station precision, measurement method and depth still require validation.',fontsize=10,color=gray)
base=OUT/'21_field_validation_progress'
fig.savefig(base.with_suffix('.png'),dpi=300,facecolor='white')
fig.savefig(base.with_suffix('.pdf'),facecolor='white')
plt.close(fig)
print(base)
