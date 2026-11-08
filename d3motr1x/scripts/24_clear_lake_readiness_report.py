from pathlib import Path
import json,argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description='Summarize the Clear Lake audit and readiness decision.')
p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results')
a=p.parse_args()
out=a.output
d=pd.read_csv(out/'23_field_pixel_candidates.csv')
q=pd.read_csv(out/'23_scene_quality.csv')
p=d[d['ResultAnalyticalMethod/MethodIdentifier'].eq('Probe_C')]
w=p[p.water_pixel].copy()
unique=w.drop_duplicates(['image_date','MonitoringLocationIdentifier'])
train=unique[unique.year.le(2023)];val=unique[unique.year.eq(2024)]
gate={'status':'NOT_READY_FOR_PLANNED_MODEL_COMPARISON',
 'reason':'Fewer than 30 training station-date observations; minimum recorded before audit. Probe calibration/depth and independent water geometry also unresolved.',
 'training_raw_records':int(w.year.le(2023).sum()),'training_unique_station_dates':len(train),'training_dates':train.image_date.nunique(),'training_stations':train.MonitoringLocationIdentifier.nunique(),
 'validation_raw_records':int(w.year.eq(2024).sum()),'validation_unique_station_dates':len(val),'validation_dates':val.image_date.nunique(),'validation_stations':val.MonitoringLocationIdentifier.nunique(),
 'replicate_rows_beyond_unique_station_dates':len(w)-len(unique),
 'models_fitted':0,'validation_scores_computed':0,'reserved_2025_pixels_opened':0}
(out/'24_readiness_decision.json').write_text(json.dumps(gate,indent=2,default=int))
duplicates=w[w.duplicated(['image_date','MonitoringLocationIdentifier'],False)].sort_values(['image_date','MonitoringLocationIdentifier','gap_hours'])
duplicates.to_csv(out/'24_repeated_station_date_records.csv',index=False)
counts=pd.DataFrame({
 'Time + unit screen':p.groupby('year').size(),
 'Containing pixel passes water screen':w.groupby('year').size(),
 'Entire 3×3 patch passes water screen':p[p.strict_3x3_water].groupby('year').size()}).fillna(0)
counts.to_csv(out/'24_counts_by_year.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,(ax,tableax)=plt.subplots(1,2,figsize=(14,7),gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.07,right=.97,top=.73,bottom=.26,wspace=.28)
colors=['#A5B6BF','#238992','#DAA14E'];x=np.arange(4)
for j,(name,color) in enumerate(zip(counts.columns,colors)):
 bars=ax.bar(x+(j-1)*.24,counts[name],width=.24,color=color,label=name)
 ax.bar_label(bars,padding=3,fontsize=10)
ax.set_xticks(x,['2021','2022','2023','2024'])
ax.set_ylabel('Field records (includes repeated station/date records)')
ax.set_ylim(0,counts.to_numpy().max()*1.2);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax.set_title('A   Quality screens reduce usable matches',loc='left',fontsize=14,weight='bold',pad=20)
tableax.axis('off');tableax.set_title('B   Remaining reference evidence',loc='left',fontsize=14,weight='bold',pad=20)
cells=[['Development period','Train: 2021–2023','Validation: 2024'],['Raw water-screened records',str(gate['training_raw_records']),str(gate['validation_raw_records'])],['Unique station/date pairs',str(len(train)),str(len(val))],['Independent image dates',str(train.image_date.nunique()),str(val.image_date.nunique())]]
t=tableax.table(cellText=cells,cellLoc='left',bbox=[0,.22,1,.76],colWidths=[.52,.24,.24]);t.auto_set_font_size(False);t.set_fontsize(10)
for (r,c),cell in t.get_celld().items():
 cell.set_edgecolor('white');cell.set_facecolor('#E7F1F2' if r==0 else '#F2F5F6' if r%2 else 'white')
 if r==0:cell.get_text().set_weight('bold')
tableax.text(0,.04,'2025: 12 images reserved and unopened.\nNo chlorophyll model or validation score fitted.',transform=tableax.transAxes,fontsize=11,color='#526675')
fig.suptitle('Clear Lake: spectral data checked, field evidence still limited',x=.07,y=.96,ha='left',fontsize=21,weight='bold',color='#15373F')
fig.text(.07,.87,'48 development GeoTIFFs passed grid/readability checks. One measurement method, ±24 h matching, no station relocation.',fontsize=11,color='#526675')
handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.145),ncol=1,frameon=False,fontsize=10)
fig.text(.07,.075,'SCL water is a screening layer, not independent ground truth. Probe calibration, sample depth and station precision remain unresolved.',fontsize=10,color='#526675')
fig.text(.07,.035,'Counts describe data readiness, not bloom-detection accuracy. Within-lake temporal protocol; no unseen-lake performance claim.',fontsize=10,color='#526675')
fig.savefig(out/'24_clear_lake_readiness.png',dpi=300);fig.savefig(out/'24_clear_lake_readiness.pdf');plt.close(fig)
report=f'''# Clear Lake spectral audit and modelling decision

8 November 2026

## Objective

Assess the user-provided complete spectral ZIP and begin a defensible field-chlorophyll study before more complex modelling. This is a separate within-lake temporal track, not an evaluation of the original cross-lake test.

## What changed

The full local ZIP makes all 60 spectral acquisitions available. Its size and the three inspected reference-table hashes match the shared package used for the earlier one-image pilot. It is a complete local copy of that collection, not evidence of a newly reprocessed cloud-free product. Unlike the old RGB thumbnails, it supplies actual spectral bands and georeferencing.

## Audit results

- 60 TIFFs and 60 acquisition dates recorded in the archive/context inventory.
- Opened and CRC-checked every 2021–2024 image: 48 arrays, all 1,167 × 955 × 9 on the same 20 m EPSG:32610 grid.
- The supplied documented band layout is B2, B3, B4, B5, B6, B7, B8, B11 and SCL. Header structure does not independently establish sensor calibration or band semantics.
- The 12 images from 2025 remain unopened. No 2025 targets entered fitting or scoring. Previous full-period proxy exploration/availability inspection means the year cannot be called a pristine test without disclosure.
- 44/48 development rectangles contain at least some SCL cloud/shadow classes (3, 8, 9, 10). The mean flagged fraction across valid rectangle pixels is {q.flagged_cloud_shadow_fraction.mean():.4%}; the maximum is {q.flagged_cloud_shadow_fraction.max():.2%}. This is not cloud fraction over an independent lake polygon. Tiny fractions can be negligible; SCL can misclassify. It does not establish that all retained water pixels are contaminated or that quality selection failed.
- Stitching tiles within an acquisition improves coverage; it does not itself establish removal of clouds or shadows. Individual matching pixels still require masks.

## Reference matching

Before fitting any model, recorded a protocol requiring positive finite ug/L chlorophyll without detection notes, known sampling UTC, ±24 h matching, reported coordinates inside the rectangle, and a containing SCL-water pixel with finite bands and positive red/red-edge reflectance. No station was moved to a better-looking pixel. A wholly valid SCL-water 3×3 patch was assessed as a stricter screen, not selected for model performance.

- 178 development records pass initial time/unit/coordinate checks.
- 68 pass the containing-water-pixel screen across methods.
- Limiting to Probe_C yields 60 raw records. Eight additional water-screened records have method identifier 00050 and were not pooled without method validation.
- 11 rows exceed one record per station/date. They may be repeat measurements or separate sampling times; they are not automatically independent training labels. No concentration pooling was approved.

| Protocol partition | Raw Probe_C water-screened records | Unique station/date pairs | Image dates |
|---|---:|---:|---:|
| Train 2021–2023 | {gate['training_raw_records']} | {len(train)} | {train.image_date.nunique()} |
| Validation 2024 | {gate['validation_raw_records']} | {len(val)} | {val.image_date.nunique()} |

Only one training date in 2023 has Probe_C water-screened records. Effective temporal diversity is limited. Station/date uniqueness does not prove independent measurement, accurate location, known depth or calibration.

## Modelling decision

The pre-audit feasibility gate required at least 30 training observations over 12 acquisition dates, plus 10 validation observations over four dates. The training observation count fails, even before unresolved depth/calibration and independent-water-geometry checks. Do not loosen the gate after seeing the counts to obtain a positive-looking score. The thresholds are pragmatic, not a universal sample-size rule or power analysis.

**No model was trained, no validation score computed, and no bloom-detection result claimed.** The planned next comparison remains date-balanced training mean, NDCI ridge, spectral ridge and spectral-plus-antecedent-weather ridge. Targets would be log1p probe chlorophyll; settings would be selected inside training years, not on 2024 outcomes. The stored ZIP alone does not validate probe measurements as laboratory assays or provide whole-lake biological masks.

## Targeted next step

1. Retrieve or review original station positions, water geometry, sampling depth and method/calibration records. Resolve repeated records by sample identity and timing rather than averaging indiscriminately.
2. Improve independent field coverage in the development years. The present collection selects only one image per month. Additional acceptable acquisitions near real sampling dates are a targeted route to more collocations; they must follow one fixed screening protocol and remain grouped by acquisition.
3. Rebuild the inclusion manifest, then reassess the recorded readiness gate. Do not use more image patches to inflate the count of field observations.
4. Once ready, run the simple chlorophyll baselines first. Add shared/private learning, climate distillation and curriculum as controlled comparisons only after this foundation is defensible. GAN remains deferred.

## Artifacts

scripts/23_clear_lake_development_audit.py and scripts/24_clear_lake_readiness_report.py reproduce this work. results/23_protocol.json records the pre-audit decisions; results/23_scene_quality.csv and results/23_field_pixel_candidates.csv contain observed checks. results/24_readiness_decision.json records the gate. results/24_repeated_station_date_records.csv preserves repeated samples for adjudication. results/24_clear_lake_readiness.png and .pdf communicate counts without suggesting predictive improvement. Source ZIP and reference files were not changed.
'''
(out/'24_Clear_Lake_Audit_and_Decision.md').write_text(report,encoding='utf-8')
print(json.dumps(gate,indent=2,default=int))
