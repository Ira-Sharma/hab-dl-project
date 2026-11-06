"""Screen downloaded independent field records; no bloom labels or model fitting.
Run from repo: python d3motr1x/scripts/18_screen_field_matches.py --input PATH
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(a.input/'field_image_date_candidates.csv',low_memory=False)
d=d.loc[d.CharacteristicName.eq('Chlorophyll a')].copy()
value=pd.to_numeric(d.mass_concentration_ug_L_if_convertible,errors='coerce')
d['screen_units_ok']=d['ResultMeasure/MeasureUnitCode'].str.strip().str.lower().isin(['ug/l'])
d['screen_positive_concentration']=value.gt(0)&np.isfinite(value)
d['screen_uncensored']=d.ResultDetectionConditionText.fillna('').str.strip().eq('')
d['screen_coordinate_available']=d.station_coordinate_status.eq('available')
d['screen_inside_rectangle']=d.station_inside_export_rectangle.astype(str).str.lower().eq('true')
# Use declared fixed offsets; never infer missing time zones.
offset=d['ActivityStartTime/TimeZoneCode'].map({'PST':-8,'PDT':-7,'UTC':0,'GMT':0})
local=pd.to_datetime(d.ActivityStartDate.astype(str)+' '+d['ActivityStartTime/Time'].fillna('').astype(str),errors='coerce')
d['sample_utc_screen']=pd.to_datetime(local-pd.to_timedelta(offset,unit='h'),utc=True,errors='coerce')
d['image_utc_screen']=pd.to_datetime(d.image_acquisition_utc,utc=True,errors='coerce')
d['screen_time_known']=d.sample_utc_screen.notna()&offset.notna()
d['offset_hours']=(d.sample_utc_screen-d.image_utc_screen).dt.total_seconds()/3600
d['screen_within_24h']=d.screen_time_known&d.offset_hours.abs().le(24)
d['screen_within_48h']=d.screen_time_known&d.offset_hours.abs().le(48)
d['method_review_group']=np.where(d['ResultAnalyticalMethod/MethodIdentifier'].eq('Probe_C'),'probe_reported_concentration','other_or_missing_method_needs_review')
d['screen_core_pass']=d[['screen_units_ok','screen_positive_concentration','screen_uncensored','screen_coordinate_available','screen_inside_rectangle']].all(axis=1)
d['screen_pass_24h']=d.screen_core_pass&d.screen_within_24h
d['screen_pass_48h']=d.screen_core_pass&d.screen_within_48h
d['independent_pixel_match_validated']=False
d['pending_checks']='station_on_water; pixel_cloud_and_validity; depth; method/calibration; coordinate_precision; replicate_resolution'
d.to_csv(a.output/'18_chlorophyll_candidate_screen.csv',index=False)
summary={
 'purpose':'Feasibility screen of independent chlorophyll records, NOT validated bloom labels or pixel matches.',
 'rules':{'concentration':'positive, finite, ug/L or ug/l; no detection condition', 'time':'declared PST/PDT offsets converted to UTC; absolute difference <=24 h primary, <=48 h sensitivity',
 'space':'coordinate available and inside study rectangle ONLY; does not prove on-water location'},
 'chlorophyll_candidate_rows':len(d),'chlorophyll_candidate_images':d.image_date.nunique(),
 'method_counts':d['ResultAnalyticalMethod/MethodIdentifier'].fillna('missing').value_counts().to_dict(),
 'screens':{},'validated_pixel_matches':0,
 'limitations':['Field chlorophyll is evidence of biomass, not proof of harmfulness/toxicity.',
 'Probe-reported ug/L needs calibration/method review; do not treat it as an extracted laboratory assay.',
 'Rectangle inclusion is not water inclusion. Raw imagery and independent water geometry still required.',
 'Read all candidate dates to assess feasibility; do not describe already inspected years as a pristine new test without protocol review.',
 'No arbitrary bloom threshold or NDCI threshold is validated by this screen.']}
for label,mask in [('core',d.screen_core_pass),('24h',d.screen_pass_24h),('48h',d.screen_pass_48h)]:
 s=d[mask]
 summary['screens'][label]={'rows':len(s),'unique_source_records':s.source_row_id.nunique(),'image_dates':s.image_date.nunique(),'stations':s.MonitoringLocationIdentifier.nunique(),
 'methods':s['ResultAnalyticalMethod/MethodIdentifier'].fillna('missing').value_counts().to_dict()}
 d[mask].groupby(['image_date','MonitoringLocationIdentifier'],dropna=False).agg(records=('source_row_id','size'),median_chlorophyll_ug_L=('mass_concentration_ug_L_if_convertible','median')).to_csv(a.output/f'18_{label}_station_date_counts.csv')
 # Counts only: medians above describe availability, not approved pooling across methods/depths.
(a.output/'18_field_screen_summary.json').write_text(json.dumps(summary,indent=2,default=int))
print(json.dumps(summary,indent=2,default=int))
