"""Read the user's local ZIP; inspect development imagery, reserve 2025 pixels.
No archived code executed. Requires numpy,pandas,tifffile,pyproj.
"""
from pathlib import Path
import argparse,io,json,sys,hashlib
p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--deps',type=Path)
a=p.parse_args()
if a.deps:sys.path.insert(0,str(a.deps.resolve()))
import zipfile,numpy as np,pandas as pd,tifffile
from pyproj import Transformer
out=a.output;out.mkdir(exist_ok=True,parents=True)
protocol={'task':'Exploratory prediction of probe-reported chlorophyll concentrations at screened field locations; not verified bloom/ harmfulness mapping.',
 'train_years':[2021,2022,2023],'validation_years':[2024],'reserved_years':[2025],
 'qualification':'2025 availability and team H1 proxy statistics have previously been explored; not pristine. No 2025 image pixels, targets or performance used in this fitting run. Single-lake temporal study, not cross-lake transfer.',
 'matching':'positive finite ug/L chlorophyll, no detection note, original declared PST/PDT offset, abs(sample UTC - acquisition UTC)<=24h; no missing-zone inference; inside rectangle then containing pixel SCL6, all 8 bands finite/not nodata, B4/B5 positive',
 'method':'Primary method Probe_C only. Other method identifiers counted separately. No claim of lab calibration, known sampling depth or biological ground truth.',
 'quality':'No relocating stations. 3x3 all-water assessed separately, not chosen using prediction scores.',
 'baseline_plan':'Training-date mean, NDCI ridge, 8-band ridge, 8-band plus antecedent weather ridge. log1p target; alpha grid 1,10,100 chosen by leave-one-year-out training CV. Equal total weight per acquisition. 2024 evaluated once after selection; 2025 reserved.',
 'gate':'At least 12 training acquisition dates and 4 validation dates, >=30/10 station-date observations respectively for exploratory modelling. Pragmatic feasibility threshold, not statistical power proof.'}
(out/'23_protocol.json').write_text(json.dumps(protocol,indent=2))
with zipfile.ZipFile(a.zip) as z:
 entries={Path(i.filename).name:i for i in z.infolist() if not i.is_dir() and not Path(i.filename).name.startswith('._')}
 def table(name):return pd.read_csv(io.BytesIO(z.read(entries[name])),low_memory=False)
 context=table('image_context_60_dates.csv');fields=table('field_image_date_candidates.csv')
 # Determine development records before parsing concentrations or reading pixels.
 context['year']=pd.to_datetime(context.image_date).dt.year
 fields=fields[pd.to_datetime(fields.image_date).dt.year.le(2024)].copy()
 counts={'archive_bytes':a.zip.stat().st_size,'tiffs_in_inventory':sum(n.lower().endswith('.tif') for n in entries),'context_dates':context.image_date.nunique(),'development_candidate_rows':len(fields)}
 checks=[];points=[];first_grid=None
 for item in context.sort_values('image_date').itertuples(index=False):
  prefix=item.filename_prefix
  matches=[i for n,i in entries.items() if n.endswith('.tif') and n.startswith(prefix)]
  assert len(matches)==1,(prefix,len(matches))
  info=matches[0]
  row={'image_date':item.image_date,'year':item.year,'filename':info.filename,'zip_crc':info.CRC,'size':info.file_size,'pixels_opened':False}
  # Even reserved-year header/decompression is avoided.
  if item.year==2025:checks.append(row);continue
  raw=z.read(info) # verifies per-entry CRC
  with tifffile.TiffFile(io.BytesIO(raw)) as tf:
   page=tf.pages[0];grid=tf.geotiff_metadata;v=tf.asarray()
   scale=page.tags['ModelPixelScaleTag'].value;tie=page.tags['ModelTiepointTag'].value
  if v.shape[0]==9:v=np.moveaxis(v,0,-1)
  assert v.shape==(1167,955,9),v.shape
  assert grid['ProjectedCSTypeGeoKey']==32610,grid
  assert np.allclose(scale[:2],[20,20])
  signature=(v.shape,tuple(scale),tuple(tie))
  if first_grid is None:first_grid=signature
  assert signature==first_grid,'Inconsistent grids'
  bands=v[:,:,:8];scl=v[:,:,8]
  finite=np.isfinite(bands).all(2)&(bands!=-9999).all(2)
  row.update(pixels_opened=True,sha256=hashlib.sha256(raw).hexdigest(),valid_fraction=float(finite.mean()),
   scl_water_fraction=float(((scl==6)&finite).mean()),
   flagged_cloud_shadow_fraction=float((np.isin(scl,[3,8,9,10])&finite).sum()/max(1,finite.sum())),
   b4_min=float(np.min(v[:,:,2][finite])),b4_max=float(np.max(v[:,:,2][finite])))
  checks.append(row)
  candidates=fields[fields.image_date.eq(item.image_date)].copy()
  candidates=candidates[candidates.CharacteristicName.eq('Chlorophyll a')].copy()
  offset=candidates['ActivityStartTime/TimeZoneCode'].map({'PST':-8,'PDT':-7,'UTC':0,'GMT':0})
  local=pd.to_datetime(candidates.ActivityStartDate.astype(str)+' '+candidates['ActivityStartTime/Time'].fillna('').astype(str),errors='coerce')
  utc=pd.to_datetime(local-pd.to_timedelta(offset,unit='h'),utc=True,errors='coerce')
  gap=(utc-pd.to_datetime(item.acquisition_utc,utc=True)).dt.total_seconds()/3600
  candidates['gap_hours']=gap
  val=pd.to_numeric(candidates.mass_concentration_ug_L_if_convertible,errors='coerce')
  core=candidates['ResultMeasure/MeasureUnitCode'].fillna('').str.lower().str.strip().eq('ug/l')&val.gt(0)&np.isfinite(val)&candidates.ResultDetectionConditionText.fillna('').str.strip().eq('')&offset.notna()&gap.abs().le(24)&candidates.station_coordinate_status.eq('available')&candidates.station_inside_export_rectangle.astype(str).str.lower().eq('true')
  candidates=candidates[core]
  conv=Transformer.from_crs(4326,32610,always_xy=True)
  ox=tie[3]-tie[0]*scale[0];oy=tie[4]+tie[1]*scale[1]
  for r in candidates.to_dict('records'):
   x,y=conv.transform(r['station_longitude_wgs84'],r['station_latitude_wgs84'])
   col=int(np.floor((x-ox)/scale[0]));rr=int(np.floor((oy-y)/scale[1]))
   q={k:r.get(k) for k in ['source_row_id','MonitoringLocationIdentifier','ResultAnalyticalMethod/MethodIdentifier','ResultAnalyticalMethod/MethodName','mass_concentration_ug_L_if_convertible','gap_hours','station_original_datum','station_transform_accuracy_m']}
   q.update(image_date=item.image_date,year=item.year,pixel_row=rr,pixel_col=col,water_pixel=False,strict_3x3_water=False)
   if 0<=rr<v.shape[0] and 0<=col<v.shape[1]:
    pix=v[rr,col].astype(float);q['scl']=int(pix[8]);q['water_pixel']=bool(finite[rr,col] and scl[rr,col]==6 and pix[2]>0 and pix[3]>0)
    if q['water_pixel']:
     q.update({b:float(f) for b,f in zip(['B2','B3','B4','B5','B6','B7','B8','B11'],pix[:8])})
     q['NDCI']=float((pix[3]-pix[2])/(pix[3]+pix[2]))
     q['strict_3x3_water']=bool(0<rr<v.shape[0]-1 and 0<col<v.shape[1]-1 and (scl[rr-1:rr+2,col-1:col+2]==6).all() and finite[rr-1:rr+2,col-1:col+2].all())
     for key in context.columns:
      if key.startswith('weather_') and key not in ['weather_status','weather_source','weather_last_hour_utc']:
       q[key]=getattr(item,key)
   points.append(q)
  print(item.image_date,'quality checked;',len(candidates),'time/unit candidates',flush=True)
 quality=pd.DataFrame(checks);points=pd.DataFrame(points)
 quality.to_csv(out/'23_scene_quality.csv',index=False);points.to_csv(out/'23_field_pixel_candidates.csv',index=False)
 counts['opened_development_images']=int(quality.pixels_opened.sum());counts['reserved_images_unopened']=int((~quality.pixels_opened).sum())
 counts['development_images_with_any_SCL_cloud_or_shadow']=int(quality.flagged_cloud_shadow_fraction.gt(0).sum())
 counts['max_development_flagged_fraction']=float(quality.flagged_cloud_shadow_fraction.max())
 counts['screen_counts']={}
 for name,mask in [('all_candidates',pd.Series(True,index=points.index)),('water',points.water_pixel),('strict_water',points.strict_3x3_water),('probe_water',points.water_pixel&points['ResultAnalyticalMethod/MethodIdentifier'].eq('Probe_C'))]:
  s=points[mask]
  counts['screen_counts'][name]={'records':len(s),'dates':s.image_date.nunique(),'by_year':s.groupby('year').agg(records=('image_date','size'),dates=('image_date','nunique')).to_dict('index')}
 counts['reference_table_hashes']={n:hashlib.sha256(z.read(entries[n])).hexdigest() for n in ['field_image_date_candidates.csv','image_context_60_dates.csv','clear_lake_2021_2025_exports.json']}
 (out/'23_audit_summary.json').write_text(json.dumps(counts,indent=2,default=int))
 print(json.dumps(counts,indent=2,default=int))
