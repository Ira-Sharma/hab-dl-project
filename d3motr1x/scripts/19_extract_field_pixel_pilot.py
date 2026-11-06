"""One-date spectral/field collocation pilot. No training or biological-label claim.
Requires numpy,pandas,tifffile,pyproj; --deps may point to task-local packages.
"""
from pathlib import Path
import argparse,sys,json,re
p=argparse.ArgumentParser();p.add_argument('--deps',type=Path);p.add_argument('--image',type=Path,required=True);p.add_argument('--screen',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.deps:sys.path.insert(0,str(a.deps.resolve()))
import numpy as np
import pandas as pd
import tifffile
from pyproj import Transformer
a.output.mkdir(parents=True,exist_ok=True)
with tifffile.TiffFile(a.image) as tf:
 page=tf.pages[0];data=tf.asarray();tags=page.tags
 scale=tags['ModelPixelScaleTag'].value;tie=tags['ModelTiepointTag'].value
 geo=tf.geotiff_metadata
 crs=geo.get('ProjectedCSTypeGeoKey')
 if crs!=32610:raise ValueError(f'Unexpected CRS: {crs}')
 if data.shape[0]==9:data=np.moveaxis(data,0,-1)
 assert data.shape==(1167,955,9),data.shape
 # The documented supplied layout, not an inferred band naming convention.
 bands=['B2','B3','B4','B5','B6','B7','B8','B11','SCL']
 origin_x=tie[3]-tie[0]*scale[0];origin_y=tie[4]+tie[1]*scale[1]
 assert abs(scale[0]-20)<1e-8 and abs(scale[1]-20)<1e-8
match=re.search(r'S2_(\d{8})_',a.image.name)
if not match:raise ValueError('Image filename must include its acquisition date')
date=pd.to_datetime(match.group(1),format='%Y%m%d').strftime('%Y-%m-%d')
screen=pd.read_csv(a.screen)
rows=screen[screen.image_date.eq(date)&screen.screen_pass_24h].copy()
transform=Transformer.from_crs('EPSG:4326','EPSG:32610',always_xy=True)
out=[]
for r in rows.to_dict('records'):
 x,y=transform.transform(r['station_longitude_wgs84'],r['station_latitude_wgs84'])
 col=int(np.floor((x-origin_x)/scale[0]));row=int(np.floor((origin_y-y)/scale[1]))
 r['pixel_row']=row;r['pixel_col']=col;r['pixel_inside']=0<=row<data.shape[0] and 0<=col<data.shape[1]
 r['valid_water_pixel']=False
 if r['pixel_inside']:
  values=data[row,col].astype(float);r.update({f'pixel_{b}':float(v) for b,v in zip(bands,values)})
  valid=np.isfinite(values[:8]).all() and (values[:8]!=-9999).all() and values[2]>0 and values[3]>0
  r['valid_water_pixel']=bool(valid and values[8]==6)
  r['ndci_at_station']=float((values[3]-values[2])/(values[3]+values[2])) if valid else np.nan
  patch=data[max(0,row-1):row+2,max(0,col-1):col+2]
  patch_water=patch[:,:,8]==6
  r['water_pixels_in_3x3']=int(patch_water.sum())
  red=patch[:,:,2];edge=patch[:,:,3];good=patch_water&(red>0)&(edge>0)&np.isfinite(red)&np.isfinite(edge)
  r['ndci_3x3_water_median']=float(np.median((edge[good]-red[good])/(edge[good]+red[good]))) if good.any() else np.nan
 r['biologically_validated_bloom']=False
 out.append(r)
df=pd.DataFrame(out);df.to_csv(a.output/'19_field_pixel_pilot.csv',index=False)
summary={'date':date,'selection':'development-period date with largest count of screened <=24h records; selection did not use NDCI or outcome magnitude',
 'image':a.image.name,'shape':list(data.shape),'crs':int(crs),'pixel_size_m':[scale[0],scale[1]],'documented_bands':bands,
 'candidate_records':len(df),'stations':df.MonitoringLocationIdentifier.nunique(),'inside_pixels':int(df.pixel_inside.sum()),'valid_SCL_water_pixels':int(df.valid_water_pixel.sum()),
 'methods':df['ResultAnalyticalMethod/MethodIdentifier'].value_counts().to_dict(),
 'validation_status':'Geospatial/spectral screening only, not confirmed bloom labels. Independent water geometry, sample depth, probe calibration and station precision remain unresolved.',
 'inference':'One date cannot establish predictive performance. No regression, correlation claim or threshold fitted.'}
(a.output/'19_pixel_pilot_summary.json').write_text(json.dumps(summary,indent=2,default=int))
print(json.dumps(summary,indent=2,default=int))
