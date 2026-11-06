"""Fetch only small reference tables from the documented public ZIP via HTTP ranges.
Never execute archived code. Validate ZIP CRC and exact server byte ranges.
"""
from pathlib import Path
import io,json,zipfile,requests,hashlib,argparse,zlib

URL='https://drive.usercontent.google.com/download?id=1h1xtTTYZyfA8j2HhaGDe0zX1uXRD58wp&export=download&confirm=t'
SIZE=2637097308
p=argparse.ArgumentParser();p.add_argument('--image-date');p.add_argument('--output',type=Path);args=p.parse_args()
OUT=args.output or Path('clear_lake_preview' if args.image_date else 'clear_lake_reference')
OUT.mkdir(exist_ok=True)
class Remote(io.RawIOBase):
    def __init__(self):self.pos=0;self.bytes=0;self.requests=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,p,w=0):
        self.pos=p if w==0 else self.pos+p if w==1 else SIZE+p
        return self.pos
    def read(self,n=-1):
        if n<0:n=SIZE-self.pos
        n=min(n,SIZE-self.pos)
        if n<=0:return b''
        limit=60_000_000 if args.image_date else 30_000_000
        if n>limit or self.bytes+n>limit:raise ValueError('Bounded fetch budget exceeded')
        end=self.pos+n-1
        r=requests.get(URL,headers={'Range':f'bytes={self.pos}-{end}'},timeout=60)
        r.raise_for_status()
        assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {self.pos}-{end}/{SIZE}',r.headers.get('Content-Range')
        assert len(r.content)==n
        self.pos+=n;self.bytes+=n;self.requests+=1
        return r.content

remote=Remote();inventory=[];fetched=[]
with zipfile.ZipFile(remote) as z:
    for item in z.infolist():
        inventory.append({'name':item.filename,'size':item.file_size,'compressed':item.compress_size,'crc':item.CRC})
        if item.is_dir() or Path(item.filename).name.startswith('._'):continue
        if args.image_date:
            if not item.filename.endswith('.tif') or args.image_date.replace('-','') not in item.filename:continue
        else:
            if Path(item.filename).suffix.lower() not in ['.csv','.json','.md'] or item.file_size>15_000_000:continue
        # Flatten explicit data references only; never use archive paths for writes.
        dest=OUT/Path(item.filename).name
        if dest.exists():
            existing=dest.read_bytes()
            if len(existing)!=item.file_size or zlib.crc32(existing)!=item.CRC:raise ValueError(f'Cache mismatch: {dest}')
            fetched.append({'file':dest.name,'sha256':hashlib.sha256(existing).hexdigest(),'bytes':len(existing),'cached':True})
            continue
        content=z.read(item)  # zipfile verifies CRC
        dest.write_bytes(content)
        fetched.append({'file':dest.name,'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)})
(OUT/'archive_inventory.json').write_text(json.dumps(inventory,indent=2))
(OUT/'fetch_provenance.json').write_text(json.dumps({'source':URL,'archive_size':SIZE,'downloaded_bytes':remote.bytes,'range_requests':remote.requests,'files':fetched},indent=2))
print(json.dumps({'archive_entries':len(inventory),'downloaded_bytes':remote.bytes,'fetched':fetched},indent=2))
