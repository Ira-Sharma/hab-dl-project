"""Verify and reconstruct the multipart result ZIP, then extract its safe relative paths."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
def main():
 a=ROOT/'artifacts';m=json.loads((a/'archive_manifest.json').read_text());target=a/m['archive_name'];h=hashlib.sha256()
 with target.open('wb') as out:
  for part in m['parts']:
   data=(a/part['file']).read_bytes()
   if len(data)!=part['size_bytes'] or hashlib.sha256(data).hexdigest()!=part['sha256']:raise ValueError('Archive part verification failed: '+part['file'])
   out.write(data);h.update(data)
 if h.hexdigest()!=m['archive_sha256']:raise ValueError('Reconstructed archive verification failed')
 dest=a/'extracted';dest.mkdir(exist_ok=True)
 with zipfile.ZipFile(target) as z:
  if z.testzip() is not None:raise ValueError('ZIP integrity failed')
  for name in z.namelist():
   if not (dest/name).resolve().is_relative_to(dest.resolve()):raise ValueError('Unsafe archive entry')
  z.extractall(dest)
 print(f'Verified and extracted {m["archived_files"]} files to {dest}')
if __name__=='__main__':main()
