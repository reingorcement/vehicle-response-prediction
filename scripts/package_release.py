"""Archive an existing verified export without overwriting previous releases."""
from pathlib import Path
import sys,json,hashlib,zipfile
project=Path(__file__).resolve().parents[1];folder=project/'exports'/sys.argv[1];archive=folder.with_suffix('.zip')
checks=json.loads((folder/'SHA256SUMS.json').read_text())
for name,expected in checks.items():
 if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:raise ValueError('Export integrity mismatch: '+name)
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(folder.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(Path(folder.name)/p.relative_to(folder)))
with zipfile.ZipFile(archive) as z:
 if z.testzip() is not None:raise ValueError('ZIP CRC failure')
digest=hashlib.sha256(archive.read_bytes()).hexdigest();archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n')
print(archive,digest,archive.stat().st_size)
