"""Package this experiment for GitHub Releases without changing original runs.

Each ZIP is independent and preserves repository-relative paths. No installed
CarSim programs, conda environment, authentication material or copied database
tree is included. Per-run native archives and supplied original model inputs are
retained as experiment artifacts.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def files_under(path):
    return sorted(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.tmp','.lock'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--index',type=Path,default=ROOT/'reports/stability_server_20261031/run_index.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--part-mib',type=int,default=450)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    index=json.loads(args.index.read_text())
    run_names=[index[k] for k in ('training_run','baseline_run','evaluation_run')]
    run_names += [p for c in index['cases'] for p in c['runs'].values()]
    run_names += ['runs/native_check_1016caowen_20261030_155347','runs/baseline_1016caowen_20261030_155347']
    checkpoint=ROOT/index['checkpoint']
    files=[]
    for name in sorted(set(run_names)):
        files += [p for p in files_under(ROOT/name) if p!=checkpoint]
    for name in ('deployment_20261030_155347','pressure_eval_20261031_180025','pressure_refine_20261031_1810'):
        folder=ROOT/'artifacts_local'/name
        files += [p for p in files_under(folder) if p.relative_to(folder).parts[0]!='database']
    files=sorted(set(files))
    assert all(p.suffix.lower() not in ('.dll','.exe') for p in files)
    manifest=dict(schema='stability_release_assets_v1',checkpoint_sha256=index['checkpoint_sha256'],
        extraction='Extract every independent ZIP into one repository checkout; do not concatenate ZIP files.',
        included='All completed training/evaluation/pressure runs, original interrupted baseline and native check, raw NPZ I/O and native archives, execution logs/scripts/configs and supplied original model input files.',
        excluded='Installed CarSim binaries and licenses, conda environments, redundant full database copy, unrelated runs and credentials.',assets=[],files=[])
    size_limit=args.part_mib*1024*1024
    chunks=[];chunk=[];size=0
    for p in files:
        n=p.stat().st_size
        if chunk and size+n>size_limit:
            chunks.append(chunk);chunk=[];size=0
        chunk.append(p);size+=n
    if chunk:chunks.append(chunk)
    for number,chunk in enumerate(chunks,1):
        archive=args.output/f'stability-20261031-records-part{number:02d}.zip'
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for p in chunk:
                rel=p.relative_to(ROOT).as_posix()
                z.write(p,rel)
                manifest['files'].append(dict(path=rel,size=p.stat().st_size,sha256=sha(p),asset=archive.name))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None,archive
        asset=dict(name=archive.name,size=archive.stat().st_size,sha256=sha(archive),files=len(chunk))
        manifest['assets'].append(asset);print(json.dumps(asset),flush=True)
    dest=args.output/'sac-predictive-20261031-last.pt'
    shutil.copy2(checkpoint,dest)
    assert sha(dest)==index['checkpoint_sha256']
    manifest['assets'].append(dict(name=dest.name,size=dest.stat().st_size,sha256=sha(dest),files=1))
    manifest['files'].append(dict(path=index['checkpoint'],size=dest.stat().st_size,sha256=sha(dest),asset=dest.name))
    (args.output/'release_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    checksum=''.join(f"{a['sha256']}  {a['name']}\n" for a in manifest['assets'])
    checksum+=f"{sha(args.output/'release_manifest.json')}  release_manifest.json\n"
    (args.output/'SHA256SUMS.txt').write_text(checksum,encoding='ascii')
    print(json.dumps({'complete':True,'files':len(manifest['files']),'assets':len(manifest['assets']),'output':str(args.output)}),flush=True)


if __name__=='__main__':
    main()
