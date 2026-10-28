"""Verify and unpack the versioned predictor using only the Python standard library."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'subnet_v51_20261027_seed42_release'
ARCHIVE_SHA256 = '87a75657ff7ec2a083bab978b6e0eefecd1f58b3a9fa09f4b3901d3037e3027f'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_package(folder):
    checks = json.loads((folder / 'SHA256SUMS.json').read_text(encoding='utf-8'))
    for name, expected in checks.items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Package integrity mismatch: {name}')
    return len(checks)


def prepare(output_dir):
    archive = ROOT / 'artifacts' / (PACKAGE + '.zip')
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError('Pretrained archive checksum mismatch')
    output_dir = Path(output_dir).resolve()
    target = output_dir / PACKAGE
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if (p.is_absolute() or '..' in p.parts or '\\' in info.filename
                    or p.parts[0] != PACKAGE or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('Unexpected archive member')
        if target.exists():
            # Compare to the pinned archive, including the checksum manifest itself.
            for info in z.infolist():
                if not info.is_dir():
                    path = output_dir / info.filename
                    if not path.is_file() or digest(path) != hashlib.sha256(z.read(info)).hexdigest():
                        raise FileExistsError(f'Existing package differs; not overwriting: {path}')
            count = verify_package(target)
        else:
            with tempfile.TemporaryDirectory(prefix='.pretrained-', dir=output_dir) as staging:
                z.extractall(staging)
                staged = Path(staging) / PACKAGE
                count = verify_package(staged)
                staged.rename(target)
    print(f'Verified {count} package files: {target}')
    return target


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'exports', help='Parent directory for the package')
    prepare(ap.parse_args().output_dir)
