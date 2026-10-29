"""Build a portable source/predictor ZIP from a clean Git commit, excluding run data."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT)
    if status.strip():
        raise ValueError("Commit all tracked changes before building a reproducible server bundle")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    selected = []
    allowed = {"stability_control", "control_integration", "predictor", "vendor", "configs", "scripts", "tests", "artifacts", "docs", "local_patches", "reports"}
    for name in raw.decode("utf-8").split("\0"):
        if not name:
            continue
        p = Path(name)
        if p.parts[0] in allowed or name in ("README.md", "environment.yml", "requirements-control.txt", "requirements.txt", ".gitignore", "DEPLOYMENT.md"):
            selected.append(name)
    for required in ("scripts/train_stability.py", "configs/stability_server.yaml", "vendor/rl_yuran_runtime/SOURCE_MANIFEST.json"):
        if required not in selected:
            raise ValueError(f"Required code is not committed: {required}")
    manifest = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in selected}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in selected:
            archive.write(ROOT / name, "vehicle-response-prediction/" + name)
        archive.writestr("vehicle-response-prediction/BUNDLE_MANIFEST.json",
                         json.dumps(dict(commit=commit, files=manifest), ensure_ascii=False, indent=2) + "\n")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(digest + "  " + output.name + "\n", encoding="ascii")
    print(json.dumps(dict(bundle=str(output), sha256=digest, commit=commit, files=len(selected)), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
