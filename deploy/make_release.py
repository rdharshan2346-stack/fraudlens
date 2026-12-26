"""Collect the files the demo downloads, and record their checksums.

    python -m src.slim_store          # first
    python deploy/make_release.py     # writes data/release/ and deploy/assets.json

Upload everything in data/release/ to a GitHub release with the tag in assets.json.
The originals are only read.
"""
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "release"
MANIFEST = ROOT / "deploy" / "assets.json"
REPO = "rdharshan2346-stack/fraudlens"
TAG = "demo-data-v1"

# (name in the release, where it comes from and goes back to, gzipped)
FILES = [
    ("best_model.joblib", "models/best_model.joblib", False),
    ("model_c_v2.joblib", "models/model_c_v2.joblib", False),
    ("account_history_small.db.gz", "data/account_history_small.db", True),
]

NOTICE = """FraudLens demo files

Derived from "Synthetic Financial Datasets For Fraud Detection" (PaySim) by
Edgar Lopez-Rojas, https://www.kaggle.com/datasets/ealaxi/paysim1, licensed
CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/

Changes: the account history keeps only step, account ids and amounts, and drops
merchants paid once and senders who sent once. The models were trained on a sample
of the data. These files are shared under the same licence. PaySim is synthetic:
no real people or payments.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, source, zipped in FILES:
        original, asset = ROOT / source, OUT / name
        if zipped:
            with original.open("rb") as raw, asset.open("wb") as out:
                with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as packed:
                    shutil.copyfileobj(raw, packed, 1 << 20)
        else:
            shutil.copyfile(original, asset)
        entries.append({"name": name, "path": source, "gzip": zipped, "size": asset.stat().st_size,
                        "sha256": sha256(asset), "content_sha256": sha256(original)})
        print(f"{name:32s} {asset.stat().st_size / 1e6:7.1f} MB")
    (OUT / "NOTICE.txt").write_text(NOTICE, encoding="utf-8", newline="\n")
    MANIFEST.write_text(json.dumps({"repo": REPO, "tag": TAG, "files": entries}, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"upload the files in {OUT} to release {TAG}; checksums are in {MANIFEST}")


if __name__ == "__main__":
    main()
