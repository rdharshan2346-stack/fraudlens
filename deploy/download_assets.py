"""Fetch the demo's data and model files from a GitHub release and check them.

    python deploy/download_assets.py

Standard library only. The models are pickles, so a file is used only if its
checksum equals the one committed in deploy/assets.json.

  GITHUB_TOKEN     needed only if the repository is private (read access to its contents)
  DEMO_ASSETS_URL  fetch from this base address instead (for testing)
"""
import argparse
import gzip
import hashlib
import http.client
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "deploy" / "assets.json"
# HTTPException covers a download cut off part way
NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError)


class Problem(Exception):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def request(url: str, token: str = "", accept: str = ""):
    req = urllib.request.Request(url, headers={"User-Agent": "fraudlens-build"})
    if accept:
        req.add_header("Accept", accept)
    if token:
        # "unredirected": GitHub redirects downloads to another host, which must not get the token
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def save(req, target: Path, opener) -> None:
    for attempt in range(3):
        try:
            with opener(req, timeout=120) as response, target.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            return
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise
        except NETWORK_ERRORS:
            if attempt == 2:
                raise
        time.sleep(5 * (attempt + 1))


def fetch(manifest: dict, name: str, target: Path, opener=urllib.request.urlopen) -> None:
    """Download one release file to `target`."""
    base = os.environ.get("DEMO_ASSETS_URL")
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo, tag = manifest["repo"], manifest["tag"]
    try:
        if base:
            save(request(f"{base.rstrip('/')}/{name}"), target, opener)
            return
        try:  # works for a public repository, whatever GITHUB_TOKEN holds
            save(request(f"https://github.com/{repo}/releases/download/{tag}/{name}"), target, opener)
            return
        except urllib.error.HTTPError as error:
            if error.code != 404 or not token:
                raise
        # a private repository is only reachable through the API
        api = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
        with opener(request(api, token, "application/vnd.github+json"), timeout=60) as response:
            assets = {a["name"]: a["url"] for a in json.load(response)["assets"]}
        if name not in assets:
            raise Problem(f"release {tag} has no file called {name}")
        save(request(assets[name], token, "application/octet-stream"), target, opener)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise Problem(f"{name}: not found. Is release {tag} published? If the repository is private, "
                          "set GITHUB_TOKEN to a token that can read it.") from None
        if error.code in (401, 403):
            raise Problem(f"{name}: GitHub refused the request ({error.code}). Check GITHUB_TOKEN.") from None
        raise Problem(f"{name}: download failed with status {error.code}") from None
    except NETWORK_ERRORS as error:
        raise Problem(f"{name}: download failed ({error})") from None


def install(manifest: dict, root: Path = ROOT, force: bool = False, opener=urllib.request.urlopen) -> None:
    for entry in manifest["files"]:
        name, target = entry["name"], root / entry["path"]
        if target.exists():
            if sha256(target) == entry["content_sha256"]:
                print(f"{entry['path']}: already there")
                continue
            if not force:
                raise Problem(f"{entry['path']} exists and is a different file; not overwriting it (--force to)")
        target.parent.mkdir(parents=True, exist_ok=True)
        downloaded = target.with_name(target.name + ".download")
        unpacked = target.with_name(target.name + ".part")
        try:
            fetch(manifest, name, downloaded, opener)
            if sha256(downloaded) != entry["sha256"]:
                raise Problem(f"{name}: checksum does not match deploy/assets.json")
            if entry["gzip"]:
                with gzip.open(downloaded, "rb") as packed, unpacked.open("wb") as out:
                    shutil.copyfileobj(packed, out, 1 << 20)
                if sha256(unpacked) != entry["content_sha256"]:
                    raise Problem(f"{name}: unpacked file does not match deploy/assets.json")
                os.replace(unpacked, target)
            else:
                os.replace(downloaded, target)
        finally:
            downloaded.unlink(missing_ok=True)
            unpacked.unlink(missing_ok=True)
        print(f"{entry['path']}: downloaded and checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="replace files that differ")
    args = parser.parse_args()
    try:
        install(json.loads(MANIFEST.read_text(encoding="utf-8")), force=args.force)
    except Problem as problem:
        sys.exit(f"ERROR: {problem}")


if __name__ == "__main__":
    main()
