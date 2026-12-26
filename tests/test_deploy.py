"""The deployment files: the download script, the pinned packages and render.yaml."""
import gzip
import hashlib
import io
import json
import re
import urllib.error
from pathlib import Path

import pytest

from deploy import download_assets, make_release

ROOT = Path(__file__).resolve().parent.parent
MODEL = b"pretend model" * 100
STORE = b"pretend database" * 1000
TOKEN = "test-token-not-real"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest():
    packed = gzip.compress(STORE, mtime=0)
    return {"repo": "someone/project", "tag": "v1", "files": [
        {"name": "m.joblib", "path": "models/m.joblib", "gzip": False,
         "sha256": digest(MODEL), "content_sha256": digest(MODEL)},
        {"name": "s.db.gz", "path": "data/s.db", "gzip": True,
         "sha256": digest(packed), "content_sha256": digest(STORE)},
    ]}, {"m.joblib": MODEL, "s.db.gz": packed}


class GitHub:
    """Stands in for urllib.request.urlopen and remembers what was asked."""

    def __init__(self, files, private=False):
        self.files, self.private, self.requests = files, private, []

    def __call__(self, request, timeout):
        url = request.full_url
        self.requests.append(request)
        name = url.rsplit("/", 1)[-1]
        authorised = request.get_header("Authorization") == f"Bearer {TOKEN}"
        if url.startswith("https://api.github.com/") and authorised:
            if "/releases/tags/" in url:
                assets = [{"name": n, "url": f"https://api.github.com/assets/{n}"} for n in self.files]
                return io.BytesIO(json.dumps({"assets": assets}).encode())
            return io.BytesIO(self.files[name])
        if url.startswith("https://github.com/") and not self.private and name in self.files:
            return io.BytesIO(self.files[name])
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)


@pytest.fixture(autouse=True)
def no_overrides(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("DEMO_ASSETS_URL", raising=False)


def written(root):
    return {str(p.relative_to(root)).replace("\\", "/"): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_public_release_is_downloaded_checked_and_unpacked(tmp_path):
    listing, files = manifest()
    github = GitHub(files)
    download_assets.install(listing, tmp_path, opener=github)
    assert written(tmp_path) == {"models/m.joblib": MODEL, "data/s.db": STORE}
    download_assets.install(listing, tmp_path, opener=github)
    assert len(github.requests) == 2  # the second time nothing is fetched


def test_private_release_uses_the_token_and_keeps_it_from_redirects(tmp_path, monkeypatch):
    listing, files = manifest()
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    github = GitHub(files, private=True)
    download_assets.install(listing, tmp_path, opener=github)
    assert written(tmp_path) == {"models/m.joblib": MODEL, "data/s.db": STORE}
    for request in github.requests:
        assert "Authorization" not in request.headers  # headers here would follow a redirect
        if not request.full_url.startswith("https://api.github.com/"):
            assert request.get_header("Authorization") is None


def test_private_release_without_a_token_says_what_to_do(tmp_path):
    listing, files = manifest()
    with pytest.raises(download_assets.Problem, match="GITHUB_TOKEN"):
        download_assets.install(listing, tmp_path, opener=GitHub(files, private=True))
    assert written(tmp_path) == {}


@pytest.mark.parametrize("name", ["m.joblib", "s.db.gz"])
def test_a_changed_release_file_is_not_used(tmp_path, name):
    listing, files = manifest()
    files[name] = files[name] + b"tampered"
    with pytest.raises(download_assets.Problem, match="checksum"):
        download_assets.install(listing, tmp_path, opener=GitHub(files))
    target = "models/m.joblib" if name == "m.joblib" else "data/s.db"
    assert target not in written(tmp_path)
    assert not [p for p in written(tmp_path) if p.endswith((".download", ".part"))]


def test_an_existing_different_file_is_never_overwritten_unasked(tmp_path):
    listing, files = manifest()
    model = tmp_path / "models" / "m.joblib"
    model.parent.mkdir()
    model.write_bytes(b"the model I trained")
    with pytest.raises(download_assets.Problem, match="not overwriting"):
        download_assets.install(listing, tmp_path, opener=GitHub(files))
    assert model.read_bytes() == b"the model I trained"
    download_assets.install(listing, tmp_path, force=True, opener=GitHub(files))
    assert model.read_bytes() == MODEL


def test_the_committed_list_matches_the_release_script():
    listing = json.loads(download_assets.MANIFEST.read_text(encoding="utf-8"))
    assert [(f["name"], f["path"], f["gzip"]) for f in listing["files"]] == make_release.FILES
    assert (listing["repo"], listing["tag"]) == (make_release.REPO, make_release.TAG)


def pins(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if "==" in line)


def test_the_server_installs_the_versions_that_were_tested():
    development, server = pins("requirements.txt"), pins("requirements-deploy.txt")
    server["xgboost"] = server.pop("xgboost-cpu")
    assert server == {name: development[name] for name in server}


def test_render_settings():
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    env = dict(re.findall(r"- key: (\w+).*\n\s+value: \"?([^\"\n]+)\"?", text))
    assert env["FRAUD_DEMO"] == "1"
    assert "plan: free" in text  # without it Render picks a paid plan
    assert "--no-proxy-headers" in text  # else a visitor could choose their own address
    assert 'autoDeployTrigger: "off"' in text
    assert "GITHUB_TOKEN" in text and "GITHUB_TOKEN" not in env  # asked for, never written here
