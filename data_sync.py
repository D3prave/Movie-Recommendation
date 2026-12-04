"""Share the built data files between the refresh job and the deployed app.

The catalogue (data/movies.parquet) is built from TMDB by a scheduled GitHub
Action (.github/workflows/refresh-data.yml). The Action encrypts each file
and uploads it to the repo's "data" release; the app downloads and decrypts
it at startup and again every few hours.

The files are encrypted because the repo is public and the data is TMDB's
(and, later, MovieLens's), which we may use but shouldn't hand out as a
dataset. Encryption is keyed by one passphrase, DATA_KEY, kept as a GitHub
Actions secret and as a Streamlit secret. Without DATA_KEY nothing is
downloaded and the app uses whatever data it has locally.

CLI, used by the workflow:
    python data_sync.py encrypt data/movies.parquet dist/movies.parquet.enc
    python data_sync.py decrypt movies.parquet.enc data/movies.parquet
    python data_sync.py pull                 # download every file in DATA_FILES
"""

from __future__ import annotations

import base64
import hashlib
import os
import sys
import time
from pathlib import Path

import requests
from cryptography.fernet import Fernet, InvalidToken

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_REPO = "D3prave/Movie-Recommendation"
RELEASE_TAG = "data"
MAX_AGE = 6 * 3600  # re-download a file once the local copy is older than this
# Files the app needs, relative to data/. Each is published as <name>.enc.
# cf.npz (MovieLens collaborative filtering) is optional: until it's published,
# its download fails quietly and the app recommends on content alone.
DATA_FILES = ["movies.parquet", "cf.npz"]


def _fernet(passphrase: str) -> Fernet:
    key = base64.urlsafe_b64encode(hashlib.sha256(passphrase.encode()).digest())
    return Fernet(key)


def encrypt_bytes(data: bytes, passphrase: str) -> bytes:
    return _fernet(passphrase).encrypt(data)


def decrypt_bytes(token: bytes, passphrase: str) -> bytes:
    """Raises ValueError when the passphrase is wrong or the file is damaged."""
    try:
        return _fernet(passphrase).decrypt(token)
    except InvalidToken as exc:
        raise ValueError("could not decrypt: wrong DATA_KEY or damaged file") from exc


def _write_atomic(path: Path, data: bytes) -> None:
    """Replace in one step, so a running app never reads a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def asset_url(name: str, repo: str | None = None) -> str:
    repo = repo or os.getenv("DATA_REPO") or DEFAULT_REPO
    return f"https://github.com/{repo}/releases/download/{RELEASE_TAG}/{name}.enc"


def sync_file(
    path: Path,
    *,
    passphrase: str | None = None,
    repo: str | None = None,
    max_age: float = MAX_AGE,
    session=None,
) -> str:
    """Make sure `path` holds a recent copy of the published file.

    Returns what happened: "disabled" (no DATA_KEY), "fresh" (local copy is
    recent enough), "updated", or "failed: <reason>". A failure leaves any
    existing local file untouched, so the app keeps working on old data.
    """
    passphrase = passphrase if passphrase is not None else os.getenv("DATA_KEY")
    if not passphrase:
        return "disabled"
    path = Path(path)
    if path.exists() and time.time() - path.stat().st_mtime < max_age:
        return "fresh"
    session = session or requests
    try:
        response = session.get(asset_url(path.name, repo), timeout=60)
        response.raise_for_status()
        data = decrypt_bytes(response.content, passphrase)
    except (requests.RequestException, ValueError) as exc:
        if path.exists():
            path.touch()  # don't retry on every page load; try again after max_age
        return f"failed: {exc}"
    _write_atomic(path, data)
    return "updated"


def sync_all(**kwargs) -> dict[str, str]:
    return {name: sync_file(DATA_DIR / name, **kwargs) for name in DATA_FILES}


def main(argv: list[str]) -> None:
    usage = "usage: data_sync.py encrypt SRC DST | decrypt SRC DST | pull"
    if not argv:
        sys.exit(usage)
    command = argv[0]
    if command == "pull":
        for name, status in sync_all(max_age=0).items():
            print(f"{name}: {status}")
        return
    if command not in ("encrypt", "decrypt") or len(argv) != 3:
        sys.exit(usage)
    passphrase = os.getenv("DATA_KEY")
    if not passphrase:
        sys.exit("Set DATA_KEY in the environment.")
    src, dst = Path(argv[1]), Path(argv[2])
    convert = encrypt_bytes if command == "encrypt" else decrypt_bytes
    try:
        _write_atomic(dst, convert(src.read_bytes(), passphrase))
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"{command}ed {src} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:])
