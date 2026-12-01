"""Runs a Qdrant server inside Colab (no Docker) and moves the collection to and from
Google Drive as a snapshot. The live storage stays on the VM disk; Drive is too slow for it.
"""

import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from qdrant_client import QdrantClient

VERSION = "v1.20.2"
RELEASE = (
    f"https://github.com/qdrant/qdrant/releases/download/{VERSION}/"
    "qdrant-x86_64-unknown-linux-musl.tar.gz"
)
URL = "http://localhost:6333"


def _ready() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/readyz", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def start(folder: str = "/content/qdrant") -> str:
    """Downloads and starts the server unless one already answers. Returns its URL."""
    if _ready():
        return URL
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "qdrant").exists():
        archive, _ = urllib.request.urlretrieve(RELEASE, root / "qdrant.tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
    with (root / "qdrant.log").open("w") as log:
        server = subprocess.Popen(["./qdrant"], cwd=root, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(60):
        if _ready():
            return URL
        if server.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(f"Qdrant did not start; see {root / 'qdrant.log'}")


def save_snapshot(collection: str, path: Path) -> None:
    client = QdrantClient(url=URL, timeout=600)
    snapshot = client.create_snapshot(collection)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(f"{URL}/collections/{collection}/snapshots/{snapshot.name}", partial)
    partial.replace(path)
    client.delete_snapshot(collection, snapshot.name)


def load_snapshot(collection: str, path: Path) -> int:
    """Restores the collection, replacing it if it exists. Returns the number of points."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the ingestion notebook first")
    client = QdrantClient(url=URL, timeout=600)
    client.recover_snapshot(collection, location=path.resolve().as_uri(), wait=True)
    return client.count(collection, exact=True).count
