"""Download the models the CPU stack needs, and check each file against a pinned SHA-256:

  - the Qwen3-4B-Instruct-2507 Q4_K_M base model (2.4 GB)
  - the genre LoRA as a GGUF (66 MB) and its classifier_config.json, from the adapter repository

`docker compose up` runs this first (the `models` service). It can also run on the host (standard
library only):  python3 export/download_models.py
Files that are already there and match are skipped. To build the LoRA from your own trained
adapter instead, use export/convert_lora.sh.
Environment: MODELS_DIR (default ../models), HF_ADAPTER_REPO, OWNER ("uid:gid" to give the files to).
"""

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

MODELS = Path(os.environ["MODELS_DIR"] if "MODELS_DIR" in os.environ else Path(__file__).resolve().parents[2] / "models")
ADAPTER_REPO = os.getenv("HF_ADAPTER_REPO") or "mohamedsamyy/qwen3-genre-adapter"
BASE = ("https://huggingface.co/yuko29hu/Qwen3-4B-Instruct-2507-Q4_K_M-GGUF/resolve/"
        "ec3821c4a649ff0e21ea755fa0e78ec9d93e7f0a/qwen3-4b-instruct-2507-q4_k_m.gguf")
ADAPTER = f"https://huggingface.co/{ADAPTER_REPO}/resolve/main"

FILES = [  # url, path under MODELS, sha256
    (BASE, "gguf/qwen3-4b-instruct-2507-q4_k_m.gguf",
     "01217501dd8c6741c544c32eb0d18b08e27b95475e1270e955da707fa2821e2c"),
    (f"{ADAPTER}/genre-lora-f16.gguf", "gguf/genre-lora-f16.gguf",
     "01842a5571e5440cf7ad280fbaed7fd6e3fc233dd39c2a42f6db514f1c038b17"),
    (f"{ADAPTER}/adapter/genre-lora/classifier_config.json",
     "adapter/genre-lora/classifier_config.json",
     "a21f8d2fbcb66133627ce179ee2daf13d91a664985dc8f4c9d544e558c5bab85"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, expected: str) -> None:
    if path.is_file() and sha256(path) == expected:
        print(f"ok (already there): {path}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as reply, part.open("wb") as out:
        shutil.copyfileobj(reply, out, 1 << 20)
    if sha256(part) != expected:
        part.unlink()
        sys.exit(f"checksum mismatch: {url}")
    part.replace(path)
    print(f"downloaded: {path}", flush=True)


def main() -> None:
    for url, name, expected in FILES:
        fetch(url, MODELS / name, expected)
    (MODELS / "hf").mkdir(exist_ok=True)  # the ingest container's Hugging Face cache
    if owner := os.getenv("OWNER"):  # a container runs as root; the other services do not
        uid, gid = (int(n) for n in owner.split(":"))
        for path in [MODELS, *MODELS.rglob("*")]:
            if path.is_symlink() or (path.parts[len(MODELS.parts):][:1] == ("hf",) and path != MODELS / "hf"):
                continue  # leave links and an existing cache alone
            os.chown(path, uid, gid)


if __name__ == "__main__":
    main()
