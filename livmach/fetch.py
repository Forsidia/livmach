"""Download the Z-Anatomy FBX system models (CC-BY-SA 4.0) and verify their SHA-256."""
import hashlib
import os
import urllib.request

from . import FBX_DIR
from .catalog import ORGANS, REPO_RAW, SOURCE_FILES


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(log=print):
    os.makedirs(FBX_DIR, exist_ok=True)
    needed = sorted({o["file"] for o in ORGANS})
    for name in needed:
        rel, digest = SOURCE_FILES[name]
        path = os.path.join(FBX_DIR, name + ".fbx")
        if os.path.exists(path) and (digest is None or sha256(path) == digest):
            log(f"[fetch] ok      {name}")
            continue
        log(f"[fetch] get     {name}")
        tmp = path + ".part"
        urllib.request.urlretrieve(REPO_RAW + rel, tmp)
        got = sha256(tmp)
        if digest and got != digest:
            os.remove(tmp)
            raise RuntimeError(f"{name}: SHA-256 mismatch ({got})")
        os.replace(tmp, path)
    return FBX_DIR
