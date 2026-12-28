"""Run Blender headless to pull the catalogue's organs out of the FBX files (tools/blender_extract.py)."""
import json
import os
import subprocess
import tempfile

from . import BLENDER, EXTRACT_DIR, FBX_DIR, ROOT
from .catalog import ORGANS


def extract(keys=None, log=print):
    organs = [o for o in ORGANS if (keys is None or o["key"] in keys) and o["file"]]   # procedural: built later
    if not os.path.exists(BLENDER):
        raise FileNotFoundError(f"Blender not found at {BLENDER} (set LIVMACH_BLENDER)")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"fbx_dir": FBX_DIR, "out_dir": EXTRACT_DIR, "organs": organs}, f)
        req = f.name
    try:
        cmd = [BLENDER, "-b", "--factory-startup", "--python",
               os.path.join(ROOT, "tools", "blender_extract.py"), "--", req]
        p = subprocess.run(cmd, capture_output=True, text=True)
        for line in p.stdout.splitlines():
            if line.startswith("[extract]"):
                log(line)
        if p.returncode != 0 or "Traceback" in p.stderr + p.stdout:
            raise RuntimeError("Blender extraction failed:\n" + (p.stderr or p.stdout)[-3000:])
    finally:
        os.remove(req)
    return EXTRACT_DIR
