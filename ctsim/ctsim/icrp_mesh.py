"""
ICRP Publication 145 adult mesh-type reference computational phantoms (MRCP):
loading the tetrahedral mesh and the per-organ materials.

Source: ICRP, 2020. Adult mesh-type reference computational phantoms. ICRP Publication 145.
Ann. ICRP 49(3). Electronic files: https://www.icrp.org/docs/P145%20Electronic%20files.zip

Files used (per phantom, AM = adult male, AF = adult female):
  Phantom_data/MRCP_AM/MRCP_AM.node   tetgen nodes:  "<id> <x> <y> <z>"   (cm)
  Phantom_data/MRCP_AM/MRCP_AM.ele    tetgen tets:   "<id> <n1> <n2> <n3> <n4> <organ id>"
  mc/MC_examples/phantoms/MRCP-AM.material   (from MC_examples/MRCP_PHITS.zip)
      per organ id: "$ <Name> <density> g/cm3", "MAT[<organ id>]", then "<Z*1000> -<mass fraction>" lines
The parsed mesh is cached as a .npz next to the source (first parse ~30 s, then <1 s).
"""
import os
import re

import numpy as np


def _read_numeric_table(path, ncols):
    """Fast whitespace table reader: drops the header line and '#' comment lines."""
    with open(path, "rb") as f:
        f.readline()                       # header: count, dim, attrs
        body = f.read()
    body = re.sub(rb"#[^\n]*", b"", body)
    arr = np.array(body.split(), dtype=np.float64)
    return arr.reshape(-1, ncols)


def load_mesh(root, phantom="AM", cache_dir=None):
    """Returns nodes (N,3) float32 in **mm** (ICRP frame), tets (M,4) int32 node indices,
    organ (M,) int32 organ ids."""
    src = os.path.join(root, "Phantom_data", f"MRCP_{phantom}")
    cache_dir = cache_dir or src
    cache = os.path.join(cache_dir, f"MRCP_{phantom}_mesh_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["nodes"], z["tets"], z["organ"]
    nd = _read_numeric_table(os.path.join(src, f"MRCP_{phantom}.node"), 4)
    el = _read_numeric_table(os.path.join(src, f"MRCP_{phantom}.ele"), 6).astype(np.int64)
    ids = nd[:, 0].astype(np.int64)
    nodes = np.zeros((ids.max() + 1, 3), np.float32)
    nodes[ids] = (nd[:, 1:4] * 10.0).astype(np.float32)          # cm -> mm
    tets = el[:, 1:5].astype(np.int32)
    organ = el[:, 5].astype(np.int32)
    np.savez(cache, nodes=nodes, tets=tets, organ=organ)
    return nodes, tets, organ


def load_materials(root, phantom="AM"):
    """{organ_id: {"name", "density", "elements": {Z: mass_fraction}}} from the PHITS material file."""
    path = os.path.join(root, "mc", "MC_examples", "phantoms", f"MRCP-{phantom}.material")
    out, cur, name, dens = {}, None, None, None
    for line in open(path):
        s = line.strip()
        m = re.match(r"^\$\s+(\S+)\s+([0-9.]+)\s*g/cm3", s)
        if m:
            name, dens = m.group(1), float(m.group(2))
            continue
        m = re.match(r"^MAT\[(\d+)\]", s)
        if m:
            cur = int(m.group(1))
            out[cur] = {"name": name, "density": dens, "elements": {}}
            continue
        m = re.match(r"^(\d+)\s+(-?[0-9.eE+-]+)$", s)
        if m and cur is not None:
            zaid, frac = int(m.group(1)), abs(float(m.group(2)))
            if frac > 0:
                out[cur]["elements"][zaid // 1000] = frac
            continue
        if s.startswith("mt"):
            cur = None
    return out
