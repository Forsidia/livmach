"""
VoxelPhantom: an in-memory representation of an XCIST voxelized phantom.

XCIST voxelized phantom format (read by gecatsim/pyfiles/Phantom_Voxelized.py):
  a .json file with per-material lists
    mat_name, volumefractionmap_filename, volumefractionmap_datatype,
    cols, rows, slices, x_size, y_size, z_size, x_offset, y_offset, z_offset
  and one raw file per material holding the "volume fraction" map
  (x fastest, then y, then z).  XCIST multiplies the map by the material's
  linear attenuation coefficient at nominal density (from the material file),
  so a value of 0.5 means "half the nominal density of this material".
  The *_offset values are the 1-based index coordinates of the scanner
  isocentre relative to the map's own first voxel -- BUT XCIST's C projector
  stores the y (row) axis running from +y to -y (DD3Proj: "z fastest (start -),
  then x (start -), then y (start +)") while applying the offset along +y.
  For a full-grid map this cancels out (the recon uses the same convention), but
  a cropped map's y offset must be counted from the map's *last* row:
      x_offset = (NX+1)/2 - x0            z_offset = (NZ+1)/2 - z0
      y_offset = y0 + ny - (NY-1)/2       (== (NY+1)/2 - y0 when y0=0, ny=NY)
  Verified by tools/test_offset_convention.py and by the official XCIST chest
  phantom, whose exclusive binary maps tile with zero overlap only under this
  reading (devlog/2026-12-06.md, issue #1).

Here every material map lives on one *global* grid (shape nz, ny, nx with one
isotropic-or-not spacing), and each map is stored only inside its bounding box
(this is exactly what the official XCIST phantoms do to save memory).
Extra keys ("ctsim_grid", "ctsim_description", ...) are added to the json;
XCIST ignores keys it does not read.
"""
import json
import os

import numpy as np


def worker_count(reserve=2):
    """CPU workers to use: all cores minus `reserve` (default 2) so the desktop stays responsive.
    Override with the CTSIM_WORKERS environment variable."""
    env = os.environ.get("CTSIM_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 1) - reserve)


def xcist_offset_from_start(start, n, N, axis):
    """XCIST json *_offset for a map of n voxels starting at global index `start`
    on a global axis of N voxels (see module docstring for the y-axis quirk)."""
    if axis == "y":
        return start + n - (N - 1) / 2.0
    return (N + 1) / 2.0 - start


def xcist_start_from_offset(offset, n, N, axis):
    """Inverse of xcist_offset_from_start: global start index of a map from its json offset."""
    if axis == "y":
        return int(round(offset - n + (N - 1) / 2.0))
    return int(round((N + 1) / 2.0 - offset))


class MaterialMap:
    def __init__(self, material, data, start):
        self.material = material            # XCIST material file name, e.g. "ncat_dry_rib"
        self.data = np.ascontiguousarray(data, dtype=np.float32)   # [z, y, x] inside bbox
        self.start = tuple(int(s) for s in start)                  # (z0, y0, x0) in global grid

    @property
    def stop(self):
        return tuple(s + n for s, n in zip(self.start, self.data.shape))


class VoxelPhantom:
    def __init__(self, shape, spacing, description=""):
        self.shape = tuple(int(s) for s in shape)          # (nz, ny, nx)
        self.spacing = tuple(float(s) for s in spacing)    # (dz, dy, dx) in mm
        self.maps = []
        self.description = description
        self.provenance = {}

    # ------------------------------------------------------------------ geometry
    def axis_coords(self, axis):
        """Voxel-centre coordinates (mm) along axis 0=z, 1=y, 2=x."""
        n, d = self.shape[axis], self.spacing[axis]
        return (np.arange(n) - (n - 1) / 2.0) * d

    def extent_mm(self, axis):
        c = self.axis_coords(axis)
        return c[0] - self.spacing[axis] / 2, c[-1] + self.spacing[axis] / 2

    def index_of(self, coord_mm, axis):
        n, d = self.shape[axis], self.spacing[axis]
        return coord_mm / d + (n - 1) / 2.0

    # ------------------------------------------------------------------ maps
    def add_map(self, material, data, start=(0, 0, 0), crop=True):
        data = np.asarray(data, dtype=np.float32)
        if crop:
            nz = np.nonzero(data)
            if len(nz[0]) == 0:
                return None
            lo = [int(a.min()) for a in nz]
            hi = [int(a.max()) + 1 for a in nz]
            data = data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            start = tuple(s + l for s, l in zip(start, lo))
        m = MaterialMap(material, data, start)
        self.maps.append(m)
        return m

    def materials(self):
        return [m.material for m in self.maps]

    def dense(self, idx, dtype=np.float32):
        out = np.zeros(self.shape, dtype=dtype)
        m = self.maps[idx]
        (z0, y0, x0), (z1, y1, x1) = m.start, m.stop
        out[z0:z1, y0:y1, x0:x1] = m.data
        return out

    def mu_volume(self, mu_per_material, downsample=1):
        """Linear attenuation (1/mm) volume = sum_m fraction_m * mu_m.  Ground truth for validation."""
        ds = int(downsample)
        shp = tuple(s // ds for s in self.shape)
        out = np.zeros(shp, dtype=np.float32)
        for m in self.maps:
            (z0, y0, x0), (z1, y1, x1) = m.start, m.stop
            # accumulate at full res in a padded block aligned to ds, then block-average
            bz0, by0, bx0 = (z0 // ds) * ds, (y0 // ds) * ds, (x0 // ds) * ds
            bz1 = min(-(-z1 // ds) * ds, shp[0] * ds)
            by1 = min(-(-y1 // ds) * ds, shp[1] * ds)
            bx1 = min(-(-x1 // ds) * ds, shp[2] * ds)
            blk = np.zeros((bz1 - bz0, by1 - by0, bx1 - bx0), np.float32)
            src = m.data[:bz1 - z0, :by1 - y0, :bx1 - x0]
            blk[z0 - bz0:z0 - bz0 + src.shape[0], y0 - by0:y0 - by0 + src.shape[1],
                x0 - bx0:x0 - bx0 + src.shape[2]] = src
            if ds > 1:
                blk = blk.reshape(blk.shape[0] // ds, ds, blk.shape[1] // ds, ds,
                                  blk.shape[2] // ds, ds).mean(axis=(1, 3, 5))
            out[bz0 // ds:bz0 // ds + blk.shape[0], by0 // ds:by0 // ds + blk.shape[1],
                bx0 // ds:bx0 // ds + blk.shape[2]] += blk * float(mu_per_material[m.material])
        return out

    # ------------------------------------------------------------------ XCIST I/O
    def save_xcist(self, folder, basename):
        """Write <folder>/<basename>.json plus one float32 raw map per material."""
        os.makedirs(folder, exist_ok=True)
        nz, ny, nx = self.shape
        dz, dy, dx = self.spacing
        vp = {k: [] for k in ["mat_name", "volumefractionmap_filename", "volumefractionmap_datatype",
                              "cols", "rows", "slices", "x_size", "y_size", "z_size",
                              "x_offset", "y_offset", "z_offset"]}
        for i, m in enumerate(self.maps):
            s, r, c = m.data.shape
            z0, y0, x0 = m.start
            fn = f"{basename}_{i:02d}_{m.material}_{c}x{r}x{s}.raw"
            m.data.astype(np.float32).tofile(os.path.join(folder, fn))
            vp["mat_name"].append(m.material)
            vp["volumefractionmap_filename"].append(fn)
            vp["volumefractionmap_datatype"].append("float")
            vp["cols"].append(c); vp["rows"].append(r); vp["slices"].append(s)
            vp["x_size"].append(dx); vp["y_size"].append(dy); vp["z_size"].append(dz)
            vp["x_offset"].append(xcist_offset_from_start(x0, c, nx, "x"))
            vp["y_offset"].append(xcist_offset_from_start(y0, r, ny, "y"))
            vp["z_offset"].append(xcist_offset_from_start(z0, s, nz, "z"))
        out = {"n_materials": len(self.maps), **vp,
               "ctsim_grid": {"shape_zyx": list(self.shape), "spacing_zyx_mm": list(self.spacing),
                              "axes": "x=patient Left, y=Posterior, z=Superior (DICOM LPS, HFS)",
                              "starts_zyx": [list(m.start) for m in self.maps]},
               "ctsim_description": self.description,
               "ctsim_provenance": self.provenance}
        path = os.path.join(folder, basename + ".json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        return path

    @classmethod
    def load_xcist(cls, json_path):
        with open(json_path) as f:
            vp = json.load(f)
        g = vp.get("ctsim_grid")
        if g is None:
            raise ValueError("not a ctsim phantom (missing ctsim_grid); use the build_* modules")
        ph = cls(g["shape_zyx"], g["spacing_zyx_mm"], vp.get("ctsim_description", ""))
        ph.provenance = vp.get("ctsim_provenance", {})
        folder = os.path.dirname(os.path.abspath(json_path))
        for i in range(vp["n_materials"]):
            shp = (vp["slices"][i], vp["rows"][i], vp["cols"][i])
            data = np.fromfile(os.path.join(folder, vp["volumefractionmap_filename"][i]),
                               dtype=np.float32).reshape(shp)
            ph.maps.append(MaterialMap(vp["mat_name"][i], data, g["starts_zyx"][i]))
        return ph
