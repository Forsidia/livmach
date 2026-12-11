"""XCIST voxel phantom writer (no ctsim needed): the same files ctsim's VoxelPhantom.save_xcist writes.

Format (read by gecatsim/pyfiles/Phantom_Voxelized.py, and by ctsim.phantom.VoxelPhantom.load_xcist):
  <basename>.json with per-material lists mat_name, volumefractionmap_filename, volumefractionmap_datatype,
  cols, rows, slices, x/y/z_size, x/y/z_offset, plus ctsim_grid / ctsim_description / ctsim_provenance;
  one float32 raw "volume fraction" map per material, x fastest, cropped to the material's bounding box.
Offsets follow ctsim's convention (ctsim/phantom.py, verified there against XCIST): XCIST's projector runs
the y axis from +y to -y, so a cropped map's y offset is counted from its last row.
tests/test_xcist_io.py checks that ctsim loads these files back unchanged when ctsim is installed.
"""
import json
import os

import numpy as np


def _offset(start, n, N, axis):
    if axis == "y":
        return start + n - (N - 1) / 2.0
    return (N + 1) / 2.0 - start


class XcistPhantom:
    def __init__(self, shape, spacing, description=""):
        self.shape = tuple(int(s) for s in shape)          # (nz, ny, nx)
        self.spacing = tuple(float(s) for s in spacing)    # (dz, dy, dx) mm
        self.description = description
        self.provenance = {}
        self.maps = []                                     # (material, data [z,y,x] float32, start (z0,y0,x0))
        self._stream = None                                # (folder, basename): add_map writes at once
        self._written = []                                 # streamed: (material, shape, start, filename)

    def stream_to(self, folder, basename):
        """Write each map to `folder` as soon as it is added and keep only its metadata (large regions: the
        maps of fat, muscle and skin each span most of the grid)."""
        os.makedirs(folder, exist_ok=True)
        self._stream = (folder, basename)

    def add_map(self, material, data):
        """Add a full-grid fraction map; stored cropped to its non-zero bounding box. None if empty."""
        data = np.asarray(data, np.float32)
        nz = np.nonzero(data)
        if len(nz[0]) == 0:
            return None
        lo = [int(a.min()) for a in nz]
        hi = [int(a.max()) + 1 for a in nz]
        del nz
        crop = data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        if self._stream:
            folder, basename = self._stream
            s, r, c = crop.shape
            fn = f"{basename}_{len(self._written):02d}_{material}_{c}x{r}x{s}.raw"
            np.ascontiguousarray(crop, np.float32).tofile(os.path.join(folder, fn))
            self._written.append((material, crop.shape, tuple(lo), fn))
            return self._written[-1]
        self.maps.append((material, np.ascontiguousarray(crop), tuple(lo)))
        return self.maps[-1]

    def save(self, folder, basename):
        os.makedirs(folder, exist_ok=True)
        nz, ny, nx = self.shape
        dz, dy, dx = self.spacing
        keys = ["mat_name", "volumefractionmap_filename", "volumefractionmap_datatype", "cols", "rows", "slices",
                "x_size", "y_size", "z_size", "x_offset", "y_offset", "z_offset"]
        vp = {k: [] for k in keys}
        entries = list(self._written)
        if self._stream and os.path.abspath(self._stream[0]) != os.path.abspath(folder):
            raise ValueError("streamed phantom must be saved to the folder it streams to")
        for i, (mat, d, start) in enumerate(self.maps):
            fn = f"{basename}_{len(entries):02d}_{mat}_{d.shape[2]}x{d.shape[1]}x{d.shape[0]}.raw"
            d.astype(np.float32).tofile(os.path.join(folder, fn))
            entries.append((mat, d.shape, start, fn))
        for mat, (s, r, c), (z0, y0, x0), fn in entries:
            for k, v in zip(keys, [mat, fn, "float", c, r, s, dx, dy, dz, _offset(x0, c, nx, "x"),
                                   _offset(y0, r, ny, "y"), _offset(z0, s, nz, "z")]):
                vp[k].append(v)
        out = {"n_materials": len(entries), **vp,
               "ctsim_grid": {"shape_zyx": list(self.shape), "spacing_zyx_mm": list(self.spacing),
                              "axes": "x=patient Left, y=Posterior, z=Superior (DICOM LPS, HFS)",
                              "starts_zyx": [list(e[2]) for e in entries]},
               "ctsim_description": self.description,
               "ctsim_provenance": self.provenance}
        path = os.path.join(folder, basename + ".json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        return path
