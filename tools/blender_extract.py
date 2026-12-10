"""Run inside Blender (headless): pull the catalogue's organs out of the Z-Anatomy FBX files.

    ~/blender/blender -b --factory-startup --python tools/blender_extract.py -- <request.json>

request.json (written by livmach.extract):
  {"fbx_dir": ..., "out_dir": ..., "organs": [catalogue entries, see livmach/catalog.py]}

For every organ, writes <out_dir>/<key>.npz:
  verts  float32 (n,3)  world coordinates in mm (Z-Anatomy frame = DICOM LPS: +x Left, +y Posterior, +z Superior;
                        z = 0 at the soles)
  faces  int32  (m,3)   triangles
  part   int32  (m,)    index of the source object of each triangle
  parts  str            JSON list of [object name, triangles, boundary edges] for every source object
"""
import json
import os
import re
import sys

import bpy
import numpy as np

req = json.load(open(sys.argv[sys.argv.index("--") + 1]))
os.makedirs(req["out_dir"], exist_ok=True)
MARKER = re.compile(r"\.(j|t|i|or|ol|er|el)$")   # labels, muscle origin/insertion patches


def ancestors(ob):
    p = ob.parent
    while p is not None:
        yield p.name
        p = p.parent


def selected(ob, organ):
    if ob.type != "MESH" or MARKER.search(ob.name):
        return False
    if any(re.search(x, ob.name) for x in organ["exclude"]):
        return False
    if any(re.fullmatch(x, ob.name) for x in organ["names"]):
        return True
    return any(re.fullmatch(x, a) for x in organ["under"] for a in ancestors(ob))


def mesh_arrays(ob, dg):
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    # boundary edges (edges used by exactly one polygon): 0 for a closed surface
    le = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("edge_index", le)
    use = np.bincount(le, minlength=len(me.edges))
    boundary = int((use == 1).sum())
    M = np.array(ob.matrix_world, np.float64)
    co = co.reshape(-1, 3).astype(np.float64)
    co = co @ M[:3, :3].T + M[:3, 3]
    ev.to_mesh_clear()
    return (co * 1000.0).astype(np.float32), tri.reshape(-1, 3), boundary


by_file = {}
for organ in req["organs"]:
    by_file.setdefault(organ["file"], []).append(organ)

for fbx, organs in by_file.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.join(req["fbx_dir"], fbx + ".fbx"))
    dg = bpy.context.evaluated_depsgraph_get()
    objs = [ob for ob in bpy.context.scene.objects if ob.type == "MESH"]
    for organ in organs:
        V, F, P, parts, off = [], [], [], [], 0
        for ob in objs:
            if not selected(ob, organ):
                continue
            co, tri, boundary = mesh_arrays(ob, dg)
            if len(tri) < 4:
                continue
            V.append(co); F.append(tri + off); P.append(np.full(len(tri), len(parts), np.int32))
            parts.append([ob.name, int(len(tri)), boundary])
            off += len(co)
        if not parts:
            print(f"[extract] WARNING {organ['key']}: no objects matched")
            continue
        np.savez(os.path.join(req["out_dir"], organ["key"] + ".npz"), verts=np.concatenate(V),
                 faces=np.concatenate(F), part=np.concatenate(P), parts=json.dumps(parts))
        print(f"[extract] {organ['key']:22s} {len(parts):4d} objects {sum(p[1] for p in parts):8d} tris "
              f"({sum(1 for p in parts if p[2])} open)")
