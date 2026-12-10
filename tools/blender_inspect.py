"""Run inside Blender (headless): list every mesh object in a Z-Anatomy FBX.

    ~/blender/blender -b --factory-startup --python tools/blender_inspect.py -- <file.fbx> <out.json>

Writes [{name, parent_chain, verts, tris, bbox_min, bbox_max}] in world coordinates (Blender units).
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)

dg = bpy.context.evaluated_depsgraph_get()
rows = []
for ob in bpy.context.scene.objects:
    chain, p = [], ob.parent
    while p is not None:
        chain.append(p.name)
        p = p.parent
    row = {"name": ob.name, "type": ob.type, "parents": chain[::-1]}
    if ob.type == "MESH":
        me = ob.evaluated_get(dg).to_mesh()
        mw = ob.matrix_world
        co = [mw @ v.co for v in me.vertices]
        row["verts"] = len(me.vertices)
        row["tris"] = sum(len(p.vertices) - 2 for p in me.polygons)
        if co:
            row["bbox_min"] = [min(c[i] for c in co) for i in range(3)]
            row["bbox_max"] = [max(c[i] for c in co) for i in range(3)]
        ob.evaluated_get(dg).to_mesh_clear()
    rows.append(row)

with open(out, "w") as f:
    json.dump(rows, f, indent=0)
print(f"[inspect] {src}: {len(rows)} objects -> {out}")
