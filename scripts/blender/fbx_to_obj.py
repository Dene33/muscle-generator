import json
import re
import sys
from pathlib import Path

import bpy

source, out = sys.argv[sys.argv.index("--") + 1 :][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=source)
graph = bpy.context.evaluated_depsgraph_get()
table = []
for obj in bpy.context.scene.objects:
    if obj.type != "MESH":
        continue
    mesh = obj.evaluated_get(graph).to_mesh()
    mesh.transform(obj.matrix_world)
    mesh.calc_loop_triangles()
    file = re.sub(r"\W+", "_", obj.name).strip("_") + ".obj"
    vertices = [tuple(v.co) for v in mesh.vertices]
    faces = [tuple(t.vertices) for t in mesh.loop_triangles]
    with open(out / file, "w") as f:
        f.write("".join(f"v {x:.6g} {y:.6g} {z:.6g}\n" for x, y, z in vertices))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces))
    table.append(dict(name=obj.name, file=file, vertices=len(vertices), faces=len(faces)))
(out / "index.json").write_text(json.dumps(table, indent=1))
