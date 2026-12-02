"""Convert downloaded muscle-shape files to one OBJ per object in data/volumes/<body>/ with an index.json.
python -I convert_volumes.py 3ds <file.3ds> <outdir>      (own reader: object names, vertices 0x4110, faces 0x4120)
blender -b --factory-startup -P convert_volumes.py -- fbx <file.fbx> <outdir>"""
import sys, struct, json, pathlib, re
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
kind, src, out = args[0], args[1], pathlib.Path(args[2]); out.mkdir(parents=True, exist_ok=True)
def write_obj(name, V, F, idx):
    fn = re.sub(r'\W+', '_', name).strip('_') + '.obj'
    with open(out / fn, 'w') as o:
        o.write(''.join(f'v {x:.6g} {y:.6g} {z:.6g}\n' for x, y, z in V)); o.write(''.join(f'f {a+1} {b+1} {c+1}\n' for a, b, c in F))
    idx.append(dict(name=name, file=fn, vertices=len(V), faces=len(F)))
idx = []
if kind == '3ds':
    b = open(src, 'rb').read(); objs = []
    def walk(o, end):
        while o + 6 <= end:
            i, l = struct.unpack_from('<HI', b, o)
            if l < 6 or o + l > end: break
            if i in (0x4D4D, 0x3D3D, 0x4100): walk(o + 6, o + l)
            elif i == 0x4000:
                j = b.index(b'\0', o + 6); objs.append([b[o + 6:j].decode('latin1'), [], []]); walk(j + 1, o + l)
            elif i == 0x4110:
                n = struct.unpack_from('<H', b, o + 6)[0]; objs[-1][1] = list(struct.iter_unpack('<3f', b[o + 8:o + 8 + 12 * n]))
            elif i == 0x4120:
                n = struct.unpack_from('<H', b, o + 6)[0]; objs[-1][2] = [f[:3] for f in struct.iter_unpack('<4H', b[o + 8:o + 8 + 8 * n])]
            o += l
    walk(0, len(b)); seen = {}
    for name, V, F in objs:
        if not V or not F: continue
        k = seen.get(name, 0); seen[name] = k + 1
        write_obj(name if k == 0 else f'{name}_{k}', V, F, idx)
elif kind == 'fbx':
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=src)
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in bpy.context.scene.objects:
        if ob.type != 'MESH': continue
        me = ob.evaluated_get(dg).to_mesh(); me.transform(ob.matrix_world); me.calc_loop_triangles()
        write_obj(ob.name, [tuple(v.co) for v in me.vertices], [tuple(t.vertices) for t in me.loop_triangles], idx)
json.dump(idx, open(out / 'index.json', 'w'), indent=1); print(len(idx), 'objects ->', out)
