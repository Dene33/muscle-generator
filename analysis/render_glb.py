"""Render a .glb from four sides with Cycles on the CPU. blender -b --factory-startup -P render_glb.py -- <file.glb> <camera.json> <out_prefix> [show]
show: 'volumes' (bones + muscle volumes) or 'lines' (bones + muscle lines with thickness)."""
import bpy, sys, json, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; glb, camf, out = a[:3]; show = a[3] if len(a) > 3 else 'volumes'
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.context.scene.objects):
    n = o.name
    if (show == 'volumes' and n.startswith('line_')) or (show == 'lines' and n.startswith('muscle_')): bpy.data.objects.remove(o, do_unlink=True)
C = json.load(open(camf)); g2b = lambda v: Vector((v[0], -v[2], v[1]))   # glTF is Y-up; Blender's importer turns it Z-up
c = g2b(C['center']); up = g2b(C['up']).normalized(); size = C['size']
S = bpy.context.scene; S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 24; S.cycles.use_denoising = False
S.render.resolution_x, S.render.resolution_y = 700, 1000; S.render.film_transparent = False
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .35
S.view_settings.view_transform = 'Standard'
ref = Vector((1, 0, 0)) if abs(up.x) < .9 else Vector((0, 1, 0)); side = (ref - up * ref.dot(up)).normalized(); fwd = up.cross(side)
cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = size * 1.15; co = bpy.data.objects.new('cam', cam); S.collection.objects.link(co); S.camera = co
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 4.5; so = bpy.data.objects.new('sun', sun); S.collection.objects.link(so)
for k, (name, d) in enumerate([('a', side), ('b', fwd), ('c', -side), ('d', -fwd)]):
    co.location = c + d * size * 2
    co.rotation_euler = (c - co.location).to_track_quat('-Z', 'Y').to_euler()
    m = co.rotation_euler.to_matrix(); y = m.col[1]
    co.rotation_euler = (c - co.location).to_track_quat('-Z', 'Y').to_euler()
    # roll the camera so that 'up' points up in the image
    from mathutils import Matrix
    z = -(c - co.location).normalized(); x = up.cross(z).normalized(); yv = z.cross(x)
    co.matrix_world = Matrix(((x[0], yv[0], z[0], co.location[0]), (x[1], yv[1], z[1], co.location[1]), (x[2], yv[2], z[2], co.location[2]), (0, 0, 0, 1)))
    so.matrix_world = co.matrix_world.copy()
    S.render.filepath = f'{out}_{show}_{name}.png'; bpy.ops.render.render(write_still=True)
print('rendered', out)
