import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

glb, camera_file, prefix, show = sys.argv[sys.argv.index("--") + 1 :][:4]
hide = "line_" if show == "volumes" else "muscle_"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for obj in list(bpy.context.scene.objects):
    if obj.name.startswith(hide):
        bpy.data.objects.remove(obj, do_unlink=True)


def to_blender(v):
    return Vector((v[0], -v[2], v[1]))


view = json.loads(Path(camera_file).read_text())
centre, up, size = to_blender(view["center"]), to_blender(view["up"]).normalized(), view["size"]
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 24
scene.cycles.seed = 0
scene.cycles.use_denoising = False
scene.render.resolution_x, scene.render.resolution_y = 700, 1000
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.35
scene.view_settings.view_transform = "Standard"
reference = Vector((1, 0, 0)) if abs(up.x) < 0.9 else Vector((0, 1, 0))
side = (reference - up * reference.dot(up)).normalized()
front = up.cross(side)
camera = bpy.data.cameras.new("camera")
camera.type = "ORTHO"
camera.ortho_scale = size * 1.15
camera_obj = bpy.data.objects.new("camera", camera)
scene.collection.objects.link(camera_obj)
scene.camera = camera_obj
sun_obj = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun_obj.data.energy = 4.5
scene.collection.objects.link(sun_obj)
for name, direction in (("a", side), ("b", front), ("c", -side), ("d", -front)):
    eye = centre + direction * size * 2
    z = -(centre - eye).normalized()
    x = up.cross(z).normalized()
    y = z.cross(x)
    camera_obj.matrix_world = Matrix(
        ((x[0], y[0], z[0], eye[0]), (x[1], y[1], z[1], eye[1]), (x[2], y[2], z[2], eye[2]), (0, 0, 0, 1))
    )
    sun_obj.matrix_world = camera_obj.matrix_world.copy()
    scene.render.filepath = f"{prefix}_{show}_{name}.png"
    bpy.ops.render.render(write_still=True)
