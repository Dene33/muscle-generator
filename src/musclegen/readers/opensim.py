import collections
import re
from collections.abc import Callable
from pathlib import Path, PurePath
from xml.etree.ElementTree import Element

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..geometry import apply, axis_rotation, euler_xyz, transform
from ..leg import Dof, Joint, Model, Muscle, PathPoint
from ..meshio import file_index, load
from ..xmltools import first_num, nums, parse

SPLINES = {"SimmSpline", "NaturalCubicSpline", "GCVSpline", "natCubicSpline"}
FUNCTIONS = SPLINES | {
    "Constant",
    "LinearFunction",
    "PiecewiseLinearFunction",
    "PolynomialFunction",
    "MultiplierFunction",
}
PATH_POINTS = {
    "PathPoint",
    "ConditionalPathPoint",
    "MovingPathPoint",
    "MusclePoint",
    "MuscleViaPoint",
    "MovingMusclePoint",
}
FIXED_POINTS = {"PathPoint", "MusclePoint"}

Function = Callable[[float], float]


def identity(x: float) -> float:
    return x


def function(element: Element | None) -> Function:
    if element is None:
        return identity
    for node in element.iter():
        tag = node.tag
        if tag == "Constant":
            value = float((node.findtext("value") or "0").split()[0])
            return lambda x: value
        if tag == "LinearFunction":
            a, b = nums(node.findtext("coefficients"))[:2]
            return lambda x: a * x + b
        if tag in SPLINES:
            xs, ys = nums(node.findtext("x")), nums(node.findtext("y"))
            if len(xs) < 2:
                return lambda x: float(ys[0])
            spline = CubicSpline(xs, ys, bc_type="natural", extrapolate=True)
            return lambda x: float(spline(x))
        if tag == "PiecewiseLinearFunction":
            xs, ys = nums(node.findtext("x")), nums(node.findtext("y"))
            return lambda x: float(np.interp(x, xs, ys))
        if tag == "PolynomialFunction":
            coefficients = nums(node.findtext("coefficients"))
            return lambda x: float(np.polyval(coefficients, x))
        if tag == "MultiplierFunction":
            inner, scale = function(node.find("function")), float(node.findtext("scale") or 1)
            return lambda x: scale * inner(x)
    return identity


JointFunction = Callable[[dict[str, float]], np.ndarray]


def spatial_transform(joint: Element) -> tuple[JointFunction, list[Dof]]:
    axes = []
    for axis_el in joint.iter("TransformAxis"):
        name = axis_el.get("name") or ""
        flag = (axis_el.findtext("is_rotation") or "").strip()
        is_rotation = flag == "true" if flag else (name.startswith("rotation") or re.match(r"^r\d", name) is not None)
        coordinates = (axis_el.findtext("coordinates") or axis_el.findtext("coordinate") or "").split()
        axis = nums(axis_el.findtext("axis"))
        f = function(axis_el.find("function"))
        if axis_el.find("function") is None:
            for child in axis_el:
                if child.tag in FUNCTIONS:
                    f = function(child)
        axes.append((is_rotation, axis, coordinates, f))

    def pose(q: dict[str, float]) -> np.ndarray:
        rotation, translation = np.eye(3), np.zeros(3)
        for is_rotation, axis, coordinates, f in axes:
            if axis is None:
                continue
            value = f(q.get(coordinates[0], 0.0)) if coordinates else f(0.0)
            if is_rotation:
                rotation = rotation @ axis_rotation(axis, value)
            else:
                translation = translation + axis / max(np.linalg.norm(axis), 1e-12) * value
        return transform(rotation, translation)

    dofs = [Dof(c[0], r, a.tolist()) for r, a, c, _ in axes if c and a is not None]
    return pose, dofs


def joint_function(joint: Element) -> tuple[JointFunction, list[Dof]]:
    if joint.tag == "CustomJoint":
        return spatial_transform(joint)
    if joint.tag == "PinJoint":
        names = [c.get("name") for c in joint.iter("Coordinate")]

        def pose(q: dict[str, float]) -> np.ndarray:
            return transform(axis_rotation(np.array([0, 0, 1.0]), q.get(names[0], 0.0) if names else 0.0))

        return pose, [Dof(names[0], True, [0, 0, 1])] if names else []
    return lambda q: np.eye(4), []


def last_component(text: str | None) -> str:
    return (text or "").strip().split("/")[-1]


def joint_elements(root: Element, version: int) -> list[tuple[str, str, str, np.ndarray, np.ndarray, Element]]:
    out = []
    if version >= 40000:
        for joint_set in root.iter("JointSet"):
            for objects in joint_set.findall("objects"):
                for joint in objects:
                    frames = {}
                    for frame in joint.findall("frames/PhysicalOffsetFrame"):
                        parent = last_component(
                            frame.findtext("socket_parent") or frame.findtext("socket_parent_frame")
                        )
                        offset = transform(
                            euler_xyz(nums(frame.findtext("orientation"))), nums(frame.findtext("translation"))
                        )
                        frames[frame.get("name")] = (parent, offset)

                    def side(tag: str, joint=joint, frames=frames) -> tuple[str, np.ndarray]:
                        name = last_component(joint.findtext(tag))
                        return frames.get(name, (name, np.eye(4)))

                    (parent, x_parent), (child, x_child) = side("socket_parent_frame"), side("socket_child_frame")
                    out.append((joint.get("name"), parent, child, x_parent, x_child, joint))
        return out
    for body in root.iter("Body"):
        holder = body.find("Joint")
        if holder is None or len(holder) == 0:
            continue
        joint = holder[0]
        parent = (joint.findtext("parent_body") or "").strip()
        if not parent:
            continue
        x_parent = transform(
            euler_xyz(nums(joint.findtext("orientation_in_parent"))), nums(joint.findtext("location_in_parent"))
        )
        x_child = transform(euler_xyz(nums(joint.findtext("orientation"))), nums(joint.findtext("location")))
        out.append((joint.get("name"), parent, body.get("name"), x_parent, x_child, joint))
    return out


def coordinates(root: Element) -> dict[str, dict]:
    out = {}
    for c in root.iter("Coordinate"):
        r, d = nums(c.findtext("range")), nums(c.findtext("default_value"))
        out[c.get("name")] = dict(
            range=None if r is None else r[:2].tolist(),
            default=float(d[0]) if d is not None else 0.0,
            locked=(c.findtext("locked") or "").strip() == "true",
        )
    return out


def muscle_elements(root: Element) -> list[tuple[Element, Element]]:
    out = []
    for m in root.iter():
        if "Muscle" not in m.tag or m.tag.endswith(("Set", "Point", "Wrap")):
            continue
        path = m.find("GeometryPath")
        if path is None and (m.find("PathPointSet") is not None or m.find("MusclePointSet") is not None):
            path = m
        if path is not None:
            out.append((m, path))
    return out


def path_point_elements(path: Element) -> list[tuple[str, np.ndarray | None, bool]]:
    return [
        (
            last_component(x.findtext("body") or x.findtext("socket_parent_frame")),
            nums(x.findtext("location")),
            x.tag not in FIXED_POINTS,
        )
        for x in path.iter()
        if x.tag in PATH_POINTS
    ]


def body_meshes(root: Element) -> dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
    out = collections.defaultdict(list)
    for body in root.iter("Body"):
        name = body.get("name")
        visible = body.find("VisibleObject")
        if visible is not None:
            scale0 = nums(visible.findtext("scale_factors"))
            scale0 = np.ones(3) if scale0 is None else scale0
            for f in (visible.findtext("geometry_files") or "").split():
                out[name].append((f, scale0, np.eye(3), np.zeros(3)))
            for geometry in visible.iter("DisplayGeometry"):
                f = (geometry.findtext("geometry_file") or "").strip()
                if not f:
                    continue
                scale = nums(geometry.findtext("scale_factors"))
                pose = nums(geometry.findtext("transform"))
                pose = np.zeros(6) if pose is None else pose
                rotation = Rotation.from_euler("XYZ", pose[:3]).as_matrix()
                out[name].append((f, (np.ones(3) if scale is None else scale) * scale0, rotation, pose[3:]))

        def attached(node: Element, rotation: np.ndarray, translation: np.ndarray, name=name) -> None:
            geometry = node.find("attached_geometry")
            for mesh in geometry.iter("Mesh") if geometry is not None else []:
                f = (mesh.findtext("mesh_file") or "").strip()
                scale = nums(mesh.findtext("scale_factors"))
                if f:
                    out[name].append((f, np.ones(3) if scale is None else scale, rotation, translation))
            for frame in node.findall("components/PhysicalOffsetFrame"):
                t, o = nums(frame.findtext("translation")), nums(frame.findtext("orientation"))
                t = np.zeros(3) if t is None else t
                o = np.zeros(3) if o is None else o
                attached(frame, rotation @ Rotation.from_euler("XYZ", o).as_matrix(), translation + rotation @ t)

        attached(body, np.eye(3), np.zeros(3))
    return out


def read(path: Path) -> Model:
    root = parse(path)
    version = int(root.get("Version") or 0)
    coords = coordinates(root)
    q = {name: c["default"] for name, c in coords.items()}
    joints = [(*j[:5], *joint_function(j[5]), j[5].tag) for j in joint_elements(root, version)]
    bodies = sorted({b.get("name") for b in root.iter("Body")} | ({"ground"} if version >= 40000 else set()))
    world = {"ground": np.eye(4)}
    children = {j[2] for j in joints}
    for body in bodies:
        if body not in children:
            world.setdefault(body, np.eye(4))
    parent = {}
    for _ in range(len(joints) + 2):
        for _, p, c, x_parent, x_child, pose, _, _ in joints:
            if p in world and c not in world:
                world[c] = world[p] @ x_parent @ pose(q) @ np.linalg.inv(x_child)
                parent[c] = p
    joint_rows = []
    for name, p, c, x_parent, x_child, _, dofs, tag in joints:
        if c not in world or p not in world:
            continue
        frame = world[p] @ x_parent
        joint_rows.append(
            Joint(
                name=name,
                parent=p,
                child=c,
                type=tag,
                origin=(world[c] @ x_child)[:3, 3].tolist(),
                dofs=[
                    Dof(
                        d.coordinate,
                        d.rotation,
                        d.axis,
                        (frame[:3, :3] @ np.array(d.axis)).tolist(),
                        *(coords.get(d.coordinate, {}).get(k) for k in ("range", "default", "locked")),
                    )
                    for d in dofs
                ],
            )
        )
    muscles = []
    for m, path_el in muscle_elements(root):
        points = [
            PathPoint(bone, loc.tolist(), (world[bone] @ np.r_[loc, 1])[:3].tolist(), conditional)
            for bone, loc, conditional in path_point_elements(path_el)
            if loc is not None and bone in world
        ]
        if len(points) < 2:
            continue
        wraps = [
            w.findtext("wrap_object") or w.findtext("wrapobject")
            for w in m.iter()
            if w.tag in ("PathWrap", "MuscleWrap")
        ]
        muscles.append(
            Muscle(
                name=m.get("name"),
                path=points,
                max_force=first_num(m, "max_isometric_force"),
                optimal_fiber_length=first_num(m, "optimal_fiber_length"),
                tendon_slack_length=first_num(m, "tendon_slack_length"),
                pennation=first_num(m, "pennation_angle_at_optimal") or first_num(m, "pennation_angle"),
                wraps=[w.strip() for w in wraps if w],
            )
        )
    disk = file_index(path.parent, path.parent.parent)
    meshes = collections.defaultdict(list)
    for body, entries in body_meshes(root).items():
        if body not in world:
            continue
        for f, scale, rotation, translation in entries:
            found = disk.get(PurePath(f.replace("\\", "/")).name.lower())
            if found is None:
                continue
            try:
                vertices, faces = load(found)
            except Exception:
                continue
            vertices = (vertices * scale) @ rotation.T + translation
            meshes[body].append((apply(world[body], vertices), faces))
    return Model(sorted(world), parent, joint_rows, muscles, dict(meshes), world)


def inventory(path: Path) -> dict:
    root = parse(path)
    muscles = muscle_elements(root)
    names = [m.get("name") or "" for m, _ in muscles]
    meshes = {f for entries in body_meshes(root).values() for f, *_ in entries}
    disk = file_index(path.parent, path.parent.parent)
    forces = [first_num(m, "max_isometric_force") for m, _ in muscles]
    forces = [f for f in forces if f is not None]
    return dict(
        version=root.get("Version"),
        bodies=len(list(root.iter("Body"))),
        free_coordinates=sum(1 for c in coordinates(root).values() if c["range"] is not None and not c["locked"]),
        muscles=len(muscles),
        left_named=sum(1 for n in names if re.search(r"(_l$|^l_|_L$|left)", n)),
        path_points=sum(len(path_point_elements(p)) for _, p in muscles),
        wrap_objects=sum(
            1 for e in root.iter() if e.tag in ("WrapCylinder", "WrapEllipsoid", "WrapSphere", "WrapTorus")
        ),
        meshes=len(meshes),
        meshes_found=sum(1 for f in meshes if PurePath(f.replace("\\", "/")).name.lower() in disk),
        forces_above_1_5=sum(1 for f in forces if f > 1.5),
        distinct_forces=len(set(forces)),
    )
