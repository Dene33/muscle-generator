import collections
import math
import re
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ..geometry import apply, axis_rotation, transform
from ..leg import Dof, Joint, Model, Muscle, PathPoint
from ..meshio import file_index, load

FLOAT = r"([-\d.eE]+)"
FUNCTION_BLOCK = r"(?s)begin(?:function|natural_cubic|gcv_spline|linear_function)\s+(\S+)(.*?)end(?:function|natural_cubic|gcv_spline|linear_function)"


def functions(text: str) -> dict:
    out = {}
    for name, body in re.findall(FUNCTION_BLOCK, text):
        xy = np.array(re.findall(rf"\(\s*{FLOAT}\s*,\s*{FLOAT}\s*\)", body), float)
        if len(xy) > 2:
            out[name] = CubicSpline(xy[:, 0], xy[:, 1], bc_type="natural")
        elif len(xy) == 2:
            out[name] = lambda x, xy=xy: np.interp(x, xy[:, 0], xy[:, 1])
    return out


def generalized_coordinates(text: str) -> dict:
    out = {}
    for name, body in re.findall(r"(?s)begingencoord\s+(\S+)(.*?)endgencoord", text):
        r = re.search(r"range\s+([-\d.]+)\s+([-\d.]+)", body)
        default = re.search(r"default_value\s+([-\d.]+)", body)
        out[name] = dict(
            range=[float(r.group(1)), float(r.group(2))] if r else None,
            default=float(default.group(1)) if default else 0.0,
        )
    return out


def joint_blocks(text: str) -> list:
    out = []
    for name, body in re.findall(r"(?s)beginjoint\s+(\S+)(.*?)endjoint", text):
        segments = re.search(r"segments\s+(\S+)\s+(\S+)", body).group(1, 2)
        order = re.search(r"order\s+(.+)", body).group(1).split()
        axes = {
            k: np.array(re.search(rf"{k}\s+{FLOAT}\s+{FLOAT}\s+{FLOAT}", body).groups(), float)
            for k in ("axis1", "axis2", "axis3")
        }
        dofs = {}
        for k in ("tx", "ty", "tz", "r1", "r2", "r3"):
            match = re.search(rf"(?m)^\s*{k}\s+(constant\s+{FLOAT}|function\s+(\S+)\((\S+)\))", body)
            if match and match.group(2):
                dofs[k] = ("c", float(match.group(2)))
            elif match:
                dofs[k] = ("f", match.group(3), match.group(4))
            else:
                dofs[k] = ("c", 0.0)
        out.append((name, segments, order, axes, dofs))
    return out


def read(folder: Path, unit: float = 0.001) -> Model:
    jnt = sorted(folder.glob("*.jnt"))[0].read_text(errors="replace")
    msl = sorted(folder.glob("*.msl"))[0].read_text(errors="replace")
    fns, coords, blocks = functions(jnt), generalized_coordinates(jnt), joint_blocks(jnt)

    def value(dof: tuple) -> float:
        if dof[0] == "c":
            return dof[1]
        x = coords.get(dof[2], {}).get("default", 0.0)
        f = fns.get(dof[1])
        return float(f(x)) if f is not None else x

    world, parent, joints = {"ground": np.eye(4)}, {}, []
    for _ in range(len(blocks) + 2):
        for name, (p, c), order, axes, dofs in blocks:
            if p not in world or c in world:
                continue
            pose = np.eye(4)
            for step in order:
                if step == "t":
                    pose = pose @ transform(
                        np.eye(3), np.array([value(dofs["tx"]), value(dofs["ty"]), value(dofs["tz"])]) * unit
                    )
                else:
                    i = step[1]
                    pose = pose @ transform(axis_rotation(axes["axis" + i], math.radians(value(dofs["r" + i]))))
            world[c] = world[p] @ pose
            parent[c] = p
            joint_dofs = []
            for i in "123":
                dof = dofs["r" + i]
                if dof[0] != "f":
                    continue
                coord = coords.get(dof[2], {})
                joint_dofs.append(
                    Dof(
                        coordinate=dof[2],
                        rotation=True,
                        axis=axes["axis" + i].tolist(),
                        axis_world=(world[p][:3, :3] @ axes["axis" + i]).tolist(),
                        range=None if coord.get("range") is None else [math.radians(x) for x in coord["range"]],
                        default=math.radians(coord.get("default", 0.0)),
                        locked=False,
                    )
                )
            joints.append(Joint(name, p, c, "SimmJoint", world[c][:3, 3].tolist(), joint_dofs))
    files = file_index(folder)
    meshes = collections.defaultdict(list)
    for name, body in re.findall(r"(?s)beginsegment\s+(\S+)(.*?)endsegment", jnt):
        for f in re.findall(r"(?m)^\s*bone\d*\s+(\S+)", body):
            found = files.get(f.lower())
            if found is not None and name in world:
                vertices, faces = load(found)
                meshes[name].append((apply(world[name], vertices * unit), faces))
    muscles = []
    for name, body in re.findall(r"(?s)beginmuscle\s+(\S+)(.*?)endmuscle", msl):
        points = []
        for x, y, z, segment, rest in re.findall(rf"(?m)^\s*{FLOAT}\s+{FLOAT}\s+{FLOAT}\s+segment\s+(\S+)(.*)$", body):
            local = np.array([x, y, z], float) * unit
            if segment in world:
                points.append(
                    PathPoint(segment, local.tolist(), (world[segment] @ np.r_[local, 1])[:3].tolist(), "range" in rest)
                )
        if len(points) < 2:
            continue
        force, fibre, slack = (
            re.search(rf"{key}\s+{FLOAT}", body) for key in ("max_force", "optimal_fiber_length", "tendon_slack_length")
        )
        muscles.append(
            Muscle(
                name=name,
                path=points,
                max_force=float(force.group(1)) if force else None,
                optimal_fiber_length=float(fibre.group(1)) * unit if fibre else None,
                tendon_slack_length=float(slack.group(1)) * unit if slack else None,
            )
        )
    return Model(sorted(world), parent, joints, muscles, dict(meshes), world)
