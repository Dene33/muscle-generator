"""Moment arms of fibres and lines, and fibres following the bones.

Each fibre point moves with a blend of two bones whose weight varies along the fibre, f(t) = a t^2 - (a + 1) t + 1
(Modenese & Kohout 2020, Ann Biomed Eng 48:1793; the paper prints b = -a + 1, which breaks f(1) = 0). A fibre
crossing k joints is split into k equal parts, one per pair of neighbouring bones.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .leg import Leg

LEVEL = {"pelvis": 0, "femur": 1, "patella": 2, "shank": 2, "foot": 3, "toes": 4}
DOFS = ("hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r")


@dataclass(frozen=True)
class Joint:
    name: str
    centre: np.ndarray
    axis: np.ndarray
    level: int


def joints(leg: Leg, region_of: dict[str, str], fits: dict[str, dict[str, tuple]], dofs=DOFS) -> dict[str, Joint]:
    out = {}
    for joint in leg.joints:
        if joint.name not in dofs:
            continue
        region = region_of[joint.child]
        linear, shift, _ = fits[region]["copy"]
        axis = linear @ np.asarray(joint.dofs[0].axis_world, float)
        out[joint.name] = Joint(
            joint.name, linear @ np.asarray(joint.origin, float) + shift, axis / np.linalg.norm(axis), LEVEL[region]
        )
    return {name: out[name] for name in dofs if name in out}


def curve(t: np.ndarray, a: float) -> np.ndarray:
    return a * t * t - (a + 1) * t + 1


def fractions(paths: np.ndarray) -> np.ndarray:
    steps = np.linalg.norm(np.diff(paths, axis=1), axis=2)
    run = np.concatenate([np.zeros((len(paths), 1)), np.cumsum(steps, axis=1)], axis=1)
    return run / np.maximum(run[:, -1:], 1e-12)


def binding(paths: np.ndarray, origin: int, insertion: int, a: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = fractions(paths)
    crossed = abs(insertion - origin)
    if crossed == 0:
        level = np.full(t.shape, origin)
        return level, level, np.ones(t.shape)
    step = 1 if insertion > origin else -1
    u = t * crossed
    part = np.minimum(np.floor(u), crossed - 1)
    first = origin + step * part.astype(int)
    return first, first + step, curve(u - part, a)


def rigid(levels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return levels, levels, np.ones(levels.shape)


def turn(points: np.ndarray, joint: Joint, angle: float) -> np.ndarray:
    return joint.centre + (points - joint.centre) @ Rotation.from_rotvec(joint.axis * angle).as_matrix().T


def moved(
    paths: np.ndarray, first: np.ndarray, second: np.ndarray, weight: np.ndarray, joint: Joint, angle: float
) -> np.ndarray:
    turned = turn(paths, joint, angle)
    a = np.where((first >= joint.level)[..., None], turned, paths)
    b = np.where((second >= joint.level)[..., None], turned, paths)
    return weight[..., None] * a + (1 - weight[..., None]) * b


def lengths(paths: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(paths, axis=-2), axis=-1).sum(-1)


def moment_arms(
    paths: np.ndarray, bound: tuple[np.ndarray, np.ndarray, np.ndarray], joint: Joint, delta: float
) -> np.ndarray:
    longer = lengths(moved(paths, *bound, joint, delta))
    shorter = lengths(moved(paths, *bound, joint, -delta))
    return -(longer - shorter) / (2 * delta)


def couplings(model: mujoco.MjModel, dof: str) -> list[tuple[int, int, np.ndarray]]:
    driver = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof)
    out = []
    for e in range(model.neq):
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[e] == driver and model.eq_active0[e]:
            out.append(
                (int(model.jnt_qposadr[model.eq_obj1id[e]]), int(model.jnt_qposadr[driver]), model.eq_data[e][:5])
            )
    return out


def pose(model: mujoco.MjModel, dof: str, value: float) -> np.ndarray:
    q = model.qpos0.copy()
    driver = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof)])
    q[driver] = model.qpos0[driver] + value
    for follower, source, poly in couplings(model, dof):
        x = q[source] - model.qpos0[source]
        q[follower] = model.qpos0[follower] + sum(c * x**k for k, c in enumerate(poly))
    return q


def reference(xml: Path, tendons: list[str], dofs=DOFS, delta: float = 1e-4) -> dict[str, dict[str, float]]:
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    index = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, t) for t in tendons]

    def length(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        return data.ten_length[index].copy()

    arms = {dof: -(length(pose(model, dof, delta)) - length(pose(model, dof, -delta))) / (2 * delta) for dof in dofs}
    return {t: {dof: float(arms[dof][k]) for dof in dofs} for k, t in enumerate(tendons)}
