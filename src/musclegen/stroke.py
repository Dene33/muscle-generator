import re
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .geometry import segment_distance

THRESHOLDS = (0.2, 0.25, 0.35, 0.5)


@dataclass(frozen=True)
class Body:
    name: str
    path: str
    joints: str
    tendons: str | None = None


def couplings(m: mujoco.MjModel) -> list[tuple[int, int, np.ndarray]]:
    return [
        (m.eq_obj1id[e], m.eq_obj2id[e], m.eq_data[e][:5].copy())
        for e in range(m.neq)
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]
    ]


class Lengths:
    def __init__(self, m: mujoco.MjModel):
        self.m, self.d, self.coupled = m, mujoco.MjData(m), couplings(m)

    def __call__(self, qpos: np.ndarray) -> np.ndarray:
        m, d = self.m, self.d
        d.qpos[:] = qpos
        for a, b, c in self.coupled:
            x = (d.qpos[m.jnt_qposadr[b]] - m.qpos0[m.jnt_qposadr[b]]) if b >= 0 else 0.0
            d.qpos[m.jnt_qposadr[a]] = m.qpos0[m.jnt_qposadr[a]] + sum(c[k] * x**k for k in range(5))
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        return d.ten_length.copy()


def forces(m: mujoco.MjModel) -> np.ndarray:
    out = np.full(m.ntendon, np.nan)
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            gain = m.actuator_gainprm[a]
            out[m.actuator_trnid[a, 0]] = gain[2] if gain[2] > 0 else gain[3] / max(m.actuator_acc0[a], 1e-9)
    return out


def middle_segments(m: mujoco.MjModel, d: mujoco.MjData, tendon: int, count: int = 9) -> np.ndarray:
    wraps = [
        k
        for k in range(m.tendon_adr[tendon], m.tendon_adr[tendon] + m.tendon_num[tendon])
        if m.wrap_type[k] == mujoco.mjtWrap.mjWRAP_SITE
    ]
    p = d.site_xpos[[m.wrap_objid[k] for k in wraps]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0.2, 0.8, count) * s[-1]
    return np.array([np.interp(u, s, p[:, c]) for c in range(3)]).T


def crowding(lines: list[np.ndarray], radii: np.ndarray, squeeze: float = 0.8) -> tuple[int, np.ndarray]:
    n, hits, degree = len(lines), 0, np.zeros(len(lines), int)
    for i in range(n):
        for k in range(i + 1, n):
            if not np.isfinite(radii[i] + radii[k]):
                continue
            gap = min(
                segment_distance(lines[i][a], lines[i][a + 1], lines[k][b], lines[k][b + 1])
                for a in range(len(lines[i]) - 1)
                for b in range(len(lines[k]) - 1)
            )
            if gap < squeeze * (radii[i] + radii[k]):
                hits += 1
                degree[i] += 1
                degree[k] += 1
    return hits, degree


def percentiles(x: np.ndarray) -> list[float]:
    return np.nanpercentile(x, [10, 50, 90]).tolist()


def analyse(
    body: Body, root: Path, rng: np.random.Generator, stresses: list[float], samples: int = 1500, steps: int = 13
) -> dict:
    m = mujoco.MjModel.from_xml_path(str(root / body.path))
    joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(m.njnt)]
    tendon_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, i) or "" for i in range(m.ntendon)]
    lengths = Lengths(m)
    dependent = {a for a, _, _ in lengths.coupled}
    joints = [
        i for i, x in enumerate(joint_names) if re.search(body.joints, x) and m.jnt_limited[i] and i not in dependent
    ]
    rest = lengths(m.qpos0)
    random = []
    for _ in range(samples):
        q = m.qpos0.copy()
        for j in joints:
            q[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
        random.append(lengths(q))
    single = []
    for j in joints:
        lo, hi = m.jnt_range[j]
        for u in np.linspace(0, 1, steps):
            q = m.qpos0.copy()
            q[m.jnt_qposadr[j]] = lo + u * (hi - lo)
            single.append(lengths(q))
    random, single = np.array(random), np.array(single)
    excursion = random.max(0) - random.min(0)
    moving = [
        i
        for i in range(m.ntendon)
        if excursion[i] > 1e-3 * rest[i]
        and excursion[i] > 5e-4
        and (body.tendons is None or re.search(body.tendons, tendon_names[i]))
    ]
    whole = (excursion / random.max(0))[moving]
    one_joint = ((single.max(0) - single.min(0)) / single.max(0))[moving]
    force = forces(m)[moving]
    lengths(m.qpos0)
    lines = [middle_segments(m, lengths.d, i) for i in moving]
    out = dict(
        muscles=len(moving),
        joints=len(joints),
        stroke_whole=percentiles(whole),
        stroke_whole_share_under={str(t): float((whole < t).mean()) for t in THRESHOLDS[:3]},
        stroke_one_joint=percentiles(one_joint),
        stroke_one_joint_share_under={str(t): float((one_joint < t).mean()) for t in THRESHOLDS},
        force_n=percentiles(force),
        by_stress={},
    )
    for stress in stresses:
        diameter_mm = 2 * np.sqrt(force / stress / np.pi) * 1000
        hits, degree = crowding(lines, diameter_mm / 2000)
        out["by_stress"][str(stress)] = dict(
            diameter_mm=percentiles(diameter_mm),
            overlapping_pairs=hits,
            pairs=len(moving) * (len(moving) - 1) // 2,
            muscles_overlapping=int((degree > 0).sum()),
        )
    return out


def run(bodies: list[Body], root: Path, stresses: list[float], seed: int = 0, samples: int = 1500) -> dict:
    rng = np.random.default_rng(seed)
    return {body.name: analyse(body, root, rng, stresses, samples) for body in bodies}


def summary(result: dict) -> dict:
    out = {}
    for name, body in result.items():
        natural = body["by_stress"][min(body["by_stress"], key=float)]
        out[name] = dict(
            muscles=body["muscles"],
            stroke_whole_median=body["stroke_whole"][1],
            stroke_one_joint_median=body["stroke_one_joint"][1],
            share_whole_under_0_35=body["stroke_whole_share_under"]["0.35"],
            overlapping_pairs=natural["overlapping_pairs"],
            muscles_overlapping=natural["muscles_overlapping"],
        )
    return out
