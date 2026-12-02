import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import surface_points, umeyama
from .leg import Leg
from .sides import base_name


@dataclass
class Body:
    leg: Leg
    bones: dict[str, trimesh.Trimesh]
    names: dict[str, str]
    key_of: dict[str, str]


def load_body(legs: Path, id_: str) -> Body:
    leg = Leg.load(legs / id_ / "leg.json")
    bones, names = {}, {}
    for bone in leg.bones:
        if not bone.mesh:
            continue
        key = "hallux" if "hallux" in bone.name.lower() else bone.label
        bones[key] = trimesh.load(legs / id_ / bone.mesh, process=False)
        names[key] = bone.name
    return Body(leg, bones, names, {v: k for k, v in names.items()})


def principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh(np.cov((points - points.mean(0)).T))
    return values[::-1], vectors[:, ::-1]


Marks = tuple[np.ndarray, np.ndarray]
NO_MARKS: Marks = (np.empty((0, 3)), np.empty((0, 3)))


def sign_starts(source: np.ndarray, target: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    ws, vs = principal_axes(source)
    wt, vt = principal_axes(target)
    starts = []
    for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        start = vt @ np.diag([sx, sy, sx * sy]) @ vs.T
        if np.linalg.det(start) < 0:
            start = vt @ np.diag([sx, sy, -sx * sy]) @ vs.T
        linear = math.sqrt(wt.sum() / ws.sum()) * start
        starts.append((linear, target.mean(0) - linear @ source.mean(0)))
    return starts


def roll_starts(marks: Marks, rolls: int) -> list[tuple[np.ndarray, np.ndarray]]:
    (a, b), (c, d) = marks[0][:2], marks[1][:2]
    axis = (d - c) / np.linalg.norm(d - c)
    align = Rotation.align_vectors([axis], [(b - a) / np.linalg.norm(b - a)])[0].as_matrix()
    scale = np.linalg.norm(d - c) / np.linalg.norm(b - a)
    starts = []
    for k in range(rolls):
        linear = scale * Rotation.from_rotvec(axis * 2 * math.pi * k / rolls).as_matrix() @ align
        starts.append((linear, (c + d) / 2 - linear @ (a + b) / 2))
    return starts


def weighted(marks: Marks, share: float, count: int) -> Marks:
    copies = int(share * count / len(marks[0])) if len(marks[0]) else 0
    return np.repeat(marks[0], copies, 0).reshape(-1, 3), np.repeat(marks[1], copies, 0).reshape(-1, 3)


def stack(points: np.ndarray, extra: np.ndarray) -> np.ndarray:
    return np.r_[points, extra] if len(extra) else points


def chamfer(source: np.ndarray, target_tree: cKDTree, linear: np.ndarray, shift: np.ndarray, workers: int) -> float:
    moved = source @ linear.T + shift
    return (
        target_tree.query(moved, workers=workers)[0].mean()
        + cKDTree(moved).query(target_tree.data, workers=workers)[0].mean()
    )


def mark_error(marks: Marks, linear: np.ndarray, shift: np.ndarray) -> float:
    return float(np.linalg.norm(marks[0] @ linear.T + shift - marks[1], axis=1).mean()) if len(marks[0]) else 0.0


def icp(
    source: np.ndarray,
    target: np.ndarray,
    target_tree: cKDTree,
    start: tuple[np.ndarray, np.ndarray],
    iterations: int,
    trim: float,
    extra: Marks,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    linear, shift = start
    for _ in range(iterations):
        d, j = target_tree.query(source @ linear.T + shift, workers=workers)
        keep = d <= np.quantile(d, trim)
        linear, shift = umeyama(stack(source[keep], extra[0]), stack(target[j[keep]], extra[1]))
    return linear, shift


def similarity(
    source: np.ndarray,
    target: np.ndarray,
    iterations: int = 40,
    trim: float = 0.9,
    marks: Marks = NO_MARKS,
    mark_share: float = 0.0,
    rolls: int = 0,
    workers: int = -1,
    refine: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    target_tree = cKDTree(target)
    extra = weighted(marks, mark_share, len(source))
    starts = sign_starts(source, target)
    if rolls and len(marks[0]) >= 2:
        starts += roll_starts(marks, rolls)
    best = None
    for start in starts:
        linear, shift = icp(source, target, target_tree, start, iterations, trim, extra, workers)
        error = chamfer(source, target_tree, linear, shift, workers)
        score = error + mark_error(marks, linear, shift) if len(marks[0]) else error
        if best is None or score < best[0]:
            best = (score, linear, shift, error)
    _, linear, shift, error = best
    if refine:
        linear, shift = icp(source, target, target_tree, (linear, shift), refine, trim, extra, workers)
        error = chamfer(source, target_tree, linear, shift, workers)
    return linear, shift, 0.5 * error


def bend(
    source: np.ndarray,
    target: np.ndarray,
    linear: np.ndarray,
    shift: np.ndarray,
    iterations: int = 15,
    trim: float = 0.9,
    marks: Marks = NO_MARKS,
    mark_share: float = 0.0,
    workers: int = -1,
) -> tuple[np.ndarray, np.ndarray, float]:
    target_tree, source_tree = cKDTree(target), cKDTree(source)
    extra_source, extra_target = weighted(marks, mark_share, len(source))
    for _ in range(iterations):
        d, j = target_tree.query(source @ linear.T + shift, workers=workers)
        keep = d <= np.quantile(d, trim)
        inverse = np.linalg.inv(linear)
        back = source_tree.query(target @ inverse.T - inverse @ shift, workers=workers)[1]
        src = stack(np.r_[source[keep], source[back]], extra_source)
        dst = stack(np.r_[target[j[keep]], target], extra_target)
        solution, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)
        linear, shift = 0.5 * linear + 0.5 * solution[:3].T, 0.5 * shift + 0.5 * solution[3]
    return linear, shift, 0.5 * chamfer(source, target_tree, linear, shift, workers)


def fit(
    source: np.ndarray, target: np.ndarray, iterations: int = 40, trim: float = 0.9, affine_iterations: int = 15
) -> tuple[np.ndarray, np.ndarray, float]:
    linear, shift, _ = similarity(source, target, iterations, trim)
    return bend(source, target, linear, shift, affine_iterations, trim)


Carried = dict[str, dict[str, list[tuple[str, np.ndarray]]]]


def carry(
    donor: Body, target_points: dict[str, np.ndarray], samples: int, carried: Carried, donor_id: str
) -> dict[str, tuple]:
    fits = {
        key: fit(surface_points(mesh, samples), target_points[key])
        for key, mesh in donor.bones.items()
        if key in target_points
    }
    for muscle in donor.leg.muscles:
        points = []
        for point in muscle.path:
            key = donor.key_of.get(point.bone)
            if key is None or key not in fits:
                points = None
                break
            linear, shift, _ = fits[key]
            points.append((key, linear @ np.array(point.world) + shift))
        if points:
            carried.setdefault(base_name(muscle.name), {})[donor_id] = points
    return fits


@dataclass
class Plan:
    name: str
    origin_bone: str
    origin: np.ndarray
    insertion_bone: str
    insertion: np.ndarray
    path: np.ndarray
    donors: int
    via_from: str
    extra: dict = field(default_factory=dict)


def sequence(points: list[tuple[str, np.ndarray]]) -> tuple[str, ...]:
    return tuple(k for k, _ in points)


def consensus(carried: Carried, snap, min_donors: int = 3) -> dict[str, Plan]:
    plans = {}
    for name, by in carried.items():
        if len(by) < min_donors:
            continue
        first = by[next(iter(by))]
        agree = [d for d in by if by[d][0][0] == first[0][0] and by[d][-1][0] == first[-1][0]]
        origin_bone, insertion_bone = by[agree[0]][0][0], by[agree[0]][-1][0]
        origin = snap(origin_bone, np.median([by[d][0][1] for d in agree], 0))
        insertion = snap(insertion_bone, np.median([by[d][-1][1] for d in agree], 0))
        best = min(agree, key=lambda d: np.linalg.norm(by[d][0][1] - origin) + np.linalg.norm(by[d][-1][1] - insertion))

        sequences = list(dict.fromkeys(sequence(by[d]) for d in agree))
        common = max(sequences, key=lambda s: sum(sequence(by[d]) == s for d in agree))
        same = [d for d in agree if sequence(by[d]) == common]
        if len(same) >= min_donors:
            via = [np.median([by[d][j][1] for d in same], 0) for j in range(1, len(common) - 1)]
            best = f"median of {len(same)}"
        else:
            via = [x for _, x in by[best][1:-1]]
        plans[name] = Plan(
            name, origin_bone, origin, insertion_bone, insertion, np.array([origin, *via, insertion]), len(agree), best
        )
    return plans
