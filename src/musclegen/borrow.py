from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .geometry import surface_points
from .leg import Joint, Leg
from .transfer import bend, similarity

CHAIN = (("femur", "pelvis"), ("femur", "shank"), ("foot", "shank"), ("shank", "toes"), ("foot", "toes"))
HIP, KNEE = CHAIN[0], CHAIN[1]
ALIAS = {"patella": "shank"}
METHODS = ("copy", "bend")


@dataclass
class Params:
    folds: dict[str, list[str]] = field(default_factory=dict)
    samples: int = 3000
    pelvis_crop: float = 1.5
    joint_tolerance: float = 0.25
    contact_share: float = 0.02
    mark_share: float = 0.2
    rolls: int = 8
    screen: int = 10
    iterations: int = 40
    affine_iterations: int = 15
    trim: float = 0.9
    workers: int = 6


@dataclass
class Skeleton:
    id: str
    group: str
    living: bool
    leg: Leg | None
    region_of: dict[str, str]
    points: dict[str, np.ndarray]
    marks: dict[tuple[str, str], np.ndarray]
    contacts: list[str]
    femur: float

    def proportions(self) -> np.ndarray:
        ankle = self.marks.get(CHAIN[2], self.marks.get(CHAIN[3]))
        distal = [self.points[k] for k in ("foot", "toes") if k in self.points]
        if ankle is None or not distal:
            return np.full(2, np.nan)
        shank = np.linalg.norm(self.marks[KNEE] - ankle)
        reach = np.linalg.norm(np.vstack(distal) - ankle, axis=1).max()
        return np.log([shank / self.femur, reach / self.femur])


class Line(NamedTuple):
    record: str
    name: str
    regions: tuple[str, str]
    ends: np.ndarray


def contact(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    d, j = cKDTree(b).query(a)
    e, i = cKDTree(a).query(b)
    near, close = d <= np.quantile(d, share), e <= np.quantile(e, share)
    return np.r_[a[near], b[j[near]], b[close], a[i[close]]].mean(0)


def landmarks(
    joints: list[Joint], region_of: dict[str, str], points: dict[str, np.ndarray], tolerance: float, share: float
) -> tuple[dict[tuple[str, str], np.ndarray], list[str]]:
    centres: dict[tuple, list] = {}
    for joint in joints:
        pair = tuple(sorted((region_of.get(joint.parent or ""), region_of.get(joint.child)), key=str))
        if pair in CHAIN:
            centres.setdefault(pair, []).append(joint.origin)
    rough = np.ptp(points["femur"], 0).max()
    marks, contacts = {}, []
    for pair in CHAIN:
        if not all(k in points for k in pair) or (pair == CHAIN[3] and "foot" in points):
            continue
        centre = np.mean(centres[pair], 0) if pair in centres else None
        if centre is None or max(cKDTree(points[k]).query(centre)[0] for k in pair) > tolerance * rough:
            centre = contact(points[pair[0]], points[pair[1]], share)
            contacts.append("-".join(pair))
        marks[pair] = centre
    return marks, contacts


def skeleton(
    id_: str,
    meshes: dict[str, list[trimesh.Trimesh]],
    params: Params,
    leg: Leg | None = None,
    region_of: dict[str, str] | None = None,
) -> Skeleton:
    region_of = region_of or {}
    points = {k: surface_points(trimesh.util.concatenate(v), params.samples) for k, v in sorted(meshes.items())}
    joints = leg.joints if leg else []
    marks, contacts = landmarks(joints, region_of, points, params.joint_tolerance, params.contact_share)
    femur = float(np.linalg.norm(marks[HIP] - marks[KNEE]))
    pelvis = points["pelvis"]
    points["pelvis"] = pelvis[np.linalg.norm(pelvis - marks[HIP], axis=1) <= params.pelvis_crop * femur]
    group, living = (leg.group, leg.living) if leg else ("", True)
    return Skeleton(id_, group, living, leg, region_of, points, marks, contacts, femur)


def load_skeleton(legs: Path, id_: str, params: Params) -> Skeleton:
    leg = Leg.load(legs / id_ / "leg.json")
    region_of = {b.name: ALIAS.get(b.label, b.label) for b in leg.bones}
    meshes: dict[str, list] = {}
    for bone in leg.bones:
        if bone.mesh and region_of[bone.name] != "other":
            meshes.setdefault(region_of[bone.name], []).append(trimesh.load(legs / id_ / bone.mesh, process=False))
    return skeleton(id_, meshes, params, leg, region_of)


def lines(skeleton: Skeleton) -> list[Line]:
    out = []
    for muscle in skeleton.leg.muscles:
        if muscle.record:
            a, b = muscle.path[0], muscle.path[-1]
            regions = (skeleton.region_of[a.bone], skeleton.region_of[b.bone])
            out.append(Line(muscle.record, muscle.name, regions, np.array([a.world, b.world])))
    return out


def fit_regions(donor: Skeleton, target: Skeleton, params: Params) -> dict[str, dict[str, tuple]]:
    fits = {}
    for region, source in donor.points.items():
        if region not in target.points:
            continue
        shared = [p for p in CHAIN if region in p and p in donor.marks and p in target.marks]
        marks = (
            np.array([donor.marks[p] for p in shared]).reshape(-1, 3),
            np.array([target.marks[p] for p in shared]).reshape(-1, 3),
        )
        goal = target.points[region]
        copy = similarity(
            source, goal, params.screen, params.trim, marks, params.mark_share, params.rolls, 1, params.iterations
        )
        bent = bend(source, goal, *copy[:2], params.affine_iterations, params.trim, marks, params.mark_share, 1)
        fits[region] = {"copy": copy, "bend": bent, "marks": marks}
    return fits


def carry(donor_lines: list[Line], fits: dict[str, tuple]) -> list[Line]:
    out = []
    for line in donor_lines:
        if all(r in fits for r in line.regions):
            ends = [fits[r][0] @ x + fits[r][1] for r, x in zip(line.regions, line.ends, strict=True)]
            out.append(line._replace(ends=np.array(ends)))
    return out


def match(line: Line, options: list[Line]) -> tuple[np.ndarray, list[str]]:
    best = None
    for option in options:
        for order in ((0, 1), (1, 0)):
            d = np.linalg.norm(line.ends - option.ends[list(order)], axis=1)
            if best is None or d.sum() < best[0].sum():
                best = (d, [option.regions[i] for i in order])
    return best


def score(truth: list[Line], predicted: list[Line], femur: float) -> dict:
    by_record: dict[str, list[Line]] = {}
    for line in predicted:
        by_record.setdefault(line.record, []).append(line)
    errors, same, missing = [], [], 0
    for line in truth:
        if line.record not in by_record:
            missing += 1
            errors += [np.inf, np.inf]
            continue
        d, regions = match(line, by_record[line.record])
        errors += (d / femur).tolist()
        same += [a == b for a, b in zip(line.regions, regions, strict=True)]
    known = {line.record for line in truth}
    reverse = [
        e
        for line in predicted
        if line.record in known
        for e in match(line, [t for t in truth if t.record == line.record])[0] / femur
    ]
    return dict(
        errors=np.array(errors),
        same=np.array(same, bool),
        missing=missing,
        lines=len(truth),
        reverse=np.array(reverse),
        extra=sorted({line.record for line in predicted} - known),
    )


def stats(errors: np.ndarray) -> dict:
    if not len(errors):
        return dict(median=None, p90=None)
    values = np.percentile(errors, [50, 90], method="higher")
    return dict(zip(("median", "p90"), (float(v) if np.isfinite(v) else None for v in values), strict=True))


def pair(target: Skeleton, donor: Skeleton, params: Params) -> dict:
    fits = fit_regions(donor, target, params)
    offered = lines(donor)
    result = dict(target=target.id, donor=donor.id)
    for method in METHODS:
        transforms = {r: f[method] for r, f in fits.items()}
        moved = [
            np.linalg.norm(f["marks"][0] @ t[0].T + t[1] - f["marks"][1], axis=1)
            for t, f in zip(transforms.values(), fits.values(), strict=True)
        ]
        result[method] = dict(
            lines=carry(offered, transforms),
            fit_error=float(np.mean([t[2] for t in transforms.values()]) / target.femur),
            joint_error=float(np.concatenate(moved).max() / target.femur),
        )
    return result


def set_distance(a: list[Line], b: list[Line]) -> float:
    return float(np.mean([match(line, b)[0].sum() for line in a]))


def medoid(predictions: list[list[Line]], quorum: float = 0.5) -> list[Line]:
    by_record: dict[str, dict[int, list[Line]]] = {}
    for i, offered in enumerate(predictions):
        for line in offered:
            by_record.setdefault(line.record, {}).setdefault(i, []).append(line)
    out = []
    for record in sorted(by_record):
        sets = by_record[record]
        if len(sets) < quorum * len(predictions):
            continue
        cost = {
            k: sum(set_distance(sets[k], sets[o]) + set_distance(sets[o], sets[k]) for o in sets if o != k)
            for k in sets
        }
        out += sets[min(sorted(sets), key=lambda k: (cost[k], k))]
    return out


_shared: dict = {}


def _start(skeletons: dict[str, Skeleton], params: Params) -> None:
    _shared.update(skeletons=skeletons, params=params)


def _pair(ids: tuple[str, str]) -> dict:
    skeletons = _shared["skeletons"]
    return pair(skeletons[ids[0]], skeletons[ids[1]], _shared["params"])


def _load(args: tuple[Path, str, Params]) -> Skeleton:
    return load_skeleton(*args)


def hidden(fold: list[str], skeletons: dict[str, Skeleton]) -> set[str]:
    return {k for k, s in skeletons.items() if k in fold or s.group in fold}


def targets(params: Params, skeletons: dict[str, Skeleton]) -> list[tuple[str, str]]:
    return [
        (name, t) for name, fold in params.folds.items() for t in sorted(hidden(fold, skeletons)) if skeletons[t].living
    ]


def pairs(skeletons: dict[str, Skeleton], params: Params) -> list[dict]:
    wanted = sorted({t for _, t in targets(params, skeletons)})
    jobs = [(t, d) for t in wanted for d in sorted(skeletons) if d != t]
    with ProcessPoolExecutor(params.workers, initializer=_start, initargs=(skeletons, params)) as pool:
        return list(pool.map(_pair, jobs, chunksize=4))


def mapped_ids(legs: Path) -> list[str]:
    return sorted(p.parent.name for p in legs.glob("*/leg.json") if any(m.record for m in Leg.load(p).muscles))


def skeletons(legs: Path, params: Params, ids: list[str] | None = None) -> dict[str, Skeleton]:
    ids = ids or mapped_ids(legs)
    with ProcessPoolExecutor(params.workers) as pool:
        return dict(zip(ids, pool.map(_load, [(legs, i, params) for i in ids]), strict=True))
