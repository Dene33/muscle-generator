import itertools
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import igl
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import borrow
from .geometry import surface_points
from .transfer import Plan, principal_axes
from .volume import Grid

ORDER = ("pelvis", "femur", "patella", "shank", "foot", "toes")
HUMAN_REGIONS = (
    ("pelvis", r"hip bone|sacrum"),
    ("femur", r"femur"),
    ("patella", r"patella"),
    ("shank", r"tibia|fibula"),
    ("foot", r"talus|calcaneus|metatarsal|navicular|cuboid|cuneiform"),
    ("toes", r"phalan"),
)


HUMAN_MODEL = (
    (r"^addbrev", "right adductor brevis"),
    (r"^addlong", "right adductor longus"),
    (r"^addmag", "right adductor magnus"),
    (r"^bflh", "long head of right biceps femoris"),
    (r"^bfsh", "short head of right biceps femoris"),
    (r"^edl", "right extensor digitorum longus"),
    (r"^ehl", "right extensor hallucis longus"),
    (r"^fdl", "right flexor digitorum longus"),
    (r"^fhl", "right flexor hallucis longus"),
    (r"^gaslat", "lateral head of right gastrocnemius"),
    (r"^gasmed", "medial head of right gastrocnemius"),
    (r"^glmax", "right gluteus maximus"),
    (r"^glmed", "right gluteus medius"),
    (r"^glmin", "right gluteus minimus"),
    (r"^grac", "right gracilis"),
    (r"^iliacus", "right iliacus"),
    (r"^perbrev", "right fibularis brevis"),
    (r"^perlong", "right fibularis longus"),
    (r"^piri", "right piriformis"),
    (r"^recfem", "right rectus femoris"),
    (r"^sart", "right sartorius"),
    (r"^semimem", "right semimembranosus"),
    (r"^semiten", "right semitendinosus"),
    (r"^soleus", "right soleus"),
    (r"^tfl", "right tensor fasciae latae"),
    (r"^tibant", "right tibialis anterior"),
    (r"^tibpost", "right tibialis posterior"),
    (r"^vasint", "right vastus intermedius"),
    (r"^vaslat", "right vastus lateralis"),
    (r"^vasmed", "right vastus medialis"),
    (r"^Ps_", "right psoas major"),
)
STAND_IN = {"toes": "foot"}


@dataclass
class Reference:
    id: str
    bones: dict[str, trimesh.Trimesh]
    muscles: dict[str, trimesh.Trimesh]


def region(name: str, table=HUMAN_REGIONS) -> str | None:
    return next((r for r, pattern in table if re.search(pattern, name)), None)


RAT_REGIONS = (
    ("pelvis", r"^mesh01$|^Rat_pelvi|^Rat_vert"),
    ("femur", r"^mesh02$"),
    ("patella", r"^subdivis0"),
    ("shank", r"^mesh04$"),
    ("foot", r"^Rat_skel|^subdivisio$"),
)


def kind(entry: dict, table) -> str | None:
    if "kind" in entry:
        return entry["kind"]
    if re.match(r"m\.", entry["name"], re.I):
        return "muscle"
    return "bone" if region(entry["name"], table) else None


def load(folder: Path, id_: str, scale: float = 0.001) -> Reference:
    table = HUMAN_REGIONS if id_ == "human" else RAT_REGIONS
    parts: dict[str, list] = {}
    muscles = {}
    for entry in json.loads((folder / id_ / "index.json").read_text()):
        what = kind(entry, table)
        if what not in ("bone", "muscle"):
            continue
        mesh = trimesh.load(folder / id_ / entry["file"], process=False, force="mesh").apply_scale(scale)
        if what == "bone":
            parts.setdefault(region(entry["name"], table), []).append(mesh)
        else:
            muscles[entry["name"].strip()] = mesh
    bones = {k: trimesh.util.concatenate(parts[k]) for k in ORDER if k in parts}
    return Reference(id_, bones, muscles)


def model_match(name: str) -> str | None:
    return next((real for pattern, real in HUMAN_MODEL if re.search(pattern, name)), None)


def reference_skeleton(ref: Reference, params: borrow.Params) -> borrow.Skeleton:
    meshes: dict[str, list] = {}
    for key, mesh in ref.bones.items():
        meshes.setdefault(borrow.ALIAS.get(key, key), []).append(mesh)
    return borrow.skeleton(ref.id, meshes, params)


def model_fits(
    ref: Reference, legs: Path, model: str, params: borrow.Params
) -> tuple[borrow.Skeleton, borrow.Skeleton, dict[str, dict[str, tuple]]]:
    target = reference_skeleton(ref, params)
    reach = np.linalg.norm(target.points["pelvis"] - target.marks[borrow.HIP], axis=1).max() / target.femur
    donor = borrow.load_skeleton(legs, model, replace(params, pelvis_crop=float(reach)))
    return donor, target, borrow.fit_regions(donor, target, params)


def model_plans(
    ref: Reference, legs: Path, model: str, params: borrow.Params, targets: dict[str, float], fitted=None
) -> tuple[dict[str, Plan], dict[str, list[str]]]:
    donor, _, fits = fitted or model_fits(ref, legs, model, params)
    found: dict[str, list] = {}
    for muscle in donor.leg.muscles:
        real = model_match(muscle.name)
        regions = [donor.region_of[p.bone] for p in muscle.path]
        regions = [r if r in fits else STAND_IN.get(r, r) for r in regions]
        if real in ref.muscles and all(r in fits for r in regions):
            found.setdefault(real, []).append((muscle, regions))
    plans, groups = {}, {}
    for real, items in found.items():
        for muscle, regions in items:
            moved = [
                fits[r]["bend"][0] @ p.world + fits[r]["bend"][1] for p, r in zip(muscle.path, regions, strict=True)
            ]
            path = np.array(moved)
            name = re.sub(r"_r(_tendon)?$", "", muscle.name)
            plan = Plan(name, regions[0], path[0], regions[-1], path[-1], path, 1, donor.id)
            plan.extra.update(target_cm3=targets[real] * 1e6 / len(items), regions=regions, source=muscle.name)
            plans[name] = plan
            groups.setdefault(real, []).append(name)
    return plans, groups


CHUNK = 1_000_000


def inside(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    out = np.empty(len(points), bool)
    for start in range(0, len(points), CHUNK):
        out[start : start + CHUNK] = (
            np.abs(igl.fast_winding_number(vertices, faces, points[start : start + CHUNK])) > 0.5
        )
    return out


def mask(mesh: trimesh.Trimesh, grid: Grid, within: np.ndarray | None = None) -> np.ndarray:
    a = np.maximum(grid.index(mesh.bounds[0]) - 1, 0)
    b = np.minimum(grid.index(mesh.bounds[1]) + 2, grid.shape)
    out = np.zeros(grid.shape, bool)
    rows = max(1, CHUNK // max((b[1] - a[1]) * (b[2] - a[2]), 1))
    for first in range(a[0], b[0], rows):
        span = [np.arange(first, min(first + rows, b[0])), np.arange(a[1], b[1]), np.arange(a[2], b[2])]
        cells = np.stack(np.meshgrid(*span, indexing="ij"), -1).reshape(-1, 3)
        if within is not None:
            cells = cells[within[tuple(cells.T)]]
        hit = cells[inside(mesh, grid.lo + cells * grid.h)]
        out[tuple(hit.T)] = True
    return out


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else 0.0


def centreline(points: np.ndarray, start: np.ndarray, end: np.ndarray, slices: int) -> np.ndarray:
    _, axes = principal_axes(points)
    axis = axes[:, 0] if axes[:, 0] @ (end - start) >= 0 else -axes[:, 0]
    t = (points - points.mean(0)) @ axis
    edges = np.linspace(t.min(), t.max() + 1e-12, slices + 1)
    return np.array(
        [points[(t >= lo) & (t < hi)].mean(0) for lo, hi in itertools.pairwise(edges) if ((t >= lo) & (t < hi)).any()]
    )


def ends(points: np.ndarray, trees: dict[str, cKDTree], reach: float) -> tuple[str, np.ndarray, str, np.ndarray]:
    near = {}
    for key, tree in trees.items():
        d = tree.query(points)[0]
        if (d <= reach).sum() >= 5:
            near[key] = points[d <= reach]
    if len(near) >= 2:
        first, last = min(near, key=ORDER.index), max(near, key=ORDER.index)
        return first, near[first].mean(0), last, near[last].mean(0)
    _, axes = principal_axes(points)
    t = (points - points.mean(0)) @ axes[:, 0]
    tips = [points[t.argmin()], points[t.argmax()]]
    keys = [min(trees, key=lambda k: trees[k].query(x)[0]) for x in tips]
    if ORDER.index(keys[0]) > ORDER.index(keys[1]):
        tips, keys = tips[::-1], keys[::-1]
    return keys[0], tips[0], keys[1], tips[1]


def oracle_plan(
    name: str,
    mesh: trimesh.Trimesh,
    trees: dict[str, cKDTree],
    reach: float,
    slices: int,
    samples: int = 4000,
) -> Plan:
    points = surface_points(mesh, samples)
    first, origin, last, insertion = ends(points, trees, reach)
    lo, hi = mesh.bounds
    cloud = lo + np.random.default_rng(0).random((20000, 3)) * (hi - lo)
    body = cloud[inside(mesh, cloud)]
    path = centreline(body if len(body) >= slices else points, origin, insertion, slices)
    return Plan(name, first, origin, last, insertion, path, 1, "real muscle")
