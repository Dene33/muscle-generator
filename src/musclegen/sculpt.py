import math
import re
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from . import meshing, volume
from .transfer import Plan


@dataclass(frozen=True)
class Rule:
    belly_span: str = "run"
    profile_floor: float = 0.35


@dataclass
class Sculpture:
    grid: volume.Grid
    bone: np.ndarray
    regions: list[str]
    bone_label: np.ndarray
    units: list[str]
    members: dict[str, list[str]]
    target_m3: np.ndarray
    owner: np.ndarray
    rounds: int
    reached: np.ndarray
    meshes: dict[str, trimesh.Trimesh]
    pairs: list[tuple[str, str, float]]
    overlapping: list[tuple[str, str, float]]
    overlap_m3: float
    in_bone: dict[str, dict]
    attached: dict[str, list[bool]]


def ends_on_bone(attached: dict[str, list[bool]]) -> float:
    ends = [e for unit in attached.values() for e in unit]
    return sum(ends) / len(ends)


def sculpt(
    bones: dict[str, trimesh.Trimesh],
    snap: dict[str, np.ndarray],
    plans: dict[str, Plan],
    h: float,
    params,
    log=print,
    rule: Rule = Rule(),
    occupancy=volume.bone_occupancy,
) -> Sculpture:
    rmax = max(
        (p.extra["target_cm3"] * 1e-6 / (math.pi * np.linalg.norm(np.diff(p.path, axis=0), axis=1).sum() * 0.5)) ** 0.5
        for p in plans.values()
    )
    grid = volume.Grid.around(np.vstack([p.path for p in plans.values()]), params.grid_pad_radii * rmax, h)
    log(f"3 voxel {h * 1000:.2f} mm; grid {grid.shape.tolist()} = {np.prod(grid.shape) / 1e6:.1f} M")
    keys = list(bones)
    bone_label = occupancy([bones[k] for k in keys], grid)
    bone = bone_label >= 0
    distance = ndimage.distance_transform_edt(~bone, sampling=h).astype(np.float32)
    bone_trees = {k: cKDTree(snap[k]) for k in keys}

    def nearest_bone(x: np.ndarray) -> np.ndarray:
        d = np.array([bone_trees[k].query(x, workers=-1)[0] for k in keys])
        return np.array(keys)[d.argmin(0)]

    log("3 bone voxels", int(bone.sum()), "of", bone.size)
    for plan in plans.values():
        line = volume.route(
            volume.ended(plan.origin, plan.path, plan.insertion),
            distance,
            grid,
            params.route_margin_voxels * h,
            params.route_iterations,
        )
        d = grid.sample(distance, line[3:-3])
        plan.extra.update(line=line, line_inside_bone=float((d <= 0).mean()) if len(d) else 0.0)
    log(
        "3 routed; lines still touching bone (share of samples), worst:",
        round(max(p.extra["line_inside_bone"] for p in plans.values()), 3),
    )

    unit_of = {n: re.sub(r"_TENDON\w+$", "", n) for n in plans}
    units = sorted(set(unit_of.values()))
    members = {u: [n for n in plans if unit_of[n] == u] for u in units}
    target_m3 = np.array([sum(plans[n].extra["target_cm3"] for n in members[u]) * 1e-6 for u in units])
    candidate_sets = []
    for i, u in enumerate(units):
        lead = plans[members[u][0]]
        line = lead.extra["line"]
        spine = volume.belly(line, nearest_bone(line)) if rule.belly_span == "run" else line
        length, radius, shape = volume.belly_radius(spine, target_m3[i], rule.profile_floor)
        widths = radius * shape
        for n in members[u]:
            plans[n].extra.update(belly=spine, belly_len=length, radius=radius, w=widths, unit=u)
        pad = params.candidate_reach * radius * shape.max() + 2 * h
        candidate_sets.append(volume.candidates(spine, widths, pad, bone, grid, params.neighbours))
    reach = params.attach_reach_voxels * h
    near_bone = ndimage.binary_dilation(bone) & ~bone
    blocked = bone.copy()
    cores, snaps = [], []
    for u in units:
        found = [
            volume.core(plans[n].origin, plans[n].extra["line"], plans[n].insertion, blocked, near_bone, grid, reach)
            for n in members[u]
        ]
        cells = np.unique(np.vstack([f[0] for f in found]), axis=0)
        blocked[tuple(cells.T)] = True
        cores.append(np.ravel_multi_index(cells.T, grid.shape).astype(np.int64))
        snaps.append([end for f in found for end in f[1]])
    widths = [plans[members[u][0]].extra["w"] for u in units]
    ends = [
        [(c, widths[i][0] if k % 2 == 0 else widths[i][-1]) for k, c in enumerate(snaps[i])] for i in range(len(units))
    ]
    feet = volume.footprints(ends, blocked, bone_label, distance, grid, params.attach_shell_voxels)
    del blocked
    for i in range(len(units)):
        fixed = np.r_[cores[i], feet[i]]
        candidate_sets[i] = (
            np.r_[candidate_sets[i][0], fixed],
            np.r_[candidate_sets[i][1], np.zeros(len(fixed), np.float32)],
        )
    log(
        "4 volume units",
        len(units),
        "(toe slips merged); candidates per unit (k voxels):",
        int(np.mean([len(c[0]) for c in candidate_sets]) / 1000),
        "mean",
    )
    floor = np.array([len(c) + len(f) for c, f in zip(cores, feet, strict=True)]) * grid.voxel
    owner, rounds = volume.grow(
        candidate_sets, np.maximum(target_m3, floor), grid, params.growth_rounds, params.growth_tolerance
    )
    del candidate_sets
    unit_boxes = volume.boxes(owner, len(units))
    for i, u in enumerate(units):
        seeds = np.vstack(
            [grid.index(plans[members[u][0]].extra["belly"]), np.array(np.unravel_index(cores[i], grid.shape)).T]
        )
        volume.keep_main_piece(owner, i, seeds, unit_boxes[i])
    reached = volume.unit_volumes(owner, len(units), grid.voxel)
    ratio = reached / target_m3
    attached = {u: [c is not None and bool(owner[tuple(c)] == i) for c in snaps[i]] for i, u in enumerate(units)}
    log(
        "5 muscle ends touching bone:",
        sum(map(sum, attached.values())),
        "of",
        sum(map(len, attached.values())),
        "ends",
    )
    log(
        f"5 grown after {rounds} rounds; volume reached / target: median {np.median(ratio):.2f}, min {np.min(ratio):.2f} ({units[int(np.argmin(ratio))]}), max {np.max(ratio):.2f} ({units[int(np.argmax(ratio))]})"
    )

    meshes = {}
    for i, box in enumerate(volume.boxes(owner, len(units))):
        if box is not None:
            mesh = meshing.surface(owner, i, box, grid, params.mesh_sigma, params.mesh_level)
            if mesh is not None:
                meshes[units[i]] = mesh
    log("6 meshes", len(meshes), "watertight", sum(m.is_watertight for m in meshes.values()))
    pairs = meshing.overlaps(meshes)
    overlapping = [p for p in pairs if p[2] > 0]
    overlap_m3 = sum(p[2] for p in overlapping)
    log(
        f"6 mesh pairs checked {len(pairs)}; overlapping {len(overlapping)}; total overlap {overlap_m3 * 1e6:.4f} cm3 ({overlap_m3 / sum(m.volume for m in meshes.values()) * 100:.4f}% of muscle volume)"
    )
    depth = ndimage.distance_transform_edt(bone, sampling=h).astype(np.float32)
    in_bone = {u: meshing.depth_in_bone(m, depth, grid) for u, m in meshes.items()}
    log(
        "6 muscle surface inside bone deeper than one voxel: median share",
        round(float(np.median([v["share_deeper_than_1_voxel"] for v in in_bone.values()])), 4),
        "worst share",
        round(max(v["share_deeper_than_1_voxel"] for v in in_bone.values()), 4),
        "; deepest",
        round(max(v["max_depth_mm"] for v in in_bone.values()), 2),
        "mm",
    )
    return Sculpture(
        grid,
        bone,
        keys,
        bone_label,
        units,
        members,
        target_m3,
        owner,
        rounds,
        reached,
        meshes,
        pairs,
        overlapping,
        overlap_m3,
        in_bone,
        attached,
    )
