import colorsys
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from scipy.spatial import cKDTree

from . import borrow, shapes, volume
from .export import WRITERS
from .geometry import surface_points
from .meshio import save_arrays
from .sculpt import Rule, Sculpture, ends_on_bone, sculpt
from .volume import Grid


@dataclass
class Params:
    cases: list[str] = field(default_factory=lambda: ["human:centre", "rat:centre", "human:model"])
    belly_span: str = "full"
    profile_floor: float = 0.6
    model: str = "human"
    model_samples: int = 3000
    voxels_per_leg: float = 250
    contact_voxels: float = 1.5
    slices: int = 8
    snap_samples: int = 60000
    grid_pad_radii: float = 4
    route_margin_voxels: float = 1.5
    route_iterations: int = 80
    candidate_reach: float = 3.5
    attach_reach_voxels: float = 4
    attach_shell_voxels: float = 2
    neighbours: int = 8
    growth_rounds: int = 800
    growth_tolerance: float = 0.02
    mesh_sigma: float = 0.8
    mesh_level: float = 0.55


def rule(params: Params) -> Rule:
    return Rule(params.belly_span, params.profile_floor)


def key(name: str) -> str:
    return re.sub(r"\W+", "_", re.sub(r"^m\.|right ", "", name, flags=re.I)).strip("_").lower()


def occupancy(meshes: list, grid: Grid) -> np.ndarray:
    labels = np.full(grid.shape, -1, np.int8)
    for index, mesh in enumerate(meshes):
        volume.label(labels, index, shapes.mask(mesh, grid))
    return labels


def real_volumes(ref: shapes.Reference, h: float) -> dict[str, float]:
    grid = Grid.around(np.vstack([m.vertices for m in ref.muscles.values()]), 2 * h, h)
    bone = occupancy(list(ref.bones.values()), grid) >= 0
    return {name: float((shapes.mask(mesh, grid) & ~bone).sum() * grid.voxel) for name, mesh in ref.muscles.items()}


def scores(ref: shapes.Reference, shaped: Sculpture, groups: dict[str, list[str]]) -> tuple[dict, np.ndarray]:
    labels = np.full(shaped.grid.shape, -1, np.int16)
    claims = np.zeros(shaped.grid.shape, np.int16)
    out = {}
    for name, members in sorted(groups.items()):
        index = [shaped.units.index(u) for u in members]
        real = shapes.mask(ref.muscles[name], shaped.grid) & ~shaped.bone
        labels[real & (labels < 0)] = index[0]
        claims += real
        out[key(name)] = dict(
            dice=shapes.dice(np.isin(shaped.owner, index), real),
            real_cm3=float(real.sum() * shaped.grid.voxel * 1e6),
            grown_cm3=float(shaped.reached[index].sum() * 1e6),
            lines=len(index),
        )
    return dict(
        muscles=out,
        union_dice=shapes.dice(shaped.owner >= 0, labels >= 0),
        real_self_overlap=float((claims > 1).sum() / max((claims > 0).sum(), 1)),
    ), labels


def summary(report: dict) -> dict:
    out = {}
    for case, part in report["cases"].items():
        d = np.array([m["dice"] for m in part["muscles"].values()])
        out[case] = dict(
            muscles=len(d),
            dice_median=float(np.median(d)),
            dice_p10=float(np.percentile(d, 10)),
            dice_min=float(d.min()),
            dice_above_half=float((d > 0.5).mean()),
            union_dice=part["union_dice"],
            real_self_overlap=part["real_self_overlap"],
            overlap_pairs=part["overlap"]["overlapping"],
            overlap_cm3=part["overlap"]["volume_cm3"],
            growth_rounds=part["growth_rounds"],
            voxel_mm=part["voxel_mm"],
            ends_on_bone=ends_on_bone(part["attached"]),
        )
    return out


def colours(count: int) -> ListedColormap:
    return ListedColormap([colorsys.hsv_to_rgb((i * 0.618) % 1, 0.55, 0.85) for i in range(count)])


def slices_figure(shaped: Sculpture, labels: np.ndarray, out: Path, levels=(0.15, 0.3, 0.45, 0.6, 0.75, 0.9)) -> None:
    occupied = (labels >= 0) | (shaped.owner >= 0)
    spans = [np.flatnonzero(occupied.any(tuple(a for a in range(3) if a != c))) for c in range(3)]
    along = int(np.argmax([s[-1] - s[0] for s in spans]))
    across = [c for c in range(3) if c != along]
    fields = [np.moveaxis(f, along, -1) for f in (labels, shaped.owner, shaped.bone)]
    window = tuple(slice(spans[c][0], spans[c][-1] + 1) for c in across)
    span = spans[along]
    cuts = [int(span[0] + f * (span[-1] - span[0])) for f in levels]
    cmap = colours(len(shaped.units))
    figure = Figure(figsize=(2.6 * len(cuts), 5.6), dpi=130, layout="constrained")
    axes = figure.subplots(2, len(cuts))
    for col, cut in enumerate(cuts):
        for row, title in enumerate(("real", "grown")):
            ax = axes[row, col]
            ax.imshow(fields[2][(*window, cut)].T, cmap=ListedColormap(["white", "#9a9a9a"]), origin="lower")
            image = np.ma.masked_less(fields[row][(*window, cut)].T.astype(float), 0)
            ax.imshow(image, cmap=cmap, vmin=0, vmax=len(shaped.units) - 1, origin="lower", interpolation="nearest")
            ax.set_title(
                f"{title}, {(cut - span[0]) / (span[-1] - span[0] or 1):.0%} along", fontsize=8, color="#333333"
            )
            ax.set_axis_off()
    figure.savefig(out)


def export(ref: shapes.Reference, shaped: Sculpture, groups: dict[str, list[str]], path: Path) -> None:
    parts, extras = [], {}
    for region, mesh in ref.bones.items():
        parts.append((f"bone_{region}", mesh, (0.92, 0.89, 0.80)))
        extras[f"bone_{region}"] = dict(kind="bone", label=region)
    palette = colours(len(shaped.units)).colors
    for name, members in sorted(groups.items()):
        rgb = tuple(palette[shaped.units.index(members[0])])
        parts.append((f"real_{key(name)}", ref.muscles[name], (*rgb, 0.35)))
        extras[f"real_{key(name)}"] = dict(kind="real muscle", name=name)
        for unit in members:
            if unit in shaped.meshes:
                parts.append((f"grown_{unit}", shaped.meshes[unit], rgb))
                extras[f"grown_{unit}"] = dict(kind="grown muscle", muscle=name)
    WRITERS["glb"](path, parts, extras, dict(made_by="muscle-generator milestone 4", reference=ref.id, units="m"))


def save_case(path: Path, shaped: Sculpture, plans: dict, groups: dict[str, list[str]]) -> None:
    muscle_of = {unit: real for real, members in groups.items() for unit in members}
    lead = [plans[shaped.members[u][0]] for u in shaped.units]
    paths = [np.asarray(p.path, float) for p in lead]
    save_arrays(
        path,
        dict(
            lo=shaped.grid.lo,
            h=np.array(shaped.grid.h),
            owner=shaped.owner,
            bone_label=shaped.bone_label,
            regions=np.array(shaped.regions),
            units=np.array(shaped.units),
            muscles=np.array([muscle_of[u] for u in shaped.units]),
            sources=np.array([p.extra.get("source", "") for p in lead]),
            origin=np.array([p.origin for p in lead], float),
            insertion=np.array([p.insertion for p in lead], float),
            origin_bone=np.array([p.origin_bone for p in lead]),
            insertion_bone=np.array([p.insertion_bone for p in lead]),
            path=np.vstack(paths),
            path_start=np.cumsum([0] + [len(p) for p in paths])[:-1],
            path_region=np.array([r for p in lead for r in p.extra.get("regions", [""] * len(p.path))]),
        ),
    )


def evaluate(ref: shapes.Reference, line: str, params: Params, legs: Path, out: Path, log=print) -> dict:
    leg = sum(np.ptp(ref.bones[k].vertices, 0).max() for k in ("femur", "shank"))
    h = leg / params.voxels_per_leg
    snap = {k: surface_points(m, params.snap_samples) for k, m in ref.bones.items()}
    trees = {k: cKDTree(p) for k, p in snap.items()}
    targets = real_volumes(ref, h)
    if line == "model":
        fitting = borrow.Params(samples=params.model_samples)
        plans, groups = shapes.model_plans(ref, legs, params.model, fitting, targets)
    else:
        plans, groups = {}, {}
        for name, mesh in ref.muscles.items():
            plan = shapes.oracle_plan(key(name), mesh, trees, params.contact_voxels * h, params.slices)
            plan.extra["target_cm3"] = targets[name] * 1e6
            plans[plan.name] = plan
            groups[name] = [plan.name]
    log("1 reference", ref.id, "muscles", len(plans), f"leg {leg * 100:.1f} cm")
    shaped = sculpt(ref.bones, snap, plans, h, params, log, rule(params), occupancy)
    scored, labels = scores(ref, shaped, groups)
    slices_figure(shaped, labels, out / f"{ref.id}_{line}_slices.png")
    export(ref, shaped, groups, out / f"{ref.id}_{line}.glb")
    save_case(out / f"{ref.id}_{line}.npz", shaped, plans, groups)
    return dict(
        voxel_mm=h * 1000,
        growth_rounds=shaped.rounds,
        overlap=dict(
            pairs_checked=len(shaped.pairs),
            overlapping=len(shaped.overlapping),
            volume_cm3=float(shaped.overlap_m3 * 1e6),
        ),
        lines={n: dict(origin=p.origin_bone, insertion=p.insertion_bone) for n, p in plans.items()},
        attached=shaped.attached,
        **scored,
    )


def run(params: Params, volumes: Path, legs: Path, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for case in params.cases:
        reference, line = case.split(":")
        cases[case.replace(":", "_")] = evaluate(shapes.load(volumes, reference), line, params, legs, out, log)
    report = dict(rule=asdict(rule(params)), cases=cases)
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for case, s in summary(report).items():
        log("7", case, "dice median", round(s["dice_median"], 3), "union", round(s["union_dice"], 3))
    return report
