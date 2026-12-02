import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .geometry import surface_points
from .leg import Bone, Leg, Model, label, mirror_x, right_leg
from .names import record_for
from .readers import mujoco, opensim, simm
from .sources import SOURCES, Source

PLACEHOLDER_VERTICES = 50
NEAR_BONE = 0.05
FROG_RENAME = {"FemurL": "FemurR", "TibFibL": "TibFibR", "TarsalsL": "TarsalsR"}


def read_model(source: Source, data: Path) -> Model:
    path = data / source.path
    if source.reader == "opensim":
        return opensim.read(path)
    if source.reader == "simm":
        return simm.read(path)
    model = mujoco.read(path, source.tendon_side)
    if source.mirror:
        model = mirror_x(model, FROG_RENAME, set(FROG_RENAME.values()), source.tendon_side.lstrip("^"))
    return model


def mesh_file(body: str) -> str:
    return re.sub(r"[^\w.-]", "_", body) + ".ply"


def merged(meshes: list[tuple[np.ndarray, np.ndarray]]) -> trimesh.Trimesh:
    vertices = np.vstack([v for v, _ in meshes])
    offsets = np.cumsum([0] + [len(v) for v, _ in meshes[:-1]])
    faces = np.vstack([f + o for (_, f), o in zip(meshes, offsets, strict=True)])
    return trimesh.Trimesh(vertices, faces, process=False)


def attachment_offsets(leg: Leg, meshes: dict[str, trimesh.Trimesh]) -> list[str]:
    trees, notes = {}, []
    for bone in leg.bones:
        mesh = meshes.get(bone.name)
        if mesh is None:
            continue
        if len(mesh.vertices) < PLACEHOLDER_VERTICES:
            notes.append(f"{bone.name} is a placeholder")
            continue
        points = surface_points(mesh, 20000, with_vertices=True)
        trees[bone.name] = (cKDTree(points), np.ptp(points, axis=0).max())
    notes += [f"{b.name} has no mesh" for b in leg.bones if not b.mesh]
    for muscle in leg.muscles:
        for key, point in (("origin_off", muscle.path[0]), ("insertion_off", muscle.path[-1])):
            tree = trees.get(point.bone)
            setattr(muscle, key, None if tree is None else float(tree[0].query(point.world)[0] / tree[1]))
    return notes


def build_leg(source: Source, data: Path, out: Path) -> tuple[dict, dict]:
    model = read_model(source, data)
    _, bone_names, keep = right_leg(model, source.femur_hint)
    if source.drop_left_prefixed:
        names = {m.name for m in keep}
        keep = [m for m in keep if not (m.name[:1] == "l" and m.name[1:] in names)]
    folder = out / source.id
    (folder / "bones").mkdir(parents=True, exist_ok=True)
    for old in (folder / "bones").glob("*.ply"):
        old.unlink()
    bones, meshes = [], {}
    for name in bone_names:
        parts = model.meshes.get(name, [])
        if parts:
            merged(parts).export(folder / "bones" / mesh_file(name))
            meshes[name] = trimesh.load(folder / "bones" / mesh_file(name), process=False)
        frame = model.world.get(name)
        bones.append(
            Bone(
                name,
                label(name),
                model.parent.get(name),
                "bones/" + mesh_file(name) if parts else None,
                None if frame is None else np.asarray(frame).tolist(),
            )
        )
    muscles = [
        replace(
            m,
            **dict(zip(("record", "record_confidence", "record_note"), record_for(source.family, m.name), strict=True)),
        )
        for m in keep
    ]
    leg = Leg(
        id=source.id,
        species=source.species,
        group=source.group,
        living=source.living,
        reconstruction=source.reconstruction,
        functional_groups=source.family == "functional",
        licence=source.licence,
        source=source.url,
        file=source.path,
        note=source.note,
        units="m",
        side="right",
        pose="model default",
        bones=bones,
        joints=[j for j in model.joints if j.child in bone_names],
        muscles=muscles,
    )
    notes = attachment_offsets(leg, meshes)
    (folder / "leg.json").write_text(leg.to_json())
    ends = [x for m in leg.muscles for x in (m.origin_off, m.insertion_off)]
    count = dict(
        muscles=len(muscles),
        mapped=sum(m.record is not None for m in muscles),
        groups=len({m.record for m in muscles if m.record}),
        ends_ok=sum(e is not None and e <= NEAR_BONE for e in ends),
        ends_off=sum(e is not None and e > NEAR_BONE for e in ends),
        ends_no_surface=sum(e is None for e in ends),
    )
    entry = dict(
        id=source.id,
        species=source.species,
        group=source.group,
        living=source.living,
        reconstruction=source.reconstruction,
        functional_groups=leg.functional_groups,
        muscles=count["muscles"],
        mapped=count["mapped"],
        licence=source.licence,
        source=source.url,
        groups=count["groups"],
        ends_ok=count["ends_ok"],
        ends_off=count["ends_off"],
        ends_no_surface=count["ends_no_surface"],
    )
    return entry, dict(id=source.id, **count, notes=notes)


def coverage(legs: Path, index: list[dict]) -> dict:
    anatomical = [e for e in index if not e["functional_groups"]]
    groups = sorted({e["group"] for e in anatomical}, key=[e["group"] for e in anatomical].index)
    table: dict[str, dict[str, int]] = {}
    for e in anatomical:
        records = {m.record for m in Leg.load(legs / e["id"] / "leg.json").muscles if m.record}
        for record in records:
            table.setdefault(record, dict.fromkeys(groups, 0))[e["group"]] += 1
    totals = {g: sum(e["group"] == g for e in anatomical) for g in groups}
    rows = sorted(table.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
    return dict(legs_per_group=totals, records={r: dict(c, all=sum(c.values())) for r, c in rows})


def total(summary: list[dict], key: str) -> int:
    return sum(s[key] for s in summary)


def build(data: Path, out: Path, workers: int = 4, sources: list[Source] = SOURCES) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(build_leg, sources, [data] * len(sources), [out] * len(sources)))
    index, summary = [r[0] for r in results], [r[1] for r in results]
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    cover = coverage(out, index)
    (out / "coverage.json").write_text(json.dumps(cover, indent=1))
    return dict(
        legs=len(index),
        muscles=total(summary, "muscles"),
        mapped=total(summary, "mapped"),
        ends_ok=total(summary, "ends_ok"),
        ends_off=total(summary, "ends_off"),
        ends_no_surface=total(summary, "ends_no_surface"),
        groups_used=len(cover["records"]),
        groups_in_all_anatomical=sum(
            r["all"] == sum(cover["legs_per_group"].values()) for r in cover["records"].values()
        ),
    )
