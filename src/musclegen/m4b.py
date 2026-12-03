import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

from . import borrow, fibres, m4, moments, shapes
from .export import WRITERS
from .export.glb import polylines

KNEE_EXTENSORS = ("rectus_femoris", "vastus_lateralis", "vastus_medialis", "vastus_intermedius")


@dataclass
class Params:
    cases: list[str] = field(
        default_factory=lambda: ["human:real", "human:centre", "human:model", "rat:real", "rat:centre"]
    )
    model: str = "human"
    model_file: str = "git/MS-Human-700/MS-Human-700.xml"
    fibres: int = 64
    points: int = 32
    seed: int = 0
    min_fibres: int = 20
    grown_refine: int = 2
    grown_cells: int = 4000
    grown_refine_max: int = 4
    real_cells: int = 250000
    real_box_cells: int = 6000000
    real_finest: float = 0.125
    step: float = 0.25
    stall: int = 16
    rtol: float = 1e-8
    binding_curve: float = 0.0
    delta_deg: float = 1.0
    strong_cm: float = 1.0
    poses: dict[str, list[float]] = field(
        default_factory=lambda: {"hip_flexion_r": [60.0], "knee_angle_r": [90.0], "ankle_angle_r": [-30.0, 20.0]}
    )
    workers: int = 4


@dataclass
class Task:
    case: str
    key: str
    muscle: str
    source: str
    origin: np.ndarray
    insertion: np.ndarray
    bones: tuple[str, str]
    regions: list[str]
    line: np.ndarray
    line_regions: list[str]
    domain: fibres.Domain | None = None
    refine: int = 1
    mesh: trimesh.Trimesh | None = None
    bone_meshes: list | None = None
    voxel: float = 0.0
    cost: float = 0.0


@dataclass
class Case:
    reference: shapes.Reference
    grid: dict


def load_case(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def grown_tasks(case: str, grid: dict, params: Params) -> list[Task]:
    owner, h, lo = grid["owner"], float(grid["h"]), grid["lo"]
    boxes = ndimage.find_objects(owner.astype(np.int32) + 1, max_label=len(grid["units"]))
    starts = [*grid["path_start"].tolist(), len(grid["path"])]
    tasks = []
    for i, unit in enumerate(grid["units"]):
        if boxes[i] is None:
            continue
        a = np.array([max(s.start - 2, 0) for s in boxes[i]])
        b = np.array([min(s.stop + 2, n) for s, n in zip(boxes[i], owner.shape, strict=True)])
        box = tuple(slice(x, y) for x, y in zip(a, b, strict=True))
        domain = fibres.Domain(owner[box] == i, grid["bone_label"][box], lo + a * h, h)
        cells = int(domain.mask.sum())
        refine = max(params.grown_refine, fibres.refinement(cells, params.grown_cells, params.grown_refine_max))
        tasks.append(
            Task(
                case,
                str(unit),
                str(grid["muscles"][i]),
                str(grid["sources"][i]),
                grid["origin"][i],
                grid["insertion"][i],
                (str(grid["origin_bone"][i]), str(grid["insertion_bone"][i])),
                [str(r) for r in grid["regions"]],
                grid["path"][starts[i] : starts[i + 1]],
                [str(r) for r in grid["path_region"][starts[i] : starts[i + 1]]],
                domain=domain,
                refine=refine,
                cost=cells * refine**3,
            )
        )
    return tasks


def real_tasks(case: str, ref: shapes.Reference, grid: dict, params: Params) -> list[Task]:
    h = float(grid["h"])
    volumes = m4.real_volumes(ref, h)
    by_name = {str(n): i for i, n in enumerate(grid["muscles"])}
    tasks = []
    for name, mesh in ref.muscles.items():
        i = by_name[name]
        box = float(np.prod(np.ptp(np.asarray(mesh.vertices), 0)))
        voxel = fibres.real_voxel(
            volumes[name], box, params.real_cells, params.real_box_cells, h, params.real_finest, 1
        )
        tasks.append(
            Task(
                case,
                str(grid["units"][i]),
                name,
                "",
                grid["origin"][i],
                grid["insertion"][i],
                (str(grid["origin_bone"][i]), str(grid["insertion_bone"][i])),
                list(ref.bones),
                np.empty((0, 3)),
                [],
                mesh=mesh,
                bone_meshes=list(ref.bones.values()),
                voxel=voxel,
                cost=10 * volumes[name] / voxel**3,
            )
        )
    return tasks


def work(job: tuple[Task, Params]) -> tuple[fibres.Bundle | None, dict, float]:
    task, params = job
    if task.domain is not None:
        domain = task.domain.refined(task.refine)
    else:
        domain = fibres.mesh_domain(task.mesh, task.bone_meshes, task.voxel)
    made, info = fibres.bundle(
        domain,
        task.origin,
        task.insertion,
        params.fibres,
        params.points,
        fibres.seed_of(f"{task.case}:{task.key}", params.seed),
        step=params.step,
        rtol=params.rtol,
        stall=params.stall,
    )
    return made, info, domain.h


def run_all(tasks: list[Task], params: Params) -> list[tuple]:
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i].cost)
    with ProcessPoolExecutor(params.workers) as pool:
        futures = {i: pool.submit(work, (tasks[i], params)) for i in order}
        return [futures[i].result() for i in range(len(tasks))]


@dataclass
class Frame:
    joints: dict[str, moments.Joint]
    scale: float
    lines: dict[str, dict]
    groups: dict[str, list[str]]


def frame(ref: shapes.Reference, legs: Path, raw: Path, params: Params, samples: int) -> Frame:
    fitting = borrow.Params(samples=samples)
    fitted = shapes.model_fits(ref, legs, params.model, fitting)
    donor, target, fits = fitted
    joints = moments.joints(donor.leg, donor.region_of, fits)
    plans, groups = shapes.model_plans(ref, legs, params.model, fitting, dict.fromkeys(ref.muscles, 1.0), fitted)
    sources = [p.extra["source"] for p in plans.values()]
    arms = moments.reference(raw / params.model_file, sources)
    forces = {m.name: m.max_force or 1.0 for m in donor.leg.muscles}
    scale = target.femur / donor.femur
    delta = math.radians(params.delta_deg)
    lines = {}
    for name, plan in plans.items():
        levels = np.array([moments.LEVEL[r] for r in plan.extra["regions"]])[None]
        straight = {
            dof: float(moments.moment_arms(plan.path[None], moments.rigid(levels), joint, delta)[0])
            for dof, joint in joints.items()
        }
        source = plan.extra["source"]
        lines[name] = dict(
            source=source,
            force=forces[source],
            model={dof: arms[source][dof] * scale for dof in joints},
            straight=straight,
        )
    return Frame(joints, scale, lines, groups)


def weighted(values: list[dict[str, float]], weights: list[float], dofs) -> dict[str, float]:
    total = sum(weights)
    return {dof: sum(w * v[dof] for v, w in zip(values, weights, strict=True)) / total for dof in dofs}


def lookup(labels: np.ndarray, lo: np.ndarray, h: float, points: np.ndarray) -> np.ndarray:
    cells = np.round((points - lo) / h).astype(int)
    ok = np.all((cells >= 0) & (cells < labels.shape), axis=-1)
    out = np.full(points.shape[:-1], -1, np.int16)
    out[ok] = labels[tuple(cells[ok].T)]
    return out


def penetration(paths: np.ndarray, joint: moments.Joint, angle: float, rest: dict, levels: np.ndarray) -> np.ndarray:
    labels, lo, h = rest["bone_label"], rest["lo"], float(rest["h"])
    here = lookup(labels, lo, h, paths)
    fixed = (here >= 0) & (levels[np.maximum(here, 0)] < joint.level)
    there = lookup(labels, lo, h, moments.turn(paths, joint, -angle))
    turned = (there >= 0) & (levels[np.maximum(there, 0)] >= joint.level)
    return fixed | turned


def motion(paths: np.ndarray, bound, joints: dict, poses: dict, rest: dict, levels: np.ndarray) -> dict:
    out = {}
    still = np.linalg.norm(np.diff(paths, axis=1), axis=2)
    for dof, angles in poses.items():
        for angle in [0.0, *angles]:
            posed = moments.moved(paths, *bound, joints[dof], math.radians(angle))
            ratio = np.linalg.norm(np.diff(posed, axis=1), axis=2) / np.maximum(still, 1e-12)
            out[f"{dof}:{angle:g}"] = dict(
                inside_bone=float(penetration(posed[:, 1:-1], joints[dof], math.radians(angle), rest, levels).mean()),
                stretch_max=ratio.max(1).tolist(),
                stretch_min=ratio.min(1).tolist(),
            )
    return out


def own_share(paths: np.ndarray, grid: dict, unit: int) -> tuple[float, float]:
    inner = paths[:, 1:-1].reshape(-1, 3)
    owner = lookup(grid["owner"], grid["lo"], float(grid["h"]), inner)
    bone = lookup(grid["bone_label"], grid["lo"], float(grid["h"]), inner)
    return float((owner == unit).mean()), float(((owner >= 0) & (owner != unit) | (bone >= 0)).mean())


def same_bone(a: str, b: str) -> bool:
    return moments.LEVEL.get(a) == moments.LEVEL.get(b)


def muscle_entry(task: Task, made, info: dict, voxel: float, params: Params) -> dict:
    entry = dict(
        muscle=task.muscle,
        voxel_mm=voxel * 1000,
        **info,
        seeded=made.seeded if made else 0,
        complete=made.complete if made else 0,
    )
    if made is None or not made.complete:
        return entry
    labels = [task.regions[info["origin_label"]], task.regions[info["insertion_label"]]]
    length = moments.lengths(made.fibres)
    entry.update(
        cells=made.cells,
        coverage=made.coverage,
        projected=made.projected / max(made.steps, 1),
        snapped=made.snapped,
        solver_iterations=made.solver_iterations,
        end_bones=labels,
        right_bones=bool(same_bone(labels[0], task.bones[0]) and same_bone(labels[1], task.bones[1])),
        length_mm=float(np.median(length) * 1000),
        length_cv=float(length.std() / length.mean()),
    )
    return entry


def summarise_arms(entries: dict, frame: Frame, case_line: str, strong: float) -> dict:
    pairs, knee = [], []
    for entry in entries.values():
        if "arms" not in entry:
            continue
        for dof, arm in entry["arms"].items():
            model = entry["model_arm"][dof]
            if abs(model) < strong:
                continue
            (knee if dof == "knee_angle_r" and entry["key"] in KNEE_EXTENSORS else pairs).append((arm["mean"], model))
    out = {}
    for name, found in (("", pairs), ("knee_extensors_", knee)):
        if found:
            a, m = np.array(found).T
            out[f"{name}pairs"] = len(found)
            out[f"{name}sign_agreement"] = float((np.sign(a) == np.sign(m)).mean())
            out[f"{name}error_median_mm"] = float(np.median(np.abs(a - m)) * 1000)
            if not name:
                out["error_p90_mm"] = float(np.percentile(np.abs(a - m), 90) * 1000)
    hits = [h for entry in entries.values() if "range_hits" in entry for h in entry["range_hits"]]
    if hits:
        out["range_hits"] = float(np.mean(hits))
        out["range_lines"] = len(hits)
    if case_line == "model":
        gaps = [g for entry in entries.values() for g in entry.get("line_gaps_mm", [])]
        out["line_consistency_median_mm"] = float(np.median(gaps)) if gaps else None
    return out


def run(
    params: Params, m4_params: m4.Params, volumes: Path, legs: Path, raw: Path, m4_out: Path, out: Path, log=print
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    refs, grids, tasks = {}, {}, []
    for case in params.cases:
        ref_id, line = case.split(":")
        refs.setdefault(ref_id, shapes.load(volumes, ref_id))
        source = "centre" if line == "real" else line
        grids[case] = load_case(m4_out / f"{ref_id}_{source}.npz")
        made = (
            real_tasks(case, refs[ref_id], grids[case], params)
            if line == "real"
            else grown_tasks(case, grids[case], params)
        )
        log("1", case, "muscles", len(made))
        tasks += made
    results = run_all(tasks, params)
    log("2 fibres traced for", len(tasks), "muscles")
    frames = {
        ref_id: frame(refs[ref_id], legs, raw, params, m4_params.model_samples)
        for ref_id in refs
        if ref_id == params.model
    }
    delta, strong = math.radians(params.delta_deg), params.strong_cm / 100
    report = {}
    for case in params.cases:
        ref_id, line = case.split(":")
        grid = grids[case]
        fr = frames.get(ref_id)
        rest = grid
        levels = np.array([moments.LEVEL[r] for r in rest["regions"]]) if fr else None
        entries, parts, extras = {}, [], {}
        for region, mesh in refs[ref_id].bones.items():
            parts.append((f"bone_{region}", mesh, (0.92, 0.89, 0.80)))
            extras[f"bone_{region}"] = dict(kind="bone", label=region)
        mine = [(t, r) for t, r in zip(tasks, results, strict=True) if t.case == case]
        palette = m4.colours(len(mine)).colors
        for k, (task, (made, info, voxel)) in enumerate(mine):
            entry = muscle_entry(task, made, info, voxel, params)
            entry["key"] = m4.key(task.muscle)
            entries[task.key] = entry
            if made is None or made.complete < params.min_fibres:
                continue
            if line != "real":
                unit = [str(u) for u in grid["units"]].index(task.key)
                entry["inside_own"], entry["inside_other"] = own_share(made.fibres, grid, unit)
            parts.append((f"fibres_{task.key}", polylines(made.fibres), tuple(palette[k])))
            extras[f"fibres_{task.key}"] = dict(kind="fibres", muscle=task.muscle, count=int(made.complete))
            if fr is None:
                continue
            ends = [
                moments.LEVEL[task.regions[info["origin_label"]]],
                moments.LEVEL[task.regions[info["insertion_label"]]],
            ]
            bound = moments.binding(made.fibres, *ends, params.binding_curve)
            arms = {dof: moments.moment_arms(made.fibres, bound, j, delta) for dof, j in fr.joints.items()}
            entry["arms"] = {
                dof: dict(mean=float(a.mean()), p5=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)))
                for dof, a in arms.items()
            }
            lines = [fr.lines[n] for n in fr.groups.get(task.muscle, []) if n in fr.lines]
            if line == "model":
                lines = [fr.lines[task.key]] if task.key in fr.lines else []
                own = fr.lines.get(task.key)
                if own:
                    entry["line_gaps_mm"] = [
                        abs(entry["arms"][dof]["mean"] - own["straight"][dof]) * 1000
                        for dof in fr.joints
                        if abs(own["straight"][dof]) >= strong
                    ]
            if lines:
                entry["model_arm"] = weighted([ln["model"] for ln in lines], [ln["force"] for ln in lines], fr.joints)
                entry["straight_arm"] = weighted(
                    [ln["straight"] for ln in lines], [ln["force"] for ln in lines], fr.joints
                )
                if len(lines) >= 2:
                    entry["range_hits"] = [
                        bool(entry["arms"][dof]["p5"] <= ln["model"][dof] <= entry["arms"][dof]["p95"])
                        for ln in lines
                        for dof in fr.joints
                        if abs(ln["model"][dof]) >= strong
                    ]
            else:
                del entry["arms"]
                continue
            entry["motion"] = motion(made.fibres, bound, fr.joints, params.poses, rest, levels)
        tag = case.replace(":", "_")
        WRITERS["glb"](
            out / f"{tag}.glb",
            parts,
            extras,
            dict(made_by="muscle-generator milestone 4b", reference=ref_id, case=case, units="m"),
        )
        report[tag] = dict(muscles=entries)
        if fr is not None:
            report[tag]["arms"] = summarise_arms(entries, fr, line, strong)
            if line == "real":
                report[tag]["straight_lines"] = straight_floor(fr, strong)
        log("3", case, "fibres written")
    (out / "report.json").write_text(
        json.dumps(
            dict(params={k: v for k, v in asdict(params).items() if k != "workers"}, cases=report),
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    return report


def straight_floor(fr: Frame, strong: float) -> dict:
    gaps = [
        abs(ln["straight"][dof] - ln["model"][dof])
        for ln in fr.lines.values()
        for dof in fr.joints
        if abs(ln["model"][dof]) >= strong
    ]
    signs = [
        np.sign(ln["straight"][dof]) == np.sign(ln["model"][dof])
        for ln in fr.lines.values()
        for dof in fr.joints
        if abs(ln["model"][dof]) >= strong
    ]
    return dict(pairs=len(gaps), sign_agreement=float(np.mean(signs)), error_median_mm=float(np.median(gaps) * 1000))


def summary(report: dict, params: Params) -> dict:
    out = {}
    for case, part in report["cases"].items():
        entries = list(part["muscles"].values())
        traced = [e for e in entries if e.get("complete")]
        full = [e for e in entries if e.get("complete", 0) >= params.min_fibres]
        seeded = sum(e["seeded"] for e in entries)
        s = dict(
            muscles=len(entries),
            with_fibres=len(full),
            no_attachment=sum(1 for e in entries if not e.get("origin_faces") or not e.get("insertion_faces")),
            seeded=seeded,
            completion=sum(e["complete"] for e in entries) / max(seeded, 1),
            right_bones=float(np.mean([e["right_bones"] for e in traced])) if traced else 0.0,
            coverage_median=float(np.median([e["coverage"] for e in full])) if full else 0.0,
            length_cv_median=float(np.median([e["length_cv"] for e in full])) if full else 0.0,
            projected_max=float(max(e["projected"] for e in traced)) if traced else 0.0,
            snapped=int(sum(e["snapped"] for e in traced)),
            voxel_mm_median=float(np.median([e["voxel_mm"] for e in entries])),
            solver_iterations_max=int(max(e["solver_iterations"] for e in traced)) if traced else 0,
        )
        own = [e["inside_own"] for e in full if "inside_own" in e]
        if own:
            s["inside_own_min"] = float(min(own))
            s["inside_other_max"] = float(max(e["inside_other"] for e in full if "inside_other" in e))
        s.update({f"arms.{k}": v for k, v in part.get("arms", {}).items()})
        s.update({f"straight_lines.{k}": v for k, v in part.get("straight_lines", {}).items()})
        poses = {}
        for e in full:
            for pose, m in e.get("motion", {}).items():
                poses.setdefault(pose, dict(inside=[], stretch=[], squeeze=[]))
                poses[pose]["inside"].append(m["inside_bone"])
                poses[pose]["stretch"] += m["stretch_max"]
                poses[pose]["squeeze"] += m["stretch_min"]
        for pose, m in poses.items():
            s[f"motion.{pose}.inside_bone_median"] = float(np.median(m["inside"]))
            s[f"motion.{pose}.inside_bone_max"] = float(np.max(m["inside"]))
            s[f"motion.{pose}.stretch_p95"] = float(np.percentile(m["stretch"], 95))
            s[f"motion.{pose}.squeeze_p5"] = float(np.percentile(m["squeeze"], 5))
        out[case] = s
    return out
