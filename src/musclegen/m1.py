import colorsys
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .export import WRITERS
from .geometry import surface_points, tube
from .sculpt import ends_on_bone, sculpt
from .sides import base_name
from .transfer import carry, consensus, load_body
from .xmltools import parse

RAJAGOPAL = dict(
    AB=("addbrev",),
    AL=("addlong",),
    AM=("addmagDist", "addmagIsch", "addmagMid", "addmagProx"),
    BFL=("bflh",),
    BFS=("bfsh",),
    EHL=("ehl",),
    FHL=("fhl",),
    GMax=("glmax1", "glmax2", "glmax3"),
    GMed=("glmed1", "glmed2", "glmed3"),
    GMin=("glmin1", "glmin2", "glmin3"),
    GRA=("grac",),
    ILI=("iliacus",),
    LG=("gaslat",),
    MG=("gasmed",),
    PB=("perbrev",),
    PIRI=("piri",),
    PL=("perlong",),
    RF=("recfem",),
    SAR=("sart",),
    SM=("semimem",),
    SOL=("soleus",),
    ST=("semiten",),
    TA=("tibant",),
    TP=("tibpost",),
    VI=("vasint",),
    VL=("vaslat",),
    VMed=("vasmed",),
)
FIXED_CM3 = dict(PECT=55.0)
SPLIT_SLIPS = dict(edl=("EDL_TENDON", ("II", "III", "IV", "V")), fdl=("FDL_TENDON", ("II", "III", "IV", "V")))


@dataclass
class Params:
    target: str = "gibbon"
    donors: list[str] = field(
        default_factory=lambda: ["bonobo", "chimpanzee", "gorilla", "orangutan", "siamang", "macaque"]
    )
    reference: str = "human"
    stress_pa: float = 0.3e6
    specific_tension_n_per_cm2: float = 60.0
    fit_samples: int = 6000
    snap_samples: int = 60000
    min_donors: int = 3
    voxels_per_leg: float = 330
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
    tube_sides: int = 14
    writer: str = "glb"


def human_volumes_cm3(osim: Path, specific_tension: float) -> dict[str, float]:
    out = {}
    for m in parse(osim).iter():
        name = m.get("name") or ""
        if "Muscle" in m.tag and m.find("max_isometric_force") is not None and name.endswith("_r"):
            out[name[:-2]] = (
                float(m.findtext("max_isometric_force"))
                * float(m.findtext("optimal_fiber_length"))
                / (specific_tension * 1e4)
                * 1e6
            )
    return out


def target_volumes_cm3(human: dict[str, float]) -> dict[str, float]:
    table = {k: sum(human[x] for x in names) for k, names in RAJAGOPAL.items()}
    table.update(FIXED_CM3)
    for source, (prefix, toes) in SPLIT_SLIPS.items():
        for toe in toes:
            table[prefix + toe] = human[source] / len(toes)
    return table


def length_of(mesh) -> float:
    return np.ptp(mesh.vertices, 0).max()


def colour(i: int) -> tuple:
    return colorsys.hsv_to_rgb((i * 0.618) % 1, 0.55, 0.75)


def summary(report: dict) -> dict:
    volumes = [v for v in report["volumes"].values() if "volume_cm3" in v]
    ratios = np.array([v["volume_ratio"] for v in report["volumes"].values()])
    lines = report["lines"].values()
    depth = [v["surface_in_bone"] for v in report["volumes"].values() if v["surface_in_bone"]]
    fit = np.array(list(report["bone_fit_error_mm"].values()))
    return dict(
        muscles=len(report["lines"]),
        volume_units=len(report["volumes"]),
        same_bones=sum(bool(v["same_bones"]) for v in lines),
        attachment_error_median=report["attachment_error_share_of_femur"]["median"],
        attachment_error_p90=report["attachment_error_share_of_femur"]["p90"],
        attachment_error_worst=report["attachment_error_share_of_femur"]["worst"],
        overlap_pairs_checked=report["overlap"]["pairs_checked"],
        overlap_pairs=report["overlap"]["overlapping"],
        overlap_cm3=report["overlap"]["volume_cm3"],
        volume_ratio_median=float(np.median(ratios)),
        volume_ratio_min=float(ratios.min()),
        volume_ratio_max=float(ratios.max()),
        volumes_off_10pct=int((np.abs(ratios - 1) > 0.1).sum()),
        volume_total_cm3=float(sum(v["volume_cm3"] for v in volumes)),
        volume_target_cm3=float(sum(v["target_volume_cm3"] for v in volumes)),
        force_total_n=float(sum(v["force_natural_muscle_N"] for v in volumes)),
        bone_depth_max_mm=max(d["max_depth_mm"] for d in depth),
        bone_surface_share_max=max(d["share_deeper_than_1_voxel"] for d in depth),
        line_inside_bone_max=max(v["line_inside_bone"] for v in lines),
        bone_fit_median_mm=float(np.median(fit)),
        bone_fit_max_mm=float(fit.max()),
        voxel_mm=report["voxel_mm"],
        ends_on_bone=ends_on_bone({u: v["attached"] for u, v in report["volumes"].items()}),
    )


def run(params: Params, legs: Path, rajagopal: Path, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    target = load_body(legs, params.target)
    log("target", params.target, "bones", list(target.bones))
    fit_points = {k: surface_points(m, params.fit_samples) for k, m in target.bones.items()}
    snap_points = {k: surface_points(m, params.snap_samples) for k, m in target.bones.items()}
    snap_trees = {k: cKDTree(p) for k, p in snap_points.items()}
    fits, carried = {}, {}
    for donor_id in params.donors:
        donor_fits = carry(load_body(legs, donor_id), fit_points, params.fit_samples, carried, donor_id)
        fits.update({(donor_id, k): v for k, v in donor_fits.items()})
        log("1 fitted", donor_id, " ".join(f"{k}:{v[2] * 1000:.1f}mm" for k, v in donor_fits.items()))

    def snap(key: str, x: np.ndarray) -> np.ndarray:
        return snap_points[key][snap_trees[key].query(x)[1]]

    plans = consensus(carried, snap, params.min_donors)
    log("2 attachments for", len(plans), "muscles")

    femur_len, shank_len = length_of(target.bones["femur"]), length_of(target.bones["shank"])
    leg_len = femur_len + shank_len
    reference = load_body(legs, params.reference)
    human_leg = length_of(reference.bones["femur"]) + length_of(reference.bones["shank"])
    scale = leg_len / human_leg
    table = target_volumes_cm3(human_volumes_cm3(rajagopal, params.specific_tension_n_per_cm2))
    for plan in plans.values():
        plan.extra["target_cm3"] = table[plan.name] * scale**3
    h = leg_len / params.voxels_per_leg
    all_vertices = np.vstack([m.vertices for m in target.bones.values()])
    log(f"3 leg {leg_len * 100:.1f} cm (human {human_leg * 100:.1f} cm, scale {scale:.3f})")
    shaped = sculpt(target.bones, snap_points, plans, h, params, log)
    units, members, target_m3, reached = shaped.units, shaped.members, shaped.target_m3, shaped.reached
    meshes, pairs, overlapping, overlap_m3 = shaped.meshes, shaped.pairs, shaped.overlapping, shaped.overlap_m3
    in_bone = shaped.in_bone

    real = {base_name(m.name): m for m in target.leg.muscles}
    errors = []
    for name, plan in plans.items():
        r = real.get(name)
        if not r:
            continue
        eo = np.linalg.norm(plan.origin - np.array(r.path[0].world))
        ei = np.linalg.norm(plan.insertion - np.array(r.path[-1].world))
        same = (
            target.key_of.get(r.path[0].bone) == plan.origin_bone
            and target.key_of.get(r.path[-1].bone) == plan.insertion_bone
        )
        plan.extra.update(err_origin=eo / femur_len, err_insertion=ei / femur_len, same_bones=bool(same))
        errors += [eo / femur_len, ei / femur_len]
    errors = np.array(errors)
    same_bones = sum(p.extra.get("same_bones", False) for p in plans.values())
    log(
        f"7 attachment error / femur length: median {np.median(errors) * 100:.1f}%, 90% {np.percentile(errors, 90) * 100:.1f}%, worst {errors.max() * 100:.1f}%; "
        f"both ends on the right bone: {same_bones}/{len(plans)}"
    )

    def record(name: str) -> str | None:
        return next((m.record for m in target.leg.muscles if base_name(m.name) == name), None)

    parts, extras = [], {}
    for key, mesh in target.bones.items():
        parts.append((f"bone_{key}", mesh, [0.92, 0.89, 0.80]))
        extras[f"bone_{key}"] = dict(kind="bone", label=key, source_name=target.names[key])
    for i, u in enumerate(units):
        if u not in meshes:
            continue
        lead = plans[members[u][0]].extra
        parts.append((f"muscle_{u}", meshes[u], colour(i)))
        extras[f"muscle_{u}"] = dict(
            kind="muscle",
            name=u,
            slips=members[u],
            record=record(members[u][0]),
            target_volume_cm3=round(float(target_m3[i] * 1e6), 2),
            volume_cm3=round(float(reached[i] * 1e6), 2),
            belly_length_cm=round(lead["belly_len"] * 100, 2),
            force_natural_muscle_N=round(float(reached[i] / max(lead["belly_len"], 1e-6) * params.stress_pa), 1),
        )
    for name, plan in plans.items():
        x = plan.extra
        spine_tree = cKDTree(x["belly"])
        to_belly = spine_tree.query(x["line"])[0]
        along = np.interp(spine_tree.query(x["line"])[1], np.arange(len(x["belly"])), x["w"])
        radius = np.where(to_belly < 1.5 * h, along * 0.45, max(0.12 * x["radius"], 0.6 * h))
        parts.append((f"line_{name}", tube(x["line"], radius, params.tube_sides), colour(units.index(x["unit"]))))
        extras[f"line_{name}"] = dict(
            kind="line",
            name=name,
            volume=f"muscle_{x['unit']}",
            record=record(name),
            origin=dict(bone=plan.origin_bone, point=plan.origin.round(5).tolist()),
            insertion=dict(bone=plan.insertion_bone, point=plan.insertion.round(5).tolist()),
            donors=plan.donors,
            via_points_from=plan.via_from,
        )
    model_file = out / f"{params.target}.{params.writer}"
    asset = dict(
        made_by="muscle-generator milestone 1",
        target=params.target,
        donors=params.donors,
        units="m",
        volumes="human Rajagopal 2016 scaled by leg length cubed",
        preset="natural muscle 0.3 MPa (reported only)",
    )
    WRITERS[params.writer](model_file, parts, extras, asset)
    report = dict(
        target=params.target,
        donors=params.donors,
        voxel_mm=h * 1000,
        leg_length_cm=leg_len * 100,
        scale_to_human=scale,
        bone_fit_error_mm={f"{d}:{k}": round(v[2] * 1000, 2) for (d, k), v in fits.items()},
        attachment_error_share_of_femur=dict(
            median=float(np.median(errors)), p90=float(np.percentile(errors, 90)), worst=float(errors.max())
        ),
        overlap=dict(
            pairs_checked=len(pairs),
            overlapping=len(overlapping),
            volume_cm3=float(overlap_m3 * 1e6),
            pairs=[(a, b, v * 1e6) for a, b, v in overlapping],
        ),
        volumes={
            u: dict(
                extras.get(f"muscle_{u}", {}),
                volume_ratio=float(reached[i] / target_m3[i]),
                surface_in_bone=in_bone.get(u),
                attached=shaped.attached[u],
            )
            for i, u in enumerate(units)
        },
        lines={
            n: dict(
                extras[f"line_{n}"],
                err_origin=p.extra.get("err_origin"),
                err_insertion=p.extra.get("err_insertion"),
                same_bones=p.extra.get("same_bones"),
                line_inside_bone=p.extra["line_inside_bone"],
            )
            for n, p in plans.items()
        },
    )
    (out / "report.json").write_text(json.dumps(report, indent=1))
    camera = dict(
        center=all_vertices.mean(0).tolist(),
        up=(np.vstack([fit_points["pelvis"]]).mean(0) - fit_points["toes"].mean(0)).tolist(),
        size=float(np.ptp(all_vertices, 0).max()),
    )
    (out / "camera.json").write_text(json.dumps(camera))
    log("wrote", model_file, f"{model_file.stat().st_size / 1e6:.1f} MB and report.json")
    return report
