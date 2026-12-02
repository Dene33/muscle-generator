import colorsys
import json
from pathlib import Path

import numpy as np
import trimesh
from matplotlib.figure import Figure

from .leg import Leg


def side_view(leg: Leg, folder: Path, ax, colours: dict, sample: int = 4000) -> None:
    clouds = []
    for bone in leg.bones:
        if bone.mesh:
            v = np.asarray(trimesh.load(folder / bone.mesh, process=False).vertices)
            clouds.append((bone.label, v[np.random.default_rng(0).choice(len(v), min(len(v), sample), replace=False)]))
    by_label = {}
    for lab, v in clouds:
        by_label.setdefault(lab, []).append(v)
    centre = {lab: np.vstack(v).mean(0) for lab, v in by_label.items()}
    points = np.vstack([v for _, v in clouds])
    top = centre.get("pelvis", centre.get("femur", points.mean(0)))
    bottom = next((centre[k] for k in ("toes", "foot", "shank") if k in centre), top)
    up = top - bottom
    up = (
        up / np.linalg.norm(up)
        if np.linalg.norm(up) > 0
        else np.linalg.svd(points - points.mean(0), full_matrices=False)[2][0]
    )
    flat = points - points.mean(0)
    flat -= np.outer(flat @ up, up)
    side = np.linalg.svd(flat, full_matrices=False)[2][0]

    def project(p):
        p = np.asarray(p)
        return np.c_[p @ side, p @ up]

    for lab, v in clouds:
        q = project(v)
        ax.scatter(q[:, 0], q[:, 1], s=0.15, c="0.75" if lab == "pelvis" else "0.55", linewidths=0)
    for muscle in leg.muscles:
        q = project([p.world for p in muscle.path])
        ax.plot(q[:, 0], q[:, 1], lw=0.8, c=colours.get(muscle.record, (0, 0, 0)))
    ax.set_aspect("equal")
    ax.axis("off")


def gallery(legs: Path, out: Path, columns: int = 6) -> Path:
    index = json.loads((legs / "index.json").read_text())
    loaded = [Leg.load(legs / e["id"] / "leg.json") for e in index]
    records = sorted({m.record for leg in loaded for m in leg.muscles if m.record})
    colours = {r: colorsys.hsv_to_rgb((i * 0.618) % 1, 0.75, 0.85) for i, r in enumerate(records)}
    rows = (len(index) + columns - 1) // columns
    fig = Figure(figsize=(columns * 3.2, rows * 3.6))
    axes = fig.subplots(rows, columns)
    for ax, entry, leg in zip(axes.flat, index, loaded, strict=False):
        side_view(leg, legs / entry["id"], ax, colours)
        tag = ("extinct " if not entry["living"] else "") + ("functional " if entry["functional_groups"] else "")
        ax.set_title(f"{entry['id']}  {entry['muscles']} muscles\n{tag}{entry['group']}", fontsize=8)
    for ax in list(axes.flat)[len(index) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110, metadata={"Software": None})
    return out


def contact_sheet(images: list[Path], out: Path) -> Path:
    from PIL import Image

    tiles = [Image.open(p).convert("RGB") for p in images]
    width, height = tiles[0].size
    sheet = Image.new("RGB", (width * len(tiles), height), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i * width, 0))
    sheet.save(out)
    return out
