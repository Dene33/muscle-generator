import collections
import json
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh

from .archive import extract_once
from .meshio import obj_name, read_3ds, write_obj

ARCHIVES = ("*.zip", "*.rar")
FROG = Path("git/mujoco150_KM/models/Kassina")
HUMAN_PARTS = (
    r"gluteus|piriformis|obturator (internus|externus)|gemellus|quadratus femoris|iliacus|psoas major|sartorius|rectus femoris|vastus|tensor fasciae|gracilis"
    r"|adductor (magnus|longus|brevis|minimus)|pectineus|biceps femoris|semitendinosus|semimembranosus|gastrocnemius|soleus|plantaris|popliteus"
    r"|tibialis (anterior|posterior)|fibularis|extensor digitorum longus|extensor hallucis longus|flexor digitorum longus|flexor hallucis longus"
    r"|femur|tibia$|fibula|patella|hip bone|calcaneus|talus|metatarsal bone|iliotibial tract"
)
HUMAN_BONES = r"\b(femur|tibia|fibula|patella|hip bone|calcaneus|talus|metatarsal bone)\b"


def archives(raw: Path) -> list[Path]:
    return sorted(p for pattern in ARCHIVES for p in raw.glob(f"*/{pattern}") if p.parent.name != "git")


def extract_all(raw: Path, extracted: Path, log=print) -> None:
    pending = [(a, extracted / a.parent.name / a.stem) for a in archives(raw)]
    while pending:
        archive, dest = pending.pop(0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        stats = extract_once(archive, dest)
        if stats is None:
            continue
        log(archive.name, stats)
        pending += [(inner, inner.with_suffix("")) for pattern in ARCHIVES for inner in sorted(dest.rglob(pattern))]


def patch_frog(raw: Path, extracted: Path) -> Path:
    source, dest = raw / FROG, extracted / "frog_model"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source / "assets", dest / "assets")
    for name in ("Kassina.xml", "KassinaMuscleDefaults.xml"):
        shutil.copy(source / name, dest / name)
    model = dest / "Kassina.xml"
    model.write_text(re.sub(r'(<option\b[^>]*?)\scollision="[^"]*"', r"\1", model.read_text(errors="replace")))
    return model


def human_volumes(raw: Path, extracted: Path, out: Path) -> list[dict]:
    text = (raw / "human_volumes" / "isa_element_parts.txt").read_text(errors="replace")
    rows = [line.split("\t") for line in text.split("\n")][1:]
    elements = collections.defaultdict(list)
    for _, name, file in (r for r in rows if len(r) == 3):
        elements[name].append(file)
    source = extracted / "human_volumes" / "isa_BP3D_4.0_obj_99" / "isa_BP3D_4.0_obj_99"
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for name, files in sorted(elements.items()):
        if (
            not re.search(r"\bright\b", name)
            or not re.search(HUMAN_PARTS, name, re.I)
            or re.search(r"artery|vein|nerve", name)
        ):
            continue
        found = [f for f in files if (source / f"{f}.obj").exists()]
        if not found:
            continue
        parts = [trimesh.load(source / f"{f}.obj", process=False, force="mesh") for f in found]
        mesh = trimesh.util.concatenate(parts)
        file = re.sub(r"\W+", "_", name) + ".obj"
        mesh.export(out / file)
        kind = "bone" if re.search(HUMAN_BONES, name) else "tendon sheet" if "tract" in name else "muscle"
        table.append(
            dict(
                name=name,
                kind=kind,
                file=file,
                elements=len(found),
                vertices=len(mesh.vertices),
                watertight=bool(all(p.is_watertight for p in parts)),
                size_mm=np.round(np.ptp(mesh.vertices, 0), 0).tolist(),
            )
        )
    (out / "index.json").write_text(json.dumps(table, indent=1))
    return table


def objects_to_obj(objects: list[tuple[str, np.ndarray, np.ndarray]], out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    seen, table = collections.Counter(), []
    for name, vertices, faces in objects:
        unique = name if seen[name] == 0 else f"{name}_{seen[name]}"
        seen[name] += 1
        write_obj(out / obj_name(unique), vertices, faces)
        table.append(dict(name=unique, file=obj_name(unique), vertices=len(vertices), faces=len(faces)))
    (out / "index.json").write_text(json.dumps(table, indent=1))
    return table


def rat_volumes(raw: Path, out: Path) -> list[dict]:
    return objects_to_obj(read_3ds(raw / "rat_volumes" / "rat_hindlimb_color.3ds"), out)
