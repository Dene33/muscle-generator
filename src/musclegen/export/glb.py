import json
import struct
from pathlib import Path

import numpy as np
import trimesh

GLTF_MAGIC, JSON_CHUNK = 0x46546C67, 0x4E4F534A


def material(rgb, alpha: float = 1.0) -> trimesh.visual.material.PBRMaterial:
    blend = dict(alphaMode="BLEND") if alpha < 1 else {}
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*rgb, alpha], metallicFactor=0, roughnessFactor=0.6, **blend
    )


def with_extras(glb: bytes, node_extras: dict[str, dict], asset_extras: dict) -> bytes:
    length = struct.unpack_from("<I", glb, 12)[0]
    document = json.loads(glb[20 : 20 + length])
    for node in document.get("nodes", []):
        if node.get("name") in node_extras:
            node["extras"] = node_extras[node["name"]]
    document.setdefault("asset", {})["extras"] = asset_extras
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    rest = glb[20 + length :]
    return (
        struct.pack("<III", GLTF_MAGIC, 2, 12 + 8 + len(text) + len(rest))
        + struct.pack("<II", len(text), JSON_CHUNK)
        + text
        + rest
    )


def polylines(paths: np.ndarray) -> trimesh.path.Path3D:
    count, points = paths.shape[:2]
    entities = [trimesh.path.entities.Line(np.arange(i * points, (i + 1) * points)) for i in range(count)]
    return trimesh.path.Path3D(entities=entities, vertices=paths.reshape(-1, 3), process=False)


def write_glb(
    path: Path,
    parts: list[tuple[str, trimesh.Trimesh | trimesh.path.Path3D, tuple]],
    node_extras: dict[str, dict],
    asset_extras: dict,
) -> None:
    scene = trimesh.Scene()
    for name, geometry, rgb in parts:
        geometry = geometry.copy()
        if isinstance(geometry, trimesh.path.Path3D):
            rgba = np.round(np.r_[rgb[:3], rgb[3:] or [1.0]] * 255).astype(np.uint8)
            geometry.colors = np.tile(rgba, (len(geometry.entities), 1))
        else:
            geometry.visual = trimesh.visual.TextureVisuals(material=material(rgb[:3], *rgb[3:]))
        scene.add_geometry(geometry, node_name=name, geom_name=name)
    Path(path).write_bytes(with_extras(scene.export(file_type="glb"), node_extras, asset_extras))
