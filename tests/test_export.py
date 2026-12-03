import json
import struct

import numpy as np
import trimesh

from musclegen.export import WRITERS


def test_glb_carries_node_and_asset_extras(tmp_path):
    path = tmp_path / "x.glb"
    WRITERS["glb"](
        path,
        [("bone_femur", trimesh.creation.box(), (0.9, 0.9, 0.8))],
        {"bone_femur": {"kind": "bone"}},
        {"target": "gibbon"},
    )
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<III", data)
    assert (magic, version, total) == (0x46546C67, 2, len(data))
    length = struct.unpack_from("<I", data, 12)[0]
    assert length % 4 == 0
    document = json.loads(data[20 : 20 + length])
    assert document["asset"]["extras"] == {"target": "gibbon"}
    assert next(n for n in document["nodes"] if n.get("name") == "bone_femur")["extras"] == {"kind": "bone"}
    scene = trimesh.load(path)
    assert len(scene.geometry) == 1


def test_glb_writes_fibres_as_coloured_lines(tmp_path):
    from musclegen.export.glb import polylines

    paths = np.stack([np.c_[np.zeros(5), np.full(5, i), np.linspace(0, 1, 5)] for i in range(3)])
    path = tmp_path / "f.glb"
    WRITERS["glb"](path, [("fibres_x", polylines(paths), (0.2, 0.4, 0.6))], {"fibres_x": {"count": 3}}, {})
    data = path.read_bytes()
    document = json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])
    primitive = document["meshes"][0]["primitives"][0]
    assert primitive["mode"] == 1 and "COLOR_0" in primitive["attributes"]
    assert next(n for n in document["nodes"] if n.get("name") == "fibres_x")["extras"] == {"count": 3}
    back = trimesh.load(path)
    lines = next(iter(back.geometry.values()))
    assert len(lines.vertices) == 3 * 4 * 2
