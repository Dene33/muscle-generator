import json
import struct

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
