import base64
import struct
import zlib

import numpy as np
import pytest
from models import ASC, CUBE

from musclegen import meshio

POINTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], float)
POLYS = [[0, 1, 2, 3], [0, 1, 4]]
TRIANGLES = [[0, 1, 2], [0, 2, 3], [0, 1, 4]]


def blob(values: np.ndarray, compress: bool) -> bytes:
    raw = values.tobytes()
    if not compress:
        return np.uint32(len(raw)).tobytes() + raw
    packed = zlib.compress(raw)
    return np.array([1, len(raw), len(raw), len(packed)], np.uint32).tobytes() + packed


def vtp(mode: str, compress: bool = False) -> bytes:
    arrays = [
        ("Points", "Float32", POINTS.astype(np.float32).ravel()),
        ("connectivity", "Int32", np.concatenate(POLYS).astype(np.int32)),
        ("offsets", "Int32", np.cumsum([len(p) for p in POLYS]).astype(np.int32)),
    ]
    tags, appended = {}, b""
    for name, kind, values in arrays:
        attrs = f'type="{kind}" Name="{name}" NumberOfComponents="{3 if name == "Points" else 1}"'
        if mode == "ascii":
            tags[name] = f'<DataArray {attrs} format="ascii">{" ".join(map(str, values.tolist()))}</DataArray>'
        elif mode == "binary":
            tags[name] = (
                f'<DataArray {attrs} format="binary">{base64.b64encode(blob(values, compress)).decode()}</DataArray>'
            )
        else:
            tags[name] = f'<DataArray {attrs} format="appended" offset="{len(appended)}"/>'
            appended += blob(values, compress)
    compressor = ' compressor="vtkZLibDataCompressor"' if compress else ""
    body = (
        f'<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian"{compressor}><PolyData><Piece NumberOfPoints="5" NumberOfPolys="2">'
        f"<Points>{tags['Points']}</Points><Polys>{tags['connectivity']}{tags['offsets']}</Polys></Piece></PolyData>"
    ).encode()
    if mode == "appended":
        return body + b'<AppendedData encoding="raw">_' + appended + b"\n</AppendedData></VTKFile>"
    return body + b"</VTKFile>"


@pytest.mark.parametrize(
    ("mode", "compress"),
    [("ascii", False), ("binary", False), ("binary", True), ("appended", False), ("appended", True)],
)
def test_read_vtp_encodings(tmp_path, mode, compress):
    path = tmp_path / "m.vtp"
    path.write_bytes(vtp(mode, compress))
    vertices, faces = meshio.load(path)
    np.testing.assert_array_equal(vertices, POINTS)
    np.testing.assert_array_equal(faces, TRIANGLES)


def test_fan_triangles_skips_lines_and_points():
    faces = meshio.fan_triangles(np.array([0, 1, 2, 3, 4, 5, 6, 7]), np.array([0, 1, 3, 8]))
    np.testing.assert_array_equal(faces, [[3, 4, 5], [3, 5, 6], [3, 6, 7]])


def test_read_obj_and_asc(tmp_path):
    (tmp_path / "c.obj").write_text(CUBE)
    (tmp_path / "p.asc").write_text(ASC)
    vertices, faces = meshio.load(tmp_path / "c.obj")
    assert vertices.shape == (8, 3) and faces.shape == (12, 3)
    vertices, faces = meshio.load(tmp_path / "p.asc")
    np.testing.assert_array_equal(vertices[1], [10, 0, 0])
    assert faces.shape == (0, 3)
    with pytest.raises(ValueError, match="unsupported"):
        meshio.load(tmp_path / "x.dae")


def chunk(kind: int, payload: bytes) -> bytes:
    return struct.pack("<HI", kind, 6 + len(payload)) + payload


def test_read_3ds_and_write_obj(tmp_path):
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    mesh = chunk(0x4110, struct.pack("<H", 3) + b"".join(struct.pack("<3f", *v) for v in vertices))
    mesh += chunk(0x4120, struct.pack("<H", 1) + struct.pack("<4H", 0, 1, 2, 0))
    scene = chunk(
        0x4D4D, chunk(0x3D3D, chunk(0x4000, b"M.vastus l\0" + chunk(0x4100, mesh)) + chunk(0x4000, b"empty\0"))
    )
    (tmp_path / "s.3ds").write_bytes(scene)
    ((name, v, f),) = meshio.read_3ds(tmp_path / "s.3ds")
    assert name == "M.vastus l" and f.tolist() == [[0, 1, 2]]
    out = tmp_path / meshio.obj_name(name)
    assert out.name == "M_vastus_l.obj"
    meshio.write_obj(out, v, f)
    back, faces = meshio.load(out)
    np.testing.assert_array_equal(back, vertices)
    assert faces.tolist() == [[0, 1, 2]]


def test_file_index_prefers_own_folder_then_shallow_then_alphabetical(tmp_path):
    for rel in [
        "model/geometry/x/bone.obj",
        "model/geometry/bone.obj",
        "model/a_geometry/bone2.obj",
        "model/b_geometry/bone2.obj",
        "other/bone3.obj",
        "model/deep/er/bone3.obj",
    ]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(rel)
    index = meshio.file_index(tmp_path / "model", tmp_path)
    assert index["bone.obj"].read_text() == "model/geometry/bone.obj"
    assert index["bone2.obj"].read_text() == "model/a_geometry/bone2.obj"
    assert index["bone3.obj"].read_text() == "model/deep/er/bone3.obj"


def test_saved_arrays_load_with_numpy_and_do_not_depend_on_time(tmp_path):
    arrays = {"owner": np.arange(6, dtype=np.int16).reshape(2, 3), "names": np.array(["a", "bc"])}
    meshio.save_arrays(tmp_path / "a.npz", arrays)
    meshio.save_arrays(tmp_path / "b.npz", dict(reversed(arrays.items())))
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()
    with np.load(tmp_path / "a.npz") as loaded:
        np.testing.assert_array_equal(loaded["owner"], arrays["owner"])
        assert loaded["names"].tolist() == ["a", "bc"]
