import base64
import io
import re
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import trimesh
from defusedxml import ElementTree

Mesh = tuple[np.ndarray, np.ndarray]
VTK_TYPES = {
    "Float32": np.float32,
    "Float64": np.float64,
    "Int32": np.int32,
    "Int64": np.int64,
    "UInt32": np.uint32,
    "UInt64": np.uint64,
}


def file_index(*roots: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root in roots:
        files = [p for p in root.rglob("*") if p.is_file()]
        for path in sorted(files, key=lambda p: (len(p.relative_to(root).parts), str(p.relative_to(root)))):
            index.setdefault(path.name.lower(), path)
    return index


def load(path: Path) -> Mesh:
    suffix = path.suffix.lower()
    if suffix in {".obj", ".stl", ".ply"}:
        mesh = trimesh.load(path, process=False, force="mesh")
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if suffix == ".vtp":
        return read_vtp(path)
    if suffix == ".asc":
        return read_asc(path)
    raise ValueError(f"unsupported mesh format: {path.name}")


def fan_triangles(connectivity: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    starts, ends = offsets[:-1], offsets[1:]
    count = np.maximum(ends - starts - 2, 0)
    polygon = np.repeat(np.arange(len(count)), count)
    step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 1
    first = starts[polygon]
    return np.stack([connectivity[first], connectivity[first + step], connectivity[first + step + 1]], 1).astype(int)


def read_vtp(path: Path) -> Mesh:
    raw = path.read_bytes()
    start = raw.find(b"<AppendedData")
    appended, encoding = b"", "raw"
    if start >= 0:
        tag = raw[start : raw.index(b">", start) + 1].decode()
        encoding = "base64" if "base64" in tag else "raw"
        appended = raw[raw.index(b"_", start) + 1 : raw.rindex(b"</AppendedData>")]
        raw = raw[:start] + b"</VTKFile>"
    root = ElementTree.fromstring(raw)
    compressed = root.get("compressor")
    header = np.uint64 if root.get("header_type") == "UInt64" else np.uint32
    size = np.dtype(header).itemsize

    def decode(blob: bytes, kind: str) -> np.ndarray:
        if compressed:
            blocks = int(np.frombuffer(blob[:size], header)[0])
            lengths = np.frombuffer(blob[: size * (3 + blocks)], header)[3:]
            out, offset = b"", size * (3 + blocks)
            for length in lengths:
                out += zlib.decompress(blob[offset : offset + int(length)])
                offset += int(length)
            return np.frombuffer(out, VTK_TYPES[kind])
        n = int(np.frombuffer(blob[:size], header)[0])
        return np.frombuffer(blob[size : size + n], VTK_TYPES[kind])

    def array(node) -> np.ndarray:
        fmt, kind = node.get("format"), node.get("type")
        if fmt == "ascii":
            return np.array((node.text or "").split(), float)
        if fmt == "binary":
            return decode(base64.b64decode((node.text or "").strip()), kind)
        tail = appended[int(node.get("offset")) :]
        return decode(tail if encoding == "raw" else base64.b64decode(tail), kind)

    vertices = array(root.find(".//Points/DataArray")).astype(float).reshape(-1, 3)
    polys = root.find(".//Polys")
    if polys is None:
        return vertices, np.zeros((0, 3), int)
    arrays = {node.get("Name"): node for node in polys.iter("DataArray")}
    offsets = np.r_[0, array(arrays["offsets"]).astype(int)]
    return vertices, fan_triangles(array(arrays["connectivity"]).astype(int), offsets).reshape(-1, 3)


def read_asc(path: Path) -> Mesh:
    lines = path.read_text(errors="replace").split("\n")
    header = next(i for i, line in enumerate(lines) if len(line.split()) == 2 and line.split()[0].isdigit())
    count = int(lines[header].split()[0])
    vertices = np.array([line.split()[:3] for line in lines[header + 2 : header + 2 + count]], float)
    return vertices, np.zeros((0, 3), int)


def read_3ds(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    data = Path(path).read_bytes()
    objects: list[list] = []

    def walk(offset: int, end: int) -> None:
        while offset + 6 <= end:
            chunk, length = struct.unpack_from("<HI", data, offset)
            if length < 6 or offset + length > end:
                break
            if chunk in (0x4D4D, 0x3D3D, 0x4100):
                walk(offset + 6, offset + length)
            elif chunk == 0x4000:
                name_end = data.index(b"\0", offset + 6)
                objects.append([data[offset + 6 : name_end].decode("latin1"), [], []])
                walk(name_end + 1, offset + length)
            elif chunk == 0x4110:
                n = struct.unpack_from("<H", data, offset + 6)[0]
                objects[-1][1] = list(struct.iter_unpack("<3f", data[offset + 8 : offset + 8 + 12 * n]))
            elif chunk == 0x4120:
                n = struct.unpack_from("<H", data, offset + 6)[0]
                objects[-1][2] = [f[:3] for f in struct.iter_unpack("<4H", data[offset + 8 : offset + 8 + 8 * n])]
            offset += length

    walk(0, len(data))
    return [(name, np.array(v, float), np.array(f, int)) for name, v, f in objects if v and f]


def obj_name(name: str) -> str:
    return re.sub(r"\W+", "_", name).strip("_") + ".obj"


def write_obj(path: Path, vertices, faces) -> None:
    with open(path, "w") as out:
        out.write("".join(f"v {x:.6g} {y:.6g} {z:.6g}\n" for x, y, z in vertices))
        out.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces))


def save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, array in sorted(arrays.items()):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(array), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
