import manifold3d
import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

from .volume import Grid


def surface(
    owner: np.ndarray, unit: int, box: tuple[slice, ...], grid: Grid, sigma: float = 0.8, level: float = 0.55
) -> trimesh.Trimesh | None:
    cells = np.argwhere(owner[box] == unit) + [s.start for s in box]
    a = np.maximum(cells.min(0) - 3, 0)
    b = np.minimum(cells.max(0) + 4, grid.shape)
    smooth = ndimage.gaussian_filter((owner[a[0] : b[0], a[1] : b[1], a[2] : b[2]] == unit).astype(np.float32), sigma)
    smooth = np.pad(smooth, 1)
    if smooth.max() <= level:
        return None
    vertices, faces, _, _ = measure.marching_cubes(smooth, level)
    mesh = trimesh.Trimesh(grid.lo + (vertices - 1 + a) * grid.h, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def to_manifold(mesh: trimesh.Trimesh) -> manifold3d.Manifold:
    return manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)
        )
    )


def boxes_touch(a: trimesh.Trimesh, b: trimesh.Trimesh) -> bool:
    return bool(np.all(a.bounds[0] <= b.bounds[1]) and np.all(b.bounds[0] <= a.bounds[1]))


def overlaps(meshes: dict[str, trimesh.Trimesh]) -> list[tuple[str, str, float]]:
    solids = {n: to_manifold(m) for n, m in meshes.items()}
    names = list(meshes)
    return [
        (x, y, (solids[x] ^ solids[y]).volume())
        for i, x in enumerate(names)
        for y in names[i + 1 :]
        if boxes_touch(meshes[x], meshes[y])
    ]


def depth_in_bone(mesh: trimesh.Trimesh, depth: np.ndarray, grid: Grid) -> dict[str, float]:
    d = grid.sample(depth, mesh.vertices)
    return dict(share_deeper_than_1_voxel=float((d > grid.h).mean()), max_depth_mm=float(d.max() * 1000))
