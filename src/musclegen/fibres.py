"""Muscle fibres as streamlines of a Laplace field inside each muscle.

Field: uniform inflow over the origin attachment, uniform outflow over the insertion, no flow through the
rest of the surface (Choi & Blemker 2013, PLoS ONE 8:e77576), solved by finite volumes on the voxels with
conjugate gradients preconditioned by classical algebraic multigrid.
"""

import zlib
from dataclasses import dataclass

import numpy as np
import pyamg
import trimesh
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from . import shapes
from .kernels import streamlines
from .volume import Grid, label

FACES = tuple((axis, sign) for axis in range(3) for sign in (-1, 1))


@dataclass
class Domain:
    mask: np.ndarray
    bone: np.ndarray
    lo: np.ndarray
    h: float

    def refined(self, factor: int) -> "Domain":
        if factor == 1:
            return self

        def split(a: np.ndarray) -> np.ndarray:
            return a.repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)

        return Domain(split(self.mask), split(self.bone), self.lo - self.h / 2 + self.h / (2 * factor), self.h / factor)

    def voxel(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, float) - self.lo) / self.h

    def world(self, q: np.ndarray) -> np.ndarray:
        return self.lo + np.asarray(q, float) * self.h


@dataclass
class Bundle:
    fibres: np.ndarray
    seeded: int
    complete: int
    projected: int
    steps: int
    snapped: int
    coverage: float
    origin_faces: int
    insertion_faces: int
    cells: int
    solver_iterations: int


def neighbour(array: np.ndarray, axis: int, sign: int, fill) -> np.ndarray:
    out = np.full_like(array, fill)
    target, source = [slice(None)] * 3, [slice(None)] * 3
    target[axis], source[axis] = (slice(0, -1), slice(1, None)) if sign > 0 else (slice(1, None), slice(0, -1))
    out[tuple(target)] = array[tuple(source)]
    return out


def faces(domain: Domain, label: int) -> np.ndarray:
    found = []
    for k, (axis, sign) in enumerate(FACES):
        cells = np.argwhere(domain.mask & (neighbour(domain.bone, axis, sign, -1) == label))
        found.append(np.c_[cells, np.full(len(cells), k)])
    return np.vstack(found)


def nearest_label(domain: Domain, points: np.ndarray) -> list[int]:
    cells = np.argwhere(domain.bone >= 0)
    if not len(cells):
        return [-1] * len(points)
    j = cKDTree(cells).query(points)[1]
    return [int(domain.bone[tuple(cells[k])]) for k in j]


def patch(found: np.ndarray, near: np.ndarray, far: np.ndarray | None = None) -> np.ndarray:
    cells = found[:, :3]
    if far is not None and len(found):
        keep = np.linalg.norm(cells - near, axis=1) <= np.linalg.norm(cells - far, axis=1)
        found, cells = found[keep], cells[keep]
    if not len(found):
        return found
    lo = cells.min(0)
    occupied = np.zeros(cells.max(0) - lo + 1, bool)
    occupied[tuple((cells - lo).T)] = True
    pieces = ndimage.label(occupied, np.ones((3, 3, 3)))[0][tuple((cells - lo).T)]
    return found[pieces == pieces[np.argmin(np.linalg.norm(cells - near, axis=1))]]


def connected(mask: np.ndarray, origin: np.ndarray, insertion: np.ndarray) -> np.ndarray:
    pieces, _ = ndimage.label(mask)
    both = np.intersect1d(pieces[tuple(origin[:, :3].T)], pieces[tuple(insertion[:, :3].T)])
    return np.isin(pieces, both[both > 0])


def field(mask: np.ndarray, origin: np.ndarray, insertion: np.ndarray, rtol: float) -> tuple[np.ndarray, int]:
    index = np.full(mask.shape, -1, np.int64)
    count = int(mask.sum())
    index[mask] = np.arange(count)
    pairs = []
    for axis in range(3):
        both = mask & neighbour(mask, axis, 1, False)
        pairs.append(np.c_[index[both], neighbour(index, axis, 1, -1)[both]])
    a, b = np.vstack(pairs).T
    adjacency = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(count, count)).tocsr()
    laplacian = (sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency).tocsr()
    rhs = np.zeros(count)
    np.add.at(rhs, index[tuple(origin[:, :3].T)], -1 / len(origin))
    np.add.at(rhs, index[tuple(insertion[:, :3].T)], 1 / len(insertion))
    free = np.arange(count) != index[tuple(origin[0, :3])]
    system = laplacian[free][:, free]
    iterations = [0]

    def counted(_):
        iterations[0] += 1

    with threadpool_limits(limits=1):
        hierarchy = pyamg.ruge_stuben_solver(system)
        solution, info = cg(
            system, rhs[free], rtol=rtol, maxiter=20 * count, M=hierarchy.aspreconditioner(), callback=counted
        )
    if info != 0:
        raise RuntimeError(f"field did not converge ({info})")
    phi = np.zeros(count)
    phi[free] = solution
    out = np.zeros(mask.shape)
    out[mask] = phi
    return out, iterations[0]


def gradient(phi: np.ndarray, mask: np.ndarray, origin: np.ndarray, insertion: np.ndarray) -> np.ndarray:
    g = np.zeros((3, *mask.shape), np.float32)
    for axis in range(3):
        face = []
        for sign in (-1, 1):
            inside = neighbour(mask, axis, sign, False)
            face.append(np.where(inside, 0.5 * (phi + neighbour(phi, axis, sign, 0.0)), phi))
        g[axis] = np.where(mask, face[1] - face[0], 0)
    for found, flux in ((origin, -0.5 / len(origin)), (insertion, 0.5 / len(insertion))):
        axis = np.array([FACES[k][0] for k in found[:, 3]])
        sign = np.array([FACES[k][1] for k in found[:, 3]])
        np.add.at(g, (axis, *found[:, :3].T), sign * flux)
    return g


def seeds(origin: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    pick = rng.integers(len(origin), size=max(16 * count, len(origin)))
    axis = np.array([FACES[k][0] for k in origin[pick, 3]])
    sign = np.array([FACES[k][1] for k in origin[pick, 3]])
    offset = rng.uniform(-0.5, 0.5, (len(pick), 3))
    offset[np.arange(len(pick)), axis] = 0.5 * sign
    points = origin[pick, :3] + offset
    chosen = [int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))]
    d = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(min(count, len(points)) - 1):
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen], axis[chosen], sign[chosen]


def landing(x: np.ndarray, cell: np.ndarray, options: list[tuple[int, int]]) -> np.ndarray:
    best = None
    for axis, sign in options:
        point = np.clip(x, cell - 0.5, cell + 0.5)
        point[axis] = cell[axis] + 0.5 * sign
        if best is None or np.linalg.norm(point - x) < np.linalg.norm(best - x):
            best = point
    return best


def resample(path: np.ndarray, count: int) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.linspace(0, s[-1], count)
    return np.array([np.interp(t, s, path[:, c]) for c in range(3)]).T


def trace(
    domain: Domain,
    origin: np.ndarray,
    insertion: np.ndarray,
    count: int,
    points: int,
    seed: int,
    step: float = 0.25,
    rtol: float = 1e-8,
    stall: int = 16,
) -> Bundle:
    mask = connected(domain.mask, origin, insertion)
    origin = origin[mask[tuple(origin[:, :3].T)]]
    insertion = insertion[mask[tuple(insertion[:, :3].T)]]
    if not len(origin) or not len(insertion):
        return Bundle(np.empty((0, points, 3)), 0, 0, 0, 0, 0, 0.0, len(origin), len(insertion), int(mask.sum()), 0)
    phi, iterations = field(mask, origin, insertion, rtol)
    g = gradient(phi, mask, origin, insertion)
    depth = ndimage.distance_transform_edt(mask)
    outside, nearest = ndimage.distance_transform_edt(~mask, return_indices=True)
    signed = (depth - outside).astype(np.float32)
    normal = np.array(np.gradient(signed), np.float32)
    goal = np.zeros(mask.shape, bool)
    goal[tuple(insertion[:, :3].T)] = True
    near_goal = ndimage.binary_dilation(goal) & mask
    ends: dict[tuple, list[tuple[int, int]]] = {}
    for c in insertion:
        ends.setdefault(tuple(c[:3]), []).append(FACES[c[3]])
    targets = np.array(sorted(ends))
    starts, axis, sign = seeds(origin, count, np.random.default_rng(seed))
    inner = starts.copy()
    inner[np.arange(len(inner)), axis] -= 0.5 * sign
    limit = int(4 * np.linalg.norm(mask.shape) / step)
    paths, lengths, done, projected = streamlines(
        g, signed, normal, phi[tuple(nearest)], mask, near_goal, nearest.astype(np.int32), inner, step, limit, stall
    )
    shape = np.array(mask.shape) - 1
    fibres, snapped, dense = [], 0, []
    tree = cKDTree(targets)
    for i in np.flatnonzero(done):
        path = paths[i, : lengths[i]]
        last = targets[tree.query(path[-1])[1]]
        path = np.vstack([starts[i], path, landing(path[-1], last, ends[tuple(last)])])
        fibre = resample(path, points)
        cells = np.clip(np.round(fibre[1:-1]).astype(int), 0, shape)
        off = ~mask[tuple(cells.T)]
        snapped += int(off.sum())
        fibre[1:-1][off] = nearest[:, cells[off, 0], cells[off, 1], cells[off, 2]].T
        fibres.append(domain.world(fibre))
        dense.append(path)
    cells = np.argwhere(mask)
    coverage = 0.0
    if dense:
        length = np.mean([np.linalg.norm(np.diff(d, axis=0), axis=1).sum() for d in dense])
        spacing = max(np.sqrt(len(cells) / length / len(dense)), 1.0)
        coverage = float((cKDTree(np.vstack(dense)).query(cells, distance_upper_bound=spacing)[0] <= spacing).mean())
    return Bundle(
        np.array(fibres).reshape(-1, points, 3),
        len(starts),
        int(done.sum()),
        int(projected.sum()),
        int(lengths.sum()),
        snapped,
        coverage,
        len(origin),
        len(insertion),
        int(mask.sum()),
        iterations,
    )


def mesh_domain(mesh: trimesh.Trimesh, bones: list[trimesh.Trimesh], h: float, pad: int = 3, shell: int = 4) -> Domain:
    grid = Grid.around(np.asarray(mesh.vertices), pad * h, h)
    muscle = shapes.mask(mesh, grid)
    near = ndimage.binary_dilation(muscle, iterations=shell)
    labels = np.full(grid.shape, -1, np.int8)
    for index, bone in enumerate(bones):
        label(labels, index, shapes.mask(bone, grid, near))
    return Domain(muscle & (labels < 0), labels, grid.lo, h)


def real_voxel(
    volume_m3: float, box_m3: float, budget: int, box_budget: int, h: float, finest: float, coarsest: float
) -> float:
    wanted = max((volume_m3 / budget) ** (1 / 3), (box_m3 / box_budget) ** (1 / 3))
    return float(np.clip(wanted, h * finest, h * coarsest))


def seed_of(name: str, base: int) -> int:
    return zlib.crc32(name.encode()) ^ base


def refinement(cells: int, minimum: int, widest: int) -> int:
    return int(np.clip(np.ceil((minimum / max(cells, 1)) ** (1 / 3)), 1, widest))


def bundle(
    domain: Domain, origin: np.ndarray, insertion: np.ndarray, count: int, points: int, seed: int, **tracing
) -> tuple[Bundle | None, dict]:
    ends = domain.voxel(np.array([origin, insertion]))
    labels = nearest_label(domain, ends)
    same = labels[0] == labels[1]
    found = [faces(domain, label) if label >= 0 else np.empty((0, 4), int) for label in labels]
    o = patch(found[0], ends[0], ends[1] if same else None)
    i = patch(found[1], ends[1], ends[0] if same else None)
    info = dict(origin_label=labels[0], insertion_label=labels[1], origin_faces=len(o), insertion_faces=len(i))
    if not len(o) or not len(i):
        return None, info
    return trace(domain, o, i, count, points, seed, **tracing), info
