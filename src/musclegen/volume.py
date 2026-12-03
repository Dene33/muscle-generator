import itertools
import math
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.graph import route_through_array

from .geometry import surface_points
from .kernels import winners


@dataclass(frozen=True)
class Grid:
    lo: np.ndarray
    h: float
    shape: np.ndarray

    @classmethod
    def around(cls, points: np.ndarray, pad: float, h: float) -> "Grid":
        lo, hi = points.min(0) - pad, points.max(0) + pad
        return cls(lo, h, np.ceil((hi - lo) / h).astype(int) + 1)

    @property
    def voxel(self) -> float:
        return self.h**3

    def index(self, x) -> np.ndarray:
        return np.clip(np.round((np.asarray(x) - self.lo) / self.h).astype(int), 0, self.shape - 1)

    def sample(self, field: np.ndarray, x) -> np.ndarray:
        return ndimage.map_coordinates(field, ((np.asarray(x) - self.lo) / self.h).T, order=1, mode="nearest")

    def gradient(self, field: np.ndarray, x: np.ndarray) -> np.ndarray:
        step = np.eye(3) * self.h
        return np.array(
            [(self.sample(field, x + step[c]) - self.sample(field, x - step[c])) / (2 * self.h) for c in range(3)]
        ).T


def label(labels: np.ndarray, index: int, occupied: np.ndarray, box: tuple[slice, ...] = ()) -> None:
    view = labels[box]
    view[occupied & (view < 0)] = index


def bone_occupancy(meshes: list[trimesh.Trimesh], grid: Grid, max_samples: int = 3_000_000) -> np.ndarray:
    labels = np.full(grid.shape, -1, np.int8)
    for index, mesh in enumerate(meshes):
        count = int(mesh.area / (grid.h * 0.4) ** 2) + 1000
        q = np.round((surface_points(mesh, min(count, max_samples)) - grid.lo) / grid.h).astype(int)
        q = q[np.all((q >= 0) & (q < grid.shape), 1)]
        if not len(q):
            continue
        a, b = np.maximum(q.min(0) - 3, 0), np.minimum(q.max(0) + 4, grid.shape)
        occupied = np.zeros(b - a, bool)
        local = q - a
        occupied[local[:, 0], local[:, 1], local[:, 2]] = True
        occupied = ndimage.binary_fill_holes(ndimage.binary_closing(occupied, iterations=2))
        label(labels, index, occupied, tuple(slice(lo, hi) for lo, hi in zip(a, b, strict=True)))
    return labels


def resample(path: np.ndarray, step: float, minimum: int = 8) -> np.ndarray:
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.linspace(0, length[-1], max(int(length[-1] / step), minimum))
    return np.array([np.interp(s, length, path[:, c]) for c in range(3)]).T


def ended(origin: np.ndarray, path: np.ndarray, insertion: np.ndarray) -> np.ndarray:
    path = np.asarray(path, float)
    head = [] if np.allclose(path[0], origin) else [origin]
    tail = [] if np.allclose(path[-1], insertion) else [insertion]
    return np.array([*head, *path, *tail], float)


def route(path: np.ndarray, distance: np.ndarray, grid: Grid, margin: float, iterations: int = 80) -> np.ndarray:
    x = resample(path, grid.h)
    for _ in range(iterations):
        inner = x[2:-2]
        bad = grid.sample(distance, inner) < margin
        if not bad.any():
            break
        g = grid.gradient(distance, inner)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        inner[bad] += g[bad] * grid.h
        x[2:-2] = inner
        x[2:-2] = 0.5 * x[2:-2] + 0.25 * (x[1:-3] + x[3:-1])
    return x


def belly(line: np.ndarray, nearest: np.ndarray, trim: float = 0.05) -> np.ndarray:
    best, start = (0, 0, 0), 0
    for end in range(1, len(line) + 1):
        if end == len(line) or nearest[end] != nearest[start]:
            run = np.linalg.norm(np.diff(line[start:end], axis=0), axis=1).sum() if end - start > 1 else 0
            if run > best[0]:
                best = (run, start, end)
            start = end
    _, a, b = best
    n = len(line)
    a, b = max(a, int(trim * n)), min(b, int((1 - trim) * n))
    return line[a : max(b, a + 3)]


def profile(count: int, floor: float = 0.35) -> np.ndarray:
    t = np.linspace(0, 1, count)
    return floor + (1 - floor) * np.sin(np.pi * t) ** 0.7


def belly_radius(spine: np.ndarray, volume: float, floor: float = 0.35) -> tuple[float, float, np.ndarray]:
    shape = profile(len(spine), floor)
    length = np.linalg.norm(np.diff(spine, axis=0), axis=1).sum()
    radius = (volume / (math.pi * length * (shape**2).mean())) ** 0.5
    return length, radius, shape


def box_cells(lo: np.ndarray, hi: np.ndarray, grid: Grid) -> np.ndarray:
    a = np.maximum(grid.index(lo), 0)
    b = np.minimum(grid.index(hi) + 1, grid.shape)
    return np.stack(np.meshgrid(*[np.arange(a[c], b[c]) for c in range(3)], indexing="ij"), -1).reshape(-1, 3)


def face_path(points: np.ndarray, grid: Grid) -> np.ndarray:
    dense = grid.index(resample(points, grid.h / 4, 2))
    cells = [dense[0]]
    for target in dense[1:]:
        while (step := target - cells[-1]).any():
            axis = int(np.argmax(np.abs(step)))
            cell = cells[-1].copy()
            cell[axis] += np.sign(step[axis])
            cells.append(cell)
    return np.array(cells)


def nearest_cell(
    x: np.ndarray, mask: np.ndarray, grid: Grid, reach: float, blocked: np.ndarray | None = None
) -> np.ndarray | None:
    cells = box_cells(x - reach, x + reach, grid)
    keep = mask[tuple(cells.T)] if blocked is None else mask[tuple(cells.T)] & ~blocked[tuple(cells.T)]
    cells = cells[keep]
    d = np.linalg.norm(grid.lo + cells * grid.h - x, axis=1)
    return cells[int(np.argmin(d))] if len(d) and d.min() <= reach else None


def detour(
    a: np.ndarray, b: np.ndarray, blocked: np.ndarray, grid: Grid, margin: int, widest: int
) -> np.ndarray | None:
    while margin <= widest:
        lo = np.maximum(np.minimum(a, b) - margin, 0)
        hi = np.minimum(np.maximum(a, b) + margin + 1, grid.shape)
        cost = np.where(blocked[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], -1.0, 1.0)
        try:
            path, _ = route_through_array(cost, tuple(a - lo), tuple(b - lo), fully_connected=False, geometric=True)
            return np.array(path) + lo
        except ValueError:
            margin *= 2
    return None


def core(
    origin: np.ndarray,
    line: np.ndarray,
    insertion: np.ndarray,
    blocked: np.ndarray,
    near_bone: np.ndarray,
    grid: Grid,
    reach: float,
    margin: int = 4,
    widest: int = 32,
) -> tuple[np.ndarray, list[np.ndarray | None]]:
    snaps = [nearest_cell(x, near_bone, grid, reach, blocked) for x in (origin, insertion)]
    inner = grid.index(resample(np.array([origin, *line, insertion]), 2 * grid.h, 2))
    inner = [c for c in inner if not blocked[tuple(c)]]
    anchors = [c for c in [snaps[0], *inner, snaps[1]] if c is not None]
    cells = [anchors[0]]
    for a, b in itertools.pairwise(anchors):
        step = face_path(grid.lo + np.array([a, b]) * grid.h, grid)
        if blocked[tuple(step.T)].any():
            around = detour(a, b, blocked, grid, margin, widest)
            step = step[~blocked[tuple(step.T)]] if around is None else around
        cells.extend(step)
    cells = np.unique(np.array(cells), axis=0)
    return cells[~blocked[tuple(cells.T)]], snaps


def footprints(
    ends: list[list[tuple[np.ndarray | None, float]]],
    blocked: np.ndarray,
    labels: np.ndarray,
    free: np.ndarray,
    grid: Grid,
    shell: float,
) -> list[np.ndarray]:
    found = []
    for i, unit_ends in enumerate(ends):
        for cell, width in unit_ends:
            if cell is None:
                continue
            x = grid.lo + cell * grid.h
            reach = max(width, 1.5 * grid.h)
            cells = box_cells(x - reach - shell * grid.h, x + reach + shell * grid.h, grid)
            bone = cells[labels[tuple(cells.T)] >= 0]
            tree = cKDTree(bone)
            own = labels[tuple(bone[tree.query(cell)[1]])]
            d = np.linalg.norm(grid.lo + cells * grid.h - x, axis=1)
            keep = (d <= reach) & ~blocked[tuple(cells.T)] & (free[tuple(cells.T)] <= shell * grid.h * (1 + 1e-6))
            cells, d = cells[keep], d[keep]
            same = labels[tuple(bone[tree.query(cells)[1]].T)] == own if len(cells) else np.zeros(0, bool)
            flat = np.ravel_multi_index(cells[same].T, grid.shape).astype(np.int64)
            found.append((flat, np.full(len(flat), i), d[same]))
    if not found:
        return [np.empty(0, np.int64) for _ in ends]
    flat, unit, d = (np.concatenate(c) for c in zip(*found, strict=True))
    order = np.lexsort((unit, d, flat))
    flat, unit = flat[order], unit[order]
    first = np.r_[True, flat[1:] != flat[:-1]]
    flat, unit = flat[first], unit[first]
    return [np.sort(flat[unit == i]) for i in range(len(ends))]


def candidates(
    spine: np.ndarray, widths: np.ndarray, pad: float, bone: np.ndarray, grid: Grid, neighbours: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    cells = box_cells(spine.min(0) - pad, spine.max(0) + pad, grid)
    cells = cells[~bone[cells[:, 0], cells[:, 1], cells[:, 2]]]
    k = min(neighbours, len(spine))
    d, j = cKDTree(spine).query(grid.lo + cells * grid.h, k=k, distance_upper_bound=pad, workers=-1)
    if k == 1:
        d, j = d[:, None], j[:, None]
    score = np.where(np.isfinite(d), d / widths[np.minimum(j, len(spine) - 1)], np.inf).min(1)
    keep = np.isfinite(score)
    return np.ravel_multi_index(cells[keep].T, grid.shape).astype(np.int64), score[keep].astype(np.float32)


def grow(
    units: list[tuple[np.ndarray, np.ndarray]],
    target: np.ndarray,
    grid: Grid,
    rounds: int = 800,
    tolerance: float = 0.02,
    step: tuple[float, float] = (0.9, 1.1),
) -> tuple[np.ndarray, int]:
    cells = np.concatenate([u[0] for u in units])
    scores = np.concatenate([u[1] for u in units])
    owners = np.concatenate([np.full(len(u[0]), i, np.int16) for i, u in enumerate(units)])
    order = np.argsort(cells, kind="stable")
    cells, scores, owners = cells[order], scores[order], owners[order]
    starts = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    ends = np.r_[starts[1:], len(cells)]
    tau = np.full(len(units), float(np.median(scores)))
    done = 0
    while done < rounds:
        done += 1
        picked = winners(scores, owners, tau, starts, ends)
        picked = picked[picked >= 0]
        ratio = target / np.maximum(np.bincount(owners[picked], minlength=len(units)) * grid.voxel, grid.voxel)
        if np.all(np.abs(ratio - 1) < tolerance):
            break
        tau *= np.clip(ratio, *step) ** (1 / 3)
    owner = np.full(np.prod(grid.shape), -1, np.int16)
    owner[cells[picked]] = owners[picked]
    return owner.reshape(grid.shape), done


def boxes(owner: np.ndarray, units: int) -> list[tuple[slice, ...] | None]:
    found = ndimage.find_objects(owner.astype(np.int32) + 1, max_label=units)
    return found + [None] * (units - len(found))


def keep_main_piece(owner: np.ndarray, unit: int, seeds: np.ndarray, box: tuple[slice, ...] | None) -> None:
    if box is None:
        return
    view = owner[box]
    mask = view == unit
    labels, count = ndimage.label(mask)
    if count <= 1:
        return
    lo = np.array([s.start for s in box])
    local = seeds - lo
    inside = np.all((local >= 0) & (local < mask.shape), axis=1)
    hits = np.bincount(labels[tuple(local[inside].T)], minlength=count + 1)
    hits[0] = 0
    keep = hits.argmax() if hits.max() > 0 else np.bincount(labels.ravel())[1:].argmax() + 1
    view[mask & (labels != keep)] = -1


def unit_volumes(owner: np.ndarray, units: int, voxel: float) -> np.ndarray:
    return np.bincount(owner.ravel().astype(np.int64) + 1, minlength=units + 1)[1:] * voxel
