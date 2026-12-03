import numba
import numpy as np


@numba.njit(parallel=True, cache=True)
def winners(
    scores: np.ndarray, owners: np.ndarray, tau: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    picked = np.full(len(starts), -1, np.int64)
    for s in numba.prange(len(starts)):
        best = np.inf
        for i in range(starts[s], ends[s]):
            value = scores[i] / tau[owners[i]]
            if value < 1.0 and value < best:
                best = value
                picked[s] = i
    return picked


@numba.njit(cache=True)
def trilinear(f: np.ndarray, x: float, y: float, z: float) -> float:
    nx, ny, nz = f.shape
    x = min(max(x, 0.0), nx - 1.0)
    y = min(max(y, 0.0), ny - 1.0)
    z = min(max(z, 0.0), nz - 1.0)
    i, j, k = (
        min(int(x), nx - 2) if nx > 1 else 0,
        min(int(y), ny - 2) if ny > 1 else 0,
        min(int(z), nz - 2) if nz > 1 else 0,
    )
    u, v, w = x - i, y - j, z - k
    i1, j1, k1 = min(i + 1, nx - 1), min(j + 1, ny - 1), min(k + 1, nz - 1)
    return (
        f[i, j, k] * (1 - u) * (1 - v) * (1 - w)
        + f[i1, j, k] * u * (1 - v) * (1 - w)
        + f[i, j1, k] * (1 - u) * v * (1 - w)
        + f[i, j, k1] * (1 - u) * (1 - v) * w
        + f[i1, j1, k] * u * v * (1 - w)
        + f[i1, j, k1] * u * (1 - v) * w
        + f[i, j1, k1] * (1 - u) * v * w
        + f[i1, j1, k1] * u * v * w
    )


@numba.njit(cache=True)
def heading(g: np.ndarray, signed: np.ndarray, normal: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = np.empty(3)
    for c in range(3):
        out[c] = trilinear(g[c], p[0], p[1], p[2])
    out /= np.sqrt((out**2).sum()) + 1e-12
    depth = trilinear(signed, p[0], p[1], p[2])
    if depth < 1.0:
        n = np.empty(3)
        for c in range(3):
            n[c] = trilinear(normal[c], p[0], p[1], p[2])
        n /= np.sqrt((n**2).sum()) + 1e-12
        along = (out * n).sum()
        if along < 0:
            out -= along * n
        out += 0.5 * (1.0 - depth) * n
        out /= np.sqrt((out**2).sum()) + 1e-12
    return out


@numba.njit(parallel=True, cache=True)
def streamlines(
    g: np.ndarray,
    signed: np.ndarray,
    normal: np.ndarray,
    phi: np.ndarray,
    mask: np.ndarray,
    goal: np.ndarray,
    nearest: np.ndarray,
    starts: np.ndarray,
    step: float,
    limit: int,
    stall: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = starts.shape[0]
    paths = np.zeros((count, limit + 1, 3))
    lengths = np.zeros(count, np.int64)
    done = np.zeros(count, np.bool_)
    projected = np.zeros(count, np.int64)
    top = np.array(mask.shape) - 1
    for f in numba.prange(count):
        p = starts[f].copy()
        paths[f, 0] = p
        best = trilinear(phi, p[0], p[1], p[2])
        since = 0
        n = 1
        while n <= limit:
            k1 = heading(g, signed, normal, p)
            k2 = heading(g, signed, normal, p + step * k1)
            p = p + 0.5 * step * (k1 + k2)
            cell = np.empty(3, np.int64)
            for c in range(3):
                cell[c] = min(max(int(np.round(p[c])), 0), top[c])
            if not mask[cell[0], cell[1], cell[2]]:
                projected[f] += 1
                for c in range(3):
                    t = nearest[c, cell[0], cell[1], cell[2]]
                    p[c] = min(max(p[c], t - 0.49), t + 0.49)
                    cell[c] = t
            paths[f, n] = p
            n += 1
            if goal[cell[0], cell[1], cell[2]]:
                done[f] = True
                break
            value = trilinear(phi, p[0], p[1], p[2])
            if value > best + 1e-9 * abs(best) + 1e-12:
                best = value
                since = 0
            else:
                since += 1
                if since >= stall:
                    break
        lengths[f] = n
    return paths, lengths, done, projected
