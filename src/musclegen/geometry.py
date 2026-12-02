import math

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def transform(rotation: np.ndarray | None = None, translation: np.ndarray | None = None) -> np.ndarray:
    matrix = np.eye(4)
    if rotation is not None:
        matrix[:3, :3] = rotation
    if translation is not None:
        matrix[:3, 3] = translation
    return matrix


def euler_xyz(angles: np.ndarray | None) -> np.ndarray:
    return np.eye(3) if angles is None else Rotation.from_euler("XYZ", angles).as_matrix()


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = np.linalg.norm(axis)
    return Rotation.from_rotvec(axis / norm * angle).as_matrix() if norm > 0 else np.eye(3)


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def surface_points(mesh: trimesh.Trimesh, count: int, with_vertices: bool = False, seed: int = 0) -> np.ndarray:
    if mesh.area <= 0:
        return np.asarray(mesh.vertices)
    sampled = np.asarray(trimesh.sample.sample_surface(mesh, count, seed=seed)[0])
    return np.vstack([mesh.vertices, sampled]) if with_vertices else sampled


def umeyama(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean_s, mean_t = source.mean(0), target.mean(0)
    xs, xt = source - mean_s, target - mean_t
    u, s, vt = np.linalg.svd(xt.T @ xs / len(source))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    scale = (s * np.diag(d)).sum() / xs.var(0).sum()
    linear = scale * (u @ d @ vt)
    return linear, mean_t - linear @ mean_s


def segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    u, v, w = a1 - a0, b1 - b0, a0 - b0
    a, b, c, d, e = u @ u, u @ v, v @ v, u @ w, v @ w
    denom = a * c - b * b
    s = np.clip((b * e - c * d) / denom if denom > 1e-14 else 0, 0, 1)
    t = np.clip((b * s + e) / c if c > 1e-14 else 0, 0, 1)
    s = np.clip((b * t - d) / a if a > 1e-14 else 0, 0, 1)
    return float(np.linalg.norm(w + s * u - t * v))


def tube(centre: np.ndarray, radius: np.ndarray, sides: int = 14) -> trimesh.Trimesh:
    tangent = np.gradient(centre, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12
    normal = np.cross(tangent, [0, 0, 1.0])
    flat = np.linalg.norm(normal, axis=1) < 1e-3
    normal[flat] = np.cross(tangent[flat], [0, 1.0, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    binormal = np.cross(tangent, normal)
    angle = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.cos(angle)[None, :, None] * normal[:, None, :] + np.sin(angle)[None, :, None] * binormal[:, None, :]
    vertices = (centre[:, None, :] + radius[:, None, None] * ring).reshape(-1, 3)
    n = len(centre)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    p = i * sides + j
    q = i * sides + (j + 1) % sides
    side_faces = np.stack([np.stack([p, q, q + sides], -1), np.stack([p, q + sides, p + sides], -1)], 2).reshape(-1, 3)
    start, end = n * sides, n * sides + 1
    k = np.arange(sides)
    cap0 = np.stack([np.full(sides, start), (k + 1) % sides, k], 1)
    cap1 = np.stack([np.full(sides, end), (n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides], 1)
    vertices = np.vstack([vertices, centre[:1], centre[-1:]])
    return trimesh.Trimesh(vertices, np.vstack([side_faces, cap0, cap1]), process=False)
