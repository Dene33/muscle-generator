import math

import numpy as np
import trimesh
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from musclegen import geometry

finite = st.floats(-2, 2, allow_nan=False)
point = st.tuples(finite, finite, finite).map(np.array)


def test_transform_and_apply():
    m = geometry.transform(geometry.axis_rotation(np.array([0, 0, 2.0]), math.pi / 2), np.array([1, 0, 0]))
    np.testing.assert_allclose(geometry.apply(m, [[1, 0, 0]]), [[1, 1, 0]], atol=1e-12)
    np.testing.assert_array_equal(geometry.axis_rotation(np.zeros(3), 1.0), np.eye(3))
    np.testing.assert_array_equal(geometry.euler_xyz(None), np.eye(3))
    np.testing.assert_allclose(
        geometry.euler_xyz(np.array([0.1, 0.2, 0.3])), Rotation.from_euler("XYZ", [0.1, 0.2, 0.3]).as_matrix()
    )


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.2, 5))
def test_umeyama_recovers_similarity(seed, scale):
    rng = np.random.default_rng(seed)
    source = rng.normal(size=(50, 3))
    rotation = Rotation.random(random_state=seed).as_matrix()
    shift = rng.normal(size=3)
    linear, translation = geometry.umeyama(source, scale * source @ rotation.T + shift)
    np.testing.assert_allclose(linear, scale * rotation, atol=1e-9)
    np.testing.assert_allclose(translation, shift, atol=1e-9)


@settings(max_examples=60, deadline=None)
@given(point, point, point, point)
def test_segment_distance_matches_sampling(a0, a1, b0, b1):
    t = np.linspace(0, 1, 201)
    pa, pb = a0 + t[:, None] * (a1 - a0), b0 + t[:, None] * (b1 - b0)
    brute = np.linalg.norm(pa[:, None] - pb[None], axis=2).min()
    exact = geometry.segment_distance(a0, a1, b0, b1)
    assert exact <= brute + 1e-7
    assert brute - exact <= np.linalg.norm(a1 - a0) / 200 + np.linalg.norm(b1 - b0) / 200 + 1e-9


def test_tube_is_closed_with_expected_volume():
    centre = np.c_[np.zeros(30), np.zeros(30), np.linspace(0, 1, 30)]
    mesh = geometry.tube(centre, np.full(30, 0.1), sides=64)
    assert mesh.is_watertight and mesh.volume > 0
    assert abs(mesh.volume - math.pi * 0.01) / (math.pi * 0.01) < 0.01


def test_surface_points_are_seeded_and_handle_flat_meshes():
    box = trimesh.creation.box()
    a, b = geometry.surface_points(box, 100), geometry.surface_points(box, 100)
    np.testing.assert_array_equal(a, b)
    assert geometry.surface_points(box, 100, with_vertices=True).shape == (108, 3)
    flat = trimesh.Trimesh(np.eye(3), np.zeros((0, 3), int), process=False)
    np.testing.assert_array_equal(geometry.surface_points(flat, 10), np.eye(3))
