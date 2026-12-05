import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from musclegen import fibres


def plates(shape, mask):
    bone = np.full(shape, -1, np.int8)
    bone[:, :, 0] = 0
    bone[:, :, -1] = 1
    return fibres.Domain(mask & (bone < 0), bone, np.zeros(3), 0.01)


def box():
    mask = np.zeros((10, 10, 30), bool)
    mask[1:9, 1:9, :] = True
    return plates(mask.shape, mask)


def inside(domain, fibre):
    cells = np.round(domain.voxel(fibre[1:-1])).astype(int)
    return domain.mask[tuple(cells.T)].all()


def test_field_is_linear_between_two_attachments():
    domain = box()
    origin, insertion = fibres.faces(domain, 0), fibres.faces(domain, 1)
    assert len(origin) == len(insertion) == 64
    phi, _ = fibres.field(domain.mask, origin, insertion, 1e-12)
    column = phi[4, 4, 1:29]
    np.testing.assert_allclose(np.diff(column, 2), 0, atol=1e-9)
    np.testing.assert_allclose(phi[1:9, 1:9, 10], phi[4, 4, 10], atol=1e-9)
    g = fibres.gradient(phi, domain.mask, origin, insertion)
    assert np.all(g[2][domain.mask] > 0) and np.abs(g[:2][:, domain.mask]).max() < 1e-9


def test_field_is_repeatable_and_draws_nothing_from_the_global_random_state():
    domain = plates((12, 12, 120), np.ones((12, 12, 120), bool))
    origin, insertion = fibres.faces(domain, 0), fibres.faces(domain, 1)
    state = np.random.get_state
    before = state()[1].copy()
    first, iterations = fibres.field(domain.mask, origin, insertion, 1e-10)
    second, _ = fibres.field(domain.mask, origin, insertion, 1e-10)
    assert np.array_equal(state()[1], before) and np.array_equal(first, second) and iterations < 50


def test_fibres_in_a_box_are_straight_and_span_it():
    domain = box()
    made, info = fibres.bundle(domain, domain.world([4.5, 4.5, 0]), domain.world([4.5, 4.5, 29]), 16, 20, 1)
    assert info["origin_label"] == 0 and info["insertion_label"] == 1
    assert made.complete == made.seeded == 16 and made.projected == made.snapped == 0
    lengths = np.linalg.norm(np.diff(made.fibres, axis=1), axis=2).sum(1)
    assert (lengths >= 28 * domain.h - 1e-12).all() and (lengths <= 28 * domain.h * 1.005).all()
    assert np.ptp(made.fibres[:, :, :2], axis=1).max() <= 0.5 * domain.h
    np.testing.assert_allclose(made.fibres[:, 0, 2], 0.5 * domain.h)
    assert made.coverage == 1.0


def test_fibres_follow_a_bent_tube_and_stay_inside():
    shape = (40, 40, 12)
    i, j, _ = np.indices(shape)
    r = np.hypot(i - 2, j - 2)
    mask = (r > 18) & (r < 30) & (i >= 2) & (j >= 2)
    bone = np.full(shape, -1, np.int8)
    bone[(i == 1) & (r > 18) & (r < 30)] = 0
    bone[(j == 1) & (r > 18) & (r < 30)] = 1
    mask[:, :, [0, -1]] = False
    domain = fibres.Domain(mask & (bone < 0), bone, np.zeros(3), 1.0)
    made, _ = fibres.bundle(domain, np.array([1, 24, 6]), np.array([24, 1, 6]), 24, 30, 2)
    assert made.complete == made.seeded == 24
    assert all(inside(domain, f) for f in made.fibres)
    radius = np.hypot(made.fibres[:, 1:-1, 0] - 2, made.fibres[:, 1:-1, 1] - 2)
    assert (np.ptp(radius, axis=1) < 3).all()
    lengths = np.linalg.norm(np.diff(made.fibres, axis=1), axis=2).sum(1)
    assert (lengths > np.pi / 2 * 18).all() and (lengths < np.pi / 2 * 30 + 4).all()


def test_fibres_converge_from_a_wide_origin_to_a_narrow_insertion():
    shape = (30, 30, 40)
    i, j, k = np.indices(shape)
    half = 13 - 10 * k / 39
    mask = (np.abs(i - 14.5) < half) & (np.abs(j - 14.5) < half)
    domain = plates(shape, mask)
    made, _ = fibres.bundle(domain, domain.world([14.5, 14.5, 0]), domain.world([14.5, 14.5, 39]), 32, 24, 3)
    assert made.complete == made.seeded == 32 and all(inside(domain, f) for f in made.fibres)
    assert made.projected < 0.01 * made.steps
    assert np.ptp(made.fibres[:, 0, :2]) > 3 * np.ptp(made.fibres[:, -1, :2])


@settings(max_examples=12)
@given(st.lists(st.tuples(st.integers(4, 15), st.integers(4, 15), st.integers(3, 6)), min_size=2, max_size=5))
def test_fibres_never_leave_a_random_blob(balls):
    shape = (20, 20, 26)
    i, j, k = np.indices(shape)
    mask = np.zeros(shape, bool)
    for n, (x, y, r) in enumerate(balls):
        z = 2 + n * 22 / (len(balls) - 1)
        mask |= (i - x) ** 2 + (j - y) ** 2 + (k - z) ** 2 <= r * r
    mask |= (np.abs(i - balls[0][0]) <= 1) & (np.abs(j - balls[0][1]) <= 1) & (k <= 3)
    mask |= (np.abs(i - balls[-1][0]) <= 1) & (np.abs(j - balls[-1][1]) <= 1) & (k >= 22)
    domain = plates(shape, mask)
    made, _ = fibres.bundle(
        domain, domain.world([*balls[0][:2], 0]), domain.world([*balls[-1][:2], 25]), 20, 16, len(balls)
    )
    assert all(inside(domain, f) for f in made.fibres)
    if made.seeded:
        assert made.complete / made.seeded >= 0.9


def test_seeds_are_repeatable_and_lie_on_attachment_faces():
    domain = box()
    origin = fibres.faces(domain, 0)
    a, axis, sign = fibres.seeds(origin, 10, np.random.default_rng(5))
    b, _, _ = fibres.seeds(origin, 10, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    assert (axis == 2).all() and (sign == -1).all()
    np.testing.assert_allclose(a[:, 2], 0.5)
    assert len(np.unique(np.round(a[:, :2]), axis=0)) >= 8


def test_patch_takes_the_contact_piece_nearest_the_end():
    found = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [5, 5, 0, 0], [5, 6, 0, 0], [9, 9, 0, 0]])
    np.testing.assert_array_equal(fibres.patch(found, np.array([5, 5.5, 0]))[:, :3], [[5, 5, 0], [5, 6, 0]])
    both = fibres.patch(found, np.array([0, 0, 0]), far=np.array([9, 9, 0]))
    np.testing.assert_array_equal(both[:, :3], [[0, 0, 0], [0, 1, 0]])


def test_refining_keeps_the_volume_and_its_place():
    domain = box()
    fine = domain.refined(3)
    assert fine.mask.sum() * fine.h**3 == pytest.approx(domain.mask.sum() * domain.h**3)
    coarse_centre = domain.world(np.argwhere(domain.mask).mean(0))
    np.testing.assert_allclose(fine.world(np.argwhere(fine.mask).mean(0)), coarse_centre, atol=1e-12)
    assert fibres.refinement(36, 4000, 4) == 4 and fibres.refinement(5000, 4000, 4) == 1


def test_resample_keeps_ends_and_spaces_points_evenly():
    path = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0]], float)
    out = fibres.resample(path, 7)
    np.testing.assert_allclose(out[[0, -1]], path[[0, -1]])
    np.testing.assert_allclose(np.linalg.norm(np.diff(out, axis=0), axis=1), 0.5)


def test_mesh_domain_labels_bones_beside_the_muscle_and_fibres_cross_it():
    import trimesh

    muscle = trimesh.creation.box([0.02, 0.02, 0.1])
    below = trimesh.creation.box([0.04, 0.04, 0.02]).apply_translation([0, 0, -0.055])
    above = trimesh.creation.box([0.04, 0.04, 0.02]).apply_translation([0, 0, 0.055])
    far = trimesh.creation.box([0.01, 0.01, 0.01]).apply_translation([0.3, 0, 0])
    domain = fibres.mesh_domain(muscle, [below, above, far], 0.002)
    assert set(np.unique(domain.bone)) == {-1, 0, 1}
    made, info = fibres.bundle(domain, np.array([0, 0, -0.05]), np.array([0, 0, 0.05]), 12, 10, 4)
    assert (info["origin_label"], info["insertion_label"]) == (0, 1) and made.complete == 12
    assert fibres.real_voxel(1e-6, 1e-5, 1000, 10**6, 0.003, 1 / 8, 1) == pytest.approx(0.001)
    assert fibres.real_voxel(1e-9, 1e-9, 1000, 10**6, 0.003, 1 / 8, 1) == pytest.approx(0.003 / 8)
