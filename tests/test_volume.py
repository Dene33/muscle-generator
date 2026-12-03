import numpy as np
import pytest
import trimesh
from scipy import ndimage

from musclegen import meshing, volume


def ball_grid(h=0.01):
    grid = volume.Grid.around(np.array([[-0.3, -0.3, -0.3], [0.3, 0.3, 0.3]]), 0.0, h)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    bone = volume.bone_occupancy([sphere], grid) >= 0
    return grid, bone, sphere


def test_grid_index_and_sample():
    grid = volume.Grid(np.zeros(3), 0.5, np.array([4, 4, 4]))
    assert grid.index([[0.74, 0, 5]]).tolist() == [[1, 0, 3]]
    field = np.arange(64, dtype=float).reshape(4, 4, 4)
    assert grid.sample(field, [[0.25, 0, 0]])[0] == pytest.approx(8)
    np.testing.assert_allclose(grid.gradient(field, np.array([[0.75, 0.75, 0.75]])), [[32, 8, 2]])


def test_bone_occupancy_is_solid():
    grid, bone, _ = ball_grid()
    centre = tuple(grid.index([[0, 0, 0]])[0])
    assert bone[centre]
    filled = bone.sum() * grid.voxel
    assert filled == pytest.approx(4 / 3 * np.pi * 0.1**3, rel=0.25)


def test_bone_occupancy_labels_each_mesh_and_first_wins():
    grid = volume.Grid.around(np.array([[-0.3, -0.3, -0.3], [0.3, 0.3, 0.3]]), 0.0, 0.01)
    left = trimesh.creation.icosphere(subdivisions=3, radius=0.1).apply_translation([-0.05, 0, 0])
    right = trimesh.creation.icosphere(subdivisions=3, radius=0.1).apply_translation([0.05, 0, 0])
    labels = volume.bone_occupancy([left, right], grid)
    assert labels.dtype == np.int8 and set(np.unique(labels)) == {-1, 0, 1}
    assert labels[tuple(grid.index([[0, 0, 0]])[0])] == 0 and labels[tuple(grid.index([[0.12, 0, 0]])[0])] == 1


def test_lines_are_extended_to_their_attachments_once():
    path = np.array([[0, 0, 1.0], [0, 0, 2.0]])
    np.testing.assert_array_equal(
        volume.ended(np.zeros(3), path, np.array([0, 0, 3.0]))[[0, -1]], [[0, 0, 0], [0, 0, 3]]
    )
    assert len(volume.ended(path[0], path, path[-1])) == 2


def test_route_moves_line_out_of_bone():
    grid, bone, _ = ball_grid()
    distance = ndimage.distance_transform_edt(~bone, sampling=grid.h)
    line = volume.route(np.array([[-0.25, 0.095, 0], [0.25, 0.095, 0]]), distance, grid, 1.5 * grid.h)
    assert (grid.sample(distance, line[2:-2]) > 0).all()
    np.testing.assert_array_equal(line[0], [-0.25, 0.095, 0])


def test_belly_picks_longest_run():
    line = np.c_[np.linspace(0, 1, 101), np.zeros(101), np.zeros(101)]
    nearest = np.array(["a"] * 30 + ["b"] * 71)
    spine = volume.belly(line, nearest)
    assert spine[0, 0] == pytest.approx(0.3) and spine[-1, 0] == pytest.approx(0.94)


def test_belly_radius_matches_volume():
    spine = np.c_[np.zeros(50), np.zeros(50), np.linspace(0, 1, 50)]
    length, radius, shape = volume.belly_radius(spine, 0.01)
    assert length == pytest.approx(1)
    assert np.pi * length * ((radius * shape) ** 2).mean() == pytest.approx(0.01)


def test_growth_shares_no_voxel_and_meets_targets():
    grid = volume.Grid(np.zeros(3), 0.01, np.array([40, 40, 40]))
    bone = np.zeros(grid.shape, bool)
    spines = [np.c_[np.full(20, x), np.full(20, 0.2), np.linspace(0.05, 0.35, 20)] for x in (0.15, 0.25)]
    target = np.array([3e-4, 1.5e-4])
    units = []
    for spine, vol in zip(spines, target, strict=True):
        _, radius, shape = volume.belly_radius(spine, vol)
        units.append(volume.candidates(spine, radius * shape, 3.5 * radius * shape.max() + 2 * grid.h, bone, grid))
    owner, rounds = volume.grow(units, target, grid)
    reached = np.array([(owner == i).sum() * grid.voxel for i in range(2)])
    np.testing.assert_allclose(reached / target, 1, atol=0.1)
    assert rounds <= 800
    np.testing.assert_allclose(volume.unit_volumes(owner, 2, grid.voxel), reached)
    owner[0, 0, 0] = 0
    box = volume.boxes(owner, 2)[0]
    assert box[0].start == 0
    volume.keep_main_piece(owner, 0, grid.index(spines[0]), box)
    assert owner[0, 0, 0] == -1 and (owner == 0).sum() * grid.voxel == reached[0]
    assert volume.boxes(owner, 3)[2] is None


def test_core_is_face_connected_reaches_bone_and_goes_around_it():
    grid = volume.Grid(np.zeros(3), 0.01, np.array([30, 30, 30]))
    bone = np.zeros(grid.shape, bool)
    bone[:, :, :5] = True
    bone[10:20, 5:25, 10:20] = True
    near = ndimage.binary_dilation(bone) & ~bone
    origin, insertion = np.array([0.15, 0.15, 0.02]), np.array([0.15, 0.15, 0.27])
    line = np.c_[np.full(5, 0.15), np.full(5, 0.15), np.linspace(0.07, 0.25, 5)]
    cells, snaps = volume.core(origin, line, insertion, bone, near, grid, 0.05)
    assert not bone[tuple(cells.T)].any() and cells[:, 2].min() == 5 and cells[:, 2].max() >= 27
    path = np.zeros(grid.shape, bool)
    path[tuple(cells.T)] = True
    assert ndimage.label(path)[1] == 1
    assert snaps[0] is not None and near[tuple(snaps[0])] and snaps[1] is None
    assert volume.nearest_cell(np.array([0.15, 0.15, 0.29]), bone, grid, 0.05) is None
    taken = bone.copy()
    taken[tuple(cells.T)] = True
    beside, beside_snaps = volume.core(origin, line, insertion, taken, near, grid, 0.05)
    assert (
        len(np.intersect1d(np.ravel_multi_index(beside.T, grid.shape), np.ravel_multi_index(cells.T, grid.shape))) == 0
    )
    assert beside_snaps[0] is not None and not (beside_snaps[0] == snaps[0]).all()


def test_footprints_lie_on_their_own_bone_and_go_to_the_nearest_end():
    grid = volume.Grid(np.zeros(3), 0.01, np.array([30, 30, 30]))
    labels = np.full(grid.shape, -1, np.int8)
    labels[:15, :, :5] = 0
    labels[15:, :, :5] = 1
    bone = labels >= 0
    free = ndimage.distance_transform_edt(~bone, sampling=grid.h)
    blocked = bone.copy()
    blocked[10, 10, 5] = True
    ends = [[(np.array([10, 10, 5]), 0.04)], [(np.array([13, 10, 5]), 0.04), (None, 0.04)]]
    a, b = volume.footprints(ends, blocked, labels, free, grid, 2)
    cells = np.array(np.unravel_index(np.r_[a, b], grid.shape)).T
    assert len(np.intersect1d(a, b)) == 0 and len(a) and len(b)
    assert not blocked[tuple(cells.T)].any() and (cells[:, 2] <= 6).all() and (cells[:, 0] < 15).all()
    near_a = np.array(np.unravel_index(a, grid.shape)).T
    assert (np.abs(near_a[:, 0] - 10) <= np.abs(near_a[:, 0] - 13)).all()


def test_main_piece_must_share_faces():
    owner = np.full((6, 6, 6), -1, np.int16)
    owner[0:2, 0:2, 0:2] = 0
    owner[2:4, 2:4, 0:2] = 0
    volume.keep_main_piece(owner, 0, np.array([[3, 3, 0]]), volume.boxes(owner, 1)[0])
    assert (owner == 0).sum() == 8 and owner[3, 3, 0] == 0 and owner[0, 0, 0] == -1


def test_meshing_overlap_and_depth():
    grid = volume.Grid(np.zeros(3), 0.01, np.array([30, 30, 30]))
    idx = np.indices(grid.shape).transpose(1, 2, 3, 0) * grid.h

    def ball(centre):
        return np.linalg.norm(idx - centre, axis=-1) < 0.06

    def mesh(centre):
        owner = np.where(ball(np.array(centre)), 0, -1).astype(np.int16)
        return meshing.surface(owner, 0, volume.boxes(owner, 1)[0], grid)

    a, b, c = (mesh(p) for p in ([0.1, 0.15, 0.15], [0.25, 0.15, 0.15], [0.12, 0.15, 0.15]))
    assert a.is_watertight and a.volume > 0
    pairs = {(x, y): v for x, y, v in meshing.overlaps({"a": a, "b": b, "c": c})}
    assert pairs[("a", "c")] > 0 and pairs.get(("a", "b"), 0) == 0
    lone = np.full(grid.shape, -1, np.int16)
    lone[5, 5, 5] = 0
    assert meshing.surface(lone, 0, volume.boxes(lone, 1)[0], grid, sigma=3) is None
    depth = ndimage.distance_transform_edt(ball(np.array([0.1, 0.15, 0.15])), sampling=grid.h)
    inside = meshing.depth_in_bone(c, depth, grid)
    assert inside["max_depth_mm"] > 10 and 0 < inside["share_deeper_than_1_voxel"] < 1
