import math

import numpy as np
import pytest

from musclegen import m4b, moments


def bone_grid():
    labels = np.full((20, 20, 20), -1, np.int8)
    labels[8:12, 8:12, :10] = 0
    labels[8:12, 8:12, 10:] = 1
    return dict(bone_label=labels, lo=np.zeros(3), h=1.0, regions=np.array(["femur", "shank"]))


def test_lookup_reads_labels_and_marks_points_outside_the_grid():
    grid = bone_grid()
    points = np.array([[[9.2, 9.0, 3.4], [9.0, 9.0, 15.0], [0.0, 0.0, 0.0], [50.0, 0, 0]]])
    assert m4b.lookup(grid["bone_label"], grid["lo"], grid["h"], points).tolist() == [[0, 1, -1, -1]]


def test_penetration_checks_moved_bones_in_their_own_frame():
    grid = bone_grid()
    levels = np.array([moments.LEVEL[r] for r in grid["regions"]])
    knee = moments.Joint("knee", np.array([10.0, 10.0, 10.0]), np.array([1.0, 0, 0]), 2)
    beside = np.array([[[10.0, 14.0, 15.0]]])
    assert not m4b.penetration(beside, knee, 0.0, grid, levels).any()
    swung = moments.turn(np.array([[[10.0, 10.0, 15.0]]]), knee, math.radians(45))
    assert m4b.penetration(swung, knee, math.radians(45), grid, levels).all()
    assert not m4b.penetration(swung, knee, 0.0, grid, levels).any()


def test_weighted_averages_lines_by_force():
    found = m4b.weighted([{"a": 1.0}, {"a": 4.0}], [3.0, 1.0], ["a"])
    assert found["a"] == pytest.approx(1.75)


def test_same_bone_treats_patella_as_shank():
    assert m4b.same_bone("patella", "shank") and not m4b.same_bone("femur", "shank")
