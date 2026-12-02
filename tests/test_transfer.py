import numpy as np
import pytest
import trimesh
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from musclegen import transfer
from musclegen.geometry import surface_points


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 1000))
def test_fit_recovers_rotated_scaled_bone(seed):
    bone = trimesh.convex.convex_hull(np.random.default_rng(7).normal(size=(40, 3)) * [0.15, 0.05, 0.03])
    source = surface_points(bone, 2000, seed=1)
    rotation = Rotation.random(random_state=seed).as_matrix()
    linear = 1.3 * rotation @ np.diag([1.0, 1.1, 0.9])
    target = surface_points(bone, 2000, seed=2) @ linear.T + [0.1, -0.2, 0.3]
    fitted, shift, error = transfer.fit(source, target)
    assert error < 0.01
    probe = np.array([[0.04, 0.0, 0.15], [-0.04, 0.02, -0.1]])
    np.testing.assert_allclose(probe @ fitted.T + shift, probe @ linear.T + [0.1, -0.2, 0.3], atol=0.02)


def plan_input():
    def p(*xs):
        return np.array(xs, float)

    return {
        "A": {
            "d1": [("pelvis", p(0, 0, 0)), ("femur", p(1, 0, 0)), ("shank", p(2, 0, 0))],
            "d2": [("pelvis", p(0, 0.2, 0)), ("femur", p(1, 0.2, 0)), ("shank", p(2, 0.2, 0))],
            "d3": [("pelvis", p(0, 0.4, 0)), ("shank", p(2, 0.4, 0))],
            "d4": [("pelvis", p(0, 0.6, 0)), ("femur", p(1, 0.6, 0)), ("shank", p(2, 0.6, 0))],
            "d5": [("femur", p(0, 9, 0)), ("shank", p(2, 9, 0))],
        },
        "rare": {"d1": [("pelvis", p(0, 0, 0)), ("femur", p(1, 0, 0))]},
    }


def test_consensus_takes_medians_of_agreeing_donors():
    plans = transfer.consensus(plan_input(), lambda bone, x: x)
    assert list(plans) == ["A"]
    a = plans["A"]
    assert (a.origin_bone, a.insertion_bone, a.donors) == ("pelvis", "shank", 4)
    np.testing.assert_allclose(a.origin, [0, 0.3, 0])
    np.testing.assert_allclose(a.path[1], [1, 0.2, 0])
    assert a.via_from == "median of 3"


def test_consensus_tie_is_resolved_by_first_seen_sequence():
    data = plan_input()
    data["A"]["d4"] = [("pelvis", np.zeros(3)), ("shank", np.zeros(3))]
    plans = transfer.consensus(data, lambda bone, x: x, min_donors=3)
    assert plans["A"].via_from in {"d1", "d2"} and len(plans["A"].path) == 3


def test_load_body_keys_bones_by_label(tmp_path):
    from models import write_v4

    from musclegen import dataset
    from musclegen.sources import Source

    write_v4(tmp_path / "extracted" / "fake")
    dataset.build_leg(
        Source("fake", "opensim", "extracted/fake/model.osim", "", "birds", True, "mammal", "", ""),
        tmp_path,
        tmp_path / "legs",
    )
    body = transfer.load_body(tmp_path / "legs", "fake")
    assert list(body.bones) == ["femur"] and body.key_of == {"femur_r": "femur"}


@pytest.mark.parametrize("n", [3, 7])
def test_principal_axes_sorted(n):
    pts = np.random.default_rng(n).normal(size=(200, 3)) * [5, 2, 1]
    values, _ = transfer.principal_axes(pts)
    assert values[0] > values[1] > values[2]


def ellipsoid(seed: int = 0) -> np.ndarray:
    return surface_points(trimesh.creation.icosphere(3).apply_scale([0.2, 0.05, 0.04]), 1500, seed=seed)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_landmarks_pick_the_right_end_of_a_symmetric_bone(seed):
    rotation = Rotation.random(random_state=seed).as_matrix()
    source, ends = ellipsoid(), np.array([[0.2, 0, 0], [-0.2, 0, 0]])
    target, target_ends = ellipsoid(1) @ rotation.T * 1.5, ends @ rotation.T * 1.5
    marks = (ends, target_ends)
    linear, shift, error = transfer.similarity(source, target, marks=marks, mark_share=0.2, rolls=4)
    np.testing.assert_allclose(ends @ linear.T + shift, target_ends, atol=0.01)
    assert error < 0.01
    bent, bent_shift, _ = transfer.bend(source, target, linear, shift, marks=marks, mark_share=0.2)
    np.testing.assert_allclose(ends @ bent.T + bent_shift, target_ends, atol=0.01)


def test_roll_starts_map_the_landmark_axis():
    source = np.array([[0, 0, 0], [1.0, 0, 0]])
    target = np.array([[1, 1, 1], [1, 3, 1.0]])
    starts = transfer.roll_starts((source, target), 4)
    assert len(starts) == 4
    for linear, shift in starts:
        np.testing.assert_allclose(source @ linear.T + shift, target, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(linear), 8)


def test_no_marks_add_no_weight():
    marks = transfer.weighted(transfer.NO_MARKS, 0.5, 100)
    assert marks[0].shape == (0, 3) and transfer.mark_error(transfer.NO_MARKS, np.eye(3), np.zeros(3)) == 0
    two = transfer.weighted((np.zeros((2, 3)), np.ones((2, 3))), 0.2, 1000)
    assert two[0].shape == (200, 3)
