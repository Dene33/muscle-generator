from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from musclegen import borrow, m3
from musclegen.borrow import Line
from musclegen.geometry import surface_points
from musclegen.leg import Bone, Dof, Joint, Leg, Muscle, PathPoint

HIP, KNEE, ANKLE = np.zeros(3), np.array([0.0, -1, 0]), np.array([0.0, -2, 0])


def v(*xs: float) -> np.ndarray:
    return np.array(xs, float)


def blob(seed: int, start: np.ndarray, end: np.ndarray, width: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    along = rng.uniform(0.05, 0.95, 60)[:, None]
    cloud = start + along * (end - start) + rng.normal(size=(60, 3)) * [width, 0.02, width * 0.6]
    cloud[:5] += [width * 2, 0, 0]
    return surface_points(trimesh.convex.convex_hull(cloud), 1500, seed=seed)


def leg(muscles: list[Muscle], joints: list[Joint]) -> Leg:
    bones = [Bone(n, n, None, None, None) for n in ("pelvis", "femur", "shank")]
    return Leg("x", "", "birds", True, False, False, "", "", "", "", "m", "right", "", bones, joints, muscles)


def skeleton(id_: str, rotation: np.ndarray | None = None, scale: float = 1.0, shift=(0, 0, 0)) -> borrow.Skeleton:
    rotation = np.eye(3) if rotation is None else rotation

    def move(x):
        return scale * np.asarray(x) @ rotation.T + shift

    points = {
        "pelvis": blob(1, HIP + v(0, 0.4, 0), HIP + v(0.1, 0.05, 0.05), 0.15),
        "femur": blob(2, HIP + v(0, -0.05, 0), KNEE + v(0, 0.05, 0), 0.08),
        "shank": blob(3, KNEE + v(0, -0.05, 0), ANKLE, 0.06),
    }
    muscles = []
    for i, (record, a, b) in enumerate(
        [("r1", "pelvis", "femur"), ("r1", "pelvis", "shank"), ("r2", "femur", "shank")]
    ):
        ends = [points[a][10 * i + 3], points[b][10 * i + 7]]
        muscles.append(
            Muscle(
                f"m{i}",
                [PathPoint(a, [], move(e).tolist(), False) for a, e in zip((a, b), ends, strict=True)],
                record=record,
            )
        )
    marks = {borrow.HIP: move(HIP), borrow.KNEE: move(KNEE)}
    return borrow.Skeleton(
        id_,
        "birds",
        True,
        leg(muscles, []),
        {k: k for k in points},
        {k: move(v) for k, v in points.items()},
        marks,
        [],
        scale,
    )


def test_pair_recovers_ends_of_a_moved_copy():
    target = skeleton("t", Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_matrix(), 1.7, (0.3, -0.1, 2))
    donor = skeleton("d")
    result = borrow.pair(target, donor, borrow.Params(samples=1500, rolls=4))
    for method in borrow.METHODS:
        scored = borrow.score(borrow.lines(target), result[method]["lines"], target.femur)
        assert scored["errors"].max() < 0.01 and scored["same"].all() and scored["missing"] == 0
        assert result[method]["joint_error"] < 0.01


def test_contact_lies_in_the_gap_between_two_bones():
    a = surface_points(trimesh.creation.box([1, 1, 1]), 4000, seed=1)
    b = a + v(1.2, 0, 0)
    np.testing.assert_allclose(borrow.contact(a, b, 0.02)[0], 0.6, atol=0.01)


def test_landmarks_use_joints_near_the_bones_and_fall_back_to_contact():
    a = surface_points(trimesh.creation.box([1, 1, 1]), 3000, seed=1)
    points = {"pelvis": a, "femur": a + v(0, -1.1, 0), "shank": a + v(0, -2.2, 0)}
    joints = [
        Joint("hip", "pelvis", "femur", "pin", [0, -0.55, 0], [Dof("q", True, [0, 0, 1])]),
        Joint("knee", "femur", "shank", "pin", [5, -1.65, 0], [Dof("q", True, [0, 0, 1])]),
    ]
    marks, contacts = borrow.landmarks(leg([], joints), {k: k for k in points}, points, 0.25, 0.02)
    np.testing.assert_allclose(marks[borrow.HIP], [0, -0.55, 0])
    assert contacts == ["femur-shank"] and abs(marks[borrow.KNEE][1] + 1.65) < 0.01


def line(record: str, regions: tuple[str, str], *ends) -> Line:
    return Line(record, record, regions, np.array(ends, float))


def test_score_matches_either_direction_and_counts_misses():
    truth = [
        line("r1", ("pelvis", "femur"), [0, 0, 0], [1, 0, 0]),
        line("r2", ("femur", "shank"), [0, 1, 0], [0, 2, 0]),
    ]
    predicted = [
        line("r1", ("femur", "pelvis"), [1.1, 0, 0], [0, 0, 0]),
        line("r3", ("pelvis", "pelvis"), [0, 0, 0], [0, 0, 1]),
    ]
    scored = borrow.score(truth, predicted, 0.5)
    np.testing.assert_allclose(scored["errors"], [0, 0.2, np.inf, np.inf])
    assert scored["same"].tolist() == [True, True] and scored["missing"] == 1 and scored["extra"] == ["r3"]
    np.testing.assert_allclose(scored["reverse"], [0.2, 0])
    assert borrow.stats(scored["errors"]) == {"median": None, "p90": None}
    assert borrow.stats(np.array([0, 0.2, np.inf])) == {"median": 0.2, "p90": None}
    assert borrow.stats(np.array([])) == {"median": None, "p90": None}


def test_carry_moves_ends_with_their_regions_and_drops_unfitted():
    fits = {"pelvis": (np.eye(3), np.ones(3)), "femur": (2 * np.eye(3), np.zeros(3))}
    lines = [line("r1", ("pelvis", "femur"), [0, 0, 0], [1, 0, 0]), line("r2", ("femur", "toes"), [0, 0, 0], [1, 1, 1])]
    (moved,) = borrow.carry(lines, fits)
    np.testing.assert_allclose(moved.ends, [[1, 1, 1], [2, 0, 0]])


def test_medoid_keeps_the_central_donor_per_record_and_drops_rare_records():
    def donor(x, rare=False):
        lines = [line("r1", ("pelvis", "femur"), [x, 0, 0], [x, 1, 0])]
        return lines + ([line("r9", ("pelvis", "femur"), [0, 0, 0], [0, 0, 1])] if rare else [])

    chosen = borrow.medoid([donor(0.0, rare=True), donor(0.1), donor(5.0)])
    assert [c.record for c in chosen] == ["r1"] and chosen[0].ends[0, 0] == 0.1
    assert [c.record for c in borrow.medoid([donor(0.0, rare=True), donor(1.0)])] == ["r1", "r9"]


def test_relatives_prefer_group_then_clade_then_anyone():
    skeletons = {
        k: SimpleNamespace(group=g)
        for k, g in dict(t="birds", b="birds", c="crocodiles", m="primates", f="frogs").items()
    }
    assert m3.relatives("t", ["b", "c", "m"], skeletons) == ("birds", ["b"])
    assert m3.relatives("t", ["c", "m"], skeletons) == ("archosaurs", ["c"])
    assert m3.relatives("f", ["c", "m"], skeletons) == ("any", ["c", "m"])
    assert m3.finite(0.0) == 0.0 and m3.finite(None) == np.inf


def test_proportions_need_an_ankle():
    s = skeleton("s")
    assert np.isnan(s.proportions()).all()
    s.marks[borrow.CHAIN[2]] = ANKLE
    s.points["foot"] = np.array([ANKLE + v(0, 0, 0.5)])
    np.testing.assert_allclose(s.proportions(), np.log([1, 0.5]))
    assert m3.distance(np.array([0.0, np.nan]), np.array([0.3, 1.0])) == pytest.approx(0.3)
    assert m3.distance(np.full(2, np.nan), np.zeros(2)) == np.inf


def test_folds_hide_groups_and_ids():
    skeletons = {
        k: SimpleNamespace(group=g, living=k != "x")
        for k, g in dict(a="birds", b="birds", x="extinct", d="dog").items()
    }
    assert borrow.hidden(["birds", "extinct"], skeletons) == {"a", "b", "x"}
    params = borrow.Params(folds={"birds": ["birds", "extinct"], "dog": ["d"]})
    assert borrow.targets(params, skeletons) == [("birds", "a"), ("birds", "b"), ("dog", "d")]
