import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from musclegen import moments
from musclegen.leg import Dof, Joint, Leg

HINGE = moments.Joint("knee", np.zeros(3), np.array([0, 0, 1.0]), 1)


def straight(r: float, count: int = 10) -> np.ndarray:
    return np.c_[np.linspace(-5, 5, count), np.full(count, r), np.zeros(count)][None]


@pytest.mark.parametrize("a", [0.0, -0.5])
def test_straight_fibre_moment_arm_is_its_distance_from_the_axis(a):
    paths = straight(0.3)
    for bound in (moments.binding(paths, 0, 1, a), moments.rigid(np.r_[np.zeros(5, int), np.ones(5, int)][None])):
        assert moments.moment_arms(paths, bound, HINGE, 1e-4)[0] == pytest.approx(0.3, rel=1e-6)
    assert moments.moment_arms(straight(-0.2), moments.binding(straight(-0.2), 0, 1, a), HINGE, 1e-4)[0] == (
        pytest.approx(-0.2, rel=1e-6)
    )


def test_binding_pins_the_ends_and_splits_by_joint():
    paths = straight(0, 21)
    first, second, w = moments.binding(paths, 0, 2, 0.0)
    assert (first[0, 0], w[0, 0]) == (0, 1.0) and (second[0, -1], w[0, -1]) == (2, 0.0)
    assert set(zip(first[0], second[0], strict=True)) == {(0, 1), (1, 2)}
    np.testing.assert_allclose(w[0, 5], 0.5)
    assert ((w >= 0) & (w <= 1)).all()
    same = moments.binding(paths, 3, 3, 0.0)
    assert (same[0] == 3).all() and (same[2] == 1).all()
    reverse = moments.binding(paths, 2, 1, 0.0)
    assert reverse[0][0, 0] == 2 and reverse[1][0, -1] == 1


def test_curve_meets_its_ends():
    for a in (-1.0, 0.0, 0.7):
        np.testing.assert_allclose(moments.curve(np.array([0.0, 1.0]), a), [1, 0])


def test_moving_every_bone_keeps_lengths():
    paths = straight(0.4) + np.array([0, 0, 0.1]) * np.arange(10)[None, :, None] ** 1.5
    bound = moments.binding(paths, 1, 3, 0.0)
    everything = moments.Joint("hip", np.array([0.2, 0, 0]), np.array([0.6, 0.8, 0]), 0)
    np.testing.assert_allclose(moments.lengths(moments.moved(paths, *bound, everything, 0.7)), moments.lengths(paths))
    nothing = moments.Joint("toe", np.zeros(3), np.array([0, 0, 1.0]), 9)
    np.testing.assert_array_equal(moments.moved(paths, *bound, nothing, 0.7), paths)


def test_joints_follow_the_child_bone_fit():
    leg = Leg(
        "x", "x", "x", True, False, False, "", "", "", "", "m", "right", "",
        [], [Joint("knee_angle_r", "femur_r", "tibia_r", "hinge", [1.0, 0, 0], [Dof("knee_angle_r", True, [0, 0, 1], [0, 0, 1.0])])], [],
    )  # fmt: skip
    turn = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    fits = {"shank": {"copy": (2 * turn, np.array([0, 0, 5.0]), 0.0)}}
    found = moments.joints(leg, {"tibia_r": "shank"}, fits)["knee_angle_r"]
    np.testing.assert_allclose(found.centre, [0, 2, 5], atol=1e-12)
    np.testing.assert_allclose(found.axis, [0, 0, 1])
    assert found.level == 2


MODEL = """
<mujoco>
  <worldbody>
    <site name="fixed" pos="-0.5 0.1 0"/>
    <body name="leg">
      <joint name="knee" type="hinge" axis="0 0 1"/>
      <geom type="sphere" size="0.01" mass="1"/>
      <site name="moving" pos="0.5 0.1 0"/>
      <body name="cap" pos="0.5 0 0">
        <joint name="slide" type="slide" axis="1 0 0"/>
        <geom type="sphere" size="0.01" mass="1"/>
        <site name="cap" pos="0 0.1 0"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="line"><site site="fixed"/><site site="moving"/></spatial>
    <spatial name="capped"><site site="fixed"/><site site="cap"/></spatial>
  </tendon>
  <equality><joint joint1="slide" joint2="knee" polycoef="0 0.5 0 0 0"/></equality>
</mujoco>
"""


def test_reference_moment_arms_follow_coupled_joints(tmp_path):
    xml = tmp_path / "model.xml"
    xml.write_text(MODEL)
    arms = moments.reference(xml, ["line", "capped"], dofs=("knee",))
    assert arms["line"]["knee"] == pytest.approx(0.1, rel=1e-6)
    assert arms["capped"]["knee"] == pytest.approx(0.1 - 0.5, rel=1e-6)
